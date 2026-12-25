"""跑在拓展坞上的原生驱动：把宇树 SDK2 包成一行一个 JSON 的指令。

不监听端口，不经过 App 网关。电脑用 ssh 把本文件送过去直接执行，标准输入收指令，标准输出回结果，
ssh 一断就停狗退出，拓展坞上不留文件。所以这里只能依赖标准库、numpy 和 unitree_sdk2py，并兼容 Python 3.8。

用到的原生能力：
  slam_operate  1801 建图、1802 存图、1804 重定位、1102 走到位姿（只走直线，遇障停）、1201 暂停、1901 关闭
  sport         Move / StopMove / 内置动作。原厂建图时不能用 1102，自己探索时按建图位姿闭环发 Move
  videohub      头部相机
  话题          slam_info、slam_key_info、slam_lidar/points、slam_mapping/points、utlidar、sportmodestate、lowstate

请求 {"id", "op", ...}；回复 {"id", "ok", "data" | "error"}；事件 {"event", "t", ...}。t 是拓展坞的单调时钟。
"""
import argparse
import base64
import collections
import contextlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid

# numpy 自带的并行线程没活也会空转。拓展坞只有 4 个核，不关掉就要白占近两个核，定位和行走控制都跟着变慢。必须在导入 numpy 之前设。
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

LOCK = "/etc/go2-nav/config.json"       # 现有服务的运动锁。只读，从不修改
MODULE = "/unitree/module/unitree_slam"
MAP_NAME = re.compile(r"map-[0-9a-f]{32}\.pcd")
# XT16 → 机身，取自原厂 config/pl_mapping/xt16.yaml 的 pose_imu_lidar：雷达是转了 90° 装的，它的 -y 才是狗的正前方。
MOUNT = np.array([.171, 0., .0908])
TURN = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
SHOTS = "/dev/shm/rua-shots"             # 关键帧的原图先留在狗上（内存盘），停下后再传。驱动重启也还在
GRAIN = .005                            # 点云坐标按 5 毫米取整成两字节，传输量减半
LOW = .157                              # 高出地面这么多才算障碍
MOST = 5000                             # 一份点云最多发这么多点，约 40 KB
SIDE = .24                              # 前方通道的半宽。狗身半宽 0.155 m，两侧各留 8 厘米
NOSE = .50                              # 前方障碍离机身原点小于这个距离就停；机头约在 0.35 m
BODY_HALF = .155
MIN_PASS = .55                          # 最小可接受净开口，另有动态扫掠检查
NARROW = 1.10
CRAWL = .16
LANE = .20                              # 走过道时要求净空的半宽：机身 0.155 m 加 4.5 厘米。再宽就把两边的墙当成挡路的了
SWING_CLEAR = .39                       # 原地转身时头尾扫过的半径
PASS_TURN = .55                         # 窄段原地转向上限，rad/s
TURN_RADIUS = .41                       # 机头、机尾和四角的扫掠半径
NORMAL_CLEAR = .28
VENDOR_STOP = .55


def half_width(speed, narrow=False, normal=SIDE):
    """低速直行只让出机身和控制误差，正常行驶保留原来的各层余量。"""
    if not narrow:
        return normal
    return min(normal, BODY_HALF + .026 + .08 * abs(speed))


def passage_stop(speed):
    """比假定的原厂停车线早一拍报告障碍。"""
    return max(NOSE, VENDOR_STOP + .2*speed)


SEGMENT = 10.0                          # 原厂限制：当前位置到目标不超过 10 m
SLIP = .2, math.radians(8)              # 建图时原厂位姿两秒里和里程计差出这么多，就是它自己滑了
SETTLED = .08, math.radians(3)          # 滑完以后两秒里只差这么点，就是重新稳住了
VOXEL = .1                              # 清理原厂地图时按这么大的格子核对
HEARTBEAT = 2.5
GESTURES = {"hello": "Hello", "stretch": "Stretch", "sit": "Sit", "rise-sit": "RiseSit",
            "dance-1": "Dance1", "dance-2": "Dance2"}
ORIGINAL = frozenset(GESTURES)
GESTURES.update({"lie-down": "StandDown", "stand-up": "StandUp", "recover": "RecoveryStand",
                 "heart": "Heart", "content": "Content", "scrape": "Scrape"})

Fix = collections.namedtuple("Fix", "t x y z yaw name")
Odom = collections.namedtuple("Odom", "t x y z roll pitch yaw")


class Refused(RuntimeError):
    """原因可以直接给人看。"""


LYING_MESSAGE = "狗趴着，请先点‘站起’或用遥控器让它站起来"


class NotStanding(Refused):
    """当前姿态不允许执行，不能改用另一条运动指令重试。"""


class Unsupported(Refused):
    pass


class AvoidOff(Refused):
    def __init__(self, gate):
        self.gate = gate
        super().__init__("通过窄段需要原厂避障，开关已关闭，已停下")


class Rerouted(Exception):
    pass


class Halted(Refused):
    pass


class Blocked(Refused):
    """路上有障碍。电脑可以据此绕行，distance 是机身前方的距离，不知道时为 None。"""

    def __init__(self, text, distance=None):
        super().__init__(text)
        self.distance = distance


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class Spin:
    """一次连续原地转向的速度。只把朝目标累计缩短的角度算作进展。"""

    def __init__(self):
        self.previous = self.best = None
        self.since = self.boost = 0.

    def crossed(self, left):
        # ±π 换边不算越过目标。
        return self.previous is not None and self.previous*left < 0 and abs(self.previous-left) < math.pi

    def speed(self, left, now, maximum=.6):
        remaining = abs(left)
        self.previous = left
        if self.best is None or remaining <= self.best-.01:
            self.best, self.since, self.boost = remaining, now, 0.
        elif now-self.since >= .6:
            self.since, self.boost = now, min(.3, self.boost+.1)
        normal = max(.5, min(maximum, remaining*1.5))
        return math.copysign(min(.8, normal+self.boost), left)


class Stride:
    """一次连续直行。探身可产生约 11 cm 里程，不能据此认定已经起步。"""

    def __init__(self, direction=1):
        self.direction = direction
        self.last = None
        self.distance = self.best = 0.

    def speed(self, odom, now, requested):
        if self.last is None:
            self.progress = now
        else:
            dx, dy = odom.x-self.last.x, odom.y-self.last.y
            self.distance += self.direction*(dx*math.cos(self.last.yaw) + dy*math.sin(self.last.yaw))
        self.last = odom
        if self.distance >= max(.13, self.best+.025):
            self.best, self.progress = self.distance, now
        elif now-self.progress > 3.:
            raise Refused("狗没有动，请确认它已站立且没有被遥控器接管")
        # 仅起步时加力。已走动后再受阻，不继续加速顶障碍。
        speed = max(.30, min(.40, requested))
        if not self.best and now-self.progress >= .8:
            speed = min(.40, speed+.10)
        return self.direction*speed


def compose(a, b):
    """平面位姿相乘：先 b 后 a。"""
    c, s = math.cos(a[2]), math.sin(a[2])
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])


def inverse(p):
    c, s = math.cos(p[2]), math.sin(p[2])
    return -c * p[0] - s * p[1], s * p[0] - c * p[1], -p[2]


def yaw_of(p):
    return math.atan2(2 * (p["q_w"] * p["q_z"] + p["q_x"] * p["q_y"]), 1 - 2 * (p["q_y"] ** 2 + p["q_z"] ** 2))


def to_pose(x, y, yaw, z=0.):
    return {"x": x, "y": y, "z": z, "q_x": 0., "q_y": 0., "q_z": math.sin(yaw / 2), "q_w": math.cos(yaw / 2)}


def read_pcd(path):
    """原厂存的是 float32 的 x y z，binary 编码。"""
    with open(path, "rb") as f:
        header = {}
        while "DATA" not in header:
            line = f.readline(1024).decode("ascii", "replace").split()
            if not line or len(header) > 40:
                raise Refused("地图文件头无法识别")
            header[line[0]] = line[1:]
        fields, sizes = header.get("FIELDS", []), list(map(int, header.get("SIZE", [])))
        counts = list(map(int, header.get("COUNT", ["1"] * len(sizes))))
        if header["DATA"] != ["binary"] or not all(k in fields for k in "xyz") or len(sizes) != len(fields):
            raise Refused("地图文件的编码不支持合并")
        stride = sum(a * b for a, b in zip(sizes, counts))
        raw = np.frombuffer(f.read(), np.uint8)
    raw = raw[:len(raw) // stride * stride].reshape(-1, stride)
    at = [sum(a * b for a, b in zip(sizes[:i], counts[:i])) for i in map(fields.index, "xyz")]
    points = np.concatenate([raw[:, k:k + 4] for k in at], 1).copy().view("<f4").reshape(-1, 3)
    return points[np.isfinite(points).all(1)]


def write_pcd(path, points):
    points = np.asarray(points, "<f4")
    with open(path, "wb") as f:
        f.write(("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                 "WIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n" % (len(points), len(points))).encode())
        f.write(points.tobytes())


def from_lidar(points):
    """XT16 自己的坐标系 → 机身系。"""
    return points @ TURN.T.astype(points.dtype) + MOUNT.astype(points.dtype)


def to_lidar(body):
    """机身系 → XT16 自己的坐标系，仿真用来发出和真机一样的点云。"""
    return (body - MOUNT) @ TURN


def moved(points, pose, dz=0.):
    """平面位姿作用到 N×3 的点上。"""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.stack([pose[0] + c * points[:, 0] - s * points[:, 1], pose[1] + s * points[:, 0] + c * points[:, 1],
                     points[:, 2] + dz], 1)


def grounded(points, ground):
    """按实测的地面校平高度：两路雷达各有几厘米偏差。地面点太少就保持原样。"""
    z = points[np.abs(points[:, 2] - ground) < .1, 2]
    if len(z) < 80:
        return points
    counts, edges = np.histogram(z, 10, (ground - .1, ground + .1))
    found = np.median(z[np.abs(z - edges[np.argmax(counts)] - .01) < .03])
    return points + np.array([0., 0., ground - found], points.dtype)


def upright(points, roll, pitch):
    """扣掉机身的俯仰和侧倾。站着也有一两度，不扣的话四米外的地面会差十几厘米。"""
    cr, sr, cp, sp = (f(a) for a in (roll, pitch) for f in (math.cos, math.sin))
    return points @ np.array([[cp, sp * sr, sp * cr], [0., cr, -sr], [-sp, cp * sr, cp * cr]], points.dtype).T


class Out:
    """回复按序发出。位姿、画面、点云只留最新一份：链路慢时丢旧的，不堵住指令的回复。

    画面和点云很大，一口气塞进 ssh 会在网络缓冲区里排上几秒，后面的位姿和心跳回复都跟着迟到。
    所以电脑收到一份、回了 got，才发下一份大的。"""
    BULK = ("frame", "cloud", "around")
    PATIENCE = 2.                                         # 回执丢了也不能一直不发

    def __init__(self, stream, lost):
        self.stream, self.lost = stream, lost
        self.replies, self.latest = collections.deque(), collections.OrderedDict()
        self.ready = threading.Condition()
        self.paced, self.sent, self.seen, self.sent_at = False, 0, 0, 0.
        threading.Thread(target=self.run, daemon=True).start()

    def send(self, item, latest=None):
        with self.ready:
            if latest:
                self.latest[latest] = item
            else:
                self.replies.append(item)
            self.ready.notify()

    def got(self, number):
        with self.ready:
            self.paced, self.seen = True, max(self.seen, int(number))
            self.ready.notify()

    def pick(self):
        """下一条要发的；没有能发的返回 None。先回复，再位姿和状态，最后才是大的。"""
        if self.replies:
            return self.replies.popleft()
        clear = not self.paced or self.seen >= self.sent or time.monotonic() - self.sent_at > self.PATIENCE
        key = next((k for k in self.latest if k not in self.BULK), next(iter(self.latest), None) if clear else None)
        if key is None:
            return None
        item = self.latest.pop(key)
        if key in self.BULK:
            self.sent, self.sent_at = self.sent + 1, time.monotonic()
            item = dict(item, n=self.sent)
        return item

    def run(self):
        while True:
            with self.ready:
                item = self.pick()
                while item is None:
                    self.ready.wait(.5)
                    item = self.pick()
            try:
                self.stream.write(json.dumps(item, separators=(",", ":"), ensure_ascii=False).encode() + b"\n")
                self.stream.flush()
            except (OSError, ValueError):
                self.lost.set()
                return


# 宇树 SDK ---------------------------------------------------------------------


def cloud_xyz(message, now=None):
    """PointCloud2 → N×3，去掉无效点和零点。

    给出 now（此刻的单调时钟）就连每个点各自的采样时刻一起返回；消息里没写或者明显不对，时刻为 None。"""
    offsets = {f.name: f.offset for f in message.fields if f.datatype == 7}
    if not all(k in offsets for k in "xyz") or message.is_bigendian or not message.point_step:
        return np.empty((0, 3), np.float32) if now is None else (np.empty((0, 3), np.float32), None)
    step, row = message.point_step, message.row_step or message.width * message.point_step
    raw = np.frombuffer(bytes(message.data), np.uint8)
    height = min(message.height, len(raw) // row) if row else 0
    raw = raw[:height * row].reshape(height, row)[:, :message.width * step].reshape(-1, step)
    xyz = np.concatenate([raw[:, offsets[k]:offsets[k] + 4] for k in "xyz"], 1).copy().view("<f4").reshape(-1, 3)
    with np.errstate(invalid="ignore", over="ignore"):
        keep = np.isfinite(xyz).all(1) & (np.abs(xyz) < 100).all(1) & ((xyz ** 2).sum(1) > .01)
    if now is None:
        return xyz[keep]
    age, when = time.time() - message.header.stamp.sec - message.header.stamp.nanosec * 1e-9, None
    if "time" in offsets and 0 < age < 1 and keep.any():
        after = raw[:, offsets["time"]:offsets["time"] + 4].copy().view("<f4").reshape(-1)[keep].astype(float)
        after = after * 1e-9 if after.max() > 1 else after            # XT16 写的是纳秒，机头雷达写的是秒
        if after.min() >= 0 and after.max() < .3:
            when = now - age + after
    return xyz[keep], when


def shrink(jpeg):
    """长宽各减半的小图，约为原图的七分之一。做不了就返回 None，照旧传原图。"""
    try:
        import cv2
        cv2.setNumThreads(1)
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
        return None if image is None else cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
    except Exception:
        return None


def dds_domain(interface):
    """只给回环仿真单独分域。原厂网卡始终用域 0。"""
    return int(os.environ.get("GO2_RUA_SIM_DOMAIN", "0")) if interface in ("lo", "lo0") else 0


class Dog:
    """真狗。"""
    name, fake = "Go2", False
    maps = os.path.expanduser("~/go2_nav_maps")    # 原厂服务写不进别的目录（错误 12），见 commissioning/README.md

    def __init__(self, interface):
        try:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
            from unitree_sdk2py.go2.sport.sport_client import SportClient
            from unitree_sdk2py.go2.video.video_client import VideoClient
            from unitree_sdk2py.rpc.client import Client
        except ImportError as error:
            raise Refused("拓展坞的 %s 缺少 unitree_sdk2py（%s）" % (sys.executable, error))
        self.interface = interface or find_interface()
        try:
            ChannelFactoryInitialize(dds_domain(self.interface), self.interface)
        except Exception as error:                    # SDK 只抛 Exception
            raise Refused("无法在网卡 %s 上启动 DDS（%s）" % (self.interface, error))
        self.subscriber = ChannelSubscriber
        self.loopback = self.interface in ("lo", "lo0")
        self.clients = {}
        self.last_motion = 0., None, None

        def slam():
            client = Client("slam_operate", False)
            client._SetApiVerson("1.0.0.1")
            for api in (1801, 1802, 1804, 1102, 1201, 1901):
                client._RegistApi(api, 0)
            return client

        def sport(timeout):
            client = SportClient()
            client.SetTimeout(timeout)
            client.Init()
            return client

        # 停止用单独的客户端，不和正在等待的指令共用超时设置。
        self.slam_rpc, self.pause_rpc = slam(), slam()
        self.sport, self.brake = sport(3.), sport(.5)
        self.video = VideoClient()
        self.video.SetTimeout(1.)
        self.video.Init()

    def start(self, driver):
        from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import PoseStamped_
        from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
        from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_, SportModeState_, WirelessController_

        def text(message):
            try:
                value = json.loads(message.data)
            except ValueError:
                return
            if isinstance(value, dict):
                driver.on_slam(value, time.monotonic())

        self.texts = []
        if self.loopback:
            def motion(message):
                serial, posture = json.loads(message.data)
                self.last_motion = time.monotonic(), serial, posture
            reader = self.subscriber("rt/rua_world/motion", String_)
            reader.Init(motion, 5)
            self.texts.append(reader)
        if driver.extras:
            try:
                from unitree_sdk2py.go2.vui.vui_client import VuiClient
                self.clients["light"] = VuiClient()
            except ImportError:
                pass
            try:
                from unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client import ObstaclesAvoidClient
                self.clients["avoid"] = ObstaclesAvoidClient()
            except ImportError:
                pass
            for client in self.clients.values():
                client.SetTimeout(.7)
                client.Init()
        for topic in ("rt/slam_info", "rt/slam_key_info"):
            reader = self.subscriber(topic, String_)
            reader.Init(text, 20)
            self.texts.append(reader)
        def track(m, t):
            driver.on_odom(Odom(t, *map(float, m.position), *map(float, m.imu_state.rpy)))
            if driver.archive:
                driver.archive.pose(m)
        self.poll("rt/sportmodestate", SportModeState_, 40, track)
        self.poll("rt/lowstate", LowState_, 1, lambda m, t: driver.on_battery(int(m.bms_state.soc)))
        self.poll("rt/wirelesscontroller", WirelessController_, 20, lambda m, t: driver.on_sticks(
            max(abs(m.lx), abs(m.ly), abs(m.rx), abs(m.ry))))
        # 原厂位姿是雷达扫完、算完才发的，转身时这一两百毫秒就是好几度。消息头里有采样时刻，用它量出晚了多少。
        try:
            from unitree_sdk2py.idl.nav_msgs.msg.dds_ import Odometry_
        except ImportError:
            Odometry_ = None
        for topic in ("rt/unitree/slam_mapping/odom", "rt/unitree/slam_relocation/odom") if Odometry_ else ():
            reader = self.subscriber(topic, Odometry_)
            reader.Init(lambda m: driver.on_stamp(time.time() - m.header.stamp.sec - m.header.stamp.nanosec * 1e-9), 5)
            self.texts.append(reader)
        def lidar(message, t):
            points, when = cloud_xyz(message, t)
            driver.on_lidar(points, t, when)
            if driver.archive:
                driver.archive.laser(message)
        self.poll("rt/unitree/slam_lidar/points", PointCloud2_, 10, lidar)
        self.poll("rt/unitree/slam_mapping/points", PointCloud2_, 2, lambda m, t: driver.on_mapped(cloud_xyz(m), t),
                  lambda: driver.map_started if driver.need_mapped(time.monotonic()) else None)
        chin = {}                                     # 机头自带雷达的里程计位姿
        self.poll("rt/utlidar/robot_pose", PoseStamped_, 20, lambda m, t: chin.update(t=t, pose=m.pose))

        def deskewed(message, t):
            if t - chin.get("t", 0) < .5:
                driver.on_chin(into_body(cloud_xyz(message), chin["pose"]), t)
        self.poll("rt/utlidar/cloud_deskewed", PointCloud2_, 4, deskewed)

    def poll(self, topic, kind, hz, handle, wanted=None):
        """按需取最新一帧。Python 解一帧点云要几十毫秒，逐帧回调会占满一个核。"""
        reader = self.subscriber(topic, kind)
        reader.Init()

        def loop():
            active, offset = None, None
            while True:
                began = time.monotonic()
                demand = True if wanted is None else wanted()
                if not demand:
                    active = None
                elif wanted is not None and active != demand:
                    # 暂停读取不会清空 DDS 历史。切换到备用源时先读到队列为空，
                    # 一批有限次，避免连续发布时在这里独占 CPU。
                    for _ in range(16):
                        if reader.Read(.001) is None:
                            active = demand
                            break
                    if active != demand or wanted() != demand:
                        active = None
                        time.sleep(.01)
                        continue
                if demand:
                    sample = reader.Read(1.)
                    now = time.monotonic()
                    if wanted is not None and wanted() != demand:
                        active = None                        # 在 Read 阻塞时停图或切换了地图
                        continue
                    stamp = getattr(getattr(sample, "header", None), "stamp", None)
                    stale = False
                    if wanted is not None and stamp is not None and (stamp.sec or stamp.nanosec):
                        # 只比较同一发布者的相对延迟，不拿仿真时间去减电脑壁钟。
                        lag = now - (stamp.sec + stamp.nanosec * 1e-9)
                        offset = lag if offset is None else min(offset, lag)
                        stale = lag - offset > 1.5
                    if not stale and sample is not None and hasattr(sample, "__dataclass_fields__"):
                        try:
                            handle(sample, now)
                        except (ValueError, IndexError, TypeError):
                            pass
                time.sleep(max(.002, began + 1 / hz - time.monotonic()))
        threading.Thread(target=loop, daemon=True, name=topic).start()

    def modules(self, launch):
        """原厂 SLAM 和雷达驱动不会自己启动。返回仍没在运行的模块。

        启动后就让它们留着：电脑断线重连时建图还在继续，可以用 adopt 接着用。
        """
        missing = []
        for name in ("xt16_driver", "unitree_slam"):
            if subprocess.call(["pgrep", "-x", name], stdout=subprocess.DEVNULL) == 0:
                continue
            path = "%s/bin/%s" % (MODULE, name)
            if launch and os.access(path, os.X_OK):
                env = dict(os.environ, LD_LIBRARY_PATH="%s/lib:/unitree/lib" % MODULE)
                subprocess.Popen([path], cwd=MODULE + "/bin", env=env, stdin=subprocess.DEVNULL, start_new_session=True,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                missing.append(name)
        return missing

    def slam(self, api, data, timeout, client=None):
        client = client or self.slam_rpc
        client.SetTimeout(timeout)
        code, text = client._Call(api, json.dumps({"data": data}))
        if code:
            raise Refused("原厂 SLAM 没有响应 %d（错误 %s），请确认 unitree_slam 在运行" % (api, code))
        try:
            reply = json.loads(text)
        except (TypeError, ValueError):
            raise Refused("原厂 SLAM 对 %d 的回复无法识别" % api)
        if reply.get("succeed") is not True or reply.get("errorCode"):
            raise Refused("原厂 SLAM 拒绝了 %d：%s（%s）" % (api, reply.get("info") or "没有说明", reply.get("errorCode")))
        return reply.get("data")

    def pause_nav(self):
        self.slam(1201, {}, 2., self.pause_rpc)

    def move(self, vx, vy, wz):
        return self.sport.Move(vx, vy, wz)

    def stop_move(self):
        return self.brake.StopMove()

    def gesture(self, name):
        action = getattr(self.sport, GESTURES[name], None)
        return action() if action else 3203

    def remote(self, active):
        return self.clients["avoid"].UseRemoteCommandFromApi(active)

    def avoid_move(self, vx, vy, wz):
        return self.clients["avoid"].Move(float(vx), float(vy), float(wz))

    def balance(self):
        return self.sport.BalanceStand()

    def feedback(self):
        at, serial, posture = self.last_motion
        return (serial, posture) if time.monotonic() - at < .35 else (None, None)

    def device(self, name, value=None):
        client = self.clients.get(name)
        if client is None:
            return 3203, None
        write, read = ((client.SetBrightness, client.GetBrightness) if name == "light"
                       else (client.SwitchSet, client.SwitchGet))
        if value is not None:
            code = write(value)
            if code:
                return code, None
        return read()

    def image(self):
        code, data = self.video.GetImageSample()
        data = bytes(data) if code == 0 and data else b""
        return data if data.endswith(b"\xff\xd9") else None       # 偶尔只传来半张，没有结束标记


def into_body(points, p):
    """里程计系的点 → 机身系。"""
    x, y, z, w = p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return (points - np.array([p.position.x, p.position.y, p.position.z])) @ R


def find_interface():
    """拓展坞上接 Go2 内网 192.168.123.0/24 的那块网卡。"""
    try:
        text = subprocess.run(["ip", "-o", "-4", "addr"], stdout=subprocess.PIPE, timeout=3).stdout.decode()
    except (OSError, subprocess.TimeoutExpired):
        text = ""
    match = re.search(r"^\d+:\s+(\S+)\s+inet 192\.168\.123\.", text, re.M)
    if not match:
        raise Refused("没有找到 192.168.123.x 的网卡，请确认在拓展坞上运行，或指定 interface")
    return match.group(1)


# 驱动 -------------------------------------------------------------------------


class Driver:
    def __init__(self, dog, stream, motion=False, speed=.2, lock=LOCK, body=.277, extras=False, narrow=False):
        self.dog, self.motion, self.lock = dog, motion, lock
        self.sim = dog.fake or getattr(dog, "loopback", False)
        self.extras = self.sim or extras
        self.narrow_enabled = self.sim or (extras and narrow)
        self.crossing = None
        self.redirect = None
        self.accept_redirect = False
        self.route_lock = threading.Lock()
        self.last_posture = None
        self.height_candidate = None
        self.scan_lock = threading.Lock()
        self.scan_after = -math.inf
        self.devices = {"light": None, "avoid": None}
        self.device_locks = {key: threading.Lock() for key in self.devices}
        self.speed = max(.1, min(.4, speed))
        self.low = LOW - body                             # 机身系里，比这还低的回波当成地面
        self.closed, self.halt, self.held = threading.Event(), threading.Event(), threading.Event()
        self.base = 0., 0., 0.                            # 本次建图的原点在整张地图里的位姿，接着旧图扩建时不为零
        self.fresh_map((0., 0., 0.))
        self.around_at = self.look_until = 0.
        self.out = Out(stream, self.closed)
        self.mode, self.file = "idle", None
        self.fix = self.anchor = self.battery = self.error = None
        self.track = collections.deque(maxlen=120)        # 最近约 3 秒的里程计
        self.lidar = self.chin = (0., None)               # (时刻, 机身系的点)
        self.facing = 0., None                            # 最近一帧扫到了正前方的 XT16 点云
        self.map_started = self.swept_at = self.shown_at = self.camera_at = 0.
        self.whole = 0.                                   # 一整圈雷达有多少点
        self.sticks_at = 0.
        self.rings = collections.deque(maxlen=20)
        self.lags = collections.deque(maxlen=15)
        self.small, self.shots = False, collections.OrderedDict()      # 只传小图时，最近几秒的原图：编号 → JPEG
        self.rgbd, self.delay = False, 0.
        self.archive = globals().get("ARCHIVE") if not dog.fake else None
        self.depth_pipe, self.times = None, {}
        self.arrivals = collections.deque(maxlen=20)
        self.arrival_count = 0
        self.heard = time.monotonic()
        self.fps = 2.
        self.busy = threading.Lock()
        self.missing = []
        self.moved = self.acting = False                  # 本次连接发过运动指令；现在正在走
        self.lock_read = 0.

    def fresh_map(self, base, shift=None):
        self.base = tuple(base)
        self.shift = tuple(shift or base)                 # 原厂建图坐标 → 我们的地图。原厂没滑过时就是 base
        self.slipped, self.slips = None, 0
        self.anchors = collections.deque()                # 最近约 2 秒的 (时刻, anchor)
        self.seen = {}                                    # 干净雷达圈见过的格子 → 点，用来清理原厂地图

    def slipping(self, anchor, odom, t):
        """建图时原厂位姿能不能信。能信返回 False，滑掉的时候返回 True，先用里程计接着走。

        2026-12-24 19:07 真机：狗头扎在椅子下没动，原厂位姿 10 秒里漂出 1.8 米、转了 90 度，整张图叠成几层。
        等它重新稳住，把错开的那一截算进 shift，再接着用它。"""
        here = odom.x, odom.y, odom.yaw

        def near(a, b, limit):
            a, b = compose(a, here), compose(b, here)
            return math.dist(a[:2], b[:2]) <= limit[0] and abs(wrap(a[2] - b[2])) <= limit[1]

        while len(self.anchors) > 1 and t - self.anchors[1][0] > 2.:
            self.anchors.popleft()
        if self.slipped is None:
            if not self.anchors or near(anchor, self.anchors[0][1], SLIP):
                self.anchors.append((t, anchor))
                return False
            self.anchor = self.anchors[0][1]
            self.slipped, self.slips = t, self.slips + 1
            self.anchors.clear()
        self.anchors.append((t, anchor))
        if t - self.anchors[0][0] < 2. or not all(near(a, anchor, SETTLED) for _, a in self.anchors):
            return True
        self.shift = compose(compose(self.anchor, inverse(anchor)), self.shift)
        self.slipped = None
        self.anchors.clear()
        self.anchors.append((t, self.anchor))
        return True                                       # 这一条还是旧坐标，下一条起用新的 shift

    # 传感器回调

    def on_slam(self, message, t):
        data = message.get("data")
        if not isinstance(data, dict):
            return
        kind = message.get("type")
        if kind == "robot_data" and isinstance(data.get("batteryPower"), (int, float)) and self.battery is None:
            self.battery = data["batteryPower"]
        elif kind == "task_result":
            self.arrival_count += 1
            self.arrivals.append((self.arrival_count, data.get("is_arrived") is True and not message.get("errorCode")))
        # 建图时类型是 mapping_info，定位后是 pos_info，两者都带 currentPose。
        elif isinstance(data.get("currentPose"), dict) and not message.get("errorCode"):
            p = data["currentPose"]
            try:
                values = [float(p[k]) for k in ("x", "y", "z", "q_x", "q_y", "q_z", "q_w")]
            except (KeyError, TypeError, ValueError):
                return
            if not all(map(math.isfinite, values)) or not .9 < math.hypot(*values[3:5], *values[5:]) < 1.1:
                return
            if self.mode == "mapping" and kind == "pos_info":        # 刚切换到建图，还有上一张图的位姿没发完
                return
            name = os.path.basename(str(data.get("address") or data.get("pcdName") or ""))
            x, y, yaw = values[0], values[1], yaw_of(p)
            if self.mode == "mapping":
                x, y, yaw = compose(self.shift, (x, y, yaw))
            odom, at = self.odom, t
            if odom and t - odom.t < .3:                 # 这个位姿说的是 lag 之前，用里程计补上之后走的这一小段
                anchor = compose((x, y, yaw), inverse(self.odom_at(t - self.lag)))
                if self.mode == "mapping" and self.slipping(anchor, odom, t):
                    return
                self.anchor = anchor
                (x, y, yaw), at = compose(self.anchor, (odom.x, odom.y, odom.yaw)), odom.t
            self.fix = Fix(t, x, y, values[2], yaw, name)
            if self.mode == "mapping" or self.located:
                self.show("slam", x, y, yaw, at)

    def on_stamp(self, lag):
        if 0 <= lag < 1:                                 # 仿真的时钟对不上，就当没有延迟
            self.lags.append(lag)

    @property
    def lag(self):
        lags = sorted(self.lags)
        return lags[len(lags) // 2] if lags else 0.

    def odom_at(self, t):
        """t 时刻的里程计 (x, y, yaw)，按时间插值。"""
        track = list(self.track)
        for a, b in zip(reversed(track[:-1]), reversed(track)):
            if a.t <= t:
                k = min(1., max(0., (t - a.t) / max(b.t - a.t, 1e-6)))
                return a.x + (b.x - a.x) * k, a.y + (b.y - a.y) * k, a.yaw + wrap(b.yaw - a.yaw) * k
        return track[0].x, track[0].y, track[0].yaw

    def on_odom(self, odom):
        if not self.sim:
            self.observe_height(odom)
        self.track.append(odom)
        # 建图时原厂位姿中断，就从最后一次对齐处用里程计接着走，并如实标明来源。导航从不使用它。
        if (self.mode == "mapping" and self.anchor and odom.t - self.shown_at > .06
                and (self.slipped is not None or not self.fix or odom.t - self.fix.t > 1.)):
            self.show("odom", *compose(self.anchor, (odom.x, odom.y, odom.yaw)), odom.t)

    def change_posture(self, posture, at):
        # 两路雷达和里程计各有一个回调线程。已经在解码的旧圈也不能填回缓存。
        with self.scan_lock:
            self.scan_after = at
            self.rings.clear()
            self.facing = self.lidar = self.chin = (0., None)
            self.whole = 0.
            self.height_candidate = None
            self.last_posture = posture

    def observe_height(self, odom):
        """真机 sportmodestate.position[2]。动作过程不推断，坐姿仍由动作和遥控接管决定。"""
        if self.mode == "gesture" or self.last_posture == "sitting":
            self.height_candidate = None
            return
        t, z = odom.t, odom.z
        if not math.isfinite(z) or (self.odom and not 0 < t - self.odom.t <= .2):
            self.height_candidate = None
            if self.last_posture == "standing":
                self.last_posture = None
            if not math.isfinite(z):
                return
        target = "lying" if z < .22 else "standing" if z > .25 else None
        candidate = self.height_candidate
        if not target or target == self.last_posture:
            self.height_candidate = None
        elif not candidate or candidate[0] != target:
            self.height_candidate = target, t
        elif t - candidate[1] >= .5:
            self.change_posture(target, t)

    def on_battery(self, percent):
        self.battery = percent

    def on_sticks(self, value):
        if value > .35:
            self.sticks_at = time.monotonic()
            if not self.sim:
                if self.last_posture != "lying":
                    self.last_posture = None
                self.height_candidate = None
                self.rings.clear()

    def on_chin(self, body, t):
        with self.scan_lock:
            if t <= self.scan_after or self.mode == "gesture" or self.posture in ("lying", "sitting"):
                return
            self.chin = t, body

    def on_lidar(self, points, t, when=None):
        body = from_lidar(points)
        with self.scan_lock:
            if t <= self.scan_after or self.mode == "gesture" or self.posture in ("lying", "sitting"):
                return  # 趴坐期间不沿用站立时的雷达外参
            self.lidar = t, body
            self.rings.append((t, body))
            # 真机约四成的帧只有小半圈。没扫到正前方的帧里前方没有点，不代表前方没有障碍。
            if np.count_nonzero(np.abs(body[:, 1]) < body[:, 0]) >= 60:
                self.facing = t, body
            self.whole = max(len(body), .98 * self.whole)
        if self.mode == "mapping" and t - self.swept_at > .45 and len(body) > .7 * self.whole:
            self.sweep(body, t, when)
        if (self.mode == "navigating" and self.acting or self.mode == "idle" and t < self.look_until) and t - self.around_at > .3:
            self.around(t)

    def sweep(self, body, t, when):
        """建图用的一整圈雷达，每个点按各自的采样时刻放到地图上，狗走着、转着也不扭曲。

        不用原厂转好坐标的那一路：它一圈只剩两百来个点，也没扣掉机身的倾斜。"""
        track = np.array([(o.t, o.x, o.y, o.yaw, o.roll, o.pitch) for o in list(self.track)])
        if not self.anchor or len(track) < 2:
            return
        self.swept_at = t
        pick = np.random.default_rng().permutation(len(body))[:MOST]
        body, when = body[pick], np.full(len(pick), t - self.lag) if when is None else when[pick]
        track[:, 3:] = np.unwrap(track[:, 3:], axis=0)
        x, y, yaw, roll, pitch = (np.interp(when, track[:, 0], track[:, k]) for k in range(1, 6))
        # 四足行走时一圈内的俯仰和侧倾也会改变，取整圈平均会把直墙和地面扭成波浪。
        cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
        bx, by, bz = body.T
        level = sr * by + cr * bz
        body = np.column_stack((cp * bx + sp * level, cr * by - sr * bz, cp * level - sp * bx))
        c, s = np.cos(yaw), np.sin(yaw)
        points = np.stack([x + c * body[:, 0] - s * body[:, 1], y + s * body[:, 0] + c * body[:, 1], body[:, 2]], 1)
        middle = float(when.mean())
        anchor = self.anchor
        points = moved(points, anchor)
        cells, first = np.unique(np.floor(points / VOXEL).astype(int), axis=0, return_index=True)
        if self.seen is not None:
            for cell, k in zip(map(tuple, cells.tolist()), first):
                self.seen.setdefault(cell, points[k])
        self.cloud(points, middle, origin=compose(anchor, self.odom_at(middle)))

    def need_mapped(self, t):
        return (self.mode == "mapping" and t > self.scan_after and self.posture not in ("lying", "sitting")
                and t - max(self.map_started, self.swept_at) > 1.5)

    def on_mapped(self, points, t):
        """原始雷达断了才用原厂转好坐标的点。"""
        if len(points) and self.slipped is None and self.need_mapped(t):
            self.cloud(moved(points, self.shift), t)

    def around(self, t):
        """导航途中把狗身边的回波换到地图上发给电脑，用来发现地图里没有的障碍。转得快时位姿对不齐，不发。"""
        recent = [o for o in list(self.track) if t - o.t < .35]
        if not self.anchor or not self.located or len(recent) < 2:
            return
        now = recent[-1]
        if abs(wrap(now.yaw - recent[0].yaw)) > .25 * (now.t - recent[0].t) + .02:
            return
        fresh = [p for at, p in (self.lidar, self.chin) if p is not None and t - at < .4]
        if not fresh:
            return
        # 高度和建图时一样只从机身量起。原厂定位的 z 在真机上会差十几厘米，加上它整片地面都成了障碍。
        points = np.concatenate([grounded(upright(p, now.roll, now.pitch), self.low - LOW) for p in fresh])
        own = (points[:, 0] < .42) & (np.abs(points[:, 1]) < .3)          # 可能是狗自己的头和腿
        points = points[~own & (np.hypot(points[:, 0], points[:, 1]) < 3.) & (points[:, 0] > -.2)]
        if len(points):
            self.around_at = t
            here = compose(self.anchor, (now.x, now.y, now.yaw))
            self.cloud(moved(points, here), t, "around", here)

    # 状态

    @property
    def odom(self):
        return self.track[-1] if self.track else None

    @property
    def located(self):
        return bool(self.file and self.fix and time.monotonic() - self.fix.t < 1.5
                    and self.fix.name in ("", self.file, self.file[:-4]))

    def show(self, source, x, y, yaw, t):
        self.shown_at, self.position = t, (x, y, yaw)
        odom = self.odom
        self.source = source
        self.out.send({"event": "pose", "t": t, "x": x, "y": y, "yaw": yaw, "source": source,
                       "rpy": [odom.roll, odom.pitch, odom.yaw] if odom else None}, "pose")

    position, source = None, None

    def cloud(self, points, t, kind="cloud", origin=None):
        if len(points) > MOST:
            points = points[np.random.default_rng().permutation(len(points))[:MOST]]
        self.out.send({"event": kind, "t": t, "origin": origin or self.position,
                       "grain": GRAIN, "xyz": base64.b64encode(np.rint(points / GRAIN).astype("<i2").tobytes()).decode()}, kind)

    def locked(self):
        """不能动的原因；可以动返回 None。每次运动前都重新读锁。"""
        if not self.motion:
            return "RUA 的运动开关没有打开"
        if not self.dog.fake and os.path.exists(self.lock):
            try:
                with open(self.lock) as f:
                    if json.load(f).get("motion_enabled") is not True:
                        return "拓展坞的运动锁关着"
            except (OSError, ValueError):
                return "读不到拓展坞的运动锁"
        return None

    def problems(self):
        now, found = time.monotonic(), []
        names = {"xt16_driver": "XT16 雷达驱动", "unitree_slam": "原厂 SLAM"}
        found += ["%s没有运行" % names.get(m, m) for m in self.missing]
        if now - self.lidar[0] > 2 and self.posture not in ("lying", "sitting"):      # 趴坐时本来就不用雷达
            found.append("没有收到 XT16 点云")
        if not self.odom or now - self.odom.t > 1:
            found.append("没有收到机身里程计")
        if self.fps and now - self.camera_at > 3:
            found.append("头部相机没有画面")
        if self.mode == "mapping" and self.slipped is not None:
            found.append("原厂建图的定位滑了，先用里程计接着走")
        elif self.mode == "mapping" and self.source == "odom":
            found.append("建图中没有收到原厂位姿，暂用里程计")
        if self.error:
            found.append(self.error)
        return found

    def state(self):
        reason = self.locked()
        return {"mode": self.mode, "file": self.file, "located": self.located, "battery": self.battery,
                "posture": self.posture, **self.devices, "shift": self.shift if self.mode == "mapping" else None,
                "motion": reason is None, "motion_reason": reason, "source": self.source, "problems": self.problems()}

    # 运动保护

    def odom_now(self):
        odom = self.odom
        if not odom or time.monotonic() - odom.t > .5:
            raise Refused("机身里程计中断，已停下")
        return odom

    def guard(self, since):
        if self.halt.is_set():
            raise Halted("操作者按了停止")
        if self.closed.is_set() or time.monotonic() - self.heard > HEARTBEAT:
            raise Refused("和电脑的连接中断，已停下")
        if self.sticks_at > since:
            raise Halted("检测到遥控器操作，已交还给人")
        if self.held.is_set():
            raise Blocked("前面的路被挡住了，已停下")
        if self.acting and self.mode != "gesture" and self.last_posture == "lying" and not self.sim:
            raise NotStanding(LYING_MESSAGE)
        if self.acting and time.monotonic() - self.lock_read > .4:       # 走到一半锁被关掉，也要停
            self.lock_read = time.monotonic()
            self.movable()

    def front(self):
        """机身前方通道里最近的障碍；没有障碍返回无穷大。两路雷达都没有新点云时不作判断。"""
        now, best, fresh = time.monotonic(), math.inf, False
        for t, p in (self.facing, self.chin):
            if p is None or now - t > 1.:
                continue
            fresh = True
            ahead = p[(np.abs(p[:, 1]) < SIDE) & (p[:, 0] > .40) & (p[:, 2] > self.low) & (p[:, 2] < .8), 0]
            if len(ahead) >= 3:
                best = min(best, float(np.partition(ahead, 2)[2]))     # 第三近的点，单个噪点不算
        if not fresh:
            raise Refused("没有新鲜的雷达点云，不能判断前方是否有障碍")
        return best

    def still(self, timeout=3.):
        """静止时速度读数不为零，所以看位置是否还在变。"""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            time.sleep(.1)
            now = time.monotonic()
            recent = [o for o in list(self.track) if now - o.t < .7]
            if (len(recent) > 3 and now - recent[-1].t < .3 and recent[-1].t - recent[0].t > .4
                    and all(math.hypot(o.x - recent[-1].x, o.y - recent[-1].y) < .02
                            and abs(wrap(o.yaw - recent[-1].yaw)) < .035 for o in recent)):
                return True
        return False

    def settle(self, seconds=1., wait=6.):
        """只读。先在本机判稳，再等一帧更新的里程计，绝不清除停止信号。"""
        if not (0 < seconds <= 2.5 and 0 < wait <= 30.):
            raise Refused("停稳观察时长超出范围")
        began = time.monotonic()
        mark = None
        while time.monotonic()-began < wait:
            if self.halt.is_set() or self.closed.is_set():
                break
            now = time.monotonic()
            # 沿用 still 的 0.7 秒窗口、最小跨度和阈值。长观察补留采样间隔。
            recent = [o for o in list(self.track) if 0 <= now-o.t < max(.7, seconds+.1)]
            if len(recent) > 3 and not self.acting:
                last = recent[-1]
                span = last.t-recent[0].t
                if (last.t >= began and now-last.t < .3 and span > .4 and span >= seconds
                        and all(0 < b.t-a.t < .3 for a, b in zip(recent, recent[1:]))
                        and all(math.hypot(o.x-last.x, o.y-last.y) < .02
                                and abs(wrap(o.yaw-last.yaw)) < .035 for o in recent)):
                    if mark is None:
                        mark = last.t
                    elif last.t > mark:
                        odom = (last.x, last.y, last.yaw)
                        anchor = self.anchor
                        pose = None
                        if anchor and (self.mode == "mapping" or self.located) and now-self.shown_at < 1.5:
                            pose = compose(anchor, odom)
                        if self.halt.is_set() or self.closed.is_set() or self.acting:
                            break
                        return dict(still=True, t=mark, pose_t=last.t, pose=pose, odom=odom,
                                    elapsed=now-began)
                    time.sleep(.025)
                    continue
            mark = None
            time.sleep(.05)
        return {"still": False}

    def brake(self):
        if self.crossing is not None:
            with contextlib.suppress(Exception):
                self.dog.avoid_move(0., 0., 0.)
        for _ in range(3):
            if self.dog.stop_move() == 0:
                return True
            time.sleep(.05)
        return False

    def stop(self):
        """立即停下，独立于正在执行的指令。锁只管能不能动：只要是我们让它动的，锁关着也照样制动。"""
        self.halt.set()
        notes = []
        if self.moved or not self.locked():
            try:
                self.dog.pause_nav()
            except Refused as error:
                if self.mode == "navigating":
                    notes.append(str(error))
            if not self.brake():
                notes.append("StopMove 没有得到确认")
        still = self.still()
        if not still:
            raise Refused("不能确认狗已停稳，请用遥控器接管。" + "；".join(notes))
        return {"still": still}

    def hold(self, review=False):
        """电脑发现剩下的路被挡住：让正在走的这一段停下来，好重新规划。"""
        if self.acting or review:      # 指令已收到、工作线程尚未 set_off 也要拦下
            self.held.set()
        return {}

    # 指令

    def map_start(self, base=(0., 0., 0.)):
        self.require_standing()
        if self.mode != "idle":
            raise Refused("正在执行其他任务")
        self.missing = self.dog.modules(True)
        deadline = time.monotonic() + 12                  # 模块刚启动时点云要等几秒
        while time.monotonic() - self.lidar[0] > 1.5:
            self.require_standing()
            if time.monotonic() > deadline:
                raise Refused("没有收到 XT16 点云，请检查雷达供电和驱动")
            self.guard(math.inf)
            time.sleep(.2)
        self.require_standing()
        self.file = self.fix = self.anchor = self.position = self.source = None
        self.dog.slam(1801, {"slam_type": "indoor"}, 10.)
        odom = self.odom
        self.fresh_map(base)
        # 原厂地图的原点就是开始建图的位置
        self.anchor = compose(self.base, inverse((odom.x, odom.y, odom.yaw))) if odom else None
        self.map_started, self.swept_at = time.monotonic(), 0.
        self.mode = "mapping"
        return {}

    def map_cancel(self):
        if self.mode == "mapping":
            self.dog.slam(1901, {}, 5.)
            self.mode, self.position = "idle", None
        return {}

    def map_save(self):
        if self.mode != "mapping":
            raise Refused("还没有开始建图")
        os.makedirs(self.dog.maps, mode=0o700, exist_ok=True)
        name = "map-%s.pcd" % uuid.uuid4().hex
        path = os.path.join(self.dog.maps, name)
        pose = self.position
        self.dog.slam(1802, {"address": path}, 25.)
        size, deadline = -1, time.monotonic() + 15        # 回包先到，文件可能还在写
        while True:
            now = os.path.getsize(path) if os.path.exists(path) else 0
            if now and now == size:
                break
            if time.monotonic() > deadline:
                raise Refused("原厂 SLAM 接受了存图，但没有写出地图文件")
            size = now
            time.sleep(.3)
        self.mode = "idle"
        if self.slips and self.seen is not None:
            size = self.scrub(path)
        return {"file": name, "size": size, "pose": pose, "slips": self.slips}

    def scrub(self, path):
        """原厂滑过，它存的图里就混着错位的一份。只留干净雷达圈也见过的点，缺的用雷达圈补上。"""
        def near(a, b):
            """a 的每个点，相邻的格子里有没有 b。"""
            code = lambda cell: (cell + 5000) @ np.array([10 ** 8, 10 ** 4, 1])
            have = np.unique(code(np.floor(b / VOXEL).astype(np.int64)))
            cell, hit = np.floor(a / VOXEL).astype(np.int64), np.zeros(len(a), bool)
            for step in np.ndindex(3, 3, 3):
                hit |= np.isin(code(cell + np.array(step) - 1), have)
            return hit
        mine = moved(np.array(list(self.seen.values())).reshape(-1, 3), inverse(self.base))
        theirs = read_pcd(path)
        if len(mine) < 1000:
            return os.path.getsize(path)
        kept = theirs[near(theirs, mine)]
        points = np.concatenate([kept, mine[~near(mine, kept)]]) if len(kept) else mine
        write_pcd(path + ".part", points)
        os.replace(path + ".part", path)
        return os.path.getsize(path)

    def map_merge(self, old, new, pose, dz=0.):
        """把新建的一块按位姿并进旧地图，另存成一份。原厂没有续建接口，只能这样扩大地图。"""
        if not (MAP_NAME.fullmatch(old) and MAP_NAME.fullmatch(new)):
            raise Refused("地图文件名无效")
        a, b = (os.path.join(self.dog.maps, name) for name in (old, new))
        points = np.concatenate([read_pcd(a), moved(read_pcd(b), pose, dz).astype(np.float32)])
        first = np.unique(np.floor(points / .04).astype(np.int32), axis=0, return_index=True)[1]
        name = "map-%s.pcd" % uuid.uuid4().hex
        path = os.path.join(self.dog.maps, name)
        write_pcd(path, points[np.sort(first)])
        if os.path.exists(a + ".world"):           # 仿真靠它记住地图原点
            shutil.copy(a + ".world", path + ".world")
        for used in (b, b + ".world"):                               # 刚存的这一块已经并进去了
            if os.path.exists(used):
                os.remove(used)
        return {"file": name, "size": os.path.getsize(path)}

    def adopt(self, mapping=False, file=None, base=(0., 0., 0.), shift=None):
        """电脑断线重连后，接着用原厂 SLAM 里还在进行的建图或定位。接不上就要重新来。"""
        if self.mode != "idle":
            return {}
        self.fresh_map(base, shift)
        self.seen = None                                  # 断线前的雷达圈不在这里，不能拿来清理原厂地图
        if mapping:
            self.map_started, self.swept_at = time.monotonic(), 0.
            self.mode = "mapping"
        else:
            self.file = file
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if self.fix and time.monotonic() - self.fix.t < 1 and (mapping or self.located):
                return {}
            time.sleep(.1)
        self.mode, self.file = "idle", None
        raise Refused("原厂 SLAM 没有在继续%s" % ("建图" if mapping else "定位"))

    def map_read(self, file, offset, size=384 * 1024):
        if not MAP_NAME.fullmatch(file):
            raise Refused("地图文件名无效")
        with open(os.path.join(self.dog.maps, file), "rb") as f:
            f.seek(offset)
            return {"data": base64.b64encode(f.read(min(size, 1 << 20))).decode(), "size": os.fstat(f.fileno()).st_size}

    def localize(self, file, x, y, yaw):
        if self.mode != "idle":
            raise Refused("正在执行其他任务")
        if not MAP_NAME.fullmatch(file) or not os.path.exists(os.path.join(self.dog.maps, file)):
            raise Refused("拓展坞上没有这张地图")
        self.missing = self.dog.modules(True)
        self.mode, self.file = "localizing", None
        try:
            began = time.monotonic()
            self.fix = None
            self.dog.slam(1804, dict(to_pose(x, y, yaw), address=os.path.join(self.dog.maps, file)), 8.)
            self.file = file
            good, last = [], None
            while time.monotonic() - began < 20:
                self.guard(math.inf)
                time.sleep(.05)
                if not self.located or self.fix is last:
                    continue
                last = self.fix
                if math.hypot(last.x - x, last.y - y) > .8 or abs(wrap(last.yaw - yaw)) > math.radians(45):
                    good = []
                    continue
                good.append(last.t)
                if len(good) >= 3 and good[-1] - good[0] > .4:
                    return {"x": last.x, "y": last.y, "yaw": last.yaw}
            self.file = None
            raise Refused("在这张地图上没有稳定定位，请核对狗的位置和朝向")
        except Refused:
            self.file = None
            raise
        finally:
            self.mode = "idle"

    def movable(self):
        reason = self.locked()
        if reason:
            raise Refused(reason)

    def set_off(self):
        """发出运动指令之前调用。"""
        self.require_standing()
        self.movable()
        self.moved = self.acting = True
        self.lock_read = time.monotonic()

    def retarget(self, waypoints, crossings=(), tight=None):
        """只排队已规划的完整路线。下一次控制循环切换，旧导航仍在时不启动第二条运动线程。"""
        with self.route_lock:
            if not self.extras:
                raise Unsupported("真机途中换目标未启用")
            if not self.accept_redirect or not self.acting or self.halt.is_set() or not self.located:
                raise Refused("当前没有可切换的导航任务")
            if not waypoints or self.redirect:
                raise Refused("新路线为空或上一条路线尚未切换")
            if self.narrow_enabled and crossings and self.devices["avoid"] is not True:
                raise Refused("新路线需要窄处通行和原厂避障，保留原路线")
            self.redirect = waypoints, crossings, tight
        return {"retargeted": True}

    def navigating(self, began):
        self.guard(began)
        if not self.located:
            raise Refused("导航中丢失定位，已停下")
        if self.redirect:
            raise Rerouted()

    def navigate(self, waypoints, speed=None, crossings=(), tight=None):
        """tight 是过道路线，逐段标明窄不窄。原厂导航在窄处两侧要留多少说不准，这种路线全程自己走。"""
        self.movable()
        self.require_standing()
        if self.mode != "idle" or not self.located:
            raise Refused("还没有在当前地图上定位")
        began = time.monotonic()
        self.set_off()
        self.mode = "navigating"
        self.accept_redirect = True
        try:
            while True:
                try:
                    if tight:
                        self.lane([w[:2] for w in waypoints], waypoints[-1][2], tight, began)
                    else:
                        self.legs(waypoints, speed or self.speed, crossings, began)
                    with self.route_lock:
                        if self.redirect:
                            raise Rerouted()
                        self.accept_redirect = False
                    break
                except Rerouted:
                    with self.route_lock:
                        waypoints, crossings, tight = self.redirect
                        self.redirect = None
                    if self.narrow_enabled and any(g.get("first", g["index"]) == 0 for g in crossings):
                        self.dog.pause_nav()
            if not self.still():
                raise Refused("到达后没有停稳")
            self.guard(began)
            return {"x": self.fix.x, "y": self.fix.y, "yaw": self.fix.yaw}
        except BaseException:
            self.halt_motion()
            raise
        finally:
            with self.route_lock:
                self.accept_redirect = False
                self.mode, self.acting, self.redirect = "idle", False, None
            self.look_until = time.monotonic() + 3.

    def legs(self, waypoints, speed, crossings, began):
        gates = {g.get("first", g["index"]): g for g in crossings} if self.narrow_enabled else {}
        index = 0
        while index < len(waypoints):
            self.navigating(began)
            gate = gates.get(index)
            if gate:
                last = gate.get("last", index)
                try:
                    self.cross(gate, waypoints[last], began, len(waypoints), speed)
                except Blocked as error:
                    error.narrow = True
                    raise
                index = last+1
                continue
            if not self.narrow_enabled:
                # 原厂模式只核对已标注门的中线，不接管速度，不把家具当门。
                for door in crossings:
                    if door["index"] != index or door.get("door", "").startswith("gap-"):
                        continue
                    a = door["yaw"]
                    dx, dy = self.fix.x-door["center"][0], self.fix.y-door["center"][1]
                    side = abs(dy*math.cos(a) - dx*math.sin(a))
                    if (side > min(.14, max(.025, (door["width"]-.60)/2))
                            or abs(wrap(self.fix.yaw-a)) > min(.22, door["width"]*.16)):
                        raise Blocked("门 %s 前尚未对正，已停下" % door["door"])
            x, y, yaw = waypoints[index]
            if math.hypot(self.fix.x - x, self.fix.y - y) > SEGMENT - .5:
                raise Refused("航点之间超过原厂允许的 10 米")
            self.front()
            self.out.send({"event": "progress", "index": index, "count": len(waypoints)}, "progress")
            self.dog.slam(1102, {"targetPose": to_pose(x, y, yaw, self.fix.z), "mode": 1,
                                 "speed": speed}, 4.)
            # 上一段若是被暂停的，原厂收到新目标后先结束它并报一次“没有到达”，约 1 秒后才启动新的并回复。
            # 所以回复之后的结果才算数，否则会把刚启动的新任务又暂停掉，从此每次都走不了。
            self.arrive(x, y, yaw, self.arrival_count, began, index, len(waypoints))
            index += 1

    @contextlib.contextmanager
    def velocity_control(self, gate):
        if not self.read_device("avoid")["avoid"]:
            raise AvoidOff(gate)
        self.crossing = gate
        try:
            if self.dog.remote(True):
                raise Refused("无法接管原厂避障速度接口")
            yield
        finally:
            try:
                self.dog.avoid_move(0., 0., 0.)
            finally:
                self.crossing = None
                if self.dog.remote(False):
                    raise Refused("无法交还原厂避障速度控制，请现场确认")

    def _passage_points(self):
        now = time.monotonic()
        if self.devices["avoid"] is not True:
            raise Refused("无法确认原厂避障仍开启，已停下")
        if any(p is None or now-at > .65 for at, p in (self.facing, self.chin)):
            raise Refused("窄处雷达数据过期，已停下")
        o = self.odom_now()
        # 两路点已在机身系。按 NativeRobot.cloud 的边界先扣掉机身，再转到水平系。
        points = np.concatenate([self.facing[1], self.chin[1]])
        x, y, z = points.T
        own = (np.abs(x) <= .355) & (np.abs(y) <= .16) & (z >= -.19) & (z <= .15)
        return upright(points[~own], o.roll, o.pitch)

    def _turn_room(self, gate, along, across, margin):
        """门框即使漏扫也要算。残圈不作为四周空旷的依据。"""
        x, y, z = self._passage_points().T
        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        sectors = np.floor(np.arctan2(y[valid], x[valid])*6/math.pi).astype(int) % 12
        if np.any(np.bincount(sectors, minlength=12) < 3):
            raise Refused("窄处未扫全转身区域，已停下")
        edge = math.hypot(max(0., abs(along)-gate.get("half", .10)),
                          max(0., gate["width"]/2-abs(across)))
        radius = TURN_RADIUS + margin
        close = (z > self.low) & (z < .8) & (np.hypot(x, y) < radius)
        return edge >= radius and np.count_nonzero(close) < 3

    def passage_scan(self, turn, speed, shift, width):
        """先检查车身即将扫过的区域，再用通道方向上的两侧内沿修正中线。"""
        x, y, z = self._passage_points().T
        keep = (z > self.low) & (z < .8) & (x > -.42) & (x < 1.35)
        x, y = x[keep], y[keep]
        if not len(x):
            return None
        # 机头前的投影沿下一拍的运动方向移动；机身旁仍检查当前的半宽。
        drift = np.clip(shift / max(speed, .06), -.55, .55) * np.maximum(0., x-.31)
        stop_at = passage_stop(speed)
        if abs(turn) > .45:
            # 只原地转向时没有向前制动距离；旋转半径覆盖头、尾和四角。
            hit = np.hypot(x, y) < TURN_RADIUS
        else:
            hit = (x > -.20) & (x < stop_at) & (np.abs(y-drift) < half_width(speed, True))
        if np.count_nonzero(hit) >= 3:
            raise Blocked("窄处发现障碍，已停下", float(x[hit].min()))
        s, c = math.sin(turn), math.cos(turn)
        ahead, side = c*x+s*y, c*y-s*x
        # 同一纵向区间配对，避免用错开的两件家具估算一条不存在的中线。
        bins = np.floor((ahead+.3)/.18).astype(int)
        edges = []
        for sign in (1., -1.):
            values = np.full(10, np.inf)
            mask = (sign*side > .16) & (sign*side < .76) & (bins >= 0) & (bins < len(values))
            np.minimum.at(values, bins[mask], sign*side[mask])
            edges.append(values)
        left, right = edges
        good = (np.abs(left+right-width) < .115) & (left+right >= MIN_PASS-.04)
        if not good.any():
            return None
        return float(np.median((left[good]-right[good])*.5))

    def cross(self, gate, target, began, count, speed):
        if not self.narrow_enabled:
            raise Unsupported("真机窄处通行尚未启用，已停下")

        def current():
            if self.mode == "mapping":
                self.guard(began)
                return self.here()
            self.navigating(began)
            return self.fix.x, self.fix.y, self.fix.yaw

        width, axis = gate["width"], gate["yaw"]
        if width < MIN_PASS-1e-6:
            raise Refused("通道过窄，已停下")
        c, s = math.cos(axis), math.sin(axis)
        x0, y0 = gate["center"]
        end = (target[0]-x0)*c + (target[1]-y0)*s
        exit_side = (target[1]-y0)*c - (target[0]-x0)*s
        speed = min(speed, self.speed, CRAWL)
        half = gate.get("half", .10)
        runout = passage_stop(speed) + .04
        start = current()
        turns = abs(wrap(axis-start[2])) + abs(wrap(target[2]-axis))
        deadline = time.monotonic() + 12 + 3*math.dist(target[:2], start[:2])/speed + 2*turns/PASS_TURN
        told = 0.

        def position():
            px, py, yaw = current()
            dx, dy = px-x0, py-y0
            return dx*c+dy*s, dy*c-dx*s, yaw

        def command(vx, vy, turn, left, last):
            nonlocal told
            now = time.monotonic()
            if now > deadline or now-last > 4.:
                raise Blocked("窄处无法安全前进，已停下")
            wz = max(-PASS_TURN, min(PASS_TURN, 1.9*turn))
            if self.dog.avoid_move(vx, vy, wz):
                raise Refused("原厂避障速度接口拒绝了指令")
            if now-told > .2:
                told = now
                self.out.send({"event": "progress", "index": gate["index"], "count": count,
                               "left": round(left, 2), "narrow": {"width": round(width, 3),
                               "speed": round(math.hypot(vx, vy), 3)}}, "progress")
            time.sleep(.05)

        def advance(direction, goal, seeking=False):
            # direction 为沿通道轴的行进方向。去找转身位置时也只向机头前方走。
            heading = axis if direction > 0 else axis + math.pi
            limit = min(speed, .10) if seeking else speed
            best, last, shift = math.inf, time.monotonic(), 0.
            while True:
                along, across, yaw = position()
                left = direction*(goal-along)
                turn = wrap(heading-yaw)
                if abs(turn) > (.20 if seeking else .45):
                    raise Blocked("窄处未对正，已停下")
                middle = self.passage_scan(turn, limit, shift, width)
                if seeking:
                    # 转完还要能正向起步。离门框只够旋转时，收尾的前向停车区会扫到门边。
                    if self._turn_room(gate, along, across, .04) and direction*along >= half+runout:
                        return
                if left < .055:
                    if seeking:
                        raise Blocked("窄处没有转身空间，已停下")
                    return
                if left < best-.035:
                    best, last = left, time.monotonic()
                bias = -direction*across
                if middle is not None and abs(middle-bias) < .14:
                    bias += .65 * (middle-bias)
                if not seeking and (direction < 0 or along > half+.32):
                    bias = direction*(exit_side-across)
                forward = min(limit, .06 + .7*left)
                lateral = max(-.095, min(.095, 1.55*bias))
                vx = forward*math.cos(turn) - lateral*math.sin(turn)
                shift = forward*math.sin(turn) + lateral*math.cos(turn)
                scale = min(1., limit / max(.001, math.hypot(vx, shift)))
                shift *= scale
                command(vx*scale, shift, 0. if seeking else turn, abs(end-along), last)

        def align(goal, entering):
            nonlocal deadline
            along, across, yaw = position()
            tolerance = .45 if entering else .075
            error = abs(wrap(goal-yaw))
            if error <= tolerance:
                return False
            # 只有掉头且机身已经顺着通道时才能直行让出门框。横着或前方不明就停。
            direction = -1 if entering else 1
            heading = axis+math.pi if entering else axis
            reversing = abs(wrap(yaw-heading)) <= .20 and abs(wrap(goal-heading-math.pi)) <= .20
            # 刚从原地转为前进时，停车区在通道横向的最大投影也要避开门边。
            side = passage_stop(speed)*math.sin(.45) + half_width(speed, True)*math.cos(.45)
            near_edge = abs(along) < half+runout and width/2-abs(across) < side+.04
            moved = False
            if error > .20 and (not self._turn_room(gate, along, across, .01) or (reversing and near_edge)):
                waypoint = direction*(half+runout+.08)
                distance = direction*(waypoint-along)
                if not reversing or not 0 < distance <= 2.:
                    raise Blocked("窄处没有转身空间，已停下")
                deadline += 3*distance/min(speed, .10)
                advance(direction, waypoint, seeking=True)
                moved = True

            best, last = math.inf, time.monotonic()
            while True:
                along, across, yaw = position()
                turn = wrap(goal-yaw)
                if abs(turn) <= tolerance:
                    return moved
                # 按实际转向检查。转动中有新障碍，绝不再尝试挪车。
                self.passage_scan(turn, speed, 0., width)
                if error > .20 and not self._turn_room(gate, along, across, 0.):
                    raise Blocked("窄处转身区域出现障碍，已停下")
                if abs(turn) < best-.06:
                    best, last = abs(turn), time.monotonic()
                command(0., 0., turn, abs(end-along), last)

        with self.velocity_control(gate):
            if end-position()[0] >= .055:
                align(axis, entering=True)
                advance(1, end)
            if align(target[2], entering=False):
                # 出口还在窄段内：越过目标，在宽处掉头后正向走回原目标。
                advance(-1, end)
                align(target[2], entering=False)
            if math.dist(current()[:2], target[:2]) > .18:
                raise Blocked("窄段出口偏离目标，已停下")

    def arrive(self, x, y, yaw, marker, began, index, count):
        start = math.hypot(self.fix.x - x, self.fix.y - y)
        deadline = time.monotonic() + 20 + 4 * start / self.speed
        told = moved = issued = time.monotonic()
        anchor, reported = self.odom_now(), False
        while time.monotonic() < deadline:
            time.sleep(.05)
            self.navigating(began)
            now, odom = time.monotonic(), self.odom_now()
            far = math.hypot(self.fix.x - x, self.fix.y - y)
            step = math.hypot(odom.x - anchor.x, odom.y - anchor.y)
            if step > .06 or abs(wrap(odom.yaw - anchor.yaw)) > .09:
                forward = (odom.x - anchor.x) * math.cos(odom.yaw) + (odom.y - anchor.y) * math.sin(odom.yaw)
                anchor, moved = odom, now
                if forward > .05 and far > .3 and self.front() < NOSE:
                    raise Blocked("前方约 %.1f 米有障碍，已停下" % self.front(), self.front())
            for sequence, ok in list(self.arrivals):
                if sequence > marker:
                    marker = sequence
                    if ok:
                        reported = True
                    elif now - issued > 1.5:         # 更早的是上一段迟到的结果；真走不了由下面的停住判断兜底
                        raise Refused("原厂导航报告没有到达")
            if far < .5 and (reported or (now - moved > 3 and abs(wrap(self.fix.yaw - yaw)) < .35)):
                return
            if now - moved > 2.5 and far > .5 and self.front() < .8:     # 原厂自己先停住了
                raise Blocked("前方约 %.1f 米有障碍，已停下" % self.front(), self.front())
            if now - moved > 15:
                raise Blocked("停在距目标 %.1f 米处超过 15 秒，可能被挡住" % far)
            if now - told > .5:
                told = now
                self.out.send({"event": "progress", "index": index, "count": count, "left": round(far, 2)}, "progress")
        raise Refused("走向航点超时")

    def here(self):
        """建图时的当前位姿：最近一次原厂位姿加上之后的里程计。"""
        odom = self.odom_now()
        if self.mode != "mapping" or not self.anchor or time.monotonic() - self.shown_at > 1.5:
            raise Refused("建图位姿中断，已停下")
        return compose(self.anchor, (odom.x, odom.y, odom.yaw))

    def ahead_in(self, line, half):
        """沿 line（机身系里的横向偏移和朝向：off、turn）往前看，机身将扫过的通道里最近的障碍，
        和两侧都有东西时中线该往左挪多少（没有就是 None）。"""
        off, turn = line
        now, near, sides = time.monotonic(), math.inf, []
        s, c, fresh = math.sin(turn), math.cos(turn), False
        for (t, p), front in ((self.facing, 0.), (self.chin, .40)):       # 下巴雷达近处会扫到自己的头和前腿
            if p is None or now - t > 1.:
                continue
            fresh = True
            p = p[(p[:, 2] > self.low) & (p[:, 2] < .8) & (p[:, 0] > front)]
            # 一圈点云用上零点几秒，这期间狗又转了几度，一米外就差出十厘米。先换到现在的机身系。
            odom, then = self.odom_now(), self.odom_at(t - self.lag)
            x, y, _ = (moved(p, compose(inverse((odom.x, odom.y, odom.yaw)), then))).T
            along, side = c * x + s * y, c * y - s * x - off              # 换到路线上：往前多远、离中线多少
            drift = -off * np.exp(-np.maximum(0., along - .3) / .8)      # 狗正在往中线靠，照它要走的弧线看
            gap = np.abs(side - drift)
            hit = along[np.where(x > .40, gap < half, np.minimum(gap, np.abs(y)) < .165)]       # 机头两侧的只要没贴上就行
            if len(hit) >= 3:
                near = min(near, float(np.partition(hit, 2)[2]))
            sides.append((along, side))
        if not fresh:
            raise Refused("没有新鲜的雷达点云，不能判断前方是否有障碍")
        along, side = (np.concatenate(v) for v in zip(*sides))
        bins = np.floor((along - .4) / .2).astype(int)
        edges = []
        for sign in (1., -1.):
            values = np.full(5, np.inf)
            keep = (sign * side > .12) & (sign * side < .7) & (bins >= 0) & (bins < 5)
            np.minimum.at(values, bins[keep], sign * side[keep])
            edges.append(values)
        middle = (edges[0] - edges[1])[np.isfinite(edges[0] + edges[1])] / 2
        # 两侧大致平行于路线才谈得上中间。斜着走近过道口时量到的是桌子的前沿，照着偏会蹭到口子上的角。
        return near, float(np.median(middle)) if len(middle) >= 3 and np.ptp(middle) < .1 else None

    def face(self, goal, within, look, tight):
        """原地转到 goal。机身旁紧贴着东西时不硬转。"""
        spin, stuck, last = Spin(), time.monotonic(), None
        while True:
            _, _, yaw = look()
            now, turn = time.monotonic(), wrap(goal - yaw)
            if abs(turn) < within or spin.crossed(turn):
                return
            if last is None or abs(wrap(yaw - last)) > .06:
                last, stuck = yaw, now
            elif now - stuck > 4:
                raise Refused("狗没有动，请确认它已站立且没有被遥控器接管")
            if tight and abs(turn) > .2 and self.beside(turn) >= 3:
                raise Blocked("这里太窄，转不开身，已停下")
            code = self.dog.move(0., 0., spin.speed(turn, now, .7))
            if code:
                raise Refused("运动服务拒绝了指令（错误 %s）" % code)
            time.sleep(.05)

    def beside(self, turn):
        """原地转 turn 这么多，机身会扫到的回波有几个。

        真机静止和行走时，头顶雷达扫到的自己都在两侧 0.2 m 以内；下巴雷达看得到自己的前腿。"""
        now, count = time.monotonic(), 0
        for (t, p), own, nose in ((self.lidar, .24, .36), (self.chin, .30, 1.)):
            if p is None or now - t >= 1.:
                continue
            x, y, z = p.T
            keep = ((np.abs(y) > own) | (np.abs(x) > nose)) & (np.hypot(x, y) < SWING_CLEAR + .02) & (z > self.low) & (z < .3)
            x, y = x[keep, None], y[keep, None]
            angles = np.linspace(0., turn, math.ceil(abs(turn) / .08) + 1)
            c, s = np.cos(angles), np.sin(angles)
            count += int(np.count_nonzero(((np.abs(c * x + s * y) < .36) & (np.abs(c * y - s * x) < .175)).any(1)))
        return count

    def lane(self, path, yaw, tight, began):
        """沿折线走，窄的几段贴着两侧的中间走。返回前已停稳在终点附近并转到 yaw；路上有障碍抛 Blocked。"""
        def look():
            if self.mode == "mapping":
                self.guard(began)
            else:
                self.navigating(began)
            odom = self.odom_now()
            return self.here() if self.mode == "mapping" else compose(self.anchor, (odom.x, odom.y, odom.yaw))

        points = [list(look()[:2]), *(list(p[:2]) for p in path)]
        tight = [True] * (len(path) - len(tight)) + list(tight)
        total = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
        deadline, told = time.monotonic() + 25 + 5 * total / self.speed, 0.
        try:
            for index, (a, b, narrow) in enumerate(zip(points, points[1:], tight)):
                length, final = math.dist(a, b), index == len(path) - 1
                if length < .06:
                    continue
                axis, half = math.atan2(b[1] - a[1], b[0] - a[0]), LANE if narrow else SIDE
                s, c = math.sin(axis), math.cos(axis)
                self.face(axis, .10 if narrow else .30, look, narrow)
                corner = 0. if final else wrap(math.atan2(points[index + 2][1] - b[1], points[index + 2][0] - b[0]) - axis)
                stride, shift = Stride(), 0.
                while True:
                    x, y, angle = look()
                    now = time.monotonic()
                    if now > deadline:
                        raise Refused("走过道超时，已停下")
                    along, off = c * (x - a[0]) + s * (y - a[1]), c * (y - a[1]) - s * (x - a[0])
                    left = length - along
                    if left < (.08 if final else .15 if abs(corner) > .35 else .12) and not (abs(corner) > .2 and left > -.25 and self.beside(wrap(axis + corner - angle)) >= 3):
                        break                                              # 拐点上转不开就再往前挪一点
                    ahead, middle = self.ahead_in((shift - off, wrap(axis - angle)), half)
                    # 正前方的东西早点停，雷达两圈之间狗还会往前走几厘米。终点或拐点后面的墙不算挡路。
                    if ahead < NOSE or ahead < min(NOSE + .12, left + .30):
                        if left < .12 or ahead < NOSE and left < .3:       # 这一段的终点就在障碍边上，已经够近
                            break
                        raise Blocked("前方约 %.1f 米有障碍，已停下" % ahead, ahead)
                    if narrow:                                             # 椅子会挪、定位有几厘米误差，以实时雷达量到的两侧为准
                        want = 0. if middle is None else max(-.12, min(.12, shift + middle))
                        shift += .15 * (want - shift)
                    # 指令到迈步有零点几秒延迟。盯得太近或转得太急会左右摇摆，窄处脚就蹭到边。
                    turn = wrap(axis + math.atan2(shift - off, .7) - angle)
                    if abs(turn) > .6:
                        self.face(axis, .10, look, narrow)
                        stride = Stride()
                        continue
                    if now - told > .2:
                        told = now
                        self.out.send({"event": "progress", "index": index, "count": len(path), "left": round(left, 2),
                                       **({"lane": round(half, 2)} if narrow else {})}, "progress")
                    pace = min(self.speed, .12 + .8 * left) if final else self.speed
                    code = self.dog.move(stride.speed(self.odom_now(), now, pace * math.cos(turn)), 0.,
                                         max(-.7, min(.7, turn * 1.8)))
                    if code:
                        raise Refused("运动服务拒绝了指令（错误 %s）" % code)
                    time.sleep(.05)
            if yaw is not None:
                self.face(yaw, .05, look, True)
        finally:
            stopped = self.brake()
        if not stopped:
            raise Refused("不能确认狗已停稳，请用遥控器接管")

    def follow(self, path, yaw=None, crossings=(), tight=None):
        """建图途中沿一串点走过去，再转到 yaw。遇到障碍就停下并说明走到哪，由电脑重新规划。"""
        self.movable()
        self.require_standing()
        if self.mode != "mapping":
            raise Refused("只有建图时才能这样走")
        began = last = time.monotonic()
        if tight:
            self.set_off()
            reason, ahead, detail = "done", None, ""
            try:
                self.lane(path, yaw, tight, began)
            except Blocked as error:
                reason, ahead, detail = "obstacle", error.distance, str(error)
            finally:
                stopped = self.brake()
                self.acting = False
            if not stopped or not self.still():
                raise Refused("不能确认狗已停稳，请用遥控器接管")
            return {"reason": reason, "ahead": ahead, "detail": detail, "pose": self.here()}
        left = sum(math.dist(a, b) for a, b in zip(path, path[1:])) + math.dist(self.here()[:2], path[0])
        deadline = began + 15 + 4 * left / self.speed
        gates = {g.get("first", g["index"]): g for g in crossings} if self.narrow_enabled else {}
        reason, ahead, index, anchor = "done", None, 0, self.here()
        spin, stride = Spin(), Stride()
        self.set_off()
        try:
            while True:
                self.guard(began)
                now, (x, y, angle) = time.monotonic(), self.here()
                if now > deadline:
                    reason = "timeout"
                    break
                if index in gates:
                    gate = gates[index]
                    end = gate.get("last", index)
                    angle = yaw if end == len(path)-1 and yaw is not None else gate["yaw"]
                    try:
                        self.cross(gate, [*path[end], angle], began, len(path), self.speed)
                    except Blocked:
                        reason, ahead = "obstacle", None
                        break
                    index, anchor, last = end+1, self.here(), time.monotonic()
                    spin, stride = Spin(), Stride()
                    deadline += last-now  # 窄段已有独立的直行和转向时限
                    continue
                far = math.dist((x, y), path[index]) if index < len(path) else 0.
                if index < len(path) and far < (.10 if index == len(path) - 1 else .20):
                    spin = Spin()
                    index += 1
                    continue
                if math.dist(anchor[:2], (x, y)) > .04 or abs(wrap(angle - anchor[2])) > .06:
                    anchor, last = (x, y, angle), now
                elif now - last > 4:
                    raise Refused("狗没有动，请确认它已站立且没有被遥控器接管")
                if index == len(path):
                    turn = wrap(yaw - angle) if yaw is not None else 0.
                    if abs(turn) < .05 or spin.crossed(turn):
                        break
                    code = self.dog.move(0., 0., spin.speed(turn, now))
                else:
                    turn = wrap(math.atan2(path[index][1] - y, path[index][0] - x) - angle)
                    if abs(turn) > .5:
                        stride = Stride()
                        code = self.dog.move(0., 0., spin.speed(turn, now, .7))
                    else:
                        spin = Spin()
                        ahead = self.front()
                        if ahead < NOSE:
                            if index == len(path) - 1 and far < .3:      # 目标点就在墙边，已经够近
                                index += 1
                                continue
                            reason = "obstacle"
                            break
                        speed = min(self.speed, .12 + .8 * far) if index == len(path) - 1 else self.speed
                        vx = stride.speed(self.odom_now(), now, speed * math.cos(turn))
                        code = self.dog.move(vx, 0., max(-.7, min(.7, turn * 1.8)))
                if code:
                    raise Refused("运动服务拒绝了指令（错误 %s）" % code)
                time.sleep(.05)
        finally:
            stopped = self.brake()
            self.acting = False
        if not stopped or not self.still():
            raise Refused("不能确认狗已停稳，请用遥控器接管")
        return {"reason": reason, "ahead": ahead if reason == "obstacle" else None, "pose": self.here()}

    def halt_motion(self):
        try:
            self.dog.pause_nav()
        except Refused:
            pass
        self.brake()

    def rear_clear(self, distance):
        """必须有新鲜的左右后方回波。残圈、遮挡和盲区不当作空地。"""
        t, body = self.lidar
        if body is None or not 0 <= time.monotonic() - t < .3:
            return False
        x, y, z = body.T
        rear = (-x > .35) & (np.abs(y) < .31) & (z > self.low) & (z < .8)
        if np.any(rear & (-x <= distance + NOSE)):
            return False
        angles = np.arctan2(y, -x)
        cover = (-x > distance + NOSE) & np.isfinite(body).all(axis=1) & (z > self.low) & (z < .8)
        return all(np.count_nonzero(cover & (angles >= a) & (angles < a+.1)) >= 3
                   for a in np.arange(-.5, .5, .1))

    def retreat(self, distance):
        """仅供导航脱困，按里程计后退，持续核对雷达、锁和遥控器。"""
        self.movable()
        self.require_standing()
        if self.mode != "idle" or not self.located or not 0 < distance <= .55:
            raise Refused("无法安全后退")
        if not self.rear_clear(distance):
            raise Blocked("未确认后方通畅，禁止后退")
        start, began = self.odom_now(), time.monotonic()
        stride = Stride(-1)
        self.set_off()
        reason = "timeout"
        try:
            while time.monotonic() - began < 9:
                self.guard(began)
                o = self.odom_now()
                dx, dy = o.x-start.x, o.y-start.y
                c, s = math.cos(start.yaw), math.sin(start.yaw)
                left = distance + c*dx + s*dy
                if (not self.located or not all(math.isfinite(v) for v in (dx, dy, o.yaw, left))
                        or abs(c*dy-s*dx) > .06 or abs(wrap(o.yaw-start.yaw)) > .1
                        or math.hypot(dx, dy) > .56):
                    reason = "deviation"
                    break
                if left <= .015:
                    reason = "done"
                    break
                if not self.rear_clear(left):
                    reason = "obstacle"
                    break
                if self.dog.move(stride.speed(o, time.monotonic(), .30), 0., 0.):
                    reason = "refused"
                    break
                time.sleep(.05)
        finally:
            stopped = self.brake()
            self.acting = False
            if not stopped or not self.still():
                raise Refused("不能确认狗已停稳，请用遥控器接管")
        end = self.odom_now()
        return dict(reason=reason, moved_m=math.hypot(end.x-start.x, end.y-start.y))

    def walk(self, meters=None, degrees=None, gate=None, tight=False):
        """按里程计闭环走一小段或原地转一个角度。前进时盯着雷达。"""
        self.movable()
        self.require_standing()
        if self.mode not in ("idle", "mapping"):
            raise Refused("正在执行其他任务")
        turning = degrees is not None
        goal = math.radians(degrees) if turning else float(meters)
        if not (abs(goal) <= math.radians(180) if turning else 0 < goal <= 2):
            raise Refused("距离或角度超出范围")
        began = time.monotonic()
        origin = last = self.odom_now()
        turned = done = 0.
        spin, stride = Spin(), Stride()
        fast = .6 if turning else self.speed
        deadline = began + 6 + abs(goal) / fast * 5         # 真狗低速时比指令慢得多；真卡住了由下面的“没有动”发现
        reason = "timeout"
        self.set_off()
        try:
            if self.narrow_enabled and gate and not turning:
                if not self.located:
                    raise Refused("窄段前丢失定位，已停下")
                target = compose((self.fix.x, self.fix.y, self.fix.yaw), (goal, 0., 0.))
                try:
                    self.cross(gate, target, began, 1, self.speed)
                    reason = "done"
                except Blocked:
                    reason = "obstacle"
            while reason == "timeout" and time.monotonic() < deadline:
                self.guard(began)
                odom = self.odom_now()
                turned += wrap(odom.yaw - last.yaw)
                last = odom
                done = turned if turning else ((odom.x - origin.x) * math.cos(origin.yaw)
                                               + (odom.y - origin.y) * math.sin(origin.yaw))
                left = goal - done
                if abs(left) < (.03 if turning else .02) or left * goal < 0:
                    reason = "done"
                    break
                if time.monotonic() - began > 3 and abs(done) < abs(goal) * .02 + .005:
                    raise Refused("狗没有动，请确认它已站立且没有被遥控器接管")
                if turning:
                    if tight and abs(left) > .1 and self.beside(left) >= 3:       # 过道里转身，头尾会碰到东西就不转
                        reason = "obstacle"
                        break
                    code = self.dog.move(0., 0., spin.speed(left, time.monotonic()))
                else:
                    # .30 m/s 停车前滑约 4 cm 随后回缩约 4 cm，保留原 2 cm 提前量。
                    speed = stride.speed(odom, time.monotonic(), min(fast, abs(left) * 1.5))
                    if self.front() < NOSE:
                        reason = "obstacle"
                        break
                    code = self.dog.move(speed, 0., max(-.4, min(.4, -1.5 * turned)))
                if code:
                    raise Refused("运动服务拒绝了指令（错误 %s）" % code)
                time.sleep(.05)
        finally:
            stopped = self.brake()
            self.acting = False
        if not stopped or not self.still():
            raise Refused("不能确认狗已停稳，请用遥控器接管")
        end = self.odom_now()
        # 很短的命令也必须先制动，不能为了证明迈步而继续冲过终点。
        # 若只有探身，到位读数会在停稳时缩回，不把它报成成功。
        if not turning and not (self.narrow_enabled and gate) and reason == "done" and goal <= .15:
            settled = (end.x-origin.x)*math.cos(origin.yaw) + (end.y-origin.y)*math.sin(origin.yaw)
            if goal-settled >= .02:
                raise Refused("停稳后未达到要求的距离，可能只探了身，已停下")
        return {"moved_m": math.hypot(end.x - origin.x, end.y - origin.y),
                "turned_deg": math.degrees(turned + wrap(end.yaw - last.yaw)), "reason": reason}

    @property
    def posture(self):
        if self.sim:
            return self.dog.feedback()[1]
        return self.last_posture

    def require_standing(self):
        posture = self.posture
        if posture == "lying":
            raise NotStanding(LYING_MESSAGE)
        if posture == "sitting":
            raise NotStanding("狗正坐着，请先站起来并确认站稳")
        # 姿态未知（刚启动、里程计断了一下）不拦，只拦明确认出的趴和坐。
        if self.sim and self.mode == "idle" and posture != "standing":
            until = time.monotonic() + 2.
            while self.posture != "standing":
                self.guard(math.inf)
                if time.monotonic() >= until:
                    raise Refused("暂时无法确认站稳，请稍后再试")
                time.sleep(.04)

    def read_device(self, name, value=None):
        if not self.extras:
            raise Unsupported("真机新接口尚未启用")
        with self.device_locks[name]:
            try:
                code, got = self.dog.device(name, value)
            except Exception as error:
                self.devices[name] = None
                raise Refused("设备读回失败：%s" % error) from error
            if code == 3203:
                self.devices[name] = None
                raise Unsupported("这台狗不支持此功能")
            if code or (type(got) is not int or not 0 <= got <= 10 if name == "light" else type(got) is not bool):
                self.devices[name] = None
                raise Refused("无法读回%s（错误 %s）" % ("灯光亮度" if name == "light" else "避障开关", code))
            self.devices[name] = got
            if value is not None and value != got:
                raise Refused("开关读回值与请求不一致，读到的是 %s" % got)
            return {name: got}

    def poll_devices(self):
        while not self.closed.is_set():
            for key in self.devices:
                try:
                    self.read_device(key)
                except Exception:  # 可选服务离线，状态保留未知，不能影响心跳、急停
                    pass
            self.closed.wait(2.)

    def light(self, level):
        if type(level) is not int or not 0 <= level <= 10:
            raise Refused("亮度须为 0 到 10 的整数")
        return self.read_device("light", level)

    def avoid(self, on):
        if type(on) is not bool:
            raise Refused("避障只能开或关")
        if not on and self.acting:
            raise Refused("正在运动，请停下后再关闭原厂避障")
        return self.read_device("avoid", on)

    def check_space(self):
        now = time.monotonic()
        rings = [p for t, p in list(self.rings) if 0 <= now-t <= .55]
        if not rings:
            raise Refused("雷达数据过期，无法确认动作空间")
        points = np.concatenate(rings)
        x, y, z = points.T
        sectors = np.histogram(np.arctan2(y, x), bins=8, range=(-math.pi, math.pi))[0]
        if sectors.min() < 3:
            raise Refused("雷达没有看全四周，无法确认动作空间")
        if np.count_nonzero((np.hypot(x, y) < .72) & (z > self.low) & (z < .8)) >= 3:
            raise Refused("这里太窄，做这个动作可能碰到周围物品")

    def wait_posture(self, serial, goal, began):
        stable = None
        while time.monotonic() - began < 25:
            self.guard(began)
            now = time.monotonic()
            if self.sim:
                current, posture = self.dog.feedback()
                quiet = current is not None and current > serial and posture == goal
            else:
                # 真机没有仿真完成信号。里程计只能用于等待，不能代替现场确认。
                o = self.odom_now()
                quiet = now - began > 1.5 and self.still(1.) and (
                    goal != "standing" or max(abs(o.roll), abs(o.pitch)) < .2)
            if quiet:
                stable = stable or now
                if now - stable >= .25:
                    self.guard(began)
                    return
            else:
                stable = None
            time.sleep(.04)
        raise Refused("动作后无法确认姿态稳定，请现场检查")

    def stirred(self, start):
        """最近约 3 秒里，机身相对 start 有没有明显动过。"""
        return start is not None and any(
            math.dist((o.x, o.y, o.z), (start.x, start.y, start.z)) > .03
            or max(abs(wrap(getattr(o, k) - getattr(start, k))) for k in ("roll", "pitch", "yaw")) > .08
            for o in list(self.track))

    def gesture(self, action):
        self.movable()
        if self.mode != "idle":
            raise Refused("正在执行其他任务")
        if action not in GESTURES or (action not in ORIGINAL and not self.extras):
            raise Unsupported("这台狗不支持这个动作" if self.extras else "真机新动作尚未启用")
        goal = {"lie-down": "lying", "sit": "sitting"}.get(action, "standing")
        serial, before = self.dog.feedback() if self.sim else (None, self.posture)
        if self.sim and serial is None:
            raise Refused("没有收到仿真机身状态")
        if before == goal and goal != "standing":
            return {"posture": goal, "settled": self.sim}
        if action not in ("stand-up", "rise-sit", "recover"):
            self.require_standing()
        if action in ("dance-1", "dance-2", "stretch", "scrape"):
            self.check_space()
        began = time.monotonic()
        self.guard(began)
        self.moved = self.acting = True
        self.mode = "gesture"
        accepted, start = False, self.odom
        try:
            code = self.dog.gesture(action)
            if code == 3203:
                raise Unsupported("这台狗不支持这个动作")
            if code == 3104:
                # 打招呼、跳舞要做完才回复，常超过 3 秒的等待（真机 2026-12-24 18:58）。
                # 等不到回复不代表没做，看机身动没动；动了就照常等它做完站稳。
                accepted = True
                if not self.stirred(start):
                    raise Refused("动作指令发出后没有回应，也没看到狗动，请再试一次")
            elif code:
                raise Refused("运动服务没有执行动作（错误 %s）" % code)
            accepted = True
            self.change_posture("unknown", time.monotonic())
            self.wait_posture(serial, goal, began)
            if not self.sim and action in ("stand-up", "rise-sit", "recover"):
                until = time.monotonic() + 4.
                while self.odom_now().z < .22:            # 运动服务回了“收到”，不代表狗真的站起来了
                    self.guard(began)
                    if time.monotonic() > until:
                        raise Refused("站起的指令已发出，但狗没有站起来。请用遥控器试一次，还不行就把狗重启")
                    time.sleep(.05)
            if action == "stand-up":
                code = self.dog.balance()
                if code:
                    raise Refused("已站起，但 BalanceStand 失败（错误 %s），请现场确认" % code)
            self.change_posture(goal, time.monotonic())
            return {"posture": goal, "settled": self.sim}
        except BaseException:
            if accepted:
                self.brake()
            raise
        finally:
            self.mode, self.acting = "idle", False
            if accepted and goal == "standing":
                limit = time.monotonic() + .8
                while not self.facing[0] and time.monotonic() < limit and not self.halt.is_set():
                    time.sleep(.02)

    def forget(self):
        """不再用现在这张地图。只在这里忘掉，不向原厂服务发任何指令，狗也不动。"""
        if self.mode != "idle":
            raise Refused("正在执行其他任务")
        self.file = self.fix = self.anchor = self.position = self.source = None
        return {}

    def sim_home(self, file=None):
        """仿真里把狗搬回起点。给了地图，就一并返回起点在那张图里的位姿。"""
        if not self.dog.fake:
            raise Refused("只有仿真里能把狗搬回起点")
        self.forget()
        spot = self.dog.home(self)
        if not file:
            return {"pose": None}
        if not MAP_NAME.fullmatch(file):
            raise Refused("地图文件名无效")
        try:
            with open(os.path.join(self.dog.maps, file + ".world")) as f:
                origin = json.load(f)[:3]
        except (OSError, ValueError):
            raise Refused("仿真里没有这张地图，请重新建图")
        return {"pose": compose(inverse(origin), spot)}

    def sim_walk(self):
        if not self.dog.fake:
            raise Refused("只有模拟狗能自动带路")
        return self.dog.tour(self)

    def sim_box(self, x=None, y=None):
        if not self.dog.fake:
            raise Refused("只有仿真里能放箱子")
        self.dog.crate(x, y)
        return {}

    # 主循环

    JOBS = ("adopt", "map_start", "map_cancel", "map_save", "map_merge", "localize", "navigate", "follow", "walk", "retreat", "gesture",
            "forget", "sim_home")
    QUICK = ("settle", "retarget", "light", "avoid", "shot", "depth", "map_read", "stop", "hold", "sim_walk", "sim_box")     # 不占用执行位，各自在独立线程里跑

    def reply(self, request, work):
        try:
            args = {k: v for k, v in request.items() if k not in ("id", "op")}
            answer = {"id": request["id"], "ok": True, "data": work(**args)}
        except Refused as error:
            answer = {"id": request["id"], "ok": False, "error": str(error), "halted": isinstance(error, Halted),
                      "not_standing": isinstance(error, NotStanding),
                      "avoid_off": getattr(error, "gate", None), "narrow_stop": getattr(error, "narrow", False),
                      "unsupported": isinstance(error, Unsupported), "blocked": isinstance(error, Blocked), "distance": getattr(error, "distance", None)}
        except Exception as error:
            answer = {"id": request["id"], "ok": False, "error": "驱动内部错误：%s %s" % (type(error).__name__, error)}
        self.out.send(answer)

    def job(self, request, work):
        try:
            self.reply(request, work)
        finally:
            self.busy.release()

    def handle(self, request):
        op = request.get("op")
        if op == "ping":
            if request.get("refresh"):
                self.out.send(dict(self.state(), event="state", t=time.monotonic()), "state")
            self.out.send({"id": request["id"], "ok": True, "data": {"t": time.monotonic()}})
        elif op == "got":
            self.out.got(request["n"])
        elif op == "keep":
            self.keep(int(request["k"]))
        elif op == "watch":
            self.fps, self.small = max(0., min(10., float(request["fps"]))), bool(request.get("small"))
            self.rgbd = self.small and not self.dog.fake and bool(request.get("rgbd"))
            self.delay = float(request.get("delay", 0.))
            self.out.send({"id": request["id"], "ok": True, "data": {}})
        elif op in self.QUICK:
            threading.Thread(target=self.reply, args=(request, getattr(self, op)), daemon=True).start()
        elif op in self.JOBS:
            if not self.busy.acquire(False):
                self.out.send({"id": request["id"], "ok": False, "error": "上一条指令还没结束"})
                return
            self.halt.clear()
            self.held.clear()
            threading.Thread(target=self.job, args=(request, getattr(self, op)), daemon=True).start()
        else:
            self.out.send({"id": request.get("id"), "ok": False, "error": "未知指令"})

    def keep(self, k):
        """这张是关键帧，原图留到电脑来取。"""
        data = self.shots.get(k)
        if data:
            os.makedirs(SHOTS, mode=0o700, exist_ok=True)
            with open("%s/%d.jpg" % (SHOTS, k), "wb") as f:
                f.write(data)
            # 只传选中的关键帧。挑帧时后续几张深度也已到齐，可以找两侧时间最近的一张。
            when, pipe = self.times.get(k), self.depth_pipe
            if when is not None and pipe:
                with contextlib.suppress(OSError, ValueError):
                    pipe.write(("%d %.7f %.7f\n" % (k, when, self.map_started)).encode())

    def depth(self, k):
        try:
            with open("%s/%d.rgbd" % (SHOTS, int(k)), "rb") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def capture_depth(self):
        """独立 USB 进程。不开录像时只在建图期间运行。"""
        source = globals().get("D435_SOURCE")
        if not source or self.dog.fake:
            return
        def wanted():
            return (self.rgbd and self.mode == "mapping") or (self.archive and not self.archive.closed.is_set())

        while not self.closed.wait(.1):
            if not wanted():
                continue
            try:
                rate = "2" if self.archive and not self.archive.closed.is_set() else "0"
                with subprocess.Popen(["/usr/bin/python3", "-Bu", "-c", source, SHOTS, rate], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE if self.archive else subprocess.DEVNULL) as proc:
                    try:
                        if self.archive:
                            threading.Thread(target=self.archive.forward, args=(proc.stdout,), daemon=True).start()
                        self.depth_pipe = proc.stdin.raw
                        while wanted() and proc.poll() is None and not self.closed.wait(.1):
                            pass
                    finally:
                        self.depth_pipe = None
                        proc.stdin.close()
                        try:
                            proc.wait(timeout=1.)
                        except subprocess.TimeoutExpired:
                            proc.terminate()
            except (OSError, ValueError) as error:
                print("D435i 采集不可用", error, file=sys.stderr)
            while wanted() and not self.closed.wait(.2):
                pass                            # 相机忙或没有 SDK，本次建图不反复尝试

    def shot(self, k):
        data, file = self.shots.get(k), "%s/%d.jpg" % (SHOTS, int(k))
        if data is None:
            try:
                with open(file, "rb") as f:
                    data = f.read()
            except OSError:
                raise Refused("狗上已经没有这张原图")
        return {"jpeg": base64.b64encode(data).decode()}

    def shoot(self):
        with contextlib.suppress(OSError):                    # 一小时前的原图不会再有人来取
            for entry in ([] if self.sim else list(os.scandir(SHOTS))):
                if time.time() - entry.stat().st_mtime > 3600:
                    os.unlink(entry.path)
        while not self.closed.is_set():
            if not self.fps:
                time.sleep(.2)
                continue
            began = time.monotonic()
            data = self.dog.image()
            ended = time.monotonic()
            if data:
                self.camera_at = ended
                if self.archive:
                    self.archive.head(data, (began + ended) / 2 - self.delay)
                odom, extra = self.odom, {}
                if self.dog.fake:
                    extra["light"] = self.devices["light"]
                little = shrink(data) if self.small else None
                if little:
                    extra["k"] = int(time.time() * 1000)
                    self.shots[extra["k"]] = data
                    if (self.rgbd and self.mode == "mapping" and self.depth_pipe
                            and (began + ended) / 2 - self.delay >= self.map_started):
                        extra["rgbd"] = True
                        self.times[extra["k"]] = (began + ended) / 2 - self.delay
                    while len(self.shots) > 50:
                        self.times.pop(self.shots.popitem(last=False)[0], None)
                self.out.send(dict(extra, event="frame", t=(began + ended) / 2, jpeg=base64.b64encode(little or data).decode(),
                                   rpy=[odom.roll, odom.pitch, odom.yaw] if odom else None), "frame")
            time.sleep(max(.01, began + (1 / self.fps if data else .5) - time.monotonic()))

    def report(self):
        while not self.closed.wait(.4):
            if time.monotonic() - self.heard > 20:        # 网断了但 ssh 还没发现，别留一个没人管的驱动
                self.leave()
                os._exit(0)
            self.out.send(dict(self.state(), event="state", t=time.monotonic()), "state")

    def run(self, lines):
        self.dog.start(self)
        self.missing = self.dog.modules(False)
        self.out.send({"event": "ready", "t": time.monotonic(), "name": self.dog.name, "fake": self.dog.fake})
        if self.extras:
            threading.Thread(target=self.poll_devices, daemon=True).start()
        for work in (self.shoot, self.report, self.capture_depth):
            threading.Thread(target=work, daemon=True).start()
        try:
            for line in lines:
                self.heard = time.monotonic()
                try:
                    request = json.loads(line)
                    self.handle(request)
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
                if self.closed.is_set():
                    break
        finally:                                          # 电脑断开：先停狗，再退出
            self.closed.set()
            self.halt.set()
            self.leave()
            if self.archive:
                self.archive.close()

    def leave(self):
        if self.acting:
            self.halt_motion()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--interface", default="")
    parser.add_argument("--narrow", action="store_true")
    parser.add_argument("--motion-extras", action="store_true")
    parser.add_argument("--motion", action="store_true")
    parser.add_argument("--speed", type=float, default=.2)
    parser.add_argument("--body", type=float, default=.277, help="站立时机身原点离地，米")
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args(argv)
    # SDK 会往标准输出打印，不能混进协议里。
    stream = os.fdopen(os.dup(1), "wb")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    try:
        if args.fake and args.interface:          # 模拟里指定了网卡：连 MuJoCo 里的狗，走真实 DDS 接口
            from rua.world.link import WorldDog
            dog = WorldDog(args.interface)
        elif args.fake:
            from rua.native.fake import FakeDog
            dog = FakeDog()
        else:
            dog = Dog(args.interface)
    except Refused as error:
        stream.write(json.dumps({"event": "fatal", "error": str(error)}).encode() + b"\n")
        stream.flush()
        return 1
    Driver(dog, stream, args.motion, args.speed, body=args.body, extras=args.motion_extras, narrow=args.narrow).run(iter(sys.stdin.buffer.readline, b""))
    return 0


if __name__ == "__main__":
    code = main()
    sys.stderr.flush()
    os._exit(code)                                        # SDK 的后台线程不会自己结束

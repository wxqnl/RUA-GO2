"""电脑这一侧：连上驱动，把它的消息变成 Robot 接口。"""
import base64
import contextlib
import hashlib
import io
import json
import math
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

from ..config import ROOT, atomic, write_private
from ..floor import Floor
from ..link import LinkError
from ..robot import Blocked, DoorBlocked, Interrupted, Reconsider, Robot
from ..geometry import wrap
from ..register import EACH, Fixes
from ..space import AHEAD, EYE, LiveGrid, clean_rays, corrected, level, match, tidy, transform
from . import route
from .driver import LANE, LYING_MESSAGE, NORMAL_CLEAR, half_width

DRIVER = Path(__file__).with_name("driver.py")
# 先收一行长度，再收源码，然后就在同一个标准输入上收指令。拓展坞上不落文件，版本也总和电脑一致。
BOOT = ("import sys;b=sys.stdin.buffer;s=b.read(int(b.readline()));sys.argv[0]='rua-driver';"
        "exec(compile(s,'driver.py','exec'),{'__name__':'__main__'})")
FAKE = "import os,sys;from rua.native.driver import main;os._exit(main(sys.argv[1:]))"
# 拓展坞系统里另有一份版本不符的 DDS 库，Python SDK 用它一订阅就崩溃，要先指到编译 SDK 时用的那一份。
LIBRARY = ("d=$HOME/cyclonedds_ws/install/cyclonedds; [ ! -d $d/lib ] || "
           "export CYCLONEDDS_HOME=$d LD_LIBRARY_PATH=$d/lib; exec ")
TAKEOVER = "请用遥控器接管"
SPOT = .1                               # 途中发现的障碍按这么大的格子记
REMEMBER = 40.                          # 这么久没再看见，就当它已经不在了
LIVE = 700_000                          # 探索途中画草图最多用这么多条射线，画一次一两秒
MANY = 1_200_000                        # 一张地图最多存这么多条射线，够画平面图和重建了


class Unsupported(LinkError):
    """固件或当前后端没有开放这个功能。"""


class NotStanding(LinkError):
    """姿态不允许继续，保留给操作者的原话。"""


class AvoidOff(LinkError):
    def __init__(self, x, y, width):
        self.x, self.y, self.width, self.center = x, y, width, (x, y)
        super().__init__("前方 (%.2f, %.2f) 的通道仅 %.2f 米，原厂避障已关闭，已停下。是否打开避障？" %
                         (x, y, width), 409)


def unpack(message):
    """驱动发来的点云 → N×3，米。"""
    return np.frombuffer(base64.b64decode(message["xyz"]), "<i2").reshape(-1, 3).astype(np.float32) * np.float32(message["grain"])


class NativeRobot(Robot):
    explores = True

    def __init__(self, config, fake=False):
        super().__init__()
        self.config, self.settings, self.fake = config, config["robot"], fake
        self.simulated = fake
        self.reroutes = fake or self.settings.get("detour") is True
        self.narrow_enabled = fake or self.settings.get("interface") in ("lo", "lo0") or (
            self.settings.get("motion_extras") is True and self.settings.get("narrow") is True)
        self.aisles = self.settings.get("aisles") is True      # 走窄过道。打开后窄处由驱动自己贴中线走，不用原厂避障那一套
        self.narrow_enabled = self.narrow_enabled and not self.aisles
        self.tight = None
        self.record = False  # 只由真机 serve 入口开启，check 和标定均不启动录像
        self.record_thread = None
        self.name = ("Go2 MuJoCo 仿真" if self.settings.get("interface") else "Go2 模拟狗") if fake else self.settings.get("name") or "Go2"
        self.store = config.home / "maps"
        self.lock = threading.Condition()
        self.writers = threading.Condition()
        self.writing = False
        self.urgent = 0
        self.on_disconnect = None
        self.stop_failed = False
        self.serial = 0
        self.waiting, self.answers = set(), {}
        self.process = None
        self.up = False
        self.heard = 0.
        self.offsets = deque(maxlen=20)
        self.observations = threading.RLock()
        self.settle_epoch = 0
        self.pose_t = self.settled_t = -math.inf   # 狗端单调时钟，不能拿 SSH 到达时刻比较
        self.fatal = None
        self.floors = {}
        self.map = None                 # 已在上面定位的地图，断线重连时用来接管
        self.seen = 0
        self.old, self.base = None, (0., 0., 0.)     # 正在接着扩建的旧图，和本次建图的原点在它里面的位姿
        self.grid, self.grid_lock = None, threading.Lock()
        self.seed = self.drawn = None               # 接着画的旧平面图；上一次画的草图（用了几圈, 平面图）
        self.walked = []
        self.spotted = {}               # 途中发现的、地图上没有的障碍：格子 → (见过几次, 最近一次)
        self.switch = threading.Lock()
        self.revision = self.remaining = None
        self.way, self.holding, self.looks = None, False, 0
        self.recent_path = deque(maxlen=60)
        self.straighten = None
        if config["camera"] and not fake:
            from .straighten import Straighten
            self.straighten = Straighten(config["camera"])

    # 连接 -----------------------------------------------------------------

    def command(self):
        s = self.settings
        flags = ["--speed", str(s.get("speed") or .2), "--body", str(self.config["geometry"]["body_height"])]
        if s.get("interface"):
            flags += ["--interface", s["interface"]]
        if s.get("narrow") is True:
            flags.append("--narrow")
        if s.get("motion_extras") is True:
            flags.append("--motion-extras")
        if s.get("motion"):
            flags.append("--motion")
        if self.fake:
            return [sys.executable, "-B", "-c", FAKE, "--fake", *flags]
        run = [s.get("python") or "python3", "-u", "-c", BOOT, *flags]
        if not s.get("ssh"):
            return run
        config = ["-F", s["ssh_config"]] if s.get("ssh_config") else []
        return ["ssh", "-T", *config, "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "-o", "ServerAliveInterval=2",
                "-o", "ServerAliveCountMax=3", "--", s["ssh"], LIBRARY + shlex.join(run)]

    def start(self):
        threading.Thread(target=self.serve, daemon=True, name="rua-native").start()
        threading.Thread(target=self.beat, daemon=True, name="rua-beat").start()
        with self.lock:
            self.lock.wait_for(lambda: self.up or self.fatal, 25)
        if not self.up:
            self.close()
            raise LinkError(self.fatal or "连不上拓展坞上的驱动，请检查网络和 robot.ssh 设置")
        return self

    def close(self):
        self.closed.set()
        process = self.process
        if process and process.poll() is None:
            process.stdin.close()       # 驱动看到输入结束会先停狗再退出
            try:
                process.wait(4)
            except subprocess.TimeoutExpired:
                process.kill()
        if self.record_thread:
            self.record_thread.join(3.)

    def serve(self):
        while not self.closed.is_set():
            try:
                self.session()
            except (OSError, ValueError) as error:
                self.fatal = "驱动没有启动（%s）" % error
            self.lost()
            with self.lock:
                self.up = False
                self.lock.notify_all()
            self.closed.wait(2)

    def lost(self):
        self.settle_epoch += 1
        if self.up and self.on_disconnect:
            self.on_disconnect()

    def session(self):
        channel = secrets.token_hex(16) if self.record and not self.fake else None
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))}
        if self.fake:
            maps = self.config.home / "dock-maps"
            maps.mkdir(parents=True, exist_ok=True, mode=0o700)
            env["GO2_RUA_SIM_MAPS"] = str(maps)
        process = subprocess.Popen(self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, env=env)
        tail = deque(maxlen=4)
        reader = threading.Thread(target=lambda: tail.extend(process.stderr), daemon=True)
        reader.start()
        try:
            if not self.fake:
                source = DRIVER.read_bytes()
                if channel:
                    publisher = DRIVER.with_name("archive.py").read_bytes()
                    source = publisher + ("\nARCHIVE = Archive(name=%r)\n" % channel).encode() + source
                if (self.straighten or channel) and self.settings.get("rgbd", True):
                    capture = DRIVER.with_name("d435.py").read_text()
                    source = ("D435_SOURCE = %r\n" % capture).encode() + source
                process.stdin.write(b"%d\n" % len(source) + source)
                process.stdin.flush()
            self.offsets.clear()
            with self.observations:
                self.pose_t = self.settled_t = -math.inf
                self.latest = None
            self.process = process
            for line in process.stdout:
                if self.up and not self.online:
                    self.lost()
                self.heard = time.monotonic()
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if channel and message.get("event") == "ready":
                    from ..capture import session
                    self.record_thread = threading.Thread(target=session, args=(self.config, channel), daemon=True)
                    self.record_thread.start()
                    channel = None
                self.receive(message)
        except BrokenPipeError:
            pass
        finally:
            process.kill()
            process.wait()
            with contextlib.suppress(OSError):
                process.stdin.close()
            reader.join(1)
            process.stdout.close()
            process.stderr.close()
            if not self.up and not self.fatal:
                text = b"".join(tail).decode("utf-8", "replace").strip()
                self.fatal = ("ssh 免密登录没有配好，请先在终端运行 ssh-copy-id %s" % self.settings["ssh"]
                              if "Permission denied" in text else "驱动没有启动。" + text[-300:])

    @contextlib.contextmanager
    def writer(self, urgent=False):
        # 不跨 write/flush 持有条件锁。已有写结束后，制动先于所有普通写入。
        with self.writers:
            self.writers.wait_for(lambda: not self.writing and (urgent or not self.urgent))
            self.writing = True
        try:
            yield
        finally:
            with self.writers:
                self.writing = False
                self.writers.notify_all()

    def send(self, op, args):
        with self.lock:
            if op in ("stop", "hold", "walk", "navigate", "retarget", "follow", "gesture", "retreat",
                      "map_start", "map_cancel", "map_save", "localize", "adopt", "forget", "sim_home", "sim_walk"):
                self.settle_epoch += 1
            self.serial += 1
            key = self.serial
            self.waiting.add(key)
        process = self.process
        try:
            packet = json.dumps(dict(args, id=key, op=op)).encode() + b"\n"
            with self.writer(op in ("stop", "hold")):
                if process is not self.process:
                    raise LinkError("驱动连接已更换")
                if op in ("navigate", "follow", "walk", "gesture", "retreat", "retarget", "sim_walk", "sim_home"):
                    if not self.simulated and not self.online:
                        raise LinkError("和狗的连接中断")
                    if self.stop_failed or self.urgent:
                        raise LinkError("无法确认停稳，请用遥控器接管")
                    self.check_halt()     # 持有写入权之后、实际下发之前再次核对
                process.stdin.write(packet)
                process.stdin.flush()
        except LinkError:
            self.waiting.discard(key)
            raise
        except (AttributeError, OSError, ValueError) as error:
            self.waiting.discard(key)
            raise LinkError("和狗的连接中断") from error
        return key

    def urgent_send(self, op, args):
        # 管道只有一条，不能将两行 JSON 的字节交错。阻塞的系统调用留给后台，
        # 前台有独立的写入时限。延迟送达的制动只发往原进程，绝不重放移动。
        process = self.process
        done, result = threading.Event(), []
        with self.writers:
            self.urgent += 1

        def write():
            try:
                if self.process is process:
                    key = self.send(op, args)
                    with self.lock:
                        if done.is_set():
                            self.waiting.discard(key)
                            self.answers.pop(key, None)
                        else:
                            result.append(key)
            except LinkError:
                pass
            finally:
                with self.writers:
                    self.urgent -= 1
                    self.writers.notify_all()
                done.set()

        threading.Thread(target=write, daemon=True, name="rua-brake").start()
        if not done.wait(.2) or not result:
            with self.lock:
                done.set()
                if result:
                    key = result.pop()
                    self.waiting.discard(key)
                    self.answers.pop(key, None)
            self.stop_failed = True
            raise LinkError("无法确认停稳，请用遥控器接管")
        return result[0]

    def call(self, op, timeout=8., **args):
        process = self.process
        key = self.urgent_send(op, args) if op in ("stop", "hold") else self.send(op, args)
        with self.lock:
            self.lock.wait_for(lambda: key in self.answers or not self.up or self.process is not process, timeout)
            self.waiting.discard(key)
            answer = self.answers.pop(key, None)
        if answer is None:
            if not self.up:
                raise LinkError("和狗的连接中断。驱动会自行停狗，请现场核对，必要时%s" % TAKEOVER)
            raise LinkError("驱动没有及时回应")
        if not answer["ok"]:
            if answer.get("avoid_off"):
                gate = answer["avoid_off"]
                raise AvoidOff(*gate["center"], gate["width"])
            if answer.get("unsupported"):
                raise Unsupported(answer["error"])
            if answer.get("not_standing"):
                raise NotStanding(answer["error"])
            if answer.get("blocked"):
                error = Blocked(answer["error"], answer.get("distance"))
                error.narrow = answer.get("narrow_stop")
                raise error
            raise (Interrupted if answer.get("halted") else LinkError)(answer["error"])
        return answer["data"]

    def beat(self):
        """心跳兼对时：取往返最短的一次估计两边单调时钟的差。"""
        while not self.closed.wait(.5):
            if not self.up:
                continue
            if not self.online and not self.halt.is_set():
                self.lost()
            began = time.monotonic()
            try:
                there = self.call("ping", 2.)["t"]
            except LinkError:
                continue
            ended = time.monotonic()
            self.offsets.append((ended - began, (began + ended) / 2 - there))

    def here(self, t):
        offsets = list(self.offsets)
        return min(time.monotonic(), t + min(offsets)[1]) if offsets else time.monotonic()

    @property
    def online(self):
        return self.up and time.monotonic() - self.heard < 3

    def settle(self, seconds=1., timeout=6.):
        """只认本次连接上狗的明确答复。观察时间以外最多给链路 2.5 秒。"""
        epoch, process, began = self.settle_epoch, self.process, time.monotonic()

        def valid():
            return (not self.halt.is_set() and not self.closed.is_set() and not self.stop_failed
                    and not self.urgent and self.online and self.process is process and self.settle_epoch == epoch)

        if not valid():
            return False
        self.check_halt()
        try:
            result = self.call("settle", timeout+2.5, seconds=seconds, wait=timeout)
            if result["still"] is not True or not valid():
                return False
            mark, at, elapsed = result["t"], result["pose_t"], result["elapsed"]
            if (not all(type(v) in (int, float) and math.isfinite(v) for v in (mark, at, elapsed))
                    or not 0 <= elapsed <= timeout or not 0 <= mark < at
                    or time.monotonic()-began-elapsed > 2.5):
                return False
            pose = result["pose"]
            for xyz in (result["odom"], pose if pose is not None else result["odom"]):
                if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
                    return False
            if pose is None and (self.scanning or self.map or self.pose is not None):
                return False
        except (LinkError, TypeError, KeyError, ValueError, OverflowError):
            return False
        with self.observations:
            if not valid() or mark <= self.settled_t:
                return False
            self.check_halt()
            self.settled_t = mark
            if self.latest and self.latest.get("dog_t", -math.inf) <= mark:
                self.latest = None
            # 使用原厂坐标系与更新的里程计对齐，不能把纯里程计当成地图位姿。
            if pose is not None and at > self.pose_t:
                self.pose_t = at
                self.track(dict(zip(("x", "y", "yaw"), pose)), self.here(at))
            return valid()

    # 收消息 ---------------------------------------------------------------

    def receive(self, message):
        if "id" in message:
            with self.lock:
                if message["id"] in self.waiting:
                    self.answers[message["id"]] = message
                    self.lock.notify_all()
            return
        if "n" in message:                                           # 大件收到了，驱动才会发下一份
            with contextlib.suppress(AttributeError, OSError, ValueError), self.writer():
                self.process.stdin.write(b'{"op":"got","n":%d}\n' % message["n"])
                self.process.stdin.flush()
        kind = message.get("event")
        if kind == "pose":
            with self.observations:
                if message["t"] <= max(self.pose_t, self.settled_t):
                    return
                self.pose_t = message["t"]
                self.source = message["source"]
                self.track(message, self.here(message["t"]))
            here = [message["x"], message["y"]]
            if self.way and (not self.recent_path or math.dist(self.recent_path[-1], here) >= .035):
                self.recent_path.append(here)
            if self.scanning and (not self.walked or math.dist(self.walked[-1], here) > .05):
                self.walked.append(here)
        elif kind == "frame":
            self.frame(message)
        elif kind == "cloud":
            self.cloud(message)
        elif kind == "around":
            self.around(message)
        elif kind == "state":
            self.report(message)
        elif kind == "progress":
            self.leg = message
        elif kind == "ready":
            if self.on_disconnect and not self.up:
                self.on_disconnect()  # 重连前离线时收到的请求也不能恢复移动
            with self.lock:
                self.up, self.fatal = True, None
                self.lock.notify_all()
            threading.Thread(target=self.resume, daemon=True).start()
        elif kind == "fatal":
            self.fatal = message["error"]

    source = leg = shift = None

    def resume(self):
        """每次连上后设定画面帧率；如果是重连，接着用原厂还在进行的建图或定位。"""
        try:
            self.call("watch", fps=self.config["scan"]["fps"], small=bool(self.straighten),
                      rgbd=self.settings.get("rgbd", True), delay=self.straighten.delay if self.straighten else 0.)
            if self.scanning:
                self.call("adopt", mapping=True, base=list(self.base), shift=self.shift)
            elif self.map:
                self.call("adopt", file=self.map)
        except LinkError:
            self.map = None

    def frame(self, message):
        raw, at = message["jpeg"], self.here(message["t"])
        if self.straighten:
            try:
                raw, at = self.straighten(raw), at - self.straighten.delay
            except ValueError:                                   # 半张图或尺寸不对，用错的画面不如不用
                return
        with Image.open(io.BytesIO(base64.b64decode(raw))) as image:
            w, h = image.size
        self.seen += 1
        packet = {"at": at, "camera": {"jpeg": raw, "w": w, "h": h, "seq": self.seen},
                  "telemetry": {"rpy": message.get("rpy")}}
        if message.get("k"):
            packet["k"] = message["k"]                              # 原图还在狗上，要用时凭编号去取
            if message.get("rgbd"):
                packet["rgbd"] = True
        elif self.fake and self.settings.get("interface") and self.settings.get("rgbd", True):
            packet["rgbd_key"] = hashlib.blake2b(base64.b64decode(raw), digest_size=16).hexdigest()
        if self.fake and message.get("light"):
            # 只给模拟机头视频加光束，配准仍按原始 JPEG 的编号取同一时刻的 RGB-D。
            from ..world.headlamp import illuminate
            packet["camera"]["jpeg"] = illuminate(raw, message["light"])
        # 用曝光时刻过滤迟到的旧图，先扣除和狗端拍照相同的相机延迟。
        packet["dog_t"] = message["t"] - (self.straighten.delay if self.straighten else 0.)
        with self.observations:
            if packet["dog_t"] <= self.settled_t:
                return
            self.latest = packet
        for listener in list(self.listeners):
            listener(packet)

    def keep(self, k):
        """请狗留住这张原图，等停下来再取。不等回复。"""
        with contextlib.suppress(AttributeError, OSError, ValueError), self.writer():
            self.process.stdin.write(b'{"op":"keep","k":%d}\n' % k)
            self.process.stdin.flush()

    def original(self, k):
        """取回一张原图并拉直，返回 JPEG 字节。"""
        return base64.b64decode(self.straighten(self.call("shot", 10., k=k)["jpeg"]))

    def photo(self, after=None, timeout=5., full=True):
        packet = super().photo(after, timeout)
        if full and packet.get("k"):
            with contextlib.suppress(LinkError, ValueError):         # 取不到就用小图，好过没有
                w, h = self.straighten.size
                return {**packet, "k": None, "camera": {**packet["camera"], "w": w, "h": h,
                                                        "jpeg": base64.b64encode(self.original(packet["k"])).decode()}}
        return packet

    def cloud(self, message):
        live = self.live
        if not self.scanning or live is None:
            return
        points = unpack(message)
        origin = message.get("origin")
        if origin:
            # sweep 已按每点的俯仰、侧倾和里程计去畸变，origin 是这一圈中点的机身位姿。
            # 仅在建图支路逆转到机身系。轴向 70 cm、宽 31 cm，留 5 mm 量化余量；
            # z 相对机身原点，上至 XT16 顶部，脚下的地面点留给找平。
            x, y, yaw = origin
            c, s = math.cos(yaw), math.sin(yaw)
            dx, dy, z = points[:, 0] - x, points[:, 1] - y, points[:, 2]
            own = ((np.abs(c * dx + s * dy) <= .355) & (np.abs(c * dy - s * dx) <= .16)
                   & (z >= -.19) & (z <= .15))
            points = points[~own]
            if not len(points):
                return
        side = points[(points[:, 2] > -.15) & (points[:, 2] < 1.6)]      # 平面显示不要地面和天花板
        for key, p in zip(map(tuple, np.floor(side[:, :2] / .06).astype(int).tolist()), side.tolist()):
            self.cells.setdefault(key, [round(v, 2) for v in p])
        if origin:
            with self.grid_lock:
                self.grid.add(origin, points)
            # 全部留着：存图时平面图和三维重建都用它，比原厂存下的点云密得多，也干净。站着不动时少留一些
            last, self.shot = self.shot, origin
            moved = last is None or math.dist(last[:2], origin[:2]) > .03 or abs(math.remainder(last[2] - origin[2], math.tau)) > .03
            pick = points if moved else points[:: max(1, len(points) // 1500)]
            eye = origin[0] + AHEAD * math.cos(origin[2]), origin[1] + AHEAD * math.sin(origin[2])
            self.sweeps.append((self.here(message["t"]), *eye, EYE))          # 先记圈再记点，别的线程按点数来取
            self.rays.append(np.column_stack([np.tile(np.float32(eye), (len(pick), 1)), pick]).astype(np.float32))
        cells = list(self.cells.values())
        self.live = {"seq": live["seq"] + 1, "points": cells[:: max(1, len(cells) // 12000)],
                     "trail": [list(s[1:3]) for s in list(self.trail)[::3]]}

    def report(self, s):
        pose = self.pose
        self.status = {
            "posture": s.get("posture"), "light": s.get("light"), "avoid": s.get("avoid"),
            "state": s["mode"], "battery_percent": s["battery"], "motion_enabled": s["motion"],
            "motion_reason": s["motion_reason"], "manual_enabled": s["motion"], "sport_enabled": s["motion"],
            "map": s["file"], "map_revision": 1, "located": s["located"], "control": "mine", "sport_pending": False,
            "manual_busy": False, "demo": self.fake, "pose_source": s["source"], "problems": s["problems"],
            "pose": {"x": pose[0], "y": pose[1], "yaw": pose[2]} if pose else None}
        self.shift = s.get("shift")                       # 断线重连后接着建图要用
        self.status_at = time.monotonic()

    def refresh(self, timeout=8):
        """按需取最新状态，旧驱动忽略 refresh 时仍等定时上报。"""
        asked, deadline = time.monotonic(), time.monotonic() + timeout
        self.call("ping", timeout, refresh=True)
        while self.status_at <= asked:
            if time.monotonic() > deadline or not self.up:
                raise LinkError("和狗的连接中断")
            time.sleep(.03)
        return self.status

    # 地图 -----------------------------------------------------------------

    def start_map(self, extend=False):
        """extend：狗已在旧图上定位，接着旧图的坐标系画，存图时并进去。原厂每次建图都另起一张。"""
        self.check_halt()
        self.require_standing()
        old, base, seed = None, (0., 0., 0.), None
        if extend:
            if not self.located:
                raise LinkError("还没有在地图上定位，不能接着扩建")
            old, base = self.map, self.pose
            seed = self.book(old)[0]
        self.old, self.base, self.seed, self.drawn = old, base, seed, None
        try:
            self.call("map_start", 30., base=list(base))
        except LinkError:
            self.back(base)
            raise
        self.map = self.correction = self.fixes = None
        self.trail.clear()
        self.cells, self.rays, self.sweeps, self.shot, self.walked = {}, [], [], None, []
        with self.grid_lock:
            self.grid = LiveGrid(base[:2], self.config["geometry"]["body_height"], seed)
        self.live = {"seq": 0, "points": [], "trail": []}
        self.scanning = True
        self.refresh()
        deadline = time.monotonic() + 2                                    # 轨迹刚清空，等新图里的第一条位姿
        while self.pose is None and time.monotonic() < deadline:
            time.sleep(.03)

    def forget(self):
        self.call("forget")
        self.map = None
        self.trail.clear()

    def adopt(self, key):
        """控制台重启后，原厂服务还在这张地图上定位的话就接着用。"""
        self.call("adopt", file=key)
        self.map = key
        self.refresh()

    def cancel_map(self):
        pose = self.pose or self.base
        self.scanning = False
        self.call("map_cancel", 10.)
        self.back(pose)
        self.refresh()

    def back(self, pose):
        """不要新画的这一块了，回到旧图上。重定位不会让狗动，所以按了停止也照做。"""
        old, self.old = self.old, None
        if old:
            with contextlib.suppress(LinkError):
                self.relocate(old, *pose)

    def sketch(self):
        """建图途中画到现在的平面图。

        各圈的位姿都有几厘米误差，直接叠起来墙是厚的，半米宽的过道就画没了，狗也就不去了。所以先互相对齐再画。"""
        rays = list(self.rays)
        trail = list(self.walked)
        with self.grid_lock:
            if len(rays) < 5 or not self.grid.leveled:
                return self.grid.floor(trail)
            floor_z = self.grid.floor_z
        if self.drawn and self.drawn[0] <= len(rays) < self.drawn[0] + 3:
            return self.drawn[1]
        most = LIVE // len(rays)
        fixes, lined = self.line_up([r[::math.ceil(len(r) / most)] for r in rays], floor_z, 200)
        grid = LiveGrid.of(lined, floor_z, onto=LiveGrid(self.base[:2], -floor_z, self.seed))
        floor = grid.floor(fixes.path(trail))
        self.drawn = len(rays), floor
        return floor

    def save_map(self, label):
        """存图，下载到电脑，再在原地重新定位。label 只存在 RUA 的场景里，原厂地图没有名称。"""
        self.check_halt()
        data = self.call("map_save", 45.)
        key, pose = data["file"], data["pose"]
        self.scanning = False
        if data.get("slips"):
            print("建图时原厂定位滑了 %d 次，已用里程计接上，并清掉了原厂地图里错位的点" % data["slips"], flush=True)
        rays, trail = self.align(list(self.walked))
        self.fetch(key, data["size"])
        if self.old:
            key, rays, trail, pose = self.join(self.old, key, rays, trail, pose)
            self.old = None
        if len(rays) > MANY:
            rays = rays[np.sort(np.random.default_rng(0).choice(len(rays), MANY, replace=False))]
        folder = self.folder(key)
        floor, points = self.chart(route.read_pcd(folder / "map.pcd"), rays, trail)
        write_private(folder / "floor.json", json.dumps(dict(floor.packet, map=key, revision=1)))
        with atomic(folder / "cloud.npy") as f:
            np.save(f, points.astype(np.float32))
        write_private(folder / "trail.json", json.dumps(trail))
        with atomic(folder / "rays.npy") as f:
            np.save(f, rays.astype(np.float32))
        if pose is None:
            return key, False, "存图前没有位姿"
        try:
            self.localize(key, *pose)
        except Interrupted:
            raise
        except LinkError as error:
            return key, False, str(error)
        return key, True, None

    def align(self, trail):
        """这次建图的全部射线，各圈已经互相对齐；走过的轨迹跟着改。"""
        self.fixes, rays = None, list(self.rays)
        if len(rays) < 3:
            return np.concatenate(rays) if rays else np.empty((0, 5), np.float32), trail
        with self.grid_lock:
            floor_z = self.grid.floor_z if self.grid.leveled else None
        self.fixes, rays = self.line_up(rays, floor_z)
        rays = clean_rays(rays, floor_z)
        return rays, self.fixes.path(trail).round(3).tolist()

    def line_up(self, rays, floor_z, each=EACH):
        """rays 是从头开始的若干圈。返回各圈的修正和对齐后的全部射线。"""
        sweeps, shot = np.array(self.sweeps[:len(rays)]), np.repeat(np.arange(len(rays)), [len(r) for r in rays])
        rays = np.concatenate(rays)
        fixes = Fixes.of(rays[:, 2:5], shot, sweeps[:, 0], sweeps[:, 1:], floor_z, each)
        starts = fixes.eyes + fixes.moves
        return fixes, np.column_stack([starts[shot, :2], fixes.cloud(rays[:, 2:5], shot)]).astype(np.float32)

    def chart(self, points, rays, trail=()):
        """存图时的平面图和点云。原厂存下的点云稀，还混着走动的人和虚点，只在自己的点云太少时才用。"""
        own = len(rays) >= 2000
        with self.grid_lock:
            near, sure = self.grid.floor_z, self.grid.leveled
        close = rays[np.hypot(*(rays[:, 2:4] - rays[:, :2]).T) < 2.5, 2:5] if own else points
        found = level(close, near)                              # 狗站着时离地多高是量过的，只在附近微调
        if found is not None and sure and abs(found - near) > .06:
            found = near                                        # 地面不成一层，信起步时站着量的那次
        floor_z = found if found is not None else near if sure else None
        if not own or floor_z is None:
            return Floor(route.floorplan(points, rays, floor_z)), points
        grid = LiveGrid.of(rays, floor_z)
        return grid.floor(trail), tidy(grid.real(rays[:, 2:5].astype(float)))

    def join(self, old, new, rays, trail, pose):
        """把新建的一块对到旧图上，再让拓展坞并成一张。两次起步的定位各有几厘米误差，要先消掉。"""
        before, floor_z = self.points(old), self.book(old)[0].floor_z
        after = np.array(rays[:, 2:5], float) if len(rays) >= 2000 else transform(self.points(new), self.base)
        found = level(after, floor_z)
        dz = 0. if found is None else floor_z - found            # 起步时机身高低不同
        after[:, 2] += dz
        fix, middle, score = match(before, after, floor_z)
        if score < .25:                                          # 重合太少，不如相信起步时的定位
            fix = 0., 0., 0.
        self.correction, self.lift = (tuple(map(float, fix)), tuple(map(float, middle))), dz
        data = self.call("map_merge", 60., old=old, new=new, dz=dz, pose=list(corrected(self.base, *self.correction)))
        self.fetch(data["file"], data["size"])
        shutil.rmtree(self.folder(new))
        turn = corrected((0., 0., 0.), *self.correction)
        rays = np.column_stack([transform(rays[:, :2], turn), transform(rays[:, 2:4], turn), rays[:, 4] + dz])
        trail = transform(np.reshape(trail, (-1, 2)), turn).round(3).tolist()
        with contextlib.suppress(OSError):
            rays = np.concatenate([np.load(self.folder(old) / "rays.npy"), rays])
        # 第一圈偶尔只有走廊一侧的回波。合图后才能用旧地图里已确认的墙再核验一次。
        return data["file"], clean_rays(rays, floor_z), self.book(old)[1] + trail, pose and corrected(pose, *self.correction)

    def fetch(self, key, size):
        folder = self.folder(key)
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_private(folder / "map.pcd", self.download(key, size))

    def folder(self, key):
        if not key or Path(key).name != key:
            raise LinkError("地图编号无效")
        return self.store / Path(key).stem

    def download(self, key, size):
        parts, done = [], 0
        while done < size:
            block = base64.b64decode(self.call("map_read", 20., file=key, offset=done)["data"])
            if not block:
                raise LinkError("地图没有传完整")
            parts.append(block)
            done += len(block)
        return b"".join(parts)

    def map_data(self, key):
        folder = self.folder(key)
        return json.loads((folder / "floor.json").read_text()), self.points(key)

    def points(self, key):
        """这张地图的点云：有自己攒的就用自己的，旧地图只有原厂存的。"""
        file = self.folder(key) / "cloud.npy"
        return np.load(file).astype(float) if file.exists() else route.read_pcd(self.folder(key) / "map.pcd")

    def book(self, key):
        """电脑上存的平面图和走过的轨迹。"""
        if key not in self.floors:
            folder = self.folder(key)
            try:
                self.floors[key] = (Floor(json.loads((folder / "floor.json").read_text())),
                                    json.loads((folder / "trail.json").read_text()))
            except FileNotFoundError as error:
                raise LinkError("电脑上没有这张地图的平面图，请重新建图") from error
        return self.floors[key]

    def localize(self, key, x, y, yaw):
        self.check_halt()
        return self.relocate(key, x, y, yaw)

    def relocate(self, key, x, y, yaw):
        self.call("localize", 32., file=key, x=x, y=y, yaw=yaw)
        self.map = key
        deadline = time.monotonic() + 3
        while not (self.refresh()["map"] == key and self.located):
            if time.monotonic() > deadline:
                return False
        return True

    # 移动 -----------------------------------------------------------------

    def plan(self, x, y, avoid=None, *, sight=None):
        pose, key = self.pose, self.status.get("map")
        if not pose or not key:
            raise LinkError("还没有在地图上定位")
        floor, trail = self.book(key)
        blocks = self.barriers()
        try:
            doors = self.door_map[1] if self.door_map[0] == key else ()
            if sight and not avoid:
                return route.approach(floor.blocked_by(blocks) if blocks else floor, trail, pose[:2], (x, y), doors, sight, narrow=self.narrow_enabled, aisles=self.aisles)
            return route.route(floor.blocked_by(blocks) if blocks else floor, trail, pose[:2], (x, y), doors, avoid, narrow=self.narrow_enabled, aisles=self.aisles)
        except route.CommandError as error:
            raise LinkError(str(error), 409) from error

    def back_distance(self, pose):
        """只退回本次实际经过的直线段。定位跳变、转弯、后方没有宽处都不退。"""
        floor, trail = self.book(self.map)
        c, s = math.cos(pose[2]), math.sin(pose[2])
        best = 0.
        previous = pose[:2]
        for p in reversed(list(self.recent_path)):
            x, y = pose[0]-p[0], pose[1]-p[1]
            distance = x*c+y*s
            if (math.dist(previous, p) > .18 or abs(y*c-x*s) > .08
                    or distance > .55 or distance < -.04):
                break
            previous = p
            end = pose[0]-c*distance, pose[1]-s*distance
            if distance >= .18 and floor.clearance(*end) and floor.clear_path([pose[:2], end], trail):
                best = distance
        return best

    def recover(self, gate, progress, left):
        key = self.map, gate["door"]
        count = self.recoveries.get(key, 0)
        message = "在门 %s 前受阻，已停下，请检查门框和前后通道。" % gate["door"]
        if count >= 2 or not self.located:
            raise DoorBlocked(message)
        self.recoveries[key] = count+1
        pose = self.pose
        if not pose:
            raise DoorBlocked(message)
        if progress:
            progress(dict(recovery=dict(door=gate["door"], attempt=count+1,
                                        action="原地对正" if not count else "核对后方并退回宽处")))
        if not count:
            turn = wrap(gate["yaw"] - pose[2])
            if abs(turn) > .025:
                if not self.book(self.map)[0].clearance(*pose[:2], .35):
                    raise DoorBlocked(message)
                try:
                    result = self.walk(degrees=math.degrees(turn))
                except Blocked as error:
                    raise DoorBlocked(message + str(error)) from error
                if result["reason"] != "done":
                    raise DoorBlocked(message)
            return 0.
        distance = self.back_distance(pose)
        if not distance or distance > left:
            raise DoorBlocked(message)
        self.check_halt()
        try:
            result = self.call("retreat", 15., distance=distance)
        except Blocked as error:
            raise DoorBlocked(message + str(error)) from error
        if result["reason"] != "done" or result["moved_m"] > .6:
            raise DoorBlocked(message)
        return result["moved_m"]

    def goto(self, x, y, yaw, progress=None, timeout=300, limit=None, sight=None):
        """走到目标，遇到地图上没有的障碍就绕开。limit 是连绕路在内最多走多远。"""
        self.check_halt()
        self.require_standing()
        deadline = time.monotonic() + timeout
        walked, detours, waited = 0., 0, False
        avoid = jam = None
        capped = False
        self.recent_path.clear()
        while True:
            try:
                if sight and not detours:
                    plan = self.plan(x, y, sight=sight)
                else:
                    plan = self.plan(x, y, avoid) if avoid else self.plan(x, y)
            except LinkError as error:
                if jam and error.status == 409:
                    raise DoorBlocked("门 %s 前无法安全重新规划，已停下，请检查通道。" % jam["door"]) from error
                if not detours or error.status != 409:
                    raise
                if waited:
                    raise Blocked("路被挡住了，没有别的路能过去，已停下") from error
                waited = True                                # 挡路的可能是人，等一等再看
                self.rest(5.)
                self.spotted.clear()
                continue
            if not self.simulated and self.reroutes and not capped:
                # 现场的人同意的是这段路。绕路可以，但不能绕出去很远。
                capped, room = True, 2 * plan["length"] + 3.
                limit = room if limit is None else min(limit, room)
            if limit is not None and walked + plan["length"] > limit:
                raise Blocked("绕过去太远，超出这次允许走的距离，已停下")
            begin = self.pose
            self.remaining = None if limit is None else limit-walked
            self.revision = None
            try:
                self.travel(plan["path"], (x, y, yaw), progress, detours, max(5., deadline - time.monotonic()),
                            plan.get("crossings", []), plan.get("tight"))
                if self.revision:
                    (x, y, yaw), plan, extra = self.revision
                    walked += extra
                break
            except Blocked as error:
                self.check_halt()
                if not self.reroutes or getattr(error, "narrow", False):
                    raise  # 窄处新障碍：就地停住，不自动重试或后退
                if self.revision:
                    (x, y, yaw), plan, extra = self.revision
                    walked += extra
                    sight = avoid = jam = None
                detours += 1
                pose = self.pose or begin
                leg = min((self.leg or {}).get("index", 0), len(plan["path"])-2)
                walked += sum(math.dist(a,b) for a,b in zip(plan["path"][:leg],plan["path"][1:]))
                walked += math.dist(plan["path"][leg], pose[:2])
                gate = min(plan.get("crossings", []), key=lambda g: math.dist(g["center"], pose[:2]), default=None)
                if gate and self.simulated and math.dist(gate["center"], pose[:2]) <= 1.1:      # 真机不倒退脱困
                    if time.monotonic() >= deadline or not self.settle(.5, 4.):
                        raise LinkError("无法确认停稳，" + TAKEOVER) from error
                    jam = gate
                    delta = self.recover(gate, progress, math.inf if limit is None else limit-walked)
                    if not delta and abs(wrap(gate["yaw"]-pose[2])) <= .025:
                        # 停车时本来就已对正，再走一遍没有意义。直接检查能否安全后退。
                        delta = self.recover(gate, progress, math.inf if limit is None else limit-walked)
                    walked += delta
                    if delta:
                        avoid = pose
                    self.look()
                    continue
                if detours > 6 or time.monotonic() > deadline or not self.bump(error.distance):
                    raise
                if not self.settle(.5, 4.):
                    raise LinkError("无法确认停稳，" + TAKEOVER) from error
                self.look()
        pose = self.pose
        if not pose:
            raise LinkError("到达后丢失定位，" + TAKEOVER)
        return {"error_m": math.hypot(pose[0] - x, pose[1] - y), "stopped": True, "pose": pose, "detours": detours,
                "length": walked + plan["length"]}

    @staticmethod
    def stops(path, goal):
        return [[*b, math.atan2(c[1] - b[1], c[0] - b[0])] for b, c in zip(path[1:], path[2:])] + [list(goal)]

    def retarget(self, x, y, yaw):
        self.check_halt()
        old = self.way
        if not old:
            raise LinkError("当前没有行走中的导航")
        # 规划可能很慢或失败，期间不持有运动锁，不碰旧路径或驱动。
        plan = self.plan(x, y)
        with self.switch:
            if old is not self.way or not self.located or self.holding:
                raise LinkError("原导航已结束或状态变化，无法改道")
            leg = min((self.leg or {}).get("index", 0), len(old)-2)
            extra = self.revision[2] if self.revision else 0.
            extra += sum(math.dist(a, b) for a, b in zip(old[:leg], old[1:]))
            extra += math.dist(old[leg], self.pose[:2])
            if self.remaining is not None and extra + plan["length"] > self.remaining:
                raise LinkError("新路线超出本次里程限制，保留原路线")
            goal = x, y, yaw
            result = self.call("retarget", waypoints=self.stops(plan["path"], goal), crossings=plan["crossings"],
                               **({"tight": plan["tight"]} if plan.get("tight") else {}))
            self.revision = goal, plan, extra
            self.tight, self.way, self.leg = plan.get("tight"), plan["path"], None
            return result

    def travel(self, path, goal, progress, detours, timeout, crossings=(), tight=None):
        stops = self.stops(path, goal)
        done = threading.Event()

        def watch():
            while not done.wait(.4):
                pose = self.pose
                if pose:
                    revision = self.revision
                    target = revision[0] if revision else goal
                    narrow = (self.leg or {}).get("narrow")
                    progress({"state": "navigating", "detours": detours,
                              **({"narrow": narrow} if narrow else {}),
                              "goto": {"target": list(target[:2]), "path": self.ahead(pose)}})
        self.leg = None
        self.tight, self.way, self.holding = tight, path, False
        if progress:
            threading.Thread(target=watch, daemon=True).start()
        try:
            self.call("navigate", timeout, waypoints=stops, crossings=crossings, **({"tight": tight} if tight else {}))
        except LinkError as error:
            if not isinstance(error, (Interrupted, Blocked)) and "没有及时回应" in str(error):
                self.pause()
            raise
        finally:
            done.set()
            with self.switch:
                self.way = self.tight = None

    def look(self, times=3, timeout=1.5):
        """停稳后再看几圈。刚发现时只看到障碍的一角，马上规划会以为旁边挤得过去。"""
        end, deadline = self.looks + times, time.monotonic() + timeout
        while self.looks < end and time.monotonic() < deadline:
            self.check_halt()
            time.sleep(.05)

    def rest(self, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.check_halt()
            time.sleep(.1)

    # 绕障 -----------------------------------------------------------------

    def ahead(self, pose):
        return [list(pose[:2]), *(self.way or [])[1 + (self.leg or {}).get("index", 0):]]

    def around(self, message):
        """导航途中身边的雷达点。记下地图上没有的东西，挡在剩下的路上就让狗停下来重新规划。"""
        if self.map not in self.floors:
            return
        floor = self.floors[self.map][0]
        points = unpack(message)
        up = points[:, 2] - floor.floor_z
        fresh = floor.fresh(points[(up > .12) & (up < .9), :2])
        cells, counts = np.unique(np.floor(fresh / SPOT).astype(int), axis=0, return_counts=True)
        now = time.monotonic()
        for cell in map(tuple, cells[counts >= 3].tolist()):
            times, last = self.spotted.get(cell, (0, 0.))
            self.spotted[cell] = times + 1 if now - last < 3 else 1, now
        self.looks += 1
        if not self.way:
            return
        blocks = np.array(self.barriers()).reshape(-1, 2)
        if self.holding or not len(blocks):
            return
        narrow = (self.leg or {}).get("narrow")
        width = half_width(narrow["speed"], True, NORMAL_CLEAR) if narrow else NORMAL_CLEAR
        left, path = (.55 if narrow else 2.5), self.ahead(message["origin"])
        tight = (self.tight or [])[(self.leg or {}).get("index", 0):]
        for n, (a, b) in enumerate(zip(path, path[1:])):
            if self.tight:                                   # 过道两边本来就近，只看机身要扫过的那一条
                width = LANE if n < len(tight) and tight[n] else NORMAL_CLEAR
            a, step = np.array(a), np.subtract(b, a)
            long = float(np.hypot(*step))
            if long > 1e-3:
                k = ((blocks - a) @ step / long ** 2).clip(0, min(1., left / long))
                if np.hypot(*(a + k[:, None] * step - blocks).T).min() < width:
                    self.holding = True
                    threading.Thread(target=self.hold, daemon=True).start()
                    return
            left -= long
            if left <= 0:
                return

    def hold(self):
        with contextlib.suppress(LinkError):
            self.call("hold", 3.)

    def hold_for_review(self):
        """只终止当前运动。调用方等运动退出后还要核对停稳。"""
        self.call("hold", 3., review=True)

    def barriers(self):
        """途中发现、现在应该还在的障碍。见过两次才算，免得被一两个噪点拦住。"""
        now = time.monotonic()
        return [((x + .5) * SPOT, (y + .5) * SPOT) for (x, y), (times, last) in list(self.spotted.items())
                if times > 1 and now - last < REMEMBER]

    def bump(self, distance):
        """狗自己停下时，确保重新规划能避开挡它的东西。说不清是什么挡住的返回 False。"""
        pose = self.pose
        if not pose:
            return False
        c, s = math.cos(pose[2]), math.sin(pose[2])
        reach = 2.5 if distance is None else distance + .35
        for x, y in self.barriers():
            dx, dy = x - pose[0], y - pose[1]
            if -.2 < c * dx + s * dy < reach and abs(c * dy - s * dx) < (1. if distance is None else .45):
                return True
        if distance is None:
            return bool(self.holding)
        for far in (distance + .05, distance + .15):           # 雷达点太稀没记下来，就按它说的距离补一段
            for side in (-.2, -.1, 0., .1, .2):
                x, y = pose[0] + c * far - s * side, pose[1] + s * far + c * side
                self.spotted[math.floor(x / SPOT), math.floor(y / SPOT)] = 9, time.monotonic()
        return True

    def follow(self, path, yaw=None, tight=None):
        """建图途中沿一串点走。返回 reason：done、obstacle（连同 ahead）或 timeout。"""
        self.check_halt()
        self.require_standing()
        path = [list(map(float, p[:2])) for p in path]
        checks = []
        pose = self.pose
        if self.narrow_enabled and self.scanning and pose and self.grid is not None:
            if self.drawn:
                floor = self.drawn[1]
            else:
                with self.grid_lock:
                    floor = self.grid.floor()
            try:
                checks = route.passages(floor, [pose[:2], *path])
            except route.CommandError as error:
                raise LinkError(str(error), 409) from error
        result = self.call("follow", 240., path=path, yaw=yaw, crossings=checks, **({"tight": tight} if tight else {}))
        if not self.reroutes and result["reason"] == "obstacle":
            # 没开绕路时复用探索中断后的存图流程，不能让 Explorer 自动换路。
            raise Reconsider("建图途中发现障碍，已停车，请检查通道后重新确认。")
        return result

    def walk(self, meters=None, degrees=None, progress=None, tight=False):
        self.check_halt()
        self.require_standing()
        if self.narrow_enabled and meters and 0 < meters <= 2 and self.located and self.map in self.floors:
            x, y, yaw = self.pose
            end = (x+meters*math.cos(yaw), y+meters*math.sin(yaw))
            try:
                gates = route.passages(self.floors[self.map][0], [(x, y), end])
            except route.CommandError as error:
                # 短走的终点可能在桌后。已知直线不通时保持 walk 的 obstacle 返回约定。
                return {"reason": "obstacle", "moved_m": 0., "turned_deg": 0., "detail": str(error)}
            if gates:
                self.leg = None
                done = threading.Event()

                def watch():
                    while not done.wait(.3):
                        narrow = (self.leg or {}).get("narrow")
                        if narrow:
                            progress({"narrow": narrow})
                if progress:
                    threading.Thread(target=watch, daemon=True).start()
                try:
                    return self.call("walk", 60., meters=meters, gate=gates[0])
                finally:
                    done.set()
        return self.call("walk", 60., **({"meters": meters} if meters else {"degrees": degrees}), **({"tight": True} if tight else {}))

    def gesture(self, action):
        self.check_halt()
        if not self.simulated and self.settings.get("motion_extras") is not True:
            raise Unsupported("真机身体动作尚未启用")
        if action not in ("stand-up", "rise-sit", "recover") and (
                action, self.status.get("posture")) not in (("lie-down", "lying"), ("sit", "sitting")):
            self.require_standing()
        result = self.call("gesture", 35., action=action)
        self.status["posture"] = result["posture"]
        return result

    def require_standing(self):
        p = self.status.get("posture")
        if p == "lying":
            raise NotStanding(LYING_MESSAGE)
        if p == "sitting":
            raise NotStanding("狗正坐着，请先站起来并确认站稳")

    def light(self, level):
        result = self.call("light", level=level)
        self.status.update(result)
        return result

    def avoid(self, on):
        result = self.call("avoid", on=on)
        self.status.update(result)
        return result

    def pause(self):
        """立即停下。任何线程都可调用，不等模型和正在执行的指令。"""
        self.halt.set()
        try:
            self.call("stop", 9.)
            self.stop_failed = False
        except LinkError as error:
            self.stop_failed = True
            raise LinkError("无法确认停稳，请用遥控器接管") from error

    def depth(self, k=None):
        """建图后按关键帧编号取同期 D435i 数据，走动途中不传大图。"""
        if self.fake and k is not None and self.settings.get("interface"):
            from http.client import HTTPConnection
            port = int(os.environ.get("GO2_RUA_VIEW_PORT", "18871"))
            with contextlib.closing(HTTPConnection("127.0.0.1", port, timeout=4)) as http:
                http.request("GET", "/rgbd?key=" + str(k))
                response = http.getresponse()
                return json.loads(response.read()) if response.status == 200 else None
        return self.call("depth", 10., k=k) if k is not None else None

    def sim_home(self, key=None):
        """仿真里把狗搬回起点；给了地图就在上面定位好。位置是仿真自己放的，不用人来确认。"""
        self.map = None
        pose = self.call("sim_home", 20., file=key)["pose"]
        self.trail.clear()
        self.spotted.clear()
        if key and not self.relocate(key, *pose):
            raise LinkError("狗已回到起点，但没能定位")

    def sim_walk(self):
        self.call("sim_walk", 200.)

    def sim_box(self, on=True):
        """仿真里在路上放一个地图上没有的箱子：正走着就放在前方路线上，没走就放在狗前面。返回放在哪。"""
        if not on:
            self.call("sim_box")
            return None
        pose = self.pose
        if not pose:
            raise LinkError("还没有定位，不知道该放在哪")
        left, path = 1.7, self.ahead(pose)
        x, y = pose[0] + left * math.cos(pose[2]), pose[1] + left * math.sin(pose[2])
        for a, b in zip(path, path[1:]):
            long = math.dist(a, b)
            if long >= left:
                x, y = (a[k] + (b[k] - a[k]) * left / long for k in (0, 1))
                break
            left -= long
        self.call("sim_box", x=x, y=y)
        return [x, y]

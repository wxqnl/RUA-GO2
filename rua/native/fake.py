"""模拟狗：和 driver.Dog 同样的方法，背后是 rua.sim.room 的房间。驱动程序本身一行不改。

尽量照真狗的样子给数据，免得只在模拟里能用：XT16 只有 ±15° 的俯仰视场，点云有噪声；
地图原点是开始建图时的机身，不是地面；里程计和地图不同系；1102 只走直线，遇障停下不绕行。
"""
import io
import json
import math
import os
import tempfile
import threading
import time

import numpy as np

from rua.config import DEFAULTS
from rua.geometry import Camera, wrap
from rua.sim.room import BOXES, ROOM, render

from .driver import MOUNT, Odom, Refused, compose, inverse, moved, to_lidar, to_pose, write_pcd

HEIGHT = DEFAULTS["geometry"]["body_height"]
ODOM = (3., -2., 1.1)                          # 地图原点在里程计系里的位姿
W, H = 640, 360
# 有人带狗从 A 走到 B：先在桌边看一圈，再穿过门洞进另一间。数字对是走到的位置，face 是转到的朝向。
TOUR = [(0.9, -0.9), ("face", 0.88), (2.2, -1.1), ("face", 1.7), (1.4, -0.3), (0.4, 0.0), (-2.9, 0.0),
        ("face", 2.4), (-4.0, 0.9)]


def cast(origin, rays, boxes=BOXES):
    """射线打到房间或物体的距离。"""
    rays = np.where(np.abs(rays) < 1e-6, 1e-6, rays)
    inverse = 1 / rays
    lo, hi = (np.array(v, float) for v in ROOM)
    best = np.maximum((lo - origin) * inverse, (hi - origin) * inverse).min(1)
    for _, a, b, _ in boxes:
        t0, t1 = (np.array(a) - origin) * inverse, (np.array(b) - origin) * inverse
        enter, leave = np.minimum(t0, t1).max(1), np.maximum(t0, t1).min(1)
        hit = (enter < leave) & (enter > .02) & (enter < best)
        best[hit] = enter[hit]
    return best


def fan(azimuths, elevations):
    a, e = (v.ravel() for v in np.meshgrid(azimuths, elevations))
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], 1)


XT16 = fan(np.radians(np.arange(0, 360, .72)), np.radians(np.linspace(-15, 15, 16)))
CHIN = fan(np.radians(np.linspace(-80, 80, 60)), np.radians(np.linspace(-55, 25, 24)))


def blocked(x, y, radius=.22, boxes=BOXES):
    (x0, y0, _), (x1, y1, _) = ROOM
    if not (x0 + radius < x < x1 - radius and y0 + radius < y < y1 - radius):
        return True
    return any(a[2] < .5 and math.hypot(max(a[0] - x, 0, x - b[0]), max(a[1] - y, 0, y - b[1])) < radius
               for _, a, b, _ in boxes)


class FakeDog:
    name, fake = "Go2 模拟狗", True
    spot = 0., 0., 0.                          # 起点在世界里的位姿
    paused = False                             # 有一段导航被暂停，还没有结束

    def __init__(self):
        self.maps = os.environ.get("GO2_RUA_SIM_MAPS") or tempfile.mkdtemp(prefix="rua-maps-")
        self.x = self.y = self.z = self.yaw = 0.
        self.origin, self.level = (0., 0., 0.), 0.          # 当前地图的原点在世界里的位姿和高度
        self.command = (0., 0., 0., 0.)        # vx, vy, wz, 过期时刻
        self.target = None
        self.mapping, self.relocated = False, None
        self.voxels = {}
        self.actions = []
        self.remote_enabled = False
        self.light_level, self.avoidance = 0, True
        self.serial, self.posture = 0, "standing"
        self.boxes = BOXES
        self.quiet = False                     # 测试用：建图时不给原厂位姿
        self.slip = 0., 0., 0.                 # 测试用：建图时原厂定位滑开这么多，它存的图也跟着错
        self.rng = np.random.default_rng(7)
        self.echo_rng = np.random.default_rng(226)  # 自回波不改变环境噪声和里程计的随机序列
        self.camera = Camera(DEFAULTS["geometry"])

    def start(self, driver):
        self.driver = driver
        driver.on_battery(86)
        for work in (self.physics, self.scan):
            threading.Thread(target=work, daemon=True).start()

    def modules(self, launch):
        return []

    # 身体

    def advance(self, dt):
        now = time.monotonic()
        vx, vy, wz, until = self.command
        if self.target:
            vx, vy, wz = self.steer()
        elif now > until:
            vx = vy = wz = 0.
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        x, y = self.x + (c * vx - s * vy) * dt, self.y + (s * vx + c * vy) * dt
        if not blocked(x, y, boxes=self.boxes):
            self.x, self.y = x, y
        self.yaw = wrap(self.yaw + wz * dt)

    def physics(self):
        last = time.monotonic()
        turn = 0
        while True:
            time.sleep(.02)
            now = time.monotonic()
            self.advance(min(.1, now - last))
            last = now
            turn += 1
            jitter = self.rng.normal(0, .001, 3)
            x, y, yaw = compose(ODOM, (self.x, self.y, self.yaw))
            self.driver.on_odom(Odom(now, x + jitter[0], y + jitter[1], HEIGHT, 0., 0., wrap(yaw + jitter[2])))
            if turn % 5 == 0 and (self.relocated or (self.mapping and not self.quiet)):
                noise, here = self.rng.normal(0, .004, 3), compose(inverse(self.origin), (self.x, self.y, self.yaw))
                if self.mapping:
                    here = compose(self.slip, here)
                pose = to_pose(*(here + noise))
                self.driver.on_slam({"type": "mapping_info" if self.mapping else "pos_info", "errorCode": 0,
                                     "data": {"currentPose": pose, "address": self.relocated or "", "pcdName": ""}}, now)

    def steer(self):
        """原厂 1102：转向目标，直线走过去，再转到目标朝向。"""
        x, y, yaw, speed = self.target
        far = math.hypot(x - self.x, y - self.y)
        if far > .08:
            turn = wrap(math.atan2(y - self.y, x - self.x) - self.yaw)
            ahead = self.x + math.cos(self.yaw) * .35, self.y + math.sin(self.yaw) * .35
            if abs(turn) < .2 and blocked(*ahead, .1, self.boxes):
                return 0., 0., 0.
            return (speed if abs(turn) < .2 else 0.), 0., max(-.8, min(.8, turn * 2))
        turn = wrap(yaw - self.yaw)
        if abs(turn) > .05:
            return 0., 0., max(-.8, min(.8, turn * 2))
        self.target = None
        self.driver.on_slam({"type": "task_result", "errorCode": 0, "data": {"is_arrived": True}}, time.monotonic())
        return 0., 0., 0.

    # 雷达

    def xt16(self, near, height=HEIGHT):
        """XT16 原始圈里偶发的机背和支架回波。near 是相对光心的环境点。"""
        rng = self.echo_rng
        # 15:45 存档 70 圈中有 52 圈在下述高度、距离内见近点，中位 2 点、最多 16 点。
        # 这里在驱动抽到 5000 点、静止减采样之前生成。簇的位置和频率为近似。
        p = rng.random()
        if p < .15:
            return near
        n = rng.integers(3, 10) if p < .86 else rng.integers(12, 23)
        if rng.random() < .23:
            center = [-.21, rng.choice([-.035, .035]), .404]
        else:
            center = [-.345, rng.choice([-.09, .09]), .375]
        echo = rng.normal(center, [.012, .009, .012], (n, 3))
        radius = np.linalg.norm(echo[:, :2], axis=1, keepdims=True)
        echo[:, :2] *= np.clip(radius, .19, .39) / radius
        # 轻量模拟和 MuJoCo 的站高不同。先按离地高度采样，再换到光心系。
        echo[:, 2] = np.clip(echo[:, 2], .34, .42) - height - MOUNT[2]
        return np.concatenate((near, echo))

    def scan(self):
        while True:
            began = time.monotonic()
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            body = np.array([self.x, self.y, HEIGHT])

            def sample(rays, mount):
                far = cast(body + R @ mount, rays @ R.T, self.boxes)
                keep = far < 20
                return rays[keep] * (far[keep] + self.rng.normal(0, .008, keep.sum()))[:, None]
            near = self.xt16(sample(XT16, MOUNT))
            self.driver.on_lidar(to_lidar(near + MOUNT).astype(np.float32), began)
            self.driver.on_chin(sample(CHIN, np.array([.29, 0, .02])) + np.array([.29, 0, .02]), began)
            if self.mapping:
                points = moved(moved(moved(near + MOUNT, (self.x, self.y, self.yaw)), inverse(self.origin)), self.slip)
                for key, p in zip(map(tuple, np.floor(points / .04).astype(int)), points):
                    self.voxels.setdefault(key, p)
                self.driver.on_mapped(points.astype(np.float32), began)
            time.sleep(max(.01, began + .25 - time.monotonic()))

    def crate(self, x=None, y=None):
        """在当前地图的这个位置放一个地图上没有的箱子；不给位置就拿走。"""
        self.boxes = list(BOXES)
        if x is not None:
            x, y, _ = compose(self.origin, (x, y, 0.))
            self.boxes.append(("crate", (x - .2, y - .2, 0.), (x + .2, y + .2, .5), (184, 142, 92)))

    def home(self, driver):
        """直接把狗搬回起点，像真狗被抱走一样丢掉定位。返回起点在世界里的位姿。"""
        self.pause_nav()
        self.stop_move()
        self.mapping, self.relocated, self.boxes = False, None, BOXES
        self.place()
        return self.spot

    def place(self):
        self.x, self.y, self.yaw = self.spot

    # 原厂服务

    def slam(self, api, data, timeout):
        if api == 1801:
            self.origin, self.level = (self.x, self.y, self.yaw), self.z
            self.voxels, self.mapping, self.relocated = {}, True, None
        elif api == 1802:
            self.save(data["address"])
            self.mapping = False
        elif api == 1804:
            try:                                              # 地图原点跟着文件走，重启模拟后还能定位
                with open(data["address"] + ".world") as f:
                    origin = json.load(f)
            except (OSError, ValueError):
                raise Refused("原厂 SLAM 拒绝了 1804：地图不存在（507）")
            here = compose(inverse(origin[:3]), (self.x, self.y, self.yaw))
            yaw = 2 * math.atan2(data["q_z"], data["q_w"])
            if math.hypot(data["x"] - here[0], data["y"] - here[1]) > 1. or abs(wrap(yaw - here[2])) > .7:
                raise Refused("原厂 SLAM 拒绝了 1804：relocation failed（507）")
            self.origin, self.level = tuple(origin[:3]), origin[3]
            self.mapping, self.relocated = False, data["address"]
        elif api == 1102:
            if self.paused or self.target:     # 真狗 2026-12-24 18:39–18:51：先结束旧任务并报没有到达，再启动新的
                self.paused, self.target = False, None
                self.driver.on_slam({"type": "task_result", "errorCode": 0, "data": {"is_arrived": False}},
                                    time.monotonic())
                time.sleep(.3)
            p = data["targetPose"]
            goal = compose(self.origin, (p["x"], p["y"], 2 * math.atan2(p["q_z"], p["q_w"])))
            self.target = (*goal, data["speed"])
        elif api == 1901:
            self.mapping, self.relocated, self.target = False, None, None

    def save(self, path):
        write_pcd(path, np.array(list(self.voxels.values())))
        with open(path + ".world", "w") as f:
            json.dump([*self.origin, self.level], f)

    def pause_nav(self):
        self.paused = self.paused or self.target is not None
        self.target = None

    def move(self, vx, vy, wz):
        self.command = vx, vy, wz, time.monotonic() + .4
        return 0

    def stop_move(self):
        self.command = 0., 0., 0., 0.
        return 0

    def feedback(self):
        return self.serial, self.posture

    def device(self, name, value=None):
        field = {"light": "light_level", "avoid": "avoidance"}[name]
        if value is not None:
            setattr(self, field, value)
        return 0, getattr(self, field)

    def remote(self, active):
        self.remote_enabled = active
        return 0

    def avoid_move(self, vx, vy, wz):
        if not self.remote_enabled or not self.avoidance:
            return 3104
        return self.move(vx, vy, wz)

    def balance(self):
        return 0

    def gesture(self, name):
        if name in ("heart", "content", "recover"):
            return 3203
        self.serial += 1
        self.posture = {"lie-down": "lying", "sit": "sitting"}.get(name, "standing")
        self.actions.append(name)
        return 0

    def image(self):
        pose = {"x": self.x, "y": self.y, "yaw": self.yaw}
        out = io.BytesIO()
        render(self.camera.in_map(pose), self.camera.intrinsics(W, H), W, H).save(out, "JPEG", quality=85)
        return out.getvalue()

    def tour(self, driver):
        """扮演拿遥控器的人带狗走一遍，不经过驱动的运动保护。"""
        driver.halt.clear()
        for goal in TOUR:
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline:
                if driver.halt.is_set() or driver.closed.is_set():
                    raise Refused("带路已停止")
                if goal[0] == "face":
                    turn, far = wrap(goal[1] - self.yaw), 0.
                    if abs(turn) < .05:
                        break
                else:
                    far = math.hypot(goal[0] - self.x, goal[1] - self.y)
                    if far < .1:
                        break
                    turn = wrap(math.atan2(goal[1] - self.y, goal[0] - self.x) - self.yaw)
                self.move(0. if abs(turn) > .4 else min(.45, .1 + far), 0., max(-.7, min(.7, turn * 2)))
                time.sleep(.04)
            else:
                raise Refused("模拟带路卡住了")
            if goal[0] == "face":
                time.sleep(.6)
        self.stop_move()
        return {}

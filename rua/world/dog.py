"""MuJoCo 里的狗在原厂服务看来的样子：传感器、定位和 1102 导航。

物理在另一个进程（body.py），画面在另一个进程（eye.py）。这里假设的和真机不同之处：
定位直接取自仿真真值加噪声，没有真的跑 SLAM；里程计带累积漂移；1102 只走直线，遇障停下不绕行。
"""
import math
import time

import mujoco
import numpy as np

from rua.geometry import rotation, wrap
from rua.native.driver import NORMAL_CLEAR, VENDOR_STOP, half_width
from rua.native.driver import MOUNT, Odom, Refused, compose, inverse, moved, to_lidar, to_pose
from rua.native.fake import CHIN as CHIN_RAYS, ODOM, FakeDog, fan

from .body import MOVES, POSTURES
from .layouts import current, interference
from .room import CHIN, build
from .sensors import OfficeNoise, sample

# 有人带狗走一遍：先在桌边看一圈，再穿过门洞进里间，看书架和沙发
TOUR = [(0.9, -0.9), ("face", 0.88), (2.1, -1.0), ("face", 1.35), ("face", -.7), (1.4, -0.3), (0.4, 0.0), (-2.9, 0.0),
        ("face", 2.5), ("face", -2.5), (-3.7, 0.4), ("face", -2.0)]
XT16 = fan(np.radians(np.arange(0, 360, .72)), np.radians(np.linspace(-15, 15, 16)))


class SimDog(FakeDog):
    name = "Go2 MuJoCo"

    def __init__(self, state, order, lock, eye, spot):
        super().__init__()
        self.spot = tuple(spot)
        self.state, self.order, self.shared, self.eye = state, order, lock, eye
        self.model = build()
        self.data = mujoco.MjData(self.model)
        self.noise = OfficeNoise(self.model) if interference() else None
        self.serial = 0.
        self.ahead = 9.
        self.read()

    def read(self):
        with self.shared:
            self.body = np.array(self.state[:41])
        w, x, y, z = self.body[3:7]
        self.x, self.y, self.z = self.body[:3]
        self.yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        self.roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        self.pitch = math.asin(max(-1, min(1, 2 * (w * y - z * x))))

    def drive(self, vx, vy, wz, hold=.4):
        with self.shared:
            self.order[:4] = vx, vy, wz, time.monotonic() + hold

    # 身体

    def physics(self):
        self.read()
        last, odom, turn = (self.x, self.y, self.yaw), ODOM, 0
        last_time = time.monotonic()
        while True:
            time.sleep(.02)
            now = time.monotonic()
            self.read()
            pose = self.x, self.y, self.yaw
            step = compose(inverse(last), pose) if math.dist(last[:2], pose[:2]) < .3 else (0., 0., 0.)
            # 被搬走时脚没迈步，里程计不知道。位置噪声只影响传感器，绝不写回真值和控制。
            measured = self.noise.pose(pose, step, now - last_time) if self.noise else pose
            last, last_time = pose, now
            # 腿式里程计：距离偏大 1.2%，每走 1 m 航向偏 0.4°
            odom = compose(odom, (step[0] * 1.012, step[1] * 1.012, step[2] + math.radians(.4) * step[0]))
            reading = compose(odom, compose(inverse(pose), measured)) if self.noise else odom
            self.driver.on_odom(Odom(now, reading[0], reading[1], self.z, self.roll, self.pitch, reading[2]))
            if self.target:
                self.drive(*self.steer(), .2)
            elif now < self.command[3]:
                self.drive(*self.command[:3], self.command[3] - now)
            turn += 1
            if turn % 5 == 0 and (self.relocated or self.mapping):
                x, y, yaw = compose(self.slip if self.mapping else (0., 0., 0.), compose(inverse(self.origin), measured))
                noise = self.rng.normal(0, .004, 3)
                self.driver.on_slam({"type": "mapping_info" if self.mapping else "pos_info", "errorCode": 0, "data": {
                    "currentPose": to_pose(x + noise[0], y + noise[1], yaw + noise[2], self.z - self.level),
                    "address": self.relocated or "", "pcdName": ""}}, now)

    def steer(self):
        """原厂 1102：转向目标，直线走过去，再转到目标朝向。"""
        x, y, yaw, speed = self.target
        far = math.hypot(x - self.x, y - self.y)
        turn = wrap(math.atan2(y - self.y, x - self.x) - self.yaw)
        if far > .10 and not (far < .25 and abs(turn) > 1.2):      # 已经擦过目标就不回头
            if abs(turn) > .3:
                return 0., 0., max(-.8, min(.8, turn * 1.8))
            if self.avoidance and self.ahead < VENDOR_STOP:
                return 0., 0., 0.
            return min(speed, .10 + far * .8), 0., max(-.6, min(.6, turn * 1.8))
        turn = wrap(yaw - self.yaw)
        if abs(turn) > .06:
            return 0., 0., math.copysign(max(.2, min(.8, abs(turn) * 1.8)), turn)
        self.target = None
        self.drive(0., 0., 0.)
        self.driver.on_slam({"type": "task_result", "errorCode": 0, "data": {"is_arrived": True}}, time.monotonic())
        return 0., 0., 0.

    # 雷达

    def scan(self):
        while True:
            began = time.monotonic()
            self.data.qpos[:19] = self.body[:19]
            mujoco.mj_kinematics(self.model, self.data)
            x, y, z, yaw, roll, pitch = self.x, self.y, self.z, self.yaw, self.roll, self.pitch
            R = rotation(roll, pitch, yaw)

            origin = np.array([x, y, z])
            # 用静立高度换算，簇固定在机身上，随步态一起升降。
            near = self.xt16(sample(self.model, self.data, origin, R, XT16, MOUNT, self.rng, self.noise), .31)
            self.driver.on_lidar(to_lidar(near + MOUNT).astype(np.float32), began)
            chin = sample(self.model, self.data, origin, R, CHIN_RAYS, CHIN, self.rng) + CHIN
            self.driver.on_chin(chin, began)
            body = np.concatenate([near + MOUNT, chin])
            # 1102 和避障 Move 的停车逻辑只是模拟假设，实际固件表现未知。
            width = half_width(self.command[0], self.remote_enabled, NORMAL_CLEAR)
            front = body[(np.abs(body[:, 1]) < width) & (body[:, 0] > .4) & (body[:, 2] > -.15) & (body[:, 2] < .4), 0]
            self.ahead = float(np.partition(front, 2)[2]) if len(front) > 2 else 9.
            if self.mapping:
                points = moved(moved((near + MOUNT) @ R.T + np.array([x, y, z]), inverse(self.origin), -self.level), self.slip)
                for key, p in zip(map(tuple, np.floor(points / .04).astype(int)), points):
                    self.voxels.setdefault(key, p)
                self.driver.on_mapped(points.astype(np.float32), began)
            time.sleep(max(.01, began + .2 - time.monotonic()))

    # 原厂服务

    def slam(self, api, data, timeout):
        super().slam(api, data, timeout)
        if api == 1901:
            self.drive(0., 0., 0.)

    def avoid_move(self, vx, vy, wz):
        if vx > 0 and self.ahead < VENDOR_STOP:
            return super().avoid_move(0., 0., 0.)
        return super().avoid_move(vx, vy, wz)

    def pause_nav(self):
        super().pause_nav()
        self.drive(0., 0., 0.)

    def place(self):
        with self.shared:
            self.order[6] += 1
            asked = self.order[6]
        deadline = time.monotonic() + 8
        while self.state[42] != asked:
            if time.monotonic() > deadline:
                raise Refused("仿真里的狗没能回到起点，请重启仿真")
            time.sleep(.05)
        time.sleep(.3)                                              # 等传感器都换到新位置

    def feedback(self):
        with self.shared:
            return int(self.state[43]), POSTURES[int(self.state[44])]

    def stop_move(self):
        with self.shared:
            if self.state[39] or self.order[4] != self.state[43]:
                self.serial += 1
                self.order[4:6] = self.serial, -1
        self.drive(0., 0., 0.)
        return super().stop_move()

    def gesture(self, name):
        if name not in MOVES:
            return 3203
        with self.shared:
            if self.state[38] or self.state[39] or self.order[4] != self.state[43]:
                return 3104
            self.serial += 1
            self.order[4:6] = self.serial, list(MOVES).index(name)
        return 0

    def image(self):
        return self.eye()

    def tour(self, driver):
        """扮演拿遥控器的人，按实测位置带狗走。"""
        if current().guide:
            raise Refused("请直接告诉我想看哪间房，我会自己探索")
        self.pause_nav()
        route = ([(-2.9, 0.), (.4, 0.)] if self.x < -2 else []) + TOUR
        for goal in route:
            deadline = time.monotonic() + 60
            while True:
                if driver.halt.is_set() or time.monotonic() > deadline:
                    self.stop_move()
                    raise Refused("带路已停止" if driver.halt.is_set() else "模拟带路卡住了")
                if goal[0] == "face":
                    turn, far = wrap(goal[1] - self.yaw), 0.
                    if abs(turn) < .06:
                        break
                else:
                    far = math.hypot(goal[0] - self.x, goal[1] - self.y)
                    if far < .15:
                        break
                    turn = wrap(math.atan2(goal[1] - self.y, goal[0] - self.x) - self.yaw)
                vx = 0. if abs(turn) > .4 else min(.4, .12 + far * .6)
                wz = math.copysign(max(.15, min(.7, abs(turn) * 1.6)), turn) if goal[0] == "face" else max(-.7, min(.7, turn * 1.6))
                self.move(vx, 0., wz)
                driver.on_sticks(vx / .6, 0., wz / 1.2)
                time.sleep(.04)
            if goal[0] == "face":
                self.stop_move()
                time.sleep(1.)
        self.stop_move()
        return {}

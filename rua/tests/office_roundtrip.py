"""office 无画面物理回放。使用复制的地图和 .world 坐标，仿真时钟下串联原生导航与双雷达。"""
import json

import numpy as np

from rua import robot as base
from rua.config import Config
from rua.native import driver, robot
from rua.native.driver import compose, inverse
from rua.tests.motion_lab import Lab
from rua.world import dog
from rua.world.body import Body
from rua.world.layouts import current


class Office(Lab):
    ahead = 9.

    def __init__(self, folder, scene):
        super().__init__(Body(*current().start))
        key = scene["map"]
        world = json.loads((folder / "dock-maps" / (key + ".world")).read_text())
        self.origin, self.level = tuple(world[:3]), world[3]
        d = self.driver
        d.file, d.speed = key, .4
        d.low = driver.LOW-scene["geometry"]["body_height"]
        slam = d.on_slam

        def mapped(message, t):
            if message["type"] == "pos_info":
                p = message["data"]["currentPose"]
                m = compose(inverse(self.origin), (p["x"], p["y"], driver.yaw_of(p)))
                message["data"]["currentPose"] = driver.to_pose(*m, p["z"]+.31-self.level)
            slam(message, t)
        d.on_slam = mapped
        self.sleep(.45)

    def step(self, count):
        b = self.body
        self.x, self.y, self.yaw = *b.data.qpos[:2], b.yaw()
        if self.target:
            b.go(*dog.SimDog.steer(self))
        super().step(count)
        if self.driver.chin[1] is not None and self.driver.chin[0] == self.clock:
            x, y, z = np.concatenate([self.driver.lidar[1], self.driver.chin[1]]).T
            width = driver.half_width(b.command[0], self.remote_enabled, driver.NORMAL_CLEAR)
            front = x[(np.abs(y) < width) & (x > .4) & (z > -.15) & (z < .4)]
            self.ahead = np.partition(front, 2)[2] if len(front) > 2 else 9.

    def avoid_move(self, vx, vy, wz):
        if vx > 0 and self.ahead < driver.VENDOR_STOP:
            vx = vy = wz = 0.
        return super().avoid_move(vx, vy, wz)


class Local(robot.NativeRobot):
    def __init__(self, folder, scene, lab):
        super().__init__(Config(folder), fake=True)
        self.lab, self.map = lab, scene["map"]
        self.door_map = self.map, scene["doors"]
        self.book(self.map)
        self.status.update(map=self.map, state="idle", pose=True)
        self.lab.driver.out.send = self.receive_local

    @property
    def pose(self):
        f = self.lab.driver.fix
        return f.x, f.y, f.yaw

    @property
    def online(self):
        return True

    def receive_local(self, msg, *args):
        if msg["event"] in ("around", "progress", "pose"):
            self.receive(msg)

    def call(self, op, timeout=8., **args):
        d = self.lab.driver
        if op != "hold":
            d.held.clear()
        try:
            return getattr(d, op)(**args)
        except driver.Blocked as e:
            b = robot.Blocked(str(e), e.distance)
            b.narrow = getattr(e, "narrow", False)
            raise b from e
        except driver.Refused as e:
            raise robot.LinkError(str(e)) from e

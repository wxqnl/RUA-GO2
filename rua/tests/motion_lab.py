"""仅仿真。按 MuJoCo 时钟运行实际驱动闭环，不把碰撞计数或几何真值传给控制器。"""
import math
from unittest.mock import Mock, patch

import numpy as np

from rua.geometry import rotation
from rua.native import driver
from rua.native.driver import Driver, Odom, to_lidar, to_pose
from rua.native.fake import CHIN as CHIN_RAYS, FakeDog
from rua.world.body import Body, DT, MOVES
from rua.world.dog import XT16
from rua.world.room import CHIN
from rua.world.sensors import sample


class Lab(FakeDog):
    def __init__(self, body, seed=118):
        super().__init__()
        self.body = body
        self.rng = np.random.default_rng(seed)
        self.driver = Driver(self, None, True, .35, body=.31)
        self.driver.out = Mock()
        self.driver.file = "lab.pcd"
        self.clock = 20.
        self.scan_at = self.fix_at = self.clock
        self.stamps = []
        self.min_up, self.min_height, self.depth = 1., 1., 0.
        self.sleep(.25)

    def feedback(self):
        return self.serial, self.body.posture()

    def monotonic(self):
        return self.clock

    def sleep(self, seconds):
        n = round(seconds / DT)
        while n > 0:
            count = min(10, n)
            self.step(count)
            n -= count

    def step(self, count):
        b, d = self.body, self.driver
        for _ in range(count):
            b.step()
            self.min_up = min(self.min_up, -b.local((0., 0., -1.))[2])
            self.min_height = min(self.min_height, b.data.qpos[2])
            if b.data.ncon:
                self.depth = max(self.depth, -b.data.contact.dist.min())
        self.clock += DT * count
        now = d.heard = self.clock
        x, y, z, w, i, j, k = b.data.qpos[:7]
        roll = math.atan2(2*(w*i+j*k), 1-2*(i*i+j*j))
        pitch = math.asin(2*(w*j-k*i))
        yaw = b.yaw()
        d.on_odom(Odom(now, x, y, z, roll, pitch, yaw))
        self.stamps.append((now, x, y, yaw, *b.command))
        if now >= self.fix_at:
            self.fix_at = now + .099
            pose = to_pose(*(np.array([x, y, yaw]) + self.rng.normal(0, .004, 3)), z-.31)
            d.on_slam(dict(type="pos_info", data=dict(currentPose=pose, address=d.file)), now)
        if now >= self.scan_at:
            self.scan_at = now + .199
            R = rotation(roll, pitch, yaw)
            def cloud(rays, mount):
                return sample(b.model, b.data, b.data.qpos[:3], R, rays, mount, self.rng) + mount
            d.on_lidar(to_lidar(cloud(XT16, driver.MOUNT)), now)
            d.on_chin(cloud(CHIN_RAYS, CHIN), now)

    def gesture(self, name):
        if name not in MOVES:
            return 3203
        if not self.body.gesture(name):
            return 3104
        self.serial += 1
        return 0

    def move(self, vx, vy, wz):
        self.body.go(vx, vy, wz)
        return 0

    def stop_move(self):
        self.body.go(0., 0., 0.)
        return 0


def actions():
    b = Body()
    for action in MOVES:
        errors = []
        for trial in range(4):
            b.place(0., 0., 0.)
            lab = Lab(b, 117 + trial)
            d = lab.driver
            with patch.object(driver, "time", lab):
                if action in ("rise-sit", "stand-up"):
                    d.gesture("sit" if action == "rise-sit" else "lie-down")
                result = d.gesture(action)
                assert result["settled"] and result["posture"] == b.posture(), result
                gesture_depth = lab.depth
                if trial == 3:
                    if result["posture"] in ("sitting", "lying"):
                        assert d.gesture("stand-up")["settled"]
                    assert d.located and d.posture == "standing"
                    assert d.walk(meters=.28)["reason"] == "done"
                    lab.sleep(1.)
                    assert d.located and b.posture() == "standing"
                errors.append(math.dist((d.fix.x, d.fix.y), b.data.qpos[:2]))
                print(action, trial+1, result["posture"], "hits", b.hits,
                      "tilt_deg %.2f z_min %.3f action_depth_mm %.2f total_depth_mm %.2f loc_mm %.2f" %
                      (math.degrees(math.acos(lab.min_up)), lab.min_height, gesture_depth*1000, lab.depth*1000, errors[-1]*1000),
                      flush=True)
                assert not b.hits and lab.min_up > .5 and lab.min_height > .07
                assert gesture_depth < .02 and errors[-1] < .03


if __name__ == "__main__":
    actions()

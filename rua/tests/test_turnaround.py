"""窄段闭环的确定性用例。假时钟和机身反馈，使用驱动自身的保护与停障判断。"""
import math
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rua.native import driver
from rua.native.driver import Blocked, Driver, Fix, Odom, Refused, compose, wrap


class Rig:
    def __init__(self, x, yaw, response=1.):
        self.pose = x, 0., yaw
        self.t = 10.
        self.response = response
        self.commands = []
        self.obstacle = lambda t: []
        angles = np.arange(96)*math.pi/48
        self.cloud = np.c_[2*np.cos(angles), 2*np.sin(angles), np.zeros_like(angles)]
        dog = Mock(fake=True)
        dog.device.return_value = 0, True
        dog.remote.return_value = 0
        dog.avoid_move.side_effect = self.move
        d = self.d = Driver(dog, None, motion=True)
        d.out = Mock()
        d.mode, d.file = "navigating", "map.pcd"
        self.update()

    def update(self):
        d = self.d
        x, y, yaw = self.pose
        d.heard = self.t
        d.fix = Fix(self.t, x, y, 0., yaw, d.file)
        d.track.append(Odom(self.t, x, y, .31, 0., 0., yaw))
        d.facing = self.t, self.cloud
        d.chin = self.t, np.array(self.obstacle(self.t-10.), dtype=float).reshape(-1, 3)

    def monotonic(self):
        return self.t

    def move(self, vx, vy, wz):
        self.commands.append((self.pose[0], vx, vy, wz))
        return 0

    def sleep(self, dt):
        self.t += dt
        _, vx, vy, wz = self.commands[-1]
        self.pose = compose(self.pose, (vx*dt, vy*dt, wz*dt*self.response)) if self.response else self.pose
        self.update()

    def cross(self, end=.9, yaw=0., half=.1):
        gate = dict(width=.70, center=(0., 0.), yaw=0., index=0, half=half)
        with patch.object(driver, "time", self):
            self.d.cross(gate, (end, 0., yaw), self.t, 1, .35)


class Turnaround(unittest.TestCase):
    def released(self, rig):
        self.assertEqual(rig.commands[-1][1:], (0., 0., 0.))
        self.assertEqual([c.args for c in rig.d.dog.remote.call_args_list], [(True,), (False,)])
        self.assertIsNone(rig.d.crossing)

    def test_entry_and_exit(self):
        for angle in (0, 90, 180, -90, -179):
            with self.subTest(angle=angle):
                rig = Rig(-.9, math.radians(angle))
                rig.cross(yaw=math.pi)
                self.assertAlmostEqual(rig.pose[0], .9, delta=.06)
                self.assertLess(abs(wrap(rig.pose[2]-math.pi)), .075)
                self.assertTrue(all(abs(wz) <= .55 for _, _, _, wz in rig.commands))
                self.released(rig)

    def test_turn_time_in_budget(self):
        # 近距离目标，两个慢转合计超过旧的总时限。
        rig = Rig(-1.1, math.pi, response=.55)
        rig.cross(end=-.9, yaw=math.pi)
        self.assertGreater(rig.t-10, 12+3*.20/.16)
        self.released(rig)

    def test_stalled_in_each_phase(self):
        for x, yaw, goal in ((-.9, 0., 0.), (-.9, math.pi, 0.), (.9, 0., math.pi), (0., math.pi, 0.)):
            with self.subTest(x=x, yaw=yaw, goal=goal):
                rig = Rig(x, yaw, response=0.)
                with self.assertRaisesRegex(Blocked, "无法安全前进"):
                    rig.cross(yaw=goal)
                self.assertAlmostEqual(rig.t-10, 4., delta=.06)
                self.released(rig)

    def test_oscillation_does_not_buy_time(self):
        rig = Rig(-.9, math.pi, response=0.)
        def rock(t):
            rig.pose = (-.9, 0., math.pi + .16*math.sin(t*10))
            return []
        rig.obstacle = rock
        with self.assertRaisesRegex(Blocked, "无法安全前进"):
            rig.cross()
        self.assertLess(rig.t-10, 4.4)
        self.released(rig)

    def test_clear_gate_from_both_sides(self):
        for entering in (True, False):
            with self.subTest(entering=entering):
                rig = Rig(0., math.pi) if entering else Rig(-.9, 0.)
                end, goal = (.9, 0.) if entering else (0., math.pi)
                rig.cross(end=end, yaw=goal, half=.38)
                turns = [x for x, vx, vy, wz in rig.commands if abs(wz) > .01 and vx == 0.]
                self.assertTrue(turns)
                self.assertTrue(all((x < -.6 if entering else x > .6) for x in turns))
                self.assertAlmostEqual(rig.pose[0], end, delta=.06)
                self.assertLess(abs(wrap(rig.pose[2]-goal)), .075)
                self.released(rig)

    def test_just_outside_gate_leaves_room_to_start(self):
        # 转身半径已经离开门边，但最后 0.45 rad 的前向停车区仍会扫到门框。
        rig = Rig(-.46, math.pi)
        rig.cross()
        turns = [x for x, vx, vy, wz in rig.commands if abs(wz) > .01 and vx == 0.]
        self.assertLess(turns[0], -.1-driver.passage_stop(.16))
        self.released(rig)

    def test_dynamic_block_during_exit_spin(self):
        rig = Rig(.9, 0.)
        rig.obstacle = lambda t: [[0., -.38, 0.]]*3 if t >= .5 else []
        with self.assertRaisesRegex(Blocked, "发现障碍"):
            rig.cross(yaw=math.pi)
        self.assertLess(rig.t-10, .56)
        self.released(rig)

    def test_no_blind_turn_or_motion_into_obstacle(self):
        for kind in ("sideways", "front", "partial", "stale", "no_room"):
            with self.subTest(kind=kind):
                rig = Rig(0., math.pi/2 if kind == "sideways" else math.pi)
                if kind == "front":
                    rig.d.chin = rig.t, np.tile([.52, 0., .05], (3, 1))
                if kind == "partial":
                    rig.d.facing = rig.t, rig.cloud[:48]
                if kind == "stale":
                    rig.d.chin = rig.t-.66, rig.cloud
                if kind == "no_room":
                    rig.obstacle = lambda t: [[0., .35, 0.]]*3
                with self.assertRaises(Refused):
                    rig.cross()
                self.assertFalse(any(wz for _, _, _, wz in rig.commands))
                if kind != "no_room":
                    self.assertEqual(len(rig.commands), 1)
                self.released(rig)


if __name__ == "__main__":
    unittest.main()

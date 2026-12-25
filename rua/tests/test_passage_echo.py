"""窄处检查只用机身以外的回波。两路输入都是机身系。"""
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rua.native import driver


class PassageEcho(unittest.TestCase):
    def setUp(self):
        with patch.object(driver, "Out"):
            self.d = driver.Driver(Mock(fake=True), None)
        self.d.devices["avoid"] = True
        self.t = time.monotonic()
        self.d.track.append(driver.Odom(self.t, 0., 0., .277, 0., 0., 0.))
        # 按单帧的范围合成 40 个机背点。外部每扇区恰好三个远点。
        self.back = np.c_[np.linspace(-.18, -.03, 40), np.linspace(-.13, .13, 40),
                          np.linspace(-.01, .04, 40)]
        a = np.repeat((np.arange(12) + .5) * np.pi / 6, 3)
        self.far = np.c_[2*np.cos(a), 2*np.sin(a), np.zeros_like(a)]
        self.d.facing = self.t, np.vstack([self.back, self.far])
        self.d.chin = self.t, np.empty((0, 3))

    def test_straight(self):
        self.assertIsNone(self.d.passage_scan(0., driver.CRAWL, 0., .7))
        self.d.chin = self.t, np.array([[.365, y, 0.] for y in (-.01, 0., .01)])
        with self.assertRaises(driver.Blocked):
            self.d.passage_scan(0., driver.CRAWL, 0., .7)

    def test_spin(self):
        gate = dict(width=.7)
        self.assertTrue(self.d._turn_room(gate, 1., 0., 0.))
        self.assertIsNone(self.d.passage_scan(driver.PASS_TURN, 0., 0., .7))
        side = [[x, -.17, 0.] for x in (-.01, 0., .01)]
        self.d.facing = self.t, np.vstack([self.d.facing[1], side])
        self.assertFalse(self.d._turn_room(gate, 1., 0., 0.))
        with self.assertRaises(driver.Blocked):
            self.d.passage_scan(driver.PASS_TURN, 0., 0., .7)

    def test_body_cannot_fill_missing_sector(self):
        self.d.facing = self.t, self.far[3:]
        self.d.chin = self.t, np.tile([.1, .03, 0.], (3, 1))
        with self.assertRaisesRegex(driver.Refused, "未扫全"):
            self.d._turn_room(dict(width=.7), 1., 0., 0.)

    def test_box_before_leveling(self):
        self.d.track.append(self.d.odom._replace(roll=.1, pitch=-.1))
        inside = np.array([[.355, .16, .15], [-.355, -.16, -.19]])
        outside = np.array([[-.365, 0., 0.], [.1, 0., .16], [0., 0., -.20]])
        self.d.facing = self.t, inside
        self.d.chin = self.t, outside
        np.testing.assert_allclose(self.d._passage_points(), driver.upright(outside, .1, -.1))


if __name__ == "__main__":
    unittest.main()

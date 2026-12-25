"""建图时原厂定位滑掉：我们的地图和存下的原厂地图都不能叠出第二间房。

2026-12-24 19:07 真机：狗在椅子边站着没动，原厂位姿 10 秒漂出 1.8 米、转了 90 度。"""
import math
import time
import unittest

import numpy as np

from rua.floor import FREE
from rua.native import route
from rua.native.driver import compose, inverse, moved
from rua.tests.inside import Inside

FAR = .5, .9, 1.55


class SlipTest(unittest.TestCase):
    def robot(self):
        robot = Inside()
        self.addCleanup(robot.close)
        robot.start()
        robot.start_map()
        time.sleep(1.5)
        return robot

    def off(self, robot):
        dog = robot.dog
        true = compose(inverse(dog.origin), (dog.x, dog.y, dog.yaw))
        return math.dist(robot.pose[:2], true[:2]), abs(math.remainder(robot.pose[2] - true[2], math.tau))

    def drift(self, robot, seconds):
        """像真机那样，站着不动，原厂位姿一点点漂走。"""
        worst, began = 0., time.monotonic()
        while time.monotonic() - began < seconds:
            k = min(1., (time.monotonic() - began) / seconds)
            robot.dog.slip = tuple(k * v for v in FAR)
            worst = max(worst, self.off(robot)[0])
            time.sleep(.05)
        robot.dog.slip = FAR
        return worst

    def ghosts(self, robot, key):
        """原厂地图里，离真实墙面和物体超过 15 厘米的点占多少。"""
        points = route.read_pcd(robot.folder(key) / "map.pcd") if key else np.array(list(robot.dog.voxels.values()))
        truth = self.truth
        cells = {c for p in np.floor(truth / .15).astype(int) for c in
                 [tuple(p + np.array(d) - 1) for d in np.ndindex(3, 3, 3)]}
        return np.mean([tuple(c) not in cells for c in np.floor(points / .15).astype(int)])

    def test_slip_while_standing(self):
        robot = self.robot()
        time.sleep(2.)
        self.truth = np.array(list(robot.dog.voxels.values()))
        self.assertLess(self.drift(robot, 5.), .25)
        time.sleep(3.)
        self.assertIsNone(robot.driver.slipped)                             # 稳住以后接着用原厂位姿
        self.assertEqual(robot.source, "slam")
        self.assertGreaterEqual(robot.driver.slips, 1)
        far, turn = self.off(robot)
        self.assertLess(far, .08)
        self.assertLess(turn, .05)
        before, robot.dog.voxels = robot.dog.voxels, {}
        self.assertEqual(robot.follow([(.9, 0.)])["reason"], "done")        # 还能继续走着建
        self.assertLess(self.off(robot)[0], .1)
        time.sleep(1.)
        self.truth = np.concatenate([self.truth, moved(np.array(list(robot.dog.voxels.values())), inverse(FAR))])
        robot.dog.voxels.update(before)
        self.assertGreater(self.ghosts(robot, None), .2)                    # 原厂自己的图确实叠乱了
        key, located, note = robot.save_map("滑过")
        self.assertTrue(located, note)                                      # 清理后的原厂地图能定位
        self.assertLess(self.off(robot)[0], .1)
        self.assertLess(self.ghosts(robot, key), .05)

    def test_sudden_slip_while_walking(self):
        robot = self.robot()
        self.truth = np.array(list(robot.dog.voxels.values()))
        import threading
        threading.Timer(1.2, lambda: setattr(robot.dog, "slip", FAR)).start()
        self.assertEqual(robot.follow([(1.2, 0.)])["reason"], "done")
        self.assertLess(self.off(robot)[0], .12)
        time.sleep(2.5)
        self.assertIsNone(robot.driver.slipped)
        self.assertLess(self.off(robot)[0], .12)

    def test_reconnect_keeps_the_correction(self):
        robot = self.robot()
        robot.dog.slip = FAR
        time.sleep(3.5)
        self.assertIsNone(robot.driver.slipped)
        time.sleep(1.2)                                                     # 等一次状态上报
        self.assertIsNotNone(robot.shift)
        d = robot.driver
        d.mode = "idle"
        d.adopt(mapping=True, base=robot.base, shift=robot.shift)
        time.sleep(.6)
        self.assertLess(self.off(robot)[0], .08)

    def test_normal_map_is_left_alone(self):
        robot = self.robot()
        self.assertEqual(robot.follow([(1., 0.)], .8)["reason"], "done")
        self.assertEqual(robot.driver.slips, 0)
        called = []
        robot.driver.scrub = lambda path: called.append(path)
        key, located, note = robot.save_map("正常")
        self.assertTrue(located, note)
        self.assertEqual(called, [])


if __name__ == "__main__":
    unittest.main()

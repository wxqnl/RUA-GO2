"""接着旧图扩建和途中绕障，用模拟狗在本机验证。"""
from concurrent.futures import ThreadPoolExecutor
import math
import time
import unittest
from unittest.mock import patch

import numpy as np

from rua.floor import FREE, UNKNOWN, WALL
from rua.native.driver import compose, inverse
from rua.robot import Blocked, Interrupted, Reconsider
from rua.tests.inside import Inside


def seen(robot):
    """在世界里的真实位姿换到当前地图。"""
    dog = robot.dog
    return compose(inverse(dog.origin), (dog.x, dog.y, dog.yaw))


class ExtendTest(unittest.TestCase):
    def robot(self):
        robot = Inside()
        self.addCleanup(robot.close)
        return robot.start()

    def test_extend_and_go_back(self):
        """先在外间建图，走到门口接着建里间，再用合并后的图从里间走回外间。"""
        robot = self.robot()
        robot.start_map()
        time.sleep(1.5)
        first, located, note = robot.save_map("外间")
        self.assertTrue(located, note)
        floor = robot.book(first)[0]
        self.assertNotEqual(floor.value(-3., 1.5), FREE)                    # 里间被隔墙挡着，还不知道
        robot.goto(-1.2, 0., math.pi)
        robot.start_map(extend=True)
        self.assertLess(math.dist(robot.pose[:2], (-1.2, 0.)), .15)         # 位姿仍在旧图的坐标系里
        time.sleep(1.)
        self.assertEqual(robot.sketch().value(1.5, -1.5), FREE)             # 旧图也在草图里
        self.assertEqual(robot.follow([(-2., 0.), (-3.4, 0.)], 1.2)["reason"], "done")
        time.sleep(.6)
        key, located, note = robot.save_map("两间")
        self.assertTrue(located, note)
        self.assertNotEqual(key, first)
        self.assertLess(max(map(abs, robot.correction[0])), .06)
        self.assertLess(math.dist(robot.pose[:2], seen(robot)[:2]), .06)
        floor, trail = robot.book(key)
        self.assertEqual(floor.value(-3., 1.5), FREE)
        self.assertEqual(floor.value(1.5, -1.5), FREE)
        self.assertEqual(floor.value(-1.97, 2.), WALL)                      # 隔墙没有变成两层
        wall = [floor.value(x, 2.) for x in np.arange(-2.4, -1.5, .05)]
        self.assertLessEqual(wall.count(WALL), 4)
        self.assertTrue(any(p[0] < -3 for p in trail))
        result = robot.goto(1., -.5, 0.)
        self.assertLess(math.dist(seen(robot)[:2], (1., -.5)), .3)
        self.assertEqual(result["detours"], 0)

    def test_cancel_returns_to_the_old_map(self):
        robot = self.robot()
        robot.start_map()
        time.sleep(1.2)
        first, *_ = robot.save_map("外间")
        robot.start_map(extend=True)
        robot.follow([(.6, 0.)])
        robot.halt.set()                                                    # 按了停止也要回到能用的状态
        robot.cancel_map()
        robot.halt.clear()
        self.assertTrue(robot.refresh()["located"])
        self.assertEqual(robot.status["map"], first)
        self.assertLess(math.dist(robot.pose[:2], seen(robot)[:2]), .06)

    def ready(self):
        robot = self.robot()
        robot.start_map()
        time.sleep(1.2)
        robot.save_map("外间")
        return robot

    def test_around_a_new_obstacle(self):
        robot = self.ready()
        with ThreadPoolExecutor(1) as pool:
            task = pool.submit(robot.goto, 4.5, -1.2, 0., timeout=60)
            deadline = time.monotonic() + 60
            near, box = 9., None
            while not task.done() and time.monotonic() < deadline:
                if box is None and robot.dog.x >= .5:
                    box = robot.sim_box()                    # 在前方路线上加一个新箱子
                if box is not None:
                    near = min(near, math.dist((robot.dog.x, robot.dog.y), box))
                time.sleep(.05)
            result = task.result(timeout=2)
        self.assertIsNotNone(box)
        self.assertGreaterEqual(result["detours"], 1)
        self.assertGreater(near, .42)
        self.assertLess(math.dist((robot.dog.x, robot.dog.y), (4.5, -1.2)), .3)
        self.assertEqual(robot.driver.mode, "idle")

    def real(self, detour):
        """真机的规则：不倒退脱困，窄处控制关着，绕不绕由设置决定。"""
        robot = self.ready()
        robot.simulated, robot.narrow_enabled, robot.reroutes = False, False, detour
        return robot

    def box_ahead(self, robot, **extra):
        """走到一半在前方路线上加一个新箱子。返回结果或异常。"""
        with ThreadPoolExecutor(1) as pool:
            task = pool.submit(robot.goto, 4.5, -1.2, 0., timeout=60, **extra)
            deadline, near, box = time.monotonic() + 60, 9., None
            while not task.done() and time.monotonic() < deadline:
                if box is None and robot.dog.x >= .5:
                    box = robot.sim_box()
                if box is not None:
                    near = min(near, math.dist((robot.dog.x, robot.dog.y), box))
                time.sleep(.05)
            self.assertIsNotNone(box)
            return task.exception(timeout=2) or task.result(), near

    def test_real_dog_goes_around(self):
        robot = self.real(True)
        with patch.object(robot, "call", wraps=robot.call) as call:
            result, near = self.box_ahead(robot)
        self.assertIsInstance(result, dict, result)
        self.assertGreaterEqual(result["detours"], 1)
        self.assertGreater(near, .42)
        self.assertLess(math.dist((robot.dog.x, robot.dog.y), (4.5, -1.2)), .3)
        self.assertNotIn("retreat", [c.args[0] for c in call.call_args_list])

    def test_real_dog_stays_put_when_not_enabled(self):
        robot = self.real(False)
        with patch.object(robot, "travel", wraps=robot.travel) as travel:
            result, _ = self.box_ahead(robot)
        self.assertIsInstance(result, Blocked)
        self.assertEqual(travel.call_count, 1)

    def test_stop_while_choosing_another_way(self):
        """停稳后正在看路、还没重新出发时按停止，不能再走出去。"""
        robot = self.real(True)
        look = robot.look
        def stop(*args):
            robot.halt.set()
            look(*args)
        with patch.object(robot, "travel", wraps=robot.travel) as travel, patch.object(robot, "look", stop):
            result, _ = self.box_ahead(robot)
        self.assertIsInstance(result, Interrupted)
        self.assertEqual(travel.call_count, 1)
        self.assertIsNone(robot.dog.target)

    def test_mapping_obstacle_goes_back_to_the_explorer(self):
        robot = self.real(True)
        blocked = {"reason": "obstacle", "ahead": .5, "pose": [0., 0., 0.]}
        with patch.object(robot, "call", return_value=blocked):
            self.assertEqual(robot.follow([(1., 0.)]), blocked)
            robot.reroutes = False
            with self.assertRaises(Reconsider):
                robot.follow([(1., 0.)])

    def blocked_door(self):
        robot = self.ready()
        robot.goto(-1., 0., math.pi)
        robot.start_map(extend=True)
        robot.follow([(-3., 0.)])
        time.sleep(.5)
        robot.save_map("两间")
        robot.sim_box(False)
        robot.dog.crate(-1.97, .0)
        return robot

    def test_narrow_stop_does_not_restart(self):
        """窄处行进时出现障碍，停止后不得自行再下发第二段运动。"""
        robot = self.blocked_door()
        with patch.object(robot, "travel", wraps=robot.travel) as travel:
            with self.assertRaisesRegex(Blocked, "已停下") as caught:
                robot.goto(0., 0., 0.)
        self.assertTrue(caught.exception.narrow)
        self.assertEqual(travel.call_count, 1)
        self.assertLess(robot.dog.x, -2.2)
        self.assertIsNone(robot.dog.target)
        robot.sim_box(False)
        robot.look()
        robot.spotted.clear()  # 测试替身已移除箱子，和普通导航用例一样开始一次新请求。
        self.assertLess(robot.goto(0., 0., 0.)["error_m"], .3)

    def test_door_blocked(self):
        """普通导航且无其他路线时，保留原本的等待与绕行检查。"""
        robot = self.blocked_door()
        robot.narrow_enabled = False
        began = time.monotonic()
        with self.assertRaises(Blocked) as caught:
            robot.goto(0., 0., 0.)
        self.assertIn("没有别的路", str(caught.exception))
        self.assertGreater(time.monotonic() - began, 5)
        self.assertLess(robot.dog.x, -2.2)
        self.assertIsNone(robot.dog.target)
        robot.sim_box(False)                                                # 拿走以后又能过去
        robot.spotted.clear()
        self.assertLess(robot.goto(0., 0., 0.)["error_m"], .3)


if __name__ == "__main__":
    unittest.main()

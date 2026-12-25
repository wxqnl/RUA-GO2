"""用真的宇树 SDK 和 DDS 报文验证 driver.Dog，全部在回环网卡上。

需要装有 unitree_sdk2py 的 Python（cyclonedds 0.10.2 只有 3.10 及更早的预编译包）：
  GO2_RUA_SDK_PYTHON=/路径/python GO2_RUA_SDK=/路径/unitree_sdk2_python python3 -m unittest rua.tests.test_native_dds
"""
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from rua.config import ROOT, Config
from rua.link import LinkError
from rua.native import NativeRobot
from rua.native.robot import AvoidOff, Unsupported

PYTHON, SDK = os.environ.get("GO2_RUA_SDK_PYTHON"), os.environ.get("GO2_RUA_SDK", "")
LOOP = "lo0" if sys.platform == "darwin" else "lo"


@unittest.skipUnless(PYTHON, "没有指定装了 unitree_sdk2py 的 Python")
class Dds(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        path = mock.patch.dict(os.environ, PYTHONPATH=SDK)
        path.start()
        self.addCleanup(path.stop)
        self.vendor = subprocess.Popen([PYTHON, "-B", "-m", "rua.tests.vendor", LOOP], cwd=ROOT, text=True,
                                       stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                       env={**os.environ, "PYTHONPATH": "%s:%s" % (ROOT, SDK)})
        self.expect("ready")
        config = Config(Path(self.home.name))
        config["robot"].update(ssh="", interface=LOOP, motion=True, python=PYTHON)
        # 此处刻意走非 fake 的协议栈。先检查首跑默认值，再只给本测试的回环替身开动作。
        self.assertFalse(config["robot"].get("motion_extras"))
        with self.assertRaisesRegex(Unsupported, "真机身体动作尚未启用"):
            NativeRobot(config).gesture("hello")
        config["robot"]["motion_extras"] = True
        self.robot = NativeRobot(config)

    def tearDown(self):
        self.robot.close()
        self.vendor.kill()
        self.vendor.wait()
        self.vendor.stdin.close()
        self.vendor.stderr.close()
        self.home.cleanup()

    def expect(self, word):
        for line in self.vendor.stderr:
            if word in line:
                return
        self.fail("模拟原厂服务没有就绪")

    def test_sport_vui_avoid(self):
        robot = self.robot.start()
        time.sleep(1.2)
        for _ in range(5):
            for level in (8, 0):
                self.assertEqual(robot.light(level), {"light": level})
            for on in (False, True):
                self.assertEqual(robot.avoid(on), {"avoid": on})
        self.assertEqual(robot.gesture("lie-down"), {"posture": "lying", "settled": True})
        with self.assertRaisesRegex(LinkError, "趴着"):
            robot.walk(meters=.2)
        self.assertEqual(robot.gesture("stand-up")["posture"], "standing")
        for action in ("hello", "stretch", "sit", "rise-sit", "dance-1", "dance-2", "scrape"):
            self.assertTrue(robot.gesture(action)["settled"])
        for action in ("heart", "content", "recover"):
            with self.assertRaises(Unsupported):
                robot.gesture(action)
        done = []
        work = threading.Thread(target=lambda: done.append(robot.walk(meters=.5)))
        work.start()
        time.sleep(.5)
        for level in (10, 0):
            self.assertEqual(robot.light(level)["light"], level)
            self.assertTrue(work.is_alive())
        work.join(10)
        self.assertEqual(done[0]["reason"], "done")
        status = robot.refresh()
        self.assertIs(status["avoid"], True)
        self.assertEqual(status["light"], 0)

    def test_avoid_velocity_sdk(self):
        r = self.robot.start()
        time.sleep(1.4)
        r.start_map()
        time.sleep(.7)
        gate = dict(door="sdk", index=0, width=.7, center=[.25, 0.], yaw=0.)
        args = dict(path=[[.55, 0.]], yaw=0., crossings=[gate])
        r.avoid(False)
        with self.assertRaises(AvoidOff) as stopped:
            r.call("follow", **args)
        self.assertEqual(stopped.exception.center, (.25, 0.))
        self.assertEqual(stopped.exception.width, .7)
        self.assertFalse(r.refresh()["avoid"])
        r.avoid(True)
        reply = r.call("follow", 12., **args)
        self.assertEqual(reply["reason"], "done")
        self.assertGreater(reply["pose"][0], .42)
        self.assertEqual(r.leg["narrow"]["width"], .7)
        self.assertLessEqual(r.leg["narrow"]["speed"], .16)

    def test_whole_flow(self):
        r = self.robot.start()
        time.sleep(2)
        status = r.refresh()
        self.assertEqual(status["battery_percent"], 86)
        self.assertFalse([p for p in status["problems"] if "没有收到" in p or "相机" in p], status["problems"])
        r.start_map()
        self.vendor.stdin.write("tour\n")
        self.vendor.stdin.flush()
        self.expect("toured")
        self.assertEqual(r.refresh()["pose_source"], "slam")
        self.assertGreater(len(r.live["points"]), 500)
        self.assertGreater(len(r.trail), 200)
        self.assertIsNotNone(r.pose_at(r.latest["at"] - .3))
        time.sleep(1)
        key, located, problem = r.save_map("t")
        self.assertTrue(located, problem)
        result = r.goto(2.2, -.2, 1.2)
        self.assertLess(result["error_m"], .3)
        self.assertEqual(r.walk(degrees=30)["reason"], "done")
        self.assertEqual(r.walk(meters=1.5)["reason"], "obstacle")
        r.gesture("hello")
        failure = []

        def go():
            try:
                r.goto(-3., 0., 0.)
            except LinkError as error:
                failure.append(str(error))
        thread = threading.Thread(target=go)
        thread.start()
        time.sleep(2)
        began = time.monotonic()
        r.pause()
        self.assertLess(time.monotonic() - began, 3)
        thread.join(5)
        self.assertEqual(failure, ["操作者按了停止"])


if __name__ == "__main__":
    unittest.main()

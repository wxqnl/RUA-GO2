"""非仿真开关组合下的协议录制。只用记录指令的替身，不连接设备。"""
import importlib.util
import math
import os
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from rua.floor import Floor, FREE, WALL
from rua.native import driver, route
from rua.native.robot import NativeRobot


def reference(name):
    root = os.getenv("RUA_BASELINE")
    if not root:
        return None
    spec = importlib.util.spec_from_file_location("rua.native.reference_"+name, Path(root, name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(api, plan, enabled=False, misaligned=False, operation="navigate"):
    dog = Mock(fake=False, loopback=False)
    dog.move.return_value = dog.stop_move.return_value = dog.remote.return_value = 0
    dog.device.return_value = 0, True
    options = dict(extras=True, narrow=True) if enabled else {}
    d = api.Driver(dog, None, motion=True, lock="/nonexistent", **options)
    assert not getattr(d, "sim", False)
    d.out = Mock()
    d.file = "office.pcd"
    path = plan["path"]
    now = time.monotonic()
    # 协议对照从已经站稳开始，给两版同一段真机站高记录。
    for i in range(21):
        d.on_odom(api.Odom(now - .5 + i / 40, *path[0], .28, 0., 0., 0.))
    d.fix = api.Fix(now, *path[0], 0., 0., d.file)
    d.still = lambda: True
    d.front = lambda: math.inf
    def arrive(x, y, yaw, *args):
        d.fix = api.Fix(now, x, y+(.3 if misaligned else 0.), 0., yaw, d.file)
    d.arrive = arrive
    if enabled:
        d.passage_scan = Mock(return_value=None)
        def drive(vx, vy, wz):
            x, y, yaw = api.compose((d.fix.x, d.fix.y, d.fix.yaw), (vx*.1, vy*.1, wz*.1))
            arrive(x, y, yaw)
            return 0
        dog.avoid_move.side_effect = drive
    stops = NativeRobot.stops(path, [*path[-1], 0.])
    if operation == "navigate":
        with patch.object(api.time, "sleep", lambda _: None):
            d.navigate(stops, crossings=plan["crossings"])
    else:
        # 各步里程计推进 10 cm，比较 Move 序列和最终制动。
        pos = [0.]
        def move(*v):
            pos[0] += .10
            return 0
        dog.move.side_effect = move
        d.odom_now = lambda: api.Odom(now, pos[0], 0., .3, 0., 0., 0.)
        d.here = lambda: (pos[0], 0., 0.)
        with patch.object(api.time, "sleep", lambda _: None):
            if operation == "walk":
                d.walk(.5, **({"gate": plan["crossings"][0]} if api is driver else {}))
            else:
                d.mode = "mapping"
                d.follow([[.5, 0.]], **({"crossings": plan["crossings"]} if api is driver else {}))
    return dog.method_calls


class Defaults(unittest.TestCase):
    def case(self, width):
        cells = np.full((100, 160), FREE)
        n = round(width/.05)
        cells[:, 78:82] = WALL
        cells[40:40+n, 78:82] = FREE
        y = 2+width/2
        doors = [dict(id="d9", x=4., y=y, yaw=0., width=width)] if width == .90 else []
        return Floor.of(cells, .05, [0, 0], -.3), [], (2.5, y), (5.5, y), doors

    def test_real_default_against_baseline(self):
        old_route, old_driver = reference("route"), reference("driver")
        for width in (.90, .85):
            args = self.case(width)
            plan = route.route(*args)
            self.assertEqual(len(plan["crossings"]), int(width == .90))
            actual = record(driver, plan)
            self.assertTrue(all(c[0] == "slam" and c.args[0] == 1102 for c in actual))
            self.assertEqual(len(actual), len(plan["path"])-1)
            if old_driver:
                old = old_route.route(*args)
                self.assertEqual(plan, old)
                self.assertEqual(actual, record(old_driver, old))
                print("baseline", width, "m", [c.args[0] for c in actual])
            opted = route.route(*args, narrow=True)
            self.assertEqual(len(opted["crossings"]), 1)
            commands = record(driver, opted, True)
            self.assertEqual([c.args for c in commands if c[0] == "remote"], [(True,), (False,)])
            self.assertTrue(any(c[0] == "avoid_move" and c.args[0] > 0 for c in commands))
            self.assertFalse(any(c[0] == "slam" for c in commands))
            if width == .90:
                with self.assertRaisesRegex(driver.Blocked, "尚未对正"):
                    record(driver, plan, misaligned=True)
                for op in ("follow", "walk"):
                    calls = record(driver, plan, operation=op)
                    self.assertEqual(calls[-1][0], "stop_move")
                    if old_driver:
                        self.assertEqual(calls, record(old_driver, old, operation=op))

    def test_retarget_extras_without_narrow_and_locked(self):
        dog = Mock(fake=False, loopback=False)
        d = driver.Driver(dog, None)
        with self.assertRaises(driver.Unsupported):
            d.retarget([[1., 0., 0.]])
        with self.assertRaises(driver.Refused):
            d.navigate([[1., 0., 0.]])
        self.assertFalse(dog.method_calls)
        d = driver.Driver(dog, None, motion=True, extras=True)
        d.acting = d.accept_redirect = True
        d.file = "office.pcd"
        d.fix = driver.Fix(time.monotonic(), 0., 0., 0., 0., d.file)
        plan = route.route(*self.case(.90))
        self.assertTrue(d.retarget([[1., 0., 0.]], plan["crossings"])["retargeted"])
        self.assertFalse(d.narrow_enabled)

"""原生驱动的安全逻辑，用模拟狗在本机验证：python3 -m unittest rua.tests.test_native"""
import base64
import contextlib
import json
import math
import os
import queue
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path
from unittest import mock

import numpy as np

from rua.config import Config
from rua.floor import FREE, UNKNOWN, WALL, Floor
from rua.geometry import rotation
from rua.link import LinkError
from rua.native import NativeRobot, route
from rua.native.driver import Driver, Odom, Out, Refused, upright
from rua.native.fake import FakeDog
from rua.space import LiveGrid


class Wire:
    """在进程内跑驱动，说和 ssh 上同样的行协议。"""

    def __init__(self, folder, motion=True, lock="/nonexistent"):
        os.environ["GO2_RUA_SIM_MAPS"] = folder
        self.dog = FakeDog()
        self.lines, self.messages = queue.Queue(), []
        self.changed = threading.Condition()
        self.driver = Driver(self.dog, self, motion, .4, lock)
        self.beating = True
        self.serial = 0
        self.thread = threading.Thread(target=self.driver.run, args=(iter(self.lines.get, None),), daemon=True)
        self.thread.start()
        threading.Thread(target=self.beat, daemon=True).start()
        self.wait(lambda: self.driver.odom and self.driver.lidar[1] is not None)

    def write(self, data):
        with self.changed:
            self.messages.append(json.loads(data))
            self.changed.notify_all()

    def flush(self):
        pass

    def beat(self):
        while self.beating:
            self.send("ping")
            time.sleep(.5)

    def send(self, op, **args):
        self.serial += 1
        self.lines.put(json.dumps(dict(args, id=self.serial, op=op)))
        return self.serial

    def answer(self, key, timeout=40):
        def find():
            return next((m for m in self.messages if m.get("id") == key), None)
        with self.changed:
            self.changed.wait_for(find, timeout)
            return find()

    def ask(self, op, **args):
        return self.answer(self.send(op, **args))

    @staticmethod
    def wait(ready, timeout=10):
        deadline = time.monotonic() + timeout
        while not ready():
            if time.monotonic() > deadline:
                raise AssertionError("等待超时")
            time.sleep(.02)

    def mapped(self):
        """建一张图并在原地定位。"""
        assert self.ask("map_start")["ok"]
        time.sleep(1.2)
        saved = self.ask("map_save")["data"]
        x, y, yaw = saved["pose"]
        reply = self.ask("localize", file=saved["file"], x=x, y=y, yaw=yaw)
        assert reply["ok"], reply
        return saved["file"]

    def close(self):
        self.beating = False
        self.lines.put(None)
        self.thread.join(5)


class DriverTest(unittest.TestCase):
    def wire(self, **options):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        wire = Wire(folder.name, **options)
        self.addCleanup(wire.close)
        return wire

    def assertStill(self, wire):
        before = wire.dog.x, wire.dog.y, wire.dog.yaw
        time.sleep(.5)
        self.assertLess(math.dist(before, (wire.dog.x, wire.dog.y, wire.dog.yaw)), .005)

    def test_switch_off(self):
        wire = self.wire(motion=False)
        for op, args in (("walk", {"meters": .3}), ("walk", {"degrees": 30}), ("gesture", {"action": "hello"})):
            self.assertIn("运动开关没有打开", wire.ask(op, **args)["error"])
        self.assertEqual(wire.dog.command[3], 0.)
        self.assertEqual(wire.dog.actions, [])
        self.assertTrue(wire.ask("stop")["ok"])

    def test_devices_and_readback(self):
        wire = self.wire(motion=False)
        self.assertEqual(wire.ask("light", level=10)["data"], {"light": 10})
        for bad in (-1, 11, 3.5, True):
            self.assertFalse(wire.ask("light", level=bad)["ok"])
        self.assertFalse(wire.ask("avoid", on=1)["ok"])
        with mock.patch.object(wire.dog, "device", return_value=(0, False)):
            self.assertIn("不一致", wire.ask("avoid", on=True)["error"])
        with mock.patch.object(wire.dog, "device", return_value=(3203, None)):
            self.assertTrue(wire.ask("light", level=0)["unsupported"])
            self.assertIsNone(wire.driver.state()["light"])

    def test_posture_and_lockout(self):
        wire = self.wire()
        for action, pose in (("lie-down", "lying"), ("sit", "sitting")):
            for _ in range(2):
                self.assertEqual(wire.ask("gesture", action=action)["data"], {"posture": pose, "settled": True})
            self.assertEqual(wire.dog.actions.count(action), 1)
            self.assertFalse(wire.ask("map_start")["ok"])
            self.assertFalse(wire.ask("walk", meters=.2)["ok"])
            self.assertIsNone(wire.driver.lidar[1])
            self.assertTrue(wire.ask("gesture", action="stand-up")["ok"])
        for action in ("heart", "content", "flip", "damp", "free-jump"):
            self.assertTrue(wire.ask("gesture", action=action)["unsupported"])
        with mock.patch.object(wire.dog, "gesture", return_value=3203) as do:
            self.assertTrue(wire.ask("gesture", action="hello")["unsupported"])
            do.assert_called_once_with("hello")
        self.assertTrue(wire.ask("map_start")["ok"])
        self.assertFalse(wire.ask("gesture", action="hello")["ok"])

    def test_real_extras_default_off(self):
        dog = FakeDog()
        dog.fake = False
        d = Driver(dog, None, motion=True)
        self.assertIsNone(d.state()["posture"])
        for work, arg in ((d.light, 1), (d.avoid, False), (d.gesture, "recover")):
            with self.assertRaises(Refused):
                work(arg)
        self.assertFalse(dog.actions)

    def test_dock_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            lock = Path(folder, "config.json")
            lock.write_text('{"motion_enabled": true}')
            wire = self.wire(lock=str(lock))
            wire.dog.fake = False
            key = wire.send("walk", meters=1.2)
            wire.wait(lambda: wire.dog.x > .15)
            # 用完整的模拟配置替换，避免后台恰好读到 write_text 截断后的空文件。
            updated = lock.with_suffix(".new")
            updated.write_text('{"motion_enabled": false}')
            updated.replace(lock)                                  # 走到一半锁被关掉
            self.assertIn("运动锁关着", wire.answer(key)["error"])
            self.assertStill(wire)
            for text in ('{"motion_enabled": false}', '{"motion_enabled": 1}', "坏文件"):
                lock.write_text(text)
                self.assertFalse(wire.ask("walk", meters=.2)["ok"])
            with mock.patch.object(wire.dog, "stop_move", return_value=0) as brake:
                self.assertTrue(wire.ask("stop")["ok"])             # 锁关着，停止也要真的制动
                brake.assert_called()
            wire.dog.fake = True

    def test_stop_while_walking(self):
        wire = self.wire()
        key = wire.send("walk", meters=1.5)
        wire.wait(lambda: wire.dog.x > .2)
        began = time.monotonic()
        self.assertTrue(wire.ask("stop")["ok"])
        self.assertLess(time.monotonic() - began, 2.)
        self.assertTrue(wire.answer(key)["halted"])
        self.assertStill(wire)

    def test_silence(self):
        wire = self.wire()
        key = wire.send("walk", degrees=170)
        wire.wait(lambda: wire.dog.yaw > .1)
        wire.beating = False                                       # 电脑不再说话
        self.assertIn("连接中断", wire.answer(key)["error"])
        self.assertStill(wire)

    def test_sticks_take_over(self):
        wire = self.wire()
        key = wire.send("walk", meters=1.5)
        wire.wait(lambda: wire.dog.x > .1)
        wire.driver.on_sticks(.6)
        self.assertIn("遥控器", wire.answer(key)["error"])
        self.assertStill(wire)

    def test_no_lidar_no_walk(self):
        wire = self.wire()
        with mock.patch.object(wire.driver, "on_lidar"), mock.patch.object(wire.driver, "on_chin"):
            time.sleep(1.2)
            self.assertIn("雷达", wire.ask("walk", meters=.5)["error"])
        self.assertAlmostEqual(wire.dog.x, 0., places=2)

    def test_low_obstacles_follow_body_height(self):
        """真狗站得比仿真高。离地 20 厘米的矮障碍要看得见，地面回波不能当成障碍。"""
        for body in (.277, .341):
            driver = Driver(mock.Mock(), mock.Mock(), body=body)
            def ahead(up):
                patch = np.array([[.9, y, up - body] for y in np.linspace(-.2, .2, 9)])
                driver.facing = driver.chin = time.monotonic(), patch
                return driver.front()
            self.assertAlmostEqual(ahead(.20), .9)
            self.assertEqual(ahead(.05), math.inf)

    def test_redirect_and_stop_in_narrow(self):
        wire = self.wire()
        wire.mapped()
        go = wire.send("navigate", waypoints=[[1.55, 0., 0.]])
        wire.wait(lambda: wire.dog.x > .14)
        before = wire.dog.x
        self.assertFalse(wire.ask("retarget", waypoints=[])["ok"])
        self.assertIsNotNone(wire.dog.target)
        self.assertTrue(wire.ask("retarget", waypoints=[[.68, .05, 0.]])["ok"])
        self.assertTrue(wire.answer(go)["ok"])
        self.assertLess(wire.dog.x, .85)
        self.assertGreater(wire.dog.x, before)
        gate = dict(door="short", index=0, center=[1., .05], width=.7, yaw=0.)
        go = wire.send("navigate", waypoints=[[1.6, .05, 0.]], crossings=[gate])
        wire.wait(lambda: wire.dog.remote_enabled and wire.dog.x > .75)
        self.assertFalse(wire.ask("avoid", on=False)["ok"])
        self.assertTrue(wire.ask("stop")["ok"])
        self.assertTrue(wire.answer(go)["halted"])
        self.assertFalse(wire.dog.remote_enabled)
        self.assertStill(wire)

    def test_navigation(self):
        wire = self.wire()
        file = wire.mapped()
        self.assertIn("10 米", wire.ask("navigate", waypoints=[[30., 0., 0.]])["error"])
        key = wire.send("navigate", waypoints=[[1., -.6, 0.]])
        wire.wait(lambda: wire.dog.x > .2)
        self.assertEqual(wire.ask("walk", meters=.2)["error"], "上一条指令还没结束")
        wire.dog.relocated = None                                  # 走到一半定位丢了
        self.assertIn("丢失定位", wire.answer(key)["error"])
        self.assertStill(wire)
        self.assertIsNone(wire.dog.target)
        self.assertFalse(wire.ask("localize", file=file, x=5., y=0., yaw=0.)["ok"])
        self.assertFalse(wire.ask("localize", file="../../etc/passwd", x=0., y=0., yaw=0.)["ok"])

    def test_new_goal_after_a_paused_one(self):
        """真狗 2026-12-24 18:39–18:51：被停下一次之后，旧任务迟到的“没有到达”让每个新目标刚启动就被暂停。"""
        wire = self.wire()
        wire.mapped()
        key = wire.send("navigate", waypoints=[[1.2, 0., 0.]])
        wire.wait(lambda: wire.dog.x > .2)
        self.assertTrue(wire.ask("stop")["ok"])
        self.assertTrue(wire.answer(key)["halted"])
        self.assertTrue(wire.dog.paused)
        key = wire.send("navigate", waypoints=[[.8, 0., 0.], [1.2, 0., 0.]])
        self.assertTrue(wire.answer(key)["ok"])
        self.assertAlmostEqual(wire.dog.x, 1.2, delta=.15)

    def test_mapping_without_native_pose(self):
        wire = self.wire()
        wire.dog.quiet = True
        self.assertTrue(wire.ask("map_start")["ok"])
        self.assertTrue(wire.ask("walk", meters=.6)["ok"])
        time.sleep(.6)
        self.assertEqual(wire.driver.source, "odom")
        self.assertLess(math.dist(wire.driver.position[:2], (wire.dog.x, wire.dog.y)), .03)
        self.assertTrue(any("里程计" in p for p in wire.driver.problems()))


class OutTest(unittest.TestCase):
    def test_big_items_wait_for_the_receipt_and_poses_do_not(self):
        lines, changed = [], threading.Condition()

        class Stream:
            def write(self, data):
                with changed:
                    lines.append(json.loads(data))
                    changed.notify_all()

            def flush(self):
                pass

        def until(count):
            with changed:
                self.assertTrue(changed.wait_for(lambda: len(lines) >= count, 5), lines)
        out = Out(Stream(), threading.Event())
        out.PATIENCE = 60.
        out.got(0)
        out.send({"event": "frame", "k": 1}, "frame")
        until(1)
        for k in (2, 3):
            out.send({"event": "frame", "k": k}, "frame")
        out.send({"event": "pose", "k": 1}, "pose")
        out.send({"id": 7})
        until(3)
        time.sleep(.1)
        self.assertEqual([m.get("event") for m in lines].count("frame"), 1)       # 没回执，第二张不发
        out.got(lines[0]["n"])
        until(4)
        self.assertEqual((lines[3]["event"], lines[3]["k"]), ("frame", 3))        # 只发最新的一张


class LagTest(unittest.TestCase):
    """原厂位姿晚到、小图和原图。不需要连狗。"""

    def driver(self):
        class Stream:
            write = staticmethod(lambda data: None)
            flush = staticmethod(lambda: None)
        return Driver(FakeDog(), Stream(), True, .2)

    def test_partial_scans_and_manual_override(self):
        d = self.driver()
        d.sim = False
        now = time.monotonic()
        theta = np.arange(240)*math.tau/240
        circle = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))
        from rua.native.driver import to_lidar
        d.on_lidar(to_lidar(circle[:120]), now-.4)
        with self.assertRaisesRegex(Refused, "没有看全"):
            d.check_space()
        d.on_lidar(to_lidar(circle[120:]), now-.1)
        d.check_space()
        d.last_posture = "sitting"
        d.on_lidar(to_lidar(circle), now)
        self.assertLess(d.lidar[0], now)
        d.on_sticks(.8)
        self.assertIsNone(d.posture)
        d.on_lidar(to_lidar(circle), now)
        self.assertEqual(d.lidar[0], now)
        close = circle.copy()
        close[20:28] *= .5
        d.on_lidar(to_lidar(close), now)
        with self.assertRaisesRegex(Refused, "太窄"):
            d.check_space()

    def test_late_pose_is_carried_forward_by_odometry(self):
        d, now = self.driver(), time.monotonic()
        d.mode = "mapping"
        rate = .5                                                  # 原地左转，弧度/秒
        for k in range(41):
            t = now - 1 + k * .025
            d.track.append(Odom(t, 3., 1., 0., 0., 0., 2. + rate * (t - now)))
        for _ in range(5):
            d.on_stamp(.3)
        d.on_stamp(80.)                                            # 对不上的时钟不算
        yaw = 1. - rate * .3                                       # 原厂说的是 0.3 秒前的朝向
        d.on_slam({"type": "mapping_info", "data": {"currentPose": dict(
            x=.2, y=.1, z=0., q_x=0., q_y=0., q_z=math.sin(yaw / 2), q_w=math.cos(yaw / 2))}}, now)
        self.assertAlmostEqual(d.position[2], 1., places=2)
        self.assertAlmostEqual(d.here()[2], 1., places=2)
        np.testing.assert_allclose(d.position[:2], (.2, .1), atol=1e-6)

    def test_original_photo_stays_on_the_dog_until_fetched(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch("rua.native.driver.SHOTS", folder + "/shots"):
            d = self.driver()
            d.shots[5] = b"full"
            d.keep(5)
            d.shots.clear()
            self.assertEqual(base64.b64decode(d.shot(5)["jpeg"]), b"full")
            with self.assertRaises(Refused):
                d.shot(6)


class RobotTest(unittest.TestCase):
    def test_switch_after_planning(self):
        with tempfile.TemporaryDirectory() as home:
            config = Config(Path(home))
            config["robot"].update(motion=True, speed=.35)
            with contextlib.closing(NativeRobot(config, fake=True)) as r:
                r.start()
                r.start_map()
                time.sleep(1.1)
                saved = r.call("map_save")
                r.scanning = False
                key = saved["file"]
                self.assertTrue(r.relocate(key, *saved["pose"]))
                floor = Floor.of(np.full((100, 100), FREE), .05, (-2.5, -2.5), -.3)
                r.floors[key] = floor, []
                results = []
                worker = threading.Thread(target=lambda: results.append(
                    r.goto(1.55, 0., 0., sight=((1.8, 0.), .5, {}))))
                worker.start()
                Wire.wait(lambda: r.way and r.pose[0] > .12)
                old = r.way
                with self.assertRaises(LinkError):
                    r.retarget(8., 8., 0.)
                self.assertIs(r.way, old)
                self.assertTrue(r.retarget(.85, .18, 0.)["retargeted"])
                worker.join(10)
                self.assertTrue(results)
                self.assertLess(results[0]["error_m"], .2)
                self.assertLess(math.dist(r.pose[:2], (.85, .18)), .2)

    def test_reconnect(self):
        with tempfile.TemporaryDirectory() as home:
            config = Config(Path(home))
            config["robot"].update(motion=True)
            robot = NativeRobot(config, fake=True)
            with contextlib.closing(robot):
                robot.start()
                robot.start_map()
                robot.process.kill()
                Wire.wait(lambda: not robot.up)
                with self.assertRaises(LinkError):
                    robot.walk(meters=.2)
                Wire.wait(lambda: robot.up, 20)
                self.assertTrue(robot.refresh()["motion_enabled"])


def floor_of(cells, res=.05):
    data = zlib.compressobj(9, zlib.DEFLATED, -15)
    raw = data.compress(cells.astype(np.uint8).tobytes()) + data.flush()
    return Floor(dict(resolution=res, origin=[0., 0.], width=cells.shape[1], height=cells.shape[0], floor_z=0.,
                      cells=base64.b64encode(raw).decode()))


class RouteTest(unittest.TestCase):
    def test_detour(self):
        cells = np.full((80, 120), FREE)
        cells[0:50, 58:62] = WALL                                  # 一堵墙，上方留出通道
        plan = route.route(floor_of(cells), [], (1., 1.), (5., 1.))
        self.assertGreater(plan["length"], 5.)
        for a, b in zip(plan["path"], plan["path"][1:]):
            self.assertLessEqual(math.dist(a, b), route.LEG + .01)
            for k in np.linspace(0, 1, 60):
                x, y = a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k
                self.assertFalse(2.9 <= x < 3.1 and y < 2.5, (x, y))

    def test_leaves_the_near_side_of_a_wall(self):
        cells = np.full((80, 120), FREE)
        cells[:, 60:62] = WALL
        near = route.route(floor_of(cells), [], (2.85, 2.), (1., 2.))["path"]
        self.assertLess(near[1][0], 2.85)                          # 贴着墙出发，只能往外挪，不能穿到另一侧
        with self.assertRaises(route.CommandError):
            route.route(floor_of(cells), [], (2.85, 2.), (5., 2.))

    def test_unknown_is_not_walkable(self):
        cells = np.full((80, 120), FREE)
        cells[:, 40:80] = UNKNOWN
        with self.assertRaises(route.CommandError):
            route.route(floor_of(cells), [], (1., 2.), (5., 2.))
        trail = [(x, 2.) for x in np.arange(1., 5., .05)]          # 狗走过的地方算已知
        self.assertTrue(route.route(floor_of(cells), trail, (1., 2.), (5., 2.))["path"])

    def test_straight_through_a_narrow_gap(self):
        def gap(width):
            cells = np.full((80, 120), FREE)
            cells[:, 58:62] = WALL                                 # 墙厚 0.2 米，中间开个口
            cells[40 - width // 2:40 + width // 2, 58:62] = FREE
            return floor_of(cells)
        path = route.route(gap(12), [], (1., 1.), (5., 1.))["path"]          # 0.6 米宽
        for x, y in path[1:-1]:                                               # 停下转身的地方，离墙角都够远
            self.assertGreater(min(math.dist((x, y), c) for c in ((2.9, 1.7), (2.9, 2.3), (3.1, 1.7), (3.1, 2.3))), .33)
        a, b = next((a, b) for a, b in zip(path, path[1:]) if a[0] < 3 < b[0])
        for k in np.linspace(0, 1, 50):
            x, y = a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k
            if 2.9 <= x < 3.1:
                self.assertLess(abs(y - 2.), .3 - .2)                         # 离两侧都有余量
        with self.assertRaises(route.CommandError):
            route.route(gap(8), [], (1., 1.), (5., 1.))                       # 0.4 米宽就不走了


class ChartTest(unittest.TestCase):
    """平面图：路过的人不留下来，真的矮箱子留下来。"""

    EYE = .43

    def test_glass_returns_do_not_open_a_room_across_a_partition(self):
        # 整排玻璃有一个漏点，部分回波在玻璃后几米处。保留墙和真正的门洞。
        ys = np.arange(-40, 41) * .05 + .025
        def sweep(door, visit):
            pane = [[0., 0., 1.02, y, .95] for y in ys if abs(y) > door]
            mirror = [[0., 0., 4.02, y, .3] for y in ys]
            other = [[2., 0., 4.02, y, .3] for y in ys] if visit else []
            return LiveGrid.of(np.array(pane * 4 + mirror + other), 0., self.EYE).floor()
        floor = sweep(.03, False)
        self.assertEqual(floor.value(.52, .02), FREE)
        self.assertEqual(floor.value(1.02, .27), WALL)
        self.assertEqual(floor.value(2.52, .02), UNKNOWN)
        self.assertEqual(sweep(.32, False).value(2.52, .02), FREE)
        self.assertEqual(sweep(.03, True).value(2.52, .02), FREE)

    def shots(self, boxes, count, start=(0., 0.)):
        """雷达在 start，四周 4 米远是墙，boxes 是 (x, y, 半宽, 高)。"""
        out = []
        for _ in range(count):
            turn, up = np.meshgrid(np.radians(np.arange(0, 360, 1.)), np.radians(np.arange(-15, 16, 2.)))
            d = np.stack([np.cos(turn) * np.cos(up), np.sin(turn) * np.cos(up), np.sin(up)], -1).reshape(-1, 3)
            eye = np.array([*start, self.EYE])
            far = np.where(d[:, 2] < 0, self.EYE / np.maximum(-d[:, 2], 1e-6), 99.)
            far = np.minimum(far, 4. / np.maximum(np.abs(d[:, :2]).max(1), 1e-6))
            for x, y, half, tall in boxes:
                lo, hi = np.array([x - half, y - half, 0]), np.array([x + half, y + half, tall])
                safe = np.where(np.abs(d) < 1e-9, 1e-9, d)
                t0, t1 = (lo - eye) / safe, (hi - eye) / safe
                enter, leave = np.minimum(t0, t1).max(1), np.maximum(t0, t1).min(1)
                far = np.where((enter < leave) & (enter > 0), np.minimum(far, enter), far)
            hit = eye + d * far[:, None]
            out.append(np.column_stack([np.tile(start, (len(hit), 1)), hit]))
        return np.concatenate(out)

    def test_people_go_boxes_stay(self):
        box, person = (1.5, 0., .15, .2), (0., 1.5, .1, 1.7)
        rays = np.concatenate([self.shots([box, person], 2), self.shots([box], 80, (.01, 0.))])
        grid = LiveGrid.of(rays, 0., self.EYE)
        floor = grid.floor()
        self.assertGreater(floor.cells[tuple(np.array(floor.index(1.36, 0.)))], FREE)
        self.assertEqual(floor.value(0., 1.41), FREE)
        left = grid.real(rays[:, 2:5])
        self.assertFalse(((np.hypot(left[:, 0], left[:, 1] - 1.5) < .3) & (left[:, 2] > .3)).any())
        self.assertTrue(((np.abs(left[:, 0] - 1.35) < .05) & (np.abs(left[:, 1]) < .15) & (left[:, 2] > .1)).any())

    def test_late_person_and_outside_origin(self):
        past = np.tile([0., 0., 3., 0., self.EYE], (80, 1))
        hit = np.tile([.1, 0., 1., 0., self.EYE], (2, 1))
        for rays in (np.vstack([past, hit]), np.vstack([hit, past])):
            grid = LiveGrid.of(rays, 0., self.EYE)
            self.assertEqual(len(grid.real(hit[:, 2:])), 0)
            self.assertEqual(grid.hit.sum(), len(rays))
        grid = LiveGrid.of([], 0.)
        grid.add((31., 0.), hit[:, 2:])
        self.assertFalse(grid.free.any())

    def test_thin_slab_at_eye_height_stays(self):
        """茶几面和雷达差不多高：走近时打中板沿，走远后射线都从上下擦过去，不能因此当成空地。"""
        def look(x, count):
            rays = self.shots([(1.5, 0., .3, .46)], count, (x, 0.))
            up = rays[:, 4]
            under = (np.abs(rays[:, 2] - 1.2) < 1e-6) & (up < .42)          # 板底以下是空的，射线一直打到墙上
            far = (4. - x) / (1.2 - x)
            rays[under, 3:5] = np.column_stack([rays[under, 3] * far, self.EYE + (up[under] - self.EYE) * far])
            rays[under, 2] = 4.
            return rays[rays[:, 4] > -.01]
        grid = LiveGrid.of(np.concatenate([look(.3, 4), look(-2.6, 200)]), 0., self.EYE)
        floor = grid.floor()
        self.assertTrue(all(floor.value(1.22, y) > FREE for y in np.arange(-.2, .21, .1)))

    def test_upright(self):
        ground = np.array([[4., 0., -.34], [0., 3., -.34], [-4., 1., -.34]])
        tilted = ground @ rotation(math.radians(1.5), math.radians(-2.))      # 世界系 → 机身系
        np.testing.assert_allclose(upright(tilted, math.radians(1.5), math.radians(-2.)), ground, atol=1e-9)


if __name__ == "__main__":
    unittest.main()

"""实测高度区间的离线回放，以及原生模拟狗从趴下到请求探索的完整调用。"""
import json
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from rua.agent import Agent
from rua.config import Config
from rua.console import Console
from rua.harness import Harness
from rua.llm import ScriptModel
from rua.native import driver
from rua.native.robot import NativeRobot
from rua.skills import Skills
from rua.tests.inside import Inside


MESSAGE = "狗趴着，请先点‘站起’或用遥控器让它站起来"


class HeightTest(unittest.TestCase):
    def setUp(self):
        self.dog = Mock(fake=False, loopback=False)
        with patch.object(driver, "Out"):
            self.d = driver.Driver(self.dog, None, motion=True, lock="/nonexistent", body=.341, extras=True)
        self.now = time.monotonic()
        self.frame = 0

    def feed(self, z, count=21):
        for _ in range(count):
            t = self.now + self.frame / 40
            self.d.on_odom(driver.Odom(t, 0., 0., z, 0., 0., 0.))
            self.frame += 1

    def test_duration_and_hysteresis(self):
        self.feed(.16, 20)
        self.assertIsNone(self.d.posture)
        self.feed(.16, 1)
        self.assertEqual(self.d.state()["posture"], "lying")
        for z in (.22, .235, .25):
            self.feed(z)
            self.assertEqual(self.d.posture, "lying")
        self.feed(.28, 19)
        self.feed(.24, 1)
        self.feed(.26, 20)
        self.assertEqual(self.d.posture, "lying")
        self.feed(.30, 1)
        self.assertEqual(self.d.posture, "standing")
        for z in (.28, .26, .30, .25, .22):
            self.feed(z)
            self.assertEqual(self.d.posture, "standing")
        self.feed(.16, 20)
        self.assertEqual(self.d.posture, "standing")
        self.feed(.16, 1)
        self.assertEqual(self.d.posture, "lying")

    def test_gaps_and_invalid_samples_are_not_confirmation(self):
        for z in (float("nan"), float("inf"), -float("inf")):
            self.feed(.28, 19)
            self.feed(z, 1)
            self.assertIsNone(self.d.posture)
        self.feed(.28, 19)
        self.frame += 30
        self.feed(.28, 4)
        self.assertIsNone(self.d.posture)

    def test_stand_up_without_rising_is_reported(self):
        # 真机 12-24 18:23：StandUp 返回 0，电机不出力，狗一直趴着，不能报站起来完成。
        d = self.d
        d.dog.gesture.return_value = d.dog.balance.return_value = 0
        d.wait_posture = lambda *a: None
        clock = [self.now]
        with patch.object(driver.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(driver.time, "sleep", side_effect=lambda s: (clock.__setitem__(0, clock[0] + s), put())), \
                patch.object(d, "movable"), patch.object(d, "guard"), patch.object(d, "brake"):
            z = [.16]
            def put():
                d.on_odom(driver.Odom(clock[0], 0., 0., z[0], 0., 0., 0.))
            for _ in range(30):
                driver.time.sleep(.025)
            self.assertEqual(d.posture, "lying")
            with self.assertRaisesRegex(driver.Refused, "没有站起来"):
                d.gesture("stand-up")
            d.dog.balance.assert_not_called()
            z[0] = .30
            put()
            self.assertEqual(d.gesture("stand-up")["posture"], "standing")

    def test_slow_reply_is_not_a_failure(self):
        # 真机 12-24 18:58：打招呼做完才回复，3 秒等不到就是 3104，不能报“没有执行”。
        d = self.d
        d.wait_posture = lambda *a: None
        for pitch, done in ((.01, False), (-.4, True)):
            with self.subTest(pitch=pitch), patch.object(d, "brake"):
                self.feed(.28)
                def wave(action):
                    d.track.append(d.odom._replace(pitch=pitch))
                    return 3104
                d.dog.gesture.side_effect = wave
                if done:
                    self.assertEqual(d.gesture("hello")["posture"], "standing")
                else:
                    with self.assertRaisesRegex(driver.Refused, "没看到狗动"):
                        d.gesture("hello")
        d.dog.gesture.side_effect = None
        d.dog.gesture.return_value = 3102
        self.feed(.28)
        with self.assertRaisesRegex(driver.Refused, "没有执行动作"):
            d.gesture("hello")

    def test_unknown_posture_does_not_block(self):
        # 刚启动或里程计断了一下，姿态未知，照常放行。只拦明确认出的趴和坐。
        self.assertIsNone(self.d.posture)
        self.d.require_standing()
        self.feed(.28)
        self.frame += 30
        self.feed(.28, 1)
        self.assertIsNone(self.d.posture)
        self.d.require_standing()

    def test_no_motion_or_slam(self):
        d = self.d
        for z in (.16,):
            self.feed(z)
            problem = MESSAGE
            for fn, arg in ((d.map_start, {}), (d.walk, dict(meters=.3)), (d.walk, dict(degrees=30)),
                            (d.navigate, dict(waypoints=[[1., 0., 0.]])), (d.follow, dict(path=[[1., 0.]])),
                            (d.retreat, dict(distance=.2))):
                with self.subTest(z=z, method=fn.__name__), self.assertRaisesRegex(driver.NotStanding, problem):
                    fn(**arg)
            for action in ("hello", "dance-1", "dance-2", "stretch", "scrape", "sit"):
                with self.subTest(z=z, action=action), self.assertRaisesRegex(driver.NotStanding, problem):
                    d.gesture(action)
            self.assertFalse(d.acting or d.moved)
            self.assertFalse(self.dog.method_calls)

    def test_remote_standing_discards_previous_scans(self):
        d = self.d
        points = np.tile([1., 0., 0.], (100, 1))
        d.on_lidar(driver.to_lidar(points), self.now)
        d.on_chin(points, self.now)
        self.feed(.16)
        d.on_sticks(.7)
        d.on_lidar(driver.to_lidar(points), d.odom.t)
        self.assertEqual(d.posture, "lying")
        self.assertFalse(d.rings)
        self.feed(.28)
        self.assertEqual(d.posture, "standing")
        # 旧帧延迟到达，不能重新填进朝前帧、下巴雷达或动作空间检查。
        t = d.odom.t
        d.on_lidar(driver.to_lidar(points), t - .1)
        d.on_chin(points, t - .1)
        self.assertEqual([d.lidar, d.facing, d.chin], [(0., None)] * 3)
        self.assertFalse(d.rings)
        d.on_lidar(driver.to_lidar(points), t + .1)
        d.on_chin(points, t + .1)
        self.assertEqual(len(d.rings), 1)
        d.map_start()
        self.dog.slam.assert_called_once_with(1801, {"slam_type": "indoor"}, 10.)

    def test_down_while_waiting_for_modules(self):
        self.feed(.28)
        self.dog.modules.side_effect = lambda launch: self.feed(.16)
        with self.assertRaisesRegex(driver.NotStanding, MESSAGE):
            self.d.map_start()
        self.dog.slam.assert_not_called()

    def test_lying_detected_after_departure(self):
        self.feed(.28)
        self.d.set_off()
        self.feed(.16)
        with self.assertRaisesRegex(driver.NotStanding, MESSAGE):
            self.d.guard(self.now)

    def test_action_and_sitting_take_priority(self):
        d = self.d
        self.feed(.28)
        self.dog.gesture.return_value = 0
        def wait(*args):
            self.feed(.16)
            self.assertEqual(d.posture, "unknown")
        d.wait_posture = wait
        d.gesture("sit")
        self.feed(.16)
        self.feed(.28)
        self.assertEqual(d.posture, "sitting")
        d.on_sticks(.8)
        self.feed(.28)
        self.assertEqual(d.posture, "standing")

    def test_driver_rejection_survives_stale_host_state(self):
        # 电脑仍看到站立。下发前狗已经趴下，原生行协议仍要把拒绝传回并结束本轮。
        self.feed(.16)
        with tempfile.TemporaryDirectory() as home:
            r = NativeRobot(Config(home))
            r.up, r.heard = True, time.monotonic()
            r.status.update(state="idle", posture="standing", motion_enabled=True, manual_enabled=True,
                            battery_percent=87, control="mine")
            r.refresh = lambda: r.status
            self.d.out.send.side_effect = r.receive
            def write(data):
                request = json.loads(data)
                self.assertEqual(request["op"], "walk")
                self.d.reply(request, self.d.walk)
            r.process = SimpleNamespace(stdin=SimpleNamespace(write=write, flush=lambda: None))
            h = Harness(r, r.config)
            h.begin()
            h.task_ok = True
            s = Skills(h, ScriptModel())
            s.begin("前进")
            result = h.invoke(s, "walk", dict(meters=.3))
            self.assertEqual(result["summary"], MESSAGE)
            self.assertEqual(result.get("stop_reason"), "posture")
            self.assertFalse(h.task_ok or self.dog.method_calls)


class PostureFlow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = Config(tmp.name)
        self.config["robot"].update(motion=True, motion_extras=True)

    def test_real_settings_no_implicit_rise_even_with_task_approval(self):
        r = NativeRobot(self.config)
        r.up, r.heard = True, time.monotonic()
        r.status.update(state="idle", sport_enabled=True, motion_enabled=True, manual_enabled=True,
                        battery_percent=87, control="mine")
        r.refresh = lambda: r.status
        r.call = Mock(side_effect=AssertionError("禁止下发"))
        h = Harness(r, self.config)
        h.begin()
        s = Skills(h, ScriptModel())
        for p in (None, "unknown", "standing"):
            r.status["posture"] = p
            r.require_standing()
        for p in ("lying",):
            r.status["posture"] = p
            for text, name, args in (("探索一下", "explore", {}), ("开始建图，我带你走一遍", "start_scan", {}),
                                     ("前进", "walk", {"meters": .3}), ("去起点", "go_to", {"target": "起点"}),
                                     ("跳舞", "gesture", {"action": "dance-1"}),
                                     ("打招呼", "gesture", {"action": "hello"})):
                with self.subTest(p=p, text=text):
                    s.begin(text)
                    h.task_ok = True
                    result = h.invoke(s, name, args)
                    self.assertEqual(result.get("stop_reason"), "posture", result)
                    self.assertTrue(result["needs_user"])
                    self.assertFalse(h.task_ok)
                    if p == "lying":
                        self.assertEqual(result["summary"], MESSAGE)
        r.call.assert_not_called()

    def test_sim_lie_down_then_explore(self):
        r = Inside(self.config.home).start()
        self.addCleanup(r.close)
        self.config["policy"]["confirm"] = "none"
        r.refresh()
        model = ScriptModel()
        h = Harness(r, self.config)
        a = Agent(Skills(h, model), model)
        self.assertTrue(a.submit("趴下"))
        a.thread.join(6)
        self.assertEqual(r.refresh()["posture"], "lying")
        page = SimpleNamespace(robot=r, skills=a.skills, agent=a, session="test", sim=True, harness=h)
        self.assertEqual(Console.state(page)["robot"]["posture"], "lying")
        # 模型同时建议探索和 walk。后续调用不能执行，也不应再问模型。
        def suggest(*args, **kwargs):
            calls = [dict(id="a", name="explore", args={}), dict(id="b", name="walk", args={"meters": .3})]
            return dict(message=dict(role="assistant", content="", calls=calls), calls=calls, text="", stop="end_turn")
        with patch.object(model, "turn", side_effect=suggest) as turn, patch.object(r, "send", wraps=r.send) as send:
            self.assertTrue(a.submit("探索一下"))
            a.thread.join(6)
            self.assertFalse(a.thread.is_alive())
            self.assertEqual(turn.call_count, 1)
            self.assertFalse([c.args[0] for c in send.call_args_list
                              if c.args[0] in ("map_start", "walk", "navigate", "follow", "gesture")])
        self.assertEqual([e["text"] for e in h.events.queue if e["type"] == "error"][-1], MESSAGE)
        self.assertEqual(r.dog.actions, ["lie-down"])
        self.assertFalse(r.dog.mapping)
        self.assertEqual(r.refresh()["posture"], "lying")

    def test_no_automatic_rise_from_sitting_with_prior_approval(self):
        r = NativeRobot(self.config)
        r.up, r.heard = True, time.monotonic()
        r.status.update(state="idle", posture="sitting", sport_enabled=True, motion_enabled=True,
                        manual_enabled=True, battery_percent=87, control="mine")
        r.refresh = lambda: r.status
        r.gesture = Mock()
        h = Harness(r, self.config)
        h.begin()
        h.task_ok = True
        s = Skills(h, ScriptModel())
        s.begin("前进")
        with patch.object(h, "confirm", side_effect=ValueError("拒绝")) as confirm:
            self.assertFalse(h.invoke(s, "walk", dict(meters=.3))["ok"])
        self.assertTrue(confirm.call_args.kwargs["force"])
        r.gesture.assert_not_called()


if __name__ == "__main__":
    unittest.main()

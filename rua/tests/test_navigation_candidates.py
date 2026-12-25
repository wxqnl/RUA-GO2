"""同一目标换站位、同一设备类型换候选。只用内存地图和模拟运动。"""
import math
import time
import unittest
from unittest.mock import Mock

from rua import dispatch
from rua.agent import Agent
from rua.link import LinkError
from rua.robot import Interrupted
from rua.tests import test_mapview


class Navigation(unittest.TestCase):
    def setUp(self):
        test_mapview.MapTools.setUp(self)
        self.r.goto.side_effect = self.move
        self.r.settle = Mock(return_value=True)
        self.r.photo.return_value["camera"].update(w=1280, h=720)
        self.obj = self.scene.data["objects"][0]
        self.agent = Agent(self.s, Mock(error=None))
        self.agent.model.turn.side_effect = AssertionError("明确目标不能交给模型另选")

    def move(self, x, y, yaw, **kw):
        self.r.track(dict(x=x, y=y, yaw=yaw))
        return dict(stopped=True, pose=self.r.pose, error_m=0.)

    def send(self, text):
        self.assertTrue(self.agent.submit(text))
        self.agent.thread.join(8)
        self.assertFalse(self.agent.thread.is_alive())
        self.agent.model.turn.assert_not_called()
        return self.agent.history[-1]["content"]

    def steps(self):
        return [(e["args"]["target"], e["args"]["purpose"]) for e in self.h.events.since(0)
                if e["type"] == "tool_start" and e["name"] == "go_to"]


class Stations(Navigation):
    def setUp(self):
        super().setUp()
        self.near = [(2.3, 2.1 + i * .12) for i in range(6)]
        self.outer = (1.92, 2.5)
        self.last = (1.81, 2.2)
        self.scene.floor.standing = Mock(side_effect=[self.near, [self.outer]])
        self.scene.approach_stations = Mock(return_value=[self.last])
        self.r.plan = Mock(side_effect=self.plan)

    def plan(self, x, y):
        if (x, y) in self.near:
            raise LinkError("找不到可走的路径", 409)
        p = self.r.pose[:2]
        return dict(path=[p, (x, y)], length=math.dist(p, (x, y)))

    def test_six_unreachable_near_stations_do_not_use_motion_budget(self):
        self.assertIn("按地图位置到达", self.send("去书架旁边"))
        self.r.goto.assert_called_once()
        self.assertEqual(self.r.goto.call_args.args[:2], self.outer)
        self.assertEqual(self.h.moves, 1)
        self.scene.approach_stations.assert_not_called()

    def test_retarget_also_reaches_outer_ring(self):
        self.s.current_leg = self.s.version(), "old"
        self.r.retarget = Mock()
        self.assertTrue(self.s.change_destination("改去书架旁边"))
        self.assertEqual(self.r.retarget.call_args.args[:2], self.outer)
        self.assertEqual(self.s.redirected["key"], self.obj["id"])
        self.r.goto.assert_not_called()

    def test_rejected_outer_path_uses_nearest_approach(self):
        clear = self.scene.floor.clear_path
        self.scene.floor.clear_path = lambda path, trail: path[-1] != self.outer and clear(path, trail)
        self.assertIn("按地图位置到达", self.send("去书架旁边"))
        self.assertEqual(self.r.goto.call_args.args[:2], self.last)
        self.scene.approach_stations.assert_called_once()

    def test_too_far_is_not_an_arrival(self):
        self.scene.floor.standing.side_effect = [self.near, []]
        self.scene.approach_stations.return_value = [(1.6, 2.5)]
        answer = self.send("去书架旁边")
        self.assertIn("未完成", answer)
        self.assertIn("1.3 米", answer)
        self.assertIsNone(self.s.arrived)

    def test_near_success_does_not_compute_outer_ring(self):
        self.near.clear()
        self.scene.floor.standing.side_effect = [[(2.3, 2.5)]]
        self.assertIn("已到达", self.send("去书架旁边"))
        self.scene.floor.standing.assert_called_once()
        self.scene.approach_stations.assert_not_called()

    def test_disconnection_is_not_an_unreachable_station(self):
        self.r.plan.side_effect = LinkError("连接中断")
        self.assertIn("连接中断", self.send("去书架旁边"))
        self.r.plan.assert_called_once()
        self.r.goto.assert_not_called()


class Devices(Navigation):
    def setUp(self):
        super().setUp()
        self.obj.update(id="o4", label="电脑", views=8)
        self.first = dict(self.obj, id="o2", x=2.5, certain=False, confirmed=False, views=2)
        self.second = dict(self.first, id="u3", x=3.6, pending=True, views=1, label="笔记本电脑")
        self.scene.data["objects"].append(self.first)
        self.scene.data.update(pending=[self.second], observations=[dict(owner="o2", label="笔记本电脑")])
        self.command = "帮我到笔记本电脑旁边"

    def test_specific_observation_precedes_confirmed_generic(self):
        self.assertEqual([o["id"] for o in dispatch.resolve(self.scene, self.command)], ["o2", "u3", "o4"])
        self.assertIn("笔记本电脑", self.send(self.command))
        self.assertEqual(self.steps(), [("o2", "view"), ("o2", "arrive")])
        self.assertEqual(self.s.sees.call_args_list[0].args[1], "笔记本电脑")
        self.assertEqual(self.s.arrived, "o2")

    def test_confirmed_named_device_remains_an_unambiguous_retarget(self):
        self.first.update(label="笔记本电脑", certain=True, confirmed=True)
        self.s.current_leg = self.s.version(), "old"
        self.r.retarget = Mock()
        self.assertTrue(self.s.change_destination("改去笔记本电脑旁边"))
        self.assertEqual(self.s.redirected["key"], "o2")
        self.r.retarget.assert_called_once()

    def test_switch_once_then_approach_only_the_match(self):
        # 第三张是抵达时的近照，不能作为走近之前的凭据。
        self.s.sees.side_effect = [False, True, False]
        self.assertIn("u3", self.send(self.command))
        self.assertEqual(self.steps(), [("o2", "view"), ("u3", "view"), ("u3", "arrive")])
        self.assertEqual(self.s.verified, {"u3"})
        self.assertEqual(self.s.arrived, "u3")
        self.assertFalse(any("请人工确认" in ev.get("summary", "") for ev in self.h.events.since(0)))

    def test_two_misses_report_only_checked_ids(self):
        self.s.sees.return_value = False
        answer = self.send(self.command)
        self.assertIn("o2、u3", answer)
        self.assertIn("已停下", answer)
        self.assertNotIn("o4", answer)
        self.assertEqual(self.steps(), [("o2", "view"), ("u3", "view")])
        self.assertIsNone(self.s.arrived)
        self.assertFalse(self.s.verified)

    def test_specific_monitor_then_generic_still_requires_monitor(self):
        self.scene.data["observations"][0]["label"] = "电脑屏幕"
        self.s.sees.side_effect = [False, True, False]
        self.assertIn("显示器", self.send("到显示器旁边"))
        self.assertEqual(self.steps(), [("o2", "view"), ("o4", "view"), ("o4", "arrive")])
        self.assertEqual([c.args[1] for c in self.s.sees.call_args_list[:2]], ["显示器", "显示器"])

    def test_named_room_excludes_candidates_elsewhere(self):
        self.first["room"] = self.second["room"] = "r2"
        self.s.sees.return_value = False
        self.send("去A的笔记本电脑旁边")
        self.assertEqual(self.steps(), [("o4", "view")])

    def test_explicit_id_never_switches(self):
        self.s.sees.return_value = False
        self.send("去u3旁边")
        self.assertEqual(self.steps(), [("u3", "view")])

    def test_map_change_after_miss_prevents_switch(self):
        def changed(*args):
            self.scene.data["revision"] += 1
            return False
        self.s.sees.side_effect = changed
        self.assertIn("变化", self.send(self.command))
        self.assertEqual(self.steps(), [("o2", "view")])

    def test_stop_during_verification_never_switches(self):
        self.s.sees.side_effect = Interrupted("操作者按了停止")
        self.send(self.command)
        self.assertEqual(self.steps(), [("o2", "view")])
        self.r.goto.assert_called_once()

    def test_second_view_needs_its_own_authorization(self):
        self.s.sees.return_value = False
        self.h.policy.update(confirm="each", approval_timeout=4)
        self.assertTrue(self.agent.submit(self.command))
        last = None
        for approve in (True, False):
            deadline = time.monotonic()+4
            while time.monotonic() < deadline:
                pending = self.h.approval
                if pending and pending["id"] != last:
                    break
                time.sleep(.01)
            else:
                self.fail("没有收到下一段确认请求")
            last = pending["id"]
            self.assertTrue(self.h.approve(last, approve, "once"))
        self.agent.thread.join(4)
        self.assertFalse(self.agent.thread.is_alive())
        self.assertIn("拒绝", self.agent.history[-1]["content"])
        self.r.goto.assert_called_once()
        self.assertIsNone(self.s.arrived)

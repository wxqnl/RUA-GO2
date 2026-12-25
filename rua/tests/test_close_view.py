"""可信地图上的到达和照片里的辨认分别记录。"""
import math
import unittest
from unittest.mock import Mock

from rua import target
from rua.agent import Agent
from rua.llm import ModelError
from rua.tests import test_mapview


class CloseView(unittest.TestCase):
    def setUp(self):
        test_mapview.MapTools.setUp(self)
        self.item = self.scene.data["objects"][0]
        self.item.update(label="电脑屏幕", z=.36, views=3, confirmed=True)
        self.r.track(dict(x=2.18, y=2.5, yaw=0.))
        self.r.settle = Mock(return_value=True)
        self.packet = self.r.photo.return_value
        self.packet["camera"].update(w=1280, h=720)
        self.a = Agent(self.s, Mock(error=None))
        self.s.begin("帮我到电脑屏幕旁边")
        self.r.goto.side_effect = self.move
        self.s.vision.detect.return_value = []

    def move(self, x, y, yaw, **kwargs):
        self.r.track(dict(x=x, y=y, yaw=yaw))
        return dict(stopped=True, pose=self.r.pose, error_m=0.)

    def trip(self, seen=False, moves=0):
        self.assertTrue(self.a.submit("帮我到电脑屏幕旁边"))
        self.a.thread.join(4)
        self.assertFalse(self.a.thread.is_alive())
        events = self.h.events.since(0)
        calls = [e["args"]["purpose"] for e in events if e["type"] == "tool_start" and e["name"] == "go_to"]
        self.assertEqual(calls, ["arrive"])
        message = self.a.history[-1]["content"]
        self.assertIn("电脑屏幕", message)
        self.assertIn("o1", message)
        self.assertIn("已到" if moves else "已经在", message)
        self.assertEqual(self.r.goto.call_count, moves)
        self.assertTrue(self.s.beside(self.item, self.r.pose))
        self.r.photo.assert_called_once()
        self.s.vision.detect.assert_called_once()
        self.s.vision.inspect.assert_not_called()
        self.a.model.turn.assert_not_called()
        if seen:
            self.assertEqual(self.s.proofs["o1"]["phase"], "arrival")
            self.assertIsNone(self.s.by_map)
            self.assertIn("核对目标", message)
            self.assertNotIn("没认出", message)
        else:
            self.assertNotIn("o1", self.s.verified)
            self.assertNotIn("o1", self.s.proofs)
            self.assertEqual(self.s.by_map, "o1")
            self.assertIn("照片里没认出它，按地图位置到达", message)

    def test_high_already_beside(self):
        self.item.update(z=1.1)
        self.assertTrue(target.outside_height(self.scene, self.item, self.r.pose, self.packet))
        self.trip()

    def test_side_of_picture(self):
        self.r.track(dict(x=2.18, y=2.5, yaw=math.radians(34)))
        u, _, _ = target.projection(self.scene, self.item, self.r.pose, self.packet)
        self.assertFalse(0 <= u < 1, u)
        self.trip()

    def test_occluded(self):
        self.s.vision.detect.return_value = [dict(label="桌子", box=[200, 10, 970, 700])]
        self.trip()

    def test_recognized(self):
        self.s.vision.detect.return_value = [dict(label="显示器", box=[440, 90, 850, 590])]
        self.trip(seen=True)

    def test_direct_drive_misses_once_no_second_stop(self):
        self.r.track(dict(x=1., y=1., yaw=.4))
        self.trip(moves=1)

    def test_visual_failure_does_not_create_evidence(self):
        self.s.vision.detect.side_effect = ModelError("图像服务暂不可用")
        self.trip()

    def test_display_does_not_match_laptop(self):
        self.s.begin("去笔记本电脑旁边")
        self.assertFalse(self.s.find_object("笔记本电脑")["ok"])
        self.item.update(labels=["笔记本电脑"])
        self.assertFalse(self.s.matches("笔记本电脑"))
        self.assertFalse(self.s.direct(self.item))
        self.assertFalse(self.h.invoke(self.s, "go_to", dict(target="o1"))["ok"])
        self.assertFalse(self.a.step("go_to", dict(target="o1"))["ok"])
        self.assertIsNone(self.s.arrived)
        self.r.goto.assert_not_called()

    def test_unconfirmed_stop_never_initiates_a_new_leg(self):
        self.r.settle.return_value = False
        result = self.h.invoke(self.s, "go_to", dict(target="o1"))
        self.assertFalse(result["ok"])
        self.assertIn("停稳", result["summary"])
        self.r.photo.assert_not_called()
        self.r.goto.assert_not_called()

    def test_pending_requires_view_and_stops_on_miss(self):
        self.item.update(pending=True, confirmed=False, views=1)
        self.s.sees.return_value = False
        self.assertFalse(self.s.direct(self.item))
        self.assertFalse(self.h.invoke(self.s, "go_to", dict(target="o1"))["ok"])
        self.r.goto.assert_not_called()
        self.assertFalse(self.a.navigate("o1", respond=False)["ok"])
        self.r.goto.assert_called_once()
        self.s.sees.assert_called_once()
        self.assertIsNone(self.s.by_map)
        self.assertIsNone(self.s.arrived)

    def test_map_arrival_rechecks_position_heading_revision_and_stop(self):
        self.assertTrue(self.a.step("go_to", dict(target="o1", purpose="arrive"))["by_map"])
        def finish():
            self.assertFalse(self.h.invoke(self.s, "finish_task", dict(target="o1", report="到了"))["ok"])
        self.r.track(dict(x=1.65, y=2.5, yaw=0.))
        finish()
        self.r.track(dict(x=2.18, y=2.5, yaw=math.radians(36)))
        finish()
        self.r.track(dict(x=2.18, y=2.5, yaw=0.))
        self.r.status.update(map_revision=2)
        finish()
        self.r.status.update(map_revision=1)
        self.r.settle.return_value = False
        finish()
        self.r.goto.assert_not_called()

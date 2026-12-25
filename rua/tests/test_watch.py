"""内存中的运动与相机。无需开服务、真实凭据或设备。"""
import base64
import io
import math
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from rua.config import Config
from rua.explore import Explorer
from rua.floor import Floor, WALL
from rua.harness import Harness
from rua.llm import OpenAICompatible, ScriptModel
from rua.robot import Robot, Blocked
from rua.scene import Scene
from rua.skills import Skills
from rua.watch import GLANCE, Watch


def picture():
    data = io.BytesIO()
    Image.new("RGB", (1280, 720), "white").save(data, "JPEG")
    return dict(camera=dict(jpeg=base64.b64encode(data.getvalue()).decode()))


CLEAR = dict(see="前方有路", stop=False, why="")
STOP = dict(see="通道封闭", stop=True, why="需要另选入口")


class TestWatch(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.config = Config(home.name)
        self.model, self.robot = Mock(), Robot()
        self.robot.track(dict(x=0., y=0., yaw=0.))
        self.robot.photo = Mock(return_value=picture())
        self.robot.hold_for_review = Mock()
        self.robot.settle = Mock(return_value=True)
        self.h = Harness(self.robot, self.config)
        self.h.begin()
        self.s = Skills(self.h, self.model)
        self.s.begin("去看书架")
        self.s.plan(["查看地图", "去看书架"], 1)
        self.s.call = "test"
        self.w = Watch(self.s, "探索 A")

    def test_cadence_and_wrapped_heading(self):
        self.w.last = (0., 0., math.pi-.1)
        self.w.at = 0
        self.assertFalse(self.w.due(3.99, (1., 0., 0.)))
        self.assertFalse(self.w.due(4, (.49, 0., -math.pi)))
        self.assertTrue(self.w.due(4, (.5, 0., math.pi)))
        self.assertTrue(self.w.due(4, (0., 0., 2.)))
        self.assertTrue(self.w.due(10, self.w.last))

    def test_delayed_request_cannot_stop_next_leg(self):
        pending, release, done = threading.Event(), threading.Event(), threading.Event()
        def slow(*args):
            pending.set()
            release.wait(3)
            done.set()
            return STOP
        self.model.inspect.side_effect = slow
        self.config["watch"]["max_gap_s"] = 0
        with self.w:
            self.assertTrue(pending.wait(1))
        with Watch(self.s, "新一段路"):
            time.sleep(.3)
            self.assertEqual(self.model.inspect.call_count, 1)
        release.set()
        self.assertTrue(done.wait(1))
        self.assertTrue(self.s.glancing.acquire(timeout=1))
        self.assertFalse(self.robot.reconsider.is_set())
        self.robot.hold_for_review.assert_not_called()
        self.assertFalse(self.h.events.queue)

    def test_negative_second_opinion_does_not_stop(self):
        self.model.inspect.side_effect = [STOP, CLEAR] + [dict(CLEAR, see=str(i)) for i in range(6)]
        for _ in range(7):
            self.w.observe()
        self.assertEqual(self.robot.photo.call_count, 8)
        self.assertFalse(any(e["stop"] for e in self.h.events.queue))
        self.assertEqual(self.s.seen, list("012345"))
        self.robot.hold_for_review.assert_not_called()
        images, text, schema, tokens = self.model.inspect.call_args.args
        self.assertEqual(schema, GLANCE)
        self.assertLessEqual(tokens, 100)
        self.assertIn("去看书架", text)
        self.assertIn("探索 A", text)
        self.assertIn("1/2", text)
        with Image.open(io.BytesIO(images[0])) as image:
            self.assertEqual(image.size, (640, 360))

    def test_double_check_and_uncertain_stop(self):
        self.model.inspect.return_value = STOP
        self.robot.settle.return_value = False
        with self.assertRaisesRegex(Exception, "无法确认停稳"):
            with self.w:
                self.w.observe()
                raise Blocked("已制动")
        self.assertEqual(self.robot.photo.call_count, 2)
        self.assertEqual([e["stop"] for e in self.h.events.queue], [False, True])
        self.assertFalse(self.robot.reconsider.is_set())
        self.robot.hold_for_review.assert_called_once()

    def test_unavailable_model_is_only_a_note(self):
        self.model.inspect.side_effect = ConnectionError("failed")
        self.w.at = 0.
        with self.w:
            notes = self.h.events.since(0, 2.)
        self.assertEqual([e["type"] for e in notes], ["note"])
        self.robot.hold_for_review.assert_not_called()

    def test_explore_keeps_partial_map_after_visual_stop(self):
        self.partial_run(True)

    def test_incomplete_survey_requests_a_new_map_before_reconstruction(self):
        result = self.partial_run(False)
        self.assertTrue(result["ok"])
        self.assertIn("view_map(room=", result["next"])
        self.assertIn("explore(spots=", result["next"])

    def test_distance_limit_also_rechecks_the_saved_map(self):
        with patch.object(self.s, "final_coverage", return_value=False) as check:
            result = self.partial_run(False, over_budget=True)
        check.assert_called_once()
        self.assertIn("已保存部分地图", result["summary"])
        room = self.s.brief_rooms()[0]
        self.assertFalse(room["explored"])
        # 模型重试同一间房不应重新建一张只有原地照片的地图。
        with patch.object(self.s, "survey", return_value={"summary": "重新建图"}) as survey:
            with self.assertRaisesRegex(ValueError, "剩余行程"):
                self.s.explore(room=room["id"])
            survey.assert_not_called()
            self.s.begin("接着看")
            self.s.explore(room=room["id"])
            survey.assert_called_once()

    def partial_run(self, visual, over_budget=False):
        r = self.robot
        r.online = r.explores = r.simulated = True
        self.config["policy"]["confirm"] = "none"
        self.config["watch"]["max_gap_s"] = .02
        r.status.update(state="idle", motion_enabled=True, control="free", battery_percent=80, pose={"x": 0.})
        r.refresh = lambda: r.status
        r.start_map = Mock()
        r.cancel_map = Mock()
        cells = np.ones((60, 60), np.uint8)
        cells[:, [0,-1]] = cells[[0,-1], :] = WALL
        floor = Floor.of(cells, .05, (-1.5, -1.5), 0.)
        r.sketch = lambda: floor
        def save(label):
            r.status.update(map="m", map_revision=1)
            return "m", True, None
        r.save_map = Mock(side_effect=save)
        r.map_data = lambda key: (floor.packet, [])
        self.model.inspect.return_value = STOP if visual else dict(see="空地", stop=False, why="")
        def travel(explorer, requested):
            explorer.look()
            if over_budget:
                explorer.stops, explorer.walked = 1, 2.
                explorer.options["max_m"] = 2.
                explorer.go(r.pose[0]+.1, r.pose[1])
                self.fail("不应继续移动")
            if not visual:
                return False, "复查仍有死角，暂时没有合适的补拍点"
            self.assertTrue(r.reconsider.wait(2))
            r.check_halt()
        def recorder(robot, scene, conf, vision):
            self.assertIs(vision, self.model)
            scene.frames.append(dict(x=0., y=0., yaw=0., image="im", file="im.jpg"))
            return Mock(start=lambda: Mock(first=(0, 0), index=None))
        with patch("rua.skills.Recorder", side_effect=recorder), patch.object(Explorer, "run", travel):
            result = self.h.invoke(self.s, "explore", {})
        if not visual:
            return result
        self.assertFalse(result["ok"])
        self.assertIn("途中看到", result["summary"])
        self.assertIn("已保存", result["summary"])
        self.assertEqual(result["seen"], ["通道封闭"] * 2)
        self.assertFalse(r.halt.is_set() or r.reconsider.is_set())
        self.assertFalse(result.get("interrupted"))
        self.assertEqual(len(Scene.latest(self.config).frames), 1)
        self.assertFalse(self.s.brief_rooms()[0]["explored"])
        r.cancel_map.assert_not_called()
        self.assertTrue(self.h.invoke(self.s, "get_state", {})["ok"])

    def test_glance_disables_thinking_and_uses_main_model(self):
        model = OpenAICompatible(dict(model="qwen", vision_model="other", base_url="http://localhost:1",
                                      api_key_env="", extra={"chat_template_kwargs": {"enable_thinking": True}}))
        model.request = Mock(return_value=dict(finish_reason="stop", message={"content": '{"stop":false}'}))
        model.inspect([b"jpg"], "问题", GLANCE, 96)
        self.assertEqual(model.request.call_args.args[0], "qwen")
        self.assertFalse(model.request.call_args.kwargs["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(model.request.call_args.kwargs["max_tokens"], 96)

    def test_native_hold_does_not_cancel_mapping_or_next_navigation(self):
        from rua.tests.inside import Inside

        class Inspector(ScriptModel):
            def inspect(self, images, question, schema, tokens):
                return STOP if schema == GLANCE else dict(why="看完", spots=[], enough=True)

        robot = Inside(self.config.home)
        self.addCleanup(robot.close)
        robot.start()
        robot.config["watch"].update(interval_s=.1, min_move_m=.05, min_turn_deg=5, max_gap_s=2)
        robot.config["policy"]["confirm"] = "none"
        robot.config["explore"].update(max_stops=2, max_s=30)
        h = Harness(robot, robot.config)
        h.begin()
        skills = Skills(h, Inspector())
        result = h.invoke(skills, "explore", {})
        self.assertFalse(result["ok"])
        self.assertIn("已保存", result["summary"])
        self.assertTrue(Scene.latest(robot.config).frames)
        self.assertTrue(robot.located)
        chart = h.invoke(skills, "view_map", {})
        self.assertTrue(chart["ok"], chart)
        spot = max(chart["spots"], key=lambda p: p["path_m"])
        result = h.invoke(skills, "go_to", dict(spot=spot["id"]))
        self.assertFalse(result["ok"])
        self.assertIn("途中看到", result["summary"])
        self.assertFalse(result.get("interrupted") or result.get("stop_unconfirmed"))
        self.assertFalse(robot.halt.is_set() or robot.reconsider.is_set() or robot.driver.halt.is_set())
        self.assertTrue(robot.settle(.6))

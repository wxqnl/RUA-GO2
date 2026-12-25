"""首跑回归。只用内存地图和模拟执行器，不连接模型或机器狗。"""
import unittest
from unittest.mock import Mock

from rua import dispatch, llm, target
from rua.agent import Agent
from rua.tests import test_mapview


def local():
    return llm.OpenAICompatible(dict(model="qwen3.5-9b", api_key_env="", base_url="http://127.0.0.1:18080/v1",
        extra={"max_tokens":4096, "chat_template_kwargs":{"enable_thinking":True}}))


class FirstRun(unittest.TestCase):
    setUp = test_mapview.MapTools.setUp

    def test_budget_ends_thinking_without_retry(self):
        m, record = local(), Mock()
        m.request = Mock(return_value={"message":{"content":"回复"}, "finish_reason":"stop",
                      "usage":{"completion_tokens":224,"completion_tokens_details":{"reasoning_tokens":192}}})
        self.assertEqual(m.turn([], [], None, record)["text"], "回复")
        m.request.assert_called_once()
        args = m.request.call_args.kwargs
        self.assertEqual(args["thinking_token_budget"], 192)
        self.assertGreater(args["max_tokens"], 192)
        self.assertLessEqual(args["max_tokens"], 544)
        self.assertEqual(record.call_args.kwargs["reasoning_tokens"], 192)
        self.assertEqual(m.extra["max_tokens"], 4096)
        m.turn([], [], Mock(thinking=False))
        self.assertNotIn("thinking_token_budget", m.request.call_args.kwargs)

    def test_search_target_is_not_in_image_prompt_or_fallback(self):
        m = local()
        m.inspect = Mock(return_value={"objects":[{"label":"书","box":[10,20,180,170]}]})
        m.detect = Mock(return_value=[{"label":"书","box":[200,100,310,220]}])
        path = self.scene.root / "f.jpg"
        boxes = target.read(m, path, "打印机", (.45,.45,2.))
        self.assertNotIn("打印机", str(m.inspect.call_args.args[1:]))
        m.detect.assert_called_once_with(path)
        self.assertEqual([x["label"] for x in boxes], ["书"])

    def test_single_view_mismatch_preserves_id_but_does_not_offer_motion(self):
        m = self.s.vision = local()
        m.inspect = Mock(return_value={"objects":[{"label":"书","box":[10,20,180,170]}]})
        row = dict(self.scene.data["objects"][0], id="u17", label="打印机", pending=True, views=1)
        self.scene.data.update(pending=[row])
        self.s.begin("去放打印机的地方")
        result = self.s.find_object("打印机")
        self.assertFalse(result["ok"])
        self.assertTrue(result["exhausted"])
        self.assertIn("没找到", result["summary"])
        self.assertEqual(self.scene.data["pending"], [row])
        self.r.goto.assert_not_called()

    def test_ordered_targets_include_repeats_and_reject_a_missing_leg(self):
        self.scene.data["places"] = [dict(id="p1", name="前台", x=1., y=1., yaw=0.)]
        m = Mock()
        m.inspect.return_value = {"地点":"其他"}
        plan, error = dispatch.ordered_steps(self.s,"先去前台，再去书架，最后回前台",m)
        self.assertFalse(error)
        self.assertEqual([a["target"] for _,a in plan], ["p1","o1","p1"])
        plan, error = dispatch.ordered_steps(self.s,"去前台，接着去未建区，最后回前台",m)
        self.assertFalse(plan)
        self.assertIn("第 2 步",error)
        self.assertIsNone(dispatch.ordered_steps(self.s,"不要去前台，再去书架，最后回前台",m))

    def test_absence_ends_the_search_before_exploration(self):
        self.s.vision.detect.return_value = []
        self.s.explore = Mock()
        model = llm.ScriptModel()
        model.next = Mock(side_effect=[(("find_object", {"query": "打印机"}), ""),
                                       (("explore", {}), "")])
        agent = Agent(self.s, model)
        self.assertTrue(agent.submit("去放打印机的地方"))
        agent.thread.join(3)
        self.assertFalse(agent.thread.is_alive())
        model.next.assert_called_once()
        self.s.explore.assert_not_called()
        self.r.goto.assert_not_called()
        self.assertTrue(any(e["type"] == "say" and "没找到打印机" in e["text"]
                            for e in self.h.events.queue))

    def test_two_stops_and_a_corridor_misrouted_to_find_object(self):
        import numpy as np
        layout = self.scene.spaces()
        layout.names = {1: "r1"}
        layout.labels = np.ones((5, 48), dtype=int)
        self.scene.data["rooms"][0]["name"] = None
        self.scene.data["doors"] = [dict(rooms=["r1", k]) for k in ("r2", "r3")]
        self.s.vision.inspect.return_value = {"地点":"公共通道"}
        text = "先去书架旁边，再去走廊"
        self.s.begin(text)
        plan, error = dispatch.ordered_steps(self.s, text, self.s.vision)
        self.assertFalse(error)
        self.assertEqual([args["target"] for _, args in plan], ["o1", "r1"])
        self.assertEqual(self.s.find_object("走廊")["target"], "r1")
        self.s.vision.detect.assert_not_called()
        self.r.goto.assert_not_called()
        self.s.vision.inspect.return_value = {"地点": "其他"}
        self.assertIsNone(dispatch.ordered_steps(self.s, "请带我去一下前台，再去书架", self.s.vision))
        plan, error = dispatch.ordered_steps(self.s, "先去书架，再去未建区", self.s.vision)
        self.assertFalse(plan)
        self.assertIn("第 2 步", error)

    def test_destination_already_inside_requires_stillness_and_current_map(self):
        from rua.link import LinkError
        self.s.begin("先回起点再去办公室")
        self.scene.data["rooms"][0]["name"] = "办公室"
        self.assertEqual(self.s.find_object("办公室")["target"], "r1")
        self.r.settle = Mock(return_value=False)
        with self.assertRaisesRegex(LinkError, "无法确认停稳"):
            self.s.go_to("r1")
        self.r.settle.return_value = True
        self.r.status["map_revision"] += 1
        with self.assertRaisesRegex(ValueError, "地图"):
            self.s.go_to("r1")
        self.r.status["map_revision"] -= 1
        self.assertTrue(self.s.go_to("r1")["already"])
        self.assertIn("已经在办公室", self.s.finish_task("抵达", "r1")["report"])
        self.r.goto.assert_not_called()

    def test_failed_leg_never_claims_completion_or_starts_next_leg(self):
        self.scene.data["places"] = [dict(id="p1", name="前台", x=1., y=1., yaw=0.)]
        a = Agent(self.s,local())
        a.navigate = Mock(side_effect=[dict(ok=True,summary="已到前台"),dict(ok=False,summary="前方有障碍")])
        a.reply = Mock()
        a.equipment([("go_to",dict(target=k)) for k in ("p1","o1","p1")])
        self.assertEqual(a.navigate.call_count,2)
        self.assertTrue(a.navigate.call_args_list[0].kwargs["intermediate"])
        message,success = a.reply.call_args.args
        self.assertFalse(success)
        self.assertIn("尚未完成",message)
        self.assertIn("书架、前台",message)

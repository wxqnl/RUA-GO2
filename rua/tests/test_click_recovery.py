"""从地图点击入口一直检查到下一轮模型请求和程序到达核对。"""
import json
import unittest
from unittest.mock import Mock

from rua import llm
from rua.agent import Agent
from rua.robot import DoorBlocked, Interrupted
from rua.tests import test_mapview


class ClickRecovery(unittest.TestCase):
    def setUp(self):
        test_mapview.MapTools.setUp(self)
        model = llm.OpenAICompatible(dict(model="Qwen3.5-9B", api_key_env="", base_url="http://localhost"))
        self.request = model.request = Mock()
        self.agent = Agent(self.s, model)
        shelf = self.scene.data["objects"][0]
        shelf.update(views=4)
        self.scene.data["objects"].append(dict(shelf, id="o2", x=4.5))

    def click(self):
        selection = dict(scene=self.scene.data["id"], revision=1, kind="object", id="o1")
        self.assertTrue(self.agent.submit("", selection))
        self.agent.thread.join(4)
        self.assertFalse(self.agent.thread.is_alive())
        replies = [e for e in self.h.events.queue if e["type"] in ("say", "error")]
        return replies[-1]

    def propose(self, *goals):
        calls = [dict(id=str(i), type="function", function=dict(name="go_to", arguments=json.dumps(args)))
                 for i, args in enumerate(goals)]
        self.request.return_value = dict(finish_reason="tool_calls",
                                         message=dict(role="assistant", tool_calls=calls))

    def check_packet(self):
        self.request.assert_called_once()
        _, history = self.request.call_args.args
        self.assertIs(self.request.call_args.kwargs["chat_template_kwargs"]["enable_thinking"], True)
        calls = [call for message in history for call in message.get("tool_calls", ())]
        self.assertEqual([c["function"]["name"] for c in calls], ["plan", "go_to", "view_map"])
        results = [m for m in history if m["role"] == "tool"]
        self.assertEqual([c["id"] for c in calls], [m["tool_call_id"] for m in results])
        self.assertFalse(json.loads(results[1]["content"])["ok"])
        content = history[-1]["content"]
        self.assertEqual([i["type"] for i in content], ["text", "image_url", "image_url"])
        self.assertIn("首选站位不可用", content[0]["text"])
        self.assertIn("o1", content[0]["text"])
        self.assertNotEqual(content[1]["image_url"], content[2]["image_url"])

    def test_cannot_switch_to_other_shelf(self):
        self.propose(dict(target="o2"))
        self.s.go_to = Mock(side_effect=ValueError("首选站位不可用"))
        reply = self.click()
        self.check_packet()
        self.s.go_to.assert_called_once()
        self.assertEqual(reply["type"], "error")
        self.assertIn("首选站位不可用", reply["text"])
        self.assertFalse(self.s.arrived)

    def test_second_failure_cancels_remaining_steps(self):
        self.propose(dict(target="o1"), dict(target="o1", purpose="view"))
        self.s.go_to = Mock(side_effect=ValueError("首选站位不可用"))
        reply = self.click()
        self.check_packet()
        self.assertEqual(self.s.go_to.call_count, 2)
        self.assertIn("停止重试", reply["text"])

    def test_can_recover_with_view_before_approach(self):
        self.propose(dict(target="o1", purpose="view"), dict(target="o1", purpose="arrive"))
        self.r.settle = Mock(return_value=True)

        def move(target, purpose="arrive", **kwargs):
            if self.s.go_to.call_count == 1:
                raise ValueError("首选站位不可用")
            image = self.h.events.photo(self.r.photo())
            self.s.verified.add(target)
            if purpose == "view":
                self.s.near = target
                self.r.track(dict(x=1.4, y=2.5, yaw=0.))  # 模拟到达观察点后收到的定位帧
            else:
                self.s.near = None
                self.s.arrived = target
                self.r.track(dict(x=2.2, y=2.5, yaw=0.))
                self.s.proofs[target] = dict(target=target, phase="arrival", image=image)
            return dict(ok=True, summary="已核实", images=[image], verified=True, stopped=True)

        self.s.go_to = Mock(side_effect=move)
        reply = self.click()
        self.check_packet()
        self.assertEqual([(c.kwargs["target"], c.kwargs.get("purpose")) for c in self.s.go_to.call_args_list],
                         [("o1", "arrive"), ("o1", "view"), ("o1", "arrive")])
        self.assertEqual(self.s.arrived, "o1")
        self.assertEqual(reply["type"], "say")
        self.assertIn("已到达", reply["text"])
        self.r.settle.assert_called()

    def test_terminal_failures_never_defer_to_model(self):
        for exc in [Interrupted("拒绝"), DoorBlocked("门缝不足"), TimeoutError("无法确认停稳")]:
            with self.subTest(exc=str(exc)):
                self.s.go_to = Mock(side_effect=exc)
                self.assertEqual(self.click()["type"], "error")
                self.request.assert_not_called()
                self.s.go_to.assert_called_once()

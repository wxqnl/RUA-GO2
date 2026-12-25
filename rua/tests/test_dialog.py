"""连续会话里，只有真实的执行结果才能支撑完成回报。"""
import json
import unittest
from unittest.mock import Mock

from rua import controls, conversation, dispatch, llm
from rua.agent import Agent
from rua.tests import test_controls, test_mapview


def model():
    return llm.OpenAICompatible(dict(model="qwen", api_key_env="", base_url="http://localhost"))


def proposal(name=None, **args):
    return dict(text="完成了", message=dict(role="assistant", content="完成了"),
                calls=[dict(name=name, args=args, id="a")] if name else [], stop="stop")


class Dialog(unittest.TestCase):
    setUp = test_controls.Controls.setUp

    def send(self, text):
        self.assertTrue(self.a.submit(text))
        self.a.thread.join(3)
        self.assertFalse(self.a.lock.locked())

    def test_shortcut_and_unsuccessful_readback_are_paired(self):
        self.a.model = model()
        self.send("开灯")
        self.r.light.side_effect = lambda x: dict(light=None)
        self.send("关灯")
        for start in (0, 4):
            _, msg, result, text = self.a.history[start:start+4]
            call = msg["tool_calls"][0]
            self.assertEqual(call["function"]["name"], "set_light")
            self.assertEqual(call["id"], result["tool_call_id"])
            data = json.loads(result["content"])
            self.assertEqual(data["ok"], start == 0)
            self.assertIn(data["summary"], text["content"])

    def test_anthropic_pairs(self):
        self.a.model = llm.Claude(self.h.config["llm"], Mock())
        self.send("坐下")
        _, call, result, _ = self.a.history
        self.assertEqual(call["content"][0]["type"], "tool_use")
        self.assertEqual(result["content"][0]["tool_use_id"], call["content"][0]["id"])
        self.assertFalse(result["content"][0]["is_error"])

    def test_no_call_retry_excludes_history_and_cannot_report_a_fake_success(self):
        self.a.model = m = model()
        self.send("开灯")
        def empty(history, tools, note, record):
            note.stream("text", "已经趴下了")
            return proposal()
        m.turn = Mock(side_effect=empty)
        m.inspect = Mock(return_value={"kind":"设备指令"})
        self.send("麻烦趴一会")
        self.assertEqual(m.turn.call_count, 2)
        self.assertEqual(m.turn.call_args.args[0], [dict(role="user",content="麻烦趴一会")])
        self.assertNotIn("完成了", str(self.a.history))
        self.assertFalse(any(e["type"]=="draft" for e in self.h.events.queue))
        self.assertIn("没有执行", self.a.history[-1]["content"])
        self.r.gesture.assert_not_called()

    def test_retry_still_requires_authorization(self):
        self.a.model = m = model()
        m.turn = Mock(side_effect=[proposal(), proposal("gesture", action="stretch")])
        m.inspect = Mock(side_effect=[{"kind":"设备指令"},
              {"subject":"机器狗","intent":"请求","mood":"要求"}])
        self.send("能不能伸展下身体")
        self.r.gesture.assert_called_once_with("stretch")
        self.assertEqual(self.a.history[1]["tool_calls"][0]["function"]["name"], "gesture")
        self.assertEqual(len(self.a.history), 4)

    def test_inquiry_not_a_request(self):
        self.a.model = m = model()
        m.turn = Mock(side_effect=[proposal("gesture", action="dance-1"), proposal(), proposal()])
        m.inspect = Mock(side_effect=[{"intent":"其他"}, {"kind":"询问能力","topic":"跳舞"}, {"kind":"转述"},
                                      {"reply":"后来它和大家一起跳了吗？"},{"claim":False}])
        self.send("它会跳舞吗")
        self.assertIn("会跳", self.a.history[-1]["content"])
        self.send("昨天有人让它跳舞")
        self.assertIn("后来", self.a.history[-1]["content"])
        self.r.gesture.assert_not_called()


class Destinations(unittest.TestCase):
    setUp = test_mapview.MapTools.setUp

    def test_unambiguous_stand_and_route_share_parser(self):
        self.assertEqual(controls.sequence("站好，接着前往书架跟前"),
                         [("gesture", {"action":"stand-up"}), ("go_to", {"target":"书架"})])
        self.assertIsNone(controls.sequence("站好，然后不要去书架"))

    def test_pending_trip_is_bound_to_map_and_one_user_answer(self):
        a=Agent(self.s,model())
        a.model.turn=Mock(side_effect=AssertionError("不可另选目标"))
        self.s.begin("想去看看")
        a.ask_trip(self.scene.data["objects"][0],False)
        a.navigate=Mock(return_value=dict(ok=True,summary="已到书架"))
        self.assertTrue(a.submit("要"))
        a.thread.join(3)
        a.navigate.assert_called_once_with("o1",respond=False)
        self.assertIsNone(a.pending_trip)
        a.ask_trip(self.scene.data["objects"][0],False)
        self.scene.data["revision"]+=1
        self.assertTrue(a.submit("好"))
        a.thread.join(3)
        self.assertIn("地图已更新",a.history[-1]["content"])
        a.navigate.assert_called_once()
        self.assertIsNone(a.pending_trip)

    def test_no_unverified_claim_in_casual_chat(self):
        m=Mock()
        m.inspect.side_effect=[{"reply":"刚刚我已经过去了。"},{"claim":True}]
        self.assertNotIn("过去",conversation.chat(m,"下午好"))

    def test_unclear_movement_asks_but_does_not_execute(self):
        a=Agent(self.s,model())
        self.s.begin("带我往书架那走可以吗")
        self.s.motion_requested=False
        result=a.step("go_to",{"target":"o1"})
        self.assertTrue(result["needs_user"])
        self.assertEqual(a.pending_trip[1],"o1")
        self.assertIn("要我去",result["summary"])
        self.r.goto.assert_not_called()

    def test_inspection_uses_a_new_image_after_arrival(self):
        a=Agent(self.s,model())
        a.model.inspect=Mock(return_value={"answer":"架子上能看到纸盒。"})
        a.after_arrival({"summary":"已到书架。"}, True, "检查上层", "")
        self.r.photo.assert_called_once()
        self.assertEqual(len(a.model.inspect.call_args.args[0]),1)
        self.assertIn("纸盒",a.history[-1]["content"])

    def test_inferred_passage_requires_shape_and_connections(self):
        import numpy as np
        spaces=self.scene.spaces()
        spaces.names={1:"r1"}
        spaces.labels=np.ones((5,48),dtype=int)
        self.scene.data["rooms"][0]["name"]=None
        self.scene.data["doors"]=[dict(rooms=["r1","r2"])]
        self.assertFalse(conversation.passage(self.scene))
        self.scene.data["doors"].append(dict(rooms=["r1","r3"]))
        self.assertEqual(conversation.passage(self.scene)[0]["id"],"r1")
        spaces.labels=np.ones((20,24),dtype=int)
        self.assertFalse(conversation.passage(self.scene))

    def test_other_rooms_and_pending(self):
        shelf = self.scene.data["objects"][0]
        remote = dict(shelf, id="o2", x=1.5, room="r2")
        pending = dict(shelf, id="o3", pending=True)
        self.s.standing_in = lambda: "r1"
        rows, note = dispatch.select(self.s, [remote, shelf, pending])
        self.assertEqual(rows, [shelf])
        self.assertIn("另一个房间", note)
        self.s.standing_in = lambda: "r3"
        self.assertEqual(dispatch.select(self.s, [remote, shelf])[0], [remote])
        self.s.standing_in = lambda: "r1"
        rows, _ = dispatch.select(self.s, [remote, pending]+[dict(shelf,id="o%d"%i) for i in range(10,15)])
        self.assertEqual(len(rows), 5)
        question = dispatch.ask(rows, self.scene.data)
        self.assertEqual(question.count("书架"), 3)
        self.assertNotIn("o3", question)

    def test_click_calls_have_full_history(self):
        self.r.track(dict(x=2.1, y=2.5, yaw=0.))
        self.r.settle = Mock(return_value=True)
        self.r.photo.return_value["camera"].update(w=1280,h=720)
        self.scene.data["objects"][0].update(z=2.)
        a = Agent(self.s, model())
        a.model.turn = Mock(side_effect=AssertionError("不应向模型询问"))
        self.assertTrue(a.submit("", dict(scene=self.scene.data["id"], revision=1, kind="object", id="o1")))
        a.thread.join(3)
        calls = [m["tool_calls"][0] for m in a.history if m.get("tool_calls")]
        self.assertEqual([c["function"]["name"] for c in calls], ["plan","go_to","finish_task"])
        self.assertEqual([m["tool_call_id"] for m in a.history if m["role"]=="tool"], [c["id"] for c in calls])
        self.r.goto.assert_not_called()

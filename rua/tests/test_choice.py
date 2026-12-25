"""反问只对紧邻的一句有效。模拟地图，不调用网络和驱动。"""
import time
import unittest
from unittest.mock import Mock

from rua.agent import Agent
from rua.tests import test_mapview


class Choice(unittest.TestCase):
    def setUp(self):
        test_mapview.MapTools.setUp(self)
        row = self.scene.data["objects"][0]
        self.scene.data["objects"] = [dict(row, id="o5", label="沙发", x=4.),
                                      dict(row, id="o7", label="沙发", x=2.5),
                                      dict(row, id="o15", label="椅子", x=2.)]
        self.a = Agent(self.s, Mock(error=None, turn=Mock(side_effect=AssertionError("不应猜编号"))))
        self.a.navigate = Mock(return_value=dict(ok=True, summary="到达并停稳"))

    def send(self, text):
        self.assertTrue(self.a.submit(text))
        self.a.thread.join(3)
        self.assertFalse(self.a.thread.is_alive())
        self.a.model.turn.assert_not_called()
        return self.a.history[-1]["content"]

    def ask(self):
        answer = self.send("走到沙发旁边")
        self.assertIn("要去哪个", answer)
        self.assertLess(answer.index("o5"), answer.index("o7"))

    def test_explicit_id(self):
        self.scene.data["objects"][1]["labels"] = ["椅子"]  # 旧画面里的别名不能代替当前名称
        for text in ("去沙发 o7 旁边", "去o7旁边", "沙发o7", "o7沙发", "去沙发（O7）旁边"):
            self.send(text)
            self.a.navigate.assert_called_once_with("o7", respond=False)
            self.a.navigate.reset_mock()
        for text in ("去沙发 o15 旁边", "去沙发o77", "椅子o7"):
            self.assertIn("核对", self.send(text))
        self.a.navigate.assert_not_called()

    def test_resolve_once(self):
        for word, key in (("o7","o7"), ("第二个","o7"), ("第1个","o5"), ("近的那个","o7"),
                          ("远的那个","o5"), ("去沙发 o7 旁边","o7")):
            self.ask()
            self.send(word)
            self.send("o7")
            self.a.navigate.assert_called_once_with(key, respond=False)
            self.a.navigate.reset_mock()

    def test_unlisted_changed_and_read_only(self):
        for word in ("o15", "第三个", "o7 是什么", "沙发有几个"):
            self.ask()
            reply = self.send(word)
            if word == "o7 是什么":
                self.assertIn("沙发", reply)
            if word == "沙发有几个":
                self.assertIn("2", reply)
            self.send("第二个")
        self.ask()
        self.scene.data["revision"] += 1
        self.assertIn("更新", self.send("o7"))
        self.a.navigate.assert_not_called()

    def test_stop_or_reset_discards_answer(self):
        self.ask()
        self.a.forget()
        self.send("o7")
        self.ask()
        self.r.halt.set()
        self.send("近的那个")
        self.a.navigate.assert_not_called()

    def test_ambiguity_and_changed_location(self):
        self.ask()
        self.scene.data["objects"][0]["x"] = 2.5
        self.assertIn("唯一", self.send("近的那个"))
        self.ask()
        self.r.status["map_revision"] += 1
        self.assertIn("定位", self.send("o7"))
        self.a.navigate.assert_not_called()

    def test_reject_actual_approval(self):
        self.h.policy.update(confirm="task", approval_timeout=3)
        self.r.simulated = False
        del self.a.navigate
        self.ask()
        self.assertTrue(self.a.submit("第二个"))
        until = time.monotonic() + 2
        while not self.h.approval and self.a.thread.is_alive() and time.monotonic() < until:
            self.a.thread.join(.01)
        self.assertTrue(self.h.approval, self.a.history)
        self.r.goto.assert_not_called()
        self.assertTrue(self.h.approve(self.h.approval["id"], False, "once"))
        self.a.thread.join(3)
        self.assertFalse(self.a.thread.is_alive())
        self.r.goto.assert_not_called()

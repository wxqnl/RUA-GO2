"""方向取自本轮原话。只记录模拟执行器和确认框，不使用网络。"""
import unittest
from unittest.mock import Mock

from rua.tests import test_controls


class WalkDirection(unittest.TestCase):
    def setUp(self):
        test_controls.Controls.setUp(self)
        self.h.confirm = Mock()
        self.r.walk = Mock(return_value=dict(reason="done"))
        self.r.goto = Mock()

    def test_unsupported_request_stops_before_planning(self):
        for text in ("往后退0.6米", "往后", "后退", "倒退", "退一点", "退回来一点", "先后退再左转",
                     "往 后 退 半 米", "先左转再向后走一步", "倒着走", "往左边走一点", "向右横移",
                     "向左0.2米", "朝右侧挪两步"):
            with self.subTest(text=text):
                self.assertTrue(self.a.submit(text))
                self.a.thread.join(2)
                self.assertFalse(self.a.thread.is_alive())
                side = "左边走" in text or "横移" in text or "向左" in text or "右侧" in text
                answer = self.a.history[-1]["content"]
                if side:
                    self.assertIn("不会横着走", answer)
                else:
                    self.assertEqual(answer, "我不会倒着走，可以先转身再往前走，要这样做吗？")
        self.a.model.turn.assert_not_called()
        self.h.confirm.assert_not_called()
        self.r.walk.assert_not_called()
        self.r.goto.assert_not_called()

    def test_reject_model_substitutions_even_without_agent(self):
        self.r.status["posture"] = "sitting"
        for text in ("往后退0.6米", "退一点", "先后退再左转", "往左边走一点", "往右平移半米"):
            self.s.begin(text)
            for name, args in (("walk", dict(meters=.6)), ("walk", dict(degrees=45)),
                               ("go_to", dict(x=1., y=0.)), ("explore", {})):
                with self.subTest(text=text, name=name, args=args):
                    self.assertFalse(self.h.invoke(self.s, name, args)["ok"])
        self.r.gesture.assert_not_called()
        self.h.confirm.assert_not_called()
        self.r.walk.assert_not_called()
        self.r.goto.assert_not_called()

    def test_turn_sign_and_confirmation(self):
        for text, angle in (("左转", 30), ("右转", -30), ("向左", 30), ("向右", -30),
                            ("往左转30度", 30), ("向右边转30度", -30)):
            with self.subTest(text=text):
                self.s.begin(text)
                self.assertFalse(self.h.invoke(self.s, "walk", dict(degrees=-angle))["ok"])
                self.assertFalse(self.h.invoke(self.s, "walk", dict(meters=.6))["ok"])
                self.h.confirm.assert_not_called()
                self.r.walk.assert_not_called()
                self.assertTrue(self.h.invoke(self.s, "walk", dict(degrees=angle))["ok"])
                self.assertEqual(self.h.confirm.call_args.kwargs["detail"],
                                 "向左转 30.0 度" if angle > 0 else "向右转 30.0 度")
                self.r.walk.assert_called_once_with(meters=None, degrees=angle)
                self.h.confirm.reset_mock()
                self.r.walk.reset_mock()

    def test_turn_around_and_forward(self):
        for text in ("往后转", "向后转"):
            self.s.begin(text)
            self.assertFalse(self.h.invoke(self.s, "walk", dict(meters=.6))["ok"])
            self.assertTrue(self.h.invoke(self.s, "walk", dict(degrees=90))["ok"])
        self.s.begin("往前走0.6米")
        self.assertTrue(self.h.invoke(self.s, "walk", dict(meters=.6))["ok"])
        self.assertEqual(self.h.confirm.call_args.kwargs["detail"], "向前 0.60 米")
        self.r.walk.assert_called_with(meters=.6, degrees=None)

    def test_return_by_navigation(self):
        for text in ("退回起点", "回到刚才的地方", "然后退回起点", "去左边走廊", "前往后门"):
            self.s.begin(text)
            self.s.validate("go_to", {"target":"p1"})

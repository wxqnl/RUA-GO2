import tempfile
import unittest
from unittest.mock import Mock, patch

from rua import controls
from rua.agent import Agent
from rua.config import Config
from rua.harness import Harness
from rua.native.robot import Unsupported, AvoidOff
from rua.robot import Robot
from rua.skills import Skills
from rua.tests.controls_eval import CASES


class Controls(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        c = Config(tmp.name)
        c["policy"]["confirm"] = "none"
        r = self.r = Robot()
        r.online = r.simulated = True
        r.status.update(state="idle", motion_enabled=True, manual_enabled=True, sport_enabled=True,
                        control="free", battery_percent=87, posture="standing", map="m", pose={"x":0})
        r.track(dict(x=0., y=0., yaw=0.))
        r.refresh = lambda: r.status
        r.light = Mock(side_effect=lambda x: dict(light=x))
        r.avoid = Mock(side_effect=lambda x: dict(avoid=x))
        def gesture(action):
            posture = {"lie-down":"lying","sit":"sitting"}.get(action,"standing")
            r.status.update(posture=posture)
            return dict(posture=posture,settled=True)
        r.gesture = Mock(side_effect=gesture)
        self.h = Harness(r, c)
        self.h.begin()
        self.s = Skills(self.h, Mock())
        self.a = Agent(self.s, Mock(error=None))

    def invoke(self, text, name, **args):
        self.s.begin(text)
        return self.h.invoke(self.s, name, args)

    def test_cases(self):
        for text, expected in CASES:
            self.assertEqual(controls.sequence(text) or [], expected, text)
        self.assertEqual(controls.grants("摔倒恢复"), [("gesture", {"action":"recover"})])

    def test_no_inferred_grants(self):
        for text in ("趴下吗","不要趴下","在照片上写着趴下","可以演示趴下吗","开灯","去厨房","来个后空翻"):
            self.assertFalse(self.invoke(text,"gesture",action="lie-down")["ok"])
        for text in ("开灯", "不用关闭避障","为了走过去","不要打开避障","如果有必要就关闭避障"):
            self.assertFalse(self.invoke(text,"set_avoidance",on=False)["ok"])
        self.assertFalse(self.invoke("站起来","gesture",action="recover")["ok"])
        self.r.avoid.assert_not_called()
        self.r.gesture.assert_not_called()

    def test_light_during_motion_without_unlock(self):
        self.r.status.update(motion_enabled=False, state="navigating")
        with self.a.lock, self.h.owner:
            self.assertTrue(self.a.submit("把灯打开"))
            self.assertFalse(self.a.submit("坐下"))
        self.r.light.assert_called_once_with(10)
        self.assertFalse(self.r.halt.is_set())
        self.r.light.side_effect = lambda level: dict(light=None)
        self.assertFalse(self.invoke("开灯", "set_light", level=10)["ok"])
        for level in [1.5, True, 11, -1]:
            self.assertFalse(self.invoke("灯光调到1", "set_light", level=level)["ok"])

    def test_real_avoidance_off_always_asks(self):
        self.r.simulated = False
        self.h.task_ok = True
        with patch.object(self.h,"confirm") as confirm:
            self.assertTrue(self.invoke("关闭避障","set_avoidance",on=False)["ok"])
        self.assertTrue(confirm.call_args.kwargs["force"])
        self.r.avoid.side_effect = lambda _: dict(avoid=False)
        self.assertFalse(self.invoke("开启避障","set_avoidance",on=True)["ok"])
        self.assertFalse(self.invoke("关闭避障","set_avoidance",on=0)["ok"])

    def test_auto_rise_preserves_location(self):
        for _ in range(2):
            self.assertTrue(self.invoke("卧下","gesture",action="lie-down")["ok"])
        self.r.gesture.assert_called_once_with("lie-down")
        self.s.walk = Mock(return_value=dict(summary="ok"))
        self.assertTrue(self.invoke("前进","walk",meters=.1)["ok"])
        self.assertEqual(self.r.gesture.call_args.args,("stand-up",))
        self.r.status["posture"]="sitting"
        def lost(action):
            self.r.status.update(posture="standing",located=False)
            return dict(posture="standing",settled=True)
        self.r.gesture.side_effect = lost
        self.assertFalse(self.invoke("前进","walk",meters=.1)["ok"])
        self.s.walk.assert_called_once()

    def test_sequential_and_unsupported(self):
        self.assertTrue(self.a.submit("跳个舞再坐下"))
        self.a.thread.join(3)
        self.assertEqual([v.args[0] for v in self.r.gesture.call_args_list], ["dance-1","sit"])
        self.r.gesture.reset_mock()
        self.r.gesture.side_effect = Unsupported("这台狗不支持这个动作")
        self.assertTrue(self.a.submit("比心再站起来"))
        self.a.thread.join(3)
        self.r.gesture.assert_called_once_with("rise-sit")  # 上个任务结束时仍坐着，起身失败就不能比心
        self.assertIn("不支持",self.h.events.since(0)[-2]["text"])
        self.a.model.turn.assert_not_called()
        self.r.status.update(posture="standing")
        self.r.gesture.reset_mock()
        self.assertTrue(self.a.submit("比心再站起来"))
        self.a.thread.join(3)
        self.r.gesture.assert_called_once_with("heart")

    def test_blocked_avoidance_does_not_reenable(self):
        self.s.walk = Mock(side_effect=AvoidOff(1.,2.,.68))
        result=self.invoke("前进","walk",meters=.2)
        self.assertTrue(result["needs_user"])
        self.assertEqual(result["narrow"]["width"], .68)
        self.r.avoid.assert_not_called()

    def test_status_unknown(self):
        self.r.status.pop("posture")
        self.assertEqual(self.s.robot_status()["summary"].count("未知"),3)

    def test_stop_then_return_to_normal_is_posture_only(self):
        self.a.history.append(dict(role="user", content="去找植物"))
        self.r.halt.set()
        self.r.status.update(posture="sitting",located=False)
        self.assertTrue(self.a.submit("我是说先回到初始状态，不要坐下了"))
        self.a.thread.join(3)
        self.r.gesture.assert_called_once_with("rise-sit")
        self.a.model.turn.assert_not_called()
        self.assertNotIn("植物",str(self.a.history))
        self.assertFalse(controls.grants("不要恢复初始状态"))

    def test_sitting_temporarily_has_no_fix(self):
        self.r.status.update(posture="sitting",located=False)
        def up(action):
            self.r.status.update(posture="standing",located=True)
            return dict(posture="standing",settled=True)
        self.r.gesture.side_effect = up
        self.s.go_to = Mock(return_value=dict(summary="已核对"))
        self.assertTrue(self.invoke("去植物旁边","go_to",target="植物")["ok"])
        self.r.gesture.assert_called_once_with("rise-sit")
        self.s.go_to.assert_called_once()

"""并行预测、模型请求优先级和途中换目标的边界。"""
import threading
import unittest
from unittest.mock import Mock

from rua import controls, dispatch, llm
from rua.agent import Agent
from rua.tests import test_mapview


class Planning(unittest.TestCase):
    setUp = test_mapview.MapTools.setUp

    def test_composite_suggestion_needs_every_leg(self):
        self.scene.data["places"].append(dict(id="p1", name="前台", x=1.,y=1.,yaw=.4))
        rows = dispatch.itinerary(self.s,"请先到书架旁边，再回到前台")
        self.assertEqual([r["id"] for r in rows], ["o1", "p1"])
        for text in ["去书架", "别去书架，再去前台", "去书架，然后去未知地点", "去书架，最后等我"]:
            self.assertFalse(dispatch.itinerary(self.s,text))
        m=Mock(error=None)
        m.inspect.return_value={"agree":False}
        self.assertFalse(Agent(self.s,m).confirm_route(rows))
        self.s.begin("请先到书架旁边，再回到前台")
        m.inspect.return_value={"目的地列表":["书架","前台"]}
        self.assertTrue(Agent(self.s,m).confirm_route(rows))
        m.inspect.return_value={"目的地列表":["前台","书架"]}
        self.assertFalse(Agent(self.s,m).confirm_route(rows))

    def test_predictor_read_only_until_checked(self):
        s = self.s
        s.begin("先去前台，再去书架")
        m = Mock(error=None)
        m.results.return_value=[]
        m.turn.return_value=dict(stop="tool_calls",text="草稿",calls=[dict(name="go_to",args={"target":"o1"})])
        a=Agent(s,m)
        f=dispatch.Forecast(a,[],dict(id="a"),"p1")
        for _ in range(100):
            if f.result: break
            threading.Event().wait(.01)
        self.assertIsNotNone(f.result)
        self.assertIsNone(f.take(s))
        self.r.goto.assert_not_called()
        self.assertFalse(a.history)
        s.arrived="p1"
        self.assertEqual(f.take(s)["text"],"")
        for text in ("先去前台，再看看书架", "先去前台，再问问去不去书架",
                     "先去前台，再去出口，最后去书架", "先去前台，如果有人再去书架"):
            s.request=text
            self.assertIsNone(f.take(s),text)
        s.request="先去前台，再去o11"
        self.assertIsNone(f.take(s))
        s.request="先去前台，再去o1"
        self.assertIsNotNone(f.take(s))
        s.redirected={"key":"p2"}
        self.assertIsNone(f.take(s))
        s.redirected=None
        self.r.halt.set()
        self.assertIsNone(f.take(s))
        self.r.halt.clear()
        self.r.status["map_revision"]=4
        self.assertIsNone(f.take(s))
        self.r.status["map_revision"]=1
        self.scene.data["revision"]=2
        self.assertIsNone(f.take(s))

    def test_retarget_cannot_override_stop_lock_or_real_policy(self):
        s,r=self.s,self.r
        s.begin("去前台")
        s.current_leg=s.version(),"test"
        r.retarget=Mock()
        r.simulated=False
        self.assertFalse(s.change_destination("改去书架旁边"))
        r.simulated=True
        r.status.update(motion_enabled=False)
        self.assertFalse(s.change_destination("改去书架旁边"))
        r.status.update(motion_enabled=True)
        self.assertFalse(s.change_destination("别去书架旁边"))
        s.current_leg=None
        self.assertFalse(s.change_destination("改去书架旁边"))
        r.retarget.assert_not_called()

    def test_manipulation_veto(self):
        m=Mock()
        m.inspect.return_value=dict(intent="请狗移动",manipulation=True)
        self.assertFalse(controls.motion_intent(m,"请求"))
        self.assertEqual(m.inspect.call_args.args[0],[])

    def test_prohibition_does_not_hide_a_status_question(self):
        model = llm.OpenAICompatible(dict(model="qwen", api_key_env="", base_url="http://localhost"))
        model.details = True
        model.inspect = Mock(side_effect=[{"发话方式":"否定","本轮要求":"不执行"},
                                          {"查询设备状态":True}])
        model.turn = Mock(side_effect=AssertionError("只允许查询状态"))
        self.r.status.update(posture="standing")
        a = Agent(self.s, model)
        self.assertTrue(a.submit("别走到书架那里，报一下你的状态"))
        a.thread.join(3)
        self.assertFalse(a.lock.locked())
        self.r.goto.assert_not_called()
        self.assertIn("站", a.history[-1]["content"])
        self.assertEqual([e["name"] for e in self.h.events.queue if e["type"]=="tool_start"], ["robot_status"])


class Priority(unittest.TestCase):
    def test_front_task_goes_first_and_releases_on_exception(self):
        q=llm.Admission()
        self.assertTrue(q.ready(2))
        q.waiting[0]=1
        self.assertFalse(q.ready(1))
        self.assertFalse(q.ready(2))
        q.waiting[0]=0
        with self.assertRaises(ValueError):
            with q.slot(0):
                self.assertEqual(q.live,[1,0,0])
                q.live[2]=4
                self.assertFalse(q.ready(2))
                self.assertTrue(q.ready(1))
                q.live[2]=0
                raise ValueError
        self.assertEqual(q.live,[0]*3)
        self.assertEqual(q.waiting,[0]*3)

import json
import unittest
from unittest.mock import Mock
from rua import controls, dispatch, llm
from rua.agent import Agent
from rua.tests import test_mapview


class Route(unittest.TestCase):
    setUp = test_mapview.MapTools.setUp

    def test_literal_reference_only(self):
        data = self.scene.data
        obj = data["objects"][0]
        obj.update(label="办公椅",aliases=["o5"])
        data.update(aliases={"o5":"o1"})
        for msg in ["别去椅子","去不存在的椅子","去椅子之前先看看","去椅子然后回来","只在这看椅子"]:
            self.assertFalse(dispatch.resolve(self.scene, msg),msg)
        for msg in ["去椅子旁边","去A的椅子（o5）旁边","去o5"]:
            self.assertEqual(dispatch.resolve(self.scene, msg), [obj])

    def test_count_uses_confirmed_and_skips_old_ids(self):
        obj=self.scene.data["objects"][0]
        obj.update(label="显示器",confirmed=True)
        self.scene.data.update(aliases={"o5":"o1"},pending=[
            dict(obj,id="o5",pending=True),dict(obj,id="u1",pending=True),dict(obj,id="u2",invalid=True)])
        self.assertIn("1 台电脑，还有 1 台待核实",dispatch.count(self.scene.data,"A里有几台电脑？"))

    def test_failures_follow_target_across_spots(self):
        a = dispatch.Attempts()
        a.pinned="o49"
        self.assertTrue(a.problem("go_to", {"target":"o7"}, "o7"))
        for n in range(1,3):
            args=dict(spot="a%d"%n)
            self.assertFalse(a.problem("go_to",args,"o49"))
            a.record("go_to",args,"o49",dict(ok=False,summary="站位没有空地"))
        self.assertTrue(a.problem("go_to",dict(spot="a3"),"o49"))
        self.assertTrue(a.problem("walk",dict(meters=.1),None))

    def test_click_failure_current_images_no_substitute(self):
        m=llm.OpenAICompatible(dict(model="qwen",api_key_env="",base_url="http://localhost"))
        a=Agent(self.s,m)
        self.s.begin()
        self.assertTrue(a.correct("o1",dict(ok=False,summary="没有空地")))
        self.assertEqual(self.s.attempts.pinned,"o1")
        self.assertEqual([k["type"] for k in a.history[-1]["content"]],["text","image_url","image_url"])
        rejected=a.step("go_to",dict(target="o2"))
        self.assertFalse(rejected["ok"])
        self.assertTrue(rejected["incomplete"])
        self.assertIn("没有空地", rejected["summary"])
        self.r.goto.assert_not_called()

    def test_stream_does_not_release_half_arguments(self):
        def chunk(args):
            call = dict(id="1",function=dict(name="go_to" if args.startswith("{") else "",arguments=args))
            return b"data: "+json.dumps({"choices":[{"delta":{"tool_calls":[call]}}]}).encode()
        notify=Mock()
        with self.assertRaises(llm.ModelError):
            llm.read_stream([chunk('{"target":')], notify)
        notify.assert_not_called()
        out=llm.read_stream([chunk('{"target":'),chunk('"o1"}'),
                             b'data: {"choices":[{"finish_reason":"length"}]}',b'data: [DONE]'],notify)
        notify.assert_called_once_with("route",{"target":"o1"})
        self.assertEqual(out["finish_reason"],"length")

    def test_space_for_action_only_with_consent(self):
        self.r.status.update(sport_enabled=True,posture="standing")
        self.r.gesture=Mock(side_effect=[ValueError("这里太窄"),dict(posture="standing",settled=True)])
        self.s.begin("跳舞")
        self.assertTrue(self.h.invoke(self.s,"gesture",{"action":"dance-1"})["ok"])
        self.r.goto.assert_called_once()
        self.s.begin("就在这里跳舞")
        self.assertFalse(self.s.space_for_gesture())

    def test_judge_receives_only_user_sentence(self):
        m=Mock()
        m.inspect.return_value=dict(form="祈使句",intent="请求",subject="机器狗",mood="要求")
        self.assertTrue(controls.check_intent(m,"帮忙打个招呼","gesture",dict(action="hello")))
        self.assertFalse(controls.check_intent(m,"不太好走","set_avoidance",dict(on=False)))
        self.assertEqual(m.inspect.call_args.args[0],[])
        m.inspect.assert_called_once()

    def test_explicit_incomplete_is_terminal_not_success(self):
        self.s.begin("去书架旁边")
        self.s.near="o1"
        for args in [dict(completed=False,report="没有站位"),dict(report="无法到达目标旁边")]:
            self.s.attempts.reason="没有站位"
            result=self.h.invoke(self.s,"finish_task",args)
            self.assertFalse(result["ok"])
            self.assertTrue(result["incomplete"])
            self.assertIn("还差",result["summary"])
        self.r.goto.assert_not_called()

    def test_remeasure_requires_current_revision_and_keeps_identity(self):
        from rua.target import revise
        obj=self.scene.data["objects"][0]
        def move(x):
            revise(self.s,obj,[x,2.5,.4],"frame",{},dict(support=100))
        move(3.2)
        self.assertEqual(obj["x"],3.)
        self.r.status.update(map_revision=2)
        move(3.8)
        self.assertEqual(obj["x"],3.)
        self.r.status.update(map_revision=1)
        move(3.8)
        self.assertEqual((obj["x"],obj["id"]),(3.8,"o1"))
        self.assertEqual(obj["live_measurement"]["previous"],[3.,2.5,.4])

    def test_multiple_pictures_can_still_need_verification(self):
        self.scene.data["objects"][0].update(confirmed=False,views=4,reason="遮挡")
        self.s.begin("找书架")
        result = self.s.find_object("书架")
        self.assertIn("待核实",result["summary"])
        self.assertTrue(result["objects"][0]["pending"])
        self.assertFalse(result["objects"][0]["certain"])
        state = self.s.get_state()["scene"]
        self.assertEqual(state["object_count"],0)
        self.assertIn("书架",str(state["pending"]))

    def test_above_below_and_in_view(self):
        from rua.target import outside_height
        obj=self.scene.data["objects"][0]
        packet = dict(camera=dict(w=1280,h=720))
        for height,expected in [(2.,True),(-1.,True),(.34,False)]:
            obj.update(z=height)
            self.assertEqual(outside_height(self.scene,obj,(2.2,2.5,0),packet),expected)
        obj.update(z=3.)
        self.assertFalse(outside_height(self.scene,obj,(2.2,2.5,3.14),packet))

    def test_repeated_nearby_request_does_not_move(self):
        obj=self.scene.data["objects"][0]
        obj.update(z=2.,views=4)
        self.scene.data["objects"].append(dict(obj,id="o99",x=4.5))
        self.r.track(dict(x=2.1,y=2.5,yaw=0.))
        self.r.settle=Mock(return_value=True)
        self.r.photo.return_value["camera"].update(w=1280,h=720)
        agent=Agent(self.s,Mock(error=None))
        self.assertTrue(agent.submit("去书架旁边"))
        agent.thread.join(4)
        self.assertIn("按地图位置到达",self.h.events.since(0)[-2]["text"])
        self.s.sees.assert_not_called()
        self.r.goto.assert_not_called()
        agent.model.turn.assert_not_called()
        obj.update(z=.4)
        self.r.track(dict(x=2.1, y=2.5, yaw=0.))
        self.assertTrue(agent.submit("去书架旁边"))
        agent.thread.join(4)
        self.assertIn("照片里没认出它，按地图位置到达",self.h.events.since(0)[-2]["text"])
        self.assertEqual(self.s.vision.detect.call_count, 2)
        self.s.vision.inspect.assert_not_called()
        agent.model.turn.assert_not_called()
        self.r.goto.assert_not_called()

    def test_avoidance_direction_from_user_alone(self):
        m=Mock()
        m.inspect.return_value={"command":"打开"}
        self.assertIs(controls.avoidance_request(m,"请启用避障功能"),True)
        self.assertIsNone(controls.avoidance_request(m,"想办法进去"))
        m.inspect.assert_called_once()

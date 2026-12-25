"""存图点击不触发模型决策、图库写入或不同目标间的替换。"""
import copy
import unittest
from unittest.mock import Mock

from rua.agent import Agent
from rua import target
from rua.tests import test_mapview


class Click(unittest.TestCase):
    setUp = test_mapview.MapTools.setUp
    def call(self, tool, **args):
        return self.h.invoke(self.s, tool, args)

    def test_room_grant_follows_continuation_only(self):
        self.s.begin("这里是办公室。先看看这间房")
        self.s.begin("继续把没看完的地方看完")
        self.assertFalse(self.call("name_room", room="r1", name="实验室")["ok"])
        self.assertTrue(self.call("name_room", room="r1", name="办公室")["ok"])
        self.s.begin("现在在哪里")
        self.s.begin("继续")
        self.assertFalse(self.call("name_room", room="r1", name="办公室")["ok"])

    def test_id_not_a_label_or_a_room_query(self):
        data = self.scene.data
        data["objects"][0].update(id="o16", label="盆栽", views=8)
        data["objects"].extend(dict(data["objects"][0], id="o%d" % i, label="o16") for i in range(265, 281))
        before = copy.deepcopy(data["objects"])
        result = self.call("find_object", query="o16", room="办公室")
        self.assertEqual([o["id"] for o in result["objects"]], ["o16"])
        self.assertEqual(result["objects"][0]["room"], "A")
        self.assertEqual(self.s.find_object("盆栽（O16）")["objects"][0]["id"], "o16")
        self.assertFalse(self.call("find_object", query="O998")["ok"])
        self.assertFalse(self.call("find_object", query="o265")["ok"])
        self.assertEqual(before, data["objects"])
        self.s.vision.detect.assert_not_called()

    def test_missing_name_reads_four_or_fewer_does_not_write(self):
        self.scene.frames.extend(dict(self.scene.frames[0], x=i, image=str(i)) for i in range(2, 32))
        before = copy.deepcopy(self.scene.data)
        self.s.vision.detect.return_value = []
        for i in range(2):
            result = self.call("find_object", query="橙色行李箱")
            self.assertFalse(result["ok"])
            self.assertIn("没找到", result["summary"])
        self.assertEqual(self.s.vision.detect.call_count, 4)
        self.assertEqual(before, self.scene.data)

    def test_single_id_no_decision_no_gallery(self):
        self.scene.data["objects"][0].update(views=3)
        self.r.photo.return_value["camera"].update(w=1280, h=720)
        self.r.settle = Mock(return_value=True)
        def go(x, y, yaw, **_):
            self.r.track(dict(x=x, y=y, yaw=yaw))
            return dict(stopped=True, pose=self.r.pose, error_m=0.)
        self.r.goto.side_effect = go
        self.s.vision.detect.return_value = [dict(label="书架", box=[300, 10, 950, 700])]
        agent = Agent(self.s, Mock(error=None))
        body = dict(kind="object", id="o1", scene=self.scene.data["id"], revision=1)
        with self.assertRaises(ValueError):
            agent.submit("", dict(body, revision=0))
        self.assertTrue(agent.submit("", body))
        self.assertFalse(agent.submit("", body))
        agent.thread.join(5)
        agent.model.turn.assert_not_called()
        self.r.goto.assert_called_once()
        self.assertEqual(self.s.arrived, "o1")
        self.assertEqual(self.s.proofs["o1"]["phase"], "arrival")
        self.assertEqual(self.h.events.since(0)[-2]["type"], "say")
        self.assertTrue(all(c.args[0].parent == self.h.events.run for c in self.s.vision.detect.call_args_list))
        self.r.status["motion_enabled"] = False
        self.assertTrue(agent.submit("", body))
        agent.thread.join(3)
        self.r.goto.assert_called_once()
        self.assertIn("运动锁", self.h.events.since(0)[-2]["text"])

    def test_explicit_device_evidence_and_neighbour(self):
        data = dict(objects=[dict(id="o1", label="电脑", views=7, certain=True),
                             dict(id="o2", label="电脑", views=2, certain=True,
                                  evidence=[dict(raw_boxes=[dict(label="笔记本电脑")])])])
        self.assertEqual(target.lookup(data, "笔记本电脑")[0]["id"], "o2")
        data["objects"][1].pop("evidence")
        data["observations"] = [dict(owner="o2", label="笔记本电脑")]
        self.assertEqual(target.lookup(data, "笔记本电脑")[0]["id"], "o2")
        self.assertFalse(target.compatible("显示器", "笔记本电脑"))
        self.assertFalse(target.compatible("电脑", "笔记本电脑"))
        self.assertFalse(target.aligned([20, 5, 100, 40], (.75, .2, 2.), dict(w=640, h=360)))
        self.assertTrue(target.aligned([400, 5, 550, 110], (.75, .2, 2.), dict(w=640, h=360)))

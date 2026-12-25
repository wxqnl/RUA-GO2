"""控制台上的重新开始：新对话、狗回起点、清空地图、换回旧地图。用轻量模拟狗和离线脚本。"""
import http.client
import json
import math
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from rua.agent import Agent
from rua.config import Config
from rua.console import Console
from rua.harness import Harness
from rua.link import LinkError
from rua.llm import ScriptModel
from rua.robot import Robot
from rua.scene import Scene
from rua.skills import Skills
from rua.tests.inside import Inside
from rua.tests.test_extend import seen


class Reset(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = home.name

    def serve(self, robot, sim=True):
        self.robot, self.harness = robot, Harness(robot, robot.config)
        model = ScriptModel()
        self.agent = Agent(Skills(self.harness, model), model)
        self.server = Console(self.agent, sim, 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        return self.agent.skills

    def request(self, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=30)
        try:
            conn.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body),
                         {"X-RUA": self.server.token})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def scan(self, skills, label):
        """不经过大模型，直接建一张小图。"""
        self.harness.begin()
        skills.start_scan(label)
        time.sleep(1.5)
        skills.finish_scan()
        self.assertTrue(self.robot.located)

    def test_simulation_starts_over_and_finds_the_old_map(self):
        robot = Inside(self.home)
        self.addCleanup(robot.close)
        skills = self.serve(robot.start())
        self.assertEqual(self.request("/api/scenes")[1], [])

        # 建图前先走开一点，地图原点就不在起点上了，回起点后的定位要自己换算
        self.harness.begin()
        time.sleep(.6)                                                   # 等里程计
        robot.walk(meters=.6)
        self.scan(skills, "第一张")
        first = skills.scene.data
        robot.goto(.8, 0., 1.)
        self.agent.history.append({"role": "user", "content": "旧话"})
        self.harness.events.emit("say", text="旧话")
        skills.goal, skills.asked = {"target": [0, 0]}, "A"

        status, reply = self.request("/api/reset", {"what": "home"})
        self.assertEqual(status, 200, reply)
        self.assertLess(math.hypot(robot.dog.x, robot.dog.y), .05)
        self.assertTrue(robot.located)
        self.assertLess(math.dist(robot.pose[:2], seen(robot)[:2]), .05)
        self.assertLess(abs(robot.pose[0] + .6), .1)
        self.assertEqual(skills.scene.data["id"], first["id"])
        self.assertLess(math.dist(skills.scene.data["pose"][:2], robot.pose[:2]), .05)
        self.assertEqual(self.agent.history, [])
        self.assertIsNone(skills.goal)
        self.assertIsNone(skills.answering)
        self.assertEqual([e["type"] for e in self.harness.events.queue], ["cleared"])

        robot.goto(.8, 0., 1.)
        self.assertEqual(self.request("/api/reset", {"what": "all"})[0], 200)
        self.assertIsNone(self.request("/api/state")[1]["scene"])
        self.assertIsNone(Scene.latest(robot.config))                    # 重启也不会又冒出来
        self.assertFalse(robot.refresh()["located"])
        self.assertLess(math.hypot(robot.dog.x, robot.dog.y), .05)
        shelf = self.request("/api/scenes")[1]
        self.assertEqual([(s["id"], s["label"]) for s in shelf], [(first["id"], "第一张")])

        self.scan(skills, "第二张")
        second = skills.scene.data["id"]
        self.assertEqual(self.request("/api/reset", {"what": "scene", "id": "../" + first["id"]})[0], 409)
        self.assertEqual(skills.scene.data["id"], second)
        self.assertEqual(self.request("/api/reset", {"what": "scene", "id": first["id"]})[0], 200)
        self.assertEqual(Scene.latest(robot.config).data["id"], first["id"])
        self.assertEqual(robot.status["map"], first["map"])
        self.assertTrue(robot.located)
        self.assertEqual([s["id"] for s in self.request("/api/scenes")[1]], [second])

    def test_unsaved_scan_is_dropped(self):
        robot = Inside(self.home)
        self.addCleanup(robot.close)
        skills = self.serve(robot.start())
        self.harness.begin()
        skills.start_scan("没存的")
        self.assertEqual(self.request("/api/reset", {"what": "all"})[0], 200)
        self.assertIsNone(skills.recorder)
        self.assertFalse(robot.scanning)
        self.assertEqual(robot.listeners, [])
        self.assertEqual(robot.refresh()["state"], "idle")
        self.assertEqual(self.request("/api/scenes")[1], [])
        self.scan(skills, "接着能建图")

    def real(self):
        robot = Robot()
        robot.config, robot.online, robot.name = Config(self.home), True, "真狗"
        robot.forget, robot.sim_home = Mock(), Mock()
        return robot

    def test_real_dog_is_never_carried(self):
        robot = self.real()
        old = Scene.create(robot.config, "旧场地")
        old.data["map"] = "map-a.pcd"
        old.save()
        skills = self.serve(robot, sim=False)
        self.assertEqual(skills.scene.data["id"], old.data["id"])
        status, reply = self.request("/api/reset", {"what": "home"})
        self.assertEqual(status, 409)
        self.assertIn("遥控器", reply["error"])
        status, reply = self.request("/api/reset", {"what": "all"})
        self.assertEqual(status, 200)
        self.assertIn("狗没有动", reply["text"])
        self.assertIsNone(skills.scene)
        status, reply = self.request("/api/reset", {"what": "scene", "id": old.data["id"]})
        self.assertEqual(status, 200)
        self.assertIn("重新定位", reply["text"])
        self.assertEqual(skills.scene.data["id"], old.data["id"])
        self.assertEqual(robot.forget.call_count, 2)
        robot.sim_home.assert_not_called()

    def test_failure_keeps_everything(self):
        robot = self.real()
        old = Scene.create(robot.config, "旧场地")
        old.data["map"] = "map-a.pcd"
        old.save()
        skills = self.serve(robot, sim=False)
        self.agent.history.append({"role": "user", "content": "旧话"})
        robot.forget.side_effect = LinkError("和狗的连接中断")
        self.assertEqual(self.request("/api/reset", {"what": "all"}), (409, {"error": "和狗的连接中断"}))
        self.assertEqual(skills.scene.data["id"], old.data["id"])
        self.assertEqual(len(self.agent.history), 1)
        self.assertFalse(self.agent.lock.locked())

    def test_refused_while_working_and_bad_requests(self):
        skills = self.serve(self.real(), sim=False)
        with patch.object(skills, "restart") as restart:
            with self.agent.lock:
                status, reply = self.request("/api/reset", {"what": "all"})
                self.assertEqual(status, 409)
                self.assertEqual("正在执行，请先停止", reply["error"])
                self.assertEqual(self.request("/api/reset", {"what": "chat"})[0], 409)
            restart.assert_not_called()
        for body in ({}, {"what": "everything"}, {"what": "scene"}, {"what": "all", "id": "x"}):
            self.assertEqual(self.request("/api/reset", body)[0], 400)
        self.assertEqual(self.request("/api/reset", {"what": "chat"})[0], 200)


if __name__ == "__main__":
    unittest.main()

"""本机原生模拟驱动上的全流程。ScriptModel 只凭颜色找屏幕，是视觉替身，真值只用于断言。"""
import http.client
import gzip
import json
import math
import os
import tempfile
import threading
import time
import unittest

from rua.agent import Agent
from rua.config import Config, HOME
from rua.console import Console
from rua.geometry import bearing, wrap
from rua.harness import Harness
from rua.__main__ import make_robot
from rua.llm import ScriptModel
from rua.scene import Scene
from rua.sim.room import LAPTOP
from rua.skills import Skills


class SimTest(unittest.TestCase):
    def request(self, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        try:
            conn.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body),
                         {"X-RUA": self.server.token} if headers is None else headers)
            response = conn.getresponse()
            value = response.readline() if path.startswith("/api/events") else response.read()
            return response.status, value
        finally:
            conn.close()

    def message(self, text, approval=False):
        before = self.h.events.seq
        self.assertEqual(self.request("/api/message", {"text": text})[0], 200)
        if approval:
            deadline = time.monotonic() + 10
            while self.agent.lock.locked() and time.monotonic() < deadline and not self.h.approval:
                time.sleep(.05)
            request = self.h.approval
            self.assertIsNotNone(request, self.h.events.since(before, 0)[-3:])
            self.assertTrue(request["path"])
            self.assertEqual(self.request("/api/message", {"text": "查看状态"})[0], 409)
            self.assertEqual(self.request("/api/approve", dict(id=request["id"], ok=True, scope="task"))[0], 200)
        self.agent.thread.join(240 if os.getenv("RUA_TEST_VGGT") else 120)
        self.assertFalse(self.agent.thread.is_alive())
        events = self.h.events.since(before, 0)
        self.assertFalse([e for e in events if e["type"] == "error"], events[-4:])
        return [e for e in events if e["type"] == "tool_end"]

    def test_http_stop_during_native_turn(self):
        with tempfile.TemporaryDirectory() as home:
            cfg = Config(home)
            cfg["robot"]["motion"] = True
            robot = make_robot(cfg, True).start()
            try:
                robot.refresh()
                self.h = Harness(robot, cfg)
                model = ScriptModel()
                self.agent = Agent(Skills(self.h, model), model)
                with Console(self.agent, True, 0) as self.server:
                    threading.Thread(target=self.server.serve_forever, daemon=True).start()
                    try:
                        self.assertEqual(self.request("/api/message", {"text": "左转120度"})[0], 200)
                        deadline = time.monotonic() + 5
                        while not self.h.approval and time.monotonic() < deadline:
                            time.sleep(.05)
                        self.assertIsNotNone(self.h.approval)
                        approval = dict(id=self.h.approval["id"], ok=True, scope="once")
                        self.assertEqual(self.request("/api/approve", approval)[0], 200)
                        time.sleep(1.2)
                        self.assertTrue(self.agent.lock.locked())
                        self.assertEqual(self.request("/api/stop", {})[0], 200)
                        self.agent.thread.join(3)
                        self.assertFalse(self.agent.thread.is_alive())
                        end = next(e for e in self.h.events.queue if e["type"] == "tool_end")
                        self.assertFalse(end["ok"])
                        self.assertIn("停止", end["summary"])
                        self.assertEqual(robot.refresh()["state"], "idle")
                    finally:
                        self.server.shutdown()
            finally:
                robot.close()

    def test_scan_reconstruct_and_arrive(self):
        self.scan_and_arrive(legacy=True)

    def test_scan_index_and_arrive(self):
        self.scan_and_arrive(legacy=False)

    def scan_and_arrive(self, legacy):
        with tempfile.TemporaryDirectory() as home:
            cfg = Config(home)
            if legacy:
                cfg["vggt"]["enabled"] = True
            cfg["robot"].update(motion=True, speed=.4)
            real = legacy and bool(os.getenv("RUA_TEST_VGGT"))
            if real:
                cfg["vggt"].update(python=str(HOME / "venv/bin/python"), source=str(HOME / "vggt"))
            robot = make_robot(cfg, True)
            robot.start()
            self.h = Harness(robot, cfg)
            model = ScriptModel()
            skills = Skills(self.h, model)
            self.agent = Agent(skills, model)
            with Console(self.agent, True, 0) as self.server:
                threading.Thread(target=self.server.serve_forever, daemon=True).start()
                try:
                    # 驱动 ready 只表示已连接，等第一份完整的状态包再核对字段。
                    initial = robot.refresh()
                    self.assertEqual(self.request("/api/state", headers={"Host": "outside.test"})[0], 403)
                    self.assertEqual(self.request("/api/stop", {}, headers={})[0], 403)
                    self.assertEqual(self.request("/web/../link.py")[0], 404)
                    self.assertEqual(self.request("/api/floorplan")[0], 404)
                    state = json.loads(self.request("/api/state")[1])
                    self.assertTrue(state["sim"])
                    self.assertEqual(state["robot"]["motion_reason"], initial["motion_reason"])
                    self.assertTrue(self.request("/api/events?since=0")[1].startswith(b"data: "))
                    self.message("开始建图，我带你走一遍")
                    self.assertNotEqual(robot.refresh()["control"], "taken")
                    self.assertEqual(self.request("/api/sim/walk", {})[0], 200)
                    walker = self.server.walker
                    walker.join(100)
                    self.assertFalse(walker.is_alive())
                    self.assertTrue(json.loads(self.request("/api/live")[1])["points"])
                    saved = self.message("走完了，保存并重建" if legacy else "走完了，保存地图")
                    scene = Scene.latest(cfg)
                    self.assertGreater(len(scene.frames), 10)
                    self.assertGreater(len(scene.data["trail"]), len(scene.frames))
                    self.assertFalse(any("depth" in f for f in scene.frames))
                    if not legacy:
                        self.assertEqual(len(saved), 1)
                        self.assertTrue(saved[0]["ok"], saved)
                        calls = [s["name"] for s in self.h.events.queue if s["type"] == "tool_start"]
                        self.assertIn("finish_scan", calls)
                        self.assertNotIn("reconstruct", calls)
                        self.assertIsNone(scene.data["recon"])
                        self.assertFalse(scene.data.get("generation"))
                        self.assertTrue(scene.data["observations"])
                        self.assertEqual(scene.data["index_status"]["missed"], 0)
                    else:
                        self.assertEqual(scene.data["recon"]["method"], "vggt" if real else "lidar")
                    if legacy and not real:
                        self.assertIn("fallback", scene.data["recon"])
                    self.assertEqual(self.request("/api/floorplan")[0], 200)
                    self.assertEqual(self.request("/api/camera.jpg")[0], 200)
                    if legacy and not real:                             # 没有融合表面时给点云，有了就给网格和贴图
                        self.assertTrue(0 < len(json.loads(self.request("/api/cloud")[1])["points"]) <= 60000)
                        self.assertFalse(json.loads(self.request("/api/cloud")[1])["mesh"])
                        self.assertEqual(self.request("/api/mesh.bin")[0], 400)
                        (scene.reconstruction / "mesh.bin.gz").write_bytes(gzip.compress(b"RUA1"))
                        (scene.reconstruction / "mesh.webp").write_bytes(b"RIFF")
                    if legacy:
                        self.assertTrue(json.loads(self.request("/api/cloud")[1])["mesh"])
                        self.assertTrue(gzip.decompress(self.request("/api/mesh.bin")[1]).startswith(b"RUA1"))
                        self.assertEqual(self.request("/api/mesh.webp")[1][:4], b"RIFF")
                    self.assertEqual(scene.data["places"][0]["name"], "起点")
                    self.assertLess(math.dist(robot.pose[:2], (-4., .9)), .22)
                    obj = scene.data["objects"][0]
                    view = json.loads(self.request("/api/state")[1])["scene"]["objects"][0]
                    self.assertAlmostEqual(view["height_m"], obj["z"] - scene.floor.floor_z, places=3)
                    error = math.dist((obj["x"], obj["y"]), LAPTOP)
                    self.assertLessEqual(error, .3)
                    self.assertTrue(obj["certain"], obj)
                    # 明确要求走 ScriptModel 的四步流程，避免可信物体的直达分支。
                    steps = self.message("先查找并在远处核对，再帮我到笔记本电脑旁边", approval=True)
                    self.assertEqual(len(steps), 4, steps)
                    for step in steps[:3]:
                        self.assertEqual(self.request("/api/image/" + step["images"][0] + ".jpg")[0], 200)
                    self.assertIn("已从照片核对目标", steps[1]["summary"])
                    self.assertIn("照片里没认出它，按地图位置到达", steps[2]["summary"])
                    self.assertIn("位置误差", steps[2]["summary"])
                    self.assertIn("已核对完成", steps[3]["summary"])
                    self.assertIn("按地图位置到达", steps[3]["summary"])
                    self.assertFalse(steps[3]["images"])
                    self.assertIn(robot.refresh()["state"], ("idle", "completed"))
                    pose = robot.pose
                    distance = math.dist(pose[:2], LAPTOP)
                    heading = abs(wrap(pose[2] - bearing(pose, LAPTOP)))
                    self.assertLess(distance, 1.)
                    self.assertLess(heading, math.radians(20))
                    print("模拟验收", scene.data["recon"], "定位误差 %.3f m，距离 %.3f m，朝向误差 %.1f°" %
                          (error, distance, math.degrees(heading)), flush=True)
                finally:
                    self.server.shutdown()
                    robot.close()

            # 重启后只能读到上次的场景，不能把旧位姿当成当前定位。
            cfg["robot"]["motion"] = False
            robot = make_robot(cfg, True).start()
            try:
                self.assertFalse(robot.refresh()["motion_enabled"])
                self.assertFalse(robot.located)
                harness = Harness(robot, cfg)
                agent = Agent(Skills(harness, model), model)
                self.assertEqual(agent.skills.scene.data["id"], scene.data["id"])
                with Console(agent, True, 0) as console:
                    self.assertIn("运动开关", console.state()["robot"]["motion_reason"])
                self.assertTrue(agent.submit("定位到起点"))
                deadline = time.monotonic() + 5
                while not harness.approval and time.monotonic() < deadline:
                    time.sleep(.05)
                self.assertIsNotNone(harness.approval)
                self.assertIn("朝向", harness.approval["detail"])
                self.assertTrue(harness.approve(harness.approval["id"], True, "once"))
                agent.thread.join(15)
                self.assertFalse(agent.thread.is_alive())
                self.assertTrue(robot.located, list(harness.events.queue)[-3:])
                self.assertEqual(robot.status["map"], scene.data["map"])
            finally:
                robot.close()

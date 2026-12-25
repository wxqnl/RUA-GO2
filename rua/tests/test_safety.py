"""不向外部设备发请求。用可注入故障的内存网关检查运动边界。"""
import contextlib
import json
import math
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from rua.config import Config
from rua.harness import Harness, given
from rua.link import LinkError
from rua.llm import ScriptModel
from rua.robot import Interrupted
from rua.app_robot import AppRobot
from rua.scene import Scene
from rua.skills import TEXT, Skills


class Gateway:
    online = True
    lease_lost = drive_lease = None
    disconnects = 0

    def __init__(self):
        self.robot = {"name": "测试"}
        self.listeners = []
        self.state = dict(state="idle", motion_enabled=True, battery_percent=80, pose=dict(x=1., y=0., yaw=0.),
                          map="map-a", map_revision="r0", control="free", manual_enabled=True, sport_enabled=True)
        self.sent = []
        self.home = dict(x=0., y=0., yaw=0.)
        self.moving = threading.Event()
        self.paused = threading.Event()
        self.lock = threading.Lock()

    @contextlib.contextmanager
    def control(self):
        with self.lock:
            self.state["control"] = "mine"
            try:
                yield
            finally:
                self.state["control"] = "free"

    def get(self, path, timeout=1):
        if path == "status":
            return self.state.copy()
        if path.startswith("mission/"):
            return dict(home=self.home, revision=self.state["map_revision"])
        raise AssertionError(path)

    def post(self, path, body=None, timeout=1):
        self.sent.append(path)
        if path == "map-save":
            return {"map": "map-a"}
        if path == "home":
            self.home = {k: body[k] for k in ("x", "y", "yaw")}
            self.state["map_revision"] += "1"
            return {"revision": self.state["map_revision"]}
        if path == "goto":
            self.state["state"] = "navigating"
            self.moving.set()
        if path == "pause":
            self.paused.set()
        if path in ("sport", "sport-finished"):
            self.state["sport_pending"] = path == "sport"
        if path == "plan":
            raise LinkError("不可达", 409)
        return {}


class Safety(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = Config(tmp.name)
        self.link = Gateway()
        self.robot = AppRobot(self.link)
        self.robot.refresh()
        self.h = Harness(self.robot, self.cfg)
        self.h.begin()
        self.skills = Skills(self.h, ScriptModel())
        self.skills.begin("打招呼")

    def invoke(self, name, **args):
        return self.h.invoke(self.skills, name, args)

    def test_new_scan_over_a_working_map_asks_and_checks_again(self):
        self.skills.scene = Mock(data=dict(map="map-a"))
        self.robot.start_map = Mock()
        with patch.object(type(self.robot), "located", True, create=True):
            with patch.object(self.h, "confirm", side_effect=Interrupted("操作者拒绝了本次请求")):
                self.assertFalse(self.invoke("start_scan")["ok"])

            def changed(*args, **kwargs):
                self.link.state["state"] = "stop-unconfirmed"
            with patch.object(self.h, "confirm", side_effect=changed) as confirm:
                self.assertTrue(self.invoke("start_scan")["stop_unconfirmed"])
                confirm.assert_called_once()
        self.robot.start_map.assert_not_called()

    def test_state_updates_do_not_evict_history_or_reorder_replay(self):
        events = self.h.events
        events.emit("user", text="开始建图")
        for n in range(5000):
            events.emit("state", state={"pose": [n/1000, 0, 0]})
        events.emit("say", text="建图完成")
        self.assertEqual(len(events.queue), 2)
        replay = events.since(0, 0)
        self.assertEqual([e["type"] for e in replay], ["user", "state", "say"])
        self.assertEqual([e["seq"] for e in replay], [1, 5001, 5002])
        self.assertEqual(replay[1]["state"]["pose"][0], 4.999)
        self.assertEqual(events.since(5001, 0), replay[-1:])
        self.assertFalse(events.since(5002, 0))
        events.emit("state", state={"pose": [0, 0, 0]})
        self.assertEqual([e["seq"] for e in events.since(1, 0)], [5002, 5003])
        self.assertEqual(len((events.run / "events.jsonl").read_text().splitlines()), 2)

    def test_reject_invalid_arguments(self):
        for args in [dict(meters=True), dict(degrees=121), dict(meters=1.51), dict(degrees=float("nan")),
                     dict(meters=1, degrees=30), {}, dict(speed=10)]:
            self.assertFalse(self.invoke("walk", **args)["ok"])
        self.assertFalse(self.invoke("go_to", target="位置", x=.1)["ok"])
        self.assertFalse(self.invoke("gesture", action="jump")["ok"])
        self.assertFalse(self.invoke("__init__")["ok"])
        self.assertEqual(self.link.sent, [])

    def test_blank_optional_arguments_count_as_absent(self):
        """能力说明写着“留空”，模型就会真的传空文字，不该因此失败。"""
        schema = dict(properties=dict(query=TEXT, room=TEXT, spots=dict(type="array", items=TEXT)), required=["query"])
        self.assertEqual(given(schema, dict(query="", room=" ", spots=[])), dict(query=""))
        self.assertEqual(given(schema, dict(query="椅子", room=None, other="")), dict(query="椅子", other=""))
        self.assertIn("目标", self.invoke("go_to", target="", spot="")["summary"])
        self.assertEqual(self.link.sent, [])

    def test_lock_battery_control_and_budget(self):
        for field, value, reason in [("motion_enabled", False, "运动锁"), ("battery_percent", None, "电量"),
                                     ("battery_percent", 3, "电量"), ("control", "taken", "占用")]:
            with patch.dict(self.link.state, {field: value}):
                self.assertIn(reason, self.invoke("walk", meters=.2)["summary"])
        self.h.moves = self.h.policy["max_moves_per_task"]
        self.assertIn("次数", self.invoke("walk", meters=.2)["summary"])
        self.assertEqual(self.link.sent, [])

    def test_confirmation_timeout(self):
        self.h.policy["approval_timeout"] = .01
        self.assertIn("超时", self.invoke("gesture", action="hello")["summary"])
        self.assertFalse(self.h.approve("旧编号", True, "task"))
        self.assertFalse(self.link.sent)

    def respond(self, action, answers):
        values = []
        thread = threading.Thread(target=lambda: values.append(action()), daemon=True)
        thread.start()
        previous = None
        for ok, scope in answers:
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                req = self.h.approval
                if req and req["id"] != previous:
                    break
                time.sleep(.005)
            self.assertIsNotNone(req)
            previous = req["id"]
            self.assertTrue(self.h.approve(previous, ok, scope))
        thread.join(2)
        self.assertFalse(thread.is_alive())
        return values[0]

    def test_rejection(self):
        result = self.respond(lambda: self.invoke("gesture", action="hello"), [(False, "once")])
        self.assertFalse(result["ok"])
        self.assertEqual(self.link.sent, [])

    def test_localize_requires_known_place_and_fresh_confirmation(self):
        scene = Scene.create(self.cfg, "测试")
        scene.floor = Mock()
        scene.data.update(map="map-a", revision="r0")
        scene.place("起点", (1., 0., 0.))
        self.skills.scene = scene
        self.robot.localize = Mock(return_value=True)
        self.h.task_ok = True
        self.assertFalse(self.invoke("locate", place="未知地点")["ok"])
        self.robot.localize.assert_not_called()
        result = self.respond(lambda: self.invoke("locate", place="起点"), [(True, "once")])
        self.assertTrue(result["ok"], result)
        self.robot.localize.assert_called_once_with("map-a", 1., 0., 0.)

    def test_gesture_needs_second_confirmation(self):
        result = self.respond(lambda: self.invoke("gesture", action="hello"), [(True, "task"), (True, "once")])
        self.assertTrue(result["ok"])
        self.assertEqual(self.link.sent, ["sport", "sport-finished"])
        self.assertTrue(self.h.task_ok)
        self.h.begin()
        self.assertFalse(self.h.task_ok)

    def test_denied_second_confirmation_keeps_gesture_blocked(self):
        result = self.respond(lambda: self.invoke("gesture", action="hello"), [(True, "task"), (False, "once")])
        self.assertFalse(result["ok"])
        self.assertEqual(self.link.sent, ["sport"])
        self.h.begin()
        self.assertIn("站稳", self.invoke("walk", meters=.2)["summary"])
        self.assertTrue(self.respond(lambda: self.invoke("confirm_standing"), [(True, "once")])["ok"])
        self.assertEqual(self.link.sent, ["sport", "sport-finished"])

    def test_motion_lock_rechecked_after_approval(self):
        def confirm(*args, **kwargs):
            self.link.state["motion_enabled"] = False
        self.h.confirm = confirm
        self.assertIn("运动锁", self.invoke("gesture", action="hello")["summary"])
        self.assertEqual(self.link.sent, [])

    def test_interruption_does_not_wait_for_control(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            nav = pool.submit(self.robot.goto, 2, 0, 0, timeout=2)
            self.assertTrue(self.link.moving.wait(1))
            stopper = pool.submit(self.h.stop)
            self.assertTrue(self.link.paused.wait(.5))
            stopper.result(1)
            with self.assertRaises(Interrupted):
                nav.result(1)

    def test_odometry_alone_is_not_a_map_fix(self):
        self.link.state.update(located=True, pose_source="odom")
        self.assertIn("定位", self.invoke("go_to", x=1., y=1.)["summary"])
        self.assertFalse(self.link.sent)

    def test_disconnect_during_goto(self):
        self.link.get = Mock(side_effect=LinkError("连接中断"))
        with self.assertRaisesRegex(LinkError, "仍在走.*遥控器接管"):
            self.robot.goto(2, 0, 0)

    def test_unreachable_and_unknown(self):
        scene = Scene.create(self.cfg, "测试")
        scene.data.update(map="map-a", revision="r0")
        self.skills.scene = scene
        scene.floor = Mock()
        scene.floor.value.return_value = 0
        scene.floor.blind_spot.return_value = False
        self.assertIn("地图之外", self.invoke("go_to", x=100, y=20)["summary"])
        self.assertFalse(self.link.sent)
        scene.floor.value.return_value = 1
        self.assertIn("路径", self.invoke("go_to", x=2, y=1)["summary"])
        self.assertEqual(self.link.sent, ["plan"])

    def test_map_change_during_approval_cancels_navigation(self):
        scene = Scene.create(self.cfg, "测试")
        scene.data.update(map="map-a", revision="r0")
        scene.floor = Mock()
        scene.floor.value.return_value = 1
        self.skills.scene = scene
        self.robot.plan = Mock(return_value={"path": [[1., 0.], [2., 0.]], "length": 1.})
        self.h.confirm = lambda **_: self.link.state.update(map_revision="r1")
        self.assertIn("地图或位置已变化", self.invoke("go_to", x=2., y=0.)["summary"])
        self.assertNotIn("goto", self.link.sent)

    def test_arrival_reports_actual_errors_on_both_sides_of_limit(self):
        scene = Scene.create(self.cfg, "测试")
        scene.data.update(map="map-a", revision="r0", trail=[[1., 0.], [1.1, 0.]])
        scene.floor = Mock()
        scene.floor.value.return_value = 1
        self.skills.scene = scene
        self.robot.plan = Mock(return_value={"path": [[1., 0.], [2., 0.]], "length": 1.})
        self.robot.photo = Mock(return_value={"camera": {"jpeg": ""}})
        self.h.task_ok = True
        for distance, yaw, ok in ((.4, 0., True), (.401, 0., False), (.2, .4, False)):
            self.robot.goto = Mock(return_value=dict(stopped=True, error_m=distance, pose=(2.-distance, 0., yaw)))
            result = self.invoke("go_to", x=2., y=0., yaw=0.)
            self.assertEqual(result["ok"], ok, result)
            self.assertIn("%.3f 米" % distance, result["summary"])
            self.assertIn("%.1f°" % math.degrees(yaw), result["summary"])
            scene.floor.clear_path.assert_called_with([[1., 0.], [2., 0.]], scene.trail)
        self.robot.photo.assert_called_once()

    def test_home_restored_even_when_replies_lost(self):
        original = self.link.post
        failures = ["home", "home"]

        def fail(path, *args, **kwargs):
            result = original(path, *args, **kwargs)
            if failures and failures[0] == path:
                failures.pop()
                raise TimeoutError()
            return result

        self.link.post = fail
        self.assertFalse(self.robot.save_map("测试")[1])
        self.assertEqual(self.link.home["x"], 0.)
        self.assertEqual(self.link.sent, ["map-save", "home", "home"])

    def test_home_restored_on_teach_exception(self):
        original = self.link.post

        def fail(path, *args, **kwargs):
            if path == "teach":
                raise RuntimeError("重定位异常")
            return original(path, *args, **kwargs)
        self.link.post = fail
        with self.assertRaises(RuntimeError):
            self.robot.save_map("测试")
        self.assertEqual(self.link.home["x"], 0.)

    def test_redaction_and_file_mode(self):
        self.cfg.save()
        self.assertEqual(self.cfg.path.stat().st_mode & 0o777, 0o600)
        events = self.h.events
        events.hidden.append("设备令牌值")
        events.emit("note", text="设备令牌值 sk-demo", args={"password": "不应保留"})
        file = events.run / "events.jsonl"
        self.assertEqual(file.stat().st_mode & 0o777, 0o600)
        for raw in (file.read_text(), json.dumps(events.since(0, 0), ensure_ascii=False)):
            for secret in ("设备令牌值", "sk-demo", "不应保留"):
                self.assertNotIn(secret, raw)

    def test_interpolation_uses_short_arc(self):
        self.robot.trail.clear()
        self.robot.trail.extend([(0., 0., 0., 3.), (1., 1., 1., -3.)])
        x, y, yaw, rate = self.robot.pose_at(.5)
        self.assertAlmostEqual(abs(yaw), math.pi)
        self.assertEqual((x, y), (.5, .5))
        self.assertLess(rate, .3)
        self.assertIsNone(self.robot.pose_at(3.))

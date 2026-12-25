"""从空地图探索两间房。用合成雷达测路线，用独立的相机观测测增量索引与收尾条件。"""
import base64
import io
import json
import math
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from rua.app_robot import AppRobot
from rua.config import Config, DEFAULTS
from rua.explore import Explorer
from rua.harness import Harness
from rua.llm import ScriptModel, parse_sign
from rua.recon import index_objects
from rua.scene import Scene
from rua.skills import Skills, available_tools
from rua.space import Rooms
from rua.tests.paper import FURNITURE, WALLS, Paper
from rua.tests.test_safety import Gateway
from rua.world.clutter import PARCELS, CASES, CABINET, STOOL


class ExploreTest(unittest.TestCase):
    def test_two_doors_and_expansion(self):
        self.explore_rooms(Paper())

    def test_door_is_retried_from_another_spot(self):
        """去门前的路偶尔走不通，不能因此再也不读这块门牌。"""
        go, failed = Explorer.go, []

        def flaky(survey, x, y, yaw=None):
            if yaw is not None and not failed:
                failed.append((x, y))
                return False
            return go(survey, x, y, yaw)

        with patch.object(Explorer, "go", flaky):
            self.explore_rooms(Paper())
        self.assertEqual(len(failed), 1)

    def test_missed_sign_is_read_before_entering(self):
        dog, rooms, read = Paper(), Rooms({}), []
        options = dict(DEFAULTS["explore"], pause=0.)
        hall = Explorer(dog, rooms, dog.frames, options, Mock(), Mock())
        self.assertTrue(hall.run()[0])
        rooms.get(hall.room)["explored"] = True
        door = rooms.doors[0]
        target = next(k for k in door["rooms"] if k != hall.room)
        self.assertTrue(hall.go(door["x"], door["y"] - 1.1, math.pi / 2))
        Explorer(dog, rooms, dog.frames, options, Mock(), read.append, target).run()
        self.assertEqual([d["id"] for d in read][:1], [door["id"]])

    def test_detour_in_cluttered_hall(self):
        x, y = STOOL
        boxes = WALLS + FURNITURE + list(PARCELS) + [CABINET, ((x-.24, y-.24, 0.), (x+.24, y+.24, .43))]
        boxes.extend(((x-.225, y-.145, .055), (x+.225, y+.145, .66)) for x, y in CASES)
        dog = Paper(boxes=boxes)
        self.explore_rooms(dog)
        crossing = [y for x, y, _ in dog.path if -.18 <= x <= .48 and y < 0]
        self.assertTrue(crossing)
        self.assertLess(max(crossing), -.86 - .22)

    def explore_rooms(self, dog):
        rooms = Rooms({})
        seen = []

        def read(door):
            # 只在到达并正对门以后模拟读到印刷字母。
            x, y, yaw = dog.pose
            self.assertLess(abs(math.remainder(yaw - math.pi/2, math.tau)), .4)
            self.assertGreater(math.hypot(x-door["x"], y-door["y"]), 1.)
            other = next(key for key in door["rooms"] if key != rooms.at(x, y))
            room = rooms.get(other)
            room["name"] = "A" if door["x"] < 0 else "B"
            door["image"] = door["id"]
            seen.append(room["name"])

        for name in (None, "A", "B"):
            target = next((r["id"] for r in rooms.rooms if name and r["name"] == name), None)
            if name:
                self.assertIsNotNone(target)
            explorer = Explorer(dog, rooms, dog.frames, dict(DEFAULTS["explore"], pause=0.),
                                lambda *_: None, read, target)
            full, why = explorer.run()
            self.assertTrue(full, why)
            self.assertTrue(explorer.entered)
            self.assertEqual(rooms.at(*dog.pose[:2]), explorer.room)
            rooms.get(explorer.room)["explored"] = True
            self.assertEqual(dog.crashes, 0)
            self.assertCountEqual(seen, ["A", "B"])
        self.assertEqual(len(rooms.doors), 2)
        self.assertEqual(len(rooms.rooms), 3)
        self.assertTrue(all(r["explored"] for r in rooms.rooms))

    def test_no_entry_is_not_a_completed_survey(self):
        dog = Mock(pose=(0., 0., 0.))
        survey = Explorer(dog, Mock(), [], DEFAULTS["explore"], Mock(), Mock(), "r2")
        with patch.object(survey, "look"), patch.object(survey, "choose", return_value=None):
            self.assertFalse(survey.run()[0])
        dog.follow.assert_not_called()

    def test_detour_cannot_exceed_budget(self):
        dog = Mock(pose=(0., 0., 0.))
        survey = Explorer(dog, Mock(), [], dict(DEFAULTS["explore"], max_m=2.), Mock(), Mock())
        survey.floor = Mock()
        with patch("rua.explore.route.route", return_value={"path": [[0, 0], [0, 2], [1, 0]]}):
            with self.assertRaisesRegex(ValueError, "距离上限"):
                survey.go(1, 0)
        dog.follow.assert_not_called()


class Tasks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cfg = Config(folder.name)
        self.cfg["vggt"]["enabled"] = True  # 保留旧版流程的验收条件
        self.link = Gateway()
        self.robot = AppRobot(self.link)
        self.robot.refresh()
        self.h = Harness(self.robot, self.cfg)
        self.h.begin()
        self.skills = Skills(self.h, ScriptModel())
        self.scene = self.skills.scene = Scene.create(self.cfg, "两间房")
        self.scene.floor = Mock(floor_z=0.)
        self.scene.layout = Mock()
        self.scene.data.update(map="map-a", revision="r0", rooms=[
            dict(id="r1", name="A", explored=False), dict(id="r2", name="B", explored=True)])
        self.scene.layout.at.return_value = "r2"

    def call(self, tool, **args):
        return self.h.invoke(self.skills, tool, args)

    def test_here_refers_to_the_room_where_the_user_spoke(self):
        with patch.object(self.skills, "standing_in", return_value="r2"):
            self.skills.begin("这里是茶水间。先看一圈，记下名字")
        with patch.object(self.skills, "standing_in", return_value="r1"):
            wrong = self.call("name_room", room="r1", name="茶水间")
            self.assertFalse(wrong["ok"])
            self.assertIn("r2", wrong["summary"])
            self.assertEqual(self.scene.data["rooms"][0]["name"], "A")
            self.assertTrue(self.call("name_room", room="r2", name="茶水间")["ok"])
            self.skills.begin("把 r1 命名为会议室")
            self.assertTrue(self.call("name_room", room="r1", name="会议室")["ok"])

    def test_narrow_door_stops_on_near_side_and_requests_help(self):
        door = dict(id="d1", x=1., y=0., width=.46, yaw=0., rooms=["r2", "r1"])
        self.scene.data["doors"] = [door]
        self.scene.floor.nearest_open.side_effect = lambda x, y, reach: (x, y)
        with patch.object(self.skills, "drive") as drive, patch.object(self.skills, "robot", Mock(pose=(.1, 0., 0.))):
            blocked = self.skills.to_door("r1")
            self.assertTrue(all(x < 1. for x, y, a in drive.call_args.args[0]))
            self.assertTrue(blocked["needs_user"])
            self.assertIn("太窄", blocked["summary"])
            self.assertIn("请帮忙", blocked["summary"])
            door["width"] = .85
            self.assertIsNone(self.skills.to_door("r1"))

    def test_guided_scan_cannot_turn_into_autonomous_travel(self):
        while_scanning = {tool["name"] for tool in available_tools(True)}
        self.assertTrue({"mark_place", "finish_scan", "stop"} <= while_scanning)
        self.assertFalse({"go_to", "explore", "name_room", "reconstruct"} & while_scanning)
        self.skills.begin("我带你认识一下这个房间")
        for name, args in (("walk", {"meters": .3}), ("go_to", {"target": "A"}), ("explore", {})):
            self.assertIn("人带路", self.call(name, **args)["summary"])
        self.assertFalse(self.link.sent)
        self.skills.begin("这里是茶水间，记一下")
        self.skills.recorder = Mock()
        self.assertIn("mark_place", self.call("name_room", room="r1", name="茶水间")["summary"])
        self.assertEqual(self.scene.data["rooms"][0]["name"], "A")

    def test_unread_sign_is_asked_not_guessed(self):
        self.scene.data["rooms"] = [dict(id="r1", name=None, explored=True), dict(id="r2", name=None, explored=True)]
        self.skills.begin("你去看看 A 房间里都有啥")
        self.skills.surveying = True
        self.assertIn("不能靠猜", self.call("name_room", room="r1", name="A")["summary"])
        self.assertIn("不要猜", self.call("reconstruct")["summary"])
        result = self.call("finish_task", report="r1 和 r2 都看过了，没看到 A 的门牌。")
        self.assertTrue(result["ok"], result)
        self.assertIn("哪一间是A", result["report"])
        self.skills.begin("第二个")                    # 回答刚才的问题
        self.assertTrue(self.call("name_room", room="r2", name="A")["ok"])
        for text, allowed in (("走廊那间是 B", True), ("把 r1 命名为 B", True), ("B 房间是什么样的", False), ("看看那间是不是 B", False)):
            self.skills.begin(text)
            self.scene.data["rooms"][0]["name"] = None
            self.assertEqual(self.call("name_room", room="r1", name="B")["ok"], allowed, text)

    def test_half_a_sign_is_not_a_name(self):
        """只拍到半块的 B 看起来是 E。要转过去拍全，拍不全就当没读到。"""
        photo = io.BytesIO()
        Image.new("RGB", (640, 360)).save(photo, "JPEG")
        packet = {"at": 0., "camera": {"jpeg": base64.b64encode(photo.getvalue()).decode()}}
        for replies, turned, name in (([("E", 1), ("B", 0)], [-1], "B"), ([("E", -1), (None, 0), ("B", 0)], [1, -1], "B"),
                                      ([("E", 1), ("E", 1), (None, 0)], [-1, 1], None), ([("E", 1), (None, 0), ("E", 1)], [-1, 1], None),
                                      ([("B", 0)], [], "B")):
            robot = Mock(pose=(0., 0., math.pi / 2), **{"photo.return_value": packet, "pose_at.return_value": (0., 0., math.pi / 2),
                                                        "sketch.return_value": Mock(floor_z=0.)})
            self.skills.robot, self.skills.vision = robot, Mock(provider="openai", **{"sign.side_effect": replies})
            behind = dict(id="r2", name=None)
            spaces = Mock(rooms=[behind], **{"at.return_value": "r1", "get.return_value": behind})
            door = dict(id="d1", x=0., y=1.9, yaw=math.pi / 2, width=.9, rooms=["r1", "r2"])
            self.skills.at_door(door, spaces)
            self.assertEqual(behind["name"], name, replies)
            self.assertEqual([int(math.copysign(1, c.kwargs["degrees"])) for c in robot.walk.call_args_list], turned, replies)

        file = self.scene.root / "sign.jpg"
        Image.new("RGB", (1200, 700)).save(file)
        for box, norm, cut in (([885, 107, 1000, 348], True, 1), ([790, 144, 978, 360], True, 0), ([0, 100, 90, 300], True, -1),
                               ([1000, 100, 1150, 300], False, 0), ([1050, 100, 1199, 300], False, 1), ([], True, 0)):
            self.assertEqual(parse_sign(json.dumps(dict(sign=" B ", box=box)), file, norm), ("B", cut))
        for text in ("", "没有", "[]", '{"sign": "无", "box": [0, 0, 0, 0]}', '{"sign": "", "box": [0, 0, 0, 0]}'):
            self.assertEqual(parse_sign(text, file), (None, 0))
        for norm, box in ((True, [215, 120, 255, 730]), (False, [25, 107, 83, 410])):
            self.assertEqual(parse_sign(json.dumps(dict(sign="福满堂", box=box)), file, norm), (None, 0))
        self.assertEqual(parse_sign('{"sign":"B301","box":[210,100,315,162]}', file), ("B301", 0))
        self.assertEqual(parse_sign('{"sign":"万家","box":[170,0,234,88]}', file), (None, 0))
        self.assertEqual(parse_sign('{"sign":"春和景明 惠风和畅","box":[70,25,630,300]}', file), (None, 0))
        self.assertEqual(parse_sign('{"sign":"B301 研讨室","box":[70,25,630,300]}', file), ("B301 研讨室", 0))

    def test_recheck_map_after_start_scan_confirmation(self):
        self.h.confirm = lambda *a, **k: self.link.state.update(map_revision="r1")
        result = self.call("start_scan")
        self.assertFalse(result["ok"])
        self.assertIn("地图", result["summary"])
        self.assertEqual(self.link.sent, [])

    def test_room_and_index_required_to_finish(self):
        self.skills.begin("去看看 A 房间里有什么")
        self.skills.surveying = True
        for tool, args in (("reconstruct", {}), ("finish_task", {"report": "看完了"})):
            self.assertIn("explore", self.call(tool, **args)["summary"])
        self.scene.data["rooms"][0]["explored"] = True
        self.scene.frames.append(dict(image="a"))
        self.scene.data.update(recon=dict(method="lidar"), built=1, indexed=0)
        self.assertIn("重建", self.call("finish_task", report="完成")["summary"])
        self.scene.data["indexed"] = 1
        self.assertTrue(self.call("finish_task", report="完成")["ok"])

    def test_last_station_is_rechecked_only_if_no_more_views_are_needed(self):
        room = self.scene.data["rooms"][0]
        room.update(partial=True, explored=False)
        self.skills.begin("去看看 A 房间里有什么")
        self.skills.surveying = True
        self.assertIn("一部分", self.skills.finish_task("看见了电脑")["report"])
        area, spaces = Mock(), Mock()
        spaces.at.return_value, spaces.get.return_value = room["id"], room
        area.gaps.return_value = ([], [])
        with patch.object(self.scene, "spaces", return_value=spaces), patch("rua.mapview.coverage", return_value=area), \
             patch.object(self.skills, "robot", Mock(located=True, pose=(0., 0., 0.))):
            area.visible.return_value = [(i, 0) for i in range(20)]
            area.choose.return_value = None
            self.assertFalse(self.skills.final_coverage(room["id"]))
            area.visible.return_value = [(i * 2, 0) for i in range(6)]
            self.assertFalse(self.skills.final_coverage(room["id"], blocked=True))
            area.visible.return_value = []
            area.choose.return_value = (1., 2., 3., None, None)
            self.assertFalse(self.skills.final_coverage(room["id"]))
            area.choose.return_value = None
            self.assertTrue(self.skills.final_coverage(room["id"]))
        self.assertTrue(room["explored"])
        self.assertNotIn("partial", room)

    def test_plan_validation_and_lifetime(self):
        self.assertFalse(self.call("plan", steps=["看门"], done=2)["ok"])
        self.assertFalse(self.call("plan", steps=["看门", " "], done=0)["ok"])
        self.assertTrue(self.call("plan", steps=["看门", "进屋"], done=1)["ok"])
        self.assertEqual(self.skills.steps["done"], 1)
        self.assertTrue(self.call("finish_task", report="完成")["ok"])
        self.assertEqual(self.skills.steps["done"], 2)
        self.skills.begin()
        self.assertIsNone(self.skills.steps)

    def test_room_constrains_matching_and_arrival(self):
        self.scene.data.update(objects=[dict(label="电脑", id="o1", room="r2"),
                                        dict(label="笔记本电脑", id="o2", room="r1", x=1.6, y=0., z=.5)])
        self.assertEqual(self.skills.matches("电脑", "r1")[0]["id"], "o2")
        self.skills.verified.add("o2")
        self.robot.settle = Mock(return_value=True)
        self.robot.photo = Mock(return_value={"camera": {"jpeg": ""}})
        result = self.call("finish_task", report="到达", target="o2")
        self.assertFalse(result["ok"])
        self.assertIn("房间", result["summary"])

    def test_choose_between_identical_laptops(self):
        self.scene.data["objects"] = [dict(label="笔记本电脑", id="o1", room="r2"),
                                      dict(label="笔记本电脑", id="o2", room="r1")]
        with self.assertRaisesRegex(ValueError, "编号"):
            self.skills.pick("笔记本电脑")
        self.skills.begin("去 A 的笔记本电脑旁边")
        self.assertEqual(self.skills.pick("笔记本电脑")[1]["id"], "o2")
        with self.assertRaisesRegex(ValueError, "房间"):
            self.skills.pick("o1")

    def test_named_room_constrains_duplicate_objects_in_chinese(self):
        self.scene.data["rooms"][0]["name"] = "会议室"
        self.scene.data["rooms"][1]["name"] = "小会议室"
        self.scene.data["objects"] = [dict(label="笔记本电脑", id="o1", room="r2"),
                                      dict(label="笔记本电脑", id="o2", room="r1")]
        self.skills.begin("帮我到小会议室的笔记本电脑旁边")
        self.assertEqual(self.skills.pick("笔记本电脑")[1]["id"], "o1")
        with self.assertRaisesRegex(ValueError, "房间"):
            self.skills.pick("o2")
        self.skills.begin("比较小会议室的电脑和会议室的电脑")
        self.assertIsNone(self.skills.focus)

    def test_unverified_object_cannot_be_approached_or_reported_as_reached(self):
        self.skills.begin("去 A 的笔记本电脑旁边")
        self.assertEqual(self.skills.focus, "A")
        self.assertFalse(self.call("finish_task", report="我到了")["ok"])
        self.skills.tried["o2"] = [[1., 2.]]
        for action, args in (("walk", dict(meters=.3)), ("go_to", dict(x=1., y=2.))):
            self.assertIn("绕过核对", self.call(action, **args)["summary"])
        self.assertFalse(self.link.sent)
        self.skills.begin("笔记本电脑旁边有什么")
        self.assertTrue(self.call("finish_task", report="有书")["ok"])

    def test_failed_new_photo_revokes_an_earlier_match(self):
        obj = dict(label="电脑", id="o1", x=1., y=1.)
        self.skills.destinations = Mock(return_value=([], obj, 1.))
        self.skills.drive = Mock(return_value=({"pose": [0., 0., 0.]}, "停稳"))
        self.skills.sees = Mock(side_effect=[True, False])
        self.robot.photo = Mock(return_value={"camera": {"jpeg": ""}})
        self.skills.events.photo = Mock(return_value="frame")
        self.assertTrue(self.skills.go_to("o1", purpose="view")["verified"])
        self.assertFalse(self.skills.go_to("o1", purpose="view")["verified"])
        self.assertNotIn("o1", self.skills.verified)
        self.assertIsNone(self.skills.near)

    def test_incremental_objects_keep_ids_and_only_use_new_frames(self):
        self.scene.data.update(generation="recon")
        self.scene.reconstruction.mkdir()
        np.save(self.scene.root / "lidar.npy", np.empty((0, 3)))
        vision = Mock()
        vision.detect.return_value = [dict(label="书", box=[6, 5, 24, 19])]
        for start, key in ((0, "r1"), (2, "r2")):
            self.scene.layout.seen_from.return_value = key
            for i in (start, start+1):
                self.scene.frames.append(dict(image=str(i), file=f"{i}.jpg", w=32, h=24))
                np.savez(self.scene.reconstruction / f"{i:04d}.npz", depth=np.ones((24, 32)), source="lidar",
                         pose=np.eye(4), K=np.array([[20., 0., 16.], [0., 20., 12.], [0., 0., 1.]]))
            objects = index_objects(self.scene, vision, Mock(), Mock())
            self.assertEqual(vision.detect.call_count, start+2)
            self.assertEqual(objects[0]["id"], "o1")
        self.assertEqual([(o["id"], o["room"]) for o in objects], [("o1", "r1"), ("o2", "r2")])

"""在内存平面图上检查站位、标注和探索复查。"""
import json
import math
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from rua import mapview
from rua.agent import Agent
from rua.config import Config, DEFAULTS
from rua.explore import Explorer, visit_order
from rua.floor import FREE, WALL, Floor
from rua.geometry import wrap
from rua.harness import Harness
from rua.link import LinkError
from rua.llm import ModelError, OpenAICompatible
from rua.native import route
from rua.robot import Robot
from rua.scene import Scene
from rua.skills import Skills, available_tools
from rua.space import Rooms
from rua.tests.paper import Paper
from rua.tests.test_watch import picture


class CoverageTests(unittest.TestCase):
    def test_long_space_finishes_near_end_before_reversing(self):
        robot = Mock(pose=(0., 0., 0.), walked=[(0., 0.)])
        area = Explorer(robot, Mock(doors=[]), [], {}, None, None, "r")
        area.surface = area.edge = np.empty((0, 2), int)
        area.entered = True
        area.spots = lambda: [(x, 0., abs(x)) for x in (-3., -1.3, -1.2, 0., 2.)]
        self.assertEqual(area.choose()[1], 2.)
        area.previous = [(2., 0.)]
        self.assertLess(area.choose()[1], 0.)
        area.previous.extend([(-3., 0.), (-1.3, 0.)])
        self.assertIsNone(area.choose())
        self.assertEqual(robot.walked, [(0., 0.)])

    def test_photographed_door_cannot_point_to_a_merged_away_room(self):
        old = [dict(id="d1", rooms=["r1", "r2"], image="sign"),
               dict(id="d2", rooms=["r1", "r3"], image="temporary")]
        rooms = Rooms(dict(rooms=[dict(id="r1"), dict(id="r2")], doors=old))
        rooms.match_doors([])
        self.assertEqual([d["id"] for d in rooms.doors], ["d1"])

    def test_station_inside_stop_tolerance_does_not_claim_a_distant_patch(self):
        robot = Mock(pose=(0., 0., 0.), walked=[(0., 0.)])
        area = Explorer(robot, Mock(doors=[]), [], {}, None, None, "r")
        area.surface = area.edge = np.empty((0, 2), int)
        area.entered = True
        # 在 0.1 米就报告到达的驱动会一直停在原点，距尽头仍有 1.06 米。
        area.spots = lambda: [(.1, 0., .1), (1.06, 0., 1.06)]
        self.assertEqual(area.choose()[1:3], (1.06, 0.))
        robot.pose = (1., 0., 0.)
        self.assertIsNone(area.choose())

    def test_midway_review_defers_long_detours_until_the_end(self):
        p = Paper()
        area = Explorer(p, Rooms({}), p.frames, DEFAULTS["explore"], Mock(), Mock())
        area.look()
        all_spots = mapview.candidates(area, p.pose, p.walked)
        self.assertTrue(all_spots)
        area.next_station = p.pose[:2]
        nearby = mapview.candidates(area, p.pose, p.walked)
        self.assertTrue(all(math.dist((s["x"], s["y"]), p.pose[:2]) <= .85 for s in nearby))
        area.next_station = None
        self.assertEqual(all_spots, mapview.candidates(area, p.pose, p.walked))

    def test_automatic_photos_do_not_cross_a_corridor_twice(self):
        slots = [dict(x=x, y=0., yaw=1.) for x in (-3., 2., 0.)]
        self.assertEqual(visit_order((3., 0., 0.), slots), [slots[1], slots[2], slots[0]])
        self.assertEqual([p["x"] for p in slots], [-3., 2., 0.])

    def test_matching_chair_backs_alone_do_not_make_a_door(self):
        cells = np.full((80, 90), FREE, np.uint8)
        cells[[0, -1], :] = cells[:, [0, -1]] = WALL
        cells[40, :40] = cells[40, 50:] = WALL
        vertical = cells == WALL
        vertical[40, 1:34] = vertical[40, 56:-1] = False
        floor = Floor.of(cells, .1, (0., 0.), -.3, vertical)
        self.assertEqual(len(Rooms({}).update(floor).rooms), 1)
        vertical[40, 30:34] = True
        self.assertEqual(len(Rooms({}).update(Floor.of(cells, .1, (0., 0.), -.3, vertical)).rooms), 2)

    def test_elevated_surfaces_need_distant_views_from_separate_angles(self):
        cells = np.full((80, 80), FREE, np.uint8)
        cells[[0, -1], :] = cells[:, [0, -1]] = WALL
        cells[32:47, 52:61] = WALL
        vertical = cells == WALL
        vertical[32:47, 52:61] = False
        def survey(mask):
            floor = Floor.of(cells, .1, (-4., -4.), -.3, mask)
            rooms = Rooms({}).update(floor)
            area = Explorer(Mock(pose=(0., 0., 0.), walked=[]), rooms, [], {}, None, None, rooms.at(0., 0.))
            area.measure(floor)
            return area.raised_views()
        self.assertFalse(survey(cells == WALL))
        spots = survey(vertical)
        self.assertGreaterEqual(len(spots), 2)
        self.assertGreaterEqual(abs(wrap(spots[0]["yaw"]-spots[1]["yaw"])), math.radians(15))
        self.assertTrue(all(math.dist((v["x"], v["y"]), (1.65, -.05)) >= 2.3 for v in spots))

    def test_sweep_at_existing_stop_uses_no_extra_travel_or_duplicate_angle(self):
        cells = np.full((80, 80), FREE, np.uint8)
        cells[[0, -1], :] = cells[:, [0, -1]] = WALL
        cells[32:47, 52:61] = WALL
        vertical = cells == WALL
        vertical[32:47, 52:61] = False
        floor = Floor.of(cells, .1, (-4., -4.), -.3, vertical)
        rooms = Rooms({}).update(floor)
        robot = Mock(pose=(-1., 0., 0.), walked=[])
        area = Explorer(robot, rooms, [], {}, Mock(), None, rooms.at(-1., 0.))
        area.measure(floor)
        area.turn = Mock(return_value=True)
        self.assertTrue(area.on_the_way(robot.pose[:2]))
        self.assertTrue(area.on_the_way((-.98, .02)))
        self.assertEqual(area.turn.call_count, 3)
        robot.walk.assert_not_called()
        self.assertLessEqual(len(area.raised_views()), 2)
        area.turn.return_value = False
        self.assertFalse(area.on_the_way((-1., 1.)))
        self.assertEqual(area.turn.call_count, 4)    # 转身净空不够，立即停止

    def test_chair_backs_block_an_otherwise_well_aimed_pair_of_photos(self):
        def recommendations(chairs):
            cells = np.full((80, 80), FREE, np.uint8)
            cells[[0, -1], :] = cells[:, [0, -1]] = WALL
            cells[35:45, 50:60] = WALL
            if chairs:
                cells[30:34, 38:42] = cells[46:50, 38:42] = WALL
            vertical = cells == WALL
            vertical[1:-1, 1:-1] = False
            floor = Floor.of(cells, .1, (-4., -4.), -.3, vertical)
            rooms = Rooms({}).update(floor)
            frames = [dict(x=-1., y=y, yaw=math.atan2(-y, 2.5)) for y in (-1.3, 1.3)]
            area = Explorer(Mock(pose=(-1., 0., 0.), walked=[]), rooms, frames, {}, None, None, rooms.at(-1., 0.))
            area.measure(floor)
            return area.raised_views()

        self.assertFalse(recommendations(False))
        self.assertTrue(recommendations(True))

    def test_desks_do_not_make_a_permanent_partition(self):
        cells = np.full((80, 90), FREE, np.uint8)
        cells[[0, -1], :] = cells[:, [0, -1]] = WALL
        cells[40, :40] = cells[40, 50:] = WALL
        vertical = cells == WALL
        vertical[40, 1:-1] = False
        floor = Floor.of(cells, .1, (0., 0.), -.3, vertical)
        for saved in (floor, Floor(floor.packet), floor.blocked_by([(2., 2.)])):
            rooms = Rooms({}).update(saved)
            self.assertEqual(len(rooms.rooms), 1)
            self.assertEqual(saved.value(2., 4.05), WALL)
        self.assertEqual(len(Rooms({}).update(Floor.of(cells, .1, (0., 0.), -.3)).rooms), 2)

    def test_aligned_side_walls_do_not_split_a_constant_width_hall(self):
        for width in (14, 15):
            cells = np.full((90, 70), WALL, np.uint8)
            cells[1:-1, 24:24+width] = FREE
            # 与走廊垂直的两片墙，尽头与走廊的墙齐平。
            cells[1:44, :23] = cells[45:-1, :23] = 0
            cells[1:44, 25+width:] = cells[45:-1, 25+width:] = 0
            rooms = Rooms({}).update(Floor.of(cells, .1, (0., 0.), -.3))
            self.assertEqual(len(rooms.rooms), 1)
            self.assertEqual(rooms.doors, [])

    def test_angled_leaves_still_separate_rooms_and_allow_a_second_door(self):
        cells = np.full((160, 200), FREE, np.uint8)
        cells[[0, -1], :] = cells[:, [0, -1]] = WALL
        cells[34:36, :] = WALL
        cells[34:36, 64:92] = cells[34:36, 109:127] = FREE
        for x, degrees, length in ((64, 6, 14), (92, 125, 14), (127, 110, 17)):
            t = np.linspace(0, length, 100)
            rows = (35 + np.sin(np.deg2rad(degrees)) * t).astype(int)
            cols = (x + np.cos(np.deg2rad(degrees)) * t).astype(int)
            cells[rows, cols] = WALL
        floor = Floor.of(cells, .05, (-3., -1.), -.31)
        rooms = Rooms({}).update(floor)
        self.assertEqual(len(rooms.rooms), 2)
        self.assertEqual(len(rooms.doors), 2)
        main, side = sorted(rooms.doors, key=lambda d: d["x"])
        self.assertLess(main["width"], .55)
        self.assertGreater(side["width"], .55)
        self.assertEqual(floor.value(main["x"], main["y"]), FREE)

    def test_two_open_doors_do_not_move_the_hall_into_the_back_room(self):
        for transpose in (False, True):
            cells = np.full((78, 78), FREE, np.uint8)
            cells[[0, -1], :] = cells[:, [0, -1]] = WALL
            cells[:, 28] = WALL
            cells[35:44, 28] = FREE
            rooms = Rooms({})
            def update():
                rooms.update(Floor.of(cells.T if transpose else cells, .1, (0., 0.), -.3))
            def room(x):
                return rooms.at(3., x) if transpose else rooms.at(x, 3.)
            update()
            rooms.get(room(1.))["explored"] = True
            update()
            hall = room(3.7)
            self.assertEqual(hall, room(6.))
            cells[:, 45:47] = WALL
            cells[32:46, 45:47] = FREE
            update()
            self.assertEqual(hall, room(3.7))
            self.assertEqual(len({hall, room(1.), room(6.)}), 3)
            self.assertEqual(len(rooms.doors), 2)
            self.assertEqual(cells[39, 45], FREE)

    def test_turn_needs_margin_even_at_current_pose(self):
        dog = Paper()
        area = Explorer(dog, Rooms({}), [], {}, Mock(), Mock())
        cells = np.full((60, 60), FREE, np.uint8)
        cells[:, 0] = WALL
        floor = Floor.of(cells, .05, (0., 0.), -.31)
        area.rooms.update(floor)
        area.room = area.rooms.at(.48, 1.)
        area.measure(floor)
        self.assertTrue(floor.safe[floor.index(.48, 1.)])
        spots = area.spots((.48, 1., 0.), [])
        self.assertTrue(spots)
        self.assertTrue(all(x > .53 for x, y, far in spots))
        self.assertFalse(area.visit(dict(room=area.room, x=.48, y=1., yaw=0.)))

    def test_yaw_change_alone_does_not_give_parallax(self):
        area = Explorer(Robot(), Rooms({}), [], {}, None, None)
        area.surface = np.array([[20, 0]])
        area.sees = lambda lens, points: np.ones(len(points), bool)
        for yaw, y in [(0., .05), (.3, .05)]:
            area.frames.append(dict(x=0., y=y, yaw=yaw))
        area.count()
        self.assertEqual(area.gaps(), ([], [(20, 0)]))
        area.frames.append(dict(x=0., y=.91, yaw=-.4))
        area.count()
        self.assertEqual(area.gaps(), ([], []))
        self.assertFalse(mapview.large_gap([(i*2, i) for i in range(9)]))
        self.assertTrue(mapview.large_gap([(i, 0) for i in range(6)]))

    def test_review_prioritizes_named_station_and_obeys_limit(self):
        p = Paper()
        options = dict(DEFAULTS["explore"], pause=0., max_reviews=2, review_every=1)
        area = Explorer(p, Rooms({}), p.frames, options, Mock(), Mock())
        area.look()
        area.choose = Mock(return_value=(1, *p.pose[:2], None, None))
        spot = dict(id="s1", x=-3., y=-1., yaw=0., room=area.room, why="补拍")
        area.review = Mock(side_effect=[(False, [spot], True), (True, [], False)])
        area.visit = Mock(return_value=True)
        area.go = Mock(return_value=True)
        area.headings = Mock(return_value=[])
        area.choose.side_effect = [area.choose.return_value, area.choose.return_value, None]
        self.assertTrue(area.run()[0])
        area.visit.assert_called_once_with(spot)
        self.assertEqual(area.review.call_count, 2)

    def test_two_automatic_shots_share_the_same_remaining_distance(self):
        p = Paper(start=(0., -1., 0.))
        area = Explorer(p, Rooms({}), p.frames, dict(DEFAULTS["explore"], max_m=1.5, pause=0.), Mock(), Mock())
        area.look()
        area.choose = Mock(return_value=None)
        area.raised_views = Mock(return_value=[])
        # 两个位置从起点都能到，从第一站再去第二站则超过里程。
        shots = [dict(id="s%d" % i, x=x, y=-1., yaw=0., room=area.room, why="补拍")
                 for i, x in enumerate((.8, -1.), 1)]
        area.review = Mock(side_effect=[(False, shots, True), (False, [], True)])
        full, why = area.run()
        self.assertFalse(full)
        self.assertIn("死角", why)
        self.assertEqual(len(p.visits), 1)
        self.assertLessEqual(area.walked, 1.5)
        self.assertEqual(area.review.call_count, 2)

    def test_only_requested_station(self):
        p = Paper()
        area = Explorer(p, Rooms({}), p.frames, dict(DEFAULTS["explore"], pause=0.), Mock(), Mock())
        area.look()
        spot = mapview.candidates(area, p.pose, p.walked)[0]
        area.review = Mock()
        self.assertTrue(area.run([spot])[0])
        self.assertEqual(len(p.visits), 1)
        area.review.assert_not_called()
        self.assertAlmostEqual(p.pose[0], spot["x"])
        self.assertEqual(p.crashes, 0)

    def test_places_hidden_from_every_station_are_not_worth_a_trip(self):
        p = Paper()
        area = Explorer(p, Rooms({}), p.frames, DEFAULTS["explore"], Mock(), Mock())
        area.look()
        wall = list(map(tuple, area.surface.tolist()))
        shown = area.visible(wall)
        self.assertGreater(len(shown), .8 * len(wall))
        column, row = shown[0]
        sealed = [(column + 400, row + i) for i in range(12)]           # 屋外，站在哪都看不见
        self.assertTrue(mapview.large_gap(sealed, mapview.LARGE_GAP))
        self.assertEqual(area.visible(sealed), [])
        self.assertEqual(area.visible(sealed + shown[:3]), shown[:3])

    def test_blocked_station_only_matters_for_what_could_have_been_seen(self):
        p = Paper()
        area = Explorer(p, Rooms({}), p.frames, DEFAULTS["explore"], Mock(), Mock())
        area.look()
        area.look = Mock()
        area.choose = Mock(return_value=None)
        area.unreachable = [(0., 0.)]
        column, row = area.visible(list(map(tuple, area.surface.tolist())))[0]
        area.gaps = Mock(return_value=([(column + 400, row + i) for i in range(12)], []))      # 屋外，站在哪都看不见
        self.assertTrue(area.run()[0])
        area.gaps.return_value = area.visible(list(map(tuple, area.surface.tolist())))[:12], []
        self.assertEqual(area.run(), (False, "有些位置被挡住，没法看全"))

    def test_model_cannot_declare_a_large_gap_complete(self):
        p = Paper()
        area = Explorer(p, Rooms({}), p.frames, DEFAULTS["explore"], Mock(), Mock())
        area.choose = Mock(return_value=None)
        area.review = Mock(return_value=(True, [], True))
        self.assertFalse(area.run()[0])
        area.review.assert_called_once()
        self.assertFalse(p.visits)


class MapTools(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = Config(tmp.name)
        self.config["vggt"]["enabled"] = True
        self.config["policy"]["confirm"] = "none"
        self.r = r = Robot()
        r.track(dict(x=1., y=1., yaw=.4))
        r.status.update(state="idle", map="m", map_revision=1, pose={"x": 1.},
                        control="free", motion_enabled=True, battery_percent=85)
        r.online = r.simulated = True
        r.refresh = lambda: r.status
        self.h = Harness(r, self.config)
        self.h.begin()
        self.s = Skills(self.h, Mock())
        self.s.vision.detect.return_value = []
        self.scene = scene = self.s.scene = Scene.create(self.config, "测试")
        cells = np.full((100, 112), FREE, np.uint8)
        cells[[0, -1], :] = cells[:, [0, -1]] = WALL
        scene.floor = Floor.of(cells, .05, (0., 0.), 0.)
        scene.data.update(map="m", revision=1, built=1, indexed=1, recon={"method": "lidar"})
        scene.spaces().rooms[0].update(name="A", explored=True)
        scene.frames.append(dict(image="f", x=1., y=1., yaw=0., w=640, h=360, file="f.jpg"))
        Image.new("RGB", (640, 360)).save(scene.root / "f.jpg")
        scene.data["objects"] = [dict(id="o1", label="书架", x=3., y=2.5, z=.4, certain=True, room="r1",
                                      image="f", evidence=[dict(image="f", box=[0., 0., .5, .5])])]
        r.walked = scene.trail
        r.plan = lambda x, y: route.route(scene.floor, scene.trail, r.pose[:2], (x, y))
        r.goto = Mock(side_effect=lambda x, y, a, **kw: dict(stopped=True, error_m=0., pose=(x, y, a)))
        r.photo = Mock(return_value=picture())
        self.s.sees = Mock(return_value=True)

    def call(self, name, **args):
        # 内存机器人没有定位线程。连续拒绝站位后，下一次请求也应收到当前位姿。
        _, x, y, yaw = self.r.trail[-1]
        self.r.track(dict(x=x, y=y, yaw=yaw))
        return self.h.invoke(self.s, name, args)

    def test_continue_only_current_room_cannot_expand_into_a_neighbor(self):
        self.r.explores = True
        current = self.scene.data["rooms"][0]
        current.update(partial=True, explored=False)
        self.scene.data["rooms"].append(dict(id="r2", name="B", explored=False))
        self.s.begin("请自主探索当前这间房")
        self.s.begin("继续把没看完的地方看完")
        self.assertEqual(self.s.scope, current["id"])
        failed = self.call("explore", room="r2")
        self.assertFalse(failed["ok"])
        self.assertIn("相邻房间", failed["summary"])
        self.r.goto.assert_not_called()
        self.s.begin("探索出门相连的房间，再去探索隔壁")
        self.assertIsNone(self.s.scope)

    def test_pending_needs_a_photo_even_if_requested_by_id(self):
        obj = self.scene.data["objects"].pop()
        self.scene.data["pending"] = [dict(obj, pending=True, certain=False, views=1, id="u1")]
        self.s.begin("带我去书架旁边")
        result = self.call("find_object", query="书架")
        self.assertIn("只看到过一次", result["summary"])
        self.assertTrue(result["objects"][0]["pending"])
        self.assertFalse(self.call("go_to", target="u1", purpose="arrive")["ok"])
        self.r.goto.assert_not_called()

    def test_explicit_review_detour_depends_on_exit_and_new_coverage(self):
        self.scene.data["doors"] = [dict(id="d1", rooms=["r1", "r2"], x=5., y=1., yaw=0., width=.9)]
        self.s.begin("探索这间房，看完还有死角就补拍")
        enroute = dict(id="s1", x=3., y=1., unseen_cells=0)
        far = dict(id="s2", x=1., y=4., unseen_cells=18, added_cells=1)
        keep, why = self.s.trim_detour("r1", [enroute, far])
        self.assertEqual(keep, [enroute])
        self.assertIn("s2", why[0])
        self.assertEqual(self.s.trim_detour("r1", [dict(far, added_cells=120)])[1], [])
        self.s.begin("看完后到 s2 补拍")
        self.assertEqual(self.s.trim_detour("r1", [far]), ([far], []))

    def test_live_map_and_read_only_question(self):
        self.s.begin("A 房间还有没有没看到的角落")
        self.r.sketch = Mock(return_value=self.scene.floor)
        self.s.recorder = Mock()
        result = self.call("view_map", room="A")
        self.assertTrue(result["ok"], result)
        self.r.sketch.assert_called_once()
        self.assertIn("view_map", [t["name"] for t in available_tools(True)])
        self.assertTrue(1 <= len(result["spots"]) <= 6)
        with Image.open(self.h.events.images[result["images"][0]]) as im:
            self.assertLessEqual(max(im.size), 1000)
        self.assertFalse(self.call("walk", meters=.1)["ok"])
        self.assertFalse(self.call("explore", spots=["s1"])["ok"])
        self.r.goto.assert_not_called()

    def test_no_photo_reuses_generation_without_reindex_or_count(self):
        self.s.begin("重建一下")
        with patch("rua.recon.reconstruct") as build, patch("rua.recon.detect_early") as queue, \
                patch("rua.recon.index_objects") as index:
            result = self.call("reconstruct")
            self.assertTrue(result["reused"])
            self.assertEqual(result["summary"], "没有新画面，沿用上次结果")
            self.assertNotIn("reconstruction", self.h.events.queue[-1])
            self.assertTrue(self.h.events.queue[-1]["reused"])
            build.assert_not_called()
            queue.assert_not_called()
            index.assert_not_called()
        self.assertEqual(result["objects"]["columns"], ["id", "label", "room"])
        self.assertEqual(result["objects"]["rows"], [["o1", "书架", "A"]])

    def test_two_new_rooms_require_two_visits_and_expose_the_door(self):
        self.s.begin("先探索相连的前厅，再探索前厅后面的阅览室")
        self.s.surveying = True
        self.scene.data["rooms"].extend([dict(id="r9", name=None, explored=True), dict(id="r12", name=None, explored=False)])
        self.scene.data["doors"] = [dict(id="d8", rooms=["r9","r12"], width=.9)]
        for name, args in (("finish_task", dict(report="已去过阅览室")), ("reconstruct", {})):
            result = self.call(name, **args)
            self.assertFalse(result["ok"])
            entry = result["unvisited"][0]["entries"][0]
            self.assertEqual((entry["door"], entry["from_room"]), ("d8", "r9"))
            self.assertIn("explore(room='r12')", result["summary"])
        self.scene.data["rooms"][-1]["explored"] = True
        self.assertTrue(self.call("finish_task", report="都看过了")["ok"])
        self.scene.data["rooms"][-1].update(name="茶水间", explored=False)
        self.s.begin("探索一下茶水间")
        self.assertFalse(self.call("finish_task", report="看过茶水间")["ok"])
        self.s.begin("探索一下 A 房间")
        self.assertTrue(self.call("finish_task", report="只看过 A")["ok"])

    def test_insufficient_first_leg_does_not_start_camera_or_map(self):
        self.s.begin("继续把没看完的地方看完")
        self.r.explores, self.r.start_map = True, Mock()
        self.scene.data["rooms"][0].update(explored=False, partial=True)
        self.h.distance = self.s.policy["max_path_m"] - .8
        with patch.object(Explorer, "choose", return_value=(1, 1.4, 1., 0., None)), \
                patch("rua.skills.route.route", return_value=dict(length=1.4)):
            result = self.call("explore", room="A")
        self.assertFalse(result["ok"])
        self.assertIn("剩余行程", result["summary"])
        self.assertIn("还没看完", result["summary"])
        self.assertIn("地图上", result["summary"])
        self.r.start_map.assert_not_called()
        self.assertEqual(len(self.scene.frames), 1)

    def test_unfinished_other_room_overrides_success_claim_and_can_resume(self):
        self.r.explores = True
        self.s.begin("先看 A 房间再探索其他房间")
        self.s.surveying = True
        self.s.focus = "A"
        other = dict(id="r7", name=None, partial=True, explored=False)
        self.scene.data["rooms"].extend([other, dict(id="r8", name=None, explored=False)])
        answer = self.call("finish_task", report="全部看完了")["report"]
        self.assertIn("r7", answer)
        self.assertIn("入口", answer)
        self.assertIn("没看完", answer)
        self.assertIn("继续", answer)
        self.assertNotIn("全部看完", answer)
        self.assertNotIn("r8", answer)
        self.s.begin("继续把没看完的地方看完")
        self.assertIn("explore(room='r7')", self.s.get_state()["next"])
        with patch.object(self.s, "to_door", return_value=None), patch.object(self.s, "survey") as survey:
            self.s.explore()
            self.assertEqual(survey.call_args.args[0], "r7")
        self.scene.data["rooms"][0].update(explored=False, partial=True)
        self.assertIn("地图上", self.s.partial_report())
        self.assertIn("r7", self.s.partial_report())
        self.s.begin("原地看看")
        self.assertIsNone(self.s.partial_report())

    def test_first_survey_cannot_be_replaced_by_a_list_of_detail_shots(self):
        self.r.explores = True
        room = self.scene.spaces().rooms[0]
        room.update(explored=False)
        self.s.begin("先探索 A 房间，再探索相连区域，有死角就补拍")
        result = self.call("view_map", room="A")
        first = result["spots"][0]["id"]
        expected = "explore(room='%s')" % room["id"]
        with patch.object(self.s, "survey", return_value={"summary": "已拍"}) as survey:
            failed = self.call("explore", room="A", spots=[first])
            survey.assert_not_called()
            self.assertIn(expected, result["next"])
            self.assertFalse(failed["ok"])
            self.assertIn(expected, failed["summary"])
            self.assertEqual(self.h.distance, 0.)
            self.scene.data["built"] = 0
            self.assertIn(expected, self.call("get_state")["next"])
            self.assertTrue(self.call("explore", room="A")["ok"])
            self.assertIsNone(survey.call_args.args[-1])
            room["partial"] = True
            self.assertIn("reconstruct", self.call("get_state")["next"])
            self.assertTrue(self.call("explore", room="A", spots=[first])["ok"])
            self.assertEqual(survey.call_args.args[-1][0]["id"], first)
            room.pop("partial")
            self.s.begin("自己去指定站位补一张照片")
            self.assertTrue(self.call("explore", spots=[first])["ok"])
            self.assertEqual(survey.call_args.args[-1][0]["id"], first)

    def test_spent_budget_does_not_start_an_empty_map_extension(self):
        self.r.explores = True
        self.r.start_map = Mock()
        spots = self.call("view_map", room="A")["spots"]
        distant = max(spots, key=lambda p: p["path_m"])
        self.h.distance = self.s.policy["max_path_m"]
        result = self.call("explore", room="A", spots=[distant["id"]])
        self.assertFalse(result["ok"])
        self.assertIn("剩余行程", result["summary"])
        self.r.start_map.assert_not_called()
        self.assertFalse(any(v["path_m"] > 0 for v in self.call("view_map", room="A")["spots"]))

    def test_keep_unseen_areas_but_defer_long_single_angle_detours(self):
        spaces = self.scene.spaces()
        here = spaces.rooms[0]["id"]
        spaces.rooms.append(dict(id="other", name=None, explored=False))
        spaces.doors.append(dict(rooms=[here, "other"]))
        survey = Mock(surface=[(1, 2)])
        survey.gaps.return_value = ([], [(1, 2)])
        survey.visible.return_value = []
        self.s.begin("先看完这间，再探索相连的房间")
        self.s.surveying = True
        choices = [dict(x=1., y=1., yaw=0., id="s1", room=here, path_m=5.)]
        self.assertEqual(self.s.prioritize_unseen(spaces, here, [], choices), [])
        self.assertEqual(self.s.prioritize_unseen(spaces, here, [(1, 2)], choices), choices)
        targeted = dict(choices[0], unseen_cells=2)
        weak = dict(choices[0], unseen_cells=0)
        self.assertEqual(self.s.prioritize_unseen(spaces, here, [(1, 2)], [weak, targeted]), [targeted])
        nearby = dict(choices[0], path_m=.6)
        self.assertEqual(self.s.prioritize_unseen(spaces, here, [], choices+[nearby]), [nearby])
        with patch("rua.mapview.coverage", return_value=survey), patch("rua.mapview.render", return_value=(self.scene.root/"f.jpg").read_bytes()), \
                patch("rua.mapview.candidates", return_value=choices):
            check = self.s.view_map("A")
            self.assertFalse(check["spots"])
            self.assertIn("换角度", check["next"])
            survey.gaps.return_value = ([(1, 2)], [])
            survey.visible.return_value = [(1, 2)]
            self.assertTrue(self.s.view_map("A")["spots"])
            survey.gaps.return_value = ([], [(1, 2)])
            survey.visible.return_value = []
            self.s.begin("请从另一个角度补拍")
            self.s.surveying = True
            self.assertTrue(self.s.view_map("A")["spots"])

    def test_top_overlay_and_stale_station_rejection(self):
        scene = self.scene
        scene.data["generation"] = "recon"
        scene.reconstruction.mkdir()
        (scene.reconstruction / "top.json").write_text(json.dumps(dict(x0=1., y0=3., res=.01)))
        Image.new("RGB", (100, 100), "red").save(scene.reconstruction / "top.jpg")
        result = self.call("view_map")
        self.assertTrue(result["ok"], result)
        with Image.open(self.h.events.images[result["images"][0]]) as im:
            r, g, b = np.array(im.crop((205,380,325,480)), dtype=int).transpose(2, 0, 1)
            count = int(((r > g+70) & (r > b+70)).sum())
        self.assertGreater(count, 4000)
        self.assertTrue(self.call("go_to", spot="s1")["ok"])
        self.scene.data["revision"] = 2
        self.assertFalse(self.call("go_to", spot="s1")["ok"])
        self.r.goto.assert_called_once()

    def test_find_then_select_and_verify(self):
        self.s.begin("到 A 房间的书架旁边")
        result = self.call("find_object", query="书架", room="A")
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(result["images"]), 2)
        self.assertTrue(1 < len(result["spots"]) <= 5)
        choice = result["spots"][1]
        self.assertIn("path_m", choice)
        self.assertFalse(self.call("go_to", target="o1", x=2.4, y=2.5)["ok"])
        self.assertFalse(self.call("go_to", target="o1", spot="a2", purpose="arrive")["ok"])
        self.r.goto.assert_not_called()
        view = self.call("go_to", target="o1", spot="a2", purpose="view")
        self.assertTrue(view["verified"], view)
        self.assertEqual(self.r.goto.call_args.args[:2], (choice["x"], choice["y"]))
        self.assertTrue(self.call("go_to", target="o1", x=2.4, y=2.5)["ok"])

    def test_viewpoint_does_not_require_a_second_move(self):
        self.s.begin("自己挑个能看清书架正面的位置过去")
        self.assertTrue(self.call("find_object", query="书架")["ok"])
        result = self.call("go_to", spot="a1")
        self.assertTrue(result["verified"], result)
        self.assertIn("不填 target", result["next"])
        self.assertFalse(self.call("go_to", target="o1", purpose="arrive")["ok"])
        self.assertIn("不填 target", self.call("finish_task", report="看到了", target="o1")["summary"])
        self.assertTrue(self.call("finish_task", report="看到了")["ok"])
        self.r.goto.assert_called_once()

    def test_two_misses_leave_only_an_explanation(self):
        def call(name, **args):
            return dict(id=name, type="function", function=dict(name=name, arguments=json.dumps(args)))

        def actions(*calls):
            return dict(message=dict(role="assistant", tool_calls=calls, content=None), finish_reason="tool_calls")

        model = OpenAICompatible(dict(model="test", base_url="http://localhost:1", api_key_env=""))
        model.request = Mock(side_effect=[
            actions(call("plan", steps=["核对目标", "到旁边"], done=0)),
            actions(call("find_object", query="书架")),
            actions(call("go_to", spot="a1", purpose="view")),
            actions(call("go_to", target="o1", purpose="view"), call("look")),
            dict(message=dict(role="assistant", content="从两个角度都没认出书架，已停下。"), finish_reason="stop"),
        ])
        self.s.sees.return_value = False
        model.inspect = Mock(return_value={"intent":"请狗移动"})
        agent = Agent(self.s, model)
        self.assertTrue(agent.submit("先找书架，再到书架旁边"))
        agent.thread.join(5)
        self.assertFalse(agent.lock.locked())
        self.assertEqual(self.r.goto.call_count, 2)
        self.assertEqual(self.r.photo.call_count, 2)
        self.assertEqual(model.request.call_count, 4)
        self.assertIn("停止重试", [e["text"] for e in self.h.events.queue if e["type"] == "error"][-1])

    def test_recheck_room_distance_visibility_and_route(self):
        def check(text, x=1.75, y=2.5):
            result = self.call("go_to", target="o1", x=x, y=y, purpose="view")
            self.assertFalse(result["ok"])
            self.assertIn(text, result["summary"])
            self.r.goto.assert_not_called()
        check("站位", 0., 0.)
        check("距离", 2.8)
        with patch.object(self.scene.spaces(), "at", return_value="r2"):
            check("同一房间")
        with patch.object(self.scene.floor, "sees", return_value=False):
            check("看不到")
        self.r.plan = Mock(side_effect=LinkError("不可达", 409))
        check("路径")

    def test_review_does_not_offer_stations_over_remaining_room_distance(self):
        area = mapview.coverage(self.r, self.scene, self.scene.floor, self.scene.spaces(), "r1")
        area.options = dict(max_m=4.)
        area.walked = 3.75
        spots = [dict(id="s1", path_m=1.5, room="r1"), dict(id="s2", path_m=.2, room="r1")]
        self.s.vision.inspect.return_value = dict(why="有遗漏", enough=False, spots=["s1", "s2"])
        with patch("rua.mapview.candidates", return_value=spots), patch(
                "rua.mapview.render", return_value=(self.scene.root/"f.jpg").read_bytes()) as render:
            enough, queue, large = self.s.review(area)
        self.assertFalse(enough)
        self.assertTrue(large)
        self.assertEqual(queue, spots[1:])
        self.assertEqual(render.call_args.args[5], spots[1:])

    def test_review_filters_invented_and_duplicate_spots(self):
        area = mapview.coverage(self.r, self.scene, self.scene.floor, self.scene.spaces(), "r1")
        self.s.vision.inspect.return_value = dict(why="缺右侧", enough=False, spots=["s9", "s1", "s1"])
        enough, queue, large = self.s.review(area)
        self.assertFalse(enough)
        self.assertTrue(large)
        self.assertEqual([p["id"] for p in queue], ["s1"])
        self.assertEqual(self.h.events.queue[-1]["type"], "review")

    def test_truncated_review_rechecks_the_map_once(self):
        area = mapview.coverage(self.r, self.scene, self.scene.floor, self.scene.spaces(), "r1")
        self.s.vision.inspect = Mock(side_effect=[ModelError("观察回答不完整"),
                                                  dict(why="需补拍", enough=False, spots=["s2"])])
        enough, choices, _ = self.s.review(area)
        self.assertFalse(enough)
        self.assertEqual([v["id"] for v in choices], ["s2"])
        self.assertEqual(self.s.vision.inspect.call_count, 2)
        self.assertLess(len(self.s.vision.inspect.call_args.args[1]), len(self.s.vision.inspect.call_args_list[0].args[1]))
        rules = self.s.vision.inspect.call_args.args[2]["properties"]
        self.assertEqual(rules["spots"]["maxItems"], 2)
        self.assertLess(rules["why"]["maxLength"], 100)
        self.assertIn("s2", rules["spots"]["items"]["enum"])
        self.assertNotIn("s99", rules["spots"]["items"]["enum"])
        self.assertIn("需要换角度", rules["why"]["enum"])
        self.assertNotIn("enum", self.s.vision.inspect.call_args_list[0].args[2]["properties"]["why"])
        self.assertEqual(len(self.s.vision.inspect.call_args.args[0]), 2)

    def test_reconstruction_suggests_inspection_without_starting_a_trip(self):
        with patch("rua.recon.reconstruct", return_value={"method": "lidar"}), \
                patch("rua.recon.detect_early", return_value={}), \
                patch("rua.recon.index_objects", return_value=self.scene.data["objects"]):
            result = self.call("reconstruct")
        self.assertTrue(result["ok"], result)
        self.assertIn("view_map", result["next"])
        self.assertIn("spots", result["next"])
        self.r.goto.assert_not_called()

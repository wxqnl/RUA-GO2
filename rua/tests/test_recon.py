"""检查几何约定、相机深度来源、遮挡和物体置信度。"""
import base64
import io
import json
import math
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from rua.config import Config, write_private
from rua.geometry import backproject, project, rigid, rotation
from rua.recorder import Recorder
from rua.floor import Floor, FREE, LOW, UNKNOWN, WALL
from rua.recon import (TRIES, VISION_LIMIT, depth_cloud, detect_early, group_cuts, group_views, index_objects, merge_views, observation,
                       only_fragments, persist, raw_file, reconstruct, thumbnail, tracked_groups)
from rua.robot import Interrupted
from rua.app_robot import AppRobot
from rua.scene import Scene
from rua.tests.test_safety import Gateway
from rua.vggt_worker import queue_up


class IndexTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.scene = Scene.create(Config(tmp.name), "视觉并发")
        self.scene.data["generation"] = "recon"
        self.scene.reconstruction.mkdir()
        np.save(self.scene.root / "lidar.npy", np.empty((0, 3)))
        for i in range(10):
            self.scene.frames.append(dict(image=str(i), file=str(i)+".jpg", w=32, h=24))
            np.savez(self.scene.reconstruction / ("%04d.npz" % i), depth=np.ones((24, 32)), source="lidar",
                     pose=np.eye(4), K=np.array([[20., 0., 16.], [0., 20., 12.], [0., 0., 1.]]))

    def test_single_frame_stays_pending_even_on_targeted_search(self):
        box = dict(label="茶杯", box=[8, 6, 24, 18])
        weak = dict(label="瓶子", box=[0, 0, 1, 1])
        vision = SimpleNamespace(detect=lambda path, q: [box, weak] if path.stem == "0" else [])
        for query in ("", "茶杯"):
            result = index_objects(self.scene, vision, lambda *_: None, lambda: None, query)
            self.assertFalse(self.scene.data["objects"])
            candidate, = result if query else self.scene.data["pending"]
            self.assertEqual(candidate["label"], "茶杯")
            self.assertEqual(candidate["views"], 1)
            self.assertTrue(candidate["pending"])
            self.assertFalse(candidate["certain"])
            self.assertTrue(candidate["id"].startswith("u"))

    def test_guided_box_needs_a_separate_view_and_matching_depth(self):
        first = dict(label="茶杯", box=[12, 8, 20, 16])
        other = dict(label="茶杯", box=[4, 8, 12, 16], confirm="0")
        vision = SimpleNamespace(detect=lambda path, q: {"0": [first], "1": [other]}.get(path.stem, []))
        pose = np.eye(4)
        pose[0, 3] = .4
        for depth, expected in ((2., 0), (1., 1)):
            np.savez(self.scene.reconstruction/"0001.npz", depth=np.full((24, 32), depth), source="lidar",
                     pose=pose, K=np.array([[20., 0., 16.], [0., 20., 12.], [0., 0., 1.]]))
            found = index_objects(self.scene, vision, lambda *_: None, lambda: None, "茶杯")
            self.assertEqual(sum(not item.get("pending") for item in found), expected)

    def test_clipped_duplicates_preserve_distinct_objects(self):
        def desk(image, x, clipped=False):
            return dict(label="桌子", room="A", image=image, asked=False, point=np.array([x, 0., 0.]),
                        box=[0, .4, .9, 1] if clipped else [.2, .2, .8, .8])

        whole = [desk(i, 0.) for i in range(4)]
        edge = [desk(i, 1., True) for i in (4, 5)]
        groups = group_views(whole + edge)
        self.assertEqual(len(groups), 2)
        self.assertTrue(only_fragments(edge, groups))
        self.assertFalse(only_fragments(whole, groups))
        edge[0]["asked"] = True
        self.assertFalse(only_fragments(edge, groups))
        edge[0].update(asked=False, image=1)
        self.assertFalse(only_fragments(edge, groups))
        self.assertEqual(len(group_views([desk(1, 0.), desk(1, .5)])), 2)

    def test_reject_centers_below_floor_even_if_seen_repeatedly(self):
        self.scene.floor = SimpleNamespace(floor_z=1.2)
        self.scene.layout = SimpleNamespace(seen_from=lambda *_: "r1")
        vision = SimpleNamespace(detect=lambda *_: [dict(label="桌子", box=[0, 3, 32, 24])])
        self.assertEqual(index_objects(self.scene, vision, lambda *_: None, lambda: None), [])

    def test_four_requests_merge_in_capture_order(self):
        lock, ready, first = threading.Lock(), threading.Event(), threading.Event()
        active = peak = 0
        completed = []

        def detect(path, query):
            nonlocal active, peak
            self.assertEqual(query, "")
            with lock:
                active += 1
                peak = max(peak, active)
                if active == 4:
                    ready.set()
            self.assertTrue(ready.wait(2))
            if path.stem == "0":
                self.assertTrue(first.wait(2))
            with lock:
                completed.append(path.stem)
                first.set()
                active -= 1
            return [dict(label="书", box=[8, 6, 24, 18])]

        objects = index_objects(self.scene, SimpleNamespace(detect=detect), lambda *_: None, lambda: None)
        self.assertTrue(4 <= peak <= VISION_LIMIT, peak)
        self.assertNotEqual(completed[0], "0")
        self.assertEqual([e["image"] for e in objects[0]["evidence"]], [str(i) for i in range(10)])

    def test_legacy_target_search_is_bounded_and_read_only(self):
        calls = []
        def detect(path, query):
            calls.append(query)
            return [dict(label="书", box=[8, 6, 24, 18])]
        vision = SimpleNamespace(detect=detect)
        for query in ("o16", "书"):
            result = index_objects(self.scene, vision, lambda *_: None, lambda: None, query)
            self.assertEqual(bool(result), query == "书")
        self.assertEqual(calls, ["书"] * 4)
        self.assertFalse(self.scene.data["objects"])
        self.assertFalse((self.scene.reconstruction/"views.json").exists())

    def test_index_merges_synonyms_and_drops_structure_and_one_offs(self):
        box = [8, 6, 24, 18]

        def detect(path, query):
            i = int(path.stem)
            found = [dict(label="笔记本电脑" if i % 3 else "电脑", box=box), dict(label="地板", box=box)]
            return found + [dict(label="杯子", box=box)] * (i == 4 or bool(query))

        run = lambda query="": index_objects(self.scene, SimpleNamespace(detect=detect), lambda *_: None,
                                             lambda: None, query)
        self.assertEqual([(o["label"], o["views"]) for o in run()], [("笔记本电脑", 10)])
        self.assertIn("杯子", [o["label"] for o in run("杯子")])

    def test_photos_queued_during_reconstruction_are_not_recognized_twice(self):
        calls = []
        vision = SimpleNamespace(detect=lambda path, query: calls.append(path) or [])
        early = detect_early(self.scene, vision)
        self.assertEqual(len(early), len(self.scene.frames))
        self.assertEqual(index_objects(self.scene, vision, lambda *_: None, lambda: None, early=early), [])
        self.assertEqual(sorted(calls), sorted(self.scene.root / f["file"] for f in self.scene.frames))

    def test_stop_does_not_wait_for_inflight_requests_or_publish_partial_index(self):
        lock, ready, release, halt = threading.Lock(), threading.Event(), threading.Event(), threading.Event()
        calls = []
        self.scene.data["objects"] = [{"id": "o1"}]

        def detect(path, query):
            with lock:
                calls.append(path)
                if len(calls) == VISION_LIMIT:
                    ready.set()
            release.wait(4)
            return []

        def check():
            if halt.is_set():
                raise Interrupted("操作者按了停止")

        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(index_objects, self.scene, SimpleNamespace(detect=detect), lambda *_: None, check)
            try:
                self.assertTrue(ready.wait(2))
                halt.set()
                with self.assertRaises(Interrupted):
                    job.result(timeout=.8)
            finally:
                release.set()
        self.assertEqual(len(calls), VISION_LIMIT)
        self.assertEqual(self.scene.data["objects"], [{"id": "o1"}])
        self.assertFalse((self.scene.root / "scene.json").exists())


class GeometryTests(unittest.TestCase):
    def test_old_boxes_keep_identity_when_a_door_splits_the_room(self):
        frames = [dict(image=i, box=[.1, .2, .3, .4]) for i in range(4)]
        old = dict(id="o42", label="笔记本电脑", room="r1", evidence=frames[:3]+frames[:1])
        views = [dict(f, label=old["label"], room=r)
                 for f, r in zip(frames, ["r1", "r5", "r5", "r1"])]
        groups, tracks, other = tracked_groups(views, [old])
        self.assertEqual(groups, [views[1:3]])
        self.assertEqual(tracks[id(groups[0])]["id"], "o42")
        self.assertEqual(other, [views[0], views[3]])

    def test_clipped_screen_uses_measured_layer_under_text_not_plain_edge(self):
        from rua.recon import core_depth
        item = dict(box=[.8, 0., 1., .1], label="平板", layers=[(2., 200)],
                    origin=np.zeros(3), ray=np.array([0., 0., 1.]))
        depth = np.ones((200, 200))
        depth[:8, 160:] = 2.
        lidar = np.zeros_like(depth)
        lidar[2, 170:173], lidar[17, 165:176] = 2., 1.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shot.png"
            pixels = np.zeros_like(depth, dtype=np.uint8)
            Image.fromarray(pixels).save(path)
            self.assertIsNone(core_depth(item, depth, lidar, path))
            pixels[:8:2, 160:] = 200
            Image.fromarray(pixels).save(path)
            self.assertEqual(core_depth(item, depth, lidar, path)["point"][2], 2.)
            lidar[2] = 0
            self.assertIsNone(core_depth(item, depth, lidar, path))

    def test_small_target_measured_in_the_center_beats_desk_below_it(self):
        from rua.recon import core_depth
        item = dict(box=[.1, .1, .3, .2], origin=np.zeros(3), ray=np.array([0., 0., 1.]))
        depth = np.full((100, 100), .6)
        depth[10:20, 15:25] = 2.
        lidar = np.zeros((200, 200))
        lidar[40:43, 20:60] = 1.2       # 桌沿在框外
        lidar[26, 30:35] = 2.
        self.assertIsNone(core_depth(item, depth, lidar))
        lidar[27, 30:35] = 2.
        self.assertEqual(core_depth(item, depth, lidar)["point"][2], 2.)
        lidar[24, 20:40] = .6
        self.assertIsNone(core_depth(item, depth, lidar))
        self.assertIsNone(core_depth(item, depth, np.full_like(lidar, 3.)))

    def test_lidar_confirmed_small_depth_peak_still_needs_another_view(self):
        from rua.recon import resolve_layers
        frame = dict(w=28, h=12, image="front")
        depth = np.full((12, 28), 1.2)
        depth[:, 20:] = 1.73      # 远层只有近层的 40%，但雷达在远层有更多有效回波
        data = dict(pose=np.eye(4), source="vggt", depth=depth,
                    K=np.array([[80, 0, 14], [0, 80, 6], [0, 0, 1]]))
        box = dict(label="相框", box=[0, 0, 28, 12])
        lidar = np.zeros((24, 56))
        lidar[1, :7] = 1.2
        lidar[0, 40:] = 1.75
        for weak in (None, np.zeros_like(lidar), np.where(lidar == 1.75, 2.5, lidar)):
            self.assertNotIn("layers", observation(frame, dict(data, lidar_depth=weak), box))
        obs = dict(observation(frame, dict(data, lidar_depth=lidar), box), room="a")
        other = dict(obs, image="side", source="lidar", support=30, origin=np.array([.7, 0., 0.]),
                     ray=np.array([-.7/1.74, 0., 1.]), point=np.array([0., 0., 1.74]))
        other.pop("layers", None)
        resolve_layers([obs, dict(other, room="b")], None)
        self.assertAlmostEqual(obs["point"][2], 1.2)
        resolve_layers([obs, other], None)
        self.assertAlmostEqual(obs["point"][2], 1.73)

    def test_lidar_centers_an_isolated_panel_only_across_its_width(self):
        from rua.recon import center_panel
        def estimate(points, certain=True):
            item = dict(x=.06, y=.02, z=.62, certain=certain)
            center_panel(item, points)
            return item["x"], item["y"], item["z"]
        panel = np.array([(x, 0., z) for x in np.linspace(-.17, .17, 13) for z in (.53, .68)])
        self.assertEqual(estimate(panel), (0., .02, .62))
        unchanged = (.06, .02, .62)
        self.assertEqual(estimate(panel, False), unchanged)
        for bad in (panel[:15], panel[::2], np.vstack([panel, [.45, 0., .66]]),
                    np.vstack([panel, panel+[0., .14, 0.]]), np.vstack([panel, [.34, 0., .58]])):
            self.assertEqual(estimate(bad), unchanged)

    def test_fine_standing_positions_keep_clearance_and_reach(self):
        cells = np.full((64, 64), FREE, np.uint8)
        # 桌边 y=1.50，离目标最近的安全格中心 y=1.075，格内还有 2.4 cm 可用。
        cells[30:, :] = WALL
        f = Floor.of(cells, .05, (0., 0.), 0.)
        support = f.cells == WALL
        target = (1.55, 2.39)
        self.assertFalse(f.standing(target, .95, 1.3, .95, support=support))
        spots = f.standing(target, .95, 1.3, .95, support=support, refine=True)
        self.assertTrue(spots)
        for x, y in spots:
            self.assertLessEqual(math.dist((x, y), target), 1.3)
            self.assertTrue(f.safe[f.index(x, y)])
            self.assertGreaterEqual(1.50 - y, .40)
        for obstacle in (LOW, UNKNOWN, WALL):
            f.cells = cells.copy()
            f.cells[30, :] = obstacle
            self.assertFalse(f.clearance(1.55, 1.101))
            self.assertTrue(f.clearance(1.55, 1.099))
            self.assertFalse(f.clearance(.39, .8))

    def test_overlapping_detail_and_full_frame_are_one_observation(self):
        from rua.recon import unique_detections
        detail = dict(label="笔记本电脑", box=[110, 30, 200, 80], point=[1, 2, 3])
        whole = dict(label="电脑", box=[106, 31, 196, 82], point=[1, 2, 3])
        other = dict(whole, box=[190, 30, 278, 80])
        desk = dict(whole, label="桌子")
        for pair in ([detail, whole], [whole, detail]):
            first, *rest = unique_detections(pair+[other, desk])
            self.assertEqual(first["box"], whole["box"])
            self.assertEqual(len(first["raw_boxes"]), 2)
            self.assertEqual(rest, [other, desk])
        self.assertEqual(unique_detections([whole, dict(detail, asked=True)])[0]["asked"], True)

    def test_thin_strip_duplicate_needs_same_3d_point(self):
        from rua.recon import unique_detections
        detail = dict(label="便携式水杯", box=[.116, .027, .224, .095], point=[-1.73, 1.28, .67])
        whole = dict(label="水杯", box=[.128, .044, .228, .114], point=[-1.73, 1.31, .64])
        merged, = unique_detections([whole, detail])
        self.assertEqual(merged["box"], detail["box"])
        self.assertEqual(len(merged["raw_boxes"]), 2)
        other = dict(whole, point=[-1.73, 1.53, .64])
        self.assertEqual(unique_detections([other, detail]), [other, detail])
        part = dict(whole, label="水杯杯盖")
        self.assertEqual(unique_detections([part, detail])[0]["box"], detail["box"])
        self.assertEqual(unique_detections([detail, dict(part, point=[-1.73, 1.53, .64])])[1]["label"], "水杯杯盖")

    def test_clipped_shorthand_near_complete_object_is_not_a_second_device(self):
        def v(i, label, clipped):
            return dict(image=i, label=label, room="r1", box=[.4, 0. if clipped else .05, .6, .18],
                        asked=False, point=np.array([.12 if clipped else 0., 1., .66]))
        first = [v(i, "相机", True) for i in (1, 2)]
        other = [v(i, "相机机身", False) for i in (3, 4, 5)]
        self.assertTrue(only_fragments(first, [first, other]))
        other[0]["image"] = 1
        self.assertFalse(only_fragments(first, [first, other]))

    def test_lidar_edge_does_not_destroy_independent_screen_depth(self):
        from rua.recon import prefer_lidar, resolve_layers
        def view(y, depth, source="vggt", **extra):
            origin, ray = np.array([0., y, .1]), np.array([1., -.5*y, .3])
            return dict(label="平板", room="r", image=str(y), origin=origin, ray=ray, point=origin+ray*depth,
                        source=source, support=80, **extra)
        front = view(-.5, 1.4, "lidar")
        a = prefer_lidar(view(-.5, 2.), front.copy())
        b = prefer_lidar(view(-.4, .8, layers=[(1.4, 100), (2., 160)]), view(-.4, 1.4, "lidar"))
        resolve_layers([a, b], None)
        np.testing.assert_allclose(a["point"], front["point"])
        self.assertEqual(a["source"], "lidar")
        # 第三站从侧面测到了设备本身，背后另有一块平面。
        third = view(.6, 2., layers=[(2.8, 60)])
        resolve_layers([a, b, third], None)
        for v in (a, b):
            np.testing.assert_allclose(v["point"], third["point"])
            self.assertEqual(v["source"], "vggt")
        weak = prefer_lidar(dict(view(-.5, 2.), support=8), front.copy())
        resolve_layers([weak, third], None)
        np.testing.assert_allclose(weak["point"], front["point"])

    def test_repeated_foreground_needs_triangulation_and_independent_depth(self):
        target = np.array([2.2, 0., .6])
        views = []
        for i, y in enumerate((.08, -.08, .12, -.45, .45)):
            origin = np.array([0., y, 0.])
            ray = target - origin
            views.append(dict(label="相框", image=str(i), origin=origin, ray=ray,
                              point=origin+ray*(.73 if i<3 else 1.), support=80, source="vggt",
                              box=[.2, .3, .4, .5]))
        # 一帧孤立远点或低置信度距离不能推翻近景。
        self.assertLess(merge_views(views[:4], "o1")["x"], 1.8)
        self.assertLess(merge_views(views[:4]+[dict(views[4], support=1)], "o1")["x"], 1.8)
        self.assertAlmostEqual(merge_views(views, "o1")["x"], 2.2)

    def test_repeated_view_of_same_occluder_needs_two_independent_far_measurements(self):
        from rua.recon import resolve_layers
        def view(y, t, **kwargs):
            origin, ray = np.array([0., y, .1]), np.array([1., -.5*y, .3])
            return dict(label="相框", room="r", image=str(y), origin=origin, ray=ray,
                        point=origin + t*ray, support=80, **kwargs)
        near = [view(y, 1.55, layers=[(2., 60)]) for y in (.0, .29)]
        far = [view(-.41, 2.), view(.62, 2.)]
        for others in (far[:1], [far[0], view(-.42, 2.)], far + [view(-.62, 1.55)]):
            check = [v.copy() for v in near]
            resolve_layers(check + others, None)
            self.assertAlmostEqual(check[0]["point"][0], 1.55)
        resolve_layers(near + far, None)
        for item in near:
            np.testing.assert_allclose(item["point"], far[0]["point"])

    def test_two_independently_occluded_views_confirm_a_repeated_edge(self):
        from rua.recon import resolve_layers
        def view(y, depth, source="vggt", n=80):
            origin, ray = np.array([0., y, .1]), np.array([1., -.5*y, .3])
            return dict(label="平板", room="r", image=str(y), origin=origin, ray=ray,
                        point=origin + depth*ray, source=source, support=n, layers=[(2., 80)])
        edge = [view(.0, 1.55), view(.29, 1.55)]
        sides = [view(-.55, .65), view(.75, 1.1, "lidar", 6)]
        resolve_layers(edge + sides, None)
        for item in edge + sides:
            np.testing.assert_allclose(item["point"], [2., 0., .7])

    def test_two_different_occluders_require_parallax_and_unique_agreement(self):
        from rua.recon import resolve_layers
        def view(y, k):
            origin, ray = np.array([0., y, 0.]), np.array([1., -.5*y, .2])
            return dict(room="r", image=str(y), origin=origin, ray=ray, point=origin + k * ray,
                        label="杯子", layers=[(2., 90)], support=120)
        a, b = view(.6, .62), view(-.6, 1.1)
        for alt in (dict(b, room="s"), dict(b, layers=[(2., 25)]), dict(b, image=a["image"])):
            resolve_layers([a.copy(), alt], None)
            self.assertAlmostEqual(alt["point"][0], 1.1)
        resolve_layers([b, a], None)
        np.testing.assert_allclose(a["point"], [2., 0., .4])
        np.testing.assert_allclose(b["point"], a["point"])

    def test_occluded_detection_requires_independent_depth_support(self):
        from rua.recon import resolve_layers
        frame = dict(w=40, h=30, image="一")
        data = dict(pose=np.eye(4), source="vggt", K=np.array([[80, 0, 20], [0, 80, 15], [0, 0, 1]]))
        depth = np.full((30, 40), 2.5, np.float32)
        depth[:, :20] = .7
        obs = observation(frame, dict(data, depth=depth), dict(label="平板", box=[10, 8, 30, 22]))
        obs.update(room="a")
        other = dict(obs, image="二", origin=np.array([.4, 0., 0.]), point=np.array([0., 0., 2.5]))
        resolve_layers([obs, other], None)
        self.assertAlmostEqual(obs["point"][2], .7)
        other.pop("layers")
        resolve_layers([obs, dict(other, room="b")], None)
        self.assertAlmostEqual(obs["point"][2], .7)
        resolve_layers([obs, other], None)
        self.assertAlmostEqual(obs["point"][2], 2.5)

    def test_tabletop_changes_sight_line_only_not_walkability(self):
        cells = np.full((40, 64), FREE, np.uint8)
        cells[:, 33:36] = WALL
        floor = Floor.of(cells, .05, (0., 0.), -.31)
        start, target = (.65, 1.02), (2.55, 1.02)
        top = np.array([(x, 1.02, .44) for x in (1.67, 1.72, 1.77)])
        self.assertFalse(floor.sees(start, target))
        self.assertTrue(floor.sees(start, target, support=floor.support(top, .65)))
        for points in (top[:1], np.vstack([top, (1.72, 1.02, 1.2)])):
            self.assertFalse(floor.sees(start, target, support=floor.support(points, .65)))
        self.assertFalse(floor.safe[floor.index(1.72, 1.02)])
        self.assertFalse(floor.clear_path([start, target]))

    def test_blind_spots_only_near_start_or_recorded_trail(self):
        floor = Floor.__new__(Floor)
        floor.origin, floor.res = (0., 0.), .05
        floor.cells = np.full((10, 30), FREE)
        path = [[.02, .07], [.36, .07], [1.44, .07]]
        self.assertTrue(floor.clear_path(path))
        floor.cells[1, 3] = UNKNOWN
        self.assertTrue(floor.clear_path(path))
        floor.cells[1, 17] = UNKNOWN
        self.assertFalse(floor.clear_path(path))
        trail = [[.875, .30]]
        self.assertTrue(floor.clear_path(path, trail))
        self.assertFalse(floor.clear_path(path, [[.875, .33]]))
        self.assertFalse(floor.clear_path([[-.01, .07], [.14, .07]], trail))
        for value in (LOW, WALL):
            floor.cells[1, 17] = value
            self.assertFalse(floor.clear_path(path, trail))
            floor.cells[1, 17] = UNKNOWN
            floor.cells[1, 3] = value
            self.assertFalse(floor.clear_path(path))
            self.assertFalse(floor.clear_path(path, trail))
            floor.cells[1, 3] = UNKNOWN
        floor.cells[1, 2] = LOW
        self.assertFalse(floor.clear_path([[.01, .009], [.32, .319]]))

    def test_failed_worker_reports_lidar_and_keeps_metric_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(tmp)
            scene = Scene.create(cfg, "测试")
            scene.floor = SimpleNamespace(floor_z=0.)
            np.save(scene.root / "lidar.npy", np.array([[2., 0., .3], [2., 0., .2]]))
            for i in range(2):
                file = "frames/%d.jpg" % i
                Image.new("RGB", (80, 48)).save(scene.root / file)
                scene.frames.append(dict(image=str(i), file=file, w=80, h=48, x=.1*i, y=0.,
                                         yaw=0., pitch=0., roll=0.))
            with patch("rua.recon.predict", side_effect=RuntimeError("工作进程退出")):
                result = reconstruct(scene, cfg, lambda *_: None, lambda: None)
            self.assertEqual(result["method"], "lidar")
            self.assertIn("失败", result["fallback"])
            self.assertTrue(scene.cloud()["points"])
            with np.load(scene.reconstruction / "0000.npz") as data:
                self.assertEqual(str(data["source"]), "lidar")
                self.assertGreater(data["depth"].max(), 1.)

    def test_short_of_gpu_memory_waits_and_tries_again(self):
        """另一个程序占着显存时先等，不马上退回稀疏的雷达投影。推算过的照片不重来，做到一半的结果不留。"""
        with tempfile.TemporaryDirectory() as tmp:
            scene, seen, told = SimpleNamespace(root=Path(tmp)), [], []
            out = scene.root / "recon-1"
            out.mkdir()
            (scene.root / "vggt").mkdir()

            def predict(scene, config, indices, todo, out, progress, check):
                seen.append((todo, list(out.iterdir())))
                raw_file(scene, todo[0]).touch()
                (out / "半截").touch()
                if len(seen) < 3:
                    raise MemoryError()
                return {"area_m2": 9.}
            with patch("rua.recon.predict", predict), patch("rua.recon.PAUSE", .01):
                self.assertEqual(persist(scene, {}, [0, 1, 2, 3], [1, 2, 3], out, lambda text, _: told.append(text), lambda: None), {"area_m2": 9.})
            self.assertEqual(seen, [([1, 2, 3], []), ([2, 3], []), ([3], [])])
            self.assertEqual(len(told), 2)
            with patch("rua.recon.predict", side_effect=MemoryError()) as always, patch("rua.recon.PAUSE", .01), self.assertRaises(MemoryError):
                persist(scene, {}, [0], [0], out, lambda *_: None, lambda: None)
            self.assertEqual(always.call_count, TRIES)
            with patch("rua.recon.predict", side_effect=MemoryError()), self.assertRaises(Interrupted):      # 等的时候也能停
                persist(scene, {}, [0], [0], out, lambda *_: None, Mock(side_effect=Interrupted("停止")))

    def test_two_reconstructions_take_turns(self):
        with tempfile.TemporaryDirectory() as tmp, patch("tempfile.tempdir", tmp), patch("time.sleep"):
            first, told = queue_up(None), []

            def say(text, ratio, wait):
                told.append(text)
                first.close()                                           # 前一个做完了
            queue_up(say).close()
            self.assertEqual(len(told), 1)

    def test_vggt_batches_keep_nearby_views_together(self):
        frames = [dict(x=i/4., y=0., yaw=0. if i < 4 else math.pi) for i in range(9)]
        self.assertEqual(group_cuts(frames), [4])
        for n in range(6, 40):
            cuts = [0] + group_cuts([frames[0]] * n) + [n]
            self.assertTrue(all(3 <= b-a <= 5 for a, b in zip(cuts, cuts[1:])))

    def test_distant_outlier_keeps_object_certain(self):
        view = dict(label="笔记本电脑", image="0", box=[.1, .1, .2, .2], origin=np.zeros(3), ray=np.array([1., 0, 0]),
                    source="lidar", support=30)
        views = [dict(view, image=str(i), point=np.array([2. + .02 * i, 0, .5])) for i in range(4)]
        item = merge_views(views + [dict(view, image="9", point=np.array([3.2, 0, .5]))], "o1")
        self.assertTrue(item["certain"])
        self.assertEqual((item["views"], len(item["evidence"])), (5, 5))
        self.assertAlmostEqual(item["x"], 2.03, places=2)
        far = [dict(view, label="黑色笔记本电脑", image=str(i), point=np.array([2.6, 0, .5])) for i in (7, 8)]
        self.assertEqual(merge_views(views + far, "o2")["label"], "笔记本电脑")

    def test_pixel_centers_roundtrip(self):
        K = np.array([[80., 0., 20.], [0., 80., 12.], [0., 0., 1.]])
        pose = rigid(rotation(.1, .2, .3), [1, 0, .3])
        depth = np.full((24, 40), 2.)
        cloud, rows, cols = backproject(depth, K, pose)
        idx, u, v, z = project(cloud, pose, K, 40, 24)
        np.testing.assert_allclose(u, cols[idx] + .5)
        np.testing.assert_allclose(v, rows[idx] + .5)
        np.testing.assert_allclose(z, 2.)

    def test_thumbnail_keeps_rays(self):
        K = np.array([[900., 0, 640], [0, 900, 360], [0, 0, 1]])
        small = thumbnail(K, (1280, 720), (518, 294))
        pixel = np.array([1000., 100, 1])
        np.testing.assert_allclose(np.linalg.inv(small) @ (pixel * [518 / 1280, 294 / 720, 1]), np.linalg.inv(K) @ pixel)

    def test_front_layer_and_confidence(self):
        depth = np.zeros((30, 40), np.float32)
        depth[8:22, 15:25] = 5.
        depth[13:20, 16:24] = 2.
        depth[10, 18] = .4
        frame = dict(w=40, h=30, image="证据")
        data = dict(depth=depth, pose=np.eye(4), source="lidar",
                    K=np.array([[80, 0, 20], [0, 80, 15], [0, 0, 1]]))
        obs = observation(frame, data, dict(label="箱子", box=[15, 8, 25, 22]))
        self.assertAlmostEqual(obs["point"][2], 2.)
        self.assertFalse(merge_views([obs], "a")["certain"])
        other = dict(obs, image="第二张")
        self.assertTrue(merge_views([obs, other], "b")["certain"])
        self.assertFalse(merge_views([dict(obs, support=1), dict(other, support=2)], "c")["certain"])
        self.assertFalse(merge_views([obs, dict(other, point=other["point"] + 1.)], "d")["certain"])

    def test_camera_depth_and_sharpest_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(tmp)
            cfg["geometry"]["body_height"] = 0.
            scene = Scene.create(cfg, "深度")
            link = Gateway()
            robot = AppRobot(link)
            robot.pose_at = lambda _: (0., 0., 0., 0.)
            depth = dict(source="camera", w=1, h=1, hfov=90., near=.2, far=8., age=.1,
                         data=base64.b64encode(bytes([1])).decode())
            link.media = lambda *_: depth
            rec = Recorder(robot, scene, cfg)
            now = time.monotonic()
            for t, image in ((now-.2, Image.new("RGB", (32, 32))), (now-.1, Image.effect_noise((32, 32), 40))):
                buf = io.BytesIO()
                image.save(buf, "JPEG")
                rec.consider(dict(at=t, camera=dict(jpeg=base64.b64encode(buf.getvalue()).decode())))
            rec.flush()
            self.assertEqual(len(scene.frames), 1)
            frame = scene.frames[0]
            self.assertEqual(frame["t"], now-.1)
            np.testing.assert_allclose(depth_cloud(scene, frame, 0.), [[.2, 0., 0.]])
            depth["source"] = "lidar"
            write_private(scene.root / frame["depth"], json.dumps(depth))
            self.assertIsNone(depth_cloud(scene, frame, 0.))
            robot.pose_at = lambda _: (1., 1., 0., math.pi)
            rec.consider(dict(at=3.))
            self.assertIsNone(rec.best)

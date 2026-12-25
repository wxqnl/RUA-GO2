"""标点、身份、增量更新和离线重算的回归，不依赖模型或办公室坐标。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rua import mapview
from rua.config import Config
from rua.floor import FREE, Floor
from rua.inventory import geometry, reconcile, refresh, visibility
from rua.object_index import resolve_object, update
from rua.reindex import reindex
from rua.scene import Scene


class InventoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = Scene.create(Config(tmp.name), "测试场地")
        f = Floor.of(np.full((120, 120), FREE, np.uint8), .05, (-2., -3.), 0.)
        self.s.save_map("m", 1, f.packet, [])
        self.s.frames.extend(dict(image=str(i), x=0., y=i*.22, yaw=0., w=640, h=360, file="%d.jpg" % i)
                             for i in range(4))
        self.file = self.s.root / "scene.json"

    def item(self, key="o1", label="台灯", y=0., score=.95):
        evidence = []
        for k, (origin, proj) in geometry(self.s).items():
            u, v, w = proj @ (np.array([2., y, .6])-origin)
            box = [u/w-.04, v/w-.06, u/w+.04, v/w+.06]
            evidence.append(dict(image=k, box=box, source="rgbd", samples=200, confidence=score))
        return dict(id=key, label=label, x=2., y=y, z=.6, certain=True, views=len(evidence),
                    spread_m=.04, room="r1", evidence=evidence)

    def test_alias_keeps_earliest_id_and_every_photo_votes_once(self):
        self.s.data["objects"] = [self.item("o80", "绿植"), self.item("o9", "植物", .02)]
        refresh(self.s)
        obj, = self.s.data["objects"]
        self.assertEqual((obj["id"], obj["aliases"], obj["views"]), ("o9", ["o80"], 4))
        self.assertTrue(obj["confirmed"])
        self.assertIs(resolve_object([obj], " O80 "), obj)
        self.assertIsNone(self.s.object_by_id("o777"))
        self.assertEqual(self.s.data["aliases"], {"o80": "o9"})
        update(self.s, [], [], [])
        self.assertEqual(self.s.object_by_id("o80")["id"], "o9")

    def test_repeated_shot_low_confidence_and_invalid_name(self):
        self.s.data["objects"] = [self.item("o2", score=.1), self.item("o3", "o42")]
        refresh(self.s)
        self.assertIn("置信", self.s.object_by_id("o2")["reason"])
        self.assertTrue(self.s.object_by_id("o3")["invalid"])
        for frame in self.s.frames:
            frame["y"] = 0.
        self.s.data["objects"] = [self.item()]
        refresh(self.s)
        self.assertFalse(self.s.object_by_id("o1")["confirmed"])
        self.assertEqual(self.s.object_by_id("o1")["quality"]["positions"], 1)

    def test_conflicting_categories_and_separate_instances(self):
        self.s.data["objects"] = [self.item(), self.item("o2", "玩偶", .07), self.item("o3", y=.5)]
        refresh(self.s)
        self.assertEqual(len(self.s.data["objects"]), 3)
        self.assertTrue(self.s.object_by_id("o1")["confirmed"])
        self.assertIn("重合", self.s.object_by_id("o2")["reason"])
        self.assertTrue(self.s.object_by_id("o3")["confirmed"])

    def test_default_map_excludes_weak_and_invalid(self):
        self.s.data["objects"] = [self.item(), self.item("o2", "玩偶", .07), self.item("o3", "o60")]
        refresh(self.s)
        def draw(rows, **kw):
            return mapview.render(self.s, self.s.floor, self.s.spaces(), None, rows, [], **kw)
        rows = self.s.data["objects"]
        self.assertEqual(draw(rows), draw([self.s.object_by_id("o1")]))
        self.assertNotEqual(draw(rows), draw(rows, show_pending=True))
        self.assertEqual(draw(rows, show_pending=True), draw(rows[:-1], show_pending=True))

    def test_no_floor_save_and_deferred_verification(self):
        obj = self.item()
        floor = self.s.floor
        self.s.floor = None
        self.s.data.update(generation="draft", indexed=4, objects=[obj])
        self.s.save()
        self.assertEqual(json.loads(self.file.read_text())["objects"], [obj])
        refresh(self.s, batch=dict(objects=[obj], indexed=5))
        self.assertEqual(self.s.data["indexed"], 5)
        self.assertNotIn("confirmed", obj)
        self.assertNotIn("inventory_version", self.s.data)
        self.s.floor = floor
        refresh(self.s)
        self.assertTrue(self.s.object_by_id("o1")["confirmed"])

    def test_two_nearby_stations_agree_even_with_no_lidar_or_depth_count(self):
        self.s.frames[1]["y"] = .11
        obj = self.item()
        obj.update(evidence=obj["evidence"][:2], views=2, spread_m=.43, certain=False,
                   confirmed=False, reason="旧规则", aliases=["o5"])
        for e in obj["evidence"]:
            e.pop("samples")
        self.s.data.update(objects=[obj], inventory_version=1, aliases={"o5":"o1"})
        refresh(self.s)
        self.assertTrue(self.s.object_by_id("o5")["confirmed"])
        self.assertEqual(self.s.object_by_id("o1")["reason"], "")

    def test_disjoint_reprojections(self):
        obj = self.item()
        obj["evidence"] = [obj["evidence"][0], self.item(y=.9)["evidence"][1]]
        obj["views"] = 2
        self.s.data["objects"] = [obj]
        refresh(self.s)
        self.assertIn("投回", self.s.object_by_id("o1")["reason"])

    def test_missing_only_counts_detected_unobstructed_frames(self):
        self.s.frames.extend(dict(self.s.frames[0], image=str(i), y=.08*i) for i in range(4, 7))
        lit = self.item()
        lit.update(evidence=[lit["evidence"][0], lit["evidence"][3]], views=2)
        other = self.item("o2", "挂画", y=.9)
        hits = np.array([[2., 0., .6], [2., .9, .6]])
        self.s.data["objects"] = [lit]
        refresh(self.s, hits)
        self.assertTrue(self.s.object_by_id("o1")["confirmed"])
        self.s.data["objects"] = [lit, other]
        refresh(self.s, hits)
        self.assertIn("没有识别", self.s.object_by_id("o1")["reason"])
        # 其他照片虽然有识别结果，但前方有墙，不能作反证。
        wall = np.mgrid[.94:1.06:.03, -.2:1.2:.03, .01:1.2:.03].reshape(3, -1).T
        self.s.data["objects"] = [lit, other]
        refresh(self.s, np.vstack([hits, wall]))
        self.assertTrue(self.s.object_by_id("o1")["confirmed"])

    def test_stacked_items_can_share_xy_before_verification(self):
        top = self.item()
        low = dict(self.item("o2", "台面"), z=.3)
        for e in low["evidence"]:
            p, projection = geometry(self.s)[e["image"]]
            u, v, depth = projection @ (np.array([2., 0., .3])-p)
            e["box"] = [u/depth-.22, v/depth-.08, u/depth+.22, v/depth+.08]
        self.s.data["objects"] = [top, low]
        layer = np.array([[2., y, .3] for y in np.arange(-.25, .26, .02)])
        refresh(self.s, np.vstack([layer, [2., 0., .6]]))
        self.assertTrue(all(o["confirmed"] for o in self.s.data["objects"]))
        self.assertEqual(self.s.object_by_id("o1")["y"], 0.)
        self.assertGreater(abs(self.s.object_by_id("o2")["y"]), .1)

    def test_upper_surface_moves_but_its_contents_below_do_not(self):
        wide, item = self.item("o1", "台面"), dict(self.item("o2", "收纳篮"), z=.3)
        for e in wide["evidence"]:
            e["box"][0] -= .15
            e["box"][2] += .15
        for e in item["evidence"]:
            origin, proj = geometry(self.s)[e["image"]]
            u, v, z = proj @ (np.array([2., 0., .3])-origin)
            e["box"] = [u/z-.04, v/z-.06, u/z+.04, v/z+.06]
        self.s.data["objects"] = [wide, item]
        cloud = np.array([[x, y, .6] for x in np.arange(1.7, 2.31, .05)
                          for y in np.arange(-.3, .31, .05)])
        refresh(self.s, np.vstack([cloud, [2., 0., .3]]))
        self.assertTrue(all(o["confirmed"] for o in self.s.data["objects"]))
        self.assertEqual(self.s.object_by_id("o2")["y"], 0.)
        surface = self.s.object_by_id("o1")
        self.assertGreater(np.hypot(surface["x"]-2., surface["y"]), .1)
        self.assertAlmostEqual(surface["z"], .6)

    def test_depth_occlusion_needs_a_hit_on_the_same_ray(self):
        target, other = self.item(), self.item("o2", "挂画", y=.9)
        target.update(evidence=target["evidence"][2:], views=2, quality=dict(width=.2))
        frames = geometry(self.s)
        points = np.array([[2., 0., .6], [2., .9, .6]])
        def misses(samples):
            visibility([target], [target, other], frames, points, self.s.floor, lambda: None, samples)
            return target["quality"]["misses"]
        origin, _ = frames["0"]
        point = np.array([2., 0., .6])
        front = (origin+point)/2
        self.assertEqual(misses([]), 2)
        self.assertEqual(misses([("0", front)]), 1)
        self.assertEqual(misses([("0", front+[0., .25, 0.])]), 2)
        self.assertEqual(misses([("0", 2*point-origin)]), 2)

    def test_aisle_correction_needs_one_unambiguous_surface(self):
        frames = geometry(self.s)
        def locate(points):
            o = self.item()
            o["evidence"][-1] = self.item(y=.18)["evidence"][-1]
            o.update(_raw=np.array([2., 0., .6]), quality=dict(positions=4, width=.3, height=.3))
            # 先让合成点落在最后一张照片的框外，两个量测位置都能投回全部框。
            for e in o["evidence"][:-1]:
                e["box"][0] -= .12
                e["box"][1] -= .15
                e["box"][3] += .15
            o["evidence"][-1]["box"][2] -= .035
            o["evidence"][-1]["box"][0] -= .15
            o["evidence"][-1]["box"][3] += .15
            reconcile(o, frames, points, list(points), self.s.floor)
            return o
        a = np.array([[2., .18, z] for z in (.595, .600, .605)])
        b = a - [0., 0., .28]
        self.assertAlmostEqual(locate(a)["y"], .18)
        self.assertEqual(locate(np.vstack([a, b]))["y"], 0.)

    def test_migrate_from_original_camera_points_once(self):
        depth = np.full((360, 640), 2., dtype=np.float32)
        boxes = [[dict(label="摆件", box=(np.array(e["box"])*[640,360,640,360]).tolist())]
                 for e in self.item()["evidence"]]
        update(self.s, self.s.frames, boxes, [depth]*len(boxes))
        obj, = self.s.data["objects"]
        before = obj["x"]
        obj.update(x=before+.8, confirmed=False, reason="旧定位")
        self.s.data["inventory_version"] = 1
        refresh(self.s)
        current = self.s.object_by_id(obj["id"])
        self.assertTrue(current["confirmed"])
        self.assertAlmostEqual(before, current["x"], places=3)
        once = json.dumps(self.s.data)
        refresh(self.s)
        self.assertEqual(once, json.dumps(self.s.data))

    def test_cancel_preserves_previous_table(self):
        self.s.data["objects"] = [self.item()]
        before = json.dumps(self.s.data)
        def stop():
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            refresh(self.s, check=stop)
        self.assertEqual(json.dumps(self.s.data), before)

    def test_backup_repeat_and_concurrent_edit(self):
        self.s.data["objects"] = [self.item()]
        self.s.save()
        raw = self.file.read_bytes()
        stats = reindex(self.s.root)
        self.assertEqual(Path(stats["backup"]).read_bytes(), raw)
        self.assertEqual(stats["confirmed"], 1)
        once = self.file.read_bytes()
        self.assertNotEqual(stats["backup"], reindex(self.file)["backup"])
        self.assertEqual(self.file.read_bytes(), once)
        with patch("rua.reindex.refresh", side_effect=lambda s: self.file.write_bytes(raw)):
            with self.assertRaises(RuntimeError):
                reindex(self.file)
        self.assertEqual(self.file.read_bytes(), raw)

    def test_old_index_publishes_grades_without_editing_on_open(self):
        self.s.data.update(generation="g", indexed=4, objects=[self.item()])
        scene = Scene(self.s.root, self.s.data)
        scene.save()
        self.assertNotIn("confirmed", scene.data["objects"][0])
        rows = scene.data["objects"] = [self.item()]
        del rows[0]["views"]
        scene.save()
        self.assertEqual(rows[0]["views"], 4)
        self.assertTrue(rows[0]["confirmed"])

    def test_live_confidence_survives_projection(self):
        frames = self.s.frames
        depth = np.full((360, 640), 2., dtype=np.float32)
        boxes = []
        for e in self.item()["evidence"]:
            boxes.append([dict(label="物件", box=(np.array(e["box"])*[640,360,640,360]).tolist(),
                               confidence=.2)])
        update(self.s, frames, boxes, [depth]*len(frames))
        obj, = self.s.data["objects"]
        self.assertFalse(obj["confirmed"])
        self.assertEqual(obj["quality"]["confidence"], .2)

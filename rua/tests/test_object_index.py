"""独立物体索引。在临时地图上验证不调用三维流程。"""
import json
import math
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rua.config import Config
from rua.floor import FREE, Floor
from rua.geometry import Camera
from rua.harness import Harness
from rua.llm import ScriptModel, instructions
from rua.object_index import observe, update
from rua.recorder import Recorder
from rua.robot import Robot
from rua.scene import Scene
from rua.skills import Skills, available_tools


class IndexTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = Config(tmp.name)
        self.s = Scene.create(self.config, "实验")
        self.floor = Floor.of(np.full((110, 110), FREE, np.uint8), .05, (-2., -2.), 0.)
        self.s.save_map("m", 1, self.floor.packet, [])
        self.s.data["rooms"][0].update(explored=True, name="甲")
        self.s.data["trail"] = [[0., 0.]]
        self.box = dict(label="杯子", box=[54, 30, 74, 42])
        self.frames = [dict(image=str(i), x=0., y=.01*i, yaw=0., t=float(i),
                            file="%d.jpg" % i, w=128, h=72) for i in range(3)]
        self.d = np.full((72, 128), 1.5, np.float32)

    def add(self, frames):
        self.s.frames.extend(frames)
        return update(self.s, frames, [[self.box]]*len(frames), [self.d]*len(frames))

    def test_disabled_has_no_model_entry_or_prerequisite(self):
        self.add(self.frames[:2])
        r = Robot()
        r.status.update(state="idle", map="m", pose={"x":0.}, map_revision=1, control="free", battery_percent=82, motion_enabled=True)
        r.track(dict(x=0., y=0., yaw=0.))
        r.online = r.simulated = True
        r.refresh = lambda: r.status
        harness = Harness(r, self.config)
        harness.begin()
        skills = Skills(harness, ScriptModel())
        self.assertNotIn("reconstruct", skills.tools)
        tools = available_tools(False)
        self.assertNotRegex(instructions(tools)+json.dumps(tools, ensure_ascii=False), "重建|reconstruct")
        self.assertFalse(harness.invoke(skills, "reconstruct", {})["ok"])
        with patch.object(Scene, "waiting", new_callable=unittest.mock.PropertyMock, side_effect=AssertionError), \
                patch("rua.recon.reconstruct", side_effect=AssertionError):
            self.assertIn("杯子", str(skills.get_state()))
            self.assertTrue(skills.finish_task("看到了杯子")["report"])
            with patch.object(skills, "object_spots", return_value=[]), patch("rua.mapview.render", return_value=b"a"):
                self.assertIn("杯子", str(skills.find_object("杯子")))
            self.assertEqual(skills.pick("杯子")[0], "object")
            skills.begin("这里是书房")
            skills.name_room(skills.scene.data["rooms"][0]["id"], "书房")
        self.config["vggt"]["enabled"] = True
        self.assertIn("reconstruct", Skills(harness, ScriptModel()).tools)

    def test_camera_records_and_identity_survive_shift_refit_and_reload(self):
        self.add(self.frames[:2])
        original = dict(self.s.data["objects"][0])
        obs = self.s.data["observations"][0]
        np.testing.assert_allclose(obs["camera_point"], [0., 0., 1.5], atol=1e-12)
        self.assertNotIn("point", obs)
        self.assertEqual(obs["image"], "0")
        self.s.shift(0, 0, ((.2, .3, math.pi/2), (0., 0.)))
        rotated = self.s.data["objects"][0]
        self.assertAlmostEqual(rotated["x"], .2-original["y"], places=3)
        self.assertAlmostEqual(rotated["y"], .3+original["x"], places=3)
        fixes = Mock()
        fixes.pose.side_effect = lambda t,x,y,yaw,*_: dict(x=x+.1, y=y, yaw=yaw)
        fixes.path.side_effect = np.asarray
        self.s.refit(0, 0, fixes)
        self.s.save()
        scene = Scene.latest(self.config)
        now, = scene.data["objects"]
        self.assertAlmostEqual(now["x"], .3-original["y"], places=3)
        self.assertEqual(now["id"], original["id"])
        self.assertEqual(scene.data["observations"][0], obs)
        self.assertIsNone(scene.data["recon"])

    def test_single_cannot_approach_and_extension_keeps_id(self):
        self.add(self.frames[:1])
        self.assertFalse(self.s.data["objects"])
        first, = self.s.data["pending"]
        self.assertFalse(first["certain"])
        self.add(self.frames[1:])
        obj, = self.s.data["objects"]
        self.assertEqual((obj["views"], obj["id"]), (3, first["id"]))
        self.assertFalse(self.s.data["pending"])
        self.assertEqual(len(self.s.data["observations"]), 3)

    def test_lidar_fallback_and_empty_return(self):
        camera = Camera(self.config["geometry"])
        pose = camera.in_map(self.frames[0])
        points = np.array([[x,y,1.5] for x in np.arange(-.15,.16,.02) for y in np.arange(-.15,.16,.02)])
        points = points @ pose[:3,:3].T + pose[:3,3]
        hit, = observe(self.frames[0], [self.box], None, points, camera, 0.)
        self.assertEqual(hit["source"], "lidar")
        self.assertAlmostEqual(hit["camera_point"][2], 1.5)
        self.assertEqual(observe(self.frames[0], [self.box], None, points[:0], camera, 0.), [])

    def test_foreground_edge_is_not_the_center(self):
        d = self.d.copy()
        d[:, :59] = d[:, 69:] = .6
        camera = Camera(self.config["geometry"])
        hit, = observe(self.frames[0], [self.box], d, [], camera, 0.)
        self.assertAlmostEqual(hit["camera_point"][2], 1.5)

    def test_existing_map_keeps_published_table(self):
        self.s.data.update(objects=[dict(id="o77", label="柜", x=1., y=0., z=.6, certain=True, room="r1")],
                           recon=dict(method="vggt"), generation="old")
        self.s.save()
        s = Scene.latest(self.config)
        self.assertEqual(s.summary()["objects"][0]["id"], "o77")
        self.add(self.frames[:2])
        self.assertIn("o77", {o["id"] for o in self.s.data["objects"]})
        self.assertEqual(self.s.data["generation"], "old")

    def test_identification_overlaps_recording_and_never_blocks_motion(self):
        started, release = threading.Event(), threading.Event()
        def detect(*_):
            started.set()
            release.wait(4)
            return [self.box]
        r = Robot()
        vision = Mock(detect=Mock(side_effect=detect))
        rec = Recorder(r, self.s, self.config, vision).start()
        self.addCleanup(rec.close)
        self.addCleanup(release.set)
        rec.best = (1, (0.,0.,0.,0.), b"first", dict(self.frames[0]), True, False)
        rec.flush()
        rec.best = (1, (0.,0.,0.,0.), b"clear", dict(self.frames[0]), False, True)
        rec.flush()
        self.assertTrue(started.wait(2))
        self.assertEqual(vision.detect.call_count, 1)
        rec.best = (1, (0.,0.,0.,0.), b"second", dict(self.frames[1]), False, False)
        rec.flush()
        self.assertTrue(rec.active)
        self.assertEqual(rec.index.ready(self.s.frames), [[], []])
        rec.stop()
        rec.develop(Mock())
        release.set()
        for job in rec.index.jobs.values():
            job.result(2)
        self.assertEqual(rec.index.ready(self.s.frames), [[self.box], [self.box]])
        self.assertEqual(vision.detect.call_count, 2)
        self.assertEqual((self.s.root/self.s.frames[0]["file"]).read_bytes(), b"clear")

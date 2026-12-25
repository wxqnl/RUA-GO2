"""只用临时场景、离线图像和模拟数据，绝不启动相机或连接驱动。"""
import base64
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from rua.config import Config
from rua.native.driver import Driver
from rua.native.d435 import retain, sample_time
from rua.recon import FUSION_VERSION, legacy_cloud, reconstruct
from rua.recorder import Recorder
from rua.robot import Interrupted
from rua.scene import Scene


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "需要 MuJoCo 仿真环境")
class RenderTests(unittest.TestCase):
    def test_only_idle_renderers_release_scene_textures(self):
        from rua.world.eye import Eye
        eye = Eye.__new__(Eye)
        eye.head, eye.sensor, eye.chase = Mock(), Mock(), Mock()
        sensor = eye.sensor
        eye.used = dict(sensor=1., chase=4.)
        eye.release_idle(5.)
        eye.release_idle(5.1)
        self.assertIsNone(eye.sensor)
        sensor.close.assert_called_once()
        sensor._gl_context.make_current.assert_called_once()
        eye.head.close.assert_not_called()
        eye.chase.close.assert_not_called()

    def test_releasing_depth_does_not_destroy_head_framebuffer(self):
        import mujoco
        from rua.world.eye import Eye

        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><geom type="box" size=".4 .4 .2" rgba=".9 .2 .1 1"/></worldbody></mujoco>')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        eye = Eye.__new__(Eye)
        eye.chase, eye.used = None, {"sensor": 0.}
        with mujoco.Renderer(model, 128, 192) as eye.head:
            eye.sensor = mujoco.Renderer(model, 96, 128)
            eye.sensor.update_scene(data)
            eye.sensor.render()
            eye.head.update_scene(data)
            before = eye.head.render()
            eye.release_idle(4.)
            self.assertGreater(float(before.std()), 1.)
            np.testing.assert_array_equal(eye.head.render(), before)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cfg = Config(folder.name)
        s = self.scene = Scene.create(self.cfg, "旧图")
        s.floor = SimpleNamespace(floor_z=-.4)
        s.layout = Mock()
        s.layout.seen_from.return_value = "r1"
        s.data.update(generation="old", built=2, indexed=2, map="map-test.pcd",
                      recon=dict(method="vggt", mesh=True, area_m2=.2, doubt=.978))
        s.reconstruction.mkdir()
        (s.reconstruction / "mesh.bin.gz").write_bytes(b"old")
        np.save(s.root / "lidar.npy", np.array([[-1., 0., 0.]]))
        for i in range(2):
            s.frames.append(dict(x=0., y=0., yaw=0., image=str(i), file="%d.jpg" % i, w=64, h=48))
            Image.new("RGB", (64, 48)).save(s.root / s.frames[-1]["file"])
        view = dict(label="书", box=[.2, .2, .8, .8], image="0", point=[99, 99, 99], asked=True)
        (s.reconstruction / "views.json").write_text(json.dumps([view]))

    def test_cache_upgrade_reuses_boxes_but_recomputes_depth(self):
        def predict(scene, config, indices, todo, out, *args):
            for i in indices:
                np.savez(out / ("%04d.npz" % i), pose=np.eye(4), depth=np.full((48, 64), 1.5),
                         K=np.array([[30., 0, 32], [0, 30., 24], [0., 0., 1.]]), source="vggt")
            for name in ("mesh.bin.gz", "mesh.webp"):
                (out / name).write_bytes(b"new")
            return dict(mesh=True, area_m2=3.)
        with patch("rua.recon.predict", side_effect=predict) as worker:
            first = reconstruct(self.scene, self.cfg, Mock(), Mock())
            self.assertEqual(first["fusion_version"], FUSION_VERSION)
            self.assertEqual(reconstruct(self.scene, self.cfg, Mock(), Mock()), first)
            worker.assert_called_once()
        view, = json.loads((self.scene.reconstruction / "views.json").read_text())
        np.testing.assert_allclose(view["point"], [0., 0., 1.5], atol=1e-10)
        self.assertTrue(view["asked"])
        self.assertEqual((self.scene.root / "old/mesh.bin.gz").read_bytes(), b"old")

    def test_failed_upgrade_preserves_good_mesh(self):
        self.scene.data["recon"]["area_m2"] = 8.
        with patch("rua.recon.predict", side_effect=RuntimeError), self.assertRaisesRegex(ValueError, "保留"):
            reconstruct(self.scene, self.cfg, Mock(), Mock())
        self.assertEqual(self.scene.data["generation"], "old")

    def test_cancel_during_projection_does_not_leave_staging_files(self):
        with patch("rua.recon.persist", side_effect=RuntimeError), self.assertRaises(Interrupted):
            reconstruct(self.scene, self.cfg, Mock(), Mock(side_effect=[None, Interrupted("停止")]))
        self.assertEqual(self.scene.data["generation"], "old")
        self.assertEqual(list(self.scene.root.glob("recon-*")), [])

    def test_manifest_failure_rolls_back_in_memory_and_on_disk(self):
        with patch("rua.recon.persist", side_effect=RuntimeError), patch.object(self.scene, "save", side_effect=OSError):
            with self.assertRaises(OSError):
                reconstruct(self.scene, self.cfg, Mock(), Mock())
        self.assertEqual(self.scene.data["generation"], "old")
        self.assertEqual(list(self.scene.root.glob("recon-*")), [])

    def test_stuck_queue_and_closed_stdout_are_both_cancellable(self):
        import sys
        from rua.recon import predict
        base = self.cfg.home
        (base / "vggt/vggt").mkdir(parents=True)
        worker = base / "mock-worker"
        self.cfg["vggt"]["python"] = str(worker)
        for wait, error in [(True, TimeoutError), (False, Interrupted)]:
            line = 'print(json.dumps(dict(wait=True)), flush=True)' if wait else 'os.close(1)'
            worker.write_text('#!/bin/sh\nexec "' + sys.executable + '" -c \'import sys, os, json, time; sys.stdin.read(); '
                              + line + '; time.sleep(8)\'\n')
            worker.chmod(0o700)
            check = Mock() if wait else Mock(side_effect=[None, Interrupted("停止")])
            with patch("rua.recon.QUEUE_TIMEOUT", 0.), self.assertRaises(error):
                predict(self.scene, self.cfg, [0, 1], [], self.scene.root, Mock(), check)

    def test_cancel_before_worker_reads_a_large_request(self):
        import sys
        import time
        from rua.recon import predict
        base = self.cfg.home
        (base / "vggt/vggt").mkdir(parents=True)
        worker = base / "blocked-worker"
        worker.write_text('#!/bin/sh\nexec "' + sys.executable + '" -c \'import time; time.sleep(5)\'\n')
        worker.chmod(0o700)
        self.cfg["vggt"].update(python=str(worker), model="x" * 500000)
        start = time.monotonic()
        with self.assertRaises(Interrupted):
            predict(self.scene, self.cfg, [0, 1], [], self.scene.root, Mock(), Mock(side_effect=Interrupted("停止")))
        self.assertLess(time.monotonic() - start, 2.)
        self.assertFalse(list(self.scene.root.rglob("request.json")))

    def test_legacy_rays_only_when_no_refitted_cloud(self):
        folder = self.cfg.home / "maps/map-test"
        folder.mkdir(parents=True)
        points = np.random.default_rng(7).uniform([-2., -2., -.28], [2., 2., -.274], (3800, 3))
        starts = np.repeat(np.arange(10) * .03, 380)
        np.save(folder / "rays.npy", np.column_stack([starts, starts, points]))
        cloud, z = legacy_cloud(self.scene, self.cfg, points)
        self.assertGreater(len(cloud), 1000)
        self.assertAlmostEqual(z, -.277, delta=.005)
        self.assertEqual(self.scene.floor.floor_z, -.4)
        np.save(folder / "cloud.npy", points)
        self.assertIsNone(legacy_cloud(self.scene, self.cfg, points))

    def test_global_clock_uses_capture_not_usb_delivery(self):
        rs = SimpleNamespace(timestamp_domain=SimpleNamespace(global_time=1, system_time=2),
                             frame_metadata_value=SimpleNamespace(time_of_arrival=7))
        frame = Mock()
        frame.get_frame_timestamp_domain.return_value = 1
        frame.get_timestamp.return_value = 99930.
        frame.get_frame_metadata.return_value = 99990.
        self.assertAlmostEqual(sample_time(frame, rs, 20., 100.), 19.93)
        frame.get_frame_timestamp_domain.return_value = 3
        self.assertAlmostEqual(sample_time(frame, rs, 20., 100.), 19.99)
        frame.get_frame_metadata.return_value = 90000.
        self.assertIsNone(sample_time(frame, rs, 20., 100.))

    def test_selected_keyframe_fetches_nearest_pair_only(self):
        driver = Driver.__new__(Driver)
        buf = io.BytesIO()
        Image.new("RGB", (64, 48)).save(buf, "JPEG")
        driver.shots = {1: buf.getvalue(), 2: buf.getvalue()}
        driver.times = {1: 10., 2: 11.}
        driver.map_started = 9.998
        driver.depth_pipe = io.BytesIO()
        # 最近的一张在开图之前。录像进程一直开着，必须跨过它选开图之后的画面。
        pairs = [(9.997, None, None, .001), (10.012, None, None, .001)]
        with patch("rua.native.driver.SHOTS", str(self.cfg.home / "shots")):
            driver.keep(1)
            driver.keep(2)
            with patch("rua.native.d435.encode", side_effect=lambda d, c, cal, units, dt: dict(
                    source="camera", units_m=units, dt=dt)) as encode:
                for line in driver.depth_pipe.getvalue().splitlines():
                    k, when, since = line.split()
                    retain(pairs, float(when), {}, str(self.cfg.home / "shots" / ("%d.rgbd" % int(k))), float(since))
                encode.assert_called_once()
            self.assertIsNone(driver.depth(2))
            robot = Mock(original=lambda k: driver.shots[k], depth=driver.depth)
            rec = Recorder(robot, self.scene, self.cfg)
            self.scene.frames.append(dict(k=1, image="a", w=32, h=24, paired=True, file="frames/a.jpg"))
            rec.develop(Mock())
            pair = json.loads((self.scene.root / self.scene.frames[-1]["rgbd"]).read_text())
            self.assertAlmostEqual(pair["dt"], .012)
            self.assertEqual(pair["units_m"], .001)


@unittest.skipUnless(importlib.util.find_spec("cv2"), "需要 OpenCV")
class RGBDTests(unittest.TestCase):
    def setUp(self):
        from rua import rgbd
        self.rgbd = rgbd

    def test_axial_millimeters_color_extrinsic_and_occlusion(self):
        lens = dict(width=64, height=48, fx=40., fy=40., ppx=31.5, ppy=23.5)
        cal = dict(depth=lens, color=lens, depth_to_color=dict(R=np.eye(3), t_m=[.1, 0., 0.]))
        z = np.full((48, 64), 2000, np.uint16)
        z[:, 8:21] = 1000
        z[:, 38:48] = 0
        projected = self.rgbd.color_depth(z, cal, .001)
        self.assertAlmostEqual(projected[22, 10], 2.)
        self.assertAlmostEqual(projected[22, 23], 1.)  # 近处移四格，远处移两格，取最近的
        self.assertEqual(projected[22, 43], 0.)
        self.assertEqual(projected[22, 60], 2.)
        with self.assertRaises(ValueError):
            self.rgbd.color_depth(z.astype(np.uint8), cal, .001)

    def test_separate_optical_centers_and_rejected_pairs(self):
        import cv2
        lens = dict(width=640, height=480, fx=430., fy=430., ppx=319.5, ppy=239.5)
        cal = dict(depth=lens, color=lens, depth_to_color=dict(R=np.eye(3).tolist(), t_m=[0., 0., 0.]))
        z = np.full((480, 640), 2000, np.uint16)
        z[:240] = 1000
        gray = np.random.default_rng(3).integers(0, 255, z.shape, np.uint8)
        head = np.vstack([np.roll(gray[:240], 20, 1), np.roll(gray[240:], 10, 1)])
        encode = lambda a: base64.b64encode(cv2.imencode(".png", a)[1]).decode()
        packet = dict(source="camera", calibration=cal, dt=.003, units_m=.001, png=encode(z), jpeg=encode(gray))
        K = self.rgbd.intrinsics(lens)
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "extrinsic.json"
            paths, files = [], []
            for i in range(4):
                path = Path(folder) / ("%d.json" % i)
                path.write_text(json.dumps(packet))
                paths.append(str(path))
                files.append(str(path.with_suffix(".png")))
                cv2.imwrite(files[-1], head if i != 3 else head * 0)
            args = (K, z.shape, z.shape[::-1], cache)
            single, factory = self.rgbd.collect(paths[:1], files[:1], *args, color=lens)
            self.assertTrue(factory["rgbd_factory"])
            self.assertAlmostEqual(float(single[0][100, 9]), 1.)
            self.assertFalse(cache.exists())
            _, mismatch = self.rgbd.collect(paths[:1], files[:1], *args, color=dict(lens, fx=200.))
            self.assertEqual(mismatch["rgbd_frames"], 0)
            _, lack = self.rgbd.collect(paths[:2], files[:2], *args)
            self.assertEqual(lack["rgbd_frames"], 0)
            results, report = self.rgbd.collect(paths, files, *args)
            self.assertLess(report["rgbd_reproject_px"], .5)
            self.assertEqual(report["rgbd_frames"], 4)
            found = results[3]                            # 自己没有纹理也能复用共同外参
            with patch("rua.rgbd.solve", side_effect=AssertionError):
                reused, _ = self.rgbd.collect(paths[3:], files[3:], *args)
                np.testing.assert_array_equal(found, reused[0])
            saved = json.loads(cache.read_text())
            for bad in (dict(error=None), dict(error=10.), dict(pose=np.diag([-1., 1., 1., 1.]).tolist())):
                cache.write_text(json.dumps(dict(saved, **bad)))
                _, report = self.rgbd.collect(paths[3:], files[3:], *args)
                self.assertEqual(report["rgbd_frames"], 0)
        self.assertAlmostEqual(float(found[100, 9]), 0.)
        self.assertAlmostEqual(float(found[100, 100]), 1., delta=.01)
        self.assertAlmostEqual(float(found[300, 100]), 2., delta=.01)
        for bad in (dict(dt=.09), dict(source="lidar")):
            with self.assertRaises(ValueError):
                self.rgbd.decode(dict(packet, **bad))

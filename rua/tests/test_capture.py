"""只读采集、文件回放和控制台。所有样本都来自内存，测试不加载宇树 SDK。"""
import http.client
import importlib.util
import io
import json
import secrets
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from rua import capture, replay
from rua.config import Config
from rua.native.archive import Archive, packets, send
from rua.scene import Scene


class CaptureTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_dedicated_program_has_no_motion_or_slam_client(self):
        code = capture.source(interface="lo", seconds=1)
        compile(code, "capture.py", "exec")
        for name in ("SportClient", "slam_operate", "StopMove", "Move(", "Driver(", "control_lock"):
            self.assertNotIn(name, code)
        with patch("subprocess.Popen", side_effect=AssertionError):
            report = capture.receive(Config(self.root), self.root / "fake", seconds=2, simulate=True)
        self.assertTrue(report["ok"])
        for name in capture.CHANNELS:
            self.assertGreater(report["streams"][name]["frames"], 5)
        with Image.open(next((self.root / "fake/depth").glob("*.png"))) as im:
            self.assertTrue(np.all(np.array(im) == 1200))
        p, t = replay.points(next((self.root / "fake/xt16").glob("*.pcd")))
        np.testing.assert_allclose(t, [0., .09])
        self.assertAlmostEqual(p[0, 0], 1.171, places=5)

    def test_boundaries_drops_and_missing_camera_mark_bad_session(self):
        buf = io.BytesIO()
        for m, raw in capture.fake(1):
            if m["kind"] != "rgbd":
                send(buf, raw, **m)
        report = capture.Writer(self.root / "absent").receive(packets(io.BytesIO(buf.getvalue())), 1)
        self.assertFalse(report["ok"])
        self.assertFalse(report["streams"]["jpeg"]["ok"])
        damaged = capture.Writer(self.root / "broken")
        with self.assertRaises(ValueError):
            damaged.receive(packets(io.BytesIO(buf.getvalue()[:-5])), 1)
        self.assertFalse(json.loads((damaged.root / "quality.json").read_text())["complete"])

    def test_corrupt_point_time_and_skew_fail_quality(self):
        def bad():
            for m, raw in capture.fake(1):
                if m["kind"] == "xt16":
                    raw = raw[:-4] + bytes(4)
                if m["kind"] == "rgbd":
                    m["dt_ms"] = 17.
                yield m, raw
        report = capture.Writer(self.root / "bad").receive(bad(), 1)
        self.assertFalse(report["ok"])
        self.assertEqual(report["max_color_depth_ms"], 17.)
        self.assertEqual(report["streams"]["xt16"]["valid"], 0.)

    def test_usb_arrival_is_not_an_exposure_time(self):
        directory = self.root / "arrival"
        report = capture.Writer(directory).receive(
            ((dict(m, common_clock=False), raw) for m, raw in capture.fake(1)), 1)
        self.assertEqual(report["unclocked_rgbd"], 5)
        self.assertFalse(report["ok"])
        rows = replay.rows(directory, "depth")
        self.assertEqual(rows[0]["common_clock"], "0")
        self.assertTrue((directory / rows[0]["path"]).is_file())

    def test_archive_shares_depth_pipe_without_opening_hardware(self):
        frame = io.BytesIO()
        send(frame, b"z16", kind="rgbd")
        frame.seek(0)
        output = io.BytesIO()
        sink = Archive(output=output)
        sink.forward(frame)
        sink.pose(SimpleNamespace(position=(0., 0., .3), imu_state=SimpleNamespace(
            rpy=(0., 0., 0.), accelerometer=(0., 0., 9.8), gyroscope=(0., 0., 0.))))
        sink.head(b"image", 2.)
        sink.head(b"repeat", 2.)
        sink.close()
        output.seek(0)
        self.assertEqual([m["kind"] for m, _ in packets(output)], ["rgbd", "pose", "head", "end"])

    def test_no_queue_backlog_before_the_second_ssh_connection(self):
        out = io.BytesIO()
        sink = Archive(output=out)
        sink.ready.clear()
        for k in range(200):
            sink.head(b"pre-roll", 1.)
            sink.push(dict(kind="pose"))
        self.assertTrue(sink.pending.empty())
        sink.ready.set()
        sink.head(b"photo", 2.)
        sink.close()
        out.seek(0)
        it = packets(out)
        self.assertEqual(next(it)[1], b"photo")
        self.assertEqual(next(it)[0], dict(kind="end", dropped=0))

    @unittest.skipUnless(sys.platform == "linux", "Linux 抽象套接字")
    def test_local_relay_carries_raw_packets_without_a_second_camera(self):
        name = secrets.token_hex(12)
        archive = Archive(name=name)
        self.addCleanup(archive.close)
        cfg = Config(self.root)
        cfg["robot"].update(ssh="", python=sys.executable)
        def publish():
            if archive.ready.wait(5):
                for meta, raw in capture.fake(.4):
                    if meta["kind"] != "end":
                        archive.push(meta, raw)
            archive.close()
        thread = threading.Thread(target=publish, daemon=True)
        thread.start()
        report = capture.receive(cfg, self.root / "relay", seconds=0, name=name)
        thread.join(3.)
        self.assertTrue(report["ok"])
        self.assertEqual(report["streams"]["depth"]["frames"], 2)

    def test_invalid_archive_path_is_rejected(self):
        with self.assertRaises(ValueError):
            replay.local(self.root, "../elsewhere")
        with self.assertRaises(ValueError):
            replay.replay(self.root, self.root / "new")
        self.assertFalse((self.root / "new").exists())

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "需要 scipy")
    def test_same_patch_thickness_and_offset(self):
        rng = np.random.default_rng(87)
        xy = rng.uniform(-.4, .4, (1500, 2))
        z = rng.normal(0, .002, 1500)
        planes = replay.plane_stats(np.c_[xy, z], [np.c_[xy, z * 4 + .015], np.c_[xy, z]])
        self.assertTrue(planes)
        for patch in planes:
            self.assertGreater(patch["off"]["offset_mm"], patch["on"]["offset_mm"] + 8)
            self.assertGreater(patch["off"]["thickness_mm"], 3 * patch["on"]["thickness_mm"])

    def test_read_only_console_switches_without_a_robot(self):
        cfg = Config(self.root)
        for name in ("off", "on"):
            s = Scene.create(cfg, name)
            s.data.update(replay=True, map="replay-" + name, generation="demo", recon={"method": "vggt"})
            s.reconstruction.mkdir()
            (s.reconstruction / "cloud.json").write_text("[]")
            s.save()
        server = replay.viewer(self.root, 0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()

        def request(path, data=None):
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                conn.request("POST" if data else "GET", path, json.dumps(data) if data else None, {"X-RUA": server.token})
                result = conn.getresponse()
                return result.status, json.loads(result.read())
            finally:
                conn.close()
        state = request("/api/state")[1]
        self.assertFalse(state["agent"]["ready"])
        self.assertEqual(state["agent"]["provider"], "replay")
        before = state["scene"]
        self.assertEqual(request("/api/message", dict(text="去看看"))[0], 403)
        other = request("/api/scenes")[1][0]
        self.assertEqual(request("/api/reset", dict(what="scene", id=other["id"]))[0], 200)
        self.assertNotEqual(request("/api/state")[1]["scene"]["id"], before["id"])

"""只用内存驱动。重读磁盘，覆盖中途停止与制动回包不同步的情况。"""
import threading
import time
import unittest
from unittest.mock import Mock

from rua.link import LinkError
from rua.robot import Blocked
from rua.scene import Scene
from rua.tests import test_mapview


class StopPose(unittest.TestCase):
    def setUp(self):
        t = test_mapview.MapTools()
        t.setUp()
        self.addCleanup(t.doCleanups)
        self.s, self.h, self.r = t.s, t.h, t.r
        self.r.status["manual_enabled"] = True
        self.s.scene.data["places"] = [dict(name="入口", id="p1", x=1., y=1., yaw=.4)]
        self.s.remember()
        self.r.walk = Mock()

    def disk(self):
        return Scene.latest(self.s.config).data.get("pose")

    def sample(self, x=1.2):
        self.r.track(dict(x=x, y=1.1, yaw=-.3))

    def walk(self, move):
        self.r.walk.side_effect = move
        return self.h.invoke(self.s, "walk", dict(meters=.2))

    def test_done(self):
        def move(**kw):
            self.sample()
            return dict(reason="done")
        self.assertTrue(self.walk(move)["ok"])
        self.assertEqual(self.disk(), [1.2, 1.1, -.3])

    def test_failed_but_stopped(self):
        def move(**kw):
            self.sample()
            time.sleep(.34)
            self.sample()
            raise Blocked("通道有障碍")
        self.assertFalse(self.walk(move)["ok"])
        self.assertEqual(self.disk(), [1.2, 1.1, -.3])

    def test_halt_does_not_save_pose_before_braking(self):
        active = threading.Event()
        def move(**kw):
            active.set()
            self.r.halt.wait(2)
            self.r.check_halt()
        def pause():
            self.sample(1.08)
            time.sleep(.1)
            self.sample()
            time.sleep(.33)
            self.sample()
        self.r.pause = pause
        results = []
        worker = threading.Thread(target=lambda: results.append(self.walk(move)))
        worker.start()
        self.assertTrue(active.wait(2))
        self.h.stop()
        self.sample()
        worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertTrue(results[0]["interrupted"])
        self.assertTrue(self.r.halt.is_set())
        self.assertEqual(self.disk(), [1.2, 1.1, -.3])

    def test_lost_link_even_if_already_reconnected(self):
        def move(**kw):
            self.h.disconnect()
            self.sample()
            self.r.check_halt()
        self.walk(move)
        self.assertIsNone(self.disk())

    def test_unconfirmed_and_locate_after_restart(self):
        def move(**kw):
            self.sample()
            raise LinkError("无法确认停稳")
        self.assertTrue(self.walk(move)["stop_unconfirmed"])
        self.assertIsNone(self.disk())
        self.r.status["located"] = False
        self.r.localize = Mock()
        self.h.confirm = Mock()
        self.s.scene.data = Scene.latest(self.s.config).data
        result = self.h.invoke(self.s, "locate", {})
        self.assertFalse(result["ok"])
        self.assertTrue(result["needs_user"])
        self.assertIn("入口", result["summary"])
        self.h.confirm.assert_not_called()
        self.r.localize.assert_not_called()

    def test_wrong_revision(self):
        def move(**kw):
            self.sample()
            self.r.status["map_revision"] = 2
            return dict(reason="done")
        self.walk(move)
        self.assertIsNone(self.disk())

    def test_missing_stop_samples(self):
        def move(**kw):
            self.sample()
            raise ValueError("没有走完")
        self.walk(move)
        self.assertIsNone(self.disk())

    def test_success_without_new_pose_cannot_reuse_start(self):
        self.assertTrue(self.walk(lambda **kw: dict(reason="done"))["ok"])
        self.assertIsNone(self.disk())

    def test_brake_failure_invalidates_even_stable_pose(self):
        def move(**kw):
            self.sample()
            self.r.stop_failed = True
            return dict(reason="done")
        self.walk(move)
        self.assertIsNone(self.disk())

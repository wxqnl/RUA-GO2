"""收尾补拍的选择、里程、视差和索引复用。"""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from rua import second_view
from rua.config import DEFAULTS
from rua.geometry import Camera
from rua.floor import Floor, FREE
from rua.recon import detect_early


class SecondViewTests(unittest.TestCase):
    def setUp(self):
        self.floor = Floor.of(np.full((100, 100), FREE, np.uint8), .05, (0., 0.), 0.)
        self.frame = dict(file="f.jpg", image="f", w=640, h=360, x=1., y=1., yaw=0.)
        self.scene = SimpleNamespace(data={"geometry": DEFAULTS["geometry"], "recon": None},
                                     frames=[self.frame], previews={})
        self.area = SimpleNamespace(room="r", stops=3, walked=8., began=time.monotonic(),
                                    options=dict(max_m=40., max_stops=20, max_s=600.), floor=self.floor)
        self.skills = SimpleNamespace(request="", scene=self.scene, vision=Mock(), robot=Mock(cells={}, watchers=[], pose=(0.,0.,0.)),
                                      progress=Mock(), events=Mock(), call="scan")
        self.recorder = Mock(first=(0, 0), options={"max_frames": 160}, index=None)

    def test_budget_and_early_results(self):
        candidates = [dict(image="f", label=str(i), support=50, source="lidar") for i in range(6)]
        self.area.visit = Mock()
        def visit(spot):
            self.area.walked += .25
            r = self.skills.robot
            for dx, dy in [(0., .30), (.25, .30), (.25, 0.)]:
                r.watchers[-1]((time.monotonic(), r.pose[0]+dx, dy, 0.))
            r.pose = (r.pose[0]+.25, 0., 0.)
            return True
        self.area.visit.side_effect = visit
        with patch.object(second_view, "detect_frames", return_value=[[{"label": "杯子"}]]), \
                patch.object(second_view, "singles", return_value=candidates), \
                patch.object(second_view, "station", side_effect=lambda *a: {} if a[-1] < .25 else {"x": 1.}):
            for _ in range(2):
                second_view.complete(self.skills, self.area, self.recorder)
        self.assertEqual(self.area.visit.call_count, 3)
        self.assertAlmostEqual(self.scene.data["extra_views"]["r"][1], 2.55)
        self.assertAlmostEqual(self.area.walked, 10.55)
        self.assertEqual(self.skills.robot.watchers, [])
        self.assertEqual(self.area.options["max_m"], 40.)
        early = detect_early(self.scene, self.skills.vision)
        self.assertEqual(early["f.jpg"].result(), [{"label": "杯子"}])
        self.skills.vision.detect.assert_not_called()

    def test_shorter_budget_takes_precedence(self):
        self.area.options["max_m"] = 9.
        self.area.visit = Mock()
        self.scene.data["extra_views"] = {"r": (1, 2.8)}
        with patch.object(second_view, "detect_frames", return_value=[[]]), \
                patch.object(second_view, "singles", return_value=[dict(image="f", label="壶", support=25, source="rgbd")]), \
                patch.object(second_view, "station", return_value=None) as station:
            second_view.complete(self.skills, self.area, self.recorder)
        station.assert_not_called()
        self.area.visit.assert_not_called()
        self.assertEqual(self.area.options["max_m"], 9.)

    def test_station_needs_independent_angle_and_reachable_route(self):
        target = dict(origin=np.array([1., 2., .4]), point=np.array([3., 2., .4]), label="水杯")
        self.area.robot = SimpleNamespace(walked=[], pose=(1., 2., 0.))
        self.area.spots = lambda **_: [(1.8, 2., .8), (1., 3.5, 1.5)]
        args = self.area, target, Camera(DEFAULTS["geometry"]), (640, 360)
        self.assertIsNone(second_view.station(*args, 1.))
        self.assertAlmostEqual(second_view.station(*args, 2.)["y"], 3.5)

    def test_named_item_first_and_weak_single_excluded(self):
        self.area.rooms = Mock()
        self.area.rooms.at.return_value = self.area.rooms.seen_from.return_value = "r"
        depth = np.full((180, 320), 1.6)
        boxes = [dict(label="显示器", box=[200, 35, 320, 120], detail=True),
                 dict(label="杯子", box=[380, 70, 415, 105]), dict(label="误认", box=[15, 15, 16, 16])]
        found = second_view.singles(self.scene, self.area, self.scene.frames, [boxes], [depth], [], "找杯子", Mock())
        self.assertEqual([v["label"] for v in found], ["杯子", "显示器"])

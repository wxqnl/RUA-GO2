import math
import unittest
from unittest.mock import Mock

from rua.world.core_accept import CoreJudge


class Core(unittest.TestCase):
    def setUp(self):
        self.j = CoreJudge.__new__(CoreJudge)
        self.j.mode, self.j.error = "open", None
        self.j.origin = dict(x=0, y=0, yaw=0, z=.31)
        self.j.read = Mock(return_value=dict(x=-.04, y=-.96, yaw=-math.pi/2, contacts=0, walking=False))
        self.scene = dict(map="m", id="s", revision=1, frames=3, rooms=[dict(id="r", name="办公室", x=.1, y=.1)],
                          objects=[dict(id="o1", label="笔记本电脑")])
        self.floor = dict(floor_z=-.31)

    def test_arrival_evidence_not_an_unverified_report_or_wrong_target(self):
        moves = [("go_to", dict(target="o1"))]
        for phase in ("arrival", "enroute"):
            shot = dict(phase=phase, target="o1", label="笔记本电脑", image="frame")
            def score(p):
                self.j.returned(self.scene, moves, self.floor, self.scene, {"o1"}, p)
            score(shot)
            for bad in (None, dict(shot, label="显示器"), dict(shot, phase="view"), dict(shot, target="o2")):
                with self.assertRaises(RuntimeError):
                    score(bad)
        self.j.read.return_value["y"] = -.65
        with self.assertRaises(RuntimeError):
            score(shot)

    def test_index_can_downgrade_but_cannot_drop_old_ids(self):
        before = dict(self.scene, frames=1)
        after = dict(self.scene, objects=[])
        def check(scene):
            self.j.check_generation(scene, [("explore", {})], self.floor, before)
        with self.assertRaises(RuntimeError):
            check(after)
        check(dict(after, pending=before["objects"]))
        check(dict(after, aliases={"o1": "o0"}, objects=[dict(id="o0")]))

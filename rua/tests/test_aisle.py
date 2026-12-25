"""窄过道。2026-12-24 真机：办公区里 0.65～0.9 米宽的过道一律被当成走不通，狗不去，建图也不进。"""
import math
import time
import unittest
from unittest.mock import Mock

import numpy as np

from rua.config import DEFAULTS
from rua.explore import Explorer
from rua.floor import FREE, Floor, WALL
from rua.native import route
from rua.native.driver import Driver
from rua.native.fake import FakeDog
from rua.space import Rooms
from rua.tests.aisle_lab import scene, trial
from rua.tests.paper import Paper


def plane(*boxes, size=(8., 5.)):
    cells = np.full((round(size[1] * 20), round(size[0] * 20)), FREE, np.uint8)
    cells[:, [0, -1]] = cells[[0, -1]] = WALL
    for x0, y0, x1, y1 in boxes:
        cells[round(y0 * 20):round(y1 * 20), round(x0 * 20):round(x1 * 20)] = WALL
    return Floor.of(cells, .05, (0., 0.), 0.)


def aisle(width, y=2.5):
    return plane((3., 0., 5., y - width / 2), (3., y + width / 2, 5., 5.))


class Planning(unittest.TestCase):
    def test_narrow_aisle_is_used_only_when_enabled(self):
        floor = aisle(.5)
        with self.assertRaises(route.CommandError):
            route.route(floor, [], (1., 2.5), (7., 2.5))
        plan = route.route(floor, [], (1., 2.5), (7., 2.5), aisles=True)
        self.assertTrue(any(plan["tight"]))
        self.assertEqual(len(plan["tight"]), len(plan["path"]) - 1)
        self.assertTrue(floor.clear_path(plan["path"]))
        inside = [p for a, b in zip(plan["path"], plan["path"][1:]) for p in np.linspace(a, b, 50) if 3 < p[0] < 5]
        self.assertLess(max(abs(p[1] - 2.5) for p in inside), .05)          # 走正中

    def test_too_narrow_stays_refused(self):
        with self.assertRaises(route.CommandError):
            route.route(aisle(.35), [], (1., 2.5), (7., 2.5), aisles=True)

    def test_open_room_keeps_the_usual_plan(self):
        floor = plane((3., 0., 4., 2.))                                     # 只有一个桌角，另一侧很宽
        usual = route.route(floor, [], (1., 1.), (7., 1.))
        self.assertEqual(route.route(floor, [], (1., 1.), (7., 1.), aisles=True), usual)
        self.assertNotIn("tight", usual)

    def test_wide_detour_is_not_taken_just_because_it_is_wide(self):
        """宽路本来就通就照旧走宽路，不去钻缝。"""
        floor = plane((3., 1.4, 5., 3.2), (3., 3.7, 5., 5.))
        plan = route.route(floor, [], (1., 3.4), (7., 3.4), aisles=True)
        self.assertLess(min(p[1] for p in plan["path"]), 1.4)
        self.assertNotIn("tight", plan)

    def test_goal_must_leave_room_to_turn_back(self):
        floor = plane((3., 0., 8., 2.2), (3., 2.75, 8., 5.))                # 死胡同，进去转不了身
        with self.assertRaises(route.CommandError):
            route.route(floor, [], (1., 2.5), (6., 2.475), aisles=True)

    def test_door_too_narrow_is_still_reported(self):
        door = dict(id="n1", x=4., y=2.5, yaw=0., width=.5)
        with self.assertRaisesRegex(route.CommandError, "窄"):
            route.route(aisle(.5), [], (1., 2.5), (7., 2.5), [door], aisles=True)


class Walking(unittest.TestCase):
    """真正的规划和驱动，MuJoCo 里的狗。完整的一组在 aisle_lab。"""

    def check(self, *args, **kw):
        result = trial(*args, **kw)
        self.assertTrue(result["ok"], result)

    def test_straight_aisle(self):
        body, floor = scene(.6)
        self.check(body, floor, .6, 2, shift=.05)
        self.check(body, floor, .6, 0, obstacle="box")
        self.check(body, floor, .6, 0, obstacle="stop")

    def test_bent_aisle(self):
        body, floor = scene(.7, True)
        self.check(body, floor, .7, 0, True, shift=.03)


class Mapping(unittest.TestCase):
    def survey(self, aisles):
        # 两排桌子之间 0.8 米，那边还有半间房
        desks = [((-1.2, -1.95, 0.), (1.2, .5, .74)), ((-1.2, 1.3, 0.), (1.2, 4.15, .74))]
        dog = Paper(desks, start=(-3.5, .9, 0.))
        dog.aisles = aisles
        follow, dog.tight = dog.follow, []

        def go(path, yaw=None, tight=None):
            dog.tight.append(tight)
            return follow(path, yaw)
        dog.follow = go
        area = Explorer(dog, Rooms({}), dog.frames, dict(DEFAULTS["explore"], pause=0.), Mock(), Mock())
        area.run()
        self.assertEqual(dog.crashes, 0)
        return dog

    def test_explores_beyond_a_narrow_aisle(self):
        self.assertLess(max(p[0] for p in self.survey(False).path), 0.)
        dog = self.survey(True)
        self.assertGreater(max(p[0] for p in dog.path), 2.)
        self.assertTrue(any(t and any(t) for t in dog.tight))


class Turning(unittest.TestCase):
    def test_turns_in_an_aisle_only_with_live_clearance(self):
        robot = Mock(pose=(4., 2.5, 0.), aisles=True, walked=[])
        area = Explorer(robot, Mock(), [], dict(DEFAULTS["explore"], pause=0.), Mock(), Mock())
        area.surface, area.floor = np.empty((0, 2), int), aisle(.8)
        area.close, area.turnable = np.ones(area.floor.cells.shape, bool), area.floor.open_cells(.36)

        def walk(degrees, tight=False):
            self.assertTrue(tight)
            return dict(reason="obstacle")
        robot.walk.side_effect = walk
        self.assertFalse(area.turn(1., (4., 2.5)))
        self.assertEqual(robot.walk.call_count, 1)


class Beside(unittest.TestCase):
    def driver(self, points):
        d = Driver(FakeDog(), None, True, .3)
        d.lidar = time.monotonic(), np.array(points, float).reshape(-1, 3)
        return d

    def test_own_body_is_not_an_obstacle(self):
        own = [(-.15, side * .15, 0.) for side in (-1, 1) for _ in range(35)]            # 真机量到的自身回波
        self.assertEqual(self.driver(own).beside(math.pi), 0)

    def test_only_what_the_turn_sweeps_counts(self):
        leg = [(.28, .25, 0.)] * 5                                                        # 左前方一条桌腿
        self.assertGreaterEqual(self.driver(leg).beside(1.), 3)
        self.assertEqual(self.driver(leg).beside(-.8), 0)
        self.assertEqual(self.driver([(0., .45, 0.)] * 5).beside(math.pi), 0)


if __name__ == "__main__":
    unittest.main()

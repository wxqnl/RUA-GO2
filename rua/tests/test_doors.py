"""门洞对准、脱困里程、后方雷达和运动锁，全部用合成数据。"""
import math
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from rua.floor import FREE, WALL
from rua.native import NativeRobot, route
from rua.native.driver import Blocked as DriverBlocked, Driver, Refused
from rua.robot import Blocked, DoorBlocked
from rua.tests.test_native import floor_of


class DoorTests(unittest.TestCase):
    def setUp(self):
        cells = np.full((90, 120), FREE)
        cells[:, 59:61] = WALL
        cells[32:48, 59:61] = FREE
        self.floor = floor_of(cells)
        self.door = dict(id="d7", x=3., y=2., yaw=0., width=.80)

    def test_centered_approach_both_directions(self):
        for direction in (-1, 1):
            plan = route.route(self.floor, [], (3.-direction*2, 1.), (3.+direction*2, 2.8), [self.door])
            gate, = plan["crossings"]
            i = gate["index"]
            a, b = plan["path"][i:i+2]
            self.assertAlmostEqual(math.cos(gate["yaw"]), direction)
            self.assertAlmostEqual(a[1], 2.)
            self.assertAlmostEqual(b[1], 2.)
            self.assertLess((a[0]-3.)*direction, -.45)
            self.assertGreater((b[0]-3.)*direction, .45)
            self.assertTrue(self.floor.clear_path(plan["path"]))

    def test_wide_straight_route_and_narrow_refusal(self):
        path = [(1, 2), (5, 2)]
        self.assertFalse(route.crossings(path, [dict(self.door, width=2.)]))
        with self.assertRaisesRegex(route.CommandError, "太窄"):
            route.crossings(path, [dict(self.door, width=.49)])
        with self.assertRaises(route.CommandError):
            route.route(self.floor, [], *path, doors=[self.door], avoid=(2.65, 2., .3))

    def test_offset_start_inside_approach_uses_forward_alignment(self):
        for sign in (-1, 1):
            start = (3.-sign*.63, 2.14)
            result = route.route(self.floor, [], start, (3.+sign*2., 2.), doors=[self.door])
            gate, = result["crossings"]
            entry = result["path"][gate["index"]]
            self.assertGreater((entry[0]-start[0])*sign, .10)
            self.assertEqual(entry[1], 2.)
            self.assertGreaterEqual(abs(entry[0]-3.), .47)

    def test_unmarked_furniture_and_sight(self):
        path = [(1.55, 2.1), (4.45, 2.)]
        plan = route.approach(self.floor, [], *path, (), ((5., 2.), .4, {}), narrow=True)
        gate, = plan["crossings"]
        self.assertTrue(.75 < gate["width"] < .85)
        self.assertEqual((gate["first"], gate["last"]), (0, len(plan["path"])-2))
        thin = np.ones((90, 120), np.uint8)
        thin[:35, 55:65] = WALL
        thin[45:, 55:65] = WALL
        with self.assertRaises(route.CommandError):
            route.route(floor_of(thin), [], *path)
        with self.assertRaises(route.CommandError):
            route.crossings(path, [dict(self.door, width=.549)])

    def test_walk_in_gap_and_cruise_width(self):
        from rua.native.driver import CRAWL, NORMAL_CLEAR, SIDE, half_width
        self.assertEqual(half_width(.4), SIDE)
        self.assertEqual(half_width(.4, False, NORMAL_CLEAR), NORMAL_CLEAR)
        self.assertLess(half_width(CRAWL, True), SIDE)
        r = Mock(map="test", pose=(2.35, 2., 0.), located=True)
        r.floors = {"test": (self.floor, [])}
        NativeRobot.walk(r, meters=1.4)
        self.assertAlmostEqual(r.call.call_args.kwargs["gate"]["width"], .8)

    def test_long_approaches_and_impassable_walk(self):
        cells = np.full((80, 200), FREE)
        cells[:33, 98:102] = cells[47:, 98:102] = WALL
        floor = floor_of(cells)
        for a, b in (((1., 2.10), (8., 2.)), ((8., 1.90), (1., 2.))):
            plan = route.route(floor, [], a, b, narrow=True)
            gate, = plan["crossings"]
            entry, exit_point = plan["path"][gate["first"]], plan["path"][gate["last"]+1]
            for point in (entry, exit_point):
                self.assertTrue(.8 < abs(point[0]-5.) < 1.7, point)
        cells[:, 98:102] = WALL
        r = Mock(map="wall", pose=(4., 2., 0.), located=True)
        r.floors = {"wall": (floor_of(cells), [])}
        self.assertEqual(NativeRobot.walk(r, meters=1.5)["reason"], "obstacle")
        r.call.assert_not_called()

    def test_history_cannot_cut_a_corner_or_jump(self):
        r = SimpleNamespace(book=lambda _: (self.floor, []), map="f", recent_path=[])
        r.recent_path = [(1.+i*.05, 2.) for i in range(20)]
        self.assertTrue(.45 <= NativeRobot.back_distance(r, (2., 2., 0.)) <= .55)
        for path in [[(1.6, 2.)], [(1.8, 2.), (1.9, 2.12)], [(1.9, 2.), (2.03, 2.)]]:
            r.recent_path = path
            self.assertEqual(NativeRobot.back_distance(r, (2., 2., 0.)), 0.)

    def test_two_recoveries_max_for_same_door(self):
        r = Mock(map="map", pose=(2., 2., -.2), located=True, recoveries={})
        r.book.return_value = self.floor, []
        r.walk.return_value = dict(reason="done")
        r.back_distance.return_value = .44
        r.call.return_value = dict(reason="done", moved_m=.43)
        gate = dict(door="d7", yaw=0.)
        self.assertEqual(NativeRobot.recover(r, gate, None, 1.), 0.)
        r.walk.assert_called_once()
        self.assertAlmostEqual(r.walk.call_args.kwargs["degrees"], math.degrees(.2))
        self.assertEqual(NativeRobot.recover(r, gate, None, 1.), .43)
        r.call.assert_called_once_with("retreat", 15., distance=.44)
        with self.assertRaisesRegex(DoorBlocked, "d7"):
            NativeRobot.recover(r, gate, None, 1.)
        self.assertEqual(r.call.call_count, 1)
        r.recoveries[("map", "d7")] = 1
        with self.assertRaises(DoorBlocked):
            NativeRobot.recover(r, gate, None, .3)
        self.assertEqual(r.call.call_count, 1)

    def test_stall_already_aligned_replans_away_from_stop(self):
        r = Mock(map="m", holding=False, pose=(2.5, 2., 0.), leg=None)
        r.plan.return_value = dict(path=[[2.5, 2.], [4., 2.]], length=1.5,
                                   crossings=[dict(door="d7", center=[3., 2.], yaw=0.)])
        r.recover.side_effect = [0., .4]
        r.travel.side_effect = [Blocked("门边触发停车"), None]
        result = NativeRobot.goto(r, 4., 2., 0., limit=3.)
        self.assertEqual(result["detours"], 1)
        r.plan.assert_called_with(4., 2., (2.5, 2., 0.))
        self.assertAlmostEqual(result["length"], 1.9)

    def test_rear_coverage_and_live_brake(self):
        angles = np.linspace(-.55, .55, 200)
        ring = np.column_stack([-2*np.cos(angles), 2*np.sin(angles), np.zeros_like(angles)])
        r = SimpleNamespace(low=-.2, lidar=(time.monotonic(), ring))
        self.assertTrue(Driver.rear_clear(r, .55))
        for scan in [(0., ring), (time.monotonic(), ring[:80]),
                     (time.monotonic(), np.vstack([ring, [-.65, .21, .06]]))]:
            r.lidar = scan
            self.assertFalse(Driver.rear_clear(r, .4))
        drive = Mock(mode="idle", located=True, speed=.15)
        drive.odom_now.return_value = SimpleNamespace(x=0., y=0., yaw=0.)
        drive.rear_clear.side_effect = [False, True, True, False]
        drive.dog.move.return_value = 0
        with self.assertRaises(DriverBlocked):
            Driver.retreat(drive, .35)
        drive.dog.move.assert_not_called()
        self.assertEqual(Driver.retreat(drive, .35)["reason"], "obstacle")
        drive.brake.assert_called_once()
        self.assertLess(drive.dog.move.call_args.args[0], 0.)
        drive.movable.side_effect = Refused("运动锁关着")
        with self.assertRaises(Refused):
            Driver.retreat(drive, .3)
        self.assertEqual(drive.dog.move.call_count, 1)

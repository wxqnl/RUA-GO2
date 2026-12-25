"""真机 2026-12-24 18:35 的两处误判：定位高度偏了把地面当障碍；窗外被当成房间。"""
import math
import unittest

import numpy as np

from ..floor import FREE
from ..native import driver
from ..space import LiveGrid, Rooms

FLOOR = -.34


def shoot(eye, gap, through):
    """方形房间 4×4 米，右墙在 gap 处开口。through 是从开口出去的射线落点的离地高度。"""
    rays = []
    for angle in np.radians(np.arange(0., 360., .5)):
        c, s = math.cos(angle), math.sin(angle)
        far = min(2. / max(abs(c), 1e-9), 2. / max(abs(s), 1e-9))
        x, y = eye[0] + far * c, eye[1] + far * s
        out = c > 0 and abs(far * c - 2.) < 1e-6 and gap[0] < y < gap[1]
        for k in (.3, .5, .7, .9):
            rays.append((*eye, eye[0] + k * far * c, eye[1] + k * far * s, FLOOR))
        if out:
            rays += [(*eye, eye[0] + reach * c, eye[1] + reach * s, FLOOR + through)
                     for reach in ((5.5,) if through else (3., 4., 5., 5.5))]
        else:
            rays += [(*eye, x, y, FLOOR + up) for up in (.3, .5, .9, 1.5)]
    return rays


class GlassTest(unittest.TestCase):
    def rooms(self, gap, through):
        rays = np.array([r for _ in range(3) for r in shoot((0., 0.), gap, through)])
        floor = LiveGrid.of(rays, FLOOR).floor()
        beyond = sum(floor.cells[floor.index(x, y)] == FREE for x in (3., 4., 5.) for y in (0., .05, -.05))
        return Rooms({}).update(floor), beyond

    def test_view_through_window_is_not_a_room(self):
        rooms, beyond = self.rooms((-.2, .2), 1.2)
        self.assertEqual(1, len(rooms.rooms))
        self.assertEqual([], rooms.doors)
        self.assertEqual(0, beyond)

    def test_floor_seen_through_gap_stays(self):
        self.assertGreater(self.rooms((-.2, .2), 0.)[1], 0)         # 门虚掩着，看得到里面的地面

    def test_wide_door_stays(self):
        self.assertGreater(self.rooms((-.5, .5), 1.2)[1], 0)        # 门够宽，暂时没扫到地面也不能抹掉


class GroundTest(unittest.TestCase):
    def test_each_lidar_is_levelled_on_the_floor_it_sees(self):
        xy = np.random.default_rng(0).uniform(-2, 2, (500, 2))
        for off in (-.05, 0., .07):
            floor = np.column_stack([xy, np.full(500, FLOOR + off)])
            box = np.array([[1., 0., FLOOR + off + .3]] * 20)
            out = driver.grounded(np.concatenate([floor, box]), FLOOR)
            self.assertLess(np.abs(out[:500, 2] - FLOOR).max(), .02)
            self.assertAlmostEqual(FLOOR + .3, out[-1, 2], delta=.02)

    def test_too_little_floor_changes_nothing(self):
        points = np.array([[1., 0., FLOOR + .07]] * 20)
        np.testing.assert_array_equal(points, driver.grounded(points, FLOOR))


if __name__ == "__main__":
    unittest.main()

"""截断的大物体。用前景挡住背景，另造连续的墙沿，防止只凭邻近或直线合并。"""
import unittest

import numpy as np

from rua import inventory
from rua.floor import FREE, WALL, Floor


class LongObject(unittest.TestCase):
    def setUp(self):
        # 相机朝 +x，水平像素随 y 增大。所有坐标均在测试房间内。
        proj = np.array([[.5, .6, 0.], [.5, 0., -.6], [1., 0., 0.]])
        self.frames = {k: (np.array([0., y, .6]), proj) for k, y in
                       enumerate([0., .12, -.12, .08, -.08])}
        self.floor = Floor.of(np.full((80, 100), FREE, np.uint8), .05, (-1., -2.), 0.)
        self.raw = np.array([2., -.5, .6])
        self.wall = np.array([3., -.75, .6])
        self.edge = np.array([[2., y, .6] for y in np.arange(-.52, .53, .03)])
        self.front = np.vstack([self.edge + [0., 0., z] for z in (-.03, 0., .03)])

    def row(self, point, views, rejected=False):
        evidence = [dict(image=k, box=box, source="lidar") for k, box in views]
        q = dict(frames=len(views), positions=len(views), measured=len(views), votes=len(views),
                 clear=0 if rejected else len(views), height=.8, width=1.2)
        if rejected:
            q["background_views"] = len(views)
        return dict(label="沙发", room="r1", **dict(zip("xyz", point)), evidence=evidence,
                    _raw=point, quality=q, reason="")

    def locate(self, cloud, source="lidar", clear=False):
        row = self.row(self.wall, [(i, [0., .2, .55, .8]) for i in range(3)])
        row["_raw"] = self.raw
        row["quality"]["clear"] = int(clear)
        if clear:
            row["evidence"][0]["box"][0] = .1
        row["evidence"][0]["source"] = source
        inventory.reconcile(row, self.frames, cloud, [self.raw], self.floor)
        return row

    def test_background_wins_every_box_but_foreground_blocks_it(self):
        row = self.locate(self.front)
        np.testing.assert_allclose(inventory.xyz(row), self.raw)
        self.assertEqual(row["quality"]["background_views"], 3)
        self.assertNotIn("correction_m", row["quality"])

    def test_single_view_and_repeated_points_cannot_veto(self):
        points = np.repeat(self.raw[None, :], 50, axis=0)
        np.testing.assert_allclose(inventory.xyz(self.locate(points)), self.wall)
        for key in (1, 2):
            self.frames[key] = self.frames[0]
        np.testing.assert_allclose(inventory.xyz(self.locate(self.front)), self.wall)

    def test_front_must_be_on_the_line_of_sight(self):
        for other in (self.front + [0., 0., .15], self.front + [2., 0., 0.]):
            np.testing.assert_allclose(inventory.xyz(self.locate(other)), self.wall)

    def test_complete_outline_or_same_frame_depth_keeps_original_vote(self):
        for row in (self.locate(self.front, source="rgbd"), self.locate(self.front, clear=True)):
            np.testing.assert_allclose(inventory.xyz(row), self.wall)

    def pair(self):
        a = self.row(self.raw, [(i, [0., .2, .45, .8]) for i in (0, 1, 2)], rejected=True)
        b = self.row(np.array([2., .5, .6]), [(i, [.15, .2, .85, .8]) for i in (3, 4)])
        return a, b

    def test_fragments_need_full_view_and_continuous_edge(self):
        a, b = self.pair()
        self.assertTrue(inventory.duplicate(a, b, self.frames, self.edge, self.floor))
        gap = self.edge[np.abs(self.edge[:, 1]) > .2]
        self.assertFalse(inventory.duplicate(a, b, self.frames, gap, self.floor))
        for e in b["evidence"]:
            e["box"][2] = 1.
        self.assertFalse(inventory.duplicate(a, b, self.frames, self.edge, self.floor))

    def test_adjacent_sofas_with_continuous_background(self):
        a, b = self.pair()
        for e in b["evidence"]:
            e["box"][0] = .54
        self.assertTrue(inventory.connected(a["_raw"], b["_raw"], self.edge))
        self.assertFalse(inventory.duplicate(a, b, self.frames, self.edge, self.floor))

    def test_separate_boxes_win_even_when_one_is_cut_off(self):
        a, b = self.pair()
        b["evidence"].append(dict(image=0, box=[.55, .2, .99, .8]))
        self.assertFalse(inventory.duplicate(a, b, self.frames, self.edge, self.floor))

    def test_partition_blocks_merging_within_one_room(self):
        a, b = self.pair()
        cells = self.floor.cells.copy()
        cells[39:41, 55:66] = WALL
        divided = Floor.of(cells, .05, (-1., -2.), 0.)
        self.assertFalse(inventory.duplicate(a, b, self.frames, self.edge, divided))
        b["room"] = "r2"
        self.assertFalse(inventory.duplicate(a, b, self.frames, self.edge, self.floor))

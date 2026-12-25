"""判重必须有同一实物的图像和三维证据。"""
import unittest

import numpy as np

from rua.recon import consolidate, group_views, merge_views, unique_detections, tracked_groups


def view(i, label, box, x=0., z=1.):
    return dict(label=label, image=str(i), room="r", box=box, origin=np.array([0., 0., 0.]),
                ray=np.array([x, 0., z]), point=np.array([x, 0., z]), support=54, source="vggt")


class IdentityTests(unittest.TestCase):
    def test_nested_keeps_geometry_and_both_boxes_without_extra_votes(self):
        outer = view(1, "电脑", [.642, 0., .704, .060])
        inner = view(1, "笔记本电脑", [.638, .018, .694, .062], x=.033)
        for pair in ([outer, inner], [inner, outer]):
            one, = unique_detections(pair)
            self.assertEqual(one["box"], outer["box"])
            self.assertEqual(one["raw_boxes"][1]["box"], inner["box"])
            item = merge_views([one], None)
            self.assertEqual(item["views"], 1)
            self.assertFalse(item["certain"])
            self.assertEqual(len(item["evidence"][0]["raw_boxes"]), 2)
            big = dict(outer, image="2")
            other, = unique_detections([big, dict(inner, image="2")])
            self.assertEqual(merge_views([one, other], None)["label"], "笔记本电脑")
            groups, tracks, _ = tracked_groups([one, other],
                [dict(id="o23", label="笔记本电脑", evidence=[inner, dict(inner, image="2")])])
            self.assertEqual(tracks[id(groups[0])]["id"], "o23")

    def test_early_id_survives_partial_group_overlap(self):
        large = [view(i, "电脑显示器", [.1,.2,.7,.8]) for i in range(6)]
        small = [view(i, "电脑屏幕", [.15,.33,.25,.42], x=.04) for i in (0,1,2,3,6)]
        tracks = {id(large): dict(id="o11"), id(small): dict(id="o4")}
        group, = consolidate([large, small], tracks)
        self.assertEqual(tracks[id(group)]["id"], "o4")
        self.assertEqual(len(group), 7)
        self.assertEqual(merge_views(group, None)["label"], "电脑显示器")

    def distinct(self, left, right):
        groups = []
        for i in range(3):
            items = unique_detections([dict(left, image=str(i)), dict(right, image=str(i))])
            self.assertEqual(len(items), 2)
            group_views(items, groups)
        self.assertEqual([len(g) for g in consolidate(groups, {})], [3, 3])

    def test_side_by_side(self):
        self.distinct(view(1, "电脑显示器", [.1,.2,.3,.4]), view(1, "电脑显示器", [.31,.2,.51,.4], x=.1))

    def test_front_and_back(self):
        self.distinct(view(1, "显示器", [.1,.2,.35,.4]), view(1, "显示器", [.1,.2,.35,.4], z=1.18))

    def test_closed_laptop_in_front_of_monitor(self):
        self.distinct(view(1, "电脑显示器", [.1,.2,.8,.7]), view(1, "合盖笔记本电脑", [.2,.6,.7,.69], z=.93))

    def test_close_centers_without_shared_photos(self):
        first = [view(i, "电脑", [.1,.2,.3,.4]) for i in range(2)]
        second = [view(i, "电脑屏幕", [.1,.2,.3,.4]) for i in range(2, 4)]
        self.assertEqual(len(consolidate([first, second], {})), 2)

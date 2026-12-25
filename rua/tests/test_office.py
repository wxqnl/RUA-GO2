"""场景隔离、门板的实际间距和 XT16 回波。测试不启动 DDS 或仿真服务。"""
import importlib.util
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rua.__main__ import simulation_config
from rua.world.layouts import current, interference, subdir


class LayoutTest(unittest.TestCase):
    def test_home_and_start(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, GO2_RUA_LAYOUT="office",
                GO2_RUA_REAL_NOISE="0", GO2_RUA_DOORS="open"):
            root = Path(d)
            self.assertEqual(current().start, (1.25, -.35, math.pi/2))
            self.assertTrue(current().guide)
            self.assertNotIn("start", current().ui())
            self.assertFalse(interference())
            self.assertEqual(subdir(), "office")
            self.assertEqual(simulation_config(root).home, root/"office"/"sim")
            self.assertEqual(simulation_config(root/"office").home, root/"office"/"sim")
            folders = set()
            for mode in ("open", "photo"):
                for value in ("0", "1"):
                    os.environ.update(GO2_RUA_DOORS=mode, GO2_RUA_REAL_NOISE=value)
                    self.assertEqual(interference(), value == "1")
                    folders.add(simulation_config(root).home)
            self.assertEqual(len(folders), 4)
            os.environ.update(GO2_RUA_DOORS="unknown")
            with self.assertRaises(ValueError):
                subdir()

    def test_previous_layouts_keep_their_homes_tours_and_view(self):
        for layout in ("classic", "clutter", "rooms"):
            with patch.dict(os.environ, GO2_RUA_LAYOUT=layout, GO2_RUA_REAL_NOISE="1"):
                self.assertEqual(subdir(), layout if layout != "classic" else "")
                self.assertFalse(interference())
                self.assertEqual(bool(current().guide), layout != "classic")
                self.assertEqual(current().overview, layout == "clutter")
                self.assertEqual(current().start, (0., 0., 0.) if layout == "classic" else (-4.2, -1., 0.))


@unittest.skipUnless(importlib.util.find_spec("mujoco") and os.environ.get("GO2_RUA_ASSETS"), "需要仿真器和 Go2 模型")
class OfficeTest(unittest.TestCase):
    @staticmethod
    def load(mode):
        import mujoco
        from rua.world.room import build
        with patch.dict(os.environ, GO2_RUA_LAYOUT="office", GO2_RUA_DOORS=mode):
            model = build()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return model, data

    def test_actual_door_clearance(self):
        import mujoco
        for mode, target in (("photo", .48), ("open", 1.342)):
            model, data = self.load(mode)
            left, right = [model.geom("lab_"+side+"-panel").id for side in ("left", "right")]
            gap = mujoco.mj_geomDistance(model, data, left, right, 4., None)
            self.assertAlmostEqual(gap, target, delta=.024)
            self.assertEqual(gap > .55, mode == "open")
            side = model.geom("side-panel")
            self.assertAlmostEqual(float(data.geom_xpos[side.id, 1]), -4.41-.44*math.sin(
                math.radians(70 if mode == "photo" else 0)), places=4)

    def test_transmission_reflection_and_floor(self):
        from rua.world.sensors import OfficeNoise, SURFACE, cast
        model, data = self.load("open")
        noise = OfficeNoise(model)
        def ranges(point, ray):
            rays = np.tile(np.array(ray, float), (2000, 1))
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
            point = np.array(point, float)
            far, hit = cast(model, data, point, rays, SURFACE)
            original = far.copy()
            noise.scatter(data, point, rays, far, hit)
            return original, point + far[:, None]*rays
        clean, pane = ranges((1., -.6, .53), (0, -1, 0))
        self.assertTrue(np.allclose(clean, 2.05, atol=.005))
        self.assertTrue((pane[:, 1] < -8.7).any())
        self.assertGreater(np.sum(np.isclose(pane[:, 1], -2.65)), 1000)
        clean, case = ranges((1.36, 2.11, 1.), (1, 0, 0))
        self.assertTrue(np.allclose(clean, .51))
        self.assertGreater(np.sum(case[:, 0] > 1.9), 1000)
        _, tile = ranges((.1, -3.35, .4), (1, 0, -.2))
        self.assertTrue((tile[:, 2] < -.07).any())
        self.assertGreater(np.sum(np.abs(tile[:, 2]) < 1e-5), 1600)

    def test_real_gaps_between_legs_and_under_the_desk(self):
        from rua.world.sensors import SURFACE, cast
        model, data = self.load("open")
        eye = np.array([1.12, -1.76, .39])
        # 低处能看过桌底，高处能打到台面。
        for z, minimum, maximum in ((.39, 1., 3.), (.72, .3, .4)):
            eye[2] = z
            d, _ = cast(model, data, eye, np.array([[-1., 0., 0.]]), SURFACE)
            self.assertTrue(minimum < d[0] < maximum, d)

    def test_under_bench_cartons(self):
        import mujoco
        from rua.world.sensors import SURFACE, cast
        model, data = self.load("photo")
        big = model.geom("under_big")
        axes = data.geom_xmat[big.id].reshape(3, 3)
        ends = np.array([[-1, 1, 1], [1, 1, 1]]) * big.size
        np.testing.assert_allclose(data.geom_xpos[big.id] + ends @ axes.T,
                                   [[-.15, -2.10, .63], [.70, -2.19, .63]], atol=1e-6)
        # 确认箱子没有穿入玻璃、支脚或横杆，箱顶与桌面之间保留 7 厘米。
        for i in np.flatnonzero(np.isin(model.geom_group, (1, 4))):
            if i not in (big.id, model.geom("floor").id):
                self.assertGreater(mujoco.mj_geomDistance(model, data, big.id, i, .1, None), 0., i)
        ray = np.array([[0., -1., 0.]])
        for x, z, front in ((.48, .08, -1.676), (.275, .56, -2.145), (.275, .665, -2.65)):
            d, _ = cast(model, data, np.array([x, -1.4, z]), ray, SURFACE)
            self.assertAlmostEqual(-1.4-d[0], front, places=4)

    def test_shell_and_bookcase_surfaces(self):
        from rua.world.sensors import SURFACE, cast
        model, data = self.load("photo")
        for name, low, high in (
            ("bench", (-1.58, -2.62, .70), (.76, -1.43, .75)),
            ("desk", (.07, 1.28, .721), (1., 2.95, .78)),
            ("case_base", (1.87, 1.45, 0.), (2.32, 2.80, .81)),
            ("corner_column", (2.10, 3.10, 0.), (2.32, 3.57, 2.66)),
        ):
            geom = model.geom(name)
            np.testing.assert_allclose(data.geom_xpos[geom.id]-geom.size, low, atol=1e-6)
            np.testing.assert_allclose(data.geom_xpos[geom.id]+geom.size, high, atol=1e-6)
        # 面向书柜时左手边是 +y。上半部只有中、右两列为可透射的玻璃。
        for y, group in ((2.57, 1), (2.11, 4), (1.67, 4)):
            for z in (.38, 1.38):
                d, hits = cast(model, data, np.array([1.36, y, z]), np.array([[1., 0., 0.]]), SURFACE)
                self.assertAlmostEqual(d[0], .51, places=4)
                self.assertEqual(model.geom_group[hits[0]], group if z > .81 else 1)

    def test_other_scenes_build_without_office_materials(self):
        from rua.world.room import build
        for layout in ("classic", "rooms", "clutter"):
            with self.subTest(layout=layout), patch.dict(os.environ, GO2_RUA_LAYOUT=layout):
                model = build()
                self.assertNotIn("porcelain", [model.mat(i).name for i in range(model.nmat)])
                self.assertNotIn("corner_column", [model.geom(i).name for i in range(model.ngeom)])


class CompareTest(unittest.TestCase):
    def test_partial_coverage_and_outlier_are_reported(self):
        from rua.tests.office_compare import measure
        x = np.repeat([.04, .12, .20, .28], 5)
        sim = np.column_stack([x, np.zeros_like(x), np.ones_like(x)])
        real = sim.copy()
        real[:, 1] = np.repeat([.02, .03, .092, .04], 5)
        args = "桌边", (0., 0.), (.32, 0.), (.9, 1.1)
        row = measure(*args, real, sim)
        self.assertEqual((row["median_cm"], row["over5"], row["state"]), (3.5, 1, "局部超差"))
        self.assertIsNone(measure(*args, real[:10], sim)["median_cm"])

    def test_round_table_uses_the_rim_and_keeps_interior_separate(self):
        from rua.tests.office_compare import profile
        radii = np.repeat([.29, .40], [80, 20])
        xyz = np.column_stack([radii, np.zeros_like(radii), np.full_like(radii, .74)])
        args = xyz, (0., 0.), .4, (.70, .78)
        self.assertAlmostEqual(np.nanmedian(profile(*args, circle=True)), -.11)
        self.assertAlmostEqual(np.nanmedian(profile(*args, circle=True, rim=True)), 0.)

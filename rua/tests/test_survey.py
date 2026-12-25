"""采集质量：各圈雷达互相对齐、转着扫也不扭曲、糊掉的照片换成清楚的。不需要连狗。"""
import base64
import io
import json
import math
import os
import struct
import tempfile
import time
import unittest
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image, ImageFilter

from rua import register
from rua.config import DEFAULTS
from rua.explore import GLANCE, Explorer
from rua.geometry import rotation, wrap
from rua.native.driver import Dog, Driver, Odom, cloud_xyz, from_lidar, to_lidar
from rua.native.fake import FakeDog
from rua.recorder import Recorder
from rua.skills import walks_alone
from rua.floor import Floor
from rua.space import LiveGrid, Rooms, clean_rays

ROOM, FLOOR = np.array([[-2.5, -2., 0.], [3., 2.5, 2.4]]), -.34
Field, Stamp = namedtuple("Field", "name offset datatype"), namedtuple("Stamp", "sec nanosec")


def look(eye, rays):
    """在小屋里从 eye 沿 rays 看出去的距离。屋里有一张桌子一样的方箱。"""
    rays = np.where(np.abs(rays) < 1e-9, 1e-9, rays)
    low, high = ROOM + [0, 0, FLOOR]
    far = np.maximum((low - eye) / rays, (high - eye) / rays).min(1)
    a, b = (np.array([1.2, .6, FLOOR]) - eye) / rays, (np.array([2., 1.6, FLOOR + .7]) - eye) / rays
    enter, leave = np.minimum(a, b).max(1), np.maximum(a, b).min(1)
    return np.where((enter < leave) & (enter > 0), np.minimum(far, enter), far)


def beams(step=2.):
    turn, up = np.meshgrid(np.radians(np.arange(-180, 180, step)), np.radians(np.arange(-15, 16, 2.)), indexing="ij")
    return np.stack([np.cos(turn) * np.cos(up), np.sin(turn) * np.cos(up), np.sin(up)], -1).reshape(-1, 3), turn.reshape(-1)


def off(points):
    """离最近的真实表面多远（只看墙和地面附近的点）。"""
    low, high = ROOM + [0, 0, FLOOR]
    return np.minimum(np.abs(points - low).min(1), np.abs(points - high).min(1))


class MappingEpochTest(unittest.TestCase):
    def setUp(self):
        self.d = Driver(mock.Mock(fake=True), mock.Mock())
        self.d.dog.feedback.return_value = (1, "standing")
        self.addCleanup(self.d.closed.set)
        self.d.cloud = mock.Mock()
        self.now = 100.
        clock = mock.patch("rua.native.driver.time.monotonic", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def start(self, pose):
        self.d.lidar = self.now, np.empty((0, 3))
        self.d.track.append(Odom(self.now, *pose, 0., 0., 0.))
        self.d.map_start(pose)

    def test_fresh_raw_lidar_gets_first_chance(self):
        self.start((0., 0., 0.))
        self.d.on_mapped(np.ones((1, 3)), self.now + .1)
        self.d.cloud.assert_not_called()
        self.d.on_mapped(np.ones((1, 3)), self.now + 1.6)
        self.d.cloud.assert_called_once()

    def test_two_maps_never_rotate_a_backlog_into_the_next_room(self):
        dog = Dog.__new__(Dog)
        dog.subscriber = mock.Mock()
        reader = dog.subscriber.return_value
        pending = []
        def sample(x):
            # 模拟设备的时间起点和电脑不一样。
            return SimpleNamespace(__dataclass_fields__={}, x=x,
                                   header=SimpleNamespace(stamp=Stamp(int(self.now) + 600, 0)))

        def read(timeout):
            if pending:
                return pending.pop(0)
            return sample(1. if self.now < 200. else 2.) if timeout >= .1 else None

        self.start((0., 0., 0.))
        self.now += 2
        def advance(_):
            if self.now < 200.:
                self.d.map_cancel()
                pending.extend([sample(7.), sample(8.)])
                self.now = 280.
            elif self.d.mode == "idle":
                self.start((2.5, .31, math.pi/2))
                self.now += 2
            else:
                raise StopIteration()
        reader.Read.side_effect = read
        def take(m, t):
            self.d.on_mapped(np.array([[m.x, 0., 0.]]), t)
        with mock.patch("rua.native.driver.threading.Thread") as task, mock.patch("rua.native.driver.time.sleep", advance):
            dog.poll("mapping", object, 2, take, lambda: self.d.mode == "mapping")
            with self.assertRaises(StopIteration):
                task.call_args.kwargs["target"]()
        sent = self.d.cloud.call_args_list
        self.assertEqual(len(sent), 2)
        np.testing.assert_allclose(sent[0].args[0], [[1., 0., 0.]])
        np.testing.assert_allclose(sent[1].args[0], [[2.5, 2.31, 0.]])


    def test_reactivation_rechecks_the_epoch_and_relative_timestamp(self):
        # 第一帧 Read 阻塞期间切换到新地图。设备时钟比电脑晚几天，不能按壁钟拒收。
        dog = Dog.__new__(Dog)
        dog.subscriber = mock.Mock()
        epoch = [1]
        def read(timeout):
            if timeout < .1:
                return None
            n = int(self.now) - 100
            if n == 1:
                epoch[0] = 2
            return SimpleNamespace(__dataclass_fields__={}, n=n, header=SimpleNamespace(
                stamp=Stamp(800000 + n - (60 if n == 2 else 0), 0)))
        seen = []
        def tick(_):
            self.now += 1
            if self.now > 103:
                raise StopIteration()
        def demand():
            return epoch[0]
        def fetch(timeout):
            sample = read(timeout)
            if sample and sample.n == 1:
                self.now += 1
            return sample
        dog.subscriber.return_value.Read.side_effect = fetch
        with mock.patch("rua.native.driver.threading.Thread") as task, mock.patch("rua.native.driver.time.sleep", tick):
            dog.poll("mapping", object, 2, lambda m, t: seen.append(m.n), demand)
            with self.assertRaises(StopIteration):
                task.call_args.kwargs["target"]()
        self.assertEqual(seen, [0, 3])


class RayConsistencyTest(unittest.TestCase):
    def test_december_extension_drops_only_the_old_sweep(self):
        if not os.environ.get("GO2_RUA_SURVEY_MAPS"):
            self.skipTest("未提供扩建回放目录 GO2_RUA_SURVEY_MAPS")
        root = Path(os.environ["GO2_RUA_SURVEY_MAPS"])
        original = root / "original"
        extension = root / "extension"
        if not (extension / "rays.npy").is_file():
            self.skipTest("没有本机的扩建录像")
        data = {}
        rooms = Rooms(data)
        for folder in (original, extension):
            floor = Floor(json.loads((folder / "floor.json").read_text()))
            rooms.update(floor)
        keep = {r["id"]: (r["x"], r["y"], r["area"]) for r in rooms.rooms}
        self.assertIn("r4", keep)
        doors = {d["id"]: d["rooms"] for d in rooms.doors}
        rays = np.load(extension / "rays.npy", mmap_mode="r")
        with self.assertLogs("rua.space", level="WARNING") as log:
            fixed = clean_rays(rays, floor.floor_z)
        self.assertEqual(len(log.output), 1)
        self.assertIn("雷达圈 352", log.output[0])
        np.testing.assert_array_equal(fixed[:535998], rays[:535998])
        np.testing.assert_array_equal(fixed[535998:], rays[538276:])
        rooms.update(LiveGrid.of(fixed, floor.floor_z).floor())
        self.assertEqual({r["id"] for r in rooms.rooms}, set(keep) - {"r4"})
        self.assertEqual({d["id"]: d["rooms"] for d in rooms.doors}, doors)
        for r in rooms.rooms:
            x, y, area = keep[r["id"]]
            self.assertEqual((x, y), (r["x"], r["y"]))
            self.assertLessEqual(abs(area - r["area"]), .101)

    def test_crossing_a_wall_and_entering_a_new_room_are_different(self):
        y = np.linspace(-2., 2., 180)
        z = np.tile([-.08, .18, .61], 60)
        def scan(origin, target):
            return np.column_stack([np.full(len(y), origin), np.zeros(len(y)), np.full(len(y), target), y, z])
        wall = np.concatenate([scan(i / 50., 1.02) for i in range(10)])
        bad = scan(.25, 4.5)
        behind = scan(1.5, 5.5)
        out = np.concatenate([wall, behind])
        self.assertIs(clean_rays(out, -.31), out)
        with self.assertLogs("rua.space", level="WARNING") as log:
            fixed = clean_rays(np.concatenate([wall, bad, behind]), -.31)
        self.assertIn("雷达圈 10", log.output[0])
        np.testing.assert_array_equal(fixed, out)
        # 几千个点若只来自一圈，也不能当作多次确认的墙。
        one = np.concatenate([np.tile(wall[:180], (10, 1)), bad, behind])
        self.assertIs(clean_rays(one, -.31), one)


class RegisterTest(unittest.TestCase):
    def test_delayed_shot_keeps_original_index_but_interpolates_by_time(self):
        fixed = register.Fixes([3., 1., 2.], np.zeros((3, 3)), np.zeros((3, 3)),
                               [[.03, 0., 0.], [.01, 0., 0.], [.02, 0., 0.]])
        self.assertAlmostEqual(fixed.pose(1.5, 0., 0., 0.)["x"], .015)
        self.assertAlmostEqual(fixed.cloud(np.zeros((1, 3)), np.array([0]))[0, 0], .03)
        empty = register.Fixes.of([], [], [], [])
        self.assertEqual(empty.pose(4., 1., 2., .3)["x"], 1.)
        np.testing.assert_equal(empty.path([[1., 2.]]), [[1., 2.]])

    def setUp(self):
        rng, rays = np.random.default_rng(1), beams()[0]
        self.true, self.told, points, shot = [], [], [], []
        for k in range(24):
            yaw, spot = k * .5, np.array([1.2 * math.cos(k / 4) - .4, .9 * math.sin(k / 4), .09])
            wrong = rng.normal(0, math.radians(1.2), 3) * [.6, .6, 1], rng.normal(0, .03, 3) * [1, 1, .4]
            local = rays @ rotation(yaw=yaw).T
            local = local * (look(spot, local) + rng.normal(0, .004, len(local)))[:, None]
            points.append(local @ register.turned(wrong[0])[0].T + spot + wrong[1])
            shot.append(np.full(len(local), k))
            self.true.append((*spot[:2], yaw))
            self.told.append((*(spot + wrong[1])[:2], yaw + wrong[0][2]))
        self.points, self.shot = np.concatenate(points), np.concatenate(shot)
        self.eyes = np.column_stack([np.array(self.told)[:, :2], np.full(24, .09)])
        self.fixes = register.Fixes.of(self.points, self.shot, np.arange(24.), self.eyes, FLOOR)

    def test_walls_become_thin_and_photos_follow(self):
        after = self.fixes.cloud(self.points, self.shot)
        rough = lambda p: np.percentile(off(p), 60)
        self.assertGreater(rough(self.points), .015)
        self.assertLess(rough(after), .008)
        poses = [self.fixes.pose(k, *p) for k, p in enumerate(self.told)]
        error = lambda ps: np.median([abs(math.degrees(wrap(p[2] - t[2]))) for p, t in zip(ps, self.true)])
        self.assertGreater(error(self.told), .5)
        self.assertLess(error([(p["x"], p["y"], p["yaw"]) for p in poses]), .25)
        away = [math.dist((p["x"], p["y"]), t[:2]) for p, t in zip(poses, self.true)]
        self.assertLess(np.median(away), .015)
        trail = self.fixes.path([p[:2] for p in self.told])
        self.assertLess(np.median(np.hypot(*(trail - np.array(self.true)[:, :2]).T)), .015)

    def test_few_points_change_nothing_much(self):
        fixes = register.Fixes.of(self.points[::4000], self.shot[::4000], np.arange(24.), self.eyes)
        self.assertLess(np.abs(fixes.moves).max(), .08)
        self.assertEqual(self.fixes.path([]).shape, (0, 2))


class SweepTest(unittest.TestCase):
    def test_rocking_during_sweep_does_not_bend_the_floor(self):
        driver = Driver(FakeDog(), SimpleNamespace(write=lambda d: None, flush=lambda: None))
        driver.anchor = (0., 0., 0.)
        times = time.monotonic() + np.linspace(-.16, 0., 50)
        body = []
        for t, angle in zip(times, np.linspace(-.05, .05, len(times))):
            driver.track.append(Odom(t, 0., 0., 0., angle, -angle, 0.))
            body.append(np.array([3., 1., -.34]) @ rotation(angle, -angle))
        driver.cloud = mock.Mock()
        driver.sweep(np.array(body), times[-1], times)
        np.testing.assert_allclose(driver.cloud.call_args.args[0][:, 2], -.34, atol=1e-6)

    def test_around_filters_legs_but_not_nearby_boxes(self):
        d = Driver(FakeDog(), SimpleNamespace(write=lambda data: None, flush=lambda: None))
        now = time.monotonic()
        d.anchor, d.file = (0., 0., 0.), "test"
        d.fix = SimpleNamespace(t=now, name=d.file, z=0.)
        for t in (now-.08, now):
            d.track.append(Odom(t, 0., 0., 0., 0., 0., 0.))
        d.cloud = mock.Mock()
        d.around(now)
        d.cloud.assert_not_called()
        d.lidar = now, np.array([[.19, -.18, -.15], [.31, .22, -.1], [.4, 0., .03],
                               [.43, .01, -.1], [.22, .31, -.12]])
        d.around(now)
        np.testing.assert_allclose(d.cloud.call_args.args[0], d.lidar[1][-2:])

    """真机一圈雷达要 0.1 秒，转身时头尾差好几度。"""

    def message(self, points, after, stamp):
        rows = b"".join(struct.pack("<ffff", *p, t) for p, t in zip(points, after))
        fields = [Field(n, 4 * k, 7) for k, n in enumerate(("x", "y", "z", "time"))]
        header = SimpleNamespace(stamp=Stamp(int(stamp), int(stamp % 1 * 1e9)))
        return SimpleNamespace(fields=fields, is_bigendian=False, point_step=16, row_step=16 * len(points), width=len(points),
                               height=1, data=rows, header=header)

    def test_points_carry_their_own_time(self):
        points, after = np.array([[1., 0, 0], [0, 0, 0], [0, 2., 0]], "f4"), np.array([0., 5e7, 1e8])
        got, when = cloud_xyz(self.message(points, after, time.time() - .2), 50.)
        self.assertEqual(len(got), 2)                                     # 零点去掉，时刻跟着去掉
        np.testing.assert_allclose(when, [49.8, 49.9], atol=.02)
        self.assertIsNone(cloud_xyz(self.message(points, after, time.time() - 90), 50.)[1])      # 时钟对不上
        self.assertEqual(len(cloud_xyz(self.message(points, after, 0.))), 2)

    def test_turning_and_tilted_dog_still_draws_straight_walls(self):
        driver = Driver(FakeDog(), SimpleNamespace(write=lambda d: None, flush=lambda: None), True, .2)
        now, spin, tilt = time.monotonic(), 1.2, (math.radians(2.), math.radians(-3.))
        driver.mode, driver.anchor = "mapping", (.3, -.2, .4)
        for k in range(60):
            t = now - .6 + k * .01
            driver.track.append(Odom(t, 0., 0., 0., *tilt, spin * (t - now)))
        rays, turn = beams()
        when = now - .1 + (turn + math.pi) / math.tau * .1
        mount = from_lidar(np.zeros((1, 3)))[0]
        body = np.empty_like(rays)
        for i, (ray, t) in enumerate(zip(rays, when)):
            R = rotation(*tilt, driver.anchor[2] + spin * (t - now))
            eye = np.array([*driver.anchor[:2], 0.]) + R @ mount
            body[i] = mount + ray * look(eye, (R @ ray)[None])[0]
        sent = []
        driver.cloud = lambda points, t, origin=None: sent.append((points, t, origin))
        driver.on_lidar(to_lidar(body), now, when)
        (points, t, origin), = sent
        self.assertLess(np.percentile(off(points), 60), .004)
        self.assertAlmostEqual(t, now - .05, delta=.005)
        self.assertAlmostEqual(origin[2], driver.anchor[2] - spin * .05, delta=.01)
        driver.swept_at, driver.lags = 0., driver.lags
        driver.on_lidar(to_lidar(body), now)                              # 不分各点的时刻，墙就歪了
        self.assertGreater(np.percentile(off(sent[1][0]), 60), .012)
        driver.swept_at = 0.
        driver.on_lidar(to_lidar(body[: len(body) // 3]), now, when[: len(body) // 3])
        self.assertEqual(len(sent), 2)                                    # 只有小半圈的不用
        driver.swept_at = time.monotonic()
        driver.on_mapped(points, driver.swept_at + .5)
        self.assertEqual(len(sent), 2)                                    # 原始雷达好好的，就不要原厂那一路


class RecorderTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.scene = SimpleNamespace(root=Path(folder.name), frames=[], data={"id": "s"})
        (self.scene.root / "frames").mkdir()
        self.robot = mock.Mock()
        self.robot.depth.return_value = None
        self.recorder = Recorder(self.robot, self.scene, DEFAULTS)
        sharp = Image.fromarray(np.random.default_rng(0).integers(0, 255, (90, 160, 3), np.uint8))
        self.pictures = [self.jpeg(sharp.filter(ImageFilter.GaussianBlur(3))), self.jpeg(sharp)]

    @staticmethod
    def jpeg(image):
        out = io.BytesIO()
        image.save(out, "JPEG")
        return base64.b64encode(out.getvalue()).decode()

    def see(self, t, degrees, spin):
        self.robot.pose_at.return_value = 0., 0., math.radians(degrees), math.radians(spin)
        self.recorder.consider(dict(at=t, camera=dict(jpeg=self.pictures[spin < 5])))

    def angles(self):
        self.recorder.flush()
        return [round(math.degrees(f["yaw"])) for f in self.scene.frames]

    def test_steady_photo_replaces_the_blurred_one(self):
        self.see(0., 0, 0)
        for t, degrees in ((1., 20), (1.2, 27), (1.4, 34), (1.7, 41)):    # 转着拍的隔得更远才收
            self.see(t, degrees, 35)
        self.assertEqual(self.angles(), [0, 34])
        self.see(3., 45, 0)                                               # 停稳了，离那张糊的只有 11 度
        self.assertEqual(self.angles(), [0, 45])
        self.assertEqual(len({f["file"] for f in self.scene.frames}), 2)
        raw = (self.scene.root / self.scene.frames[1]["file"]).read_bytes()
        self.assertEqual(raw, base64.b64decode(self.pictures[1]))
        self.see(4., 47, 0)                                               # 清楚的不再反复换
        self.assertEqual(self.angles(), [0, 45])
        self.see(5., 66, 0)
        self.assertEqual(self.angles(), [0, 45, 66])

    def test_earlier_scan_is_never_touched(self):
        self.scene.frames.append(dict(yaw=0.))
        recorder = Recorder(self.robot, self.scene, DEFAULTS)
        recorder.last, recorder.hasty = (0., 0., 0., 0.), True
        self.recorder = recorder
        self.see(0., 5, 0)
        self.assertEqual(self.angles(), [0, 5])


class ExploreTurnTest(unittest.TestCase):
    def test_drift_stops_the_sweep_before_another_step(self):
        robot = mock.Mock(pose=(0., 0., 0.))
        area = Explorer(robot, mock.Mock(), [], dict(DEFAULTS["explore"], pause=0.), mock.Mock(), mock.Mock())
        area.surface = np.empty((0, 2), int)
        cells = np.ones((41, 41), np.uint8)
        cells[:, 31] = 3
        area.floor = Floor.of(cells, .05, (-1.025, -1.025), -.3)
        area.turnable = area.floor.open_cells(.47)
        robot.sketch.return_value = area.floor.blocked_by([(0., .60)])
        for drift in ((.10, 0.), (0., .14)):
            robot.pose = (0., 0., 0.)
            robot.walk.reset_mock()
            robot.walk.side_effect = lambda degrees: setattr(robot, "pose", (*drift, math.radians(degrees)))
            self.assertFalse(area.turn(math.pi, (0., 0.)))
            self.assertEqual(robot.walk.call_count, 1)
        robot.sketch.assert_called_once()
        robot.sketch.return_value = area.floor
        robot.pose = (0., 0., 0.)
        self.assertTrue(area.turn(math.radians(75), (0., 0.)))

    def test_big_turns_pause_on_the_way(self):
        robot = mock.Mock(pose=(0., 0., 0.))
        turns = []

        def walk(degrees):
            turns.append(degrees)
            robot.pose = 0., 0., wrap(robot.pose[2] + math.radians(degrees * .97))              # 每次都差一点
        robot.walk.side_effect = walk
        frames = [dict(x=0., y=0., yaw=0.)]
        survey = Explorer(robot, mock.Mock(), frames, dict(DEFAULTS["explore"], pause=0.), mock.Mock(), mock.Mock())
        survey.surface = np.empty((0, 2), int)
        survey.turn(math.radians(170))
        self.assertLessEqual(max(map(abs, turns)), math.degrees(GLANCE) + 5)
        self.assertAlmostEqual(math.degrees(robot.pose[2]), 170, delta=2)
        turns.clear()
        survey.turn(math.radians(165))
        self.assertEqual(len(turns), 1)

    def test_replaced_photo_is_counted_again(self):
        frames = [dict(x=0., y=0., yaw=0.), dict(x=0., y=0., yaw=.6)]
        survey = Explorer(mock.Mock(pose=(0., 0., 0.)), mock.Mock(), frames, DEFAULTS["explore"], mock.Mock(), mock.Mock())
        survey.surface, seen = np.array([[10, 0]]), []
        survey.sees = lambda eye, spots, near=.3: seen.append(eye) or np.ones(len(spots), bool)
        survey.count()
        survey.count()
        self.assertEqual(len(seen), 2)
        frames[-1] = dict(x=0., y=0., yaw=.8)
        survey.count()
        self.assertEqual(len(seen), 3)


class WordsTest(unittest.TestCase):
    def test_who_walks(self):
        for text in ("你自己走一圈，把房间建个图", "自主探索一下周围", "每个过道都走一遍"):
            self.assertTrue(walks_alone(text), text)
        for text in ("我用遥控器带你走一圈", "跟着我走，建图", "开始建图"):
            self.assertFalse(walks_alone(text), text)


if __name__ == "__main__":
    unittest.main()

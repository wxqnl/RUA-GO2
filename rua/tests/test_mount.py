"""相机安装位置的求解，用合成的停靠点验证。需要 opencv 和 scipy，没有就跳过。"""
import math
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

try:
    import cv2
    from rua.calib import drive, lens, mount
    from rua.calib.board import SQUARE
except ImportError:
    cv2 = None

SIZE = 1920, 1080
TRUTH = dict(roll=1.2, pitch=9.1, yaw=-1.6, forward=.341, left=.012, height=.352)
HEIGHTS = {1: 0., 2: .3}


def truth():
    from rua.geometry import rotation
    R = mount.TILT.T @ rotation(*(math.radians(TRUTH[k]) for k in ("roll", "pitch", "yaw")))
    return np.concatenate([cv2.Rodrigues(R)[0].ravel(), [TRUTH["forward"], TRUTH["left"], TRUTH["height"]]])


@unittest.skipUnless(cv2, "没有安装 opencv 或 scipy")
class MountTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lens = lens.Lens([[1010, 0, 975], [0, 1008, 528], [0, 0, 1]], [-.31, .13, .0006, -.0004, -.03], SIZE)
        cls.boards = {1: np.array([1.9, .15, math.pi + .1, math.radians(.6), 0., 0.])}
        cls.rng = np.random.default_rng(4)

    def look(self, pose, rpy, noise=.2):
        """在这个位姿上能看到的角点。"""
        seen = {}
        for n, b in self.boards.items():
            points = mount.corners(b, np.arange(24), HEIGHTS[n], SQUARE)
            stop = dict(pose=pose, rpy=rpy)
            R, t = mount.lens_at(truth(), stop)
            local = (points - t) @ R
            p = self.lens.pixels(local)
            ok = (local[:, 2] > .2) & (np.abs(local[:, 0] / local[:, 2]) < 1.1) & ((p > 5) & (p < np.array(SIZE) - 5)).all(1)
            if ok.sum() >= 8:
                seen[n] = np.flatnonzero(ok), p[ok] + self.rng.normal(0, noise, (ok.sum(), 2))
        return seen

    def stops(self, count, shake=1., noise=.2):
        out = []
        while len(out) < count:
            far, side = self.rng.uniform(.75, 1.7), self.rng.uniform(-.5, .5)
            x, y = 1.9 - far, .15 + side
            yaw = math.atan2(.15 - y, 1.9 - x) + self.rng.uniform(-.4, .4)
            rpy = [*self.rng.normal([-.03, .026], .006), 0.]
            seen = self.look((x, y, yaw), rpy, noise)
            if seen:
                off = self.rng.normal(0, [.012, .012, .005]) * shake            # 原厂位姿自己的误差
                out.append(dict(pose=(x + off[0], y + off[1], yaw + off[2]), rpy=rpy, seen=seen))
        return out

    def test_exact_poses_give_the_exact_mount(self):
        _, _, info = mount.solve(self.lens, self.stops(12, 0., 0.), HEIGHTS)
        for key, limit in (("roll_deg", .02), ("pitch_deg", .02), ("yaw_deg", .02), ("forward", .001), ("left", .001), ("height", .001)):
            self.assertAlmostEqual(info[key], TRUTH[key.replace("_deg", "")], delta=limit, msg=key)

    def test_noisy_poses_average_out(self):
        stops = self.stops(22)
        x, y, yaw = stops[5]["pose"]
        stops[5]["pose"] = x + .3, y, yaw                                       # 有一处定位跳了
        m, b, info = mount.solve(self.lens, stops, HEIGHTS)
        for key, limit in (("roll_deg", .4), ("pitch_deg", .4), ("yaw_deg", .5), ("forward", .015), ("left", .015), ("height", .01)):
            self.assertAlmostEqual(info[key], TRUTH[key.replace("_deg", "")], delta=limit, msg=key)
        self.assertLess(info["held_out_m"], .03)
        self.assertEqual(info["used"], 21)
        # 雷达看到的墙：和标定板同一个平面
        across, up = self.rng.uniform(-.5, .5, 900), self.rng.uniform(0, 1., 900)
        true = self.boards[1]
        points = np.column_stack([true[0] - math.sin(true[2]) * across, true[1] + math.cos(true[2]) * across, up])
        check = mount.wall(points + self.rng.normal(0, .01, points.shape), b[1], 0.)
        self.assertLess(abs(check["gap_m"]), .02)
        self.assertLess(abs(check["turn_deg"]), 1.)

    def test_delay_from_turning(self):
        times = np.arange(0, 12, .12)
        yaw = .45 * np.sin(times * 1.1)
        track = np.column_stack([times, .7 + 0 * times, .1 + 0 * times, yaw])
        frames = []
        for at in np.arange(.6, 11.5, .13):
            exposed = at - .11
            pose = .7, .1, .45 * math.sin(exposed * 1.1)
            frames.append(dict(at=at, rpy=[-.03, .026, 0.], seen=self.look(pose, [-.03, .026, 0.])))
        found = mount.lag(self.lens, truth(), self.boards, frames, track, HEIGHTS)
        self.assertAlmostEqual(found["delay_s"], .11, delta=.012)
        self.assertLess(found["px"], found["px_without"] / 4)

    def test_settings_describe_the_same_camera(self):
        """拉直后的画面配上 RUA 的相机模型，应该指向和真相机同一个地方。"""
        from rua.geometry import Camera
        info = dict(roll_deg=1.2, pitch_deg=9.1, yaw_deg=-1.6, forward=.341, left=.012, height=.352, body_height=.32, delay_s=.1)
        made = mount.settings(self.lens, info)
        frame = dict(x=.4, y=-.2, yaw=.7, roll=-.03, pitch=.026)
        camera, spot = Camera(made["geometry"]), np.array([2.3, 1.2, .5])
        T, K = camera.in_map(frame), camera.intrinsics(1280, 720)
        local = (spot - T[:3, 3]) @ T[:3, :3]
        u, v = (K @ local / local[2])[:2] - .5
        x, y = lens.maps(self.lens, made["camera"]["focal"], turn=np.array(made["camera"]["turn"]))
        there = np.array([cv2.remap(m, np.float32([[u]]), np.float32([[v]]), cv2.INTER_LINEAR)[0, 0] for m in (x, y)])
        R, t = mount.lens_at(truth(), dict(pose=(.4, -.2, .7), rpy=[-.03, .026]))
        self.assertLess(np.linalg.norm(there - self.lens.pixels([(spot - t) @ R])[0]), .5)

    def test_whole_drive(self):
        """人带着狗走一圈：站住就记一处，走动时不记，转够了自动算出结果。画面比位姿晚 0.09 秒。"""
        spots = []
        for far, side, turn in [(.75, 0, 0), (.8, .1, .3), (.85, -.1, -.3), (.8, .35, .1), (.85, -.35, -.1), (.8, -.4, .25), (.8, .4, -.25),
                                (1.3, 0, .3), (1.4, .2, -.3), (1.3, -.3, .25), (1.45, .4, 0), (1.3, .5, -.2), (1.35, -.5, .2), (1.05, .3, .3),
                                (1.05, -.3, -.3), (1.5, 0, -.2), (1.2, .1, 0), (1.1, -.1, .35), (.9, .2, -.1), (.75, -.2, .1),
                                (1.5, .25, .15), (1.45, -.45, 0), (.95, 0, .35), (1.25, .45, -.1)]:
            x, y = 1.9 - far - .33, .15 + side
            spots.append((x, y, math.atan2(.15 - y, 1.9 - x) + turn))
        path, t = [], 0.
        for spot in spots:                                                      # 走 1.2 秒，站 2 秒
            path += [(t + 1.2, *spot), (t + 3.2, *spot)]
            t += 3.2
        for k in range(1, 140):                                                 # 最后原地左右转
            path.append((t + k * .1, 1.9 - 1.3, .15, .45 * math.sin(k * .1 * 1.2)))
        path = np.array(path)

        def where(at):
            return tuple(float(np.interp(at, path[:, 0], path[:, k])) for k in (1, 2, 3))
        rpy = [-.03, .026, 0.]
        with tempfile.TemporaryDirectory() as folder:
            step = drive.MountStep(Path(folder), self.lens)
            heard = 0.
            for at in np.arange(1.3, path[-1, 0], .125):
                while heard <= at:                                              # 位姿 10 Hz
                    x, y, yaw = where(heard)
                    off = self.rng.normal(0, [.004, .004, .002])
                    step.pose((heard, x + off[0], y + off[1], yaw + off[2]))
                    heard += .1
                step.observe(at, rpy, self.look(where(at - .09), rpy))
                deadline = time.monotonic() + 60
                while step.solving and time.monotonic() < deadline:
                    time.sleep(.05)
                if step.result:
                    break
            self.assertGreaterEqual(len(step.stops), 20)
            self.assertLessEqual(len(step.stops), len(spots) + 2)
            left = [k for k in step.stops if k["pose"][1] > .4]                 # 板子朝 -x，人面对它时左手边是 +y
            self.assertTrue(left and all(k["slant"] < 0 for k in left))
            self.assertIsNotNone(step.result, (step.message, step.state()["goals"]))
            self.assertAlmostEqual(step.result["delay_s"], .09, delta=.015)
            self.assertAlmostEqual(step.result["height"], TRUTH["height"], delta=.01)
            self.assertAlmostEqual(step.result["yaw_deg"], TRUTH["yaw"], delta=.5)
            self.assertTrue((Path(folder) / "mount.json").exists())


if __name__ == "__main__":
    unittest.main()

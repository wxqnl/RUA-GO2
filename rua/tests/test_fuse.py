"""用一间算出来的小屋检查位姿修正、融合、补洞和导出。需要 VGGT 环境里的 torch、scipy、opencv，没有就跳过。"""
import gzip
import importlib
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from rua.geometry import Camera

READY = all(importlib.util.find_spec(name) for name in ("torch", "scipy", "cv2"))
W, H, SIZE = 518, 294, (640, 360)
ROOM = np.array([[0., 0., 0.], [3.2, 2.8, 2.2]])


def look(pose, K, w, h, skins):
    """从屋里看六个面，返回彩色图和光轴深度。"""
    v, u = np.mgrid[:h, :w] + .5
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ pose[:3, :3].T
    depth, image = np.full((h, w), np.inf), np.zeros((h, w, 3), np.uint8)
    for side, axis in np.ndindex(2, 3):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (ROOM[side, axis] - pose[axis, 3]) / ray[..., axis]
        hit = (t > 0) & (t < depth)
        depth[hit] = t[hit]
        p = np.delete(pose[:3, 3] + ray[hit] * t[hit][:, None], axis, 1)
        skin = skins[side * 3 + axis]
        a, b = (np.clip(p / .005, 0, np.array(skin.shape[:2]) - 1)).astype(int).T
        image[hit] = skin[a, b]
    return image, depth


def unpack(file):
    """按网页同样的办法读回网格。"""
    data = gzip.decompress(Path(file).read_bytes())
    n, faces, k, cols = np.frombuffer(data, "<u4", 4, 4)
    low, step = np.frombuffer(data, "<f4", 6, 20).reshape(2, 3)
    flat = np.cumsum(np.frombuffer(data, "<u2", n * 3, 44).reshape(3, n), 1, dtype=np.uint16).T
    quads = np.cumsum(np.frombuffer(data, "<i4", faces * 4, 44 + n * 6).reshape(4, faces), 1, dtype=np.int32).T
    return data[:4], low + flat * step, quads, int(k), int(cols)


@unittest.skipUnless(READY, "需要 VGGT 环境")
class FuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rua import bundle, fuse, stereo
        cls.bundle, cls.fuse, cls.stereo = bundle, fuse, stereo
        rng = np.random.default_rng(3)
        skins = []
        for _ in range(6):                                              # 大小不一的色块，既有角点又不重复
            coarse, fine = (Image.fromarray(rng.integers(40, 220, (n, n, 3), np.uint8)).resize((680, 680), Image.Resampling.BICUBIC)
                            for n in (34, 110))
            skins.append(np.asarray(Image.blend(coarse, fine, .45)))
        camera = Camera(dict(focal_ratio=.62, camera_height=.4, camera_forward=.3, camera_pitch_deg=0.))
        K = camera.intrinsics(W, H)
        big = K * [[SIZE[0] / W], [SIZE[1] / H], [1]]
        true = [camera.in_map(dict(x=1.4 + .25 * np.cos(a), y=1.4 + .25 * np.sin(a), yaw=a)) for a in np.arange(12) * np.pi / 6]
        cls.tmp = tempfile.TemporaryDirectory()
        root, files, raw = Path(cls.tmp.name), [], []
        bend = 1 + .05 * np.linspace(-1, 1, W) + .04 * np.linspace(-1, 1, H)[:, None]        # 单目深度常见的缓慢偏差
        for i, pose in enumerate(true):
            files.append(str(root / ("%d.jpg" % i)))
            Image.fromarray(look(pose, big, *SIZE, skins)[0]).save(files[-1], quality=95)
            raw.append(look(pose, K, W, H, skins)[1] * bend * (.4 + .03 * (i % 3)))
        lidar = rng.uniform(*ROOM, (30000, 3))
        side, axis = rng.integers(0, 2, len(lidar)), rng.integers(0, 3, len(lidar))
        lidar[np.arange(len(lidar)), axis] = ROOM[side, axis]
        lidar += rng.normal(0, .004, lidar.shape)
        shake = np.c_[rng.normal(0, np.radians(.35), (12, 3)), rng.normal(0, .015, (12, 3))]
        cls.base = [t @ d for t, d in zip(true, bundle.exp6(bundle.torch.from_numpy(shake)).numpy())]
        cls.true, cls.root = np.stack(true), root
        cls.depth, cls.poses, cls.stats = fuse.build(
            files, np.stack(raw).astype(np.float32), np.ones((12, H, W), bool), cls.base, K, SIZE, lidar, [None] * 12, 0., root, "cpu")
        cls.K, cls.skins, cls.camera = K, skins, camera
        cls.given = (files, np.stack(raw).astype(np.float32), np.ones((12, H, W), bool), cls.base, K, SIZE, lidar)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def error(self, poses, true=None):
        e = self.bundle.log6(np.linalg.inv(self.true if true is None else np.stack(true)) @ np.stack(poses))
        return np.degrees(np.median(np.linalg.norm(e[:, :3], axis=1))), np.median(np.linalg.norm(e[:, 3:], axis=1))

    def test_poses_and_depth_get_closer_to_the_truth(self):
        before, after = self.error(self.base), self.error(self.poses)
        self.assertLess(after[0], before[0] / 2)
        self.assertLess(after[1], before[1] / 2)
        self.assertEqual(self.stats["slam_frames"], 0)
        truth = np.stack([look(p, self.K, W, H, self.skins)[1] for p in self.true])
        ok = self.depth > 0
        self.assertGreater(ok.mean(), .9)
        self.assertLess(np.median(np.abs(self.depth - truth)[ok]), .012)

    def test_mesh_is_one_layer_and_reads_back(self):
        magic, p, quads, k, cols = unpack(self.root / "mesh.bin.gz")
        self.assertEqual((magic, len(quads)), (b"RUA1", self.stats["quads"]))
        self.assertTrue((quads >= 0).all() and (quads < len(p)).all())
        gap = np.abs(np.stack([p - ROOM[0], p - ROOM[1]])).min((0, 2))
        self.assertLess(np.percentile(gap, 95), .03)                    # 墙面只有一层，没有重影
        corner = p[quads]
        a, b, c, d = corner.transpose(1, 0, 2)
        measured = sum(np.linalg.norm(np.cross(x-a, c-a), axis=1).sum() for x in (b, d)) / 2
        self.assertAlmostEqual(float(measured), self.stats["area_m2"], delta=.02)
        normal = np.cross(corner[:, 2] - corner[:, 0], corner[:, 3] - corner[:, 1])
        inward = ((ROOM.mean(0) - corner.mean(1)) * normal).sum(1) > 0
        self.assertGreater(inward.mean(), .98)                          # 正面朝屋里，网页据此隐去挡视线的墙
        with Image.open(self.root / "mesh.webp") as photo:
            self.assertEqual(photo.width, cols * k)
            self.assertGreaterEqual(photo.width * photo.height, len(quads) * k * k)
        info = json.loads((self.root / "top.json").read_text())
        with Image.open(self.root / "top.jpg") as top:
            self.assertAlmostEqual(top.width * info["res"], 3.2, delta=.2)
        self.assertAlmostEqual(info["x0"], 0., delta=.1)

    @unittest.skipUnless(READY and importlib.import_module("torch").cuda.is_available(), "需要 CUDA 显卡")
    def test_full_resolution_pass_beats_the_thumbnails(self):
        with tempfile.TemporaryDirectory() as out:
            depth, poses, stats = self.fuse.build(*self.given, [None] * 12, 0., out, "cuda")
            quads = unpack(Path(out) / "mesh.bin.gz")[2]
        if stats["wide"] < SIZE[0]:
            self.skipTest("显存被别的程序占着")
        self.assertEqual(len(quads), stats["quads"])
        self.assertLessEqual(stats["voxel_m"], .0101)
        before, after = self.error(self.base), self.error(poses)
        self.assertLess(after[0], before[0] / 4)
        self.assertLess(after[1], before[1] / 4)
        truth = np.stack([look(p, self.K, W, H, self.skins)[1] for p in self.true])
        gap = [np.median(np.abs(d - truth)[d > 0]) for d in (self.depth, depth)]
        self.assertLess(gap[1], gap[0])

    def test_sharpen_failure_preserves_bundle_error_and_thumbnail_mesh(self):
        with tempfile.TemporaryDirectory() as out, patch.object(self.fuse, "NARROW", 0), \
             patch.object(self.fuse, "sharpen", side_effect=RuntimeError("out of memory")), \
             patch.object(self.bundle, "refine", return_value=(list(self.true), np.zeros(12, bool), .7)):
            _, _, stats = self.fuse.build(*self.given, [None] * 12, 0., out, "cpu")
            self.assertEqual(stats["reproject_px"], .7)
            self.assertTrue((Path(out) / "mesh.bin.gz").is_file())

    def test_laser_checks_depth_pose_without_sliding_along_the_wall(self):
        y, x = np.mgrid[-.8:.8:.025, -1.:1.:.025]
        p = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 1.8)])
        planes = self.fuse.cKDTree(p), np.tile([0., 0., -1.], (len(p), 1)), np.full(len(p), .002)
        T = np.eye(4)
        T[:3, 3] = .014, .007, .044
        fitted, error = self.fuse.sensor_pose(p, T, T, planes)
        np.testing.assert_allclose(fitted[:3, 3], [.014, .007, 0.], atol=.0001)
        self.assertLess(error, .001)
        unchanged, error = self.fuse.sensor_pose(p[:5], T, T, planes)
        self.assertIsNone(error)
        np.testing.assert_equal(unchanged, T)

    def test_broad_wall_support_excludes_table_legs(self):
        z, y = np.mgrid[0.:1.:.025, -1.:1.:.025]
        p = np.column_stack([np.ones(z.size), y.ravel(), z.ravel()])
        n = np.tile([-1., 0., 0.], (len(p), 1))
        fit = self.stereo.steady_walls
        self.assertIsNotNone(fit(self.fuse.cKDTree(p), n, np.zeros(len(p)), "cpu"))
        p[:, 1] *= .01
        self.assertIsNone(fit(self.fuse.cKDTree(p), n, np.zeros(len(p)), "cpu"))

    def test_wall_between_scan_lines_keeps_foreground(self):
        # 相邻雷达带中间无回波，测距向后漂了两厘米。墙前八厘米的窄条应保留。
        z, y = np.mgrid[-.9:.9:.025, -1.:1.:.025]
        mask = np.abs(z) > .28
        p = np.column_stack([np.ones(mask.sum()), y[mask], z[mask]])
        n = np.tile([-1., 0., 0.], (len(p), 1))
        walls = self.stereo.steady_walls(self.fuse.cKDTree(p), n, np.zeros(len(p)), "cpu")
        T = np.eye(4)
        T[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        K = np.array([[200., 0., 32.], [0., 200., 32.], [0., 0., 1.]])
        d = self.fuse.torch.full((64, 64), 1.02)
        d[:, 10:14] = .92
        flat, ok = walls.snap(d, T, K, ease=.022, perp=.042)
        self.assertTrue(ok[32, 32])
        self.assertAlmostEqual(float(flat[32, 32]), 1., places=5)
        self.assertFalse(ok[:, 10:14].any())
        self.assertTrue((flat[:, 10:14] == d[:, 10:14]).all())

    def test_empty_tracks_are_not_used_to_solve_poses(self):
        with patch.object(self.bundle, "match", return_value=[(0, 1)]), patch.object(self.bundle, "tracks",
                return_value=(np.array([], int), np.array([], int), np.empty((0, 2)))):
            _, lost, error = self.bundle.refine([], None, self.base, self.base, self.K, *SIZE, None, "cpu", .05, .85)
            self.assertTrue(lost.all())
            self.assertIsNone(error)

    def test_photo_of_a_blank_wall_does_not_stop_the_fusion(self):
        blank = self.root / "blank.png"
        Image.new("RGB", SIZE, (210, 208, 205)).save(blank)
        files = [str(self.root / "0.jpg"), str(blank), str(self.root / "1.jpg")]
        feats = self.bundle.features(files)
        self.assertEqual([f.shape for f in feats[1]], [(0, 2), (0, 128)])
        torch, pick = self.bundle.torch, [0, 0, 1]
        depth = torch.as_tensor(self.depth[pick], dtype=torch.float32)
        big = self.K * [[SIZE[0] / W], [SIZE[1] / H], [1]]
        poses, lost, _ = self.bundle.refine(feats, depth, [self.true[i] for i in pick], [self.true[i] for i in pick],
                                            big, *SIZE, None, "cpu", .06, .85)
        self.assertEqual(lost.tolist(), [False, True, False])

    def test_photos_agree_on_finer_depth_and_poses(self):
        """横着走拍一排照片。缩图定不准的深度和位姿，用原图互相印证以后应当准得多。"""
        torch, (w, h), n = self.bundle.torch, (480, 270), 7
        K = self.K * [[w / W], [h / H], [1]]
        true = [self.camera.in_map(dict(x=.9 + .16 * k, y=.8, yaw=np.pi / 2 + .05 * (k - 3))) for k in range(n)]
        views = [look(p, K, w, h, self.skins) for p in true]
        gray = torch.from_numpy(np.stack([v[0] @ np.float32([.299, .587, .114]) / 255 for v in views])).float()
        truth = torch.from_numpy(np.stack([v[1] for v in views])).float()
        given = truth * (1 + .02 * torch.sin(torch.arange(w) / 40.) * torch.cos(torch.arange(h) / 30.)[:, None])
        rng = np.random.default_rng(5)
        spots = [np.insert(rng.uniform(0, 1, (3000, 2)) * np.delete(ROOM[1], k % 3), k % 3, ROOM[k // 3, k % 3], 1) for k in range(6)]
        normal = np.repeat(np.concatenate([np.eye(3), -np.eye(3)]), 3000, 0)
        planes = self.fuse.cKDTree(np.concatenate(spots)), normal, np.zeros(len(normal))

        shake = np.c_[rng.normal(0, np.radians(.2), (n, 3)), rng.normal(0, .008, (n, 3))]
        start = [t @ d for t, d in zip(true, self.bundle.exp6(torch.from_numpy(shake)).numpy())]
        near = self.stereo.partners(given, start, K)
        self.assertGreater(min(map(len, near)), 2)
        poses, _ = self.stereo.polish(start, given, torch.ones_like(given, dtype=torch.bool), gray, near, K, planes,
                                      levels=((2, 6), (1, 8)), points=1000, generator=torch.Generator().manual_seed(0))
        before, after = self.error(start, true), self.error(poses, true)
        self.assertLess(after[0], before[0] / 2)
        self.assertLess(after[1], before[1] / 2)

        rough = given.clone()
        for i in range(n):
            rough[i] = self.stereo.refine(given[i], self.stereo.Matcher(i, near[i], gray, true, K),
                                          generator=torch.Generator().manual_seed(i))[0]
        count, depth = self.stereo.verify(3, near[3], rough, true, K)
        ok = count >= 2
        self.assertGreater(float(ok.float().mean()), .5)
        was, now = ((d / truth[3] - 1).abs()[ok].median() for d in (given[3], depth))
        self.assertLess(float(now), float(was) / 2)
        self.assertLess(self.stereo.discord(3, near[3], rough, gray, true, K), .2)
        self.assertGreater(self.stereo.discord(3, near[3], rough, gray, start, K), .2)

        flat, on = self.stereo.Planes(*planes, "cpu").snap(given[3], true[3], K)
        self.assertGreater(float(on.float().mean()), .5)
        self.assertLess(float((flat - truth[3]).abs()[on].median()), .002)

    def test_no_cusolver_handle_still_solves_pose_without_hiding_singularities(self):
        torch = self.fuse.torch
        A, b = torch.diag(torch.arange(1., 7.)), torch.ones(6)
        expected = torch.linalg.solve(A, b)
        with patch.object(torch.linalg, "solve", side_effect=[
                RuntimeError("cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR"), expected]) as solve:
            self.assertTrue(torch.equal(self.bundle.solve_pose(A, b), expected))
            self.assertEqual(solve.call_args.args[0].device.type, "cpu")
        with self.assertRaises(RuntimeError):
            self.bundle.solve_pose(A * 0, b)

    def test_external_vram_pressure_waits_without_loading_the_model(self):
        from rua.vggt_worker import wait_for_memory
        gb = 1024**3
        free = iter([500, gb, 3*gb])
        cuda = SimpleNamespace(mem_get_info=lambda: (next(free), 24*gb))
        messages = []
        with patch("rua.vggt_worker.time.sleep") as pause:
            wait_for_memory(cuda, lambda text, ratio, wait: messages.append(wait))
        self.assertEqual(messages, [True, True])
        self.assertEqual(pause.call_count, 2)
        with patch("rua.vggt_worker.time.monotonic", side_effect=[0., 1801.]), self.assertRaises(TimeoutError):
            wait_for_memory(SimpleNamespace(mem_get_info=lambda: (10, gb)), None)

    def test_stream_blocks_preserves_exact_eval_and_keeps_weights_on_host(self):
        from rua.vggt_worker import stream_blocks
        torch = self.fuse.torch
        net = torch.nn.Module()
        a = net.aggregator = torch.nn.Module()
        a.patch_embed = torch.nn.Module()
        a.patch_embed.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
        a.frame_blocks = torch.nn.ModuleList([torch.nn.BatchNorm1d(4)])
        a.global_blocks = torch.nn.ModuleList([torch.nn.Linear(4, 2)])
        x = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        def run():
            return a.global_blocks[0](a.frame_blocks[0](a.patch_embed.blocks[0](x)))
        net.eval()
        with torch.inference_mode():
            expected = run()
            stream_blocks(net, "cpu")
            self.assertEqual(list(net.parameters()), [])
            self.assertTrue(torch.equal(expected, run()))
            self.assertTrue(torch.equal(expected, run()))

    def test_failed_inference_releases_queue_even_when_traceback_is_kept(self):
        from rua import vggt_worker
        with patch.object(vggt_worker, "infer", side_effect=RuntimeError("out of memory")), \
             patch.object(vggt_worker, "queue_up", return_value=tempfile.TemporaryFile()) as lock:
            try:
                vggt_worker.run(dict(device="cpu", source=".", todo=[1]))
            except RuntimeError:
                self.assertTrue(lock.return_value.closed)
            else:
                self.fail("推理应该失败")

    def test_small_losses_never_replace_best_pose(self):
        # 每次走一步，光度残差都比上一次大 2%。若用上一次代替最优值就会越走越远。
        torch = self.bundle.torch
        gray = torch.rand((2, 48, 64), generator=torch.Generator().manual_seed(1))
        gray[1] = gray[0]
        poses = np.stack([np.eye(4)] * 2)
        K = np.array([[40., 0., 32.], [0., 40., 24.], [0., 0., 1.]])
        nothing = self.fuse.cKDTree(np.full((1, 3), 99.)), np.zeros((1, 3)), np.ones(1)
        sample, offsets = self.stereo.F.grid_sample, iter(np.repeat([.1, .102, .104, .106], 2))

        def dim(*args, **kwargs):
            got = sample(*args, **kwargs)
            got[:, 0] += next(offsets)
            return got

        move = torch.zeros(12, dtype=torch.float64)
        move[3::6] = .01
        with patch.object(self.stereo.F, "grid_sample", dim), patch.object(torch.linalg, "solve", return_value=move):
            refined, _ = self.stereo.polish(poses, torch.ones_like(gray), gray > 0, gray, [[1], [0]], K,
                                             nothing, levels=((1, 3),), generator=torch.Generator().manual_seed(0))
        np.testing.assert_allclose(refined, poses, atol=1e-7)

    def test_photos_seen_by_one_neighbour_do_not_drift(self):
        """每个点只有一张别的照片能印证时，深度一调就完全吻合。不能因此把噪声估成 0，让位姿飘走。"""
        torch, (w, h), n = self.bundle.torch, (480, 270), 6
        K = self.K * [[w / W], [h / H], [1]]
        true = [self.camera.in_map(dict(x=.9 + .16 * k, y=.8, yaw=np.pi / 2 + .05 * (k - 3))) for k in range(n)]
        views = [look(p, K, w, h, self.skins) for p in true]
        gray = torch.from_numpy(np.stack([v[0] @ np.float32([.299, .587, .114]) / 255 for v in views])).float()
        depth = torch.from_numpy(np.stack([v[1] for v in views])).float()
        shake = np.c_[np.random.default_rng(6).normal(0, np.radians(.1), (n, 3)), np.random.default_rng(7).normal(0, .004, (n, 3))]
        start = [t @ d for t, d in zip(true, self.bundle.exp6(torch.from_numpy(shake)).numpy())]
        nothing = self.fuse.cKDTree(np.full((1, 3), 99.)), np.zeros((1, 3)), np.ones(1)
        near = [[k ^ 1] for k in range(n)]                              # 两两成对
        poses, noise = self.stereo.polish(start, depth, torch.ones_like(depth, dtype=torch.bool), gray, near, K, nothing, slack=.06,
                                          levels=((1, 25),), points=800, generator=torch.Generator().manual_seed(0))
        self.assertGreaterEqual(noise, self.stereo.FAINT)
        before, after = self.error(start, true), self.error(poses, true)
        self.assertLess(after[0], before[0] * 1.5)
        self.assertLess(after[1], before[1] * 1.5)

    def test_odd_photo_is_outvoted_and_exposure_evened(self):
        torch, dev = self.bundle.torch, "cpu"
        K = np.array([[100., 0, 80], [0, 100, 45], [0, 0, 1]])
        poses, files = [np.eye(4) for _ in range(5)], []
        poses[2][2, 3] = .8                                             # 离得最近的一张，本来由它说了算
        with tempfile.TemporaryDirectory() as root:
            for i in range(5):
                photo = np.full((90, 160, 3), (150, 140, 120), np.uint8)
                if i == 2:
                    photo[30:60, 60:100] = (200, 20, 20)
                if i > 2:                                               # 自动曝光让同一面墙时亮时暗
                    photo = (photo * (.85, 1.15)[i - 3]).astype(np.uint8)
                files.append(str(Path(root) / ("%d.png" % i)))
                Image.fromarray(photo).save(files[-1])
            u, v = torch.meshgrid(torch.arange(-15, 16) * .05, torch.arange(-8, 9) * .05, indexing="xy")
            vertices = torch.stack([u.ravel(), v.ravel(), torch.full((31 * 17,), 2.)], 1)
            at = (torch.arange(16)[:, None] * 31 + torch.arange(30)).ravel()
            quads = torch.stack([at, at + 1, at + 32, at + 31], 1)
            volume = SimpleNamespace(dev=dev, normals=lambda p: torch.tensor([0., 0, -1]).expand(p.shape))
            seen = torch.stack([torch.full((90, 160), 2. - float(p[2, 3])) for p in poses])
            color, known = self.fuse.paint(volume, vertices, quads, files, poses, np.ones(5), seen, K, 4)
        self.assertTrue(bool(known.all()))
        color = color.numpy().astype(int)
        self.assertLess(np.abs(color - (150, 140, 120)).max(), 12)
        self.assertLess(color.std((0, 1)).max(), 4)

    def test_grazing_floor_is_not_an_edge(self):
        torch = self.bundle.torch
        floor = (.32 / ((torch.arange(200) + .5) * .004)).clamp(max=20.)[:, None].expand(200, 60).clone()      # 离地 0.32 米平视地面
        self.assertLess(float(self.fuse.edges(floor)[8:].float().mean()), .01)
        floor[60:, 30:] = .8                                            # 前面立着一个箱子
        self.assertTrue(bool(self.fuse.edges(floor)[70:75, 29:31].all()))

    def test_sheet_fits_large_meshes(self):
        for count in (1000, 2 * 1024 ** 2, 2 * 1024 ** 2 + 1, 4 * 1024 ** 2 + 1, 9 * 1024 ** 2):
            k, cols = self.fuse.sheet(count)
            self.assertLessEqual(-(-count // cols) * k, 8192)
            self.assertLessEqual(cols * k, 8192)

    def test_small_hole_is_closed_and_large_one_stays(self):
        torch = self.bundle.torch
        volume = self.fuse.Volume([0, 0, 0], [2., 2., .5], .02, "cpu")
        z = torch.arange(volume.shape[2]) * .02 - .25
        volume.sdf[:] = (z / .06).clamp(-1, 1)
        volume.weight[:] = torch.where(z > -.06, 1., 0.)
        volume.weight[20:25, 20:25] = 0                                 # 十厘米见方
        volume.weight[50:80, 50:80] = 0                                 # 六十厘米见方
        made = volume.heal(.2)
        vertices, quads = volume.surface()
        quads = self.fuse.flush(volume, vertices, quads, made)
        center = vertices[quads].mean(1)
        near = lambda x, y, r: int(((center[:, 0] - x).abs().maximum((center[:, 1] - y).abs()) < r).sum())
        self.assertGreater(near(.44, .44, .04), 8)
        self.assertEqual(near(1.29, 1.29, .15), 0)
        self.assertLess(float((center[:, 2] - .25).abs().max()), .01)


if __name__ == "__main__":
    unittest.main()

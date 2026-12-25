"""标定的数学部分，用合成的角点验证。需要 opencv，没有就跳过。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import cv2
    from rua.calib import board, capture, lens
except ImportError:
    cv2 = None

SIZE = 1920, 1080


def shots(true, n, seed=1, noise=.25):
    """把标定板随机摆在镜头前，返回看得见的角点。"""
    rng = np.random.default_rng(seed)
    flat = board.board(1).getChessboardCorners().astype(float)
    found = []
    while len(found) < n:
        R = cv2.Rodrigues(rng.uniform(-.6, .6, 3) * [1, 1, .5])[0]
        points = flat @ R.T + [rng.uniform(-.45, .35), rng.uniform(-.28, .15), rng.uniform(.28, .6)]
        p = true.pixels(points)
        keep = ((p > 5) & (p < np.array(SIZE) - 5)).all(1) & (np.abs(points[:, 0] / points[:, 2]) < 1.15) \
            & (np.abs(points[:, 1] / points[:, 2]) < .75)
        if keep.sum() >= 8:
            found.append((flat[keep], p[keep] + rng.normal(0, noise, (keep.sum(), 2))))
    return found


@unittest.skipUnless(cv2, "没有安装 opencv")
class LensTest(unittest.TestCase):
    true = lens.Lens([[1010, 0, 975], [0, 1008, 528], [0, 0, 1]], [-.31, .13, .0006, -.0004, -.03], SIZE) if cv2 else None

    def test_recovers_focal_and_distortion(self):
        views = shots(self.true, 36)
        views[7] = views[7][0], views[7][1] + np.random.default_rng(2).normal(0, 6, views[7][1].shape)      # 一张拍糊的
        found, info = lens.solve(views, SIZE)
        self.assertLess(abs(found.K[0, 0] - 1010), 6)
        self.assertLess(abs(found.K[0, 2] - 975), 5)
        self.assertLess(info["rms_px"], .4)
        self.assertGreaterEqual(info["used"], 35)
        # 角点有 0.25 像素噪声时，36 张照片本来就只能定到 1 像素左右
        self.assertLess(np.median(self.apart(found)), 1.)

    def test_exact_corners_give_the_exact_lens(self):
        found = lens.fit(shots(self.true, 20, noise=0), SIZE, "普通 5 参数")
        self.assertLess(self.apart(found).max(), .02)

    def apart(self, found):
        """画面中部各处的视线方向和真值差几个像素。镜头整体朝向的差别由安装角吸收，先转到一起再比。"""
        grid = np.stack(np.meshgrid(np.linspace(300, 1620, 9), np.linspace(150, 930, 7)), -1).reshape(-1, 2)

        def unit(one):
            r = np.column_stack([one.rays(grid), np.ones(len(grid))])
            return r / np.linalg.norm(r, axis=1, keepdims=True)
        U, _, V = np.linalg.svd(unit(found).T @ unit(self.true))
        return np.linalg.norm(self.true.pixels(unit(found) @ (U @ V)) - grid, axis=1)

    def test_bent_paper_is_left_out(self):
        views = shots(self.true, 24, noise=.15)
        for k in (4, 11, 20):                                                   # 纸的下半张垂下来，偏离平面约 6 毫米
            flat, p = shots(self.true, 1, seed=50 + k, noise=0.)[0]
            bent = flat + np.column_stack([0 * flat[:, :2], .8 * flat[:, 1] ** 2])
            R, t, _ = self.true.locate(flat, p)
            views[k] = flat, self.true.pixels(bent @ R.T + t)
        good, sigma = lens.cull(views, SIZE)
        bad = set(np.flatnonzero(~good).tolist())
        self.assertLessEqual({4, 20}, bad)
        self.assertLessEqual(bad, {4, 11, 20})                                  # 11 几乎正对镜头，弯一点看不出来，也不碍事
        self.assertLess(sigma, 6)

    def test_bend_is_solved_together_with_the_lens(self):
        """张张都有点弯的一批照片：当成平的，焦距会偏；一起求弯曲就能找回来。"""
        rng, views = np.random.default_rng(9), []
        for flat, p in shots(self.true, 40, noise=0.):
            R, t, _ = self.true.locate(flat, p)
            views.append((flat, self.true.pixels(lens.sag(flat, rng.normal(0, .003, 4) * [1, 1, 1, .4]) @ R.T + t) + rng.normal(0, .15, p.shape)))
        plain = lens.fit(views, SIZE, "普通 5 参数")
        found, each, sigma = lens.refine(plain, views)
        self.assertLess(abs(found.K[0, 0] - 1010), 3)
        self.assertLess(np.median(self.apart(found)), .6 * np.median(self.apart(plain)))
        self.assertLess(sigma[0], 4)

    def test_straight_view_has_no_border_and_is_a_pinhole(self):
        f = lens.straight(self.true)
        x, y = lens.maps(self.true, f)
        self.assertGreaterEqual(min(x.min(), y.min()), 0)
        self.assertLessEqual(x.max(), SIZE[0] - 1)
        self.assertLessEqual(y.max(), SIZE[1] - 1)
        point = np.array([[.4, -.2, 1.3]])
        u, v = (point[0, :2] / point[0, 2] * f + [640, 360] - .5).round().astype(int)
        self.assertLess(np.abs(np.array([x[v, u], y[v, u]]) - self.true.pixels(point)[0]).max(), 1.2)

    def test_boards_are_told_apart(self):
        for number in (1, 2):
            image = cv2.copyMakeBorder(board.board(number).generateImage((1008, 720)), 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=255)
            with tempfile.TemporaryDirectory() as folder:
                seen, ids, _ = capture.LensStep(Path(folder)).detect(image)
            self.assertEqual((seen, len(ids)), (number, 24))


if __name__ == "__main__":
    unittest.main()

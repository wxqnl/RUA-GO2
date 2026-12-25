"""第一步：镜头的焦距、主点和畸变。

每张照片里标定板的角点位置已知，解出让所有角点都落回原处的镜头参数。畸变有几种写法，
用没参与计算的照片来比较，选最准的一种，避免参数多的写法只是记住了这批照片。
"""
import math

import cv2
import numpy as np

MODELS = {"普通 5 参数": 0, "普通 8 参数": cv2.CALIB_RATIONAL_MODEL, "鱼眼": None}


class Lens:
    """一组镜头参数。dist 有 4 个数是鱼眼写法，更多是普通写法。"""

    def __init__(self, K, dist, size):
        self.K, self.dist, self.size = np.asarray(K, float), np.asarray(dist, float).ravel(), tuple(size)

    @property
    def fisheye(self):
        return len(self.dist) == 4

    def rays(self, pixels):
        """像素 → 去掉畸变后 z=1 平面上的点。"""
        p = np.asarray(pixels, float).reshape(-1, 1, 2)
        if self.fisheye:
            return cv2.fisheye.undistortPoints(p, self.K, self.dist).reshape(-1, 2)
        term = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-9)
        if hasattr(cv2, "undistortPointsIter"):                   # OpenCV 5 把它并进了 undistortPoints
            return cv2.undistortPointsIter(p, self.K, self.dist, None, None, term).reshape(-1, 2)
        return cv2.undistortPoints(p, self.K, self.dist, criteria=term).reshape(-1, 2)

    def pixels(self, points):
        """相机系的点 → 像素。"""
        p, zero = np.asarray(points, float).reshape(-1, 1, 3), np.zeros(3)
        if self.fisheye:
            return cv2.fisheye.projectPoints(p, zero, zero, self.K, self.dist)[0].reshape(-1, 2)
        return cv2.projectPoints(p, zero, zero, self.K, self.dist)[0].reshape(-1, 2)

    def locate(self, board, pixels):
        """标定板在相机系里的位姿 R、t，和重投影误差（像素，逐点）。"""
        flat = self.rays(pixels)
        ok, r, t = cv2.solvePnP(board, flat, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        r, t = cv2.solvePnPRefineLM(board, flat, np.eye(3), None, r, t)
        R = cv2.Rodrigues(r)[0]
        return R, t.ravel(), np.linalg.norm(self.pixels(board @ R.T + t.ravel()) - pixels, axis=1)

    def spec(self):
        return dict(K=self.K.round(5).tolist(), dist=self.dist.round(8).tolist(), size=list(self.size))


def fit(views, size, model):
    """views：[(板上的点 N×3, 像素 N×2)]"""
    board = [v[0].astype(np.float32).reshape(-1, 1, 3) for v in views]
    pixels = [v[1].astype(np.float32).reshape(-1, 1, 2) for v in views]
    term = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-10)
    f = .55 * size[0]
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.]])
    if MODELS[model] is None:
        flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
        _, K, dist, _, _ = cv2.fisheye.calibrate([b.astype(np.float64).reshape(1, -1, 3) for b in board],
                                                 [p.astype(np.float64).reshape(1, -1, 2) for p in pixels],
                                                 size, K, np.zeros(4), flags=flags, criteria=term)
        return Lens(K, dist, size)
    flags = MODELS[model] | cv2.CALIB_USE_INTRINSIC_GUESS
    _, K, dist, _, _ = cv2.calibrateCamera(board, pixels, size, K, np.zeros(8 if MODELS[model] else 5), flags=flags, criteria=term)
    return Lens(K, dist.ravel()[:8 if MODELS[model] else 5], size)


def errors(lens, views):
    found = [lens.locate(*v) for v in views]
    return [f[2] if f else np.full(len(v[0]), 99.) for f, v in zip(found, views)]


def rms(parts):
    return float(np.sqrt(np.mean(np.concatenate(parts) ** 2))) if parts else math.inf


def cull(views, size):
    """找出纸没贴平或拍糊的照片。平的纸不管怎么倾斜，都能和其他照片共用一组镜头参数，弯的不能。

    返回逐张是否可用，和焦距的标准差（像素）。倾斜的照片不够时，焦距定不准，标准差会很大。
    """
    good, seen = np.ones(len(views), bool), set()
    while True:
        used = [v for v, g in zip(views, good) if g]
        lens = fit(used, size, "普通 5 参数")
        each = np.array([rms([e]) for e in errors(lens, views)])
        new = each < max(.6, 2.5 * float(np.median(each[good])))
        if (new == good).all() or new.sum() < 8 or new.tobytes() in seen:
            break
        seen.add(new.tobytes())
        good = new
    flat = [v[0].astype(np.float32).reshape(-1, 1, 3) for v in used], [v[1].astype(np.float32).reshape(-1, 1, 2) for v in used]
    found = cv2.calibrateCameraExtended(*flat, size, lens.K.copy(), lens.dist.copy(), flags=cv2.CALIB_USE_INTRINSIC_GUESS)
    return good, float(found[5].ravel()[0])


def sag(board, bend):
    """纸面偏离平面的样子：两个方向的弯、扭，和下半张垂下来的弯。单位米，按离纸中心 10 厘米处计。"""
    x, y = ((board[:, :2] - [.126, .09]) / .1).T
    return np.column_stack([board[:, :2], board[:, 2] + np.column_stack([x * x, x * y, y * y, y ** 3]) @ bend])


def refine(lens, views, bend=.004):
    """把每张照片里纸的弯曲也当成未知数，和镜头参数一起求。手拿的纸很难完全平，当成平的会把焦距带偏。

    只用于普通 5 参数。返回 Lens、每张照片的误差（像素）和焦距、主点的标准差。
    """
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    own, each = 9, 10                                             # 镜头 9 个数；每张照片：位姿 6 个，弯曲 4 个
    soft = bend * np.array([1., 1., 1., .5])
    start = [lens.K[0, 0], lens.K[1, 1], lens.K[0, 2], lens.K[1, 2], *lens.dist]
    for flat, p in views:
        R, t, _ = lens.locate(flat, p)
        start += [*cv2.Rodrigues(R)[0].ravel(), *t, 0., 0., 0., 0.]
    sizes = [2 * len(flat) + 4 for flat, _ in views]
    pattern, row = lil_matrix((sum(sizes), len(start)), dtype=int), 0
    pattern[:, :own] = 1
    for i, n in enumerate(sizes):
        pattern[row:row + n, own + each * i:own + each * (i + 1)] = 1
        row += n

    def matrix(v):
        return np.array([[v[0], 0., v[2]], [0., v[1], v[3]], [0., 0., 1.]])

    def off(v):
        K = matrix(v)
        for i, (flat, p) in enumerate(views):
            q = v[own + each * i:own + each * (i + 1)]
            yield cv2.projectPoints(sag(flat, q[6:]), q[:3], q[3:6], K, v[4:own])[0].reshape(-1, 2) - p, q[6:]

    def residual(v):
        return np.concatenate([part for d, b in off(v) for part in (d.ravel() / .25, b / soft)])
    scale = np.concatenate([[5.] * 4, [.01] * 5, np.tile([.01] * 3 + [.005] * 3 + [.002] * 4, len(views))])
    found = least_squares(residual, start, jac_sparsity=pattern, x_scale=scale, loss="soft_l1", f_scale=2., max_nfev=80)
    each_px = np.array([math.sqrt((d ** 2).sum(1).mean()) for d, _ in off(found.x)])
    J = found.jac.toarray()
    return Lens(matrix(found.x), found.x[4:own], lens.size), each_px, np.sqrt(np.diag(np.linalg.pinv(J.T @ J)))[:4]


def solve(views, size, bent=()):
    """返回 Lens 和说明用的数字。bent 是纸弯得明显的照片，只在能算出弯曲时才用。"""
    folds = [([v for i, v in enumerate(views) if i % 4 != k], [v for i, v in enumerate(views) if i % 4 == k]) for k in range(4)]
    scores = {}
    for model in MODELS:
        try:
            scores[model] = rms([e for train, test in folds for e in errors(fit(train, size, model), test)])
        except cv2.error:
            scores[model] = math.inf
    # 8 参数要明显更好才用，否则选参数少的
    best = min(scores, key=lambda m: scores[m] * (1.03 if m == "普通 8 参数" else 1.))
    if not math.isfinite(scores[best]):
        raise ValueError("这批照片解不出镜头参数，请重新采集")
    used = list(views)
    for _ in range(3):                                            # 去掉拍糊或纸没贴平的几张
        lens = fit(used, size, best)
        each = [rms([e]) for e in errors(lens, used)]
        keep = [v for v, e in zip(used, each) if e < max(.6, 3 * float(np.median(each)))]
        if len(keep) == len(used) or len(keep) < 12:
            break
        used = keep
    # 重复抽样，看焦距和主点到底有多确定
    rng, spread = np.random.default_rng(5), []
    for _ in range(12):
        pick = [used[i] for i in rng.integers(0, len(used), len(used))]
        try:
            spread.append(fit(pick, size, best).K[[0, 1, 0, 1], [0, 1, 2, 2]])
        except cv2.error:
            pass
    info = dict(model=best, held_out_px={m: round(s, 3) for m, s in scores.items() if math.isfinite(s)},
                rms_px=round(rms(errors(lens, used)), 3), used=len(used), views=len(views) + len(bent),
                spread_px=np.std(spread, 0).round(2).tolist() if len(spread) > 5 else None)
    if best == "普通 5 参数":
        everything = [*views, *bent]
        for _ in range(2):
            lens, each, sigma = refine(lens, everything)
            keep = each < max(.8, 3 * float(np.median(each)))
            if keep.all():
                break
            everything = [v for v, k in zip(everything, keep) if k]
        info.update(rms_px=round(float(np.sqrt((each ** 2).mean())), 3), used=len(everything), spread_px=sigma.round(2).tolist(), bend=True)
    return lens, info


def straight(lens, width=1280, height=720, turn=None, tilt_only=True):
    """去畸变后的虚拟相机：没有畸变，主点在正中，横竖焦距相同。取不露黑边的最大视野，返回焦距。

    turn 是虚拟相机 → 真相机的旋转，用来同时摆正装歪的角度。
    """
    turn = np.eye(3) if turn is None else turn
    edge = np.linspace(-1, 1, 41)
    border = np.concatenate([np.stack([edge, np.full(41, s)], 1) for s in (-1, 1)] +
                            [np.stack([np.full(41, s), edge], 1) for s in (-1, 1)]) * [width / 2, height / 2]

    def inside(f):
        rays = np.column_stack([border / f, np.ones(len(border))])
        real = rays @ turn.T
        if (real[:, 2] < .15).any():
            return False
        p = lens.pixels(real)
        back = lens.rays(p)                                       # 多项式在视野外会折返，来回不一致就不可信
        flat = real[:, :2] / real[:, 2:]
        return bool(((p >= 1) & (p <= np.array(lens.size) - 2)).all() and np.abs(back - flat).max() < .01)
    low, high = .2 * width, 2. * width
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (low, middle) if inside(middle) else (middle, high)
    return high


def maps(lens, f, width=1280, height=720, turn=None):
    """cv2.remap 用的查找表：虚拟相机的每个像素去原图哪里取。"""
    turn = np.eye(3) if turn is None else np.asarray(turn, float)
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    rays = np.stack([(u + .5 - width / 2) / f, (v + .5 - height / 2) / f, np.ones_like(u, float)], -1).reshape(-1, 3) @ turn.T
    p = lens.pixels(rays).reshape(height, width, 2).astype(np.float32)
    return p[..., 0], p[..., 1]

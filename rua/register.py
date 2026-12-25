"""把一路上的每圈雷达互相对齐。只用 numpy。

单独一圈雷达很准，平面上的起伏只有三四毫米。但每圈的位姿有几厘米、一两度的误差，叠在一起墙就厚了、歪了，桌沿也毛了，
照片重建时拿它当尺子更对不上。这里把空间切成小方块，每块里的点拟合一个平面，再让每一圈都尽量贴到这些平面上，反复几轮；
地面另外当成一整块水平面。建图位姿把整体拴住，不会漂走。
"""
import numpy as np

from .geometry import rotation

SIZES = (1.2, 1., .8, .8, .6, .6, .5, .5, .4, .4, .4, .3, .3, .3, .3, .3)       # 每轮的方块边长，先粗后细
HOLD = np.array([np.radians(2.)] * 3 + [.08, .08, .05])       # 建图位姿大概有多准：绕 x、y、z 转，沿 x、y、z 移
NOISE = .01                                                   # 对齐以后，点离平面大约这么远
TRUST = .1                                                    # 同一圈里相邻的点误差彼此相关，信息量打折
EACH = 400                                                    # 每圈平均取这么多点来算就够了


def turned(w):
    """N×3 的旋转向量 → N×3×3 的旋转矩阵。"""
    w = np.asarray(w, float).reshape(-1, 3)
    angle = np.linalg.norm(w, axis=1)
    x, y, z = (w / np.maximum(angle, 1e-12)[:, None]).T
    o = np.zeros_like(x)
    K = np.stack([o, -z, y, z, o, -x, -y, x, o], 1).reshape(-1, 3, 3)
    return np.eye(3) + np.sin(angle)[:, None, None] * K + (1 - np.cos(angle))[:, None, None] * (K @ K)


def planes(points, weight, shot, size, shift, thick):
    """每个方块里的平面：返回每个点所在方块的中心、法向，以及这块算不算平面。"""
    cell = np.floor(points / size + shift).astype(np.int64)
    cell -= cell.min(0)
    wide = cell.max(0) + 1
    at = np.unique((cell[:, 0] * wide[1] + cell[:, 1]) * wide[2] + cell[:, 2], return_inverse=True)[1].reshape(-1)
    n, shots = at.max() + 1, int(shot.max()) + 1
    total = np.maximum(np.bincount(at, weight, n), 1e-9)
    center = np.stack([np.bincount(at, weight * points[:, k], n) for k in range(3)], 1) / total[:, None]
    d = points - center[at]
    cov = np.empty((n, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            cov[:, a, b] = cov[:, b, a] = np.bincount(at, weight * d[:, a] * d[:, b], n) / total
    value, vector = np.linalg.eigh(cov)
    seen = np.bincount(np.unique(at * shots + shot) // shots, minlength=n)             # 至少两圈都看到，才有得对
    flat = (total > 6) & (seen > 1) & (value[:, 0] < thick ** 2) & (value[:, 1] > (.12 * size) ** 2) & (value[:, 0] < .04 * value[:, 1])
    return center[at], vector[at, :, 0], flat[at]


def align(points, eyes, shot, floor_z=None, each=EACH):
    """points 为 N×3，shot 是每个点属于第几圈，eyes 是各圈雷达的位置 M×3。返回各圈的 (旋转向量, 平移)，绕各自的 eyes 转。"""
    m = len(eyes)
    if not len(points):
        return np.zeros((m, 3)), np.zeros((m, 3))
    if len(points) > each * m:
        pick = np.sort(np.random.default_rng(0).choice(len(points), each * m, replace=False))
        points, shot = points[pick], shot[pick]
    local, change, weight = points - eyes[shot], np.zeros((m, 6)), np.ones(len(points))         # change：转、移
    up = np.array([0., 0., 1.])
    for turn, size in enumerate(SIZES):
        now = (turned(change[:, :3])[shot] @ local[..., None])[..., 0]
        world, wide = now + eyes[shot] + change[shot, 3:], max(NOISE, .08 * .75 ** turn)
        A, g = np.tile(np.diag(HOLD ** -2), (m, 1, 1)), change * HOLD ** -2

        def pull(normal, off, w):
            """这些点应当在各自的平面上，off 是还差多少。"""
            w = w * TRUST / wide ** 2 / (1 + (off / (2 * wide)) ** 2) ** 2
            J = np.concatenate([np.cross(now, normal), np.broadcast_to(normal, now.shape)], 1)
            for a in range(6):
                g[:, a] += np.bincount(shot, w * J[:, a] * off, m)
                for b in range(a, 6):
                    A[:, a, b] += np.bincount(shot, w * J[:, a] * J[:, b], m)
                    A[:, b, a] = A[:, a, b]
        center, normal, flat = planes(world, weight, shot, size, turn % 3 / 3, max(.02, 1.2 * wide))
        off = ((world - center) * normal).sum(1)
        weight = np.where(flat, 1 / (1 + (off / (2 * wide)) ** 2) ** 2, .3)
        pull(normal, off, flat)
        if floor_z is not None:
            off = world[:, 2] - floor_z
            pull(up, off, np.abs(off) < max(.03, .15 * .8 ** turn))
        change += np.clip(-np.linalg.solve(A, g[..., None])[..., 0], -.05, .05)
    return change[:, :3], change[:, 3:]


class Fixes:
    """各圈雷达的修正。照片按拍摄时刻、走过的轨迹按位置，跟着改。"""

    def __init__(self, times, eyes, turns, moves):
        self.times, self.eyes, self.turns, self.moves = (np.asarray(a, float) for a in (times, eyes, turns, moves))
        # 雷达两路消息可能交错到达。保留原来的圈号给点云，只在按时间插值时排序。
        self.order = np.argsort(self.times, kind="stable")

    @classmethod
    def of(cls, points, shot, times, eyes, floor_z=None, each=EACH):
        return cls(times, eyes, *align(np.asarray(points, float), np.asarray(eyes, float), np.asarray(shot), floor_z, each))

    def cloud(self, points, shot):
        out = np.empty((len(points), 3))
        for k in range(0, len(points), 500_000):
            part = np.s_[k:k + 500_000]
            i, p = shot[part], np.asarray(points[part], float)
            out[part] = (turned(self.turns)[i] @ (p - self.eyes[i])[..., None])[..., 0] + self.eyes[i] + self.moves[i]
        return out

    def path(self, xy):
        """走过的点跟着最近的那一圈改。"""
        xy = np.asarray(xy, float).reshape(-1, 2)
        if not len(xy) or not len(self.eyes):
            return xy
        near = np.array([np.argmin(((self.eyes[:, :2] - p) ** 2).sum(1)) for p in xy])
        return self.cloud(np.column_stack([xy, np.zeros(len(xy))]), near)[:, :2]

    def pose(self, t, x, y, yaw, roll=0., pitch=0., z=0.):
        """t 时刻机身的位姿改成多少。返回 x、y、yaw、roll、pitch 和机身原点的高度 z。"""
        if not len(self.times):
            return dict(x=x, y=y, z=z, yaw=yaw, roll=roll, pitch=pitch)
        times = self.times[self.order]
        turn, move, eye = (np.array([np.interp(t, times, a[self.order, k]) for k in range(3)]) for a in (self.turns, self.moves, self.eyes))
        R = turned(turn)[0]
        spot, way = R @ (np.array([x, y, z]) - eye) + eye + move, R @ rotation(roll, pitch, yaw)
        return dict(x=float(spot[0]), y=float(spot[1]), z=float(spot[2]), yaw=float(np.arctan2(way[1, 0], way[0, 0])),
                    roll=float(np.arctan2(way[2, 1], way[2, 2])), pitch=float(-np.arcsin(np.clip(way[2, 0], -1, 1))))

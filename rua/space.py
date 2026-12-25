"""边走边画的平面图、房间和门的划分，以及新旧两次建图的对齐。只用 numpy。"""
import heapq
import logging
import math
from collections import deque

import numpy as np

from .floor import FREE, LOW, WALL, Floor
from .geometry import wrap

RES = .05
SPAN = 1200                         # 边长 60 m
CELL = .1                           # 划分房间用的格子
DOOR = .65                          # 离两侧墙都不到这么远的地方算窄处，对应宽 1.3 m 以内的门
EYE, AHEAD = .09, .17                # 雷达在机身原点的上方和前方这么多
BANDS = (.1, .35, .6, 2.)           # 障碍按离地高度分三层记，矮的、中间的、高的
SHARE = .04                         # 同一层里打中的次数不到穿过的这么多，就是路过的人或雷达虚点，不算障碍
GRAZE = .015                        # 射线的高度和打中过的高度差在这以内，才算从同一处穿过
PINCH = 4                           # 比 2 × 4 + 1 格（45 厘米）还窄的口子狗过不去
OFFSETS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]


def clean_rays(rays, floor_z, eye=EYE):
    """只剔除与多圈重复观测到的立面大量冲突的整圈。新房间的低重合本身不构成冲突。"""
    if len(rays) < 1000 or floor_z is None:
        return rays
    edges = np.r_[0, np.flatnonzero((rays[1:, :2] != rays[:-1, :2]).any(1)) + 1, len(rays)]
    n = len(edges) - 1
    if n < 8:
        return rays
    idx = np.repeat(np.arange(n), np.diff(edges))
    side = np.flatnonzero((rays[:, 4] > floor_z + .18) & (rays[:, 4] < floor_z + 2.1))
    if len(side) < 500:
        return rays
    # 每 10 cm 一格，一圈在同一格打中再多点也只算一次。
    def cells(xy):
        xy = np.floor(xy * 10).astype(np.int64)
        return xy[..., 0] * 2**24 + xy[..., 1]
    keys, inv = np.unique(cells(rays[side, 2:4]), return_inverse=True)
    inv = inv.ravel()
    shots = idx[side]
    votes = np.bincount(np.unique(inv * n + shots) // n, minlength=len(keys))
    counts = np.bincount(shots, minlength=n)
    agree = np.bincount(shots[votes[inv] >= 4], minlength=n)
    odd = np.flatnonzero((counts >= 100) & (agree < .30 * counts))
    if not len(odd):
        return rays
    lo, hi = np.full(len(keys), np.inf), np.full(len(keys), -np.inf)
    other = ~np.isin(shots, odd)
    good = inv[other]
    votes = np.bincount(np.unique(good * n + shots[other]) // n, minlength=len(keys))
    np.minimum.at(lo, good, rays[side[other], 4])
    np.maximum.at(hi, good, rays[side[other], 4])
    wall = (votes >= 7) & (hi - lo >= .35)
    valid = np.ones(len(rays), bool)
    for k in odd:
        i, j = edges[k:k + 2]
        ends = rays[i:j, 2:5]
        # 只在高于地面的射线上检查；丢掉靠近起点和终点的误差带。
        ends = ends[(ends[:, 2] > floor_z + .18) & (ends[:, 2] < floor_z + 2.1)]
        ends = ends[::max(1, len(ends) // 500)]
        start = rays[i, :2]
        delta = ends[:, :2] - start
        distance = np.linalg.norm(delta, axis=1)
        t = np.arange(.42, min(10., distance.max()), .07)
        ratio = t / np.maximum(.01, distance[:, None])
        key = cells(start + delta[:, None, :] * ratio[..., None])
        at = np.minimum(keys.searchsorted(key), len(keys) - 1)
        z = eye + (ends[:, 2:] - eye) * ratio
        crossed = ((t < distance[:, None] - .35) & (keys[at] == key) & wall[at] &
                  (lo[at] <= z) & (z <= hi[at]))
        passed = crossed.any(1)
        if passed.sum() >= 40 and passed.mean() > .25 and len(np.unique(at[crossed])) >= 6:
            logging.getLogger(__name__).warning(
                "剔除异常雷达圈 %d，射线 [%d, %d)，原点 (%.2f, %.2f)，多圈重合 %.1f%%，穿墙 %.1f%%",
                k, i, j, *start, 100 * agree[k] / counts[k], 100 * passed.mean())
            valid[i:j] = False
    return rays[valid] if not valid.all() else rays


def transform(points, pose):
    """平面位姿作用到 N×2 或 N×3 的点上，高度不变。"""
    out = np.array(points, float)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    x, y = out[:, 0].copy(), out[:, 1].copy()
    out[:, 0], out[:, 1] = pose[0] + c * x - s * y, pose[1] + s * x + c * y
    return out


def thin(points, size=.05):
    """每个小方块只留一个点。"""
    if not len(points):
        return points
    keep = np.unique(np.floor(points / size).astype(np.int32), axis=0, return_index=True)[1]
    return points[np.sort(keep)]


def tidy(points, size=.03, most=120_000):
    """每个小方块取平均，周围一个邻居都没有的孤点去掉。"""
    if not len(points):
        return points
    cell, at, count = np.unique(np.floor(points / size).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    at = at.reshape(-1)
    mean = np.stack([np.bincount(at, points[:, k], len(cell)) for k in range(3)], 1) / count[:, None]
    _, block, near = np.unique(cell // 4, axis=0, return_inverse=True, return_counts=True)
    mean = mean[(count > 1) | (near[block.reshape(-1)] > 1)]
    if len(mean) > most:
        mean = mean[np.random.default_rng(0).choice(len(mean), most, replace=False)]
    return mean


def level(points, guess):
    """从点云里找地面高度，guess 是大概的位置。地面点太少返回 None。"""
    z = points[np.abs(points[:, 2] - guess) < .15, 2]
    if len(z) < 80:
        return None
    counts, edges = np.histogram(z, 15, (guess - .15, guess + .15))
    return float(np.median(z[np.abs(z - edges[np.argmax(counts)] - .01) < .03]))


class LiveGrid:
    """自己的点云画的占据栅格。打到障碍两次以上才算障碍，射线穿过的地方算空地。

    走动的人、雷达扫到狗自己，都会留下几个点。后来同一高度的射线反复从那里穿过，就说明那里其实是空的。
    高度要对得很准：茶几和桌面只有几厘米厚，上下都有射线擦过去，不能因此把它抹掉。
    """

    def __init__(self, center=(0., 0.), height=.277, seed=None):
        self.origin = [math.floor(v / RES) * RES - SPAN * RES / 2 for v in center]
        self.free = np.zeros((SPAN, SPAN), bool)
        self.ground = np.zeros((SPAN, SPAN), bool)      # 真的扫到过地面的格子
        self.hit, self.past = (np.zeros((3, SPAN, SPAN), np.int32) for _ in range(2))
        self.low, self.high = (np.full((3, SPAN, SPAN), v, np.float32) for v in (9., -9.))         # 各格各层打中过的最低和最高处
        self.floor_z, self.leveled, self.eye = -height, False, EYE
        self.starts = set()
        self.near_hits = np.zeros_like(self.hit[0])
        self.saved = None
        if seed is not None:                    # 接着旧地图画
            self.floor_z, self.leveled = seed.floor_z, True
            scale = max(1, round(seed.res / RES))
            cells = np.repeat(np.repeat(seed.cells, scale, 0), scale, 1)
            r, c = (round((seed.origin[k] - self.origin[k]) / RES) for k in (1, 0))
            r0, c0 = max(0, r), max(0, c)
            cells = cells[r0 - r:, c0 - c:][:SPAN - r0, :SPAN - c0]
            area = np.s_[r0:r0 + cells.shape[0], c0:c0 + cells.shape[1]]
            self.saved = area, cells == FREE
            vertical = np.repeat(np.repeat(seed.vertical, scale, 0), scale, 1)
            vertical = vertical[r0-r:r0-r+cells.shape[0], c0-c:c0-c+cells.shape[1]]
            self.high[2][area][vertical] = 1.
            self.ground[area] = cells == FREE
            self.free[area], self.hit[1][area], self.hit[2][area] = cells == FREE, 9 * (cells == LOW), 9 * (cells == WALL)

    @classmethod
    def of(cls, rays, floor_z, eye=EYE, onto=None):
        """用存下的射线（起点 x、y 和打中的 x、y、z）从头画一遍。这时地面高度已经知道得更准，对齐也做完了。onto 是要接着画的那张。"""
        rays = np.asarray(rays, float)
        grid = onto or cls(rays[0, :2] if len(rays) else (0., 0.))
        grid.floor_z, grid.leveled, grid.eye = floor_z, True, eye
        if not len(rays):
            return grid
        # 先统计每格物体的高度，再回放射线。否则最后一圈才出现的行人永远没有穿过记录。
        for k in range(0, len(rays), 100_000):
            grid.add(None, rays[k:k + 100_000, 2:5])
        starts = np.flatnonzero(np.r_[True, (rays[1:, :2] != rays[:-1, :2]).any(1)])
        for shot in np.split(rays, starts[1:]):
            for k in range(0, len(shot), 5000):
                grid.add(shot[0, :2], shot[k:k + 5000, 2:5], trace_only=True)
        return grid

    def real(self, points):
        """去掉路过的人和虚点：打在后来判定是空地的格子里的障碍点。"""
        up = points[:, 2] - self.floor_z
        band = np.digitize(up, BANDS) - 1
        rows, cols = self.rowcol(points)
        check = np.flatnonzero((band >= 0) & (band < 3) & (rows >= 0) & (cols >= 0) & (rows < SPAN) & (cols < SPAN))
        at = band[check], rows[check], cols[check]
        keep = np.ones(len(points), bool)
        keep[check[self.hit[at] < SHARE * self.past[at]]] = False
        return points[keep & (up > -.12)]                                     # 亮地面会映出地面以下的虚点

    def rowcol(self, xy):
        return (np.floor((xy[:, 1] - self.origin[1]) / RES).astype(int),
                np.floor((xy[:, 0] - self.origin[0]) / RES).astype(int))

    def add(self, start, points, *, trace_only=False):
        points = np.asarray(points, float)
        if not self.leveled:                    # 用头几圈的地面回波定地面高度
            found = level(points, self.floor_z)
            if found is None:
                return
            self.floor_z, self.leveled = found, True
        up = points[:, 2] - self.floor_z
        points, up = points[(up > -.1) & (up < 2.)], up[(up > -.1) & (up < 2.)]
        rows, cols = self.rowcol(points)
        inside = (rows >= 0) & (cols >= 0) & (rows < SPAN) & (cols < SPAN)
        points, up, rows, cols = points[inside], up[inside], rows[inside], cols[inside]
        if not trace_only:
            band = np.digitize(up, BANDS) - 1
            solid = band >= 0
            struck, tall = (band[solid], rows[solid], cols[solid]), up[solid].astype(np.float32)
            np.add.at(self.hit, struck, 1)
            np.minimum.at(self.low, struck, tall)
            np.maximum.at(self.high, struck, tall)
            self.free[rows[~solid], cols[~solid]] = True
            self.ground[rows[~solid], cols[~solid]] = True
        if start is None:
            return
        r0, c0 = (int(v[0]) for v in self.rowcol(np.array([start[:2]], float)))
        if not (0 <= r0 < SPAN and 0 <= c0 < SPAN):
            return
        self.starts.add((r0, c0))
        # 旧射线没有机身朝向。仅凭短射程不能删点，留作回放时的必要证据。
        near = ((up >= BANDS[0]) & (up < BANDS[2]) &
                ((points[:, 0] - start[0])**2 + (points[:, 1] - start[1])**2 <= .40**2))
        np.add.at(self.near_hits, (rows[near], cols[near]), 1)
        steps = np.maximum(abs(rows - r0), abs(cols - c0))
        far = int(steps.max(initial=0))
        if not far:
            return
        k = np.arange(far)[None] / np.maximum(steps, 1)[:, None]
        on = np.arange(far)[None] < steps[:, None]
        r = np.rint(r0 + (rows - r0)[:, None] * k).astype(int)[on]
        c = np.rint(c0 + (cols - c0)[:, None] * k).astype(int)[on]
        self.free[r, c] = True
        # 射线在每一格离地多高。紧挨雷达和终点的几格不算，那里分不清是打中还是擦过
        eye = self.eye - self.floor_z
        height = (eye + (up - eye)[:, None] * k)[on]
        gone = np.broadcast_to(np.arange(far)[None], on.shape)[on]
        left = (steps[:, None] - np.arange(far)[None])[on]
        clear = (gone > 6) & (left > 2)
        at, height = (r * SPAN + c)[clear], height[clear]
        low, high = (np.digitize(height + d, BANDS) - 1 for d in (-GRAZE, GRAZE))
        for band, use in ((low, (low >= 0) & (low < 3)), (high, (high >= 0) & (high < 3) & (high != low))):
            spot, tall = band[use] * SPAN * SPAN + at[use], height[use]
            there = (tall > self.low.reshape(-1)[spot] - GRAZE) & (tall < self.high.reshape(-1)[spot] + GRAZE)
            spots, times = np.unique(spot[there], return_counts=True)
            self.past.reshape(-1)[spots] += times

    def connected(self, cells, r0, c0):
        """玻璃透射或反射也会画出一大片空地。只认与雷达起点或旧图连通的空地。

        临时加厚高障碍一格，堵住漏点；矮障碍不截断可见区域。只撤回空地，
        保留所有障碍，且不改原始统计，后来从另一面扫到就能恢复。
        """
        if not self.starts:
            return
        h, w = cells.shape
        def expand(mask):
            pad = np.pad(mask, 1)
            return np.logical_or.reduce([pad[y:y+h, x:x+w] for y in range(3) for x in range(3)])
        allowed = (cells != 0) & ~expand(cells == WALL)
        reached = np.zeros_like(allowed)
        if self.saved is not None:
            area, saved = self.saved
            seed = np.zeros_like(self.free)
            seed[area] = saved
            reached[:] = seed[r0:r0+h, c0:c0+w]
        for row, col in self.starts:
            if 0 <= row-r0 < h and 0 <= col-c0 < w:
                reached[row-r0, col-c0] = True
        inner = reached.copy()
        reached &= allowed
        if not reached.any():
            return
        while True:
            more = expand(reached) & allowed
            if np.array_equal(more, reached):
                break
            reached = more
        cells[(cells == FREE) & ~expand(reached)] = 0
        # 射线穿过玻璃也会从窗边的细缝漏出去。隔着狗过不去的窄口、又几乎没扫到地面的大片空地，
        # 是窗外，不是房间。门开得够宽，或者看得到对面地面的，都不受影响。
        wall = cells == WALL
        for _ in range(PINCH):
            wall = expand(wall)
        allowed = (cells != 0) & ~wall
        inner &= allowed
        while inner.any():
            more = expand(inner) & allowed
            if np.array_equal(more, inner):
                break
            inner = more
        if not inner.any():
            return
        for _ in range(PINCH + 1):
            inner = expand(inner) & (cells != 0)
        labels, count = components((cells == FREE) & ~inner, 400)
        ground = near = self.ground[r0:r0+h, c0:c0+w]
        for _ in range(6):
            near = expand(near)
        for k in range(1, count + 1):
            spot = labels == k
            if ground[spot].mean() < .05:
                cells[spot & ~near] = 0

    def clear_body(self, cells, area, trail):
        """只处理机身实际覆盖过的孤立低回波，不沿位姿跳变或断开的轨迹插值。"""
        xy = np.asarray(trail, float).reshape(-1, 2)
        if len(xy) < 2:
            return
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        close = np.isfinite(step) & (step < .20)
        xy = xy[np.r_[False, close] | np.r_[close, False]]
        if not len(xy):
            return
        # 只用实测中心。强证据时计入半格对角线和约 1 cm 对齐误差。
        radius = .20
        covered = np.full(cells.shape, np.inf)
        origin = np.asarray(self.origin) + RES * np.array([area[1].start, area[0].start])
        offsets = np.arange(-math.ceil(radius / RES), math.ceil(radius / RES) + 1)
        x, y = ((xy - origin) / RES).T
        cols = np.floor(x).astype(int)[:, None] + offsets
        rows = np.floor(y).astype(int)[:, None] + offsets
        dx = (cols + .5 - x[:, None]) * RES
        dy = (rows + .5 - y[:, None]) * RES
        distance2 = dy[:, :, None]**2 + dx[:, None, :]**2
        i, j, k = np.nonzero(distance2 <= radius**2)
        r, c = rows[i, j], cols[i, k]
        valid = (r >= 0) & (r < cells.shape[0]) & (c >= 0) & (c < cells.shape[1])
        np.minimum.at(covered, (r[valid], c[valid]), distance2[i, j, k][valid])
        # 保留原来 15 cm 内的腿部规则。更高或更靠边的孤点还须全部为近回波，
        # 高度集中且同高度多次被射线穿过。远处也能打中、旧图缺证据、连着别的障碍都保留。
        leg = ((covered <= .15**2) & (self.high[0][area] <= .25) &
               (self.hit[0][area] > 1) & (self.hit[1][area] == 0))
        hits = self.hit[0][area] + self.hit[1][area]
        passed = self.past[0][area] + self.past[1][area]
        top = np.maximum(self.high[0][area], self.high[1][area])
        bottom = np.minimum(self.low[0][area], self.low[1][area])
        echo = ((covered <= radius**2) & (hits > 1) & (self.near_hits[area] == hits) &
                (passed >= np.maximum(20, 2 * hits)) & (top <= .43) & (top - bottom <= .08))
        small = (leg | echo) & (cells == LOW) & (self.hit[2][area] == 0)
        solid = cells >= LOW
        for start in zip(*np.nonzero(small)):
            if not small[start]:
                continue
            group = {start}
            todo = [start]
            while todo and len(group) <= 6:
                r, c = todo.pop()
                if not small[r, c]:
                    break
                small[r, c] = False
                for dr, dc in OFFSETS:
                    p = r + dr, c + dc
                    if (0 <= p[0] < cells.shape[0] and 0 <= p[1] < cells.shape[1]
                            and solid[p] and p not in group):
                        group.add(p)
                        todo.append(p)
            else:
                if len(group) <= 6:
                    for p in group:
                        cells[p] = FREE

    def floor(self, trail=()):
        there = (self.hit > 1) & (self.hit >= SHARE * self.past)
        cells = np.where(there[2], WALL, np.where(there[0] | there[1], LOW, np.where(self.free, FREE, 0))).astype(np.uint8)
        rows, cols = np.flatnonzero(cells.any(1)), np.flatnonzero(cells.any(0))
        if not len(rows):
            rows = cols = np.array([SPAN // 2, SPAN // 2 + 1])
        r0, c0 = rows[0] // 2 * 2, cols[0] // 2 * 2
        cells = cells[r0:rows[-1] + 1, c0:cols[-1] + 1]
        # 射线之间漏下的小空洞，周围大多是空地就补上
        pad = np.pad(cells == FREE, 1)
        around = sum(pad[1 + dy:1 + dy + cells.shape[0], 1 + dx:1 + dx + cells.shape[1]].astype(int) for dy, dx in OFFSETS)
        cells = np.where((cells == 0) & (around >= 5), FREE, cells)
        self.connected(cells, r0, c0)
        # 桌面也高于 60 cm，但它下面通常是空的。判门时要求墙面延伸到
        # 离地半米以下，或在一米以上仍有回波；原障碍等级照原样给导航。
        area = np.s_[r0:r0+cells.shape[0], c0:c0+cells.shape[1]]
        self.clear_body(cells, area, trail)
        vertical = (self.low[0][area] < .52) | (self.low[1][area] < .52) | (self.high[2][area] >= 1.)
        return Floor.of(cells, RES, (self.origin[0] + c0 * RES, self.origin[1] + r0 * RES), self.floor_z, vertical)


def match(old, new, floor_z):
    """把 new 对到 old 上：返回修正 (dx, dy, dyaw)（先绕 new 的中心转，再平移）、中心，以及对上的比例。

    两边都是同一坐标系里的点，只差起步时定位的小误差，所以只在 ±0.3 m、±4° 里搜。
    """
    def walls(points):
        up = points[:, 2] - floor_z
        return points[(up > .15) & (up < 1.8), :2]
    old, new = walls(np.asarray(old, float)), walls(np.asarray(new, float))
    if len(old) < 200 or len(new) < 200:
        return (0., 0., 0.), (0., 0.), 0.
    rng = np.random.default_rng(1)
    new = new[rng.choice(len(new), min(len(new), 2500), replace=False)]
    middle = new.mean(0)
    best = 0., 0., 0.
    score = 0.
    for size, reach, turn, count in ((.06, .3, 4., 11), (.03, .06, .8, 9)):
        low = np.minimum(old.min(0), new.min(0)) - 1.
        shape = np.ceil((np.maximum(old.max(0), new.max(0)) + 1. - low) / size).astype(int)
        hit = np.zeros(shape, bool)
        hit[tuple(np.floor((old - low) / size).astype(int).T)] = True
        soft = hit.astype(np.float32)
        for dy, dx in OFFSETS:                  # 差一格算半分，搜索才有坡度
            soft = np.maximum(soft, .5 * np.roll(hit, (dy, dx), (0, 1)))
        shifts = np.linspace(-reach, reach, count)
        found = []
        for a in np.radians(np.linspace(-turn, turn, 17)):
            angle = best[2] + a
            c, s = math.cos(angle), math.sin(angle)
            turned = (new - middle) @ np.array([[c, s], [-s, c]]) + middle
            for dx in shifts:
                for dy in shifts:
                    move = best[0] + dx, best[1] + dy
                    cell = np.floor((turned + move - low) / size).astype(int)
                    ok = ((cell >= 0) & (cell < shape)).all(1)
                    # 分数相同时取改动小的
                    found.append((float(soft[tuple(cell[ok].T)].sum()) / len(new) - .02 * (abs(dx) + abs(dy) + abs(a)), *move, angle))
        score, *best = max(found)
    return tuple(best), tuple(middle), score


def corrected(pose, fix, middle):
    """把 match 的修正用到一个位姿上。"""
    c, s = math.cos(fix[2]), math.sin(fix[2])
    x, y = pose[0] - middle[0], pose[1] - middle[1]
    return middle[0] + c * x - s * y + fix[0], middle[1] + s * x + c * y + fix[1], wrap(pose[2] + fix[2])


class Rooms:
    """把平面图在门的位置切开。编号跟着每个房间里最宽敞的一点走，地图长大后不变。

    data 里的 rooms、doors 会存进场景：房间 id、name、x、y、area、explored；门 id、x、y、yaw（从 rooms[0] 指向 rooms[1]）、
    width、rooms、image。
    """

    def __init__(self, data):
        self.rooms, self.doors = data.setdefault("rooms", []), data.setdefault("doors", [])
        self.labels = None

    def index(self, x, y):
        return math.floor(y / CELL + 1e-6) - self.r0, math.floor(x / CELL + 1e-6) - self.c0

    def center(self, r, c):
        return (c + self.c0 + .5) * CELL, (r + self.r0 + .5) * CELL

    def at(self, x, y, reach=3):
        """这一点所在房间的编号。落在障碍上时看近旁几格。"""
        if self.labels is None:
            return None
        r, c = self.index(x, y)
        best = None
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                if 0 <= r + dy < self.labels.shape[0] and 0 <= c + dx < self.labels.shape[1]:
                    key = self.names.get(int(self.labels[r + dy, c + dx]))
                    if key and (best is None or dy * dy + dx * dx < best[0]):
                        best = dy * dy + dx * dx, key
        return best[1] if best else None

    def seen_from(self, start, end):
        """从 start 看向 end，视线撞墙或到达之前最后经过的房间。物体归哪间靠它，不会被薄墙另一侧抢走。"""
        far = math.dist(start[:2], end[:2])
        last = None
        for k in np.arange(0., 1.0001, .05 / max(far, .05)):
            r, c = self.index(start[0] + (end[0] - start[0]) * k, start[1] + (end[1] - start[1]) * k)
            if not (0 <= r < self.labels.shape[0] and 0 <= c < self.labels.shape[1]):
                break
            if self.solid[r, c] and k * far > .3:
                break
            last = self.names.get(int(self.labels[r, c])) or last
        return last

    def get(self, key):
        return next((r for r in self.rooms if r["id"] == key), None)

    def update(self, floor):
        k = max(1, round(CELL / floor.res))
        self.c0, self.r0 = (math.floor(v / CELL + 1e-6) for v in floor.origin)
        left, top = (round((floor.origin[i] - v * CELL) / floor.res) for i, v in ((0, self.c0), (1, self.r0)))
        def coarse(values):
            h, w = values.shape
            cells = np.pad(values, ((top, -(h+top) % k), (left, -(w+left) % k)))
            return cells.reshape(cells.shape[0] // k, k, cells.shape[1] // k, k).max((1, 3))
        cells = coarse(floor.cells)
        self.vertical = coarse(floor.vertical)
        self.cells, self.solid = cells, cells == WALL
        inside = (cells > 0) & ~self.solid
        wide = self.wide = clearance(self.solid, 12)
        # 双开门的中心有时比走廊还宽，单靠净空会把两间连在一起。
        # 仅在连续长墙的缺口处降低分区优先级，不往通行地图写障碍。
        priority = wide.copy()
        self.openings = []
        for wall, rank, normal in ((self.vertical, priority, (1, 0)), (self.vertical.T, priority.T, (0, 1))):
            for r in np.flatnonzero(wall.sum(axis=1) >= 12):
                ends = np.flatnonzero(wall[r])
                gaps = np.diff(ends)
                for i in np.flatnonzero((gaps >= 4) & (gaps <= 16)):
                    lo, hi = ends[i:i+2]
                    if (lo >= 5 and hi + 5 < wall.shape[1] and wall[r, lo-5:lo+1].all()
                            and wall[r, hi:hi+6].all()):
                        if not ((lo >= 9 and wall[r, lo-9:lo+1].sum() >= 9) or
                                (hi + 9 < wall.shape[1] and wall[r, hi:hi+10].sum() >= 9)):
                            continue
                        middle = (lo + hi) / 2
                        self.openings.append(((r, middle) if normal[0] else (middle, r), normal))
                        if gaps[i] >= 11:
                            # 两侧支墙碰巧对齐的等宽走廊没有门槛。宽门至少一边要变宽。
                            width = wide if normal[0] else wide.T
                            mid = int(middle)
                            section = width[max(0, r-10):r+11, mid]
                            if section.max() < width[r, mid] + .1:
                                continue
                            rank[r, lo+1:hi] = 0.
        labels, count = components(inside & (priority > DOOR), 30)
        borders = grow(labels, inside, priority)
        area = np.bincount(labels.ravel(), minlength=count + 1) * CELL * CELL
        parent = list(range(count + 1))

        def root(a):
            while parent[a] != a:
                a = parent[a]
            return a
        doors = []
        for (a, b), spots in borders.items():
            for group in clusters(spots):
                door = self.doorway(group, wide, labels, a, b, min(area[a], area[b]))
                if door:
                    doors.append((a, b, door))
                else:                               # 桌子和墙之间的窄缝不是门，两边是同一间
                    parent[root(max(a, b))] = root(min(a, b))
        table = np.array([root(i) for i in range(count + 1)])
        self.labels = table[labels]
        area = np.bincount(self.labels.ravel(), minlength=count + 1) * CELL * CELL
        # 分房仍按墙计算。选中心要在已知空地里找净空，不能让伸到未知区的
        # 单条射线仅因两旁没有墙，和房间腹地同得 1.2 m 满分。
        self.name(area, clearance(np.pad(cells != FREE, 1, constant_values=True), 12)[1:-1, 1:-1])
        self.match_doors([(table[a], table[b], d) for a, b, d in doors])
        self.anchor_entries()
        return self

    def anchor_entries(self):
        """隔着两道门看见的空地会暂时连成一片。未进入的房间先在入口内侧认领编号。"""
        for door in self.doors:
            for i, key in enumerate(door["rooms"]):
                room, before = self.get(key), self.get(door["rooms"][1-i])
                if not room or room.get("explored") or room.get("partial") or not before or not before.get("explored"):
                    continue
                yaw = door["yaw"] + (math.pi if i == 0 else 0.)
                x, y = door["x"] + .9 * math.cos(yaw), door["y"] + .9 * math.sin(yaw)
                if self.at(x, y, reach=0) == key and self.cells[self.index(x, y)] == FREE:
                    room.update(x=round(x, 2), y=round(y, 2))

    def doorway(self, group, wide, labels, a, b, smaller):
        """门两端应接着成排的墙。墙角的门有一端接的是垂直的墙。"""
        r, c = max(group, key=lambda p: wide[p])
        rows, cols = np.nonzero(self.solid[max(0, r - 8):r + 9, max(0, c - 8):c + 9])
        if not len(rows):
            return None
        delta = np.stack([rows + max(0, r - 8) - r, cols + max(0, c - 8) - c], 1).astype(float)
        far = np.hypot(*delta.T)
        one = delta[np.argmin(far)]
        other = np.where(delta @ one < -.5 * far * np.hypot(*one), far, np.inf)
        if not np.isfinite(other).any():
            return None
        two = delta[np.argmin(other)]
        along = (one - two) / np.hypot(*(one - two))
        side = np.array([-along[1], along[0]])

        def runs(end, way, steps=5):               # 沿墙仍是立面，容许缺一格
            hits = 0
            for step in range(1, steps+1):
                for off in (-1, 0, 1):
                    p = np.rint([r, c] + end + way * step + side * off).astype(int)
                    if (p >= 0).all() and (p < self.vertical.shape).all() and self.vertical[tuple(p)]:
                        hits += 1
                        break
            return hits >= steps-1
        first, second = runs(one, along), runs(two, -along)
        short = two if first else one
        corner = first != second and smaller > 4. and (runs(short, side) or runs(short, -side))
        middle = np.array([r, c]) + (one + two) / 2
        # 对齐的椅背、花盆也会在两边各占半米。至少有一侧应连着更长的墙。
        straight = first and second and (runs(one, along, 9) or runs(two, -along, 9))
        if not (straight or corner):
            # 门扇斜着开时，最窄处两端并不共线。用后面的长墙确认门洞和朝向，
            # 仍用两扇门之间的实际间隙判断能不能过。
            gap, axis = min(((math.dist(middle, p), n) for p, n in self.openings), default=(math.inf, None))
            if gap > 4 or abs(np.dot(side, axis)) < .55:
                return None
            side = np.array(axis)
        # 法线朝向 b 那一侧
        votes = 0
        for step in range(2, 9):
            for sign in (1, -1):
                p = np.rint(middle + side * step * sign).astype(int)
                if (p >= 0).all() and (p < labels.shape).all():
                    votes += sign * (int(labels[tuple(p)] == b) - int(labels[tuple(p)] == a))
        if not votes:
            return None
        normal = side * (1 if votes > 0 else -1)
        x, y = self.center(*middle)
        return dict(x=round(float(x), 2), y=round(float(y), 2), yaw=round(math.atan2(normal[0], normal[1]), 3),
                    width=round(float(np.hypot(*(one - two))) * CELL - CELL, 2))

    def name(self, area, wide):
        self.names = {}
        for room in self.rooms:                     # 先按旧锚点认领
            r, c = self.index(room["x"], room["y"])
            if 0 <= r < self.labels.shape[0] and 0 <= c < self.labels.shape[1]:
                label = int(self.labels[r, c])
                if label:
                    self.names.setdefault(label, room["id"])
        self.rooms[:] = [r for r in self.rooms if r["id"] in self.names.values() or r.get("name") or r.get("explored")]
        used = [int(r["id"][1:]) for r in self.rooms]
        for label in np.argsort(-area):
            label = int(label)
            if not label or area[label] < 1.5:
                continue
            if label not in self.names:
                key = max(used, default=0) + 1
                used.append(key)
                self.names[label] = "r%d" % key
                self.rooms.append(dict(id="r%d" % key, name=None, explored=False))
            room = self.get(self.names[label])
            spot = np.unravel_index(np.argmax(np.where(self.labels == label, wide, -1)), wide.shape)
            old = self.index(room["x"], room["y"]) if "x" in room else None
            if old is None or wide[old] < wide[spot] - .2:
                room["x"], room["y"] = (round(float(v), 2) for v in self.center(*spot))
            room["area"] = round(float(area[label]), 1)

    def match_doors(self, found):
        old, self.doors[:] = list(self.doors), []
        used = [int(d["id"][1:]) for d in old]
        for a, b, door in found:
            pair = [self.names.get(int(a)), self.names.get(int(b))]
            if None in pair or pair[0] == pair[1]:
                continue
            same = next((d for d in old if math.dist((d["x"], d["y"]), (door["x"], door["y"])) < .6), None)
            if same:
                old.remove(same)
                if abs(wrap(same["yaw"] - door["yaw"])) > math.pi / 2:
                    pair.reverse()
                    door["yaw"] = round(wrap(door["yaw"] + math.pi), 3)
                self.doors.append({**same, **door, "rooms": pair})
            else:
                used.append(max(used, default=0) + 1)
                self.doors.append(dict(door, id="d%d" % used[-1], rooms=pair, image=None))
        # 暂时没扫到的门仍保留照片，但两侧必须仍是有效房间。草图的临时分区
        # 合并后若继续引用旧编号，会把家具之间的缝重新当作去另一间房的门。
        live = {r["id"] for r in self.rooms}
        self.doors += [d for d in old if d.get("image") and all(key in live for key in d["rooms"])]


def clearance(solid, reach):
    """每格离最近的墙多远（米），超过 reach 格按 reach 算。"""
    out = np.full(solid.shape, reach * CELL)
    pad = np.pad(solid, reach)
    h, w = solid.shape
    ring = sorted((math.hypot(dy, dx), dy, dx) for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)
                  if math.hypot(dy, dx) < reach)
    for far, dy, dx in reversed(ring):
        out[pad[reach + dy:reach + dy + h, reach + dx:reach + dx + w]] = far * CELL
    return out


def components(mask, least):
    """8 连通分块，丢掉不足 least 格的。"""
    labels, count = np.zeros(mask.shape, int), 0
    for start in zip(*np.nonzero(mask)):
        if labels[start]:
            continue
        count += 1
        labels[start] = count
        queue, members = deque([start]), [start]
        while queue:
            r, c = queue.popleft()
            for dy, dx in OFFSETS:
                p = r + dy, c + dx
                if 0 <= p[0] < mask.shape[0] and 0 <= p[1] < mask.shape[1] and mask[p] and not labels[p]:
                    labels[p] = count
                    queue.append(p)
                    members.append(p)
        if len(members) < least:
            for p in members:
                labels[p] = -1
            count -= 1
    labels[labels < 0] = 0
    return labels, count


def grow(labels, inside, wide):
    """从宽敞处往窄处长，相遇的地方就是最窄处。返回每两块的交界格。"""
    heap = [(-wide[p], *p) for p in zip(*np.nonzero(labels))]
    heapq.heapify(heap)
    borders = {}
    while heap:
        _, r, c = heapq.heappop(heap)
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            p = r + dy, c + dx
            if not (0 <= p[0] < inside.shape[0] and 0 <= p[1] < inside.shape[1] and inside[p]):
                continue
            if not labels[p]:
                labels[p] = labels[r, c]
                heapq.heappush(heap, (-wide[p], *p))
            elif labels[p] != labels[r, c]:
                borders.setdefault((min(labels[p], labels[r, c]), max(labels[p], labels[r, c])), set()).add((r, c))
    return borders


def clusters(spots):
    """相邻的交界格归成一处。"""
    spots, out = set(spots), []
    while spots:
        queue, group = [spots.pop()], []
        while queue:
            r, c = queue.pop()
            group.append((r, c))
            for p in [(r + dy, c + dx) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)]:
                if p in spots:
                    spots.remove(p)
                    queue.append(p)
        out.append(group)
    return out

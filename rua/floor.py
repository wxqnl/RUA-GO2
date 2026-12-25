"""平面图：解码狗上生成的占据栅格，并替目标物挑选能站、能看见它的位置。

驱动负责路径规划，这里提出候选点并复核审批路径。
"""
import base64
import math
import zlib

import numpy as np

UNKNOWN, FREE, LOW, WALL = 0, 1, 2, 3
CLEARANCE = 0.40      # 狗上规划半径 0.30 m，再留一格余量


class Floor:
    def __init__(self, packet):
        self.packet = packet
        self.res = packet["resolution"]
        self.origin = packet["origin"]
        self.floor_z = packet.get("floor_z") or 0.
        raw = zlib.decompress(base64.b64decode(packet["cells"]), -15)
        self.cells = np.frombuffer(raw, np.uint8).reshape(packet["height"], packet["width"])
        # 老地图只有障碍等级。新地图另存可用于判门的立面，绝不影响避障。
        self.vertical = self.cells == WALL
        if packet.get("vertical"):
            bits = np.frombuffer(zlib.decompress(base64.b64decode(packet["vertical"])), np.uint8)
            self.vertical &= np.unpackbits(bits, count=self.cells.size).reshape(self.cells.shape).astype(bool)
        self.safe = self.open_cells(CLEARANCE)

    @classmethod
    def of(cls, cells, res, origin, floor_z, vertical=None):
        """由数组直接生成，格式和狗上的平面图一样。"""
        pack = zlib.compressobj(6, zlib.DEFLATED, -15)
        raw = pack.compress(np.ascontiguousarray(cells, np.uint8).tobytes()) + pack.flush()
        packet = dict(resolution=res, origin=[float(v) for v in origin], width=cells.shape[1], height=cells.shape[0],
                      floor_z=float(floor_z), encoding="deflate", cells=base64.b64encode(raw).decode(), walls=[])
        if vertical is not None:
            packet["vertical"] = base64.b64encode(zlib.compress(np.packbits(vertical))).decode()
        return cls(packet)

    def fresh(self, points, apart=.15):
        """points 里离已知障碍都超过 apart 的那些，也就是地图上没有的东西。"""
        points = np.asarray(points, float).reshape(-1, 2)
        n = math.ceil(apart / self.res)
        rows, cols = (np.floor((points[:, k] - self.origin[k]) / self.res).astype(int) + n for k in (1, 0))
        solid = np.pad(self.cells >= LOW, 2 * n)
        rows, cols = rows + n, cols + n
        keep = (rows >= n) & (cols >= n) & (rows < solid.shape[0] - n) & (cols < solid.shape[1] - n)
        near = np.zeros(len(points), bool)
        for dy in range(-n, n + 1):
            for dx in range(-n, n + 1):
                near[keep] |= solid[rows[keep] + dy, cols[keep] + dx]
        return points[keep & ~near]

    def blocked_by(self, points):
        """临时多出一些障碍的平面图。"""
        cells = self.cells.copy()
        for x, y in points:
            r, c = self.index(x, y)
            if 0 <= r < cells.shape[0] and 0 <= c < cells.shape[1]:
                cells[r, c] = WALL
        return Floor.of(cells, self.res, self.origin, self.floor_z, self.vertical)

    def open_cells(self, radius):
        """离任何障碍或未知区域都至少 radius 的空地。"""
        bad = self.cells != FREE
        n = math.ceil(radius / self.res)
        padded = np.pad(bad, n, constant_values=True)
        out = np.zeros_like(bad)
        h, w = bad.shape
        for dy in range(-n, n + 1):
            for dx in range(-n, n + 1):
                if dx * dx + dy * dy <= (radius / self.res) ** 2:
                    out |= padded[n + dy:n + dy + h, n + dx:n + dx + w]
        return ~out

    def index(self, x, y):
        return math.floor((y - self.origin[1]) / self.res), math.floor((x - self.origin[0]) / self.res)

    def center(self, row, col):
        return self.origin[0] + (col + .5) * self.res, self.origin[1] + (row + .5) * self.res

    def value(self, x, y):
        r, c = self.index(x, y)
        if 0 <= r < self.cells.shape[0] and 0 <= c < self.cells.shape[1]:
            return int(self.cells[r, c])
        return UNKNOWN

    def blind_spot(self, x, y, start, trail):
        """雷达只在图内的起点附近或实测轨迹旁允许缺少地面回波。"""
        row, col = self.index(x, y)
        if not (0 <= row < self.cells.shape[0] and 0 <= col < self.cells.shape[1]):
            return False
        return (math.dist((x, y), start) <= .6 or
                any(math.dist((x, y), p) <= .25 for p in trail))

    def clear_path(self, path, trail=()):
        """沿栅格边界切分，短暂擦过障碍格的斜线也要检查。"""
        if len(path) < 2:
            return False
        for a, b in zip(path, path[1:]):
            cuts = {0., 1.}
            for axis in (0, 1):
                lo, hi = sorted((a[axis], b[axis]))
                origin = self.origin[axis]
                first = math.floor((lo - origin) / self.res) + 1
                for k in range(first, math.ceil((hi - origin) / self.res)):
                    cuts.add((origin + k * self.res - a[axis]) / (b[axis] - a[axis]))
            cuts = sorted(cuts)
            midpoints = [(u + v) / 2 for u, v in zip(cuts, cuts[1:])]
            for t in cuts + midpoints:
                x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
                value = self.value(x, y)
                if value != FREE and not (value == UNKNOWN and self.blind_spot(x, y, path[0], trail)):
                    return False
        return True

    def support(self, points, z):
        """已量到顶面低于物体的格子，只用来区分桌面和遮挡墙，不改通行图。"""
        high = np.full(self.cells.shape, -np.inf)
        cols, rows = np.floor((points[:, :2] - self.origin) / self.res).astype(int).T
        inside = (rows >= 0) & (cols >= 0) & (rows < high.shape[0]) & (cols < high.shape[1])
        np.maximum.at(high, (rows[inside], cols[inside]), points[inside, 2])
        return (high > self.floor_z + .15) & (high < z - .08)

    def sees(self, a, b, ignore=0.7, support=None):
        """a 到 b 的视线是否不穿墙。目标附近 ignore 米内不算，因为它常放在桌上或靠墙。"""
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        steps = max(1, int((length - ignore) / (self.res * .7)))
        for i in range(steps):
            k = i * self.res * .7 / max(length, 1e-6)
            if k * length >= length - ignore:
                break
            x, y = a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k
            value = self.value(x, y)
            if value == WALL and support is not None and length * (1-k) <= 1.1 and support[self.index(x, y)]:
                continue
            if value in (WALL, UNKNOWN):
                return False
        return True

    def clearance(self, x, y, radius=CLEARANCE):
        """连续坐标到障碍格边缘的距离也必须够，未知格和图外都按障碍处理。"""
        col, row = (x-self.origin[0])/self.res, (y-self.origin[1])/self.res
        h, w = self.cells.shape
        r = radius / self.res
        if min(row, col, h-row, w-col) < r:
            return False
        left, top = math.floor(col-r), math.floor(row-r)
        ys, xs = np.nonzero(self.cells[top:math.ceil(row+r), left:math.ceil(col+r)] != FREE)
        dx = np.maximum(0., abs(xs + left + .5 - col) - .5)
        dy = np.maximum(0., abs(ys + top + .5 - row) - .5)
        return bool(np.all(dx*dx + dy*dy >= r*r))

    def standing(self, target, near, far, prefer, start=None, limit=6, support=None, refine=False, anchor=None):
        """在目标周围 [near, far] 米内挑候选站位，按离 prefer 的偏差和离狗的远近排序，彼此拉开 0.3 m。

        目标自己可以落在未知格里：桌面中间、屏幕背后常常没有雷达回波。能不能去只看站位和视线。
        """
        rows, cols = np.nonzero(self.safe)
        if not len(rows):
            return []
        xs = self.origin[0] + (cols + .5) * self.res
        ys = self.origin[1] + (rows + .5) * self.res
        if refine:
            # 可到达的圆弧可能只穿过安全格的一角。在安全格内细分，逐点核验实际净距。
            nearby = np.hypot(xs-target[0], ys-target[1]) <= far + self.res
            offsets = np.arange(-1, 2) * (.48 * self.res)
            xs = (xs[nearby, None] + np.repeat(offsets, 3)).ravel()
            ys = (ys[nearby, None] + np.tile(offsets, 3)).ravel()
        gap = np.hypot(xs - target[0], ys - target[1])
        keep = np.flatnonzero((gap >= near) & (gap <= far))
        cost = np.abs(gap[keep] - prefer)
        if anchor is not None:
            cost = np.maximum(cost, np.abs(np.hypot(xs[keep]-anchor[0], ys[keep]-anchor[1])-prefer))
        if start is not None:
            cost = cost + (.01 if refine else .08) * np.hypot(xs[keep] - start[0], ys[keep] - start[1])
        chosen = []
        for i in keep[np.argsort(cost)]:
            spot = (float(xs[i]), float(ys[i]))
            if any(math.hypot(spot[0] - c[0], spot[1] - c[1]) < .3 for c in chosen):
                continue
            if self.sees(spot, target, support=support) and (not refine or self.clearance(*spot)):
                chosen.append(spot)
                if len(chosen) >= limit:
                    break
        return chosen

    def nearest_open(self, x, y, reach=0.8):
        """把一个地点挪到最近的可站位置，超出 reach 返回 None。"""
        rows, cols = np.nonzero(self.safe)
        if not len(rows):
            return None
        xs = self.origin[0] + (cols + .5) * self.res
        ys = self.origin[1] + (rows + .5) * self.res
        gap = np.hypot(xs - x, ys - y)
        i = int(np.argmin(gap))
        return (float(xs[i]), float(ys[i])) if gap[i] <= reach else None

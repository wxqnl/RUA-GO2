"""原厂存下的 PCD → 平面图和绕开障碍的航点。

原厂导航 1102 只走直线、遇障停下，也看不见矮障碍，所以绕行要靠这里在平面图上规划。
平面图和 A* 直接用 src/ 里现有的实现。
"""
import heapq
import math
import sys

import numpy as np

from ..config import ROOT
from ..floor import FREE, LOW, UNKNOWN, WALL, Floor
from . import driver

if str(ROOT / "src") not in sys.path:
    sys.path.append(str(ROOT / "src"))
import field_floorplan          # noqa: E402
import field_maps               # noqa: E402
import field_planner            # noqa: E402
from navigation import CommandError   # noqa: E402

SLIM = .27  # 保持原有栅格规划余量；窄处模式另检查双侧净宽
REACH = 2.4                     # 窄口最长这么多。里面不能转身，太长了不走
LEG = 6.0                       # 每段直线的最大长度，给原厂 10 m 的限制留余量
# 过道：直着走时中线到障碍格边至少 SQUEEZE，要拐大弯、掉头或停下的地方至少 SWING。狗宽 31 厘米，转身扫过半径 39 厘米，
# 障碍格每侧平均比实物胖 2.5 厘米以上，所以实物净宽约 50 厘米的过道就能走。
SQUEEZE, SWING, ROOMY = .21, .36, .45
AT_EASE = .33                   # 一段路两侧都不到这么宽时算窄，由驱动贴着中线慢慢走
RES = field_planner.RES


def read_pcd(path, limit=300_000):
    try:
        points = driver.read_pcd(path)
    except driver.Refused:                                   # 别的编码走通用的读法，慢一些
        records = field_maps.pcd_points(path)
        next(records)
        points = np.array(list(records), np.float32).reshape(-1, 3)
    if len(points) > limit:     # 平面图的打点部分是纯 Python 实现，点太多会很慢
        keep = np.unique(np.floor(points / .04).astype(np.int32), axis=0, return_index=True)[1]
        points = points[np.sort(keep)]
    return points


def floorplan(points, rays, floor_z=None):
    """障碍和地面由 src/ 里的实现打点；射线数量大，用 numpy 清出走过光的空地，规则相同：遇到障碍就停。

    不给 floor_z 时由 src/ 按每块地的最低点估计。雷达在亮地面上有打到地面以下的虚点，那样会估低十几厘米，
    真地面就全成了矮障碍，所以知道地面高度时一定要给。
    """
    listed = points.tolist()
    packet = field_floorplan.build(lambda: listed, lambda: iter(()), floor_z)
    if not len(rays):
        return packet
    floor = Floor(packet)
    cells = floor.cells.copy()
    rays = np.asarray(rays, float)
    rays = rays[(rays[:, 4] - floor.floor_z > -.1) & (rays[:, 4] - floor.floor_z < 2.)]
    a, b = (np.floor((rays[:, k:k + 2] - floor.origin) / floor.res).astype(int) for k in (0, 2))
    size = cells.shape[::-1]
    keep = ((a >= 0) & (a < size) & (b >= 0) & (b < size)).all(1)
    a, b = a[keep], b[keep]
    keep = cells[b[:, 1], b[:, 0]] > 0                       # 落点也要在存下的点云上
    pairs = np.unique(np.concatenate([a[keep], b[keep]], 1), axis=0)
    a, step = pairs[:, :2], pairs[:, 2:] - pairs[:, :2]
    count = np.abs(step).max(1)
    solid = cells >= LOW
    for k in range(int(count.max(initial=0))):
        alive = count > k
        a, step, count = a[alive], step[alive], count[alive]
        x, y = np.rint(a + step * (k / count)[:, None]).astype(int).T
        go = ~solid[y, x]
        a, step, count = a[go], step[go], count[go]
        cells[y[go], x[go]] = FREE
    return Floor.of(cells, floor.res, floor.origin, floor.floor_z).packet


def disc(radius):
    n = math.ceil(radius / RES)
    return [(i, j) for i in range(-n, n + 1) for j in range(-n, n + 1) if math.hypot(i, j) * RES <= radius]


def grid(floor, trail):
    """可走的 10 cm 格子。狗走过的地方就算没扫到地面也算已知。"""
    rows, cols = np.nonzero(floor.cells != UNKNOWN)
    values = floor.cells[rows, cols]
    xs = np.floor((floor.origin[0] + (cols + .5) * floor.res) / RES).astype(int)
    ys = np.floor((floor.origin[1] + (rows + .5) * floor.res) / RES).astype(int)
    solid = (values == LOW) | (values == WALL)
    obstacles = set(zip(xs[solid].tolist(), ys[solid].tolist()))
    known = set(zip(xs[values == FREE].tolist(), ys[values == FREE].tolist())) - obstacles
    for x, y in trail:
        cx, cy = field_planner.cell((x, y))
        known.update((cx + i, cy + j) for i, j in disc(.25))
    known -= obstacles
    blocked = {(x + i, y + j) for x, y in obstacles for i, j in disc(field_planner.RADIUS + RES * .71)}
    near = disc(.15)
    walk = {c for c in known - blocked if all((c[0] + i, c[1] + j) in known for i, j in near)}
    return walk, blocked


def areas(walk):
    """可走格分成一块块互相连通的空地，大的在前。"""
    left, out = set(walk), []
    while left:
        todo = [left.pop()]
        for x, y in todo:
            for step in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                near = x + step[0], y + step[1]
                if near in left:
                    left.remove(near)
                    todo.append(near)
        out.append(todo)
    return sorted(out, key=len, reverse=True)


def gates(floor, walk, least=4):
    """空地之间能直着穿过去的窄口：(一头的格子, 另一头的格子, 长度)。两头都够宽，转身只在两头。"""
    parts = [p for p in areas(walk) if len(p) >= least][:12]
    if len(parts) < 2:
        return []
    solid = floor.cells >= LOW
    n = math.ceil(SLIM / floor.res)
    pad, tight = np.pad(solid, n), np.zeros_like(solid)
    h, w = solid.shape
    for dy in range(-n, n + 1):
        for dx in range(-n, n + 1):
            if math.hypot(dx, dy) * floor.res <= SLIM:
                tight |= pad[n + dy:n + dy + h, n + dx:n + dx + w]
    fits = (floor.cells == FREE) & ~tight
    rims = [np.array([c for c in p if any((c[0] + i, c[1] + j) not in walk for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1)))]) for p in parts]
    out = []
    for i, a in enumerate(rims):
        for b in rims[i + 1:]:
            far = np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1)) * RES
            pairs = np.argwhere(far <= REACH)
            pairs = pairs[np.argsort(far[pairs[:, 0], pairs[:, 1]], kind="stable")][:3000]
            if not len(pairs):
                continue
            start, end = (a[pairs[:, 0]] + .5) * RES, (b[pairs[:, 1]] + .5) * RES
            spots = start[:, None] + (end - start)[:, None] * np.linspace(0, 1, 2 * math.ceil(REACH / floor.res))[None, :, None]
            cell = np.floor((spots - np.array(floor.origin[:2])) / floor.res).astype(int)
            inside = ((cell >= 0) & (cell < (w, h))).all(2)
            cell = np.where(inside[..., None], cell, 0)
            good = np.flatnonzero((inside & fits[cell[..., 1], cell[..., 0]]).all(1))
            if len(good):
                k = pairs[good[0]]
                out.append((tuple(map(int, a[k[0]])), tuple(map(int, b[k[1]])), float(far[k[0], k[1]])))
    return out


def through(floor, walk, start, goal):
    """从 start 所在的空地到 goal 所在的空地，依次要穿过的窄口 [(进, 出), …]。本来就连着或过不去都返回空。"""
    label = {c: k for k, part in enumerate(areas(walk)) for c in part}
    if start not in label or goal not in label or label[start] == label[goal]:
        return []
    links = gates(floor, walk)
    best, todo = {start: (0., None)}, [(0., start)]
    while todo:
        cost, at = heapq.heappop(todo)
        if cost > best[at][0]:
            continue
        for a, b, long in links:
            for a, b in ((a, b), (b, a)):
                new = cost + math.dist(at, a) * RES + long
                if label[a] == label[at] and new < best.get(b, (math.inf,))[0]:
                    best[b] = new, (at, a)
                    heapq.heappush(todo, (new, b))
    ends = [c for c in best if label[c] == label[goal]]
    if not ends:
        return []
    at, steps = min(ends, key=lambda c: best[c][0] + math.dist(c, goal) * RES), []
    while best[at][1]:
        before, a = best[at][1]
        steps.append((a, at))
        at = before
    return steps[::-1]


def way_out(floor, walk, start):
    """狗正贴着桌子或站在没扫到的地方时，挪到最近的可走格。这一小段不能穿过障碍，也不能比现在更贴近障碍。"""
    rows, cols = np.nonzero((floor.cells == LOW) | (floor.cells == WALL))
    solid = np.array(floor.origin[:2]) + (np.stack([cols, rows], 1) + .5) * floor.res
    solid = solid[np.hypot(*(solid - start).T) < 1.2]

    def room(points):
        return np.hypot(*(points[:, None] - solid[None]).transpose(2, 0, 1)).min() if len(solid) else math.inf
    start = np.array(start, float)
    enough = min(room(start[None]), field_planner.RADIUS) - .03
    for far, c in sorted((math.dist(field_planner.center(c), start), c) for c in walk
                         if math.dist(field_planner.center(c), start) < .6):
        end = np.array(field_planner.center(c))
        if room(start + (end - start) * np.linspace(0, 1, 2 + int(far / .03))[:, None]) >= enough:
            return end.tolist()
    raise CommandError("狗周围没有已知的可通行路径")


def segment(floor, walk, blocked, start, goal):
    begin = list(start)
    if field_planner.cell(start) not in walk:
        begin = way_out(floor, walk, start)
    path, at = [], begin
    for a, b in through(floor, walk, field_planner.cell(begin), field_planner.cell(goal)):    # 窄口两头都是转得开身的地方
        path += field_planner.plan((walk, blocked), at, field_planner.center(a))["path"]
        at = field_planner.center(b)
    path += field_planner.plan((walk, blocked), at, goal)["path"]
    path = path[:1] + [p for before, p in zip(path, path[1:]) if math.dist(before, p) > 1e-6 or len(path) == 2]
    if begin != list(start):
        path = [list(start)] + path
    merged = [path[0], path[1]]
    for p in path[2:]:                             # 规划器每 2.5 m 插一个点，同一直线上的合并，少停几次
        a, b = merged[-2], merged[-1]
        turn = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        forward = (b[0]-a[0])*(p[0]-b[0]) + (b[1]-a[1])*(p[1]-b[1])
        if forward >= 0 and abs(turn) < 1e-6 * max(1., math.dist(a, p)) and math.dist(a, p) <= LEG:
            merged[-1] = p
        else:
            merged.append(p)
    return merged


def crossings(path, doors):
    """找实际穿越门洞的线段。法线正负由行进方向决定，不能用房间中心连线代替。"""
    found = []
    for d in doors:
        if not d.get("width") or "yaw" not in d:
            continue
        normal = np.array([math.cos(d["yaw"]), math.sin(d["yaw"])])
        center = np.array([d["x"], d["y"]])
        side = np.array([-normal[1], normal[0]])
        points = np.asarray(path) - center
        along, across = points @ normal, points @ side
        for i, (a, b) in enumerate(zip(along, along[1:])):
            if a*b > 0 or abs(b-a) < 1e-6:
                continue
            slope = (across[i+1]-across[i])/(b-a)
            offset = abs(across[i] - a*slope)
            if offset > d["width"]/2 + .05:
                continue
            if d["width"] < driver.MIN_PASS:
                raise CommandError("门 %s 太窄，无法安全通过" % d["id"])
            # 宽敞、斜穿时两侧也有余量的通道保留原路线。
            if d["width"] < driver.NARROW or d["width"]/2-offset < .38 + .5*abs(slope):
                found.append((i-a/(b-a), d, center, normal if b > a else -normal))
            break
    return sorted(found, key=lambda hit: hit[0])


def passages(floor, path, checks=()):
    """从两侧相对的障碍面找未标注的门和家具缝，不把单侧贴墙当作通道。"""
    checks = [dict(g) for g in checks]
    rows, cols = np.nonzero(floor.cells >= LOW)
    walls = (np.column_stack((cols, rows)) + .5) * floor.res + floor.origin[:2]
    for index, (a, b) in enumerate(zip(path, path[1:])):
        if any(g["index"] == index for g in checks):
            continue
        length = math.dist(a, b)
        if length < .12:
            continue
        axis = np.subtract(b, a) / length
        side = np.array([-axis[1], axis[0]])
        rel = walls - a
        along, across = rel @ axis, rel @ side
        edge = floor.res * np.abs(axis).sum() / 2
        near = (along >= 0) & (along <= length) & (np.abs(across) <= .8)
        if not near.any():
            continue
        # 每一小段看最近的左右障碍格边缘。开口必须有双侧实测，未知格不当作墙。
        size = max(.1, 2 * floor.res)
        bins = (along[near] / size).astype(int)
        offsets = across[near]
        distances = []
        for sign in (1, -1):
            values = np.full(int(length / size)+1, np.inf)
            keep = sign * offsets > 0
            np.minimum.at(values, bins[keep], sign * offsets[keep]-edge)
            distances.append(values)
        left, right = distances
        widths = left + right
        narrow = np.flatnonzero(widths < driver.NARROW)
        if not len(narrow):
            continue
        if widths[narrow].min() < driver.MIN_PASS - 1e-6:
            raise CommandError("通道净宽不足 %.2f 米" % driver.MIN_PASS)
        # 长直线包含多个口子时，由实时两侧回波连续修正横向位置。
        middle = float(np.median((left[narrow]-right[narrow]) / 2))
        start, end = narrow[0] * size, (narrow[-1]+1) * size
        center = a + axis * ((start+end)/2) + side * middle
        checks.append(dict(index=index, center=center.tolist(), yaw=math.atan2(*axis[::-1]),
                           width=float(widths[narrow].min()), half=(end-start)/2,
                           door="gap-%d" % index))
    # 对正区与出口在同一直道上时连续通过，避免原厂导航到门槛停一次、出门再停一次。
    checks.sort(key=lambda g: g["index"])
    for i, g in enumerate(checks):
        first = last = g["index"]
        axis = np.array([math.cos(g["yaw"]), math.sin(g["yaw"])])
        normal = np.array([-axis[1], axis[0]])

        def straight(p, sign):
            delta = np.subtract(p, g["center"])
            return 0 < sign * (delta @ axis) < 1.75 + g.get("half", .1) and abs(delta @ normal) < .22

        if first > 0 and (not i or checks[i-1]["last"] < first-1) and straight(path[first-1], -1):
            first -= 1
        if (last+2 < len(path) and (i+1 == len(checks) or checks[i+1]["index"] > last+1)
                and straight(path[last+2], 1)):
            last += 1
        g.update(first=first, last=last)
    return checks


def split_approaches(floor, path, checks):
    """长直线只在口子前后切到速度控制，远处起步转向、开阔地直行仍走原厂导航。"""
    result = [path[0]]
    offsets = {}
    by_leg = {g["index"]: g for g in checks}
    for i, (a, b) in enumerate(zip(path, path[1:])):
        gate = by_leg.get(i)
        offsets[i] = len(result)-1
        if gate and gate["first"] == i == gate["last"]:
            unit = np.subtract(b, a) / max(math.dist(a, b), 1e-9)
            before = float(np.subtract(gate["center"], a) @ unit)
            after = math.dist(a, b)-before
            half = gate.get("half", .1)
            if before > half+1.75:
                result.append((a + (before-half-1.)*unit).tolist())
                offsets[i] += 1
            if after > half+1.75:
                result.append((b - (after-half-1.)*unit).tolist())
        result.append(b)
    for gate in checks:
        for key in ("first", "index", "last"):
            gate[key] = offsets[gate[key]]
    # 两块可走区之间的栅格桥可能只比家具长半米。前后仍在同一直道上时，
    # 提前接管，避免 1102 带着横向误差驶到家具边才开始对正。
    for g in checks:
        i = g["index"]
        if "half" not in g:
            continue
        axis = np.array([math.cos(g["yaw"]), math.sin(g["yaw"])])
        for sign, j in ((-1, i), (1, i+1)):
            if (j+sign < 0 or j+sign >= len(result) or
                    (g["first"] != i if sign < 0 else g["last"] != i) or
                    any(h is not g and h["first"] <= j <= h["last"]+1 for h in checks)):
                continue
            delta = np.subtract(result[j], g["center"])
            leg = np.subtract(result[j+sign], result[j])
            shift = g["half"] + .95 - sign * (delta @ axis)
            available = sign * (leg @ axis)
            if .1 < shift < available-.15 and available > .96*np.linalg.norm(leg):
                point = result[j] + leg*(shift/available)
                if (abs((point - g["center"]) @ [-axis[1], axis[0]]) < .16 and
                        all(floor.clearance(*p, driver.half_width(driver.CRAWL, True))
                            for p in np.linspace(point, g["center"], 28))):
                    result[j] = point.tolist()
    return result


class Aisles:
    """5 厘米一格的净宽图。grid 那张 10 厘米的图处处留出原地转身的余量，八十多厘米宽的过道在里面就断了。"""

    def __init__(self, floor, trail=()):
        rows, cols = np.nonzero(floor.cells == FREE)
        pad, (h, w) = 16, floor.cells.shape
        self.res, self.floor = floor.res, floor
        self.r0, self.c0 = (max(0, int(v.min(initial=0)) - pad) for v in (rows, cols))
        cells = floor.cells[self.r0:int(rows.max(initial=0)) + pad + 1, self.c0:int(cols.max(initial=0)) + pad + 1]
        self.origin = floor.origin[0] + self.c0 * floor.res, floor.origin[1] + self.r0 * floor.res
        known = cells == FREE
        y, x = np.indices(cells.shape)
        x, y = self.origin[0] + (x + .5) * self.res, self.origin[1] + (y + .5) * self.res
        for p in trail:                                      # 狗走过的地方就算没扫到地面也算已知
            known |= (np.hypot(x - p[0], y - p[1]) <= .25) & (cells == UNKNOWN)
        self.solid = cells >= LOW
        self.room = self.gap(self.solid, ROOMY + .1)
        self.open = known & (self.room >= SQUEEZE) & (self.gap(~known & ~self.solid, .15) >= .10)

    def gap(self, mask, reach):
        """每格中心到 mask 里最近一格的边有多远，超过 reach 的按 reach 算。"""
        n = math.ceil(reach / self.res)
        out, wide = np.full(mask.shape, float(reach)), np.pad(mask, n)
        h, w = mask.shape
        for dy in range(-n, n + 1):
            for dx in range(-n, n + 1):
                far = math.hypot(max(0., abs(dy) - .5), max(0., abs(dx) - .5)) * self.res
                if far < reach:
                    hit = wide[n + dy:n + dy + h, n + dx:n + dx + w]
                    out[hit] = np.minimum(out[hit], far)
        return out

    def cell(self, p):
        return (math.floor((p[1] - self.origin[1]) / self.res + 1e-6), math.floor((p[0] - self.origin[0]) / self.res + 1e-6))

    def center(self, c):
        return [self.origin[0] + (c[1] + .5) * self.res, self.origin[1] + (c[0] + .5) * self.res]

    def inside(self, c):
        return 0 <= c[0] < self.open.shape[0] and 0 <= c[1] < self.open.shape[1]

    def least(self, a, b):
        """沿直线 a→b 最窄处的净宽。穿过不能走的格子返回 0。"""
        n = max(2, math.ceil(math.dist(a, b) / self.res * 2) + 1)
        at = np.linspace(a, b, n)
        r = np.floor((at[:, 1] - self.origin[1]) / self.res + 1e-6).astype(int)
        c = np.floor((at[:, 0] - self.origin[0]) / self.res + 1e-6).astype(int)
        if r.min() < 0 or c.min() < 0 or r.max() >= self.open.shape[0] or c.max() >= self.open.shape[1]:
            return 0.
        return float(self.room[r, c].min()) if self.open[r, c].all() else 0.

    def easy(self, path):
        """路上没有窄口。单侧擦过桌角不算窄，两侧都近、往哪边让都宽不起来才算。起步那一小段不看。"""
        for a, b in zip(path, path[1:]):
            for p in np.linspace(a, b, max(2, math.ceil(math.dist(a, b) / self.res) + 1)):
                r, c = self.cell(p)
                if math.dist(p, path[0]) < .4 or not self.inside((r, c)):
                    continue
                if self.room[r, c] < AT_EASE - .03 or self.room[max(0, r - 3):r + 4, max(0, c - 3):c + 4].max() < SWING:
                    return False
        return True

    def enter(self, start):
        """狗所在的格子，或就近能直着挪过去的一格。这一小段不能比现在更贴近障碍。"""
        c = self.cell(start)
        if self.inside(c) and self.open[c]:
            return c
        now = float(self.room[c]) if self.inside(c) else 0.
        rows, cols = np.nonzero(self.open)
        far = np.hypot(self.origin[0] + (cols + .5) * self.res - start[0], self.origin[1] + (rows + .5) * self.res - start[1])
        for k in np.argsort(far, kind="stable"):
            if far[k] > .6:
                break
            goal = int(rows[k]), int(cols[k])
            way = [self.cell(p) for p in np.linspace(start, self.center(goal), 2 + int(far[k] / .025))]
            if all(self.inside(q) and self.room[q] >= min(now, SQUEEZE) - .03 for q in way):
                return goal
        raise CommandError("狗周围没有已知的可通行路径")

    def spread(self, start, goal=None, extra=None):
        """从 start 往外走：每格的路程、折算后的代价和来处。窄处代价高，所以宽的路优先，过道里走正中。"""
        lack = np.clip((ROOMY - self.room) / ROOMY, 0., 1.)
        weight = 1. + 6. * lack * lack + (0. if extra is None else extra)
        best, far, back, heap = {start: 0.}, {start: 0.}, {}, [(0., start)]
        steps = [(i, j, math.hypot(i, j) * self.res) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
        done = set()
        while heap:
            cost, at = heapq.heappop(heap)
            if at in done:
                continue
            done.add(at)
            if at == goal:
                break
            for i, j, step in steps:
                near = at[0] + i, at[1] + j
                if near in done or not self.inside(near) or not self.open[near]:
                    continue
                new = cost + step * weight[near]
                if new < best.get(near, math.inf):
                    best[near], far[near], back[near] = new, far[at] + step, at
                    heapq.heappush(heap, (new, near))
        return best, far, back

    def reach(self, start):
        """走得到、而且能在那里转身的格子 → 路程。"""
        try:
            far = self.spread(self.enter(start))[1]
        except CommandError:
            return {}
        return {c: d for c, d in far.items() if self.room[c] >= SWING}

    def straight(self, cells, start, goal):
        """把一串格子拉成尽量少的直线段，直线不能比原来那一段更贴近障碍。"""
        points = [list(start), *(self.center(c) for c in cells[1:-1]), list(goal)]
        room = [float(self.room[c]) for c in cells]
        path, i = [points[0]], 0
        while i < len(points) - 1:
            j = i + 1
            for k in range(len(points) - 1, i + 1, -1):
                if (math.dist(points[i], points[k]) <= LEG
                        and self.least(points[i], points[k]) >= min(AT_EASE + .05, min(room[i:k + 1]) - .001)):
                    j = k
                    break
            path.append(points[j])
            i = j
        for k in range(len(path) - 2, 0, -1):                # 十几厘米的碎段只会让狗多转两次身
            if (min(math.dist(path[k - 1], path[k]), math.dist(path[k], path[k + 1])) < .25
                    and self.least(path[k - 1], path[k + 1]) >= min(AT_EASE, min(room) - .03)
                    and math.dist(path[k - 1], path[k + 1]) <= LEG):
                del path[k]
        return path

    def cramped(self, path):
        """第一个转不过去的拐点。拐得越大，头尾甩出去越多。"""
        for a, b, c in zip(path, path[1:], path[2:]):
            turn = abs(math.remainder(math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(b[1] - a[1], b[0] - a[0]), math.tau))
            if turn > .1 and self.room[self.cell(b)] < .383 * math.sin(min(.42 + turn, math.pi / 2)) + .01:
                return b
        return None

    def plan(self, start, goal):
        begin, end = self.enter(start), self.cell(goal)
        if not self.inside(end) or not self.open[end]:
            raise CommandError("目标离障碍太近")
        if self.room[end] < SWING:
            raise CommandError("目标那里转不开身，去了出不来")
        extra = np.zeros(self.room.shape)
        y, x = np.indices(extra.shape)
        for _ in range(8):
            _, far, back = self.spread(begin, end, extra)
            if end not in back and end != begin:
                raise CommandError("找不到可走的路径")
            cells = [end]
            while cells[-1] != begin:
                cells.append(back[cells[-1]])
            cells.reverse()
            path = self.straight(cells, self.center(begin), goal) if len(cells) > 1 else [self.center(begin), list(goal)]
            if math.dist(path[0], start) > self.res:
                path = [list(start), *path]
            else:
                path[0] = list(start)
            bad = self.cramped(path)
            if bad is None:
                tight = [self.least(a, b) < AT_EASE for a, b in zip(path, path[1:])]
                return dict(path=path, length=sum(math.dist(a, b) for a, b in zip(path, path[1:])), crossings=[], tight=tight)
            r, c = self.cell(bad)                            # 在窄处拐弯不行，让它换到宽一点的地方拐
            extra += 4. * (np.hypot(x - c, y - r) * self.res < .25) * (self.room < .40)
        raise CommandError("过道里拐不过弯")


def aisle(floor, trail, start, goal, doors=(), avoid=None):
    if avoid is not None:
        ring = [(avoid[0] + .1 * i, avoid[1] + .1 * j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        floor = floor.blocked_by(ring)
    plan = Aisles(floor, trail).plan(start, goal)
    crossings(plan["path"], doors)                           # 门比最小净宽还窄时照旧报“太窄”，请人开门
    return plan


def route(floor, trail, start, goal, doors=(), avoid=None, *, cells=None, narrow=False, aisles=False):
    """aisles 打开时，按宽敞的标准走不通、或路上有窄口，就改走过道，返回里多一项 tight：每一段窄不窄。"""
    if not aisles:
        return wide(floor, trail, start, goal, doors, avoid, cells=cells, narrow=narrow)
    try:
        plan = wide(floor, trail, start, goal, doors, avoid, cells=cells)
    except CommandError as error:
        try:
            return aisle(floor, trail, start, goal, doors, avoid)
        except CommandError as other:
            # 门太窄要告诉人，好请人开门。过道走得通但转不过去也说清楚
            raise (other if any(w in str(other) for w in ("窄", "转不开", "拐不过")) else error) from None
    if Aisles(floor, trail).easy(plan["path"]):
        return plan
    try:
        return aisle(floor, trail, start, goal, doors, avoid)
    except CommandError:
        return plan


def wide(floor, trail, start, goal, doors=(), avoid=None, *, cells=None, narrow=False):
    walk, blocked = grid(floor, trail) if cells is None else cells
    if avoid is not None:
        # 只排除停滞时的落脚位置，不把门口永久画成墙。
        excluded = {c for c in walk if math.dist(field_planner.center(c), avoid[:2]) < .13}
        walk -= excluded
        blocked |= excluded
    path = segment(floor, walk, blocked, start, goal)
    checks = []
    hits = crossings(path, doors)
    if hits:
        path = [list(start)]
        for _, door, center, normal in hits:
            # 门前留够距离完成转向。门另一侧空间受限时缩短直行段，绝不放宽净距。
            ends = []
            delta = path[-1] - center
            along, side = delta @ normal, abs(delta @ [-normal[1], normal[0]])
            for sign in (-1, 1):
                distances = (.82, .72, .62, .55, .48)
                # 已经进入对准区且偏离中线时，短距离的身后航点可能被导航当成已到达。
                # 选前方还有足够进深的中线点，仍要求门前停稳、转正并通过驱动侧的净距检查。
                if sign < 0 and side > .07 and -distances[0] <= along <= -distances[-1]-.10:
                    distances = tuple(d for d in reversed(distances) if -d-along >= .10)
                for length in distances:
                    point = (center + sign * length * normal).tolist()
                    if (field_planner.cell(point) in walk and floor.clearance(*point, field_planner.RADIUS)
                            and all(floor.clearance(*p, SLIM) for p in np.linspace(center, point, 21))):
                        ends.append(point)
                        break
                else:
                    raise CommandError("门 %s 没有安全对准点" % door["id"])
            entry, exit_point = ends
            # 已在走廊入口或门中时不原路回头。只有仍在中线上才可直接经过。
            if along > (entry-center) @ normal - .07 and side <= .07:
                entry = path[-1]
            else:
                path.extend(segment(floor, walk, blocked, path[-1], entry)[1:])
            if not floor.clear_path([entry, exit_point], trail):
                raise CommandError("门 %s 中线不可通行" % door["id"])
            checks.append(dict(index=len(path)-1, door=door["id"], width=door["width"],
                               yaw=math.atan2(normal[1], normal[0]), center=center.tolist()))
            path.append(exit_point)
        path.extend(segment(floor, walk, blocked, path[-1], goal)[1:])
        if not floor.clear_path(path, trail):
            raise CommandError("门前或门后的路线不可通行")
    # 直穿窄口的路段由几何生成，不一定经过网格搜索。退回之后也不能直穿停滞点。
    if avoid is not None:
        for a, b in zip(path, path[1:]):
            step = np.subtract(b, a)
            k = np.clip((np.subtract(avoid[:2], a) @ step) / max(step @ step, 1e-9), 0., 1.)
            if math.dist(a + k*step, avoid[:2]) < .13:
                raise CommandError("新路线仍会经过刚才停滞的位置")
    if narrow:
        checks = passages(floor, path, checks)
        path = split_approaches(floor, path, checks)
    return {"path": path, "length": sum(math.dist(a, b) for a, b in zip(path, path[1:])), "crossings": checks}


def approach(floor, trail, start, goal, doors, sight, *, narrow=False, aisles=False):
    """目标太高时选一条能在行进中看到它的入射路线。整条路一次授权，不设观察停靠。"""
    cells = grid(floor, trail)
    direct = route(floor, trail, start, goal, doors, cells=cells, narrow=narrow, aisles=aisles)
    if direct.get("tight"):                                  # 过道里没有别的入射方向可挑
        return direct
    xy, minimum, candidates = sight
    def visible(a, b):
        u, v = np.subtract(b, a), np.subtract(xy, a)
        return (math.dist(a, xy) >= minimum and math.dist(a, xy) <= 4.
                and u @ v > .88 * np.linalg.norm(u) * np.linalg.norm(v) and floor.sees(a, xy))
    path = direct["path"]
    if any(visible(a, b) for a, b in zip(path, path[1:])):
        return direct
    for via in sorted(candidates, key=lambda a: math.dist(start, a) + math.dist(goal, a) + 1.4*candidates[a]):
        if (not visible(via, goal) or field_planner.cell(via) not in cells[0]
                or math.dist(start, via) + math.dist(goal, via) > direct["length"] + 3.8):
            continue
        try:
            last = route(floor, trail, via, goal, doors, cells=cells, narrow=narrow)
            if last["crossings"] or not visible(via, last["path"][1]):
                continue
            first = route(floor, trail, start, via, doors, cells=cells, narrow=narrow)
        except CommandError:
            continue
        length = first["length"] + last["length"]
        if length <= direct["length"] + 3.8:
            return dict(path=first["path"] + last["path"][1:], length=length, crossings=first["crossings"])
    return direct

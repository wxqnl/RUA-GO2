"""自己把一间房看完：边建图边挑下一个站位，直到墙面和家具都拍到、没有没看过的角落。

只负责决定去哪、朝哪看。建图、走路和避障由驱动完成，关键帧由 Recorder 在途中自动采集。
"""
import heapq
import io
import itertools
import math
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .floor import FREE, LOW, WALL
from .geometry import Camera, apply, bearing, invert, wrap
from .native import route
from .space import CELL, components

PATIENCE = 12.                       # 起步时最多等这么久，等点云画出狗所在的房间
CLEAR = 3.5                          # 照片里看得清东西的距离
HALF = math.radians(38)              # 头部相机水平半视角 44°，边缘留一点
LEAST = 6                            # 新看到的墙面不足这么多格（每格 10 cm）就不值得专门去
PARALLAX = math.radians(15)
NEAR = 1.                            # 走到这么近才算到过。只在中间转一圈，过道里和家具侧面都看不清，重建也没有视差
STOP_MARGIN = .2                     # 预计收益需扣掉停在目标前的余量，覆盖仍按实际轨迹判断
GLANCE = math.radians(32)            # 转大角度时每转这么多停一下再拍。转着拍是糊的，隔得太开又对不上前后两张
TURN_SPACE = .53                     # 连续起停转身还会横移。给站位额外留出约 13 cm，不缩窄通行路径
TURN_LIMIT = .47                     # 转身途中仍须保有一小步横移的余量
AISLE_SPACE, AISLE_LIMIT = .39, .36  # 过道里没有上面那么宽的地方。站位取过道正中，头尾扫得过去就行
FRESH = 3.                           # 每个走得到却没到过的地方，抵这么多格没拍到的墙面
LARGE_GAP = math.ceil(1. / CELL)     # 连成片的遗漏到 1 米才算大片
DISTANCE_LIMIT = "下一段路超出探索距离上限"
SURVEY_LIMIT = "到了一次探索的上限"


def spread(walk, start, links=()):
    """从 start 走到每个可走格的距离。links 是 route.gates 找到的窄口。"""
    if start not in walk:
        near = [c for c in walk if math.dist(c, start) < 7]
        if not near:
            return {}
        start = min(near, key=lambda c: math.dist(c, start))
    far, heap = {start: 0.}, [(0., start)]
    jumps = {}
    for a, b, long in links:
        jumps.setdefault(a, []).append((b, long))
        jumps.setdefault(b, []).append((a, long))
    while heap:
        d, cell = heapq.heappop(heap)
        if d > far[cell]:
            continue
        for near, long in jumps.get(cell, ()):
            if d + long < far.get(near, math.inf):
                far[near] = d + long
                heapq.heappush(heap, (d + long, near))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                near = cell[0] + dx, cell[1] + dy
                step = d + route.RES * math.hypot(dx, dy)
                if near in walk and step < far.get(near, math.inf):
                    far[near] = step
                    heapq.heappush(heap, (step, near))
    return far


def near(mask, n):
    """n 格以内有 mask 的格子。"""
    out, wide, (h, w) = np.zeros_like(mask), np.pad(mask, n), mask.shape
    for dy in range(-n, n + 1):
        for dx in range(-n, n + 1):
            if dx * dx + dy * dy <= n * n:
                out |= wide[n + dy:n + dy + h, n + dx:n + dx + w]
    return out


def large_gap(cells, minimum=LEAST):
    """一片连续遗漏，不把四散的孤立格相加。"""
    todo = set(cells)
    while todo:
        group = [todo.pop()]
        for x, y in group:
            if len(group) >= minimum:
                return True
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    p = x + dx, y + dy
                    if p in todo:
                        group.append(p)
                        todo.remove(p)
    return False


def visit_order(pose, spots):
    """只重排自动补拍的二三个站位，不改变选点、到站朝向或用户指定的顺序。"""
    if len(spots) < 2 or len(spots) > 3:
        return spots
    def length(seq):
        path = [pose[:2], *((p["x"], p["y"]) for p in seq)]
        return sum(math.dist(a, b) for a, b in zip(path, path[1:]))
    return list(min(itertools.permutations(spots), key=length))


class Explorer:
    """rooms 是 space.Rooms，frames 是正在增长的关键帧列表，room 为空时看完起步所在的这一间。

    on_door(door) 在狗正对一扇没见过的门站定后调用，由上层拍照、读门牌。
    """

    def __init__(self, robot, rooms, frames, options, progress, on_door, room=None):
        self.robot, self.rooms, self.frames, self.options = robot, rooms, frames, options
        self.progress, self.on_door, self.room = progress, on_door, room
        self.roaming = room is None
        self.start, self.began = robot.pose, time.monotonic()
        self.counted, self.shot, self.done = 0, set(), set()       # 已拍到的墙面格；不再为它停留的边界格
        self.latest = None                                         # 数到的最后一张。停稳后 Recorder 可能把它换成更清楚的
        self.extra, self.skipped, self.tries = [], set(), {}       # tries：门编号 → 没走到的站位
        self.angles, self.dismissed = {}, set()
        self.review = None
        self.next_station = None
        self.reviews = []
        self.attempted = []
        self.swept = []          # 已在常规站位顺便环看过的台面和视角
        self.unreachable = []
        self.entered = False
        self.walked, self.stops = 0., 0
        self.extra_left = None
        self.previous = ()       # 前一次存图的足迹，只用于判断覆盖，不代替当前通行性
        self.aisles = getattr(robot, "aisles", False) is True

    # 现在看到了什么

    def look(self):
        deadline = time.monotonic() + PATIENCE
        while True:
            floor = self.robot.sketch()
            self.floor = floor.blocked_by(self.extra) if self.extra else floor
            self.rooms.update(self.floor)
            if self.roaming:       # 开头几圈点云画得很粗，之后房间会重新切分、换编号，一直以起步的位置为准
                self.room = self.rooms.at(*self.start[:2], reach=8) or self.room
            if self.room:
                break
            # 刚开始建图，头几圈点云可能还在路上（真机走 Wi-Fi 要等几秒），不能马上下结论
            if time.monotonic() > deadline:
                raise ValueError("看不清周围的空间（空地 %.1f 平米），请把狗挪到开阔些的地方" % (
                    float((self.floor.cells == FREE).sum()) * self.floor.res ** 2))
            self.robot.check_halt()
            time.sleep(.3)
        if self.robot.pose and self.rooms.at(*self.robot.pose[:2]) == self.room:
            self.entered = True
        self.measure(self.floor)

    def measure(self, floor):
        """草图、已保存的地图和探索过程用同一种覆盖统计。"""
        self.floor = floor
        self.stations = floor.open_cells(TURN_SPACE)
        self.turnable = floor.open_cells(TURN_LIMIT)
        if self.aisles:          # 附近有宽敞的站位就不用贴着墙的，只在过道里补
            narrow = floor.open_cells(AISLE_SPACE) & ~near(self.stations, math.ceil(.6 / floor.res))
            self.close = near(narrow, math.ceil(.15 / floor.res))
            self.stations = self.stations | narrow
            self.turnable = self.turnable | floor.open_cells(AISLE_LIMIT) & self.close
        r = self.rooms
        key = next((k for k, v in r.names.items() if v == self.room), None)
        if key is None:
            raise ValueError("探索途中分不清这间房的范围了，请从房间里重新探索")
        self.mine = r.labels == key
        inside = self.mine & (r.cells == FREE)
        pad = np.pad(inside, 1)
        beside = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
        self.surface = self.cells(beside & (r.cells >= LOW))
        pad = np.pad(r.cells == 0, 1, constant_values=True)
        unknown = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
        self.edge = self.cells(inside & unknown)
        self.count()

    def cells(self, mask):
        """掩码里各格的全局编号，地图长大后不变。"""
        rows, cols = np.nonzero(mask)
        return np.stack([cols + self.rooms.c0, rows + self.rooms.r0], 1)

    def count(self):
        """把新关键帧拍到的墙面记下来。"""
        end, start = len(self.frames), self.counted
        if 0 < start <= end and self.frames[start - 1] is not self.latest:
            start -= 1
        frames, self.counted = self.frames[start:end], end
        self.latest = frames[-1] if frames else self.latest
        spots = (self.surface + .5) * CELL
        for f in frames:
            lens = np.array([f["x"] + .33 * math.cos(f["yaw"]), f["y"] + .33 * math.sin(f["yaw"])])
            angle = np.arctan2(*(spots - lens).T[::-1]) - f["yaw"]
            keep = np.abs(np.arctan2(np.sin(angle), np.cos(angle))) < HALF
            keep[keep] = self.sees(lens, spots[keep])
            for cell, direction in zip(self.surface[keep].tolist(), angle[keep] + f["yaw"]):
                key = tuple(cell)
                self.shot.add(key)
                # 以首帧为参考展开角度，保留两端。首帧在中间、跨 ±π 也能判断视差。
                ref, lo, hi = self.angles.get(key, (float(direction), 0., 0.))
                offset = wrap(direction - ref)
                self.angles[key] = ref, min(lo, offset), max(hi, offset)

    def gaps(self):
        missed, weak = [], []
        for cell in map(tuple, self.surface.tolist()):
            rays = self.angles.get(cell)
            if not rays:
                missed.append(cell)
            elif rays[2] - rays[1] < PARALLAX:
                weak.append(cell)
        return missed, weak

    def visible(self, cells, trail=None):
        """其中有哪些能从某个走得到的位置看见。夹在家具和墙之间的缝去哪都拍不到，不算没看完。"""
        if not cells or not self.robot.pose:
            return cells
        spots, seen = (np.array(cells) + .5) * CELL, np.zeros(len(cells), bool)
        for x, y, _ in self.spots(trail=trail):
            seen |= self.sees(np.array([x, y]), spots)
        return [cell for cell, ok in zip(cells, seen) if ok]

    def sees(self, eye, spots, near=.3):
        """站在 eye 能看清哪些格。终点前一小段不算，墙面自己不挡自己。"""
        way = spots - eye
        far = np.hypot(*way.T)
        ok = (far > near) & (far < CLEAR)
        r = self.rooms
        for t in np.arange(0., CLEAR, .07):
            on = ok & (t < far - .2)
            if not on.any():
                break
            at = np.floor((eye + way[on] * (t / far[on])[:, None]) / CELL + 1e-6).astype(int)
            rows, cols = at[:, 1] - r.r0, at[:, 0] - r.c0
            inside = (rows >= 0) & (cols >= 0) & (rows < r.solid.shape[0]) & (cols < r.solid.shape[1])
            hit = ~inside
            hit[inside] = r.solid[rows[inside], cols[inside]]
            ok[np.flatnonzero(on)[hit]] = False
        return ok

    def wanted(self, cells, given_up):
        cells = [c for c in map(tuple, cells.tolist()) if c not in given_up]
        return np.array(cells, int).reshape(-1, 2)

    # 挑下一站

    def spots(self, pose=None, trail=None, spacing=.4):
        """房间里每 0.4 米挑一个最宽敞的能站的地方，连同走过去的距离。"""
        rows, cols = np.nonzero(self.stations)
        x = self.floor.origin[0] + (cols + .5) * self.floor.res
        y = self.floor.origin[1] + (rows + .5) * self.floor.res
        r, c = np.floor(y / CELL + 1e-6).astype(int) - self.rooms.r0, np.floor(x / CELL + 1e-6).astype(int) - self.rooms.c0
        keep = self.mine[r, c]
        x, y, wide = x[keep], y[keep], self.rooms.wide[r, c][keep]
        order = np.argsort(-wide, kind="stable")
        first = np.unique(np.floor(np.stack([x, y], 1)[order] / spacing).astype(int), axis=0, return_index=True)[1]
        walk, _ = route.grid(self.floor, self.robot.walked if trail is None else trail)
        pose = pose or self.robot.pose
        far = spread(walk, tuple(math.floor(v / route.RES) for v in pose[:2]), route.gates(self.floor, walk))
        aisles = route.Aisles(self.floor, self.robot.walked if trail is None else trail) if self.aisles else None
        beyond = aisles.reach(pose[:2]) if aisles else {}
        out = []
        for i in order[first]:
            cell = math.floor(x[i] / route.RES), math.floor(y[i] / route.RES)
            if cell in far:
                out.append((float(x[i]), float(y[i]), far[cell]))
            elif aisles and aisles.cell((x[i], y[i])) in beyond:
                out.append((float(x[i]), float(y[i]), beyond[aisles.cell((x[i], y[i]))]))
        if (self.rooms.at(*pose[:2]) == self.room and self.floor.value(*pose[:2]) == FREE
                and self.stations[self.floor.index(*pose[:2])]):
            out.append((pose[0], pose[1], 0.))
        return out

    def choose(self, trail=None):
        """返回 (分数, x, y, 朝向或 None, 门或 None)。没有值得去的地方返回 None。"""
        surface = self.wanted(self.surface, self.shot | self.dismissed)
        edge = self.wanted(self.edge, self.done)
        spots, best = self.spots() if trail is None else self.spots(trail=trail), None
        walked = self.robot.walked if trail is None else trail
        been = np.array([*self.previous, *walked, self.robot.pose[:2]], float).reshape(-1, 2)
        places = np.array([s[:2] for s in spots], float).reshape(-1, 2)
        fresh = (np.hypot(*(places[:, None] - been[None]).transpose(2, 0, 1)).min(1) > NEAR if len(places) else np.zeros(0, bool))
        # 狭长空间只剩两端要走时，先走完较近的一端再折返。局部拍摄收益
        # 会随每次转身变化，不能让它把狗从一头拉到另一头再回来。
        direction = None
        if len(places) > 2 and fresh.any():
            axis = np.linalg.eigh(np.cov(places.T))[1][:, -1]
            along = (places - been[-1]) @ axis
            if np.ptp(along) > max(CLEAR, 3 * np.ptp(places @ np.array([-axis[1], axis[0]]))):
                lo, hi = along[fresh].min(), along[fresh].max()
                if lo < -NEAR and hi > NEAR:
                    direction = axis if hi < -lo else -axis
        doors = [d for d in self.rooms.doors if self.room in d["rooms"] and not d.get("image") and d["id"] not in self.skipped]
        if not self.entered and spots and self.rooms.at(*self.robot.pose[:2]) != self.room:
            # 先在入口内侧重新观察，避免顺着穿过两道门的射线直接走到更远的房间。
            nearby = [s for s in spots if not any(math.dist(s[:2], p) < .35 for p in self.unreachable)]
            if nearby:
                x, y, _ = min(nearby, key=lambda s: s[2])
                return 0., x, y, None, None
        for door in doors:
            other = next(k for k in door["rooms"] if k != self.room)
            known = self.rooms.get(other) or {}
            if known.get("explored") or known.get("name"):
                continue
            normal = door["yaw"] + (0. if door["rooms"][1] == self.room else math.pi)      # 指向狗这一侧
            options = []
            for x, y, far in spots:
                away = math.dist((x, y), (door["x"], door["y"]))
                aside = abs(wrap(bearing((door["x"], door["y"]), (x, y)) - normal))
                failed = any(math.dist((x, y), p) < .35 for p in self.tries.get(door["id"], ()))
                if 1.05 < away < 2.4 and aside < math.radians(40) and not failed:
                    # 斜拍会把近侧门框外的牌子截掉。优先正对门，镜头和门之间留足视野。
                    options.append((.25 * far + 4 * abs(away - 1.6) + 6 * aside, x, y, far))
            if options:
                _, x, y, far = min(options)
                option = 14 / (far + 1.5)**2, x, y, bearing((x, y), (door["x"], door["y"])), door
                best = max(best or option, option, key=lambda o: o[0])
        for x, y, far in spots:
            if any(math.dist((x, y), failed) < .35 for failed in self.unreachable):
                continue
            eye = np.array([x, y])
            seen = int(self.sees(eye, (surface + .5) * CELL).sum()) if len(surface) else 0
            gain = seen + (.6 * int(self.sees(eye, (edge + .5) * CELL, 0.).sum()) if len(edge) else 0.)
            # 否则位于到站容差内的同一点会反复得分，实际轨迹却始终没有接近远端。
            new = fresh & (np.hypot(*(places - eye).T) <= NEAR - STOP_MARGIN)
            gain += max(LEAST, FRESH * int(new.sum())) if new.any() else 0.
            # 走到远端还得折回来补近处。按路程再次折算收益，只改变选择顺序，
            # 没走到过的站位和仍需补拍的表面沿用同一覆盖条件。
            score = gain / (far + 1.5)**2
            if direction is not None and (eye - been[-1]) @ direction < -.5:
                score /= 8
            if gain >= LEAST and (gain > far + 1.5 or new.any()) and (best is None or score > best[0]):
                best = score, x, y, None, None
        return best

    def headings(self, eye):
        """为了把看得见的都拍到，依次该朝哪几个方向。"""
        left = self.wanted(self.surface, self.shot | self.dismissed)
        spots = (left + .5) * CELL
        spots = spots[self.sees(eye, spots)] if len(left) else spots
        angles = np.arctan2(*(spots - eye).T[::-1]) if len(spots) else np.empty(0)
        out = []
        while len(angles) >= 3 and len(out) < 6:
            tries = np.arange(-math.pi, math.pi, math.radians(10))
            hit = np.abs(np.angle(np.exp(1j * (angles[None] - tries[:, None])))) < HALF - .1
            k = int(np.argmax(hit.sum(1)))
            inside = angles[hit[k]]
            middle = float(np.angle(np.exp(1j * inside).mean()))              # 对准这一批的中间
            out.append(middle)
            angles = angles[~hit[k]]
        return out

    def tables(self):
        """只看本房间里大块架空的表面，排除从地面一直立到高处的墙柜。"""
        r = self.rooms
        # 桌面下方没有连续立面。只考虑与当前房间相邻、两个方向都有一定宽度的面。
        labels, count = components((r.cells == WALL) & ~r.vertical, 25)
        near = np.pad(self.mine, 1)
        adjacent = near[1:-1, :-2] | near[1:-1, 2:] | near[:-2, 1:-1] | near[2:, 1:-1]
        targets = []
        for k in range(1, count+1):
            rows, cols = np.nonzero(labels == k)
            if min(np.ptp(rows), np.ptp(cols)) >= 4 and adjacent[rows, cols].any():
                targets.append((len(rows), r.center(rows.mean(), cols.mean())))
        return [center for _, center in sorted(targets, reverse=True)]

    def sweep(self, yaw, station):
        # 从两侧绕开可能挡住桌面的椅背。镜头在机身前端，左右转向也会改变视点。
        side = .7 if wrap(self.robot.pose[2] - yaw) > 0 else -.7
        return all(self.turn(wrap(yaw + delta), station) for delta in (side, 0., -side))

    def on_the_way(self, eye):
        """走到远处再折返通常会错过最好的视角。在原有站位就能看时只转身，不加路程。"""
        if len(self.swept) >= 3:
            return True
        r = self.rooms
        for center in self.tables():
            distance = math.dist(eye, center)
            if not 2.4 <= distance <= CLEAR:
                continue
            yaw = bearing(eye, center)
            if any(math.dist(center, p) < .6 and abs(wrap(yaw-a)) < PARALLAX for p, a in self.swept):
                continue
            line = np.linspace(eye, center, round(distance / CELL))[3:-5]
            if any(r.vertical[r.index(*p)] for p in line):
                continue
            self.swept.append((center, yaw))
            self.progress("在本站从两侧看台面上方")
            return self.sweep(yaw, eye)
        return True

    def raised_views(self):
        """平面上看到了桌沿，不等于低机位拍到了桌上。退远一些，从不同方向看大块架空表面。"""
        r = self.rooms
        targets = self.tables()
        if not targets or len(self.swept) >= 3:
            return []
        spots = self.spots()
        out = []
        for center in targets:
            swept = [a for p, a in self.swept if math.dist(center, p) < .6]
            def occlusion(xy):
                # 低机位的视线也会被椅背挡住，只有桌沿附近的障碍可以忽略。
                line = np.linspace(xy, center, round(math.dist(xy, center) / CELL))[3:-6]
                return sum(int(r.cells[r.index(*p)] == WALL) for p in line)

            options = []
            for x, y, far in spots:
                # 同一台面已在常规站位转拍过，只在附近补视差。未拍过的台面仍可专程去。
                if swept and far > 1.5:
                    continue
                distance = math.dist((x, y), center)
                if not 2.3 <= distance <= CLEAR or any(math.dist((x, y), p) < .35 for p in self.unreachable):
                    continue
                yaw = bearing((x, y), center)
                # 椅背、立柱可能挡住一部分。优先没有遮挡、桌面完整入镜的方向。
                line = np.linspace((x, y), center, round(distance/CELL))
                cover = sum(int(r.vertical[r.index(*p)]) for p in line[3:-5])
                if cover > 4:
                    continue
                score = abs(distance - 2.9) + .06 * far + .045 * cover + .13 * occlusion((x, y))
                options.append((score, x, y, yaw))
            used = list(swept)
            for f in self.frames:
                xy = f["x"], f["y"]
                angle = bearing(xy, center)
                if (2.4 <= math.dist(xy, center) <= CLEAR and abs(wrap(f["yaw"]-angle)) < .24
                        and r.at(*xy, reach=0) == self.room and occlusion(xy) <= 2):
                    used.append(angle)
            for _, x, y, yaw in sorted(options):
                if any(abs(wrap(yaw-a)) < PARALLAX for a in used):
                    continue
                if len(out) + len(self.swept) >= 3 or (used and max(abs(wrap(a-used[0])) for a in used) >= 2*PARALLAX):
                    break
                out.append(dict(id="t%d" % (len(out)+1), why="从远处换角度看台面上方", x=x, y=y, yaw=yaw, room=self.room))
                used.append(yaw)
        return out

    def knock(self):
        """从门外进一间还没名字的房间，先看一眼门牌。之前走廊里漏读的，这里还能补上。"""
        info, pose = self.rooms.get(self.room), self.robot.pose
        here = self.rooms.at(*pose[:2])
        if not info or info.get("name") or here == self.room:
            return
        for door in self.rooms.doors:
            if {here, self.room} == set(door["rooms"]) and not door.get("image") and math.dist(pose[:2], (door["x"], door["y"])) < 2.4:
                self.on_door(door)
                return

    # 走

    def path(self, a, b, trail=None):
        return route.route(self.floor, self.robot.walked if trail is None else trail, a, b, aisles=self.aisles)

    def go(self, x, y, yaw=None):
        """走过去；路上被挡就补一段障碍重新规划，三次不行就放弃这一站。"""
        for _ in range(3):
            self.robot.check_halt()
            pose = self.robot.pose
            if pose is None:
                raise ValueError("探索途中丢失位姿，已停下")
            path, tight = [list(pose[:2]), [x, y]], None
            if math.dist(pose[:2], (x, y)) > .15:
                try:
                    plan = self.path(pose[:2], (x, y))
                    path, tight = plan["path"], plan.get("tight")
                except route.CommandError as error:
                    self.progress("这一站过不去：%s" % error)
                    return False
            length = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
            if self.walked + length > self.options["max_m"] or self.extra_left and length > self.extra_left():
                raise ValueError(DISTANCE_LIMIT)
            try:
                result = self.robot.follow(path[1:], yaw, **({"tight": tight} if tight else {}))
            except Exception:
                # 途中停车也计入本任务里程，位姿缺失时保守计入整段。
                current = self.robot.pose
                self.walked += math.dist(pose[:2], current[:2]) if current else length
                raise
            self.walked += length if result["reason"] == "done" else math.dist(pose[:2], result["pose"][:2])
            if result["reason"] == "done":
                return True
            if result["ahead"] is None:
                self.progress("这一站过不去：%s" % (result.get("detail") or "没走到"))
                return False
            (a, b, angle), far = result["pose"], result["ahead"] + .08
            c, s = math.cos(angle), math.sin(angle)
            self.extra += [(a + c * far - s * side, b + s * far + c * side) for side in (-.2, -.1, 0., .1, .2)]
            self.look()
        return False

    def turn(self, yaw, station=None):
        """每段都用当前位姿核对净空。横移耗尽余量时返回上层重选站位。"""
        began = self.robot.pose[2]
        close = self.aisles and station is not None and bool(self.close[self.floor.index(*station)])      # 站在过道里
        whole = wrap(yaw - began)
        steps = max(1, math.ceil(abs(whole) / GLANCE - .1))
        for k in range(1, steps + 1):
            self.robot.check_halt()
            degrees = math.degrees(wrap(began + whole * k / steps - self.robot.pose[2]))
            if abs(degrees) > 4:
                if self.extra_left and self.extra_left() <= 0:
                    raise ValueError(DISTANCE_LIMIT)
                if station is not None:
                    xy = self.robot.pose[:2]
                    clear = self.floor.value(*xy) == FREE and self.turnable[self.floor.index(*xy)]
                    if clear and math.dist(station, xy) > .12:
                        # 横移超过一小步，原先选点的裕量已经用完。重新扫到四周
                        # 仍有整圈转身的净空才继续，不能沿用出发时的检查。
                        floor = self.robot.sketch()
                        space = AISLE_SPACE if close else TURN_SPACE
                        clear = floor.value(*xy) == FREE and floor.open_cells(space)[floor.index(*xy)]
                        station = xy
                    if not clear:
                        self.progress("转身时偏离安全站位，停下重新选点")
                        self.count()
                        return False
                result = self.robot.walk(degrees=degrees, **({"tight": True} if close else {}))
                if close and result["reason"] == "obstacle":
                    self.progress("这里转不开身，换个地方看")
                    self.count()
                    return False
            time.sleep(self.options["pause"] * (1 if k == steps else .6))      # 站稳拍一张清楚的，等 Recorder 收下
        self.count()
        return True

    def visit(self, spot):
        """只去指定的观测点。用最新草图复核，位置失效时不擅自换站。"""
        x, y, yaw = spot["x"], spot["y"], spot["yaw"]
        if (spot["room"] != self.room or self.rooms.at(x, y, reach=0) != self.room
                or self.floor.value(x, y) != FREE or not self.stations[self.floor.index(x, y)]):
            return False
        self.attempted.append((x, y, yaw))
        self.progress("补拍 %s，%s" % (spot["id"], spot["why"]))
        if math.dist(self.robot.pose[:2], (x, y)) > .12 and not self.go(x, y):
            self.unreachable.append((x, y))
            return False
        self.look()
        center = self.robot.pose[:2]
        if spot.get("raised"):
            return self.sweep(yaw, center)
        return self.turn(yaw, center)

    def review_stops(self, proposals, large):
        """小块遗漏只顺路补拍。必须补的大块遗漏仍按原覆盖条件处理。"""
        pose = self.robot.pose
        chosen = []
        for p in visit_order(pose, proposals):
            if "unseen_cells" not in p:       # 用户指定的站位不按收益过滤
                chosen.append(p)
                continue
            if self.next_station is not None:
                if math.dist(pose[:2], (p["x"], p["y"])) <= .12:
                    chosen.append(p)
                continue
            if not large:
                start = (chosen[-1]["x"], chosen[-1]["y"]) if chosen else pose[:2]
                try:
                    length = self.path(start, (p["x"], p["y"]))["length"]
                except route.CommandError:
                    continue
                if length > max(.35, p["unseen_cells"] * CELL * 1.5):
                    continue
            chosen.append(p)
        return chosen

    def run(self, requested=None):
        """返回 (是否看全, 说明)。"""
        limit = self.options
        queue = list(requested or [])
        checked_tops = False
        reviews, last = 0, 0
        every = max(1, limit.get("review_every", 4))
        maximum = limit.get("max_reviews", 3)
        if self.room and not requested:
            self.look()
            self.knock()
        while True:
            self.robot.check_halt()
            self.look()
            if requested and not queue:
                return True, "指定站位已补拍"
            best = None if queue else self.choose()
            if self.review and not requested and not checked_tops and self.entered and not queue and best is None:
                checked_tops = True
                queue = visit_order(self.robot.pose, self.raised_views()[:max(0, limit["max_stops"] - self.stops)])
                for view in queue:
                    view["raised"] = True
            # 留最后一次给收尾，避免在大房间里只做了途中复查。
            if (self.review and self.entered and not queue and reviews < maximum
                    and (best is None or reviews + 1 < maximum and self.stops - last >= every)):
                reviews, last = reviews + 1, self.stops
                self.progress("第 %d 次复查，核对死角和最近照片" % reviews)
                # 草图会扩大，早先的照片也可能拍到后来才识别出来的边界。
                self.counted, self.shot, self.angles = 0, set(), {}
                self.count()
                self.next_station = best[1:3] if best is not None else None
                decision = self.review(self)
                self.robot.check_halt()
                if decision is not None:
                    enough, proposals, large = decision
                    queue = self.review_stops(proposals, large)
                    if enough and not large and best is None:
                        return True, "已复查，没有大片遗漏"
                    if not queue and best is None:
                        return False, "复查仍有死角，暂时没有合适的补拍点"
                elif best is None:
                    return False, "未能完成最后的地图复查"
                self.next_station = None
            if queue:
                if self.stops >= limit["max_stops"] or time.monotonic() - self.began > limit["max_s"]:
                    return False, SURVEY_LIMIT
                spot = queue.pop(0)
                if not requested:
                    # 自动补拍点按同一个起点生成，走完第一站后到第二站的费用已改变。
                    # 逐段复核，超出行程就交回常规探索。显式要求的站位仍报告失败。
                    try:
                        plan = self.path(self.robot.pose[:2], (spot["x"], spot["y"]))
                    except route.CommandError:
                        continue
                    if self.walked + plan["length"] > limit["max_m"]:
                        continue
                self.stops += 1
                if not self.visit(spot) and requested:
                    return False, "站位 %s 已不可达，请重新 view_map" % spot["id"]
                continue
            if best is None:
                if not self.entered:
                    return False, "没有找到能进入房间的路径"
                # 走到哪都拍不到的缝不算。只有换个走得到的地方本来能拍、却没去成的，才算没看全。
                missed = [cell for cell in self.gaps()[0] if cell not in self.dismissed]
                if self.unreachable and len(self.visible(missed)) >= LEAST:
                    return False, "有些位置被挡住，没法看全"
                if self.review and maximum and reviews >= maximum:
                    self.counted, self.shot, self.angles = 0, set(), {}       # 最后几处补拍之后，用几何再核一次
                    self.count()
                    if large_gap(self.visible(self.gaps()[0]), LARGE_GAP):
                        return False, "已达复查上限，还有大片没拍到"
                    return True, "补拍后没有大片遗漏"
                return True, "没有还没看到的地方了"
            if self.stops >= limit["max_stops"] or self.walked > limit["max_m"] or time.monotonic() - self.began > limit["max_s"]:
                return False, SURVEY_LIMIT
            _, x, y, yaw, door = best
            self.stops += 1
            self.progress("第 %d 站：%s" % (self.stops, "到门前看看" if door else "换个位置接着看"))
            arrived = self.go(x, y, yaw)
            self.look()
            if door:
                tries = self.tries.setdefault(door["id"], [])
                if arrived:
                    time.sleep(self.options["pause"])
                    self.on_door(next((d for d in self.rooms.doors if d["id"] == door["id"]), door))
                else:                        # 一次没走到就放弃，这间房会一直没有名字。换个站位再试
                    tries.append((x, y))
                if arrived or len(tries) >= 3:
                    self.skipped.add(door["id"])
                continue
            if not arrived:
                self.unreachable.append((x, y))
                continue
            eye = np.array(self.robot.pose[:2])
            shifted = False
            for yaw in self.order(self.headings(eye)):
                left = self.wanted(self.surface, self.shot)
                spots = (left + .5) * CELL
                angle = np.arctan2(*(spots - eye).T[::-1]) - yaw
                if (self.sees(eye, spots) & (np.abs(np.angle(np.exp(1j * angle))) < HALF)).sum() >= 3:
                    if not self.turn(yaw, eye):
                        shifted = True
                        break
            if shifted or (self.review and not self.on_the_way(eye)):
                self.unreachable.append((x, y))
                continue
            # 站在这里能看到的都看过了，拍不到的也不再为它停留
            for cells, given_up, near in ((self.surface, self.dismissed, .3), (self.edge, self.done, 0.)):
                if len(cells):
                    given_up.update(map(tuple, cells[self.sees(eye, (cells + .5) * CELL, near)].tolist()))

    def order(self, headings):
        """从现在的朝向起，往角度小的一侧先转，一圈扫过去。"""
        yaw = self.robot.pose[2]
        turns = sorted(wrap(h - yaw) for h in headings)
        if not turns:
            return []
        if abs(turns[0]) < abs(turns[-1]):
            turns.sort(key=lambda t: (t > .1, abs(t) if t <= .1 else t))
        else:
            turns.sort(key=lambda t: (t < -.1, abs(t)))
        return [wrap(yaw + t) for t in turns]


def mark(jpeg, frame, geometry, floor_z, doors):
    """在照片上框出这些门并写上编号，模型和人都能对上是哪一扇。返回 (照片, 第一扇门附近的裁剪)。"""
    image = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = image.size
    camera = Camera(geometry)
    inward, K = invert(camera.in_map(frame, floor_z)), camera.intrinsics(w, h)
    draw, crop = ImageDraw.Draw(image), None
    clean = image.copy()
    for door in doors:
        c, s = -math.sin(door["yaw"]), math.cos(door["yaw"])
        half = door["width"] / 2
        ends = [(door["x"] + c * k, door["y"] + s * k) for k in (-half, half, -half - .8, half + .8)]
        points = apply(inward, np.array([[x, y, floor_z + z] for x, y in ends for z in (0., 1.9)]))
        if points[:, 2].min() < .2:
            continue
        u, v = K[0, 0] * points[:, 0] / points[:, 2] + K[0, 2], K[1, 1] * points[:, 1] / points[:, 2] + K[1, 2]
        for a, b in ((0, 1), (2, 3), (1, 3)):
            draw.line([u[a], v[a], u[b], v[b]], fill=(255, 176, 0), width=max(3, w // 300))
        text = door["id"]
        size = max(18, w // 28)
        x, y = min(max(8, (u[0] + u[2]) / 2 - size), w - 3 * size), h * .10
        font = ImageFont.load_default(size)
        draw.rectangle([x - 8, y - 6, x + draw.textlength(text, font=font) + 8, y + size + 6], fill=(255, 176, 0))
        draw.text((x, y), text, fill=(20, 20, 20), font=font)
        if crop is None:
            left, right = max(0, int(u[4:].min())), min(w, int(u[4:].max()))
            if right - left > 60:
                crop = clean.crop((left, 0, right, h))
    out = []
    for picture in (image, crop or clean):
        data = io.BytesIO()
        picture.save(data, "JPEG", quality=90)
        out.append(data.getvalue())
    return out

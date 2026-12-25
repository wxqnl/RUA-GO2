"""纸面上的狗：几何和雷达是真算的，走路和转身瞬间完成，用来快速检验探索的取舍。"""
import math

import numpy as np

from rua.config import DEFAULTS
from rua.geometry import wrap
from rua.native.driver import MOUNT, moved
from rua.native.fake import HEIGHT, XT16, cast
from rua.robot import Robot
from rua.space import LiveGrid

T, H = .1, 2.4
OUTER = ((-5., -2., 0.), (5., 4.2, H))           # cast 里最外面的盒子就是外墙内侧
# 走廊在 y -2 到 0；A 房在西、B 房在东，各有一扇 1 米宽的门
WALLS = [((-5, 0, 0), (-2.2, T, H)), ((-1.2, 0, 0), (1.6, T, H)), ((2.6, 0, 0), (5, T, H)), ((-.05, T, 0), (.05, 4.2, H))]
FURNITURE = [((-3.6, 3.4, .70), (-2.2, 4.1, .74)), ((-3.55, 3.45, 0), (-3.5, 3.5, .7)), ((-2.3, 3.45, 0), (-2.25, 3.5, .7)),
             ((-4.95, 1.2, 0), (-4.65, 2.4, 1.8)), ((-3.1, 2.7, .42), (-2.7, 3.1, .47)), ((-3.1, 2.7, 0), (-3.05, 2.75, .9)),
             ((3.95, 1.4, .1), (4.95, 3.2, .45)), ((4.7, 1.4, .1), (4.95, 3.2, .85)), ((2.9, 1.9, .36), (3.5, 2.8, .40)),
             ((.3, 3.5, 0), (.9, 4.1, .7))]
START = -4.2, -1., 0.


class Paper(Robot):
    explores = True

    def __init__(self, boxes=None, outer=OUTER, start=START):
        super().__init__()
        self.boxes = [("box", a, b, None) for a, b in (WALLS + FURNITURE if boxes is None else boxes)]
        self.outer, self.here = outer, start
        self.frames, self.walked, self.path = [], [], [start]
        self.rng, self.grid = np.random.default_rng(3), LiveGrid(start[:2], DEFAULTS["geometry"]["body_height"])
        self.travel = self.turned = 0.
        self.crashes = 0
        self.visits = []
        self.scan()

    pose = property(lambda self: self.here)

    def scan(self):
        x, y, yaw = self.here
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        eye = np.array([x, y, HEIGHT]) + R @ MOUNT
        rays = XT16 @ R.T
        far = self.cast(eye, rays) + self.rng.normal(0, .008, len(rays))
        self.grid.add((x, y), eye + rays * far[:, None] - [0, 0, HEIGHT])
        self.walked.append([x, y])
        self.path.append(self.here)
        last = self.frames[-1] if self.frames else None
        if not last or math.dist((x, y), (last["x"], last["y"])) > .35 or abs(wrap(yaw - last["yaw"])) > math.radians(18):
            self.frames.append(dict(x=x, y=y, yaw=yaw))

    def cast(self, eye, rays):
        rays = np.where(np.abs(rays) < 1e-6, 1e-6, rays)
        lo, hi = (np.array(v, float) for v in self.outer)
        best = np.maximum((lo - eye) / rays, (hi - eye) / rays).min(1)
        for _, a, b, _ in self.boxes:
            t0, t1 = (np.array(a) - eye) / rays, (np.array(b) - eye) / rays
            enter, leave = np.minimum(t0, t1).max(1), np.maximum(t0, t1).min(1)
            hit = (enter < leave) & (enter > .02) & (enter < best)
            best[hit] = enter[hit]
        return best

    def sketch(self):
        return self.grid.floor()

    def settle(self, seconds=1., timeout=6.):
        return True

    def step(self, x, y, yaw):
        (x0, y0, _), (x1, y1, _) = self.outer
        gap = min([x - x0, x1 - x, y - y0, y1 - y] + [math.hypot(max(a[0] - x, 0, x - b[0]), max(a[1] - y, 0, y - b[1]))
                                                      for _, a, b, _ in self.boxes if a[2] < .5])
        self.crashes += gap < .22
        self.travel += math.dist(self.here[:2], (x, y))
        self.here = x, y, wrap(yaw)
        self.scan()

    def follow(self, path, yaw=None):
        for p in path:
            far = math.dist(self.here[:2], p)
            if far < .02:
                continue
            way = math.atan2(p[1] - self.here[1], p[0] - self.here[0])
            self.spin(way)
            x, y, _ = self.here
            for k in np.linspace(0, 1, 2 + int(far / .25))[1:]:
                self.step(x + (p[0] - x) * k, y + (p[1] - y) * k, way)
        if yaw is not None:
            self.spin(yaw)
        self.visits.append(self.here)
        return dict(reason="done", ahead=None, pose=self.here)

    def spin(self, yaw):
        turn = wrap(yaw - self.here[2])
        self.turned += abs(turn)
        for _ in range(int(abs(turn) / .3) + 1):
            self.step(*self.here[:2], self.here[2] + turn / (int(abs(turn) / .3) + 1))

    def walk(self, meters=None, degrees=None):
        self.spin(self.here[2] + math.radians(degrees))
        return dict(reason="done")


def picture(robot, rooms, path):
    """把草图、房间、门和走过的路画出来看。"""
    from PIL import Image, ImageDraw
    floor = robot.sketch()
    rooms.update(floor)
    k = 5
    colors = np.array([[40, 40, 46], [236, 236, 232], [170, 150, 90], [60, 90, 160]], np.uint8)
    img = colors[floor.cells]
    rows, cols = np.indices(floor.cells.shape)
    x, y = floor.origin[0] + (cols + .5) * floor.res, floor.origin[1] + (rows + .5) * floor.res
    r = np.floor(y / .1 + 1e-6).astype(int) - rooms.r0
    c = np.floor(x / .1 + 1e-6).astype(int) - rooms.c0
    label = rooms.labels[r.clip(0, rooms.labels.shape[0] - 1), c.clip(0, rooms.labels.shape[1] - 1)]
    tint = np.array([[0, 0, 0], [255, 190, 190], [190, 230, 190], [190, 200, 255], [255, 235, 170], [220, 190, 255]])
    free = (floor.cells == 1) & (label > 0)
    img[free] = tint[1 + (label[free] - 1) % 5]
    im = Image.fromarray(img[::-1]).resize((img.shape[1] * k, img.shape[0] * k), 0)
    d = ImageDraw.Draw(im)

    def at(x, y):
        return (x - floor.origin[0]) / floor.res * k, (img.shape[0] - (y - floor.origin[1]) / floor.res) * k
    d.line([at(*p[:2]) for p in robot.path], fill=(20, 120, 60), width=2)
    for i, v in enumerate(robot.visits):
        a = at(*v[:2])
        b = at(v[0] + .3 * math.cos(v[2]), v[1] + .3 * math.sin(v[2]))
        d.ellipse([a[0] - 6, a[1] - 6, a[0] + 6, a[1] + 6], fill=(220, 60, 40))
        d.line([a, b], fill=(220, 60, 40), width=3)
        d.text((a[0] + 8, a[1] - 14), str(i + 1), fill=(0, 0, 0))
    for door in rooms.doors:
        a = at(door["x"], door["y"])
        b = at(door["x"] + .4 * math.cos(door["yaw"]), door["y"] + .4 * math.sin(door["yaw"]))
        d.line([a, b], fill=(200, 0, 200), width=4)
        d.text(a, door["id"] + ":" + ">".join(door["rooms"]), fill=(120, 0, 120))
    for room in rooms.rooms:
        d.text(at(room["x"], room["y"]), "%s %.1f" % (room["id"], room["area"]), fill=(0, 0, 0))
    im.save(path)

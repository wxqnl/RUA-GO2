"""模拟房间的画面。几何与 src/field_demo.py 的点云一致，桌上多放了一台笔记本电脑和一个杯子。"""
import math

import numpy as np
from PIL import Image, ImageDraw

LAPTOP = (2.7, 1.28)                       # 屏幕底边中点，屏幕朝 -y，即朝走道
# 名称, 最小角, 最大角, 颜色
BOXES = [
    ("partition", (-2.0, -4.0, 0.0), (-1.95, -0.5, 2.4), (226, 214, 190)),
    ("partition", (-2.0, 0.5, 0.0), (-1.95, 4.0, 2.4), (226, 214, 190)),
    ("table", (2.0, 1.0, 0.72), (3.4, 1.8, 0.81), (150, 98, 58)),
    ("leg", (2.05, 1.05, 0.0), (2.11, 1.11, 0.72), (110, 72, 44)),
    ("leg", (3.29, 1.05, 0.0), (3.35, 1.11, 0.72), (110, 72, 44)),
    ("leg", (2.05, 1.69, 0.0), (2.11, 1.75, 0.72), (110, 72, 44)),
    ("leg", (3.29, 1.69, 0.0), (3.35, 1.75, 0.72), (110, 72, 44)),
    ("laptop-base", (2.52, 1.04, 0.81), (2.88, 1.28, 0.828), (70, 74, 80)),
    ("laptop-screen", (2.52, 1.28, 0.82), (2.88, 1.295, 1.06), (40, 42, 46)),
    ("mug", (3.08, 1.2, 0.81), (3.16, 1.28, 0.91), (214, 60, 52)),
]
ROOM = ((-6.0, -4.0, 0.0), (6.0, 4.0, 2.4))
WALLS = {"x-": (206, 216, 222), "x+": (198, 210, 196), "y-": (232, 224, 210), "y+": (208, 204, 220)}


def poster(kind, w, h):
    rng = np.random.default_rng(sum(map(ord, kind)))
    img = Image.new("RGB", (w, h), tuple(int(v) for v in rng.integers(150, 245, 3)))
    draw = ImageDraw.Draw(img)
    if kind == "window":
        draw.rectangle([0, 0, w, h], fill=(150, 196, 236))
        draw.polygon([(0, h), (0, h * .62), (w * .3, h * .45), (w * .55, h * .66), (w, h * .5), (w, h)], fill=(92, 138, 84))
        for x in (0, w // 2 - 4, w - 9):
            draw.rectangle([x, 0, x + 9, h], fill=(250, 250, 250))
        for y in (0, h // 2 - 4, h - 9):
            draw.rectangle([0, y, w, y + 9], fill=(250, 250, 250))
    elif kind == "screen":
        draw.rectangle([0, 0, w, h], fill=(28, 92, 200))
        draw.ellipse([w * .55, h * .1, w * 1.1, h * .9], fill=(70, 150, 240))
        draw.rectangle([w * .08, h * .12, w * .6, h * .74], fill=(246, 247, 250))
        for i in range(8):
            draw.rectangle([w * .12, h * (.2 + i * .06), w * (.3 + .25 * rng.random()), h * (.22 + i * .06)], fill=(60, 70, 90))
        draw.rectangle([0, h * .92, w, h], fill=(20, 26, 40))
    elif kind == "board":
        draw.rectangle([0, 0, w, h], fill=(248, 248, 246), outline=(120, 120, 120), width=8)
        for _ in range(26):
            x, y = rng.random() * w * .8 + w * .05, rng.random() * h * .8 + h * .08
            draw.line([x, y, x + rng.random() * w * .16, y + rng.random() * 10 - 5],
                      fill=[(30, 60, 160), (190, 40, 40), (30, 30, 30)][rng.integers(3)], width=5)
    else:
        for _ in range(34):
            x, y, r = rng.random() * w, rng.random() * h, 8 + rng.random() * w * .22
            color = tuple(int(v) for v in rng.integers(20, 250, 3))
            shape = draw.ellipse if rng.random() < .5 else draw.rectangle
            shape([x - r, y - r * .7, x + r, y + r * .7], fill=color)
    return np.asarray(img, np.float32)


# 贴图：墙面, 沿墙起点, 终点, 底高, 顶高, 图
DECALS = [
    ("x+", -2.6, -0.8, 0.7, 1.9, poster("window", 540, 360)),
    ("x+", 2.2, 3.4, 0.5, 1.7, poster("art-a", 360, 360)),
    ("y+", -0.8, 1.2, 0.6, 1.8, poster("board", 600, 360)),
    ("y+", 4.0, 5.2, 0.4, 1.9, poster("art-b", 360, 450)),
    ("y+", -5.4, -3.6, 0.6, 1.8, poster("art-c", 540, 360)),
    ("y-", 1.0, 3.0, 0.5, 1.7, poster("art-d", 600, 360)),
    ("y-", -5.0, -3.4, 0.7, 1.9, poster("window", 480, 360)),
    ("x-", -1.6, 0.6, 0.5, 1.8, poster("art-e", 660, 390)),
    ("x-", 1.8, 3.0, 0.4, 1.6, poster("art-f", 360, 360)),
    ("partition", -3.6, -1.6, 0.5, 1.8, poster("art-g", 600, 390)),
    ("partition", 1.2, 3.2, 0.5, 1.8, poster("board", 600, 390)),
]
SCREEN = poster("screen", 480, 320)


def noise(a, b, seed):
    n = np.sin(np.floor(a) * 127.1 + np.floor(b) * 311.7 + seed * 74.7) * 43758.5453
    return n - np.floor(n)


def paint(color, decals, along, z):
    for start, end, low, high, image in decals:
        inside = (along >= start) & (along < end) & (z >= low) & (z < high)
        if inside.any():
            h, w = image.shape[:2]
            col = ((along[inside] - start) / (end - start) * w).astype(int).clip(0, w - 1)
            row = ((high - z[inside]) / (high - low) * h).astype(int).clip(0, h - 1)
            color[inside] = image[row, col]


def render(T_map_cam, K, width, height):
    cols, rows = np.meshgrid(np.arange(width, dtype=np.float32) + .5, np.arange(height, dtype=np.float32) + .5)
    local = np.stack([(cols - K[0, 2]) / K[0, 0], (rows - K[1, 2]) / K[1, 1], np.ones_like(cols)], -1).reshape(-1, 3)
    ray = (local @ T_map_cam[:3, :3].T).astype(np.float32)
    ray[np.abs(ray) < 1e-6] = 1e-6
    origin = T_map_cam[:3, 3].astype(np.float32)
    inverse = 1 / ray

    lo, hi = (np.array(v, np.float32) for v in ROOM)
    exits = np.maximum((lo - origin) * inverse, (hi - origin) * inverse)
    axis = exits.argmin(1)
    best = exits[np.arange(len(ray)), axis]
    which = np.full(len(ray), -1)
    face = axis.copy()
    for i, (_, a, b, _) in enumerate(BOXES):
        t0 = (np.array(a, np.float32) - origin) * inverse
        t1 = (np.array(b, np.float32) - origin) * inverse
        near = np.minimum(t0, t1)
        enter, leave = near.max(1), np.maximum(t0, t1).min(1)
        hit = (enter < leave) & (enter > .02) & (enter < best)
        best[hit], which[hit], face[hit] = enter[hit], i, near.argmax(1)[hit]
    p = origin + ray * best[:, None]

    color = np.zeros((len(ray), 3), np.float32)
    shell = which < 0
    floor = shell & (axis == 2) & (ray[:, 2] < 0)
    x, y = p[floor, 0], p[floor, 1]
    plank = np.floor(y / .18)
    offset = noise(plank, plank * 0, 3) * 1.4
    board = np.floor((x + offset) / 1.4)
    tint = .72 + .34 * noise(plank, board, 1)
    grain = .94 + .12 * noise(x * 60, y * 300, 2)
    seam = ((y / .18) % 1 < .05) | (((x + offset) / 1.4) % 1 < .008)
    color[floor] = np.array([176, 132, 88], np.float32) * (tint * grain * np.where(seam, .5, 1))[:, None]
    color[shell & (axis == 2) & (ray[:, 2] >= 0)] = (238, 238, 234)

    for name, base in WALLS.items():
        k = "xy".index(name[0])
        side = shell & (axis == k) & ((ray[:, k] > 0) == (name[1] == "+"))
        if side.any():
            along, z = p[side, 1 - k], p[side, 2]
            part = np.array(base, np.float32) * (.95 + .07 * noise(along * 45, z * 45, 5))[:, None]
            part[z < .1] = (96, 88, 80)
            paint(part, [d[1:] for d in DECALS if d[0] == name], along, z)
            color[side] = part
    for i, (name, a, b, base) in enumerate(BOXES):
        side = which == i
        if not side.any():
            continue
        q, f = p[side], face[side]
        part = np.array(base, np.float32) * (.93 + .1 * noise(q[:, 0] * 40 + q[:, 1] * 40, q[:, 2] * 60, i))[:, None]
        if name == "partition":
            part[q[:, 2] < .1] = (96, 88, 80)
            paint(part, [d[1:] for d in DECALS if d[0] == name], np.where(f == 0, q[:, 1], -99), q[:, 2])
        elif name == "table":
            part *= (.86 + .25 * noise(q[:, 0] * 6, q[:, 1] * 70, 9))[:, None]
        elif name == "laptop-screen":
            front = (f == 1) & (ray[side][:, 1] > 0)
            u = np.where(front, q[:, 0], -99)
            paint(part, [(a[0] + .012, b[0] - .012, a[2] + .02, b[2] - .012, SCREEN)], u, q[:, 2])
        elif name == "laptop-base":
            key = (((q[:, 0] - a[0]) / .024) % 1 > .15) & (((q[:, 1] - a[1]) / .024) % 1 > .15) & (f == 2) & (q[:, 1] > 1.13)
            part[key] = (30, 32, 36)
        color[side] = part * np.choose(f, [.82, .92, 1.])[:, None]
    shade = 1 / (1 + .035 * best)
    return Image.fromarray((color * shade[:, None]).clip(0, 255).astype(np.uint8).reshape(height, width, 3))

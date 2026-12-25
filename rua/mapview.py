"""给模型的米制俯视图。所有站位来自当前占据栅格，不从彩色底图推断通行性。"""
import io
import json
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .explore import Explorer, HALF, LARGE_GAP, LEAST, NEAR, PARALLAX, large_gap
from .floor import FREE
from .geometry import wrap
from .native import route
from .space import CELL

# 在地图上标注所有缺口。达到一米连续遗漏时，不能仅凭模型说“够了”结束探索。


def coverage(robot, scene, floor, rooms, room):
    survey = Explorer(robot, rooms, list(scene.frames), {}, None, None, room)
    survey.measure(floor)
    return survey


def remaining(robot, scene, rooms, room):
    """按俯视图描述还需走近或补拍的地方，不假设地图朝向正北。"""
    area = coverage(robot, scene, scene.floor, rooms, room)
    points = area.visible(area.gaps()[0], scene.trail)
    if points:
        xy = (np.array(points) + .5) * CELL
    else:
        trail = np.asarray(scene.trail)
        xy = np.array([(x, y) for x, y, _ in area.spots(trail=scene.trail)
                       if not trail.size or np.min(np.linalg.norm(trail - (x, y), axis=1)) > NEAR])
    if not len(xy):
        return "房内边界还需复查，暂未找到可补拍的站位"
    rows, cols = np.nonzero(area.mine)
    center = rooms.center((rows.min()+rows.max())/2, (cols.min()+cols.max())/2)
    a, b = (xy - center).T
    sides = np.rint(np.arctan2(b, a) * 4 / math.pi).astype(int) % 8
    sides[np.hypot(a, b) < .5] = 8
    counts = np.bincount(sides, minlength=9)
    names = ("右侧", "右上方", "上方", "左上方", "左侧", "左下方", "下方", "右下方", "中间")
    return "主要还要核对地图上这一区域的" + "和".join(names[i] for i in np.argsort(-counts)[:2] if counts[i])


def candidates(survey, pose, trail, limit=6):
    """最大化新增视野。薄弱面必须能拉开视角，方向相近的站位不重复推荐。"""
    missed, weak = survey.gaps()
    if not pose or not (missed or weak):
        return []
    points = (np.array(missed + weak) + .5) * CELL
    observations = np.array([survey.angles[k] for k in weak]).reshape(-1, 3)
    endpoints = observations[:, :1] + observations[:, 1:]

    def different(rays, refs):
        return np.any(np.cos(rays[:, None] - refs) <= math.cos(PARALLAX), axis=1)

    n = len(missed)
    angles = np.arange(-math.pi, math.pi, math.pi / 12)
    ranked = []
    for x, y, far in survey.spots(pose, trail):
        # 途中复查只在本站转拍。原先分别估算两站的直线绕路量，
        # 两站串起来、再绕过家具，可能比直接去下一站多走几米。
        if survey.next_station is not None and math.dist(pose[:2], (x, y)) > .12:
            continue
        if survey.floor.value(x, y) != FREE or not survey.floor.safe[survey.floor.index(x, y)] or any(
                math.dist((x, y), p) < .35 for p in survey.unreachable):
            continue
        origin = np.array([x, y])
        delta = points - origin
        yaw = np.arctan2(delta[:, 1], delta[:, 0])
        hit = survey.sees(origin, points, near=.7)
        hit[n:] &= different(yaw[n:], endpoints)
        if not hit.any():
            continue
        inside = (np.cos(angles[:, None] - yaw) > math.cos(HALF - .15)) & hit
        score = inside.sum(1) + inside[:, :n].sum(1) * 5
        for i in np.argsort(-score)[:2]:
            if score[i] < 3:
                break
            angle = float(angles[i])
            if any(math.dist((x, y), p[:2]) < .5 and abs(wrap(angle - p[2])) < HALF for p in survey.attempted):
                continue
            lens = origin + .33 * np.array([math.cos(angle), math.sin(angle)])
            pick = np.flatnonzero(inside[i])
            way = points[pick] - lens
            rays = np.arctan2(way[:, 1], way[:, 0])
            ok = survey.sees(lens, points[pick]) & (np.cos(rays - angle) > math.cos(HALF))
            later = pick >= n
            ok[later] &= different(rays[later], endpoints[pick[later] - n])
            if ok.any():
                unseen = int((pick[ok] < n).sum())
                gain = int(ok.sum()) + 5 * unseen
                # 不为几格已有照片的边缘往返整个房间。未见区域仍全部参与排序。
                if not unseen and gain / (1 + .15 * far) < 3:
                    continue
                ranked.append((gain / (1 + .45 * far), x, y, angle, set(pick[ok].tolist())))
    out, covered = [], set()
    for _, x, y, yaw, hits in sorted(ranked, key=lambda r: -r[0]):
        if len(hits - covered) < 2 or any(
                math.hypot(x-p["x"], y-p["y"]) < .6 and abs(wrap(yaw-p["yaw"])) < HALF for p in out):
            continue
        try:
            plan = survey.path(pose[:2], (x, y), trail)
        except route.CommandError:
            continue
        if not survey.floor.clear_path(plan["path"], trail):
            continue
        fresh = sum(i < n for i in hits)
        reason = "、".join(part for part in (
            "补拍未见区域约%.1f米" % (fresh * CELL) if fresh else "",
            "换角度拍约%.1f米" % ((len(hits)-fresh) * CELL) if len(hits) > fresh else "") if part)
        direction = ("东", "东北", "北", "西北", "西", "西南", "南", "东南")[round(yaw * 4 / math.pi) % 8]
        reason = "向%s，%s" % (direction, reason)
        out.append(dict(id="s%d" % (len(out)+1), room=survey.room, x=round(x, 4), y=round(y, 4), yaw=round(yaw, 3),
                        path_m=round(plan["length"], 2), unseen_cells=fresh,
                        added_cells=sum(i < n for i in hits-covered), why=reason))
        covered.update(hits)
        if len(out) == limit:
            break
    return out


def font(size):
    for name in ("/System/Library/Fonts/STHeiti Medium.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                 "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size, index=2 if "NotoSansCJK" in name else 0)
        except OSError:
            pass
    return ImageFont.load_default(size)


def render(scene, floor, rooms, pose, objects, spots, gaps=((), ()), focus=None, target=None, *, show_pending=False):
    """米制坐标转屏幕坐标。局部图保留候选站位，地图外的狗不画到错误位置。"""
    rows, cols = floor.cells.shape
    x0, y0 = floor.origin
    x1, y1 = x0 + cols * floor.res, y0 + rows * floor.res
    if target:
        x, y = target["x"], target["y"]
        radius = max([2.3] + [math.hypot(p["x"]-x, p["y"]-y)+.5 for p in spots])
        x0, y0, x1, y1 = x-radius, y-radius, x+radius, y+radius
    elif focus:
        key = next((k for k, v in rooms.names.items() if v == focus), None)
        if key is not None:
            r, c = np.nonzero(rooms.labels == key)
            if len(r):
                x0, y0 = rooms.center(r.min(), c.min())
                x1, y1 = rooms.center(r.max(), c.max())
                x0, y0, x1, y1 = x0-.6, y0-.6, x1+.6, y1+.6
    scale = 890 / max(1., x1-x0, y1-y0)
    w, h = max(570, round((x1-x0)*scale)+56), max(390, round((y1-y0)*scale)+56)
    left, top = (x0+x1-w/scale)/2, (y0+y1+h/scale)/2
    def xy(x, y):
        return round((x-left)*scale), round((top-y)*scale)
    def inside(x, y):
        return 0 <= x < w and 0 <= y < h
    def raster(image, x, y, res, sampling):
        return image.transform((w, h), Image.Transform.AFFINE,
                               (1/(scale*res), 0, (left-x)/res, 0, 1/(scale*res), (y-top)/res),
                               resample=sampling, fillcolor=(222, 227, 232))
    colors = np.array([[222, 227, 232], [249, 250, 248], [163, 141, 111], [59, 72, 84]], np.uint8)
    canvas = raster(Image.fromarray(colors[floor.cells[::-1]]), floor.origin[0], floor.origin[1]+rows*floor.res,
                    floor.res, Image.Resampling.NEAREST)
    if scene.data.get("generation"):
        root = scene.reconstruction
        try:
            info = json.loads((root / "top.json").read_text())
            with Image.open(root / "top.jpg") as photo:
                layer = raster(photo.convert("RGB"), info["x0"], info["y0"], info["res"], Image.Resampling.BILINEAR)
                canvas = Image.blend(canvas, layer, .56)
        except (OSError, KeyError, ValueError, TypeError, ZeroDivisionError):
            pass
    draw = ImageDraw.Draw(canvas, "RGBA")
    step = max(1, math.ceil(62/scale))
    grid = font(17)
    for x in range(math.ceil(left), math.ceil(left+w/scale), step):
        u, _ = xy(x, top)
        draw.line((u, 0, u, h), fill=(39, 65, 89, 65), width=1)
        draw.text((u, 5), str(x), font=grid, fill="#14263b", anchor="mt", stroke_width=2, stroke_fill="white")
    for y in range(math.floor(top), math.floor(top-h/scale), -step):
        _, v = xy(left, y)
        draw.line((0, v, w, v), fill=(39, 65, 89, 65), width=1)
        draw.text((4, v), str(y), font=grid, fill="#14263b", anchor="lm", stroke_width=2, stroke_fill="white")
    trail = [xy(*p[:2]) for p in list(scene.trail)]
    if len(trail) > 1:
        draw.line(trail, fill=(31, 98, 210, 155), width=3)
    for cells, color in zip(gaps, ("#f22d4d", "#ff9c00")):
        size = max(3, round(CELL*scale/2))
        for c, r in cells:
            a, b = xy((c+.5)*CELL, (r+.5)*CELL)
            draw.rectangle((a-size, b-size, a+size, b+size), fill=color)
    occupied, labels = [], []
    def pin(x, y, label, color, yaw=None, size=19):
        a, b = xy(x, y)
        if not inside(a, b):
            return
        occupied.append((a-8, b-8, a+8, b+8))
        labels.append((a, b, label, color, size))
        if yaw is not None:
            dx, dy = math.cos(yaw), -math.sin(yaw)
            occupied.append((a+19*dx-9, b+19*dy-9, a+19*dx+9, b+19*dy+9))
            draw.polygon([(a+25*dx, b+25*dy), (a-9*dy, b+9*dx), (a+9*dy, b-9*dx)], fill=color, outline="white")
        draw.ellipse((a-7, b-7, a+7, b+7), fill=color, outline="white", width=2)
    if pose:
        pin(*pose[:2], "Go2", "#1751ba", pose[2])
    if target:
        pin(target["x"], target["y"], target["id"]+" "+target["label"], "#a31159", size=23)
    for p in spots:
        pin(p["x"], p["y"], p["id"], "#006049", p["yaw"], 23)
    for d in rooms.doors:
        pin(d["x"], d["y"], "门"+d["id"], "#7050a6")
    for r in rooms.rooms:
        if "x" in r and (not focus or focus == r["id"]):
            pin(r["x"], r["y"], r["name"] or r["id"], "#36445a", size=24)
    for o in objects:
        weak = o.get("pending") or not o.get("confirmed", True)
        if o.get("invalid") or weak and not show_pending:
            continue
        if not target or o["id"] != target["id"]:
            label = o["id"]+" "+o["label"][:9] + (" 待核实" if weak else "")
            pin(o["x"], o["y"], label, "#90550b" if weak else "#243648", size=17)

    fonts = {size: font(size) for size in (17, 19, 23, 24)}
    boxes = []
    for a, b, text, color, size in labels:
        face = fonts[size]
        width, height = math.ceil(draw.textlength(text, font=face))+14, size+10
        offsets = [(i, j) for k in (12, 37, 65, 96, 132) for i, j in
                   ((k, -height/2), (-k-width, -height/2), (-width/2, -k-height), (-width/2, k),
                    (k, k), (-k-width, k), (k, -k-height), (-k-width, -k-height))]
        for i, j in offsets:
            u, v = round(a+i), round(b+j)
            if u < 23 or v < 23 or u+width >= w or v+height >= h:
                continue
            if any(u < right+2 and u+width+2 > l and v < bottom+2 and v+height+2 > t for l,t,right,bottom in occupied):
                continue
            box = (u, v, u+width, v+height)
            occupied.append(box)
            draw.line((a, b, u+width/2, v+height/2), fill=color, width=2)
            boxes.append((box, text, face, color))
            break
    for box, text, face, color in boxes:
        draw.rounded_rectangle(box, radius=6, fill=color, outline="white")
        draw.text(((box[0]+box[2])/2, (box[1]+box[3])/2), text, font=face, fill="white", anchor="mm")
    out = Image.new("RGB", (w, h+42), "white")
    out.paste(canvas)
    draw = ImageDraw.Draw(out)
    legend = [("米   X →   Y ↑", "#253748"), ("未拍到", "#e31e43"), ("单一视角", "#ce7000"),
              ("候选站位", "#006049"), ("行走轨迹", "#1751ba")]
    for i, (text, color) in enumerate(legend):
        draw.text((10+i*w/5, h+20), text, font=fonts[17], fill=color, anchor="lm")
    data = io.BytesIO()
    out.save(data, "JPEG", quality=92)
    return data.getvalue()

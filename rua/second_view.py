"""收尾时用实测深度挑单视角物体。补拍完成后在保存的雷达地图上定位。"""
import math
import time

import numpy as np

from .explore import DISTANCE_LIMIT, PARALLAX
from .geometry import Camera, bearing, project, wrap
from .native import route
from .recon import (STRUCTURE, detect_frames, group_views, observation, project_depth,
                    same_kind, unique_detections)

MAX_EXTRA = 3.
START_LIMIT = 2.5
MAX_ITEMS = 3


class Travel:
    """连续轨迹约每 0.2 秒取一次，较大位移立即计入，保留转身横移和折返。"""
    def __init__(self, pose):
        self.anchor = pose[:2] if pose is not None else None
        self.distance = 0.
        self.samples = 0
        self.when = None

    def track(self, sample):
        xy = sample[1:3]
        if not all(math.isfinite(q) for q in xy):
            return
        self.samples += 1
        if self.anchor is None:
            self.anchor = xy
        gap = math.dist(self.anchor, xy)
        if (gap >= .025 or self.when is None or sample[0]-self.when >= .18 or sample[0] <= self.when):
            self.distance += gap
            self.anchor = xy
            self.when = sample[0]


def measured(scene, frames, check):
    if not any(f.get("rgbd") for f in frames):
        return [None] * len(frames)
    try:
        from .rgbd import collect
    except ImportError:
        return [None] * len(frames)
    camera = Camera(scene.data["geometry"])
    w, h = frames[0]["w"], frames[0]["h"]
    cache = scene.root / "vggt" / "rgbd-extrinsic.json"
    cache.parent.mkdir(exist_ok=True)
    depths, _ = collect([scene.root/f["rgbd"] if f.get("rgbd") else None for f in frames],
                        [str(scene.root/f["file"]) for f in frames], camera.intrinsics(w, h),
                        (h//2, w//2), (w, h), cache, camera.g.get("d435_color"), check)
    return depths


def singles(scene, area, frames, predictions, depths, lidar, request, check):
    camera, floor = Camera(scene.data["geometry"]), area.floor
    views = []
    for frame, boxes, depth in zip(frames, predictions, depths):
        check()
        if not boxes or area.rooms.at(frame["x"], frame["y"]) != area.room:
            continue
        pose = camera.in_map(frame, floor.floor_z)
        h, w = depth.shape if depth is not None else (frame["h"]//2, frame["w"]//2)
        K = camera.intrinsics(w, h)
        source = "rgbd" if depth is not None else "lidar"
        if depth is None:
            if not len(lidar):
                continue
            depth = project_depth(lidar, pose, K, w, h)
        data = dict(depth=depth, pose=pose, K=K, source=source)
        current = []
        for box in boxes:
            if box.get("label") in STRUCTURE:
                continue
            v = observation(frame, data, box)
            if not v:
                continue
            a, b, c, d = v["box"]
            if source == "rgbd":
                # 带遮挡的小框中，最近的一小层往往是桌沿。以框内支撑最多的实测层选拍摄位置。
                crop = depth[int(b*h):math.ceil(d*h), int(a*w):math.ceil(c*w)]
                z = crop[crop > 0]
                hist, edges = np.histogram(z, np.arange(0., 5.11, .1))
                k = np.argmax(np.convolve(hist, np.ones(3), mode="same"))
                layer = z[(z >= edges[max(0, k-1)]) & (z < edges[min(k+2, len(hist))])]
                if len(layer) > v["support"]:
                    v.update(point=v["origin"] + v["ray"]*float(np.median(layer)), support=len(layer))
            if not floor.floor_z + .06 < v["point"][2] < floor.floor_z + 2.2:
                continue
            if area.rooms.seen_from(v["origin"], v["point"]) != area.room:
                continue
            distance = math.dist(v["point"], v["origin"])/np.linalg.norm(v["ray"])
            size = max((c-a)*w, (d-b)*h) * distance / K[0, 0]
            current.append(dict(v, room=area.room, size=size, detail=box.get("detail", False)))
        views.extend(unique_detections(current))
    selected = []
    for group in group_views(views):
        v = group[0]
        if len(group) > 1 or v["support"] < (6 if v["source"] == "lidar" else 20):
            continue
        if any(o.get("confirmed", True) and o.get("room") == area.room and same_kind(o["label"], v["label"])
               and math.dist((o["x"], o["y"], o["z"]), v["point"]) < .35
               for o in scene.data.get("objects", [])):
            continue
        if any(same_kind(u["label"], v["label"]) and math.dist(u["point"], v["point"]) < .35 for u in selected):
            continue
        selected.append(v)
    return sorted(selected, key=lambda v: (v["label"] not in request, v["size"] > .6,
                                           not v["detail"], -min(500, v["support"]), v["size"]))


def station(area, item, camera, size, budget):
    target = item["point"][:2]
    upper = camera.view_limits(*size)[0]
    above = item["point"][2] - area.floor.floor_z - camera.g["camera_height"]
    minimum = max(1., camera.g["camera_forward"] + above/max(.01, math.tan(upper)))
    original = bearing(item["origin"], target)
    options = []
    for x, y, far in area.spots(spacing=.1):
        gap = math.dist((x, y), target)
        yaw = bearing((x, y), target)
        angle = abs(wrap(yaw-original))
        if (far > budget + .15 or not minimum <= gap <= max(3.6, minimum+.5)
                or not PARALLAX+.06 < angle < math.radians(80)
                or math.dist((x, y), item["origin"][:2]) < .45):
            continue
        if not area.floor.sees((x, y), target, ignore=min(1.1, .5*gap)):
            continue
        cost = abs(gap - max(minimum+.22, 2.55)) + .16*far + .35*abs(angle-.55)
        options.append((cost, x, y, yaw))
    for _, x, y, yaw in sorted(options):
        try:
            plan = route.route(area.floor, area.robot.walked, area.robot.pose[:2], (x, y), aisles=getattr(area, "aisles", False) is True)
        except route.CommandError:
            continue
        if plan["length"] <= budget and area.floor.clear_path(plan["path"], area.robot.walked):
            return dict(room=area.room, x=x, y=y, yaw=yaw, why="换角度核对" + item["label"], raised=True)


def recheck(skills, area, item, camera, start, end, live=None):
    """只在新拍、确实能看见这个位置的独立视角中追问。框还需经过独立的深度核对。"""
    scene, check = skills.scene, skills.robot.check_halt
    shots = {}
    for i in range(start, end):
        f = scene.frames[i]
        w, h = f["w"], f["h"]
        pose = camera.in_map(f, area.floor.floor_z)
        eye = pose[:3, 3]
        ray = item["point"] - eye
        if math.dist(eye, item["origin"]) < .25 or (
                abs(ray @ item["ray"]) >= math.cos(PARALLAX)*np.linalg.norm(ray)*np.linalg.norm(item["ray"])):
            continue
        _, u, v, _ = project(np.array([item["point"]]), pose, camera.intrinsics(w, h), w, h)
        if len(u):
            shots[i] = float(u[0])/w, float(v[0])/h
    picks = sorted(shots, key=lambda i: math.dist(shots[i], (.5, .4)))[:3]
    if not picks:
        return
    def detect(query, indices):
        return detect_frames(scene, skills.vision, lambda *_: None, check, query, indices, {})

    if live:
        for i in picks:
            live.ask(scene.frames[i], item, shots[i])
        return
    missing = [i for i in picks if scene.frames[i]["file"] not in scene.previews]
    for i, boxes in zip(missing, detect("", missing)):
        scene.previews[scene.frames[i]["file"]] = boxes
    for i, boxes in zip(picks, detect(item["label"], picks)):
        f = scene.frames[i]
        u, v = shots[i]
        existing = scene.previews[f["file"]]
        for box in boxes:
            if not same_kind(box["label"], item["label"]):
                continue
            a, b, c, d = np.asarray(box["box"]) / np.tile([f["w"], f["h"]], 2)
            if a-.04 <= u <= c+.04 and b-.04 <= v <= d+.04:
                existing.append(dict(box, confirm=item["image"]))
                break


def complete(skills, area, recorder):
    scene, r = skills.scene, skills.robot
    first = recorder.first[0]
    frames = scene.frames[first:]
    if not frames or not hasattr(skills.vision, "detect"):
        return
    skills.progress("检查仅一个视角拍到的物体")
    live = getattr(recorder, "index", None)
    if live:
        depths = live.measure(frames, r.check_halt)
        preds = live.ready(frames)
    else:
        preds = detect_frames(scene, skills.vision, lambda msg, _: skills.progress(msg),
                              r.check_halt, "", list(range(first, len(scene.frames))), {})
        scene.previews.update((frame["file"], boxes) for frame, boxes in zip(frames, preds))
        depths = measured(scene, frames, r.check_halt)
    lidar = np.array(list(getattr(r, "cells", {}).values())).reshape(-1, 3)
    items = singles(scene, area, frames, preds, depths, lidar, skills.request, r.check_halt)
    skills.events.emit("single_views", call=skills.call, room=area.room,
                       items=[dict(label=v["label"], image=v["image"], support=v["support"],
                                   source=v["source"]) for v in items])
    key = area.room
    # 存在场景里，重新开始对话或回答“继续”都不能把同一间房的额度清零。
    extra_views = scene.data.setdefault("extra_views", {})
    count, used = extra_views.get(key, (0, 0.))
    if not items or count >= MAX_ITEMS or used >= START_LIMIT:
        return
    attempts = []
    recorder.resume()
    camera = Camera(scene.data["geometry"])
    size = frames[0]["w"], frames[0]["h"]
    original = area.options["max_m"]
    area.options["max_m"] = min(original, area.walked + MAX_EXTRA - used)
    try:
        for item in items:
            r.check_halt()
            budget = min(area.options["max_m"] - area.walked, START_LIMIT - used)
            if (count >= MAX_ITEMS or budget <= 0 or time.monotonic()-area.began > area.options["max_s"]
                    or area.stops >= area.options["max_stops"]
                    or len(scene.frames)-first >= recorder.options["max_frames"]):
                break
            spot = station(area, item, camera, size, budget)
            if not spot:
                continue
            count += 1
            area.stops += 1
            before, start = area.walked, len(scene.frames)
            spot.update(id="v%d" % count)
            trip = Travel(r.pose)
            r.watchers.append(trip.track)
            # 扫拍中的各次转向也要核对剩余额度，受阻重规划不能重新计费。
            area.extra_left = lambda: area.options["max_m"] - before - trip.distance
            try:
                done = area.visit(spot)
            except ValueError as error:
                if str(error) != DISTANCE_LIMIT:
                    raise
                done = False
            finally:
                area.extra_left = None
                r.watchers.remove(trip.track)
                if r.pose:
                    trip.track((0., *r.pose))
                if trip.samples < 2:
                    # 定位断流时不再尝试下一件。已发出的路段保守计入原计划额度。
                    trip.distance = max(area.walked-before, trip.distance)
                area.walked = before + trip.distance
                used += trip.distance
                extra_views[key] = count, used
            end = len(scene.frames)
            if done and end > start:
                attempts.append((item, start, end))
            skills.events.emit("second_view", call=skills.call, room=key, label=item["label"],
                               image=item["image"], distance=area.walked-before, total=used, ok=done,
                               frames=end-start, pose_samples=trip.samples)
            if trip.samples < 2:
                break
    finally:
        area.options["max_m"] = original
        recorder.stop()
    if attempts:
        recorder.develop(skills.progress)
        for item, start, end in attempts:
            recheck(skills, area, item, camera, start, end, live)

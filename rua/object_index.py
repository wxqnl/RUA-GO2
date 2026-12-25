"""用关键帧、同步深度和雷达做物体索引。持久化的是光学坐标，不保存旧地图系下的投影。"""
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .geometry import Camera, apply, invert
from .llm import ModelError
from .recon import (STRUCTURE, VISION_POOL, center_panel, consolidate, group_views,
                    merge_views, observation, only_fragments, project_depth, same_kind,
                    separated, unique_detections)


def resolve_object(objects, key):
    """包括已经合并的旧编号；不把查询字符串当成检测类别。"""
    key = str(key).strip().lower()
    return next((o for o in objects if o["id"] == key or key in o.get("aliases", ())), None)


class LiveIndex:
    """顺序取回稳定的原图，与行走并行识别。只有采集所属的任务可以采纳结果。"""
    def __init__(self, recorder, vision):
        self.recorder, self.vision = recorder, vision
        self.fetches = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rua-original")
        self.shots, self.jobs, self.depths, self.queries = {}, {}, {}, {}
        self.closed = False

    def submit(self, frame):
        key = frame["file"]
        if not self.closed and key not in self.shots and key not in self.jobs:
            self.shots[key] = self.fetches.submit(self._prepare, frame)

    def _prepare(self, frame):
        if self.closed:
            return
        lost = self.recorder.original(frame)
        key = frame["file"]
        if not self.closed:
            self.jobs[key] = VISION_POOL.submit(self.vision.detect, self.recorder.scene.root / key, "")
        return lost

    def develop(self):
        # 只同步相机取图，不在采集线程里等待视觉模型。
        lost = sum(bool(f.result()) for f in self.shots.values())
        self.shots.clear()
        return lost

    def ask(self, frame, item, xy):
        key = frame["file"]
        if key not in self.queries:
            job = VISION_POOL.submit(self.vision.detect, self.recorder.scene.root / key, item["label"])
            self.queries[key] = (job, item, xy)

    def ready(self, frames):
        cache = self.recorder.scene.previews
        for f in frames:
            key = f["file"]
            job = self.jobs.get(key)
            if key not in cache and job and job.done() and not job.cancelled():
                try:
                    cache[key] = list(job.result())
                except (ModelError, ValueError, OSError, TimeoutError):
                    continue
            if key in cache and key in self.queries and self.queries[key][0].done():
                query, item, (x, y) = self.queries.pop(key)
                try:
                    for box in query.result():
                        a, b, c, d = np.array(box["box"]) / np.tile([f["w"], f["h"]], 2)
                        if (same_kind(box["label"], item["label"]) and
                                a-.04 <= x <= c+.04 and b-.04 <= y <= d+.04):
                            cache[key].append(dict(box, confirm=item["image"]))
                            break
                except (ModelError, ValueError, OSError, TimeoutError):
                    continue
        return [cache.get(f["file"], []) for f in frames]

    def measure(self, frames, check):
        todo = [f for f in frames if f["file"] not in self.depths]
        if todo:
            images = measured(self.recorder.scene, todo, check)
            self.depths.update((f["file"], d) for f, d in zip(todo, images))
        return [self.depths[f["file"]] for f in frames]

    def close(self):
        self.closed = True
        self.fetches.shutdown(wait=True, cancel_futures=True)
        for f in self.jobs.values():
            f.cancel()
        for f, _, _ in self.queries.values():
            f.cancel()
        self.depths.clear()


def measured(scene, frames, check):
    """使用实测 D435i 与机头的多帧配准。缺测或标定不可靠时不伪造深度。"""
    if not any(f.get("rgbd") for f in frames):
        return [None] * len(frames)
    try:
        from .rgbd import collect
    except ImportError:
        return [None] * len(frames)
    camera = Camera(scene.data["geometry"])
    w, h = frames[0]["w"], frames[0]["h"]
    depths, _ = collect([scene.root/f["rgbd"] if f.get("rgbd") else None for f in frames],
                        [str(scene.root/f["file"]) for f in frames], camera.intrinsics(w, h),
                        (h//2, w//2), (w, h), scene.root / "rgbd-extrinsic.json",
                        camera.g.get("d435_color"), check)
    return depths


def center_depth(item, depth):
    """小框的边缘常贴着桌沿。中心有足够一致的实测点时，在该层取中位数。"""
    a, b, c, d = item["box"]
    if c-a > .25 or d-b > .2:
        return
    h, w = depth.shape
    dx, dy = .3*(c-a), .3*(d-b)
    core = depth[int((b+dy)*h):math.ceil((d-dy)*h), int((a+dx)*w):math.ceil((c-dx)*w)]
    z = core[core > 0]
    if len(z) < 12:
        return
    counts, bins = np.histogram(z, np.arange(0., 5.21, .05))
    k = np.argmax(np.convolve(counts, np.ones(3), mode="same"))
    center = bins[k]+.025
    if np.count_nonzero(np.abs(z-center) <= .085) < .5*len(z):
        return
    values = depth[int(b*h):math.ceil(d*h), int(a*w):math.ceil(c*w)]
    layer = values[np.abs(values-center) <= .085]
    if len(layer) >= max(20, .15*np.count_nonzero(values)):
        item.update(point=item["origin"] + item["ray"] * float(np.median(layer)), support=len(layer))


def observe(frame, boxes, depth, points, camera, floor_z):
    """先取同步测距，框中缺测或支撑不足再独立投影雷达。点和射线都存为相机系。"""
    pose = camera.in_map(frame, floor_z)
    h, w = depth.shape if depth is not None else (frame["h"]//2, frame["w"]//2)
    K = camera.intrinsics(w, h)
    direct = dict(depth=depth, pose=pose, K=K, source="rgbd")
    projected = None
    found = []
    for box in boxes:
        if box.get("label") in STRUCTURE:
            continue
        item = observation(frame, direct, box) if depth is not None else None
        if item:
            center_depth(item, depth)
        if (not item or item["support"] < 20) and len(points):
            if projected is None:
                projected = dict(depth=project_depth(points, pose, K, w, h), pose=pose, K=K, source="lidar")
            ref = observation(frame, projected, box)
            if ref and ref["support"] >= 6:
                item = ref
        if not item or item["support"] < (6 if item["source"] == "lidar" else 20):
            continue
        score = box.get("confidence", box.get("score"))
        if isinstance(score, (float, int)) and 0 <= score <= 1:
            item["confidence"] = float(score)
        if box.get("confirm"):
            item["confirm"] = box["confirm"]
        item["asked"] = bool(box.get("asked"))
        found.append(item)
    # 定向追问不能借普通框的身份绕过独立视角检查。
    normal = unique_detections([v for v in found if not v.get("confirm")])
    return [dict(image=v["image"], camera_point=apply(invert(pose), v["point"]).tolist(),
                 **{k: v[k] for k in ("source", "label", "support", "box", "asked", "raw_boxes", "confirm", "confidence") if k in v})
            for v in normal + [v for v in found if v.get("confirm")]]


def projected_views(scene, observations):
    camera = Camera(scene.data["geometry"])
    poses = {f["image"]: camera.in_map(f, scene.floor.floor_z) for f in scene.frames}
    spaces = scene.spaces()
    for obs in observations:
        pose = poses.get(obs["image"])
        if pose is None:
            continue
        p = np.asarray(obs["camera_point"])
        world = apply(pose, p)
        origin = pose[:3, 3]
        yield dict(obs, point=world, origin=origin, ray=(world-origin)/p[2],
                   room=spaces.seen_from(origin, world) if spaces else None)


def supported(views):
    originals = defaultdict(list)
    for v in views:
        if not v.get("confirm"):
            originals[v["image"]].append(v)
    return [v for v in views if not v.get("confirm") or any(
        v["room"] == u["room"] and same_kind(v["label"], u["label"]) and
        separated(u, v) and math.dist(v["point"], u["point"]) < .30
        for u in originals[v["confirm"]])]


def indexed_groups(scene):
    """归并只影响发布的编号。重投影时按原轨迹算深度，不混合不同面上的测距。"""
    groups = defaultdict(list)
    for v in projected_views(scene, scene.data.get("observations", ())):
        v["owner"] = v.pop("track", v["owner"])
        groups[v["owner"]].append(v)
    return groups


def track_item(group, key, points):
    item = merge_views(group, key)
    for obs, evidence in zip(group, item["evidence"], strict=True):
        if "confidence" in obs:
            evidence["confidence"] = obs["confidence"]
    center_panel(item, points)
    item["room"] = Counter(v["room"] for v in group).most_common(1)[0][0]
    return item


def rebase(scene, points=None):
    """只重投影已有观测并复核几何，不再请求识别。"""
    records = scene.data.get("observations")
    if not records or not scene.floor:
        return
    groups = indexed_groups(scene)
    if points is None:
        points = lidar(scene)
    from .inventory import refresh
    batch = {"observations": [dict(v, owner=v.get("track", v["owner"])) for v in records]}
    for name in ("objects", "pending"):
        batch[name] = [o for o in scene.data.get(name, []) if o["id"] not in groups]
    for key, group in groups.items():
        item = track_item(group, key, points)
        if item["views"] < 2:
            batch["pending"].append(dict(item, pending=True))
        else:
            batch["objects"].append(item)
    refresh(scene, points, batch=batch)


def lidar(scene):
    path = scene.root / "lidar.npy"
    return np.load(path, allow_pickle=False) if path.exists() else np.empty((0, 3))


def update(scene, frames, predictions, depths, check=lambda: None, missed=0):
    """合并本次采集。旧身份由所属观测绑定，整次成功后才替换物体表。"""
    points = lidar(scene)
    camera = Camera(scene.data["geometry"])
    new = []
    for f, boxes, d in zip(frames, predictions, depths, strict=True):
        check()
        if boxes:
            new.extend(observe(f, boxes, d, points, camera, scene.floor.floor_z))
    old = scene.data["objects"] + scene.data.get("pending", [])
    known = {o["id"]: o for o in old}
    prior = indexed_groups(scene)
    for key, owner in scene.data.get("aliases", {}).items():
        if key in prior and owner in known:
            known[key] = dict(known[owner], id=key)
    groups = list(prior.values())
    tracks = {id(g): known[k] for k, g in prior.items() if k in known}
    by_frame = defaultdict(list)
    for v in supported(list(projected_views(scene, new))):
        by_frame[v["image"]].append(v)
    additions = [v for group in by_frame.values() for v in unique_detections(group)]
    group_views(additions, groups)
    # 已发布编号各自保持绑定，避免扩建对同一批旧框重新分组。
    fresh = consolidate([g for g in groups if id(g) not in tracks], {})
    groups = list(prior.values()) + fresh
    number = max([scene.data.get("numbered", 0), *(int(k[1:]) for k in known if k[1:].isdigit())])
    objects, pending, records = [], [], []
    legacy = {k: o for k, o in known.items() if k not in prior}
    for g in sorted(groups, key=len, reverse=True):
        check()
        prev = tracks.get(id(g))
        if not prev and only_fragments(g, groups):
            continue
        item = track_item(g, None, points)
        room = item["room"]
        if not prev and item["z"] < scene.floor.floor_z-.05:
            continue
        # 旧格式没有相机点。保留原物体和证据，不用新的一帧覆盖它。
        if not prev and any(o.get("room") == room and same_kind(o["label"], item["label"])
                            and math.dist([o[k] for k in "xyz"], [item[k] for k in "xyz"]) < .3
                            for o in legacy.values()):
            continue
        if prev:
            ident = prev["id"]
        else:
            number += 1
            ident = ("u" if item["views"] < 2 else "o") + str(number)
        item["id"] = ident
        if item["views"] < 2:
            pending.append(dict(item, pending=True, certain=False))
        else:
            objects.append(item)
        records.extend(dict(owner=ident, **{k: v[k] for k in v if k not in
                            ("point", "origin", "ray", "room", "owner")}) for v in g)
    for o in legacy.values():
        (pending if o.get("pending") else objects).append(o)
    check()
    status = dict(frames=len(frames), missed=missed, observations=len(records),
                  rgbd=sum(d is not None for d in depths))
    from .inventory import refresh
    refresh(scene, points, check, batch=dict(objects=objects, pending=pending, observations=records,
                                             numbered=number, index_status=status))
    status["pending_labels"] = list(dict.fromkeys(
        o["label"] for o in scene.data["objects"] + scene.data["pending"]
        if not o["confirmed"] and not o.get("invalid")))[:12]
    scene.save()
    return status

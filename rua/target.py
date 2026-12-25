"""固定目标的查找与照片核对。地图、相机、视觉模型均只读。"""
import math
import base64
import json
import tempfile
from pathlib import Path
import re
import threading
import time

import numpy as np

from .geometry import Camera, apply, invert, wrap
from .llm import ModelError
from .link import LinkError
from .robot import Interrupted
from .recon import VISION_POOL, same_kind

ID = re.compile(r"[out]\d+", re.I)
LAPTOP = re.compile("笔记本电脑|笔电|手提电脑|笔记本|laptop", re.I)
MONITOR = re.compile("显示器|屏幕|显示屏|monitor", re.I)
SYNONYMS = (("盆栽", "绿植", "植物", "盆景", "花盆"), ("桌子", "办公桌", "书桌", "工作台", "电脑桌"),
            ("椅子", "椅", "转椅", "办公椅", "座椅", "凳子"), ("柜子", "文件柜", "储物柜", "书柜"))


def category(text):
    if LAPTOP.search(text):
        return "笔记本电脑"
    if MONITOR.search(text):
        return "显示器"
    return next((group[0] for group in SYNONYMS if text.endswith(group)), text)


def compatible(label, query):
    if not isinstance(label, str) or not label or ID.fullmatch(label):
        return False
    a, b = category(label), category(query)
    if b in ("笔记本电脑", "显示器"):
        return a == b
    return same_kind(a, b) or b == "电脑" and a in ("显示器", "笔记本电脑")


def labels(item):
    yield item["label"]
    yield from item.get("labels", ())
    for e in item.get("evidence", ()):
        if e.get("label"):
            yield e["label"]
        for box in e.get("raw_boxes", ()):
            if isinstance(box, dict) and box.get("label"):
                yield box["label"]


def reliable(o):
    return o.get("certain") and o.get("confirmed", True) and not o.get("pending") and o.get("views", 2) >= 2


def conflicting_device(item, query):
    """旧框里的误识别不能把已定类的显示器变成笔记本，反之亦然。"""
    return {category(query), category(item["label"])} == {"显示器", "笔记本电脑"}


def lookup(data, name, room=None, temporary=()):
    name = name.strip()
    items = [o for group in (data["objects"], data.get("pending", []), temporary)
             for o in group if not o.get("invalid") and not ID.fullmatch(o["label"])]
    if ID.fullmatch(name):
        key = name.lower()
        key = data.get("aliases", {}).get(key, key)
        return [o for o in items if o["id"] == key or key in o.get("aliases", ())]
    extra = {}
    for observation in data.get("observations", ()):
        extra.setdefault(observation["owner"], set()).add(observation["label"])
    ranked = []
    for o in items:
        if room and room != o.get("room"):
            continue
        if conflicting_device(o, name):
            continue
        if (any(compatible(v, name) for v in labels(o)) or
                any(compatible(v, name) for v in extra.get(o["id"], ()))):
            rank = 0
        elif category(name) in ("笔记本电脑", "显示器") and o["label"] == "电脑":
            rank = 1
        elif category(name) not in ("笔记本电脑", "显示器") and name in o["label"]:
            rank = 1
        else:
            continue
        ranked.append((rank, o))
    return [o for _, o in sorted(ranked, key=lambda p: (p[0], not reliable(p[1]),
                                                         -p[1].get("views", 0)))]


def search(scene, vision, query, room, check):
    """按相关画面、视角多样性选至多四张。只生成任务内可用的临时编号。"""
    from .object_index import lidar, observe, projected_views
    from .recon import group_views, merge_views
    if ID.fullmatch(query) or not scene.frames:
        return []
    score = {}
    for o in scene.data["objects"]:
        for v in o["evidence"]:
            score[v["image"]] = score.get(v["image"], 0) + (6 if set(o["label"]) & set(query) else 1)
    spaces = scene.spaces()
    def rank(f):
        return (bool(room and spaces.at(f["x"], f["y"]) == room), score.get(f["image"], 0))
    chosen = []
    for f in sorted(scene.frames, key=rank, reverse=True):
        if all(math.hypot(f["x"]-k["x"], f["y"]-k["y"]) > .65 or
               abs(wrap(f["yaw"]-k["yaw"])) > .8 for k in chosen):
            chosen.append(f)
        if len(chosen) == 4:
            break
    jobs = [(f, VISION_POOL.submit(vision.detect, scene.root/f["file"])) for f in chosen]
    groups = []
    points, camera = lidar(scene), Camera(scene.data["geometry"])
    try:
        observations = []
        for f, job in jobs:
            while not job.done():
                check()
                time.sleep(.05)
            check()
            boxes = [b for b in job.result() if compatible(b["label"], query)]
            observations.extend(observe(f, boxes, None, points, camera, scene.floor.floor_z))
        group_views(list(projected_views(scene, observations)), groups)
    finally:
        for _, job in jobs:
            job.cancel()
    return [dict(merge_views(g, "t%d" % i), room=g[0]["room"], pending=True, certain=False)
            for i, g in enumerate(groups, 1)]


def projection(scene, item, pose, packet):
    """归一化成像坐标和距离。允许高处物体的下半截仍在画面上沿。"""
    lens = Camera(scene.data["geometry"])
    frame = dict(zip(("x", "y", "yaw"), pose))
    tilt = (packet.get("telemetry") or {}).get("rpy")
    if tilt and all(isinstance(x, (float, int)) for x in tilt[:2]) and len(tilt) >= 2:
        frame.update(roll=tilt[0], pitch=tilt[1])
    w, h = (packet["camera"][k] for k in ("w", "h"))
    p = apply(invert(lens.in_map(frame, scene.floor.floor_z)), np.array([item[k] for k in "xyz"]))
    if not .12 < p[2] < 4.5:
        return
    u, v, z = lens.intrinsics(w, h) @ p
    return float(u/z/w), float(v/z/h), float(z)


def aligned(box, projected, camera):
    if projected is None:
        return False
    u, v, depth = projected
    x, y, a, b = (c / camera[k] for c, k in zip(box, "whwh"))
    tol = min(.12, .035 + .065/depth)
    return x-tol <= u <= a+tol and y-2*tol <= v <= b+2*tol


def outside_height(scene, item, pose, packet):
    """仅在光轴前方且横向在画幅内时，允许以高度解释不可见。"""
    if not isinstance(packet,dict) or not pose:
        return False
    camera = packet.get("camera",{})
    if not (camera.get("w") and camera.get("h")):
        return False
    p = projection(scene,item,pose,packet)
    return bool(p and 0 <= p[0] < 1 and (p[1] < 0 or p[1] >= 1))


def inspect_region(vision, path, projected):
    """只传照片中的局部，不把查询词、物体编号或历史对话交给识别器。"""
    from io import BytesIO
    from PIL import Image
    from .llm import DETECTIONS, parse_boxes
    with Image.open(path) as im:
        w, h = im.size
        rw, rh = max(1, int(w*.36)), max(1, int(h*.56))
        left = max(0, min(w-rw, round(projected[0]*w-rw*.5)))
        top = max(0, min(h-rh, round(projected[1]*h-rh*.5)))
        data = BytesIO()
        im.crop((left, top, left+rw, top+rh)).convert("RGB").save(data, "JPEG", quality=95)
    question = ("仔细看照片中间的物体和相邻的物体，写出最多三个最明确、具体的中文类别名。区分物体和放置它的家具。"
                "看不清不猜。box 只框可见部分，按[左,上,右,下]，%s。" %
                ("归一化到 0–1000" if vision.norm else "以原图绝对像素为单位"))
    out = vision.inspect([data.getvalue()], question, DETECTIONS, 190)
    boxes = parse_boxes(json.dumps(out), path, vision.norm, (rw,rh))
    for b in boxes:
        b["box"] = [v+t for v,t in zip(b["box"], (left,top,left,top))]
    return boxes, dict(w=w, h=h)


def read(vision, path, label, projected=None):
    """局部认不出时再看全图。两次都先辨认、后比对。"""
    from .llm import OpenAICompatible
    if isinstance(vision, OpenAICompatible) and vision.details and projected and projected[2] > 0:
        try:
            boxes, camera = inspect_region(vision, path, projected)
            if any(compatible(b["label"], label) and aligned(b["box"], projected, camera) for b in boxes):
                return boxes
        except (ModelError, OSError, ValueError):
            pass
    return vision.detect(path)


def corroborate(scene, vision, item):
    """单帧候选先复读原框。证据不足不删除编号，也不把同一张照片算成第二次观测。"""
    from .llm import OpenAICompatible
    if not isinstance(vision, OpenAICompatible) or not vision.details or not item.get("pending"):
        return True
    for e in item.get("evidence", ()):
        box = e.get("box")
        frame = next((f for f in scene.frames if f["image"] == e.get("image")), None)
        if not frame or not box or len(box) != 4:
            continue
        x,y,a,b = box
        point = ((x+a)/2, (y+b)/2, 2.)
        boxes, camera = inspect_region(vision, scene.root/frame["file"], point)
        if any(compatible(row["label"], item["label"]) and aligned(row["box"], point, camera) for row in boxes):
            return True
    return False


def view_packet(robot):
    """停稳后为识别保留同一曝光的原图编号。先取深度，避免慢模型返回时帧已被覆盖。"""
    if not hasattr(robot, "depth"):
        return robot.photo()
    packet = dict(robot.photo(full=False))
    key = packet.get("rgbd_key") or (packet.get("k") if packet.get("rgbd") else None)
    if not key:
        return packet
    try:
        if packet.get("k"):
            robot.keep(key)
            raw = robot.original(key)
            w, h = robot.straighten.size
            packet["camera"] = dict(packet["camera"], w=w, h=h, jpeg=base64.b64encode(raw).decode())
        depth = robot.depth(key)
        if depth and depth.get("source") == "camera" and abs(depth["dt"]) <= .04:
            packet["pair"] = depth
    except Interrupted:
        raise
    except (OSError, ValueError, LinkError, KeyError, TypeError):
        pass
    return packet


def remeasure(s, item, box, packet, image):
    """只修正同一张照片里有独立深度支撑的唯一匹配。配准、时序或归属不可靠时保留旧记录。"""
    if not packet.get("pair") or item not in s.scene.data["objects"] + s.scene.data.get("pending", []):
        return
    scene = s.scene
    pose = s.robot.pose_at(packet["at"])
    if not pose or pose[3] > .20 or not s.robot.located or not s.on_map():
        return
    try:
        from .rgbd import collect
        from .object_index import observe
        w,h = (packet["camera"][k] for k in ("w","h"))
        camera = Camera(scene.data["geometry"])
        tilt = (packet.get("telemetry") or {}).get("rpy") or (0.,0.)
        frame = dict(image=image, x=pose[0], y=pose[1], yaw=pose[2], roll=tilt[0], pitch=tilt[1], w=w,h=h)
        # 旧图将同一相机的标定保存在 vggt 子目录。collect 会验证标定签名和残差。
        cache = scene.root/"live-rgbd-extrinsic.json"
        if not cache.exists():
            cache = scene.root/"rgbd-extrinsic.json"
        if not cache.exists() and (scene.root/"vggt"/"rgbd-extrinsic.json").is_file():
            cache = scene.root/"vggt"/"rgbd-extrinsic.json"
        with tempfile.TemporaryDirectory() as tmp:
            pair = Path(tmp)/"pair.json"
            pair.write_text(json.dumps(packet["pair"]))
            depths, _ = collect([pair],[str(s.events.images[image])],camera.intrinsics(w,h),(h//2,w//2),
                                (w,h),cache,camera.g.get("d435_color"),s.robot.check_halt)
            if depths[0] is None and not camera.g.get("d435_color"):
                # 旧版有时按缩放后的重建分辨率保存外参。只能用原分辨率的实拍对重新估计。
                saved = [f for f in scene.frames if f.get("rgbd") and (f["w"],f["h"]) == (w,h)]
                if len(saved) >= 4:
                    batch = [saved[i] for i in np.linspace(0,len(saved)-1,min(len(saved),20),dtype=int)]
                    depths, _ = collect([pair]+[scene.root/f["rgbd"] for f in batch],
                                        [str(s.events.images[image])]+[str(scene.root/f["file"]) for f in batch],
                                        camera.intrinsics(w,h),(h//2,w//2),(w,h),
                                        scene.root/"live-rgbd-extrinsic.json",None,s.robot.check_halt)
        if depths[0] is None:
            return
        rows = observe(frame, [box], depths[0], [], camera, scene.floor.floor_z)
        if len(rows) != 1 or rows[0]["support"] < 40:
            return
        from .geometry import backproject
        from . import inventory
        transform = camera.in_map(frame, scene.floor.floor_z)
        pt = apply(transform,np.asarray(rows[0]["camera_point"]))
        depth = depths[0]
        a,b,c,d = [int(v/2) for v in box["box"]]
        mask = np.zeros_like(depth,dtype=bool)
        mask[b:d,a:c] = depth[b:d,a:c] > 0
        # 同一框里有前后两层时，最近的峰可能是遮挡物。多视角投票只从本次实测点中选。
        if len(item.get("evidence",())) >= 2 and np.ptp(np.percentile(depth[mask], [10,90])) > .35:
            cloud,_,_ = backproject(depth,camera.intrinsics(depth.shape[1],depth.shape[0]),transform,mask)
            fit = dict(item)
            # 旧图若有两个同类标点压在同一遮挡物上，可以借相邻记录的独立视线核对。
            # 只有两个标点的投影都落在当前识别框内才借用，绝不在此改变编号或合并实物。
            fit["evidence"] = list(item.get("evidence", ()))
            for peer in scene.data["objects"]:
                if (peer["id"] != item["id"] and compatible(peer.get("label"),item["label"])
                        and math.dist(inventory.xyz(peer)[:2],inventory.xyz(item)[:2]) < .12
                        and aligned(box["box"],projection(scene,peer,pose,packet),packet["camera"])):
                    fit["evidence"].extend(peer.get("evidence", ()))
            support = inventory.support(fit, inventory.geometry(scene), cloud, conflict=True)
            if support.get("votes", 0) < 2 or not support.get("correction_m"):
                return
            pt = inventory.xyz(fit)
            rows[0].update(camera_point=apply(invert(transform),pt).tolist(), votes=support["votes"])
        if np.isfinite(pt).all():
            revise(s, item, list(map(float,pt)), image, frame, rows[0])
    except Interrupted:
        raise
    except (OSError, ValueError, KeyError, TypeError, ImportError, IndexError, np.linalg.LinAlgError) as exc:
        s.events.emit("note", text="本次深度核对不可用，保留原标点（%s）。" % type(exc).__name__)


def revise(s, item, xyz, image, frame, measurement):
    before = [item[k] for k in "xyz"]
    shift = math.dist(before[:2], xyz[:2])
    if shift <= .30:
        return
    scene = s.scene
    if (item.get("room") and scene.spaces().at(*xyz[:2]) not in (None,item["room"])):
        return
    if any(other["id"] != item["id"] and compatible(other["label"],item["label"]) and
           math.dist((other["x"],other["y"]),xyz[:2]) < shift and
           math.dist((other["x"],other["y"]),before[:2]) > .25 for other in scene.data["objects"]):
        return
    s.robot.check_halt()
    if not s.on_map() or s.robot.status.get("map_revision") != scene.data["revision"]:
        return
    old = item.copy()
    item.update(zip("xyz",xyz))
    item["live_measurement"] = dict(previous=before, frame=frame, observation=measurement,
                                    revision=scene.data["revision"], event_image=image)
    try:
        scene.save()
    except Exception:
        item.clear()
        item.update(old)
        raise
    s.stations.clear()
    s.events.emit("target_update", target=item["id"], previous=before, xyz=xyz, image=image, shift=shift)
    s.events.emit("note", text="同步深度显示%s的标点相差 %.2f 米，已更新位置，接下来按新位置规划。" %
                  (item["label"],shift))


def approach(scene, obj, start, visible_at):
    """俯视镜头上沿为高处物件留出行走俯仰余量。优先沿原先看见它的方向进入。"""
    xy = obj["x"], obj["y"]
    least = min(3.15, max(visible_at+.32, min(2.65, visible_at+.70)))
    # 近处小目标给转身时的俯仰多留余量。更远的高目标优先减少迂回。
    close = least-visible_at > .4
    spots = scene.floor.standing(xy, least, least+.85, least+(.25 if close else .29), start, 48 if close else 32,
                                 scene.support(obj))
    spots = [p for p in spots if scene.spaces().at(*p) == obj.get("room")]
    images = {e["image"] for e in obj["evidence"]}
    old = [(f["x"], f["y"]) for f in scene.frames if f["image"] in images]
    if len(spots) < 5:
        least = min(least, visible_at+.32)
        spots += [p for p in scene.floor.standing(xy, least, least+.85, least+.29, start, 32, scene.support(obj))
                  if scene.spaces().at(*p) == obj.get("room")]
    # 转弯处需要留出前冲量。起点已在目标脚下时，绕到最近的可见方向即可。
    costs = {p: min((math.dist(p, q) for q in old), default=0.) if close else 0. for p in spots}
    return xy, least, costs


class Verification:
    """在可见时异步取证。后台线程只处理自己的新图，永远不发布到下一次任务。"""
    def __init__(self, skills, obj, label):
        self.skills, self.obj, self.label = skills, obj, label
        self.robot = skills.robot
        self.support = skills.scene.support(obj)
        self.closed = threading.Event()
        self.shots = []
        self.worker = threading.Thread(target=self.run, daemon=True, name="rua-target")

    def add(self, packet, projected, phase):
        image = self.skills.events.photo(packet)
        path = self.skills.events.images[image]
        if phase == "arrival":
            # 到站照片只作说明。已知标点不因遮挡而反复问模型。
            job = VISION_POOL.submit(self.skills.vision.detect, path)
        else:
            job = VISION_POOL.submit(read, self.skills.vision, path, self.label, projected)
        self.shots.append((image, packet["camera"], projected, phase, job))
        return image

    def run(self):
        last, stamp = None, time.monotonic()
        while not self.closed.wait(.045) and len(self.shots) < 3:
            packet = self.robot.latest
            if not packet or packet["at"] <= stamp:
                continue
            pose = self.robot.pose_at(packet["at"])
            if not pose:
                continue
            stamp = packet["at"]
            if pose[3] > 1.3 or last and (math.dist(last[:2], pose[:2]) < .48
                                           and abs(wrap(last[2]-pose[2])) < .42):
                continue
            p = projection(self.skills.scene, self.obj, pose, packet)
            if p and .06 < p[0] < .94 and -.10 < p[1] < 1 and p[2] < 3.8:
                if not self.skills.scene.floor.sees(pose[:2], (self.obj["x"], self.obj["y"]),
                                                    support=self.support):
                    continue
                self.add(packet, p, "enroute")
                last = pose

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, kind, error, tb):
        self.closed.set()
        self.worker.join()
        if kind:
            for *_, job in self.shots:
                job.cancel()

    def finish(self, packet, pose):
        camera = packet["camera"]
        projected = (projection(self.skills.scene, self.obj, pose, packet)
                     if camera.get("w") and camera.get("h") else None)
        image = self.add(packet, projected, "arrival")
        proof = None
        try:
            for key, camera, p, phase, job in self.shots:
                while not job.done():
                    self.robot.check_halt()
                    time.sleep(.05)
                try:
                    boxes = job.result()
                except (OSError, ValueError, ModelError, TimeoutError):
                    boxes = []
                match = next((b for b in boxes if compatible(b["label"], self.label)
                              and aligned(b["box"], p, camera)
                              and (category(self.label) not in ("显示器", "笔记本电脑")
                                   or (b["box"][2]-b["box"][0])/camera["w"] < min(.8, .6/p[2]))), None)
                self.skills.events.emit("target_photo", call=self.skills.call, target=self.obj["id"],
                                        phase=phase, image=key, expected=p, matched=bool(match), match=match, boxes=boxes)
                if match:
                    proof = dict(target=self.obj["id"], phase=phase, image=key, label=match["label"])
        finally:
            for *_, job in self.shots:
                job.cancel()
        return image, proof

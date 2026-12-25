"""场景只在地图保存后发布。重建产物先写入新目录，再原子切换清单。"""
import json
import secrets
import time
import zlib

import numpy as np

from .config import atomic, write_private
from .floor import Floor
from .space import Rooms, corrected


def new_id():
    return time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(5)


class Scene:
    def __init__(self, root, data):
        self.root, self.data = root, data
        self.frames = data["frames"]
        self._published_objects = data.get("objects")
        self.previews = {}  # 仅复用本次采集的识别框，持久化观测以关键帧相机系为准。
        self.floor = self.layout = None
        if (root / "floor.json").exists():
            self.floor = Floor(json.loads((root / "floor.json").read_text()))

    @classmethod
    def create(cls, config, label):
        key = new_id()
        root = config.scenes / key
        (root / "frames").mkdir(mode=0o700, parents=True)
        return cls(root, dict(id=key, label=label, frames=[], places=[], objects=[], recon=None,
                              map=None, revision=None, geometry=config["geometry"].copy()))

    @classmethod
    def latest(cls, config):
        for file in sorted(config.scenes.glob("*/scene.json"), key=lambda f: f.stat().st_mtime_ns, reverse=True):
            try:
                data = json.loads(file.read_text())
                if not data.get("stowed"):
                    return cls(file.parent, data)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, zlib.error):
                continue
        return None

    @classmethod
    def shelf(cls, config):
        """收起来的地图，新的在前。"""
        found = []
        for file in sorted(config.scenes.glob("*/scene.json"), reverse=True):
            try:
                data = json.loads(file.read_text())
                if data.get("stowed") and data.get("map"):
                    found.append(cls(file.parent, data))
            except (OSError, ValueError, KeyError, TypeError, AttributeError, zlib.error):
                continue
        return found

    @classmethod
    def stow(cls, config):
        """把正在用的地图都收起来，下次从空地图开始。只做记号，文件不动，随时能找回。"""
        while scene := cls.latest(config):
            scene.data["stowed"] = True
            scene.save()

    def unstow(self):
        self.data.pop("stowed", None)
        self.save()

    def place(self, name, pose):
        places = self.data["places"]
        if any(p["name"] == name for p in places):
            raise ValueError("已有同名地点，请换一个名称")
        places.append(dict(id="p%d" % (len(places) + 1), name=name, x=pose[0], y=pose[1], yaw=pose[2]))

    def spaces(self):
        """平面图上的房间划分；还没有地图时为 None。"""
        if self.floor and not self.layout:
            self.layout = Rooms(self.data).update(self.floor)
        return self.layout

    def object_by_id(self, key):
        from .object_index import resolve_object
        return resolve_object(self.data["objects"], key) or resolve_object(self.data.get("pending", []), key)

    def approach_stations(self, item, start, far=3.):
        """近站位不可用时，按距目标的距离返回有转身和停车余量的同室可见站位。
        调用者仍要逐条核验路线，并按到达后的实测距离报告。
        """
        from .native.driver import VENDOR_STOP
        floor, spaces = self.floor, self.spaces()
        target = item["x"], item["y"]
        room = item.get("room") or spaces.at(*target)
        support = self.support(item)
        # 先按格心粗筛，再在候选格内细分，避免漏掉只在格角可见的近站位。
        rows, cols = np.nonzero(floor.safe)
        xs, ys = floor.center(rows, cols)
        nearby = np.hypot(xs-target[0], ys-target[1]) <= far + floor.res
        offsets = np.arange(-1, 2)*(.48*floor.res)
        xs = (xs[nearby, None] + np.repeat(offsets, 3)).ravel()
        ys = (ys[nearby, None] + np.tile(offsets, 3)).ravel()
        gap = np.hypot(xs-target[0], ys-target[1])
        keep = np.flatnonzero((gap >= .48) & (gap <= far))
        order = np.lexsort((np.hypot(xs[keep]-start[0], ys[keep]-start[1]), gap[keep]))
        choices = []
        for k in keep[order]:
            spot = float(xs[k]), float(ys[k])
            if room and spaces.at(*spot) != room:
                continue
            if any(np.hypot(spot[0]-x, spot[1]-y) < .25 for x, y in choices):
                continue
            if floor.clearance(*spot, VENDOR_STOP) and floor.sees(spot, target, support=support):
                choices.append(spot)
                if len(choices) >= 12:
                    break
        return choices

    def depth_anchor(self, item):
        """稠密深度与稀疏雷达分歧时，选站还需兼顾支撑点多的观测。"""
        evidence = item.get("evidence", [])
        if item.get("certain") or len(evidence) < 2:
            return
        best = max(evidence, key=lambda v: v.get("samples", 0))
        if best.get("samples", 0) < 30 or best["samples"] < 4*min(v.get("samples", 0) for v in evidence):
            return
        if "observations" in self.data:
            from .object_index import projected_views
            records = [v for v in self.data["observations"] if v["owner"] == item["id"] and v["image"] == best["image"]]
            for v in projected_views(self, records):
                return v["point"][:2]
            return
        if not self.data.get("generation"):
            return
        file = self.reconstruction / "views.json"
        if file.exists():
            for v in json.loads(file.read_text()):
                if v["image"] == best["image"] and v["box"] == best["box"]:
                    return v["point"][:2]

    def support(self, item):
        path = self.root / "lidar.npy"
        if path.exists() and item["z"] > self.floor.floor_z + .4:
            return self.floor.support(np.load(path, allow_pickle=False), item["z"])

    def drop(self, frames, trail):
        """放弃这次新采的画面和轨迹。"""
        for frame in self.frames[frames:]:
            self.previews.pop(frame["file"], None)
        del self.frames[frames:], self.data.setdefault("trail", [])[trail:]

    def refit(self, frames, trail, fixes):
        """存图时各圈雷达重新对齐过，这次拍的照片和走过的轨迹跟着改，和点云还是一套。"""
        for f in self.frames[frames:]:
            if "depth_pose" in f:
                new = fixes.pose(f["t"], *f["depth_pose"])
                f["depth_pose"] = [new[k] for k in ("x", "y", "yaw")]
            f.update(fixes.pose(f["t"], f["x"], f["y"], f["yaw"], f.get("roll", 0.), f.get("pitch", 0.)))
        walked = self.data["trail"]
        walked[trail:] = fixes.path([p[:2] for p in walked[trail:]]).round(4).tolist()
        self.rebase_objects(frames)

    def shift(self, frames, trail, correction, lift=0.):
        """扩建存图时发现起步定位有几厘米误差，这次新采的都跟着改。"""
        for f in self.frames[frames:]:
            f["x"], f["y"], f["yaw"] = corrected((f["x"], f["y"], f["yaw"]), *correction)
            if "z" in f:
                f["z"] += lift
            if "depth_pose" in f:
                f["depth_pose"] = corrected(f["depth_pose"], *correction)
        walked = self.data["trail"]
        walked[trail:] = [list(corrected((*p, 0.), *correction)[:2]) for p in walked[trail:]]
        self.rebase_objects(frames)

    def rebase_objects(self, start):
        if not self.data.get("observations"):
            return
        changed = {f["image"] for f in self.frames[start:]}
        if any(o["image"] in changed for o in self.data["observations"]):
            from .object_index import rebase
            rebase(self)

    def save_map(self, key, revision, floor, points):
        self.floor, self.layout = Floor(floor), None
        write_private(self.root / "floor.json", json.dumps(floor))
        with atomic(self.root / "lidar.npy") as f:
            np.save(f, np.asarray(points, dtype=np.float32).reshape(-1, 3))
        self.data.update(map=key, revision=revision)
        self.spaces()
        self.save()

    def save(self):
        # 旧版三维索引直接写物体表。只在发布一批未核验的新观测时补做同样的分级。
        if (self.floor and self.data.get("generation") and "indexed" in self.data
                and self.data["objects"] is not self._published_objects
                and any("confirmed" not in o and o.get("evidence")
                        for o in self.data["objects"] + self.data.get("pending", []))):
            from .inventory import refresh
            published = self.data["objects"]
            refresh(self)
            published[:] = self.data["objects"]
            self.data["objects"] = published  # 老索引的返回值也指向发布后的表。
        self._published_objects = self.data["objects"]
        write_private(self.root / "scene.json", json.dumps(self.data, ensure_ascii=False, allow_nan=False))

    def summary(self):
        # 原生地图的零点在机身。z 保留地图坐标，供控制台另取相对地面的高度。
        floor_z = self.floor.floor_z if self.floor else 0.
        if "observations" not in self.data:
            floor_z = (self.data.get("recon") or {}).get("floor_z", floor_z)
        objects = [dict(item, height_m=round(item["z"] - floor_z, 4)) for item in self.data["objects"]]
        return {**{k: self.data[k] for k in ("id", "label", "map", "revision", "recon", "places")},
                "objects": objects, "frames": len(self.frames), "waiting": self.waiting,
                "generation": self.data.get("generation"), "index": self.data.get("index_status"),
                "rooms": self.data.get("rooms", []), "doors": self.data.get("doors", [])}

    @property
    def waiting(self):
        """深度已写出但识别中断的画面也要等下一次重建。"""
        return max(0, len(self.frames) - min(self.data.get("built", 0), self.data.get("indexed", 0)))

    def images(self):
        doors = {d["image"]: self.root / "frames" / (d["image"] + ".jpg") for d in self.data.get("doors", []) if d.get("image")}
        return {**{frame["image"]: self.root / frame["file"] for frame in self.frames}, **doors}

    @property
    def trail(self):
        # 旧场景只有关键帧，只认可采集时确实到过的位置。
        return self.data.get("trail") or [[f["x"], f["y"]] for f in self.frames]

    @property
    def reconstruction(self):
        return self.root / self.data["generation"]

    def cloud(self):
        if not self.data["recon"]:
            return {"method": None, "mesh": False, "points": []}
        return {"method": self.data["recon"]["method"], "mesh": (self.reconstruction / "mesh.bin.gz").exists(),
                "points": json.loads((self.reconstruction / "cloud.json").read_text())}

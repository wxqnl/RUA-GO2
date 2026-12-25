import json
import math
import os
import re
import tempfile
import uuid
from pathlib import Path

POSE_FIELDS = ("x", "y", "z", "q_x", "q_y", "q_z", "q_w")
ORIGIN = dict(zip(POSE_FIELDS, (0, 0, 0, 0, 0, 0, 1)))
MAP_NAME = re.compile(r"map-[0-9a-f]{32}\.pcd")


def pose(value):
    if not isinstance(value, dict):
        raise ValueError("Pose must be a JSON object")
    if any(type(value.get(field)) not in (float, int) for field in POSE_FIELDS):
        raise ValueError("Pose requires x, y, z, q_x, q_y, q_z and q_w")
    result = {field: float(value[field]) for field in POSE_FIELDS}
    if not all(math.isfinite(number) for number in result.values()):
        raise ValueError("Pose contains a non-finite number")
    norm = math.sqrt(sum(result[field] ** 2 for field in POSE_FIELDS[3:]))
    if not 0.9 <= norm <= 1.1:
        raise ValueError("Pose quaternion is invalid")
    return result


def distance(first, second):
    return math.hypot(first["x"] - second["x"], first["y"] - second["y"])


def yaw(p):
    return math.atan2(2 * (p["q_w"] * p["q_z"] + p["q_x"] * p["q_y"]),
                      1 - 2 * (p["q_y"] ** 2 + p["q_z"] ** 2))


def heading_error(first, second):
    angle = yaw(first) - yaw(second)
    return abs(math.atan2(math.sin(angle), math.cos(angle)))


def pcd_ready(path):
    try:
        with path.open("rb") as pcd:
            header = []
            for _ in range(32):
                line = pcd.readline(512).strip()
                header.append(line)
                if line in (b"DATA ascii", b"DATA binary", b"DATA binary_compressed"):
                    return bool(pcd.read(1)) and any(
                        re.fullmatch(rb"POINTS\s+[1-9][0-9]*", item) for item in header
                    )
    except FileNotFoundError:
        return False
    return False


def write_json(path, data):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            json.dump(data, file, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
            file.close()
            temporary.replace(path)
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if temporary.exists():
                temporary.unlink()


class MissionStore:
    def __init__(self, root, maps_dir=None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.maps = Path(maps_dir).expanduser().resolve() if maps_dir else self.root / "maps"
        self.maps.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.manifest = self.root / "mission.json"
        self.motion = self.root / "active-goal.json"

    def allocate_map(self):
        return self.maps / ("map-" + uuid.uuid4().hex + ".pcd")

    def map_path(self, mission):
        return self.maps / mission["map"]

    def load(self):
        if not self.manifest.exists():
            return None
        with self.manifest.open(encoding="utf-8") as file:
            mission = json.load(file)
        if (not isinstance(mission, dict) or mission.get("version") != 1
                or not MAP_NAME.fullmatch(str(mission.get("map")))
                or not isinstance(mission.get("waypoints"), list)):
            raise ValueError("Invalid mission.json format")
        if len(mission["waypoints"]) > 200:
            raise ValueError("mission.json has more than 200 waypoints")
        mission["home"] = pose(mission.get("home"))
        mission["waypoints"] = [pose(item) for item in mission["waypoints"]]
        if not pcd_ready(self.map_path(mission)):
            raise ValueError("The mission PCD is missing or invalid")
        return mission

    def activate_map(self, path):
        if not pcd_ready(path):
            raise ValueError("SLAM did not produce a complete PCD")
        with path.open("rb") as file:
            os.fsync(file.fileno())
        directory = os.open(self.maps, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        mission = {"version": 1, "map": path.name, "home": ORIGIN.copy(), "waypoints": []}
        self.commit(mission)
        return mission

    def commit(self, mission):
        write_json(self.manifest, mission)

    def set_motion(self, active):
        if active:
            write_json(self.motion, {"active": True})
        elif self.motion.exists():
            self.motion.unlink()
            directory = os.open(self.root, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)

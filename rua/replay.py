"""只读回放 prepared 录像。复用建图、逐圈校正和重建代码，不创建驱动，不访问 DDS。"""
import base64
import csv
import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .config import Config, HOME, write_private
from .geometry import CAMERA_AXES, backproject, invert, rigid, rotation
from .native.driver import MOUNT, from_lidar
from .recon import reconstruct
from .register import Fixes
from .scene import Scene
from .space import LiveGrid, level, tidy


def rows(root, table):
    with (root / (table + ".csv")).open() as f:
        return list(csv.DictReader(f))


def local(root, name):
    file = (root / name).resolve()
    if not file.is_relative_to(root.resolve()):
        raise ValueError("录像文件越界")
    return file


def points(file):
    """按 PCD 的真实字段布局读取，保留逐点时刻。"""
    fields = {}
    with file.open("rb") as stream:
        for _ in range(32):
            key, *values = stream.readline(4096).decode("ascii").split()
            fields[key] = values
            if key == "DATA":
                break
        if fields.get("DATA") != ["binary"] or set(fields["COUNT"]) != {"1"}:
            raise ValueError("需要单值字段的二进制 PCD")
        fmt = np.dtype([(k, "<" + t.lower() + s) for k, t, s in zip(fields["FIELDS"], fields["TYPE"], fields["SIZE"])])
        raw = np.frombuffer(stream.read(), fmt)
    if len(raw) != int(fields["POINTS"][0]):
        raise ValueError("雷达文件不完整")
    p = np.column_stack([raw[k] for k in "xyz"])
    when = raw["time"].astype(float)
    if np.max(when, initial=0) > 1:
        when *= 1e-9
    keep = np.isfinite(p).all(1) & (np.linalg.norm(p, axis=1) > .1) & (when >= 0) & (when < .3)
    return from_lidar(p[keep]), when[keep]


class Recording:
    def __init__(self, root):
        from scipy.spatial.transform import Rotation
        self.root = root
        self.cal = json.loads((root / "camera.json").read_text())
        pose = rows(root, "dog_odom")
        self.clock = np.array([int(r["stamp_ns"]) * 1e-9 for r in pose])
        xyz = np.array([[float(r[k]) for k in "xyz"] for r in pose])
        angles = Rotation.from_quat([[float(r["q_" + k]) for k in "xyzw"] for r in pose]).as_euler("xyz")
        order = np.argsort(self.clock)
        self.clock = self.clock[order]
        self.track = np.column_stack([xyz[order], np.unwrap(angles[order], axis=0)])
        self.xt = [r for r in rows(root, "xt16") if int(r["width"]) > 1000]
        stamps = {r["path"]: r for r in rows(root, "depth")}
        self.frames = []
        for r in rows(root, "rgbd"):
            entry = stamps[r["depth_path"]]
            if entry.get("common_clock") == "0" or abs(float(r["color_minus_depth_ms"])) > 10:
                continue
            t = float(r["depth_device_ms"]) * .001
            if not -.01 <= int(entry["unix_ns"]) * 1e-9 - t < .25:
                continue
            if self.clock[0] <= t <= self.clock[-1]:
                self.frames.append((t, r, float(entry["units_m"])))
        if not self.xt or len(self.frames) < 3:
            raise ValueError("没有足够的同钟录像帧")

    def at(self, t):
        return np.stack([np.interp(t, self.clock, col) for col in self.track.T], -1)

    def sweep(self, row):
        return points(local(self.root, row["path"]))

    def camera_pair(self, i, scans):
        from scipy.spatial import cKDTree
        from .rgbd import intrinsics
        t, r, units = self.frames[i]
        scan = min(scans, key=lambda s: abs(int(s["stamp_ns"]) * 1e-9 + .05 - t))
        if abs(int(scan["stamp_ns"]) * 1e-9 + .05 - t) > .22:
            raise ValueError("没有同期雷达")
        p, _ = self.sweep(scan)
        p = p[(p[:, 0] > .43) & (p[:, 0] < 4.8) & (np.abs(p[:, 1]) < p[:, 0])]
        with Image.open(local(self.root, r["depth_path"])) as im:
            z = np.asarray(im, np.float32) * units
        z[(z < .2) | (z > 5)] = 0
        q = backproject(z, intrinsics(self.cal["depth"]), rigid(CAMERA_AXES, [0., 0., 0.]))[0]
        if len(q) < 500 or len(p) < 200:
            raise ValueError("没有足够重叠视野")
        return p, cKDTree(q)


def fit_mount(record):
    """只在静止片段估计一个深度镜头到机身的刚体变换，留出另外三个时刻检查。"""
    from scipy.spatial.transform import Rotation
    minimum = .75 * max(int(r["width"]) for r in record.xt)
    full = [s for i, s in enumerate(record.xt) if i % 5 and int(s["width"]) > minimum]
    static = []
    for i, (t, _, _) in enumerate(record.frames):
        delta = abs(record.at(t + .2) - record.at(t - .2))
        if np.linalg.norm(delta[:3]) < .012 and np.linalg.norm(delta[3:]) < .025:
            static.append(i)
    pairs = []
    for idx in np.linspace(0, len(static) - 1, min(len(static), 24), dtype=int):
        try:
            pairs.append(record.camera_pair(static[idx], full))
        except ValueError:
            continue
    if len(pairs) < 6:
        raise ValueError("缺少静止时刻，不能可靠估计 D435i 安装位置")
    train, test = np.linspace(0, len(pairs) - 1, 6, dtype=int).reshape(3, 2).T
    R, t = rotation(*np.radians([1.9, 1.5])), np.array([.27, 0., .15])
    for step in range(48):
        blocks = []
        for i in train:
            p, tree = pairs[i]
            p = p[::max(1, len(p) // 1800)]
            d, ids = tree.query((p - t) @ R, distance_upper_bound=max(.035, .22 * .95 ** step))
            p, b = p[np.isfinite(d)], tree.data[ids[np.isfinite(d)]]
            near = tree.data[tree.query(b, k=15)[1]]
            mat = near - near.mean(1, keepdims=True)
            normal = np.linalg.eigh(mat.transpose(0, 2, 1) @ mat)[1][:, :, 0] @ R.T
            blocks.append(np.c_[np.cross(p - t, normal), normal, ((p - b @ R.T - t) * normal).sum(1)])
        A = np.concatenate(blocks)
        weight = 1 / (1 + (A[:, -1] / max(.012, .10 * .93 ** step)) ** 2)
        delta, _, rank, _ = np.linalg.lstsq(A[:, :6] * weight[:, None], weight * A[:, -1], rcond=None)
        if rank < 6:
            raise ValueError("单一平面不足以确定外参")
        R, t = Rotation.from_rotvec(delta[:3]).as_matrix() @ R, t + delta[3:]
    errors = []
    for i in test:
        p, tree = pairs[i]
        a = (p - t) @ R
        ok = (abs(a[:, 1]) < .74 * a[:, 0]) & (abs(a[:, 2]) < .55 * a[:, 0])
        errors.extend(tree.query(a[ok])[0])
    if len(errors) < 500 or np.median(errors) > .025 or np.linalg.norm(t) > .65:
        raise ValueError("D435i 与 XT16 的静止片段校验失败")
    ext = record.cal["depth_to_color"]
    body = rigid(R @ CAMERA_AXES, t) @ invert(rigid(ext["R"], ext["t_m"]))
    return body, dict(check_mm=round(float(np.median(errors)) * 1000, 2), within_30mm=round(float(np.mean(np.array(errors) < .03)), 3),
                      depth_xyz_m=t.tolist(), depth_rpy_deg=Rotation.from_matrix(R).as_euler("xyz", degrees=True).tolist())


def anchor_nearby(record, fixes, shots, ground):
    """短轨迹各圈与同一静止整圈重叠很大，用它约束累计漂移。重叠不足沿用逐圈配准。"""
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    from .register import turned
    full = [r for i, r in enumerate(record.xt) if i % 5 and
            abs(int(r["stamp_ns"]) * 1e-9 - fixes.times[0]) < 2.]
    if not full:
        return
    row = max(full, key=lambda r: int(r["width"]))
    t = int(row["stamp_ns"]) * 1e-9
    if np.linalg.norm(record.at(t + .1) - record.at(t)) > .025:
        return
    body, dt = record.sweep(row)
    poses = record.at(t + dt)
    ref = Rotation.from_euler("xyz", poses[:, 3:]).apply(body) + poses[:, :3]
    ref = ref[(np.linalg.norm(body, axis=1) < 6.) & (np.linalg.norm(body, axis=1) > .45)]
    if len(ref) < 5000:
        return
    # 先把第一圈的地面找平，使水平墙面的方向不受起步时俯仰影响。
    floor = ref[abs(ref[:, 2] - ground) < .08]
    for _ in range(5):
        if len(floor) < 300:
            break
        center = floor.mean(0)
        normal = np.linalg.eigh(np.cov(floor.T))[1][:, 0]
        floor = floor[abs((floor - center) @ normal) < .03]
    if len(floor) >= 300 and abs(normal[2]) > .99:
        ref = Rotation.from_rotvec(np.cross(normal * np.sign(normal[2]), [0., 0., 1.])).apply(ref - center) + center
        ref[:, 2] += ground - center[2]
    near = ref[cKDTree(ref).query(ref, k=20, workers=4)[1]]
    center = near.mean(1)
    d = near - center[:, None]
    values, vectors = np.linalg.eigh(d.transpose(0, 2, 1) @ d / 20)
    flat = (values[:, 0] < .012**2) & (values[:, 1] > .006**2)
    if flat.sum() < 500:
        return
    tree, normal = cKDTree(center[flat]), vectors[flat, :, 0]
    for i, (eye, cloud) in enumerate(zip(fixes.eyes, shots)):
        if np.linalg.norm(eye - fixes.eyes[0]) > 1.5:
            continue
        R, move = turned(fixes.turns[i])[0], fixes.moves[i].copy()
        local_points = cloud[::2] - eye
        for step in range(16):
            now = local_points @ R.T
            dist, at = tree.query(now + eye + move, distance_upper_bound=max(.055, .19 * .91**step))
            ok = np.isfinite(dist)
            if ok.mean() < .18:
                break
            face = normal[at[ok]]
            off = ((now[ok] + eye + move - tree.data[at[ok]]) * face).sum(1)
            w = 1 / (1 + (off / max(.012, .07 * .85**step))**2)
            J = np.c_[np.cross(now[ok], face), face]
            delta = np.linalg.lstsq(J * w[:, None], -off * w, rcond=None)[0]
            R = Rotation.from_rotvec(delta[:3]).as_matrix() @ R
            move += delta[3:]
        else:
            turn = Rotation.from_matrix(R).as_rotvec()
            if np.median(abs(off)) < .016 and np.linalg.norm(turn) < .25 and np.linalg.norm(move) < .35:
                fixes.turns[i], fixes.moves[i] = turn, move


def survey(record):
    """保留每五圈中的一圈用于检查，余下各圈按逐点时间去畸变，与在线建图共用平面配准和去重影。"""
    from scipy.spatial.transform import Rotation
    times, eyes, shots, held = [], [], [], []
    rng = np.random.default_rng(17)
    for i, row in enumerate(record.xt):
        t = int(row["stamp_ns"]) * 1e-9
        if t < record.clock[0] or t + .1 > record.clock[-1]:
            continue
        body, dt = record.sweep(row)
        ok = (np.linalg.norm(body, axis=1) < 7.) & ((np.abs(body[:, 0]) > .42) | (np.abs(body[:, 1]) > .3))
        use = np.flatnonzero(ok)
        if len(use) < 500:
            continue
        pick = rng.choice(use, min(len(use), 2400), replace=False)
        pose = record.at(t + dt[pick])
        xyz = Rotation.from_euler("xyz", pose[:, 3:]).apply(body[pick]) + pose[:, :3]
        mid = t + float(np.median(dt[pick]))
        if i % 5 == 0:
            held.append((mid, xyz))
            continue
        center = record.at(mid)
        times.append(mid)
        eyes.append(center[:3] + rotation(*center[3:]) @ MOUNT)
        shots.append(xyz)
    if len(shots) < 3:
        raise ValueError("可用雷达圈数不足")
    p = np.concatenate(shots)
    shot = np.repeat(np.arange(len(shots)), list(map(len, shots)))
    nominal = float(np.median(record.track[:, 2])) - .34
    ground = level(p[np.abs(p[:, 2] - nominal) < .06], nominal)
    if ground is None:
        raise ValueError("没有足够的地面回波")
    fixes = Fixes.of(p, shot, times, eyes, ground, each=650)
    anchor_nearby(record, fixes, shots, ground)
    xyz = fixes.cloud(p, shot)
    origins = np.asarray(eyes) + fixes.moves
    grid = LiveGrid.of(np.column_stack([origins[shot, :2], xyz]), ground, float(np.median(origins[:, 2])))
    reference = []
    for mid, cloud in held:
        # 不让留出圈参与平面拟合和位姿求解，插值到这圈自己的采样时间。
        pose = fixes.pose(mid, 0., 0., 0.)
        reference.append(cloud @ rotation(pose["roll"], pose["pitch"], pose["yaw"]).T +
                         [pose[k] for k in ("x", "y", "z")])
    return grid.floor(), tidy(grid.real(xyz), .022), fixes, np.concatenate(reference) if reference else np.empty((0, 3))


def select(record, count):
    """按移动距离和转角等距抽取，避免静止的几十秒挤掉转身时的视野。"""
    track = record.at([p[0] for p in record.frames])
    change = np.diff(track, axis=0)
    travel = np.cumsum(np.r_[0., np.linalg.norm(change[:, :3], axis=1) + .6 * np.abs(change[:, 5])])
    if travel[-1] < .1:
        travel = np.arange(len(track))
    return np.unique(np.searchsorted(travel, np.linspace(0., travel[-1], count)))


def replay(source, out, count=32, device="auto", python=None):
    if out.resolve().is_relative_to(source.resolve()):
        raise ValueError("输出必须在录像目录之外")
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    cfg = Config(out)
    cfg["vggt"].update(Config()["vggt"])
    cfg["vggt"].update(device=device, frames=count, python=str(python or sys.executable),
                       source=cfg["vggt"]["source"] or str(HOME / "vggt"))
    record = Recording(source)
    body, mount = fit_mount(record)
    print("D435i 与 XT16", mount, flush=True)
    floor, cloud, fixes, held = survey(record)
    np.save(out / "held.npy", held)
    print("地面和点数", floor.floor_z, len(cloud), len(held), flush=True)
    cfg["geometry"].update(d435_color=record.cal["color"], body_from_camera=body.tolist())
    results, previous, meshes = {}, None, []
    for enabled, name in ((False, "off"), (True, "on")):
        scene = Scene.create(cfg, "真机录像 · 雷达 + VGGT" + (" + D435i 实测深度" if enabled else ""))
        scene.data.update(replay=True, stowed=not enabled, trail=fixes.path(record.track[::30, :2]).tolist())
        for j, i in enumerate(select(record, count)):
            t, row, units = record.frames[i]
            x, y, z, roll, pitch, yaw = record.at(t)
            f = fixes.pose(t, x, y, yaw, roll, pitch, z)
            image = "%s-%04d" % (scene.data["id"], j)
            path = "frames/" + image + ".jpg"
            jpg = local(source, row["color_path"]).read_bytes()
            write_private(scene.root / path, jpg)
            f.update(file=path, image=image, t=t, w=record.cal["color"]["width"], h=record.cal["color"]["height"])
            if enabled:
                png = local(source, row["depth_path"]).read_bytes()
                packet = dict(source="camera", dt=float(row["color_minus_depth_ms"]) * .001, calibration=record.cal,
                              units_m=units, jpeg=base64.b64encode(jpg).decode(), png=base64.b64encode(png).decode())
                f["rgbd"] = "frames/" + image + ".rgbd.json"
                write_private(scene.root / f["rgbd"], json.dumps(packet))
            scene.frames.append(f)
        scene.save_map("replay-" + name, "recording", floor.packet, cloud)
        if previous:
            shutil.copytree(previous.root / "vggt", scene.root / "vggt")
        stats = reconstruct(scene, cfg, lambda msg, ratio: print(name, msg, flush=True), lambda: None)
        if not stats.get("mesh") or enabled and not stats.get("rgbd_used"):
            raise ValueError("重建未完成，请检查本地模型和重建环境 " + str(stats))
        scene.data.update(indexed=len(scene.frames))
        scene.save()
        results[name] = stats
        meshes.append(vertices(scene.reconstruction / "mesh.bin.gz"))
        previous = scene
    if results["off"]["voxel_m"] != results["on"]["voxel_m"]:
        raise ValueError("两组体素不同，不能比较面积")
    results["planes"] = plane_stats(held, meshes)
    write_private(out / "report.json", json.dumps(dict(mount=mount, **results), ensure_ascii=False, indent=2))
    return results


def vertices(file):
    """读取网页实际显示的面，未上色的顶点不计。"""
    data = gzip.decompress(file.read_bytes())
    n, count = map(int, np.frombuffer(data, "<u4", 2, 4))
    low, step = np.frombuffer(data, "<f4", 6, 20).reshape(2, 3)
    p = np.cumsum(np.frombuffer(data, "<u2", n * 3, 44).reshape(3, n), 1, dtype=np.uint16).T
    faces = np.cumsum(np.frombuffer(data, "<i4", count * 4, 44 + n * 6).reshape(4, count), 1, dtype=np.int32)
    return low + p[np.unique(faces)] * step


def plane_stats(held, meshes, radius=.20, most=8):
    """只在留出雷达中找平面。两组共用同一圆柱，沿法线取 P95−P5 厚度与绝对偏差中位数。"""
    from scipy.spatial import cKDTree
    if len(held) < 100:
        return []
    tree, candidates = cKDTree(held), []
    for p in held[np.unique(np.floor(held / .15), axis=0, return_index=True)[1]]:
        nearby = held[tree.query_ball_point(p, radius)]
        if len(nearby) < 100:
            continue
        center = nearby.mean(0)
        val, vec = np.linalg.eigh(np.cov(nearby.T))
        if val[1] < .002 or val[0] > .035**2:
            continue
        # 留出圈也会有行人、反射与运动失真。只用雷达选主平面，评价三组表面时不做内点筛选。
        for limit in (.035, .020, .015):
            normal = vec[:, 0]
            on = nearby[abs((nearby - center) @ normal) < limit]
            if len(on) < max(80, .65 * len(nearby)):
                break
            center = on.mean(0)
            val, vec = np.linalg.eigh(np.cov(on.T))
        else:
            if val[1] > .0018:
                candidates.append((len(on), center, vec[:, 0]))
    trees = [cKDTree(mesh) for mesh in meshes]
    out = []
    for _, center, normal in sorted(candidates, key=lambda v: -v[0]):
        if any(np.linalg.norm(center - p["center_m"]) < .5 for p in out):
            continue
        metrics = []
        for mesh, index in zip([held, *meshes], [tree, *trees]):
            v = mesh[index.query_ball_point(center, radius + .04)] - center
            e = v @ normal
            e = e[(abs(e) < .10) & ((v**2).sum(1) - e**2 < radius**2)]
            if len(e) < 100:
                break
            lo, hi = np.percentile(e, [5, 95])
            metrics.append(dict(n=len(e), thickness_mm=round(float(hi-lo)*1000, 1),
                                offset_mm=round(float(np.median(abs(e))) * 1000, 1)))
        if len(metrics) == 3:
            out.append(dict(center_m=center.round(3).tolist(), normal=normal.round(3).tolist(),
                            xt16=metrics[0], off=metrics[1], on=metrics[2]))
        if len(out) == most:
            break
    return out


def viewer(folder, port):
    from .agent import Agent
    from .console import Console
    from .harness import Harness
    from .llm import ScriptModel
    from .robot import Robot
    from .skills import Skills
    cfg = Config(folder)
    scenes = {}
    for path in sorted(cfg.scenes.glob("*/scene.json")):
        data = json.loads(path.read_text())
        if data.get("replay") and data.get("generation"):
            scenes[data["id"]] = Scene(path.parent, data)
    if not scenes:
        raise ValueError("没有离线回放场景")
    robot = Robot()
    robot.name, robot.online = "真机录像 · 只读", False
    model = ScriptModel()
    skills = Skills(Harness(robot, cfg), model)
    skills.scene = list(scenes.values())[-1]
    server = Console(Agent(skills, model), False, port)
    server.replays = scenes
    return server

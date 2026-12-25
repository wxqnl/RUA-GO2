"""在同一个 SLAM 地图系中重建：照片和雷达融合成一个表面，逐帧保存米制光轴深度，并给物体定位。"""
import json
import math
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
from PIL import Image

from .config import atomic, write_private
from .geometry import Camera, apply, backproject, rigid, rotation, visible, wrap
from .robot import Interrupted, depth_points
from .scene import new_id

VISION_LIMIT = 8                                    # 和 up.sh 里 vLLM 的 --max-num-seqs 一致
STRUCTURE = {"墙", "墙壁", "墙面", "墙角", "地板", "木地板", "地面", "天花板", "屋顶", "踢脚线", "门", "门框", "房门", "门口",
             "门洞", "走廊", "房间", "阴影"}     # 不是能走过去的物体
POINTS = 60000                                      # 只有雷达投影时，彩色点云的总点数
LEAST = 1.5                                         # 融合出的表面不到这么多平方米就算失败
FUSION_VERSION = 2                                 # 旧网格重新融合，原始 VGGT 深度仍可复用
TRIES, PAUSE = 6, 20.                               # 显存不够时一共试几次，每次之间等多少秒
QUEUE_TIMEOUT = 1800.                              # 等同机重建释放显卡最多半小时，排队消息不能无限续期
# 共用上限，刚停止的任务即使还有网络请求没返回，也不会与下一批叠加超过八路。
VISION_POOL = ThreadPoolExecutor(max_workers=VISION_LIMIT, thread_name_prefix="rua-vision")


def paths(config):
    opts = config["vggt"]
    return Path(opts["python"] or config.home / "venv/bin/python"), Path(opts["source"] or config.home / "vggt")


def group_cuts(frames):
    """让同组关键帧尽量共享视野，优先在相邻画面转角较大处切分。"""
    n = len(frames)
    if n < 6:
        return []
    # 每组 3 至 5 帧。和视觉语言模型共用显卡时，为深度头留出峰值显存。
    costs = {0: (0., [])}
    for end in range(3, n + 1):
        options = []
        for start in range(max(0, end - 5), end - 2):
            if start not in costs:
                continue
            block = frames[start:end]
            turns = sum(abs(wrap(a["yaw"] - b["yaw"])) for a, b in zip(block, block[1:]))
            travel = sum(math.hypot(a["x"]-b["x"], a["y"]-b["y"]) for a, b in zip(block, block[1:]))
            cost, cuts = costs[start]
            penalty = (turns / math.radians(95))**2 + (travel / 2.5)**2
            options.append((cost + 1.5 + penalty, cuts + ([start] if start else [])))
        costs[end] = min(options)
    return costs[n][1]


def thumbnail(K, size, small):
    """缩图的内参。高度要凑成 14 的倍数，横竖缩小的比例差将近 1%，不能当成等比例缩小。"""
    return K * [[small[0] / size[0]], [small[1] / size[1]], [1]]


def legacy_cloud(scene, config, points):
    """旧版没保存逐圈对齐的点云。仅为重建从射线恢复一份，不改导航地图和走过的轨迹。"""
    from .register import Fixes
    from .space import EYE, LiveGrid, clean_rays, level, tidy

    key = scene.data.get("map")
    if not key or not key.startswith("map-") or Path(key).name != key or not key.endswith(".pcd") or any("z" in f for f in scene.frames):
        return None
    folder = config.home / "maps" / Path(key).stem
    if (folder / "cloud.npy").exists() or not (folder / "rays.npy").is_file():
        return None
    try:
        rays = np.load(folder / "rays.npy", mmap_mode="r")
        if rays.ndim != 2 or rays.shape[1] != 5 or not 2000 <= len(rays) <= 1_200_000 or not np.isfinite(rays).all():
            return None
    except (OSError, ValueError, EOFError):
        return None
    start = np.r_[True, (rays[1:, :2] != rays[:-1, :2]).any(1)]
    n = int(start.sum())
    if not 3 <= n <= len(rays) // 12:
        return None
    # 旧版的原厂地图会把地面反射当成地面。机身原点的 z 是 0，用站立高度约束找平。
    height = scene.data["geometry"].get("body_height")
    if not height or abs(scene.floor.floor_z + height) > .2:
        return None
    floor_z = level(points, -height)
    if floor_z is None or abs(floor_z + height) > .03:
        floor_z = -height
    shot = start.cumsum() - 1
    eyes = np.column_stack((rays[start, :2], np.full(n, EYE)))
    fixes = Fixes.of(rays[:, 2:], shot, np.arange(n), eyes, floor_z)
    xyz = fixes.cloud(rays[:, 2:], shot)
    aligned = np.column_stack(((eyes + fixes.moves)[shot, :2], xyz))
    aligned = clean_rays(aligned, floor_z)
    clean = tidy(LiveGrid.of(aligned, floor_z).real(aligned[:, 2:]))
    if len(clean) >= max(1000, len(points) // 2):
        return clean, floor_z


def predict(scene, config, indices, todo, out, progress, check):
    """在 VGGT 环境里推理新照片，再把 indices 里的全部照片融合成一个表面，写进 out。返回指标。"""
    python, source = paths(config)
    if not python.is_file() or not (source / "vggt").is_dir():
        raise FileNotFoundError("未安装 VGGT")
    settings, floor_z, camera = config["vggt"], scene.floor.floor_z, Camera(scene.data["geometry"])
    points = np.load(scene.root / "lidar.npy")
    recovered = legacy_cloud(scene, config, points)
    if recovered is not None:
        points, floor_z = recovered
        np.save(out / "support.npy", points.astype(np.float32))
        progress("从旧地图的原始雷达扫描恢复重建点云", .07)
    frames = [scene.frames[i] for i in indices]
    size = frames[0]["w"], frames[0]["h"]
    small = 518, max(14, 14 * round(37 * size[1] / size[0]))
    extra = {"extra%d" % k: cloud for k, f in enumerate(frames) if (cloud := depth_cloud(scene, f, floor_z)) is not None and len(cloud)}
    raw_file(scene, 0).parent.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scene.root) as tmp:
        given = Path(tmp) / "given.npz"
        np.savez(given, lidar=points, poses=np.stack([camera.in_map(f, floor_z) for f in frames]),
                 K=thumbnail(camera.intrinsics(*size), size, small), **extra)
        request = dict(source=str(source), model=settings["model"], device=settings["device"], out=str(out), given=str(given),
                       cuts=group_cuts([scene.frames[i] for i in todo]), size=size, floor_z=floor_z,
                       todo=[dict(file=str(scene.root / scene.frames[i]["file"]), raw=str(raw_file(scene, i))) for i in todo],
                       files=[str(scene.root / f["file"]) for f in frames], raws=[str(raw_file(scene, i)) for i in indices],
                       rgbd=[str(scene.root / f["rgbd"]) if f.get("rgbd") else None for f in frames],
                       d435_color=camera.g.get("d435_color"),
                       names=["%04d.npz" % i for i in indices])
        # 不向子进程传递模型密钥或操作者令牌。
        env = {k: os.environ[k] for k in ("HOME", "PATH", "TMPDIR", "HF_HOME", "HF_HUB_CACHE",
                                           "CUDA_VISIBLE_DEVICES") if k in os.environ}
        # 限制线程数。线程过多会互相抢占，也会挤到同一台机器上的其他程序。
        env.update(PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="4")
        errors, last = Path(tmp) / "errors.txt", None
        # 数百个文件名可能超过管道缓冲区。即使工作进程卡在导入阶段、没开始
        # 读请求，也必须能响应停止。用同一临时目录的普通文件作标准输入。
        job = Path(tmp) / "request.json"
        job.write_bytes(json.dumps(request).encode())
        with job.open("rb") as inp, open(errors, "wb") as err, subprocess.Popen(
                [str(python), "-B", str(Path(__file__).with_name("vggt_worker.py"))], stdin=inp,
                stdout=subprocess.PIPE, stderr=err, env=env) as proc:
            lines = queue.Queue()
            def read_lines():
                for line in proc.stdout:
                    lines.put(line)
                lines.put(None)       # 进程退出不代表最后一行指标已入队
            threading.Thread(target=read_lines, daemon=True).start()
            patience = 1800 + 15 * len(indices)                             # 只防卡死。几百张照片逐像素核对要十几分钟
            started = time.monotonic()
            deadline = started + patience
            try:
                waiting = False
                while True:
                    check()
                    if time.monotonic() > deadline:
                        if waiting:
                            raise TimeoutError("等待同机重建释放显卡超时")
                        raise TimeoutError()
                    try:
                        line = lines.get(timeout=.25)
                        if line is None:
                            while proc.poll() is None:
                                check()
                                if time.monotonic() > deadline:
                                    raise TimeoutError()
                                time.sleep(.05)
                            break
                        last = json.loads(line)
                    except (queue.Empty, ValueError):
                        continue
                    if last.get("wait"):
                        waiting = True
                        deadline = started + QUEUE_TIMEOUT
                    elif waiting:                                       # 开始工作才计重建时间
                        waiting = False
                        deadline = time.monotonic() + patience
                    if "text" in last:
                        progress(last["text"], last["ratio"])
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        if proc.returncode or not last or "text" in last:
            message = errors.read_bytes()[-20000:]
            write_private(scene.root / "vggt-error.txt", message.decode(errors="replace"))
            if b"TimeoutError" in message:
                raise TimeoutError("等待重建超时")
            if (b"OutOfMemoryError" in message or b"cuda out of memory" in message.lower()
                    or b"cuda error: out of memory" in message.lower()):
                raise MemoryError("显存不足")
            if b"FileNotFoundError" in message:
                raise FileNotFoundError("权重尚未就绪")
            raise RuntimeError("VGGT 推理失败")
        if recovered is not None:
            last.update(recovered_points=len(points), floor_z=floor_z)
        return last


def persist(scene, config, indices, todo, out, progress, check):
    """显存一时不够就等一会儿再试，别的程序多半很快用完。推算过的深度已经存下，不用重来。"""
    for left in range(TRIES - 1, -1, -1):
        try:
            return predict(scene, config, indices, [i for i in todo if not raw_file(scene, i).exists()], out, progress, check)
        except MemoryError:
            if not left:
                raise
            shutil.rmtree(out)                                          # 做到一半的不要
            out.mkdir(mode=0o700)
            progress("显存被别的程序占着，等一会儿再试", .06)
            deadline = time.monotonic() + PAUSE
            while time.monotonic() < deadline:
                check()
                time.sleep(.2)


def raw_file(scene, i):
    """VGGT 的原始深度只取决于照片，存一份，以后重新融合时直接用。"""
    return scene.root / "vggt" / ("%04d.npz" % i)


def depth_cloud(scene, frame, floor_z):
    if not frame.get("depth"):
        return None
    packet = json.loads((scene.root / frame["depth"]).read_text())
    if packet.get("source") != "camera":
        return None
    x, y, yaw = frame["depth_pose"]
    points = np.asarray(list(depth_points(packet)), dtype=float).reshape(-1, 3)
    pose = rigid(rotation(frame["roll"], frame["pitch"], yaw),
                 [x, y, floor_z + scene.data["geometry"]["body_height"]])
    return apply(pose, points)


def project_depth(points, pose, K, w, h):
    _, u, v, z = visible(points, pose, K, w, h)
    depth = np.full((h, w), np.inf, np.float32)
    np.minimum.at(depth, (v.astype(int), u.astype(int)), z)
    depth[~np.isfinite(depth)] = 0.
    return depth


def reconstruct(scene, config, progress, check):
    """新照片送 VGGT 推理，再和以前的照片一起重新融合成一个表面。"""
    start = time.monotonic()
    if not scene.frames:
        raise ValueError("没有关键帧，请重新采集")
    past = scene.data["recon"]
    built = scene.data.get("built", 0) if past else 0
    if built == len(scene.frames) and not past.get("fallback"):
        if past.get("method") == "lidar" and (built == 1 or not config["vggt"]["frames"]):
            return past
        if (past.get("fusion_version") == FUSION_VERSION and past.get("area_m2", 0.) >= LEAST
                and all((scene.reconstruction / file).is_file() for file in ("mesh.bin.gz", "mesh.webp"))):
            return past
    camera, points = Camera(scene.data["geometry"]), np.load(scene.root / "lidar.npy")
    rng, n = np.random.default_rng(2026), len(scene.frames)
    fresh = [i for i in range(n) if not raw_file(scene, i).exists()]
    limit = min(len(fresh), max(0, int(config["vggt"]["frames"])))
    todo = [fresh[k] for k in np.linspace(0, len(fresh) - 1, limit).round().astype(int)] if limit else []
    indices = sorted(set(range(n)) - set(fresh) | set(todo))
    metrics = dict(method="lidar", residual_m=None, scale_from="lidar", frames=n - built)
    root = scene.root / ("recon-" + new_id())
    root.mkdir(mode=0o700)
    previous = scene.data.copy()
    try:
        build_generation(scene, config, indices, todo, root, metrics, built, points, camera, rng, progress, check)
        check()
        metrics.update(seconds=round(time.monotonic() - start, 2), photos=len(indices))
        scene.data.update(generation=root.name, recon=metrics, built=n)
        scene.save()
    except BaseException:
        scene.data.clear()
        scene.data.update(previous)
        shutil.rmtree(root, ignore_errors=True)
        raise
    return metrics


def build_generation(scene, config, indices, todo, root, metrics, built, points, camera, rng, progress, check):
    """候选结果写完、识别框重新投影后才允许切换场景清单。"""
    n, past = len(scene.frames), scene.data["recon"]
    merged = False
    if len(indices) >= 2 and points.size:
        progress("正在本机运行 VGGT", .05)
        try:
            found = persist(scene, config, indices, todo, root, progress, check)
            if found.get("area_m2", LEAST) < LEAST:               # 只剩零星几块，还不如雷达投影看得出样子
                raise ValueError("融合后的表面过少")
            metrics.update(found, method="vggt", fusion_version=FUSION_VERSION)
            merged = True
        except Interrupted:
            raise
        except TimeoutError:
            metrics["fallback"] = "推理或排队超时"
        except MemoryError:
            metrics["fallback"] = "显存不足"
        except (OSError, RuntimeError, ValueError, IndexError, KeyError, EOFError) as error:
            metrics["fallback"] = "本机权重或环境未就绪" if isinstance(error, FileNotFoundError) else "推理或融合失败"
        if not merged:
            shutil.rmtree(root)
            if built == n and past.get("mesh") and past.get("area_m2", 0.) >= LEAST and (scene.reconstruction / "mesh.bin.gz").exists():
                raise ValueError("VGGT " + metrics["fallback"] + "，已保留原有重建")
            root.mkdir(mode=0o700)
            progress("VGGT " + metrics["fallback"] + "，改用雷达投影", .35)
    if not merged:
        if not points.size:
            raise ValueError("没有可用的雷达点，无法生成深度")
    if (root / "support.npy").exists():
        points = np.load(root / "support.npy")
    # 没送进 VGGT 的照片用雷达投影，逐张记录真实来源。没有融合表面时，用它们的彩色点顶替。
    lidar_only = [i for i in range(n) if not (root / ("%04d.npz" % i)).exists()]
    cloud = json.loads((root / "cloud.json").read_text()) if (root / "cloud.json").exists() else []
    for i in lidar_only:
        frame = scene.frames[i]
        check()
        K, pose = camera.intrinsics(frame["w"], frame["h"]), camera.in_map(frame, metrics.get("floor_z", scene.floor.floor_z))
        depth = project_depth(points, pose, K, frame["w"], frame["h"])
        with atomic(root / ("%04d.npz" % i)) as f:
            np.savez_compressed(f, depth=depth, K=K, pose=pose, source="lidar")
        if not merged:
            xyz, rows, cols = backproject(depth, K, pose)
            pick = rng.choice(len(rows), min(len(rows), POINTS // n), replace=False)
            with Image.open(scene.root / frame["file"]) as im:
                rgb = np.asarray(im.convert("RGB").resize(depth.shape[::-1]))[rows[pick], cols[pick]]
            cloud.extend([*p, *map(int, color)] for p, color in zip(xyz[pick].round(3).tolist(), rgb))
    write_private(root / "cloud.json", json.dumps(cloud, separators=(",", ":")))
    if built and (scene.reconstruction / "views.json").exists():
        reproject_views(scene, root, check)
    metrics["lidar_frames"] = len(lidar_only)


def observation(frame, data, detection):
    """从框内找最近的主要深度层。雷达允许在框下沿少量扩展以覆盖支撑面。"""
    label, box = detection.get("label"), detection.get("box")
    if not isinstance(label, str) or not label.strip() or not isinstance(box, list) or len(box) != 4:
        return None
    if not all(type(x) in (int, float) and math.isfinite(x) for x in box):
        return None
    a, b, c, d = np.asarray(box) / np.tile([frame["w"], frame["h"]], 2)
    if not (0 <= a < c <= 1 and 0 <= b < d <= 1):
        return None
    depth, K, pose, source = data["depth"], data["K"], data["pose"], str(data["source"])
    h, w = depth.shape
    bottom = min(1, d + min(.04, .32 * (d - b))) if source == "lidar" else d
    crop = depth[int(b*h):math.ceil(bottom*h), int(a*w):math.ceil(c*w)]
    values = crop[crop > 0]
    if not len(values):
        return None
    bins, edges = np.histogram(values, np.arange(0., 15.31, .15))
    support = np.convolve(bins, np.ones(3), mode="same")
    peaks = np.flatnonzero((support >= support.max() * .35) & (support >= np.r_[support[1:], 0])
                           & (support >= np.r_[0, support[:-1]]))
    k = peaks[0]
    layer = values[(values >= edges[max(0, k-1)]) & (values < edges[min(len(bins), k+2)])]
    if not len(layer):
        return None
    pixel = np.array([w * (a+c) / 2, h * (b+d) / 2, 1.])
    ray = pose[:3, :3] @ np.linalg.solve(K, pixel)
    origin = pose[:3, 3]
    depth_m = float(np.median(layer))
    item = dict(label=label[:64], image=frame["image"], box=[float(x) for x in (a,b,c,d)],
                point=origin + ray * depth_m, origin=origin, ray=ray, source=source, support=len(layer))
    # 框内可能有近处的椅背挡住一部分目标。留住有足够样本的其他深度峰供跨帧核实。
    if source == "vggt":
        for j in peaks[peaks > k+2][:4]:
            tail = values[(values >= edges[j-1]) & (values < edges[min(len(bins), j+2)])]
            if len(tail) < 20:
                continue
            depth = float(np.median(tail))
            if len(tail) < .45 * len(layer):
                # 低机位常把桌沿和后面的物体框在一起。用原框内的雷达回波
                # 保留被遮挡的次峰，不用向下扩框的支撑面。仍须由另一帧核实。
                lidar = data.get("lidar_depth")
                if lidar is None:
                    continue
                lh, lw = lidar.shape
                region = lidar[int(b*lh):math.ceil(d*lh), int(a*lw):math.ceil(c*lw)]
                hits = np.count_nonzero(np.abs(region - depth) < .075)
                if hits < 6 or hits <= np.count_nonzero(np.abs(region - depth_m) < .075):
                    continue
            modes = item.setdefault("layers", [])
            if not modes or depth - modes[-1][0] > .15:
                modes.append((depth, len(tail)))
    return item


def separated(a, b):
    """不同站位的两条视线至少相交 15 度。"""
    u, w = a["ray"], b["ray"]
    return (a["image"] != b["image"] and math.dist(a["origin"], b["origin"]) >= .25 and
            abs(u @ w) < math.cos(math.radians(15)) * np.linalg.norm(u) * np.linalg.norm(w))


def prefer_lidar(item, ref):
    """雷达前景优先。框里还可能有被遮挡的目标，保留融合深度供其他视角核对。"""
    if not ref or ref["support"] < 6:
        return item
    if not item:
        return ref
    if math.dist(item["point"], ref["point"]) <= .25:
        return item
    # 两幅深度图使用同一相机位姿，分辨率不同。沿检测框中心射线比较光轴深度。
    ray = ref["ray"]
    near = (ref["point"] - ref["origin"]) @ ray / (ray @ ray)
    main = (item["point"] - ref["origin"]) @ ray / (ray @ ray)
    layers = [(main, item["support"]), *item.get("layers", [])]
    farther = [(float(d), n) for d, n in layers if d > near + .25 and n >= 20]
    return dict(ref, layers=farther) if farther else ref


def core_depth(item, fused, lidar, image=None):
    """小目标常紧贴桌沿。框心的融合深度和原框内雷达都明确支持同一层时，
    不让框外支撑面、框边的一小块前景把它拉到另一层。大件仍按前景处理。
    """
    a, b, c, d = item["box"]
    if c - a > .25 or d - b > .16:
        return None

    def inside(depth, trim):
        h, w = depth.shape
        dx, dy = trim * (c - a), trim * (d - b)
        crop = depth[int((b+dy)*h):math.ceil((d-dy)*h), int((a+dx)*w):math.ceil((c-dx)*w)]
        return crop[crop > 0]

    hits = inside(lidar, 0)
    # 小屏幕被裁掉一侧时，框心也可能是背景。只在已经测到的多个深度层之间
    # 选择，核对密集笔画所在的深度，重复落到同一深度像素的笔画只算一次。
    if (image and item.get("layers") and len(hits) and
            any(k in item["label"].lower() for k in ("电脑", "屏幕", "显示器", "平板", "laptop", "monitor"))):
        with Image.open(image) as im:
            left, top, right, bottom = (np.array([a,b,c,d]) * np.tile(im.size, 2)).astype(int)
            gray = np.asarray(im.crop((left, top, right, bottom)).convert("L"), np.float32)
            dy = np.diff(gray, axis=0)
            y, x = np.nonzero(dy[1:] * dy[:-1] < -400)
            h, w = fused.shape
            cells = ((y+top+1)*h // im.height) * w + (x+left)*w // im.width
        if len(x) > .05 * gray.size:
            votes = fused.ravel()[np.unique(cells)]
            votes = votes[votes > 0]
            for depth, _ in item["layers"]:
                support = votes[np.abs(votes-depth) < .09]
                if (len(support) >= max(20, .6 * len(votes)) and
                        np.count_nonzero(np.abs(hits-depth) < .075) >= 3):
                    return dict(item, point=item["origin"] + item["ray"] * np.median(support), support=len(support))

    center = inside(fused, .2)
    if len(center) < 20:
        return None
    depth = np.median(center)
    if np.count_nonzero(np.abs(center-depth) < .09) < .7 * len(center):
        return None
    if np.count_nonzero(np.abs(hits-depth) < .09) < max(6, .65 * len(hits)):
        return None
    values = inside(fused, 0)
    layer = values[np.abs(values-depth) < .09]
    if len(layer) < max(20, .4 * len(values)):
        return None
    return dict(item, point=item["origin"] + item["ray"] * np.median(layer), support=len(layer))


def resolve_layers(views, spaces):
    """另一帧必须独立测到远层。两帧都有遮挡时，还要求足够的交角且只有远层吻合。"""
    changed = []
    for v in views:
        if not v.get("layers"):
            continue
        peers = [q for q in views if q["support"] >= (6 if q.get("source") == "lidar" else 20)
                 and q["room"] == v["room"] and q["image"] != v["image"]
                 and same_kind(q["label"], v["label"]) and math.dist(q["origin"], v["origin"]) >= .25]
        near = [q for q in peers if math.dist(q["point"], v["point"]) < .3]
        if not peers or any(separated(v, q) for q in near):
            continue
        clear = [q["point"] for q in peers if not q.get("layers") or separated(v, q)]
        layers = [(q, q["origin"] + d * q["ray"]) for q in peers for d, n in q.get("layers", [])
                  if n >= .5 * q["support"]]
        other = [p for q, p in layers if separated(v, q)]
        if any(math.dist(p, v["point"]) < .18 for p in other):
            continue
        matches = []
        for depth, weight in v["layers"]:
            point = v["origin"] + depth * v["ray"]
            if near:
                # 沿相同方向反复看到同一条桌沿，不构成独立的前景证据。
                # 同样被桌沿遮挡的帧不算外部证据，另外至少要有两帧从不同角度测到同一远层。
                anchors = [(q, q["point"]) for q in peers if math.dist(q["point"], point) < .18]
                anchors.extend((q, p) for q, p in layers if math.dist(q["point"], v["point"]) >= .3
                               and math.dist(p, point) < .18)
                if (math.dist(point, v["point"]) < .35 or
                        not any(separated(a, b) and math.dist(pa, pb) < .12
                                for i, (a, pa) in enumerate(anchors) for b, pb in anchors[i+1:])):
                    continue
            elif not (any(math.dist(p, point) < .18 for p in clear) or
                    weight >= .5 * v["support"] and any(math.dist(p, point) < .12 for p in other)):
                continue
            if spaces and spaces.seen_from(v["origin"], point) != v["room"]:
                continue
            matches.append((point, weight))
        if len(matches) == 1:
            changed.append((v, *matches[0]))
    # 统一更新，避免一帧刚选出的层影响下一帧的判断。
    for v, point, weight in changed:
        v.update(point=point, support=weight, source="vggt")
        v.pop("layers")


def same_kind(a, b):
    """中文里中心词在后。“电脑”与“笔记本电脑”是同一类，“书”与“书架”不是。"""
    return a.endswith(b) or b.endswith(a) or {a, b} == {"箱子", "盒子"}


def part_label(whole, part):
    """名称末尾和部件名称开头有共同词。仅用于位置、轮廓都重叠时判重。"""
    return any(whole.endswith(part[:k]) for k in range(2, min(len(whole), len(part)-1)+1))


DEVICE_NAMES = {"电脑", "电脑屏幕", "电脑显示器", "笔记本电脑", "显示器"}
DUPLICATE_M = .12


def related(a, b):
    """别名只用于判重。不能据名称就把相邻的笔记本和显示器分到同一组。"""
    if a != b and any(word in a+b for word in ("合上", "合盖", "闭合")):
        return False
    return (same_kind(a, b) or {a, b} <= DEVICE_NAMES or part_label(a, b) or part_label(b, a))


def area(box):
    a, b, c, d = box
    return (c-a)*(d-b)


def overlaps(left, right):
    a, b, c, d = left
    x, y, u, v = right
    intersection = max(0, min(c, u)-max(a, x)) * max(0, min(d, v)-max(b, y))
    small, large = sorted((area(left), area(right)))
    return small > 0 and (intersection >= .80*small or intersection >= .60*large)


def raw_boxes(v):
    return v.get("raw_boxes") or [dict(label=v["label"], box=v["box"])]


def combine_boxes(a, b):
    # 定位只使用一个框，保留原始名称和框供复核及增量重投影。每帧只投一票。
    best = max((a, b), key=lambda v: (area(v["box"]), v.get("support", 0)))
    boxes = list(raw_boxes(best))
    for box in raw_boxes(b if best is a else a):
        if box not in boxes:
            boxes.append(box)
    out = dict(best, raw_boxes=boxes)
    if a.get("asked") or b.get("asked"):
        out["asked"] = True
    return out


def unique_detections(items):
    """同帧局部框和整框只取一份深度。前后两层即使完全重叠也不能合并。"""
    kept = []
    for item in items:
        for i, other in enumerate(kept):
            if not overlaps(item["box"], other["box"]) or not related(item["label"], other["label"]):
                continue
            if "point" not in item or "point" not in other:
                # 仅有文本和框时没有足够依据判定前后关系。
                continue
            if math.dist(item["point"], other["point"]) < DUPLICATE_M:
                kept[i] = combine_boxes(other, item)
                break
        else:
            kept.append(item)
    return kept


def pick_label(views):
    """按独立照片计数，至少出现两次的名称中选最具体的。"""
    counts = Counter()
    for v in views:
        counts.update(dict.fromkeys((b["label"] for b in raw_boxes(v)), 1))
    return max(counts, key=lambda k: (counts[k] >= 2, len(k) if counts[k] >= 2 else 0, counts[k], k))


def consolidate(groups, tracks):
    """归并重复的观测组，禁止凭中心距离合并。按旧编号从早到晚保留身份。"""
    def order(group):
        ident = tracks.get(id(group), {}).get("id", "")
        return int(ident[1:]) if ident[1:].isdigit() else math.inf

    kept, centers = [], []
    for group in sorted(groups, key=order):
        center = np.median([v["point"] for v in group], 0)
        for i, other in enumerate(kept):
            if (group[0]["room"] != other[0]["room"] or math.dist(center, centers[i]) >= DUPLICATE_M
                    or not related(pick_label(group), pick_label(other))):
                continue
            old = {v["image"]: v for v in other}
            shared = [(old[v["image"]], v) for v in group if v["image"] in old]
            if len(shared) < .8*min(len(old), len(group)):
                continue
            # 任一共现帧明确分离就保留两台设备。禁止靠一帧重复框凑够两帧。
            if not all(overlaps(a["box"], b["box"]) and math.dist(a["point"], b["point"]) < DUPLICATE_M
                       for a, b in shared):
                continue
            for v in group:
                image = v["image"]
                old[image] = combine_boxes(old[image], v) if image in old else v
            other[:] = old.values()
            centers[i] = np.median([v["point"] for v in other], 0)
            break
        else:
            kept.append(group)
            centers.append(center)
    return kept

def merge_views(views, ident):
    points = np.stack([o["point"] for o in views])
    center = np.median(points, axis=0)
    # 远处的单帧深度可能差半米以上。多数观测相互吻合时，只用吻合的那些定位。
    near = np.linalg.norm(points - center, axis=1) < .3
    agree = near.sum() >= max(2, len(views) / 2)
    everything = views
    if agree:
        views = [v for v, ok in zip(views, near) if ok]
        points = points[near]
        center = np.median(points, axis=0)
    # 深度不准的画面方向仍然准，所以交会用全部视线。交角不够时不用，避免原地转身造成病态。
    lines = []
    for item in everything:
        direction = item["ray"] / np.linalg.norm(item["ray"])
        lines.append(np.eye(3) - np.outer(direction, direction))
    system = np.sum(lines, axis=0)
    if np.linalg.cond(system) < 100:
        meet = np.linalg.solve(system, sum(A @ o["origin"] for A, o in zip(lines, everything)))
        # 狭小目标的检测框中心移几像素，交会点就可能偏十几厘米。
        # 多视角深度已经一致时，不让交会推翻实测的距离。
        radius = np.median(np.linalg.norm(points - center, axis=1))
        limit = min(.42, max(.05, radius * 2)) if agree else .42
        if np.linalg.norm(meet - center) < limit:
            center = meet
        elif len(everything) >= 4 and np.linalg.norm(meet-center) > .35:
            # 同一前景（如桌沿）会反复贡献近深度。仅当所有视线都指向
            # 同一处，且有两次独立测距在那里时，按这组测距定位。
            anchors = [v for v in everything if math.dist(v["point"], meet) < .2
                       and v["support"] >= (6 if v["source"] == "lidar" else 20)]
            if (any(a["image"] != b["image"] and math.dist(a["origin"], b["origin"]) >= .5
                    for i, a in enumerate(anchors) for b in anchors[i+1:]) and
                    any(separated(a, b) for a in anchors for b in everything) and
                    all(np.linalg.norm(A @ (meet-v["origin"])) < .12 for A, v in zip(lines, everything))):
                views = anchors
                points = np.stack([v["point"] for v in views])
                center = np.median(points, axis=0)
                agree = True
    spread = float(np.sqrt(np.mean(np.sum((points - center)**2, axis=1))))
    best = max(views, key=lambda v: (v["box"][1] > 0, v["support"]))
    strong = sum(v["support"] >= (6 if v["source"] == "lidar" else 20) for v in views)
    return dict(id=ident, label=pick_label(views), x=round(float(center[0]), 4), y=round(float(center[1]), 4),
                z=round(float(center[2]), 4), views=len(everything), spread_m=round(spread, 3),
                certain=bool(agree and strong >= 2 and spread < .3), image=best["image"], box=best["box"],
                evidence=[dict(image=v["image"], box=v["box"], source=v["source"], samples=v["support"],
                               **({"raw_boxes": v["raw_boxes"]} if "raw_boxes" in v else {}))
                          for v in everything])


def center_panel(item, points):
    """斜着拍到的窄平面常只露出一侧。用独立雷达量到的两边修正横向中心。"""
    if not item["certain"] or not len(points):
        return
    center = np.array([item["x"], item["y"]])
    near = points[np.abs(points[:, 2] - item["z"]) < .12]
    near = near[np.linalg.norm(near[:, :2] - center, axis=1) < .42]
    if len(near) < 20 or np.ptp(near[:, 2]) < .09:
        return
    # 周围有别的物体、平面延伸到取样范围以外或只在一侧有回波时，不推测中心。
    delta = near[:, :2] - center
    values, axes = np.linalg.eigh(np.cov(delta.T))
    if values[0] > .025**2 or np.max(np.abs(delta @ axes[:, 0])) > .06:
        return
    along = delta @ axes[:, 1]
    lo, hi = np.quantile(along, [.04, .96])
    if (max(abs(along)) > .36 or lo > -.06 or hi < .06 or not .18 < hi-lo < .65
            or np.diff(np.sort(along)).max() > .08):
        return
    xy = center + .5 * (lo + hi) * axes[:, 1]
    item.update(x=round(float(xy[0]), 4), y=round(float(xy[1]), 4))


def detect_early(scene, vision):
    """识别物体只看照片，不必等重建做完。新照片先排上队，和 VGGT 同时进行。"""
    start = scene.data.get("indexed", 0) if scene.data["recon"] and (scene.reconstruction / "views.json").exists() else 0
    jobs = {}
    for frame in scene.frames[start:]:
        key = frame["file"]
        if key in scene.previews:
            jobs[key] = Future()
            jobs[key].set_result(scene.previews[key])
        else:
            jobs[key] = VISION_POOL.submit(vision.detect, scene.root / key, "")
    return jobs


def detect_frames(scene, vision, progress, check, query, picks, early):
    """只并行识别，工作线程不碰场景。按原始顺序存放结果，保证合并和物体编号稳定。early 是已经排上队的照片。"""
    n = len(picks)
    results = [None] * n
    pending = {}
    submitted = completed = 0
    try:
        while completed < n:
            while submitted < n and len(pending) < VISION_LIMIT:
                check()
                file = scene.frames[picks[submitted]]["file"]
                pending[early.get(file) or VISION_POOL.submit(vision.detect, scene.root / file, query)] = submitted
                submitted += 1
            done, _ = wait(pending, timeout=.05, return_when=FIRST_COMPLETED)
            check()
            for future in done:
                results[pending.pop(future)] = future.result()
                completed += 1
                progress("识别关键帧 %d / %d" % (completed, n), .65 + .25 * completed / n)
    finally:
        # 已发出的同步请求不能撤回。停止时立即放弃其结果，不等网络超时。
        for future in pending:
            future.cancel()
    return results


def reproject_views(scene, root, check):
    """复用识别框，不能复用上次融合的位姿、深度和三维坐标。"""
    boxes = {}
    by_image = {f["image"]: i for i, f in enumerate(scene.frames)}
    for item in json.loads((scene.reconstruction / "views.json").read_text()):
        i = by_image.get(item["image"])
        if i is not None:
            frame = scene.frames[i]
            for raw in raw_boxes(item):
                box = [v * s for v, s in zip(raw["box"], [frame["w"], frame["h"]] * 2)]
                boxes.setdefault(i, []).append(dict(label=raw["label"], box=box, asked=item.get("asked", False),
                                                     confirm=item.get("confirm")))
    views = locate_views(scene, boxes, boxes.values(), lambda *_: None, check, "", root)
    write_private(root / "views.json", json.dumps(views, ensure_ascii=False, default=lambda a: a.tolist()))


def locate_views(scene, picks, predictions, progress, check, query, root=None):
    """把每个识别框放到地图里，并记下它在哪间房。"""
    root = root or scene.reconstruction
    lidar = np.load(root / "support.npy" if (root / "support.npy").exists() else scene.root / "lidar.npy")
    camera, spaces = Camera(scene.data["geometry"]), scene.spaces()
    views = []
    for k, (i, detections) in enumerate(zip(picks, predictions)):
        check()
        frame = scene.frames[i]
        if detections:
            with np.load(root / ("%04d.npz" % i)) as data:
                data = dict(data)
            reference, current = None, []
            for detection in detections:
                asked = bool(query or detection.get("asked"))
                if not asked and str(detection.get("label")).strip() in STRUCTURE:
                    continue
                if reference is None and str(data["source"]) == "vggt" and lidar.size:
                    pose, K = data["pose"], camera.intrinsics(frame["w"], frame["h"])
                    depth = project_depth(lidar, pose, K, frame["w"], frame["h"])
                    reference = dict(pose=pose, K=K, source="lidar", depth=depth)
                    data["lidar_depth"] = depth
                item = observation(frame, data, detection)
                if reference is not None:
                    # 遮挡或纹理不足时模型可能把框投到后墙。用独立的雷达前景核对。
                    ref = observation(frame, reference, detection)
                    core = core_depth(item, data["depth"], data["lidar_depth"],
                                      scene.root / frame["file"]) if item else None
                    item = core or prefer_lidar(item, ref)
                    if core:
                        item.pop("layers", None)
                if item:
                    item["room"] = spaces.seen_from(item["origin"], item["point"]) if spaces else None
                    if detection.get("confirm"):
                        item["confirm"] = detection["confirm"]
                    current.append(dict(item, asked=asked))
            views.extend(unique_detections([v for v in current if not v.get("confirm")]))
            views.extend(v for v in current if v.get("confirm"))
        progress("核对关键帧 %d / %d" % (k + 1, len(picks)), .9 + .1 * (k + 1) / len(picks))
    originals = [v for v in views if not v.get("confirm")]
    resolve_layers(originals, spaces)
    if len(originals) == len(views):
        return originals
    # 定向追问有诱导性。没有独立视角和深度共识时，不能把模型猜出的框加入索引。
    by_image = {}
    for v in views:
        if v.get("confirm") and not any(
                u["image"] == v["confirm"] and u["room"] == v["room"] and same_kind(u["label"], v["label"])
                and separated(u, v) and math.dist(u["point"], v["point"]) < .3
                and u["support"] >= (6 if u["source"] == "lidar" else 20)
                and v["support"] >= (6 if v["source"] == "lidar" else 20) for u in originals):
            continue
        by_image.setdefault(v["image"], []).append(v)
    return [v for group in by_image.values() for v in unique_detections(group)]


def group_views(views, groups=None):
    """同一间房里、名称同类、位置相近的观测算同一件。"""
    if groups is None:
        groups = []
    for item in views:
        for group in groups:
            if (item["room"] == group[0]["room"] and all(same_kind(item["label"], name) for name in {v["label"] for v in group})
                    and np.linalg.norm(item["point"] - np.median([v["point"] for v in group], 0)) < .75):
                if any(v["image"] == item["image"] for v in group):
                    continue                  # 同一画面里相邻的两件不能算成一件
                group.append(item)
                break
        else:
            groups.append([item])
    return groups


def tracked_groups(past, known):
    """扩建后同一关键帧里的同一识别框仍指向原物体。先按证据恢复分组，再加入新框。

    使用本次重投影的坐标。隔门看到的物体在新房间分出后归属可能改变，按原框的
    新投影多数票确定房间，不能因为拓扑更新就重新编号或把两个房间的框合并。
    """
    def key(view):
        return view["image"], tuple(round(v, 6) for v in view["box"])

    lookup = {key(v): v for v in past}
    aliases = {key(dict(image=v["image"], box=b["box"])): key(v) for v in past for b in raw_boxes(v)}
    tracks, groups = {}, []
    for obj in sorted(known, key=lambda o: int(o["id"][1:]) if o["id"][1:].isdigit() else math.inf):
        matches = {}
        for evidence in obj.get("evidence", []):
            k = aliases.get(key(evidence), key(evidence))
            v = lookup.get(k)
            if v and related(v["label"], obj["label"]):
                matches[k] = v
        if matches:
            votes = Counter(v.get("room") for v in matches.values())
            room = max(votes, key=lambda k: (votes[k], k == obj.get("room")))
            group = [lookup.pop(k) for k, v in matches.items() if v.get("room") == room]
            groups.append(group)
            tracks[id(group)] = obj
    return groups, tracks, [v for v in past if key(v) in lookup]


def only_fragments(group, groups):
    """贴近大家具时，残缺的框会把物体中心投到另一处。保留同框出现过的独立物体。"""
    def clipped(v):
        a, b, c, d = v["box"]
        return sum((a < .01, b < .01, c > .99, d > .99))

    if any(v["asked"] or not clipped(v) for v in group):
        return False
    seen = {v["image"] for v in group}
    center = np.median([v["point"] for v in group], 0)
    short = group[0]["label"]
    if len(short) >= 2 and all(v["label"] == short for v in group):
        # 所有照片都只露出边沿、简称又恰好是全称的前半截时，避免把同一件重复编号。
        # 需要另一组有完整轮廓和至少两帧全称、三维位置相符，且从未同框出现为两件。
        for other in groups:
            if (len(other) > len(group) and other[0]["room"] == group[0]["room"]
                    and any(not clipped(v) for v in other) and all(v["image"] not in seen for v in other)
                    and sum(v["label"] != short and (v["label"].startswith(short) or part_label(v["label"], short))
                            and math.dist(v["point"], center) < .20 for v in other) >= 2
                    and np.linalg.norm(center - np.median([v["point"] for v in other], 0)) < .20):
                return True
    if not any(clipped(v) >= 2 for v in group):
        return False
    for other in groups:
        if (len(other) > len(group) and other[0]["room"] == group[0]["room"]
                and same_kind(other[0]["label"], group[0]["label"])
                and not any(v["image"] in seen for v in other)
                and sum(clipped(v) == 0 for v in other) >= 2
                and np.linalg.norm(center - np.median([v["point"] for v in other], 0)) < 1.25):
            return True
    return False


def index_objects(scene, vision, progress, check, query="", room=None, early=()):
    """没有 query 时识别并归并新拍的画面。旧接口的定向搜索也只能返回临时候选。"""
    if query:
        from .target import ID
        if ID.fullmatch(query.strip()):
            return []
    known = scene.data["objects"]
    file = scene.reconstruction / "views.json"
    past = json.loads(file.read_text()) if file.exists() else []
    for view in past:
        view.update({k: np.array(view[k]) for k in ("point", "origin", "ray")})
    spaces = scene.spaces()
    picks = [i for i, f in enumerate(scene.frames) if not room or not spaces or spaces.at(f["x"], f["y"]) == room]
    if not query:
        picks = picks[scene.data.get("indexed", 0) if file.exists() else 0:]
    else:
        picks = picks[:4]
    views = locate_views(scene, picks, detect_frames(scene, vision, progress, check, query, picks, dict(early)),
                         progress, check, query)
    check()
    groups, tracks, unassigned = ([], {}, []) if query else tracked_groups(past, known)
    group_views(unassigned + views, groups)
    groups = consolidate(groups, tracks)
    if not query:
        groups = [g for g in groups if id(g) in tracks or not only_fragments(g, groups)]
    count = max([scene.data.get("numbered", 0), *(int(o["id"][1:]) for o in known if o["id"][1:].isdigit())])
    reserved = {o["id"] for o in tracks.values()}
    free = [] if query else [o for o in known if o["id"] not in reserved]
    objects, pending = [], []
    lidar = np.load(scene.root / "lidar.npy", allow_pickle=False)
    for group in sorted(groups, key=len, reverse=True):
        item = dict(merge_views(group, None), room=group[0]["room"])
        if scene.floor and item["z"] > scene.floor.floor_z + .4:
            center_panel(item, lidar)
        # 贴近桌沿时，框可能占满画面，射线却落在桌子后面。地面以下的定位不能当导航目标。
        if scene.floor and item["z"] < (scene.data.get("recon") or {}).get("floor_z", scene.floor.floor_z) - .05:
            continue
        if len({v["image"] for v in group}) < 2:
            # 专项查找也不能把一个框算成已确认物体。保留足够深度支撑的独立候选。
            if group[0]["support"] >= (6 if group[0]["source"] == "lidar" else 20):
                count += 1
                pending.append(dict(item, id="u%d" % count, certain=False, pending=True))
            continue
        previous = tracks.get(id(group))
        same = previous or min((o for o in free if o.get("room") == item["room"] and same_kind(o["label"], item["label"])
                    and math.dist((o["x"], o["y"]), (item["x"], item["y"])) < .6),
                   key=lambda o: math.dist((o["x"], o["y"]), (item["x"], item["y"])), default=None)
        if previous:
            item["label"] = previous["label"]
        elif same:
            free.remove(same)
        else:
            count += 1
        objects.append(dict(item, id=same["id"] if same else "o%d" % count))
    check()
    if query:
        return objects + pending
    write_private(file, json.dumps([{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in view.items()}
                                    for view in past + views], ensure_ascii=False))
    scene.data.update(objects=objects, numbered=count, pending=pending, indexed=len(scene.frames))
    scene.previews.clear()
    scene.save()
    return objects

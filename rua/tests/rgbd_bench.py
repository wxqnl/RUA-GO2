"""离线双相机对照。sim 环境运行 capture，VGGT 环境运行 compare。全程没有 DDS 和运动命令。"""
import argparse
import json
import math
import os
import threading
from pathlib import Path

import numpy as np


def capture(root):
    """同一组静态姿态拍摄机头、独立的 RGB-D 和模拟 XT16。机头真深度只交给评分。"""
    os.environ["GO2_RUA_LAYOUT"] = "clutter"
    import mujoco
    from rua.config import DEFAULTS
    from rua.geometry import Camera, rotation
    from rua.native.driver import MOUNT
    from rua.recon import thumbnail
    from rua.space import tidy
    from rua.world.body import STAND
    from rua.world.dog import XT16
    from rua.world.eye import CAMERA_SIZE, Eye

    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    state = np.zeros(19)
    state[7:] = STAND
    w, h = CAMERA_SIZE
    eye = Eye(state, threading.Lock())
    eye.head = mujoco.Renderer(eye.model, h, w)
    rng = np.random.default_rng(2026)
    camera = Camera(DEFAULTS["geometry"])
    K = thumbnail(camera.intrinsics(w, h), (w, h), (518, 294))
    lidar, poses, truth = [], [], []
    groups = np.array([0, 1, 0, 0, 0, 0], np.uint8)
    try:
        for i, x in enumerate(np.linspace(-3.48, -1.66, 12)):
            y = 1.35 + .14 * math.cos(i / 3.)
            yaw = math.atan2(3.58 - y, -2.6 - x)
            state[:7] = x, y, DEFAULTS["geometry"]["body_height"], math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)
            (root / ("%02d.jpg" % i)).write_bytes(eye.render("head", {}))
            (root / ("%02d.rgbd" % i)).write_bytes(eye.rgbd())
            eye.head.enable_depth_rendering()
            depth = eye.head.render()
            eye.head.disable_depth_rendering()
            u, v = ((np.arange(a) + .5) * b / a for a, b in ((518, w), (294, h)))
            truth.append(depth[np.ix_(v.astype(int), u.astype(int))])
            poses.append(camera.in_map(dict(x=x, y=y, yaw=yaw)))
            mujoco.mj_forward(eye.model, eye.data)
            R = rotation(yaw=yaw)
            start = state[:3] + R @ MOUNT
            rays = XT16 @ R.T
            ids, dist = np.empty(len(rays), np.int32), np.empty(len(rays))
            mujoco.mj_multiRay(eye.model, eye.data, start, rays.ravel(), groups, 1, -1, ids, dist, None, len(rays), 10.)
            use = (dist > .2) & (dist < 10.)
            lidar.append(start + rays[use] * (dist[use] + rng.normal(0., .008, use.sum()))[:, None])
    finally:
        eye.head.close()
        if eye.sensor:
            eye.sensor.close()
    np.savez(root / "given.npz", poses=poses, K=K, lidar=tidy(np.concatenate(lidar)))
    np.save(root / "truth.npy", np.stack(truth))


def compare(root, source, model, device):
    from rua.vggt_worker import run
    files = sorted(root.glob("*.jpg"))
    ids = [f.stem for f in files]
    assert len(ids) == 12
    raws = [str(root / (key + ".npz")) for key in ids]
    names = [key + ".npz" for key in ids]
    depths, report = [], {}
    for name in ("off", "on"):
        out = root / name
        out.mkdir(mode=0o700, exist_ok=True)
        todo = [dict(file=str(f), raw=r) for f, r in zip(files, raws) if not Path(r).exists()]
        request = dict(source=source, model=model, device=device, files=list(map(str, files)), size=[1280, 720],
                       given=str(root / "given.npz"), floor_z=0., names=names, out=str(out), raws=raws,
                       todo=todo, cuts=list(range(4, len(todo), 4)),
                       rgbd=[str(f.with_suffix(".rgbd")) for f in files] if name == "on" else [])
        report[name] = run(request)
        depths.append(np.stack([np.load(out / file)["depth"] for file in names]))
    if report["on"]["voxel_m"] != report["off"]["voxel_m"]:
        raise ValueError("体素不同，不能直接比较面积")
    truth = np.load(root / "truth.npy")
    common = (truth > .2) & (truth < 5.) & (depths[0] > 0) & (depths[1] > 0)
    report["common_pixels"] = int(common.sum())
    for d, name in zip(depths, ("off", "on")):
        delta = np.abs(d[common] - truth[common])
        report[name].update(p50_mm=round(float(np.median(delta)) * 1000, 2),
                            p90_mm=round(float(np.percentile(delta, 90)) * 1000, 2))
    print(json.dumps(report, ensure_ascii=False))
    (root / "comparison.json").write_text(json.dumps(report, indent=2))
    if not report["on"]["rgbd_frames"]:
        raise ValueError("没有一帧实测深度通过配准")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=["capture", "compare"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", default="vggt")
    parser.add_argument("--model", default="facebook/VGGT-1B")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.op == "capture":
        capture(args.root)
    else:
        compare(args.root, args.source, args.model, args.device)

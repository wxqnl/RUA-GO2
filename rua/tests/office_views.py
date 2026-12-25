"""办公室几何验收。离线执行，不启动服务或 DDS，不向模型或导航传入真值。"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

# 从实拍中取门框、墙面挂画、桌沿等锚点估算，单位米和角度。没有拍摄设备的标定参数。
# 编号、相机光心、朝向、仰角、竖直视场、是否横向。
VIEWS = (
    (3898, (1.791, -2.676, 1.816), 122.33, -20.40, 68.65, False),
    (3899, (.406, -.112, 1.614), 73.18, -18.06, 73.60, False),
    (3900, (-.559, .927, 1.482), 89.24, -20.10, 72.50, False),
    (3901, (.155, 1.432, 1.551), -66.07, -14.03, 60.17, True),
    (3902, (-.031, 1.595, 1.568), -97.48, -13.93, 44.97, True),
    (3903, (1.990, -.689, 1.322), -96.40, -9.40, 69.58, False),
)


def pair(out, photos, idx, frame):
    """实拍只在导出时读取，与渲染并排，保留整幅视场。"""
    from PIL import Image, ImageOps
    with Image.open(next(photos.glob(f"IMG_{idx}*.jpg"))) as photo:
        left = ImageOps.exif_transpose(photo).convert("RGB")
        left = left.resize((round(left.width*frame.height/left.height), frame.height), Image.Resampling.LANCZOS)
    im = Image.new("RGB", (left.width+12+frame.width, frame.height), "#f4f4f2")
    im.paste(left)
    im.paste(frame, (left.width+12, 0))
    im.save(out/f"pair_{idx}.jpg", quality=94, subsampling=0)


def cameras(out, photos=None):
    import mujoco as m
    from PIL import Image
    from rua.world.room import build
    from rua.world.layouts import current

    model = build()
    data = m.MjData(model)
    m.mj_resetDataKeyframe(model, data, 0)
    m.mj_forward(model, data)
    opt = m.MjvOption()
    opt.geomgroup[2:4] = 0
    for horizontal in (True, False):
        h, w = (960, 1280) if horizontal else (1280, 960)
        with m.Renderer(model, h, w) as renderer:
            for idx, eye, az, el, fovy, wide in VIEWS:
                if wide != horizontal:
                    continue
                a, b = np.radians([az, el])
                v = np.array([np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)])
                camera = m.MjvCamera()
                camera.distance, camera.azimuth, camera.elevation = 1., az, el
                camera.lookat = eye + v
                model.vis.global_.fovy = fovy
                renderer.update_scene(data, camera, scene_option=opt)
                frame = Image.fromarray(renderer.render())
                frame.save(out/f"{idx}.jpg", quality=96)
                if photos:
                    pair(out, photos, idx, frame)
    # 这里使用模型内置机头镜头，和实时仿真相同。姿态是指定位置的站立快照。
    stats = {}
    with m.Renderer(model, 720, 1280) as renderer:
        for name, (x, y, yaw) in (("start", current().start), ("door", (1.74, -1.87, -1.77)),
                                  ("hall", (1.11, -3.45, -.42))):
            data.qpos[:7] = x, y, .31, math.cos(yaw/2), 0, 0, math.sin(yaw/2)
            m.mj_forward(model, data)
            renderer.update_scene(data, "head")
            rgb = renderer.render()
            Image.fromarray(rgb).save(out/(name+".jpg"), quality=96)
            gray = rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)
            stats[name] = dict(white_pct=float((gray >= 250).mean()*100),
                               black_pct=float((gray <= 5).mean()*100),
                               p1_p50_p99=np.percentile(gray, [1, 50, 99]).tolist())
    print(stats)
    (out/"exposure.json").write_text(json.dumps(stats, indent=2))


def loop(out):
    """从起点站立一秒，以真实行走策略绕办公室中央走一圈，同时读生产 XT16 的射线。"""
    from rua.world.layouts import current
    from rua.world.body import Body
    from rua.world.dog import XT16, MOUNT
    from rua.world.sensors import sample
    import mujoco as m

    body = Body(*current().start)
    data = body.data
    rng = np.random.default_rng(226)
    scans, path = [], []
    goals = [(1.04, .58), (.42, .74), (-.01, .59), (-.008, .16), (.60, .05),
             (1.007, -.37), (1.31, -1.21), (1.51, -1.51), (1.47, -.83), current().start[:2]]
    start = body.t
    settled = None
    for step in range(5000):
        if step % 10 == 0:
            R = np.empty(9)
            m.mju_quat2Mat(R, data.qpos[3:7])
            R = R.reshape(3, 3)
            scan = sample(body.model, data, data.qpos[:3], R, XT16, MOUNT, rng)
            scans.append(((scan + MOUNT) @ R.T + data.qpos[:3]).astype('f'))
            path.append([body.t - start, *data.qpos[:3], body.yaw(), len(scan)])
        if goals and body.t - start > 1.:
            dx, dy = np.array(goals[0])-data.qpos[:2]
            turn = math.remainder(math.atan2(dy, dx)-body.yaw(), 2*math.pi)
            if math.hypot(dx, dy) < .105:
                goals.pop(0)
                body.go(0, 0, 0)
            else:
                speed = min(.245, 1.25*math.hypot(dx, dy)) if abs(turn) < .56 else 0.
                body.go(speed, 0., np.clip(2.*turn, -.68, .68))
        elif not goals:
            turn = math.remainder(current().start[2]-body.yaw(), math.tau)
            if abs(turn) > .075 and settled is None:
                body.go(0, 0, np.clip(2*turn, -.68, .68))
            else:
                body.go(0, 0, 0)
                settled = settled or body.t
                if body.t - settled > 2:
                    break
        for _ in range(10):
            body.step()
    route = np.array(path)
    result = dict(sweeps=len(scans), points=sum(map(len, scans)), collisions=body.hits,
                  length_m=float(np.linalg.norm(np.diff(route[:, 1:3], axis=0), axis=1).sum()),
                  elapsed_s=body.t-start, finished=bool(settled and not body.walking and body.upright()),
                  home_error_m=math.dist(current().start[:2], data.qpos[:2]))
    print(result, flush=True)
    np.save(out/"xt16.npy", np.concatenate(scans))
    np.savetxt(out/"loop.csv", route, delimiter=",", header="seconds,x,y,z,yaw,points", comments="")
    (out/"loop.json").write_text(json.dumps(result, indent=2))
    if body.hits or not result["finished"]:
        raise RuntimeError("办公室试走未正常结束")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", choices=["cameras", "loop"])
    parser.add_argument("--photos", type=Path, help="指定实拍目录时另外导出左右对照图")
    args = parser.parse_args()
    os.environ.update(GO2_RUA_LAYOUT="office", GO2_RUA_DOORS="photo", GO2_RUA_REAL_NOISE="0")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.only != "loop":
        cameras(args.out, args.photos)
    if args.only != "cameras":
        loop(args.out)

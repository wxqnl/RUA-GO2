"""第二步：相机装在狗身上的位置和朝向，以及画面比位姿晚多少。

标定板固定不动，人用遥控器带着狗在它前面停十几处。每一处都有原厂建图给的机身位姿、机身倾角，和
照片里标定板的角点；安装位置对了，所有照片推出来的标定板就会落在同一个地方。

只有平面运动时，镜头高度和标定板高度分不开，所以纸下沿离地多高要由人量好告诉程序。
"""
import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from ..config import DEFAULTS
from ..geometry import CAMERA_AXES, rotation, wrap
from . import board as paper
from .lens import Lens, straight

GUESS = DEFAULTS["geometry"]
TILT = rotation(pitch=math.radians(GUESS["camera_pitch_deg"]))
START = np.array([0., 0., 0., GUESS["camera_forward"], 0., GUESS["camera_height"]])
BODY = .32                                                       # 真机站立时机身原点离地，只用来算倾斜时的力臂
# 各种误差大概多大。原厂位姿有一两厘米的抖动，不能当成准确值。
PX = .5
FIX = np.array([.015, .015, math.radians(.4), math.radians(.3), math.radians(.3), .008])      # x y 朝向 横滚 俯仰 高度
SHEET = np.array([math.radians(2.), math.radians(1.), .003])     # 板子前后倾、纸歪、离地高度量得不准


def turned(m):
    """相机安装朝向：机身系里的旋转，不含相机系的轴定义。"""
    return TILT @ cv2.Rodrigues(m[:3])[0]


def lens_at(m, stop, fix=np.zeros(6), body=BODY):
    """某一处的相机在地图里的 R、t。地图高度从地面算起。"""
    x, y, yaw = stop["pose"]
    R = rotation(stop["rpy"][0] + fix[3], stop["rpy"][1] + fix[4], yaw + fix[2])
    return R @ turned(m) @ CAMERA_AXES, np.array([x + fix[0], y + fix[1], body + fix[5]]) + R @ [m[3], m[4], m[5] - body]


def corners(b, ids, height, square):
    """标定板角点在地图里的位置。b：图案下沿中点 x、y，正面朝向，前后倾，歪，高度误差。"""
    flat = paper.board(1).getChessboardCorners()[ids] * (square / paper.SQUARE)
    local = flat - [paper.COLS * square / 2, paper.ROWS * square, 0.]
    a = b[2]
    R = np.array([[-math.sin(a), 0., -math.cos(a)], [math.cos(a), 0., -math.sin(a)], [0., -1., 0.]])
    margin = paper.MARGIN * square / paper.SQUARE
    return local @ (R @ cv2.Rodrigues(np.array([b[3], 0., b[4]]))[0]).T + [b[0], b[1], height + margin + b[5]]


def predict(lens, m, stop, points, fix=np.zeros(6)):
    R, t = lens_at(m, stop, fix)
    return lens.pixels((points - t) @ R)


def first(lens, m, stop, number, square):
    """只用一处的照片粗略放一下标定板，给求解做起点。"""
    ids, p = stop["seen"][number]
    found = lens.locate(paper.board(1).getChessboardCorners()[ids].astype(float) * (square / paper.SQUARE), p)
    if not found:
        return None
    R, t = lens_at(m, stop)
    at = R @ (found[0] @ [paper.COLS * square / 2, paper.ROWS * square, 0.] + found[1]) + t
    away = R @ found[0][:, 2]
    return np.array([at[0], at[1], math.atan2(-away[1], -away[0]), 0., 0., 0.])


def fit(lens, stops, heights, square):
    """返回安装参数、各标定板、每处位姿的修正、安装参数的标准差。"""
    numbers = sorted({n for s in stops for n in s["seen"]})
    boards = [next(b for b in (first(lens, START, s, n, square) for s in stops if n in s["seen"]) if b is not None) for n in numbers]
    split = 6 + 6 * len(numbers)

    def unpack(v):
        return v[:6], dict(zip(numbers, v[6:split].reshape(-1, 6))), v[split:].reshape(-1, 6)

    def residual(v):
        m, b, fixes = unpack(v)
        out = [(fixes / FIX).ravel()] + [b[n][3:] / SHEET for n in numbers]
        for stop, fix in zip(stops, fixes):
            for n, (ids, p) in stop["seen"].items():
                out.append((predict(lens, m, stop, corners(b[n], ids, heights[n], square), fix) - p).ravel() / PX)
        return np.concatenate(out)
    scale = np.concatenate([[.02, .02, .02, .02, .02, .02], np.tile([.05, .05, .05, .02, .02, .003], len(numbers)), np.tile(FIX, len(stops))])
    found = least_squares(residual, np.concatenate([START, *boards, np.zeros(6 * len(stops))]), x_scale=scale, loss="soft_l1", f_scale=3.)
    m, b, fixes = unpack(found.x)
    return m, b, fixes, np.sqrt(np.diag(np.linalg.pinv(found.jac.T @ found.jac)))[:6]


def miss(lens, m, b, stop, heights, square):
    """用安装参数和原始位姿预测标定板，和照片里的实际位置差多少：像素，和折合到标定板处的米。"""
    px, far = [], []
    for n, (ids, p) in stop["seen"].items():
        if n in b:
            points = corners(b[n], ids, heights[n], square)
            px.append(np.linalg.norm(np.median(predict(lens, m, stop, points) - p, 0)))
            far.append(np.linalg.norm(points.mean(0) - lens_at(m, stop)[1]))
    return (float(np.mean(px)), float(np.mean(np.array(px) * far) / lens.K[0, 0])) if px else (math.nan, math.nan)


def solve(lens, stops, heights, square=paper.SQUARE):
    stops = list(stops)
    for _ in range(3):                                           # 位姿跳了一下的那几处不要
        m, b, fixes, std = fit(lens, stops, heights, square)
        off = np.abs(fixes / FIX).max(1)
        keep = off < max(3.5, 3 * float(np.median(off)))
        if keep.all() or keep.sum() < 10:
            break
        stops = [s for s, k in zip(stops, keep) if k]
    out = []                                                     # 轮流留出四分之一不参与计算，再去预测它们
    for k in range(4):
        m_, b_, _, _ = fit(lens, [s for i, s in enumerate(stops) if i % 4 != k], heights, square)
        out += [miss(lens, m_, b_, s, heights, square) for i, s in enumerate(stops) if i % 4 == k]
    out = np.array(out)
    R = turned(m)
    pitch = math.asin(-R[2, 0])
    angles = math.atan2(R[2, 1], R[2, 2]), pitch, math.atan2(R[1, 0], R[0, 0])
    return m, b, dict(forward=round(float(m[3]), 4), left=round(float(m[4]), 4), height=round(float(m[5]), 4),
                      roll_deg=round(math.degrees(angles[0]), 3), pitch_deg=round(math.degrees(angles[1]), 3),
                      yaw_deg=round(math.degrees(angles[2]), 3),
                      std_deg=np.degrees(std[:3]).round(3).tolist(), std_m=std[3:].round(4).tolist(),
                      held_out_px=round(float(np.nanmedian(out[:, 0])), 2), held_out_m=round(float(np.nanmedian(out[:, 1])), 4),
                      worst_m=round(float(np.nanmax(out[:, 1])), 4), used=len(stops))


def along(track, when):
    """按时间插值位姿。返回 (x, y, yaw) 和朝向变化速度，没有位姿的时刻是 nan。"""
    t, yaw = track[:, 0], np.unwrap(track[:, 3])
    pose = np.stack([np.interp(when, t, v, np.nan, np.nan) for v in (track[:, 1], track[:, 2], yaw)], 1)
    i = np.clip(np.searchsorted(t, when), 1, len(t) - 1)
    gap = t[i] - t[i - 1]
    pose[gap > .5] = np.nan
    return pose, np.abs(yaw[i] - yaw[i - 1]) / np.maximum(gap, 1e-3)


def lag(lens, m, b, frames, track, heights, square=paper.SQUARE):
    """画面比位姿晚多少秒。狗转动时，时间差会让标定板偏离预测位置，找偏得最少的那个时间差。"""
    track = np.asarray(track, float)
    frames = [dict(f, seen={n: v for n, v in f["seen"].items() if n in b}) for f in frames]
    at = np.array([f["at"] for f in frames])
    tries, every = np.arange(-.15, .605, .01), []
    for tau in tries:
        pose, _ = along(track, at - tau)
        row = []
        for f, q in zip(frames, pose):
            stop = dict(pose=q, rpy=f["rpy"], seen=f["seen"])
            row.append(miss(lens, m, b, stop, heights, square)[0] if np.isfinite(q).all() and f["seen"] else np.nan)
        every.append(row)
    every = np.array(every)
    every = every[:, np.isfinite(every).all(0)]
    if every.shape[1] < 15:
        return None
    cost = np.minimum(every, 150.).mean(1)
    i = int(np.clip(cost.argmin(), 1, len(cost) - 2))
    a, c, d = cost[i - 1:i + 2]
    best = tries[i] + .01 * .5 * (a - d) / max(1e-9, a - 2 * c + d)
    return dict(delay_s=round(float(best), 3), px=round(float(cost.min()), 1), px_without=round(float(cost[abs(tries).argmin()]), 1),
                frames=int(every.shape[1]))


def wall(points, b, floor_z):
    """标定板背后那面墙，雷达看到的和相机推出来的差多少。雷达没有参与求解，所以这是独立的核对。"""
    n, side = np.array([math.cos(b[2]), math.sin(b[2])]), np.array([-math.sin(b[2]), math.cos(b[2])])
    d = points[:, :2] - b[:2]
    out, across, up = d @ n, d @ side, points[:, 2] - floor_z
    keep = (np.abs(out) < .25) & (np.abs(across) < .6) & (up > .1) & (up < 1.3)
    out, across = out[keep], across[keep]
    for _ in range(6):
        if len(out) < 150 or np.ptp(across) < .25:
            return None
        k = np.polyfit(across, out, 1)
        r = out - np.polyval(k, across)
        near = np.abs(r - np.median(r)) < max(.02, 2. * float(np.median(np.abs(r))))
        if near.all():
            break
        out, across = out[near], across[near]
    return dict(gap_m=round(float(k[1]), 4), turn_deg=round(math.degrees(math.atan(k[0])), 2), points=len(out))


def settings(lens, info, width=1280, height=720):
    """换成 RUA 的设置。装歪的横滚和偏航在拉直画面时一起转掉，之后的代码只需要知道低头角。"""
    pitch = math.radians(info["pitch_deg"])
    real = rotation(math.radians(info["roll_deg"]), pitch, math.radians(info["yaw_deg"])) @ CAMERA_AXES
    turn = real.T @ rotation(pitch=pitch) @ CAMERA_AXES
    f = straight(lens, width, height, turn)
    geometry = dict(camera_forward=info["forward"], camera_left=info["left"], camera_height=info["height"],
                    camera_pitch_deg=info["pitch_deg"], focal_ratio=round(f / width, 5))
    if info.get("body_height"):
        geometry["body_height"] = info["body_height"]
    return dict(geometry=geometry, camera=dict(lens.spec(), turn=turn.round(8).tolist(), focal=round(f, 3), width=width, height=height,
                                               delay=info.get("delay_s") or 0.))

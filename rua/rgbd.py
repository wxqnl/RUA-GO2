"""在 VGGT 环境中把同期 D435i 的实测 Z 投到拉直的机头照片。

D435i 的彩色镜头不是机头镜头。先用出厂外参把深度投到它自己的彩色图，
再利用多组照片中的同名点共同估算安装外参。不假定两台相机共轴。
"""
import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .geometry import apply, backproject, rigid


def intrinsics(lens):
    # RealSense 像素中心从 0 开始，RUA 从 0.5 开始。只接收已校正的针孔流。
    if np.any(lens.get("coeffs", [])) or min(lens["fx"], lens["fy"]) <= 0:
        raise ValueError("需要已去畸变的 D435i 图像")
    return np.array([[lens["fx"], 0., lens["ppx"] + .5], [0., lens["fy"], lens["ppy"] + .5], [0., 0., 1.]])


def project(xyz, K, shape):
    """前景优先。近邻没有深度分层时才允许填一个像素的采样缝。"""
    h, w = shape
    xyz = xyz[(xyz[:, 2] > .2) & (xyz[:, 2] < 5.)]
    uv = (xyz[:, :2] / xyz[:, 2:] * K.diagonal()[:2] + K[:2, 2])
    ok = (uv >= 0).all(1) & (uv[:, 0] < w) & (uv[:, 1] < h)
    u, v = uv[ok].astype(int).T
    z = np.full((h, w), np.inf, np.float32)
    np.minimum.at(z, (v, u), xyz[ok, 2])
    low = cv2.erode(z, None)
    z[~np.isfinite(z)] = 0
    high = cv2.dilate(z, None)
    fill = (z == 0) & (high > 0) & (high - low < .015 + .015 * high)
    z[fill] = (high[fill] + low[fill]) / 2
    return z


def color_cloud(z16, calibration, units):
    """原生 16 位图 → D435i 彩色光学系。深度单位随数据读，0 和飞点不参与。"""
    lens, ext = calibration["depth"], calibration["depth_to_color"]
    if z16.dtype != np.uint16 or z16.shape != (lens["height"], lens["width"]) or not 0 < units < .1:
        raise ValueError("深度格式或单位错误")
    d = z16.astype(np.float32) * np.float32(units)
    d[(d < .2) | (d > 5.) | (np.abs(cv2.medianBlur(d, 3) - d) > .02 + .02 * d)] = 0.
    return backproject(d, intrinsics(lens), rigid(ext["R"], ext["t_m"]))[0]


def color_depth(z16, calibration, units):
    xyz, color = color_cloud(z16, calibration, units), calibration["color"]
    return project(xyz, intrinsics(color), (color["height"], color["width"]))


def matches(gray, depth, K, head):
    """找 D435i 彩色光学系的三维点，以及它们在机头图里的像素。"""
    def features(im):
        keys, desc = cv2.SIFT_create(2500, contrastThreshold=.012).detectAndCompute(im, None)
        if len(keys) < 20:
            raise ValueError("纹理不足")
        return np.array([k.pt for k in keys]) + .5, np.sqrt(desc / np.maximum(desc.sum(1, keepdims=True), 1e-6))

    a, x = features(gray)
    b, y = features(head)
    match = cv2.BFMatcher()
    back = {m.queryIdx: m.trainIdx for m in match.match(y, x)}
    pairs = [(m.queryIdx, m.trainIdx) for m, n in match.knnMatch(x, y, k=2)
             if m.distance < .77 * n.distance and back.get(m.trainIdx) == m.queryIdx]
    if len(pairs) < 8:
        raise ValueError("两台相机没有足够的同名点")
    i, j = np.array(pairs).T
    u, v = a[i].astype(int).T
    z = depth[v, u]
    span = cv2.dilate(depth, None)[v, u] - cv2.erode(depth, None)[v, u]
    good = (z > .2) & (span < .025 + .02 * z)
    xyz = np.column_stack(((a[i] - K[:2, 2]) / K.diagonal()[:2] * z[:, None], z))[good]
    uv = b[j][good]
    if len(uv) < 6:
        raise ValueError("有效同名点过少")
    # 给每张照片相同的上限，以免全由某一张纹理密集的图决定。
    take = np.linspace(0, len(uv)-1, min(100, len(uv)), dtype=int)
    return xyz[take], uv[take]


def solve(pairs, target, size):
    """所有帧共用同一安装外参。内点必须覆盖至少三个时刻和足够大的视场。"""
    if len(pairs) < 3:
        raise ValueError("可标定的画面不足")
    xyz, uv = (np.concatenate(x) for x in zip(*pairs))
    frame = np.repeat(np.arange(len(pairs)), [len(x) for x, _ in pairs])
    tolerance = max(2., size[0] * .003)
    ok, r, t, subset = cv2.solvePnPRansac(xyz, uv, target, None, iterationsCount=500, reprojectionError=tolerance,
                                         confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or len(subset) < max(32, .35 * len(uv)):
        raise ValueError("相机定位不可信")
    at = subset.ravel()
    if (np.bincount(frame[at]) >= 6).sum() < 3:
        raise ValueError("相机间外参没有跨帧共识")
    r, t = cv2.solvePnPRefineLM(xyz[at], uv[at], target, None, r, t)
    err = np.linalg.norm(cv2.projectPoints(xyz[at], r, t, target, None)[0][:, 0] - uv[at], axis=1)
    cover = cv2.contourArea(cv2.convexHull(uv[at].astype(np.float32))) / np.prod(size)
    if (not np.isfinite(err).all() or np.median(err) > tolerance * .6 or cover < .035
            or np.linalg.norm(t) > .65 or np.linalg.norm(r) > np.radians(50)):
        raise ValueError("相机间外参或重投影误差异常")
    return rigid(cv2.Rodrigues(r)[0], t.ravel()), float(np.median(err))


def decode(packet, color=True):
    if packet["source"] != "camera" or not abs(packet["dt"]) <= .04:
        raise ValueError("深度不同步")

    def read(key, flags):
        data = cv2.imdecode(np.frombuffer(base64.b64decode(packet[key], validate=True), np.uint8), flags)
        if data is None:
            raise ValueError("相机数据不完整")
        return data

    cal = packet["calibration"]
    xyz = color_cloud(read("png", cv2.IMREAD_UNCHANGED), cal, packet["units_m"])
    if not color:
        return xyz
    gray = read("jpeg", cv2.IMREAD_GRAYSCALE)
    if gray.shape != (cal["color"]["height"], cal["color"]["width"]):
        raise ValueError("相机分辨率不匹配")
    return xyz, gray, intrinsics(cal["color"])


BAD_PAIR = (OSError, ValueError, KeyError, TypeError, IndexError, cv2.error)


def collect(paths, files, target, shape, size, cache=None, color=None, check=None):
    """一批安装参数只标定一次。按场景和相机参数缓存，不把另一套设备的外参套过来。"""
    from .config import write_private
    measured = [None] * len(files)
    ids = [i for i, path in enumerate(paths) if path]
    report = dict(rgbd_pairs=len(ids), rgbd_frames=0)
    small = target * [[shape[1] / size[0]], [shape[0] / size[1]], [1]]
    pairs, signature, relative = [], None, None
    for i in (ids[k] for k in np.linspace(0, len(ids)-1, min(24, len(ids)), dtype=int)):
        if check:
            check()
        try:
            packet = json.loads(Path(paths[i]).read_bytes())
            xyz, gray, K = decode(packet)
            if signature is None:
                spec = packet["calibration"]
                if color is not None:
                    # 录像只有 D435i 自己的彩色画面，点已在这个光学系。绝不拿它冒充机头相机。
                    if spec["color"] == color and np.allclose(target, K) and gray.shape[::-1] == size:
                        relative, error = np.eye(4), None
                        report["rgbd_factory"] = True
                    break
                key = json.dumps([spec, target.tolist()], sort_keys=True).encode()
                signature = hashlib.sha256(key).hexdigest()
                if cache and cache.is_file():
                    try:
                        saved = json.loads(cache.read_text())
                        T = np.array(saved["pose"], dtype=float)
                        error = float(saved["error"])
                        if (saved["signature"] == signature and T.shape == (4, 4) and np.isfinite(T).all()
                                and np.allclose(T[3], [0., 0., 0., 1.]) and np.linalg.norm(T[:3, 3]) <= .65
                                and np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3))
                                and np.linalg.det(T[:3, :3]) > 0 and np.trace(T[:3, :3]) >= 1 + 2 * np.cos(np.radians(50))
                                and 0 <= error <= max(2., size[0] * .003) * .6):
                            relative = T
                            break
                    except BAD_PAIR:
                        pass
            if packet["calibration"] != spec:
                continue
            head = cv2.imread(files[i], cv2.IMREAD_GRAYSCALE)
            if head is not None and head.shape[::-1] == size:
                pairs.append(matches(gray, project(xyz, K, gray.shape), K, head))
        except BAD_PAIR:
            continue
    if relative is None:
        try:
            relative, error = solve(pairs, target, size)
        except (ValueError, cv2.error):
            report["rgbd_reason"] = "多帧配准没有通过，保留雷达和 VGGT"
            return measured, report
        if cache:
            write_private(cache, json.dumps(dict(signature=signature, pose=relative.tolist(), error=error)))
    report.update(rgbd_reproject_px=round(error, 2) if error is not None else None, rgbd_pose=relative.tolist())
    # 彩色视场窄，只用于找外参。按原始深度点投一次，保留两边超出彩色视场的实测值。
    for i in ids:
        if check:
            check()
        try:
            packet = json.loads(Path(paths[i]).read_bytes())
            if packet["calibration"] != spec:
                continue
            z = project(apply(relative, decode(packet, False)), small, shape)
            if (z > 0).mean() >= .03:
                measured[i] = z
                report["rgbd_frames"] += 1
        except BAD_PAIR:
            continue
    return measured, report

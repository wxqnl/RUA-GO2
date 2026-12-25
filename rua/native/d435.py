"""关键帧和原始录像共用一个 USB 采集进程。退出或相机被占用不影响主驱动。"""
import base64
import collections
import json
import os
import sys
import threading
import time


def sample_time(frame, rs, now, wall):
    """系统时间可直接换到单调时钟。硬件时钟没有共同原点，只能退到到达时间。"""
    domain = frame.get_frame_timestamp_domain()
    if domain in (rs.timestamp_domain.global_time, rs.timestamp_domain.system_time):
        stamp = frame.get_timestamp()
    else:
        arrival = rs.frame_metadata_value.time_of_arrival
        if not frame.supports_frame_metadata(arrival):
            return None
        stamp = frame.get_frame_metadata(arrival)
    lag = wall - stamp * .001
    return now - max(lag, 0.) if -.01 <= lag <= .25 else None


def encode(z16, bgr, calibration, units, dt):
    import cv2
    ok, data = cv2.imencode(".png", z16, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ok2, jpeg = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not (ok and ok2):
        raise ValueError("相机编码失败")
    return dict(source="camera", dt=dt, calibration=calibration, units_m=units,
                png=base64.b64encode(data).decode(), jpeg=base64.b64encode(jpeg).decode())


def retain(history, when, cal, path, since=0.):
    """只给入选的关键帧做压缩。未入选的帧不做颜色转换、PNG、JPEG 或 JSON 编码。"""
    if when < since:
        return
    pair = min((p for p in history.copy() if p[0] >= since), key=lambda p: abs(p[0] - when), default=None)
    if pair is None or abs(pair[0] - when) > .04:
        return
    stamp, depth, color, units = pair
    item = encode(depth, color, cal, units, stamp - when)
    with open(path + ".part", "w") as f:
        json.dump(item, f, separators=(",", ":"))
    os.replace(path + ".part", path)


def capture(folder, rate=0.):
    if rate:
        out = os.fdopen(os.dup(1), "wb")
        os.dup2(2, 1)
    import socket
    import cv2
    import numpy as np
    import pyrealsense2 as rs

    parent = os.getppid()
    # 两套控制台或独立采集命令不能同时进入 SDK。进程退出，Linux 自动释放。
    guard = socket.socket(socket.AF_UNIX)
    guard.bind("\0go2-rua-d435")
    os.nice(5)
    cv2.setNumThreads(1)
    ctx = rs.context()
    devices = [d for d in ctx.query_devices() if d.get_info(rs.camera_info.name).split()[-1].upper() in ("D435", "D435I")]
    if len(devices) != 1:
        return
    cfg = rs.config()
    cfg.enable_device(devices[0].get_info(rs.camera_info.serial_number))
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
    pipe = rs.pipeline(ctx)
    last = -1.
    active = pipe.start(cfg)

    def intrinsics(profile):
        p = profile.as_video_stream_profile().get_intrinsics()
        return dict(width=p.width, height=p.height, fx=p.fx, fy=p.fy, ppx=p.ppx, ppy=p.ppy,
                    model=str(p.model), coeffs=list(p.coeffs))

    try:
        dp, cp = active.get_stream(rs.stream.depth), active.get_stream(rs.stream.color)
        ex = dp.get_extrinsics_to(cp)
        cal = dict(depth=intrinsics(dp), color=intrinsics(cp),
                   depth_to_color=dict(R=np.array(ex.rotation).reshape(3, 3, order="F").tolist(), t_m=list(ex.translation)))
        history, done = collections.deque(maxlen=30), threading.Event()

        def requested():
            try:
                for line in sys.stdin.buffer:
                    k, when, since = line.split()
                    retain(history, float(when), cal, os.path.join(folder, "%d.rgbd" % int(k)), float(since))
            finally:
                done.set()
        threading.Thread(target=requested, daemon=True).start()
        while os.getppid() == parent and not done.is_set():
            frames = pipe.wait_for_frames(3000)
            now, wall = time.monotonic(), time.time()
            depth, color = frames.get_depth_frame(), frames.get_color_frame()
            if not depth or not color or depth.get_frame_timestamp_domain() != color.get_frame_timestamp_domain():
                continue
            if abs(depth.get_timestamp() - color.get_timestamp()) > 10:    # 毫秒
                continue
            # 到达时间可能比曝光晚一帧。允许保留原始录像作诊断，但绝不能把
            # 到达时间当作曝光时间来满足 40 ms 的机头配对门限。
            common_clock = depth.get_frame_timestamp_domain() in (
                rs.timestamp_domain.global_time, rs.timestamp_domain.system_time)
            clock_offset = wall - now
            now = sample_time(depth, rs, now, wall)
            if now is None:
                continue
            # 复制出 SDK 的帧池，避免长时间占住相机缓冲区。640×480 两秒约 44 MiB。
            z, bgr = np.asanyarray(depth.get_data()), np.asanyarray(color.get_data())
            if folder and common_clock:
                # 常开录像时同一进程可能跨过多次建图。只按曝光时间查找，
                # 两秒环形缓存跨过长时间断流时不复用旧帧。
                if history and now - history[-1][0] > 2.:
                    history.clear()
                history.append((now, z.copy(), bgr.copy(), depth.get_units()))
            if rate and now - last >= 1 / rate - .005:
                last = now
                # 录像只给降采样的彩色流做 JPEG。原始深度通过独立管道送到电脑再压缩。
                ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
                if ok:
                    blob = z.tobytes() + jpeg.tobytes()
                    meta = dict(kind="rgbd", mono_ns=int(now * 1e9), unix_ns=int(wall * 1e9), size=len(blob),
                                stamp_ns=int((clock_offset + now) * 1e9), depth_bytes=z.nbytes,
                                calibration=cal, units_m=depth.get_units(), dt_ms=color.get_timestamp()-depth.get_timestamp(),
                                domain=str(depth.get_frame_timestamp_domain()), device_ms=depth.get_timestamp(),
                                common_clock=common_clock)
                    out.write(json.dumps(meta, separators=(",", ":")).encode() + b"\n" + blob)
                    out.flush()
    finally:
        pipe.stop()


if __name__ == "__main__":
    capture(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.)

"""电脑端的真机只读录像接收器。原始消息经单独的 SSH 标准输出传回，不走运动指令连接。"""
import csv
import io
import json
import math
import shlex
import subprocess
import sys
import threading
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image

from .config import write_private
from .native.archive import packets
from .native.robot import BOOT, DRIVER, LIBRARY
from .scene import new_id

CHANNELS = ("head", "jpeg", "depth", "xt16", "dog_imu_raw", "dog_odom")


def cloud(meta, raw):
    """将 PointCloud2 按原始类型和字段顺序写成 PCD，去掉行尾和字段间的填充字节。"""
    w, h, step = meta["width"], meta["height"], meta["step"]
    row = meta["row"] or w * step
    if min(w, h, step) < 1 or row < w * step or row * h != len(raw):
        raise ValueError("PointCloud2 尺寸不符")
    types = [None, "i1", "u1", "i2", "u2", "i4", "u4", "f4", "f8"]
    fields = {}
    for key, offset, kind, count in meta["fields"]:
        if count != 1 or not key.isidentifier() or not 1 <= kind < len(types):
            raise ValueError("无法保留这个雷达字段")
        dtype = np.dtype((">" if meta["big"] else "<") + types[kind])
        if offset < 0 or offset + dtype.itemsize > step:
            raise ValueError("点云字段越界")
        fields[key] = np.ndarray((h, w), dtype, raw, offset, (row, step))
    if not {"x", "y", "z", "time"} <= fields.keys():
        raise ValueError("XT16 缺少 XYZ 或逐点时间")
    flat = np.empty(w * h, [(key, arr.dtype.newbyteorder("<")) for key, arr in fields.items()])
    for key, arr in fields.items():
        flat[key] = arr.ravel()
    xyz = np.stack([flat[k] for k in "xyz"], 1)
    valid = np.isfinite(xyz).all(1) & (np.abs(xyz) > .05).any(1) & np.isfinite(flat["time"])
    span = float(np.ptp(flat["time"][valid])) if valid.any() else 0.
    if span > 1:
        span *= 1e-9
    header = ["VERSION 0.7", "FIELDS " + " ".join(fields),
              "SIZE " + " ".join(str(x.dtype.itemsize) for x in fields.values()),
              "TYPE " + " ".join(x.dtype.kind.upper() for x in fields.values()),
              "COUNT " + " ".join(["1"] * len(fields)), "WIDTH %d" % w, "HEIGHT %d" % h,
              "VIEWPOINT 0 0 0 1 0 0 0", "POINTS %d" % (w * h), "DATA binary", ""]
    return "\n".join(header).encode() + flat.tobytes(), float(valid.mean()), span


def quaternion(angles):
    cr, cp, cy = (math.cos(v / 2) for v in angles)
    sr, sp, sy = (math.sin(v / 2) for v in angles)
    return dict(q_x=sr*cp*cy - cr*sp*sy, q_y=cr*sp*cy + sr*cp*sy, q_z=cr*cp*sy - sr*sp*cy, q_w=cr*cp*cy + sr*sp*sy)


def health(samples, seconds, dropped, complete):
    """时间差是最近的机头帧与各流的差。绝对时钟需在采集端换算完，不能混入电脑收包时间。"""
    out = dict(complete=complete, dropped=dropped, streams={}, ok=complete and not dropped)
    base = np.array([s[0] for s in samples["head"]], dtype=np.int64)
    for k in CHANNELS:
        times = np.sort(np.array([s[0] for s in samples[k]], dtype=np.int64))
        valid = float(np.mean([s[1] for s in samples[k]])) if len(times) else 0.
        delta = gap = None
        if len(times) and len(base):
            at = np.searchsorted(times, base)
            distance = np.minimum(abs(times[np.minimum(at, len(times)-1)] - base), abs(times[np.maximum(at-1, 0)] - base))
            delta = round(float(np.percentile(distance, 95)) / 1e6, 2)
        if len(times) > 1:
            gap = round(float(np.diff(times).max()) / 1e6, 2)
        imu = k in ("dog_imu_raw", "dog_odom")
        ok = (len(times) >= max(2, seconds * (10 if imu else 1)) and valid >= (.4 if k == "depth" else .8)
              and delta is not None and delta <= (100 if imu else 350) and gap is not None and gap <= (500 if imu else 1500)
              and (times[-1] - times[0]) * 1e-9 >= max(0., seconds * .85 - 1.))
        out["streams"][k] = dict(frames=len(times), valid=round(valid, 4), p95_to_head_ms=delta, max_gap_ms=gap, ok=bool(ok))
        out["ok"] = out["ok"] and bool(ok)
    return out


class Writer:
    def __init__(self, folder):
        self.root = folder
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.files = ExitStack()
        self.tables, self.cal, self.skew = {}, None, []
        self.unclocked = 0
        self.samples = {k: [] for k in CHANNELS}

    def row(self, name, meta, valid=1., **extra):
        entry = {k: meta[k] for k in ("mono_ns", "unix_ns", "stamp_ns")}
        entry.update(extra)
        if name not in self.tables:
            stream = self.files.enter_context((self.root / (name + ".csv")).open("x", newline=""))
            self.tables[name] = csv.DictWriter(stream, fieldnames=entry.keys())
            self.tables[name].writeheader()
        self.tables[name].writerow(entry)
        if name in self.samples:
            self.samples[name].append((entry["stamp_ns"], valid))

    def blob(self, key, m, suffix, data):
        path = "%s/%d.%s" % (key, m["mono_ns"], suffix)
        (self.root / key).mkdir(mode=0o700, exist_ok=True)
        with (self.root / path).open("xb") as f:
            f.write(data)
        return path

    def add(self, m, raw):
        key = m["kind"]
        if key == "pose":
            q = quaternion(m["rpy"])
            if not all(math.isfinite(x) for x in m["position"] + m["rpy"] + m["accel"] + m["gyro"]):
                raise ValueError("无效姿态")
            self.row("dog_odom", m, **dict(zip("xyz", m["position"])), **q)
            self.row("dog_imu_raw", m, **{"acc_" + k: a for k, a in zip("xyz", m["accel"])},
                     **{"gyro_" + k: v for k, v in zip("xyz", m["gyro"])}, **q)
        elif key == "xt16":
            buf, valid, span = cloud(m, raw)
            self.row(key, m, valid if 0 < span <= .3 else 0., width=m["width"], height=m["height"],
                     point_time_span=span, path=self.blob(key, m, "pcd", buf))
        elif key == "head":
            # 驱动的机头采样时刻是单调时钟，使用同一台机器的壁钟差。
            m = dict(m, stamp_ns=m["stamp_ns"] + m["unix_ns"] - m["mono_ns"])
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
            self.row(key, m, path=self.blob(key, m, "jpg", raw))
        elif key == "rgbd":
            cal = m["calibration"]
            if self.cal is None:
                self.cal = cal
                write_private(self.root / "camera.json", json.dumps(dict(cal, depth_unit_m=m["units_m"])))
            elif self.cal != cal:
                raise ValueError("录像途中相机内参发生变化")
            lens, n = cal["depth"], m["depth_bytes"]
            z = np.frombuffer(raw[:n], "<u2").reshape(lens["height"], lens["width"])
            with Image.open(io.BytesIO(raw[n:])) as im:
                im.load()
                if im.size != (cal["color"]["width"], cal["color"]["height"]):
                    raise ValueError("彩色流尺寸不匹配")
            buf = io.BytesIO()
            Image.fromarray(z).save(buf, format="PNG", compress_level=1)
            depth = self.blob("depth", m, "png", buf.getvalue())
            jpg = self.blob("jpeg", m, "jpg", raw[n:])
            self.skew.append(abs(m["dt_ms"]))
            common_clock = m.get("common_clock", True)
            self.unclocked += int(not common_clock)
            self.row("depth", m, float((z > 0).mean()), units_m=m["units_m"], domain=m["domain"],
                     device_ms=m["device_ms"], common_clock=int(common_clock), path=depth)
            self.row("jpeg", dict(m, stamp_ns=m["stamp_ns"] + int(m["dt_ms"] * 1e6)), path=jpg)
            self.row("rgbd", m, depth_path=depth, color_path=jpg, depth_device_ms=m["stamp_ns"] * 1e-6,
                     color_device_ms=m["stamp_ns"] * 1e-6 + m["dt_ms"], color_minus_depth_ms=m["dt_ms"])
        else:
            raise ValueError("未知录像流")

    def receive(self, source, seconds):
        complete, dropped = False, 0
        try:
            for meta, data in source:
                if meta["kind"] == "end":
                    complete, dropped = True, dropped + meta["dropped"]
                    break
                try:
                    self.add(meta, data)
                except (KeyError, ValueError, TypeError, OSError) as error:
                    if isinstance(error, OSError) and error.errno:
                        raise
                    dropped += 1
        finally:
            self.files.close()
            report = health(self.samples, seconds, dropped, complete)
            report["max_color_depth_ms"] = max(self.skew, default=None)
            report["unclocked_rgbd"] = self.unclocked
            if self.unclocked or (self.skew and max(self.skew) > 10):
                report["ok"] = False
            write_private(self.root / "quality.json", json.dumps(report, indent=2))
        return report


def fake(seconds):
    """只构造数据包，不初始化相机、DDS、运动客户端或 SSH。"""
    lens = dict(width=64, height=48, fx=40., fy=40., ppx=31.5, ppy=23.5, coeffs=[])
    cal = dict(color=lens, depth=lens, depth_to_color=dict(R=np.eye(3).tolist(), t_m=[0., 0., 0.]))
    file = io.BytesIO()
    Image.new("RGB", (64, 48), "orange").save(file, format="JPEG")
    z = np.full((48, 64), 1200, "<u2").tobytes()
    p = np.array([[.1, -1., .2, 0.], [.11, -1., .21, 90000000.]], "<f4")
    for i in range(round(seconds * 40)):
        now = int(1e9 + i * 25e6)
        m = dict(mono_ns=now, unix_ns=now, stamp_ns=now)
        yield dict(m, kind="pose", position=[0., 0., .32], rpy=[0.]*3, accel=[0., 0., 9.8], gyro=[0.]*3), b""
        if not i % 8:
            yield dict(m, kind="head"), file.getvalue()
            yield dict(m, kind="rgbd", calibration=cal, units_m=.001, depth_bytes=len(z), dt_ms=.1,
                       domain="fake", device_ms=now * 1e-6), z + file.getvalue()
            yield dict(m, kind="xt16", width=2, height=1, step=16, row=32, big=False,
                       fields=[[s, j * 4, 7, 1] for j, s in enumerate(["x", "y", "z", "time"])]), p.tobytes()
    yield dict(kind="end", dropped=0), b""


def source(name=None, interface="", seconds=180):
    code = DRIVER.with_name("archive.py").read_text()
    if name:
        return code + "\nrelay(%r)\n" % name
    camera = DRIVER.with_name("d435.py").read_text()
    return code + "\nreadonly(%r, %r, %r)\nos._exit(0)\n" % (interface, seconds, camera)


def command(settings):
    if not settings.get("ssh"):
        raise ValueError("只读采集需要设置 robot.ssh")
    args = ["-F", settings["ssh_config"]] if settings.get("ssh_config") else []
    run = [settings.get("python") or "python3", "-Bu", "-c", BOOT]
    return ["ssh", "-T", *args, "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "-o", "ServerAliveInterval=3",
            "-o", "ServerAliveCountMax=3", "--", settings["ssh"], LIBRARY + shlex.join(run)]


def receive(config, folder, seconds=180, name=None, simulate=False):
    if simulate:
        return Writer(folder).receive(fake(seconds), seconds)
    settings = config["robot"]
    code = source(name, settings.get("interface"), seconds).encode()
    # 控制台与驱动同机时也保留原始录像。独立采集仍须在电脑侧配置 SSH。
    argv = ([settings.get("python") or "python3", "-Bu", "-c", BOOT]
            if name and not settings.get("ssh") else command(settings))
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        timer = None if name else threading.Timer(seconds + 35, proc.kill)
        try:
            if timer:
                timer.start()
            proc.stdin.write(b"%d\n" % len(code) + code)
            proc.stdin.close()
            return Writer(folder).receive(packets(proc.stdout), seconds)
        finally:
            if timer:
                timer.cancel()
            if proc.poll() is None:
                proc.kill()


def session(config, name):
    folder = config.home / "recordings" / new_id()
    try:
        report = receive(config, folder, seconds=0, name=name)
        print("原始录像", folder, "通过检查" if report["ok"] else "有丢帧或缺失，详见 quality.json", flush=True)
    except (OSError, ValueError) as error:
        print("原始录像不可用", error, file=sys.stderr, flush=True)

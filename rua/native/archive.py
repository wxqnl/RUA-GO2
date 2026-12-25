"""拓展坞上的只读采集端，兼容 Python 3.8。独立运行不导入运动客户端或地图服务。"""
import contextlib
import json
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time


def send(out, data=b"", **info):
    out.write(json.dumps(dict(info, size=len(data)), allow_nan=False, separators=(",", ":")).encode() + b"\n")
    out.write(data)
    out.flush()


def packets(stream):
    while True:
        line = stream.readline(65537)
        if not line:
            return
        if len(line) > 65536 or not line.endswith(b"\n"):
            raise ValueError("录像头不完整")
        header = json.loads(line)
        n = header.pop("size")
        if not isinstance(n, int) or not 0 <= n <= 16 * 1024**2:
            raise ValueError("录像帧长度错误")
        data = stream.read(n)
        if len(data) != n:
            raise ValueError("录像帧中途断开")
        yield header, data


class Archive:
    """录像通道和指令通道分开。网络慢时丢录像，绝不让控制线程等磁盘或等网络。"""
    def __init__(self, name=None, output=None):
        self.pending = queue.Queue(32)
        self.closed = threading.Event()
        self.ready = threading.Event()
        self.dropped = 0
        self.last = {}
        self.period = .48 if name else .16
        self.server = None
        if name:
            self.server = socket.socket(socket.AF_UNIX)
            self.server.bind("\0rua-" + name)
            self.server.listen(1)
            self.server.settimeout(25)
        else:
            self.ready.set()
        threading.Thread(target=self.write, args=(output,), daemon=True).start()

    def write(self, out):
        try:
            with contextlib.ExitStack() as stack:
                if self.server:
                    conn = stack.enter_context(self.server.accept()[0])
                    conn.settimeout(4.)
                    out = stack.enter_context(conn.makefile("wb"))
                    self.ready.set()
                while True:
                    meta, data = self.pending.get()
                    if meta is None:
                        send(out, kind="end", dropped=self.dropped)
                        return
                    send(out, data, **meta)
        except (OSError, ValueError):
            pass
        finally:
            if self.server:
                self.server.close()
            self.closed.set()

    def push(self, meta, data=b""):
        # 驱动先发 ready，电脑随后才会打开第二条 SSH。连接前的高频状态
        # 不能挤满队列，否则每次正常启动都会误报丢帧。
        if not self.ready.is_set() or self.closed.is_set():
            return
        try:
            self.pending.put_nowait((meta, data))
        except queue.Full:
            self.dropped += 1

    def close(self):
        if not self.closed.is_set():
            with contextlib.suppress(queue.Full):
                self.pending.put((None, b""), timeout=.3)
            self.closed.wait(1.)

    def emit(self, kind, data=b"", **meta):
        self.push(dict(kind=kind, mono_ns=time.monotonic_ns(), unix_ns=time.time_ns(), **meta), data)

    def due(self, key):
        now = time.monotonic()
        if not self.ready.is_set() or self.closed.is_set() or now - self.last.get(key, -1.) < self.period:
            return False
        self.last[key] = now
        return True

    def head(self, raw, stamp):
        if raw and self.due("head"):
            self.emit("head", raw, stamp_ns=int(stamp * 1e9))

    def pose(self, msg):
        if not self.ready.is_set() or self.closed.is_set():
            return
        try:
            imu = msg.imu_state
            self.emit("pose", stamp_ns=time.time_ns(), position=list(map(float, msg.position)), rpy=list(map(float, imu.rpy)),
                      accel=list(map(float, imu.accelerometer)), gyro=list(map(float, imu.gyroscope)))
        except (TypeError, AttributeError, ValueError):
            self.dropped += 1

    def laser(self, msg):
        if not self.due("xt16"):
            return
        try:
            stamp = msg.header.stamp
            self.emit("xt16", bytes(msg.data), stamp_ns=int(stamp.sec) * 10**9 + int(stamp.nanosec),
                      width=int(msg.width), height=int(msg.height), step=int(msg.point_step), row=int(msg.row_step),
                      big=bool(msg.is_bigendian), fields=[[f.name, int(f.offset), int(f.datatype), int(f.count)] for f in msg.fields])
        except (TypeError, AttributeError, ValueError):
            self.dropped += 1

    def forward(self, channel):
        try:
            for meta, data in packets(channel):
                self.push(meta, data)
        except (OSError, ValueError):
            self.dropped += 1
        finally:
            channel.close()


def relay(name):
    """只接当前驱动为本次运行新建的 Linux 抽象套接字。"""
    with socket.socket(socket.AF_UNIX) as conn:
        conn.connect("\0rua-" + name)
        while True:
            data = conn.recv(128 * 1024)
            if not data:
                return
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()


def readonly(interface, seconds, source):
    output = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                    # 包括 SDK 导入时的日志也不能混入数据
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.go2.video.video_client import VideoClient
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

    if not interface:
        addresses = subprocess.check_output(["ip", "-o", "-4", "addr"], timeout=3).decode()
        match = re.search(r"^\d+:\s+(\S+)\s+inet 192\.168\.123\.", addresses, re.M)
        if not match:
            raise ValueError("缺少采集网卡，请设置 robot.interface")
        interface = match[1]
    ChannelFactoryInitialize(0, interface)
    sink = Archive(output=output)
    readers = []
    for name, kind, consume in [("rt/sportmodestate", SportModeState_, sink.pose),
                                ("rt/unitree/slam_lidar/points", PointCloud2_, sink.laser)]:
        sub = ChannelSubscriber(name, kind)
        sub.Init(consume, 4)
        readers.append(sub)
    video = VideoClient()
    video.SetTimeout(1.)
    video.Init()
    with subprocess.Popen(["/usr/bin/python3", "-Bu", "-c", source, "", "5"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        thread = threading.Thread(target=sink.forward, args=(proc.stdout,), daemon=True)
        thread.start()
        try:
            end = time.monotonic() + seconds
            while time.monotonic() < end and not sink.closed.is_set():
                start = time.monotonic()
                code, raw = video.GetImageSample()
                if code == 0 and raw:
                    sink.head(bytes(raw), (start + time.monotonic()) / 2)
                time.sleep(max(.001, start + .2 - time.monotonic()))
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
            thread.join(1.)
            sink.close()

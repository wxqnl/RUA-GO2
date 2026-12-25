"""启动一套只监听本机的模拟狗：模拟工作台 + App 网关 + 模拟头部相机。不会连接真狗。"""
import contextlib
import json
import math
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from rua.config import ROOT, write_private
from rua.link import Link, LinkError, login
from rua.geometry import wrap, yaw_of

FIELD_PORT, GATEWAY_PORT = 18862, 18460
# 有人带狗从 A 走到 B 的路线：先在桌边看一圈，再穿过门洞进另一间
TOUR = [(0.9, -0.9), ("face", 0.88), (2.2, -1.1), ("face", 1.7), (1.4, -0.3), (0.4, 0.0), (-2.9, 0.0), ("face", 2.4), (-4.0, 0.9)]


class Rig:
    def __init__(self, home, depth_camera=False, field_port=FIELD_PORT, gateway_port=GATEWAY_PORT):
        self.home = Path(home).resolve()
        self.depth_camera = depth_camera
        self.field_port, self.gateway_port = field_port, gateway_port
        self.processes = []
        self.password = secrets.token_urlsafe(12)

    def spawn(self, name, *command):
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        with open(self.home / (name + ".log"), "w") as log:
            self.processes.append(subprocess.Popen([sys.executable, "-B", *map(str, command)], cwd=ROOT,
                                                   env=env, stdout=log, stderr=subprocess.STDOUT))

    def wait(self, port, name):
        for _ in range(150):
            with contextlib.suppress(OSError):
                socket.create_connection(("127.0.0.1", port), .3).close()
                return
            if self.processes[-1].poll() is not None:
                break
            time.sleep(.1)
        raise RuntimeError("%s 没有启动，见 %s" % (name, self.home / (name + ".log")))

    def start(self):
        for port in (self.field_port, self.gateway_port):
            with contextlib.suppress(OSError):
                socket.create_connection(("127.0.0.1", port), .3).close()
                raise RuntimeError("端口 %d 已被占用，可能已有一套 RUA 模拟环境在运行" % port)
        try:
            return self.launch()
        except BaseException:
            self.stop()
            raise

    def launch(self):
        self.home.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.gateway = Path(tempfile.mkdtemp(prefix="gateway-", dir=self.home))
        private = self.gateway / "private"
        private.mkdir(parents=True, mode=0o700)
        # Unix socket 路径在 macOS 上最长 104 字节，所以放临时目录
        self.sockets = tempfile.mkdtemp(prefix="rua-")
        body = Path(self.sockets) / "body.sock"
        self.spawn("demo", ROOT / "src/field_demo.py", "--port", self.field_port, "--data", self.home / "demo",
                   *(["--depth-camera"] if self.depth_camera else []))
        self.wait(self.field_port, "demo")
        shutil.copyfile(self.home / "demo/phone-code", private / "field.key")
        subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                        "-nodes", "-days", "3650", "-subj", "/CN=Go2 RUA simulator",
                        "-keyout", private / "tls.key", "-out", private / "tls.crt"], check=True, capture_output=True)
        from onboard import app_gateway
        write_private(private / "accounts.json", json.dumps({"operator": app_gateway.make_verifier(self.password)}))
        write_private(self.gateway / "config.json", json.dumps({
            "name": "Go2 模拟狗", "port": self.gateway_port, "field_port": self.field_port, "body_socket": str(body)}))
        self.spawn("camera", "-m", "rua.sim.camera", "--socket", body, "--field-port", self.field_port,
                   "--key-file", private / "field.key")
        self.spawn("gateway", "-m", "rua.sim.gateway", self.gateway)
        self.wait(self.gateway_port, "gateway")
        return self

    def robot(self, name="RUA 智能体"):
        return login("127.0.0.1", self.gateway_port, self.password, name)

    def stop(self):
        for process in reversed(self.processes):
            process.terminate()
        for process in self.processes:
            try:
                process.wait(4)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self.processes.clear()
        for folder in (getattr(self, "sockets", None), getattr(self, "gateway", None)):
            if folder:
                shutil.rmtree(folder, ignore_errors=True)

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()


class Walker:
    """扮演拿着手机遥控的人：用另一台设备登录，推摇杆走完 TOUR。"""

    def __init__(self, rig, tour=TOUR, gear=1):
        self.link = Link(rig.robot("模拟遥控者"))
        self.tour, self.gear = tour, gear
        self.error = None
        self.cancelled = threading.Event()

    def pose(self):
        p = self.link.get("status").get("pose")
        if not p:
            raise RuntimeError("模拟狗没有位姿")
        return p["x"], p["y"], yaw_of(p)

    def run(self):
        try:
            self.link.start()
            if self.cancelled.wait(1.3):
                return      # 等网关测出链路时延
            with self.link.control():
                for goal in self.tour:
                    for attempt in range(3):
                        try:
                            self.link.drive(self.step(goal), gear=self.gear, timeout=90)
                            break
                        except LinkError as error:
                            # 模拟器繁忙时看门狗会释放摇杆。从实测位姿重新开始本段。
                            if (attempt == 2 or "摇杆输入已过期" not in str(error)
                                    or self.cancelled.wait(.5)):
                                raise
                    if goal[0] == "face":
                        self.cancelled.wait(.65)
        except Exception as error:  # noqa: BLE001 - 由等待方读取
            self.error = error
        finally:
            self.link.close()

    def stop(self):
        self.cancelled.set()
        self.link.stop_drive()

    def step(self, goal):
        def axes():
            if self.cancelled.is_set():
                raise RuntimeError("带路已停止")
            x, y, yaw = self.pose()
            if goal[0] == "face":
                turn = wrap(goal[1] - yaw)
                return None if abs(turn) < .06 else (0, 0, max(-100, min(100, turn * 160)))
            far = math.hypot(goal[0] - x, goal[1] - y)
            if far < .12:
                return None
            turn = wrap(math.atan2(goal[1] - y, goal[0] - x) - yaw)
            return (0 if abs(turn) > .5 else min(100, 40 + far * 100), 0, max(-100, min(100, turn * 160)))
        return axes

    def start(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

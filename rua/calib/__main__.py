"""真机标定页面。只看不动：运动开关固定关闭，驱动会拒绝一切运动指令。

  python3 -m rua.calib [--port 18864] [--folder 目录]
"""
import argparse
import base64
import contextlib
import json
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

import numpy as np

from ..config import Config
from ..link import LinkError
from ..native import NativeRobot
from ..native.robot import unpack
from . import lens as optics
from .capture import LensStep, decode
from .drive import MountStep

PAGE = Path(__file__).with_name("page.html")


class Watcher(NativeRobot):
    """多留一份建图坐标系里的雷达点，核对墙面和地面用。"""
    sweep = None

    def cloud(self, message):
        super().cloud(message)
        if self.sweep and self.scanning:
            self.sweep(unpack(message))


class Session:
    def __init__(self, robot, folder):
        self.robot, self.folder = robot, folder
        self.lens = LensStep(folder)
        self.lens.load()
        self.mount = self.trouble = None
        self.starting = False
        self.packet = self.view = None
        self.fresh = threading.Condition()
        robot.listeners.append(self.arrive)
        threading.Thread(target=self.work, daemon=True).start()

    def arrive(self, packet):
        with self.fresh:
            self.packet = packet
            self.fresh.notify_all()

    def work(self):
        done = None
        while True:
            with self.fresh:
                self.fresh.wait_for(lambda: self.packet is not None and self.packet is not done)
                done = self.packet
            try:
                raw, image = decode(done)
                if self.mount:
                    self.mount.add(done, raw, image)
                    if self.mount.result and self.robot.scanning:
                        self.quit()
                else:
                    self.lens.add(raw, image)
                small = cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)
                self.view = done["camera"]["seq"], cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            except (cv2.error, ValueError, KeyError, LinkError) as error:
                (self.mount or self.lens).message = "这一帧没能处理（%s）" % type(error).__name__

    def state(self):
        status = self.robot.status or {}
        return dict(online=self.robot.online, battery=status.get("battery_percent"), problems=status.get("problems"),
                    motion=status.get("motion_enabled"), seq=self.view and self.view[0], lens=self.lens.state(),
                    mount=self.mount and self.mount.state(), starting=self.starting, trouble=self.trouble)

    def drive(self, bottoms, five):
        """开始第二步。原厂建图只用雷达认位置，不会让狗动，也不存成地图。"""
        if self.starting or not self.lens.result:
            return
        self.starting, self.trouble = True, None
        try:
            self.quit()
            self.shelve("mount*", "track*")
            r = self.lens.result
            step = MountStep(self.folder, optics.Lens(r["K"], r["dist"], r["size"]), bottoms, five)
            self.robot.start_map()
            self.robot.watchers[:] = [step.pose]
            self.robot.sweep = step.cloud
            self.mount = step
        except LinkError as error:
            self.trouble = str(error)
        finally:
            self.starting = False

    def quit(self):
        self.robot.watchers.clear()
        if self.robot.scanning:
            self.robot.cancel_map()

    def shelve(self, *names):
        """旧的一批挪到旁边的文件夹，不删除。"""
        paths = [p for name in names for p in self.folder.glob(name)]
        if paths:
            old = self.folder / time.strftime("old-%m%d-%H%M%S")
            old.mkdir(mode=0o700, exist_ok=True)
            for path in paths:
                path.rename(old / path.name)

    def restart(self):
        self.quit()
        self.mount = self.trouble = None
        self.shelve("lens*")
        self.lens = LensStep(self.folder)


def handler(session):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/state":
                self.send(json.dumps(session.state(), ensure_ascii=False).encode(), "application/json")
            elif path == "/view.jpg" and session.view:
                self.send(session.view[1], "image/jpeg")
            else:
                self.send_error(404)

        def do_POST(self):
            # 只听本机，再核对来源，别的网页不能替人点
            origin = self.headers.get("Origin")
            if origin and origin.split("//")[-1] != self.headers.get("Host"):
                self.send_error(403)
            elif self.path == "/restart":
                session.restart()
                self.send(b"{}", "application/json")
            elif self.path == "/drive":
                try:
                    asked = json.loads(self.rfile.read(min(400, int(self.headers.get("Content-Length") or 0))))
                    bottoms, five = [float(v) / 100 for v in asked["bottoms"]], float(asked["five"]) / 1000
                    if len(bottoms) != 2 or not all(0 <= v < 2.5 for v in bottoms) or not .15 < five < .21:
                        raise ValueError
                except (ValueError, KeyError, TypeError):
                    self.send_error(400)
                    return
                session.drive(bottoms, five)
                self.send(b"{}", "application/json")
            else:
                self.send_error(404)
    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18864)
    parser.add_argument("--folder")
    args = parser.parse_args()
    cv2.setNumThreads(4)
    config = Config()
    config["robot"]["motion"] = False
    config["scan"]["fps"] = 8
    folder = Path(args.folder) if args.folder else config.home / "calib"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    config["camera"] = {}                                       # 标定要看没处理过的原图
    robot = Watcher(config).start()
    session = Session(robot, folder)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(session))
        print("标定页面 http://127.0.0.1:%d/" % args.port, flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with contextlib.suppress(LinkError):                     # 别把原厂建图留在那里一直跑
            session.quit()
        robot.close()


if __name__ == "__main__":
    main()

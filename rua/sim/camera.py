"""模拟头部相机进程：从模拟狗读位姿，渲染房间，按狗上采集服务同样的一行一答协议给画面。"""
import argparse
import base64
import http.client
import io
import json
import math
import os
import socketserver
import threading
import time

from rua.config import DEFAULTS
from rua.geometry import Camera
from rua.sim.room import render

W, H = 640, 360


class Body:
    def __init__(self, port, key):
        self.port, self.key = port, key
        self.pose = {"x": 0., "y": 0., "yaw": 0.}
        self.camera = Camera(DEFAULTS["geometry"])
        self.lock = threading.Lock()
        self.cached = (0., "")
        threading.Thread(target=self.follow, daemon=True).start()

    def follow(self):
        while True:
            try:
                con = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
                con.request("GET", "/field/api/status", headers={
                    "Authorization": "Bearer " + self.key, "X-Field-Session": "0" * 31 + "c"})
                p = json.loads(con.getresponse().read()).get("pose")
                con.close()
                if p:
                    self.pose = {"x": p["x"], "y": p["y"], "yaw": 2 * math.atan2(p["q_z"], p["q_w"])}
            except (OSError, ValueError, KeyError, http.client.HTTPException):
                pass
            time.sleep(.07)

    def frame(self, after):
        with self.lock:
            if after == int(self.cached[0] * 1e6):
                time.sleep(max(0., self.cached[0] + .1 - time.monotonic()))
            if time.monotonic() - self.cached[0] >= .1:
                at = time.monotonic()
                image = render(self.camera.in_map(self.pose), self.camera.intrinsics(W, H), W, H)
                out = io.BytesIO()
                image.save(out, "JPEG", quality=80)
                self.cached = at, base64.b64encode(out.getvalue()).decode()
            at, jpeg = self.cached
        return at, {"seq": int(at * 1e6), "jpeg": jpeg, "w": W, "h": H, "width": W, "height": H,
                    "age": round(time.monotonic() - at, 3), "ttl": 2.5}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--field-port", type=int, required=True)
    parser.add_argument("--key-file", required=True)
    args = parser.parse_args()
    body = Body(args.field_port, open(args.key_file).read().strip())

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                for line in iter(lambda: self.rfile.readline(64), b""):
                    kind = line.decode("ascii", "replace").strip()
                    reply = {"source": "go2-onboard-sdk2", "state": "ok",
                             "telemetry": {"motors": [], "rpy": [0., 0., body.pose["yaw"]], "battery": 86, "age": 0., "ttl": 3}}
                    if kind.startswith(("camera", "next")):
                        after = int(kind[5:]) if kind.startswith("next ") else None
                        at, reply["camera"] = body.frame(after)
                        if after is not None:
                            reply["_sampled_at"] = at
                    self.wfile.write(json.dumps(reply, separators=(",", ":")).encode() + b"\n")
            except (OSError, ValueError):
                return

    if os.path.exists(args.socket):
        os.unlink(args.socket)
    server = socketserver.ThreadingUnixStreamServer(args.socket, Handler)
    server.daemon_threads = True
    server.serve_forever()


if __name__ == "__main__":
    main()

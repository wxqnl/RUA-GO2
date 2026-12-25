"""画面进程：头部相机，加一个旁观视角的网页（只听 127.0.0.1）。GL 上下文只能在一个线程里用，所以渲染都排队。"""
import collections
import hashlib
import io
import json
import math
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import mujoco
import numpy as np
from PIL import Image

from .layouts import current, doors, interference, office
from .room import CAMERA_SIZE, RGBD_FOCAL, build

PAGE = """<!doctype html><meta charset=utf-8><title>Go2 MuJoCo</title>
<style>body{margin:0;background:#15171a;overflow:hidden}img{width:100vw;height:100vh;object-fit:contain;cursor:grab;user-select:none}</style>
<img draggable=false><script>
let az=150,el=-24,d=3.2,at,img=document.querySelector('img'),down;
const next=()=>{img.src='/view.jpg?az='+az.toFixed(1)+'&el='+el.toFixed(1)+'&d='+d.toFixed(2)+'&t='+Date.now()};
img.onload=()=>setTimeout(next,50);img.onerror=()=>setTimeout(next,1000);
onpointerdown=e=>down=[e.clientX,e.clientY];onpointerup=()=>down=0;
onpointermove=e=>{if(!down)return;az-=(e.clientX-down[0])*.3;el=Math.max(-89,Math.min(-3,el-(e.clientY-down[1])*.3));down=[e.clientX,e.clientY]};
onwheel=e=>{d=Math.max(.8,Math.min(14,d*Math.exp(e.deltaY*.001)))};next()</script>"""


class Eye:
    def __init__(self, state, lock):
        self.state, self.lock = state, lock
        self.model = build()
        self.data = mujoco.MjData(self.model)
        self.jobs = queue.Queue()
        self.look = None
        self.history = collections.OrderedDict()
        self.sensor = self.chase = None
        self.used = {}

    def release_idle(self, now):
        """每个 Renderer 都保留一份场景纹理。关键帧传完后把显存让给重建。"""
        for key in ("sensor", "chase"):
            renderer = getattr(self, key)
            if renderer is not None and now - self.used.get(key, now) >= 3.:
                # Renderer.close() 先释放当前 GL 上下文里对应编号的纹理和帧缓冲。
                # 多个 Renderer 共用线程，当前上下文可能是机头。先切回待销毁的那个。
                context = getattr(renderer, "_gl_context", None)
                if context is not None:
                    context.make_current()
                renderer.close()
                setattr(self, key, None)

    def rgbd(self):
        """按机头曝光时的同一状态补渲染。模拟两颗镜头的基线、视场差和量化，不向控制台发送场景真值。"""
        from rua.native.d435 import encode
        if self.sensor is None:
            self.sensor = mujoco.Renderer(self.model, 480, 640)
        self.used["sensor"] = time.monotonic()
        renderer = self.sensor
        renderer.update_scene(self.data, "d435_color")
        color = renderer.render()
        renderer.update_scene(self.data, "d435_depth")
        renderer.enable_depth_rendering()
        try:
            z = renderer.render()
        finally:
            renderer.disable_depth_rendering()
        z16 = np.where((z > .2) & (z < 5.), np.rint(z * 1000), 0).astype(np.uint16)
        cal = {key: dict(width=640, height=480, fx=f, fy=f, ppx=319.5, ppy=239.5)
               for key, f in RGBD_FOCAL.items()}
        cal["depth_to_color"] = dict(R=np.eye(3).tolist(), t_m=[-.015, 0., 0.])
        return json.dumps(encode(z16, color[:, :, ::-1], cal, .001, 0.), separators=(",", ":")).encode()

    def render(self, kind, options):
        if kind == "rgbd":
            snapshot = self.history.get(options["key"])
            if snapshot is None:
                return b""
            self.data.qpos[:19] = snapshot
        else:
            with self.lock:
                self.data.qpos[:19] = self.state[:19]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        if kind == "rgbd":
            return self.rgbd()
        if kind == "head":
            renderer, camera = self.head, "head"
        else:
            if self.chase is None:
                self.chase = mujoco.Renderer(self.model, 540, 960)
            self.used["chase"] = time.monotonic()
            renderer, camera = self.chase, mujoco.MjvCamera()
            target = self.data.qpos[:3] + [0, 0, .1]
            self.look = target.copy() if self.look is None or np.linalg.norm(self.look - target) > 2 \
                else self.look + (target - self.look) * .15             # 镜头平滑跟随，不随步态抖
            center = current().center
            camera.lookat, camera.distance = center if options.get("overview") else self.look, options["d"]
            camera.azimuth, camera.elevation = options["az"], options["el"]
        renderer.update_scene(self.data, camera)
        if kind != "head":                                              # 旁观时掀掉天花板
            for geom in renderer.scene.geoms[:renderer.scene.ngeom]:
                if geom.pos[2] > 2.4:
                    geom.rgba[3] = 0
        out = io.BytesIO()
        Image.fromarray(renderer.render()).save(out, "JPEG", quality=88 if kind == "head" else 80)
        data = out.getvalue()
        if kind == "head":
            key = hashlib.blake2b(data, digest_size=16).hexdigest()
            self.history[key] = self.data.qpos[:19].copy()
            if len(self.history) > 12000:
                self.history.popitem(last=False)
        return data

    def ask(self, kind, **options):
        box = queue.Queue(1)
        self.jobs.put((kind, options, box))
        return box.get(timeout=3)

    def run(self, pipe, port, stop):
        w, h = CAMERA_SIZE
        self.head = mujoco.Renderer(self.model, h, w)
        threading.Thread(target=self.answer, args=(pipe,), daemon=True).start()
        server = ThreadingHTTPServer(("127.0.0.1", port), self.handler())
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        while not stop.is_set():
            self.release_idle(time.monotonic())
            try:
                kind, options, box = self.jobs.get(timeout=.5)
            except queue.Empty:
                continue
            box.put(self.render(kind, options))

    def answer(self, pipe):
        while True:
            pipe.recv()
            try:
                pipe.send_bytes(self.ask("head"))
            except queue.Empty:
                pipe.send_bytes(b"")

    def handler(eye):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                url = urlparse(self.path)
                query = {k: v[0] for k, v in parse_qs(url.query).items()}
                try:
                    if url.path == "/":
                        body, kind = PAGE.encode(), "text/html; charset=utf-8"
                    elif url.path == "/view.jpg":
                        options = {k: float(query.get(k, v)) for k, v in (("az", 150), ("el", -24), ("d", 3.2))}
                        if not all(map(math.isfinite, options.values())):
                            raise ValueError
                        options["d"] = max(.5, min(20, options["d"]))
                        options["overview"] = query.get("overview") == "1"
                        body, kind = eye.ask("chase", **options), "image/jpeg"
                    elif url.path == "/head.jpg":
                        body, kind = eye.ask("head"), "image/jpeg"
                    elif url.path == "/rgbd":
                        body, kind = eye.ask("rgbd", key=query.get("key")), "application/json"
                        if not body:
                            return self.send_error(404)
                    elif url.path == "/truth":                          # 仿真真值，验收时对答案用
                        with eye.lock:
                            s = list(eye.state[:42])
                        yaw = math.atan2(2 * (s[3] * s[6] + s[4] * s[5]), 1 - 2 * (s[5] ** 2 + s[6] ** 2))
                        # 仅旁观/验收端读取，防止误把另一轮或关闭了干扰的仿真记作通过。
                        settings = dict(layout="office", doors=doors(), noise=interference()) if current().draw is office else {}
                        body = json.dumps({**settings, "x": s[0], "y": s[1], "z": s[2], "yaw": yaw, "walking": bool(s[38]),
                                           "age": time.monotonic() - s[37], "slow": s[40], "contacts": int(s[41])}).encode()
                        kind = "application/json"
                    else:
                        return self.send_error(404)
                except (ValueError, queue.Empty):
                    return self.send_error(503)
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass
        return Handler


def main(state, lock, pipe, port, stop):
    Eye(state, lock).run(pipe, port, stop)

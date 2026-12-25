"""只监听 IPv4 回环地址的本机控制台。"""
import base64
import json
import mimetypes
import os
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .harness import scrub
from .link import LinkError
from .robot import STATES, Interrupted
from .scene import Scene
from .world.layouts import current as current_layout

WEB = Path(__file__).with_name("web").resolve()
PORT = 18863


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


class Console(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, agent, sim=False, port=PORT):
        self.agent, self.sim = agent, sim
        self.skills, self.harness = agent.skills, agent.skills.harness
        self.robot, self.events, self.config = self.harness.robot, self.harness.events, self.harness.config
        self.token = secrets.token_urlsafe(32)
        self.session = secrets.token_hex(8)    # 只区分控制台重启，不能用于提交命令
        self.events.hidden.append(self.token)
        self.walker = None
        self.walk_lock = threading.Lock()
        self.closed = threading.Event()
        super().__init__(("127.0.0.1", port), Handler)
        self.hosts = {f"{name}:{self.server_port}" for name in ("localhost", "127.0.0.1")}
        threading.Thread(target=self.publish, daemon=True, name="rua-state").start()

    def state(self):
        r = self.robot
        s = r.status
        scene, rec = self.skills.scene, self.skills.recorder
        status = dict(online=r.online, name=r.name,
                      state=s.get("state"), state_text=STATES.get(s.get("state"), "等待状态"),
                      battery=s.get("battery_percent"), motion_enabled=s.get("motion_enabled"),
                      motion_reason=s.get("motion_reason"),
                      posture=s.get("posture") if r.online else None,
                      light=s.get("light") if r.online else None, avoid=s.get("avoid") if r.online else None,
                      control=s.get("control"), located=r.located, pose=r.pose, pose_source=s.get("pose_source"),
                      problems=s.get("problems") or [], error=s.get("error") or "\n".join(s.get("problems") or []) or None)
        agent = self.agent.status()
        if hasattr(self, "replays"):
            agent.update(ready=False, provider="replay", model="")
            status["name"] = "只读回放 · " + scene.data["label"]
        summary = scene.summary() if scene else None
        if summary:
            from .dispatch import confirmed
            rows = summary["objects"]
            floor_z = scene.floor.floor_z if scene.floor else 0.
            if "observations" not in scene.data:
                floor_z = (scene.data.get("recon") or {}).get("floor_z", floor_z)
            summary["objects"] = [o for o in rows if confirmed(o)]
            weak = {o["id"]:o for o in scene.data.get("pending", []) + [o for o in rows if not confirmed(o)]}
            summary["pending"] = [dict(o, pending=True, certain=False, height_m=round(o["z"]-floor_z,4))
                                  for o in weak.values() if not o.get("invalid") and o["id"] not in scene.data.get("aliases", {})]
        return dict(session=self.session, sim=self.sim, robot=status, agent=agent,
                    reconstruction_enabled="reconstruct" in self.skills.tools,
                    plan=self.skills.steps, autonomous=r.explores,
                    layout=os.getenv("GO2_RUA_LAYOUT") if self.sim else None,
                    layout_ui=current_layout().ui() if self.sim else None,
                    view_port=int(os.getenv("GO2_RUA_VIEW_PORT", "18871")) if self.sim else None,
                    scan=rec.summary() if rec else None, scene=summary,
                    goal=self.skills.goal, approval=self.harness.approval)

    def publish(self):
        previous = None
        while not self.closed.is_set():
            state = self.state()
            snapshot = encode(state)
            if previous != snapshot:
                self.events.emit("state", state=state)
                previous = snapshot
            self.closed.wait(.5)

    def walk(self, ticket=None):
        with self.walk_lock:
            if (not self.sim or current_layout().guide or self.agent.lock.locked()
                    or not self.robot.scanning or self.harness.stopping
                    or (self.walker and self.walker.is_alive())):
                return False
            if ticket is not None and ticket != self.harness.epoch:
                return False
            self.walker = threading.Thread(target=self.observe, daemon=True, name="rua-tour")
            self.walker.start()
            return True

    def observe(self):
        try:
            self.robot.sim_walk()
            self.events.emit("note", text="模拟带路结束，可以保存地图了。")
        except (LinkError, TimeoutError, RuntimeError) as error:
            self.events.emit("error", text=str(error) or "模拟带路中止，请检查模拟服务")

    RESETS = {"chat": "已开始新对话，地图还在",
              "home": "狗已回到起点并定位好，地图还在",
              "all": "已从空地图重新开始",
              "scene": "已换回这张地图"}

    def reset(self, what, ident=None, ticket=None):
        """操作者在页面上重新开始。占着任务锁执行，不会和任务交叉。返回做成了没有和一句说明。"""
        agent = self.agent
        with self.walk_lock:
            if (self.walker and self.walker.is_alive()) or not agent.lock.acquire(False):
                return False, "狗正在执行任务，先按停止，停稳后再重新开始"
        try:
            if what == "home" and not self.sim:
                return False, "真狗不能自动搬回起点，请用遥控器带回去再定位"
            if what != "chat":
                if not self.harness.begin(ticket):
                    return False, "正在停下，请稍后再试"
                {"home": self.skills.home, "all": self.skills.restart,
                 "scene": lambda: self.skills.switch(ident)}[what]()
            agent.forget()
        except Interrupted:
            return False, "已停止，没有完成重置"
        except (ValueError, LinkError, TimeoutError) as error:
            return False, str(error) or "狗没有回应，请检查连接"
        except OSError:
            return False, "地图文件没能写入，请检查磁盘"
        finally:
            agent.lock.release()
        text = self.RESETS[what]
        if what == "all":
            text += "，狗在起点" if self.sim else "，狗没有动"
        elif what == "scene":
            text += "，狗在起点" if self.sim else "，请先确认狗站在哪里并重新定位"
        return True, text

    def shelf(self):
        if hasattr(self, "replays"):
            return [dict(id=k, label=s.data["label"], photos=len(s.frames), objects=0, rooms=[])
                    for k, s in self.replays.items() if s is not self.skills.scene]
        return [dict(id=s.data["id"], label=s.data["label"], photos=len(s.frames), objects=len(s.data["objects"]),
                     rooms=[r["name"] for r in s.data.get("rooms", []) if r.get("name")]) for s in Scene.shelf(self.config)]

    def stop(self):
        self.harness.stop()
        self.events.emit("note", text="已请求停止")

    def server_close(self):
        self.closed.set()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def valid(self):
        hosts = self.headers.get_all("Host") or []
        if len(hosts) != 1 or hosts[0] not in self.server.hosts:
            self.send_json({"error": "只允许本机访问"}, 403)
            return False
        return True

    def send_bytes(self, data, content_type, status=200, encoding=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if encoding:
            self.send_header("Content-Encoding", encoding)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, value, status=200):
        self.send_bytes(encode(value), "application/json; charset=utf-8", status)

    def stream(self, since):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        while not self.server.closed.is_set():
            events = self.server.events.since(since)
            if not events:
                self.wfile.write(b": keepalive\n\n")
            for event in events:
                self.wfile.write(b"data: " + encode(event) + b"\n\n")
                since = event["seq"]

    def do_GET(self):
        if not self.valid():
            return
        server = self.server
        scene = server.skills.scene
        try:
            url = urlsplit(self.path)
            path = url.path
            if path == "/api/state":
                return self.send_json(scrub(server.state(), server.events.hidden))
            if path == "/api/events":
                seq = int(parse_qs(url.query).get("since", ["0"])[0])
                return self.stream(max(0, seq))
            if path == "/api/scenes":
                return self.send_json(server.shelf())
            if path == "/api/floorplan" and scene and scene.floor:
                return self.send_json(scene.floor.packet)
            if path == "/api/live":
                live = server.robot.live if server.robot.scanning else None
                return self.send_json(dict(points=(live or {}).get("points", []),
                                           trail=[p[:2] for p in (live or {}).get("trail", [])]))
            if path == "/api/cloud":
                return self.send_json(scene.cloud() if scene else {"method": None, "mesh": False, "points": []})
            if path in ("/api/mesh.bin", "/api/mesh.webp") and scene and scene.data["recon"]:
                packed = path.endswith("bin")
                data = (scene.reconstruction / ("mesh.bin.gz" if packed else "mesh.webp")).read_bytes()
                return self.send_bytes(data, "application/octet-stream" if packed else "image/webp",
                                       encoding="gzip" if packed else None)
            if path == "/api/camera.jpg":
                packet = server.robot.latest
                if not packet or time.monotonic() - packet["at"] > 2.5:
                    return self.send_json({"error": "没有新画面"}, 503)
                return self.send_bytes(base64.b64decode(packet["camera"]["jpeg"]), "image/jpeg")
            match = re.fullmatch(r"/api/image/([a-zA-Z0-9_-]+)\.jpg", path)
            if match:
                image = server.events.images.get(match[1]) or (scene and scene.images().get(match[1]))
                if image:
                    return self.send_bytes(image.read_bytes(), "image/jpeg")
            if path == "/" or path.startswith("/web/"):
                file = (WEB / ("index.html" if path == "/" else path[5:])).resolve()
                if WEB in file.parents and file.is_file():
                    content = file.read_bytes()
                    if file.suffix == ".html":
                        content = content.replace(b"__RUA_TOKEN__", server.token.encode())
                    return self.send_bytes(content, mimetypes.guess_type(file)[0] or "application/octet-stream")
            self.send_json({"error": "没有这项资源"}, 404)
        except (ConnectionError, TimeoutError):
            pass
        except (ValueError, OSError):
            self.send_json({"error": "资源不可用或参数错误"}, 400)

    def do_POST(self):
        # 在读请求体和等行走锁之前取号，不能把旧排队请求当成停车后的新指令。
        server = self.server
        ticket = None if hasattr(server, "replays") else server.harness.epoch
        busy = not server.sim and (server.agent.lock.locked() or server.harness.stopping)
        if not self.valid():
            return
        if not secrets.compare_digest(self.headers.get("X-RUA", "").encode(), server.token.encode()):
            return self.send_json({"error": "请刷新控制台页面"}, 403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16384 or "Transfer-Encoding" in self.headers:
                raise ValueError()
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError()
            if hasattr(server, "replays"):
                choice = body.get("id")
                if (self.path == "/api/reset" and body.get("what") == "scene"
                        and isinstance(choice, str) and choice in server.replays):
                    server.skills.scene = server.replays[choice]
                    return self.send_json({"ok": True, "text": "已切换录像"})
                return self.send_json({"error": "只读录像不执行任务"}, 403)
            if self.path in ("/api/message", "/api/navigate"):
                click = self.path == "/api/navigate"
                text = "" if click else body.get("text")
                if not click and (not isinstance(text, str) or not 1 <= len(text.strip()) <= 2000):
                    raise ValueError()
                if not click:
                    from . import controls
                    command = controls.one(text)
                    if controls.STOP.fullmatch(text.strip()):
                        server.stop()
                        return self.send_json({"ok": True}, 200)
                    if server.sim and command and command[0] == "set_light" and server.agent.lock.locked():
                        server.agent.submit(text.strip(), ticket=ticket)
                        return self.send_json({"ok": True}, 200)
                def submit():
                    return server.agent.submit(text.strip(), body if click else None, ticket=ticket)

                if not server.sim:
                    # 真机拒绝忙时请求，即使读完请求体时旧任务恰好已结束。
                    if busy or not server.walk_lock.acquire(False):
                        return self.send_json({"error": "正在执行，请先停止"}, 409)
                    try:
                        accepted = submit()
                    finally:
                        server.walk_lock.release()
                    if not accepted:
                        return self.send_json({"error": "正在执行，请先停止"}, 409)
                else:
                    with server.walk_lock:
                        accepted = not (server.walker and server.walker.is_alive()) and submit()
                if not accepted:
                    return self.send_json({"error": "智能体忙或尚未就绪"}, 409)
            elif self.path == "/api/approve":
                if not server.harness.approve(body.get("id"), body.get("ok"), body.get("scope", "once")):
                    return self.send_json({"error": "确认已过期或参数无效"}, 409)
            elif self.path == "/api/reset":
                if busy:
                    return self.send_json({"error": "正在执行，请先停止"}, 409)
                what, ident = body.get("what"), body.get("id")
                if what not in server.RESETS or (what == "scene") != isinstance(ident, str):
                    raise ValueError()
                done, text = server.reset(what, ident, ticket)
                return self.send_json({"ok": True, "text": text} if done else {"error": text}, 200 if done else 409)
            elif self.path == "/api/stop":
                server.stop()
            elif self.path == "/api/sim/walk" and server.sim:
                if not server.walk(ticket):
                    return self.send_json({"error": "请先开始建图，或等待上一次带路结束"}, 409)
            else:
                return self.send_json({"error": "没有这项操作"}, 404)
            self.send_json({"ok": True})
        except (ValueError, RecursionError):
            self.send_json({"error": "请求格式有误"}, 400)
        except (OSError, LinkError) as exc:
            message = str(exc) if isinstance(exc, LinkError) else "连接失败，请确认设备状态"
            server.events.emit("error", text=message)
            self.send_json({"error": message}, 503)

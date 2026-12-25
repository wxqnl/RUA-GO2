"""原有 App 网关适配器，所有会写入网关的操作在此取得操控权。"""
import base64
import contextlib
import math
import threading
import time

from .geometry import wrap, yaw_of
from .link import LinkError
from .robot import Robot, Interrupted, STATES, depth_points


class AppRobot(Robot):
    def __init__(self, link, gear=0):
        super().__init__()
        self.link = link
        self.name = link.robot["name"]
        self.gear = gear
        self.link.listeners.append(self.on_image)

    @property
    def online(self):
        return self.link.online and time.monotonic() - self.status_at < 4.

    def on_image(self, packet):
        self.latest = packet
        for listener in list(self.listeners):
            listener(packet)

    def start(self):
        if not self.link.online:
            self.link.start()
        self.refresh()
        self.worker = threading.Thread(target=self.poll, daemon=True, name="rua-status")
        self.worker.start()
        return self

    def close(self):
        if self.link.drive_lease or self.status.get("state") == "navigating" or self.link.lease_depth:
            with contextlib.suppress(LinkError):
                self.pause()
        self.closed.set()
        if self.on_image in self.link.listeners:
            self.link.listeners.remove(self.on_image)
        if hasattr(self, "worker"):
            self.worker.join(1)
        self.link.close()

    def poll(self):
        turn = 0
        while not self.closed.wait(.1):
            try:
                turn += 1
                if self.scanning and turn % 2 == 0:
                    since = (self.live or {}).get("seq", 0)
                    snap = self.link.media("live-map?since=%d" % since, 6)
                    if self.scanning and snap.get("points"):
                        self.live = snap
                    if self.scanning and not self.status.get("demo"):
                        self.track(snap.get("pose"))
                if turn % 4 == 0 or (self.scanning and self.status.get("demo")):
                    self.refresh()
            except (LinkError, TimeoutError):
                self.closed.wait(.5)

    def refresh(self, timeout=8):
        with self.refresh_lock:
            self.status = self.link.get("status", timeout)
            self.status_at = time.monotonic()
            # 模拟器的 status 与地图同系，更新频率比模拟点云高。
            if self.status.get("state") != "mapping" or self.status.get("demo"):
                self.track(self.status.get("pose"))
            return self.status

    def pause(self):
        """立即请求停止。不等模型、不等其他操作，任何线程都可调用。"""
        self.halt.set()
        try:
            if self.link.drive_lease:
                self.link.stop_drive()
            try:
                return self.link.post("pause", timeout=4)
            except LinkError as error:
                if "操控权" not in str(error):
                    raise
            self.link.post("claim", timeout=4)
            try:
                return self.link.post("pause", timeout=4)
            finally:
                self.link.post("release", timeout=4)
        except (LinkError, TimeoutError) as error:
            raise LinkError("无法确认停止，狗可能仍在走，请用遥控器接管") from error

    def start_map(self):
        with self.link.control():
            self.check_halt()
            self.link.post("map-start", {"source": "xt16"}, 40)
        self.trail.clear()
        self.scanning = True
        self.live = None
        self.refresh()

    def cancel_map(self):
        self.scanning = False
        with self.link.control():
            self.link.post("map-cancel", timeout=30)
        self.refresh()

    def save_map(self, label):
        """存图并在原地重新定位，返回 (地图编号, 是否定位成功, 说明)。

        狗上的重定位以“起点”为初值，而人带狗走完后通常不在起点。所以先把起点临时改到
        狗现在站的位置，定位成功后再改回建图原点，原有的回起点流程不受影响。
        """
        here = self.pose
        with self.link.control():
            self.check_halt()
            key = self.link.post("map-save", {"label": label}, 125)["map"]
            self.scanning = False
            if here is None:
                self.refresh()
                return key, False, "存图前没有位姿，请把狗放回起点后在 App 里定位"
            return self._localize(key, here)

    def _localize(self, key, here):
        mission = self.link.get("mission/" + key)
        origin = mission["home"]
        problem = None
        try:
            self.check_halt()
            revision = self.move_home(key, mission["revision"], *here)
            self.check_halt()
            self.link.post("teach", {"map": key, "revision": revision}, 40)
        except (LinkError, TimeoutError) as error:
            problem = str(error) or "重定位超时"
        finally:
            # 即使修改已落盘而回包丢失，也用指定地图最新的 revision 恢复。
            for attempt in range(3):
                try:
                    current = self.link.get("mission/" + key, 5)
                    if current["home"] != origin:
                        self.move_home(key, current["revision"], origin["x"], origin["y"], yaw_of(origin))
                    break
                except (LinkError, TimeoutError) as error:
                    if attempt == 2:
                        raise LinkError("无法确认地图 %s 的起点已恢复，请在 App 核对起点后再使用" % key) from error
                    time.sleep(.25)
        self.refresh()
        return key, problem is None, problem

    def move_home(self, key, revision, x, y, yaw):
        return self.link.post("home", {"map": key, "revision": revision, "x": x, "y": y, "yaw": yaw}, 15)["revision"]

    # 移动 -----------------------------------------------------------------

    def map_data(self, key):
        return self.link.media("floorplan/" + key), self.link.get("points/" + key, 45)["points"]

    def revision(self):
        return {"map": self.status["map"], "revision": self.status["map_revision"]}

    def localize(self, key, x, y, yaw):
        with self.link.control():
            current = self.link.get("mission/" + key)
            if self.refresh()["map"] != key:
                self.link.post("activate", {"map": key, "revision": current["revision"]})
            return self._localize(key, (x, y, yaw))[1]

    def plan(self, x, y):
        with self.link.control():
            return self.link.post("plan", {**self.revision(), "x": x, "y": y}, 45)

    def depth(self):
        packet = self.link.media("depth", 2)
        return packet if packet.get("source") == "camera" else None

    def gesture(self, action):
        if action not in {"hello", "stretch", "sit", "rise-sit", "dance-1", "dance-2", "sport-finished"}:
            from .native.robot import Unsupported
            raise Unsupported("这台狗不支持这个动作（App 网关）")
        with self.link.control():
            self.check_halt()
            if action == "sport-finished":
                return self.link.post("sport-finished")
            self.link.post("sport", {"id": action}, 15)

    def goto(self, x, y, yaw, progress=None, timeout=300):
        with self.link.control():
            return self._goto(x, y, yaw, progress, timeout)

    def _goto(self, x, y, yaw, progress=None, timeout=300):
        """走到地图坐标并等到真正停稳。回包只代表受理，到没到以位姿为准。"""
        self.check_halt()
        generation = self.link.disconnects
        try:
            self.link.post("goto", {**self.revision(), "x": x, "y": y, "yaw": yaw}, 60)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                self.halt.wait(.25)
                self.check_halt()
                status = self.refresh(3)
                if self.link.disconnects != generation or self.link.lease_lost:
                    raise LinkError("导航连接中断")
                if status.get("control") != "mine":
                    raise Interrupted("操控权已转移，狗可能仍在走，请用遥控器接管")
                state = status["state"]
                if progress:
                    progress(status)
                if state == "completed":
                    stopped = self.settle()
                    pose = self.pose
                    if not pose or not stopped:
                        raise LinkError("无法确认停稳，请用遥控器接管", 409)
                    return {"error_m": math.hypot(pose[0] - x, pose[1] - y), "stopped": stopped, "pose": pose}
                if state in ("fault", "stop-unconfirmed", "paused", "idle"):
                    raise LinkError("导航中断（%s），请用遥控器核对停车状态" % STATES[state], 409)
            self.pause()
            raise LinkError("导航超时，已请求停止", 408)
        except Interrupted:
            raise
        except (LinkError, TimeoutError) as error:
            if getattr(error, "status", None) and error.status < 500:
                raise
            raise LinkError("导航途中失去连接，狗可能仍在走，请用遥控器接管") from error

    def obstacle_ahead(self, reach):
        """机身前方通道内最近障碍的距离；没有新鲜雷达数据时抛错，不当作没有障碍。"""
        cloud = self.link.media("depth", 6)
        if cloud["age"] > 1.5:
            raise LinkError("前方深度数据过旧")
        nearest = None
        if not any(base64.b64decode(cloud["data"])):
            raise LinkError("前方深度为空，请检查传感器")
        for forward, left, up in depth_points(cloud):
            if abs(left) < .32 and .18 < forward < reach and (.08 if self.status.get("demo") else -.12) < up < .8:
                nearest = forward if nearest is None else min(nearest, forward)
        return nearest

    def walk(self, meters=None, degrees=None, progress=None):
        meters, degrees = meters or 0., degrees or 0.
        gear = self.gear
        if gear not in (0, 1):
            raise ValueError("请使用低速或中速档")
        angle = math.radians(degrees)
        duration = max(meters / .15, abs(angle) / .3) + 6

        def step():
            self.check_halt()
            status = self.refresh(2)
            if not self.pose or status["control"] != "mine" or not status.get("motion_enabled"):
                raise LinkError("操控权、定位或运动锁发生变化，已中止")
            x, y, yaw = self.pose
            remaining = meters - math.dist(start[:2], (x, y))
            turn = abs(angle) - math.copysign(1., angle) * wrap(yaw - start[2])
            if (meters and remaining < .02) or (degrees and turn < .025):
                return None
            if self.obstacle_ahead(.65 if degrees else min(1.2, remaining + .6)) is not None:
                raise ValueError("前方有障碍，请由人检查通道")
            self.check_halt()
            if meters:
                return (min(100, max(20, remaining * 400)), 0, 0)
            return (0, 0, math.copysign(min(100, max(20, turn * 300)), angle))

        if self.obstacle_ahead(.65 if degrees else min(1.2, meters + .6)) is not None:
            raise ValueError("前方有障碍，请由人检查通道")
        with self.link.control():
            self.check_halt()
            start = self.pose
            if not start:
                raise LinkError("没有新鲜的位姿，不能短距离移动")
            self.link.drive(step, gear=gear, timeout=duration)
            if not self.settle():
                raise ValueError("无法确认停稳，请用遥控器接管")
        return dict(moved_m=math.dist(start[:2], self.pose[:2]), turned_deg=math.degrees(wrap(self.pose[2] - start[2])),
                    reason="done")

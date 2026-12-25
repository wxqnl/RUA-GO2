"""驱动共用的状态、位姿插值、拍照和停止信号。"""
import base64
import math
import threading
import time
from collections import deque

from .geometry import wrap, yaw_of
from .link import LinkError

STATES = {
    "idle": "空闲", "mapping": "正在建图", "saving-map": "正在保存地图", "teaching-localizing": "正在重定位",
    "teaching": "已定位", "localizing": "正在重定位", "navigating": "正在走向目标", "paused": "已暂停",
    "completed": "已到达", "fault": "出错停下", "stop-unconfirmed": "未确认停稳",
}


class Interrupted(LinkError):
    """人按了停止。"""


class Reconsider(LinkError):
    """模型请求结束这次移动，任务仍可继续。"""


class Blocked(LinkError):
    """路被挡住，狗已停下。distance 是障碍在机身前方多远，不知道时为 None。"""

    def __init__(self, message, distance=None):
        super().__init__(message, 409)
        self.distance = distance


class DoorBlocked(LinkError):
    """同一个门口已无法安全重试，整项任务停止移动。"""


class Robot:
    simulated = False                       # 驱动的是模拟环境
    explores = False                        # 能不能自己边走边建图，并接着旧图扩建
    correction, lift = None, 0.             # 扩建存图时对本次位姿的修正，见 space.match；高度另算
    fixes = None                            # 存图时把各圈雷达对齐以后，照片和轨迹该怎么跟着改，见 register.Fixes

    def __init__(self):
        self.door_map = (None, ())
        self.recoveries = {}
        self.listeners = []
        self.latest = None
        self.status = {}
        self.status_at = 0.
        self.trail = deque(maxlen=400)      # (时刻, x, y, yaw)
        self.scanning = False
        self.live = None                    # 建图期间最近一次点云快照
        self.watchers = []
        self.halt = threading.Event()
        self.reconsider = threading.Event()
        self.closed = threading.Event()
        self.refresh_lock = threading.Lock()

    def track(self, pose, at=None):
        if pose:
            sample = (time.monotonic() if at is None else at, pose["x"], pose["y"], yaw_of(pose))
            self.trail.append(sample)
            for watcher in list(self.watchers):
                watcher(sample)

    @property
    def pose(self):
        """当前位姿 (x, y, yaw)；超过 2.5 秒没更新就当作未定位。"""
        if self.trail and time.monotonic() - self.trail[-1][0] < 2.5:
            return self.trail[-1][1:]
        return None

    @property
    def located(self):
        return bool(self.online and self.pose and self.status.get("map") and self.status.get("pose")
                    and self.status.get("located", True)
                    and self.status.get("pose_source", "slam") == "slam"
                    and self.status.get("state") in ("idle", "teaching", "completed", "navigating", "paused"))

    def pose_at(self, moment):
        """按时间插值位姿，返回 (x, y, yaw, 角速度)；moment 不在记录范围内返回 None。"""
        trail = list(self.trail)
        for before, after in zip(trail, trail[1:]):
            if before[0] <= moment <= after[0]:
                span = after[0] - before[0]
                if span > 1.2:
                    return None
                k = (moment - before[0]) / max(span, 1e-6)
                turn = wrap(after[3] - before[3])
                return (before[1] + (after[1] - before[1]) * k, before[2] + (after[2] - before[2]) * k,
                        wrap(before[3] + turn * k), abs(turn) / max(span, 1e-6))
        return None

    def forget(self):
        """不再用现在这张地图定位。狗不动。"""

    def check_halt(self):
        if self.halt.is_set():
            raise Interrupted("操作者按了停止")
        if self.reconsider.is_set():
            raise Reconsider("途中请求重新观察")

    def settle(self, seconds=1.0, timeout=6.0):
        """等到位姿在 seconds 秒内几乎不变，返回是否停稳。"""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.check_halt()
            time.sleep(.25)
            recent = [s for s in list(self.trail) if s[0] > time.monotonic() - seconds]
            if len(recent) < 2 or recent[-1][0] - recent[0][0] < seconds * .5:
                continue
            if all(math.hypot(s[1] - recent[-1][1], s[2] - recent[-1][2]) < .03
                   and abs(wrap(s[3] - recent[-1][3])) < .05 for s in recent):
                return True
        return False

    def keep(self, k):
        """请狗留住编号 k 的原图。只有走动时传小图的连接方式才用得上。"""

    def photo(self, after=None, timeout=5.0, full=True):
        """取一张 after 时刻之后拍的画面，避免把旧图当成新观测。full 为假时小图也行，走动途中用。"""
        after = time.monotonic() if after is None else after
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.check_halt()
            packet = self.latest
            if packet and packet["at"] >= after:
                return packet
            time.sleep(.05)
        raise LinkError("头部相机没有新画面")


def depth_points(packet):
    """狗上 160×90 前视深度图 → 机身系点 (前, 左, 上)。"""
    data = base64.b64decode(packet["data"])
    w, h = packet["w"], packet["h"]
    focal = w / (2 * math.tan(math.radians(packet["hfov"] / 2)))
    step = (packet["far"] - packet["near"]) / 254
    for i, value in enumerate(data):
        if value:
            d = packet["near"] + (value - 1) * step
            yield d, (w / 2 - i % w - .5) * d / focal, (h / 2 - i // w - .5) * d / focal

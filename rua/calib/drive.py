"""第二步的采集：人用遥控器带狗走，站住了自动拍。程序只听和看，不发任何运动指令。"""
import json
import math
import threading
import time

import cv2
import numpy as np

from ..config import write_private
from ..geometry import wrap
from ..space import level, thin
from . import board, mount
from .capture import look

STILL = 1.                              # 画面静止这么久才算站住
STEADY = 2.5                            # 相邻两帧角点平均移动不超过这么多像素
TURNING = 45                            # 估计时间差要这么多帧转动中的画面
SPIN = math.radians(8)                  # 每秒转过这么多才算转动
GOOD = np.array([.35, .35, .7]), .013   # 横滚、俯仰、偏航（度）和位置（米）的把握都要到这个程度
MOST = 36                               # 停过这么多处还不到，就按现有的算，并如实标出来
GOALS = {"总数": 20, "近处": 5, "远处": 5, "板子在画面左边": 4, "板子在画面右边": 4, "从左侧斜着看": 3, "从右侧斜着看": 3}
TIPS = {"近处": "把狗开到离板子 0.6 到 0.9 米，面朝板子站住", "远处": "把狗开到离板子 1.2 到 1.6 米，面朝板子站住",
        "板子在画面左边": "让狗向右转一点，板子落在画面左边再站住", "板子在画面右边": "让狗向左转一点，板子落在画面右边再站住",
        "从左侧斜着看": "人面对板子时的左手边：把狗开过去，斜着看板子再站住", "从右侧斜着看": "人面对板子时的右手边：把狗开过去，斜着看板子再站住",
        "总数": "换个远近或角度，再站住几处"}


class MountStep:
    def __init__(self, folder, lens, bottoms=(0., 0.), five=.18):
        self.folder, self.lens = folder, lens
        self.heights, self.square = {1: bottoms[0], 2: bottoms[1]}, five / 5
        self.detectors = {n: board.detector(n) for n in (1, 2)}
        self.stops, self.frames, self.track, self.window, self.clouds = [], [], [], [], []
        self.last = self.seen = self.result = self.error = None
        self.turning, self.judged, self.marked, self.need = 0, 0, False, GOALS["总数"]
        self.solving = False
        self.message = "用遥控器带狗在板子前面走，每到一处站稳两秒"
        self.lock = threading.Lock()

    # 输入 -----------------------------------------------------------------

    def pose(self, sample):
        with self.lock:
            self.track.append(sample)

    def cloud(self, points):
        """建图坐标系里的雷达点，用来核对墙面和地面。"""
        with self.lock:
            if len(self.clouds) < 600:
                self.clouds.append(points[::3])

    def add(self, packet, jpeg, image):
        self.observe(packet["at"], packet["telemetry"]["rpy"], look(self.detectors, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)), jpeg)

    def observe(self, at, rpy, seen, jpeg=None):
        seen = {n: v for n, v in seen.items() if len(v[0]) >= 10}
        self.seen = np.concatenate([v[1] for v in seen.values()]) if seen else None
        if self.result or self.solving or rpy is None:
            return
        if not seen:
            self.window, self.last = [], None
            self.message = "看不到标定板，请让狗面朝板子"
            return
        if len(self.track) < 2 or at - self.track[-1][0] > 1.5:
            self.message = "还没有收到雷达定位，请稍等"
            return
        frame = dict(at=at, rpy=rpy, seen=seen)
        self.frames.append(frame)
        moved = self.moved(self.last, seen)
        self.last = seen
        if moved > STEADY:
            self.window, self.marked = [], False
            self.message = "正在走动，到了位置请站稳"
        self.window.append(frame)
        if self.window[-1]["at"] - self.window[0]["at"] < STILL or len(self.window) < 5:
            if moved <= STEADY:
                self.message = "站稳别动"
        elif not self.marked:
            self.settle(jpeg)
        self.count_turning()
        if self.ready() and not self.solving:
            self.solving = True
            threading.Thread(target=self.finish, daemon=True).start()

    @staticmethod
    def moved(last, seen):
        if not last:
            return math.inf
        far = [np.linalg.norm(last[n][1][last[n][0] == i][0] - q) for n in seen if n in last
               for i, q in zip(*seen[n]) if i in last[n][0]]
        return float(np.mean(far)) if len(far) >= 6 else math.inf

    def settle(self, jpeg):
        """站住的这段时间里，位姿、倾角和角点各取平均，记成一处。"""
        frames = self.window[-12:]
        with self.lock:
            poses = np.array([s for s in self.track[-200:] if frames[0]["at"] <= s[0] <= frames[-1]["at"] + .1], float).reshape(-1, 4)
        if len(poses) < 4:
            self.message = "雷达定位没有跟上，请再站一会儿"
            return
        yaw = np.unwrap(poses[:, 3])
        x, y, yaw = np.median(poses[:, 1]), np.median(poses[:, 2]), float(np.median(yaw))
        if np.hypot(poses[:, 1] - x, poses[:, 2] - y).max() > .04:
            self.message = "雷达定位在晃，请再站一会儿"
            return
        if any(math.hypot(s["pose"][0] - x, s["pose"][1] - y) < .12 and abs(wrap(s["pose"][2] - yaw)) < math.radians(7) for s in self.stops):
            self.message = "这一处拍过了，请换个位置"
            return
        seen = {}
        for n in frames[-1]["seen"]:
            groups = {}
            for f in frames:
                for i, q in zip(*f["seen"].get(n, ((), ()))):
                    groups.setdefault(int(i), []).append(q)
            keep = sorted(i for i, v in groups.items() if len(v) >= len(frames) / 2)
            if len(keep) >= 10:
                seen[n] = np.array(keep), np.array([np.mean(groups[i], 0) for i in keep])
        if not seen:
            self.message = "板子没有完整露出来，请换个位置"
            return
        stop = dict(pose=(float(x), float(y), wrap(yaw)), rpy=np.mean([f["rpy"] for f in frames], 0).tolist(), seen=seen)
        index = len(self.stops)
        self.stops.append(dict(stop, **self.kind(seen)))
        write_private(self.folder / ("mount-%03d.json" % index), json.dumps(
            dict(pose=stop["pose"], rpy=stop["rpy"], seen={n: [v[0].tolist(), v[1].round(3).tolist()] for n, v in seen.items()})))
        if jpeg:
            write_private(self.folder / ("mount-%03d.jpg" % index), jpeg)
        self.message, self.marked = "记下第 %d 处，可以走了" % (index + 1), True

    def kind(self, seen):
        """这一处算哪几类：远近、板子在画面哪边、从哪边斜着看。"""
        n = max(seen, key=lambda k: len(seen[k][0]))
        ids, p = seen[n]
        flat = board.board(1).getChessboardCorners()[ids].astype(float) * (self.square / board.SQUARE)
        R, t, _ = self.lens.locate(flat, p)
        away = R[:, 2]                                            # 指向板子背后。狗在人面对板子时的左手边，它就偏在视线左边
        slant = math.degrees(math.atan2(away[0], away[2])) - math.degrees(math.atan2(t[0], t[2]))
        u = p[:, 0].mean() / self.lens.size[0]
        return dict(far=float(np.linalg.norm(t)), u=float(u), slant=slant)

    def counts(self):
        far, u, slant = (np.array([s[k] for s in self.stops]) for k in ("far", "u", "slant"))
        return {"总数": len(self.stops), "近处": int((far < .95).sum()), "远处": int((far > 1.15).sum()),
                "板子在画面左边": int((u < .4).sum()), "板子在画面右边": int((u > .6).sum()),
                "从左侧斜着看": int((slant < -12).sum()), "从右侧斜着看": int((slant > 12).sum())}

    def goals(self):
        return dict(GOALS, 总数=self.need)

    def count_turning(self):
        """数一数有多少帧是转动中拍的。位姿比画面到得晚，所以只看稍早一点的画面。"""
        with self.lock:
            recent = np.array(self.track[-80:], float)
        while self.judged < len(self.frames) and self.frames[self.judged]["at"] < recent[-1, 0] - .3:
            frame = self.frames[self.judged]
            frame["turning"] = bool(mount.along(recent, np.array([frame["at"]]))[1][0] > SPIN)
            self.turning += frame["turning"]
            self.judged += 1

    def ready(self):
        done, goals = self.counts(), self.goals()
        return all(done[k] >= goals[k] for k in goals) and self.turning >= TURNING

    def hint(self):
        done, goals = self.counts(), self.goals()
        for k in [*TIPS]:
            if done[k] < goals[k]:
                return TIPS[k]
        return "最后一项：让狗原地左右慢慢转，来回几次，板子一直留在画面里"

    # 求解 -----------------------------------------------------------------

    def finish(self):
        try:
            m, b, info = mount.solve(self.lens, self.stops, self.heights, self.square)
            info["weak"] = bool((np.array(info["std_deg"]) > GOOD[0]).any() or max(info["std_m"]) > GOOD[1])
            if info["weak"] and len(self.stops) < MOST:
                self.need = len(self.stops) + 4
                self.message = "还不够准，请再换几个位置站住"
                return
            with self.lock:
                track, clouds = list(self.track), list(self.clouds)
            found = mount.lag(self.lens, m, b, [f for f in self.frames if f.get("turning")][-300:], track, self.heights, self.square)
            info.update(found or dict(delay_s=None))
            points = thin(np.concatenate(clouds), .02) if clouds else np.empty((0, 3))
            floor_z = level(points, -mount.BODY)
            if floor_z is not None:
                info["body_height"] = round(-floor_z, 4)
            info["walls"] = {n: mount.wall(points, b[n], floor_z if floor_z is not None else -mount.BODY) for n in b}
            write_private(self.folder / "mount.json", json.dumps(info, ensure_ascii=False, indent=1))
            write_private(self.folder / "track.json", json.dumps(dict(track=track, frames=[
                dict(at=f["at"], rpy=f["rpy"], seen={n: [v[0].tolist(), v[1].round(2).tolist()] for n, v in f["seen"].items()})
                for f in self.frames if f.get("turning")])))
            self.message, self.result = "安装位置标定完成", info
        except (ValueError, StopIteration, cv2.error, np.linalg.LinAlgError) as error:
            self.need = len(self.stops) + 4
            self.message = "没有算出来（%s），请再换几个位置站住" % (error or type(error).__name__)
        finally:
            self.solving = False

    def state(self):
        done, goals = self.counts(), self.goals()
        return dict(count=len(self.stops), message=self.message, hint=self.hint(), solving=self.solving, result=self.result, error=self.error,
                    goals=[[k, min(done[k], goals[k]), goals[k]] for k in goals] + [["转动画面", min(self.turning, TURNING), TURNING]],
                    corners=None if self.seen is None else (self.seen / self.lens.size).round(4).tolist())

"""在独立线程里把画面对齐到位姿。网络线程只投递通知。"""
import base64
import io
import json
import math
import queue
import threading
import time

import numpy as np
from PIL import Image

from .config import write_private
from .geometry import wrap
from .link import LinkError

HASTY = math.radians(12)            # 转得比这快，拍出来就是糊的（曝光三十分之一秒，边缘拖出好几个像素）
SPARE = 1.8                         # 糊的照片隔得更远才收，免得占了停稳以后那张的位置

class Recorder:
    def __init__(self, robot, scene, config, vision=None):
        self.robot, self.scene, self.options = robot, scene, config["scan"]
        self.pending = queue.Queue(maxsize=40)
        self.thread = threading.Thread(target=self.collect, daemon=True, name="rua-frames")
        self.last = self.best = self.error = None
        self.hasty = False                                                              # 上一张是不是转着拍的
        self.distance = 0.
        self.active = False
        self.first = len(scene.frames), len(scene.data.setdefault("trail", []))        # 这次采集从哪里开始
        self.started = time.monotonic()
        self.previous = self.anchor = None
        self.index = None
        if vision is not None and hasattr(vision, "detect") and not config["vggt"].get("enabled"):
            from .object_index import LiveIndex
            self.index = LiveIndex(self, vision)

    def start(self):
        self.active = True
        self.robot.listeners.append(self.enqueue)
        self.robot.watchers.append(self.track)
        self.thread.start()
        return self

    def track(self, sample):
        # 以最后计入里程的位姿为准，保留慢速移动，滤掉静止时的毫米级抖动。
        delta = math.dist(sample[1:3], self.anchor[1:3]) if self.anchor else 0.
        if self.anchor is None or delta > .025:
            self.anchor = sample
            self.distance += delta
            self.scene.data.setdefault("trail", []).append(list(sample[1:3]))
        self.previous = sample
        self.enqueue(None)

    def enqueue(self, packet):
        try:
            self.pending.put_nowait(packet)
        except queue.Full:
            pass

    def summary(self):
        return dict(frames=len(self.scene.frames) - self.first[0], distance=round(self.distance, 2),
                    elapsed=round(time.monotonic() - self.started, 1))

    def stop(self):
        if not self.active:
            return
        self.active = False
        self.robot.listeners.remove(self.enqueue)
        self.robot.watchers.remove(self.track)
        self.pending.put(False)
        self.thread.join()
        if self.error:
            self.close()
            raise self.error
        if self.index and len(self.scene.frames) > self.first[0] and not self.robot.halt.is_set():
            self.index.submit(self.scene.frames[-1])

    def close(self):
        if self.index:
            self.index.close()

    def resume(self):
        """同一轮原厂建图内，停稳取回照片核对后再收补拍。沿用本次的帧数上限。"""
        self.thread = threading.Thread(target=self.collect, daemon=True, name="rua-frames")
        self.last = self.best = self.previous = None
        self.start()

    def collect(self):
        waiting = []
        while True:
            packet = self.pending.get()
            if packet is False:
                break
            if packet:
                waiting.append(packet)
            while waiting and self.previous and waiting[0]["at"] <= self.previous[0]:
                packet = waiting.pop(0)
                try:
                    self.consider(packet)
                except (ValueError, OSError, KeyError, TypeError, IndexError) as error:
                    self.error = error
            del waiting[:-20]
        try:
            self.flush()
        except OSError as error:
            self.error = error

    def consider(self, packet):
        t = packet["at"]
        if self.best and t >= self.until:
            self.flush()
        if len(self.scene.frames) - self.first[0] >= self.options["max_frames"]:
            return
        pose = self.robot.pose_at(t)
        if not pose or pose[3] > math.radians(75):
            return
        x, y, yaw, spin = pose
        hasty = spin > HASTY
        near = self.last and (math.dist(pose[:2], self.last[:2]) < self.options["step_m"]
                              and abs(wrap(yaw - self.last[2])) < math.radians(self.options["turn_deg"]) * (SPARE if hasty else 1))
        again = bool(near and self.hasty and not hasty)                                 # 停稳了，把旁边那张糊的换掉
        if near and not again:
            return
        raw = base64.b64decode(packet["camera"]["jpeg"], validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            gray = np.asarray(image.convert("L"), dtype=np.float32)
            score = float(np.diff(gray, 2, axis=0).var() + np.diff(gray, 2, axis=1).var())
            w, h = image.size
        if self.best and self.best[0] >= score:
            return
        if not self.best:
            self.until = t + .22
        rpy = (packet.get("telemetry") or {}).get("rpy") or [0., 0.]
        info = dict(x=x, y=y, yaw=yaw, roll=rpy[0], pitch=rpy[1], t=t, w=w, h=h)
        if packet.get("k"):
            info["k"] = packet["k"]
            if packet.get("rgbd"):
                info["paired"] = True
        if packet.get("rgbd_key"):
            info["rgbd_key"] = packet["rgbd_key"]
        try:
            depth = self.robot.depth()
            if depth and depth.get("source") == "camera" and 0 <= depth.get("age", math.inf) < 1.5:
                dt = time.monotonic() - depth["age"]
                dp = self.robot.pose_at(dt)
                if abs(t - dt) < .15:
                    info.update(depth=depth, depth_pose=(dp or pose)[:3])
        except (LinkError, TimeoutError):
            pass
        self.best = score, pose, raw, info, hasty, again

    def flush(self):
        if not self.best:
            return
        _, self.last, raw, info, self.hasty, again = self.best
        self.best = None
        again = again and len(self.scene.frames) > self.first[0]
        image = "%s-%04d" % (self.scene.data["id"], len(self.scene.frames) - again)
        info.update(image=image, file="frames/" + image + ".jpg")
        write_private(self.scene.root / info["file"], raw)
        if "k" in info:
            self.robot.keep(info["k"])
        if "depth" in info:
            path = "frames/" + image + ".json"
            write_private(self.scene.root / path, json.dumps(info["depth"]))
            info["depth"] = path
        if again:
            self.scene.frames[-1] = info
        else:
            # 前一帧已经不可能再被停稳后的锐利帧替换，这时才允许取原图并识别。
            if self.index and len(self.scene.frames) > self.first[0]:
                self.index.submit(self.scene.frames[-1])
            self.scene.frames.append(info)
        if self.index and not self.hasty:
            self.index.submit(info)

    def original(self, frame):
        """原图不可用时保持统一的像素坐标系。配对深度在存图时取回。"""
        if "k" not in frame:
            return False
        file = self.scene.root / frame["file"]
        lost = False
        try:
            raw = self.robot.original(frame["k"])
        except (LinkError, ValueError, TimeoutError):
            lost = True
            with Image.open(file) as image:
                out = io.BytesIO()
                image.resize((frame["w"] * 2, frame["h"] * 2), Image.Resampling.BICUBIC).save(out, "JPEG", quality=92)
                raw = out.getvalue()
        write_private(file, raw)
        frame.update(w=frame["w"] * 2, h=frame["h"] * 2)
        return lost

    def develop(self, progress):
        """等待原图落盘后取回同期深度。"""
        try:
            lost = self.index.develop() if self.index else 0
        except BaseException:
            self.close()
            raise
        todo = [f for f in self.scene.frames[self.first[0]:] if "k" in f or "rgbd_key" in f]
        for i, frame in enumerate(todo):
            if i % 5 == 0:
                progress("取回原图 %d / %d" % (i + 1, len(todo)))
            if "rgbd_key" in frame:
                self.fetch_depth(frame, frame.pop("rgbd_key"))
                continue
            if not self.index:
                lost += self.original(frame)
            k = frame.pop("k")
            if frame.pop("paired", False):
                self.fetch_depth(frame, k)
        return lost

    def fetch_depth(self, frame, k):
        from http.client import HTTPException
        try:
            pair = self.robot.depth(k)
            if pair and pair.get("source") == "camera" and abs(pair["dt"]) <= .04:
                path = "frames/" + frame["image"] + ".rgbd.json"
                write_private(self.scene.root / path, json.dumps(pair, separators=(",", ":")))
                frame["rgbd"] = path
        except (LinkError, HTTPException, KeyError, TypeError, ValueError, OSError):
            pass                                      # 可选深度取不到，原图仍可用于 VGGT

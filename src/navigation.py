import asyncio
import contextlib
import logging
import math
import time
from collections import deque
from pathlib import Path

from dds import DdsError
from storage import distance, heading_error, pose

BUTTONS = (
    "R1", "L1", "Start", "Select", "R2", "L2", "F1", "F3",
    "A", "B", "X", "Y", "Up", "Right", "Down", "Left",
)
POSE_TTL = 2.0
ACTIONS = {
    "map-start", "map-save", "map-toggle", "teach", "mark",
    "clear-waypoints", "start", "pause",
}


class CommandError(RuntimeError):
    pass


def button_masks(bindings):
    masks = {}
    for action, keys in bindings.items():
        if (action not in ACTIONS or not isinstance(keys, list) or len(keys) < 2
                or len(set(keys)) != len(keys) or any(key not in BUTTONS for key in keys)):
            raise ValueError("Invalid remote binding for " + action)
        mask = sum(1 << BUTTONS.index(key) for key in keys)
        if mask in masks:
            raise ValueError("Remote chords must be unique")
        masks[mask] = action
    return masks


class Navigator:
    def __init__(self, store, config):
        self.store = store
        self.mission = store.load()
        self.phase = "stop-unconfirmed" if store.motion.exists() else "idle"
        self.last_error = None
        self.battery = None
        self.pose = None
        self.pose_address = ""
        self.pose_name = ""
        self.pose_at = 0.0
        self.pose_sequence = 0
        self.results = deque(maxlen=32)
        self.result_sequence = 0
        self.pending_map = None
        self.speed = config["speed"]
        self.waypoint_timeout = config["waypoint_timeout"]
        self.remote_enabled = config["remote_enabled"]
        self.motion_enabled = config.get("motion_enabled") is True
        self.slam_ysn_configured = None
        self.bindings = button_masks(config["remote_bindings"])
        self.remote_keys = None
        self.remote_released = False
        self.remote_since = 0.0
        self.remote_seen_at = 0.0
        self.command_lock = asyncio.Lock()
        self.bridge = None
        self.manual = None
        self.clouds = {}
        self.field = None
        self.l2_nav = None
        self.cloud = None
        self.cloud_at = 0.0
        self.job = None
        self.targets = None
        self.goto_goal = None
        self.index = None
        self.in_flight = False
        self.localizing = False
        self.closing = False
        self.moving_allowed = asyncio.Event()
        self.manual_pause = None

    def set_phase(self, phase):
        self.phase = phase
        logging.info("state=%s", phase)

    async def recover(self):
        if self.phase == "stop-unconfirmed":
            try:
                await self.pause()
            except (DdsError, OSError) as error:
                logging.error("Startup pause could not be confirmed: %s", error)

    def goto_status(self):
        if self.goto_goal is None or not self.active or self.phase not in ("navigating", "paused"):
            return None
        path = [[p["x"], p["y"]] for p in self.targets[self.index - 1:]]
        return {**self.goto_goal, "path": path, "index": self.index}

    def status(self):
        return {
            "state": self.phase, "error": self.last_error,
            "map": self.mission["map"] if self.mission else None,
            "waypoints": len(self.targets) if self.targets is not None else len(self.mission["waypoints"]) if self.mission else 0,
            "waypoint_index": self.index,
            "goto": self.goto_status(),
            "pose": self.pose if time.monotonic() - self.pose_at <= POSE_TTL else None,
            "battery_percent": self.battery,
            "remote_enabled": self.remote_enabled,
            "motion_enabled": self.motion_enabled,
            "manual_enabled": bool(self.manual and self.manual.enabled),
            "manual_busy": bool(self.manual and self.manual.busy),
            "manual_fault": self.manual.fault if self.manual else None,
            "manual_error": getattr(self.manual, "last_error", None),
            "slam_ysn_configured": self.slam_ysn_configured,
            "remote_codes": [button for bit, button in enumerate(BUTTONS)
                             if (self.remote_keys or 0) & (1 << bit)],
            "remote_sample_age": (round(time.monotonic() - self.remote_seen_at, 2)
                                  if self.remote_seen_at else None),
        }

    def receive(self, event):
        kind = event.get("event")
        if kind == "sensor-pose" and self.field:
            self.field.sensor_pose(event)
            return
        if kind == "mapping-cloud":
            if self.field and self.field.capture and self.field.capture.source == "xt16":
                self.field.capture.registered(event)
            return
        if kind == "cloud":
            source = event.get("source", "xt16")
            now = time.monotonic()
            self.clouds[source] = (now, event)
            if source == "xt16":
                self.cloud = {**event, "xy_cm": event.get("xy_cm") or [p[:2] for p in event.get("xyz_cm", [])]}
                self.cloud_at = now
            if self.field:
                self.field.observe(source, event)
            return
        if kind == "remote":
            self.remote(event)
            return
        message = event.get("message")
        if not isinstance(message, dict):
            return
        if kind=="info" and self.field and event.get("origin")!="l2" and message.get("type")=="pos_info":
            self.field.slam_pose(message.get("data") or {},
                                 message.get("errorCode")==0 and isinstance(message.get("data"),dict),
                                 event.get("sample_mono"))
        if kind in ("info","result") and message.get("type") in ("pos_info","task_result") and self.field and not self.field.demo:
            l2_selected=bool(self.mission and self.mission.get("source")=="l2")
            if (event.get("origin")=="l2") != l2_selected:
                return
        data = message.get("data")
        if message.get("type") == "pos_info":
            if message.get("errorCode") != 0:
                self.pose_at = 0
                return
            if not isinstance(data, dict):
                return
            try:
                self.pose = pose(data.get("currentPose"))
            except (ValueError, OverflowError):
                return
            self.pose_address = str(data.get("address") or "")
            self.pose_name = str(data.get("pcdName") or "")
            self.pose_at = time.monotonic()
            self.pose_sequence += 1
        elif message.get("type") == "robot_data" and isinstance(data, dict):
            battery = data.get("batteryPower")
            if type(battery) in (float, int) and 0 <= battery <= 100:
                self.battery = battery
        elif kind == "result" and message.get("type") == "task_result" and isinstance(data, dict):
            self.result_sequence += 1
            self.results.append((self.result_sequence,
                                 data.get("is_arrived") is True and message.get("errorCode") == 0))

    def remote(self, message):
        previous = self.remote_keys
        previous_at = self.remote_seen_at
        self.remote_seen_at = time.monotonic()
        self.remote_keys = message["keys"]
        if self.closing:
            return
        sticks = max(abs(message[axis]) for axis in ("lx", "ly", "rx", "ry"))
        if sticks > 0.35 and self.manual and self.manual.worker and not self.manual.worker.stdin.is_closing():
            self.manual.worker.stdin.close()
        if (sticks > 0.35 and self.phase in ("localizing", "navigating")
                and (self.manual_pause is None or self.manual_pause.done())):
            self.manual_pause = asyncio.create_task(self.remote_command("pause"))
        if not self.remote_keys:
            self.remote_released = True
        if previous != self.remote_keys or self.remote_seen_at - previous_at > 0.5:
            self.remote_since = self.remote_seen_at
        action = self.bindings.get(self.remote_keys)
        hold_seconds = 0.0 if action == "pause" else 0.7
        if (self.remote_enabled and self.remote_released and action and sticks < 0.2
                and self.remote_seen_at - self.remote_since >= hold_seconds):
            self.remote_released = False
            asyncio.create_task(self.remote_command(action))

    async def remote_command(self, action):
        try:
            await self.command(action)
        except (CommandError, DdsError, OSError, ValueError) as error:
            self.last_error = str(error)
            logging.warning("remote %s: %s", action, error)

    def current_pose(self):
        if self.mission is None or time.monotonic() - self.pose_at > POSE_TTL:
            return None
        path = self.store.map_path(self.mission)
        if self.pose_address:
            return self.pose if Path(self.pose_address) == path else None
        if self.pose_name in (path.name, path.stem):
            return self.pose
        return None

    async def locate(self):
        if not self.mission:
            raise CommandError("Save a map first")
        home = self.mission["home"]
        path = self.store.map_path(self.mission)
        await self.bridge.call(1804, {**home, "address": str(path)})
        after = self.pose_sequence
        stable_since = None
        stable_samples = 0
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            await asyncio.sleep(0.1)
            if self.pose_sequence <= after:
                continue
            after = self.pose_sequence
            fix = self.current_pose()
            if (fix is None or distance(fix, home) > 0.6
                    or heading_error(fix, home) > math.radians(40)):
                stable_since = None
                stable_samples = 0
                continue
            stable_since = stable_since or time.monotonic()
            stable_samples += 1
            if stable_samples >= 3 and time.monotonic() - stable_since >= 0.35:
                return
        raise CommandError("No stable localization near the saved start pose")

    async def command(self, action):
        if action != "pause" and self.command_lock.locked():
            raise CommandError("An operation is already in progress")
        async with self.command_lock:
            if self.closing:
                raise CommandError("Service is stopping")
            if self.field and action != "pause":
                self.field.check_setup()
            if self.field and self.field.sport_lock.exists():
                raise CommandError("A sport action is pending operator acknowledgement")
            if self.manual and self.manual.busy:
                if action == "pause":
                    await self.manual.stop()
                    return self.status()
                raise CommandError("Release manual control before this operation")
            if self.field and self.field.recon.capture and action!="pause":
                raise CommandError("请先结束三维采集")
            if self.field and self.field.capture and self.field.capture.source=="l2" and action!="pause":
                raise CommandError("请先结束 L2 建图")
            if action == "map-toggle":
                action = "map-save" if self.phase == "mapping" else "map-start"
            if action == "pause":
                await self.pause()
            elif action == "start":
                await self.start()
            elif action == "map-save":
                await self.save_map()
            elif action in ("map-start", "teach", "mark", "clear-waypoints"):
                if self.active or self.phase in ("mapping", "stop-unconfirmed"):
                    raise CommandError("Finish or stop the current operation first")
                await self.commission(action)
            else:
                raise CommandError("Unknown action")
            return self.status()

    @property
    def active(self):
        return self.job is not None and not self.job.done()

    async def commission(self, action):
        uses_xt16 = action == "map-start" or (action=="teach" and self.mission and self.mission.get("source")!="l2")
        if uses_xt16 and self.slam_ysn_configured is False:
            raise CommandError("Go2 lidar_ysn is empty. Configure the Unitree-issued YSN and restart go2-nav.")
        if action == "map-start":
            try:
                await self.bridge.call(1801, {"slam_type": "indoor"})
            except DdsError as error:
                self.last_error = str(error)
                raise
            self.pending_map = self.store.allocate_map()
            self.set_phase("mapping")
            if self.field:
                self.field.begin_xt16()
        elif action == "teach":
            self.set_phase("teaching-localizing")
            try:
                await self.locate()
            except (CommandError, DdsError, ValueError) as error:
                self.last_error = str(error)
                self.set_phase("fault")
                raise
            self.set_phase("teaching")
        elif action == "clear-waypoints":
            if not self.mission:
                raise CommandError("Save a map first")
            mission = {**self.mission, "waypoints": []}
            self.store.commit(mission)
            self.mission = mission
        else:
            fix = self.current_pose()
            if self.phase != "teaching" or fix is None:
                raise CommandError("Enter teach mode and wait for a fresh pose")
            points = self.mission["waypoints"]
            previous = points[-1] if points else self.mission["home"]
            if distance(previous, fix) > 10:
                raise CommandError("Record an intermediate waypoint within 10 m")
            if len(points) >= 200:
                raise CommandError("The route already has 200 waypoints")
            mission = {**self.mission, "waypoints": [*points, fix.copy()]}
            self.store.commit(mission)
            self.mission = mission
            logging.info("saved waypoint %d", len(mission["waypoints"]))
        self.last_error = None

    async def save_map(self):
        if self.phase != "mapping":
            raise CommandError("Start mapping first")
        self.set_phase("saving-map")
        try:
            await self.bridge.call(1802, {"address": str(self.pending_map)})
            if self.field:
                self.field.archive(self.mission)
                await self.field.save_scan_rays(self.pending_map)
            self.mission = self.store.activate_map(self.pending_map)
        except (DdsError, ValueError, OSError) as error:
            self.last_error = str(error)
            self.set_phase("mapping")
            raise
        self.pending_map = None
        if self.field:
            self.field.end_capture()
        self.pose_at = 0
        self.last_error = None
        self.set_phase("idle")

    async def start(self):
        if not self.motion_enabled:
            raise CommandError("Motion is locked on this dock")
        if self.phase in ("mapping", "stop-unconfirmed"):
            raise CommandError("Finish mapping or confirm a pause before starting a route")
        if self.active:
            if self.phase != "paused":
                raise CommandError("A route is already active")
            if self.in_flight:
                fix = self.current_pose()
                if fix is None:
                    raise CommandError("Localization is stale. Use the remote to take over")
                if distance(fix, self.targets[self.index - 1]) > 10:
                    raise CommandError("Move within 10 m of the current waypoint before resuming")
                try:
                    self.store.set_motion(True)
                    await self.bridge.call(1202)
                except (DdsError, OSError) as error:
                    self.job.cancel()
                    await self.stop_after_error(error)
                    raise
            self.set_phase("localizing" if self.localizing else "navigating")
            self.moving_allowed.set()
            return
        if not self.mission or not self.mission["waypoints"]:
            raise CommandError("Save a map and at least one waypoint first")
        self.last_error = None
        self.localizing = True
        self.moving_allowed.set()
        self.set_phase("localizing")
        self.targets = list(self.mission["waypoints"])
        self.goto_goal = None
        self.job = asyncio.create_task(self.navigate(True))

    def start_goto(self, targets, requested_yaw=None):
        if (not self.motion_enabled or self.active or self.command_lock.locked() or self.closing
                or self.phase not in ("idle", "completed", "teaching", "fault")
                or self.store.motion.exists() or self.current_pose() is None
                or (self.manual and self.manual.busy) or self.field.sport_lock.exists()):
            raise CommandError("当前状态或运动锁不允许导航")
        self.targets = targets
        self.index = 1
        self.goto_goal = {"target": [targets[-1]["x"], targets[-1]["y"]]}
        if requested_yaw is not None:
            self.goto_goal["yaw"] = requested_yaw
        self.last_error = None
        self.localizing = False
        self.moving_allowed.set()
        self.set_phase("navigating")
        self.job = asyncio.create_task(self.navigate(False))

    async def pause(self):
        if not self.active and self.phase != "stop-unconfirmed":
            raise CommandError("No active route")
        self.moving_allowed.clear()
        try:
            if self.in_flight or self.phase == "stop-unconfirmed":
                await self.bridge.call(1201)
                self.store.set_motion(False)
        except (DdsError, OSError) as error:
            self.last_error = str(error)
            self.set_phase("stop-unconfirmed")
            if self.active:
                self.job.cancel()
            raise
        self.last_error = None
        self.set_phase("paused" if self.active else "idle")

    async def stop_after_error(self, error):
        self.moving_allowed.clear()
        self.last_error = str(error)
        if self.in_flight or self.store.motion.exists():
            try:
                await self.bridge.call(1201)
                self.store.set_motion(False)
            except (DdsError, OSError) as stop_error:
                self.last_error += "; pause failed: " + str(stop_error)
                self.set_phase("stop-unconfirmed")
                logging.error("%s", self.last_error)
                return
        self.set_phase("fault")
        logging.error("%s", self.last_error)

    async def navigate(self, localize=True):
        try:
            if localize:
                await self.locate()
            self.localizing = False
            for index, target in enumerate(self.targets):
                self.index = index + 1
                marker = await self.send_target(target)
                await self.wait_arrival(target, marker)
                self.in_flight = False
                self.store.set_motion(False)
            self.set_phase("completed")
        except (CommandError, DdsError, OSError, ValueError) as error:
            async with self.command_lock:
                await self.stop_after_error(error)
        finally:
            self.localizing = False
            self.index = None
            self.targets = None
            self.goto_goal = None
            if self.phase != "stop-unconfirmed":
                self.in_flight = False

    async def send_target(self, target):
        while True:
            await self.moving_allowed.wait()
            async with self.command_lock:
                if not self.moving_allowed.is_set():
                    continue
                fix = self.current_pose()
                if fix is None or distance(fix, target) > 10:
                    raise CommandError("Waypoint exceeds 10 m or localization is stale")
                self.set_phase("navigating")
                marker = self.result_sequence
                self.store.set_motion(True)
                self.in_flight = True
                await self.bridge.call(1102, {"targetPose": target, "mode": 1, "speed": self.speed})
                return marker

    async def wait_arrival(self, target, marker):
        remaining = self.waypoint_timeout
        arrived = False
        while remaining > 0:
            await self.moving_allowed.wait()
            before = time.monotonic()
            await asyncio.sleep(0.1)
            if not self.moving_allowed.is_set():
                continue
            remaining -= time.monotonic() - before
            fix = self.current_pose()
            if fix is None:
                raise CommandError("Localization was lost during navigation")
            for sequence, succeeded in self.results:
                if sequence > marker:
                    marker = sequence
                    if not succeeded:
                        raise CommandError("SLAM reported that it did not reach the waypoint")
                    arrived = True
            if arrived and distance(fix, target) <= 0.5:
                return
        raise CommandError("Timed out waiting for the waypoint arrival")

    async def close(self):
        self.closing = True
        if self.field and self.field.capture:
            self.field.end_capture()
        needs_pause = self.in_flight or self.store.motion.exists()
        if self.active:
            self.job.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.job
        if needs_pause or self.store.motion.exists():
            try:
                await asyncio.wait_for(self.bridge.call(1201), 3)
                self.store.set_motion(False)
            except (DdsError, OSError, asyncio.TimeoutError) as error:
                logging.error("Shutdown pause could not be confirmed: %s", error)

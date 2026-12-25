"""每个任务独立计数和授权。只有通过本地检查的能力才能进入执行阶段。"""
import base64
import json
import math
import os
import re
import secrets
import threading
import time
from collections import deque

from .config import write_private
from .link import LinkError
from .robot import Blocked, DoorBlocked, Interrupted, Reconsider
from .scene import new_id

MOVING = {"go_to", "walk", "gesture", "explore"}
WRITES = MOVING | {"set_avoidance", "start_scan", "finish_scan", "locate"}
PRIVATE = re.compile(r"(?i)(?:bearer\s+|sk-|(?:password|token|api[_-]?key|密码|令牌|密钥)\s*[:=：]\s*)[^\s,，]+")


def scrub(value, hidden):
    if isinstance(value, dict):
        return {k: scrub(v, hidden) for k, v in value.items()
                if k.lower() not in {"password", "token", "api_key", "authorization", "lease"}}
    if isinstance(value, (tuple, list)):
        return [scrub(v, hidden) for v in value]
    if isinstance(value, str):
        for secret in hidden:
            if secret:
                value = value.replace(secret, "【已隐藏】")
        return PRIVATE.sub("【已隐藏】", value)
    return value


class Events:
    def __init__(self, config):
        self.config = config
        self.hidden = [config["robot"].get("token")]
        self.changed = threading.Condition()
        self.queue = deque(maxlen=2000)
        self.latest_state = None
        self.seq = 0
        self.run = None
        self.images = {}

    def begin(self):
        with self.changed:
            self.run = self.config.runs / new_id()
            self.run.mkdir(mode=0o700, parents=True)

    def emit(self, kind, **data):
        with self.changed:
            self.seq += 1
            event = dict(seq=self.seq, t=time.time(), type=kind, **scrub(data, self.hidden))
            if self.run and kind != "state":
                line = json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n"
                fd = os.open(self.run / "events.jsonl", os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
                with os.fdopen(fd, "a") as f:
                    f.write(line)
            if kind == "state":
                self.latest_state = event
            else:
                self.queue.append(event)
            self.changed.notify_all()

    def clear(self):
        """页面上的记录清空。每次任务存在 runs 里的完整记录不动。"""
        with self.changed:
            self.queue.clear()
            self.emit("cleared")

    def since(self, seq, timeout=10):
        with self.changed:
            self.changed.wait_for(lambda: self.seq > seq, timeout)
            events = [event for event in self.queue if event["seq"] > seq]
            if self.latest_state and self.latest_state["seq"] > seq:
                events.append(self.latest_state)
                events.sort(key=lambda event: event["seq"])
            return events

    def photo(self, packet):
        return self.jpeg(base64.b64decode(packet["camera"]["jpeg"], validate=True))

    def jpeg(self, data):
        image = new_id()
        file = self.run / (image + ".jpg")
        write_private(file, data)
        self.images[image] = file
        return image


def given(schema, args):
    """可选参数留空（空文字、null、空清单）就是没填，模型常按“留空”的字面意思传空值。"""
    if not isinstance(args, dict):
        return args
    return {k: v for k, v in args.items() if k in schema["required"] or k not in schema["properties"]
            or not (v is None or v == [] or isinstance(v, str) and not v.strip())}


def validate(schema, args):
    fields = schema["properties"]
    if not isinstance(args, dict) or args.keys() - fields.keys() or set(schema["required"]) - args.keys():
        raise ValueError("参数缺失或包含未知字段，请按能力说明重新填写")
    for key, value in args.items():
        rule = fields[key]
        if rule["type"] == "array":
            if not isinstance(value, list) or not rule.get("minItems", 0) <= len(value) <= rule["maxItems"]:
                raise ValueError("清单的条数不对，请检查 " + key)
            for item in value:
                validate(dict(properties={key: rule["items"]}, required=[key]), {key: item})
        elif rule["type"] == "boolean":
            if type(value) is not bool:
                raise ValueError("需要布尔值，请检查 " + key)
        elif rule["type"] in ("number", "integer"):
            if (type(value) not in (int, float) or not -1e6 < value < 1e6
                    or value < rule.get("minimum", -1e6) or value > rule.get("maximum", 1e6)
                    or rule["type"] == "integer" and value != int(value)):
                raise ValueError("数值超出允许范围，请检查 " + key)
        elif (not isinstance(value, str) or not value.strip() or len(value) > rule.get("maxLength", 80)
              or ("enum" in rule and value not in rule["enum"])):
            raise ValueError("文字参数无效，请检查 " + key)


class Harness:
    def __init__(self, robot, config):
        self.robot, self.config, self.policy = robot, config, config["policy"]
        self.events = Events(config)
        self.condition = threading.Condition()
        self.pending = self.answer = None
        self.task_ok = False
        self.gesture_pending = False
        self.moves = 0
        self.distance = 0.
        self.stopping = 0
        self.stop_lock = threading.Condition()
        self.brake_at = 0.
        self.owner = threading.Lock()
        self.epoch = 0
        self.hazard = None
        self.stop_reason = None
        self.robot.on_disconnect = self.disconnect
        self.connection = self.link_generation()

    def link_generation(self):
        return getattr(getattr(self.robot, "link", None), "disconnects", 0)

    def connection_changed(self):
        return self.link_generation() != self.connection

    def begin(self, ticket=None):
        # 旧任务可能先于制动回包结束。此时新请求不能把停止信号清掉。
        with self.stop_lock:
            if self.stopping or (ticket is not None and ticket != self.epoch):
                return False
            self.robot.on_disconnect = self.disconnect
            self.connection = self.link_generation()
            self.hazard = self.stop_reason = None
            self.moves, self.distance, self.task_ok = 0, 0., False
            self.robot.recoveries.clear()
            self.robot.halt.clear()
        self.events.begin()
        return True

    @property
    def approval(self):
        with self.condition:
            if self.pending:
                return dict(self.pending, expires_in=max(0., self.deadline - time.monotonic()))

    def approve(self, ident, ok, scope):
        with self.condition:
            if (not self.pending or self.answer or ident != self.pending["id"] or time.monotonic() >= self.deadline
                    or type(ok) is not bool or scope not in ("task", "once")):
                return False
            self.answer = (ok, scope)
            self.condition.notify_all()
            return True

    def confirm(self, title, detail, target=None, path=None, force=False):
        self.robot.check_halt()
        # 真机只有 task 策略且本次主动勾选时才能复用授权。
        ask = self.policy["confirm"]
        if not force and (self.task_ok and ask == "task" or ask == "none" and self.robot.simulated):
            return
        with self.condition:
            self.answer = None
            self.deadline = time.monotonic() + self.policy["approval_timeout"]
            self.pending = dict(id=secrets.token_hex(8), title=title, detail=detail, target=target, path=path)
            self.events.emit("approval", **self.approval)
            self.condition.wait_for(lambda: self.answer or self.robot.halt.is_set(), self.policy["approval_timeout"])
            ok, scope = self.answer or (False, "once")
            by = "user" if self.answer else "timeout"
            if self.robot.halt.is_set():
                ok, by = False, "stop"
            ident = self.pending["id"]
            self.pending = self.answer = None
            self.events.emit("approval_done", id=ident, ok=ok, by=by)
            self.robot.check_halt()
            if not ok:
                raise Interrupted("确认超时，按拒绝处理" if by == "timeout" else "操作者拒绝了本次请求")
            if not force and scope == "task" and ask == "task":
                with self.stop_lock:
                    self.robot.check_halt()
                    self.task_ok = True

    def invalidate(self, reason, *, brake=False, ticket=None):
        with self.stop_lock:
            if ticket is not None and ticket != self.epoch:
                return None
            # 先关闭驱动发送入口，再发布新序号。唤醒等待者时线程可能立即切换。
            self.robot.halt.set()
            self.stop_reason = reason
            self.task_ok = False
            self.epoch += 1
            issued = self.epoch
            if brake:
                self.brake_at = time.monotonic()
                self.stopping += 1
        with self.condition:
            self.condition.notify_all()
        return issued

    def disconnect(self):
        self.invalidate("disconnected")

    def stop(self, ticket=None, reason="operator"):
        issued = self.invalidate(reason, brake=True, ticket=ticket)
        if issued is None:
            return None
        try:
            self.robot.pause()
            return issued
        finally:
            with self.stop_lock:
                self.stopping -= 1
                self.stop_lock.notify_all()

    def block(self, reason):
        self.hazard = reason
        self.task_ok = False

    def preflight(self, name):
        self.robot.check_halt()
        if name not in WRITES:
            return
        if not self.robot.simulated and self.connection_changed():
            self.disconnect()
            raise LinkError("控制通道中断，请重新下达指令")
        if name in MOVING and getattr(self.robot, "stop_failed", False) is True:
            raise LinkError("无法确认停稳，请用遥控器接管")
        status = self.robot.refresh()
        if not self.robot.online:
            raise LinkError("未连接，请检查驱动")
        if status["state"] == "stop-unconfirmed":
            raise LinkError("无法确认停稳，请用遥控器接管")
        if name in {"walk", "go_to", "explore", "start_scan"} and status.get("posture") != "sitting":
            from .native import NativeRobot
            if isinstance(self.robot, NativeRobot):
                self.robot.require_standing()
        if name == "finish_scan":
            if not self.robot.scanning or status["state"] != "mapping":
                raise ValueError("请先开始建图")
        elif status["state"] not in ("idle", "teaching", "completed") and not (
                name == "walk" and self.robot.scanning and status["state"] == "mapping"):
            raise ValueError("当前状态不允许执行，请先确认已停稳并结束其他任务")
        if name == "go_to" and not self.robot.located and status.get("posture") not in ("sitting", "lying"):
            raise ValueError("请先在当前地图定位")
        if name in MOVING and status.get("motion_enabled") is not True:
            raise ValueError("运动锁关闭，" + (status.get("motion_reason") or "请由操作者检查设置"))
        if name == "walk" and not status.get("manual_enabled"):
            raise ValueError("请先确认位姿和摇杆可用")
        if name == "gesture" and not status.get("sport_enabled"):
            raise ValueError("内置动作未启用，请检查驱动设置")
        if name in MOVING:
            battery = status.get("battery_percent")
            if type(battery) not in (int, float) or not math.isfinite(battery) or battery < self.policy["min_battery"]:
                raise ValueError("电量不足或未知，请检查电池")
            if self.moves >= self.policy["max_moves_per_task"]:
                raise ValueError("已达到本任务移动次数上限，请由人决定下一步")
        if self.gesture_pending or status.get("sport_pending"):
            raise ValueError("动作结束后请先由人确认站稳，再解除动作占用")
        if status.get("manual_busy") or status.get("control") not in ("mine", "free"):
            raise ValueError("操控权或动作被占用，请等待操作者释放")
        self.robot.check_halt()

    def authorize(self, name, distance=0., **details):
        if not 0 <= distance <= self.policy["max_path_m"] - self.distance:
            raise ValueError("路径超过本任务剩余的距离预算，请由人决定下一步")
        self.confirm(**details)
        self.preflight(name)
        self.moves += 1
        self.distance += distance

    def invoke(self, skills, name, args):
        call = secrets.token_hex(6)
        start = time.monotonic()
        spec = skills.tools.get(name) if isinstance(name, str) else None
        locked = False
        seen = None
        result = {}
        try:
            try:
                if not spec:
                    raise ValueError("未知能力，请查看可用能力列表")
                args = given(spec["input_schema"], args)
                validate(spec["input_schema"], args)
                skills.validate(name, args)
            except ValueError:
                self.events.emit("tool_start", call=call, name=name, title="检查能力参数", args={})
                raise
            self.events.emit("tool_start", call=call, name=name, title=spec["description"], args=args)
            if name == "stop":
                self.stop()
                result = {"summary": "已请求停止"}
            else:
                locked = self.owner.acquire(False)
                if not locked:
                    raise ValueError("另一项能力正在执行，请稍后再试")
                self.preflight(name)
                if self.hazard and not self.robot.simulated and name in MOVING:
                    raise Reconsider("已停障，请检查通道后重新下达指令并确认。")
                if name in {"walk", "go_to", "explore", "start_scan"} and self.robot.status.get("posture") in ("lying", "sitting"):
                    skills.stand_before_motion(name)
                    self.preflight(name)
                skills.call = call
                skills.seen = []
                result = getattr(skills, name)(**args)
                self.robot.check_halt()
            result.setdefault("ok", True)
        except (ValueError, LinkError, TimeoutError, ConnectionError) as exc:
            result = dict(ok=False, summary=str(exc) or "设备超时，请检查连接",
                          interrupted=isinstance(exc, Interrupted) or self.robot.halt.is_set())
            # 两种驱动均以 LinkError 报告断线和一般业务错误，不能把路径不可达也当成断线。
            reason = str(exc)
            from .native.robot import AvoidOff, NotStanding, Unsupported
            if isinstance(exc, NotStanding):
                result.update(needs_user=True, stop_reason="posture")
            if isinstance(exc, Unsupported):
                result.update(needs_user=True, unsupported=True)
            if isinstance(exc, AvoidOff):
                result.update(needs_user=True, narrow=dict(x=exc.x, y=exc.y, width=exc.width),
                              summary="前方通道宽 %.2f 米，原厂避障已关。要打开后再走吗？" % exc.width)
            if isinstance(exc, Blocked) and getattr(exc, "narrow", False):
                self.block("narrow_obstacle")
            elif isinstance(exc, Reconsider) and not self.hazard:
                self.block("visual_obstacle")
            elif isinstance(exc, (Blocked, DoorBlocked)) and not self.robot.simulated:
                self.block("obstacle")
            if isinstance(exc, DoorBlocked):
                result.update(needs_user=True, blocked_door=True)
            if (isinstance(exc, ConnectionError) or
                    isinstance(exc, LinkError) and (not self.robot.online or any(s in reason for s in (
                        "连接中断", "失去连接", "连接断开", "控制通道中断", "未连接", "没有及时回应", "断线")))):
                result["disconnected"] = True
            if (self.robot.status.get("state") == "stop-unconfirmed" or
                    (name in MOVING and isinstance(exc, TimeoutError)) or
                    any(s in reason for s in ("无法确认停", "不能确认停", "不能确认狗已停稳", "没有停稳",
                                              "未确认停稳", "核对停稳状态", "核对停车状态", "仍在走"))):
                result["stop_unconfirmed"] = True
        except Exception as exc:
            result = dict(ok=False, summary="能力执行失败（%s），请检查本机服务" % type(exc).__name__)
        finally:
            if locked:
                try:
                    if name in ("go_to", "explore") and skills.call == call:
                        seen = list(skills.seen)
                    if name in MOVING and (skills.call == call or result.get("disconnected")
                                           or result.get("stop_unconfirmed")):
                        skills.save_stop_pose(result, start)
                except OSError:
                    self.events.emit("error", text="停下位置写入失败，重启后请按已知地点定位。")
                finally:
                    self.owner.release()
        if seen is not None:
            result["seen"] = seen
        detail = {}
        if not result["ok"] and (name in MOVING or result.get("stop_reason") == "posture"):
            reason = result.get("stop_reason")
            if result.get("disconnected"):
                reason = "disconnected"
            elif result.get("stop_unconfirmed"):
                reason = "stop_unconfirmed"
            elif result.get("interrupted"):
                reason = self.stop_reason or "operator"
            elif self.hazard:
                reason = self.hazard
            if reason:
                self.task_ok = False
                detail["stop_reason"] = reason
                result.update(detail, needs_user=True)
                if reason == "disconnected":
                    result["summary"] = "连接中断，旧授权已取消。请用遥控器核对停稳，重连后重新下达指令。"
        if name == "go_to" and result.get("proof"):
            detail["proof"] = result["proof"]
        if name == "reconstruct" and result["ok"]:
            # 单独写入事件，不把逐批物体编号表重复塞给模型。记录发布时的版本，
            # 防止验收读取 /state 时下一批建图已经开始。
            if result.get("reused"):
                detail["reused"] = True
            else:
                data = skills.scene.data
                meta = data.get("recon") or {}
                detail["reconstruction"] = dict(
                    scene=data["id"], generation=data.get("generation"), total=len(skills.scene.frames),
                    frames=meta.get("frames"), objects={o["id"]: o["label"] for o in data["objects"]},
                    method=meta.get("method"), device=meta.get("device"), mesh=bool(meta.get("mesh")),
                    fallback=bool(meta.get("fallback")))
        self.events.emit("tool_end", call=call, ok=result["ok"], summary=result["summary"],
                         ms=round(1000 * (time.monotonic() - start)), images=result.get("images", []), **detail)
        return result

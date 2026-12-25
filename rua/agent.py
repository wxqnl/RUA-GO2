"""同一时刻只接受一个任务。工具的结果按模型原协议成组追加。"""
import json
import threading
import time
import uuid
import re

from . import controls, dispatch, conversation
from .link import LinkError

from .harness import MOVING
from .llm import Claude, ModelError, OpenAICompatible
from .robot import Interrupted
from .skills import available_tools, unsupported_direction

WORK = {"explore", "go_to", "reconstruct"}          # 做过这些，任务就该用 finish_task 核对收尾
NUDGE = ("【系统】你还没有用 finish_task 收尾。用户要的事已经做完，就调用 finish_task；没做完，现在就调用下一步的能力；"
         "确实做不到或必须由用户决定，就再说明一次原因。")


class Agent:
    steps = 40                              # 一个任务最多想多少轮
    def __init__(self, skills, model):
        self.skills, self.model = skills, model
        self.harness, self.events = skills.harness, skills.events
        self.lock = threading.Lock()
        self.history = []
        self.grounded = False
        self.read_only = True
        self.thread = None
        self.stopped_history = None
        self.pending_trip = None
        self.pending_choices = None

    def status(self):
        return dict(ready=not self.model.error, busy=self.lock.locked(), provider=self.model.provider,
                    model=self.model.name, error=self.model.error)

    def submit(self, text, selection=None, *, ticket=None):
        ticket = self.harness.epoch if ticket is None else ticket
        if not selection and controls.STOP.fullmatch(text.strip()):
            self.harness.stop()
            self.events.emit("note", text="已请求停止")
            return True
        if ticket != self.harness.epoch or (not self.harness.robot.simulated and self.lock.locked()):
            return False
        if not selection and self.lock.locked():
            cmd = controls.one(text)
            if cmd and cmd[0] == "set_light":
                try:
                    result = self.skills.set_light(**cmd[1])
                    self.events.emit("note", text=result["summary"])
                except (ValueError, LinkError, TimeoutError) as exc:
                    self.events.emit("error", text=str(exc))
                return True
            stop_first = re.fullmatch(r"(?:请)?(?:先)?停下(?:来)?[，,]?(?:再|然后)?(.+)", text.strip())
            if stop_first and (cmd := controls.one(stop_first[1])) and cmd[0] == "gesture":
                ticket = self.harness.stop(ticket)
                if ticket is None:
                    return False
                self.thread.join(5.)
                if self.lock.locked():
                    raise ValueError("正在等待停稳，未执行动作")
                text = stop_first[1]
            else:
                return self.skills.change_destination(text, ticket)
        if (self.model.error and not controls.one(text)) or not self.lock.acquire(False):
            return False
        try:
            if selection is not None:
                scene = self.skills.saved().data
                if (selection.get("scene"), selection.get("revision")) != (scene["id"], scene["revision"]):
                    raise ValueError("地图已变，请重新选择")
                if selection.get("map", scene["map"]) != scene["map"]:
                    raise ValueError("地图已扩建，请重新选择")
                key = selection.get("id")
                if not isinstance(key, str) or not key:
                    raise ValueError("缺少目标编号")
                if selection.get("kind") not in ("room", "object", "place"):
                    raise ValueError("请选择物体、房间或地点")
                group = {"room": "rooms", "object": "objects", "place": "places"}[selection["kind"]]
                entries = scene.get(group, [])
                if group == "objects":
                    entries = entries + scene.get("pending", [])
                item = next((o for o in entries if o["id"] == key or key in o.get("aliases", ())), None)
                if not item:
                    raise ValueError("目标已变，请重新选择")
                if item.get("invalid"):
                    raise ValueError("编号对应的物体标签无效，请重新选择")
                key = item["id"]
                selection = dict(selection, id=key)
                text = "地图导航到%s（%s）" % (item.get("label") or item.get("name") or key, key)
            stopped = self.harness.robot.halt.is_set()
            if not self.harness.begin(ticket):
                self.lock.release()
                return False
            if stopped:
                self.pending_trip = None
                self.pending_choices = None
                self.stopped_history, self.history = self.history, []
                self.skills.forget()
            if self.stopped_history and not selection and re.fullmatch(r"(?:请)?(?:继续|接着)(?:之前|刚才|上次)?(?:的任务|走|导航)?[！。!]?", text):
                self.history, self.stopped_history = self.stopped_history, None
            self.skills.begin("" if selection else text)
            self.thread = threading.Thread(target=self.run, args=(text, selection), daemon=True, name="rua-agent")
            self.thread.start()
        except Exception:
            self.lock.release()
            raise
        return True

    def forget(self):
        """开始新对话。地图、重建和物体都不受影响。"""
        self.history.clear()
        self.stopped_history = None
        self.pending_trip = None
        self.pending_choices = None
        self.skills.forget()
        self.events.clear()

    def think(self, tools, *, current=False, thinking=None):
        """等模型想好。按了停止就不等了：它说到一半的话作废，用户马上可以接着下指令。"""
        found, done, halted = [], threading.Event(), self.harness.robot.halt
        run = self.events.run

        def record(**metadata):
            # 操作者停止后模型仍可能返回，此时不能再重问或写进下一次任务。
            with self.events.changed:
                if halted.is_set() or self.events.run != run:
                    raise Interrupted("操作者已停止任务")
                self.events.emit("decision", **metadata)

        preview = self.skills.preview
        draft = threading.Event()

        def stream(kind, data):
            if halted.is_set() or self.events.run != run:
                raise Interrupted("操作者已停止任务")
            if kind == "route" and self.harness.robot.simulated:
                preview.start(self.skills, data)
            elif kind == "text" and not self.read_only:
                draft.set()
                self.events.emit("draft", text=data)

        def note(message):
            if not halted.is_set() and self.events.run == run:
                self.events.emit("note", text=message)
        note.stream, note.thinking = stream, thinking

        def ask():
            try:
                callbacks = (record,) if isinstance(self.model, (OpenAICompatible, Claude)) else ()
                history = [dict(role="user", content=self.skills.request)] if current else list(self.history)
                found.append(self.model.turn(history, tools, note, *callbacks))
            except BaseException as error:
                found.append(error)
            done.set()
        threading.Thread(target=ask, daemon=True, name="rua-think").start()
        try:
            while not done.wait(.1):
                self.harness.robot.check_halt()
        finally:
            if draft.is_set():
                self.events.emit("draft_end")
        if isinstance(found[0], BaseException):
            raise found[0]
        return found[0]

    def local_step(self, name, args):
        """快捷入口也写入同一套协议。调用和结果配对后再一次追加。"""
        result = self.step(name, args)
        if not isinstance(self.model, (Claude, OpenAICompatible)):
            return result
        ident = "call_" + uuid.uuid4().hex
        if isinstance(self.model, Claude):
            message = dict(role="assistant", content=[dict(type="tool_use", id=ident, name=name, input=args)])
        else:
            fn = dict(name=name, arguments=json.dumps(args, ensure_ascii=False))
            message = dict(role="assistant", content=None, tool_calls=[dict(type="function", id=ident, function=fn)])
        self.history.extend([message, *self.model.results([(ident, result)], self.events.images)])
        return result

    def navigate(self, key, *, respond=True, intermediate=False):
        """只接受地图里的固定编号。每段运动都走正常能力校验与授权。"""
        s = self.skills
        kind, item = s.pick(key)
        name = s.attempts.device or item.get("label") or item.get("name") or key
        def call(tool, **args):
            return self.local_step(tool, args)
        weak = kind == "object" and not s.direct(item)
        plan = (["从远处核对"] if weak else []) + ["到达" + name, "确认停稳"]
        result = call("plan", steps=plan, done=0)
        if result["ok"] and weak:
            result = call("go_to", target=key, purpose="view")
            if result["ok"] and not result.get("verified"):
                result.update(ok=False, summary="已在远处停稳，照片未能核对%s（%s），没有继续靠近。" % (name, key))
        if result["ok"]:
            result = call("go_to", target=key, purpose="arrive")
        if s.redirected:
            key,name = s.redirected["key"],s.redirected["name"]
            self.history.append(dict(role="user",content=s.redirected["text"]))
        if result["ok"]:
            report = "已到达%s（%s）并停稳。" % (name, key)
            if intermediate and not s.redirected:
                # 途中各站仍要核实定位、停稳、距离、朝向和照片，不能提前发出结案工具。
                s.robot.check_halt()
                if s.arrived != key:
                    return dict(ok=False, summary="未核实到达%s。" % name)
                check = s.finish_task(report, key)
                s.robot.check_halt()
                result = dict(check, ok=check.get("ok", True))
            else:
                result = call("finish_task", target=key, report=report)
        message = result.get("report", result["summary"])
        if respond:
            self.reply(message, result["ok"] or result.get("needs_user"))
        return dict(result, summary=message)

    def check_devices(self, keys):
        """用户只指定了设备类型。只有停稳、拍到照片但类型没对上才换候选。"""
        s = self.skills
        version, epoch = s.version(), self.harness.epoch
        device = s.expected(s.pick(keys[0])[1])
        checked = []
        for key in keys:
            s.robot.check_halt()
            if (version != s.version() or epoch != self.harness.epoch or not s.on_map()
                    or s.robot.status.get("map_revision") != version[2]):
                return dict(ok=False, exhausted=True, summary="地图或任务已变化，停止核对候选。")
            s.attempts.pinned = key
            s.attempts.device = device
            try:
                result = self.navigate(key, respond=False)
            finally:
                s.attempts.device = None
            if not result.get("view_miss") or not result.get("stopped") or dispatch.terminal(result):
                return result
            checked.append(key)
        return dict(ok=False, exhausted=True, summary="已在远处看过%s，照片里没能确认是%s，已停下，没有靠近。"
                    % ("、".join(checked), device))

    def inspect(self, images, question, schema, tokens):
        """短意图判读同样计入前台模型耗时。"""
        start,run = time.monotonic(), self.events.run
        try:
            return self.model.inspect(images,question,schema,tokens)
        finally:
            with self.events.changed:
                if self.events.run == run:
                    self.events.emit("intent",ms=round(1000*(time.monotonic()-start)))

    def step(self, name, args):
        """补齐缺少的观察步骤，所有实际调用仍由 Harness 校验、授权和记账。"""
        s = self.skills
        if not isinstance(args, dict) or not isinstance(name, str):
            return self.harness.invoke(s, name, args)
        if (name in ("go_to","explore","walk") and not s.attempts.pinned
                and isinstance(self.model,(OpenAICompatible, Claude))):
            if s.motion_requested is None:
                s.motion_requested = controls.motion_intent(self, s.request)
                self.harness.robot.check_halt()
            if not s.motion_requested:
                if name == "go_to" and s.scene and not dispatch.NEGATE.search(s.request):
                    indicated = conversation.mentioned(s)
                    rows = dispatch.choices(s.scene, indicated) if indicated else []
                    if len(rows) == 1:
                        return dict(ok=False, exhausted=True, needs_user=True,
                                    summary=self.trip_question(rows[0], False))
                return dict(ok=False, exhausted=True, incomplete=True, summary="未确认本轮有移动要求，已保持原位。")
        if (name in controls.ACTUATORS and (name,args) not in (controls.sequence(s.request) or ())
                and isinstance(self.model, (OpenAICompatible, Claude))):
            self.harness.robot.check_halt()
            if name == "set_avoidance" and set(args) == {"on"} and type(args["on"]) is bool:
                requested = controls.avoidance_request(self, s.request)
                if requested is not args["on"]:
                    if requested is True:
                        args["on"] = True
                    else:
                        return dict(ok=False,summary="未核对清楚避障开关方向，已保持原状。")
            if s.attempts.pinned or not controls.check_intent(self, s.request, name, args):
                return dict(ok=False, no_request=True, summary="没有确认你现在要我执行该操作，已保持原状。")
            if (controls.sensitive(name, args) and not s.permissions
                    and (name, args.get("action")) not in s.performed):
                s.permissions.append((name, args))
            self.harness.robot.check_halt()
        item = key = None
        if name in ("go_to", "finish_task") and s.scene:
            target = args.get("target")
            if not target and name == "go_to" and isinstance(args.get("spot"), str):
                try:
                    target = s.station(args["spot"]).get("target")
                except ValueError:
                    pass
            if isinstance(target, str):
                try:
                    kind, row = s.pick(target)
                except ValueError:
                    pass
                else:
                    key = row["id"]
                    if kind == "object":
                        item = row
        if reason := s.attempts.problem(name, args, key):
            if s.attempts.pinned and s.attempts.reason:
                # 纠错模型可能建议换一个标点。对人解释原目标为什么没到。
                return dict(s.incomplete(s.attempts.reason, s.attempts.pinned),
                            needs_user=True, exhausted=True)
            return dict(ok=False, needs_user=True, exhausted=True, summary=reason)
        if name == "finish_task" and s.attempts.pinned and s.arrived != s.attempts.pinned:
            args = dict(args, completed=False, report=s.attempts.reason or "指定的目标还没有通过到达核对。")
        if (name == "go_to" and item and key not in s.verified and not s.direct(item)
                and args.get("purpose", "arrive") == "arrive" and set(args) <= {"target","purpose"}):
            from .skills import observation_only
            if observation_only(s.request):
                return dict(ok=False,summary="只要求观察，未走近。")
            view = self.step("go_to", dict(target=key, purpose="view"))
            if not view["ok"] or not view.get("verified"):
                return view
        result = self.harness.invoke(s, name, args)
        if name == "go_to" and item and args.get("purpose") == "view" and result["ok"] and not result.get("verified"):
            result.update(ok=False, view_miss=True, summary="已经停稳，照片未能核对 %s。%s" % (key, result["summary"]))
        s.attempts.record(name, args, key, result)
        if name == "go_to" and key in s.attempts.blocked:
            result.update(s.incomplete("两次尝试都未能到达 %s，已停止重试。%s" % (key, result["summary"]), key),
                          needs_user=True, exhausted=True)
        return result

    def correct(self, key, result):
        """失败现场只交给模型判断，不允许绕过安全限制或改去另一个目标。"""
        s = self.skills
        if (dispatch.terminal(result) or result.get("exhausted") or result.get("incomplete") or self.harness.robot.halt.is_set()
                or not isinstance(self.model, (OpenAICompatible, Claude))):
            self.reply(result["summary"], False)
            return False
        s.attempts.pinned = key
        s.attempts.reason = result["summary"]
        photos = list(result.get("images", ()))
        if not photos:
            try:
                photos.append(self.events.photo(s.robot.photo()))
            except (LinkError, ValueError, TimeoutError, KeyError):
                pass
        self.harness.robot.check_halt()
        area = self.local_step("view_map", {})
        photos.extend(area.get("images", [])[:1])
        text = ("【系统】已按地图规划并尝试去 %s，未完成。原因：%s。"
                "只能核对同一目标，先按现场照片与地图判断是否有安全的其他站位。"
                "不要重复失败的操作，不能改去别处或宣称已经到达。无可行办法就解释原因并只问一个问题。"
                % (key, result["summary"]))
        content = [dict(type="text", text=text)]
        content.extend(self.model.image(self.events.images[k]) for k in photos if k in self.events.images)
        self.history.append(dict(role="user", content=content))
        self.events.emit("note", text="正在根据现场照片和地图重新判断。")
        return True

    def reply(self, message, ok=True):
        self.history.append({"role": "assistant", "content": message})
        self.events.emit("say" if ok else "error", text=message)

    def trip_question(self, row, observe):
        name = row.get("label") or row.get("name") or row["id"]
        self.pending_trip = self.skills.version(), row["id"], observe, self.skills.request
        return "要我去%s（%s）%s吗？" % (name, row["id"], "拍照查看" if observe else "")

    def confirm_route(self, route):
        """顺序、动作和目标都明确才走连贯路线，有条件或遗漏则正常决策。"""
        s = self.skills
        version = s.version()
        question = ("只提取用户这句话中要求机器狗现在依次前往的目的地原名，保留原顺序和房间修饰。"
                    "省略主语的祈使句是给狗的指令。去掉方位词和助词。"
                    "转述、否定、条件句、提问或包含移动以外的动作时返回空列表。用户原话 %s"
                    % json.dumps(s.request, ensure_ascii=False))
        schema = conversation.schema(目的地列表=dict(type="array",items=conversation.field()))
        verdict = self.inspect([], question, schema, 128)
        s.robot.check_halt()
        order = verdict.get("目的地列表")
        if not isinstance(order,list) or len(order) != len(route) or s.version() != version:
            return False
        for word, row in zip(order, route):
            if not isinstance(word,str) or not word or word not in s.request:
                return False
            # 模型可能保留方位词，沿用同一单目标语法做等价核验。
            match = dispatch.GO.fullmatch("去" + word)
            name = match[1] if match else word
            if name not in (row.get("name"), row.get("label"), row["id"]) and dispatch.choices(s.scene,name) != [row]:
                return False
        return True

    def ask_trip(self, row, observe):
        self.reply(self.trip_question(row, observe))

    def ask_which(self, rows, observe=False):
        options = [(o["id"], o.get("label") or o.get("name")) for o in rows[:3]]
        self.pending_choices = self.skills.version(), self.harness.epoch, options, observe, self.skills.request
        self.reply(dispatch.ask(rows, self.skills.scene.data))

    def after_arrival(self, result, observe, question, notice):
        message = result["summary"] + notice
        if observe:
            photo = self.local_step("look", {})
            if not photo["ok"]:
                return self.reply(message + "没有取到现场照片。" + photo["summary"], False)
            self.harness.robot.check_halt()
            try:
                message += conversation.describe(self.model, question, self.events.images[photo["images"][0]])
            except (ModelError, ValueError, KeyError, TimeoutError):
                message += "已拍下现场照片，这次没能辨认画面。"
            self.harness.robot.check_halt()
        return self.reply(message)

    def equipment(self, plan):
        completed = []
        def describe(cmd):
            name,args = cmd
            if name == "go_to":
                target = args["target"]
                try:
                    item = self.skills.pick(target)[1]
                except ValueError:
                    return target
                return item.get("label") or item.get("name") or target
            return controls.GESTURES.get(args.get("action")) or {
                "set_light":"调节灯光", "set_avoidance":"切换避障", "robot_status":"查询状态"}.get(name,name)
        for step, (name,args) in enumerate(plan, 1):
            self.harness.robot.check_halt()
            if name == "go_to":
                try:
                    self.skills.saved()
                    rows, notice = dispatch.select(self.skills, dispatch.choices(self.skills.scene, args["target"]))
                    if len(rows) > 1:
                        return self.ask_which(rows)
                    if not rows:
                        raise ValueError("没有找到指定的地点或物体，请核对目标。")
                    key = rows[0]["id"]
                    result = self.navigate(key, respond=False, intermediate=step < len(plan))
                    if result["ok"] and notice:
                        result["summary"] += notice
                except (ValueError, LinkError, TimeoutError) as exc:
                    result = dict(ok=False, summary=str(exc))
            else:
                result = self.local_step(name, dict(args))
            if not result["ok"]:
                if not completed and result.get("no_request"):
                    return self.reply(controls.without_action(self, self.skills.request)[1])
                reason = result["summary"] if len(plan) == 1 else "第 %d 步停止，%s" % (step, result["summary"])
                if len(plan) > 1:
                    reason += "。尚未完成：" + "、".join(map(describe, plan[step-1:]))
                return self.reply("。".join(completed + [reason]), False)
            completed.append(result["summary"].rstrip("。"))
            if self.skills.redirected:
                break
        self.reply("。".join(completed) + "。")

    def run(self, text, selection=None):
        try:
            self.grounded = False
            notice = ""
            pending, self.pending_trip = self.pending_trip, None
            choices, self.pending_choices = self.pending_choices, None
            observe, question = False, text
            self.events.emit("user", text=text)
            self.history.append({"role": "user", "content": text})
            s = self.skills
            key = None
            devices = ()
            if selection:
                if self.skills.pick(selection["id"])[0] != selection["kind"]:
                    self.events.emit("error", text="地图目标有歧义，请重新选择")
                    return
                key = selection["id"]
            elif reason := unsupported_direction(text):
                # 不交给模型改成另一种运动，替代方案须由用户另行提出。
                return self.reply(reason)
            elif controls.NOT_OPEN.search(text):
                return self.reply("这个动作没有开放，未执行。")
            elif (plan := controls.sequence(text)) and all(
                    name != "go_to" or (s.scene and dispatch.choices(s.scene, args["target"]))
                    for name,args in plan):
                s.motion_requested = any(name == "go_to" for name,_ in plan)
                return self.equipment(plan)
            elif s.scene and not s.recorder:
                if answer := dispatch.count(s.scene.data, text):
                    return self.reply(answer)
                if info := re.fullmatch(r"([ou]\d+)\s*是什么(?:东西)?[？?。]?", text.strip(), re.I):
                    rows = dispatch.choices(s.scene, info[1])
                    if len(rows) != 1:
                        return self.reply("地图上没有这个编号。")
                    item = rows[0]
                    return self.reply("%s 标为%s%s。" % (info[1], item["label"],
                                      "" if dispatch.confirmed(item) else "，还待核实"))
                if isinstance(self.model, (OpenAICompatible, Claude)) and (order := dispatch.ordered_steps(s,text,self)):
                    plan, reason = order
                    if not plan:
                        return self.reply(reason, False)
                    # 只读原话核对是否为当前移动请求，不能采用模型删去中间站的计划。
                    stated = dispatch.itinerary(s, text)
                    if not (self.confirm_route(stated) if stated else controls.motion_intent(self, text)):
                        return self.reply("未确认这是当前出发请求，尚未执行这段行程。", False)
                    s.motion_requested = True
                    return self.equipment(plan)
                if (isinstance(self.model, (OpenAICompatible, Claude)) and s.robot.located
                        and (route := dispatch.itinerary(s, text)) and self.confirm_route(route)):
                    s.motion_requested = True
                    return self.equipment([("go_to", {"target": row["id"]}) for row in route])
                try:
                    answer = dispatch.answer_choice(s, text, choices)
                    numbered = None if answer else dispatch.numbered(s.scene, text)
                except ValueError as exc:
                    return self.reply(str(exc))
                if answer:
                    row, observe, question = answer
                    rows = [row]
                elif numbered:
                    rows = [numbered]
                else:
                    rows, notice, devices = dispatch.select_trip(s, dispatch.resolve(s.scene, text))
                if not rows and pending and conversation.accept(text):
                    version, key, observe, question = pending
                    if s.version() != version:
                        return self.reply("地图已更新，请重新指定目标。")
                    rows = [s.pick(key)[1]]
                elif not rows and isinstance(self.model, OpenAICompatible) and self.model.details:
                    mentioned = conversation.mentioned(s)
                    intent = conversation.classify(self, text)
                    s.robot.check_halt()
                    kind = intent.get("kind")
                    if (mentioned and intent.get("observe") and kind == "自己或他人叙述"
                            and intent.get("destination") and conversation.single(self, text)):
                        kind = "实地查看"
                    if mentioned and text.lstrip().startswith("我") and conversation.self_report(self, text):
                        kind = "自己或他人叙述"
                    if kind == "闲聊" or mentioned and kind == "自己或他人叙述":
                        return self.reply(conversation.chat(self, text))
                    if kind == "禁止移动":
                        s.motion_requested = False
                        if conversation.status_query(self, text):
                            return self.equipment([("robot_status", {})])
                        if mentioned and not intent.get("destination"):
                            return self.reply("好的，我会留在原地。")
                    if kind == "未指定节目的表演请求" and conversation.unspecified(self, text):
                        return self.reply("想看我跳舞、作揖，还是比心？")
                    if kind == "操作外物" and "避障" not in text and "灯" not in text:
                        return self.reply("我没有机械手，不能操作或搬动物品。")
                    if kind in ("只问或原地看", "禁止移动","闲聊","自己或他人叙述"):
                        s.motion_requested = False
                    if (mentioned and kind not in ("禁止移动","闲聊","自己或他人叙述","操作外物")
                            and intent.get("first") != "其他" and not dispatch.NEGATE.search(text)
                            and conversation.detail(self, text)):
                        kind = "实地查看"
                        intent["destination"] = mentioned
                    if (kind == "其他任务" and intent.get("request") and intent.get("destination")
                            and intent.get("first") != "其他" and conversation.single(self, text)):
                        kind = "实地查看" if intent.get("observe") else "单目标导航"
                    if (kind in ("单目标导航", "实地查看", "不确定是否前往") and intent.get("first") != "其他"):
                        rows, notice, devices = dispatch.select_trip(s, conversation.resolve(s, intent, self))
                        observe = kind == "实地查看"
                        if len(rows) == 1 and kind == "不确定是否前往" and not conversation.single(self, text):
                            return self.ask_trip(rows[0], observe)
                        if len(rows) == 1 and dispatch.NEGATE.search(text) and not conversation.single(self, text):
                            return self.ask_trip(rows[0], observe)
                        if not rows and kind == "不确定是否前往":
                            return self.reply("你想让我过去吗？请告诉我要去的地点。")
                if len(rows) > 1:
                    return self.ask_which(rows, observe)
                if (answer or numbered) and not (s.robot.located and s.on_map()
                        and s.robot.status.get("map_revision") == s.scene.data["revision"]):
                    return self.reply("目前还没有在这张地图上定位。请先定位，再指定目标。")
                if rows and (s.robot.located or s.robot.status.get("posture") in ("sitting","lying")):
                    key = rows[0]["id"]
            if key:
                s.attempts.pinned = key
                result = self.check_devices(devices) if devices else self.navigate(key, respond=False)
                if result["ok"]:
                    return self.after_arrival(result, observe and not s.redirected, question, "" if s.redirected else notice)
                if not self.correct(s.attempts.pinned or key, result):
                    return
            failures, nudged = int(bool(key)), 0
            worked = answered = False
            wait_reason = None
            retried = False
            retry_tools = None
            prepared = None
            self.read_only = True
            guarded = isinstance(self.model, (OpenAICompatible, Claude))
            for _ in range(self.steps):
                self.harness.robot.check_halt()
                tools = [] if wait_reason else available_tools(self.skills.recorder is not None, self.skills.tools)
                simple = not dispatch.COMPOUND.search(text) and len(text) <= 36
                if prepared is not None:
                    turn, prepared = prepared, None
                elif retry_tools is not None:
                    turn = self.think(retry_tools, current=True, thinking=False)
                    retry_tools = None
                else:
                    turn = self.think(tools, thinking=True if failures or s.attempts.reason else (False if simple else None))
                if turn["stop"] in ("refusal", "max_tokens", "length", "content_filter"):
                    # 不完整的一轮不留在历史里，否则没有结果的工具调用会让后面的请求全部被拒
                    reason = {"refusal": "模型拒绝回答", "content_filter": "模型回答被内容过滤"}
                    self.events.emit("error", text=reason.get(turn["stop"], "模型回答太长被截断") + "，未执行本轮指令")
                    return
                self.harness.robot.check_halt()
                if wait_reason:
                    # 需要人协助时只允许解释，不能再催它继续移动或补交 finish_task。
                    if turn["calls"] or not turn.get("text") or not self.grounded:
                        self.events.emit("say", text=wait_reason)
                    else:
                        self.history.append(turn["message"])
                        self.events.emit("say", text=turn["text"])
                    return
                names = {c["name"] for c in turn["calls"] if isinstance(c["name"], str)}
                # 计划和结案都不是执行凭证。即使读过状态，也不说明本轮有动作。
                if guarded and self.read_only and (not turn["calls"] or turn["calls"][0]["name"] == "finish_task"):
                    if not self.grounded:
                        missing = s.next_room()
                        if missing or s.unfinished():
                            report = missing.partition("先调用")[0] if missing else ""
                            return self.reply(report + (s.partial_report() or "要继续探索吗？"))
                        if key or failures:
                            return self.reply(s.attempts.reason or "本次操作未成功。", False)
                    if not failures and not key:
                        if retried and not self.grounded:
                            return self.reply("这次没有执行任何动作。")
                        kind, answer = controls.without_action(self, text)
                        self.harness.robot.check_halt()
                        if kind in ("转述","询问能力","保持不动","闲聊","操作外物"):
                            return self.reply(answer)
                        if kind == "设备指令" or not self.grounded:
                            if retried or kind not in ("设备指令", "其他任务"):
                                return self.reply("这次没有执行任何动作。")
                            retried = True
                            retry_tools = ([v for v in tools if v["name"] in controls.ACTUATORS | {"go_to","robot_status"}]
                                           if kind == "设备指令" else tools)
                            continue
                if (_ == 0 and not key and (("go_to" in names) != bool(names.intersection(controls.ACTUATORS)))
                        and ("go_to" in names or not simple or "完" in text)
                        and not s.recorder and isinstance(self.model, (OpenAICompatible, Claude))):
                    # 通用模型有时只返回路程，出发前独立核对有没有漏掉出发前或到达后的动作。
                    equipment = self.think([v for k,v in s.tools.items() if k in
                                            controls.ACTUATORS | {"go_to", "robot_status"}], current=True)
                    sequence = equipment["calls"]
                    kinds = {c["name"] for c in sequence}
                    if ("go_to" in kinds and kinds & controls.ACTUATORS and
                            not dispatch.NEGATE.search(text) and
                            not equipment["stop"] in ("length","max_tokens","refusal","content_filter")):
                        turn, names = equipment, kinds
                if (names & controls.ACTUATORS and names <= controls.ACTUATORS | {"go_to","robot_status"}
                        and not s.attempts.pinned and all(isinstance(c["args"], dict) and
                        (c["name"] != "go_to" or isinstance(c["args"].get("target"), str)
                         and c["args"].keys() <= {"target","purpose"} and c["args"].get("purpose","arrive") == "arrive")
                        for c in turn["calls"])):
                    return self.equipment([(c["name"],c["args"]) for c in turn["calls"]])
                if "plan" not in names and names.intersection(MOVING) and not s.steps:
                    steps = [str(c["name"]) + " " + str(c["args"].get("target") or c["args"].get("action") or "")
                             for c in turn["calls"] if isinstance(c.get("args"),dict) and isinstance(c["name"],str)]
                    if steps:
                        s.plan(steps, 0)
                self.history.append(turn["message"])
                ending = any(call["name"] == "finish_task" for call in turn["calls"])
                partial = self.skills.unfinished()
                missing = self.skills.next_room()
                if not turn["calls"] and s.attempts.pinned and s.arrived != s.attempts.pinned:
                    return self.reply(s.incomplete(s.attempts.reason or "请核对位置。",s.attempts.pinned)["summary"], False)
                if turn.get("text") and (not guarded or self.grounded and not turn["calls"]) and not (partial or missing or s.attempts.pinned):
                    self.events.emit("note" if ending or not turn["calls"] and worked and not answered and nudged < 2 else "say",
                                     text=turn["text"])
                if not turn["calls"]:
                    if not worked or answered or nudged >= 2:
                        if partial or missing:
                            report = missing.partition("先调用")[0] if missing else ""
                            self.events.emit("say", text=report + (self.skills.partial_report() or "要继续探索吗？"))
                        return
                    nudged, answered = nudged + 1, True
                    self.history.append({"role": "user", "content": NUDGE})
                    continue
                answered = False
                failure = report = None
                results = []
                for call in turn["calls"]:
                    name = call["name"]
                    if wait_reason:
                        result = dict(ok=False, summary="需要由人决定，本步未执行")
                    elif report:
                        result = dict(ok=False, summary="任务已经核对完成，本步未执行")
                    elif failure is not None or self.harness.robot.halt.is_set():
                        result = dict(ok=False, summary="前一步未通过或任务已停止，本步未执行")
                    elif name == "finish_task" and guarded and not self.grounded:
                        result = dict(ok=False, summary="还没有成功执行任何操作。")
                    else:
                        forecast = None
                        if (s.robot.simulated and name == "go_to" and not worked and len(turn["calls"]) == 1 and s.scene
                                and isinstance(self.model, OpenAICompatible) and self.model.details and not key
                                and dispatch.ORDER.search(text) and not dispatch.NEGATE.search(text)
                                and isinstance(call["args"],dict) and isinstance(call["args"].get("target"),str)
                                and call["args"].get("purpose","arrive") == "arrive"):
                            try:
                                expected = s.pick(call["args"]["target"])[1]["id"]
                            except ValueError:
                                pass
                            else:
                                forecast = dispatch.Forecast(self, tools, call, expected)
                        result = self.step(name, call["args"])
                        if result["ok"] and name not in ("plan", "finish_task"):
                            self.grounded = True
                            self.read_only &= name in {"get_state","robot_status","view_map","find_object","look"}
                        if name == "go_to" and s.redirected:
                            if result["ok"]:
                                result = self.step("finish_task", dict(target=s.redirected["key"],
                                                   report="已改道到达%s并停稳。" % s.redirected["name"]))
                            report = result.get("report", result["summary"])
                        if (name == "go_to" and result["ok"] and s.arrived and not ending and
                                not s.redirected and
                                call["args"].get("purpose","arrive") == "arrive" and self.model.provider != "script"):
                            checked = self.step("finish_task", dict(target=s.arrived, report="已到达并停稳。"))
                            if not checked["ok"]:
                                result = checked
                            elif forecast:
                                prepared = forecast.take(s)
                                self.events.emit("forecast", applied=bool(prepared), target=s.arrived)
                            elif call is turn["calls"][-1] and not s.permissions:
                                report = checked["report"]
                        if result.get("exhausted") or result.get("incomplete"):
                            report = result["summary"]
                        if not result["ok"] and (name in controls.ACTUATORS or result.get("unsupported") or result.get("narrow")):
                            report = result["summary"]
                        if result.get("needs_user"):
                            wait_reason = result["summary"]
                            if result.get("blocked_door") or result.get("stop_reason"):
                                report = wait_reason
                    # 一轮里因前一步失败而跳过的调用不重复计数。
                    if failure is None:
                        if result["ok"]:
                            plan = self.skills.steps
                            if name in WORK and plan and plan["done"] < len(plan["steps"]):
                                result["plan"] = ("计划还记着做完 %d / %d 步。有步骤做完了，就用 plan 把 done 改对，"
                                                  "可以和下一步的能力同一轮调用。" % (plan["done"], len(plan["steps"])))
                            worked |= name in WORK
                            failures = 0
                            if name == "finish_task":
                                report = result["report"]
                        else:
                            failure = result
                            failures += 1
                    results.append((call["id"], result))
                try:
                    messages = self.model.results(results, self.events.images)
                except Exception:
                    self.history.pop()        # 照片等结果打包失败时，整轮撤下，避免遗留无结果的工具调用
                    raise
                self.history.extend(messages)
                if s.redirected:
                    self.history.append(dict(role="user", content=s.redirected["text"]))
                if report:
                    self.events.emit("error" if failure and (failure.get("incomplete") or failure.get("stop_reason")) else "say", text=report)
                    return
                if failure and (failure.get("interrupted") or failure.get("disconnected")
                                or failure.get("stop_unconfirmed")):
                    self.events.emit("error", text=failure["summary"])
                    return
                if failures >= 5:
                    self.events.emit("error", text="连续五次执行失败，已结束任务。最后一次原因是" + failure["summary"])
                    return
            self.events.emit("error", text="已达任务步数上限，请确认下一步")
        except Interrupted as exc:
            self.events.emit("note", text=str(exc))
        except ModelError as exc:
            self.events.emit("error", text=str(exc))
        except Exception as exc:
            self.events.emit("error", text="任务中止（%s），请检查模型和本机服务" % type(exc).__name__)
        finally:
            try:
                self.events.emit("done")
            finally:
                self.lock.release()

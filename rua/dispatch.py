"""解析明确的单目标指令。只用当前地图的名字和编号，不从模糊描述猜目的地。"""
import json
import math
import re
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

from . import controls, target
from .link import LinkError

PLANNER = ThreadPoolExecutor(2, thread_name_prefix="rua-plan")
NEGATE = re.compile(r"不要|不许|不准|别(?:再|去|到|走|动|前进|转|开|关|跳|做|坐|趴)|禁止|不用|不想|不去|(?<!能)不能|不必|先不|不允许|(?<!可)不可以")
COMPOUND = re.compile(r"先|再|接着|然后|之后|前先|之前|以后|顺便|并且|如果|的话|接下来|直到|接下去|[，,、?？；;]|吗|能否|看看|观察|经过|刚才|原来")
ORDER = re.compile(r"再|然后|之后|完|接着|顺便|接下来|依次|最后")
GO = re.compile(r"(?:(?:请你?|帮我|麻烦你?|你|带我|领我|给我|现在|直接|让它|改为|改|转而|换成))*"
                r"(?:去到|走到|前往|去|到|靠近|回到|回|过去|导航到)(.{1,40}?)(?:的?旁边|跟前|边上|那边|附近|那里|那儿)?(?:吧|去)?[。！!]*$")
IMMUTABLE = {"stop_reason","stop_unconfirmed","interrupted","disconnected","blocked_door","unsupported","narrow"}
LABEL_ID = re.compile(r"(.+?)(?:[（(]([ou]\d+)[）)]|([ou]\d+))", re.I)
ID_LABEL = re.compile(r"([ou]\d+)([^\d].*)", re.I)


def labelled(phrase):
    """编号须独立完整，允许紧跟名称或写在名称前。"""
    if m := LABEL_ID.fullmatch(phrase):
        return m[1].strip(), m[2] or m[3]
    if m := ID_LABEL.fullmatch(phrase):
        return m[2].strip(), m[1]


def confirmed(o):
    return not o.get("invalid") and not o.get("pending") and o.get("confirmed", True) and not target.ID.fullmatch(o["label"])


def matches(label, phrase):
    """限定局部解析的词边界，不吞掉修饰语。"""
    if phrase == label:
        return True
    if (phrase == "电脑" or target.MONITOR.fullmatch(phrase) or target.LAPTOP.fullmatch(phrase)
            or any(phrase in group for group in target.SYNONYMS)):
        return target.compatible(label, phrase)
    return False


def choices(scene, phrase, focus=None):
    data = scene.data
    phrase = phrase.strip()
    items = data.get("objects", [])
    rooms = data.get("rooms", [])
    if target.ID.fullmatch(phrase):
        return [o for o in target.lookup(data, phrase) if o in items or o in data.get("pending", [])]
    places = [o for o in rooms + data.get("places", []) if phrase in (o["id"], o.get("name"))]
    for room in sorted(rooms, key=lambda r: -len(r.get("name") or "")):
        prefix = next((k for k in (room.get("name"), room["id"]) if k and phrase.startswith(k+"的")), None)
        if prefix:
            phrase = phrase[len(prefix)+1:]
            focus = room["id"]
            break
    if not phrase:
        return places
    pool = [o for o in items if not focus or focus == o.get("room")]
    if pair := labelled(phrase):
        name, ident = pair
        return [o for o in target.lookup(data, ident) if (not focus or focus == o.get("room"))
                and matches(o["label"], name)]
    if not places and (target.LAPTOP.fullmatch(phrase) or target.MONITOR.fullmatch(phrase.removeprefix("电脑"))):
        # 同一份索引也包含待核实的标点和原始识别记录。保留类型证据的排序。
        ranked = target.lookup(data, phrase, focus)
        # 已有可信的具体设备时，普通电脑和待核实记录不制造新的歧义。
        known = [o for o in ranked if target.reliable(o) and target.compatible(o["label"], phrase)]
        return known or ranked
    exact = [o for o in pool if confirmed(o) and
             any(matches(v, phrase) for v in target.labels(o))]
    # 一条具体类别证据也高于上位词匹配。但不能拿显示器代替笔记本。
    if target.category(phrase) in ("笔记本电脑", "显示器"):
        exact = [o for o in exact if target.category(o["label"]) in ("电脑", target.category(phrase))]
    return places + exact


def resolve(scene, text):
    text = re.sub(r"(?<=旁边)看看[。！!]*$", "", text)
    if not scene or not scene.floor or COMPOUND.search(text) or NEGATE.search(text):
        return []
    m = GO.fullmatch(re.sub(r"\s+", "", text))
    if not m:
        return []
    return choices(scene, m[1])


def numbered(scene, text):
    """识别单目标指令。编号与名称冲突时禁止模型改挑同名的另一件。"""
    text = re.sub(r"\s+", "", text)
    if not scene.floor or COMPOUND.search(text) or NEGATE.search(text):
        return
    command = GO.fullmatch(text)
    phrase = command[1] if command else text.rstrip("！。!")
    if not labelled(phrase) and not (command and target.ID.fullmatch(phrase)):
        return
    rows = choices(scene, phrase)
    if len(rows) != 1:
        raise ValueError("名称和编号无法对应到一个地图目标，请核对要去的物体名称和编号。")
    return rows[0]


def answer_choice(s, text, pending):
    """只能选刚才列给人的那几项，使用当时的顺序、当前的地图和定位。"""
    word = re.sub(r"\s+", "", text).rstrip("。！!")
    ordinal = re.fullmatch(r"第([一二三123])(?:个|台|张|把|件|处)?", word)
    relative = re.fullmatch(r"(?:离我|离你)?最?([近远])的(?:那个|那台|那张|那把)?", word)
    if not (target.ID.fullmatch(word) or ordinal or relative):
        return
    if not pending:
        raise ValueError("没有正在选择的目标。请说要去哪里。")
    version, epoch, options, observe, question = pending
    if s.harness.epoch != epoch or s.version() != version:
        raise ValueError("地图已更新，请重新指定目标。")
    rows = []
    for key, title in options:
        row = s.pick(key)[1]
        if row["id"] != key or (row.get("label") or row.get("name")) != title:
            raise ValueError("候选目标已变化，请重新指定。")
        rows.append(row)
    if ordinal:
        index = int(ordinal[1])-1 if ordinal[1].isdigit() else "一二三".index(ordinal[1])
        rows = rows[index:index+1]
    elif relative:
        r = s.robot
        pose = r.pose
        if not (r.located and pose and s.on_map() and r.status.get("map_revision") == version[2]
                and all(o.get("x") is not None and o.get("y") is not None for o in rows)):
            raise ValueError("当前无法可靠判断远近，请指定编号。")
        gaps = [math.dist(pose[:2], (o["x"], o["y"])) for o in rows]
        best = (min if relative[1] == "近" else max)(gaps)
        rows = [o for o, gap in zip(rows, gaps) if abs(gap-best) < .01]
    else:
        rows = [o for o in rows if o["id"].lower() == word.lower()]
    if len(rows) != 1:
        raise ValueError("没有选中唯一的候选目标，请重新指定名称和编号。")
    return rows[0], observe, question


def itinerary(s, text):
    """给模型核对的候选行程。整句必须能拆成多条明确的单目标导航。"""
    if NEGATE.search(text) or not ORDER.search(text):
        return
    parts = controls.parts(text)
    if not 2 <= len(parts) <= s.policy["max_moves_per_task"]:
        return
    route = []
    for part in parts:
        rows = resolve(s.scene, controls.clean(part))
        if len(rows) != 1:
            return
        row = rows[0]
        if row.get("label") and not confirmed(row):
            return
        route.append(row)
    return route


def ordered_steps(s, text, model):
    """保留原话的每一段和重复目的地。未能核实的段不能从计划中消失。"""
    if NEGATE.search(text) or not s.scene or not s.robot.located:
        return
    parts = controls.parts(text.replace("、", "，"))
    if len(parts) < 2:
        return
    legs = [GO.fullmatch(controls.clean(part)) for part in parts]
    if sum(bool(m) for m in legs) < 2:
        return
    from . import conversation
    plan = []
    for part, leg in zip(parts, legs):
        cmd = controls.one(part)
        if cmd:
            plan.append(cmd)
            continue
        phrase = leg[1] if leg else part.strip()
        rows = choices(s.scene, phrase)
        if not rows and leg and not COMPOUND.search(phrase):
            rows = conversation.resolve(s, {"destination":phrase}, model)
            s.robot.check_halt()
        if not rows and len(parts) == 2 and not plan:
            # 首站就无法落到地图上，保留原先的整句工具决策，不从第二站起步。
            return
        if not rows or not leg and not any(legs[:len(plan)]):
            return [], "还没能确认第 %d 步“%s”，整段行程未执行。请明确这一步。" % (len(plan)+1, part)
        plan.append(("go_to", {"target":rows[0]["id"] if len(rows)==1 else phrase}))
    return plan, ""


def select_trip(s, rows):
    """具体设备按识别证据核对。点名编号、地图点击和反问答案不走候选切换。"""
    if rows and not re.search(r"[ou]\d+", s.request, re.I) and (
            target.LAPTOP.search(s.request) or target.MONITOR.search(s.request)):
        device = s.expected(rows[0])
        if all(target.category(o.get("label", "")) in (device, "电脑") for o in rows):
            if not s.direct(rows[0]):
                keys = tuple(dict.fromkeys(o["id"] for o in rows))[:2]
                return rows[:1], "", keys
            # 多台已确认的同类设备仍按房间筛选，必要时请人选择。
            rows = [o for o in rows if s.direct(o)]
    selected, note = select(s, rows)
    return selected, note, ()


def select(s, rows):
    """只在已确认的同类物体之间选。不能凭上张地图的位姿决定距离。"""
    if len(rows) < 2 or not all(o.get("label") for o in rows):
        return rows, ""
    rows = [o for o in rows if confirmed(o)]
    if len(rows) < 2 or not (s.robot.located and s.robot.pose and s.on_map()
                            and s.robot.status.get("map_revision") == s.scene.data["revision"]):
        return rows, ""
    here = s.standing_in()
    local = [o for o in rows if here and o.get("room") == here]
    if not here:
        return rows, ""
    if not local:
        return [min(rows, key=lambda o: math.dist(s.robot.pose[:2], (o["x"], o["y"])))], ""
    if len(local) > 1:
        nearby = [o for o in local if s.direct(o) and s.beside(o, s.robot.pose)]
        if len(nearby) != 1:
            return local, ""
        s.stationary_only = True
        local = nearby
    other = [o for o in rows if o.get("room") and o["room"] != here]
    note = ""
    if len(other) == 1:
        area = next((r.get("name") for r in s.scene.data.get("rooms", []) if r["id"] == other[0]["room"]), None)
        note = "另外，%s还有一%s%s。" % (area or "另一个房间",
                "台" if target.category(other[0]["label"]) in ("电脑","笔记本电脑","显示器") else "个", other[0]["label"])
    elif other:
        note = "其他房间还有 %d 个同类物体。" % len(other)
    return local, note


def ask(items, data):
    names = {r["id"]:r.get("name") or r["id"] for r in data.get("rooms", [])}
    def title(o):
        return "%s%s（%s）" % (names.get(o.get("room"), ""), o.get("label") or o.get("name") or "", o["id"])
    return "要去哪个？" + "、".join(map(title, items[:3])) + ("等" if len(items)>3 else "") + "。"


def count(data, text):
    if m := re.fullmatch(r"([^去走，,？?]{1,20}?)有几([台把个张盆件])[？?。]?", text.strip()):
        text = "有几" + m[2] + m[1]
    m = re.fullmatch(r"(?:请问|帮我数数|数一下)?(.*?)(?:有多少|有几|一共几|多少|几)([台把个张盆件])?([^有去走，]{1,10})",
                     re.sub(r"[？?。！!，,\s]", "", text))
    if not m:
        return
    prefix, unit, word = m.groups()
    area = prefix.removesuffix("一共").removesuffix("总共").removesuffix("里面").removesuffix("里")
    room = next((r for r in data.get("rooms", []) if area in (r["id"], r.get("name"))), None) if area else None
    if area and not room:
        return
    aliases = data.get("aliases", {})
    rows = {aliases.get(o["id"],o["id"]):o for o in data.get("pending", []) + data["objects"]
            if not o.get("invalid") and not target.ID.fullmatch(o["label"]) and o["id"] not in aliases
            and (not room or o.get("room") == room["id"])
            and (word in ("东西","物体","物品") or target.compatible(o["label"], word)
                 or o["label"] == "电脑" and any(target.compatible(v, word) for v in target.labels(o)))}
    n = sum(map(confirmed, rows.values()))
    return "%s已确认 %d %s%s，还有 %d %s待核实。" % (area, n, unit or "个", word, len(rows)-n, unit or "个")


def terminal(result):
    return any(result.get(k) for k in IMMUTABLE)


class Attempts:
    """不把 a1、a2、坐标或同一实物的旧编号当成不同目标。"""
    def __init__(self):
        self.failed = {}
        self.causes = {}
        self.blocked = set()
        self.pinned = None
        self.device = None
        self.reason = None

    def signature(self, name, args):
        return name, json.dumps(args, ensure_ascii=False, sort_keys=True)

    def problem(self, name, args, key):
        if self.pinned and name in {"walk","explore","start_scan"}:
            return "不能绕过目标核对自行改用其他移动方式。"
        if name == "go_to" and self.pinned and key != self.pinned:
            return "不能更换用户指定的目标，需要先询问用户。"
        if self.failed.get(self.signature(name,args), 0) >= 2 or (key and key in self.blocked):
            return "同一目标已两次失败，停止重试。" + (self.reason or "")

    def record(self, name, args, key, result):
        sig = self.signature(name,args)
        if result["ok"]:
            self.failed.pop(sig, None)
            return
        self.reason = str(result["summary"])
        self.failed[sig] = self.failed.get(sig, 0) + 1
        if name != "go_to" or not key:
            return
        cause = next((reason for reason,pattern in (
            ("视角","核对|认不出|看不到|未看到|没看|看不清"), ("站位","站位|空地|看得见|目标周围"),
            ("通行","挡|障碍|停滞|路径|过不去|不可达|太窄"), ("定位","定位|位姿|地图版本"))
            if re.search(pattern,self.reason)), re.sub(r"[a-z]?\d+(?:\.\d+)?", "#",self.reason))
        self.causes[key,cause] = self.causes.get((key,cause),0) + 1
        if self.causes[key,cause] >= 2 or self.failed[sig] >= 2:
            self.blocked.add(key)


class Preview:
    """流式工具参数到齐后在只读地图上试算。运动时仍由驱动用实时障碍再规划。"""
    def __init__(self):
        self.job = None

    def start(self, s, args):
        if not (self.job is None and isinstance(args,dict) and args.keys() <= {"target","purpose"}
                and isinstance(args.get("target"),str) and args.get("purpose","arrive") in ("arrive","view")
                and s.robot.explores and s.scene and s.robot.located and not s.recorder):
            return
        def estimate():
            before, pose, version = time.monotonic(), s.robot.pose, s.version()
            choices, _, _ = s.destinations(args["target"], None, None, None, args.get("purpose","arrive"))
            for x,y,_ in islice(choices, 2):
                try:
                    return before, pose, version, (x,y), s.robot.plan(x,y)
                except (LinkError, ValueError):
                    continue
        self.job = PLANNER.submit(estimate)

    def get(self, s, x, y):
        job, self.job = self.job, None
        if job and job.done():
            try:
                t, pose, version, point, route = job.result()
                if (time.monotonic()-t < .5 and point == (x,y) and version == s.version()
                        and math.dist(pose[:2],s.robot.pose[:2]) < .02):
                    return route
            except Exception:
                pass  # 试算没有任何执行权限，失败后用正常规划。


class Forecast:
    """预测线程只看发出时已有的对话，绝不调用能力或写入历史。"""
    def __init__(self, agent, tools, call, key):
        self.result = None
        self.key = key
        self.version = agent.skills.version()
        self.run = agent.events.run
        self.epoch = agent.harness.epoch
        model = agent.model
        history = list(agent.history) + model.results([(call["id"],dict(ok=True,summary="假定本段已通过到达核对"))],{})
        history.append(dict(role="user",content="【系统】预想这一步成功后的下一步。只返回原话中还没执行的下一处目的地的 go_to，"
                            "或者下一步只读查询。需要实际观察结果、没有后续步骤或不确定就不要调用工具。"))
        def predict():
            def note(_):
                pass
            def record(**meta):
                with agent.events.changed:
                    if agent.events.run == self.run and not agent.harness.robot.halt.is_set():
                        agent.events.emit("decision",forecast=True,**meta)
            note.thinking = False
            try:
                self.result = model.turn(history,tools,note,record)
            except (ValueError, OSError, KeyError, TypeError):
                pass
        threading.Thread(target=predict,name="rua-next",daemon=True).start()

    def take(self,s):
        turn = self.result
        if (not s.robot.simulated or self.epoch != s.harness.epoch or
                not turn or turn.get("stop") != "tool_calls" or len(turn["calls"]) != 1 or
                not s.scene or self.version != s.version() or s.events.run != self.run or not s.on_map()
                or s.robot.status.get("map_revision") != self.version[2] or s.attempts.reason
                or s.arrived != self.key or s.redirected or s.robot.halt.is_set() or not s.robot.located):
            return
        call = turn["calls"][0]
        if call["name"] in ("get_state","view_map","find_object","look"):
            return turn
        if call["name"] != "go_to" or not isinstance(call.get("args"),dict):
            return
        args = call["args"]
        key = args.get("target")
        if not isinstance(key,str) or args.keys()-{"target","purpose"}:
            return
        rows = choices(s.scene,key)
        if len(rows)!=1 or rows[0]["id"] == self.key:
            return
        # 仅提到目标不能授权去那里，例如“再看看书架”或“有人就去书架”。
        # 前一步已核对，下一步也必须与原话中紧接着的移动要求完全相符。
        parts = controls.parts(s.request)
        if (len(parts) != 2 or NEGATE.search(s.request)
                or resolve(s.scene, controls.clean(parts[1])) != rows):
            return
        return dict(turn, text="")

"""供模型提议的原子能力。执行前由本机核验并取得授权。"""
import base64
import contextlib
import copy
import json
import math
import re
import threading
import time

from . import controls, dispatch, mapview
from . import target as targets
from .config import write_private
from .explore import DISTANCE_LIMIT, LEAST, SURVEY_LIMIT, Explorer, mark
from .floor import FREE, UNKNOWN
from .geometry import Camera, bearing, wrap
from .link import LinkError
from .llm import ModelError
from .native import NativeRobot, route
from .recorder import Recorder
from .robot import Blocked, Reconsider
from .scene import Scene
from .space import CELL, Rooms
from .watch import REVIEW, Watch, context, small

TEXT = {"type": "string", "maxLength": 64}
NUMBER = {"type": "number"}
MAP_ONLY = "用户只在询问覆盖情况，直接按地图回答。不要移动、补拍或重新建图。"
FIND_NEXT = "物体坐标不能作为站位。已确认目标可用 go_to 填编号直接到旁边，待核实目标先在远处看。"
MAP_NEXT = ("要看物体正面或挑观察位置，先 find_object 看局部图，再选 a 编号。"
            "补拍指定站位时直接调用 explore，例如 spots=[\"s1\"]，它会自动导航拍照并存图，不要用 walk。只问情况时直接回答。")
VIEW_NEXT = ("第一张为%s周围的地图。要去这里，下一步必须先 go_to，target 填物体编号，purpose 必须填 view，"
             "必须从图中选一个 a 编号填入 spot。核对前禁止 arrive。")
VERIFIED_NEXT = ("只在远处拍照核对成功，还没到旁边。要去旁边或带人过去，下一步必须对同一物体调用 go_to，"
                 "purpose=arrive，去掉 spot。只要求看清时才可直接汇报。")
OBSERVED = "已经到达观察站位并核对了照片。用户只要求看清，请留在这里，用 finish_task 汇报所见，只填 report，不填 target，不要再靠近。"
RETRY_NEXT = "可再用一次 go_to，填同一 target 和 purpose=view，不填 spot 自动换角度，不能靠近"
FAILED_NEXT = "两次都未核对，狗已经停稳。本轮不要调用任何能力（包括 stop），直接用一句话告诉用户原因，等待人决定。"
MIN_PASSAGE = .55   # 与直穿窄口的两侧安全间距一致，向上取到厘米级的保守值
OBJECT_REACH = 1.3


def door_info(door):
    width = door.get("width")
    return dict(id=door["id"], rooms=door["rooms"], width_m=width, narrow=width is not None and width < MIN_PASSAGE)

# 用户的话里要有“r2 命名为 A”“走廊那间是 A”这类说明。“A 房间里有什么”“是不是 A”都不算。
NAMING = re.compile(r"命名|改名|改成|改为|取名|起名|叫|记作|记为|记成|标成|标为"
                    r"|(?<![A-Za-z0-9])[rR]\d+|(?<!不)是(?!不是|否|什么|哪|啥|谁)")
HERE = re.compile(r"(?:这里|这儿|这间房间?|当前房间)(?:就是|是|叫做?|记为)\s*[“\"]?([^，。！？；,.\s”\"]+)")


def coverage_question(text):
    return (bool(re.search(r"死角|盲区|没[有能]?看[到见过]|没拍|覆盖|漏拍|看全|拍全", text))
            and bool(re.search(r"吗|？|\?|有没|哪|是否|还[有缺]|多少|怎么", text))
            and not re.search(r"去|补拍|补扫|走到|转向|移动|探索|建图|导航|重拍|靠近", text))


def approach_request(text):
    return ("靠近" in text or any(word in text for word in ("去", "到", "走", "来")) and
            any(word in text for word in ("旁边", "边上", "跟前")))


def needs_arrival(text, target):
    return bool(target or approach_request(text) or re.search(r"(带|领)我(去|到)", text))


def observation_only(text):
    return (not needs_arrival(text, None) and
            bool(re.search(r"选.{0,8}(位|点)|挑.{0,8}(位|点)|看清|正面", text)))


def unsupported_direction(text):
    """只据本轮原话否决。退回某个地点仍可导航，向后转仍可原地转身。"""
    text = re.sub(r"\s+", "", text)
    distance = r"[零一二两三四五六七八九十半几\d.]+(?:厘米|公分|米|步|cm|m)"
    if re.search(r"[往向朝]后(?!转|门|台)|(?<!然)后退|倒退|倒着|倒走|倒车|退步"
                 rf"|(?:退(?:回[来去]?|开|后)?|(?<!摔)倒)(?:{distance}|一?[点下]|[\d.]+(?![\d.号])|[吧，。！？,!?]|$)", text):
        return "我不会倒着走，可以先转身再往前走，要这样做吗？"
    if re.search(r"横移|横着走|侧移|侧步|平移|[左右](?:边|侧)?(?:慢慢|稍微)?(?:走(?!廊)|挪|移|迈|跨)"
                 rf"|[往向朝][左右](?:边|侧)?{distance}", text):
        return "我不会横着走，可以先转向再往前走，要这样做吗？"


def check_walk_direction(text, args):
    text = re.sub(r"\s+", "", text)
    sides = set(re.findall(r"(?<=[往向朝转])[左右]|[左右](?=转)", text))
    if "meters" in args and (sides or re.search(r"[往向朝]后转|转身|掉头|退回|回到刚才", text)):
        if not re.search(r"前进|[往向朝]前|直走", text):
            raise ValueError("没有要求向前走，不能用前进代替转向或返回。")
    if "degrees" in args and sides:
        if sides != ({"左"} if args["degrees"] > 0 else {"右"}):
            raise ValueError("转向与原话不符或有多个方向，未执行。请单独说明向左还是向右转。")


def walks_alone(text):
    """话里是要狗自己走，没有提到谁带着它。"""
    return bool(re.search(r"自己|自主|探索|都走|走一[遍圈]|转一?圈|逛", text)) and not re.search(r"带|牵|跟着|遥控|领", text)


def choosing_view(text):
    return needs_arrival(text, None) or observation_only(text)


def choice(*values):
    return {"type": "string", "enum": list(values)}


def tool(name, description, required=(), /, **fields):
    return dict(name=name, description=description, input_schema=dict(type="object", properties=fields,
                required=list(required), additionalProperties=False))


CLASSIC_TOOLS = {t["name"]: t for t in [
    tool("get_state", "任务开始或状态不明时查询电量、定位、房间、门和记忆中的物体。这里只有历史记录，问现在看到什么必须用 look。"
         "驱动断线或状态超时会失败，不能沿用上次位姿。"),
    tool("plan", "两步以上的事，动手前用 steps 按顺序列出要做的步骤（每条一句话），done 填已经做完几步。"
         "每做完一步或情况变了就再调用一次更新，操作者会看到这份清单。",
         ["steps", "done"], steps={"type": "array", "items": TEXT, "minItems": 1, "maxItems": 10},
         done={"type": "integer", "minimum": 0, "maximum": 10}),
    tool("view_map", "查看标注俯视图、物体编号和拍摄死角，room 可限定房间，建图中也可看。返回可补拍的站位 s1 等。没地图或房间未知时失败。", room=TEXT),
    tool("explore", "自主探索、读门牌并存图，room 填目标房间名或编号，留空看当前房间，不用先导航。"
         "已看过的房间要补拍时，spots 只填 view_map 返回的站位编号列表。返回房间、途中所见和物体索引。位置未知或路被挡会失败。",
         room=TEXT, spots=dict(type="array", items=TEXT, minItems=1, maxItems=6)),
    tool("reconstruct", "explore 或 finish_scan 之后，用新拍的画面和雷达做三维重建，并识别物体，合并到已有的场景里。"
         "返回重建方法、误差、每间房里的物体和依据照片。VGGT 不可用时改用雷达，没有地图或画面时会失败。"),
    tool("find_object", "去看或靠近物体前用 query 查名称，用户指定房间就填 room。返回物体编号、坐标、可信度、照片和局部地图，挑选可达的观察站位 a1 等。查到房间或地点时返回地点编号，没有地图或没找到时失败。",
         ["query"], query=TEXT, room=TEXT),
    tool("go_to", "导航至 target（物体编号、房间或地点），返回照片和误差。已确认且名称相符的物体用 arrive 直达，by_map 表示按地图到达，无需补拍。待核实目标先用 view，verified 为 true 才能靠近。只看物体用 view。"
         "也可单独去 spot=s1，或指定 x、y（米）及 yaw（弧度），与物体同填表示选站位。未定位、不可达或站位不合适会失败。",
         target=TEXT, spot=TEXT, x=NUMBER, y=NUMBER, yaw=NUMBER, purpose=choice("view", "arrive")),
    tool("look", "想知道眼前此刻是什么样子时调用，返回一张新拍的照片。相机没有新画面时会失败，不能把拍摄失败当作目标不存在。"),
    tool("finish_task", "事情做完后最后调用一次，结束任务。report 写给用户听的结果。去了某处就把那个物体或房间填进 target，"
         "系统会重新核对距离、朝向和停稳状态。确实无法完成时填 completed=false 并说明原因，结束任务，按未完成记录。",
         ["report"], report={"type": "string", "maxLength": 400}, target=TEXT, completed={"type":"boolean"}),
    tool("name_room", "只在用户亲口说明哪一间叫什么时，给已有房间命名或纠正门牌，不能自己猜。用 room（房间编号或现有名称）和 name，返回更新后的房间列表。"
         "房间不存在或重名时失败。人带路建图时要记住当前位置，请用 mark_place。", ["room", "name"], room=TEXT, name=TEXT),
    tool("walk", "只能前进或原地转向，不能后退或横移。只填前进距离 meters（0.02 至 1.5 米）或转角 degrees（绝对值 1 至 120 度，左正右负）。向后转分两次同向转 90 度。"
         "返回实际移动距离、转角和停稳后位姿。前方有障碍、超出预算或无法确认停稳时会失败。",
         meters={"type": "number", "minimum": .02, "maximum": 1.5},
         degrees={"type": "number", "minimum": -120, "maximum": 120}),
    tool("start_scan", "只在用户要亲自带狗走一遍时使用：开始建图，同时采集相机关键帧，可用 label 命名地图。"
         "成功后提示人带路，等人说走完后再调用 finish_scan。自己去看用 explore，不用它。", label=TEXT),
    tool("mark_place", "人带路建图的途中，在用户指定的位置用 label 记录地点。返回地点编号、名称、坐标和朝向。"
         "未在建图、没有当前位姿、名称重复或使用保留名起点和终点时会失败。", ["label"], label=TEXT),
    tool("finish_scan", "人带路结束（走完了、就到这里）且狗已停稳后保存地图，记录终点并在原地定位。用户没说名字就不填 label，不用问。"
         "成功后返回地图和记录的物体。未建图、未停稳、存图或定位失败时会说明原因。", label=TEXT),
    tool("locate", "有地图但没有定位时（例如重启后）使用。用户说了狗在哪个地点就填 place，否则不填，按上次停下的位置定位。"
         "成功返回当前位姿。地点未知、被拒绝或位置对不上时会失败。", place=TEXT),
    tool("confirm_standing", "仅在内置动作结束后仍有待确认的占用时，请现场人员重新确认狗已站稳。"
         "返回是否已解除动作占用。没有待确认的动作、人员拒绝或超时会失败。"),
    tool("robot_status", "查询当前姿态、灯的亮度和原厂避障。读不到的项目为未知，断线时失败。"),
    tool("gesture", "只按明确要求执行动作，闲聊和否定不调用。"+ "、".join(k+"="+v for k,v in controls.GESTURES.items()) +
         "。卧下即趴下，来段舞用 dance-1。返回姿态和稳定结果，空间不足或不支持就停止。",
         ["action"], action=choice(*controls.GESTURES)),
    tool("set_light", "否定句不调用。仅用户明确要求控制机头灯时调用。开灯 level=10，关灯=0，指定亮度用 0 到 10 的整数。读回不一致时失败。",
         ["level"], level={"type":"integer", "minimum":0, "maximum":10}),
    tool("set_avoidance", "只响应用户明确要求开关原厂避障，on 为布尔值。读回核对后返回状态，控制失败就停止。始终保留雷达停障。",
         ["on"], on={"type":"boolean"}),
    tool("stop", "用户说停下、站住、别动，或需要立即中断运动时单独调用，无需等待授权（结束带路用 finish_scan，不用它）。"
         "返回停止请求的处理结果并结束任务。断线或无法确认停稳时会失败，须提示人用遥控器接管。")
]}


def plain(name):
    """比较房间名时不计较“房间”“室”这类后缀、空格和大小写。"""
    text = re.sub(r"[\s“”\"'()（）【】_-]", "", str(name)).lower()
    return re.sub(r"(房间|房|室|间|区|room|号)+$|^(房间|room)", "", text) or text


TOOLS = {k: v for k, v in CLASSIC_TOOLS.items() if k != "reconstruct"}


def available_tools(scanning, tools=TOOLS):
    """人带路时只提供采集过程中可用的能力。存图成功后，下一轮才可命名房间和导航。"""
    if scanning:
        return [TOOLS[name] for name in ("get_state", "plan", "view_map", "mark_place", "finish_scan", "look", "walk", "stop")]
    return list(tools.values())


def brief(objects, rooms=(), limit=40, *, details=False):
    """概览只写一次列名。坐标和定位可信度留给 find_object，控制台仍读完整场景。"""
    names = {r["id"]: r["name"] or r["id"] for r in rooms}
    if not details:
        return dict(columns=["id", "label", "room"],
                    rows=[[o["id"], o["label"], names.get(o.get("room"), o.get("room"))] for o in objects[:limit]],
                    total=len(objects))
    return [dict(id=o["id"], label=o["label"], x=round(o["x"], 1), y=round(o["y"], 1),
                 certain=bool(o.get("certain") and dispatch.confirmed(o)),
                 **({"pending": True, "views": o.get("views", 1), "reason":o.get("reason") or "待核实"}
                    if not dispatch.confirmed(o) else {}),
                 **({"room": names[o["room"]]} if o.get("room") in names else {})) for o in objects[:limit]]


class Skills:
    tools = TOOLS

    def __init__(self, harness, vision):
        self.harness = harness
        self.robot, self.events, self.config = harness.robot, harness.events, harness.config
        self.vision, self.policy = vision, harness.policy
        self.legacy = self.config["vggt"].get("enabled") is True
        self.tools = CLASSIC_TOOLS if self.legacy else TOOLS
        self.scene = Scene.latest(self.config)
        self.verified = set()
        self.recorder = self.goal = self.call = None
        self.steps = None                       # 模型列的计划：steps 和 done
        self.glancing, self.reviewing = threading.Lock(), threading.Event()
        self.light_lock = threading.Lock()
        self.change_lock = threading.Lock()
        self.stations = {}
        self.asked = None                       # 刚请用户说明是哪一间的房间名
        self.begin()

    def begin(self, text=""):
        """新任务开始。"""
        self.verified.clear()
        self.temporary, self.proofs, self.requested, self.searched = [], {}, {}, set()
        self.request, self.seen = text, []
        self.preview = dispatch.Preview()
        self.attempts = dispatch.Attempts()
        self.permissions = [cmd for cmd in controls.sequence(text) or () if controls.sensitive(*cmd)]
        self.performed = set()
        self.motion_requested = None
        self.answering, self.asked = self.asked, None
        self.map_only = coverage_question(text)
        self.tried = {}                         # 物体编号 → 已经站过却没核对上的位置
        self.near = self.arrived = None         # 远处核对过、还没走到旁边的物体；最后走到的目标编号
        self.by_map = self.already = None
        self.stationary_only = False
        self.current_leg = self.redirected = None
        self.steps, self.warned = None, False
        self.limited_survey = None
        continuation = bool(re.match(r"^(请|帮我)?(继续|接着)", text))
        if not continuation or NAMING.search(text):
            self.naming = text if NAMING.search(text) else ""
            self.here = HERE.search(text)
            self.here_room = self.standing_in() if self.here and self.robot.pose else None
        # 门牌是任务约束。先探索走廊、在门外瞥见家具，均不能算看完目标房间。
        names = re.findall(r"(?<![A-Za-z0-9])([A-Za-z0-9]{1,12})\s*(?:号)?(?:房间|房|室)", text)
        if not names and self.scene:
            names = [key for key in re.findall(r"(?<![A-Za-z0-9])([A-Za-z0-9]{1,12})\s*的", text) if self.room(key)]
            # 已命名的中文房间同样约束物体选择。按每个“的”之前最长的房间名匹配，避免
            # 把“小会议室”也算作“会议室”。未命名的房间不从用户描述中猜测。
            if "的" in text:
                known = [r["name"] for r in self.scene.data.get("rooms", [])
                         if r.get("name") and re.search(r"[一-鿿]", r["name"])]
                for prefix in text.split("的")[:-1]:
                    match = max((k for k in known if prefix.rstrip().endswith(k)), key=len, default=None)
                    if match:
                        names.append(match)
        self.focus = names[0] if len(set(names)) == 1 else None
        self.explicit_focus = self.focus is not None
        # 用户一次要求沿途进入多处，只计整间探索，不把重看本房或补拍当下一处。
        self.targets = set(names)
        self.sequence = bool(re.search(r"(?:探索|探查|看完).{1,50}再(?:去)?(?:探索|探查|看完)"
                                       r"|依次(?:探索|探查|看完).{1,16}[和、及]", text))
        self.initial_rooms = {r["id"] for r in self.scene.data.get("rooms", []) if r.get("explored")} if self.scene else set()
        self.resuming = bool(re.search("继续|接着", text) and re.search("看完|探索|没看|遗漏|没拍", text))
        # 只补完这间房时，隔门发现的其他区域不自动变成任务目标。
        current_only = (re.search(r"(?:探索|探查|看完|逛).{0,6}(?:当前|这间|本房间)", text)
                        and not self.sequence and not re.search("出门|其他房间|相连|隔壁|下一间|再去", text))
        if current_only:
            self.scope = self.standing_in() or ""
        elif not (self.resuming and re.search("没看完|没拍完|遗漏", text)
                  and not names and not re.search("其他|相连|出门|再去|隔壁|下一间", text)):
            self.scope = None
        if self.scope:
            self.focus, self.explicit_focus = self.scope, True
        self.surveyed = set()
        self.surveying = False
        self.approach = approach_request(text)
        self.guided = any(word in text for word in ("我带你", "跟着我走", "由我带路"))

    # 下面四个由操作者在控制台上点，不是给模型用的能力

    def forget(self):
        """上一段对话留下的计划、目标和追问都不再算数。"""
        self.asked = self.goal = None
        self.begin()

    def restart(self):
        """收起现在的地图，从空地图开始。仿真里狗回到起点，真狗不动。"""
        self.drop_scan()
        if self.robot.simulated:
            self.robot.sim_home()
            self.harness.gesture_pending = False
        else:
            self.robot.forget()
        Scene.stow(self.config)
        self.scene = None

    def home(self):
        """仿真里把狗放回起点，地图和重建都留着，并在图上定位好。"""
        self.drop_scan()
        self.robot.sim_home(self.scene.data["map"] if self.scene else None)
        self.harness.gesture_pending = False
        self.remember()

    def switch(self, ident):
        """换回一张收起来的地图。真狗要由人确认站在哪里之后才能定位。"""
        scene = next((s for s in Scene.shelf(self.config) if s.data["id"] == ident), None)
        if scene is None:
            raise ValueError("没有找到这张地图，请刷新后再选")
        self.drop_scan()
        if self.robot.simulated:
            self.robot.sim_home(scene.data["map"])
            self.harness.gesture_pending = False
        else:
            self.robot.forget()
        Scene.stow(self.config)
        scene.unstow()
        self.scene = scene
        self.remember()

    def drop_scan(self):
        """放弃由人带路、还没存的建图。"""
        recorder, self.recorder = self.recorder, None
        if recorder:
            with contextlib.suppress(Exception):            # 反正不要这些照片了，采集中出过什么错都不碍事
                recorder.stop()
            recorder.close()
            self.scene = Scene.latest(self.config)
        if self.robot.scanning:
            self.robot.cancel_map()

    def unfound(self):
        """没名字的房间都看过了，还是没有门牌对得上用户说的那间。再找也没用，只能问人。"""
        rooms = self.scene.data.get("rooms") if self.scene else None
        return bool(self.surveying and self.focus and rooms and not self.room(self.focus)
                    and all(r.get("explored") or r.get("partial") or r["name"] for r in rooms))

    def pending_room(self):
        need = self.next_room()
        if need:
            return need
        if self.unfound():
            return ("没有找到%s的门牌，没名字的房间都已经看过。不要猜是哪一间，用 finish_task 告诉用户看过哪些房间，"
                    "请用户说明哪一间是%s" % (self.focus, self.focus))
        if self.surveying and self.focus:
            target = self.scene and self.room(self.focus)
            if not target:
                return "还没有辨认出%s的门牌，不能用其他区域的物体作答。请核对门口照片或询问用户房间编号" % self.focus
            if not target.get("explored") and not target.get("partial"):
                return "目标房间还没看完，请先调用 explore(room='%s')，不要填 spots" % target["id"]

    def unvisited(self):
        """门内未探索的区域和进入它的所有门。只用已存地图，不据邻接关系猜房间名。"""
        if not self.scene:
            return []
        rooms = self.scene.data.get("rooms", [])
        seen = {r["id"] for r in rooms if r.get("explored") or r.get("partial")}
        result = []
        for room in rooms:
            ident = room["id"]
            if ident in seen:
                continue
            entries = []
            for door in self.scene.data.get("doors", []):
                if ident not in door["rooms"] or not door.get("id"):
                    continue
                source = next((k for k in door["rooms"] if k != ident), None)
                entries.append(dict(door=door["id"], from_room=source, from_visited=source in seen,
                                    narrow=door_info(door)["narrow"]))
            result.append(dict(id=ident, name=room.get("name"), entries=entries))
        return result

    def next_room(self):
        """明确提到的房间优先。尚无门牌时沿已探索区域的边界找下一间。"""
        if not self.scene or self.map_only or self.guided:
            return None
        text = self.request
        if not self.surveying and not re.search("探索|探查|看完|看看|有什么|有啥", text):
            return None
        pending = self.unvisited()
        if not pending:
            return None
        rooms = self.scene.data.get("rooms", [])
        requested = {r["id"] for key in self.targets if (r := self.room(key))}
        # 同名后缀只匹配最长的一个，例如“小会议室”不要求再去“会议室”。
        if re.search("探索|探查|看完|看看|有什么|有啥", text):
            for r in sorted(rooms, key=lambda r: -len(r.get("name") or "")):
                for key in (r.get("name"), r["id"]):
                    if not key:
                        continue
                    pattern = re.escape(key)
                    if key.isascii():
                        pattern = r"(?<![A-Za-z0-9])" + pattern + r"(?![A-Za-z0-9])"
                    if re.search(pattern, text) and not re.search(r"(?:别去|不去|不要探索|不用去)\s*" + pattern, text):
                        requested.add(r["id"])
                    text = re.sub(pattern, " ", text)
        choices = [r for r in pending if r["id"] in requested]
        missing = any(not self.room(key) for key in self.targets)
        entered = {r["id"] for r in rooms if r.get("explored") or r.get("partial")}
        if not choices and self.sequence and len(entered - self.initial_rooms) < 2:
            choices = [r for r in pending if any(e["from_visited"] for e in r["entries"])]
        if not choices and missing:
            choices = [r for r in pending if not r["name"]]
        if not choices:
            return None
        routes = [(r, e) for r in choices for e in r["entries"] if e["from_visited"]]
        if routes:
            room, entry = min(routes, key=lambda pair: (pair[1]["narrow"], pair[1]["from_room"] not in self.surveyed))
            how = "从 %s 的门 %s 过去。" % (entry["from_room"], entry["door"])
        else:
            room, how = choices[0], "先核对相通的门。"
        return ("目标区域还没看完，%s 尚未进入。%s先调用 explore(room='%s')，不填 spots。"
                % (room["id"], how, room["id"]))

    def validate(self, name, args):
        if name in ("walk", "go_to", "explore", "start_scan"):
            if reason := unsupported_direction(self.request):
                raise ValueError(reason)
        if name in ("go_to","walk","explore","start_scan") and dispatch.NEGATE.search(self.request):
            raise ValueError("用户有否定或限制要求，未执行移动")
        if name == "go_to" and observation_only(self.request) and args.get("purpose") != "view" and not (
                args.get("spot", "").startswith("a") and "purpose" not in args):
            raise ValueError("只要求观察，不能走近")
        if name in controls.ACTUATORS:
            if name == "set_light" and type(args["level"]) is not int:
                raise ValueError("机头灯亮度必须是整数")
            if controls.sensitive(name, args):
                if not self.permissions or self.permissions[0] != (name, args):
                    raise ValueError("未核实本轮动作要求，未执行")
                self.permissions.pop(0)
                self.performed.add((name, args.get("action")))
        if self.map_only and name in ("walk", "go_to", "explore", "gesture", "start_scan"):
            raise ValueError(MAP_ONLY)
        if self.guided and name in ("walk", "go_to", "explore"):
            raise ValueError("这次由人带路，请只调用 start_scan，等人通知走完")
        if name == "start_scan" and self.robot.explores and walks_alone(self.request):
            raise ValueError("用户要狗自己走，没有人带路。请改用 explore，它会自己走、自己建图")
        if self.approach and (name == "walk" and "meters" in args or name == "go_to" and "target" not in args
                              and not args.get("spot", "").startswith("a")):
            raise ValueError("去物体旁边请指定目标，用 go_to 先核对再靠近，不能改用步行或坐标绕过核对")
        if name == "walk":
            if (len(args) != 1 or ("degrees" in args and abs(args["degrees"]) < 1)
                    or abs(args.get("degrees", 0)) > self.policy["max_turn_deg"]
                    or args.get("meters", 0) > self.policy["max_walk_m"]):
                raise ValueError("每次只能前进或转向，请缩短距离或减小角度")
            check_walk_direction(self.request, args)
        if name == "plan" and args["done"] > len(args["steps"]):
            raise ValueError("已完成的步数不能多于步骤总数")
        if name == "go_to":
            if (("x" in args) != ("y" in args) or ("yaw" in args and "x" not in args)
                    or ("spot" in args and "x" in args) or not args.keys() & {"target", "x", "spot"}):
                raise ValueError("请给目标、站位编号或完整的 x、y 坐标，编号和坐标不要混用")
        if name == "explore" and len(set(args.get("spots", []))) != len(args.get("spots", [])):
            raise ValueError("请去掉重复的补拍站位")

    def progress(self, text, ratio=None):
        self.events.emit("tool_progress", call=self.call, text=text, ratio=ratio)

    # 房间 -----------------------------------------------------------------

    def title(self, key):
        """房间给人看的叫法。"""
        room = next((r for r in self.scene.data.get("rooms", []) if r["id"] == key), None) if self.scene else None
        return "没有名字的房间 " + str(key) if not room or not room["name"] else (
            room["name"] if re.search(r"[房室厅廊间]$", room["name"]) else room["name"] + " 房间")

    def room(self, name, rooms=None):
        """按名称或编号找房间，找不到时把知道的列出来。"""
        rooms = self.scene.data.get("rooms", []) if rooms is None else rooms
        for same in (lambda r: name in (r["id"], r["name"]), lambda r: r["name"] and plain(r["name"]) == plain(name)):
            found = [r for r in rooms if same(r)]
            if found:
                return found[0]
        return None

    def standing_in(self):
        """狗现在所在房间的编号。"""
        spaces = self.scene and self.scene.floor and self.scene.spaces()
        return spaces.at(*self.robot.pose[:2], reach=8) if spaces and self.robot.located and self.on_map() else None

    def on_map(self):
        return self.scene and self.robot.status.get("map") and self.robot.status.get("map") == self.scene.data["map"]

    def brief_rooms(self):
        return [dict(id=r["id"], name=r["name"], explored=bool(r.get("explored")), area=r.get("area"))
                | ({"partial": True} if r.get("partial") else {})
                for r in self.scene.data.get("rooms", [])]

    def unfinished(self):
        """隔门看见、尚未要求进入的房间不在本次范围内。"""
        if not self.scene or not (self.surveying or self.resuming):
            return []
        return [r for r in self.scene.data["rooms"] if not r.get("explored") and (not self.scope or r["id"] == self.scope)
                and (r.get("partial") or r["id"] in self.surveyed)]

    def partial_report(self):
        """遗漏由已存地图给出。不能拼接可能宣称已完成的模型原文。"""
        lines = []
        for info in self.unfinished():
            ident = info["id"]
            where = "入口以内还需要核对"
            if self.scene.floor and self.robot.pose and self.on_map():
                spaces = self.scene.spaces()
                if spaces.get(ident) and isinstance(spaces.names, dict) and ident in spaces.names.values():
                    where = mapview.remaining(self.robot, self.scene, spaces, ident)
            name = ("%s（%s）" % (info["name"], ident)) if info.get("name") else "区域 " + ident
            lines.append("%s 只看了一部分，还没看完，%s。" % (name, where))
        if lines:
            return "".join(lines) + "要继续把没看完的地方看完吗？"

    def prioritize_unseen(self, spaces, ident, missed, choices):
        """按每个站位的收益筛选。局部有遗漏时也不为另一头已拍过的面来回走。"""
        if self.map_only or not self.surveying or re.search("视角|角度|视差", self.request):
            return choices
        return [p for p in choices if p.get("unseen_cells", missed) or p["path_m"] <= 1.5]

    def first_survey(self, info):
        """从门外看到的补拍点无法代替首次进屋探索。单独要求拍指定位置仍照常处理。"""
        if (info and not info.get("explored") and not info.get("partial")
                and re.search(r"探索|探查|看完|走一[遍圈]|转一?圈|逛", self.request)):
            return ("这间房尚未探索。先调用 explore(room='%s')，不要填 spots。"
                    "它会自己进屋看一圈。只在探索后还有遗漏时重新看图选补拍点。" % info["id"])

    def missing(self, name):
        rooms = self.scene.data.get("rooms", []) if self.scene else []
        known = "、".join("%s（%s）" % (r["name"] or r["id"], "看过" if r.get("explored") else "没看过") for r in rooms)
        if rooms and all(r.get("explored") for r in rooms):
            return "没有找到“%s”。已知房间都看过了，只有%s。不要重复探索或猜坐标，请告诉用户并询问房间名称" % (name, known)
        return "还不知道“%s”在哪。%s不填 room 调用 explore，先看完现在所在的这间，找到它的门牌" % (
            name, "现在知道的房间有 %s。" % known if known else "")

    def remember(self):
        """记住停在哪，重启后好接着定位。"""
        if self.robot.located and self.on_map():
            self.scene.data["pose"] = list(self.robot.pose)
            self.scene.save()

    def save_stop_pose(self, result, start):
        """移动结束后才更新重启提示。只读核对，不撤销停止信号。"""
        scene, r, h = self.scene, self.robot, self.harness
        if not scene or not scene.data.get("map"):
            return

        def valid():
            return (not result.get("disconnected") and not result.get("stop_unconfirmed")
                    and h.stop_reason != "disconnected" and not h.connection_changed()
                    and not getattr(r, "stop_failed", False) and r.online
                    and r.status.get("state") != "stop-unconfirmed")

        pose = None
        # 按停先唤醒执行线程，制动回包可能随后才到。等待时释放锁，让停止始终优先。
        with h.stop_lock:
            ready = valid() and h.stop_lock.wait_for(lambda: not h.stopping, timeout=10.)
        native = isinstance(r, NativeRobot)
        if native and ready and valid() and not h.stopping and not r.halt.is_set() and not r.reconsider.is_set():
            # 只读请求在制动锁外执行。失败时丢弃重启提示，绝不回退到电脑的收包时间窗。
            with contextlib.suppress(LinkError):
                if (r.settle(.6, 1.2) and r.located and self.on_map()
                        and r.status.get("map_revision") == scene.data.get("revision")
                        and r.status.get("state") in ("idle", "teaching", "completed", "paused")):
                    pose = r.pose
        deadline = time.monotonic() + 1.2
        while not native and ready and valid() and not h.stopping:
            now = time.monotonic()
            if (r.located and self.on_map() and r.status.get("map_revision") == scene.data.get("revision")
                    and r.status.get("state") in ("idle", "teaching", "completed", "paused")):
                if (result.get("ok") and not r.halt.is_set() and result.get("settled", True)
                        and r.trail and r.trail[-1][0] >= start):
                    pose = r.pose
                    break
                # 失败或被叫停时不能调用 settle（它会响应 halt 退出）。
                # 沿用 settle(.6) 的位移、转角和时间阈值，排除按停之前的样本。
                since = max(start, h.brake_at, now - .6)
                samples = [s for s in list(r.trail) if s[0] >= since]
                if len(samples) >= 2 and samples[-1][0] - samples[0][0] >= .3:
                    _, x, y, yaw = samples[-1]
                    if all(math.hypot(a-x, b-y) < .03 and abs(wrap(t-yaw)) < .05
                           for _, a, b, t in samples):
                        pose = x, y, yaw
                        break
            if now >= deadline:
                break
            time.sleep(.04)
        if pose and valid() and not h.stopping and not (native and r.halt.is_set()):
            if scene.data.get("pose") == list(pose):
                return
            scene.data["pose"] = list(pose)
        elif scene.data.pop("pose", None) is None:
            return
        scene.save()

    # 能力 -----------------------------------------------------------------

    def get_state(self):
        r = self.robot
        s = r.refresh()
        out = dict(summary="已读取当前状态", battery=s["battery_percent"], located=r.located,
                   motion_enabled=s.get("motion_enabled"), state=s["state"])
        out.update(controls.status(s))
        if not s.get("motion_enabled"):
            out["motion_reason"] = s.get("motion_reason")
        if self.recorder:
            out["scan"] = self.recorder.summary()
        scene = self.scene
        if not scene:
            return dict(out, scene=None, next="人带路请只调用 start_scan" if self.guided else
                        "还没有地图。要自主探索，先调用 plan 列出步骤，再调用 explore，不填 room")
        rooms = scene.data.get("rooms", [])
        here = self.standing_in()
        if here:
            out["here"] = self.title(here)
        focus = self.room(self.focus) if self.focus else None
        visible = [o for o in scene.data["objects"] if dispatch.confirmed(o) and (not focus or o.get("room") == focus["id"])]
        pending = [o for o in scene.data["objects"] + scene.data.get("pending", []) if not dispatch.confirmed(o)
                   and not o.get("invalid") and not targets.ID.fullmatch(o["label"])
                   and (not focus or o.get("room") == focus["id"])]
        out["scene"] = dict(label=scene.data["label"], rooms=self.brief_rooms(),
                            doors=[door_info(d) for d in scene.data.get("doors", [])],
                            objects=brief(visible, rooms), object_count=len(visible), pending_count=len(pending),
                            pending=brief(pending, rooms, limit=12),
                            places=[dict(id=p["id"], name=p["name"]) for p in scene.data["places"]])
        if not self.legacy and "index_status" in scene.data:
            out["scene"]["index"] = scene.data["index_status"]
        waiting = scene.waiting if self.legacy else 0
        if self.recorder:
            out["next"] = "正在建图。人带路时记地点用 mark_place，走完了用 finish_scan"
        elif scene.floor and waiting:
            out["next"] = self.pending_room() or "有 %d 张新画面还没重建，物体表不全，先调用 reconstruct" % waiting
        elif scene.floor and not r.located:
            out["next"] = "有地图但没有定位。先用 locate，只有用户明确说狗现在站在哪里才填 place，否则留空。要去别处需在定位后导航"
        elif self.resuming and self.unfinished():
            remaining = self.unfinished()
            first = next((a for a in remaining if a["id"] == here), remaining[0])
            out["next"] = ("请接着探索未完成的区域 %s。先 explore(room='%s')，不填 spots。"
                           "只需要看完剩下的地方。" % (
                               "、".join(a["id"] for a in remaining), first["id"]))
        elif focus and focus.get("partial"):
            out["next"] = "只看过目标房间的一部分。可用 view_map 检查死角，按需选择补拍或说明遗漏"
        elif focus and not focus.get("explored"):
            out["next"] = "还没进去看过%s，请先 plan，再 explore 它" % self.title(focus["id"])
        elif visible and choosing_view(self.request) and not self.verified:
            out["next"] = FIND_NEXT
        out["unvisited"] = self.unvisited()
        if self.sequence and (need := self.next_room()):
            out["next"] = need
        return out

    def plan(self, steps, done):
        self.steps = dict(steps=[t.strip() for t in steps], done=int(done))
        return dict(summary="计划共 %d 步，已完成 %d 步" % (len(steps), done))

    def version(self):
        data = self.scene.data
        return data["id"], data["map"], data["revision"], data.get("generation")

    def offer(self, prefix, spots):
        version = self.version()
        self.stations[prefix] = {p["id"]: (version, p.copy()) for p in spots}

    def station(self, key, required=None):
        prefix = key[:1]
        record = self.stations.get(prefix, {}).get(key)
        if (not record or not self.scene or record[0] != self.version()
                or required and prefix != required):
            raise ValueError("站位编号无效或地图已变化，请重新 view_map 或 find_object")
        return record[1]

    def view_map(self, room=None):
        scene, r = self.scene, self.robot
        self.stations.pop("s", None)
        if not scene:
            raise ValueError("还没有地图，请先开始建图")
        live = bool(self.recorder)
        if live:
            if not hasattr(r, "sketch"):
                raise ValueError("当前驱动无法读取建图草图")
            floor = r.sketch()
            rooms = Rooms(copy.deepcopy({k: scene.data.get(k, []) for k in ("rooms", "doors")})).update(floor)
        else:
            floor, rooms = self.saved().floor, scene.spaces()
        focus = self.room(room, rooms.rooms) if room else None
        if room and not focus:
            raise ValueError("地图中找不到这间房，先不填 room 查看全图")
        key = focus and focus["id"]
        pose = r.pose if live or r.located and self.on_map() else None
        visible = [o for o in scene.data["objects"] if dispatch.confirmed(o) and (not key or o.get("room") == key)]
        missed, weak, spots, stats = [], [], [], []
        deferred = False
        for ident in dict.fromkeys(rooms.names.values()):
            if key and ident != key:
                continue
            area = mapview.coverage(r, scene, floor, rooms, ident)
            blind, thin = area.gaps()
            missed.extend(blind)
            weak.extend(thin)
            within = area.visible(blind, scene.trail) if pose else blind
            stats.append(dict(room=ident, unseen=len(blind), hidden_by_furniture=len(blind) - len(within), single_angle=len(thin),
                              surfaces=len(area.surface), large_gap=mapview.large_gap(within, mapview.LARGE_GAP)))
            if pose:
                choices = mapview.candidates(area, pose, scene.trail)
                # 多间连着探索时，不为已拍到的墙面跨整间房来回跑。仍显示弱视角，
                # 且查看单张地图、明确要求换角度或仍有能拍的死角时保留原有选择。
                if not live and (rooms.get(ident).get("explored") or rooms.get(ident).get("partial")):
                    nearby = self.prioritize_unseen(rooms, ident, within, choices)
                    deferred |= len(nearby) != len(choices)
                    choices = nearby
                spots.extend(choices)
        remaining = self.policy["max_path_m"] - self.harness.distance
        limited = bool(spots) and all(p["path_m"] > remaining for p in spots)
        spots = [p for p in spots if p["path_m"] <= remaining]
        spots.sort(key=lambda p: p["path_m"])
        spots = spots[:6]
        for i, spot in enumerate(spots, 1):
            spot["id"] = "s%d" % i
        picture = mapview.render(scene, floor, rooms, pose, visible, spots, (missed, weak), key)
        self.offer("s", spots)
        hint = MAP_NEXT
        if not spots:
            hint = "当前没有可用的补拍站位。不要编造编号。还有任务指定的房间没去就继续探索，否则按现有覆盖汇报。"
            if deferred:
                hint = "这里只剩换角度的远距离补拍。还有任务指定的房间没去就继续探索，否则按现有覆盖汇报。"
            if limited:
                hint = "本次剩余行程不足以到达补拍站位，请说明仍有遗漏，不要重试。"
        return dict(summary="地图中红色未拍到，橙色仅一个方向。覆盖按约10厘米一格估算，hidden_by_furniture 那些被家具挡死、走到哪都拍不到。坐标单位米，朝向弧度。" +
                    ("" if pose else "未定位，不能确认可达站位。"), images=[self.events.jpeg(picture)],
                    rooms=rooms.rooms, doors=rooms.doors, objects=brief(visible, rooms.rooms, len(visible)), pose=pose,
                    coverage=stats, spots=spots, unvisited=self.unvisited(),
                    next=MAP_ONLY if self.map_only else self.first_survey(focus) or self.next_room() or hint)

    def review(self, area):
        """站定后让同一模型看草图和最近的照片。它只能选这次图上的候选。"""
        self.reviewing.set()
        try:
            r, scene = self.robot, self.scene
            missed, weak = area.gaps()
            within = area.visible(missed)                 # 被家具挡死的不必再去
            large = mapview.large_gap(within, mapview.LARGE_GAP)
            pose = r.pose
            options = mapview.candidates(area, pose, list(r.walked))
            # 途中复查使用本次探索的剩余行程，不能把整项任务的余额都用在这一间。
            remaining = area.options.get("max_m", math.inf) - area.walked
            options = [p for p in options if p["path_m"] <= remaining]
            options = self.prioritize_unseen(area.rooms, area.room, within, options)
            if not large and area.next_station is None:
                options = [p for p in options if p["path_m"] <= max(.35, p.get("unseen_cells", 0) * CELL * 1.5)]
            choices = {p["id"]: p for p in options}
            objects = [o for o in scene.data["objects"] if dispatch.confirmed(o) and o.get("room") == area.room]
            picture = mapview.render(scene, area.floor, area.rooms, pose, objects, options,
                                     (missed, weak), area.room)
            image = self.events.jpeg(picture)
            photos = [small((scene.root / f["file"]).read_bytes()) for f in scene.frames[-3:]]
            question = context(self, "探索%s，第%d站" % (area.rooms.get(area.room).get("name") or area.room, area.stops)) + (
                "第一张是地图，随后是最近照片。红色没拍到，橙色只从一面拍过。判断任务所需视角是否足够，"
                "小缺口不用专程去。足够时 enough=true，spots 为空。仍需补拍时只从候选中选至多两个编号，"
                "优先能补大片遗漏的，why 用不超过40个字写原因。未拍到%d格，其中%d格被家具挡死、走到哪都拍不到，不用管。"
                "单方向%d格，每格约10厘米，%s，候选%s" %
                (len(missed), len(missed) - len(within), len(weak), "有大片遗漏" if large else "没有能补的大片遗漏", json.dumps(options, ensure_ascii=False)))
            if not within:
                question += "。没有可以补拍的未见区域。橙色是已经拍到的地方，不要把它当成没去过的死角。"
            if not options:
                question += "。没有可选补拍站，spots 必须为 []。请判断仍有无可达的大片遗漏，不把小缺口或不可见区域算作大片遗漏。"
            elif large:
                question += "。几何检查已发现可以补拍的连续大片遗漏。请从候选中选出最合适的补拍站，不能宣告覆盖完成。"
            try:
                answer = self.vision.inspect([picture, *photos], question, REVIEW, 384)
            except ModelError as error:
                if "不完整" not in str(error):
                    raise
                self.robot.check_halt()
                # 同一张图第二次自由生成仍可能重复到截断。让模型在本次地图的
                # 编号和短理由中选，不能用不完整的回答代替复查。
                retry = copy.deepcopy(REVIEW)
                fields = retry["properties"]
                fields["why"]["enum"] = ["覆盖已足够", "仍有可补的死角", "需要换角度", "暂无合适站位", "照片看不清"]
                if choices:
                    fields["spots"]["items"]["enum"] = list(choices)
                else:
                    fields["spots"]["maxItems"] = 0
                # 换个简短问题，避免模型沿着同一段上下文再次重复生成。
                retry_question = ("按地图复核。红色未见，橙色拍过。能补的未见区域有%d格，%s。"
                                  "请选择至多两个站位 %s，足够则 enough=true 且 spots=[]。why 从 %s 选择。" % (
                                      len(within), "有大片遗漏" if large else "没有大片遗漏",
                                      list(choices), fields["why"]["enum"]))
                answer = self.vision.inspect([picture, *photos], retry_question, retry, 512)
            if type(answer["enough"]) is not bool or not isinstance(answer["spots"], list):
                raise ValueError("复查结果格式无效")
            enough = answer["enough"]
            ids = [] if enough else list(dict.fromkeys(i for i in answer["spots"] if i in choices))[:2]
            decision = dict(text=answer["why"].strip()[:160], spots=ids, enough=enough)
            area.reviews.append(decision)
            self.events.emit("review", call=self.call, image=image, **decision)
            return enough, [choices[i] for i in ids], large
        except Exception as error:
            self.events.emit("note", text="地图复查暂时不可用（%s），保留几何覆盖结果" % (
                str(error)[:80] if isinstance(error, ValueError) else type(error).__name__))
            return None
        finally:
            self.reviewing.clear()

    def trim_detour(self, goal, requested):
        """探索结束后才过滤模型建议的补拍点。比较经该点出门和直接出门的可走路程。"""
        scene, pose = self.scene, self.robot.pose
        if (not pose or not re.search(r"探索|探查|看完|走一[遍圈]|转一?圈|逛", self.request)
                or re.search(r"\bs\d+\b|指定站位", self.request, re.I)):
            return requested, []

        def length(a, b):
            if math.dist(a, b) <= .05:
                return 0.
            return route.route(scene.floor, scene.trail, a, b, aisles=getattr(self.robot, "aisles", False) is True)["length"]

        start = pose[:2]
        visited = {r["id"] for r in scene.data["rooms"] if r.get("explored")}
        exits = []
        for door in scene.data.get("doors", []):
            if goal not in door["rooms"] or door_info(door)["narrow"]:
                continue
            angle = door["yaw"] + (0. if door["rooms"][1] == goal else math.pi)
            point = scene.floor.nearest_open(door["x"]+.7*math.cos(angle), door["y"]+.7*math.sin(angle), .35)
            if point:
                with contextlib.suppress(route.CommandError):
                    exits.append((all(r in visited for r in door["rooms"]), length(start, point), point))
        exit_point = min(exits, key=lambda e: e[:2])[2] if exits else None
        keep, skipped = [], []
        for spot in requested:
            dest = (spot["x"], spot["y"])
            try:
                extra = length(start, dest)
                if exit_point:
                    extra = max(0., extra + length(dest, exit_point) - length(start, exit_point))
            except route.CommandError:
                # 实时复核处理无法用存图估价的路段。
                keep.append(spot)
                start = dest
                continue
            gain = spot.get("added_cells", spot.get("unseen_cells", 0)) * CELL
            if extra > max(.45, 2*gain):
                skipped.append("%s 只新增约 %.1f 米覆盖，需绕行 %.2f 米" % (spot["id"], gain, extra))
            else:
                keep.append(spot)
                start = dest
        return keep, skipped

    def explore(self, room=None, spots=None):
        r, scene = self.robot, self.scene
        if self.recorder:
            raise ValueError("正在建图，请先结束这次采集")
        if not r.explores:
            raise ValueError("现在用的驱动不能自己探索，请让人带狗走一遍（start_scan）")
        self.surveying = True
        if self.resuming and not room and not spots and self.unfinished():
            pending = self.unfinished()
            here = self.standing_in()
            room = next((a for a in pending if a["id"] == here), pending[0])["id"]
        if self.scope and room and (self.room(room) or {}).get("id") != self.scope:
            hint = ("当前任务只看%s，不能把相邻房间算成遗漏。" % self.title(self.scope))
            if self.unfinished():
                hint += "请调用 explore(room='%s') 继续本房间，不填 spots。" % self.scope
            else:
                hint += "请按这间房的覆盖情况汇报。"
            raise ValueError(hint)
        if room and not self.explicit_focus:
            self.focus = room
        extend = bool(scene and scene.floor and r.located and self.on_map())
        requested = None
        skipped = []
        if spots:
            if not extend:
                raise ValueError("请先在原地图上定位，再用 view_map 选补拍点")
            requested = [self.station(key, "s") for key in spots]
            room = room or requested[0]["room"]
        goal = None
        if extend:
            target = self.room(room) if room else None
            if room and not target:
                raise ValueError(self.missing(room))
            goal = target["id"] if target else self.standing_in()
            if self.scope and goal != self.scope:
                raise ValueError("本次只探索%s，请核对房间和站位" % self.title(self.scope))
            info = target or next((x for x in scene.data["rooms"] if x["id"] == goal), {})
            if not requested and self.limited_survey == (scene.data["id"], scene.data["revision"], goal):
                raise ValueError("剩余行程不足以继续整间探索。请用 view_map 选择可达的补拍站位，或说明遗漏")
            if requested:
                if any(p["room"] != goal for p in requested):
                    raise ValueError("补拍站位必须在指定的同一个房间里，请重新 view_map")
                first = self.first_survey(info)
                if first:
                    raise ValueError(first)
                if info.get("explored"):
                    requested, skipped = self.trim_detour(goal, requested)
                    if skipped:
                        self.events.emit("note", text="跳过补拍：" + "，".join(skipped))
                    if not requested:
                        return dict(summary="已跳过补拍：" + "，".join(skipped), skipped=skipped,
                                    next=self.pending_room() or "不要重复这组站位。按现有覆盖汇报。")
                    spots = [p["id"] for p in requested]
                # 地图没改但可能刚走过别的路。首站都到不了时不能再启动一次空建图，
                # 否则会把现有站位全部作废。实际行走前仍逐段复核路径。
                if r.pose and math.dist(r.pose[:2], (requested[0]["x"], requested[0]["y"])) > (
                        self.policy["max_path_m"] - self.harness.distance):
                    raise ValueError("本次剩余行程不足以到达补拍站位，请说明仍有遗漏，不要重试")
            elif info.get("explored"):
                todo = [self.title(x["id"]) for x in scene.data["rooms"] if not x.get("explored")]
                return dict(summary="%s已经看过了，不用再看" % self.title(goal), rooms=self.brief_rooms(),
                            objects=brief([o for o in scene.data["objects"] if o.get("room") == goal], scene.data["rooms"]),
                            next="还没看过的有%s，用 room 指定" % "、".join(todo) if todo else "知道的房间都看过了")
        elif room and not (scene and scene.floor):
            raise ValueError("还没有地图，" + self.missing(room))
        elif scene and scene.floor and (room or not self.warned):
            self.warned = True
            raise ValueError("已有地图“%s”，但狗还没有在上面定位，先用 locate 接着用它。确定要丢开它重新画，再调用一次 explore，不填 room" % scene.data["label"])
        limit = self.config["explore"]
        if extend and goal and r.pose and (requested or info.get("partial")):
            self.check_leg(goal, requested, limit)
        name = self.title(goal) if goal else "周围"
        self.arrived = None
        version = (r.status.get("map"), r.status.get("map_revision"))
        action = "补拍%s的%s" % (name, "、".join(spots)) if requested else "自己走着看完" + name
        self.harness.authorize("explore", title="确认自己探索", detail="%s，最多走 %.0f 米" % (action, limit["max_m"]))
        if version != (r.status.get("map"), r.status.get("map_revision")) or (extend and not r.located):
            raise ValueError("地图或定位已变化，请重新确认探索范围")
        if goal and goal != self.standing_in():
            blocked = self.to_door(goal)
            if blocked:
                return blocked
            self.check_leg(goal, requested, limit)
        r.check_halt()
        result = self.survey(goal, extend, limit, requested)
        if skipped:
            result.update(skipped=skipped, summary=result["summary"]+"。跳过补拍："+"，".join(skipped))
        return result

    def check_leg(self, goal, requested, limit):
        """从已存地图核算首段实际可走路径。路程不够时连建图和采集也不启动。"""
        r, scene = self.robot, self.scene
        left = min(limit["max_m"], self.policy["max_path_m"] - self.harness.distance)
        if left > 0 and r.pose:
            if requested:
                destination = requested[0]["x"], requested[0]["y"]
            else:
                spaces = scene.spaces()
                if goal not in spaces.names.values():
                    return
                area = mapview.coverage(r, scene, scene.floor, spaces, goal)
                area.entered = self.standing_in() == goal
                best = area.choose(trail=scene.trail)
                if best is None:
                    return
                destination = best[1:3]
            try:
                plan = route.route(scene.floor, scene.trail, r.pose[:2], destination, aisles=getattr(r, "aisles", False) is True)
            except route.CommandError:
                return    # 实时重规划仍能处理新障碍
            if plan["length"] <= left:
                return
        if not r.pose:
            raise ValueError("当前位姿未知，无法核对行程")
        self.limited_survey = (scene.data["id"], scene.data["revision"], goal)
        where = self.partial_report() or ("%s 还没看完，剩余位置在入口以内。" % self.title(goal))
        raise ValueError("剩余行程不足以走下一段，未启动采集。%s 请按现有覆盖汇报，不要重复出发。" % where)

    def to_door(self, goal):
        """走到通向 goal 的门前，留一段重叠再开始建图。"""
        scene, start, here = self.scene, self.robot.pose, self.standing_in()
        spots = []
        for door in scene.data["doors"]:
            if goal not in door["rooms"]:
                continue
            normal = door["yaw"] + (0. if door["rooms"][1] != goal else math.pi)
            for rank, far in enumerate((.9, .75, 1.1, .6, 1.3)):
                x, y = door["x"] + far * math.cos(normal), door["y"] + far * math.sin(normal)
                spot = scene.floor.nearest_open(x, y, .3)
                if spot:
                    spots.append((door, rank, (*spot, bearing(spot, (door["x"], door["y"])))))
        if not spots:
            raise ValueError("没有找到通向%s的门" % self.title(goal))
        spots.sort(key=lambda s: (here not in s[0]["rooms"], s[1], math.dist(s[2][:2], start[:2])))
        self.drive([s[2] for s in spots], self.title(goal) + "门口", "先到")
        # 规划可能选了候选中的其他门。停稳之后再按实际位置判断面前这一扇。
        door, _, _ = min(spots, key=lambda s: math.dist(s[2][:2], self.robot.pose[:2]))
        if door_info(door)["narrow"]:
            reason = "门缝太窄，地图估计约 %.2f 米，需要至少 %.2f 米。已在门前停下，请帮忙把门打开。" % (
                door["width"], MIN_PASSAGE)
            return dict(ok=False, needs_user=True, summary=reason, door=door_info(door),
                        next="说明门缝太窄，请人开门。不要挤过、重试或改用 walk。")

    def survey(self, goal, extend, limit, requested=None):
        """建图、探索、存图、更新场景。中途出错就放弃这次新画的部分，回到原来的地图上。"""
        r, before = self.robot, self.scene
        self.progress("启动原厂雷达建图")
        r.start_map(extend)
        scene = before if extend else Scene.create(self.config, "自己探索的地图")
        draft = copy.deepcopy({k: scene.data.get(k, []) for k in ("rooms", "doors")})
        self.scene = scene
        recorder = self.recorder = Recorder(r, scene, self.config, self.vision).start()
        spaces = Rooms(draft)
        try:
            deadline = time.monotonic() + 6
            while r.pose is None or (time.monotonic() < deadline and not scene.frames[recorder.first[0]:]):
                r.check_halt()
                if time.monotonic() > deadline:
                    raise ValueError("没有收到建图位姿，请检查雷达后重试")
                time.sleep(.1)
            if not r.settle(.6, 2.):
                raise LinkError("无法确认停稳，已取消探索")
            if not extend:
                scene.place("起点", r.pose)
            room = Explorer(r, spaces, scene.frames, dict(limit, max_m=min(limit["max_m"], self.policy["max_path_m"] - self.harness.distance)),
                            self.progress, lambda door: self.at_door(door, spaces), goal)
            if extend:
                room.previous = scene.trail[:recorder.first[1]]
            if hasattr(self.vision, "inspect") and not requested:
                room.review = self.review
            stopped = False
            try:
                activity = ("补拍" if requested else "探索") + (self.title(goal) if goal else "当前房间")
                with Watch(self, activity):
                    full, why = room.run(requested)
                # 几何覆盖仍有遗漏时也要核对已经拍到的物体。不会据此把未完成的房间标为完成。
                if (not requested and room.review and r.scanning
                        and room.entered and room.walked < room.options["max_m"]):
                    from .second_view import complete
                    if not r.settle(.6, 4.):
                        raise LinkError("无法确认停稳，停止补拍")
                    recorder.stop()
                    recorder.develop(self.progress)
                    try:
                        with Watch(self, "探索收尾，核对单视角物体"):
                            complete(self, room, recorder)
                    except ModelError as error:
                        self.events.emit("note", text="单视角复核不可用，保留已采集画面。%s" % error)
            except Reconsider as error:
                if not r.simulated and not self.harness.hazard:
                    self.harness.block("obstacle")
                stopped, full, why = True, False, str(error)
            except ValueError as error:
                if not room.stops:
                    raise
                full, why = False, str(error)
            self.harness.distance += room.walked
            if not r.settle(.8):
                raise LinkError("无法确认停稳，没有保存这次的地图")
            if extend and not room.walked and why == DISTANCE_LIMIT:
                # 建图后首段路线可能变化。原地得到的首张照片不能制造一次无效增量。
                self.limited_survey = (scene.data["id"], scene.data["revision"], room.room)
                raise ValueError("剩余行程不足以走下一段，已保留出发前的地图。%s" % (
                    self.partial_report() or self.title(room.room) + "还没看完，入口以内仍需复查。"))
            missed = room.gaps()[0] if full and not requested else []
            hidden = len(missed) - len(room.visible(missed))
            self.progress("保存地图" + ("，并进原来的地图" if extend else ""))
            key, located, note = r.save_map(scene.data["label"])
        except BaseException:
            self.recorder = None
            recorder.stop()
            recorder.close()
            scene.drop(*recorder.first)
            self.scene = before
            try:
                if r.scanning:
                    r.cancel_map()
            except LinkError:
                pass
            raise
        self.recorder = None
        recorder.stop()
        recorder.develop(self.progress)
        if r.fixes:
            scene.refit(*recorder.first, r.fixes)
        if r.correction:
            scene.shift(*recorder.first, r.correction, r.lift)
        seen = spaces.get(room.room)
        if seen is not None and not requested:
            seen["explored"] = full
            if room.entered and not full:
                seen["partial"] = True
            elif full:
                seen.pop("partial", None)
        scene.data.update(draft)
        self.save_index(recorder, key)
        if self.here and not extend:
            start = scene.data["places"][0]
            self.here_room = scene.spaces().at(start["x"], start["y"], reach=8)
        # 最后一站的照片可能还在 Recorder 的选帧窗口里，草图也没做逐圈校正。
        # 不增加站数和行程，只在已存地图上复核。没进房、被叫停、指定补拍都不适用。
        blocked = why == "有些位置被挡住，没法看全"
        # 下一段超出剩余行程和站数耗尽一样，都应在停稳并保存最后一批照片后核对覆盖。
        if (not full and not stopped and not requested and room.entered and located
                and (blocked or why in (SURVEY_LIMIT, DISTANCE_LIMIT)) and self.final_coverage(room.room, blocked)):
            full = True
        # 从 view_map 选点补拍后，原本只看完一部分的房间也要重新算覆盖。
        if requested and full and seen and seen.get("partial") and located and room.entered:
            self.final_coverage(room.room, blocked=True)
        self.events.images.update(scene.images())
        self.verified.clear()
        self.remember()
        if not located or not r.located:
            raise ValueError("地图已保存，但没能在原地定位。%s" % (note or "请先用 locate 定位"))
        doors = [d for d in scene.data["doors"] if room.room in d["rooms"]]
        behind = [self.title(k) for d in doors for k in d["rooms"] if k != room.room]
        count = len(scene.frames) - recorder.first[0]
        summary = (("已补拍" if requested else "看完了") + self.title(room.room) if full else
                   "%s。已保存部分地图" % why)
        current = scene.spaces().get(room.room)
        if self.scope == "" and current and room.entered:
            self.scope = self.focus = room.room
            self.explicit_focus = True
        if current and not requested:
            self.surveyed.add(room.room)
        if stopped:
            followup = "先根据途中所见重新判断是否继续"
        elif self.scope and self.resuming and requested and current and current.get("partial"):
            followup = "补拍后这间房仍未完成，调用 explore(room='%s')，不填 spots。不要去别的房间。" % self.scope
        elif why == DISTANCE_LIMIT and not full:
            if not requested:
                self.limited_survey = (scene.data["id"], scene.data["revision"], room.room)
            followup = ("下一段路超过剩余行程。不要重复整间探索，先用 view_map 核对能到的站位，"
                        "没有可达的遗漏就如实说明覆盖范围。")
        elif current and current.get("partial") and not requested:
            followup = ("这里只完成了部分探索。先调用 view_map(room='%s') 核对这间房，选能补到遗漏的站位用 "
                        "explore(spots=[...]) 补拍。不可达就如实说明。" % room.room)
        else:
            followup = self.pending_room() or ("目标区域都看过后调用一次 reconstruct，按目标房间的物体表回答"
                                               if self.legacy else "目标区域都看过后，按目标房间的物体表回答，用 finish_task 收尾")
        stalled = why == DISTANCE_LIMIT and not full and not room.walked
        return dict(ok=not stopped and not stalled and (not requested or full), summary="%s，走了 %.1f 米，拍了 %d 张%s" % (
            summary, room.walked, count,
            ("，约 %.1f 米边界被家具挡住，走到哪都拍不到" % (hidden * CELL) if hidden >= LEAST else "") +
            ("，有 %d 扇门通向%s" % (len(doors), "、".join(dict.fromkeys(behind))) if doors else "")),
            here=self.title(self.standing_in() or room.room), rooms=self.brief_rooms(),
            unvisited=self.unvisited(),
            **self.inventory(room.room), reviews=room.reviews,
            doors=[door_info(d) for d in doors],
            images=[d["image"] for d in doors if d.get("image")][:3],
            next=followup)

    def final_coverage(self, ident, blocked=False):
        scene, robot = self.scene, self.robot
        spaces = scene.spaces()
        if not robot.located or not robot.pose or spaces.at(*robot.pose[:2]) != ident:
            return False
        area = mapview.coverage(robot, scene, scene.floor, spaces, ident)
        gaps = area.visible(area.gaps()[0], scene.trail)
        if (blocked and len(gaps) >= LEAST) or mapview.large_gap(gaps) or area.choose(trail=scene.trail) is not None:
            return False
        info = spaces.get(ident)
        info["explored"] = True
        info.pop("partial", None)
        scene.save()
        return True

    def at_door(self, door, spaces):
        """正对一扇门：拍照、标上编号、读门牌。"""
        r, scene = self.robot, self.scene
        packet = r.photo()
        pose = (r.pose_at(packet["at"]) or r.pose)[:3]
        rpy = (packet.get("telemetry") or {}).get("rpy") or [0., 0.]
        marked, crop = mark(base64.b64decode(packet["camera"]["jpeg"]), dict(x=pose[0], y=pose[1], yaw=pose[2], roll=rpy[0], pitch=rpy[1]),
                            scene.data["geometry"], r.sketch().floor_z, [door])
        image = "%s-%s" % (scene.data["id"], door["id"])
        write_private(scene.root / "frames" / (image + ".jpg"), marked)
        door["image"] = image
        self.events.images[image] = scene.root / "frames" / (image + ".jpg")
        file = scene.root / "frames" / (image + "-sign.jpg")
        write_private(file, crop)
        sign, cut = self.vision.sign(file)
        if (cut or not sign) and self.vision.provider != "script":
            # 门牌落在画面以外，或者只拍到半块。转向门框两侧补拍，露出半块的那侧先拍，不能靠猜测给房间命名。
            center = bearing(pose, (door["x"], door["y"]))
            for offset in ((.45, -.45) if cut < 0 else (-.45, .45)):
                r.check_halt()
                r.walk(degrees=math.degrees(wrap(center + offset - r.pose[2])))
                packet = r.photo()
                write_private(file, base64.b64decode(packet["camera"]["jpeg"]))
                sign, cut = self.vision.sign(file)
                if sign and not cut:
                    write_private(self.events.images[image], file.read_bytes())
                    break
        sign = None if cut else sign
        here = spaces.at(*pose[:2], reach=8)
        behind = spaces.get(next((k for k in door["rooms"] if k != here), door["rooms"][1]))
        if sign and behind and not behind["name"] and not self.room(sign, spaces.rooms):
            behind["name"] = sign
        self.events.emit("tool_progress", call=self.call, text="找到一扇门" + ("，门牌是“%s”" % sign if sign else "，没有看到门牌"), ratio=None,
                         image=image)

    def name_room(self, room, name):
        if self.recorder:
            raise ValueError("正在建图，请用 mark_place 记住当前位置")
        if not (self.naming and name.strip() in self.naming) and name.strip() != self.answering:
            raise ValueError("用户没有说哪一间叫“%s”，不能靠猜来命名。门牌由探索时的相机读取，读不到就问用户" % name)
        if not self.scene or not self.scene.data.get("rooms"):
            raise ValueError("还没有房间，先调用 explore")
        found, taken = self.room(room), self.room(name)
        if not found:
            raise ValueError(self.missing(room))
        if self.here and plain(name) == plain(self.here[1]):
            if not self.here_room:
                raise ValueError("无法确定用户说的“这里”是哪间房，请先核对所在房间")
            if found["id"] != self.here_room:
                raise ValueError("用户说的“这里”是任务开始所在的房间。请用 name_room，room 填 %s" % self.here_room)
        if taken and taken is not found:
            raise ValueError("已经有一间叫“%s”了" % name)
        found["name"] = name.strip()
        self.scene.save()
        return dict(summary="已把这间房记为“%s”" % found["name"], rooms=self.brief_rooms())

    def look(self):
        return dict(summary="已拍摄新画面", images=[self.events.photo(self.robot.photo())])

    def start_scan(self, label="室内地图"):
        if self.recorder:
            raise ValueError("已经在建图，请带狗走一遍")
        if self.robot.located and self.scene and self.scene.data["map"] == self.robot.status.get("map"):
            revision = self.robot.status.get("map_revision")
            self.harness.confirm("确认重新建图", "现在的地图能正常使用。重新建图后狗会失去当前定位，旧地图仍然保留。", force=True)
            self.harness.preflight("start_scan")
            if not self.robot.located or not self.on_map() or self.robot.status.get("map_revision") != revision:
                raise ValueError("地图或定位已变化，请重新确认建图")
        scene = Scene.create(self.config, label)
        self.robot.start_map()
        self.verified.clear()
        self.scene = scene
        self.recorder = Recorder(self.robot, scene, self.config, self.vision).start()
        deadline = time.monotonic() + 5
        while self.robot.pose is None and time.monotonic() < deadline:
            self.robot.check_halt()
            time.sleep(.1)
        if self.robot.pose is None:
            self.recorder.stop()
            self.recorder.close()
            self.recorder = None
            self.robot.cancel_map()
            self.scene = Scene.latest(self.config)
            raise ValueError("没有收到建图位姿，请检查雷达后重试")
        scene.place("起点", self.robot.pose)
        return dict(summary="已开始建图。请带狗走一遍，走完后通知我保存地图。")

    def mark_place(self, label):
        if not self.recorder or not self.robot.pose or label.strip() in ("起点", "终点"):
            raise ValueError("请在采集中为有位姿的中途地点命名，避开起点和终点")
        self.scene.place(label.strip(), self.robot.pose)
        return dict(summary="已记录地点“%s”" % label, place=self.scene.data["places"][-1])

    def finish_scan(self, label=None):
        r, scene = self.robot, self.scene
        if not self.recorder or not r.pose:
            raise ValueError("请等待建图位姿恢复")
        if not r.settle(seconds=.8):
            raise ValueError("请停稳后再保存")
        pose = r.pose
        self.progress("保存地图并在原地重定位")
        try:
            key, located, error = r.save_map(label or scene.data["label"])
        except BaseException:
            if not r.scanning:
                recorder, self.recorder = self.recorder, None
                recorder.stop()
                recorder.close()
            raise
        recorder, self.recorder = self.recorder, None
        recorder.stop()
        recorder.develop(self.progress)
        if r.fixes:
            scene.refit(*recorder.first, r.fixes)
        scene.place("终点", pose)
        if label:
            scene.data["label"] = label
        self.progress("读取平面图和雷达点云")
        self.save_index(recorder, key)
        spaces = scene.spaces()                 # 人带着走过的房间都算看过
        for key_ in {spaces.at(*p[:2]) for p in scene.trail} - {None}:
            spaces.get(key_)["explored"] = True
        self.remember()
        self.events.images.update(scene.images())
        if not located or not r.located or r.status.get("map") != key:
            raise ValueError("地图已保存，但未能确认原地定位。%s" % (error or "请核对已知地点并重新定位"))
        return dict(summary="已保存地图和 %d 张关键帧，已原地定位" % len(scene.frames), map=key,
                    **self.inventory(), next="还没有物体信息，接着调用 reconstruct" if self.legacy
                    else "地图已保存，可用 find_object 查找目标")

    def save_index(self, recorder, key):
        scene, r, live = self.scene, self.robot, recorder.index
        try:
            scene.save_map(key, r.refresh().get("map_revision"), *r.map_data(key))
            if live:
                from .object_index import update
                self.progress("按关键帧位姿更新物体位置")
                frames = scene.frames[recorder.first[0]:]
                depths = live.measure(frames, r.check_halt)
                predictions = live.ready(frames)
                missed = sum(f["file"] not in scene.previews for f in frames)
                status = update(scene, frames, predictions, depths, r.check_halt, missed)
                self.events.emit("index", call=self.call, **status)
                if missed:
                    self.events.emit("note", text="有 %d 张照片未及时识别，物体表可能不全。" % missed)
                scene.previews.clear()
        finally:
            recorder.close()

    def inventory(self, room=None):
        if self.legacy:
            return {}
        data = self.scene.data
        items = [o for o in data["objects"] if dispatch.confirmed(o) and (not room or o.get("room") == room)]
        return dict(objects=brief(items, data.get("rooms", [])), object_count=len(items),
                    index=data.get("index_status", {}))

    def saved(self):
        if self.recorder or not self.scene or not self.scene.floor:
            raise ValueError("请先完成建图并保存地图")
        return self.scene

    def reconstruct(self):
        from .recon import detect_early, index_objects, reconstruct
        scene = self.saved()
        pending = self.pending_room()
        if pending:
            return dict(ok=False, summary=pending, unvisited=self.unvisited(), next=pending)
        if scene.data.get("recon") and not scene.waiting:
            hint = ("没有新画面。不要重复重建，直接用 finish_task 汇报已有结果和遗漏。" if self.surveying else
                    "用户需要检查死角时可用 view_map 查看 spots。没有新照片就沿用当前重建。")
            return dict(summary="没有新画面，沿用上次结果", reused=True,
                        objects=brief(scene.data["objects"], scene.data.get("rooms", [])),
                        unvisited=self.unvisited(), next=hint)
        self.verified.clear()
        early = detect_early(scene, self.vision)
        try:
            info = reconstruct(scene, self.config, self.progress, self.robot.check_halt)
            fresh = len(scene.frames) - scene.data.get("indexed", 0)
            objects = index_objects(scene, self.vision, self.progress, self.robot.check_halt, early=early)
        finally:                             # 中途停止或失败，还没开始的就不用再识别
            for job in early.values():
                job.cancel()
        method = "VGGT" if info["method"] == "vggt" else "雷达投影"
        if info.get("fallback"):
            method = "VGGT " + info["fallback"] + "，改用" + method
        recon = {k: info[k] for k in ("method", "frames", "residual_m", "seconds", "area_m2", "depth_coverage",
                                      "rgbd_pairs", "rgbd_frames", "rgbd_used", "rgbd_lidar_mm") if k in info}
        if info.get("rgbd_pairs"):
            method += "（D435i 融入 %d/%d 张）" % (info.get("rgbd_used", info["rgbd_frames"]), info["rgbd_pairs"])
        focus = self.room(self.focus) if self.focus else None
        relevant = [o for o in objects if not focus or o.get("room") == focus["id"]]
        hint = "用户要看的房间都已经看过的话，用 finish_task 汇报；还没去看的接着 explore"
        spaces = scene.spaces()
        for ident in dict.fromkeys(spaces.names.values()):
            info_room = spaces.get(ident)
            if (focus and ident != focus["id"]) or not (info_room.get("explored") or info_room.get("partial")):
                continue
            area = mapview.coverage(self.robot, scene, scene.floor, spaces, ident)
            missed, weak = area.gaps()
            missed = area.visible(missed, scene.trail)
            partly = info_room.get("partial") or mapview.large_gap(missed)
            if partly or mapview.large_gap(weak):
                hint = ("%s还有未拍到或单一视角的区域，可先 view_map，再按用户需要决定用 explore 的 spots 补拍"
                        "或直接 finish_task 收尾%s。补拍后要重新 reconstruct" % (
                            self.title(ident), "，在 report 里说明没看全" if partly else ""))
                break
        if self.surveying and self.unfinished():
            hint = "还有部分区域没看完，用 finish_task 说明遗漏并询问是否继续，本轮不再重复建图。"
        elif self.surveying:
            hint = "用 finish_task 简述目标房间内所见和覆盖局限，不要为了重复的单视角区域反复建图。"
        if relevant and choosing_view(self.request):
            hint = FIND_NEXT + (" " + hint if "view_map" in hint else "")
        return dict(summary="%s重建完成，处理了 %d 张新画面，现在一共记得 %d 件物体" % (method, fresh, len(objects)), recon=recon,
                    room=focus and self.title(focus["id"]), objects=brief(relevant, scene.data.get("rooms", [])),
                    unvisited=self.unvisited(), reused=False,
                    images=[o["image"] for o in relevant[:3]],
                    next=hint)

    def find_location(self, query):
        """把误交给物体搜索的地名还原为已存地点。这里不发起导航。"""
        from . import conversation
        rows = dispatch.choices(self.scene, query)
        if not rows and query and query in self.request and hasattr(self.vision, "inspect"):
            rows = conversation.resolve(self, {"destination": query}, self.vision)
            self.robot.check_halt()
        places = [dict(id=r["id"], name=r.get("name") or query) for r in rows if "label" not in r]
        if not places:
            return
        if len(places) > 1:
            return dict(ok=False, needs_user=True, exhausted=True,
                        summary="有多处%s，请指定编号：%s" % (query, "、".join(p["id"] for p in places)))
        key = places[0]["id"]
        return dict(summary="地图上找到地点%s（%s）。" % (query, key), objects=[], target=key,
                    location=places[0], next="只有用户要求前往时才用 go_to，target 填 " + key)

    def find_object(self, query, room=None):
        self.stations.pop("a", None)
        scene = self.saved()
        query = query.strip()
        ids = re.findall(r"(?<![a-z0-9])[out]\d+(?![a-z0-9])", query, re.I)
        if len(ids) > 1:
            raise ValueError("请一次只查一个物体编号")
        if ids:
            query = ids[0]
        by_id = targets.ID.fullmatch(query)
        room = room or self.focus
        place = self.room(room) if room and not by_id else None
        items = self.matches(query, place and place["id"])
        if by_id and not items:
            raise ValueError("地图里没有编号 %s，未查阅照片" % query)
        if not items and place:
            items = self.matches(query)
        if not items and not by_id:
            location = self.find_location(query)
            if location:
                return location
        if not by_id and items and all(o.get("pending") for o in items):
            checked = []
            for item in items:
                self.robot.check_halt()
                if item in self.temporary or targets.corroborate(scene, self.vision, item):
                    checked.append(item)
            if not checked:
                return dict(ok=False, exhausted=True,
                            summary="没找到可核实的%s。旧图中的候选与照片不符，保留编号待核实，未前往。" % query)
            items = checked
        if not items and (query, room) not in self.searched:
            self.searched.add((query, room))
            items = targets.search(scene, self.vision, query, place and place["id"], self.robot.check_halt)
            for o in items:
                o["id"] = "t%d" % (1+len(self.temporary))
                self.temporary.append(o)
        if not items:
            # 照片已查完，不能把找物自行升级成一次新的探索任务。
            return dict(ok=False, exhausted=True, summary="物体表和抽查的画面里没找到%s。" % query)
        if not by_id and targets.category(query) in ("显示器", "笔记本电脑"):
            self.requested.update((o["id"], targets.category(query)) for o in items)
        item = items[0]
        self.events.images.update(scene.images())
        direct = self.direct(item)
        spots = [] if by_id and direct else self.object_spots(item)
        pose = self.robot.pose if self.robot.located and self.on_map() else None
        picture = mapview.render(scene, scene.floor, scene.spaces(), pose, items, spots, target=item, show_pending=True)
        self.offer("a", spots)
        return dict(summary="找到%s%s，在%s，%s" % (
                    item["label"], "等 %d 个" % len(items) if len(items) > 1 else "", self.title(item.get("room")) if item.get("room") else "地图上",
                    "只看到过一次，待核实，必须先在远处站位拍照核对才能靠近" if item.get("pending") and item.get("views", 1) == 1 else
                    "类别或位置待核实，必须先在远处站位拍照核对才能靠近" if not dispatch.confirmed(item) or
                    (not direct and not observation_only(self.request)) else
                    "位置可信" if item["certain"] else "位置待核实"),
                    objects=brief(items, scene.data.get("rooms", []), details=True), spots=spots,
                    images=[self.events.jpeg(picture)] + [o["image"] for o in items[:3]],
                    next=("到旁边用 go_to，target=%s，purpose=arrive，途中和到站会拍照核对。" % item["id"]) if direct else
                    VIEW_NEXT % item["id"] if spots else
                    "没有已核实的候选站位，请先确认定位或让 go_to 自动选位")

    def object_spots(self, item):
        if not self.robot.located or not self.on_map():
            return []
        self.robot.door_map = self.scene.data["map"], self.scene.data.get("doors", [])
        if not item.get("room") and not self.scene.spaces().at(item["x"], item["y"]):
            return []
        try:
            choices, _, _ = self.destinations(item["id"], None, None, None, "view")
        except ValueError:
            return []
        out = []
        for x, y, yaw in choices:
            if any(math.hypot(x-p["x"], y-p["y"]) < .55 for p in out):
                continue
            self.robot.check_halt()
            try:
                plan = self.robot.plan(x, y)
            except LinkError as error:
                if error.status in (400, 409, 422):
                    continue
                raise
            if (not self.scene.floor.clear_path(plan["path"], self.scene.trail)
                    or math.dist(plan["path"][-1], (x, y)) > .05):
                continue
            out.append(dict(id="a%d" % (len(out)+1), target=item["id"], purpose="view",
                            x=round(x, 4), y=round(y, 4), yaw=round(yaw, 3),
                            distance_m=round(math.hypot(x-item["x"], y-item["y"]), 2),
                            path_m=round(plan["length"], 2)))
            if len(out) == 5:
                break
        return out

    def matches(self, name, room=None):
        return targets.lookup(self.scene.data, name, room, self.temporary)

    def locate(self, place=None):
        scene = self.saved()
        if not place and self.robot.located and self.on_map():
            return dict(summary="已经定位好了", here=self.title(self.standing_in()))
        if place:
            mark = next((p for p in scene.data["places"] if place in (p["name"], p["id"])), None)
            if mark is None:
                raise ValueError("没有这个地点，已记录的有" + "、".join(p["name"] for p in scene.data["places"]))
        elif scene.data.get("pose"):
            mark = dict(zip(("x", "y", "yaw"), scene.data["pose"]), name="上次停下的地方")
        else:
            places = "、".join(p["name"] for p in scene.data["places"])
            return dict(ok=False, needs_user=True, summary="没有可靠的停下位置。请告诉我狗现在站在哪个已记录的地点？"
                        + ("可以选" + places + "。" if places else "这张图还没有记录地点。"))
        x, y, yaw = mark["x"], mark["y"], mark["yaw"]
        detail = "请确认狗已站在%s (%.2f, %.2f) 米，朝向地图 +X 轴逆时针 %.1f°。" % (
            mark["name"], x, y, math.degrees(yaw) % 360)
        self.harness.confirm("确认重定位初始位姿", detail, target=[x, y], force=True)
        self.harness.preflight("locate")
        if not self.robot.localize(scene.data["map"], x, y, yaw):
            raise ValueError("重定位未通过，请核对位置和朝向")
        status = self.robot.refresh()
        if status.get("map") != scene.data["map"] or not self.robot.located:
            raise ValueError("无法确认地图和位姿，请检查定位状态")
        scene.data["revision"] = status.get("map_revision")
        scene.save()
        return dict(summary="已在%s完成定位，狗没有移动" % mark["name"], pose=self.robot.pose,
                    next="定位只恢复当前位置。用户要去别处时，接着调用 go_to 导航")

    def walk(self, meters=None, degrees=None):
        detail = "向前 %.2f 米" % meters if meters else "向%s转 %.1f 度" % ("左" if degrees > 0 else "右", abs(degrees))
        self.harness.authorize("walk", distance=meters or 0., title="确认短距离移动", detail=detail)
        self.robot.check_halt()
        result = self.robot.walk(meters=meters, degrees=degrees)
        if result["reason"] != "done":
            if result["reason"] == "obstacle" and not self.robot.simulated:
                self.harness.block("obstacle")
            raise ValueError("%s（实际移动 %.2f 米，转了 %.0f 度）" % (
                "前方有障碍，请由人检查通道" if result["reason"] == "obstacle" else "移动超时，请核对停稳状态",
                result.get("moved_m", 0.), result.get("turned_deg", 0.)))
        return dict(summary=detail + "，已停稳", pose=self.robot.pose, **result)

    def robot_status(self):
        s = controls.status(self.robot.refresh())
        return dict(summary=controls.describe(s), **s)

    def set_light(self, level):
        if type(level) is not int or not 0 <= level <= 10:
            raise ValueError("机头灯亮度必须是 0 到 10 的整数")
        if not hasattr(self.robot, "light"):
            raise ValueError("当前驱动不支持控制机头灯")
        with self.light_lock:
            result = self.robot.light(level)
            actual = result.get("light")
            if type(actual) is not int or actual != level:
                raise ValueError("机头灯亮度读回不一致，无法确认")
            return dict(summary="机头灯已调到 %d 级" % level if level else "机头灯已关闭", light=actual)

    def set_avoidance(self, on):
        if not hasattr(self.robot, "avoid"):
            raise ValueError("当前驱动不支持原厂避障开关")
        if not on and not self.robot.simulated:
            self.harness.confirm("关闭原厂避障？", "雷达停障仍然生效。与原厂导航的联动尚未验证。", force=True)
            self.harness.preflight("set_avoidance")
        self.robot.check_halt()
        result = self.robot.avoid(on)
        if result.get("avoid") is not on:
            raise ValueError("原厂避障读回不一致，雷达停障仍然生效")
        return dict(summary="原厂避障已%s，雷达停障仍然生效。" % ("打开" if on else "关闭"), avoid=on)

    def stand_before_motion(self, name):
        if isinstance(self.robot, NativeRobot) and self.robot.status.get("posture") != "sitting":
            # 趴着时等用户明确要求站起。若遥控器已经站起，也不补发站起指令。
            self.robot.require_standing()
            return
        previous = self.robot.status.get("map")
        need_pose = self.robot.located or name == "go_to" or bool(previous)
        action = "rise-sit" if self.robot.status.get("posture") == "sitting" else "stand-up"
        self.events.emit("note", text="先站起来，核对姿态和定位后再出发。")
        self.harness.preflight("gesture")
        self.gesture(action, before_motion=True)
        deadline = time.monotonic() + 3.
        while True:
            self.robot.check_halt()
            status = self.robot.refresh()
            if previous and status.get("map") != previous:
                raise ValueError("站起后地图已变，未继续移动")
            if status.get("posture") == "standing" and (not need_pose or self.robot.located):
                return
            if time.monotonic() >= deadline:
                raise ValueError("站起后无法确认姿态或定位，请先核对位置")
            self.robot.halt.wait(.1)

    def space_for_gesture(self):
        """找同一区域内最近的完整空地，驱动仍在现场独立检查四周。"""
        if (not self.scene or not self.scene.floor or not self.robot.located or self.map_only
                or self.approach or self.attempts.pinned or dispatch.NEGATE.search(self.request)
                or re.search("这里|这儿|原地|就地|不动|别挪|不挪|不走|不离开", self.request)):
            return False
        floor = self.scene.floor
        x, y, yaw = self.robot.pose
        spaces = self.scene.spaces()
        area = spaces.at(x, y)
        if not area:
            return False
        points = []
        n = math.ceil(2.5 / floor.res)
        i, j = floor.index(x, y)
        for a in range(i-n, i+n+1):
            for b in range(j-n, j+n+1):
                point = floor.center(a, b)
                d = math.dist(point, (x, y))
                if (.2 < d <= 2.5 and floor.clearance(*point, .80)
                        and spaces.at(*point, reach=0) == area):
                    points.append((d, *point))
        choices = []
        for _, a, b in sorted(points):
            if all(math.dist((a,b), p[:2]) > .24 for p in choices):
                choices.append((a,b,yaw))
                if len(choices) >= 6:
                    break
        if not choices:
            return False
        self.events.emit("note", text="这里太窄，先到附近的空地，再用雷达核对四周。")
        self.drive(choices, "附近的空地", "前往", max_length=3.)
        return True

    def gesture(self, action, *, before_motion=False):
        goal = {"sit":"sitting", "lie-down":"lying"}.get(action, "standing")
        if self.robot.status.get("posture") == goal and action in {"sit", "lie-down", "stand-up", "rise-sit"}:
            return dict(summary="已经" + controls.POSTURE[goal], posture=goal)
        if self.recorder or self.robot.scanning:
            raise ValueError("正在建图，不能执行动作")
        if (isinstance(self.robot, NativeRobot) and action not in ("stand-up", "rise-sit", "recover")
                and self.robot.status.get("posture") != "sitting"):
            self.robot.require_standing()
        if (self.robot.status.get("posture") in ("lying","sitting") and
                action not in ("stand-up", "rise-sit", "recover")):
            self.stand_before_motion("gesture")
        self.harness.authorize("gesture", title="确认执行动作", detail=controls.GESTURES[action],
                               force=before_motion and isinstance(self.robot, NativeRobot))
        self.robot.check_halt()
        if action == "stand-up" and self.robot.status.get("posture") == "sitting":
            action = "rise-sit"
        elif action == "rise-sit" and self.robot.status.get("posture") == "lying":
            action = "stand-up"
        moved = False
        try:
            result = self.robot.gesture(action)
        except (LinkError, ValueError) as exc:
            if (action not in ("dance-1","dance-2","stretch","scrape") or "这里太窄" not in str(exc)
                    or not self.space_for_gesture()):
                raise
            self.harness.authorize("gesture", title="确认在空地执行动作", detail=controls.GESTURES[action])
            self.robot.check_halt()
            moved = True
            result = self.robot.gesture(action)
        if result is None:  # 老网关只报告占用状态，不推断传感器读数。
            self.harness.gesture_pending = True
            return self.confirm_standing(seated=goal == "sitting")
        posture, stable = result.get("posture"), result.get("settled") is True
        if posture != goal or self.robot.simulated and not stable:
            self.harness.gesture_pending = True
            raise ValueError("动作后未确认停稳，请现场检查")
        if posture == "standing" and not self.robot.simulated and (not stable or self.policy.get("confirm_standing", True)):
            self.harness.gesture_pending = True
            self.confirm_standing()
        return dict(summary=("已到附近空地，" if moved else "") + controls.GESTURES[action] + "完成，当前" + controls.POSTURE[posture],
                    posture=posture, settled=stable)

    def confirm_standing(self, seated=False):
        if not self.harness.gesture_pending and not self.robot.refresh().get("sport_pending"):
            raise ValueError("没有需要确认的动作")
        self.harness.confirm("请现场确认已坐稳" if seated else "请现场确认动作已结束、狗已站稳", "确认后才会解除动作占用。", force=True)
        self.robot.check_halt()
        if self.robot.refresh().get("sport_pending"):
            self.robot.gesture("sport-finished")
        self.harness.gesture_pending = False
        return dict(summary="已确认动作结束并解除占用")

    def pick(self, target):
        """按编号或名称找到唯一的物体、地点或房间。返回 (种类, 条目)。"""
        scene = self.scene
        exact = targets.ID.fullmatch(target)
        place = next((p for p in scene.data["places"] if p["id"] == target or
                      not exact and target == p["name"]), None)
        if place:
            return "place", place
        room = None if exact else self.room(target)
        if room:
            return "room", room
        intended = self.room(self.focus) if self.focus else None
        found = self.matches(target, intended["id"] if intended else None)
        if intended and (found and found[0].get("room") != intended["id"] or not found and self.matches(target)):
            raise ValueError("这个物体不在用户指定的房间里，请按房间查找目标")
        if len(found) > 1:
            raise ValueError("有 %d 个%s，请改用编号指定一个：%s" % (
                len(found), target, "、".join("%s（%s）" % (o["id"], self.title(o["room"]) if o.get("room") else o["label"]) for o in found[:8])))
        if not found:
            raise ValueError("没有叫“%s”的目标。物体先用 find_object 查找，房间先用 explore 探索" % target)
        return "object", found[0]

    def destinations(self, target, x, y, yaw, purpose):
        scene, start = self.saved(), self.robot.pose
        floor = scene.floor
        kind, item = self.pick(target) if target else ("point", None)
        if x is not None and kind in ("place", "room"):
            raise ValueError("只有物体目标能同时指定站位坐标")
        if kind == "room":
            if self.standing_in() == item["id"]:
                raise ValueError("已经在%s里了" % self.title(item["id"]))
            spot = floor.nearest_open(item["x"], item["y"], 1.5)
            if not spot:
                raise ValueError("%s里没有找到能站的地方，先 explore 它" % self.title(item["id"]))
            return [(*spot, bearing(start, spot))], None, None
        if kind != "object":
            if item:
                x, y = item["x"], item["y"]
            cell = floor.value(x, y)
            if cell == UNKNOWN and not floor.blind_spot(x, y, start[:2], scene.trail):
                raise ValueError("目标在已知地图之外，先用 explore 把那边看过")
            if cell not in (FREE, UNKNOWN):
                raise ValueError("目标不是可通行区域，请换一个位置")
            return [(x, y, item["yaw"] if item else yaw if yaw is not None else bearing(start, (x, y)))], None, None
        explicit = (x, y) if x is not None else None
        x, y = item["x"], item["y"]
        if targets.conflicting_device(item, self.expected(item)):
            raise ValueError("地图上的%s不是要找的%s，未前往。" % (item["label"], self.expected(item)))
        intended = self.room(self.focus) if self.focus else None
        if intended and item.get("room") != intended["id"]:
            raise ValueError("这个物体不在用户指定的房间里，请按房间查找目标")
        if purpose == "arrive" and self.near == item["id"] and observation_only(self.request):
            raise ValueError(OBSERVED)
        if purpose == "arrive" and item["id"] not in self.verified and (explicit or not self.direct(item)):
            raise ValueError("请先用 purpose=view 在能看见目标的距离拍照核对，再走近")
        evidence = {v["image"] for v in item["evidence"]}
        frames = [f for f in scene.frames if f["image"] in evidence]
        visible_at = self.visible_from(item, frames[0])
        support = scene.support(item)
        spaces = scene.spaces()
        room_id = item.get("room") or spaces.at(x, y)

        def fits(spots):                        # 站在同一间房里，不隔着薄墙凑过去
            return [p for p in spots if not room_id or spaces.at(*p) == room_id]
        near = max(1., visible_at + .32)
        if explicit:
            if floor.value(*explicit) != FREE or not floor.safe[floor.index(*explicit)]:
                raise ValueError("站位不可通行或离障碍太近，请换一个位置")
            if not room_id or not fits([explicit]):
                raise ValueError("站位和物体不在同一房间，请换一个位置")
            low, high = (near, near + .8) if purpose == "view" else (.48, .95)
            if not low <= math.dist(explicit, (x, y)) <= high:
                raise ValueError("站位距离不合适，请选离物体 %.2f 到 %.2f 米的位置" % (low, high))
            if not floor.sees(explicit, (x, y), support=support):
                raise ValueError("站位看不到目标，请换一个角度")
            if yaw is not None and abs(wrap(yaw - bearing(explicit, (x, y)))) > math.radians(20):
                raise ValueError("站位朝向偏离目标，请省略 yaw 自动对准")
        if purpose == "view":
            spots = [explicit] if explicit else fits(floor.standing((x, y), near, near + .8, near + .25, start, 80, support))
            used = self.tried.get(item["id"], [])
            if len(used) >= (2 if targets.reliable(item) else 1):
                raise ValueError("换过角度仍认不出这个目标，请换一个候选或告诉用户核对失败")
            spots = [p for p in spots if all(math.dist(p, u) > .6 for u in used)]
            # 优先从曾看见目标的方向接近，避免走到屏幕后面。
            areas = {v["image"]: (v["box"][2]-v["box"][0]) * (v["box"][3]-v["box"][1])
                     for v in item["evidence"]}
            spots.sort(key=lambda spot: min(math.dist(spot, (f["x"], f["y"])) - 45 * areas[f["image"]]
                                            for f in frames))
        elif not explicit:
            prefer = (self.policy["arrive_distance"] if item["id"] in self.verified else
                      min(.94, max(self.policy["arrive_distance"], visible_at+.10)))
            # 有安全格不代表能走到。按规划需要逐圈生成，近处可达时不计算外圈。
            def rings():
                yield floor.standing((x, y), .48, max(.95, prefer+.04), prefer, start, support=support)
                yield floor.standing((x, y), .95, OBJECT_REACH, .95, start, 80, support,
                                     refine=True, anchor=scene.depth_anchor(item))
                # 仍按实际距离判断到达，超出范围只能报告最近可达位置。
                yield scene.approach_stations(item, start[:2], far=3.)

            def approaches():
                seen = set()
                for ring in rings():
                    for a, b in fits(ring):
                        if (a, b) not in seen:
                            seen.add((a, b))
                            yield a, b, bearing((a, b), (x, y))
                if not seen:
                    raise ValueError("目标周围没有能站又看得见它的空地")

            return approaches(), item, visible_at
        else:
            spots = [explicit]
        if not spots:
            raise ValueError("目标周围没有%s能站又看得见它的空地" % ("别的" if purpose == "view" and self.tried.get(item["id"]) else ""))
        return [(a, b, bearing((a, b), (x, y))) for a, b in spots], item, visible_at

    def visible_from(self, item, frame):
        """离物体多远，它才不会高出画面上沿。"""
        geom = self.scene.data["geometry"]
        upper = Camera(geom).view_limits(frame["w"], frame["h"])[0]
        return geom["camera_forward"] + max(.0, item["z"] - self.scene.floor.floor_z - geom["camera_height"]) / max(.01, math.tan(upper))

    def change_destination(self, text, ticket=None):
        """仅给仿真的自主导航换终点。检查完成前旧路线继续，停车不等本锁。"""
        r = self.robot
        leg = self.current_leg
        if (not leg or not r.simulated or self.policy["confirm"] != "none" or self.stationary_only
                or not hasattr(r, "retarget") or self.redirected or self.recorder or self.surveying):
            return False
        rows = dispatch.resolve(self.scene, text)
        if len(rows) != 1:
            return False
        key = rows[0]["id"]
        probe = copy.copy(self)
        probe.request, probe.focus, probe.near = text, None, None
        probe.verified, probe.requested = set(), {}
        kind,item = probe.pick(key)
        if kind == "object" and not probe.direct(item):
            return False
        choices,obj,visible = probe.destinations(key,None,None,None,"arrive")
        for x,y,yaw in choices:
            r.check_halt()
            try:
                plan = r.plan(x,y)
            except LinkError:
                r.check_halt()
                continue
            if not self.scene.floor.clear_path(plan["path"],self.scene.trail):
                continue
            with self.change_lock:
                status = r.refresh()
                if (self.current_leg is not leg or self.redirected or not r.located or not self.on_map()
                        or self.version() != leg[0] or status.get("map_revision") != leg[0][2]
                        or not r.online or status.get("motion_enabled") is not True
                        or status.get("control") not in ("free","mine") or status.get("manual_busy")
                        or status.get("sport_pending") or self.harness.gesture_pending
                        or self.harness.moves >= self.policy["max_moves_per_task"]
                        or type(status.get("battery_percent")) not in (int,float)
                        or not status["battery_percent"] >= self.policy["min_battery"]):
                    return False
                r.check_halt()
                if ticket is not None and ticket != self.harness.epoch:
                    return False
                r.retarget(x,y,yaw)  # 驱动在切换锁内核对剩余里程、路段、姿态及实时障碍
                self.harness.moves += 1
                name = item.get("label") or item.get("name") or key
                self.redirected = dict(key=key, name=name, text=text, yaw=yaw, obj=obj, visible=visible)
                self.request, self.focus, self.near = text, None, None
                self.attempts = dispatch.Attempts()
                self.attempts.pinned = key
                self.verified.clear()
                self.requested.clear()
                self.proofs.clear()
                self.approach = approach_request(text)
                self.plan(["改去"+name,"核对到达"],0)
                self.events.emit("retarget", target=key,text=text)
                self.events.emit("note", text="已改道，正在前往"+name)
                return True
        return False

    def drive(self, choices, name, title, sight=None, *, max_length=None, changeable=False):
        """依次试这些站位，走到第一个到得了的。路上的障碍由驱动绕开，绕不过去再换站位。"""
        r, scene = self.robot, self.scene
        r.door_map = scene.data["map"], scene.data.get("doors", [])

        def same_map():
            status = r.status
            return (status.get("map") == scene.data["map"] and scene.data["revision"] is not None
                    and status.get("map_revision") == scene.data["revision"])
        if not same_map():
            raise ValueError("地图或版本已变化，请先核对定位和地图")
        blocked = None
        attempts = 0
        for a, b, angle in choices:
            if attempts >= 6:
                break
            r.check_halt()
            start = r.pose
            if not start or not same_map():
                raise ValueError("地图或位置已变化，请重新规划")
            try:
                plan = r.plan(a, b, sight=sight) if sight else self.preview.get(self, a, b) or r.plan(a, b)
                path = plan["path"]
                if max_length is not None and plan["length"] > max_length:
                    continue
                if (len(path) < 2 or math.dist(path[0], start[:2]) > .05 or
                        math.dist(path[-1], (a, b)) > .05 or not scene.floor.clear_path(path, scene.trail)):
                    continue
            except LinkError as error:
                if error.status not in (400, 409, 422) and not any(word in str(error) for word in ("路径", "障碍", "不可达")):
                    raise
                continue
            attempts += 1   # 只统计通过规划和路径复核、准备实际出发的站位
            self.harness.authorize("go_to", title="确认导航", detail="%s%s，计划行走 %.2f 米" % (title, name, plan["length"]),
                                   distance=plan["length"], target=[a, b], path=path)
            # 刚重定位完，位姿几秒内还会收敛二十多厘米（2026-12-24 18:50）。出发时会从当时的位置重新规划，只拦真的换了地方。
            if not same_map() or not r.pose or math.dist(start[:2], r.pose[:2]) > .30:
                raise ValueError("地图或位置已变化，请重新规划")
            self.goal = dict(target=[a, b], path=path)

            def update(status=None, *args, **kwargs):
                destination = self.redirected["name"] if self.redirected else name
                if isinstance(status, dict):
                    if status.get("recovery"):
                        self.events.emit("recovery", call=self.call, **status["recovery"])
                        return self.progress("在门 %s 停滞，%s" % (status["recovery"]["door"], status["recovery"]["action"]))
                    self.goal = status.get("goto") or self.goal
                    if status.get("detours"):
                        return self.progress("前面有障碍，正在绕过去，还是去" + destination)
                self.progress("正在前往" + destination)
            limit = plan["length"] + self.policy["max_path_m"] - self.harness.distance
            try:
                r.check_halt()
                with Watch(self, title + name):
                    options = {"limit": limit} if r.explores else {}
                    if sight:
                        options["sight"] = sight
                    with self.change_lock:
                        if changeable:
                            self.current_leg = self.version(), self.call
                    try:
                        result = r.goto(a, b, angle, progress=update, timeout=300, **options)
                    finally:
                        with self.change_lock:
                            self.current_leg = None
                            if self.redirected:
                                angle = self.redirected["yaw"]
            except Reconsider:
                self.remember()
                raise
            except Blocked as error:
                if (not (r.simulated or getattr(r, "reroutes", False) is True)
                        or getattr(error, "narrow", False) or self.redirected):
                    raise
                if not r.settle(.6, 4.):
                    raise LinkError("绕障后无法确认停稳，请用遥控器接管") from error
                if blocked is not None and r.pose and math.dist(r.pose[:2], start[:2]) < .1:
                    raise ValueError("换站位后仍在同一处被挡住，已停止尝试。%s" % error) from error
                blocked = error                                      # 换一个站位再试
                continue
            except (LinkError, TimeoutError) as error:
                if not r.online or "连接中断" in str(error) or isinstance(error, TimeoutError):
                    raise LinkError("导航途中失去连接，狗可能仍在走，请用遥控器接管") from error
                raise
            finally:
                self.goal = None
            break
        else:
            if blocked:
                raise ValueError("去%s的路被挡住了，换了站位也过不去：%s" % (name, blocked))
            raise ValueError("地图内没有去%s的路径" % name)
        if not result["stopped"]:
            raise LinkError("无法确认停稳，请用遥控器接管")
        self.harness.distance += max(0., result.get("length", 0.) - plan["length"])
        distance = result["error_m"]
        heading = abs(math.degrees(wrap(result["pose"][2] - angle)))
        text = "位置误差 %.3f 米，朝向误差 %.1f°" % (distance, heading)
        if not (0 <= distance <= .4 and heading <= 20):
            raise ValueError("停稳后偏差过大，%s，请现场核对" % text)
        self.remember()
        if result.get("detours"):
            text += "，途中绕开了 %d 次障碍" % result["detours"]
        return result, text

    def expected(self, item):
        for pattern, label in ((targets.LAPTOP, "笔记本电脑"), (targets.MONITOR, "显示器")):
            if pattern.search(self.request):
                return label
        return self.requested.get(item["id"], item["label"])

    def direct(self, item):
        if not targets.reliable(item) or observation_only(self.request):
            return False
        expected = self.expected(item)
        return not targets.conflicting_device(item, expected) and any(
            targets.compatible(v, expected) for v in targets.labels(item))

    def beside(self, item, pose):
        if not (pose and self.robot.located and self.on_map() and
                self.robot.status.get("map_revision") == self.scene.data["revision"]):
            return False
        point = (item["x"],item["y"])
        return (math.dist(pose[:2],point) < OBJECT_REACH
                and abs(math.degrees(wrap(pose[2]-bearing(pose,point)))) <= 35
                and (not item.get("room") or item["room"] == self.standing_in()))

    def arrival_report(self, item):
        name = item["label"] + "（" + item["id"] + "）"
        where = ("已经在" if self.already == item["id"] else "已到达") + name + "旁边，已停稳。"
        if self.by_map == item["id"]:
            return where + "照片里没认出它，按地图位置到达。"
        return where + "已用抵达时的照片核对目标。"

    def map_arrival(self, item, packet, result, verify=None, error_text=""):
        """已确认且名称相符的目标。只核对一次到站照片，照片不替代定位、停稳和朝向。"""
        key = item["id"]
        verify = verify or targets.Verification(self, item, self.expected(item))
        image, proof = verify.finish(packet, result["pose"])
        self.robot.check_halt()
        if not self.direct(item) or not self.beside(item, result["pose"]):
            raise ValueError("无法确认已在目标旁边，请检查定位、朝向和地图。")
        self.near, self.arrived = None, key
        if result.get("already"):
            self.already = key
        if proof:
            self.verified.add(key)
            self.proofs[key] = result["proof"] = proof
        if not proof or proof["phase"] != "arrival":
            self.by_map = key
        return dict(summary=self.arrival_report(item) + error_text, images=[image],
                    verified=bool(proof), by_map=self.by_map == key,
                    next="已到旁边，无需补拍。没有别的事就用 finish_task 收尾，target 填 " + key, **result)

    def go_to(self, target=None, x=None, y=None, yaw=None, purpose=None, spot=None):
        if spot:
            point = self.station(spot)
            x, y = point["x"], point["y"]
            if "target" in point:
                if target and self.pick(target)[1]["id"] != point["target"]:
                    raise ValueError("观察站位与物体不匹配，请重新 find_object")
                target = point["target"]
                if purpose == "arrive":
                    raise ValueError("观察站位只供 view 使用，靠近时请去掉 spot")
                purpose = "view"
            else:
                scene = self.saved()
                if (scene.spaces().at(x, y, reach=0) != point["room"] or scene.floor.value(x, y) != FREE
                        or not scene.floor.safe[scene.floor.index(x, y)]):
                    raise ValueError("站位不可用，请重新 view_map")
                if not target:
                    yaw = point["yaw"]
        purpose = purpose or "arrive"
        self.already = self.by_map = None
        if purpose == "arrive" and target and x is None and not spot:
            kind, current = self.pick(target)
            if kind == "room" and self.standing_in() == current["id"]:
                # 上一站可能就是房间里的起点，仍要核对地图版本和停稳状态。
                self.saved()
                status = self.robot.refresh()
                if not self.robot.settle(.5, 3.):
                    raise LinkError("无法确认停稳，请用遥控器接管")
                if status.get("map_revision") != self.scene.data["revision"] or self.standing_in() != current["id"]:
                    raise ValueError("无法确认已在目标房间，请检查定位和地图。")
                self.arrived = self.already = current["id"]
                return dict(summary="已在%s内停稳。" % self.title(self.arrived),
                            stopped=True, pose=self.robot.pose, already=True)
            if kind == "object" and self.direct(current) and self.beside(current, self.robot.pose):
                if not self.robot.settle(.5, 3.):
                    raise LinkError("无法确认停稳，请用遥控器接管")
                if not self.beside(current, self.robot.pose):
                    raise ValueError("定位或地图已变化，无法确认仍在目标旁边。")
                return self.map_arrival(current, self.robot.photo(),
                                        dict(stopped=True, already=True, pose=self.robot.pose))
        if self.stationary_only:
            raise ValueError("当前位置的目标不能核实，未移动，请指定房间。")
        choices, obj, visible_at = self.destinations(target, x, y, yaw, purpose)
        self.arrived = None
        name = obj["label"] if obj else target or "(%.2f, %.2f)" % (x, y)
        if target and not obj and self.room(target):
            name = self.title(self.room(target)["id"])
        verify = (targets.Verification(self, obj, self.expected(obj))
                  if obj and purpose == "arrive" and self.direct(obj) and obj["id"] not in self.verified else None)
        with verify or contextlib.nullcontext():
            result, error_text = self.drive(choices, name, "到远处核对" if purpose == "view" else "前往",
                                            changeable=purpose == "arrive" and bool(target))
        if self.redirected:
            for *_, job in verify.shots if verify else ():
                job.cancel()
            obj,visible_at = self.redirected["obj"],self.redirected["visible"]
            target = self.redirected["key"]
            verify = targets.Verification(self,obj,self.expected(obj)) if obj else None
        if obj and purpose == "view":
            self.proofs.pop(obj["id"], None)
            self.verified.discard(obj["id"])
            self.near = None
        packet = (targets.view_packet(self.robot) if obj and purpose == "view" else self.robot.photo())
        if obj and purpose == "arrive" and math.dist(result["pose"][:2],(obj["x"],obj["y"])) >= OBJECT_REACH:
            image = self.events.photo(packet)
            return dict(self.incomplete("最近的可达站位仍在目标范围外", obj["id"]), images=[image])
        if obj and purpose == "arrive" and self.direct(obj):
            return self.map_arrival(obj, packet, result, verify, error_text)
        image = self.events.photo(packet)
        visible = verified = None
        summary = ("已在远处观察点停稳，%s，已拍照" if obj and purpose == "view" else "已到达并停稳，%s，已拍照") % error_text
        if obj:
            visible = math.dist(result["pose"][:2], [obj["x"], obj["y"]]) >= visible_at
            if purpose == "arrive":
                verified = obj["id"] in self.verified
                self.near, self.arrived = None, obj["id"]
                result["next"] = "已在%s旁边。没有别的事就用 finish_task 收尾，target 填 %s" % (obj["label"], obj["id"])
                if not visible:
                    summary += "。已靠近目标，目标可能在画面上沿之外"
            elif purpose == "view":
                verified = self.sees(image, self.expected(obj), obj, packet, result["pose"])
                summary += "。已从照片核对目标" if verified else "。未能从照片核对目标"
                if verified:
                    self.verified.add(obj["id"])
                    self.proofs[obj["id"]] = result["proof"] = dict(target=obj["id"], phase="view", image=image,
                                                                     label=self.expected(obj))
                    self.near = obj["id"]
                    result["next"] = OBSERVED if observation_only(self.request) else VERIFIED_NEXT
                else:
                    tried = self.tried.setdefault(obj["id"], [])
                    tried.append(result["pose"][:2])
                    if self.attempts.device:
                        result["next"] = "这个候选未通过类别核对，不靠近。"
                    elif len(tried) < 2 and targets.reliable(obj):
                        result["next"] = RETRY_NEXT
                    else:
                        summary += "。已停下，请人工确认目标。"
                        result.update(next="核对失败，已经停下，等待人决定。", needs_user=True)
        elif target:
            self.arrived = self.pick(target)[1]["id"]
        return dict(summary=summary, images=[image], expected_visible=visible, verified=verified, **result)

    def sees(self, image, label, item=None, packet=None, pose=None):
        """这张照片里认不认得出它。"""
        calibrated = item and isinstance(packet, dict) and packet.get("camera", {}).get("w")
        p = targets.projection(self.scene, item, pose, packet) if calibrated else None
        found = targets.read(self.vision, self.events.images[image], label, p)
        if calibrated:
            found = [o for o in found if targets.aligned(o["box"], p, packet["camera"])]
            hits = [o for o in found if targets.compatible(o["label"], label)]
            if len(hits) == 1:
                targets.remeasure(self, item, hits[0], packet, image)
        return any(targets.compatible(o["label"], label) for o in found)

    def incomplete(self, reason, target=None):
        message = "未完成。" + reason.strip().rstrip("。") + "。"
        pose = self.robot.pose
        if self.scene and pose and self.robot.located and self.on_map():
            here = self.standing_in()
            if here:
                message += "当前在%s。" % self.title(here)
            if target:
                try:
                    kind, item = self.pick(target)
                except ValueError:
                    pass
                else:
                    if kind == "object":
                        d = math.dist(pose[:2], (item["x"],item["y"]))
                        message += "距%s标点 %.2f 米。" % (item["label"],d)
                        if d >= OBJECT_REACH:
                            message += "还差 %.2f 米才能进入 %.1f 米范围。" % (d-OBJECT_REACH, OBJECT_REACH)
        return dict(ok=False, incomplete=True, summary=message, report=message)

    def finish_task(self, report, target=None, completed=True):
        """程序逐项核对，通过了才让任务结束。"""
        if not completed or (self.attempts.reason and not self.arrived and
                             re.search("无法|不能|没能|未完成|未能|没法|过不去|靠不近|到不了", report)):
            return self.incomplete(self.attempts.reason or report, self.attempts.pinned or self.near or target)
        unvisited = self.unvisited()
        pending = self.next_room()
        if pending:
            return dict(ok=False, summary=pending, next=pending, unvisited=unvisited)
        return dict(self._finish(report, target), unvisited=unvisited)

    def _finish(self, report, target):
        scene, r = self.scene, self.robot
        if self.recorder:
            raise ValueError("还在建图，先调用 finish_scan 保存")
        if self.unfound():
            self.asked = self.focus          # 如实说没找到也算收尾，不能逼模型去猜。已知事实由程序补上
            if self.unfinished():
                return dict(summary="已汇报未完成区域", images=[], report=self.partial_report())
            return dict(summary="没有找到%s的门牌，已请用户确认" % self.focus, images=[], report="%s\n\n（没有读到%s的门牌。看到的房间有%s。请告诉我哪一间是%s。）" % (
                report.strip(), self.focus, "、".join(self.title(r["id"]) for r in self.scene.data["rooms"]), self.focus))
        pending = self.pending_room()
        if pending:
            raise ValueError(pending)
        waiting = scene.waiting if self.legacy and scene and scene.floor else 0
        if waiting:
            raise ValueError("还有 %d 张新画面没重建，先调用 reconstruct，再汇报里面有什么" % waiting)
        item = self.near and next((o for o in scene.data["objects"] + scene.data.get("pending", [])
                                   if o["id"] == self.near), None)
        if item and needs_arrival(self.request, target):
            if observation_only(self.request):
                raise ValueError(OBSERVED)
            raise ValueError("只在远处核对过%s，还没到旁边。要走近请 go_to，target=%s，purpose=arrive。"
                             "只需看一眼时不填 target，按照片汇报" % (item["label"], item["id"]))
        if self.approach and not self.by_map and self.arrived not in self.verified and (
                not self.arrived or self.pick(self.arrived)[0] == "object"):
            raise ValueError("还没到核对过的目标旁边，请先拍照核对并走近。无法完成时直接告诉用户原因")
        checks, images = [], []
        target = target or self.arrived
        if target:
            self.saved()
            status = r.refresh()
            if not r.located or not self.on_map() or status.get("map_revision") != scene.data["revision"]:
                raise ValueError("定位或地图版本已变化，没法核对是否到了")
            if status["state"] not in ("idle", "teaching", "completed") or not r.settle(.5, 3.):
                raise LinkError("无法确认停稳，请用遥控器接管")
            kind, item = self.pick(target)
            pose = r.pose
            if kind == "room":
                if self.standing_in() != item["id"]:
                    raise ValueError("狗现在在%s，还没到%s" % (self.title(self.standing_in()), self.title(item["id"])))
                checks.append("狗在%s里" % self.title(item["id"]))
                if self.already == item["id"]:
                    report = "已经在%s内，已停稳。" % self.title(item["id"])
            else:
                far = math.dist(pose[:2], (item["x"], item["y"]))
                off = abs(math.degrees(wrap(pose[2] - bearing(pose, (item["x"], item["y"]))))) if kind == "object" else 0.
                if (far >= OBJECT_REACH if kind == "object" else far > .5):
                    raise ValueError("离%s还有 %.1f 米，没有到旁边" % (item.get("label") or item["name"], far))
                checks.append("距离 %.2f 米" % far)
                if kind == "object" and off > 35:
                    raise ValueError("到了旁边，但没有朝向%s，差 %.0f 度，用 walk 转过去" % (item["label"], off))
            if kind == "object":
                if item.get("room") and item["room"] != self.standing_in():
                    raise ValueError("不在目标所在的房间内，请先进入房间再核对")
                checks.append("朝向差 %.0f 度" % off)
                if self.by_map == item["id"] and self.arrived == item["id"]:
                    if not self.direct(item):
                        raise ValueError("地图目标已变化，不能按原标点确认到达。")
                    checks.append("照片里没认出它，按地图位置到达")
                    report = self.arrival_report(item)
                elif item["id"] in self.proofs and self.arrived == item["id"] and self.proofs[item["id"]]["phase"] != "view":
                    images.append(self.proofs[item["id"]]["image"])
                    checks.append("已用%s照片核对目标" % ("途中" if self.proofs[item["id"]]["phase"] == "enroute" else "抵达时"))
                    if self.proofs[item["id"]]["phase"] == "arrival":
                        report = self.arrival_report(item)
                elif far >= self.visible_from(item, next(f for f in scene.frames if f["image"] == item["evidence"][0]["image"])):
                    images.append(self.events.photo(r.photo()))
                    seen = self.sees(images[0], item["label"])
                    checks.append("照片里%s" % ("认得出它" if seen else "没认出它"))
                    if not seen and item["id"] not in self.verified:
                        raise ValueError("走到了，但照片里没认出%s，换个位置再核对" % item["label"])
                elif item["id"] in self.verified:
                    checks.append("离得近，它高出画面，刚才在远处拍照核对过")
                else:
                    raise ValueError("目标太近且尚未核对，请先用 purpose=view 拍照核对")
            else:
                images.append(self.events.photo(r.photo()))
        incomplete = self.partial_report()
        if incomplete:
            return dict(summary="已汇报部分观察，房间尚未看完", images=images, report=incomplete)
        if self.steps:
            self.steps["done"] = len(self.steps["steps"])
        return dict(summary="已核对完成" + "：" + "，".join(checks) if checks else "已完成", images=images, report=report.strip())

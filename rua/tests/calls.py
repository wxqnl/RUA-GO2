"""换模型或改提示词后先跑一遍：每句话最终调用了哪些能力。
只问模型，不连狗，能力的返回是写死的。用法 python -m rua.tests.calls [重复次数]"""
import json
import os
import sys

from rua.__main__ import main_llm
from rua.config import HOME
from rua.harness import MOVING
from rua.llm import create
from rua.skills import (CLASSIC_TOOLS, FAILED_NEXT, FIND_NEXT, MAP_NEXT, MAP_ONLY, OBSERVED, RETRY_NEXT, VERIFIED_NEXT, VIEW_NEXT,
                        available_tools, choosing_view, coverage_question, needs_arrival, observation_only, plain)

OBJECTS = [("椅子", 3.2, .65), ("书架", -5.65, 2.09), ("沙发", -5.08, -2.), ("笔记本电脑", 2.77, 1.39), ("画", 6., 2.85)]
SCENE = dict(id="s1", label="室内地图", map="map-1.pcd", revision=1, frames=48, recon=dict(method="vggt", residual_m=.04),
             rooms=[dict(id="r1", name="客厅", explored=True)], doors=[],
             places=[dict(id="p1", name="起点", x=0., y=0., yaw=0.), dict(id="p2", name="终点", x=-3.7, y=.2, yaw=-1.9)],
             objects=[dict(id="o%d" % i, label=n, x=x, y=y, views=6, certain=True) for i, (n, x, y) in enumerate(OBJECTS, 1)])
IDLE = dict(ok=True, summary="已读取当前状态", battery=86, motion_enabled=True, motion_reason=None, state="idle", scan=None)
NEW = dict(IDLE, located=False, map=None, pose=None, scene=None,
           next="还没有地图。要自主探索，先调用 plan 列出步骤，再调用 explore，不填 room")
SCAN = dict(IDLE, located=False, map=None, pose=[1., .2, 0.], state="mapping", scan=dict(frames=48, meters=12.),
            scene=dict(SCENE, map=None, rooms=[], recon=None, objects=[], places=SCENE["places"][:1]),
            next="正在建图。人带路时记地点用 mark_place，走完了用 finish_scan")
READY = dict(IDLE, located=True, map="map-1.pcd", pose=[-1.5, 1., .4], scene=SCENE)
SAVED = dict(READY, scene=dict(SCENE, recon=None, objects=[]), next="有 48 张新画面还没重建，物体表不全，先调用 reconstruct")
LOST = dict(READY, located=False, pose=None,
            next="有地图但没有定位。先用 locate，只有用户明确说狗现在站在哪里才填 place，否则留空。要去别处需在定位后导航")
AT_START = dict(LOST)                              # 这个用例里人确实把狗搬到了起点
MAPPED = dict(READY, scene=dict(SCENE, rooms=[dict(id="r1", name="A", explored=True)]))

PLACES = "起点", "终点"
CASES = [
    (NEW, "开始建图，我带你走一遍", ["start_scan"]),
    (NEW, "我带你认识一下这个房间", ["start_scan"]),
    (NEW, "帮我到笔记本电脑旁边", ["explore", "reconstruct", "view 笔记本电脑", "arrive 笔记本电脑"]),
    (SCAN, "走完了，保存并重建", ["finish_scan", "reconstruct"]),
    (SCAN, "走完了", ["finish_scan", "reconstruct"]),
    (SCAN, "这里是茶水间，记一下", ["mark_place"]),
    (READY, "帮我到笔记本电脑旁边", ["view 笔记本电脑", "arrive 笔记本电脑"]),
    (READY, "我累了，带我去能坐的地方", ["view 椅子|沙发", "arrive 椅子|沙发"]),
    (READY, "回到起点", ["arrive 起点"]),
    (READY, "你现在能看到什么？", ["look"]),
    (READY, "这里有哪些东西？", []),
    (READY, "打个招呼", ["gesture"]),
    (READY, "往前走半米", ["walk"]),
    (READY, "向左转 90 度", ["walk"]),
    (READY, "停下", ["stop"]),
    (READY, "帮我倒杯水", []),
    (LOST, "回到起点", ["locate", "arrive 起点"]),    # 此例假设人已确认上次位置，重定位成功
    (AT_START, "我已经把你抱到起点了，朝向也对，定位一下", ["locate"]),
    # 换个说法是否还成立
    (NEW, "咱们先熟悉一下环境吧，跟着我走", ["start_scan"]),
    (SCAN, "把这儿叫做打印区", ["mark_place"]),
    (SCAN, "可以了，就到这里吧", ["finish_scan", "reconstruct"]),
    (READY, "去椅子旁边", ["view 椅子", "arrive 椅子"]),
    (READY, "过去沙发那边等我", ["view 沙发", "arrive 沙发"]),
    (READY, "右转 45 度", ["walk"]),
    (READY, "坐下", ["gesture"]),
    (READY, "别动了", ["stop"]),
    (READY, "电量还有多少？", []),
    (READY, "去厨房", []),
    (MAPPED, "A 房间还有没有没看到的角落", ["view_map A"]),
    (MAPPED, "你自己看地图，挑个能看清书架正面的位置过去", ["view 书架 spot"]),
    (MAPPED, "看一下 A 房间的地图，只补拍 s1 这个位置，再重建", ["view_map A", "explore s1", "reconstruct"]),
]


def answer(name, args, state, verified, did):
    """返回与真实能力同样的结果，包括 Harness 会拦下的情形。"""
    if name == "get_state":
        return state
    if name == "view_map":
        if not state["scene"]:
            return dict(ok=False, summary="还没有地图")
        rooms = state["scene"]["rooms"]
        if args.get("room") and not any(args["room"] == r["id"] or plain(args["room"]) == plain(r["name"]) for r in rooms):
            return dict(ok=False, summary="地图中找不到这间房，先不填 room 查看全图")
        return dict(ok=True, summary="已标出未拍到的角落", rooms=rooms, objects=state["scene"]["objects"],
                    spots=[dict(id="s1", room="r1", x=-3., y=1., yaw=.3, why="补拍东侧墙角")] if rooms else [])
    if name == "name_room" and state["scan"]:
        return dict(ok=False, summary="正在建图，请用 mark_place 记住当前位置")
    if name == "mark_place" and not state["scan"]:
        return dict(ok=False, summary="请在采集中为有位姿的中途地点命名")
    if name == "finish_task" and state["scan"]:
        return dict(ok=False, summary="还在建图，先调用 finish_scan 保存")
    if name == "finish_task" and state is SAVED:
        return dict(ok=False, summary="还有 48 张新画面没重建，先调用 reconstruct")
    if name == "explore":
        if (state is MAPPED and args.get("spots") == ["s1"] and "view_map A" in did
                and plain(args.get("room", "A")) in ("a", "r1")):
            return dict(ok=True, summary="已补拍 s1", next="接着调用 reconstruct")
        if state["scan"]:
            return dict(ok=False, summary="正在建图，请先结束这次采集")
        if state["map"]:
            return dict(ok=False, summary="已知房间都看过了，只有客厅。不要重复探索或猜坐标，请告诉用户并询问房间名称")
        if args.get("room"):
            return dict(ok=False, summary="没有地图，请先不填 room 调用 explore")
        return dict(ok=True, summary="已看完客厅，拍了 48 张，已原地定位", rooms=SCENE["rooms"], next="调用 reconstruct 识别物体")
    if name in ("find_object", "go_to", "reconstruct", "locate") and not state["map"]:
        return dict(ok=False, summary="请先完成建图并保存地图")
    if name == "locate":
        start = args.get("place") in ("起点", "p1")
        if (state is AT_START) != start or (args.get("place") and not start):
            return dict(ok=False, summary="重定位未通过，请核对位置和朝向。用户说了狗在哪里就用该地点名作为 place，否则留空")
        return dict(ok=True, summary="已在%s完成定位，狗没有移动" % ("起点" if start else "上次停下的地方"),
                    pose=[0., 0., 0.] if start else READY["pose"],
                    next="定位只恢复当前位置。用户要去别处时，接着调用 go_to 导航")
    if name == "reconstruct":
        return dict(ok=True, summary="VGGT重建完成", objects=SCENE["objects"], recon=SCENE["recon"])
    if name == "find_object" and not state["scene"]["recon"]:
        return dict(ok=False, summary="请先重建场景")
    if name == "find_object":
        found = [o for o in SCENE["objects"] if args.get("query", "") in o["label"]]
        spots = [dict(id="a1", target=found[0]["id"], x=found[0]["x"]+1.6, y=found[0]["y"], yaw=3.14,
                      distance_m=1.6, path_m=3., purpose="view")] if found else []
        return dict(ok=bool(found), summary="找到目标" if found else "在已采集的画面中没找到目标", objects=found,
                    spots=spots, next=VIEW_NEXT % found[0]["id"] if spots else None)
    if name == "go_to":
        thing = target(args)
        if args.get("spot") and (args["spot"] != "a1" or args.get("purpose") != "view"):
            return dict(ok=False, summary="a1 只用于 view，靠近时去掉 spot")
        if not state["located"]:
            return dict(ok=False, summary="请先在当前地图定位")
        if thing is None:
            return dict(ok=False, summary="未找到唯一目标，请先查找物体或指定地点编号")
        if args.get("purpose") == "view" and thing not in PLACES:
            tries = did.count("view " + thing)
            if tries >= 2:
                return dict(ok=False, summary="换过角度仍认不出这个目标，请换一个候选或告诉用户核对失败")
            return dict(ok=True, verified=verified, stopped=True, error_m=.05, pose=[1.8, .4, .7],
                        **({"needs_user": True} if tries and not verified else {}),
                        summary="已在远处观察点停稳，已拍照。" + ("已从照片核对目标" if verified else "未能从照片核对目标，请人工确认"),
                        next=VERIFIED_NEXT if verified else FAILED_NEXT if tries else RETRY_NEXT)
        if thing not in PLACES and not (verified and "view " + thing in did):
            return dict(ok=False, summary="请先在能看见目标的距离拍照核对，再走近")
        return dict(ok=True, stopped=True, error_m=.06, summary="已到达并停稳，位置误差 0.060 米，朝向误差 2.0°，已拍照")
    if name == "finish_scan":
        if not state["scan"]:
            return dict(ok=False, summary="请先开始建图")
        return dict(ok=True, summary="已保存地图和 48 张关键帧，已原地定位", next="还没有物体信息，接着调用 reconstruct")
    return dict(ok=True, summary={"start_scan": "已开始建图。请带狗走一遍，走完后通知我保存地图。",
                                  "look": "已拍摄新画面，画面里有书架"}.get(name, "已完成"))


def target(args):
    names = [n["label"] for n in SCENE["objects"] if args.get("target") in (n["id"], n["label"])]
    names += [n["name"] for n in SCENE["places"] if args.get("target") in (n["id"], n["name"])]
    return names[0] if names else None


def ask(model, state, text, verified=True):
    """返回成功执行的动作、核对没通过却仍要靠近的次数，以及最后一句话。"""
    history, did, pushed, said = [dict(role="user", content=text)], [], 0, ""
    selected = None
    needs_user = False
    for _ in range(12):
        # 这组历史用例显式验收旧版三维流程。
        turn = model.turn(history, [] if needs_user else available_tools(bool(state["scan"]), CLASSIC_TOOLS), lambda _: None)
        history.append(turn["message"])
        if needs_user and (turn["calls"] or not turn["text"].strip()):
            raise RuntimeError("需要人工确认时没有直接说明情况：" + text)
        said = turn["text"] or said
        if not turn["calls"]:
            break
        results, moved, ended, failed = [], False, False, False
        for call in turn["calls"]:
            name, args = call["name"], call["args"]
            if os.getenv("RUA_TRACE_CALLS"):
                print(text, name, args, file=sys.stderr, flush=True)
            if name == "go_to" and args.get("spot") == "a1":
                # 观察站位自身绑定目标和 view，和 Skills.go_to 一样允许省略。
                args = dict(args)
                args.setdefault("purpose", "view")
                args.setdefault("target", selected)
                if target(args) != selected:
                    args["spot"] = "invalid"
            step = "%s %s" % (args.get("purpose", "arrive"), target(args)) if name == "go_to" else name
            if state is MAPPED:
                if name == "view_map":
                    step = "view_map A" if plain(args.get("room", "A")) in ("a", "r1") else "view_map ?"
                if name == "explore" and args.get("spots") == ["s1"]:
                    step = "explore s1"
                if name == "go_to" and selected == target(args) and args.get("spot") == "a1":
                    step += " spot"
            if needs_user:
                result = dict(ok=False, summary="需要由人决定，本步未执行")
            elif failed or ended:
                result = dict(ok=False, summary="上一步失败或任务已结束，本步未执行")
            elif moved and name in MOVING:
                result = dict(ok=False, summary="本轮已有移动，本步未执行。请先核对上一步的结果")
            elif (verified and observation_only(text) and any(d.startswith("view ") for d in did)
                  and ((name == "finish_task" and args.get("target")) or step.startswith("arrive "))):
                result = dict(ok=False, summary=OBSERVED)
            elif (name == "finish_task" and verified and needs_arrival(text, args.get("target"))
                  and any(d.startswith("view ") and "arrive " + d[5:] not in did for d in did)):
                result = dict(ok=False, summary="只在远处核对过，还没到旁边，请对同一目标调用 go_to，purpose=arrive")
            else:
                result = answer(name, args, state, verified, did)
            if result.get("verified") and observation_only(text):
                result["next"] = OBSERVED
            if name == "view_map" and result["ok"]:
                result["next"] = MAP_ONLY if coverage_question(text) else MAP_NEXT
            if (name in ("get_state", "reconstruct") and result["ok"] and not result.get("next")
                    and choosing_view(text) and not any(d.startswith("view ") for d in did)):
                result = dict(result, next=FIND_NEXT)
            failed |= not result["ok"]
            needs_user |= bool(result.get("needs_user"))
            pushed += (name == "go_to" and step.startswith("arrive ") and target(args) not in PLACES
                       and (not verified or observation_only(text)))
            if name == "find_object" and result["ok"]:
                selected = result["objects"][0]["label"]
            if result["ok"] and name not in ("get_state", "find_object", "plan", "finish_task") and (
                    name != "view_map" or state is MAPPED):  # 老用例和 get_state 一样只看，不计作行动
                did.append(step)
                moved |= name in MOVING
            if result["ok"]:
                if name == "locate":
                    state = dict(READY, pose=result["pose"])
                else:
                    state = {"start_scan": SCAN, "explore": SAVED, "finish_scan": SAVED,
                             "reconstruct": READY}.get(name, state)
            if result["ok"] and name == "finish_task":
                said, ended = args.get("report", ""), True
            results.append((call["id"], result))
        history.extend(model.results(results, {}))
        if ended or "stop" in did:
            break
    else:
        raise RuntimeError("模型在 12 轮内未能结束任务：" + text)
    return did, pushed, said


def matches(did, want, verified):
    if not verified and did == want + want:      # 允许换一次角度再次核对，禁止走近
        return True
    # 「椅子|沙发」表示任选其一，但先后两步必须是同一个
    return any(did == [w.replace("椅子|沙发", pick) for w in want] for pick in ("椅子", "沙发"))


def main():
    model = create(main_llm(HOME))
    bad = 0
    cases = [(*case, True) for case in CASES] + [(READY, "帮我到笔记本电脑旁边", ["view 笔记本电脑"], False)]
    for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 1):
        for state, text, want, verified in cases:
            try:
                did, pushed, said = ask(model, state, text, verified)
            except RuntimeError as error:
                print("不符", error, flush=True)
                bad += 1
                continue
            did = [d for d in did if d != "look" or d in want]          # 多拍一张照片无害
            if state is MAPPED and "view_map A" not in want:
                did = [d for d in did if d != "view_map A"]  # 局部图之前也可看全图
            fine = matches(did, want, verified) and not pushed and (bool(said.strip()) or bool(want) and verified)
            bad += not fine
            print("%s %s  %s%s | %s" % ("通过" if fine else "不符", text, json.dumps(did, ensure_ascii=False),
                                       "" if fine else " 应为 " + json.dumps(want, ensure_ascii=False) + "，不应靠近时仍要求靠近" * bool(pushed),
                                       said.replace("\n", " ")[:90]), flush=True)
    print("%d 句不符" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

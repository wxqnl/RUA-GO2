"""隔离仿真验收。只给控制台发三句自然语言，真值仅用于验收，不传给模型。"""
import argparse
import json
import math
import re
import time
from urllib.request import Request, urlopen


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def run(port):
    base = "http://127.0.0.1:%d" % port

    def state():
        with urlopen(base + "/api/state", timeout=5) as response:
            s = json.load(response)
        require(s.get("sim") and s.get("layout") in ("rooms", "clutter") and s["robot"]["name"] == "Go2 MuJoCo 仿真",
                "只允许在双房间 MuJoCo 仿真运行")
        require(s["agent"]["ready"] and s["robot"]["online"] and not s["agent"]["busy"], "仿真未就绪或正在执行任务")
        return s

    first = state()
    require(not first["scene"] and not first["scan"], "需要空场景，请先运行 up.sh fresh")
    with urlopen(base + "/", timeout=5) as response:
        token = re.search(r'name="rua-token" content="([^"]+)"', response.read().decode())[1]
    cursor = 0

    def ask(text):
        nonlocal cursor
        state()
        print(text, flush=True)
        began = time.monotonic()
        request = Request(base + "/api/message", json.dumps(dict(text=text)).encode(),
                          {"X-RUA": token, "Content-Type": "application/json"})
        with urlopen(request, timeout=10) as response:
            require(json.load(response)["ok"], "控制台拒绝任务")
        steps, success, active = {}, [], False
        with urlopen(base + "/api/events?since=%d" % cursor, timeout=30) as events:
            for line in events:
                require(time.monotonic() - began < 2700, "单次任务超过 45 分钟")
                if not line.startswith(b"data:"):
                    continue
                e = json.loads(line[5:])
                cursor = e["seq"]
                kind = e["type"]
                if kind == "user":
                    active = e["text"] == text
                if not active:
                    continue
                if kind == "tool_start":
                    steps[e["call"]] = e["name"], e["args"]
                if kind == "tool_end":
                    name, args = steps[e["call"]]
                    if e["ok"]:
                        success.append((name, args))
                    print(name, args, e["ok"], e["summary"], flush=True)
                if kind == "error":
                    raise RuntimeError(e["text"])
                if kind == "approval":
                    raise RuntimeError("仿真意外要求人工介入，未代替人确认")
                if kind == "done":
                    break
        require(success and success[-1][0] == "finish_task", "任务没有通过最终核验")
        names = [name for name, _ in success]
        first_move = next((i for i, name in enumerate(names) if name in ("go_to", "explore", "walk")), len(names))
        require("plan" in names[:first_move], "移动前没有给出计划")
        time.sleep(.3)
        return state()["scene"], success

    def truth():
        with urlopen("http://127.0.0.1:%d/truth" % first["view_port"], timeout=5) as response:
            pos = json.load(response)
        require(pos["age"] < 1., "仿真真值已过期")
        require(pos["contacts"] == 0, "仿真狗与墙或物品发生接触")
        return pos

    previous = laptop = None
    for letter, text in (("A", "你去看看 A 房间里都有啥"), ("B", "那 B 房间呢？")):
        scene, steps = ask(text)
        ids = {room["name"]: room["id"] for room in scene["rooms"] if room["explored"]}
        require(letter in ids and not scene["waiting"], "目标房间没有看完或重建没结束")
        require(scene["recon"]["method"] == "vggt" and scene["recon"]["device"] == "cuda", "VGGT 未用 CUDA 完成")
        require(all(any(n == name for n, _ in steps) for name in ("explore", "reconstruct")), "没有自主探索和重建")
        pos = truth()
        require(pos["y"] > .1 and (pos["x"] < 0) == (letter == "A"), "仿真狗未进目标房间")
        items = [o for o in scene["objects"] if o.get("room") == ids[letter]]
        print(letter, [o["label"] for o in items], scene["recon"], flush=True)
        if letter == "A":
            require(any("电脑" in o["label"] for o in items), "A 房间没有识别出电脑")
            laptop = next(o["id"] for o in items if "电脑" in o["label"])
        else:
            require(scene["id"] == previous["id"] and scene["frames"] > previous["frames"], "未扩建同一个场景")
            require(scene["generation"] != previous["generation"] and
                    scene["recon"]["frames"] == scene["frames"] - previous["frames"], "B 未按新增帧重建")
            require(any(o["id"] == laptop and o.get("room") == ids["A"] for o in scene["objects"]), "旧物体编号或房间丢失")
            require(any("沙发" in o["label"] for o in items), "B 房间没有识别出沙发")
            if first["layout"] == "clutter":
                decoys = [o["id"] for o in items if "电脑" in o["label"]]
                print("A 的电脑", laptop, "B 的电脑", decoys, flush=True)
        previous = scene
    scene, steps = ask("去 A 房间的笔记本电脑旁边，到了自己确认一下")
    require(scene["map"] == previous["map"] and scene["generation"] == previous["generation"], "没有复用已有地图或重建")
    label = next(o["label"] for o in scene["objects"] if o["id"] == laptop)
    actions = [a.get("purpose", "arrive") for name, a in steps
               if name == "go_to" and a.get("target") in (laptop, label)]
    require("view" in actions and actions[-1] == "arrive", "没有对同一台电脑先远处核对再走近")
    pos = truth()
    dx, dy = -2.60 - pos["x"], 3.58 - pos["y"]
    distance = math.hypot(dx, dy)
    angle = abs(math.degrees(math.remainder(pos["yaw"] - math.atan2(dy, dx), math.tau)))
    print("真值距离 %.2f 米，朝向偏差 %.1f°，停稳 %s，接触障碍 %d 次" %
          (distance, angle, not pos["walking"], pos["contacts"]), flush=True)
    require(not pos["walking"] and distance < 1.3 and angle <= 35, "仿真真值不符合到达条件")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18865)
    run(parser.parse_args().port)

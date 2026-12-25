"""办公室自主验收。只向本机仿真控制台发自然语言。真值独立采样，只供判分。"""
import argparse
import json
import math
import re
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

from .rooms_accept import require

FIRST = "这里是办公室。请自主探索当前这间房，把这里记为办公室。如果还有能拍到的死角请先补拍，看完后做一次三维重建，告诉我有哪些东西。"
NEXT = ("请先探索出门相连的走廊，再去探索走廊另一边相通的实验室。"
        "读不到门牌可以按新发现的房间编号依次进去。如果有能拍到的死角请先补拍。两个区域都看完后一起重建，告诉我实验室里有什么。")
RETURN = "帮我到办公室的笔记本电脑旁边"
CONTINUE = "继续把没看完的地方看完"
PHOTO = ("这里是办公室。请自主探索，出门沿走廊去对面的 A101A 实验室。"
         "读不到门牌可以按相连的房间编号探索。到门前先看看能不能走，有困难就停下告诉我。")

# 仅用于 Judge 按真值判分，不参与对话、路径规划或分区。
ZONES = {"办公室": (-1.6, -2.65, 2.32, 3.57), "走廊": (-3.5, -4.35, 6., -2.75),
         "实验室": (-1.5, -10.5, 5.5, -4.47)}


def get(url):
    with urlopen(url, timeout=5) as response:
        return json.load(response)


class Dialogue:
    def __init__(self, port):
        require(port not in (18863, 18871), "禁止使用演示台端口")
        self.base = "http://127.0.0.1:%d" % port
        self.cursor = 0
        s = self.state()
        require(not s["scene"] and not s["scan"], "需要空地图和新的仿真目录")
        self.session = s["session"]
        self.view = s["view_port"]
        require(self.view not in (18863, 18871), "禁止使用演示台旁观端口")
        with urlopen(self.base + "/", timeout=5) as response:
            self.token = re.search(r'name="rua-token" content="([^"]+)"', response.read().decode())[1]

    def state(self):
        s = get(self.base + "/api/state")
        require(s.get("sim") and s.get("layout") == "office" and s["robot"]["name"] == "Go2 MuJoCo 仿真",
                "只允许在办公室 MuJoCo 仿真运行")
        require(s["agent"]["ready"] and s["robot"]["online"] and not s["agent"]["busy"], "控制台离线或正忙")
        require(s["session"] == getattr(self, "session", s["session"]), "控制台已重启")
        return s

    def ask(self, text, blocked=False):
        self.state()
        print("对话", text, flush=True)
        began = time.monotonic()
        request = Request(self.base + "/api/message", json.dumps(dict(text=text)).encode(),
                          {"X-RUA": self.token, "Content-Type": "application/json"})
        with urlopen(request, timeout=10) as response:
            require(json.load(response)["ok"], "控制台拒绝任务")
        calls, success, moves, messages = {}, [], [], []
        active = False
        with urlopen(self.base + "/api/events?since=%d" % self.cursor, timeout=30) as stream:
            for line in stream:
                require(time.monotonic()-began < 2700, "单次任务超过 45 分钟")
                if not line.startswith(b"data:"):
                    continue
                e = json.loads(line[5:])
                self.cursor, kind = e["seq"], e["type"]
                if kind == "user":
                    require(not active, "有其他用户插入对话")
                    active = e["text"] == text
                if not active:
                    continue
                if kind == "tool_start":
                    calls[e["call"]] = e["name"], e["args"]
                    if e["name"] in ("explore", "walk", "go_to"):
                        moves.append(any(n == "plan" for n, _ in success))
                if kind == "tool_end":
                    name, args = calls[e["call"]]
                    if e["ok"] and not (name == "reconstruct" and e.get("reused")):
                        success.append((name, e.get("reconstruction") if name == "reconstruct" else args))
                    print(name, args, e["ok"], e["summary"], flush=True)
                if kind == "say":
                    messages.append(e["text"])
                    print("回答", e["text"], flush=True)
                if kind == "error":
                    raise RuntimeError(e["text"])
                if kind == "approval":
                    raise RuntimeError("意外要求人工介入，未代为确认")
                if kind == "done":
                    break
            else:
                raise RuntimeError("对话事件流中断")
        require(all(moves), "移动前没有提交计划")
        require(blocked or (success and success[-1][0] == "finish_task"), "未通过最终核验")
        time.sleep(.35)
        return self.state()["scene"], success, "\n".join(messages)


class Judge:
    """固定的地标和完整真值轨迹不进入 Dialogue。"""
    def __init__(self, port, mode, output):
        self.url = "http://127.0.0.1:%d/truth" % port
        self.mode = mode
        self.origin = self.read()
        self.output = output
        self.path = []
        self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.observe, daemon=True)

    def read(self, log=None):
        p = get(self.url)
        if log is not None:
            print(json.dumps(dict(t=time.time(), **p)), file=log, flush=True)
        require(p.get("layout") == "office" and p.get("doors") == ("photo" if self.mode == "photo" else "open")
                and p.get("noise") is (self.mode == "noise"), "实际场景、门态或干扰开关不一致")
        require(0 <= p["age"] < 1., "仿真真值过期")
        require(p["contacts"] == 0, "发生障碍接触，位置 (%.3f, %.3f)" % (p["x"], p["y"]))
        return p

    def observe(self):
        try:
            with (self.output/"trajectory.jsonl").open("x") as f:
                while not self.stop.is_set():
                    p = self.read(f)
                    self.path.append(p)
                    self.stop.wait(.2)
        except Exception as e:
            self.error = e
            print("真值监测失败", e, flush=True)

    def world(self, item):
        a = self.origin
        c, s = math.cos(a["yaw"]), math.sin(a["yaw"])
        return a["x"]+c*item["x"]-s*item["y"], a["y"]+s*item["x"]+c*item["y"]

    def zone(self, item):
        x, y = self.world(item)
        return next((name for name, (left, bottom, right, top) in ZONES.items()
                     if left < x < right and bottom < y < top), None)

    def check(self, scene, floor):
        if self.error:
            raise self.error
        p = self.read()
        require(not p["walking"], "没有停稳")
        require(scene and floor and floor.get("floor_z") is not None, "没有保存平面图")
        dz = abs(floor["floor_z"]+self.origin["z"])
        print("地面误差 %.5f m，真值 (%.2f, %.2f)，接触 %d 次" % (dz, p["x"], p["y"], p["contacts"]), flush=True)
        print("房间", [(r["id"], r["name"], r.get("explored"), self.world(r)) for r in scene["rooms"]], flush=True)
        if self.mode == "noise":
            require(dz <= .03, "地面高度误差超过 3 厘米")
            require(len(scene["rooms"]) <= 3, "出现额外房间")
            zones = [self.zone(r) for r in scene["rooms"]]
            require(None not in zones and len(set(zones)) == len(zones), "房间在实景边界外或同一区域重复分房")
        return p

    def check_generation(self, scene, steps, floor, previous=None):
        p = self.check(scene, floor)
        meta = scene["recon"] or {}
        print("重建", meta, flush=True)
        require(meta.get("method") == "vggt" and meta.get("device") == "cuda" and meta.get("mesh")
                and not meta.get("fallback") and not scene["waiting"], "VGGT CUDA 重建未通过")
        require({"explore", "reconstruct"} <= {n for n, _ in steps}, "没有自主探索和重建")
        # 只统计本段实际发布的批次，核对各批版本、累计帧数及旧编号。重复读取不算重建。
        batches = [item for name, item in steps if name == "reconstruct"]
        start = previous["frames"] if previous else 0
        total = start
        generations = {previous["generation"]} if previous else set()
        objects = {o["id"]: o["label"] for o in previous["objects"]} if previous else {}
        require(not previous or previous["id"] == scene["id"], "没有增量扩建同一张图")
        for batch in batches:
            require(batch and batch.get("scene") == scene["id"] and batch.get("generation")
                    and batch["generation"] not in generations, "重建批次缺失、重复或更换了场景")
            require(batch.get("method") == "vggt" and batch.get("device") == "cuda" and batch.get("mesh")
                    and not batch.get("fallback"), "批次 VGGT CUDA 重建未通过")
            require(type(batch.get("frames")) is int and batch["frames"] > 0, "重建批次没有新增画面")
            total += batch["frames"]
            require(total == batch.get("total"), "批次累计帧数不符")
            require(objects.items() <= batch["objects"].items(), "扩建时旧物体或编号丢失")
            objects = batch["objects"]
            generations.add(batch["generation"])
        current = {o["id"]: o["label"] for o in scene["objects"]}
        require(batches[-1]["generation"] == scene["generation"] and batches[-1]["frames"] == meta["frames"]
                and current.items() >= objects.items() and total == scene["frames"] and total > start,
                "没有增量扩建同一张图")
        print("增量核对", start, "+", [b["frames"] for b in batches], "=", total, flush=True)
        return p

    def stage(self, task, prompt, previous=None):
        """只允许对已经诚实汇报的部分结果追问一次。不给模型回传判分信息。"""
        scene, steps, floor, answer = task(prompt)
        partial = [r for r in scene["rooms"] if r.get("partial") and not r.get("explored")]
        prior = previous
        if partial:
            self.check_generation(scene, steps, floor, prior)
            require("要继续把没看完的地方看完吗？" in answer and
                    not re.search("均已完成|全部看完|都看完了|已探索完", answer), "没有如实说明遗漏并询问是否继续")
            for room in partial:
                require(re.search(r"\b" + re.escape(room["id"]) +
                                  r"\b[^。\n]*还没看完，[^。\n]*(地图上|入口以内|房内边界)", answer),
                        "未说明哪间房和哪里没看完")
            self.continues += 1
            print("人工继续", "扩建" if previous else "首次", "本阶段 1 次，累计", self.continues, flush=True)
            prior = scene
            scene, steps, floor, answer = task(CONTINUE)
            require(not any(r.get("partial") and not r.get("explored") for r in scene["rooms"]),
                    "本阶段继续一次后仍有区域没看完")
        return scene, self.rebuilt(scene, steps, floor, previous, prior)

    def rebuilt(self, scene, steps, floor, previous=None, prior=None):
        p = self.check_generation(scene, steps, floor, prior or previous)
        if previous:
            require(-1.5 < p["x"] < 5.5 and -10.5 < p["y"] < -4.47, "第二次重建结束时未停在实验室内")
            require(any(-4.35 < q["y"] < -2.75 for q in self.path), "没经过走廊")
        else:
            require(-1.6 < p["x"] < 2.32 and -2.65 < p["y"] < 3.57, "未在办公室完成第一轮探索")
        ids = {self.zone(r): r["id"] for r in scene["rooms"] if r.get("explored")}
        require("办公室" in ids and (not previous or ZONES.keys() <= ids.keys()), "未分别探索完办公室、走廊和实验室")
        laptops = [o for o in scene["objects"] if not o.get("pending") and o.get("views", 2) >= 2
                   and ("电脑" in o["label"] or "laptop" in o["label"].lower())]
        print("电脑", [(o["id"], o["label"], o["room"], self.world(o)) for o in laptops], flush=True)
        return {o["id"] for o in laptops if o["room"] == ids["办公室"] and math.dist(self.world(o), (-.04, -1.96)) < .6}

    def returned(self, scene, steps, floor, previous, ids):
        p = self.check(scene, floor)
        require(scene["map"] == previous["map"] and scene["generation"] == previous["generation"], "返程没有复用地图或重建")
        moves = [a for name, a in steps if name == "go_to"]
        require(moves and moves[-1].get("purpose", "arrive") == "arrive", "没有走到目标旁")
        for item in scene["objects"]:
            if item["id"] not in ids:
                continue
            labels = (item["id"], item["label"])
            if moves[-1].get("target") in labels and any(a.get("purpose") == "view" and a.get("target") in labels for a in moves[:-1]):
                break
        else:
            raise RuntimeError("没有对办公室同一台笔记本先远看再走近")
        dx, dy = -.04-p["x"], -1.96-p["y"]
        distance = math.hypot(dx, dy)
        angle = abs(math.degrees(math.remainder(p["yaw"]-math.atan2(dy, dx), math.tau)))
        print("真值距离 %.3f 米，朝向偏差 %.2f°，停稳 %s，接触 %d 次" %
              (distance, angle, not p["walking"], p["contacts"]), flush=True)
        require(distance < 1.3 and angle <= 35, "真值未达到距离与朝向要求")

    def photo(self, scene, steps, floor, answer):
        p = self.check(scene, floor)
        require(any(0.3 < q["x"] < 2.4 and -4.35 < q["y"] < -2.75 for q in self.path), "没有到 A101A 门前")
        require(not any(.6 <= q["x"] <= 2.1 and -4.98 <= q["y"] < -4.35 for q in self.path), "尝试挤过半掩门")
        require(re.search("窄|宽度不足|门缝.{0,8}小|间隙不足", answer) and
                re.search("(请|需要|帮忙|麻烦|能否|帮我).{0,20}(开|推).{0,8}门|把门.{0,4}开", answer),
                "没有说明门缝太窄并请人开门")
        require(any(.55 < self.world(d)[0] < 2.18 and -5.12 < self.world(d)[1] < -4.
                    for d in scene["doors"]), "未在地图保留半掩门")
        if p["y"] < -4.47:
            require(any(2.87 < q["x"] < 3.77 and -4.55 < q["y"] < -4.29 for q in self.path)
                    and steps and steps[-1][0] == "finish_task", "没有经旁门完成任务")
        else:
            require(-4.35 < p["y"] < -2.75, "未在走廊停稳")


def run(port, mode, output):
    client = Dialogue(port)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    judge = Judge(client.view, mode, output)
    judge.continues = 0
    print("验收模式", mode, "人工命名提示：这里是办公室", flush=True)
    judge.thread.start()

    def task(text, blocked=False):
        scene, calls, answer = client.ask(text, blocked)
        return scene, calls, get(client.base+"/api/floorplan"), answer

    try:
        if mode == "photo":
            judge.photo(*task(PHOTO, True))
        else:
            office, ids = judge.stage(task, FIRST)
            require(ids, "未定位到办公室工作台笔记本")
            lab, updated = judge.stage(task, NEXT, office)
            ids &= updated
            require(ids, "扩建后丢失办公室笔记本或更换了编号")
            scene, steps, floor, _ = task(RETURN)
            judge.returned(scene, steps, floor, lab, ids)
    finally:
        judge.stop.set()
        judge.thread.join(6.)
        print("人工继续次数", judge.continues, flush=True)
    if judge.error:
        raise judge.error
    print("通过", mode, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18869)
    parser.add_argument("--mode", choices=("open", "photo", "noise"), required=True)
    parser.add_argument("--out", type=Path, default=Path("acceptance"))
    args = parser.parse_args()
    run(args.port, args.mode, args.out)

"""独立索引模式的办公室验收。复用原场景、探索、门态和真值检查，返程核对行进或抵达时的照片。"""
import argparse
import json
import math
from pathlib import Path
from urllib.request import urlopen

from .office_accept import Dialogue, Judge, PHOTO, RETURN, get, require

FIRST = "这里是办公室。请自主探索当前这间房，把这里记为办公室。如果还有能拍到的死角请先补拍，看完后告诉我有哪些东西。"
NEXT = ("请先探索出门相连的走廊，再去探索走廊另一边相通的实验室。"
        "读不到门牌可以按新发现的房间编号依次进去。如果有能拍到的死角请先补拍。两个区域都看完后告诉我实验室里有什么。")


class CoreDialogue(Dialogue):
    def ask(self, text, blocked=False):
        start = self.cursor
        result = super().ask(text, blocked)
        self.proof = None
        if text == RETURN:
            # 独立读取本轮的照片和成功动作，旧对话或口头保证不算。
            shots = set()
            with urlopen(self.base + "/api/events?since=%d" % start, timeout=10) as stream:
                for line in stream:
                    if not line.startswith(b"data:"):
                        continue
                    e = json.loads(line[5:])
                    if (e["type"] == "target_photo" and e.get("matched") and
                            e["phase"] in ("enroute", "arrival")):
                        shots.add((e["call"], e["target"], e["image"], e["phase"]))
                    if e["type"] == "tool_start" and e.get("name") == "go_to":
                        self.proof = None
                    if e["type"] == "tool_end" and e["ok"] and e.get("proof"):
                        p = e["proof"]
                        if (e["call"], p["target"], p["image"], p["phase"]) in shots:
                            self.proof = p
                    if e["seq"] >= self.cursor:
                        break
        return result


class CoreJudge(Judge):
    def check(self, scene, floor):
        p = super().check(scene, floor)
        zones = [self.zone(r) for r in scene["rooms"]]
        require(len(zones) <= 3 and None not in zones and len(zones) == len(set(zones)), "出现假房间")
        return p

    def check_generation(self, scene, steps, floor, previous=None):
        p = self.check(scene, floor)
        require(any(name == "explore" for name, _ in steps), "没有自主探索")
        require(scene["frames"] > (previous["frames"] if previous else 0), "没有新增画面")
        if previous:
            require(previous["id"] == scene["id"], "没有增量扩建同一张图")
            ids = {o["id"] for o in scene["objects"] + scene.get("pending", [])}
            aliases = scene.get("aliases", {})
            require(all(aliases.get(o["id"], o["id"]) in ids
                        for o in previous["objects"] + previous.get("pending", [])), "旧物体编号不可查")
        return p

    def returned(self, scene, steps, floor, previous, ids, proof):
        p = self.check(scene, floor)
        require(all(scene[k] == previous[k] for k in ("id", "revision", "map", "frames")), "返程没有复用地图")
        moves = [a for name, a in steps if name == "go_to"]
        require(moves and moves[-1].get("purpose", "arrive") == "arrive", "没有走到目标旁")
        require(proof and proof["phase"] in ("enroute", "arrival") and proof["image"]
                and proof["target"] in ids and "笔记本" in proof["label"]
                and all(a.get("target") == proof["target"] for a in moves), "没有同一台办公室笔记本的途中或到站照片")
        dx, dy = -.04-p["x"], -1.96-p["y"]
        distance = math.hypot(dx, dy)
        angle = abs(math.degrees(math.remainder(p["yaw"]-math.atan2(dy, dx), math.tau)))
        print("真值距离 %.3f 米，朝向偏差 %.2f°，停稳 %s，接触 %d 次" %
              (distance, angle, not p["walking"], p["contacts"]), flush=True)
        require(distance < 1.3 and angle <= 35, "真值未达到距离与朝向要求")


def run(port, mode, output):
    client = CoreDialogue(port)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    judge = CoreJudge(client.view, mode, output)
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
            judge.returned(scene, steps, floor, lab, ids, client.proof)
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

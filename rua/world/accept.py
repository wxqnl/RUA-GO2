"""python -m rua.world.accept  不经过大模型，用真实驱动把 MuJoCo 里的狗从建图跑到导航，和仿真真值对答案。

先在另一个终端启动 python -m rua.world。
"""
import json
import math
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from rua.config import Config
from rua.link import LinkError
from rua.native import NativeRobot


def truth(port=18871):
    return json.load(urllib.request.urlopen("http://127.0.0.1:%d/truth" % port, timeout=3))


def main():
    home = Path(tempfile.mkdtemp(prefix="rua-accept-"))
    config = Config(home)
    config["robot"].update(motion=True, interface="lo")
    robot = NativeRobot(config, fake=True).start()
    failures = []

    def check(name, ok, detail=""):
        print("通过" if ok else "失败", name, detail, flush=True)
        if not ok:
            failures.append(name)

    try:
        frames = []
        robot.listeners.append(lambda packet: frames.append(packet["at"]))
        time.sleep(3)
        state = robot.refresh()
        check("传感器齐全", not state["problems"], str(state["problems"]))
        check("头部相机帧率", len(frames) > 10, "%.1f fps %dx%d" % (
            (len(frames) - 1) / max(.1, frames[-1] - frames[0]), robot.latest["camera"]["w"], robot.latest["camera"]["h"]))

        start = truth()
        robot.start_map()
        time.sleep(2)
        began = time.monotonic()
        robot.sim_walk()
        end = truth()
        check("带路走完", True, "%.0f 秒" % (time.monotonic() - began))
        # 地图原点就是开始建图时的位姿，换算后和真值比较
        dx, dy = end["x"] - start["x"], end["y"] - start["y"]
        c, s = math.cos(start["yaw"]), math.sin(start["yaw"])
        goal = c * dx + s * dy, -s * dx + c * dy
        time.sleep(.5)
        check("建图位姿", math.dist(robot.pose[:2], goal) < .05, "误差 %.3f m" % math.dist(robot.pose[:2], goal))
        key, located, note = robot.save_map("验收")
        floor, points = robot.map_data(key)
        check("存图并定位", located, note or "%d 个点" % len(points))
        flat = points[(points[:, 2] > .1) & (points[:, 2] < .6)]
        # 隔墙在世界 x=-2 处，出发点是原点附近，直接看这条墙的厚度
        world = np.stack([start["x"] + c * flat[:, 0] - s * flat[:, 1], start["y"] + s * flat[:, 0] + c * flat[:, 1]], 1)
        wall = world[(np.abs(world[:, 0] + 1.95) < .15) & (world[:, 1] > 1) & (world[:, 1] < 2.4)]
        check("隔墙位置", len(wall) > 50 and abs(np.median(wall[:, 0]) + 1.95) < .06, "x 中位数 %.3f，应为 -1.95" % np.median(wall[:, 0]))

        for name, (x, y, yaw) in {"回到外间": (0.2, -.2, 0.), "桌边": (2.0, 0.1, 1.2)}.items():
            here = robot.pose
            dx, dy = x - start["x"], y - start["y"]
            target = c * dx + s * dy, -s * dx + c * dy, math.remainder(yaw - start["yaw"], math.tau)
            path = robot.plan(*target[:2])["path"]
            began = time.monotonic()
            result = robot.goto(*target)
            t = truth()
            check(name, math.hypot(t["x"] - x, t["y"] - y) < .3 and abs(math.remainder(t["yaw"] - yaw, math.tau)) < .2,
                  "从 (%.1f, %.1f) 走了 %d 段 %.0f 秒，距目标 %.2f m，朝向差 %.0f°" % (
                      here[0], here[1], len(path) - 1, time.monotonic() - began, math.hypot(t["x"] - x, t["y"] - y),
                      math.degrees(math.remainder(t["yaw"] - yaw, math.tau))))
        turned = robot.walk(degrees=-60)
        check("原地转 -60°", abs(turned["turned_deg"] + 60) < 8, json.dumps(turned))
        forward = robot.walk(meters=.5)
        check("前进 0.5 m", abs(forward["moved_m"] - .5) < .12, json.dumps(forward))
        try:
            robot.goto(robot.pose[0], robot.pose[1] + 30, 0)
            check("拒绝地图外目标", False)
        except LinkError as error:
            check("拒绝地图外目标", True, str(error))
        robot.gesture("hello")
        time.sleep(7)
        robot.pause()
        check("停稳", not truth()["walking"])
    finally:
        robot.close()
    print("失败 %d 项：%s" % (len(failures), "、".join(failures)) if failures else "全部通过")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())

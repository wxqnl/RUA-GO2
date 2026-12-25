"""过道验收：MuJoCo 里的狗加两路雷达，跑真正的规划和驱动。只用雷达和带误差的地图，不给控制器看答案。"""
import argparse
import json
import math
from unittest.mock import patch

import mujoco
import numpy as np

from rua.floor import Floor, WALL
from rua.native import driver, route
from rua.tests.motion_lab import Lab
from rua.world.body import Body
from rua.world.layouts import Layout

STARTS = [(0, 0), (-12, 170), (12, 40), (8, -90), (-8, 15)]        # 起点横向厘米、朝向度


def scene(width, bend=False):
    """两间小屋之间一条 2.4 米长的过道，两边是 0.78 米高的桌子。bend 时过道中途横移一个身位。返回世界和地图。"""
    h, cells = .78, np.ones((100, 160), np.uint8)
    boxes = []
    if bend:                                                      # 前后两段错开，要在中间拐两次
        low, high = 1.9, 1.9 + .55
        boxes += [((2.6, 0.), (3.9, low - width / 2)), ((2.6, low + width / 2), (3.9, 5.)),
                  ((4.9, 0.), (5.6, high - width / 2)), ((4.9, high + width / 2), (5.6, 5.))]
    else:
        boxes += [((2.8, 0.), (5.2, 2.5 - width / 2)), ((2.8, 2.5 + width / 2), (5.2, 5.))]

    def draw(b):
        b.world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, .05], group=1, friction=[.8, .02, .01])
        for (x0, y0), (x1, y1) in boxes:
            b.box((x0, y0, 0), (x1, y1, h), (200, 200, 200))
        for x in (0, 8):
            b.box((x - .05, -.1, 0), (x + .05, 5.1, 2.4), (200, 200, 200))
        for y in (0., 5.):
            b.box((0., y - .05, 0), (8., y + .05, 2.4), (200, 200, 200))
        person = b.world.add_body(name="block", mocap=True, pos=[4., 9., .65])
        person.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[.135, .64, 0], group=1)
    for (x0, y0), (x1, y1) in boxes:                              # 实物占到一点的格子都算障碍，和真图一样偏胖
        cells[math.floor(y0 * 20 + 1e-6):math.ceil(y1 * 20 - 1e-6), math.floor(x0 * 20 + 1e-6):math.ceil(x1 * 20 - 1e-6)] = WALL
    with patch("rua.world.room.current", return_value=Layout(draw, (), ())):
        body = Body(1.2, 2.5, 0.)
    return body, Floor.of(cells, .05, (0, 0), -.31)


class Aisle(Lab):
    obstacle, late, orders = "", 0., ()
    DELAY = .15                                                   # 指令走网络、狗迈步，真机要过一会儿才见效

    def move(self, vx, vy, wz):
        self.orders = [*self.orders, (self.clock + self.DELAY, vx, vy, wz)]
        return 0

    def stop_move(self):
        return self.move(0., 0., 0.)

    def step(self, count):
        b = self.body
        while self.orders and self.orders[0][0] <= self.clock:
            b.go(*self.orders[0][1:])
            self.orders = self.orders[1:]
        if self.obstacle == "box":                                # 过道中间多了个地图上没有的东西
            b.data.mocap_pos[0] = 4.2, 2.5, .65
        elif self.obstacle == "person" and b.data.qpos[0] > 2.9:  # 狗进去以后有人从对面走来
            b.data.mocap_pos[0] = max(4.4, (b.data.mocap_pos[0, 0] if b.data.mocap_pos[0, 1] < 3 else 5.6) - .001 * count), 2.5, .65
        elif not self.obstacle:
            b.data.mocap_pos[0] = 4., 9., .65
        if self.obstacle == "stop" and b.data.qpos[0] > 3.4 and not self.late:
            self.late = self.clock
            self.driver.halt.set()
        super().step(count)

    def slam(self, api, data, timeout):
        raise AssertionError("过道路线不该调用原厂导航")

    def pause_nav(self):
        return 0


def trial(body, floor, width, i, bend=False, obstacle="", shift=0.):
    offset, yaw = STARTS[i]
    start, goal = (1.2, 2.5 + offset / 100), (6.9, 2.5)
    body.place(*start, math.radians(yaw))
    moved = Floor.of(floor.cells, floor.res, (0., shift), floor.floor_z)      # 地图和实物差几厘米
    out = dict(kind=obstacle or ("bend" if bend else "aisle"), width=width, i=i, shift=shift)
    try:
        plan = route.route(moved, [], start, goal, aisles=True)
    except route.CommandError as error:
        return dict(out, ok=False, error="规划：" + str(error))
    if not plan.get("tight"):
        return dict(out, ok=None, error="够宽，交给原厂导航")
    path = plan["path"]
    stops = [[*b, math.atan2(c[1] - b[1], c[0] - b[0])] for b, c in zip(path[1:], path[2:])] + [[*goal, 0.]]
    lab = Aisle(body, 900 + i)
    lab.obstacle = obstacle
    lab.sleep(.25)
    began, error, blocked = lab.clock, "", False
    with patch.object(driver, "time", lab):
        try:
            lab.driver.navigate(stops, tight=plan["tight"])
        except driver.Refused as problem:
            error, blocked = str(problem), isinstance(problem, driver.Blocked)
        took = lab.clock - began
        lab.sleep(1.6)
    x, y = body.data.qpos[:2]
    if obstacle in ("box", "person"):
        ok = blocked and x < 3.95
    elif obstacle == "stop":
        ok = bool(error) and x < 3.75
    else:
        ok = not error and math.dist((x, y), goal) < .16
    return dict(out, ok=bool(ok and not body.hits and lab.min_up > .5 and body.posture() == "standing"), hits=body.hits,
                seconds=round(took, 1), posture=body.posture(), up=round(lab.min_up, 2), x=round(float(x), 2), y=round(float(y), 2), legs=len(path) - 1, error=error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    good = total = 0

    def show(result):
        global good, total
        good, total = good + bool(result["ok"]), total + (result["ok"] is not None)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    for w in ((.55, .7) if args.quick else (.50, .55, .6, .65, .7, .8, .9)):
        b, f = scene(w)
        for i in range(2 if args.quick else len(STARTS)):
            for shift in ((.04,) if args.quick else (0., .05, -.05)):
                show(trial(b, f, w, i, shift=shift))
        for obstacle in ("box", "person", "stop"):
            show(trial(b, f, w, 0, obstacle=obstacle))
    for w in ((.7,) if args.quick else (.6, .7, .8)):
        b, f = scene(w, True)
        for i in range(1 if args.quick else len(STARTS)):
            show(trial(b, f, w, i, True, shift=.03))
    print("通过 %d / %d" % (good, total))

"""窄口验收。按与 motion_lab 相同的物理时钟，驱动只用定位与两路雷达。"""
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

# 四个极端组合，再选六个区间内部的起点。横向厘米、朝向度。
STARTS = [(-10, -15), (10, 15), (10, -15), (-10, 15), (8, 9),
          (-8, -9), (-4, 12), (4, -12), (6, -5), (-6, 5)]


def scene(width, furniture):
    half = .50 if furniture else .10
    h = .78 if furniture else 2.25
    cells = np.ones((80, 120), np.uint8)

    def draw(b):
        b.world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, .05], group=1,
                         friction=[.8, .02, .01])
        for a, z in ((0., 2.-width/2), (2.+width/2, 4.)):
            b.box((3.-half, a, 0), (3.+half, z, h), (200, 200, 200))
            cells[round(a*20):round(z*20), round((3-half)*20):round((3+half)*20)] = WALL
        for x in (0, 6):
            b.box((x-.05, -.1, 0), (x+.05, 4.1, 2.4), (200, 200, 200))
        for y in (0., 4.):
            b.box((0., y-.05, 0), (6., y+.05, 2.4), (200, 200, 200))
        person = b.world.add_body(name="block", mocap=True, pos=[2.68, 6., .65])
        person.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[.135, .64, 0], group=1)
    with patch("rua.world.room.current", return_value=Layout(draw, (), ())):
        body = Body(1.55, 2., 0.)
    return body, Floor.of(cells, .05, (0, 0), -.31)


class Passage(Lab):
    obstacle = ""
    entered = False
    stale_at = None

    def step(self, count):
        b = self.body
        if self.obstacle == "fixed":
            b.data.mocap_pos[0] = 3., 2., .65
        elif self.obstacle == "person":
            if b.data.qpos[0] >= 1.62:
                self.entered = True
            y = b.data.mocap_pos[0, 1]
            b.data.mocap_pos[0] = 2.68, max(2., y-.002*count) if self.entered else 2.82, .65
        if self.obstacle == "stale" and b.data.qpos[0] > 1.85:
            self.scan_at = math.inf
        super().step(count)

    def slam(self, api, data, timeout):
        raise AssertionError("窄段不应调用 1102")

    def avoid_move(self, vx, vy, wz):
        # 按 SimDog 的原厂停车假设再拦一次。只看模拟雷达，不用场景答案。
        p = np.concatenate([self.driver.facing[1], self.driver.chin[1]])
        x, y, z = p.T
        width = driver.half_width(self.body.command[0], self.remote_enabled, driver.NORMAL_CLEAR)
        if vx > 0 and np.count_nonzero((np.abs(y) < width) & (x > .4) & (x < driver.VENDOR_STOP)
                                       & (z > -.15) & (z < .4)) >= 3:
            vx = vy = wz = 0.
        return super().avoid_move(vx, vy, wz)

    def stop_move(self):
        self.body.go(0., 0., 0.)
        return 0


def trial(body, floor, width, furniture, i, obstacle=""):
    offset, yaw = STARTS[i]
    start, goal = (1.55, 2.+offset/100), (4.45, 2.)
    body.place(*start, math.radians(yaw))
    doors = [] if furniture else [dict(id="door", x=3., y=2., yaw=0., width=width)]
    plan = route.route(floor, [], start, goal, doors, narrow=True)
    path = plan["path"]
    stops = [[*b, math.atan2(c[1]-b[1], c[0]-b[0])] for b, c in zip(path[1:], path[2:])] + [[*goal, 0.]]
    assert plan["crossings"], plan
    lab = Passage(body, 660+i)
    lab.obstacle = obstacle
    lab.sleep(.25)
    d = lab.driver
    began = lab.clock
    error = ""
    with patch.object(driver, "time", lab):
        try:
            d.navigate(stops, crossings=plan["crossings"])
        except driver.Refused as problem:
            error = str(problem)
        took = lab.clock-began
        lab.sleep(1.6)
    assert not lab.remote_enabled
    track = np.asarray(lab.stamps)
    moving = np.nonzero(np.hypot(*track[:, 4:6].T) > .02)[0]
    # 离开起点后，连续 0.5 秒位移小于 1 厘米计一次。合并重叠窗口，剔除终点收脚。
    pauses = 0
    if len(moving):
        steps = track[moving[0]:moving[-1]+1, :3]
        stamps = np.searchsorted(steps[:, 0], steps[:, 0]+.499)
        k = np.flatnonzero(stamps < len(steps))
        stuck = np.linalg.norm(steps[stamps[k], 1:]-steps[k, 1:], axis=1) < .01
        pauses = int(np.count_nonzero(np.diff(np.r_[False, stuck].astype(int)) == 1))
    x, y = body.data.qpos[:2]
    expected = "过期" if obstacle == "stale" else "发现障碍"
    passed = (expected in error and x < 2.55 and body.posture() == "standing") if obstacle else (
        not error and math.dist((x, y), goal) < .16 and body.posture() == "standing")
    return dict(kind=obstacle or ("gap" if furniture else "door"), width=width, i=i, offset=offset,
                yaw=yaw, ok=bool(passed and not body.hits and lab.min_up > .5), hits=body.hits, pauses=pauses,
                seconds=round(took, 3), x=round(x, 3), y=round(y, 3), error=error)


def dds_trial():
    """额外跑一次真实时间的 MuJoCo + SDK + NativeRobot。世界、地图均为测试专用。"""
    import os
    import tempfile
    import threading
    import time
    from pathlib import Path

    from rua.config import Config
    from rua.native.robot import NativeRobot, AvoidOff
    from rua.world import body as physics
    from rua.world.dog import SimDog
    from rua.world.vendor import Vendor

    if os.environ.get("GO2_RUA_SIM_DOMAIN") != "96":
        raise RuntimeError("此验收只在指定的回环域 96 上启动")
    b, floor = scene(.70, False)
    start = 1.55, 2.10, math.radians(15)
    b.place(*start)
    state, order, lock, stop = [0.]*64, [0.]*8, threading.Lock(), threading.Event()
    with patch.object(physics, "Body", return_value=b), patch("rua.world.dog.build", return_value=b.model):
        thread = threading.Thread(target=physics.main, args=(state, order, lock, stop, start), daemon=True)
        thread.start()
        while not state[37]:
            time.sleep(.05)
        dog = SimDog(state, order, lock, lambda: b"", start)
        vendor = Vendor(dog, "lo").serve()
        with tempfile.TemporaryDirectory() as folder:
            config = Config(Path(folder))
            config["robot"].update(interface="lo", motion=True, speed=.4)
            robot = NativeRobot(config, fake=True).start()
            try:
                time.sleep(1.4)
                key = "map-" + "0"*32 + ".pcd"
                file = Path(folder, "dock-maps", key)
                file.touch()
                Path(str(file)+".world").write_text(json.dumps([0., 0., 0., .31]))
                assert robot.localize(key, *start)
                robot.floors[key] = floor, []
                robot.door_map = key, [dict(id="n7", x=3., y=2., yaw=0., width=.7)]
                events = []
                robot.avoid(False)
                try:
                    robot.goto(4.45, 2., 0.)
                    raise AssertionError("避障关着仍然通行")
                except AvoidOff as e:
                    assert e.width == .7 and not dog.avoidance
                robot.avoid(True)
                began = time.monotonic()
                result = robot.goto(4.45, 2., 0., progress=events.append, timeout=45.,
                                    sight=((5., 2.), .4, {}))
                narrow = [e["narrow"] for e in events if "narrow" in e]
                print("DDS", result, "narrow samples", len(narrow), "elapsed", time.monotonic()-began,
                      "hits", b.hits, "released", not dog.remote_enabled, flush=True)
                assert result["error_m"] < .16 and not b.hits and not dog.remote_enabled
                assert narrow and all(ev["width"] == .7 and ev["speed"] <= driver.CRAWL for ev in narrow)
            finally:
                robot.close()
                stop.set()
                thread.join(3.)
        del vendor


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--dds", action="store_true")
    args = parser.parse_args()
    if args.dds:
        import os
        dds_trial()
        os._exit(0)
    for w in (.6, .7, .8, .9):
        for furniture in (False, True):
            b, f = scene(w, furniture)
            for i in range(args.count):
                print(json.dumps(trial(b, f, w, furniture, i), ensure_ascii=False), flush=True)
    b, f = scene(.7, False)
    for obstacle in ("fixed", "person", "stale"):
        for i in range(min(args.count, 5)):
            print(json.dumps(trial(b, f, .7, False, i, obstacle), ensure_ascii=False), flush=True)

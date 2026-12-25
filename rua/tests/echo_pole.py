"""MuJoCo 物理时钟。细杆有碰撞体，两路原始雷达、建图、前方停障同时工作。"""
import sys
import tempfile
from unittest.mock import patch

import mujoco
import numpy as np

from rua.config import Config
from rua.floor import LOW
from rua.native import driver
from rua.native.robot import NativeRobot
from rua.space import LiveGrid
from rua.tests.motion_lab import Lab, XT16
from rua.world.body import Body
from rua.world.layouts import Layout
from rua.world.sensors import sample


def scene():
    def draw(b):
        b.world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, .05], group=1,
                         friction=[.8, .02, .01])
        for side in (-3., 3.):
            b.box((side, -3., 0), (side+.02, 3., 2.), (120, 120, 120))
            b.box((-3., side, 0), (3., side+.02, 2.), (120, 120, 120))
        post = b.world.add_body(name="post", mocap=True, pos=[.75, 0., .4])
        post.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[.01, .4, 0], group=1)
    with patch("rua.world.room.current", return_value=Layout(draw, (), ())):
        return Body()


def check(body, home, face, baseline=False, nominal=False):
    body.place(0., 0., 0.)
    # 复位站稳后机身会向后挪约 13 mm。默认从实测位置摆杆，另保留按名义原点摆杆的压力样本。
    if not nominal:
        face += float(body.data.qpos[0])
    body.data.mocap_pos[0] = face + .01, 0., .4
    lab = Lab(body)
    d = lab.driver
    d.speed, d.mode, d.anchor = .30, "mapping", (0., 0., 0.)
    r = NativeRobot(Config(home), fake=True)
    r.live, r.scanning, r.cells, r.shot = {"seq": 0}, True, {}, None
    r.rays, r.sweeps, r.grid = [], [], LiveGrid(height=.31)
    d.out.send.side_effect = lambda msg, kind: r.receive(msg)
    echo = []
    # 35 cm 是规划用的机头近似长度。实际间隙按所有碰撞体在每个物理步与杆的最近距离计。
    model = body.model
    geom = int(model.body_geomadr[model.body("post").id])
    colliders = np.flatnonzero(model.geom_group == 3).tolist()
    assert colliders
    advance = body.step
    closest = 1.

    def measure():
        nonlocal closest
        advance()
        for g in colliders:
            closest = min(closest, mujoco.mj_geomDistance(model, body.data, g, geom, .5, None))

    def sense(model, data, origin, rot, rays, mount, rng):
        points = sample(model, data, origin, rot, rays, mount, rng)
        if rays is XT16 and not baseline:
            full = lab.xt16(points, .31)
            echo.append(len(full) - len(points))
            return full
        return points

    def occupied(f):
        rr, cc = np.nonzero(f.cells >= LOW)
        x, y = f.origin[0] + (cc + .5)*f.res, f.origin[1] + (rr + .5)*f.res
        return int((np.hypot(x - face, y) < .065).sum())

    with patch.object(driver, "time", lab), patch("rua.tests.motion_lab.sample", sense), \
            patch.object(body, "step", measure):
        lab.sleep(3.5)
        initial = d.front()
        raw = d.facing[1]
        returns = np.count_nonzero((abs(raw[:, 0]-face)<.03) & (abs(raw[:, 1])<.015))
        assert (baseline or sum(echo)) and returns >= 3 and abs(initial - face) < .05
        start_gap = face - body.data.qpos[0] - .35
        first = occupied(r.sketch())
        assert first > 0
        commands = []
        front = d.front
        def observe():
            commands.append(front())
            return commands[-1]
        with patch.object(d, "front", observe):
            result = d.walk(meters=.8)
        lab.sleep(1.)
        rays, trail = r.align(r.walked)
        final, _ = r.chart(np.empty((0, 3)), rays, trail)
        last = occupied(final)
        gap = face - max(s[1] for s in lab.stamps) - .35
        print("pole", round(face, 3), "nose gap", round(start_gap, 3), "lidar gap", round(start_gap+.35-driver.MOUNT[0], 3),
              "echoes", sum(echo), "pole hits", returns, "sketch/saved", first, last,
              "front initial/brake", round(initial, 3), round(commands[-1], 3), "reason", result["reason"],
              "35cm estimate", round(gap, 3), "actual min mm", round(1000*closest, 2), "contacts", body.hits)
        return (last and result["reason"] == "obstacle" and commands[-1] < driver.NOSE and
                closest > 0 and body.hits == 0 and not body.walking)


if __name__ == "__main__":
    baseline = "--baseline" in sys.argv
    nominal = "--nominal" in sys.argv
    model = scene()
    with tempfile.TemporaryDirectory() as home:
        results = [check(model, home, ref + delta, baseline, nominal)
                   for ref in (.35, driver.MOUNT[0]) for delta in (.25, .30, .35, .40)]
    print("stopped without contact", sum(results), "/", len(results))
    assert all(results)
    print("PASS")

"""离线判分。只在仿真结束后用场景坐标核对家具，不将真值交给导航。"""
import ast
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rua.config import Config
from rua.floor import Floor, LOW
from rua.native.robot import NativeRobot, unpack
from rua.space import LiveGrid
from rua.world.office import BENCH_LEGS


def sweeps(folder):
    with (folder / "home/sweeps.jsonl").open() as stream:
        for line in stream:
            if line.endswith("\n"):
                yield json.loads(line)


def counts(folder):
    lines = (folder / "map.log").read_text().splitlines()
    shifts = [line for line in lines if "偏离安全站位" in line]
    print(folder, "station attempts", sum(" 站：" in line for line in lines),
          "reselect", len(shifts), "follow obstacles", sum('"reason": "obstacle"' in line for line in lines))
    for line in shifts:
        print(line)
    return lines, shifts


def replay(folder, n, xy):
    with TemporaryDirectory() as home:
        r = NativeRobot(Config(home), fake=True)
        r.live, r.scanning, r.cells, r.shot = {"seq": 0}, True, {}, None
        r.rays, r.sweeps, r.grid = [], [], LiveGrid()
        r.here = lambda t: t
        for msg in sweeps(folder):
            r.walked.append(msg["origin"][:2])
            r.cloud(msg)
            if len(r.rays) == n:
                break
        f = r.sketch()
        solid = np.argwhere(f.cells >= LOW)
        pts = f.origin + (solid[:, ::-1] + .5) * f.res
        distance = np.linalg.norm(pts - xy, axis=1)
        nearest = pts[distance.argmin()]
        print("replay", folder, "scans", n, "at", np.round(xy, 3), "nearest obstacle", nearest.round(3),
              "distance", round(distance.min(), 3), "open .47/.53",
              [bool(f.open_cells(a)[f.index(*xy)]) for a in (.47, .53)])
        return nearest, distance.min()


def raw_check(folder):
    sizes, heights, distances, kept = [], [], [], []
    for m in sweeps(folder):
        p = unpack(m)
        x, y, a = m["origin"]
        c, s = math.cos(a), math.sin(a)
        dx, dy = p[:, 0]-x, p[:, 1]-y
        # 两簇在 XT16 光心之后约 21 和 35 cm，固定在机身，按独立的小区域核对。
        bx, by = dx*c + dy*s, dy*c - dx*s
        z = p[:, 2]
        echo = ((abs(bx+.175) < .06) & (abs(abs(by)-.09) < .05) |
                (abs(bx+.04) < .06) & (abs(abs(by)-.035) < .05)) & (z > -.04) & (z < .16)
        own = (abs(bx) <= .355) & (abs(by) <= .16) & (z >= -.19) & (z <= .15)
        sizes.append(echo.sum())
        heights.extend(z[echo]+.31)
        distances.extend(np.hypot(bx[echo]-.171, by[echo]))
        kept.append(np.count_nonzero(echo & ~own))
        assert not np.any(own & ~echo), (m["t"], p[own & ~echo][:3])
    print(folder, "scans/raw echo scans/points", len(sizes), np.count_nonzero(sizes), sum(sizes),
          "p50/max", np.median(sizes), max(sizes), "height/range p01,50,99", np.round(np.percentile(
              [heights, distances], [1, 50, 99], axis=1).T, 3), "outside body", sum(kept))
    assert np.count_nonzero(sizes) > len(sizes)/2 and sum(kept) == 0


def furniture(folder):
    path = next((folder / "home/maps").glob("*/floor.json"))
    floor = Floor(json.loads(path.read_text()))
    rays = np.load(path.with_name("rays.npy"))
    trail = json.loads(path.with_name("trail.json").read_text())
    grid = LiveGrid.of(rays, floor.floor_z)
    before = grid.floor()
    np.testing.assert_array_equal(grid.floor(trail).cells, floor.cells)
    print("saved", len(rays), "rays, solids", (floor.cells >= LOW).sum(),
          "changes from fallback", np.count_nonzero(before.cells != floor.cells))
    x, y, yaw, _ = json.loads(next(folder.glob("**/dock-maps/*.world")).read_text())
    c, s = math.cos(yaw), math.sin(yaw)
    u, v, h = rays[:, 2:].T
    X, Y, Z = x+c*u-s*v, y+s*u+c*v, h-floor.floor_z
    print("origin", x, y, yaw)
    legs = np.zeros(len(rays), bool)
    rods, chairs = legs.copy(), legs.copy()
    for a in BENCH_LEGS:
        for b in (-1.514, -2.56):
            legs |= (np.hypot(X-a, Y-b)<.065) & (Z>.22) & (Z<.65)
        rods |= (abs(X-a)<.05) & (Y>-2.46) & (Y<-1.62) & (abs(Z-.143)<.034)
    for a, b in ((.2, -.75), (1.75, 1.), (-.575, 2.325)):
        chairs |= (np.hypot(X-a, Y-b)<.058) & (Z>.135) & (Z<.34)
    for b in (.006, .494):
        chairs |= (np.hypot(X-1.76, Y-b)<.05) & (Z>.13) & (Z<.41)
    for name, mask in (("bench legs", legs), ("chair posts", chairs), ("low rods", rods)):
        cells = np.unique(np.floor((rays[mask, 2:4]-floor.origin)/floor.res).astype(int), axis=0)
        idx = tuple(cells[:, ::-1].T)
        was = before.cells[idx] >= LOW
        kept = floor.cells[idx][was] >= LOW
        print(name, "hits", mask.sum(), "occupied retained", kept.sum(), "/", was.sum())
        assert was.any() and kept.all()
    return x, y, yaw


if __name__ == "__main__":
    old, new = map(Path, sys.argv[1:3])
    log, shifts = counts(old)
    assert len(shifts) >= 5
    raw_check(old)
    # 固定相同观测、相同姿态。把对照版每次重选之前已收到的圈交给新版重画。
    checks = [line for line in log if line.startswith("latest sketch ")]
    for line, check in zip(shifts, checks):
        xy = ast.literal_eval(line[line.index("("):])[:2]
        replay(old, int(check.split()[2]), xy)
    lines, shifts = counts(new)
    raw_check(new)
    end = ast.literal_eval(next(l[4:] for l in lines if l.startswith("end ")))
    assert end["contacts"] == 0 and not end["walking"] and any(l.startswith("result True") for l in lines)
    x, y, yaw = furniture(new)
    start = float(next(l.split()[0] for l in lines if "启动原厂雷达建图" in l))
    times = np.array([m["t"] for m in sweeps(new)])
    checks = [line for line in lines if line.startswith("latest sketch ")]
    for j, line in enumerate(shifts):
        xy = ast.literal_eval(line[line.index("("):])[:2]
        # 旧日志只有相对时间，复核附近几圈。新版直接按记录的圈数回放。
        n = np.searchsorted(times-times[0], float(line.split()[0])-start)
        for i in ([int(checks[j].split()[2])] if checks else range(max(1, n-2), n+2)):
            (u, v), dist = replay(new, i, xy)
            point = x+u*math.cos(yaw)-v*math.sin(yaw), y+u*math.sin(yaw)+v*math.cos(yaw)
            print("world xy", np.round(point, 3))
            assert dist > .20
    print("PASS")

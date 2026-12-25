"""office 已建地图。每段只调用一次 Skills.go_to，使用真实窄段控制和 MuJoCo 双雷达。"""
import argparse
import contextlib
import json
import math
import os
import random
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from rua import skills
from rua.config import Config
from rua.scene import Scene
from rua.tests.office_roundtrip import Office, Local, driver, robot, base, dog


def controller(folder, data, lab):
    r = Local(folder, data, lab)
    r.status.update(map_revision=data["revision"])
    config = Config(folder)
    h = Mock(robot=r, config=config, distance=0., policy=config["policy"])
    s = skills.Skills(h, None)
    s.scene = Scene(folder, data)
    s.progress = s.remember = Mock()
    r.photo = Mock(return_value={})
    return s, r


def pauses(track):
    # 连续半秒无平移、无转向指令。另用位姿范围统计 2.5 秒内未移动也未转身的停滞。
    moving = np.flatnonzero(np.any(np.abs(track[:, 4:]) > .001, axis=1))
    stops = 0
    if len(moving):
        gaps = track[moving[1:], 0] - track[moving[:-1]+1, 0]
        stops = int(np.count_nonzero(gaps >= .499))
    track[:, 3] = np.unwrap(track[:, 3])
    ends = np.searchsorted(track[:, 0], track[:, 0]+2.499)
    idle = [np.linalg.norm(np.ptp(track[i:j+1, 1:3], axis=0)) < .06 and
            np.ptp(track[i:j+1, 3]) < .09 for i, j in enumerate(ends) if j < len(track)]
    return stops, int(np.count_nonzero(np.diff(np.r_[False, idle].astype(int)) == 1))


def run(folder, trips, extra):
    data = json.loads((folder / "scene.json").read_text())
    lab = Office(folder, data)
    b = lab.body
    rng = random.Random(226)

    def pose():
        return (*b.data.qpos[:2], b.yaw())

    def place(start, offset):
        assert lab.target is None and not lab.remote_enabled
        x, y, yaw = start
        b.place(x, y, yaw+math.radians(offset))
        lab.sleep(.8)
        assert b.hits == 0

    def leg(source, dest, offset=0., start=None):
        if start is not None or offset:
            place(start or pose(), offset)
        s, r = controller(folder, data, lab)
        s.begin()
        yaw = math.degrees(r.pose[2])
        lab.stamps.clear()
        t, hits = lab.clock, b.hits
        with patch.object(r, "goto", wraps=r.goto) as goto:
            try:
                result = s.go_to(target=dest)
            except Exception as error:
                print("failed", i, source, dest, r.pose, r.leg, lab.clock-t, b.hits, str(error), flush=True)
                raise
        dt = lab.clock-t
        stops, stalls = pauses(np.array(lab.stamps))
        lab.sleep(1.5)
        row = dict(trial=i, route=source+"-"+dest, offset=round(offset, 2), yaw=round(yaw, 2),
                   seconds=round(dt, 2), stops=stops, stalls=stalls, hits=b.hits-hits,
                   goto=goto.call_count, recoveries=sum(r.recoveries.values()), detours=result["detours"],
                   error_m=round(result["error_m"], 3), posture=b.posture())
        print(json.dumps(row), flush=True)
        assert row["goto"] == 1 and result["stopped"] and row["error_m"] < .30
        assert not b.hits and b.posture() == "standing" and not lab.remote_enabled
        return pose()

    with patch.object(driver, "time", lab), patch.object(robot, "time", lab), \
            patch.object(base, "time", lab), patch.object(dog, "time", lab), \
            patch.object(skills, "Watch", lambda *a: contextlib.nullcontext()):
        p1 = None
        for i, sign in enumerate([0]*trips + ([1, -1] if extra else []), 1):
            # 同一个 r1 到达姿态分两路走。r3→r1→r2 在 r1 处始终连续，不重置朝向。
            def offset():
                return sign*rng.uniform(30., 150.)
            r1 = leg("p1", "r1", offset(), p1)
            p1 = leg("r1", "p1", offset())
            leg("r1", "r3", offset(), r1)
            leg("r3", "r1", offset())
            leg("r1", "r2")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--trips", type=int, default=5)
    cli.add_argument("--no-extra", action="store_true")
    args = cli.parse_args()
    os.environ.update(GO2_RUA_LAYOUT="office", GO2_RUA_DOORS="open")
    run(args.folder, args.trips, not args.no_extra)

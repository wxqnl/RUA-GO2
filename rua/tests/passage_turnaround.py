"""MuJoCo 加测。起点或目标落在窄段正中，掉头必须先直行离开门框或家具。"""
import json
import math
from unittest.mock import patch

import numpy as np

from rua.native import driver
from rua.tests.narrow_lab import Passage, scene


def trial(body, width, furniture, entering):
    half = .50 if furniture else .10
    start = (3., 2., math.pi) if entering else (1.55, 2., 0.)
    goal = (4.45, 2., 0.) if entering else (3., 2., math.pi)
    body.place(*start)
    gate = dict(width=width, center=(3., 2.), yaw=0., index=0, half=half)
    lab = Passage(body, 226)
    lab.sleep(.25)
    lab.stamps.clear()
    began = lab.clock
    with patch.object(driver, "time", lab):
        lab.driver.navigate([goal], crossings=[gate])
        dt = lab.clock-began
        lab.sleep(1.5)
    track = np.asarray(lab.stamps)
    turning = (np.abs(track[:, 6]) > .1) & (np.hypot(*track[:, 4:6].T) < .001)
    x, y = track[turning, 1:3].T
    gap = np.hypot(np.maximum(0., np.abs(x-3.)-half), np.maximum(0., width/2-np.abs(y-2.)))
    error = math.dist(body.data.qpos[:2], goal[:2])
    yaw = abs(driver.wrap(body.yaw()-goal[2]))
    print(json.dumps(dict(width=width, kind="gap" if furniture else "door",
                          phase="entry" if entering else "exit", seconds=round(dt, 2),
                          first_turn_x=round(x[0], 3), min_clearance=round(gap.min(), 3),
                          hits=body.hits, error_m=round(error, 3), error_deg=round(math.degrees(yaw), 2))),
          flush=True)
    assert np.all(x < 3.-half if entering else x > 3.+half)
    assert gap.min() >= driver.TURN_RADIUS and not body.hits and not lab.remote_enabled
    assert error < .18 and yaw < .20 and body.posture() == "standing"


if __name__ == "__main__":
    for opening in (.70, .80, .90):
        for long_gap in (False, True):
            b, _ = scene(opening, long_gap)
            for entrance in (True, False):
                trial(b, opening, long_gap, entrance)

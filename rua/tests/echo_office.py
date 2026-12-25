"""仅在隔离的 MuJoCo office 进程旁运行。使用 R1 的探索、采集、保存与定位，不调用外部模型。"""
import json
import os
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from rua.config import Config
from rua.harness import Harness
from rua.native import robot
from rua.skills import Skills


def truth():
    with urlopen("http://127.0.0.1:18876/truth", timeout=3.) as stream:
        packet = json.load(stream)
    assert packet["layout"] == "office" and packet["doors"] == "open"
    return packet


class NoOCR:
    provider = "script"

    def sign(self, path):
        return None, 0


def run():
    assert os.environ["GO2_RUA_SIM_DOMAIN"] == "96"
    initial = truth()
    print("initial", initial)
    folder = Path(os.environ["GO2_RUA_HOME"])
    assert not (folder/"config.json").exists()
    config = Config(folder)
    config["robot"].update(motion=True, interface="lo", speed=.3, ssh="")
    config["policy"]["confirm"] = "none"
    control = os.environ.get("ECHO_CONTROL") == "1"
    if control:  # 旧版只复现与 15:45 存档相同的五站，避免失败后继续试探
        config["explore"]["max_stops"] = 5
    # 只重定向仿真关键帧缓存，避免与并行仿真同名。
    robot.FAKE = ("import rua.native.driver as d;d.SHOTS=" + repr(str(folder/"shots")) + ";" + robot.FAKE)
    r = robot.NativeRobot(config, fake=True)
    assert r.simulated and "--fake" in r.command() and "lo" in r.command()
    start = time.monotonic()
    try:
        r.start()
        time.sleep(3.)
        print("health", r.refresh()["problems"])
        h = Harness(r, config)
        h.begin()
        s = Skills(h, NoOCR())
        s.begin("探索当前办公室")
        original, sketch = s.progress, r.sketch
        events = []
        latest = None

        def snapshot():
            nonlocal latest
            latest = sketch()
            return latest

        def progress(text, ratio=None):
            pose = r.pose
            print(round(time.monotonic()-start, 2), text, pose)
            if "偏离安全站位" in text:
                rc = np.argwhere(latest.cells >= 2)
                points = latest.origin + (rc[:, ::-1]+.5) * latest.res
                dist = np.linalg.norm(points - pose[:2], axis=1)
                events.append(float(dist.min()))
                print("latest sketch", len(r.rays), "nearest", points[dist.argmin()].round(3),
                      "distance", round(events[-1], 3))
            original(text, ratio)

        r.sketch = snapshot
        s.progress = progress
        call = r.call

        def record(op, *args, **kw):
            begin = time.monotonic()
            result = call(op, *args, **kw)
            if op in ("walk", "follow"):
                print(json.dumps(dict(op=op, goal=kw.get("degrees"), actual=result.get("turned_deg"),
                                      reason=result["reason"], seconds=round(time.monotonic()-begin, 2))))
            return result

        r.call = record
        cloud = r.cloud
        with (folder / "sweeps.jsonl").open("w") as capture:
            def collect(msg):
                if r.scanning and msg.get("origin"):
                    print(json.dumps(msg), file=capture)
                cloud(msg)
            r.cloud = collect
            try:
                result = h.invoke(s, "explore", {})
            finally:
                r.cloud = cloud
        state = truth()
        print("result", result["ok"], result["summary"], "located", r.located, "map", r.map,
              "wall_s", round(time.monotonic()-start, 1))
        print("end", state)
        assert not state["contacts"] and not state["walking"]
        if control:
            assert len(events) == 5
            return
        assert result["ok"] and r.map and r.located and all(x > .20 for x in events)
        floor, points = r.map_data(r.map)
        print("saved", floor["resolution"], len(points), "points", len(s.scene.frames), "frames")
        assert len(points) > 1000 and len(s.scene.frames) > 0
    finally:
        r.close()


if __name__ == "__main__":
    run()

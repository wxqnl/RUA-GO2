"""真机参数，使用内存控制台、假驱动传输。在读请求体时注入随机延迟。"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
import json
import random
import sys
import threading
import time
from types import SimpleNamespace

from rua.console import Handler
from rua.tests.stop_checks import Case, physical, join, until, wait


def trial(i, rng, pool, counts):
    with Case() as c:
        physical(c)
        r = c.r
        active = threading.Event()
        issued = []

        def go(*args):
            issued.append(("navigate", c.h.epoch))
            active.set()
            wait(r.halt)
            r.check_halt()

        c.move = go
        r.retarget.side_effect = lambda *a: issued.append(("retarget", c.h.epoch))
        r.gesture = lambda *a: issued.append(("gesture", c.h.epoch))
        r.light = lambda *a: issued.append(("light", c.h.epoch))
        assert c.post("去前台") == 200
        until(lambda: c.h.approval)
        grant = c.h.approval["id"]
        assert c.h.approve(grant, True, "task")
        wait(active)
        old = c.a.thread
        gate = threading.Barrier(6)

        def request(text, delay):
            raw = json.dumps(dict(text=text)).encode()
            result = []

            class SlowBody(io.BytesIO):
                def read(self, n):
                    gate.wait(3)
                    time.sleep(delay)
                    return super().read(n)

            req = SimpleNamespace(server=c.server, path="/api/message", valid=lambda: True,
                                  headers={"Content-Length":str(len(raw)), "X-RUA":"in-memory"},
                                  rfile=SlowBody(raw), send_json=lambda data, status: result.append((status,data)))
            Handler.do_POST(req)
            return result[0]

        spoken = bool(rng.getrandbits(1))
        drop = (i % 4 != 0)

        def interrupt(delay, disconnect):
            gate.wait(3)
            time.sleep(delay)
            if disconnect:
                if drop:
                    r.lost()
                    r.up = False
                    time.sleep(.0008)
                    r.up, r.heard = True, time.monotonic()
            else:
                assert c.post("停" if spoken else None) == 200

        # 这四条在两个取消入口之前全部到达，读完的时间可以晚于停止。
        jobs = [pool.submit(request, text, rng.uniform(0, .006))
                for text in ("去车位", "改去出口", "停下再坐下", "开灯")]
        stops = [pool.submit(interrupt, rng.uniform(0, .005), d) for d in (True, False)]
        for job in stops:
            job.result(timeout=5)
        replies = [job.result(timeout=5) for job in jobs]
        join(old)
        assert all(code == 409 and data["error"] == "正在执行，请先停止" for code, data in replies), replies
        assert not c.h.approval and not c.h.task_ok and c.a.thread is old and r.halt.is_set()
        assert issued == [("navigate", 0)], (i, issued)
        counts["rounds"] += 1
        counts["button" if not spoken else "spoken"] += 1
        counts["disconnect"] += drop
        counts["busy_rejected"] += len(replies)
        counts["motion_after_cancel"] += sum(epoch > 0 for _, epoch in issued)


def run(n=120, seed=292412):
    counts = Counter()
    rng = random.Random(seed)
    with ThreadPoolExecutor(6) as pool:
        for i in range(n):
            trial(i, rng, pool, counts)
    print("seed", seed, dict(counts))
    assert counts["motion_after_cancel"] == 0 and counts["busy_rejected"] == 4*n


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))

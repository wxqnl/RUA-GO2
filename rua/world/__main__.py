"""python -m rua.world  启动 MuJoCo 里的 Go2。对外只有回环网卡上的原厂 DDS 接口，和 127.0.0.1 上的旁观页面。"""
import argparse
import multiprocessing
import os
import signal
import sys
import threading
import time

from .layouts import LAYOUTS, current, subdir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interface", default="lo", choices=("lo", "lo0"))
    parser.add_argument("--view-port", type=int, default=18871)
    parser.add_argument("--layout", choices=LAYOUTS, default=os.getenv("GO2_RUA_LAYOUT", "classic"))
    parser.add_argument("--start", type=float, nargs=3, metavar=("X", "Y", "YAW"))
    args = parser.parse_args()
    os.environ["GO2_RUA_LAYOUT"] = args.layout
    try:
        subdir()
    except (KeyError, ValueError) as e:
        parser.error(str(e))
    if args.start is None:
        args.start = current().start
    os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "cgl")

    from unitree_sdk2py.core.channel import ChannelPublisher

    from . import body, eye
    from .dog import SimDog
    from .ros import Extras
    from .vendor import Vendor

    context = multiprocessing.get_context("spawn")
    state, order, lock, stop = context.RawArray("d", 64), context.RawArray("d", 8), context.Lock(), context.Event()
    ours, theirs = context.Pipe()
    parts = [context.Process(target=body.main, args=(state, order, lock, stop, args.start), name="物理", daemon=True),
             context.Process(target=eye.main, args=(state, lock, theirs, args.view_port, stop), name="画面", daemon=True)]
    for part in parts:
        part.start()
    while not state[37]:                                   # 等狗站好
        if not parts[0].is_alive():
            sys.exit("物理进程没有启动")
        time.sleep(.05)
    asking = threading.Lock()

    def head():
        with asking:
            ours.send(1)
            return ours.recv_bytes() if ours.poll(3.) else b""
    dog = SimDog(state, order, lock, head, args.start)
    vendor = Vendor(dog, args.interface)
    vendor.extras = Extras(dog, ChannelPublisher)
    vendor.serve()
    print("MuJoCo 里的 Go2 已就绪，旁观页面 http://127.0.0.1:%d/" % args.view_port, flush=True)
    done = threading.Event()
    for name in (signal.SIGTERM, signal.SIGINT):
        signal.signal(name, lambda *_: done.set())
    while not done.wait(.5):
        dead = [p.name for p in parts if not p.is_alive()]
        if dead:
            print("%s进程退出了" % "、".join(dead), file=sys.stderr, flush=True)
            break
    stop.set()
    for part in parts:
        part.join(2)
        if part.is_alive():
            part.kill()
    os._exit(0)                                            # SDK 的后台线程不会自己结束


if __name__ == "__main__":
    main()

"""场景选择。控制台只获得引导语和旁观参数，不获得家具或导航目标坐标。"""
import math
import os
from collections.abc import Callable
from dataclasses import dataclass


def classic(b):
    b.shell()
    b.table()
    b.furniture()


def rooms(b):
    b.rooms()


def clutter(b):
    from .clutter import furnish
    b.rooms()
    furnish(b)


def office(b):
    from .office import furnish
    furnish(b, doors())


def doors():
    mode = os.getenv("GO2_RUA_DOORS", "open")
    if mode not in ("photo", "open"):
        raise ValueError("GO2_RUA_DOORS 只能选 photo 或 open")
    return mode


@dataclass(frozen=True)
class Layout:
    draw: Callable
    start: tuple
    center: tuple
    label: str = "模拟"
    spot: str = "起点"
    guide: tuple = ()
    overview: bool = False
    distance: float = 10.6
    preferred: str = ""

    def ui(self):
        return dict(label=self.label, spot=self.spot, guide=self.guide, overview=self.overview,
                    distance=self.distance, preferred=self.preferred)


AB = ("去看看 A 房间里有什么", "B 房间呢？", "回到 A 房间的笔记本电脑旁边")
HALL = (-4.2, -1., 0.), (0., 1.05, .2)
LAYOUTS = {
    "classic": Layout(classic, (0., 0., 0.), (0., 0., .2)),
    "rooms": Layout(rooms, *HALL, "模拟", "走廊起点", AB, preferred="A"),
    "clutter": Layout(clutter, *HALL, "模拟 · 多障碍", "走廊起点", AB, True, preferred="A"),
    "office": Layout(office, (1.25, -.35, math.pi/2), (1.25, -3.46, .2), "模拟 · 办公室", "办公室起点",
                     ("探索一下办公室", "沿着走廊去看看实验室", "回到办公室工作台的笔记本电脑旁边"), True, 18.5, "办公室"),
}


def current():
    return LAYOUTS[os.getenv("GO2_RUA_LAYOUT") or "classic"]


def interference():
    return current().draw is office and os.getenv("GO2_RUA_REAL_NOISE", "0") == "1"


def subdir():
    """不同门态、噪声和场景不复用地图。保留三个既有场景的目录。"""
    layout = current()
    if layout.draw is classic:
        return ""
    name = os.environ["GO2_RUA_LAYOUT"]
    if layout.draw is office:
        if os.getenv("GO2_RUA_REAL_NOISE", "0") not in ("0", "1"):
            raise ValueError("GO2_RUA_REAL_NOISE 只能选 0 或 1")
        name += ("-photo" if doors() == "photo" else "") + ("-noise" if interference() else "")
    return name


def isolated(base):
    """直接启动控制台时也分开存放。up.sh 传入的已经是独立目录。"""
    if current().draw is not office:
        return base
    folder = subdir()
    return base if base.name == folder else base / folder


if __name__ == "__main__":
    try:
        print(subdir())
    except KeyError:
        raise SystemExit("场景只能选 " + "、".join(LAYOUTS))
    except ValueError as e:
        raise SystemExit(str(e))

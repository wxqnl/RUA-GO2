"""将离线办公室试走叠到同坐标系的真机点云上。只读输入，不做 ICP，也不单独平移家具。"""
import math

import numpy as np
from PIL import Image, ImageDraw

from rua.world.office_art import font

# 两个平面端点和高度范围。选择朝向室内的可见边，不能拿背墙替柜门打分。
EDGES = [
    ("西墙", (-1.60, -1.32), (-1.60, 2.72), (.98, 2.1)),
    ("东墙", (2.32, -1.53), (2.32, 1.39), (.14, 1.65)),
    ("北窗及卷帘", (-1.55, 3.57), (2.24, 3.57), (1.15, 2.3)),
    ("玻璃隔断", (-1.5, -2.65), (1.25, -2.65), (.12, 1.88)),
    ("办公室门扇", (2.23, -2.61), (2.155, -1.835), (.23, 1.49)),
    ("白色工作台前沿", (-1.54, -1.43), (.71, -1.43), (.68, .77)),
    ("白色工作台右沿", (.76, -2.60), (.76, -1.46), (.68, .77)),
    ("大桌前挡板", (.10, 1.28), (.97, 1.28), (.10, .73)),
    ("大桌右侧", (1., 1.34), (1., 2.91), (.14, .75)),
    ("沙发坐垫前沿", (-.67, -.30), (-.67, 1.46), (.17, .414)),
    ("沙发靠背", (-1.30, -.152), (-1.30, 1.29), (.62, .85)),
    ("书柜正面", (1.87, 1.48), (1.87, 2.78), (.13, .78)),
    ("书柜侧面", (1.90, 1.45), (2.30, 1.45), (.10, 1.60)),
    ("窗边矮柜", (-.80, 2.78), (.17, 2.78), (.04, .68)),
    ("茶水柜", (-1.18, -1.), (-1.18, -.63), (.09, .79)),
    ("台下大纸箱", (-.15, -2.10), (.70, -2.19), (.06, .62)),
    ("台下小纸箱", (.33, -1.676), (.635, -1.676), (.035, .20)),
    ("台下小纸箱侧面", (.32, -1.906), (.32, -1.676), (.035, .16)),
    ("显示器一", (.122, 1.66), (.602, 1.504), (.935, 1.28)),
    ("门后布包", (2.02, -1.795), (2.02, -1.46), (.045, .175)),
    ("路由器", (2.08, -.50), (2.08, -.22), (.014, .19)),
    ("窗角方柱", (2.1, 3.1), (2.32, 3.1), (.12, 1.82)),
    ("圆桌上的纸箱", (-.85, -.41), (-.54, -.41), (.78, .90)),
    ("双臂机器人立柱", (-.98, -1.92), (-.82, -1.92), (.84, 1.4)),
    ("笔记本屏幕", (-.22, -2.07), (.14, -2.07), (.82, 1.01)),
    ("主从小臂", (.35, -1.55), (.65, -1.55), (.77, .92)),
    ("桌上杂物", (.55, 1.32), (.95, 1.32), (.80, .92)),
    ("显示器二", (.775, 2.115), (.775, 2.635), (.94, 1.26)),
    ("地上白盒", (1.55, 1.65), (1.55, 2.15), (.025, .08)),
    ("蓝盒", (1.775, 3.), (2., 3.), (.06, .30)),
]
CIRCLES = [
    ("圆桌外缘", (-.52, -.57), .40, (.70, .78)),
    ("绿萝花盆", (-1.225, 3.075), .20, (.06, .485)),
    ("水桶", (1.662, 3.131), .086, (.06, .25)),
    ("台面绿植花盆", (.826, 3.02), .049, (.80, .90)),
]

NOTES = {
    "办公室门扇": "门态不同，原切片多为东墙，不能当作门板误差",
    "窗角方柱": "按照片补建",
    "台下大纸箱": "按修订的斜前沿分段，箱高 63 厘米，取高 6 至 62 厘米的回波",
    "台下小纸箱": "实测前沿 y 约为 −1.676 米，整箱向隔断移 5.6 厘米",
    "路由器": "低矮且有线缆和天线，混入邻近回波",
    "圆桌外缘": "各扇区取半径 P95，可能混入椅背",
    "圆桌密集带": "原算法，包含水平桌面，供复核",
    "绿萝花盆": "靠墙，局部被遮挡",
    "桌上杂物": "照片估算，回波无法逐件对应",
    "蓝盒": "照片估算，附近有桶和墙柱，无法确认同一面",
}
PHOTO = {"圆桌上的纸箱", "双臂机器人立柱", "笔记本屏幕", "主从小臂", "桌上杂物", "显示器二",
         "地上白盒", "蓝盒", "水桶", "台面绿植花盆", "窗角方柱"}


def profile(cloud, a, b, height, circle=False, rim=False):
    low, high = height
    if circle:
        radius = b
        size = math.tau * b
    else:
        size = math.dist(a, b)
        v = (np.array(b)-a)/size
    xyz = cloud[(cloud[:, 2] >= low) & (cloud[:, 2] <= high), :2] - a
    if circle:
        x = (np.arctan2(xyz[:, 1], xyz[:, 0])+np.pi)*radius
        y = np.hypot(*xyz.T)-radius
    else:
        x, y = xyz @ v, xyz @ [-v[1], v[0]]
    valid = (x >= 0) & (x < size) & (np.abs(y) <= .15)
    # 沿边分成约 8 cm 的小段。每段两组点各自找最密的 4 cm 带，取其中位位置。
    count = max(3, round(size/.08))
    i = (x[valid]*count/size).astype(int)
    y = y[valid]
    values = np.full(count, np.nan)
    for j in range(count):
        segment = y[i == j]
        if len(segment) < 4:
            continue
        if rim:
            # 台面内部的水平回波比窄边更密，用扇区外分位数估计轮廓，保留密集带作对照。
            values[j] = np.percentile(segment, 95)
            continue
        segment.sort()
        ends = np.searchsorted(segment, segment+.04, side="right")
        populations = ends - np.arange(len(ends))
        start = np.argmax(populations)
        if populations[start] >= 4:
            values[j] = np.median(segment[start:ends[start]])
    return values


def measure(label, a, b, z, real, sim, circle=False, rim=False):
    both = np.array([profile(cloud, a, b, z, circle, rim) for cloud in (real, sim)])
    used = np.isfinite(both).all(0)
    delta = np.abs(both[0, used] - both[1, used])*100
    valid = len(delta) >= 3
    note = NOTES.get(label, "")
    if label in PHOTO and not note:
        note = "照片估算"
    if not valid:
        state = "样本不足"
    elif label == "办公室门扇":
        state = "门态不符"
    elif label == "圆桌密集带":
        state = "参考"
    elif label in PHOTO:
        state = "参考"
    elif np.median(delta) > 5:
        state = "中位超差"
    elif len(delta)*2 < len(used):
        state = "覆盖有限"
    elif (delta > 5).any():
        state = "局部超差"
    else:
        state = "可比段达标"
    return dict(label=label, state=state, note=note, slices=int(used.sum()), total=len(used),
                a=a, b=b, z=z, indices=np.flatnonzero(used).tolist(),
                profile_cm=np.round(delta, 2).tolist(), over5=int((delta > 5).sum()),
                median_cm=round(float(np.median(delta)), 2) if valid else None,
                p90_cm=round(float(np.percentile(delta, 90)), 2) if valid else None,
                max_cm=round(float(delta.max()), 2) if valid else None)


def compare(real, sim):
    for label, a, b, z in EDGES:
        yield measure(label, a, b, z, real, sim)
    for label, a, b, z in CIRCLES:
        rim = label == "圆桌外缘"
        yield measure(label, a, b, z, real, sim, circle=True, rim=rim)
        if rim:
            yield measure("圆桌密集带", a, b, z, real, sim, circle=True)


def report(rows, root, real):
    door = real[(real[:, 0] > 1.4) & (real[:, 0] < 2.05) & (real[:, 2] > .2) & (real[:, 2] < 1.8)
                & (real[:, 1] > -2.80) & (real[:, 1] < -2.53), 1]
    lines = [
        "# 办公室 XT16 边线偏差", "",
        "单位为厘米。比较同一坐标系中的实测点和绕行回波，不做二次配准或单件平移。"
        "平面沿边约每 8 厘米分段，圆形按相同弧长分区，在预设高度和边线两侧各 15 厘米范围内，"
        "分别取最密的 4 厘米带的中位位置。每带至少 4 点，取两侧位置之差的绝对值。"
        "圆桌另以各扇区半径第 95 百分位估计外缘。两种结果均列出。", "",
        "可比段少于 3 段不报统计值。P90 表示 90% 的可比段偏差不超过该值。"
        "“超差段”按未舍入值严格大于 5 厘米计，任何一段超差都不算整条边达标。"
        "照片推算的小件只作参考，数值可能来自邻近物体。覆盖不足一半时请结合叠图判断。", "",
        "| 边线 | 可比段 / 总段 | 中位 | P90 | 最大 | 超差段 | 判定 | 说明 |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        values = ["—" if r[k] is None else f"{r[k]:.2f}" for k in ("median_cm", "p90_cm", "max_cm")]
        over = r["over5"] if r["median_cm"] is not None else "—"
        lines.append(f"| {r['label']} | {r['slices']} / {r['total']} | {' | '.join(values)} | {over} "
                     f"| {r['state']} | {r['note']} |")
    lines.extend(["", "## 无法直接比较的部分", ""])
    if len(door):
        lines.append(f"- 实测门洞中段（x 1.40 至 2.05 米，高 0.2 至 1.8 米）在门墙前后约 14 厘米内有 "
                     f"{len(door):,} 个回波，y 中位数为 {np.median(door):.3f} 米。"
                     "形态与闭门相符。仿真按照片打开 85°，表中门扇的切片差仅供排查。")
    lines.extend(["- 四把办公室椅子保留在叠图，位置依照片摆放，均不评分。地上黑线仅做外观，无模拟雷达回波。",
                  "- 走廊和实验室无实测基准。A101A 与福字门只核对模型开度和间距，不给出实测误差。",
                  "- 分段编号、取样高度、平面端点或圆心半径及全部分段误差保存在同目录的 edges.json。"])
    (root/"偏差表.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def density(points, scale, w, h):
    x, y = points[:, :2].T
    i, j = ((x+1.96)*scale).astype(int), ((3.82-y)*scale).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < w) & (j < h) & (points[:, 2] > .08) & (points[:, 2] < 2.2)
    pix = np.bincount(j[ok]*w+i[ok], minlength=w*h).reshape(h, w)
    return np.sqrt(np.clip(np.log1p(pix) / np.log(1+max(2, np.percentile(pix[pix > 0], 95))), 0., 1.))


def plot(real, sim, path, target):
    scale, w, h = 200, 920, 1380
    a, b = [density(c, scale, w, h)[..., None] for c in (real, sim)]
    dark, mint, amber, white = np.array([[14, 26, 36], [53, 202, 207], [255, 157, 56], [252, 249, 217]])
    def overlay(a, b):
        img = dark*(1-np.maximum(a, b)) + mint*np.maximum(a-b, 0) + amber*np.maximum(b-a, 0) + white*np.minimum(a,b)
        return Image.fromarray(img.astype("uint8"))
    for k, img in [("real", overlay(a, 0)), ("sim", overlay(0, b)), ("overlay", overlay(a, b))]:
        pen = ImageDraw.Draw(img)
        if k != "real":
            route = [(int((x+1.96)*scale), int((3.82-y)*scale)) for x,y in path[:, 1:3]]
            pen.line(route, fill="#f27bd3", width=3)
            x, y = route[0]
            pen.ellipse((x-8, y-8, x+8, y+8), fill="#f27bd3", outline="white", width=2)
        pen.line((52, h-22, 52+scale, h-22), fill="white", width=3)
        for x in (52, 52+scale):
            pen.line((x, h-29, x, h-15), fill="white", width=3)
        pen.text((52, h-45), "1 m", fill="white", font_size=18)
        if k == "overlay":
            panel = Image.new("RGB", (w, h+118), tuple(dark))
            panel.paste(img, (0, 118))
            pen = ImageDraw.Draw(panel)
            pen.text((38, 14), "办公室  /  XT16 俯视叠图", font=font(30), fill="white")
            pen.text((w-252, 22), "↑ 窗户     → 书柜", font=font(21), fill="#b9c9ce")
            for x, name, color in ((40, "真机实测", mint), (246, "模拟回波", amber),
                                   (456, "重叠区域", white), (668, "模拟路径", (242, 123, 211))):
                pen.rounded_rectangle((x, 78, x+28, 88), 5, fill=tuple(color))
                pen.text((x+40, 66), name, font=font(22), fill="#e4efef")
            img = panel
        img.save(target/(k+".png"))

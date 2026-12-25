"""办公室、过道和实验室。尺寸单位为米，静态物体由仿真器生成，不给导航程序传地图。

坐标来自 2026-12-23 的 layout.json。办公室的外框和主要家具由 XT16 测得；
椅子以拍摄当天的位置为准。门扇、摆件和装饰依据照片，走廊长度、实验室均为占位。
"""
import math
from contextlib import contextmanager

import mujoco
import numpy as np

from . import office_art as art
from .room import keyboard

PURE = (255, 255, 255)
WHITE, WALL, DARK, INK = (234, 232, 227), (244, 244, 242), (48, 49, 52), (26, 27, 29)
METAL, BROWN, BLUE = (155, 158, 159), (104, 92, 85), (47, 74, 126)
GRAY, RED, BLACK = (149, 147, 140), (163, 43, 33), (37, 37, 40)
TRIM = dict(group=0, contype=0, conaffinity=0)
GLASS = dict(group=4)
H = 2.66
BENCH_LEGS = (-1.50, -.40, .724)
# 大箱以实测前沿两端为准，旋转后最靠隔断的角止于 y=-2.60。
BIG_LEFT, BIG_RIGHT = (-.15, -2.10), (.70, -2.19)
BIG_ANGLE = math.atan2(BIG_RIGHT[1]-BIG_LEFT[1], BIG_RIGHT[0]-BIG_LEFT[0])
BIG_DEPTH = (BIG_RIGHT[1]+2.60)/math.cos(BIG_ANGLE)
SMALL_FRONT = -1.676


def yaw(degrees):
    a = math.radians(degrees)/2
    return [math.cos(a), 0, 0, math.sin(a)]


class Parts:
    def __init__(self, b):
        self.b, self.box, self.quad = b, b.box, b.quad
        self.rng = np.random.default_rng(226)
        for name, color in (("walnut", BROWN), ("beech", (213, 191, 163))):
            b.paint(art.surface(color, 1.7, 3), name, uniform=1., specular=.06)
        b.paint(art.surface((179, 143, 101), speckle=10), "card", uniform=2., specular=.02)
        b.paint(art.surface((236, 235, 233), speckle=2), "ceiling", uniform=1., emission=.18)
        b.paint(art.surface((172, 174, 176), speckle=2), "shade", uniform=1., specular=.035)
        b.paint(art.mesh_fabric(), "woven", rgba=[1, 1, 1, .76], specular=.18)
        b.spec.add_material(name="leather", specular=.63, shininess=.27)
        self.pads = {}
        # 叶片的外轮廓和中脉。左右各一半向下自然卷曲。
        verts, uv, faces = [], [], []
        for j, width in enumerate((.24, .85, 1., .98, .78, .54, .28, .01)):
            t = j/7
            for u in (-1., 0., 1.):
                verts.extend((.075*width*u, .18*t, -.19*t*t-.028*abs(u)*width))
                uv.extend(((u+1)/2, t))
            if j:
                for i in (3*j, 3*j+1):
                    faces.extend((i-3, i-2, i, i, i-2, i+1))
        b.paint(art.leaf(), "leaf", specular=.3)
        for suffix, scale in (("big", 1.), ("small", .245)):
            back = np.array(verts).reshape(-1, 3)-[0, 0, .001]
            b.spec.add_mesh(name="leaf_"+suffix, uservert=np.r_[verts, back.ravel()]*scale,
                            userface=faces+[i+len(back) for i in reversed(faces)], usertexcoord=uv*2,
                            inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        b.spec.add_material(name="chrome", rgba=[.62, .63, .64, 1], specular=.95, shininess=.47)
        b.spec.add_material(name="gunmetal", specular=.38, shininess=.42)

    @contextmanager
    def local(self, x, y, z, degrees=0, name=""):
        parent = self.b.world
        self.b.world = parent.add_body(name=name, pos=[x, y, z], quat=yaw(degrees))
        try:
            yield
        finally:
            self.b.world = parent

    def geom(self, kind, size, color, **opts):
        return self.b.world.add_geom(type=kind, size=size, rgba=[*(v/255 for v in color), 1], **{"group": 1, **opts})

    def rod(self, a, b, r, color, **opts):
        return self.geom(mujoco.mjtGeom.mjGEOM_CYLINDER, [r, 0, 0], color, fromto=[*a, *b], **opts)

    def pot(self, x, y, z, radius, h, color, **opts):
        return self.rod((x, y, z), (x, y, z+h), radius, color, **opts)

    def soft(self, where, size, color, **opts):
        return self.geom(mujoco.mjtGeom.mjGEOM_ELLIPSOID, size, color, pos=where, **opts)

    def wire(self, path, r=.005, color=INK, **opts):
        for a, b in zip(path, path[1:]):
            self.rod(a, b, r, color, **{**TRIM, **opts})

    def cushion(self, center, extent, corner, color, **opts):
        # 沿圆角长方体的法线采样，加一点软垫的鼓度，轮廓也供射线和碰撞使用。
        key = (extent, corner)
        if key not in self.pads:
            name = self.pads[key] = "pad%d" % len(self.pads)
            v = np.array([-1., -.58, -.28, -.06, 0., .06, .28, .58, 1.])
            grid = np.stack(np.meshgrid(v, v, v), -1).reshape(-1, 3)
            n = grid[np.abs(grid).max(1) == 1.]
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            xyz = np.tanh(32*n)*(np.array(extent)-corner) + corner*n
            self.b.spec.add_mesh(name=name, uservert=xyz.ravel(), smoothnormal=True)
        self.geom(mujoco.mjtGeom.mjGEOM_MESH, [0]*3, color, pos=center, meshname=self.pads[key], **opts)

    def fabric(self, w, z0, z1, y0, y1):
        """弯曲网布的两面共用纹理。结构条独立建模，保留激光可穿过的空隙。"""
        name = f"woven{self.b.count}"
        self.b.count += 1
        xyz, uv, faces = [], [], []
        for j, t in enumerate(np.linspace(0., 1., 9)):
            for i, u in enumerate(np.linspace(-1., 1., 13)):
                if z1-z0 < .2:
                    x = w*u*(1-.27*(2*t-1)**4)
                else:
                    x = w*u*(1-.07*np.sin(t*math.pi))
                y = y0+(y1-y0)*t+.033*(1-u*u)-.014*np.sin(t*math.pi)
                xyz.extend((x, y, z0+(z1-z0)*t))
                uv.extend(((u+1)/2, 1-t))
                if i*j:
                    k = j*13+i
                    faces.extend((k-14, k-13, k, k-14, k, k-1))
        # 两个独立面，避免背面剔除，又不让两侧法线相互抵消。
        back = np.array(xyz).reshape(-1, 3) + [0, .0006, 0]
        faces += [i+len(back) for i in reversed(faces)]
        self.b.spec.add_mesh(name=name, uservert=xyz+back.ravel().tolist(), userface=faces, usertexcoord=uv*2,
                             inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        self.b.world.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, material="woven", **TRIM)


def lighting(p):
    b = p.b
    v = b.spec.visual
    v.headlight.ambient = [.705, .705, .715]
    v.headlight.diffuse = [.082]*3
    v.headlight.specular = [.025]*3
    v.quality.shadowsize, v.quality.offsamples = 1024, 4
    v.map.znear, v.map.shadowclip = .002, 2.
    v.global_.offwidth, v.global_.offheight = 1280, 1280
    b.spec.add_material(name="panel_light", rgba=[1., .995, .96, 1.], emission=.235)
    for x, y in ((.48, -1.05), (.48, 1.76), (1.6, -3.56), (.2, -7.), (3.8, -8.)):
        b.world.add_light(pos=[x, y, 2.55], dir=[0, 0, -1], diffuse=[.255, .252, .245], specular=[.095]*3,
                          cutoff=88, exponent=.7, attenuation=[1., .08, .125], castshadow=False)
        if y != -3.56:  # 走廊的灯带嵌在格栅中。
            p.box((x-.29, y-.29, 2.603), (x+.29, y+.29, 2.62), WHITE, material="panel_light", **TRIM)
    p.box((.06, 3.03, 2.552), (.90, 3.53, 2.60), WHITE, **TRIM)
    for x in (.21, .75):
        p.pot(x, 3.23, 2.56, .006, .1, METAL, **TRIM)
    for y in np.arange(2.0, 2.52, .034):
        p.box((.18, y, 2.646), (.74, y+.013, 2.658), GRAY, **TRIM)
    # 贴花只影响相机，天花板本身有厚度。
    for x in np.arange(-1.6, 2.33, .6):
        p.box((x-.006, -2.65, H-.003), (x+.006, 3.57, H), GRAY, **TRIM)
    for y in np.arange(-2.65, 3.58, .6):
        p.box((-1.6, y-.006, H-.003), (2.32, y+.006, H), GRAY, **TRIM)


def floor(p):
    b = p.b
    b.paint(art.vinyl(), "vinyl", uniform=.56, specular=.15)
    b.world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, .05], material="vinyl",
                     friction=[.8, .02, .01], group=1)
    rear = np.array([math.sin(BIG_ANGLE), -math.cos(BIG_ANGLE)]) * BIG_DEPTH
    footprint = [BIG_LEFT, BIG_RIGHT, BIG_RIGHT+rear, BIG_LEFT+rear]
    p.quad([(-1.6, -2.75, .0006), (2.32, -2.75, .0006), (2.32, 3.57, .0006), (-1.6, 3.57, .0006)],
           art.office_floor(footprint, SMALL_FRONT, BENCH_LEGS))
    b.paint(art.stone(), "porcelain", uniform=1/2.4,
            reflectance=.095, specular=.23, shininess=.35)
    b.world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[1.25, -3.55, .002], size=[4.75, .8, .05],
                     material="porcelain", **TRIM)
    b.paint(art.stone(True), "border", uniform=.6)
    for y in (-4.35, -2.92):
        p.box((-3.5, y, .002), (6., y+.17, .003), PURE, material="border", **TRIM)


def entry(p, length, angle, *, tag=None, handle_end=1, name):
    """局部 x 从铰链指向锁边。门把手和标签不改变低处可通行的几何。"""
    x, y, a = angle
    with p.local(x, y, 0., a, name):
        p.box((0., -.019, 0.), (length, .019, 2.1), PURE, material="beech", name=name+"-panel")
        for s in (1, -1):
            a, b = (length, 0.) if s > 0 else (0., length)
            y = s*.020
            p.quad([(a, y, 0), (b, y, 0), (b, y, 2.1), (a, y, 2.1)], art.wood_panel(length, 2.1, True))
            k = length-.075
            p.box((k-.02, min(s*.02, s*.029), .86), (k+.02, max(s*.02, s*.029), 1.035), METAL, **TRIM)
            p.rod((k, s*.029, .906), (k, s*.041, .906), .013, DARK, **TRIM)
            p.rod((k, s*.02, .965), (k, s*.085, .965), .013, METAL, material="chrome", **TRIM)
            p.rod((k, s*.085, .965), (k-.125, s*.085, .965), .014, METAL, material="chrome", **TRIM)
        p.box((length, -.013, .846), (length+.002, .013, 1.052), METAL, **TRIM)
        mid = length/2
        y = .022*handle_end
        if tag == "office":
            # 深灰色包边贴着四条窄边，锁舌面板保留在外侧。只改外观。
            for lo, hi in ((-.001, .010), (length-.010, length+.001)):
                p.box((lo, -.021, 0), (hi, .021, 2.1), DARK, material="gunmetal", **TRIM)
            for z in (0., 2.09):
                p.box((.010, -.021, z), (length-.010, .021, z+.010), DARK, material="gunmetal", **TRIM)
            p.quad([(mid+.125, y, 1.5), (mid-.125, y, 1.5), (mid-.125, y, 1.65), (mid+.125, y, 1.65)],
                   art.sign("办公室", (400, 240), "#d5d2c3", "#251e1a", 100))
        elif tag == "fu":
            p.quad([(mid, y, 1.225), (mid-.225*handle_end, y, 1.45), (mid, y, 1.675),
                    (mid+.225*handle_end, y, 1.45)], art.blessing(), .12)


def corridor(p, mode):
    # 门洞是实测/照片数据。两扇斜门按铰链旋转，最窄处是门角到对面门板的垂距。
    photo = mode == "photo"
    for a, b in ((-3.5, .66), (2.04, 2.87), (3.77, 6.)):
        p.box((a, -4.47, 0), (b, -4.35, H), WALL)
        p.box((a, -4.35, 0), (b, -4.337, .09), DARK, **TRIM)
    for a, b in ((.66, 2.04), (2.87, 3.77)):
        p.box((a, -4.47, 2.1), (b, -4.35, H), WALL)
        p.box((a-.045, -4.343, 2.1), (b+.045, -4.331, 2.15), DARK, **TRIM)
        for x in (a-.045, b):
            p.box((x, -4.346, 0), (x+.045, -4.33, 2.1), DARK, **TRIM)
    entry(p, .69, (.66, -4.41, -6 if photo else -90), tag="fu", name="lab_left")
    entry(p, .69, (2.04, -4.41, 180+(54 if photo else 90)), tag="fu", handle_end=-1, name="lab_right")
    entry(p, .88, (3.77, -4.41, 180+(70 if photo else 0)), tag="fu", handle_end=-1, name="side")
    p.quad([(1.42, -4.338, 2.15), (1.27, -4.338, 2.15), (1.27, -4.338, 2.25), (1.42, -4.338, 2.25)],
           art.sign("A101A", (360, 240), "#344158", "white", 101), .28)
    for x, text in ((2.1, "春风送暖入万家"), (2.64, "万事如意迎新春"), (.41, "岁岁平安迎福来")):
        p.quad([(x+.19, -4.34, 1.05), (x, -4.34, 1.05), (x, -4.34, 1.90), (x+.19, -4.34, 1.90)],
               art.sign(text, (160, 820), "#b52020", "#161318", 109, vertical=True, script=True))
    p.quad([(1.50, -4.328, 1.95), (1.14, -4.328, 1.95), (1.14, -4.328, 2.104), (1.50, -4.328, 2.104)],
           art.sign("新春大吉", (410, 170), "#9f2324", "#e8c379", 82, script=True))
    p.quad([(2.57, -4.345, 1.88), (2.21, -4.345, 1.88), (2.21, -4.345, 2.14), (2.57, -4.345, 2.14)],
           art.document())
    # 侧视时能透过格栅看到对面墙的上缘，吊顶及其收边均为黑色。
    p.box((-3.5, -4.35, 2.53), (6., -2.75, 2.54), INK, **TRIM)
    for y in (-4.35, -2.76):
        p.box((-3.5, y, 2.415), (6., y+.01, 2.53), INK, **TRIM)
    p.pot(1.52, -3.44, 2.378, .064, .065, WHITE, **TRIM)
    p.soft((1.52, -3.44, 2.38), (.049, .049, .053), INK, **TRIM)
    for x in np.arange(-3.4, 6., .16):
        p.box((x, -4.35, 2.44), (x+.054, -2.75, 2.52), WHITE, **TRIM)
    for x in (-2.68, -.76, 1.32, 3.40, 5.48):
        p.box((x, -4.22, 2.45), (x+.062, -2.85, 2.48), WHITE, material="panel_light", **TRIM)


def envelope(p):
    p.box((-1.7, -2.75, H), (2.42, 3.67, H+.1), PURE, material="ceiling")
    p.box((-1.7, -2.75, 0), (-1.60, 3.67, H), WALL, name="west")
    p.box((2.32, -2.75, 0), (2.42, 3.67, H), WALL, name="east")
    for x, a, b in ((-1.598, -2.65, 3.57), (2.318, 3.57, -2.65)):
        p.quad([(x, a, .08), (x, b, .08), (x, b, H), (x, a, H)],
               art.wall(abs(b-a), WALL, door=x > 0))
    for x in (-1.6, 2.308):
        p.box((x, -2.65, 0), (x+.012, 3.57, .08), DARK, **TRIM)
    p.box((-1.60, -2.75, 2.2), (2.32, -2.65, H), WALL)
    p.box((1.32, -2.75, 2.1), (2.25, -2.65, 2.2), DARK)
    for x in (1.27, 2.25):
        p.box((x, -2.75, 0), (x+.05, -2.65, 2.2), DARK, name="jamb%.2f" % x)
    entry(p, .9, (2.25, -2.70, 95), tag="office", name="office_door")
    # 隔断、百叶和立柱。玻璃在任何模式都阻挡机身。
    g = p.box((-1.60, -2.70, 0), (1.27, -2.65, 2.20), (124, 147, 148), name="partition", **GLASS)
    g.rgba = [.50, .58, .6, .32]
    p.b.paint(art.blinds(), "slats")
    p.box((2.299, -1.32, 1.14), (2.315, -1.23, 1.23), WHITE, **TRIM)
    p.box((2.293, -1.308, 1.154), (2.30, -1.242, 1.212), (214, 211, 204), **TRIM)
    for x, end in ((-1.60, -.64), (-.64, .31), (.31, 1.27)):
        p.box((x, -2.68, .053), (end, -2.67, 2.16), PURE, material="slats", **TRIM)
        p.box((x, -2.661, .06), (end, -2.657, 2.15), GRAY, **TRIM).rgba = [.73, .82, .84, .12]
    for x in (-1.60, -.64, .31, 1.27):
        p.box((x-.03, -2.72, 0), (x+.03, -2.637, 2.2), DARK)
    for z in (0, 2.15):
        p.box((-1.6, -2.72, z), (1.27, -2.637, z+.05), DARK)
    p.quad([(1.25, -2.631, 1.25), (.75, -2.631, 1.25), (.75, -2.631, 1.60), (1.25, -2.631, 1.60)], art.notice())
    p.box((-1.6, 3.57, 0), (2.32, 3.60, H), (46, 54, 71), name="window", **GLASS)
    # 默认相机隐藏组 4。组 0 的玻璃外观不改变 XT16 的回波或机身碰撞。
    p.quad([(-1.60, 3.571, 0), (2.32, 3.571, 0), (2.32, 3.571, H), (-1.60, 3.571, H)],
           art.night(3.92, 32))
    p.box((2.10, 3.10, 0), (2.32, 3.57, H), WALL, name="corner_column")
    for x in (-.73, .058, 1.49):
        p.box((x, 3.495, 0), (x+.064, 3.57, H), WHITE)
    for x, x2, bottom in ((-1.59, -.72, 2.02), (-.656, .05, 1.25), (.125, 1.49, 1.12), (1.56, 2.10, 1.05)):
        p.box((x, 3.538, .02), (x+.038, 3.57, H), DARK)
        p.box((x+.018, 3.553, bottom), (x2-.024, 3.567, 2.59), PURE, material="shade")
        p.quad([(x+.018, 3.551, bottom), (x2-.024, 3.551, bottom), (x2-.024, 3.551, 2.59),
                (x+.018, 3.551, 2.59)], art.shade())
        p.box((x+.018, 3.541, bottom), (x2-.024, 3.567, bottom+.027), WHITE, **TRIM)
    for x in (-.656, -.009):
        p.box((x, 3.47, 1.1), (x+.048, 3.515, 2.59), DARK)
    p.box((-.656, 3.47, 1.1), (.039, 3.515, 1.153), DARK)
    p.rod((-.63, 3.45, 1.73), (-.51, 3.44, 1.69), .011, DARK, **TRIM)
    for x in (-1.489, -.079, 1.43):
        p.wire([(x, 3.42, 2.51), (x, 3.42, .91), (x+.026, 3.42, .89), (x+.035, 3.42, 2.51)], .002, GRAY)
    for z in (.12, .89, 1.05):
        p.rod((-1.60, 3.38, z), (2.32, 3.38, z), .018 if z < 1 else .026, METAL, material="chrome")
    for x in np.arange(-1.54, 2.32, .145):
        p.pot(x, 3.38, 0., .009, 1.05, METAL, material="chrome")
    p.box((-1.6, .88, 1.23), (-1.564, 2.52, 2.07), BROWN)
    p.quad([(-1.561, .9, 1.25), (-1.561, 2.5, 1.25), (-1.561, 2.5, 2.05), (-1.561, .9, 2.05)], art.writing())


def chair(p, x, y, turn=0, style="mesh"):
    """座位默认面朝 -y。网面可透视，滚轮、扶手、底座和弓形脚都有各自的几何。"""
    with p.local(x, y, 0, turn):
        if style == "bow":
            for dx in (-.244, .244):
                for a, b in (((dx, .24, .019), (dx, -.23, .019)), ((dx, -.23, .019), (dx, -.2, .456)),
                             ((dx, -.2, .456), (dx, .15, .456))):
                    p.rod(a, b, .014, INK)
            p.rod((-.244, .24, .019), (.244, .24, .019), .014, INK)
        else:
            p.pot(0, 0, .066, .03, .34, BLACK)
            p.pot(0, 0, .24, .023, .12, METAL, material="chrome")
            for i in range(5):
                d = math.radians(72*i+15)
                u, v = .264*math.cos(d), .264*math.sin(d)
                p.rod((0, 0, .117), (u, v, .072), .018, METAL if style == "boss" else DARK)
                p.soft((u, v, .039), (.034, .031, .04), BLACK, quat=yaw(72*i))
        boss = style == "boss"
        p.cushion((0, 0, .449), (.247, .234, .054), .052, BLACK)
        for side in (-1, 1):
            dx = side*.244
            p.rod((dx*.84, .125, .402), (dx, .118, .657), .016, INK)
            p.cushion((dx, .009, .657), (.032, .16, .022), .021, DARK)
            if style == "bow":
                p.rod((dx, -.19, .451), (dx, -.137, .65), .015, BLACK)
            p.wire([(0, .284, .676), (side*.10, .289, .738), (side*.208, .266, .86)],
                   r=.021, color=BLACK, group=1, contype=1, conaffinity=1)
            p.wire([(side*.204, .21, .49), (side*.192, .199, .67), (side*.219, .253, .889),
                    (side*.204, .261, .92)], r=.016, group=1, contype=1, conaffinity=1)
        p.rod((0, .26, .466), (0, .285, .686), .026, BLACK)
        p.rod((-.204, .21, .495), (.204, .21, .495), .015, BLACK)
        p.rod((-.204, .261, .92), (.204, .261, .92), .016, INK)
        p.fabric(.21, .491, .92, .21, .259)
        if style == "mesh":
            for side in (-1, 1):
                p.wire([(side*.035, .284, .536), (side*.016, .302, .635), (0, .303, .658)], .006, METAL)
        for z in np.linspace(.53, .87, 9):
            y0 = .229+.105*(z-.53)
            p.rod((-.19, y0, z), (.19, y0, z), .003, DARK)
        if boss:
            p.cushion((0, .157, .659), (.19, .076, .122), .073, DARK)
        if style != "bow":
            z = 1.14 if boss else 1.055
            p.rod((0, .271, .861), (0, .276, z), .022, BLACK)
            p.fabric(.125, z-.079, z+.071, .214, .217)
            # 圆角头枕的内圈是网布，外圈用椭圆截面的软包支撑。
            for s in (-1, 1):
                p.soft((s*.125, .218, z), (.032, .034, .077), BLACK)
                p.soft((0, .224, z+s*.073), (.127, .032, .022), BLACK)


def plant(p, x, y, z=0., scale=1.):
    s = scale
    p.pot(x, y, z, .20*s, .50*s, WHITE)
    p.pot(x, y, z+.455*s, .215*s, .041*s, WHITE)
    p.pot(x, y, z+.5*s, .193*s, .009*s, BROWN, **TRIM)
    p.pot(x, y, z+.5*s, .024*s, 1.11*s, (91, 90, 41))
    for j in range(56 if s > .5 else 29):
        a = j*2.4
        h = .48+1.16*j/56 if s > .5 else .74+.82*j/29
        d = p.rng.uniform(.056, .145)
        dx, dy = d*math.cos(a), d*math.sin(a)
        tip = (x+dx*s, y+dy*s, z+h*s)
        p.rod((x, y, z+(h+.06)*s), tip, .004*s, (104, 112, 52), **TRIM)
        quat = np.empty(4)
        mujoco.mju_euler2Quat(quat, [a-math.pi/2, p.rng.uniform(-.6, .6), p.rng.uniform(-.65, .65)], "zxy")
        mesh = "leaf_big" if s > .5 else "leaf_small"
        p.geom(mujoco.mjtGeom.mjGEOM_MESH, [0]*3, (185+11*(j%6), 193+13*(j%5), 185+9*(j%6)),
               pos=tip, quat=quat, meshname=mesh, material="leaf", contype=0, conaffinity=0)


def carton(p, a, b, opened=False, name=""):
    x, y, z = a
    u, v, h = b
    mid = (x+u)*.5
    tape = (162, 124, 81)
    if not opened:
        p.box(a, b, PURE, name=name, material="card")
        p.box((x, (y+v)/2-.025, h), (u, (y+v)/2+.025, h+.002), tape, **TRIM)
        for i in (x+.04, u-.08):
            p.box((i, y, h), (i+.04, v+.001, h+.002), tape, **TRIM)
            p.box((i, v, z), (i+.04, v+.002, h), tape, **TRIM)
    else:
        p.box(a, (u, v, z+.006), PURE, name=name, material="card")
        top = h-.062
        for sx in (x, u-.005):
            p.box((sx, y, z), (sx+.005, v, top), PURE, material="card")
        for sy in (y, v-.005):
            p.box((x, sy, z), (u, sy+.005, top), PURE, material="card")
        p.box((x+.005, y+.005, z+.006), (u-.005, v-.005, z+.007), (103, 76, 51), **TRIM)
        for sy, rotation in ((y, .94), (v, -.64)):
            # 从折痕沿盖板方向延展，盖板高度计入给定的开箱外廓。
            length = .074
            cy = sy-length*math.sin(rotation)/2
            cz = top+length*math.cos(rotation)/2
            quat = [math.cos(rotation/2), math.sin(rotation/2), 0, 0]
            p.box((x, cy-.002, cz-length/2), (u, cy+.002, cz+length/2), PURE, material="card", quat=quat)
            p.rod((x, sy, top), (u, sy, top), .002, tape, **TRIM)
        for sx, sign in ((x, 1), (u, -1)):
            p.box((sx+.032*sign-.033, y+.005, top+.001), (sx+.032*sign+.033, v-.005, top+.006),
                  (147, 110, 76))
    top = h-.062 if opened else h
    shade = 38 if z < .1 else 0
    p.quad([(u, v+.001, z), (x, v+.001, z), (x, v+.001, top), (u, v+.001, top)],
           art.kraft(u-x, top-z, shade))
    p.quad([(u+.001, y, z), (u+.001, v, z), (u+.001, v, top), (u+.001, y, top)],
           art.kraft(v-y, top-z, shade+9))
    width = .101 if opened else .141
    left = mid+width*.5
    p.quad([(left, v+.003, z+.029), (left-width, v+.003, z+.029),
            (left-width, v+.003, z+.029+width*.6), (left, v+.003, z+.029+width*.6)], art.waybill())
    p.quad([(u+.003, y+.03, z+.022), (u+.003, y+.13, z+.022),
            (u+.003, y+.13, z+.082), (u+.003, y+.03, z+.082)], art.waybill())


def sofa(p):
    for x in (-1.48, -.75):
        for y in (-.25, 1.42):
            p.pot(x, y, .005, .037, .122, METAL)
    p.cushion((-1.125, .585, .215), (.45, .91, .128), .05, INK)
    leather = dict(material="leather")
    for y in (-.236, 1.406):
        p.cushion((-1.132, y, .325), (.432, .091, .208), .078, BLACK, **leather)
        p.cushion((-1.127, y, .527), (.452, .094, .073), .072, (48, 48, 49), **leather)
        p.wire([(-1.52, y-.084, .527), (-.751, y-.084, .527)], .003, INK)
    for y in (.096, .585, 1.074):
        p.cushion((-1., y, .366), (.33, .243, .064), .055, (46, 46, 47), **leather)
        p.cushion((-1.44, y, .627), (.14, .247, .273), .10, BLACK, **leather)
        p.cushion((-1.346, y, .516), (.074, .240, .105), .068, (43, 43, 44), **leather)
        p.rod((-.674, y-.19, .366), (-.674, y+.19, .366), .003, INK, **TRIM)


def tea(p):
    p.box((-1.60, -1.03, 0), (-1.18, -.60, .80), (113, 100, 86), name="tea")
    p.box((-1.60, -1.03, .80), (-1.56, -.60, 1.05), (99, 88, 76))
    p.box((-1.18, -1.024, .615), (-1.17, -.608, .62), DARK, **TRIM)
    p.box((-1.52, -.99, .8), (-1.37, -.86, 1.01), (231, 165, 23))
    p.pot(-1.365, -.724, .8, .084, .191, INK)
    p.pot(-1.365, -.724, .992, .064, .018, METAL)
    p.pot(-1.365, -.724, .993, .06, .022, INK, **TRIM)
    p.wire([(-1.365, -.788, .965), (-1.365, -.845, .947), (-1.365, -.851, .881),
            (-1.365, -.791, .858)], .01, INK)
    p.box((-1.603, -1.033, .797), (-1.177, -.596, .812), DARK, **TRIM)
    p.box((-1.175, -.871, .573), (-1.165, -.735, .588), BROWN, **TRIM)
    for y in (-.92, -.72):
        p.rod((-1.58, y, 1.045), (-1.415, y, 1.045), .022, METAL, material="chrome")
        p.pot(-1.415, y, 1., .03, .078, METAL, material="chrome")
    x, y = -.52, -.57
    p.pot(x, y, .72, .40, .04, WHITE, name="round")
    p.pot(x, y, .046, .037, .674, METAL, material="chrome")
    for sign in (-1, 1):
        for s in (-1, 1):
            p.rod((x, y, .076), (x+sign*.2, y+s*.2, .021), .019, METAL, material="chrome")
    carton(p, (-.85, -.62, .76), (-.54, -.41, .95), True)
    p.box((-.51, -.58, .76), (-.28, -.39, .765), WHITE, **TRIM)
    for i in range(4):
        for j in range(4):
            x0, y0 = -.501+.052*i, -.566+.042*j
            p.box((x0, y0, .765), (x0+.037, y0+.034, .766), DARK, **TRIM)
    p.box((-.612, -.391, .76), (-.472, -.324, .774), (212, 160, 138), **TRIM)
    for i in range(5):
        p.soft((-.546+.034*i, -.692+.015*(i%2), .779), (.046, .072, .026), WHITE,
               quat=yaw(33*i), **TRIM).rgba = [.89, .94, .97, .35]
    for y0 in (-.361, -.33):
        p.wire([(-.723+.019*math.cos(a), y0+.014*math.sin(a), .765)
                for a in np.linspace(0, math.tau, 14)], .004)
        p.rod((-.728, y0, .764), (-.763, -.447+.22*(y0+.346), .765), .003, METAL, **TRIM)
    for i in range(5):
        p.box((-.6, -.38+i*.012, .775), (-.49, -.379+i*.012, .776), WHITE, **TRIM)


def bookcase(p):
    wood = dict(material="walnut")
    p.box((1.87, 1.45, 0), (2.32, 2.8, .81), PURE, name="case_base", **wood)
    p.box((2.3, 1.45, .81), (2.32, 2.8, 2.), PURE, **wood)
    for y in (1.45, 1.90, 2.35, 2.78):
        p.box((1.87, y, .81), (2.31, y+.02, 2.), PURE, **wood)
        p.box((1.866, y, .008), (1.87, y+.006, .81), INK, **TRIM)
    for z in (.81, 1.2, 1.59, 1.98):
        p.box((1.88, 1.45, z), (2.31, 2.8, z+.02), (143, 126, 106))
    p.box((1.87, 2.35, .004), (1.904, 2.798, 2.), PURE, material="walnut")
    p.rod((1.841, 2.39, .89), (1.841, 2.39, 1.09), .008, INK)
    for i in range(2):
        y = 1.46+.45*i
        g = p.box((1.87, y, .82), (1.879, y+.43, 1.98), DARK, **GLASS, name="glass%d" % i)
        g.rgba = [.26, .31, .35, .35]
        p.box((1.868, y, .82), (1.872, y+.43, 1.98), DARK, **TRIM).rgba = [.49, .53, .57, .29]
        for offset, width in ((.049, .034), (.092, .008)):
            p.box((1.866, y+offset, .843), (1.867, y+offset+width, 1.96), WHITE, **TRIM).rgba = [.83, .89, .95, .07]
        for z in (.866, 1.91):
            p.rod((1.89, y+.047, z), (1.946, y+.047, z), .012, METAL, **TRIM)
        for edge in (y, y+.407):
            p.box((1.86, edge, .82), (1.88, edge+.023, 1.98), INK, **TRIM)
        for z in (.825, 1.963):
            p.box((1.861, y, z), (1.88, y+.43, z+.023), INK)
        for z in (.62, .925):
            p.rod((1.841, y+.393, z), (1.841, y+.393, z+.108), .008, INK)
        for j in range(4+i):
            h = 1.84+.031*(j % 4)
            y0 = y+.045+.045*j
            p.box((1.97, y0, 1.61), (2.22, y0+.042, h), (BLUE, DARK, GRAY, BROWN, RED)[(i+j)%5])
            p.box((1.968, y0, 1.68), (1.97, y0+.042, 1.696), WHITE, **TRIM)
        for k in range(4):
            p.box((1.924, y+.044+.01*k, 1.22+.035*k), (2.155, y+.326, 1.254+.035*k), (BLUE, WHITE, RED, GRAY)[k])
    p.box((1.919, 2.041, .83), (2.16, 2.227, 1.01), RED)
    p.box((1.917, 2.123, .83), (1.92, 2.144, 1.01), WHITE, **TRIM)


def monitor(p, x, y, angle):
    with p.local(x, y, .78, angle):
        p.box((-.132, -.095, 0), (.132, .095, .014), INK)
        p.box((-.02, -.022, .014), (.02, .022, .30), BLACK)
        p.box((-.26, -.021, .14), (.26, .021, .50), INK)
        p.quad([(-.25, -.023, .154), (.25, -.023, .154), (.25, -.023, .489), (-.25, -.023, .489)],
               art.black_screen())
        p.rod((.229, -.021, .147), (.229, -.023, .147), .0025, (154, 186, 214), **TRIM)


def desk(p):
    p.box((.07, 1.28, .721), (1., 2.95, .78), PURE, name="desk", material="walnut")
    p.quad([(.07, 1.28, .781), (1., 1.28, .781), (1., 2.95, .781), (.07, 2.95, .781)], art.desktop(False))
    p.quad([(.07, 1.278, .003), (1., 1.278, .003), (1., 1.278, .719), (.07, 1.278, .719)],
           art.wood_panel(.93, .716))
    p.box((.07, 1.277, .719), (1., 1.28, .723), BROWN, **TRIM)
    for y in (1.28, 2.9):
        p.box((.07, y, 0), (1., y+.05, .721), PURE, material="walnut")
    p.box((.945, 1.33, .09), (.99, 2.9, .721), PURE, material="walnut")
    for z in (0., .313, .621):
        p.box((-.8, 2.78, z), (.17, 3.30, z+.039), PURE, material="walnut")
    for x in (-.80, -.31, .14):
        p.box((x, 2.78, 0.), (x+.03, 3.30, .66), PURE, material="walnut")
    p.box((-.80, 3.275, 0), (.17, 3.30, .66), (67, 57, 52))
    carton(p, (-.225, 2.81, .04), (.077, 3.18, .24))
    monitor(p, .36, 1.58, -18)
    monitor(p, .775, 2.375, -90)
    for i, color in enumerate(((154, 153, 58), RED, WHITE, (204, 220, 235), WHITE)):
        h = (.78, .836, .87, .884, .9, .92)
        p.box((.588-i*.011, 1.32+i*.005, h[i]), (.918-i*.003, 1.573, h[i+1]), color)
    p.quad([(.548, 1.349, .921), (.897, 1.349, .921), (.897, 1.565, .921), (.548, 1.565, .921)],
           art.document())
    p.pot(.50, 1.361, .78, .046, .084, BLUE)
    for z in (.791, .837, .858):
        p.pot(.50, 1.361, z, .047, .004, (208, 213, 208), **TRIM)
    p.box((.665, 1.718, .78), (.802, 1.875, .89), (131, 164, 177))
    p.box((.659, 1.711, .89), (.81, 1.882, .906), (187, 207, 211))
    p.cushion((-.548, 3.008, .732), (.183, .108, .068), .062, DARK, **TRIM)
    for i in range(4):
        p.wire([(-.329+.17*math.cos(a), 2.99+.114*math.sin(a), .669+i*.006)
                for a in np.linspace(0., math.tau, 23)], .004)
    p.wire([(-.216, 2.99, .68), (-.029, 2.857, .68), (.03, 2.848, .815), (.56, 2.875, .79),
            (.68, 2.62, .79), (.72, 2.39, .959)])
    p.pot(.50, 1.361, .864, .05, .009, INK)
    p.pot(.50, 1.361, .873, .041, .003, GRAY, **TRIM)
    for i in range(7):
        t = math.tau*i/7
        p.soft((.398+.024*math.cos(t), 1.35+.022*math.sin(t), .796), (.014, .012, .014),
               (RED, WHITE, (211, 194, 98))[i%3], **TRIM)
    p.box((.846, 2.89, 0), (.94, 3.16, .8), BROWN)
    p.box((.64, 2.89, .75), (1., 3.2, .78), BROWN)
    plant(p, .826, 3.02, .78, .245)
    p.wire([(.74, 2.42, .85), (1.008, 2.54, .792), (1.048, 2.56, .032),
            (1.29, 2., .006), (1.09, 1.73, .006), (1.55, 1.60, .006)])


def laptop(p, x, y, z, turn=0):
    with p.local(x, y, z, turn):
        p.box((-.18, -.107, 0), (.18, .14, .016), BLACK)
        p.quad([(.172, .136, .017), (-.172, .136, .017), (-.172, -.10, .017), (.172, -.10, .017)], keyboard())
        p.box((-.18, -.116, .016), (.18, -.104, .27), INK,
              quat=[math.cos(.105), math.sin(.105), 0, 0])
        p.quad([(.168, -.08, .033), (-.168, -.08, .033), (-.168, -.127, .255), (.168, -.127, .255)],
               art.terminal(), .62)


def robot_arm(p):
    x, y = -.90, -2.
    p.box((x-.108, y-.103, .75), (x+.108, y+.103, .783), INK)
    p.box((x-.08, y-.08, .78), (x+.08, y+.08, 1.39), BLACK)
    for sx in (x-.064, x+.064):
        p.pot(sx, y+.082, .786, .006, .50, METAL, **TRIM)
        p.wire([(sx, y+.084, 1.22), (sx, y+.098, 1.10), (sx, y+.105, .813), (sx, y+.15, .76)], .006)
    p.box((x-.034, y+.08, 1.19), (x+.034, y+.085, 1.225), GRAY, **TRIM)
    p.pot(x, y+.104, .788, .016, .018, RED, **TRIM)
    p.box((x-.092, y-.091, 1.274), (x+.092, y+.091, 1.45), GRAY)
    for s in (-1, 1):
        a = x+.20*s, y, 1.365
        b = x+.318*s, y+.063, 1.09
        c = x+.268*s, y+.195, .89
        d = x+.28*s, y+.24, .801
        p.rod((x, y, 1.365), a, .053, DARK)
        p.rod(a, b, .04, WHITE)
        p.rod(b, c, .041, BLACK)
        p.rod(c, d, .024, WHITE)
        p.wire([(x+s*(.145+.063*math.cos(t)), y+.03, 1.40+.108*math.sin(t))
                for t in np.linspace(0, math.pi, 14)], .0045)
        for q in (a, b, c):
            p.soft(q, (.055, .055, .056), INK)
        for q in (a, b):
            p.rod(q, (q[0], q[1]+.058, q[2]), .031, GRAY if q == a else DARK, **TRIM)
            p.rod(q, (q[0], q[1]+.061, q[2]), .015, METAL, **TRIM)
        for v in (-1, 1):
            p.pot(d[0]+v*.022, d[1], .765, .008, .054, INK)
        p.wire([a, (a[0]+s*.014, y+.13, 1.45), (x+.1*s, y+.116, 1.44), (x+.1*s, y+.1, .79)])
        # 两只夹在桌沿的小型主臂
        w = .486+s*.117
        p.box((w-.04, -1.645, .75), (w+.04, -1.50, .765), DARK)
        for dx in (-.022, .022):
            p.rod((w+dx, -1.55, .765), (w+dx, -1.718, .887), .011, WHITE)
            p.rod((w+dx, -1.718, .887), (w+dx, -1.84, .805), .012, (75, 104, 199))
        p.box((w-.022, -1.483, .71), (w+.022, -1.413, .762), INK)
        p.pot(w, -1.418, .663, .007, .082, DARK)
        for yy, zz in ((-1.55, .77), (-1.718, .887), (-1.84, .805)):
            p.rod((w-.033, yy, zz), (w+.033, yy, zz), .017, DARK)
            for sign in (-1, 1):
                p.rod((w+sign*.033, yy, zz), (w+sign*.036, yy, zz), .008, METAL, **TRIM)
        p.rod((w, -1.84, .805), (w, -1.89, .796), .02, DARK)
        p.wire([(w, -1.716, .889), (w-.065, -1.718, .784), (w-.16, -1.62, .755), (.087, -1.783, .755)])
    for i, color in enumerate((RED, BLUE, (159, 90, 128), WHITE)):
        dx = x-.175+i*.12
        p.box((dx, -1.805, .75), (dx+.04, -1.764, .79), color)


def workbench(p):
    p.box((-1.58, -2.62, .70), (.76, -1.43, .75), WHITE, name="bench")
    p.quad([(-1.58, -2.62, .751), (.76, -2.62, .751), (.76, -1.43, .751), (-1.58, -1.43, .751)],
           art.desktop(True))
    for x in BENCH_LEGS:
        p.rod((x, -2.56, .143), (x, -1.514, .143), .021, WHITE)
        for y in (-1.514, -2.56):
            p.pot(x, y, .025, .033, .675, WHITE)
            p.pot(x, y, 0., .036, .025, INK)
    with p.local(*BIG_LEFT, 0., math.degrees(BIG_ANGLE)):
        carton(p, (0., -BIG_DEPTH, 0.), (math.dist(BIG_LEFT, BIG_RIGHT), 0., .63), name="under_big")
    carton(p, (.32, SMALL_FRONT-.23, 0.), (.64, SMALL_FRONT, .20), True, name="under_open")
    laptop(p, -.04, -1.96, .75)
    robot_arm(p)
    for i in range(3):
        p.wire([(-.313+.146*math.sin(t), -1.77+.074*math.cos(t), .756+.005*i)
                for t in np.linspace(0., math.tau, 18)], .003)
    p.box((-.342, -1.622, .752), (-.290, -1.504, .766), BLACK)
    p.wire([(-.89, -1.946, .798), (-.79, -1.62, .755), (-.535, -1.542, .755),
            (-.43, -1.793, .755), (-.216, -1.918, .755)])
    p.wire([(.084, -1.91, .755), (.277, -1.986, .755), (.184, -2.296, .755),
            (-.76, -2.454, .755), (-.899, -2.062, .796)])


def loose(p):
    p.box((1.55, 1.65, 0), (1.67, 2.15, .08), WHITE)
    p.box((1.68, 1.65, 0), (1.80, 2.15, .077), (218, 215, 208))
    p.pot(1.662, 3.131, 0, .086, .269, (147, 173, 163)).rgba = [.55, .69, .63, .63]
    for z in (.032, .085, .154, .22):
        p.pot(1.662, 3.131, z, .087, .008, (183, 200, 195), **TRIM)
    p.pot(1.662, 3.131, .113, .088, .057, (50, 99, 85), **TRIM)
    p.pot(1.662, 3.131, .269, .042, .051, (132, 163, 147))
    p.box((1.775, 3., 0), (2., 3.3, .298), BLUE)
    p.box((1.77, 3.012, .195), (2., 3.30, .235), WHITE, **TRIM)
    p.soft((2.15, -1.625, .08), (.13, .175, .081), (42, 52, 71))
    p.soft((2.174, -1.688, .126), (.103, .087, .071), (38, 47, 65))
    p.box((2.08, -.50, 0), (2.30, -.22, .047), BLACK)
    for x in (2.11, 2.28):
        for y in (-.485, -.238):
            p.pot(x, y, .047, .006, .173, INK)
    p.wire([(2.12, -.29, .062), (2.0, -.626, .008), (2.206, -.734, .008),
            (2.31, -.806, .229)], color=(37, 92, 174))
    for y in (-.92, -.795):
        p.box((2.302, y, .194), (2.32, y+.087, .279), WHITE, **TRIM)


def placeholder(p):
    """无实测数据。走廊长度、两端、实验室内部及福字门通向同一房间均为占位。"""
    p.box((-3.55, -4.46, H), (6.06, -2.65, H+.1), INK)
    for x in (-3.6, 6.):
        p.box((x, -4.46, 0), (x+.10, -2.65, H), WALL)
        edge = x-.01 if x > 0 else x+.10
        p.box((edge, -4.35, 0), (edge+.01, -2.75, .09), DARK, **TRIM)
    for a, b in ((-3.5, -1.6), (2.3, 6.)):
        p.box((a, -2.75, 0), (b, -2.65, H), WALL)
        p.box((a, -2.765, 0), (b, -2.75, .09), DARK, **TRIM)
    p.box((-1.6, -10.6, H), (5.6, -4.47, H+.1), PURE, material="ceiling")
    for y in (-6.1, -7.96, -9.75):
        p.box((.94, y-.286, 2.63), (1.514, y+.286, 2.65), WHITE, material="panel_light", **TRIM)
    p.box((-1.6, -10.6, 0), (5.6, -10.5, H), WALL)
    for x in (-1.60, 5.5):
        p.box((x, -10.5, 0), (x+.1, -4.47, H), WALL)
    p.quad([(4.5, -10.47, .85), (-.85, -10.47, .85), (-.85, -10.47, 2.42), (4.5, -10.47, 2.42)],
           art.night(5.35, 62))
    for x in np.arange(-.84, 4.5, .88):
        p.box((x, -10.465, .85), (x+.035, -10.43, 2.42), GRAY, **TRIM)
    p.box((-.85, -10.42, 1.76), (4.5, -10.41, 2.42), PURE, material="shade", **TRIM)
    chair(p, 1.27, -6.52, 18)
    plant(p, 1.92, -7.8)
    for i, (x, y) in enumerate(((-.43, -7.33), (4.38, -7.33), (1.7, -9.96))):
        p.box((x-.82, y-.39, .706), (x+.82, y+.39, .75), WHITE)
        for dx in (-.75, .75):
            for dy in (-.315, .315):
                p.pot(x+dx, y+dy, 0, .031, .706, METAL)
        chair(p, x+.25, y+.69, -15)
        if i == 2:
            laptop(p, x, y, .75)
        else:
            monitor(p, x, y-.11, 180)


def furnish(builder, mode):
    p = Parts(builder)
    floor(p)
    envelope(p)
    corridor(p, mode)
    placeholder(p)
    lighting(p)
    workbench(p)
    sofa(p)
    tea(p)
    desk(p)
    bookcase(p)
    chair(p, .20, -.75)
    chair(p, 1.75, 1., -85)
    chair(p, 1.975, .25, -90, "bow")
    chair(p, -.575, 2.325, 75, "boss")
    plant(p, -1.225, 3.075)
    loose(p)

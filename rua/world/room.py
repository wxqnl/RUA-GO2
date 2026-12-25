"""房间和狗的 MuJoCo 模型。

rooms 从走廊出发，有两扇带字母门牌的门。classic 从原点出发，隔墙和桌子的位置与 src/field_demo.py 一致。
"""
import os
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rua.config import DEFAULTS
from rua.geometry import Camera, rotation
from rua.native.driver import MOUNT
from rua.sim.room import DECALS, WALLS, poster
from .layouts import current

ASSETS = Path(os.environ.get("GO2_RUA_ASSETS") or Path(os.environ.get("GO2_RUA") or Path(__file__).resolve().parents[2]) / "assets")
CAMERA_SIZE = 1280, 720
RGBD_FOCAL = {"depth": 384.55, "color": 608.70}  # 仿真 D435i，640×480
CHIN = np.array([.29, 0., .02])

# 几何分组：0 装饰，1 房间，2 狗的外观，3 狗的碰撞体（不显示），4 玻璃。雷达看 1 和 4。
# 名字 → 中心位置，供验收时对答案；程序里不使用
THINGS = {"笔记本电脑": (2.70, 1.24), "杯子": (3.12, 1.24), "沙发": (-4.9, -2.6), "书架": (-5.8, 2.2), "椅子": (3.12, .6),
          "绿植": (5.4, 3.4), "纸箱": (4.6, -3.2)}


def laptop_screen(w=960, h=600):
    img = Image.new("RGB", (w, h), (24, 74, 168))
    d = ImageDraw.Draw(img)
    for i in range(h):
        d.line([0, i, w, i], fill=(20 + i // 12, 70 + i // 8, 170 + i // 10))
    d.rounded_rectangle([90, 60, 640, 470], 14, fill=(250, 250, 252))
    d.rectangle([90, 74, 640, 104], fill=(226, 229, 236))
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([106 + 26 * i, 80, 122 + 26 * i, 96], fill=c)
    rng = np.random.default_rng(3)
    for i in range(14):
        x = 120 + 24 * int(rng.integers(0, 4))
        d.rectangle([x, 128 + i * 23, x + int(rng.integers(90, 320)), 138 + i * 23],
                    fill=[(70, 80, 100), (36, 120, 200), (190, 80, 60)][int(rng.integers(3))])
    d.rounded_rectangle([680, 120, 890, 330], 14, fill=(32, 34, 42))
    d.ellipse([720, 160, 850, 290], fill=(255, 160, 60))
    d.rounded_rectangle([260, 530, 700, 584], 18, fill=(235, 238, 245))
    for i in range(8):
        d.rounded_rectangle([280 + 52 * i, 538, 318 + 52 * i, 576], 8,
                            fill=tuple(int(v) for v in rng.integers(40, 240, 3)))
    return img


def keyboard(w=640, h=440):
    img = Image.new("RGB", (w, h), (178, 181, 186))
    d = ImageDraw.Draw(img)
    for r in range(5):
        for c in range(14):
            d.rounded_rectangle([34 + c * 41, 28 + r * 42, 70 + c * 41, 64 + r * 42], 5, fill=(34, 35, 38))
    d.rounded_rectangle([210, 268, 430, 418], 10, fill=(160, 163, 169), outline=(140, 143, 149), width=3)
    return img


def floor_image(size=2048, rows=22):
    """木地板，一张图铺 4 m × 4 m。每块板的深浅不同，给视觉重建足够的纹理。"""
    rng = np.random.default_rng(11)
    img = np.zeros((size, size, 3), np.float32)
    height = size // rows
    grain = rng.normal(0, 1, (size, size // 32))
    grain = np.repeat(grain, 32, 1)
    kernel = np.ones(49) / 49
    grain = np.apply_along_axis(lambda v: np.convolve(v, kernel, "same"), 1, grain) * 16
    for r in range(rows + 1):
        cut = np.sort(rng.integers(0, size, 3))
        for a, b in zip([0, *cut], [*cut, size]):
            tone = np.array([176, 130, 86]) * rng.uniform(.74, 1.1)
            img[r * height:(r + 1) * height, a:b] = tone
            img[r * height:(r + 1) * height, max(a, b - 4):b] = tone * .5
        img[r * height:r * height + 4] *= .55
    return Image.fromarray((img + grain[..., None]).clip(0, 255).astype(np.uint8))


def books(w=900, h=1400, shelves=4):
    rng = np.random.default_rng(5)
    img = Image.new("RGB", (w, h), (96, 64, 42))
    d = ImageDraw.Draw(img)
    step = h // shelves
    for s in range(shelves):
        d.rectangle([24, s * step + 24, w - 24, (s + 1) * step - 14], fill=(48, 34, 26))
        x = 34
        while x < w - 70:
            t, tall = int(rng.integers(22, 54)), int(rng.integers(step * .55, step * .86))
            if rng.random() < .9:
                color = tuple(int(v) for v in rng.integers(40, 235, 3))
                d.rectangle([x, (s + 1) * step - 14 - tall, x + t, (s + 1) * step - 14], fill=color)
                d.rectangle([x + 5, (s + 1) * step - tall, x + t - 5, (s + 1) * step - tall + 16], fill=(240, 236, 220))
            x += t + 3
    return img


class Builder:
    def __init__(self):
        self.spec = mujoco.MjSpec.from_file(str(ASSETS / "go2/go2.xml"))
        self.world = self.spec.worldbody
        self.count = 0

    def paint(self, image, name, uniform=None, **kw):
        image = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image).astype(np.uint8))
        image = image.convert("RGB")
        texture = self.spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=image.width,
                                        height=image.height, nchannel=3)
        texture.data = image.tobytes()
        material = self.spec.add_material(name=name, **{"specular": .1, "shininess": .1, **kw})
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
        if uniform:
            material.texuniform, material.texrepeat = True, [uniform, uniform]
        return name

    def box(self, low, high, rgb, name=None, **kw):
        low, high = np.array(low, float), np.array(high, float)
        return self.world.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=(low + high) / 2, size=(high - low) / 2,
                                   rgba=[*(v / 255 for v in rgb), 1], name=name or "", **{"group": 1, **kw})

    def quad(self, corners, image, emission=0.):
        """一张贴图。corners 依次为左下、右下、右上、左上（从看图的一侧看）。只管好看，不参与碰撞。"""
        self.count += 1
        name = "quad%d" % self.count
        self.paint(image, name, emission=emission)
        c = np.array(corners, float)
        normal = np.cross(c[1] - c[0], c[3] - c[0])
        back = c - normal / np.linalg.norm(normal) * .002         # 网格要有体积
        self.spec.add_mesh(name=name, uservert=np.concatenate([c, back]).ravel(),
                           userface=[0, 1, 2, 0, 2, 3, 6, 5, 4, 7, 6, 4, 0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2,
                                     2, 6, 7, 2, 7, 3, 3, 7, 4, 3, 4, 0],
                           usertexcoord=[0, 1, 1, 1, 1, 0, 0, 0] * 2,
                           inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        self.world.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, material=name, contype=0, conaffinity=0,
                            group=0)

    # 房间

    def shell(self):
        floor = self.paint(floor_image(), "floor", uniform=.25)
        self.world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, .05], material=floor,
                            friction=[.8, .02, .01], group=1)
        t, h = .1, 2.4
        for low, high, face in (((-6 - t, -4 - t, 0), (-6, 4 + t, h), "x-"), ((6, -4 - t, 0), (6 + t, 4 + t, h), "x+"),
                                ((-6, -4 - t, 0), (6, -4, h), "y-"), ((-6, 4, 0), (6, 4 + t, h), "y+")):
            self.box(low, high, WALLS[face])
        self.box((-6 - t, -4 - t, h), (6 + t, 4 + t, h + t), (240, 240, 236))
        for a, b in ((-4., -.5), (.5, 4.)):
            self.box((-2.0, a, 0), (-1.95, b, h), (226, 214, 190))
        self.box((-2.03, -.5, 2.05), (-1.92, .5, h), (226, 214, 190))
        for y in (-.53, .5):                                        # 门框
            self.box((-2.03, y, 0), (-1.92, y + .03, 2.05), (120, 84, 56))
        for low, high in (((-5.99, -4, 0), (5.99, -3.985, .1)), ((-5.99, 3.985, 0), (5.99, 4, .1)),
                          ((-6, -4, 0), (-5.985, 4, .1)), ((5.985, -4, 0), (6, 4, .1))):
            self.box(low, high, (108, 96, 84), contype=0, conaffinity=0)
        for wall, a, b, low, high, image in DECALS:
            if wall == "x+":
                c = [(5.99, b, low), (5.99, a, low), (5.99, a, high), (5.99, b, high)]
            elif wall == "x-":
                c = [(-5.99, a, low), (-5.99, b, low), (-5.99, b, high), (-5.99, a, high)]
            elif wall == "y+":
                c = [(a, 3.99, low), (b, 3.99, low), (b, 3.99, high), (a, 3.99, high)]
            elif wall == "y-":
                c = [(b, -3.99, low), (a, -3.99, low), (a, -3.99, high), (b, -3.99, high)]
            else:
                c = [(-1.94, a, low), (-1.94, b, low), (-1.94, b, high), (-1.94, a, high)]
            self.quad(c, image)
        self.quad([(-2.01, 3.0, .7), (-2.01, 1.4, .7), (-2.01, 1.4, 1.8), (-2.01, 3.0, 1.8)], poster("art-h", 640, 440))
        self.quad([(-2.01, -1.4, .7), (-2.01, -3.0, .7), (-2.01, -3.0, 1.8), (-2.01, -1.4, 1.8)], poster("art-i", 640, 440))

    def table(self):
        wood, dark = (150, 98, 58), (110, 72, 44)
        self.box((2.0, 1.0, .70), (3.4, 1.8, .74), wood)
        for x in (2.04, 3.31):
            for y in (1.04, 1.71):
                self.box((x, y, 0), (x + .05, y + .05, .70), dark)
        self.laptop_and_mug()

    def laptop_and_mug(self):
        # 笔记本电脑：键盘面朝走道，屏幕后仰约 15°
        self.box((2.53, 1.05, .74), (2.87, 1.28, .755), (186, 188, 192))
        self.quad([(2.535, 1.055, .757), (2.865, 1.055, .757), (2.865, 1.275, .757), (2.535, 1.275, .757)], keyboard())
        lean, up = np.sin(np.radians(15)) * .225, np.cos(np.radians(15)) * .225
        frame = [(2.53, 1.28, .758), (2.87, 1.28, .758), (2.87, 1.28 + lean, .758 + up), (2.53, 1.28 + lean, .758 + up)]
        middle, turn = np.mean(frame, 0), np.radians(-15)
        self.world.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=middle + [0, .005, 0], size=[.17, .004, .1125],
                            quat=[np.cos(turn / 2), np.sin(turn / 2), 0, 0], rgba=[.16, .16, .18, 1], group=1)
        inner = [middle + (np.array(p) - middle) * [.955, .93, .93] + [0, -.004, 0] for p in frame]
        self.quad(inner, laptop_screen(), emission=.75)
        # 杯子
        self.world.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[3.12, 1.24, .79], size=[.04, .05, 0],
                            rgba=[.84, .22, .18, 1], group=1)
        self.world.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, pos=[3.17, 1.24, .79], size=[.006, .022, 0],
                            rgba=[.84, .22, .18, 1], group=1)

    def chair(self, x, y, facing=1):
        cloth, metal = (58, 92, 128), (60, 62, 66)
        self.box((x - .21, y - .21, .42), (x + .21, y + .21, .47), cloth)
        back = y - facing * .20
        self.box((x - .20, min(back, back - facing * .03), .52), (x + .20, max(back, back - facing * .03), .90), cloth)
        for dx in (-.19, .16):
            for dy in (-.19, .16):
                self.box((x + dx, y + dy, 0), (x + dx + .03, y + dy + .03, .42 if dy * facing > 0 else .56), metal)

    def furniture(self):
        self.chair(3.12, .60)
        # 里间：沙发、茶几、书架
        fabric = (150, 70, 62)
        self.box((-5.75, -3.3, .12), (-4.95, -1.7, .42), fabric)
        self.box((-5.95, -3.3, .12), (-5.75, -1.7, .85), fabric)
        for y in (-3.5, -1.7):
            self.box((-5.95, y, .06), (-4.95, y + .2, .62), (138, 62, 56))
        self.box((-5.55, -3.2, .42), (-5.1, -2.75, .54), (224, 196, 120))
        self.box((-4.25, -2.9, .36), (-3.65, -2.0, .40), (196, 178, 148))
        for x in (-4.22, -3.72):
            for y in (-2.87, -2.07):
                self.box((x, y, 0), (x + .04, y + .04, .36), (90, 76, 62))
        self.box((-5.95, 1.6, 0), (-5.65, 2.8, 1.8), (96, 64, 42))
        self.quad([(-5.645, 1.6, 0), (-5.645, 2.8, 0), (-5.645, 2.8, 1.8), (-5.645, 1.6, 1.8)], books())
        # 外间：纸箱、绿植、矮柜
        self.box((4.3, -3.5, 0), (4.9, -2.95, .45), (184, 142, 92))
        self.box((4.38, -3.45, .45), (4.78, -3.05, .72), (172, 130, 84))
        self.quad([(4.78, -2.945, .1), (4.42, -2.945, .1), (4.42, -2.945, .36), (4.78, -2.945, .36)], poster("label", 360, 260))
        self.world.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[5.4, 3.4, .17], size=[.17, .17, 0],
                            rgba=[.82, .8, .76, 1], group=1)
        rng = np.random.default_rng(9)
        for i in range(34):
            a, tilt, long = rng.uniform(0, 2 * np.pi), rng.uniform(.1, .9), rng.uniform(.25, .5)
            way = np.array([np.cos(a) * np.sin(tilt), np.sin(a) * np.sin(tilt), np.cos(tilt)])
            axis = np.cross([0, 0, 1], way)
            axis /= np.linalg.norm(axis)
            self.world.add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, pos=np.array([5.4, 3.4, .36]) + way * long * .8,
                                size=[.045, .012, long / 2], quat=[np.cos(tilt / 2), *(np.sin(tilt / 2) * axis)],
                                rgba=[.12 + .1 * rng.random(), .36 + .22 * rng.random(), .14, 1], group=1,
                                contype=0, conaffinity=0)
        self.box((-1.9, 2.6, 0), (-1.5, 3.7, .75), (232, 230, 224))
        for y in (2.62, 3.17):
            self.box((-1.499, y, .06), (-1.485, y + .51, .70), (212, 208, 198), contype=0, conaffinity=0)

    def rooms(self):
        """A 工作间和 B 起居室。走廊一侧贴门牌，机器人只能从相机里读到。"""
        floor = self.paint(floor_image(), "floor", uniform=.25)
        self.world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, .05], material=floor,
                            friction=[.8, .02, .01], group=1)
        self.box((-5.1, -2.1, 0), (-5, 4.3, 2.4), WALLS["x-"])
        self.box((5, -2.1, 0), (5.1, 4.3, 2.4), WALLS["x+"])
        self.box((-5, -2.1, 0), (5, -2, 2.4), WALLS["y-"])
        self.box((-5, 4.2, 0), (5, 4.3, 2.4), WALLS["y+"])
        self.box((-5.1, -2.1, 2.4), (5.1, 4.3, 2.5), (240, 240, 236))
        wall = (234, 226, 209)
        self.box((-.05, .1, 0), (.05, 4.2, 2.4), wall)
        for a, b in ((-5, -2.2), (-1.2, 1.6), (2.6, 5)):
            self.box((a, 0, 0), (b, .1, 2.4), wall)
        for x, letter, color in ((-1.7, "A", (24, 71, 107)), (2.1, "B", (38, 101, 74))):
            self.box((x-.5, -.01, 2.05), (x+.5, .11, 2.4), wall)
            for dx in (-.54, .5):
                self.box((x+dx, -.02, 0), (x+dx+.04, .12, 2.05), color)
            plate = Image.new("RGB", (320, 240), color)
            pen = ImageDraw.Draw(plate)
            pen.rounded_rectangle((6, 6, 313, 233), 16, outline="white", width=5)
            font = ImageFont.load_default(235)
            a, b, c, d = pen.textbbox((0, 0), letter, font=font)
            pen.text((160-(a+c)/2, 120-(b+d)/2), letter, font=font, fill="white")
            self.quad([(x+.58, -.01, .38), (x+.90, -.01, .38), (x+.90, -.01, .62), (x+.58, -.01, .62)], plate, .25)
        # 书桌随墙平移，保留键盘、屏幕和杯子间的相对位置。
        world = self.world
        self.world = world.add_body(name="desk", pos=[-5.3, 2.3, 0])
        self.table()
        self.world = world
        self.chair(-3.55, 2.9)
        self.box((-4.97, 1.2, 0), (-4.65, 2.4, 1.8), (96, 64, 42))
        self.quad([(-4.645, 1.2, 0), (-4.645, 2.4, 0), (-4.645, 2.4, 1.8), (-4.645, 1.2, 1.8)], books())
        self.quad([(-1.8, 4.19, .6), (-.3, 4.19, .6), (-.3, 4.19, 1.5), (-1.8, 4.19, 1.5)], poster("board", 600, 360))
        # 沙发、靠垫、茶几和收纳箱
        self.box((3.95, 1.4, .1), (4.95, 3.2, .45), (150, 70, 62))
        self.box((4.70, 1.4, .45), (4.95, 3.2, .85), (138, 62, 56))
        for y in (1.4, 3.05):
            self.box((3.95, y, .45), (4.70, y+.15, .64), (138, 62, 56))
        self.box((4.35, 1.62, .45), (4.68, 2.04, .65), (224, 196, 120))
        self.box((2.9, 1.9, .36), (3.5, 2.8, .40), (196, 178, 148))
        for x in (2.93, 3.43):
            for y in (1.93, 2.73):
                self.box((x, y, 0), (x+.04, y+.04, .36), (90, 76, 62))
        self.box((.3, 3.5, 0), (.9, 4.1, .7), (184, 142, 92))
        self.quad([(1.5, 4.19, .65), (3.3, 4.19, .65), (3.3, 4.19, 1.85), (1.5, 4.19, 1.85)], poster("window", 540, 360))
        for x, kind in ((-4.4, "art-a"), (-.8, "art-c"), (2.8, "art-d")):
            self.quad([(x+1.5, -1.99, .4), (x, -1.99, .4), (x, -1.99, 1.6), (x+1.5, -1.99, 1.6)], poster(kind, 540, 432))

    def lights(self):
        self.spec.visual.headlight.ambient = [.62, .62, .62]
        self.spec.visual.headlight.diffuse = [.16, .16, .16]
        self.spec.visual.headlight.specular = [0, 0, 0]
        for x, y in ((2.5, .5), (-4., 0.)):
            self.world.add_light(pos=[x, y, 2.35], dir=[0, 0, -1], diffuse=[.70, .68, .63], specular=[.1, .1, .1],
                                 cutoff=88, exponent=1, attenuation=[1, 0, .02], castshadow=True)
        self.spec.visual.quality.shadowsize = 4096
        self.spec.visual.quality.offsamples = 4
        self.spec.visual.map.znear = .01
        self.spec.visual.map.shadowclip = 4.
        self.spec.visual.global_.offwidth, self.spec.visual.global_.offheight = CAMERA_SIZE

    # 狗

    def equip(self):
        """加上头部相机、背上的 XT16 和拓展坞。质量取自 simulation/edu_assets/README.md。"""
        base = self.spec.body("base")
        base.name = "base"
        w, h = CAMERA_SIZE
        lens = Camera(DEFAULTS["geometry"])
        geometry = DEFAULTS["geometry"]
        pitch = np.radians(geometry["camera_pitch_deg"])
        forward, up = np.array([np.cos(pitch), 0, -np.sin(pitch)]), np.array([np.sin(pitch), 0, np.cos(pitch)])
        base.add_camera(name="head", pos=[geometry["camera_forward"], 0, geometry["camera_height"] - geometry["body_height"]],
                        xyaxes=[0, -1, 0, *up], fovy=float(np.degrees(2 * np.arctan(h / 2 / lens.intrinsics(w, h)[1, 1]))))
        assert np.allclose(np.cross([0, -1, 0], up), -forward)
        # 独立的模拟 D435i。安装偏移只用于渲染，不交给配准或融合程序。
        R = rotation(*np.radians([1.9, 1.5]))
        for key, focal in RGBD_FOCAL.items():
            center = np.array([.33, .015, .135]) + R @ [0., -.015 if key == "color" else 0., 0.]
            base.add_camera(name="d435_" + key, pos=center, xyaxes=[*(-R[:, 1]), *R[:, 2]],
                            fovy=float(np.degrees(2 * np.arctan(240 / focal))))
        # 相机与雷达看不到狗自己的外壳（真机也做了自身滤除），所以这些几何单独分组
        base.add_geom(name="xt16", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=MOUNT, size=[.05, .038, 0], mass=.8,
                      rgba=[.12, .12, .13, 1], group=2, contype=0, conaffinity=0)
        base.add_geom(name="dock", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-.025, 0, .075], size=[.09, .055, .022], mass=.4,
                      rgba=[.2, .2, .22, 1], group=2, contype=0, conaffinity=0)


def build():
    b = Builder()
    current().draw(b)
    if not b.world.lights:
        b.lights()
    b.equip()
    b.spec.option.timestep = .002
    b.spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    b.spec.option.impratio = 1
    model = b.spec.compile()
    model.dof_damping[6:18] = .1                                    # 阻尼由关节控制器给，不重复算
    return model


if __name__ == "__main__":                                          # 把模型画出来看看
    import sys
    model = build()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    renderer = mujoco.Renderer(model, 720, 1280)
    out = Path(sys.argv[1])
    views = {"start": (0, 0, 0), "table": (1.6, -.9, .85), "door": (.4, 0, np.pi), "inner": (-3., 0, 2.6), "sofa": (-3., 0, -2.4),
             "near": (2.3, -.3, 1.3)}
    for name, (x, y, yaw) in views.items():
        data.qpos[:7] = x, y, .3, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, "head")
        Image.fromarray(renderer.render()).save(out / ("head-%s.jpg" % name), quality=90)
    overview = mujoco.MjvCamera()
    overview.lookat, overview.distance, overview.azimuth, overview.elevation = [1.2, 0, .4], 4.2, 150, -28
    data.qpos[:7] = 1.2, -.6, .3, np.cos(.35), 0, 0, np.sin(.35)
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, overview)
    Image.fromarray(renderer.render()).save(out / "chase.jpg", quality=90)
    print(model.ngeom, "geoms")

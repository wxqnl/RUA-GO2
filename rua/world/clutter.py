"""布置拥挤的双房间。物品按米放置，碰撞体与雷达共用几何。只供仿真器和测试使用。"""

# 纸箱的两个对角。走廊的箱子挡住两扇门之间的直线，靠外墙一侧留出 1.14 米。
PARCELS = (
    ((-.18, -.86, 0.), (.48, -.24, .44)),
    ((.48, -.60, 0.), (.85, -.19, .32)),
    ((-.07, -.7, .44), (.32, -.32, .56)),
    ((-4.82, .51, 0.), (-4.26, 1.02, .48)),
    ((-4.76, .56, .48), (-4.34, .93, .82)),
    ((4.06, -1.97, 0.), (4.63, -1.46, .36)),
)
CASES = ((-3.00, -.245), (4.37, .48))
PLANTS = ((-4.62, 3.80), (4.58, 3.78), (4.58, -.46))
STOOL = (-.91, 1.94)
EXTRA_CHAIR = (1.21, 3.62)
CABINET = ((-.46, 2.81, 0.), (-.08, 4.02, .77))


def furnish(builder):
    import math
    import mujoco
    from PIL import Image, ImageDraw

    b, world = builder, builder.world
    # 表面装饰只给相机看，防止高出地毯几毫米的边线被误算成几何障碍。
    trim = dict(contype=0, conaffinity=0, group=0)
    metal, navy, cream = (51, 60, 68), (37, 76, 103), (230, 224, 207)

    def cylinder(x, y, z, radius, height, rgb, **opts):
        world.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[x, y, z + height / 2],
                       size=[radius, height / 2, 0], rgba=[*(c/255 for c in rgb), 1],
                       **{"group": 1, **opts})

    for i, (low, high) in enumerate(PARCELS):
        x, y, z = low
        u, v, h = high
        m = (x + u) / 2
        b.box(low, high, (183, 133, 78) if i % 2 else (200, 157, 106), name="parcel%d" % i)
        b.box((m-.034, y-.001, h-.075), (m+.034, v+.001, h+.001), (142, 99, 59), **trim)
        if h-z > .24:
            # 运单、条码和朝上标记，贴在侧面。
            card = Image.new("RGB", (200, 122), (248, 245, 233))
            pen = ImageDraw.Draw(card)
            for k in range(2):
                a = 135 + 32*k
                pen.line((a, 83, a, 36), fill="#263342", width=6)
                pen.polygon([(a-13, 40), (a, 20), (a+13, 40)], fill="#263342")
            pen.line((118, 92, 186, 92), fill="#263342", width=5)
            for j in range(16, 105, 5):
                pen.line((j, 18, j, 89), fill="#29251e", width=1 + j % 4)
            mid = (z+h)/2
            b.quad([(m-.094, y-.003, mid-.055), (m+.094, y-.003, mid-.055),
                    (m+.094, y-.003, mid+.055), (m-.094, y-.003, mid+.055)], card)

    for i, (x, y) in enumerate(CASES):
        # 带拉杆、轮子和压纹的行李箱，贴墙放置。
        color = navy if not i else (158, 66, 39)
        b.box((x-.225, y-.145, .055), (x+.225, y+.145, .66), color, name="case%d" % i)
        for dx in (-.18, .18):
            for dy in (-.10, .10):
                cylinder(x+dx, y+dy, 0., .033, .06, metal)
        for dx in (-.08, .08):
            cylinder(x+dx, y+.08, .66, .012, .34, (155, 161, 168))
        b.box((x-.105, y+.06, .98), (x+.105, y+.1, 1.02), metal)
        for dx in (-.16, -.08, 0, .08, .16):
            b.box((x+dx-.012, y-.154, .1), (x+dx+.012, y-.144, .62), tuple(k+20 for k in color), **trim)

    for i, (x, y) in enumerate(PLANTS):
        cylinder(x, y, 0, .185, .38, (185, 97, 55), name="planter%d" % i)
        cylinder(x, y, .33, .21, .06, (204, 122, 83))
        cylinder(x, y, .39, .19, .005, (62, 46, 34), **trim)
        for j in range(18):
            angle, tilt = 2.4*j+i, .3 + (j % 6)*.15
            dx, dy = math.cos(angle), math.sin(angle)
            d = .23*math.sin(tilt)
            world.add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, pos=[x+d*dx, y+d*dy, .39+.23*math.cos(tilt)],
                           size=[.052, .016, .24], quat=[math.cos(tilt/2), -dy*math.sin(tilt/2), dx*math.sin(tilt/2), 0],
                           rgba=[.12+.015*(j%5), .32+.043*(j%6), .15, 1], group=1, contype=0, conaffinity=0)

    # A 的矮凳和边柜。柜面的彩色书脊同书架上的书形成干扰。
    x, y = STOOL
    # 四条外撇木腿和脚撑，留出凳面下方的空隙。凳面的外沿仍与矮障碍一样参与碰撞。
    cylinder(x, y, .335, .228, .035, (116, 67, 34))
    cylinder(x, y, .37, .245, .06, (238, 177, 53), name="stool")
    for dx in (-1, 1):
        for dy in (-1, 1):
            world.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[.024, 0, 0],
                           fromto=[x+dx*.15, y+dy*.15, .004, x+dx*.104, y+dy*.104, .343],
                           rgba=[.58, .34, .17, 1], group=1)
        for a, c in (((-.14, dx*.134), (.14, dx*.134)), ((dx*.134, -.14), (dx*.134, .14))):
            world.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[.012, 0, 0],
                           fromto=[x+a[0], y+a[1], .13, x+c[0], y+c[1], .13],
                           rgba=[.42, .24, .12, 1], group=1)
    b.box(*CABINET, cream, name="sideboard")
    for y in (2.86, 3.43):
        b.box((-.475, y, .06), (-.46, y+.54, .69), (200, 181, 148), **trim)
        b.box((-.5, y+.22, .56), (-.47, y+.32, .58), metal)
    for i, color in enumerate((navy, (171, 51, 35), cream, (32, 111, 96))):
        y = 3.1 + .045*i
        b.box((-.40, y, .77), (-.17, y+.041, 1.04+.025*(i%3)), color)
    # B 茶几上另有一台打开的笔记本和同色杯子，屏幕朝向房间中央。
    b.world = world.add_body(name="coffee_laptop", pos=[1.94, 5.10, -.34], quat=[.70710678, 0, 0, -.70710678])
    b.laptop_and_mug()
    b.world = world
    b.chair(*EXTRA_CHAIR, facing=-1)
    # 靠窗的落地灯。用图案地毯增加地面纹理，不改变摩擦和可行走性。
    cylinder(.53, .70, 0., .21, .09, metal)
    cylinder(.53, .70, .09, .025, 1.30, metal)
    cylinder(.53, .70, 1.35, .24, .35, (252, 221, 160))
    rug = Image.new("RGB", (620, 760), (56, 105, 107))
    pen = ImageDraw.Draw(rug)
    for j in range(6, 40, 9):
        pen.rectangle((j, j, 619-j, 759-j), outline="#edd6aa", width=4)
    for y in range(88, 690, 84):
        for x in range(88, 550, 88):
            pen.polygon([(x-31,y), (x,y-36), (x+31,y), (x,y+36)], outline="#d8be94", width=4)
            pen.ellipse((x-6,y-6,x+6,y+6), fill="#e48c60")
    b.quad([(2.43, 1.12, .002), (4.44, 1.12, .002), (4.44, 3.58, .002), (2.43, 3.58, .002)], rug)

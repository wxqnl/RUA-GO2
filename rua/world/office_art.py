"""程序生成的办公室材质。无照片、人员信息和外部贴图依赖。"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def font(size, script=False):
    fonts = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
             "/System/Library/Fonts/STHeiti Light.ttc", "/System/Library/Fonts/Supplemental/Songti.ttc"]
    if script:
        fonts = ["/usr/share/fonts/truetype/arphic/ukai.ttc", "/System/Library/Fonts/Supplemental/Kaiti.ttc"] + fonts
    for path in fonts:
        if Path(path).is_file():
            return ImageFont.truetype(path, size, index=2 if "Noto" in path else 0)
    return ImageFont.load_default(size)


def sign(text, size, bg, fg, height, *, vertical=False, script=False):
    im = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(im)
    f = font(height, script)
    w, h = size
    if vertical:
        for i, ch in enumerate(text):
            d.text((w/2, h*(i+.5)/len(text)), ch, fill=fg, font=f, anchor="mm")
    else:
        d.text((w/2, h/2), text, fill=fg, font=f, anchor="mm")
    return im


def blessing():
    im = sign("福", (448, 448), "#be201c", "#271316", 310, script=True)
    d = ImageDraw.Draw(im)
    d.rectangle((10, 10, 437, 437), outline="#e0a445", width=6)
    for x in (30, 418):
        for y in (30, 418):
            d.regular_polygon((x, y, 16), 4, outline="#f7cb6d", width=3)
    return im.rotate(-45, resample=Image.Resampling.BICUBIC, expand=True, fillcolor="#be201c").resize((488, 488))


def notice():
    im = Image.new("RGB", (600, 420), "#f8f8f4")
    d = ImageDraw.Draw(im)
    d.rectangle((2, 2, 597, 417), outline="#a51b21", width=6)
    d.rectangle((0, 0, 599, 95), fill="#be2b24")
    d.text((25, 16), "消防安全     注意事项", fill="white", font=font(40))
    for i, heading in enumerate(("防火须知", "疏散指引")):
        x = 24 + i*290
        d.text((x, 110), heading, fill="#ae2014", font=font(28))
        for j in range(12):
            d.rectangle((x, 165+j*18, x+230-(j*41 % 83), 171+j*18), fill="#75767a")
    return im


def writing():
    im = Image.new("RGB", (1120, 560), (215, 211, 204))
    d = ImageDraw.Draw(im)
    d.rectangle((38, 40, 1080, 520), fill="#e9e3d2", outline="#b8ac90", width=3)
    for i, line in enumerate(("山静似太古", "日长如小年", "闲来无事", "清风入怀", "宁静致远")):
        for j, t in enumerate(line):
            d.text((950-175*i+j%2*10, 106+j*87), t, fill="#35302c", font=font(88, True), anchor="mm")
    d.rectangle((112, 392, 156, 437), outline="#ae3020", width=6)
    return im


def surface(color, grain=0., speckle=0.):
    rng = np.random.default_rng(109)
    a = rng.normal(0, speckle, (768, 768))
    if grain:
        for scale in (2, 8, 32):
            im = Image.fromarray(rng.normal(0, grain, (6, 768//scale)).astype("f"))
            a += np.asarray(im.resize((768, 768), Image.Resampling.BICUBIC))
    rgb = a[..., None] + color
    return Image.fromarray(rgb.clip(0, 255).astype("uint8"))


def blinds():
    im = Image.new("RGB", (240, 960), (174, 182, 183))
    d = ImageDraw.Draw(im)
    for y in range(0, 960, 12):
        for i in range(12):
            c = 110+int(86*(i/11)**.5)
            d.line((0, y+i, 239, y+i), fill=(c, c+6, c+5))
    for x in (35, 214):
        d.line((x, 0, x, 959), fill="#858887", width=2)
    # 轻微的灯带反射与百叶后的亮暗分布。
    a = np.asarray(im).astype("f")
    x, z = np.linspace(-1, 1, 240), np.linspace(-1, 1, 960)[:, None]
    a += (12 + 19*np.cos(4*x+z) - 17*z*z + 14*np.sin(6*z+x))[..., None]
    return Image.fromarray(a.clip(0, 255).astype("uint8"))


def terminal():
    im = Image.new("RGB", (640, 400), (28, 30, 38))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(27)
    d.rectangle((0, 0, 639, 22), fill="#cbcaca")
    for x in (9, 194, 420):
        for row in range(23):
            y = row*15+35
            a = x+int(rng.integers(0, 3))*8
            for i in range(int(rng.integers(1, 5))):
                w = int(rng.integers(12, 38))
                d.rectangle((a, y, a+w, y+5), fill=("#eda15e", "#98ced8", "#82bca1", "#e2e0ce")[(i+row) % 4])
                a += w+7
    return im


def noise(rng, size, grid, amplitude):
    patch = rng.normal(0, amplitude, grid[::-1]).astype("f")
    return np.asarray(Image.fromarray(patch).resize(size, Image.Resampling.BICUBIC))


def toned(color, delta):
    return Image.fromarray(np.clip(delta[..., None] + np.array(color, np.float32), 0, 255).astype("uint8"))


def stone(dark=False):
    """四行四列石砖。矿物色斑、浅色石脉和颗粒在不同距离都有细节。"""
    rng = np.random.default_rng(512+int(dark))
    size = (1024, 1024)
    tone = noise(rng, size, size, 8).copy()
    for n, amount in ((13, 2), (42, 3), (150, 4), (360, 6)):
        tone += noise(rng, size, (n, n), amount)
    vein = noise(rng, size, (9, 6), 1) + noise(rng, size, (50, 42), .18)
    tone += np.maximum(0., 1-np.abs(vein)*29)*23
    for i in range(0, 1024, 256):
        for j in range(0, 1024, 256):
            tone[i:i+256, j:j+256] += rng.normal(0, 3)
        tone[i, :] -= 43
        tone[:, i] -= 43
        tone[i+1, :] += 13
        tone[:, i+1] += 13
    return toned((83, 80, 82) if dark else (132, 129, 133), tone)


def flecks(rng, size):
    """地胶每像素约 2.5 毫米，只画稀疏浅色碎点，不叠加低频噪声。"""
    w, h = size
    a = rng.normal(0, 2.2, (h, w)).astype("f")
    i = rng.integers(0, w*h, w*h//14)
    a.flat[i] += rng.uniform(9, 27, len(i))
    return a


def vinyl():
    a = flecks(np.random.default_rng(109), (768, 768))
    a[:1, :] -= 38
    a[:, :1] -= 38
    return toned((205, 201, 196), a)


def office_floor(big_box, small_front, legs):
    """整张地胶按办公室边界展开。静态家具的软阴影烘入颜色，不叠加碰撞体。"""
    w, h = size = 1568, 2528
    rng = np.random.default_rng(283)
    tone = flecks(rng, size)

    def xy(x, y):
        return round((x+1.60)*400), round((3.57-y)*400)

    for x in (-1.05, .45, 1.95):
        u, _ = xy(x, 0)
        tone[:, u-1:u+1] -= 61
        tone[:, u+1:u+2] += 14
    for y in (-1.35, 1.64):
        _, v = xy(0, y)
        tone[v:v+2] -= 46
    # 以低分辨率计算遮蔽，分别表示漫射光和接触处的窄影。
    for radius, shapes in (
        (.21, [(-1.58, -2.66, .76, -1.45, 48), (-.1, 1.31, 1.05, 3.01, 61),
               (-1.6, -.42, -.71, 1.53, 61), (1.86, 1.43, 2.32, 2.84, 73),
               (-1.6, 2.68, .34, 3.57, 49), (2.12, -2.71, 2.32, -1.8, 68),
               (-1.6, -1.05, -1.16, -.58, 47)]),
        (.045, [(.075, 1.28, 1., 2.95, 58), (1.87, 1.45, 2.32, 2.8, 83),
                (-1.58, -.33, -.67, 1.5, 68), (-1.6, -1.03, -1.18, -.6, 82),
                (-.8, 2.78, .17, 3.30, 70), (.32, small_front-.23, .64, small_front, 69),
                (1.55, 1.65, 1.8, 2.15, 48), (2.02, -1.8, 2.28, -1.45, 69)])):
        mask = Image.new("L", (w//4, h//4))
        pen = ImageDraw.Draw(mask)
        for x, y, u, v, value in shapes:
            pen.rectangle(tuple(i//4 for i in (*xy(x, v), *xy(u, y))), value)
        if radius < .1:
            pen.polygon([tuple(i//4 for i in xy(*pt)) for pt in big_box], 64)
        for x, y, r in ((.20, -.75, .28), (1.75, 1., .28), (1.975, .25, .26),
                        (-.575, 2.325, .31), (-.52, -.57, .38), (-1.225, 3.075, .2)):
            a, b = xy(x, y)
            r *= 100 if radius > .1 else 36
            pen.ellipse((a/4-r, b/4-r, a/4+r, b/4+r), 73 if radius > .1 else 25)
        tone -= np.asarray(mask.filter(ImageFilter.GaussianBlur(radius*100)).resize(size))
    # 脚轮、桌脚下的小面积接触影。
    for x, y, angle in ((.2, -.75, 0), (1.75, 1., -85), (-.575, 2.325, 75)):
        for a in np.radians(np.arange(5)*72+15+angle):
            u, v = xy(x+.264*np.cos(a), y+.264*np.sin(a))
            j, i = np.ogrid[-36:36, -36:36]
            tone[v-36:v+36, u-36:u+36] -= 96*np.exp(-(i*i+j*j)/400)
    for x in legs:
        for y in (-1.514, -2.56):
            u, v = xy(x, y)
            j, i = np.ogrid[-40:40, -40:40]
            tone[v-40:v+40, u-40:u+40] -= 109*np.exp(-(i*i+j*j)/465)
    # 少量轮印和斑点，位置固定，随视角变化保持一致。
    im = toned((214, 210, 205), tone)
    d = ImageDraw.Draw(im, "RGBA")
    for x, y, count in ((.46, -.72, 70), (1.4, -.4, 32), (-.49, 2.5, 20), (1.08, -1.87, 18)):
        for _ in range(count):
            u, v = xy(x+rng.normal(0, .065), y+rng.normal(0, .08))
            r = int(rng.integers(1, 8))
            d.ellipse((u-r, v-r, u+r, v+r//2), fill=(79, 73, 67, int(rng.integers(20, 105))))
    return im


def wall(width, color, *, door=False):
    """平整的白漆，只有墙角、门后的柔和阴影和两道浅划痕。"""
    w, h = round(width*200), 532
    x, z = np.linspace(0, width, w)[None, :], np.linspace(2.66, 0, h)[:, None]
    edge = np.minimum(np.minimum(x, width-x), np.minimum(z, 2.66-z))
    a = -29*np.exp(-edge/.23)
    if door:
        a -= 100*np.exp(-np.maximum(x-.82, 0)/.13)*np.clip((2.29-z)/.32, 0, 1)
    im = toned(color, a[:, ::-1] if door else a)
    if not door:
        pen = ImageDraw.Draw(im)
        pen.line((653, 333, 669, 332), fill=(223, 223, 221))
        pen.line((677, 333, 683, 333), fill=(226, 226, 224))
    return im


def waybill():
    im = Image.new("RGB", (300, 182), "#edeae2")
    d = ImageDraw.Draw(im)
    d.rectangle((5, 5, 294, 176), outline="#525251", width=2)
    d.text((14, 9), "EXPRESS   02", font=font(26), fill="#323334")
    rng = np.random.default_rng(42)
    for x in range(16, 280, 5):
        d.rectangle((x, 59, x+int(rng.integers(1, 4)), 118), fill="#232424")
    for y in (132, 141, 152):
        d.line((14, y, 190+y%13*5, y), fill="#696865", width=3)
    return im


def mesh_fabric():
    y, x = np.indices((512, 512))
    return toned((50, 51, 53), ((x+y)%8 < 3)*39. + ((x-y)%9 < 3)*23. - 25.)


def night(width, seed):
    """以深蓝灰表现夜间玻璃，用远处灯点和室内灯影打破纯色。"""
    w, h = size = round(width*220), 530
    rng = np.random.default_rng(seed)
    delta = noise(rng, size, (11, 24), 7) + noise(rng, size, size, 5)
    for i in range(12, w, 43):
        delta[:, i:i+3] -= 12
        delta[196:376, i+3:i+29] += rng.integers(-8, 15)
    for j in range(140, 530, 64):
        delta[j:j+5] -= 15
    im = toned((38, 49, 67), delta)
    d = ImageDraw.Draw(im, "RGBA")
    for _ in range(round(width*13)):
        x, y = rng.integers((0, 215), (w, h))
        d.rectangle((x, y, x+4, y+2), fill=(255, 224, 167, 85))
    d.polygon([(w*.06, 86), (w*.81, 72), (w*.86, 208), (w*.13, 228)], fill=(162, 163, 185, 69))
    d.rectangle((w*.20, 116, w*.23, 170), fill=(238, 243, 245, 120))
    return im.filter(ImageFilter.GaussianBlur(1.1))


def wood_panel(width, height, oak=False):
    w, h = size = round(512*width), round(512*height)
    rng = np.random.default_rng(w+h)
    x, y = np.linspace(0, 1, w)[None, :], np.linspace(0, 1, h)[:, None]
    a = noise(rng, size, size, 5) + noise(rng, size, (w//3, 8), 2.8)
    a += noise(rng, size, (w//13, 4), 2.4)
    a += noise(rng, size, (w//2, h//6), 3.4)
    a -= 18*np.exp(-np.minimum(y, 1-y)*14)
    a -= 13*np.exp(-np.minimum(x, 1-x)*21)
    if oak:
        a -= 24*y+9*np.sin(3*y+1.2*x)
    else:
        a += 8*y
    return toned((217, 194, 171) if oak else (98, 86, 81), a)


def desktop(workbench):
    rng = np.random.default_rng(302)
    w, h = size = (936, 476) if workbench else (372, 668)
    a = noise(rng, size, size, 3.5) + noise(rng, size, (64, 64), 1.5)
    if workbench:
        spots = [(-.90, -2, .16, .18), (-.04, -1.96, .21, .14), (.5, -1.68, .21, .08)]
        x, y = np.linspace(-1.58, .76, w)[None, :], np.linspace(-1.43, -2.62, h)[:, None]
    else:
        spots = [(.36, 1.58, .15, .12), (.775, 2.375, .12, .17), (.76, 1.46, .22, .18), (.50, 1.36, .07, .07)]
        x, y = np.linspace(.07, 1., w)[None, :], np.linspace(2.95, 1.28, h)[:, None]
    for u, v, rx, ry in spots:
        a -= 74*np.exp(-((x-u)/rx)**2-((y-v)/ry)**2)
    if workbench:
        return toned((235, 233, 229), a)
    im = toned((110, 96, 87), a)
    im.paste(toned((187, 175, 160), a[17:-22, :212]), (0, 17))
    return im


def document():
    im = Image.new("RGB", (360, 260), "#ededef")
    d = ImageDraw.Draw(im)
    d.rectangle((17, 20, 339, 228), outline="#8994ac", width=2)
    for y in range(48, 220, 18):
        d.line((18, y, 338, y), fill="#9da6ae")
        for x in (30, 110, 236):
            d.line((x, y-8, x+30+(y*x)%39, y-8), fill="#646a73", width=3)
    d.line((88, 20, 88, 228), fill="#9da6ae", width=2)
    d.line((215, 20, 215, 228), fill="#9da6ae", width=2)
    return im


def black_screen():
    x, y = np.linspace(0, 1, 512), np.linspace(0, 1, 320)[:, None]
    a = 22*np.exp(-((x-.85)**2+2*y*y)/.25) + 9*np.sin(3*x+1)*np.cos(2*y)
    return toned((18, 21, 25), a)


def leaf():
    rng = np.random.default_rng(771)
    w, h = 128, 192
    x, y = np.linspace(-1, 1, w), np.linspace(0, 1, h)[:, None]
    a = 14*x + 16*np.cos(3*y)+noise(rng, (w, h), (64, 96), 7)
    a += 27*np.exp(-np.abs(x)*65)
    a += np.maximum(0., np.cos(41*y-9*np.abs(x))-0.8)*110
    return toned((104, 134, 54), a)


def kraft(w, h, shadow=0):
    """牛皮纸的短纤维、折痕、封箱胶带。台下纸箱处于工作台遮挡中。"""
    size = round(w*860), round(h*860)
    rng = np.random.default_rng(sum(size))
    x = np.linspace(0, 1, size[0])[None, :]
    z = np.linspace(0, 1, size[1])[:, None]
    tone = noise(rng, size, size, 10) + noise(rng, size, (25, 16), 4)
    tone += 12*(z < .13) - 32*np.exp(-np.minimum(x, 1-x)*37) - 23*z**4
    tone -= 17*np.exp(-np.abs(z-.135)*260) + shadow
    return toned((179, 145, 106), tone)


def shade():
    size = 336, 512
    rng = np.random.default_rng(121)
    x, z = np.linspace(0, 1, 336), np.linspace(0, 1, 512)[:, None]
    a = noise(rng, size, size, 4.) + noise(rng, size, (46, 70), 1.4)
    a += 24*z-28*np.exp(-np.minimum(x, 1-x)*28)-27*np.exp(-z*12)
    return toned((169, 172, 174), a)

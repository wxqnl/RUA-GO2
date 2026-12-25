"""多视角立体匹配：以 VGGT 深度为起点，让每个像素在相邻照片的高清画面里互相印证，细化到毫米级。

VGGT 只看 518 像素宽的缩图，轮廓和细腿会糊。位姿修正到半个像素以内以后，原图里的纹理和边缘足以把深度定得更准。
没有纹理的地方匹配不出来，保留 VGGT 的形状，只按附近印证过的像素校准。只在 VGGT 的 Python 环境里运行。
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .bundle import solve_pose

SOURCES, BEST = 8, 3                                # 每张照片找几张来印证；每个像素取其中最吻合的几张，避开遮挡
REACH, STEP = 2, 2                                  # 比对的小块：5×5 个点，间隔 2 像素
TONE, QUIET = .08, 2.5e-5                           # 小块里和中间颜色差多少还算同一表面；起伏小于后者当作没有纹理
FAINT = .02                                         # 对齐明暗时，图像噪声至少按这么大算


def rays(H, W, K, dev):
    v, u = torch.meshgrid(torch.arange(H, device=dev) + .5, torch.arange(W, device=dev) + .5, indexing="ij")
    return torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1).float()


def look(image, x, y, mode="bilinear"):
    """在 [C,H,W] 的像素坐标 (x, y) 处取值，返回 [C, *x.shape]。"""
    H, W = image.shape[-2:]
    grid = torch.stack([x / W * 2 - 1, y / H * 2 - 1], -1).view(1, 1, -1, 2)
    return F.grid_sample(image[None], grid, mode=mode, align_corners=False)[0, :, 0].view(-1, *x.shape)


def partners(depth, poses, K, count=SOURCES, cells=(9, 16)):
    """每张照片的印证对象：看得见同一处、又隔开几度到三十度。贪心挑选，让画面各处都有人印证。"""
    n, H, W = depth.shape
    dev, T = depth.device, torch.as_tensor(np.stack(poses), dtype=torch.float32, device=depth.device)
    # 下面发出的射线穿过格子中心，不能拿格子左上角的深度（缩到 16 列时会差约 16 像素）。
    small = F.interpolate(depth[:, None], cells, mode="nearest-exact")[:, 0]
    k = K.copy()
    k[0] *= cells[1] / W
    k[1] *= cells[0] / H
    local = rays(*cells, k, dev)[None] * small[..., None]
    world = torch.einsum("nij,nhwj->nhwi", T[:, :3, :3], local) + T[:, None, None, :3, 3]
    out = []
    for i in range(n):
        p = world[i].view(-1, 3)
        q = torch.einsum("nji,npj->npi", T[:, :3, :3], p[None] - T[:, None, :3, 3])
        z = q[..., 2]
        u, v = q[..., 0] / z.clamp(min=.05) * K[0, 0] + K[0, 2], q[..., 1] / z.clamp(min=.05) * K[1, 1] + K[1, 2]
        ok = (z > .15) & (u > 4) & (u < W - 4) & (v > 4) & (v < H - 4) & (small[i].view(-1) > 0)
        d = depth.view(n, -1).gather(1, v.long().clamp(0, H - 1) * W + u.long().clamp(0, W - 1))
        ok &= (d - z).abs() < .06 * z + .03
        a, b = F.normalize(p - T[i, :3, 3], dim=-1), F.normalize(p[None] - T[:, None, :3, 3], dim=-1)
        angle = torch.rad2deg(torch.arccos((a[None] * b).sum(-1).clamp(-1, 1)))
        near = (small[i].view(-1) / z.clamp(min=.05)).clamp(max=1.6)                 # 离得太远的照片分辨率不够
        gain = ok * (angle / 6).clamp(max=1) * torch.exp(-((angle - 12).clamp(min=0) / 14) ** 2) * near.clamp(max=1) ** .5
        gain[i] = 0
        picked, have = [], torch.zeros(p.shape[0], device=dev)
        for _ in range(min(count, n - 1)):
            worth = (gain / (1 + have)).sum(1)
            j = int(worth.argmax())
            if float(worth[j]) < 1.5:
                break
            picked.append(j)
            have += gain[j]
            gain[j] = 0
        out.append(picked)
    return out


class Matcher:
    """一张参考照片对若干张印证照片。"""

    def __init__(self, i, picked, gray, poses, K):
        self.H, self.W = gray.shape[1:]
        self.K, dev = K, gray.device
        self.pages = gray[picked]
        T = np.linalg.inv(np.stack([poses[j] for j in picked])) @ poses[i]
        self.T = torch.as_tensor(T, dtype=torch.float32, device=dev)
        self.ray = rays(self.H, self.W, K, dev)
        self.base = [self.ray @ t[:3, :3].T for t in self.T]
        k = torch.arange(-REACH, REACH + 1, device=dev) * STEP
        dv, du = (q.reshape(-1, 1, 1).float() for q in torch.meshgrid(k, k, indexing="ij"))
        self.du, self.dv = du / K[0, 0], dv / K[1, 1]
        block = F.pad(gray[i][None, None], (REACH * STEP,) * 4, mode="replicate")
        patch = F.unfold(block, 2 * REACH + 1, dilation=STEP).view(-1, self.H, self.W)
        near = torch.exp(-(du ** 2 + dv ** 2) / (2 * (1.2 * REACH * STEP) ** 2))
        self.share = torch.exp(-((patch - gray[i]) / TONE) ** 2) * near     # 颜色相近的才算同一表面，否则物体边上的空白会被物体带走
        self.share /= self.share.sum(0)
        self.part = patch * self.share
        self.mean = self.part.sum(0)
        self.var = ((patch * self.part).sum(0) - self.mean ** 2).clamp(min=0)

    def cost(self, depth, normal):
        """假设各像素处是一小块平面，看它投到别的照片里像不像。返回 0（吻合）至 1（看不出）以上。"""
        (H, W), K, mid = (self.H, self.W), self.K, len(self.du) // 2
        top = (normal * self.ray).sum(-1) * depth
        inv = 1 / depth + normal[..., 0] / top * self.du + normal[..., 1] / top * self.dv       # 小块内各点的深度倒数随像素线性变化
        found = []
        for T, page, base in zip(self.T, self.pages, self.base):
            x, y, z = (torch.addcmul(base[..., k] + T[k, 0] * self.du + T[k, 1] * self.dv, T[k, 3], inv) for k in range(3))
            out = (z < .05 * inv.abs()).any(0)
            z = z.clamp_(min=1e-3).reciprocal_()
            x = x.mul_(z).mul_(2 * K[0, 0] / W).add_(2 * K[0, 2] / W - 1)
            y = y.mul_(z).mul_(2 * K[1, 1] / H).add_(2 * K[1, 2] / H - 1)
            out |= (x[mid].abs() > 1 - 4 / W) | (y[mid].abs() > 1 - 4 / H)
            value = F.grid_sample(page[None, None], torch.stack([x, y], -1).view(1, -1, W, 2), align_corners=False).view(-1, H, W)
            mine = value * self.share
            mean = mine.sum(0)
            var, cross = (mine * value).sum(0) - mean ** 2, (value * self.part).sum(0) - mean * self.mean
            fit = cross / ((self.var * var.clamp(min=0)).sqrt() + QUIET)
            found.append(torch.where(out, 1.2, 1 - fit.clamp(-.2, 1)))
        return torch.stack(found).topk(min(BEST, len(found)), 0, largest=False)[0].mean(0)


def tilt(depth, ray):
    """由深度图求法向，朝向相机。"""
    p = ray * depth[..., None]
    n = torch.cross(p[1:-1, 2:] - p[1:-1, :-2], p[2:, 1:-1] - p[:-2, 1:-1], dim=-1)
    n = F.pad(F.normalize(n, dim=-1).permute(2, 0, 1)[None], (1, 1, 1, 1), mode="replicate")[0].permute(1, 2, 0)
    n = torch.where((n * ray).sum(-1, keepdim=True) > 0, -n, n)
    flat = -F.normalize(ray, dim=-1)
    n = torch.where(((n * flat).sum(-1, keepdim=True) > .12) & torch.isfinite(n).all(-1, keepdim=True), n, flat)
    return F.normalize(n, dim=-1)


def refine(start, matcher, turns=(.05, .025, .012, .006, .003), pull=.06, generator=None):
    """从 start 出发反复试探：借邻居的平面、随机小幅改动，留下更吻合的。返回深度、法向、吻合度。"""
    ray, dev, (H, W) = matcher.ray, start.device, start.shape
    lost = start <= 0
    first = torch.where(lost, start[~lost].median() if bool((~lost).any()) else 2., start)
    depth, normal = first.clone(), tilt(F.avg_pool2d(first[None, None], 5, 1, 2, count_include_pad=False)[0, 0], ray)
    drift = lambda d: pull * ((d / first).log().abs() / .06).clamp(max=1.5)
    photo = matcher.cost(depth, normal)
    score = photo + drift(depth)

    def attempt(d, n):
        nonlocal depth, normal, photo, score
        top = (n * ray).sum(-1)
        ok = (d > .15) & (d < 12) & (top < -.05)
        d = torch.where(ok, d, depth)
        n = torch.where(ok[..., None], n, normal)
        new = matcher.cost(d, n)
        total = new + drift(d)
        win = total < score
        depth, photo, score = torch.where(win, d, depth), torch.where(win, new, photo), torch.where(win, total, score)
        normal = torch.where(win[..., None], n, normal)

    hops = ((0, 1), (0, -1), (1, 0), (-1, 0), (0, 5), (0, -5), (5, 0), (-5, 0), (3, 3), (-3, -3), (3, -3), (-3, 3), (0, 13), (0, -13), (13, 0), (-13, 0))
    for turn, size in enumerate(turns):
        for hop in range(4):                                            # 邻居的平面延伸到这里
            dv, du = hops[(turn * 4 + hop) % len(hops)]
            d, n, r = (torch.roll(q, (dv, du), (0, 1)) for q in (depth, normal, ray))
            attempt(d * (n * r).sum(-1) / (n * ray).sum(-1).clamp(max=-1e-3), n)
        noise = lambda *s: torch.randn(*s, device=dev, generator=generator)
        attempt(depth * torch.exp(size * noise(H, W)), normal)
        attempt(depth * torch.exp(size * noise(H, W)), F.normalize(normal + 6 * size * noise(H, W, 3), dim=-1))
        attempt(depth, F.normalize(normal + 8 * size * noise(H, W, 3), dim=-1))
    return depth, normal, photo


def verify(i, picked, depth, poses, K, pixels=1.5, ratio=.01):
    """这张照片的深度投到别的照片，再投回来，应当落在原处。返回有几张照片印证，以及印证后的平均深度。"""
    dev, (H, W) = depth.device, depth.shape[1:]
    ray, d = rays(H, W, K, dev), depth[i].float()
    count, total = torch.zeros(H, W, device=dev), d.clone()
    y0, x0 = torch.meshgrid(torch.arange(H, device=dev) + .5, torch.arange(W, device=dev) + .5, indexing="ij")
    for j in picked:
        T = torch.as_tensor(np.linalg.inv(poses[j]) @ poses[i], dtype=torch.float32, device=dev)
        p = (ray * d[..., None]) @ T[:3, :3].T + T[:3, 3]
        z = p[..., 2].clamp(min=.05)
        x, y = p[..., 0] / z * K[0, 0] + K[0, 2], p[..., 1] / z * K[1, 1] + K[1, 2]
        ok = (p[..., 2] > .1) & (x > 1) & (x < W - 1) & (y > 1) & (y < H - 1)
        e = look(depth[j].float()[None], x, y, "nearest")[0]
        xx, yy = x.floor() + .5, y.floor() + .5
        q = torch.stack([(xx - K[0, 2]) / K[0, 0] * e, (yy - K[1, 2]) / K[1, 1] * e, e], -1)
        q = (q - T[:3, 3]) @ T[:3, :3]
        zz = q[..., 2].clamp(min=.05)
        off = torch.hypot(q[..., 0] / zz * K[0, 0] + K[0, 2] - x0, q[..., 1] / zz * K[1, 1] + K[1, 2] - y0)
        good = ok & (e > .1) & (off < pixels) & ((zz - d).abs() < ratio * d)
        count += good
        total += torch.where(good, zz, 0.)
    return count, total / (count + 1)


def discord(i, picked, depth, gray, poses, K):
    """这张照片和印证照片有多对不上：按深度投过去，看明暗起伏是否一致，取各对的中位数，0 为完全一致。没对齐的照片明显偏大。"""
    H, W = depth.shape[1:]
    own, *others = local_contrast(gray[[i, *picked]])[:, 0]
    ray, out = rays(H, W, K, depth.device), []
    for j, other in zip(picked, others):
        T = torch.as_tensor(np.linalg.inv(poses[j]) @ poses[i], dtype=torch.float32, device=depth.device)
        q = (ray * depth[i][..., None]) @ T[:3, :3].T + T[:3, 3]
        z = q[..., 2].clamp(min=.05)
        x, y = q[..., 0] / z * K[0, 0] + K[0, 2], q[..., 1] / z * K[1, 1] + K[1, 2]
        ok = (q[..., 2] > .1) & (x > 2) & (x < W - 2) & (y > 2) & (y < H - 2) & (own.abs() > .3)
        ok &= (look(depth[j][None], x, y, "nearest")[0] - z).abs() < .02 * z + .01
        if int(ok.sum()) > 500:
            a, b = own[ok], look(other[None], x, y)[0][ok]
            out.append(1 - float((a * b).mean() / ((a * a).mean() * (b * b).mean()).sqrt()))
    return float(np.median(out)) if out else 1.


def steady_walls(tree, normal, rough, dev):
    """只用雷达拟合宽阔的墙面。邻域不够大、拐角、桌腿、靠墙物品都不给墙面约束。"""
    index = np.flatnonzero((rough < .009) & (abs(normal[:, 2]) < .15) & (np.linalg.norm(normal, axis=1) > .9))
    if len(index) < 80:
        return None
    p = tree.data[index]
    pick = np.unique(np.floor(p / .08), axis=0, return_index=True)[1]
    centers, normals = [], []
    for ids in np.array_split(index[pick], 1 + len(pick) // 4096):
        near = tree.query(tree.data[ids], k=80, workers=4)[1]
        xyz = tree.data[near]
        center = xyz.mean(1)
        d = xyz - center[:, None]
        value, vec = np.linalg.eigh(d.transpose(0, 2, 1) @ d / len(near[0]))
        n = vec[:, :, 0]
        sign = (n * normal[ids]).sum(1)
        keep = ((value[:, 0] < .010**2) & (value[:, 1] > .04**2) & (value[:, 2] < .22**2)
                & (abs(n[:, 2]) < .11) & (abs(sign) > .94))
        centers.append(center[keep])
        normals.append(n[keep] * np.sign(sign[keep, None]))
    centers = np.concatenate(centers)
    if len(centers) < 20:
        return None
    # XT16 只在少数高度有回波。用附近共面的雷达片复核朝向，避免把一个小片的角度
    # 误差外推成几厘米的深度误差。门框、墙角、前景与另一侧的平行墙不能参与拟合。
    directions = np.concatenate(normals)
    for lo in range(0, len(centers), 512):
        pts, ns = centers[lo:lo+512], directions[lo:lo+512]
        distance, ind = tree.query(pts, k=512, distance_upper_bound=.52, workers=4)
        ok = np.isfinite(distance)
        ind[~ok] = 0
        xyz = tree.data[ind]
        ok &= (rough[ind] < .018) & (np.abs((normal[ind] * ns[:, None]).sum(-1)) > .88)
        for tol in (.035, .018):
            residual = ((xyz - pts[:, None]) * ns[:, None]).sum(-1)
            w = ok / (1. + (residual / tol) ** 2) ** 2
            c = (w[..., None] * xyz).sum(1) / np.maximum(1., w.sum(1))[:, None]
            d = xyz - c[:, None]
            val, vec = np.linalg.eigh((d * w[..., None]).transpose(0, 2, 1) @ d)
            side = (vec[:, :, 0] * ns).sum(1)
            good = ((w.sum(1) > 80) & (val[:, 1] > .075**2 * w.sum(1))
                    & (abs(side) > .995) & (val[:, 0] < .012**2 * w.sum(1)))
            ns[good] = vec[good, :, 0] * np.sign(side[good, None])
            pts[good] = c[good]
    walls = Planes(cKDTree(centers), directions, np.zeros(len(centers)), dev)
    # 墙附近有缺测时，拿深度差分求方向本身就不可靠。由雷达上的宽平面给出方向，
    # 调用方再逐像素检查邻域中有多少深度支持同一平面，不把前面的孤立物体压上去。
    walls.kinds = [(walls.kinds[0][0], walls.kinds[0][1], .5, None)]
    return walls


class Planes:
    """雷达扫到的平面。照片里落在平面附近的像素，直接取平面上的深度：平面由许多雷达点平均而来，比单张照片准。"""

    def __init__(self, tree, normal, rough, dev):
        center = np.asarray(tree.data)
        put = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
        firm = (rough < .012) & (np.abs(normal).sum(1) > 0)
        self.normal, self.offset, self.dev = put(normal), put((normal * center).sum(1)), dev
        self.kinds = [(tree, firm, .08, None)]
        # 雷达没扫到、但旁边就是同一块地面或墙面的地方：离平面很近、朝向也一致才算
        for part in (np.abs(normal[:, 2]) > .97, np.abs(normal[:, 2]) < .15):
            part = part & firm & (rough < .009)
            if part.sum() > 50:
                self.kinds.append((cKDTree(center[part]), np.flatnonzero(part), .6, .93))

    def snap(self, depth, pose, K, ease=.02, perp=.05, cell=4):
        """返回深度和取自平面的像素。"""
        (H, W), T = depth.shape, torch.as_tensor(pose, dtype=torch.float32, device=self.dev)
        ray = rays(H, W, K, self.dev)
        way = ray @ T[:3, :3].T
        X = (way * depth[..., None] + T[:3, 3])[cell // 2::cell, cell // 2::cell]
        spot = X.reshape(-1, 3).cpu().numpy()
        wide = lambda a: torch.as_tensor(a, device=self.dev).view(X.shape[:2]).repeat_interleave(cell, 0).repeat_interleave(cell, 1)
        fill = lambda a: F.pad(wide(a)[None, None].float(), (0, max(0, W - X.shape[1] * cell), 0, max(0, H - X.shape[0] * cell)), mode="replicate")[0, 0, :H, :W]
        out, done, own = depth, torch.zeros_like(depth, dtype=torch.bool), None
        for tree, which, reach, same in self.kinds:
            far, near = tree.query(spot, distance_upper_bound=reach, workers=8)
            ok = np.isfinite(far)
            near[~ok] = 0
            if same is None:
                ok[ok] = which[near[ok]]
            else:
                near = which[near]
            at, ok = fill(near.astype(np.float64)).long(), fill(ok) > 0
            n = self.normal[at]
            top = (n * way).sum(-1)
            e = (self.offset[at] - n @ T[:3, 3]) / top.clamp(max=-1e-3)
            off = (e - depth).abs()
            ok = ok & (depth > 0) & ~done & (top < -.03) & (off * top.abs() < perp) & (off < ease * depth + .015)
            if same is not None:
                if own is None:
                    own = tilt(F.avg_pool2d(depth[None, None], 9, 1, 4, count_include_pad=False)[0, 0], ray) @ T[:3, :3].T
                ok &= (own * n).sum(-1) > same
            out, done = torch.where(ok, e, out), done | ok
        return out, done


def spread(value, known, levels=7):
    """把 known 处的 value 平滑地铺到整张图。"""
    v, w = [(value * known)[None, None]], [known[None, None].float()]
    for _ in range(levels):
        size = max(1, v[-1].shape[2] // 2), max(1, v[-1].shape[3] // 2)
        v.append(F.adaptive_avg_pool2d(v[-1], size))
        w.append(F.adaptive_avg_pool2d(w[-1], size))
    out = v[-1].sum() / w[-1].sum().clamp(min=1e-9)
    out = out.expand_as(v[-1])
    for a, b in zip(v[::-1], w[::-1]):
        out = F.interpolate(out, a.shape[2:], mode="bilinear", align_corners=False) if out.shape != a.shape else out
        mix = (b * 6).clamp(max=1)
        out = mix * a / b.clamp(min=1e-9) + (1 - mix) * out
    return out[0, 0]


# 位姿精修 ------------------------------------------------------------------

def local_contrast(gray, size=21, eps=.02):
    """减去周围的平均亮度再除以起伏，曝光和光照变化就不影响对齐。"""
    x = gray[:, None]
    pad = size // 2
    mean = F.avg_pool2d(F.pad(x, (pad,) * 4, mode="replicate"), size, 1)
    var = F.avg_pool2d(F.pad(x * x, (pad,) * 4, mode="replicate"), size, 1) - mean ** 2
    return (x - mean) / (var.clamp(min=0).sqrt() + eps)


def shrink(gray, factor):
    """缩小前先模糊，不产生假纹理。"""
    k = torch.tensor([1., 4., 6., 4., 1.], device=gray.device) / 16
    blur = lambda x: F.conv2d(F.pad(F.conv2d(F.pad(x, (2, 2, 0, 0), mode="replicate"), k[None, None, None]), (0, 0, 2, 2), mode="replicate"),
                              k[None, None, :, None])
    x = blur(gray[:, None])
    while factor > 1:
        x = blur(F.avg_pool2d(x, 2))
        factor //= 2
    return x[:, 0]


def polish(poses, depth, usable, gray, mates, K, lidar, levels=((4, 6), (2, 8), (1, 8)), points=2500, slack=.03, hold=(np.radians(.5), .03),
           firm=.01, check=lambda: None, generator=None):
    """直接法联合优化：同一点在各张照片里的明暗应当一致。变量是全部位姿和每个取样点的深度，深度先消元。

    depth 是现有深度，usable 标出可信像素，slack 是深度的相对误差。lidar 是 (KD 树, 法向, 粗糙度)：落在雷达平面附近的点
    应当就在那个面上（误差约 firm），整体因此不会漂移。每走一步都看各张照片是不是更一致了，变差就退回来，步子改小再走。
    返回精修后的位姿和最终的残差。"""
    tree, normal, rough = lidar
    dev, n = gray.device, len(poses)
    T0 = torch.as_tensor(np.stack(poses), dtype=torch.float64, device=dev)
    T, noise = T0.clone(), None
    for scale, turns in levels:
        packs, X0, real, seen_at, size = [], [], [], [], 24
        for a in range(0, n, 12):                                       # 分批，省显存
            image = local_contrast(shrink(gray[a:a + 12], scale))
            H, W = image.shape[2:]
            k = K.copy()
            k[0] *= W / gray.shape[2]
            k[1] *= H / gray.shape[1]
            gx = F.pad(image[..., 2:] - image[..., :-2], (1, 1)) / 2
            gy = F.pad(image[..., 2:, :] - image[..., :-2, :], (0, 0, 1, 1)) / 2
            near = F.interpolate((depth[a:a + 12] * usable[a:a + 12])[:, None], (H, W), mode="nearest-exact")[:, 0]
            chance = (gx ** 2 + gy ** 2).sqrt()[:, 0].clamp(max=.6) * (near > 0)
            chance[:, :3] = chance[:, -3:] = 0
            chance[:, :, :3] = chance[:, :, -3:] = 0
            most = F.max_pool2d(chance[:, None], size, size, ceil_mode=True)       # 各处都取到点，不让纹理最强的一块独占
            chance = (chance / (F.interpolate(most, scale_factor=size, mode="nearest")[:, 0, :H, :W] + .05)).view(len(near), -1)
            at = torch.multinomial(chance + 1e-9, min(points, H * W // 8), generator=generator)
            real.append(chance.gather(1, at) > 1e-6)
            X0.append(rays(H, W, k, dev).view(-1, 3)[at] * near.view(len(near), -1).gather(1, at)[..., None])
            seen_at.append(image.view(len(near), -1).gather(1, at))
            packs.append(torch.cat([image, gx, gy], 1).half())
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        stack, X0, real, value = torch.cat(packs), torch.cat(X0), torch.cat(real), torch.cat(seen_at)
        del packs, image, gx, gy, chance
        d = F.interpolate((depth * usable)[:, None], (H, W), mode="nearest-exact")[:, 0].half()
        s, best, back, damp = torch.zeros_like(value), None, False, 1e-4
        for turn in range(turns + 1):                                   # 多出的一轮只检查最后一步
            check()
            if turn % 3 == 0 or back:                                   # 取样点各自对应哪块雷达平面
                world = (X0 * torch.exp(s)[..., None]) @ T[:, :3, :3].float().transpose(1, 2) + T[:, None, :3, 3].float()
                far, near = tree.query(world.view(-1, 3).cpu().numpy(), distance_upper_bound=.07, workers=8)
                good = np.isfinite(far)
                good[good] = (rough[near[good]] < .012) & (np.abs(normal[near[good]]).sum(1) > 0)
                near[~good] = 0
                flat = torch.as_tensor(good, device=dev).view(n, -1) & real
                center = torch.as_tensor(tree.data[near], dtype=torch.float32, device=dev).view(n, -1, 3)
                face = torch.as_tensor(normal[near], dtype=torch.float32, device=dev).view(n, -1, 3)
            A = torch.zeros(n * n, 6, 6, dtype=torch.float64, device=dev)
            g = torch.zeros(n, 6, dtype=torch.float64, device=dev)
            inv, kept, errors, sure = torch.linalg.inv(T), [], [], []
            for i in range(n):
                m = len(mates[i])
                if m < 1:
                    kept.append(None)
                    continue
                j = torch.tensor(mates[i], device=dev)
                rel = (inv[j] @ T[i]).float()
                X = X0[i] * torch.exp(s[i])[:, None]
                q = X[None] @ rel[:, :3, :3].transpose(1, 2) + rel[:, None, :3, 3]
                z = q[..., 2].clamp(min=.05)
                u, v = q[..., 0] / z * fx + cx, q[..., 1] / z * fy + cy
                ok = real[i][None] & (q[..., 2] > .15) & (u > 2) & (u < W - 2) & (v > 2) & (v < H - 2)
                got = F.grid_sample(stack[j].float(), torch.stack([u / W * 2 - 1, v / H * 2 - 1], -1)[:, None], align_corners=False)[:, :, 0]
                seen = d[j[:, None], v.long().clamp(0, H - 1), u.long().clamp(0, W - 1)]
                ok &= (seen <= 0) | ((seen - z).abs() < .04 * z + .03)      # 被挡住的不算
                r = got[:, 0] - value[i]
                errors.append(r[ok].abs()[::7])
                sure.append(r[ok & (ok.sum(0) > 2)].abs()[::7])
                sigma = noise or .3
                w = ok / (1 + (r / (2 * sigma)) ** 2) ** 2 / sigma ** 2
                a, b = got[:, 1] * fx / z, got[:, 2] * fy / z
                dq = torch.stack([a, b, -(a * q[..., 0] + b * q[..., 1]) / z], -1)       # 残差对相机 j 系坐标的导数
                back = dq @ rel[:, :3, :3]                                               # 换到相机 i 系
                Ji = torch.cat([torch.cross(X[None].expand_as(back), back, dim=-1), back], -1)
                Jj = -torch.cat([torch.cross(q, dq, dim=-1), dq], -1)
                Js = (back * X[None]).sum(-1)
                # 到雷达平面的距离
                R = T[i, :3, :3].float()
                local = face[i] @ R
                rl = ((X @ R.T + T[i, :3, 3].float() - center[i]) * face[i]).sum(-1)
                wl = flat[i] * ok.any(0) / (1 + (rl / (2 * firm)) ** 2) ** 2 / firm ** 2
                Jl, Jsl = torch.cat([torch.cross(X, local, dim=-1), local], -1), (local * X).sum(-1)
                Hs = (w * Js ** 2).sum(0) + slack ** -2 + wl * Jsl ** 2
                gs = (w * Js * r).sum(0) + s[i] * slack ** -2 + wl * Jsl * rl
                e = torch.cat([(w * Js)[..., None] * Jj, ((w * Js)[..., None] * Ji).sum(0, keepdim=True) + (wl * Jsl)[None, :, None] * Jl])        # [m+1, 点, 6]
                index = torch.cat([j, torch.tensor([i], device=dev)])
                block = torch.zeros(m + 1, m + 1, 6, 6, device=dev)
                wj = (w[..., None] * Jj).transpose(1, 2)
                diag = torch.arange(m, device=dev)
                block[diag, diag] += wj @ Jj
                cross = wj @ Ji
                block[diag, m] += cross
                block[m, diag] += cross.transpose(1, 2)
                block[m, m] += ((w[..., None] * Ji).transpose(1, 2) @ Ji).sum(0) + (wl[:, None] * Jl).T @ Jl
                block -= torch.einsum("apx,bpy->abxy", e / Hs[None, :, None], e)
                grad = torch.cat([(wj @ r[..., None])[..., 0], ((w[..., None] * Ji).transpose(1, 2) @ r[..., None])[..., 0].sum(0, keepdim=True) + (wl * rl) @ Jl])
                grad = grad - (e * (gs / Hs)[None, :, None]).sum(1)
                A.index_add_(0, (index[:, None] * n + index[None]).reshape(-1), block.view(-1, 6, 6).double())
                g.index_add_(0, index, grad.double())
                kept.append((index, e, Hs, gs))
            if not errors:
                break
            errors, sure = torch.cat(errors), torch.cat(sure)
            score = float(errors.clamp(max=.5).mean()) if len(errors) else 1.
            back = bool(best) and not score <= 1.03 * best[0]
            if back:
                T, s, damp = best[1], best[2].clone(), damp * 10
                continue
            if best is None or score < best[0]:           # 连续小幅变差也不能把最好的解覆盖掉
                best = score, T, s.clone()
            if turn == turns:
                break
            # 只有一两张别的照片看到的点，调一调深度就能完全吻合，用它们估噪声会得到接近 0 的数，其余的点就全被当成误匹配
            sure = sure if len(sure) > 200 else errors
            noise = max(FAINT, float(sure.median()) * 1.48) if len(sure) else .3
            thin = .15                                                  # 相邻像素的误差彼此相关，信息量打折
            pull = torch.tensor([hold[0] ** -2] * 3 + [hold[1] ** -2] * 3, dtype=torch.float64, device=dev)
            D = torch.linalg.inv(T0) @ T
            off = torch.cat([torch.stack([D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0], D[:, 1, 0] - D[:, 0, 1]], 1) / 2, D[:, :3, 3]], 1)
            A = A.view(n, n, 6, 6).permute(0, 2, 1, 3).reshape(6 * n, 6 * n) * thin
            A = A + torch.diag(pull.repeat(n)) + torch.diag(damp * A.diagonal())
            step = -solve_pose(A, (g * thin + off * pull).view(-1)).view(n, 6)
            for i, item in enumerate(kept):
                if item is not None:
                    index, e, Hs, gs = item
                    change = -(gs + (e * step[index].float()[:, None]).sum((0, 2))) / Hs
                    s[i] = (s[i] + change.clamp(-.05, .05)).clamp(-.15, .15)
            E = torch.zeros(n, 4, 4, dtype=torch.float64, device=dev)
            E[:, 0, 1], E[:, 0, 2], E[:, 1, 2] = -step[:, 2], step[:, 1], -step[:, 0]
            E[:, 1, 0], E[:, 2, 0], E[:, 2, 1] = step[:, 2], -step[:, 1], step[:, 0]
            E[:, :3, 3] = step[:, 3:]
            T = T @ torch.linalg.matrix_exp(E)
        if best:
            T = best[1]
        del stack
    return list(T.cpu().numpy()), noise or .3

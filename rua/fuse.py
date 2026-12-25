"""把各张照片的 VGGT 深度融合成一个连续表面，再贴上照片原图的纹理。

顺序：雷达逐处校准深度 → 光束平差修正拍摄位姿（见 bundle.py）→ 用原图再对一遍位姿、逐像素印证深度（见 stereo.py，需要 CUDA）
→ 截断距离场融合 → 补洞 → 提取网格 → 上色 → 导出。
每处表面只有一层，重叠的照片在同一层上混合，因此没有残影。只在 VGGT 的 Python 环境里运行。
"""
import gzip
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from rua import bundle, stereo
from rua.geometry import apply, backproject, visible

VOXEL, ROOMY = .015, 110e6          # 体素边长；场景太大时放大体素，总数不超过这么多
FINE, BYTES = .01, 26               # 照片互相印证过以后值得用的体素边长；一个体素从融合到提取网格最多占多少显存
WIDE, NARROW = 960, 640             # 互相印证时画面的宽度。照片太多、显存放不下时缩小，小于 NARROW 就不值得做了
LEAST = .15                         # 表面至少要有这么多分量才算数，约等于 2.5 米外正对着看一眼
GAP = .2                            # 窄于此的小洞补平
BACKED, ASIDE = .5, .06             # 和雷达吻合到这个程度，没有别的照片印证也可以拿来补空缺；补的面离已有的表面至少这么远，免得叠成两层
FAR = 6.
ODD = 20.                           # 颜色和多数照片差这么多（满分 255），分量就减半
TURNS = 2                           # 按原图对齐位姿的轮数，每轮用新位姿重新校准深度。再多也不会更准
ATLAS = 4096                        # 纹理宽度，装不下时加倍
MAGIC = b"RUA1"


# 单张深度 ------------------------------------------------------------------

def calibrate(depth, T, K, points, shape=(8, 14), bins=8, smooth=1.5):
    """用雷达点求一张随画面位置和远近缓慢变化的比例图，乘到 VGGT 深度上。没有足够雷达点时返回 None。"""
    H, W = depth.shape
    _, u, v, z = visible(points, T, K, W, H, cell=6, slack=.12)
    if len(z) < 24:
        return None
    d = depth[v.astype(int), u.astype(int)]
    ok = d > 1e-5
    if ok.sum() < 24:
        return None
    u, v, z, d = u[ok], v[ok], z[ok], d[ok]
    ratio = np.log(z / d)
    base = np.median(ratio)
    ratio = ratio - base
    low, high = np.log(np.maximum(np.percentile(depth, [1, 99]), 1e-5))
    high = max(high, low + .1)

    def weights(u, v, d):
        spots = (np.clip(v / H * (shape[0] - 1), 0, shape[0] - 1.001), np.clip(u / W * (shape[1] - 1), 0, shape[1] - 1.001),
                 np.clip((np.log(d) - low) / (high - low) * (bins - 1), 0, bins - 1.001))
        cell = [np.floor(s).astype(int) for s in spots]
        part = [s - c for s, c in zip(spots, cell)]
        for a, b, c in np.ndindex(2, 2, 2):
            share = np.prod([p if s else 1 - p for s, p in zip((a, b, c), part)], axis=0)
            yield ((cell[0] + a) * shape[1] + cell[1] + b) * bins + cell[2] + c, share

    m = shape[0] * shape[1] * bins
    cols, share = zip(*weights(u, v, d))
    A = coo_matrix((np.concatenate(share), (np.tile(np.arange(len(d)), 8), np.concatenate(cols))), (len(d), m)).tocsr()
    grid, rules = np.arange(m).reshape(*shape, bins), []
    for axis, weight in enumerate((1., 1., .6)):                        # 相邻格子的比例应当接近
        a, b = np.delete(grid, -1, axis).ravel(), np.delete(grid, 0, axis).ravel()
        rules.append((a, b, np.full(len(a), weight)))
    a, b, weight = (np.concatenate(r) for r in zip(*rules))
    row = np.arange(len(a))
    D = coo_matrix((np.r_[weight, -weight], (np.r_[row, row], np.r_[a, b])), (len(a), m)).tocsr()
    calm = smooth * (D.T @ D) + diags(np.full(m, 1e-3))
    s, sigma = np.zeros(m), .08
    for _ in range(6):
        w = 1 / (1 + ((ratio - A @ s) / sigma) ** 2) ** 2               # 对不上的雷达点多半打在别的表面上
        s = cg(A.T @ A.multiply(w[:, None]) + calm, A.T @ (w * ratio), x0=s, rtol=1e-4, maxiter=200)[0]
        sigma = max(.02, sigma * .7)
    v, u = np.mgrid[:H, :W]
    change = sum(share * s[at] for at, share in weights(u.ravel() + .5, v.ravel() + .5, np.maximum(depth.ravel(), 1e-6)))
    return (depth * np.exp(base + change.reshape(H, W))).astype(np.float32)


def facing(center, normal, poses, K, W, H):
    """让每个雷达面片的法向朝着看得见它的一侧，认不出的为 0。薄墙两面只隔十厘米，所以看得见要从严判断。"""
    vote = np.zeros(len(center))
    for T in poses:
        index = visible(center, T, K, W, H, cell=6, slack=.03)[0]
        way = T[:3, 3] - center[index]
        vote[index] += np.sign((way * normal[index]).sum(1)) / np.maximum(np.linalg.norm(way, axis=1), .3)
    near = cKDTree(center).query(center, k=min(32, len(center)), workers=8)[1].reshape(len(center), -1)
    along = (normal[near] * normal[:, None]).sum(-1)
    flat = np.abs(((center[near] - center[:, None]) * normal[:, None]).sum(-1)) < .03
    side = (np.sign(along) * (np.abs(along) > .9) * flat * vote[near]).sum(1)     # 同一平面上的邻居一起表决
    return normal * np.sign(side)[:, None]


def ground(center, normal, rough, floor_z):
    """地面是一整块水平面，高度单独量过。紧贴这个高度、周围低处也都是地面的雷达面片，直接按这块平面算。

    雷达斜着扫地面，点又稀又毛，单看一小片常常分不出是平的，反光的地砖在照片之间也印证不了，不这样做地面就全是洞。"""
    low = np.flatnonzero((center[:, 2] < floor_z + .25) & (center[:, 2] > floor_z - .1))
    flat = np.abs(center[low, 2] - floor_z) < .04
    if flat.sum() < 50:
        return center, normal, rough
    tree = cKDTree(center[low, :2])
    share = np.array([flat[near].mean() for near in tree.query_ball_point(center[low, :2], .15, workers=8)])   # 墙脚和桌腿边上不算
    on = low[flat & (share > .7)]
    center, normal, rough = center.copy(), normal.copy(), rough.copy()
    center[on, 2], normal[on], rough[on] = floor_z, (0., 0., 1.), .004
    return center, normal, rough


def agree(depth, T, K, points, rows=8, cols=14, slack=.045):
    """校准后仍和雷达对不上的区域不可信，多见于贴着空白墙拍的照片。返回 [H,W] 的 0 至 1。"""
    H, W = depth.shape
    _, u, v, z = visible(points, T, K, W, H, cell=6, slack=.12)
    d = depth[v.astype(int), u.astype(int)]
    ok = d > 1e-5
    off, r, c = np.abs(np.log(z[ok] / d[ok])), (v[ok] * rows / H).astype(int), (u[ok] * cols / W).astype(int)
    if len(off) < 24:
        return np.full((H, W), .1, np.float32)                          # 没有雷达可核对，只在没有别的照片时有用
    grid = np.full((rows, cols), np.median(off))
    for a, b in np.ndindex(rows, cols):
        near = off[(np.abs(r - a) <= 1) & (np.abs(c - b) <= 1)]
        if len(near) >= 6:
            grid[a, b] = np.median(near)
    trust = torch.from_numpy(1 / (1 + (grid / slack) ** 2) ** 2)[None, None].float()
    return F.interpolate(trust, (H, W), mode="bilinear", align_corners=False)[0, 0].numpy()


def edges(depth, jump=.04):
    """深度突变处的像素多半落在两个物体之间。"""
    d = depth[None, None]
    top, low = F.max_pool2d(d, 3, 1, 1), -F.max_pool2d(-d, 3, 1, 1)
    step = ((top - low) / d.clamp(min=.1) > jump)[0, 0]
    # 远处的地面是斜着看的，相邻像素也差很多，但平面的深度倒数随像素线性变化，不算突变
    e = 1 / F.pad(d, (1, 1, 1, 1), mode="replicate")[0, 0].clamp(min=.05)
    mid = e[1:-1, 1:-1]
    bend = torch.maximum((e[1:-1, 2:] + e[1:-1, :-2] - 2 * mid).abs(), (e[2:, 1:-1] + e[:-2, 1:-1] - 2 * mid).abs()) / mid
    return step & (F.max_pool2d(bend[None, None], 3, 1, 1)[0, 0] > jump / 2)


def grow(mask, r=1):
    return F.max_pool2d(mask[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0


def crisp(depth, image, reach=4, jump=.03):
    """模型常把物体边缘抹成斜坡。按颜色从两侧可靠的像素里选一侧，恢复清楚的轮廓。image 为 [3,H,W]，0 至 1。"""
    soft = grow(edges(depth, jump))
    v, u = soft.nonzero(as_tuple=True)
    (H, W), out = depth.shape, depth.clone()
    k = torch.arange(-reach, reach + 1, device=depth.device)
    dv, du = (q.reshape(-1) for q in torch.meshgrid(k, k, indexing="ij"))
    for a in range(0, len(v), 40000):
        y, x = v[a:a + 40000], u[a:a + 40000]
        yy, xx = y[:, None] + dv, x[:, None] + du
        ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        yy, xx = yy.clamp(0, H - 1), xx.clamp(0, W - 1)
        gap = ((image[:, yy, xx] - image[:, y, x][:, :, None]) ** 2).sum(0)
        w = torch.exp(-gap / .0072 - (dv ** 2 + du ** 2) / (.72 * reach ** 2)) * ok * ~soft[yy, xx]
        d, order = depth[yy, xx].sort(1)
        c = w.gather(1, order).cumsum(1)
        pick = d.gather(1, (c < c[:, -1:] / 2).sum(1, keepdim=True).clamp(max=d.shape[1] - 1))[:, 0]
        out[y, x] = torch.where(c[:, -1] > 1e-3, pick, 0.)
    return out


def stray(depth, image, reach=4):
    """逐块比对会把前景的深度带到轮廓外几个像素，背景是白墙时各张照片还互相印证，细腿边上就多出一圈墙的颜色。

    从离轮廓远的像素出发，沿颜色变化最小的路走过来，带来的深度比原来的远得多，说明这个像素其实是背景。image 为 [3,H,W]，0 至 1。"""
    H, W = depth.shape
    band = grow(edges(depth), reach)
    core = ~band & (depth > 0)
    path, source = torch.where(core, 0., 1e3), torch.where(core, depth, 0.)

    def shift(x, dy, dx, fill):
        return F.pad(x, (max(dx, 0), max(-dx, 0), max(dy, 0), max(-dy, 0)), value=fill)[..., max(-dy, 0):, max(-dx, 0):][..., :H, :W]
    ways = [(dy, dx, (image - shift(image, dy, dx, 9.)).abs().amax(0) + .01 * math.hypot(dy, dx))
            for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    for _ in range(2 * reach):
        for dy, dx, step in ways:
            other = shift(path, dy, dx, 1e3) + step
            less = other < path
            path, source = torch.where(less, other, path), torch.where(less, shift(source, dy, dx, 0.), source)
    return band & (source > 1.05 * depth + .01)


def weigh(depth, sure, K):
    """每个像素的分量：近的、正对的更可信。"""
    p = stereo.rays(*depth.shape, K, depth.device) * depth[..., None]
    n = F.normalize(torch.cross(p[1:-1, 2:] - p[1:-1, :-2], p[2:, 1:-1] - p[:-2, 1:-1], dim=-1), dim=-1)
    facing = (n * F.normalize(p[1:-1, 1:-1], dim=-1)).sum(-1).abs()
    facing = F.pad(facing[None, None], (1, 1, 1, 1), mode="replicate")[0, 0].clamp(min=.05)
    return facing / depth.clamp(min=.5) ** 2 * sure * ~edges(depth) * (depth > .2) * (depth < FAR)


# 截断距离场 ----------------------------------------------------------------

class Volume:
    def __init__(self, low, high, res, dev):
        self.res, self.dev = res, dev
        self.low = torch.tensor(low, dtype=torch.float32, device=dev)
        self.shape = [int(math.ceil((b - a) / res)) + 1 for a, b in zip(low, high)]
        self.sdf = torch.zeros(self.shape, device=dev)
        self.weight = torch.zeros(self.shape, device=dev)

    def add(self, depth, weight, K, T, near=.03, slope=.012, only=None):
        """叠加一张深度图。weight 为 0 的像素不用。near + slope·深度 是预计的误差，也就是距离场的截断宽度。only 给了就只改这些体素。"""
        if not bool((weight > 0).any()):
            return
        H, W = depth.shape
        T = torch.as_tensor(T, dtype=torch.float32, device=self.dev)
        inv, z = torch.linalg.inv(T), float(depth[weight > 0].max()) + .1
        corner = torch.tensor([[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z] for u in (0, W) for v in (0, H)]
                              + [[0, 0, 0]], dtype=torch.float32, device=self.dev) @ T[:3, :3].T + T[:3, 3]
        a = ((corner.min(0)[0] - self.low) / self.res).floor().long().clamp(min=0).tolist()
        b = [min(p, q) for p, q in zip(((corner.max(0)[0] - self.low) / self.res).ceil().long().add(1).tolist(), self.shape)]
        if any(p >= q for p, q in zip(a, b)):
            return
        x, y, h = (torch.arange(p, q, device=self.dev) * self.res + low for p, q, low in zip(a, b, self.low))
        step = max(1, int(6e6 / (len(y) * len(h))))
        for k in range(0, len(x), step):
            xs = x[k:k + step]
            along = lambda r: (inv[r, 0] * xs)[:, None, None] + (inv[r, 1] * y)[None, :, None] + (inv[r, 2] * h)[None, None] + inv[r, 3]
            depth_at = along(2)
            ok = depth_at > .1
            safe = torch.where(ok, depth_at, 1.)
            u = (along(0) / safe * K[0, 0] + K[0, 2]).floor_().long()
            v = (along(1) / safe * K[1, 1] + K[1, 2]).floor_().long()
            ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
            at = torch.where(ok, v * W + u, 0)
            d, w = depth.view(-1)[at], weight.view(-1)[at]
            band = near + slope * d
            s = (d - depth_at) / band
            w = torch.where(ok & (s > -1), w, 0.)
            w = torch.where(s >= 1, w * .5, w)          # 表面前方的空处减半：足够清掉重影，又不吃掉细腿
            spot = slice(a[0] + k, a[0] + k + len(xs)), slice(a[1], b[1]), slice(a[2], b[2])
            w = w if only is None else w * only[spot]
            old, value = self.weight[spot], self.sdf[spot]
            total = old + w
            value.copy_(torch.where(total > 0, (value * old + s.clamp(max=1.) * w) / total.clamp(min=1e-9), value))
            old.copy_(total)

    def vacant(self, aside=ASIDE, thick=48):
        """还说不准、离已有表面也不近的体素。一片一片地算，省显存。"""
        r, out = max(1, round(aside / self.res)), torch.empty(self.shape, dtype=torch.bool, device=self.dev)
        for a in range(0, self.shape[0], thick):
            low = max(0, a - r)
            weight, sdf = self.weight[low:a + thick + r], self.sdf[low:a + thick + r]
            near = ((weight > LEAST) & (sdf.abs() < .6))[None, None].float()
            for axis in range(3):
                size, pad = [1] * 3, [0] * 3
                size[axis], pad[axis] = 2 * r + 1, r
                near = F.max_pool3d(near, size, 1, pad)
            part = slice(a - low, a - low + thick)
            out[a:a + thick] = (weight[part] <= LEAST) & (near[0, 0, part] == 0)
        return out

    def patch(self, center, normal, reach=.05):
        """照片说不准的地方，用雷达扫到的面补上。normal 已朝向看得见它的一侧。"""
        n = int(math.ceil(reach / self.res))
        offset = torch.cartesian_prod(*[torch.arange(-n, n + 1, device=self.dev)] * 3)
        value, total = torch.zeros(self.sdf.numel(), device=self.dev), torch.zeros(self.sdf.numel(), device=self.dev)
        size = torch.tensor(self.shape, device=self.dev)
        for a in range(0, len(center), 4000):
            c, nn = center[a:a + 4000, None], normal[a:a + 4000, None]
            cell = ((c - self.low) / self.res).round().long() + offset
            d = self.low + cell * self.res - c
            s = (d * nn).sum(-1)
            side = (d * d).sum(-1) - s * s
            ok = (s.abs() < .04) & (side < reach ** 2) & ((cell >= 0) & (cell < size)).all(-1)
            w = torch.exp(-side / (2 * .025 ** 2))[ok]
            at = ((cell[..., 0] * self.shape[1] + cell[..., 1]) * self.shape[2] + cell[..., 2])[ok]
            value.index_add_(0, at, w * s[ok] / .04)
            total.index_add_(0, at, w)
        fill = ((total > .3) & (self.weight.view(-1) < LEAST)).nonzero()[:, 0]
        old = self.weight.view(-1)[fill] / LEAST
        self.sdf.view(-1)[fill] = (self.sdf.view(-1)[fill] * old + value[fill]) / (old + total[fill])
        self.weight.view(-1)[fill] = LEAST * 1.01

    def heal(self, gap):
        """窄于 gap 的小洞按四周的面补平；更大的空缺如实留着，那是真没看到。返回补过的体素。"""
        r = max(1, round(gap / 2 / self.res))

        def spread(x, r):
            for axis in range(3):
                size, pad = [1] * 3, [0] * 3
                size[axis], pad[axis] = 2 * r + 1, r
                x = F.max_pool3d(x, size, 1, pad)
            return x

        known = self.weight > LEAST
        band = (known & (self.sdf.abs() < .6))[None, None].float()
        band = band.half() if band.is_cuda else band
        want = 1 - spread(1 - spread(band, r), r)
        near = spread(want, 2)[0, 0] > 0
        for axis in range(3):
            near.transpose(0, axis)[[0, -1]] = False
        at, want = (near & ~known).view(-1).nonzero()[:, 0], ((want[0, 0] > 0) & near & ~known).view(-1)
        sdf, weight, have = self.sdf.view(-1), self.weight.view(-1), self.weight.view(-1) > 0
        first, own = sdf[at].clone(), (weight[at] / LEAST).clamp(max=1)
        steps = [sign * step for step in (self.shape[1] * self.shape[2], self.shape[2], 1) for sign in (1, -1)]
        for _ in range(4 * r):
            total, count = torch.zeros_like(first), torch.zeros_like(first)
            for step in steps:
                j = at + step
                total += sdf[j] * have[j]
                count += have[j]
            fresh = count > 0
            sdf[at] = torch.where(fresh, own * first + (1 - own) * total / count.clamp(min=1), sdf[at])
            have[at] = have[at] | fresh
        want &= have
        weight[want] = LEAST * 1.01
        return want.view(self.shape)

    def sample(self, field, p):
        g = (p - self.low) / self.res / (torch.tensor(self.shape, device=self.dev) - 1) * 2 - 1
        return F.grid_sample(field[None, None], g[None, None, None].flip(-1), align_corners=True).view(-1)

    def normals(self, p):
        step = torch.eye(3, device=self.dev) * self.res
        return F.normalize(torch.stack([self.sample(self.sdf, p + d) - self.sample(self.sdf, p - d) for d in step], 1), dim=1)

    def blanks(self):
        """每个体素离最近的表面至少还有几格，投射光线时据此跳过空处。"""
        band = ((self.weight > LEAST) & (self.sdf < .98))[None, None].half()
        skip, reach = torch.zeros(self.shape, dtype=torch.uint8, device=self.dev), 0
        for r in (1, 1, 2, 4, 8):
            for axis in range(3):
                size, pad = [1] * 3, [0] * 3
                size[axis], pad[axis] = 2 * r + 1, r
                band = F.max_pool3d(band if band.is_cuda else band.float(), size, 1, pad)
            reach += r
            skip[band[0, 0] == 0] = reach
        return skip

    def cast(self, K, poses, H, W, far=FAR, batch=12):
        """各相机处沿光线找表面，返回 [N,H,W] 光轴深度，没有命中为 0。"""
        skip, (nx, ny, nz), out = self.blanks().view(-1), self.shape, []
        size, local = torch.tensor(self.shape, device=self.dev), stereo.rays(H, W, K, self.dev).view(-1, 3)
        for a in range(0, len(poses), batch):
            T = torch.as_tensor(np.stack(poses[a:a + batch]), dtype=torch.float32, device=self.dev)
            ray = (local[None] @ T[:, :3, :3].transpose(1, 2)).reshape(-1, 3)
            eye = T[:, None, :3, 3].expand(-1, H * W, 3).reshape(-1, 3)
            pace, live = self.res / ray.norm(dim=1), torch.arange(len(ray), device=self.dev)
            hit, depth = torch.zeros(len(ray), device=self.dev), torch.full((len(ray),), .15, device=self.dev)
            before, over = torch.zeros_like(depth), torch.zeros(len(ray), dtype=torch.bool, device=self.dev)
            for turn in range(600):
                p = eye + ray * depth[:, None]
                cell = ((p - self.low) / self.res).round().long()
                x, y, z = (cell[:, k].clamp(0, n - 1) for k, n in enumerate((nx, ny, nz)))
                free = torch.where(((cell >= 0) & (cell < size)).all(1), skip[(x * ny + y) * nz + z].float(), 2.)
                near = free < 1
                j = near.nonzero()[:, 0]
                s, w = torch.zeros_like(depth), torch.zeros_like(depth)
                s[j], w[j] = self.sample(self.sdf, p[j]), self.sample(self.weight, p[j])
                valid = near & (w > LEAST)
                cross = valid & (before > 0) & (s <= 0) & ~over
                hit[live] = torch.where(cross, depth - .8 * pace * (s / (s - before).clamp(max=-1e-9)).clamp(0, 1), hit[live])
                over = over | cross | (depth > far)
                before = torch.where(valid, s.clamp(min=0), 0.)
                depth = depth + pace * torch.where(near, .8, free)
                if turn % 6 == 5:
                    keep = ~over
                    live, depth, before, ray, eye, pace, over = (q[keep] for q in (live, depth, before, ray, eye, pace, over))
                    if not len(live):
                        break
            out.append(hit.view(-1, H, W))
        return torch.cat(out)

    def surface(self):
        """表面网：每个跨过表面的体素一个顶点，每条跨过表面的棱一个四边形。"""
        s, ok = self.sdf, self.weight > LEAST
        inside = s < 0
        corners = list(np.ndindex(2, 2, 2))
        cut = lambda a, c: a[tuple(slice(i, n - 1 + i) for i, n in zip(c, self.shape))]
        full, some, every = torch.ones_like(cut(ok, (0, 0, 0))), torch.zeros_like(cut(ok, (0, 0, 0))), torch.ones_like(cut(ok, (0, 0, 0)))
        for c in corners:
            full &= cut(ok, c)
            some |= cut(inside, c)
            every &= cut(inside, c)
        cells = (full & some & ~every).nonzero()
        index = torch.full([n - 1 for n in self.shape], -1, dtype=torch.int32, device=self.dev)
        index[tuple(cells.T)] = torch.arange(len(cells), dtype=torch.int32, device=self.dev)
        value = torch.stack([s[tuple((cells + torch.tensor(c, device=self.dev)).T)] for c in corners], 1)
        spot = torch.tensor(corners, dtype=torch.float32, device=self.dev)
        total, count = torch.zeros(len(cells), 3, device=self.dev), torch.zeros(len(cells), 1, device=self.dev)
        for a in range(8):
            for b in range(a + 1, 8):
                if int((spot[a] != spot[b]).sum()) == 1:
                    p, q = value[:, a], value[:, b]
                    m = ((p < 0) != (q < 0))[:, None]
                    t = (p / torch.where(m[:, 0], p - q, 1.))[:, None]
                    total += torch.where(m, spot[a] + t * (spot[b] - spot[a]), 0.)
                    count += m
        vertices, quads = self.low + (cells + total / count) * self.res, []
        for axis in range(3):
            first, second = [k for k in range(3) if k != axis]
            here = [slice(1, n - 1) for n in self.shape]
            here[axis] = slice(0, self.shape[axis] - 1)
            there = list(here)
            there[axis] = slice(1, self.shape[axis])
            here, there = tuple(here), tuple(there)
            edge = ((inside[here] != inside[there]) & ok[here] & ok[there]).nonzero()
            flip = inside[here][tuple(edge.T)] ^ (axis == 1)
            edge = edge + torch.tensor([p.start for p in here], device=self.dev)
            # 按层、行、列排好，相邻的四边形在纹理里也相邻
            order = torch.argsort((edge[:, axis] * self.shape[second] + edge[:, second]) * self.shape[first] + edge[:, first])
            ring = []
            for da, db in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
                p = edge[order].clone()
                p[:, first] += da
                p[:, second] += db
                ring.append(index[tuple(p.T)].long())
            quad, flip = torch.stack(ring, 1), flip[order]
            good = (quad >= 0).all(1)
            quads.append(torch.where(flip[good, None], quad[good], quad[good].flip(1)))
        return vertices, torch.cat(quads)


def flush(volume, vertices, quads, made):
    """补出来的面要和四周看到的面在同一平面上。把桌沿和背后的墙连起来的那种去掉。"""
    center = vertices[quads].mean(1)
    made = volume.sample(made.float(), center) > .01
    if not bool(made.any()):
        return quads
    normal = volume.normals(center).cpu().numpy()
    new, seen, p = made.nonzero()[:, 0].cpu().numpy(), (~made).nonzero()[:, 0].cpu().numpy(), center.cpu().numpy()
    seen = seen[np.unique((p[seen] / .025).round().astype(int), axis=0, return_index=True)[1]]
    if len(seen) < 3:
        return quads[~made]
    at = seen[cKDTree(p[seen]).query(p[new], k=min(16, len(seen)), workers=8)[1]]
    level = np.abs(((p[new][:, None] - p[at]) * normal[at]).sum(-1)) < .015
    along = (normal[new][:, None] * normal[at]).sum(-1) > .8
    keep = ~made
    keep[torch.from_numpy(new[(level & along).mean(1) >= .6]).to(keep.device)] = True
    return quads[keep]


def tidy(vertices, quads, res, area=.012):
    """去掉悬在空中的小碎片。"""
    q = quads.cpu().numpy()
    n = len(vertices)
    link = coo_matrix((np.ones(len(q) * 3, np.int8), (np.repeat(q[:, 0], 3), q[:, 1:].ravel())), (n, n))
    label = connected_components(link, directed=False)[1][q[:, 0]]
    return quads[torch.from_numpy(np.bincount(label)[label] * res ** 2 > area).to(quads.device)]


# 上色与导出 ----------------------------------------------------------------

def paint(volume, vertices, quads, files, poses, faith, seen, K, k, slant=.1, borrow=12):
    """每个四边形 k×k 个纹理点，从看得见它的照片原图取色，近的、正对的占主导。

    先看各张照片在这一处大致是什么颜色，和多数照片不一样的（位姿或轮廓偏了一点，取到了旁边的东西）几乎不用。
    同一面墙在各张照片里明暗不同（自动曝光、反光），直接拼会一块深一块浅，所以每张照片先乘一张缓慢变化的亮度修正图。
    视线和表面的夹角正弦小于 slant 的不取。没拍到的小块沿表面向外借 borrow 圈颜色。返回颜色 [Q,k²,3] 和各四边形是否有颜色。"""
    dev, (H, W) = volume.dev, seen.shape[1:]
    corner = vertices[quads]
    center = corner.mean(1)
    normal = volume.normals(center)
    s, t = torch.meshgrid(*[torch.linspace(0, 1, k, device=dev)] * 2, indexing="xy")
    s, t = s.reshape(-1), t.reshape(-1)
    share = torch.stack([(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t], 1)
    color, total = torch.zeros(len(quads), k * k, 3, device=dev), torch.zeros(len(quads), k * k, device=dev)

    def place(p, T):
        q = (p - T[:3, 3]) @ T[:3, :3]
        z = q[..., 2]
        safe = z.clamp(min=.05)
        return z, q[..., 0] / safe * K[0, 0] + K[0, 2], q[..., 1] / safe * K[1, 1] + K[1, 2]

    def photos():
        with ThreadPoolExecutor(4) as pool:
            for photo in pool.map(lambda f: np.asarray(Image.open(f).convert("RGB")).copy(), files):
                yield torch.from_numpy(photo).to(dev).permute(2, 0, 1)[None].float()

    def look(i, p, cos, photo):
        """照片 i 在这些点上的颜色、分量和取色位置，看不见的分量为 0。"""
        z, u, v = place(p, torch.as_tensor(poses[i], dtype=torch.float32, device=dev))
        x, y = u.long().clamp(0, W - 1), v.long().clamp(0, H - 1)
        d = seen[i][y, x]
        ok = (z > .15) & (u > .5) & (u < W - .5) & (v > .5) & (v < H - .5) & (d > 0) & ((d - z).abs() < .025 + .015 * z)
        rim = torch.minimum(torch.minimum(u, W - u) / W, torch.minimum(v, H - v) / H).mul(12).clamp(0, 1)
        at = torch.stack([u / W * 2 - 1, v / H * 2 - 1], -1)
        rgb = F.grid_sample(photo, at[None], align_corners=False)[0].permute(1, 2, 0)
        return rgb, ok * (float(faith[i]) * cos * rim * (1 - .97 * outline[i][y, x].float()) / z.clamp(min=.4) ** 2), at

    outline = torch.stack([grow(edges(d, .05), round(W / 259)) for d in seen])      # 轮廓附近容易取到背后物体的颜色
    hits, tone, usual = [], torch.ones(len(files), 3, 9, 16, device=dev), None
    for i, photo in enumerate(photos()):
        way = torch.as_tensor(poses[i][:3, 3], dtype=torch.float32, device=dev) - center
        cos = (way * normal).sum(1) / way.norm(dim=1)
        pick = (cos > slant).nonzero()[:, 0]
        rgb, w, at = look(i, center[pick][:, None], cos[pick, None], F.avg_pool2d(photo, 5, 1, 2, count_include_pad=False))
        on = w[:, 0] > 0
        hits.append([x.cpu() for x in (pick[on].int(), cos[pick[on]].half(), rgb[on, 0].byte(), w[on, 0].half(), at[on, 0].half())])

    def recall(i, odd):
        """各四边形在照片 i 里的颜色，以及它和多数照片的颜色有多一致。"""
        pick, cos, rgb, w, at = [x.to(dev) for x in hits[i]]
        pick, rgb, at = pick.long(), rgb.float(), at.float()
        fixed = rgb * F.grid_sample(tone[i:i + 1], at[None, None], padding_mode="border", align_corners=False)[0, :, 0].T
        alike = 1. if usual is None else 1 / (1 + ((fixed - usual[pick]) / odd).square().sum(1))
        return pick, cos.float(), rgb, fixed, w.float(), at, alike

    for turn in range(8):
        vote, count = torch.zeros(len(quads), 3, device=dev), torch.zeros(len(quads), 1, device=dev)
        odd = ODD * (3 if turn < 5 else 1)                              # 明暗还没修正时放宽一些
        for i in range(len(files)):
            pick, _, rgb, fixed, w, at, alike = recall(i, odd)
            if turn > 2 and len(pick):
                cell = ((at[:, 1] + 1) * 4.5).long().clamp(0, 8) * 16 + ((at[:, 0] + 1) * 8).long().clamp(0, 15)
                v = (w * alike)[:, None]
                want, have = (torch.zeros(144, 3, device=dev).index_add_(0, cell, x * v) for x in (usual[pick], rgb))
                hue, bright = want.sum(0) / have.sum(0).clamp(min=1e-6), want.sum() / have.sum().clamp(min=1e-6)
                want, have, rest = want.sum(1), have.sum(1), have.mean() * .6 + 1e-6        # 取样少的格子跟整张照片走
                local = (want + rest * bright) / (have + rest)          # 色调整张一起修，明暗分格子修
                tone[i] = (hue / bright.clamp(min=1e-6))[:, None, None] * local.view(9, 16)
                tone[i].clamp_(.6, 1.6)
                pick, _, rgb, fixed, w, at, alike = recall(i, odd)
            w = (w * alike)[:, None]
            vote.index_add_(0, pick, fixed * w)
            count.index_add_(0, pick, w)
        usual = vote / count.clamp(min=1e-30)
    del vote, count

    for i, photo in enumerate(photos()):
        pick, cos, *_, alike = recall(i, ODD)
        photo = photo * F.interpolate(tone[i:i + 1], photo.shape[2:], mode="bilinear", align_corners=False)
        for a in range(0, len(pick), 60000):
            j = pick[a:a + 60000]
            rgb, w, _ = look(i, share @ corner[j], (cos * alike)[a:a + 60000, None], photo)
            w = w ** 4
            color[j] += rgb * w[..., None]
            total[j] += w
    has = total > (1e-9 if slant >= .1 else 1e-20)
    mean = (color.sum(1) / total.sum(1).clamp(min=1e-30)[:, None])
    color = torch.where(has[..., None], color / total.clamp(min=1e-30)[..., None], mean[:, None])
    known = has.any(1)
    for _ in range(borrow):
        vote, count = torch.zeros(len(vertices), 3, device=dev), torch.zeros(len(vertices), 1, device=dev)
        for c in range(4):
            vote.index_add_(0, quads[known, c], mean[known])
            count.index_add_(0, quads[known, c], torch.ones(int(known.sum()), 1, device=dev))
        near = count[quads].sum(1)
        new = ~known & (near[:, 0] > 0)
        if not bool(new.any()):
            break
        mean[new] = vote[quads[new]].sum(1) / near[new]
        color[new] = mean[new, None]
        known = known | new
    return color.clamp(0, 255).byte(), known


def sheet(count):
    """纹理怎么排：小块边长和每行几块。边长取 2 的幂，网页才能整齐地缩小；高度不超过 8192，多数显卡都放得下。"""
    for k, width in ((4, ATLAS), (4, 2 * ATLAS), (2, ATLAS), (2, 2 * ATLAS)):
        if count <= (width // k) * (2 * ATLAS // k):
            break
    return k, width // k


def export(out, vertices, quads, color, k, cols):
    """网页用的二进制网格和纹理。顶点按首次出现排序，再存差值，压缩后很小。"""
    q = quads.cpu().numpy()
    used, first, back = np.unique(q, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty(len(used), np.int64)
    rank[order] = np.arange(len(used))
    q = rank[back].reshape(-1, 4).astype(np.int32)
    p = vertices.cpu().numpy()[used[order]]
    low, high = p.min(0), p.max(0)
    step = (high - low) / 65535
    p = np.round((p - low) / np.maximum(step, 1e-9)).astype(np.int32)
    header = MAGIC + np.array([len(p), len(q), k, cols], "<u4").tobytes() + np.array([*low, *step], "<f4").tobytes()
    gap = lambda a: np.diff(a, axis=0, prepend=np.zeros((1, a.shape[1]), a.dtype))
    # 只存对 65536 取余的差值，读取时按 16 位累加即可还原
    body = gap(p).T.astype("<u2").tobytes() + gap(q).T.astype("<i4").tobytes()
    (Path(out) / "mesh.bin.gz").write_bytes(gzip.compress(header + body, 5))
    rows = math.ceil(len(q) / cols)
    photo = torch.zeros(rows * cols, k * k, 3, dtype=torch.uint8, device=color.device)
    photo[:len(color)] = color
    photo = photo.view(rows, cols, k, k, 3).permute(0, 2, 1, 3, 4).reshape(rows * k, cols * k, 3).cpu().numpy()
    Image.fromarray(photo).save(Path(out) / "mesh.webp", quality=94, method=2)


def overhead(out, vertices, quads, color, floor_z, k, res=.02, height=1.8):
    """去掉高处以后的彩色俯视图，给大模型看的标注地图当底图。"""
    s, t = torch.meshgrid(*[torch.linspace(0, 1, k, device=vertices.device)] * 2, indexing="xy")
    s, t = s.reshape(-1), t.reshape(-1)
    share = torch.stack([(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t], 1)
    p, rgb = (share @ vertices[quads]).view(-1, 3), color.view(-1, 3)
    ok = p[:, 2] < floor_z + height
    if not bool(ok.any()):
        return
    p, rgb = p[ok], rgb[ok]
    low, high = p.min(0)[0], p.max(0)[0]
    w, h = (int(v) + 1 for v in ((high - low)[:2] / res).tolist())
    at = ((high[1] - p[:, 1]) / res).long().clamp(0, h - 1) * w + ((p[:, 0] - low[0]) / res).long().clamp(0, w - 1)
    top = torch.full((w * h,), -1e9, device=p.device).scatter_reduce_(0, at, p[:, 2], "amax")
    pick = p[:, 2] >= top[at] - .01
    count = torch.zeros(w * h, 1, device=p.device).index_add_(0, at[pick], torch.ones(int(pick.sum()), 1, device=p.device))
    image = torch.zeros(w * h, 3, device=p.device).index_add_(0, at[pick], rgb[pick].float()) / count.clamp(min=1)
    image = torch.where(count > 0, image, torch.tensor([222., 227., 232.], device=p.device))
    Image.fromarray(image.view(h, w, 3).byte().cpu().numpy()).save(Path(out) / "top.jpg", quality=92)
    (Path(out) / "top.json").write_text(json.dumps(dict(x0=float(low[0]), y0=float(high[1]), res=res)))


def room_for(n, size):
    """显存放得下 n 张多宽的画面来互相印证。每个像素各种中间量合计约 22 字节，另留 1.5 GB 给逐张计算。"""
    free = torch.cuda.mem_get_info()[0] * .92 - 1.5e9
    most = math.sqrt(max(free, 0) / (22 * n) * size[0] / size[1])
    return min(WIDE, size[0], int(most) // 64 * 64)


def sharpen(files, correct, trusted, poses, K, shape, wide, planes, dev, say, check):
    """VGGT 只看 518 像素宽的缩图，轮廓、细腿和位姿都只准到一两厘米。这里换成原图再算一遍。

    先让同一处在各张照片里的明暗对齐，把位姿修正到半个像素以内。再让每个像素在相邻照片里找最吻合的深度，
    至少两张照片印证过的才算数。没有纹理、印证不了的，用附近印证过的像素校准 VGGT 深度，落在雷达平面附近的贴到平面上，
    再看别的照片同不同意来定分量。

    correct(poses) 返回按雷达校准的 VGGT 深度，trusted(depth, poses) 返回它和雷达吻合的程度。shape 是 VGGT 深度的高宽。
    返回各照片的深度、分量、哪些像素只能用来补空缺、哪些像素的深度可以单独拿来用、位姿、各照片可信的程度，以及这组画面的内参。"""
    n, (h, w) = len(files), shape
    gray, small, photos = [], [], []

    def load(file):
        with Image.open(file) as im:
            im = im.convert("RGB")
            tall = round(wide * im.height / im.width)
            return [np.asarray(im.resize(shape, Image.Resampling.LANCZOS)).copy() for shape in ((wide, tall), (w, h))]
    with ThreadPoolExecutor(4) as pool:
        for a, b in pool.map(load, files):
            gray.append(torch.from_numpy(a @ np.float32([.299, .587, .114]) / 255).to(dev))
            photos.append(torch.from_numpy(a))
            small.append(torch.from_numpy(b))
    gray, tint = torch.stack(gray), lambda photo: photo.to(dev).permute(2, 0, 1).float() / 255
    H, W = gray.shape[1:]
    big = K * [[W / w], [H / h], [1]]

    before = np.stack(poses)
    for turn in range(TURNS):
        say("按原图对齐拍摄位姿，第 %d 轮" % (turn + 1), .48 + .02 * turn)
        depth = correct(poses)
        use = torch.stack([~grow(edges(d), 2) for d in depth]) & (trusted(depth, poses) > .3)
        # 深度多给些余地（6%），偏得多的照片才拉得回来。收得太紧，VGGT 深度的误差就会被位姿吸收
        poses = stereo.polish(poses, depth, use, gray, stereo.partners(depth, poses, K, count=12), big, planes, slack=.06,
                              levels=((1, 12),) if turn else ((4, 6), (2, 8), (1, 8)), check=check,
                              generator=torch.Generator(dev).manual_seed(turn))[0]
        torch.cuda.empty_cache()
    change = bundle.log6(np.linalg.inv(before) @ np.stack(poses))       # 对着空白墙的照片可能越对越偏，偏得太多就退回去
    astray = (np.linalg.norm(change[:, :3], axis=1) > np.radians(1.5)) | (np.linalg.norm(change[:, 3:], axis=1) > .06)
    poses = [a if bad else b for a, b, bad in zip(before, poses, astray)]
    depth = correct(poses)
    trust = trusted(depth, poses)
    first = torch.stack([crisp(d, tint(s)) for d, s in zip(depth, small)])
    del depth, small
    mates = stereo.partners(first, poses, K)
    start = lambda i: F.interpolate(first[i][None, None], (H, W), mode="nearest-exact")[0, 0]

    # 逐像素匹配，再看各张照片算出来的是不是同一处
    generator = torch.Generator(dev).manual_seed(0)
    rough, alike = torch.empty_like(gray), torch.zeros_like(gray, dtype=torch.bool)
    for i in range(n):
        rough[i] = start(i)
        if len(mates[i]) > 1:
            rough[i], _, cost = stereo.refine(rough[i], stereo.Matcher(i, mates[i], gray, poses, big), generator=generator)
            alike[i] = cost < .6
            rough[i][stray(rough[i], tint(photos[i]))] = 0
        if i % 5 == 0:
            check()
            say("逐像素核对细节 %d / %d" % (i + 1, n), .54 + .08 * i / n)
    depth, proven = torch.empty_like(rough), alike
    for i in range(n):
        count, depth[i] = stereo.verify(i, mates[i], rough, poses, big)
        proven[i] &= count >= 2
    del rough, alike
    # 印证过的像素太少，或者画面明暗对不上，说明这张照片的位姿没对准
    odd = np.array([stereo.discord(i, mates[i], depth, gray, poses, big) for i in range(n)])
    share = proven.float().mean((1, 2)).cpu().numpy()
    faith = np.clip(share / .08, .05, 1) * np.clip((.55 - odd) / .25, .05, 1)
    del gray
    check()

    walls, flat = stereo.Planes(*planes, dev), torch.zeros_like(proven)
    for i in range(n):
        d, ok = start(i), proven[i]
        ok = ok & (d > 0)
        change = torch.where(ok, (depth[i] / d.clamp(min=1e-3)).log().clamp(-.15, .15), 0.)
        guess, on = walls.snap(d * torch.exp(stereo.spread(change, ok)), poses[i], big)
        flat[i] = on & ~proven[i]
        depth[i] = torch.where(proven[i], depth[i], guess)
    weight, own, refill = torch.zeros_like(depth, dtype=torch.float16), proven | flat, torch.zeros_like(proven)
    for i in range(n):
        count = stereo.verify(i, mates[i], depth, poses, big, pixels=3., ratio=.02)[0]
        second = torch.where(count >= 2, 1., torch.where(count == 1, .3, .04))
        near = grow(edges(depth[i]), 3)
        backed = F.interpolate(trust[i][None, None], (H, W), mode="bilinear")[0, 0]
        part = .25 * backed * second * ~near
        part = torch.where(flat[i], torch.maximum(part, .7 * second.clamp(min=.3)), part)
        good = ~stray(depth[i], tint(photos[i]))
        weight[i] = torch.where(proven[i], 1., part) * float(faith[i]) * good
        own[i] &= good
        refill[i] = (flat[i] | (backed > BACKED)) & ~near & good
        # 纹理少时整张照片的光度评分很低，仍可由雷达和多视图几何独立印证。
        supported = corroborated(backed, count, flat[i]) & ~near & good & ~proven[i]
        weight[i][supported] = weight[i][supported].clamp(min=.6)
        own[i] |= supported
        if float(supported.float().mean()) > .1:
            faith[i] = max(faith[i], .2)               # 允许这张图为它看见的表面取色
    return depth, weight, refill, own, poses, faith, big


def corroborated(trust, count, flat):
    """雷达吻合，另有两帧印证，或落在实测平面且至少另一帧印证。"""
    return ((trust >= .2) & (count >= 2)) | (flat & (count >= 1))


def sensor_pose(sample, initial, base, planes):
    """用同步深度找照片在地图上的位姿。只修正整套镜头的位姿，两镜头之间的安装外参不变。"""
    from scipy.spatial.transform import Rotation
    tree, normal, rough = planes
    if sample is None or len(sample) < 120:
        return initial, None
    p = sample[::max(1, len(sample) // 2500)]

    def constraints(T, gate):
        local = p @ T[:3, :3].T
        world = local + T[:3, 3]
        dist, at = tree.query(world, distance_upper_bound=gate)
        ok = np.isfinite(dist)
        ok[ok] = (rough[at[ok]] < .012) & ((normal[at[ok]] * local[ok]).sum(1) < -.1)
        near = at[ok]
        n = normal[near]
        off = ((world[ok] - tree.data[near]) * n).sum(1)
        return local[ok], n, off

    def score(T):
        off = constraints(T, .085)[2]
        return np.sum(1 / (1 + (off / .016)**2)) / len(p)

    best = max((initial, base), key=score)
    T = best.copy()
    for i in range(10):
        local, n, off = constraints(T, max(.06, .13 - .01 * i))
        if len(off) < max(65, .09 * len(p)):
            break
        w = 1 / (1 + (off / max(.012, .05 * .8**i))**2)
        J = np.c_[np.cross(local, n), n]
        # 单面墙看不出沿墙的移动，只在有证据的方向修正。
        A = (J.T * w) @ J + np.diag([12., 12., 12., 4., 4., 4.])
        step = np.linalg.solve(A, -J.T @ (w * off))
        T[:3, :3] = Rotation.from_rotvec(step[:3]).as_matrix() @ T[:3, :3]
        T[:3, 3] += step[3:]
    if (np.linalg.norm(T[:3, 3] - best[:3, 3]) < .12 and np.trace(T[:3, :3].T @ best[:3, :3]) > 2.985
            and score(T) > score(best)):
        best = T
    off = constraints(best, .085)[2]
    if len(off) < max(65, .09 * len(p)):
        return initial, None
    error = float(np.median(abs(off)))
    return (best if error <= .025 else initial), error


def build(files, raw, sure, base, K, size, lidar, extra, floor_z, out, dev, say=lambda *_: None, check=lambda: None, measured=None):
    """整套融合。raw、sure 为 [N,H,W] 的 VGGT 深度和可信像素；base 是建图位姿；extra 是各帧深度相机的点（可为 None）。

    measured 是已投到各自机头画面的 D435i 光轴深度（米）。返回 (各帧米制深度, 修正后的位姿, 指标)。"""
    dev = "cpu" if str(dev) == "mps" else dev                           # MPS 缺少三维池化和双精度
    n, H, W = raw.shape
    width, height = size
    big = K.copy()
    big[0] *= width / W
    big[1] *= height / H
    lidar = np.asarray(lidar, float)
    center, normal, rough = ground(*bundle.surfels(lidar), floor_z)
    normal, at_surfel = facing(center, normal, base, K, W, H), cKDTree(center).query(lidar, workers=8)[1]
    outward = normal[at_surfel] * (rough[at_surfel] < .012)[:, None]
    measured = list(measured) if measured is not None else [None] * n
    # 相机深度随照片位姿一起修正，不能按最初的 SLAM 位姿固定在地图上。标尺只需抽样，融合用完整深度。
    samples = [None if z is None else backproject(z, K, np.eye(4))[0][::32] for z in measured]

    def cloud(i, T, include_sensor=True):
        """这张照片可能看到的雷达点，不含背对镜头的墙面。"""
        points = lidar[((T[:3, 3] - lidar) * outward).sum(1) >= 0]
        if include_sensor and samples[i] is not None:
            points = np.concatenate([points, apply(T, samples[i])])
        return points if extra[i] is None else np.concatenate([points, extra[i]])

    def correct(poses):
        def one(i):
            d = calibrate(raw[i], poses[i], K, cloud(i, poses[i]))
            if d is not None and measured[i] is not None:
                valid = measured[i] > 0
                d[valid] = measured[i][valid]
            return d
        with ThreadPoolExecutor(8) as pool:
            found = list(pool.map(one, range(n)))
        scale = [np.median(d) / max(np.median(r), 1e-6) for d, r in zip(found, raw) if d is not None]
        if not scale:
            raise ValueError("没有可靠的米制尺度")
        # 看不到雷达点的画面借用其余画面的尺度，分量由后面的多视角融合决定
        return torch.from_numpy(np.stack([r * np.float32(np.median(scale)) if d is None else d for d, r in zip(found, raw)])).to(dev)

    say("用雷达校准每张照片的深度", .40)
    base, poses = list(base), list(base)
    depth, lost, error = correct(poses), np.zeros(n, bool), None
    check()
    say("在照片之间找对应点", .45)
    feats = bundle.features(files)
    planes = cKDTree(center), normal, rough
    for turn, (gate, ratio) in enumerate(((.055, .85), (.025, .9))):
        check()
        say("修正拍摄位姿，第 %d 轮" % (turn + 1), .47 + .06 * turn)
        poses, lost, error = bundle.refine(feats, depth, poses, base, big, width, height, planes, dev, gate, ratio, check)
        depth = correct(poses)
    check()

    sensor_errors = []
    if any(z is not None for z in measured):
        say("用同步深度复核拍摄位姿", .54)
        for i, sample in enumerate(samples):
            check()
            poses[i], residual = sensor_pose(sample, poses[i], base[i], planes)
            if residual is not None:
                if residual > .025:
                    samples[i] = measured[i] = None
                else:
                    sensor_errors.append(residual)
                    lost[i] = False
        depth = correct(poses)

    def trusted(depth, poses):
        """和雷达吻合的程度，VGGT 自己没把握的像素为 0。"""
        with ThreadPoolExecutor(8) as pool:
            # 实测深度能校准尺度，但不能给自己投赞成票。
            found = pool.map(lambda i: agree(depth[i].cpu().numpy(), poses[i], K, cloud(i, poses[i], False)), range(n))
            return torch.from_numpy(np.stack(list(found)) * sure).to(dev)

    wide, sharp = room_for(n, size) if str(dev).startswith("cuda") else 0, None
    if wide >= min(NARROW, width):
        try:
            sharp = sharpen(files, correct, trusted, poses, K, (H, W), wide, planes, dev, say, check)
        except RuntimeError as failure:                                  # 不覆盖前面光束平差的 error
            print("按原图精修没做成，改用缩图：", failure, file=sys.stderr, flush=True)
        torch.cuda.empty_cache()
    fine = sharp is not None
    if fine:
        depth, weight, refill, own, poses, faith, view = sharp
        sharp, lost = None, lost & (faith < .5)
    else:
        view, trust = K, trusted(depth, poses)
        for i, file in enumerate(files):
            with Image.open(file) as im:
                image = torch.from_numpy(np.asarray(im.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)).copy()).to(dev)
            depth[i] = crisp(depth[i], image.permute(2, 0, 1).float() / 255)
        faith = np.where(lost & ~lost.all(), .1, 1.)                    # 没能对齐的照片只用来补缺
        weight, own = trust * torch.as_tensor(faith, dtype=torch.float32, device=dev)[:, None, None], trust >= .2
        if float(own.float().mean()) < .6 or sensor_errors:
            walls = stereo.Planes(*planes, dev)
            mates = stereo.partners(depth, poses, K)
            for i in range(n):
                check()
                d, on = walls.snap(depth[i], poses[i], K)
                count, _ = stereo.verify(i, mates[i], depth, poses, K, pixels=3., ratio=.03)
                ok = corroborated(trust[i], count, on) & ~grow(edges(depth[i]), 2)
                depth[i] = torch.where(ok & on, d, depth[i])
                weight[i][ok] = weight[i][ok].clamp(min=.8 * float(faith[i]))
                own[i] |= ok
    sensor_walls = stereo.Planes(*planes, dev) if sensor_errors else None
    broad = stereo.steady_walls(*planes, dev) if sensor_errors else None
    neighbours = stereo.partners(depth, poses, view, count=4) if sensor_walls else None
    for i, z in enumerate(measured):
        if z is None:
            continue
        sensor = torch.from_numpy(z).to(dev)
        if sensor.shape != depth.shape[1:]:
            sensor = F.interpolate(sensor[None, None], depth.shape[1:], mode="nearest-exact")[0, 0]
        # 深度突变处易受遮挡，不让近处轮廓外溢到背景。没有实测的区域保留 VGGT。
        valid = (sensor > .2) & (sensor < 5.) & ~edges(sensor)
        if sensor_walls is not None:
            if broad is not None:
                # 墙离相机较远，测距有系统偏差时会叠出第二层。只修正与宽墙同向且贴近的表面。
                wall, supported = broad.snap(depth[i], poses[i], view, ease=.022, perp=.042)
                band = F.avg_pool2d(supported[None, None].float(), 11, 1, 5, count_include_pad=False)[0, 0]
                supported &= (band >= .65) & ~edges(depth[i])
                depth[i] = torch.where(supported, wall, depth[i])
            else:
                supported = torch.zeros_like(valid)
            # 远处实测深度的噪声更大。平面附近以激光为主，平面以外的细节由相邻视角复核。
            flat, snapped = sensor_walls.snap(sensor, poses[i], view, ease=.032, perp=.075)
            count, _ = stereo.verify(i, neighbours[i], depth, poses, view, pixels=2., ratio=.016)
            snap = snapped & ((sensor - flat).abs() < .014 + .013 * sensor.square())
            sensor = torch.where(snap & ((sensor - flat).abs() > .006), .10 * sensor + .90 * flat, sensor)
            same = supported & ((depth[i] - sensor).abs() < .009 + .018 * sensor)
            sensor = torch.where(same, .05 * sensor + .95 * depth[i], sensor)
            snap |= same
            weak = valid & ~snap & (count < 1) & (sensor > 1.2)
            weight[i][weak] *= .08
            own[i] &= ~weak
            valid &= ~weak
        depth[i][valid] = sensor[valid]
        weight[i][valid] = .25 if lost[i] and not lost.all() else 1.
        own[i] |= valid
        faith[i] = max(faith[i], .25)
    say("融合成一个表面", .63)
    eyes = np.stack([T[:3, 3] for T in poses])
    low = np.maximum(np.percentile(lidar, .02, axis=0) - .1, eyes.min(0) - FAR)
    high = np.minimum(np.percentile(lidar, 99.98, axis=0) + .1, eyes.max(0) + FAR)
    low[2] = floor_z - .06
    roomy = max(ROOMY / 2, (torch.cuda.mem_get_info()[0] * .9 - 5e8) / BYTES) if fine else ROOMY
    if dev == "cpu":
        roomy = min(roomy, 40e6)              # 小房间可保留两厘米细节，大范围仍限制内存
    res = max(FINE if fine else VOXEL if str(dev).startswith("cuda") else .02, float(np.prod(high - low) / roomy) ** (1 / 3))
    flat = (rough < .012) & normal.any(1)

    def skin(res):
        """融合、补洞、提取网格、上色。返回网格、颜色、各照片处看到的表面深度和纹理排法。"""
        put = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
        volume = Volume(low.tolist(), high.tolist(), res, dev)
        for i in range(n):
            volume.add(depth[i], weigh(depth[i], weight[i].float(), view), view, poses[i], *((.02, .006) if fine else ()))
            if i % 16 == 0:
                check()
        volume.patch(put(center[flat]), put(normal[flat]))              # 只补照片看得见、但深度说不准的面
        if fine:       # 只有一张照片看到、或者位姿没对准的地方，深度和雷达吻合就拿来补空缺。不补就是一个个大洞
            only = volume.vacant()
            for i in range(n):
                volume.add(depth[i], weigh(depth[i], refill[i].float(), view), view, poses[i], only=only)
                if i % 16 == 0:
                    check()
            del only
        made = volume.heal(GAP)
        check()
        say("提取网格", .65)
        vertices, quads = volume.surface()
        quads = tidy(vertices, flush(volume, vertices, quads, made), res)
        del made
        if len(quads) < 500:
            raise ValueError("融合后的表面过少")
        k, cols = sheet(len(quads))
        seen = volume.cast(view, poses, *depth.shape[1:])
        check()
        say("从原图取色", .67)
        # 印证过的位姿够准，斜着看的地面和墙面也能取色
        color, known = paint(volume, vertices, quads, files, poses, faith, seen, view, k, .04, 2 if fine else 8)
        if int(known.sum()) < 500:
            raise ValueError("可见的着色表面过少")
        return vertices, quads[known], color[known], seen, k, cols

    for spare in (2, 1, 0):
        try:
            vertices, quads, color, seen, k, cols = skin(res)
            break
        except torch.cuda.OutOfMemoryError:
            if not spare:
                raise
        torch.cuda.empty_cache()                                        # 显存不够就用大一些的体素
        res *= 1.35
    p = vertices[torch.unique(quads)].cpu().numpy()
    gap = []
    if flat.any():
        far, at = cKDTree(center[flat]).query(p[::7], workers=8)
        gap = np.abs(((p[::7] - center[flat][at]) * normal[flat][at]).sum(1))[far < .06]
    check()
    say("导出三维模型", .70)
    export(out, vertices, quads, color, k, cols)
    overhead(out, vertices, quads, color, floor_z, k)
    change = bundle.log6(np.linalg.inv(np.stack(base)) @ np.stack(poses))
    good = ~lost if not lost.all() else np.ones(n, bool)
    # 网格有倾斜、折角，四边形并不是体素大小的正方形。按与网页一致的对角线实际量面积。
    area = 0.
    for part in quads.split(100000):
        a, b, c, d = vertices[part].unbind(1)
        area += .5 * sum(float(torch.cross(p - a, c - a, dim=1).norm(dim=1).sum()) for p in (b, d))
    stats = dict(residual_m=round(float(np.median(gap)), 4) if len(gap) else None, slam_frames=int(lost.sum()),
                 doubt=round(1 - float(own.float().mean()), 3), wide=depth.shape[2],
                 shift_mm=round(1000 * float(np.median(np.linalg.norm(change[good, 3:], axis=1))), 1),
                 shift_deg=round(float(np.degrees(np.median(np.linalg.norm(change[good, :3], axis=1)))), 2),
                 reproject_px=None if error is None else round(error, 2), voxel_m=round(res, 4), quads=len(quads),
                 area_m2=round(area, 2), mesh=True)
    out_depth = np.zeros((n, H, W), np.float32)
    for i in range(n):                                                  # 不可信的地方改用融合后的表面
        d = torch.where(own[i], depth[i], seen[i])
        d = torch.where(edges(d) | (d > 15.) | (d < .15), 0., d)
        out_depth[i] = F.interpolate(d[None, None], (H, W), mode="nearest-exact")[0, 0].cpu().numpy()
    stats["depth_coverage"] = round(float(np.count_nonzero(out_depth) / out_depth.size), 4)
    stats["rgbd_used"] = sum(z is not None for z in measured)
    if sensor_errors:
        stats["rgbd_lidar_mm"] = round(float(np.median(sensor_errors)) * 1000, 2)
    return out_depth, poses, stats

"""视觉加雷达的光束平差：修正每张照片的拍摄位姿。

照片的记录位姿来自建图轨迹，走动时机身起伏、俯仰不同步，常差两三厘米，叠加后就是残影。
这里让同一个特征点在各张照片里重合，并落在雷达扫到的面上，再用建图位姿把整体拴住。
只在 VGGT 的 Python 环境里运行。
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

MAX_SHIFT, MAX_TURN = .12, np.radians(3)            # 改动超过这个范围，多半是误匹配，退回建图位姿
F64 = torch.float64
cv2.setNumThreads(1)                                # 外面已按照片并行


def solve_pose(A, g):
    """显存紧张时 cuSOLVER 可能连句柄也建不起来。只把 6N 阶位姿方程交给 CPU。"""
    try:
        return torch.linalg.solve(A, g)
    except RuntimeError as exc:
        if not isinstance(exc, torch.cuda.OutOfMemoryError) and "cusolver" not in str(exc).lower():
            raise
    return torch.linalg.solve(A.cpu(), g.cpu()).to(g.device)


def log6(T):
    """位姿差 → (转, 移)。"""
    R = T[..., :3, :3]
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1) / 2
    s = np.linalg.norm(w, axis=-1, keepdims=True)
    angle = np.arctan2(s, (np.trace(R, axis1=-2, axis2=-1)[..., None] - 1) / 2)
    return np.concatenate([w * np.where(s > 1e-9, angle / np.maximum(s, 1e-12), 1), T[..., :3, 3]], -1)


def exp6(d):
    X = torch.zeros(len(d), 4, 4, dtype=d.dtype, device=d.device)
    X[:, 0, 1], X[:, 0, 2], X[:, 1, 2] = -d[:, 2], d[:, 1], -d[:, 0]
    X[:, 1, 0], X[:, 2, 0], X[:, 2, 1] = d[:, 2], -d[:, 1], d[:, 0]
    X[:, :3, 3] = d[:, 3:]
    return torch.linalg.matrix_exp(X)


def lift(x, y, z, K):
    """像素加深度 → 相机系点。"""
    return torch.stack([(x - K[0, 2]) / K[0, 0] * z, (y - K[1, 2]) / K[1, 1] * z, z], -1)


def neighbours(poses, K, width, height, keep):
    """视野重叠最多的其他照片。"""
    T = torch.as_tensor(np.stack(poses), dtype=torch.float32)
    inv = torch.linalg.inv(T)
    grid = torch.cartesian_prod(torch.tensor([.1, .3, .5, .7, .9]) * width, torch.tensor([.2, .5, .8]) * height,
                                torch.tensor([.8, 1.6, 3.]))
    world = torch.einsum("nij,pj->npi", T[:, :3, :3], lift(*grid.T, K).float()) + T[:, None, :3, 3]
    q = torch.einsum("mij,npj->nmpi", inv[:, :3, :3], world) + inv[None, :, None, :3, 3]
    z = q[..., 2].clamp(min=.1)
    u, v = q[..., 0] / z * K[0, 0] + K[0, 2], q[..., 1] / z * K[1, 1] + K[1, 2]
    share = ((q[..., 2] > .1) & (u > 0) & (u < width) & (v > 0) & (v < height)).float().mean(2).fill_diagonal_(0)
    value, index = share.sort(1, descending=True)
    return [[int(j) for a, j in zip(value[i], index[i]) if a > .1][:keep] for i in range(len(poses))]


def surfels(points, k=12, cell=.04):
    """雷达点的局部平面：中心、法向、起伏。"""
    pick = np.unique((points / cell).round().astype(int), axis=0, return_index=True)[1]
    near = points[cKDTree(points).query(points[pick], k=min(k, len(points)), workers=8)[1]].reshape(len(pick), -1, 3)
    center = near.mean(1)
    d = near - center[:, None]
    value, vector = np.linalg.eigh(np.einsum("nki,nkj->nij", d, d) / near.shape[1])
    return center, vector[:, :, 0], np.sqrt(np.maximum(value[:, 0], 0))


def features(files, count=4000):
    def one(file):
        gray = cv2.createCLAHE(3., (12, 8)).apply(cv2.imread(str(file), cv2.IMREAD_GRAYSCALE))
        keys, desc = cv2.SIFT_create(count, contrastThreshold=.008, edgeThreshold=12).detectAndCompute(gray, None)
        if not keys:                         # 正对空白墙时一个特征点都没有
            return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
        at = np.array([k.pt for k in keys], np.float32) + .5
        desc = np.sqrt(desc / np.maximum(desc.sum(1, keepdims=True), 1e-6)).astype(np.float32)
        first = np.unique(at.round(1), axis=0, return_index=True)[1]
        return at[first], desc[first]
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(one, files))


def match(feats, depth, poses, K, width, height, gate, ratio, dev, keep=14, check=lambda: None):
    """按现有位姿和深度预测落点，只在附近找对应，再用对极几何去掉误匹配。"""
    n, (h, w) = len(feats), depth.shape[1:]
    T = torch.as_tensor(np.stack(poses), dtype=torch.float32, device=dev)
    at = [torch.from_numpy(f[0]).to(dev) for f in feats]
    desc = [torch.from_numpy(f[1]).to(dev) for f in feats]
    world = []
    for i in range(n):
        x, y = at[i].T
        z = depth[i][(y * h / height).long().clamp(0, h - 1), (x * w / width).long().clamp(0, w - 1)]
        world.append((lift(x, y, z, K).float() @ T[i, :3, :3].T + T[i, :3, 3], z > .1))

    def similar(i, j):
        q = (world[i][0] - T[j, :3, 3]) @ T[j, :3, :3]
        z = q[:, 2].clamp(min=.05)
        spot = torch.stack([q[:, 0] / z * K[0, 0] + K[0, 2], q[:, 1] / z * K[1, 1] + K[1, 2]], 1).float()
        ok = (torch.cdist(spot, at[j]) < gate * width) & (q[:, 2:] > .1) & world[i][1][:, None]
        return torch.where(ok, desc[i] @ desc[j].T, -1.)

    near = neighbours(poses, K, width, height, keep)
    found = []
    for i, j in sorted({(min(i, j), max(i, j)) for i in range(n) for j in near[i]} | {(i, i + 1) for i in range(n - 1)}):
        check()
        if min(len(at[i]), len(at[j])) < 8:
            continue
        s = torch.maximum(similar(i, j), similar(j, i).T)
        top, best = s.topk(2, 1)
        far = (2 - 2 * top.clamp(max=1)).sqrt()
        ok = (top[:, 0] > .75) & (s.argmax(0)[best[:, 0]] == torch.arange(len(s), device=dev)) & (far[:, 0] < ratio * far[:, 1])
        a = ok.nonzero()[:, 0]
        if len(a) >= 8:
            found.append((i, j, a.cpu().numpy(), best[a, 0].cpu().numpy()))

    def verify(item):
        i, j, a, b = item
        mask = cv2.findEssentialMat(feats[i][0][a].astype(float), feats[j][0][b].astype(float), K,
                                    cv2.USAC_MAGSAC, .999, 2.)[1]
        return (i, j, a[mask.ravel() > 0], b[mask.ravel() > 0]) if mask is not None and mask.sum() >= 8 else None
    with ThreadPoolExecutor(8) as pool:
        return [item for item in pool.map(verify, found) if item]


def tracks(feats, found):
    """两两匹配连成轨迹。同一张照片里连上两个点的轨迹有误，去掉那张里的点。返回 (照片, 路标, 像素)。"""
    start = np.r_[0, np.cumsum([len(f[0]) for f in feats])]
    a = np.concatenate([start[i] + x for i, _, x, _ in found])
    b = np.concatenate([start[j] + y for _, j, _, y in found])
    label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (start[-1],) * 2), directed=False)[1]
    used = np.unique(np.r_[a, b])
    photo, label = np.searchsorted(start, used, side="right") - 1, label[used]
    _, first, count = np.unique(label.astype(np.int64) * len(feats) + photo, return_index=True, return_counts=True)
    pick = first[count == 1]
    used, photo, label = used[pick], photo[pick], label[pick]
    _, label, count = np.unique(label, return_inverse=True, return_counts=True)
    pick = count[label] >= 2
    return photo[pick], np.unique(label[pick], return_inverse=True)[1], np.concatenate([f[0] for f in feats])[used[pick]]


def adjust(poses, base, photo, label, pixel, K, X, lidar, dev, sigma=(np.radians(.6), .03), noise=1.2, turns=25):
    """高斯牛顿加舒尔补。poses 是初值，base 是建图位姿（先验），X 是路标初值。返回位姿和每个观测的重投影误差。"""
    dev = "cpu" if str(dev) == "mps" else dev                          # MPS 没有双精度
    put = lambda a: torch.as_tensor(a, dtype=F64, device=dev)
    T, T0, X, Z = put(np.stack(poses)), put(np.stack(base)), put(X), put(pixel)
    I, L = (torch.as_tensor(a, device=dev).long() for a in (photo, label))
    n, m, eye = len(T), len(X), torch.eye(3, dtype=F64, device=dev)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    trust = put([sigma[0] ** -2] * 3 + [sigma[1] ** -2] * 3)
    order = torch.argsort(L, stable=True)
    Ls, Is = L[order], I[order]
    count = torch.bincount(Ls, minlength=m)
    start = torch.cumsum(count, 0) - count
    zeros = lambda *s: torch.zeros(*s, dtype=F64, device=dev)

    def residual():
        q = ((X[L] - T[I, :3, 3])[:, None] @ T[I, :3, :3])[:, 0]
        z = q[:, 2].clamp(min=.05)
        return q, z, torch.stack([q[:, 0] / z * fx + cx, q[:, 1] / z * fy + cy], 1) - Z

    for turn in range(turns):
        q, z, r = residual()
        cut = max(4., 400 * .5 ** turn)                                 # 先宽后严，逐步压低误匹配
        w = (q[:, 2] > .1) / (1 + (r * r).sum(1) / noise ** 2 / cut) ** 2 / noise ** 2
        o = torch.zeros_like(z)
        Jq = torch.stack([torch.stack([fx / z, o, -fx * q[:, 0] / z ** 2], 1), torch.stack([o, fy / z, -fy * q[:, 1] / z ** 2], 1)], 1)
        cross = torch.stack([torch.stack([o, -q[:, 2], q[:, 1]], 1), torch.stack([q[:, 2], o, -q[:, 0]], 1),
                             torch.stack([-q[:, 1], q[:, 0], o], 1)], 1)
        Jp, Jx = Jq @ torch.cat([cross, -eye.expand_as(cross)], 2), Jq @ T[I, :3, :3].transpose(1, 2)
        W, wr = w[:, None, None], (r * w[:, None])[..., None]
        off = put(log6((torch.linalg.inv(T0) @ T).cpu().numpy()))
        Hp = zeros(n, 6, 6).index_add_(0, I, Jp.transpose(1, 2) @ (Jp * W)) + torch.diag(trust)
        gp = zeros(n, 6).index_add_(0, I, (Jp.transpose(1, 2) @ wr)[..., 0]) + off * trust
        Hx = zeros(m, 3, 3).index_add_(0, L, Jx.transpose(1, 2) @ (Jx * W)) + eye
        gx = zeros(m, 3).index_add_(0, L, (Jx.transpose(1, 2) @ wr)[..., 0])
        if lidar is not None:
            tree, normal, rough = lidar
            far, at = tree.query(X.cpu().numpy(), distance_upper_bound=max(.05, .2 * .8 ** turn), workers=8)
            ok = np.isfinite(far)
            ok[ok] = rough[at[ok]] < .012
            pick, nn = torch.as_tensor(np.flatnonzero(ok), device=dev), put(normal[at[ok]])
            e = ((X[pick] - put(tree.data[at[ok]])) * nn).sum(1)
            wl = 1 / (1 + (e / .03) ** 2) ** 2 / .015 ** 2
            Hx.index_add_(0, pick, nn[:, :, None] * nn[:, None] * wl[:, None, None])
            gx.index_add_(0, pick, nn * (e * wl)[:, None])
        V = torch.linalg.inv(Hx)
        E = (Jp.transpose(1, 2) @ (Jx * W))[order]
        EV = E @ V[Ls]
        A = zeros(n * n, 6, 6).index_add_(0, torch.arange(n, device=dev) * (n + 1), Hp)
        for s in range(int(count.max())):                               # 同一路标的观测两两相乘
            a = (count[Ls] > s).nonzero()[:, 0]
            b = start[Ls[a]] + s
            A.index_add_(0, Is[a] * n + Is[b], -EV[a] @ E[b].transpose(1, 2))
        A = A.view(n, n, 6, 6).permute(0, 2, 1, 3).reshape(6 * n, 6 * n)
        g = gp.index_add(0, Is, -(EV @ gx[Ls][..., None])[..., 0]).view(-1)
        dp = -solve_pose(A + torch.diag(1e-3 * A.diagonal()), g).view(n, 6)
        dx = -(V @ gx.index_add(0, Ls, (E.transpose(1, 2) @ dp[Is][..., None])[..., 0])[..., None])[..., 0]
        size = dx.norm(dim=1, keepdim=True).clamp(min=1e-9)
        T, X = T @ exp6(dp), X + dx * size.clamp(max=.5) / size
        if turn > 9 and float(dp.abs().max()) < 1e-5:
            break
    return T.cpu().numpy(), residual()[2].norm(dim=1).cpu().numpy()


def refine(feats, depth, poses, base, K, width, height, lidar, dev, gate, ratio, check=lambda: None):
    """一轮匹配加平差。返回修正后的位姿、仍用建图位姿的照片，以及重投影误差（像素）。"""
    base, n = np.stack(base), len(base)
    found = match(feats, depth, poses, K, width, height, gate, ratio, dev, check=check)
    if not found:
        return list(base), np.ones(n, bool), None
    photo, label, pixel = tracks(feats, found)
    if not len(label):
        return list(base), np.ones(n, bool), None
    T, (h, w) = np.stack(poses), depth.shape[1:]
    z = depth.cpu().numpy()[photo, np.clip((pixel[:, 1] * h / height).astype(int), 0, h - 1),
                            np.clip((pixel[:, 0] * w / width).astype(int), 0, w - 1)]
    local = np.stack([(pixel[:, 0] - K[0, 2]) / K[0, 0] * z, (pixel[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)
    world = (T[photo, :3, :3] @ local[..., None])[..., 0] + T[photo, :3, 3]
    weight = (z > .1) / np.maximum(z, .3) ** 2                          # 路标初值：各照片深度的加权平均
    m = label.max() + 1
    total = np.bincount(label, weight, m)
    X = np.stack([np.bincount(label, world[:, k] * weight, m) for k in range(3)], 1) / np.maximum(total, 1e-9)[:, None]
    keep = total[label] > 0
    if not keep.any():
        return list(base), np.ones(n, bool), None
    T, error = adjust(poses, base, photo[keep], np.cumsum(total > 0)[label[keep]] - 1, pixel[keep], K, X[total > 0], lidar, dev)
    change = log6(np.linalg.inv(base) @ T)
    lost = ((np.linalg.norm(change[:, :3], axis=1) > MAX_TURN) | (np.linalg.norm(change[:, 3:], axis=1) > MAX_SHIFT)
            | (np.bincount(photo[keep], error < 4, n) < 12))
    T[lost] = base[lost]
    return list(T), lost, float(np.median(error))

"""按独立机位、测距与多帧轮廓核实标点。运行时不需要模型或仿真场景。"""
import math
from collections import defaultdict

import numpy as np

from .floor import FREE, WALL
from .geometry import Camera
from .recon import related
from .target import ID, category, labels


def alike(a, b):
    x, y = category(a["label"]), category(b["label"])
    return related(x, y)


def distinct(views, step=.06):
    origins = []
    for p in sorted(views, key=tuple):
        if all(math.dist(p, q) >= step for q in origins):
            origins.append(p)
    return len(origins)


def geometry(scene):
    camera = Camera(scene.data["geometry"])
    frames = {}
    for f in scene.frames:
        w, h = f["w"], f["h"]
        K = camera.intrinsics(w, h) / np.array([[w], [h], [1.]])
        p = camera.in_map(f, scene.floor.floor_z)
        frames[f["image"]] = p[:3, 3], K @ p[:3, :3].T
    return frames


def xyz(row):
    return np.array([row[k] for k in "xyz"])


def outline(center, boxes, frames):
    """由框角宽和光轴深度估计物体尺度。dx、dy 是投影距框中心的偏移占比。"""
    sizes = []
    for k, (a, b, c, d) in boxes.items():
        origin, proj = frames[k]
        u, v, w = proj @ (center-origin)
        if w > .1 and c > a and d > b:
            sizes.append(((c-a)*w/np.linalg.norm(proj[0]-.5*proj[2]),
                          (d-b)*w/np.linalg.norm(proj[1]-.5*proj[2]),
                          abs((u/w-a)/(c-a)-.5), abs((v/w-b)/(d-b)-.5)))
    if not sizes:
        return dict(width=0., height=0., dx=1., dy=1.)
    return dict(zip(("width", "height", "dx", "dy"), np.round(np.median(sizes, axis=0), 3).tolist()))


def support(o, frames, points, conflict):
    center = xyz(o)
    evidence = {e["image"]: e for e in o.get("evidence", ()) if e["image"] in frames}
    boxes = {k: e["box"] for k, e in evidence.items()}
    positions = distinct(frames[k][0] for k in boxes)
    measured = sum(e.get("samples", 0) >= (6 if e.get("source") == "lidar" else 20)
                   for e in evidence.values())
    n = len(boxes)
    q = dict(positions=positions, measured=measured, votes=0, frames=n, **outline(center, boxes, frames))
    scores = [v["confidence"] for v in evidence.values() if "confidence" in v]
    if scores:
        q["confidence"] = round(float(np.median(scores)), 3)
    q["clear"] = sum(1 for a, b, c, d in boxes.values() if min(a, b, 1-c, 1-d) > .005)
    q["dense"] = sum(e.get("source") == "rgbd" and e.get("samples", 0) >= 100 for e in evidence.values())
    if positions < 2 or measured < 2 or not len(points):
        return q
    # 前景遮住下半截时，中心测距可能在各帧都很一致，仍要用框的上半部独立核对。
    wide = q["width"] >= .65
    tall = q["height"] > .7 and q["width"] < .7*q["height"]
    occluded = conflict or tall and q["clear"]*2 < n
    radius = 1.25 if wide or occluded else .55
    local = points[np.all(np.abs(points-center) < [radius, radius, .68], axis=1)]
    if not len(local):
        return q
    target = .24 if occluded else .35
    votes = np.zeros(len(local), np.int32)
    cost = np.zeros(len(local))
    for k, (a, b, c, d) in boxes.items():
        origin, proj = frames[k]
        x, y, z = ((local-origin) @ proj.T).T
        depth = np.maximum(.01, z)
        u = (x/depth-a)/max(c-a, .001)
        v = (y/depth-b)/max(d-b, .001)
        ok = (z > .1) & (abs(u-.5) < .29) & (abs(v-target) < .22)
        votes += ok
        cost += ok * (abs(u-.5) + abs(v-target))
    best = q["votes"] = int(votes.max())
    if best < max(2, .45*n):
        return q
    idx = np.flatnonzero(votes >= max(2, .86*best))
    pts = local[idx]
    residual = cost[idx]/votes[idx]
    penalty = .015 if occluded else .24
    rank = residual + penalty*np.linalg.norm(pts-center, axis=1) - votes[idx]/n
    anchor = pts[rank.argmin()]
    near = pts[np.linalg.norm(pts-anchor, axis=1) <= (.32 if wide else .18)]
    if len(near) < 3:
        return q
    hit = np.median(near, axis=0)
    delta = np.linalg.norm(hit-center)
    spread = o.get("spread_m", 0.)
    # 投影本来就落在核心区时，不因上沿比中心高一点而把标点推到另一侧。
    if (not wide and delta < .35 and spread < .25 and o.get("certain")
            and q["dx"] < .20 and q["dy"] < .20):
        return q
    if delta < .12 or delta >= radius:
        return q
    if not occluded and o.get("certain") and spread < .12 and q["dx"] < .35:
        return q
    if delta > .35 and not wide and not (occluded and n >= 6 and best >= .6*n):
        return q
    if wide or occluded or hit[2] > center[2] or spread >= .25:
        o.update(zip("xyz", np.round(hit.astype(float), 4).tolist()))
        q.update(outline(hit, boxes, frames), correction_m=round(float(delta), 3))
    return q


def surface_center(center, boxes, frames, points, floor_z):
    """大物体被前沿分割时，找穿过多帧框的水平面，取实测面内的中心。"""
    local = points[np.all(np.abs(points-center) < [1., 1., .45], axis=1)
                   & (points[:, 2] > floor_z+.18)]
    votes = np.zeros(len(local), int)
    for k, (a, b, c, d) in boxes.items():
        origin, proj = frames[k]
        x, y, z = ((local-origin) @ proj.T).T
        u, v = x/np.maximum(.1, z), y/np.maximum(.1, z)
        votes += (z > .1) & (abs(u-(a+c)/2) < .4*(c-a)) & (abs(v-(b+d)/2) < .4*(d-b))
    pts = local[votes >= max(3, .5*len(boxes))]
    if len(pts) < 25:
        return
    levels, counts = np.unique(np.round(pts[:,2]/.04), return_counts=True)
    if counts.max() < max(20, .2*len(pts)):
        return
    layer = pts[abs(pts[:,2]-levels[counts.argmax()]*.04) < .04]
    # 沿墙的一条线不构成水平支撑面。中位数落在空洞时也不作替换。
    if np.linalg.eigvalsh(np.cov(layer[:,:2].T))[0] < .10**2:
        return
    hit = np.median(layer, axis=0)
    if np.min(np.linalg.norm(layer-hit, axis=1)) < .10:
        return hit


def foreground(center, boxes, frames, points):
    """小框落在平整的竖直背景上时，核对前方是否另有独立的悬空点簇。"""
    near = points[np.linalg.norm(points-center, axis=1) < .24]
    if len(near) < 20:
        return
    eig, axes = np.linalg.eigh(np.cov(near.T))
    normal = axes[:, 0]
    if eig[0] > .025**2 or abs(normal[2]) > .4 or abs(normal @ (near.mean(0)-center)) > .09:
        return
    local = points[np.all(np.abs(points-center) < [.85, .85, .28], axis=1)]
    votes = np.zeros(len(local), int)
    for k, (a, b, c, d) in boxes.items():
        origin, proj = frames[k]
        x, y, z = ((local-origin) @ proj.T).T
        u, v = x/np.maximum(.1, z), y/np.maximum(.1, z)
        votes += ((z > .1) & (z < proj[2] @ (center-origin)-.2)
                  & (abs(u-(a+c)/2) < .5*(c-a)+.015) & (abs(v-(b+d)/2) < .5*(d-b)+.015))
    pts = local[votes >= max(2, .65*len(boxes))]
    if len(pts) < 3:
        return
    core = pts[np.linalg.norm(pts-np.median(pts, axis=0), axis=1) < .13]
    if len(core) >= max(3, .6*len(pts)):
        return np.median(core, axis=0)


def projection(points, boxes, frames):
    """在原始识别框上检验同一三维点。留相机配准误差，不要求点在框中心。"""
    centers = np.atleast_2d(points)
    errors = []
    for k, (a, b, c, d) in boxes.items():
        origin, proj = frames[k]
        x, y, z = ((centers-origin) @ proj.T).T
        u, v = x/np.maximum(.1, z), y/np.maximum(.1, z)
        dx = abs(u-(a+c)/2)/(.5*(c-a)+.015)
        dy = abs(v-(b+d)/2)/(.5*(d-b)+.015)
        errors.append(np.where(z > .1, np.maximum(dx, dy), np.inf))
    return np.column_stack(errors) if errors else np.empty((len(centers), 0))


def unsupported_in_aisle(center, floor, points):
    """标点落在可通行位置，雷达在附近有数据，但这个高度没有对应表面。"""
    if not len(points) or center[2] >= floor.floor_z + 1. or floor.value(*center[:2]) != FREE:
        return False
    nearest = np.min(np.sum((points-center)**2, axis=1))
    return bool(.12**2 < nearest < .5**2)


def blocked_views(raw, hit, boxes, frames, points):
    """只否决被多机位前景遮住的后移。重复雷达点和原地连拍不能增加票数。"""
    blocked = []
    for key, inside in zip(boxes, projection(hit, boxes, frames)[0] <= 1):
        if not inside:
            continue
        origin = frames[key][0]
        ray = hit - origin
        depth = np.linalg.norm(ray)
        if depth <= np.linalg.norm(raw - origin) + .25:
            continue
        ray /= depth
        delta = points - origin
        along = delta @ ray
        front = (along > .20) & (along < depth - .25)
        # 七厘米视线管，目标表面附近的厚度不算遮挡。
        near = np.sum(delta * delta, axis=1) - along**2 < .07**2
        cells = np.floor(points[front & near] / .025)
        if len(np.unique(cells, axis=0)) >= 6:
            blocked.append(origin)
    return distinct(blocked)


def reconcile(o, frames, points, observations, floor):
    """用原始框复查候选深度。保留小目标的一致测距，大表面可取观测到的支撑面。"""
    q, raw = o["quality"], o["_raw"]
    boxes = {e["image"]: e["box"] for e in o["evidence"] if e["image"] in frames}
    choices = [raw, xyz(o)]
    if len(points) and q["positions"] >= 2:
        hit = None
        if q["width"] > .70 and q["height"] > .6 and o.get("spread_m", 0.) > .35:
            hit = surface_center(xyz(o), boxes, frames, points, floor.floor_z)
        elif max(q["width"], q["height"]) < .5 and not observations:
            hit = foreground(xyz(o), boxes, frames, points)
        if hit is not None:
            choices.append(hit)
    # 旧图有的只剩各框和几何中心。新索引还可用各帧相机点重选被遮挡的深度层。
    candidates = np.array(choices + observations)
    err = projection(candidates, boxes, frames)
    counts = (err <= 1).sum(axis=1)
    best = len(choices)-1
    if counts[best] < counts[0] and (q["height"] < .6 or counts[best]*2 < len(boxes)):
        best = 0
    if observations and counts[best]*2 < len(boxes):
        loss = np.minimum(err, 1.).mean(axis=1) if boxes else np.ones(len(candidates))
        best = int(np.argmin(loss-counts))
    hit = candidates[best]
    q["inliers"] = int(counts[best])
    # 合成深度落入通道时，用相机实测点附近的雷达表面核对。只修已有多机位
    # 支持的定位，且新点必须投回全部框。多个互相分离的表面不能据此选一个。
    if (observations and max(2, len(boxes)/2) <= counts[best] < len(boxes)
            and unsupported_in_aisle(hit, floor, points)):
        near = np.zeros(len(points), bool)
        for p in observations:
            near |= np.sum((points-p)**2, axis=1) <= .12**2
        local = points[near]
        joint = local[(projection(local, boxes, frames) <= 1).all(axis=1)]
        if len(joint) >= 3:
            distance = np.linalg.norm(joint-np.median(joint, axis=0), axis=1)
            if distance.max() <= .12:
                hit = joint[distance.argmin()].astype(float)
                q["inliers"] = len(boxes)
    # 只有雷达投影且从未拍全时，框中心容易吸附到背墙。不能拿累积点云
    # 否决同帧 RGB-D 测距，也不能推翻完整轮廓给出的深度。
    if (len(points) and q.get("measured", 0) >= 2 and q["width"] >= .65 and not q["clear"]
            and all(e.get("source") == "lidar" for e in o["evidence"])
            and math.dist(hit, raw) > .35 and counts[0] >= max(2, len(boxes)/2)):
        blocked = blocked_views(raw, hit, boxes, frames, points)
        if blocked >= 2 and blocked*2 > q["positions"]:
            hit = raw
            q.update(background_views=blocked, inliers=int(counts[0]))
    q.pop("correction_m", None)
    if math.dist(hit, raw) > .001:
        q["correction_m"] = round(math.dist(hit, raw), 3)
    o.update(zip("xyz", np.round(hit, 4).tolist()))
    q.update(outline(hit, boxes, frames))


def visibility(rows, packets, frames, points, floor, check, depth_hits=()):
    """仅在同等或更好的可见条件下计漏检。未识别的帧、画外和被挡位置均不投反对票。"""
    valid = [o for o in packets if not ID.fullmatch(o["label"].strip())]
    active = {e["image"] for o in valid for e in o.get("evidence", ())}
    keys = [k for k in frames if k in active]
    if not keys or not len(points):
        return
    cameras = np.array([frames[k][0] for k in keys])
    proj = np.array([frames[k][1] for k in keys])
    idx = {k:i for i,k in enumerate(keys)}
    # 网布等薄物体的雷达点可能不连续。用同一帧实际测到的近点补查视线，不用整个框当遮挡。
    samples = [(idx[k], p-frames[k][0]) for k, p in depth_hits if k in idx]
    if samples:
        shots, offsets = map(np.asarray, zip(*samples))
    # 雷达体素用于遮挡判断。大地图用排序后的稀疏索引，不按场地体积开数组。
    cell = .06
    low = points.min(axis=0)-.2
    shape = np.ceil((points.max(axis=0)-low+.2)/cell).astype(int)
    grid = np.unique(np.ravel_multi_index(((points-low)/cell).astype(int).T, shape))
    for o in rows:
        check()
        q = o["quality"]
        q.pop("free", None)
        center = xyz(o)
        rays = center-cameras
        dist = np.linalg.norm(rays, axis=1)
        u, v, z = np.einsum("kij,kj->ki", proj, rays).T
        u, v = u/np.maximum(.1, z), v/np.maximum(.1, z)
        boxes = {e["image"]: e["box"] for e in o["evidence"] if e["image"] in idx}
        if not boxes:
            continue
        seen = {idx[k] for k in boxes}
        support = {idx[k] for k, error in zip(boxes, projection(center, boxes, frames)[0]) if error <= 1}
        # 同一位置的不同命名也说明该处有实物。名称冲突由后面的重合检查处理。
        # 同名碎片可能归在另一条轨迹里，框中实际出现过的不能算作漏检。
        for b in valid:
            if not b.get("evidence") or b["id"] == o["id"]:
                continue
            same = alike(o, b)
            gap = math.dist(center, xyz(b))
            if not same and (gap > .12 or np.mean(projection(xyz(b), boxes, frames) <= 1) < .5):
                continue
            for e in b.get("evidence", ()):
                i = idx.get(e["image"])
                a, t, c, d = e["box"]
                if i is not None and z[i] > .1 and a <= u[i] <= c and t <= v[i] <= d:
                    seen.add(i)
                    if not same or gap <= max(.5, q["width"]*1.5):
                        support.add(i)
        far = min(5., dist[list(seen)].max())
        eligible = (z > .1) & (dist <= far) & (u > .04) & (u < .96) & (v > .04) & (v < .96)
        eligible[list(seen)] = False
        choices = np.flatnonzero(eligible)
        step = np.arange(.2, far, cell*.75)
        direction = rays[choices]/dist[choices, None]
        traces = cameras[choices, None, :] + step[None, :, None]*direction[:, None, :]
        ijk = np.clip(((traces-low)/cell).astype(int), 0, shape-1)
        bins = np.ravel_multi_index(ijk.transpose(2, 0, 1), shape)
        occupied = grid[np.minimum(grid.searchsorted(bins), len(grid)-1)] == bins
        stop = dist-np.clip(.35*q["width"], .12, .5)
        blocked = (occupied & (step[None, :] < stop[choices, None])).any(axis=1)
        if samples:
            unit = rays[shots] / np.maximum(dist[shots, None], .01)
            along = np.sum(offsets*unit, axis=1)
            across = np.linalg.norm(offsets-along[:, None]*unit, axis=1)
            nearer = (along > .1) & (along < stop[shots])
            blocked |= np.isin(choices, shots[nearer & (across < cell)])
        q["misses"] = distinct(cameras[choices[~blocked]])
        q["opportunities"] = distinct(cameras[list(support)])
        if unsupported_in_aisle(center, floor, points):
            q["free"] = True


def rival(o, accepted, frames):
    """不同名称反复占用同一空间和同一组识别框时，弱的一方需要复核。"""
    qa = o["quality"]
    for b in accepted:
        qb = b["quality"]
        if b["views"] <= o["views"]:
            continue
        if alike(o, b):
            # 近远两层同名目标始终只有一组框，强轨迹可解释弱轨迹的几乎全部照片。
            # 仅标待核实，不能据此永久并掉可能独立的两个编号。
            if b.get("room") == o.get("room") and b["views"] >= 2*o["views"]:
                boxes = {e["image"]: e["box"] for e in o["evidence"] if e["image"] in frames}
                if boxes and not any(e["image"] in boxes for e in b["evidence"]):
                    if np.mean(projection(xyz(b), boxes, frames) <= 1) >= .8:
                        return b
            continue
        if math.dist(xyz(o), xyz(b)) > .6:
            continue
        boxes = {e["image"]: e["box"] for e in b["evidence"] if e["image"] in frames}
        inside = projection(xyz(o), boxes, frames)[0] <= 1
        nested = qa["width"]*qa["height"] <= qb["width"]*qb["height"]
        if (nested or inside.all()) and inside.sum() > max(len(boxes)/2, o["views"]):
            return b


def reason(o, floor_z=None, typical=None):
    q = o["quality"]
    if q["positions"] < 2:
        return "观测来自同一机位，无法交叉核对"
    if q.get("confidence", 1.) < .5:
        return "不同机位的识别置信度过低"
    if q["inliers"] < max(2, q["frames"]/2):
        return "同一位置无法投回多个机位的识别框"
    if q.get("free"):
        return "标点位于实测通道内，雷达在对应高度未发现表面"
    if q.get("misses", 0) >= max(2, q.get("opportunities", math.inf)):
        return "其他机位看得到这个位置，但多次没有识别到同一物体"
    return ""


def separate_layers(a, b, frames, points, accepted):
    """上方或下方都可能是宽面。只在同层实测点上错开标点，不改变窄物体的定位。"""
    if abs(a["z"]-b["z"]) < .20 or not len(points):
        return
    surface, item = sorted((a, b), key=lambda o: -o["quality"]["width"])
    q = surface["quality"]
    delta = points-xyz(surface)
    gap = np.linalg.norm(delta[:,:2], axis=1)
    near = (abs(delta[:,2]) < .05) & (gap < q["width"]*.45)
    near &= np.hypot(points[:,0]-item["x"], points[:,1]-item["y"]) >= .15
    indices = np.flatnonzero(near)
    for other in accepted:
        if other is not surface and other is not item:
            indices = indices[np.hypot(points[indices,0]-other["x"], points[indices,1]-other["y"]) > .12]
    local = points[indices]
    if len(local) < 3:
        return
    # 上方更宽时先排除竖直背景的水平截线，避免把墙误作台面。
    if surface["z"] > item["z"] and np.linalg.eigvalsh(np.cov(local[:,:2].T))[0] < .10**2:
        return
    boxes = {e["image"]: e["box"] for e in surface["evidence"] if e["image"] in frames}
    err = projection(local, boxes, frames)
    hits = (err <= 1).sum(axis=1)
    if hits.max() >= max(2, len(boxes)/2):
        index = np.argmin(gap[indices] + np.minimum(err, 1).mean(axis=1)-hits)
        hit = local[index].astype(float)
        surface.update(zip("xyz", np.round(hit, 4).tolist()))
        q.update(outline(hit, boxes, frames), frames=len(boxes), inliers=int(hits[index]),
                 correction_m=round(math.dist(hit, surface["_raw"]), 3))
        return surface


def connected(p, q, points):
    """相距较远的大框必须有连续实测边贯穿，不能按外接框半径直接合并。"""
    length = np.linalg.norm(q[:2]-p[:2])
    if not len(points) or not .25 < length <= 1.6 or abs(p[2]-q[2]) > .4:
        return False
    unit = (q[:2]-p[:2])/length
    delta = points[:,:2]-p[:2]
    along = delta @ unit
    side = delta @ np.array([-unit[1], unit[0]])
    z = points[:,2]-max(p[2], q[2])
    ok = (along >= -.1) & (along <= length+.1) & (abs(side) <= .50) & (z > -.10) & (z < .43)
    if ok.sum() < 8:
        return False
    # 桌沿要横跨两段之间的整个缺口，没有横跨的直边不能凭距离把相邻桌子合在一起。
    x, y, height = along[ok], side[ok], z[ok]
    for angle in np.arange(-.65,.66,.10):
        across = y-angle*(x-length*.5)
        bands = np.round(np.c_[across/.12,height/.07]).astype(int)
        ids, counts = np.unique(bands, axis=0, return_counts=True)
        for row in ids[counts >= max(6,length*7)]:
            subset = x[np.all(bands == row, axis=1)]
            if subset.min() <= .17 and subset.max() >= length-.17 and np.diff(np.sort(subset)).max() < .24:
                return True
    return False


def duplicate(a, b, frames, points, floor=None):
    if a.get("room") != b.get("room"):
        return False
    # 短词的共同字根仅用来召回候选，仍须有同一表面或同一小区域的投影支撑。
    xname, yname = a["label"], b["label"]
    stem = min(len(xname), len(yname)) >= 2 and (xname[-1] == yname[0] or yname[-1] == xname[0])
    same = alike(a, b)
    if not same and not stem:
        return False

    def boxes(o):
        return {e["image"]: e["box"] for e in o["evidence"] if e["image"] in frames}

    left, right = boxes(a), boxes(b)
    clipped_pair = False
    for image in left.keys() & right.keys():
        x, y, r, t = left[image]
        l, k, u, v = right[image]
        overlap = max(0, min(r,u)-max(x,l))*max(0, min(t,v)-max(y,k))
        if overlap < .25*min((r-x)*(t-y), (u-l)*(v-k)):
            if min(x, y, 1-r, 1-t, l, k, 1-u, 1-v) > .005:
                return False  # 一张照片里两个完整而明确分开的框，始终保留。
            clipped_pair = True

    if a["quality"].get("background_views") or b["quality"].get("background_views"):
        # 拒绝背墙点不等于两件合一。还要有不同机位拍到两处落在同一框内，
        # 至少一张拍全，且不能穿过隔墙或与同帧分离的两个框相矛盾。
        if not same or clipped_pair:
            return False
        p, q = xyz(a), xyz(b)
        together, complete = [], False
        for group in (left, right):
            both = (projection([p, q], group, frames) <= 1).all(axis=0)
            for k, ok in zip(group, both):
                if ok:
                    together.append(frames[k][0])
                    x, y, u, v = group[k]
                    complete |= min(x, y, 1-u, 1-v) > .005
        if not complete or distinct(together) < 2:
            return False
        if floor is not None:
            steps = math.ceil(math.dist(p[:2], q[:2]) / floor.res * 2)
            if any(floor.value(x, y) == WALL and floor.vertical[floor.index(x, y)]
                   for x, y in np.linspace(p[:2], q[:2], steps+1)[1:-1]):
                return False

    def coverage(point, boxes):
        hits = 0
        for k, (x,y,r,t) in boxes.items():
            origin, proj = frames[k]
            u,v,w = proj @ (point-origin)
            if w > .1 and x-.02 <= u/w <= r+.02 and y-.02 <= v/w <= t+.02:
                hits += 1
        return hits/max(1, len(boxes))

    w = max(o["quality"]["width"] for o in (a,b))
    h = max(o["quality"]["height"] for o in (a,b))
    radius = min(.75, max(.16, .55*w, .33*h))
    # 矫正前被挡住的短轨迹也要能接回。只比较同阶段的点，避免跨层误合并。
    pairs = [] if clipped_pair else [(xyz(a), xyz(b))]
    if pairs and (min(a["quality"]["positions"], b["quality"]["positions"]) < 2
                  or math.dist(a["_raw"][:2], b["_raw"][:2]) < .12):
        pairs.append((a["_raw"], b["_raw"]))
    for p, q in pairs:
        gap = math.dist(p[:2], q[:2])
        if not same and math.dist(p,q) > .12:
            continue
        if gap > radius or abs(p[2]-q[2]) > max(.15, .42*h):
            continue
        low, high = sorted([coverage(p, right), coverage(q, left)])
        if low >= .45 or high >= .8 and gap < radius*.75:
            return True
    # 视野截断的长表面可横跨几组不同的框。相邻的两个独立立式物体不能借背后的墙相连。
    qa, qb = a["quality"], b["quality"]
    cut = (min(qa["clear"], qb["clear"]) == 0
           and all(q["clear"] <= .25*q["frames"] and q["height"] >= .6 for q in (qa, qb)))
    broad = (w >= .65 and min(qa["width"], qb["width"]) > .4
             and max(q["width"]/max(.01, q["height"]) for q in (qa, qb)) >= .9
             and min(qa["height"], qb["height"]) >= .55)
    return ((cut and not qa["clear"] and not qb["clear"]) or same and broad) and connected(xyz(a), xyz(b), points)


def serial(key):
    return int(key[1:]) if ID.fullmatch(key) else math.inf


def absorb(a, b):
    """保留最早的编号，以支持最强的轨迹定位，合并照片及历史编号。"""
    keys = {a["id"], b["id"], *a["aliases"], *b["aliases"]}
    a["id"] = min(keys, key=serial)
    a["aliases"] = sorted(keys-{a["id"]}, key=serial)
    a["labels"] = sorted(set(labels(a)) | set(labels(b)))
    # 同一组中有多次更具体的命名时，其查询优先级高于通称。
    if b["label"].endswith(a["label"]) and b["views"] >= 2:
        a["label"] = b["label"]
    seen = {e["image"] for e in a["evidence"]}
    a["evidence"] = a["evidence"] + [e for e in b["evidence"] if e["image"] not in seen]
    a["views"] = len(a["evidence"])


def rank(o):
    q = o.get("quality", {})
    return (bool(o["reason"]), bool(q.get("background_views")), -q.get("frames", 0), -q.get("votes", 0),
            -q.get("positions", 0), -len(category(o["label"])), serial(o["id"]))


def refresh(scene, points=None, check=lambda: None, *, batch=None):
    """仅在全部核验完成后发布新表。单帧候选继续走原有补拍流程。"""
    data = scene.data
    if scene.floor is None or any(not {"x", "y", "yaw"}.issubset(f) for f in scene.frames):
        # 早期增量建图还没有地面高度或完整位姿，先原样接收观测，留给建图后核验。
        if batch is not None:
            data.update(batch)
        return
    source = data if batch is None else batch
    if batch is None and data.get("inventory_version") == 4 and all(
            "confirmed" in o for o in data["objects"] + data.get("pending", [])):
        return
    if batch is None and data.get("inventory_version") in (1, 2, 3) and data.get("observations"):
        # 上版可能已把相邻物体归并，标点也已改写。用每条原始轨迹重投影一次。
        # 在副本计算，取消或失败不能改写正在使用的清单。
        from copy import copy
        from .object_index import rebase
        draft = copy(scene)
        draft.data = dict(data)
        check()
        rebase(draft, points)
        check()
        data.update(draft.data)
        return
    if points is None:
        from .object_index import lidar
        points = lidar(scene)
    frames = geometry(scene)
    old = defaultdict(set)
    bindings = data.get("aliases", {})
    if data.get("inventory_version") == 1 and batch is not None:
        rebuilt = {v["owner"] for v in batch.get("observations", ())}
        bindings = {k:v for k,v in bindings.items() if k not in rebuilt}
    for alias, key in bindings.items():
        old[key].add(alias)
    extra = defaultdict(set)
    for obs in source.get("observations", ()):
        extra[obs["owner"]].add(obs["label"])
    groups, invalid, candidates = [], [], []
    for row in source["objects"] + source.get("pending", []):
        check()
        key = row["id"]
        o = dict(row, aliases=sorted(old[key] | set(row.get("aliases", ())), key=serial))
        if ID.fullmatch(o["label"].strip()):
            o.update(invalid=True, reason="物体编号误作识别名称", confirmed=False, certain=False)
            invalid.append(o)
        elif not o.get("evidence"):
            o.update(reason="旧记录缺少可核对的观测", confirmed=False, certain=False)
            invalid.append(o)
        elif o.get("pending") and o.get("views", 0) < 2:
            o.update(reason="只有一个视角", confirmed=False, certain=False)
            candidates.append(o)
        else:
            # 部分旧索引只有 evidence，没有预先统计 views。
            o.setdefault("views", len({e["image"] for e in o["evidence"]}))
            if extra[key]:
                o["labels"] = sorted(set(labels(o)) | extra[key])
                # 多帧都识别出整体，局部框偶尔给出部件名称。保留部件别名，不用它取代整体。
                if len(extra[key]) == 1:
                    whole = next(iter(extra[key]))
                    if o["label"].startswith(whole):
                        o["label"] = whole
            o["_raw"] = xyz(o)
            groups.append(o)

    measured = defaultdict(list)
    depth_hits = []
    if source.get("observations"):
        from .object_index import projected_views
        for view in projected_views(scene, source["observations"]):
            measured[view["owner"]].append(view["point"])
            if view.get("source") == "rgbd" and view.get("support", 0) >= 20:
                depth_hits.append((view["image"], view["point"]))
    for o in groups:
        check()
        conflict = any(math.dist(o["_raw"][:2], b["_raw"][:2]) <= .115 and not alike(o, b)
                       for b in groups if b is not o)
        o["quality"] = support(o, frames, points, conflict)
        reconcile(o, frames, points, measured[o["id"]], scene.floor)
    packets = source["objects"] + source.get("pending", [])
    visibility(groups, packets, frames, points, scene.floor, check, depth_hits)
    for o in groups:
        o["reason"] = reason(o)

    # 复算前先恢复已经发布的归并关系，避免扩建时旧编号换了目标。
    bound = {}
    for o in sorted(groups, key=rank):
        canonical = bindings.get(o["id"], o["id"])
        if canonical in bound:
            absorb(bound[canonical], o)
        else:
            bound[canonical] = o
    kept = []
    for o in bound.values():
        check()
        match = next((b for b in kept if duplicate(b, o, frames, points, scene.floor)), None)
        if match is None:
            kept.append(o)
        else:
            absorb(match, o)
    accepted, moved = [], {}
    for o in sorted(kept, key=lambda row: -row["views"]):
        check()
        if not o["reason"]:
            for other in accepted:
                if math.dist(xyz(o)[:2], xyz(other)[:2]) <= .115 and not alike(o,other):
                    surface = separate_layers(o, other, frames, points, accepted)
                    if surface is not None:
                        moved[surface["id"]] = surface
            clash = next((b for b in accepted if math.hypot(o["x"]-b["x"], o["y"]-b["y"]) <= .115
                          and category(o["label"]) != category(b["label"])), None)
            if not clash:
                clash = rival(o, accepted, frames)
            if clash:
                o["reason"] = ("同一组照片也能由不同深度的 %s 解释" if alike(o, clash)
                               else "重新投影后仍与不同类别的 %s 重合") % clash["id"]
            else:
                accepted.append(o)
    # 上下层错开后，旧位置的遮挡和漏检统计已失效。
    if moved:
        visibility(moved.values(), packets, frames, points, scene.floor, check, depth_hits)
    for o in kept:
        if o["id"] in moved and not o["reason"]:
            o["reason"] = reason(o)
        o["confirmed"] = o["certain"] = not o["reason"]
        del o["_raw"]
    objects = kept + [o for o in invalid if not o.get("pending")]
    candidates.extend(o for o in invalid if o.get("pending"))
    aliases = {k: o["id"] for o in objects+candidates for k in o["aliases"]}
    result = dict(objects=objects, pending=candidates, aliases=aliases, inventory_version=4)
    if "observations" in source:
        result["observations"] = [dict(v, owner=aliases[v["owner"]], track=v["owner"])
                                  if v["owner"] in aliases else v for v in source["observations"]]
    check()
    data.update(batch or {})
    data.update(result)

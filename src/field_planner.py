"""10 cm traversability grid and clearance-preserving A* for preview and goto."""
from collections import Counter
import heapq
import math

from field_maps import pcd_points
from navigation import CommandError

RES = .1
RADIUS = .30


def cell(point):
    return tuple(math.floor(round(v/RES, 5)) for v in point[:2])


def center(c):
    return [(v+.5)*RES for v in c]


def floor_level(points):
    bands = Counter(round(p[2]/.05) for p in points)
    if not bands:
        raise CommandError("找不到可走的路径")
    peak = max(bands.values())
    return min(b for b,n in bands.items() if n >= peak*.55)*.05


def line_free(a, b, walk):
    # Visit each grid cell intersected by the exact start-to-end segment, including corner ties.
    x,y = cell(a)
    end = cell(b)
    dx,dy = b[0]-a[0], b[1]-a[1]
    sx,sy = (1 if dx>0 else -1), (1 if dy>0 else -1)
    tx = ((x+(sx>0))*RES-a[0])/dx if dx else math.inf
    ty = ((y+(sy>0))*RES-a[1])/dy if dy else math.inf
    while (x,y) in walk:
        if (x,y)==end:
            return True
        if x==end[0]:
            y += sy
        elif y==end[1]:
            x += sx
        elif abs(tx-ty) < 1e-9:
            if (x+sx,y) not in walk or (x,y+sy) not in walk:
                return False
            x,y = x+sx,y+sy
            tx,ty = tx+RES/abs(dx),ty+RES/abs(dy)
        elif tx < ty:
            x += sx
            tx += RES/abs(dx)
        else:
            y += sy
            ty += RES/abs(dy)
    return False


def traversable(path, floor=None):
    if floor is None:
        first = pcd_points(path, limit=180000)
        next(first)
        floor = floor_level(first)
    data = pcd_points(path)
    next(data)
    ground, obstacles = set(), set()
    for x,y,z in data:
        dz = z-floor
        if -.10 <= dz <= .10:
            ground.add(cell((x,y)))
        elif .10 < dz <= 1.2:
            obstacles.add(cell((x,y)))
        if len(ground)+len(obstacles) > 600000:
            raise CommandError("地图超过可规划的栅格范围")
    # Bridge single-cell gaps between nearby ground returns. Wide unobserved areas remain blocked.
    walk = set(ground)
    for x,y in ground:
        for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
            if (x+2*dx,y+2*dy) in ground:
                walk.add((x+dx,y+dy))
    # Interpolate the centres between adjacent rows of supported floor samples.
    walk.update((x,y+1) for x,y in tuple(walk) if (x,y+2) in walk)
    clearance = RADIUS/RES + math.sqrt(.5)
    offsets = [(i,j) for i in range(-4,5) for j in range(-4,5) if math.hypot(i,j)<=clearance]
    blocked = set()
    for x,y in obstacles:
        blocked.update((x+i,y+j) for i,j in offsets)
        if len(blocked)>1_200_000:
            raise CommandError("地图超过可规划的栅格范围")
    supported = walk-blocked
    safe = {p for p in supported if all((p[0]+i,p[1]+j) in walk for i,j in offsets)}
    return safe, blocked


def plan(grid, start, goal):
    walk, blocked = grid
    src,dst = cell(start),cell(goal)
    if dst in blocked:
        raise CommandError("目标点在障碍物上")
    if src not in walk or dst not in walk:
        raise CommandError("找不到可走的路径")
    queue = [(0.,0.,src)]
    parents, costs = {}, {src:0.}
    while queue:
        _,cost,node = heapq.heappop(queue)
        if cost != costs[node]:
            continue
        if node == dst:
            break
        x,y = node
        for dx,dy in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,1),(-1,-1),(1,-1)):
            adj = x+dx,y+dy
            if adj not in walk or (dx and dy and ((x+dx,y) not in walk or (x,y+dy) not in walk)):
                continue
            new = cost + math.hypot(dx,dy)
            if new < costs.get(adj, math.inf):
                costs[adj], parents[adj] = new, node
                heapq.heappush(queue,(new+math.hypot(dst[0]-adj[0],dst[1]-adj[1]),new,adj))
    else:
        raise CommandError("找不到可走的路径")
    cells = [dst]
    while cells[-1]!=src:
        cells.append(parents[cells[-1]])
    raw = [list(start)] + [center(c) for c in reversed(cells)] + [list(goal)]
    result = [raw[0]]
    i = 0
    while i < len(raw)-1:
        j = i+1
        while j+1 < len(raw) and line_free(raw[i],raw[j+1],walk):
            j += 1
        a,b = raw[i],raw[j]
        n = max(1,math.ceil(math.hypot(b[0]-a[0],b[1]-a[1])/2.5))
        for k in range(1,n+1):
            result.append([a[d]+(b[d]-a[d])*k/n for d in (0,1)])
        i = j
    length = sum(math.hypot(b[0]-a[0],b[1]-a[1]) for a,b in zip(result,result[1:]))
    return {"path": result, "length": length}

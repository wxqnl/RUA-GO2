"""Display occupancy in PCD coordinates. Navigation uses its separate clearance grid."""
import asyncio
import base64
from collections import Counter
import json
import logging
import math
from pathlib import Path
from statistics import median
import struct
import tempfile
import zlib

from field_maps import pcd_points
from storage import write_json


MAX_CELLS = 4_000_000  # iOS decoder limit
PACKED_TARGET = 200_000
NEIGHBORS = tuple((x,y) for x in (-1,0,1) for y in (-1,0,1) if x or y)
RAY = struct.Struct("<5f")  # radar x/y and its registered hit x/y/z, in metres


def write_rays(path, rays):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            for ray in rays:
                out.write(RAY.pack(*ray))
            out.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def read_rays(path):
    if path.is_file():
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(RAY.size * 8192), b""):
                yield from RAY.iter_unpack(chunk)


def estimate_floor(points):
    # Give an area of floor one vote even if nearby vertical surfaces are oversampled.
    minima = {}
    for x, y, z in points:
        tile = (math.floor(x * 2), math.floor(y * 2))
        if z < minima.get(tile, math.inf):
            minima[tile] = z
    if not minima:
        return 0.
    bands = Counter(round(z * 20) for z in minima.values())
    band = floor_band(bands)
    return median(z for z in minima.values() if abs(round(z * 20) - band) <= 1)


def floor_band(bands):
    scores = {b: bands[b-1] + n + bands[b+1] for b, n in bands.items()}
    peak = max(scores.values())
    return min(b for b in bands if scores[b] >= peak * .55 and bands[b] >= max(1, peak * .12))


def bounds(points, rays, floor):
    tiles = {}
    for x, y, z in points:
        dz = z - floor
        if not -.1 <= dz <= 2:
            continue
        key = (math.floor(x), math.floor(y))
        tile = tiles.get(key)
        if tile is None:
            tiles[key] = [x, y, x, y, dz < .1]
        else:
            tile[0], tile[1] = min(tile[0],x), min(tile[1],y)
            tile[2], tile[3] = max(tile[2],x), max(tile[3],y)
            tile[4] = True
    xmin = ymin = math.inf
    xmax = ymax = -math.inf
    for (x,y), (left,bottom,right,top,supported) in tiles.items():
        # An isolated obstacle return must not enlarge the whole image. Include
        # adjacent tiles so a feature straddling a tile boundary is retained.
        if not supported and not any((x+dx,y+dy) in tiles for dx,dy in NEIGHBORS):
            continue
        xmin, ymin = min(xmin,left), min(ymin,bottom)
        xmax, ymax = max(xmax,right), max(ymax,top)
    if xmin == math.inf:
        return (0., 0., 0., 0.)
    hit_box = xmin, ymin, xmax, ymax
    for ox, oy, x, y, z in rays:
        if (-.1 <= z - floor <= 2 and hit_box[0]-.001 <= x <= hit_box[2]+.001
                and hit_box[1]-.001 <= y <= hit_box[3]+.001):
            xmin, xmax = min(xmin, ox), max(xmax, ox)
            ymin, ymax = min(ymin, oy), max(ymax, oy)
    return xmin, ymin, xmax, ymax


def geometry(box, res):
    xmin, ymin, xmax, ymax = box
    x0, y0 = math.floor(xmin/res)*res, math.floor(ymin/res)*res
    if x0 > xmin:
        x0 -= res
    if y0 > ymin:
        y0 -= res
    return x0, y0, math.floor((xmax-x0)/res)+1, math.floor((ymax-y0)/res)+1


def ray_cells(x, y, ex, ey):
    # Bresenham, excluding the hit cell.
    dx, dy = abs(ex-x), -abs(ey-y)
    sx, sy = (1 if x < ex else -1), (1 if y < ey else -1)
    err = dx + dy
    while x != ex or y != ey:
        yield x, y
        twice = 2*err
        if twice >= dy:
            err += dy
            x += sx
        if twice <= dx:
            err += dx
            y += sy


def raster(points, rays, floor, res, shape):
    x0, y0, w, h = shape
    if w*h > MAX_CELLS:
        raise ValueError("平面图在 0.10 m 分辨率仍超过 400 万格")
    cells = bytearray(w*h)
    ground, low, repeat_low, high = 1, 2, 4, 8
    evidence = bytearray(w*h)
    for x, y, z in points():
        dz = z - floor
        if not -.1 <= dz <= 2:
            continue
        col, row = math.floor((x-x0)/res), math.floor((y-y0)/res)
        if not (0 <= col < w and 0 <= row < h):
            continue
        i = row*w+col
        if dz >= .6:
            if evidence[i] & high:
                cells[i] = 3
            evidence[i] |= high
        elif dz >= .1:
            evidence[i] |= repeat_low if evidence[i] & low else low
            cells[i] = max(cells[i], 2)
        else:
            evidence[i] |= ground
            cells[i] = max(cells[i], 1)

    for i, hits in enumerate(evidence):
        if cells[i] == 2 and not hits & (repeat_low | high):
            y, x = divmod(i,w)
            if not any(0 <= x+dx < w and 0 <= y+dy < h and cells[(y+dy)*w+x+dx]
                       for dx,dy in NEIGHBORS):
                cells[i] = 1 if hits & ground else 0

    # Close only a one-cell floor gap, using original evidence so filling cannot propagate.
    floor_hits = bytes(cells)
    for i, value in enumerate(floor_hits):
        if value:
            continue
        col = i % w
        if (0 < col < w-1 and w <= i < w*(h-1) and
                floor_hits[i-1] == floor_hits[i+1] == floor_hits[i-w] == floor_hits[i+w] == 1):
            cells[i] = 1

    seen = set()
    for ox, oy, x, y, z in rays():
        if not -.1 <= z-floor <= 2:
            continue
        sx, sy = math.floor((ox-x0)/res), math.floor((oy-y0)/res)
        ex, ey = math.floor((x-x0)/res), math.floor((y-y0)/res)
        if not (0 <= ex < w and 0 <= ey < h and 0 <= sx < w and 0 <= sy < h):
            continue
        end = ey*w + ex
        if not floor_hits[end]:
            continue  # The captured hit must also lie on the final PCD.
        key = (sy*w+sx, end)
        if key not in seen:
            seen.add(key)
            for col, row in ray_cells(sx, sy, ex, ey):
                i = row*w + col
                if cells[i] >= 2:
                    break
                cells[i] = 1
    encoder = zlib.compressobj(9, zlib.DEFLATED, -15)
    return encoder.compress(cells) + encoder.flush()


def build(points, rays, floor=None):
    if floor is None:
        floor = estimate_floor(points())
    if not math.isfinite(floor):
        raise ValueError("地图地面高度无效")
    box = bounds(points(), rays(), floor)
    res = .05
    shape = geometry(box, res)
    if max(shape[2:]) <= 1200:
        packed = raster(points, rays, floor, res, shape)
        if len(packed) <= PACKED_TARGET:
            return packet(shape, res, floor, packed)
    res = .1
    shape = geometry(box, res)
    return packet(shape, res, floor, raster(points, rays, floor, res, shape))


def packet(shape, res, floor, packed):
    x0, y0, w, h = shape
    return {"resolution":res, "origin":[x0,y0], "width":w, "height":h, "floor_z":floor,
            "encoding":"deflate", "cells":base64.b64encode(packed).decode("ascii"), "walls":[]}


class Floorplans:
    def __init__(self, directory):
        self.directory = directory
        self.saved_lock = asyncio.Lock()

    def ray_path(self, path):
        return self.directory / (path.stem + ".rays")

    def saved_packet(self, path, revision, floor):
        ray_path = self.ray_path(path)
        def identity(p):
            stat = p.stat()
            return [stat.st_size, stat.st_mtime_ns]
        stamp = [1, revision, identity(path), identity(ray_path) if ray_path.is_file() else None]
        cache = self.directory / (path.stem + ".floorplan.json")
        try:
            entry = json.loads(cache.read_text())
            if isinstance(entry, dict) and entry.get("stamp") == stamp and isinstance(entry.get("value"), dict):
                return entry["value"]
        except (FileNotFoundError, ValueError, KeyError):
            pass
        def points():
            data = pcd_points(path)
            next(data)
            return data
        def rays():
            if ray_path.is_file():
                yield from read_rays(ray_path)
            else:
                records = pcd_points(path, columns=("vp_x","vp_y","x","y","z"), optional=True)
                next(records, None)
                yield from records
        value = {**build(points, rays, floor), "map":path.name, "revision":revision}
        try:
            write_json(cache, {"stamp":stamp, "value":value})
        except OSError as exc:
            logging.warning("无法缓存平面图 %s: %s", path.name, exc)
        return value

    async def saved(self, path, revision, floor):
        async with self.saved_lock:
            return await asyncio.get_running_loop().run_in_executor(None, self.saved_packet, path, revision, floor)

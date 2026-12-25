"""Local PCD library for the mobile console. All coordinates are in metres."""
import hashlib
import math
import os
import struct
import tempfile
from pathlib import Path

from storage import MAP_NAME, ORIGIN, pcd_ready, pose, distance


def lzf_payload(stream, expected):
    """PCL binary_compressed stores LZF data as one contiguous plane for each field."""
    header = stream.read(8)
    if len(header) != 8:
        raise ValueError("压缩 PCD 文件头不完整")
    packed, size = struct.unpack("<II",header)
    if size != expected or size > 256*1024*1024 or packed > 2*size:
        raise ValueError("压缩 PCD 长度无效或超过容量")
    data = stream.read(packed)
    if len(data)!=packed:
        raise ValueError("压缩 PCD 数据不完整")
    out = bytearray()
    i = 0
    while i < packed:
        control = data[i]
        i += 1
        if control < 32:
            count = control+1
            if i+count > packed or len(out)+count > size:
                raise ValueError("无效的 PCD 字面量")
            out.extend(data[i:i+count])
            i += count
        else:
            count = control >> 5
            if count == 7:
                if i >= packed:
                    raise ValueError("压缩 PCD 数据不完整")
                count += data[i]
                i += 1
            if i >= packed:
                raise ValueError("压缩 PCD 数据不完整")
            distance = ((control&31)<<8)+data[i]+1
            i += 1
            count += 2
            if distance > len(out) or len(out)+count > size:
                raise ValueError("无效的 PCD 引用")
            pattern = out[len(out)-distance:len(out)-distance+min(count,distance)]
            out.extend((pattern*((count+len(pattern)-1)//len(pattern)))[:count])
    if len(out) != size:
        raise ValueError("压缩 PCD 长度不匹配")
    return out


def pcd_points(path, limit=None, *, columns=("x", "y", "z"), optional=False):
    """Yield the file count, then XYZ records. Planning streams every record."""
    with path.open("rb") as f:
        header = {}
        for _ in range(48):
            line = f.readline(1024).decode("ascii").strip().split()
            if line:
                header[line[0].upper()] = line[1:]
                if line[0].upper() == "DATA":
                    break
        try:
            fields = header["FIELDS"]
            counts = list(map(int, header.get("COUNT", ["1"] * len(fields))))
            sizes = list(map(int, header["SIZE"]))
            n = int(header["POINTS"][0])
            encoding = header["DATA"][0]
            if optional and not all(axis in fields for axis in columns):
                return
            idx = [fields.index(axis) for axis in columns]
            if not (0 < n <= 100_000_000 and len(counts) == len(sizes) == len(fields)
                    and all(0 < v <= 1024 for v in counts) and all(v in (1,2,4,8) for v in sizes)):
                raise ValueError("PCD 点数或字段无效")
            stride = sum(c*s for c,s in zip(counts,sizes))
            offsets = [sum(c*s for c,s in zip(counts[:i],sizes[:i])) for i in idx]
            cols = [sum(counts[:i]) for i in idx]
            if encoding in ("binary","binary_compressed") and any(sizes[i] != 4 or header["TYPE"][i] != "F" for i in idx):
                raise ValueError("需要 float32 XYZ 点云")
        except (KeyError, IndexError) as exc:
            raise ValueError("PCD 文件头无效") from exc
        step = (n + limit - 1) // limit if limit else 1
        yield n
        if encoding == "binary":
            if f.tell() + n*stride > path.stat().st_size:
                raise ValueError("PCD 数据不完整")
            for i in range(0,n,step):
                data = f.read(stride)
                pts = [struct.unpack_from("<f",data,k)[0] for k in offsets]
                if all(map(math.isfinite,pts)):
                    yield pts
                if step > 1:
                    f.seek((step-1)*stride,1)
        elif encoding == "binary_compressed":
            raw = lzf_payload(f,n*stride)
            planes = [(n*offset, sizes[k]*counts[k]) for k,offset in zip(idx,offsets)]
            for i in range(0,n,step):
                pts = [struct.unpack_from("<f",raw,base+i*dist)[0] for base,dist in planes]
                if all(map(math.isfinite,pts)):
                    yield pts
        elif encoding == "ascii":
            for i in range(n):
                line = f.readline()
                if not line:
                    raise ValueError("PCD 数据不完整")
                if i % step == 0:
                    row = line.split()
                    try:
                        pts = [float(row[k]) for k in cols]
                    except IndexError as exc:
                        raise ValueError("PCD 点缺少坐标") from exc
                    if all(map(math.isfinite,pts)):
                        yield pts
        else:
            raise ValueError("不支持此 PCD 编码")


def point_sample(path, limit=18000):
    points = pcd_points(path, limit)
    return {"count":next(points), "points":list(points)}


def write_cloud(path, points):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write(("VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                         "WIDTH %d\nHEIGHT 1\nPOINTS %d\nDATA binary\n" % (len(points), len(points))).encode())
            for point in points:
                f.write(struct.pack("<fff", *point))
            f.flush()
            os.fsync(f.fileno())
            f.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def route_for(mission, coordinates):
    if not isinstance(coordinates, list) or len(coordinates) > 200:
        raise ValueError("每条路线最多可存 200 个航点")
    previous = mission["home"]
    route = []
    for point in coordinates:
        if not isinstance(point, list) or len(point) != 2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in point):
            raise ValueError("航点必须是有限的地图平面坐标")
        x,y = point
        angle = math.atan2(y-previous["y"], x-previous["x"])
        target = pose({**ORIGIN, "x":x,"y":y,"z":mission["home"]["z"],
                       "q_z":math.sin(angle/2),"q_w":math.cos(angle/2)})
        if distance(target, previous) > 10:
            raise ValueError("相邻航点须在 10 米内，请加一个中间点")
        route.append(target)
        previous = target
    return route


def map_file(store, key):
    if not isinstance(key,str) or not MAP_NAME.fullmatch(key):
        raise ValueError("地图标识无效")
    path = store.maps / key
    if not path.is_file() or not pcd_ready(path):
        raise FileNotFoundError("地图文件不可用")
    return path


def nav2_map(path, directory, floor_z, resolution=.15):
    """Conservative trinary map. Unobserved cells remain unknown to Nav2."""
    if not math.isfinite(floor_z):
        raise ValueError("请校准 L2 地面高度")
    points = point_sample(path, limit=200000)["points"]
    cells = {}
    for x,y,z in points:
        dz=z-floor_z
        if -.10 <= dz <= .10 or .14 < dz < 1.1:
            cell=(math.floor(x/resolution),math.floor(y/resolution))
            cells[cell]=min(cells.get(cell,254),0 if dz>.14 else 254)
    if 254 not in cells.values():
        raise ValueError("L2 图缺少经标定的地面样本")
    x0=min(x for x,_ in cells)-1
    y0=min(y for _,y in cells)-1
    width=max(x for x,_ in cells)-x0+2
    height=max(y for _,y in cells)-y0+2
    if width*height>4_000_000:
        raise ValueError("地图范围超过导航栅格容量")
    grid=bytearray([205])*(width*height)
    for (x,y),color in cells.items():
        grid[(height-1-(y-y0))*width+x-x0]=color
    digest=hashlib.sha256(repr((resolution,x0,y0,width,height)).encode()+grid).hexdigest()[:16]
    directory.mkdir(parents=True,exist_ok=True)
    image=directory/(path.stem+"-"+digest+".pgm")
    yaml=image.with_suffix(".yaml")
    if image.exists() and yaml.exists():
        return yaml
    content=("image: {}\nmode: trinary\nresolution: {}\norigin: [{}, {}, 0.0]\n"
             "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n".format(
                 image.name,resolution,x0*resolution,y0*resolution)).encode()
    for filename, payload in ((image,("P5\n%d %d\n255\n" % (width,height)).encode()+grid),(yaml,content)):
        with tempfile.NamedTemporaryFile(dir=directory,delete=False) as f:
            f.write(payload)
        Path(f.name).replace(filename)
    return yaml

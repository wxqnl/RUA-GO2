"""离线核验一张存档，先备份再原子写入，不调用识别或重建。"""
import argparse
import json
from pathlib import Path

from .config import write_private
from .inventory import refresh
from .scene import Scene, new_id


def reindex(path):
    path = Path(path)
    if path.is_dir():
        path = path / "scene.json"
    if path.name != "scene.json" or path.is_symlink():
        raise ValueError("请指定单个场景目录或其中的 scene.json")
    original = path.read_bytes()
    scene = Scene(path.parent, json.loads(original))
    if scene.floor is None or not (path.parent / "lidar.npy").is_file():
        raise ValueError("缺少同目录的 floor.json 或 lidar.npy，已保留原清单")
    backup = path.with_name(path.name + ".before-B-" + new_id())
    write_private(backup, original)
    refresh(scene)
    updated = json.dumps(scene.data, ensure_ascii=False, allow_nan=False).encode()
    if path.read_bytes() != original:
        raise RuntimeError("重算期间地图已被改写，已放弃发布。原始备份在 " + str(backup))
    if original != updated:
        write_private(path, updated)
    rows = scene.data["objects"]
    return dict(backup=str(backup), confirmed=sum(o["confirmed"] for o in rows),
                unconfirmed=sum(not o["confirmed"] and not o.get("invalid") for o in rows),
                invalid=sum(bool(o.get("invalid")) for o in rows),
                candidates=len(scene.data.get("pending", [])), aliases=len(scene.data["aliases"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="单个场景目录或其中的 scene.json")
    print(json.dumps(reindex(parser.parse_args().scene), ensure_ascii=False))

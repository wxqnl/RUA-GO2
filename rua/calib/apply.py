"""把标定结果写进 RUA 的设置：python3 -m rua.calib.apply [--folder 目录]

读 lens.json 和 mount.json，更新设置里的 geometry 和 camera，其他设置不动。
"""
import argparse
import json
from pathlib import Path

from ..config import Config
from . import lens, mount


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder")
    args = parser.parse_args()
    config = Config()
    folder = Path(args.folder) if args.folder else config.home / "calib"
    r, info = (json.loads((folder / name).read_text()) for name in ("lens.json", "mount.json"))
    made = mount.settings(lens.Lens(r["K"], r["dist"], r["size"]), info)
    config["geometry"].update(made["geometry"])
    config["camera"] = made["camera"]
    config.save()
    print(json.dumps(config["geometry"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

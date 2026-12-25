"""离线比较测得的近回波与模拟器的分布，使用与原存图一致的每圈抽样数。"""
import sys
from pathlib import Path

import numpy as np

from rua.native.driver import MOUNT
from rua.native.fake import FakeDog, HEIGHT


def describe(name, counts, ranges, heights):
    counts = np.array(counts)
    freq = (counts > 0).mean()
    print(name, "sweeps", len(counts), "nonempty", np.count_nonzero(counts), round(float(freq), 3),
          "mean/median/max", round(float(counts.mean()), 2), np.median(counts), counts.max(),
          "range p01/50/99", np.percentile(ranges, [1, 50, 99]).round(3),
          "height p01/50/99", np.percentile(heights, [1, 50, 99]).round(3))
    return freq


def compare(folder):
    import json
    rays = np.load(folder / "rays.npy")
    floor_z = json.loads((folder / "floor.json").read_text())["floor_z"]
    _, ids, sizes = np.unique(rays[:, :2], axis=0, return_inverse=True, return_counts=True)
    distance = np.linalg.norm(rays[:, 2:4] - rays[:, :2], axis=1)
    z = rays[:, 4] - floor_z
    near = (distance >= .19) & (distance <= .39) & (z >= .34) & (z <= .42)
    counts = np.bincount(ids.ravel()[near], minlength=len(sizes))
    real = describe("archive", counts, distance[near], z[near])
    for height in (HEIGHT, .31):
        dog = FakeDog()
        rng = np.random.default_rng(24)
        counts, samples = [], []
        for n in np.tile(sizes, 100):
            batch = dog.xt16(np.empty((0, 3)), height)
            # 8000 条环境射线。驱动和电脑合计抽到 n 个点，保留的自回波数服从超几何分布。
            hits = rng.hypergeometric(len(batch), 8000, int(n))
            counts.append(hits)
            samples.extend(batch[:hits])
        points = np.array(samples)
        distance = np.linalg.norm(points[:, :2], axis=1)
        z = points[:, 2] + MOUNT[2] + height
        freq = describe("sim height %.3f" % height, counts, distance, z)
        assert distance.min() >= .18999 and distance.max() <= .39001
        assert z.min() >= .33999 and z.max() <= .42001
        assert abs(freq-real) < .05 and np.median(counts) == 2


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
    print("PASS")

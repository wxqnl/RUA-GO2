"""仿真射线。组 1 是普通表面，组 4 是可穿透的玻璃，两者都参与真实碰撞。"""
import math

import mujoco
import numpy as np

from rua.native.driver import compose

SOLID = np.array([0, 1, 0, 0, 0, 0], np.uint8)
SURFACE = np.array([0, 1, 0, 0, 1, 0], np.uint8)


def cast(model, data, eye, rays, groups):
    far, hit = np.empty(len(rays)), np.empty(len(rays), np.int32)
    mujoco.mj_multiRay(model, data, eye, rays.ravel(), groups, 1, -1, hit, far, None, len(rays), 30.)
    return far, hit


def sample(model, data, origin, R, rays, mount, rng, noise=None):
    eye = origin + R @ mount
    direction = rays @ R.T
    far, hit = cast(model, data, eye, direction, SURFACE)
    if noise is not None:
        noise.scatter(data, eye, direction, far, hit)
    keep = (hit >= 0) & (far > .05)
    return rays[keep] * (far[keep] + rng.normal(0, .008, keep.sum()))[:, None]


class OfficeNoise:
    def __init__(self, model, seed=226):
        self.model = model
        self.floor = model.geom('floor').id
        self.glass = model.geom_group == 4
        self.partition = model.geom("partition").id
        self.window = model.geom("window").id
        self.laser, self.odom = (np.random.default_rng(seed + i) for i in (0, 1))

    def pose(self, pose, step, dt):
        # dog_odom.csv：传输时差 P50 6.23 ms / P95 15.41 ms，起始 400 条静止标准差。
        # 对数正态分布、帧间匀速以及原厂定位也有同一延迟都是模拟假设。
        fraction = min(1., self.odom.lognormal(math.log(.00623), .55) / max(1e-5, dt))
        delta = self.odom.normal(0., [2.55e-5, 3.02e-5, 9.95e-5]) - np.array(step) * fraction
        return compose(pose, delta)

    def scatter(self, data, eye, direction, far, hit):
        # 透射概率、镜面概率与抛光砖回波深度是压力测试参数，不是标定结果。
        p = self.laser.random(len(hit))
        glass = (hit >= 0) & self.glass[hit]
        facade = (hit == self.partition) | (hit == self.window)
        through = glass & (p < np.where(facade, .18, .77))
        if through.any():
            # 重发同一批射线，忽略玻璃，但仍会打到柜内书本、隔板或对面墙。
            far[through], hit[through] = cast(self.model, data, eye, direction[through], SOLID)
        # 镜像必须沿原方向，量程是从光心到虚像的光程。限制在另一面的实际边界内。
        for pane, other in ((self.partition, self.window), (self.window, self.partition)):
            i = np.flatnonzero((hit == pane) & (p > .952))
            if not len(i):
                continue
            g = self.model.geom(other)
            y = data.geom_xpos[other, 1]
            virtual = 2 * (eye[1] + far[i]*direction[i, 1]) - y
            dist = (virtual - eye[1]) / direction[i, 1]
            dx, _, dz = (eye + dist[:, None] * direction[i] - data.geom_xpos[other]).T
            good = (dist > far[i]) & (np.abs(dx) <= g.size[0]) & (np.abs(dz) <= g.size[2])
            far[i[good]] = dist[good]
        y = eye[1] + far * direction[:, 1]
        i = np.flatnonzero((hit == self.floor) & (y < -2.75) & (y > -4.35) & (p < .06))
        far[i] += self.laser.uniform(.08, .18, len(i)) / np.maximum(-direction[i, 2], .01)

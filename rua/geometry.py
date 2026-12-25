"""坐标与相机几何。

地图系：x、y 为水平面，z 向上，米。机身系：x 前、y 左、z 上。相机系：OpenCV 约定，x 右、y 下、z 前。
T_a_b 表示把 b 系的点变到 a 系的 4×4 矩阵。
"""
import math

import numpy as np

CAMERA_AXES = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])   # 相机系 → 机身系（水平朝前）


def rotation(roll=0., pitch=0., yaw=0.):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], float)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], float)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], float)
    return rz @ ry @ rx


def rigid(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def invert(T):
    R = T[:3, :3].T
    return rigid(R, -R @ T[:3, 3])


def apply(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_of(pose):
    if "yaw" in pose:
        return pose["yaw"]
    x, y = pose.get("q_x", 0.), pose.get("q_y", 0.)
    z, w = pose.get("q_z", 0.), pose.get("q_w", 1.)
    return math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))


class Camera:
    """头部相机的名义模型。主点取图像中心，低头角单独给出。"""

    def __init__(self, geometry):
        self.g = geometry

    def intrinsics(self, width, height, focal=None):
        if "d435_color" in self.g:
            lens = self.g["d435_color"]
            return np.array([[lens["fx"], 0., lens["ppx"] + .5], [0., lens["fy"], lens["ppy"] + .5], [0., 0., 1.]]) * [
                [width / lens["width"]], [height / lens["height"]], [1]]
        f = focal or self.g["focal_ratio"] * width
        return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.]])

    def in_map(self, frame, floor_z=0.):
        """由机身在地图里的 x、y、yaw（以及可用时的 roll、pitch）得到 T_map_cam。"""
        g = self.g
        body = rotation(frame.get("roll", 0.), frame.get("pitch", 0.), frame["yaw"])
        height = g.get("body_height", g["camera_height"])               # 镜头跟着机身一起倾斜，绕机身原点转
        if "body_from_camera" in g:
            return rigid(body, [frame["x"], frame["y"], frame.get("z", floor_z + height)]) @ np.array(g["body_from_camera"])
        arm = np.array([g["camera_forward"], g.get("camera_left", 0.), g["camera_height"] - height])
        lens = np.array([frame["x"], frame["y"], frame.get("z", floor_z + height)]) + body @ arm    # 走动时机身有起伏，量过就用量过的
        return rigid(body @ rotation(pitch=math.radians(g["camera_pitch_deg"])) @ CAMERA_AXES, lens)

    def view_limits(self, width, height):
        """能看到的最高、最低仰角（弧度）和水平半角。"""
        f = self.g["focal_ratio"] * width
        pitch = math.radians(self.g["camera_pitch_deg"])
        half = math.atan2(height / 2, f)
        return half - pitch, -half - pitch, math.atan2(width / 2, f)


def project(points, T_map_cam, K, width, height, near=0.15, far=15.):
    """地图点 → (点序号, u, v, 深度)，只保留画面内的点。"""
    local = apply(invert(T_map_cam), points)
    z = local[:, 2]
    keep = np.flatnonzero((z > near) & (z < far))
    local, z = local[keep], z[keep]
    u = K[0, 0] * local[:, 0] / z + K[0, 2]
    v = K[1, 1] * local[:, 1] / z + K[1, 2]
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return keep[inside], u[inside], v[inside], z[inside]


def visible(points, T_map_cam, K, width, height, cell=8, slack=0.25):
    """project() 加一个粗 z-buffer，去掉被前面的墙或桌子挡住的点。"""
    index, u, v, z = project(points, T_map_cam, K, width, height)
    if not len(index):
        return index, u, v, z
    cols = math.ceil(width / cell)
    rows = math.ceil(height / cell)
    slot = (v // cell).astype(int) * cols + (u // cell).astype(int)
    nearest = np.full(rows * cols, np.inf)
    np.minimum.at(nearest, slot, z)
    grid = nearest.reshape(rows, cols)
    # 稀疏点云会漏光，所以取 3×3 邻域里的最近深度。
    padded = np.pad(grid, 1, constant_values=np.inf)
    grid = np.min([padded[1 + dy:rows + 1 + dy, 1 + dx:cols + 1 + dx]
                   for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
    keep = z <= grid.ravel()[slot] * (1 + slack * 0.4) + slack
    return index[keep], u[keep], v[keep], z[keep]


def backproject(depth, K, T_map_cam, mask=None):
    """深度图 → 地图系点。depth 是沿光轴的距离。"""
    rows, cols = np.nonzero(mask if mask is not None else depth > 0)
    z = depth[rows, cols].astype(float)
    local = np.stack([(cols + .5 - K[0, 2]) * z / K[0, 0], (rows + .5 - K[1, 2]) * z / K[1, 1], z], 1)
    return apply(T_map_cam, local), rows, cols


def bearing(source, target):
    return math.atan2(target[1] - source[1], target[0] - source[0])

"""给 ROS 2 用的补充：关节角、坐标系和机器人模型。

原厂话题本来就能被 ROS 2 直接看到。这里另加的 /tf 和 /joint_states 真狗上没有，RUA 也不读它们，只为 RViz 等工具能直接用。
python -m rua.world.ros  打印机器人模型（URDF）。
"""
import math
from dataclasses import dataclass
from xml.sax.saxutils import quoteattr

import cyclonedds.idl.annotations as annotate
import mujoco
import numpy as np
from cyclonedds.idl import IdlStruct
from cyclonedds.idl.types import float64, sequence
from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import Quaternion_, Vector3_
from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_

from rua.native.driver import MOUNT, compose, inverse

from ..room import ASSETS, build


@dataclass
@annotate.final
@annotate.autoid("sequential")
class JointState_(IdlStruct, typename="sensor_msgs.msg.dds_.JointState_"):
    header: Header_
    name: sequence[str]
    position: sequence[float64]
    velocity: sequence[float64]
    effort: sequence[float64]


@dataclass
@annotate.final
@annotate.autoid("sequential")
class Transform_(IdlStruct, typename="geometry_msgs.msg.dds_.Transform_"):
    translation: Vector3_
    rotation: Quaternion_


@dataclass
@annotate.final
@annotate.autoid("sequential")
class TransformStamped_(IdlStruct, typename="geometry_msgs.msg.dds_.TransformStamped_"):
    header: Header_
    child_frame_id: str
    transform: Transform_


@dataclass
@annotate.final
@annotate.autoid("sequential")
class TFMessage_(IdlStruct, typename="tf2_msgs.msg.dds_.TFMessage_"):
    transforms: sequence[TransformStamped_]


def urdf():
    """把 MuJoCo 用的同一只狗写成 URDF，不另外维护一份模型。"""
    spec = mujoco.MjSpec.from_file(str(ASSETS / "go2/go2.xml"))
    colors = {m.name: m.rgba for m in spec.materials}

    def numbers(values):
        return quoteattr(" ".join("%.6g" % v for v in values))

    def origin(pos, quat):
        w, x, y, z = np.array(quat) / np.linalg.norm(quat)
        rpy = (math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), math.asin(max(-1, min(1, 2 * (w * y - z * x)))),
               math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        return "<origin xyz=%s rpy=%s/>" % (numbers(pos), numbers(rpy))
    out = ['<robot name="go2">']
    for body in spec.bodies[1:]:
        out.append("<link name=%s>" % quoteattr(body.name))
        for geom in body.geoms:
            if geom.type == mujoco.mjtGeom.mjGEOM_MESH and geom.contype == 0:
                out.append("<visual>%s<geometry><mesh filename=%s/></geometry><material name=%s><color rgba=%s/></material></visual>" % (
                    origin(geom.pos, geom.quat), quoteattr("file://%s/go2/assets/%s.obj" % (ASSETS, geom.meshname)),
                    quoteattr(geom.material), numbers(colors[geom.material])))
        out.append("</link>")
        for joint in body.joints:
            if joint.type == mujoco.mjtJoint.mjJNT_HINGE:
                out.append('<joint name=%s type="revolute">%s<parent link=%s/><child link=%s/><axis xyz=%s/>'
                           '<limit lower="%.4f" upper="%.4f" effort="45" velocity="30"/></joint>' % (
                               quoteattr(joint.name), origin(body.pos, body.quat), quoteattr(body.parent.name),
                               quoteattr(body.name), numbers(joint.axis), *joint.range))
    out.append('<link name="lidar"/><joint name="lidar" type="fixed"><origin xyz=%s rpy="0 0 1.5707963"/><parent link="base"/>'
               '<child link="lidar"/></joint></robot>' % numbers(MOUNT))
    return "\n".join(out)


class Extras:
    """/joint_states 和 /tf：map → odom → base。没有地图时 map 与 odom 重合。"""

    def __init__(self, dog, publisher):
        self.dog = dog
        model = build()
        self.names = [model.joint(i).name for i in range(1, 13)]
        self.joints, self.frames = publisher("rt/joint_states", JointState_), publisher("rt/tf", TFMessage_)
        self.joints.Init()
        self.frames.Init()

    @staticmethod
    def frame(head, child, x, y, z, roll=0., pitch=0., yaw=0.):
        cr, sr, cp, sp, cy, sy = (f(a / 2) for a in (roll, pitch, yaw) for f in (math.cos, math.sin))
        return TransformStamped_(head, child, Transform_(Vector3_(float(x), float(y), float(z)), Quaternion_(
            sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)))

    def publish(self, odom, stamp):
        dog = self.dog
        body = dog.body
        self.joints.Write(JointState_(Header_(stamp, ""), self.names, [float(v) for v in body[7:19]],
                                      [float(v) for v in body[25:37]], []))
        offset = (0., 0., 0.)
        if dog.mapping or dog.relocated:
            offset = compose(compose(inverse(dog.origin), (dog.x, dog.y, dog.yaw)), inverse((odom.x, odom.y, odom.yaw)))
        self.frames.Write(TFMessage_([
            self.frame(Header_(stamp, "map"), "odom", offset[0], offset[1], -dog.level, 0., 0., offset[2]),
            self.frame(Header_(stamp, "odom"), "base", odom.x, odom.y, odom.z, odom.roll, odom.pitch, odom.yaw)]))

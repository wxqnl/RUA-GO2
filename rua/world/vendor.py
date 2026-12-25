"""冒充原厂服务：用真的宇树 SDK 在回环网卡上应答 slam_operate / sport / videohub 并发布话题。

背后的狗可以是轻量模拟（rua.native.fake.FakeDog，自动测试用），也可以是 MuJoCo 里的狗（rua.world.dog.SimDog）。
只允许回环网卡，绝不能在能连到真狗的网卡上运行。
"""
import json
import time

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.builtin_interfaces.msg.dds_ import Time_
from unitree_sdk2py.idl.default import (geometry_msgs_msg_dds__PoseStamped_, unitree_go_msg_dds__LowState_,
                                        unitree_go_msg_dds__SportModeState_, unitree_go_msg_dds__WirelessController_)
from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import PoseStamped_
from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_, PointField_
from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_, String_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_, SportModeState_, WirelessController_
from unitree_sdk2py.rpc.server import Server

from rua.geometry import rotation
from rua.native.driver import GESTURES, Refused, dds_domain

LOOPBACK = "lo", "lo0"
SPORT = {"hello": 1016, "stretch": 1017, "sit": 1009, "rise-sit": 1010, "dance-1": 1022, "dance-2": 1023,
         "stand-up": 1004, "lie-down": 1005, "recover": 1006, "content": 1020, "scrape": 1029, "heart": 1036}
assert set(SPORT) == set(GESTURES)
ASK, TOLD = "rt/rua_world/ask", "rt/rua_world/told"        # 真狗上没有：只用来让模拟的人拿遥控器带狗走


def stamp():
    now = time.time()
    return Time_(int(now), int(now % 1 * 1e9))


def cloud(points, frame):
    """按 XT16 驱动的样子多带强度、环号字段。"""
    n = len(points)
    table = np.zeros((n, 32), np.uint8)
    table[:, 0:12] = points.astype("<f4").copy().view(np.uint8).reshape(n, 12)
    fields = [PointField_("x", 0, 7, 1), PointField_("y", 4, 7, 1), PointField_("z", 8, 7, 1),
              PointField_("intensity", 16, 7, 1), PointField_("ring", 20, 4, 1)]
    data = table.tobytes()
    return PointCloud2_(Header_(stamp(), frame), 1, n, fields, False, 32, len(data), list(data), False)


class Never:
    """FakeDog 的 tour 会看 driver.halt，这里由 ask 话题控制。"""

    def __init__(self):
        self.on = False

    def is_set(self):
        return self.on

    def clear(self):
        self.on = False


class Vendor:
    """把狗的回调转成 DDS 报文，把 RPC 转给狗。"""

    def __init__(self, dog, interface):
        if interface not in LOOPBACK:
            raise SystemExit("只能在回环网卡上运行")
        ChannelFactoryInitialize(dds_domain(interface), interface)
        self.dog = dog
        kinds = {"rt/slam_info": String_, "rt/slam_key_info": String_, "rt/sportmodestate": SportModeState_,
                 "rt/lowstate": LowState_, "rt/unitree/slam_lidar/points": PointCloud2_,
                 "rt/unitree/slam_mapping/points": PointCloud2_, "rt/utlidar/cloud_deskewed": PointCloud2_,
                 "rt/utlidar/robot_pose": PoseStamped_, "rt/wirelesscontroller": WirelessController_, TOLD: String_,
                 "rt/rua_world/motion": String_}
        self.out = {}
        for topic, kind in kinds.items():
            self.out[topic] = ChannelPublisher(topic, kind)
            self.out[topic].Init()
        self.halt, self.closed = Never(), Never()
        self.odom, self.battery, self.told = None, 0, 0.
        self.extras, self.count = None, 0             # MuJoCo 仿真另发 /tf 和 /joint_states，见 ros 目录

    def serve(self):
        dog = self.dog

        def slam(api):
            def handler(text):
                try:
                    dog.slam(api, json.loads(text)["data"], 5)
                except Refused as error:
                    return 0, json.dumps({"succeed": False, "errorCode": 507, "info": str(error), "data": {}})
                return 0, json.dumps({"succeed": True, "errorCode": 0, "info": "ok", "data": {}})
            return handler

        def move(text):
            p = json.loads(text)
            return dog.move(p["x"], p["y"], p["z"]), ""

        def pause(text):
            dog.pause_nav()
            return 0, json.dumps({"succeed": True, "errorCode": 0, "info": "ok", "data": {}})

        slam_server = Server("slam_operate")
        slam_server._SetApiVersion("1.0.0.1")
        for api in (1801, 1802, 1804, 1102, 1901):
            slam_server._RegistHandler(api, slam(api), False)
        slam_server._RegistHandler(1201, pause, False)
        sport = Server("sport")
        sport._SetApiVersion("1.0.0.1")
        sport._RegistHandler(1008, move, False)
        sport._RegistHandler(1003, lambda text: (dog.stop_move(), ""), False)
        sport._RegistHandler(1002, lambda text: (dog.balance(), ""), False)
        for name, api in SPORT.items():
            sport._RegistHandler(api, lambda text, name=name: (dog.gesture(name), ""), False)
        video = Server("videohub")
        video._SetApiVersion("1.0.0.1")
        video._Server__apiBinarySet = set()           # SDK 814556d 把它误写成字典，注册二进制接口会报错
        video._RegistBinaryHandler(1001, lambda data: (0, list(dog.image())), False)
        def device(service, version, api, name, field, kind):
            def set_value(text):
                value = json.loads(text).get(field)
                if type(value) is not kind or (name == "light" and not 0 <= value <= 10):
                    return 3104, ""
                return dog.device(name, value)[0], ""

            def get_value(text):
                code, value = dog.device(name)
                return code, json.dumps({field: value})

            server = Server(service)
            server._SetApiVersion(version)
            server._RegistHandler(api, set_value, False)
            server._RegistHandler(api+1, get_value, False)
            return server

        vui = device("vui", "1.0.0.1", 1005, "light", "brightness", int)
        avoid = device("obstacles_avoid", "1.0.0.2", 1001, "avoid", "enable", bool)
        def velocity(text):
            p = json.loads(text)
            if p["mode"] != 0:
                return 3104, ""
            return dog.avoid_move(p["x"], p["y"], p["yaw"]), ""

        def remote(text):
            return dog.remote(json.loads(text)["is_remote_commands_from_api"]), ""

        avoid._RegistHandler(1003, velocity, False)
        avoid._RegistHandler(1004, remote, False)
        self.servers = slam_server, sport, video, vui, avoid
        for server in self.servers:
            server.Start()
        self.ask = ChannelSubscriber(ASK, String_)
        self.ask.Init(self.asked, 5)
        dog.start(self)
        return self

    def asked(self, message):
        """在 SDK 的回调线程里运行：stop 要能打断正在进行的 tour，所以另开线程。"""
        import threading
        if message.data == "stop":
            self.halt.on = True
        elif message.data.split()[0] in ("tour", "home"):
            threading.Thread(target=self.play, args=(message.data,), daemon=True).start()

    def play(self, key):
        self.halt.clear()
        data = error = None
        try:
            data = getattr(self.dog, key.split()[0])(self)
        except Refused as problem:
            error = str(problem)
        self.on_sticks(0., 0., 0.)
        self.out[TOLD].Write(String_(json.dumps({"key": key, "error": error, "data": data})))

    # 狗的回调

    def on_battery(self, percent):
        self.battery = percent

    def on_sticks(self, forward, left, turn):
        state = unitree_go_msg_dds__WirelessController_()
        state.lx, state.ly, state.rx = float(-left), float(forward), float(-turn)
        self.out["rt/wirelesscontroller"].Write(state)

    def on_slam(self, message, t):
        key = message["type"] == "task_result"
        self.out["rt/slam_key_info" if key else "rt/slam_info"].Write(String_(json.dumps(message)))

    def on_odom(self, odom):
        state = unitree_go_msg_dds__SportModeState_()
        state.position = [odom.x, odom.y, odom.z]
        state.imu_state.rpy = [odom.roll, odom.pitch, odom.yaw]
        self.out["rt/sportmodestate"].Write(state)
        pose = geometry_msgs_msg_dds__PoseStamped_()
        pose.header = Header_(stamp(), "odom")
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = odom.x, odom.y, odom.z
        q = pose.pose.orientation
        cr, sr, cp, sp, cy, sy = (float(f(a / 2)) for a in (odom.roll, odom.pitch, odom.yaw) for f in (np.cos, np.sin))
        q.w, q.x = cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy
        q.y, q.z = cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy
        self.out["rt/utlidar/robot_pose"].Write(pose)
        self.out["rt/rua_world/motion"].Write(String_(json.dumps(self.dog.feedback())))
        self.odom = odom
        self.count += 1
        if self.extras and self.count % 2 == 0:
            self.extras.publish(odom, pose.header.stamp)
        if time.monotonic() - self.told > .5:
            self.told = time.monotonic()
            low = unitree_go_msg_dds__LowState_()
            low.bms_state.soc = self.battery
            self.out["rt/lowstate"].Write(low)

    def on_lidar(self, points, t):
        self.out["rt/unitree/slam_lidar/points"].Write(cloud(points, "lidar"))

    def on_mapped(self, points, t):
        self.out["rt/unitree/slam_mapping/points"].Write(cloud(points, "map"))

    def on_chin(self, body, t):
        o = self.odom
        if o:
            self.out["rt/utlidar/cloud_deskewed"].Write(
                cloud(body @ rotation(o.roll, o.pitch, o.yaw).T + np.array([o.x, o.y, o.z]), "odom"))

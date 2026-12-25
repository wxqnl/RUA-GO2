"""建图只排除这一圈自身覆盖的回波。全程内存测试，不连接设备。"""
import base64
import math
import tempfile
import unittest

import numpy as np

from rua.config import Config
from rua.floor import FREE, LOW, Floor
from rua.native.driver import moved
from rua.native.robot import NativeRobot
from rua.space import LiveGrid, Rooms


class EchoFilter(unittest.TestCase):
    def test_rotating_body_and_pole(self):
        for yaw in (0., math.pi / 2, -2.37, math.pi):
            with tempfile.TemporaryDirectory() as home, self.subTest(yaw=yaw):
                r = NativeRobot(Config(home), fake=True)
                r.live, r.scanning, r.cells, r.shot = {"seq": 0}, True, {}, None
                r.rays, r.sweeps, r.grid = [], [], LiveGrid()
                r.grid.leveled = True
                pose = (1.125, -1.725, yaw)
                # 同一圈有机背、支架、前方杆、侧方杆、机身上方横杆和地面。
                body = np.array([[-.18, .11, .09], [.32, -.12, .04], [.17, 0., .145],
                                 [.44, 0., .02], [0., .19, .04], [.1, 0., .20], [0., 0., -.275]])
                xyz = moved(body, pose)
                raw = np.repeat(np.rint(xyz / .005).astype("<i2"), 360, axis=0)
                msg = dict(origin=pose, xyz=base64.b64encode(raw.tobytes()).decode(), grain=.005, t=1.)
                r.cloud(msg)
                self.assertEqual(len(r.rays[0]), 1440)
                np.testing.assert_allclose(r.rays[0][::360, 2:], xyz[3:], atol=.0026)
                r.cloud(msg)
                saved, _ = r.chart(np.empty((0, 3)), np.vstack(r.rays), [])
                for floor in (r.sketch(), saved):
                    self.assertLess(floor.value(*xyz[0, :2]), LOW)
                    for p in r.rays[0][::360][:3]:
                        self.assertGreaterEqual(floor.value(*p[2:4]), LOW)
                msg["xyz"] = base64.b64encode(raw[:1080].tobytes()).decode()
                r.cloud(msg)
                self.assertEqual(len(r.rays), len(r.sweeps))
                self.assertEqual(len(r.rays), 2)

    def test_no_blind_deletion(self):
        # 同一格上只有近回波且反复穿过才可以删，远处也打中过则不删。
        path = [(.025, .025), (.075, .025)]
        for distance, passed, expected in ((.3, 0, LOW), (.3, 60, FREE), (.6, 60, LOW)):
            grid = LiveGrid()
            grid.floor_z, grid.leveled = 0., True
            grid.add((.025 + distance, .025), np.tile([.025, .025, .38], (4, 1)))
            grid.past[1, 600, 600] = passed
            self.assertEqual(grid.floor(path).value(.025, .025), expected)

    def test_room_center_ignores_thin_extension(self):
        cells = np.zeros((50, 85), np.uint8)
        cells[3:30, 5] = FREE
        cells[25:45, 5:46] = FREE
        floor = Floor.of(cells, .1, (0., 0.), -.277)
        rooms = Rooms({"rooms": [dict(id="r1", x=.55, y=.35, explored=True)]}).update(floor)
        room = rooms.get("r1")
        self.assertTrue(floor.safe[floor.index(room["x"], room["y"])])
        self.assertEqual(rooms.at(2., 3.), "r1")

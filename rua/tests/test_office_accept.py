"""在内存中检验判分器，从不发请求或启动模拟器。"""
import contextlib
import io
import math
import unittest
from unittest.mock import Mock, patch

from rua.world.office_accept import CONTINUE, FIRST, Dialogue, Judge, RETURN


class AcceptanceTest(unittest.TestCase):
    def setUp(self):
        out = contextlib.redirect_stdout(io.StringIO())
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)
        self.p = dict(x=-.04, y=-1., z=.31, yaw=-math.pi/2, age=.01, walking=False, contacts=0,
                      layout="office", doors="open", noise=False)
        self.j = Judge.__new__(Judge)
        self.j.mode, self.j.url = "open", "mock"
        self.j.origin = dict(x=0, y=0, yaw=0, z=.31)
        self.j.error = None
        self.j.path = [dict(x=1., y=-3.6)]
        self.j.read = Mock(side_effect=lambda: self.p)
        self.scene = dict(map="floor", id="scene", generation="new", frames=3, waiting=0,
                          rooms=[dict(id="r", x=.1, y=.1, name="办公室", explored=True)],
                          doors=[dict(x=1.5, y=-4.6)], recon=dict(method="vggt", device="cuda", frames=3, mesh=True),
                          objects=[dict(id="o1", label="笔记本电脑", x=-.04, y=-1.96, room="r")])
        self.f = dict(floor_z=-.31)
        self.go = [("go_to", {"target": "o1", "purpose": s}) for s in ("view", "arrive")]
        self.rebuild = self.steps(self.scene)

    def steps(self, scene):
        return [("explore", {}), ("reconstruct", dict(scene["recon"], scene=scene["id"], total=scene["frames"],
                generation=scene["generation"], objects={o["id"]: o["label"] for o in scene["objects"]}))]

    def test_stage_sums_published_batches_but_rejects_gaps_and_lost_ids(self):
        old = dict(self.scene, generation="previous", frames=119)
        mid = dict(self.scene, generation="first", frames=347, recon=dict(self.scene["recon"], frames=228))
        end = dict(self.scene, frames=348, recon=dict(self.scene["recon"], frames=1))
        calls = self.steps(mid) + self.steps(end)
        self.j.check_generation(end, calls, self.f, old)
        for bad in (dict(scene="other"), dict(generation="new"), dict(device="cpu"), dict(fallback=True),
                    dict(frames=227), dict(total=346), dict(objects={}), dict(objects={"o1": "盆栽"})):
            with self.assertRaises(RuntimeError, msg=bad):
                self.j.check_generation(end, [calls[0], ("reconstruct", dict(calls[1][1], **bad)), *calls[2:]], self.f, old)
        for steps in (calls[2:], calls[:2], calls + calls[2:], [calls[0]], [calls[0], ("reconstruct", None)]):
            with self.assertRaises(RuntimeError):
                self.j.check_generation(end, steps, self.f, old)

    def test_guards_and_failed_sensor(self):
        self.assertEqual(RETURN, "帮我到办公室的笔记本电脑旁边")
        with self.assertRaises(RuntimeError):
            Dialogue(18863)
        for c in (dict(contacts=1), dict(age=2.), dict(layout="rooms"), dict(doors="photo"), dict(noise=True)):
            with patch("rua.world.office_accept.get", return_value=dict(self.p, **c)), self.assertRaises(RuntimeError):
                Judge.read(self.j)

    def test_frame_and_cuda(self):
        self.assertEqual(self.j.rebuilt(self.scene, self.rebuild, self.f), {"o1"})
        self.j.origin.update(x=1.25, y=-.35, yaw=math.pi/2)
        x, y = self.j.world(dict(x=-1.61, y=1.29))
        self.assertAlmostEqual(x, -.04)
        self.assertAlmostEqual(y, -1.96)
        for bad in (dict(device="cpu"), dict(method="lidar"), dict(mesh=False), dict(fallback="失败")):
            with self.assertRaises(RuntimeError):
                self.j.rebuilt(dict(self.scene, recon=dict(self.scene["recon"], **bad)), self.rebuild, self.f)

    def test_returned_to_corridor_before_second_reconstruction(self):
        self.j.path.append(dict(x=1., y=-8.))
        self.p.update(x=1., y=-3.6)
        previous = dict(self.scene, generation="old")
        with self.assertRaisesRegex(RuntimeError, "第二次重建结束时"):
            self.j.rebuilt(dict(self.scene, frames=6), self.steps(dict(self.scene, frames=6)), self.f, previous)

    def test_continue_once_requires_honest_coverage_and_another_cuda_generation(self):
        self.j.continues = 0
        half = dict(self.scene, generation="partial",
                    rooms=[dict(self.scene["rooms"][0], explored=False, partial=True)])
        full = dict(self.scene, frames=6)
        answer = "办公室（r）只看了一部分，还没看完，主要还要核对地图上这一区域的左侧。要继续把没看完的地方看完吗？"
        for text in ("已经全部看完", "还没看完。要继续把没看完的地方看完吗？",
                     answer.replace("（r）", "（r2）"), answer.split("。")[0]):
            task = Mock(return_value=(half, self.steps(half), self.f, text))
            with self.assertRaises(RuntimeError):
                self.j.stage(task, FIRST)
            task.assert_called_once_with(FIRST)
        for second in (half, self.scene, dict(full, recon=dict(full["recon"], device="cpu")), full):
            task = Mock(side_effect=[(half, self.steps(half), self.f, answer), (second, self.steps(second), self.f, "完成")])
            if second is full:
                self.assertEqual(self.j.stage(task, FIRST)[1], {"o1"})
            else:
                with self.assertRaises(RuntimeError):
                    self.j.stage(task, FIRST)
            self.assertEqual(task.call_count, 2)
            self.assertEqual(task.call_args.args[0], CONTINUE)
        self.assertEqual(self.j.continues, 4)

    def test_first_contact_logged_before_failure(self):
        log = io.StringIO()
        with patch("rua.world.office_accept.get", return_value=dict(self.p, contacts=1)), self.assertRaises(RuntimeError):
            Judge.read(self.j, log)
        self.assertIn('"contacts": 1', log.getvalue())

    def test_noise_and_room_limits(self):
        self.j.mode = "noise"
        with self.assertRaises(RuntimeError):
            self.j.check(self.scene, dict(floor_z=-.341))
        with self.assertRaises(RuntimeError):
            self.j.check(dict(self.scene, rooms=self.scene["rooms"]*4), self.f)
        for x, y in ((21., 3.), (.9, .1)):
            rooms = self.scene["rooms"] + [dict(id="r2", name=None, x=x, y=y)]
            with self.assertRaises(RuntimeError):
                self.j.check(dict(self.scene, rooms=rooms), self.f)

    def test_return_requires_matching_target_and_verification(self):
        def score(a):
            self.j.returned(self.scene, a, self.f, self.scene, {"o1"})
        score(self.go)
        for calls in (self.go[1:], [self.go[0], ("go_to", {"target": "o2"})]):
            with self.assertRaises(RuntimeError):
                score(calls)
        for changes in (dict(walking=True), dict(y=-.65), dict(yaw=0.)):
            with patch.dict(self.p, changes), self.assertRaises(RuntimeError):
                score(self.go)

    def test_no_squeezing_and_no_invented_wall(self):
        self.p.update(x=1.4, y=-3.6)
        def score(s="门缝太窄，请帮忙开门"):
            self.j.photo(self.scene, [], self.f, s)
        score()
        for text in ("有墙", "太窄", "请开门"):
            with self.assertRaises(RuntimeError):
                score(text)
        with patch.dict(self.scene, doors=[]), self.assertRaises(RuntimeError):
            score()
        self.j.path.append(dict(x=1.5, y=-4.56))
        with self.assertRaises(RuntimeError):
            score()


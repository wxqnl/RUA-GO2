"""狗的身体：MuJoCo 物理和行走策略。单独一个进程，按真实时间走，别的进程再忙也不会让狗摔倒。

行走用 rl_sar 公开的 Go2 策略（https://github.com/fan-ziqi/rl_sar ，Apache-2.0），输入速度指令，输出 12 个关节目标，
关节力矩由 PD 算出并按电机上限截断。站立和内置动作是关节插值。真机上这一层是宇树自己的运控。
"""
import math
import time

import mujoco
import numpy as np

from .room import ASSETS, build

DT, DECIMATION = .002, 10                     # 物理 500 Hz，策略 50 Hz
LIMIT = np.array([23.7, 23.7, 45.43] * 4)
STAND = np.array([0., .8, -1.5] * 4)          # 关节按 FL FR RL RR 排列；这也是策略的零位
SDK = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]  # 策略按 FR FL RR RL 排列
SCALE = np.array([.125, .25, .25] * 4)
SIT = np.array([.05, .75, -1.35, -.05, .75, -1.35, .1, 2.15, -2.6, -.1, 2.15, -2.6])
BOW = np.array([.1, 1.65, -2.6, -.1, 1.65, -2.6, .1, .85, -1.25, -.1, .85, -1.25])


def paw(lift, side=0.):
    pose = SIT.copy()
    pose[3:6] = -.1 + side, .75 - lift * 1.7, -1.35 + lift * .3
    return pose


DOWN = np.array([.10, 1.37, -2.68, -.10, 1.37, -2.68] * 2)
DIP = np.array([.05, 1.22, -2.25, -.05, 1.22, -2.25] * 2)


def sway(side):
    return STAND + np.array([.18 * side, .14, -.26] * 4)


# 仿真自己的关节编排，不代表原厂动作的轨迹或时长。
# 动作：依次过渡到各姿势，(姿势, 用时, 停留)
MOVES = {"hello": [(SIT, 1.2, .4), *[(paw(.9, s), .35, 0.) for s in (-.25, .25, -.25, .25)], (SIT, .6, .2), (STAND, 1.4, .2)],
         "stretch": [(BOW, 1.2, 1.), (STAND, 1.2, .2)], "sit": [(SIT, 1.4, .2)], "rise-sit": [(STAND, 1.4, .2)],
         "lie-down": [(DOWN, 1.6, .35)], "stand-up": [(STAND, 1.6, .3)],
         "dance-1": [(sway(i), .55, .05) for i in (1, -1, 1, -1)] + [(STAND, .7, .2)],
         "dance-2": [(p, .52, .05) for p in (DIP, STAND, sway(1), DIP, STAND, sway(-1), STAND)],
         "scrape": [(p, .85, .15) for p in (BOW, STAND, BOW, STAND)]}
POSTURES = ("unknown", "standing", "sitting", "lying")


class Body:
    def __init__(self, x=0., y=0., yaw=0.):
        import torch
        torch.set_num_threads(1)
        self.torch = torch
        self.policy = torch.jit.load(str(ASSETS / "policy/policy/go2/robot_lab/policy.pt"), map_location="cpu").eval()
        self.model = build()
        self.data = mujoco.MjData(self.model)
        # 物理引擎的接触只供验收使用，控制和传感器不读这些计数。
        self.obstacles = np.isin(self.model.geom_group, (1, 4))
        self.obstacles[self.model.geom("floor").id] = False
        self.place(x, y, yaw)

    def place(self, x, y, yaw):
        """放到指定位置，等它重新站稳。"""
        mujoco.mj_resetData(self.model, self.data)
        self.touching, self.hits = False, 0
        self.data.qpos[:7] = x, y, .33, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)
        self.data.qpos[7:19] = self.target = self.last = STAND.copy()
        self.action = np.zeros(12)
        self.command = np.zeros(3)
        self.smooth, self.trim = np.zeros(3), np.zeros(3)
        self.walking = False
        self.idle = 99.
        self.script, self.blend = [], None
        self.pose = STAND
        for _ in range(500):
            self.step()

    @property
    def t(self):
        return self.data.time

    def yaw(self):
        w, x, y, z = self.data.qpos[3:7]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def local(self, v):
        out = np.zeros(3)
        mujoco.mju_rotVecQuat(out, np.asarray(v, float), self.data.qpos[3:7] * [1, -1, -1, -1])
        return out

    def upright(self):
        return -self.local([0, 0, -1])[2] > .5

    def gesture(self, name):
        if self.walking or self.script or name not in MOVES:
            return False
        self.script = list(MOVES[name])
        return True

    def cancel(self):
        # 急停取消后续节拍，平滑收脚；已经趴好、坐好时保持原姿态。
        if self.script or self.blend:
            self.script.clear()
            self.blend = self.target.copy(), STAND, 0., 1.25, .2

    def posture(self):
        if self.script or self.blend or self.walking:
            return "unknown"
        height = self.data.qpos[2]
        tilt = math.acos(np.clip(-self.local([0, 0, -1])[2], -1., 1.))
        v = self.data.qvel[:6]
        if np.linalg.norm(v[:3]) > .035 or np.linalg.norm(v[3:]) > .12:
            return "unknown"
        if self.pose is STAND and .245 < height < .36 and tilt < .16:
            return "standing"
        if self.pose is DOWN and .07 < height < .17 and tilt < .18:
            return "lying"
        if self.pose is SIT and .15 < height < .30 and .22 < tilt < .83:
            return "sitting"
        return "unknown"

    def go(self, vx, vy, wz):
        self.command = np.clip([vx, vy, wz], [-.8, -.4, -1.2], [.8, .4, 1.2])

    def think(self):
        """50 Hz：决定关节目标。"""
        dt = DT * DECIMATION
        moving = np.abs(self.command).max() > .02
        self.idle = 0. if moving else self.idle + dt
        self.smooth += np.clip(self.command - self.smooth, -2. * dt, 2. * dt)
        # 策略的实际速度和指令差一成左右，用机身速度做积分补偿，像真机运控一样跟得上指令
        actual = np.append(self.local(self.data.qvel[:3])[:2], self.data.qvel[5])
        self.trim = np.clip(self.trim + (self.smooth - actual) * 1.5 * dt, -.3, .3)\
            if self.walking and moving else self.trim * .9
        if moving and not self.walking and not self.script and np.allclose(self.pose, STAND):
            self.walking, self.action = True, np.zeros(12)
        elif self.walking and self.idle > .8:                 # 停稳后换成站立，不原地踏步
            self.walking = False
            self.blend = self.data.qpos[7:19].copy(), STAND, 0., .4, 0.
        if self.walking:
            d = self.data
            now = np.concatenate([d.qvel[3:6] * .25, self.local([0, 0, -1]), self.smooth + self.trim,
                                  (d.qpos[7:19] - STAND)[SDK], d.qvel[6:18][SDK] * .05, self.action[SDK]])
            with self.torch.inference_mode():
                out = self.policy(self.torch.from_numpy(now.astype(np.float32)[None]))[0].numpy()
            self.action = out.astype(float).clip(-100, 100)[SDK]
            self.target = STAND + self.action * SCALE
            self.gain = 20., .5
            return
        if self.blend is None and self.script:
            pose, take, hold = self.script.pop(0)
            self.blend = self.target.copy(), pose, 0., take, hold
        if self.blend:
            start, end, done, take, hold = self.blend
            done += dt
            k = min(1., done / take)
            k = k * k * (3 - 2 * k)
            self.target = start + (end - start) * k
            self.pose = end
            self.blend = None if done > take + hold else (start, end, done, take, hold)
        else:
            self.target = self.pose
        self.gain = 70., 3.

    gain = 70., 3.
    ticks = 0

    def step(self):
        if self.ticks % DECIMATION == 0:
            self.think()
        self.ticks += 1
        kp, kd = self.gain
        d = self.data
        d.ctrl[:] = np.clip(kp * (self.target - d.qpos[7:19]) - kd * d.qvel[6:18], -LIMIT, LIMIT)
        mujoco.mj_step(self.model, d)
        contact = d.contact
        touching = bool(d.ncon and self.obstacles[contact.geom[contact.dist <= 0]].any())
        if touching and not self.touching:
            self.hits += 1
            i = np.flatnonzero((contact.dist <= 0) & self.obstacles[contact.geom].any(axis=1))[0]
            parts = [self.model.geom(g).name or self.model.body(self.model.geom_bodyid[g]).name
                     for g in contact.geom[i]]
            print("接触", self.hits, parts, "接触点", contact.pos[i], "机身", d.qpos[:3], flush=True)
        self.touching = touching


def main(state, order, lock, stop, start):
    """物理进程的主循环。state/order 是和传感器进程共享的数组。"""
    body = Body(*start)
    seen = carried = 0.
    base = time.monotonic() - body.t
    slow = 0
    while not stop.is_set():
        with lock:
            vx, vy, wz, until, serial, kind, moved = order[:7]
        if moved != carried:                                  # 操作者要求从起点重来
            carried = moved
            body.place(*start)
            base = time.monotonic() - body.t
        now = time.monotonic()
        body.go(*((vx, vy, wz) if now < until else (0., 0., 0.)))
        if serial != seen:
            seen = serial
            if kind < 0:
                body.cancel()
            else:
                body.gesture(list(MOVES)[int(kind)])
        for _ in range(DECIMATION):
            body.step()
        with lock:
            state[:19], state[19:37] = body.data.qpos[:19], body.data.qvel[:18]
            state[37], state[38], state[39] = now, float(body.walking), float(bool(body.script or body.blend))
            state[40] = slow
            state[41], state[42] = body.hits, carried
            state[43], state[44] = seen, POSTURES.index(body.posture())
        ahead = base + body.t - time.monotonic()
        if ahead > 0:
            time.sleep(ahead)
        elif ahead < -.1:                                     # 跟不上真实时间就认慢，不追赶
            slow += 1
            base -= ahead


if __name__ == "__main__":                                    # 走路测试：各种速度指令下的实际速度
    body = Body()
    print("站立", body.data.qpos[:3].round(3), "倾斜", body.upright())
    began, total = time.monotonic(), 0
    for command in [(.2, 0, 0), (.4, 0, 0), (.1, 0, 0), (0, 0, .6), (0, 0, -.3), (.2, 0, .3), (0, 0, 0), (0, .2, 0), (0, 0, 0)]:
        body.data.qpos[:2] = 0
        body.go(*command)
        for _ in range(500):
            body.step()
        a, ya, turned = body.data.qpos[:3].copy(), body.yaw(), 0.
        low = high = 0.
        for i in range(1000):
            body.step()
            turned += math.remainder(body.yaw() - ya, math.tau)
            ya = body.yaw()
            tilt = math.degrees(math.acos(min(1, -body.local([0, 0, -1])[2])))
            high = max(high, tilt)
        total += 1500
        moved = body.data.qpos[:3] - a
        print("指令", command, "实际 %.3f m/s %.3f rad/s" % (np.hypot(*moved[:2]) / 2, turned / 2), "高 %.3f 最大倾斜 %.1f°" % (body.data.qpos[2], high),
              "行走" if body.walking else "站立")
    print("快于实时 %.1f 倍" % (total * DT / (time.monotonic() - began)))
    for name in MOVES:
        body.gesture(name)
        for _ in range(4000):
            body.step()
        print(name, "机身高 %.3f" % body.data.qpos[2], "直立" if body.upright() else "倒了")

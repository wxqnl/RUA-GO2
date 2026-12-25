"""第一步的采集：在画面里找标定板，拿稳了自动拍，并提示下一张该放在哪。"""
import base64
import json
import threading
import time

import cv2
import numpy as np

from ..config import write_private
from . import board, lens

COLS, ROWS = 8, 5                       # 画面分成这么多格，每格都要有角点
NEED = 5                                # 每格至少这么多个角点
ENOUGH = 34                             # 至少拍这么多张
SURE = 6.                               # 焦距的标准差要小到这么多像素
STEADY = 2.5                            # 相邻两帧角点平均移动不超过这么多像素才算拿稳


def look(detectors, gray):
    """画面里的标定板：{编号: (角点编号, 像素)}。"""
    seen = {}
    for n, detector in detectors.items():
        found, ids, _, _ = detector.detectBoard(gray)
        if ids is not None and len(ids) >= 6:
            seen[n] = ids.ravel(), found.reshape(-1, 2).astype(float)
    return seen


class LensStep:
    def __init__(self, folder, size=(1920, 1080)):
        self.folder, self.size = folder, size
        self.views, self.good = [], []                            # good：逐张是否可用，纸弯的不算
        self.sigma = self.warning = None
        self.tally()
        self.last = self.result = self.error = None
        self.steady_since = self.lost_at = 0.
        self.solving = False
        self.detectors = {n: board.detector(n) for n in (1, 2)}
        self.points = {n: board.board(n).getChessboardCorners().astype(float) for n in (1, 2)}
        self.message, self.seen = "把标定板举到狗的头部相机前", None
        self.lock = threading.Lock()

    def detect(self, gray):
        seen = look(self.detectors, gray)
        return max(((n, *v) for n, v in seen.items()), key=lambda v: len(v[1]), default=None)

    def add(self, jpeg, image):
        """处理一帧。返回要画在画面上的角点。"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.size = gray.shape[1], gray.shape[0]
        found, now = self.detect(gray), time.monotonic()
        if found is None:
            self.seen, self.last = None, None
            self.message = "没有看到标定板，请放进画面，不要遮住图案"
            return None
        number, ids, p = found
        self.seen = p
        last, self.last = self.last, (number, dict(zip(ids.tolist(), p)), now)
        moved = np.inf
        if last and last[0] == number and now - last[2] < .8:
            both = [np.linalg.norm(last[1][i] - q) for i, q in zip(ids.tolist(), p) if i in last[1]]
            moved = float(np.mean(both)) if len(both) >= 5 else np.inf
        if moved > STEADY:
            self.steady_since = now
        if self.result or self.solving:
            return p
        if now - self.steady_since < .3:
            self.message = "看到了，拿稳别动"
            return p
        flat = self.points[number][ids]
        if np.linalg.matrix_rank(flat[:, :2] - flat[:, :2].mean(0), tol=1e-3) < 2:
            self.message = "露出来的图案太少，请往里挪一点"
            return p
        if not self.fresh(p):
            self.message = "这个位置拍过了，请移到黄框处，或换个倾斜角度"
            return p
        self.keep(jpeg, number, ids, p, flat)
        return p

    def shape(self, p):
        """用角点的外形描述这一张：中心、大小、两个方向的透视和旋转。"""
        c, s = p.mean(0), p.std(0)
        return np.array([c[0] / self.size[0] * 6, c[1] / self.size[1] * 4, s[0] / self.size[0] * 14, s[1] / self.size[1] * 10])

    def fresh(self, p):
        new = self.cells(p) & (self.count < NEED)
        away = min((np.linalg.norm(self.shape(p) - self.shape(v[2])) for v, good in zip(self.views, self.good) if good), default=9.)
        return away > (.35 if new.any() else .6)

    def cells(self, p):
        hit = np.zeros((ROWS, COLS), bool)
        at = np.clip((p / self.size * [COLS, ROWS]).astype(int), 0, [COLS - 1, ROWS - 1])
        hit[at[:, 1], at[:, 0]] = True
        return hit

    def keep(self, jpeg, number, ids, p, flat):
        with self.lock:
            index = len(self.views)
            write_private(self.folder / ("lens-%03d.jpg" % index), jpeg)
            write_private(self.folder / ("lens-%03d.json" % index),
                          json.dumps(dict(board=number, ids=ids.tolist(), pixels=p.round(3).tolist())))
            self.views.append((number, flat, p))
            self.good.append(True)
            self.tally()
            self.message = "拍好了第 %d 张" % (index + 1)
        self.review()

    def review(self):
        """在后台把弯纸的照片挑出来，够了就求解。拍得快时只跑最后一次。"""
        if len(self.views) < 12 or self.reviewing or self.result:
            return
        self.reviewing = True
        threading.Thread(target=self.sift, daemon=True).start()

    def sift(self):
        try:
            done = 0
            while done != len(self.views):
                with self.lock:
                    views = [(flat, p) for _, flat, p in self.views]
                done = len(views)
                good, self.sigma = lens.cull(views, self.size)
                with self.lock:
                    self.good[:done] = good.tolist()
                    self.tally()
                bent = int((~good).sum())
                self.warning = ("有 %d 张照片里的纸是弯的，没有算进去。请先用胶带把纸的四条边都贴平，再接着拍" % bent
                                if not good[-6:].all() else None)
            if self.ready():
                self.solving = True
                self.finish()
        except cv2.error as error:
            self.warning = "照片没能核对（%s）" % error.code
        finally:
            self.reviewing = False

    reviewing = False

    def tally(self):
        """按可用的照片重新数每一格的角点和各种倾斜。"""
        self.count, self.tilts = np.zeros((ROWS, COLS), int), dict(左右=0, 上下=0, 近=0, 远=0)
        for (_, flat, p), good in zip(self.views, self.good):
            if good:
                at = np.clip((p / self.size * [COLS, ROWS]).astype(int), 0, [COLS - 1, ROWS - 1])
                np.add.at(self.count, (at[:, 1], at[:, 0]), 1)
                self.slant(flat, p)

    def slant(self, flat, p):
        """粗略估计板子的倾斜，只用来提示，不影响结果。"""
        found = lens.Lens([[.64 * self.size[0], 0, self.size[0] / 2], [0, .64 * self.size[0], self.size[1] / 2], [0, 0, 1]],
                          [-.4, .18, 0, 0, -.05], self.size).locate(flat, p)
        if found:
            normal, far = found[0][:, 2], found[1][2]
            self.tilts["左右"] += abs(normal[0]) > .35
            self.tilts["上下"] += abs(normal[1]) > .35
            self.tilts["近"] += far < .35
            self.tilts["远"] += far > .55

    @property
    def covered(self):
        return float((self.count >= NEED).mean())

    def ready(self):
        return (sum(self.good) >= ENOUGH and self.covered >= .95 and self.tilts["左右"] >= 6 and self.tilts["上下"] >= 6
                and self.sigma is not None and self.sigma < SURE)

    def target(self):
        """下一张该放在哪：角点最少的那块，用画面比例表示。"""
        if self.covered >= .95:
            return None
        lack = np.clip(NEED - self.count, 0, NEED).astype(float)
        block = np.array([[lack[r:r + 2, c:c + 2].sum() for c in range(COLS - 1)] for r in range(ROWS - 1)])
        r, c = np.unravel_index(block.argmax(), block.shape)
        return [c / COLS, r / ROWS, 2 / COLS, 2 / ROWS]

    def hint(self):
        if self.covered < .95:
            return "把板子移到黄框处，图案可以有一部分在画面外"
        if self.tilts["左右"] < 6:
            return "画面已拍满。把板子左右倾斜约 30°，在不同位置再拍几张"
        if self.tilts["上下"] < 6:
            return "再把板子上下倾斜约 30°，在不同位置拍几张"
        if self.sigma and self.sigma >= SURE:
            return "焦距还差一点才定准，再拍几张倾斜 30° 到 45° 的"
        return "换不同的远近和角度，再拍几张"

    def pick(self, good):
        return [(flat, p) for (_, flat, p), fine in zip(self.views, self.good) if fine == good]

    def finish(self):
        try:
            solved, info = lens.solve(self.pick(True), self.size, self.pick(False))
            f = lens.straight(solved)
            info.update(solved.spec(), focal_ratio=round(f / 1280, 5), hfov=round(float(np.degrees(2 * np.arctan(640 / f))), 1))
            write_private(self.folder / "lens.json", json.dumps(info, ensure_ascii=False, indent=1))
            self.result = info
            self.message = "镜头标定完成"
        except (ValueError, cv2.error) as error:
            self.error = str(error)
        finally:
            self.solving = False

    def load(self):
        """接着用以前拍的照片，或者直接重新计算。"""
        for path in sorted(self.folder.glob("lens-*.json")):
            d = json.loads(path.read_text())
            p = np.array(d["pixels"])
            flat = self.points[d["board"]][d["ids"]]
            self.views.append((d["board"], flat, p))
            self.good.append(True)
        self.tally()
        if (self.folder / "lens.json").exists():
            self.result = json.loads((self.folder / "lens.json").read_text())
        self.review()

    def state(self):
        return dict(count=sum(self.good), need=ENOUGH, warning=self.warning, sigma=self.sigma and round(self.sigma, 1), grid=np.minimum(self.count, NEED).tolist(), per=NEED,
                    tilts={k: int(v) for k, v in self.tilts.items()}, message=self.message, hint=self.hint(), target=self.target(),
                    corners=None if self.seen is None else (self.seen / self.size).round(4).tolist(),
                    solving=self.solving, result=self.result, error=self.error)


def decode(packet):
    raw = base64.b64decode(packet["camera"]["jpeg"])
    return raw, cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

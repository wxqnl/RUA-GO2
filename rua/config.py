"""设置与存放位置。所有内容都在用户目录里，配置文件权限 0600（里面有登录令牌）。"""
import copy
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _home():
    override = os.environ.get("GO2_RUA_HOME")
    if override:
        return Path(override)
    if sys.platform.startswith("linux"):
        return Path.home() / ".local/share/go2-rua"
    return Path.home() / "Library/Application Support/Go2 Field/rua"


HOME = _home()

DEFAULTS = {
    "robot": {"driver": "native", "ssh": "", "ssh_config": "", "interface": "", "motion": False, "python": "python3",
              "speed": .2, "host": "", "port": 18450, "pin": "", "token": "", "name": "",
              "detour": False,                # 真机遇障停稳后自己换路。仿真总是会绕
              "aisles": False,                # 走 0.55～0.8 米的窄过道，由驱动看着两侧雷达贴中线走
              "rgbd": True, "record": True},  # 真机控制台留原始录像，建图时另为关键帧取同步深度
    "llm": {
        "provider": "claude",            # claude | openai（任何兼容 OpenAI 接口的国产或本地模型）
        "model": "claude-opus-5-5",
        "effort": "medium",
        "base_url": "",                  # 仅 openai 使用，例如 http://127.0.0.1:11434/v1
        "api_key_env": "RUA_LLM_KEY",    # 仅 openai 使用：从这个环境变量读取密钥
        "vision_model": "",              # 留空表示与 model 相同
        "extra": {},                     # 仅 openai：决定下一步时附加的请求参数，例如开启思考
        "bbox": "pixel",                 # pixel | norm1000（部分国产视觉模型返回 0–1000 的归一化坐标）
    },
    "vggt": {
        "enabled": False,                # 显式开启才提供旧版三维重建能力
        "python": "",                    # 留空则用 HOME/venv/bin/python
        "source": "",                    # 留空则用 HOME/vggt
        "model": "facebook/VGGT-1B",
        "frames": 20,
        "device": "auto",
    },
    # 头部相机没有出厂标定，这里是经验值，也是仿真相机的参数。真机用 rua.calib 标定，结果写进它自己的设置。
    "geometry": {
        "camera_forward": 0.327,         # 镜头在机身原点前方（URDF front_camera_joint）
        "camera_left": 0.0,              # 镜头偏左多少，偏右为负
        "camera_height": 0.32,           # 站立时镜头离地
        "camera_pitch_deg": 7.5,         # 低头为正
        "focal_ratio": 0.516,            # 焦距 / 图像宽度
        "body_height": 0.277,            # 站立时机身原点离地，用来换算深度相机的点
    },
    "camera": {},                        # 标定得到的镜头参数，由 rua.calib 写入；空的就原样使用画面
    "policy": {
        "confirm": "task",               # each：每次移动都确认；task：同一任务内确认一次；none：不确认，只在模拟环境有效
        "approval_timeout": 180,
        "confirm_standing": True,        # 真机动作后仍须现场确认。自动放行还要求驱动实测稳定。
        "max_path_m": 60.0,
        "max_moves_per_task": 40,
        "max_walk_m": 1.5,
        "max_turn_deg": 120.0,
        "walk_gear": 0,                  # 0 = 0.15 m/s，1 = 0.3 m/s
        "min_battery": 20,
        "arrive_distance": 0.6,
    },
    # 自己探索一间房的上限，和每次站定后等多久再拍（秒）
    "explore": {"max_stops": 20, "max_m": 40.0, "max_s": 600, "pause": 0.8,
                "review_every": 4, "max_reviews": 3},
    "watch": {"interval_s": 4., "min_move_m": .5, "min_turn_deg": 25., "max_gap_s": 10.},
    "scan": {"step_m": 0.35, "turn_deg": 18.0, "max_frames": 160, "fps": 6},
}


def merge(base, extra):
    result = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


class Config(dict):
    def __init__(self, home=None):
        self.home = Path(home or HOME)
        self.path = self.home / "config.json"
        saved = json.loads(self.path.read_text()) if self.path.exists() else {}
        super().__init__(merge(DEFAULTS, saved))

    def save(self):
        self.home.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_private(self.path, json.dumps(self, ensure_ascii=False, indent=1))

    @property
    def scenes(self):
        return self.home / "scenes"

    @property
    def runs(self):
        return self.home / "runs"


@contextmanager
def atomic(path):
    """同目录内以 0600 创建文件，写完再替换，读者不会拿到半个文件。"""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def write_private(path, text):
    with atomic(path) as f:
        f.write(text.encode("utf-8") if isinstance(text, str) else text)

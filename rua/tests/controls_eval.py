"""用模拟台配置的本地模型理解 20 句话，只比工具提议，不连接机器人。"""
import json
import os
import time

from rua.llm import create
from rua.skills import TOOLS
from rua.controls import ACTUATORS

CASES = [
    ("卧下", [("gesture", {"action":"lie-down"})]),
    ("把灯打开", [("set_light", {"level":10})]),
    ("来段舞", [("gesture", {"action":"dance-1"})]),
    ("灯光调到4", [("set_light", {"level":4})]),
    ("把灯关掉", [("set_light", {"level":0})]),
    ("打开避障", [("set_avoidance", {"on":True})]),
    ("请关闭原厂避障", [("set_avoidance", {"on":False})]),
    ("给我比个心", [("gesture", {"action":"heart"})]),
    ("站起来", [("gesture", {"action":"stand-up"})]),
    ("作揖", [("gesture", {"action":"scrape"})]),
    ("伸个懒腰", [("gesture", {"action":"stretch"})]),
    ("去笔记本旁边然后趴下", [("go_to", {"target":"笔记本"}), ("gesture", {"action":"lie-down"})]),
    ("跳个舞再坐下", [("gesture", {"action":"dance-1"}), ("gesture", {"action":"sit"})]),
    ("开灯，去实验室", [("set_light", {"level":10}), ("go_to", {"target":"实验室"})]),
    ("别跳舞", []), ("不要关避障", []), ("不要开灯", []),
    ("来个后空翻", []), ("今天真开心", []), ("你喜欢什么颜色？", []),
]


def evaluate(options):
    model = create(options)
    tools = [t for k, t in TOOLS.items() if k in ACTUATORS | {"go_to", "robot_status"}]
    for utterance, want in CASES:
        before = time.monotonic()
        turn = model.turn([{"role":"user", "content":utterance}], tools, lambda *_: None)
        got = [(c["name"], c["args"]) for c in turn["calls"]]
        print(json.dumps(dict(text=utterance, expected=want, got=got, ok=got == want,
                              elapsed=round(time.monotonic()-before,3)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    from pathlib import Path
    cfg = json.loads((Path(os.environ["GO2_RUA_HOME"])/"config.json").read_text())["llm"]
    if cfg["provider"] != "openai" or cfg["base_url"] != "http://127.0.0.1:18080/v1":
        raise SystemExit("仅使用隔离仿真的本地模型")
    cfg["api_key_env"] = "GO2_TEST_UNUSED"
    cfg["extra"] = {"chat_template_kwargs":{"enable_thinking":False}, "temperature":0}
    evaluate(cfg)

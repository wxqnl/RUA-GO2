"""使用固定回包替身，不读取密钥、不发模型请求。"""
import contextlib
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as Block
from unittest.mock import Mock, patch

from PIL import Image

from rua.agent import Agent
from rua.config import Config
from rua.harness import Harness
from rua.link import LinkError
from rua.llm import (Claude, ModelAuthError, ModelError, OpenAICompatible, ScriptModel, create, parse_boxes,
                     recent)
from rua.app_robot import AppRobot
from rua.skills import Skills
from rua.tests.test_safety import Gateway


class Stream:
    def __init__(self, content, stop_reason="tool_use"):
        self.reply = Block(content=content, stop_reason=stop_reason)

    def __iter__(self):
        yield Block(type="thinking_update", text="正在核对")
        yield Block(type="thinking_delta", thinking="不可公开")

    def get_final_message(self):
        return self.reply


def tool(ident, name, **args):
    return Block(type="tool_use", id=ident, name=name, input=args)


class Protocols(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = Config(tmp.name)
        self.gateway = Gateway()
        self.h = Harness(AppRobot(self.gateway), self.cfg)
        self.client = Mock()
        self.model = Claude(self.cfg["llm"], self.client)
        self.model.inspect = Mock(return_value={"intent":"请狗移动"})
        self.agent = Agent(Skills(self.h, self.model), self.model)

    def run_response(self, blocks, stop="tool_use", more=()):
        self.client.beta.messages.stream.side_effect = [
            contextlib.nullcontext(Stream(blocks, stop)),
            *(contextlib.nullcontext(Stream(turn)) for turn in more),
            contextlib.nullcontext(Stream([Block(type="text", text="请核对现场。")], "end_turn"))]
        self.assertTrue(self.agent.submit("测试"))
        self.agent.thread.join(3)
        self.assertFalse(self.agent.lock.locked())
        return self.agent.history

    def test_native_history_and_grouped_results(self):
        blocks = [Block(type="thinking", signature="签名"), tool("a", "walk", meters=2),
                  tool("b", "start_scan")]
        history = self.run_response(blocks)
        self.assertIs(history[1]["content"], blocks)
        self.assertEqual(len(history), 4)
        results = history[2]["content"]
        self.assertEqual([b["tool_use_id"] for b in results], ["a", "b"])
        self.assertTrue(all(b["is_error"] for b in results))
        self.assertIn("数值超出", results[0]["content"][0]["text"])
        self.assertIn("未执行", results[1]["content"][0]["text"])
        self.assertIn("数值超出", history[-1]["content"])
        self.assertEqual(self.gateway.sent, [])
        args = self.client.beta.messages.stream.call_args.kwargs
        self.assertEqual(args["tool_choice"], {"type": "auto"})
        self.assertEqual(args["thinking"], {"type": "adaptive", "display": "updates"})
        self.assertEqual(args["fallbacks"], "default")
        self.assertEqual(args["output_config"]["effort"], "medium")
        self.assertEqual(args["cache_control"]["type"], "ephemeral")
        self.assertEqual([e["text"] for e in self.h.events.queue if e["type"] == "note"], ["正在核对"] * 2)
        self.assertTrue([e for e in self.h.events.queue if e["type"] == "error"])

    def test_recoverable_failure_can_change_action_and_reset_limit(self):
        bad = lambda i: [tool(str(i), "walk", meters=20+i)]
        history = self.run_response(bad(1), more=[bad(2), [tool("3", "get_state")], bad(4), bad(5)])
        self.assertEqual(self.client.beta.messages.stream.call_count, 6)
        self.assertFalse(history[6]["content"][0]["is_error"])
        self.assertEqual(history[-1]["content"][0].text, "请核对现场。")

    def test_five_failures_exclude_skipped_calls(self):
        rounds = [[tool(str(i), "walk", meters=2+i), tool("skip" + str(i), "start_scan")] for i in range(6)]
        self.run_response(rounds[0], more=rounds[1:])
        self.assertEqual(self.client.beta.messages.stream.call_count, 5)
        self.assertEqual(self.gateway.sent, [])
        self.assertIn("连续五次", next(e["text"] for e in self.h.events.queue if e["type"] == "error"))

    def test_terminal_failures_return_results_without_another_turn(self):
        self.h.robot.refresh()
        self.h.policy["approval_timeout"] = .01
        for i, (call, error) in enumerate((
                (tool("a", "walk", meters=.2), None),
                (tool("b", "look"), LinkError("和狗的连接中断")),
                (tool("c", "look"), LinkError("不能确认狗已停稳，请用遥控器接管")))):
            self.h.robot.photo = Mock(side_effect=error)
            history = self.run_response([call, tool("skip", "start_scan")])
            self.assertEqual(self.client.beta.messages.stream.call_count, i+1)
            self.assertTrue(all(b["is_error"] for b in history[-1]["content"]))
        self.assertEqual(self.gateway.sent, [])

    def test_help_message_does_not_append_unrelated_target_confirmation(self):
        reason = "门缝太窄，请帮忙把门打开。"
        with patch.object(self.h, "invoke", return_value=dict(ok=False, needs_user=True, summary=reason)):
            self.run_response([tool("a", "get_state")], more=[[tool("b", "look")]])
        self.assertEqual([e["text"] for e in self.h.events.queue if e["type"] == "say"], [reason])

    def test_script_explains_failure_once(self):
        self.agent.model = ScriptModel()
        self.assertTrue(self.agent.submit("帮我到笔记本电脑旁边"))
        self.agent.thread.join(2)
        self.assertFalse(self.agent.lock.locked())
        messages = [e["text"] for e in self.h.events.queue if e["type"] == "say"]
        self.assertEqual(messages, ["请先完成建图并保存地图"])
        self.assertEqual(sum(e["type"] == "tool_start" for e in self.h.events.queue), 1)

    def test_refusal_and_max_tokens_block_tools(self):
        for reason in ("refusal", "max_tokens"):
            self.run_response([tool("a", "start_scan")], reason)
        self.assertEqual(self.gateway.sent, [])

    def test_stop_during_blocking_model(self):
        entered, release = threading.Event(), threading.Event()

        def delayed(*args):
            entered.set()
            release.wait(3)
            return {"message": {"role": "assistant", "content": []}, "stop": "tool_use",
                    "calls": [{"id": "a", "name": "start_scan", "args": {}}]}

        self.model.turn = delayed
        self.agent.submit("开始建图")
        self.assertTrue(entered.wait(1))
        self.h.stop()
        self.assertTrue(self.gateway.paused.is_set())
        release.set()
        self.agent.thread.join(1)
        self.assertEqual(self.gateway.sent, ["pause"])
        self.assertEqual([m["role"] for m in self.agent.history], ["user"])

    def test_first_action_not_discarded_for_missing_plan(self):
        history = self.run_response([tool("a", "explore")],
                                    more=[[tool("p", "plan", steps=["识别门牌", "进屋"], done=0)]])
        self.assertEqual(history[1]["content"][0].id, "a")
        self.assertEqual(history[2]["content"][0]["tool_use_id"], "a")
        self.assertEqual(history[3]["content"][0].id, "p")
        self.assertEqual(self.agent.skills.steps["done"], 0)
        self.assertFalse(self.gateway.sent)

    def test_finish_ends_batch_before_any_further_action(self):
        history = self.run_response([tool("f", "finish_task", report="已经完成"), tool("m", "start_scan")])
        self.assertEqual(self.gateway.sent, [])
        self.assertEqual(self.client.beta.messages.stream.call_count, 1)
        self.assertEqual(history[-1]["content"], "这次没有执行任何动作。")
        self.assertEqual([e["text"] for e in self.h.events.queue if e["type"] == "say"], ["这次没有执行任何动作。"])

    def test_second_step_runs_only_after_success(self):
        self.h.invoke = Mock(return_value=dict(ok=True, summary="已完成"))
        history = self.run_response([tool("a", "walk", meters=.1), tool("b", "walk", degrees=20)])
        self.assertEqual([v.args[2] for v in self.h.invoke.call_args_list], [{"meters":.1},{"degrees":20}])
        self.assertFalse(history[2]["content"][1]["is_error"])

    def test_new_request_cannot_clear_stop_while_waiting_for_brake(self):
        entered, release = threading.Event(), threading.Event()

        def pause():
            entered.set()
            release.wait(2)

        self.h.robot.pause = pause
        stopper = threading.Thread(target=self.h.stop)
        stopper.start()
        try:
            self.assertTrue(entered.wait(1))
            self.assertFalse(self.agent.submit("开始建图"))
            self.assertTrue(self.h.robot.halt.is_set())
            self.assertFalse(self.agent.lock.locked())
        finally:
            release.set()
            stopper.join(1)

    def test_openai_keeps_own_message_format(self):
        model = OpenAICompatible(dict(self.cfg["llm"], model="离线", api_key_env="",
                                      base_url="http://127.0.0.1:11434/v1"))
        call = dict(type="function", id="a", function=dict(name="get_state", arguments="{}"))
        reply = dict(role="assistant", tool_calls=[call], content=None)
        model.request = Mock(return_value=dict(message=reply, finish_reason="tool_calls"))
        turn = model.turn([], list(Skills.tools.values()), None)
        self.assertIs(turn["message"], reply)
        self.assertEqual(turn["calls"][0]["args"], {})
        result = model.results([("a", {"ok": False})], {})
        self.assertEqual(result[0]["role"], "tool")
        self.assertFalse(json.loads(result[0]["content"])["ok"])

    def test_decision_length_reuses_input_without_executing_partial_calls(self):
        extra = dict(max_tokens=4096, chat_template_kwargs=dict(enable_thinking=True, extra_option=True))
        model = OpenAICompatible(dict(self.cfg["llm"], model="qwen", api_key_env="", extra=extra,
                                      base_url="http://127.0.0.1:18080/v1"))
        broken = dict(role="assistant", content="不完整内容", tool_calls=[
            dict(type="function", id="bad", function=dict(name="walk", arguments="{"))])
        good = dict(role="assistant", content="已收到")
        model.inspect = Mock(side_effect=[{"kind":"闲聊"},{"reply":"已收到"},{"claim":False}])
        model.request = Mock(side_effect=[
            dict(finish_reason="length", message=broken, usage=dict(prompt_tokens=900, completion_tokens=4096)),
            dict(finish_reason="stop", message=good, usage=dict(prompt_tokens=900, completion_tokens=4))])
        agent = Agent(Skills(self.h, model), model)
        agent.submit("请先分析任务，然后告诉我")
        agent.thread.join(3)
        self.assertEqual([m["content"] for m in agent.history], ["请先分析任务，然后告诉我", "已收到"])
        self.assertFalse(self.gateway.sent)
        first, retry = model.request.call_args_list
        self.assertEqual(first.args, retry.args)
        self.assertEqual(retry.kwargs["chat_template_kwargs"], dict(enable_thinking=False, extra_option=True))
        self.assertTrue(extra["chat_template_kwargs"]["enable_thinking"])
        events = [json.loads(line) for line in (self.h.events.run / "events.jsonl").read_text().splitlines()]
        self.assertEqual([(e["finish_reason"], e["prompt_tokens"], e["completion_tokens"], e["thinking"], e["retry"])
                          for e in events if e["type"] == "decision"],
                         [("length", 900, 4096, True, False), ("stop", 900, 4, False, True)])
        self.assertNotIn("不完整内容", str(events))

    def test_stop_prevents_retry_after_truncation(self):
        model = OpenAICompatible(dict(self.cfg["llm"], model="qwen", api_key_env="",
                                      base_url="http://127.0.0.1:18080/v1"))
        def stopped(*args, **kwargs):
            self.h.robot.halt.set()
            return dict(finish_reason="length", message=dict(content="还没说完"))

        model.request = Mock(side_effect=stopped)
        agent = Agent(Skills(self.h, model), model)
        agent.submit("你好")
        agent.thread.join(2)
        self.assertFalse(agent.lock.locked())
        self.assertEqual(len(agent.history), 1)
        model.request.assert_called_once()

    def test_plain_text_cannot_claim_an_unvisited_room(self):
        with patch.object(self.agent.skills, "next_room", return_value="阅览室尚未进入。从 d2 过去。先调用 explore"):
            self.run_response([Block(type="text", text="已经看完阅览室")], stop="end_turn")
        replies = [e["text"] for e in self.h.events.queue if e["type"] == "say"]
        self.assertEqual(replies, ["阅览室尚未进入。从 d2 过去。要继续探索吗？"])

    def test_truncation_retries_only_once_and_never_retries_refusals(self):
        for reason, count, error in (("length", 2, "太长被截断"), ("refusal", 1, "拒绝"), ("content_filter", 1, "过滤")):
            model = OpenAICompatible(dict(self.cfg["llm"], model="qwen", api_key_env="",
                                          base_url="http://127.0.0.1:18080/v1"))
            msg = dict(content=None, refusal="no" if reason == "refusal" else None,
                       tool_calls=[dict(function=dict(arguments="{"))])
            model.request = Mock(return_value=dict(finish_reason="length" if msg["refusal"] else reason, message=msg))
            agent = Agent(Skills(self.h, model), model)
            agent.submit("问候")
            agent.thread.join(2)
            self.assertEqual(len(agent.history), 1)
            self.assertEqual(model.request.call_count, count)
            self.assertIn(error, [e["text"] for e in self.h.events.queue if e["type"] == "error"][-1])

    def test_openai_request_keeps_usage(self):
        model = OpenAICompatible(dict(self.cfg["llm"], model="qwen", api_key_env="",
                                      base_url="http://127.0.0.1:18080/v1"))
        with patch("http.client.HTTPConnection") as transport:
            reply = transport.return_value.getresponse.return_value
            reply.status = 200
            reply.read.return_value = b'{"choices":[{"message":{}}],"usage":{"completion_tokens":123}}'
            self.assertEqual(model.request("qwen", [])["usage"]["completion_tokens"], 123)

    def test_long_history_keeps_whole_tasks_and_latest_photos(self):
        def task(i, size):
            return [dict(role="user", content="任务%d" % i), dict(role="assistant", content=None, tool_calls=[i]),
                    dict(role="tool", tool_call_id=str(i), content="字" * size), dict(role="user", content=[i])]
        history = [m for i in range(5) for m in task(i, 6000)]
        kept = recent(history)
        self.assertEqual(kept[0]["content"], "任务3")
        self.assertEqual([m["content"] for m in kept if isinstance(m["content"], list)], [[3], [4]])
        kept = recent([m for i in range(5) for m in task(i, 10)])
        self.assertEqual(len(kept), 20)
        self.assertEqual([m["content"] for m in kept if isinstance(m["content"], list)], [[3], [4]])
        self.assertEqual(recent([]), [])

    def test_model_outage_is_not_reported_as_robot_loss(self):
        model = OpenAICompatible(dict(self.cfg["llm"], model="离线", api_key_env="", base_url="http://127.0.0.1:9/v1"))
        with self.assertRaisesRegex(ModelError, "连不上模型服务"):
            model.turn([], [], None)

    def test_truncated_or_repeated_boxes_are_salvaged(self):
        path = Path(self.cfg.home) / "photo.jpg"
        Image.new("RGB", (100, 100)).save(path)
        one = '{"label": "杯子", "box": [1, 2, 30, 40]}'
        text = '{"objects": [%s, %s, {"label": "桌' % (one, one)
        cup = dict(label="杯子", box=[1, 2, 30, 40])
        self.assertEqual(parse_boxes(text, path), [cup])
        self.assertEqual(parse_boxes('{"objects": [{"box": [1, 2, 30, 40], "label": "杯子"}, {"box": [3', path), [cup])
        for text in (None, "", "{}", '{"objects": [null, 3]}', '{"objects": null}'):
            self.assertEqual(parse_boxes(text, path), [])

    def test_incomplete_turn_leaves_no_dangling_call(self):
        history = self.run_response([tool("a", "get_state")], stop="max_tokens")
        self.assertEqual([m["role"] for m in history], ["user"])

    def test_sdk_discovers_credentials_and_handles_lazy_auth_error(self):
        sdk = Mock()
        sdk.Anthropic.return_value = self.client
        with patch.dict("sys.modules", anthropic=sdk), patch("rua.llm.os.getenv", return_value=None):
            model = create(self.cfg["llm"])
            sdk.Anthropic.assert_called_once_with(timeout=120, max_retries=0)
            self.assertIs(model.client, self.client)
            sdk.Anthropic.side_effect = ValueError("No credentials available")
            with self.assertRaisesRegex(ModelAuthError, "运行 ant auth login，或设置 ANTHROPIC_API_KEY"):
                create(self.cfg["llm"])
        self.client.beta.messages.stream.side_effect = TypeError("Could not resolve authentication method.")
        self.assertTrue(self.agent.submit("测试"))
        self.agent.thread.join(2)
        error = next(e["text"] for e in self.h.events.queue if e["type"] == "error")
        self.assertIn("运行 ant auth login，或设置 ANTHROPIC_API_KEY", error)
        self.client.beta.messages.stream.side_effect = RuntimeError("不支持的模型")
        with self.assertRaisesRegex(RuntimeError, "不支持的模型"):
            model.turn([], [], None)

    def test_box_contract_and_normalization(self):
        path = Path(self.cfg.home) / "photo.jpg"
        Image.new("RGB", (640, 360)).save(path)
        text = json.dumps({"objects": [dict(label="杯子", box=[50, 100, 500, 300])]})
        self.assertEqual(parse_boxes(text, path, True)[0]["box"], [32, 36, 320, 108])
        self.client.beta.messages.stream.return_value = contextlib.nullcontext(Stream([Block(type="text", text=text)]))
        self.assertEqual(self.model.detect(path)[0]["box"], [50, 100, 500, 300])
        opts = self.client.beta.messages.stream.call_args.kwargs
        self.assertEqual(opts["output_config"]["format"]["type"], "json_schema")
        self.assertIn("绝对像素", opts["messages"][0]["content"][1]["text"])

    def test_small_device_rechecks_texture_and_maps_crop_back_to_original(self):
        import numpy as np
        model = OpenAICompatible(dict(model="local", base_url="http://127.0.0.1:18080", api_key_env="", bbox="norm1000"))
        path = Path(self.cfg.home) / "detail.png"
        pixels = np.zeros((400, 800), np.uint8)
        Image.fromarray(pixels).save(path)
        model.inspect = Mock(return_value=dict(objects=[dict(label="平板", box=[100, 200, 300, 400]),
                                                         dict(label="屏幕", box=[400, 200, 600, 400])]))
        self.assertFalse(model.read_details(path))
        model.inspect.assert_not_called()
        pixels[36:72, 80:240] = np.random.default_rng(1).integers(0, 256, (36, 160))
        Image.fromarray(pixels).save(path)
        self.assertEqual(model.read_details(path), [dict(label="平板", box=[80, 36, 240, 72])])
        self.assertEqual(ScriptModel().detect(path), [])

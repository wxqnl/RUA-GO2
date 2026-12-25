"""仿真命令入口。使用临时配置，替换驱动和服务，不接触用户的设备或模型。"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rua import __main__ as cli
from rua import config, llm
from rua.config import DEFAULTS
from rua.skills import TOOLS


class HomeTest(unittest.TestCase):
    def test_platform_defaults_and_explicit_override(self):
        with patch.dict(os.environ, {"GO2_RUA_HOME": ""}):
            for platform, relative in (("linux", ".local/share/go2-rua"),
                                       ("darwin", "Library/Application Support/Go2 Field/rua")):
                with self.subTest(platform=platform), patch.object(sys, "platform", platform):
                    self.assertEqual(config._home(), Path.home() / relative)
                    with patch.dict(os.environ, {"GO2_RUA_HOME": "/tmp/rua-override"}):
                        self.assertEqual(config._home(), Path("/tmp/rua-override"))


class SimulationCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.main = self.base / "config.json"
        self.options = dict(provider="openai", model="本机模型", vision_model="本机视觉",
                            api_key_env="", base_url="http://127.0.0.1:19999/v1")
        self.main.write_text(json.dumps(dict(
            robot=dict(driver="app", host="禁用", ssh="禁用", token="禁用", pin="禁用", name="禁用",
                       motion=False, speed=.39, python="禁用", interface="禁用"),
            llm=self.options, policy=dict(max_path_m=9999))))
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(cli, "HOME", self.base))
        self.driver = stack.enter_context(patch("rua.native.NativeRobot"))
        self.driver.return_value.refresh.return_value = {"battery_percent": 86, "motion_enabled": True}
        self.console = stack.enter_context(patch("rua.console.Console"))
        server = self.console.return_value.__enter__.return_value
        server.server_port, server.walker = 0, None
        self.create = stack.enter_context(patch.object(llm, "create", wraps=llm.create))
        request = stack.enter_context(patch.object(llm.OpenAICompatible, "request", side_effect=AssertionError))
        self.addCleanup(request.assert_not_called)

    def command(self, *args):
        output = io.StringIO()
        with patch.object(sys, "argv", ["rua", *args]), contextlib.redirect_stdout(output):
            cli.main()
        return output.getvalue()

    def test_llm_uses_only_main_model_section(self):
        original = self.main.read_bytes()
        self.command("sim", "--llm", "--port", "0")
        self.create.assert_called_once_with({**DEFAULTS["llm"], **self.options})
        cfg = self.driver.call_args.args[0]
        self.driver.assert_called_once_with(cfg, fake=True)
        self.assertEqual(cfg.home, self.base / "sim")
        self.assertEqual(cfg["robot"], dict(DEFAULTS["robot"], motion=True))
        self.assertEqual(cfg["policy"], dict(DEFAULTS["policy"], confirm="none"))
        model = self.console.call_args.args[0].model
        self.assertEqual((model.name, model.vision), ("本机模型", "本机视觉"))
        self.assertEqual(self.main.read_bytes(), original)
        self.assertFalse((cfg.home / "config.json").exists())

    def test_defaults_and_ollama_do_not_load_main_config(self):
        self.main.write_text("故意损坏的主配置")
        self.command("--sim")
        self.assertIsInstance(self.console.call_args.args[0].model, llm.ScriptModel)
        self.command("serve", "--sim", "--ollama", "本机模型")
        model = self.console.call_args.args[0].model
        self.assertEqual(model.url.geturl(), "http://127.0.0.1:11434/v1")
        self.assertIsNone(model.key)
        self.create.assert_not_called()

    def test_conflicting_or_non_sim_flags_rejected_before_start(self):
        for args in (("sim", "--llm", "--ollama", "名称"), ("serve", "--llm")):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.command(*args)
        self.driver.assert_not_called()
        self.create.assert_not_called()

    def test_check_without_inference_reports_config_errors(self):
        output = self.command("check", "--sim")
        self.assertIn("本机模型", output)
        self.assertIn("可初始化", output)
        self.assertTrue(self.driver.call_args.kwargs["fake"])
        self.main.write_text(json.dumps({"llm": dict(self.options, model="")}))
        output = self.command("check", "--sim")
        self.assertIn("主配置模型不可用", output)
        self.assertIn("llm.model", output)
        self.assertIn("已连接", output)

    def test_tool_descriptions(self):
        self.assertNotIn("让出操控权", TOOLS["start_scan"]["description"])
        for name, spec in TOOLS.items():
            with self.subTest(name=name):
                self.assertLessEqual(len(spec["description"]), 200)
                self.assertTrue(spec["description"].endswith("。"))

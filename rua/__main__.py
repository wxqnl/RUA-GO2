"""python3 -m rua sim 启动本机模拟环境。"""
import argparse
import contextlib
import getpass
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from .config import Config, DEFAULTS, HOME, merge
from .link import Link, LinkError, fingerprint, login, probe_pin


def main_llm(base):
    """模拟运行只取主配置的模型选项，不把机器人地址、凭据和运动设置带入模拟。"""
    path = base / "config.json"
    data = json.loads(path.read_text()) if path.is_file() else {}
    if not isinstance(data, dict) or not isinstance(data.get("llm", {}), dict):
        raise ValueError("请检查主配置的 llm 段，格式应为 JSON 对象")
    return merge(DEFAULTS["llm"], data.get("llm"))


def check_model(config, sim):
    from . import llm
    if sim:
        print("模拟默认使用离线脚本，可用 sim --llm 选择主配置模型")
    try:
        options = main_llm(getattr(config, "model_home", config.home.parent)) if sim else config["llm"]
        model = llm.create(options)
    except (ValueError, OSError, TypeError, AttributeError) as error:
        print("主配置模型不可用", str(error) if isinstance(error, ValueError) else "请检查模型配置和依赖")
        return
    print("主配置模型", model.provider, model.name, "可初始化，未发请求验证服务或凭据")
    if isinstance(model, llm.Claude):
        model.client.close()


def check(config, sim=False):
    for package in ("numpy", "PIL", "anthropic"):
        print(package, "已安装" if importlib.util.find_spec(package) else "未安装")
    check_model(config, sim)
    python = Path(config["vggt"]["python"] or config.home / "venv/bin/python")
    source = Path(config["vggt"]["source"] or config.home / "vggt")
    if not config["vggt"]["enabled"]:
        print("三维重建已关闭，探索直接生成物体索引")
    elif python.is_file() and (source / "vggt").is_dir():
        probe = ("import sys, torch; sys.path.insert(0,sys.argv[1]); from vggt.models.vggt import VGGT; "
                 "from rua.vggt_worker import weights; weights(sys.argv[2])")
        try:
            result = subprocess.run([str(python), "-B", "-c", probe, str(source), config["vggt"]["model"]],
                                    cwd=Path(__file__).resolve().parent.parent, capture_output=True, timeout=30)
            print("VGGT", "环境和本机权重已就绪" if not result.returncode else "环境或权重未就绪")
        except (OSError, subprocess.TimeoutExpired):
            print("VGGT 检查失败")
    else:
        print("VGGT 未安装，可使用雷达投影")
    if config["robot"]["driver"] == "app" and not config["robot"].get("token"):
        print("网关未登录")
        return
    with contextlib.closing(make_robot(config, sim)) as robot:
        robot.start()
        state = robot.refresh()
        print("已连接", robot.name, "电量", state.get("battery_percent"), "运动锁",
              "已解锁" if state.get("motion_enabled") else "锁定")
        for issue in state.get("problems") or []:
            print(issue)


def make_robot(config, sim):
    settings = config["robot"]
    if sim or settings["driver"] == "native":
        if type(settings["motion"]) is not bool:
            raise ValueError("robot.motion 只接受布尔值，请检查运动开关")
        from .native import NativeRobot
        return NativeRobot(config, fake=sim)
    if settings["driver"] != "app":
        raise ValueError("驱动应为 native 或 app")
    if not settings.get("token"):
        raise ValueError("请先运行 python3 -m rua login")
    from .app_robot import AppRobot
    return AppRobot(Link(settings, config["scan"]["fps"]), config["policy"]["walk_gear"])


def start(config, args, sim):
    from .agent import Agent
    from .console import Console
    from .harness import Harness
    from .skills import Skills
    from . import llm

    if sim and args.ollama:
        model = llm.OpenAICompatible(dict(config["llm"], provider="openai", model=args.ollama,
                                          base_url="http://127.0.0.1:11434/v1", api_key_env=""))
    elif sim and not args.llm:
        model = llm.ScriptModel()
    else:
        if sim:
            config["llm"] = main_llm(getattr(config, "model_home", config.home.parent))
        model = llm.create(config["llm"])
    if args.reconstruct or args.lidar:
        config["vggt"]["enabled"] = True
    if args.lidar:
        config["vggt"]["frames"] = 0
    with contextlib.closing(make_robot(config, sim)) as robot:
        if not sim and config["robot"]["driver"] == "native":
            robot.record = config["robot"].get("record", True) is True
        robot.start()
        robot.refresh()
        harness = Harness(robot, config)
        if model.provider == "claude":
            harness.events.hidden.extend([os.getenv("ANTHROPIC_API_KEY"), os.getenv("ANTHROPIC_AUTH_TOKEN")])
        elif model.provider == "openai":
            harness.events.hidden.append(model.key)
        skills = Skills(harness, model)
        if sim and skills.scene and skills.scene.data["map"]:
            # 仿真知道狗在哪，重启后不必让人确认：还在图上就接着用，不在就回起点。真狗必须由人确认。
            key = skills.scene.data["map"]
            try:
                try:
                    robot.adopt(key)
                except LinkError:
                    robot.sim_home(key)
            except LinkError as error:
                print("没能在上次的地图上定位。%s" % error, flush=True)
        agent = Agent(skills, model)
        with Console(agent, sim, args.port) as server:
            if sim and args.llm and isinstance(model,llm.OpenAICompatible):
                model.warmup(list(skills.tools.values()))
            print("RUA 控制台 http://127.0.0.1:%d/  %s" % (server.server_port, model.name), flush=True)
            try:
                server.serve_forever()
            finally:
                if agent.lock.locked() or (server.walker and server.walker.is_alive()):
                    server.stop()
                    if agent.thread:
                        agent.thread.join(5)
                if skills.recorder and not agent.lock.locked():
                    skills.drop_scan()


def simulation_config(base):
    from .world.layouts import isolated
    config = Config(isolated(base) / "sim")
    config.model_home = base
    config["robot"].update(driver="native", ssh="", motion=True, token="", host="", pin="")
    config["policy"]["confirm"] = "none"
    config["vggt"].update(python=str(base / "venv/bin/python"), source=str(base / "vggt"))
    return config


def main():
    parser = argparse.ArgumentParser(description="Go2 RUA 本机控制台")
    commands = parser.add_subparsers(dest="command", required=True)
    login_cmd = commands.add_parser("login", help="核对证书并登录")
    login_cmd.add_argument("host", nargs="?")
    login_cmd.add_argument("--port", default=18450, type=int)
    for name in ("sim", "serve"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--port", type=int, default=18863)
        cmd.add_argument("--lidar", action="store_true", help="只使用雷达重建")
        cmd.add_argument("--reconstruct", action="store_true", help="启用旧版三维重建流程")
        cmd.add_argument("--sim", action="store_true", help="只运行本机模拟驱动")
        models = cmd.add_mutually_exclusive_group()
        models.add_argument("--llm", action="store_true", help="模拟狗使用主配置的模型和视觉接口")
        models.add_argument("--ollama", metavar="模型名", help="模拟时使用本机 Ollama 的视觉模型")
    commands.add_parser("check").add_argument("--sim", action="store_true")
    capture = commands.add_parser("capture", help="只读采集，默认三分钟，不启动 SLAM 或运动客户端")
    capture.add_argument("--seconds", type=int, default=180)
    capture.add_argument("--out", type=Path)
    capture.add_argument("--fake", action="store_true")
    replay = commands.add_parser("replay", help="离线重放录像，在新目录生成两份可比较的重建")
    replay.add_argument("source", type=Path)
    replay.add_argument("--out", type=Path)
    replay.add_argument("--frames", type=int, default=32)
    replay.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    view = commands.add_parser("view", help="只读回放控制台，无驱动，无模型")
    view.add_argument("folder", type=Path)
    view.add_argument("--port", type=int, default=18876)
    args = parser.parse_args(["sim", *sys.argv[2:]] if sys.argv[1:2] == ["--sim"] else None)
    sim = args.command == "sim" or getattr(args, "sim", False)
    if not sim and (getattr(args, "ollama", None) or getattr(args, "llm", False)):
        parser.error("--llm 和 --ollama 只在模拟模式使用")
    config = simulation_config(HOME) if sim else Config()
    if args.command in ("capture", "replay"):
        from .scene import new_id
        if args.command == "capture":
            from .capture import receive
            if not 1 <= args.seconds <= 3600:
                parser.error("采集时长应在 1 到 3600 秒之间")
            folder = args.out or config.home / ("fake-recordings" if args.fake else "recordings") / new_id()
            report = receive(config, folder, args.seconds, simulate=args.fake)
            print(folder, json.dumps(report, ensure_ascii=False, indent=2))
            if not report["ok"]:
                sys.exit("采集检查未通过，已保留可用数据")
            print("模拟采集检查通过" if args.fake else "采集检查通过")
        else:
            from .replay import replay
            if not 3 <= args.frames <= 400:
                parser.error("回放帧数应在 3 到 400 之间")
            folder = args.out or config.home / "replays" / new_id()
            replay(args.source, folder, args.frames, args.device)
            print("回放已生成", folder)
    elif args.command == "view":
        from .replay import viewer
        with viewer(args.folder, args.port) as server:
            print("离线回放 http://127.0.0.1:%d/" % server.server_port, flush=True)
            server.serve_forever()
    elif args.command == "login":
        host = args.host or input("网关地址 ").strip()
        pin = probe_pin(host, args.port)
        if pin != config["robot"]["pin"] or host != config["robot"]["host"]:
            print("请在设备端核对网关证书指纹", fingerprint(pin))
            if input("核对一致后输入“确认” ").strip() != "确认":
                return
        config["robot"].update(login(host, args.port, getpass.getpass("操作者密码 "), pin=pin))
        config["robot"]["driver"] = "app"
        config.save()
        print("已保存设备令牌")
    elif args.command == "check":
        check(config, sim)
    else:
        start(config, args, sim)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (ValueError, LinkError, OSError) as error:
        sys.exit(str(error))

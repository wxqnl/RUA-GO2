# 仿真说明

有两种仿真。先用轻量模拟看流程，要验证走路和避障再装 MuJoCo。

<img src="images/mujoco.jpg" alt="MuJoCo 里的 Go2 站在房间中央，旁边是放着笔记本电脑的桌子" width="760">

| | 轻量模拟 | MuJoCo 仿真 |
| --- | --- | --- |
| 启动命令 | `python -m rua sim` | `bash rua/world/up.sh start` |
| 需要 | 任何电脑，Python 3.10+ | Linux + NVIDIA 显卡 |
| 走路和碰撞 | 简化模型 | 真实步态和物理 |
| 雷达和相机 | 简化模型 | 按 XT16 和头部相机的参数渲染 |
| 驱动 | 模拟驱动 | 和真狗同一份 |
| 大模型 | 默认用离线脚本 | 本机 Qwen3.5-9B |

下面都讲 MuJoCo 仿真。

## 准备

- 一块 NVIDIA 显卡。我们用的是笔记本版 RTX 5090，24 GB 显存，其中约三分之二给大模型。
- [`uv`](https://docs.astral.sh/uv/)、`conda` 和 Python 3.12。
- 中文字体，`office` 场景的门牌要用：`sudo apt install fonts-noto-cjk`。

所有东西都装在仓库目录里，`.gitignore` 已经排除。想装到别处，就设环境变量 `GO2_RUA`。

## 安装

**1. 下载宇树 SDK、狗的模型和行走策略。** 这几样不在本仓库里，各有自己的许可证。

```bash
# 在仓库根目录运行
git clone --depth 1 https://github.com/unitreerobotics/unitree_sdk2_python.git sdk

mkdir -p assets .cache
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git .cache/menagerie
cp -r .cache/menagerie/unitree_go2 assets/go2

git clone --depth 1 https://github.com/fan-ziqi/rl_sar.git .cache/rl_sar
mkdir -p assets/policy
cp -r .cache/rl_sar/policy .cache/rl_sar/LICENSE assets/policy/
```

放好后，应该能看到这两个文件：

```text
assets/go2/go2.xml
assets/policy/policy/go2/robot_lab/policy.pt
```

**2. 建运行环境，下载大模型。**

```bash
bash rua/world/setup.sh sim        # 仿真和控制台
bash rua/world/setup.sh vlm        # vLLM
bash rua/world/setup.sh weights    # Qwen3.5-9B 约 13.5 GB，同时会下载 VGGT-1B
```

脚本默认用国内镜像，可以重复运行。

**3. 三维重建（可选）。** 不装也能建图、找物体和导航。

```bash
git clone --depth 1 https://github.com/facebookresearch/vggt.git vggt
bash rua/world/setup.sh vggt
```

## 启动和停止

```bash
bash rua/world/up.sh start      # 大模型、MuJoCo 世界、控制台一起开
bash rua/world/up.sh status
bash rua/world/up.sh stop
bash rua/world/up.sh fresh      # 旧地图归档，从空地图重新开始
```

命令后面可以只写其中几项，例如 `stop console world`，这样大模型不用重新加载。

| 地址 | 内容 |
| --- | --- |
| <http://127.0.0.1:18865/> | 控制台，在这里下指令 |
| <http://127.0.0.1:18871/> | 旁观画面，看狗在房间里怎么走 |
| <http://127.0.0.1:18080/> | vLLM 接口 |

都只监听本机。日志在 `logs/`，地图和运行记录在 `home/`。

## 场景

启动前用 `GO2_RUA_LAYOUT` 选场景。换场景要先停掉控制台和世界：

```bash
bash rua/world/up.sh stop console world
GO2_RUA_LAYOUT=office bash rua/world/up.sh start
```

| 场景 | 内容 | 适合 |
| --- | --- | --- |
| `clutter`（默认） | 走廊加两个房间，满屋家具，另一间房里也有一台电脑 | 完整任务和绕障 |
| `rooms` | 同样的走廊和房间，家具少 | 快速检查 |
| `classic` | 单个房间 | 调驱动 |
| `office` | 办公室、走廊和实验室，椅子密，过道窄 | 接近真实环境 |

`office` 还有两个开关：

- `GO2_RUA_DOORS=open` 所有门打开；`photo` 有的门只开一部分。
- `GO2_RUA_REAL_NOISE=1` 加上真机上见过的雷达重影和定位误差。

`office` 里实验室的内部是随手摆的，不代表真实房间。

## 可以试的指令

默认的 `clutter` 场景里依次说：

1. `去看看 A 房间里有什么`
2. `B 房间呢？`
3. `回到 A 房间的笔记本电脑旁边`

第三句要分清两个房间里的电脑，并在到达后拍照核对。

## 验收

从空地图开始，自动说完三句话，再用仿真里的真实位置检查有没有到：

```bash
bash rua/world/up.sh fresh
envs/sim/bin/python -m rua.world.rooms_accept
```

单元测试和停止检查不需要显卡：

```bash
envs/sim/bin/python -m unittest discover -s rua/tests -t .
envs/sim/bin/python -m rua.tests.stop_checks
```

## 在 RViz 里看

仿真用 DDS 发布数据，装了 ROS 2 的机器可以直接看雷达和狗的姿态：

```bash
bash rua/world/ros/view.sh
```

## 仿真和真狗差在哪

仿真通过，不等于真狗能走。原厂服务是照公开接口仿写的，下面这些只有真狗上才有：

- 原厂定位会在转身后突然跳一下。
- 雷达会扫到人、玻璃和狗自己的背。
- Wi-Fi 会变慢、会断。

这些问题和解法见 [真机上踩过的坑](field-notes.md)。

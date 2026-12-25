<div align="center">

# RUA · Robot Use Agent

**对机器狗说一句话，它自己看、自己走，到了再拍照告诉你结果。**

An LLM agent that maps, finds and walks to things on a Unitree Go2.

![Robot](https://img.shields.io/badge/Robot-Unitree%20Go2-111111)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![Simulation](https://img.shields.io/badge/Simulation-MuJoCo-C8F135)
![LLM](https://img.shields.io/badge/LLM-Qwen3.5--9B%20%7C%20Claude-6E56CF)

[介绍视频](#介绍视频) · [快速开始](#快速开始) · [系统组成](#系统组成) · [原子能力](#原子能力) · [实测结果](#实测结果) · [文档](#文档)

<img src="docs/images/hero-laptop.png" alt="仿真里的 Go2 收到“帮我到笔记本电脑旁边”后，正绕过椅子走向桌上的电脑" width="900">

<sub>MuJoCo 仿真：收到“帮我到笔记本电脑旁边”，先走到看得清的地方核对目标，再靠过去。</sub>

</div>

## 介绍视频

<div align="center">

<a href="https://raw.githubusercontent.com/wxqnl/RUA-GO2/main/docs/media/rua-intro.mp4"><img src="docs/images/video-cover.jpg" alt="下载 RUA 介绍视频" width="720"></a>

<sub>点图下载观看（MP4，9.5 MB），3 分 10 秒，无声。先看仿真里的完整流程和 18 项能力，2:03 起是真狗自己建图、走到瑜伽垫旁、再回起点。</sub>

</div>

真狗画面拍于 2026 年 12 月 25 日，加速的片段在画面上标了倍数。

## 它能做什么

- **自己建图。** 说“自己探索一下周围”，它边走边用雷达建图，到每个站位转身拍照。
- **记住东西在哪。** 从照片里认出沙发、纸箱、电脑，算出坐标，标到平面图上。
- **按名字走过去。** 说“走到沙发旁边”，或在地图上点一下，它规划路线、走过去、拍照核对。
- **随时能停。** 停止按钮直接到狗，不经过大模型。

大模型只决定“下一步调用哪项能力”。走路、避障和急停由程序和狗自己完成。

## 一次任务怎么走完

| | 步骤 | 谁来做 |
| --- | --- | --- |
| 1 | 听懂要求，列出计划 | 大模型 |
| 2 | 在地图里找目标，挑一个能走到的站位 | 大模型 + 场景记忆 |
| 3 | 检查电量、定位、距离上限，请人确认 | 检查层 |
| 4 | 规划路线，绕开家具，窄处贴正中走 | 程序 |
| 5 | 迈步、保持平衡、遇障停下 | 狗上的驱动和宇树运控 |
| 6 | 停稳后拍照，核对目标、距离和朝向 | 程序 + 视觉模型 |

<table>
<tr>
<td width="50%"><img src="docs/images/console-map.png" alt="控制台的平面图，标着房间和物体"></td>
<td width="50%"><img src="docs/images/console-3d.png" alt="控制台的三维重建视图"></td>
</tr>
<tr>
<td align="center"><sub>平面图：房间、门、物体和狗的位置</sub></td>
<td align="center"><sub>三维重建：VGGT + 雷达（可选，默认关闭）</sub></td>
</tr>
</table>

## 系统组成

```mermaid
flowchart TB
    H["人：网页或终端"]
    subgraph PC["电脑端"]
        direction LR
        L["大模型<br/>选下一步"] --> C["检查层<br/>参数 · 电量 · 上限 · 人工确认"]
        C --> S["原子能力<br/>建图 · 找物体 · 导航"]
        S <--> M[("场景记忆<br/>平面图 · 物体 · 照片")]
        M -. 结果送回 .-> L
    end
    subgraph DOCK["狗背上的拓展坞"]
        D["RUA 驱动<br/>雷达停障 · 窄过道 · 断线即停"]
    end
    subgraph GO2["宇树原厂服务"]
        direction LR
        N["SLAM 和导航"]
        P["运动控制"]
        T["XT16 雷达 · 相机"]
    end
    H -- 一句话 --> L
    PC <-- SSH --> DOCK
    DOCK <-- DDS --> GO2
    H == "停止，不经过大模型" ==> D
```

仿真和真狗用同一份驱动。MuJoCo 里照公开接口仿写了一套原厂服务，换到真狗时上层代码不用改。拓展坞上也不安装任何东西，驱动每次通过 SSH 送过去运行。

## 快速开始

### 1. 轻量模拟：任何电脑，不要显卡

```bash
git clone https://github.com/wxqnl/RUA-GO2.git
cd RUA-GO2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m rua sim
```

打开 <http://127.0.0.1:18863/>。默认用离线脚本代替大模型，适合先看界面和流程。

### 2. 接上大模型

本机有 [Ollama](https://ollama.com) 的视觉模型时，直接运行：

```bash
python -m rua sim --ollama 模型名
```

用 Claude 或其他兼容 OpenAI 接口的服务时，照 [`config.example.json`](config.example.json) 填好 `llm` 一段，再运行 `python -m rua sim --llm`。密钥只从环境变量读，不写进文件。

### 3. MuJoCo 完整仿真：Linux + NVIDIA 显卡

带真实步态、雷达和相机，三个房间、满屋家具。安装和场景切换见 [仿真说明](docs/simulation.md)。

### 4. 接真狗

> [!WARNING]
> 第一次请选空旷的地方，全程有人拿着遥控器。运动默认是锁着的，要你亲手打开。

步骤见 [真机说明](docs/real-robot.md)。

## 原子能力

| 类别 | 能力 | 做什么 |
| --- | --- | --- |
| 看 | `look` `view_map` `find_object` | 拍照，看标注地图，按名称找物体 |
| 看 | `get_state` `robot_status` | 查电量、定位、姿态、灯和避障 |
| 走 | `explore` `go_to` `walk` `stop` | 自主探索，走到目标旁，短距离移动，停下 |
| 建图 | `start_scan` `mark_place` `finish_scan` | 人用遥控器带着走一遍来建图 |
| 建图 | `locate` `name_room` | 重新定位，给房间起名 |
| 身体 | `gesture` | 站起、趴下、坐下、打招呼、跳舞等 12 个动作 |
| 身体 | `set_light` `set_avoidance` `confirm_standing` | 灯，原厂避障，请人确认站稳 |
| 任务 | `plan` `finish_task` | 列步骤，做完后核对结果 |
| 可选 | `reconstruct` | 用 VGGT 做三维重建，加 `--reconstruct` 打开 |

每项能力的参数、前置条件和失败时的返回都写在 [`rua/skills.py`](rua/skills.py)。距离、次数和电量由 [`rua/harness.py`](rua/harness.py) 把关，大模型绕不过去。

## 实测结果

真狗数据来自 2026 年 12 月 24 日，在一间办公室里测的。

| 真狗测试 | 结果 |
| --- | --- |
| 自主建图 | 约 7 分钟，走 7.1 米，拍 147 张照片，记下 30 个物体 |
| 走到纸箱旁 | 两次都到，误差 3.3 和 9.5 厘米 |
| 走到沙发旁 | 走 2.49 米，误差 2.8 厘米 |
| 回到起点 | 走 3.3 米，误差 10 厘米 |
| 走动中按停止 | 往前滑 3 厘米停住 |

| 仿真测试 | 结果 |
| --- | --- |
| 从空地图探索两个房间，再去 A 房间的电脑旁 | 全程走通，没有碰撞 |
| 0.55 米以上的直过道 | 全部走通，零碰撞 |
| 0.5 米直过道 | 15 次走通 13 次，另外 2 次自己停下 |

**还没在真狗上验证：** 窄过道、遇障自己绕路、有人站到面前时停下、跨房间任务。“到笔记本电脑旁边”在真狗上还没成功过。

## 已知问题

- 真狗不会倒着走，所以不进走到头掉不了头的窄死胡同。
- 整面落地玻璃仍可能被当成通路。
- 同一件家具可能被标成几个物体，数量不能当真。
- 小模型偶尔接不住上一句话。换模型或改提示词后，先跑 `python -m rua.tests.calls 3`。
- 同时打开 `robot.aisles`、`robot.narrow` 和 `robot.motion_extras` 时，驱动仍可能走旧的过门逻辑。

## 跑测试

```bash
python -m rua.tests.stop_checks                  # 13 项停止检查
python -m unittest discover -s rua/tests -t .    # 单元测试，要十分钟以上
```

只装基础依赖时，用到 MuJoCo、OpenCV 或 PyTorch 的测试会跳过或报错，完整环境见 [仿真说明](docs/simulation.md)。

2026 年 12 月 25 日发布前，在完整环境里跑了一遍：

| 测试 | 结果 |
| --- | --- |
| 停止检查 | 13 项全过 |
| 单元测试 | 510 项：503 过，2 失败，5 跳过 |
| DDS 测试（单独跑） | 3 项：2 过，1 报错 |

- 失败的两项在 `test_sim.py`：轻量模拟里电脑的定位误差是 36 和 40 厘米，超过了 30 厘米的门槛。换环境重跑时好时坏，原因还没查清。
- 报错的一项在 `test_native_dds.py`：动作被“这里太窄”的保护拦下。

## 目录

```text
rua/
├── agent.py  llm.py             大模型循环和模型接口
├── skills.py  harness.py        原子能力，检查与人工确认
├── explore.py  space.py         自主探索，房间和门的划分
├── inventory.py  target.py      认物体、记坐标、核对目标
├── recorder.py  register.py     关键帧，各圈雷达互相对齐
├── recon.py  bundle.py  fuse.py 三维重建（可选）
├── native/                      驱动：driver.py 在狗上跑，robot.py 在电脑上跑
├── world/                       MuJoCo 仿真和仿写的原厂服务
├── calib/                       头部相机标定
├── web/  console.py             网页控制台
└── tests/                       回归测试和物理检查
src/                             地图和规划的共用代码
scripts/                         启动脚本
docs/                            说明文档
```

## 文档

- [工作原理](docs/architecture.md)：大模型看到什么、地图怎么建、怎么保证安全
- [仿真说明](docs/simulation.md)：安装、场景、验收
- [真机说明](docs/real-robot.md)：接线、标定、第一次让它走
- [真机上踩过的坑](docs/field-notes.md)：仿真里看不出来的问题和解法

## 致谢和许可

- 三维重建用 [VGGT](https://github.com/facebookresearch/vggt)。公开的 VGGT-1B 权重只许非商业使用。
- 仿真步态来自 [rl_sar](https://github.com/fan-ziqi/rl_sar)（Apache-2.0），狗的模型来自 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)。
- 本地大模型用 [Qwen3.5-9B](https://www.modelscope.cn/models/RedHatAI/Qwen3.5-9B-FP8-dynamic) 和 [vLLM](https://github.com/vllm-project/vllm)。
- 真机接口来自 [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python)。

本项目与宇树科技没有隶属关系。本仓库暂未选定开源许可证，需要复用代码请先联系作者。

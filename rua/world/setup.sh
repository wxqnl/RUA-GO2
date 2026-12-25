#!/usr/bin/env bash
# 在 Linux + NVIDIA 机器上装好 RUA 的 MuJoCo 仿真和本地模型。所有内容（含缓存）都在 GO2_RUA 目录里，可以重复运行。
set -euo pipefail
R=${GO2_RUA:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
UV=${UV:-uv}
CONDA=${CONDA:-conda}
export UV_CACHE_DIR=$R/.cache/uv CONDA_PKGS_DIRS=$R/.cache/conda PIP_CACHE_DIR=$R/.cache/pip
export UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple UV_HTTP_TIMEOUT=300 PYTHONNOUSERSITE=1
FORGE=https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
cd "$R"

case ${1:-all} in
sim|all)        # 仿真 + 控制台。cyclonedds 0.10.2 的现成包只到 Python 3.10
    [ -x envs/sim/bin/python ] || "$CONDA" create -y -p envs/sim --override-channels -c "$FORGE" python=3.10
    "$UV" pip install -p envs/sim/bin/python cyclonedds==0.10.2 numpy==1.26.4 opencv-python-headless pillow mujoco anthropic
    # 行走策略是个 128 单元的小网络，CPU 版 PyTorch 足够
    "$UV" pip install -p envs/sim/bin/python torch --index-url https://mirrors.nju.edu.cn/pytorch/whl/cpu \
        || "$UV" pip install -p envs/sim/bin/python torch
    ;;&
vggt|all)
    [ -x envs/vggt/bin/python ] || "$UV" venv -p /usr/bin/python3.12 envs/vggt
    "$UV" pip install -p envs/vggt/bin/python torch torchvision "numpy<3" pillow huggingface_hub einops safetensors opencv-python-headless scipy
    ;;&
vlm|all)        # vLLM 自带一套固定版本的 torch，所以单独一个环境
    [ -x envs/vlm/bin/python ] || "$UV" venv -p /usr/bin/python3.12 envs/vlm
    "$UV" pip install -p envs/vlm/bin/python vllm modelscope
    ;;&
weights|all)
    envs/vlm/bin/modelscope download --model RedHatAI/Qwen3.5-9B-FP8-dynamic --local_dir models/qwen3.5-9b-fp8
    envs/vlm/bin/modelscope download --model facebook/VGGT-1B model.safetensors --local_dir models/vggt-1b
    ;;
esac

#!/usr/bin/env bash
# 在本机开、关整套 RUA，都只听 127.0.0.1，低优先级运行。仿真和真狗可以同时开。
#   vlm 本地大模型（两边共用）  world MuJoCo 世界  console 仿真控制台 18865  real 真狗控制台 18863，设置在 home/real/
#   bash rua/world/up.sh start|stop|status|fresh [vlm] [world] [console] [real]    不写名字就是仿真那三个
set -euo pipefail
DO=${1:-status}; ONLY=" ${*:2} "
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
R=${GO2_RUA:-$ROOT}
MODEL=$R/models/qwen3.5-9b-fp8
export GO2_RUA_HOME=$R/home PYTHONPATH=$ROOT:$R/sdk MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
export GO2_RUA_LAYOUT=${GO2_RUA_LAYOUT:-clutter} GO2_RUA_SIM_DOMAIN=${GO2_RUA_SIM_DOMAIN:-74}
export GO2_RUA_VIEW_PORT=18871 TMPDIR=$R/run OPENBLAS_NUM_THREADS=1
folder=$("$R/envs/sim/bin/python" -m rua.world.layouts)
if [ -n "$folder" ]; then GO2_RUA_HOME=$R/home/$folder; fi
place=${folder:-$GO2_RUA_LAYOUT}:$GO2_RUA_SIM_DOMAIN
export VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_WORKSPACE_BASE=$R/.cache      # 免去现场编译采样算子
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_CACHE_ROOT=$R/.cache/vllm XDG_CACHE_HOME=$R/.cache
mkdir -p "$R/run" "$R/logs"
cd "$ROOT"

wants() { [[ $ONLY == *" $1 "* ]] || { [ "$ONLY" = "  " ] && [ "$1" != real ]; }; }
alive() { [ -f "$R/run/$1.pid" ] && kill -0 "$(cat "$R/run/$1.pid")" 2>/dev/null; }

owned() {                                   # PID 文件可能来自上一次开机。只结束本目录启动的对应服务。
    local name=$1 pid=$2 expected
    [[ $pid =~ ^[1-9][0-9]*$ ]] && [ "$(readlink "/proc/$pid/cwd")" = "$PWD" ] || return 1
    case "$name" in
        console) expected='-m rua sim ' ;;
        real) expected='-m rua serve ' ;;
        world) expected='-m rua.world ' ;;
        vlm) expected="-m vllm.entrypoints.cli.main serve $MODEL " ;;
        *) return 1 ;;
    esac
    [[ $(tr '\0' ' ' < "/proc/$pid/cmdline") == *"$expected"* ]]
}

launch() {                                   # 名字 命令…：各自一个会话，方便整组结束
    local name=$1; shift
    alive "$name" && return
    setsid nohup nice -n 10 "$@" > "$R/logs/$name.log" 2>&1 < /dev/null &
    echo $! > "$R/run/$name.pid"
}

ready() {                                    # 名字 地址 秒数
    for ((i = 0; i < $3; i++)); do
        curl -sf -o /dev/null --max-time 2 "$2" && { echo "$1 已就绪"; return; }
        alive "$1" || break
        sleep 1
    done
    echo "$1 没有启动，日志末尾："; tail -n 15 "$R/logs/$1.log"; exit 1
}

settings() {                                 # 首次运行时生成配置，不覆盖改过的
    mkdir -p -m 700 "$GO2_RUA_HOME/sim"
    ln -sfn "$R/envs/vggt" "$GO2_RUA_HOME/venv"
    ln -sfn "$R/vggt" "$GO2_RUA_HOME/vggt"
    [ -f "$R/home/config.json" ] || cat > "$R/home/config.json" <<END
{"llm": {"provider": "openai", "model": "qwen3.5-9b", "base_url": "http://127.0.0.1:18080/v1", "api_key_env": "", "bbox": "norm1000",
 "extra": {"chat_template_kwargs": {"enable_thinking": true}, "max_tokens": 4096}}}
END
    if [ -n "$folder" ] && [ ! -f "$GO2_RUA_HOME/config.json" ]; then
        ln -s "$R/home/config.json" "$GO2_RUA_HOME/config.json"
    fi
    [ -f "$GO2_RUA_HOME/sim/config.json" ] || cat > "$GO2_RUA_HOME/sim/config.json" <<END
{"robot": {"interface": "lo", "speed": 0.4}, "vggt": {"model": "$R/models/vggt-1b/model.safetensors", "frames": 400}}
END
}

case $DO in
fresh)
    # 新一轮演示。保留配置、旧地图和执行记录，模型常驻。
    if { alive world || alive console; } && [ "$(cat "$R/run/layout" 2>/dev/null || true)" != "$place" ]; then
        echo "当前运行的场景、门态或干扰开关与要重置的不符"
        exit 1
    fi
    if alive console; then
        curl -fsS --max-time 4 http://127.0.0.1:18865/api/state | "$R/envs/sim/bin/python" -c '
import json,os,sys
s=json.load(sys.stdin)
if not s.get("sim") or s.get("layout") != os.environ["GO2_RUA_LAYOUT"]:
    sys.exit("当前控制台不是要重置的仿真场景")
if s["agent"]["busy"] or s.get("scan"):
    sys.exit("请等仿真任务结束再重新开始")'
    fi
    bash "$ROOT/rua/world/up.sh" stop console world
    if [ -d "$GO2_RUA_HOME/sim" ]; then
        backup=$(mktemp -d "$GO2_RUA_HOME/archive-$(date +%Y%m%d-%H%M%S)-XXXXXX")
        mv "$GO2_RUA_HOME/sim" "$backup/"
        mkdir -m 700 "$GO2_RUA_HOME/sim"
        if [ -f "$backup/sim/config.json" ]; then cp "$backup/sim/config.json" "$GO2_RUA_HOME/sim/"; fi
        echo "上轮数据保存在 $backup/sim"
    fi
    exec bash "$ROOT/rua/world/up.sh" start
    ;;
start)
    if { wants world || wants console; } && { alive world || alive console; } && [ "$(cat "$R/run/layout" 2>/dev/null || true)" != "$place" ]; then
        echo "已有其他场景正在运行。请结束任务后先执行 stop console world 再启动。"
        exit 1
    fi
    if wants world || wants console; then settings; echo "$place" > "$R/run/layout"; fi
    # 9B 的 FP8 权重约 13.5 GB，给它 0.66 的显存，剩下的留给 VGGT 和渲染
    wants vlm && launch vlm "$R/envs/vlm/bin/python" -m vllm.entrypoints.cli.main serve "$MODEL" --served-model-name qwen3.5-9b \
        --host 127.0.0.1 --port 18080 --max-model-len "${RUA_CONTEXT:-32768}" --max-num-seqs 8 \
        --gpu-memory-utilization "${RUA_GPU:-0.66}" --limit-mm-per-prompt '{"image": 24}' --skip-mm-profiling \
        --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
        --default-chat-template-kwargs '{"enable_thinking": false}' --generation-config vllm \
        --override-generation-config '{"temperature": 0}'
    wants world && launch world "$R/envs/sim/bin/python" -W ignore -m rua.world --layout "$GO2_RUA_LAYOUT"
    wants world && ready world http://127.0.0.1:18871/truth 60
    wants vlm && ready vlm http://127.0.0.1:18080/health 900
    wants console && launch console "$R/envs/sim/bin/python" -W ignore -m rua sim --llm --port 18865
    if wants real; then
        [ -f "$R/home/real/config.json" ] || { echo "缺少 $R/home/real/config.json，见 README「接真狗」"; exit 1; }
        GO2_RUA_HOME=$R/home/real launch real "$R/envs/sim/bin/python" -W ignore -m rua serve --port 18863
        ready real http://127.0.0.1:18863/ 40
    fi
    wants console && ready console http://127.0.0.1:18865/ 40
    exit 0
    ;;
stop)
    for name in real console world vlm; do
        wants "$name" || continue
        alive "$name" || { rm -f "$R/run/$name.pid"; continue; }
        pid=$(cat "$R/run/$name.pid")
        owned "$name" "$pid" || { echo "进程与 $name 不符，停止操作已取消"; exit 1; }
        kill -TERM "$pid"
        for ((i = 0; i < 20; i++)); do kill -0 "$pid" 2>/dev/null || break; sleep .5; done
        kill -KILL -- "-$pid" 2>/dev/null || true
        rm -f "$R/run/$name.pid"
        echo "$name 已关闭"
    done
    ;;
status)
    for name in vlm world console real; do alive "$name" && echo "$name 运行中" || echo "$name 未运行"; done
    nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
    ;;
*) echo "用法: $0 start|stop|status|fresh"; exit 2 ;;
esac

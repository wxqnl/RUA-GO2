#!/usr/bin/env bash
# 前台运行真机控制台。先配置连接，脚本不写配置、不解锁运动。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export GO2_RUA="${GO2_RUA:-$PWD}"
case "${1:-}" in
    start) shift ;;
    ""|-h|--help) echo '用法：scripts/real.sh start [--port 18863]  （Ctrl+C 退出）'; exit 0 ;;
    *) echo '请用 scripts/real.sh start 显式启动真机控制台' >&2; exit 2 ;;
esac
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
py=${PYTHON:-python3}
"$py" - <<'PY'
from rua.config import Config
config = Config()
if not config.path.is_file():
    raise SystemExit(f"请先检查真机连接和运动开关，再准备配置文件 {config.path}")
PY
exec "$py" -u -m rua serve "$@"

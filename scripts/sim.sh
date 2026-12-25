#!/usr/bin/env bash
# 从任意工作目录启动轻量仿真。额外参数原样传给 rua sim。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export GO2_RUA="${GO2_RUA:-$PWD}"
exec "${PYTHON:-python3}" -m rua sim "$@"

#!/usr/bin/env bash
# 在仿真机的桌面上打开 RViz 看仿真里的狗。先用 up.sh start 启动仿真。
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$here/../../.." && pwd)
R=${GO2_RUA:-$ROOT}
mkdir -p "$R/run"
PYTHONPATH=$ROOT:$R/sdk "$R/envs/sim/bin/python" -m rua.world.ros > "$R/run/go2.urdf"
source "$here/env.sh"
ros2 run robot_state_publisher robot_state_publisher "$R/run/go2.urdf" &
trap 'kill $!' EXIT
rviz2 -d "$here/go2.rviz"

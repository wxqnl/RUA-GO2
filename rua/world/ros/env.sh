# 用法：source rua/world/ros/env.sh，之后 ros2 topic list 等命令就能看到仿真里的狗。
# 只走 127.0.0.1，不会看到或碰到局域网里的其他机器人。
source /opt/ros/"${ROS_DISTRO:-jazzy}"/setup."$([ -n "${ZSH_VERSION:-}" ] && echo zsh || echo bash)"
export ROS_DOMAIN_ID=${GO2_RUA_SIM_DOMAIN:-74} RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)/fastdds.xml"

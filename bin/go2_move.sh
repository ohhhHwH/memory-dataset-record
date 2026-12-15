#!/usr/bin/env bash
# Onboard only. Build and previews never need a live ROS graph.
set -eo pipefail
cd "$(dirname "$0")/.."
export GO2_DEPLOY_DIR="${GO2_DEPLOY_DIR:-$HOME/.local/share/robonix-console/deployments/default}"
if [[ ${1:-} == build ]]; then
    cmake -S sdk/go2 -B build/go2 -DUNITREE_SDK2_DIR="${UNITREE_SDK2_DIR:-$GO2_DEPLOY_DIR/third_party/unitree_sdk2}"
    cmake --build build/go2 --target go2_sport_worker -j2
    exit
fi
if [[ ${1:-} == stop ]] && python3 -m scripts.go2.drive --notify-stop; then
    exit
fi
if [[ ${1:-} == check || ${1:-} == stop || " $* " == *" --confirm-clear "* ]]; then
    source /opt/ros/humble/setup.bash
    source "$GO2_DEPLOY_DIR/.runtime/unitree_ros2/install/local_setup.bash"
    sensor_env="$GO2_DEPLOY_DIR/packages/go2_sensors/.build/ros/install/local_setup.bash"
    if [[ -f "$sensor_env" && " $* " == *" --camera "* ]]; then
        source "$sensor_env"
    fi
fi
exec python3 -u -m scripts.go2.drive "$@"

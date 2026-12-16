#!/usr/bin/env bash
# Stationary, sensor-only GO2 diagnostic. No SDK or velocity publisher.
set -eo pipefail
cd "$(dirname "$0")/.."
export GO2_DEPLOY_DIR="${GO2_DEPLOY_DIR:-$HOME/.local/share/robonix-console/deployments/default}"
source /opt/ros/humble/setup.bash
source "$GO2_DEPLOY_DIR/.runtime/unitree_ros2/install/local_setup.bash"
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="enP8p1s0"/></Interfaces></General></Domain></CycloneDDS>'
mkdir -p datasets
out="$(mktemp -d "$PWD/datasets/go2_echo_$(date +%Y%m%d_%H%M%S).XXXXXXXX")"
python3 -u -m scripts.go2.explore.echo_map "$out/echo.npz" "$@"
python3 -m scripts.go2.explore.echo_plot "$out/echo.npz" "$out/GO2-echo-map.jpg"
printf 'GO2 JPG %s\n' "$out/GO2-echo-map.jpg"

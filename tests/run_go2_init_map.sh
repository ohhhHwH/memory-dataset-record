#!/usr/bin/env bash
# An isolated, real ROS 2 graph. No live robot interface or SDK binary is mounted.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d "${TMPDIR:-/tmp}/go2-init-map.XXXXXXXX")"
printf 'GO2 synthetic map, bag and validation logs: %s\n' "$work"
cp -R "$root"/{bin,scripts,templates} "$root/tests/"{go2_ros_e2e,go2_init_map_e2e,go2_simulated_move,go2_nav2_e2e,go2_rooms_e2e}.py "$work/"
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --volume "$work:/work" --workdir /work --env HOME=/tmp \
  --entrypoint bash "${GO2_TEST_IMAGE:-robonix-mapping:latest}" \
  -ec 'source /opt/ros/humble/setup.bash
       export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
       python3 -Bu go2_init_map_e2e.py
       python3 -Bu go2_nav2_e2e.py
       python3 -Bu go2_rooms_e2e.py --narrow
       python3 -Bu go2_rooms_e2e.py --strategy mrtsp'

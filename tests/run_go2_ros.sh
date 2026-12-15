#!/usr/bin/env bash
# Run the real recorder and assembler in a fresh, loopback-only ROS 2 graph.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d "${TMPDIR:-/tmp}/go2-ros.XXXXXXXX")"
printf 'Synthetic GO2 test logs and outputs: %s\n' "$work"
cp -R "$root"/{bin,scripts,templates} "$root/tests/go2_ros_e2e.py" "$work/"
docker run --rm --network none --user "$(id -u):$(id -g)" \
    --volume "$work:/work" --workdir /work --env HOME=/tmp \
    --entrypoint bash "${GO2_TEST_IMAGE:-robonix-mapping:latest}" \
    -ec 'source /opt/ros/humble/setup.bash && RMW_IMPLEMENTATION=rmw_cyclonedds_cpp python3 -u go2_ros_e2e.py'

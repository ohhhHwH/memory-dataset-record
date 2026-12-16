#!/usr/bin/env bash
# Stage 1. Continuous mapping, exploration, recording and export on a prepared GO2:
#   ~/memory-dataset-record/bin/go2_init_map.sh --explore-all --confirm-clear
# Leaving out --confirm-clear prevents any motion.
set -euo pipefail
cd "$(dirname "$0")/.."
exec ./bin/record_session.sh --platform go2 --init-map --session-type exploration --no-scene-snapshot "$@"

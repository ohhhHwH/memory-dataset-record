"""Run one supervised action during an already active GO2 recording."""

import os
from pathlib import Path
import signal
import subprocess

from .control.guard import AXES, PAIRS


ACTIONS = (*AXES, *PAIRS)
DRIVER = Path(__file__).resolve().parents[2] / "bin/go2_move.sh"
EVENTS = "control_events.jsonl"
TIMEOUT_NS = 45_000_000_000  # Includes startup, visual checks and a stop after each leg.


def check_options(args):
    if bool(args.sdk_action) != args.confirm_clear:
        raise ValueError("--sdk-action 和 --confirm-clear 需一起使用")
    if not args.sdk_action:
        return
    if args.probe or args.duration is not None or args.wait_for_motion or args.robonix_first:
        raise ValueError("--sdk-action 不能与 --probe、--duration、--wait-for-motion 或 --robonix-first 同用")
    if args.session_type != "capture" or args.camera != "front" or args.domain_id not in (None, 0):
        raise ValueError("SDK 动作录制仅支持 capture、前视相机和 ROS Domain 0")


def start(session, args):
    check_options(args)
    path = session / EVENTS
    if args.sdk_action not in ACTIONS or not session.is_dir() or path.exists() or path.is_symlink():
        raise RuntimeError("动作非法、录制目录未就绪或控制事件文件已存在")
    return subprocess.Popen(
        [str(DRIVER), args.sdk_action, "--camera", "--confirm-clear", "--events-out", str(path)],
        stdin=subprocess.DEVNULL, start_new_session=True,
        env=dict(os.environ, GO2_RECORDER_PID=str(os.getpid())),
    )


def finish(process):
    if process.poll() is None:
        # Interrupt both the supervisor and any active worker. Give StopMove time to finish.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            return process.wait(timeout=6)
        except subprocess.TimeoutExpired:
            process.kill()
    return process.wait()

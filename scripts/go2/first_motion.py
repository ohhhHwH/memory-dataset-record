"""Coordinate one guarded, forward-only Robonix probe with a Jetson capture.

Run from the workstation with python3 -m scripts.go2.first_motion. Never
generate site acknowledgements, arm the chassis or own a velocity channel.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time

from .motion import verify_result


LAUNCHER = "scripts/start_first_motion_corrected.sh"
REQUIRED_FILES = ("GO2_FIRST_MOTION_PERMIT_FILE", "GO2_FIRST_MOTION_STATE_EVIDENCE",
                  "GO2_FIRST_MOTION_DDS_IDENTITY_EVIDENCE", "GO2_TIMESTAMP_APPROVAL_FILE")


def prerequisites(deploy, env):
    """Cheap local checks only. The upstream launcher enforces the full policy."""
    missing = []
    if not os.access(deploy / LAUNCHER, os.X_OK):
        missing.append(LAUNCHER)
    if env.get("GO2_FIRST_MOTION_TRANSPORT") != "wireless-private":
        missing.append("GO2_FIRST_MOTION_TRANSPORT=wireless-private")
    for key in ("GO2_NETWORK_INTERFACE", "GO2_FIRST_MOTION_ACK", "GO2_OPERATOR_PRESENT",
                "GO2_SAFETY_ACK", "GO2_ALLOW_MOTION", "GO2_SITE_SAFETY_ACK", "GO2_WIRELESS_MOTION_ACK"):
        if not env.get(key):
            missing.append(key)
    for key in REQUIRED_FILES:
        path = Path(env.get(key, ""))
        if not path.is_absolute() or path.is_symlink() or not path.is_file():
            missing.append(key)
    return missing


def record_command(jetson, directory, number):
    if not re.fullmatch(r"[a-z_][a-z0-9_-]*@[a-zA-Z0-9][a-zA-Z0-9.-]*", jetson):
        raise ValueError("--jetson 需要 user@host")
    if not directory.is_absolute() or not re.fullmatch(r"[0-9]+", number):
        raise ValueError("请指定 Jetson 上的绝对目录和数字会话编号")
    remote = (f"cd {shlex.quote(str(directory))} && exec ./bin/record_session.sh --platform go2 {number} "
              "robonix-first --duration 3 --wait-for-motion --motion-preroll 1 --motion-timeout 120 "
              "--robonix-first --no-scene-snapshot")
    return ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=8",
            "-oServerAliveInterval=2", "-oServerAliveCountMax=2", jetson, remote]


def result_for_run(deploy, log, started):
    paths = re.findall(r"^Evidence: (.+)$", log, flags=re.MULTILINE)
    if len(paths) != 1:
        raise RuntimeError("未得到唯一首测报告")
    path = Path(paths[0])
    if (path.is_symlink() or not path.match("first-motion-*.json")
            or path.resolve().parent != (deploy / "logs/go2-motion").resolve()):
        raise RuntimeError("首测报告路径不符")
    evidence = json.loads(path.read_text())
    if not started <= evidence["started_unix_ns"] <= evidence["finished_unix_ns"] <= time.time_ns():
        raise RuntimeError("首测报告不属于本次运行")
    return verify_result(evidence)


def _stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=35)  # let the upstream launcher run its STOP and cleanup traps
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise RuntimeError("进程未按时退出，请现场确认急停并保留日志")


def _run_probe(deploy, recorder):
    started = time.time_ns()
    deadline = time.monotonic() + 100
    with tempfile.TemporaryFile(mode="w+") as log:
        proc = subprocess.Popen([str(deploy / LAUNCHER)], cwd=deploy, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while proc.poll() is None:
                if recorder.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("录制器退出或首测超时")
                time.sleep(0.05)
        finally:
            _stop(proc)
            log.seek(0)
            output = log.read()
            print(output, flush=True)
        if proc.returncode:
            raise RuntimeError(f"上游首测失败，退出码 {proc.returncode}")
        return result_for_run(deploy, output, started)


def coordinate(deploy, command):
    # SSH carries only recording and evidence. The reference controller uses
    # its own private transport, watchdogs, permission files and stop logic.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "recorder.log"
        with path.open("w") as output, path.open() as stream:
            proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=output, stderr=output, text=True)
            try:
                deadline = time.monotonic() + 55
                pending = ""
                while proc.poll() is None:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Jetson 录制器未按时就绪")
                    pending += stream.read()
                    lines = pending.split("\n")
                    pending = lines.pop()
                    for line in lines:
                        print(line, flush=True)
                        match = re.fullmatch(r"GO2_READY robonix-first ([0-9a-f]{32})", line)
                        if match and proc.poll() is None:
                            result = _run_probe(deploy, proc)
                            proc.stdin.write(json.dumps({"session_id": match[1], "result": result}) + "\n")
                            proc.stdin.close()
                            return proc.wait(timeout=50)
                    time.sleep(0.05)
                raise RuntimeError("Jetson 未就绪即退出，未启动首测")
            finally:
                if not proc.stdin.closed:
                    proc.stdin.close()
                _stop(proc)
                print(pending + stream.read(), end="")


def main():
    parser = argparse.ArgumentParser(description="关联 Robonix 受控首测及 Jetson 3 秒双雷达录制，仅支持前进")
    parser.add_argument("--deployment", type=Path, required=True, help="受审核的工作站 GO2 部署目录")
    parser.add_argument("--execute", action="store_true", help="显式运行一次上游首测，默认仅检查本地前提")
    parser.add_argument("--jetson")
    parser.add_argument("--remote-dir", type=Path)
    parser.add_argument("--session")
    args = parser.parse_args()
    deploy = args.deployment.resolve()
    missing = prerequisites(deploy, os.environ)
    print(json.dumps({"missing": missing, "execute_requested": args.execute}))
    if missing or not args.execute:
        return 2 if missing else 0
    if not (args.jetson and args.remote_dir and args.session):
        parser.error("执行时需要 --jetson、--remote-dir、--session")

    def interrupt(*_):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    try:
        return coordinate(deploy, record_command(args.jetson, args.remote_dir, args.session))
    except KeyboardInterrupt:
        return 130
    except (KeyError, OSError, ValueError, TypeError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"首测未通过: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

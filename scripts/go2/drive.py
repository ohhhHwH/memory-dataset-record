"""Onboard SDK2 short moves. No motion without a live supervisor and a clear-site flag."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys

from .control.guard import AXES, PAIRS, plan
from .control.state import Monitor
from .control.camera import FrontCamera

from .control.session import CANCEL, EVENTS, WORKER, Session, emit, notify_stop


def onboard_interface():
    route = json.loads(subprocess.check_output(["ip", "-j", "-4", "route", "get", "192.168.123.161"]))[0]
    if route.get("gateway") or route.get("dev") != "enP8p1s0" or route.get("prefsrc") != "192.168.123.18":
        raise RuntimeError("此入口仅用于 GO2 板载 Jetson 的内网直连")
    return route["dev"]


def claim_owner(iface):
    """One lease across the entire explore run, including replanning pauses."""
    name = b"\0robonix-go2-sport-owner-" + iface.encode()
    inherited = os.environ.pop("GO2_EXPLORE_OWNER_FD", None)
    if inherited is not None:
        if int(inherited) < 3 or os.environ.get("GO2_RECORDER_PID") != str(os.getppid()):
            raise RuntimeError("无效的探索监督进程")
        owner = socket.socket(fileno=int(inherited))
        if owner.type != socket.SOCK_DGRAM or owner.getsockname() != name:
            owner.close()
            raise RuntimeError("无效的探索控制权")
        return owner
    owner = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        owner.bind(name)
    except OSError as exc:
        owner.close()
        raise RuntimeError("SDK 已被其他控制器占用，禁止双控") from exc
    return owner


def run(action, moves, *, operator_clear=False, classic=True, camera=False, frames_out=None):
    if moves and not operator_clear:
        raise RuntimeError("未确认现场净空")
    if not os.access(WORKER, os.X_OK):
        raise RuntimeError("请先运行 ./bin/go2_move.sh build")
    iface = onboard_interface()
    deploy = Path(os.environ.get("GO2_DEPLOY_DIR", Path.home()/".local/share/robonix-console/deployments/default"))
    os.environ.update(RMW_IMPLEMENTATION="rmw_cyclonedds_cpp", ROS_DOMAIN_ID="0", ROS_LOCALHOST_ONLY="0",
                      CYCLONEDDS_URI=f'<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="{iface}"/>'
                                     '</Interfaces></General></Domain></CycloneDDS>')
    with claim_owner(iface) as owner, socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as cancel:
        if moves:
            cancel.bind(CANCEL)
        import rclpy
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        node = rclpy.create_node("go2_short_move_monitor", enable_rosout=False, start_parameter_services=False)
        try:
            m = Monitor(node, deploy, action == "stop", operator_clear)
            session = Session(m, lambda: rclpy.spin_once(node, timeout_sec=.008), owner, cancel, iface, classic)
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(sig, session.interrupt)
            with contextlib.ExitStack() as stack:
                if camera and action != "stop":
                    if frames_out:
                        frames_out.mkdir(parents=True)
                    session.camera = FrontCamera(frames_out)
                    session.camera.start(stack, node, session.spin, deploy, iface)
                    ros_spin = session.spin
                    def spin_with_camera():
                        ros_spin()
                        session.camera.poll()
                    session.spin = spin_with_camera
                session.execute(action, moves)
        finally:
            node.destroy_node()
            rclpy.shutdown()


def main():
    if sys.argv[1:] == ["--notify-stop"]:
        return 0 if notify_stop() else 1
    parser = argparse.ArgumentParser(description="GO2 SDK2 板载短动作。默认仅预览。", allow_abbrev=False)
    parser.add_argument("action", choices=[*AXES, *PAIRS, "check", "stop"])
    parser.add_argument("--camera", action="store_true", help="前摄运动感知，转向时校验画面方向")
    parser.add_argument("--frames-out", type=Path, help="可选，保存缩小后的灰度帧到新目录")
    parser.add_argument("--events-out", type=Path, help="写入新的 JSONL 文件，包含录制时间戳和控制事件")
    parser.add_argument("--speed", type=float, help="正值，平移 m/s 或转向 rad/s")
    parser.add_argument("--seconds", type=float, default=.8, help="每段秒数，默认 0.8")
    parser.add_argument("--classic-walk", action=argparse.BooleanOptionalAction, default=True,
                        help="默认每段前请求官方经典步态，停车后不强制切换步态")
    parser.add_argument("--confirm-clear", action="store_true",
                        help="实机执行，已站稳、无外接线、全程含后方盲区净空且现场可急停")
    args = parser.parse_args()
    if args.frames_out and not args.camera:
        parser.error("--frames-out 需要 --camera")
    stream = token = None
    try:
        if args.events_out:
            stream = args.events_out.open("x", encoding="utf-8")
            token = EVENTS.set(stream)
        moves = [] if args.action in ("stop", "check") else plan(args.action, args.speed, args.seconds)
        if moves and not args.confirm_clear:
            emit(status="PREVIEW", commands=moves, classic_walk=args.classic_walk, real_motion=False)
        else:
            run(args.action, moves, operator_clear=args.confirm_clear, classic=args.classic_walk,
                camera=args.camera, frames_out=args.frames_out)
            emit("control_finished", status="PASS", action=args.action)
    except Exception as exc:
        emit("control_finished", status="FAIL", reason=str(exc))
        return 1
    finally:
        if token is not None:
            EVENTS.reset(token)
            stream.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

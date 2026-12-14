#!/usr/bin/env python3
"""Record a GO2 patrol without starting the navigation or mapping stack."""

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
import fcntl
from ipaddress import IPv4Address
import json
import math
import os
from pathlib import Path
import selectors
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from xml.sax.saxutils import quoteattr

import yaml

from session_metadata import GO2_PLATFORM


PROJECT = Path(__file__).resolve().parent.parent
CONSOLE = Path.home() / ".local/share/robonix-console"
GO2_CONTROL_IP = "192.168.123.161"
CORRECTED = "/robonix/time_corrected/raw/utlidar"
PC2 = "sensor_msgs/msg/PointCloud2"
IMAGE = "sensor_msgs/msg/Image"
CAMERA_INFO = "sensor_msgs/msg/CameraInfo"
IMU = "sensor_msgs/msg/Imu"
ODOM = "nav_msgs/msg/Odometry"
REQUIRED = ("rgb", "lidar", "odom")
MID360_PORTS = {"mid360_lidar": ("points", 56301), "mid360_imu": ("imu", 56401)}
UDP_HEADER = struct.Struct("<QI")


def _settings() -> dict:
    path = CONSOLE / "state/settings.json"
    if not path.exists():
        return {}
    values = json.loads(path.read_text(encoding="utf-8")).get("variables", {})
    return values if isinstance(values, dict) else {}


def _route(address: str, interface: str | None = None) -> dict:
    command = ["ip", "-j", "route", "get", address]
    if interface:
        command.extend(["oif", interface])
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"无法找到到 {address} 的路由: {result.stderr.strip()}")
    routes = json.loads(result.stdout)
    if not routes or "dev" not in routes[0]:
        raise RuntimeError(f"无法找到到 {address} 的接口")
    return routes[0]


def _configure_ros(args, settings: dict) -> tuple[str, int]:
    interface = args.interface or os.environ.get("GO2_NETWORK_INTERFACE") or settings.get("GO2_NETWORK_INTERFACE")
    if not interface:
        route = _route(GO2_CONTROL_IP)
        if route.get("gateway"):
            raise RuntimeError("未找到 GO2 直连网口，请用 --interface 指定")
        interface = route["dev"]
    socket.if_nametoindex(interface)
    domain = args.domain_id
    if domain is None:
        domain = int(os.environ.get("ROS_DOMAIN_ID", settings.get("ROS_DOMAIN_ID", 0)))
    if not 0 <= domain <= 232:
        raise ValueError("ROS Domain ID 必须在 0–232 之间")
    os.environ.update(
        RMW_IMPLEMENTATION="rmw_cyclonedds_cpp",
        ROS_DOMAIN_ID=str(domain),
        ROS_LOCALHOST_ONLY="0",
        CYCLONEDDS_URI=(
            "<CycloneDDS><Domain><General><Interfaces>"
            f"<NetworkInterface name={quoteattr(interface)}/>"
            "</Interfaces></General></Domain></CycloneDDS>"
        ),
    )
    return interface, domain


def _stop(process: subprocess.Popen, stop_signal=signal.SIGTERM, timeout: float = 5) -> int:
    if process.poll() is None:
        process.send_signal(stop_signal)
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
    return process.wait()


def _start_camera(stack: ExitStack, deploy: Path, scratch: Path, interface: str, domain: int) -> None:
    sensors = deploy / "packages/go2_sensors/.build"
    camera = sensors / "camera-daemon/install"
    daemon = camera / "bin/go2_camera_daemon"
    bridge = sensors / "ros/install/go2_sensors/lib/go2_sensors/go2_camera_bridge"
    for executable in (daemon, bridge):
        if not os.access(executable, os.X_OK):
            raise RuntimeError(f"无 RGB 发布者且缺少板载相机组件: {executable}")
    socket_path = scratch / "camera.sock"
    daemon_env = dict(os.environ, LD_LIBRARY_PATH=str(camera / "lib"))
    camera_process = subprocess.Popen(
        [str(daemon), "--interface", interface, "--domain-id", str(domain),
         "--socket", str(socket_path), "--fps", "5"],
        env=daemon_env, stdin=subprocess.DEVNULL, start_new_session=True,
    )
    stack.callback(_stop, camera_process)
    bridge_process = subprocess.Popen(
        [str(bridge), "--ros-args", "-r", "__node:=go2_record_camera",
         "-p", f"camera.socket_path:={socket_path}", "--log-level", "warn"],
        stdin=subprocess.DEVNULL, start_new_session=True,
    )
    stack.callback(_stop, bridge_process)


def _discover(args, stack: ExitStack, deploy: Path, scratch: Path, interface: str, domain: int):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from rosidl_runtime_py.utilities import get_message
    from sensor_msgs.msg import Image

    prefix = "/camera" if args.camera == "front" else "/go2/d435i"
    rgb = f"{prefix}/color/image_raw"
    candidates = {
        "rgb": ((rgb,), IMAGE),
        "rgb_info": ((f"{prefix}/color/camera_info",), CAMERA_INFO),
        "lidar": (("/scanner/cloud", f"{CORRECTED}/cloud", "/utlidar/cloud"), PC2),
        "imu": (("/scanner/imu", "/imu/data", f"{CORRECTED}/imu", "/utlidar/imu"), IMU),
        "odom": (("/odom", f"{CORRECTED}/robot_odom", "/utlidar/robot_odom"), ODOM),
    }
    if args.camera == "d435i":
        candidates.update(
            depth=((f"{prefix}/aligned_depth_to_color/image_raw",), IMAGE),
            depth_info=((f"{prefix}/aligned_depth_to_color/camera_info",), CAMERA_INFO),
        )

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("go2_patrol_record_probe", enable_rosout=False, start_parameter_services=False)
    try:
        start = time.monotonic()
        while time.monotonic() - start < 2:
            rclpy.spin_once(node, timeout_sec=0.2)
        if args.camera == "front" and node.count_publishers(rgb) == 0:
            print("启动本次录制专用的只读前视相机桥")
            _start_camera(stack, deploy, scratch, interface, domain)

        frames = []
        node.create_subscription(Image, rgb, lambda msg: frames.append((msg.width, msg.height)),
                                 qos_profile_sensor_data)
        deadline = time.monotonic() + 12
        while not frames and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
        if not frames:
            raise RuntimeError(f"没有收到 RGB 帧: {rgb}")

        advertised = dict(node.get_topic_names_and_types())
        topics = {"depth": None, "depth_info": None}
        for role, (names, message_type) in candidates.items():
            topics[role] = next((name for name in names if message_type in advertised.get(name, ())
                                 and node.count_publishers(name)), None)

        if not args.no_mid360:
            for role, name in (("mid360_lidar", "/livox/lidar"), ("mid360_imu", "/livox/imu")):
                if not node.count_publishers(name):
                    continue
                valid_types = (PC2, "livox_ros_driver2/msg/CustomMsg") if role == "mid360_lidar" else (IMU,)
                for message_type in advertised.get(name, ()):
                    if message_type not in valid_types:
                        continue
                    try:
                        get_message(message_type)
                    except ImportError:
                        continue
                    topics[role] = name
                    break
        missing = [role for role in REQUIRED if not topics[role]]
        if missing:
            raise RuntimeError(f"GO2 必需的话题无发布者: {', '.join(missing)}")
        return topics, frames[0]
    finally:
        node.destroy_node()
        rclpy.shutdown()


def _mid360_sockets(stack: ExitStack, args, interface: str, topics: dict):
    receiver = stack.enter_context(selectors.DefaultSelector())
    if args.no_mid360 or all(topics.get(role) for role in MID360_PORTS):
        return receiver, None
    try:
        bind_ip = _route(str(args.mid360_ip), interface).get("prefsrc")
        if not bind_ip:
            raise RuntimeError("接口未分配可用于 MID-360 的 IPv4 地址")
    except (RuntimeError, OSError) as exc:
        print(f"MID-360 UDP 接收未启用: {exc}", file=sys.stderr)
        return receiver, None

    for role, (channel, port) in MID360_PORTS.items():
        if topics.get(role):
            continue
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)
            sock.bind((bind_ip, port))
        except OSError as exc:
            sock.close()
            print(f"MID-360 {channel} UDP 端口 {port} 不可用: {exc}", file=sys.stderr)
            continue
        stack.enter_context(sock)
        receiver.register(sock, selectors.EVENT_READ, (channel, port))
    return receiver, bind_ip


def _record(session: Path, topics: dict, args, interface: str) -> tuple[int, dict]:
    bag_topics = sorted({topic for topic in topics.values() if topic} | {"/tf", "/tf_static"})
    print(f"录制目录: {session}\n话题: {' '.join(bag_topics)}\n按 Ctrl-C 停止录制")
    command = ["ros2", "bag", "record", "--storage", "sqlite3", "-o", str(session), *bag_topics]
    counts = Counter()
    streams = {}
    with tempfile.TemporaryDirectory(prefix=".go2-udp-", dir=session.parent) as udp_temp, ExitStack() as stack:
        receiver, bind_ip = _mid360_sockets(stack, args, interface, topics)
        files = stack.enter_context(ExitStack())
        stopping = False

        def request_stop(_sig, _frame):
            nonlocal stopping
            stopping = True

        handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            bag = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
            deadline = time.monotonic() + args.duration if args.duration else math.inf
            try:
                while not stopping and bag.poll() is None and time.monotonic() < deadline:
                    interval = min(0.2, max(0.0, deadline - time.monotonic()))
                    if not receiver.get_map():
                        time.sleep(interval)
                        continue
                    for key, _ in receiver.select(interval):
                        channel, port = key.data
                        data, source = key.fileobj.recvfrom(65535)
                        if source != (str(args.mid360_ip), port - 1):
                            continue
                        if channel not in streams:
                            path = Path(udp_temp) / f"{channel}.bin"
                            streams[channel] = files.enter_context(path.open("wb"))
                        stream = streams[channel]
                        stream.write(UDP_HEADER.pack(time.time_ns(), len(data)))
                        stream.write(data)
                        counts[channel] += 1
            finally:
                exit_code = _stop(bag, signal.SIGINT, timeout=25)
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
        files.close()

        captured = {}
        if counts and session.is_dir():
            output = session / "mid360_udp"
            output.mkdir()
            for channel, count in counts.items():
                path = output / f"{channel}.bin"
                (Path(udp_temp) / path.name).replace(path)
                captured[channel] = {"file": str(path.relative_to(session)), "packets": count}
        udp = {"source_ip": str(args.mid360_ip), "host_ip": bind_ip, "streams": captured}
    return exit_code, udp


def _raw_session(number: str | None) -> Path:
    root = PROJECT / "raw"
    root.mkdir(exist_ok=True)
    if number is None:
        numbers = [int(path.name[8:]) for path in root.glob("session_*") if path.name[8:].isdecimal()]
        number = str(max(numbers, default=0) + 1)
    path = root / f"session_{int(number):03d}"
    if path.exists() or path.is_symlink():
        raise RuntimeError(f"会话已存在: {path}")
    return path


def _copy_memory(session: Path) -> None:
    graph = os.environ.get("MEMORY_GRAPH")
    if not graph:
        return
    try:
        with tempfile.TemporaryDirectory(prefix=".memory-", dir=session) as scratch:
            memory = Path(scratch) / "memory"
            memory.mkdir()
            shutil.copy2(graph, memory / "graph_store.json")
            images = os.environ.get("MEMORY_IMAGES")
            if images:
                shutil.copytree(images, memory / "images")
            memory.replace(session / "memory")
    except OSError as exc:
        print(f"记忆快照拷贝失败: {exc}", file=sys.stderr)


def _write_metadata(session: Path, args, interface: str, domain: int, started: str, topics: dict,
                    size: tuple[int, int], exit_code: int, udp: dict) -> bool:
    bag_metadata = session / "metadata.yaml"
    if not bag_metadata.is_file():
        raise RuntimeError(f"rosbag2 未写出 metadata.yaml，请检查 {session}（退出码 {exit_code}）")
    info = yaml.safe_load(bag_metadata.read_text(encoding="utf-8"))["rosbag2_bagfile_information"]
    counts = {item["topic_metadata"]["name"]: item["message_count"] for item in info["topics_with_message_count"]}
    missing = [topics[role] for role in REQUIRED if not counts.get(topics[role])]
    complete = exit_code in (0, 130, -signal.SIGINT) and not missing
    meta = {
        "session_id": session.name[8:], "timestamp": started, "map_id": args.map_id,
        "platform": GO2_PLATFORM, "operator_notes": args.notes,
        "recording_status": "complete" if complete else "incomplete",
        "ros": {"rmw": "rmw_cyclonedds_cpp", "domain_id": domain, "interface": interface},
        "topics": topics, "message_counts": counts,
        "sensor_configs": {
            "camera": {"model": "GO2 forward RGB" if args.camera == "front" else "Intel RealSense D435i",
                       "width": size[0], "height": size[1]},
            "lidar": {"model": "Unitree UniLiDAR"},
        },
        "mid360_udp": udp,
    }
    pending = session / ".meta.yaml.tmp"
    pending.write_text(yaml.safe_dump(meta, allow_unicode=True, sort_keys=False), encoding="utf-8")
    pending.replace(session / "meta.yaml")
    if missing:
        print(f"rosbag2 缺少必需数据: {', '.join(missing)}", file=sys.stderr)
    elif not complete:
        print(f"rosbag2 退出码: {exit_code}", file=sys.stderr)
    for role in REQUIRED:
        print(f"{topics[role]}: {counts.get(topics[role], 0)} 条")
    if not args.no_mid360:
        for role, (channel, _) in MID360_PORTS.items():
            ros_count = counts.get(topics.get(role), 0)
            udp_count = udp["streams"].get(channel, {}).get("packets", 0)
            print(f"MID-360 {channel}: {ros_count} 条 ROS 消息，{udp_count} 个 UDP 包")
    return complete


def main() -> int:
    parser = argparse.ArgumentParser(description="在 GO2 Jetson 上录制巡检 rosbag2")
    parser.add_argument("session", nargs="?", help="十进制会话编号，默认自动分配")
    parser.add_argument("notes", nargs="?", default="", help="巡检备注")
    parser.add_argument("--interface", help="GO2 侧以太网接口，如 enP8p1s0")
    parser.add_argument("--domain-id", type=int, help="ROS Domain ID，默认取现场配置或 0")
    parser.add_argument("--camera", choices=("front", "d435i"), default="front", help="主相机，默认 GO2 前视 RGB")
    parser.add_argument("--duration", type=float, help="录制秒数，省略则由 Ctrl-C 停止")
    parser.add_argument("--map", dest="map_id", default="", help="当前巡检的地图 ID")
    parser.add_argument("--mid360-ip", type=IPv4Address, default="192.168.123.147", help="外接 MID-360 IPv4 地址")
    parser.add_argument("--no-mid360", action="store_true", help="跳过外接 MID-360")
    args = parser.parse_args()
    if args.session is not None and not args.session.isdecimal():
        parser.error("会话编号必须为十进制数字")
    if args.map_id and (Path(args.map_id).name != args.map_id or args.map_id in (".", "..")):
        parser.error("地图 ID 必须是单个目录名")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration 必须是有限的正数")

    deploy = Path(os.environ.get("GO2_DEPLOY_DIR", CONSOLE / "deployments/default")).expanduser()
    try:
        settings = _settings()
        interface, domain = _configure_ros(args, settings)
        session = _raw_session(args.session)
        with tempfile.TemporaryDirectory(prefix="go2-record-") as scratch, ExitStack() as stack:
            lock = stack.enter_context((session.parent / f".{session.name}.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"会话正在录制: {session}") from exc
            if session.exists():
                raise RuntimeError(f"会话已存在: {session}")
            topics, size = _discover(args, stack, deploy, Path(scratch), interface, domain)
            started = datetime.now().astimezone().isoformat(timespec="seconds")
            exit_code, udp = _record(session, topics, args, interface)
        if not _write_metadata(session, args, interface, domain, started, topics, size, exit_code, udp):
            return 1

        _copy_memory(session)

        maps_dir = settings.get("GO2_MAPS_DIR") or deploy / "console-data/maps"
        snapshot = [sys.executable, str(PROJECT / "scripts/snapshot_ground_truth.py"), session.name[8:],
                    "--maps-dir", str(maps_dir)]
        if args.map_id:
            snapshot.extend(["--expected-map", args.map_id])
        if subprocess.run(snapshot, check=False).returncode:
            print("本次仅归档传感器数据，Scene 快照未生成")
        print(f"录制完成: {session}")
        return 0
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, RuntimeError, ValueError, yaml.YAMLError) as exc:
        print(f"GO2 录制失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

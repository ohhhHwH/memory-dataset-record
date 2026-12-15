#!/usr/bin/env python3
"""Record GO2 sensor data alongside an operator, mapping, or patrol session."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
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
import sqlite3
import subprocess
import sys
import tempfile
import time
from uuid import uuid4
from xml.sax.saxutils import quoteattr

import yaml

from session_metadata import GO2_PLATFORM, MOTION_MIN_DISTANCE_M
from mid360 import RECORD_HEADER, parse_packet


PROJECT = Path(__file__).resolve().parent.parent
CONSOLE = Path.home() / ".local/share/robonix-console"
GO2_CONTROL_IP = "192.168.123.161"
CORRECTED = "/robonix/time_corrected/raw/utlidar"
PC2 = "sensor_msgs/msg/PointCloud2"
IMAGE = "sensor_msgs/msg/Image"
CAMERA_INFO = "sensor_msgs/msg/CameraInfo"
IMU = "sensor_msgs/msg/Imu"
ODOM = "nav_msgs/msg/Odometry"
MAP = "nav_msgs/msg/OccupancyGrid"
MAP_POSES = ("geometry_msgs/msg/PoseStamped", "geometry_msgs/msg/PoseWithCovarianceStamped", ODOM)
REQUIRED = ("rgb", "lidar", "imu", "odom")
MID360_PORTS = {"mid360_lidar": ("points", 56301), "mid360_imu": ("imu", 56401)}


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
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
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
    if args.session_type != "capture":
        candidates.update(
            map=(("/map", "/robonix/map/occupancy_grid"), MAP),
            tf=(("/tf",), "tf2_msgs/msg/TFMessage"),
            tf_static=(("/tf_static",), "tf2_msgs/msg/TFMessage"),
        )

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("go2_patrol_record_probe", enable_rosout=False, start_parameter_services=False)
    stack.callback(rclpy.shutdown)
    stack.callback(node.destroy_node)
    start = time.monotonic()
    while time.monotonic() - start < 2:
        rclpy.spin_once(node, timeout_sec=0.2)
    if args.camera == "front" and node.count_publishers(rgb) == 0:
        print("启动本次录制专用的只读前视相机桥", flush=True)
        _start_camera(stack, deploy, scratch, interface, domain)

    frames = []
    subscription = node.create_subscription(
        Image, rgb, lambda msg: frames.append((msg.width, msg.height)) if msg.width and msg.height and msg.data else None,
        qos_profile_sensor_data,
    )
    try:
        deadline = time.monotonic() + 12
        while not frames and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
        if not frames:
            raise RuntimeError(f"没有收到 RGB 帧: {rgb}")
    finally:
        node.destroy_subscription(subscription)

    advertised = dict(node.get_topic_names_and_types())
    topics = {"depth": None, "depth_info": None}
    types = {}
    for role, (names, message_type) in candidates.items():
        topics[role] = next((name for name in names if message_type in advertised.get(name, ())
                             and node.count_publishers(name)), None)
        types[role] = message_type
    alternatives = {}
    if args.session_type != "capture":
        alternatives.update(
            map_pose=("/robonix/map/pose", MAP_POSES),
            map_lifecycle=(args.map_lifecycle_topic, ("map/msg/MapLifecycle",)),
        )
    if not args.no_mid360:
        alternatives.update(
            mid360_lidar=("/livox/lidar", (PC2, "livox_ros_driver2/msg/CustomMsg")),
            mid360_imu=("/livox/imu", (IMU,)),
        )
    for role, (name, valid_types) in alternatives.items():
        topics[role] = None
        if not node.count_publishers(name):
            continue
        for message_type in advertised.get(name, ()):
            if message_type not in valid_types:
                continue
            try:
                get_message(message_type)
            except (ImportError, AttributeError):
                continue
            topics[role] = name
            types[role] = message_type
            break

    required = list(REQUIRED)
    if args.camera == "d435i":
        required.append("depth")
    if args.session_type != "capture":
        required.extend(("map", "map_pose", "tf", "tf_static", "map_lifecycle"))
    missing = [role for role in required if not topics.get(role)]
    if missing:
        raise RuntimeError(f"GO2 必需的话题无发布者: {', '.join(missing)}")

    samples = {}
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)

    def sample_callback(role):
        def receive(msg):
            if role == "depth" and not (msg.width and msg.height and msg.data):
                return
            if role in ("lidar", "mid360_lidar") and not (getattr(msg, "point_num", 0) or getattr(msg, "data", b"")):
                return
            samples[role] = msg
        return receive

    with ExitStack() as probes:
        for role in (*required, *MID360_PORTS):
            topic = topics.get(role)
            if role == "rgb" or not topic:
                continue
            qos = qos_profile_sensor_data
            if any(info.qos_profile.durability == DurabilityPolicy.TRANSIENT_LOCAL
                   for info in node.get_publishers_info_by_topic(topic)):
                qos = latched

            subscription = node.create_subscription(get_message(types[role]), topic, sample_callback(role), qos)
            probes.callback(node.destroy_subscription, subscription)
        roles = [role for role in (*required, *MID360_PORTS) if role != "rgb" and topics.get(role)]
        deadline = time.monotonic() + 5
        while any(role not in samples for role in roles) and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.15)

    missing = [role for role in required if role != "rgb" and role not in samples]
    if missing:
        raise RuntimeError(f"未收到 GO2 必需数据: {', '.join(missing)}")
    for role in MID360_PORTS:
        if role not in samples and topics.get(role):
            print(f"{topics[role]} 未收到样本，尝试 MID-360 UDP", flush=True)
            topics[role] = None

    lifecycle = samples.get("map_lifecycle")
    if lifecycle is not None:
        expected_mode = "mapping" if args.session_type == "exploration" else "localization"
        if lifecycle.mode != expected_mode:
            raise RuntimeError(f"地图当前模式为 {lifecycle.mode}，本次需要 {expected_mode}")
        if args.session_type == "patrol" and (
            lifecycle.map_id != args.map_id or lifecycle.generation != args.route["map_generation"]
        ):
            raise RuntimeError("当前定位地图 ID 或代次与路线文件不匹配")
    return node, topics, required, frames[0]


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
            sock.setblocking(False)
        except OSError as exc:
            sock.close()
            print(f"MID-360 {channel} UDP 端口 {port} 不可用: {exc}", file=sys.stderr)
            continue
        stack.enter_context(sock)
        receiver.register(sock, selectors.EVENT_READ, (channel, port))
    return receiver, bind_ip


def _udp_packet(key, source_ip: str):
    channel, port = key.data
    try:
        data, source = key.fileobj.recvfrom(65535)
    except BlockingIOError:
        return None
    if source != (source_ip, port - 1):
        return None
    return channel, time.time_ns(), data


def _probe_mid360(receiver, topics: dict, args) -> None:
    if args.no_mid360:
        return
    pending = {channel for role, (channel, _) in MID360_PORTS.items() if not topics.get(role)}
    available = {key.data[0] for key in receiver.get_map().values()}
    if missing := pending - available:
        raise RuntimeError(f"MID-360 接收端口不可用: {', '.join(sorted(missing))}")
    source_ip = str(args.mid360_ip)
    deadline = time.monotonic() + 4
    while pending and time.monotonic() < deadline:
        for key, _ in receiver.select(0.15):
            received = _udp_packet(key, source_ip)
            if not received:
                continue
            channel, _, data = received
            try:
                parse_packet(data, channel)
            except ValueError:
                continue
            pending.discard(channel)
    if pending:
        raise RuntimeError(f"MID-360 无有效 UDP 数据: {', '.join(sorted(pending))}")


def _bag_subscribers(node, topic, bag_name: str) -> set:
    return {tuple(info.endpoint_gid) for info in node.get_subscriptions_info_by_topic(topic)
            if info.node_name == bag_name}


def _wait_for_bag(node, bag, bag_name: str, prior_subscribers: dict, receiver, stopping) -> None:
    import rclpy

    deadline = time.monotonic() + 10
    pending = set(prior_subscribers)
    while pending and not stopping() and bag.poll() is None and time.monotonic() < deadline:
        pending = {topic for topic in pending if not _bag_subscribers(node, topic, bag_name) - prior_subscribers[topic]}
        rclpy.spin_once(node, timeout_sec=0.05)
        _drain_udp(receiver)
    if stopping() or bag.poll() is not None:
        raise RuntimeError("rosbag2 就绪前已停止")
    if pending:
        raise RuntimeError(f"rosbag2 未订阅必需话题: {', '.join(sorted(pending))}")


def _drain_udp(receiver) -> None:
    for key in receiver.get_map().values():
        for _ in range(1024):
            try:
                key.fileobj.recvfrom(65535)
            except BlockingIOError:
                break


def _wait_for_motion(node, odom_topic: str, receiver, bag, stopping) -> None:
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data

    origin = None
    moved = False

    def receive(msg):
        nonlocal origin, moved
        position = msg.pose.pose.position
        if not math.isfinite(position.x) or not math.isfinite(position.y):
            return
        if origin is None:
            origin = (position.x, position.y)
        elif math.hypot(position.x - origin[0], position.y - origin[1]) >= MOTION_MIN_DISTANCE_M:
            moved = True

    subscriber = node.create_subscription(Odometry, odom_topic, receive, qos_profile_sensor_data)
    print("GO2_READY：请由现场操作员开始移动，检测到位移后计时", flush=True)
    deadline = time.monotonic() + 45
    try:
        while not moved and not stopping() and bag.poll() is None and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            _drain_udp(receiver)
    finally:
        node.destroy_subscription(subscriber)
    if not moved:
        raise RuntimeError("开始录制前未检测到至少 4 cm 的水平位移")


def _record(session: Path, node, topics: dict, required: list, args, receiver, bind_ip: str | None,
            session_id: str) -> tuple[int, dict, dict]:
    bag_topics = sorted({topic for topic in topics.values() if topic} | {"/tf", "/tf_static"})
    ros_roles = [*required, *(role for role in MID360_PORTS if topics.get(role))]
    print(f"录制目录: {session}\n话题: {' '.join(bag_topics)}\n按 Ctrl-C 停止录制", flush=True)
    command = ["ros2", "bag", "record"]
    help_text = subprocess.check_output([*command, "--help"], text=True)
    bag_name = "rosbag2_recorder"
    if "--node-name" in help_text:
        bag_name = f"go2_recorder_{session_id[:12]}"
        command.extend(["--node-name", bag_name])
    command.extend(["--storage", "sqlite3", "-o", str(session), *bag_topics])
    prior_subscribers = {topics[role]: _bag_subscribers(node, topics[role], bag_name) for role in ros_roles}
    counts = Counter()
    valid_counts = Counter()
    streams = {}
    window = {"capture_start_ns": None, "capture_end_ns": None, "capture_duration_s": None, "stop_reason": None}
    source_ip = str(args.mid360_ip)
    with tempfile.TemporaryDirectory(prefix=".go2-udp-", dir=session.parent) as udp_temp, ExitStack() as stack:
        stopping = False

        def request_stop(_sig, _frame):
            nonlocal stopping
            stopping = True

        handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        try:
            bag = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
            start = None
            try:
                _wait_for_bag(node, bag, bag_name, prior_subscribers, receiver, lambda: stopping)
                if args.wait_for_motion:
                    _wait_for_motion(node, topics["odom"], receiver, bag, lambda: stopping)
                _drain_udp(receiver)
                window["capture_start_ns"] = time.time_ns()
                start = time.monotonic_ns()
                deadline = start + round(args.duration * 1e9) if args.duration else math.inf
                print(f"GO2_CAPTURE_STARTED {window['capture_start_ns']}", flush=True)
                while not stopping and bag.poll() is None and (remaining := deadline - time.monotonic_ns()) > 0:
                    interval = min(0.1, remaining / 1e9)
                    if not receiver.get_map():
                        time.sleep(interval)
                        continue
                    for key, _ in receiver.select(interval):
                        if time.monotonic_ns() >= deadline:
                            break
                        received = _udp_packet(key, source_ip)
                        if not received:
                            continue
                        channel, receive_ns, data = received
                        if channel not in streams:
                            path = Path(udp_temp) / f"{channel}.bin"
                            streams[channel] = stack.enter_context(path.open("wb"))
                        stream = streams[channel]
                        stream.write(RECORD_HEADER.pack(receive_ns, len(data)))
                        stream.write(data)
                        counts[channel] += 1
                        try:
                            parse_packet(data, channel)
                        except ValueError:
                            continue
                        valid_counts[channel] += 1
                if bag.poll() is not None:
                    window["stop_reason"] = "rosbag_exited"
                elif stopping:
                    window["stop_reason"] = "signal"
                else:
                    window["stop_reason"] = "duration"
            except RuntimeError as exc:
                window["stop_reason"] = "not_ready"
                window["error"] = str(exc)
                print(str(exc), file=sys.stderr, flush=True)
            finally:
                if start is not None:
                    elapsed = min(time.monotonic_ns(), deadline) - start
                    window["capture_end_ns"] = window["capture_start_ns"] + elapsed
                    window["capture_duration_s"] = elapsed / 1e9
                exit_code = _stop(bag, signal.SIGINT, timeout=25)
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
        stack.close()

        captured = {}
        if counts and session.is_dir():
            output = session / "mid360_udp"
            output.mkdir()
            for channel, count in counts.items():
                path = output / f"{channel}.bin"
                (Path(udp_temp) / path.name).replace(path)
                captured[channel] = {"file": str(path.relative_to(session)), "packets": count,
                                     "valid_packets": valid_counts[channel]}
        udp = {"source_ip": source_ip, "host_ip": bind_ip, "streams": captured}
    return exit_code, udp, window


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


def _capture_message_counts(session: Path, info: dict, window: dict) -> dict:
    counts = Counter()
    if window["capture_start_ns"] is None or window["capture_end_ns"] is None:
        return counts
    for name in info["relative_file_paths"]:
        path = (session / name).resolve()
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
            rows = db.execute(
                "SELECT topics.name, COUNT(*) FROM messages JOIN topics ON topics.id = messages.topic_id "
                "WHERE messages.timestamp >= ? AND messages.timestamp < ? GROUP BY topics.name",
                (window["capture_start_ns"], window["capture_end_ns"]),
            )
            counts.update(dict(rows))
    return counts


def _read_events(path: Path, window: dict, session_id: str) -> list[dict]:
    start_ns, end_ns = window["capture_start_ns"], window["capture_end_ns"]
    if start_ns is None or end_ns is None:
        return []
    events = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            event = json.loads(line)
            if (not isinstance(event, dict) or not isinstance(event.get("event"), str)
                    or type(event.get("timestamp_ns")) is not int):
                raise ValueError(f"{path} 第 {line_number} 行需要 event 和整数 timestamp_ns")
            if start_ns <= event["timestamp_ns"] <= end_ns:
                events.append({**event, "session_id": session_id})
    return events


def _write_metadata(session: Path, args, interface: str, domain: int, session_id: str, topics: dict,
                    required: list, size: tuple[int, int], exit_code: int, udp: dict, window: dict) -> bool:
    session.mkdir(exist_ok=True)
    raw_counts = {}
    counts = {}
    failures = []
    try:
        info = yaml.safe_load((session / "metadata.yaml").read_text(encoding="utf-8"))["rosbag2_bagfile_information"]
        raw_counts = {item["topic_metadata"]["name"]: item["message_count"] for item in info["topics_with_message_count"]}
        counts = _capture_message_counts(session, info, window)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, yaml.YAMLError) as exc:
        failures.append(f"无法读取完整 rosbag2: {exc}")

    streams = {}
    for role in dict.fromkeys((*topics, *MID360_PORTS)):
        topic = topics.get(role)
        if topic:
            # Latched map identity and static transforms may arrive before the timed window.
            count = (raw_counts if role in ("tf_static", "map", "map_lifecycle", "rgb_info", "depth_info") else counts).get(topic, 0)
            streams[role] = {"source": "ros", "topic": topic, "count": count}
        elif role in MID360_PORTS and not args.no_mid360:
            channel, _ = MID360_PORTS[role]
            stream = udp["streams"].get(channel, {})
            streams[role] = {"source": "udp", "file": stream.get("file"), "count": stream.get("valid_packets", 0)}

    required_roles = required if args.no_mid360 else [*required, *MID360_PORTS]
    failures.extend(f"{role} 未录到有效数据" for role in required_roles if not streams.get(role, {}).get("count"))
    finished = window["stop_reason"] == ("duration" if args.duration else "signal")
    if not finished:
        failures.append(window.get("error") or f"录制提前结束: {window['stop_reason']}")
    if exit_code not in (0, 130, -signal.SIGINT):
        failures.append(f"rosbag2 退出码 {exit_code}")
    external_events = []
    if args.events_file:
        try:
            external_events = _read_events(args.events_file, window, session_id)
        except (OSError, ValueError) as exc:
            failures.append(f"无法读取过程事件: {exc}")
    complete = not failures
    capture_start = window["capture_start_ns"]
    started = (datetime.fromtimestamp(capture_start / 1e9).astimezone() if capture_start
               else datetime.now().astimezone()).isoformat(timespec="seconds")
    meta = {
        "schema_version": 2, "session_id": session_id, "session_number": session.name[8:],
        "timestamp": started, "scene_id": args.scene_id, "session_type": args.session_type, "map_id": args.map_id,
        "map_ref": args.map_ref, "route_id": args.route.get("route_id") if args.route else None,
        "calib_id": args.calib_id,
        "platform": GO2_PLATFORM, "operator_notes": args.notes,
        "recording_status": "complete" if complete else "incomplete",
        "recording_issues": failures, "requested_duration_s": args.duration,
        "motion_required": args.wait_for_motion, **window,
        "ros": {"rmw": "rmw_cyclonedds_cpp", "domain_id": domain, "interface": interface},
        "topics": topics, "message_counts": raw_counts, "capture_message_counts": dict(counts), "streams": streams,
        "sensor_configs": {
            "camera": {"model": "GO2 forward RGB" if args.camera == "front" else "Intel RealSense D435i",
                       "width": size[0], "height": size[1]},
            "lidar": {"model": "Unitree UniLiDAR"},
        },
        "mid360_required": not args.no_mid360, "mid360_udp": udp,
    }
    if not args.no_mid360:
        meta["sensor_configs"]["mid360"] = {"model": "Livox MID-360", "frame_id": args.mid360_frame}
    if args.route:
        (session / "route.yaml").write_text(
            yaml.safe_dump(args.route, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )

    pending = session / ".meta.yaml.tmp"
    pending.write_text(yaml.safe_dump(meta, allow_unicode=True, sort_keys=False), encoding="utf-8")
    pending.replace(session / "meta.yaml")

    events = [
        {"event": name, "timestamp_ns": timestamp, "session_id": session_id}
        for name, timestamp in (("capture_start", capture_start), ("capture_end", window["capture_end_ns"]))
        if timestamp is not None
    ]
    events.extend(external_events)
    events.append({"event": "recording_finalized", "timestamp_ns": time.time_ns(), "session_id": session_id,
                   "result": meta["recording_status"], "issues": failures})
    with (session / "recording_events.jsonl").open("a", encoding="utf-8") as stream:
        for event in sorted(events, key=lambda item: item["timestamp_ns"]):
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
    for role, entry in streams.items():
        print(f"{role}: {entry['count']} ({entry['source']})")
    for failure in failures:
        print(failure, file=sys.stderr)
    return complete


def _configure_session(args) -> None:
    args.route = None
    if args.route_file:
        if args.session_type != "patrol":
            raise ValueError("--route 只用于巡检会话")
        args.route = yaml.safe_load(args.route_file.read_text(encoding="utf-8"))
    if args.session_type == "patrol":
        route = args.route
        if (not isinstance(route, dict) or not all(isinstance(route.get(key), str) and route[key]
                                                   for key in ("route_id", "map_id", "map_revision"))
                or type(route.get("map_generation")) is not int or route["map_generation"] < 0
                or route.get("frame_id") != "map" or not isinstance(route.get("waypoints"), list)
                or not route["waypoints"]):
            raise ValueError("巡检路线必须包含 route_id、地图 ID/版本/代次、map 坐标系和巡检点")
        if args.map_id and args.map_id != route["map_id"]:
            raise ValueError("--map 与路线地图不一致")
        ids = set()
        for waypoint in route["waypoints"]:
            if not isinstance(waypoint, dict) or not isinstance(waypoint.get("id"), str) or not waypoint["id"]:
                raise ValueError("每个巡检点需要非空 id")
            if waypoint["id"] in ids:
                raise ValueError(f"巡检点 ID 重复: {waypoint['id']}")
            ids.add(waypoint["id"])
        args.map_id = route["map_id"]
    if args.session_type == "exploration" and not args.map_id:
        raise ValueError("探索会话需要用 --map 指定目标地图 ID")
    if args.map_id and (Path(args.map_id).name != args.map_id or args.map_id in (".", "..")):
        raise ValueError("地图 ID 必须是单个目录名")

    if args.route:
        args.map_ref = {key: args.route[key] for key in ("map_id", "map_revision", "map_generation")}
    else:
        args.map_ref = {"map_id": args.map_id} if args.map_id else None


def main() -> int:
    parser = argparse.ArgumentParser(description="在 GO2 Jetson 上录制双雷达 rosbag2")
    parser.add_argument("session", nargs="?", help="十进制会话编号，默认自动分配")
    parser.add_argument("notes", nargs="?", default="", help="巡检备注")
    parser.add_argument("--interface", help="GO2 侧以太网接口，如 enP8p1s0")
    parser.add_argument("--domain-id", type=int, help="ROS Domain ID，默认取现场配置或 0")
    parser.add_argument("--camera", choices=("front", "d435i"), default="front", help="主相机，默认 GO2 前视 RGB")
    parser.add_argument("--duration", type=float, help="录制秒数，省略则由 Ctrl-C 停止")
    parser.add_argument("--probe", action="store_true", help="只检查数据源是否收到消息，不创建录制")
    parser.add_argument("--wait-for-motion", action="store_true", help="等到操作员移动后再开始计时")
    parser.add_argument("--session-type", choices=("capture", "exploration", "patrol"), default="capture")
    parser.add_argument("--scene-id", help="场景标识")
    parser.add_argument("--map", dest="map_id", default="", help="当前巡检的地图 ID")
    parser.add_argument("--route", dest="route_file", type=Path, help="巡检路线 YAML")
    parser.add_argument("--events-file", type=Path, help="现场建图或导航过程事件 JSONL，在停录时归档")
    parser.add_argument("--map-lifecycle-topic", default="/robonix/map/lifecycle", help="Atlas 解析的地图生命周期话题")
    parser.add_argument("--calib-id", help="已有标定的标识")
    parser.add_argument("--mid360-ip", type=IPv4Address, default="192.168.123.147", help="外接 MID-360 IPv4 地址")
    parser.add_argument("--mid360-frame", default="mid360", help="UDP 点云的传感器坐标系标识")
    parser.add_argument("--no-mid360", action="store_true", help="允许仅录 GO2 自带雷达")
    parser.add_argument("--no-scene-snapshot", action="store_true", help="仅保存本次实际录制的数据")
    args = parser.parse_args()
    if args.session is not None and not args.session.isdecimal():
        parser.error("会话编号必须为十进制数字")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration 必须是有限的正数")

    deploy = Path(os.environ.get("GO2_DEPLOY_DIR", CONSOLE / "deployments/default")).expanduser()
    try:
        _configure_session(args)
        settings = _settings()
        interface, domain = _configure_ros(args, settings)
        with tempfile.TemporaryDirectory(prefix="go2-record-") as scratch, ExitStack() as stack:
            node, topics, required, size = _discover(args, stack, deploy, Path(scratch), interface, domain)
            receiver, bind_ip = _mid360_sockets(stack, args, interface, topics)
            _probe_mid360(receiver, topics, args)
            if args.probe:
                print(f"GO2 数据源预检通过: {', '.join(required)}" +
                      ("" if args.no_mid360 else ", mid360_lidar, mid360_imu"))
                return 0

            session = _raw_session(args.session)
            lock = stack.enter_context((session.parent / f".{session.name}.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"会话正在录制: {session}") from exc
            if session.exists():
                raise RuntimeError(f"会话已存在: {session}")
            session_id = uuid4().hex
            exit_code, udp, window = _record(session, node, topics, required, args, receiver, bind_ip, session_id)
            if not _write_metadata(session, args, interface, domain, session_id, topics, required,
                                   size, exit_code, udp, window):
                return 1

            _copy_memory(session)

        if args.no_scene_snapshot:
            print(f"录制完成: {session}")
            return 0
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
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError, yaml.YAMLError) as exc:
        print(f"GO2 录制失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

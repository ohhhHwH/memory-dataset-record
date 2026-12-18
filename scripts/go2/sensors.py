"""Select live GO2 topics, start an optional camera bridge and check MID-360 UDP."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import selectors
import signal
import socket
import subprocess
import sys
import threading
import time
from xml.sax.saxutils import quoteattr

if __package__ == "scripts.go2":
    from ..mid360 import parse_packet
else:
    from mid360 import parse_packet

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


def _dds_uri(interface, *, unicast=False):
    multicast = "<AllowMulticast>spdp</AllowMulticast>" if unicast else ""
    # Without multicast, each process uses one discovery index. On loopback
    # the private bridge + recorder + SLAM + Nav2 exceed Humble's default.
    discovery = ("<Discovery><MaxAutoParticipantIndex>32</MaxAutoParticipantIndex></Discovery>"
                 if interface == "lo" else "")
    return ("<CycloneDDS><Domain><General><Interfaces>"
            f"<NetworkInterface name={quoteattr(interface)}/>"
            f"</Interfaces>{multicast}</General>{discovery}</Domain></CycloneDDS>")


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
        CYCLONEDDS_URI=_dds_uri(interface),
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


def start_camera_daemon(stack: ExitStack, deploy: Path, scratch: Path, interface: str, domain: int, fps: int):
    sensors = deploy / "packages/go2_sensors/.build"
    camera = sensors / "camera-daemon/install"
    daemon = camera / "bin/go2_camera_daemon"
    if not os.access(daemon, os.X_OK):
        raise RuntimeError(f"无 RGB 发布者且缺少板载相机组件: {daemon}")
    socket_path = scratch / "camera.sock"
    daemon_env = dict(os.environ, LD_LIBRARY_PATH=str(camera / "lib"))
    camera_process = subprocess.Popen(
        [str(daemon), "--interface", interface, "--domain-id", str(domain),
         "--socket", str(socket_path), "--fps", str(fps)],
        env=daemon_env, stdin=subprocess.DEVNULL, start_new_session=True,
    )
    stack.callback(_stop, camera_process)
    return socket_path


def _start_camera(stack: ExitStack, deploy: Path, scratch: Path, interface: str, domain: int) -> None:
    bridge = deploy / "packages/go2_sensors/.build/ros/install/go2_sensors/lib/go2_sensors/go2_camera_bridge"
    if not os.access(bridge, os.X_OK):
        raise RuntimeError(f"缺少板载相机桥: {bridge}")
    socket_path = start_camera_daemon(stack, deploy, scratch, interface, domain, 5)
    bridge_process = subprocess.Popen(
        [str(bridge), "--ros-args", "-r", "__node:=go2_record_camera",
         "-p", f"camera.socket_path:={socket_path}", "--log-level", "warn"],
        stdin=subprocess.DEVNULL, start_new_session=True,
    )
    stack.callback(_stop, bridge_process)


def _start_mapping_camera(stack, deploy, scratch, interface, domain, namespace):
    # Own only this recorder's private daemon and bridge. Do not restart
    # externally provided camera topics or change the rosbag subscription.
    closing = threading.Event()

    def launch(owned):
        (scratch / "camera.sock").unlink(missing_ok=True)
        path = start_camera_daemon(owned, deploy, scratch, interface, domain, 5)
        process = subprocess.Popen(
            [sys.executable, "-m", "scripts.go2.camera_stream", str(path), namespace],
            cwd=Path(__file__).resolve().parents[2],
            env=dict(os.environ, CYCLONEDDS_URI=_dds_uri(interface, unicast=True)),
            stdin=subprocess.DEVNULL, start_new_session=True,
        )
        owned.callback(_stop, process)
        return process

    def supervise(owned, process):
        with owned:
            while not closing.wait(.2):
                if process.poll() is None:
                    continue
                print(f"GO2_CAMERA_RESTART bridge_exit={process.returncode}", flush=True)
                owned.close()
                if not closing.is_set():
                    process = launch(owned)

    # Report startup errors synchronously. Join before deleting the socket
    # directory, even on cancellation during a reconnect.
    owned = stack.enter_context(ExitStack())
    process = launch(owned)
    watcher = threading.Thread(target=supervise, args=(owned, process),
                               name="go2-camera-supervisor", daemon=True)
    watcher.start()
    stack.callback(watcher.join)
    stack.callback(closing.set)


def _discover(args, stack: ExitStack, deploy: Path, scratch: Path, interface: str, domain: int):
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from rosidl_runtime_py.utilities import get_message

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
    mapping = getattr(args, "mapping", None)
    if mapping:
        ns = mapping.namespace
        candidates.update(
            map=((ns + "/occupancy",), MAP),
            tf=((ns + "/tf",), "tf2_msgs/msg/TFMessage"),
            tf_static=((ns + "/tf_static",), "tf2_msgs/msg/TFMessage"),
            scan=((ns + "/scan",), "sensor_msgs/msg/LaserScan"),
            slam_scan=((ns + "/slam_scan",), "sensor_msgs/msg/LaserScan"),
            cloud_base=(("/utlidar/cloud_base",), PC2),
            mapping_odom=(("/utlidar/robot_odom",), ODOM),
        )
    elif args.session_type != "capture":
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
        if mapping and (args.explore_all or not args.explore_steps):
            prefix = ns + "/front"
            rgb = mapping.compressed_topic = prefix + "/image_raw/compressed"
            candidates["rgb"] = ((rgb,), "sensor_msgs/msg/CompressedImage")
            candidates["rgb_info"] = ((prefix + "/camera_info",), CAMERA_INFO)
            _start_mapping_camera(stack, deploy, scratch, interface, domain, prefix)
        else:
            _start_camera(stack, deploy, scratch, interface, domain)

    frames = []

    def first_frame(msg):
        if not msg.data:
            return
        if candidates["rgb"][1] == IMAGE:
            if msg.width and msg.height:
                frames.append((msg.width, msg.height))
        else:
            import cv2
            import numpy as np
            frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                frames.append((frame.shape[1], frame.shape[0]))

    subscription = node.create_subscription(get_message(candidates["rgb"][1]), rgb, first_frame,
                                            qos_profile_sensor_data)
    try:
        deadline = time.monotonic() + 12
        while not frames and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
        if not frames:
            raise RuntimeError(f"没有收到 RGB 帧: {rgb}")
    finally:
        node.destroy_subscription(subscription)

    advertised = dict(node.get_topic_names_and_types())
    if args.probe:
        probes = ("/map", "/robonix/map/occupancy_grid", "/robonix/map/pose",
                   args.map_lifecycle_topic, "/tf", "/tf_static", "/odom", "/scanner/cloud")
        if mapping:
            probes = tuple(ns + "/" + t for t in ("occupancy", "pose_out", "lifecycle", "tf", "tf_static", "scan"))
        try:
            get_message("map/msg/MapLifecycle")
            lifecycle_type = True
        except (AttributeError, ImportError):
            lifecycle_type = False
        print("GO2_MAPPING " + json.dumps({
            "lifecycle_type_available": lifecycle_type,
            "publishers": {topic: node.count_publishers(topic) for topic in probes},
        }))
    topics = {"depth": None, "depth_info": None}
    types = {}
    for role, (names, message_type) in candidates.items():
        topics[role] = next((name for name in names if message_type in advertised.get(name, ())
                             and node.count_publishers(name)), None)
        types[role] = message_type
    alternatives = {}
    if mapping:
        alternatives.update(
            map_pose=(ns + "/pose_out", MAP_POSES),
            map_lifecycle=(ns + "/lifecycle", ("map/msg/MapLifecycle", "std_msgs/msg/String")),
        )
    elif args.session_type != "capture":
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
            except (ImportError, AttributeError) as exc:
                if role == "map_lifecycle":
                    raise RuntimeError(f"已有地图生命周期发布者，但缺少 {message_type} 消息定义") from exc
                continue
            topics[role] = name
            types[role] = message_type
            break

    required = list(REQUIRED)
    if args.camera == "d435i":
        required.append("depth")
    if args.session_type != "capture":
        required.extend(("map", "map_pose", "tf", "tf_static", "map_lifecycle"))
    if mapping:
        required.extend(("scan", "slam_scan", "cloud_base", "mapping_odom"))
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
                if mapping and topic.startswith(ns + "/"):
                    # Reliable history is needed for the single retained /tf_static.
                    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                     durability=DurabilityPolicy.TRANSIENT_LOCAL)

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
    if mapping and hasattr(lifecycle, "data"):
        from types import SimpleNamespace
        lifecycle = SimpleNamespace(**json.loads(lifecycle.data))
    if lifecycle is not None:
        expected_mode = "mapping" if args.session_type == "exploration" else "localization"
        if lifecycle.mode != expected_mode:
            raise RuntimeError(f"地图当前模式为 {lifecycle.mode}，本次需要 {expected_mode}")
        if mapping and (lifecycle.map_id != args.map_id or lifecycle.generation != mapping.generation):
            raise RuntimeError("独立建图会话身份已变化")
        if args.session_type == "patrol" and (
            lifecycle.map_id != args.map_id or lifecycle.generation != args.route["map_generation"]
        ):
            raise RuntimeError("当前定位地图 ID 或代次与路线文件不匹配")
        args.map_ref["observed"] = {"map_id": lifecycle.map_id, "mode": lifecycle.mode,
                                    "generation": lifecycle.generation}
    if mapping and args.explore_all and args.confirm_clear:
        # The Nav2 servers only start after the bag opens. Keep these optional.
        topics.update(raw_occupancy=ns + "/map", navigation_grid=ns + "/navigation_grid",
                      nav_velocity=ns + "/tracking_velocity", spin_velocity=ns + "/spin_velocity",
                      nav_plan=ns + "/plan")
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

"""Time a rosbag2 recording and keep UDP packets from the same window."""

from collections import Counter, deque
from contextlib import ExitStack
import math
from pathlib import Path
import signal
import select
import struct
import subprocess
import sys
import tempfile
import time

from . import record_control
from .motion import Displacement, check_idle, inspect_graph
from .sensors import MID360_PORTS, _stop, _udp_packet
if __package__ == "scripts.go2":
    from ..mid360 import RECORD_HEADER, parse_packet
else:
    from mid360 import RECORD_HEADER, parse_packet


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


def _wait_for_motion(node, odom_topic, receiver, bag, stopping, args, window, session_id):
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data

    tracker = Displacement()

    def receive(msg):
        position = msg.pose.pose.position
        tracker.observe(position.x, position.y)

    buffered = deque(maxlen=10000)
    pre_ns = round(args.motion_preroll * 1e9)
    source = str(args.mid360_ip)
    if args.robonix_first:
        check_idle(inspect_graph(node))
    sub = node.create_subscription(Odometry, odom_topic, receive, qos_profile_sensor_data)
    ready = time.monotonic_ns()
    deadline = ready + round(args.motion_timeout * 1e9)
    try:
        if args.robonix_first:
            print(f"GO2_READY robonix-first {session_id}", flush=True)
        else:
            print("GO2_READY：请由现场操作员开始移动，检测到位移后计时", flush=True)
        while not stopping() and bag.poll() is None and time.monotonic_ns() < deadline:
            if args.robonix_first and select.select([sys.stdin], [], [], 0)[0]:
                raise RuntimeError("移动触发前工作站已退出或提前结束首测")
            rclpy.spin_once(node, timeout_sec=0.01)
            if pre_ns:
                for key in receiver.get_map().values():
                    for _ in range(512):
                        received = _udp_packet(key, source)
                        if received is None:
                            break
                        buffered.append(received)
                cutoff = time.time_ns() - pre_ns
                while buffered and buffered[0][1] < cutoff:
                    buffered.popleft()
            else:
                _drain_udp(receiver)
            if tracker.moved:
                trigger = time.time_ns()
                offset = min(time.monotonic_ns() - ready, pre_ns)
                window["motion_trigger_ns"] = trigger
                window["motion_preroll_ns"] = offset
                return trigger - offset, time.monotonic_ns() - offset, buffered
    finally:
        node.destroy_subscription(sub)
        window["motion_wait_max_m"] = tracker.maximum
        window["motion_wait_samples"] = tracker.samples
    if stopping() or bag.poll() is not None:
        raise RuntimeError("等待移动期间录制已停止")
    raise RuntimeError(f"未检测到持续至少 4 cm 的水平位移，最大值 {tracker.maximum:.5f} m")


def _record(session: Path, node, topics: dict, required: list, args, receiver, bind_ip: str | None,
            session_id: str) -> tuple[int, dict, dict]:
    mapping = getattr(args, "mapping", None)
    forward = None
    if mapping and getattr(mapping, "mid360", None):
        mapping.mid360_topic = topics.get("mid360_lidar")
        if not mapping.mid360_topic:
            if args.mid360_frame != mapping.mid360["source_frame"]:
                raise ValueError("MID-360 UDP 坐标系与外参不一致")
            forward = mapping.mid360_channel
    extra_tf = set() if mapping else {"/tf", "/tf_static"}
    bag_topics = sorted({topic for topic in topics.values() if topic} | extra_tf)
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

        def save_packet(received):
            if not window["capture_start_ns"] <= received[1] < end_ns:
                return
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
                return
            valid_counts[channel] += 1
            if forward is not None and channel == "points":
                try:
                    forward.sendmsg([struct.pack("<Q", receive_ns), data])
                except BlockingIOError:
                    # Keep the lossless archive independent of the live scan.
                    pass

        def request_stop(_sig, _frame):
            nonlocal stopping
            stopping = True

        handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        try:
            bag = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
            start = None
            control = None
            try:
                _wait_for_bag(node, bag, bag_name, prior_subscribers, receiver, lambda: stopping)
                if args.wait_for_motion:
                    window["capture_start_ns"], start, buffered = _wait_for_motion(
                        node, topics["odom"], receiver, bag, lambda: stopping, args, window, session_id)
                else:
                    _drain_udp(receiver)
                    window["capture_start_ns"], start, buffered = time.time_ns(), time.monotonic_ns(), ()
                duration_ns = round(args.duration * 1e9) if args.duration else math.inf
                if args.sdk_action:
                    duration_ns = record_control.TIMEOUT_NS
                elif mapping:
                    duration_ns = mapping.timeout_ns
                deadline = start + duration_ns
                end_ns = window["capture_start_ns"] + duration_ns
                for packet in buffered:
                    save_packet(packet)
                print(f"GO2_CAPTURE_STARTED {window['capture_start_ns']}", flush=True)
                if args.sdk_action or mapping:
                    if stopping or bag.poll() is not None:
                        raise RuntimeError("录制已中止，未启动动作")
                    control = mapping.begin(session) if mapping else record_control.start(session, args)
                while not stopping and bag.poll() is None and (remaining := deadline - time.monotonic_ns()) > 0:
                    if control is not None and control.poll() is not None:
                        break
                    interval = min(0.02 if control else 0.1, remaining / 1e9)
                    if not receiver.get_map():
                        time.sleep(interval)
                        continue
                    for key, _ in receiver.select(interval):
                        if time.monotonic_ns() >= deadline:
                            break
                        received = _udp_packet(key, source_ip)
                        if not received:
                            continue
                        save_packet(received)
                if bag.poll() is not None:
                    window["stop_reason"] = "rosbag_exited"
                elif stopping:
                    window["stop_reason"] = "signal"
                elif control is not None:
                    label = "初始化建图" if mapping else "SDK 动作"
                    if control.returncode is None:
                        raise RuntimeError(f"{label}超时，已请求停车")
                    if control.returncode:
                        raise RuntimeError(f"{label}退出码 {control.returncode}")
                    window["stop_reason"] = "mapping_finished" if mapping else "control_finished"
                else:
                    window["stop_reason"] = "duration"
            except (RuntimeError, OSError, ValueError) as exc:
                window["stop_reason"] = ("mapping_failed" if mapping and start else
                                         "control_failed" if args.sdk_action and start else "not_ready")
                window["error"] = str(exc)
                print(str(exc), file=sys.stderr, flush=True)
            finally:
                if start is not None:
                    elapsed = min(time.monotonic_ns(), deadline) - start
                    window["capture_end_ns"] = window["capture_start_ns"] + elapsed
                    window["capture_duration_s"] = elapsed / 1e9
                try:
                    if control is not None:
                        window["control_exit_code"] = record_control.finish(control)
                finally:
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

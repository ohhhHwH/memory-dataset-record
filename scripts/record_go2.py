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
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from uuid import uuid4
import yaml

if __package__:
    from .go2 import record_control
    from .go2.explore import launch as exploration
    from .go2.capture import _record
    from .go2.motion import Displacement, inspect_graph, read_result
    from .go2.sensors import CONSOLE, MID360_PORTS, _configure_ros, _discover, _mid360_sockets, _probe_mid360, _settings
    from .session_metadata import GO2_PLATFORM
else:
    from go2 import record_control
    from go2.explore import launch as exploration
    from go2.capture import _record
    from go2.motion import Displacement, inspect_graph, read_result
    from go2.sensors import CONSOLE, MID360_PORTS, _configure_ros, _discover, _mid360_sockets, _probe_mid360, _settings
    from session_metadata import GO2_PLATFORM


PROJECT = Path(__file__).resolve().parent.parent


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


def _capture_message_counts(session: Path, info: dict, window: dict, odom_topic=None) -> dict:
    counts = Counter()
    if window["capture_start_ns"] is None or window["capture_end_ns"] is None:
        return counts
    tracker = Displacement()
    moved = False
    for name in info["relative_file_paths"]:
        path = (session / name).resolve()
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
            rows = db.execute(
                "SELECT topics.name, COUNT(*) FROM messages JOIN topics ON topics.id = messages.topic_id "
                "WHERE messages.timestamp >= ? AND messages.timestamp < ? GROUP BY topics.name",
                (window["capture_start_ns"], window["capture_end_ns"]),
            )
            counts.update(dict(rows))
            if odom_topic:
                from nav_msgs.msg import Odometry
                from rclpy.serialization import deserialize_message
                for (data,) in db.execute(
                    "SELECT messages.data FROM messages JOIN topics ON topics.id = messages.topic_id "
                    "WHERE topics.name = ? AND messages.timestamp >= ? AND messages.timestamp < ? "
                    "ORDER BY messages.timestamp",
                    (odom_topic, window["capture_start_ns"], window["capture_end_ns"]),
                ):
                    pos = deserialize_message(data, Odometry).pose.pose.position
                    tracker.observe(pos.x, pos.y)
                    moved |= tracker.moved
    if odom_topic:
        window["capture_displacement_m"] = tracker.maximum
        window["capture_motion_verified"] = moved
    return counts


def _read_events(path: Path, window: dict, session_id: str, *, strict=False) -> list[dict]:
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
            if strict and not start_ns <= event["timestamp_ns"] < end_ns:
                raise ValueError(f"{path} 第 {line_number} 行事件超出录制窗")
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
        counts = _capture_message_counts(session, info, window, topics["odom"] if args.wait_for_motion else None)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, sqlite3.Error, yaml.YAMLError) as exc:
        failures.append(f"无法读取完整 rosbag2: {exc}")
    if args.wait_for_motion and window["capture_start_ns"] and not window.get("capture_motion_verified"):
        failures.append("录制窗内未验证到持续至少 4 cm 的水平位移")
    if args.robonix_first and window["stop_reason"] == "duration":
        try:
            window["motion_result"] = read_result(session_id)
        except (OSError, ValueError, RuntimeError) as exc:
            failures.append(f"首测验证失败: {exc}")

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
    if window["capture_start_ns"] is not None:
        failures.extend(f"{role} 未录到有效数据" for role in required_roles if not streams.get(role, {}).get("count"))
    mapping = getattr(args, "mapping", None)
    expected_stop = ("mapping_finished" if mapping else "control_finished" if args.sdk_action
                     else "duration" if args.duration else "signal")
    finished = window["stop_reason"] == expected_stop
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
    if args.sdk_action:
        window.update(sdk_action=args.sdk_action, control_status="FAIL", control_event_count=0)
        if finished or "control_exit_code" in window:
            try:
                control = _read_events(session / record_control.EVENTS, window, session_id, strict=True)
                external_events.extend(control)
                window["control_event_count"] = len(control)
                if finished:
                    last = control[-1] if control else {}
                    if (window.get("control_exit_code") != 0 or last.get("event") != "control_finished"
                            or last.get("status") != "PASS" or last.get("action", args.sdk_action) != args.sdk_action):
                        raise ValueError("未收到与本次动作一致的 control_finished/PASS 回执")
                    window["control_status"] = "PASS"
            except (OSError, ValueError) as exc:
                failures.append(f"控制事件无效: {exc}")
    capture_start = window["capture_start_ns"]
    started = (datetime.fromtimestamp(capture_start / 1e9).astimezone() if capture_start
               else datetime.now().astimezone()).isoformat(timespec="seconds")
    meta = {
        "schema_version": 2, "session_id": session_id, "session_number": session.name[8:],
        "timestamp": started, "scene_id": args.scene_id, "session_type": args.session_type, "map_id": args.map_id,
        "map_ref": args.map_ref, "route_id": args.route.get("route_id") if args.route else None,
        "calib_id": args.calib_id,
        "platform": GO2_PLATFORM, "operator_notes": args.notes,
        "recording_issues": failures, "requested_duration_s": args.duration,
        "motion_required": args.wait_for_motion,
        "motion_source": ("sdk" if args.sdk_action else "robonix-first" if args.robonix_first
                          else "external" if args.wait_for_motion else None),
        **window,
        "ros": {"rmw": "rmw_cyclonedds_cpp", "domain_id": domain, "interface": interface},
        "topics": topics, "message_counts": raw_counts, "capture_message_counts": dict(counts), "streams": streams,
        "sensor_configs": {
            "camera": {"model": "GO2 forward RGB" if args.camera == "front" else "Intel RealSense D435i",
                       "width": size[0], "height": size[1]},
            "lidar": {"model": "Unitree UniLiDAR"},
        },
        "mid360_required": not args.no_mid360, "mid360_udp": udp,
    }
    if mapping:
        meta["paired_sweep_floor"] = os.getenv("GO2_PAIRED_SWEEP_FLOOR", "1") == "1"
        if getattr(mapping, "source", None):
            meta["resumed_from"] = mapping.source
        if getattr(mapping, "mid360", None):
            meta["mid360_to_base_link"] = mapping.mid360
        meta["init_map"] = {"status": "FAIL", "session_id": session_id, "map_id": args.map_id}
        meta["motion_source"] = "explore" if args.explore_steps else None
        try:
            if __package__:
                from .go2.explore.archive import finalize
            else:
                from go2.explore.archive import finalize
            if capture_start and (session / exploration.EVENTS).exists():
                events = _read_events(session / exploration.EVENTS, window, session_id)
                external_events.extend(events)
                if not finished:
                    # Cancellation can finish just after the capture window closes.
                    records = (session / exploration.EVENTS).read_text(encoding="utf-8").splitlines()
                    last = json.loads(records[-1]) if records else {}
                    if last.get("status") == "FAIL":
                        reason = last.get("reason") or last.get("error_type") or "未提供错误信息"
                        location = last.get("error_location")
                        if location and location not in reason:
                            reason += f" ({location})"
                        failures.append(f"探索未完成: {reason}")
            if finished and not failures:
                if (external_events and external_events[-1].get("status") == "BLOCKED"
                        and external_events[-1].get("steps") == 0):
                    meta["motion_source"] = None
                result = exploration.result(external_events, meta, args.explore_steps)
                snapshot = finalize(session, {**meta, "init_map": result})
                meta.update(init_map=result, map_snapshot=snapshot)
        except (ImportError, OSError, ValueError, TypeError, KeyError, RuntimeError, sqlite3.Error, yaml.YAMLError) as exc:
            failures.append(f"初始化地图未通过验收: {exc}")
    complete = not failures
    meta["recording_status"] = "complete" if complete else "incomplete"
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
    if "motion_trigger_ns" in window:
        events.append({"event": "motion_trigger", "timestamp_ns": window["motion_trigger_ns"],
                       "session_id": session_id, "source": meta["motion_source"]})
    if "motion_result" in window:
        events.append({"event": "first_motion_verified", "timestamp_ns": window["motion_result"]["received_ns"],
                       "session_id": session_id, "result": window["motion_result"]})
    events.append({"event": "recording_finalized", "timestamp_ns": time.time_ns(), "session_id": session_id,
                   "result": meta["recording_status"], "issues": failures})
    with (session / "recording_events.jsonl").open("a", encoding="utf-8") as stream:
        for event in sorted(events, key=lambda item: item["timestamp_ns"]):
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
    if capture_start is None:
        print("录制窗未开始，原包仅供排查，不代表各传感器断流")
    else:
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


def _deliver_map(session: Path, map_id: str, *, validate=False) -> int:
    """Export this exact session after all sensor and SDK resources have closed."""
    destination = PROJECT / "datasets" / map_id / session.name
    if destination.exists() or destination.is_symlink():
        raise RuntimeError(f"拒绝覆盖已有数据集: {destination}")
    subprocess.run([sys.executable, str(PROJECT / "scripts/assemble_dataset.py"),
                    "--bag-dir", str(session), "--output", str(destination)], check=True)
    meta = yaml.safe_load((session / "meta.yaml").read_text(encoding="utf-8"))
    distance = json.loads((destination / "map_validity.json").read_text(encoding="utf-8"))
    if distance["session_id"] != meta["session_id"]:
        raise RuntimeError("建图位移与导出会话不符")
    if validate:
        check = subprocess.run([sys.executable, str(PROJECT / "scripts/validate_go2_dataset.py"),
                                str(destination), "--decode-media"], text=True, stdout=subprocess.PIPE)
        report = json.loads(check.stdout)
        (destination / "validation.json").write_text(check.stdout, encoding="utf-8")
        if (check.returncode or not report["ok"]) and not report.get("insufficient_mapping_distance"):
            raise RuntimeError(f"数据集校验失败: {report.get('error')}")
    else:
        report = meta
    result = report["init_map"]
    if result["map_id"] != map_id or result["step_limit"] != exploration.EXPLORE_ALL:
        raise RuntimeError("本次导出与完整探索任务不符")
    complete = result["status"] == "PASS" and result["steps"] > 0 and result["reason"] in ("visited", "no_frontiers")
    summary = dict(status=("PASS" if validate else "RECORDED") if complete else "BLOCKED",
                   reason=result["reason"], map_id=map_id, session_id=report["session_id"],
                   steps=result["steps"] if validate else None, commanded_legs=result["steps"],
                   frontiers=result["frontiers"], dataset=str(destination),
                   raw=str(session), map=str(destination / "map/occupancy.yaml"),
                   dataset_validation="passed" if validate else "deferred",
                   validation=str(destination / "validation.json") if validate else None)
    if result.get("navigation") == "nav2":
        summary.update({k: result[k] for k in ("navigation", "strategy", "attempts", "goals_reached")})
    if validate and result.get("navigation") == "nav2":
        evidence = report["navigation_summary"]
        complete = complete and evidence["complete"] and report["planar_motion_detected"]
        summary.update(status="PASS" if complete else "BLOCKED",
                       commanded_legs=evidence["commanded_legs"], steps=evidence["translation_legs"],
                       verified_frontiers=evidence["verified_frontiers"],
                       max_planar_displacement_m=report["max_planar_displacement_m"])
    summary.update(mapping_distance=distance, exploration_complete=complete,
                   mapping_valid=complete and distance["distance_valid"])
    if not distance["distance_valid"]:
        complete = False
        summary.update(status="INVALID", reason="insufficient_mapping_distance",
                       exploration_reason=result["reason"])
        if validate:
            summary["dataset_validation"] = "failed"
        print(f"无效建图，持续平移 {distance['distance_m']:.3f} m，"
              f"至少需要 {distance['minimum_m']:.1f} m 且有非旋转移动记录", file=sys.stderr)
    (destination / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    print("GO2_RESULT " + json.dumps(summary, ensure_ascii=False))
    if not complete:
        progress = f"发出运动指令 {summary['commanded_legs']} 段"
        if result.get("navigation") == "nav2":
            progress += f"，尝试 {summary['attempts']} 次，到达前沿 {summary['goals_reached']} 个"
            if validate:
                progress += f"，里程计确认平移 {summary['steps']} 段"
        print(f"建图未通过，{progress}。保留地图和录制数据。原因 {summary['reason']}", file=sys.stderr)
        return 2
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="在 GO2 Jetson 上录制双雷达 rosbag2", allow_abbrev=False)
    exploration.add_options(parser)
    parser.add_argument("session", nargs="?", help="十进制会话编号，默认自动分配")
    parser.add_argument("notes", nargs="?", default="", help="巡检备注")
    parser.add_argument("--interface", help="GO2 侧以太网接口，如 enP8p1s0")
    parser.add_argument("--domain-id", type=int, help="ROS Domain ID，默认取现场配置或 0")
    parser.add_argument("--camera", choices=("front", "d435i"), default="front", help="主相机，默认 GO2 前视 RGB")
    parser.add_argument("--duration", type=float, help="录制秒数，省略则由 Ctrl-C 停止")
    parser.add_argument("--probe", action="store_true", help="只检查数据源是否收到消息，不创建录制")
    parser.add_argument("--wait-for-motion", action="store_true", help="等到操作员移动后再开始计时")
    parser.add_argument("--motion-timeout", type=float, default=45, help="最多等待移动的秒数，默认 45")
    parser.add_argument("--motion-preroll", type=float, default=0, help="在录制窗内保留触发前 0–2 秒")
    parser.add_argument("--robonix-first", action="store_true", help="首测协调程序专用，从标准输入接收停车结果")
    parser.add_argument("--sdk-action", choices=record_control.ACTIONS, help="录制窗开启后执行一次板载短动作，动作结束即停录")
    parser.add_argument("--confirm-clear", action="store_true", help="确认机身站稳、无外接线、全程及盲区净空、现场可急停")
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
    parser.add_argument("--flat-floor", action="store_true", help="启用机载雷达双向扫描近地复核（默认启用，兼容旧命令）")
    args = parser.parse_args()
    if args.flat_floor and not args.init_map:
        parser.error("--flat-floor 仅用于 GO2 初始化建图")
    if args.flat_floor:
        os.environ["GO2_PAIRED_SWEEP_FLOOR"] = "1"
    if args.explore_all and not args.map_id:
        args.map_id = datetime.now().astimezone().strftime("go2_%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    if args.explore_all and not args.confirm_clear:
        print("未提供 --confirm-clear，仅检查起点并导出局部观测，禁止移动")
    try:
        exploration.check_options(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.session is not None and not args.session.isdecimal():
        parser.error("会话编号必须为十进制数字")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration 必须是有限的正数")
    if not 0 < args.motion_timeout <= 180:
        parser.error("--motion-timeout 必须大于 0 且不超过 180 秒")
    if (not 0 <= args.motion_preroll <= 2 or (args.motion_preroll and not args.wait_for_motion)
            or (args.duration is not None and args.motion_preroll >= args.duration)):
        parser.error("--motion-preroll 需与 --wait-for-motion 一起使用，范围 0–2 秒且小于录制时长")
    if args.robonix_first and (args.session_type != "capture" or not args.wait_for_motion
                              or args.duration != 3 or args.motion_preroll != 1 or args.no_mid360):
        parser.error("首测要求双雷达、3 秒录制、等待移动并预录 1 秒")

    deploy = Path(os.environ.get("GO2_DEPLOY_DIR", CONSOLE / "deployments/default")).expanduser()
    try:
        _configure_session(args)
        settings = _settings()
        interface, domain = _configure_ros(args, settings)
        if args.sdk_action and domain != 0:
            raise ValueError("SDK 动作录制要求实际 ROS Domain 为 0")
        with tempfile.TemporaryDirectory(prefix="go2-record-") as scratch, ExitStack() as stack:
            session_id = uuid4().hex
            if args.init_map:
                stack.enter_context(exploration.launch(args, session_id, Path(scratch), interface, domain))
            node, topics, required, size = _discover(args, stack, deploy, Path(scratch), interface, domain)
            receiver, bind_ip = _mid360_sockets(stack, args, interface, topics)
            _probe_mid360(receiver, topics, args)
            if args.probe:
                print("GO2_GRAPH " + json.dumps(inspect_graph(node)))
                print("GO2_TOPICS " + json.dumps(topics))
                print("GO2_UDP " + json.dumps({key.data[0]: key.data[1] for key in receiver.get_map().values()}))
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
            exit_code, udp, window = _record(session, node, topics, required, args, receiver, bind_ip, session_id)
            if not _write_metadata(session, args, interface, domain, session_id, topics, required,
                                   size, exit_code, udp, window):
                return 1

            _copy_memory(session)

        if args.explore_all:
            return _deliver_map(session, args.map_id, validate=args.validate_dataset)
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
    except exploration.PreflightBlocked as exc:
        print("GO2_RESULT " + json.dumps(dict(status="BLOCKED", stage="preflight", steps=0,
                                              reason=str(exc), dataset=None, map=None), ensure_ascii=False))
        return 2
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError, yaml.YAMLError) as exc:
        print(f"GO2 录制失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

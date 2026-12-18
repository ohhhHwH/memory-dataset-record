#!/usr/bin/env python3
"""只读核验组装后的 GO2 会话，向标准输出写入 JSON，失败时返回 1。"""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import yaml

if __package__:
    from .go2.control.guard import AXES, PAIRS
    from .go2.explore import archive, launch as exploration
    from .go2.explore.distance import mapping_distance
    from .go2.motion import Displacement, verify_result
    from .session_metadata import GO2_PLATFORM, MOTION_MIN_DISTANCE_M
else:
    from go2.control.guard import AXES, PAIRS
    from go2.explore import archive, launch as exploration
    from go2.explore.distance import mapping_distance
    from go2.motion import Displacement, verify_result
    from session_metadata import GO2_PLATFORM, MOTION_MIN_DISTANCE_M


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _asset(root, name, directory):
    relative = Path(name)
    path = root / relative
    _require(relative.parent == Path(directory) and path.resolve().is_relative_to(root),
             f"索引路径超出 {directory} 目录 {name}")
    _require(path.is_file() and path.stat().st_size, f"文件缺失或为空 {name}")
    return path


def _check_pcd(path, count, mid360):
    # extract_lidar 保存自带雷达 ASCII 六列，MID-360 二进制 <ffffB。
    with path.open("rb") as stream:
        header = {}
        for _ in range(16):
            key, _, value = stream.readline(512).strip().partition(b" ")
            header[key] = value
            if key == b"DATA":
                break
        _require(count > 0 and header.get(b"POINTS") == str(count).encode(), f"点数不一致 {path}")
        if mid360:
            valid = header.get(b"DATA") == b"binary" and path.stat().st_size - stream.tell() == 17 * count
        else:
            lines = 0
            for line in stream:
                _require(len(line.split()) == 6, f"点云数据列数异常 {path}")
                lines += 1
            valid = header.get(b"DATA") == b"ascii" and lines == count
        _require(valid, f"点云数据与索引不符 {path}")


def _decode(path):
    import cv2

    try:
        if path.suffix == ".png":
            _require(cv2.imread(str(path), cv2.IMREAD_UNCHANGED) is not None, f"图片解码失败 {path}")
            return 1
        video = cv2.VideoCapture(str(path))
        try:
            frames = 0
            while video.read()[0]:
                frames += 1
            return frames
        finally:
            video.release()
    except cv2.error as exc:
        raise ValueError(f"解码失败 {path} {exc}") from exc


def _check_media(root, rows, meta, manifest, counts, decode_media):
    calib = yaml.safe_load((root / "camera_calib.yaml").read_text(encoding="utf-8"))
    _require(calib["platform"] == GO2_PLATFORM and isinstance(calib["rgb"]["calibrated"], bool),
             "相机标定信息不完整")
    refs = {"image_refs": set(), "depth_refs": set(), "video_clip_refs": set()}
    for kind, directory, field in (("rgb", "images", "image_refs"), ("depth", "depth", "depth_refs")):
        if kind == "depth" and not manifest["num_depth"] and not meta["topics"].get("depth"):
            continue
        for row in rows(f"{directory}_index.csv", "ts", session_id=(kind == "rgb")):
            path = _asset(root, row["file_path"], directory)
            with path.open("rb") as stream:
                _require(stream.read(8) == b"\x89PNG\r\n\x1a\n", f"无效 PNG {path}")
            _require(int(row["frame_id"]) == counts[kind] and row["file_path"] not in refs[field],
                     f"图片索引有重复或缺帧 {path}")
            if decode_media:
                _decode(path)
            refs[field].add(row["file_path"])
            counts[kind] += 1
        _require(counts[kind], f"没有 {kind} 图像")

    for row in rows("videos_index.csv", None, session_id=False):
        path = _asset(root, row["file_path"], "videos")
        _require(row["file_path"] not in refs["video_clip_refs"], f"视频索引重复 {path}")
        refs["video_clip_refs"].add(row["file_path"])
        if row["camera_type"] == "rgb":
            with path.open("rb") as stream:
                _require(stream.read(8)[4:] == b"ftyp", f"无效 MP4 {path}")
            _require(int(row["start_frame_id"]) == 0 and int(row["end_frame_id"]) == counts["rgb"] - 1,
                     "视频索引与 RGB 帧范围不符")
            counts["rgb_videos"] += 1
        if decode_media:
            expected = counts["rgb" if row["camera_type"] == "rgb" else "depth"]
            _require(_decode(path) == expected, f"视频解码帧数不符 {path}")
        counts["videos"] += 1

    nodes = json.loads((root / "memory_nodes.json").read_text(encoding="utf-8"))
    _require(isinstance(nodes, list), "记忆节点应为列表")
    counts["nodes"] = len(nodes)
    prefix = manifest.get("session_dir", manifest["session_id"]) + "/"
    for node in nodes:
        for field, paths in refs.items():
            for ref in node[field]:
                _require(ref.removeprefix(prefix) in paths, f"记忆节点 {node['node_id']} 引用无效 {ref}")


def _sdk_control(root, meta, manifest, start, end):
    for key in ("motion_source", "sdk_action", "control_status", "control_exit_code", "control_event_count"):
        _require(meta[key] == manifest[key], f"清单与动作记录不一致 {key}")
    action = meta["sdk_action"]
    steps = PAIRS.get(action, (action,))
    with (root / "control_events.jsonl").open(encoding="utf-8") as stream:
        events = list(map(json.loads, stream))
    _require(events and len(events) == meta["control_event_count"] and meta["control_status"] == "PASS"
             and meta["control_exit_code"] == 0, "动作记录不完整")
    last = events[-1]
    _require(last["event"] == "control_finished" and last["status"] == "PASS" and last["action"] == action,
             "动作完成回执异常")
    times = [e["timestamp_ns"] for e in events]
    _require(start <= times[0] and times[-1] <= end and times == sorted(times), "动作事件时间异常")
    keys = ("control_step_started", "control_step_stopped", "control_visual_motion")
    actual = [(e["action"], e["event"]) for e in events if e["event"] in keys]
    _require(actual == [(s, k) for s in steps for k in keys], "动作顺序或视觉证据不完整")
    for event in events:
        if event["event"] == "control_step_stopped":
            _require(event["sdk_stop_ack"] is True and event["stopped"] is True and event["move_seen"] is True
                     and event["sdk_exit"] == 0, "动作未确认停车")
            delta = event["delta_xy_m_yaw_rad"]
            axis = AXES[event["action"]]
            _require(len(delta) == 3 and all(map(math.isfinite, delta)) and
                     sum(a*b for a, b in zip(axis, delta)) >= (.035 if axis[2] else .02), "动作方向或位移异常")
        if event["event"] == "control_visual_motion" and event["action"].startswith("turn-"):
            _require(event["reliable"] is True and event["consistent"] is True
                     and event["dx_px"] * AXES[event["action"]][2] > 0, "视觉未证实转向")
    turn_windows = []
    for e in events:
        if e["event"] == "control_step_started":
            began = e["timestamp_ns"]
        if e["event"] == "control_step_stopped" and e["action"].startswith("turn-"):
            turn_windows.append((began, e["timestamp_ns"], AXES[e["action"]][2]))
    result = {"action": action, "steps": list(steps), "stopped": True}
    if turn_windows:
        # Recompute signed angles directly from bag odometry, independent of the worker.
        with (root / "odometry.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        angles = []
        for begin, finish, sign in turn_windows:
            yaws = []
            for row in rows:
                if begin <= int(row["t"]) <= finish:
                    x, y, z, w = (float(row[k]) for k in ("qx", "qy", "qz", "qw"))
                    _require(.98 < x*x+y*y+z*z+w*w < 1.02, "转向四元数异常")
                    yaws.append(math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
            _require(len(yaws) >= 3, "转向时里程计样本不足")
            change = math.remainder(yaws[-1] - yaws[0], 2*math.pi)
            _require(sign*change >= .035, "录制轨迹不支持声明的转向")
            angles.append(round(math.degrees(change), 2))
        result["yaw_change_deg"] = angles
    return result


def _explore_motion(ledger, odometry):
    """Independently check every SDK step against bag receive-time odometry."""
    records = []
    stream = iter(odometry)
    pending = next(stream, None)
    for idx, step in enumerate(ledger):
        if step["event"] == "navigation_leg" and step["move_seen"]:
            action = "navigate"
            begin, end = step["start_ns"], step["stop_ns"]
        elif step["event"] == "exploration_step":
            action = step["action"]
            begin, end = [entry["timestamp_ns"] for entry in step["control"]
                          if entry["event"] in ("control_step_started", "control_step_stopped")]
        else:
            continue
        first = last = None
        count = 0
        travel = Displacement()
        translated = False
        # A sparse bag's first sample past this stop may already be the
        # first sample of the next leg. Keep it until that window is read.
        while pending is not None and int(pending["t"]) <= end:
            row, pending = pending, next(stream, None)
            t = int(row["t"])
            if t < begin:
                continue
            x, y, z, w = (float(row[k]) for k in ("qx", "qy", "qz", "qw"))
            _require(.98 < x*x + y*y + z*z + w*w < 1.02, "探索里程计四元数异常")
            pose = (float(row["x"]), float(row["y"]), math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
            first = first or pose
            last = pose
            travel.observe(*pose[:2])
            translated = translated or travel.moved
            count += 1
        _require(count >= 3, f"探索第 {step['step']} 段里程计样本不足")
        dx, dy = last[0]-first[0], last[1]-first[1]
        forward = dx*math.cos(first[2]) + dy*math.sin(first[2])
        angle = math.remainder(last[2]-first[2], math.tau)
        if action == "navigate":
            lateral = dy*math.cos(first[2]) - dx*math.sin(first[2])
            x, y, yaw = step["delta_xy_m_yaw_rad"]
            motion = math.hypot(dx, dy) >= .02
            if idx and ledger[idx-1].get("reason") == "sweep":
                plan = ledger[idx-1]
                expected = math.remainder(plan["goal_yaw"]-plan["pose"][2], math.tau)
                motion = abs(math.remainder(angle-expected, math.tau)) <= .3
            ok = (math.hypot(forward-x, lateral-y) <= .05
                  and abs(math.remainder(angle-yaw, math.tau)) <= .08
                  and (step["outcome"] != "reached" or motion))
        else:
            sign = AXES[action][2]
            ok = sign*angle >= .035 if sign else forward >= .02
        _require(ok, f"探索第 {step['step']} 段录制轨迹未证实 {action}")
        records.append(dict(step=step["step"], action=action, samples=count,
                            forward_m=round(forward, 5), yaw_rad=round(angle, 5)))
        if action == "navigate":
            plan = ledger[idx-1]
            records[-1].update(attempt=step["attempt"], outcome=step["outcome"],
                               reason=plan["reason"], lateral_m=round(lateral, 5),
                               max_displacement_m=travel.maximum,
                               translated=translated and plan["reason"] != "sweep")
    return records


def _navigation_summary(result, records):
    """Keep the raw ledger's command indices independent of measured translations."""
    translated = [r for r in records if r["translated"]]
    arrived = sum(r["outcome"] == "reached" and r["reason"] == "frontier" for r in translated)
    complete = (result["status"] == "PASS" and result["reason"] in ("visited", "no_frontiers")
                and result["goals_reached"] > 0 and arrived > 0)
    return dict(commanded_legs=len(records), translation_legs=len(translated),
                verified_frontiers=arrived, complete=complete)


def _navigation_poses(ledger, poses):
    """Cross-check each claimed arrival against post-stop SLAM samples from the bag."""
    if __package__:
        from .go2.explore.mission import arrived
    else:
        from go2.explore.mission import arrived

    samples = iter(poses)
    for leg in ledger:
        if leg["event"] != "navigation_leg" or leg["outcome"] != "reached":
            continue
        found = False
        for row in samples:
            t = int(row["t"])
            if t < leg["stop_ns"]:
                continue
            if t > leg["timestamp_ns"]:
                break
            x, y, z, w = (float(row[k]) for k in ("qx", "qy", "qz", "qw"))
            pose = (float(row["x"]), float(row["y"]), math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
            if (arrived(pose, leg["goal"]) and math.dist(pose[:2], leg["pose"][:2]) <= .06
                    and abs(math.remainder(pose[2]-leg["pose"][2], math.tau)) <= .06):
                found = True
                break
        _require(found, f"地图轨迹未证实导航第 {leg['attempt']} 次到达")


def _capture(root, report, require_motion):
    meta = yaml.safe_load((root / "meta.yaml").read_text(encoding="utf-8"))
    manifest = yaml.safe_load((root / "dataset_manifest.yaml").read_text(encoding="utf-8"))
    _require(meta["platform"] == manifest["platform"] == GO2_PLATFORM, "仅支持 GO2 会话")
    _require(meta["recording_status"] == manifest["recording_status"] == "complete"
             and manifest["processing_status"] == "complete", "录制或组装未完成")
    sid = manifest["session_id"]
    _require(isinstance(sid, str) and sid, "无有效 session_id")
    report["session_id"] = sid
    require_motion = require_motion or meta.get("motion_required", False)
    if meta.get("motion_source") == "robonix-first":
        require_motion = True
        report["motion_result"] = verify_result(meta["motion_result"])
    start, end = None, None
    if meta.get("schema_version"):
        for key in ("schema_version", "session_id", "capture_start_ns", "capture_end_ns", "streams"):
            _require(meta[key] == manifest[key], f"清单与 meta.yaml 不一致 {key}")
        start, end = meta["capture_start_ns"], meta["capture_end_ns"]
        _require(type(start) is int and type(end) is int and 0 < start < end, "无有效录制时间窗")
        if meta.get("motion_source") == "sdk":
            report["sdk_control"] = _sdk_control(root, meta, manifest, start, end)
        if "motion_trigger_ns" in meta:
            trigger = meta["motion_trigger_ns"]
            _require(start <= trigger < end and trigger - start == meta["motion_preroll_ns"], "移动触发时刻与预录时长不符")
        duration = (end - start) / 1e9
        _require(duration == meta["capture_duration_s"] == manifest["duration_sec"], "时间窗与录制时长不符")
        if meta.get("requested_duration_s") is not None:
            _require(round(meta["requested_duration_s"] * 1e9) == end - start, "未达到要求时长")
        report["duration_s"] = duration
        with (root / "recording_events.jsonl").open(encoding="utf-8") as stream:
            events = {e["event"]: e for e in map(json.loads, stream) if e["session_id"] == sid}
        _require(events["capture_start"]["timestamp_ns"] == start and events["capture_end"]["timestamp_ns"] == end
                 and events["recording_finalized"]["result"] == "complete", "录制事件不完整")
    else:
        _require(not require_motion, "旧会话没有录制时间窗，无法核验窗内位移")
        report["warning"] = "旧会话没有录制时间窗，仅核验全包导出内容"

    return meta, manifest, start, end, require_motion


def _round_trip(odom, start):
    """Project odom positions onto the initial body X axis. Twist is already body-relative."""
    axis, samples = None, []
    for row in odom:
        x, y, z, w = (float(row[k]) for k in ("qx", "qy", "qz", "qw"))
        a, b = w * w + x * x - y * y - z * z, 2 * (x * y + w * z)
        norm, speed = math.hypot(a, b), float(row["v_linear_x"])
        _require(math.isfinite(norm) and norm > 1e-6 and math.isfinite(speed), "机身朝向或纵向速度无效")
        axis = axis or (a / norm, b / norm)
        _require(a * axis[0] + b * axis[1] >= 0.707 * norm, "机身偏航超过 45°，无法认定直线倒退")
        xy = float(row["x"]), float(row["y"])
        position = xy[0] * axis[0] + xy[1] * axis[1]
        samples.append(((int(row["t"]) - start) / 1e9, position, speed, xy))

    _require(samples and samples[0][0] <= 0.2 and samples[-1][0] >= 2.8, "里程计未覆盖 3 秒往返窗口")
    switch, peak, _, peak_xy = max(samples, key=lambda sample: sample[1])
    _require(abs(switch - 1.5) <= 0.25, f"纵向位移峰值在 {switch:.3f} s，超出 1.5 ± 0.25 s")
    result = {"switch_s": switch}
    for key, sign, edge in (("forward", 1, samples[0]), ("reverse", -1, samples[-1])):
        distance = peak - edge[1]
        _require(distance >= MOTION_MIN_DISTANCE_M, f"{key} 纵向位移不足 4 cm")
        _require(distance >= math.dist(edge[3], peak_xy) * 0.707, f"{key} 侧向位移过大")
        active = 0.0
        for (t, _, speed, _), (next_t, _, _, _) in zip(samples, samples[1:]):
            dt = next_t - t
            _require(0 < dt <= 0.2 + 1e-9, "里程计时间倒序、重复或间隔超过 200 ms")
            if (t < switch) == (sign == 1) and speed * sign >= 0.01:
                active += dt
        _require(active >= 1.0, f"{key} 同向速度持续时间不足 1 s")
        result[key + "_m"] = distance
        result[key + "_velocity_s"] = active
    return result


def _check(root, report, require_motion, decode_media, require_round_trip):
    meta, manifest, start, end, require_motion = _capture(root, report, require_motion or require_round_trip)
    if meta.get("init_map") or manifest.get("init_map"):
        for key in ("session_id", "session_type", "map_id", "map_ref", "init_map", "map_snapshot"):
            _require(meta[key] == manifest[key], f"建图清单与 meta.yaml 不一致 {key}")
        with (root / "recording_events.jsonl").open(encoding="utf-8") as stream:
            ledger = [e for e in map(json.loads, stream)
                      if e["event"] not in ("capture_start", "capture_end", "recording_finalized")]
        _require(exploration.result(ledger, meta, meta["init_map"]["step_limit"]) == meta["init_map"],
                 "探索事件与汇总不符")
        archive.verify(root, meta)
        poses = archive.pose_summary(root, meta)
        _require(poses == manifest["map_pose"], "map_pose.csv 记录数、大小或 SHA-256 不符")
        report["init_map"] = meta["init_map"]
        report["map_snapshot"] = meta["map_snapshot"]
        report["map_pose"] = poses

    def rows(filename, time_key, *, session_id=True):
        with (root / filename).open(newline="", encoding="utf-8") as stream:
            for line, row in enumerate(csv.DictReader(stream), 2):
                if session_id:
                    _require(row["session_id"] == report["session_id"], f"{filename} 第 {line} 行会话不匹配")
                if time_key:
                    t = int(row[time_key])
                    until = int(row["receive_end_ns"]) if filename == "lidar_index.csv" else t + 1
                    _require(t < until and (start is None or start <= t < until <= end),
                             f"{filename} 第 {line} 行超出录制时间窗")
                yield row

    counts = Counter()
    tracker, moved = Displacement(), False
    for row in rows("odometry.csv", "t"):
        xy = float(row["x"]), float(row["y"])
        _require(all(map(math.isfinite, xy)), "里程计坐标非有限数")
        tracker.observe(*xy)
        moved = moved or tracker.moved
    counts["odom"] = tracker.samples
    _require(math.isfinite(tracker.maximum), "里程计位移非有限数")
    report["max_planar_displacement_m"] = tracker.maximum
    report["planar_motion_detected"] = moved if start is not None else None
    if meta.get("motion_source") == "explore":
        _require("init_map" in report, "探索运动缺少建图凭据")
        report["explore_motion"] = _explore_motion(ledger, rows("odometry.csv", "t"))
        _require(len(report["explore_motion"]) == report["init_map"]["steps"] > 0, "探索动作和轨迹数量不符")
        if report["init_map"].get("navigation") == "nav2":
            _navigation_poses(ledger, rows("map_pose.csv", "t"))
    if report.get("init_map", {}).get("navigation") == "nav2":
        nav = _navigation_summary(report["init_map"], report.get("explore_motion", []))
        report["navigation_summary"] = nav
        if report["init_map"]["status"] == "PASS":
            _require(nav["complete"] and moved, "缺少到达探索前沿的持续平移证据")
    observed = any(r.get("translated", abs(r["forward_m"]) >= .02) or abs(r["yaw_rad"]) >= .035
                   for r in report.get("explore_motion", []))
    report["motion_detected"] = (moved or "sdk_control" in report or observed) if start is not None else None
    counts["poses"] = sum(1 for _ in rows("base_link_pose.csv", "t", session_id=False))

    roles = {"go2": "imu", "mid360": "mid360_imu"}
    for row in rows("imu.csv", "receive_time_ns"):
        _require(all(math.isfinite(float(row[f"{kind}_{axis}"]))
                     for kind in ("angular_velocity", "linear_acceleration") for axis in "xyz"), "IMU 样本非有限数")
        counts[roles[row["sensor_id"]]] += 1

    roles = {"go2": "lidar", "mid360": "mid360_lidar"}
    for row in rows("lidar_index.csv", "receive_start_ns"):
        role = roles[row["sensor_id"]]
        mid = role == "mid360_lidar"
        path = _asset(root, row["file_path"], "lidar_mid360" if mid else "lidar")
        _require(path.name == f"cloud_{counts[role]:06d}.pcd" and int(row["frame_index"]) == counts[role],
                 f"点云编号不连续 {path}")
        _check_pcd(path, int(row["point_count"]), mid)
        counts[role] += 1
        if row["packet_count"]:
            _require(mid and int(row["packet_count"]) > 0, f"无效 UDP 包数 {path}")
            counts["mid360_packets"] += int(row["packet_count"])

    _check_media(root, rows, meta, manifest, counts, decode_media)
    report["counts"] = dict(counts)
    for key, role in (("images", "rgb"), ("depth", "depth"), ("videos", "videos"), ("nodes", "nodes"),
                      ("lidar", "lidar"), ("lidar_mid360", "mid360_lidar")):
        _require(manifest[f"num_{key}"] == counts[role], f"清单计数不符 num_{key}")
    _require(counts["poses"] and counts["rgb_videos"] and counts["nodes"], "缺少轨迹、RGB 视频或记忆节点")
    required = ["rgb", "odom", "imu", "lidar"]
    if meta["topics"].get("depth"):
        required.append("depth")
    if meta.get("mid360_required", True):
        required.extend(("mid360_lidar", "mid360_imu"))
    for role in required:
        _require(counts[role] > 0, f"缺少数据 {role}")
        if start is not None:
            stream = meta["streams"][role]
            key = "mid360_packets" if role == "mid360_lidar" and stream["source"] == "udp" else role
            _require(counts[key] == stream["count"], f"导出数量与录制窗计数不符 {role}")
    if "max_planar_displacement_m" in manifest:
        _require(math.isclose(manifest["max_planar_displacement_m"], tracker.maximum, abs_tol=1e-9),
                 "里程计位移与清单不符")
    if "init_map" in report:
        distance = mapping_distance(root, meta)
        report["mapping_distance"] = distance
        if "mapping_distance" in manifest:
            _require(manifest["mapping_distance"] == distance, "建图距离与录包轨迹不一致")
            _require(manifest.get("mapping_valid") is (distance["distance_valid"]
                     and report["init_map"]["status"] == "PASS"), "建图有效性与录包不一致")
        if not distance["distance_valid"]:
            report["insufficient_mapping_distance"] = True
            raise ValueError(f"无效建图，持续平移 {distance['distance_m']:.3f} m，"
                             f"至少需要 {distance['minimum_m']:.1f} m 且有非旋转移动记录")
    if require_motion:
        _require(moved, f"窗内未测到持续至少 {MOTION_MIN_DISTANCE_M} m 的水平位移")
    if require_round_trip:
        _require(end - start == 3_000_000_000, "往返验证需要 3 秒录制窗")
        report["round_trip"] = _round_trip(rows("odometry.csv", "t"), start)


def validate_dataset(root: Path, *, require_motion=False, decode_media=False, require_round_trip=False,
                     require_complete_exploration=False) -> dict:
    decode_media = decode_media or require_complete_exploration
    report = {"ok": False, "dataset": str(root), "decode_media": decode_media}
    try:
        _check(root.resolve(), report, require_motion, decode_media, require_round_trip)
        if require_complete_exploration:
            _require(report.get("navigation_summary", {}).get("complete") is True
                     and report.get("planar_motion_detected") is True,
                     "未完成 Nav2 探索，需核实持续平移、前沿到达和探索终态")
        report["ok"] = True
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ImportError, RuntimeError,
            OverflowError, csv.Error, yaml.YAMLError) as exc:
        report["error"] = f"{type(exc).__name__} {exc}"
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="包含 dataset_manifest.yaml 的会话目录")
    parser.add_argument("--require-motion", action="store_true", help="普通采集要求连续 3 条里程计位移达 4 cm，建图始终要求 10 m")
    parser.add_argument("--require-complete-exploration", action="store_true",
                        help="验收完整 Nav2 探索，核实前沿到达、持续平移、探索终态并解码媒体")
    parser.add_argument("--require-round-trip", action="store_true", help="验证 3 秒窗内先前进后倒退，各约 1.5 秒且至少 4 cm")
    parser.add_argument("--decode-media", action="store_true", help="使用 OpenCV 解码每帧 PNG 和视频并核对帧数")
    args = parser.parse_args()
    result = validate_dataset(args.session, require_motion=args.require_motion, decode_media=args.decode_media,
                              require_round_trip=args.require_round_trip,
                              require_complete_exploration=args.require_complete_exploration)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["ok"] else 1)

"""Archive a GO2 exploration's last in-window occupancy grid and SLAM graph.

Only decoding a raw ROS message requires ROS. A copied dataset is verifiable offline.
"""

from array import array
from contextlib import closing
import csv
import hashlib
import math
from pathlib import Path
import shutil
import sqlite3

import yaml

from .launch import valid_blocked_stop


_GRAPH = ("map/map.posegraph", "map/map.data")
_FILES = (*_GRAPH, "map/grid.bin", "map/occupancy.pgm", "map/occupancy.yaml")


def _identity(meta):
    init = meta["init_map"]
    partial = init["status"] == "BLOCKED" and valid_blocked_stop(
        init.get("step_limit"), init.get("steps"), init.get("reason"), meta.get("motion_source"))
    if meta["session_type"] != "exploration" or not (init["status"] == "PASS" or partial):
        raise ValueError("init_map 未成功完成建图")
    for key in ("session_id", "map_id"):
        if not isinstance(meta[key], str) or not meta[key] or init[key] != meta[key]:
            raise ValueError(f"init_map 与会话不符 {key}")
    if meta["map_ref"]["map_id"] != meta["map_id"]:
        raise ValueError("map_ref 与 map_id 不符")
    observed = meta["map_ref"].get("observed")
    if observed is not None and (observed["map_id"] != meta["map_id"] or observed["mode"] != "mapping"):
        raise ValueError("地图生命周期与本次建图会话不符")
    for role in ("map", "map_pose"):
        topic = meta["topics"][role]
        stream = meta.get("streams", {}).get(role)
        if not topic or (stream is not None and (stream.get("topic", topic) != topic or stream["count"] <= 0)):
            raise ValueError(f"建图话题或计数无效 {role}")
    return dict(session_id=meta["session_id"], map_id=meta["map_id"], topic=meta["topics"]["map"], frame_id="map")


def _digest(root, name):
    path = root / name
    if not path.is_file() or not path.stat().st_size or path.resolve() != root.resolve() / name:
        raise ValueError(f"地图文件缺失、为空或为链接 {name}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def _check_pose(xyz, xyzw):
    if (len(xyz) != 3 or len(xyzw) != 4 or not all(map(math.isfinite, xyz))
            or not math.isclose(math.hypot(*xyzw), 1, abs_tol=1e-3)):
        raise ValueError("地图位置或四元数无效")


def _check_grid(snapshot, grid):
    w, h, res = snapshot["width"], snapshot["height"], snapshot["resolution_m"]
    if (type(w) is not int or type(h) is not int or min(w, h) <= 0 or w * h != len(grid)
            or not math.isfinite(res) or res <= 0 or snapshot["frame_id"] != "map"):
        raise ValueError("占据栅格宽高、分辨率或坐标系无效")
    _check_pose(snapshot["origin_xyz_m"], snapshot["origin_xyzw"])
    # Signed int8 -1 is stored as 0xff. All other cells must be probabilities 0..100.
    known = len(grid) - grid.count(255)
    if not known or grid.translate(None, bytes(range(101)) + b"\xff"):
        raise ValueError("占据栅格值越界或全部未知")
    return known


def _decode_grid(data):
    from nav_msgs.msg import OccupancyGrid
    from rclpy.serialization import deserialize_message

    return deserialize_message(data, OccupancyGrid)


def _last_grid(session, meta):
    info = yaml.safe_load((session / "metadata.yaml").read_text(encoding="utf-8"))["rosbag2_bagfile_information"]
    identity = _identity(meta)
    start, end = meta["capture_start_ns"], meta["capture_end_ns"]
    last, reason = None, "未收到消息"
    for name in info["relative_file_paths"]:
        path = (session / name).resolve()
        if not path.is_relative_to(session.resolve()):
            raise ValueError(f"rosbag2 分片路径越界 {name}")
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
            rows = db.execute(
                "SELECT m.timestamp, m.data FROM messages m JOIN topics t ON m.topic_id=t.id "
                "WHERE t.name=? AND t.type='nav_msgs/msg/OccupancyGrid' AND m.timestamp>=? AND m.timestamp<? "
                "ORDER BY m.timestamp DESC, m.id DESC", (identity["topic"], start, end))
            for received, payload in rows:
                try:
                    msg = _decode_grid(payload)
                    stamp, grid_info = msg.header.stamp, msg.info
                    p, q = grid_info.origin.position, grid_info.origin.orientation
                    grid = array("b", msg.data).tobytes()
                    snap = dict(identity, frame_id=msg.header.frame_id.lstrip("/"), receive_time_ns=received,
                                source_time_ns=stamp.sec * 10**9 + stamp.nanosec or None,
                                width=grid_info.width, height=grid_info.height, resolution_m=grid_info.resolution,
                                origin_xyz_m=[p.x, p.y, p.z], origin_xyzw=[q.x, q.y, q.z, q.w])
                    snap["known_cells"] = _check_grid(snap, grid)
                except (ValueError, TypeError, OverflowError, RuntimeError) as exc:
                    reason = str(exc)
                    continue
                last = snap, grid
                start = received  # Later shards may overlap and contain a newer snapshot.
                break
    if last is None:
        raise ValueError(f"录制窗内没有有效占据栅格 ({identity['topic']})，{reason}")
    return last


def _map_server(snapshot, grid):
    """Convert bottom-up grid rows to top-down PGM, retaining exact cells separately."""
    w, h = snapshot["width"], snapshot["height"]
    x, y, z, wq = snapshot["origin_xyzw"]
    yaw = math.atan2(2 * (wq * z + x * y), 1 - 2 * (y * y + z * z))
    # As in Robonix save_map.py, use a cutoff between the PGM encodings
    # for free (254 -> 0.004) and unknown (205 -> 0.196). This is a pixel
    # decoding threshold, independent of the source grid quantization.
    params = dict(image="occupancy.pgm", mode="trinary", resolution=snapshot["resolution_m"],
                  origin=[*snapshot["origin_xyz_m"][:2], yaw], negate=0, occupied_thresh=0.65, free_thresh=0.1)
    colors = bytes(254 if v <= 25 else 0 if 65 <= v <= 100 else 205 for v in range(256))
    pixels = grid.translate(colors)
    pgm = f"P5\n{w} {h}\n255\n".encode() + b"".join(pixels[i:i+w] for i in range(len(grid)-w, -1, -w))
    return pgm, params


def finalize(session: Path, meta: dict) -> dict:
    """After rosbag2 and SLAM flush, return the map_snapshot for meta.yaml."""
    files = {name: _digest(session, name) for name in _GRAPH}
    snap, grid = _last_grid(session, meta)
    pgm, params = _map_server(snap, grid)
    for name, data in (("map/grid.bin", grid), ("map/occupancy.pgm", pgm),
                       ("map/occupancy.yaml", yaml.safe_dump(params, sort_keys=False).encode())):
        path = session / name
        if path.is_symlink():
            raise ValueError(f"地图输出路径为链接 {name}")
        path.write_bytes(data)
        files[name] = _digest(session, name)
    return dict(snap, files=files, map_export_version=2)


def verify(session: Path, meta: dict) -> None:
    """Check the snapshot against metadata and all five files, without a ROS environment."""
    snap = meta["map_snapshot"]
    for key, value in _identity(meta).items():
        if snap[key] != value:
            raise ValueError(f"map_snapshot 与会话不符 {key}")
    if (type(snap["receive_time_ns"]) is not int
            or not meta["capture_start_ns"] <= snap["receive_time_ns"] < meta["capture_end_ns"]):
        raise ValueError("地图快照超出录制时间窗")
    if snap["files"] != {name: _digest(session, name) for name in _FILES}:
        raise ValueError("地图存档大小或 SHA-256 不符")
    grid = (session / "map/grid.bin").read_bytes()
    if _check_grid(snap, grid) != snap["known_cells"]:
        raise ValueError("已知栅格数不符")
    pgm, params = _map_server(snap, grid)
    # Verify immutable legacy archives against their original metadata.
    # Version 1 YAML is for provenance only. Re-export before using it.
    version = snap.get("map_export_version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError("未知的地图导出版本")
    if version == 1:
        params["free_thresh"] = 0.25
    if (pgm != (session / "map/occupancy.pgm").read_bytes()
            or params != yaml.safe_load((session / "map/occupancy.yaml").read_text(encoding="utf-8"))):
        raise ValueError("地图 PGM 或 YAML 与原始占据栅格不符")


def copy_to(session: Path, output: Path, meta: dict) -> None:
    verify(session, meta)
    if session.resolve() == output.resolve():
        return
    (output / "map").mkdir(exist_ok=True)
    for name in _FILES:
        if (output / name).resolve() != output.resolve() / name:
            raise ValueError(f"地图输出路径为链接 {name}")
        shutil.copy2(session / name, output / name)


def pose_summary(session: Path, meta: dict) -> dict:
    """Validate the exported trajectory in map coordinates and bind its digest to the manifest."""
    digest = _digest(session, "map_pose.csv")
    previous, end = meta["capture_start_ns"], meta["capture_end_ns"]
    count = 0
    with (session / "map_pose.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            t = int(row["t"])
            if (row["session_id"] != meta["session_id"] or row["frame_id"] not in ("map", "/map")
                    or row["source_topic"] != meta["topics"]["map_pose"] or not previous <= t < end):
                raise ValueError("map_pose.csv 的会话、坐标系、话题或时间戳不符")
            _check_pose([float(row[k]) for k in "xyz"], [float(row["q" + k]) for k in "xyzw"])
            count += 1
            previous = t
    if not count or count != meta["streams"]["map_pose"]["count"]:
        raise ValueError("map_pose.csv 为空或记录数与录制窗口不符")
    return dict(digest, count=count)

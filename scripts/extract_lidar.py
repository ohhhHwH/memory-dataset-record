#!/usr/bin/env python3
"""Export independent point clouds and their receive-time index."""

import argparse
import csv
from itertools import chain, groupby
import math
from pathlib import Path
import struct
import sys

if __package__:
    from .mid360 import TIME_SOURCES, cartesian_points, parse_packet, read_archive
    from .session_metadata import GO2_PLATFORM, capture_contains, load_session_metadata, session_topic, stamp_ns
else:
    from mid360 import TIME_SOURCES, cartesian_points, parse_packet, read_archive
    from session_metadata import GO2_PLATFORM, capture_contains, load_session_metadata, session_topic, stamp_ns


PC2 = "sensor_msgs/msg/PointCloud2"
CUSTOM_MSG = "livox_ros_driver2/msg/CustomMsg"
FIELD_FORMATS = {1: "b", 2: "B", 3: "h", 4: "H", 5: "i", 6: "I", 7: "f", 8: "d"}
INDEX_COLUMNS = [
    "session_id", "sensor_id", "frame_index", "frame_id", "source", "file_path",
    "receive_start_ns", "receive_end_ns", "source_start_ns", "source_end_ns",
    "source_clock", "point_count", "packet_count",
]


def _cloud_points(cloud, fields):
    order = ">" if cloud.is_bigendian else "<"
    layouts = {
        field.name: (field.offset, struct.Struct(order + FIELD_FORMATS[field.datatype]))
        for field in cloud.fields if field.datatype in FIELD_FORMATS
    }
    if not all(axis in layouts for axis in ("x", "y", "z")):
        return []
    row_step = cloud.row_step or cloud.width * cloud.point_step
    if not cloud.point_step or row_step < cloud.width * cloud.point_step or len(cloud.data) < row_step * cloud.height:
        return []

    selected = [layouts.get(name) for name in fields]
    if any(field and field[0] + field[1].size > cloud.point_step for field in selected):
        return []

    points = []
    for row in range(cloud.height):
        for column in range(cloud.width):
            offset = row * row_step + column * cloud.point_step
            values = tuple(field[1].unpack_from(cloud.data, offset + field[0])[0] if field else 0
                           for field in selected)
            if all(math.isfinite(value) for value in values[:3]):
                points.append(values)
    return points


def _write_pcd(path: Path, points, count: int, *, mid360: bool) -> None:
    if mid360:
        fields, sizes, types = "x y z intensity tag", "4 4 4 4 1", "F F F F U"
        payload_format = struct.Struct("<ffffB")
    else:
        fields, sizes, types = "x y z intensity line timestamp", "4 4 4 4 1 8", "F F F F U F"
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
        f"FIELDS {fields}\nSIZE {sizes}\nTYPE {types}\n"
        f"COUNT {' '.join('1' for _ in fields.split())}\nWIDTH {count}\nHEIGHT 1\n"
        f"VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {count}\nDATA {'binary' if mid360 else 'ascii'}\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    try:
        with pending.open("wb") as stream:
            stream.write(header.encode("ascii"))
            if mid360:
                stream.writelines(payload_format.pack(x, y, z, intensity, int(tag))
                                  for x, y, z, intensity, tag in points)
            else:
                stream.writelines(
                    f"{x:.6f} {y:.6f} {z:.6f} {intensity:.6f} {int(line)} {timestamp:.9f}\n".encode("ascii")
                    for x, y, z, intensity, line, timestamp in points
                )
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _frame_row(session_id, sensor_id, index, frame_id, source, receive_start, receive_end,
               source_start, source_end, source_clock, point_count, packet_count=None):
    directory = "lidar_mid360" if sensor_id == "mid360" else "lidar"
    return {
        "session_id": session_id, "sensor_id": sensor_id, "frame_index": index,
        "frame_id": frame_id, "source": source, "file_path": f"{directory}/cloud_{index:06d}.pcd",
        "receive_start_ns": receive_start, "receive_end_ns": receive_end,
        "source_start_ns": source_start, "source_end_ns": source_end, "source_clock": source_clock,
        "point_count": point_count, "packet_count": packet_count,
    }


def extract_udp_points(path: Path, output: Path, metadata: dict, session_id: str, window_ns: int):
    """Return the index of PCDs grouped into fixed windows on Jetson receive time."""
    discarded = 0

    def valid_packets():
        nonlocal discarded
        for receive_ns, payload in read_archive(path):
            if not capture_contains(metadata, receive_ns):
                continue
            try:
                yield receive_ns, parse_packet(payload, "points")
            except ValueError:
                discarded += 1

    anchor_ns = metadata.get("capture_start_ns") or 0
    frame_id = metadata.get("sensor_configs", {}).get("mid360", {}).get("frame_id") or "mid360"
    rows = []
    groups = groupby(valid_packets(), key=lambda item: ((item[0] - anchor_ns) // window_ns, item[1].time_type))
    for (_, time_type), group in groups:
        records = list(group)
        packets = [packet for _, packet in records]
        count = sum(packet.sample_count for packet in packets)
        row = _frame_row(
            session_id, "mid360", len(rows), frame_id, "mid360_udp/points.bin",
            min(receive_ns for receive_ns, _ in records), max(receive_ns for receive_ns, _ in records) + 1,
            min(packet.timestamp_ns for packet in packets),
            max(packet.timestamp_ns + packet.interval_ns for packet in packets) + 1,
            TIME_SOURCES.get(time_type, f"livox_time_type_{time_type}"), count, len(packets),
        )
        points = chain.from_iterable(cartesian_points(packet) for packet in packets)
        _write_pcd(output / row["file_path"], points, count, mid360=True)
        rows.append(row)
    if discarded:
        print(f"MID-360 点云跳过 {discarded} 个无效包", file=sys.stderr)
    return rows


def _ros_frames(bag: Path, output: Path, metadata: dict, session_id: str, save_pcd: bool):
    from rclpy.serialization import deserialize_message
    from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
    from rosidl_runtime_py.utilities import get_message

    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(bag), storage_id="sqlite3"), ConverterOptions("cdr", "cdr"))
    topic_types = {item.name: item.type for item in reader.get_all_topics_and_types()}
    native = session_topic(metadata, "lidar", "/scanner/cloud")
    mid = session_topic(metadata, "mid360_lidar")
    native_sensor = "go2" if metadata.get("platform") == GO2_PLATFORM else "lidar"
    topic_sensors = {topic: sensor for topic, sensor in ((native, native_sensor), (mid, "mid360"))
                     if topic in topic_types}
    for topic, sensor in topic_sensors.items():
        allowed = (PC2, CUSTOM_MSG) if sensor == "mid360" else (PC2,)
        if topic_types[topic] not in allowed:
            raise ValueError(f"点云话题 {topic} 类型不支持: {topic_types[topic]}")
    if not topic_sensors:
        return []
    classes = {topic: get_message(topic_types[topic]) for topic in topic_sensors}
    index = {sensor: 0 for sensor in topic_sensors.values()}
    rows = []

    while reader.has_next():
        topic, data, receive_ns = reader.read_next()
        if topic not in topic_sensors or not capture_contains(metadata, receive_ns):
            continue
        sensor = topic_sensors[topic]
        cloud = deserialize_message(data, classes[topic])
        source_start = stamp_ns(cloud.header.stamp)
        source_end = source_start + 1 if source_start is not None else None
        source_clock = "ros_header"
        if topic_types[topic] == CUSTOM_MSG:
            points = [(point.x, point.y, point.z, point.reflectivity, point.tag) for point in cloud.points
                      if math.isfinite(point.x) and math.isfinite(point.y) and math.isfinite(point.z)]
            if cloud.timebase and cloud.points:
                source_start = cloud.timebase
                source_end = cloud.timebase + max(point.offset_time for point in cloud.points) + 1
                source_clock = "livox_driver_timebase"
        else:
            fields = {field.name for field in cloud.fields}
            if sensor == "mid360":
                intensity = "intensity" if "intensity" in fields else "reflectivity"
                points = _cloud_points(cloud, ("x", "y", "z", intensity, "tag"))
            else:
                line = "line" if "line" in fields else "ring"
                time_field = "timestamp" if "timestamp" in fields else "time"
                points = _cloud_points(cloud, ("x", "y", "z", "intensity", line, time_field))
        if not points:
            continue

        row = _frame_row(session_id, sensor, index[sensor], cloud.header.frame_id, topic, receive_ns, receive_ns + 1,
                         source_start, source_end, source_clock, len(points))
        if save_pcd:
            _write_pcd(output / row["file_path"], points, len(points), mid360=(sensor == "mid360"))
        index[sensor] += 1
        rows.append(row)

    return rows


def extract_lidar(bag_dir: str, output_dir: str, save_pcd: bool = True, mid360_window_ms: int = 100) -> int:
    bag, output = Path(bag_dir), Path(output_dir)
    metadata = load_session_metadata(bag)
    session_id = metadata.get("session_id") if metadata.get("schema_version") else bag.name
    rows = _ros_frames(bag, output, metadata, session_id, save_pcd)
    native_count = sum(row["sensor_id"] != "mid360" for row in rows)
    if not save_pcd:
        return native_count

    udp_path = bag / "mid360_udp/points.bin"
    mid_expected = metadata.get("mid360_required") or session_topic(metadata, "mid360_lidar") or udp_path.is_file()
    if udp_path.is_file() and not any(row["sensor_id"] == "mid360" for row in rows):
        rows.extend(extract_udp_points(udp_path, output, metadata, session_id, mid360_window_ms * 1_000_000))
    mid_count = sum(row["sensor_id"] == "mid360" for row in rows)
    output.mkdir(parents=True, exist_ok=True)
    pending = output / ".lidar_index.csv.tmp"
    with pending.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["receive_start_ns"]))
    pending.replace(output / "lidar_index.csv")

    print(f"主雷达 {native_count} 帧，MID-360 {mid_count} 帧 → {output / 'lidar_index.csv'}")
    if metadata.get("platform") == GO2_PLATFORM and not native_count:
        raise ValueError("GO2 自带雷达没有可读取的点云")
    if mid_expected and not mid_count:
        raise ValueError("MID-360 没有可读取的点云")
    return native_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag_dir", nargs="?", default="raw/session_001")
    parser.add_argument("output_dir", nargs="?", default="datasets/session_001")
    parser.add_argument("--mid360-window-ms", type=int, default=100)
    args = parser.parse_args()
    if args.mid360_window_ms <= 0:
        parser.error("--mid360-window-ms 必须是正整数")
    try:
        extract_lidar(args.bag_dir, args.output_dir, mid360_window_ms=args.mid360_window_ms)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"点云提取失败: {exc}", file=sys.stderr)
        sys.exit(1)

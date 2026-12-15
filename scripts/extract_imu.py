#!/usr/bin/env python3
"""Export ROS and MID-360 IMU samples in SI units."""

import csv
import math
from pathlib import Path
import sys

if __package__:
    from .mid360 import IMU_FORMAT, TIME_SOURCES, parse_packet, read_archive
    from .session_metadata import capture_contains, load_session_metadata, session_topic, stamp_ns
else:
    from mid360 import IMU_FORMAT, TIME_SOURCES, parse_packet, read_archive
    from session_metadata import capture_contains, load_session_metadata, session_topic, stamp_ns


FIELDS = ("session_id", "sensor_id", "source", "frame_id", "receive_time_ns", "source_time_ns",
          "source_clock", "angular_velocity_x", "angular_velocity_y", "angular_velocity_z",
          "linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z")


def _ros_samples(bag: Path, metadata: dict):
    from rclpy.serialization import deserialize_message
    from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions
    from sensor_msgs.msg import Imu

    topics = {topic: sensor for role, sensor in (("imu", "go2"), ("mid360_imu", "mid360"))
              if (topic := session_topic(metadata, role))}
    if not topics:
        return
    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(bag), storage_id="sqlite3"), ConverterOptions("cdr", "cdr"))
    reader.set_filter(StorageFilter(topics=list(topics.keys())))
    while reader.has_next():
        topic, payload, receive_ns = reader.read_next()
        if not capture_contains(metadata, receive_ns):
            continue
        msg = deserialize_message(payload, Imu)
        angular, linear = msg.angular_velocity, msg.linear_acceleration
        yield (topics[topic], topic, msg.header.frame_id, receive_ns, stamp_ns(msg.header.stamp),
               "ros_header", angular.x, angular.y, angular.z, linear.x, linear.y, linear.z)


def _udp_samples(path: Path, metadata: dict):
    frame_id = metadata.get("sensor_configs", {}).get("mid360", {}).get("frame_id") or "mid360"
    for receive_ns, payload in read_archive(path):
        if not capture_contains(metadata, receive_ns):
            continue
        try:
            packet = parse_packet(payload, "imu")
        except ValueError:
            continue
        gx, gy, gz, ax, ay, az = IMU_FORMAT.unpack(packet.samples)
        yield ("mid360", "mid360_udp/imu.bin", frame_id, receive_ns, packet.timestamp_ns,
               TIME_SOURCES.get(packet.time_type, f"livox_time_type_{packet.time_type}"),
               gx, gy, gz, ax * 9.80665, ay * 9.80665, az * 9.80665)


def extract_imu(bag: Path, output: Path) -> dict:
    metadata = load_session_metadata(bag)
    session_id = metadata.get("session_id") if metadata.get("schema_version") else bag.name
    counts = {"go2": 0, "mid360": 0}
    path = bag / "mid360_udp/imu.bin"
    sources = [_ros_samples(bag, metadata)]
    if path.is_file() and not session_topic(metadata, "mid360_imu"):
        sources.append(_udp_samples(path, metadata))
    output.mkdir(parents=True, exist_ok=True)
    pending = output / ".imu.csv.tmp"
    with pending.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for source in sources:
            for row in source:
                if all(math.isfinite(value) for value in row[-6:]):
                    writer.writerow((session_id, *row))
                    counts[row[0]] += 1
    pending.replace(output / "imu.csv")
    print(f"IMU 自带 {counts['go2']} 条，MID-360 {counts['mid360']} 条 → {output / 'imu.csv'}")
    for sensor, expected in (
        ("go2", session_topic(metadata, "imu")),
        ("mid360", metadata.get("mid360_required") or session_topic(metadata, "mid360_imu") or path.is_file()),
    ):
        if expected and not counts[sensor]:
            raise ValueError(f"{sensor} 没有可读取的 IMU 样本")
    return counts


if __name__ == "__main__":
    try:
        extract_imu(Path(sys.argv[1]), Path(sys.argv[2]))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"IMU 提取失败: {exc}", file=sys.stderr)
        sys.exit(1)

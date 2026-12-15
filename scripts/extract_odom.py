#!/usr/bin/env python3
"""
从 rosbag2 中提取 /odom 话题的速度数据，输出 CSV 文件。

输出列（附录 G 规范）：
  t, v_linear_x, v_linear_y, v_angular_z
"""

import csv
import os
from pathlib import Path
import sys

from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from rclpy.serialization import deserialize_message
from nav_msgs.msg import Odometry

if __package__:
    from .session_metadata import GO2_PLATFORM, capture_contains, load_session_metadata, session_topic, stamp_ns
else:
    from session_metadata import GO2_PLATFORM, capture_contains, load_session_metadata, session_topic, stamp_ns


def extract_odometry(bag_dir: str, output_csv: str) -> int:
    """提取里程计速度到 CSV。"""
    storage_opts = StorageOptions(uri=bag_dir, storage_id="sqlite3")
    converter_opts = ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )

    reader = SequentialReader()
    reader.open(storage_opts, converter_opts)

    metadata = load_session_metadata(bag_dir)
    is_go2 = metadata.get("platform") == GO2_PLATFORM
    session_id = metadata.get("session_id") if metadata.get("schema_version") else Path(bag_dir).name
    odom_topic = session_topic(metadata, "odom", "/odom")
    topic_names = {t.name for t in reader.get_all_topics_and_types()}
    if odom_topic not in topic_names:
        print(f"未找到里程计话题 {odom_topic}，跳过", file=sys.stderr)
        return 0

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    count = 0

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        fields = ["t", "v_linear_x", "v_linear_y", "v_angular_z"]
        if is_go2:
            fields.extend(("session_id", "pose_id", "frame_id", "child_frame_id", "source_time_ns", "source_clock",
                           "x", "y", "z", "qx", "qy", "qz", "qw"))
        writer.writerow(fields)

        while reader.has_next():
            topic_name, msg_data, timestamp = reader.read_next()
            if topic_name != odom_topic or not capture_contains(metadata, timestamp):
                continue

            odom: Odometry = deserialize_message(msg_data, Odometry)

            row = [
                timestamp,
                odom.twist.twist.linear.x,
                odom.twist.twist.linear.y,
                odom.twist.twist.angular.z,
            ]
            if is_go2:
                position, orientation = odom.pose.pose.position, odom.pose.pose.orientation
                row.extend((session_id, f"odom:{count}", odom.header.frame_id, odom.child_frame_id,
                            stamp_ns(odom.header.stamp), "ros_header", position.x, position.y, position.z,
                            orientation.x, orientation.y, orientation.z, orientation.w))
            writer.writerow(row)
            count += 1

            if count % 5000 == 0:
                print(f"  已提取 {count} 条里程计数据...")

    print(f"✓ 里程计数据: {count} 条 → {output_csv}")
    return count


if __name__ == "__main__":
    bag_dir = sys.argv[1] if len(sys.argv) > 1 else "raw/session_001"
    output = sys.argv[2] if len(sys.argv) > 2 else "datasets/session_001/odometry.csv"
    count = extract_odometry(bag_dir, output)
    if not count and load_session_metadata(bag_dir).get("platform") == GO2_PLATFORM:
        print("GO2 录制时间窗内没有里程计", file=sys.stderr)
        sys.exit(1)

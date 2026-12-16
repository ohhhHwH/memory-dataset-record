#!/usr/bin/env python3
"""
从 rosbag2 中提取 /tf 和 /tf_static 话题数据。

输出:
  - output/tf_trajectory.csv  (每个 transform 一行)
  - output/base_link_pose.csv  (仅提取 base_link 在 odom/map 下的位姿，即机器狗轨迹)
"""

import csv
from contextlib import ExitStack
import math
import os
import sys

from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions, StorageFilter
from rclpy.serialization import deserialize_message
from nav_msgs.msg import Odometry
from tf2_msgs.msg import TFMessage

if __package__:
    from .session_metadata import GO2_PLATFORM, capture_contains, load_session_metadata, session_topic, stamp_ns
else:
    from session_metadata import GO2_PLATFORM, capture_contains, load_session_metadata, session_topic, stamp_ns


def _quat_to_euler(rx: float, ry: float, rz: float, rw: float) -> tuple[float, float, float]:
    """Convert quaternion to roll, pitch, yaw (intrinsic ZYX / Tait-Bryan)."""
    # roll (x-axis rotation)
    sinr_cosp = 2.0 * (rw * rx + ry * rz)
    cosr_cosp = 1.0 - 2.0 * (rx * rx + ry * ry)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    # pitch (y-axis rotation)
    sinp = 2.0 * (rw * ry - rz * rx)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    # yaw (z-axis rotation)
    siny_cosp = 2.0 * (rw * rz + rx * ry)
    cosy_cosp = 1.0 - 2.0 * (ry * ry + rz * rz)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


def extract_tf(bag_dir: str, output_dir: str) -> dict:
    """
    提取所有 TF 变换数据。

    Returns:
        {"/tf": count, "/tf_static": count}
    """
    storage_opts = StorageOptions(uri=bag_dir, storage_id="sqlite3")
    converter_opts = ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )

    reader = SequentialReader()
    reader.open(storage_opts, converter_opts)

    os.makedirs(output_dir, exist_ok=True)

    tf_csv = os.path.join(output_dir, "tf_trajectory.csv")
    trajectory_csv = os.path.join(output_dir, "base_link_pose.csv")

    metadata = load_session_metadata(bag_dir)
    is_go2 = metadata.get("platform") == GO2_PLATFORM
    tf_topic = session_topic(metadata, "tf") or "/tf"
    static_topic = session_topic(metadata, "tf_static") or "/tf_static"
    map_topic = session_topic(metadata, "map_pose")
    map_count = 0
    counts = {tf_topic: 0, static_topic: 0}
    pose_count = 0

    with ExitStack() as stack:
        f_all = stack.enter_context(open(tf_csv, "w", newline=""))
        f_traj = stack.enter_context(open(trajectory_csv, "w", newline=""))
        map_writer = None
        if map_topic:
            from rosidl_runtime_py.utilities import get_message

            source_type = next((topic.type for topic in reader.get_all_topics_and_types() if topic.name == map_topic), None)
            if source_type is None:
                raise ValueError(f"原包未收录地图位姿: {map_topic}")
            map_class = get_message(source_type)
            map_file = stack.enter_context(open(os.path.join(output_dir, "map_pose.csv"), "w", newline=""))
            map_writer = csv.writer(map_file)
            map_writer.writerow(["session_id", "pose_id", "t", "source_time_ns", "source_clock", "frame_id",
                                 "source_topic", "x", "y", "z", "qx", "qy", "qz", "qw"])

        writer_all = csv.writer(f_all)
        writer_all.writerow([
            "t",
            "parent_frame", "child_frame",
            "tx", "ty", "tz", "qx", "qy", "qz", "qw",
        ])

        writer_traj = csv.writer(f_traj)
        writer_traj.writerow(["t", "x", "y", "z", "roll", "pitch", "yaw"])

        while reader.has_next():
            topic_name, msg_data, timestamp = reader.read_next()
            if topic_name != static_topic and not capture_contains(metadata, timestamp):
                continue
            if map_writer and topic_name == map_topic:
                message = deserialize_message(msg_data, map_class)
                if message.header.frame_id.lstrip("/") != "map":
                    continue
                pose = getattr(message.pose, "pose", message.pose)
                p, q = pose.position, pose.orientation
                map_writer.writerow([metadata.get("session_id"), f"map:{map_count}", timestamp,
                                     stamp_ns(message.header.stamp), "ros_header", message.header.frame_id,
                                     map_topic, p.x, p.y, p.z, q.x, q.y, q.z, q.w])
                map_count += 1
                continue
            if topic_name not in counts:
                continue

            tf_msg: TFMessage = deserialize_message(msg_data, TFMessage)

            for transform in tf_msg.transforms:
                writer_all.writerow([
                    timestamp,
                    transform.header.frame_id, transform.child_frame_id,
                    transform.transform.translation.x,
                    transform.transform.translation.y,
                    transform.transform.translation.z,
                    transform.transform.rotation.x,
                    transform.transform.rotation.y,
                    transform.transform.rotation.z,
                    transform.transform.rotation.w,
                ])

                # 提取 base_link 轨迹（欧拉角格式）
                odom_pose = topic_name == tf_topic and (
                    not metadata.get("schema_version") or transform.header.frame_id.lstrip("/") == "odom"
                )
                if transform.child_frame_id == "base_link" and (not is_go2 or odom_pose):
                    roll, pitch, yaw = _quat_to_euler(
                        transform.transform.rotation.x,
                        transform.transform.rotation.y,
                        transform.transform.rotation.z,
                        transform.transform.rotation.w,
                    )
                    writer_traj.writerow([
                        timestamp,
                        transform.transform.translation.x,
                        transform.transform.translation.y,
                        transform.transform.translation.z,
                        roll, pitch, yaw,
                    ])
                    pose_count += 1

            counts[topic_name] += 1

            total = sum(counts.values())
            if total % 5000 == 0:
                print(f"  已处理 {total} 条 TF 消息...")

        # GO2 原生 DDS 有 Odometry，但未必发布 ROS TF。
        odom_topic = session_topic(metadata, "odom")
        if is_go2 and pose_count == 0 and odom_topic:
            odom_reader = SequentialReader()
            odom_reader.open(storage_opts, converter_opts)
            odom_reader.set_filter(StorageFilter(topics=[odom_topic]))
            while odom_reader.has_next():
                _, data, timestamp = odom_reader.read_next()
                if not capture_contains(metadata, timestamp):
                    continue
                pose = deserialize_message(data, Odometry).pose.pose
                q = pose.orientation
                p = pose.position
                writer_traj.writerow([timestamp, p.x, p.y, p.z, *_quat_to_euler(q.x, q.y, q.z, q.w)])
                pose_count += 1
            print(f"位姿来源: {odom_topic} ({pose_count} 条)")

    print(f"✓ TF 全部变换: {sum(counts.values())} 条 → {tf_csv}")
    print(f"  base_link 轨迹: → {trajectory_csv}")
    if map_topic and not map_count:
        raise ValueError("时间窗内没有坐标系为 map 的定位样本")
    return counts


if __name__ == "__main__":
    bag_dir = sys.argv[1] if len(sys.argv) > 1 else "raw/session_001"
    output = sys.argv[2] if len(sys.argv) > 2 else "datasets/session_001"
    extract_tf(bag_dir, output)

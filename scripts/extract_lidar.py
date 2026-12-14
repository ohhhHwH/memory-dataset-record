#!/usr/bin/env python3
"""
从 rosbag2 中提取 /scanner/cloud (PointCloud2) 话题数据。

输出:
  - PCD 文件 (每帧一个)  → output/lidar/cloud_000000.pcd
"""

import os
import struct
import sys

from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import PointCloud2

if __package__:
    from .session_metadata import load_session_metadata, session_topic
else:
    from session_metadata import load_session_metadata, session_topic

FIELD_FORMATS = {1: "b", 2: "B", 3: "h", 4: "H", 5: "i", 6: "I", 7: "f", 8: "d"}


def extract_lidar(bag_dir: str, output_dir: str, save_pcd: bool = True) -> int:
    """
    提取 LiDAR 点云数据。

    Args:
        bag_dir: rosbag2 目录路径
        output_dir: 输出目录
        save_pcd: 是否保存 PCD 文件

    Returns:
        提取的点云帧数
    """
    storage_opts = StorageOptions(uri=bag_dir, storage_id="sqlite3")
    converter_opts = ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )

    reader = SequentialReader()
    reader.open(storage_opts, converter_opts)

    # 检查话题是否存在
    lidar_topic = session_topic(load_session_metadata(bag_dir), "lidar", "/scanner/cloud")
    topic_names = {t.name for t in reader.get_all_topics_and_types()}
    if lidar_topic not in topic_names:
        print(f"  ⚠ 未找到点云话题 {lidar_topic}，跳过")
        return 0

    lidar_dir = os.path.join(output_dir, "lidar")
    os.makedirs(lidar_dir, exist_ok=True)

    count = 0
    total_points = 0

    while reader.has_next():
        topic_name, msg_data, timestamp = reader.read_next()
        if topic_name != lidar_topic:
            continue

        cloud: PointCloud2 = deserialize_message(msg_data, PointCloud2)

        # 查找各字段的偏移量和类型
        field_offsets = {f.name: (f.offset, f.datatype) for f in cloud.fields}
        byte_order = ">" if cloud.is_bigendian else "<"
        line_field = "line" if "line" in field_offsets else "ring"
        time_field = "timestamp" if "timestamp" in field_offsets else "time"

        def _read_field(offset, name):
            if name not in field_offsets:
                return 0.0
            off, dtype = field_offsets[name]
            return struct.unpack_from(byte_order + FIELD_FORMATS[dtype], cloud.data, offset + off)[0]

        points = []
        fields = ("x", "y", "z", "intensity", line_field, time_field)
        row_step = cloud.row_step or cloud.width * cloud.point_step
        for row in range(cloud.height):
            for column in range(cloud.width):
                offset = row * row_step + column * cloud.point_step
                points.append(tuple(_read_field(offset, field) for field in fields))

        total_points += len(points)

        if save_pcd:
            pcd_path = os.path.join(lidar_dir, f"cloud_{count:06d}.pcd")
            _write_pcd(pcd_path, points)

        count += 1
        if count % 100 == 0:
            print(f"  已提取 {count} 帧点云 ({total_points} 点)...")

    print(f"✓ 点云数据: {count} 帧, {total_points} 点 → {lidar_dir}/")
    return count


def _write_pcd(filepath: str, points: list) -> None:
    """写 ASCII PCD 文件（完整7字段）。"""
    with open(filepath, "w") as f:
        f.write("# .PCD v0.7 - Point Cloud Data file format\n")
        f.write("VERSION 0.7\n")
        f.write("FIELDS x y z intensity line timestamp\n")
        f.write("SIZE 4 4 4 4 1 8\n")
        f.write("TYPE F F F F U F\n")
        f.write("COUNT 1 1 1 1 1 1\n")
        f.write(f"WIDTH {len(points)}\n")
        f.write("HEIGHT 1\n")
        f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
        f.write(f"POINTS {len(points)}\n")
        f.write("DATA ascii\n")
        for x, y, z, intensity, line, pt_ts in points:
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {intensity:.6f} {int(line)} {pt_ts:.9f}\n")


if __name__ == "__main__":
    bag_dir = sys.argv[1] if len(sys.argv) > 1 else "raw/session_001"
    output = sys.argv[2] if len(sys.argv) > 2 else "datasets/session_001"
    extract_lidar(bag_dir, output)

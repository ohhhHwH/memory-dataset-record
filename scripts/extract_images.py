#!/usr/bin/env python3
"""
从 rosbag2 中提取原始图像或压缩图像，保存为 PNG 文件。

每帧的图像索引和时间戳记录在 images_index.csv 中。

输出:
  output/images/frame_000000.png
  output/images/frame_000001.png
  ...
  output/images_index.csv
"""

import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage, Image

if __package__:
    from .session_metadata import GO2_PLATFORM, capture_contains, load_session_metadata, session_topic, stamp_ns
else:
    from session_metadata import GO2_PLATFORM, capture_contains, load_session_metadata, session_topic, stamp_ns


def image_to_ndarray(msg: Image) -> np.ndarray:
    """
    将 sensor_msgs/Image 转为 numpy 数组 (H, W, C) uint8。

    支持: rgb8, bgr8, bgra8, mono8, mono16
    """
    dtype_map = {
        "mono8": (np.uint8, 1),
        "8UC1": (np.uint8, 1),
        "mono16": (np.uint16, 1),
        "16UC1": (np.uint16, 1),
        "bgr8": (np.uint8, 3),
        "8UC3": (np.uint8, 3),
        "rgb8": (np.uint8, 3),
        "bgra8": (np.uint8, 4),
        "8UC4": (np.uint8, 4),
        "rgba8": (np.uint8, 4),
    }
    dtype, channels = dtype_map.get(msg.encoding, (np.uint8, 3))
    pixel_bytes = np.dtype(dtype).itemsize * channels
    row_step = msg.step or msg.width * pixel_bytes
    arr = np.ndarray((msg.height, msg.width, channels), dtype=dtype, buffer=msg.data,
                     strides=(row_step, pixel_bytes, np.dtype(dtype).itemsize))
    return arr


def extract_images(bag_dir: str, output_dir: str) -> int:
    """
    提取相机图像到 PNG 文件。

    Returns:
        提取的图像数量
    """
    storage_opts = StorageOptions(uri=bag_dir, storage_id="sqlite3")
    converter_opts = ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )

    reader = SequentialReader()
    reader.open(storage_opts, converter_opts)
    metadata = load_session_metadata(bag_dir)
    rgb_topic = session_topic(metadata, "rgb", "/camera/color/image_raw")
    compressed = any(t.name == rgb_topic and t.type == "sensor_msgs/msg/CompressedImage"
                     for t in reader.get_all_topics_and_types())
    is_go2 = metadata.get("platform") == GO2_PLATFORM
    camera_pose = [""] * 7 if is_go2 else [0.0] * 6 + [1.0]
    fields = ["frame_id", "ts", "file_path", "cam_x", "cam_y", "cam_z", "cam_qx", "cam_qy", "cam_qz", "cam_qw"]
    if is_go2:
        fields.extend(("session_id", "stream_id", "ros_frame_id", "source_time_ns", "source_clock"))

    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    index_path = os.path.join(output_dir, "images_index.csv")
    count = 0

    with open(index_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)

        while reader.has_next():
            topic_name, msg_data, timestamp = reader.read_next()
            if topic_name != rgb_topic or not capture_contains(metadata, timestamp):
                continue

            img_msg = deserialize_message(msg_data, CompressedImage if compressed else Image)
            if not img_msg.data or (not compressed and not (img_msg.width and img_msg.height)):
                continue

            filename = f"frame_{count:06d}.png"
            filepath = os.path.join(images_dir, filename)

            if compressed:
                png = cv2.imdecode(np.frombuffer(img_msg.data, np.uint8), cv2.IMREAD_COLOR)
                if png is None:
                    raise ValueError(f"压缩图像解码失败: {timestamp}")
            else:
                png = image_to_ndarray(img_msg)
                if img_msg.encoding == "rgb8":
                    png = cv2.cvtColor(png, cv2.COLOR_RGB2BGR)
                elif img_msg.encoding == "rgba8":
                    png = cv2.cvtColor(png, cv2.COLOR_RGBA2BGRA)
            if not cv2.imwrite(filepath, png):
                raise OSError(f"图像保存失败: {filepath}")

            row = [count, timestamp, f"images/{filename}", *camera_pose]
            if is_go2:
                session_id = metadata.get("session_id") if metadata.get("schema_version") else Path(bag_dir).name
                row.extend((session_id, "rgb", img_msg.header.frame_id, stamp_ns(img_msg.header.stamp), "ros_header"))
            writer.writerow(row)
            count += 1

            if count % 200 == 0:
                print(f"  已提取 {count} 帧图像...")

    print(f"✓ 图像数据: {count} 帧 → {images_dir}/")
    print(f"  索引文件: {index_path}")
    return count


if __name__ == "__main__":
    bag_dir = sys.argv[1] if len(sys.argv) > 1 else "raw/session_001"
    output = sys.argv[2] if len(sys.argv) > 2 else "datasets/session_001"
    count = extract_images(bag_dir, output)
    if not count and load_session_metadata(bag_dir).get("platform") == GO2_PLATFORM:
        print("GO2 录制时间窗内没有有效 RGB 帧", file=sys.stderr)
        sys.exit(1)

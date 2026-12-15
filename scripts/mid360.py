"""Read the recorder's MID-360 archive and the Livox Ethernet payload."""

from pathlib import Path
import struct
from typing import NamedTuple


RECORD_HEADER = struct.Struct("<QI")
PACKET_HEADER = struct.Struct("<BHHHHBBB12xIQ")
POINT_FORMATS = {1: (struct.Struct("<iiiBB"), 0.001), 2: (struct.Struct("<hhhBB"), 0.01)}
IMU_FORMAT = struct.Struct("<6f")
TIME_SOURCES = {0: "device_uptime", 1: "ptp", 2: "gps"}


class Packet(NamedTuple):
    timestamp_ns: int
    interval_ns: int
    time_type: int
    data_type: int
    sample_count: int
    samples: memoryview


def parse_packet(payload: bytes, channel: str) -> Packet:
    if len(payload) < PACKET_HEADER.size:
        raise ValueError("MID-360 包头不完整")
    _, length, interval, count, _, _, data_type, time_type, _, timestamp = PACKET_HEADER.unpack_from(payload)
    if length != len(payload):
        raise ValueError("MID-360 包长度不匹配")
    samples = memoryview(payload)[PACKET_HEADER.size:]
    if channel == "imu" and data_type == 0:
        # IMU 数据报载有一个六轴样本，点云计数字段不参与解码。
        count, sample_size = 1, IMU_FORMAT.size
    elif channel == "points" and data_type in POINT_FORMATS:
        sample_size = POINT_FORMATS[data_type][0].size
    else:
        raise ValueError(f"MID-360 {channel} 不支持的数据类型 {data_type}")
    if not count or len(samples) != count * sample_size:
        raise ValueError("MID-360 样本数与负载长度不匹配")
    return Packet(timestamp, interval * 100, time_type, data_type, count, samples)


def read_archive(path: Path):
    with path.open("rb") as stream:
        while header := stream.read(RECORD_HEADER.size):
            if len(header) != RECORD_HEADER.size:
                raise ValueError(f"{path} 的记录头被截断")
            receive_ns, size = RECORD_HEADER.unpack(header)
            if size > 65535:
                raise ValueError(f"{path} 有非法 UDP 负载长度 {size}")
            payload = stream.read(size)
            if len(payload) != size:
                raise ValueError(f"{path} 的 UDP 负载被截断")
            yield receive_ns, payload


def cartesian_points(packet: Packet):
    sample_format, scale = POINT_FORMATS[packet.data_type]
    for x, y, z, reflectivity, tag in sample_format.iter_unpack(packet.samples):
        yield x * scale, y * scale, z * scale, reflectivity, tag

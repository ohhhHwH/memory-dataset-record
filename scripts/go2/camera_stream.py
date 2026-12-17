"""Forward the onboard camera's original JPEG to a private recording topic."""
import array
import signal
import socket
import struct
import sys
import time
from pathlib import Path


def packets(buffer):
    """Consume complete camera_ipc_protocol.hpp v2 records, retaining a partial tail."""
    while len(buffer) >= 104:
        magic, version, size, captured, stamp, length, flags, w, h = struct.unpack_from(
            "<4sHH8xQQIIHH", buffer)
        if (magic != b"G2C2" or version != 2 or size != 104 or length > 4*1024*1024
                or flags not in (0, 1) or bool(flags) == bool(length)):
            raise RuntimeError("前摄 IPC 协议异常")
        if len(buffer) < size+length:
            break
        jpeg = buffer[size:size+length]
        del buffer[:size+length]
        if not flags:
            yield captured, stamp, w, h, jpeg


def bridge(node, peer):
    import cv2
    import numpy as np
    from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, CompressedImage

    cv2.setNumThreads(1)
    images = node.create_publisher(CompressedImage, "image_raw/compressed", qos_profile_sensor_data)
    info = node.create_publisher(CameraInfo, "camera_info",
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    buf = bytearray()
    last = 0
    last_good = time.monotonic()
    while block := peer.recv(512*1024):
        buf.extend(block)
        for captured, stamp, w, h, jpeg in packets(buf):
            if (stamp <= last or not 0 <= time.monotonic_ns()-stamp < 1_000_000_000
                    or not captured or not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9")):
                continue
            last = stamp
            # Reject malformed packets before recording. Keep the original bytes
            # and acquisition time, including for the controller's freshness test.
            decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
            if decoded is None or decoded.shape != ((h+3)//4, (w+3)//4):
                continue
            msg = CompressedImage()
            msg.header.frame_id = "front_camera"
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(captured, 10**9)
            msg.format = "bgr8; jpeg compressed bgr8"
            msg.data = array.array("B", jpeg)
            # Same uncalibrated camera as the default GO2 bridge. Do not
            # fabricate focal lengths or transfer intrinsics from another robot.
            meta = CameraInfo(header=msg.header, width=w, height=h, distortion_model="plumb_bob")
            meta.d = [0.]*5
            meta.r = np.eye(3).ravel()
            images.publish(msg)
            info.publish(meta)
            last_good = time.monotonic()
        # VideoClient may keep delivering IPC error records without a JPEG.
        # Exit so the recorder can reopen its own camera and bridge.
        if time.monotonic() - last_good > 3.:
            raise TimeoutError("前摄 IPC 连续 3 秒没有有效图像")


def main(path, namespace):
    import rclpy
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    node = rclpy.create_node("go2_record_camera", namespace=namespace, start_parameter_services=False)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            deadline = time.monotonic()+5
            while not Path(path).exists() and time.monotonic() < deadline:
                time.sleep(.02)
            peer.settimeout(3)
            peer.connect(path)
            bridge(node, peer)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main(*sys.argv[1:])

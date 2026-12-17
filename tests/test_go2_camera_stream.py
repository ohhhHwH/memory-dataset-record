"""Onboard front-camera transport and source timestamps. No robot required."""
from importlib.util import find_spec
import struct
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from scripts.go2.camera_stream import bridge, packets
from scripts.go2.control.camera import FrontCamera


def packet(data, *, stamp=123, captured=456, width=1920):
    header = struct.pack("<4sHHQQQIIHH60x", b"G2C2", 2, 104, 5, captured, stamp,
                         len(data), int(not data), width, 1080)
    return header + data


class FrontStream(unittest.TestCase):
    def test_split_frame_and_error_record_do_not_mix_timestamps(self):
        remaining = packet(b"next", stamp=300)
        buf = bytearray(packet(b"") + packet(b"good") + remaining[:-2])
        self.assertEqual(list(packets(buf)), [(456, 123, 1920, 1080, b"good")])
        self.assertEqual(buf, remaining[:-2])
        buf.extend(remaining[-2:])
        self.assertEqual(list(packets(buf))[0][-1], b"next")
        self.assertFalse(buf)

    def test_bad_ipc_header_and_oversize_are_rejected_before_reading_payload(self):
        for offset, value in ((0, 0), (4, 1), (6, 64), (32, 4194305), (36, 1)):
            buf = bytearray(packet(b"x"))
            struct.pack_into("<I", buf, offset, value)
            with self.assertRaises(RuntimeError):
                list(packets(buf))

    @unittest.skipUnless(find_spec("cv2") and find_spec("rclpy"), "requires OpenCV and ROS")
    def test_original_jpeg_reaches_bag_and_preview_without_renewing_stale_samples(self):
        import cv2
        import numpy as np

        jpeg = cv2.imencode(".jpg", np.full((1080, 1920, 3), 121, np.uint8))[1].tobytes()
        now = 10**10
        good = packet(jpeg, stamp=now-20, captured=now-50)
        data = iter([packet(b""), packet(jpeg, stamp=now-10**9),
                     packet(jpeg, stamp=now-25, width=640), good[:140], good[140:], good, b""])
        sinks = {}

        def publisher(kind, topic, qos):
            sinks[topic] = []
            return NS(publish=sinks[topic].append)

        camera = FrontCamera()
        with patch("time.monotonic_ns", return_value=now), patch("time.time_ns", return_value=now):
            bridge(NS(create_publisher=publisher), NS(recv=lambda size: next(data)))
            msg, = sinks["image_raw/compressed"]
            info, = sinks["camera_info"]
            self.assertEqual(bytes(msg.data), jpeg)
            self.assertEqual(info.header, msg.header)
            self.assertEqual((info.width, info.height), (1920, 1080))
            camera.receive_compressed(msg)
            camera.receive_compressed(msg)
            self.assertEqual(len(camera.frames), 1)
            self.assertEqual(camera.frames[-1][0], now-50)
            self.assertEqual(camera.frames[-1][1].shape, (270, 480))
            camera.fresh()
        with patch("time.monotonic_ns", return_value=now+10**9), patch("time.time_ns", return_value=now+10**9):
            msg.header.stamp.nanosec += 1
            camera.receive_compressed(msg)
            with self.assertRaisesRegex(RuntimeError, "前摄画面已中断"):
                camera.fresh()

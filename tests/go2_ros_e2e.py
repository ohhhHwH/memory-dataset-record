"""Loopback GO2 integration fixture. Run with tests/run_go2_ros.sh."""
import csv
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import struct
import subprocess
import time

import cv2
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header
import yaml


RECORDER = ["./bin/record_session.sh", "--platform", "go2", "--interface", "lo",
            "--mid360-ip", "127.0.0.1", "--map", "synthetic", "--no-scene-snapshot"]
MOTION = ["--duration", "3", "--wait-for-motion", "--motion-preroll", "1"]
ROUND_TRIP = ["--duration", "3", "--wait-for-motion", "--motion-preroll", "0.44"]
OUTPUT = Path("datasets/synthetic")


class Sensors(Node):
    """50 Hz odometry and IMUs, 10 Hz cameras and clouds. No motion publisher."""

    def __init__(self, transport):
        super().__init__("go2_test_sensors")
        self.walk_start = None
        self.round_trip = False
        self.tick = 0
        self.odom = self.create_publisher(Odometry, "/utlidar/robot_odom", 10)
        self.imu = self.create_publisher(Imu, "/utlidar/imu", 10)
        self.cloud = self.create_publisher(PointCloud2, "/utlidar/cloud", 10)
        self.rgb = self.create_publisher(Image, "/camera/color/image_raw", 10)
        self.info = self.create_publisher(CameraInfo, "/camera/color/camera_info", 10)
        self.udp = {}
        if transport == "ros":
            self.mid_cloud = self.create_publisher(PointCloud2, "/livox/lidar", 10)
            self.mid_imu = self.create_publisher(Imu, "/livox/imu", 10)
        else:
            for port in (56300, 56400):
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.bind(("127.0.0.1", port))
                self.udp[port] = sock
        self.create_timer(0.02, self.publish_sensors)

    def send_mid360(self, port, data_type, payload):
        # Livox little-endian header, one point or IMU reading per packet.
        header = struct.pack("<BHHHHBBB12xIQ", 0, 36 + len(payload), 0, 1, self.tick, 0,
                             data_type, 1, 0, time.time_ns())
        self.udp[port].sendto(header + payload, ("127.0.0.1", port + 1))

    def publish_sensors(self):
        self.tick += 1
        stamp = self.get_clock().now().to_msg()
        elapsed = max(0., time.monotonic() - self.walk_start) if self.walk_start else 0.
        odom = Odometry(header=Header(stamp=stamp, frame_id="odom"), child_frame_id="base_link")
        odom.pose.pose.orientation.w = 1.
        if self.round_trip:
            odom.pose.pose.position.x = 0.1 * max(0., min(elapsed, 3. - elapsed))
            if 0. < elapsed < 3.:
                odom.twist.twist.linear.x = 0.1 if elapsed < 1.5 else -0.1
        else:
            odom.pose.pose.position.x = 0.05 * min(elapsed, 1.8)
            odom.twist.twist.linear.x = 0.05 if 0 < elapsed < 1.8 else 0.
        self.odom.publish(odom)
        imu = Imu(header=Header(stamp=stamp, frame_id="utlidar"))
        imu.linear_acceleration.z = 9.81
        if self.imu is not None:
            self.imu.publish(imu)
        mid_header = Header(stamp=stamp, frame_id="mid360")
        if self.udp:
            self.send_mid360(56400, 0, struct.pack("<6f", 0., 0., 0., 0., 0., 1.))
        else:
            imu.header = mid_header
            self.mid_imu.publish(imu)
        if self.tick % 5:
            return
        self.cloud.publish(create_cloud_xyz32(Header(stamp=stamp, frame_id="utlidar"), [[1., 2., 3.]]))
        if self.udp:
            self.send_mid360(56300, 1, struct.pack("<iiiBB", 4000, 5000, 6000, 7, 0))
        else:
            self.mid_cloud.publish(create_cloud_xyz32(mid_header, [[4., 5., 6.]]))
        camera_header = Header(stamp=stamp, frame_id="front")
        self.rgb.publish(Image(header=camera_header, height=48, width=64, encoding="rgb8",
                               step=192, data=bytes((255, self.tick % 256, 0)) * 64 * 48))
        self.info.publish(CameraInfo(header=camera_header, height=48, width=64,
                                     k=[60., 0., 32., 0., 60., 24., 0., 0., 1.]))

    def run(self, case, args, *, walk=False, round_trip=False, interrupt=False, expected=0):
        self.walk_start = None
        self.round_trip = round_trip
        log = Path(case + ".log")
        with log.open("w") as out, subprocess.Popen(
                RECORDER + args, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT) as proc:
            deadline = time.monotonic() + 25
            try:
                while proc.poll() is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"{case} exceeded deadline, see {log}")
                    rclpy.spin_once(self, timeout_sec=0.02)
                    if walk and self.walk_start is None and "GO2_READY" in log.read_text():
                        self.walk_start = time.monotonic() + 0.3
                    if interrupt and "GO2_CAPTURE_STARTED" in log.read_text():
                        proc.send_signal(signal.SIGINT)
                        interrupt = False
            finally:
                if proc.poll() is None:
                    proc.kill()
        assert proc.returncode == expected and "Traceback" not in log.read_text(), log.read_text()
        if walk:
            assert self.walk_start and "GO2_CAPTURE_STARTED" in log.read_text(), log.read_text()
        print(f"{case}, recorder exit {proc.returncode} as expected")
        return log.read_text()

    def close(self):
        for sock in self.udp.values():
            sock.close()
        self.destroy_node()


def check_round_trip(odom, start_ns):
    def time_s(row):
        return (int(row["t"]) - start_ns) / 1e9

    forward = [row for row in odom if float(row["v_linear_x"]) == 0.1]
    reverse = [row for row in odom if float(row["v_linear_x"]) == -0.1]
    assert 70 <= len(forward) <= 78 and 70 <= len(reverse) <= 78
    assert time_s(forward[-1]) < time_s(reverse[0])
    peak = max(odom, key=lambda row: float(row["x"]))
    assert 1.45 < time_s(peak) < 1.55 and 0.145 <= float(peak["x"]) <= 0.15 + 1e-9
    net = float(odom[-1]["x"]) - float(odom[0]["x"])
    assert abs(net) < 0.005
    return {
        "forward_samples": len(forward), "reverse_samples": len(reverse),
        "first_forward_s": time_s(forward[0]), "first_reverse_s": time_s(reverse[0]),
        "last_reverse_s": time_s(reverse[-1]), "peak_s": time_s(peak),
        "peak_x_m": float(peak["x"]), "net_x_m": net,
    }


def check_dataset(session, transport, *, round_trip=False):
    output = OUTPUT / f"session_{session}"
    name = "round-trip" if round_trip else transport
    with Path(f"assemble-{name}.log").open("w") as out:
        subprocess.run(["python3", "scripts/assemble_dataset.py", "-s", session],
                       stdout=out, stderr=subprocess.STDOUT, timeout=60, check=True)

    def rows(name):
        with (output / name).open() as csv_file:
            return list(csv.DictReader(csv_file))

    proc = subprocess.run(["python3", "scripts/validate_go2_dataset.py", str(output),
                           "--require-round-trip" if round_trip else "--require-motion", "--decode-media"],
                          stdout=subprocess.PIPE, text=True, timeout=30)
    report = Path(f"result-{name}.json")
    report.write_text(proc.stdout)
    result = json.loads(proc.stdout)
    assert proc.returncode == 0 and result["ok"], proc.stdout
    assert result["duration_s"] == 3
    meta = yaml.safe_load((output / "meta.yaml").read_text())
    trigger = meta["motion_trigger_ns"]
    preroll_ns = 440_000_000 if round_trip else 1_000_000_000
    assert trigger - meta["capture_start_ns"] == meta["motion_preroll_ns"] == preroll_ns
    assert meta["capture_motion_verified"] and meta["motion_source"] == "external"
    assert meta["streams"]["mid360_lidar"]["source"] == meta["streams"]["mid360_imu"]["source"] == transport
    counts = result["counts"]
    assert counts["odom"] == counts["poses"] > 100 and counts["rgb"] > 20
    odom = rows("odometry.csv")
    if round_trip:
        result["round_trip"].update(check_round_trip(odom, meta["capture_start_ns"]))
        report.write_text(json.dumps(result, indent=2) + "\n")
    else:
        assert 0.08 < result["max_planar_displacement_m"] <= 0.091
        assert any(float(row["v_linear_x"]) == 0.05 for row in odom)
        assert float(odom[-1]["v_linear_x"]) == 0.
    for row in rows("images_index.csv"):
        frame = cv2.imread(str(output / row["file_path"]))
        assert frame.shape == (48, 64, 3) and tuple(frame[0, 0, [0, 2]]) == (0, 255)
    assert yaml.safe_load((output / "camera_calib.yaml").read_text())["rgb"]["fx"] == 60
    for sensor in ("go2", "mid360"):
        imu = [r for r in rows("imu.csv") if r["sensor_id"] == sensor]
        assert len(imu) > 100 and int(imu[0]["receive_time_ns"]) < trigger
        assert all(abs(float(r["linear_acceleration_z"]) - 9.81) < 0.01 for r in imu)
        clouds = [r for r in rows("lidar_index.csv") if r["sensor_id"] == sensor]
        assert len(clouds) > 15 and int(clouds[0]["receive_start_ns"]) < trigger
        for row in clouds:
            pcd = (output / row["file_path"]).read_bytes()
            if sensor == "mid360":
                payload = pcd.split(b"DATA binary\n")[1]
                assert len(payload) == 17 * int(row["point_count"])
                assert struct.unpack_from("<fff", payload) == (4., 5., 6.)
            else:
                assert list(map(float, pcd.split(b"DATA ascii\n")[1].split()[:3])) == [1., 2., 3.]
    print(f"PASS assemble-{name}", json.dumps(result))


def loopback_route():
    # Minimal ROS images may lack iproute2. Only emulate this one route lookup.
    if not shutil.which("ip"):
        print("No iproute2, using a fixed loopback route for the UDP test")
        helper = Path.cwd() / "test-bin/ip"
        helper.parent.mkdir(mode=0o700)
        helper.write_text('#!/bin/sh\n[ "$*" = "-j route get 127.0.0.1 oif lo" ] || exit 2\n'
                          'echo \'[{"dev":"lo","prefsrc":"127.0.0.1"}]\'\n')
        helper.chmod(0o700)
        os.environ["PATH"] = f"{helper.parent}:{os.environ['PATH']}"


def negative_cases(sensors):
    meta = Path("raw/session_001/meta.yaml")
    original = meta.read_bytes()
    duplicate = sensors.run("duplicate", ["001", "--duration", "1"], expected=1)
    assert "会话已存在" in duplicate
    assert meta.read_bytes() == original
    sensors.run("stationary", ["003", *MOTION, "--motion-timeout", "2"], expected=1)
    data = yaml.safe_load(Path("raw/session_003/meta.yaml").read_text())
    assert data["recording_status"] == "incomplete" and data["capture_start_ns"] is None
    assert data["motion_wait_samples"] > 10 and data["motion_wait_max_m"] == 0.
    assert len(data["recording_issues"]) == 1
    assert subprocess.run(["python3", "scripts/assemble_dataset.py", "-s", "003"]).returncode == 1
    assert not (OUTPUT / "session_003").exists()
    sensors.run("interrupted", ["004", "--duration", "3"], interrupt=True, expected=1)
    data = yaml.safe_load(Path("raw/session_004/meta.yaml").read_text())
    assert data["recording_status"] == "incomplete" and data["stop_reason"] == "signal"
    assert data["capture_duration_s"] < 3
    # A disconnected workstation cannot confirm that its supervised move finished.
    closed = sensors.run("closed-stdin", ["005", *MOTION, "--robonix-first"], expected=1)
    data = yaml.safe_load(Path("raw/session_005/meta.yaml").read_text())
    assert "GO2_READY" in closed and "GO2_CAPTURE_STARTED" not in closed
    assert data["recording_status"] == "incomplete" and data["capture_start_ns"] is None
    sensors.destroy_publisher(sensors.imu)
    sensors.imu = None
    missing = sensors.run("missing-imu", ["006", "--duration", "1"], expected=1)
    assert "imu" in missing
    assert not Path("raw/session_006").exists()
    print("PASS duplicate, stationary, interrupted, closed stdin, missing IMU")


def main():
    if Path.cwd() != Path("/work") or {name for _, name in socket.if_nameindex()} != {"lo"} or not __debug__:
        raise SystemExit("Run tests/run_go2_ros.sh with Docker --network none and assertions enabled")
    os.environ.update(ROS_DOMAIN_ID="83", ROS_LOCALHOST_ONLY="0",
                      CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="lo"/>'
                                     '</Interfaces></General></Domain></CycloneDDS>')
    rclpy.init()
    try:
        for session, transport in (("001", "ros"), ("002", "udp")):
            if transport == "udp":
                loopback_route()
            sensors = Sensors(transport)
            try:
                if transport == "ros":
                    sensors.run("probe", ["--probe"])
                    assert not Path("raw").exists()
                sensors.run(f"move-{transport}", [session, *MOTION], walk=True)
                check_dataset(session, transport)
                if transport == "udp":
                    sensors.run("round-trip", ["007", *ROUND_TRIP], walk=True, round_trip=True)
                    check_dataset("007", transport, round_trip=True)
                    negative_cases(sensors)
            finally:
                sensors.close()
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()

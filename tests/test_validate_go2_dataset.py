"""Small structural fixtures. The ROS regression exercises actual media decoding."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml

from scripts.extract_lidar import _write_pcd
from scripts.validate_go2_dataset import _explore_motion, validate_dataset


class ExploreMotionTest(unittest.TestCase):
    def test_step_evidence_requires_independent_bag_motion(self):
        def step(i, action, t):
            return dict(event="exploration_step", action=action, step=i,
                        control=[dict(event="control_step_started", timestamp_ns=t),
                                 dict(event="control_step_stopped", timestamp_ns=t+3)])
        def pose(t, y, yaw):
            return dict(t=t, x=0., y=y, qx=0., qy=0., qz=math.sin(yaw/2), qw=math.cos(yaw/2))
        steps = [step(1, "forward", 0), step(2, "turn-right", 5)]
        rows = [pose(i, i*.02, math.pi/2) for i in range(4)]
        rows += [pose(i, .06, math.pi/2-.04*(i-4)) for i in range(4, 9)]
        measured = _explore_motion(steps, rows)
        self.assertAlmostEqual(measured[0]["forward_m"], .06)
        self.assertAlmostEqual(measured[1]["yaw_rad"], -.12)
        with self.assertRaisesRegex(ValueError, "未证实"):
            _explore_motion(steps, [pose(i, 0., math.pi/2) for i in range(9)])
        with self.assertRaisesRegex(ValueError, "样本不足"):
            _explore_motion(steps, rows[:-2])
        with self.assertRaisesRegex(ValueError, "未证实"):
            _explore_motion([steps[0], step(2, "turn-left", 5)], rows)


class ValidateGo2Dataset(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        roles = {"rgb": 1, "lidar": 1, "imu": 1, "odom": 4, "mid360_lidar": 8, "mid360_imu": 1}
        self.meta = {
            "schema_version": 2, "platform": "Unitree GO2", "session_id": "abc",
            "recording_status": "complete", "capture_start_ns": 10, "capture_end_ns": 3000000010,
            "capture_duration_s": 3.0, "requested_duration_s": 3.0, "topics": {},
            "streams": {k: {"count": value, "source": "udp" if k.startswith("mid") else "ros"}
                        for k, value in roles.items()},
        }
        self.manifest = dict(self.meta, processing_status="complete", session_dir="session_001", duration_sec=3.0,
                             num_images=1, num_depth=0, num_lidar=1, num_lidar_mid360=1, num_nodes=1, num_videos=1)
        self.save_metadata()
        self.write("recording_events.jsonl", "\n".join(
            json.dumps(dict(event=event, timestamp_ns=t, session_id="abc", result="complete"))
            for event, t in [("capture_start", 10), ("capture_end", 3000000010), ("recording_finalized", 3000000020)]
        ))
        self.write("odometry.csv", "session_id,t,x,y\nabc,10,0,0\nabc,11,0,0.04\nabc,12,0,0.04\nabc,3000000009,0,0.04\n")
        self.write("base_link_pose.csv", "t,x,y\n10,0,0\n")
        fields = [f"{kind}_{axis}" for kind in ("angular_velocity", "linear_acceleration") for axis in "xyz"]
        self.write("imu.csv", "session_id,sensor_id,receive_time_ns," + ",".join(fields)
                   + "\nabc,go2,11,0,0,0,0,0,9.81\nabc,mid360,12,0,0,0,0,0,9.81\n")
        self.write("lidar_index.csv",
                   "session_id,sensor_id,receive_start_ns,receive_end_ns,frame_index,file_path,point_count,packet_count\n"
                   "abc,go2,11,12,0,lidar/cloud_000000.pcd,1,\n"
                   "abc,mid360,13,16,0,lidar_mid360/cloud_000000.pcd,8,8\n")
        _write_pcd(self.root / "lidar/cloud_000000.pcd", [(1, 2, 3, 1, 1, 0)], 1, mid360=False)
        _write_pcd(self.root / "lidar_mid360/cloud_000000.pcd", [(1, 2, 3, 1, 1)] * 8, 8, mid360=True)
        self.write("camera_calib.yaml", "platform: Unitree GO2\nrgb: {calibrated: false}\n")
        self.write("images_index.csv", "session_id,ts,frame_id,file_path\nabc,14,0,images/a.png\n")
        self.write("videos_index.csv", "camera_type,start_frame_id,end_frame_id,file_path\nrgb,0,0,videos/a.mp4\n")
        for path, signature in [("images/a.png", b"\x89PNG\r\n\x1a\n"), ("videos/a.mp4", b"\0\0\0\x18ftyp")]:
            (self.root / path).parent.mkdir()
            (self.root / path).write_bytes(signature)
        self.write("memory_nodes.json", json.dumps([dict(node_id=1, image_refs=["session_001/images/a.png"],
                                                        depth_refs=[], video_clip_refs=["videos/a.mp4"])]))

    def write(self, name, text):
        (self.root / name).write_text(text, encoding="utf-8")

    def save_metadata(self):
        self.write("meta.yaml", yaml.safe_dump(self.meta))
        self.write("dataset_manifest.yaml", yaml.safe_dump(self.manifest))

    def test_window_and_udp_packet_counts(self):
        report = validate_dataset(self.root, require_motion=True)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["max_planar_displacement_m"], 0.04)
        self.assertEqual(report["counts"]["mid360_lidar"], 1)
        self.assertEqual(report["counts"]["mid360_packets"], 8)

    def test_motion_gate_and_nonfinite_pose(self):
        self.write("odometry.csv", "session_id,t,x,y\nabc,10,0,0\nabc,11,0.001,0\nabc,12,0.002,0\nabc,13,0,0\n")
        self.assertTrue(validate_dataset(self.root)["ok"])
        self.assertFalse(validate_dataset(self.root, require_motion=True)["ok"])
        self.meta["motion_required"] = True
        self.save_metadata()
        self.assertFalse(validate_dataset(self.root)["ok"])
        self.write("odometry.csv", "session_id,t,x,y\nabc,10,0,0\nabc,12,inf,0\n")
        self.assertIn("非有限数", validate_dataset(self.root)["error"])

    def test_single_spike_is_not_motion(self):
        self.write("odometry.csv", "session_id,t,x,y\nabc,10,0,0\nabc,11,0.1,0\nabc,12,0,0\nabc,13,0,0\n")
        report = validate_dataset(self.root, require_motion=True)
        self.assertFalse(report["ok"])
        self.assertFalse(report["motion_detected"])
        self.assertEqual(report["max_planar_displacement_m"], 0.1)

    def test_reject_motion_outside_window(self):
        self.write("odometry.csv", "session_id,t,x,y\nabc,10,0,0\nabc,3000000010,1,0\n")
        self.assertIn("超出录制时间窗", validate_dataset(self.root, require_motion=True)["error"])

    def test_round_trip_body_yaw_and_direction(self):
        self.meta["streams"]["odom"]["count"] = 30
        self.save_metadata()

        def check(turn=15, heading=1, reverse_speed=-0.1, reverse_step=0.01):
            # Body +X points along world +Y at yaw +90 degrees.
            data = ["session_id,t,x,y,qx,qy,qz,qw,v_linear_x"]
            for i in range(30):
                y = min(i, turn) * 0.01 - max(i - turn, 0) * reverse_step
                speed = 0.1 if i < turn else reverse_speed
                data.append(f"abc,{10 + i * 100000000},0,{y},0,0,{heading * 0.7071},0.7071,{speed}")
            self.write("odometry.csv", "\n".join(data))
            return validate_dataset(self.root, require_round_trip=True)

        result = check()
        self.assertTrue(result["ok"], result)
        self.assertAlmostEqual(result["round_trip"]["reverse_m"], 0.14)
        self.assertTrue(check(turn=17)["ok"])
        self.assertFalse(check(turn=18)["ok"])
        self.assertFalse(check(heading=-1)["ok"])
        self.assertFalse(check(reverse_speed=0.1)["ok"])
        self.assertFalse(check(reverse_step=0.002)["ok"])
        self.assertFalse(check(turn=30)["ok"])

    def test_round_trip_rejects_static(self):
        self.write("odometry.csv", "session_id,t,x,y\n" + "".join(f"abc,{i},0,0\n" for i in range(10, 14)))
        self.assertFalse(validate_dataset(self.root, require_round_trip=True)["ok"])

    def test_corrupt_file_and_missing_imu(self):
        (self.root / "lidar_mid360/cloud_000000.pcd").write_bytes(b"bad")
        self.assertIn("点数", validate_dataset(self.root)["error"])
        (self.root / "imu.csv").unlink()
        self.assertIn("imu.csv", validate_dataset(self.root)["error"])

    def test_incomplete_manifest(self):
        self.manifest["processing_status"] = "incomplete"
        self.save_metadata()
        self.assertFalse(validate_dataset(self.root)["ok"])

    def test_commissioning_requires_successful_stop(self):
        self.meta.update(motion_source="robonix-first", motion_trigger_ns=15, motion_preroll_ns=5)
        self.save_metadata()
        self.assertIn("motion_result", validate_dataset(self.root)["error"])
        self.meta["motion_result"] = {
            "schema": "robonix-go2-first-motion-v1", "command_topic": "/go2/commissioning/cmd_vel",
            "status": "PASS", "command_ownership": "PASS", "commissioning_motion_active_observed": True,
            "disarm_success": True, "post_stop_success": True, "measured_odom_distance_m": 0.08,
            "commanded_duration_s": 1.6,
        }
        self.save_metadata()
        self.assertTrue(validate_dataset(self.root)["ok"])
        self.meta["motion_result"]["post_stop_success"] = False
        self.save_metadata()
        self.assertFalse(validate_dataset(self.root)["ok"])

    def test_bad_reference_and_path_escape(self):
        self.write("memory_nodes.json", json.dumps([dict(node_id=1, image_refs=["images/missing.png"])]))
        self.assertIn("引用无效", validate_dataset(self.root)["error"])
        self.write("images_index.csv", "session_id,ts,frame_id,file_path\nabc,14,0,../a.png\n")
        self.assertIn("索引路径", validate_dataset(self.root)["error"])

    def test_legacy_without_window_cannot_confirm_motion(self):
        for data in (self.manifest, self.meta):
            for key in ("schema_version", "capture_start_ns", "capture_end_ns", "streams"):
                del data[key]
        self.save_metadata()
        self.assertIn("warning", validate_dataset(self.root))
        self.assertFalse(validate_dataset(self.root, require_motion=True)["ok"])

    def test_detect_loss_in_imu_and_stream_count(self):
        self.meta["streams"]["mid360_imu"]["count"] += 1
        self.save_metadata()
        self.assertIn("mid360_imu", validate_dataset(self.root)["error"])

    def test_cli_returns_json_even_on_failure(self):
        script = Path(__file__).resolve().parents[1] / "scripts/validate_go2_dataset.py"
        for expected in (0, 1):
            if expected:
                (self.root / "images/a.png").unlink()
            run = subprocess.run([sys.executable, script, self.root], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, expected, run.stderr)
            self.assertEqual(json.loads(run.stdout)["ok"], expected == 0)


if __name__ == "__main__":
    unittest.main()

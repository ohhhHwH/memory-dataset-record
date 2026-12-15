"""Only local test processes and fake evidence. No ROS graph or hardware."""
import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from scripts.go2.first_motion import LAUNCHER, coordinate, prerequisites, record_command, result_for_run
from scripts.go2.motion import Displacement, check_idle, verify_result


def evidence():
    return {
        "schema": "robonix-go2-first-motion-v1",
        "command_topic": "/go2/commissioning/cmd_vel",
        "status": "PASS", "command_ownership": "PASS",
        "commissioning_motion_active_observed": True,
        "disarm_success": True, "post_stop_success": True,
        "commanded_duration_s": 1.8, "measured_odom_distance_m": 0.089,
    }


class FirstMotion(unittest.TestCase):
    def test_ignore_single_spike_and_nonfinite(self):
        tracker = Displacement()
        for x in (0.0, 1.0, 0.0, 0.05, 0.08, math.nan, 0.06, 0.07):
            tracker.observe(x, 0)
            self.assertFalse(tracker.moved)
        tracker.observe(0.08, 0)
        self.assertTrue(tracker.moved)

    def test_graph_ownership(self):
        idle = dict(chassis_nodes=0, arm_service=False, commissioning_subscribers=0,
                    velocity_publishers={"/cmd_vel": 0})
        check_idle(idle)
        for key in idle:
            with self.assertRaises(RuntimeError):
                check_idle({**idle, key: {"/cmd_vel": 1} if key == "velocity_publishers" else 1})

    def test_local_preflight_and_remote_command(self):
        self.assertIn("GO2_FIRST_MOTION_PERMIT_FILE", prerequisites(Path("."), {}))
        with self.assertRaises(ValueError):
            record_command("unitree@go2", Path("/work"), "3;exit")
        cmd = record_command("unitree@go2", Path("/home/unitree/a b"), "003")
        self.assertIn("--robonix-first", cmd[-1])
        self.assertNotIn("cmd_vel", cmd[-1])

    def test_failed_probe_never_counts(self):
        for key, value in (("status", "FAIL"), ("post_stop_success", False), ("disarm_success", 1),
                           ("measured_odom_distance_m", 0.01), ("commanded_duration_s", math.nan)):
            with self.assertRaises(ValueError):
                verify_result({**evidence(), key: value})

    def test_old_or_ambiguous_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            deploy = Path(tmp)
            path = deploy / "logs/go2-motion/first-motion-fixture.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(evidence(), started_unix_ns=1, finished_unix_ns=2)))
            with self.assertRaises(RuntimeError):
                result_for_run(deploy, f"Evidence: {path}", time.time_ns())
            with self.assertRaises(RuntimeError):
                result_for_run(deploy, f"Evidence: {path}\nEvidence: {path}", 0)

    def test_remote_handshake_and_current_result(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            deploy = Path(tmp)
            launcher = deploy / LAUNCHER
            launcher.parent.mkdir()
            file = deploy / "logs/go2-motion/first-motion-fixture.json"
            file.parent.mkdir(parents=True)
            launcher.write_text("#!/usr/bin/env python3\nimport time,json\n"
                                f"data={evidence()!r}\n"
                                "data.update(started_unix_ns=time.time_ns(),finished_unix_ns=time.time_ns())\n"
                                f"with open('{file}','w') as output: json.dump(data, output)\n"
                                f"print('Evidence: {file}')\n")
            launcher.chmod(0o700)
            fake_recorder = (
                'import json\nprint("GO2_READY robonix-first " + "a"*32, flush=True)\n'
                'data=json.loads(input())\nassert data["session_id"]=="a"*32\n'
                'assert data["result"]["post_stop_success"] is True'
            )
            self.assertEqual(coordinate(deploy, [sys.executable, "-c", fake_recorder]), 0)

    def test_no_dispatch_before_ready(self):
        with patch("scripts.go2.first_motion._run_probe") as probe:
            with self.assertRaises(RuntimeError):
                coordinate(Path("."), [sys.executable, "-c", "pass"])
            probe.assert_not_called()


if __name__ == "__main__":
    unittest.main()

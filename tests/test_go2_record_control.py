"""Recorder integration with temporary process stubs only. Never invoke ROS or the SDK."""

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import yaml

from scripts import record_go2
from scripts.go2 import capture, record_control


BAG = """
import os, signal, sys, time
from pathlib import Path
if "--help" in sys.argv:
    sys.exit(0)
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
session = Path(sys.argv[sys.argv.index("-o") + 1])
session.mkdir()
(session / "metadata.yaml").write_text("rosbag2_bagfile_information: {topics_with_message_count: []}")
while True:
    if os.getenv("CASE") == "bag_exit" and (session / "control_events.jsonl").exists():
        sys.exit(1)
    time.sleep(.005)
"""

CONTROL = """
import json, os, signal, sys, time
from pathlib import Path
assert sys.argv[1:5] == ["turn-pair", "--camera", "--confirm-clear", "--events-out"]
assert str(os.getppid()) == os.environ["GO2_RECORDER_PID"]
path = Path(sys.argv[5])
assert (path.parent / "metadata.yaml").exists()
case = os.getenv("CASE")
def cancel(*args):
    (path.parent / "cancelled").touch()
    sys.exit(1)
signal.signal(signal.SIGTERM, cancel)
with path.open("x") as f:
    def emit(event, status):
        print(json.dumps(dict(event=event, timestamp_ns=time.time_ns(), status=status, action="turn-pair")),
              file=f, flush=True)
    emit("control_started", "CHECK")
    if case in ("bag_exit", "timeout"):
        time.sleep(10)
    if case != "missing":
        emit("control_finished", "FAIL" if case == "failed" else "PASS")
sys.exit(1 if case == "nonzero" else 0)
"""


class RecordControl(unittest.TestCase):
    def test_explicit_action_required_before_discovery(self):
        action = ["--sdk-action", "turn-pair"]
        confirm = ["--confirm-clear"]
        invalid = [action, confirm, action + ["--confirm-c"]]
        invalid += [action + confirm + extra for extra in (
            ["--probe"], ["--duration", "3"], ["--wait-for-motion"], ["--robonix-first"],
            ["--camera", "d435i"], ["--domain-id", "1"], ["--session-type", "exploration"])]
        with patch.object(record_go2, "_settings", side_effect=AssertionError), redirect_stderr(StringIO()):
            for args in invalid:
                with self.subTest(args=args), patch.object(sys, "argv", ["record", *args]), self.assertRaises(SystemExit):
                    record_go2.main()

    def test_implicit_nonzero_domain_rejected(self):
        with patch.object(sys, "argv", ["record", "--sdk-action", "left", "--confirm-clear"]), \
                patch.object(record_go2, "_settings", return_value={}), \
                patch.object(record_go2, "_configure_ros", return_value=("fake", 1)), \
                patch.object(record_go2, "_discover", side_effect=AssertionError), redirect_stderr(StringIO()):
            self.assertEqual(record_go2.main(), 1)

    def record(self, case):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        session = root / "session_001"
        driver = root / "fake-driver"
        for path, script in ((driver, CONTROL), (root / "ros2", BAG)):
            path.write_text(f"#!{sys.executable}\n" + script)
            path.chmod(0o700)

        def ready(*args):
            deadline = time.monotonic() + 2
            while not (session / "metadata.yaml").is_file():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.005)
            if case == "preexisting":
                (session / record_control.EVENTS).write_text("existing")

        args = SimpleNamespace(sdk_action="turn-pair", confirm_clear=True, camera="front", session_type="capture",
                               domain_id=0, probe=False, duration=None, wait_for_motion=False, robonix_first=False,
                               mid360_ip="127.0.0.1", no_mid360=True, events_file=None, route=None, map_id="",
                               scene_id=None, map_ref=None, calib_id=None, notes="")
        topics, required = {"rgb": "/test/rgb"}, ["rgb"]
        receiver = Mock()
        receiver.get_map.return_value = {}
        timeout = 200_000_000 if case == "timeout" else 2_000_000_000
        with patch.dict(os.environ, PATH=str(root), CASE=case), patch.object(record_control, "DRIVER", driver), \
                patch.object(record_control, "TIMEOUT_NS", timeout), patch.object(capture, "_wait_for_bag", ready), \
                patch.object(capture, "_bag_subscribers", return_value=set()), \
                patch.object(record_go2, "_capture_message_counts", return_value={"/test/rgb": 1}), \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            result = capture._record(session, None, topics, required, args, receiver, None, "abc")
            complete = record_go2._write_metadata(session, args, "fake", 0, "abc", topics, required, (10, 10), *result)
        meta = yaml.safe_load((session / "meta.yaml").read_text())
        self.assertEqual(complete, meta["recording_status"] == "complete")
        self.assertEqual(meta["control_status"], "PASS" if complete else "FAIL")
        return session, meta

    def test_record_events_in_window(self):
        session, meta = self.record("pass")
        self.assertEqual(meta["recording_status"], "complete")
        self.assertEqual(meta["control_event_count"], 2)
        self.assertEqual(meta["motion_source"], "sdk")
        self.assertEqual(meta["sdk_action"], "turn-pair")
        self.assertFalse(meta["motion_required"])  # Turns do not require 4 cm of translation.
        events = [json.loads(line) for line in (session / "recording_events.jsonl").read_text().splitlines()]
        self.assertTrue(all(e["session_id"] == "abc" for e in events))
        self.assertEqual([e["event"] for e in events], ["capture_start", "control_started", "control_finished",
                                                        "capture_end", "recording_finalized"])

    def test_failure_or_missing_receipt(self):
        for case in ("failed", "missing", "nonzero", "preexisting"):
            with self.subTest(case=case):
                session, meta = self.record(case)
                self.assertEqual(meta["recording_status"], "incomplete")
                if case == "preexisting":
                    self.assertEqual((session / record_control.EVENTS).read_text(), "existing")

    def test_abort_if_bag_exits_or_driver_hangs(self):
        for case in ("bag_exit", "timeout"):
            with self.subTest(case=case):
                session, meta = self.record(case)
                self.assertEqual(meta["recording_status"], "incomplete")
                self.assertTrue((session / "cancelled").exists())
                self.assertNotEqual(meta["control_exit_code"], 0)


if __name__ == "__main__":
    unittest.main()

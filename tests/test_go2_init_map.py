"""Offline tests for the recorder/Explore/SDK boundary. Never send ROS commands."""
from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from scripts import record_go2
from scripts.go2 import drive
from scripts.go2.control import session
from scripts.go2.explore import controller, launch


def receipt(action="forward"):
    return [
        {"event": "control_step_started", "action": action, "timestamp_ns": 6},
        {"event": "control_step_stopped", "action": action, "sdk_stop_ack": True, "stopped": True,
         "move_seen": True, "sdk_exit": 0, "delta_xy_m_yaw_rad": [.04, 0., 0.], "timestamp_ns": 7},
        {"event": "control_finished", "action": action, "status": "PASS", "timestamp_ns": 8},
    ]


class InitMapTest(unittest.TestCase):
    def test_explore_export_skips_validator_by_default(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(record_go2, "PROJECT", Path(tmp)):
            session = Path(tmp) / "session_001"
            session.mkdir()
            target = Path(tmp) / "datasets" / "room" / session.name
            for status, distance_ok, expected in (("PASS", True, 0), ("BLOCKED", True, 2), ("PASS", False, 2)):
                result = dict(status=status, map_id="room", step_limit=-1, steps=2, attempts=2,
                              navigation="nav2", strategy="frontier_greedy", frontiers=0,
                              goals_reached=int(status == "PASS"),
                              reason="no_frontiers" if status == "PASS" else "unreachable")
                (session / "meta.yaml").write_text(json.dumps(dict(session_id="a", init_map=result)))
                def assemble(*args, **kwargs):
                    target.mkdir(parents=True)
                    (target / "map_validity.json").write_text(json.dumps(dict(
                        session_id="a", distance_valid=distance_ok, distance_m=10. if distance_ok else .55, minimum_m=10.)))
                with patch.object(record_go2.subprocess, "run", side_effect=assemble) as run, \
                        redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    self.assertEqual(record_go2._deliver_map(session, "room"), expected)
                run.assert_called_once()
                self.assertEqual(Path(run.call_args.args[0][1]).name, "assemble_dataset.py")
                summary = json.loads((target / "result.json").read_text())
                self.assertEqual(summary["status"], ("BLOCKED" if expected else "RECORDED")
                                 if distance_ok else "INVALID")
                self.assertEqual(summary["mapping_valid"], not expected)
                self.assertEqual(summary["commanded_legs"], 2)
                self.assertIsNone(summary["steps"])
                self.assertIsNone(summary["validation"])
                self.assertFalse((target / "validation.json").exists())
                (target / "result.json").unlink()
                (target / "map_validity.json").unlink()
                target.rmdir()

    def test_preflight_requires_sensor_health_but_does_not_prejudge_a_route(self):
        events = [dict(event="control_status", status="CHECK", height_m=.315, battery_pct=70, stopped=True),
                  dict(event="control_camera", frames=20),
                  dict(event="control_clearance", issues={"backward": "blind"}),
                  dict(event="control_finished", action="check", status="PASS")]
        def run(data, code=0):
            output = "camera bridge\n" + "\n".join(map(json.dumps, data))
            with patch.object(launch.subprocess, "run", return_value=SimpleNamespace(
                    stdout=output, returncode=code)) as call, redirect_stdout(io.StringIO()):
                launch.preflight()
                self.assertEqual(call.call_args.args[0][1:], ["check", "--camera"])
        run(events)
        all_blocked = copy.deepcopy(events)
        all_blocked[2]["issues"] = dict.fromkeys(("forward", "turn-left", "turn-right"), "near")
        run(all_blocked)
        for idx, kw in [(0, dict(height_m=.072)), (0, dict(stopped=False)), (0, dict(battery_pct=15)),
                        (1, dict(frames=1)), (2, dict(issues=None)),
                        (3, dict(status="FAIL"))]:
            case = copy.deepcopy(events)
            case[idx].update(kw)
            with self.assertRaises(launch.PreflightBlocked):
                run(case)
        for idx in range(len(events)):
            with self.assertRaises(launch.PreflightBlocked):
                run(events[:idx]+events[idx+1:])
        with self.assertRaises(launch.PreflightBlocked):
            run(events, 1)

    def test_preflight_cancel_prevents_worker_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "sdk"
            worker.touch(mode=0o700)
            endpoint = "\0go2-unit-test-" + uuid4().hex
            def stop():
                with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as client:
                    client.sendto(b"STOP", endpoint)
            args = SimpleNamespace(confirm_clear=True, explore_all=True, explore_steps=-1,
                                   explore_timeout=900, observe_seconds=3., map_id="room")
            with patch.object(launch, "ROOT", root), patch.object(launch, "EXPLORE_CANCEL", endpoint), \
                    patch.object(launch, "preflight", side_effect=stop), patch.object(drive, "WORKER", worker), \
                    patch.object(drive, "onboard_interface", return_value="lo"), \
                    patch.object(launch.subprocess, "Popen") as child, self.assertRaisesRegex(
                        launch.PreflightBlocked, "取消"):
                with launch.launch(args, "ab", root, "lo", 0):
                    self.fail("cancel must block startup")
            child.assert_not_called()

    def test_invalid_options_rejected_before_ros(self):
        flags = ["record", "--init-map", "--map", "room", "--session-type", "exploration"]
        invalid = [["--confirm-clear"], ["--validate-dataset"], ["--explore-steps", "2"], ["--explore-steps", "-1"],
                   ["--explore-steps", "-1", "--confirm-clear"], ["--explore-max-speed", "0.1"],
                   *(["--explore-all", "--explore-max-speed", v] for v in ["0", "-1", "nan", ".251"]),
                   ["--explore-all", "--explore-steps", "0", "--confirm-clear"],
                   ["--explore-all", "--explore-steps", "3", "--confirm-clear"],
                   ["--explore-all", "--confirm-clear", "--explore-timeout", "-1"],
                   ["--explore-steps", "51", "--confirm-clear"], ["--duration", "3"],
                   ["--no-mid360", "--mid360-extrinsics", "config.yaml"], ["--initial-pose", "0", "0", "0"],
                   ["--wait-for-motion"], ["--observe-seconds", "nan"], ["--camera", "d435i"],
                   ["--sdk-action", "left", "--confirm-clear"], ["--explore-timeout", "0"]]
        for extra in (["--probe"], ["--domain-id", "1"]):
            invalid.append(["--explore-steps", "2", "--confirm-clear", *extra])
            invalid.append(["--explore-all", "--confirm-clear", *extra])
        with patch.object(record_go2, "_settings", side_effect=AssertionError), redirect_stderr(io.StringIO()):
            for options in invalid:
                with self.subTest(options=options), patch.object(sys, "argv", flags+options), self.assertRaises(SystemExit):
                    record_go2.main()

    def test_explore_all_launch_propagates_guarded_mode_and_timeout(self):
        argv = ["record", "--init-map", "--map", "room", "--session-type", "exploration",
                "--explore-all", "--confirm-clear", "--explore-timeout", "600", "--explore-max-speed", ".18"]
        with patch.object(sys, "argv", argv), patch.object(record_go2, "_settings", side_effect=StopIteration), \
                patch.object(record_go2, "_configure_session") as configure, self.assertRaises(StopIteration):
            record_go2.main()
        mapping = launch.Mapping(configure.call_args.args[0], "a", Path("."))
        self.assertFalse(configure.call_args.args[0].validate_dataset)
        cmd = mapping.command
        self.assertEqual(cmd[cmd.index("--steps")+1], str(launch.EXPLORE_ALL))
        self.assertIn("--confirm-clear", cmd)
        self.assertEqual(cmd[cmd.index("--timeout")+1], "600")
        self.assertEqual(cmd[cmd.index("--max-speed")+1], "0.18")
        self.assertEqual(mapping.timeout_ns, 625_000_000_000)

    def test_all_has_no_total_limit_and_supports_longer_user_budgets(self):
        argv = ["record", "--init-map", "--session-type", "exploration", "--explore-all",
                "--explore-strategy", "mrtsp", "--no-mid360", "--observe-seconds", "7"]
        for extra, expected in (([], float("inf")), (["--explore-timeout", "3600"], 3625*10**9)):
            with patch.object(sys, "argv", argv+extra), patch.object(record_go2, "_settings", side_effect=StopIteration), \
                    patch.object(record_go2, "_configure_session") as configure, self.assertRaises(StopIteration):
                record_go2.main()
            mapping = launch.Mapping(configure.call_args.args[0], "a", Path("."))
            self.assertIn("mrtsp", mapping.command)
            self.assertEqual(mapping.timeout_ns, expected)

    def test_explore_all_requires_evidence_of_frontier_exhaustion(self):
        rt = Mock()
        rt.slam.pose = [0., 0., 0.]
        log = []

        def emit(event, **kw):
            log.append(dict(event=event, session_id="a", run_id="a", map_id="room",
                            timestamp_ns=10*len(log), **kw))

        def move(runtime, choice, step):
            events = receipt()
            for event in events:
                event["timestamp_ns"] += 10*len(log)-10
            return dict(control=events, action="forward", sdk_stop_ack=True, stopped=True,
                        delta_xy_m_yaw_rad=[.04, 0., 0.])

        rt.emit = emit
        rt.save.side_effect = lambda: emit("map_saved", generation=1)
        choices = [dict(goal=[3., 0.], action="forward", area_m2=5.+i, frontiers=1) for i in range(51)]
        choices.append(dict(action=None, area_m2=56., frontiers=0, reason="no_frontiers"))
        with patch.object(controller, "decision", side_effect=choices):
            controller.explore(rt, launch.EXPLORE_ALL, 3, move=move)
        self.assertEqual(rt.refresh.call_count, 51)
        rt.wait.assert_called_once_with(3)
        meta = dict(session_id="a", map_id="room", motion_source="explore", control_exit_code=0,
                    stop_reason="mapping_finished", capture_start_ns=0, capture_end_ns=10*len(log),
                    map_ref={"observed": dict(map_id="room", generation=1, mode="mapping")})
        self.assertEqual(launch.result(log, meta, launch.EXPLORE_ALL)["steps"], 51)
        for index, key, value in ((-1, "reason", "step_limit"), (-3, "reason", "unsafe_start"),
                                  (-3, "action", "forward"), (-1, "steps", 52)):
            broken = copy.deepcopy(log)
            broken[index][key] = value
            with self.assertRaises(ValueError):
                launch.result(broken, meta, launch.EXPLORE_ALL)
        for entry in (log[-3], log[-1]):
            entry.update(reason="visited", frontiers=1)
        self.assertEqual(launch.result(log, meta, launch.EXPLORE_ALL)["reason"], "visited")

    def test_explore_all_never_commands_an_unstable_or_blocked_start(self):
        rt = Mock()
        with patch.object(controller, "decision", return_value=dict(action=None, reason="unsafe_start",
                                                                   area_m2=1., frontiers=3)):
            controller.explore(rt, launch.EXPLORE_ALL, 3)
        rt.save.assert_called_once()
        rt.emit.assert_called_with("exploration_finished", status="BLOCKED", steps=0, reason="unsafe_start",
                                   area_m2=1., frontiers=3)
        rt.reset_mock()
        rt.slam.check_motion_ready.side_effect = RuntimeError("SLAM unstable")
        with patch.object(controller, "decision", return_value=dict(action="forward", area_m2=5.)), \
                patch.object(controller, "inspect_graph"), patch.object(controller, "check_idle"), \
                patch.object(controller.subprocess, "Popen") as driver, self.assertRaisesRegex(RuntimeError, "unstable"):
            controller.explore(rt, launch.EXPLORE_ALL, 3)
        driver.assert_not_called()
        rt.save.assert_not_called()

    def test_unarmed_never_calls_driver_and_blocked_is_not_success(self):
        rt, move = Mock(), Mock()
        rt.search.strategy = "mrtsp"
        rt.slam.pose = [0., 0., 0.]
        log = []
        def emit(event, **kw):
            log.append(dict(event=event, run_id="a", session_id="a", map_id="room",
                            timestamp_ns=len(log), **kw))
        rt.emit = emit
        rt.save.side_effect = lambda: emit("map_saved", generation=1)
        with patch.object(controller, "decision", return_value=dict(action="forward", reason="advance",
                                                                   area_m2=1., frontiers=3)):
            controller.explore(rt, launch.EXPLORE_ALL, 3, move=move, armed=False)
        move.assert_not_called()
        meta = dict(session_id="a", map_id="room", motion_source=None, control_exit_code=0,
                    stop_reason="mapping_finished", capture_start_ns=0, capture_end_ns=10,
                    map_ref={"observed": dict(map_id="room", generation=1, mode="mapping")})
        result = launch.result(log, meta, launch.EXPLORE_ALL)
        self.assertEqual(result["strategy"], "mrtsp")
        self.assertEqual((result["status"], result["reason"]), ("BLOCKED", "confirmation_required"))
        log[-1]["status"] = "PASS"
        with self.assertRaises(ValueError):
            launch.result(log, meta, launch.EXPLORE_ALL)

    def test_closed_loop_confirms_step_then_replans(self):
        runtime = Mock()
        runtime.slam.pose = [0., 0., 0.]
        log = []

        def emit(event, **kw):
            log.append(dict(event=event, session_id="a", run_id="a", map_id="room", **kw))

        runtime.emit = emit
        runtime.save.side_effect = lambda: emit("map_saved", generation=1)
        choice = dict(goal=[2., 0.], action="forward", area_m2=5., frontiers=1, step_m=.08)
        result = dict(control=receipt(), action="forward", sdk_stop_ack=True, stopped=True,
                      delta_xy_m_yaw_rad=[.04, 0., 0.])
        move = Mock(return_value=result)
        with patch.object(controller, "decision", return_value=choice) as decide:
            controller.explore(runtime, 1, 3, move=move)
        self.assertEqual(decide.call_count, 2)
        runtime.refresh.assert_called_once()
        self.assertEqual([e["event"] for e in log], ["exploration_started", "frontier_plan", "exploration_step",
                                                    "frontier_plan", "map_saved", "exploration_finished"])
        for t, event in zip((2, 3, 9, 10, 11, 12), log):
            event["timestamp_ns"] = t
        meta = dict(session_id="a", map_id="room", motion_source="explore", control_exit_code=0,
                    stop_reason="mapping_finished", capture_start_ns=1, capture_end_ns=13,
                    map_ref={"observed": dict(map_id="room", generation=1, mode="mapping")})
        self.assertEqual(launch.result(log, meta, 1)["steps"], 1)
        for idx, key, value in ((2, "action", "turn-right"), (0, "run_id", "other"), (4, "generation", 10),
                                (2, "stopped", False), (5, "timestamp_ns", 18), (1, "step", 2)):
            broken = copy.deepcopy(log)
            broken[idx][key] = value
            with self.assertRaises(ValueError):
                launch.result(broken, meta, 1)
        with self.assertRaises(ValueError):
            launch.result(log[:-1], meta, 1)
        with self.assertRaises(ValueError):
            launch.result(log, dict(meta, control_exit_code=1), 1)

    def test_no_steps_never_moves_and_blocked_does_not_claim_completion(self):
        rt, move = Mock(), Mock()
        with patch.object(controller, "decision", return_value=dict(action=None, frontiers=1,
                                                                    area_m2=2., reason="unreachable")):
            controller.explore(rt, 0, 3, move=move)
            rt.wait.assert_called_once_with(3)
            with self.assertRaises(RuntimeError):
                controller.explore(rt, 2, 3, move=move)
        move.assert_not_called()
        rt.save.assert_called_once()

    def test_stalled_map_aborts_loop(self):
        rt = Mock()
        rt.slam.pose = (0., 0., 0.)
        move = Mock(return_value={"action": "forward"})
        with patch.object(controller, "decision", return_value=dict(action="forward", area_m2=5., goal=[3., 0.])), \
                self.assertRaisesRegex(RuntimeError, "六段"):
            controller.explore(rt, 10, 0, move=move)
        self.assertEqual(move.call_count, 6)
        rt.save.assert_not_called()

    def test_turn_requires_matching_motion_and_front_camera(self):
        events = receipt("turn-right")
        events[1]["delta_xy_m_yaw_rad"] = [0., 0., -.10]
        with self.assertRaises(RuntimeError):
            controller.verify_step(events, "turn-right")
        events.insert(2, dict(event="control_visual_motion", action="turn-right", reliable=True, consistent=True))
        controller.verify_step(events, "turn-right")
        events[1]["delta_xy_m_yaw_rad"][2] = +.1
        with self.assertRaises(RuntimeError):
            controller.verify_step(events, "turn-right")
        events[1]["stopped"] = False
        with self.assertRaises(RuntimeError):
            controller.verify_step(events, "turn-right")

    def test_step_limits(self):
        self.assertIn("0.800000", controller.step_command(dict(action="forward", step_m=.08), Path("x")))
        self.assertIn("0.600000", controller.step_command(dict(action="turn-right", turn_rad=-.15), Path("x")))
        for choice in (dict(action="forward", step_m=.12), dict(action="turn-left", turn_rad=-.2),
                       dict(action="forward", step_m=float("nan")), dict(action="backward")):
            with self.assertRaises(ValueError):
                controller.step_command(choice, Path("x"))

    def test_stop_reaches_both_supervisors_between_steps(self):
        prefix = "\0go2-test-" + uuid4().hex
        with patch.object(session, "CANCEL", prefix+"1"), patch.object(session, "EXPLORE_CANCEL", prefix+"2"), \
                socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as supervisor, patch.object(session, "emit"):
            supervisor.bind(session.EXPLORE_CANCEL)
            supervisor.settimeout(.2)
            self.assertTrue(session.notify_stop())
            self.assertEqual(supervisor.recv(4), b"STOP")
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as step:
                step.bind(session.CANCEL)
                step.settimeout(.2)
                self.assertTrue(session.notify_stop())
                self.assertEqual(supervisor.recv(4), b"STOP")
                self.assertEqual(step.recv(4), b"STOP")

    def test_controller_lease_survives_subprocess_and_replanning(self):
        name = "fixture" + uuid4().hex
        with tempfile.TemporaryDirectory() as tmp, drive.claim_owner(name) as owner:
            driver = Path(tmp) / "test-driver"
            driver.write_text(f"""#!{sys.executable}
import os, sys, json, socket
assert str(os.getppid()) == os.environ["GO2_RECORDER_PID"]
assert socket.socket(fileno=int(os.environ['GO2_EXPLORE_OWNER_FD'])).getsockname().endswith({name!r}.encode())
assert sys.argv[1:5] == ['forward', '--seconds', '0.800000', '--events-out']
with open(sys.argv[5], 'x') as log:
    for e in {receipt()!r}: print(json.dumps(e),file=log)
""")
            driver.chmod(0o700)
            runtime = Mock(session=Path(tmp), owner=owner)
            with patch.object(controller, "DRIVER", driver), patch.object(controller, "inspect_graph"), \
                    patch.object(controller, "check_idle"):
                event = controller.execute_step(runtime, dict(action="forward", step_m=.08), 1)
            self.assertTrue(event["stopped"])
            with self.assertRaises(RuntimeError):
                drive.claim_owner(name)
            with patch.dict(os.environ, GO2_EXPLORE_OWNER_FD=str(os.dup(owner.fileno())),
                            GO2_RECORDER_PID=str(os.getppid())), drive.claim_owner(name) as inherited:
                self.assertEqual(owner.getsockname(), inherited.getsockname())

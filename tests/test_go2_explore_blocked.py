"""Offline ledger tests for archiving an interrupted route after verified stops."""
import unittest

from scripts.go2.explore import archive, launch


def ledger(n=2, reason="unreachable"):
    meta = dict(session_id="abc", map_id="hall", session_type="exploration",
                map_ref=dict(map_id="hall", observed=dict(mode="mapping", map_id="hall", generation=2)),
                topics=dict(map="/grid", map_pose="/pose"), control_exit_code=0,
                motion_source="explore" if n else None, stop_reason="mapping_finished",
                capture_start_ns=1, capture_end_ns=100)
    events = []

    def emit(event, **data):
        events.append(dict(event=event, timestamp_ns=1+len(events)*10,
                           session_id="abc", run_id="abc", map_id="hall", **data))

    emit("exploration_started", step_limit=launch.EXPLORE_ALL, strategy="frontier_greedy")
    for i in range(n):
        emit("frontier_plan", step=i, action="forward")
        start = events[-1]["timestamp_ns"] + 1
        delta = [.04, 0., 0.]
        control = [
            dict(event="control_step_started", action="forward", timestamp_ns=start),
            dict(event="control_step_stopped", action="forward", timestamp_ns=start+1,
                 sdk_stop_ack=True, stopped=True, move_seen=True, sdk_exit=0, delta_xy_m_yaw_rad=delta),
            dict(event="control_finished", action="forward", timestamp_ns=start+2, status="PASS"),
        ]
        emit("exploration_step", step=i+1, action="forward", control=control, stopped=True,
             sdk_stop_ack=True, delta_xy_m_yaw_rad=delta)
    final = dict(reason=reason, area_m2=5., frontiers=0 if reason == "no_frontiers" else 3)
    emit("frontier_plan", step=n, action=None, **final)
    emit("map_saved", generation=2)
    emit("exploration_finished", steps=n, status="BLOCKED", **final)
    return events, meta


class BlockedRun(unittest.TestCase):
    def test_partial_archive_preserves_steps_and_does_not_claim_completion(self):
        for reason in ("unsafe_start", "unreachable", "blocked_step", "no_free_space",
                       "small_frontiers", "scan_exhausted", "clearance_blocked"):
            with self.subTest(reason=reason):
                events, meta = ledger(reason=reason)
                init = meta["init_map"] = launch.result(events, meta, launch.EXPLORE_ALL)
                self.assertEqual((init["status"], init["steps"], init["reason"]), ("BLOCKED", 2, reason))
                self.assertEqual(archive._identity(meta)["map_id"], "hall")
                with self.assertRaises(ValueError):
                    archive._identity(dict(meta, motion_source=None))
                with self.assertRaises(ValueError):
                    launch.result(events, dict(meta, motion_source=None), launch.EXPLORE_ALL)
                events[-1]["status"] = "PASS"
                with self.assertRaises(ValueError):
                    launch.result(events, meta, launch.EXPLORE_ALL)

    def test_no_motion_is_a_different_outcome(self):
        for reason in ("no_frontiers", "confirmation_required"):
            events, meta = ledger(0, reason)
            init = meta["init_map"] = launch.result(events, meta, launch.EXPLORE_ALL)
            archive._identity(meta)
            self.assertEqual(init["steps"], 0)
            events, meta = ledger(1, reason)
            with self.assertRaises(ValueError):
                launch.result(events, meta, launch.EXPLORE_ALL)
            with self.assertRaises(ValueError):
                archive._identity(dict(meta, init_map=dict(init, steps=1)))

    def test_invalid_terminal_outcomes(self):
        for reason in ("visited", "step_limit", "timeout", "cancelled", "driver_failed"):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                launch.result(*ledger(reason=reason), launch.EXPLORE_ALL)
        for index, key, value in ((-3, "action", "turn-left"), (-3, "reason", "unsafe_start"),
                                  (-2, "generation", 1), (-1, "steps", 1)):
            events, meta = ledger()
            events[index][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                launch.result(events, meta, launch.EXPLORE_ALL)
        events, meta = ledger()
        events[0]["step_limit"] = 2
        with self.assertRaises(ValueError):
            launch.result(events, meta, 2)

    def test_both_steps_still_require_parked_sdk_receipts_and_bounded_times(self):
        for index in (2, 4):
            for key, value in (("sdk_stop_ack", False), ("stopped", False), ("move_seen", False),
                               ("sdk_exit", 1), ("timestamp_ns", 99), ("delta_xy_m_yaw_rad", [0., 0., 0.])):
                events, meta = ledger()
                events[index]["control"][1][key] = value
                with self.subTest(index=index, field=key), self.assertRaises((ValueError, RuntimeError)):
                    launch.result(events, meta, launch.EXPLORE_ALL)

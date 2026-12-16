"""Synthetic checks for local observation turns. No ROS / SDK."""
import math
import time
import unittest
from unittest.mock import Mock, patch

from scripts.go2.explore import controller
from scripts.go2.explore.launch import EXPLORE_ALL
from scripts.go2.explore.slam import Slam
try:
    import numpy as np
    from scripts.go2.explore.planner import plan
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires numpy")
class SweptEnvelope(unittest.TestCase):
    def setUp(self):
        self.grid = np.zeros((141,141), np.int8)
        self.grid[:10, :] = self.grid[-10:, :] = -1
        self.grid[74,81] = 100  # +.55 m forward, +.20 m left

    def choose(self, origin=None, rescan=True):
        return plan(self.grid, .05, (-3.525,-3.525), (0,0,0),
                    rescan=rescan, confirmed_origin=origin)

    def test_forward_left_corner_allows_only_left_pivot(self):
        self.assertIsNone(self.choose(rescan=False)["action"])
        choice = self.choose()
        self.assertEqual(choice["action"], "turn-left")
        self.assertEqual(choice["reason"], "observation_turn")
        self.assertAlmostEqual(choice["turn_rad"], .15)
        self.assertIsNone(choice["goal"])
        self.grid = np.flip(self.grid, axis=0)
        self.assertEqual(self.choose()["action"], "turn-right")

    def test_hit_or_unknown_in_front_and_rear_hits_always_veto(self):
        for x, value in ((79,100), (79,-1), (61,100), (68,100)):
            self.grid[70,x] = value
            self.assertIsNone(self.choose((0,0,0))["action"])
            self.grid[70,x] = 0

    def test_rear_confirmation_cannot_travel_with_robot(self):
        self.grid[:, :67] = -1
        self.assertIsNone(self.choose()["action"])
        self.assertIsNone(self.choose((.08,0,0))["action"])
        self.assertEqual(self.choose((0,0,0))["action"], "turn-left")
        self.grid[70,61] = 100
        self.assertIsNone(self.choose((0,0,0))["action"])


class Recovery(unittest.TestCase):
    def test_blocked_forward_is_rechecked_without_dispatch(self):
        rt, move = Mock(), Mock()
        rt.slam.pose = [0., 0., 0.]
        rt.slam.check_clearance.side_effect = RuntimeError("near")
        choice = dict(action="forward", reason="advance", step_m=.08,
                      area_m2=2., frontiers=1, goal=[1., 0.])
        with patch.object(controller, "decision", return_value=choice):
            controller.explore(rt, EXPLORE_ALL, 3, move=move)
        move.assert_not_called()
        self.assertEqual(rt.refresh.call_count, 2)
        self.assertEqual(rt.slam.check_clearance.call_count, 3)
        self.assertEqual(rt.emit.call_args.kwargs["reason"], "clearance_blocked")

    def test_only_freshly_replanned_direction_is_dispatched(self):
        rt, move = Mock(), Mock(return_value={"action": "turn-left"})
        rt.slam.pose = [0., 0., 0.]
        rt.slam.check_clearance.side_effect = [RuntimeError("near"), None]
        forward = dict(action="forward", reason="advance", area_m2=2.,
                       frontiers=1, goal=[1., 0.])
        turn = dict(forward, action="turn-left", reason="align")
        done = dict(action=None, reason="no_frontiers", area_m2=3., frontiers=0)
        with patch.object(controller, "decision", side_effect=[forward, turn, done]):
            controller.explore(rt, EXPLORE_ALL, 3, move=move)
        move.assert_called_once()
        self.assertEqual(move.call_args.args[1]["action"], "turn-left")
        self.assertEqual(move.call_args.args[1]["reobservations"], 1)
        self.assertEqual(rt.emit.call_args.kwargs["status"], "PASS")

    def test_raw_hit_veto_and_stale(self):
        slam = Slam(None, "/go2_init_test")
        now = time.monotonic()
        with self.assertRaises(RuntimeError):
            slam.check_clearance("turn-left")
        slam._near.extend((now, {"turn-left": r}) for r in (.61,.57,.62))
        with self.assertRaisesRegex(RuntimeError, "近场"):
            slam.check_clearance("turn-left")

    def test_reobserve_and_no_blind_retry(self):
        rt, move = Mock(), Mock()
        rt.slam.pose = [0.,0.,0.]
        rt.slam.check_clearance.side_effect = RuntimeError("near obstacle")
        stop = dict(action=None, reason="unsafe_start", area_m2=2., frontiers=2)
        pivot = dict(stop, action="turn-left", reason="observation_turn", goal=None)
        with patch.object(controller,"decision",side_effect=[stop,stop,pivot]):
            controller.explore(rt, EXPLORE_ALL, 3, move=move)
        move.assert_not_called()
        self.assertEqual(rt.refresh.call_count, 2)
        rt.emit.assert_called_with("exploration_finished", status="BLOCKED", steps=0,
                                   reason="clearance_blocked",area_m2=2.,frontiers=2)

    def test_two_turn_limit_and_partial_save(self):
        rt, move = Mock(), Mock(return_value={"action":"turn-left"})
        rt.slam.pose = [0.,0.,0.]
        def decision(*args, **kw):
            if kw.get("rescan"):
                return dict(action="turn-left", reason="observation_turn", area_m2=2., frontiers=2, goal=None)
            return dict(action=None, reason="unsafe_start", area_m2=2., frontiers=2)
        with patch.object(controller, "decision", side_effect=decision):
            controller.explore(rt, EXPLORE_ALL, 3, move=move)
        self.assertEqual(move.call_count, 2)
        rt.save.assert_called_once()
        rt.emit.assert_called_with("exploration_finished", status="BLOCKED", steps=2,
                                   reason="unsafe_start",area_m2=2.,frontiers=2)

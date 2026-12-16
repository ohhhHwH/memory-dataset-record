"""Synthetic, actuator-free regression tests for the GO2 frontier planner."""
import json
import math
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from scripts.go2.explore.planner import plan


@unittest.skipIf(np is None, "NumPy required")
class FrontierPlanner(unittest.TestCase):
    def setUp(self):
        # 8 by 6 m, robot at the origin, eastern edge yet to be seen.
        self.grid = np.zeros((120, 160), np.int8)
        self.grid[:, 120:] = -1

    def decide(self, pose=(0, 0, 0), visited=()):
        before = self.grid.copy()
        out = plan(self.grid, .05, (-2, -3), pose, visited=visited)
        np.testing.assert_array_equal(before, self.grid)
        json.dumps(out, allow_nan=False)
        self.assertLessEqual(abs(out["turn_rad"]), .2)
        self.assertTrue(0 <= out["step_m"] <= .08)
        if out["action"]:
            self.assertEqual(out["path"][0], list(pose[:2]))
            self.assertEqual(out["path"][-1], out["goal"])
        return out

    def test_frontier_and_standoff_in_map_frame(self):
        result = self.decide()
        self.assertEqual(result["action"], "forward")
        self.assertAlmostEqual(result["area_m2"], 36)
        self.assertEqual(result["frontiers"], 1)
        self.assertAlmostEqual(result["frontier"][0], 3.975)
        self.assertGreater(result["goal"][0], 2.9)
        self.assertLess(result["goal"][0], 3.4)
        next_goal = self.decide(visited=[result["goal"]])["goal"]
        if next_goal:
            self.assertGreater(math.dist(result["goal"], next_goal), .25)

    def test_turn_sign(self):
        for direction, sign in (("turn-left", 1), ("turn-right", -1)):
            result = self.decide((0, 0, -sign * math.pi/2))
            self.assertEqual(result["action"], direction)
            self.assertAlmostEqual(result["turn_rad"], sign*.2)
            self.assertEqual(result["step_m"], 0.)

    def test_unknown_rear_and_start_can_depart_straight(self):
        self.grid[:, :40] = -1
        self.grid[56:64, 40:46] = -1
        result = self.decide()
        self.assertEqual(result["action"], "forward")
        self.assertGreater(result["frontier"][0], 3.)
        # Unknown in the new swept path cannot inherit the start exception.
        self.grid[59, 53] = -1
        self.assertIsNone(self.decide()["action"])

    def test_no_blind_turn(self):
        self.grid[:, :40] = -1
        self.assertIsNone(self.decide((0, 0, math.pi/2))["action"])

    def test_forward_scan_sector_needs_observed_new_ground(self):
        y, x = np.ogrid[:120, :160]
        x, y = (x-39.5)*.05, (y-59.5)*.05
        distance = np.hypot(x, y)
        sector = np.abs(np.arctan2(y, x)) < math.pi/3
        self.grid[:] = np.where(sector & (distance < 3) & (distance > .22), 0, -1)
        self.assertEqual(self.decide()["action"], "forward")
        # One unknown or occupied cell under the front corner stops the route.
        for value in (-1, 100):
            self.grid[65, 49] = value
            self.assertIsNone(self.decide()["action"])

    def test_real_obstacle_under_robot_is_never_overwritten(self):
        self.grid[60, 39] = 100
        self.assertEqual(self.decide()["reason"], "unsafe_start")

    def test_closed_wall_and_narrow_opening_are_unreachable(self):
        self.grid[:, 80] = 100
        for gap in (0, 10):
            self.grid[60-gap:60+gap, 80] = 0
            result = self.decide()
            self.assertGreater(result["frontiers"], 0)
            self.assertEqual(result["reason"], "unreachable")
            self.assertIsNone(result["action"])

    def test_path_goes_around_wall_with_clearance(self):
        self.grid[:72, 80] = 100
        result = self.decide()
        self.assertEqual(result["action"], "turn-left")
        self.assertGreater(result["goal"][0], 2.)
        for a, b in zip(result["path"], result["path"][1:]):
            for x, y in np.linspace(a, b, 60):
                # Distance to the occupied rectangle x=[2, 2.05], y <= .6.
                self.assertGreaterEqual(math.hypot(max(2-x, 0, x-2.05), max(0, y-.6)), .58)

    def test_visited_frontier_does_not_hide_an_unreachable_one(self):
        self.grid[:, 76] = 100
        self.grid[56:65, 70:73] = -1
        result = self.decide()
        self.assertEqual(result["frontiers"], 2)
        self.assertIsNotNone(result["goal"])
        remaining = self.decide(visited=[result["goal"]])
        self.assertEqual(remaining["reason"], "unreachable")

    def test_replan_after_each_synthetic_observation(self):
        x, yaw, area = 0., -.6, 0.
        for _ in range(12):
            self.grid[:, :120+int(x/.05)] = 0
            result = self.decide((x, 0., yaw))
            self.assertIn(result["action"], ("forward", "turn-left"))
            self.assertGreaterEqual(result["area_m2"], area)
            area = result["area_m2"]
            yaw += result["turn_rad"]
            x += result["step_m"]*math.cos(yaw)
        self.assertGreater(x, .6)
        self.assertGreater(area, 36.)

    def test_fully_known_and_unobserved_are_distinct(self):
        for value, reason in ((0, "no_frontiers"), (-1, "no_free_space")):
            self.grid.fill(value)
            result = self.decide()
            self.assertIsNone(result["action"])
            self.assertEqual(result["reason"], reason)
        self.assertEqual(self.decide((-2.001, 0, 0))["reason"], "unsafe_start")

    def test_bad_inputs(self):
        for data, res, pose in [(np.empty((0, 2)), .1, (0, 0, 0)),
                                (np.zeros(2), .1, (0, 0, 0)),
                                (self.grid, 0, (0, 0, 0)),
                                (self.grid, math.inf, (0, 0, 0)),
                                (self.grid, .1, (0, 0, math.nan)),
                                (np.array([[101]]), .1, (0, 0, 0)),
                                (np.array([[math.nan]]), .1, (0, 0, 0))]:
            with self.assertRaises(ValueError):
                plan(data, res, (0, 0), pose)


if __name__ == "__main__":
    unittest.main()

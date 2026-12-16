"""Offline frontiers and pose samples. No ROS graph or SDK processes."""
import math
import unittest
from unittest.mock import Mock, patch

from scripts.go2.explore import controller


def route(pose, *, goal=(4., 0.), via=None):
    path = [pose[:2], goal] if via is None else [pose[:2], via, goal]
    return dict(action="forward", path=path, frontier=(goal[0]+.8, goal[1]),
                goal=goal, area_m2=10., frontiers=1)


class ExploreProgress(unittest.TestCase):
    def test_full_exploration_turns_around_and_traverses_known_corridor(self):
        runtime = Mock()
        # Turn through pi, then walk toward a reachable frontier for >6 steps.
        poses = [(0., 0., math.pi-i*math.pi/16) for i in range(17)]
        poses.extend((i*.05, 0., 0.) for i in range(1, 21))
        runtime.slam.pose = poses[0]
        plans = [dict(route(p), action="turn-right" if p[2] else "forward") for p in poses[:-1]]
        plans.append(dict(action=None, reason="no_frontiers", frontiers=0, area_m2=10.))

        def move(rt, choice, step):
            rt.slam.pose = poses[step]
            return dict(action=choice["action"])

        with patch.object(controller, "decision", side_effect=plans):
            controller.explore(runtime, controller.EXPLORE_ALL, 3., move=move)
        self.assertEqual(runtime.refresh.call_count, 36)
        runtime.save.assert_called_once()

    def test_dogleg_gets_closer_by_route_not_straight_line(self):
        progress = controller._Progress()
        for i in range(12):
            pose = (0., i*.05, math.pi/2)
            progress.check(i, pose, route(pose, via=(0., 1.)))

    def test_stalled_robot_cannot_gain_from_a_changing_plan(self):
        progress = controller._Progress()
        pose = (0., 0., 0.)
        with self.assertRaisesRegex(RuntimeError, "六段"):
            for i in range(10):
                progress.check(i, pose, route(pose, via=(1., 2.-i*.2)))
        self.assertEqual(i, 6)

    def test_goals_switching_does_not_reset_stall_counter(self):
        progress = controller._Progress()
        pose = (0., 0., 0.)
        with self.assertRaisesRegex(RuntimeError, "六段"):
            for i in range(10):
                progress.check(i, pose, route(pose, goal=(4., (-1.)**i)))
        self.assertEqual(i, 6)

    def test_returning_to_same_distance_or_heading_is_not_progress(self):
        for position in ((.06, 0., 0.), (0., 0., .2)):
            with self.subTest(position=position):
                progress = controller._Progress()
                with self.assertRaisesRegex(RuntimeError, "六段"):
                    for i in range(10):
                        pose = position if i % 2 == 0 else (0., 0., 0.)
                        progress.check(i, pose, route(pose))
                self.assertEqual(i, 7 if position[2] else 6)

    def test_wraps_yaw_at_pi_without_mistaking_oscillation_for_progress(self):
        progress = controller._Progress()
        with self.assertRaisesRegex(RuntimeError, "六段"):
            for i in range(10):
                pose = (0., 0., (math.pi-.1)*(-1)**i)
                progress.check(i, pose, route(pose, goal=(-3., 0.)))
        self.assertEqual(i, 6)

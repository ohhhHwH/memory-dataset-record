"""Drive the actual Explore mission and Nav2 through two doorways."""
from array import array
import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import socket
import time
from types import SimpleNamespace

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32

from go2_nav2_e2e import Room
from scripts.go2.explore.mission import navigate_frontiers
from scripts.go2.explore.nav2 import launch_nav2
from scripts.go2.explore.planner import sweep_clear
from scripts.go2.explore.search import Search
from scripts.go2.control.guard import Obstructed, check_arc, check_range, cloud_ranges, tracking_action


class Rooms(Room):
    def __init__(self, strategy, narrow=False):
        self.search = Search(strategy)
        self.events = []
        self.args = SimpleNamespace(confirm_clear=True, observe=.6)
        self.owner = object()
        self.doors = [1., 3.1]
        self.half_opening = .42 if narrow else .5
        super().__init__()
        # Simulate the observed lack of response to low commands. These
        # thresholds describe this fixture, not the GO2's firmware.
        self.drive_deadband = .075
        self.pivot_deadband = .10

    @property
    def pose(self):
        return self.x, self.y, self.yaw

    def map(self):
        grid = OccupancyGrid()
        grid.header.frame_id = "map"
        grid.header.stamp = self.node.get_clock().now().to_msg()
        grid.info.width, grid.info.height = 144, 64
        grid.info.resolution = .05
        grid.info.origin.position.x, grid.info.origin.position.y = -1.2, -1.6
        grid.info.origin.orientation.w = 1.
        y, x = np.indices((64, 144))
        data = np.zeros(x.shape, np.int8)
        data[(x == 0) | (x == 143) | (y == 0) | (y == 63)] = 100
        for door in self.doors:
            data[(x == round((door+1.2)/.05)) & (np.abs((y+.5)*.05-1.6) > self.half_opening)] = 100
        # Reveal the next room behind each door only after crossing its sill.
        for door in self.doors:
            if self.x < door+.12:
                data[(x+.5)*.05-1.2 > door+1.55] = -1
                break
        grid.data = array("b", data.tobytes())
        self.grid = grid
        self.grid_pub.publish(grid)

    def laser_ranges(self, msg):
        angles = self.yaw+msg.angle_min+np.arange(720)*msg.angle_increment
        u, v = np.cos(angles), np.sin(angles)
        with np.errstate(divide="ignore", invalid="ignore"):
            ranges = np.minimum((np.where(u > 0, 5.95, -1.15)-self.x)/u,
                                (np.where(v > 0, 1.55, -1.55)-self.y)/v)
            for door in self.doors:
                t = (door-self.x)/u
                mask = (t > 0) & (np.abs(self.y+t*v) >= self.half_opening)
                ranges[mask] = np.minimum(t[mask], ranges[mask])
        a = angles-self.yaw
        xyz = np.column_stack((ranges*np.cos(a), ranges*np.sin(a), np.zeros(len(a))))
        self.nearby = []
        self.near = cloud_ranges(create_cloud_xyz32(msg.header, xyz.tolist()), nearby=self.nearby)
        return ranges.tolist()

    def tick(self):
        super().tick()
        self.search.track(self.pose)

    def check(self):
        assert abs(self.y) < 1.3
        for door in self.doors:
            if abs(self.x-door) < .4:
                assert abs(self.y)+.25 < self.half_opening, self.pose

    def review_motion(self, pose):
        self.check()
        return False

    def wait(self, seconds):
        until = time.monotonic()+seconds
        while time.monotonic() < until:
            self.tick()

    def refresh(self):
        self.map()
        self.wait(.6)

    def save(self):
        self.check()

    def emit(self, event, **values):
        self.events.append((event, values))
        print(event, values, flush=True)

    def send(self, v, w):
        self.check()
        if v or w:
            check_range(self.near, tracking_action(v, w))
            check_arc(self.nearby, v, w)
        if (v or w) and not sweep_clear(self.grid, self.pose, v, w):
            raise Obstructed("doorway collision")
        super().send(v, w)

    @contextmanager
    def stream(self):
        x, y, yaw = self.pose
        start, moves = time.time_ns(), self.moves
        try:
            yield self
        finally:
            self.v = self.w = 0.
        dx, dy = self.x-x, self.y-y
        c, s = math.cos(yaw), math.sin(yaw)
        self.receipt = dict(start_ns=start, stop_ns=time.time_ns(), commands=self.moves-moves,
                            stopped=True, sdk_stop_ack=True, sdk_exit=0, move_seen=self.moves > moves,
                            delta_xy_m_yaw_rad=[dx*c+dy*s, dy*c-dx*s, math.remainder(self.yaw-yaw, math.tau)])


def main():
    assert Path("/.dockerenv").exists() and {n for _, n in socket.if_nameindex()} == {"lo"}
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=("frontier_greedy", "mrtsp"), default="frontier_greedy")
    parser.add_argument("--narrow", action="store_true")
    parser.add_argument("--initial-sweep", action="store_true")
    args = parser.parse_args()
    rclpy.init(args=[])
    room = Rooms(args.strategy, args.narrow)
    room.args.initial_sweep = args.initial_sweep
    try:
        with launch_nav2(room) as nav:
            assert not room.node.count_publishers("/cmd_vel")
            navigate_frontiers(room, nav, room)
            end = room.events[-1][1]
            assert end["status"] == "PASS" and end["goals_reached"] >= 2 and room.x > 3.22
            if args.initial_sweep:
                plans = [v for e, v in room.events if e == "frontier_plan"]
                assert [v["quarter"] for v in plans if v.get("initial_sweep")] == [1, 2, 3, 4]
                assert plans[4]["reason"] == "frontier"
            if args.strategy == "mrtsp":
                assert any(v.get("close") for _, v in room.events)
            assert any(e == "frontier_plan" and v["costmap_used"] for e, v in room.events)
            assert len(room.search.trail) > 10
            goal = [room.x, room.y, room.yaw+math.pi/2]
            sweep = nav.navigate(goal, room, timeout=15.)
            print("Nav2 observation turn", sweep)
            assert sweep["outcome"] == "reached" and abs(room.yaw-goal[2]) < .2
    finally:
        room.node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

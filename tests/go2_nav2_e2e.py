"""Real Nav2 on a synthetic ROS graph, no SDK and no external network."""
from contextlib import contextmanager
import math
from pathlib import Path
import socket
import time

import rclpy
from nav_msgs.msg import OccupancyGrid, Odometry, Path as Route
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage

from scripts.go2.explore.nav2 import launch_nav2
from scripts.go2.explore.slam import _transform
from scripts.go2.control.guard import Obstructed


class Room:
    namespace = "/go2_init_testnav"

    def __init__(self):
        self.slam = self
        self.node = n = rclpy.create_node("go2_sim", namespace=self.namespace)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.grid_pub = n.create_publisher(OccupancyGrid, "navigation_grid", qos)
        self.tf = n.create_publisher(TFMessage, "tf", 100)
        self.odom = n.create_publisher(Odometry, "odom", 10)
        self.scan = n.create_publisher(LaserScan, "scan", 5)
        self.paths = []
        n.create_subscription(Route, "plan", self.paths.append, 10)
        self.x = self.y = self.yaw = self.v = self.w = 0.
        self.last = time.monotonic()
        self.moves = 0
        self.pivot_deadband = 0.
        self.drive_deadband = 0.
        self.pivots = []
        self.veto = False
        self.obstacle = False
        self.nearest = math.inf
        n.create_timer(.033, self.sensors)
        n.create_timer(.5, self.map)
        self.map()

    def map(self):
        grid = OccupancyGrid()
        grid.header.frame_id = "map"
        grid.header.stamp = self.node.get_clock().now().to_msg()
        grid.info.width, grid.info.height = 200, 160
        grid.info.resolution = .05
        grid.info.origin.position.x, grid.info.origin.position.y = -4., -4.
        grid.info.origin.orientation.w = 1.
        grid.data = [0]*32000
        self.grid_pub.publish(grid)

    def sensors(self):
        now = time.monotonic()
        dt, self.last = min(.1, now-self.last), now
        self.x += dt*self.v*math.cos(self.yaw)
        self.y += dt*self.v*math.sin(self.yaw)
        self.yaw += dt*self.w
        if self.x > .08:
            self.obstacle = True
        stamp = self.node.get_clock().now().to_msg()
        self.tf.publish(_transform(stamp, "map", "odom"))
        self.tf.publish(_transform(stamp, "odom", "base_link", self.x, self.y, self.yaw))
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id, odom.child_frame_id = stamp, "odom", "base_link"
        odom.pose.pose.position.x, odom.pose.pose.position.y = self.x, self.y
        odom.pose.pose.orientation.w = math.cos(self.yaw/2)
        odom.pose.pose.orientation.z = math.sin(self.yaw/2)
        odom.twist.twist.linear.x, odom.twist.twist.angular.z = self.v, self.w
        self.odom.publish(odom)
        msg = LaserScan()
        msg.header.stamp, msg.header.frame_id = stamp, "base_link"
        msg.angle_min, msg.angle_increment = -math.pi, math.tau/720
        msg.angle_max = math.pi-msg.angle_increment
        msg.range_min, msg.range_max = .22, 12.
        msg.ranges = self.laser_ranges(msg)
        self.scan.publish(msg)

    def laser_ranges(self, msg):
        ranges = [3.5]*720
        if self.obstacle:
            dx, dy = 1.25-self.x, -.12-self.y
            self.nearest = min(self.nearest, math.hypot(dx, dy))
            for i in range(720):
                angle = msg.angle_min+i*msg.angle_increment+self.yaw
                a = dx*math.cos(angle)+dy*math.sin(angle)
                b = dx*math.sin(angle)-dy*math.cos(angle)
                if a > 0 and abs(b) < .12:
                    ranges[i] = a-math.sqrt(.12**2-b*b)
        return ranges

    def tick(self):
        rclpy.spin_once(self.node, timeout_sec=.01)

    @contextmanager
    def stream(self):
        try:
            yield self
        finally:
            self.v = self.w = 0.
            self.receipt = dict(stopped=True)

    def send(self, v, w):
        assert 0 <= v <= .25 and abs(w) <= .40
        if self.veto:
            raise Obstructed("simulated veto")
        self.moves += 1
        if 0. < v < self.drive_deadband:
            v = w = 0.
        if not v and w:
            self.pivots.append(w)
            if abs(w) < self.pivot_deadband:
                w = 0.
        self.v, self.w = v, w


def main():
    assert Path("/.dockerenv").exists() and {n for _, n in socket.if_nameindex()} == {"lo"}
    rclpy.init()
    room = Room()
    try:
        with launch_nav2(room) as nav:
            assert not room.node.count_publishers("/cmd_vel")
            room.veto = True
            first = nav.navigate([2.4, 0., 0.], room, 6.)
            assert first["outcome"] == "blocked" and first["stopped"] and not room.moves, first
            room.veto = False
            result = nav.navigate([2.4, 0., 0.], room, 55.)
            print("Nav2", result, "commands", room.moves, "plans", len(room.paths),
                  "pose", room.x, room.y, room.yaw, "clearance", room.nearest-.12)
            assert result["outcome"] == "reached" and room.moves > 50
            assert math.hypot(room.x-2.4, room.y) < .15 and abs(room.yaw) < .18
            assert room.nearest > .42 and len(room.paths) >= 3
            assert max(abs(p.pose.position.y) for p in room.paths[0].poses) < .1
            assert any(abs(p.pose.position.y) > .35 for path in room.paths for p in path.poses)
            # Model a drive that does not respond to the first two 20 Hz
            # pivot samples. This is a fixture, not a measured GO2 threshold.
            room.pivots.clear()
            room.pivot_deadband = .10
            yaw = room.yaw - math.pi/2
            turn = nav.navigate([room.x, room.y, yaw], room, 15.)
            print("Nav2 pivot from rest", turn, room.pivots[:7], "yaw", room.yaw)
            assert turn["outcome"] == "reached" and abs(room.yaw-yaw) <= .18
            assert abs(room.pivots[0]) <= .041 and min(room.pivots) < -.18
            # Recreate the stalled approach from the field, including the
            # need to realign before the first forward step.
            room.drive_deadband = .075
            room.pivots.clear()
            heading = room.yaw + .36
            x, y = room.x+.85*math.cos(heading), room.y+.85*math.sin(heading)
            move = nav.navigate([x, y, heading], room, 22.)
            print("Nav2 drive from rest", move, "remaining", math.hypot(room.x-x, room.y-y))
            assert move["outcome"] == "reached" and math.hypot(room.x-x, room.y-y) <= .14
            assert room.pivots
    finally:
        room.node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

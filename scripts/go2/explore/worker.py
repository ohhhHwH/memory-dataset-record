"""Run SLAM while the recorder verifies subscriptions. Only its start message enables Explore."""
from contextlib import ExitStack
import argparse
import json
import math
import os
from pathlib import Path
import select
import signal
import socket
import sys
import time

from .controller import explore
from .launch import EVENTS, EXPLORE_ALL
from .slam import Slam
from ..control.session import EXPLORE_CANCEL


class Outputs:
    def __init__(self, node, ns, args):
        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import OccupancyGrid
        from rclpy.qos import DurabilityPolicy, QoSProfile
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map = node.create_publisher(OccupancyGrid, ns + "/occupancy", qos)
        self.pose = node.create_publisher(PoseStamped, ns + "/pose_out", 5)
        identity = dict(map_id=args.map, mode="mapping", generation=args.generation)
        try:
            from map.msg import MapLifecycle
            self.identity = MapLifecycle(**identity)
        except ImportError:
            from std_msgs.msg import String
            self.identity = String(data=json.dumps(identity))
        self.lifecycle = node.create_publisher(type(self.identity), ns + "/lifecycle", qos)
        self.previous = None
        self.last_pose = None

    def publish(self, slam):
        from geometry_msgs.msg import PoseStamped
        if self.previous is not slam.grid:
            self.map.publish(slam.grid)
            self.lifecycle.publish(self.identity)
            self.previous = slam.grid
        if slam.pose_stamp != self.last_pose:
            msg = PoseStamped()
            msg.header.frame_id, msg.header.stamp = "map", slam.pose_stamp
            msg.pose.position.x, msg.pose.position.y, yaw = slam.pose
            msg.pose.orientation.z, msg.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
            self.pose.publish(msg)
            self.last_pose = slam.pose_stamp


class Runtime:
    def __init__(self, args, node, slam, outputs):
        self.args, self.node, self.slam, self.outputs = args, node, slam, outputs
        self.session = None
        self.stop_socket = None
        self.owner = None
        self.cancelled = False
        self.deadline = time.monotonic() + 80
        self.battery = None
        self.reserve = None
        if (getattr(args, "confirm_clear", False)
                and getattr(args, "steps", 0) != EXPLORE_ALL
                and os.getenv("GO2_PAIRED_SWEEP_FLOOR") == "1"):
            from unitree_go.msg import LowState
            from rclpy.qos import QoSProfile, ReliabilityPolicy
            self.reserve = 26
            node.create_subscription(LowState, "/lowstate", self._battery,
                                     QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))

    def _battery(self, msg):
        self.battery = (time.monotonic(), msg.bms_state.soc)

    def review_motion(self):
        # The single-threaded planner can run longer than a lidar period.
        # Drain callbacks and require two new samples before authorizing a step.
        start = time.monotonic()
        pose = self.slam.pose
        while len(self.slam._near) < 2 or self.slam._near[-2][0] <= start:
            if time.monotonic()-start > .6:
                raise RuntimeError("规划后缺少两帧新点云")
            self.tick()
        now = self.slam.pose
        if math.dist(now[:2], pose[:2]) > .01 or abs(math.remainder(now[2]-pose[2], math.tau)) > .025:
            raise RuntimeError("规划后位姿改变，需重规划")
        if self.reserve is not None:
            if not self.battery or time.monotonic()-self.battery[0] > .25:
                raise RuntimeError("电量读数缺失或过期")
            return self.battery[1] <= self.reserve
        return False

    def cancel(self, *_):
        self.cancelled = True

    def check(self):
        if self.stop_socket and select.select([self.stop_socket], [], [], 0)[0]:
            self.cancelled = True
        if self.cancelled or os.getppid() != self.args.parent:
            raise RuntimeError("录制器已退出或已请求取消")
        if time.monotonic() >= self.deadline:
            raise RuntimeError("探索超时")
        self.slam.check()
        if self.session is not None and getattr(self.args, "steps", 0):
            self.slam.check_motion_ready()

    def tick(self):
        import rclpy
        rclpy.spin_once(self.node, timeout_sec=.015)
        self.check()
        if self.slam.pose is not None and self.slam.grid is not None:
            self.outputs.publish(self.slam)

    def wait(self, seconds):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            self.tick()

    def refresh(self):
        # A periodic retransmit of the pre-stop grid is insufficient.
        stopped = self.node.get_clock().now().nanoseconds
        deadline = time.monotonic() + 4
        while not self.slam.updated_since(stopped):
            if time.monotonic() > deadline:
                raise RuntimeError("停车后未收到新点云匹配及对应地图")
            self.tick()

    def emit(self, event, **kwargs):
        entry = dict(event=event, timestamp_ns=time.time_ns(), run_id=self.args.session,
                     map_id=self.args.map, **kwargs)
        with (self.session / EVENTS).open("a", encoding="utf-8") as stream:
            print(json.dumps(entry, ensure_ascii=False, allow_nan=False), file=stream)
        brief = {k: v for k, v in entry.items() if k not in ("control", "path")}
        print("GO2_EXPLORE", json.dumps(brief, ensure_ascii=False), flush=True)

    def save(self):
        self.check()
        self.slam.save(self.session / "map/map")
        self.outputs.publish(self.slam)
        self.emit("map_saved", generation=self.args.generation,
                  leg_returns=self.slam.leg_returns, floor_pairs=self.slam.floor.count if self.slam.floor else 0)
        self.wait(.25)

    def run(self):
        while self.slam.grid is None or self.slam.pose is None:
            self.tick()
        self.args.ready.touch(exist_ok=False)
        while not select.select([sys.stdin], [], [], 0)[0]:
            self.tick()
        message = sys.stdin.readline()
        if not message:
            return  # Recorder only requested a probe, or failed its preflight.
        start = json.loads(message)
        if start.get("start") != self.args.session or not Path(start["path"]).is_dir():
            raise RuntimeError("缺少匹配的录制启动消息")
        self.session = Path(start["path"])
        self.deadline = time.monotonic() + (self.args.timeout if self.args.steps else self.args.observe + 15)
        try:
            if self.args.steps == EXPLORE_ALL and self.args.confirm_clear:
                from .mission import navigate_frontiers
                from .nav2 import launch_nav2
                from ..control.tracking import tracking_driver
                with launch_nav2(self) as nav, tracking_driver(self) as driver:
                    navigate_frontiers(self, nav, driver)
            else:
                explore(self, self.args.steps, self.args.observe, armed=self.args.confirm_clear)
        except Exception as exc:
            self.emit("exploration_finished", status="FAIL", reason=str(exc))
            raise


def main():
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--timeout", type=int, required=True)
    parser.add_argument("--observe", type=float, required=True)
    parser.add_argument("--confirm-clear", action="store_true")
    parser.add_argument("--stop-fd", type=int)
    args = parser.parse_args()
    if (not EXPLORE_ALL <= args.steps <= 50
            or (args.steps != EXPLORE_ALL and bool(args.steps) != args.confirm_clear)
            or (args.stop_fd is not None) != args.confirm_clear
            or args.parent != os.getppid() or not 5 <= args.timeout <= 900):
        parser.error("初始化监督参数无效")
    ns = "/go2_init_" + args.session[:12]
    with ExitStack() as stack:
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        stack.callback(rclpy.shutdown)
        node = rclpy.create_node("go2_init_map", namespace=ns)
        stack.callback(node.destroy_node)
        slam = stack.enter_context(Slam(node, ns, tracking=args.steps == EXPLORE_ALL and args.confirm_clear))
        runtime = Runtime(args, node, slam, Outputs(node, ns, args))
        if args.confirm_clear:
            from ..drive import claim_owner, onboard_interface
            runtime.owner = stack.enter_context(claim_owner(onboard_interface()))
            runtime.stop_socket = stack.enter_context(socket.socket(fileno=args.stop_fd))
            if (runtime.stop_socket.type != socket.SOCK_DGRAM or
                    runtime.stop_socket.getsockname() != EXPLORE_CANCEL.encode()):
                raise RuntimeError("无效的全程取消通道")
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, runtime.cancel)
        runtime.run()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"GO2 建图终止: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)

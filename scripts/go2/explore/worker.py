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
import traceback

from .controller import explore
from .launch import EVENTS, EXPLORE_ALL
from .slam import Slam, StaleMap
from ..control.guard import TRACK_MAX_V
from ..control.session import EXPLORE_CANCEL


def failure(exc):
    """Bare assertions and some native errors have an empty str(exc)."""
    frames = traceback.extract_tb(exc.__traceback__, limit=-1)
    location = ""
    if frames:
        frame = frames[-1]
        location = f"{Path(frame.filename).name}:{frame.lineno} {frame.name}"
    kind = type(exc).__name__
    return dict(reason=str(exc).strip() or f"{kind} {location}".strip(),
                error_type=kind, error_location=location)


class Outputs:
    def __init__(self, node, ns, args):
        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import OccupancyGrid
        from rclpy.qos import DurabilityPolicy, QoSProfile
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map = node.create_publisher(OccupancyGrid, ns + "/occupancy", qos)
        self.navigation = node.create_publisher(OccupancyGrid, ns + "/navigation_grid", qos)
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
            self.map.publish(slam.observed_grid)
            self.navigation.publish(slam.grid)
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
        self.search = None
        self.tracking_active = False
        self.map_recoveries = 0

    def review_motion(self, planned_at=None):
        # Verify the latest sensor samples against the planning snapshot.
        start = time.monotonic()
        revision = self.map_recoveries
        pose = planned_at or self.slam.pose
        while len(self.slam._near) < 2 or self.slam._near[-2][0] <= start:
            if time.monotonic()-start > .6:
                if planned_at is not None and self.slam.tracking and not self.tracking_active:
                    self._recover_map(StaleMap("规划后等待新点云"))
                    return True
                raise RuntimeError("规划后缺少两帧新点云")
            self.tick()
            if revision != self.map_recoveries:
                return True
        now = self.slam.pose
        if self.slam.tracking and self.slam._correction_fault:
            self.refresh()
            return True
        if planned_at is not None:
            # Nav2 computes the path from live TF, so ordinary pose noise does
            # not invalidate an absolute goal. Reuse the arrival tolerances.
            from .mission import arrived
            return not arrived(now, planned_at)
        if math.dist(now[:2], pose[:2]) > .01 or abs(math.remainder(now[2]-pose[2], math.tau)) > .025:
            raise RuntimeError("规划后位姿改变，需重规划")
        return False

    def cancel(self, *_):
        self.cancelled = True

    def _check_task(self):
        if self.stop_socket and select.select([self.stop_socket], [], [], 0)[0]:
            self.cancelled = True
        if self.cancelled or os.getppid() != self.args.parent:
            raise RuntimeError("录制器已退出或已请求取消")
        if time.monotonic() >= self.deadline:
            raise RuntimeError("探索超时")

    def check(self):
        self._check_task()
        try:
            self.slam.check()
        except StaleMap as exc:
            if (self.tracking_active or self.session is None or self.args.steps != EXPLORE_ALL
                    or not self.args.confirm_clear):
                raise
            self._recover_map(exc)
        if self.session is not None and getattr(self.args, "steps", 0):
            self.slam.check_motion_ready()

    def _spin(self):
        import rclpy
        rclpy.spin_once(self.node, timeout_sec=.015)

    def _recover_map(self, cause):
        # No Move is allowed during recovery. Require new sensor evidence,
        # an accepted match and its updated grid, not a cached retransmission.
        print(f"GO2_SLAM_WAIT {cause}", flush=True)
        since = self.node.get_clock().now().nanoseconds
        deadline = time.monotonic() + 4.
        while time.monotonic() < deadline:
            self._check_task()
            self._spin()
            try:
                self.slam.check()
            except StaleMap:
                continue
            if self.slam.updated_since(since):
                self.map_recoveries += 1
                print("GO2_SLAM_RESUMED", self.map_recoveries, flush=True)
                return
        raise StaleMap(f"停车后未恢复建图，{cause}") from cause

    def tick(self):
        self._spin()
        self.check()
        if self.slam.pose is not None and self.slam.grid is not None:
            self.outputs.publish(self.slam)
            if self.search is not None:
                self.search.track(self.slam.pose)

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
        if self.slam.tracking:
            self.slam._correction_fault = None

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
        self.emit("map_saved", generation=self.args.generation, map_recoveries=self.map_recoveries,
                  mid360_points=self.slam.mid360.samples if self.slam.mid360 else 0,
                  map_self_hits=self.slam.map_self_hits,
                  unconfirmed_map_hits=self.slam.unconfirmed_map_hits,
                  isolated_candidates=self.slam.isolated_candidates,
                  isolated_cleared=self.slam.isolated_cleared,
                  body_returns=self.slam.self_filter.body_count,
                  accessory_returns=self.slam.self_filter.accessory_count,
                  leg_returns=self.slam.legs.count, thigh_occlusions=self.slam.legs.occluded_count,
                  floor_pairs=self.slam.floor.count if self.slam.floor else 0)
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
        self.compressed_topic = start.get("compressed_topic")
        if start.get("mid360"):
            from .fusion import Mid360
            mid = self.slam.mid360 = Mid360(start["mid360"])
            if start["topic"]:
                mid.subscribe(self.node, start["topic"], self.slam._cleanup)
            else:
                mid.channel = self.slam._cleanup.enter_context(socket.socket(fileno=self.args.mid360_fd))
                mid.channel.setblocking(False)
        budget = self.args.timeout if self.args.steps else self.args.observe + 15
        self.deadline = time.monotonic()+budget if budget else math.inf
        try:
            if self.args.steps == EXPLORE_ALL:
                from .search import Search
                self.search = Search(self.args.strategy, max_speed=self.args.max_speed)
            if self.args.steps == EXPLORE_ALL and self.args.confirm_clear:
                self.slam.confirmed_odom = self.slam._odom
                self.slam.verified_start_turn = getattr(self.args, "verified_start_turn", False)
                from .mission import navigate_frontiers
                from .nav2 import launch_nav2
                from ..control.tracking import tracking_driver
                with launch_nav2(self) as nav, tracking_driver(self) as driver:
                    navigate_frontiers(self, nav, driver)
            else:
                explore(self, self.args.steps, self.args.observe, armed=self.args.confirm_clear)
        except Exception as exc:
            self.emit("exploration_finished", status="FAIL", **failure(exc))
            raise


def main():
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--resume-prefix", type=Path)
    parser.add_argument("--initial-pose", nargs=3, type=float)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--initial-sweep", action="store_true")
    parser.add_argument("--verified-start-turn", action="store_true")
    start.add_argument("--initial-forward", action="store_true")
    parser.add_argument("--strategy", choices=("frontier_greedy", "mrtsp"), default="frontier_greedy")
    parser.add_argument("--max-speed", type=float, default=TRACK_MAX_V)
    parser.add_argument("--timeout", type=int, required=True)
    parser.add_argument("--observe", type=float, required=True)
    parser.add_argument("--confirm-clear", action="store_true")
    parser.add_argument("--stop-fd", type=int)
    parser.add_argument("--mid360-fd", type=int)
    args = parser.parse_args()
    if (not 0 < args.max_speed <= TRACK_MAX_V or not EXPLORE_ALL <= args.steps <= 50
            or (args.initial_forward and (args.steps != EXPLORE_ALL or not args.confirm_clear))
            or (args.steps != EXPLORE_ALL and bool(args.steps) != args.confirm_clear)
            or (args.stop_fd is not None) != args.confirm_clear
            or args.parent != os.getppid() or args.timeout < (0 if args.steps == EXPLORE_ALL else 1)):
        parser.error("初始化监督参数无效")
    ns = "/go2_init_" + args.session[:12]
    with ExitStack() as stack:
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        stack.callback(rclpy.shutdown)
        if args.steps == EXPLORE_ALL and args.confirm_clear:
            from .nav2 import preload_types
            preload_types()
        node = rclpy.create_node("go2_init_map", namespace=ns)
        stack.callback(node.destroy_node)
        slam = stack.enter_context(Slam(node, ns, tracking=args.steps == EXPLORE_ALL,
                                        resume=args.resume_prefix, initial_pose=args.initial_pose))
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
        print(f"GO2 建图终止: {failure(exc)['reason']}", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(1)

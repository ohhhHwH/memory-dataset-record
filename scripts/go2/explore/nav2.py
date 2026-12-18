"""Private Humble Nav2 stack. Only a confirmed, active goal can feed the SDK."""
from contextlib import contextmanager, ExitStack
import json
import math
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from ..control.camera import StaleCamera
from ..control.guard import (TRACK_ACCEL_V, TRACK_ACCEL_W, TRACK_MAX_V, TRACK_MAX_W,
                             MotionPause, Obstructed, padded_footprint)
from ..control.state import StaleCloud
from .slam import StaleMap

SERVERS = (("nav2_planner", "planner_server"), ("nav2_controller", "controller_server"),
           ("nav2_behaviors", "behavior_server"), ("nav2_bt_navigator", "bt_navigator"),
           ("nav2_lifecycle_manager", "lifecycle_manager"))


def preload_types():
    """Load native ROS types before the SLAM executor starts timing sensor pairs."""
    from nav2_msgs.action import ComputePathToPose, NavigateToPose, Spin
    from rclpy.type_support import check_for_type_support
    from std_srvs.srv import Trigger

    for interface in (ComputePathToPose, NavigateToPose, Spin, Trigger):
        check_for_type_support(interface)


def check_install():
    """Resolve binaries and plugins without launching any ROS nodes."""
    try:
        from ament_index_python.packages import get_package_prefix
        from nav2_msgs.action import NavigateToPose, Spin

        NavigateToPose.Goal()
        Spin.Goal()
        for package, name in SERVERS:
            program = Path(get_package_prefix(package)) / "lib" / package / name
            if not program.is_file():
                raise FileNotFoundError(program)
        for package in ("nav2_behavior_tree", "nav2_costmap_2d", "nav2_navfn_planner", "nav2_smac_planner",
                        "nav2_regulated_pure_pursuit_controller"):
            get_package_prefix(package)
    except (ImportError, LookupError, OSError) as exc:
        raise RuntimeError(f"未找到完整的 Humble Nav2 环境，请检查 ros-humble-navigation2 和 ROS 环境。{exc}") from exc


def velocity(msg, max_speed=TRACK_MAX_V):
    x, w = msg.linear.x, msg.angular.z
    if (not math.isfinite(x) or not math.isfinite(w) or not 0 <= x <= TRACK_MAX_V
            or any(v != 0 for v in (msg.linear.y, msg.linear.z, msg.angular.x, msg.angular.y))):
        raise RuntimeError("Nav2 输出了无效或不支持的速度")
    # Pure pursuit can exceed the yaw limit on tight curves. Scale both
    # components so the curvature and the checked trajectory are preserved.
    ratio = max(1., abs(w) / TRACK_MAX_W, x / max_speed)
    return x / ratio, w / ratio


def pivot_command(command, previous, dt):
    """Ramp only a stationary turn, using the last command we actually sent.

    RPP uses measured yaw speed as its starting point on every tick. At
    standstill this can yield the same tiny first step indefinitely. Never
    amplify its request, change a curve's radius or delay a stop.
    """
    v, w = command
    if v or not w:
        return command
    start = abs(previous) if previous*w > 0 else 0.
    limit = start + TRACK_ACCEL_W * min(.05, max(0., dt))
    return v, math.copysign(min(abs(w), limit), w)


def ramp(command, previous, dt):
    """Scale a curve as a unit. A stop or speed reduction is immediate."""
    v, w = command
    if not v:
        return pivot_command(command, previous[1], dt)
    dt = max(0., min(.05, dt))
    limit = previous[0] + TRACK_ACCEL_V*dt
    angular = (abs(previous[1]) if w*previous[1] > 0 else 0.) + TRACK_ACCEL_W*dt
    factor = min(1., limit/v, angular/abs(w) if w else 1.)
    return v*factor, w*factor


def parameters(folder, ns, max_speed):
    import yaml

    if not 0 < max_speed <= TRACK_MAX_V:
        raise ValueError("探索速度上限无效")
    config = yaml.safe_load((folder/"nav2.yaml").read_text().replace("__NS__", ns)
                            .replace("__PADDED_FOOTPRINT__", json.dumps(padded_footprint()))
                            .replace("__TREE__", str(folder/"navigate.xml")))
    follower = config[ns]["controller_server"]["ros__parameters"]["FollowPath"]
    follower["desired_linear_vel"] = max_speed
    for key in ("min_approach_linear_velocity", "regulated_linear_scaling_min_speed"):
        follower[key] = min(max_speed, follower[key])
    return yaml.safe_dump(config, sort_keys=False)


def _stop(processes):
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        running = [proc for proc in processes if proc.poll() is None]
        if not running:
            break
        for proc in running:
            proc.send_signal(sig)
        until = time.monotonic() + 1.5
        for proc in running:
            try:
                proc.wait(timeout=max(.01, until-time.monotonic()))
            except subprocess.TimeoutExpired:
                pass


@contextmanager
def launch_nav2(runtime):
    import rclpy
    import yaml
    from ament_index_python.packages import get_package_prefix
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import OccupancyGrid
    from nav2_msgs.action import ComputePathToPose, NavigateToPose, Spin
    from rclpy.action import ActionClient
    from rclpy.executors import SingleThreadedExecutor
    from std_srvs.srv import Trigger

    node, ns = runtime.node, runtime.slam.namespace
    folder = Path(__file__).resolve().parent
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="go2-nav-")))
        params = scratch / "nav2.yaml"
        speed = getattr(getattr(runtime, "args", None), "max_speed", TRACK_MAX_V)
        params.write_text(parameters(folder, ns, speed))
        processes = []
        stack.callback(_stop, processes)
        topic = ns + "/tracking_velocity"
        turn_topic = ns + "/spin_velocity"
        if node.count_publishers(topic) or node.count_publishers(turn_topic):
            raise RuntimeError("私有导航速度话题已占用")
        for package, name in SERVERS:
            program = Path(get_package_prefix(package)) / "lib" / package / name
            output = {"controller_server": topic, "behavior_server": turn_topic}.get(name, ns + "/unused_velocity")
            args = [str(program), "--ros-args", "--params-file", str(params),
                    "-r", "__ns:=" + ns, "-r", "/tf:=" + ns + "/tf",
                    "-r", "/tf_static:=" + ns + "/tf_static",
                    "-r", "cmd_vel:=" + output, "-r", "/cmd_vel:=" + output,
                    "--log-level", "warn"]
            processes.append(subprocess.Popen(args, stdin=subprocess.DEVNULL))
        client = ActionClient(node, NavigateToPose, ns + "/navigate_to_pose")
        stack.callback(client.destroy)
        nav = Navigator(runtime, client, processes, topic)
        spin = ActionClient(node, Spin, ns + "/spin")
        stack.callback(spin.destroy)
        nav.spinner = Navigator(runtime, spin, processes, turn_topic, rotating=True)
        # The sensor executor can have dozens of ready callbacks per scan.
        # Give depth-one velocity subscriptions a separate, non-blocking poll
        # on the same thread. Only _follow may consume or forward a command.
        commands = rclpy.create_node("velocity_receiver", namespace=ns, context=node.context,
                                     start_parameter_services=False, enable_rosout=False)
        stack.callback(commands.destroy_node)
        executor = SingleThreadedExecutor(context=node.context)
        stack.callback(executor.shutdown)
        executor.add_node(commands)
        nav.velocity_executor = nav.spinner.velocity_executor = executor
        commands.create_subscription(Twist, turn_topic, nav.spinner.receive, 1)
        follower = yaml.safe_load(params.read_text())[ns]["controller_server"]["ros__parameters"]["FollowPath"]
        nav.alignment = follower["lookahead_dist"], follower["rotate_to_heading_min_angle"]
        nav.planner = ActionClient(node, ComputePathToPose, ns + "/compute_path_to_pose")
        stack.callback(nav.planner.destroy)
        commands.create_subscription(Twist, topic, nav.receive, 1)
        costs = node.create_subscription(OccupancyGrid, ns + "/global_costmap/costmap",
                                         nav.receive_costmap, 1)
        stack.callback(node.destroy_subscription, costs)
        active = node.create_client(Trigger, ns + "/lifecycle_manager/is_active")
        stack.callback(node.destroy_client, active)
        deadline = time.monotonic() + 24
        while time.monotonic() < deadline:
            nav.tick()
            if (active.service_is_ready() and client.server_is_ready() and node.count_publishers(topic)
                    and spin.server_is_ready() and node.count_publishers(turn_topic) >= 2):
                if nav.wait(active.call_async(Trigger.Request()), 3.).success:
                    nav.publisher = nav.publisher_id()
                    nav.spinner.publisher = nav.spinner.publisher_id()
                    yield nav
                    return
        raise RuntimeError("Nav2 未就绪，请检查依赖、TF、地图和生命周期")


class Navigator:
    def __init__(self, runtime, client, processes, topic, *, rotating=False):
        self.rt, self.client, self.processes, self.topic = runtime, client, processes, topic
        self.rotating = rotating
        self.spinner = None
        self.velocity_executor = None
        self.pending = self.publisher = None
        self.enabled = False
        self.costmap = None
        self.planner = None
        self.trace = []
        self.feedback_retry = False
        self.alignment = None
        self.path = []
        self.max_speed = getattr(getattr(runtime, "args", None), "max_speed", TRACK_MAX_V)

    def path_length(self, goal):
        """Use the same planner order as the replanning tree, without arming SDK2."""
        self.path = []
        if self.planner is None or not self.planner.server_is_ready():
            return None
        length = self._probe(goal, "GridBased")
        # A timeout or cancellation is not a path rejection. Do not overlap
        # outstanding action requests or label an untested goal unreachable.
        if length == math.inf:
            return self._probe(goal, "GridFallback")
        return length

    def turn_blocked(self, grid, pose):
        from .planner import turn_touches_obstacle
        return bool(self.path and self.alignment and turn_touches_obstacle(grid, pose, self.path, *self.alignment))

    def _probe(self, goal, planner_id):
        from action_msgs.msg import GoalStatus
        from nav2_msgs.action import ComputePathToPose

        req = ComputePathToPose.Goal()
        req.planner_id = planner_id
        req.goal.header.frame_id = "map"
        req.goal.header.stamp = self.rt.node.get_clock().now().to_msg()
        p, q = req.goal.pose.position, req.goal.pose.orientation
        p.x, p.y = goal[:2]
        q.z, q.w = math.sin(goal[2]/2), math.cos(goal[2]/2)
        handle = self.wait(self.planner.send_goal_async(req), 3., optional=True)
        if handle is None or not handle.accepted:
            return None
        result = handle.get_result_async()
        try:
            response = self.wait(result, 3., optional=True)
        finally:
            if not result.done():
                handle.cancel_goal_async()
        if response is None:
            return None
        if response.status == GoalStatus.STATUS_ABORTED:
            return math.inf
        if response.status != GoalStatus.STATUS_SUCCEEDED:
            return None
        poses = response.result.path.poses
        points = [(v.pose.position.x, v.pose.position.y) for v in poses]
        self.path = points
        return sum(math.dist(a, b) for a, b in zip(points, points[1:])) if points else math.inf

    def receive_costmap(self, grid):
        if self.spinner is not None:
            self.spinner.receive_costmap(grid)
        info = grid.info
        if (grid.header.frame_id == "map" and info.width and info.height and info.resolution > 0
                and info.width*info.height == len(grid.data)):
            self.costmap = time.monotonic(), grid

    def fresh_costmap(self):
        if self.costmap and time.monotonic()-self.costmap[0] <= 5.:
            return self.costmap[1]
        return None

    def lethal(self, goal):
        grid = self.fresh_costmap()
        if grid is None:
            return False
        info = grid.info
        p, q = info.origin.position, info.origin.orientation
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = goal[0]-p.x, goal[1]-p.y
        x = math.floor((dx*c+dy*s)/info.resolution)
        y = math.floor((dy*c-dx*s)/info.resolution)
        return (0 <= x < info.width and 0 <= y < info.height
                and grid.data[y*info.width+x] >= 100)

    def publisher_id(self):
        endpoints = self.rt.node.get_publishers_info_by_topic(self.topic)
        if self.rotating:
            # Humble creates one publisher per TimedBehavior (Wait and Spin).
            # Both must belong to our private server and remain unchanged.
            gids = frozenset(bytes(e.endpoint_gid) for e in endpoints)
            if (len(endpoints) != 2 or len(gids) != 2 or
                    any(e.node_name != "behavior_server" or e.node_namespace != self.rt.slam.namespace
                        for e in endpoints)):
                raise RuntimeError("原地旋转速度来源异常")
            return gids
        if (len(endpoints) != 1 or endpoints[0].node_name != "controller_server"
                or endpoints[0].node_namespace != self.rt.slam.namespace):
            raise RuntimeError("私有速度发布者缺失或非独占")
        return bytes(endpoints[0].endpoint_gid)

    def receive(self, msg):
        if self.enabled:
            if self.rotating and msg.linear.x != 0.:
                raise RuntimeError("Spin 请求了非零平移")
            self.pending = (time.monotonic(), velocity(msg, self.max_speed),
                            (msg.linear.x, msg.angular.z))

    def tick(self):
        self.rt.tick()
        if any(p.poll() is not None for p in self.processes):
            raise RuntimeError("Nav2 节点已退出")

    def wait(self, future, seconds, *, optional=False):
        deadline = time.monotonic() + seconds
        while not future.done():
            if time.monotonic() >= deadline:
                if optional:
                    return None
                raise RuntimeError("Nav2 未按时确认请求")
            self.tick()
        return future.result()

    def _follow(self, stream, result, deadline, goal):
        from action_msgs.msg import GoalStatus

        # Drain both depth-one queues with reception disabled. A previous
        # goal's last packet can never be used to start a new leg.
        if self.velocity_executor:
            for _ in range(2):
                self.velocity_executor.spin_once(timeout_sec=0.)
        self.pending = None
        self.enabled = True
        first_by = time.monotonic() + 3.
        last = last_packet = None
        previous = (0., 0.)
        try:
            while not result.done():
                self.tick()
                if result.done():
                    break
                if self.velocity_executor:
                    self.velocity_executor.spin_once(timeout_sec=0.)
                if self.lethal(goal):
                    return "blocked", "新代价地图已将目标标为障碍"
                now = time.monotonic()
                if now >= deadline or (last is None and now >= first_by):
                    return "timeout", "Nav2 未按时下发速度或到达目标"
                # A stopped controller can be silent while the BT clears a
                # costmap or waits. Only send STOP packets in that gap. Never
                # carry a nonzero command across the SDK watchdog.
                if last is not None:
                    if now-last > .18 and previous != (0., 0.):
                        return "relocalized", "Nav2 速度接收超时，停车后重新规划"
                    if now-last > 3.:
                        return "timeout", "Nav2 恢复后未重新下发速度"
                if self.pending:
                    stamp, command, raw = self.pending
                    self.pending = None
                    dt = .05 if last is None else stamp-last
                    last = stamp
                elif last is not None and previous == (0., 0.) and now-last_packet >= .08:
                    # Keep the last real sample's timestamp for the recovery
                    # deadline. A coverage timeout here also ends just this leg.
                    stamp, command, dt = now, (0., 0.), 0.
                    raw = None
                else:
                    continue
                if now-stamp > .1 or self.publisher_id() != self.publisher:
                    raise RuntimeError("过期或非独占的 Nav2 指令")
                requested = ramp(command, previous, dt)
                # In-memory until the worker has stopped. These are [m/s, rad/s]
                # pairs. A worker packet is not an acknowledgement from the robot.
                entry = dict(timestamp_ns=time.time_ns(), nav2=raw, limited=command,
                             ramped=requested, worker=None)
                if hasattr(stream, "feedback"):
                    entry["feedback"] = stream.feedback()
                self.trace.append(entry)
                try:
                    previous = stream.send(*requested) or requested
                    entry["worker"] = previous
                    if getattr(stream, "waiting_since", None) is not None:
                        entry["hold"] = stream.waiting_reason
                except Obstructed as exc:
                    entry["error"] = str(exc)
                    if isinstance(exc, MotionPause) and (self.rotating or not self.feedback_retry):
                        # The driver still has to confirm a stopped, healthy
                        # chassis. Replan once without blacklisting this target.
                        self.feedback_retry = True
                        return "relocalized", str(exc)
                    if getattr(self.rt.slam, "_correction_fault", None):
                        return "relocalized", str(exc)
                    return "blocked", str(exc)
                except Exception as exc:
                    entry["error"] = str(exc) or type(exc).__name__
                    raise
                last_packet = stamp
            status = result.result().status
            if status == GoalStatus.STATUS_SUCCEEDED:
                return "reached", ""
            if status == GoalStatus.STATUS_ABORTED:
                return "aborted", "Nav2 中止目标"
            raise RuntimeError(f"非预期 Nav2 终态 {status}")
        finally:
            self.enabled = False
            self.pending = None

    def navigate(self, goal, driver, timeout):
        self.trace.clear()
        try:
            return self._navigate(goal, driver, timeout)
        finally:
            folder = getattr(self.rt, "session", None)
            if self.trace and isinstance(folder, Path):
                try:
                    with (folder / "navigation_commands.jsonl").open("a", encoding="utf-8") as out:
                        for sample in self.trace:
                            print(json.dumps(dict(goal=goal, **sample), ensure_ascii=False), file=out)
                except OSError as exc:
                    print("GO2_NAV_TRACE_ERROR", exc, flush=True)

    def _navigate(self, goal, driver, timeout):
        """Arm the supervised stream first. Stop locally before waiting for cancellation."""
        from action_msgs.msg import GoalStatus
        from nav2_msgs.action import NavigateToPose
        result = None
        camera_gap = False
        revision = getattr(self.rt, "map_recoveries", 0)
        try:
            with driver.stream() as stream:
                if not self.client.server_is_ready() or self.publisher_id() != self.publisher:
                    raise RuntimeError("导航服务或控制发布者变化")
                if revision != getattr(self.rt, "map_recoveries", 0):
                    outcome, detail = "relocalized", "准备期间恢复建图，重新选点"
                else:
                    if self.rotating:
                        from nav2_msgs.action import Spin
                        req = Spin.Goal()
                        req.target_yaw = math.remainder(goal[2]-self.rt.slam.pose[2], math.tau)
                        req.time_allowance.sec = math.ceil(timeout)
                    else:
                        req = NavigateToPose.Goal()
                        req.pose.header.frame_id = "map"
                        p, q = req.pose.pose.position, req.pose.pose.orientation
                        p.x, p.y = goal[:2]
                        q.z, q.w = math.sin(goal[2]/2), math.cos(goal[2]/2)
                        req.pose.header.stamp = self.rt.node.get_clock().now().to_msg()
                    handle = self.wait(self.client.send_goal_async(req), 1.)
                    if not handle.accepted:
                        raise RuntimeError("Nav2 拒绝接收目标")
                    result = handle.get_result_async()
                    try:
                        outcome, detail = self._follow(stream, result, time.monotonic()+timeout, goal)
                    except (StaleMap, StaleCloud, StaleCamera) as exc:
                        # Exit the stream first to obtain a verified SDK stop.
                        # Cancel Nav2 before choosing from a newly matched map.
                        camera_gap = isinstance(exc, StaleCamera)
                        outcome, detail = "relocalized", str(exc)
        finally:
            if result is not None and not result.done():
                self.wait(handle.cancel_goal_async(), 2.)
                terminal = self.wait(result, 3.).status
                if terminal not in (GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_ABORTED,
                                     GoalStatus.STATUS_SUCCEEDED):
                    raise RuntimeError("Nav2 未确认停止")
        # The worker is gone, stop has been acknowledged and Nav2 is terminal.
        # A gap must not consume a frontier. The caller refreshes the map and
        # starts the next action at zero with a new controller sample.
        if hasattr(driver, "after_stop"):
            driver.after_stop(interrupted=camera_gap)
        # Verified isolated peaks with real progress are recoverable even
        # when two consecutive legs encounter them. A sustained excursion
        # raises in driver.stream() and can never reach this branch.
        if (stream.receipt.get("verified_velocity_peak")
                and (stream.receipt["peak_displacement_m"] >= .04 or stream.receipt["peak_yaw_rad"] >= .035)):
            outcome = "relocalized"
        if outcome != "relocalized":
            self.feedback_retry = False
        return dict(stream.receipt, outcome=outcome, detail=detail)

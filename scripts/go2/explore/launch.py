"""Tie a fresh, private SLAM instance to the lifetime and time window of one bag."""
from contextlib import contextmanager, ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import select
import socket
import subprocess
import sys
import time

from .. import record_control
from ..control.guard import TRACK_MAX_V
from ..control.session import EXPLORE_CANCEL


ROOT = Path(__file__).resolve().parents[3]
EVENTS = "exploration_events.jsonl"
# Internal budget in the worker and ledger. Only --explore-all can select it.
EXPLORE_ALL = -1
PARTIAL_BLOCK_REASONS = {"unsafe_start", "unreachable", "blocked_step", "no_free_space",
                         "small_frontiers", "scan_exhausted", "no_progress", "clearance_blocked", "battery_reserve"}
# Once a step is verified, no_frontiers is completion and confirmation was
# necessarily already granted. Neither can describe a blocked partial run.
BLOCK_REASONS = PARTIAL_BLOCK_REASONS | {"no_frontiers", "confirmation_required"}


def valid_blocked_stop(limit, steps, reason, motion_source):
    return (limit == EXPLORE_ALL and type(steps) is int and steps >= 0
            and motion_source == ("explore" if steps else None)
            and reason in (PARTIAL_BLOCK_REASONS if steps else BLOCK_REASONS))


class PreflightBlocked(RuntimeError):
    """No recording or motion has started."""


def preflight():
    # Read sensors before claiming the SDK owner socket or opening the bag.
    # 'check' succeeds even when every possible exploration action is blocked.
    print("GO2_PREFLIGHT 检查站姿、电量、前摄和近场回波", flush=True)
    try:
        result = subprocess.run([str(record_control.DRIVER), "check", "--camera"],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, timeout=35)
    except subprocess.TimeoutExpired as exc:
        raise PreflightBlocked("运控只读预检超时") from exc
    events = {}
    for line in result.stdout.splitlines():
        if line.startswith("{"):
            item = json.loads(line)
            if isinstance(item, dict) and item.get("event"):
                events[item["event"]] = item
                print(line, flush=True)
    done = events.get("control_finished", {})
    if result.returncode or done.get("status") != "PASS" or done.get("action") != "check":
        raise PreflightBlocked(done.get("reason") or "运控只读预检未通过")
    state = events.get("control_status", {})
    if (state.get("status") != "CHECK" or state.get("stopped") is not True
            or not .24 <= state.get("height_m", 0) <= .40 or not 20 <= state.get("battery_pct", 0) <= 100):
        raise PreflightBlocked("未确认站稳或电量不足")
    if events.get("control_camera", {}).get("frames", 0) < 4:
        raise PreflightBlocked("前摄缺少连续画面")
    issues = events.get("control_clearance", {}).get("issues")
    if not isinstance(issues, dict):
        raise PreflightBlocked("缺少近场检查结果")
    # This snapshot predates SLAM and the first decision. It is useful for
    # diagnostics, but can neither veto recording nor authorize movement.
    if issues:
        print("GO2_PREFLIGHT 已记录近场提示，开录后按规划方向复核实时点云", flush=True)


def add_options(parser):
    group = parser.add_argument_group("GO2 场景初始化")
    group.add_argument("--init-map", action="store_true", help="新建独立 SLAM 地图，默认只观察和规划")
    group.add_argument("--resume-map", type=Path, help="从已有 GO2 会话目录的 SLAM 位姿图继续建图")
    group.add_argument("--mid360-extrinsics", type=Path, help="使用标定好的 MID-360 到 base_link 外参 YAML 融合双雷达")
    group.add_argument("--initial-pose", type=float, nargs=3, metavar=("X", "Y", "YAW"),
                       help="续建时机器人在旧图内的位置和朝向，米和弧度，默认从旧图首节点开始")
    mode = group.add_mutually_exclusive_group()
    mode.add_argument("--explore-steps", type=int, help="最多执行几段短动作，默认 0，仅观察")
    mode.add_argument("--explore-all", action="store_true", help="用 Nav2 跟踪前沿目标并录制导出。未加 --confirm-clear 时只做起点规划")
    start = group.add_mutually_exclusive_group()
    start.add_argument("--initial-sweep", action="store_true",
                       help="移动探索开场先用 Nav2 分四段原地环扫，再按新地图选择前沿")
    start.add_argument("--initial-forward", action="store_true",
                       help="狭窄起点先用 Nav2 在已知空地直行起步，停车后按新地图选择前沿")
    group.add_argument("--verified-start-turn", action="store_true",
                       help="现场已实测起点可整圈原地转向，仅为该处纯转向提供盲区依据")
    group.add_argument("--validate-dataset", action="store_true", help="全程探索导出后另行校验数据集，默认跳过")
    group.add_argument("--explore-strategy", choices=("frontier_greedy", "mrtsp"), default="frontier_greedy",
                       help="全程选点策略，默认使用 Robonix 贪心前沿")
    group.add_argument("--explore-max-speed", type=float, metavar="M/S",
                       help="仅 --explore-all 设置前进速度上限，默认 0.25 m/s")
    group.add_argument("--explore-timeout", type=int, help="探索总秒数，全程默认 0 表示不限时，短测默认 90")
    group.add_argument("--observe-seconds", type=float, default=3., help="只观察时的采样秒数，另含保存耗时")


def check_options(args):
    if getattr(args, "verified_start_turn", False) and not (args.explore_all and args.confirm_clear):
        raise ValueError("--verified-start-turn 仅适用于已授权的全程探索")
    if getattr(args, "initial_forward", False) and not (args.explore_all and args.confirm_clear):
        raise ValueError("--initial-forward 需要 --explore-all 和 --confirm-clear")
    if getattr(args, "initial_sweep", False) and not (args.explore_all and args.confirm_clear):
        raise ValueError("--initial-sweep 需要 --explore-all 和 --confirm-clear")
    if getattr(args, "explore_max_speed", None) is not None and (
            not args.explore_all or not 0 < args.explore_max_speed <= TRACK_MAX_V):
        raise ValueError("--explore-max-speed 需要 --explore-all 和 (0, 0.25] m/s 内的速度")
    if getattr(args, "validate_dataset", False) and not args.explore_all:
        raise ValueError("--validate-dataset 需要 --explore-all")
    if getattr(args, "mid360_extrinsics", None):
        if not args.init_map or args.no_mid360:
            raise ValueError("融合 MID-360 需要 --init-map 并启用 MID-360")
        from .fusion import calibration
        args.mid360_transform = calibration(args.mid360_extrinsics)
    if getattr(args, "resume_map", None) and not args.init_map:
        raise ValueError("--resume-map 需要 --init-map")
    if getattr(args, "initial_pose", None) and (not args.resume_map or not all(map(math.isfinite, args.initial_pose))):
        raise ValueError("--initial-pose 需要 --resume-map 和有限坐标")
    if args.explore_timeout is None:
        args.explore_timeout = 0 if args.explore_all else 90
    if args.explore_steps is None:
        args.explore_steps = 0
    if not args.explore_all and getattr(args, "explore_strategy", "frontier_greedy") != "frontier_greedy":
        raise ValueError("--explore-strategy mrtsp 需要 --explore-all")
    if not args.init_map:
        if args.explore_all or args.explore_steps or args.explore_timeout != 90 or args.observe_seconds != 3:
            raise ValueError("探索参数需要 --init-map")
        record_control.check_options(args)
        return
    if args.session_type != "exploration" or not args.map_id.strip():
        raise ValueError("初始化需要 --session-type exploration 和 --map 新地图名")
    if (args.sdk_action or args.robonix_first or args.wait_for_motion or args.duration is not None
            or args.route_file or args.events_file or args.camera != "front"):
        raise ValueError("初始化使用前摄，不能混用外部控制、触发、路线或 --duration")
    if not 0 <= args.explore_steps <= 50 or args.explore_timeout < (0 if args.explore_all else 1):
        raise ValueError("--explore-steps 限 0–50 段，--explore-timeout 应为正整数，全程模式允许 0")
    if args.explore_all:
        args.explore_steps = EXPLORE_ALL
    if not math.isfinite(args.observe_seconds) or args.observe_seconds <= 0:
        raise ValueError("--observe-seconds 需要正数")
    if (not args.explore_all and bool(args.explore_steps) != args.confirm_clear) or (args.probe and args.explore_steps):
        raise ValueError("实际探索须指定 --explore-all 或正数 --explore-steps，并加 --confirm-clear，不能用于 --probe")
    if args.confirm_clear and args.domain_id not in (None, 0):
        raise ValueError("板载实动使用 ROS 域 0")
    args.no_scene_snapshot = True


class Mapping:
    def __init__(self, args, session_id, scratch):
        self.namespace = "/go2_init_" + session_id[:12]
        self.session_id = session_id
        self.generation = time.time_ns()
        self.ready = scratch / "ready"
        budget = args.explore_timeout if args.explore_steps else args.observe_seconds
        self.timeout_ns = (budget+25)*10**9 if budget else math.inf
        self.command = [sys.executable, "-u", "-m", "scripts.go2.explore.worker",
                        "--parent", str(os.getpid()), "--ready", str(self.ready),
                        "--session", session_id, "--generation", str(self.generation),
                        "--map", args.map_id, "--steps", str(args.explore_steps),
                        "--strategy", getattr(args, "explore_strategy", "frontier_greedy"),
                        "--max-speed", str(getattr(args, "explore_max_speed", None) or TRACK_MAX_V),
                        "--timeout", str(args.explore_timeout), "--observe", str(args.observe_seconds)]
        if args.confirm_clear:
            self.command.append("--confirm-clear")
        if getattr(args, "initial_sweep", False):
            self.command.append("--initial-sweep")
        if getattr(args, "initial_forward", False):
            self.command.append("--initial-forward")
        if getattr(args, "verified_start_turn", False):
            self.command.append("--verified-start-turn")
        self.source = None
        self.compressed_topic = None
        self.mid360 = getattr(args, "mid360_transform", None)
        self.mid360_channel = self.mid360_topic = None
        if getattr(args, "resume_map", None):
            import yaml
            from .archive import copy_to
            session = args.resume_map.expanduser().resolve()
            meta = yaml.safe_load((session / "meta.yaml").read_text(encoding="utf-8"))
            snapshot = scratch / "source"
            snapshot.mkdir()
            try:
                copy_to(session, snapshot, meta)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"无法验证续建会话 {session} 的地图存档，{exc}") from exc
            self.source = dict(session_id=meta["session_id"], map_id=meta["map_id"],
                               initial_pose=args.initial_pose, files=meta["map_snapshot"]["files"])
            self.command.extend(["--resume-prefix", str((snapshot / "map/map").absolute())])
            if args.initial_pose:
                self.command.extend(["--initial-pose", *map(str, args.initial_pose)])

    def begin(self, session):
        if self.process.poll() is not None or not session.is_dir():
            raise RuntimeError("开窗前建图进程或 rosbag 已退出")
        self.process.stdin.write(json.dumps(dict(start=self.session_id, path=str(session),
                                                 compressed_topic=self.compressed_topic,
                                                 mid360=self.mid360, topic=self.mid360_topic)) + "\n")
        self.process.stdin.flush()
        return self.process

    def close(self):
        self.process.stdin.close()
        if self.process.poll() is None:
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                record_control.finish(self.process)
        # If the worker crashed, its SLAM process may still own this private group.
        if self.process.returncode:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


@contextmanager
def launch(args, session_id, scratch, interface, domain):
    if args.confirm_clear:
        from ..drive import WORKER, onboard_interface
        if domain != 0 or interface != onboard_interface() or not os.access(WORKER, os.X_OK):
            raise RuntimeError("实际探索要求板载直连、ROS 域 0 和已构建的 GO2 SDK2 工作进程")
    lock = ROOT / "raw" / ".go2-init.lock"
    lock.parent.mkdir(exist_ok=True)
    with lock.open("a") as stream, ExitStack() as stack:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("已有初始化建图会话") from exc
        mapping = Mapping(args, session_id, scratch)
        fds = ()
        if args.confirm_clear:
            # Subscribe to cancellation before the preflight and pass the same
            # socket to the worker so a stop between stages cannot be lost.
            stop = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM))
            stop.bind(EXPLORE_CANCEL)
            if args.explore_all:
                preflight()
            if select.select([stop], [], [], 0)[0]:
                raise PreflightBlocked("预检期间已请求取消")
            if args.explore_all:
                from .nav2 import check_install
                try:
                    check_install()
                except RuntimeError as exc:
                    raise PreflightBlocked(str(exc)) from exc
            fds = (stop.fileno(),)
            mapping.command.extend(["--stop-fd", str(stop.fileno())])
        if mapping.mid360:
            parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            mapping.mid360_channel = stack.enter_context(parent)
            stack.enter_context(child)
            parent.setblocking(False)
            child.setblocking(False)
            fds += (child.fileno(),)
            mapping.command.extend(["--mid360-fd", str(child.fileno())])
        mapping.process = subprocess.Popen(mapping.command, cwd=ROOT, text=True, stdin=subprocess.PIPE,
                                           start_new_session=True, pass_fds=fds)
        try:
            deadline = time.monotonic() + 32
            while not mapping.ready.exists():
                if mapping.process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("新建 SLAM 地图未就绪，请检查 cloud_base、里程计和 slam_toolbox")
                time.sleep(.05)
            args.mapping = mapping
            yield mapping
        finally:
            mapping.close()


def result(events, meta, steps):
    """Verify an ordered, time-bounded ledger both at capture and after export."""
    from .controller import verify_step

    session_id, map_id = meta["session_id"], meta["map_id"]
    observed = meta["map_ref"]["observed"]
    if (meta["control_exit_code"] != 0 or meta["stop_reason"] != "mapping_finished"
            or observed["mode"] != "mapping" or observed["map_id"] != map_id):
        raise ValueError("建图进程终态、控制来源或地图身份异常")
    if type(steps) is not int or not EXPLORE_ALL <= steps <= 50 or len(events) < 4:
        raise ValueError("建图预算或事件缺失")
    times = [e["timestamp_ns"] for e in events]
    if (times != sorted(times) or times[0] < meta["capture_start_ns"] or times[-1] >= meta["capture_end_ns"]
            or any(e.get("run_id") != session_id or e.get("session_id") != session_id
                   or e.get("map_id") != map_id for e in events)):
        raise ValueError("建图事件与会话或录制时间不符")
    first, final_plan, saved, last = events[0], *events[-3:]
    if first.get("navigation") == "nav2":
        return _nav_result(events, meta, steps)
    n = last.get("steps")
    blocked = last.get("status") == "BLOCKED"
    if (type(n) is not int or len(events) != 4 + 2*n or (not blocked and bool(steps) != bool(n))
            or meta["motion_source"] != ("explore" if n else None)
            or (steps != EXPLORE_ALL and n > steps)):
        raise ValueError("探索步数与请求不符")
    expected = ["exploration_started"] + ["frontier_plan", "exploration_step"]*n
    expected += ["frontier_plan", "map_saved", "exploration_finished"]
    if ([e["event"] for e in events] != expected or saved["generation"] != observed["generation"]
            or first["step_limit"] != steps
            or not (first["strategy"] == "frontier_greedy" or (steps == EXPLORE_ALL and blocked
                                                               and not n and first["strategy"] == "mrtsp"))
            or (not blocked and last["status"] != "PASS") or final_plan["step"] != n
            or any(final_plan[k] != last[k] for k in ("frontiers", "area_m2"))):
        raise ValueError("探索、存图或停止回执不完整")
    reasons = ("observe_only",) if not steps else ("step_limit",) if n == steps else ("visited", "no_frontiers")
    if blocked:
        if (not valid_blocked_stop(steps, n, last["reason"], meta["motion_source"])
                or last["reason"] != final_plan["reason"] or final_plan["action"] is not None
                or type(final_plan["frontiers"]) is not int or final_plan["frontiers"] < 0):
            raise ValueError("探索受阻记录不符")
    elif last["reason"] not in reasons:
        raise ValueError("探索结束原因与步数不符")
    if steps == EXPLORE_ALL and not blocked:
        if (final_plan.get("action") is not None or final_plan.get("reason") != last["reason"]
                or type(final_plan["frontiers"]) is not int or final_plan["frontiers"] < 0
                or (final_plan["frontiers"] == 0) != (last["reason"] == "no_frontiers")):
            raise ValueError("全程探索结束与最后一次前沿规划不符")
    for i in range(n):
        choice, step = events[1+2*i:3+2*i]
        action = step["action"]
        if (choice["step"] != i or step["step"] != i+1 or choice["action"] != action
                or action not in ("forward", "turn-left", "turn-right")
                or step.get("simulation") or not step["stopped"] or not step["sdk_stop_ack"]):
            raise ValueError("探索动作和前沿计划不符")
        control = step["control"]
        stop = verify_step(control, action)
        if (stop["delta_xy_m_yaw_rad"] != step["delta_xy_m_yaw_rad"]
                or any(not choice["timestamp_ns"] <= e["timestamp_ns"] <= step["timestamp_ns"] for e in control)):
            raise ValueError("探索动作证据不在本步时间窗内或位移不符")
    return dict(session_id=session_id, map_id=map_id, status=last["status"], backend="slam_toolbox",
                strategy=first["strategy"], step_limit=steps, steps=n,
                reason=last["reason"], area_m2=last["area_m2"], frontiers=last["frontiers"])


def verified_motion(reason, delta, pose, goal, *, resumed=False):
    if reason == "sweep":
        expected = math.remainder(goal[2]-pose[2], math.tau)
        minimum = .10 if resumed else math.pi/2-.25
        return (minimum <= abs(expected) <= math.pi/2+.25 and math.dist(pose[:2], goal[:2]) <= .18
                and delta[2]*expected > 0 and abs(delta[2]) >= .035
                and abs(math.remainder(delta[2]-expected, math.tau)) <= .3)
    return math.hypot(*delta[:2]) >= .02


def _nav_result(events, meta, steps):
    """Each attempt has a stopped leg. Only actual Move requests count as legs in motion."""
    from .mission import arrived

    first, final, saved, last = events[0], *events[-3:]
    attempts = (len(events)-4)//2
    expected = ["exploration_started"] + ["frontier_plan", "navigation_leg"]*attempts
    expected += ["frontier_plan", "map_saved", "exploration_finished"]
    if (steps != EXPLORE_ALL or first["step_limit"] != steps or first["strategy"] not in ("frontier_greedy", "mrtsp")
            or any(type(last[k]) is not int for k in ("steps", "attempts", "goals_reached"))
            or [e["event"] for e in events] != expected
            or saved["generation"] != meta["map_ref"]["observed"]["generation"]):
        raise ValueError("导航事件、策略或地图代次不符")

    moved = reached = 0
    for i in range(attempts):
        plan, leg = events[1+2*i:3+2*i]
        goal = [*plan["goal"], plan["goal_yaw"]]
        continuing = plan.get("resume_of") is not None
        if continuing and (not i or plan["resume_of"] != i or plan["reason"] != "sweep"
                           or not plan.get("rear_scan") or not events[2*i-1].get("rear_scan")
                           or plan["quarter"] != events[2*i-1]["quarter"]
                           or events[2*i]["outcome"] != "relocalized"):
            raise ValueError("补扫续转缺少对应的已停车转向段")
        if (plan["step"] != moved or plan["attempt"] != i or plan["action"] != "navigate"
                or plan["reason"] not in ("departure", "frontier", "sweep") or leg["goal"] != goal
                or (plan["reason"] == "frontier") != (plan.get("frontier") is not None)
                or any(len(v) != 3 or not all(map(math.isfinite, v))
                       for v in (plan["pose"], goal, leg["pose"], leg["delta_xy_m_yaw_rad"]))):
            raise ValueError("导航目标与前沿计划不符")
        if (leg["stopped"] is not True or leg["sdk_stop_ack"] is not True or leg["sdk_exit"] != 0
                or any(type(leg[k]) is not int for k in ("commands", "start_ns", "stop_ns"))
                or leg["commands"] < 0
                or leg["move_seen"] is not bool(leg["commands"]) or leg.get("simulation")
                or not plan["timestamp_ns"] <= leg["start_ns"] < leg["stop_ns"] <= leg["timestamp_ns"]):
            raise ValueError("导航指令、停车回执或时间窗不符")
        moved += int(leg["move_seen"])
        if (leg["attempt"] != i+1 or leg["step"] != moved
                or leg["outcome"] not in ("reached", "aborted", "blocked", "missed", "timeout", "relocalized")):
            raise ValueError("导航段数或结果不符")
        if leg["outcome"] == "reached":
            if (not leg["move_seen"] or not arrived(leg["pose"], goal)
                    or not verified_motion(plan["reason"], leg["delta_xy_m_yaw_rad"], plan["pose"], goal,
                                           resumed=continuing)):
                raise ValueError("导航缺少到达目标的证据")
            reached += int(plan["reason"] == "frontier")

    reason = final["reason"]
    if (final["action"] is not None or last["steps"] != moved or last["attempts"] != attempts
            or final["step"] != moved or final["attempt"] != attempts or last["goals_reached"] != reached
            or meta["motion_source"] != ("explore" if moved else None)
            or type(final["frontiers"]) is not int or final["frontiers"] < 0
            or any(final[k] != last[k] for k in ("reason", "area_m2", "frontiers"))):
        raise ValueError("导航汇总与末次规划或运动来源不符")
    if reached and reason in ("no_frontiers", "visited"):
        if last["status"] != "PASS" or (final["frontiers"] == 0) != (reason == "no_frontiers"):
            raise ValueError("导航完成与剩余前沿不符")
    elif (last["status"] != "BLOCKED" or reason == "confirmation_required"
          or not valid_blocked_stop(steps, moved, reason, meta["motion_source"])):
        raise ValueError("导航未到达前沿或停止原因无效")
    return dict(session_id=meta["session_id"], map_id=meta["map_id"], status=last["status"],
                backend="slam_toolbox", navigation="nav2", strategy=first["strategy"], step_limit=steps,
                steps=moved, attempts=attempts, goals_reached=reached, reason=reason,
                area_m2=final["area_m2"], frontiers=final["frontiers"])

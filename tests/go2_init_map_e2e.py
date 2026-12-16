"""Synthetic room with a doorway. Real SLAM and rosbag2, no SDK, only loopback."""
import csv
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from types import SimpleNamespace

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header
import yaml

from go2_ros_e2e import Sensors
from scripts.go2.explore.controller import explore
from scripts.go2.explore.launch import EXPLORE_ALL
from scripts.go2.explore.slam import Slam
from scripts.go2.explore.worker import Outputs, Runtime


def room(x, y=0., yaw=0.):
    """A room with sparse returns in the front sector, filled in by turning."""
    for i in range(720):
        a = i*math.tau/720
        dx, dy = math.cos(a+yaw), math.sin(a+yaw)
        length = min((3. - x if dx > 0 else 3. + x)/max(1e-9, abs(dx)), (2.5-y if dy > 0 else 2.5+y)/max(1e-9, abs(dy)))
        if x < .15 and abs(math.remainder(a, math.tau)) < .33 and i % 4:
            continue
        yield [length*math.cos(a), length*math.sin(a), .05]


class RoomSensors(Sensors):
    def __init__(self):
        super().__init__("ros")
        self.body = self.create_publisher(PointCloud2, "/utlidar/cloud_base", 10)
        self.cut = False
        self.simulated = False
        self.x = self.y = self.yaw = 0.
        self.last = time.monotonic()
        self.odom_pub = self.odom
        self.odom = SimpleNamespace(publish=self.publish_odom)

    def publish_odom(self, msg):
        if self.simulated:
            now = time.monotonic()
            dt, self.last = min(.05, now-self.last), now
            request = Path("simulation-velocity.json")
            v = w = 0.
            if request.exists():
                stamp, speed, omega = json.loads(request.read_text())
                if now-stamp < .18:
                    v, w = speed, omega
            self.x += dt*v*math.cos(self.yaw)
            self.y += dt*v*math.sin(self.yaw)
            self.yaw += dt*w
            msg.twist.twist.linear.x, msg.twist.twist.angular.z = v, w
            msg.pose.pose.position.x, msg.pose.pose.position.y = self.x, self.y
            msg.pose.pose.orientation.z = math.sin(self.yaw/2)
            msg.pose.pose.orientation.w = math.cos(self.yaw/2)
        self.odom_pub.publish(msg)

    def publish_sensors(self):
        super().publish_sensors()
        if self.tick % 5 == 0 and not self.cut:
            elapsed = max(0., time.monotonic()-self.walk_start) if self.walk_start else 0.
            stamp = self.get_clock().now().to_msg()
            x = self.x if self.simulated else .05*min(elapsed, 1.8)
            self.mid_cloud.publish(create_cloud_xyz32(Header(stamp=stamp, frame_id="mid360"),
                                                       [[-3.-x, 0., 0.]]))
            self.body.publish(create_cloud_xyz32(Header(stamp=stamp, frame_id="base_link"),
                                                 list(room(x, self.y, self.yaw))))

    def run_map(self, case, *extra):
        self.cut, self.walk_start = False, None
        log = Path(case + ".log")
        self.simulated = case == "synthetic-full"
        options = [] if self.simulated else ["--interface", "lo", "--map", "small-room"]
        cmd = ["./bin/go2_init_map.sh", *options, *extra]
        with log.open("w") as out, subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT,
                                                    stdin=subprocess.DEVNULL) as proc:
            deadline = time.monotonic() + (130 if self.simulated else 50)
            gap_started = None
            try:
                while proc.poll() is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError(log.read_text()[-2000:])
                    rclpy.spin_once(self, timeout_sec=.02)
                    if self.simulated:
                        # Lose body scans at standstill for longer than the
                        # 0.8 s freshness limit. Motion requires a new match.
                        if gap_started is None and '"event": "exploration_started"' in log.read_text():
                            gap_started = time.monotonic()
                        if gap_started is not None:
                            self.cut = time.monotonic() - gap_started < 1.25
                            if self.cut:
                                assert not Path("simulation-velocity.json").exists()
                    if self.walk_start is None and "GO2_CAPTURE_STARTED" in log.read_text():
                        self.walk_start = time.monotonic()
                        if case == "lost-cloud":
                            self.cut = True
                        if case == "interrupt":
                            proc.send_signal(signal.SIGINT)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=15)
        expected = {"lost-cloud": 1, "interrupt": 1, "one-command": 2}.get(case, 0)
        assert proc.returncode == expected, log.read_text()[-2400:]
        assert "Traceback" not in log.read_text(), log.read_text()[-2400:]
        assert not self.count_publishers("/api/sport/request") and not self.count_publishers("/cmd_vel")
        print("PASS", case)
        return log.read_text()


def full_simulation(node):
    """Exercise the entire CLI with only the hardware boundary substituted."""
    # Only the disposable --network none copy in /work can run this fixture.
    assert Path.cwd() == Path("/work") and Path("/.dockerenv").exists()
    assert {n for _, n in socket.if_nameindex()} == {"lo"}
    driver = Path("bin/go2_move.sh")
    drive = Path("scripts/go2/drive.py")
    tracking = Path("scripts/go2/control/tracking.py")
    original_tracking = tracking.read_bytes()
    original_driver, original_drive = driver.read_bytes(), drive.read_bytes()
    worker = Path("build/go2/go2_sport_worker")
    worker.parent.mkdir(parents=True)
    worker.symlink_to("/bin/false")
    try:
        driver.write_bytes(Path("go2_simulated_move.py").read_bytes())
        tracking.write_bytes(driver.read_bytes())
        with drive.open("a") as stream:
            stream.write("\ndef onboard_interface(): return 'lo'\n")
        log = node.run_map("synthetic-full", "--explore-all", "--confirm-clear", "--validate-dataset")
    finally:
        drive.write_bytes(original_drive)
        tracking.write_bytes(original_tracking)
        driver.write_bytes(original_driver)
        worker.unlink()
    result, = [json.loads(line.split(" ", 1)[1]) for line in log.splitlines() if line.startswith("GO2_RESULT ")]
    assert "GO2_PREFLIGHT" in log and result["status"] == "PASS" and result["steps"] == 1, result
    assert result["navigation"] == "nav2" and result["goals_reached"] == 1
    assert result["commanded_legs"] >= result["steps"] and result["verified_frontiers"] == 1
    output = Path(result["dataset"])
    assert output.parent.name.startswith("go2_") and output.name == "session_005"
    (output / "SIMULATION_ONLY.txt").write_text("Isolated ROS synthetic room. No physical GO2 or real camera.\n")
    report = json.loads((output/"validation.json").read_text())
    assert report["ok"] and report["decode_media"] and report["init_map"]["reason"] == "no_frontiers"
    assert report["navigation_summary"]["complete"] and report["planar_motion_detected"]
    strict = subprocess.run(["python3", "scripts/validate_go2_dataset.py", str(output),
                             "--require-complete-exploration"], check=True, capture_output=True, text=True)
    assert json.loads(strict.stdout)["decode_media"]
    assert len(report["explore_motion"]) == 1 and report["explore_motion"][0]["forward_m"] > .15
    assert (output/"map/map.posegraph").is_file() and (output/"map/occupancy.yaml").is_file()
    with (output/"odometry.csv").open() as stream:
        xs = [float(r["x"]) for r in csv.DictReader(stream)]
    log = list(map(json.loads, (output/"recording_events.jsonl").read_text().splitlines()))
    started, = [e for e in log if e["event"] == "exploration_started"]
    saved, = [e for e in log if e["event"] == "map_saved"]
    assert started["controller"] == "standalone_explore" and saved["map_recoveries"] >= 1
    step, = [e for e in log if e["event"] == "navigation_leg"]
    assert step["fixture"] == "synthetic-room" and step["outcome"] == "reached" and step["commands"] > 25
    assert abs(xs[-1]-xs[0]-step["delta_xy_m_yaw_rad"][0]) < .01
    print("PASS synthetic Nav2 export", xs[-1]-xs[0], "m", report["init_map"])


def validate():
    raw = Path("raw/session_001")
    meta = yaml.safe_load((raw/"meta.yaml").read_text())
    assert meta["recording_status"] == "complete" and meta["session_type"] == "exploration"
    assert meta["init_map"]["steps"] == 0 and meta["init_map"]["reason"] == "observe_only"
    assert meta["map_snapshot"]["known_cells"] > 500
    assert all(meta["streams"][r]["count"] > 0 for r in (
        "map", "map_pose", "map_lifecycle", "tf", "tf_static", "scan", "cloud_base",
        "odom", "rgb", "imu", "mid360_lidar", "mid360_imu", "lidar"))
    plans = [e for e in map(json.loads, (raw/"recording_events.jsonl").read_text().splitlines())
             if e["event"] == "frontier_plan"]
    assert plans and plans[0]["frontiers"] and plans[0]["area_m2"] > 1., plans
    assert not list(raw.glob("explore_step_*"))
    output = Path("datasets/small-room/session_001")
    with Path("assemble.log").open("w") as out:
        rc = subprocess.call(["python3", "scripts/assemble_dataset.py", "-s", "001"],
                             stdout=out, stderr=subprocess.STDOUT, timeout=60)
    assert not rc, Path("assemble.log").read_text()[-2200:]
    check = ["python3", "scripts/validate_go2_dataset.py", str(output), "--decode-media", "--require-motion"]
    report = subprocess.run(check, text=True, stdout=subprocess.PIPE, timeout=30)
    assert report.returncode == 0 and json.loads(report.stdout)["ok"], report.stdout
    print("PASS map and dataset", meta["init_map"], report.stdout)
    # A damaged copy must not validate. Restore the test output for inspection.
    grid = output/"map/grid.bin"
    old = grid.read_bytes()
    try:
        grid.write_bytes(old[:-1])
        failed = subprocess.run(check, text=True, stdout=subprocess.PIPE, timeout=30)
        assert failed.returncode and not json.loads(failed.stdout)["ok"]
    finally:
        grid.write_bytes(old)


def closed_loop():
    # Real ROS and Karto, deterministic synthetic chassis. No SportClient is instantiated.
    node = Node("go2_synthetic_chassis")
    ns = "/go2_init_sim"
    cloud = node.create_publisher(PointCloud2, "/utlidar/cloud_base", 10)
    odom = node.create_publisher(Odometry, "/utlidar/robot_odom", 10)
    pose = [0., 0., 0.]

    def publish():
        x, y, yaw = pose
        now = node.get_clock().now().to_msg()
        msg = Odometry(header=Header(stamp=now, frame_id="odom"), child_frame_id="base_link")
        msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
        msg.pose.pose.orientation.z = math.sin(yaw/2)
        msg.pose.pose.orientation.w = math.cos(yaw/2)
        odom.publish(msg)
        cloud.publish(create_cloud_xyz32(Header(stamp=now, frame_id="base_link"), list(room(x, y, yaw))))

    def simulate(runtime, plan, step):
        yaw = pose[2]
        dx, angle = plan["step_m"], plan["turn_rad"]
        assert 0 < abs(dx)+abs(angle) <= .2 and not dx*angle
        for _ in range(4):
            pose[0] += dx*math.cos(yaw)/4
            pose[1] += dx*math.sin(yaw)/4
            pose[2] += angle/4
            runtime.wait(.11)
        return dict(action=plan["action"], simulation=True, delta_xy_m_yaw_rad=[dx, 0., angle])

    node.create_timer(.08, publish)
    args = SimpleNamespace(map="synthetic_loop", generation=1, session="synthetic", parent=os.getppid())
    try:
        with Slam(node, ns) as slam:
            runtime = Runtime(args, node, slam, Outputs(node, ns, args))
            runtime.session = Path("synthetic_loop")
            runtime.session.mkdir()
            while slam.grid is None or slam.pose is None:
                runtime.tick()
            unknown = slam.grid.data.count(-1)
            explore(runtime, EXPLORE_ALL, 0, move=simulate)
            logs = list(map(json.loads, (runtime.session/"exploration_events.jsonl").read_text().splitlines()))
            plans = [e for e in logs if e["event"] == "frontier_plan"]
            assert 2 <= len(plans) <= 4 and logs[-1]["reason"] in ("no_frontiers", "visited")
            assert math.dist(plans[0]["pose"], plans[1]["pose"]) > .02
            assert slam.grid.data.count(-1) < unknown and plans[-1]["area_m2"] > plans[0]["area_m2"]
            assert not node.count_publishers("/api/sport/request") and not node.count_publishers("/cmd_vel")
            print("PASS closed loop (simulated chassis)", [d["action"] for d in plans[:-1]],
                  "unknown cells:", unknown, "->", slam.grid.data.count(-1))
    finally:
        node.destroy_node()


def main():
    if (Path.cwd() != Path("/work") or {n for _, n in socket.if_nameindex()} != {"lo"}
            or not __debug__ or Path("build").exists()):
        raise SystemExit("Only run via tests/run_go2_init_map.sh")
    os.environ.update(ROS_DOMAIN_ID="0", ROS_LOCALHOST_ONLY="0", GO2_NETWORK_INTERFACE="lo",
                      CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="lo"/>'
                                     '</Interfaces></General></Domain></CycloneDDS>')
    rclpy.init()
    closed_loop()
    room_node = RoomSensors()
    try:
        Path("synthetic.yaml").write_text(yaml.safe_dump(
            dict(source_frame="mid360", translation_xyz_m=[0, 0, 0], rotation_xyzw=[0, 0, 0, 1])))
        room_node.run_map("observe", "001", "--mid360-extrinsics", "synthetic.yaml")
        saved = [json.loads(line) for line in Path("raw/session_001/exploration_events.jsonl").read_text().splitlines()]
        assert saved[-2]["mid360_points"] > 0, saved
        validate()
        room_node.run_map("lost-cloud", "002")
        room_node.run_map("interrupt", "003")
        for sid in ("002", "003"):
            meta = yaml.safe_load(Path(f"raw/session_{sid}/meta.yaml").read_text())
            assert meta["recording_status"] == "incomplete" and not meta.get("map_snapshot")
        room_node.run_map("probe", "--probe")
        assert not Path("raw/session_004").exists()
        log = room_node.run_map("one-command", "--explore-all", "--validate-dataset")
        assert "GO2_RESULT" in log and not list(Path("raw/session_004").glob("explore_step_*"))
        output = Path("datasets/small-room/session_004")
        report = json.loads((output/"validation.json").read_text())
        assert report["ok"] and report["init_map"]["status"] == "BLOCKED"
        assert report["init_map"]["reason"] == "confirmation_required"
        strict = subprocess.run(["python3", "scripts/validate_go2_dataset.py", str(output),
                                 "--require-complete-exploration"], capture_output=True, text=True)
        assert strict.returncode == 1 and "未完成 Nav2 探索" in json.loads(strict.stdout)["error"]
        assert (output/"map/occupancy.pgm").is_file()
        full_simulation(room_node)
        room_node.run_map("resume", "006", "--resume-map", "datasets/small-room/session_001",
                          "--initial-pose", "0", "0", "0", "--no-mid360")
        meta = yaml.safe_load(Path("raw/session_006/meta.yaml").read_text())
        assert not meta["mid360_required"] and meta["resumed_from"]["map_id"] == "small-room"
        assert meta["map_snapshot"]["files"]["map/map.data"]["bytes"] > (
            meta["resumed_from"]["files"]["map/map.data"]["bytes"])
    finally:
        room_node.close()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

"""SQLite-backed exploration archive tests without ROS or hardware."""

from contextlib import closing, redirect_stdout, redirect_stderr
from io import StringIO
import json
import math
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import yaml

from scripts import assemble_dataset
from scripts.go2.explore import archive
from scripts.validate_go2_dataset import validate_dataset

if __package__:
    from . import test_validate_go2_dataset as fixtures
else:
    import test_validate_go2_dataset as fixtures


POSE_CSV = ("session_id,pose_id,t,source_time_ns,source_clock,frame_id,source_topic,x,y,z,qx,qy,qz,qw\n"
            "abc,map:0,11,9,ros_header,map,/private/pose,1,2,3,0,0,0,1\n")


def _grid(data):
    origin = Obj(position=Obj(x=1., y=-2., z=0.),
                 orientation=Obj(x=0., y=0., z=math.sqrt(.5), w=math.sqrt(.5)))
    return Obj(header=Obj(stamp=Obj(sec=0, nanosec=7), frame_id="map"),
               info=Obj(width=2, height=2, resolution=.05, origin=origin), data=data)


class MapArchive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name)
        (self.raw / "map").mkdir()
        for file in ("map.data", "map.posegraph"):
            (self.raw / "map" / file).write_bytes(file.encode())
        self.meta = dict(session_id="abc", map_id="hall", session_type="exploration", map_ref={"map_id": "hall"},
                         init_map=dict(status="PASS", session_id="abc", map_id="hall"),
                         topics=dict(map="/private/map", map_pose="/private/pose"),
                         streams={"map_pose": {"count": 1}}, capture_start_ns=10, capture_end_ns=20)
        info = {"rosbag2_bagfile_information": {"relative_file_paths": ["0.db3", "1.db3"]}}
        (self.raw / "metadata.yaml").write_text(yaml.safe_dump(info))
        for name, rows in (("0.db3", [(9, b"old"), (10, b"old"), (16, b"new"), (18, b"invalid")]),
                           ("1.db3", [(13, b"old"), (20, b"old")])):
            with closing(sqlite3.connect(self.raw / name)) as db:
                db.executescript("""
                    CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT, type TEXT);
                    CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB);
                    INSERT INTO topics VALUES(1, '/private/map', 'nav_msgs/msg/OccupancyGrid');
                """)
                db.executemany("INSERT INTO messages(topic_id,timestamp,data) VALUES(1,?,?)", rows)
                db.commit()
        self.grids = {b"old": _grid([0]*4), b"new": _grid([0, 100, -1, 50]), b"invalid": _grid([-1]*4)}
        decoder = patch.object(archive, "_decode_grid", side_effect=self.grids.__getitem__)
        decoder.start()
        self.addCleanup(decoder.stop)

    def test_newest_valid_in_window_across_overlapping_shards(self):
        snap = self.meta["map_snapshot"] = archive.finalize(self.raw, self.meta)
        self.assertEqual((snap["receive_time_ns"], snap["source_time_ns"], snap["known_cells"]), (16, 7, 3))
        self.assertEqual((self.raw / "map/grid.bin").read_bytes(), bytes([0, 100, 255, 50]))
        self.assertEqual((self.raw / "map/occupancy.pgm").read_bytes(), b"P5\n2 2\n255\n" + bytes([205, 205, 254, 0]))
        params = yaml.safe_load((self.raw / "map/occupancy.yaml").read_text())
        self.assertEqual(snap["map_export_version"], 2)
        # Decode with the exported thresholds, in bottom-up grid order.
        pgm = (self.raw / "map/occupancy.pgm").read_bytes().split(b"\n", 3)[3]

        def decode(px):
            p = (255 - px) / 255
            return 100 if p > params["occupied_thresh"] else 0 if p < params["free_thresh"] else -1

        self.assertEqual([decode(px) for px in pgm[2:] + pgm[:2]], [0, 100, -1, -1])
        self.assertEqual(params["origin"][:2], [1., -2.])
        self.assertAlmostEqual(params["origin"][2], math.pi / 2)
        self.assertEqual(len(snap["files"]), 5)
        archive.verify(self.raw, self.meta)
        for key, value in (("receive_time_ns", 20), ("session_id", "other"), ("map_id", "other"),
                           ("topic", "/other/map"), ("known_cells", 4), ("resolution_m", .01)):
            with self.subTest(key=key), patch.dict(snap, {key: value}), self.assertRaises(ValueError):
                archive.verify(self.raw, self.meta)
        for name in snap["files"]:
            path = self.raw / name
            original = path.read_bytes()
            path.write_bytes(original[::-1])
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "SHA-256"):
                archive.verify(self.raw, self.meta)
            path.write_bytes(original)

    def test_legacy_yaml_is_only_valid_for_legacy_snapshots(self):
        snap = self.meta["map_snapshot"] = archive.finalize(self.raw, self.meta)
        name = "map/occupancy.yaml"
        path = self.raw / name
        params = yaml.safe_load(path.read_text())
        params["free_thresh"] = .25
        path.write_text(yaml.safe_dump(params, sort_keys=False))
        snap["files"][name] = archive._digest(self.raw, name)
        with self.assertRaisesRegex(ValueError, "PGM"):
            archive.verify(self.raw, self.meta)
        del snap["map_export_version"]
        archive.verify(self.raw, self.meta)

    def test_no_latched_fallback_or_invalid_grids(self):
        self.meta["capture_start_ns"] = 17
        with self.assertRaisesRegex(ValueError, "窗内"):
            archive.finalize(self.raw, self.meta)
        self.meta["capture_start_ns"] = 16
        grid = self.grids[b"new"]
        for obj, key, value in ((grid, "data", [1]), (grid, "data", [-2]*4), (grid, "data", [101]*4),
                                (grid.info, "resolution", float("nan")), (grid.header, "frame_id", "odom"),
                                (grid.info.origin.orientation, "w", 0.)):
            with self.subTest(key=key, value=value), patch.object(obj, key, value), self.assertRaises(ValueError):
                archive.finalize(self.raw, self.meta)
        self.assertFalse((self.raw / "map/grid.bin").exists())

    def test_incomplete_graph_or_identity(self):
        for key, value in (("session_id", "other"), ("map_id", "other"), ("status", "FAIL")):
            with patch.dict(self.meta["init_map"], {key: value}), self.assertRaises(ValueError):
                archive.finalize(self.raw, self.meta)
        with patch.dict(self.meta["map_ref"], map_id="wrong"), self.assertRaises(ValueError):
            archive.finalize(self.raw, self.meta)
        observed = {"mode": "localization", "map_id": "hall"}
        with patch.dict(self.meta["map_ref"], observed=observed), self.assertRaises(ValueError):
            archive.finalize(self.raw, self.meta)
        (self.raw / "map/map.data").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "map.data"):
            archive.finalize(self.raw, self.meta)

    def test_pose_validation(self):
        for bad in ("other,map:0,11", "abc,map:0,20", "abc,map:0,9"):
            (self.raw / "map_pose.csv").write_text(POSE_CSV.replace("abc,map:0,11", bad))
            with self.assertRaises(ValueError):
                archive.pose_summary(self.raw, self.meta)
        for bad in ("odom,/private/pose,1", "map,/wrong,1", "map,/private/pose,nan"):
            (self.raw / "map_pose.csv").write_text(POSE_CSV.replace("map,/private/pose,1", bad))
            with self.assertRaises(ValueError):
                archive.pose_summary(self.raw, self.meta)

    def test_assemble_and_validate(self):
        data = fixtures.ValidateGo2Dataset()
        data.setUp()
        self.addCleanup(data.doCleanups)
        data.meta["streams"].update(self.meta["streams"])
        self.meta.update(streams=data.meta["streams"], capture_end_ns=data.meta["capture_end_ns"])
        data.meta.update(self.meta)
        data.meta.update(control_exit_code=0, motion_source=None, stop_reason="mapping_finished")
        data.meta["map_ref"]["observed"] = dict(map_id="hall", mode="mapping", generation=1)
        data.meta["init_map"].update(backend="slam_toolbox", strategy="frontier_greedy", step_limit=0,
                                     steps=0, area_m2=1., frontiers=0, reason="observe_only")
        ledger = [
            dict(event="exploration_started", step_limit=0, strategy="frontier_greedy"),
            dict(event="frontier_plan", step=0, frontiers=0, area_m2=1.),
            dict(event="map_saved", generation=1),
            dict(event="exploration_finished", status="PASS", steps=0, reason="observe_only", area_m2=1., frontiers=0),
        ]
        lines = (data.root/"recording_events.jsonl").read_text().splitlines()
        events = [json.dumps(dict(e, timestamp_ns=t, session_id="abc", run_id="abc", map_id="hall"))
                  for t, e in enumerate(ledger, 11)]
        (self.raw / "recording_events.jsonl").write_text("\n".join(lines[:1] + events + lines[1:]))
        data.meta["map_snapshot"] = archive.finalize(self.raw, data.meta)
        (self.raw / "meta.yaml").write_text(yaml.safe_dump(data.meta))
        args = Obj(only="map,nodes", skip_existing=True)

        def extract(script, paths, description):
            self.assertEqual(script, "extract_tf.py")
            data.write("map_pose.csv", POSE_CSV)
            return 0

        with patch.object(assemble_dataset, "run_script", extract), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            def process(name):
                return assemble_dataset._process_one("session_001", str(self.raw), str(data.root), name, args)

            self.assertEqual(process("wrong"), 1)
            self.assertEqual(process("hall"), 0)
            (self.raw / "map/map.data").unlink()
            self.assertEqual(process("hall"), 1)

        report = validate_dataset(data.root)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["map_pose"]["count"], 1)
        data.write("recording_events.jsonl", "\n".join(lines))
        self.assertFalse(validate_dataset(data.root)["ok"])
        data.write("recording_events.jsonl", (self.raw / "recording_events.jsonl").read_text())
        data.write("map_pose.csv", POSE_CSV.replace(",1,2,3,", ",1,3,2,"))
        self.assertIn("SHA-256", validate_dataset(data.root)["error"])
        data.write("map_pose.csv", POSE_CSV)
        data.meta["init_map"]["status"] = "FAIL"
        data.write("meta.yaml", yaml.safe_dump(data.meta))
        self.assertIn("init_map", validate_dataset(data.root)["error"])

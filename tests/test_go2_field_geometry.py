"""Measured UTLidar rays and cropped occupancy grids from GO2 on 2026-12-18."""
from importlib.util import find_spec
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest


@unittest.skipUnless(find_spec("numpy"), "requires numpy")
class FieldGeometry(unittest.TestCase):
    def test_single_static_returns_on_recorded_grids(self):
        from array import array
        from scripts.go2.explore.controller import decision
        from scripts.go2.explore.search import Search
        from scripts.go2.explore.slam import Slam

        path = Path(__file__).parent / "fixtures/go2_20261218_pivots.json"
        runs = json.loads(path.read_text())
        self.assertEqual(len(runs), 4)
        for r, count in zip(runs, (5, 18, 8, 6)):
            with self.subTest(stamp_ns=r["stamp_ns"]):
                x, y = r["origin"]
                cells = r["cells"]
                h, w = len(cells), len(cells[0])
                origin = NS(position=NS(x=x, y=y), orientation=NS(x=0, y=0, z=0, w=1))
                info = NS(origin=origin, resolution=r["resolution"], width=w, height=h)
                raw = array("b", ({"?": -1, "#": 100, ".": 0}[c] for row in cells for c in row))
                sec, ns = divmod(r["stamp_ns"], 10**9)
                grid = NS(header=NS(frame_id="map", stamp=NS(sec=sec, nanosec=ns)),
                          info=info, data=raw[:])
                slam = Slam(None, "/go2_init_recorded", tracking=True)
                # No pose or crossing-ray history is needed for static filtering.
                slam._on_grid(grid)
                self.assertIs(slam.observed_grid, grid)
                self.assertEqual(slam.isolated_cleared, count)
                expected = raw[:]
                for k, value in enumerate(raw):
                    row, col = divmod(k, w)
                    if value > 0 and not any(
                            cells[j][i] == "#" and (j, i) != (row, col)
                            for j in range(max(row-1, 0), min(row+2, h))
                            for i in range(max(col-1, 0), min(col+2, w))):
                        expected[k] = 0
                self.assertEqual(slam.grid.data, expected)
                self.assertIs(slam._navigation_grid(slam.grid), slam.grid)
                view = NS(grid=slam.grid, observed_grid=grid, pose=r["pose"])
                for strategy in ("frontier_greedy", "mrtsp"):
                    search = Search(strategy)
                    result = decision(view, [], navigation=True, search=search)
                    area = raw.count(0)*info.resolution**2
                    self.assertAlmostEqual(result["area_m2"], area)
                    self.assertAlmostEqual(search.progress_area, area)
                self.assertEqual(grid.data, raw)

    def test_nav2_static_grid_is_separate_from_observations(self):
        import yaml
        from scripts.go2.explore import nav2
        ns = "/go2_init_recorded"
        config = yaml.safe_load(nav2.parameters(Path(nav2.__file__).parent, ns, .15))[ns]
        for layer in ("local_costmap", "global_costmap"):
            params = config[layer][layer]["ros__parameters"]
            self.assertEqual(params["static_layer"]["map_topic"], ns + "/navigation_grid")
            self.assertEqual(params["obstacles"]["body"]["topic"], ns + "/scan")
            self.assertTrue(params["obstacles"]["body"]["marking"])

    def test_front_thigh_occlusion_preserves_adjacent_returns(self):
        import numpy as np
        from scripts.go2.control.self_filter import _thigh_shadow

        # Median FR/FL joint angles over 109 registered, stationary scans.
        q = [-.097804, .77194, -1.404233, .071886, .732034, -1.502411]
        points = np.array([[-.1301293, .3723865, -.1944762],
                           [-.0495547, .3871753, -.1521231],
                           [-.1670784, -.3757610, -.1597021],
                           [-.1529402, -.3794655, -.1887965],
                           [-.0609840, .4086465, -.1926843],
                           [-.0497946, .3931333, -.1758336]])
        angles = np.tile(q, (len(points), 1))
        np.testing.assert_array_equal(_thigh_shadow(points, angles, 0), [0, 0, 1, 1, 0, 0])
        np.testing.assert_array_equal(_thigh_shadow(points, angles, 1), [1, 1, 0, 0, 0, 0])

    def test_nav2_polygon_contains_radial_clearance(self):
        import numpy as np
        from scripts.go2.control.guard import HALF_LENGTH, HALF_WIDTH, MARGIN, padded_footprint

        p = np.array(padded_footprint())
        edge = np.roll(p, -1, axis=0) - p
        normals = np.column_stack((edge[:, 1], -edge[:, 0])) / np.linalg.norm(edge, axis=1)[:, None]
        # Each supporting line must enclose the original box plus the disk.
        distance = (normals*p).sum(axis=1) - abs(normals) @ [HALF_LENGTH, HALF_WIDTH]
        np.testing.assert_allclose(distance, MARGIN, atol=1e-9)
        np.testing.assert_allclose(abs(p).max(axis=0), [.45, .30], atol=1e-9)

    def test_recorded_turn_and_curve_windows(self):
        from scripts.go2.explore.planner import sweep_clear

        # Source rows run in increasing map y. Keep the unknown cells, not
        # just the two occupied endpoints blamed by the earlier controller.
        path = Path(__file__).parent / "fixtures/go2_20261218_sweeps.json"
        for r in json.loads(path.read_text()):
            with self.subTest(stamp_ns=r["stamp_ns"]):
                x, y = r["origin"]
                info = NS(origin=NS(position=NS(x=x, y=y)), resolution=r["resolution"],
                          width=len(r["cells"][0]), height=len(r["cells"]))
                data = bytes({"?": 255, "#": 100, ".": 0}[c] for row in r["cells"] for c in row)
                grid = NS(info=info, data=data)
                self.assertTrue(sweep_clear(grid, r["pose"], *r["cmd"], confirmed_origin=r["start"]))
                if r["session"] == 5:
                    # The same blind sector without the checked start stays unknown.
                    self.assertFalse(sweep_clear(grid, r["pose"], *r["cmd"]))
                self.assertEqual(grid.data, data)

    def test_rear_and_pivot_against_recorded_map_cells(self):
        from scripts.go2.explore.planner import sweep_clear
        from scripts.go2.explore.rear import MIN_COVERAGE, sector_coverage

        path = Path(__file__).parent / "fixtures/go2_20261218_pivots.json"
        for r in json.loads(path.read_text()):
            with self.subTest(stamp_ns=r["stamp_ns"]):
                x, y = r["origin"]
                info = NS(origin=NS(position=NS(x=x, y=y)), resolution=r["resolution"],
                          width=len(r["cells"][0]), height=len(r["cells"]))
                data = bytes({"?": 255, "#": 100, ".": 0}[c] for row in r["cells"] for c in row)
                grid = NS(info=info, data=data)
                self.assertAlmostEqual(sector_coverage(grid, r["start"]), r["rear"])
                self.assertLess(r["rear"], MIN_COVERAGE)
                conflict = {}
                self.assertFalse(sweep_clear(grid, r["pose"], *r["cmd"], confirmed_origin=r["start"],
                                             conflict=conflict))
                occupied = r["session"] == 7
                self.assertEqual(conflict["kind"], "occupied" if occupied else "unknown")
                clear = sweep_clear(grid, r["pose"], *r["cmd"], confirmed_origin=r["start"],
                                    verified_pivot=True)
                self.assertEqual(clear, not occupied)
                self.assertEqual(grid.data, data)

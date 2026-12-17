"""Raw UTLidar overlays must neither create nor remove navigation obstacles."""
from importlib.util import find_spec
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class EchoMapTest(unittest.TestCase):
    @staticmethod
    def cloud(xyz, frame, stamp=10):
        import numpy as np
        pts = np.zeros((len(xyz), 8), dtype="<f4")
        pts[:, :3] = xyz
        pts[:, 4] = 100
        pts[:, 6] = np.arange(len(xyz))*.001
        fields = [NS(name=n, offset=i, datatype=t) for n, i, t in (
            ("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("intensity", 16, 7),
            ("ring", 20, 4), ("time", 24, 7))]
        return NS(header=NS(frame_id=frame, stamp=NS(sec=stamp, nanosec=0)), width=len(xyz),
                  fields=fields, height=1, point_step=32, is_bigendian=False, data=pts.tobytes())

    def test_same_stamp_filter_projection_and_overlap(self):
        import numpy as np
        from scripts.go2.explore.echo_map import Echoes
        from scripts.go2.control.self_filter import LegFilter, SelfFilter

        legs = LegFilter()
        source = NS(position=NS(x=-1., y=-1., z=0.), orientation=NS(x=0., y=0., z=0., w=1.))
        grid = NS(info=NS(origin=source, width=40, height=40, resolution=.05),
                  header=NS(frame_id="map", stamp=NS(sec=10, nanosec=0)),
                  data=np.full(1600, -1, dtype=np.int8))
        grid.data[22*40+20] = 100
        original = grid.data.copy()
        slam = NS(grid=grid, pose=(0., 0., math.pi/2), legs=legs, self_filter=SelfFilter(legs),
                  _match_count=2, floor=None, map_self_hits=2, unconfirmed_map_hits=4)
        e = Echoes(slam)
        # The driver removed the final four returns. Only the fixed body
        # and the extended mapping envelope should appear in green.
        points = np.array([(1., 0., .1), (1., 1., .1), (2., 1., .1), (2., 0., .2),
                           (.12, -.02, -.15), (.41, .04, .05), (.24, .1, -.32), (.38, .02, .03)])
        base = self.cloud(points[:4], "base_link")
        local = (points - [.28, 0., 0.]) @ np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
        e.pair(self.cloud(local, "utlidar_lidar", stamp=9), base)
        self.assertFalse(e.hits)
        e.pair(self.cloud(local, "utlidar_lidar"), base)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"map.npz"
            m = e.save(path)
            self.assertEqual((m["pairs"], m["raw_body"], m["unresolved"]), (1, 1, 1))
            self.assertEqual((m["raw_envelope"], m["map_self_hits"], m["unconfirmed_map_hits"]), (1, 2, 4))
            self.assertEqual((m["self_cells"], m["occupied_overlap"]), (2, 1))
            with np.load(path) as out:
                self.assertEqual(out["self_hits"][22, 20], 1)
                self.assertEqual(out["self_hits"][27, 19], 1)
                self.assertEqual(out["uncertain"][28, 19], 1)
                np.testing.assert_array_equal(out["data"].ravel(), original)
        np.testing.assert_array_equal(grid.data, original)

    def test_grid_origin_rotation_and_outside_points(self):
        import numpy as np
        from scripts.go2.explore.echo_map import cells
        m = dict(origin=[2., 3., 0.], origin_yaw=math.pi/2, height=3, width=4, resolution=1.)
        result = cells(np.array([[.5, 5.5], [.5, 5.5], [2.1, 5.5], [.5, 8.5]]), m)
        self.assertEqual(result[1, 2], 2)
        self.assertEqual(result.sum(), 2)

    def test_bad_registration_cannot_create_self_labels(self):
        import numpy as np
        from scripts.go2.explore.echo_map import rigid_pair
        pts = np.zeros((5, 8))
        pts[:, 6] = np.arange(5)*.001
        with self.assertRaises(ValueError):
            rigid_pair(pts, pts)
        pts[1:4, :3] = np.eye(3)
        with self.assertRaises(ValueError):
            rigid_pair(pts, pts*[-1, 1, 1, 1, 1, 1, 1, 1])

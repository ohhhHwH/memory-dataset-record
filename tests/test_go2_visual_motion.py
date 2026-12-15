"""Synthetic image sequences. No camera, DDS, or SDK required."""
import json
import unittest

from scripts.go2.control.vision import estimate_motion

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None


@unittest.skipUnless(cv2 is not None, "OpenCV and NumPy required")
class VisualMotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(83)
        cls.scene = cv2.GaussianBlur(rng.integers(0, 256, (270, 480), dtype=np.uint8), (5, 5), 1)

    def clip(self, dx=0, dy=0, zoom=0, image=None):
        image = self.scene if image is None else image
        frames = []
        for i, fraction in enumerate((0., 0., .25, .50, .75, 1., 1.)):
            m = cv2.getRotationMatrix2D((240, 135), 0., 1 + zoom * fraction)
            m[:, 2] += (dx * fraction, dy * fraction)
            frames.append((i * 200_000_000, cv2.warpAffine(image, m, (480, 270))))
        return frames

    def estimate(self, frames, action="turn-left"):
        result = estimate_motion(frames, action)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["frames"], len(frames))
        self.assertTrue(result["explanation"])
        return result

    def test_turn_sign_and_mismatch(self):
        for dx, action, expected in ((26, "turn-left", True), (-24, "turn-right", True),
                                     (-20, "turn-left", False), (22, "turn-right", False)):
            with self.subTest(action=action, dx=dx):
                result = self.estimate(self.clip(dx, 2), action)
                self.assertTrue(result["reliable"])
                self.assertIs(result["consistent"], expected)
                self.assertAlmostEqual(result["dx_px"], dx, delta=1)
                self.assertAlmostEqual(result["dy_px"], 2, delta=1)
                self.assertGreaterEqual(result["inliers"], 20)

    def test_main_background_outvotes_a_moving_foreground(self):
        frames = self.clip(dx=20)
        for (_, image), (_, other) in zip(frames, self.clip(dx=-12)):
            image[70:200, 150:330] = other[70:200, 150:330]
        result = self.estimate(frames)
        self.assertIs(result["consistent"], True)
        self.assertAlmostEqual(result["dx_px"], 20, delta=1)

    def test_wide_angle_turn_changes_shift_across_image(self):
        y, x = np.indices(self.scene.shape, dtype=np.float32)
        for sign, direction in ((1, "turn-left"), (-1, "turn-right")):
            frames = []
            for i in range(15):
                dx = sign * (28 + 21*np.cos((x-240)/112)) * (i/14)
                frames.append((i, cv2.remap(self.scene, x-dx, y, cv2.INTER_LINEAR)))
            result = self.estimate(frames, direction)
            self.assertTrue(result["consistent"])
            self.assertEqual(result["method"], "grid_flow")
            self.assertGreaterEqual(result["regions"], 6)

    def test_ambiguous_and_non_turn_observations_stay_neutral(self):
        for clip, action in ((self.clip(), "turn-left"), (self.clip(1, 12), "turn-left"),
                             (self.clip(zoom=.08), "turn-right"), (self.clip(18), "forward"),
                             (self.clip(-18), "backward")):
            self.assertIsNone(self.estimate(clip, action)["consistent"])

    def test_local_texture_and_malformed_clips_are_insufficient(self):
        blank = np.zeros_like(self.scene)
        patch = blank.copy()
        patch[95:175, 185:295] = self.scene[95:175, 185:295]
        valid = self.clip(dx=20)
        for frames in ([], valid[:2], valid[::-1], self.clip(image=blank), self.clip(dx=20, image=patch),
                       valid[:2] + [(500_000_000, blank[:-1])], valid[:2] + [(500_000_000, blank.astype(float))]):
            result = self.estimate(frames)
            self.assertFalse(result["reliable"])
            self.assertIsNone(result["consistent"])
            self.assertIsNone(result["dx_px"])


if __name__ == "__main__":
    unittest.main()

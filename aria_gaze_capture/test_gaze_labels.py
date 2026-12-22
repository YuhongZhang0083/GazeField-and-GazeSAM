#!/usr/bin/env python3
"""
Tests for the ground-truth gaze labels.

The geometry here is the part that silently ruins a dataset if it is wrong: a
mislabelled angle produces a plausible-looking but warped map. So these check
the physics directly — vergence magnitude, parallax sign, and the failure the
naive `-head_rotation` label would have introduced.

    python3 -m unittest test_gaze_labels -v
"""
from __future__ import annotations

import math
import unittest

from gaze_labels import (DEFAULT_EYE_FORWARD_M, DEFAULT_EYE_UP_M,
                         DEFAULT_HALF_IPD_M, Mat3, decompose, eye_offsets,
                         gaze_angles, label_session)


def rotation_about_user_up(degrees: float) -> Mat3:
    """
    Head yaw: a rotation about the face frame's up axis, +y.

    With the identity rotation the face frame coincides with the camera frame,
    which is consistent — the face's +z points out toward the phone, and the
    camera's +z points back from the scene the same way.
    """
    t = math.radians(degrees)
    c, s = math.cos(t), math.sin(t)
    return Mat3([[c, 0, s],
                 [0, 1, 0],
                 [-s, 0, c]])


def column_major(rotation: Mat3, translation) -> list[float]:
    m = rotation.m
    return [m[0][0], m[1][0], m[2][0], 0.0,
            m[0][1], m[1][1], m[2][1], 0.0,
            m[0][2], m[1][2], m[2][2], 0.0,
            float(translation[0]), float(translation[1]), float(translation[2]), 1.0]


IDENTITY = Mat3([[1, 0, 0], [0, 1, 0], [0, 0, 1]])


class VergenceTests(unittest.TestCase):
    """The two eyes converge, so they cannot share one label."""

    def setUp(self):
        self.offsets = eye_offsets()
        self.dot = (0.0, 0.0, 0.0)

    def _head_at(self, distance_m: float):
        """Head straight ahead, `distance_m` from the dot (face at -z)."""
        return IDENTITY, (0.0, 0.0, -distance_m)

    def test_eyes_converge_on_a_near_dot(self):
        rot, trans = self._head_at(0.35)
        left = gaze_angles(rot, trans, self.offsets["left"], self.dot)
        right = gaze_angles(rot, trans, self.offsets["right"], self.dot)

        # Each eye turns toward the nose, i.e. opposite directions.
        self.assertLess(left[0] * right[0], 0,
                        "left and right yaw must have opposite signs")
        self.assertAlmostEqual(left[0], -right[0], places=6)

    def test_vergence_magnitude_matches_the_geometry(self):
        distance = 0.35
        rot, trans = self._head_at(distance)
        left = gaze_angles(rot, trans, self.offsets["left"], self.dot)

        # atan(half-IPD / depth from the eye to the dot).
        depth = distance - DEFAULT_EYE_FORWARD_M
        expected = math.degrees(math.atan2(DEFAULT_HALF_IPD_M, depth))
        self.assertAlmostEqual(abs(left[0]), expected, places=6)

    def test_vergence_grows_as_the_dot_gets_closer(self):
        """
        The reason per-eye labels matter here but not on the chin rest.

        The reference setup fixed the distance at 45 cm, making vergence a
        constant each eye's map could absorb. Here it varies across a session.
        """
        near = gaze_angles(*self._head_at(0.30), self.offsets["left"], self.dot)
        far = gaze_angles(*self._head_at(0.60), self.offsets["left"], self.dot)

        self.assertGreater(abs(near[0]), abs(far[0]))
        swing = abs(near[0]) - abs(far[0])
        self.assertGreater(swing, 2.0,
                           "a >2 deg swing cannot be absorbed as a constant bias")

    def test_cyclopean_eye_looks_straight_ahead(self):
        rot, trans = self._head_at(0.35)
        angles = gaze_angles(rot, trans, self.offsets["cyclopean"], self.dot)
        self.assertAlmostEqual(angles[0], 0.0, places=6)


class ParallaxTests(unittest.TestCase):
    """Head rotation alone does not give the gaze angle."""

    def setUp(self):
        self.offsets = eye_offsets()
        self.dot = (0.0, 0.0, 0.0)

    def test_naive_negated_head_angle_is_badly_wrong(self):
        """
        REGRESSION for the labelling trap.

        Using -(head yaw) as the label looks right and is not. The eye sits
        forward of the head's rotation centre, so a near dot needs a different
        rotation than the head performed.
        """
        distance = 0.35
        worst = 0.0
        for head_yaw in (0, 10, 20, 30):
            rot = rotation_about_user_up(head_yaw)
            trans = (0.0, 0.0, -distance)
            yaw, _ = gaze_angles(rot, trans, self.offsets["cyclopean"], self.dot)
            worst = max(worst, abs(yaw - (-head_yaw)))
        self.assertGreater(worst, 3.0,
                           "if this ever falls low, the naive label became viable "
                           "and this module's reason for existing changed")

    def test_error_varies_with_pose_so_it_cannot_be_calibrated_away(self):
        """
        The dangerous part: a *constant* offset would wash out in the fit. This
        one changes with pose, so it warps the map instead of shifting it.
        """
        distance = 0.35
        errors = []
        for head_yaw in (0, 15, 30):
            rot = rotation_about_user_up(head_yaw)
            yaw, _ = gaze_angles(rot, (0.0, 0.0, -distance),
                                 self.offsets["cyclopean"], self.dot)
            errors.append(yaw - (-head_yaw))
        spread = max(errors) - min(errors)
        self.assertGreater(spread, 2.0, "a pose-dependent error, not a bias")

    def test_gaze_angle_opposes_head_rotation(self):
        """Turn the head one way, the eye must turn the other to hold fixation."""
        for head_yaw in (10, 25):
            rot = rotation_about_user_up(head_yaw)
            yaw, _ = gaze_angles(rot, (0.0, 0.0, -0.35),
                                 self.offsets["cyclopean"], self.dot)
            self.assertLess(yaw, 0, "gaze must swing opposite to the head")

    def test_pitch_responds_to_a_dot_below_the_camera_axis(self):
        """
        The fixation dot sits a few centimetres below the front camera, so a
        head level with the camera has to gaze slightly downward to hold it.
        """
        at_camera = gaze_angles(IDENTITY, (0.0, 0.0, -0.35),
                                self.offsets["cyclopean"], (0.0, 0.0, 0.0))
        below = gaze_angles(IDENTITY, (0.0, 0.0, -0.35),
                            self.offsets["cyclopean"], (0.0, -0.04, 0.0))
        self.assertLess(below[1], at_camera[1],
                        "moving the dot down must lower the gaze pitch")


class DecomposeTests(unittest.TestCase):

    def test_round_trips_a_column_major_transform(self):
        rot = rotation_about_user_up(20)
        result = decompose(column_major(rot, (0.01, -0.02, -0.35)))
        self.assertIsNotNone(result)
        got_rot, got_trans = result
        for got, want in zip(got_trans, (0.01, -0.02, -0.35)):
            self.assertAlmostEqual(got, want, places=6)
        for grow, wrow in zip(got_rot.m, rot.m):
            for g, w in zip(grow, wrow):
                self.assertAlmostEqual(g, w, places=6)

    def test_rejects_non_finite_and_scaled_matrices(self):
        self.assertIsNone(decompose([float("nan")] * 16))
        self.assertIsNone(decompose([0.0] * 16))          # zero scale
        self.assertIsNone(decompose(column_major(IDENTITY, (0, 0, -0.3))[:15]))
        scaled = column_major(IDENTITY, (0, 0, -0.3))
        scaled[0] = 3.0                                    # scale far from 1
        self.assertIsNone(decompose(scaled))

    def test_transpose_mul_vec_matches_an_explicit_transpose(self):
        rot = rotation_about_user_up(37)
        v = (0.3, -0.4, 0.5)
        transposed = Mat3([[rot.m[j][i] for j in range(3)] for i in range(3)])
        for got, want in zip(rot.transpose_mul_vec(v), transposed.mul_vec(v)):
            self.assertAlmostEqual(got, want, places=9)


class SessionTests(unittest.TestCase):

    def _document(self, samples, **metadata):
        base = {"dotCameraFrameXMeters": 0.0, "dotCameraFrameYMeters": 0.0,
                "dotCameraFrameZMeters": 0.0}
        base.update(metadata)
        return {"metadata": base, "samples": samples}

    def _sample(self, head_yaw=0.0, distance=0.35, **extra):
        sample = {
            "timestampUnix": 1000.0,
            "arFrameTimestamp": 5.0,
            "sessionElapsedSeconds": 1.0,
            "protocolPhase": "sweep",
            "headReferenceDistanceMeters": distance,
            "cameraFromFaceTransform": column_major(
                rotation_about_user_up(head_yaw), (0.0, 0.0, -distance)),
        }
        sample.update(extra)
        return sample

    def test_emits_both_eyes_by_default(self):
        rows = list(label_session(self._document([self._sample()])))
        self.assertEqual(len(rows), 1)
        for key in ("left_yaw_deg", "left_pitch_deg",
                    "right_yaw_deg", "right_pitch_deg"):
            self.assertIn(key, rows[0])
        self.assertNotIn("cyclopean_yaw_deg", rows[0])

    def test_cyclopean_mode_emits_one_label(self):
        rows = list(label_session(self._document([self._sample()]), cyclopean=True))
        self.assertIn("cyclopean_yaw_deg", rows[0])
        self.assertNotIn("left_yaw_deg", rows[0])

    def test_host_time_is_added_when_the_session_was_paired(self):
        doc = self._document([self._sample()], ariaClockOffsetSeconds=12.5)
        row = next(iter(label_session(doc)))
        self.assertAlmostEqual(row["host_unix_s"], 1012.5, places=9)

    def test_unpaired_session_has_no_host_time(self):
        row = next(iter(label_session(self._document([self._sample()]))))
        self.assertNotIn("host_unix_s", row)

    def test_samples_without_a_transform_are_skipped_not_fatal(self):
        doc = self._document([
            self._sample(),
            {"timestampUnix": 1001.0},                       # no transform
            {"timestampUnix": 1002.0, "cameraFromFaceTransform": [0.0] * 16},
            self._sample(head_yaw=15),
        ])
        self.assertEqual(len(list(label_session(doc))), 2)

    def test_a_swept_session_spans_a_sensible_field(self):
        doc = self._document([self._sample(head_yaw=y)
                              for y in range(-30, 31, 5)])
        yaws = [r["left_yaw_deg"] for r in label_session(doc)]
        self.assertGreater(max(yaws) - min(yaws), 45,
                           "a +/-30 deg head sweep must produce a wide gaze field")


if __name__ == "__main__":
    unittest.main()

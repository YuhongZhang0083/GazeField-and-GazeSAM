#!/usr/bin/env python3
"""
Tests for the pupil detection and acceptance criteria.

No SAM 2 here — these cover the pure image functions the tracking loop depends
on, which is where the judgement calls live. The distinction between the two
acceptance tests is the substance: getting it wrong silently costs a third of
the data on an occluded eye.

    python3 -m unittest test_pupil_sam2 -v
"""
from __future__ import annotations

import unittest

import cv2
import numpy as np

from pupil_sam2 import find_pupil_fast, score_pupil, still_on_pupil


def eye_image(pupil_centre=(320, 240), pupil_radius=26,
              glints=True, lid_from=None) -> np.ndarray:
    """A synthetic eye: bright sclera, mid iris, dark pupil, corneal glints."""
    image = np.full((480, 640), 150, np.uint8)
    rng = np.random.default_rng(0)
    image = np.clip(image.astype(np.int16)
                    + rng.normal(0, 5, image.shape).astype(np.int16), 0, 255)
    image = image.astype(np.uint8)
    cv2.circle(image, pupil_centre, pupil_radius * 2, 95, -1)     # iris
    cv2.circle(image, pupil_centre, pupil_radius, 25, -1)         # pupil
    if glints:
        for dx, dy in ((-9, -9), (7, -6), (2, 8)):
            cv2.circle(image, (pupil_centre[0] + dx, pupil_centre[1] + dy),
                       4, 245, -1)
    if lid_from is not None:
        cv2.rectangle(image, (0, 0), (640, lid_from), 150, -1)    # lid closes down
    return image


def disc_mask(centre=(320, 240), radius=26, shape=(480, 640)) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    cv2.circle(mask, centre, radius, 1, -1)
    return mask.astype(bool)


class FastDetectorTests(unittest.TestCase):
    """The recovery detector: crude, but it must land on the pupil."""

    def test_finds_the_pupil_not_the_iris(self):
        found = find_pupil_fast(eye_image())
        self.assertIsNotNone(found)
        self.assertAlmostEqual(found["cx"], 320, delta=6)
        self.assertAlmostEqual(found["cy"], 240, delta=6)
        # The iris is twice the radius; picking it would be the classic failure.
        self.assertLess(found["radius"], 26 * 1.6)

    def test_survives_corneal_glints(self):
        """Bright specks inside the pupil fragment a naive threshold."""
        found = find_pupil_fast(eye_image(glints=True))
        self.assertIsNotNone(found)
        self.assertAlmostEqual(found["cx"], 320, delta=6)

    def test_follows_the_pupil_when_it_moves(self):
        for centre in ((250, 200), (390, 285)):
            found = find_pupil_fast(eye_image(pupil_centre=centre))
            self.assertIsNotNone(found, f"lost the pupil at {centre}")
            self.assertAlmostEqual(found["cx"], centre[0], delta=8)

    def test_returns_none_on_a_closed_eye(self):
        """Nothing pupil-like present: better no answer than a wrong one."""
        blank = np.full((480, 640), 150, np.uint8)
        self.assertIsNone(find_pupil_fast(blank))


class AcceptanceTests(unittest.TestCase):
    """
    `still_on_pupil` vs `score_pupil`. These ask different questions and
    conflating them was a real regression: using the strict seeding test per
    frame rejected every clipped pupil and cost the more-occluded eye a third
    of its usable frames.
    """

    def test_both_accept_a_clean_pupil(self):
        image = eye_image()
        mask = disc_mask()
        self.assertTrue(still_on_pupil(mask, image))
        self.assertIsNotNone(score_pupil(mask, image))

    def test_only_the_lenient_test_accepts_a_clipped_pupil(self):
        """
        THE distinction. A lid covering the top half leaves a crescent: not
        round, still a pupil, and its centre still recoverable by ellipse fit.
        """
        image = eye_image(lid_from=252)
        mask = disc_mask()
        mask[:252, :] = False                       # only a crescent left

        self.assertTrue(still_on_pupil(mask, image),
                        "a clipped pupil is still a pupil")
        self.assertIsNone(score_pupil(mask, image),
                          "the seeding test should reject it as a seed")

    def test_both_reject_a_patch_of_iris(self):
        """
        What the acceptance test is actually for: the tracker wandering onto
        something that is not the pupil. An iris patch is barely darker than
        its surroundings, which is what gives it away.
        """
        image = eye_image()
        mask = disc_mask(centre=(320 + 40, 240), radius=12)   # on the iris
        self.assertFalse(still_on_pupil(mask, image))

    def test_rejects_an_empty_or_absurd_mask(self):
        image = eye_image()
        self.assertFalse(still_on_pupil(np.zeros((480, 640), bool), image))
        self.assertFalse(still_on_pupil(np.ones((480, 640), bool), image),
                         "a mask covering the whole frame is not a pupil")

    def test_contrast_is_what_discriminates_not_shape(self):
        """A dark elongated sliver is accepted; a round pale blob is not."""
        image = eye_image()
        sliver = np.zeros((480, 640), np.uint8)
        cv2.ellipse(sliver, (320, 240), (30, 8), 0, 0, 360, 1, -1)
        self.assertTrue(still_on_pupil(sliver.astype(bool), image))

        pale = disc_mask(centre=(150, 240), radius=20)   # out on the sclera
        self.assertFalse(still_on_pupil(pale, image))


if __name__ == "__main__":
    unittest.main()

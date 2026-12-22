#!/usr/bin/env python3
"""
Tests for the clock alignment and join that turn two recordings into one dataset.

The join is where a paired session quietly goes wrong: a constant clock error or
a sloppy tolerance pairs each pupil with a head pose from a slightly different
moment, and because the head is moving the result is a smooth, plausible, wrong
map. These tests pin the alignment arithmetic and the rejection rules.

    python3 -m unittest test_gaze_field -v
"""
from __future__ import annotations

import csv
import os
import tempfile
import unittest

import numpy as np

from gaze_field import aria_clock_to_host, join_on_time


def write_csv(path: str, rows: list[dict]) -> str:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


class ClockAnchorTests(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def _frames(self, rows):
        return write_csv(os.path.join(self.dir, "eye_frames.csv"), rows)

    def test_recovers_a_constant_offset(self):
        offset = 1_700_000_000.0
        rows = [{"frame_index": i,
                 "capture_timestamp_ns": int(i * 0.05e9),
                 "host_recv_unix_s": i * 0.05 + offset}
                for i in range(50)]
        self.assertAlmostEqual(aria_clock_to_host(self._frames(rows)), offset, places=6)

    def test_median_ignores_receive_jitter(self):
        """
        Capture timestamps are hardware-clean; arrival times are not. A few late
        frames must not drag the anchor, which is why this is a median.
        """
        offset = 1_700_000_000.0
        rows = []
        for i in range(50):
            jitter = 0.5 if i % 10 == 0 else 0.0   # occasional very late arrival
            rows.append({"frame_index": i,
                         "capture_timestamp_ns": int(i * 0.05e9),
                         "host_recv_unix_s": i * 0.05 + offset + jitter})
        recovered = aria_clock_to_host(self._frames(rows))
        self.assertAlmostEqual(recovered, offset, places=6)

    def test_missing_and_malformed_rows_are_skipped(self):
        offset = 1_700_000_000.0
        rows = [{"frame_index": 0, "capture_timestamp_ns": "", "host_recv_unix_s": ""},
                {"frame_index": 1, "capture_timestamp_ns": "bad", "host_recv_unix_s": "x"},
                {"frame_index": 2, "capture_timestamp_ns": int(0.10e9),
                 "host_recv_unix_s": 0.10 + offset}]
        self.assertAlmostEqual(aria_clock_to_host(self._frames(rows)), offset, places=6)

    def test_returns_none_when_nothing_is_usable(self):
        rows = [{"frame_index": 0, "capture_timestamp_ns": "", "host_recv_unix_s": ""}]
        self.assertIsNone(aria_clock_to_host(self._frames(rows)))


class JoinTests(unittest.TestCase):

    OFFSET = 1_700_000_000.0

    def _pupils(self, count=20, period=0.05, start_ns=0):
        return [{"frame_index": i,
                 "capture_timestamp_ns": int(start_ns + i * period * 1e9),
                 "left_pupil_cx": 270 + i, "left_pupil_cy": 163,
                 "right_pupil_cx": 1010 + i, "right_pupil_cy": 175,
                 "n_pupil": 2}
                for i in range(count)]

    def _labels(self, count=60, period=1 / 60, offset_s=0.0):
        return [{"host_unix_s": self.OFFSET + offset_s + i * period,
                 "left_yaw_deg": i * 0.5, "left_pitch_deg": -i * 0.2,
                 "right_yaw_deg": i * 0.5 - 9, "right_pitch_deg": -i * 0.2}
                for i in range(count)]

    def test_pairs_every_frame_when_the_clocks_agree(self):
        joined = join_on_time(self._pupils(), self._labels(), self.OFFSET)
        self.assertEqual(len(joined), 20)
        self.assertLess(max(r["match_delta_s"] for r in joined), 0.02)

    def test_carries_both_eyes_through(self):
        row = join_on_time(self._pupils(1), self._labels(), self.OFFSET)[0]
        for key in ("left_pupil_cx", "left_yaw_deg", "right_pupil_cx", "right_yaw_deg"):
            self.assertIn(key, row)

    def test_frames_beyond_the_tolerance_are_dropped_not_stretched(self):
        """
        The head is moving, so pairing across a gap invents a pose. Dropping is
        the only safe response.
        """
        # Labels stop after 0.1 s; pupils run for a full second.
        joined = join_on_time(self._pupils(20), self._labels(count=6),
                              self.OFFSET, tolerance_s=0.030)
        self.assertLess(len(joined), 20)
        self.assertLessEqual(max(r["match_delta_s"] for r in joined), 0.030)

    def test_uncorrected_latency_mislabels_rather_than_dropping_frames(self):
        """
        The insidious part of a timing error: with labels at 60 Hz, an 80 ms skew
        still finds a match for every frame — just the *wrong* one. Nothing is
        dropped, no warning appears, and the map comes out smoothly wrong.

        Here the head sweeps at 100 deg/s, so 80 ms of skew is 8 deg of yaw
        error. The correction has to remove it.
        """
        sweep_deg_per_s = 100.0
        labels = [{"host_unix_s": self.OFFSET + i / 60.0,
                   "left_yaw_deg": sweep_deg_per_s * (i / 60.0),
                   "left_pitch_deg": 0.0,
                   "right_yaw_deg": sweep_deg_per_s * (i / 60.0),
                   "right_pitch_deg": 0.0}
                  for i in range(120)]
        # Frames arrive 80 ms after the instant they depict.
        pupils = self._pupils(count=10, start_ns=int(0.080e9))

        def mean_error(latency_s):
            joined = join_on_time(pupils, labels, self.OFFSET,
                                  latency_s=latency_s, tolerance_s=0.030)
            self.assertEqual(len(joined), 10, "frames are matched either way")
            errors = []
            for row, pupil in zip(joined, pupils):
                true_time = float(pupil["capture_timestamp_ns"]) * 1e-9 - 0.080
                errors.append(abs(row["left_yaw_deg"] - sweep_deg_per_s * true_time))
            return sum(errors) / len(errors)

        self.assertGreater(mean_error(0.0), 7.0,
                           "uncorrected, an 80 ms skew is ~8 deg of yaw error")
        self.assertLess(mean_error(0.080), 1.0,
                        "correcting the latency must remove almost all of it")

    def test_frames_missing_a_pupil_are_skipped(self):
        pupils = self._pupils(5)
        pupils[2]["n_pupil"] = 1
        pupils[2]["right_pupil_cx"] = None
        self.assertEqual(len(join_on_time(pupils, self._labels(), self.OFFSET)), 4)

    def test_per_eye_validity_flags_are_honoured_independently(self):
        """
        The two eyes fail at *different* times — at a gaze extreme one pupil
        turns toward the nose and is foreshortened while the other is fully
        exposed. On real footage this anti-correlation meant demanding both eyes
        kept only 86 of 300 frames, against 161 and 203 usable individually.

        The maps are fitted per eye, so each eye must be joined on its own flag.
        """
        pupils = self._pupils(10)
        for index, row in enumerate(pupils):
            # Alternate which eye is usable; never both.
            row["left_valid"] = 1 if index % 2 == 0 else 0
            row["right_valid"] = 0 if index % 2 == 0 else 1
            row["n_pupil"] = 1

        left = join_on_time(pupils, self._labels(), self.OFFSET, eyes=("left",))
        right = join_on_time(pupils, self._labels(), self.OFFSET, eyes=("right",))
        both = join_on_time(pupils, self._labels(), self.OFFSET)

        self.assertEqual(len(left), 5)
        self.assertEqual(len(right), 5)
        self.assertEqual(len(both), 0, "no frame has both eyes usable here")

    def test_validity_flag_wins_over_the_combined_count(self):
        pupils = self._pupils(4)
        for row in pupils:
            row["n_pupil"] = 2          # would pass the old gate
            row["left_valid"] = 0       # but this eye is flagged bad
            row["right_valid"] = 1
        self.assertEqual(len(join_on_time(pupils, self._labels(),
                                          self.OFFSET, eyes=("left",))), 0)
        self.assertEqual(len(join_on_time(pupils, self._labels(),
                                          self.OFFSET, eyes=("right",))), 4)

    def test_frames_without_a_capture_timestamp_are_skipped(self):
        pupils = self._pupils(5)
        pupils[1]["capture_timestamp_ns"] = -1
        pupils[3]["capture_timestamp_ns"] = ""
        self.assertEqual(len(join_on_time(pupils, self._labels(), self.OFFSET)), 3)

    def test_unordered_labels_are_still_matched(self):
        labels = self._labels()
        labels.reverse()
        joined = join_on_time(self._pupils(), labels, self.OFFSET)
        self.assertEqual(len(joined), 20)

    def test_unpaired_session_is_a_clear_error(self):
        labels = [{"left_yaw_deg": 1.0}]   # no host_unix_s: recorded without the relay
        with self.assertRaises(SystemExit) as caught:
            join_on_time(self._pupils(), labels, self.OFFSET)
        self.assertIn("host_unix_s", str(caught.exception))

    def test_match_quality_is_reported_for_every_row(self):
        for row in join_on_time(self._pupils(), self._labels(), self.OFFSET):
            self.assertGreaterEqual(row["match_delta_s"], 0.0)


if __name__ == "__main__":
    unittest.main()

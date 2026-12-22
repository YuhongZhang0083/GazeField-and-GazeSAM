#!/usr/bin/env python3
"""
Tests for the annotated-video renderer.

The substance here is the frame pairing. A strided run numbers its rows by the
ORIGINAL frame index, and pairing row k with the k'th frame of the video draws
every pupil on the wrong frame — an error that grows as the clip runs. It looks
exactly like the tracker drifting off the pupil, so a correct track gets thrown
away on the strength of a broken picture.

    python3 -m unittest test_pupil_trajectory -v
"""
from __future__ import annotations

import os
import tempfile
import unittest

import cv2
import numpy as np

from pupil_trajectory import render_video


def synthetic_session(directory: str, frame_count: int, stride: int,
                      size=(120, 240)) -> list[dict]:
    """
    An eye video whose pupil is drawn at a position that encodes the frame
    number, plus the rows a strided tracker would have produced for it.
    """
    height, width = size
    writer = cv2.VideoWriter(os.path.join(directory, "eye.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), 20.0,
                             (width, height))
    for frame_no in range(frame_count):
        frame = np.zeros((height, width, 3), np.uint8)
        # A bright dot whose x position is a strictly increasing function of the
        # frame number, so "which frame is this?" is readable from the picture.
        cv2.circle(frame, (10 + frame_no, height // 2), 4, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()

    rows = []
    for frame_no in range(0, frame_count, stride):
        rows.append({
            "frame_index": str(frame_no),
            "left_pupil_cx": str(10 + frame_no),
            "left_pupil_cy": str(height // 2),
            "left_area_px": "100",
            "left_valid": "1",
            "right_pupil_cx": "",
            "right_pupil_cy": "",
            "right_valid": "1",
        })
    return rows


def marker_x(frame: np.ndarray) -> int:
    """Horizontal centre of the bright synthetic pupil."""
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    xs = np.where(grey.max(axis=0) > 200)[0]
    return int(xs.mean())


class FramePairingTests(unittest.TestCase):

    def _render(self, frame_count: int, stride: int):
        directory = tempfile.mkdtemp()
        rows = synthetic_session(directory, frame_count, stride)
        out = os.path.join(directory, "tracked.mp4")
        render_video(directory, rows, out, trail_frames=0)
        capture = cv2.VideoCapture(out)
        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        capture.release()
        return rows, frames

    def test_stride_one_is_unchanged(self):
        rows, frames = self._render(frame_count=20, stride=1)
        self.assertEqual(len(frames), len(rows))

    def test_each_measurement_lands_on_its_own_frame(self):
        """
        THE regression. With stride 2 the old renderer drew row k on frame k,
        so the annotation ran ahead of the picture by k frames.
        """
        rows, frames = self._render(frame_count=40, stride=2)
        self.assertEqual(len(frames), len(rows),
                         "one output frame per measurement")
        for row, frame in zip(rows, frames):
            expected = float(row["left_pupil_cx"])
            self.assertAlmostEqual(
                marker_x(frame), expected, delta=3,
                msg=(f"frame {row['frame_index']} shows a pupil at "
                     f"{marker_x(frame)} but was annotated at {expected}"))

    def test_a_larger_stride_still_pairs_correctly(self):
        rows, frames = self._render(frame_count=60, stride=5)
        self.assertEqual(len(frames), len(rows))
        for row, frame in zip(rows, frames):
            self.assertAlmostEqual(marker_x(frame),
                                   float(row["left_pupil_cx"]), delta=3)

    def test_frames_without_a_measurement_are_skipped(self):
        """Rows may be missing where the pupil was lost, not merely strided."""
        directory = tempfile.mkdtemp()
        rows = synthetic_session(directory, 30, stride=1)
        del rows[5:10]
        out = os.path.join(directory, "tracked.mp4")
        render_video(directory, rows, out, trail_frames=0)
        capture = cv2.VideoCapture(out)
        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        capture.release()
        self.assertEqual(len(frames), len(rows))
        for row, frame in zip(rows, frames):
            self.assertAlmostEqual(marker_x(frame),
                                   float(row["left_pupil_cx"]), delta=3)


if __name__ == "__main__":
    unittest.main()

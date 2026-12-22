"""
Ground-truth eye-in-head gaze angles from a HeadPoseDistance session export.

This is the label half of the gaze field: for every iPhone sample it answers
"which way was this eye pointing, in head coordinates, to be on the fixation
dot?" — the same quantity the chin-rest calibration produced by moving a target
across a screen, obtained here by holding the target still and moving the head.

## Why not just use the head rotation

The obvious label, `-(relative head yaw, pitch)`, is wrong. The eye does not sit
at the head's rotation centre, so keeping a *near* target fixated requires a
different rotation than the head performed. With the dot at 35 cm the error runs
5-12 degrees and varies smoothly with pose, so it would not show up as noise --
it would quietly warp the fitted map.

The right label is the direction from the eye to the dot, in head coordinates:

    p_eye = R @ e + t          eye position, camera frame
    v     = d - p_eye          eye -> dot, camera frame
    v_h   = R.T @ v            into head coordinates
    yaw   = atan2(v_h.x, v_h.z),  pitch = atan2(v_h.y, v_h.z)

where R, t come from `cameraFromFaceTransform` and d is the dot position the app
exports in that same frame. This costs nothing extra and is exact: it needs no
neck model, because ARKit measures where the head actually is each frame.

## The two eyes get different labels

Each eye has its own offset `e`, so each converges on the dot at its own angle.
At 35 cm that vergence is about +/-5.2 degrees.

The chin-rest reference dataset could ignore this: its distance was fixed at
45 cm, so the term was a constant +/-4.07 degrees that each eye's fitted map
silently absorbed. Here the distance varies over a session (roughly 30-60 cm),
which swings vergence from +/-6.1 to +/-3.1 degrees. That is not absorbable, and
labelling both eyes with one cyclopean angle would inject a distance-correlated
error into the map. Computing per-eye handles it for free.

Set `--cyclopean` to reproduce the reference convention instead (both eyes
labelled from the midpoint between them), for direct comparison with the old
maps.

Usage
-----
    python gaze_labels.py session.json -o labels.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from typing import Iterable, Iterator, Optional

# Eye offsets in the ARKit **face-anchor** frame, in metres.
#
# `cameraFromFaceTransform` maps face coordinates into camera coordinates, so
# the offsets below are expressed in the face frame while the translation and
# the dot are in the camera frame. ARKit's face anchor is +x lateral, +y up, and
# +z out of the face toward the viewer — so "forward", from the head toward the
# phone, is +z. The anchor sits near the centre of the head, putting the eyes
# above it and forward of it. Half an interpupillary distance is 32 mm.
#
# The sign of +x (user's right vs left) only swaps the two eyes' labels; it is
# an assumption to confirm against real data, in the same spirit as the app's
# HeadPoseConvention.
DEFAULT_HALF_IPD_M = 0.032
DEFAULT_EYE_UP_M = 0.03      # eyes above the anchor centre
DEFAULT_EYE_FORWARD_M = 0.06  # eyes forward of the anchor centre


class Mat3:
    """Minimal 3x3 rotation, so this module stays dependency-free."""

    __slots__ = ("m",)

    def __init__(self, rows):
        self.m = tuple(tuple(float(v) for v in row) for row in rows)

    def mul_vec(self, v) -> tuple[float, float, float]:
        m = self.m
        return (m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
                m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
                m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2])

    def transpose_mul_vec(self, v) -> tuple[float, float, float]:
        m = self.m
        return (m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
                m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
                m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2])


def decompose(transform: Iterable[float]):
    """
    Split a column-major 4x4 into (rotation, translation).

    Returns None when the matrix is not usable — non-finite, or with a scale far
    enough from 1 that the "rotation" would distort the angles.
    """
    t = [float(v) for v in transform]
    if len(t) != 16 or not all(math.isfinite(v) for v in t):
        return None

    # Column-major: column j occupies t[4j : 4j+4].
    cols = [t[0:3], t[4:7], t[8:11]]
    translation = (t[12], t[13], t[14])

    for col in cols:
        norm = math.sqrt(sum(c * c for c in col))
        if not (0.9 < norm < 1.1):
            return None

    rotation = Mat3([[cols[0][0], cols[1][0], cols[2][0]],
                     [cols[0][1], cols[1][1], cols[2][1]],
                     [cols[0][2], cols[1][2], cols[2][2]]])
    return rotation, translation


def eye_offsets(half_ipd: float = DEFAULT_HALF_IPD_M,
                up: float = DEFAULT_EYE_UP_M,
                forward: float = DEFAULT_EYE_FORWARD_M) -> dict:
    """
    Eye positions in the face-anchor frame: +x lateral, +y up, +z out of the
    face toward the phone.
    """
    return {
        "left": (-half_ipd, up, forward),
        "right": (+half_ipd, up, forward),
        # The midpoint reproduces the chin-rest reference convention.
        "cyclopean": (0.0, up, forward),
    }


def gaze_angles(rotation: Mat3, translation, eye_offset, dot):
    """
    Eye-in-head (yaw, pitch) in degrees for one eye on one frame.

    Yaw is the lateral angle and pitch the vertical one, both measured from the
    head's forward axis, matching `atan2(x_cm, distance)` in the chin-rest
    calibration. Returns None if the dot ends up behind the eye.
    """
    eye_camera = rotation.mul_vec(eye_offset)
    v = (dot[0] - (eye_camera[0] + translation[0]),
         dot[1] - (eye_camera[1] + translation[1]),
         dot[2] - (eye_camera[2] + translation[2]))
    vh = rotation.transpose_mul_vec(v)

    # Face-frame forward is +z, so a dot the head is facing sits at positive z.
    depth = vh[2]
    if depth <= 1e-4:
        return None
    yaw = math.degrees(math.atan2(vh[0], depth))
    pitch = math.degrees(math.atan2(vh[1], depth))
    return yaw, pitch


def label_session(document: dict, cyclopean: bool = False,
                  half_ipd: float = DEFAULT_HALF_IPD_M,
                  up: float = DEFAULT_EYE_UP_M,
                  forward: float = DEFAULT_EYE_FORWARD_M) -> Iterator[dict]:
    """Yield one labelled row per usable sample."""
    metadata = document.get("metadata", {})
    dot = (float(metadata.get("dotCameraFrameXMeters", 0.0)),
           float(metadata.get("dotCameraFrameYMeters", 0.0)),
           float(metadata.get("dotCameraFrameZMeters", 0.0)))
    offset_seconds = metadata.get("ariaClockOffsetSeconds")

    offsets = eye_offsets(half_ipd, up, forward)
    eyes = (("cyclopean", "cyclopean"),) if cyclopean else (("left", "left"),
                                                            ("right", "right"))

    for sample in document.get("samples", []):
        transform = sample.get("cameraFromFaceTransform")
        if not transform:
            continue
        decomposed = decompose(transform)
        if decomposed is None:
            continue
        rotation, translation = decomposed

        row = {
            "timestamp_unix": sample.get("timestampUnix"),
            "ar_frame_timestamp": sample.get("arFrameTimestamp"),
            "session_elapsed_s": sample.get("sessionElapsedSeconds"),
            "protocol_phase": sample.get("protocolPhase"),
            "head_reference_distance_m": sample.get("headReferenceDistanceMeters"),
        }
        if offset_seconds is not None and row["timestamp_unix"] is not None:
            # Same clock the Aria frame CSVs are stamped on.
            row["host_unix_s"] = float(row["timestamp_unix"]) + float(offset_seconds)

        usable = True
        for name, key in eyes:
            angles = gaze_angles(rotation, translation, offsets[key], dot)
            if angles is None:
                usable = False
                break
            row[f"{name}_yaw_deg"], row[f"{name}_pitch_deg"] = angles
        if usable:
            yield row


def _write_csv(rows: list[dict], path: Optional[str]) -> int:
    if not rows:
        print("no usable samples — does the export contain cameraFromFaceTransform?",
              file=sys.stderr)
        return 0
    stream = open(path, "w", newline="") if path else sys.stdout
    try:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if path:
            stream.close()
    return len(rows)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Per-eye ground-truth gaze angles from a HeadPoseDistance export.")
    ap.add_argument("session_json", help="JSON export from the iPhone app.")
    ap.add_argument("-o", "--out", default=None, help="Output CSV (default: stdout).")
    ap.add_argument("--cyclopean", action="store_true",
                    help="Label both eyes from the midpoint, reproducing the "
                         "chin-rest reference convention instead of per-eye.")
    ap.add_argument("--half-ipd", type=float, default=DEFAULT_HALF_IPD_M,
                    help="Half the interpupillary distance, metres.")
    ap.add_argument("--eye-up", type=float, default=DEFAULT_EYE_UP_M,
                    help="Eye height above the face anchor, metres.")
    ap.add_argument("--eye-forward", type=float, default=DEFAULT_EYE_FORWARD_M,
                    help="Eye distance forward of the face anchor, metres.")
    args = ap.parse_args()

    with open(args.session_json) as f:
        document = json.load(f)

    rows = list(label_session(document, cyclopean=args.cyclopean,
                              half_ipd=args.half_ipd, up=args.eye_up,
                              forward=args.eye_forward))
    written = _write_csv(rows, args.out)
    if written and args.out:
        angles = [r for r in rows if "left_yaw_deg" in r]
        if angles:
            yaws = [r["left_yaw_deg"] for r in angles]
            pitches = [r["left_pitch_deg"] for r in angles]
            print(f"wrote {written} rows -> {args.out}")
            print(f"  left yaw   {min(yaws):7.2f} .. {max(yaws):7.2f} deg")
            print(f"  left pitch {min(pitches):7.2f} .. {max(pitches):7.2f} deg")
        else:
            print(f"wrote {written} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

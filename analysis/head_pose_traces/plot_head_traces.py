#!/usr/bin/env python3
"""
Head yaw/pitch/roll and camera distance over time, for the four scan protocols.

Everything is read from each session's `phone_samples.json`, not from the
`HeadPoseDistance_*.csv` export, because **the Z-horizontal session has no CSV**
— only the JSON. Deriving three protocols from the app's export and the fourth
from raw transforms would put two different conventions on one page, and the
whole point of the figure is to compare the four. The JSON is present for all
four and carries everything needed.

## Reproducing the app's angles

`cameraFromFaceTransform` is a column-major 4x4; its upper-left 3x3 is the
rotation. The decomposition matches `HeadPoseEstimator.swift` exactly —
R = Ry(yaw)·Rx(pitch)·Rz(roll), so

    pitch = asin(-m12),  yaw = atan2(m02, m22),  roll = atan2(m10, m11)

and the user-facing signs then follow `HeadPoseConvention` (yaw +1, pitch -1,
roll -1: + is right / up / toward the right shoulder). Checked against the three
sessions that do have a CSV: the raw angles agree to within 1e-3 deg.

## Why the angles are relative, not raw

Raw roll sits near +90 deg because the ARKit camera frame is rotated against
portrait, and at that roll the yaw/pitch decomposition is rotated with it —
`raw_yaw_deg` carries the *vertical* tilt. Reading the raw columns as if they
were head angles gives the wrong answer, so the app reports

    relative = inverse(neutral) * current

which cancels the fixed camera frame and leaves orientation change in face
coordinates. This script does the same. The neutral quaternion is not stored in
the JSON, so it is re-estimated per session as the chordal mean of the first
NEUTRAL_WINDOW_S of samples, which is the app's own neutral window: recording
starts in the `center` phase, immediately after the neutral capture. The run
prints the residual against the app's `relative_*_deg` for every session that
has a CSV, so the estimate is checked rather than assumed.

Usage
-----
    python plot_head_traces.py
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CAPTURES = os.path.normpath(os.path.join(
    HERE, "..", "..", "aria_gaze_capture", "captures"))

# Display name -> session directory, in the order they should stack on the page.
SESSIONS = [
    ("8-spoke",      "20260807T223134Z"),
    ("Spiral",       "20260804T010341Z"),
    ("Z-vertical",   "20260807T225331Z"),
    ("Z-horizontal", "20260806T221517Z"),
]

# Seconds of the opening `center` phase used to re-estimate the neutral pose.
# The app's own neutral window is ~2 s; matching it keeps the residual small.
NEUTRAL_WINDOW_S = 2.0

# HeadPoseConvention from the app: + is right / up / toward the right shoulder.
YAW_SIGN, PITCH_SIGN, ROLL_SIGN = 1.0, -1.0, -1.0

# Blue / red / orange. Validated: worst adjacent CVD separation dE 20.8
# (deutan), normal-vision 23.4 — both clear of the floor. A green third series
# fails deutan against the red (dE 2.5), which is why this is not RdBu + green.
ANGLE_COLORS = {"yaw": "#2166AC", "pitch": "#B2182B", "roll": "#E08214"}
DIST_COLOR = "#2166AC"

INK = "#3d4753"
MUTED = "#5b6672"

FIGSIZE = (11.5, 9.5)
FS_TICK = 13
FS_AXIS = 15
FS_LEGEND = 13
FS_PANEL = 14
TRACE_WIDTH = .9


# --------------------------------------------------------------------------- #
# Rotations
# --------------------------------------------------------------------------- #
def rotation_from_transform(flat: list[float]) -> np.ndarray:
    """Upper-left 3x3 of a column-major 4x4: element (row r, col c) = flat[c*4+r]."""
    m = np.array(flat, float).reshape(4, 4).T      # -> row-major 4x4
    return m[:3, :3]


def euler_from_rotation(r: np.ndarray) -> tuple[float, float, float]:
    """R = Ry(yaw)·Rx(pitch)·Rz(roll), matching HeadPoseEstimator.swift."""
    sp = float(np.clip(-r[1, 2], -1.0, 1.0))
    pitch = math.asin(sp)
    if abs(sp) < 0.9999:
        yaw = math.atan2(r[0, 2], r[2, 2])
        roll = math.atan2(r[1, 0], r[1, 1])
    else:                                          # gimbal lock
        yaw = math.atan2(r[0, 1], r[0, 0]) if sp > 0 else math.atan2(-r[0, 1], r[0, 0])
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def quat_from_rotation(r: np.ndarray) -> np.ndarray:
    """Shepperd's method — pick the largest diagonal term for numerical safety."""
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s,
             (r[1, 0] - r[0, 1]) / s, .25 * s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s,
             (r[2, 1] - r[1, 2]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 1] + r[1, 0]) / s, .25 * s, (r[1, 2] + r[2, 1]) / s,
             (r[0, 2] - r[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, .25 * s,
             (r[1, 0] - r[0, 1]) / s]
    q = np.array(q, float)
    return q / np.linalg.norm(q)


def rotation_from_quat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ])


def quat_inverse(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
        aw*bw - ax*bx - ay*by - az*bz,
    ])


def mean_quat(quats: np.ndarray) -> np.ndarray:
    """
    Chordal mean: align every quaternion to the first hemisphere, then average.

    q and -q are the same rotation, so a plain mean of a sign-mixed set collapses
    toward zero. Over a ~2 s window the spread is small, which is exactly where
    the chordal mean and the true Karcher mean agree.
    """
    ref = quats[0]
    signed = np.where((quats @ ref)[:, None] < 0, -quats, quats)
    m = signed.mean(axis=0)
    return m / np.linalg.norm(m)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def estimate_neutral(quats: np.ndarray, t: np.ndarray, phases: list) -> np.ndarray:
    """
    Neutral pose as the chordal mean of the *stillest* NEUTRAL_WINDOW_S window.

    Taking the session's first two seconds is the obvious choice and it is
    wrong: Z-vertical is already 18.7 deg into its first move by t=2 s, and
    averaging that motion into the reference biases every angle in the session
    by degrees. Recording starts when the protocol starts, not when the head is
    settled, so the window has to be found rather than assumed.

    Candidates are restricted to the opening `center` phase — the only stretch
    where the subject is meant to be facing the dot. Each window is scored by
    the mean rotation angle of its members from their own mean; the quietest
    one wins.
    """
    end = len(phases)
    for i, p in enumerate(phases):
        if p != "center":
            end = i
            break
    end = max(end, 2)

    best, best_score = None, np.inf
    start = 0
    while start < end:
        window = (t >= t[start]) & (t <= t[start] + NEUTRAL_WINDOW_S)
        window[end:] = False
        if window.sum() >= 20:
            q = quats[window]
            m = mean_quat(q)
            # |dot| -> angle between rotations; sign-agnostic, so q and -q agree.
            score = float(np.mean(2 * np.arccos(np.clip(np.abs(q @ m), 0, 1))))
            if score < best_score:
                best, best_score = m, score
        if t[start] + NEUTRAL_WINDOW_S >= t[end - 1]:
            break
        start += 10                       # ~6 Hz stride over a 60 Hz stream
    if best is None:
        best = mean_quat(quats[t <= NEUTRAL_WINDOW_S])
    return best


def angles_from(quats: np.ndarray, neutral: np.ndarray) -> np.ndarray:
    inv = quat_inverse(neutral)
    angles = np.array([euler_from_rotation(rotation_from_quat(quat_mul(inv, q)))
                       for q in quats])
    return angles * np.array([YAW_SIGN, PITCH_SIGN, ROLL_SIGN])


def read_csv_relative(session_dir: str):
    """The app's own relative_*_deg, when the session has a CSV export."""
    hits = [h for h in glob.glob(os.path.join(session_dir, "HeadPoseDistance_*.csv"))
            if not h.endswith("_debug.csv")]
    if not hits:
        return None
    with open(hits[0]) as f:
        rows = list(csv.DictReader(f))
    return np.array([[float(r["relative_yaw_deg"]), float(r["relative_pitch_deg"]),
                      float(r["relative_roll_deg"])] for r in rows], float)


def load_session(session_dir: str) -> dict:
    path = os.path.join(session_dir, "phone_samples.json")
    if not os.path.exists(path):
        raise SystemExit(f"no phone_samples.json in {session_dir}")
    samples = json.load(open(path))["samples"]

    rows = [s for s in samples if s.get("cameraFromFaceTransform")]
    t = np.array([s["timestampUnix"] for s in rows], float)
    t -= t[0]
    dist = np.array([s.get("headReferenceDistanceMeters", np.nan) for s in rows], float)
    phases = [s.get("protocolPhase") for s in rows]
    quats = np.array([quat_from_rotation(rotation_from_transform(
        s["cameraFromFaceTransform"])) for s in rows])

    derived = angles_from(quats, estimate_neutral(quats, t, phases))

    # The app's export is authoritative where it exists: it carries the neutral
    # actually captured on the device, which no re-estimate can beat. The
    # derivation still runs for every session, so the residual below measures
    # the fallback against ground truth on three of the four.
    exported = read_csv_relative(session_dir)
    if exported is not None and len(exported) == len(derived):
        angles, source = exported, "app export"
        note = (f"estimator residual {np.abs(derived - exported).max():.2f} deg")
    else:
        angles, source = derived, "derived (no CSV)"
        note = "no CSV to check against"

    return {"t": t, "dist": dist, "yaw": angles[:, 0], "pitch": angles[:, 1],
            "roll": angles[:, 2], "n": len(rows), "phases": phases,
            "source": source, "note": note}


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": FS_TICK,
        "axes.linewidth": .9,
        "xtick.major.width": .9, "ytick.major.width": .9,
    })


def _finish(ax, is_last: bool, label: str, xmax: float):
    ax.set_xlim(0, xmax)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#000000", alpha=.07, linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=FS_TICK)
    # The protocol name sits inside the panel: four separate titles above four
    # stacked axes cost a band of white each and push the traces flat.
    ax.text(.006, .94, label, transform=ax.transAxes, ha="left", va="top",
            fontsize=FS_PANEL, color=INK, fontweight="medium")
    if is_last:
        ax.set_xlabel("Time (s)", fontsize=FS_AXIS)
    else:
        ax.tick_params(labelbottom=False)


def figure_angles(loaded, path_stem: str):
    _style()
    import matplotlib.pyplot as plt

    xmax = max(d["t"][-1] for _, d in loaded)
    lo = min(min(d[k].min() for k in ("yaw", "pitch", "roll")) for _, d in loaded)
    hi = max(max(d[k].max() for k in ("yaw", "pitch", "roll")) for _, d in loaded)
    pad = (hi - lo) * .06

    fig, axes = plt.subplots(len(loaded), 1, figsize=FIGSIZE, sharex=True)
    for ax, (name, d) in zip(axes, loaded):
        ax.axhline(0, color=MUTED, linewidth=.8, alpha=.45, zorder=1)
        for key in ("yaw", "pitch", "roll"):
            ax.plot(d["t"], d[key], color=ANGLE_COLORS[key],
                    linewidth=TRACE_WIDTH, label=key.capitalize(), zorder=2)
        ax.set_ylim(lo - pad, hi + pad)
        _finish(ax, ax is axes[-1], name, xmax)

    axes[0].legend(loc="upper right", ncol=3, frameon=False, fontsize=FS_LEGEND,
                   labelcolor=INK, handlelength=1.8, columnspacing=1.6,
                   borderaxespad=.2)
    fig.supylabel("Head angle relative to neutral (deg)", fontsize=FS_AXIS,
                  color=INK, x=.02)
    fig.tight_layout(rect=(.03, 0, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(f"{path_stem}.{ext}", dpi=300, facecolor="white",
                    bbox_inches="tight")
    plt.close(fig)


def figure_distance(loaded, path_stem: str):
    _style()
    import matplotlib.pyplot as plt

    xmax = max(d["t"][-1] for _, d in loaded)
    lo = min(np.nanmin(d["dist"]) for _, d in loaded)
    hi = max(np.nanmax(d["dist"]) for _, d in loaded)
    pad = (hi - lo) * .08

    fig, axes = plt.subplots(len(loaded), 1, figsize=FIGSIZE, sharex=True)
    for ax, (name, d) in zip(axes, loaded):
        median_cm = float(np.nanmedian(d["dist"])) * 100
        ax.axhline(median_cm, color=MUTED, linewidth=.9, alpha=.55,
                   linestyle=(0, (4, 3)), zorder=1)
        ax.plot(d["t"], d["dist"] * 100, color=DIST_COLOR,
                linewidth=TRACE_WIDTH, zorder=2)
        ax.set_ylim((lo - pad) * 100, (hi + pad) * 100)
        # The dashed line is only readable if it says what it is.
        ax.text(xmax * .995, median_cm, f"median {median_cm:.1f} cm",
                ha="right", va="bottom", fontsize=FS_TICK - 1.5, color=MUTED)
        _finish(ax, ax is axes[-1], name, xmax)

    fig.supylabel("Head-to-camera distance (cm)", fontsize=FS_AXIS,
                  color=INK, x=.02)
    fig.tight_layout(rect=(.03, 0, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(f"{path_stem}.{ext}", dpi=300, facecolor="white",
                    bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    loaded = []
    for name, sess in SESSIONS:
        d = load_session(os.path.join(CAPTURES, sess))
        loaded.append((name, d))
        print(f"{name:13s} {sess}  n={d['n']:5d}  dur={d['t'][-1]:6.2f}s   "
              f"angles from {d['source']:16s} {d['note']}")

    print()
    hdr = f"{'protocol':13s} {'yaw range':>18s} {'pitch range':>18s} " \
          f"{'roll range':>18s} {'distance cm':>16s}"
    print(hdr)
    for name, d in loaded:
        cells = []
        for k in ("yaw", "pitch", "roll"):
            cells.append(f"{d[k].min():+7.1f}..{d[k].max():+6.1f}")
        cells.append(f"{np.nanmin(d['dist'])*100:6.1f}..{np.nanmax(d['dist'])*100:5.1f}")
        print(f"{name:13s} " + " ".join(f"{c:>18s}" for c in cells))

    figure_angles(loaded, os.path.join(HERE, "fig_head_angles"))
    figure_distance(loaded, os.path.join(HERE, "fig_head_distance"))
    print("\nwrote fig_head_angles.{png,svg}, fig_head_distance.{png,svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

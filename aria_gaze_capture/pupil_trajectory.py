"""
Render the pupil trajectory from a tracked session.

Two views, because they answer different questions:

* **Annotated video** — is the tracking actually right? Overlays the fitted
  ellipse and a fading trail on the eye footage, so a drift or a lost pupil is
  obvious at a glance. This is the check to run before trusting a session.
* **Static trajectory plot** — did the recording cover the field? The same
  scatter that appears under the reference heatmaps, so a new session can be
  compared with `realtime_hu/gazefield` by eye.

Frames flagged invalid by `pupil_sam2.py` (blinks, occlusion) are drawn in a
muted colour rather than dropped: a gap in the trail is informative, and
silently hiding bad frames would make a poor recording look clean.

Usage
-----
    python pupil_trajectory.py captures/<session>            # both views
    python pupil_trajectory.py captures/<session> --no-video # plot only, fast
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import cv2
import numpy as np


def read_rows(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def as_float(row: dict, key: str):
    value = row.get(key)
    if value in (None, "", "None"):
        return None
    try:
        out = float(value)
    except ValueError:
        return None
    return out if np.isfinite(out) else None


def is_valid(row: dict, side: str) -> bool:
    return str(row.get(f"{side}_valid", "1")) in ("1", "True", "true")


# --------------------------------------------------------------------------- #
# Annotated video
# --------------------------------------------------------------------------- #
def render_video(session_dir: str, rows: list[dict], out_path: str,
                 trail_frames: int = 45, fps: float = 20.0) -> None:
    source = os.path.join(session_dir, "eye.mp4")
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"cannot open {source}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    colours = {"left": (90, 230, 90), "right": (60, 190, 255)}

    # Measurements are keyed by the ORIGINAL frame index, which is not the row
    # position whenever the tracker ran with --stride: row k describes frame
    # k*stride. Pairing row k with the k'th frame of the video draws each pupil
    # on a frame it does not belong to, and the error grows as the clip runs —
    # at stride 2 the overlay is showing a position from k frames in the future.
    # The measurements were right; only this pairing was wrong, which made a
    # sound track look like it was drifting off the pupil.
    by_frame = {}
    for position, row in enumerate(rows):
        try:
            by_frame[int(float(row["frame_index"]))] = position
        except (KeyError, TypeError, ValueError):
            continue

    written = 0
    frame_no = -1
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_no += 1
            position = by_frame.get(frame_no)
            if position is None:
                continue          # frame the tracker skipped
            index = position
            row = rows[index]

            for side, colour in colours.items():
                # Trail: recent history, fading out with age.
                start = max(0, index - trail_frames)
                previous = None
                for age, past in enumerate(rows[start:index + 1]):
                    px = as_float(past, f"{side}_pupil_cx")
                    py = as_float(past, f"{side}_pupil_cy")
                    if px is None or py is None:
                        previous = None
                        continue
                    point = (int(round(px)), int(round(py)))
                    if previous is not None:
                        weight = (age + 1) / (trail_frames + 1)
                        faded = tuple(int(c * (0.25 + 0.75 * weight)) for c in colour)
                        cv2.line(frame, previous, point, faded, 1, cv2.LINE_AA)
                    previous = point

                cx = as_float(row, f"{side}_pupil_cx")
                cy = as_float(row, f"{side}_pupil_cy")
                if cx is None or cy is None:
                    continue
                valid = is_valid(row, side)
                mark = colour if valid else (120, 120, 120)

                major = as_float(row, f"{side}_ellipse_major")
                minor = as_float(row, f"{side}_ellipse_minor")
                angle = as_float(row, f"{side}_ellipse_angle")
                if None not in (major, minor, angle):
                    cv2.ellipse(frame, (int(round(cx)), int(round(cy))),
                                (int(round(major / 2)), int(round(minor / 2))),
                                angle, 0, 360, mark, 1, cv2.LINE_AA)
                cv2.drawMarker(frame, (int(round(cx)), int(round(cy))), mark,
                               cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)

                area = as_float(row, f"{side}_area_px")
                label = f"{side[0].upper()} {area:.0f}px" if area else f"{side[0].upper()} -"
                if not valid:
                    label += " (invalid)"
                anchor = (10, 22) if side == "left" else (width // 2 + 10, 22)
                cv2.putText(frame, label, anchor, cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, mark, 1, cv2.LINE_AA)

            # The original frame index, so a frame here can be cross-referenced
            # against pupils_sam2.csv and eye.mp4 directly.
            cv2.putText(frame, f"frame {frame_no}", (10, height - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
            writer.write(frame)
            written += 1
    finally:
        capture.release()
        writer.release()
    print(f"wrote {written} annotated frames -> {out_path}")


# --------------------------------------------------------------------------- #
# Static trajectory plot
# --------------------------------------------------------------------------- #
def render_plot(rows: list[dict], out_path: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, side in zip(axes, ("left", "right")):
        xs, ys, ts, bad_x, bad_y = [], [], [], [], []
        for index, row in enumerate(rows):
            x = as_float(row, f"{side}_pupil_cx")
            y = as_float(row, f"{side}_pupil_cy")
            if x is None or y is None:
                continue
            if is_valid(row, side):
                xs.append(x)
                ys.append(y)
                ts.append(index)
            else:
                bad_x.append(x)
                bad_y.append(y)

        if bad_x:
            ax.scatter(bad_x, bad_y, s=6, c="#cccccc", marker="x", linewidths=0.6,
                       label=f"invalid ({len(bad_x)})", zorder=1)
        if xs:
            # Colour by time so the sweep order is readable, not just the shape.
            dots = ax.scatter(xs, ys, s=5, c=ts, cmap="viridis", alpha=0.85,
                              linewidths=0, zorder=2)
            bar = fig.colorbar(dots, ax=ax)
            bar.set_label("frame")
            ax.plot(np.mean(xs), np.mean(ys), "r+", markersize=14, markeredgewidth=2,
                    label="mean", zorder=3)

        ax.set_title(f"{side} pupil trajectory  ({len(xs)} valid)")
        ax.set_xlabel("pupil_cx")
        ax.set_ylabel("pupil_cy")
        # Image convention, matching the reference heatmaps.
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"wrote {out_path}")


def render_area_plot(rows: list[dict], out_path: str) -> None:
    """
    Pupil area over time — the quickest read on tracking health.

    Blinks show as sharp dips. A slow drift means the mask is creeping onto the
    iris. A flat line means the tracker locked onto something that is not a
    pupil at all.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 3.6))
    for side, colour in (("left", "#2c7fb8"), ("right", "#d95f0e")):
        frames = [i for i, _ in enumerate(rows)]
        areas = [as_float(r, f"{side}_area_px") for r in rows]
        ax.plot(frames, [a if a else np.nan for a in areas], lw=0.9,
                color=colour, label=f"{side} area")
        invalid = [i for i, r in enumerate(rows) if not is_valid(r, side)]
        if invalid:
            ax.vlines(invalid, 0, 1, transform=ax.get_xaxis_transform(),
                      color=colour, alpha=0.10, lw=1)
    ax.set_xlabel("frame")
    ax.set_ylabel("pupil area (px)")
    ax.set_title("Pupil area over the session (shaded = flagged invalid)")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"wrote {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Render the tracked pupil trajectory.")
    ap.add_argument("session_dir", help="captures/<session> directory.")
    ap.add_argument("--pupils", default=None,
                    help="Tracking CSV (default: <session_dir>/pupils_sam2.csv).")
    ap.add_argument("--outdir", default=None,
                    help="Where to write (default: <session_dir>/trajectory).")
    ap.add_argument("--no-video", action="store_true",
                    help="Skip the annotated video, which dominates the runtime.")
    ap.add_argument("--trail", type=int, default=45,
                    help="Trail length in frames.")
    ap.add_argument("--fps", type=float, default=20.0)
    args = ap.parse_args()

    pupils = args.pupils or os.path.join(args.session_dir, "pupils_sam2.csv")
    if not os.path.exists(pupils):
        raise SystemExit(f"no tracking CSV at {pupils} — run pupil_sam2.py first")
    outdir = args.outdir or os.path.join(args.session_dir, "trajectory")
    os.makedirs(outdir, exist_ok=True)

    rows = read_rows(pupils)
    if not rows:
        raise SystemExit(f"{pupils} is empty")

    session = os.path.basename(os.path.abspath(args.session_dir))
    render_plot(rows, os.path.join(outdir, "pupil_trajectory.png"),
                f"Pupil trajectory — {session}")
    render_area_plot(rows, os.path.join(outdir, "pupil_area.png"))
    if not args.no_video:
        render_video(args.session_dir, rows,
                     os.path.join(outdir, "pupil_tracked.mp4"),
                     trail_frames=args.trail, fps=args.fps)
    return 0


if __name__ == "__main__":
    sys.exit(main())

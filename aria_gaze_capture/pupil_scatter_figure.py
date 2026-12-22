#!/usr/bin/env python3
"""
One eye's pupil trajectory as a bare scatter, for a slide or a paper panel.

`pupil_trajectory.py` draws the diagnostic version — both eyes, axes, grid,
colourbar, invalid frames in grey — which is what you want when deciding
whether to trust a session. This is the presentation version of the same
points: one eye, dots only, no axes, no frame, no grid, nothing to read.

The shape of the sweep is the whole message, so everything that competes with
it is removed rather than styled down. Two things are kept deliberately:

* **Equal aspect.** The pupil coordinates are pixels in the eye image, so an
  unequal aspect would stretch the trajectory and misrepresent the sweep as
  wider or taller than it was.
* **Inverted y.** Image convention, matching the reference heatmaps and every
  other plate in this pipeline. Flipping it here would silently mirror the
  field relative to its neighbours on the same page.

Frames the tracker flagged invalid are dropped, not greyed — a presentation
figure that shows rejected samples invites the question without answering it.
The count that survived is printed so the caption can state it.

Usage
-----
    python pupil_scatter_figure.py captures/<session>
    python pupil_scatter_figure.py captures/<session> --eye right --by-time
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

# The blue the gaze-field plates and the scan-direction icons are drawn in
# (ColorBrewer RdBu dark end), so this panel sits with them as one family.
COLOR = "#2166AC"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Bare pupil-trajectory scatter for presentation.")
    ap.add_argument("session_dir", help="captures/<session> directory.")
    ap.add_argument("--eye", default="left", choices=("left", "right"))
    ap.add_argument("--pupils", default=None,
                    help="Tracking CSV (default: <session_dir>/pupils_sam2.csv).")
    ap.add_argument("--out", default=None,
                    help="Output stem (default: <session_dir>/trajectory/"
                         "<eye>_pupil_scatter).")
    ap.add_argument("--size", type=float, default=5.0,
                    help="Figure size in inches (square).")
    ap.add_argument("--dot", type=float, default=13.0, help="Marker area.")
    ap.add_argument("--by-time", action="store_true",
                    help="Colour the dots by frame index instead of one flat "
                         "colour, when the sweep order matters.")
    ap.add_argument("--opaque", action="store_true",
                    help="White background instead of transparent.")
    args = ap.parse_args()

    pupils = args.pupils or os.path.join(args.session_dir, "pupils_sam2.csv")
    if not os.path.exists(pupils):
        raise SystemExit(f"no tracking CSV at {pupils} — run pupil_sam2.py first")

    with open(pupils, newline="") as f:
        rows = list(csv.DictReader(f))

    xs, ys, order = [], [], []
    for index, row in enumerate(rows):
        if str(row.get(f"{args.eye}_valid", "1")) not in ("1", "True", "true"):
            continue
        x, y = row.get(f"{args.eye}_pupil_cx"), row.get(f"{args.eye}_pupil_cy")
        if x in (None, "", "None") or y in (None, "", "None"):
            continue
        x, y = float(x), float(y)
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        xs.append(x)
        ys.append(y)
        order.append(index)
    if not xs:
        raise SystemExit(f"no valid {args.eye} samples in {pupils}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(args.size, args.size))
    if args.by_time:
        ax.scatter(xs, ys, s=args.dot, c=order, cmap="viridis",
                   linewidths=0, alpha=.9)
    else:
        ax.scatter(xs, ys, s=args.dot, color=COLOR, linewidths=0, alpha=.85)

    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")                       # no frame, no ticks, no grid
    fig.subplots_adjust(0, 0, 1, 1)

    stem = args.out or os.path.join(args.session_dir, "trajectory",
                                    f"{args.eye}_pupil_scatter")
    os.makedirs(os.path.dirname(stem) or ".", exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight",
                    pad_inches=0.02, transparent=not args.opaque,
                    facecolor="white" if args.opaque else "none")
    plt.close(fig)

    span_x, span_y = max(xs) - min(xs), max(ys) - min(ys)
    print(f"{len(xs)} valid {args.eye} samples of {len(rows)} frames")
    print(f"  extent {span_x:.1f} x {span_y:.1f} px "
          f"(x {min(xs):.1f}..{max(xs):.1f}, y {min(ys):.1f}..{max(ys):.1f})")
    print(f"wrote {stem}.png and {stem}.svg")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Paper figures for the nine-point marker test: an error map and an error scatter.

Reads a CSV exported by the scoring tool (`index.html`) and writes two plates
plus a per-target summary.

## The two figures answer different questions

**Error map** — *where* on the field is the estimate worst? Mean angular error
per target, as a smooth field with the nine measured values printed on top. The
surface between targets is a thin-plate interpolation, i.e. a reading aid, not
data; printing the nine numbers keeps the interpolation honest, because a reader
can always see what was actually measured.

**Scatter** — *how* is it wrong? Every sample in visual-angle coordinates, with
a vector to the target it belongs to. Systematic offset shows as vectors that
share a direction; noise shows as vectors that do not.

Samples are deliberately **not** coloured by target. Nine categories is past the
point where a categorical palette can stay colourblind-safe, and colour would be
carrying information the position already carries — which target a dot belongs
to is obvious from the vector attached to it.

## Accuracy and precision are separated

Accuracy is the mean angular offset from the target. Precision is the scatter of
repeats about their own centroid, drawn as a 95% ellipse. A biased-but-repeatable
estimate is precise and inaccurate, and the two call for different fixes — a
single "error" number hides that. With one sample per target precision is
undefined; the script says so and omits the ellipses rather than drawing a
degenerate one.

Usage
-----
    python analyse_markers.py                     # newest export it can find
    python analyse_markers.py path/to/export.csv
    python analyse_markers.py --self-test         # synthetic data, checks the code
"""

from __future__ import annotations

import csv
import glob
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEARCH = [HERE, os.path.expanduser("~/Downloads")]

# Sequential single hue for magnitude, light -> dark (ColorBrewer Blues), the
# same blue family the gaze-field plates and the scan-protocol figure use.
CMAP = "Blues"
TARGET_INK = "#3d4753"
SAMPLE = "#B2182B"
VECTOR = "#B2182B"
ELLIPSE = "#2166AC"
INK = "#3d4753"
MUTED = "#5b6672"

FS_TICK = 13
FS_AXIS = 15
FS_ANNOT = 12
FS_LEGEND = 12


def find_export() -> str:
    hits = []
    for d in SEARCH:
        hits += glob.glob(os.path.join(d, "gaze_markers_*.csv"))
    if not hits:
        raise SystemExit(
            "no gaze_markers_*.csv found in:\n  " + "\n  ".join(SEARCH) +
            "\nClick 'Export CSV' in the scoring tool, or pass the path.")
    return max(hits, key=os.path.getmtime)


def load(path: str) -> dict:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path} has no rows.")

    need = {"target", "target_x_norm", "target_y_norm", "gaze_x_norm",
            "gaze_y_norm", "error_deg", "field_width_mm", "viewing_distance_mm"}
    missing = need - set(rows[0])
    if missing:
        raise SystemExit(f"{path} is missing columns: {sorted(missing)}")

    field_mm = float(rows[0]["field_width_mm"])
    dist_mm = float(rows[0]["viewing_distance_mm"])

    def to_deg(norm):
        """Field-normalised coordinate -> degrees of visual angle from centre."""
        return math.degrees(math.atan2((float(norm) - .5) * field_mm, dist_mm))

    data = {
        "target": np.array([int(r["target"]) for r in rows]),
        "tx": np.array([to_deg(r["target_x_norm"]) for r in rows]),
        "ty": np.array([to_deg(r["target_y_norm"]) for r in rows]),
        "gx": np.array([to_deg(r["gaze_x_norm"]) for r in rows]),
        "gy": np.array([to_deg(r["gaze_y_norm"]) for r in rows]),
        "err": np.array([float(r["error_deg"]) for r in rows]),
        "label": {int(r["target"]): r.get("target_label", str(r["target"]))
                  for r in rows},
        "field_mm": field_mm, "dist_mm": dist_mm, "n": len(rows), "path": path,
    }
    return data


def per_target(d: dict) -> list[dict]:
    out = []
    for t in sorted(set(d["target"])):
        m = d["target"] == t
        gx, gy = d["gx"][m], d["gy"][m]
        tx, ty = d["tx"][m][0], d["ty"][m][0]
        rec = {
            "target": t, "label": d["label"][t], "n": int(m.sum()),
            "tx": tx, "ty": ty,
            "mean_gx": float(gx.mean()), "mean_gy": float(gy.mean()),
            "dx": float(gx.mean() - tx), "dy": float(gy.mean() - ty),
            "accuracy": float(d["err"][m].mean()),
        }
        if rec["n"] > 1:
            # Precision: RMS distance of repeats from their own centroid.
            rec["precision"] = float(np.sqrt(
                ((gx - gx.mean()) ** 2 + (gy - gy.mean()) ** 2).mean()))
            rec["cov"] = np.cov(np.vstack([gx, gy]))
        else:
            rec["precision"] = float("nan")
            rec["cov"] = None
        out.append(rec)
    return out


def thin_plate(xs, ys, vals, gx, gy):
    """
    Thin-plate spline through the nine measured points.

    phi(r) = r^2 log r with a linear tail, solved as one linear system. It is
    the smoothest interpolant through scattered points in 2-D, which is what a
    background surface should be: any wiggle it adds between targets would be
    read as structure that was never measured.
    """
    p = np.column_stack([xs, ys])
    n = len(p)
    d = np.hypot(p[:, 0][:, None] - p[:, 0][None, :],
                 p[:, 1][:, None] - p[:, 1][None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(d > 0, d ** 2 * np.log(np.maximum(d, 1e-12)), 0.0)
    pmat = np.column_stack([np.ones(n), p])
    a = np.zeros((n + 3, n + 3))
    a[:n, :n] = k
    a[:n, n:] = pmat
    a[n:, :n] = pmat.T
    rhs = np.concatenate([vals, np.zeros(3)])
    sol = np.linalg.lstsq(a, rhs, rcond=None)[0]
    w, poly = sol[:n], sol[n:]

    q = np.column_stack([gx.ravel(), gy.ravel()])
    dq = np.hypot(q[:, 0][:, None] - p[:, 0][None, :],
                  q[:, 1][:, None] - p[:, 1][None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        kq = np.where(dq > 0, dq ** 2 * np.log(np.maximum(dq, 1e-12)), 0.0)
    z = kq @ w + poly[0] + q @ poly[1:]
    return z.reshape(gx.shape)


def draw_target(ax, x, y, color, ring_pt=15, dot_pt=4.5, lw=1.8,
                halo=None, zorder=5):
    """
    The printed marker itself: heavy outer ring, clear gap, solid centre dot.

    A plus sign would do the job of marking a coordinate, but the reader is
    comparing these figures against the physical test card. Drawing the glyph
    that is actually on the card removes the translation step.
    """
    ax.plot(x, y, marker="o", markersize=ring_pt, markerfacecolor="none",
            markeredgecolor=color, markeredgewidth=lw, zorder=zorder,
            path_effects=halo, linestyle="none")
    ax.plot(x, y, marker="o", markersize=dot_pt, color=color,
            zorder=zorder, path_effects=halo, linestyle="none")


def bullseye_handler():
    """
    Legend key that draws the ring and the dot concentrically.

    `HandlerTuple` places tupled handles side by side, which turns the bullseye
    into a circle standing next to a dot — a different glyph from the one on
    the plot. Placing both at the key's own centre keeps the key and the mark
    identical, which is the only reason a key works.
    """
    from matplotlib.legend_handler import HandlerBase
    from matplotlib.lines import Line2D

    class HandlerBullseye(HandlerBase):
        def create_artists(self, legend, orig, xdescent, ydescent,
                           width, height, fontsize, trans):
            cx, cy = width / 2 - xdescent, height / 2 - ydescent
            color = orig.get_markeredgecolor()
            ring = Line2D([cx], [cy], marker="o", linestyle="none",
                          markerfacecolor="none", markeredgecolor=color,
                          markeredgewidth=orig.get_markeredgewidth(),
                          markersize=13, transform=trans)
            dot = Line2D([cx], [cy], marker="o", linestyle="none", color=color,
                         markersize=4, transform=trans)
            return [ring, dot]

    return HandlerBullseye()


def target_proxy(color, lw=1.8):
    from matplotlib.lines import Line2D
    return Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
                  markeredgecolor=color, markeredgewidth=lw, markersize=13)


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


def limits(d: dict, pad: float = 1.6):
    lo_x = min(d["tx"].min(), d["gx"].min()) - pad
    hi_x = max(d["tx"].max(), d["gx"].max()) + pad
    lo_y = min(d["ty"].min(), d["gy"].min()) - pad
    hi_y = max(d["ty"].max(), d["gy"].max()) + pad
    # One span for both axes: an aspect-distorted angular plot misreports the
    # shape of the error, which is the whole point of the figure.
    span = max(hi_x - lo_x, hi_y - lo_y)
    cx, cy = (lo_x + hi_x) / 2, (lo_y + hi_y) / 2
    return (cx - span / 2, cx + span / 2, cy - span / 2, cy + span / 2)


def figure_map(d: dict, rows: list[dict], stem: str):
    _style()
    import matplotlib.pyplot as plt

    x0, x1, y0, y1 = limits(d, pad=2.2)
    gx, gy = np.meshgrid(np.linspace(x0, x1, 400), np.linspace(y0, y1, 400))
    z = thin_plate(np.array([r["tx"] for r in rows]),
                   np.array([r["ty"] for r in rows]),
                   np.array([r["accuracy"] for r in rows]), gx, gy)
    z = np.clip(z, 0, None)

    import matplotlib.patheffects as pe

    # Scale to the measured spread, not to zero. These nine values span
    # 1.2-1.9 deg; anchoring the ramp at 0 spends nine tenths of it on error
    # levels that never occurred and renders every target the same dark blue.
    # The printed values and the colourbar both start where the data start, so
    # nothing is hidden by the choice.
    vals = np.array([r["accuracy"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(z, origin="upper", extent=(x0, x1, y1, y0),
                   cmap=CMAP, aspect="equal",
                   vmin=vals.min(), vmax=vals.max())
    cs = ax.contour(gx, gy, z, levels=7, colors="white", linewidths=.7, alpha=.7)
    ax.clabel(cs, inline=True, fontsize=9.5, fmt="%.2f")

    # White ink with a dark stroke stays legible at both ends of the ramp.
    halo = [pe.withStroke(linewidth=2.6, foreground="#16334d", alpha=.85)]
    for r in rows:
        draw_target(ax, r["tx"], r["ty"], "white", ring_pt=15, dot_pt=4.5,
                    lw=1.8, halo=halo, zorder=3)
        ax.annotate(f"{r['accuracy']:.2f}", xy=(r["tx"], r["ty"]),
                    xytext=(0, 14), textcoords="offset points", ha="center",
                    fontsize=FS_ANNOT + 1, color="white", zorder=4,
                    fontweight="semibold", path_effects=halo)

    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)                      # screen convention: +y is down
    ax.set_xlabel("Horizontal visual angle (deg)", fontsize=FS_AXIS)
    ax.set_ylabel("Vertical visual angle (deg)", fontsize=FS_AXIS)
    ax.tick_params(labelsize=FS_TICK)
    bar = fig.colorbar(im, ax=ax, fraction=.046, pad=.03)
    bar.set_label("Mean gaze error (deg)", fontsize=FS_AXIS)
    bar.ax.tick_params(labelsize=FS_TICK)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{stem}.{ext}", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def figure_scatter(d: dict, rows: list[dict], stem: str):
    _style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse

    x0, x1, y0, y1 = limits(d)
    fig, ax = plt.subplots(figsize=(6.6, 6.4))

    for i in range(d["n"]):
        ax.plot([d["tx"][i], d["gx"][i]], [d["ty"][i], d["gy"][i]],
                color=VECTOR, linewidth=.9, alpha=.5, zorder=2,
                solid_capstyle="round")
    ax.scatter(d["gx"], d["gy"], s=26, facecolor=SAMPLE, edgecolor="white",
               linewidth=.7, alpha=.95, zorder=4)

    has_ellipse = False
    for r in rows:
        if r["cov"] is not None and np.all(np.isfinite(r["cov"])):
            vals, vecs = np.linalg.eigh(r["cov"])
            if np.all(vals > 1e-12):
                # 95% region for 2 dof: chi-square critical value 5.991.
                w, h = 2 * np.sqrt(5.991 * vals)
                ang = math.degrees(math.atan2(vecs[1, -1], vecs[0, -1]))
                ax.add_patch(Ellipse((r["mean_gx"], r["mean_gy"]), w, h, angle=ang,
                                     facecolor="none", edgecolor=ELLIPSE,
                                     linewidth=1.1, linestyle=(0, (4, 2.4)),
                                     alpha=.85, zorder=3))
                has_ellipse = True
        draw_target(ax, r["tx"], r["ty"], TARGET_INK, ring_pt=15, dot_pt=4.5,
                    lw=1.8, zorder=5)

    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_aspect("equal")
    ax.set_xlabel("Horizontal visual angle (deg)", fontsize=FS_AXIS)
    ax.set_ylabel("Vertical visual angle (deg)", fontsize=FS_AXIS)
    ax.tick_params(labelsize=FS_TICK)
    ax.spines[["top", "right"]].set_visible(False)

    target_key = target_proxy(TARGET_INK)
    handles = [target_key,
               Line2D([], [], marker="o", linestyle="none", markerfacecolor=SAMPLE,
                      markeredgecolor="white", markersize=7)]
    labels = ["Target marker", "Recorded gaze"]
    if has_ellipse:
        handles.append(Line2D([], [], color=ELLIPSE, linewidth=1.1,
                              linestyle=(0, (4, 2.4))))
        labels.append("95%")
    # Above the axes, not inside: every corner of this plot holds a target, so
    # an in-axes legend lands on data wherever it is put.
    ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1.01, 1, .1),
              mode="expand", ncol=3, frameon=False, fontsize=FS_LEGEND,
              labelcolor=INK, borderaxespad=0, handletextpad=.6,
              handler_map={target_key: bullseye_handler()})

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{stem}.{ext}", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def write_summary(rows: list[dict], d: dict, path: str):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "label", "n", "target_x_deg", "target_y_deg",
                    "bias_x_deg", "bias_y_deg", "accuracy_deg", "precision_deg"])
        for r in rows:
            w.writerow([r["target"], r["label"], r["n"],
                        f"{r['tx']:.3f}", f"{r['ty']:.3f}",
                        f"{r['dx']:.3f}", f"{r['dy']:.3f}",
                        f"{r['accuracy']:.3f}",
                        "" if math.isnan(r["precision"]) else f"{r['precision']:.3f}"])


def report(d: dict, rows: list[dict]):
    print(f"{os.path.basename(d['path'])}: {d['n']} samples over {len(rows)} targets "
          f"(field {d['field_mm']:.0f} mm, distance {d['dist_mm']:.0f} mm)")
    print(f"{'target':>7} {'n':>3} {'bias x':>8} {'bias y':>8} "
          f"{'accuracy':>9} {'precision':>10}")
    for r in rows:
        prec = "     —" if math.isnan(r["precision"]) else f"{r['precision']:9.3f}"
        print(f"{r['label']:>7} {r['n']:>3} {r['dx']:8.3f} {r['dy']:8.3f} "
              f"{r['accuracy']:9.3f} {prec}")
    acc = np.mean([r["accuracy"] for r in rows])
    bx = np.mean([r["dx"] for r in rows])
    by = np.mean([r["dy"] for r in rows])
    precs = [r["precision"] for r in rows if not math.isnan(r["precision"])]
    print(f"\noverall accuracy {acc:.3f} deg   "
          f"mean bias ({bx:+.3f}, {by:+.3f}) deg")
    if precs:
        print(f"overall precision {np.sqrt(np.mean(np.square(precs))):.3f} deg "
              f"(pooled over {len(precs)} targets with repeats)")
    else:
        print("precision undefined — one sample per target, so there is no "
              "repeat scatter to measure. Click each target 3-5 times for it.")


def self_test() -> int:
    """Synthetic data through the whole path, so the code is exercised without
    pretending the numbers mean anything."""
    rng = np.random.default_rng(0)
    out = os.path.join(HERE, "_selftest_markers.csv")
    pos = [0.18, 0.5, 0.82]
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample", "target", "target_label", "target_row", "target_col",
                    "target_x_norm", "target_y_norm", "gaze_x_norm", "gaze_y_norm",
                    "dx_mm", "dy_mm", "dx_deg", "dy_deg", "error_deg",
                    "field_width_mm", "viewing_distance_mm", "recorded_utc"])
        i = 0
        for r in range(3):
            for c in range(3):
                for _ in range(4):
                    i += 1
                    tx, ty = pos[c], pos[r]
                    gxn = tx + rng.normal(.012, .008)
                    gyn = ty + rng.normal(.006, .008)
                    to_deg = lambda n: math.degrees(math.atan2((n - .5) * 200, 400))
                    dxd = to_deg(gxn) - to_deg(tx)
                    dyd = to_deg(gyn) - to_deg(ty)
                    w.writerow([i, r * 3 + c, f"R{r+1}C{c+1}", r + 1, c + 1,
                                f"{tx:.6f}", f"{ty:.6f}", f"{gxn:.6f}", f"{gyn:.6f}",
                                0, 0, f"{dxd:.4f}", f"{dyd:.4f}",
                                f"{math.hypot(dxd, dyd):.4f}", 200, 400, ""])
    d = load(out)
    rows = per_target(d)
    figure_map(d, rows, os.path.join(HERE, "_selftest_map"))
    figure_scatter(d, rows, os.path.join(HERE, "_selftest_scatter"))
    report(d, rows)
    print("\nself-test OK — synthetic data, not a measurement.")
    return 0


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        return self_test()
    path = argv[0] if argv else find_export()
    d = load(path)
    rows = per_target(d)
    figure_map(d, rows, os.path.join(HERE, "fig_marker_error_map"))
    figure_scatter(d, rows, os.path.join(HERE, "fig_marker_error_scatter"))
    write_summary(rows, d, os.path.join(HERE, "marker_error_summary.csv"))
    report(d, rows)
    print("\nwrote fig_marker_error_map.{png,svg}, "
          "fig_marker_error_scatter.{png,svg}, marker_error_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

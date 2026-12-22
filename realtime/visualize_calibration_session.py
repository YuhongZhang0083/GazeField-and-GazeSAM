#!/usr/bin/env python3
"""
Visualize saved calibration-session pupil trajectories.

Outputs two figures:
1) Raw trajectory points for left/right eyes.
2) Processed view with broad outlier removal, the filtered trajectory,
   the detected pupil-trajectory center, and the template center.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["svg.fonttype"] = "none"


DEFAULT_LEFT_GRID = (
    "data/P01_16lines/gaze_vis3/"
    "adaptive_convolution_results/left_adaptive_conv_grid_rawcoord.npz"
)
DEFAULT_RIGHT_GRID = (
    "data/P01_16lines/gaze_vis3/"
    "adaptive_convolution_results/right_adaptive_conv_grid_rawcoord.npz"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize saved calibration-session pupil trajectories.")
    p.add_argument("--session-npz", required=True, help="Path to saved calibration session .npz")
    p.add_argument("--session-json", default=None, help="Path to saved calibration session .json")
    p.add_argument("--left-grid-npz", default=DEFAULT_LEFT_GRID)
    p.add_argument("--right-grid-npz", default=DEFAULT_RIGHT_GRID)
    p.add_argument("--support-core-percentile", type=float, default=60.0)
    p.add_argument("--initial-drop-sec", type=float, default=1.0)
    p.add_argument("--mad-sigma", type=float, default=5.5)
    p.add_argument("--output-dir", default=None, help="Directory for saved figures")
    p.add_argument("--show", action="store_true", help="Also show the figures interactively")
    return p.parse_args()


def load_json(path: str | None) -> dict:
    if path is None or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_session(npz_path: str) -> dict:
    d = np.load(npz_path)
    return {k: np.asarray(d[k]) for k in d.files}


def weighted_template_center(npz_path: str, support_core_percentile: float) -> dict:
    d = np.load(npz_path)
    x_axis = np.asarray(d["x_axis"], dtype=np.float64)
    y_axis = np.asarray(d["y_axis"], dtype=np.float64)
    support = np.asarray(d["support_grid"], dtype=np.float64)
    xx, yy = np.meshgrid(x_axis, y_axis)

    finite = np.isfinite(support)
    pos = support[finite & (support > 0.0)]
    if pos.size == 0:
        pos = support[finite]
    if pos.size == 0:
        pos = np.array([1.0], dtype=np.float64)

    thr = float(np.percentile(pos, np.clip(support_core_percentile, 0.0, 100.0)))
    w = np.where(finite & (support >= thr), np.maximum(support, 0.0), 0.0)
    if float(np.sum(w)) <= 1e-9:
        w = np.where(finite, np.maximum(support, 0.0), 0.0)
    if float(np.sum(w)) <= 1e-9:
        w = np.where(finite, 1.0, 0.0)

    wsum = float(np.sum(w)) + 1e-12
    return {
        "x": float(np.sum(xx * w) / wsum),
        "y": float(np.sum(yy * w) / wsum),
        "support_threshold": thr,
    }


def geometric_median(points: np.ndarray, eps: float = 1e-4, max_iter: int = 64) -> np.ndarray | None:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return None
    if pts.shape[0] == 1:
        return pts[0].copy()

    cur = np.median(pts, axis=0)
    for _ in range(max_iter):
        diff = pts - cur[None, :]
        dist = np.linalg.norm(diff, axis=1)
        near = dist < eps
        if np.any(near):
            return pts[np.flatnonzero(near)[0]].copy()
        w = 1.0 / np.maximum(dist, eps)
        nxt = np.sum(pts * w[:, None], axis=0) / np.sum(w)
        if np.linalg.norm(nxt - cur) < eps:
            return nxt
        cur = nxt
    return cur


def broad_filter(points: np.ndarray, times: np.ndarray, initial_drop_sec: float, mad_sigma: float) -> dict:
    pts = np.asarray(points, dtype=np.float64)
    n = int(pts.shape[0])
    raw_keep = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
    if n == 0 or int(np.count_nonzero(raw_keep)) == 0:
        return {
            "keep_mask": np.zeros((n,), dtype=bool),
            "sorted_points": np.zeros((0, 2), dtype=np.float64),
            "sorted_times": np.zeros((0,), dtype=np.float64),
            "sorted_keep_idx": np.zeros((0,), dtype=np.int64),
            "stats": {"n_raw": n, "n_valid": 0, "n_after_initial_drop": 0, "n_after_mad": 0},
        }

    valid_idx = np.flatnonzero(raw_keep)
    pts_valid = pts[valid_idx]
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    if t.shape[0] != n:
        t = np.arange(n, dtype=np.float64)
    t_valid = t[valid_idx]

    a_keep = np.ones(pts_valid.shape[0], dtype=bool)
    if pts_valid.shape[0] >= 12:
        t_rel = t_valid - float(np.nanmin(t_valid))
        cand = t_rel >= float(max(0.0, initial_drop_sec))
        if int(np.count_nonzero(cand)) >= max(8, int(0.35 * pts_valid.shape[0])):
            a_keep = cand

    idx_a_local = np.flatnonzero(a_keep)
    pts_a = pts_valid[idx_a_local]
    if pts_a.shape[0] < 3:
        idx_a_local = np.arange(pts_valid.shape[0], dtype=np.int64)
        pts_a = pts_valid

    mx = float(np.median(pts_a[:, 0]))
    my = float(np.median(pts_a[:, 1]))
    mad_x = float(np.median(np.abs(pts_a[:, 0] - mx)))
    mad_y = float(np.median(np.abs(pts_a[:, 1] - my)))
    span_x = float(max(np.ptp(pts_a[:, 0]), 1.0))
    span_y = float(max(np.ptp(pts_a[:, 1]), 1.0))
    sig_x = max(1.4826 * mad_x, 0.01 * span_x, 1e-6)
    sig_y = max(1.4826 * mad_y, 0.01 * span_y, 1e-6)
    b_keep_local = (
        (np.abs(pts_a[:, 0] - mx) <= float(mad_sigma) * sig_x)
        & (np.abs(pts_a[:, 1] - my) <= float(mad_sigma) * sig_y)
    )
    if int(np.count_nonzero(b_keep_local)) < 3:
        b_keep_local = np.ones(pts_a.shape[0], dtype=bool)

    keep_mask = np.zeros((n,), dtype=bool)
    keep_valid_local = np.zeros((pts_valid.shape[0],), dtype=bool)
    keep_valid_local[idx_a_local[b_keep_local]] = True
    keep_mask[valid_idx] = keep_valid_local

    kept_idx = np.flatnonzero(keep_mask)
    order = np.argsort(t[kept_idx], kind="stable")
    kept_sorted_idx = kept_idx[order]
    return {
        "keep_mask": keep_mask,
        "sorted_points": pts[kept_sorted_idx],
        "sorted_times": t[kept_sorted_idx],
        "sorted_keep_idx": kept_sorted_idx,
        "stats": {
            "n_raw": n,
            "n_valid": int(valid_idx.size),
            "n_after_initial_drop": int(pts_a.shape[0]),
            "n_after_mad": int(kept_sorted_idx.size),
        },
    }


def resolve_pball_center(session_meta: dict, eye_name: str, filtered_points: np.ndarray) -> tuple[float, float] | None:
    eye_center = session_meta.get(f"{eye_name}_center")
    if isinstance(eye_center, dict) and "x" in eye_center and "y" in eye_center:
        return float(eye_center["x"]), float(eye_center["y"])

    center = geometric_median(filtered_points)
    if center is None or not np.isfinite(center).all():
        return None
    return float(center[0]), float(center[1])


def plot_raw(ax, points: np.ndarray, times: np.ndarray, eye_name: str):
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] == 0:
        ax.set_title(f"{eye_name} raw")
        return
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    if t.shape[0] != pts.shape[0]:
        t = np.arange(pts.shape[0], dtype=np.float64)
    order = np.argsort(t, kind="stable")
    pts = pts[order]
    cs = np.linspace(0.0, 1.0, pts.shape[0])
    ax.scatter(pts[:, 0], pts[:, 1], c=cs, s=10, cmap="viridis", alpha=0.85, label="raw samples")
    ax.set_title(f"{eye_name} raw")


def plot_processed(
    ax,
    raw_points: np.ndarray,
    keep_mask: np.ndarray,
    filtered_sorted_points: np.ndarray,
    pball_center: tuple[float, float] | None,
    template_center: dict | None,
    eye_name: str,
):
    raw_points = np.asarray(raw_points, dtype=np.float64)
    keep_mask = np.asarray(keep_mask, dtype=bool)

    if raw_points.shape[0] > 0 and keep_mask.shape[0] == raw_points.shape[0]:
        out_mask = ~keep_mask
        if int(np.count_nonzero(out_mask)) > 0:
            ax.scatter(
                raw_points[out_mask, 0],
                raw_points[out_mask, 1],
                c="lightgray",
                s=22,
                marker="x",
                alpha=0.8,
                label="removed outliers",
            )

    pts = np.asarray(filtered_sorted_points, dtype=np.float64)
    if pts.shape[0] > 0:
        cs = np.linspace(0.0, 1.0, pts.shape[0])
        ax.scatter(pts[:, 0], pts[:, 1], c=cs, s=12, cmap="viridis", alpha=0.95, label="filtered trajectory")

    if template_center is not None:
        ax.plot(
            float(template_center["x"]),
            float(template_center["y"]),
            marker="x",
            markersize=12,
            color="limegreen",
            mew=2.2,
            label="template center",
        )
    if pball_center is not None:
        ax.plot(
            float(pball_center[0]),
            float(pball_center[1]),
            marker="+",
            markersize=16,
            color="red",
            mew=2.4,
            label="estimated trajectory center",
        )
        if template_center is not None:
            ax.arrow(
                float(pball_center[0]),
                float(pball_center[1]),
                float(template_center["x"] - pball_center[0]),
                float(template_center["y"] - pball_center[1]),
                color="red",
                linewidth=1.6,
                head_width=0.8,
                head_length=1.0,
                length_includes_head=True,
                alpha=0.8,
            )

    ax.set_title(f"{eye_name} processed")


def finalize_axis(ax, eye_name: str):
    ax.set_xlabel(f"{eye_name}_base_x (grid space)")
    ax.set_ylabel(f"{eye_name}_base_y (grid space)")
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(axis="both", which="both", length=0)
    ax.grid(False)
    ax.legend(loc="best", prop={"size": 11}, frameon=True)


def main():
    args = parse_args()
    session_npz = os.path.abspath(args.session_npz)
    session_json = args.session_json
    if session_json is None:
        stem, _ = os.path.splitext(session_npz)
        candidate = stem + ".json"
        session_json = candidate if os.path.exists(candidate) else None
    if session_json is not None:
        session_json = os.path.abspath(session_json)

    session = load_session(session_npz)
    meta = load_json(session_json)

    outdir = (
        os.path.abspath(args.output_dir)
        if args.output_dir is not None
        else os.path.join(os.path.dirname(session_npz), "visualizations")
    )
    os.makedirs(outdir, exist_ok=True)
    stem = Path(session_npz).stem

    template = {
        "left": weighted_template_center(args.left_grid_npz, args.support_core_percentile),
        "right": weighted_template_center(args.right_grid_npz, args.support_core_percentile),
    }

    raw_fig, raw_axes = plt.subplots(1, 2, figsize=(12.0, 5.0))
    proc_fig, proc_axes = plt.subplots(1, 2, figsize=(12.0, 5.0))

    summary_lines = []
    for ax_raw, ax_proc, eye_name in zip(raw_axes, proc_axes, ("left", "right")):
        pts = np.asarray(session.get(f"{eye_name}_points", np.zeros((0, 2))), dtype=np.float64)
        ts = np.asarray(session.get(f"{eye_name}_times", np.zeros((pts.shape[0],))), dtype=np.float64)

        plot_raw(ax_raw, pts, ts, eye_name)
        finalize_axis(ax_raw, eye_name)

        filt = broad_filter(
            pts,
            ts,
            initial_drop_sec=args.initial_drop_sec,
            mad_sigma=args.mad_sigma,
        )
        pball_center = resolve_pball_center(meta, eye_name, filt["sorted_points"])

        plot_processed(
            ax_proc,
            raw_points=pts,
            keep_mask=filt["keep_mask"],
            filtered_sorted_points=filt["sorted_points"],
            pball_center=pball_center,
            template_center=template[eye_name],
            eye_name=eye_name,
        )
        finalize_axis(ax_proc, eye_name)

        summary_lines.append(
            f"{eye_name}: raw={pts.shape[0]} kept={int(np.count_nonzero(filt['keep_mask']))} "
            f"pball_center={None if pball_center is None else (round(pball_center[0], 2), round(pball_center[1], 2))} "
            f"template_center=({template[eye_name]['x']:.2f}, {template[eye_name]['y']:.2f})"
        )

    raw_title = f"Calibration Raw Trajectories: {stem}"
    proc_title = f"Calibration Processed Trajectories: {stem}"
    raw_fig.suptitle(raw_title, fontsize=12)
    proc_fig.suptitle(proc_title + "\n" + " | ".join(summary_lines), fontsize=11)
    raw_fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.95))
    proc_fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.92))

    raw_png = os.path.join(outdir, f"{stem}_raw.png")
    proc_png = os.path.join(outdir, f"{stem}_processed.png")
    raw_pdf = os.path.join(outdir, f"{stem}_raw.pdf")
    proc_pdf = os.path.join(outdir, f"{stem}_processed.pdf")
    raw_svg = os.path.join(outdir, f"{stem}_raw.svg")
    proc_svg = os.path.join(outdir, f"{stem}_processed.svg")

    raw_fig.savefig(raw_png, dpi=600, bbox_inches="tight")
    proc_fig.savefig(proc_png, dpi=600, bbox_inches="tight")
    raw_fig.savefig(raw_pdf, bbox_inches="tight")
    proc_fig.savefig(proc_pdf, bbox_inches="tight")
    raw_fig.savefig(raw_svg, bbox_inches="tight")
    proc_fig.savefig(proc_svg, bbox_inches="tight")
    print(f"Saved raw visualization: {raw_pdf}")
    print(f"Saved processed visualization: {proc_pdf}")
    print(f"Saved raw visualization: {raw_svg}")
    print(f"Saved processed visualization: {proc_svg}")
    print(f"Saved raw visualization: {raw_png}")
    print(f"Saved processed visualization: {proc_png}")
    for line in summary_lines:
        print(line)

    if args.show:
        plt.show()
    else:
        plt.close(raw_fig)
        plt.close(proc_fig)


if __name__ == "__main__":
    main()

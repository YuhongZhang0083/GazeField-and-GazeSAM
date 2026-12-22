#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export red-square trajectory (scan_interface) and MPS-derived gaze trajectory as CSV + PNG.

Scan path
---------
Reads ``square_scan_frames.csv`` (``scan_interface.py``): computes square center per row.

MPS path (you provide one CSV already produced from MPS + calibration)
-----------------------------------------------------------------------
- **Screen pixels**: e.g. ``map_gaze_to_screen_per_frame.py`` output with
  ``screen_x``, ``screen_y``, ``tracking_timestamp_us``, optional ``valid``.
- **Camera pixels**: e.g. ``aria_vrs_gaze_to_pixels.py`` output with ``u``, ``v``,
  ``tracking_timestamp_us``, optional ``valid``.

If both trajectories are in **screen** coordinates, a single overlay plot is drawn;
otherwise two subplots (scan screen vs gaze camera).

Example (WSL)
-------------
  python3 export_scan_and_mps_trajectories.py \
    --square-csv eye_tracking_interface/eye_tracking_interface/records/P01/20260406_160217/square_scan_frames.csv \
    --gaze-csv gaze_screen_per_frame.csv \
    --screen-width 2560 --screen-height 1440 \
    --outdir trajectories_out

  python3 export_scan_and_mps_trajectories.py \\
    --square-csv .../square_scan_frames.csv \\
    --gaze-csv gaze_pixels_camera_rgb.csv \\
    --screen-width 2560 --screen-height 1440 \\
    --outdir trajectories_out
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export scan square + MPS gaze trajectories (CSV + plot).")
    p.add_argument("--square-csv", required=True, help="square_scan_frames.csv from scan_interface.")
    p.add_argument(
        "--gaze-csv",
        default=None,
        help="MPS-derived gaze CSV (screen_x/y or u/v + tracking_timestamp_us).",
    )
    p.add_argument(
        "--screen-width",
        type=float,
        default=None,
        help="Plot bound / metadata (default: from square CSV window_width if present).",
    )
    p.add_argument(
        "--screen-height",
        type=float,
        default=None,
        help="Plot bound / metadata (default: from square CSV window_height if present).",
    )
    p.add_argument("--outdir", required=True, help="Output directory.")
    p.add_argument("--no-plot", action="store_true", help="Only write CSV files.")
    p.add_argument(
        "--valid-only",
        action="store_true",
        help="For gaze CSV: keep rows where valid==1 (if column exists).",
    )
    return p.parse_args()


def _load_scan_trajectory(path: Path) -> pd.DataFrame:
    s = pd.read_csv(path)
    need = {"square_left", "square_top", "square_right", "square_bottom"}
    miss = need - set(s.columns)
    if miss:
        raise ValueError(f"square CSV missing columns: {sorted(miss)}")
    out = pd.DataFrame()
    if "frame_idx" in s.columns:
        out["frame_idx"] = s["frame_idx"].astype(int)
    else:
        out["frame_idx"] = np.arange(len(s), dtype=int)
    if "timestamp" in s.columns:
        out["timestamp"] = s["timestamp"].astype(str)
    out["square_cx"] = (s["square_left"].astype(np.float64) + s["square_right"].astype(np.float64)) * 0.5
    out["square_cy"] = (s["square_top"].astype(np.float64) + s["square_bottom"].astype(np.float64)) * 0.5
    out["square_left"] = s["square_left"].astype(np.float64)
    out["square_top"] = s["square_top"].astype(np.float64)
    out["square_right"] = s["square_right"].astype(np.float64)
    out["square_bottom"] = s["square_bottom"].astype(np.float64)
    if "window_width" in s.columns:
        out["window_width"] = s["window_width"]
    if "window_height" in s.columns:
        out["window_height"] = s["window_height"]
    return out


def _load_gaze_trajectory(path: Path, valid_only: bool) -> tuple[pd.DataFrame, str]:
    g = pd.read_csv(path)
    if "tracking_timestamp_us" not in g.columns:
        raise ValueError("gaze CSV must contain tracking_timestamp_us")
    out = pd.DataFrame()
    out["tracking_timestamp_us"] = g["tracking_timestamp_us"].astype(np.float64)

    if "screen_x" in g.columns and "screen_y" in g.columns:
        space = "screen_px"
        out["x"] = pd.to_numeric(g["screen_x"], errors="coerce")
        out["y"] = pd.to_numeric(g["screen_y"], errors="coerce")
    elif "u" in g.columns and "v" in g.columns:
        space = "camera_rgb_px"
        out["x"] = pd.to_numeric(g["u"], errors="coerce")
        out["y"] = pd.to_numeric(g["v"], errors="coerce")
    else:
        raise ValueError("gaze CSV needs (screen_x, screen_y) or (u, v)")

    if "valid" in g.columns:
        out["valid"] = pd.to_numeric(g["valid"], errors="coerce").fillna(0).astype(int)
    if valid_only:
        if "valid" in g.columns:
            out = out.loc[g["valid"].fillna(0).astype(int) == 1].reset_index(drop=True)
        else:
            m = np.isfinite(out["x"].to_numpy()) & np.isfinite(out["y"].to_numpy())
            out = out.loc[m].reset_index(drop=True)

    out["coord_space"] = space
    out = out.sort_values("tracking_timestamp_us").reset_index(drop=True)
    return out, space


def _plot(
    scan: pd.DataFrame,
    gaze: pd.DataFrame | None,
    gaze_space: str | None,
    sw: float,
    sh: float,
    out_png: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sx = scan["square_cx"].to_numpy(dtype=np.float64)
    sy = scan["square_cy"].to_numpy(dtype=np.float64)

    overlay = gaze is not None and gaze_space == "screen_px"

    if overlay:
        fig, ax = plt.subplots(figsize=(10, 5.6))
        ax.plot(sx, sy, color="crimson", linewidth=1.2, alpha=0.85, label="red square (scan)")
        ax.scatter(sx[0], sy[0], c="darkred", s=36, zorder=5, label="scan start")
        gx = gaze["x"].to_numpy(dtype=np.float64)
        gy = gaze["y"].to_numpy(dtype=np.float64)
        m = np.isfinite(gx) & np.isfinite(gy)
        ax.plot(gx[m], gy[m], color="royalblue", linewidth=0.8, alpha=0.55, label="MPS gaze (screen)")
        ax.scatter(gx[m][0], gy[m][0], c="navy", s=30, zorder=5, label="gaze start (first plotted)")
        ax.set_xlim(0, sw)
        ax.set_ylim(sh, 0)
        ax.set_aspect("equal")
        ax.set_xlabel("screen x (px)")
        ax.set_ylabel("screen y (px)")
        ax.set_title("Scan square vs MPS gaze (screen pixels)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.25)
    else:
        fig, axes = plt.subplots(1, 2 if gaze is not None else 1, figsize=(12, 5.6))
        if gaze is None:
            ax0 = axes
        else:
            ax0, ax1 = axes
        ax0.plot(sx, sy, color="crimson", linewidth=1.2)
        ax0.scatter(sx[0], sy[0], c="darkred", s=36, zorder=5)
        ax0.set_xlim(0, sw)
        ax0.set_ylim(sh, 0)
        ax0.set_aspect("equal")
        ax0.set_xlabel("screen x (px)")
        ax0.set_ylabel("screen y (px)")
        ax0.set_title("Red square trajectory (scan_interface)")
        ax0.grid(True, alpha=0.25)

        if gaze is not None:
            gx = gaze["x"].to_numpy(dtype=np.float64)
            gy = gaze["y"].to_numpy(dtype=np.float64)
            m = np.isfinite(gx) & np.isfinite(gy)
            ax1.plot(gx[m], gy[m], color="royalblue", linewidth=0.8)
            ax1.scatter(gx[m][0], gy[m][0], c="navy", s=30, zorder=5)
            ax1.set_aspect("equal")
            ax1.set_title(f"MPS gaze ({gaze_space})")
            ax1.set_xlabel("x (px)")
            ax1.set_ylabel("y (px)")
            ax1.grid(True, alpha=0.25)
            if gaze_space == "camera_rgb_px":
                ax1.invert_yaxis()

    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    sq_path = Path(args.square_csv)
    scan = _load_scan_trajectory(sq_path)
    scan_path = outdir / "scan_square_trajectory.csv"
    scan.to_csv(scan_path, index=False)
    print(f"[OK] {scan_path}  rows={len(scan)}")

    sw = float(args.screen_width) if args.screen_width is not None else None
    sh = float(args.screen_height) if args.screen_height is not None else None
    if sw is None and "window_width" in scan.columns and len(scan):
        sw = float(scan["window_width"].iloc[0])
    if sh is None and "window_height" in scan.columns and len(scan):
        sh = float(scan["window_height"].iloc[0])
    if sw is None or sh is None:
        raise ValueError("Set --screen-width and --screen-height if not in square CSV.")

    gaze_space = None
    gaze_df = None
    if args.gaze_csv:
        gaze_df, gaze_space = _load_gaze_trajectory(Path(args.gaze_csv), args.valid_only)
        gaze_out = gaze_df.rename(columns={"x": "gaze_x", "y": "gaze_y"})
        mps_path = outdir / "mps_gaze_trajectory.csv"
        gaze_out.to_csv(mps_path, index=False)
        print(f"[OK] {mps_path}  rows={len(gaze_df)}  coord_space={gaze_space}")

    if not args.no_plot:
        png = outdir / "trajectories_plot.png"
        _plot(scan, gaze_df, gaze_space, sw, sh, png)
        print(f"[OK] {png}")

    print(
        "[INFO] Raw MPS eye_gaze CSV → camera: run aria_vrs_gaze_to_pixels.py; "
        "→ screen: map_gaze_to_screen_per_frame.py, then pass outputs here."
    )


if __name__ == "__main__":
    main()

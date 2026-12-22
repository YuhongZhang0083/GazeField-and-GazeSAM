#!/usr/bin/env python3
"""
Interactive viewer for left/right pupil trajectories.

Click on either subplot to print the clicked coordinate and the nearest CSV sample.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_CSV = (
    "gazefield/"
    "P01_merged_pupil_yaw_pitch.csv"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive pupil trajectory click viewer.")
    p.add_argument("--csv", default=DEFAULT_CSV, help="Merged pupil/yaw/pitch CSV to visualize.")
    p.add_argument("--point-size", type=float, default=10.0)
    p.add_argument("--alpha", type=float, default=0.28)
    p.add_argument(
        "--require-both-pupils",
        action="store_true",
        help="Filter to rows with n_pupil>=2 when that column exists.",
    )
    return p.parse_args()


def load_csv(path: str, require_both_pupils: bool) -> pd.DataFrame:
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    need = [
        "left_pupil_cx",
        "left_pupil_cy",
        "right_pupil_cx",
        "right_pupil_cy",
    ]
    missing = [col for col in need if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.dropna(subset=need).copy()
    if require_both_pupils and "n_pupil" in df.columns:
        df = df[df["n_pupil"] >= 2].copy()
    return df


def _format_optional(row: pd.Series, key: str) -> str:
    if key not in row.index:
        return "n/a"
    val = row[key]
    if pd.isna(val):
        return "n/a"
    if isinstance(val, (float, np.floating)):
        return f"{float(val):.3f}"
    return str(val)


def main():
    args = parse_args()
    df = load_csv(args.csv, require_both_pupils=args.require_both_pupils)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0))
    eye_cfg = {
        "left": {
            "ax": axes[0],
            "xcol": "left_pupil_cx",
            "ycol": "left_pupil_cy",
            "title": "Left Eye Pupil Trajectory",
        },
        "right": {
            "ax": axes[1],
            "xcol": "right_pupil_cx",
            "ycol": "right_pupil_cy",
            "title": "Right Eye Pupil Trajectory",
        },
    }

    click_markers: dict[str, tuple[any, any]] = {}

    for eye, cfg in eye_cfg.items():
        ax = cfg["ax"]
        xs = df[cfg["xcol"]].to_numpy(dtype=np.float64)
        ys = df[cfg["ycol"]].to_numpy(dtype=np.float64)
        ax.scatter(xs, ys, s=args.point_size, c="black", alpha=args.alpha, linewidths=0.0)
        ax.set_title(cfg["title"])
        ax.set_xlabel(cfg["xcol"])
        ax.set_ylabel(cfg["ycol"])
        ax.invert_yaxis()
        ax.grid(alpha=0.15)
        marker = ax.scatter([], [], s=80, c="red", marker="x", linewidths=2.0, zorder=5)
        txt = ax.text(
            0.02,
            0.02,
            "Click to inspect coordinates",
            transform=ax.transAxes,
            fontsize=9,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none", "pad": 4.0},
        )
        click_markers[eye] = (marker, txt)

    csv_name = Path(args.csv).name
    fig.suptitle(
        f"Pupil Trajectory Click Viewer: {csv_name}\n"
        "Click inside either subplot to print the clicked coordinate and nearest sample.",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.94))

    def on_click(event):
        if event.inaxes is None or event.xdata is None or event.ydata is None:
            return

        selected_eye = None
        for eye, cfg in eye_cfg.items():
            if event.inaxes is cfg["ax"]:
                selected_eye = eye
                break
        if selected_eye is None:
            return

        cfg = eye_cfg[selected_eye]
        xcol = cfg["xcol"]
        ycol = cfg["ycol"]
        xs = df[xcol].to_numpy(dtype=np.float64)
        ys = df[ycol].to_numpy(dtype=np.float64)

        click_x = float(event.xdata)
        click_y = float(event.ydata)
        d2 = (xs - click_x) ** 2 + (ys - click_y) ** 2
        idx = int(np.argmin(d2))
        row = df.iloc[idx]

        marker, txt = click_markers[selected_eye]
        marker.set_offsets(np.array([[click_x, click_y]], dtype=np.float64))
        txt.set_text(
            f"clicked=({click_x:.3f}, {click_y:.3f})\n"
            f"nearest=({float(row[xcol]):.3f}, {float(row[ycol]):.3f})\n"
            f"frame={_format_optional(row, 'frame_index')} yaw={_format_optional(row, 'yaw_deg')} pitch={_format_optional(row, 'pitch_deg')}"
        )
        fig.canvas.draw_idle()

        print(
            f"[{selected_eye}] clicked=({click_x:.6f}, {click_y:.6f}) | "
            f"nearest=({float(row[xcol]):.6f}, {float(row[ycol]):.6f}) | "
            f"frame_index={_format_optional(row, 'frame_index')} "
            f"yaw_deg={_format_optional(row, 'yaw_deg')} "
            f"pitch_deg={_format_optional(row, 'pitch_deg')} "
            f"image={_format_optional(row, 'image')}"
        )

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()


if __name__ == "__main__":
    main()

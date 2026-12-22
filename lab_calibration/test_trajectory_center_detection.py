#!/usr/bin/env python3
"""
Standalone trajectory-center testing for pupil coordinate trajectories.

It estimates one robust trajectory center per eye from all (x, y) points, writes
center statistics, and saves visual diagnostics with inliers/outliers highlighted.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone robust trajectory-center detection from pupil x/y points."
    )
    parser.add_argument(
        "--pupil-csv",
        default=(
            "data/P01_16lines/"
            "train_test_coordinates/summary_master_merged.csv"
        ),
    )
    parser.add_argument(
        "--yawpitch-csv",
        default=(
            "data/P01_16lines/"
            "train_test_coordinates/P01_16lines_frameyawpitch_final2.csv"
        ),
        help="Optional CSV with yaw/pitch by frame_index for coloring.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/P01_16lines/gaze_vis3",
    )
    parser.add_argument(
        "--order-col",
        default="frame_index",
        help="Column used for temporal order when dropping early noisy points.",
    )
    parser.add_argument(
        "--color-col",
        default="pitch_deg",
        help="Column used to color inlier points in visualization (fallback: frame index).",
    )
    parser.add_argument(
        "--drop-initial-frac",
        type=float,
        default=0.08,
        help="Drop earliest fraction of ordered samples before center fitting.",
    )
    parser.add_argument(
        "--mad-sigma",
        type=float,
        default=4.0,
        help="MAD sigma threshold for outlier filtering.",
    )
    parser.add_argument(
        "--density-percentile",
        type=float,
        default=72.0,
        help="Density percentile threshold for selecting trajectory-core inliers.",
    )
    parser.add_argument(
        "--min-inlier-fraction",
        type=float,
        default=0.20,
        help="Minimum inlier fraction; density threshold relaxes if too few points remain.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=72,
        help="Histogram bins per axis for density estimation.",
    )
    return parser.parse_args()


def smooth_histogram_2d(hist: np.ndarray, passes: int = 2) -> np.ndarray:
    """Simple separable smoothing without external dependencies."""
    out = hist.astype(np.float64, copy=True)
    kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64)
    kernel /= np.sum(kernel)
    for _ in range(max(1, int(passes))):
        out = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), axis=0, arr=out)
        out = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), axis=1, arr=out)
    return out


def robust_trajectory_center(
    points_xy: np.ndarray,
    order_values: np.ndarray,
    drop_initial_frac: float,
    mad_sigma: float,
    density_percentile: float,
    min_inlier_fraction: float,
    bins: int,
) -> dict:
    """
    Estimate trajectory center from points with 3-stage filtering:
    1) drop earliest samples,
    2) MAD outlier rejection,
    3) keep dense-core points by smoothed histogram density.
    """
    pts = np.asarray(points_xy, dtype=np.float64)
    n_raw = int(pts.shape[0])
    valid_mask = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
    idx_valid = np.flatnonzero(valid_mask)

    result = {
        "center_x": np.nan,
        "center_y": np.nan,
        "naive_x": np.nan,
        "naive_y": np.nan,
        "sig_x": np.nan,
        "sig_y": np.nan,
        "inlier_mask": np.zeros(n_raw, dtype=bool),
        "valid_mask": valid_mask,
        "stats": {
            "n_raw": n_raw,
            "n_valid": int(idx_valid.size),
            "n_after_initial_drop": 0,
            "n_after_mad": 0,
            "n_inlier": 0,
            "n_outlier": 0,
        },
    }

    if idx_valid.size < 3:
        return result

    pts_v = pts[idx_valid]
    naive_x = float(np.median(pts_v[:, 0]))
    naive_y = float(np.median(pts_v[:, 1]))
    result["naive_x"] = naive_x
    result["naive_y"] = naive_y

    order = np.asarray(order_values, dtype=np.float64).reshape(-1)
    if order.shape[0] != n_raw:
        order = np.arange(n_raw, dtype=np.float64)
    order_v = order[idx_valid]

    min_inlier_n = int(max(12, round(min_inlier_fraction * max(1, idx_valid.size))))
    bins = int(np.clip(bins, 24, 220))

    # Stage A: drop earliest samples by order percentile (startup/no-glasses cleanup).
    a_keep = np.ones(idx_valid.size, dtype=bool)
    if idx_valid.size >= max(16, min_inlier_n) and drop_initial_frac > 0.0:
        frac = float(np.clip(drop_initial_frac, 0.0, 0.8))
        thr = float(np.quantile(order_v, frac))
        cand = order_v >= thr
        if int(np.count_nonzero(cand)) >= min_inlier_n:
            a_keep = cand
    idx_a = idx_valid[a_keep]
    pts_a = pts[idx_a]
    if pts_a.shape[0] < 3:
        idx_a = idx_valid
        pts_a = pts[idx_a]

    # Stage B: MAD outlier rejection around median.
    mx = float(np.median(pts_a[:, 0]))
    my = float(np.median(pts_a[:, 1]))
    mad_x = float(np.median(np.abs(pts_a[:, 0] - mx)))
    mad_y = float(np.median(np.abs(pts_a[:, 1] - my)))
    span_x = float(np.max(pts_a[:, 0]) - np.min(pts_a[:, 0])) if pts_a.shape[0] > 1 else 1.0
    span_y = float(np.max(pts_a[:, 1]) - np.min(pts_a[:, 1])) if pts_a.shape[0] > 1 else 1.0
    sig_x_mad = max(1.4826 * mad_x, 0.01 * span_x, 1e-6)
    sig_y_mad = max(1.4826 * mad_y, 0.01 * span_y, 1e-6)
    b_keep = (
        (np.abs(pts_a[:, 0] - mx) <= mad_sigma * sig_x_mad)
        & (np.abs(pts_a[:, 1] - my) <= mad_sigma * sig_y_mad)
    )
    if int(np.count_nonzero(b_keep)) >= min_inlier_n:
        idx_b = idx_a[b_keep]
    else:
        idx_b = idx_a
    pts_b = pts[idx_b]
    if pts_b.shape[0] < 3:
        idx_b = idx_a
        pts_b = pts[idx_b]

    # Stage C: density-core inlier selection from smoothed histogram.
    hist_b, xedges_b, yedges_b = np.histogram2d(pts_b[:, 0], pts_b[:, 1], bins=(bins, bins))
    hist_bs = smooth_histogram_2d(hist_b, passes=2)
    if float(np.sum(hist_bs)) > 1e-12:
        bx = np.searchsorted(xedges_b, pts_b[:, 0], side="right") - 1
        by = np.searchsorted(yedges_b, pts_b[:, 1], side="right") - 1
        bx = np.clip(bx, 0, bins - 1).astype(np.int32)
        by = np.clip(by, 0, bins - 1).astype(np.int32)
        dens = hist_bs[bx, by]

        dperc = float(np.clip(density_percentile, 35.0, 95.0))
        dthr = float(np.percentile(dens, dperc))
        c_keep = dens >= dthr
        if int(np.count_nonzero(c_keep)) < min_inlier_n:
            dthr_relaxed = float(np.percentile(dens, max(30.0, dperc - 20.0)))
            c_keep = dens >= dthr_relaxed
        idx_c = idx_b[c_keep] if int(np.count_nonzero(c_keep)) >= min_inlier_n else idx_b
    else:
        idx_c = idx_b

    pts_c = pts[idx_c]
    if pts_c.shape[0] < 3:
        idx_c = idx_b
        pts_c = pts[idx_c]

    # Final center: peak neighborhood weighted centroid on dense-core histogram.
    hist_c, xedges_c, yedges_c = np.histogram2d(pts_c[:, 0], pts_c[:, 1], bins=(bins, bins))
    hist_cs = smooth_histogram_2d(hist_c, passes=2)
    if float(np.sum(hist_cs)) <= 1e-12:
        center_x = float(np.median(pts_c[:, 0]))
        center_y = float(np.median(pts_c[:, 1]))
    else:
        ix, iy = np.unravel_index(int(np.argmax(hist_cs)), hist_cs.shape)
        xc = 0.5 * (xedges_c[:-1] + xedges_c[1:])
        yc = 0.5 * (yedges_c[:-1] + yedges_c[1:])
        i0, i1 = max(0, ix - 2), min(hist_cs.shape[0], ix + 3)
        j0, j1 = max(0, iy - 2), min(hist_cs.shape[1], iy + 3)
        patch = hist_cs[i0:i1, j0:j1]
        gx, gy = np.meshgrid(xc[i0:i1], yc[j0:j1], indexing="ij")
        wsum = float(np.sum(patch))
        if wsum <= 1e-12:
            center_x = float(xc[ix])
            center_y = float(yc[iy])
        else:
            center_x = float(np.sum(gx * patch) / wsum)
            center_y = float(np.sum(gy * patch) / wsum)

    qx0, qx1 = np.percentile(pts_c[:, 0], [20.0, 80.0])
    qy0, qy1 = np.percentile(pts_c[:, 1], [20.0, 80.0])
    sig_x = float(max((qx1 - qx0) * 0.7413, 1e-6))
    sig_y = float(max((qy1 - qy0) * 0.7413, 1e-6))

    inlier_mask = np.zeros(n_raw, dtype=bool)
    inlier_mask[idx_c] = True

    result["center_x"] = center_x
    result["center_y"] = center_y
    result["sig_x"] = sig_x
    result["sig_y"] = sig_y
    result["inlier_mask"] = inlier_mask
    result["stats"] = {
        "n_raw": n_raw,
        "n_valid": int(idx_valid.size),
        "n_after_initial_drop": int(pts_a.shape[0]),
        "n_after_mad": int(pts_b.shape[0]),
        "n_inlier": int(pts_c.shape[0]),
        "n_outlier": int(n_raw - pts_c.shape[0]),
    }
    return result


def load_merged_table(pupil_csv: str, yawpitch_csv: str) -> pd.DataFrame:
    pupil = pd.read_csv(pupil_csv)
    if "frame_index" in pupil.columns:
        pupil["frame_index"] = pd.to_numeric(pupil["frame_index"], errors="coerce")

    yp = None
    if yawpitch_csv and Path(yawpitch_csv).exists():
        yp = pd.read_csv(yawpitch_csv)
        if "frame_index" in yp.columns:
            yp["frame_index"] = pd.to_numeric(yp["frame_index"], errors="coerce")

    if yp is not None and "frame_index" in pupil.columns and "frame_index" in yp.columns:
        cols = ["frame_index"]
        for c in ("yaw_deg", "pitch_deg", "device_time_s", "t_rel_start_s"):
            if c in yp.columns:
                cols.append(c)
        yp_sub = yp[cols].drop_duplicates(subset=["frame_index"], keep="last")
        merged = pupil.merge(yp_sub, on="frame_index", how="left")
        return merged.reset_index(drop=True)
    return pupil.reset_index(drop=True)


def plot_eye(
    ax: plt.Axes,
    df: pd.DataFrame,
    eye_name: str,
    cx_col: str,
    cy_col: str,
    color_values: np.ndarray,
    color_label: str,
    result: dict,
) -> None:
    x = pd.to_numeric(df[cx_col], errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(df[cy_col], errors="coerce").to_numpy(dtype=np.float64)

    valid = result["valid_mask"]
    inlier = result["inlier_mask"] & valid
    outlier = valid & (~inlier)

    if np.count_nonzero(outlier) > 0:
        ax.scatter(
            x[outlier],
            y[outlier],
            s=18,
            marker="x",
            color="lightgray",
            alpha=0.85,
            label="filtered outliers",
        )

    if np.count_nonzero(inlier) > 0:
        sc = ax.scatter(
            x[inlier],
            y[inlier],
            c=color_values[inlier],
            s=14,
            cmap="viridis",
            alpha=0.82,
            label="core inliers",
        )
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label=color_label)

    if np.isfinite(result["naive_x"]) and np.isfinite(result["naive_y"]):
        ax.plot(
            result["naive_x"],
            result["naive_y"],
            marker="x",
            markersize=10,
            color="orange",
            mew=2.0,
            label="naive median",
        )
    if np.isfinite(result["center_x"]) and np.isfinite(result["center_y"]):
        ax.plot(
            result["center_x"],
            result["center_y"],
            marker="+",
            markersize=14,
            color="red",
            mew=2.4,
            label="robust center",
        )

    st = result["stats"]
    txt = (
        f"raw={st['n_raw']}, valid={st['n_valid']}\n"
        f"after_drop={st['n_after_initial_drop']}, after_mad={st['n_after_mad']}\n"
        f"inlier={st['n_inlier']}, outlier={st['n_outlier']}"
    )
    ax.text(
        0.02,
        0.02,
        txt,
        transform=ax.transAxes,
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none"},
    )

    ax.set_title(f"{eye_name} trajectory center test")
    ax.set_xlabel(cx_col)
    ax.set_ylabel(cy_col)
    ax.invert_yaxis()
    ax.grid(alpha=0.2)
    ax.legend(loc="best", fontsize=8)


def main() -> None:
    args = parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_merged_table(args.pupil_csv, args.yawpitch_csv)

    required = ["left_pupil_cx", "left_pupil_cy", "right_pupil_cx", "right_pupil_cy"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in input CSV: {missing}")

    if args.order_col in df.columns:
        order_values = pd.to_numeric(df[args.order_col], errors="coerce").to_numpy(dtype=np.float64)
    else:
        order_values = np.arange(len(df), dtype=np.float64)

    if args.color_col in df.columns:
        color_values = pd.to_numeric(df[args.color_col], errors="coerce").to_numpy(dtype=np.float64)
        color_label = args.color_col
    elif "frame_index" in df.columns:
        color_values = pd.to_numeric(df["frame_index"], errors="coerce").to_numpy(dtype=np.float64)
        color_label = "frame_index"
    else:
        color_values = np.arange(len(df), dtype=np.float64)
        color_label = "sample_index"

    left_pts = df[["left_pupil_cx", "left_pupil_cy"]].to_numpy(dtype=np.float64)
    right_pts = df[["right_pupil_cx", "right_pupil_cy"]].to_numpy(dtype=np.float64)

    left_res = robust_trajectory_center(
        left_pts,
        order_values=order_values,
        drop_initial_frac=float(np.clip(args.drop_initial_frac, 0.0, 0.8)),
        mad_sigma=float(max(1.5, args.mad_sigma)),
        density_percentile=float(np.clip(args.density_percentile, 35.0, 95.0)),
        min_inlier_fraction=float(np.clip(args.min_inlier_fraction, 0.05, 0.9)),
        bins=args.bins,
    )
    right_res = robust_trajectory_center(
        right_pts,
        order_values=order_values,
        drop_initial_frac=float(np.clip(args.drop_initial_frac, 0.0, 0.8)),
        mad_sigma=float(max(1.5, args.mad_sigma)),
        density_percentile=float(np.clip(args.density_percentile, 35.0, 95.0)),
        min_inlier_fraction=float(np.clip(args.min_inlier_fraction, 0.05, 0.9)),
        bins=args.bins,
    )

    centers_df = pd.DataFrame(
        [
            {
                "eye": "left",
                "center_x": left_res["center_x"],
                "center_y": left_res["center_y"],
                "naive_x": left_res["naive_x"],
                "naive_y": left_res["naive_y"],
                "sig_x": left_res["sig_x"],
                "sig_y": left_res["sig_y"],
                **left_res["stats"],
            },
            {
                "eye": "right",
                "center_x": right_res["center_x"],
                "center_y": right_res["center_y"],
                "naive_x": right_res["naive_x"],
                "naive_y": right_res["naive_y"],
                "sig_x": right_res["sig_x"],
                "sig_y": right_res["sig_y"],
                **right_res["stats"],
            },
        ]
    )

    centers_csv = out_dir / "trajectory_center_estimates.csv"
    centers_json = out_dir / "trajectory_center_estimates.json"
    centers_df.to_csv(centers_csv, index=False)
    with open(centers_json, "w", encoding="utf-8") as f:
        json.dump(centers_df.to_dict(orient="records"), f, indent=2)

    method_txt = (
        "Method: drop early samples by order percentile, MAD outlier filter, "
        "then dense-core histogram center."
    )
    param_txt = (
        f"drop_initial_frac={args.drop_initial_frac:.3f}, "
        f"mad_sigma={args.mad_sigma:.2f}, "
        f"density_percentile={args.density_percentile:.1f}, "
        f"min_inlier_fraction={args.min_inlier_fraction:.2f}, bins={args.bins}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6))
    plot_eye(
        axes[0],
        df=df,
        eye_name="Left eye",
        cx_col="left_pupil_cx",
        cy_col="left_pupil_cy",
        color_values=color_values,
        color_label=color_label,
        result=left_res,
    )
    plot_eye(
        axes[1],
        df=df,
        eye_name="Right eye",
        cx_col="right_pupil_cx",
        cy_col="right_pupil_cy",
        color_values=color_values,
        color_label=color_label,
        result=right_res,
    )
    fig.suptitle(f"Trajectory center detection (standalone)\n{method_txt}\n{param_txt}", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.90))
    overview_png = out_dir / "trajectory_center_detection_overview.png"
    fig.savefig(overview_png, dpi=180)
    plt.close(fig)

    for eye_name, cx_col, cy_col, res, fname in (
        ("Left eye", "left_pupil_cx", "left_pupil_cy", left_res, "left_trajectory_center_detection.png"),
        ("Right eye", "right_pupil_cx", "right_pupil_cy", right_res, "right_trajectory_center_detection.png"),
    ):
        fig, ax = plt.subplots(figsize=(7.0, 6.0))
        plot_eye(
            ax,
            df=df,
            eye_name=eye_name,
            cx_col=cx_col,
            cy_col=cy_col,
            color_values=color_values,
            color_label=color_label,
            result=res,
        )
        fig.suptitle(f"{eye_name} center detection\n{method_txt}\n{param_txt}", fontsize=10)
        fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.92))
        fig.savefig(out_dir / fname, dpi=180)
        plt.close(fig)

    print("Rows loaded:", len(df))
    print("Saved:", centers_csv)
    print("Saved:", centers_json)
    print("Saved:", overview_png)
    print("Output dir:", out_dir)
    print(
        "Estimated centers:"
        f" left=({left_res['center_x']:.3f}, {left_res['center_y']:.3f}),"
        f" right=({right_res['center_x']:.3f}, {right_res['center_y']:.3f})"
    )


if __name__ == "__main__":
    main()


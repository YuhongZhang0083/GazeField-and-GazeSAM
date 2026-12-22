#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def make_grid(x: np.ndarray, y: np.ndarray, grid_n: int = 260, margin: float = 0.03):
    xmin, xmax = float(np.min(x)), float(np.max(x))
    ymin, ymax = float(np.min(y)), float(np.max(y))
    dx = (xmax - xmin) * margin
    dy = (ymax - ymin) * margin
    gx = np.linspace(xmin - dx, xmax + dx, grid_n)
    gy = np.linspace(ymin - dy, ymax + dy, grid_n)
    xx, yy = np.meshgrid(gx, gy)
    return xx, yy


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_hull(points: np.ndarray) -> np.ndarray:
    pts = np.unique(points, axis=0)
    if len(pts) <= 2:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
    lower = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(tuple(p))
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(tuple(p))
    return np.array(lower[:-1] + upper[:-1], dtype=np.float64)


def points_in_hull_mask(xy_points: np.ndarray, xx: np.ndarray, yy: np.ndarray):
    from matplotlib.path import Path as MplPath
    hull = convex_hull(xy_points)
    if len(hull) < 3:
        return np.ones_like(xx, dtype=bool)
    poly = MplPath(hull)
    grid_xy = np.column_stack([xx.ravel(), yy.ravel()])
    inside = poly.contains_points(grid_xy)
    return inside.reshape(xx.shape)


def _estimate_local_density(x: np.ndarray, y: np.ndarray, bandwidth: float) -> np.ndarray:
    """Estimate local sample density at each point using a Gaussian KDE."""
    n = len(x)
    density = np.zeros(n, dtype=np.float64)
    chunk = 256
    bw2 = 2.0 * bandwidth * bandwidth
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        dx = x[i0:i1, None] - x[None, :]  # (chunk, n)
        dy = y[i0:i1, None] - y[None, :]
        dist2 = dx * dx + dy * dy
        density[i0:i1] = np.sum(np.exp(-dist2 / (bw2 + 1e-12)), axis=1)
    return density


def adaptive_kernel_smooth(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    strength: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    sigma_min: float,
    sigma_max: float,
    center_density_penalty: float = 0.0,
) -> np.ndarray:
    # Normalize strength to [0,1], then map to sigma range.
    s = np.abs(strength).astype(np.float64)
    if np.max(s) <= 1e-8:
        s_norm = np.zeros_like(s)
    else:
        s_norm = s / np.max(s)
    sigmas = sigma_min + (sigma_max - sigma_min) * s_norm

    # Density-based sigma shrinkage: in dense regions (center), shrink each
    # point's kernel so its influence stays very local → sharp 0-crossing.
    if center_density_penalty > 0:
        density_bw = float(np.median(sigmas))
        density = _estimate_local_density(x, y, density_bw)
        density_norm = density / (np.max(density) + 1e-12)
        # sigma_effective = sigma / (1 + penalty * density_norm)
        # At densest center: sigma shrinks by ~1/(1+penalty), e.g. penalty=5 → sigma/6
        # At sparse periphery: sigma stays ~unchanged
        sigmas = sigmas / (1.0 + center_density_penalty * density_norm)
        # Enforce a hard floor so kernels don't vanish entirely
        sigmas = np.maximum(sigmas, 0.5)

    h, w = xx.shape
    out_num = np.zeros((h, w), dtype=np.float64)
    out_den = np.zeros((h, w), dtype=np.float64)

    # Chunk over points to avoid huge memory.
    chunk = 128
    for i0 in range(0, len(x), chunk):
        i1 = min(i0 + chunk, len(x))
        px = x[i0:i1][:, None, None]
        py = y[i0:i1][:, None, None]
        pv = values[i0:i1][:, None, None]
        ps = sigmas[i0:i1][:, None, None]

        dist2 = (xx[None, :, :] - px) ** 2 + (yy[None, :, :] - py) ** 2
        k = np.exp(-dist2 / (2.0 * (ps ** 2 + 1e-12)))
        out_num += np.sum(k * pv, axis=0)
        out_den += np.sum(k, axis=0)

    z = out_num / (out_den + 1e-12)
    return z, out_den


def _gaussian_kernel1d(sigma: float) -> np.ndarray:
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    k /= (np.sum(k) + 1e-12)
    return k


def _convolve_rows(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    out = np.zeros_like(a, dtype=np.float64)
    for i in range(a.shape[0]):
        out[i] = np.convolve(a[i], k, mode="same")
    return out


def _convolve_cols(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    out = np.zeros_like(a, dtype=np.float64)
    for j in range(a.shape[1]):
        out[:, j] = np.convolve(a[:, j], k, mode="same")
    return out


def gaussian_smooth_nan(z: np.ndarray, sigma_px: float) -> np.ndarray:
    if sigma_px <= 0:
        return z.copy()
    k = _gaussian_kernel1d(sigma_px)
    valid = np.isfinite(z).astype(np.float64)
    z0 = np.nan_to_num(z, nan=0.0)
    num = _convolve_cols(_convolve_rows(z0, k), k)
    den = _convolve_cols(_convolve_rows(valid, k), k)
    out = num / (den + 1e-12)
    out[den < 1e-6] = np.nan
    return out


def plot_heatmap(
    xx: np.ndarray,
    yy: np.ndarray,
    z: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    title: str,
    out_png: Path,
    cmap: str,
    vlim: tuple[float, float],
):
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.pcolormesh(xx, yy, z, shading="auto", cmap=cmap, vmin=vlim[0], vmax=vlim[1])
    ax.scatter(x, y, s=2, c="k", alpha=0.25)
    ax.set_title(title)
    ax.set_xlabel("pupil_cx")
    ax.set_ylabel("pupil_cy")
    ax.invert_yaxis()
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("deg")
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def run_one_eye(
    eye_name: str,
    x: np.ndarray,
    y: np.ndarray,
    yaw: np.ndarray,
    pitch: np.ndarray,
    outdir: Path,
    grid_n: int,
    sigma_min: float,
    sigma_max: float,
    post_sigma: float,
    center_density_penalty: float = 0.0,
):
    xx, yy = make_grid(x, y, grid_n=grid_n)
    inside = points_in_hull_mask(np.column_stack([x, y]), xx, yy)

    # kernel size increases with angle magnitude
    angle_norm = np.sqrt(yaw ** 2 + pitch ** 2)

    z_yaw_raw, den_yaw = adaptive_kernel_smooth(
        x, y, yaw, angle_norm, xx, yy, sigma_min, sigma_max, center_density_penalty
    )
    z_pitch_raw, den_pitch = adaptive_kernel_smooth(
        x, y, pitch, angle_norm, xx, yy, sigma_min, sigma_max, center_density_penalty
    )
    support_raw = 0.5 * (den_yaw + den_pitch)

    z_yaw_raw = np.where(inside, z_yaw_raw, np.nan)
    z_pitch_raw = np.where(inside, z_pitch_raw, np.nan)

    z_yaw = gaussian_smooth_nan(z_yaw_raw, post_sigma)
    z_pitch = gaussian_smooth_nan(z_pitch_raw, post_sigma)
    support = gaussian_smooth_nan(support_raw, post_sigma)

    yaw_lim = (-float(np.max(np.abs(yaw))), float(np.max(np.abs(yaw))))
    pitch_lim = (-float(np.max(np.abs(pitch))), float(np.max(np.abs(pitch))))

    # Final outputs: adaptive convolution + smoothing on raw eye coordinates.
    plot_heatmap(
        xx, yy, z_yaw, x, y,
        title=f"{eye_name} yaw (adaptive convolution + smoothing, raw eye coords)",
        out_png=outdir / f"{eye_name}_yaw_adaptive_conv_rawcoord.png",
        cmap="RdBu_r",
        vlim=yaw_lim,
    )
    plot_heatmap(
        xx, yy, z_pitch, x, y,
        title=f"{eye_name} pitch (adaptive convolution + smoothing, raw eye coords)",
        out_png=outdir / f"{eye_name}_pitch_adaptive_conv_rawcoord.png",
        cmap="RdBu_r",
        vlim=pitch_lim,
    )

    # Save numeric grids for real-time lookup (bilinear interpolation).
    x_axis = xx[0, :].astype(np.float32)
    y_axis = yy[:, 0].astype(np.float32)
    np.savez(
        outdir / f"{eye_name}_adaptive_conv_grid_rawcoord.npz",
        x_axis=x_axis,
        y_axis=y_axis,
        yaw_grid=z_yaw.astype(np.float32),
        pitch_grid=z_pitch.astype(np.float32),
        support_grid=support.astype(np.float32),
        yaw_grid_raw=z_yaw_raw.astype(np.float32),
        pitch_grid_raw=z_pitch_raw.astype(np.float32),
        support_grid_raw=support_raw.astype(np.float32),
        sample_x=np.asarray(x, dtype=np.float32),
        sample_y=np.asarray(y, dtype=np.float32),
        sample_yaw=np.asarray(yaw, dtype=np.float32),
        sample_pitch=np.asarray(pitch, dtype=np.float32),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Adaptive kernel convolution heatmaps for gaze mapping.")
    p.add_argument(
        "--summary-csv",
        default="data/P01_16lines/train_test_coordinates/summary_master_merged.csv",
    )
    p.add_argument(
        "--angles-csv",
        default="data/P01_16lines/train_test_coordinates/P01_16lines_frameyawpitch_final2.csv",
    )
    p.add_argument(
        "--outdir",
        default="data/P01_16lines/gaze_vis3/adaptive_convolution_results/",
    )
    p.add_argument("--grid-n", type=int, default=300)
    p.add_argument("--sigma-min", type=float, default=3.0)
    p.add_argument("--sigma-max", type=float, default=22.0)
    p.add_argument("--post-sigma", type=float, default=1.2, help="Gaussian smoothing sigma in grid pixels.")
    p.add_argument(
        "--center-density-penalty", type=float, default=0.0,
        help="Inverse-density penalty to narrow the 0-level zone. "
             "Higher values (e.g. 3-10) reduce contribution of dense center clusters. 0 = off.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    s = pd.read_csv(args.summary_csv)
    s["frame_index"] = s["frame_index"].astype(int)

    if "yaw_deg" in s.columns and "pitch_deg" in s.columns:
        df = s
    else:
        a = pd.read_csv(args.angles_csv)
        a["frame_index"] = a["frame_index"].astype(int)
        df = s.merge(a[["frame_index", "yaw_deg", "pitch_deg"]], on="frame_index", how="left")
    need = [
        "left_pupil_cx", "left_pupil_cy",
        "right_pupil_cx", "right_pupil_cy",
        "yaw_deg", "pitch_deg",
    ]
    df = df.dropna(subset=need)
    if "n_pupil" in df.columns:
        df = df[df["n_pupil"] >= 2]

    yaw = df["yaw_deg"].to_numpy(dtype=np.float64)
    pitch = df["pitch_deg"].to_numpy(dtype=np.float64)

    lx_raw = df["left_pupil_cx"].to_numpy(dtype=np.float64)
    ly_raw = df["left_pupil_cy"].to_numpy(dtype=np.float64)
    rx_raw = df["right_pupil_cx"].to_numpy(dtype=np.float64)
    ry_raw = df["right_pupil_cy"].to_numpy(dtype=np.float64)

    run_one_eye(
        "left",
        lx_raw,
        ly_raw,
        yaw, pitch, outdir, args.grid_n, args.sigma_min, args.sigma_max, args.post_sigma,
        center_density_penalty=args.center_density_penalty,
    )
    run_one_eye(
        "right",
        rx_raw,
        ry_raw,
        yaw, pitch, outdir, args.grid_n, args.sigma_min, args.sigma_max, args.post_sigma,
        center_density_penalty=args.center_density_penalty,
    )

    print("Saved:")
    print(outdir / "left_yaw_adaptive_conv_rawcoord.png")
    print(outdir / "left_pitch_adaptive_conv_rawcoord.png")
    print(outdir / "right_yaw_adaptive_conv_rawcoord.png")
    print(outdir / "right_pitch_adaptive_conv_rawcoord.png")
    print(outdir / "left_adaptive_conv_grid_rawcoord.npz")
    print(outdir / "right_adaptive_conv_grid_rawcoord.npz")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
ASR-style multi-trial gaze-field aggregation.

Pipeline per eye:
1) Detect robust center from support-density core (per trial).
2) Align all trial maps to a common center.
3) Patchwise ASR-style subspace attenuation across trials.
4) Robust support-weighted fusion into one denoised field.

Input format:
- Repeated --trial "left_trial_npz,right_trial_npz"
- OR repeated --trial-dir /path/to/trial/convolution (auto-discovers left/right npz)
- Each npz is expected to contain:
  x_axis, y_axis, yaw_grid, pitch_grid, support_grid
  and optionally *_raw variants.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


EPS = 1e-12


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Center-align + ASR aggregate repeated gaze-field templates."
    )
    p.add_argument(
        "--trial",
        action="append",
        default=[],
        help='One trial pair: "left_npz,right_npz". Repeat this flag for each trial.',
    )
    p.add_argument(
        "--trial-dir",
        action="append",
        default=[],
        help=(
            "Trial directory that contains left/right files matching "
            "left_adaptive_conv_grid_rawcoord*.npz and "
            "right_adaptive_conv_grid_rawcoord*.npz. Repeat for multiple trials."
        ),
    )
    p.add_argument(
        "--outdir",
        default="data/asr_gaze_aggregate",
        help="Output directory.",
    )
    p.add_argument(
        "--aggregate-method",
        choices=["asr", "mean"],
        default="asr",
        help="Aggregation method after center alignment: ASR-based or direct trial mean.",
    )
    p.add_argument(
        "--use-raw-grids",
        action="store_true",
        help="Use yaw_grid_raw/pitch_grid_raw/support_grid_raw instead of smoothed grids.",
    )
    p.add_argument(
        "--center-density-percentile",
        type=float,
        default=72.0,
        help="Support percentile for dense-core candidate points.",
    )
    p.add_argument(
        "--center-mad-sigma",
        type=float,
        default=4.0,
        help="MAD threshold used in center outlier filtering.",
    )
    p.add_argument(
        "--center-bins",
        type=int,
        default=72,
        help="Histogram bins per axis for center detection.",
    )
    p.add_argument(
        "--center-peak-radius",
        type=int,
        default=2,
        help="Peak neighborhood radius for final weighted centroid.",
    )
    p.add_argument(
        "--patch-size",
        type=int,
        default=21,
        help="Patch size for ASR patchwise processing.",
    )
    p.add_argument(
        "--patch-stride",
        type=int,
        default=10,
        help="Patch stride for ASR patchwise processing.",
    )
    p.add_argument(
        "--clean-ref-percentile",
        type=float,
        default=35.0,
        help="Use lowest-dispersion patches up to this percentile to form ASR reference covariance.",
    )
    p.add_argument(
        "--asr-kappa",
        type=float,
        default=3.5,
        help="ASR eigenvalue clipping threshold multiplier (median + kappa*MAD).",
    )
    p.add_argument(
        "--asr-shrinkage",
        type=float,
        default=0.20,
        help="Shrinkage for reference covariance regularization.",
    )
    p.add_argument(
        "--min-valid-trials",
        type=int,
        default=2,
        help="Minimum trials required to fuse a pixel.",
    )
    p.add_argument(
        "--min-valid-cols",
        type=int,
        default=48,
        help="Minimum fully-valid patch pixels needed to run ASR on a patch.",
    )
    p.add_argument(
        "--huber-k",
        type=float,
        default=2.5,
        help="Huber scale factor for robust trial fusion.",
    )
    p.add_argument(
        "--post-sigma",
        type=float,
        default=2.2,
        help="Post-smoothing sigma (grid pixels) after ASR fusion.",
    )
    p.add_argument(
        "--post-iters",
        type=int,
        default=2,
        help="Number of post-smoothing iterations for yaw/pitch.",
    )
    p.add_argument(
        "--output-grid-n",
        type=int,
        default=0,
        help="If >0, force this output grid size per axis. If 0, auto uses minimum across trials.",
    )
    p.add_argument(
        "--refine-alignment",
        action="store_true",
        help=(
            "After center-based translation alignment, run phase-correlation on "
            "the yaw cube to detect and correct residual per-trial shifts.  "
            "Useful when support-center detection is noisy."
        ),
    )
    p.add_argument(
        "--support-boundary-threshold",
        type=float,
        default=300.0,
        help="Effective-boundary threshold on support. Boundary is contour at this value.",
    )
    p.add_argument(
        "--disable-support-threshold-mask",
        action="store_true",
        help="If set, do not mask yaw/pitch outside support-threshold region.",
    )
    return p.parse_args()


def _pick_unique(paths: List[Path], side: str, trial_dir: Path) -> Path:
    if len(paths) == 0:
        raise FileNotFoundError(
            f'No {side} npz found in {trial_dir}. Expected pattern "{side}_adaptive_conv_grid_rawcoord*.npz"'
        )
    if len(paths) > 1:
        msg = "\n".join(f"  - {p}" for p in paths)
        raise RuntimeError(
            f"Multiple {side} npz files found in {trial_dir}. Please keep only one or use --trial explicitly:\n{msg}"
        )
    return paths[0]


def parse_trial_pairs(
    trial_args: Sequence[str],
    trial_dirs: Sequence[str],
) -> List[Tuple[Path, Path]]:
    pairs: List[Tuple[Path, Path]] = []

    for d in trial_dirs:
        trial_dir = Path(d)
        if not trial_dir.exists() or not trial_dir.is_dir():
            raise FileNotFoundError(f"Trial directory not found: {trial_dir}")
        left_candidates = sorted(trial_dir.glob("left_adaptive_conv_grid_rawcoord*.npz"))
        right_candidates = sorted(trial_dir.glob("right_adaptive_conv_grid_rawcoord*.npz"))
        left = _pick_unique(left_candidates, "left", trial_dir)
        right = _pick_unique(right_candidates, "right", trial_dir)
        pairs.append((left, right))

    for item in trial_args:
        parts = [s.strip() for s in item.split(",")]
        if len(parts) != 2:
            raise ValueError(
                f'Invalid --trial value "{item}". Expected format: left_npz,right_npz'
            )
        left = Path(parts[0])
        right = Path(parts[1])
        if not left.exists():
            raise FileNotFoundError(f"Left trial file not found: {left}")
        if not right.exists():
            raise FileNotFoundError(f"Right trial file not found: {right}")
        pairs.append((left, right))

    if len(pairs) == 0:
        raise ValueError("Provide input trials using --trial and/or --trial-dir.")
    if len(pairs) < 2:
        raise ValueError("Need at least 2 trials for ASR aggregation.")
    return pairs


def smooth_histogram_2d(hist: np.ndarray, passes: int = 2) -> np.ndarray:
    out = hist.astype(np.float64, copy=True)
    k = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64)
    k /= np.sum(k)
    for _ in range(max(1, int(passes))):
        out = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), axis=0, arr=out)
        out = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), axis=1, arr=out)
    return out


def _gaussian_kernel1d(sigma: float) -> np.ndarray:
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    k /= np.sum(k) + EPS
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
    """
    NaN-aware Gaussian smoothing (same idea as adaptive_kernel_convolution_heatmaps.py):
    smooth numerator and validity mask separately, then normalize.
    """
    if sigma_px <= 0:
        return z.copy()
    k = _gaussian_kernel1d(float(sigma_px))
    valid = np.isfinite(z).astype(np.float64)
    z0 = np.nan_to_num(z, nan=0.0)
    num = _convolve_cols(_convolve_rows(z0, k), k)
    den = _convolve_cols(_convolve_rows(valid, k), k)
    out = num / (den + EPS)
    out[den < 1e-6] = np.nan
    return out


def gaussian_smooth_weighted_nan(
    z: np.ndarray,
    weight: np.ndarray,
    sigma_px: float,
) -> np.ndarray:
    """
    Confidence-weighted NaN-aware Gaussian smoothing.
    Equivalent to smoothing (z*weight) and weight separately, then dividing.
    """
    if sigma_px <= 0:
        return z.copy()
    k = _gaussian_kernel1d(float(sigma_px))

    z = np.asarray(z, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    valid = np.isfinite(z) & np.isfinite(w) & (w > 0)

    zw = np.where(valid, z * w, 0.0)
    ww = np.where(valid, w, 0.0)

    num = _convolve_cols(_convolve_rows(zw, k), k)
    den = _convolve_cols(_convolve_rows(ww, k), k)
    out = num / (den + EPS)
    out[den < 1e-6] = np.nan
    return out


def nanmean_axis0(a: np.ndarray) -> np.ndarray:
    valid = np.isfinite(a)
    count = np.sum(valid, axis=0).astype(np.float64)
    num = np.sum(np.where(valid, a, 0.0), axis=0)
    out = np.where(count > 0, num / (count + EPS), np.nan)
    return out


def nanstd_axis0(a: np.ndarray) -> np.ndarray:
    valid = np.isfinite(a)
    count = np.sum(valid, axis=0).astype(np.float64)
    mean = nanmean_axis0(a)
    diff = np.where(valid, a - mean[None, :, :], 0.0)
    var = np.where(count > 1, np.sum(diff * diff, axis=0) / (count + EPS), np.nan)
    return np.sqrt(var)


def robust_center_from_support(
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    support_grid: np.ndarray,
    density_percentile: float,
    mad_sigma: float,
    bins: int,
    peak_radius: int,
) -> Dict[str, float]:
    x_axis = np.asarray(x_axis, dtype=np.float64)
    y_axis = np.asarray(y_axis, dtype=np.float64)
    s = np.asarray(support_grid, dtype=np.float64)
    xx, yy = np.meshgrid(x_axis, y_axis)

    valid = np.isfinite(s) & (s > 0)
    if np.count_nonzero(valid) < 12:
        return {
            "center_x": float(np.nanmedian(x_axis)),
            "center_y": float(np.nanmedian(y_axis)),
            "naive_x": float(np.nanmedian(x_axis)),
            "naive_y": float(np.nanmedian(y_axis)),
            "n_valid": int(np.count_nonzero(valid)),
        }

    xv = xx[valid]
    yv = yy[valid]
    sv = s[valid]

    naive_x = float(np.median(xv))
    naive_y = float(np.median(yv))

    dperc = float(np.clip(density_percentile, 35.0, 95.0))
    thr = float(np.percentile(sv, dperc))
    core = valid & (s >= thr)
    if np.count_nonzero(core) < max(24, int(0.15 * np.count_nonzero(valid))):
        core = valid

    xc = xx[core]
    yc = yy[core]
    wc = s[core]

    mx = float(np.median(xc))
    my = float(np.median(yc))
    mad_x = float(np.median(np.abs(xc - mx)))
    mad_y = float(np.median(np.abs(yc - my)))
    span_x = float(np.max(xc) - np.min(xc)) if xc.size > 1 else 1.0
    span_y = float(np.max(yc) - np.min(yc)) if yc.size > 1 else 1.0
    sig_x = max(1.4826 * mad_x, 0.01 * span_x, 1e-6)
    sig_y = max(1.4826 * mad_y, 0.01 * span_y, 1e-6)
    keep = (np.abs(xc - mx) <= mad_sigma * sig_x) & (np.abs(yc - my) <= mad_sigma * sig_y)
    if np.count_nonzero(keep) >= 16:
        xc = xc[keep]
        yc = yc[keep]
        wc = wc[keep]

    bins = int(np.clip(bins, 24, 220))
    hist, xedges, yedges = np.histogram2d(xc, yc, bins=(bins, bins), weights=wc)
    hist_s = smooth_histogram_2d(hist, passes=2)
    if np.sum(hist_s) <= EPS:
        cx = float(np.sum(xc * wc) / (np.sum(wc) + EPS))
        cy = float(np.sum(yc * wc) / (np.sum(wc) + EPS))
        return {
            "center_x": cx,
            "center_y": cy,
            "naive_x": naive_x,
            "naive_y": naive_y,
            "n_valid": int(np.count_nonzero(valid)),
        }

    ix, iy = np.unravel_index(int(np.argmax(hist_s)), hist_s.shape)
    xcent = 0.5 * (xedges[:-1] + xedges[1:])
    ycent = 0.5 * (yedges[:-1] + yedges[1:])
    r = max(1, int(peak_radius))
    i0, i1 = max(0, ix - r), min(hist_s.shape[0], ix + r + 1)
    j0, j1 = max(0, iy - r), min(hist_s.shape[1], iy + r + 1)
    patch = hist_s[i0:i1, j0:j1]
    gx, gy = np.meshgrid(xcent[i0:i1], ycent[j0:j1], indexing="ij")
    wsum = float(np.sum(patch))
    if wsum <= EPS:
        cx = float(xcent[ix])
        cy = float(ycent[iy])
    else:
        cx = float(np.sum(gx * patch) / wsum)
        cy = float(np.sum(gy * patch) / wsum)

    return {
        "center_x": cx,
        "center_y": cy,
        "naive_x": naive_x,
        "naive_y": naive_y,
        "n_valid": int(np.count_nonzero(valid)),
    }


def bilinear_resample_regular(
    x_src: np.ndarray,
    y_src: np.ndarray,
    z_src: np.ndarray,
    x_query: np.ndarray,
    y_query: np.ndarray,
) -> np.ndarray:
    x_src = np.asarray(x_src, dtype=np.float64)
    y_src = np.asarray(y_src, dtype=np.float64)
    z_src = np.asarray(z_src, dtype=np.float64)
    xq = np.asarray(x_query, dtype=np.float64)
    yq = np.asarray(y_query, dtype=np.float64)

    out = np.full((yq.size, xq.size), np.nan, dtype=np.float64)
    if x_src.size < 2 or y_src.size < 2:
        return out

    x_in = (xq >= x_src[0]) & (xq <= x_src[-1])
    y_in = (yq >= y_src[0]) & (yq <= y_src[-1])
    if not np.any(x_in) or not np.any(y_in):
        return out

    ix = np.searchsorted(x_src, xq[x_in], side="right") - 1
    iy = np.searchsorted(y_src, yq[y_in], side="right") - 1
    ix = np.clip(ix, 0, x_src.size - 2)
    iy = np.clip(iy, 0, y_src.size - 2)

    x0 = x_src[ix]
    x1 = x_src[ix + 1]
    y0 = y_src[iy]
    y1 = y_src[iy + 1]
    wx = (xq[x_in] - x0) / (x1 - x0 + EPS)
    wy = (yq[y_in] - y0) / (y1 - y0 + EPS)

    z00 = z_src[iy[:, None], ix[None, :]]
    z10 = z_src[iy[:, None], (ix + 1)[None, :]]
    z01 = z_src[(iy + 1)[:, None], ix[None, :]]
    z11 = z_src[(iy + 1)[:, None], (ix + 1)[None, :]]

    w00 = (1.0 - wy)[:, None] * (1.0 - wx)[None, :]
    w10 = (1.0 - wy)[:, None] * wx[None, :]
    w01 = wy[:, None] * (1.0 - wx)[None, :]
    w11 = wy[:, None] * wx[None, :]

    num = np.zeros_like(z00, dtype=np.float64)
    den = np.zeros_like(z00, dtype=np.float64)
    for zz, ww in ((z00, w00), (z10, w10), (z01, w01), (z11, w11)):
        m = np.isfinite(zz)
        num += np.where(m, zz * ww, 0.0)
        den += np.where(m, ww, 0.0)
    zz = np.where(den > EPS, num / (den + EPS), np.nan)
    out[np.ix_(np.flatnonzero(y_in), np.flatnonzero(x_in))] = zz
    return out


def iter_patch_starts(length: int, patch: int, stride: int) -> List[int]:
    if patch >= length:
        return [0]
    starts = list(range(0, length - patch + 1, max(1, stride)))
    tail = length - patch
    if starts[-1] != tail:
        starts.append(tail)
    return starts


def cov_trials(X: np.ndarray) -> np.ndarray:
    # X shape: trials x observations
    T, P = X.shape
    if P < 2:
        return np.eye(T, dtype=np.float64)
    Xc = X - np.mean(X, axis=1, keepdims=True)
    C = (Xc @ Xc.T) / max(1, P - 1)
    C = 0.5 * (C + C.T)
    C += 1e-9 * np.eye(T)
    return C


def patch_dispersion_score(X: np.ndarray) -> float:
    med = np.median(X, axis=0, keepdims=True)
    mad = np.median(np.abs(X - med), axis=0)
    # Normalize by signal range so flat patches (near-zero signal and near-zero
    # dispersion) don't dominate the "clean" reference pool. Without this, flat
    # uninformative patches always appear cleaner than patches with real signal.
    signal_range = float(np.max(X) - np.min(X))
    return float(np.median(mad)) / max(signal_range, 1e-6)


def make_patch_window(patch_size: int) -> np.ndarray:
    if patch_size <= 2:
        return np.ones((patch_size, patch_size), dtype=np.float64)
    w = np.hanning(patch_size)
    W = np.outer(w, w)
    if np.max(W) <= 0:
        W = np.ones_like(W)
    else:
        W = W / np.max(W)
        W = 0.05 + 0.95 * W
    return W


def asr_clean_cube(
    cube: np.ndarray,
    patch_size: int,
    patch_stride: int,
    clean_ref_percentile: float,
    asr_kappa: float,
    asr_shrinkage: float,
    min_valid_cols: int,
) -> Tuple[np.ndarray, Dict[str, float]]:
    # cube shape: trials x H x W
    T, H, W = cube.shape

    # ASR builds a T×T covariance matrix. With fewer than 4 trials the matrix
    # has at most 3 eigenvalues, making the subspace threshold τ meaningless.
    # Return cube unchanged so the caller falls through to robust fusion.
    if T < 4:
        return cube.copy(), {"tau": np.nan, "usable_patches": 0.0, "note": "skipped: T<4"}

    # Adaptive shrinkage: covariance estimates are noisier for small T.
    # Linearly increase regularization as T drops toward 4.
    adaptive_shrinkage = float(np.clip(asr_shrinkage + max(0.0, (10 - T) * 0.04), 0.0, 0.90))

    ph = int(max(5, patch_size))
    pw = ph
    stride = int(max(1, patch_stride))
    min_cols = int(max(T + 2, min_valid_cols))

    ys = iter_patch_starts(H, ph, stride)
    xs = iter_patch_starts(W, pw, stride)
    patch_index = [(y0, y0 + ph, x0, x0 + pw) for y0 in ys for x0 in xs]

    Cs: List[np.ndarray] = []
    scores: List[float] = []
    usable = 0
    for y0, y1, x0, x1 in patch_index:
        X = cube[:, y0:y1, x0:x1].reshape(T, -1)
        valid_cols = np.all(np.isfinite(X), axis=0)
        if int(np.count_nonzero(valid_cols)) < min_cols:
            continue
        Xv = X[:, valid_cols]
        Cs.append(cov_trials(Xv))
        scores.append(patch_dispersion_score(Xv))
        usable += 1

    if usable < 4:
        return cube.copy(), {"tau": np.nan, "usable_patches": float(usable)}

    scores_arr = np.asarray(scores, dtype=np.float64)
    ref_cut = float(np.percentile(scores_arr, np.clip(clean_ref_percentile, 5.0, 90.0)))
    ref_idx = np.flatnonzero(scores_arr <= ref_cut)
    if ref_idx.size < 3:
        ref_idx = np.arange(len(Cs), dtype=np.int64)

    C_ref = np.mean(np.stack([Cs[i] for i in ref_idx], axis=0), axis=0)
    C_ref = 0.5 * (C_ref + C_ref.T)
    shrink = float(np.clip(adaptive_shrinkage, 0.0, 0.95))
    tr = float(np.trace(C_ref)) / max(1, T)
    C_ref = (1.0 - shrink) * C_ref + shrink * tr * np.eye(T)

    eval_ref, evec_ref = np.linalg.eigh(C_ref)
    eval_ref = np.maximum(eval_ref, 1e-9)
    C_ref_sqrt = evec_ref @ np.diag(np.sqrt(eval_ref)) @ evec_ref.T
    C_ref_invsqrt = evec_ref @ np.diag(1.0 / np.sqrt(eval_ref)) @ evec_ref.T

    lam_ref = []
    for i in ref_idx:
        S = C_ref_invsqrt @ Cs[i] @ C_ref_invsqrt
        S = 0.5 * (S + S.T)
        lam = np.linalg.eigvalsh(S)
        lam_ref.extend(lam.tolist())
    lam_ref = np.asarray(lam_ref, dtype=np.float64)
    m = float(np.median(lam_ref))
    mad = float(1.4826 * np.median(np.abs(lam_ref - m)))
    tau = max(1.0, m + float(asr_kappa) * max(mad, 1e-6))

    window = make_patch_window(ph)
    clean_sum = np.zeros_like(cube, dtype=np.float64)
    clean_w = np.zeros_like(cube, dtype=np.float64)

    for y0, y1, x0, x1 in patch_index:
        X = cube[:, y0:y1, x0:x1].reshape(T, -1)
        valid_cols = np.all(np.isfinite(X), axis=0)
        X_clean = X.copy()
        if int(np.count_nonzero(valid_cols)) >= min_cols:
            Xv = X[:, valid_cols]
            Ck = cov_trials(Xv)
            Sk = C_ref_invsqrt @ Ck @ C_ref_invsqrt
            Sk = 0.5 * (Sk + Sk.T)
            lam, U = np.linalg.eigh(Sk)
            lam = np.maximum(lam, 1e-9)
            gamma = np.minimum(1.0, np.sqrt(tau / lam))
            R = C_ref_sqrt @ U @ np.diag(gamma) @ U.T @ C_ref_invsqrt
            Xv_clean = R @ Xv
            X_clean[:, valid_cols] = Xv_clean

        patch_clean = X_clean.reshape(T, ph, pw)
        for t in range(T):
            p = patch_clean[t]
            mfin = np.isfinite(p)
            w = window * mfin.astype(np.float64)
            clean_sum[t, y0:y1, x0:x1] += np.where(mfin, p, 0.0) * window
            clean_w[t, y0:y1, x0:x1] += w

    clean_cube = np.where(clean_w > EPS, clean_sum / (clean_w + EPS), np.nan)
    return clean_cube, {"tau": float(tau), "usable_patches": float(usable)}


def robust_weighted_fuse(
    clean_cube: np.ndarray,
    support_cube: np.ndarray,
    huber_k: float,
    min_valid_trials: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized support-weighted Huber fusion across the trial axis.

    Replaces the original pixel-by-pixel Python loop (O(H*W) iterations) with
    fully-vectorized NumPy operations.  Semantics are identical to the original.
    """
    T, H, W = clean_cube.shape

    valid = np.isfinite(clean_cube) & np.isfinite(support_cube) & (support_cube > 0)
    n_valid = valid.sum(axis=0)  # H×W

    w = np.where(valid, support_cube, 0.0)  # zero weight for invalid entries

    # ------------------------------------------------------------------
    # Vectorized weighted median
    # Sort along the trial axis; push invalid (NaN) entries to the end.
    # ------------------------------------------------------------------
    sort_key = np.where(valid, clean_cube, np.inf)
    sort_idx = np.argsort(sort_key, axis=0)                    # T×H×W
    sv = np.take_along_axis(clean_cube, sort_idx, axis=0)      # sorted values
    sw_s = np.take_along_axis(w, sort_idx, axis=0)             # sorted weights
    cumw = np.cumsum(sw_s, axis=0)                             # T×H×W
    half_w = 0.5 * cumw[-1]                                    # H×W
    # argmax returns first index where cumw >= half_w
    med_idx = np.argmax(cumw >= half_w[None], axis=0)          # H×W
    med = np.take_along_axis(sv, med_idx[None], axis=0)[0]     # H×W
    # Where no valid support weights exist fall back to plain (unweighted) median
    no_support = half_w <= EPS
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med_plain = np.nanmedian(np.where(valid, clean_cube, np.nan), axis=0)
    med = np.where(no_support, med_plain, med)

    # ------------------------------------------------------------------
    # Huber re-weighting
    # ------------------------------------------------------------------
    abs_dev = np.where(valid, np.abs(clean_cube - med[None]), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mad_scale = 1.4826 * np.nanmedian(abs_dev, axis=0)        # H×W
        std_fallback = np.nanstd(np.where(valid, clean_cube, np.nan), axis=0)
    scale = np.where(
        np.isfinite(mad_scale) & (mad_scale > 1e-6),
        mad_scale,
        np.maximum(std_fallback, 1e-6),
    )

    r = np.where(valid, np.abs(clean_cube - med[None]), 0.0) / (
        float(huber_k) * scale[None] + EPS
    )
    rw = np.where(r > 1.0, 1.0 / np.maximum(r, EPS), 1.0)
    rw = np.where(valid, rw, 0.0)

    wt = w * rw                       # T×H×W
    sw = wt.sum(axis=0)               # H×W
    # Fall back to uniform weights where Huber weights collapse to zero
    wt_uni = valid.astype(np.float64)
    sw_uni = wt_uni.sum(axis=0)
    use_uni = sw <= EPS
    wt = np.where(use_uni[None], wt_uni, wt)
    sw = np.where(use_uni, sw_uni, sw)

    v0 = np.where(valid, clean_cube, 0.0)
    mu = (wt * v0).sum(axis=0) / (sw + EPS)
    var = (wt * np.where(valid, (clean_cube - mu[None]) ** 2, 0.0)).sum(axis=0) / (
        sw + EPS
    )

    # ------------------------------------------------------------------
    # Pixels with too few support-valid trials → simple median fallback
    # ------------------------------------------------------------------
    any_finite = np.isfinite(clean_cube).any(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fb_mu = np.nanmedian(clean_cube, axis=0)
        fb_std = np.nanstd(clean_cube, axis=0)

    sufficient = n_valid >= min_valid_trials
    fused = np.where(sufficient, mu, np.where(any_finite, fb_mu, np.nan))
    uncert = np.where(
        sufficient,
        np.sqrt(np.maximum(var, 0.0)),
        np.where(any_finite, fb_std, np.nan),
    )
    fused = np.where(any_finite, fused, np.nan)
    uncert = np.where(any_finite, uncert, np.nan)
    return fused, uncert


def finite_absmax(a: np.ndarray, floor: float = 1.0) -> float:
    v = a[np.isfinite(a)]
    if v.size == 0:
        return floor
    return float(max(np.max(np.abs(v)), floor))


def finite_minmax(a: np.ndarray, floor_span: float = 1.0) -> Tuple[float, float]:
    v = a[np.isfinite(a)]
    if v.size == 0:
        return -0.5 * floor_span, 0.5 * floor_span
    vmin = float(np.min(v))
    vmax = float(np.max(v))
    if vmax - vmin < 1e-9:
        mid = 0.5 * (vmin + vmax)
        half = 0.5 * floor_span
        return mid - half, mid + half
    return vmin, vmax


def save_one_heatmap(
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    z: np.ndarray,
    title: str,
    out_png: Path,
    cmap: str,
    vmin: float,
    vmax: float,
    cbar_label: str = "deg",
    boundary_support: np.ndarray | None = None,
    boundary_threshold: float | None = None,
) -> None:
    xx, yy = np.meshgrid(x_axis, y_axis)
    fig, ax = plt.subplots(figsize=(9.4, 6.2))
    im = ax.pcolormesh(xx, yy, z, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    if boundary_support is not None and boundary_threshold is not None:
        s = np.asarray(boundary_support, dtype=np.float64)
        if np.any(np.isfinite(s)):
            smin = float(np.nanmin(s))
            smax = float(np.nanmax(s))
            thr = float(boundary_threshold)
            if smin <= thr <= smax:
                ax.contour(
                    xx,
                    yy,
                    s,
                    levels=[thr],
                    colors="k",
                    linewidths=1.4,
                    linestyles="-",
                )
    ax.set_title(title)
    ax.set_xlabel("pupil_cx")
    ax.set_ylabel("pupil_cy")
    ax.invert_yaxis()
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(cbar_label)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def save_aggregated_heatmaps(
    eye_name: str,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    yaw_grid: np.ndarray,
    pitch_grid: np.ndarray,
    support_grid: np.ndarray,
    outdir: Path,
    support_boundary_threshold: float,
    method_key: str,
    method_title: str,
) -> Dict[str, str]:
    yaw_abs = finite_absmax(yaw_grid, floor=1.0)
    pitch_abs = finite_absmax(pitch_grid, floor=1.0)
    smin, smax = finite_minmax(support_grid, floor_span=1.0)

    yaw_png = outdir / f"{eye_name}_yaw_{method_key}_aggregated.png"
    pitch_png = outdir / f"{eye_name}_pitch_{method_key}_aggregated.png"
    support_png = outdir / f"{eye_name}_support_{method_key}_aggregated.png"

    save_one_heatmap(
        x_axis,
        y_axis,
        yaw_grid,
        title=f"{eye_name} yaw ({method_title})",
        out_png=yaw_png,
        cmap="RdBu_r",
        vmin=-yaw_abs,
        vmax=yaw_abs,
        cbar_label="deg",
        boundary_support=support_grid,
        boundary_threshold=support_boundary_threshold,
    )
    save_one_heatmap(
        x_axis,
        y_axis,
        pitch_grid,
        title=f"{eye_name} pitch ({method_title})",
        out_png=pitch_png,
        cmap="viridis",
        vmin=-pitch_abs,
        vmax=pitch_abs,
        cbar_label="deg",
        boundary_support=support_grid,
        boundary_threshold=support_boundary_threshold,
    )
    save_one_heatmap(
        x_axis,
        y_axis,
        support_grid,
        title=f"{eye_name} support ({method_title})",
        out_png=support_png,
        cmap="magma",
        vmin=smin,
        vmax=smax,
        cbar_label="support",
        boundary_support=support_grid,
        boundary_threshold=support_boundary_threshold,
    )

    return {
        "yaw_png": str(yaw_png),
        "pitch_png": str(pitch_png),
        "support_png": str(support_png),
    }


def save_lr_smoothed_pair(
    x_left: np.ndarray,
    y_left: np.ndarray,
    z_left: np.ndarray,
    x_right: np.ndarray,
    y_right: np.ndarray,
    z_right: np.ndarray,
    title_left: str,
    title_right: str,
    cmap: str,
    vmin: float,
    vmax: float,
    cbar_label: str,
    out_png: Path,
    support_left: np.ndarray | None = None,
    support_right: np.ndarray | None = None,
    support_boundary_threshold: float | None = None,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6))
    xx_l, yy_l = np.meshgrid(x_left, y_left)
    xx_r, yy_r = np.meshgrid(x_right, y_right)
    im0 = axes[0].pcolormesh(xx_l, yy_l, z_left, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    axes[1].pcolormesh(xx_r, yy_r, z_right, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    if (
        support_left is not None
        and support_right is not None
        and support_boundary_threshold is not None
    ):
        thr = float(support_boundary_threshold)
        sl = np.asarray(support_left, dtype=np.float64)
        sr = np.asarray(support_right, dtype=np.float64)
        if np.any(np.isfinite(sl)):
            slmin, slmax = float(np.nanmin(sl)), float(np.nanmax(sl))
            if slmin <= thr <= slmax:
                axes[0].contour(xx_l, yy_l, sl, levels=[thr], colors="k", linewidths=1.3)
        if np.any(np.isfinite(sr)):
            srmin, srmax = float(np.nanmin(sr)), float(np.nanmax(sr))
            if srmin <= thr <= srmax:
                axes[1].contour(xx_r, yy_r, sr, levels=[thr], colors="k", linewidths=1.3)

    axes[0].set_title(title_left)
    axes[1].set_title(title_right)
    for ax in axes:
        ax.set_xlabel("pupil_cx")
        ax.set_ylabel("pupil_cy")
        ax.invert_yaxis()

    cb = fig.colorbar(im0, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02)
    cb.set_label(cbar_label)
    fig.subplots_adjust(left=0.06, right=0.96, bottom=0.10, top=0.90, wspace=0.24)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def save_lr_smoothed_heatmaps(
    left_npz: Path,
    right_npz: Path,
    outdir: Path,
    support_boundary_threshold: float,
    method_key: str,
    method_title: str,
) -> Dict[str, str]:
    ld = np.load(left_npz)
    rd = np.load(right_npz)

    lx, ly = ld["x_axis"].astype(np.float64), ld["y_axis"].astype(np.float64)
    rx, ry = rd["x_axis"].astype(np.float64), rd["y_axis"].astype(np.float64)
    lyaw, lpitch = ld["yaw_grid"].astype(np.float64), ld["pitch_grid"].astype(np.float64)
    ryaw, rpitch = rd["yaw_grid"].astype(np.float64), rd["pitch_grid"].astype(np.float64)
    lsupport = ld["support_grid"].astype(np.float64)
    rsupport = rd["support_grid"].astype(np.float64)

    yaw_abs = finite_absmax(np.concatenate([
        lyaw[np.isfinite(lyaw)].ravel() if np.any(np.isfinite(lyaw)) else np.array([0.0]),
        ryaw[np.isfinite(ryaw)].ravel() if np.any(np.isfinite(ryaw)) else np.array([0.0]),
    ]), floor=1.0)
    pitch_abs = finite_absmax(np.concatenate([
        lpitch[np.isfinite(lpitch)].ravel() if np.any(np.isfinite(lpitch)) else np.array([0.0]),
        rpitch[np.isfinite(rpitch)].ravel() if np.any(np.isfinite(rpitch)) else np.array([0.0]),
    ]), floor=1.0)

    yaw_png = outdir / f"lr_yaw_{method_key}_aggregated_smoothed.png"
    pitch_png = outdir / f"lr_pitch_{method_key}_aggregated_smoothed.png"

    save_lr_smoothed_pair(
        lx, ly, lyaw,
        rx, ry, ryaw,
        title_left=f"left yaw ({method_title} + smoothed)",
        title_right=f"right yaw ({method_title} + smoothed)",
        cmap="RdBu_r",
        vmin=-yaw_abs,
        vmax=yaw_abs,
        cbar_label="deg",
        out_png=yaw_png,
        support_left=lsupport,
        support_right=rsupport,
        support_boundary_threshold=support_boundary_threshold,
    )
    save_lr_smoothed_pair(
        lx, ly, lpitch,
        rx, ry, rpitch,
        title_left=f"left pitch ({method_title} + smoothed)",
        title_right=f"right pitch ({method_title} + smoothed)",
        cmap="viridis",
        vmin=-pitch_abs,
        vmax=pitch_abs,
        cbar_label="deg",
        out_png=pitch_png,
        support_left=lsupport,
        support_right=rsupport,
        support_boundary_threshold=support_boundary_threshold,
    )

    return {
        "yaw_lr_png": str(yaw_png),
        "pitch_lr_png": str(pitch_png),
    }


def save_center_visualizations(
    eye_name: str,
    trials: Sequence[Dict[str, np.ndarray]],
    npz_paths: Sequence[Path],
    centers: Sequence[Dict[str, float]],
    outdir: Path,
) -> Dict[str, str]:
    n = len(trials)
    if n == 0:
        return {}

    supports = []
    for tr in trials:
        supports.append(tr["support_raw"] if "support_raw" in tr else tr["support"])
    svals = [s[np.isfinite(s)] for s in supports if np.any(np.isfinite(s))]
    if len(svals) > 0 and sum(v.size for v in svals) > 0:
        all_s = np.concatenate(svals)
        smin, smax = float(np.min(all_s)), float(np.max(all_s))
        if not np.isfinite(smin) or not np.isfinite(smax) or smax - smin < 1e-9:
            smin, smax = 0.0, 1.0
    else:
        smin, smax = 0.0, 1.0

    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.4 * rows), squeeze=False)
    axes_flat = axes.ravel()
    im = None
    for i, (tr, npz_p, c) in enumerate(zip(trials, npz_paths, centers)):
        ax = axes_flat[i]
        support = tr["support_raw"] if "support_raw" in tr else tr["support"]
        xx, yy = np.meshgrid(tr["x_axis"], tr["y_axis"])
        im = ax.pcolormesh(xx, yy, support, shading="auto", cmap="magma", vmin=smin, vmax=smax)
        ax.plot(c["naive_x"], c["naive_y"], marker="x", color="orange", markersize=10, mew=2.0, label="naive")
        ax.plot(c["center_x"], c["center_y"], marker="+", color="red", markersize=13, mew=2.4, label="robust")
        ax.set_title(f"T{i+1}: {npz_p.stem}", fontsize=9)
        ax.set_xlabel("pupil_cx")
        ax.set_ylabel("pupil_cy")
        ax.invert_yaxis()
        ax.grid(alpha=0.18)
        ax.legend(loc="best", fontsize=8)

    for j in range(n, rows * cols):
        axes_flat[j].axis("off")

    if im is not None:
        fig.colorbar(im, ax=axes_flat[:n], fraction=0.025, pad=0.02, label="support")
    fig.suptitle(f"{eye_name} center detection from support map (per trial)", fontsize=12)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.07, top=0.90, wspace=0.26, hspace=0.30)
    panel_png = outdir / f"{eye_name}_center_detection_trials.png"
    fig.savefig(panel_png, dpi=220)
    plt.close(fig)

    robust_x = np.array([c["center_x"] for c in centers], dtype=np.float64)
    robust_y = np.array([c["center_y"] for c in centers], dtype=np.float64)
    naive_x = np.array([c["naive_x"] for c in centers], dtype=np.float64)
    naive_y = np.array([c["naive_y"] for c in centers], dtype=np.float64)
    ref_x = float(np.median(robust_x))
    ref_y = float(np.median(robust_y))

    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    ax.scatter(naive_x, naive_y, marker="x", color="orange", s=90, linewidths=2.0, label="naive centers")
    ax.scatter(robust_x, robust_y, marker="o", color="tab:blue", s=60, label="robust centers")
    ax.scatter([ref_x], [ref_y], marker="+", color="red", s=180, linewidths=2.8, label="reference center")
    for i in range(n):
        ax.annotate(f"T{i+1}", (robust_x[i], robust_y[i]), xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.plot([robust_x[i], ref_x], [robust_y[i], ref_y], "r--", linewidth=1.0, alpha=0.5)
    ax.set_title(f"{eye_name} trial centers and alignment target")
    ax.set_xlabel("pupil_cx")
    ax.set_ylabel("pupil_cy")
    ax.invert_yaxis()
    ax.grid(alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()
    scatter_png = outdir / f"{eye_name}_center_detection_summary.png"
    fig.savefig(scatter_png, dpi=220)
    plt.close(fig)

    return {
        "trial_panel_png": str(panel_png),
        "center_summary_png": str(scatter_png),
    }


def load_trial_npz(npz_path: Path, use_raw_grids: bool) -> Dict[str, np.ndarray]:
    d = np.load(npz_path)
    yaw_key = "yaw_grid_raw" if use_raw_grids else "yaw_grid"
    pitch_key = "pitch_grid_raw" if use_raw_grids else "pitch_grid"
    support_key = "support_grid_raw" if use_raw_grids else "support_grid"
    if yaw_key not in d or pitch_key not in d or support_key not in d:
        raise KeyError(f"Missing required keys in {npz_path}: {yaw_key}, {pitch_key}, {support_key}")
    out = {
        "x_axis": d["x_axis"].astype(np.float64),
        "y_axis": d["y_axis"].astype(np.float64),
        "yaw": d[yaw_key].astype(np.float64),
        "pitch": d[pitch_key].astype(np.float64),
        "support": d[support_key].astype(np.float64),
    }
    if "support_grid_raw" in d:
        out["support_raw"] = d["support_grid_raw"].astype(np.float64)
    return out


def build_common_grid(
    trials: List[Dict[str, np.ndarray]],
    centers_x: np.ndarray,
    centers_y: np.ndarray,
    output_grid_n: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c_ref_x = float(np.median(centers_x))
    c_ref_y = float(np.median(centers_y))
    dx = centers_x - c_ref_x
    dy = centers_y - c_ref_y

    xmins = []
    xmaxs = []
    ymins = []
    ymaxs = []
    nx_candidates = []
    ny_candidates = []
    for t, tr in enumerate(trials):
        x_shift = tr["x_axis"] - dx[t]
        y_shift = tr["y_axis"] - dy[t]
        xmins.append(float(np.min(x_shift)))
        xmaxs.append(float(np.max(x_shift)))
        ymins.append(float(np.min(y_shift)))
        ymaxs.append(float(np.max(y_shift)))
        nx_candidates.append(int(x_shift.size))
        ny_candidates.append(int(y_shift.size))

    xmin = max(xmins)
    xmax = min(xmaxs)
    ymin = max(ymins)
    ymax = min(ymaxs)
    if not (xmin < xmax and ymin < ymax):
        raise RuntimeError("Aligned trial overlap is empty. Check trial quality / centers.")

    if output_grid_n > 0:
        nx = int(output_grid_n)
        ny = int(output_grid_n)
    else:
        nx = int(min(nx_candidates))
        ny = int(min(ny_candidates))
    x_out = np.linspace(xmin, xmax, nx)
    y_out = np.linspace(ymin, ymax, ny)
    return x_out, y_out, dx, dy


def align_trials_to_common_grid(
    trials: List[Dict[str, np.ndarray]],
    x_out: np.ndarray,
    y_out: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    T = len(trials)
    H = y_out.size
    W = x_out.size
    yaw_cube = np.full((T, H, W), np.nan, dtype=np.float64)
    pitch_cube = np.full((T, H, W), np.nan, dtype=np.float64)
    support_cube = np.full((T, H, W), np.nan, dtype=np.float64)

    for t, tr in enumerate(trials):
        x_query = x_out + dx[t]
        y_query = y_out + dy[t]
        yaw_cube[t] = bilinear_resample_regular(tr["x_axis"], tr["y_axis"], tr["yaw"], x_query, y_query)
        pitch_cube[t] = bilinear_resample_regular(tr["x_axis"], tr["y_axis"], tr["pitch"], x_query, y_query)
        support_cube[t] = bilinear_resample_regular(tr["x_axis"], tr["y_axis"], tr["support"], x_query, y_query)

    return yaw_cube, pitch_cube, support_cube


def refine_shifts_phase_correlation(
    yaw_cube: np.ndarray,
    x_out: np.ndarray,
    y_out: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate residual per-trial coordinate shifts via phase correlation.

    Uses the trial-median yaw field as reference.  Each trial's shift relative
    to that reference is returned as (delta_dx, delta_dy) in coordinate units
    (same units as x_out/y_out).

    The caller should subtract these from the existing dx/dy arrays and
    re-run align_trials_to_common_grid to remove the residual misalignment.
    """
    T, H, W = yaw_cube.shape
    if T < 2 or H < 8 or W < 8:
        return np.zeros(T, dtype=np.float64), np.zeros(T, dtype=np.float64)

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref = np.nanmedian(yaw_cube, axis=0)  # H×W

    ref_f = np.nan_to_num(ref, nan=0.0)
    # Apodize with a 2-D Hanning window to suppress spectral leakage at edges
    win = np.outer(np.hanning(H), np.hanning(W))
    ref_w = ref_f * win
    F_ref = np.fft.fft2(ref_w)

    x_spacing = float(x_out[1] - x_out[0]) if x_out.size > 1 else 1.0
    y_spacing = float(y_out[1] - y_out[0]) if y_out.size > 1 else 1.0
    # Search radius: ±10 % of grid size to avoid wrapping artefacts
    max_sy = max(1, H // 10)
    max_sx = max(1, W // 10)

    delta_dx = np.zeros(T, dtype=np.float64)
    delta_dy = np.zeros(T, dtype=np.float64)

    for t in range(T):
        mov_f = np.nan_to_num(yaw_cube[t], nan=0.0) * win
        F_mov = np.fft.fft2(mov_f)
        R = F_ref * np.conj(F_mov)
        denom = np.abs(R)
        R_norm = R / (denom + EPS)
        r = np.real(np.fft.ifft2(R_norm))
        r = np.fft.fftshift(r)

        # Restrict search to ±max_shift to avoid wrap-around peaks
        cy, cx = H // 2, W // 2
        r_crop = r[cy - max_sy: cy + max_sy + 1, cx - max_sx: cx + max_sx + 1]
        peak = np.unravel_index(np.argmax(r_crop), r_crop.shape)
        dy_px = peak[0] - max_sy   # positive → trial is shifted down relative to ref
        dx_px = peak[1] - max_sx

        # Convert pixel offset → coordinate offset.
        # Phase correlation gives the shift of mov relative to ref, so to
        # correct we subtract this from the existing dx/dy:
        #   x_query_corrected = x_out + (dx[t] - delta_dx[t])
        delta_dy[t] = dy_px * y_spacing
        delta_dx[t] = dx_px * x_spacing

    return delta_dx, delta_dy


def process_eye(
    eye_name: str,
    npz_paths: Sequence[Path],
    args: argparse.Namespace,
    outdir: Path,
) -> Dict[str, object]:
    trials = [load_trial_npz(p, args.use_raw_grids) for p in npz_paths]

    centers = []
    for tr in trials:
        support_for_center = tr["support_raw"] if "support_raw" in tr else tr["support"]
        centers.append(
            robust_center_from_support(
                tr["x_axis"],
                tr["y_axis"],
                support_for_center,
                density_percentile=args.center_density_percentile,
                mad_sigma=args.center_mad_sigma,
                bins=args.center_bins,
                peak_radius=args.center_peak_radius,
            )
        )

    centers_x = np.array([c["center_x"] for c in centers], dtype=np.float64)
    centers_y = np.array([c["center_y"] for c in centers], dtype=np.float64)
    center_viz = save_center_visualizations(
        eye_name=eye_name,
        trials=trials,
        npz_paths=npz_paths,
        centers=centers,
        outdir=outdir,
    )
    x_out, y_out, dx, dy = build_common_grid(trials, centers_x, centers_y, args.output_grid_n)

    yaw_cube, pitch_cube, support_cube = align_trials_to_common_grid(trials, x_out, y_out, dx, dy)

    if getattr(args, "refine_alignment", False):
        delta_dx, delta_dy = refine_shifts_phase_correlation(yaw_cube, x_out, y_out)
        max_shift = float(np.max(np.abs(delta_dx)) + np.max(np.abs(delta_dy)))
        if max_shift > 0.0:
            dx_refined = dx - delta_dx
            dy_refined = dy - delta_dy
            yaw_cube, pitch_cube, support_cube = align_trials_to_common_grid(
                trials, x_out, y_out, dx_refined, dy_refined
            )
            dx, dy = dx_refined, dy_refined

    method_key = str(args.aggregate_method).lower()
    method_title = "ASR aggregated" if method_key == "asr" else "mean aggregated"

    if method_key == "asr":
        yaw_clean, yaw_asr_info = asr_clean_cube(
            yaw_cube,
            patch_size=args.patch_size,
            patch_stride=args.patch_stride,
            clean_ref_percentile=args.clean_ref_percentile,
            asr_kappa=args.asr_kappa,
            asr_shrinkage=args.asr_shrinkage,
            min_valid_cols=args.min_valid_cols,
        )
        pitch_clean, pitch_asr_info = asr_clean_cube(
            pitch_cube,
            patch_size=args.patch_size,
            patch_stride=args.patch_stride,
            clean_ref_percentile=args.clean_ref_percentile,
            asr_kappa=args.asr_kappa,
            asr_shrinkage=args.asr_shrinkage,
            min_valid_cols=args.min_valid_cols,
        )

        yaw_fused, yaw_uncert = robust_weighted_fuse(
            yaw_clean, support_cube, huber_k=args.huber_k, min_valid_trials=args.min_valid_trials
        )
        pitch_fused, pitch_uncert = robust_weighted_fuse(
            pitch_clean, support_cube, huber_k=args.huber_k, min_valid_trials=args.min_valid_trials
        )
    else:
        yaw_clean = yaw_cube
        pitch_clean = pitch_cube
        yaw_fused = nanmean_axis0(yaw_cube)
        pitch_fused = nanmean_axis0(pitch_cube)
        yaw_uncert = nanstd_axis0(yaw_cube)
        pitch_uncert = nanstd_axis0(pitch_cube)
        yaw_asr_info = {"method": "mean", "tau": np.nan, "usable_patches": float("nan")}
        pitch_asr_info = {"method": "mean", "tau": np.nan, "usable_patches": float("nan")}

    support_fused = nanmean_axis0(support_cube)

    # Post-smoothing: confidence-weighted NaN-aware Gaussian smoothing.
    # This reduces sharp seams caused by changing trial composition near validity boundaries.
    yaw_fused_raw = yaw_fused.copy()
    pitch_fused_raw = pitch_fused.copy()
    support_fused_raw = support_fused.copy()
    valid_trial_count = np.sum(np.isfinite(support_cube) & (support_cube > 0), axis=0).astype(np.float64)
    valid_ratio = valid_trial_count / max(1.0, float(support_cube.shape[0]))
    conf = np.nan_to_num(support_fused_raw, nan=0.0, posinf=0.0, neginf=0.0) * valid_ratio
    conf = np.maximum(conf, 0.0)

    yaw_s = yaw_fused.copy()
    pitch_s = pitch_fused.copy()
    for _ in range(int(max(1, args.post_iters))):
        yaw_s = gaussian_smooth_weighted_nan(yaw_s, conf, args.post_sigma)
        pitch_s = gaussian_smooth_weighted_nan(pitch_s, conf, args.post_sigma)
    yaw_fused = yaw_s
    pitch_fused = pitch_s
    support_fused = gaussian_smooth_weighted_nan(support_fused, np.maximum(conf, EPS), args.post_sigma)
    yaw_uncert = gaussian_smooth_nan(yaw_uncert, args.post_sigma)
    pitch_uncert = gaussian_smooth_nan(pitch_uncert, args.post_sigma)

    # Effective boundary from support threshold.
    support_thr = float(args.support_boundary_threshold)
    effective_mask = np.isfinite(support_fused) & (support_fused >= support_thr)
    if not bool(args.disable_support_threshold_mask):
        yaw_fused = np.where(effective_mask, yaw_fused, np.nan)
        pitch_fused = np.where(effective_mask, pitch_fused, np.nan)
        yaw_uncert = np.where(effective_mask, yaw_uncert, np.nan)
        pitch_uncert = np.where(effective_mask, pitch_uncert, np.nan)

    out_npz = outdir / f"{eye_name}_{method_key}_aggregated_grid.npz"
    np.savez(
        out_npz,
        x_axis=x_out.astype(np.float32),
        y_axis=y_out.astype(np.float32),
        yaw_grid=yaw_fused.astype(np.float32),
        pitch_grid=pitch_fused.astype(np.float32),
        support_grid=support_fused.astype(np.float32),
        yaw_uncertainty=yaw_uncert.astype(np.float32),
        pitch_uncertainty=pitch_uncert.astype(np.float32),
        yaw_grid_pre_smooth=yaw_fused_raw.astype(np.float32),
        pitch_grid_pre_smooth=pitch_fused_raw.astype(np.float32),
        support_grid_pre_smooth=support_fused_raw.astype(np.float32),
        yaw_grid_asr_raw=yaw_fused_raw.astype(np.float32),
        pitch_grid_asr_raw=pitch_fused_raw.astype(np.float32),
        support_grid_asr_raw=support_fused_raw.astype(np.float32),
        valid_trial_count=valid_trial_count.astype(np.float32),
        effective_mask=effective_mask.astype(np.uint8),
        support_boundary_threshold=np.float32(support_thr),
        center_x_trials=centers_x.astype(np.float32),
        center_y_trials=centers_y.astype(np.float32),
        center_x_ref=np.float32(np.median(centers_x)),
        center_y_ref=np.float32(np.median(centers_y)),
        shift_dx=(dx.astype(np.float32)),
        shift_dy=(dy.astype(np.float32)),
    )
    heatmaps = save_aggregated_heatmaps(
        eye_name=eye_name,
        x_axis=x_out,
        y_axis=y_out,
        yaw_grid=yaw_fused,
        pitch_grid=pitch_fused,
        support_grid=support_fused,
        outdir=outdir,
        support_boundary_threshold=support_thr,
        method_key=method_key,
        method_title=method_title,
    )

    meta = {
        "eye": eye_name,
        "aggregate_method": method_key,
        "n_trials": len(npz_paths),
        "npz_output": str(out_npz),
        "heatmaps": heatmaps,
        "center_visualizations": center_viz,
        "post_sigma": float(args.post_sigma),
        "post_iters": int(args.post_iters),
        "support_boundary_threshold": support_thr,
        "support_threshold_mask_applied": not bool(args.disable_support_threshold_mask),
        "center_trials": centers,
        "center_ref_x": float(np.median(centers_x)),
        "center_ref_y": float(np.median(centers_y)),
        "yaw_asr": yaw_asr_info,
        "pitch_asr": pitch_asr_info,
        "grid_shape": [int(y_out.size), int(x_out.size)],
    }
    return meta


def main() -> None:
    args = parse_args()
    trial_pairs = parse_trial_pairs(args.trial, args.trial_dir)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    left_paths = [p[0] for p in trial_pairs]
    right_paths = [p[1] for p in trial_pairs]

    left_meta = process_eye("left", left_paths, args, outdir)
    right_meta = process_eye("right", right_paths, args, outdir)
    method_key = str(args.aggregate_method).lower()
    method_title = "ASR aggregated" if method_key == "asr" else "mean aggregated"
    lr_heatmaps = save_lr_smoothed_heatmaps(
        left_npz=Path(left_meta["npz_output"]),
        right_npz=Path(right_meta["npz_output"]),
        outdir=outdir,
        support_boundary_threshold=float(args.support_boundary_threshold),
        method_key=method_key,
        method_title=method_title,
    )

    summary = {
        "use_raw_grids": bool(args.use_raw_grids),
        "aggregate_method": method_key,
        "n_trials": len(trial_pairs),
        "trial_pairs": [
            {"left": str(lp), "right": str(rp)}
            for lp, rp in trial_pairs
        ],
        "params": {
            "center_density_percentile": args.center_density_percentile,
            "center_mad_sigma": args.center_mad_sigma,
            "center_bins": args.center_bins,
            "center_peak_radius": args.center_peak_radius,
            "aggregate_method": method_key,
            "patch_size": args.patch_size,
            "patch_stride": args.patch_stride,
            "clean_ref_percentile": args.clean_ref_percentile,
            "asr_kappa": args.asr_kappa,
            "asr_shrinkage": args.asr_shrinkage,
            "huber_k": args.huber_k,
            "post_sigma": args.post_sigma,
            "post_iters": args.post_iters,
            "support_boundary_threshold": args.support_boundary_threshold,
            "support_threshold_mask_applied": not bool(args.disable_support_threshold_mask),
            "min_valid_trials": args.min_valid_trials,
            "min_valid_cols": args.min_valid_cols,
            "output_grid_n": args.output_grid_n,
        },
        "lr_smoothed_heatmaps": lr_heatmaps,
        "left": left_meta,
        "right": right_meta,
    }

    summary_path = outdir / "asr_aggregation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Saved:")
    print(" ", left_meta["npz_output"])
    print(" ", right_meta["npz_output"])
    print(" ", lr_heatmaps["yaw_lr_png"])
    print(" ", lr_heatmaps["pitch_lr_png"])
    print(" ", summary_path)


if __name__ == "__main__":
    main()

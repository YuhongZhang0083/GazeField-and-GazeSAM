#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pair red-square ground truth (scan_interface CSV) with MPS gaze mapped to screen pixels,
then build an error map (spatial heatmap of |error| and optional vector bias).

Inputs
------
1) Gaze on screen: e.g. output of map_gaze_to_screen_per_frame.py with columns including
   tracking_timestamp_us, screen_x, screen_y, valid (and optionally frame_index).

2) Square path: eye_tracking_interface/scan_interface.py output square_scan_frames.csv:
   frame_idx, timestamp, square_left, square_top, square_right, square_bottom,
   window_width, window_height.

Target center per row: ((left+right)/2, (top+bottom)/2) in the same pixel convention as
screen_x/screen_y (Qt window top-left origin).

Sampling rate: scan CSV is ~one row per UI frame (e.g. 60 Hz); MPS gaze is usually much
denser. **Default pairing** maps the full gaze segment (after skip) onto **every** square
row using uniform progress (``np.linspace`` indices), so the S-shaped path is covered.
Use ``--pair-one-to-one`` only when gaze and square rows are already 1:1.

Alignment (important)
---------------------
- `index`: after optional skips, either **progress-resample** gaze onto each square row
  (default) or **--pair-one-to-one** first-N rows; trim with --skip-gaze-head /
  --skip-square-head.

- `asof`: nearest-neighbor in time; requires comparable timestamps on both sides.
  Gaze uses tracking_timestamp_us. Square needs column ts_us (microseconds, same clock
  domain as gaze) OR wall-clock timestamp parsed if you pass --square-ts-from-wall
  and --gaze-anchor-us + --square-anchor-iso for a one-time sync (experimental).

- `frame_index`: merge on gaze.frame_index == square column vrs_frame_index (you must
  add vrs_frame_index to the square CSV or export it from a custom pipeline).

- `auto`: pick a row shift so gaze lines up with ``square_scan_frames.csv``. Styles
  (``--auto-align-style``):

  - **hybrid** (default): same idea as ``new_vrs_export.py`` — median gaze sample
    interval as ``frame_interval``, square wall-clock span as **duration**; if the
    gaze series is longer than ``duration / interval``, estimate preroll as
    ``offset_frames ≈ n_gaze − duration/interval`` (then optionally
    ``--export-phase-offset-s`` / ``--export-calibration-start-frame``). Refine by
    minimizing MSE in a window around that seed (usually **non-negative** shift only).

  - **duration**: use the export-style offset only (no MSE search).

  - **mse**: full signed shift search (can trim square head); may be unstable if the
    trajectory is ambiguous.

  Legacy: ``--auto-time-hint`` still biases the **mse**-style search center when
  ``--auto-align-style mse``.

Outputs
-------
- paired_samples.csv: target vs gaze, residuals, error magnitude
- error_mag_mean_heatmap.png: mean |error| per screen bin
- error_mag_count_heatmap.png: sample count per bin (coverage)
- optional scatter / histogram plots

Example (WSL / bash)
--------------------
From repo root (paths under /mnt/<drive>/... for Windows disks):

  cd "/mnt/d/internship/Project Aria"

  python3 gaze_target_error_heatmap.py \
    --gaze-csv gaze_screen_per_frame.csv \
    --square-csv eye_tracking_interface/eye_tracking_interface/records/P01/20260406_160217/square_scan_frames.csv \
    --outdir error_maps/run1 \
    --merge auto

  # screen-width/screen-height auto-read from square CSV window_width/window_height
  # (logical px from scan_interface, e.g. 1707x960 at 150% scaling on 2560x1440 monitor)
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Heatmap of gaze vs red-square target error on screen (paired CSVs)."
    )
    p.add_argument("--gaze-csv", required=True, help="CSV with screen_x, screen_y, tracking_timestamp_us.")
    p.add_argument("--square-csv", required=True, help="scan_interface square_scan_frames.csv")
    p.add_argument(
        "--screen-width",
        type=float,
        default=0.0,
        help=(
            "Screen / window width in px (same coordinate system as scan_interface CSV). "
            "Default 0 = auto-read from square CSV window_width column."
        ),
    )
    p.add_argument(
        "--screen-height",
        type=float,
        default=0.0,
        help="Screen / window height in px. Default 0 = auto-read from square CSV window_height.",
    )
    p.add_argument("--outdir", required=True, help="Output directory for PNG + paired CSV.")
    p.add_argument(
        "--merge",
        choices=("index", "asof", "frame_index", "auto"),
        default="index",
        help="How to pair gaze rows with square rows (see module docstring).",
    )
    p.add_argument("--skip-gaze-head", type=int, default=0, help="Drop first K gaze rows after sort (ignored for --merge auto).")
    p.add_argument("--skip-square-head", type=int, default=0, help="Drop first K square rows after sort (ignored for --merge auto).")
    p.add_argument(
        "--auto-max-shift",
        type=int,
        default=8000,
        help="auto: max |signed row shift| to search (positive = skip gaze head).",
    )
    p.add_argument(
        "--auto-min-overlap",
        type=int,
        default=150,
        help="auto: minimum overlapping rows (after finite+valid mask) to score a shift.",
    )
    p.add_argument(
        "--auto-coarse-step",
        type=int,
        default=25,
        help="auto: coarse search step in rows, then refine ±radius with step 1.",
    )
    p.add_argument(
        "--auto-refine-radius",
        type=int,
        default=80,
        help="auto: refine around best coarse shift within ±this many rows.",
    )
    p.add_argument(
        "--auto-align-style",
        choices=("hybrid", "duration", "mse"),
        default="hybrid",
        help=(
            "auto: hybrid = new_vrs_export-style duration offset + local MSE refine; "
            "duration = offset only; mse = global signed shift search."
        ),
    )
    p.add_argument(
        "--auto-seed-window",
        type=int,
        default=500,
        help="hybrid: search MSE within ±this many rows around the export-style seed.",
    )
    p.add_argument(
        "--export-phase-offset-s",
        type=float,
        default=None,
        help="auto hybrid/duration: same as new_vrs_export PHASE_OFFSET_S (seconds → row offset via dt).",
    )
    p.add_argument(
        "--export-calibration-start-frame",
        type=int,
        default=None,
        help="auto hybrid/duration: same as new_vrs_export CALIBRATION_START_FRAME (skip this many gaze rows).",
    )
    p.add_argument(
        "--auto-time-hint",
        action="store_true",
        help="auto mse only: extra center bias from wall vs gaze duration (legacy).",
    )
    p.add_argument("--max-pairs", type=int, default=None, help="Cap number of pairs (after merge).")
    p.add_argument(
        "--pair-one-to-one",
        action="store_true",
        help=(
            "index/auto: pair first N gaze rows with first N square rows (legacy). "
            "Default instead resamples gaze along time to match each square row (fixes S-scan heatmap)."
        ),
    )
    p.add_argument(
        "--tolerance-us",
        type=float,
        default=50_000.0,
        help="merge_asof tolerance (microseconds) when --merge asof.",
    )
    p.add_argument(
        "--bins-x",
        type=int,
        default=64,
        help="Histogram bins along screen X for heatmap.",
    )
    p.add_argument(
        "--bins-y",
        type=int,
        default=36,
        help="Histogram bins along screen Y.",
    )
    p.add_argument(
        "--min-bin-count",
        type=int,
        default=3,
        help="Mask heatmap cells with fewer samples than this (show as NaN).",
    )
    p.add_argument(
        "--square-ts-from-wall",
        action="store_true",
        help="For asof: build square ts_us from timestamp column via pd.to_datetime (UTC naive local).",
    )
    p.add_argument(
        "--gaze-anchor-us",
        type=float,
        default=None,
        help="With --square-ts-from-wall: subtract this from gaze tracking_timestamp_us before asof.",
    )
    p.add_argument(
        "--square-anchor-iso",
        type=str,
        default=None,
        help="With --square-ts-from-wall: this square row timestamp (exact string) defines t=0 for wall clock.",
    )
    return p.parse_args()


def _load_square(df: Path) -> pd.DataFrame:
    s = pd.read_csv(df)
    need = {"square_left", "square_top", "square_right", "square_bottom"}
    miss = need - set(s.columns)
    if miss:
        raise ValueError(f"square CSV missing columns {sorted(miss)}")
    s = s.copy()
    s["target_cx"] = (s["square_left"].astype(np.float64) + s["square_right"].astype(np.float64)) * 0.5
    s["target_cy"] = (s["square_top"].astype(np.float64) + s["square_bottom"].astype(np.float64)) * 0.5
    return s


def _load_gaze(path: Path) -> pd.DataFrame:
    g = pd.read_csv(path)
    req = {"tracking_timestamp_us", "screen_x", "screen_y"}
    miss = req - set(g.columns)
    if miss:
        raise ValueError(f"gaze CSV missing columns {sorted(miss)}")
    return g


def _infer_date_from_square_path(path: Path) -> datetime.date:
    """Same idea as new_vrs_export.infer_date_from_filename (for time-only scan timestamps)."""
    base = path.stem
    m = re.search(r"(\d{4})[-_](\d{1,2})[-_](\d{1,2})", base)
    if m:
        return datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    parent = path.parent.name
    m2 = re.search(r"(\d{4})(\d{2})(\d{2})[_-]", parent)
    if m2:
        return datetime.date(int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
    return datetime.date.today()


def _parse_wall_times_epoch_s(times: pd.Series, assumed_date: datetime.date) -> np.ndarray:
    """Like new_vrs_export.parse_phase_times_to_epoch_seconds for scan_interface timestamp column."""
    parsed = []
    for t in times:
        t_str = str(t).strip()
        has_date = re.search(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", t_str)
        if has_date:
            dt = pd.to_datetime(t_str)
        elif ":" in t_str:
            dt = pd.to_datetime(f"{assumed_date.isoformat()} {t_str}")
        else:
            dt = pd.to_datetime(t_str)
        parsed.append(dt)
    dt_series = pd.to_datetime(parsed).tz_localize(None)
    epoch_base = pd.Timestamp("1970-01-01")
    sec = (dt_series - epoch_base) / pd.Timedelta("1s")
    return sec.astype(np.float64).to_numpy()


def export_style_gaze_skip_rows(
    g_ts_us: np.ndarray,
    square_timestamps: pd.Series,
    square_path: Path,
    phase_offset_s: float | None,
    calibration_start_frame: int | None,
) -> tuple[int, dict]:
    """
    Mirrors new_vrs_export.align_phase_to_timestamps offset logic (VRS longer than phase).

    Uses median gaze sample spacing as frame_interval (seconds); square wall-clock span
    as phase duration. If n_gaze rows exceed duration/interval, assume preroll at the
    head of the gaze stream and return skip count (non-negative).
    """
    n_g = int(len(g_ts_us))
    meta: dict = {"n_gaze": n_g}
    if n_g < 2:
        meta["reason"] = "too_few_gaze"
        return 0, meta

    dt_us = float(np.median(np.diff(g_ts_us.astype(np.float64))))
    if not np.isfinite(dt_us) or dt_us <= 0:
        dt_us = 33_000.0
    dt_s = dt_us / 1e6
    meta["dt_gaze_s"] = dt_s

    try:
        assumed = _infer_date_from_square_path(square_path)
        sq_epoch = _parse_wall_times_epoch_s(square_timestamps, assumed)
    except Exception as exc:
        meta["reason"] = f"parse_square_ts_failed:{exc}"
        return 0, meta

    if len(sq_epoch) < 2 or not np.all(np.isfinite(sq_epoch)):
        meta["reason"] = "square_ts_invalid"
        return 0, meta

    square_duration_s = float(sq_epoch[-1] - sq_epoch[0])
    meta["square_duration_s"] = square_duration_s
    meta["effective_rows_from_duration"] = float(square_duration_s / dt_s) if dt_s > 0 else 0.0

    final_offset_s = 0.0
    offset_frames = 0
    if phase_offset_s is not None:
        final_offset_s = float(phase_offset_s)
        offset_frames = int(round(final_offset_s / dt_s)) if dt_s > 0 else 0
        meta["mode"] = "phase_offset_s"
    elif calibration_start_frame is not None:
        offset_frames = int(calibration_start_frame)
        if 0 < offset_frames < n_g:
            final_offset_s = float((g_ts_us[offset_frames] - g_ts_us[0]) / 1e6)
        meta["mode"] = "calibration_start_frame"
    else:
        effective_phase_frames = square_duration_s / dt_s if dt_s > 0 else 0.0
        if n_g > effective_phase_frames:
            offset_frames = int(round(n_g - effective_phase_frames))
            final_offset_s = offset_frames * dt_s
            meta["mode"] = "auto_tail_align"
            meta["auto_offset_s"] = final_offset_s
        else:
            meta["mode"] = "no_preroll_estimated"
        meta["effective_phase_frames"] = float(effective_phase_frames)

    offset_frames = int(np.clip(offset_frames, 0, max(0, n_g - 1)))
    meta["skip_gaze_head"] = offset_frames
    return offset_frames, meta


def _progress_row_indices(length_after_skip: int, n_target: int) -> np.ndarray:
    """Uniform indices in [0, length_after_skip-1] so gaze spans full recording for n_target square rows."""
    L = int(length_after_skip)
    n = int(n_target)
    if L < 1 or n < 1:
        return np.array([], dtype=np.int64)
    if L == 1:
        return np.zeros(n, dtype=np.int64)
    x = np.linspace(0, L - 1, n, dtype=np.float64)
    return np.clip(np.round(x).astype(np.int64), 0, L - 1)


def _pair_index(
    g: pd.DataFrame,
    s: pd.DataFrame,
    skip_g: int,
    skip_sq: int,
    max_pairs: int | None,
    *,
    pair_by_progress: bool = True,
):
    g2 = g.sort_values("tracking_timestamp_us").reset_index(drop=True)
    s2 = s.sort_values("frame_idx" if "frame_idx" in s.columns else s.columns[0]).reset_index(drop=True)
    if skip_sq:
        s2 = s2.iloc[int(skip_sq) :].reset_index(drop=True)
    n_s = len(s2)
    if max_pairs is not None:
        n_s = min(n_s, int(max_pairs))
        s2 = s2.iloc[:n_s].reset_index(drop=True)

    g_tail = g2.iloc[int(skip_g) :].reset_index(drop=True) if skip_g else g2
    L = len(g_tail)
    if n_s < 1:
        raise ValueError("No square rows after skip / max-pairs.")
    if L < 1:
        raise ValueError("No gaze rows after skip_gaze_head.")

    if pair_by_progress:
        ii = _progress_row_indices(L, n_s)
        g_pick = g_tail.iloc[ii].reset_index(drop=True)
    else:
        n = min(L, n_s)
        g_pick = g_tail.iloc[:n].reset_index(drop=True)
        s2 = s2.iloc[:n].reset_index(drop=True)

    out = pd.concat(
        [
            g_pick.add_prefix("gaze_"),
            s2.add_prefix("sq_"),
        ],
        axis=1,
    )
    return out


def _pair_frame_index(g: pd.DataFrame, s: pd.DataFrame):
    if "frame_index" not in g.columns:
        raise ValueError("--merge frame_index requires gaze CSV column frame_index")
    key = "vrs_frame_index" if "vrs_frame_index" in s.columns else None
    if key is None and "frame_index" in s.columns:
        key = "frame_index"
    if key is None:
        raise ValueError("square CSV needs vrs_frame_index or frame_index for frame_index merge")
    g2 = g.copy()
    s2 = s.copy()
    s2 = s2.rename(columns={key: "join_frame"})
    g2 = g2.rename(columns={"frame_index": "join_frame"})
    out = pd.merge(g2, s2, on="join_frame", how="inner", suffixes=("_gaze", "_sq"))
    return out


def _pair_asof(
    g: pd.DataFrame,
    s: pd.DataFrame,
    tolerance_us: float,
    square_from_wall: bool,
    gaze_anchor_us: float | None,
    square_anchor_iso: str | None,
):
    g2 = g.sort_values("tracking_timestamp_us").copy()
    s2 = s.sort_values("frame_idx").copy() if "frame_idx" in s.columns else s.copy()

    if square_from_wall:
        if "timestamp" not in s2.columns:
            raise ValueError("--square-ts-from-wall requires timestamp column on square CSV")
        wall_us = pd.to_datetime(s2["timestamp"], errors="coerce").astype("int64") // 1000
        s2["ts_us"] = wall_us.astype(np.float64)
        if square_anchor_iso is not None:
            mask = s2["timestamp"].astype(str) == str(square_anchor_iso)
            if not mask.any():
                raise ValueError(f"--square-anchor-iso not found in square CSV: {square_anchor_iso!r}")
            t0 = float(s2.loc[mask, "ts_us"].iloc[0])
            s2["ts_us"] = s2["ts_us"] - t0
        if gaze_anchor_us is None:
            raise ValueError("--gaze-anchor-us required with --square-ts-from-wall (subtract from gaze ts)")
        g2 = g2.copy()
        g2["ts_gaze"] = g2["tracking_timestamp_us"].astype(np.float64) - float(gaze_anchor_us)
        left = g2.rename(columns={"ts_gaze": "ts_us"})
        right = s2
    else:
        if "ts_us" not in s2.columns:
            raise ValueError("asof merge needs square column ts_us (same time base as gaze) or --square-ts-from-wall")
        left = g2.rename(columns={"tracking_timestamp_us": "ts_us"})
        right = s2

    left = left.sort_values("ts_us")
    right = right.sort_values("ts_us")
    merged = pd.merge_asof(
        left,
        right,
        on="ts_us",
        direction="nearest",
        tolerance=float(tolerance_us),
        suffixes=("_gaze", "_sq"),
    )
    return merged


def _finite_mask(gx: np.ndarray, gy: np.ndarray, tx: np.ndarray, ty: np.ndarray, valid: np.ndarray | None):
    m = np.isfinite(gx) & np.isfinite(gy) & np.isfinite(tx) & np.isfinite(ty)
    if valid is not None:
        m = m & (valid == 1)
    return m


def _delta_to_skips(delta: int) -> tuple[int, int]:
    """delta > 0: skip gaze head; delta < 0: skip square head."""
    if delta >= 0:
        return int(delta), 0
    return 0, int(-delta)


def _mse_for_shift(
    gx: np.ndarray,
    gy: np.ndarray,
    valid: np.ndarray | None,
    tx: np.ndarray,
    ty: np.ndarray,
    delta: int,
    min_overlap: int,
    *,
    pair_by_progress: bool = True,
) -> float:
    skip_g, skip_s = _delta_to_skips(delta)
    ng, ns = len(gx), len(tx)
    if skip_g >= ng or skip_s >= ns:
        return float("inf")
    n_t = ns - skip_s
    if n_t < 1:
        return float("inf")
    L = ng - skip_g
    if L < 1:
        return float("inf")

    if pair_by_progress:
        rel = _progress_row_indices(L, n_t)
        gi = skip_g + rel
        gx_ = gx[gi]
        gy_ = gy[gi]
        if valid is not None:
            v = valid[gi]
        else:
            v = None
        tx_ = tx[skip_s : skip_s + n_t]
        ty_ = ty[skip_s : skip_s + n_t]
    else:
        n = min(L, n_t)
        if n < 1:
            return float("inf")
        gx_ = gx[skip_g : skip_g + n]
        gy_ = gy[skip_g : skip_g + n]
        tx_ = tx[skip_s : skip_s + n]
        ty_ = ty[skip_s : skip_s + n]
        v = valid[skip_g : skip_g + n] if valid is not None else None

    if v is not None:
        m = np.isfinite(gx_) & np.isfinite(gy_) & np.isfinite(tx_) & np.isfinite(ty_) & (v == 1)
    else:
        m = np.isfinite(gx_) & np.isfinite(gy_) & np.isfinite(tx_) & np.isfinite(ty_)
    n_ok = int(np.sum(m))
    if n_ok < int(min_overlap):
        return float("inf")
    d = (gx_[m] - tx_[m]) ** 2 + (gy_[m] - ty_[m]) ** 2
    return float(np.mean(d))


def _auto_center_delta(
    n_g: int,
    n_s: int,
    g_ts: np.ndarray | None,
    s_wall_sec: np.ndarray | None,
    use_time_hint: bool,
) -> int:
    """Rough center for signed shift search (positive = skip gaze rows)."""
    base = 0
    if n_g > n_s:
        base = max(0, n_g - n_s)
    elif n_s > n_g:
        base = -(n_s - n_g)
    if not use_time_hint or g_ts is None or s_wall_sec is None or len(s_wall_sec) < 2:
        return int(np.clip(base, -(n_s - 1), n_g - 1))
    g_dur = float(g_ts[-1] - g_ts[0]) / 1e6
    s_dur = float(s_wall_sec[-1] - s_wall_sec[0])
    if g_dur < 1e-6 or s_dur < 1e-6:
        return int(np.clip(base, -(n_s - 1), n_g - 1))
    # Longer gaze timeline than wall scan -> likely pre/post roll; bias toward skipping gaze head.
    if n_g > n_s and g_dur > s_dur * 1.05:
        extra = (g_dur - s_dur) / g_dur
        base = max(base, int(round(extra * 0.5 * n_g)))
    return int(np.clip(base, -(n_s - 1), max(0, n_g - 1)))


def _auto_find_shift(
    g_sorted: pd.DataFrame,
    s_sorted: pd.DataFrame,
    square_path: Path,
    align_style: str,
    max_shift: int,
    min_overlap: int,
    coarse_step: int,
    refine_radius: int,
    use_time_hint: bool,
    seed_window: int,
    phase_offset_s: float | None,
    calibration_start_frame: int | None,
    *,
    pair_by_progress: bool = True,
) -> tuple[int, float, dict]:
    gx = g_sorted["screen_x"].to_numpy(dtype=np.float64)
    gy = g_sorted["screen_y"].to_numpy(dtype=np.float64)
    valid = g_sorted["valid"].to_numpy(dtype=np.int32) if "valid" in g_sorted.columns else None
    tx = s_sorted["target_cx"].to_numpy(dtype=np.float64)
    ty = s_sorted["target_cy"].to_numpy(dtype=np.float64)
    g_ts = g_sorted["tracking_timestamp_us"].to_numpy(dtype=np.float64)
    s_wall_sec = None
    if use_time_hint and "timestamp" in s_sorted.columns:
        w = pd.to_datetime(s_sorted["timestamp"], errors="coerce")
        if w.notna().all():
            s_wall_sec = (w.astype("int64").to_numpy(dtype=np.float64) / 1e9).astype(np.float64)

    n_g, n_s = len(gx), len(tx)
    extra: dict = {"auto_align_style": align_style}

    def scan_range(deltas: range, lo: int, hi: int) -> tuple[int, float]:
        best_d, best_m = 0, float("inf")
        for d in deltas:
            if d < lo or d > hi:
                continue
            mse = _mse_for_shift(
                gx, gy, valid, tx, ty, int(d), min_overlap, pair_by_progress=pair_by_progress
            )
            if mse < best_m:
                best_m, best_d = mse, int(d)
        return best_d, best_m

    step = max(1, int(coarse_step))
    r_ref = max(step, int(refine_radius))

    if align_style in ("hybrid", "duration"):
        if "timestamp" not in s_sorted.columns:
            extra["export_style"] = {"reason": "no_timestamp_column"}
            seed = max(0, n_g - n_s) if n_g > n_s else 0
        else:
            seed, meta = export_style_gaze_skip_rows(
                g_ts,
                s_sorted["timestamp"],
                square_path,
                phase_offset_s,
                calibration_start_frame,
            )
            extra["export_style"] = meta
            if meta.get("reason"):
                seed = max(0, (n_g - n_s) // 2) if n_g > n_s else 0
                extra["export_style"]["fallback_seed"] = seed
                extra["export_style"]["skip_gaze_head"] = seed

        mse_seed = _mse_for_shift(
            gx, gy, valid, tx, ty, int(seed), min_overlap, pair_by_progress=pair_by_progress
        )
        extra["mse_at_export_seed"] = mse_seed

        if align_style == "duration":
            return int(seed), float(mse_seed), extra

        W = max(1, int(seed_window))
        lo = max(0, int(seed) - W)
        hi = min(n_g - 1, int(seed) + W)
        if lo > hi:
            lo, hi = 0, min(n_g - 1, max(0, int(seed)))

        coarse_deltas = range(lo, hi + 1, step)
        best_d, best_m = scan_range(coarse_deltas, lo, hi)
        fine_lo = max(lo, best_d - r_ref)
        fine_hi = min(hi, best_d + r_ref)
        best_d2, best_m2 = scan_range(range(fine_lo, fine_hi + 1), lo, hi)
        if best_m2 < best_m:
            best_d, best_m = best_d2, best_m2
        extra["search_lo_hi"] = [lo, hi]
        if best_m == float("inf") and np.isfinite(mse_seed) and mse_seed < float("inf"):
            best_d, best_m = int(seed), float(mse_seed)
        return best_d, best_m, extra

    # mse: full signed shift (may trim square head)
    center = _auto_center_delta(n_g, n_s, g_ts, s_wall_sec, use_time_hint)
    lo = max(-max_shift, -(n_s - 1))
    hi = min(max_shift, n_g - 1)
    extra["search_lo_hi_full"] = [lo, hi]
    extra["search_center_delta"] = center

    coarse_deltas = range(lo, hi + 1, step)
    best_d, best_m = scan_range(coarse_deltas, lo, hi)
    fine_lo = max(lo, best_d - r_ref)
    fine_hi = min(hi, best_d + r_ref)
    best_d2, best_m2 = scan_range(range(fine_lo, fine_hi + 1), lo, hi)
    if best_m2 < best_m:
        best_d, best_m = best_d2, best_m2
    if best_m == float("inf"):
        best_d, best_m = 0, float("nan")
    return best_d, best_m, extra


def main() -> None:
    args = _parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    g = _load_gaze(Path(args.gaze_csv))
    s = _load_square(Path(args.square_csv))

    if args.screen_width <= 0 or args.screen_height <= 0:
        if "window_width" in s.columns and "window_height" in s.columns:
            if args.screen_width <= 0:
                args.screen_width = float(s["window_width"].iloc[0])
            if args.screen_height <= 0:
                args.screen_height = float(s["window_height"].iloc[0])
            print(
                f"[INFO] auto screen size from square CSV: {int(args.screen_width)}x{int(args.screen_height)} "
                f"(logical px from scan_interface)"
            )
        else:
            raise ValueError(
                "Must provide --screen-width/--screen-height or have window_width/window_height in square CSV."
            )

    pair_by_progress = not bool(args.pair_one_to_one)
    if pair_by_progress:
        print(
            "[INFO] pairing: resample gaze along time to match each square row "
            "(S-path). Use --pair-one-to-one for legacy 1:1 row index."
        )

    if args.merge == "auto":
        g_sorted = g.sort_values("tracking_timestamp_us").reset_index(drop=True)
        s_sorted = s.sort_values("frame_idx" if "frame_idx" in s.columns else s.columns[0]).reset_index(
            drop=True
        )
        best_d, best_mse, auto_extra = _auto_find_shift(
            g_sorted,
            s_sorted,
            Path(args.square_csv).resolve(),
            str(args.auto_align_style),
            max_shift=int(args.auto_max_shift),
            min_overlap=int(args.auto_min_overlap),
            coarse_step=int(args.auto_coarse_step),
            refine_radius=int(args.auto_refine_radius),
            use_time_hint=bool(args.auto_time_hint),
            seed_window=int(args.auto_seed_window),
            phase_offset_s=args.export_phase_offset_s,
            calibration_start_frame=args.export_calibration_start_frame,
            pair_by_progress=pair_by_progress,
        )
        skip_g, skip_s = _delta_to_skips(best_d)
        if not np.isfinite(best_mse) or best_mse == float("inf"):
            print("[WARN] auto alignment found no valid overlap; using delta=0, skip_g=0, skip_s=0")
            best_d, best_mse, skip_g, skip_s = 0, float("nan"), 0, 0
        align_path = outdir / "alignment_auto.json"
        payload = {
            "signed_row_shift_delta": best_d,
            "skip_gaze_head": skip_g,
            "skip_square_head": skip_s,
            "coarse_mse_mean_sq_px": best_mse,
            "pair_by_progress": pair_by_progress,
            "auto_align_style": str(args.auto_align_style),
            "auto_max_shift": int(args.auto_max_shift),
            "auto_min_overlap": int(args.auto_min_overlap),
            "auto_seed_window": int(args.auto_seed_window),
            "auto_time_hint": bool(args.auto_time_hint),
            "export_phase_offset_s": args.export_phase_offset_s,
            "export_calibration_start_frame": args.export_calibration_start_frame,
        }
        payload.update(auto_extra)
        align_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        es = auto_extra.get("export_style") if isinstance(auto_extra.get("export_style"), dict) else {}
        seed_note = ""
        if es.get("skip_gaze_head") is not None and str(args.auto_align_style) in ("hybrid", "duration"):
            seed_note = f", export_seed_skip={es.get('skip_gaze_head')} ({es.get('mode', '')})"
        print(
            f"[INFO] auto alignment [{args.auto_align_style}]: delta={best_d}  ->  "
            f"skip_gaze_head={skip_g}, skip_square_head={skip_s}{seed_note}  "
            f"(mean sq error ≈ {best_mse:.2f} px², see {align_path.name})"
        )
        paired = _pair_index(
            g, s, skip_g, skip_s, args.max_pairs, pair_by_progress=pair_by_progress
        )
        gx = paired["gaze_screen_x"].to_numpy(dtype=np.float64)
        gy = paired["gaze_screen_y"].to_numpy(dtype=np.float64)
        gv = paired["gaze_valid"].to_numpy() if "gaze_valid" in paired.columns else None
        tx = paired["sq_target_cx"].to_numpy(dtype=np.float64)
        ty = paired["sq_target_cy"].to_numpy(dtype=np.float64)
        ts_g = paired["gaze_tracking_timestamp_us"].to_numpy(dtype=np.float64)
    elif args.merge == "index":
        paired = _pair_index(
            g,
            s,
            args.skip_gaze_head,
            args.skip_square_head,
            args.max_pairs,
            pair_by_progress=pair_by_progress,
        )
        gx = paired["gaze_screen_x"].to_numpy(dtype=np.float64)
        gy = paired["gaze_screen_y"].to_numpy(dtype=np.float64)
        gv = paired["gaze_valid"].to_numpy() if "gaze_valid" in paired.columns else None
        tx = paired["sq_target_cx"].to_numpy(dtype=np.float64)
        ty = paired["sq_target_cy"].to_numpy(dtype=np.float64)
        ts_g = paired["gaze_tracking_timestamp_us"].to_numpy(dtype=np.float64)
    elif args.merge == "frame_index":
        paired = _pair_frame_index(g, s)
        if args.max_pairs is not None:
            paired = paired.iloc[: int(args.max_pairs)]
        gx = paired["screen_x"].to_numpy(dtype=np.float64)
        gy = paired["screen_y"].to_numpy(dtype=np.float64)
        gv = paired["valid"].to_numpy() if "valid" in paired.columns else None
        tx = paired["target_cx"].to_numpy(dtype=np.float64)
        ty = paired["target_cy"].to_numpy(dtype=np.float64)
        ts_g = paired["tracking_timestamp_us"].to_numpy(dtype=np.float64)
    else:
        paired = _pair_asof(
            g,
            s,
            args.tolerance_us,
            args.square_ts_from_wall,
            args.gaze_anchor_us,
            args.square_anchor_iso,
        )
        gx = paired["screen_x"].to_numpy(dtype=np.float64)
        gy = paired["screen_y"].to_numpy(dtype=np.float64)
        gv = paired["valid"].to_numpy() if "valid" in paired.columns else None
        tx = paired["target_cx"].to_numpy(dtype=np.float64)
        ty = paired["target_cy"].to_numpy(dtype=np.float64)
        ts_g = paired["tracking_timestamp_us"].to_numpy(dtype=np.float64)

    m = _finite_mask(gx, gy, tx, ty, gv)
    gx, gy, tx, ty, ts_g = gx[m], gy[m], tx[m], ty[m], ts_g[m]
    ex = gx - tx
    ey = gy - ty
    err = np.sqrt(ex * ex + ey * ey)

    out_csv = outdir / "paired_samples.csv"
    pd.DataFrame(
        {
            "tracking_timestamp_us": ts_g,
            "target_cx": tx,
            "target_cy": ty,
            "gaze_screen_x": gx,
            "gaze_screen_y": gy,
            "err_x": ex,
            "err_y": ey,
            "err_mag": err,
        }
    ).to_csv(out_csv, index=False)

    sw, sh = float(args.screen_width), float(args.screen_height)
    bx, by = int(args.bins_x), int(args.bins_y)
    range_xy = [[0.0, sw], [0.0, sh]]

    sum_w, xe, ye = np.histogram2d(tx, ty, bins=[bx, by], range=range_xy, weights=err)
    cnt, _, _ = np.histogram2d(tx, ty, bins=[bx, by], range=range_xy)
    mean_err = sum_w / (cnt + 1e-12)
    mean_err[cnt < int(args.min_bin_count)] = np.nan

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        raise RuntimeError("matplotlib required for plots: pip install matplotlib") from e

    def _plot_heatmap(data: np.ndarray, title: str, cbar_label: str, fname: str, cmap: str = "magma"):
        fig, ax = plt.subplots(figsize=(10, 5.6))
        im = ax.imshow(
            data.T,
            origin="upper",
            aspect="auto",
            extent=[0, sw, sh, 0],
            cmap=cmap,
        )
        ax.set_xlabel("screen x (px)")
        ax.set_ylabel("screen y (px)")
        ax.set_title(title)
        plt.colorbar(im, ax=ax, label=cbar_label)
        fig.tight_layout()
        fig.savefig(outdir / fname, dpi=160)
        plt.close(fig)

    _plot_heatmap(
        mean_err,
        "Mean gaze error magnitude (px) vs red-square target location",
        "mean |error| (px)",
        "error_mag_mean_heatmap.png",
    )
    cnt_f = cnt.astype(np.float64)
    cnt_f[cnt == 0] = np.nan
    _plot_heatmap(
        cnt_f,
        "Sample count per bin (target locations)",
        "count",
        "error_mag_count_heatmap.png",
        cmap="viridis",
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(err, bins=80, color="steelblue", edgecolor="white", alpha=0.9)
    ax.set_xlabel("error magnitude (px)")
    ax.set_ylabel("count")
    ax.set_title(f"Error magnitude (n={len(err)} pairs, median={np.median(err):.1f} px)")
    fig.tight_layout()
    fig.savefig(outdir / "error_mag_histogram.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    step = max(1, len(tx) // 5000)
    ax.scatter(tx[::step], ty[::step], c="lightgray", s=8, alpha=0.35, label="target (subsample)")
    ax.quiver(
        tx[::step],
        ty[::step],
        ex[::step],
        ey[::step],
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.002,
        alpha=0.5,
        color="C0",
    )
    ax.set_xlim(0, sw)
    ax.set_ylim(sh, 0)
    ax.set_aspect("equal")
    ax.set_xlabel("screen x (px)")
    ax.set_ylabel("screen y (px)")
    ax.set_title("Residual vectors (gaze - target), subsampled")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "error_vector_quiver.png", dpi=140)
    plt.close(fig)

    print(f"[OK] paired rows: {len(err)}  (after finite + valid filter)")
    print(f"[OK] wrote: {out_csv}")
    print(f"[OK] plots in: {outdir.resolve()}")
    print(
        "[INFO] median err (px): %.2f  mean: %.2f  p95: %.2f"
        % (float(np.median(err)), float(np.mean(err)), float(np.percentile(err, 95)))
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import os
import sys
import re
import datetime
from pathlib import Path

import numpy as np
import pandas as pd


# =========================
# CONFIG (macOS absolute paths)
# =========================
PROJECT_DIR = Path("data/P02_session")

VRS_CSV = Path("data/P02_session/P02_et_timestamps_temp.csv")

PHASE_FILES = [
    # Path("/mnt/d/internship/Project Aria/outputs_batch_cam3/phase1/phase1_targets.csv"),
    Path("data/P02_session/phase2_samples_newcopy.csv"),
 
]

OUTPUT_CSV = PROJECT_DIR / "P02_session_frameyawpitch_final2.csv"

# Optional: auto offset uses phase duration (s) -> VRS-equivalent frames; if effective_phase_frames >= n_frames, offset=0. Set one of these to align manually:
# - PHASE_OFFSET_S_CONFIG: seconds after VRS start when calibration started (e.g. 8.35).
# - CALIBRATION_START_FRAME_CONFIG: 0-based VRS frame index when first calibration sample occurred (e.g. 167).
# Leave both None to use auto offset when n_frames > effective_phase_frames.
PHASE_OFFSET_S_CONFIG = None  # float, seconds; or None
CALIBRATION_START_FRAME_CONFIG = None  # int, 0-based frame index; or None


# =========================
# Helpers
# =========================
def infer_date_from_filename(filename: str) -> datetime.date:
    """
    Try infer date from file name e.g. P03_session_et_timestamps.csv -> currentYear-11-24
    fallback: today.
    """
    base = Path(filename).stem

    m = re.search(r"([A-Za-z]{3})[_\-]?(\d{1,2})", base)
    if m:
        month_str, day = m.group(1), int(m.group(2))
        try:
            month = datetime.datetime.strptime(month_str, "%b").month
            year = datetime.datetime.now().year
            return datetime.date(year, month, day)
        except Exception:
            pass

    m2 = re.search(r"(\d{4})[-_](\d{1,2})[-_](\d{1,2})", base)
    if m2:
        y, mo, d = int(m2.group(1)), int(m2.group(2)), int(m2.group(3))
        return datetime.date(y, mo, d)

    return datetime.date.today()


def detect_time_column(df: pd.DataFrame, path: Path) -> str:
    """
    Find a column that looks like time. Prefer object columns with ':' in first non-null sample.
    """
    for c in df.columns:
        if df[c].dtype == object:
            s = df[c].dropna()
            if len(s) == 0:
                continue
            sample = str(s.iloc[0])
            if ":" in sample:
                return c

    for c in ("time", "timestamp", "ts", "datetime", "date_time", "Time", "Timestamp"):
        if c in df.columns:
            return c

    raise ValueError(f"Could not find a time column in {path}. Columns={list(df.columns)}")


def detect_yaw_pitch_columns(df: pd.DataFrame, path: Path) -> tuple[str, str]:
    yaw_col = None
    pitch_col = None

    for c in df.columns:
        cl = str(c).lower()
        if yaw_col is None and "yaw" in cl:
            yaw_col = c
        if pitch_col is None and "pitch" in cl:
            pitch_col = c

    # fallback: first 2 numeric columns (excluding time_epoch_s if present)
    if yaw_col is None or pitch_col is None:
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        numeric_cols = [c for c in numeric_cols if str(c).lower() not in ("time_epoch_s",)]
        if len(numeric_cols) >= 2:
            yaw_col = yaw_col or numeric_cols[0]
            pitch_col = pitch_col or numeric_cols[1]
        else:
            raise ValueError(f"Could not detect yaw/pitch columns in {path}. Columns={list(df.columns)}")

    return str(yaw_col), str(pitch_col)


def parse_phase_times_to_epoch_seconds(times: pd.Series, assumed_date: datetime.date) -> pd.Series:
    """
    Parse phase timestamp strings into epoch seconds.
    If time strings do not include a date, prepend assumed_date.
    """
    parsed = []
    for t in times.astype(str).values:
        t = t.strip()
        if not t or t.lower() == "nan":
            parsed.append(pd.NaT)
            continue

        # already has date?
        if re.search(r"\d{4}-\d{1,2}-\d{1,2}", t) or ("/" in t and ":" in t):
            dt = pd.to_datetime(t, errors="coerce")
        else:
            dt = pd.to_datetime(f"{assumed_date.isoformat()} {t}", errors="coerce")

        parsed.append(dt)

    dt_series = pd.to_datetime(parsed)
    epoch_s = (dt_series - pd.Timestamp("1970-01-01")) / pd.Timedelta("1s")
    return epoch_s


def load_phase_csv(path: Path, assumed_date: datetime.date) -> pd.DataFrame:
    """
    Returns DataFrame with columns: time_epoch_s, yaw, pitch
    """
    df = pd.read_csv(path)

    time_col = detect_time_column(df, path)
    yaw_col, pitch_col = detect_yaw_pitch_columns(df, path)

    out = pd.DataFrame()
    out["time_epoch_s"] = parse_phase_times_to_epoch_seconds(df[time_col], assumed_date)
    out["yaw"] = pd.to_numeric(df[yaw_col], errors="coerce")
    out["pitch"] = pd.to_numeric(df[pitch_col], errors="coerce")

    out = out.dropna(subset=["time_epoch_s", "yaw", "pitch"]).sort_values("time_epoch_s")
    return out


def choose_frame_times(vrs: pd.DataFrame) -> tuple[np.ndarray, bool, str]:
    """
    Choose the time base from VRS CSV:
      - if device_time_s looks like epoch seconds (>1e9), use it (epoch=True)
      - else use t_rel_start_s (relative seconds) if present (epoch=False)
    """
    if "device_time_s" in vrs.columns:
        vals = pd.to_numeric(vrs["device_time_s"], errors="coerce")
        maxv = np.nanmax(vals.values)
        if np.isfinite(maxv) and maxv > 1e9:
            return vals.astype(float).values, True, "device_time_s"

    if "t_rel_start_s" in vrs.columns:
        vals = pd.to_numeric(vrs["t_rel_start_s"], errors="coerce")
        return vals.astype(float).values, False, "t_rel_start_s"

    raise ValueError("VRS CSV missing usable time: need device_time_s (epoch-like) or t_rel_start_s (relative).")


# =========================
# Main
# =========================
def main():
    print("RUNNING FILE:", os.path.abspath(__file__))
    print("VRS_CSV:", VRS_CSV)
    print("VRS_CSV exists?:", VRS_CSV.exists())

    if not VRS_CSV.exists():
        print(f"VRS CSV not found: {VRS_CSV}")
        print("Parent:", VRS_CSV.parent, "exists?:", VRS_CSV.parent.exists())
        if VRS_CSV.parent.exists():
            print("Parent listing (first 30):", [p.name for p in list(VRS_CSV.parent.iterdir())[:30]])
        sys.exit(1)

    # check phase files
    missing = [p for p in PHASE_FILES if not p.exists()]
    if missing:
        print("Some phase files are missing:")
        for p in missing:
            print("  -", p)
        print("\nTip: run: find 'data/P03_session' -type f -name '*.csv' | sort")
        sys.exit(1)

    vrs = pd.read_csv(VRS_CSV)

    frame_times, frames_are_epoch, used_col = choose_frame_times(vrs)
    print(f"Using frame time column: {used_col} (epoch={frames_are_epoch})")

    assumed_date = infer_date_from_filename(VRS_CSV.name)
    print("Assumed date for phase timestamps:", assumed_date.isoformat())

    phase_dfs = []
    for p in PHASE_FILES:
        print("Loading phase file:", p)
        phase_dfs.append(load_phase_csv(p, assumed_date))

    phases = pd.concat(phase_dfs, ignore_index=True).sort_values("time_epoch_s")
    phases = phases.drop_duplicates(subset=["time_epoch_s"]).reset_index(drop=True)

    # Align time bases
    if frames_are_epoch:
        interp_x = phases["time_epoch_s"].values
        target_times = frame_times
        PHASE_OFFSET_S = 0.0
        offset_frames = 0
        print("Interpolating using epoch seconds.")
    else:
        # convert phase epoch times to relative seconds (start at first phase sample)
        interp_x = phases["time_epoch_s"].values - phases["time_epoch_s"].iloc[0]
        target_times = frame_times
        n_frames = len(frame_times)
        if "t_rel_start_s" in vrs.columns:
            t_rel = pd.to_numeric(vrs["t_rel_start_s"], errors="coerce").dropna()
            if len(t_rel) >= 2:
                frame_interval = float(np.median(np.diff(t_rel)))
            else:
                frame_interval = 0.05
        else:
            frame_interval = 0.05
        # Phase duration in seconds (covers phase1 + phase2 regardless of raw sample count)
        phase_duration_s = float(np.nanmax(interp_x) - np.nanmin(interp_x))
        # Effective phase frames at VRS rate (20 Hz): duration_s / frame_interval
        effective_phase_frames = phase_duration_s / frame_interval
        # Offset: user override > auto (based on duration-aligned frame count)
        if PHASE_OFFSET_S_CONFIG is not None and PHASE_OFFSET_S_CONFIG >= 0:
            PHASE_OFFSET_S = float(PHASE_OFFSET_S_CONFIG)
            offset_frames = int(round(PHASE_OFFSET_S / frame_interval))
            print("Interpolating using relative seconds (phase times shifted by first sample).")
            print(f"Using config PHASE_OFFSET_S_CONFIG={PHASE_OFFSET_S:.4f} s -> offset_frames={offset_frames}")
        elif CALIBRATION_START_FRAME_CONFIG is not None and CALIBRATION_START_FRAME_CONFIG >= 0:
            offset_frames = int(CALIBRATION_START_FRAME_CONFIG)
            PHASE_OFFSET_S = offset_frames * frame_interval
            print("Interpolating using relative seconds (phase times shifted by first sample).")
            print(f"Using config CALIBRATION_START_FRAME_CONFIG={offset_frames} -> PHASE_OFFSET_S={PHASE_OFFSET_S:.4f} s")
        elif n_frames > effective_phase_frames:
            offset_frames = int(round(n_frames - effective_phase_frames))
            PHASE_OFFSET_S = offset_frames * frame_interval
            print("Interpolating using relative seconds (phase times shifted by first sample).")
            print(f"Auto offset (duration-based): phase_duration_s={phase_duration_s:.2f}, effective_phase_frames={effective_phase_frames:.1f}, n_frames={n_frames}, offset_frames={offset_frames}, PHASE_OFFSET_S={PHASE_OFFSET_S:.4f} s")
        else:
            PHASE_OFFSET_S = 0.0
            offset_frames = 0
            print("Interpolating using relative seconds (phase times shifted by first sample).")
            print(f"effective_phase_frames ({effective_phase_frames:.1f}) >= n_frames ({n_frames}): offset=0. Set PHASE_OFFSET_S_CONFIG or CALIBRATION_START_FRAME_CONFIG to align.")

    yaw_y = phases["yaw"].values
    pitch_y = phases["pitch"].values

    valid = np.isfinite(interp_x) & np.isfinite(yaw_y) & np.isfinite(pitch_y)
    if valid.sum() < 2:
        raise ValueError("Not enough valid phase samples to interpolate (need >=2).")

    x = interp_x[valid]
    yaw = yaw_y[valid]
    pitch = pitch_y[valid]

    order = np.argsort(x)
    x, yaw, pitch = x[order], yaw[order], pitch[order]

    # First offset_frames rows = NaN; rest = interpolate (avoids float error giving 1 extra NaN)
    yaw_interp = np.full(len(target_times), np.nan, dtype=float)
    pitch_interp = np.full(len(target_times), np.nan, dtype=float)
    if offset_frames < len(target_times):
        query_tail = target_times[offset_frames:] - PHASE_OFFSET_S
        yaw_interp[offset_frames:] = np.interp(query_tail, x, yaw, left=np.nan, right=np.nan)
        pitch_interp[offset_frames:] = np.interp(query_tail, x, pitch, left=np.nan, right=np.nan)

    out_df = pd.DataFrame({
        "frame_index": vrs["frame_index"].astype(int).values if "frame_index" in vrs.columns else np.arange(len(vrs)),
        "device_time_s": vrs["device_time_s"].values if "device_time_s" in vrs.columns else np.nan,
        "t_rel_start_s": vrs["t_rel_start_s"].values if "t_rel_start_s" in vrs.columns else np.nan,
        "et_image_path": vrs["et_image_path"].values if "et_image_path" in vrs.columns else "",
        "yaw_deg": yaw_interp,
        "pitch_deg": pitch_interp,
    })

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote aligned CSV: {OUTPUT_CSV} (rows={len(out_df)})")


if __name__ == "__main__":
    main()
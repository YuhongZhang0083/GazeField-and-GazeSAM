"""
Build the gaze field from a paired iPhone + Aria recording.

Joins the pupil track (`pupil_track.py`) to the ground-truth gaze labels
(`gaze_labels.py`) on the synced clocks, then runs **the same adaptive kernel
convolution** the chin-rest pipeline used — imported from
`lab_calibration/adaptive_kernel_convolution_heatmaps.py`, not reimplemented, so
the maps this produces are directly comparable with the reference ones.

## The clock chain

Three clocks meet here, and the relay recorded what is needed to line them up:

    iPhone sample     timestamp_unix          phone clock
                      + ariaClockOffsetSeconds -> host clock  (USB ping/pong)
    Aria eye frame    capture_timestamp_ns    Aria hardware clock
                      + fitted offset          -> host clock  (from eye_frames.csv)

The Aria hardware clock is anchored to the host by fitting against
`host_recv_unix_s`. The fit uses the median rather than the mean because receive
times are jittery while capture timestamps are not: the median recovers the
constant part and ignores the scheduling noise.

One bias survives: `host_recv_unix_s` is when the frame *arrived*, so the anchor
carries the streaming latency (tens of milliseconds, roughly constant). Pass
`--latency-ms` to subtract it if you measure it. It shifts the whole field
slightly along the head trajectory; it does not distort it.

Usage
-----
    python gaze_field.py captures/<session> --labels labels.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

# The convolution itself comes from the reference pipeline.
ET_CALIBRATION = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lab_calibration"))


def _load_convolution():
    if ET_CALIBRATION not in sys.path:
        sys.path.insert(0, ET_CALIBRATION)
    try:
        import adaptive_kernel_convolution_heatmaps as akc
    except ImportError as exc:                                    # noqa: BLE001
        raise SystemExit(
            f"cannot import the adaptive convolution from {ET_CALIBRATION}: {exc}") from exc
    return akc


# --------------------------------------------------------------------------- #
# Loading and clock alignment
# --------------------------------------------------------------------------- #
def _rows(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _float(row: dict, key: str):
    value = row.get(key)
    if value in (None, "", "None"):
        return None
    try:
        out = float(value)
    except ValueError:
        return None
    return out if np.isfinite(out) else None


def aria_clock_to_host(eye_frames_csv: str) -> float | None:
    """
    Offset that maps the Aria hardware clock onto the host clock:
    `host = capture_timestamp_ns * 1e-9 + offset`.

    Median over all frames, so streaming jitter in the receive times does not
    drag the anchor around.
    """
    offsets = []
    for row in _rows(eye_frames_csv):
        capture = _float(row, "capture_timestamp_ns")
        received = _float(row, "host_recv_unix_s")
        if capture is None or received is None or capture < 0:
            continue
        offsets.append(received - capture * 1e-9)
    return float(np.median(offsets)) if offsets else None


def _eye_is_valid(pupil: dict, eye: str) -> bool:
    """
    Whether one eye's measurement on this frame is usable.

    Prefers the tracker's per-eye flag; falls back to the combined `n_pupil`
    count for CSVs that predate it.
    """
    flag = pupil.get(f"{eye}_valid")
    if flag not in (None, ""):
        return str(flag) in ("1", "True", "true")
    return int(pupil.get("n_pupil") or 0) >= 1


def join_on_time(pupils: list[dict], labels: list[dict], clock_offset: float,
                 latency_s: float = 0.0, tolerance_s: float = 0.030,
                 eyes=("left", "right")) -> list[dict]:
    """
    Match each eye frame to the nearest iPhone label in host time.

    `tolerance_s` defaults to 30 ms — under one Aria frame period at 20 fps, so a
    pupil is never paired with a head pose from a different part of the sweep.
    Unmatched frames are dropped rather than interpolated: the head is moving,
    and inventing a pose is exactly how a plausible-but-wrong map gets made.
    """
    label_times, label_rows = [], []
    for row in labels:
        t = _float(row, "host_unix_s")
        if t is not None:
            label_times.append(t)
            label_rows.append(row)
    if not label_times:
        raise SystemExit(
            "labels have no host_unix_s — the session was recorded without the "
            "USB relay, so the two halves cannot be aligned")

    order = np.argsort(label_times)
    times = np.asarray(label_times)[order]
    rows = [label_rows[i] for i in order]

    joined = []
    for pupil in pupils:
        capture = _float(pupil, "capture_timestamp_ns")
        # The tracker writes -1 when the frame CSV had no timestamp; 0 is a
        # legitimate value, so only negatives mean "missing".
        if capture is None or capture < 0:
            continue
        # Gate on each requested eye's own validity flag. Using a combined
        # count would demand every eye be good on the same frame, and they are
        # not: at a gaze extreme one pupil turns toward the nose and gets
        # foreshortened while the other stays fully exposed, so the two eyes
        # fail at *different* times. Since the maps are fitted per eye, an
        # unusable right pupil is no reason to discard a good left one.
        if not all(_eye_is_valid(pupil, eye) for eye in eyes):
            continue
        host_time = capture * 1e-9 + clock_offset - latency_s

        index = int(np.searchsorted(times, host_time))
        best = None
        for candidate in (index - 1, index):
            if 0 <= candidate < len(times):
                delta = abs(times[candidate] - host_time)
                if best is None or delta < best[0]:
                    best = (delta, candidate)
        if best is None or best[0] > tolerance_s:
            continue

        label = rows[best[1]]
        record = {"host_unix_s": host_time, "match_delta_s": best[0]}
        usable = True
        for eye in eyes:
            cx = _float(pupil, f"{eye}_pupil_cx")
            cy = _float(pupil, f"{eye}_pupil_cy")
            yaw = _float(label, f"{eye}_yaw_deg")
            pitch = _float(label, f"{eye}_pitch_deg")
            if None in (cx, cy, yaw, pitch):
                usable = False
                break
            record[f"{eye}_pupil_cx"] = cx
            record[f"{eye}_pupil_cy"] = cy
            record[f"{eye}_yaw_deg"] = yaw
            record[f"{eye}_pitch_deg"] = pitch
        if usable:
            joined.append(record)
    return joined


# --------------------------------------------------------------------------- #
# Field construction
# --------------------------------------------------------------------------- #
def build_field(joined: list[dict], eye: str, outdir: str, grid_n: int = 300,
                sigma_min: float = 3.0, sigma_max: float = 22.0,
                post_sigma: float = 1.2, density_penalty: float = 0.0):
    """Run the reference adaptive convolution for one eye and save npz + png."""
    akc = _load_convolution()
    x = np.array([r[f"{eye}_pupil_cx"] for r in joined], dtype=np.float64)
    y = np.array([r[f"{eye}_pupil_cy"] for r in joined], dtype=np.float64)
    yaw = np.array([r[f"{eye}_yaw_deg"] for r in joined], dtype=np.float64)
    pitch = np.array([r[f"{eye}_pitch_deg"] for r in joined], dtype=np.float64)

    os.makedirs(outdir, exist_ok=True)
    from pathlib import Path
    akc.run_one_eye(eye, x, y, yaw, pitch, Path(outdir), grid_n,
                    sigma_min, sigma_max, post_sigma,
                    center_density_penalty=density_penalty)
    return os.path.join(outdir, f"{eye}_adaptive_conv_grid_rawcoord.npz")


def compact_field(npz_path: str, size: int = 64) -> dict:
    """
    Downsample a saved field into something small enough to send to the phone.

    Quantized to bytes with the value range carried alongside: the phone is
    drawing a colour map, so a byte per cell is well past what the eye resolves,
    and it keeps the message a few kB instead of a megabyte.
    """
    data = np.load(npz_path)
    out = {}
    for key in ("yaw_grid", "pitch_grid"):
        grid = data[key].astype(np.float64)
        rows = np.linspace(0, grid.shape[0] - 1, size).astype(int)
        cols = np.linspace(0, grid.shape[1] - 1, size).astype(int)
        small = grid[np.ix_(rows, cols)]

        valid = np.isfinite(small)
        limit = float(np.nanmax(np.abs(small))) if valid.any() else 1.0
        limit = max(limit, 1e-6)
        # 0 is reserved for "no data", so the phone can leave holes uncoloured.
        quantized = np.zeros(small.shape, dtype=np.uint8)
        scaled = np.clip((small[valid] / limit + 1.0) * 0.5, 0.0, 1.0)
        # Round, don't truncate: truncation biases every cell down by up to a
        # full step, which is a systematic tilt across the whole map rather than
        # the symmetric half-step error quantization should cost.
        quantized[valid] = np.rint(1 + scaled * 254).astype(np.uint8)

        out[key.replace("_grid", "")] = {
            "size": size,
            "limit_deg": limit,
            "data": quantized.tobytes().hex(),
        }
    out["samples"] = int(data["sample_x"].size)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Gaze field from a paired iPhone + Aria recording.")
    ap.add_argument("session_dir", help="captures/<session> directory.")
    ap.add_argument("--labels", required=True, help="CSV from gaze_labels.py.")
    ap.add_argument("--pupils", default=None,
                    help="CSV from pupil_track.py (default: <session_dir>/pupils.csv).")
    ap.add_argument("--outdir", default=None,
                    help="Where to write the maps (default: <session_dir>/gazefield).")
    ap.add_argument("--latency-ms", type=float, default=0.0,
                    help="Aria streaming latency to subtract from receive times.")
    ap.add_argument("--tolerance-ms", type=float, default=30.0,
                    help="Largest phone/glasses time mismatch to accept per frame.")
    ap.add_argument("--grid-n", type=int, default=300)
    ap.add_argument("--sigma-min", type=float, default=3.0)
    ap.add_argument("--sigma-max", type=float, default=22.0)
    ap.add_argument("--post-sigma", type=float, default=1.2)
    ap.add_argument("--center-density-penalty", type=float, default=0.0)
    args = ap.parse_args()

    pupils_csv = args.pupils or os.path.join(args.session_dir, "pupils.csv")
    outdir = args.outdir or os.path.join(args.session_dir, "gazefield")
    eye_frames = os.path.join(args.session_dir, "eye_frames.csv")

    for path in (pupils_csv, args.labels, eye_frames):
        if not os.path.exists(path):
            raise SystemExit(f"missing input: {path}")

    clock_offset = aria_clock_to_host(eye_frames)
    if clock_offset is None:
        raise SystemExit(f"{eye_frames} has no usable timestamps")

    # Joined independently per eye: the two maps are separate fits, and the
    # eyes are not usable on the same frames.
    pupil_rows, label_rows = _rows(pupils_csv), _rows(args.labels)
    per_eye = {
        eye: join_on_time(pupil_rows, label_rows, clock_offset,
                          latency_s=args.latency_ms / 1000.0,
                          tolerance_s=args.tolerance_ms / 1000.0,
                          eyes=(eye,))
        for eye in ("left", "right")
    }
    for eye, joined in per_eye.items():
        if len(joined) < 50:
            raise SystemExit(
                f"only {len(joined)} {eye} frames survived the join — too few to "
                "fit a field. Check that the session was recorded with "
                "--phone-link, and look at trajectory/pupil_area.png to see "
                "whether the tracker or the validity gates are at fault.")

    deltas = np.array([r["match_delta_s"]
                       for joined in per_eye.values() for r in joined])
    print(f"joined {len(per_eye['left'])} left / {len(per_eye['right'])} right frames")
    print(f"  phone/glasses match: median {np.median(deltas) * 1000:.1f} ms, "
          f"p95 {np.percentile(deltas, 95) * 1000:.1f} ms")

    summary = {
        "session": os.path.basename(os.path.abspath(args.session_dir)),
        "joined_frames": {eye: len(rows) for eye, rows in per_eye.items()},
        "aria_clock_to_host_offset_s": clock_offset,
        "match_delta_median_ms": float(np.median(deltas) * 1000),
        "match_delta_p95_ms": float(np.percentile(deltas, 95) * 1000),
        # Recorded because the reference maps in realtime_hu/gazefield cannot be
        # regenerated from their own stored samples: their sigma/penalty settings
        # were never written down, and no combination reproduces them to better
        # than ~2 deg. Every map this pipeline emits carries its own recipe.
        "parameters": {
            "grid_n": args.grid_n,
            "sigma_min": args.sigma_min,
            "sigma_max": args.sigma_max,
            "post_sigma": args.post_sigma,
            "center_density_penalty": args.center_density_penalty,
            "latency_ms": args.latency_ms,
            "tolerance_ms": args.tolerance_ms,
        },
        "eyes": {},
    }
    for eye, joined in per_eye.items():
        npz = build_field(joined, eye, outdir, args.grid_n, args.sigma_min,
                          args.sigma_max, args.post_sigma,
                          args.center_density_penalty)
        yaws = [r[f"{eye}_yaw_deg"] for r in joined]
        pitches = [r[f"{eye}_pitch_deg"] for r in joined]
        summary["eyes"][eye] = {
            "npz": os.path.basename(npz),
            "frames": len(joined),
            "yaw_range_deg": [min(yaws), max(yaws)],
            "pitch_range_deg": [min(pitches), max(pitches)],
        }
        print(f"  {eye}: yaw {min(yaws):6.1f}..{max(yaws):6.1f}  "
              f"pitch {min(pitches):6.1f}..{max(pitches):6.1f}  -> {npz}")

    with open(os.path.join(outdir, "gazefield.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {outdir}/gazefield.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

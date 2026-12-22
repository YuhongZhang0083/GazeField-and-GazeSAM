#!/usr/bin/env python3
"""
One command: paired recording in, gaze field out, shown on the Mac.

Chains the four offline steps so a session does not need four invocations and
four chances to pass the wrong path:

    phone_samples.json  --gaze_labels-->   per-eye ground-truth angles
    eye.mp4             --pupil_sam2-->    per-frame pupil centre + area
                        --gaze_field-->    joined, adaptive convolution
                        --pupil_trajectory--> trajectory + area plots

Everything lands in the session directory, and the maps open in a window at the
end unless `--no-show` is passed. This replaces the earlier on-phone display:
the phone drives the *recording*, the Mac does the analysis.

The session directory is expected to be self-contained. `aria_dual_stream.py
--phone-link` writes `phone_samples.json` there automatically when the app
uploads its head poses, so no manual export step is needed; pass `--labels` if
you would rather use a JSON export from the phone instead.

Usage
-----
    python gazefield_run.py captures/<session>
    python gazefield_run.py captures/<session> --skip-pupils   # reuse a track
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run_step(name: str, argv: list[str]) -> None:
    print(f"\n=== {name} ===", flush=True)
    result = subprocess.run([sys.executable] + argv, cwd=HERE)
    if result.returncode != 0:
        raise SystemExit(f"{name} failed (exit {result.returncode})")


def write_labels(session_dir: str, out_csv: str, cyclopean: bool) -> str:
    """Derive ground-truth angles from whatever pose source the session has."""
    import gaze_labels

    source = os.path.join(session_dir, "phone_samples.json")
    if not os.path.exists(source):
        raise SystemExit(
            f"no {source}.\n"
            "Either record with `aria_dual_stream.py --phone-link` (the app "
            "uploads its head poses at the end of a session), or pass --labels "
            "with a CSV already produced by gaze_labels.py from a phone export.")
    with open(source) as f:
        document = json.load(f)

    rows = list(gaze_labels.label_session(document, cyclopean=cyclopean))
    if not rows:
        raise SystemExit(f"{source} produced no usable labels")
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"labelled {len(rows)} head poses -> {out_csv}")
    return out_csv


def show(paths: list[str]) -> None:
    existing = [p for p in paths if os.path.exists(p)]
    if not existing:
        return
    # `open` hands them to Preview, which tiles them in one window.
    subprocess.run(["open"] + existing, check=False)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build and show the gaze field for a paired session.")
    ap.add_argument("session_dir")
    ap.add_argument("--labels", default=None,
                    help="Use an existing labels CSV instead of deriving one "
                         "from phone_samples.json.")
    ap.add_argument("--cyclopean", action="store_true",
                    help="Label both eyes from the midpoint, matching the "
                         "chin-rest reference convention.")
    ap.add_argument("--skip-pupils", action="store_true",
                    help="Reuse an existing pupils_sam2.csv (tracking is the "
                         "slow step).")
    ap.add_argument("--skip-video", action="store_true",
                    help="Skip the annotated trajectory video.")
    ap.add_argument("--no-show", action="store_true",
                    help="Write the images without opening them.")
    ap.add_argument("--stride", type=int, default=1,
                    help="Pupil tracking stride; 2 halves the time.")
    ap.add_argument("--click", action="store_true",
                    help="Click each pupil on the first frame rather than "
                         "auto-seeding.")
    ap.add_argument("--latency-ms", type=float, default=0.0,
                    help="Aria streaming latency to subtract when joining.")
    args = ap.parse_args()

    session = os.path.abspath(args.session_dir)
    if not os.path.isdir(session):
        raise SystemExit(f"not a directory: {session}")

    labels = args.labels or os.path.join(session, "gaze_labels.csv")
    if not args.labels:
        write_labels(session, labels, args.cyclopean)

    pupils = os.path.join(session, "pupils_sam2.csv")
    if args.skip_pupils:
        if not os.path.exists(pupils):
            raise SystemExit(f"--skip-pupils but {pupils} does not exist")
        print(f"reusing {pupils}")
    else:
        argv = ["pupil_sam2.py", session, "--stride", str(args.stride)]
        if args.click:
            argv.append("--click")
        run_step("pupil tracking (SAM 2)", argv)

    run_step("trajectory", ["pupil_trajectory.py", session]
             + (["--no-video"] if args.skip_video else []))

    run_step("gaze field", ["gaze_field.py", session, "--labels", labels,
                            "--pupils", pupils,
                            "--latency-ms", str(args.latency_ms)])

    field_dir = os.path.join(session, "gazefield")
    traj_dir = os.path.join(session, "trajectory")
    images = [os.path.join(field_dir, f"{eye}_{ch}_adaptive_conv_rawcoord.png")
              for eye in ("left", "right") for ch in ("yaw", "pitch")]
    images += [os.path.join(traj_dir, "pupil_trajectory.png"),
               os.path.join(traj_dir, "pupil_area.png")]

    print("\n=== done ===")
    for path in images:
        print(("  " if os.path.exists(path) else "  MISSING ") + path)
    if not args.no_show:
        show(images)
    return 0


if __name__ == "__main__":
    sys.exit(main())

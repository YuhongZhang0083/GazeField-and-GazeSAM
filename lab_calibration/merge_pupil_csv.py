import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

'''
This file merge the frame segments from start to end, for example frame 0000-2000, 2001-3000. 

'''


FRAME_RE = re.compile(r"frame_(\d+)_camera")


def extract_frame_index(image_path: str) -> int | None:
    if not isinstance(image_path, str):
        return None
    match = FRAME_RE.search(image_path)
    if not match:
        return None
    return int(match.group(1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge pupil CSVs and fill missing frames."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[
            "data/P04_session/outputs_batch_cam3_video_range_0000_1000/"
            "summary_master_0000_1000.csv",
            "data/P04_session/outputs_batch_cam3_video_range_1002_2000/"
            "summary_master_1002_2000.csv",
            "data/P04_session/outputs_batch_cam3_video_range_2001_3000/"
            "summary_master_2001_3000.csv",
            "data/P04_session/outputs_batch_cam3_video_range_3001_3771/"
            "summary_master_3001_3771.csv",
        ],
        help="Input CSV files to merge.",
    )
    parser.add_argument(
        "--output",
        default="data/P04_session/summary_master_0000_3771_merged.csv",
        help="Output merged CSV path.",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Starting frame index (inclusive).",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=3771,
        help="Ending frame index (inclusive).",
    )
    parser.add_argument(
        "--fill-missing",
        action="store_true",
        help="Insert empty rows for missing frames.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames = []
    for input_path in args.inputs:
        df = pd.read_csv(input_path)
        df["frame_index"] = df["image"].apply(extract_frame_index)
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.dropna(subset=["frame_index"])
    merged["frame_index"] = merged["frame_index"].astype(int)
    merged = merged.sort_values("frame_index").reset_index(drop=True)

    if args.fill_missing:
        full_index = pd.DataFrame(
            {"frame_index": np.arange(args.start, args.end + 1, dtype=int)}
        )
        merged = full_index.merge(merged, on="frame_index", how="left")

    # Put frame_index first for clarity
    cols = ["frame_index"] + [c for c in merged.columns if c != "frame_index"]
    merged = merged[cols]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)
    print("Saved:", output_path)
    print("Rows:", len(merged))


if __name__ == "__main__":
    main()

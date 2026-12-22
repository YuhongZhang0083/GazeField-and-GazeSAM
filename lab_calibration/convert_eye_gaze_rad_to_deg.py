import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert all *_rads* columns to degrees."
    )
    parser.add_argument(
        "--input",
        default=(
            "data/P01_16lines/mps_Feb_02_vrs/eye_gaze/"
            "general_eye_gaze.csv"
        ),
        help="Input CSV path.",
    )
    parser.add_argument(
        "--output",
        default=(
            "data/P01_16lines/mps_Feb_02_vrs/eye_gaze/"
            "general_eye_gaze_deg.csv"
        ),
        help="Output CSV path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)

    rad_cols = [c for c in df.columns if "rads" in c or c.endswith("_rad")]
    for col in rad_cols:
        df[col.replace("rads", "deg").replace("_rad", "_deg")] = np.degrees(df[col])

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print("Converted columns:", rad_cols)
    print("Saved:", output_path)


if __name__ == "__main__":
    main()

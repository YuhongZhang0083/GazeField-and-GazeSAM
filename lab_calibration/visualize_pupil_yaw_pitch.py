import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge pupil + yaw/pitch CSVs and generate scatter visualizations."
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
    )
    parser.add_argument(
        "--output-dir",
        default="data/P01_16lines/gaze_vis3",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pupil = pd.read_csv(args.pupil_csv)
    yawpitch = pd.read_csv(args.yawpitch_csv)

    pupil["frame_index"] = pupil["frame_index"].astype(int)
    yawpitch["frame_index"] = yawpitch["frame_index"].astype(int)

    merged = pupil.merge(
        yawpitch[["frame_index", "yaw_deg", "pitch_deg"]],
        on="frame_index",
        how="inner",
    )
    merged = merged.dropna(
        subset=[
            "left_pupil_cx",
            "left_pupil_cy",
            "right_pupil_cx",
            "right_pupil_cy",
            "yaw_deg",
            "pitch_deg",
        ]
    ).reset_index(drop=True)

    merged_csv = out_dir / "merged_pupil_yaw_pitch.csv"
    merged.to_csv(merged_csv, index=False)

    # Figure 1: pupil scatter colored by yaw.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sc1 = axes[0].scatter(
        merged["left_pupil_cx"],
        merged["left_pupil_cy"],
        c=merged["yaw_deg"],
        s=8,
        alpha=0.7,
        cmap="coolwarm",
    )
    axes[0].set_title("Left Pupil Scatter (color = yaw_deg)")
    axes[0].set_xlabel("left_pupil_cx")
    axes[0].set_ylabel("left_pupil_cy")
    axes[0].invert_yaxis()
    fig.colorbar(sc1, ax=axes[0], fraction=0.046, pad=0.04, label="yaw_deg")

    sc2 = axes[1].scatter(
        merged["right_pupil_cx"],
        merged["right_pupil_cy"],
        c=merged["yaw_deg"],
        s=8,
        alpha=0.7,
        cmap="coolwarm",
    )
    axes[1].set_title("Right Pupil Scatter (color = yaw_deg)")
    axes[1].set_xlabel("right_pupil_cx")
    axes[1].set_ylabel("right_pupil_cy")
    axes[1].invert_yaxis()
    fig.colorbar(sc2, ax=axes[1], fraction=0.046, pad=0.04, label="yaw_deg")
    fig.tight_layout()
    fig.savefig(out_dir / "pupil_scatter_colored_by_yaw.png", dpi=180)
    plt.close(fig)

    # Figure 2: pupil scatter colored by pitch.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sc1 = axes[0].scatter(
        merged["left_pupil_cx"],
        merged["left_pupil_cy"],
        c=merged["pitch_deg"],
        s=8,
        alpha=0.7,
        cmap="viridis",
    )
    axes[0].set_title("Left Pupil Scatter (color = pitch_deg)")
    axes[0].set_xlabel("left_pupil_cx")
    axes[0].set_ylabel("left_pupil_cy")
    axes[0].invert_yaxis()
    fig.colorbar(sc1, ax=axes[0], fraction=0.046, pad=0.04, label="pitch_deg")

    sc2 = axes[1].scatter(
        merged["right_pupil_cx"],
        merged["right_pupil_cy"],
        c=merged["pitch_deg"],
        s=8,
        alpha=0.7,
        cmap="viridis",
    )
    axes[1].set_title("Right Pupil Scatter (color = pitch_deg)")
    axes[1].set_xlabel("right_pupil_cx")
    axes[1].set_ylabel("right_pupil_cy")
    axes[1].invert_yaxis()
    fig.colorbar(sc2, ax=axes[1], fraction=0.046, pad=0.04, label="pitch_deg")
    fig.tight_layout()
    fig.savefig(out_dir / "pupil_scatter_colored_by_pitch.png", dpi=180)
    plt.close(fig)

    # Figure 2b: save 4 separate scatter images (left/right x yaw/pitch).
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(
        merged["left_pupil_cx"],
        merged["left_pupil_cy"],
        c=merged["yaw_deg"],
        s=8,
        alpha=0.7,
        cmap="coolwarm",
    )
    ax.set_title("Left Pupil Scatter (color = yaw_deg)")
    ax.set_xlabel("left_pupil_cx")
    ax.set_ylabel("left_pupil_cy")
    ax.invert_yaxis()
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="yaw_deg")
    fig.tight_layout()
    fig.savefig(out_dir / "left_pupil_scatter_yaw.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(
        merged["right_pupil_cx"],
        merged["right_pupil_cy"],
        c=merged["yaw_deg"],
        s=8,
        alpha=0.7,
        cmap="coolwarm",
    )
    ax.set_title("Right Pupil Scatter (color = yaw_deg)")
    ax.set_xlabel("right_pupil_cx")
    ax.set_ylabel("right_pupil_cy")
    ax.invert_yaxis()
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="yaw_deg")
    fig.tight_layout()
    fig.savefig(out_dir / "right_pupil_scatter_yaw.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(
        merged["left_pupil_cx"],
        merged["left_pupil_cy"],
        c=merged["pitch_deg"],
        s=8,
        alpha=0.7,
        cmap="viridis",
    )
    ax.set_title("Left Pupil Scatter (color = pitch_deg)")
    ax.set_xlabel("left_pupil_cx")
    ax.set_ylabel("left_pupil_cy")
    ax.invert_yaxis()
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="pitch_deg")
    fig.tight_layout()
    fig.savefig(out_dir / "left_pupil_scatter_pitch.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(
        merged["right_pupil_cx"],
        merged["right_pupil_cy"],
        c=merged["pitch_deg"],
        s=8,
        alpha=0.7,
        cmap="viridis",
    )
    ax.set_title("Right Pupil Scatter (color = pitch_deg)")
    ax.set_xlabel("right_pupil_cx")
    ax.set_ylabel("right_pupil_cy")
    ax.invert_yaxis()
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="pitch_deg")
    fig.tight_layout()
    fig.savefig(out_dir / "right_pupil_scatter_pitch.png", dpi=180)
    plt.close(fig)

    # Figure 3: yaw-pitch angle space.
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(
        merged["yaw_deg"],
        merged["pitch_deg"],
        c=merged["frame_index"],
        s=9,
        alpha=0.75,
        cmap="plasma",
    )
    ax.set_title("Yaw-Pitch Angle Scatter (color = frame_index)")
    ax.set_xlabel("yaw_deg")
    ax.set_ylabel("pitch_deg")
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="frame_index")
    fig.tight_layout()
    fig.savefig(out_dir / "yaw_pitch_scatter.png", dpi=180)
    plt.close(fig)

    print("Merged rows:", len(merged))
    print("Saved merged CSV:", merged_csv)
    print("Saved plots to:", out_dir)


if __name__ == "__main__":
    main()

"""
Visualize gaze vectors from yaw and pitch data.
For each frame, generate two 2D vector visualizations:
1. Side view: showing the gaze vector from a side perspective (like viewing a person wearing a device)
2. Top view: showing the gaze vector projected onto the screen plane
"""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Screen view: clip perspective projection to this range
SCREEN_CLIP = 2.5
# Scale up (vx/vz, vy/vz) so typical angles give visible movement (was too small)
SCREEN_SCALE = 5.0
# Aria pitch sign vs "up": if look-up shows as down, we flip vertical (use -vy for display)
FLIP_PITCH = True


def yaw_pitch_to_unit_vector(
    yaw_deg: float,
    pitch_deg: float,
    flip_yaw: bool = False,
    input_radians: bool = False,
) -> tuple[float, float, float]:
    """
    Convert yaw and pitch to a 3D unit vector in Aria Central Pupil Frame (CPF).

    Per Project Aria MPS Eye Gaze:
    - Reference direction is the **Z axis** (straight ahead).
    - yaw_rads_cpf: angle between projection of gaze on XZ plane and Z axis.
    - pitch_rads_cpf: angle between projection of gaze on YZ plane and Z axis.

    CPF: X right, Y up, Z forward. yaw=0, pitch=0 -> gaze along +Z.

    Args:
        yaw_deg: Yaw in degrees (or radians if input_radians=True).
        pitch_deg: Pitch in degrees (or radians if input_radians=True).
        flip_yaw: If True, negate yaw (use when Aria positive yaw = look left).
        input_radians: If True, yaw_deg and pitch_deg are in radians (no conversion).

    Returns:
        (vx, vy, vz) unit vector in CPF (X right, Y up, Z forward).
    """
    if input_radians:
        yaw_rad = float(yaw_deg)
        pitch_rad = float(pitch_deg)
    else:
        yaw_rad = math.radians(yaw_deg)
        pitch_rad = math.radians(pitch_deg)
    if flip_yaw:
        yaw_rad = -yaw_rad

    # Aria CPF: Z forward. Unit vector so projection in XZ has angle yaw with Z,
    # projection in YZ has angle pitch with Z.
    vx = math.cos(pitch_rad) * math.sin(yaw_rad)
    vy = math.sin(pitch_rad)
    vz = math.cos(pitch_rad) * math.cos(yaw_rad)

    return (vx, vy, vz)


def plot_side_view(
    ax, yaw_deg: float, pitch_deg: float, frame_idx: int,
    flip_yaw: bool = False, input_radians: bool = False,
):
    """
    Plot side view of gaze vector (from side perspective).
    Shows forward (Z) vs up (Y).
    """
    vx, vy, vz = yaw_pitch_to_unit_vector(yaw_deg, pitch_deg, flip_yaw, input_radians)
    
    # Side view: forward (Z) vs up (Y). Positive pitch = look up -> arrow up (use vy as-is).
    vy_d = vy
    origin_x, origin_y = 0, 0
    scale = 1.0
    end_x = origin_x + vz * scale   # forward
    end_y = origin_y + vy_d * scale # up
    
    # Draw reference axes with labels
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.axvline(x=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    
    # Add axis direction labels
    ax.text(1.0, 0.05, 'Forward →', fontsize=9, color='gray', ha='left')
    ax.text(-1.0, 0.05, '← Backward', fontsize=9, color='gray', ha='right')
    ax.text(0.05, 1.0, '↑ Up', fontsize=9, color='gray', ha='left')
    ax.text(0.05, -1.0, '↓ Down', fontsize=9, color='gray', ha='left')
    
    # Mark the eye position
    ax.plot(0, 0, 'ko', markersize=8, label='Eye Position')
    
    # Draw the vector
    ax.arrow(origin_x, origin_y, end_x, end_y, 
             head_width=0.05, head_length=0.05, 
             fc='red', ec='red', linewidth=2, 
             label=f'Gaze Vector')
    
    # Set equal aspect ratio
    ax.set_aspect('equal')
    
    # Set axis limits
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    
    # Labels
    ax.set_xlabel('Forward (Toward Screen)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Vertical (Up/Down)', fontsize=11, fontweight='bold')
    ax.set_title(
        f'Side View (forward Z vs up Y) - Frame {frame_idx}\n'
        f'Yaw: {yaw_deg:.2f}° (left/right), Pitch: {pitch_deg:.2f}° (up/down)'
        ,
        fontsize=10,
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)


def plot_top_view(
    ax, yaw_deg: float, pitch_deg: float, frame_idx: int,
    flip_yaw: bool = False, input_radians: bool = False,
):
    """
    Screen-plane view: where the gaze ray hits the plane z=1 (perspective).
    Horizontal = right/left (X), Vertical = up/down (Y). Origin = straight ahead.
    """
    vx, vy, vz = yaw_pitch_to_unit_vector(yaw_deg, pitch_deg, flip_yaw, input_radians)

    # Perspective: (vx/vz, vy/vz) on plane z=1; scale up so movement is visible; flip pitch if needed.
    vz_safe = max(vz, 0.1)
    vy_d = -vy if FLIP_PITCH else vy
    sx = SCREEN_SCALE * (vx / vz_safe)
    sy = SCREEN_SCALE * (vy_d / vz_safe)
    sx = max(-SCREEN_CLIP, min(SCREEN_CLIP, sx))
    sy = max(-SCREEN_CLIP, min(SCREEN_CLIP, sy))

    # Horizontal: +sx = look right -> arrow right (was -sx, which reversed left/right)
    origin_z, origin_y = 0, 0
    end_z = origin_z + sx
    end_y = origin_y - sy

    # Draw reference axes with labels
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.axvline(x=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    
    # Add axis direction labels
    ax.text(1.0, 0.05, 'Right →', fontsize=9, color='gray', ha='left')
    ax.text(-1.0, 0.05, '← Left', fontsize=9, color='gray', ha='right')
    ax.text(0.05, 1.0, '↑ Up (screen top)', fontsize=9, color='gray', ha='left')
    ax.text(0.05, -1.0, '↓ Down (screen bottom)', fontsize=9, color='gray', ha='left')

    # Mark the eye position
    ax.plot(0, 0, 'ko', markersize=8, label='Screen center / straight ahead')
    
    # Draw the vector
    ax.arrow(origin_z, origin_y, end_z, end_y, 
             head_width=0.05, head_length=0.05, 
             fc='blue', ec='blue', linewidth=2, 
             label=f'Gaze Vector')
    
    # Set equal aspect ratio
    ax.set_aspect('equal')
    
    # Set axis limits to match clip so corners are visible
    ax.set_xlim(-SCREEN_CLIP, SCREEN_CLIP)
    ax.set_ylim(-SCREEN_CLIP, SCREEN_CLIP)

    # Labels
    ax.set_xlabel('Screen horizontal X (Left/Right)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Screen vertical Y (Up/Down)', fontsize=11, fontweight='bold')
    ax.set_title(
        f'Screen View (XY plane: right vs up) - Frame {frame_idx}\n'
        f'Yaw: {yaw_deg:.2f}° (left/right), Pitch: {pitch_deg:.2f}° (up/down)',
        fontsize=10,
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)


def visualize_frame(
    yaw_deg: float, pitch_deg: float, frame_idx: int,
    output_dir: Path, save_individual: bool = True,
    flip_yaw: bool = False, input_radians: bool = False,
):
    """Generate visualization for a single frame."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    plot_side_view(ax1, yaw_deg, pitch_deg, frame_idx, flip_yaw, input_radians)
    plot_top_view(ax2, yaw_deg, pitch_deg, frame_idx, flip_yaw, input_radians)
    
    # Adjust layout
    plt.tight_layout()
    
    if save_individual:
        # Save individual frame visualization
        output_path = output_dir / f'frame_{frame_idx:04d}_gaze_vectors.png'
        fig.savefig(str(output_path), dpi=150, bbox_inches='tight')
    
    plt.close(fig)
    return fig


def main():
    parser = argparse.ArgumentParser(
        description='Visualize gaze vectors from yaw/pitch data'
    )
    parser.add_argument(
        '--yaw-pitch',
        type=str,
        default='data/P01_16lines/P01_16lines_frameyawpitch_final2.csv',
        help='Path to yaw/pitch CSV file'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='gaze_visualizations',
        help='Output directory for visualization images'
    )
    parser.add_argument(
        '--frames',
        type=int,
        nargs='+',
        default=None,
        help='Specific frame indices to visualize (default: all frames)'
    )
    parser.add_argument(
        '--max-frames',
        type=int,
        default=None,
        help='Maximum number of frames to visualize (default: all)'
    )
    parser.add_argument(
        '--no-individual',
        action='store_true',
        help='Do not save individual frame images (only show summary)'
    )
    parser.add_argument(
        '--flip-yaw',
        action='store_true',
        help='Negate yaw (use if positive yaw in data = look left)'
    )
    parser.add_argument(
        '--input-radians',
        action='store_true',
        help='Treat yaw_deg and pitch_deg columns as radians (no conversion)'
    )
    
    args = parser.parse_args()
    
    # Load data
    base = Path(__file__).resolve().parent
    yaw_pitch_path = base / args.yaw_pitch
    
    if not yaw_pitch_path.exists():
        raise FileNotFoundError(f"Yaw/pitch file not found: {yaw_pitch_path}")
    
    df = pd.read_csv(yaw_pitch_path)
    print(f"Loaded {len(df)} frames from {yaw_pitch_path}")
    
    # Filter frames if specified
    if args.frames is not None:
        df = df[df['frame_index'].isin(args.frames)]
        print(f"Filtered to {len(df)} specified frames")
    elif args.max_frames is not None:
        df = df.head(args.max_frames)
        print(f"Limited to first {len(df)} frames")
    
    if len(df) == 0:
        raise ValueError("No frames to visualize")
    
    # Create output directory
    output_dir = base / args.output_dir
    output_dir.mkdir(exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Visualize each frame
    save_individual = not args.no_individual
    figures = []
    
    for idx, row in df.iterrows():
        frame_idx = int(row['frame_index'])
        yaw_deg = float(row['yaw_deg'])
        pitch_deg = float(row['pitch_deg'])
        
        fig = visualize_frame(
            yaw_deg, pitch_deg, frame_idx, output_dir, save_individual,
            flip_yaw=args.flip_yaw, input_radians=args.input_radians,
        )
        figures.append(fig)
        
        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1}/{len(df)} frames...")
    
    print(f"\nVisualization complete! Generated images in: {output_dir}")
    
    # Show summary plot if not saving individual
    if args.no_individual and len(figures) > 0:
        plt.show()


if __name__ == '__main__':
    main()

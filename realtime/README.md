# Real-time gaze, GazeField lookup and head-motion realignment

Live gaze from Project Aria glasses: each stereo eye frame is split into left
and right eyes, GazeSAM segments the pupil, the pupil center is looked up in the
participant's GazeField, and the two eyes are fused by confidence (paper §3.4,
App. A.7). When the glasses shift, a short nod-and-shake head motion while
fixating one point re-estimates the translation between the current pupil
trajectory center and the GazeField template center (trajectory-center
matching, App. A.2) and applies it to the lookup.

| Script | What it does |
|---|---|
| `real_time_et_onnx_gaze_trajectory_center_matching.py` | Main real-time pipeline: GazeSAM ONNX pupil segmentation, GazeField lookup, binocular fusion, trajectory-center realignment |
| `real_time_et_cv_edge_grid_lookup.py` | Shared streaming, plotting and grid-lookup code (imported by the main script); also runs on its own with a geometry-based (edge and dark-region) pupil detector |
| `aria_rgb_gaze_to_surface_mapper.py` | Maps the live gaze estimate into a 4-AprilTag screen frame seen by the Aria RGB camera |
| `aria_live_stream_apriltag_surface.py` | Live Aria RGB + eye streaming with AprilTag surface tracking (used by the mapper) |
| `fixation_grid_interface.py` | Full-screen fixation-grid test in degrees (PyQt6) |
| `visualize_calibration_session.py`, `interactive_pupil_trajectory_click_viewer.py` | Inspect saved calibration sessions and pupil trajectories |
| `plots/` | 3D surface plots of a GazeField |

## Run

```bash
pip install -r requirements.txt
python real_time_et_onnx_gaze_trajectory_center_matching.py --interface usb \
    --left-grid-npz  path/to/left_adaptive_conv_grid_rawcoord.npz \
    --right-grid-npz path/to/right_adaptive_conv_grid_rawcoord.npz
```

The GazeField files come from `aria_gaze_capture/gazefield_run.py` (phone-guided)
or `lab_calibration/adaptive_kernel_convolution_heatmaps.py` (laboratory). The
INT8 GazeSAM model defaults to `../gazesam/models/FastSAM_s_pupil_INT8_320.onnx`;
use `--onnx-model` to change it and `--onnx-provider CUDAExecutionProvider` for
the GPU. `--help` lists every option.

Keys in the preview windows:

| Key | Action |
|---|---|
| `c` | start collecting the realignment trajectory (nod and shake while fixating) |
| `f` or `1` | finish collection and apply the estimated translation |
| `r` | reset and start a new collection |
| `Esc` | quit; logs and scatter plots are written to `--log-outdir` |

`--update_iptables` (Linux only) needs `common.py` from the Project Aria Client
SDK samples on `PYTHONPATH`.

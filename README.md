# GazeField and GazeSAM

Code for the CHI 2027 paper **GazeField: Fast In-Session Eye-Tracking Realignment for AI Glasses via Natural Head Motion and a Personalized Gaze Template**.

GazeField builds a dense, personalized map from pupil position to gaze direction for eye-tracking glasses. The user fixates one dot on a phone and slowly turns and tilts the head; the phone's face tracking supplies the head-pose labels. When the glasses later shift on the face, a brief nod-and-shake head motion estimates a translation of the map and realigns it, without repeating a multi-target calibration. GazeSAM is the quantized pupil segmenter that runs on the eye-camera stream in real time.

The code was used with Meta Project Aria (Gen 1) glasses and an iPhone with a TrueDepth camera.

## Demo

![Phone-guided GazeField generation](media/phone_guided_generation.gif)

*Phone-guided GazeField generation, 4x speed.* Top left: third-person view (hair blurred); bottom left: Aria eye-tracking cameras; middle: Aria scene (RGB) camera; right: the GazeField phone app. The participant fixates the dot on the phone and slowly turns and tilts the head while the app fills the coverage field. Full recording of three sessions: [`media/phone_guided_generation.mp4`](media/phone_guided_generation.mp4) (4:30, no audio).

## Repository layout

| Folder | What it contains | Paper |
|---|---|---|
| [`HeadPoseDistance/`](HeadPoseDistance/) | iPhone app (Swift, ARKit + TrueDepth): guided head-motion scan around a fixed dot, head pose and face distance, coverage guidance, USB link to the Mac, CalibMe marker mode | §5, App. A.5, A.9 |
| [`aria_gaze_capture/`](aria_gaze_capture/) | Mac side of the phone-guided scan: Aria RGB + eye streaming, phone link and clock sync, SAM 2 pupil tracking, per-eye labels, GazeField construction (`gazefield_run.py`) | §3.2, §5, App. A.3, A.5, A.6 |
| [`models/`](models/) | `download.sh` for the SAM 2.1 checkpoints used by `aria_gaze_capture` | §3.2 |
| [`lab_calibration/`](lab_calibration/) | Controlled-laboratory pipeline: 16-ray smooth-pursuit screen interface, VRS/stimulus time alignment, adaptive-kernel GazeField generation, ASR-inspired multi-trial fusion, polynomial baseline, scan interfaces and error heatmaps | §3.3, §4, App. A.3, A.4 |
| [`realtime/`](realtime/) | Real-time gaze on the glasses: GazeSAM ONNX pupil segmentation, GazeField lookup with binocular fusion, head-motion realignment by trajectory-center matching, AprilTag screen mapping, fixation-grid test interface | §3.4, §6, App. A.2, A.7 |
| [`gazesam/`](gazesam/) | GazeSAM: dataset preparation, FastSAM-s fine-tuning, selective INT8 post-training quantization, ONNX export, benchmarks, and the exported FP32/INT8 ONNX models | §3.4, App. A.1 |
| [`baselines/single_point/`](baselines/single_point/) | Single-point offset correction and CalibMe-style collection interfaces | §4.6, §6, App. A.10, A.11 |
| [`analysis/`](analysis/) | Scripts behind several figures and statistics (H2 scan comparison, H3 realignment, CalibMe marker errors, head-pose traces, scan icons) | §5, §6 |

Each folder has its own README or module docstrings with usage.

## Quick start

**iPhone app.** Open `HeadPoseDistance/HeadPoseDistance.xcodeproj` in Xcode, choose your own signing team, and run on an iPhone with Face ID (TrueDepth). See [`HeadPoseDistance/README.md`](HeadPoseDistance/README.md).

**Phone-guided GazeField (Mac).** Python 3.11 with the Project Aria Client SDK.

```bash
pip install -r aria_gaze_capture/requirements.txt
./models/download.sh small                                   # SAM 2.1 hiera-small checkpoint
git clone https://github.com/facebookresearch/sam2 third_party/sam2
pip install -e third_party/sam2 --no-deps

cd aria_gaze_capture
python aria_dual_stream.py --interface usb --phone-link      # the phone app starts and stops the recording
python gazefield_run.py captures/<session>                   # GazeField in captures/<session>/gazefield/
```

**Real-time gaze with GazeSAM and realignment.**

```bash
pip install -r realtime/requirements.txt
cd realtime
python real_time_et_onnx_gaze_trajectory_center_matching.py --interface usb \
    --left-grid-npz  ../aria_gaze_capture/captures/<session>/gazefield/left_adaptive_conv_grid_rawcoord.npz \
    --right-grid-npz ../aria_gaze_capture/captures/<session>/gazefield/right_adaptive_conv_grid_rawcoord.npz
```

The INT8 GazeSAM model is loaded from `gazesam/models/` by default. See [`realtime/README.md`](realtime/README.md) for the realignment keys.

## Data

No recordings, eye images, participant data or study results are included. Paths that pointed to the authors' data folders were replaced by relative placeholders (for example `data/P01_16lines/...`), and participant names in file and folder names were replaced by pseudonymous ids. Pass your own files with the command-line options.

## Citation

```bibtex
@inproceedings{zhang2027gazefield,
  title     = {GazeField: Fast In-Session Eye-Tracking Realignment for AI Glasses via Natural Head Motion and a Personalized Gaze Template},
  author    = {Zhang, Yuhong and Hu, Anthony Lei and Xu, Yuchen and Liu, Zhaoyi and Li, Jane and Luo, Haoyu and Sasubilli, Lalith Kumar Sree Datta and Wu, Ying and Cauwenberghs, Gert and Jung, Tzyy-Ping},
  booktitle = {Proceedings of the 2027 CHI Conference on Human Factors in Computing Systems},
  series    = {CHI '27},
  year      = {2027},
  publisher = {ACM},
  address   = {New York, NY, USA},
  location  = {Pittsburgh, PA, USA}
}
```

## Third-party components

- GazeSAM is fine-tuned from the [FastSAM](https://github.com/CASIA-IVA-Lab/FastSAM)-s checkpoint and trained and exported with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Pupil tracking in `aria_gaze_capture` uses [SAM 2](https://github.com/facebookresearch/sam2), installed separately into `third_party/`.
- Glasses streaming uses the [Project Aria Client SDK](https://facebookresearch.github.io/projectaria_tools/docs/ARK/sdk); `update_iptables` (Linux only) comes from `common.py` in the SDK samples.

## License

This repository is released under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0), the licence of the FastSAM and Ultralytics code that GazeSAM is trained from.

## Acknowledgments

We thank Meta Reality Labs for providing the Project Aria Gen 1 and Gen 2 glasses used in this work.

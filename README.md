# GazeField and GazeSAM

[![arXiv](https://img.shields.io/badge/arXiv-2612.34119-b31b1b.svg)](https://arxiv.org/abs/2612.34119)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

Code for the CHI 2027 paper **GazeField: Fast In-Session Eye-Tracking Realignment for AI Glasses via Natural Head Motion and a Personalized Gaze Template** ([arXiv:2612.34119](https://arxiv.org/abs/2612.34119)).

GazeField builds a dense, personalized map from pupil position to gaze direction for eye-tracking glasses. The user fixates one dot on a phone and slowly turns and tilts the head; the phone's face tracking supplies the head-pose labels. When the glasses later shift on the face, a brief nod-and-shake head motion estimates a translation of the map and realigns it, without repeating a multi-target calibration. GazeSAM is the quantized pupil segmenter that runs on the eye-camera stream in real time.

The code was used with Meta Project Aria (Gen 1) glasses and an iPhone with a TrueDepth camera.

## Demo

![Phone-guided GazeField generation](media/phone_guided_generation.gif)

*Phone-guided GazeField generation, 4x speed.* Top left: third-person view (hair blurred); bottom left: Aria eye-tracking cameras; middle: Aria scene (RGB) camera; right: the GazeField phone app. The participant fixates the dot on the phone and slowly turns and tilts the head while the app fills the coverage field. Full recording of three sessions: [`media/phone_guided_generation.mp4`](media/phone_guided_generation.mp4) (4:30, no audio).

## Idea

Most eye trackers on glasses map pupil position to gaze with a regression fitted to a few calibration targets, and that mapping breaks when the glasses move on the face. GazeField builds on three ideas.

**1. Head motion around one dot gives dense gaze labels.** When you keep looking at a fixed dot and turn your head, your eyes rotate the opposite way to stay on the dot. Every eye-camera frame of that motion is a labelled sample: the pupil position, paired with the eye-in-head gaze direction obtained from the head pose that the phone's face tracking measures. A slow outward spiral of head motion covers the field of view, and GazeField stores the samples as a dense, personalized map from pupil position to yaw and pitch (adaptive-kernel regression with a support map), instead of a global polynomial.

![Schematic: GazeField generation](media/idea_gazefield_generation.gif)

*Schematic with synthetic geometry. Left: the head turns and tilts while the eyes stay on the dot. Middle: the infrared eye-camera image; the pupil (green mask, center +) moves, and each frame is labelled with the gaze direction obtained from the head pose. Right: the labelled pupil positions (color = gaze yaw) fill the field, and the dense GazeField is built from them.*

**2. A glasses shift is approximately a translation of the pupil coordinates.** When the glasses slip, the eye camera moves with the frame, so every pupil position moves by about the same offset **t**, and gaze is recovered as **g** ≈ f(**p**′ − **t**). To estimate **t**, the user turns the head left and right and then tilts it up and down while looking at the center of the field of view. The compensatory eye motion traces a roughly cross-shaped pupil trajectory; the offset between its center and the GazeField template center is **t**. The head motion takes about 5–10 s, and the GazeField itself is reused as it is.

![Schematic: in-session realignment](media/idea_realignment.gif)

*Schematic with synthetic geometry. (1) The glasses slip down the nose. (2) The eye cameras sit on the frame, so the eye moves in the eye-camera image (dashed: before the slip), and the gaze estimate (4, red dot) moves off the target. (3) A nod-and-shake with the eyes on one point makes the pupil sweep a cross; its center (red +) against the template center (green ×) gives the shift **t**. Translating the field by **t** brings the estimate back onto the target while the glasses stay where they slipped.*

**3. GazeSAM makes it real time.** Pupil centers at run time come from GazeSAM, a learned pupil segmenter from the Segment Anything family: FastSAM-s fine-tuned on SAM 2 pupil masks, with every convolution quantized to INT8, including those in the segmentation head, and the upsampling and mask assembly kept in FP32. Each pupil center indexes the GazeField by bilinear interpolation, and the two eyes are fused by their support.

The two animations are schematics; [`media/make_idea_animations.py`](media/make_idea_animations.py) regenerates them.

## Pipeline

![GazeField workflow](media/fig_overview.png)

*End-to-end workflow (paper Fig. 1). Left: personalized GazeField generation. The user holds the phone still 30–60 cm away, keeps looking at the red dot and turns only the head; stereo pupil trajectories and 3D head pose are recorded together and turned into the GazeField. Right: in-session realignment. After the glasses shift, a left–right head turn and an up–down head tilt with the eyes on the center give the pupil trajectories whose center (red +) is matched to the template center (green ×).*

```mermaid
flowchart LR
    subgraph GEN["1 · Personalized GazeField generation"]
        direction TB
        A["iPhone app<br/>fixed dot, TrueDepth head pose"] --> C["Clock-synced head pose<br/>and eye frames"]
        B["Aria eye cameras<br/>(stereo IR)"] --> C
        C --> D["SAM 2, video mode<br/>pupil masks → pupil centers"]
        C --> E["Head pose → eye-in-head<br/>yaw / pitch labels"]
        D --> F["Adaptive-kernel regression,<br/>smoothing, multi-trial fusion"]
        E --> F
        F --> T[("GazeField template<br/>yaw, pitch, support,<br/>template center")]
    end
    subgraph RT["2 · Real-time gaze"]
        direction TB
        H["Eye frame<br/>640 → 320 px"] --> I["GazeSAM INT8<br/>pupil center"]
        I --> J["GazeField lookup<br/>bilinear, binocular fusion"]
        J --> K["Gaze yaw / pitch"]
    end
    subgraph RA["3 · In-session realignment"]
        direction TB
        M["Head turn left–right,<br/>then tilt up–down,<br/>eyes on one point"] --> N["Trajectory center vs.<br/>template center → t"]
    end
    GEN == "template" ==> RT
    RT -. "glasses shift on the face" .-> RA
    RA == "translate the field by t" ==> RT
```

**Laboratory GazeField and GazeSAM.** In the controlled-laboratory study the labels come from screen geometry instead of the phone: the head rests on a chin rest 1 m from a monitor, and the participant follows a dot along 16 radial smooth-pursuit lines. SAM 2 segments the pupils, and several trials are fused into one field.

![Laboratory GazeField generation](media/fig_generation.png)

![Real-time GazeSAM pipeline](media/fig_realtime_gazesam.png)

*Top: laboratory acquisition and GazeField generation (paper Fig. 2). Bottom: GazeSAM training and the real-time lookup, with FP32@640 and INT8@320 pupil masks side by side (paper Fig. 3).*

### GazeSAM network

![GazeSAM network architecture](media/gazesam_architecture.png)

GazeSAM keeps the FastSAM-s network (the YOLOv8s-seg architecture, 11.8 M parameters) and fine-tunes it for one class, the pupil. In the figure each block is a feature map: its height and depth grow with the spatial size (number on the slanted edge) and its width with the number of channels (number below it); arcs are concatenations. The prototypes, coefficients and mask are outputs of the released INT8 model on a synthetic eye image; [`media/make_gazesam_architecture.py`](media/make_gazesam_architecture.py) redraws the figure.

| Block | What it does | Output |
|---|---|---|
| Conv | 3×3 convolution with stride 2 on the 320 × 320 eye crop | 160² × 32 |
| Conv + C2f (three stages) | a stride-2 convolution halves the resolution, then a C2f block refines the features | 80² × 64, 40² × 128 (P3), 20² × 256 (P4) |
| Conv + C2f + SPPF | as above, then SPPF gathers context over a wider window | 10² × 512 (P5) |
| up ×2, C2f (top-down, twice) | upsample the coarser map, concatenate it with the backbone map of the same size, fuse with C2f | 20² × 256, then 40² × 128 = **P3 output** |
| Conv + C2f (bottom-up, twice) | stride-2 convolution, concatenate with the earlier map of the same size, fuse with C2f | 20² × 256 = **P4 output**, 10² × 512 = **P5 output** |
| Detection head | on each of P3, P4 and P5, three small convolution branches predict for every cell a box (4 sides, each a 16-bin distribution decoded by DFL), a pupil score and 32 mask coefficients | 40² + 20² + 10² = 2,100 candidates × 37 |
| Proto branch | from P3: 3×3 convolution, ×2 upsampling by a transposed convolution, 3×3 and 1×1 convolutions | 32 prototype masks of 80 × 80 |
| Mask assembly | for the selected candidate: σ(Σₖ cₖ Pₖ), kept inside its box and thresholded at 0.5; the centroid of the mask is the pupil center | pupil center (x, y) for the GazeField lookup |

C2f splits its channels in two, passes one half through a chain of bottlenecks (two 3×3 convolutions each, with a residual connection in the backbone) and concatenates every intermediate output before a 1×1 convolution. SPPF applies the same 5×5 max-pool three times in a row and concatenates the four maps, which widens the receptive field at little cost. In the released INT8 model every convolution is quantized, including those inside C2f, SPPF and the head (static ONNX Runtime post-training quantization, per-channel weights and per-tensor activations); the upsampling and the mask assembly run in FP32.

### Studies

The paper evaluates GazeField with 20 participants in three studies.

| Study | Question | Setup | Code |
|---|---|---|---|
| **H1** Controlled-laboratory validity | Does a dense personalized GazeField reach accuracy comparable to or better than polynomial regression, and support continuous gaze tracking? | Chin rest, 1 m monitor, 16 radial smooth-pursuit lines; fixation and smooth-pursuit tests against polynomial regression, Pupil Labs Core and Meta Aria MPS | [`lab_calibration/`](lab_calibration/) |
| **H2** Phone-based generation | With the laboratory apparatus replaced by a phone, does the GazeField keep laboratory-level accuracy on matched held-out targets and improve over a generic uncalibrated model? | Phone held still at 30–60 cm, head turns around a fixed dot; four head-motion protocols (8-spoke, spiral, Z-horizontal, Z-vertical), labels corrected for parallax and vergence | [`HeadPoseDistance/`](HeadPoseDistance/), [`aria_gaze_capture/`](aria_gaze_capture/), [`analysis/`](analysis/) |
| **H3** In-session realignment | After the glasses are displaced on the face, does head-motion realignment bring the error back toward the pre-disturbance baseline without reacquiring the GazeField? | Disturbance–realignment pairs with the H2 phone-based apparatus | [`realtime/`](realtime/), [`analysis/`](analysis/) |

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

## QR code

<img src="media/repo_qr.png" alt="QR code linking to this repository" width="200">

Scan to open this repository. For slides and posters, use [`media/repo_qr.png`](media/repo_qr.png) or the vector version, [`media/repo_qr.svg`](media/repo_qr.svg).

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
  location  = {Pittsburgh, PA, USA},
  eprint        = {2612.34119},
  archivePrefix = {arXiv},
  primaryClass  = {cs.HC},
  url           = {https://arxiv.org/abs/2612.34119}
}
```

The preprint is available on arXiv: [arXiv:2612.34119](https://arxiv.org/abs/2612.34119).

## Third-party components

- GazeSAM is fine-tuned from the [FastSAM](https://github.com/CASIA-IVA-Lab/FastSAM)-s checkpoint and trained and exported with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Pupil tracking in `aria_gaze_capture` uses [SAM 2](https://github.com/facebookresearch/sam2), installed separately into `third_party/`.
- Glasses streaming uses the [Project Aria Client SDK](https://facebookresearch.github.io/projectaria_tools/docs/ARK/sdk); `update_iptables` (Linux only) comes from `common.py` in the SDK samples.

## License

This repository is released under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0), the licence of the FastSAM and Ultralytics code that GazeSAM is trained from.

## Acknowledgments

We thank Meta Reality Labs for providing the Project Aria Gen 1 and Gen 2 glasses used in this work.

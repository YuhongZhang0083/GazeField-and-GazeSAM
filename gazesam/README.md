# GazeSAM: FastSAM-s pupil segmentation with selective INT8 post-training quantization

GazeSAM is the real-time pupil segmenter used by GazeField on the glasses (paper Section 3.4 and Appendix A.1). This folder was first developed as `aria-project-main` (L. Sasubilli); the scripts are unchanged except that absolute paths and participant names were replaced by relative paths and pseudonymous ids. Training images, labels and checkpoints are not included; the two exported ONNX models are in `models/`.

Real-time pupil segmentation for stereo eye-tracking using FastSAM-s with Selective INT8 Post-Training Quantization (PTQ).

## Overview

This project fine-tunes the [FastSAM-s](https://github.com/CASIA-IVA-Lab/FastSAM) architecture (YOLOv8-Seg, 11.8M parameters) for pupil segmentation in infrared eye-tracking images and applies Selective INT8 quantization to achieve real-time inference.

### Key Results

| Metric | v3 FP32 | v3 INT8 |
|---|---|---|
| **mIoU** | 0.613 | 0.606 |
| **Dice** | 0.746 | 0.743 |
| **Detection Recall** | 100% | 100% |
| **CPU Latency** | 47.9 ms | **23.4 ms (42.8 FPS)** |
| **GPU Latency** | — | **9.0 ms (111 FPS)** |
| **Model Size** | 47.2 MB | **12.3 MB** |

**Hardware:** AMD Ryzen 5 7235HS (4C/8T), NVIDIA RTX 3050 6GB, 32 GB DDR5

---

## Pipeline Overview

The full pipeline consists of 4 stages:

```
Stage 1: Dataset Preparation
  Raw stereo frames (1280×480) → Split L/R eye crops (640×480)
  → Teacher model auto-labels pupil masks → YOLO-format dataset

Stage 2: Fine-Tuning
  Pre-trained FastSAM-s.pt → Fine-tune on pupil dataset → best.pt

Stage 3: ONNX Export + Selective INT8 PTQ
  best.pt → best_v3_320.onnx (FP32) → best_v3_320_int8.onnx (INT8)

Stage 4: Inference
  Stereo frame → Split L/R → Run INT8 model → Pupil mask + centroid
```

---

## Training Process (Detailed)

### Architecture

![GazeSAM network](../media/gazesam_architecture.png)

The figure is drawn by [`media/make_gazesam_architecture.py`](../media/make_gazesam_architecture.py) from the released ONNX model.

- **Model:** FastSAM-s (YOLOv8-Seg Small variant)
- **Parameters:** 11,790,483 (11.8M)
- **Layers:** 261 (195 fused)
- **Input Resolution:** 640×640 (training), 320×320 (inference)
- **FLOPs:** 6.2 GFLOPs at 320×320

### Dataset

#### v3 (Multi-Subject — Current)

| Source | Folders | Stereo Frames | Crops Used |
|---|---|---|---|
| Subject-1 | 4 sessions | 13,611 | ~1,200 |
| Subject-2 | 5 sessions | 17,070 | ~1,800 |
| Subject-3 | 5 sessions | 13,141 | ~1,400 |
| Original | 1 session | 3,603 | ~400 |
| **Total** | **15** | **47,425** | **4,683 train / 818 val** |

**Labeling:** Teacher-student distillation. The FastSAM-x (68M params) teacher model was used to auto-generate segmentation masks. These masks serve as training labels for the smaller FastSAM-s student model.

**Sampling:** Stratified sampling of ~500 crops per folder, 85/15 train/val split.

### Training Configuration

```
Framework:         Ultralytics YOLOv8 (v8.0.120)
GPU:               NVIDIA GeForce RTX 3050 6GB Laptop GPU
Precision:         AMP (Automatic Mixed Precision — FP16/FP32)

Checkpoint:        Pre-trained FastSAM-s.pt (official weights)
                   All 417/417 layers transferred

Optimizer:         AdamW
  Learning Rate:   lr0 = 0.01 (initial)
  Final LR:        lrf = 0.01 (lr0 × lrf = 0.0001 at last epoch)
  Momentum:        0.937
  Weight Decay:    0.0005
  Warmup:          3 epochs (momentum warmup: 0.8, bias lr: 0.1)

Schedule:          Cosine LR decay (cos_lr=False → linear)
Epochs:            20 (max), early stopped at epoch 16 (best at epoch 11)
Early Stopping:    patience=5 (stop if no improvement for 5 epochs)
Batch Size:        16
Image Size:        640×640
Workers:           4

Augmentation:
  HSV Hue:         0.015
  HSV Saturation:  0.7
  HSV Value:       0.4
  Translation:     0.1
  Scale:           0.5
  Horizontal Flip: 0.5
  Mosaic:          1.0

Loss Weights:
  Box Loss:        7.5
  Class Loss:      0.5
  DFL Loss:        1.5
  Seg Loss:        default (mask_ratio=4, overlap_mask=True)
```

### Training Results (v3)

| Epoch | box_loss | seg_loss | mAP50 | mask-mAP50 |
|---|---|---|---|---|
| 1 | 1.312 | 2.605 | 0.895 | 0.744 |
| 3 | 1.319 | 2.401 | 0.904 | 0.783 |
| 6 | 1.246 | 2.175 | 0.923 | 0.800 |
| 7 | 1.235 | 2.248 | 0.923 | **0.814** |
| 11 (best) | 1.200 | 2.050 | 0.920 | 0.796 |
| 12 | 1.180 | 2.009 | 0.924 | 0.809 |
| 16 (stop) | — | — | 0.930 | 0.786 |

Training time: **0.728 hours** (~44 minutes)

---

## Selective INT8 PTQ

### Why "Selective"?

Standard INT8 PTQ quantizes every layer. Here only the `Conv` layers are quantized (>90% of FLOPs). In the released model that is all 76 of them, including those in the segmentation head and the prototype branch.

No other operator is quantized: the activation functions, the upsampling (including the transposed convolution in the prototype branch), the mask assembly and NMS stay in FP32.

### Quantization Formula

Each value `x ∈ ℝ` is mapped to `x_q ∈ [q_min, q_max]`:

```
x_q = clip(round(x / s) + z, q_min, q_max)

s = (max(x) - min(x)) / (q_max - q_min)      # scale
z = q_min - round(min(x) / s)                  # zero-point
```

- **INT8 weights:** q_min = -128, q_max = 127 (per output-channel)
- **UINT8 activations:** q_min = 0, q_max = 255 (per-tensor, calibrated)

### PTQ Configuration

```python
quantize_static(
    model_input="best_v3_320.onnx",
    model_output="best_v3_320_int8.onnx",
    calibration_data_reader=calib,          # 30 representative frames
    quant_format=QuantFormat.QDQ,           # QuantizeLinear/DequantizeLinear
    weight_type=QuantType.QInt8,            # Signed INT8 weights
    activation_type=QuantType.QUInt8,       # Unsigned INT8 activations
    op_types_to_quantize=['Conv'],          # ONLY Conv layers
    per_channel=True,                       # Per output-channel weight scales
)
```

**Calibration:** 30 training images resized to 320×320, normalized to [0, 1].

---

## How to Train Your Own Model

If the model doesn't work well on your eye frames, follow these steps to retrain with personalized data:

### Step 1: Prepare Your Data

Place your stereo eye-tracking frames (1280×480 JPG/PNG) in a folder:

```
/path/to/your_et_frames/
├── frame_00001.jpg
├── frame_00002.jpg
└── ...
```

### Step 2: Generate Labels

Edit `scripts/prepare_expanded_dataset.py`:

```python
# Change SOURCE_FOLDERS to point to your data
SOURCE_FOLDERS = [
    '/path/to/your_et_frames',
]

# Adjust samples per folder
SAMPLES_PER_FOLDER = 500  # More = better quality, slower
```

Run:
```bash
python scripts/prepare_expanded_dataset.py
```

This uses the existing model as a teacher to auto-label your frames. If detection quality is poor, lower `CONF = 0.1`.

### Step 3: Fine-Tune

Edit `scripts/train_expanded_v3.py`:

```python
model = YOLO('weights/FastSAM-s.pt', task='segment')  # or use existing best.pt
model.train(
    data='dataset_expanded_v3/data.yaml',
    epochs=20,
    imgsz=640,
    batch=16,         # Reduce to 8 if GPU OOM
    lr0=0.01,         # Lower to 0.001 for fine-tuning on top of existing model
    patience=5,
    device='0',       # GPU index
)
```

Run:
```bash
python scripts/train_expanded_v3.py
```

### Step 4: Export + Quantize

Edit paths in `scripts/selective_ptq_v3.py`, then:
```bash
python scripts/selective_ptq_v3.py
```

### Step 5: Test

```bash
python scripts/run_inference.py
```

---

## Repository Structure

```
gazesam/
├── README.md                              # This file
│
├── models/
│   ├── FastSAM_s_pupil_INT8_320.onnx     # Production INT8 model (12.3 MB)
│   └── FastSAM_s_pupil_FP32_320.onnx     # FP32 baseline (47.2 MB)
│
├── scripts/
│   ├── prepare_expanded_dataset.py        # Stage 1: Dataset preparation
│   ├── generate_teacher_labels.py         # Alt: Teacher label generation
│   ├── train_fastsam_s.py                 # v1 training script
│   ├── train_expanded_v3.py               # v3 training script
│   ├── selective_ptq_v3.py                # Stage 3: ONNX export + INT8 PTQ
│   ├── selective_ptq_small_320.py         # Alt: v1 PTQ script
│   ├── benchmark_v1_vs_v3.py              # Stage 4: Full benchmark
│   ├── calc_iou_v2.py                     # IoU/Dice evaluation
│   ├── run_inference.py                   # Standalone inference demo
│   └── run_fastsam_onnx_split_eyes.py     # ONNX model on the left/right halves of one stereo eye frame
```

## Requirements

```bash
pip install ultralytics onnxruntime-gpu opencv-python numpy tqdm
```

- Python 3.10+
- PyTorch 2.x with CUDA
- ONNX Runtime 1.16+
- GPU: Any CUDA-capable GPU with ≥4 GB VRAM

## Quick Start

```bash
# Clone
git clone https://github.com/YuhongZhang0083/GazeField-and-GazeSAM.git
cd GazeField-and-GazeSAM/gazesam

# Run inference on sample images
python scripts/run_inference.py
```

## License

This project builds on [FastSAM](https://github.com/CASIA-IVA-Lab/FastSAM) and [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0); the fine-tuned weights derive from the FastSAM-s checkpoint. See those repositories for their licence terms.

"""
Phase 4: Comprehensive Benchmark — v1 vs v3 Comparison
Measures: Latency, mIoU, Dice, Detection Recall, Visual Grids
"""
import os
import cv2
import time
import numpy as np
import random
import glob
from ultralytics import YOLO
import onnxruntime as ort

random.seed(42)
ARTIFACT_DIR = 'outputs'

# === Model Paths ===
MODELS = {
    'v1_fp32_pt':   ('runs/segment/pupil_small_v1/weights/best.pt', 320, 'pt'),
    'v1_int8_onnx': ('runs/segment/pupil_small_v1/weights/best_small_320_int8.onnx', 320, 'onnx'),
    'v3_fp32_pt':   ('runs/segment/pupil_expanded_v3/weights/best.pt', 320, 'pt'),
    'v3_fp32_onnx': ('runs/segment/pupil_expanded_v3/weights/best_v3_320.onnx', 320, 'onnx'),
    'v3_int8_onnx': ('runs/segment/pupil_expanded_v3/weights/best_v3_320_int8.onnx', 320, 'onnx'),
}

# === 1. LATENCY BENCHMARK (Raw ONNX Runtime @320) ===
print("=" * 60)
print("LATENCY BENCHMARK (100 runs, 20 warmup)")
print("=" * 60)

dummy = np.random.rand(1, 3, 320, 320).astype(np.float32)

onnx_models = {
    'v1 FP32 ONNX @320 CPU': 'runs/segment/pupil_small_v1/weights/best_320.onnx',
    'v1 INT8 ONNX @320 CPU': 'runs/segment/pupil_small_v1/weights/best_small_320_int8.onnx',
    'v3 FP32 ONNX @320 CPU': 'runs/segment/pupil_expanded_v3/weights/best_v3_320.onnx',
    'v3 INT8 ONNX @320 CPU': 'runs/segment/pupil_expanded_v3/weights/best_v3_320_int8.onnx',
}

latency_results = {}
for name, path in onnx_models.items():
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    input_name = sess.get_inputs()[0].name
    # Warmup
    for _ in range(20):
        sess.run(None, {input_name: dummy})
    # Benchmark
    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        sess.run(None, {input_name: dummy})
        times.append((time.perf_counter() - t0) * 1000)
    avg = np.mean(times)
    latency_results[name] = avg
    print(f"  {name}: {avg:.1f} ms ({1000/avg:.1f} FPS)")

# GPU benchmark
onnx_gpu = {
    'v1 INT8 ONNX @320 GPU': 'runs/segment/pupil_small_v1/weights/best_small_320_int8.onnx',
    'v3 INT8 ONNX @320 GPU': 'runs/segment/pupil_expanded_v3/weights/best_v3_320_int8.onnx',
}
for name, path in onnx_gpu.items():
    try:
        sess = ort.InferenceSession(path, providers=['CUDAExecutionProvider'])
        input_name = sess.get_inputs()[0].name
        for _ in range(20):
            sess.run(None, {input_name: dummy})
        times = []
        for _ in range(100):
            t0 = time.perf_counter()
            sess.run(None, {input_name: dummy})
            times.append((time.perf_counter() - t0) * 1000)
        avg = np.mean(times)
        latency_results[name] = avg
        print(f"  {name}: {avg:.1f} ms ({1000/avg:.1f} FPS)")
    except Exception as e:
        print(f"  {name}: GPU unavailable ({e})")

# === 2. mIoU & DICE on Validation Set ===
print("\n" + "=" * 60)
print("mIoU & DICE on v3 Validation Set")
print("=" * 60)

VAL_DIR = 'dataset_expanded_v3/images/val'
LBL_DIR = 'dataset_expanded_v3/labels/val'

val_imgs = sorted(glob.glob(os.path.join(VAL_DIR, '*.jpg')))
sample = random.sample(val_imgs, min(200, len(val_imgs)))

def get_gt_mask(img_path, h, w):
    base = os.path.splitext(os.path.basename(img_path))[0]
    lbl = os.path.join(LBL_DIR, base + '.txt')
    mask = np.zeros((h, w), dtype=np.uint8)
    if os.path.exists(lbl):
        with open(lbl) as f:
            for line in f:
                parts = list(map(float, line.strip().split()))
                if len(parts) > 1:
                    pts = np.array(parts[1:]).reshape(-1, 2)
                    pts[:, 0] *= w; pts[:, 1] *= h
                    cv2.fillPoly(mask, [pts.astype(np.int32)], 1)
    return mask

eval_models = {
    'v1 FP32 @320': ('runs/segment/pupil_small_v1/weights/best.pt', 320),
    'v1 INT8 @320': ('runs/segment/pupil_small_v1/weights/best_small_320_int8.onnx', 320),
    'v3 FP32 @320': ('runs/segment/pupil_expanded_v3/weights/best.pt', 320),
    'v3 INT8 @320': ('runs/segment/pupil_expanded_v3/weights/best_v3_320_int8.onnx', 320),
}

metric_results = {}
for name, (path, size) in eval_models.items():
    model = YOLO(path, task='segment')
    ious, dices = [], []
    detected = 0
    
    for img_path in sample:
        img = cv2.imread(img_path)
        if img is None: continue
        h, w = img.shape[:2]
        gt = get_gt_mask(img_path, h, w)
        
        res = model.predict(img, imgsz=size, verbose=False, device='cpu', conf=0.1)
        pred = np.zeros((h, w), dtype=np.uint8)
        
        if res[0].masks is not None and len(res[0].masks) > 0:
            best_idx = res[0].boxes.conf.argmax().item()
            poly = res[0].masks.xy[best_idx]
            if len(poly) >= 3:
                cv2.fillPoly(pred, [poly.astype(np.int32)], 1)
                detected += 1
        
        inter = np.logical_and(gt, pred).sum()
        union = np.logical_or(gt, pred).sum()
        
        if gt.sum() == 0 and pred.sum() == 0:
            iou = 1.0
        elif union == 0:
            iou = 0.0
        else:
            iou = inter / union
        
        dice = 2 * inter / (gt.sum() + pred.sum()) if (gt.sum() + pred.sum()) > 0 else 1.0
        ious.append(iou)
        dices.append(dice)
    
    recall = detected / len(sample) * 100
    metric_results[name] = {
        'mIoU': np.mean(ious),
        'Dice': np.mean(dices),
        'Recall': recall,
    }
    print(f"  {name}: mIoU={np.mean(ious):.4f}, Dice={np.mean(dices):.4f}, Recall={recall:.1f}%")

# === 3. VISUAL: Stereo Detection Grids per Subject ===
print("\n" + "=" * 60)
print("VISUAL: Stereo Detection Grids")
print("=" * 60)

v3_model = YOLO('runs/segment/pupil_expanded_v3/weights/best.pt', task='segment')

subject_folders = {
    'P01': 'P01_1_et_frames',
    'P05': 'P05_1_et_frames',
    'P06': 'P06_1_et_frames',
}

def detect_stereo(model, img_path, imgsz=640):
    stereo = cv2.imread(img_path)
    h, w = stereo.shape[:2]
    mid = w // 2
    overlay = stereo.copy()
    
    for side, x_off, color in [('L', 0, (0,255,0)), ('R', mid, (0,255,255))]:
        crop = stereo[:, x_off:x_off+mid]
        res = model.predict(crop, imgsz=imgsz, verbose=False, device='cpu', conf=0.10)
        if res[0].masks is not None and len(res[0].masks) > 0:
            best = res[0].boxes.conf.argmax().item()
            poly = res[0].masks.xy[best]
            if len(poly) >= 3:
                pts = poly.astype(np.int32)
                mask = np.zeros((h, mid), dtype=np.uint8)
                cv2.fillPoly(mask, [pts], 1)
                overlay[:, x_off:x_off+mid][mask == 1] = (
                    overlay[:, x_off:x_off+mid][mask == 1] * 0.4 + np.array(color) * 0.6
                ).astype(np.uint8)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay[:, x_off:x_off+mid], contours, -1, color, 2)
    
    cv2.line(overlay, (mid, 0), (mid, h), (255,255,255), 1)
    return overlay

for subj, folder in subject_folders.items():
    all_imgs = sorted(glob.glob(os.path.join(folder, '*.jpg')))
    selected = random.sample(all_imgs, min(4, len(all_imgs)))
    
    rows = []
    for img_path in selected:
        overlay = detect_stereo(v3_model, img_path, imgsz=640)
        h_target = 180
        resized = cv2.resize(overlay, (int(h_target * overlay.shape[1] / overlay.shape[0]), h_target))
        rows.append(resized)
    
    grid = np.vstack(rows)
    title = np.zeros((30, grid.shape[1], 3), dtype=np.uint8)
    cv2.putText(title, f'v3 Model | Subject: {subj} | Green=L Yellow=R',
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    grid = np.vstack([title, grid])
    
    out_path = os.path.join(ARTIFACT_DIR, f'v3_stereo_{subj.lower()}.png')
    cv2.imwrite(out_path, grid)
    print(f"  Saved: {out_path}")

# === 4. Save Results Summary ===
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

with open(os.path.join(ARTIFACT_DIR, 'benchmark_v1_vs_v3.txt'), 'w') as f:
    f.write("=== LATENCY (ms) ===\n")
    for k, v in latency_results.items():
        f.write(f"{k}: {v:.1f} ms\n")
    f.write("\n=== METRICS ===\n")
    for k, v in metric_results.items():
        f.write(f"{k}: mIoU={v['mIoU']:.4f}, Dice={v['Dice']:.4f}, Recall={v['Recall']:.1f}%\n")

print("All benchmarks complete!")

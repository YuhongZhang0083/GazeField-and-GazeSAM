"""
Compute IOU and Accuracy for to report.
"""
from ultralytics import YOLO
import cv2
import numpy as np
import os
import glob
import random

DIR = 'dataset_pupil_raw_v2/images/val'
LDIR = 'dataset_pupil_raw_v2/labels/val'

all_imgs = sorted(glob.glob(os.path.join(DIR, '*.jpg'))) + sorted(glob.glob(os.path.join(DIR, '*.png')))
random.seed(42)
selected = random.sample(all_imgs, min(200, len(all_imgs)))

models = {
    "FastSAM-s FP32 PT @320 (CPU)": ("runs/segment/pupil_small_v1/weights/best.pt", 320),
    "FastSAM-s FP32 ONNX @320 (CPU)": ("runs/segment/pupil_small_v1/weights/best_320.onnx", 320),
    "FastSAM-s INT8 ONNX @320 (CPU)": ("runs/segment/pupil_small_v1/weights/best_small_320_int8.onnx", 320),
}

def get_gt_mask(img_path, h, w):
    base = os.path.basename(img_path)
    lbl_path = os.path.join(LDIR, os.path.splitext(base)[0] + '.txt')
    mask = np.zeros((h, w), dtype=np.uint8)
    if os.path.exists(lbl_path):
        with open(lbl_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = list(map(float, line.strip().split()))
                if len(parts) > 1:
                    pts = np.array(parts[1:]).reshape(-1, 2)
                    pts[:, 0] *= w
                    pts[:, 1] *= h
                    pts = pts.astype(np.int32)
                    cv2.fillPoly(mask, [pts], 1)
    return mask

print("Computing IOU & Accuracy...")
for name, (path, size) in models.items():
    model = YOLO(path, task='segment')
    ious = []
    accs = []
    
    for img_path in selected:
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
            
        inter = np.logical_and(gt, pred).sum()
        union = np.logical_or(gt, pred).sum()
        
        correct = (gt == pred).sum()
        total = h * w
        
        if gt.sum() == 0 and pred.sum() == 0:
            iou = 1.0
        elif union == 0:
            iou = 0.0
        else:
            iou = inter / union
            
        ious.append(iou)
        accs.append(correct / total)
        
    print(f"{name}: IOU = {np.mean(ious):.4f}, Acc = {np.mean(accs):.4f}")

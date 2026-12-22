"""
FastSAM-s Pupil Segmentation — INT8 @320 Inference Demo
Requirements: pip install onnxruntime opencv-python numpy ultralytics
"""
import os
import cv2
import numpy as np
from ultralytics import YOLO

# === Configuration ===
MODEL_PATH = "models/FastSAM_s_pupil_INT8_320.onnx"   # INT8 quantized model
IMGSZ = 320                                      # Input resolution
CONF = 0.10                                      # Confidence threshold
SAMPLE_DIR = "sample_images"                      # Folder with sample stereo frames

def run_single_crop(model, crop_img):
    """Run inference on a single eye crop. Returns mask overlay."""
    results = model.predict(crop_img, imgsz=IMGSZ, conf=CONF, verbose=False)
    overlay = crop_img.copy()
    
    if results[0].masks is not None and len(results[0].masks) > 0:
        # Take highest-confidence detection
        best_idx = results[0].boxes.conf.argmax().item()
        poly = results[0].masks.xy[best_idx].astype(np.int32)
        conf = results[0].boxes.conf[best_idx].item()
        
        if len(poly) >= 3:
            mask = np.zeros(crop_img.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [poly], 1)
            overlay[mask == 1] = (overlay[mask == 1] * 0.4 + np.array([0, 255, 0]) * 0.6).astype(np.uint8)
            cv2.drawContours(overlay, [poly], -1, (0, 255, 0), 2)
            
            # Compute centroid
            M = cv2.moments(poly)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.circle(overlay, (cx, cy), 4, (0, 0, 255), -1)
                return overlay, (cx, cy), conf
    
    return overlay, None, 0.0

def process_stereo_frame(model, stereo_img):
    """Split stereo frame (1280x480) into L/R crops and detect pupils."""
    h, w = stereo_img.shape[:2]
    mid = w // 2
    
    left_crop = stereo_img[:, :mid]
    right_crop = stereo_img[:, mid:]
    
    left_overlay, left_center, left_conf = run_single_crop(model, left_crop)
    right_overlay, right_center, right_conf = run_single_crop(model, right_crop)
    
    # Composite back
    result = np.hstack([left_overlay, right_overlay])
    cv2.line(result, (mid, 0), (mid, h), (255, 255, 255), 1)
    
    return result, {
        "left_pupil": left_center,
        "left_conf": left_conf,
        "right_pupil": right_center,
        "right_conf": right_conf,
    }

# === Main ===
if __name__ == "__main__":
    import time
    
    print(f"Loading model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH, task="segment")
    
    # Process sample images
    sample_files = sorted([
        f for f in os.listdir(SAMPLE_DIR)
        if f.endswith((".jpg", ".png"))
    ])
    
    print(f"Found {len(sample_files)} sample images\n")
    
    for fname in sample_files:
        img = cv2.imread(os.path.join(SAMPLE_DIR, fname))
        if img is None:
            continue
        
        t0 = time.perf_counter()
        result, info = process_stereo_frame(model, img)
        elapsed = (time.perf_counter() - t0) * 1000
        
        print(f"{fname}:")
        print(f"  Left pupil:  {info['left_pupil']}  (conf={info['left_conf']:.2f})")
        print(f"  Right pupil: {info['right_pupil']} (conf={info['right_conf']:.2f})")
        print(f"  Inference:   {elapsed:.1f} ms\n")
        
        # Save result
        out_path = os.path.join(SAMPLE_DIR, f"result_{fname}")
        cv2.imwrite(out_path, result)
    
    print("Results saved to sample_images/result_*.jpg")

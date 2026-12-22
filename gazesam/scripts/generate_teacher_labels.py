import os
import cv2
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm

# Configuration
TEACHER_MODEL = 'runs/segment/pupil_raw_v2/weights/best.pt'
DATASET_DIR = 'data/et_images'
OUTPUT_ROOT = 'dataset_qat_distill'
NUM_IMAGES = 2000
IMGSZ = 640

# Create YOLO folders
IMG_DIR = os.path.join(OUTPUT_ROOT, 'images/train')
LBL_DIR = os.path.join(OUTPUT_ROOT, 'labels/train')
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(LBL_DIR, exist_ok=True)

print(f"Loading Teacher Model: {TEACHER_MODEL}")
model = YOLO(TEACHER_MODEL, task='segment')

# Initialize CLAHE (Teacher needs consistency)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

# Get images
img_paths = sorted([os.path.join(DATASET_DIR, f) for f in os.listdir(DATASET_DIR) 
                    if f.endswith(('.png', '.jpg')) and not f.startswith('._')])[:NUM_IMAGES]

def save_yolo_label(masks, label_path):
    with open(label_path, 'w') as f:
        for mask in masks:
            # Mask is [H, W] binary
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            
            # Use largest contour
            c = max(contours, key=cv2.contourArea)
            if cv2.contourArea(c) < 100:
                continue
                
            # Normalize coordinates [0, 1]
            h, w = mask.shape
            line = "0" # Class 0: Pupil
            for pt in c:
                nx = pt[0][0] / w
                ny = pt[0][1] / h
                line += f" {nx:.6f} {ny:.6f}"
            f.write(line + '\n')

print(f"Generating labels. Goal: {NUM_IMAGES} frames with detections...")
saved_count = 0
for img_path in tqdm(img_paths):
    if saved_count >= NUM_IMAGES:
        break
        
    img = cv2.imread(img_path)
    if img is None: continue
    
    h_orig, w_orig = img.shape[:2]
    half_w = w_orig // 2
    
    # Split stereo
    left_crop = img[:, :half_w]
    right_crop = img[:, half_w:]
    
    detected_this_frame = False
    for side, crop in [('L', left_crop), ('R', right_crop)]:
        # Normalization for teacher
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        norm = clahe.apply(gray)
        norm_bgr = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)
        
        # Predict
        results = model.predict(source=norm_bgr, imgsz=IMGSZ, conf=0.5, verbose=False)
        
        if results and len(results) > 0 and results[0].masks is not None:
            masks = results[0].masks.data.cpu().numpy()
            
            # Check if any mask is substantial
            valid_masks = []
            for m in masks:
                if np.sum(m) > 100: # Min pixel count
                    valid_masks.append(m)
            
            if valid_masks:
                # Save image
                fname = os.path.basename(img_path).replace('.', f'_{side}.')
                target_img_path = os.path.join(IMG_DIR, fname)
                cv2.imwrite(target_img_path, crop)
                
                # Save label
                lbl_name = fname.rsplit('.', 1)[0] + '.txt'
                target_lbl_path = os.path.join(LBL_DIR, lbl_name)
                save_yolo_label(valid_masks, target_lbl_path)
                detected_this_frame = True

    if detected_this_frame:
        saved_count += 1

print(f"Distillation dataset ready at {OUTPUT_ROOT} with {saved_count} frames.")

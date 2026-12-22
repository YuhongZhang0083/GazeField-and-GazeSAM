"""
Prepare Expanded Multi-Subject Dataset (v3)
- Scans all 14 new folders + original et_images
- Splits stereo frames into L/R eye crops
- Auto-labels with teacher model (FastSAM-s v1 fine-tuned, which was itself distilled from FastSAM-x)
- Stratified sampling: ~500 crops per folder for training
- 85/15 train/val split
"""
import os
import cv2
import numpy as np
import random
from ultralytics import YOLO
from tqdm import tqdm

random.seed(42)

# ---- Configuration ----
TEACHER_MODEL = 'runs/segment/pupil_small_v1/weights/best.pt'
OUTPUT_ROOT = 'dataset_expanded_v3'
IMGSZ = 640
CONF = 0.3
SAMPLES_PER_FOLDER = 500  # ~500 crops per folder → ~7500 train + ~1300 val total
VAL_RATIO = 0.15

# All source folders
SOURCE_FOLDERS = [
    'data/et_images',
    'P01_1_et_frames',
    'P01_2_et_frames',
    'P01_3_et_frames',
    'P01_4_et_frames',
    'P05_1_et_frames',
    'P05_2_et_frames',
    'P05_3_et_frames',
    'P05_4_et_frames',
    'P05_5_et_frames',
    'P06_1_et_frames',
    'P06_2_et_frames',
    'P06_3_et_frames',
    'P06_4_et_frames',
    'P06_5_et_frames',
]

# Create output dirs
for split in ['train', 'val']:
    os.makedirs(os.path.join(OUTPUT_ROOT, f'images/{split}'), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_ROOT, f'labels/{split}'), exist_ok=True)

print(f"Loading Teacher Model: {TEACHER_MODEL}")
model = YOLO(TEACHER_MODEL, task='segment')

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def save_yolo_label(masks, label_path):
    with open(label_path, 'w') as f:
        for mask in masks:
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            c = max(contours, key=cv2.contourArea)
            if cv2.contourArea(c) < 100:
                continue
            h, w = mask.shape
            line = "0"
            for pt in c:
                nx = pt[0][0] / w
                ny = pt[0][1] / h
                line += f" {nx:.6f} {ny:.6f}"
            f.write(line + '\n')

total_train = 0
total_val = 0
total_skipped = 0

for folder in SOURCE_FOLDERS:
    folder_name = os.path.basename(folder)
    print(f"\n{'='*60}")
    print(f"Processing: {folder_name}")
    
    all_imgs = sorted([
        os.path.join(folder, f) for f in os.listdir(folder)
        if f.endswith(('.png', '.jpg')) and not f.startswith('._')
    ])
    
    # Subsample stereo frames
    n_stereo = min(SAMPLES_PER_FOLDER // 2, len(all_imgs))  # Each stereo -> 2 crops
    sampled = random.sample(all_imgs, n_stereo)
    
    folder_crops = []  # Collect (img_crop, label_data) pairs
    
    for img_path in tqdm(sampled, desc=f"  {folder_name}"):
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        h_orig, w_orig = img.shape[:2]
        half_w = w_orig // 2
        
        left_crop = img[:, :half_w]
        right_crop = img[:, half_w:]
        
        for side, crop in [('L', left_crop), ('R', right_crop)]:
            # CLAHE normalization for teacher consistency
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            norm = clahe.apply(gray)
            norm_bgr = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)
            
            results = model.predict(source=norm_bgr, imgsz=IMGSZ, conf=CONF, verbose=False)
            
            if results and len(results) > 0 and results[0].masks is not None:
                masks = results[0].masks.data.cpu().numpy()
                valid_masks = [m for m in masks if np.sum(m) > 100]
                
                if valid_masks:
                    base = os.path.splitext(os.path.basename(img_path))[0]
                    fname = f"{folder_name}_{base}_{side}.jpg"
                    folder_crops.append((crop, valid_masks, fname))
    
    # Split this folder's crops into train/val
    random.shuffle(folder_crops)
    n_val = max(1, int(len(folder_crops) * VAL_RATIO))
    val_crops = folder_crops[:n_val]
    train_crops = folder_crops[n_val:]
    
    for split, crops in [('train', train_crops), ('val', val_crops)]:
        for crop_img, valid_masks, fname in crops:
            img_path_out = os.path.join(OUTPUT_ROOT, f'images/{split}', fname)
            lbl_path_out = os.path.join(OUTPUT_ROOT, f'labels/{split}', fname.rsplit('.', 1)[0] + '.txt')
            cv2.imwrite(img_path_out, crop_img)
            save_yolo_label(valid_masks, lbl_path_out)
    
    total_train += len(train_crops)
    total_val += len(val_crops)
    total_skipped += (n_stereo * 2 - len(folder_crops))
    
    print(f"  → {len(train_crops)} train, {len(val_crops)} val, {n_stereo*2 - len(folder_crops)} skipped (no detection)")

# Create data.yaml
yaml_content = f"""path: {OUTPUT_ROOT}
train: images/train
val: images/val

names:
  0: pupil
"""
with open(os.path.join(OUTPUT_ROOT, 'data.yaml'), 'w') as f:
    f.write(yaml_content)

print(f"\n{'='*60}")
print(f"Dataset ready at {OUTPUT_ROOT}")
print(f"  Train: {total_train} crops")
print(f"  Val:   {total_val} crops")
print(f"  Skipped (no detection): {total_skipped}")
print(f"  data.yaml created")

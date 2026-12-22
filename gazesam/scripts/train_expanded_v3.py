"""
Phase 2: Fine-Tune FastSAM-s on Expanded Multi-Subject Dataset (v3)
"""
from ultralytics import YOLO

print("Loading pre-trained FastSAM-s...")
model = YOLO('weights/FastSAM-s.pt', task='segment')

print("Starting training on expanded v3 dataset...")
model.train(
    data='dataset_expanded_v3/data.yaml',
    epochs=20,
    imgsz=640,
    project='runs/segment',
    name='pupil_expanded_v3',
    device='0',
    batch=16,
    verbose=True,
    workers=4,
    lr0=0.01,
    patience=5,   # Early stopping if no improvement for 5 epochs
)
print("V3 training complete!")

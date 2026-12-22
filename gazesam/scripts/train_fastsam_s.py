from ultralytics import YOLO

print("Loading FastSAM-s model for high-speed fine-tuning...")
model = YOLO('weights/FastSAM-s.pt', task='segment')

print("Starting training on v2 dataset (Small architecture, imgsz=640)...")
model.train(
    data='dataset_pupil_raw_v2/data.yaml', 
    epochs=15, # Shorter epochs for initial speed validation
    imgsz=640,
    project='runs/segment',
    name='pupil_small_v1',
    device='0',
    batch=16, # S model can handle larger batches
    verbose=True,
    workers=4,
    lr0=0.01,
)
print("Small model training complete!")

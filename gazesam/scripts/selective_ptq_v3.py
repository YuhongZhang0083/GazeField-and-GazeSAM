"""
Phase 3: Export v3 model to ONNX and apply Selective INT8 PTQ
"""
import os
import cv2
import numpy as np
from ultralytics import YOLO

# Step 1: Export to ONNX @320
V3_MODEL = 'runs/segment/pupil_expanded_v3/weights/best.pt'
V3_ONNX = 'runs/segment/pupil_expanded_v3/weights/best_v3_320.onnx'
V3_INT8 = 'runs/segment/pupil_expanded_v3/weights/best_v3_320_int8.onnx'

print("=== Step 1: Export to ONNX @320 ===")
model = YOLO(V3_MODEL, task='segment')
model.export(format='onnx', imgsz=320, opset=13, simplify=True)

# The export saves next to the .pt file, rename it
exported = V3_MODEL.replace('.pt', '.onnx')
os.rename(exported, V3_ONNX)
print(f"Exported: {V3_ONNX} ({os.path.getsize(V3_ONNX)/1e6:.1f} MB)")

# Step 2: Selective INT8 PTQ (Conv-only)
print("\n=== Step 2: Selective INT8 PTQ ===")
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType

# Calibration data from expanded dataset
CAL_DIR = 'dataset_expanded_v3/images/train'

class CalibReader(CalibrationDataReader):
    def __init__(self, cal_dir, n=30, size=320):
        self.data = []
        files = sorted([os.path.join(cal_dir, f) for f in os.listdir(cal_dir) if f.endswith('.jpg')])[:n]
        for f in files:
            img = cv2.imread(f)
            img = cv2.resize(img, (size, size))
            img = img.astype(np.float32) / 255.0
            img = np.transpose(img, (2, 0, 1))
            img = np.expand_dims(img, axis=0)
            self.data.append({'images': img})
        self.idx = 0
    
    def get_next(self):
        if self.idx >= len(self.data):
            return None
        result = self.data[self.idx]
        self.idx += 1
        return result

calib = CalibReader(CAL_DIR, n=30, size=320)

quantize_static(
    model_input=V3_ONNX,
    model_output=V3_INT8,
    calibration_data_reader=calib,
    quant_format=ort.quantization.QuantFormat.QDQ,
    weight_type=QuantType.QInt8,
    activation_type=QuantType.QUInt8,
    op_types_to_quantize=['Conv'],
    per_channel=True,
)

print(f"INT8 model saved: {V3_INT8} ({os.path.getsize(V3_INT8)/1e6:.1f} MB)")
print("Phase 3 complete!")

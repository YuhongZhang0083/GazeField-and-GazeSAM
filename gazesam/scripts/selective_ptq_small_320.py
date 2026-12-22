#!/usr/bin/env python3
import os, sys, time, cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    quantize_static,
    CalibrationDataReader,
    QuantType,
    QuantFormat,
)

# Target the newly exported 320px model
model_dir = "runs/segment/pupil_small_v1/weights"
onnx_exported_path = os.path.join(model_dir, "best_320.onnx")
int8_model_path = os.path.join(model_dir, "best_small_320_int8.onnx")
dataset_path = "data/et_images"
IMGSZ          = 320 # Use 320 consistently
NUM_CALIB      = 30

class CalibReader(CalibrationDataReader):
    def __init__(self, calib_dir, input_name, imgsz, max_imgs):
        self.input_name = input_name
        self.imgsz = imgsz
        self.paths = [
            os.path.join(calib_dir, f)
            for f in sorted(os.listdir(calib_dir))
            if f.endswith(('.png','.jpg')) and not f.startswith('._')
        ][:max_imgs]
        self.idx = 0
        print(f"  Calibration images: {len(self.paths)}")

    def get_next(self):
        if self.idx >= len(self.paths):
            return None
        img = cv2.imread(self.paths[self.idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.imgsz, self.imgsz))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))[np.newaxis]
        self.idx += 1
        return {self.input_name: img}

    def rewind(self):
        self.idx = 0

print("Starting Selective 320px PTQ on Small Model...")
sess = ort.InferenceSession(onnx_exported_path, providers=['CPUExecutionProvider'])
input_name = sess.get_inputs()[0].name
del sess

# 2. Setup Calibration Data Reader
reader = CalibReader(dataset_path, input_name, IMGSZ, NUM_CALIB)

# 3. Perform Static Selective Quantization
print("Quantizing Conv layers to INT8 (Selective Small 320)...")
quantize_static(
    model_input=onnx_exported_path,
    model_output=int8_model_path,
    calibration_data_reader=reader,
    quant_format=QuantFormat.QDQ,
    per_channel=True,
    weight_type=QuantType.QInt8,
    activation_type=QuantType.QUInt8,
    op_types_to_quantize=['Conv'],
)

fp32_sz = os.path.getsize(onnx_exported_path) / 1e6
int8_sz = os.path.getsize(int8_model_path) / 1e6
print(f"FP32 (320) Size: {fp32_sz:.1f} MB")
print(f"INT8 (320) Small Size: {int8_sz:.1f} MB")

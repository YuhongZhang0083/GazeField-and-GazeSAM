#!/usr/bin/env python3
"""Run the FastSAM pupil ONNX model on left/right image halves.

Pipeline:
1. Load a full stereo image.
2. Split it into left and right halves using the current image width.
3. Resize each half to 320x320.
4. Run the ONNX model separately on each half.
5. Save raw outputs and a JSON summary.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image


MODEL_INPUT_SIZE = 320


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=script_dir.parent / "models" / "FastSAM_s_pupil_INT8_320.onnx",
        help="Path to the ONNX model.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to the full input image.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "onnx_eye_outputs",
        help="Directory for resized eye crops, raw outputs, and summary JSON.",
    )
    parser.add_argument(
        "--provider",
        default="CPUExecutionProvider",
        help="Preferred ONNX Runtime provider. Falls back to CPU if unavailable.",
    )
    return parser.parse_args()


def get_resample_mode() -> int:
    try:
        return Image.Resampling.BILINEAR
    except AttributeError:
        return Image.BILINEAR


def split_stereo_image(image: Image.Image) -> Dict[str, Image.Image]:
    width, height = image.size
    if width < 2:
        raise ValueError(f"Image width must be >= 2, got {width}.")

    mid = width // 2
    return {
        "left": image.crop((0, 0, mid, height)),
        "right": image.crop((mid, 0, width, height)),
    }


def preprocess_eye(eye_image: Image.Image) -> Tuple[np.ndarray, Image.Image]:
    resized = eye_image.resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), get_resample_mode())
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]
    return arr, resized


def select_providers(preferred_provider: str) -> List[str]:
    available = ort.get_available_providers()
    if preferred_provider in available:
        return [preferred_provider]
    if "CPUExecutionProvider" in available:
        return ["CPUExecutionProvider"]
    raise RuntimeError(
        f"No supported providers found. Requested {preferred_provider!r}, "
        f"available: {available}"
    )


def array_info(arr: np.ndarray) -> Dict[str, object]:
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    providers = select_providers(args.provider)
    session = ort.InferenceSession(str(args.model), providers=providers)
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()

    image = Image.open(args.image).convert("RGB")
    width, height = image.size
    eye_images = split_stereo_image(image)

    summary: Dict[str, object] = {
        "model_path": str(args.model.resolve()),
        "image_path": str(args.image.resolve()),
        "original_image_size": {"width": width, "height": height},
        "providers": providers,
        "model_signature": {
            "input": {
                "name": input_meta.name,
                "type": input_meta.type,
                "shape": input_meta.shape,
            },
            "outputs": [
                {"name": out.name, "type": out.type, "shape": out.shape}
                for out in output_meta
            ],
        },
        "eyes": {},
    }

    mid = width // 2
    eye_mappings = {
        "left": {
            "x_scale_to_full_image": mid / float(MODEL_INPUT_SIZE),
            "x_offset_in_full_image": 0.0,
            "y_scale_to_full_image": height / float(MODEL_INPUT_SIZE),
            "y_offset_in_full_image": 0.0,
        },
        "right": {
            "x_scale_to_full_image": (width - mid) / float(MODEL_INPUT_SIZE),
            "x_offset_in_full_image": float(mid),
            "y_scale_to_full_image": height / float(MODEL_INPUT_SIZE),
            "y_offset_in_full_image": 0.0,
        },
    }

    frame_inference_start = time.perf_counter()
    frame_inference_ms = 0.0

    for eye_name, eye_image in eye_images.items():
        model_input, resized_eye = preprocess_eye(eye_image)
        inference_start = time.perf_counter()
        outputs = session.run(None, {input_meta.name: model_input})
        inference_ms = (time.perf_counter() - inference_start) * 1000.0
        frame_inference_ms += inference_ms

        resized_path = args.output_dir / f"{eye_name}_320.png"
        npz_path = args.output_dir / f"{eye_name}_outputs.npz"
        resized_eye.save(resized_path)
        np.savez(npz_path, **{meta.name: out for meta, out in zip(output_meta, outputs)})

        eye_width, eye_height = eye_image.size
        summary["eyes"][eye_name] = {
            "crop_box_xyxy": [0, 0, mid, height] if eye_name == "left" else [mid, 0, width, height],
            "original_eye_size": {"width": eye_width, "height": eye_height},
            "resized_eye_path": str(resized_path.resolve()),
            "raw_outputs_path": str(npz_path.resolve()),
            "coordinate_mapping_to_full_image": eye_mappings[eye_name],
            "inference_time_ms": round(inference_ms, 3),
            "input_tensor": array_info(model_input),
            "outputs": {
                meta.name: array_info(out) for meta, out in zip(output_meta, outputs)
            },
        }

        print(
            f"{eye_name}: {inference_ms:.3f} ms, input {tuple(model_input.shape)} -> "
            f"{', '.join(f'{meta.name} {tuple(out.shape)}' for meta, out in zip(output_meta, outputs))}"
        )

    total_frame_wall_ms = (time.perf_counter() - frame_inference_start) * 1000.0
    summary["frame_inference_time_ms"] = round(frame_inference_ms, 3)
    summary["frame_total_runtime_ms"] = round(total_frame_wall_ms, 3)

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved outputs to {args.output_dir}")
    print(f"Saved summary to {summary_path}")
    print(f"frame inference: {frame_inference_ms:.3f} ms")
    print(f"frame total runtime: {total_frame_wall_ms:.3f} ms")


if __name__ == "__main__":
    main()

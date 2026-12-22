#!/usr/bin/env python3
# Real-time ET gaze via ONNX pupil segmentation + fast trajectory-center calibration + grid lookup.

import argparse
import json
import os
import sys
import threading
import time
import traceback
from collections import deque
from queue import Empty, Queue

import cv2
import numpy as np
import onnxruntime as ort

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import real_time_et_cv_edge_grid_lookup as base


aria = base.aria
_dbg_log = base._dbg_log
_draw_cross = base._draw_cross
render_gaze_plot = base.render_gaze_plot
update_iptables = base.update_iptables

THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def normalize_eye_selection(value: str) -> str:
    token = str(value).strip().upper()
    aliases = {
        "L": "L",
        "LEFT": "L",
        "R": "R",
        "RIGHT": "R",
        "LR": "LR",
        "RL": "LR",
        "BOTH": "LR",
    }
    if token not in aliases:
        raise ValueError(f"Unsupported eye selection '{value}'. Use L, R, or LR.")
    return aliases[token]


def eye_selection_to_names(value: str):
    selection = normalize_eye_selection(value)
    if selection == "L":
        return ("left",)
    if selection == "R":
        return ("right",)
    return ("left", "right")


def project_yaw_pitch_to_pixel(
    yaw: float,
    pitch: float,
    width: int,
    height: int,
    fov_x_rad: float,
    fov_y_rad: float,
):
    """
    Approximate projection from (yaw, pitch) in DEGREES to RGB pixel coordinates.
    """
    yaw_rad = float(np.deg2rad(yaw))
    pitch_rad = float(np.deg2rad(pitch))
    x_norm = yaw_rad / max(1e-6, (fov_x_rad / 2.0))
    y_norm = -pitch_rad / max(1e-6, (fov_y_rad / 2.0))
    x_norm = np.clip(x_norm, -1.0, 1.0)
    y_norm = np.clip(y_norm, -1.0, 1.0)
    u = (x_norm * 0.5 + 0.5) * (width - 1)
    v = (y_norm * 0.5 + 0.5) * (height - 1)
    return int(u), int(v)


def _to_float_scalar(value):
    """Best-effort conversion for debug/UI values that may not be plain Python scalars."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.size != 1:
            return None
        value = value.reshape(-1)[0]
    elif isinstance(value, (list, tuple)):
        if len(value) != 1:
            return None
        value = value[0]
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(out):
        return None
    return out


def _all_finite_scalars(*values) -> bool:
    return all(_to_float_scalar(v) is not None for v in values)


def _resolve_path(path_value: str, base_dir: str = THIS_DIR) -> str:
    path_str = os.fspath(path_value)
    if os.path.isabs(path_str):
        return path_str
    return os.path.normpath(os.path.join(base_dir, path_str))


def _symmetric_deg_vlim(grid: np.ndarray) -> tuple[float, float]:
    vals = np.asarray(grid, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return -1.0, 1.0
    vmax = float(np.max(np.abs(vals)))
    vmax = max(vmax, 1e-6)
    return -vmax, vmax


def _load_heatmap_reference_points(summary_csv: str | None, angles_csv: str | None):
    if not summary_csv or not angles_csv:
        return None
    if (not os.path.exists(summary_csv)) or (not os.path.exists(angles_csv)):
        return None
    try:
        import pandas as pd
    except ImportError:
        print("[CenterMatch] pandas unavailable; cannot load heatmap source pupil samples.")
        return None

    try:
        s = pd.read_csv(summary_csv)
        a = pd.read_csv(angles_csv)
        s["frame_index"] = s["frame_index"].astype(int)
        a["frame_index"] = a["frame_index"].astype(int)
        df = s.merge(a[["frame_index", "yaw_deg", "pitch_deg"]], on="frame_index", how="left")
        need = [
            "left_pupil_cx",
            "left_pupil_cy",
            "right_pupil_cx",
            "right_pupil_cy",
            "yaw_deg",
            "pitch_deg",
        ]
        df = df.dropna(subset=need)
        if "n_pupil" in df.columns:
            df = df[df["n_pupil"] >= 2]
        out = {
            "left": np.column_stack(
                [
                    df["left_pupil_cx"].to_numpy(dtype=np.float64),
                    df["left_pupil_cy"].to_numpy(dtype=np.float64),
                ]
            ),
            "right": np.column_stack(
                [
                    df["right_pupil_cx"].to_numpy(dtype=np.float64),
                    df["right_pupil_cy"].to_numpy(dtype=np.float64),
                ]
            ),
        }
        return out
    except Exception as exc:
        print(f"[CenterMatch] Failed to load heatmap source pupil samples: {type(exc).__name__}: {exc}")
        return None


def _load_reference_points_from_merged_csv(csv_path: str | None):
    if not csv_path:
        return None
    if not os.path.exists(csv_path):
        return None
    try:
        import pandas as pd
    except ImportError:
        print("[CenterMatch] pandas unavailable; cannot load merged heatmap reference CSV.")
        return None

    try:
        df = pd.read_csv(csv_path)
        need = [
            "left_pupil_cx",
            "left_pupil_cy",
            "right_pupil_cx",
            "right_pupil_cy",
        ]
        if any(col not in df.columns for col in need):
            missing = [col for col in need if col not in df.columns]
            print(f"[CenterMatch] Missing columns in merged heatmap CSV: {missing}")
            return None
        df = df.dropna(subset=need)
        if "n_pupil" in df.columns:
            df = df[df["n_pupil"] >= 2]
        return {
            "left": np.column_stack(
                [
                    df["left_pupil_cx"].to_numpy(dtype=np.float64),
                    df["left_pupil_cy"].to_numpy(dtype=np.float64),
                ]
            ),
            "right": np.column_stack(
                [
                    df["right_pupil_cx"].to_numpy(dtype=np.float64),
                    df["right_pupil_cy"].to_numpy(dtype=np.float64),
                ]
            ),
        }
    except Exception as exc:
        print(f"[CenterMatch] Failed to load merged heatmap CSV: {type(exc).__name__}: {exc}")
        return None


class OnnxPupilTracker:
    """Pupil tracker backed by an ONNX segmentation model."""

    def __init__(
        self,
        onnx_model_path: str,
        onnx_provider: str = "CPUExecutionProvider",
        onnx_input_size: int = 320,
        onnx_topk: int = 12,
        onnx_candidate_conf: float = 0.05,
        onnx_mask_thresh: float = 0.50,
        min_pupil_area: float = 30.0,
        max_pupil_area: float = 12000.0,
        track_radius_px: float = 120.0,
        smooth_alpha: float = 0.65,
        hold_frames: int = 0,
        max_jump_px: float = 40.0,
        rescue_score_thresh: float = 0.35,
        primary_output_score_thresh: float = 0.10,
        allow_fallback_output: bool = False,
        left_x_min_ratio: float = 0.15,
        left_x_max_ratio: float = 0.85,
        right_x_min_ratio: float = 0.15,
        right_x_max_ratio: float = 0.85,
        y_min_ratio: float = 0.05,
        y_max_ratio: float = 0.95,
    ):
        self.onnx_model_path = _resolve_path(onnx_model_path)
        if not os.path.exists(self.onnx_model_path):
            raise FileNotFoundError(
                f"ONNX model not found: {self.onnx_model_path} (from --onnx-model={onnx_model_path!r})"
            )
        self.onnx_provider = str(onnx_provider)
        self.onnx_input_size = int(max(32, onnx_input_size))
        self.onnx_topk = int(max(1, onnx_topk))
        self.onnx_candidate_conf = float(max(0.0, onnx_candidate_conf))
        self.onnx_mask_thresh = float(np.clip(onnx_mask_thresh, 0.05, 0.95))

        self.min_pupil_area = float(min_pupil_area)
        self.max_pupil_area = float(max_pupil_area)
        self.track_radius_px = float(max(track_radius_px, 10.0))
        self.smooth_alpha = float(np.clip(smooth_alpha, 0.1, 1.0))
        self.hold_frames = int(max(0, hold_frames))
        self.max_jump_px = float(max(max_jump_px, 5.0))
        self.rescue_score_thresh = float(max(0.0, rescue_score_thresh))
        self.primary_output_score_thresh = float(max(0.0, primary_output_score_thresh))
        self.allow_fallback_output = bool(allow_fallback_output)
        self.left_x_min_ratio = float(left_x_min_ratio)
        self.left_x_max_ratio = float(left_x_max_ratio)
        self.right_x_min_ratio = float(right_x_min_ratio)
        self.right_x_max_ratio = float(right_x_max_ratio)
        self.y_min_ratio = float(y_min_ratio)
        self.y_max_ratio = float(y_max_ratio)
        self.min_edge_density = np.nan

        available = ort.get_available_providers()
        providers = [self.onnx_provider] if self.onnx_provider in available else []
        if not providers and "CPUExecutionProvider" in available:
            providers = ["CPUExecutionProvider"]
        if not providers:
            raise RuntimeError(f"No supported ONNX Runtime providers available: {available}")

        self.session = ort.InferenceSession(self.onnx_model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.providers = list(providers)
        self.detector_name = "onnx"
        self._input_buffer = np.empty((1, 3, self.onnx_input_size, self.onnx_input_size), dtype=np.float32)
        self._state = {
            "left": {"cx": None, "cy": None, "vx": 0.0, "vy": 0.0, "missed": 0, "source": "none", "area": None},
            "right": {"cx": None, "cy": None, "vx": 0.0, "vy": 0.0, "missed": 0, "source": "none", "area": None},
        }
        self._frame_seq = 0
        self._dbg_run_id = "onnx_init"
        self._last_frame_inference_ms = 0.0
        self._last_inference_ms = {"left": np.nan, "right": np.nan}

        print(
            f"[Pupil-ONNX] model={self.onnx_model_path} providers={self.providers} "
            f"input={self.session.get_inputs()[0].shape}"
        )

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-x))

    def _expected_box(self, side: str, w: int, h: int):
        if side == "left":
            x0 = int(round(w * self.left_x_min_ratio))
            x1 = int(round(w * self.left_x_max_ratio))
        else:
            x0 = int(round(w * self.right_x_min_ratio))
            x1 = int(round(w * self.right_x_max_ratio))
        y0 = int(round(h * self.y_min_ratio))
        y1 = int(round(h * self.y_max_ratio))
        x0 = max(0, min(x0, w - 1))
        x1 = max(1, min(x1, w))
        y0 = max(0, min(y0, h - 1))
        y1 = max(1, min(y1, h))
        return x0, y0, x1, y1

    def _prepare_input(self, roi_gray: np.ndarray) -> np.ndarray:
        resized = cv2.resize(roi_gray, (self.onnx_input_size, self.onnx_input_size), interpolation=cv2.INTER_LINEAR)
        x = resized.astype(np.float32) / 255.0
        self._input_buffer[0, 0, :, :] = x
        self._input_buffer[0, 1, :, :] = x
        self._input_buffer[0, 2, :, :] = x
        return self._input_buffer

    def _passes_output_gate(self, det: dict | None, det_source: str, side: str) -> bool:
        if det is None:
            return False
        score = float(det.get("score", -1e9))
        accepted = score >= self.primary_output_score_thresh
        _dbg_log(
            self._dbg_run_id,
            "H10",
            "real_time_et_edge_gaze_trajectory_center_matching.py:OnnxPupilTracker._passes_output_gate",
            "Output gate decision",
            {
                "side": side,
                "det_source": str(det_source),
                "score": float(score),
                "primary_output_score_thresh": float(self.primary_output_score_thresh),
                "accepted": bool(accepted),
            },
        )
        return accepted

    def _accept_candidate(self, side: str, cand: dict | None, cand_source: str = "onnx") -> bool:
        if cand is None:
            return False
        st = self._state[side]
        if st["cx"] is None:
            return True
        dx = float(cand["cx"] - st["cx"])
        dy = float(cand["cy"] - st["cy"])
        jump = float(np.hypot(dx, dy))
        if jump <= self.max_jump_px:
            return True
        return float(cand.get("score", -1e9)) >= self.rescue_score_thresh

    def _decode_one_candidate(
        self,
        roi_gray: np.ndarray,
        side: str,
        idx: int,
        pred: np.ndarray,
        proto_flat: np.ndarray,
        proto_hw,
        expected_box: tuple[int, int, int, int],
        last_xy,
    ):
        inp = float(self.onnx_input_size)
        roi_h, roi_w = roi_gray.shape[:2]
        scale_x = roi_w / inp
        scale_y = roi_h / inp

        conf = float(pred[4, idx])
        if conf < self.onnx_candidate_conf:
            return None

        x, y, w, h = [float(v) for v in pred[:4, idx]]
        x1 = max(0, min(self.onnx_input_size - 1, int(round(x - 0.5 * w))))
        y1 = max(0, min(self.onnx_input_size - 1, int(round(y - 0.5 * h))))
        x2 = max(0, min(self.onnx_input_size - 1, int(round(x + 0.5 * w))))
        y2 = max(0, min(self.onnx_input_size - 1, int(round(y + 0.5 * h))))
        if x2 <= x1 or y2 <= y1:
            return None

        coef = pred[5:, idx].astype(np.float32)
        proto_h, proto_w = int(proto_hw[0]), int(proto_hw[1])
        logits_small = np.matmul(coef, proto_flat).reshape(proto_h, proto_w)
        logits = cv2.resize(logits_small, (self.onnx_input_size, self.onnx_input_size), interpolation=cv2.INTER_LINEAR)
        prob = self._sigmoid(logits)
        crop = np.zeros_like(prob, dtype=np.float32)
        crop[y1:y2 + 1, x1:x2 + 1] = 1.0
        prob *= crop
        mask_320 = prob >= self.onnx_mask_thresh
        if not np.any(mask_320):
            return None

        mask_roi = cv2.resize(mask_320.astype(np.uint8), (roi_w, roi_h), interpolation=cv2.INTER_NEAREST) > 0
        if not np.any(mask_roi):
            return None

        area = float(np.count_nonzero(mask_roi))
        if area < self.min_pupil_area or area > self.max_pupil_area:
            return None

        ys, xs = np.nonzero(mask_roi)
        cx = float(xs.mean())
        cy = float(ys.mean())
        bx0, by0, bx1, by1 = expected_box
        if not (bx0 <= cx <= bx1 and by0 <= cy <= by1):
            return None

        mean_int = float(np.mean(roi_gray[mask_roi]))
        exp_cx = 0.5 * (bx0 + bx1)
        exp_cy = 0.5 * (by0 + by1)
        exp_diag = max(1.0, np.hypot(bx1 - bx0, by1 - by0))
        center_pen = float(np.hypot(cx - exp_cx, cy - exp_cy) / exp_diag)
        track_pen = 0.0
        if last_xy is not None:
            lx, ly = last_xy
            track_pen = float(np.hypot(cx - lx, cy - ly) / max(self.track_radius_px, 1.0))
        select_score = conf + 0.08 * ((255.0 - mean_int) / 255.0) - 0.10 * center_pen - 0.08 * track_pen

        box_roi = [
            float(x1 * scale_x),
            float(y1 * scale_y),
            float(x2 * scale_x),
            float(y2 * scale_y),
        ]
        return {
            "cx": cx,
            "cy": cy,
            "area": area,
            "score": conf,
            "select_score": float(select_score),
            "mask_roi": mask_roi,
            "bbox_roi": box_roi,
            "mean_int": mean_int,
        }

    def _run_one_roi(self, roi_gray: np.ndarray, side: str, last_xy=None):
        model_input = self._prepare_input(roi_gray)
        t0 = time.perf_counter()
        output0, output1 = self.session.run(self.output_names, {self.input_name: model_input})
        infer_ms = (time.perf_counter() - t0) * 1000.0

        pred = output0[0]
        proto = output1[0]
        proto_flat = proto.reshape(proto.shape[0], -1)
        proto_hw = proto.shape[1:]
        cls = pred[4]
        expected_box = self._expected_box(side, roi_gray.shape[1], roi_gray.shape[0])
        top_idx = np.argsort(cls)[-self.onnx_topk:][::-1]

        best = None
        top_conf = 0.0 if top_idx.size == 0 else float(cls[top_idx[0]])
        for idx in top_idx:
            cand = self._decode_one_candidate(roi_gray, side, int(idx), pred, proto_flat, proto_hw, expected_box, last_xy)
            if cand is None:
                continue
            if best is None or cand["select_score"] > best["select_score"]:
                best = cand

        dbg_roi = cv2.cvtColor(roi_gray, cv2.COLOR_GRAY2BGR)
        bx0, by0, bx1, by1 = expected_box
        cv2.rectangle(dbg_roi, (bx0, by0), (bx1, by1), (255, 0, 255), 1)
        txt = f"onnx top={top_conf:.3f} infer={infer_ms:.1f}ms"
        cv2.putText(dbg_roi, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(dbg_roi, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255), 1, cv2.LINE_AA)
        if best is not None:
            mask_overlay = np.zeros_like(dbg_roi)
            mask_overlay[best["mask_roi"]] = (0, 0, 255)
            dbg_roi = cv2.addWeighted(dbg_roi, 1.0, mask_overlay, 0.35, 0.0)
            x1r, y1r, x2r, y2r = [int(round(v)) for v in best["bbox_roi"]]
            cv2.rectangle(dbg_roi, (x1r, y1r), (x2r, y2r), (0, 255, 255), 1)
            _draw_cross(dbg_roi, best["cx"], best["cy"], color=(0, 255, 0))
            stats = f"conf={best['score']:.3f} area={best['area']:.0f}"
            cv2.putText(dbg_roi, stats, (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(dbg_roi, stats, (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 0), 1, cv2.LINE_AA)

        return best, dbg_roi, infer_ms, top_conf

    def process_et_frame(self, et_gray: np.ndarray, draw_debug: bool = True):
        h, w = et_gray.shape[:2]
        mid_x = w // 2
        self._frame_seq += 1
        self._dbg_run_id = f"onnx_frame_{self._frame_seq}_{int(time.time() * 1000)}"

        left_roi = et_gray[:, :mid_x]
        right_roi = et_gray[:, mid_x:]
        last_l = self._state["left"]
        last_r = self._state["right"]
        left_last_xy = None if last_l["cx"] is None else (float(last_l["cx"]), float(last_l["cy"]))
        right_last_xy = None if last_r["cx"] is None else (float(last_r["cx"] - mid_x), float(last_r["cy"]))

        left_det, left_dbg, left_ms, left_top_conf = self._run_one_roi(left_roi, side="left", last_xy=left_last_xy)
        right_det, right_dbg, right_ms, right_top_conf = self._run_one_roi(right_roi, side="right", last_xy=right_last_xy)
        self._last_inference_ms = {"left": float(left_ms), "right": float(right_ms)}
        self._last_frame_inference_ms = float(left_ms + right_ms)

        left_source = "onnx" if left_det is not None else "none"
        right_source = "onnx" if right_det is not None else "none"

        left_det_accept = None if left_det is None else dict(left_det)
        right_det_accept = None if right_det is None else dict(right_det)
        if right_det_accept is not None:
            right_det_accept["cx"] = float(right_det_accept["cx"] + mid_x)

        if not self._accept_candidate("left", left_det_accept, cand_source=left_source):
            left_det = None
            left_source = "rejected"
        if not self._accept_candidate("right", right_det_accept, cand_source=right_source):
            right_det = None
            right_source = "rejected"
        if not self._passes_output_gate(left_det, left_source, side="left"):
            left_det = None
            left_source = "gated"
        if not self._passes_output_gate(right_det, right_source, side="right"):
            right_det = None
            right_source = "gated"

        centers = {
            "left": {
                "cx_img": None,
                "cy_img": None,
                "x_origin": None,
                "y_origin": None,
                "img_w": w,
                "img_h": h,
                "area": None,
                "det_score": np.nan,
                "det_source": "none",
                "inference_ms": float(left_ms),
                "top_conf": float(left_top_conf),
            },
            "right": {
                "cx_img": None,
                "cy_img": None,
                "x_origin": None,
                "y_origin": None,
                "img_w": w,
                "img_h": h,
                "area": None,
                "det_score": np.nan,
                "det_source": "none",
                "inference_ms": float(right_ms),
                "top_conf": float(right_top_conf),
            },
        }

        if left_det is not None:
            cx = float(np.clip(left_det["cx"], 0.0, w - 1.0))
            cy = float(np.clip(left_det["cy"], 0.0, h - 1.0))
            if self._state["left"]["cx"] is not None:
                px, py = float(self._state["left"]["cx"]), float(self._state["left"]["cy"])
                cx = self.smooth_alpha * cx + (1.0 - self.smooth_alpha) * px
                cy = self.smooth_alpha * cy + (1.0 - self.smooth_alpha) * py
                vx = cx - px
                vy = cy - py
            else:
                vx, vy = 0.0, 0.0
            centers["left"] = {
                "cx_img": cx,
                "cy_img": cy,
                "x_origin": float(cx - (w / 2.0)),
                "y_origin": float((h - 1.0) - cy),
                "img_w": w,
                "img_h": h,
                "area": float(left_det["area"]),
                "det_score": float(left_det.get("score", np.nan)),
                "det_source": str(left_source),
                "inference_ms": float(left_ms),
                "top_conf": float(left_top_conf),
            }
            self._state["left"] = {"cx": cx, "cy": cy, "vx": vx, "vy": vy, "missed": 0, "source": left_source, "area": float(left_det["area"])}
        else:
            self._state["left"]["missed"] += 1
            if self._state["left"]["cx"] is not None and self._state["left"]["missed"] <= self.hold_frames:
                cx = float(np.clip(self._state["left"]["cx"] + self._state["left"]["vx"], 0.0, w - 1.0))
                cy = float(np.clip(self._state["left"]["cy"] + self._state["left"]["vy"], 0.0, h - 1.0))
                centers["left"] = {
                    "cx_img": cx,
                    "cy_img": cy,
                    "x_origin": float(cx - (w / 2.0)),
                    "y_origin": float((h - 1.0) - cy),
                    "img_w": w,
                    "img_h": h,
                    "area": -1.0,
                    "det_score": np.nan,
                    "det_source": "hold",
                    "inference_ms": float(left_ms),
                    "top_conf": float(left_top_conf),
                }
                self._state["left"]["cx"] = cx
                self._state["left"]["cy"] = cy
            elif self._state["left"]["missed"] > self.hold_frames:
                self._state["left"] = {"cx": None, "cy": None, "vx": 0.0, "vy": 0.0, "missed": 0, "source": "none", "area": None}

        if right_det is not None:
            cx = float(np.clip(right_det["cx"] + mid_x, 0.0, w - 1.0))
            cy = float(np.clip(right_det["cy"], 0.0, h - 1.0))
            if self._state["right"]["cx"] is not None:
                px, py = float(self._state["right"]["cx"]), float(self._state["right"]["cy"])
                cx = self.smooth_alpha * cx + (1.0 - self.smooth_alpha) * px
                cy = self.smooth_alpha * cy + (1.0 - self.smooth_alpha) * py
                vx = cx - px
                vy = cy - py
            else:
                vx, vy = 0.0, 0.0
            centers["right"] = {
                "cx_img": cx,
                "cy_img": cy,
                "x_origin": float(cx - (w / 2.0)),
                "y_origin": float((h - 1.0) - cy),
                "img_w": w,
                "img_h": h,
                "area": float(right_det["area"]),
                "det_score": float(right_det.get("score", np.nan)),
                "det_source": str(right_source),
                "inference_ms": float(right_ms),
                "top_conf": float(right_top_conf),
            }
            self._state["right"] = {"cx": cx, "cy": cy, "vx": vx, "vy": vy, "missed": 0, "source": right_source, "area": float(right_det["area"])}
        else:
            self._state["right"]["missed"] += 1
            if self._state["right"]["cx"] is not None and self._state["right"]["missed"] <= self.hold_frames:
                cx = float(np.clip(self._state["right"]["cx"] + self._state["right"]["vx"], 0.0, w - 1.0))
                cy = float(np.clip(self._state["right"]["cy"] + self._state["right"]["vy"], 0.0, h - 1.0))
                centers["right"] = {
                    "cx_img": cx,
                    "cy_img": cy,
                    "x_origin": float(cx - (w / 2.0)),
                    "y_origin": float((h - 1.0) - cy),
                    "img_w": w,
                    "img_h": h,
                    "area": -1.0,
                    "det_score": np.nan,
                    "det_source": "hold",
                    "inference_ms": float(right_ms),
                    "top_conf": float(right_top_conf),
                }
                self._state["right"]["cx"] = cx
                self._state["right"]["cy"] = cy
            elif self._state["right"]["missed"] > self.hold_frames:
                self._state["right"] = {"cx": None, "cy": None, "vx": 0.0, "vy": 0.0, "missed": 0, "source": "none", "area": None}

        dbg = cv2.cvtColor(et_gray, cv2.COLOR_GRAY2BGR)
        edge_dbg = np.zeros_like(dbg)
        edge_dbg[:, :mid_x] = left_dbg
        edge_dbg[:, mid_x:] = right_dbg
        if draw_debug:
            if centers["left"]["cx_img"] is not None:
                _draw_cross(dbg, centers["left"]["cx_img"], centers["left"]["cy_img"], color=(0, 0, 255))
                _draw_cross(edge_dbg, centers["left"]["cx_img"], centers["left"]["cy_img"], color=(0, 0, 255))
            if centers["right"]["cx_img"] is not None:
                _draw_cross(dbg, centers["right"]["cx_img"], centers["right"]["cy_img"], color=(0, 255, 0))
                _draw_cross(edge_dbg, centers["right"]["cx_img"], centers["right"]["cy_img"], color=(0, 255, 0))

        footer = (
            f"onnx ms L/R={left_ms:.1f}/{right_ms:.1f} frame={self._last_frame_inference_ms:.1f} "
            f"| top conf L/R={left_top_conf:.3f}/{right_top_conf:.3f}"
        )
        cv2.putText(edge_dbg, footer, (12, max(24, h - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(edge_dbg, footer, (12, max(24, h - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255), 1, cv2.LINE_AA)

        _dbg_log(
            self._dbg_run_id,
            "H5",
            "real_time_et_edge_gaze_trajectory_center_matching.py:OnnxPupilTracker.process_et_frame",
            "Final centers",
            {
                "left_cx": centers["left"]["cx_img"],
                "left_cy": centers["left"]["cy_img"],
                "left_area": centers["left"]["area"],
                "left_source": left_source,
                "left_score": None if left_det is None else float(left_det.get("score", np.nan)),
                "left_infer_ms": float(left_ms),
                "right_cx": centers["right"]["cx_img"],
                "right_cy": centers["right"]["cy_img"],
                "right_area": centers["right"]["area"],
                "right_source": right_source,
                "right_score": None if right_det is None else float(right_det.get("score", np.nan)),
                "right_infer_ms": float(right_ms),
            },
        )
        return centers, dbg, edge_dbg


class OnnxETObserver(base.ETObserver):
    """Observer variant with ONNX-specific debug text."""

    def on_image_received(self, image: np.ndarray, record):
        try:
            self.cb_total += 1
            cam_id = getattr(record, "camera_id", None)
            if cam_id != aria.CameraId.EyeTrack:
                self.cb_non_et += 1
                return
            self.cb_et += 1
            if image.ndim != 2:
                image = image[..., 0]
            centers, dbg, edge_dbg = self.tracker.process_et_frame(image, draw_debug=True)
            yaw_pitch, eye_preds, query_xy = self.grid_model.predict(centers["left"], centers["right"])
            ts_ns = getattr(record, "capture_timestamp_ns", None)
            per_eye = {}
            if eye_preds is not None:
                for n, y, p, c in eye_preds:
                    per_eye[n] = (float(y), float(p), float(c))
            model_dbg = self.grid_model.debug_state()

            if edge_dbg is not None:
                lp_score = centers["left"].get("det_score", np.nan)
                rp_score = centers["right"].get("det_score", np.nan)
                lp_area = centers["left"].get("area", np.nan)
                rp_area = centers["right"].get("area", np.nan)
                lp_ms = centers["left"].get("inference_ms", np.nan)
                rp_ms = centers["right"].get("inference_ms", np.nan)
                lp_src = str(centers["left"].get("det_source", "none"))
                rp_src = str(centers["right"].get("det_source", "none"))

                lbil = model_dbg.get("left_bilinear_conf", np.nan)
                rbil = model_dbg.get("right_bilinear_conf", np.nan)
                llkup = model_dbg.get("left_lookup_conf", np.nan)
                rlkup = model_dbg.get("right_lookup_conf", np.nan)
                lfloor = model_dbg.get("left_conf_floor", np.nan)
                rfloor = model_dbg.get("right_conf_floor", np.nan)
                lsrc = str(model_dbg.get("left_lookup_source", "none"))
                rsrc = str(model_dbg.get("right_lookup_source", "none"))

                def _fmt(v, fmt):
                    fv = _to_float_scalar(v)
                    return "n/a" if fv is None else format(fv, fmt)

                h = int(edge_dbg.shape[0]) if hasattr(edge_dbg, "shape") else 0
                y0 = max(18, h - 62)
                lines = [
                    f"onnx conf L/R: {_fmt(lp_score, '.3f')}({lp_src}) / {_fmt(rp_score, '.3f')}({rp_src}) | infer ms L/R: {_fmt(lp_ms, '.1f')} / {_fmt(rp_ms, '.1f')}",
                    f"mask area L/R: {_fmt(lp_area, '.0f')} / {_fmt(rp_area, '.0f')} | lookup bilinear L/R: {_fmt(lbil, '.2f')} / {_fmt(rbil, '.2f')}",
                    f"lookup final conf L/R: {_fmt(llkup, '.2f')}({lsrc}) / {_fmt(rlkup, '.2f')}({rsrc}) | floor L/R: {_fmt(lfloor, '.2f')} / {_fmt(rfloor, '.2f')}",
                ]
                for i, line in enumerate(lines):
                    y = y0 + i * 19
                    cv2.putText(edge_dbg, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(edge_dbg, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255), 1, cv2.LINE_AA)

            plot_img = None
            if yaw_pitch is not None and (self.frame_count % self.plot_every == 0):
                plot_img = render_gaze_plot(yaw_pitch[0], yaw_pitch[1])

            with self._lock:
                self.last_et_frame = dbg
                self.last_edge_frame = edge_dbg
                if plot_img is not None:
                    self.last_plot = plot_img
                for eye in ("left", "right"):
                    d = centers[eye]
                    yp = per_eye.get(eye, (np.nan, np.nan, np.nan))
                    self.logs.append(
                        {
                            "frame_idx": int(self.frame_count),
                            "ts_ns": -1 if ts_ns is None else int(ts_ns),
                            "eye": eye,
                            "cx_img": d["cx_img"],
                            "cy_img": d["cy_img"],
                            "cx_query": query_xy[eye][0],
                            "cy_query": query_xy[eye][1],
                            "area": d["area"],
                            "yaw_deg": yp[0],
                            "pitch_deg": yp[1],
                            "conf": yp[2],
                            "coord_map_mode": model_dbg[f"{eye}_mode"],
                            "coord_map_mode_locked": model_dbg[f"{eye}_mode_locked"],
                            "coord_adapt_alpha": model_dbg[f"{eye}_alpha"],
                            "coord_adapt_n": model_dbg[f"{eye}_n"],
                            "fuse_mode": model_dbg["fuse_mode"],
                            "eyes_disagree": model_dbg["eyes_disagree"],
                            "yaw_gap": model_dbg["yaw_gap"],
                            "pitch_gap": model_dbg["pitch_gap"],
                        }
                    )

            self.frame_count += 1
            if self.frame_count % self.print_every == 0:
                l = centers["left"]
                r = centers["right"]
                print(
                    f"[Pupil-ONNX] L=({l['cx_img']},{l['cy_img']}) area={l['area']} conf={l.get('det_score')} ms={l.get('inference_ms'):.1f} | "
                    f"R=({r['cx_img']},{r['cy_img']}) area={r['area']} conf={r.get('det_score')} ms={r.get('inference_ms'):.1f}"
                )
                if yaw_pitch is not None:
                    details = ", ".join([f"{n}: yaw={yy:.2f} pitch={pp:.2f} conf={cc:.2f}" for n, yy, pp, cc in (eye_preds or [])])
                    dbg_state = self.grid_model.debug_state()
                    print(
                        f"[Gaze-center-match] yaw={yaw_pitch[0]:.2f} deg, pitch={yaw_pitch[1]:.2f} deg | {details} | "
                        f"mode(L/R)=({dbg_state['left_mode']}/{dbg_state['right_mode']}) "
                        f"alpha(L/R)=({dbg_state['left_alpha']:.2f}/{dbg_state['right_alpha']:.2f}) "
                        f"fuse={dbg_state['fuse_mode']} disagree={dbg_state['eyes_disagree']} "
                        f"(yaw_gap={dbg_state['yaw_gap']:.2f}, pitch_gap={dbg_state['pitch_gap']:.2f})"
                    )
                else:
                    print("[Gaze-center-match] yaw/pitch unavailable")
        except Exception as e:
            _dbg_log(
                f"cb_{int(time.time() * 1000)}",
                "H15",
                "real_time_et_edge_gaze_trajectory_center_matching.py:OnnxETObserver.on_image_received",
                "Callback exception",
                {
                    "error": str(e),
                    "error_type": type(e).__name__,
                    "traceback_tail": traceback.format_exc().splitlines()[-4:],
                },
            )
            print(f"[CallbackError] {type(e).__name__}: {e}")


class TerminalCommandListener:
    """Reads terminal commands in background so GUI loop stays realtime."""

    def __init__(self):
        self._q = Queue()
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if not sys.stdin or not sys.stdin.isatty():
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _run(self):
        while not self._stop.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                break
            if line is None:
                time.sleep(0.05)
                continue
            cmd = line.strip()
            if cmd != "":
                self._q.put(cmd)
            if line == "":
                time.sleep(0.05)

    def poll_all(self):
        out = []
        while True:
            try:
                out.append(self._q.get_nowait())
            except Empty:
                break
        return out


class CenterMatchStreamingObserver:
    """
    Wraps base.ETObserver to also handle RGB frames and project fused gaze.
    """

    def __init__(
        self,
        et_observer: base.ETObserver,
        grid_model: "TrajectoryCenterMatchingGridModel",
        rgb_fov_x_deg: float = 90.0,
        rgb_fov_y_deg: float = 90.0,
        rgb_flip_x: bool = False,
        rgb_flip_y: bool = False,
    ):
        self._et_observer = et_observer
        self._grid_model = grid_model
        self._fov_x_rad = float(np.deg2rad(rgb_fov_x_deg))
        self._fov_y_rad = float(np.deg2rad(rgb_fov_y_deg))
        self._rgb_flip_x = bool(rgb_flip_x)
        self._rgb_flip_y = bool(rgb_flip_y)
        self._lock = threading.Lock()
        self.last_rgb_frame = None
        self.last_gaze = None
        self._printed_rgb_resolution = False

    @property
    def print_every(self):
        return self._et_observer.print_every

    @print_every.setter
    def print_every(self, v):
        self._et_observer.print_every = max(1, int(v))

    def on_image_received(self, image: np.ndarray, record):
        cam_id = getattr(record, "camera_id", None)

        if cam_id == aria.CameraId.EyeTrack:
            self._et_observer.on_image_received(image, record)
            fused = getattr(self._grid_model, "_last_fused", None)
            ts_ns = getattr(record, "capture_timestamp_ns", None)
            with self._lock:
                self.last_gaze = None
                if fused is not None and len(fused) >= 2:
                    fy = _to_float_scalar(fused[0])
                    fp = _to_float_scalar(fused[1])
                    if fy is not None and fp is not None:
                        self.last_gaze = (ts_ns, fy, fp)
            return

        if cam_id != aria.CameraId.Rgb:
            return

        rgb = image
        if rgb.ndim == 3 and rgb.shape[2] == 3:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        elif rgb.ndim == 2:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR)
        else:
            bgr = rgb.copy()

        if not self._printed_rgb_resolution:
            print("RGB frame resolution (raw):", bgr.shape)
            self._printed_rgb_resolution = True

        # Keep the same orientation strategy used in real_time_gaze_stream.py.
        bgr = cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        bgr = cv2.rotate(bgr, cv2.ROTATE_180)

        h, w = bgr.shape[:2]
        with self._lock:
            gaze = self.last_gaze

        if gaze is not None:
            _, yaw, pitch = gaze
            u, v = project_yaw_pitch_to_pixel(
                yaw=yaw,
                pitch=pitch,
                width=w,
                height=h,
                fov_x_rad=self._fov_x_rad,
                fov_y_rad=self._fov_y_rad,
            )
            if self._rgb_flip_x:
                u = (w - 1) - u
            if self._rgb_flip_y:
                v = (h - 1) - v
            cv2.circle(bgr, (u, v), 12, (0, 0, 255), 3)
            txt = f"yaw={yaw:.2f} deg, pitch={pitch:.2f} deg"
            cv2.putText(bgr, txt, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(bgr, txt, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)

        with self._lock:
            self.last_rgb_frame = bgr.copy()

    def get_latest(self):
        et, ed, pl = self._et_observer.get_latest()
        with self._lock:
            rgb = None if self.last_rgb_frame is None else self.last_rgb_frame.copy()
        return et, ed, pl, rgb

    def dump_logs_and_scatter(self, *args, **kwargs):
        return self._et_observer.dump_logs_and_scatter(*args, **kwargs)


class TrajectoryCenterMatchingGridModel:
    """
    Fast calibration model from fixation trajectory center matching.

    Workflow:
    1) User keeps eyes fixed on one origin point while moving head around.
    2) Collect pupil trajectory for each eye during this period.
    3) Estimate trajectory center robustly (density peak near trajectory hub).
    4) Map that live center to calibration template center from NPZ support map.
    5) During tracking, transform live point by center alignment (+ optional scale)
       then read yaw/pitch from calibration field.
    """

    def __init__(
        self,
        left_npz: str,
        right_npz: str,
        eye_selection: str = "LR",
        base_map_mode: str = "eye_linear",
        require_calibration: bool = True,
        calib_auto_start: bool = False,
        calib_auto_finish: bool = False,
        calib_duration_sec: float = 12.0,
        calib_min_samples_per_eye: int = 120,
        calib_point_buffer: int = 4000,
        runtime_point_buffer: int = 1200,
        center_scale_blend: float = 0.75,
        center_scale_min: float = 0.75,
        center_scale_max: float = 1.35,
        center_max_shift_ratio: float = 0.22,
        calib_initial_drop_sec: float = 1.0,
        calib_mad_sigma: float = 4.0,
        calib_density_percentile: float = 70.0,
        calib_min_inlier_fraction: float = 0.22,
        support_core_percentile: float = 60.0,
        live_spread_lo_percentile: float = 20.0,
        live_spread_hi_percentile: float = 80.0,
        min_support_percentile: float = 8.0,
        nearest_support_percentile: float = 35.0,
        nearest_max_sigma: float = 3.5,
        eye_disagree_yaw_thresh: float = 10.0,
        eye_disagree_pitch_thresh: float = 6.0,
        eye_disagree_policy: str = "prev_consistent",
        viz_refresh_sec: float = 0.35,
        left_template_center_x: float | None = None,
        left_template_center_y: float | None = None,
        right_template_center_x: float | None = None,
        right_template_center_y: float | None = None,
        heatmap_reference_csv: str | None = None,
        heatmap_summary_csv: str | None = None,
        heatmap_angles_csv: str | None = None,
        calibration_samples_outdir: str = None,
    ):
        self.left_grid_path = _resolve_path(left_npz)
        self.right_grid_path = _resolve_path(right_npz)
        if not os.path.exists(self.left_grid_path):
            raise FileNotFoundError(f"Left gaze-field grid not found: {self.left_grid_path}")
        if not os.path.exists(self.right_grid_path):
            raise FileNotFoundError(f"Right gaze-field grid not found: {self.right_grid_path}")
        self.left = np.load(self.left_grid_path)
        self.right = np.load(self.right_grid_path)

        self.base_map_mode = str(base_map_mode).strip().lower()
        if self.base_map_mode not in ("raw", "full_linear", "eye_linear"):
            self.base_map_mode = "eye_linear"
        self.eye_selection = normalize_eye_selection(eye_selection)
        self._active_eyes = eye_selection_to_names(self.eye_selection)

        self.require_calibration = bool(require_calibration)
        self.calib_auto_start = bool(calib_auto_start)
        self.calib_auto_finish = bool(calib_auto_finish)
        self.calib_duration_sec = float(max(1.0, calib_duration_sec))
        self.calib_min_samples_per_eye = int(max(8, calib_min_samples_per_eye))
        self.calib_point_buffer = int(max(200, calib_point_buffer))
        self.runtime_point_buffer = int(max(200, runtime_point_buffer))

        self.center_scale_blend = float(np.clip(center_scale_blend, 0.0, 1.0))
        self.center_scale_min = float(max(0.1, center_scale_min))
        self.center_scale_max = float(max(self.center_scale_min + 1e-6, center_scale_max))
        self.center_max_shift_ratio = float(np.clip(center_max_shift_ratio, 0.0, 0.8))

        self.calib_initial_drop_sec = float(max(0.0, calib_initial_drop_sec))
        self.calib_mad_sigma = float(max(1.5, calib_mad_sigma))
        self.calib_density_percentile = float(np.clip(calib_density_percentile, 40.0, 95.0))
        self.calib_min_inlier_fraction = float(np.clip(calib_min_inlier_fraction, 0.05, 0.90))

        self.support_core_percentile = float(np.clip(support_core_percentile, 20.0, 95.0))
        self.live_spread_lo_percentile = float(np.clip(live_spread_lo_percentile, 1.0, 49.0))
        self.live_spread_hi_percentile = float(np.clip(live_spread_hi_percentile, 51.0, 99.0))
        self.min_support_percentile = float(np.clip(min_support_percentile, 0.0, 50.0))
        self.nearest_support_percentile = float(np.clip(nearest_support_percentile, 0.0, 90.0))
        self.nearest_max_sigma = float(max(0.5, nearest_max_sigma))

        self.eye_disagree_yaw_thresh = float(max(0.0, eye_disagree_yaw_thresh))
        self.eye_disagree_pitch_thresh = float(max(0.0, eye_disagree_pitch_thresh))
        pol = str(eye_disagree_policy).strip().lower()
        self.eye_disagree_policy = pol if pol in ("best_conf", "prev_consistent") else "prev_consistent"

        self.viz_refresh_sec = float(max(0.05, viz_refresh_sec))
        self.template_center_override = {
            "left": (
                _to_float_scalar(left_template_center_x),
                _to_float_scalar(left_template_center_y),
            ),
            "right": (
                _to_float_scalar(right_template_center_x),
                _to_float_scalar(right_template_center_y),
            ),
        }
        self.heatmap_reference_csv = None if not heatmap_reference_csv else _resolve_path(heatmap_reference_csv)
        self.heatmap_summary_csv = None if not heatmap_summary_csv else _resolve_path(heatmap_summary_csv)
        self.heatmap_angles_csv = None if not heatmap_angles_csv else _resolve_path(heatmap_angles_csv)
        self.calibration_samples_outdir = (
            calibration_samples_outdir
            if calibration_samples_outdir is not None
            else os.path.join(THIS_DIR, "calibration_samples")
        )
        self._active_calibration_session_id = None
        self._heatmap_reference_points = _load_reference_points_from_merged_csv(self.heatmap_reference_csv)
        if self._heatmap_reference_points is None:
            self._heatmap_reference_points = _load_heatmap_reference_points(
                self.heatmap_summary_csv,
                self.heatmap_angles_csv,
            )

        # Infer training frame dimensions from both NPZ sample coordinates.
        # The grid was built in raw training pixel space; we need to scale
        # realtime pixel coords to that space when resolutions differ.
        self._training_mid_x = None
        self._coord_scale = None  # set on first frame
        try:
            left_sx = np.asarray(self.left["sample_x"], dtype=np.float64)
            right_sx = np.asarray(self.right["sample_x"], dtype=np.float64)
            left_sy = np.asarray(self.left["sample_y"], dtype=np.float64)
            right_sy = np.asarray(self.right["sample_y"], dtype=np.float64)
            self._training_mid_x = (float(np.max(left_sx)) + float(np.min(right_sx))) / 2.0
            self._training_max_y = max(float(np.max(left_sy)), float(np.max(right_sy)))
            self._training_min_y = min(float(np.min(left_sy)), float(np.min(right_sy)))
            print(f"[CenterMatch] Inferred training mid_x={self._training_mid_x:.1f}")
        except Exception:
            pass

        self._eye_meta = {
            "left": self._build_eye_meta("left", self.left),
            "right": self._build_eye_meta("right", self.right),
        }
        self._eye_meta["left"]["grid_path"] = self.left_grid_path
        self._eye_meta["left"]["grid_name"] = os.path.basename(self.left_grid_path)
        self._eye_meta["right"]["grid_path"] = self.right_grid_path
        self._eye_meta["right"]["grid_name"] = os.path.basename(self.right_grid_path)
        for eye in ("left", "right"):
            ref = None
            if self._heatmap_reference_points is not None:
                ref = np.asarray(self._heatmap_reference_points.get(eye, np.zeros((0, 2))), dtype=np.float64)
            elif "sample_x" in (self.left.files if eye == "left" else self.right.files) and "sample_y" in (self.left.files if eye == "left" else self.right.files):
                grid_npz = self.left if eye == "left" else self.right
                ref = np.column_stack(
                    [
                        np.asarray(grid_npz["sample_x"], dtype=np.float64),
                        np.asarray(grid_npz["sample_y"], dtype=np.float64),
                    ]
                )
            else:
                ref = np.zeros((0, 2), dtype=np.float64)
            self._eye_meta[eye]["reference_points"] = ref

        self._lock = threading.Lock()
        self._state = {
            "left": self._new_eye_state(),
            "right": self._new_eye_state(),
        }
        self._stage = "idle"
        self._calibrated = False
        self._calib_started_ts = None
        self._calib_done_ts = None

        self._last_fused = None
        self._last_selected_gaze = None
        self._last_fuse_mode = "none"
        self._last_disagree = False
        self._last_disagree_metrics = {"yaw": 0.0, "pitch": 0.0}
        self._last_eye_conf = {"left": np.nan, "right": np.nan}
        self._last_eye_preds = {"left": None, "right": None}
        self._last_lookup = {
            "left": {"bilinear_conf": np.nan, "lookup_conf": np.nan, "lookup_source": "none", "conf_floor": np.nan},
            "right": {"bilinear_conf": np.nan, "lookup_conf": np.nan, "lookup_source": "none", "conf_floor": np.nan},
        }
        self._last_base_xy = {"left": (None, None), "right": (None, None)}
        self._last_query_xy = {"left": (None, None), "right": (None, None)}

        self._viz_cache = None
        self._viz_cache_ts = 0.0
        self._live_viz_cache = None
        self._live_viz_cache_ts = 0.0
        self.live_viz_refresh_sec = float(max(0.10, min(self.viz_refresh_sec, 0.18)))

        self.reset_calibration(start_now=self.calib_auto_start)

        print(f"[CenterMatch] Loaded left grid: {self.left_grid_path}")
        print(f"[CenterMatch] Loaded right grid: {self.right_grid_path}")
        print(
            "[CenterMatch] Active gaze-field set: "
            f"left={os.path.basename(self.left_grid_path)} | right={os.path.basename(self.right_grid_path)}"
        )
        for eye in ("left", "right"):
            ox, oy = self.template_center_override[eye]
            if ox is not None and oy is not None:
                print(f"[CenterMatch] Manual template center override {eye}=({ox:.6f}, {oy:.6f})")
        if self.heatmap_reference_csv is not None:
            print(f"[CenterMatch] Heatmap reference CSV: {self.heatmap_reference_csv}")
        for eye in ("left", "right"):
            print(
                f"[CenterMatch] {eye} heatmap reference samples: "
                f"{int(self._eye_meta[eye]['reference_points'].shape[0])}"
            )
        print(
            "[CenterMatch] "
            f"eye_selection={self.eye_selection}, base_map_mode={self.base_map_mode}, "
            f"require_calibration={self.require_calibration}, "
            f"auto_start={self.calib_auto_start}, auto_finish={self.calib_auto_finish}, "
            f"calib_duration={self.calib_duration_sec:.1f}s"
        )
        print(
            "[CenterMatch] Template center method: support-weighted centroid on support_grid "
            f">= P{self.support_core_percentile:.0f}, optionally overridden by manual template-center coordinates; "
            "sigma from weighted variance around the active template center."
        )
        print(
            "[CenterMatch] Origin center method: record trajectory during calibration, "
            f"then solve offline with initial drop {self.calib_initial_drop_sec:.1f}s + "
            f"MAD({self.calib_mad_sigma:.1f} sigma) + dual-curve intersection near the trajectory hub."
        )

    def _new_eye_state(self):
        return {
            "calib_points": deque(maxlen=self.calib_point_buffer),
            "calib_times": deque(maxlen=self.calib_point_buffer),
            "runtime_points": deque(maxlen=self.runtime_point_buffer),
            "runtime_display_points": deque(maxlen=self.runtime_point_buffer),
            "calib_center_x": None,
            "calib_center_y": None,
            "calib_sig_x": None,
            "calib_sig_y": None,
            "calib_inlier_mask": None,
            "calib_est_stats": None,
            "last_map_mode": self.base_map_mode,
            "locked_mode": self.base_map_mode,
            "last_alpha": 0.0,
        }

    @staticmethod
    def _clone_xy_dict(xy_dict: dict):
        out = {}
        for eye in ("left", "right"):
            x, y = xy_dict.get(eye, (None, None))
            out[eye] = (_to_float_scalar(x), _to_float_scalar(y))
        return out

    def _remember_live_points(self, base_xy: dict, query_xy: dict, use_query: bool = False):
        with self._lock:
            self._last_base_xy = self._clone_xy_dict(base_xy)
            self._last_query_xy = self._clone_xy_dict(query_xy)
            for eye in ("left", "right"):
                x, y = query_xy.get(eye, (None, None)) if use_query else base_xy.get(eye, (None, None))
                x = _to_float_scalar(x)
                y = _to_float_scalar(y)
                if x is None or y is None:
                    continue
                self._state[eye]["runtime_display_points"].append((float(x), float(y)))

    @staticmethod
    def _make_calibration_session_id():
        return time.strftime("calib_%Y%m%d_%H%M%S")

    def _save_calibration_session(
        self,
        session_id: str,
        left_arr: np.ndarray,
        right_arr: np.ndarray,
        left_ts: np.ndarray,
        right_ts: np.ndarray,
        left_est: dict,
        right_est: dict,
        success: bool,
        error_message: str = "",
    ):
        os.makedirs(self.calibration_samples_outdir, exist_ok=True)
        stem = os.path.join(self.calibration_samples_outdir, session_id)

        left_mask = None if left_est is None else left_est.get("inlier_mask_raw")
        right_mask = None if right_est is None else right_est.get("inlier_mask_raw")

        np.savez(
            stem + ".npz",
            left_points=np.asarray(left_arr, dtype=np.float64),
            right_points=np.asarray(right_arr, dtype=np.float64),
            left_times=np.asarray(left_ts, dtype=np.float64),
            right_times=np.asarray(right_ts, dtype=np.float64),
            left_inlier_mask=np.asarray(left_mask, dtype=bool) if left_mask is not None else np.zeros((0,), dtype=bool),
            right_inlier_mask=np.asarray(right_mask, dtype=bool) if right_mask is not None else np.zeros((0,), dtype=bool),
        )

        meta = {
            "session_id": session_id,
            "saved_at_unix_sec": float(time.time()),
            "success": bool(success),
            "error_message": str(error_message),
            "left_n": int(left_arr.shape[0]),
            "right_n": int(right_arr.shape[0]),
            "left_center": None if left_est is None else {"x": float(left_est["cx"]), "y": float(left_est["cy"])},
            "right_center": None if right_est is None else {"x": float(right_est["cx"]), "y": float(right_est["cy"])},
            "left_stats": None if left_est is None else dict(left_est.get("stats", {})),
            "right_stats": None if right_est is None else dict(right_est.get("stats", {})),
        }
        with open(stem + ".json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print(f"[CenterMatch] Saved calibration session: {stem}.npz")

    def _build_eye_meta(self, eye_name: str, eye_grid):
        x_axis = np.asarray(eye_grid["x_axis"], dtype=np.float64)
        y_axis = np.asarray(eye_grid["y_axis"], dtype=np.float64)
        yaw_grid = np.asarray(eye_grid["yaw_grid"], dtype=np.float64)
        pitch_grid = np.asarray(eye_grid["pitch_grid"], dtype=np.float64)
        support = np.asarray(eye_grid["support_grid"], dtype=np.float64)
        xx, yy = np.meshgrid(x_axis, y_axis)

        finite_support = np.isfinite(support)
        pos_support = support[finite_support & (support > 0.0)]
        if pos_support.size == 0:
            pos_support = support[finite_support]
        if pos_support.size == 0:
            pos_support = np.array([1.0], dtype=np.float64)

        core_thr = float(np.percentile(pos_support, self.support_core_percentile))
        core_w = np.where(finite_support & (support >= core_thr), np.maximum(support, 0.0), 0.0)
        if float(np.sum(core_w)) <= 1e-9:
            core_w = np.where(finite_support, np.maximum(support, 0.0), 0.0)
        if float(np.sum(core_w)) <= 1e-9:
            core_w = np.where(finite_support, 1.0, 0.0)

        wsum = float(np.sum(core_w)) + 1e-12
        auto_mu_x = float(np.sum(xx * core_w) / wsum)
        auto_mu_y = float(np.sum(yy * core_w) / wsum)
        tmpl_mu_x = float(auto_mu_x)
        tmpl_mu_y = float(auto_mu_y)
        override_x, override_y = self.template_center_override.get(eye_name, (None, None))
        override_active = override_x is not None and override_y is not None
        if override_active:
            tmpl_mu_x = float(override_x)
            tmpl_mu_y = float(override_y)
        tmpl_sig_x = float(np.sqrt(np.sum(((xx - tmpl_mu_x) ** 2) * core_w) / wsum))
        tmpl_sig_y = float(np.sqrt(np.sum(((yy - tmpl_mu_y) ** 2) * core_w) / wsum))

        x_min = float(x_axis[0])
        x_max = float(x_axis[-1])
        y_min = float(y_axis[0])
        y_max = float(y_axis[-1])
        span_x = max(1e-6, x_max - x_min)
        span_y = max(1e-6, y_max - y_min)
        tmpl_sig_x = max(tmpl_sig_x, 0.05 * span_x)
        tmpl_sig_y = max(tmpl_sig_y, 0.05 * span_y)

        conf_floor = float(np.percentile(pos_support, self.min_support_percentile))
        conf_scale = float(np.median(pos_support))

        nn_thr = float(np.percentile(pos_support, self.nearest_support_percentile))
        nn_mask = (
            finite_support
            & np.isfinite(yaw_grid)
            & np.isfinite(pitch_grid)
            & (support >= nn_thr)
        )
        if int(np.count_nonzero(nn_mask)) < 16:
            nn_mask = finite_support & np.isfinite(yaw_grid) & np.isfinite(pitch_grid)

        meta = {
            "x_axis": x_axis,
            "y_axis": y_axis,
            "yaw_grid": yaw_grid,
            "pitch_grid": pitch_grid,
            "support_grid": support,
            "x_min": x_min,
            "x_max": x_max,
            "y_min": y_min,
            "y_max": y_max,
            "span_x": span_x,
            "span_y": span_y,
            "tmpl_mu_x": tmpl_mu_x,
            "tmpl_mu_y": tmpl_mu_y,
            "tmpl_sig_x": tmpl_sig_x,
            "tmpl_sig_y": tmpl_sig_y,
            "tmpl_auto_mu_x": auto_mu_x,
            "tmpl_auto_mu_y": auto_mu_y,
            "tmpl_override_active": bool(override_active),
            "tmpl_core_support_thr": core_thr,
            "min_live_sig_x": max(1e-6, 0.05 * span_x),
            "min_live_sig_y": max(1e-6, 0.05 * span_y),
            "conf_floor": conf_floor,
            "conf_scale": max(conf_scale, 1e-6),
            "nn_x": xx[nn_mask].astype(np.float64),
            "nn_y": yy[nn_mask].astype(np.float64),
            "nn_yaw": yaw_grid[nn_mask].astype(np.float64),
            "nn_pitch": pitch_grid[nn_mask].astype(np.float64),
            "nn_conf": support[nn_mask].astype(np.float64),
        }

        if override_active:
            print(
                f"[CenterMatch] {eye_name}: axis_x=({x_min:.2f},{x_max:.2f}) "
                f"axis_y=({y_min:.2f},{y_max:.2f}) template_center_override=({tmpl_mu_x:.2f},{tmpl_mu_y:.2f}) "
                f"auto_center=({auto_mu_x:.2f},{auto_mu_y:.2f}) template_sigma=({tmpl_sig_x:.2f},{tmpl_sig_y:.2f})"
            )
        else:
            print(
                f"[CenterMatch] {eye_name}: axis_x=({x_min:.2f},{x_max:.2f}) "
                f"axis_y=({y_min:.2f},{y_max:.2f}) template_center=({tmpl_mu_x:.2f},{tmpl_mu_y:.2f}) "
                f"template_sigma=({tmpl_sig_x:.2f},{tmpl_sig_y:.2f})"
            )
        return meta

    @staticmethod
    def bilinear(x_axis, y_axis, grid, xq, yq):
        if xq < x_axis[0] or xq > x_axis[-1] or yq < y_axis[0] or yq > y_axis[-1]:
            return np.nan
        ix = int(np.searchsorted(x_axis, xq) - 1)
        iy = int(np.searchsorted(y_axis, yq) - 1)
        ix = max(0, min(ix, len(x_axis) - 2))
        iy = max(0, min(iy, len(y_axis) - 2))

        x0, x1 = float(x_axis[ix]), float(x_axis[ix + 1])
        y0, y1 = float(y_axis[iy]), float(y_axis[iy + 1])
        tx = 0.0 if x1 == x0 else (xq - x0) / (x1 - x0)
        ty = 0.0 if y1 == y0 else (yq - y0) / (y1 - y0)

        z00 = float(grid[iy, ix])
        z10 = float(grid[iy, ix + 1])
        z01 = float(grid[iy + 1, ix])
        z11 = float(grid[iy + 1, ix + 1])
        if not np.isfinite([z00, z10, z01, z11]).all():
            return np.nan
        return (
            (1 - tx) * (1 - ty) * z00
            + tx * (1 - ty) * z10
            + (1 - tx) * ty * z01
            + tx * ty * z11
        )

    @staticmethod
    def _linear_map_to_axis(v, vmin, vmax, axis):
        t = 0.0 if vmax <= vmin else np.clip((v - vmin) / (vmax - vmin), 0.0, 1.0)
        return float(axis[0] + t * (axis[-1] - axis[0]))

    @staticmethod
    def _geometric_median(points: np.ndarray, eps: float = 1e-4, max_iter: int = 64):
        """
        Estimate the hub of a multi-branch trajectory.
        This is less biased toward endpoint dwell patches than a density-mode fit.
        """
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] == 0:
            return None
        if pts.shape[0] == 1:
            return pts[0].copy()

        cur = np.median(pts, axis=0)
        for _ in range(max_iter):
            diff = pts - cur[None, :]
            dist = np.linalg.norm(diff, axis=1)
            near = dist < eps
            if np.any(near):
                return pts[np.flatnonzero(near)[0]].copy()

            weights = 1.0 / np.maximum(dist, eps)
            nxt = np.sum(pts * weights[:, None], axis=0) / np.sum(weights)
            if np.linalg.norm(nxt - cur) < eps:
                return nxt
            cur = nxt
        return cur

    @staticmethod
    def _nearest_cluster_mask(points: np.ndarray, center: np.ndarray, min_keep_n: int, keep_ratio: float = 0.35):
        """
        Keep only the nearest central cluster around a provisional hub.
        This removes branch endpoints and sparse off-trajectory noise before final center solve.
        """
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] == 0:
            return np.zeros((0,), dtype=bool)

        n = int(pts.shape[0])
        target_n = int(max(min_keep_n, round(keep_ratio * float(n))))
        target_n = max(1, min(target_n, n))
        dist = np.linalg.norm(pts - center[None, :], axis=1)
        order = np.argsort(dist)
        keep = np.zeros(n, dtype=bool)
        keep[order[:target_n]] = True
        return keep

    @staticmethod
    def _fit_tls_line(points: np.ndarray):
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 2:
            return None
        center = np.mean(pts, axis=0)
        uu, ss, vh = np.linalg.svd(pts - center[None, :], full_matrices=False)
        direction = vh[0]
        norm = np.linalg.norm(direction)
        if norm <= 1e-8:
            return None
        direction = direction / norm
        return center, direction

    @staticmethod
    def _line_intersection(line_a, line_b):
        if line_a is None or line_b is None:
            return None
        p1, d1 = line_a
        p2, d2 = line_b
        n1 = np.array([-d1[1], d1[0]], dtype=np.float64)
        n2 = np.array([-d2[1], d2[0]], dtype=np.float64)
        A = np.vstack([n1, n2])
        b = np.array([np.dot(n1, p1), np.dot(n2, p2)], dtype=np.float64)
        det = np.linalg.det(A)
        if abs(det) < 1e-6:
            return None
        return np.linalg.solve(A, b)

    @staticmethod
    def _angle_distance_mod_pi(a: np.ndarray, b: float):
        d = np.abs(a - float(b))
        return np.minimum(d, np.pi - d)

    @staticmethod
    def _select_directional_curve_sets(points: np.ndarray, center: np.ndarray, min_keep_n: int):
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < max(12, 2 * min_keep_n):
            return None, None, None, None

        rel = pts - center[None, :]
        radius = np.linalg.norm(rel, axis=1)
        active = radius >= np.percentile(radius, 10.0)
        if int(np.count_nonzero(active)) < max(10, min_keep_n):
            active = radius > 1e-6
        rel_active = rel[active]
        if rel_active.shape[0] < max(10, min_keep_n):
            return None, None, None, None

        ang_active = np.mod(np.arctan2(rel_active[:, 1], rel_active[:, 0]), np.pi)
        pos_radius = radius[radius > 0.0]
        base_w = float(np.percentile(pos_radius, 25.0)) if pos_radius.size > 0 else 1.0
        w_active = np.maximum(np.linalg.norm(rel_active, axis=1), base_w)
        bins = 48
        hist, edges = np.histogram(ang_active, bins=bins, range=(0.0, np.pi), weights=w_active)
        if float(np.sum(hist)) <= 1e-9:
            return None, None, None, None

        kernel = np.array([0.15, 0.35, 1.0, 0.35, 0.15], dtype=np.float64)
        hist_pad = np.r_[hist[-2:], hist, hist[:2]]
        hist_s = np.convolve(hist_pad, kernel / np.sum(kernel), mode="same")[2:-2]
        peak1 = int(np.argmax(hist_s))
        hist_masked = hist_s.copy()
        for off in range(-4, 5):
            hist_masked[(peak1 + off) % bins] = -np.inf
        peak2 = int(np.argmax(hist_masked))
        if not np.isfinite(hist_masked[peak2]):
            return None, None, None, None

        theta1 = 0.5 * (edges[peak1] + edges[peak1 + 1])
        theta2 = 0.5 * (edges[peak2] + edges[peak2 + 1])
        sep = abs(theta1 - theta2)
        sep = min(sep, np.pi - sep)
        if sep < np.deg2rad(18.0):
            return None, None, None, None

        angles = np.mod(np.arctan2(rel[:, 1], rel[:, 0]), np.pi)
        diff1 = TrajectoryCenterMatchingGridModel._angle_distance_mod_pi(angles, theta1)
        diff2 = TrajectoryCenterMatchingGridModel._angle_distance_mod_pi(angles, theta2)

        central_r = float(np.percentile(radius, 30.0)) if np.any(radius > 0.0) else 0.0
        central = radius <= central_r
        keep1 = (diff1 <= np.deg2rad(34.0)) | (central & (diff1 <= diff2 + np.deg2rad(6.0)))
        keep2 = (diff2 <= np.deg2rad(34.0)) | (central & (diff2 <= diff1 + np.deg2rad(6.0)))

        if int(np.count_nonzero(keep1)) < min_keep_n:
            keep1 = (diff1 <= np.deg2rad(44.0)) | (central & (diff1 <= diff2 + np.deg2rad(10.0)))
        if int(np.count_nonzero(keep2)) < min_keep_n:
            keep2 = (diff2 <= np.deg2rad(44.0)) | (central & (diff2 <= diff1 + np.deg2rad(10.0)))

        if int(np.count_nonzero(keep1)) < min_keep_n or int(np.count_nonzero(keep2)) < min_keep_n:
            return None, None, None, None

        dir1 = np.array([np.cos(theta1), np.sin(theta1)], dtype=np.float64)
        dir2 = np.array([np.cos(theta2), np.sin(theta2)], dtype=np.float64)
        return keep1, keep2, dir1, dir2

    @staticmethod
    def _fit_directional_quadratic_curve(points: np.ndarray, center: np.ndarray, direction: np.ndarray):
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 6:
            return None

        d = np.asarray(direction, dtype=np.float64)
        d_norm = np.linalg.norm(d)
        if d_norm <= 1e-8:
            return None
        d = d / d_norm
        n = np.array([-d[1], d[0]], dtype=np.float64)

        rel = pts - center[None, :]
        u = rel @ d
        v = rel @ n
        u_shift = float(np.median(u))
        u_local = u - u_shift
        if np.unique(np.round(u_local, 3)).size < 4:
            return None

        scale = float(max(np.percentile(np.abs(u_local), 70.0), 1.0))
        weights = 1.0 / (1.0 + (np.abs(u_local) / scale) ** 1.5)
        coeff = np.polyfit(u_local, v, deg=2, w=weights)

        u_lo, u_hi = np.percentile(u_local, [4.0, 96.0])
        if not np.isfinite([u_lo, u_hi]).all() or (u_hi - u_lo) < 1e-6:
            u_lo = float(np.min(u_local))
            u_hi = float(np.max(u_local))

        return {
            "origin": np.asarray(center, dtype=np.float64),
            "dir": d,
            "normal": n,
            "u_shift": u_shift,
            "coeff": np.asarray(coeff, dtype=np.float64),
            "u_min": float(u_lo),
            "u_max": float(u_hi),
        }

    @staticmethod
    def _sample_directional_curve(curve: dict, n: int = 240):
        if curve is None:
            return None
        u_local = np.linspace(float(curve["u_min"]), float(curve["u_max"]), int(max(32, n)))
        v = np.polyval(curve["coeff"], u_local)
        u_global = u_local + float(curve["u_shift"])
        return (
            np.asarray(curve["origin"], dtype=np.float64)[None, :]
            + u_global[:, None] * np.asarray(curve["dir"], dtype=np.float64)[None, :]
            + v[:, None] * np.asarray(curve["normal"], dtype=np.float64)[None, :]
        )

    @staticmethod
    def _curve_intersection_near_center(curve_a: dict, curve_b: dict, center: np.ndarray, max_mid_radius: float):
        pts_a = TrajectoryCenterMatchingGridModel._sample_directional_curve(curve_a)
        pts_b = TrajectoryCenterMatchingGridModel._sample_directional_curve(curve_b)
        if pts_a is None or pts_b is None:
            return None, None

        diff = pts_a[:, None, :] - pts_b[None, :, :]
        pair_dist = np.linalg.norm(diff, axis=2)
        midpoint = 0.5 * (pts_a[:, None, :] + pts_b[None, :, :])
        mid_radius = np.linalg.norm(midpoint - center[None, None, :], axis=2)
        if np.isfinite(max_mid_radius) and max_mid_radius > 0.0:
            allowed = mid_radius <= float(max_mid_radius)
            if np.any(allowed):
                pair_dist = np.where(allowed, pair_dist, np.inf)

        score = pair_dist + 0.18 * mid_radius
        if not np.isfinite(score).any():
            return None, None

        best_flat = int(np.nanargmin(score))
        ia, ib = np.unravel_index(best_flat, score.shape)
        best_mid = midpoint[ia, ib]
        return best_mid, {"pair_gap": float(pair_dist[ia, ib]), "mid_radius": float(mid_radius[ia, ib])}

    @staticmethod
    def _select_directional_line_sets(points: np.ndarray, center: np.ndarray, min_keep_n: int):
        pts = np.asarray(points, dtype=np.float64)
        rel = pts - center[None, :]
        radius = np.linalg.norm(rel, axis=1)
        if pts.shape[0] < max(12, 2 * min_keep_n):
            return None, None, None, None

        active = radius >= np.percentile(radius, 15.0)
        if int(np.count_nonzero(active)) < max(8, min_keep_n):
            active = radius > 1e-6
        rel_active = rel[active]
        pts_active = pts[active]
        if pts_active.shape[0] < max(8, min_keep_n):
            return None, None, None, None

        angles = np.mod(np.arctan2(rel_active[:, 1], rel_active[:, 0]), np.pi)
        bins = 36
        hist, edges = np.histogram(angles, bins=bins, range=(0.0, np.pi), weights=np.linalg.norm(rel_active, axis=1))
        if float(np.sum(hist)) <= 1e-9:
            return None, None, None, None

        hist_s = np.convolve(np.r_[hist[-1], hist, hist[0]], np.array([0.25, 0.5, 0.25]), mode="same")[1:-1]
        peak1 = int(np.argmax(hist_s))
        suppress = 3
        hist_masked = hist_s.copy()
        for off in range(-suppress, suppress + 1):
            hist_masked[(peak1 + off) % bins] = -np.inf
        peak2 = int(np.argmax(hist_masked))
        if not np.isfinite(hist_masked[peak2]):
            return None, None, None, None

        theta1 = 0.5 * (edges[peak1] + edges[peak1 + 1])
        theta2 = 0.5 * (edges[peak2] + edges[peak2 + 1])
        sep = abs(theta1 - theta2)
        sep = min(sep, np.pi - sep)
        if sep < np.deg2rad(20.0):
            return None, None, None, None

        dir1 = np.array([np.cos(theta1), np.sin(theta1)], dtype=np.float64)
        dir2 = np.array([np.cos(theta2), np.sin(theta2)], dtype=np.float64)
        perp1 = np.abs(rel[:, 0] * dir1[1] - rel[:, 1] * dir1[0])
        perp2 = np.abs(rel[:, 0] * dir2[1] - rel[:, 1] * dir2[0])
        along1 = np.abs(rel @ dir1)
        along2 = np.abs(rel @ dir2)

        thr1 = float(np.percentile(perp1[along1 > 1e-6], 55.0)) if np.any(along1 > 1e-6) else np.inf
        thr2 = float(np.percentile(perp2[along2 > 1e-6], 55.0)) if np.any(along2 > 1e-6) else np.inf
        keep1 = (along1 >= np.percentile(along1, 15.0)) & (perp1 <= thr1)
        keep2 = (along2 >= np.percentile(along2, 15.0)) & (perp2 <= thr2)

        if int(np.count_nonzero(keep1)) < min_keep_n or int(np.count_nonzero(keep2)) < min_keep_n:
            return None, None, None, None
        return keep1, keep2, dir1, dir2

    def _map_base_coord(self, eye_name: str, cx: float, cy: float, img_w: int, img_h: int):
        meta = self._eye_meta[eye_name]
        mode = self.base_map_mode
        if mode == "raw":
            return float(cx), float(cy), "raw"
        if img_w <= 1 or img_h <= 1:
            return float(cx), float(cy), "raw"

        if mode == "full_linear":
            x = self._linear_map_to_axis(float(cx), 0.0, float(img_w - 1), meta["x_axis"])
            y = self._linear_map_to_axis(float(cy), 0.0, float(img_h - 1), meta["y_axis"])
            return float(x), float(y), "full_linear"

        # eye_linear: scale realtime pixel coords to training pixel space.
        # The grid was built in raw training pixel coords; if the realtime
        # camera has a different resolution, we scale proportionally.
        if self._coord_scale is None and self._training_mid_x is not None:
            realtime_mid = int(img_w // 2)
            self._coord_scale = self._training_mid_x / max(1, realtime_mid)
            if abs(self._coord_scale - 1.0) > 0.01:
                print(
                    f"[CenterMatch] Resolution scale: realtime mid={realtime_mid}, "
                    f"training mid={self._training_mid_x:.1f}, scale={self._coord_scale:.4f}"
                )
            else:
                print(f"[CenterMatch] Resolution matches training (scale={self._coord_scale:.4f})")

        scale = self._coord_scale if self._coord_scale is not None else 1.0
        x = float(cx * scale)
        y = float(cy * scale)
        return x, y, "eye_linear"

    def _estimate_center_and_spread(self, eye_name: str, points: np.ndarray, times: np.ndarray = None):
        """
        Robust center from filtered inliers:
        1) remove non-finite points,
        2) drop earliest calibration segment,
        3) reject MAD outliers,
        4) solve center from two broad trajectory curves intersecting near the hub.
        """
        meta = self._eye_meta[eye_name]
        arr_raw = np.asarray(points, dtype=np.float64)
        if arr_raw.ndim != 2 or arr_raw.shape[0] < 3:
            return None

        n_raw = int(arr_raw.shape[0])
        keep_raw = np.ones(n_raw, dtype=bool)
        keep_raw &= np.isfinite(arr_raw[:, 0]) & np.isfinite(arr_raw[:, 1])
        valid_idx = np.flatnonzero(keep_raw)
        if valid_idx.size < 3:
            return None

        arr = arr_raw[valid_idx]
        t_arr = None
        if times is not None:
            t_tmp = np.asarray(times, dtype=np.float64).reshape(-1)
            if t_tmp.shape[0] == n_raw:
                t_arr = t_tmp[valid_idx]

        min_inlier_n = int(max(12, round(self.calib_min_inlier_fraction * float(max(1, valid_idx.size)))))

        # Stage A: drop earliest segment (typically no-glasses / unstable startup samples).
        a_keep = np.ones(arr.shape[0], dtype=bool)
        if t_arr is not None and arr.shape[0] >= max(16, min_inlier_n):
            t_rel = t_arr - float(np.nanmin(t_arr))
            cand = t_rel >= self.calib_initial_drop_sec
            if int(np.count_nonzero(cand)) >= min_inlier_n:
                a_keep = cand
        idx_a = valid_idx[a_keep]
        arr_a = arr_raw[idx_a]
        if arr_a.shape[0] < 3:
            idx_a = valid_idx
            arr_a = arr_raw[idx_a]

        # Stage B: robust MAD outlier rejection around median.
        mx = float(np.median(arr_a[:, 0]))
        my = float(np.median(arr_a[:, 1]))
        mad_x = float(np.median(np.abs(arr_a[:, 0] - mx)))
        mad_y = float(np.median(np.abs(arr_a[:, 1] - my)))
        sig_x_mad = max(1.4826 * mad_x, 0.01 * meta["span_x"], 1e-6)
        sig_y_mad = max(1.4826 * mad_y, 0.01 * meta["span_y"], 1e-6)
        b_keep = (
            (np.abs(arr_a[:, 0] - mx) <= self.calib_mad_sigma * sig_x_mad)
            & (np.abs(arr_a[:, 1] - my) <= self.calib_mad_sigma * sig_y_mad)
        )
        if int(np.count_nonzero(b_keep)) >= min_inlier_n:
            idx_b = idx_a[b_keep]
        else:
            idx_b = idx_a
        arr_b = arr_raw[idx_b]
        if arr_b.shape[0] < 3:
            return None

        # Stage C: compute density only as a diagnostic; do not hard-prune by density.
        bins = 72
        H_b, xedges_b, yedges_b = np.histogram2d(arr_b[:, 0], arr_b[:, 1], bins=(bins, bins))
        H_b = cv2.GaussianBlur(H_b.astype(np.float32), (0, 0), sigmaX=1.35, sigmaY=1.35)
        if float(np.sum(H_b)) <= 1e-9:
            dens = np.ones(arr_b.shape[0], dtype=np.float64)
        else:
            x_bin = np.searchsorted(xedges_b, arr_b[:, 0], side="right") - 1
            y_bin = np.searchsorted(yedges_b, arr_b[:, 1], side="right") - 1
            x_bin = np.clip(x_bin, 0, bins - 1).astype(np.int32)
            y_bin = np.clip(y_bin, 0, bins - 1).astype(np.int32)
            dens = H_b[y_bin, x_bin].astype(np.float64)
        dens_thr = float(np.percentile(dens, self.calib_density_percentile)) if dens.size > 0 else np.nan
        density_keep = dens >= dens_thr if np.isfinite(dens_thr) else np.ones(arr_b.shape[0], dtype=bool)

        work = arr_b
        idx_work = idx_b

        center_guess = self._geometric_median(work)
        if center_guess is None or not np.isfinite(center_guess).all():
            center_guess = np.mean(work, axis=0)

        # Stage D: split the broad MAD-filtered cloud into two dominant curved branches.
        curve_keep1, curve_keep2, dir1, dir2 = self._select_directional_curve_sets(
            work,
            center_guess,
            min_inlier_n,
        )

        idx_final = idx_work.copy()
        curve_dbg = {"pair_gap": np.nan, "mid_radius": np.nan, "used_curve_intersection": False}
        intersection = None
        if curve_keep1 is not None and curve_keep2 is not None:
            curve1 = self._fit_directional_quadratic_curve(work[curve_keep1], center_guess, dir1)
            curve2 = self._fit_directional_quadratic_curve(work[curve_keep2], center_guess, dir2)
            rad = np.linalg.norm(work - center_guess[None, :], axis=1)
            max_mid_radius = float(np.percentile(rad, 42.0)) if np.any(np.isfinite(rad)) else np.inf
            intersection, curve_dbg = self._curve_intersection_near_center(
                curve1,
                curve2,
                center_guess,
                max_mid_radius=max_mid_radius,
            )
            if intersection is not None and np.isfinite(intersection).all():
                cx = float(intersection[0])
                cy = float(intersection[1])
                curve_dbg["used_curve_intersection"] = True
            else:
                intersection = None

        if intersection is None:
            line_keep1, line_keep2, _, _ = self._select_directional_line_sets(work, center_guess, min_inlier_n)
            if line_keep1 is not None and line_keep2 is not None:
                line1 = self._fit_tls_line(work[line_keep1])
                line2 = self._fit_tls_line(work[line_keep2])
                line_intersection = self._line_intersection(line1, line2)
                if line_intersection is not None and np.isfinite(line_intersection).all():
                    cx = float(line_intersection[0])
                    cy = float(line_intersection[1])
                else:
                    gmed = self._geometric_median(work)
                    if gmed is None or not np.isfinite(gmed).all():
                        cx = float(np.median(work[:, 0]))
                        cy = float(np.median(work[:, 1]))
                    else:
                        cx = float(gmed[0])
                        cy = float(gmed[1])
            else:
                gmed = self._geometric_median(work)
                if gmed is None or not np.isfinite(gmed).all():
                    cx = float(np.median(work[:, 0]))
                    cy = float(np.median(work[:, 1]))
                else:
                    cx = float(gmed[0])
                    cy = float(gmed[1])

        sx0, sx1 = np.percentile(work[:, 0], [self.live_spread_lo_percentile, self.live_spread_hi_percentile])
        sy0, sy1 = np.percentile(work[:, 1], [self.live_spread_lo_percentile, self.live_spread_hi_percentile])
        sig_x = float(max((sx1 - sx0) * 0.7413, meta["min_live_sig_x"]))
        sig_y = float(max((sy1 - sy0) * 0.7413, meta["min_live_sig_y"]))

        inlier_mask = np.zeros(n_raw, dtype=bool)
        inlier_mask[idx_final] = True

        stats = {
            "n_raw": int(n_raw),
            "n_valid": int(valid_idx.size),
            "n_after_initial_drop": int(arr_a.shape[0]),
            "n_after_mad": int(arr_b.shape[0]),
            "n_after_density": int(np.count_nonzero(density_keep)),
            "n_inlier": int(idx_final.shape[0]),
            "n_outlier": int(n_raw - idx_final.shape[0]),
            "curve_pair_gap": float(curve_dbg.get("pair_gap", np.nan)),
            "curve_mid_radius": float(curve_dbg.get("mid_radius", np.nan)),
            "used_curve_intersection": bool(curve_dbg.get("used_curve_intersection", False)),
        }

        return {
            "cx": cx,
            "cy": cy,
            "sig_x": sig_x,
            "sig_y": sig_y,
            "n": int(idx_final.shape[0]),
            "inlier_mask_raw": inlier_mask,
            "stats": stats,
        }

    def reset_calibration(self, start_now: bool = False):
        with self._lock:
            self._state = {
                "left": self._new_eye_state(),
                "right": self._new_eye_state(),
            }
            self._last_fused = None
            self._last_selected_gaze = None
            self._last_fuse_mode = "none"
            self._last_disagree = False
            self._last_disagree_metrics = {"yaw": 0.0, "pitch": 0.0}
            self._last_eye_conf = {"left": np.nan, "right": np.nan}
            self._last_eye_preds = {"left": None, "right": None}
            self._last_lookup = {
                "left": {"bilinear_conf": np.nan, "lookup_conf": np.nan, "lookup_source": "none", "conf_floor": np.nan},
                "right": {"bilinear_conf": np.nan, "lookup_conf": np.nan, "lookup_source": "none", "conf_floor": np.nan},
            }
            self._last_base_xy = {"left": (None, None), "right": (None, None)}
            self._last_query_xy = {"left": (None, None), "right": (None, None)}
            self._viz_cache = None
            self._viz_cache_ts = 0.0
            self._live_viz_cache = None
            self._live_viz_cache_ts = 0.0

            if not self.require_calibration:
                self._stage = "tracking"
                self._calibrated = True
                self._calib_started_ts = None
                self._calib_done_ts = time.time()
                self._active_calibration_session_id = None
            else:
                self._stage = "collecting" if start_now else "idle"
                self._calibrated = False
                self._calib_started_ts = time.time() if self._stage == "collecting" else None
                self._calib_done_ts = None
                self._active_calibration_session_id = (
                    self._make_calibration_session_id() if self._stage == "collecting" else None
                )

        if self._stage == "collecting":
            print("[CenterMatch] Calibration started.")
        elif self._stage == "tracking":
            print("[CenterMatch] Calibration bypassed; tracking directly.")
        return self._stage

    def start_calibration(self):
        if not self.require_calibration:
            return False, "Calibration disabled (--no-fast-calibration)."
        with self._lock:
            self._state["left"] = self._new_eye_state()
            self._state["right"] = self._new_eye_state()
            self._stage = "collecting"
            self._calibrated = False
            self._calib_started_ts = time.time()
            self._calib_done_ts = None
            self._active_calibration_session_id = self._make_calibration_session_id()
            self._last_fused = None
            self._last_selected_gaze = None
            self._last_fuse_mode = "none"
            self._last_eye_conf = {"left": np.nan, "right": np.nan}
            self._last_eye_preds = {"left": None, "right": None}
            self._last_lookup = {
                "left": {"bilinear_conf": np.nan, "lookup_conf": np.nan, "lookup_source": "none", "conf_floor": np.nan},
                "right": {"bilinear_conf": np.nan, "lookup_conf": np.nan, "lookup_source": "none", "conf_floor": np.nan},
            }
            self._last_base_xy = {"left": (None, None), "right": (None, None)}
            self._last_query_xy = {"left": (None, None), "right": (None, None)}
            self._viz_cache = None
            self._viz_cache_ts = 0.0
            self._live_viz_cache = None
            self._live_viz_cache_ts = 0.0
        print("[CenterMatch] Calibration started (manual).")
        return True, "Calibration started."

    def _can_finish_calibration_locked(self):
        if self._stage != "collecting":
            return False
        for eye in self._active_eyes:
            if len(self._state[eye]["calib_points"]) < self.calib_min_samples_per_eye:
                return False
        return True

    def finish_calibration(self, force: bool = False):
        with self._lock:
            if self._calibrated and self._stage == "tracking":
                return True, "Calibration already finished."
            if self._stage != "collecting":
                return False, "Calibration is not active."

            ln = len(self._state["left"]["calib_points"])
            rn = len(self._state["right"]["calib_points"])
            active_counts = {eye: len(self._state[eye]["calib_points"]) for eye in self._active_eyes}
            if not force and any(count < self.calib_min_samples_per_eye for count in active_counts.values()):
                active_txt = ", ".join(f"{eye}={active_counts[eye]}" for eye in self._active_eyes)
                return False, (
                    f"Not enough calibration samples yet for selected eye(s): {active_txt}, "
                    f"need>={self.calib_min_samples_per_eye}"
                )

            left_arr = np.asarray(self._state["left"]["calib_points"], dtype=np.float64)
            right_arr = np.asarray(self._state["right"]["calib_points"], dtype=np.float64)
            left_ts = np.asarray(self._state["left"]["calib_times"], dtype=np.float64)
            right_ts = np.asarray(self._state["right"]["calib_times"], dtype=np.float64)
            session_id = self._active_calibration_session_id or self._make_calibration_session_id()
            left_est = (
                self._estimate_center_and_spread("left", left_arr, left_ts)
                if "left" in self._active_eyes
                else None
            )
            right_est = (
                self._estimate_center_and_spread("right", right_arr, right_ts)
                if "right" in self._active_eyes
                else None
            )
            failed_eyes = []
            if "left" in self._active_eyes and left_est is None:
                failed_eyes.append("left")
            if "right" in self._active_eyes and right_est is None:
                failed_eyes.append("right")
            if failed_eyes:
                self._save_calibration_session(
                    session_id=session_id,
                    left_arr=left_arr,
                    right_arr=right_arr,
                    left_ts=left_ts,
                    right_ts=right_ts,
                    left_est=left_est,
                    right_est=right_est,
                    success=False,
                    error_message="Calibration failed: not enough valid points.",
                )
                failed_txt = ", ".join(failed_eyes)
                return False, f"Calibration failed for selected eye(s): {failed_txt}."

            if left_est is not None:
                self._state["left"]["calib_center_x"] = float(left_est["cx"])
                self._state["left"]["calib_center_y"] = float(left_est["cy"])
                self._state["left"]["calib_sig_x"] = float(left_est["sig_x"])
                self._state["left"]["calib_sig_y"] = float(left_est["sig_y"])
                self._state["left"]["calib_inlier_mask"] = left_est.get("inlier_mask_raw")
                self._state["left"]["calib_est_stats"] = left_est.get("stats")

            if right_est is not None:
                self._state["right"]["calib_center_x"] = float(right_est["cx"])
                self._state["right"]["calib_center_y"] = float(right_est["cy"])
                self._state["right"]["calib_sig_x"] = float(right_est["sig_x"])
                self._state["right"]["calib_sig_y"] = float(right_est["sig_y"])
                self._state["right"]["calib_inlier_mask"] = right_est.get("inlier_mask_raw")
                self._state["right"]["calib_est_stats"] = right_est.get("stats")

            self._stage = "tracking"
            self._calibrated = True
            self._calib_done_ts = time.time()
            self._viz_cache = None
            self._viz_cache_ts = 0.0
            self._live_viz_cache = None
            self._live_viz_cache_ts = 0.0
            self._active_calibration_session_id = None

        self._save_calibration_session(
            session_id=session_id,
            left_arr=left_arr,
            right_arr=right_arr,
            left_ts=left_ts,
            right_ts=right_ts,
            left_est=left_est,
            right_est=right_est,
            success=True,
        )
        msg_parts = [f"Calibration finished for eye_selection={self.eye_selection}."]
        if left_est is not None:
            msg_parts.append(
                f"Left center=({left_est['cx']:.2f},{left_est['cy']:.2f}), "
                f"inliers={left_est['n']} from raw={left_est['stats']['n_raw']}"
            )
        if right_est is not None:
            msg_parts.append(
                f"Right center=({right_est['cx']:.2f},{right_est['cy']:.2f}), "
                f"inliers={right_est['n']} from raw={right_est['stats']['n_raw']}"
            )
        msg = " ".join(msg_parts)
        print(f"[CenterMatch] {msg}")
        return True, msg

    def _apply_calibrated_mapping(self, eye_name: str, x_base: float, y_base: float):
        meta = self._eye_meta[eye_name]
        st = self._state[eye_name]

        if not self._calibrated:
            st["last_alpha"] = 0.0
            return (
                float(np.clip(x_base, meta["x_min"], meta["x_max"])),
                float(np.clip(y_base, meta["y_min"], meta["y_max"])),
                0.0,
            )

        cx0 = st["calib_center_x"]
        cy0 = st["calib_center_y"]
        sx0 = st["calib_sig_x"]
        sy0 = st["calib_sig_y"]
        if cx0 is None or cy0 is None or sx0 is None or sy0 is None:
            st["last_alpha"] = 0.0
            return (
                float(np.clip(x_base, meta["x_min"], meta["x_max"])),
                float(np.clip(y_base, meta["y_min"], meta["y_max"])),
                0.0,
            )

        sx_ratio = float(np.clip(meta["tmpl_sig_x"] / max(sx0, meta["min_live_sig_x"]), self.center_scale_min, self.center_scale_max))
        sy_ratio = float(np.clip(meta["tmpl_sig_y"] / max(sy0, meta["min_live_sig_y"]), self.center_scale_min, self.center_scale_max))

        x_shift = float(x_base + (meta["tmpl_mu_x"] - cx0))
        y_shift = float(y_base + (meta["tmpl_mu_y"] - cy0))

        x_scaled = float(meta["tmpl_mu_x"] + (x_base - cx0) * sx_ratio)
        y_scaled = float(meta["tmpl_mu_y"] + (y_base - cy0) * sy_ratio)

        x_m = float((1.0 - self.center_scale_blend) * x_shift + self.center_scale_blend * x_scaled)
        y_m = float((1.0 - self.center_scale_blend) * y_shift + self.center_scale_blend * y_scaled)

        max_dx = self.center_max_shift_ratio * meta["span_x"]
        max_dy = self.center_max_shift_ratio * meta["span_y"]
        x_m = float(x_shift + np.clip(x_m - x_shift, -max_dx, max_dx))
        y_m = float(y_shift + np.clip(y_m - y_shift, -max_dy, max_dy))

        x_m = float(np.clip(x_m, meta["x_min"], meta["x_max"]))
        y_m = float(np.clip(y_m, meta["y_min"], meta["y_max"]))
        st["last_alpha"] = 1.0
        return x_m, y_m, 1.0

    def _map_base_points_to_display(self, eye_name: str, points: np.ndarray, calibrated: bool):
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] == 0:
            return np.zeros((0, 2), dtype=np.float64)
        keep = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
        pts = pts[keep]
        if pts.shape[0] == 0:
            return np.zeros((0, 2), dtype=np.float64)

        meta = self._eye_meta[eye_name]
        if not calibrated:
            out = pts.copy()
            out[:, 0] = np.clip(out[:, 0], meta["x_min"], meta["x_max"])
            out[:, 1] = np.clip(out[:, 1], meta["y_min"], meta["y_max"])
            return out

        st = self._state[eye_name]
        cx0 = st["calib_center_x"]
        cy0 = st["calib_center_y"]
        sx0 = st["calib_sig_x"]
        sy0 = st["calib_sig_y"]
        if cx0 is None or cy0 is None or sx0 is None or sy0 is None:
            out = pts.copy()
            out[:, 0] = np.clip(out[:, 0], meta["x_min"], meta["x_max"])
            out[:, 1] = np.clip(out[:, 1], meta["y_min"], meta["y_max"])
            return out

        sx_ratio = float(
            np.clip(
                meta["tmpl_sig_x"] / max(sx0, meta["min_live_sig_x"]),
                self.center_scale_min,
                self.center_scale_max,
            )
        )
        sy_ratio = float(
            np.clip(
                meta["tmpl_sig_y"] / max(sy0, meta["min_live_sig_y"]),
                self.center_scale_min,
                self.center_scale_max,
            )
        )

        x_shift = pts[:, 0] + (meta["tmpl_mu_x"] - cx0)
        y_shift = pts[:, 1] + (meta["tmpl_mu_y"] - cy0)

        x_scaled = meta["tmpl_mu_x"] + (pts[:, 0] - cx0) * sx_ratio
        y_scaled = meta["tmpl_mu_y"] + (pts[:, 1] - cy0) * sy_ratio

        x_m = (1.0 - self.center_scale_blend) * x_shift + self.center_scale_blend * x_scaled
        y_m = (1.0 - self.center_scale_blend) * y_shift + self.center_scale_blend * y_scaled

        max_dx = self.center_max_shift_ratio * meta["span_x"]
        max_dy = self.center_max_shift_ratio * meta["span_y"]
        x_m = x_shift + np.clip(x_m - x_shift, -max_dx, max_dx)
        y_m = y_shift + np.clip(y_m - y_shift, -max_dy, max_dy)

        out = np.column_stack(
            [
                np.clip(x_m, meta["x_min"], meta["x_max"]),
                np.clip(y_m, meta["y_min"], meta["y_max"]),
            ]
        )
        return out.astype(np.float64, copy=False)

    def _nearest_supported_value(self, eye_name: str, xq: float, yq: float):
        meta = self._eye_meta[eye_name]
        if meta["nn_x"].size == 0:
            return None
        dx = (meta["nn_x"] - xq) / (meta["tmpl_sig_x"] + 1e-6)
        dy = (meta["nn_y"] - yq) / (meta["tmpl_sig_y"] + 1e-6)
        d2 = dx * dx + dy * dy
        i = int(np.argmin(d2))
        if not np.isfinite(d2[i]) or d2[i] > (self.nearest_max_sigma ** 2):
            return None
        return (
            float(meta["nn_yaw"][i]),
            float(meta["nn_pitch"][i]),
            float(max(meta["nn_conf"][i], 0.0)),
        )

    def _query_eye(self, eye_name: str, xq: float, yq: float):
        meta = self._eye_meta[eye_name]
        yaw = self.bilinear(meta["x_axis"], meta["y_axis"], meta["yaw_grid"], xq, yq)
        pitch = self.bilinear(meta["x_axis"], meta["y_axis"], meta["pitch_grid"], xq, yq)
        conf = self.bilinear(meta["x_axis"], meta["y_axis"], meta["support_grid"], xq, yq)
        bilinear_conf = _to_float_scalar(conf)
        bilinear_conf = np.nan if bilinear_conf is None else bilinear_conf
        source = "bilinear"
        yaw_f = _to_float_scalar(yaw)
        pitch_f = _to_float_scalar(pitch)
        conf_f = _to_float_scalar(conf)
        if yaw_f is None or pitch_f is None or conf_f is None or conf_f < meta["conf_floor"]:
            nn = self._nearest_supported_value(eye_name, xq, yq)
            if nn is not None:
                yaw_f, pitch_f, conf_f = nn
                source = "nearest"
            else:
                source = "invalid"
                yaw_f = np.nan
                pitch_f = np.nan
                conf_f = np.nan
        return float(yaw_f), float(pitch_f), float(conf_f), bilinear_conf, source

    def _collect_points_locked(self, base_xy: dict):
        # keep runtime history for plotting
        for eye in ("left", "right"):
            bx, by = base_xy.get(eye, (None, None))
            if bx is None or by is None:
                continue
            self._state[eye]["runtime_points"].append((float(bx), float(by)))

        # auto-start calibration on first valid points if enabled
        if self.require_calibration and (not self._calibrated) and self._stage == "idle" and self.calib_auto_start:
            if any(base_xy[eye][0] is not None for eye in self._active_eyes):
                self._stage = "collecting"
                self._calib_started_ts = time.time()

        if self._stage != "collecting":
            return
        for eye in self._active_eyes:
            bx, by = base_xy.get(eye, (None, None))
            if bx is None or by is None:
                continue
            now_ts = float(time.time())
            self._state[eye]["calib_points"].append((float(bx), float(by)))
            self._state[eye]["calib_times"].append(now_ts)
            self._state[eye]["calib_inlier_mask"] = None
            self._state[eye]["calib_est_stats"] = None

    def predict(self, left: dict, right: dict):
        preds = []
        weights = []
        query_xy = {"left": (None, None), "right": (None, None)}
        base_xy = {"left": (None, None), "right": (None, None)}
        eye_conf = {"left": np.nan, "right": np.nan}
        self._last_eye_preds = {"left": None, "right": None}
        lookup_dbg = {
            "left": {"bilinear_conf": np.nan, "lookup_conf": np.nan, "lookup_source": "none", "conf_floor": np.nan},
            "right": {"bilinear_conf": np.nan, "lookup_conf": np.nan, "lookup_source": "none", "conf_floor": np.nan},
        }

        # Step 1: map raw runtime coords to base grid-space coords.
        for eye_name, det in (("left", left), ("right", right)):
            if det["cx_img"] is None or det["cy_img"] is None:
                continue
            iw = int(det.get("img_w", 0) or 0)
            ih = int(det.get("img_h", 0) or 0)
            xb, yb, mode = self._map_base_coord(
                eye_name,
                float(det["cx_img"]),
                float(det["cy_img"]),
                iw,
                ih,
            )
            base_xy[eye_name] = (xb, yb)
            self._state[eye_name]["last_map_mode"] = str(mode)

        # Step 2: collect calibration trajectory points.
        with self._lock:
            self._collect_points_locked(base_xy)
            stage = self._stage
            started_ts = self._calib_started_ts
            can_finish = self._can_finish_calibration_locked()

        # Optional auto-finish (default off for two-stage manual experiment flow).
        if self.calib_auto_finish and stage == "collecting" and started_ts is not None:
            elapsed = float(time.time() - started_ts)
            if elapsed >= self.calib_duration_sec and can_finish:
                self.finish_calibration(force=False)

        with self._lock:
            calibrated = bool(self._calibrated)
            stage = self._stage

        # During calibration stage, provide points for logging/scatter only.
        if self.require_calibration and not calibrated:
            self._last_selected_gaze = None
            self._last_fused = None
            self._last_fuse_mode = "none"
            query_xy = {
                "left": base_xy["left"],
                "right": base_xy["right"],
            }
            self._remember_live_points(base_xy, query_xy, use_query=False)
            _dbg_log(
                f"center_match_{int(time.time() * 1000)}",
                "H5",
                "real_time_et_edge_gaze_trajectory_center_matching.py:TrajectoryCenterMatchingGridModel.predict",
                "Calibration collecting",
                {
                    "stage": stage,
                    "left_base": base_xy["left"],
                    "right_base": base_xy["right"],
                    "left_n": int(len(self._state["left"]["calib_points"])),
                    "right_n": int(len(self._state["right"]["calib_points"])),
                },
            )
            return None, None, query_xy

        # Step 3: tracking mode - map by calibration center matching and query gaze field.
        for eye_name in self._active_eyes:
            xb, yb = base_xy[eye_name]
            if xb is None or yb is None:
                continue
            meta = self._eye_meta[eye_name]
            xq, yq, _ = self._apply_calibrated_mapping(eye_name, xb, yb)
            query_xy[eye_name] = (xq, yq)

            y, p, c, bilinear_c, src = self._query_eye(eye_name, xq, yq)
            lookup_dbg[eye_name] = {
                "bilinear_conf": float(bilinear_c),
                "lookup_conf": float(c) if _to_float_scalar(c) is not None else np.nan,
                "lookup_source": str(src),
                "conf_floor": float(meta["conf_floor"]),
            }
            if _all_finite_scalars(y, p, c):
                w = float(np.clip(max(c, 0.0) / (meta["conf_scale"] + 1e-6), 0.05, 8.0))
                preds.append((eye_name, float(y), float(p), float(max(c, 0.0))))
                weights.append(w)
                eye_conf[eye_name] = float(max(c, 0.0))
                self._last_eye_preds[eye_name] = {
                    "yaw": float(y),
                    "pitch": float(p),
                    "conf": float(max(c, 0.0)),
                }

        self._remember_live_points(base_xy, query_xy, use_query=calibrated)
        _dbg_log(
            f"center_match_{int(time.time() * 1000)}",
            "H5",
            "real_time_et_edge_gaze_trajectory_center_matching.py:TrajectoryCenterMatchingGridModel.predict",
            "Center-match query summary",
            {
                "stage": stage,
                "left_base": base_xy["left"],
                "right_base": base_xy["right"],
                "left_query": query_xy["left"],
                "right_query": query_xy["right"],
                "left_n": int(len(self._state["left"]["calib_points"])),
                "right_n": int(len(self._state["right"]["calib_points"])),
                "pred_count": int(len(preds)),
            },
        )

        if len(preds) == 0:
            self._last_lookup = lookup_dbg
            self._last_selected_gaze = None
            self._last_fused = None
            self._last_fuse_mode = "none"
            return None, None, query_xy

        # Step 4: robust left/right fusion.
        self._last_eye_conf = {"left": float(eye_conf["left"]), "right": float(eye_conf["right"])}
        self._last_lookup = lookup_dbg
        self._last_disagree = False
        self._last_disagree_metrics = {"yaw": 0.0, "pitch": 0.0}
        if len(preds) == 1:
            yaw = float(preds[0][1])
            pitch = float(preds[0][2])
            if self.eye_selection in ("L", "R"):
                self._last_fuse_mode = f"selected_{preds[0][0]}"
            else:
                self._last_fuse_mode = f"single_{preds[0][0]}"
        elif len(preds) >= 2:
            yaw_gap = abs(float(preds[0][1]) - float(preds[1][1]))
            pitch_gap = abs(float(preds[0][2]) - float(preds[1][2]))
            self._last_disagree_metrics = {"yaw": float(yaw_gap), "pitch": float(pitch_gap)}
            disagree = (yaw_gap > self.eye_disagree_yaw_thresh) or (pitch_gap > self.eye_disagree_pitch_thresh)
            self._last_disagree = bool(disagree)
            if disagree:
                pick_idx = 0
                if self.eye_disagree_policy == "prev_consistent" and self._last_fused is not None:
                    py, pp = self._last_fused
                    d0 = (float(preds[0][1]) - py) ** 2 + (float(preds[0][2]) - pp) ** 2
                    d1 = (float(preds[1][1]) - py) ** 2 + (float(preds[1][2]) - pp) ** 2
                    if abs(d0 - d1) > 1e-6:
                        pick_idx = 0 if d0 < d1 else 1
                    else:
                        pick_idx = 0 if weights[0] >= weights[1] else 1
                else:
                    pick_idx = 0 if weights[0] >= weights[1] else 1
                yaw = float(preds[pick_idx][1])
                pitch = float(preds[pick_idx][2])
                self._last_fuse_mode = f"disagree_{preds[pick_idx][0]}"
            else:
                den = float(sum(weights)) + 1e-8
                yaw = sum(preds[i][1] * weights[i] for i in range(len(preds))) / den
                pitch = sum(preds[i][2] * weights[i] for i in range(len(preds))) / den
                self._last_fuse_mode = "weighted"
        else:
            den = float(sum(weights)) + 1e-8
            yaw = sum(preds[i][1] * weights[i] for i in range(len(preds))) / den
            pitch = sum(preds[i][2] * weights[i] for i in range(len(preds))) / den
            self._last_fuse_mode = "weighted"

        self._last_selected_gaze = (float(yaw), float(pitch))
        self._last_fused = (float(yaw), float(pitch))
        return (float(yaw), float(pitch)), preds, query_xy

    def _build_live_gazefield_viz(self):
        with self._lock:
            stage = self._stage
            calibrated = bool(self._calibrated)
            base_xy = dict(self._last_base_xy)
            query_xy = dict(self._last_query_xy)
            lookup = {
                "left": dict(self._last_lookup["left"]),
                "right": dict(self._last_lookup["right"]),
            }
            eye_preds = {
                eye: None if self._last_eye_preds[eye] is None else dict(self._last_eye_preds[eye])
                for eye in ("left", "right")
            }
            calib_centers = {
                eye: (
                    self._state[eye]["calib_center_x"],
                    self._state[eye]["calib_center_y"],
                )
                for eye in ("left", "right")
            }

        active_eyes = tuple(self._active_eyes)
        if not active_eyes:
            return None

        fig, axes = plt.subplots(len(active_eyes), 2, figsize=(11.4, 4.5 * len(active_eyes)), squeeze=False)
        for row_idx, eye in enumerate(active_eyes):
            meta = self._eye_meta[eye]
            cx0, cy0 = calib_centers[eye]
            px, py = query_xy[eye] if calibrated else base_xy[eye]
            traj = np.asarray(meta.get("reference_points", np.zeros((0, 2))), dtype=np.float64)
            pred = eye_preds.get(eye)
            src = str(lookup[eye].get("lookup_source", "none"))
            conf = _to_float_scalar(lookup[eye].get("lookup_conf"))
            coord_name = "query" if calibrated else "base"
            info_lines = [f"grid={meta.get('grid_name', 'unknown')}"]
            info_lines.append(f"reference_n={int(traj.shape[0])}")
            if px is not None and py is not None:
                info_lines.append(f"{coord_name}=({float(px):.1f}, {float(py):.1f})")
            else:
                info_lines.append(f"{coord_name}=waiting for pupil")
            if pred is not None:
                info_lines.append(f"yaw={float(pred['yaw']):.2f} deg")
                info_lines.append(f"pitch={float(pred['pitch']):.2f} deg")
                info_lines.append(f"conf={float(pred['conf']):.2f} source={src}")
            else:
                conf_txt = "n/a" if conf is None else f"{conf:.2f}"
                info_lines.append(f"yaw/pitch unavailable")
                info_lines.append(f"conf={conf_txt} source={src}")

            for col_idx, (field_name, cmap_name) in enumerate((("yaw", "RdBu_r"), ("pitch", "RdBu_r"))):
                ax = axes[row_idx, col_idx]
                grid_key = f"{field_name}_grid"
                grid = np.ma.masked_invalid(meta[grid_key])
                vmin, vmax = _symmetric_deg_vlim(meta[grid_key])
                mesh = ax.pcolormesh(
                    meta["x_axis"],
                    meta["y_axis"],
                    grid,
                    shading="auto",
                    cmap=cmap_name,
                    vmin=vmin,
                    vmax=vmax,
                )
                fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.03, label="deg")

                if traj.shape[0] > 0:
                    ax.scatter(
                        traj[:, 0],
                        traj[:, 1],
                        s=10,
                        c="black",
                        alpha=0.28,
                        linewidths=0.0,
                        zorder=4,
                    )
                ax.plot(
                    meta["tmpl_mu_x"],
                    meta["tmpl_mu_y"],
                    marker="x",
                    markersize=10,
                    color="limegreen",
                    mew=2.0,
                )
                if cx0 is not None and cy0 is not None:
                    ax.plot(
                        float(cx0),
                        float(cy0),
                        marker="+",
                        markersize=12,
                        color="orange",
                        mew=2.0,
                        alpha=0.9,
                    )
                if px is not None and py is not None:
                    ax.scatter(
                        [float(px)],
                        [float(py)],
                        s=78,
                        c="red",
                        edgecolors="white",
                        linewidths=0.9,
                        zorder=5,
                    )

                ax.text(
                    0.02,
                    0.02,
                    "\n".join(info_lines),
                    transform=ax.transAxes,
                    fontsize=7.5,
                    color="white",
                    bbox={"facecolor": "black", "alpha": 0.52, "edgecolor": "none", "pad": 4.0},
                )
                ax.set_title(f"{eye.title()} {field_name.title()} gaze field")
                ax.set_xlabel(f"{eye}_grid_x")
                ax.set_ylabel(f"{eye}_grid_y")
                ax.invert_yaxis()
                ax.grid(False)

        if stage == "tracking" and calibrated:
            title = "Adaptive-convolution gaze fields with live center-matched pupil coordinate"
        elif stage == "collecting":
            title = "Adaptive-convolution gaze fields with live pupil coordinate (pre-calibration base coordinates)"
        else:
            title = "Adaptive-convolution gaze fields ready; start calibration to enable center matching"
        grid_line = " | ".join(
            f"{eye}={self._eye_meta[eye].get('grid_name', 'unknown')}" for eye in active_eyes
        )
        method_line = "Heatmap view follows adaptive_kernel_convolution_heatmaps.py display, with yaw=RdBu_r and pitch=RdBu_r."
        fig.suptitle(title + "\n" + grid_line + "\n" + method_line, fontsize=11)
        fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.93))
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        img = cv2.cvtColor(buf[:, :, :3].copy(), cv2.COLOR_RGB2BGR)
        plt.close(fig)
        return img

    def _build_calibration_viz(self):
        with self._lock:
            stage = self._stage
            calibrated = bool(self._calibrated)
            started_ts = self._calib_started_ts
            elapsed = None if started_ts is None else float(time.time() - started_ts)

            snap = {}
            for eye in ("left", "right"):
                st = self._state[eye]
                snap[eye] = {
                    "runtime_points": np.asarray(st["runtime_points"], dtype=np.float64),
                    "calib_points": np.asarray(st["calib_points"], dtype=np.float64),
                    "calib_times": np.asarray(st["calib_times"], dtype=np.float64),
                    "calib_center_x": st["calib_center_x"],
                    "calib_center_y": st["calib_center_y"],
                    "calib_inlier_mask": None if st["calib_inlier_mask"] is None else np.asarray(st["calib_inlier_mask"], dtype=bool),
                    "calib_est_stats": None if st["calib_est_stats"] is None else dict(st["calib_est_stats"]),
                }

        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
        for ax, eye, title in ((axes[0], "left", "Left eye"), (axes[1], "right", "Right eye")):
            meta = self._eye_meta[eye]
            cal = snap[eye]["calib_points"]
            cal_t = snap[eye]["calib_times"]
            run = snap[eye]["runtime_points"]
            inlier_mask = snap[eye]["calib_inlier_mask"]
            est_stats = snap[eye]["calib_est_stats"]
            cx = snap[eye]["calib_center_x"]
            cy = snap[eye]["calib_center_y"]

            if cal.shape[0] > 0:
                cs = np.linspace(0, 1, cal.shape[0])
                if inlier_mask is not None and inlier_mask.shape[0] == cal.shape[0]:
                    if int(np.count_nonzero(inlier_mask)) > 0:
                        ax.scatter(
                            cal[inlier_mask, 0],
                            cal[inlier_mask, 1],
                            c=cs[inlier_mask],
                            s=10,
                            cmap="viridis",
                            alpha=0.90,
                            label="calibration inliers",
                        )
                    if int(np.count_nonzero(~inlier_mask)) > 0:
                        ax.scatter(
                            cal[~inlier_mask, 0],
                            cal[~inlier_mask, 1],
                            c="lightgray",
                            s=20,
                            marker="x",
                            alpha=0.80,
                            label="filtered outliers",
                        )
                else:
                    ax.scatter(cal[:, 0], cal[:, 1], c=cs, s=9, cmap="viridis", alpha=0.85, label="calibration traj")
            elif run.shape[0] > 0:
                cs = np.linspace(0, 1, run.shape[0])
                ax.scatter(run[:, 0], run[:, 1], c=cs, s=7, cmap="viridis", alpha=0.55, label="runtime traj")

            ax.plot(meta["tmpl_mu_x"], meta["tmpl_mu_y"], marker="x", markersize=11, color="limegreen", mew=2.0, label="template center")
            if cx is not None and cy is not None:
                ax.plot(float(cx), float(cy), marker="+", markersize=14, color="red", mew=2.2, label="estimated origin center")
                ax.arrow(
                    float(cx),
                    float(cy),
                    float(meta["tmpl_mu_x"] - cx),
                    float(meta["tmpl_mu_y"] - cy),
                    color="red",
                    linewidth=1.8,
                    head_width=0.8,
                    head_length=1.0,
                    length_includes_head=True,
                    alpha=0.8,
                )
            if est_stats is not None:
                txt = (
                    f"raw={int(est_stats.get('n_raw', 0))}, "
                    f"inlier={int(est_stats.get('n_inlier', 0))}, "
                    f"outlier={int(est_stats.get('n_outlier', 0))}"
                )
                ax.text(
                    0.02,
                    0.02,
                    txt,
                    transform=ax.transAxes,
                    fontsize=8,
                    color="black",
                    bbox={"facecolor": "white", "alpha": 0.65, "edgecolor": "none"},
                )

            ax.set_title(f"{title} calibration")
            ax.set_xlabel(f"{eye}_base_x (grid space)")
            ax.set_ylabel(f"{eye}_base_y (grid space)")
            ax.invert_yaxis()
            ax.grid(alpha=0.2)
            ax.legend(loc="best", fontsize=8)

        if stage == "collecting":
            progress = 0.0 if elapsed is None else min(1.0, elapsed / self.calib_duration_sec)
            msg = (
                "Calibration recording: keep eyes fixed on origin while moving head "
                "down/up/left/right/upper-left/upper-right/down-left/down-right"
            )
            sub = (
                f"elapsed={0.0 if elapsed is None else elapsed:.1f}s / target={self.calib_duration_sec:.1f}s "
                f"progress={100.0 * progress:.0f}% "
                f"samples L/R=({snap['left']['calib_points'].shape[0]}/{snap['right']['calib_points'].shape[0]}) "
                "press '1' to stop recording and solve offline"
            )
        elif calibrated:
            msg = "Calibration finished. Tracking mode (press 'r' to recalibrate)."
            sub = (
                f"calib samples L/R=({snap['left']['calib_points'].shape[0]}/{snap['right']['calib_points'].shape[0]}) "
                f"fuse={self._last_fuse_mode} disagree={self._last_disagree}"
            )
        else:
            msg = "Calibration idle (press 'c' or 'r' to start recording)."
            sub = ""

        method_line = (
            "Template center: support-weighted centroid of high-support gaze-field region. "
            "Origin center: solved offline only after you stop recording with '1'."
        )
        title = msg + ("\n" + sub if sub else "") + "\n" + method_line
        fig.suptitle(title, fontsize=11)
        fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.92))
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        img = cv2.cvtColor(buf[:, :, :3].copy(), cv2.COLOR_RGB2BGR)
        plt.close(fig)
        return img

    def get_calibration_viz(self):
        now = time.time()
        if self._viz_cache is not None and (now - self._viz_cache_ts) < self.viz_refresh_sec:
            return self._viz_cache.copy()
        img = self._build_calibration_viz()
        self._viz_cache = img
        self._viz_cache_ts = now
        return img.copy()

    def get_live_gazefield_viz(self):
        now = time.time()
        if self._live_viz_cache is not None and (now - self._live_viz_cache_ts) < self.live_viz_refresh_sec:
            return self._live_viz_cache.copy()
        img = self._build_live_gazefield_viz()
        if img is None:
            return None
        self._live_viz_cache = img
        self._live_viz_cache_ts = now
        return img.copy()

    def debug_state(self):
        with self._lock:
            stage = self._stage
            calibrated = bool(self._calibrated)
            started_ts = self._calib_started_ts
            elapsed = None if started_ts is None else float(time.time() - started_ts)
            ln = int(len(self._state["left"]["calib_points"]))
            rn = int(len(self._state["right"]["calib_points"]))
            la = float(self._state["left"]["last_alpha"])
            ra = float(self._state["right"]["last_alpha"])

        return {
            # Fields expected by base.ETObserver
            "left_mode": self.base_map_mode,
            "right_mode": self.base_map_mode,
            "left_mode_locked": self.base_map_mode,
            "right_mode_locked": self.base_map_mode,
            "left_alpha": la,
            "right_alpha": ra,
            "left_n": ln,
            "right_n": rn,
            "eye_selection": self.eye_selection,
            "fuse_mode": self._last_fuse_mode,
            "eyes_disagree": bool(self._last_disagree),
            "yaw_gap": float(self._last_disagree_metrics.get("yaw", 0.0)),
            "pitch_gap": float(self._last_disagree_metrics.get("pitch", 0.0)),
            "left_conf": float(self._last_eye_conf.get("left", np.nan)),
            "right_conf": float(self._last_eye_conf.get("right", np.nan)),
            "left_bilinear_conf": float(self._last_lookup["left"].get("bilinear_conf", np.nan)),
            "right_bilinear_conf": float(self._last_lookup["right"].get("bilinear_conf", np.nan)),
            "left_lookup_conf": float(self._last_lookup["left"].get("lookup_conf", np.nan)),
            "right_lookup_conf": float(self._last_lookup["right"].get("lookup_conf", np.nan)),
            "left_lookup_source": str(self._last_lookup["left"].get("lookup_source", "none")),
            "right_lookup_source": str(self._last_lookup["right"].get("lookup_source", "none")),
            "left_conf_floor": float(self._last_lookup["left"].get("conf_floor", np.nan)),
            "right_conf_floor": float(self._last_lookup["right"].get("conf_floor", np.nan)),
            # Extra calibration diagnostics
            "calib_stage": stage,
            "calibrated": calibrated,
            "calib_elapsed_sec": None if elapsed is None else float(elapsed),
            "calib_target_sec": float(self.calib_duration_sec),
        }


def parse_args():
    p = argparse.ArgumentParser(
        description="Real-time ET gaze with ONNX pupil segmentation + fast trajectory-center calibration."
    )
    p.add_argument("--interface", dest="streaming_interface", type=str, default="usb", choices=["usb", "wifi"])
    p.add_argument("--profile", dest="profile_name", type=str, default="profile18")
    p.add_argument("--device-ip", type=str, default=None)
    p.add_argument("--update_iptables", default=False, action="store_true")

    # ONNX pupil detector args.
    p.add_argument(
        "--onnx-model",
        type=str,
        default=os.path.join(THIS_DIR, "..", "gazesam", "models", "FastSAM_s_pupil_INT8_320.onnx"),
        help="Path to the pupil-segmentation ONNX model.",
    )
    p.add_argument(
        "--onnx-provider",
        type=str,
        default="CPUExecutionProvider",
        help="Preferred ONNX Runtime provider. Falls back to CPU if unavailable.",
    )
    p.add_argument("--onnx-input-size", type=int, default=320)
    p.add_argument("--onnx-topk", type=int, default=12)
    p.add_argument(
        "--onnx-candidate-conf",
        type=float,
        default=0.05,
        help="Minimum raw ONNX candidate confidence considered during decoding.",
    )
    p.add_argument(
        "--onnx-mask-thresh",
        type=float,
        default=0.50,
        help="Probability threshold used to binarize decoded pupil masks.",
    )

    # Shared pupil tracking gates / ROI constraints.
    p.add_argument("--min-pupil-area", type=float, default=30.0)
    p.add_argument("--max-pupil-area", type=float, default=12000.0)
    p.add_argument("--canny-low", type=int, default=25)
    p.add_argument("--canny-high", type=int, default=110)
    p.add_argument("--roi-top-ratio", type=float, default=0.72)
    p.add_argument("--dark-percentile", type=float, default=15.0)
    p.add_argument("--track-radius-px", type=float, default=120.0)
    p.add_argument("--smooth-alpha", type=float, default=0.65)
    p.add_argument("--hold-frames", type=int, default=0)
    p.add_argument("--max-jump-px", type=float, default=40.0)
    p.add_argument("--min-edge-density", type=float, default=2.0)
    p.add_argument(
        "--rescue-score-thresh",
        type=float,
        default=0.35,
        help="Confidence needed to rescue a large inter-frame jump.",
    )
    p.add_argument("--fallback-delta", type=int, default=18)
    p.add_argument(
        "--primary-output-score-thresh",
        type=float,
        default=0.10,
        help="Minimum ONNX confidence for a pupil detection to be emitted as a trajectory point.",
    )
    p.add_argument(
        "--allow-fallback-output",
        action="store_true",
        help="Deprecated no-op retained for CLI compatibility.",
    )
    p.add_argument("--left-x-min-ratio", type=float, default=0.15)
    p.add_argument("--left-x-max-ratio", type=float, default=0.85)
    p.add_argument("--right-x-min-ratio", type=float, default=0.15)
    p.add_argument("--right-x-max-ratio", type=float, default=0.85)
    p.add_argument("--y-min-ratio", type=float, default=0.05)
    p.add_argument("--y-max-ratio", type=float, default=0.95)

    p.add_argument(
        "--left-grid-npz",
        type=str,
        default="gazefield/left_adaptive_conv_grid_rawcoord.npz",
    )
    p.add_argument(
        "--right-grid-npz",
        type=str,
        default="gazefield/right_adaptive_conv_grid_rawcoord.npz",
    )
    p.add_argument(
        "--heatmap-reference-csv",
        type=str,
        default="gazefield/P01_merged_pupil_yaw_pitch.csv",
        help="Merged pupil/yaw/pitch CSV used to generate the gaze field; its pupil samples are overlaid on the heatmap.",
    )
    p.add_argument(
        "--heatmap-summary-csv",
        type=str,
        default="data/P01_16lines/train_test_coordinates/summary_master_merged.csv",
        help="Summary CSV used to generate the adaptive-convolution gaze field; used to overlay the source pupil trajectory.",
    )
    p.add_argument(
        "--heatmap-angles-csv",
        type=str,
        default="data/P01_16lines/train_test_coordinates/P01_16lines_frameyawpitch_final2.csv",
        help="Yaw/pitch CSV paired with --heatmap-summary-csv; used to reproduce the source pupil trajectory overlay.",
    )

    # Fast trajectory-center calibration args.
    p.add_argument(
        "--base-map-mode",
        type=str,
        default="eye_linear",
        choices=["raw", "full_linear", "eye_linear"],
        help="Coordinate mapping before center matching.",
    )
    p.add_argument("--no-fast-calibration", action="store_true", help="Skip fast calibration and track directly.")
    p.add_argument("--calib-auto-start", action="store_true", default=False)
    p.add_argument("--no-calib-auto-start", dest="calib_auto_start", action="store_false")
    p.add_argument(
        "--calib-auto-finish",
        action="store_true",
        default=False,
        help="Automatically end calibration once duration and sample thresholds are met.",
    )
    p.add_argument("--calib-duration-sec", type=float, default=12.0)
    p.add_argument("--calib-min-samples-per-eye", type=int, default=120)
    p.add_argument("--calib-point-buffer", type=int, default=4000)
    p.add_argument("--runtime-point-buffer", type=int, default=1200)
    p.add_argument("--center-scale-blend", type=float, default=0.75)
    p.add_argument("--center-scale-min", type=float, default=0.75)
    p.add_argument("--center-scale-max", type=float, default=1.35)
    p.add_argument("--center-max-shift-ratio", type=float, default=0.22)
    p.add_argument(
        "--calib-initial-drop-sec",
        type=float,
        default=1.0,
        help="Ignore the earliest calibration segment before center estimation (helps remove no-glasses startup points).",
    )
    p.add_argument(
        "--calib-mad-sigma",
        type=float,
        default=4.0,
        help="MAD-based sigma threshold for spatial outlier rejection in calibration.",
    )
    p.add_argument(
        "--calib-density-percentile",
        type=float,
        default=70.0,
        help="Density percentile for selecting trajectory hub inliers.",
    )
    p.add_argument(
        "--calib-min-inlier-fraction",
        type=float,
        default=0.22,
        help="Minimum fraction of calibration points to keep after filtering (auto-relaxes filters if needed).",
    )
    p.add_argument("--support-core-percentile", type=float, default=60.0)
    p.add_argument(
        "--left-template-center-x",
        type=float,
        default=269.947791,
        help="Manual override for the left-eye gaze-field template center x coordinate.",
    )
    p.add_argument(
        "--left-template-center-y",
        type=float,
        default=160.801205,
        help="Manual override for the left-eye gaze-field template center y coordinate.",
    )
    p.add_argument(
        "--right-template-center-x",
        type=float,
        default=1009.666988,
        help="Manual override for the right-eye gaze-field template center x coordinate.",
    )
    p.add_argument(
        "--right-template-center-y",
        type=float,
        default=174.637066,
        help="Manual override for the right-eye gaze-field template center y coordinate.",
    )
    p.add_argument("--live-spread-lo-percentile", type=float, default=20.0)
    p.add_argument("--live-spread-hi-percentile", type=float, default=80.0)
    p.add_argument("--min-support-percentile", type=float, default=8.0)
    p.add_argument("--nearest-support-percentile", type=float, default=35.0)
    p.add_argument("--nearest-max-sigma", type=float, default=3.5)
    p.add_argument("--eye-disagree-yaw-thresh", type=float, default=10.0)
    p.add_argument("--eye-disagree-pitch-thresh", type=float, default=6.0)
    p.add_argument(
        "--eye-disagree-policy",
        type=str,
        choices=["best_conf", "prev_consistent"],
        default="prev_consistent",
    )
    p.add_argument("--viz-refresh-sec", type=float, default=0.35)

    p.add_argument("--print-every", type=int, default=10)
    p.add_argument("--plot-every", type=int, default=3)
    p.add_argument("--rgb-fov-x-deg", type=float, default=90.0)
    p.add_argument("--rgb-fov-y-deg", type=float, default=90.0)
    p.add_argument("--rgb-flip-x", action="store_true", default=False)
    p.add_argument("--rgb-flip-y", action="store_true", default=False)
    p.add_argument(
        "--phase1-silent-print-every",
        type=int,
        default=10_000_000,
        help="Observer print interval during Phase-1 calibration to keep terminal quiet.",
    )
    p.add_argument("--log-outdir", type=str, default="debug_logs")
    p.add_argument("--log-prefix", type=str, default="et_onnx_center_match")
    p.add_argument("--hampel-window", type=int, default=5)
    p.add_argument("--hampel-sigma", type=float, default=2.6)
    p.add_argument("--median-window", type=int, default=3)
    return p.parse_args()


def main():
    args = parse_args()
    if args.update_iptables and sys.platform.startswith("linux") and update_iptables is not None:
        update_iptables()

    aria.set_log_level(aria.Level.Info)
    device_client = aria.DeviceClient()
    client_config = aria.DeviceClientConfig()
    if args.device_ip:
        client_config.ip_v4_address = args.device_ip
    device_client.set_client_config(client_config)

    print("Connecting to Aria device...")
    device = device_client.connect()
    print("Connected.")

    streaming_manager = device.streaming_manager
    streaming_client = streaming_manager.streaming_client

    def _apply_streaming_config(sm):
        cfg = aria.StreamingConfig()
        cfg.profile_name = args.profile_name
        if args.streaming_interface == "usb":
            cfg.streaming_interface = aria.StreamingInterface.Usb
        else:
            cfg.streaming_interface = aria.StreamingInterface.Wifi
        cfg.security_options.use_ephemeral_certs = True
        sm.streaming_config = cfg

    def _reconnect_device():
        nonlocal device, streaming_manager, streaming_client
        try:
            device_client.disconnect(device)
        except Exception:
            pass
        time.sleep(0.5)
        device = device_client.connect()
        streaming_manager = device.streaming_manager
        streaming_client = streaming_manager.streaming_client
        _apply_streaming_config(streaming_manager)

    _apply_streaming_config(streaming_manager)

    print(f"Starting streaming with profile '{args.profile_name}' over {args.streaming_interface.upper()}...")
    last_err = None
    start_ok = False
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            if attempt > 1:
                print("[Streaming] reconnecting device before retry ...")
                _reconnect_device()
            print(f"[Streaming] start attempt {attempt}/{max_attempts} ...")
            streaming_manager.start_streaming()
            start_ok = True
            break
        except RuntimeError as e:
            last_err = e
            err_s = str(e)
            print(f"[Streaming] attempt {attempt} failed: {err_s}")
            _dbg_log(
                f"main_{int(time.time() * 1000)}",
                "H18",
                "real_time_et_edge_gaze_trajectory_center_matching.py:main",
                "start_streaming attempt failed",
                {
                    "attempt": int(attempt),
                    "error": err_s,
                    "streaming_state": str(streaming_manager.streaming_state),
                },
            )
            try:
                streaming_manager.stop_streaming()
            except Exception:
                pass
            time.sleep(1.0)
    if not start_ok:
        raise RuntimeError(f"Failed to start streaming after {max_attempts} attempts: {last_err}")
    print(f"Streaming state: {streaming_manager.streaming_state}")

    tracker = OnnxPupilTracker(
        onnx_model_path=args.onnx_model,
        onnx_provider=args.onnx_provider,
        onnx_input_size=args.onnx_input_size,
        onnx_topk=args.onnx_topk,
        onnx_candidate_conf=args.onnx_candidate_conf,
        onnx_mask_thresh=args.onnx_mask_thresh,
        min_pupil_area=args.min_pupil_area,
        max_pupil_area=args.max_pupil_area,
        track_radius_px=args.track_radius_px,
        smooth_alpha=args.smooth_alpha,
        hold_frames=args.hold_frames,
        max_jump_px=args.max_jump_px,
        rescue_score_thresh=args.rescue_score_thresh,
        primary_output_score_thresh=args.primary_output_score_thresh,
        allow_fallback_output=args.allow_fallback_output,
        left_x_min_ratio=args.left_x_min_ratio,
        left_x_max_ratio=args.left_x_max_ratio,
        right_x_min_ratio=args.right_x_min_ratio,
        right_x_max_ratio=args.right_x_max_ratio,
        y_min_ratio=args.y_min_ratio,
        y_max_ratio=args.y_max_ratio,
    )

    grid_model = TrajectoryCenterMatchingGridModel(
        args.left_grid_npz,
        args.right_grid_npz,
        base_map_mode=args.base_map_mode,
        require_calibration=not args.no_fast_calibration,
        calib_auto_start=args.calib_auto_start,
        calib_auto_finish=args.calib_auto_finish,
        calib_duration_sec=args.calib_duration_sec,
        calib_min_samples_per_eye=args.calib_min_samples_per_eye,
        calib_point_buffer=args.calib_point_buffer,
        runtime_point_buffer=args.runtime_point_buffer,
        center_scale_blend=args.center_scale_blend,
        center_scale_min=args.center_scale_min,
        center_scale_max=args.center_scale_max,
        center_max_shift_ratio=args.center_max_shift_ratio,
        calib_initial_drop_sec=args.calib_initial_drop_sec,
        calib_mad_sigma=args.calib_mad_sigma,
        calib_density_percentile=args.calib_density_percentile,
        calib_min_inlier_fraction=args.calib_min_inlier_fraction,
        support_core_percentile=args.support_core_percentile,
        left_template_center_x=args.left_template_center_x,
        left_template_center_y=args.left_template_center_y,
        right_template_center_x=args.right_template_center_x,
        right_template_center_y=args.right_template_center_y,
        live_spread_lo_percentile=args.live_spread_lo_percentile,
        live_spread_hi_percentile=args.live_spread_hi_percentile,
        min_support_percentile=args.min_support_percentile,
        nearest_support_percentile=args.nearest_support_percentile,
        nearest_max_sigma=args.nearest_max_sigma,
        eye_disagree_yaw_thresh=args.eye_disagree_yaw_thresh,
        eye_disagree_pitch_thresh=args.eye_disagree_pitch_thresh,
        eye_disagree_policy=args.eye_disagree_policy,
        viz_refresh_sec=args.viz_refresh_sec,
        heatmap_reference_csv=args.heatmap_reference_csv,
        heatmap_summary_csv=args.heatmap_summary_csv,
        heatmap_angles_csv=args.heatmap_angles_csv,
    )
    phase1_silent_print_every = int(max(10, args.phase1_silent_print_every))
    observer_print_every = args.print_every if args.no_fast_calibration else phase1_silent_print_every
    et_observer = OnnxETObserver(tracker, grid_model, print_every=observer_print_every, plot_every=args.plot_every)
    observer = CenterMatchStreamingObserver(
        et_observer=et_observer,
        grid_model=grid_model,
        rgb_fov_x_deg=args.rgb_fov_x_deg,
        rgb_fov_y_deg=args.rgb_fov_y_deg,
        rgb_flip_x=args.rgb_flip_x,
        rgb_flip_y=args.rgb_flip_y,
    )
    term_listener = TerminalCommandListener()
    term_listener.start()
    terminal_output_active = bool(args.no_fast_calibration)

    print("Fast calibration protocol:")
    print("1) Fix your eyes on one origin point.")
    print("2) Move head: down, up, left, right, upper-left, upper-right, down-left, down-right.")
    print("3) Keep eyes fixed on the same origin during all motions.")
    print("Phase 1: press 'c' or 'r' to start recording a calibration trajectory.")
    print("Recording continues until you type '1' or press key '1'; then center is solved offline from that session.")
    print("Phase 2: terminal gaze/pupil output resumes automatically after offline calibration.")
    print("Extra hotkeys: 'c' start new recording, 'r' reset and start new recording, 'f' force finish, ESC exit.")

    streaming_client.set_streaming_client_observer(observer)
    config = streaming_client.subscription_config
    config.subscriber_data_type = aria.StreamingDataType.EyeTrack | aria.StreamingDataType.Rgb
    config.message_queue_size[aria.StreamingDataType.EyeTrack] = 2
    config.message_queue_size[aria.StreamingDataType.Rgb] = 1
    streaming_client.subscription_config = config
    streaming_client.subscribe()
    print("Now streaming. Press ESC to stop.")

    cv2.namedWindow("Front RGB with gaze", cv2.WINDOW_NORMAL)
    cv2.namedWindow("EyeTrack (ONNX pupil)", cv2.WINDOW_NORMAL)
    cv2.namedWindow("EyeTrack (ONNX debug)", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Gaze Vector (center matching)", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Pupil in Gaze Field (center matching)", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Calibration (trajectory center matching)", cv2.WINDOW_NORMAL)

    try:
        while True:
            dbg = grid_model.debug_state()
            stage = str(dbg.get("calib_stage", "idle"))
            calibrated = bool(dbg.get("calibrated", False))
            in_phase2 = (stage == "tracking" and calibrated)
            if in_phase2 and not terminal_output_active:
                observer.print_every = args.print_every
                terminal_output_active = True
                print("[Phase2] Calibration finished. Terminal gaze/pupil output resumed.")
            elif (not in_phase2) and terminal_output_active and (not args.no_fast_calibration):
                observer.print_every = phase1_silent_print_every
                terminal_output_active = False
                print("[Phase1] Calibration mode active. Terminal gaze/pupil output paused.")

            for cmd in term_listener.poll_all():
                if cmd == "1":
                    ok, msg = grid_model.finish_calibration(force=True)
                    print(f"[CenterMatch] {msg}")
                elif cmd.lower() == "c":
                    ok, msg = grid_model.start_calibration()
                    print(f"[CenterMatch] {msg}")
                elif cmd.lower() == "r":
                    stg = grid_model.reset_calibration(start_now=True)
                    print(f"[CenterMatch] reset done, stage={stg}")
                elif cmd.lower() == "f":
                    ok, msg = grid_model.finish_calibration(force=True)
                    print(f"[CenterMatch] {msg}")

            et, ed, pl, rgb = observer.get_latest()
            if rgb is not None:
                cv2.imshow("Front RGB with gaze", rgb)
            if et is not None:
                cv2.imshow("EyeTrack (ONNX pupil)", et)
            if ed is not None:
                cv2.imshow("EyeTrack (ONNX debug)", ed)
            if pl is not None:
                cv2.imshow("Gaze Vector (center matching)", pl)
            live_gazefield = grid_model.get_live_gazefield_viz()
            if live_gazefield is not None:
                cv2.imshow("Pupil in Gaze Field (center matching)", live_gazefield)

            calib_viz = grid_model.get_calibration_viz()
            if calib_viz is not None:
                cv2.imshow("Calibration (trajectory center matching)", calib_viz)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key == ord("1"):
                ok, msg = grid_model.finish_calibration(force=True)
                print(f"[CenterMatch] {msg}")
            if key == ord("c"):
                ok, msg = grid_model.start_calibration()
                print(f"[CenterMatch] {msg}")
            elif key == ord("f"):
                ok, msg = grid_model.finish_calibration(force=True)
                print(f"[CenterMatch] {msg}")
            elif key == ord("r"):
                stage = grid_model.reset_calibration(start_now=True)
                print(f"[CenterMatch] reset done, stage={stage}")

            time.sleep(0.005)
    except KeyboardInterrupt:
        print("\nKeyboard interrupt received. Stopping streaming...")
    finally:
        term_listener.stop()
        observer.dump_logs_and_scatter(
            outdir=args.log_outdir,
            prefix=args.log_prefix,
            hampel_window=args.hampel_window,
            hampel_sigma=args.hampel_sigma,
            median_window=args.median_window,
        )
        print("Unsubscribing from streaming client...")
        try:
            streaming_client.unsubscribe()
        except Exception as e:
            print(f"[Streaming] unsubscribe warning: {e}")
        print("Stopping streaming manager...")
        try:
            streaming_manager.stop_streaming()
        except RuntimeError as e:
            print(f"[Streaming] stop_streaming warning: {e}")
        print("Disconnecting device...")
        try:
            device_client.disconnect(device)
        except Exception as e:
            print(f"[Streaming] disconnect warning: {e}")
        print("Done.")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

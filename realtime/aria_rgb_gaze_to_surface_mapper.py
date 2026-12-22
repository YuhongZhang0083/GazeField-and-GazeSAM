#!/usr/bin/env python3
"""
Map gaze coordinates from the displayed Aria RGB view into a 4-AprilTag surface frame.


python aria_rgb_gaze_to_surface_mapper.py --interface usb --eye-selection L
python aria_rgb_gaze_to_surface_mapper.py --interface usb --eye-selection R
python aria_rgb_gaze_to_surface_mapper.py --interface usb --eye-selection LR



This script reuses the surface detector from aria_live_stream_apriltag_surface.py.
The expected gaze input is already in the displayed RGB-view coordinate system:
    (x_RGB, y_RGB)

That means the gaze point must use the same RGB orientation shown by the live RGB window
in the AprilTag surface script, not the raw sensor array coordinates.

Reusable example:
    from aria_rgb_gaze_to_surface_mapper import (
        SurfaceGazeMapper,
        select_surface_quad,
    )

    mapper = SurfaceGazeMapper(surface_width_px=1920, surface_height_px=1080)
    quad_rgb = select_surface_quad(surface_result, surface_source="outer")
    mapping = mapper.map_rgb_point((x_rgb, y_rgb), quad_rgb)
    if mapping is not None:
        print(mapping.surface_xy_px, mapping.surface_xy_norm, mapping.inside_surface)
"""

from __future__ import annotations

import argparse
import csv
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import real_time_et_onnx_gaze_trajectory_center_matching as center_match_gaze

from aria_live_stream_apriltag_surface import (
    AprilTagSurfaceDetector,
    SurfaceDetectionResult,
    TrackedSurfaceDefinition,
    aria,
    order_quad_points,
    update_iptables,
)


center_match_base = center_match_gaze.base
DEFAULT_ONNX_MODEL = str((Path(__file__).resolve().parent.parent / "gazesam" / "models" / "FastSAM_s_pupil_INT8_320.onnx"))


def _to_float_scalar(value):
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


def flip_points(
    points: np.ndarray,
    width: int,
    height: int,
    *,
    flip_x: bool = False,
    flip_y: bool = False,
) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2).copy()
    if flip_x:
        pts[:, 0] = (width - 1) - pts[:, 0]
    if flip_y:
        pts[:, 1] = (height - 1) - pts[:, 1]
    return pts.astype(np.float32)


def _order_detections_by_geometry(detections: list[object]) -> list[object]:
    centers = np.asarray([det.center for det in detections], dtype=np.float32)
    ordered_centers = order_quad_points(centers)

    remaining = list(range(len(detections)))
    ordered = []
    for pt in ordered_centers:
        best_idx = min(remaining, key=lambda idx: float(np.linalg.norm(detections[idx].center - pt)))
        ordered.append(detections[best_idx])
        remaining.remove(best_idx)
    return ordered


def _ordered_surface_detections(surface_result: SurfaceDetectionResult) -> list[object] | None:
    if not surface_result.detections:
        return None

    by_id = {det.tag_id: det for det in surface_result.detections}
    if len(surface_result.selected_ids) == 4 and all(tag_id in by_id for tag_id in surface_result.selected_ids):
        return [by_id[tag_id] for tag_id in surface_result.selected_ids]

    if len(surface_result.detections) < 4:
        return None

    selected = sorted(surface_result.detections, key=lambda det: det.area_px, reverse=True)[:4]
    return _order_detections_by_geometry(selected)


def _surface_quad_from_tag_corners(
    surface_result: SurfaceDetectionResult,
    *,
    boundary_mode: str,
) -> np.ndarray | None:
    ordered_detections = _ordered_surface_detections(surface_result)
    if ordered_detections is None or len(ordered_detections) != 4:
        return None

    mode = str(boundary_mode).strip().lower()
    if mode == "outer":
        # Ordered tags and corners both follow TL, TR, BR, BL.
        corner_indices = [0, 1, 2, 3]
    elif mode == "inner":
        # Use the tag corners that face the screen interior.
        corner_indices = [2, 3, 0, 1]
    else:
        raise ValueError(f"Unsupported boundary_mode '{boundary_mode}'")

    quad = np.asarray(
        [det.corners[idx] for det, idx in zip(ordered_detections, corner_indices)],
        dtype=np.float32,
    )
    return order_quad_points(quad)


def select_surface_quad(
    surface_result: SurfaceDetectionResult,
    surface_source: str = "outer",
) -> np.ndarray | None:
    source = str(surface_source).strip().lower()
    if source == "outer":
        quad = _surface_quad_from_tag_corners(surface_result, boundary_mode="outer")
        if quad is not None:
            return quad
    if source == "inner":
        quad = _surface_quad_from_tag_corners(surface_result, boundary_mode="inner")
        if quad is not None:
            return quad
        if surface_result.polygon is not None:
            return np.asarray(surface_result.polygon, dtype=np.float32).reshape(4, 2)
        return None
    if source == "nodes" and surface_result.tag_node_polygon is not None:
        return np.asarray(surface_result.tag_node_polygon, dtype=np.float32).reshape(4, 2)
    if surface_result.polygon is not None:
        return np.asarray(surface_result.polygon, dtype=np.float32).reshape(4, 2)
    if surface_result.tag_node_polygon is not None:
        return np.asarray(surface_result.tag_node_polygon, dtype=np.float32).reshape(4, 2)
    return None


def draw_surface_quad_overlay(image: np.ndarray, surface_quad: np.ndarray | None) -> None:
    if surface_quad is None:
        return

    pts = np.round(order_quad_points(surface_quad)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [pts], True, (255, 255, 255), 6, cv2.LINE_AA)
    cv2.polylines(image, [pts], True, (255, 255, 0), 2, cv2.LINE_AA)
    for pt in pts.reshape(-1, 2):
        cv2.circle(image, tuple(int(v) for v in pt), 4, (255, 255, 0), -1, cv2.LINE_AA)


@dataclass
class SurfaceGazeMapping:
    rgb_xy: np.ndarray
    surface_xy_px: np.ndarray
    surface_xy_norm: np.ndarray
    inside_surface: bool
    homography_rgb_to_surface: np.ndarray
    surface_quad_rgb: np.ndarray


class SurfaceGazeMapper:
    def __init__(
        self,
        surface_width_px: int,
        surface_height_px: int,
        *,
        clip_to_surface: bool = False,
    ):
        self.surface_width_px = int(max(2, surface_width_px))
        self.surface_height_px = int(max(2, surface_height_px))
        self.clip_to_surface = bool(clip_to_surface)

    def map_rgb_point(
        self,
        gaze_xy_rgb: tuple[float, float] | np.ndarray,
        surface_quad_rgb: np.ndarray | None,
    ) -> SurfaceGazeMapping | None:
        if surface_quad_rgb is None:
            return None

        quad = order_quad_points(np.asarray(surface_quad_rgb, dtype=np.float32).reshape(4, 2))
        gaze = np.asarray(gaze_xy_rgb, dtype=np.float32).reshape(2)
        if not np.isfinite(quad).all() or not np.isfinite(gaze).all():
            return None

        dst = np.asarray(
            [
                [0.0, 0.0],
                [self.surface_width_px - 1.0, 0.0],
                [self.surface_width_px - 1.0, self.surface_height_px - 1.0],
                [0.0, self.surface_height_px - 1.0],
            ],
            dtype=np.float32,
        )
        homography = cv2.getPerspectiveTransform(quad, dst)
        surface_xy = cv2.perspectiveTransform(gaze.reshape(1, 1, 2), homography).reshape(2)
        inside = cv2.pointPolygonTest(quad.astype(np.float32), (float(gaze[0]), float(gaze[1])), False) >= 0.0

        if self.clip_to_surface:
            surface_xy = np.clip(
                surface_xy,
                np.asarray([0.0, 0.0], dtype=np.float32),
                np.asarray([self.surface_width_px - 1.0, self.surface_height_px - 1.0], dtype=np.float32),
            )

        denom = np.asarray(
            [max(1.0, self.surface_width_px - 1.0), max(1.0, self.surface_height_px - 1.0)],
            dtype=np.float32,
        )
        surface_norm = surface_xy / denom
        return SurfaceGazeMapping(
            rgb_xy=gaze.astype(np.float32),
            surface_xy_px=surface_xy.astype(np.float32),
            surface_xy_norm=surface_norm.astype(np.float32),
            inside_surface=bool(inside),
            homography_rgb_to_surface=np.asarray(homography, dtype=np.float64),
            surface_quad_rgb=quad,
        )


def map_rgb_point_to_surface(
    gaze_xy_rgb: tuple[float, float] | np.ndarray,
    surface_quad_rgb: np.ndarray | None,
    *,
    surface_width_px: int = 1920,
    surface_height_px: int = 1080,
    clip_to_surface: bool = False,
) -> SurfaceGazeMapping | None:
    mapper = SurfaceGazeMapper(
        surface_width_px=surface_width_px,
        surface_height_px=surface_height_px,
        clip_to_surface=clip_to_surface,
    )
    return mapper.map_rgb_point(gaze_xy_rgb, surface_quad_rgb)


class MouseGazeInput:
    def __init__(self):
        self._lock = threading.Lock()
        self._rgb_xy = None

    def attach(self, window_name: str):
        cv2.setMouseCallback(window_name, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param):
        if event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            with self._lock:
                self._rgb_xy = (float(x), float(y))

    def get(self) -> tuple[float, float] | None:
        with self._lock:
            if self._rgb_xy is None:
                return None
            return float(self._rgb_xy[0]), float(self._rgb_xy[1])


class SurfaceMappingObserver:
    def __init__(
        self,
        surface_detector: AprilTagSurfaceDetector,
        mapper: SurfaceGazeMapper,
        mouse_input: MouseGazeInput,
        *,
        surface_source: str,
        rgb_flip_x: bool = False,
        rgb_flip_y: bool = False,
        preview_max_width: int = 960,
        preview_max_height: int = 540,
    ):
        self.surface_detector = surface_detector
        self.mapper = mapper
        self.mouse_input = mouse_input
        self.surface_source = str(surface_source).strip().lower()
        self.rgb_flip_x = bool(rgb_flip_x)
        self.rgb_flip_y = bool(rgb_flip_y)
        self.preview_max_width = int(max(64, preview_max_width))
        self.preview_max_height = int(max(64, preview_max_height))

        self._lock = threading.Lock()
        self.last_rgb_frame = None
        self.last_surface_preview = None
        self.last_mapping = None
        self.last_status = "Waiting for frames"
        self._printed_rgb_shape = False

    def on_image_received(self, image: np.ndarray, record):
        cam_id = getattr(record, "camera_id", None)
        if cam_id != aria.CameraId.Rgb:
            return

        if image.ndim == 3 and image.shape[2] == 3:
            raw_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        elif image.ndim == 2:
            raw_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            raw_bgr = image.copy()

        if not self._printed_rgb_shape:
            print(f"RGB frame resolution (raw): {raw_bgr.shape}")
            self._printed_rgb_shape = True

        display_bgr = self.surface_detector.prepare_frame(raw_bgr)
        surface_result = self.surface_detector.detect(display_bgr)
        annotated = self.surface_detector.draw_overlay(display_bgr, surface_result)

        h, w = annotated.shape[:2]
        surface_quad = select_surface_quad(surface_result, self.surface_source)
        if surface_quad is not None and (self.rgb_flip_x or self.rgb_flip_y):
            surface_quad = flip_points(
                surface_quad,
                w,
                h,
                flip_x=self.rgb_flip_x,
                flip_y=self.rgb_flip_y,
            )

        if self.rgb_flip_x:
            annotated = cv2.flip(annotated, 1)
        if self.rgb_flip_y:
            annotated = cv2.flip(annotated, 0)

        draw_surface_quad_overlay(annotated, surface_quad)

        mapping = None
        gaze_xy = self.mouse_input.get()
        if gaze_xy is not None:
            mapping = self.mapper.map_rgb_point(gaze_xy, surface_quad)
            self._draw_gaze_overlay(annotated, mapping)
        else:
            cv2.putText(
                annotated,
                "Move mouse in RGB window to simulate gaze",
                (16, max(24, h - 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        preview = self._render_surface_preview(mapping)
        status = surface_result.status
        if mapping is not None:
            status = (
                f"{status} | surface_px=({mapping.surface_xy_px[0]:.1f}, {mapping.surface_xy_px[1]:.1f}) "
                f"| uv=({mapping.surface_xy_norm[0]:.4f}, {mapping.surface_xy_norm[1]:.4f}) "
                f"| inside={mapping.inside_surface}"
            )

        with self._lock:
            self.last_rgb_frame = annotated
            self.last_surface_preview = preview
            self.last_mapping = mapping
            self.last_status = status

    def get_latest(self):
        with self._lock:
            rgb = None if self.last_rgb_frame is None else self.last_rgb_frame.copy()
            preview = None if self.last_surface_preview is None else self.last_surface_preview.copy()
            mapping = self.last_mapping
            status = str(self.last_status)
        return rgb, preview, mapping, status

    def _draw_gaze_overlay(self, image: np.ndarray, mapping: SurfaceGazeMapping | None):
        if mapping is None:
            return

        x = int(round(float(mapping.rgb_xy[0])))
        y = int(round(float(mapping.rgb_xy[1])))
        cv2.circle(image, (x, y), 10, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.circle(image, (x, y), 2, (0, 255, 255), -1, cv2.LINE_AA)

        lines = [
            f"RGB gaze=({mapping.rgb_xy[0]:.1f}, {mapping.rgb_xy[1]:.1f})",
            f"Surface px=({mapping.surface_xy_px[0]:.1f}, {mapping.surface_xy_px[1]:.1f})",
            f"Surface uv=({mapping.surface_xy_norm[0]:.4f}, {mapping.surface_xy_norm[1]:.4f}) inside={mapping.inside_surface}",
        ]
        y0 = 138
        for idx, line in enumerate(lines):
            pos = (16, y0 + idx * 28)
            cv2.putText(image, line, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(image, line, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

    def _render_surface_preview(self, mapping: SurfaceGazeMapping | None) -> np.ndarray:
        canvas = np.zeros(
            (self.mapper.surface_height_px, self.mapper.surface_width_px, 3),
            dtype=np.uint8,
        )
        canvas[:] = (24, 24, 24)
        cv2.rectangle(
            canvas,
            (0, 0),
            (self.mapper.surface_width_px - 1, self.mapper.surface_height_px - 1),
            (0, 140, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Surface coordinates",
            (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        if mapping is not None:
            draw_xy = np.clip(
                mapping.surface_xy_px,
                np.asarray([0.0, 0.0], dtype=np.float32),
                np.asarray([self.mapper.surface_width_px - 1.0, self.mapper.surface_height_px - 1.0], dtype=np.float32),
            )
            x = int(round(float(draw_xy[0])))
            y = int(round(float(draw_xy[1])))
            cv2.circle(canvas, (x, y), 12, (0, 0, 255), 3, cv2.LINE_AA)
            cv2.circle(canvas, (x, y), 3, (0, 255, 255), -1, cv2.LINE_AA)
            lines = [
                f"px=({mapping.surface_xy_px[0]:.1f}, {mapping.surface_xy_px[1]:.1f})",
                f"uv=({mapping.surface_xy_norm[0]:.4f}, {mapping.surface_xy_norm[1]:.4f})",
                f"inside={mapping.inside_surface}",
            ]
        else:
            lines = [
                "No mapped gaze yet",
                "Move mouse in RGB window",
                "and keep 4 AprilTags visible",
            ]

        y0 = max(60, self.mapper.surface_height_px - 92)
        for idx, line in enumerate(lines):
            cv2.putText(
                canvas,
                line,
                (18, y0 + idx * 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return self._resize_preview(canvas)

    def _resize_preview(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        scale = min(self.preview_max_width / max(1, w), self.preview_max_height / max(1, h), 1.0)
        if scale >= 0.999:
            return image
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


class CenterMatchSurfaceMappingObserver(SurfaceMappingObserver):
    """
    Reuses the trajectory-center matching ET gaze pipeline and maps its RGB-view gaze
    point into the AprilTag-defined surface frame.
    """

    def __init__(
        self,
        et_observer: center_match_base.ETObserver,
        grid_model: center_match_gaze.TrajectoryCenterMatchingGridModel,
        surface_detector: AprilTagSurfaceDetector,
        mapper: SurfaceGazeMapper,
        *,
        surface_source: str,
        eye_selection: str = "LR",
        rgb_fov_x_deg: float = 90.0,
        rgb_fov_y_deg: float = 90.0,
        rgb_flip_x: bool = False,
        rgb_flip_y: bool = False,
        preview_max_width: int = 960,
        preview_max_height: int = 540,
    ):
        super().__init__(
            surface_detector=surface_detector,
            mapper=mapper,
            mouse_input=MouseGazeInput(),
            surface_source=surface_source,
            rgb_flip_x=False,
            rgb_flip_y=False,
            preview_max_width=preview_max_width,
            preview_max_height=preview_max_height,
        )
        self._et_observer = et_observer
        self._grid_model = grid_model
        self.eye_selection = center_match_gaze.normalize_eye_selection(eye_selection)
        self._fov_x_rad = float(np.deg2rad(rgb_fov_x_deg))
        self._fov_y_rad = float(np.deg2rad(rgb_fov_y_deg))
        self._gaze_flip_x = bool(rgb_flip_x)
        self._gaze_flip_y = bool(rgb_flip_y)
        self.last_gaze = None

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
                if fused is not None and _all_finite_scalars(fused[0], fused[1]):
                    self.last_gaze = (ts_ns, float(fused[0]), float(fused[1]))
            return

        if cam_id != aria.CameraId.Rgb:
            return

        if image.ndim == 3 and image.shape[2] == 3:
            raw_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        elif image.ndim == 2:
            raw_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            raw_bgr = image.copy()

        if not self._printed_rgb_shape:
            print(f"RGB frame resolution (raw): {raw_bgr.shape}")
            self._printed_rgb_shape = True

        display_bgr = self.surface_detector.prepare_frame(raw_bgr)
        surface_result = self.surface_detector.detect(display_bgr)
        annotated = self.surface_detector.draw_overlay(display_bgr, surface_result)
        surface_quad = select_surface_quad(surface_result, self.surface_source)
        draw_surface_quad_overlay(annotated, surface_quad)

        mapping = None
        with self._lock:
            gaze = self.last_gaze

        if gaze is not None:
            _, yaw, pitch = gaze
            h, w = annotated.shape[:2]
            u, v = center_match_gaze.project_yaw_pitch_to_pixel(
                yaw=yaw,
                pitch=pitch,
                width=w,
                height=h,
                fov_x_rad=self._fov_x_rad,
                fov_y_rad=self._fov_y_rad,
            )
            if self._gaze_flip_x:
                u = (w - 1) - u
            if self._gaze_flip_y:
                v = (h - 1) - v

            # Always draw gaze point on RGB, even without AprilTag surface detection.
            gx, gy = int(round(u)), int(round(v))
            cv2.circle(annotated, (gx, gy), 10, (0, 0, 255), 3, cv2.LINE_AA)
            cv2.circle(annotated, (gx, gy), 2, (0, 255, 255), -1, cv2.LINE_AA)
            self._draw_yaw_pitch_overlay(annotated, yaw=yaw, pitch=pitch)

            mapping = self.mapper.map_rgb_point((u, v), surface_quad)
            if mapping is not None:
                self._draw_gaze_overlay(annotated, mapping)
        else:
            cv2.putText(
                annotated,
                "Waiting for ET gaze. Run calibration if needed.",
                (16, max(24, annotated.shape[0] - 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        preview = self._render_surface_preview(mapping)
        status = f"eye={self.eye_selection} | {surface_result.status}"
        if mapping is not None:
            status = (
                f"{status} | surface_px=({mapping.surface_xy_px[0]:.1f}, {mapping.surface_xy_px[1]:.1f}) "
                f"| uv=({mapping.surface_xy_norm[0]:.4f}, {mapping.surface_xy_norm[1]:.4f}) "
                f"| inside={mapping.inside_surface}"
            )

        with self._lock:
            self.last_rgb_frame = annotated
            self.last_surface_preview = preview
            self.last_mapping = mapping
            self.last_status = status

    def get_latest(self):
        et, ed, pl = self._et_observer.get_latest()
        with self._lock:
            rgb = None if self.last_rgb_frame is None else self.last_rgb_frame.copy()
            preview = None if self.last_surface_preview is None else self.last_surface_preview.copy()
            mapping = self.last_mapping
            status = str(self.last_status)
        return et, ed, pl, rgb, preview, mapping, status

    def dump_logs_and_scatter(self, *args, **kwargs):
        return self._et_observer.dump_logs_and_scatter(*args, **kwargs)

    def _draw_yaw_pitch_overlay(self, image: np.ndarray, *, yaw: float, pitch: float):
        txt = f"eye={self.eye_selection} yaw={yaw:.2f} deg, pitch={pitch:.2f} deg"
        cv2.putText(image, txt, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, txt, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)


class AriaLiveRgbSurfaceMapperApp:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device_client = aria.DeviceClient()
        client_config = aria.DeviceClientConfig()
        if args.device_ip:
            client_config.ip_v4_address = args.device_ip
        self.device_client.set_client_config(client_config)

        self.device = None
        self.streaming_manager = None
        self.streaming_client = None

        surface_definition = None
        if args.tag_ids is not None:
            surface_definition = TrackedSurfaceDefinition(
                tag_ids=args.tag_ids,
                surface_width_m=args.surface_width_m,
                surface_height_m=args.surface_height_m,
                tag_size_m=args.tag_size_m,
                surface_inset_x_m=args.surface_inset_x_m,
                surface_inset_y_m=args.surface_inset_y_m,
            )

        self.surface_detector = AprilTagSurfaceDetector(
            family=args.apriltag_family,
            required_ids=args.tag_ids,
            surface_definition=surface_definition,
            min_tag_area_px=args.min_tag_area_px,
            min_surface_area_px=args.min_surface_area_px,
            detect_scale=args.tag_detect_scale,
            surface_view_size=(args.surface_width_px, args.surface_height_px),
            overlay_alpha=0.0,
            ema_alpha=args.surface_ema_alpha,
        )
        self.mapper = SurfaceGazeMapper(
            surface_width_px=args.surface_width_px,
            surface_height_px=args.surface_height_px,
            clip_to_surface=args.clip_to_surface,
        )
        self.mouse_input = MouseGazeInput()
        self.observer = SurfaceMappingObserver(
            surface_detector=self.surface_detector,
            mapper=self.mapper,
            mouse_input=self.mouse_input,
            surface_source=args.surface_source,
            rgb_flip_x=args.rgb_flip_x,
            rgb_flip_y=args.rgb_flip_y,
            preview_max_width=args.preview_max_width,
            preview_max_height=args.preview_max_height,
        )

    def run(self):
        self.start()
        rgb_window = "Aria RGB gaze to surface"
        surface_window = "Mapped surface coordinates"
        cv2.namedWindow(rgb_window, cv2.WINDOW_NORMAL)
        cv2.namedWindow(surface_window, cv2.WINDOW_NORMAL)
        self.mouse_input.attach(rgb_window)

        try:
            while True:
                rgb, preview, _, _ = self.observer.get_latest()
                if rgb is not None:
                    cv2.imshow(rgb_window, rgb)
                if preview is not None:
                    cv2.imshow(surface_window, preview)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                time.sleep(0.005)
        except KeyboardInterrupt:
            print("\nKeyboard interrupt received. Stopping streaming...")
        finally:
            self.stop()
            cv2.destroyAllWindows()

    def start(self):
        aria.set_log_level(aria.Level.Info)

        print("Connecting to Aria device...")
        self.device = self.device_client.connect()
        print("Connected.")

        self._stop_active_recording_if_needed()
        self.streaming_manager = self.device.streaming_manager
        self.streaming_client = self.streaming_manager.streaming_client
        self._apply_streaming_config(self.streaming_manager)
        self._start_streaming_with_retry()
        self._subscribe()

    def stop(self):
        if self.streaming_client is not None:
            try:
                print("Unsubscribing from streaming client...")
                self.streaming_client.unsubscribe()
            except Exception:
                pass

        if self.streaming_manager is not None:
            try:
                print("Stopping streaming manager...")
                self.streaming_manager.stop_streaming()
            except Exception:
                pass

        if self.device is not None:
            try:
                print("Disconnecting device...")
                self.device_client.disconnect(self.device)
            except Exception:
                pass

        self.device = None
        self.streaming_manager = None
        self.streaming_client = None

    def _apply_streaming_config(self, streaming_manager):
        cfg = aria.StreamingConfig()
        cfg.profile_name = self.args.profile_name
        cfg.security_options.use_ephemeral_certs = True
        if self.args.streaming_interface == "usb":
            cfg.streaming_interface = aria.StreamingInterface.Usb
        else:
            cfg.streaming_interface = aria.StreamingInterface.Wifi
        streaming_manager.streaming_config = cfg

    def _start_streaming_with_retry(self):
        print(
            f"Starting streaming with profile '{self.args.profile_name}' "
            f"over {self.args.streaming_interface.upper()}..."
        )

        last_err = None
        for attempt in range(1, 4):
            try:
                if attempt > 1:
                    print("[Streaming] reconnecting device before retry ...")
                    self._reconnect_device()
                print(f"[Streaming] start attempt {attempt}/3 ...")
                self.streaming_manager.start_streaming()
                print(f"Streaming state: {self.streaming_manager.streaming_state}")
                return
            except RuntimeError as exc:
                last_err = exc
                print(f"[Streaming] attempt {attempt} failed: {exc}")
                try:
                    self.streaming_manager.stop_streaming()
                except Exception:
                    pass
                time.sleep(1.0)
        raise RuntimeError(f"Failed to start streaming after 3 attempts: {last_err}")

    def _reconnect_device(self):
        try:
            self.device_client.disconnect(self.device)
        except Exception:
            pass

        time.sleep(0.5)
        self.device = self.device_client.connect()
        self._stop_active_recording_if_needed()
        self.streaming_manager = self.device.streaming_manager
        self.streaming_client = self.streaming_manager.streaming_client
        self._apply_streaming_config(self.streaming_manager)

    def _subscribe(self):
        self.streaming_client.set_streaming_client_observer(self.observer)
        config = self.streaming_client.subscription_config
        config.subscriber_data_type = aria.StreamingDataType.Rgb
        config.message_queue_size[aria.StreamingDataType.Rgb] = 1
        self.streaming_client.subscription_config = config
        self.streaming_client.subscribe()
        print("Now streaming. Move mouse in RGB window to simulate gaze. Press ESC to stop.")

    def _stop_active_recording_if_needed(self):
        try:
            rec_mgr = self.device.recording_manager
            if rec_mgr.recording_state == aria.RecordingState.Recording:
                rec_mgr.stop_recording()
        except Exception:
            pass


class AriaLiveEtGazeSurfaceMapperApp:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device_client = aria.DeviceClient()
        client_config = aria.DeviceClientConfig()
        if args.device_ip:
            client_config.ip_v4_address = args.device_ip
        self.device_client.set_client_config(client_config)

        self.device = None
        self.streaming_manager = None
        self.streaming_client = None

        surface_definition = None
        if args.tag_ids is not None:
            surface_definition = TrackedSurfaceDefinition(
                tag_ids=args.tag_ids,
                surface_width_m=args.surface_width_m,
                surface_height_m=args.surface_height_m,
                tag_size_m=args.tag_size_m,
                surface_inset_x_m=args.surface_inset_x_m,
                surface_inset_y_m=args.surface_inset_y_m,
            )

        self.surface_detector = AprilTagSurfaceDetector(
            family=args.apriltag_family,
            required_ids=args.tag_ids,
            surface_definition=surface_definition,
            min_tag_area_px=args.min_tag_area_px,
            min_surface_area_px=args.min_surface_area_px,
            detect_scale=args.tag_detect_scale,
            surface_view_size=(args.surface_width_px, args.surface_height_px),
            overlay_alpha=0.0,
            ema_alpha=args.surface_ema_alpha,
        )
        self.mapper = SurfaceGazeMapper(
            surface_width_px=args.surface_width_px,
            surface_height_px=args.surface_height_px,
            clip_to_surface=args.clip_to_surface,
        )

        tracker = center_match_gaze.OnnxPupilTracker(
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
        self.grid_model = center_match_gaze.TrajectoryCenterMatchingGridModel(
            args.left_grid_npz,
            args.right_grid_npz,
            eye_selection=args.eye_selection,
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
            live_spread_lo_percentile=args.live_spread_lo_percentile,
            live_spread_hi_percentile=args.live_spread_hi_percentile,
            min_support_percentile=args.min_support_percentile,
            left_template_center_x=args.left_template_center_x,
            left_template_center_y=args.left_template_center_y,
            right_template_center_x=args.right_template_center_x,
            right_template_center_y=args.right_template_center_y,
            nearest_support_percentile=args.nearest_support_percentile,
            nearest_max_sigma=args.nearest_max_sigma,
            eye_disagree_yaw_thresh=args.eye_disagree_yaw_thresh,
            eye_disagree_pitch_thresh=args.eye_disagree_pitch_thresh,
            eye_disagree_policy=args.eye_disagree_policy,
            viz_refresh_sec=args.viz_refresh_sec,
        )
        phase1_silent_print_every = int(max(10, args.phase1_silent_print_every))
        observer_print_every = args.print_every if args.no_fast_calibration else phase1_silent_print_every
        et_observer = center_match_gaze.OnnxETObserver(
            tracker,
            self.grid_model,
            print_every=observer_print_every,
            plot_every=args.plot_every,
        )
        self.observer = CenterMatchSurfaceMappingObserver(
            et_observer=et_observer,
            grid_model=self.grid_model,
            surface_detector=self.surface_detector,
            mapper=self.mapper,
            surface_source=args.surface_source,
            eye_selection=args.eye_selection,
            rgb_fov_x_deg=args.rgb_fov_x_deg,
            rgb_fov_y_deg=args.rgb_fov_y_deg,
            rgb_flip_x=args.rgb_flip_x,
            rgb_flip_y=args.rgb_flip_y,
            preview_max_width=args.preview_max_width,
            preview_max_height=args.preview_max_height,
        )
        print(f"[SurfaceMapper] eye_selection={args.eye_selection}")
        self.term_listener = center_match_gaze.TerminalCommandListener()
        self.phase1_silent_print_every = phase1_silent_print_every
        self.terminal_output_active = bool(args.no_fast_calibration)

        # --- Gaze recording state ---
        self._recording = False
        self._record_buffer: list[list] = []
        self._record_start_time: float | None = None
        self._record_outdir = Path(args.record_outdir)
        self._record_user = args.record_user

    def run(self):
        self.start()
        self.term_listener.start()

        print("Fast calibration protocol:")
        print("1) Fix your eyes on one origin point.")
        print("2) Move head while keeping eyes fixed on the same origin.")
        print("3) Use the outer AprilTag corners as the surface frame.")
        print("Phase 1: press 'c' to start recording a calibration trajectory.")
        print("Phase 2: press '1' or 'f' to finish calibration and start live gaze-to-surface mapping.")
        print("Extra hotkeys: 'c' start, 'r' reset/start, 'f' force finish, ESC exit.")
        print()
        print("=== Gaze Recording (on OpenCV window) ===")
        print("  Press 'g' on the RGB window to TOGGLE recording on/off.")
        print("  CSV is saved automatically when recording stops.")

        cv2.namedWindow("Front RGB gaze to surface", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Mapped surface coordinates", cv2.WINDOW_NORMAL)
        cv2.namedWindow("EyeTrack (ONNX pupil)", cv2.WINDOW_NORMAL)
        cv2.namedWindow("EyeTrack (ONNX debug)", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Gaze Vector (grid lookup)", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Calibration (trajectory center matching)", cv2.WINDOW_NORMAL)

        try:
            while True:
                dbg = self.grid_model.debug_state()
                stage = str(dbg.get("calib_stage", "idle"))
                calibrated = bool(dbg.get("calibrated", False))
                in_phase2 = stage == "tracking" and calibrated
                if in_phase2 and not self.terminal_output_active:
                    self.observer.print_every = self.args.print_every
                    self.terminal_output_active = True
                    print("[Phase2] Calibration finished. Terminal gaze/pupil output resumed.")
                elif (not in_phase2) and self.terminal_output_active and (not self.args.no_fast_calibration):
                    self.observer.print_every = self.phase1_silent_print_every
                    self.terminal_output_active = False
                    print("[Phase1] Calibration mode active. Terminal gaze/pupil output paused.")

                for cmd in self.term_listener.poll_all():
                    self._handle_command(cmd)

                et, ed, pl, rgb, preview, mapping, _ = self.observer.get_latest()

                # --- collect recording sample ---
                if self._recording and mapping is not None:
                    ts_us = int(time.time() * 1e6)
                    sx = float(mapping.surface_xy_px[0])
                    sy = float(mapping.surface_xy_px[1])
                    inside = 1 if mapping.inside_surface else 0
                    self._record_buffer.append([ts_us, round(sx, 2), round(sy, 2), inside])

                # --- draw recording indicator on RGB ---
                if rgb is not None:
                    h_rgb, w_rgb = rgb.shape[:2]
                    if self._recording:
                        elapsed = time.time() - (self._record_start_time or time.time())
                        rec_text = f"[REC] {len(self._record_buffer)} samples  {elapsed:.1f}s"
                        cv2.circle(rgb, (w_rgb - 30, 30), 10, (0, 0, 255), -1, cv2.LINE_AA)
                        cv2.putText(rgb, rec_text, (w_rgb - 380, 38),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
                        cv2.putText(rgb, "Press 'g' to STOP recording", (10, h_rgb - 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
                    else:
                        cv2.putText(rgb, "Press 'g' to START recording", (10, h_rgb - 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 1, cv2.LINE_AA)
                    cv2.imshow("Front RGB gaze to surface", rgb)
                if preview is not None:
                    cv2.imshow("Mapped surface coordinates", preview)
                if et is not None:
                    cv2.imshow("EyeTrack (ONNX pupil)", et)
                if ed is not None:
                    cv2.imshow("EyeTrack (ONNX debug)", ed)
                if pl is not None:
                    cv2.imshow("Gaze Vector (grid lookup)", pl)

                calib_viz = self.grid_model.get_calibration_viz()
                if calib_viz is not None:
                    cv2.imshow("Calibration (trajectory center matching)", calib_viz)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                if key == ord("1"):
                    self._finish_calibration(force=True)
                elif key == ord("c"):
                    ok, msg = self.grid_model.start_calibration()
                    print(f"[CenterMatch] {msg}")
                elif key == ord("f"):
                    self._finish_calibration(force=True)
                elif key == ord("r"):
                    stage = self.grid_model.reset_calibration(start_now=True)
                    print(f"[CenterMatch] reset done, stage={stage}")
                elif key == ord("g"):
                    if self._recording:
                        self._stop_recording()
                    else:
                        self._start_recording()

                time.sleep(0.005)
        except KeyboardInterrupt:
            print("\nKeyboard interrupt received. Stopping streaming...")
        finally:
            if self._recording:
                self._stop_recording()
            self.term_listener.stop()
            self.stop()
            self.observer.dump_logs_and_scatter(
                outdir=self.args.log_outdir,
                prefix=self.args.log_prefix,
                hampel_window=self.args.hampel_window,
                hampel_sigma=self.args.hampel_sigma,
                median_window=self.args.median_window,
            )
            cv2.destroyAllWindows()

    def start(self):
        aria.set_log_level(aria.Level.Info)

        print("Connecting to Aria device...")
        self.device = self.device_client.connect()
        print("Connected.")

        self._stop_active_recording_if_needed()
        self.streaming_manager = self.device.streaming_manager
        self.streaming_client = self.streaming_manager.streaming_client
        self._apply_streaming_config(self.streaming_manager)
        self._start_streaming_with_retry()
        self._subscribe()

    def stop(self):
        if self.streaming_client is not None:
            try:
                print("Unsubscribing from streaming client...")
                self.streaming_client.unsubscribe()
            except Exception:
                pass

        if self.streaming_manager is not None:
            try:
                print("Stopping streaming manager...")
                self.streaming_manager.stop_streaming()
            except Exception:
                pass

        if self.device is not None:
            try:
                print("Disconnecting device...")
                self.device_client.disconnect(self.device)
            except Exception:
                pass

        self.device = None
        self.streaming_manager = None
        self.streaming_client = None

    def _handle_command(self, cmd: str):
        low = cmd.strip().lower()
        if cmd == "1":
            self._finish_calibration(force=True)
        elif low == "c":
            ok, msg = self.grid_model.start_calibration()
            print(f"[CenterMatch] {msg}")
        elif low == "r":
            stage = self.grid_model.reset_calibration(start_now=True)
            print(f"[CenterMatch] reset done, stage={stage}")
        elif low == "f":
            self._finish_calibration(force=True)

    def _finish_calibration(self, *, force: bool):
        ok, msg = self.grid_model.finish_calibration(force=force)
        print(f"[CenterMatch] {msg}")

    # --- Gaze recording ---------------------------------------------------
    def _start_recording(self) -> None:
        if self._recording:
            print("[Record] Already recording. Press 'g' on the RGB window to stop.")
            return
        self._record_buffer = []
        self._record_start_time = time.time()
        self._recording = True
        print("[Record] >>> Recording STARTED. Press 'g' on the RGB window to stop and save CSV.")

    def _stop_recording(self) -> None:
        if not self._recording:
            print("[Record] Not recording. Press 'g' on the RGB window to start.")
            return
        self._recording = False
        n = len(self._record_buffer)
        if n == 0:
            print("[Record] Stopped but buffer is empty -- no CSV saved.")
            return

        user = self._record_user or "default"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = self._record_outdir / user / stamp
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "gaze_surface.csv"

        with csv_path.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(["tracking_timestamp_us", "screen_x", "screen_y", "valid"])
            writer.writerows(self._record_buffer)

        elapsed = time.time() - (self._record_start_time or time.time())
        print(f"[Record] <<< Recording STOPPED. {n} samples in {elapsed:.1f}s")
        print(f"[Record] CSV saved: {csv_path}")
        self._record_buffer = []

    def _apply_streaming_config(self, streaming_manager):
        cfg = aria.StreamingConfig()
        cfg.profile_name = self.args.profile_name
        cfg.security_options.use_ephemeral_certs = True
        if self.args.streaming_interface == "usb":
            cfg.streaming_interface = aria.StreamingInterface.Usb
        else:
            cfg.streaming_interface = aria.StreamingInterface.Wifi
        streaming_manager.streaming_config = cfg

    def _start_streaming_with_retry(self):
        print(
            f"Starting streaming with profile '{self.args.profile_name}' "
            f"over {self.args.streaming_interface.upper()}..."
        )

        last_err = None
        for attempt in range(1, 4):
            try:
                if attempt > 1:
                    print("[Streaming] reconnecting device before retry ...")
                    self._reconnect_device()
                print(f"[Streaming] start attempt {attempt}/3 ...")
                self.streaming_manager.start_streaming()
                print(f"Streaming state: {self.streaming_manager.streaming_state}")
                return
            except RuntimeError as exc:
                last_err = exc
                print(f"[Streaming] attempt {attempt} failed: {exc}")
                try:
                    self.streaming_manager.stop_streaming()
                except Exception:
                    pass
                time.sleep(1.0)
        raise RuntimeError(f"Failed to start streaming after 3 attempts: {last_err}")

    def _reconnect_device(self):
        try:
            self.device_client.disconnect(self.device)
        except Exception:
            pass

        time.sleep(0.5)
        self.device = self.device_client.connect()
        self._stop_active_recording_if_needed()
        self.streaming_manager = self.device.streaming_manager
        self.streaming_client = self.streaming_manager.streaming_client
        self._apply_streaming_config(self.streaming_manager)

    def _subscribe(self):
        self.streaming_client.set_streaming_client_observer(self.observer)
        config = self.streaming_client.subscription_config
        config.subscriber_data_type = aria.StreamingDataType.EyeTrack | aria.StreamingDataType.Rgb
        config.message_queue_size[aria.StreamingDataType.EyeTrack] = 2
        config.message_queue_size[aria.StreamingDataType.Rgb] = 1
        self.streaming_client.subscription_config = config
        self.streaming_client.subscribe()
        print("Now streaming. Press ESC to stop.")

    def _stop_active_recording_if_needed(self):
        try:
            rec_mgr = self.device.recording_manager
            if rec_mgr.recording_state == aria.RecordingState.Recording:
                rec_mgr.stop_recording()
        except Exception:
            pass


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert RGB-view gaze coordinates into a 4-AprilTag surface coordinate frame."
    )
    parser.add_argument("--interface", dest="streaming_interface", type=str, required=True, choices=["usb", "wifi"])
    parser.add_argument("--profile", dest="profile_name", type=str, default="profile18")
    parser.add_argument("--device-ip", type=str, default=None)
    parser.add_argument("--update_iptables", default=False, action="store_true")
    parser.add_argument(
        "--gaze-source",
        type=str,
        default="center_match",
        choices=["center_match", "mouse"],
        help="Use the real ET gaze pipeline from real_time_et_onnx_gaze_trajectory_center_matching.py or mouse-debug input.",
    )
    parser.add_argument(
        "--eye-selection",
        type=center_match_gaze.normalize_eye_selection,
        default="LR",
        choices=["L", "R", "LR"],
        help="Select which eye(s) drive gaze prediction: L, R, or LR.",
    )

    parser.add_argument(
        "--apriltag-family",
        type=str,
        default="tag36h11",
        choices=["tag16h5", "tag25h9", "tag36h10", "tag36h11"],
    )
    parser.add_argument(
        "--tag-ids",
        nargs="*",
        type=int,
        default=None,
        help=(
            "Ordered AprilTag IDs for the surface: top-left top-right bottom-right bottom-left. "
            "If omitted, the 4 largest visible tags are used."
        ),
    )
    parser.add_argument(
        "--surface-source",
        type=str,
        default="outer",
        choices=["outer", "nodes", "inner"],
        help=(
            "'outer' uses the outer corners of the 4 corner tags as the mapped surface boundary. "
            "'nodes' maps with the AprilTag-center loop shown by the current surface script. "
            "'inner' uses the inner tag corners instead."
        ),
    )
    parser.add_argument("--min-tag-area-px", type=float, default=300.0)
    parser.add_argument("--min-surface-area-px", type=float, default=1500.0)
    parser.add_argument("--tag-detect-scale", type=float, default=1.0)
    parser.add_argument("--surface-ema-alpha", type=float, default=0.35)
    parser.add_argument("--rgb-flip-x", action="store_true")
    parser.add_argument("--rgb-flip-y", action="store_true")
    parser.add_argument("--clip-to-surface", action="store_true")

    parser.add_argument(
        "--surface-width-px",
        type=int,
        default=1920,
        help="Output surface width in pixels, e.g. the target screen width.",
    )
    parser.add_argument(
        "--surface-height-px",
        type=int,
        default=1080,
        help="Output surface height in pixels, e.g. the target screen height.",
    )
    parser.add_argument("--preview-max-width", type=int, default=960)
    parser.add_argument("--preview-max-height", type=int, default=540)

    parser.add_argument("--surface-width-m", type=float, default=1.0)
    parser.add_argument("--surface-height-m", type=float, default=1.0)
    parser.add_argument("--tag-size-m", type=float, default=0.25)
    parser.add_argument("--surface-inset-x-m", type=float, default=0.0)
    parser.add_argument("--surface-inset-y-m", type=float, default=0.0)

    parser.add_argument(
        "--onnx-model",
        type=str,
        default=DEFAULT_ONNX_MODEL,
        help="Path to the pupil-segmentation ONNX model.",
    )
    parser.add_argument(
        "--onnx-provider",
        type=str,
        default="CPUExecutionProvider",
        help="Preferred ONNX Runtime provider. Falls back to CPU if unavailable.",
    )
    parser.add_argument("--onnx-input-size", type=int, default=320)
    parser.add_argument("--onnx-topk", type=int, default=12)
    parser.add_argument("--onnx-candidate-conf", type=float, default=0.05)
    parser.add_argument("--onnx-mask-thresh", type=float, default=0.50)

    parser.add_argument("--min-pupil-area", type=float, default=30.0)
    parser.add_argument("--max-pupil-area", type=float, default=12000.0)
    parser.add_argument("--canny-low", type=int, default=25)
    parser.add_argument("--canny-high", type=int, default=110)
    parser.add_argument("--roi-top-ratio", type=float, default=0.72)
    parser.add_argument("--dark-percentile", type=float, default=15.0)
    parser.add_argument("--track-radius-px", type=float, default=120.0)
    parser.add_argument("--smooth-alpha", type=float, default=0.65)
    parser.add_argument("--hold-frames", type=int, default=0)
    parser.add_argument("--max-jump-px", type=float, default=40.0)
    parser.add_argument("--min-edge-density", type=float, default=2.0)
    parser.add_argument("--rescue-score-thresh", type=float, default=0.35)
    parser.add_argument("--fallback-delta", type=int, default=18)
    parser.add_argument("--primary-output-score-thresh", type=float, default=0.10)
    parser.add_argument("--allow-fallback-output", action="store_true")
    parser.add_argument("--left-x-min-ratio", type=float, default=0.15)
    parser.add_argument("--left-x-max-ratio", type=float, default=0.85)
    parser.add_argument("--right-x-min-ratio", type=float, default=0.15)
    parser.add_argument("--right-x-max-ratio", type=float, default=0.85)
    parser.add_argument("--y-min-ratio", type=float, default=0.05)
    parser.add_argument("--y-max-ratio", type=float, default=0.95)

    parser.add_argument(
        "--left-grid-npz",
        type=str,
        default="gazefield/left_adaptive_conv_grid_rawcoord.npz",
    )
    parser.add_argument(
        "--right-grid-npz",
        type=str,
        default="gazefield/right_adaptive_conv_grid_rawcoord.npz",
    )
    parser.add_argument(
        "--base-map-mode",
        type=str,
        default="eye_linear",
        choices=["raw", "full_linear", "eye_linear"],
    )
    parser.add_argument("--no-fast-calibration", action="store_true")
    parser.add_argument("--calib-auto-start", action="store_true", default=False)
    parser.add_argument("--no-calib-auto-start", dest="calib_auto_start", action="store_false")
    parser.add_argument("--calib-auto-finish", action="store_true", default=False)
    parser.add_argument("--calib-duration-sec", type=float, default=12.0)
    parser.add_argument("--calib-min-samples-per-eye", type=int, default=120)
    parser.add_argument("--calib-point-buffer", type=int, default=4000)
    parser.add_argument("--runtime-point-buffer", type=int, default=1200)
    parser.add_argument("--center-scale-blend", type=float, default=0.75)
    parser.add_argument("--center-scale-min", type=float, default=0.75)
    parser.add_argument("--center-scale-max", type=float, default=1.35)
    parser.add_argument("--center-max-shift-ratio", type=float, default=0.22)
    parser.add_argument("--calib-initial-drop-sec", type=float, default=1.0)
    parser.add_argument("--calib-mad-sigma", type=float, default=4.0)
    parser.add_argument("--calib-density-percentile", type=float, default=70.0)
    parser.add_argument("--calib-min-inlier-fraction", type=float, default=0.22)
    parser.add_argument("--support-core-percentile", type=float, default=60.0)
    parser.add_argument("--live-spread-lo-percentile", type=float, default=20.0)
    parser.add_argument("--live-spread-hi-percentile", type=float, default=80.0)
    parser.add_argument("--min-support-percentile", type=float, default=8.0)
    parser.add_argument("--left-template-center-x", type=float, default=269.947791)
    parser.add_argument("--left-template-center-y", type=float, default=160.801205)
    parser.add_argument("--right-template-center-x", type=float, default=1009.666988)
    parser.add_argument("--right-template-center-y", type=float, default=174.637066)
    parser.add_argument("--nearest-support-percentile", type=float, default=35.0)
    parser.add_argument("--nearest-max-sigma", type=float, default=3.5)
    parser.add_argument("--eye-disagree-yaw-thresh", type=float, default=10.0)
    parser.add_argument("--eye-disagree-pitch-thresh", type=float, default=6.0)
    parser.add_argument(
        "--eye-disagree-policy",
        type=str,
        choices=["best_conf", "prev_consistent"],
        default="prev_consistent",
    )
    parser.add_argument("--viz-refresh-sec", type=float, default=0.35)
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--plot-every", type=int, default=3)
    parser.add_argument("--rgb-fov-x-deg", type=float, default=90.0)
    parser.add_argument("--rgb-fov-y-deg", type=float, default=90.0)
    parser.add_argument("--phase1-silent-print-every", type=int, default=10_000_000)
    parser.add_argument("--log-outdir", type=str, default="debug_logs")
    parser.add_argument("--log-prefix", type=str, default="et_onnx_surface_map")
    parser.add_argument("--hampel-window", type=int, default=5)
    parser.add_argument("--hampel-sigma", type=float, default=2.6)
    parser.add_argument("--median-window", type=int, default=3)

    parser.add_argument(
        "--record-outdir",
        type=str,
        default="./gaze_records",
        help="Root directory for gaze recording CSV. Output at <dir>/<user>/<timestamp>/gaze_surface.csv",
    )
    parser.add_argument(
        "--record-user",
        type=str,
        default=None,
        help="Username for recording output folder. Prompted at start if omitted.",
    )

    args = parser.parse_args()
    if args.tag_ids is not None and len(args.tag_ids) not in (0, 4):
        parser.error("--tag-ids must be omitted or contain exactly 4 integers.")
    if args.tag_ids is not None and len(args.tag_ids) == 0:
        args.tag_ids = None
    return args


def main():
    args = parse_args()
    if args.update_iptables and sys.platform.startswith("linux") and update_iptables is not None:
        update_iptables()

    if not args.record_user:
        try:
            args.record_user = input("Input username for gaze recording: ").strip() or "default"
        except EOFError:
            args.record_user = "default"

    if args.gaze_source == "center_match":
        app = AriaLiveEtGazeSurfaceMapperApp(args)
    else:
        app = AriaLiveRgbSurfaceMapperApp(args)
    app.run()


if __name__ == "__main__":
    main()

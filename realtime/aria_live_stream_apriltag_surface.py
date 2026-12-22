#!/usr/bin/env python3
"""
Live Aria RGB + EyeTrack streaming with AprilTag-based surface tracking.

Modes:
1) 2D fallback: if four tags are visible, enclose the surface using the inner
   corners of the tags and show the bounded mask.
2) Tracked-surface mode: if you provide four ordered tag IDs and the physical
   layout, estimate a pose-backed surface like a simple Pupil Surface Tracker.
   This works even when only a subset of the configured tags is visible.

Example:
python aria_live_stream_apriltag_surface.py \
    --interface usb \
    --profile profile5 \
    --tag-ids 0 1 2 3 \
    --surface-width-m 0.071 \
    --surface-height-m 0.147 \
    --tag-size-m 0.03
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", "projectaria_eyetracking"))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

import aria.sdk as aria

try:
    from common import update_iptables
except ImportError:
    update_iptables = None

try:
    from projectaria_tools.core import calibration as pt_calibration
    from projectaria_tools.core.calibration import device_calibration_from_json_string
except ImportError:
    pt_calibration = None
    device_calibration_from_json_string = None


APRILTAG_FAMILY_TO_CV2_DICT = {
    "tag16h5": "DICT_APRILTAG_16h5",
    "tag25h9": "DICT_APRILTAG_25h9",
    "tag36h10": "DICT_APRILTAG_36h10",
    "tag36h11": "DICT_APRILTAG_36h11",
}

NODE_LINE_COLOR = (0, 140, 255)      # orange in OpenCV BGR
TAG_BOX_COLOR = (0, 255, 0)


def polygon_area(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] < 3:
        return 0.0
    return float(abs(cv2.contourArea(pts)))


def order_quad_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise ValueError(f"Expected 4 points, got {pts.shape[0]}")

    center = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    start = int(np.argmin(np.sum(ordered, axis=1)))
    return np.roll(ordered, -start, axis=0).astype(np.float32)


def make_cv2_apriltag_detector(family: str):
    if not hasattr(cv2, "aruco"):
        raise RuntimeError(
            "OpenCV ArUco/AprilTag support is not available. "
            "Install opencv-contrib-python."
        )

    family_key = str(family).strip().lower()
    dict_name = APRILTAG_FAMILY_TO_CV2_DICT.get(family_key)
    if dict_name is None or not hasattr(cv2.aruco, dict_name):
        raise ValueError(
            f"Unsupported AprilTag family '{family}'. "
            f"Choose from: {sorted(APRILTAG_FAMILY_TO_CV2_DICT)}"
        )

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    params = cv2.aruco.DetectorParameters()
    if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.minMarkerPerimeterRate = 0.02
    params.maxMarkerPerimeterRate = 4.0
    params.adaptiveThreshWinSizeMin = 5
    params.adaptiveThreshWinSizeMax = 41
    return cv2.aruco.ArucoDetector(dictionary, params)


def render_eye_track_panel(et_image: np.ndarray) -> np.ndarray:
    gray = et_image[..., 0] if et_image.ndim == 3 else et_image
    gray = np.asarray(gray, dtype=np.uint8)

    h, w = gray.shape[:2]
    mid = max(1, w // 2)
    left_bgr = cv2.cvtColor(gray[:, :mid], cv2.COLOR_GRAY2BGR)
    right_bgr = cv2.cvtColor(gray[:, mid:], cv2.COLOR_GRAY2BGR)
    panel = np.hstack([left_bgr, right_bgr])

    cv2.line(panel, (mid, 0), (mid, h - 1), (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, "Left ET", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, "Right ET", (mid + 12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return panel


def _camera_matrix_from_linear_calib(linear_calib) -> np.ndarray:
    focal = np.asarray(linear_calib.get_focal_lengths(), dtype=np.float64).reshape(-1)
    principal = np.asarray(linear_calib.get_principal_point(), dtype=np.float64).reshape(-1)
    fx = float(focal[0])
    fy = float(focal[1] if focal.size > 1 else focal[0])
    cx = float(principal[0])
    cy = float(principal[1])
    return np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


@dataclass
class AprilTagDetection:
    tag_id: int
    corners: np.ndarray
    center: np.ndarray
    area_px: float


@dataclass
class SurfacePoseEstimate:
    rvec: np.ndarray
    tvec: np.ndarray
    visible_tag_ids: list[int]
    image_corners: np.ndarray
    center_px: np.ndarray | None = None
    normal_tip_px: np.ndarray | None = None


@dataclass
class SurfaceProjectionEstimate:
    visible_tag_ids: list[int]
    homography: np.ndarray
    image_corners: np.ndarray
    tag_node_polygon: np.ndarray


@dataclass
class SurfaceDetectionResult:
    detections: list[AprilTagDetection] = field(default_factory=list)
    selected_ids: list[int] = field(default_factory=list)
    tag_node_polygon: np.ndarray | None = None
    polygon: np.ndarray | None = None
    homography: np.ndarray | None = None
    rectified: np.ndarray | None = None
    surface_mask: np.ndarray | None = None
    masked_rgb: np.ndarray | None = None
    pose: SurfacePoseEstimate | None = None
    projection: SurfaceProjectionEstimate | None = None
    tracking_mode: str = "none"
    status: str = "No detections"


@dataclass
class TrackedSurfaceDefinition:
    tag_ids: list[int]
    surface_width_m: float
    surface_height_m: float
    tag_size_m: float
    surface_inset_x_m: float = 0.0
    surface_inset_y_m: float = 0.0

    def __post_init__(self):
        self.tag_ids = [int(v) for v in self.tag_ids]
        if len(self.tag_ids) != 4:
            raise ValueError("TrackedSurfaceDefinition requires exactly 4 ordered tag IDs.")
        self.surface_width_m = float(max(1e-6, self.surface_width_m))
        self.surface_height_m = float(max(1e-6, self.surface_height_m))
        self.tag_size_m = float(max(1e-6, self.tag_size_m))
        self.surface_inset_x_m = float(self.surface_inset_x_m)
        self.surface_inset_y_m = float(self.surface_inset_y_m)
        self._id_to_index = {tag_id: idx for idx, tag_id in enumerate(self.tag_ids)}

    def tag_corners_object(self, tag_id: int) -> np.ndarray:
        idx = self._id_to_index[int(tag_id)]
        w = self.surface_width_m
        h = self.surface_height_m
        t = self.tag_size_m
        ix = self.surface_inset_x_m
        iy = self.surface_inset_y_m

        if idx == 0:  # top-left tag
            pts = [
                [-ix - t, -iy - t, 0.0],
                [-ix, -iy - t, 0.0],
                [-ix, -iy, 0.0],
                [-ix - t, -iy, 0.0],
            ]
        elif idx == 1:  # top-right tag
            pts = [
                [w + ix, -iy - t, 0.0],
                [w + ix + t, -iy - t, 0.0],
                [w + ix + t, -iy, 0.0],
                [w + ix, -iy, 0.0],
            ]
        elif idx == 2:  # bottom-right tag
            pts = [
                [w + ix, h + iy, 0.0],
                [w + ix + t, h + iy, 0.0],
                [w + ix + t, h + iy + t, 0.0],
                [w + ix, h + iy + t, 0.0],
            ]
        else:  # bottom-left tag
            pts = [
                [-ix - t, h + iy, 0.0],
                [-ix, h + iy, 0.0],
                [-ix, h + iy + t, 0.0],
                [-ix - t, h + iy + t, 0.0],
            ]
        return np.asarray(pts, dtype=np.float32)

    def surface_corners_object(self) -> np.ndarray:
        return np.asarray(
            [
                [0.0, 0.0, 0.0],
                [self.surface_width_m, 0.0, 0.0],
                [self.surface_width_m, self.surface_height_m, 0.0],
                [0.0, self.surface_height_m, 0.0],
            ],
            dtype=np.float32,
        )

    def center_object(self) -> np.ndarray:
        return np.asarray(
            [[0.5 * self.surface_width_m, 0.5 * self.surface_height_m, 0.0]],
            dtype=np.float32,
        )

    def normal_tip_object(self) -> np.ndarray:
        normal_len = 0.20 * max(self.surface_width_m, self.surface_height_m)
        return np.asarray(
            [[0.5 * self.surface_width_m, 0.5 * self.surface_height_m, -normal_len]],
            dtype=np.float32,
        )

    def tag_corners_plane(self, tag_id: int) -> np.ndarray:
        return self.tag_corners_object(tag_id)[:, :2].astype(np.float32)

    def surface_corners_plane(self) -> np.ndarray:
        return self.surface_corners_object()[:, :2].astype(np.float32)

    def tag_center_plane(self, tag_id: int) -> np.ndarray:
        return np.mean(self.tag_corners_plane(tag_id), axis=0).astype(np.float32)

    def tag_node_polygon_plane(self) -> np.ndarray:
        return np.asarray([self.tag_center_plane(tag_id) for tag_id in self.tag_ids], dtype=np.float32)


@dataclass
class RgbSurfaceCameraModel:
    raw_rgb_calib: object
    linear_raw_calib: object
    linear_display_calib: object
    camera_matrix: np.ndarray

    @classmethod
    def from_streaming_manager(cls, streaming_manager) -> "RgbSurfaceCameraModel | None":
        if pt_calibration is None or device_calibration_from_json_string is None:
            print("[SurfaceTracker] projectaria_tools calibration is unavailable; 3D tracking disabled.")
            return None

        try:
            sensors_calib_json = streaming_manager.sensors_calibration()
            device_calib = device_calibration_from_json_string(sensors_calib_json)
            raw_rgb_calib = device_calib.get_camera_calib("camera-rgb")
            linear_raw_calib = pt_calibration.get_linear_camera_calibration(
                int(raw_rgb_calib.get_image_size()[0]),
                int(raw_rgb_calib.get_image_size()[1]),
                float(np.asarray(raw_rgb_calib.get_focal_lengths(), dtype=np.float64).reshape(-1)[0]),
                "camera-rgb-linear",
                raw_rgb_calib.get_transform_device_camera(),
            )
            linear_display_calib = pt_calibration.rotate_camera_calib_cw90deg(linear_raw_calib)
            camera_matrix = _camera_matrix_from_linear_calib(linear_display_calib)
            return cls(
                raw_rgb_calib=raw_rgb_calib,
                linear_raw_calib=linear_raw_calib,
                linear_display_calib=linear_display_calib,
                camera_matrix=camera_matrix,
            )
        except Exception as exc:
            print(f"[SurfaceTracker] Failed to load RGB calibration: {exc}")
            return None

    def preprocess_bgr(self, raw_bgr: np.ndarray) -> np.ndarray:
        rectified = pt_calibration.distort_by_calibration(
            raw_bgr,
            self.linear_raw_calib,
            self.raw_rgb_calib,
        )
        return np.rot90(rectified, k=3).copy()


class AprilTagSurfaceDetector:
    def __init__(
        self,
        family: str = "tag36h11",
        required_ids: list[int] | None = None,
        surface_definition: TrackedSurfaceDefinition | None = None,
        camera_model: RgbSurfaceCameraModel | None = None,
        min_tag_area_px: float = 300.0,
        min_surface_area_px: float = 1500.0,
        detect_scale: float = 1.0,
        surface_view_size: tuple[int, int] = (800, 600),
        overlay_alpha: float = 0.22,
        ema_alpha: float = 0.35,
    ):
        self.detector = make_cv2_apriltag_detector(family)
        self.family = str(family).strip().lower()
        self.required_ids = None if not required_ids else [int(v) for v in required_ids]
        self.surface_definition = surface_definition
        self.camera_model = camera_model
        self.min_tag_area_px = float(max(0.0, min_tag_area_px))
        self.min_surface_area_px = float(max(0.0, min_surface_area_px))
        self.detect_scale = float(np.clip(detect_scale, 0.1, 1.0))
        self.surface_view_size = (
            int(max(32, surface_view_size[0])),
            int(max(32, surface_view_size[1])),
        )
        self.overlay_alpha = float(np.clip(overlay_alpha, 0.0, 1.0))
        self.ema_alpha = float(np.clip(ema_alpha, 0.0, 1.0))

        self._last_polygon = None
        self._last_ids = ()
        self._last_rvec = None
        self._last_tvec = None

    def set_camera_model(self, camera_model: RgbSurfaceCameraModel | None):
        self.camera_model = camera_model

    def prepare_frame(self, raw_bgr: np.ndarray) -> np.ndarray:
        # Keep the RGB frame in the original stream display orientation only.
        # Do not undistort or remap the RGB image.
        display_bgr = cv2.rotate(raw_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        display_bgr = cv2.rotate(display_bgr, cv2.ROTATE_180)
        return display_bgr

    def detect(self, frame_bgr: np.ndarray) -> SurfaceDetectionResult:
        detections = self._detect_tags(frame_bgr)
        result = SurfaceDetectionResult(detections=detections)
        if not detections:
            self._reset_surface_state()
            result.status = "No AprilTags detected"
            return result

        ordered_tags = None
        if self.required_ids is not None:
            by_id = {det.tag_id: det for det in detections}
            visible_required = [tag_id for tag_id in self.required_ids if tag_id in by_id]
            if len(visible_required) == 4:
                ordered_tags = [by_id[tag_id] for tag_id in self.required_ids]
            elif len(detections) >= 4:
                ordered_tags = self._order_tags_by_geometry(
                    sorted(detections, key=lambda det: det.area_px, reverse=True)[:4]
                )
            else:
                result.status = f"Waiting for 4 tags; detected_ids={[det.tag_id for det in detections]}"
                return result

        if ordered_tags is None:
            selected, fallback_status = self._select_tags_for_2d_fallback(detections)
            if selected is None:
                result.status = fallback_status
                return result
            ordered_tags = self._order_tags_for_2d(selected)
        selected_ids = [det.tag_id for det in ordered_tags]
        tag_node_polygon = np.asarray([det.center for det in ordered_tags], dtype=np.float32)
        polygon = self._surface_polygon_from_tags(ordered_tags)
        return self._finalize_result(
            frame_bgr=frame_bgr,
            result=result,
            tag_node_polygon=tag_node_polygon,
            polygon=polygon,
            selected_ids=selected_ids,
            status=f"surface ids matched to detected ids {selected_ids}",
            tracking_mode="lines_only",
            pose=None,
        )

    def draw_overlay(self, frame_bgr: np.ndarray, result: SurfaceDetectionResult) -> np.ndarray:
        annotated = frame_bgr.copy()
        selected_ids = set(result.selected_ids)

        for det in result.detections:
            poly = np.round(det.corners).astype(np.int32).reshape(-1, 1, 2)
            color = TAG_BOX_COLOR if det.tag_id in selected_ids else (255, 180, 0)
            thickness = 2 if det.tag_id in selected_ids else 1
            cv2.polylines(annotated, [poly], True, color, thickness, cv2.LINE_AA)

            center = tuple(np.round(det.center).astype(int))
            cv2.circle(annotated, center, 4, color, -1, cv2.LINE_AA)
            cv2.putText(
                annotated,
                f"id={det.tag_id}",
                (center[0] + 6, center[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

        # Draw the surface boundary (outer corners of tags).
        if result.polygon is not None:
            nodes = np.round(result.polygon).astype(np.int32)
            self._draw_cycle(annotated, nodes, shadow=(0, 0, 0), color=(255, 255, 255), thickness=7)
            self._draw_cycle(annotated, nodes, shadow=None, color=NODE_LINE_COLOR, thickness=4)
            center = np.mean(result.polygon, axis=0)
            cv2.putText(
                annotated,
                "Surface (outer)",
                (int(center[0]) + 8, int(center[1])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                NODE_LINE_COLOR,
                2,
                cv2.LINE_AA,
            )

        status = result.status
        if result.selected_ids:
            status = f"{status} | surface_ids={result.selected_ids}"
        detected_ids = [det.tag_id for det in result.detections]
        cv2.putText(annotated, status, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(annotated, status, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 255, 255), 2, cv2.LINE_AA)
        ids_text = f"detected_ids={detected_ids}"
        cv2.putText(annotated, ids_text, (16, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(annotated, ids_text, (16, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(
            annotated,
            "Orange lines = surface (outer tag corners)",
            (16, 84),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(annotated, "ESC: quit", (16, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        return annotated

    @staticmethod
    def _draw_cycle(
        image: np.ndarray,
        points: np.ndarray,
        shadow: tuple[int, int, int] | None,
        color: tuple[int, int, int],
        thickness: int,
    ) -> None:
        pts = np.asarray(points, dtype=np.int32).reshape(-1, 2)
        for i in range(len(pts)):
            p0 = tuple(pts[i])
            p1 = tuple(pts[(i + 1) % len(pts)])
            if shadow is not None:
                cv2.line(image, p0, p1, shadow, thickness + 2, cv2.LINE_AA)
            cv2.line(image, p0, p1, color, thickness, cv2.LINE_AA)

    def _detect_tags(self, frame_bgr: np.ndarray) -> list[AprilTagDetection]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.detect_scale < 0.999:
            gray_det = cv2.resize(
                gray,
                None,
                fx=self.detect_scale,
                fy=self.detect_scale,
                interpolation=cv2.INTER_AREA,
            )
            coord_scale = 1.0 / self.detect_scale
        else:
            gray_det = gray
            coord_scale = 1.0

        corners, ids, _ = self.detector.detectMarkers(gray_det)
        detections: list[AprilTagDetection] = []
        if ids is None:
            return detections

        for tag_corners, tag_id in zip(corners, ids.reshape(-1)):
            pts = np.asarray(tag_corners, dtype=np.float32).reshape(4, 2) * coord_scale
            area_px = polygon_area(pts)
            if area_px < self.min_tag_area_px:
                continue
            detections.append(
                AprilTagDetection(
                    tag_id=int(tag_id),
                    corners=pts,
                    center=np.mean(pts, axis=0),
                    area_px=float(area_px),
                )
            )
        return detections

    def _estimate_surface_pose(
        self,
        detections: list[AprilTagDetection],
    ) -> tuple[SurfacePoseEstimate | None, str]:
        if self.surface_definition is None or self.required_ids is None:
            return None, "raw RGB 2D mode"
        if self.camera_model is None:
            return None, "raw RGB 2D mode"

        by_id = {det.tag_id: det for det in detections}
        visible_ids = [tag_id for tag_id in self.surface_definition.tag_ids if tag_id in by_id]
        if not visible_ids:
            return None, "Waiting for any configured surface tags"

        object_points = []
        image_points = []
        for tag_id in visible_ids:
            object_points.append(self.surface_definition.tag_corners_object(tag_id))
            image_points.append(by_id[tag_id].corners.astype(np.float32))

        object_points = np.concatenate(object_points, axis=0).astype(np.float32)
        image_points = np.concatenate(image_points, axis=0).astype(np.float32)
        rvec, tvec = self._solve_pose(object_points, image_points)
        if rvec is None or tvec is None:
            return None, f"Pose solve failed for visible tags {visible_ids}"

        image_corners = self._project_points(self.surface_definition.surface_corners_object(), rvec, tvec)
        if image_corners is None or not np.isfinite(image_corners).all():
            return None, f"Projection failed for visible tags {visible_ids}"

        center_px = self._project_points(self.surface_definition.center_object(), rvec, tvec)
        normal_tip_px = self._project_points(self.surface_definition.normal_tip_object(), rvec, tvec)
        pose = SurfacePoseEstimate(
            rvec=rvec,
            tvec=tvec,
            visible_tag_ids=visible_ids,
            image_corners=order_quad_points(image_corners.reshape(4, 2)),
            center_px=None if center_px is None else center_px.reshape(-1, 2)[0],
            normal_tip_px=None if normal_tip_px is None else normal_tip_px.reshape(-1, 2)[0],
        )
        return pose, f"Tracked from tags {visible_ids}"

    def _estimate_surface_projection(
        self,
        detections: list[AprilTagDetection],
    ) -> tuple[SurfaceProjectionEstimate | None, str]:
        if self.surface_definition is None or self.required_ids is None:
            return None, "projection mode disabled"

        by_id = {det.tag_id: det for det in detections}
        visible_ids = [tag_id for tag_id in self.surface_definition.tag_ids if tag_id in by_id]
        if not visible_ids:
            return None, "waiting for configured surface tags"

        plane_points = []
        image_points = []
        for tag_id in visible_ids:
            plane_points.append(self.surface_definition.tag_corners_plane(tag_id))
            image_points.append(by_id[tag_id].corners.astype(np.float32))

        plane_points = np.concatenate(plane_points, axis=0).reshape(-1, 2)
        image_points = np.concatenate(image_points, axis=0).reshape(-1, 2)
        if plane_points.shape[0] < 4:
            return None, f"not enough correspondences for tags {visible_ids}"

        method = cv2.RANSAC if plane_points.shape[0] > 4 else 0
        try:
            homography, _ = cv2.findHomography(
                plane_points,
                image_points,
                method=method,
                ransacReprojThreshold=4.0,
            )
        except cv2.error:
            homography = None
        if homography is None:
            return None, f"homography solve failed for tags {visible_ids}"

        try:
            image_corners = cv2.perspectiveTransform(
                self.surface_definition.surface_corners_plane().reshape(1, 4, 2),
                homography,
            ).reshape(4, 2)
            tag_node_polygon = cv2.perspectiveTransform(
                self.surface_definition.tag_node_polygon_plane().reshape(1, 4, 2),
                homography,
            ).reshape(4, 2)
        except cv2.error:
            return None, f"surface projection failed for tags {visible_ids}"

        if not np.isfinite(image_corners).all() or not np.isfinite(tag_node_polygon).all():
            return None, f"invalid surface projection for tags {visible_ids}"

        projection = SurfaceProjectionEstimate(
            visible_tag_ids=visible_ids,
            homography=np.asarray(homography, dtype=np.float64),
            image_corners=order_quad_points(np.asarray(image_corners, dtype=np.float32)),
            tag_node_polygon=order_quad_points(np.asarray(tag_node_polygon, dtype=np.float32)),
        )
        return projection, f"surface projection from tags {visible_ids}"

    def _solve_pose(self, object_points: np.ndarray, image_points: np.ndarray):
        camera_matrix = self.camera_model.camera_matrix
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        attempts: list[tuple[int, bool]] = []
        if self._last_rvec is not None and self._last_tvec is not None:
            attempts.append((cv2.SOLVEPNP_ITERATIVE, True))
        if object_points.shape[0] == 4 and hasattr(cv2, "SOLVEPNP_IPPE"):
            attempts.append((cv2.SOLVEPNP_IPPE, False))
        attempts.append((cv2.SOLVEPNP_ITERATIVE, False))

        for flags, use_guess in attempts:
            try:
                if use_guess:
                    ok, rvec, tvec = cv2.solvePnP(
                        object_points,
                        image_points,
                        camera_matrix,
                        dist_coeffs,
                        rvec=self._last_rvec,
                        tvec=self._last_tvec,
                        useExtrinsicGuess=True,
                        flags=flags,
                    )
                else:
                    ok, rvec, tvec = cv2.solvePnP(
                        object_points,
                        image_points,
                        camera_matrix,
                        dist_coeffs,
                        flags=flags,
                    )
            except cv2.error:
                continue

            if not ok or float(np.asarray(tvec).reshape(-1)[2]) <= 0.0:
                continue

            if hasattr(cv2, "solvePnPRefineLM") and object_points.shape[0] >= 4:
                try:
                    rvec, tvec = cv2.solvePnPRefineLM(
                        object_points,
                        image_points,
                        camera_matrix,
                        dist_coeffs,
                        rvec,
                        tvec,
                    )
                except cv2.error:
                    pass

            self._last_rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
            self._last_tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
            return self._last_rvec.copy(), self._last_tvec.copy()

        return None, None

    def _project_points(self, object_points: np.ndarray, rvec: np.ndarray, tvec: np.ndarray):
        if self.camera_model is None:
            return None
        image_points, _ = cv2.projectPoints(
            np.asarray(object_points, dtype=np.float32),
            np.asarray(rvec, dtype=np.float64),
            np.asarray(tvec, dtype=np.float64),
            self.camera_model.camera_matrix,
            np.zeros((4, 1), dtype=np.float64),
        )
        return image_points.reshape(-1, 2).astype(np.float32)

    def _select_tags_for_2d_fallback(
        self,
        detections: list[AprilTagDetection],
    ) -> tuple[list[AprilTagDetection] | None, str]:
        if self.required_ids is not None:
            by_id = {det.tag_id: det for det in detections}
            missing = [tag_id for tag_id in self.required_ids if tag_id not in by_id]
            if missing:
                return None, f"Waiting for required tags {missing}"
            return [by_id[tag_id] for tag_id in self.required_ids], "2D fallback from required tags"

        if len(detections) < 4:
            return None, f"Need 4 AprilTags for 2D fallback, found {len(detections)}"
        selected = sorted(detections, key=lambda det: det.area_px, reverse=True)[:4]
        return selected, f"2D fallback using 4 largest AprilTags out of {len(detections)} detections"

    def _order_tags_for_2d(self, detections: list[AprilTagDetection]) -> list[AprilTagDetection]:
        if self.required_ids is not None:
            by_id = {det.tag_id: det for det in detections}
            return [by_id[tag_id] for tag_id in self.required_ids]

        return self._order_tags_by_geometry(detections)

    @staticmethod
    def _order_tags_by_geometry(detections: list[AprilTagDetection]) -> list[AprilTagDetection]:
        centers = np.asarray([det.center for det in detections], dtype=np.float32)
        ordered_centers = order_quad_points(centers)

        remaining = list(range(len(detections)))
        ordered_detections = []
        for pt in ordered_centers:
            best_idx = min(remaining, key=lambda idx: float(np.linalg.norm(detections[idx].center - pt)))
            ordered_detections.append(detections[best_idx])
            remaining.remove(best_idx)
        return ordered_detections

    def _surface_polygon_from_tags(self, ordered_tags: list[AprilTagDetection]) -> np.ndarray:
        # Ordered tags are TL, TR, BR, BL. OpenCV marker corners are TL, TR, BR, BL.
        # Use outer corners: TL corner of TL tag, TR corner of TR tag, etc.
        outer_corner_idx_by_quad = [0, 1, 2, 3]
        chosen = [
            det.corners[corner_idx]
            for det, corner_idx in zip(ordered_tags, outer_corner_idx_by_quad)
        ]
        return order_quad_points(np.asarray(chosen, dtype=np.float32))

    def _finalize_result(
        self,
        frame_bgr: np.ndarray,
        result: SurfaceDetectionResult,
        tag_node_polygon: np.ndarray | None,
        polygon: np.ndarray,
        selected_ids: list[int],
        status: str,
        tracking_mode: str,
        pose: SurfacePoseEstimate | None,
    ) -> SurfaceDetectionResult:
        polygon = order_quad_points(np.asarray(polygon, dtype=np.float32).reshape(4, 2))
        area_px = polygon_area(polygon)

        polygon = self._smooth_polygon(polygon, tuple(selected_ids))
        if pose is not None:
            pose.image_corners = polygon.copy()

        result.selected_ids = list(selected_ids)
        result.tag_node_polygon = (
            None
            if tag_node_polygon is None
            else order_quad_points(np.asarray(tag_node_polygon, dtype=np.float32).reshape(4, 2))
        )
        result.polygon = polygon
        result.homography = None
        result.rectified = None
        result.surface_mask = None
        result.masked_rgb = None
        result.pose = pose
        result.tracking_mode = tracking_mode
        if area_px < self.min_surface_area_px:
            result.status = f"{status} | warning: small surface area ({area_px:.0f}px^2)"
        else:
            result.status = status
        return result

    def _build_surface_mask(self, image_shape_hw: tuple[int, int], polygon: np.ndarray) -> np.ndarray:
        h, w = image_shape_hw
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(polygon).astype(np.int32), 255, cv2.LINE_AA)
        return mask

    def _rectify_surface(self, frame_bgr: np.ndarray, polygon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        width, height = self.surface_view_size
        dst = np.asarray(
            [
                [0.0, 0.0],
                [width - 1.0, 0.0],
                [width - 1.0, height - 1.0],
                [0.0, height - 1.0],
            ],
            dtype=np.float32,
        )
        homography = cv2.getPerspectiveTransform(polygon.astype(np.float32), dst)
        rectified = cv2.warpPerspective(frame_bgr, homography, (width, height))
        return homography, rectified

    def _smooth_polygon(self, polygon: np.ndarray, ids: tuple[int, ...]) -> np.ndarray:
        polygon = np.asarray(polygon, dtype=np.float32).reshape(4, 2)
        if self._last_polygon is None or self._last_ids != ids or self.ema_alpha <= 0.0:
            self._last_polygon = polygon.copy()
            self._last_ids = ids
            return polygon

        smoothed = (1.0 - self.ema_alpha) * self._last_polygon + self.ema_alpha * polygon
        self._last_polygon = smoothed.astype(np.float32)
        self._last_ids = ids
        return self._last_polygon.copy()

    def _draw_surface_inset(self, frame_bgr: np.ndarray, rectified_bgr: np.ndarray) -> np.ndarray:
        out = frame_bgr.copy()
        h, w = out.shape[:2]
        inset_w = min(int(round(w * 0.30)), w - 24)
        inset_w = max(120, inset_w)
        aspect = rectified_bgr.shape[0] / max(1, rectified_bgr.shape[1])
        inset_h = min(int(round(inset_w * aspect)), max(100, int(round(h * 0.32))), h - 48)
        if inset_w <= 0 or inset_h <= 0:
            return out

        inset = cv2.resize(rectified_bgr, (inset_w, inset_h), interpolation=cv2.INTER_LINEAR)
        x1 = w - 16
        y1 = h - 16
        x0 = x1 - inset_w
        y0 = y1 - inset_h
        if x0 < 0 or y0 < 0:
            return out

        cv2.rectangle(out, (x0 - 4, y0 - 28), (x1 + 4, y1 + 4), (0, 0, 0), -1, cv2.LINE_AA)
        out[y0:y1, x0:x1] = inset
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, "Tracked surface", (x0, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        return out

    def _reset_surface_state(self):
        self._last_polygon = None
        self._last_ids = ()


class MultiCameraStreamingObserver:
    def __init__(
        self,
        surface_detector: AprilTagSurfaceDetector,
        rgb_flip_x: bool = False,
        rgb_flip_y: bool = False,
    ):
        self.surface_detector = surface_detector
        self.rgb_flip_x = bool(rgb_flip_x)
        self.rgb_flip_y = bool(rgb_flip_y)

        self._lock = threading.Lock()
        self.last_rgb_frame = None
        self.last_et_frame = None
        self.last_surface_frame = None
        self.last_surface_mask_frame = None
        self.last_status = "Waiting for frames"
        self._printed_rgb_shape = False
        self._printed_et_shape = False

    def on_image_received(self, image: np.ndarray, record):
        cam_id = getattr(record, "camera_id", None)
        if cam_id == aria.CameraId.Rgb:
            self._handle_rgb_frame(image)
        elif cam_id == aria.CameraId.EyeTrack:
            self._handle_et_frame(image)

    def get_latest(self):
        with self._lock:
            rgb = None if self.last_rgb_frame is None else self.last_rgb_frame.copy()
            et = None if self.last_et_frame is None else self.last_et_frame.copy()
            surface = None if self.last_surface_frame is None else self.last_surface_frame.copy()
            mask = None if self.last_surface_mask_frame is None else self.last_surface_mask_frame.copy()
            status = str(self.last_status)
        return rgb, et, surface, mask, status

    def _handle_rgb_frame(self, image: np.ndarray):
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
        result = self.surface_detector.detect(display_bgr)
        annotated = self.surface_detector.draw_overlay(display_bgr, result)

        annotated = self._apply_display_flips(annotated)
        rectified = self._apply_display_flips(result.rectified)
        masked = self._apply_display_flips(result.masked_rgb)

        with self._lock:
            self.last_rgb_frame = annotated
            self.last_surface_frame = rectified
            self.last_surface_mask_frame = masked
            self.last_status = result.status

    def _handle_et_frame(self, image: np.ndarray):
        gray = image[..., 0] if image.ndim == 3 else image
        if not self._printed_et_shape:
            print(f"EyeTrack frame resolution (raw): {gray.shape}")
            self._printed_et_shape = True

        panel = render_eye_track_panel(gray)
        with self._lock:
            self.last_et_frame = panel

    def _apply_display_flips(self, image: np.ndarray | None) -> np.ndarray | None:
        if image is None:
            return None
        out = image
        if self.rgb_flip_x:
            out = cv2.flip(out, 1)
        if self.rgb_flip_y:
            out = cv2.flip(out, 0)
        return out


class AriaLiveStreamApp:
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
            surface_view_size=(args.surface_view_width, args.surface_view_height),
            overlay_alpha=args.overlay_alpha,
            ema_alpha=args.surface_ema_alpha,
        )
        self.observer = MultiCameraStreamingObserver(
            surface_detector=self.surface_detector,
            rgb_flip_x=args.rgb_flip_x,
            rgb_flip_y=args.rgb_flip_y,
        )

    def run(self):
        self.start()
        cv2.namedWindow("Aria RGB + Surface Tracker", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Aria EyeTrack (left/right)", cv2.WINDOW_NORMAL)

        try:
            while True:
                rgb, et, surface, mask, _ = self.observer.get_latest()
                if rgb is not None:
                    cv2.imshow("Aria RGB + Surface Tracker", rgb)
                if et is not None:
                    cv2.imshow("Aria EyeTrack (left/right)", et)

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

        # Keep the RGB frame raw on screen; calibration-backed remapping is disabled.
        self.surface_detector.set_camera_model(None)
        if self.args.tag_ids is not None:
            print("[SurfaceTracker] Running in raw-RGB 2D surface mode with ordered tag IDs.")
        else:
            print("[SurfaceTracker] Running in raw-RGB 2D fallback mode.")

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
        if self.args.streaming_interface == "usb":
            cfg.streaming_interface = aria.StreamingInterface.Usb
        else:
            cfg.streaming_interface = aria.StreamingInterface.Wifi
        cfg.security_options.use_ephemeral_certs = True
        streaming_manager.streaming_config = cfg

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
        description="Live Aria RGB + EyeTrack stream with AprilTag-based surface tracking."
    )
    parser.add_argument("--interface", dest="streaming_interface", type=str, required=True, choices=["usb", "wifi"])
    parser.add_argument("--profile", dest="profile_name", type=str, default="profile5")
    parser.add_argument("--device-ip", type=str, default=None)
    parser.add_argument("--update_iptables", default=False, action="store_true")

    parser.add_argument(
        "--apriltag-family",
        type=str,
        default="tag36h11",
        choices=sorted(APRILTAG_FAMILY_TO_CV2_DICT),
        help="AprilTag family used by the plane markers.",
    )
    parser.add_argument(
        "--tag-ids",
        nargs="*",
        type=int,
        default=None,
        help=(
            "Ordered AprilTag IDs for tracked-surface mode: top-left top-right "
            "bottom-right bottom-left. If omitted, the script falls back to 2D "
            "surface enclosure from the 4 largest visible tags."
        ),
    )
    parser.add_argument("--min-tag-area-px", type=float, default=300.0)
    parser.add_argument("--min-surface-area-px", type=float, default=1500.0)
    parser.add_argument(
        "--tag-detect-scale",
        type=float,
        default=1.0,
        help="Detection downscale factor in (0, 1]. Lower values improve speed at the cost of accuracy.",
    )
    parser.add_argument(
        "--surface-view-width",
        "--surface-width",
        dest="surface_view_width",
        type=int,
        default=800,
        help="Width of the rectified surface view in pixels.",
    )
    parser.add_argument(
        "--surface-view-height",
        "--surface-height",
        dest="surface_view_height",
        type=int,
        default=600,
        help="Height of the rectified surface view in pixels.",
    )
    parser.add_argument(
        "--surface-width-m",
        type=float,
        default=1.0,
        help="Physical or normalized width of the tracked surface. Used only in tracked-surface mode.",
    )
    parser.add_argument(
        "--surface-height-m",
        type=float,
        default=1.0,
        help="Physical or normalized height of the tracked surface. Used only in tracked-surface mode.",
    )
    parser.add_argument(
        "--tag-size-m",
        type=float,
        default=0.25,
        help="Physical or normalized side length of each corner AprilTag. Used only in tracked-surface mode.",
    )
    parser.add_argument(
        "--surface-inset-x-m",
        type=float,
        default=0.0,
        help="Horizontal offset from each tag's inner corner to the tracked surface corner.",
    )
    parser.add_argument(
        "--surface-inset-y-m",
        type=float,
        default=0.0,
        help="Vertical offset from each tag's inner corner to the tracked surface corner.",
    )
    parser.add_argument("--surface-ema-alpha", type=float, default=0.35)
    parser.add_argument("--overlay-alpha", type=float, default=0.22)
    parser.add_argument("--rgb-flip-x", action="store_true")
    parser.add_argument("--rgb-flip-y", action="store_true")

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

    app = AriaLiveStreamApp(args)
    app.run()


if __name__ == "__main__":
    main()

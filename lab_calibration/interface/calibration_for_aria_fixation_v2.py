#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-phase fixation calibration GUI.

The original smooth-pursuit trajectory is replaced with sparse static fixation
targets sampled along the same 16-ray layout. All targets stay visible in blue.
The active target turns red for a configurable fixation interval, and the script
logs:
1. `phase2_targets.csv`: one row per target with position and yaw/pitch.
2. `phase2_samples.csv`: timeline samples at ~60 Hz during each fixation.
3. `phase2_fixation_events.csv`: one row per target with onset/offset times.

AprilTag images (if present) are shown in 4 corners but no device connection.
"""

from __future__ import annotations

import csv
import math
import sys
import time
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPixmap
from PyQt6.QtWidgets import QApplication, QLabel, QWidget

# ------------------------
# Config
# ------------------------
DOT_RADIUS = 6
HIGHLIGHT_RADIUS = 8

DEFAULT_FIXATION_DURATION_MS = 1500
FIXATION_GAP_MS = 300
PHASE2_SAMPLE_INTERVAL_MS = 16
ORIGIN_DISTANCE_CM = 45.0

# Fixed screen size for yaw/pitch computation and ray targets.
SCREEN_W_CM = 64.45
SCREEN_H_CM = 40.32

TARGET_MARGIN_PX = 200
NUM_RAYS = 16
# Sample a small number of fixation points along each ray while still spanning
# the full field of view. Add more fractions here if denser coverage is needed.
RADIAL_FRACTIONS = (0.5, 1.0)
INCLUDE_CENTER_TARGET = True

# Optional per-target duration overrides, keyed by target_idx.
# Example: {0: 2500, 5: 3000}
FIXATION_DURATION_OVERRIDES_MS: dict[int, int] = {}

APRILTAG_DIR = Path(__file__).resolve().parent / "apriltags"

INACTIVE_DOT_COLOR = QColor(0, 102, 204)
ACTIVE_DOT_COLOR = QColor(255, 0, 0)
RAY_COLOR = QColor(180, 180, 180)
BOUNDARY_COLOR = QColor(220, 220, 220)


# ------------------------
# Helper: coordinates and yaw/pitch
# ------------------------
def screen_cm_to_pixel(
    x_cm: float,
    y_cm: float,
    screen_w_px: int,
    screen_h_px: int,
    px_to_cm_x: float,
    px_to_cm_y: float,
):
    cx = screen_w_px / 2.0
    cy = screen_h_px / 2.0
    x_px = cx + (x_cm / px_to_cm_x)
    y_px = cy - (y_cm / px_to_cm_y)
    return x_px, y_px


def pixel_to_screen_cm(
    x_px: float,
    y_px: float,
    screen_w_px: int,
    screen_h_px: int,
    px_to_cm_x: float,
    px_to_cm_y: float,
):
    cx = screen_w_px / 2.0
    cy = screen_h_px / 2.0
    x_cm = (x_px - cx) * px_to_cm_x
    y_cm = (cy - y_px) * px_to_cm_y
    return x_cm, y_cm


def compute_yaw_pitch_from_screen_cm(x_cm: float, y_cm: float):
    yaw = math.degrees(math.atan2(x_cm, ORIGIN_DISTANCE_CM))
    pitch = math.degrees(math.atan2(y_cm, ORIGIN_DISTANCE_CM))
    return yaw, pitch


def compute_yaw_pitch_from_pixel(
    x_px: float,
    y_px: float,
    screen_w_px: int,
    screen_h_px: int,
    px_to_cm_x: float,
    px_to_cm_y: float,
):
    x_cm, y_cm = pixel_to_screen_cm(
        x_px,
        y_px,
        screen_w_px,
        screen_h_px,
        px_to_cm_x,
        px_to_cm_y,
    )
    return compute_yaw_pitch_from_screen_cm(x_cm, y_cm)


# ------------------------
# Dot widget
# ------------------------
class FixationDotWidget(QWidget):
    """A static fixation dot that toggles between blue and red."""

    def __init__(self, x: float, y: float, radius: int, parent=None):
        super().__init__(parent)
        self.cx = int(round(x))
        self.cy = int(round(y))
        self.r = radius
        self.active = False
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.resize(HIGHLIGHT_RADIUS * 2 + 10, HIGHLIGHT_RADIUS * 2 + 10)
        self.move(int(self.cx - HIGHLIGHT_RADIUS), int(self.cy - HIGHLIGHT_RADIUS))
        self.show()

    def set_active(self, active: bool):
        self.active = bool(active)
        self.update()

    def paintEvent(self, ev):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        qp.setBrush(ACTIVE_DOT_COLOR if self.active else INACTIVE_DOT_COLOR)
        qp.setPen(Qt.PenStyle.NoPen)
        center = self.rect().center()
        radius = HIGHLIGHT_RADIUS if self.active else self.r
        qp.drawEllipse(center, radius, radius)


# ------------------------
# Fixation window
# ------------------------
class FixationWindow(QWidget):
    def __init__(self, save_dir: Path):
        super().__init__()
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        screen = QApplication.primaryScreen()
        if screen is None:
            raise RuntimeError("No primary screen available.")

        geo = screen.geometry()
        self.w = geo.width()
        self.h = geo.height()
        self.setGeometry(geo)
        self.setWindowTitle("Phase 2: Sparse fixation targets across 16 rays")
        self.setStyleSheet("background: white;")
        self.showFullScreen()

        self.px_to_cm_x = SCREEN_W_CM / float(self.w)
        self.px_to_cm_y = SCREEN_H_CM / float(self.h)
        self.center_x = self.w / 2.0
        self.center_y = self.h / 2.0
        self.margin_x_cm = TARGET_MARGIN_PX * self.px_to_cm_x
        self.margin_y_cm = TARGET_MARGIN_PX * self.px_to_cm_y

        self.corner_labels = []
        self._add_apriltags()

        self.boundary_targets = self._generate_ray_targets(NUM_RAYS)
        self.targets = self._build_fixation_targets()
        self.dots = [
            FixationDotWidget(target["x_px"], target["y_px"], DOT_RADIUS, parent=self)
            for target in self.targets
        ]

        self.sequence = [target["target_idx"] for target in self.targets]
        self.seq_idx = 0
        self.current_target_idx = -1
        self.current_fixation_duration_ms = DEFAULT_FIXATION_DURATION_MS
        self.fixation_start_ts = 0.0
        self.fixation_start_iso = ""
        self.phase = "idle"

        self.phase2_targets_csv = self.save_dir / "phase2_targets.csv"
        self.phase2_csv = self.save_dir / "phase2_samples.csv"
        self.phase2_events_csv = self.save_dir / "phase2_fixation_events.csv"
        self._write_target_metadata()
        self._initialize_timeline_csv()
        self._initialize_event_csv()

        self.sample_timer = QTimer(self)
        self.sample_timer.setInterval(PHASE2_SAMPLE_INTERVAL_MS)
        self.sample_timer.timeout.connect(self._sample_current_fixation)

        QTimer.singleShot(800, self._start_next_fixation)

    def _add_apriltags(self):
        size_px = 128
        positions = [
            (0, 0),
            (self.w - size_px, 0),
            (0, self.h - size_px),
            (self.w - size_px, self.h - size_px),
        ]
        for idx, (x_pos, y_pos) in enumerate(positions, start=1):
            label = QLabel(self)
            image_path = APRILTAG_DIR / f"apriltags_tag36h11_0-{idx}.jpeg"
            if image_path.exists():
                pixmap = QPixmap(str(image_path)).scaled(
                    size_px,
                    size_px,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                label.setPixmap(pixmap)
            label.setFixedSize(size_px, size_px)
            label.setStyleSheet("background: transparent;")
            label.move(int(x_pos), int(y_pos))
            label.raise_()
            label.show()
            self.corner_labels.append(label)

    def paintEvent(self, ev):
        super().paintEvent(ev)
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)

        qp.setPen(BOUNDARY_COLOR)
        qp.drawRect(
            int(TARGET_MARGIN_PX),
            int(TARGET_MARGIN_PX),
            int(self.w - 2 * TARGET_MARGIN_PX),
            int(self.h - 2 * TARGET_MARGIN_PX),
        )

        qp.setPen(RAY_COLOR)
        for boundary in self.boundary_targets:
            qp.drawLine(
                int(round(self.center_x)),
                int(round(self.center_y)),
                int(round(boundary["x_px"])),
                int(round(boundary["y_px"])),
            )

    def _generate_ray_targets(self, n: int):
        x_extent_cm = (SCREEN_W_CM / 2.0) - self.margin_x_cm
        y_extent_cm = (SCREEN_H_CM / 2.0) - self.margin_y_cm
        if x_extent_cm <= 0 or y_extent_cm <= 0:
            raise ValueError("Target margin is too large for the configured screen size.")

        targets = []
        start_deg = -135.0
        step_deg = 360.0 / float(n)
        eps = 1e-9

        for ray_idx in range(n):
            theta = math.radians(start_deg + ray_idx * step_deg)
            dx = math.cos(theta)
            dy = math.sin(theta)
            t_candidates = []

            if abs(dx) > eps:
                for x_limit_cm in (-x_extent_cm, x_extent_cm):
                    t_value = x_limit_cm / dx
                    if t_value > 0:
                        y_cm = t_value * dy
                        if -y_extent_cm - 1e-6 <= y_cm <= y_extent_cm + 1e-6:
                            t_candidates.append(t_value)

            if abs(dy) > eps:
                for y_limit_cm in (-y_extent_cm, y_extent_cm):
                    t_value = y_limit_cm / dy
                    if t_value > 0:
                        x_cm = t_value * dx
                        if -x_extent_cm - 1e-6 <= x_cm <= x_extent_cm + 1e-6:
                            t_candidates.append(t_value)

            if not t_candidates:
                x_cm = 0.0
                y_cm = 0.0
            else:
                t_boundary = min(t_candidates)
                x_cm = t_boundary * dx
                y_cm = t_boundary * dy

            x_px, y_px = screen_cm_to_pixel(
                x_cm,
                y_cm,
                self.w,
                self.h,
                self.px_to_cm_x,
                self.px_to_cm_y,
            )
            targets.append(
                {
                    "ray_idx": ray_idx,
                    "x_cm": x_cm,
                    "y_cm": y_cm,
                    "x_px": x_px,
                    "y_px": y_px,
                }
            )

        return targets

    def _build_fixation_targets(self):
        raw_targets = []

        if INCLUDE_CENTER_TARGET:
            raw_targets.append(
                {
                    "ray_idx": -1,
                    "radius_level": -1,
                    "radial_fraction": 0.0,
                    "x_cm": 0.0,
                    "y_cm": 0.0,
                }
            )

        for radius_level, radial_fraction in enumerate(RADIAL_FRACTIONS):
            for boundary in self.boundary_targets:
                raw_targets.append(
                    {
                        "ray_idx": boundary["ray_idx"],
                        "radius_level": radius_level,
                        "radial_fraction": radial_fraction,
                        "x_cm": boundary["x_cm"] * radial_fraction,
                        "y_cm": boundary["y_cm"] * radial_fraction,
                    }
                )

        targets = []
        for target_idx, raw_target in enumerate(raw_targets):
            x_px, y_px = screen_cm_to_pixel(
                raw_target["x_cm"],
                raw_target["y_cm"],
                self.w,
                self.h,
                self.px_to_cm_x,
                self.px_to_cm_y,
            )
            yaw_deg, pitch_deg = compute_yaw_pitch_from_screen_cm(
                raw_target["x_cm"],
                raw_target["y_cm"],
            )
            targets.append(
                {
                    "target_idx": target_idx,
                    "ray_idx": raw_target["ray_idx"],
                    "radius_level": raw_target["radius_level"],
                    "radial_fraction": raw_target["radial_fraction"],
                    "x_cm": raw_target["x_cm"],
                    "y_cm": raw_target["y_cm"],
                    "x_px": x_px,
                    "y_px": y_px,
                    "yaw_deg": yaw_deg,
                    "pitch_deg": pitch_deg,
                    "planned_duration_ms": FIXATION_DURATION_OVERRIDES_MS.get(
                        target_idx,
                        DEFAULT_FIXATION_DURATION_MS,
                    ),
                }
            )

        return targets

    def _write_target_metadata(self):
        with self.phase2_targets_csv.open("w", newline="", encoding="utf-8") as file_obj:
            writer = csv.writer(file_obj)
            writer.writerow(
                [
                    "target_idx",
                    "x_px",
                    "y_px",
                    "x_cm",
                    "y_cm",
                    "yaw_deg",
                    "pitch_deg",
                    "ray_idx",
                    "radius_level",
                    "radial_fraction",
                    "planned_duration_ms",
                ]
            )
            for target in self.targets:
                writer.writerow(
                    [
                        target["target_idx"],
                        int(round(target["x_px"])),
                        int(round(target["y_px"])),
                        round(target["x_cm"], 4),
                        round(target["y_cm"], 4),
                        round(target["yaw_deg"], 4),
                        round(target["pitch_deg"], 4),
                        target["ray_idx"],
                        target["radius_level"],
                        target["radial_fraction"],
                        target["planned_duration_ms"],
                    ]
                )

    def _initialize_timeline_csv(self):
        with self.phase2_csv.open("w", newline="", encoding="utf-8") as file_obj:
            writer = csv.writer(file_obj)
            writer.writerow(
                [
                    "timestamp_iso",
                    "x_px",
                    "y_px",
                    "yaw_deg",
                    "pitch_deg",
                    "target_idx",
                    "phase",
                    "elapsed_ms",
                    "planned_duration_ms",
                ]
            )

    def _initialize_event_csv(self):
        with self.phase2_events_csv.open("w", newline="", encoding="utf-8") as file_obj:
            writer = csv.writer(file_obj)
            writer.writerow(
                [
                    "target_idx",
                    "x_px",
                    "y_px",
                    "yaw_deg",
                    "pitch_deg",
                    "start_iso",
                    "end_iso",
                    "duration_ms",
                ]
            )

    def _start_next_fixation(self):
        if self.seq_idx >= len(self.sequence):
            print("Phase 2 fixation done.")
            self.close()
            return

        self.current_target_idx = self.sequence[self.seq_idx]
        target = self.targets[self.current_target_idx]
        self.current_fixation_duration_ms = target["planned_duration_ms"]
        self.fixation_start_ts = time.time()
        self.fixation_start_iso = datetime.now().isoformat(timespec="milliseconds")
        self.phase = "fixation"
        self.dots[self.current_target_idx].set_active(True)
        self._append_sample(target, 0.0)
        self.sample_timer.start()

    def _sample_current_fixation(self):
        if self.current_target_idx < 0:
            return

        target = self.targets[self.current_target_idx]
        elapsed_ms = (time.time() - self.fixation_start_ts) * 1000.0
        elapsed_ms = min(elapsed_ms, float(self.current_fixation_duration_ms))
        self._append_sample(target, elapsed_ms)

        if elapsed_ms >= float(self.current_fixation_duration_ms):
            self.sample_timer.stop()
            self._finish_current_fixation()

    def _append_sample(self, target: dict, elapsed_ms: float):
        x_px = int(round(target["x_px"]))
        y_px = int(round(target["y_px"]))
        yaw_deg, pitch_deg = compute_yaw_pitch_from_pixel(
            x_px,
            y_px,
            self.w,
            self.h,
            self.px_to_cm_x,
            self.px_to_cm_y,
        )
        timestamp_iso = datetime.now().isoformat(timespec="milliseconds")

        with self.phase2_csv.open("a", newline="", encoding="utf-8") as file_obj:
            writer = csv.writer(file_obj)
            writer.writerow(
                [
                    timestamp_iso,
                    x_px,
                    y_px,
                    round(yaw_deg, 4),
                    round(pitch_deg, 4),
                    target["target_idx"],
                    self.phase,
                    round(elapsed_ms, 2),
                    self.current_fixation_duration_ms,
                ]
            )

    def _finish_current_fixation(self):
        target = self.targets[self.current_target_idx]
        self.dots[self.current_target_idx].set_active(False)
        end_iso = datetime.now().isoformat(timespec="milliseconds")

        with self.phase2_events_csv.open("a", newline="", encoding="utf-8") as file_obj:
            writer = csv.writer(file_obj)
            writer.writerow(
                [
                    target["target_idx"],
                    int(round(target["x_px"])),
                    int(round(target["y_px"])),
                    round(target["yaw_deg"], 4),
                    round(target["pitch_deg"], 4),
                    self.fixation_start_iso,
                    end_iso,
                    self.current_fixation_duration_ms,
                ]
            )

        self.current_target_idx = -1
        self.phase = "gap"
        self.seq_idx += 1
        QTimer.singleShot(FIXATION_GAP_MS, self._start_next_fixation)


# ------------------------
# Main
# ------------------------
def main():
    base_save = Path.cwd() / "calibration_results"
    participant = input("Participant ID (press Enter for 'P0'): ").strip() or "P0"
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    session_dir = base_save / participant / stamp
    session_dir.mkdir(parents=True, exist_ok=True)
    print("Saving to:", session_dir)

    app = QApplication(sys.argv)

    p2_dir = session_dir / "phase2"
    win = FixationWindow(p2_dir)
    win.show()
    app.exec()

    print("All finished. Results stored in:", session_dir)
    print("Targets CSV:", str(p2_dir / "phase2_targets.csv"))
    print("Timeline CSV:", str(p2_dir / "phase2_samples.csv"))
    print("Events CSV:", str(p2_dir / "phase2_fixation_events.csv"))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-phase calibration GUI (Phase 2 only).
Phase 2: red dot starts center, moves along 16 directions (rays) to the inner-rectangle boundary
         (stop margin px from screen border), then back to center.
         During movement we sample at ~60 Hz and record:
         timestamp,x_px,y_px,yaw_deg,pitch_deg,target_idx,phase.
AprilTag images (if present) are shown in 4 corners but no device connection.
"""

from __future__ import annotations
import sys, time, math, csv
from pathlib import Path
from datetime import datetime

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QPainter, QColor, QPixmap
from PyQt6.QtWidgets import QApplication, QWidget, QLabel

# ------------------------
# Config
# ------------------------
DOT_RADIUS = 8
HIGHLIGHT_RADIUS = 8

PHASE2_MOVE_DURATION_MS = 5000       # 移动到目标点用 5s（来回均为 5s）
PHASE2_SAMPLE_INTERVAL_MS = 16       # ~60Hz
ORIGIN_DISTANCE_CM = 45.0            # 原点距离屏幕中心垂直距离（cm）
APRILTAG_DIR = Path(__file__).resolve().parent / "apriltags"

TARGET_MARGIN_PX = 200               # 距离屏幕边界 200px 的“内框”
NUM_RAYS = 16                        # 16 个角度（每 22.5°）


# ------------------------
# Helper: yaw/pitch
# ------------------------
def compute_yaw_pitch_from_pixel(x_px: float, y_px: float, screen_w_px: int, screen_h_px: int, px_to_cm: float):
    cx = screen_w_px / 2.0
    cy = screen_h_px / 2.0
    x_cm = (x_px - cx) * px_to_cm
    y_cm = (cy - y_px) * px_to_cm  # flip so +Y is up
    z_cm = ORIGIN_DISTANCE_CM
    yaw = math.degrees(math.atan2(x_cm, z_cm))
    pitch = math.degrees(math.atan2(y_cm, z_cm))
    return yaw, pitch


# ------------------------
# Dot widget
# ------------------------
class MovingDotWidget(QWidget):
    """A single red dot we can animate by setting its center position."""
    def __init__(self, x: int, y: int, radius: int, parent=None):
        super().__init__(parent)
        self.cx = int(x); self.cy = int(y)
        self.r = radius
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.resize(self.r * 2 + 10, self.r * 2 + 10)
        self.move(int(self.cx - self.r), int(self.cy - self.r))
        self.show()

    def set_center(self, x: int, y: int):
        self.cx = int(x); self.cy = int(y)
        self.move(int(self.cx - self.r), int(self.cy - self.r))
        self.update()

    def paintEvent(self, ev):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        qp.setBrush(QColor(255, 0, 0))
        qp.setPen(Qt.PenStyle.NoPen)
        center = self.rect().center()
        qp.drawEllipse(center, HIGHLIGHT_RADIUS, HIGHLIGHT_RADIUS)


# ------------------------
# Phase 2 Window (16 rays)
# ------------------------
class Phase2Window(QWidget):
    def __init__(self, save_dir: Path):
        super().__init__()
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.setWindowTitle("Phase 2: Center <-> 16 rays (stop at margin)")
        self.showFullScreen()
        self.setStyleSheet("background: white;")

        screen = QApplication.primaryScreen()
        self.w = self.frameGeometry().width()
        self.h = self.frameGeometry().height()

        # px -> cm (use physical size)
        phys_mm = screen.physicalSize()
        if phys_mm.width() > 0 and phys_mm.height() > 0:
            phys_w_cm = phys_mm.width() / 10.0
            phys_h_cm = phys_mm.height() / 10.0
            px_to_cm_x = phys_w_cm / self.w
            px_to_cm_y = phys_h_cm / self.h
            self.px_to_cm = (px_to_cm_x + px_to_cm_y) / 2.0
        else:
            self.px_to_cm = 0.026  # fallback

        # corner april tags (optional)
        self.corner_labels = []
        s = 128
        for i in range(4):
            lab = QLabel(self)
            p = APRILTAG_DIR / f"apriltags_tag36h11_0-{i+1}.jpeg"
            if p.exists():
                pix = QPixmap(str(p)).scaled(s, s, Qt.AspectRatioMode.KeepAspectRatio,
                                             Qt.TransformationMode.SmoothTransformation)
                lab.setPixmap(pix)
            lab.setFixedSize(s, s)
            lab.setStyleSheet("background: transparent;")
            lab.raise_()
            self.corner_labels.append(lab)
        self.corner_labels[0].move(0, 0); self.corner_labels[0].show()
        self.corner_labels[1].move(self.w - s, 0); self.corner_labels[1].show()
        self.corner_labels[2].move(0, self.h - s); self.corner_labels[2].show()
        self.corner_labels[3].move(self.w - s, self.h - s); self.corner_labels[3].show()

        # moving dot start center
        self.center_x = self.w // 2
        self.center_y = self.h // 2
        self.mdot = MovingDotWidget(self.center_x, self.center_y, DOT_RADIUS, parent=self)

        # --------- 核心：生成 16 个射线目标点（落在“内框”边界上）---------
        self.margin = TARGET_MARGIN_PX
        self.targets = self._generate_ray_targets_16(self.margin, NUM_RAYS)

        # animation state
        self.sequence = list(range(len(self.targets)))  # 0..15
        self.seq_idx = 0
        self.phase = "idle"  # "to_target", "to_center", "idle"
        self.anim_start_ts = None
        self.anim_from = (self.center_x, self.center_y)
        self.anim_to = (self.center_x, self.center_y)
        self.anim_duration = PHASE2_MOVE_DURATION_MS
        self.anim_target_idx = -1

        # CSV
        self.phase2_csv = self.save_dir / "phase2_samples.csv"
        with self.phase2_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["timestamp_iso", "x_px", "y_px", "yaw_deg", "pitch_deg", "target_idx", "phase"])

        # sampling timer
        self.sample_timer = QTimer(self)
        self.sample_timer.setInterval(PHASE2_SAMPLE_INTERVAL_MS)
        self.sample_timer.timeout.connect(self._sample_and_step)

        QTimer.singleShot(800, self._start_next_movement)

    # 画出 16 条射线（你说的“再加 8 条线”）
    def paintEvent(self, ev):
        super().paintEvent(ev)
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)

        # inner rectangle
        qp.setPen(QColor(220, 220, 220))
        qp.drawRect(self.margin, self.margin, self.w - 2*self.margin, self.h - 2*self.margin)

        # rays
        qp.setPen(QColor(180, 180, 180))
        for (tx, ty) in self.targets:
            qp.drawLine(self.center_x, self.center_y, int(tx), int(ty))

        # target points
        qp.setPen(Qt.PenStyle.NoPen)
        qp.setBrush(QColor(0, 0, 0))
        for (tx, ty) in self.targets:
            qp.drawEllipse(int(tx) - 3, int(ty) - 3, 6, 6)

    def _generate_ray_targets_16(self, margin: int, n: int):
        """
        在内框 [margin, w-margin] x [margin, h-margin] 上，
        从中心发射 n 条射线，取每条射线与内框边界的交点。
        坐标系：x 向右正，y 向下正（屏幕坐标）。
        """
        cx, cy = self.center_x, self.center_y
        xmin, xmax = margin, self.w - margin
        ymin, ymax = margin, self.h - margin

        targets = []

        # 为了和你原来“左上开始绕一圈”的直觉更接近：从 -135° 开始，每步 360/n
        # 这里角度采用数学角度，但 y 轴向下，所以 dy = sin(theta)（而不是 -sin）
        start_deg = -135.0
        step = 360.0 / float(n)

        for k in range(n):
            deg = start_deg + k * step
            theta = math.radians(deg)
            dx = math.cos(theta)
            dy = math.sin(theta)

            # 避免 dx/dy 过小导致除零
            eps = 1e-9
            if abs(dx) < eps: dx = eps
            if abs(dy) < eps: dy = eps

            # 计算射线与四条边界的交点参数 t，取最小的正 t（最近的边界）
            t_candidates = []

            # 与 x = xmin / xmax
            if dx > 0:
                t = (xmax - cx) / dx
                y = cy + t * dy
                if ymin - 1e-6 <= y <= ymax + 1e-6:
                    t_candidates.append(t)
            else:
                t = (xmin - cx) / dx
                y = cy + t * dy
                if ymin - 1e-6 <= y <= ymax + 1e-6:
                    t_candidates.append(t)

            # 与 y = ymin / ymax
            if dy > 0:
                t = (ymax - cy) / dy
                x = cx + t * dx
                if xmin - 1e-6 <= x <= xmax + 1e-6:
                    t_candidates.append(t)
            else:
                t = (ymin - cy) / dy
                x = cx + t * dx
                if xmin - 1e-6 <= x <= xmax + 1e-6:
                    t_candidates.append(t)

            if not t_candidates:
                # 极端情况：兜底用中心（一般不会发生）
                targets.append((cx, cy))
            else:
                tmin = min([t for t in t_candidates if t > 0])
                tx = cx + tmin * dx
                ty = cy + tmin * dy
                targets.append((tx, ty))

        return targets

    def _start_next_movement(self):
        if self.seq_idx >= len(self.sequence):
            print("Phase 2 done.")
            self.close()
            return

        target_idx = self.sequence[self.seq_idx]
        target_xy = self.targets[target_idx]
        self._start_animation((self.center_x, self.center_y), target_xy, "to_target", target_idx)

    def _start_animation(self, from_xy, to_xy, phase_label, target_idx):
        self.anim_from = from_xy
        self.anim_to = to_xy
        self.phase = phase_label
        self.anim_start_ts = time.time()
        self.anim_target_idx = target_idx
        self.sample_timer.start()

    def _sample_and_step(self):
        now = time.time()
        elapsed_ms = (now - self.anim_start_ts) * 1000.0
        t = min(1.0, elapsed_ms / float(self.anim_duration))

        fx = self.anim_from[0] + (self.anim_to[0] - self.anim_from[0]) * t
        fy = self.anim_from[1] + (self.anim_to[1] - self.anim_from[1]) * t

        self.mdot.set_center(int(round(fx)), int(round(fy)))

        yaw, pitch = compute_yaw_pitch_from_pixel(fx, fy, self.w, self.h, self.px_to_cm)
        t_iso = datetime.now().isoformat(timespec="milliseconds")

        with self.phase2_csv.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([t_iso, int(round(fx)), int(round(fy)),
                        round(yaw, 4), round(pitch, 4),
                        self.anim_target_idx, self.phase])

        if t >= 1.0:
            self.sample_timer.stop()
            if self.phase == "to_target":
                QTimer.singleShot(200, self._go_back_to_center)
            elif self.phase == "to_center":
                self.seq_idx += 1
                QTimer.singleShot(300, self._start_next_movement)

    def _go_back_to_center(self):
        self._start_animation(self.anim_to, (self.center_x, self.center_y), "to_center", self.anim_target_idx)


# ------------------------
# Main
# ------------------------
def main():
    BASE_SAVE = Path.cwd() / "calibration_results"
    participant = input("Participant ID (press Enter for 'P0'): ").strip() or "P0"
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    session_dir = BASE_SAVE / participant / stamp
    session_dir.mkdir(parents=True, exist_ok=True)
    print("Saving to:", session_dir)

    app = QApplication(sys.argv)

    p2_dir = session_dir / "phase2"
    win2 = Phase2Window(p2_dir)
    win2.show()
    app.exec()

    print("All finished. Results stored in:", session_dir)
    print("Phase2 CSV:", str(p2_dir / "phase2_samples.csv"))


if __name__ == "__main__":
    main()

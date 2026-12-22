#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quadrant scan interface: divide the screen into 4 quadrants and run the
serpentine red square in a chosen quadrant only.

Quadrant numbering (left-to-right, top-to-bottom):

    +--------+--------+
    |   Q1   |   Q2   |
    +--------+--------+
    |   Q3   |   Q4   |
    +--------+--------+

Four corner AprilTags (tag36h11 ids 0-3) are drawn at the corners of the
FULL window (same as scan_interface.py) so surface tracking covers the whole
screen.  The scan path is confined to the selected quadrant.

CSV output has the same format as scan_interface.py plus a ``quadrant`` column.

Usage:
    python quadrant_scan_interface.py --quadrant 1 --user Alice
    python quadrant_scan_interface.py --quadrant 3 --user Alice --windowed --width 1600 --height 1000
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import QElapsedTimer, QRect, Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QKeyEvent, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QApplication, QWidget

APRILTAG_DIR = Path(__file__).resolve().parent.parent / "apriltags"
APRILTAG_CORNER_IDS = (0, 1, 2, 3)
_APRILTAG_PIXMAP_CACHE: dict[tuple[int, int], QPixmap] = {}


def _grayscale_np_to_pixmap(gray: "object") -> QPixmap:
    import numpy as np
    arr = np.ascontiguousarray(gray)
    if arr.ndim != 2:
        raise ValueError("expected 2D grayscale")
    h, w = arr.shape
    qimg = QImage(arr.data, w, h, w, QImage.Format.Format_Grayscale8)
    return QPixmap.fromImage(qimg.copy())


def _generate_apriltag36h11_pixmap(tag_id: int, out_size: int) -> QPixmap | None:
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None

    out_size = max(8, int(out_size))
    key = (tag_id, out_size)
    if key in _APRILTAG_PIXMAP_CACHE:
        return _APRILTAG_PIXMAP_CACHE[key]

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    border = max(4, int(round(out_size * 0.08)))
    inner = max(1, out_size - 2 * border)
    base = cv2.aruco.generateImageMarker(dictionary, int(tag_id), max(8, inner))
    scaled = cv2.resize(base, (inner, inner), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((out_size, out_size), 255, dtype=np.uint8)
    y0 = (out_size - inner) // 2
    x0 = (out_size - inner) // 2
    canvas[y0: y0 + inner, x0: x0 + inner] = scaled
    pix = _grayscale_np_to_pixmap(canvas)
    _APRILTAG_PIXMAP_CACHE[key] = pix
    return pix


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Quadrant scan interface: serpentine red square in one quadrant."
    )
    p.add_argument(
        "--quadrant", "-q",
        type=int,
        required=True,
        choices=[1, 2, 3, 4],
        help="Which quadrant to scan (1=TL, 2=TR, 3=BL, 4=BR).",
    )
    p.add_argument("--output-root", default="eye_tracking_interface/quadrant_records",
                    help="Root directory for CSV output.")
    p.add_argument("--user", default=None, help="User name.")
    p.add_argument("--square-size", type=int, default=60, help="Red square side length in px.")
    p.add_argument("--speed", type=float, default=300.0, help="Horizontal speed in px/s.")
    p.add_argument("--row-step", type=int, default=60,
                    help="Downward step between rows in px.")
    p.add_argument("--margin", type=int, default=10,
                    help="Inset from quadrant edges for scan path (px).")
    p.add_argument("--fps", type=float, default=60.0, help="Target update fps.")
    p.add_argument("--windowed", action="store_true", help="Window mode instead of fullscreen.")
    p.add_argument("--width", type=int, default=2560, help="Window width when --windowed.")
    p.add_argument("--height", type=int, default=1440, help="Window height when --windowed.")
    p.add_argument("--qt-native-pixels", action="store_true",
                    help="Set QT_SCALE_FACTOR=1 (HiDPI).")
    p.add_argument("--no-stay-on-top", action="store_true",
                    help="Disable always-on-top.")
    return p.parse_args()


def _bring_window_to_front(w: QWidget) -> None:
    w.raise_()
    w.activateWindow()
    st = w.windowState()
    w.setWindowState((st & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive)
    if sys.platform == "win32":
        try:
            import ctypes
            hwnd = int(w.winId())
            ctypes.windll.user32.ShowWindow(hwnd, 9)
            ctypes.windll.user32.BringWindowToTop(hwnd)
            ctypes.windll.user32.SetForegroundWindow(hwnd)
        except Exception:
            pass


def _output_root_path(output_root: str) -> Path:
    """Build an output root path without requiring it to already exist."""
    root = Path(output_root).expanduser()
    if root.is_absolute():
        return root
    shell_pwd = os.environ.get("PWD")
    if shell_pwd:
        return Path(shell_pwd).expanduser() / root
    return root


class QuadrantScanInterface(QWidget):
    def __init__(self, args: argparse.Namespace, user_name: str) -> None:
        super().__init__()
        self.args = args
        self.quadrant = int(args.quadrant)
        self.user_name = user_name
        self.setWindowTitle(f"Quadrant {self.quadrant} Scan Interface")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setAutoFillBackground(False)
        self.setCursor(Qt.CursorShape.BlankCursor)

        if not args.no_stay_on_top:
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.elapsed = QElapsedTimer()
        self.last_ns = 0
        self.frame_idx = 0
        self.done = False

        self.scan_left = 0.0
        self.scan_right = 0.0
        self.scan_top = 0.0
        self.scan_bottom = 0.0

        self.square_x = 0.0
        self.square_y = 0.0
        self.direction = 1
        self.phase = "horizontal"
        self.vertical_target_y = 0.0
        self.finish_when_reach_right = False

        self._corner_tag_pixmaps: list[QPixmap] = []
        self._corner_tag_xy: list[tuple[int, int]] = []

        start_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_root = _output_root_path(self.args.output_root)
        self.out_dir = output_root / self.user_name / start_stamp
        self.out_path = self.out_dir / "square_scan_frames.csv"
        self.rows_buffer: list[list] = []

        if args.windowed:
            self.resize(args.width, args.height)
            self.show()
        else:
            self.showFullScreen()

        QTimer.singleShot(0, lambda: _bring_window_to_front(self))
        QTimer.singleShot(250, lambda: _bring_window_to_front(self))

        self._log_geometry_once()
        self._reset_motion()
        self._layout_corner_tags()
        self.elapsed.start()
        self.last_ns = self.elapsed.nsecsElapsed()
        interval_ms = max(1, int(round(1000.0 / max(1.0, float(self.args.fps)))))
        self.timer.start(interval_ms)

    def _log_geometry_once(self) -> None:
        w, h = self.width(), self.height()
        q = self.quadrant
        ql, qt, qr, qb = self._quadrant_bounds(w, h)
        print(f"[INFO] Window: {w}x{h}  Quadrant {q}: "
              f"x=[{ql:.0f},{qr:.0f}] y=[{qt:.0f},{qb:.0f}]")

    def _quadrant_bounds(self, w: int, h: int) -> tuple[float, float, float, float]:
        """Return (left, top, right, bottom) pixel bounds for the selected quadrant."""
        hw = w / 2.0
        hh = h / 2.0
        q = self.quadrant
        if q == 1:
            return 0.0, 0.0, hw, hh
        elif q == 2:
            return hw, 0.0, float(w), hh
        elif q == 3:
            return 0.0, hh, hw, float(h)
        else:
            return hw, hh, float(w), float(h)

    def _reset_motion(self):
        w, h = self.width(), self.height()
        ql, qt, qr, qb = self._quadrant_bounds(w, h)
        m = float(self.args.margin)
        s = float(self.args.square_size)

        self.scan_left = ql + m
        self.scan_right = max(self.scan_left, qr - m - s)
        self.scan_top = qt + m
        self.scan_bottom = max(self.scan_top, qb - m - s)

        self.square_x = self.scan_left
        self.square_y = self.scan_top
        self.direction = 1
        self.phase = "horizontal"
        self.vertical_target_y = self.scan_top
        self.finish_when_reach_right = False
        self.frame_idx = 0

    def closeEvent(self, event):
        event.accept()

    def showEvent(self, event):
        super().showEvent(event)
        self._layout_corner_tags()

    def keyPressEvent(self, event: QKeyEvent):
        if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
            self.done = True
            self._finish(completed=False)
            return
        super().keyPressEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reset_motion()
        self._layout_corner_tags()

    def _layout_corner_tags(self) -> None:
        w, h = int(self.width()), int(self.height())
        if w < 1 or h < 1:
            self._corner_tag_pixmaps = []
            self._corner_tag_xy = []
            return
        tag_size = max(1, w // 6)
        positions = [
            (0, 0),
            (w - tag_size, 0),
            (0, h - tag_size),
            (w - tag_size, h - tag_size),
        ]
        pixmaps: list[QPixmap] = []
        for corner_i, (x_pos, y_pos) in enumerate(positions):
            idx = corner_i + 1
            image_path = APRILTAG_DIR / f"apriltags_tag36h11_0-{idx}.jpeg"
            pix: QPixmap | None = None
            if image_path.exists():
                loaded = QPixmap(str(image_path))
                if not loaded.isNull():
                    pix = loaded.scaled(tag_size, tag_size,
                                        Qt.AspectRatioMode.IgnoreAspectRatio,
                                        Qt.TransformationMode.SmoothTransformation)
            if pix is None or pix.isNull():
                pix = _generate_apriltag36h11_pixmap(APRILTAG_CORNER_IDS[corner_i], tag_size)
            if pix is None or pix.isNull():
                pix = QPixmap(tag_size, tag_size)
                pix.fill(QColor(255, 255, 255))
            pixmaps.append(pix)
        self._corner_tag_pixmaps = pixmaps
        self._corner_tag_xy = [(int(x), int(y)) for x, y in positions]

    def _tick(self):
        if self.done:
            self._finish(completed=False)
            return

        now_ns = self.elapsed.nsecsElapsed()
        dt = max(1e-6, (now_ns - self.last_ns) / 1e9)
        self.last_ns = now_ns

        speed = float(self.args.speed)
        step_down = float(self.args.row_step)

        if self.phase == "horizontal":
            self.square_x += self.direction * speed * dt
            hit_edge = False
            if self.direction > 0 and self.square_x >= self.scan_right:
                self.square_x = self.scan_right
                hit_edge = True
            elif self.direction < 0 and self.square_x <= self.scan_left:
                self.square_x = self.scan_left
                hit_edge = True

            if hit_edge:
                next_y = self.square_y + step_down
                self.vertical_target_y = min(next_y, self.scan_bottom)
                self.phase = "vertical"
                if next_y > self.scan_bottom:
                    self.finish_when_reach_right = True
        else:
            self.square_y += speed * dt
            if self.square_y >= self.vertical_target_y:
                self.square_y = self.vertical_target_y
                self.phase = "horizontal"
                if self.finish_when_reach_right:
                    if self.square_x >= self.scan_right:
                        self._write_frame()
                        self.done = True
                        self.update()
                        self._finish(completed=True)
                        return
                    self.direction = 1
                else:
                    self.direction *= -1

        if (self.finish_when_reach_right
                and self.phase == "horizontal"
                and self.square_x >= self.scan_right):
            self.square_x = self.scan_right
            self.square_y = self.scan_bottom
            self._write_frame()
            self.done = True
            self.update()
            self._finish(completed=True)
            return

        self._write_frame()
        self.update()

    def _write_frame(self):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        s = int(self.args.square_size)
        x1 = int(round(self.square_x))
        y1 = int(round(self.square_y))
        x2 = x1 + s
        y2 = y1 + s
        self.rows_buffer.append(
            [self.frame_idx, ts, x1, y1, x2, y2,
             int(self.width()), int(self.height()), self.quadrant]
        )
        self.frame_idx += 1

    def _finish(self, completed: bool):
        self.timer.stop()
        if completed:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with self.out_path.open("w", newline="", encoding="utf-8") as fp:
                writer = csv.writer(fp)
                writer.writerow([
                    "frame_idx", "timestamp",
                    "square_left", "square_top", "square_right", "square_bottom",
                    "window_width", "window_height", "quadrant",
                ])
                writer.writerows(self.rows_buffer)
            print(f"[OK] CSV saved: {self.out_path}")
            print(f"[INFO] quadrant={self.quadrant}  total frames: {self.frame_idx}")
        else:
            print("[INFO] Scan aborted. CSV not saved.")
        self.close()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0))

        w, h = self.width(), self.height()

        # Draw quadrant dividers
        p.setPen(QPen(QColor(40, 40, 40), 1, Qt.PenStyle.DashLine))
        p.drawLine(w // 2, 0, w // 2, h)
        p.drawLine(0, h // 2, w, h // 2)

        # Draw quadrant labels
        p.setPen(QColor(50, 50, 50))
        font = p.font()
        font.setPixelSize(max(12, min(w, h) // 30))
        p.setFont(font)
        hw, hh = w // 2, h // 2
        label_positions = [
            (1, QRect(0, 0, hw, hh)),
            (2, QRect(hw, 0, hw, hh)),
            (3, QRect(0, hh, hw, hh)),
            (4, QRect(hw, hh, hw, hh)),
        ]
        for qn, rect in label_positions:
            if qn != self.quadrant:
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, f"Q{qn}")

        # Draw scan boundary
        s = int(self.args.square_size)
        p.setPen(QPen(QColor(100, 100, 100), 1, Qt.PenStyle.DashLine))
        p.drawRect(QRect(
            int(self.scan_left), int(self.scan_top),
            int(max(1, self.scan_right - self.scan_left + s)),
            int(max(1, self.scan_bottom - self.scan_top + s)),
        ))

        # Draw red square
        x = int(round(self.square_x))
        y = int(round(self.square_y))
        p.fillRect(QRect(x, y, s, s), QColor(255, 0, 0))

        # AprilTags on top
        for pm, (tx, ty) in zip(self._corner_tag_pixmaps, self._corner_tag_xy):
            if pm is not None and not pm.isNull():
                p.drawPixmap(tx, ty, pm)

        p.end()


def main():
    args = _parse_args()
    if args.qt_native_pixels:
        import os
        os.environ["QT_SCALE_FACTOR"] = "1"
        os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "0")

    user_name = (args.user or "").strip()
    while not user_name:
        try:
            user_name = input("Input user name: ").strip()
        except EOFError:
            user_name = ""
        if not user_name:
            print("User name cannot be empty.")

    app = QApplication(sys.argv)
    _ = QuadrantScanInterface(args, user_name=user_name)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fullscreen scan interface for Aria VRS recording.

Features:
- A red square moving in serpentine rows:
  left->right, down, right->left, down, ... until bottom-right.
- Per-frame CSV output for square top-left and bottom-right coordinates.

Four large corner AprilTags (OpenCV **tag36h11**, ids **0–3**) are drawn at runtime via
`cv2.aruco.generateImageMarker` (no external JPEG files required). Optional files under
`<repo>/apriltags/apriltags_tag36h11_0-{1..4}.jpeg` override generated art if present.
Each tag’s side length is **one sixth of the window width** (`width // 6`), with a white quiet zone.
The scan path uses the full window minus a small margin so the square stays on-screen.

Coordinates:
- Origin is top-left of the interface window.
- +x to the right, +y downwards.

Window size vs monitor resolution:
- `window_width` / `window_height` in the CSV are Qt widget sizes (often "logical" pixels).
- On Windows with display scaling, logical size may differ from native (e.g. 1920x1200 native
  at 150% can report ~1280x800). Use the same width/height as in this CSV for downstream
  build_camera_screen_points / map_gaze_to_screen_per_frame.
- Use `--qt-native-pixels` to force Qt scale factor 1 (may make UI small on HiDPI) so sizes
  match native resolution more closely.

Focus / IDE on top:
- By default the window uses always-on-top so it stays above the IDE when you run from Cursor/VS Code.
- Use `--no-stay-on-top` to disable if you need other windows to cover it.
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

# Optional JPEG overrides (same filenames as calibration_for_aria_fixation_v2.py).
APRILTAG_DIR = Path(__file__).resolve().parent.parent / "apriltags"

# OpenCV tag36h11 ids for corners: TL, TR, BL, BR (matches dict ids 0..3).
APRILTAG_CORNER_IDS = (0, 1, 2, 3)

# Cache: (tag_id, size_px) -> QPixmap
_APRILTAG_PIXMAP_CACHE: dict[tuple[int, int], QPixmap] = {}


def _grayscale_np_to_pixmap(gray: "object") -> QPixmap:
    """uint8 HxW grayscale numpy array -> QPixmap."""
    import numpy as np

    arr = np.ascontiguousarray(gray)
    if arr.ndim != 2:
        raise ValueError("expected 2D grayscale")
    h, w = arr.shape
    qimg = QImage(arr.data, w, h, w, QImage.Format.Format_Grayscale8)
    return QPixmap.fromImage(qimg.copy())


def _generate_apriltag36h11_pixmap(tag_id: int, out_size: int) -> QPixmap | None:
    """Render tag36h11 marker with white border; returns None if OpenCV missing."""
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
    # Whole-marker pixel size for the inner pattern (OpenCV draws full tag).
    base = cv2.aruco.generateImageMarker(dictionary, int(tag_id), max(8, inner))
    scaled = cv2.resize(base, (inner, inner), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((out_size, out_size), 255, dtype=np.uint8)
    y0 = (out_size - inner) // 2
    x0 = (out_size - inner) // 2
    canvas[y0 : y0 + inner, x0 : x0 + inner] = scaled
    pix = _grayscale_np_to_pixmap(canvas)
    _APRILTAG_PIXMAP_CACHE[key] = pix
    return pix


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Aria scan interface: fullscreen serpentine red square + large corner AprilTags."
    )
    p.add_argument(
        "--output-root",
        default="eye_tracking_interface/records",
        help="Root directory for outputs. CSV will be saved under <output-root>/<user>/<timestamp>/",
    )
    p.add_argument("--user", default=None, help="User name. If omitted, prompt before start.")
    p.add_argument("--square-size", type=int, default=80, help="Red square side length in px.")
    p.add_argument("--speed", type=float, default=400.0, help="Horizontal speed in px/s.")
    p.add_argument(
        "--row-step",
        type=int,
        default=100,
        help="Downward step between horizontal passes in px.",
    )
    p.add_argument(
        "--margin",
        type=int,
        default=20,
        help="Inset from window edges for the scan path (px). Smaller = larger scan area.",
    )
    p.add_argument("--fps", type=float, default=60.0, help="Target update fps.")
    p.add_argument("--windowed", action="store_true", help="Run in window mode instead of fullscreen.")
    p.add_argument(
        "--width",
        type=int,
        default=2560,
        help="Window width when --windowed (default 2560 for common QHD).",
    )
    p.add_argument(
        "--height",
        type=int,
        default=1440,
        help="Window height when --windowed (default 1440 for common QHD).",
    )
    p.add_argument(
        "--qt-native-pixels",
        action="store_true",
        help="Set QT_SCALE_FACTOR=1 before starting Qt (HiDPI). May make UI tiny; width/height "
        "may match native resolution (e.g. 1920x1200) instead of scaled logical pixels.",
    )
    p.add_argument(
        "--no-stay-on-top",
        action="store_true",
        help="Do not use always-on-top (default is on so the stimulus stays above the IDE).",
    )
    return p.parse_args()


def _bring_window_to_front(w: QWidget) -> None:
    """Raise the window and ask the OS to focus it (helps when launched from IDE/terminal)."""
    w.raise_()
    w.activateWindow()
    st = w.windowState()
    w.setWindowState((st & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive)

    if sys.platform == "win32":
        try:
            import ctypes

            hwnd = int(w.winId())
            ctypes.windll.user32.ShowWindow(hwnd, 9)  # SW_RESTORE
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


class ScanInterface(QWidget):
    def __init__(self, args: argparse.Namespace, user_name: str) -> None:
        super().__init__()
        self.args = args
        self.user_name = user_name
        self.setWindowTitle("Aria Eye Tracking Scan Interface")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setAutoFillBackground(False)
        self.setCursor(Qt.CursorShape.BlankCursor)

        # Stay above IDE/terminal; Windows often blocks SetForegroundWindow without user click.
        if not args.no_stay_on_top:
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
            print("[INFO] Always-on-top enabled (use --no-stay-on-top to disable).")

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

        self.elapsed = QElapsedTimer()
        self.last_ns = 0

        self.frame_idx = 0
        self.done = False

        # Layout-driven bounds; computed in _reset_motion()
        self.scan_left = 0.0
        self.scan_right = 0.0
        self.scan_top = 0.0
        self.scan_bottom = 0.0

        # Motion state
        self.square_x = 0.0
        self.square_y = 0.0
        self.direction = 1  # 1: left->right, -1: right->left
        self.phase = "horizontal"  # "horizontal" or "vertical"
        self.vertical_target_y = 0.0
        self.finish_when_reach_right = False

        # Corner AprilTags drawn in paintEvent (on top of the red square).
        self._corner_tag_pixmaps: list[QPixmap] = []
        self._corner_tag_xy: list[tuple[int, int]] = []

        # Only write CSV when scan completes successfully.
        start_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_root = _output_root_path(self.args.output_root)
        self.out_dir = output_root / self.user_name / start_stamp
        self.out_path = self.out_dir / "square_scan_frames.csv"
        self.rows_buffer = []

        if args.windowed:
            self.resize(args.width, args.height)
            self.show()
        else:
            self.showFullScreen()

        # Pop to foreground after show (IDE/terminal launches often start in background).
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
        dpr = float(self.devicePixelRatio())
        lw, lh = int(self.width()), int(self.height())
        # Approximate physical pixels Qt uses for backing store (may differ slightly from OS).
        pw = int(round(lw * dpr))
        ph = int(round(lh * dpr))
        print(
            f"[INFO] Window logical size: {lw}x{lh} px, devicePixelRatio={dpr:.3f}, "
            f"approx backing-store pixels: {pw}x{ph}"
        )
        print(
            "[INFO] If this is ~half of your monitor resolution, Windows display scaling is likely "
            "200%%; CSV still uses logical coords—use the same for build_camera_screen_points "
            "or run with --qt-native-pixels for 1:1 scale."
        )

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
        """Build corner tag36h11 pixmaps; side length = window_width // 6. Drawn in paintEvent."""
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
                    pix = loaded.scaled(
                        tag_size,
                        tag_size,
                        Qt.AspectRatioMode.IgnoreAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
            if pix is None or pix.isNull():
                pix = _generate_apriltag36h11_pixmap(APRILTAG_CORNER_IDS[corner_i], tag_size)
            if pix is None or pix.isNull():
                pix = QPixmap(tag_size, tag_size)
                pix.fill(QColor(255, 255, 255))
                qp = QPainter(pix)
                qp.setPen(QPen(QColor(0, 0, 0), max(2, tag_size // 40)))
                m = max(2, tag_size // 16)
                qp.drawRect(m, m, tag_size - 2 * m, tag_size - 2 * m)
                qp.end()
            pixmaps.append(pix)
        self._corner_tag_pixmaps = pixmaps
        self._corner_tag_xy = [(int(x), int(y)) for x, y in positions]

    def _reset_motion(self):
        # Full window minus margin so the square stays fully visible (corner tags painted on top).
        m = float(self.args.margin)
        s = float(self.args.square_size)
        w = float(max(1, self.width()))
        h = float(max(1, self.height()))

        self.scan_left = m
        self.scan_right = max(self.scan_left, w - m - s)
        self.scan_top = m
        self.scan_bottom = max(self.scan_top, h - m - s)

        self.square_x = self.scan_left
        self.square_y = self.scan_top
        self.direction = 1
        self.phase = "horizontal"
        self.vertical_target_y = self.scan_top
        self.finish_when_reach_right = False
        self.frame_idx = 0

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
            # Uniform horizontal scan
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
                # If this is the last row transition, finish only after bottom-right is reached.
                if next_y > self.scan_bottom:
                    self.finish_when_reach_right = True
        else:
            # Uniform vertical transition between rows (no instant jump).
            self.square_y += speed * dt
            if self.square_y >= self.vertical_target_y:
                self.square_y = self.vertical_target_y
                self.phase = "horizontal"
                if self.finish_when_reach_right:
                    # At bottom row: if already at right edge -> end.
                    if self.square_x >= self.scan_right:
                        self._write_frame()
                        self.done = True
                        self.update()
                        self._finish(completed=True)
                        return
                    # Otherwise do one final horizontal pass to bottom-right.
                    self.direction = 1
                else:
                    # Regular row switch: reverse horizontal direction.
                    self.direction *= -1

            # During final bottom-row sweep, end at bottom-right.
        if self.finish_when_reach_right and self.phase == "horizontal" and self.square_x >= self.scan_right:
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
            [self.frame_idx, ts, x1, y1, x2, y2, int(self.width()), int(self.height())]
        )
        self.frame_idx += 1

    def _finish(self, completed: bool):
        self.timer.stop()
        if completed:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with self.out_path.open("w", newline="", encoding="utf-8") as fp:
                writer = csv.writer(fp)
                writer.writerow(
                    [
                        "frame_idx",
                        "timestamp",
                        "square_left",
                        "square_top",
                        "square_right",
                        "square_bottom",
                        "window_width",
                        "window_height",
                    ]
                )
                writer.writerows(self.rows_buffer)
            print(f"[OK] CSV saved: {self.out_path}")
            print(f"[INFO] total frames: {self.frame_idx}")
        else:
            print("[INFO] Scan aborted. CSV not saved.")
        self.close()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0))

        # Draw red moving square
        s = int(self.args.square_size)
        x = int(round(self.square_x))
        y = int(round(self.square_y))
        p.fillRect(QRect(x, y, s, s), QColor(255, 0, 0))

        # Optional thin scan-boundary (helps sanity-check coordinate frame)
        p.setPen(QPen(QColor(100, 100, 100), 1, Qt.PenStyle.DashLine))
        p.drawRect(
            QRect(
                int(self.scan_left),
                int(self.scan_top),
                int(max(1, self.scan_right - self.scan_left + s)),
                int(max(1, self.scan_bottom - self.scan_top + s)),
            )
        )
        # AprilTags last so they always appear on top of the moving red square.
        for pm, (tx, ty) in zip(self._corner_tag_pixmaps, self._corner_tag_xy):
            if pm is not None and not pm.isNull():
                p.drawPixmap(tx, ty, pm)
        p.end()


def main():
    args = _parse_args()
    if args.qt_native_pixels:
        import os

        os.environ["QT_SCALE_FACTOR"] = "1"
        # Avoid overrides from other tools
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
    _ = ScanInterface(args, user_name=user_name)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

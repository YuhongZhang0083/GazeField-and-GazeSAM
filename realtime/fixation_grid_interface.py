#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fixation Grid Interface -- degree-based eye tracking accuracy test.

Displays a 10x10 grid of fixation points on a black screen.  Each run
randomly selects N points (default 20) to light up sequentially, each for
a configurable duration (default 5 s).  Continuously samples at ~60 Hz
while each point is active, recording pixel coordinates and corresponding
yaw / pitch angles in degrees.

Physical parameters (defaults from calibration_for_aria_v3.py):
    Screen width  : 64.45 cm
    Screen height : 40.32 cm
    Viewing dist. : 45.0  cm

Yaw / pitch geometry (screen-centre origin):
    yaw   = atan2((x_px - cx) * px_to_cm, distance_cm)   [+ = right]
    pitch = atan2((cy - y_px) * px_to_cm, distance_cm)   [+ = up]

Output
------
  <output-root>/<username>/<timestamp>/fixation_targets.csv
  <output-root>/<username>/<timestamp>/session_info.json

Usage
-----
  python new_interface/fixation_grid_interface.py
  python new_interface/fixation_grid_interface.py --num-points 10 --point-duration-s 3
  python new_interface/fixation_grid_interface.py --seed 42 --user Alice


  python new_interface/fixation_grid_interface.py --num-points 20
  python new_interface/fixation_grid_interface.py --quadrants 2 --num-points 20
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import QElapsedTimer, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QApplication, QWidget

# ---------------------------------------------------------------------------
# Physical defaults (calibration_for_aria_v3.py)
# ---------------------------------------------------------------------------
SCREEN_W_CM = 64.45
SCREEN_H_CM = 40.32
ORIGIN_DISTANCE_CM = 45.0

# ---------------------------------------------------------------------------
# Grid & timing
# ---------------------------------------------------------------------------
GRID_ROWS = 10
GRID_COLS = 10
NUM_ACTIVE_POINTS = 20
POINT_DURATION_S = 5.0
SAMPLE_INTERVAL_MS = 16  # ~60 Hz
GRID_MARGIN_FRAC = 0.12  # fraction of screen kept as margin

# ---------------------------------------------------------------------------
# Visual
# ---------------------------------------------------------------------------
DOT_RADIUS_INACTIVE = 4
DOT_RADIUS_ACTIVE = 12
COUNTDOWN_SECS = 3

# ---------------------------------------------------------------------------
# AprilTags (reuse from project root apriltags/ folder)
# ---------------------------------------------------------------------------
APRILTAG_DIR = Path(__file__).resolve().parent.parent / "apriltags"
APRILTAG_CORNER_IDS = (0, 1, 2, 3)
_APRILTAG_PIXMAP_CACHE: dict[tuple[int, int], QPixmap] = {}


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def compute_yaw_pitch(
    x_px: float, y_px: float,
    w_px: int, h_px: int,
    px_to_cm: float, dist_cm: float,
) -> tuple[float, float]:
    cx = w_px / 2.0
    cy = h_px / 2.0
    x_cm = (x_px - cx) * px_to_cm
    y_cm = (cy - y_px) * px_to_cm
    yaw = math.degrees(math.atan2(x_cm, dist_cm))
    pitch = math.degrees(math.atan2(y_cm, dist_cm))
    return yaw, pitch


# ---------------------------------------------------------------------------
# AprilTag rendering (identical to scan_interface.py)
# ---------------------------------------------------------------------------
def _grayscale_np_to_pixmap(gray: "object") -> QPixmap:
    import numpy as np
    arr = np.ascontiguousarray(gray)
    h, w = arr.shape
    qimg = QImage(arr.data, w, h, w, QImage.Format.Format_Grayscale8)
    return QPixmap.fromImage(qimg.copy())


def _generate_apriltag_pixmap(tag_id: int, out_size: int) -> QPixmap | None:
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
    canvas[y0 : y0 + inner, x0 : x0 + inner] = scaled
    pix = _grayscale_np_to_pixmap(canvas)
    _APRILTAG_PIXMAP_CACHE[key] = pix
    return pix


# ---------------------------------------------------------------------------
# Bring window to front (Windows helper)
# ---------------------------------------------------------------------------
def _bring_to_front(w: QWidget) -> None:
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


# ===================================================================
# Main widget
# ===================================================================
class FixationGridInterface(QWidget):
    def __init__(self, args: argparse.Namespace, user_name: str) -> None:
        super().__init__()
        self.args = args
        self.user_name = user_name
        self.setWindowTitle("Fixation Grid Interface (Degree Error Test)")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setCursor(Qt.CursorShape.BlankCursor)

        if not args.no_stay_on_top:
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)

        # Physical params
        self.dist_cm = float(args.distance_cm)
        self.screen_w_cm = float(args.screen_w_cm)
        self.screen_h_cm = float(args.screen_h_cm)

        # Output paths
        start_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.out_dir = Path(args.output_root).resolve() / self.user_name / start_stamp
        self.csv_path = self.out_dir / "fixation_targets.csv"
        self.json_path = self.out_dir / "session_info.json"
        self.rows_buffer: list[list] = []

        # Grid data (populated in _setup_grid)
        self.grid_points: list[tuple[int, int, float, float, float, float]] = []
        self.px_to_cm = 1.0

        # Sequence state
        self.active_sequence: list[int] = []
        self.active_set: set[int] = set()
        self.completed_set: set[int] = set()
        self.current_seq_pos = -1  # index into active_sequence
        self.point_start_time = 0.0
        self.frame_idx = 0
        self.phase = "waiting"  # waiting | active | transition | done

        # Countdown
        self.countdown_val = COUNTDOWN_SECS

        # Corner tags
        self._corner_tag_pixmaps: list[QPixmap] = []
        self._corner_tag_xy: list[tuple[int, int]] = []

        # Timers
        self.elapsed = QElapsedTimer()

        self.sample_timer = QTimer(self)
        self.sample_timer.setInterval(SAMPLE_INTERVAL_MS)
        self.sample_timer.timeout.connect(self._on_sample_tick)

        self.countdown_timer = QTimer(self)
        self.countdown_timer.setInterval(1000)
        self.countdown_timer.timeout.connect(self._on_countdown_tick)

        # Show window
        if args.windowed:
            self.resize(args.width, args.height)
            self.show()
        else:
            self.showFullScreen()

        QTimer.singleShot(0, lambda: _bring_to_front(self))
        QTimer.singleShot(250, lambda: _bring_to_front(self))

        # Initialise grid & tags after geometry is known
        self._setup_grid()
        self._layout_corner_tags()

        # Start countdown
        self.elapsed.start()
        self.countdown_timer.start()

    # ---- grid setup -------------------------------------------------------
    def _setup_grid(self) -> None:
        w, h = self.width(), self.height()
        px_to_cm_x = self.screen_w_cm / w
        px_to_cm_y = self.screen_h_cm / h
        self.px_to_cm = (px_to_cm_x + px_to_cm_y) / 2.0

        mx = int(w * GRID_MARGIN_FRAC)
        my = int(h * GRID_MARGIN_FRAC)

        self.grid_points = []
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                x = mx + c * (w - 2 * mx) / max(1, GRID_COLS - 1)
                y = my + r * (h - 2 * my) / max(1, GRID_ROWS - 1)
                yaw, pitch = compute_yaw_pitch(x, y, w, h, self.px_to_cm, self.dist_cm)
                self.grid_points.append((r, c, x, y, yaw, pitch))

        half_r = GRID_ROWS // 2
        half_c = GRID_COLS // 2

        allowed_q = set()
        for ch in str(self.args.quadrants):
            if ch in "1234":
                allowed_q.add(int(ch))

        def _point_quadrant(idx: int) -> int:
            r, c = self.grid_points[idx][0], self.grid_points[idx][1]
            if r < half_r and c < half_c:
                return 1
            elif r < half_r:
                return 2
            elif c < half_c:
                return 3
            else:
                return 4

        candidates = [i for i in range(len(self.grid_points))
                      if _point_quadrant(i) in allowed_q]
        candidates.sort(key=lambda i: (_point_quadrant(i),
                                       self.grid_points[i][0],
                                       self.grid_points[i][1]))
        n = min(self.args.num_points, len(candidates))
        self.active_sequence = candidates[:n]
        self.active_set = set(self.active_sequence)
        q_names = {1: "top-left", 2: "top-right", 3: "bottom-left", 4: "bottom-right"}
        print(f"[INFO] Quadrants: {', '.join(q_names[q] for q in sorted(allowed_q))}")
        self.completed_set = set()

        yaws = [p[4] for p in self.grid_points]
        pitches = [p[5] for p in self.grid_points]
        print(f"[INFO] Grid: {GRID_ROWS}x{GRID_COLS} = {len(self.grid_points)} points")
        print(f"[INFO] Yaw range:   [{min(yaws):.1f}, {max(yaws):.1f}] deg")
        print(f"[INFO] Pitch range: [{min(pitches):.1f}, {max(pitches):.1f}] deg")
        print(f"[INFO] Will activate {n} points, each for {self.args.point_duration_s:.1f}s")
        print(f"[INFO] Window size: {w}x{h}, px_to_cm={self.px_to_cm:.5f}")

    # ---- AprilTag corners -------------------------------------------------
    def _layout_corner_tags(self) -> None:
        w, h = self.width(), self.height()
        if w < 1 or h < 1:
            return
        tag_size = max(1, w // 8)
        positions = [
            (0, 0), (w - tag_size, 0),
            (0, h - tag_size), (w - tag_size, h - tag_size),
        ]
        pixmaps: list[QPixmap] = []
        for i, (x, y) in enumerate(positions):
            idx = i + 1
            img_path = APRILTAG_DIR / f"apriltags_tag36h11_0-{idx}.jpeg"
            pix: QPixmap | None = None
            if img_path.exists():
                loaded = QPixmap(str(img_path))
                if not loaded.isNull():
                    pix = loaded.scaled(
                        tag_size, tag_size,
                        Qt.AspectRatioMode.IgnoreAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
            if pix is None or pix.isNull():
                pix = _generate_apriltag_pixmap(APRILTAG_CORNER_IDS[i], tag_size)
            if pix is None or pix.isNull():
                pix = QPixmap(tag_size, tag_size)
                pix.fill(QColor(255, 255, 255))
            pixmaps.append(pix)
        self._corner_tag_pixmaps = pixmaps
        self._corner_tag_xy = [(int(x), int(y)) for x, y in positions]

    # ---- countdown --------------------------------------------------------
    def _on_countdown_tick(self) -> None:
        self.countdown_val -= 1
        self.update()
        if self.countdown_val <= 0:
            self.countdown_timer.stop()
            self._activate_next_point()

    # ---- point activation -------------------------------------------------
    def _activate_next_point(self) -> None:
        # mark previous as completed
        if 0 <= self.current_seq_pos < len(self.active_sequence):
            self.completed_set.add(self.active_sequence[self.current_seq_pos])

        self.current_seq_pos += 1
        if self.current_seq_pos >= len(self.active_sequence):
            self.phase = "done"
            self.sample_timer.stop()
            self.update()
            self._finish(completed=True)
            return

        self.phase = "active"
        self.point_start_time = self.elapsed.nsecsElapsed() / 1e9
        self.sample_timer.start()
        self.update()

    def _on_sample_tick(self) -> None:
        if self.phase != "active":
            return
        now_s = self.elapsed.nsecsElapsed() / 1e9
        elapsed_s = now_s - self.point_start_time

        if elapsed_s >= self.args.point_duration_s:
            self.sample_timer.stop()
            self.phase = "transition"
            self.update()
            QTimer.singleShot(500, self._activate_next_point)
            return

        grid_idx = self.active_sequence[self.current_seq_pos]
        r, c, x, y, yaw, pitch = self.grid_points[grid_idx]
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        self.rows_buffer.append([
            self.frame_idx, ts,
            round(x, 2), round(y, 2),
            round(yaw, 4), round(pitch, 4),
            grid_idx, r, c,
            self.current_seq_pos + 1,
            self.width(), self.height(),
        ])
        self.frame_idx += 1
        self.update()

    # ---- finish & save ----------------------------------------------------
    def _finish(self, completed: bool) -> None:
        self.sample_timer.stop()
        self.countdown_timer.stop()
        if completed and self.rows_buffer:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with self.csv_path.open("w", newline="", encoding="utf-8") as fp:
                writer = csv.writer(fp)
                writer.writerow([
                    "frame_idx", "timestamp",
                    "target_x_px", "target_y_px",
                    "yaw_deg", "pitch_deg",
                    "grid_index", "grid_row", "grid_col",
                    "sequence_num",
                    "window_width", "window_height",
                ])
                writer.writerows(self.rows_buffer)
            print(f"[OK] CSV saved: {self.csv_path}")
            print(f"[INFO] Total samples: {self.frame_idx}")

            # Session info JSON
            session = {
                "user": self.user_name,
                "timestamp": datetime.now().isoformat(),
                "screen_w_cm": self.screen_w_cm,
                "screen_h_cm": self.screen_h_cm,
                "distance_cm": self.dist_cm,
                "window_w_px": self.width(),
                "window_h_px": self.height(),
                "px_to_cm": self.px_to_cm,
                "grid_rows": GRID_ROWS,
                "grid_cols": GRID_COLS,
                "num_active_points": len(self.active_sequence),
                "point_duration_s": self.args.point_duration_s,
                "seed": self.args.seed,
                "active_sequence_grid_indices": self.active_sequence,
                "grid_all_points": [
                    {"grid_index": i, "row": r, "col": c,
                     "x_px": round(x, 2), "y_px": round(y, 2),
                     "yaw_deg": round(yaw, 4), "pitch_deg": round(pitch, 4)}
                    for i, (r, c, x, y, yaw, pitch) in enumerate(self.grid_points)
                ],
            }
            self.json_path.write_text(
                json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"[OK] Session info: {self.json_path}")
        else:
            print("[INFO] Aborted. CSV not saved.")
        QTimer.singleShot(500, self.close)

    # ---- input ------------------------------------------------------------
    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
            self._finish(completed=False)
            return
        super().keyPressEvent(event)

    # ---- paint ------------------------------------------------------------
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(0, 0, 0))

        active_grid_idx = -1
        if self.phase == "active" and 0 <= self.current_seq_pos < len(self.active_sequence):
            active_grid_idx = self.active_sequence[self.current_seq_pos]

        # --- draw grid points ---
        for i, (r, c, x, y, yaw, pitch) in enumerate(self.grid_points):
            ix, iy = int(round(x)), int(round(y))
            if i == active_grid_idx:
                # Active: bright red with crosshair
                p.setBrush(QColor(255, 40, 40))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(ix - DOT_RADIUS_ACTIVE, iy - DOT_RADIUS_ACTIVE,
                              DOT_RADIUS_ACTIVE * 2, DOT_RADIUS_ACTIVE * 2)
                p.setPen(QPen(QColor(255, 255, 255), 2))
                ch = DOT_RADIUS_ACTIVE + 6
                p.drawLine(ix - ch, iy, ix + ch, iy)
                p.drawLine(ix, iy - ch, ix, iy + ch)
            else:
                p.setBrush(QColor(60, 60, 60))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(ix - DOT_RADIUS_INACTIVE, iy - DOT_RADIUS_INACTIVE,
                              DOT_RADIUS_INACTIVE * 2, DOT_RADIUS_INACTIVE * 2)

        # --- HUD: progress + timer ---
        if self.phase == "active" and active_grid_idx >= 0:
            elapsed_s = self.elapsed.nsecsElapsed() / 1e9 - self.point_start_time
            remaining = max(0, self.args.point_duration_s - elapsed_s)
            _, _, _, _, yaw, pitch = self.grid_points[active_grid_idx]
            info = (
                f"Point {self.current_seq_pos + 1}/{len(self.active_sequence)}  |  "
                f"yaw={yaw:+.1f} deg  pitch={pitch:+.1f} deg  |  {remaining:.1f}s"
            )
            p.setPen(QColor(180, 180, 180))
            p.setFont(QFont("Consolas", 13))
            p.drawText(12, self.height() - 16, info)

        # --- Countdown overlay ---
        if self.phase == "waiting" and self.countdown_val > 0:
            p.setPen(QColor(255, 255, 255))
            p.setFont(QFont("Arial", 64, QFont.Weight.Bold))
            text = str(self.countdown_val)
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(text)
            p.drawText(self.width() // 2 - tw // 2, self.height() // 2 + fm.ascent() // 2, text)

        # --- Done overlay ---
        if self.phase == "done":
            p.setPen(QColor(0, 255, 0))
            p.setFont(QFont("Arial", 48, QFont.Weight.Bold))
            text = "Done!"
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(text)
            p.drawText(self.width() // 2 - tw // 2, self.height() // 2 + fm.ascent() // 2, text)

        # --- Corner AprilTags (on top) ---
        for pm, (tx, ty) in zip(self._corner_tag_pixmaps, self._corner_tag_xy):
            if pm is not None and not pm.isNull():
                p.drawPixmap(tx, ty, pm)

        p.end()


# ===================================================================
# CLI
# ===================================================================
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fixation grid interface for degree-based eye tracking accuracy test.",
    )
    p.add_argument("--output-root", default="new_interface/records",
                   help="Root dir for outputs. CSV at <root>/<user>/<timestamp>/.")
    p.add_argument("--user", default=None, help="Username (prompted if omitted).")
    p.add_argument("--num-points", type=int, default=NUM_ACTIVE_POINTS,
                   help=f"Points to activate per run (default {NUM_ACTIVE_POINTS}).")
    p.add_argument("--point-duration-s", type=float, default=POINT_DURATION_S,
                   help=f"Seconds each point stays lit (default {POINT_DURATION_S}).")
    p.add_argument("--distance-cm", type=float, default=ORIGIN_DISTANCE_CM,
                   help=f"Head-to-screen distance in cm (default {ORIGIN_DISTANCE_CM}).")
    p.add_argument("--screen-w-cm", type=float, default=SCREEN_W_CM,
                   help=f"Physical screen width cm (default {SCREEN_W_CM}).")
    p.add_argument("--screen-h-cm", type=float, default=SCREEN_H_CM,
                   help=f"Physical screen height cm (default {SCREEN_H_CM}).")
    p.add_argument("--quadrants", type=str, default="1234",
                   help="Which quadrants to include, e.g. '1'=top-left, '2'=top-right, "
                        "'3'=bottom-left, '4'=bottom-right. Default '1234' (all). "
                        "Example: --quadrants 2 for top-right only.")
    p.add_argument("--seed", type=int, default=None,
                   help="Random seed for reproducible point selection.")
    p.add_argument("--windowed", action="store_true", help="Run windowed instead of fullscreen.")
    p.add_argument("--width", type=int, default=2560, help="Window width when --windowed.")
    p.add_argument("--height", type=int, default=1440, help="Window height when --windowed.")
    p.add_argument("--no-stay-on-top", action="store_true", help="Disable always-on-top.")
    p.add_argument("--qt-native-pixels", action="store_true",
                   help="Set QT_SCALE_FACTOR=1 for HiDPI (sizes match native res).")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    if args.qt_native_pixels:
        import os
        os.environ["QT_SCALE_FACTOR"] = "1"
        os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "0")

    if args.seed is not None:
        random.seed(args.seed)

    user_name = (args.user or "").strip()
    while not user_name:
        try:
            user_name = input("Input user name: ").strip()
        except EOFError:
            user_name = ""
        if not user_name:
            print("User name cannot be empty.")

    app = QApplication(sys.argv)
    _ = FixationGridInterface(args, user_name)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

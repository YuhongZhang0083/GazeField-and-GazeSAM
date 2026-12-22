#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-point calibration interface (desktop) for the GazeField revision.

Two modes, chosen in the start dialog or with --mode:

1. offset   One-point offset correction, the baseline R1 and R2 asked for.
            The participant keeps the head still and fixates ONE centre target
            for a few seconds. The logged interval gives one offset that can be
            applied to an existing mapping (GazeField or polynomial), e.g. after
            each H3 disturbance. An optional 3 x 3 validation grid follows.

2. calibme  CalibMe-style collection (Santini et al., CHI 2017). One ArUco
            marker (DICT_4X4_250, id 128, enlarged black border) sits at the
            screen centre. The participant fixates its centre and moves the
            head in a spiral, pressing SPACE to start and SPACE again when
            finished. Labels come later from detecting the marker in the Aria
            RGB video. An optional 3 x 3 validation grid follows.

Like calibration_for_aria_fixation_v2.py, this program only shows stimuli and
logs what was on screen and when. It does not talk to the glasses: record the
Aria streams separately and align by the Unix timestamps written here.

Files written to <output>/<participant>/<stamp>_<mode>/:
    session.json   settings, screen geometry, tag and marker layout, blocks
    targets.csv    one row per target (position in px, cm, yaw/pitch)
    samples.csv    ~60 Hz timeline while a recorded phase is running
    events.csv     one row per recorded interval (start, end, status)

Keys:  SPACE start / finish collection / next block     R restart the block
       ESC   quit (files are closed cleanly)

Examples:
    python single_point_calibration.py
    python single_point_calibration.py --mode offset --participant P01 --condition task1_rep1
    python single_point_calibration.py --mode calibme --participant P01 --no-validation
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import QPointF, QRect, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QInputDialog,
    QLineEdit,
    QWidget,
)

# ------------------------
# Defaults (same screen and distance as calibration_for_aria_fixation_v2.py)
# ------------------------
SCREEN_W_CM = 64.45
SCREEN_H_CM = 40.32
ORIGIN_DISTANCE_CM = 45.0

OFFSET_FIXATION_S = 3.0
GET_READY_MS = 1000
VALIDATION_FIXATION_S = 1.5
VALIDATION_GAP_MS = 300
GRID_YAW_DEG = 10.0
GRID_PITCH_DEG = 10.0
# Validation-grid layout. "screen" (default): the outer dots sit just inside the
# screen edges and corner tags, so the 3 x 3 grid spans the whole screen.
# "angle": dots at 0 and +-GRID_YAW_DEG / +-GRID_PITCH_DEG from the centre.
GRID_LAYOUT = "screen"
GRID_INSET_PX = 0  # distance of the outer dots from the screen edge; 0 = automatic
GRID_MIN_INSET_PX = 60
SAMPLE_INTERVAL_MS = 16

MARKER_SIZE_CM = 6.0
MARKER_BORDER_BITS = 2

# Corner AprilTags: same family, ids and layout as
# fastsam_real_time_inference/screen_dense_grid_apriltag_display.py.
# Same family, ids and corner order as that script, but half the size, so the
# tags take less of the screen and the validation grid can reach the corners.
TAG_SIZE_PX = 120
TAG_QUIET_PX = 16
TAG_MARGIN_PX = 20
TAG_IDS = (0, 1, 2, 3)  # top-left, top-right, bottom-right, bottom-left
CORNER_NAMES = ("TL", "TR", "BR", "BL")

TARGET_RADIUS_PX = 40  # calibration dot radius in px (originally 10)
TARGET_CENTER_RADIUS_PX = 8  # white centre point (originally 2)
INACTIVE_COLOR = QColor(0, 102, 204)
ACTIVE_COLOR = QColor(255, 0, 0)
TEXT_COLOR = QColor(60, 60, 60)
HINT_COLOR = QColor(150, 150, 150)

MODE_OFFSET = "offset"
MODE_CALIBME = "calibme"
MODE_TITLES = {
    MODE_OFFSET: "One-point offset correction",
    MODE_CALIBME: "CalibMe marker (head motion)",
}

# ------------------------
# Marker bit patterns (1 = white cell), copied from OpenCV's dictionaries and
# checked against cv2.aruco in test_single_point_calibration.py.
# ------------------------
ARUCO_DICTIONARY = "DICT_4X4_250"
ARUCO_ID = 128
ARUCO_4X4_250_ID128 = ("0000", "0100", "0011", "0011")

APRILTAG_FAMILY = "tag36h11"
APRILTAG_36H11 = {
    0: ("001000", "011010", "000101", "000110", "101110", "101011"),
    1: ("100100", "101101", "000110", "001111", "111010", "011011"),
    2: ("011100", "001000", "100100", "000001", "010010", "111011"),
    3: ("000110", "010011", "100101", "111001", "111000", "100111"),
}


def marker_cells(bit_rows: tuple[str, ...], border_bits: int) -> list[list[bool]]:
    """Full cell matrix including the black border. True = black."""
    n = len(bit_rows)
    side = n + 2 * border_bits
    cells = [[True] * side for _ in range(side)]
    for r, row in enumerate(bit_rows):
        for c, bit in enumerate(row):
            cells[r + border_bits][c + border_bits] = bit != "1"
    return cells


# ------------------------
# Settings
# ------------------------
@dataclass
class Settings:
    mode: str = MODE_OFFSET
    participant: str = "P0"
    condition: str = ""
    screen_w_cm: float = SCREEN_W_CM
    screen_h_cm: float = SCREEN_H_CM
    distance_cm: float = ORIGIN_DISTANCE_CM
    fixation_s: float = OFFSET_FIXATION_S
    get_ready_ms: int = GET_READY_MS
    validation: bool = True
    validation_s: float = VALIDATION_FIXATION_S
    validation_gap_ms: int = VALIDATION_GAP_MS
    grid_yaw_deg: float = GRID_YAW_DEG
    grid_pitch_deg: float = GRID_PITCH_DEG
    grid_layout: str = GRID_LAYOUT
    grid_inset_px: int = GRID_INSET_PX
    validation_order: str = "rows"
    seed: int | None = None
    marker_size_cm: float = MARKER_SIZE_CM
    marker_border_bits: int = MARKER_BORDER_BITS
    max_collect_s: float = 0.0
    corner_tags: bool = True
    tag_size_px: int = TAG_SIZE_PX
    tag_quiet_px: int = TAG_QUIET_PX
    tag_margin_px: int = TAG_MARGIN_PX
    screen_index: int = 0
    windowed: tuple[int, int] | None = None
    output_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "calibration_results")
    autorun: bool = False
    save_screens: bool = False


# ------------------------
# Geometry (same conventions as the existing interface: origin at the screen
# centre, x right, y up, yaw/pitch from the configured viewing distance)
# ------------------------
class ScreenLayout:
    def __init__(self, w_px: int, h_px: int, settings: Settings):
        self.w = int(w_px)
        self.h = int(h_px)
        self.cm_per_px_x = settings.screen_w_cm / float(self.w)
        self.cm_per_px_y = settings.screen_h_cm / float(self.h)
        self.distance_cm = settings.distance_cm

    def cm_to_px(self, x_cm: float, y_cm: float) -> tuple[float, float]:
        return (self.w / 2.0 + x_cm / self.cm_per_px_x, self.h / 2.0 - y_cm / self.cm_per_px_y)

    def px_to_cm(self, x_px: float, y_px: float) -> tuple[float, float]:
        return ((x_px - self.w / 2.0) * self.cm_per_px_x, (self.h / 2.0 - y_px) * self.cm_per_px_y)

    def yaw_pitch(self, x_cm: float, y_cm: float) -> tuple[float, float]:
        return (
            math.degrees(math.atan2(x_cm, self.distance_cm)),
            math.degrees(math.atan2(y_cm, self.distance_cm)),
        )

    def angle_to_cm(self, yaw_deg: float, pitch_deg: float) -> tuple[float, float]:
        return (
            self.distance_cm * math.tan(math.radians(yaw_deg)),
            self.distance_cm * math.tan(math.radians(pitch_deg)),
        )


def build_tag_layout(layout: ScreenLayout, s: Settings) -> list[dict]:
    """Corner tags placed like screen_dense_grid_apriltag_display.py."""
    cells = 8  # 6 data bits + 1-bit border on each side
    cell_px = max(1, s.tag_size_px // cells)
    size_px = cell_px * cells
    box = s.tag_size_px + 2 * s.tag_quiet_px
    anchors = [
        (s.tag_margin_px, s.tag_margin_px),
        (layout.w - s.tag_margin_px - box, s.tag_margin_px),
        (layout.w - s.tag_margin_px - box, layout.h - s.tag_margin_px - box),
        (s.tag_margin_px, layout.h - s.tag_margin_px - box),
    ]
    tags = []
    for idx, (bx, by) in enumerate(anchors):
        x0 = bx + (box - size_px) // 2
        y0 = by + (box - size_px) // 2
        tags.append(
            {
                "id": TAG_IDS[idx],
                "corner": CORNER_NAMES[idx],
                "cell_px": cell_px,
                "size_px": size_px,
                "x0_px": x0,
                "y0_px": y0,
                "box_px": [bx, by, bx + box, by + box],
                # Outer corners of the black square: TL, TR, BR, BL.
                "corners_px": [[x0, y0], [x0 + size_px, y0], [x0 + size_px, y0 + size_px], [x0, y0 + size_px]],
                "center_px": [x0 + size_px / 2.0, y0 + size_px / 2.0],
            }
        )
    return tags


def build_marker_layout(layout: ScreenLayout, s: Settings) -> dict:
    cells = 4 + 2 * s.marker_border_bits
    wanted_px = s.marker_size_cm / layout.cm_per_px_x
    cell_px = max(1, int(round(wanted_px / cells)))
    size_px = cell_px * cells
    x0 = int(round(layout.w / 2.0 - size_px / 2.0))
    y0 = int(round(layout.h / 2.0 - size_px / 2.0))
    return {
        "dictionary": ARUCO_DICTIONARY,
        "id": ARUCO_ID,
        "border_bits": s.marker_border_bits,
        "detector_note": "set cv2.aruco.DetectorParameters().markerBorderBits to border_bits",
        "cells_per_side": cells,
        "cell_px": cell_px,
        "size_px": size_px,
        "size_cm": size_px * layout.cm_per_px_x,
        "requested_size_cm": s.marker_size_cm,
        "x0_px": x0,
        "y0_px": y0,
        "corners_px": [[x0, y0], [x0 + size_px, y0], [x0 + size_px, y0 + size_px], [x0, y0 + size_px]],
        "center_px": [x0 + size_px / 2.0, y0 + size_px / 2.0],
    }


def grid_inset_px(s: Settings) -> int:
    """Distance of the outer validation dots from the screen edge, in px."""
    if s.grid_inset_px > 0:
        return int(s.grid_inset_px)
    inset = GRID_MIN_INSET_PX
    if s.corner_tags:
        # Just clear of the corner tag (margin + quiet zone + tag + quiet zone)
        # plus the overlap padding used in check_layout and a small gap.
        tag_extent = s.tag_margin_px + s.tag_size_px + 2 * s.tag_quiet_px
        inset = max(inset, tag_extent + TARGET_RADIUS_PX + 30)
    return inset


def grid_positions_px(layout: ScreenLayout, s: Settings) -> list[tuple[int, int, float, float]]:
    """(row, col, x_px, y_px) for the 3 x 3 grid, row 1 at the top, col 1 at the left."""
    out = []
    if s.grid_layout == "angle":
        for row, pitch_deg in enumerate((s.grid_pitch_deg, 0.0, -s.grid_pitch_deg), start=1):
            for col, yaw_deg in enumerate((-s.grid_yaw_deg, 0.0, s.grid_yaw_deg), start=1):
                x_px, y_px = layout.cm_to_px(*layout.angle_to_cm(yaw_deg, pitch_deg))
                out.append((row, col, x_px, y_px))
        return out
    inset = grid_inset_px(s)
    xs = (float(inset), layout.w / 2.0, float(layout.w - inset))
    ys = (float(inset), layout.h / 2.0, float(layout.h - inset))
    for row, y_px in enumerate(ys, start=1):
        for col, x_px in enumerate(xs, start=1):
            out.append((row, col, x_px, y_px))
    return out


def build_targets(layout: ScreenLayout, s: Settings, marker: dict) -> list[dict]:
    """Target 0 is the centre target (dot or marker); 1..9 the validation grid."""
    targets = []
    if s.mode == MODE_CALIBME:
        cx, cy = marker["center_px"]
        x_cm, y_cm = layout.px_to_cm(cx, cy)
        kind, label, planned = "marker", "MARKER", int(s.max_collect_s * 1000)
    else:
        x_cm, y_cm = 0.0, 0.0
        cx, cy = layout.cm_to_px(x_cm, y_cm)
        kind, label, planned = "offset_center", "CENTER", int(round(s.fixation_s * 1000))
    yaw, pitch = layout.yaw_pitch(x_cm, y_cm)
    targets.append(
        {
            "target_idx": 0, "kind": kind, "label": label, "row": 0, "col": 0,
            "x_px": cx, "y_px": cy, "x_cm": x_cm, "y_cm": y_cm,
            "yaw_deg": yaw, "pitch_deg": pitch, "planned_duration_ms": planned,
        }
    )
    if s.validation:
        idx = 1
        for row, col, x_px, y_px in grid_positions_px(layout, s):
            x_cm, y_cm = layout.px_to_cm(x_px, y_px)
            yaw_deg, pitch_deg = layout.yaw_pitch(x_cm, y_cm)
            targets.append(
                {
                    "target_idx": idx, "kind": "validation", "label": f"R{row}C{col}",
                    "row": row, "col": col,
                    "x_px": x_px, "y_px": y_px, "x_cm": x_cm, "y_cm": y_cm,
                    "yaw_deg": yaw_deg, "pitch_deg": pitch_deg,
                    "planned_duration_ms": int(round(s.validation_s * 1000)),
                }
            )
            idx += 1
    return targets


def check_layout(layout: ScreenLayout, s: Settings, tags: list[dict], marker: dict, targets: list[dict]) -> None:
    """Stop before the session starts if anything would be off screen or overlap."""
    pad = TARGET_RADIUS_PX + 10
    for t in targets:
        if t["kind"] == "marker":
            continue
        if not (pad <= t["x_px"] <= layout.w - pad and pad <= t["y_px"] <= layout.h - pad):
            raise ValueError(
                f"Target {t['label']} is off screen at {t['yaw_deg']:.1f}, {t['pitch_deg']:.1f} deg. "
                "Increase --grid-inset-px (or, with --grid-layout angle, reduce --grid-yaw-deg / "
                "--grid-pitch-deg), or check the screen size and distance."
            )
        if s.corner_tags:
            for tag in tags:
                bx0, by0, bx1, by1 = tag["box_px"]
                if bx0 - pad <= t["x_px"] <= bx1 + pad and by0 - pad <= t["y_px"] <= by1 + pad:
                    raise ValueError(
                        f"Target {t['label']} overlaps the {tag['corner']} corner tag. "
                        "Increase --grid-inset-px or reduce --tag-size-px."
                    )
    if s.mode == MODE_CALIBME:
        quiet = marker["cell_px"]
        x0, y0, size = marker["x0_px"], marker["y0_px"], marker["size_px"]
        if x0 - quiet < 0 or y0 - quiet < 0 or x0 + size + quiet > layout.w or y0 + size + quiet > layout.h:
            raise ValueError("The marker does not fit on the screen. Reduce --marker-size-cm.")
        if s.corner_tags:
            for tag in tags:
                bx0, by0, bx1, by1 = tag["box_px"]
                if not (x0 + size + quiet < bx0 or x0 - quiet > bx1 or y0 + size + quiet < by0 or y0 - quiet > by1):
                    raise ValueError("The marker overlaps a corner tag. Reduce --marker-size-cm or --tag-size-px.")


# ------------------------
# Start dialog
# ------------------------
class StartDialog(QDialog):
    def __init__(self, s: Settings):
        super().__init__()
        self.setWindowTitle("Single-point calibration")
        form = QFormLayout(self)

        self.participant = QLineEdit(s.participant)
        self.mode = QComboBox()
        for key in (MODE_OFFSET, MODE_CALIBME):
            self.mode.addItem(MODE_TITLES[key], key)
        self.mode.setCurrentIndex(0 if s.mode == MODE_OFFSET else 1)
        self.condition = QLineEdit(s.condition)
        self.condition.setPlaceholderText("e.g. baseline, task1_rep1")

        self.distance = self._spin(s.distance_cm, 10, 300, " cm")
        self.screen_w = self._spin(s.screen_w_cm, 5, 500, " cm")
        self.screen_h = self._spin(s.screen_h_cm, 5, 500, " cm")
        self.fixation = self._spin(s.fixation_s, 0.5, 30, " s")
        self.marker_size = self._spin(s.marker_size_cm, 1, 40, " cm")
        self.validation = QCheckBox("Run the 3 x 3 validation grid afterwards")
        self.validation.setChecked(s.validation)
        self.corner_tags = QCheckBox("Show AprilTags in the four corners")
        self.corner_tags.setChecked(s.corner_tags)

        form.addRow("Participant ID", self.participant)
        form.addRow("Mode", self.mode)
        form.addRow("Condition label", self.condition)
        form.addRow("Viewing distance", self.distance)
        form.addRow("Screen width", self.screen_w)
        form.addRow("Screen height", self.screen_h)
        form.addRow("Centre fixation (offset mode)", self.fixation)
        form.addRow("Marker size (CalibMe mode)", self.marker_size)
        form.addRow(self.validation)
        form.addRow(self.corner_tags)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    @staticmethod
    def _spin(value: float, lo: float, hi: float, suffix: str) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setRange(lo, hi)
        box.setDecimals(2)
        box.setSuffix(suffix)
        box.setValue(value)
        return box

    def apply_to(self, s: Settings) -> None:
        s.participant = self.participant.text().strip() or "P0"
        s.mode = self.mode.currentData()
        s.condition = self.condition.text().strip()
        s.distance_cm = self.distance.value()
        s.screen_w_cm = self.screen_w.value()
        s.screen_h_cm = self.screen_h.value()
        s.fixation_s = self.fixation.value()
        s.marker_size_cm = self.marker_size.value()
        s.validation = self.validation.isChecked()
        s.corner_tags = self.corner_tags.isChecked()


# ------------------------
# Main window
# ------------------------
class CalibrationWindow(QWidget):
    """One full-screen window. Everything is drawn in paintEvent from `state`."""

    def __init__(self, settings: Settings, session_dir: Path):
        super().__init__()
        self.s = settings
        self.session_dir = Path(session_dir)

        screens = QApplication.screens()
        if not screens:
            raise RuntimeError("No screen available.")
        screen = screens[min(max(self.s.screen_index, 0), len(screens) - 1)]
        geo = screen.geometry()
        if self.s.windowed:
            self.w, self.h = self.s.windowed
            self.setFixedSize(self.w, self.h)
        else:
            self.w, self.h = geo.width(), geo.height()
            self.setGeometry(geo)
        self.device_pixel_ratio = float(screen.devicePixelRatio())
        self.setWindowTitle(f"Single-point calibration: {MODE_TITLES[self.s.mode]}")
        self.setStyleSheet("background: white;")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.layout_ = ScreenLayout(self.w, self.h, self.s)
        self.tags = build_tag_layout(self.layout_, self.s)
        self.marker = build_marker_layout(self.layout_, self.s)
        self.targets = build_targets(self.layout_, self.s, self.marker)
        check_layout(self.layout_, self.s, self.tags, self.marker, self.targets)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.marker_matrix = marker_cells(ARUCO_4X4_250_ID128, self.s.marker_border_bits)
        self.tag_matrices = {tid: marker_cells(APRILTAG_36H11[tid], 1) for tid in TAG_IDS}

        # State.
        self.state = "instructions"
        self.block = 0
        self.condition = self.s.condition
        self.active_target = -1
        self.validation_queue: list[int] = []
        self.epoch = 0  # bumped on every restart so stale timers do nothing
        self.phase = ""
        self.phase_start_perf = 0.0
        self.phase_start_unix = 0.0
        self.phase_start_iso = ""
        self.phase_planned_ms = 0
        self.blocks: list[dict] = []
        self.rng = random.Random(self.s.seed)
        self.started_iso = datetime.now().isoformat(timespec="milliseconds")
        self.finished = False

        self._open_logs()
        self._write_session_json()

        self.sample_timer = QTimer(self)
        self.sample_timer.setInterval(SAMPLE_INTERVAL_MS)
        self.sample_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.sample_timer.timeout.connect(self._on_sample_tick)

        if self.s.windowed:
            self.show()
        else:
            self.showFullScreen()
        if self.s.autorun:
            QTimer.singleShot(300, self._start_block)

    # ---- logging -------------------------------------------------------
    def _open_logs(self) -> None:
        with (self.session_dir / "targets.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["target_idx", "kind", "label", "row", "col", "x_px", "y_px", "x_cm", "y_cm",
                 "yaw_deg", "pitch_deg", "planned_duration_ms"]
            )
            for t in self.targets:
                writer.writerow(
                    [t["target_idx"], t["kind"], t["label"], t["row"], t["col"],
                     round(t["x_px"], 2), round(t["y_px"], 2), round(t["x_cm"], 4), round(t["y_cm"], 4),
                     round(t["yaw_deg"], 4), round(t["pitch_deg"], 4), t["planned_duration_ms"]]
                )
        self.samples_file = (self.session_dir / "samples.csv").open("w", newline="", encoding="utf-8")
        self.samples = csv.writer(self.samples_file)
        self.samples.writerow(
            ["timestamp_iso", "timestamp_unix", "block", "condition", "phase", "target_idx", "target_label",
             "x_px", "y_px", "x_cm", "y_cm", "yaw_deg", "pitch_deg", "elapsed_ms", "planned_duration_ms"]
        )
        self.events_file = (self.session_dir / "events.csv").open("w", newline="", encoding="utf-8")
        self.events = csv.writer(self.events_file)
        self.events.writerow(
            ["block", "condition", "phase", "target_idx", "target_label", "x_px", "y_px", "yaw_deg", "pitch_deg",
             "start_iso", "start_unix", "end_iso", "end_unix", "duration_ms", "status"]
        )
        self.samples_file.flush()
        self.events_file.flush()

    def _write_session_json(self) -> None:
        settings = asdict(self.s)
        settings["output_dir"] = str(self.s.output_dir)
        doc = {
            "program": "single_point_calibration.py",
            "mode": self.s.mode,
            "mode_title": MODE_TITLES[self.s.mode],
            "participant": self.s.participant,
            "started_iso": self.started_iso,
            "finished_iso": datetime.now().isoformat(timespec="milliseconds") if self.finished else None,
            "settings": settings,
            "screen": {
                "width_px": self.w, "height_px": self.h,
                "device_pixel_ratio": self.device_pixel_ratio,
                "width_cm": self.s.screen_w_cm, "height_cm": self.s.screen_h_cm,
                "cm_per_px_x": self.layout_.cm_per_px_x, "cm_per_px_y": self.layout_.cm_per_px_y,
                "viewing_distance_cm": self.s.distance_cm,
                "coordinates": "pixels from the top-left of the window; cm from the screen centre, x right, y up",
            },
            "corner_tags": {
                "shown": self.s.corner_tags, "family": APRILTAG_FAMILY,
                "order": "top-left, top-right, bottom-right, bottom-left", "tags": self.tags,
            },
            "marker": self.marker if self.s.mode == MODE_CALIBME else None,
            "targets": self.targets,
            "blocks": self.blocks,
            "clock": "timestamp_unix is time.time() on this computer",
            "software": {
                "python": platform.python_version(), "platform": platform.platform(),
            },
        }
        with (self.session_dir / "session.json").open("w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)

    def _target_row(self, t: dict) -> list:
        return [t["target_idx"], t["label"], round(t["x_px"], 2), round(t["y_px"], 2)]

    def _write_sample(self, elapsed_ms: float) -> None:
        t = self.targets[self.active_target]
        now = time.time()
        self.samples.writerow(
            [datetime.fromtimestamp(now).isoformat(timespec="milliseconds"), f"{now:.6f}",
             self.block, self.condition, self.phase, *self._target_row(t),
             round(t["x_cm"], 4), round(t["y_cm"], 4), round(t["yaw_deg"], 4), round(t["pitch_deg"], 4),
             round(elapsed_ms, 2), self.phase_planned_ms]
        )

    # ---- phases --------------------------------------------------------
    def _begin_phase(self, phase: str, target_idx: int, planned_ms: int) -> None:
        self.phase = phase
        self.active_target = target_idx
        self.phase_planned_ms = int(planned_ms)
        self.phase_start_perf = time.perf_counter()
        self.phase_start_unix = time.time()
        self.phase_start_iso = datetime.fromtimestamp(self.phase_start_unix).isoformat(timespec="milliseconds")
        self._write_sample(0.0)
        self.sample_timer.start()
        self.update()
        if self.s.save_screens and self.block == 1:
            QTimer.singleShot(120, lambda name=f"screen_{phase}_{target_idx}.png": self._save_screen(name))

    def _end_phase(self, status: str) -> None:
        if not self.phase:
            return
        self.sample_timer.stop()
        t = self.targets[self.active_target]
        end_unix = time.time()
        duration_ms = (time.perf_counter() - self.phase_start_perf) * 1000.0
        self.events.writerow(
            [self.block, self.condition, self.phase, *self._target_row(t),
             round(t["yaw_deg"], 4), round(t["pitch_deg"], 4),
             self.phase_start_iso, f"{self.phase_start_unix:.6f}",
             datetime.fromtimestamp(end_unix).isoformat(timespec="milliseconds"), f"{end_unix:.6f}",
             round(duration_ms, 2), status]
        )
        self.samples_file.flush()
        self.events_file.flush()
        self.phase = ""

    def _on_sample_tick(self) -> None:
        if not self.phase:
            return
        elapsed_ms = (time.perf_counter() - self.phase_start_perf) * 1000.0
        timed = self.phase_planned_ms > 0
        self._write_sample(elapsed_ms)
        if timed and elapsed_ms >= self.phase_planned_ms:
            self._phase_finished()

    def _later(self, ms: int, fn) -> None:
        """Run fn after ms unless the block was restarted or closed meanwhile."""
        epoch = self.epoch
        QTimer.singleShot(int(ms), lambda: fn() if epoch == self.epoch and not self.finished else None)

    # ---- block flow ----------------------------------------------------
    def _start_block(self) -> None:
        self.epoch += 1
        self.block += 1
        self.blocks.append(
            {"block": self.block, "condition": self.condition,
             "start_iso": datetime.now().isoformat(timespec="milliseconds"), "end_iso": None, "status": "running"}
        )
        self.state = "get_ready"
        self.active_target = 0
        self.update()
        self._later(self.s.get_ready_ms, self._start_main_phase)

    def _start_main_phase(self) -> None:
        if self.s.mode == MODE_CALIBME:
            self.state = "collecting"
            self._begin_phase("marker_collection", 0, int(self.s.max_collect_s * 1000))
            if self.s.autorun and self.s.max_collect_s <= 0:
                self._later(1500, self._phase_finished)
        else:
            self.state = "fixation"
            self._begin_phase("offset_fixation", 0, int(round(self.s.fixation_s * 1000)))

    def _phase_finished(self) -> None:
        finished = self.phase
        self._end_phase("completed")
        self.active_target = -1
        self.update()
        if finished in ("offset_fixation", "marker_collection"):
            if self.s.validation:
                order = [t["target_idx"] for t in self.targets if t["kind"] == "validation"]
                if self.s.validation_order == "random":
                    self.rng.shuffle(order)
                self.validation_queue = order
                self.state = "validation"
                self._later(max(self.s.validation_gap_ms, 800), self._next_validation_target)
            else:
                self._finish_block()
        else:
            self._later(self.s.validation_gap_ms, self._next_validation_target)

    def _next_validation_target(self) -> None:
        if not self.validation_queue:
            self._finish_block()
            return
        idx = self.validation_queue.pop(0)
        self._begin_phase("validation_fixation", idx, self.targets[idx]["planned_duration_ms"])

    def _finish_block(self) -> None:
        self.blocks[-1]["end_iso"] = datetime.now().isoformat(timespec="milliseconds")
        self.blocks[-1]["status"] = "completed"
        self._write_session_json()
        self.state = "done"
        self.update()
        if self.s.autorun:
            QTimer.singleShot(300, self.close)

    def _restart_block(self) -> None:
        """R: drop the running block and go back to the instructions."""
        self.epoch += 1
        self._end_phase("aborted")
        if self.blocks and self.blocks[-1]["status"] == "running":
            self.blocks[-1]["end_iso"] = datetime.now().isoformat(timespec="milliseconds")
            self.blocks[-1]["status"] = "aborted"
            self._write_session_json()
        self.validation_queue = []
        self.active_target = -1
        self.state = "instructions"
        self.update()

    def _ask_next_condition(self) -> bool:
        if self.s.autorun:
            return True
        text, ok = QInputDialog.getText(
            self, "Next block", "Condition label for the next block:", QLineEdit.EchoMode.Normal, self.condition
        )
        if ok:
            self.condition = text.strip()
        self.activateWindow()
        self.setFocus()
        return bool(ok)

    # ---- input ---------------------------------------------------------
    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.close()
        elif key == Qt.Key.Key_Space:
            if self.state == "instructions":
                self._start_block()
            elif self.state == "collecting" and self.phase == "marker_collection":
                self._phase_finished()
            elif self.state == "done":
                if self._ask_next_condition():
                    self.state = "instructions"
                    self.update()
        elif key == Qt.Key.Key_R and self.state not in ("instructions", "done"):
            self._restart_block()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        if not self.finished:
            self.epoch += 1
            self._end_phase("aborted")
            if self.blocks and self.blocks[-1]["status"] == "running":
                self.blocks[-1]["end_iso"] = datetime.now().isoformat(timespec="milliseconds")
                self.blocks[-1]["status"] = "aborted"
            self.finished = True
            self._write_session_json()
            self.samples_file.close()
            self.events_file.close()
        super().closeEvent(event)

    def _save_screen(self, name: str) -> None:
        self.grab().save(str(self.session_dir / name))

    # ---- drawing -------------------------------------------------------
    @staticmethod
    def _draw_cells(qp: QPainter, x0: int, y0: int, cell_px: int, cells: list[list[bool]]) -> None:
        """Integer rectangles without antialiasing, so cell edges stay crisp."""
        side = len(cells) * cell_px
        qp.fillRect(QRect(x0, y0, side, side), QColor(0, 0, 0))
        white = QColor(255, 255, 255)
        for r, row in enumerate(cells):
            for c, black in enumerate(row):
                if not black:
                    qp.fillRect(QRect(x0 + c * cell_px, y0 + r * cell_px, cell_px, cell_px), white)

    def _draw_target(self, qp: QPainter, t: dict, active: bool) -> None:
        center = QPointF(t["x_px"], t["y_px"])
        qp.setPen(Qt.PenStyle.NoPen)
        qp.setBrush(ACTIVE_COLOR if active else INACTIVE_COLOR)
        qp.drawEllipse(center, TARGET_RADIUS_PX, TARGET_RADIUS_PX)
        qp.setBrush(QColor(255, 255, 255))
        qp.drawEllipse(center, TARGET_CENTER_RADIUS_PX, TARGET_CENTER_RADIUS_PX)

    def _draw_text(self, qp: QPainter, lines: list[str], top_fraction: float, color: QColor, size: int) -> None:
        font = QFont()
        font.setPointSize(size)
        qp.setFont(font)
        qp.setPen(QPen(color))
        rect = QRectF(self.w * 0.15, self.h * top_fraction, self.w * 0.70, self.h * (1.0 - top_fraction) - 20)
        qp.drawText(rect, int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap),
                    "\n".join(lines))

    def paintEvent(self, event) -> None:
        qp = QPainter(self)
        qp.fillRect(self.rect(), QColor(255, 255, 255))

        qp.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        if self.s.corner_tags:
            for tag in self.tags:
                self._draw_cells(qp, tag["x0_px"], tag["y0_px"], tag["cell_px"], self.tag_matrices[tag["id"]])

        in_validation = self.state == "validation"
        show_center = self.state in ("instructions", "get_ready", "fixation", "collecting")
        if self.s.mode == MODE_CALIBME and show_center:
            self._draw_cells(qp, self.marker["x0_px"], self.marker["y0_px"], self.marker["cell_px"], self.marker_matrix)

        qp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self.s.mode == MODE_OFFSET and show_center:
            self._draw_target(qp, self.targets[0], active=self.phase == "offset_fixation")
        if in_validation:
            for t in self.targets:
                if t["kind"] == "validation":
                    active = self.phase == "validation_fixation" and t["target_idx"] == self.active_target
                    self._draw_target(qp, t, active)

        if self.state == "instructions":
            self._draw_text(qp, self._instruction_lines(), 0.62, TEXT_COLOR, 20)
        elif self.state == "get_ready":
            self._draw_text(qp, ["Get ready"], 0.90, HINT_COLOR, 14)
        elif self.state == "collecting":
            self._draw_text(qp, ["Recording. Press SPACE when you have finished."], 0.93, HINT_COLOR, 12)
        elif self.state == "done":
            label = f" ({self.condition})" if self.condition else ""
            self._draw_text(
                qp,
                [f"Block {self.block}{label} finished.", "", "SPACE: next block        ESC: finish"],
                0.42, TEXT_COLOR, 22,
            )
        qp.end()

    def _instruction_lines(self) -> list[str]:
        label = f"Next block: {self.block + 1}" + (f" ({self.condition})" if self.condition else "")
        if self.s.mode == MODE_CALIBME:
            lines = [
                "Marker calibration",
                "Look at the centre of the marker and keep looking at it.",
                "Slowly move your head in a widening spiral.",
                "Press SPACE to start, and SPACE again when you have finished.",
            ]
        else:
            lines = [
                "One-point calibration",
                "Keep your head still and look at the centre of the dot.",
                f"It turns red while recording ({self.s.fixation_s:g} s).",
            ]
            if self.s.validation:
                lines.append("Then look at each dot when it turns red.")
            lines.append("Press SPACE to start.")
        if self.s.mode == MODE_CALIBME and self.s.validation:
            lines.insert(3, "Afterwards, look at each dot when it turns red.")
        return lines + ["", label]


# ------------------------
# Command line
# ------------------------
def parse_size(text: str) -> tuple[int, int]:
    try:
        w, h = text.lower().split("x")
        return int(w), int(h)
    except Exception as exc:
        raise argparse.ArgumentTypeError("use WIDTHxHEIGHT, e.g. 1920x1200") from exc


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=[MODE_OFFSET, MODE_CALIBME], help="Skip the mode choice in the start dialog.")
    p.add_argument("--participant", help="Participant ID.")
    p.add_argument("--condition", default="", help="Free label for the first block, e.g. task1_rep1.")
    p.add_argument("--no-dialog", action="store_true", help="Do not show the start dialog.")
    p.add_argument("--screen-width-cm", type=float, default=SCREEN_W_CM)
    p.add_argument("--screen-height-cm", type=float, default=SCREEN_H_CM)
    p.add_argument("--distance-cm", type=float, default=ORIGIN_DISTANCE_CM, help="Viewing distance.")
    p.add_argument("--fixation-seconds", type=float, default=OFFSET_FIXATION_S,
                   help="Recorded centre fixation in offset mode.")
    p.add_argument("--get-ready-ms", type=int, default=GET_READY_MS)
    p.add_argument("--no-validation", action="store_true", help="Skip the 3 x 3 validation grid.")
    p.add_argument("--validation-seconds", type=float, default=VALIDATION_FIXATION_S)
    p.add_argument("--validation-gap-ms", type=int, default=VALIDATION_GAP_MS)
    p.add_argument("--grid-layout", choices=["screen", "angle"], default=GRID_LAYOUT,
                   help="screen: the 3 x 3 grid spans the whole screen (default); "
                        "angle: dots at 0 and +-yaw/pitch degrees from the centre.")
    p.add_argument("--grid-inset-px", type=int, default=GRID_INSET_PX,
                   help="screen layout: distance of the outer dots from the screen edge in px "
                        "(0 = just inside the corner tags).")
    p.add_argument("--grid-yaw-deg", type=float, default=GRID_YAW_DEG, help="angle layout: grid half-width.")
    p.add_argument("--grid-pitch-deg", type=float, default=GRID_PITCH_DEG, help="angle layout: grid half-height.")
    p.add_argument("--validation-order", choices=["rows", "random"], default="rows")
    p.add_argument("--seed", type=int, default=None, help="Seed for --validation-order random.")
    p.add_argument("--marker-size-cm", type=float, default=MARKER_SIZE_CM,
                   help="Outer size of the black marker square in CalibMe mode.")
    p.add_argument("--marker-border-bits", type=int, default=MARKER_BORDER_BITS,
                   help="Black border width in cells (OpenCV default is 1; CalibMe enlarged it).")
    p.add_argument("--max-collect-seconds", type=float, default=0.0,
                   help="Stop the marker collection automatically after this long (0 = participant decides).")
    p.add_argument("--no-corner-tags", action="store_true", help="Hide the corner AprilTags.")
    p.add_argument("--tag-size-px", type=int, default=TAG_SIZE_PX)
    p.add_argument("--tag-quiet-px", type=int, default=TAG_QUIET_PX)
    p.add_argument("--tag-margin-px", type=int, default=TAG_MARGIN_PX)
    p.add_argument("--screen", type=int, default=0, help="Screen index for multi-monitor setups.")
    p.add_argument("--windowed", type=parse_size, default=None, help="Fixed window WIDTHxHEIGHT instead of full screen.")
    p.add_argument("--output-dir", type=Path, default=None, help="Default: calibration_results next to this file.")
    p.add_argument("--save-screens", action="store_true", help="Save a screenshot of each phase of the first block.")
    p.add_argument("--autorun", action="store_true", help="Run one block without key presses (for testing).")
    return p


def settings_from_args(args: argparse.Namespace) -> Settings:
    s = Settings()
    s.mode = args.mode or MODE_OFFSET
    s.participant = args.participant or "P0"
    s.condition = args.condition
    s.screen_w_cm = args.screen_width_cm
    s.screen_h_cm = args.screen_height_cm
    s.distance_cm = args.distance_cm
    s.fixation_s = args.fixation_seconds
    s.get_ready_ms = args.get_ready_ms
    s.validation = not args.no_validation
    s.validation_s = args.validation_seconds
    s.validation_gap_ms = args.validation_gap_ms
    s.grid_yaw_deg = args.grid_yaw_deg
    s.grid_pitch_deg = args.grid_pitch_deg
    s.grid_layout = args.grid_layout
    s.grid_inset_px = max(0, args.grid_inset_px)
    s.validation_order = args.validation_order
    s.seed = args.seed
    s.marker_size_cm = args.marker_size_cm
    s.marker_border_bits = max(1, args.marker_border_bits)
    s.max_collect_s = max(0.0, args.max_collect_seconds)
    s.corner_tags = not args.no_corner_tags
    s.tag_size_px = args.tag_size_px
    s.tag_quiet_px = args.tag_quiet_px
    s.tag_margin_px = args.tag_margin_px
    s.screen_index = args.screen
    s.windowed = args.windowed
    if args.output_dir is not None:
        s.output_dir = args.output_dir
    s.autorun = args.autorun
    s.save_screens = args.save_screens
    return s


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    settings = settings_from_args(args)
    app = QApplication(sys.argv[:1])

    skip_dialog = args.no_dialog or args.autorun or (args.mode and args.participant)
    if not skip_dialog:
        dialog = StartDialog(settings)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return 0
        dialog.apply_to(settings)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    session_dir = Path(settings.output_dir) / settings.participant / f"{stamp}_{settings.mode}"
    try:
        window = CalibrationWindow(settings, session_dir)
    except ValueError as exc:
        print(f"Cannot start: {exc}", file=sys.stderr)
        return 2
    print("Saving to:", session_dir)
    window.raise_()
    window.activateWindow()
    app.exec()

    done = sum(1 for b in window.blocks if b["status"] == "completed")
    print(f"Finished: {done} completed block(s). Results stored in: {session_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Checks for single_point_calibration.py. Needs opencv-contrib-python (cv2.aruco).

    QT_QPA_PLATFORM=offscreen python test_single_point_calibration.py

1. The embedded marker bit patterns equal OpenCV's dictionaries.
2. Both modes run one block without key presses and write consistent logs.
3. OpenCV finds ArUco 4X4_250 #128 and the four AprilTags in the rendered
   screen, at the positions written to session.json, also after the screen is
   shrunk, tilted and blurred roughly as a head-worn camera would see it.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

import single_point_calibration as spc


def dictionary_bits(name: str, marker_id: int, n: int) -> tuple[str, ...]:
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
    img = cv2.aruco.generateImageMarker(dictionary, marker_id, n + 2, borderBits=1)
    inner = img[1:-1, 1:-1] > 127
    return tuple("".join("1" if v else "0" for v in row) for row in inner)


def test_bit_patterns() -> None:
    assert dictionary_bits("DICT_4X4_250", 128, 4) == spc.ARUCO_4X4_250_ID128
    for tag_id, rows in spc.APRILTAG_36H11.items():
        assert dictionary_bits("DICT_APRILTAG_36h11", tag_id, 6) == rows, tag_id
    cells = spc.marker_cells(spc.ARUCO_4X4_250_ID128, 2)
    assert len(cells) == 8 and all(cells[0]) and all(row[0] and row[1] and row[-1] for row in cells)
    print("ok  bit patterns match OpenCV")


def run_block(app: QApplication, mode: str, out: Path, extra: list[str] | None = None) -> Path:
    args = spc.build_arg_parser().parse_args(
        ["--mode", mode, "--participant", "TEST", "--condition", "unit", "--autorun",
         "--windowed", "1920x1200", "--output-dir", str(out), "--save-screens",
         "--fixation-seconds", "0.5", "--validation-seconds", "0.25", "--get-ready-ms", "200"]
        + (extra or [])
    )
    settings = spc.settings_from_args(args)
    session_dir = out / "TEST" / mode
    window = spc.CalibrationWindow(settings, session_dir)
    app.exec()
    assert window.finished
    return session_dir


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_logs(session_dir: Path, mode: str) -> dict:
    doc = json.loads((session_dir / "session.json").read_text())
    targets = read_csv(session_dir / "targets.csv")
    events = read_csv(session_dir / "events.csv")
    samples = read_csv(session_dir / "samples.csv")
    assert doc["mode"] == mode and doc["blocks"][0]["status"] == "completed"
    assert len(targets) == 10 and len(events) == 10
    assert all(e["status"] == "completed" for e in events)
    first = "marker_collection" if mode == spc.MODE_CALIBME else "offset_fixation"
    assert events[0]["phase"] == first and events[0]["target_idx"] == "0"
    assert [e["target_label"] for e in events[1:]] == [f"R{r}C{c}" for r in (1, 2, 3) for c in (1, 2, 3)]
    for e in events:
        inside = [s for s in samples if s["phase"] == e["phase"] and s["target_idx"] == e["target_idx"]]
        assert len(inside) >= 5
        times = [float(s["timestamp_unix"]) for s in inside]
        assert times == sorted(times)
        assert float(e["start_unix"]) - 0.01 <= times[0] and times[-1] <= float(e["end_unix"]) + 0.01
    # Default "screen" layout: the grid spans the screen, outer dots just inside the corner tags.
    by_label = {t["label"]: t for t in targets}
    settings = spc.Settings(**{k: v for k, v in doc["settings"].items() if k in spc.Settings.__dataclass_fields__})
    inset = spc.grid_inset_px(settings)
    tag_extent = settings.tag_margin_px + settings.tag_size_px + 2 * settings.tag_quiet_px
    assert tag_extent < inset < 300, inset
    for label, (x, y) in {"R1C1": (inset, inset), "R1C3": (1920 - inset, inset), "R2C2": (960, 600),
                          "R3C1": (inset, 1200 - inset), "R3C3": (1920 - inset, 1200 - inset)}.items():
        assert abs(float(by_label[label]["x_px"]) - x) < 1e-6 and abs(float(by_label[label]["y_px"]) - y) < 1e-6, label
    for t in targets[1:]:
        d = float(doc["settings"]["distance_cm"])
        assert abs(math.degrees(math.atan2(float(t["x_cm"]), d)) - float(t["yaw_deg"])) < 1e-3
        assert abs(math.degrees(math.atan2(float(t["y_cm"]), d)) - float(t["pitch_deg"])) < 1e-3
    assert float(by_label["R1C1"]["yaw_deg"]) < 0 < float(by_label["R1C1"]["pitch_deg"])
    print(f"ok  {mode}: logs consistent ({len(samples)} samples, {len(events)} intervals)")
    return doc


def detect(image_bgr: np.ndarray, dictionary_name: str, border_bits: int):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    params = cv2.aruco.DetectorParameters()
    params.markerBorderBits = border_bits
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), corners)}


def check_detection(session_dir: Path, doc: dict) -> None:
    image = cv2.imread(str(session_dir / "screen_marker_collection_0.png"))
    assert image is not None and image.shape[:2] == (1200, 1920)

    found = detect(image, "DICT_4X4_250", doc["marker"]["border_bits"])
    assert list(found) == [128], found
    expected = np.array(doc["marker"]["corners_px"], dtype=float)
    assert np.abs(found[128] - expected).max() <= 1.5, (found[128], expected)
    assert np.abs(found[128].mean(axis=0) - np.array(doc["marker"]["center_px"])).max() <= 1.0

    tags = detect(image, "DICT_APRILTAG_36h11", 1)
    assert sorted(tags) == [0, 1, 2, 3], sorted(tags)
    for tag in doc["corner_tags"]["tags"]:
        assert np.abs(tags[tag["id"]] - np.array(tag["corners_px"], dtype=float)).max() <= 1.5

    # Roughly what a head-worn camera sees: small, tilted, slightly blurred.
    h, w = image.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[60, 40], [600, 10], [640, 380], [30, 330]])
    warped = cv2.warpPerspective(image, cv2.getPerspectiveTransform(src, dst), (700, 420), borderValue=(90, 90, 90))
    warped = cv2.GaussianBlur(warped, (3, 3), 0.8)
    small = detect(warped, "DICT_4X4_250", doc["marker"]["border_bits"])
    assert 128 in small
    centre = cv2.perspectiveTransform(np.float32([[doc["marker"]["center_px"]]]), cv2.getPerspectiveTransform(src, dst))[0, 0]
    assert np.abs(small[128].mean(axis=0) - centre).max() <= 1.5
    assert sorted(detect(warped, "DICT_APRILTAG_36h11", 1)) == [0, 1, 2, 3]
    print("ok  marker #128 and the four AprilTags are detected at the logged positions")


def check_angle_layout() -> None:
    """--grid-layout angle keeps the old grid at 0 and +-10 deg."""
    args = spc.build_arg_parser().parse_args(["--mode", "offset", "--grid-layout", "angle"])
    s = spc.settings_from_args(args)
    layout = spc.ScreenLayout(1920, 1200, s)
    targets = spc.build_targets(layout, s, spc.build_marker_layout(layout, s))
    by_label = {t["label"]: t for t in targets}
    assert abs(by_label["R1C1"]["yaw_deg"] + 10) < 1e-6 and abs(by_label["R1C1"]["pitch_deg"] - 10) < 1e-6
    assert abs(by_label["R2C2"]["x_px"] - 960) < 1e-6 and abs(by_label["R2C2"]["y_px"] - 600) < 1e-6
    print("ok  --grid-layout angle gives the +-10 deg grid")


def check_layout_guard(app: QApplication, out: Path) -> None:
    for name, extra in (("angle", ["--grid-layout", "angle", "--grid-yaw-deg", "40"]),
                        ("inset", ["--grid-inset-px", "5"]),
                        ("tags", ["--grid-inset-px", "100"])):
        args = spc.build_arg_parser().parse_args(
            ["--mode", "offset", "--participant", "TEST", "--autorun", "--windowed", "800x600",
             "--output-dir", str(out)] + extra
        )
        try:
            spc.CalibrationWindow(spc.settings_from_args(args), out / f"guard_{name}")
        except ValueError as exc:
            assert "off screen" in str(exc) or "overlaps" in str(exc)
            assert not (out / f"guard_{name}").exists()
            continue
        raise AssertionError(f"layout guard did not trigger ({name})")
    print("ok  layouts that do not fit are refused before anything is written")


def check_restart(app: QApplication, out: Path) -> None:
    """R during the fixation aborts the block; SPACE then runs a clean one."""
    args = spc.build_arg_parser().parse_args(
        ["--mode", "offset", "--participant", "TEST", "--no-dialog", "--windowed", "1920x1200",
         "--output-dir", str(out), "--no-validation", "--fixation-seconds", "0.6", "--get-ready-ms", "100"]
    )
    window = spc.CalibrationWindow(spc.settings_from_args(args), out / "restart")
    QTimer.singleShot(100, window._start_block)
    QTimer.singleShot(450, window._restart_block)
    QTimer.singleShot(600, window._start_block)
    QTimer.singleShot(1800, window.close)
    app.exec()
    events = read_csv(out / "restart" / "events.csv")
    doc = json.loads((out / "restart" / "session.json").read_text())
    assert [e["status"] for e in events] == ["aborted", "completed"], events
    assert [b["status"] for b in doc["blocks"]] == ["aborted", "completed"]
    assert [e["block"] for e in events] == ["1", "2"]
    print("ok  restart marks the first block aborted and the second completed")


def main() -> int:
    app = QApplication(sys.argv[:1])
    test_bit_patterns()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        check_logs(run_block(app, spc.MODE_OFFSET, out), spc.MODE_OFFSET)
        calib_dir = run_block(app, spc.MODE_CALIBME, out)
        check_detection(calib_dir, check_logs(calib_dir, spc.MODE_CALIBME))
        check_angle_layout()
        check_layout_guard(app, out)
        check_restart(app, out)
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

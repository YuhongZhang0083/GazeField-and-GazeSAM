#!/usr/bin/env python3
# Real-time ET debug: OpenCV edge-based pupil centers + gaze lookup from saved adaptive-convolution grids.

import argparse
import csv
import json
import os
import sys
import time
import threading
import traceback

import cv2
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEBUG_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug.log")


'''
python real_time_et_cv_edge_grid_lookup.py --interface usb --profile profile5

'''


def _dbg_log(run_id: str, hypothesis_id: str, location: str, message: str, data: dict):
    try:
        payload = {
            "id": f"log_{int(time.time() * 1000)}_{os.getpid()}",
            "timestamp": int(time.time() * 1000),
            "runId": run_id,
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data,
        }
        with open(DEBUG_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", "projectaria_eyetracking"))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

import aria.sdk as aria

try:
    from common import update_iptables
except ImportError:
    update_iptables = None


def _draw_cross(img_bgr, cx, cy, size=14, thickness=2, color=(0, 0, 255)):
    x = int(round(cx))
    y = int(round(cy))
    cv2.line(img_bgr, (x - size, y), (x + size, y), color, thickness)
    cv2.line(img_bgr, (x, y - size), (x, y + size), color, thickness)


class EdgePupilTracker:
    def __init__(
        self,
        min_pupil_area: float = 80.0,
        max_pupil_area: float = 12000.0,
        canny_low: int = 35,
        canny_high: int = 110,
        roi_top_ratio: float = 0.72,
        dark_percentile: float = 15.0,
        track_radius_px: float = 120.0,
        smooth_alpha: float = 0.65,
        hold_frames: int = 0,
        max_jump_px: float = 40.0,
        min_edge_density: float = 2.0,
        rescue_score_thresh: float = 120.0,
        fallback_delta: int = 18,
        primary_output_score_thresh: float = 450.0,
        allow_fallback_output: bool = False,
        left_x_min_ratio: float = 0.24,
        left_x_max_ratio: float = 0.76,
        right_x_min_ratio: float = 0.24,
        right_x_max_ratio: float = 0.76,
        y_min_ratio: float = 0.10,
        y_max_ratio: float = 0.66,
    ):
        self.min_pupil_area = float(min_pupil_area)
        self.max_pupil_area = float(max_pupil_area)
        self.canny_low = int(canny_low)
        self.canny_high = int(canny_high)
        self.roi_top_ratio = float(np.clip(roi_top_ratio, 0.35, 1.0))
        self.dark_percentile = float(np.clip(dark_percentile, 2.0, 40.0))
        self.track_radius_px = float(max(track_radius_px, 10.0))
        self.smooth_alpha = float(np.clip(smooth_alpha, 0.1, 1.0))
        self.hold_frames = int(max(0, hold_frames))
        self.max_jump_px = float(max(max_jump_px, 5.0))
        self.min_edge_density = float(max(min_edge_density, 0.0))
        self.rescue_score_thresh = float(rescue_score_thresh)
        self.fallback_delta = int(max(5, fallback_delta))
        self.primary_output_score_thresh = float(primary_output_score_thresh)
        self.allow_fallback_output = bool(allow_fallback_output)
        self.left_x_min_ratio = float(left_x_min_ratio)
        self.left_x_max_ratio = float(left_x_max_ratio)
        self.right_x_min_ratio = float(right_x_min_ratio)
        self.right_x_max_ratio = float(right_x_max_ratio)
        self.y_min_ratio = float(y_min_ratio)
        self.y_max_ratio = float(y_max_ratio)
        self._state = {
            "left": {"cx": None, "cy": None, "vx": 0.0, "vy": 0.0, "missed": 0, "source": "none", "area": None},
            "right": {"cx": None, "cy": None, "vx": 0.0, "vy": 0.0, "missed": 0, "source": "none", "area": None},
        }
        self._frame_seq = 0
        self._dbg_run_id = "run_init"

    def _passes_output_gate(self, det: dict | None, det_source: str, side: str) -> bool:
        if det is None:
            return False

        score = float(det.get("score", -1e9))
        accepted = True
        reason = "primary_ok"
        if det_source == "fallback" and not self.allow_fallback_output:
            accepted = False
            reason = "fallback_blocked"
        elif det_source != "primary":
            accepted = False
            reason = f"source_{det_source}_blocked"
        elif score < self.primary_output_score_thresh:
            accepted = False
            reason = "primary_score_too_low"

        _dbg_log(
            self._dbg_run_id,
            "H10",
            "real_time_et_cv_edge_grid_lookup.py:_passes_output_gate",
            "Output gate decision",
            {
                "side": side,
                "det_source": str(det_source),
                "score": float(score),
                "primary_output_score_thresh": float(self.primary_output_score_thresh),
                "allow_fallback_output": bool(self.allow_fallback_output),
                "accepted": bool(accepted),
                "reason": str(reason),
            },
        )
        return accepted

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

    def _detect_one_roi(self, roi_gray: np.ndarray, side: str, last_xy=None):
        h, w = roi_gray.shape[:2]
        blur = cv2.GaussianBlur(roi_gray, (7, 7), 0)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(blur)
        h_use = max(10, int(round(h * self.roi_top_ratio)))
        sub = clahe[:h_use, :]

        # Dark pupil candidate mask: fuse Otsu and percentile adaptively.
        _, th_otsu = cv2.threshold(sub, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        p_thr = float(np.percentile(sub, self.dark_percentile))
        th_pct = (sub <= p_thr).astype(np.uint8) * 255
        fg_otsu = float(np.mean(th_otsu > 0))
        fg_pct = float(np.mean(th_pct > 0))
        # If either mask is too dense, use AND to prevent merged oversized blobs.
        if max(fg_otsu, fg_pct) > 0.45:
            th = cv2.bitwise_and(th_otsu, th_pct)
            th_mode = "and"
        else:
            th = cv2.bitwise_or(th_otsu, th_pct)
            th_mode = "or"
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        # Edge map for robust contour quality scoring.
        edges = cv2.Canny(sub, self.canny_low, self.canny_high)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        best = None
        best_contour = None
        best_ellipse = None
        best_score = -1e18
        kept = 0
        rej = {
            "area": 0,
            "len": 0,
            "box": 0,
            "axis": 0,
            "circ": 0,
            "edge": 0,
            "track": 0,
        }
        rej_box_dir = {"x_low": 0, "x_high": 0, "y_low": 0, "y_high": 0}
        rej_box_max_area = -1.0
        rej_box_max_cx = None
        rej_box_max_cy = None
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < self.min_pupil_area or area > self.max_pupil_area:
                rej["area"] += 1
                continue
            if len(c) < 5:
                rej["len"] += 1
                continue
            (cx, cy), (ma, mi), _ = cv2.fitEllipse(c)
            bx0, by0, bx1, by1 = self._expected_box(side, w, h_use)
            if not (bx0 <= cx <= bx1 and by0 <= cy <= by1):
                rej["box"] += 1
                if cx < bx0:
                    rej_box_dir["x_low"] += 1
                if cx > bx1:
                    rej_box_dir["x_high"] += 1
                if cy < by0:
                    rej_box_dir["y_low"] += 1
                if cy > by1:
                    rej_box_dir["y_high"] += 1
                if area > rej_box_max_area:
                    rej_box_max_area = area
                    rej_box_max_cx = float(cx)
                    rej_box_max_cy = float(cy)
                continue
            major = max(float(ma), float(mi))
            minor = min(float(ma), float(mi))
            if major <= 1e-6:
                rej["axis"] += 1
                continue
            axis_ratio = minor / major
            if axis_ratio < 0.08:
                rej["axis"] += 1
                continue
            peri = float(cv2.arcLength(c, True))
            circularity = (4.0 * np.pi * area) / (peri * peri + 1e-12)
            if circularity < 0.06:
                rej["circ"] += 1
                continue

            mask = np.zeros((h_use, w), dtype=np.uint8)
            cv2.drawContours(mask, [c], -1, 255, -1)
            mean_intensity = float(cv2.mean(sub, mask=mask)[0])
            ring = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
            ring = cv2.subtract(ring, mask)
            ring_mean = float(cv2.mean(sub, mask=ring)[0]) if np.any(ring > 0) else mean_intensity
            ring_contrast = ring_mean - mean_intensity
            edge_density_in = float(np.mean(edges[mask > 0])) if np.any(mask > 0) else 0.0
            edge_density_ring = float(np.mean(edges[ring > 0])) if np.any(ring > 0) else 0.0
            edge_density = max(edge_density_in, edge_density_ring * 0.65)
            weak_edge_but_physical = (
                mean_intensity <= 56.0
                and axis_ratio >= 0.22
                and circularity >= 0.14
                and ring_contrast >= 3.0
            )
            if edge_density < self.min_edge_density and not weak_edge_but_physical:
                rej["edge"] += 1
                continue

            # Favor dark, round, edge-supported blobs near expected region.
            center_penalty = 0.0012 * ((cx - (w * 0.5)) ** 2 + (cy - (h_use * 0.45)) ** 2)
            track_penalty = 0.0
            if last_xy is not None:
                lx, ly = last_xy
                if ((cx - lx) ** 2 + (cy - ly) ** 2) > (self.track_radius_px ** 2):
                    rej["track"] += 1
                    continue
                track_penalty = 0.003 * ((cx - lx) ** 2 + (cy - ly) ** 2)
            score = (
                (255.0 - mean_intensity) * 2.2
                + axis_ratio * 120.0
                + circularity * 80.0
                + edge_density * 0.25
                + ring_contrast * 1.3
                - center_penalty
                - track_penalty
            )
            if score > best_score:
                best_score = score
                kept += 1
                best = {
                    "cx": float(cx),
                    "cy": float(cy),
                    "area": area,
                    "ellipse_axes": (major, minor),
                    "score": float(score),
                }
                best_contour = c.copy()
                best_ellipse = ((float(cx), float(cy)), (float(ma), float(mi)))

        # Build ROI debug visualization (edges + threshold + selected contour).
        dbg_roi = cv2.cvtColor(roi_gray, cv2.COLOR_GRAY2BGR)
        dbg_top = dbg_roi[:h_use, :]
        dbg_top[edges > 0] = (0, 255, 255)  # yellow: Canny edges
        dbg_top[th > 0] = (60, 220, 60)     # green: dark-mask candidates
        if len(contours) > 0:
            cv2.drawContours(dbg_top, contours, -1, (180, 180, 180), 1)
        if best_contour is not None:
            cv2.drawContours(dbg_top, [best_contour], -1, (0, 0, 255), 2)
        if best_ellipse is not None:
            (ecx, ecy), (ema, emi) = best_ellipse
            cv2.ellipse(
                dbg_top,
                (int(round(ecx)), int(round(ecy))),
                (max(1, int(round(ema * 0.5))), max(1, int(round(emi * 0.5)))),
                0,
                0,
                360,
                (255, 0, 0),
                2,
            )
        bx0, by0, bx1, by1 = self._expected_box(side, w, h_use)
        cv2.rectangle(dbg_top, (bx0, by0), (bx1, by1), (255, 0, 255), 1)
        cv2.line(dbg_roi, (0, h_use), (w - 1, h_use), (255, 255, 0), 1)
        # region agent log
        _dbg_log(
            self._dbg_run_id,
            "H1_H2",
            "real_time_et_cv_edge_grid_lookup.py:_detect_one_roi",
            "ROI detect summary",
            {
                "side": side,
                "roi_shape": [int(h), int(w)],
                "h_use": int(h_use),
                "expected_box": [int(bx0), int(by0), int(bx1), int(by1)],
                "contours_total": int(len(contours)),
                "contours_kept_best_updates": int(kept),
                "reject_area": int(rej["area"]),
                "reject_len": int(rej["len"]),
                "reject_box": int(rej["box"]),
                "reject_axis": int(rej["axis"]),
                "reject_circ": int(rej["circ"]),
                "reject_edge": int(rej["edge"]),
                "reject_track": int(rej["track"]),
                "reject_box_x_low": int(rej_box_dir["x_low"]),
                "reject_box_x_high": int(rej_box_dir["x_high"]),
                "reject_box_y_low": int(rej_box_dir["y_low"]),
                "reject_box_y_high": int(rej_box_dir["y_high"]),
                "reject_box_max_area": None if rej_box_max_area < 0 else float(rej_box_max_area),
                "reject_box_max_cx": rej_box_max_cx,
                "reject_box_max_cy": rej_box_max_cy,
                "best_is_none": bool(best is None),
                "best_score": None if best is None else float(best_score),
                "best_cx": None if best is None else float(best["cx"]),
                "best_cy": None if best is None else float(best["cy"]),
                "dark_percentile": float(self.dark_percentile),
                "min_edge_density": float(self.min_edge_density),
                "th_mode": th_mode,
                "th_otsu_ratio": fg_otsu,
                "th_pct_ratio": fg_pct,
                "th_fg_ratio": float(np.mean(th > 0)),
                "edge_fg_ratio": float(np.mean(edges > 0)),
            },
        )
        # endregion
        return best, dbg_roi

    def _fallback_dark_blob(self, roi_gray: np.ndarray, side: str, last_xy=None, allow_track_hint: bool = False):
        h, w = roi_gray.shape[:2]
        proc = cv2.GaussianBlur(roi_gray, (11, 11), 0)
        x0, y0, x1, y1 = self._expected_box(side, w, h)
        if allow_track_hint and last_xy is not None:
            lx, ly = int(round(last_xy[0])), int(round(last_xy[1]))
            r = int(round(self.track_radius_px * 0.9))
            x0 = max(x0, lx - r)
            y0 = max(y0, ly - r)
            x1 = min(x1, lx + r + 1)
            y1 = min(y1, ly + r + 1)
            if (x1 - x0) < 20 or (y1 - y0) < 20:
                x0, y0, x1, y1 = self._expected_box(side, w, h)

        sub = proc[y0:y1, x0:x1]
        if sub.size == 0:
            return None
        min_val, _, min_loc, _ = cv2.minMaxLoc(sub)
        mx, my = int(min_loc[0]), int(min_loc[1])
        thr = int(min(255, min_val + self.fallback_delta))
        mask = (sub <= thr).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        n_lbl, labels, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n_lbl <= 1:
            return None

        # Score all components instead of relying only on the single darkest seed.
        best = None
        best_score = -1e18
        rej_fb = {"area": 0, "aspect": 0, "extent": 0, "ellipse": 0, "circ": 0}
        bx0, by0, bx1, by1 = self._expected_box(side, w, h)
        cx_ref = 0.5 * (bx0 + bx1)
        cy_ref = 0.5 * (by0 + by1)
        min_fb_area = float(max(55.0, self.min_pupil_area * 0.65))
        max_fb_area = float(min(3000.0, self.max_pupil_area * 0.30))
        for lbl in range(1, n_lbl):
            area = float(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_fb_area or area > max_fb_area:
                rej_fb["area"] += 1
                continue
            cxl = float(cent[lbl, 0])
            cyl = float(cent[lbl, 1])
            cxg = cxl + x0
            cyg = cyl + y0
            comp = (labels == lbl).astype(np.uint8) * 255
            bw = float(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = float(stats[lbl, cv2.CC_STAT_HEIGHT])
            if bw <= 0.0 or bh <= 0.0:
                rej_fb["aspect"] += 1
                continue
            aspect = min(bw, bh) / max(bw, bh)
            if aspect < 0.24:
                rej_fb["aspect"] += 1
                continue
            extent = area / max(1.0, bw * bh)
            if extent < 0.23:
                rej_fb["extent"] += 1
                continue
            comp_contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not comp_contours:
                rej_fb["ellipse"] += 1
                continue
            cc = max(comp_contours, key=cv2.contourArea)
            if len(cc) >= 5:
                (ecx, ecy), (ema, emi), _ = cv2.fitEllipse(cc)
                major = max(float(ema), float(emi))
                minor = min(float(ema), float(emi))
                if major <= 1e-6:
                    rej_fb["ellipse"] += 1
                    continue
                e_axis_ratio = minor / major
                if e_axis_ratio < 0.24:
                    rej_fb["ellipse"] += 1
                    continue
            else:
                # Small corner blobs can be physically valid but cannot fit an ellipse.
                ecx, ecy = cxl, cyl
                e_axis_ratio = aspect
                if e_axis_ratio < 0.32:
                    rej_fb["ellipse"] += 1
                    continue
            peri = float(cv2.arcLength(cc, True))
            circularity = (4.0 * np.pi * area) / (peri * peri + 1e-12)
            if circularity < 0.18:
                rej_fb["circ"] += 1
                continue
            mean_int = float(cv2.mean(sub, mask=comp)[0])
            dist2 = (cxg - cx_ref) ** 2 + (cyg - cy_ref) ** 2
            diag = float(np.hypot(max(1.0, bx1 - bx0), max(1.0, by1 - by0)))
            d_corner = float(
                min(
                    np.hypot(cxg - bx0, cyg - by0),
                    np.hypot(cxg - bx1, cyg - by0),
                    np.hypot(cxg - bx0, cyg - by1),
                    np.hypot(cxg - bx1, cyg - by1),
                )
            )
            corner_radius = 0.19 * diag
            corner_pen = max(0.0, corner_radius - d_corner) * 1.25
            area_pen = abs(area - 520.0) * 0.03
            score = (255.0 - mean_int) * 2.0 - 0.0018 * dist2 - area_pen - corner_pen
            if score > best_score:
                best_score = score
                best = (
                    lbl,
                    area,
                    float(ecx + x0),
                    float(ecy + y0),
                    mean_int,
                    d_corner,
                    corner_pen,
                    aspect,
                    extent,
                    bw,
                    bh,
                    e_axis_ratio,
                    circularity,
                )

        if best is None:
            # region agent log
            _dbg_log(
                self._dbg_run_id,
                "H12",
                "real_time_et_cv_edge_grid_lookup.py:_fallback_dark_blob",
                "Fallback none after physical constraints",
                {
                    "side": side,
                    "search_box": [int(x0), int(y0), int(x1), int(y1)],
                    "n_labels": int(n_lbl - 1),
                    "min_fb_area": float(min_fb_area),
                    "max_fb_area": float(max_fb_area),
                    "reject_area": int(rej_fb["area"]),
                    "reject_aspect": int(rej_fb["aspect"]),
                    "reject_extent": int(rej_fb["extent"]),
                    "reject_ellipse": int(rej_fb["ellipse"]),
                    "reject_circ": int(rej_fb["circ"]),
                    "allow_track_hint": bool(allow_track_hint),
                },
            )
            # endregion
            return None

        lbl, area, cx, cy, mean_int, d_corner, corner_pen, aspect, extent, bw, bh, e_axis_ratio, circularity = best
        out = {
            "cx": cx,
            "cy": cy,
            "area": area,
            "score": float(best_score),
            "min_val": float(min_val),
            "thr": int(thr),
            "search_box": [int(x0), int(y0), int(x1), int(y1)],
            "seed_local": [int(mx), int(my)],
            "mean_int": float(mean_int),
            "d_corner": float(d_corner),
            "corner_pen": float(corner_pen),
            "aspect": float(aspect),
            "extent": float(extent),
            "bbox_w": float(bw),
            "bbox_h": float(bh),
            "ellipse_axis_ratio": float(e_axis_ratio),
            "circularity": float(circularity),
        }
        # region agent log
        _dbg_log(
            self._dbg_run_id,
            "H6",
            "real_time_et_cv_edge_grid_lookup.py:_fallback_dark_blob",
            "Fallback candidate",
            {
                "side": side,
                "candidate_cx": float(cx),
                "candidate_cy": float(cy),
                "area": float(area),
                "min_val": float(min_val),
                "thr": int(thr),
                "score": float(best_score),
                "mean_int": float(mean_int),
                "allow_track_hint": bool(allow_track_hint),
                "search_box": out["search_box"],
                "seed_local": out["seed_local"],
                "d_corner": float(d_corner),
                "corner_pen": float(corner_pen),
                "aspect": float(aspect),
                "extent": float(extent),
                "bbox_w": float(bw),
                "bbox_h": float(bh),
                "ellipse_axis_ratio": float(e_axis_ratio),
                "circularity": float(circularity),
                "min_fb_area": float(min_fb_area),
                "max_fb_area": float(max_fb_area),
                "reject_area": int(rej_fb["area"]),
                "reject_aspect": int(rej_fb["aspect"]),
                "reject_extent": int(rej_fb["extent"]),
                "reject_ellipse": int(rej_fb["ellipse"]),
                "reject_circ": int(rej_fb["circ"]),
            },
        )
        # endregion
        return out

    def _accept_candidate(self, side: str, cand: dict | None, cand_source: str = "unknown") -> bool:
        if cand is None:
            # region agent log
            _dbg_log(
                self._dbg_run_id,
                "H3",
                "real_time_et_cv_edge_grid_lookup.py:_accept_candidate",
                "Candidate absent before jump gate",
                {"side": side},
            )
            # endregion
            return False
        st = self._state[side]
        if st["cx"] is None:
            # region agent log
            _dbg_log(
                self._dbg_run_id,
                "H3",
                "real_time_et_cv_edge_grid_lookup.py:_accept_candidate",
                "Accept candidate without prior state",
                {"side": side, "cand_cx": float(cand["cx"]), "cand_cy": float(cand["cy"]), "cand_score": float(cand.get("score", -1e9))},
            )
            # endregion
            return True
        dx = float(cand["cx"] - st["cx"])
        dy = float(cand["cy"] - st["cy"])
        jump = np.hypot(dx, dy)
        if jump <= self.max_jump_px:
            # region agent log
            _dbg_log(
                self._dbg_run_id,
                "H3",
                "real_time_et_cv_edge_grid_lookup.py:_accept_candidate",
                "Accept by jump threshold",
                {"side": side, "jump": float(jump), "max_jump_px": float(self.max_jump_px), "cand_score": float(cand.get("score", -1e9))},
            )
            # endregion
            return True
        score = float(cand.get("score", -1e9))
        if cand_source == "fallback":
            fallback_jump_limit = max(self.track_radius_px * 2.0, self.max_jump_px * 3.0)
            fallback_rescue_thresh = self.rescue_score_thresh * 1.15
            accepted = jump <= fallback_jump_limit and score >= fallback_rescue_thresh
            # region agent log
            _dbg_log(
                self._dbg_run_id,
                "H9",
                "real_time_et_cv_edge_grid_lookup.py:_accept_candidate",
                "Fallback large-jump rescue decision",
                {
                    "side": side,
                    "jump": float(jump),
                    "max_jump_px": float(self.max_jump_px),
                    "cand_score": score,
                    "cand_source": cand_source,
                    "fallback_jump_limit": float(fallback_jump_limit),
                    "fallback_rescue_thresh": float(fallback_rescue_thresh),
                    "accepted": bool(accepted),
                },
            )
            # endregion
            return accepted
        accepted = score >= self.rescue_score_thresh
        # region agent log
        _dbg_log(
            self._dbg_run_id,
            "H3",
            "real_time_et_cv_edge_grid_lookup.py:_accept_candidate",
            "Jump too large, rescue decision",
            {
                "side": side,
                "jump": float(jump),
                "max_jump_px": float(self.max_jump_px),
                "cand_score": score,
                "rescue_score_thresh": float(self.rescue_score_thresh),
                "accepted": bool(accepted),
                "cand_source": cand_source,
            },
        )
        # endregion
        return accepted

    def process_et_frame(self, et_gray: np.ndarray, draw_debug: bool = True):
        h, w = et_gray.shape[:2]
        mid_x = w // 2
        self._frame_seq += 1
        self._dbg_run_id = f"frame_{self._frame_seq}_{int(time.time() * 1000)}"
        # region agent log
        _dbg_log(
            self._dbg_run_id,
            "H5",
            "real_time_et_cv_edge_grid_lookup.py:process_et_frame",
            "Frame start",
            {"shape": [int(h), int(w)], "mid_x": int(mid_x)},
        )
        # endregion

        left_roi = et_gray[:, :mid_x]
        right_roi = et_gray[:, mid_x:]
        last_l = self._state["left"]
        last_r = self._state["right"]
        left_last_xy = None if last_l["cx"] is None else (float(last_l["cx"]), float(last_l["cy"]))
        right_last_xy = None if last_r["cx"] is None else (float(last_r["cx"] - mid_x), float(last_r["cy"]))
        left_det, left_dbg = self._detect_one_roi(left_roi, side="left", last_xy=left_last_xy)
        right_det, right_dbg = self._detect_one_roi(right_roi, side="right", last_xy=right_last_xy)
        left_primary_none = left_det is None
        right_primary_none = right_det is None
        left_source = "primary" if left_det is not None else "none"
        right_source = "primary" if right_det is not None else "none"
        used_fallback_left = False
        used_fallback_right = False
        if left_det is None:
            left_allow_track = (self._state["left"]["source"] != "none")
            left_det = self._fallback_dark_blob(left_roi, side="left", last_xy=left_last_xy, allow_track_hint=left_allow_track)
            used_fallback_left = left_det is not None
            if used_fallback_left:
                left_source = "fallback"
        if right_det is None:
            right_allow_track = (self._state["right"]["source"] != "none")
            right_det = self._fallback_dark_blob(right_roi, side="right", last_xy=right_last_xy, allow_track_hint=right_allow_track)
            used_fallback_right = right_det is not None
            if used_fallback_right:
                right_source = "fallback"
        # region agent log
        _dbg_log(
            self._dbg_run_id,
            "H4",
            "real_time_et_cv_edge_grid_lookup.py:process_et_frame",
            "Fallback usage",
            {
                "left_det_none_after_primary": bool(not used_fallback_left and left_det is None),
                "right_det_none_after_primary": bool(not used_fallback_right and right_det is None),
                "left_primary_none": bool(left_primary_none),
                "right_primary_none": bool(right_primary_none),
                "used_fallback_left": bool(used_fallback_left),
                "used_fallback_right": bool(used_fallback_right),
                "left_det_score": None if left_det is None else float(left_det.get("score", -1e9)),
                "right_det_score": None if right_det is None else float(right_det.get("score", -1e9)),
            },
        )
        # endregion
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
        def _local_stats(cx, cy):
            if cx is None or cy is None:
                return None, None
            x = int(np.clip(round(cx), 0, w - 1))
            y = int(np.clip(round(cy), 0, h - 1))
            v = float(et_gray[y, x])
            x0, y0 = max(0, x - 5), max(0, y - 5)
            x1, y1 = min(w, x + 6), min(h, y + 6)
            patch = et_gray[y0:y1, x0:x1]
            return v, float(np.mean(patch)) if patch.size > 0 else v
        lv, lm = _local_stats(centers["left"]["cx_img"], centers["left"]["cy_img"])
        rv, rm = _local_stats(centers["right"]["cx_img"], centers["right"]["cy_img"])
        # region agent log
        _dbg_log(
            self._dbg_run_id,
            "H5",
            "real_time_et_cv_edge_grid_lookup.py:process_et_frame",
            "Final centers",
            {
                "left_cx": centers["left"]["cx_img"],
                "left_cy": centers["left"]["cy_img"],
                "left_area": centers["left"]["area"],
                "left_source": left_source,
                "left_pixel": lv,
                "left_patch_mean": lm,
                "right_cx": centers["right"]["cx_img"],
                "right_cy": centers["right"]["cy_img"],
                "right_area": centers["right"]["area"],
                "right_source": right_source,
                "right_pixel": rv,
                "right_patch_mean": rm,
                "left_state_missed": int(self._state["left"]["missed"]),
                "right_state_missed": int(self._state["right"]["missed"]),
            },
        )
        # endregion
        return centers, dbg, edge_dbg


class GridLookupModel:
    def __init__(
        self,
        left_npz: str,
        right_npz: str,
        coord_map_mode: str = "auto",
        adaptive_align: bool = True,
        adapt_beta: float = 0.020,
        adapt_min_samples: int = 40,
        adapt_blend: float = 0.45,
        adapt_scale_min: float = 0.85,
        adapt_scale_max: float = 1.20,
        adapt_shift_max_ratio: float = 0.15,
        adapt_live_sigma_floor_ratio: float = 0.05,
        support_core_percentile: float = 60.0,
        min_support_percentile: float = 8.0,
        nearest_support_percentile: float = 35.0,
        nearest_max_sigma: float = 3.5,
        auto_map_switch_penalty: float = 0.55,
        auto_map_lock_after: int = 80,
        eye_disagree_yaw_thresh: float = 10.0,
        eye_disagree_pitch_thresh: float = 6.0,
        eye_disagree_policy: str = "best_conf",
    ):
        self.left = np.load(left_npz)
        self.right = np.load(right_npz)
        self.coord_map_mode = str(coord_map_mode).lower()
        self.adaptive_align = bool(adaptive_align)
        self.adapt_beta = float(np.clip(adapt_beta, 0.001, 0.5))
        self.adapt_min_samples = int(max(1, adapt_min_samples))
        self.adapt_blend = float(np.clip(adapt_blend, 0.0, 1.0))
        self.adapt_scale_min = float(max(0.1, adapt_scale_min))
        self.adapt_scale_max = float(max(self.adapt_scale_min + 1e-6, adapt_scale_max))
        self.adapt_shift_max_ratio = float(np.clip(adapt_shift_max_ratio, 0.0, 0.8))
        self.adapt_live_sigma_floor_ratio = float(np.clip(adapt_live_sigma_floor_ratio, 0.005, 0.4))
        self.support_core_percentile = float(np.clip(support_core_percentile, 20.0, 95.0))
        self.min_support_percentile = float(np.clip(min_support_percentile, 0.0, 50.0))
        self.nearest_support_percentile = float(np.clip(nearest_support_percentile, 0.0, 90.0))
        self.nearest_max_sigma = float(max(0.5, nearest_max_sigma))
        self.auto_map_switch_penalty = float(max(0.0, auto_map_switch_penalty))
        self.auto_map_lock_after = int(max(0, auto_map_lock_after))
        self.eye_disagree_yaw_thresh = float(max(0.0, eye_disagree_yaw_thresh))
        self.eye_disagree_pitch_thresh = float(max(0.0, eye_disagree_pitch_thresh))
        policy = str(eye_disagree_policy).strip().lower()
        self.eye_disagree_policy = policy if policy in ("best_conf", "prev_consistent") else "best_conf"

        self._eye_meta = {
            "left": self._build_eye_meta("left", self.left),
            "right": self._build_eye_meta("right", self.right),
        }
        self._adapt_state = {
            "left": {
                "n": 0,
                "mu_x": None,
                "mu_y": None,
                "var_x": None,
                "var_y": None,
                "last_map_mode": "none",
                "locked_mode": None,
                "mode_votes": {"raw": 0, "full_linear": 0, "eye_linear": 0},
                "last_alpha": 0.0,
            },
            "right": {
                "n": 0,
                "mu_x": None,
                "mu_y": None,
                "var_x": None,
                "var_y": None,
                "last_map_mode": "none",
                "locked_mode": None,
                "mode_votes": {"raw": 0, "full_linear": 0, "eye_linear": 0},
                "last_alpha": 0.0,
            },
        }
        self._last_fused = None
        self._last_fuse_mode = "none"
        self._last_disagree = False
        self._last_disagree_metrics = {"yaw": 0.0, "pitch": 0.0}
        self._last_lookup = {
            "left": {"bilinear_conf": np.nan, "lookup_conf": np.nan, "lookup_source": "none", "conf_floor": np.nan},
            "right": {"bilinear_conf": np.nan, "lookup_conf": np.nan, "lookup_source": "none", "conf_floor": np.nan},
        }

        print(f"[GridLookup] Loaded left grid: {left_npz}")
        print(f"[GridLookup] Loaded right grid: {right_npz}")
        print(
            f"[GridLookup] coord_map_mode={self.coord_map_mode}, "
            f"adaptive_align={self.adaptive_align}, adapt_beta={self.adapt_beta:.4f}, "
            f"adapt_blend={self.adapt_blend:.2f}, auto_map_lock_after={self.auto_map_lock_after}, "
            f"eye_disagree_policy={self.eye_disagree_policy}"
        )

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
        mu_x = float(np.sum(xx * core_w) / wsum)
        mu_y = float(np.sum(yy * core_w) / wsum)
        sig_x = float(np.sqrt(np.sum(((xx - mu_x) ** 2) * core_w) / wsum))
        sig_y = float(np.sqrt(np.sum(((yy - mu_y) ** 2) * core_w) / wsum))

        x_min = float(x_axis[0])
        x_max = float(x_axis[-1])
        y_min = float(y_axis[0])
        y_max = float(y_axis[-1])
        span_x = max(1e-6, x_max - x_min)
        span_y = max(1e-6, y_max - y_min)
        sig_x = max(sig_x, 0.05 * span_x)
        sig_y = max(sig_y, 0.05 * span_y)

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
            "mu_x": mu_x,
            "mu_y": mu_y,
            "sig_x": sig_x,
            "sig_y": sig_y,
            "min_live_sigma_x": max(1e-6, self.adapt_live_sigma_floor_ratio * span_x),
            "min_live_sigma_y": max(1e-6, self.adapt_live_sigma_floor_ratio * span_y),
            "conf_floor": conf_floor,
            "conf_scale": max(conf_scale, 1e-6),
            "nn_x": xx[nn_mask].astype(np.float64),
            "nn_y": yy[nn_mask].astype(np.float64),
            "nn_yaw": yaw_grid[nn_mask].astype(np.float64),
            "nn_pitch": pitch_grid[nn_mask].astype(np.float64),
            "nn_conf": support[nn_mask].astype(np.float64),
        }

        print(
            f"[GridLookup] {eye_name}: axis_x=({x_min:.2f},{x_max:.2f}) "
            f"axis_y=({y_min:.2f},{y_max:.2f}) core_center=({mu_x:.2f},{mu_y:.2f}) "
            f"core_sigma=({sig_x:.2f},{sig_y:.2f}) conf_floor={conf_floor:.2f}"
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

    def _coord_cost(self, meta: dict, xq: float, yq: float, prior: float = 0.0) -> float:
        if not np.isfinite([xq, yq]).all():
            return 1e18
        zx = (xq - meta["mu_x"]) / (meta["sig_x"] + 1e-6)
        zy = (yq - meta["mu_y"]) / (meta["sig_y"] + 1e-6)
        out = 0.0
        if xq < meta["x_min"]:
            out += 16.0 * ((meta["x_min"] - xq) / (meta["span_x"] + 1e-6)) ** 2
        elif xq > meta["x_max"]:
            out += 16.0 * ((xq - meta["x_max"]) / (meta["span_x"] + 1e-6)) ** 2
        if yq < meta["y_min"]:
            out += 16.0 * ((meta["y_min"] - yq) / (meta["span_y"] + 1e-6)) ** 2
        elif yq > meta["y_max"]:
            out += 16.0 * ((yq - meta["y_max"]) / (meta["span_y"] + 1e-6)) ** 2
        return float(zx * zx + zy * zy + out + prior)

    def _select_base_query(self, eye_name: str, cx: float, cy: float, img_w: int, img_h: int):
        meta = self._eye_meta[eye_name]
        st = self._adapt_state[eye_name]
        candidates = [("raw", float(cx), float(cy), 0.0)]

        if img_w > 1 and img_h > 1:
            xf = self._linear_map_to_axis(float(cx), 0.0, float(img_w - 1), meta["x_axis"])
            yf = self._linear_map_to_axis(float(cy), 0.0, float(img_h - 1), meta["y_axis"])
            candidates.append(("full_linear", xf, yf, 0.30))

            mid = int(img_w // 2)
            if eye_name == "left":
                xmin, xmax = 0.0, float(max(1, mid - 1))
            else:
                xmin = float(min(mid, img_w - 1))
                xmax = float(max(int(xmin) + 1, img_w - 1))
            xe = self._linear_map_to_axis(float(cx), xmin, xmax, meta["x_axis"])
            ye = self._linear_map_to_axis(float(cy), 0.0, float(img_h - 1), meta["y_axis"])
            candidates.append(("eye_linear", xe, ye, 0.15))

        wanted = self.coord_map_mode
        if wanted in ("raw", "full_linear", "eye_linear"):
            for mode, xq, yq, _ in candidates:
                if mode == wanted:
                    return float(xq), float(yq), mode
            mode, xq, yq, _ = candidates[0]
            return float(xq), float(yq), mode

        # auto: pick coordinate mapping closest to support core.
        cand_map = {mode: (float(xq), float(yq), float(prior)) for mode, xq, yq, prior in candidates}
        locked = st.get("locked_mode", None)
        if locked in cand_map:
            xq, yq, _ = cand_map[locked]
            return xq, yq, str(locked)

        best = None
        best_cost = 1e18
        prev_mode = str(st.get("last_map_mode", "none"))
        for mode, xq, yq, prior in candidates:
            switch_penalty = 0.0
            if prev_mode not in ("none", "") and mode != prev_mode:
                switch_penalty = self.auto_map_switch_penalty
            c = self._coord_cost(meta, float(xq), float(yq), prior=prior + switch_penalty)
            if c < best_cost:
                best_cost = c
                best = (float(xq), float(yq), mode)

        if best is not None:
            best_mode = str(best[2])
            votes = st["mode_votes"]
            votes[best_mode] = int(votes.get(best_mode, 0) + 1)
            if self.auto_map_lock_after > 0 and st["locked_mode"] is None and st["n"] >= self.auto_map_lock_after:
                lock_mode = max(votes.items(), key=lambda kv: kv[1])[0]
                if votes.get(lock_mode, 0) > 0 and lock_mode in cand_map:
                    st["locked_mode"] = str(lock_mode)
                    xq, yq, _ = cand_map[lock_mode]
                    return float(xq), float(yq), str(lock_mode)
        return best

    def _update_adapt_state(self, eye_name: str, x_base: float, y_base: float):
        st = self._adapt_state[eye_name]
        meta = self._eye_meta[eye_name]
        beta = self.adapt_beta

        if st["n"] <= 0 or st["mu_x"] is None or st["mu_y"] is None:
            st["mu_x"] = float(x_base)
            st["mu_y"] = float(y_base)
            st["var_x"] = float(meta["sig_x"] ** 2)
            st["var_y"] = float(meta["sig_y"] ** 2)
            st["n"] = 1
            return

        dx = float(x_base - st["mu_x"])
        dy = float(y_base - st["mu_y"])
        st["mu_x"] = float(st["mu_x"] + beta * dx)
        st["mu_y"] = float(st["mu_y"] + beta * dy)
        st["var_x"] = float((1.0 - beta) * st["var_x"] + beta * (dx * dx))
        st["var_y"] = float((1.0 - beta) * st["var_y"] + beta * (dy * dy))
        st["n"] = int(st["n"] + 1)

    def _adapt_query(self, eye_name: str, x_base: float, y_base: float):
        meta = self._eye_meta[eye_name]
        x_base = float(np.clip(x_base, meta["x_min"], meta["x_max"]))
        y_base = float(np.clip(y_base, meta["y_min"], meta["y_max"]))
        self._update_adapt_state(eye_name, x_base, y_base)
        st = self._adapt_state[eye_name]

        if not self.adaptive_align:
            st["last_alpha"] = 0.0
            return x_base, y_base, 0.0

        sx_live = float(np.sqrt(max(st["var_x"], 0.0)))
        sy_live = float(np.sqrt(max(st["var_y"], 0.0)))
        sx_live = max(sx_live, meta["min_live_sigma_x"])
        sy_live = max(sy_live, meta["min_live_sigma_y"])

        sx = float(np.clip(meta["sig_x"] / sx_live, self.adapt_scale_min, self.adapt_scale_max))
        sy = float(np.clip(meta["sig_y"] / sy_live, self.adapt_scale_min, self.adapt_scale_max))

        x_corr = float(meta["mu_x"] + (x_base - st["mu_x"]) * sx)
        y_corr = float(meta["mu_y"] + (y_base - st["mu_y"]) * sy)

        max_dx = self.adapt_shift_max_ratio * meta["span_x"]
        max_dy = self.adapt_shift_max_ratio * meta["span_y"]
        x_corr = float(x_base + np.clip(x_corr - x_base, -max_dx, max_dx))
        y_corr = float(y_base + np.clip(y_corr - y_base, -max_dy, max_dy))

        warm = min(1.0, float(st["n"]) / float(self.adapt_min_samples))
        alpha = float(self.adapt_blend * warm)
        x_out = float(np.clip((1.0 - alpha) * x_base + alpha * x_corr, meta["x_min"], meta["x_max"]))
        y_out = float(np.clip((1.0 - alpha) * y_base + alpha * y_corr, meta["y_min"], meta["y_max"]))
        st["last_alpha"] = alpha
        return x_out, y_out, alpha

    def _nearest_supported_value(self, eye_name: str, xq: float, yq: float):
        meta = self._eye_meta[eye_name]
        if meta["nn_x"].size == 0:
            return None
        dx = (meta["nn_x"] - xq) / (meta["sig_x"] + 1e-6)
        dy = (meta["nn_y"] - yq) / (meta["sig_y"] + 1e-6)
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
        bilinear_conf = float(conf) if np.isfinite(conf) else np.nan
        source = "bilinear"
        if not np.isfinite([yaw, pitch, conf]).all() or conf < meta["conf_floor"]:
            nn = self._nearest_supported_value(eye_name, xq, yq)
            if nn is not None:
                yaw, pitch, conf = nn
                source = "nearest"
            else:
                source = "invalid"
        return yaw, pitch, conf, bilinear_conf, source

    def predict(self, left: dict, right: dict):
        preds = []
        weights = []
        query_xy = {"left": (None, None), "right": (None, None)}
        lookup_dbg = {
            "left": {"bilinear_conf": np.nan, "lookup_conf": np.nan, "lookup_source": "none", "conf_floor": np.nan},
            "right": {"bilinear_conf": np.nan, "lookup_conf": np.nan, "lookup_source": "none", "conf_floor": np.nan},
        }

        for eye_name, det in (("left", left), ("right", right)):
            if det["cx_img"] is None or det["cy_img"] is None:
                continue
            meta = self._eye_meta[eye_name]
            iw = int(det.get("img_w", 0) or 0)
            ih = int(det.get("img_h", 0) or 0)
            x_base, y_base, map_mode = self._select_base_query(
                eye_name,
                float(det["cx_img"]),
                float(det["cy_img"]),
                iw,
                ih,
            )
            xq, yq, _ = self._adapt_query(eye_name, x_base, y_base)
            self._adapt_state[eye_name]["last_map_mode"] = str(map_mode)
            query_xy[eye_name] = (xq, yq)

            y, p, c, bilinear_c, src = self._query_eye(eye_name, xq, yq)
            lookup_dbg[eye_name] = {
                "bilinear_conf": float(bilinear_c),
                "lookup_conf": float(c) if np.isfinite(c) else np.nan,
                "lookup_source": str(src),
                "conf_floor": float(meta["conf_floor"]),
            }
            if np.isfinite([y, p, c]).all():
                w = float(np.clip(max(c, 0.0) / (meta["conf_scale"] + 1e-6), 0.05, 8.0))
                preds.append((eye_name, float(y), float(p), float(max(c, 0.0))))
                weights.append(w)

        # region agent log
        _dbg_log(
            f"grid_{int(time.time() * 1000)}",
            "H5",
            "real_time_et_cv_edge_grid_lookup.py:GridLookupModel.predict",
            "Grid query summary",
            {
                "left_query": query_xy["left"],
                "right_query": query_xy["right"],
                "left_has_img": bool(left["cx_img"] is not None),
                "right_has_img": bool(right["cx_img"] is not None),
                "left_map_mode": self._adapt_state["left"]["last_map_mode"],
                "right_map_mode": self._adapt_state["right"]["last_map_mode"],
                "left_locked_mode": self._adapt_state["left"]["locked_mode"],
                "right_locked_mode": self._adapt_state["right"]["locked_mode"],
                "left_alpha": float(self._adapt_state["left"]["last_alpha"]),
                "right_alpha": float(self._adapt_state["right"]["last_alpha"]),
                "left_n": int(self._adapt_state["left"]["n"]),
                "right_n": int(self._adapt_state["right"]["n"]),
                "pred_count": int(len(preds)),
            },
        )
        # endregion

        if len(preds) == 0:
            self._last_lookup = lookup_dbg
            return None, None, query_xy
        self._last_disagree = False
        self._last_disagree_metrics = {"yaw": 0.0, "pitch": 0.0}

        if len(preds) == 1:
            yaw = float(preds[0][1])
            pitch = float(preds[0][2])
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

        self._last_fused = (float(yaw), float(pitch))
        self._last_lookup = lookup_dbg
        _dbg_log(
            f"grid_{int(time.time() * 1000)}",
            "H5",
            "real_time_et_cv_edge_grid_lookup.py:GridLookupModel.predict",
            "Grid fuse summary",
            {
                "fuse_mode": self._last_fuse_mode,
                "disagree": bool(self._last_disagree),
                "yaw_gap": float(self._last_disagree_metrics.get("yaw", 0.0)),
                "pitch_gap": float(self._last_disagree_metrics.get("pitch", 0.0)),
                "fused_yaw": float(yaw),
                "fused_pitch": float(pitch),
            },
        )
        return (float(yaw), float(pitch)), preds, query_xy

    def debug_state(self):
        return {
            "left_mode": self._adapt_state["left"]["last_map_mode"],
            "right_mode": self._adapt_state["right"]["last_map_mode"],
            "left_mode_locked": self._adapt_state["left"]["locked_mode"],
            "right_mode_locked": self._adapt_state["right"]["locked_mode"],
            "left_alpha": float(self._adapt_state["left"]["last_alpha"]),
            "right_alpha": float(self._adapt_state["right"]["last_alpha"]),
            "left_n": int(self._adapt_state["left"]["n"]),
            "right_n": int(self._adapt_state["right"]["n"]),
            "fuse_mode": self._last_fuse_mode,
            "eyes_disagree": bool(self._last_disagree),
            "yaw_gap": float(self._last_disagree_metrics.get("yaw", 0.0)),
            "pitch_gap": float(self._last_disagree_metrics.get("pitch", 0.0)),
            "left_bilinear_conf": float(self._last_lookup["left"].get("bilinear_conf", np.nan)),
            "right_bilinear_conf": float(self._last_lookup["right"].get("bilinear_conf", np.nan)),
            "left_lookup_conf": float(self._last_lookup["left"].get("lookup_conf", np.nan)),
            "right_lookup_conf": float(self._last_lookup["right"].get("lookup_conf", np.nan)),
            "left_lookup_source": str(self._last_lookup["left"].get("lookup_source", "none")),
            "right_lookup_source": str(self._last_lookup["right"].get("lookup_source", "none")),
            "left_conf_floor": float(self._last_lookup["left"].get("conf_floor", np.nan)),
            "right_conf_floor": float(self._last_lookup["right"].get("conf_floor", np.nan)),
        }


def yaw_pitch_to_unit_vector(yaw_deg: float, pitch_deg: float):
    yaw = np.deg2rad(yaw_deg)
    pitch = np.deg2rad(pitch_deg)
    vx = np.cos(pitch) * np.sin(yaw)
    vy = np.sin(pitch)
    vz = np.cos(pitch) * np.cos(yaw)
    return vx, vy, vz


def render_gaze_plot(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    vx, vy, vz = yaw_pitch_to_unit_vector(yaw_deg, pitch_deg)

    # Left panel: side view (forward Z vs up Y).
    ax1.axhline(y=0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5, zorder=1)
    ax1.axvline(x=0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5, zorder=1)
    ax1.plot(0, 0, "ko", markersize=7, label="Eye position", zorder=3)
    ax1.arrow(0, 0, vz, vy, head_width=0.05, head_length=0.07, fc="red", ec="red", linewidth=2.0, label="Gaze vector", zorder=2)
    ax1.set_aspect("equal")
    ax1.set_xlim(-1.2, 1.2)
    ax1.set_ylim(-1.2, 1.2)
    ax1.set_title("Side View (forward Z vs up Y)")
    ax1.set_xlabel("Forward Z (toward screen)")
    ax1.set_ylabel("Vertical Y (up/down)")
    ax1.text(-1.02, 0.06, "<- Backward", color="gray", fontsize=10)
    ax1.text(0.98, 0.06, "Forward ->", color="gray", fontsize=10, ha="left")
    ax1.text(0.06, 1.00, "Up", color="gray", fontsize=10)
    ax1.text(0.06, -1.05, "Down", color="gray", fontsize=10)
    ax1.grid(alpha=0.2)
    ax1.legend(loc="upper right", framealpha=0.95)

    # Right panel: screen-plane projection (X right vs Y up).
    vz_safe = max(vz, 0.1)
    sx = 5.0 * (vx / vz_safe)
    sy = 5.0 * (vy / vz_safe)
    sx = np.clip(sx, -2.5, 2.5)
    sy = np.clip(sy, -2.5, 2.5)
    ax2.axhline(y=0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5, zorder=1)
    ax2.axvline(x=0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5, zorder=1)
    ax2.plot(0, 0, "ko", markersize=7, label="Screen center / straight ahead", zorder=3)
    ax2.arrow(0, 0, sx, sy, head_width=0.08, head_length=0.10, fc="blue", ec="blue", linewidth=2.0, label="Gaze vector", zorder=2)
    ax2.set_aspect("equal")
    ax2.set_xlim(-2.5, 2.5)
    ax2.set_ylim(-2.5, 2.5)
    ax2.set_title("Screen View (X right vs Y up)")
    ax2.set_xlabel("Screen horizontal X (left/right)")
    ax2.set_ylabel("Screen vertical Y (up/down)")
    ax2.text(-1.55, 0.06, "<- Left", color="gray", fontsize=10)
    ax2.text(1.00, 0.06, "Right ->", color="gray", fontsize=10)
    ax2.text(0.08, 1.00, "Up (screen top)", color="gray", fontsize=10)
    ax2.text(0.08, -1.02, "Down (screen bottom)", color="gray", fontsize=10)
    ax2.grid(alpha=0.2)
    ax2.legend(loc="upper right", framealpha=0.95)

    fig.suptitle(
        f"Yaw: {yaw_deg:.2f} deg (left/right), Pitch: {pitch_deg:.2f} deg (up/down)\n"
        "Yaw < 0: left, Yaw > 0: right; Pitch < 0: down, Pitch > 0: up"
    )
    fig.tight_layout()
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    img = cv2.cvtColor(buf[:, :, :3].copy(), cv2.COLOR_RGB2BGR)
    plt.close(fig)
    return img


def _hampel_1d(arr: np.ndarray, window: int = 5, n_sigma: float = 2.8) -> np.ndarray:
    out = arr.copy()
    n = len(arr)
    k = max(1, int(window))
    for i in range(n):
        if not np.isfinite(arr[i]):
            continue
        l = max(0, i - k)
        r = min(n, i + k + 1)
        w = arr[l:r]
        w = w[np.isfinite(w)]
        if w.size < 3:
            continue
        med = float(np.median(w))
        mad = float(np.median(np.abs(w - med)))
        sigma = 1.4826 * mad + 1e-9
        if abs(arr[i] - med) > n_sigma * sigma:
            out[i] = med
    return out


def _median_smooth_1d(arr: np.ndarray, window: int = 3) -> np.ndarray:
    out = arr.copy()
    n = len(arr)
    k = max(1, int(window))
    for i in range(n):
        l = max(0, i - k)
        r = min(n, i + k + 1)
        w = arr[l:r]
        w = w[np.isfinite(w)]
        if w.size > 0:
            out[i] = float(np.median(w))
    return out


def _plot_eye_scatter(rows: list[dict], out_png: str, use_filtered: bool, space: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    if space == "query":
        key_x = "cx_query_filtered" if use_filtered else "cx_query"
        key_y = "cy_query_filtered" if use_filtered else "cy_query"
        xlbl_l, ylbl_l = "left_query_cx", "left_query_cy"
        xlbl_r, ylbl_r = "right_query_cx", "right_query_cy"
        subtitle = "grid-space (matches vector-field axis units)"
    else:
        key_x = "cx_filtered" if use_filtered else "cx_img"
        key_y = "cy_filtered" if use_filtered else "cy_img"
        xlbl_l, ylbl_l = "left_pupil_cx", "left_pupil_cy"
        xlbl_r, ylbl_r = "right_pupil_cx", "right_pupil_cy"
        subtitle = "runtime-frame pixels (not calibration grid coordinates)"
    for ax, eye, title in [(axes[0], "left", "Left"), (axes[1], "right", "Right")]:
        d = [r for r in rows if r["eye"] == eye and r.get(key_x) is not None and r.get(key_y) is not None]
        if len(d) == 0:
            ax.set_title(f"{title} (no detections)")
            ax.grid(alpha=0.2)
            continue
        xs = np.array([float(r[key_x]) for r in d], dtype=np.float64)
        ys = np.array([float(r[key_y]) for r in d], dtype=np.float64)
        cs = np.array([float(r["frame_idx"]) for r in d], dtype=np.float64)
        sc = ax.scatter(xs, ys, c=cs, s=8, cmap="viridis", alpha=0.85)
        fig.colorbar(sc, ax=ax, label="frame_idx")
        ax.set_title(f"{title} {space} {'filtered' if use_filtered else 'raw'} (n={len(d)})\n{subtitle}")
        if eye == "left":
            ax.set_xlabel(xlbl_l)
            ax.set_ylabel(ylbl_l)
        else:
            ax.set_xlabel(xlbl_r)
            ax.set_ylabel(ylbl_r)
        ax.invert_yaxis()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


class ETObserver:
    def __init__(self, tracker: EdgePupilTracker, grid_model: GridLookupModel, print_every: int = 1, plot_every: int = 3):
        self.tracker = tracker
        self.grid_model = grid_model
        self.print_every = max(1, int(print_every))
        self.plot_every = max(1, int(plot_every))
        self.frame_count = 0
        self.last_et_frame = None
        self.last_edge_frame = None
        self.last_plot = None
        self.logs = []
        self.cb_total = 0
        self.cb_et = 0
        self.cb_non_et = 0
        self._lock = threading.Lock()

    def on_image_received(self, image: np.ndarray, record):
        try:
            self.cb_total += 1
            cam_id = getattr(record, "camera_id", None)
            if self.cb_total <= 3:
                # region agent log
                _dbg_log(
                    f"cb_{int(time.time() * 1000)}",
                    "H16",
                    "real_time_et_cv_edge_grid_lookup.py:ETObserver.on_image_received",
                    "Callback entry",
                    {
                        "cb_total": int(self.cb_total),
                        "camera_id": str(cam_id),
                        "image_shape": list(image.shape) if hasattr(image, "shape") else None,
                    },
                )
                # endregion
            if cam_id != aria.CameraId.EyeTrack:
                self.cb_non_et += 1
                return
            self.cb_et += 1
            if self.cb_et == 1:
                # region agent log
                _dbg_log(
                    f"cb_{int(time.time() * 1000)}",
                    "H16",
                    "real_time_et_cv_edge_grid_lookup.py:ETObserver.on_image_received",
                    "First EyeTrack callback",
                    {"cb_total": int(self.cb_total), "cb_et": int(self.cb_et)},
                )
                # endregion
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
            # Overlay per-eye confidence breakdown on Edge debug window.
            if edge_dbg is not None:
                # 1) pupil-detection confidence (detector score + source)
                lp_score = centers["left"].get("det_score", np.nan)
                rp_score = centers["right"].get("det_score", np.nan)
                lp_src = str(centers["left"].get("det_source", "none"))
                rp_src = str(centers["right"].get("det_source", "none"))
                lp_txt = "n/a" if not np.isfinite(lp_score) else f"{float(lp_score):.1f}"
                rp_txt = "n/a" if not np.isfinite(rp_score) else f"{float(rp_score):.1f}"

                # 2) gaze-field lookup confidence (bilinear support + final conf/source)
                lbil = model_dbg.get("left_bilinear_conf", np.nan)
                rbil = model_dbg.get("right_bilinear_conf", np.nan)
                llkup = model_dbg.get("left_lookup_conf", np.nan)
                rlkup = model_dbg.get("right_lookup_conf", np.nan)
                lfloor = model_dbg.get("left_conf_floor", np.nan)
                rfloor = model_dbg.get("right_conf_floor", np.nan)
                lsrc = str(model_dbg.get("left_lookup_source", "none"))
                rsrc = str(model_dbg.get("right_lookup_source", "none"))

                lbil_txt = "n/a" if not np.isfinite(lbil) else f"{float(lbil):.2f}"
                rbil_txt = "n/a" if not np.isfinite(rbil) else f"{float(rbil):.2f}"
                llkup_txt = "n/a" if not np.isfinite(llkup) else f"{float(llkup):.2f}"
                rlkup_txt = "n/a" if not np.isfinite(rlkup) else f"{float(rlkup):.2f}"
                lfloor_txt = "n/a" if not np.isfinite(lfloor) else f"{float(lfloor):.2f}"
                rfloor_txt = "n/a" if not np.isfinite(rfloor) else f"{float(rfloor):.2f}"

                p_thr = float(getattr(self.tracker, "rescue_score_thresh", np.nan))
                fb_thr = float(p_thr * 1.15) if np.isfinite(p_thr) else np.nan
                edge_thr = float(getattr(self.tracker, "min_edge_density", np.nan))
                p_thr_txt = "n/a" if not np.isfinite(p_thr) else f"{p_thr:.1f}"
                fb_thr_txt = "n/a" if not np.isfinite(fb_thr) else f"{fb_thr:.1f}"
                edge_thr_txt = "n/a" if not np.isfinite(edge_thr) else f"{edge_thr:.2f}"

                h = int(edge_dbg.shape[0]) if hasattr(edge_dbg, "shape") else 0
                y0 = max(18, h - 62)
                lines = [
                    f"pupil score L/R: {lp_txt}({lp_src}) / {rp_txt}({rp_src}) | thr base/fb: {p_thr_txt}/{fb_thr_txt} edge>={edge_thr_txt}",
                    f"lookup bilinear conf L/R: {lbil_txt} / {rbil_txt} | floor L/R: {lfloor_txt} / {rfloor_txt}",
                    f"lookup final conf L/R: {llkup_txt}({lsrc}) / {rlkup_txt}({rsrc})",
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
                print(f"[Pupil-CV] L=({l['cx_img']},{l['cy_img']}) area={l['area']} | R=({r['cx_img']},{r['cy_img']}) area={r['area']}")
                if yaw_pitch is not None:
                    details = ", ".join([f"{n}: yaw={yy:.2f} pitch={pp:.2f} conf={cc:.2f}" for n, yy, pp, cc in eye_preds])
                    dbg = self.grid_model.debug_state()
                    print(
                        f"[Gaze-grid] yaw={yaw_pitch[0]:.2f} deg, pitch={yaw_pitch[1]:.2f} deg | {details} | "
                        f"mode(L/R)=({dbg['left_mode']}/{dbg['right_mode']}) lock(L/R)=({dbg['left_mode_locked']}/{dbg['right_mode_locked']}) "
                        f"alpha(L/R)=({dbg['left_alpha']:.2f}/{dbg['right_alpha']:.2f}) fuse={dbg['fuse_mode']} "
                        f"disagree={dbg['eyes_disagree']} (yaw_gap={dbg['yaw_gap']:.2f}, pitch_gap={dbg['pitch_gap']:.2f})"
                    )
                else:
                    print("[Gaze-grid] yaw/pitch unavailable")
        except Exception as e:
            # region agent log
            _dbg_log(
                f"cb_{int(time.time() * 1000)}",
                "H15",
                "real_time_et_cv_edge_grid_lookup.py:ETObserver.on_image_received",
                "Callback exception",
                {
                    "error": str(e),
                    "error_type": type(e).__name__,
                    "traceback_tail": traceback.format_exc().splitlines()[-4:],
                },
            )
            # endregion
            print(f"[CallbackError] {type(e).__name__}: {e}")

    def get_latest(self):
        with self._lock:
            et = None if self.last_et_frame is None else self.last_et_frame.copy()
            ed = None if self.last_edge_frame is None else self.last_edge_frame.copy()
            pl = None if self.last_plot is None else self.last_plot.copy()
        return et, ed, pl

    def dump_logs_and_scatter(self, outdir: str, prefix: str, hampel_window: int, hampel_sigma: float, median_window: int):
        os.makedirs(outdir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        csv_raw = os.path.join(outdir, f"{prefix}_{stamp}_raw.csv")
        csv_filt = os.path.join(outdir, f"{prefix}_{stamp}_filtered.csv")
        scatter_raw = os.path.join(outdir, f"{prefix}_{stamp}_raw_scatter.png")
        scatter_filt = os.path.join(outdir, f"{prefix}_{stamp}_filtered_scatter.png")
        scatter_query_raw = os.path.join(outdir, f"{prefix}_{stamp}_query_raw_scatter.png")
        scatter_query_filt = os.path.join(outdir, f"{prefix}_{stamp}_query_filtered_scatter.png")

        with self._lock:
            rows = [dict(r) for r in self.logs]
        if len(rows) == 0:
            return

        max_frame = max(int(r["frame_idx"]) for r in rows)
        n = max_frame + 1
        tracks = {}
        query_tracks = {}
        for eye in ("left", "right"):
            x = np.full(n, np.nan, dtype=np.float64)
            y = np.full(n, np.nan, dtype=np.float64)
            qx = np.full(n, np.nan, dtype=np.float64)
            qy = np.full(n, np.nan, dtype=np.float64)
            for r in rows:
                if r["eye"] != eye:
                    continue
                fi = int(r["frame_idx"])
                if r["cx_img"] is not None and r["cy_img"] is not None:
                    x[fi] = float(r["cx_img"])
                    y[fi] = float(r["cy_img"])
                if r.get("cx_query") is not None and r.get("cy_query") is not None:
                    qx[fi] = float(r["cx_query"])
                    qy[fi] = float(r["cy_query"])
            x = _hampel_1d(x, window=hampel_window, n_sigma=hampel_sigma)
            y = _hampel_1d(y, window=hampel_window, n_sigma=hampel_sigma)
            x = _median_smooth_1d(x, window=median_window)
            y = _median_smooth_1d(y, window=median_window)
            qx = _hampel_1d(qx, window=hampel_window, n_sigma=hampel_sigma)
            qy = _hampel_1d(qy, window=hampel_window, n_sigma=hampel_sigma)
            qx = _median_smooth_1d(qx, window=median_window)
            qy = _median_smooth_1d(qy, window=median_window)
            tracks[eye] = {"x": x, "y": y}
            query_tracks[eye] = {"x": qx, "y": qy}

        for r in rows:
            fi = int(r["frame_idx"])
            eye = r["eye"]
            cx = tracks[eye]["x"][fi]
            cy = tracks[eye]["y"][fi]
            qx = query_tracks[eye]["x"][fi]
            qy = query_tracks[eye]["y"][fi]
            r["cx_filtered"] = None if not np.isfinite(cx) else float(cx)
            r["cy_filtered"] = None if not np.isfinite(cy) else float(cy)
            r["cx_query_filtered"] = None if not np.isfinite(qx) else float(qx)
            r["cy_query_filtered"] = None if not np.isfinite(qy) else float(qy)

        fields = [
            "frame_idx", "ts_ns", "eye",
            "cx_img", "cy_img", "cx_query", "cy_query",
            "area", "yaw_deg", "pitch_deg", "conf",
            "coord_map_mode", "coord_map_mode_locked", "coord_adapt_alpha", "coord_adapt_n",
            "fuse_mode", "eyes_disagree", "yaw_gap", "pitch_gap",
            "cx_filtered", "cy_filtered", "cx_query_filtered", "cy_query_filtered",
        ]
        with open(csv_raw, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow(r)
        with open(csv_filt, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                rr = dict(r)
                rr["cx_img"] = rr["cx_filtered"]
                rr["cy_img"] = rr["cy_filtered"]
                w.writerow(rr)

        _plot_eye_scatter(rows, scatter_raw, use_filtered=False, space="img")
        _plot_eye_scatter(rows, scatter_filt, use_filtered=True, space="img")
        _plot_eye_scatter(rows, scatter_query_raw, use_filtered=False, space="query")
        _plot_eye_scatter(rows, scatter_query_filt, use_filtered=True, space="query")
        print(f"[Debug] saved raw points csv: {csv_raw}")
        print(f"[Debug] saved filtered points csv: {csv_filt}")
        print(f"[Debug] saved raw scatter: {scatter_raw}")
        print(f"[Debug] saved filtered scatter: {scatter_filt}")
        print(f"[Debug] saved query raw scatter: {scatter_query_raw}")
        print(f"[Debug] saved query filtered scatter: {scatter_query_filt}")


def parse_args():
    p = argparse.ArgumentParser(description="Real-time ET gaze via OpenCV edge-based pupil detection + grid lookup.")
    p.add_argument("--interface", dest="streaming_interface", type=str, required=True, choices=["usb", "wifi"])
    p.add_argument("--profile", dest="profile_name", type=str, default="profile18")
    p.add_argument("--device-ip", type=str, default=None)
    p.add_argument("--update_iptables", default=False, action="store_true")
    p.add_argument("--min-pupil-area", type=float, default=80.0)
    p.add_argument("--max-pupil-area", type=float, default=12000.0)
    p.add_argument("--canny-low", type=int, default=35)
    p.add_argument("--canny-high", type=int, default=110)
    p.add_argument("--roi-top-ratio", type=float, default=0.72)
    p.add_argument("--dark-percentile", type=float, default=15.0)
    p.add_argument("--track-radius-px", type=float, default=120.0)
    p.add_argument("--smooth-alpha", type=float, default=0.65)
    p.add_argument("--hold-frames", type=int, default=0)
    p.add_argument("--max-jump-px", type=float, default=40.0)
    p.add_argument("--min-edge-density", type=float, default=2.0)
    p.add_argument("--rescue-score-thresh", type=float, default=120.0)
    p.add_argument("--fallback-delta", type=int, default=18)
    p.add_argument(
        "--primary-output-score-thresh",
        type=float,
        default=450.0,
        help="Minimum score for a primary pupil detection to be emitted as a trajectory point.",
    )
    p.add_argument(
        "--allow-fallback-output",
        action="store_true",
        help="Allow fallback detections to be emitted as pupil trajectory points.",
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
        default="data/P01_16lines/gaze_vis3/adaptive_convolution_results/left_adaptive_conv_grid_rawcoord.npz",
    )
    p.add_argument(
        "--right-grid-npz",
        type=str,
        default="data/P01_16lines/gaze_vis3/adaptive_convolution_results/right_adaptive_conv_grid_rawcoord.npz",
    )
    p.add_argument("--print-every", type=int, default=1)
    p.add_argument("--plot-every", type=int, default=3)
    p.add_argument("--log-outdir", type=str, default=os.path.join(THIS_DIR, "debug_logs"))
    p.add_argument("--log-prefix", type=str, default="et_cv_edge_grid_lookup")
    p.add_argument(
        "--coord-map-mode",
        type=str,
        default="auto",
        choices=["auto", "raw", "full_linear", "eye_linear"],
        help="Map live pupil coordinates into grid coordinate space.",
    )
    p.add_argument(
        "--disable-adaptive-align",
        action="store_true",
        help="Disable online shift/scale alignment between live and calibration coordinates.",
    )
    p.add_argument("--adapt-beta", type=float, default=0.020)
    p.add_argument("--adapt-min-samples", type=int, default=40)
    p.add_argument("--adapt-blend", type=float, default=0.45)
    p.add_argument("--adapt-scale-min", type=float, default=0.85)
    p.add_argument("--adapt-scale-max", type=float, default=1.20)
    p.add_argument("--adapt-shift-max-ratio", type=float, default=0.15)
    p.add_argument("--adapt-live-sigma-floor-ratio", type=float, default=0.05)
    p.add_argument("--support-core-percentile", type=float, default=60.0)
    p.add_argument("--min-support-percentile", type=float, default=8.0)
    p.add_argument("--nearest-support-percentile", type=float, default=35.0)
    p.add_argument("--nearest-max-sigma", type=float, default=3.5)
    p.add_argument("--auto-map-switch-penalty", type=float, default=0.55)
    p.add_argument("--auto-map-lock-after", type=int, default=80)
    p.add_argument("--eye-disagree-yaw-thresh", type=float, default=10.0)
    p.add_argument("--eye-disagree-pitch-thresh", type=float, default=6.0)
    p.add_argument(
        "--eye-disagree-policy",
        type=str,
        choices=["best_conf", "prev_consistent"],
        default="best_conf",
        help="How to fuse left/right when their gaze estimates disagree strongly.",
    )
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
    # Preflight: stale on-device recording can block start_streaming with error (9).
    try:
        rec_mgr = device.recording_manager
        rec_state = rec_mgr.recording_state
        # region agent log
        _dbg_log(
            f"main_{int(time.time() * 1000)}",
            "H18",
            "real_time_et_cv_edge_grid_lookup.py:main",
            "Recording preflight state",
            {"recording_state": str(rec_state)},
        )
        # endregion
        if rec_state == aria.RecordingState.Recording:
            rec_mgr.stop_recording()
            # region agent log
            _dbg_log(
                f"main_{int(time.time() * 1000)}",
                "H18",
                "real_time_et_cv_edge_grid_lookup.py:main",
                "Stopped active recording before streaming",
                {},
            )
            # endregion
    except Exception:
        pass

    streaming_manager = device.streaming_manager
    streaming_client = streaming_manager.streaming_client

    def _apply_streaming_config(sm):
        cfg = aria.StreamingConfig()
        cfg.profile_name = args.profile_name
        if args.streaming_interface == "usb":
            cfg.streaming_interface = aria.StreamingInterface.Usb
        cfg.security_options.use_ephemeral_certs = True
        sm.streaming_config = cfg

    _apply_streaming_config(streaming_manager)

    print(f"Starting streaming with profile '{args.profile_name}' over {args.streaming_interface.upper()}...")
    try:
        streaming_manager.start_streaming()
    except RuntimeError as e:
        # region agent log
        _dbg_log(
            f"main_{int(time.time() * 1000)}",
            "H18",
            "real_time_et_cv_edge_grid_lookup.py:main",
            "start_streaming failed; retry after stop_streaming",
            {
                "error": str(e),
                "streaming_state_before_retry": str(streaming_manager.streaming_state),
                "profile": args.profile_name,
                "interface": args.streaming_interface,
            },
        )
        # endregion
        try:
            streaming_manager.stop_streaming()
        except Exception:
            pass
        try:
            streaming_manager.start_streaming()
        except RuntimeError as e2:
            # region agent log
            _dbg_log(
                f"main_{int(time.time() * 1000)}",
                "H18",
                "real_time_et_cv_edge_grid_lookup.py:main",
                "start_streaming retry failed; reconnecting device",
                {
                    "error": str(e2),
                    "streaming_state_before_reconnect": str(streaming_manager.streaming_state),
                },
            )
            # endregion
            try:
                device_client.disconnect(device)
            except Exception:
                pass
            print("Reconnecting device after streaming start failure...")
            device = device_client.connect()
            streaming_manager = device.streaming_manager
            streaming_client = streaming_manager.streaming_client
            _apply_streaming_config(streaming_manager)
            streaming_manager.start_streaming()
    print(f"Streaming state: {streaming_manager.streaming_state}")

    tracker = EdgePupilTracker(
        min_pupil_area=args.min_pupil_area,
        max_pupil_area=args.max_pupil_area,
        canny_low=args.canny_low,
        canny_high=args.canny_high,
        roi_top_ratio=args.roi_top_ratio,
        dark_percentile=args.dark_percentile,
        track_radius_px=args.track_radius_px,
        smooth_alpha=args.smooth_alpha,
        hold_frames=args.hold_frames,
        max_jump_px=args.max_jump_px,
        min_edge_density=args.min_edge_density,
        rescue_score_thresh=args.rescue_score_thresh,
        fallback_delta=args.fallback_delta,
        primary_output_score_thresh=args.primary_output_score_thresh,
        allow_fallback_output=args.allow_fallback_output,
        left_x_min_ratio=args.left_x_min_ratio,
        left_x_max_ratio=args.left_x_max_ratio,
        right_x_min_ratio=args.right_x_min_ratio,
        right_x_max_ratio=args.right_x_max_ratio,
        y_min_ratio=args.y_min_ratio,
        y_max_ratio=args.y_max_ratio,
    )
    grid_model = GridLookupModel(
        args.left_grid_npz,
        args.right_grid_npz,
        coord_map_mode=args.coord_map_mode,
        adaptive_align=not args.disable_adaptive_align,
        adapt_beta=args.adapt_beta,
        adapt_min_samples=args.adapt_min_samples,
        adapt_blend=args.adapt_blend,
        adapt_scale_min=args.adapt_scale_min,
        adapt_scale_max=args.adapt_scale_max,
        adapt_shift_max_ratio=args.adapt_shift_max_ratio,
        adapt_live_sigma_floor_ratio=args.adapt_live_sigma_floor_ratio,
        support_core_percentile=args.support_core_percentile,
        min_support_percentile=args.min_support_percentile,
        nearest_support_percentile=args.nearest_support_percentile,
        nearest_max_sigma=args.nearest_max_sigma,
        auto_map_switch_penalty=args.auto_map_switch_penalty,
        auto_map_lock_after=args.auto_map_lock_after,
        eye_disagree_yaw_thresh=args.eye_disagree_yaw_thresh,
        eye_disagree_pitch_thresh=args.eye_disagree_pitch_thresh,
        eye_disagree_policy=args.eye_disagree_policy,
    )
    observer = ETObserver(tracker, grid_model, print_every=args.print_every, plot_every=args.plot_every)

    streaming_client.set_streaming_client_observer(observer)
    config = streaming_client.subscription_config
    config.subscriber_data_type = aria.StreamingDataType.EyeTrack
    streaming_client.subscription_config = config
    streaming_client.subscribe()
    print("Now streaming. Press ESC or Ctrl-C to stop.")

    cv2.namedWindow("EyeTrack (CV edge pupil)", cv2.WINDOW_NORMAL)
    cv2.namedWindow("EyeTrack (Edge debug)", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Gaze Vector (grid lookup)", cv2.WINDOW_NORMAL)
    try:
        last_diag_ts = time.time()
        while True:
            et, ed, pl = observer.get_latest()
            if et is not None:
                cv2.imshow("EyeTrack (CV edge pupil)", et)
            if ed is not None:
                cv2.imshow("EyeTrack (Edge debug)", ed)
            if pl is not None:
                cv2.imshow("Gaze Vector (grid lookup)", pl)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            now_ts = time.time()
            if now_ts - last_diag_ts > 3.0:
                # region agent log
                _dbg_log(
                    f"main_{int(now_ts * 1000)}",
                    "H16",
                    "real_time_et_cv_edge_grid_lookup.py:main",
                    "Main loop callback counters",
                    {
                        "cb_total": int(observer.cb_total),
                        "cb_et": int(observer.cb_et),
                        "cb_non_et": int(observer.cb_non_et),
                        "frame_count": int(observer.frame_count),
                    },
                )
                # endregion
                last_diag_ts = now_ts
            time.sleep(0.005)
    except KeyboardInterrupt:
        print("\nKeyboard interrupt received. Stopping streaming...")
    finally:
        observer.dump_logs_and_scatter(
            outdir=args.log_outdir,
            prefix=args.log_prefix,
            hampel_window=args.hampel_window,
            hampel_sigma=args.hampel_sigma,
            median_window=args.median_window,
        )
        print("Unsubscribing from streaming client...")
        streaming_client.unsubscribe()
        print("Stopping streaming manager...")
        streaming_manager.stop_streaming()
        print("Disconnecting device...")
        device_client.disconnect(device)
        print("Done.")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

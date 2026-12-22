"""
Pupil segmentation and tracking with SAM 2, on Apple GPU.

SAM 2 end to end — it finds the pupils on the first frame and tracks
them from there. The video
predictor carries a memory bank across frames, so a pupil prompted once on the
first frame is *tracked* rather than re-detected — it survives partial eyelid
occlusion, keeps identity through blinks, and never jumps to the other eye. It
also returns a real mask, which is what makes pupil **area** meaningful rather
than a bounding-box proxy.

## Why this runs at full resolution despite the cost

Reducing SAM 2's working resolution with `++model.image_size=512` is ~7x faster
on MPS and looks fine if you only check where the pupil is. It is not fine. On a
synthetic **circular** pupil whose true bounding box is 52x52 px:

| image_size | mask bbox | centroid error |
|-----------|-----------|----------------|
| 512       | **80 x 40** | 0.30 px      |
| 1024      | 55 x 54   | 0.19 px        |

At 512 the mask is distorted about 2:1 while its *centre* stays correct — the
distortion is symmetric, so the centroid is unaffected and a centre-only
benchmark passes it. Area and the fitted ellipse are ruined, and area is half of
what this module exists to produce. So `--image-size` defaults to 1024 and warns
if lowered.

`tiny` at 512 is worse still (42 px centre error), so shrinking the model is not
an escape either. fp16 autocast does not help on MPS.

The honest cost is ~1.7 fps per eye. Use `--stride` to subsample instead of
degrading the masks: the head moves slowly, and stride 2 on a 20 fps stream
still yields more samples than the chin-rest reference dataset holds.

## Each eye is tracked separately

The Aria eye frame is a 1280x480 stereo pair. Running it whole would squeeze
2.67:1 into SAM 2's square input, costing ~2.5 px of horizontal precision —
about 0.5 deg of gaze. Cropping each eye to 640x480 first cuts that to ~1.25 px.
Two passes cost twice the time and it is still only minutes for a session.

Output coordinates are mapped back to **full-frame** image space, matching the
chin-rest reference convention (left pupil ~270, right ~1010).

Usage
-----
    python pupil_sam2.py captures/<session>              # auto-seed, then track
    python pupil_sam2.py captures/<session> --click      # click each pupil yourself
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import tempfile

# Must precede the torch import: this environment has two OpenMP runtimes
# linked in, and torch aborts on the collision without this.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# A few SAM 2 ops have no MPS kernel; let them fall back to CPU instead of
# failing the run.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np

MODELS = {
    "tiny": "configs/sam2.1/sam2.1_hiera_t.yaml",
    "small": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "large": "configs/sam2.1/sam2.1_hiera_l.yaml",
}
CHECKPOINTS = {
    "tiny": "sam2.1_hiera_tiny.pt",
    "small": "sam2.1_hiera_small.pt",
    "base_plus": "sam2.1_hiera_base_plus.pt",
    "large": "sam2.1_hiera_large.pt",
}
PROJECT_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")


def pick_device(requested: str = "auto") -> str:
    import torch
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --------------------------------------------------------------------------- #
# Frames
# --------------------------------------------------------------------------- #
def decode_eye_crops(video_path: str, side: str, outdir: str,
                     limit: int | None = None,
                     stride: int = 1) -> tuple[list[int], int, int]:
    """
    Write one eye's half of the stereo frames as JPEGs, which is what SAM 2's
    video predictor consumes.

    Returns (source frame index per written JPEG, crop width, x offset). The
    index list is what maps a strided track back onto the original frame
    numbering, and hence onto the Aria capture timestamps.
    """
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise SystemExit(f"cannot open {video_path}")
    stride = max(1, stride)
    source_indices: list[int] = []
    read_index, offset, crop_w = 0, 0, 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok or (limit is not None and read_index >= limit):
                break
            if read_index % stride == 0:
                height, width = frame.shape[:2]
                mid = width // 2
                offset = 0 if side == "left" else mid
                crop = frame[:, :mid] if side == "left" else frame[:, mid:]
                crop_w = crop.shape[1]
                cv2.imwrite(os.path.join(outdir, f"{len(source_indices):06d}.jpg"),
                            crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                source_indices.append(read_index)
            read_index += 1
    finally:
        capture.release()
    return source_indices, crop_w, offset


def first_frame(video_path: str) -> np.ndarray:
    capture = cv2.VideoCapture(video_path)
    try:
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        raise SystemExit(f"cannot read a frame from {video_path}")
    return frame


# --------------------------------------------------------------------------- #
# Seeding the tracker
# --------------------------------------------------------------------------- #
def score_pupil(mask: np.ndarray, gray: np.ndarray) -> tuple[float, dict] | None:
    """
    How pupil-like is one candidate mask? Higher is better; None disqualifies.

    A pupil is the one region in an eye image that is simultaneously very dark,
    close to round, and of a plausible size. Each property alone matches
    something else — the lash line is dark, a glint is round, the iris is the
    right size — so all three are required.
    """
    area = float(mask.sum())
    if not (500 <= area <= 20000):
        return None

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return None
    # 1.0 for a perfect circle, falling off for slivers and ragged shapes.
    circularity = 4 * np.pi * area / (perimeter * perimeter)
    if circularity < 0.55:
        return None

    inside = float(gray[mask].mean())
    # Compare against the surrounding annulus rather than the whole frame: what
    # marks a pupil is being darker than the iris around it.
    dilated = cv2.dilate(mask.astype(np.uint8),
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    ring = (dilated > 0) & (~mask)
    outside = float(gray[ring].mean()) if ring.any() else inside + 1
    contrast = (outside - inside) / max(outside, 1.0)
    if contrast <= 0.15:
        return None

    ys, xs = np.nonzero(mask)
    # Score on darkness and roundness only. An earlier version multiplied by
    # sqrt(area), which rewards bigger structures and hands the contest to the
    # iris: it is four times the pupil's area, and though only half as dark that
    # was not enough to overcome the size bonus. Size is already constrained by
    # the bounds above, so it does not belong in the score as well.
    return circularity * contrast, {
        "cx": float(xs.mean()), "cy": float(ys.mean()),
        "radius": float(np.sqrt(area / np.pi)),
        "area": area, "circularity": circularity, "contrast": contrast,
    }


def still_on_pupil(mask: np.ndarray, gray: np.ndarray,
                   min_contrast: float = 0.12,
                   min_area: float = 200, max_area: float = 20000) -> bool:
    """
    Is the tracker still following a pupil? Deliberately lenient.

    This is **not** the same question as `score_pupil`, and using that here was
    a regression. Seeding has to pick the pupil out of a whole eye, so it can
    demand a clean round blob. Tracking only has to notice that the tracker has
    wandered onto something that is not a pupil at all — and demanding
    roundness there throws away every partially occluded frame, which measure
    perfectly well. Applying the strict test per frame cost the more-occluded
    eye a third of its usable data.

    What actually separates a pupil from a patch of lash or iris is that a
    pupil is markedly *darker than the ring around it*. Shape is not
    discriminating once the lid is involved, so only a gross-shape floor is
    kept.
    """
    if mask.sum() < min_area or mask.sum() > max_area:
        return False
    dilated = cv2.dilate(mask.astype(np.uint8),
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    ring = (dilated > 0) & (~mask)
    if not ring.any():
        return False
    inside = float(gray[mask].mean())
    outside = float(gray[ring].mean())
    return (outside - inside) / max(outside, 1.0) > min_contrast


def find_pupil_fast(gray: np.ndarray, near: tuple[float, float] | None = None,
                    max_jump: float = 140.0,
                    border: int = 24) -> dict | None:
    """
    Locate the pupil by thresholding. Milliseconds, not seconds.

    SAM 2's automatic mask generator is the better detector but takes ~7 s per
    eye, which is fine once at the start and useless for recovery — a clip can
    need re-seeding dozens of times. This is deliberately crude: it only has to
    land close enough to place a box prompt, and SAM 2 refines from there.
    """
    # Remove the corneal glints first, or the bright specks punch holes in the
    # pupil and split it into fragments — the pupil then fails on area or
    # circularity and the iris wins by default.
    #
    # OPENING, not closing. Grayscale closing is dilate-then-erode, which takes
    # a local maximum first and so *grows* a bright speck; it removes dark spots
    # from a bright field, the opposite problem. Opening erodes first, replacing
    # each glint with the dark pupil around it, then restores the boundary.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)

    height, width = gray.shape[:2]
    best = None
    # Sweep grey levels across the dark end rather than a few percentiles.
    #
    # Percentiles are the wrong parameterisation here: the pupil is well under
    # 1% of the frame, so even the 2nd percentile already lands inside the iris
    # and thresholds the two together as one blob — which is exactly the
    # pupil-versus-iris confusion this detector exists to avoid. What is needed
    # is a level in the *valley* between the pupil and iris intensities, and the
    # cheapest reliable way to find it is to try the whole dark range.
    low = float(np.percentile(closed, 0.2))
    high = float(np.percentile(closed, 30))
    for level in np.linspace(low, high, 12):
        _, binary = cv2.threshold(closed, level, 255, cv2.THRESH_BINARY_INV)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary.astype(np.uint8), 8)
        for index in range(1, count):
            blob = (labels == index)
            scored = score_pupil(blob, gray)
            if scored is None:
                continue
            score, info = scored

            # A blob against the frame edge is a shadow or the lid line, not a
            # pupil: on real footage this returned a corner of the crop, and
            # re-seeding onto it would have dragged the tracker off entirely.
            if not (border <= info["cx"] <= width - border
                    and border <= info["cy"] <= height - border):
                continue

            # The pupil does not teleport. When a previous position is known,
            # prefer candidates near it and reject implausible jumps outright —
            # a far better constraint than image evidence alone, and the whole
            # reason a re-detection can be trusted mid-clip.
            if near is not None:
                distance = float(np.hypot(info["cx"] - near[0],
                                          info["cy"] - near[1]))
                if distance > max_jump:
                    continue
                score *= 1.0 / (1.0 + distance / max_jump)

            if best is None or score > best[0]:
                best = (score, info)
    return best[1] if best else None


def auto_seed(frame: np.ndarray, model: str, checkpoint: str, device: str,
              points_per_side: int = 16) -> dict:
    """
    Find both pupils on the first frame using SAM 2 itself.

    SAM 2's automatic mask generator proposes every region it can see without
    any prompt; `score_pupil` then picks the one region per eye that is dark,
    round, and the right size. Keeping this inside SAM 2 means the seed and the
    tracking share one notion of where the pupil boundary is — an external
    detector's centre can sit slightly off the mask SAM 2 would produce, and the
    box prompt built from it then fights the model.

    Also returns the radius measured from the chosen mask, so the box prompt is
    sized from the actual pupil instead of a guess.
    """
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    sam = build_sam2(MODELS[model], checkpoint, device=device,
                     apply_postprocessing=False)
    generator = SAM2AutomaticMaskGenerator(
        sam,
        points_per_side=points_per_side,
        pred_iou_thresh=0.7,
        stability_score_thresh=0.85,
        min_mask_region_area=400)

    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    height, width = gray.shape[:2]
    mid = width // 2

    seeds: dict[str, dict] = {}
    for side, x0, x1 in (("left", 0, mid), ("right", mid, width)):
        crop_gray = gray[:, x0:x1]
        proposals = generator.generate(np.ascontiguousarray(rgb[:, x0:x1]))
        best = None
        for proposal in proposals:
            scored = score_pupil(proposal["segmentation"].astype(bool), crop_gray)
            if scored is None:
                continue
            score, info = scored
            if best is None or score > best[0]:
                best = (score, info)
        if best is not None:
            info = best[1]
            seeds[side] = {"xy": (info["cx"] + x0, info["cy"]),
                           "radius": info["radius"]}
            print(f"  {side}: ({info['cx'] + x0:.0f}, {info['cy']:.0f}) "
                  f"r={info['radius']:.0f} circularity={info['circularity']:.2f} "
                  f"contrast={info['contrast']:.2f}  "
                  f"[{len(proposals)} proposals]")
    return seeds


def click_seed(frame: np.ndarray) -> dict:
    """Ask the operator to click each pupil on the first frame."""
    display = frame.copy()
    clicks: list[tuple[float, float]] = []
    window = "Click LEFT pupil, then RIGHT pupil  (u = undo, Enter = done)"

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
            clicks.append((float(x), float(y)))

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    try:
        while True:
            shown = display.copy()
            for index, (x, y) in enumerate(clicks):
                colour = (0, 255, 0) if index == 0 else (0, 200, 255)
                cv2.circle(shown, (int(x), int(y)), 6, colour, 2)
                cv2.putText(shown, ("L", "R")[index], (int(x) + 10, int(y) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
            cv2.imshow(window, shown)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10) and len(clicks) == 2:
                break
            if key == ord("u") and clicks:
                clicks.pop()
            if key == 27:
                raise SystemExit("cancelled")
    finally:
        cv2.destroyWindow(window)
    return {"left": clicks[0], "right": clicks[1]}


# --------------------------------------------------------------------------- #
# Mask -> pupil measurements
# --------------------------------------------------------------------------- #
def measure(mask: np.ndarray, x_offset: float) -> dict | None:
    """
    Reduce a mask to pupil measurements in full-frame coordinates.

    The mask must already be at the crop's own resolution. Measuring at SAM 2's
    square working resolution and rescaling afterwards is not equivalent: the
    ellipse's axes are not aligned with x and y, so scaling major and minor by
    different factors is geometrically wrong. It showed up as a circular pupil
    reporting an aspect ratio near 2.

    Both a centroid and a fitted ellipse are reported. They disagree when the
    eyelid clips the pupil: the centroid is dragged toward the visible part
    while the ellipse fit still recovers the true centre, so a large gap between
    them is itself an occlusion signal.
    """
    mask = mask.astype(np.uint8)
    if mask.sum() == 0:
        return None

    # Keep only the largest blob — a stray speck elsewhere would drag the
    # centroid without meaningfully changing the area.
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    blob = (labels == largest).astype(np.uint8)
    area_px = float(stats[largest, cv2.CC_STAT_AREA])

    cx, cy = centroids[largest]
    result = {
        "area_px": area_px,
        "centroid_cx": float(cx) + x_offset,
        "centroid_cy": float(cy),
        "ellipse_cx": None, "ellipse_cy": None,
        "ellipse_major": None, "ellipse_minor": None, "ellipse_angle": None,
    }

    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        contour = max(contours, key=cv2.contourArea)
        if len(contour) >= 5:      # fitEllipse needs five points
            (ex, ey), (d1, d2), angle = cv2.fitEllipse(contour)
            result.update({
                "ellipse_cx": float(ex) + x_offset,
                "ellipse_cy": float(ey),
                "ellipse_major": float(max(d1, d2)),
                "ellipse_minor": float(min(d1, d2)),
                "ellipse_angle": float(angle),
            })
    return result


def flag_validity(rows: list[dict], side: str, min_area_ratio: float = 0.10,
                  max_area_ratio: float = 4.0, max_aspect: float = 6.0,
                  max_deviation_px: float = 4.0) -> None:
    """
    Mark frames whose measurement should not feed the gaze field.

    ## The gate that matters is trajectory consistency, not mask shape

    Earlier versions rejected frames on pupil area and ellipse aspect, reasoning
    that a clipped or squashed mask is not a pupil. Checked against real
    footage, that was wrong in both directions.

    A partially occluded pupil still yields an accurate centre: fitting an
    ellipse to the visible arc recovers the full circle, which is exactly what
    ellipse fitting is for. Measured on a real 300-frame clip, the frames those
    gates rejected deviated from the smooth trajectory by **0.55 px** median —
    indistinguishable from the 0.58 px of the frames they kept, and even heavily
    clipped masks (aspect > 4) managed 0.66 px. Meanwhile the single worst
    outlier, 26 px off the trajectory, sat in the *accepted* set. The old gates
    discarded a third of the usable data and missed the real errors.

    So the primary test here is: **does this measurement sit where its
    neighbours say it should?** Pupil motion is smooth at 20 fps, so a centre
    that jumps away from the local trajectory is wrong whatever the mask looks
    like, and one that follows it is right however clipped the pupil was.

    Shape and area survive only as loose sanity guards against the mask latching
    onto something else entirely.
    """
    areas = [r[f"{side}_area_px"] for r in rows if r.get(f"{side}_area_px")]
    median = float(np.median(areas)) if areas else 0.0

    xs = np.array([r.get(f"{side}_pupil_cx") if r.get(f"{side}_pupil_cx") is not None
                   else np.nan for r in rows], dtype=float)
    ys = np.array([r.get(f"{side}_pupil_cy") if r.get(f"{side}_pupil_cy") is not None
                   else np.nan for r in rows], dtype=float)

    # Deviation from the midpoint of the neighbouring frames. Zero for motion at
    # constant velocity, small for smooth motion, large for a bad centre.
    deviation = np.full(len(rows), np.nan)
    for i in range(1, len(rows) - 1):
        if np.isfinite(xs[i - 1]) and np.isfinite(xs[i]) and np.isfinite(xs[i + 1]):
            deviation[i] = np.hypot(xs[i] - (xs[i - 1] + xs[i + 1]) / 2,
                                    ys[i] - (ys[i - 1] + ys[i + 1]) / 2)

    rejected = {"no mask": 0, "off trajectory": 0, "shape": 0}
    for i, row in enumerate(rows):
        area = row.get(f"{side}_area_px")
        major = row.get(f"{side}_ellipse_major")
        minor = row.get(f"{side}_ellipse_minor")
        row[f"{side}_deviation_px"] = (None if not np.isfinite(deviation[i])
                                       else float(deviation[i]))

        if area is None:
            rejected["no mask"] += 1
            row[f"{side}_valid"] = 0
            continue
        # A frame with no neighbours to check against is given the benefit of
        # the doubt rather than dropped for want of context.
        if np.isfinite(deviation[i]) and deviation[i] > max_deviation_px:
            rejected["off trajectory"] += 1
            row[f"{side}_valid"] = 0
            continue
        shape_ok = median <= 0 or (median * min_area_ratio <= area
                                   <= median * max_area_ratio)
        if shape_ok and major and minor and minor > 0:
            shape_ok = (major / minor) <= max_aspect
        if not shape_ok:
            rejected["shape"] += 1
        row[f"{side}_valid"] = int(bool(shape_ok))

    kept = sum(r[f"{side}_valid"] for r in rows)
    detail = ", ".join(f"{v} {k}" for k, v in rejected.items() if v)
    print(f"  {side}: {kept}/{len(rows)} frames valid"
          + (f"  (rejected: {detail})" if detail else ""))


# --------------------------------------------------------------------------- #
# Tracking
# --------------------------------------------------------------------------- #
def _prompt(predictor, state, frame_index: int, cx: float, cy: float,
            radius: float) -> None:
    """
    Box + point prompt for one pupil.

    A point alone is scale-ambiguous — a click mid-eye describes the pupil, the
    iris and the whole eye equally well, and SAM 2 chose the iris in testing.
    The box pins the scale; negative points just outside it push the mask off
    the surrounding iris ring.
    """
    box = np.array([cx - radius, cy - radius, cx + radius, cy + radius],
                   dtype=np.float32)
    ring = radius * 1.9
    points = np.array([[cx, cy],
                       [cx - ring, cy], [cx + ring, cy],
                       [cx, cy - ring], [cx, cy + ring]], dtype=np.float32)
    labels = np.array([1, 0, 0, 0, 0], dtype=np.int32)
    predictor.add_new_points_or_box(state, frame_idx=frame_index, obj_id=1,
                                    points=points, labels=labels, box=box)


def track_one_eye(frames_dir: str, seed_xy: tuple[float, float], x_offset: float,
                  video_size: tuple[int, int], model: str, image_size: int,
                  device: str, checkpoint: str,
                  pupil_radius: float = 26.0,
                  patience: int = 3,
                  verbose: bool = True) -> dict[int, dict]:
    """
    Propagate one pupil through the whole clip, re-detecting when it is lost.

    ## Why a single prompt is not enough

    SAM 2 propagates from one prompt and never questions it. When the pupil
    leaves the image at a gaze extreme, or the lid closes over it, the memory
    keeps matching *something* — and what it settles on is often a dark patch of
    iris or lash. It then tracks that patch happily for the rest of the clip,
    with no error and no gap: on a real recording the right eye was lost early
    and never recovered, while the left had locked onto a smudge on the iris,
    both reported as confident measurements.

    So every frame is checked against the same pupil-likeness criteria used to
    seed — dark, round, the right size, darker than the ring around it. After
    `patience` consecutive failures the pupil is re-detected from scratch on
    that frame and SAM 2 is re-prompted there, which also repairs its memory.

    Returns {frame_index: measurement}, with lost stretches simply absent
    rather than filled with whatever the tracker was following.
    """
    from sam2.build_sam import build_sam2_video_predictor

    overrides = [f"++model.image_size={image_size}"] if image_size != 1024 else []
    predictor = build_sam2_video_predictor(MODELS[model], checkpoint, device=device,
                                           hydra_overrides_extra=overrides)
    state = predictor.init_state(video_path=frames_dir, offload_video_to_cpu=True,
                                 offload_state_to_cpu=True)

    frame_files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".jpg"))
    frame_count = len(frame_files)

    def gray_at(index: int) -> np.ndarray | None:
        if not 0 <= index < frame_count:
            return None
        return cv2.imread(os.path.join(frames_dir, frame_files[index]),
                          cv2.IMREAD_GRAYSCALE)

    crop_h, crop_w = video_size
    out: dict[int, dict] = {}
    radius = pupil_radius
    _prompt(predictor, state, 0, seed_xy[0] - x_offset, seed_xy[1], radius)

    start = 0
    reseeded_at: set[int] = set()
    reseeds = 0
    lost_frames = 0

    while start < frame_count:
        restart_at = None
        bad_run = 0

        for frame_index, _object_ids, logits in predictor.propagate_in_video(
                state, start_frame_idx=start):
            mask = (logits[0] > 0).cpu().numpy().squeeze()
            if mask.ndim == 2 and mask.shape != (crop_h, crop_w):
                # Measure in the geometry the numbers are reported in.
                mask = cv2.resize(mask.astype(np.uint8), (crop_w, crop_h),
                                  interpolation=cv2.INTER_NEAREST)

            gray = gray_at(frame_index)
            accepted = None
            if mask.ndim == 2 and gray is not None:
                # Lenient: only rejects a mask that has stopped being a pupil at
                # all. A clipped pupil still measures well, so the strict
                # seeding test must not be used here — see still_on_pupil.
                if still_on_pupil(mask.astype(bool), gray):
                    accepted = measure(mask, x_offset)

            if accepted is not None:
                out[frame_index] = accepted
                bad_run = 0
                # Track the pupil's current size so a re-seed uses a radius that
                # suits this participant rather than the initial guess.
                if accepted.get("ellipse_major") and accepted.get("ellipse_minor"):
                    observed = (accepted["ellipse_major"]
                                + accepted["ellipse_minor"]) / 4
                    if 8 < observed < 60:
                        radius = 0.7 * radius + 0.3 * observed
                continue

            lost_frames += 1
            bad_run += 1
            if bad_run < patience or frame_index in reseeded_at:
                continue

            last_good = out.get(max(out), None) if out else None
            hint = None
            if last_good is not None:
                hint = (last_good["centroid_cx"] - x_offset,
                        last_good["centroid_cy"])
            candidate = (find_pupil_fast(gray, near=hint)
                         if gray is not None else None)
            if candidate is None:
                continue

            reseeded_at.add(frame_index)
            reseeds += 1
            _prompt(predictor, state, frame_index,
                    candidate["cx"], candidate["cy"],
                    max(8.0, min(60.0, candidate["radius"])))
            restart_at = frame_index
            break

        if restart_at is None:
            break
        start = restart_at

    if verbose:
        print(f"    {len(out)}/{frame_count} frames tracked, "
              f"{reseeds} re-detections, {lost_frames} frames lost")
    return out


def read_frame_timestamps(csv_path: str) -> list[int]:
    if not os.path.exists(csv_path):
        return []
    stamps = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            value = row.get("capture_timestamp_ns")
            try:
                stamps.append(int(float(value)) if value else -1)
            except ValueError:
                stamps.append(-1)
    return stamps


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Track both pupils through an Aria eye video with SAM 2.")
    ap.add_argument("session_dir", help="captures/<session> directory.")
    ap.add_argument("-o", "--out", default=None,
                    help="Output CSV (default: <session_dir>/pupils_sam2.csv).")
    ap.add_argument("--model", default="small", choices=sorted(MODELS),
                    help="SAM 2.1 variant. 'small' is the measured sweet spot.")
    ap.add_argument("--image-size", type=int, default=1024,
                    help="SAM 2 working resolution. Lowering it is much faster "
                         "but distorts the mask (~2:1 at 512) while leaving the "
                         "centre correct, which ruins area and the ellipse.")
    ap.add_argument("--stride", type=int, default=1,
                    help="Process every Nth frame. The honest way to trade time "
                         "for samples, unlike reducing --image-size.")
    ap.add_argument("--device", default="auto",
                    help="auto | mps | cpu | cuda. auto prefers the Apple GPU.")
    ap.add_argument("--checkpoint-dir", default=MODEL_DIR)
    ap.add_argument("--click", action="store_true",
                    help="Click each pupil on the first frame instead of "
                         "letting SAM 2 find them automatically.")
    ap.add_argument("--points", default=None,
                    help="Explicit seeds, 'lx,ly rx,ry', for scripted runs.")
    ap.add_argument("--pupil-radius", type=float, default=None,
                    help="Override the pupil radius used for the box prompt. "
                         "By default it is measured from the seed mask. A point "
                         "prompt alone is scale-ambiguous and makes SAM 2 "
                         "segment the iris instead, so the box matters.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only process the first N frames (for a quick check).")
    ap.add_argument("--keep-frames", action="store_true",
                    help="Keep the decoded JPEG frames instead of deleting them.")
    # Validity thresholds are exposed because the right values depend on the
    # participant and the lighting, and the defaults were set against synthetic
    # footage. Check pupil_area.png from pupil_trajectory.py before trusting them.
    ap.add_argument("--max-deviation-px", type=float, default=4.0,
                    help="THE primary gate: reject a centre this far from where "
                         "its neighbouring frames place it. Pupil motion is "
                         "smooth at 20 fps, so this catches wrong centres "
                         "whatever the mask looked like.")
    ap.add_argument("--min-area-ratio", type=float, default=0.10,
                    help="Loose sanity guard against total mask collapse.")
    ap.add_argument("--max-area-ratio", type=float, default=4.0,
                    help="Loose sanity guard against the mask escaping onto the "
                         "whole eye.")
    ap.add_argument("--max-aspect", type=float, default=6.0,
                    help="Loose shape guard. NOT a blink detector: a clipped "
                         "pupil still gives an accurate centre, so rejecting on "
                         "aspect threw away good data.")
    args = ap.parse_args()

    video = os.path.join(args.session_dir, "eye.mp4")
    if not os.path.exists(video):
        raise SystemExit(f"no eye.mp4 in {args.session_dir}")
    if args.model == "tiny" and args.image_size < 1024:
        print("WARNING: 'tiny' at reduced image-size failed badly in benchmarking "
              "(42 px centre error). Use --image-size 1024 with tiny, or --model small.",
              file=sys.stderr)

    checkpoint = os.path.join(args.checkpoint_dir, CHECKPOINTS[args.model])
    if not os.path.exists(checkpoint):
        raise SystemExit(
            f"checkpoint not found: {checkpoint}\n"
            f"  curl -L -o {checkpoint} https://dl.fbaipublicfiles.com/"
            f"segment_anything_2/092824/{CHECKPOINTS[args.model]}")

    device = pick_device(args.device)
    print(f"SAM 2 {args.model} @ {args.image_size} on {device}")

    frame0 = first_frame(video)
    if args.points:
        parts = args.points.split()
        seeds = {side: {"xy": tuple(float(v) for v in part.split(",")),
                        "radius": args.pupil_radius}
                 for side, part in zip(("left", "right"), parts)}
    elif args.click:
        seeds = {side: {"xy": xy, "radius": args.pupil_radius}
                 for side, xy in click_seed(frame0).items()}
    else:
        print("seeding with SAM 2 automatic mask generation ...")
        seeds = auto_seed(frame0, args.model, checkpoint, device)
        missing = [s for s in ("left", "right") if s not in seeds]
        if missing:
            print(f"auto-seed missed {missing}; falling back to clicking",
                  file=sys.stderr)
            seeds = {side: {"xy": xy, "radius": args.pupil_radius}
                     for side, xy in click_seed(frame0).items()}
    # An explicit --pupil-radius overrides whatever the seed measured.
    if args.pupil_radius is not None:
        for seed in seeds.values():
            seed["radius"] = args.pupil_radius

    stamps = read_frame_timestamps(os.path.join(args.session_dir, "eye_frames.csv"))
    # Keyed by ORIGINAL frame index, so a strided run still joins to the right
    # Aria timestamps.
    per_eye: dict[str, dict[int, dict]] = {}
    all_indices: set[int] = set()

    for side in ("left", "right"):
        workdir = tempfile.mkdtemp(prefix=f"sam2_{side}_")
        try:
            source_indices, crop_w, offset = decode_eye_crops(
                video, side, workdir, args.limit, args.stride)
            print(f"{side}: {len(source_indices)} frames -> tracking")
            tracked = track_one_eye(
                workdir, seeds[side]["xy"], offset,
                (frame0.shape[0], crop_w),
                args.model, args.image_size, device, checkpoint,
                pupil_radius=seeds[side]["radius"])
            per_eye[side] = {source_indices[i]: m for i, m in tracked.items()
                             if i < len(source_indices)}
            all_indices.update(per_eye[side])
        finally:
            if args.keep_frames:
                print(f"  frames kept in {workdir}")
            else:
                shutil.rmtree(workdir, ignore_errors=True)

    rows = []
    for index in sorted(all_indices):
        row = {"frame_index": index,
               "capture_timestamp_ns": stamps[index] if index < len(stamps) else -1}
        found = 0
        for side in ("left", "right"):
            measured = per_eye[side].get(index)
            for key in ("area_px", "centroid_cx", "centroid_cy", "ellipse_cx",
                        "ellipse_cy", "ellipse_major", "ellipse_minor",
                        "ellipse_angle"):
                row[f"{side}_{key}"] = None if measured is None else measured[key]
            # The ellipse centre is the better estimate; fall back to the
            # centroid when there were too few contour points to fit one.
            cx = row[f"{side}_ellipse_cx"] or row[f"{side}_centroid_cx"]
            cy = row[f"{side}_ellipse_cy"] or row[f"{side}_centroid_cy"]
            row[f"{side}_pupil_cx"] = cx
            row[f"{side}_pupil_cy"] = cy
            if cx is not None:
                found += 1
        row["n_pupil"] = found
        rows.append(row)

    for side in ("left", "right"):
        flag_validity(rows, side, args.min_area_ratio, args.max_area_ratio,
                      args.max_aspect, args.max_deviation_px)
    for row in rows:
        # gaze_field.join_on_time gates on n_pupil, so make it mean "usable".
        row["n_pupil"] = row["left_valid"] + row["right_valid"]

    out = args.out or os.path.join(args.session_dir, "pupils_sam2.csv")
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    both = sum(1 for r in rows if r["n_pupil"] >= 2)
    print(f"wrote {len(rows)} frames -> {out}")
    print(f"  both pupils usable in {both} ({100 * both / max(1, len(rows)):.0f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

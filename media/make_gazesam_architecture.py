#!/usr/bin/env python3
"""Network-architecture figure for GazeSAM (README).

    pip install numpy matplotlib opencv-python onnxruntime
    python make_gazesam_architecture.py <outdir> [path/to/FastSAM_s_pupil_INT8_320.onnx]

Writes gazesam_architecture.png and gazesam_architecture.pdf. The layer sizes are those
of the released ONNX models (FastSAM-s, i.e. the YOLOv8s-seg architecture, 320 x 320 input).
The prototypes, mask coefficients and mask shown are computed by the released INT8 model on
a synthetic eye image drawn below, so no recorded eye image is used.
"""
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
MODEL = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "gazesam", "models",
                                                          "FastSAM_s_pupil_INT8_320.onnx")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "pdf.fonttype": 42})

INK, MUTED, PANEL, EDGE = "#222222", "#6b6b6b", "#f4f5f7", "#c9ccd2"
INT8, INT8_D, INT8_T = "#5b8fd0", "#3f6fae", "#8fb4e3"      # front, side, top faces
FP32, MASK = "#f08c2e", "#3fc46a"


# ------------------------------------------------------------------ data
def synth_eye(size=320, pupil=(172, 150), r_pupil=26, r_iris=60, seed=0):
    """Synthetic infrared eye crop (grayscale, no recorded data)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.full((size, size), 118, np.float32)
    img -= 30 * np.exp(-(((xx - 160) / 150) ** 2 + ((yy - 165) / 90) ** 2))
    t = (xx - 160) / 135.0
    inside = np.abs(t) < 1
    up = 165 - 70 * np.clip(1 - t ** 2, 0, None) ** 0.85
    lo = 165 + 52 * np.clip(1 - t ** 2, 0, None) ** 1.05
    opening = inside & (yy > up) & (yy < lo)
    d = np.hypot(xx - pupil[0], yy - pupil[1])
    eye = np.full_like(img, 150)
    eye[d < r_iris] = 92 - 10 * (d[d < r_iris] / r_iris)
    eye[d < r_pupil] = 14
    eye[np.hypot(xx - pupil[0] - 12, yy - pupil[1] + 10) < 5] = 250
    img[opening] = eye[opening]
    img[inside & (np.abs(yy - up) < 3)] = 45
    img += rng.normal(0, 4, img.shape)
    return cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (5, 5), 1.4)


def run_gazesam(img):
    """Best candidate of the released model: coefficients, prototypes, mask, box and centroid."""
    sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    x = np.repeat((img.astype(np.float32) / 255.0)[None, None], 3, axis=1)
    out0, out1 = sess.run(None, {sess.get_inputs()[0].name: x})
    pred, proto = out0[0], out1[0]                       # (37, 2100), (32, 80, 80)
    i = int(np.argmax(pred[4]))
    cx, cy, w, h = pred[:4, i]
    coef = pred[5:, i]
    logits = cv2.resize((coef @ proto.reshape(32, -1)).reshape(80, 80), img.shape[::-1])
    prob = 1 / (1 + np.exp(-logits))
    box = np.zeros_like(prob)
    box[int(cy - h / 2):int(cy + h / 2) + 1, int(cx - w / 2):int(cx + w / 2) + 1] = 1
    mask = prob * box >= 0.5
    ys, xs = np.nonzero(mask)
    return coef, proto, mask, (cx, cy, w, h), (xs.mean(), ys.mean())


# ------------------------------------------------------------------ drawing helpers
def panel(ax, x0, y0, x1, y1, title, sub=None):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=PANEL, ec=EDGE, lw=1.0, zorder=0))
    ax.text((x0 + x1) / 2, y1 - 1.3, title, ha="center", va="top", fontsize=11, weight="bold", color=INK)
    if sub:
        ax.text((x0 + x1) / 2, y1 - 3.6, sub, ha="center", va="top", fontsize=8.5, color=MUTED)


def slab(ax, xc, y, w, t):
    """Feature map as a 3D slab: width ~ spatial size, thickness ~ channels. Returns (x0, y0, x1, y1)."""
    dx, dy = 0.35 * w, 0.26 * w
    x0, x1 = xc - w / 2, xc + w / 2
    ax.add_patch(Polygon([(x0, y + t), (x1, y + t), (x1 + dx, y + t + dy), (x0 + dx, y + t + dy)],
                         fc=INT8_T, ec="white", lw=0.6, zorder=3))
    ax.add_patch(Polygon([(x1, y), (x1 + dx, y + dy), (x1 + dx, y + t + dy), (x1, y + t)],
                         fc=INT8_D, ec="white", lw=0.6, zorder=3))
    ax.add_patch(Rectangle((x0, y), w, t, fc=INT8, ec="white", lw=0.6, zorder=3))
    return x0, y, x1 + dx, y + t + dy


def arrow(ax, p, q, color=INK, lw=1.3, style="-|>", rad=0.0, z=4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=10, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def chip(ax, x, y, w, h, text, fc, fs=8.3, tc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.5", fc=fc, ec="none", zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, zorder=4)


def inset(fig, ax, x0, y0, x1, y1):
    """Axes placed at data coordinates of ax."""
    (fx0, fy0), (fx1, fy1) = fig.transFigure.inverted().transform(ax.transData.transform([(x0, y0), (x1, y1)]))
    a = fig.add_axes([fx0, fy0, fx1 - fx0, fy1 - fy0])
    a.set_xticks([]); a.set_yticks([])
    return a


# ------------------------------------------------------------------ figure
def main():
    img = synth_eye()
    coef, proto, mask, (bx, by, bw, bh), (mx, my) = run_gazesam(img)

    W, H = 122.0, 52.0
    fig = plt.figure(figsize=(12.2, 5.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")

    # rows: feature-map levels share a height across backbone, neck and head
    ROW = {"s1": 7.0, "s2": 14.2, "P3": 21.6, "P4": 29.4, "P5": 37.0}
    BB = {"s1": (14.0, 0.7, "160²×32"), "s2": (11.0, 1.0, "80²×64"), "P3": (8.5, 1.4, "40²×128"),
          "P4": (6.6, 1.9, "20²×256"), "P5": (5.0, 2.5, "10²×512")}

    # input
    a = inset(fig, ax, 1.0, 6.0, 13.0, 18.0)
    a.imshow(img, cmap="gray", vmin=0, vmax=255)
    for sp in a.spines.values():
        sp.set_color(EDGE)
    ax.text(7.0, 19.0, "Input", ha="center", va="bottom", fontsize=11, weight="bold", color=INK)
    ax.text(7.0, 5.2, "IR eye crop\n320 × 320", ha="center", va="top", fontsize=9, color=INK)
    arrow(ax, (13.4, 8.2), (21.6, 8.2))

    # backbone
    panel(ax, 15.0, 3.5, 44.0, 46.0, "Backbone", "Conv + C2f blocks, SPPF")
    xb = 30.0
    bb = {}
    for k in ("s1", "s2", "P3", "P4", "P5"):
        w, t, lab = BB[k]
        bb[k] = slab(ax, xb, ROW[k], w, t)
        if k == "s1":
            ax.text(xb, ROW[k] - 0.6, lab, ha="center", va="top", fontsize=8, color=MUTED)
        else:
            ax.text(bb[k][0] - 0.7, ROW[k] + t / 2, lab, ha="right", va="center", fontsize=8, color=MUTED)
    order = ["s1", "s2", "P3", "P4", "P5"]
    for lo, hi in zip(order[:-1], order[1:]):
        arrow(ax, (xb + 1.0, bb[lo][3] + 0.2), (xb + 1.0, ROW[hi] - 0.2), color=MUTED, lw=0.9)
    ax.text(xb + 2.0, (bb["s1"][3] + ROW["s2"]) / 2, "stride 2", ha="left", va="center", fontsize=7.5,
            color=MUTED)

    # neck
    panel(ax, 46.0, 3.5, 67.0, 46.0, "Neck", "PAN-FPN fusion")
    xn = 55.0
    nb = {}
    for k in ("P3", "P4", "P5"):
        w, t, lab = BB[k]
        nb[k] = slab(ax, xn, ROW[k], w, t)
        arrow(ax, (bb[k][2] + 0.3, ROW[k] + t / 2), (nb[k][0] - 0.3, ROW[k] + t / 2), color=INT8_D, lw=1.1)
        ax.text((bb[k][2] + nb[k][0]) / 2 + 0.6, ROW[k] + t / 2 + 0.5, k, ha="center", va="bottom", fontsize=9,
                weight="bold", color=INT8_D)
    for hi, lo in (("P5", "P4"), ("P4", "P3")):
        arrow(ax, (xn - 1.8, ROW[hi] - 0.2), (xn - 1.8, nb[lo][3] + 0.2), color=MUTED, lw=0.9)
        arrow(ax, (xn + 2.6, nb[lo][3] + 0.2), (xn + 2.6, ROW[hi] - 0.2), color=MUTED, lw=0.9)
    ax.text(xn - 2.4, (ROW["P4"] + nb["P3"][3]) / 2, "2× up", ha="right", va="center", fontsize=7.5, color=MUTED)
    ax.text(xn + 3.2, (ROW["P4"] + nb["P3"][3]) / 2, "stride 2", ha="left", va="center", fontsize=7.5,
            color=MUTED)
    ax.text(xn, 10.5, "each level fuses\ncoarse and fine features", ha="center", va="center", fontsize=8,
            color=MUTED)

    # head
    panel(ax, 69.0, 3.5, 101.0, 46.0, "Segmentation head", "decoupled branches at P3, P4, P5")
    hx = 71.0
    for k in ("P3", "P4", "P5"):
        y = ROW[k] + BB[k][1] / 2 - 1.1
        arrow(ax, (nb[k][2] + 0.3, y + 1.1), (hx + 2.4, y + 1.1), color=INT8_D, lw=1.1)
        ax.text(hx + 0.2, y + 2.6, k, ha="left", va="bottom", fontsize=8, weight="bold", color=INT8_D)
        chip(ax, hx + 2.6, y, 6.6, 2.2, "box 4×16", INT8)
        chip(ax, hx + 9.6, y, 6.4, 2.2, "pupil score", INT8, fs=7.8)
        chip(ax, hx + 16.4, y, 6.8, 2.2, "32 coeff.", INT8)
        chip(ax, hx + 23.6, y, 4.0, 2.2, "DFL", "#98a2ad", fs=7.8)
    ax.text(85.0, ROW["P3"] - 2.0, "40² + 20² + 10² = 2,100 candidates", ha="center", fontsize=8, color=MUTED)
    # proto branch
    py = 4.8
    chip(ax, hx + 2.6, py + 7.4, 6.8, 2.2, "Conv 3×3", INT8)
    chip(ax, hx + 2.6, py + 4.2, 6.8, 2.2, "2× up", FP32)
    chip(ax, hx + 2.6, py + 1.0, 6.8, 2.2, "Conv ×2", INT8)
    arrow(ax, (hx + 6.0, py + 7.3), (hx + 6.0, py + 6.5), color=MUTED, lw=0.8)
    arrow(ax, (hx + 6.0, py + 4.1), (hx + 6.0, py + 3.3), color=MUTED, lw=0.8)
    ax.text(hx + 0.2, py + 10.4, "Proto branch (from P3)", ha="left", va="bottom", fontsize=8.5, weight="bold",
            color=INK)
    arrow(ax, (nb["P3"][2] - 1.0, ROW["P3"] - 0.3), (hx + 2.4, py + 8.5), color=INT8_D, lw=1.1, rad=0.2)
    order_k = np.argsort(-np.abs(coef) * proto.reshape(32, -1).std(1))[:8]
    tx0, ty0, ts = hx + 11.0, py + 0.6, 3.6
    for j, kidx in enumerate(order_k):
        r, c = divmod(j, 4)
        x0t, y0t = tx0 + c * (ts + 0.3), ty0 + (1 - r) * (ts + 0.3)
        t = inset(fig, ax, x0t, y0t, x0t + ts, y0t + ts)
        pk = proto[kidx]
        t.imshow(pk, cmap="gray", vmin=np.percentile(pk, 1), vmax=np.percentile(pk, 99))
        for sp in t.spines.values():
            sp.set_color(EDGE); sp.set_linewidth(0.6)
    ax.text(tx0 + 2 * (ts + 0.3) - 0.15, py + 8.6, "32 prototype masks, 80 × 80", ha="center", va="bottom",
            fontsize=8, color=MUTED)
    arrow(ax, (hx + 9.6, py + 2.1), (tx0 - 0.3, py + 2.1), color=MUTED, lw=0.8)

    # mask assembly
    panel(ax, 103.0, 3.5, 121.0, 46.0, "Mask → pupil center", None)
    arrow(ax, (101.0, 33.5), (104.0, 33.5), color=INK)
    arrow(ax, (101.0, 10.0), (104.6, 13.0), color=INK)
    ax.text(112.0, 42.2, "best candidate:\n32 coefficients c", ha="center", va="top", fontsize=8.5, color=INK)
    b = inset(fig, ax, 104.5, 30.5, 119.5, 36.5)
    b.bar(np.arange(32), coef, color=["#444444" if v > 0 else "#a9a9a9" for v in coef], width=0.8)
    b.axhline(0, color=MUTED, lw=0.6)
    b.set_xlim(-1, 32)
    for s in ("top", "right", "left"):
        b.spines[s].set_visible(False)
    b.spines["bottom"].set_visible(False)
    b.patch.set_alpha(0)
    ax.text(112.0, 27.8, "mask = σ(Σ cₖ Pₖ)\ninside the box, ≥ 0.5", ha="center", va="top", fontsize=9, color=INK)
    m = inset(fig, ax, 105.0, 8.0, 119.0, 22.0)
    rgb = np.repeat(img[..., None], 3, axis=2).astype(np.float32)
    rgb[mask] = 0.45 * rgb[mask] + 0.55 * np.array([63, 196, 106])
    cx0 = int(np.clip(bx - 80, 0, img.shape[1] - 160))     # zoom on the pupil
    cy0 = int(np.clip(by - 80, 0, img.shape[0] - 160))
    m.imshow(rgb.astype(np.uint8)[cy0:cy0 + 160, cx0:cx0 + 160])
    m.add_patch(Rectangle((bx - bw / 2 - cx0, by - bh / 2 - cy0), bw, bh, fill=False, ec="#ffd23f", lw=1.2))
    m.plot(mx - cx0, my - cy0, "+", color="white", ms=10, mew=2.0)
    ax.text(105.3, 21.6, "zoom", ha="left", va="top", fontsize=7, color="#eeeeee")
    for s in m.spines.values():
        s.set_color(EDGE)
    ax.text(112.0, 7.4, "pupil center (+) = centroid\n→ GazeField lookup", ha="center", va="top",
            fontsize=8.5, color=INK)

    # legend and titles
    ax.add_patch(Rectangle((15.0, 1.0), 1.6, 1.6, fc=INT8, ec="none"))
    ax.text(17.1, 1.8, "INT8 in the released model: every convolution (per-channel weights, per-tensor activations)",
            va="center", fontsize=8.5, color=INK)
    ax.add_patch(Rectangle((84.0, 1.0), 1.6, 1.6, fc=FP32, ec="none"))
    ax.text(86.1, 1.8, "FP32: proto upsampling, mask assembly", va="center", fontsize=8.5, color=INK)
    ax.text(1.0, 51.0, "GazeSAM network", ha="left", va="top", fontsize=13, weight="bold", color=INK)
    ax.text(1.0, 48.3, "FastSAM-s (YOLOv8s-seg architecture) · 11.8 M parameters · INT8 ONNX 12.3 MB",
            ha="left", va="top", fontsize=8.8, color=MUTED)
    ax.text(121.0, 51.0, "Prototypes, coefficients and mask: released INT8 model\nrun on a synthetic eye image",
            ha="right", va="top", fontsize=8, color=MUTED, style="italic")

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"gazesam_architecture.{ext}"), dpi=200, facecolor="white")
    print("ok", mx, my)


if __name__ == "__main__":
    main()

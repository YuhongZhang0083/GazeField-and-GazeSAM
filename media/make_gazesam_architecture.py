#!/usr/bin/env python3
"""GazeSAM network architecture, drawn as feature-map blocks (README figure).

    pip install numpy matplotlib opencv-python onnxruntime
    python make_gazesam_architecture.py <outdir> [path/to/FastSAM_s_pupil_INT8_320.onnx]

Writes gazesam_architecture.png and gazesam_architecture.pdf. Each block is a feature map of the
released ONNX model (FastSAM-s, i.e. the YOLOv8s-seg architecture, 320 x 320 input): its height
and depth grow with the spatial size and its width with the number of channels (square-root scale).
The prototypes, coefficients and mask are computed by the released INT8 model on a synthetic eye
image drawn below, so no recorded eye image is used.
"""
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
from matplotlib.path import Path
from matplotlib.transforms import Affine2D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
MODEL = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "gazesam", "models",
                                                          "FastSAM_s_pupil_INT8_320.onnx")
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "font.size": 9, "pdf.fonttype": 42})

# PlotNeuralNet colours
CONV, CONV2, SPPF = "#ffcc66", "#ffaa55", "#f07f3c"   # convolution, C2f, SPPF (all INT8)
UP = "#4f86c6"                           # upsampling (FP32)
DET = "#e8a3a3"                          # detection outputs
MASKC = "#9b59b6"                        # mask assembly (FP32)
INK = "#1a1a1a"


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
    """Best candidate of the released model: coefficients, prototypes, mask and centroid."""
    sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    x = np.repeat((img.astype(np.float32) / 255.0)[None, None], 3, axis=1)
    out0, out1 = sess.run(None, {sess.get_inputs()[0].name: x})
    pred, proto = out0[0], out1[0]                       # (37, 2100), (32, 80, 80)
    i = int(np.argmax(pred[4]))
    cx, cy, w, h = pred[:4, i]
    coef = pred[5:, i]
    prob = 1 / (1 + np.exp(-cv2.resize((coef @ proto.reshape(32, -1)).reshape(80, 80), img.shape[::-1])))
    box = np.zeros_like(prob)
    box[int(cy - h / 2):int(cy + h / 2) + 1, int(cx - w / 2):int(cx + w / 2) + 1] = 1
    mask = prob * box >= 0.5
    ys, xs = np.nonzero(mask)
    return coef, proto, mask, (xs.mean(), ys.mean())


# ------------------------------------------------------------------ drawing
def hs(s):           # drawn height of a feature map with spatial size s
    return 0.9 * np.sqrt(s)


def wc(c):           # drawn width of a feature map with c channels
    return 0.21 * np.sqrt(c)


def dvec(h, k=0.42):
    return np.array([k * h, 0.62 * k * h])


def shade(color, f):
    c = np.array(matplotlib.colors.to_rgb(color))
    return tuple(np.clip(c * f if f < 1 else c + (1 - c) * (f - 1), 0, 1))


def box(ax, x, yc, w, h, color, z=3, alpha=0.92):
    """3D block; returns (x_left, y_bottom, x_right_incl_depth, y_top_incl_depth)."""
    dx, dy = dvec(h)
    y0, y1 = yc - h / 2, yc + h / 2
    kw = dict(ec=INK, lw=0.45, alpha=alpha, zorder=z)
    ax.add_patch(Polygon([(x, y1), (x + w, y1), (x + w + dx, y1 + dy), (x + dx, y1 + dy)], fc=shade(color, 1.25), **kw))
    ax.add_patch(Polygon([(x + w, y0), (x + w + dx, y0 + dy), (x + w + dx, y1 + dy), (x + w, y1)], fc=shade(color, 0.78), **kw))
    ax.add_patch(Rectangle((x, y0), w, h, fc=color, **kw))
    return x, y0, x + w + dx, y1 + dy


def stage(ax, x, yc, s, c, parts=((0.4, CONV), (0.6, CONV2))):
    """One block of the network: its parts (fraction of width, colour) side by side."""
    h, w = hs(s), wc(c)
    xx = x
    for frac, col in parts:
        b = box(ax, xx, yc, frac * w, h, col)
        xx += frac * w
    return (x, b[1], b[2], b[3]), x + w


def dims(ax, b, s, c, front_right):
    """Spatial size along the bottom depth edge, channels under the front face."""
    x0, y0 = b[0], b[1]
    dx, dy = dvec(hs(s))
    ang = np.degrees(np.arctan2(dy, dx))
    ax.text(front_right + dx / 2 + 0.25, y0 + dy / 2 - 0.25, f"{s}", ha="center", va="top", fontsize=7.5,
            rotation=ang, rotation_mode="anchor", color=INK)
    ax.text((x0 + front_right) / 2, y0 - 0.4, f"{c}", ha="center", va="top", fontsize=7.5, color=INK)


def plane(ax, img, x, yc, h, k=0.75, cmap="gray", z=3, vmin=None, vmax=None):
    """Image drawn as a slanted plane (width along the depth axis)."""
    dx, dy = dvec(h, k)
    T = Affine2D(np.array([[dx, 0, x], [dy, h, yc - h / 2], [0, 0, 1]])) + ax.transData
    im = ax.imshow(img, extent=(0, 1, 0, 1), cmap=cmap, vmin=vmin, vmax=vmax, zorder=z, interpolation="bilinear")
    im.set_transform(T)
    ax.add_patch(Polygon([(x, yc - h / 2), (x + dx, yc - h / 2 + dy), (x + dx, yc + h / 2 + dy), (x, yc + h / 2)],
                         fill=False, ec=INK, lw=0.5, zorder=z + 0.1))
    return x, yc - h / 2, x + dx, yc + h / 2 + dy


def arrow(ax, p, q, lw=0.8, z=2, color=INK):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=lw, color=color, zorder=z,
                                 shrinkA=0, shrinkB=0))


def skip(ax, x1, y1, x2, y2, level):
    """Concatenation skip drawn above the blocks, with a white halo where lines cross."""
    path = Path([(x1, y1), (x1, level), (x2, level), (x2, y2)])
    a = FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=7, lw=0.75, color="#555555", zorder=1.5)
    a.set_path_effects([pe.Stroke(linewidth=3.2, foreground="white"), pe.Normal()])
    ax.add_patch(a)


def main():
    img = synth_eye()
    coef, proto, mask, (mx, my) = run_gazesam(img)
    S = {"C1": 160, "C2": 80, "C3": 40, "C4": 20, "C5": 10, "U4": 20, "U3": 40, "D4": 20, "D5": 10}
    GAP = 2.0

    fig = plt.figure(figsize=(12.0, 5.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_aspect("equal"); ax.axis("off")

    # ---------------- top row: input, backbone, neck
    yc = 0.0
    inp = plane(ax, img, 0.0, yc, hs(320), k=0.6)
    dxi, dyi = dvec(hs(320), 0.6)
    ax.text(dxi / 2 + 0.25, yc - hs(320) / 2 + dyi / 2 - 0.25, "320", ha="center", va="top", fontsize=7.5,
            rotation=np.degrees(np.arctan2(dyi, dxi)), rotation_mode="anchor")
    ax.text(dxi / 2, yc - hs(320) / 2 - 1.0, "eye crop", ha="center", va="top", fontsize=8.5)
    blocks = {}
    prev = (inp[2] + 0.2, yc)
    x = inp[2] + GAP

    def up_slab(x, s):
        box(ax, x, yc, 0.38, hs(s), UP, alpha=0.85)
        return x + 0.38 + dvec(hs(s))[0]

    CS = ((0.4, CONV), (0.6, CONV2))                 # Conv (stride 2) + C2f
    layers = (("C1", 32, False, ((1.0, CONV),), "Conv"),
              ("C2", 64, False, CS, "Conv\n+ C2f"), ("C3", 128, False, CS, "Conv\n+ C2f"),
              ("C4", 256, False, CS, "Conv\n+ C2f"),
              ("C5", 512, False, ((0.3, CONV), (0.4, CONV2), (0.3, SPPF)), "Conv + C2f\n+ SPPF"),
              ("U4", 256, True, ((1.0, CONV2),), "C2f"), ("U3", 128, True, ((1.0, CONV2),), "C2f"),
              ("D4", 256, False, CS, "Conv\n+ C2f"), ("D5", 512, False, CS, "Conv\n+ C2f"))
    for name, c, upsample, parts, what in layers:
        arrow(ax, prev, (x - 0.15, yc))
        if upsample:
            xe = up_slab(x, S[name])
            ax.text(x + 0.6, yc - hs(S[name]) / 2 - 0.4, "up\n$\\times$2", ha="center", va="top", fontsize=7.5,
                    color=UP, linespacing=0.95)
            arrow(ax, (xe + 0.05, yc), (xe + 0.75, yc), lw=0.6)
            x = xe + 0.9
        b, fr = stage(ax, x, yc, S[name], c, parts)
        dims(ax, b, S[name], c, fr)
        ax.text((b[0] + fr) / 2, b[1] - 1.9, what, ha="center", va="top", fontsize=7.5, color="#555555",
                linespacing=0.95)
        blocks[name] = (b, fr)
        prev = (b[2] + 0.15, yc)
        x = b[2] + GAP

    def top(name):
        b, fr = blocks[name]
        return (b[0] + fr) / 2, b[1] + hs(S[name])

    for src, dst, level, dxs, dxd in (("C4", "U4", 7.0, 0.0, -0.5), ("C3", "U3", 8.8, 0.0, 0.0),
                                      ("U4", "D4", 7.0, 0.5, 0.0), ("C5", "D5", 10.6, 0.0, 0.0)):
        (x1, y1), (x2, y2) = top(src), top(dst)
        skip(ax, x1 + dxs, y1 + 0.2, x2 + dxd, y2 + 0.25, level)
    ax.text((blocks["C1"][0][0] + blocks["C5"][0][2]) / 2, 12.6, "backbone", ha="center", va="center",
            fontsize=10)
    ax.text((blocks["U4"][0][0] - 2.5 + blocks["D5"][0][2]) / 2, 12.6, "neck (PAN-FPN)", ha="center",
            va="center", fontsize=10)

    # ---------------- middle row: detection outputs (box 4, score 1, coefficients 32 per cell)
    ym = -16.0
    det = []
    for k, lab in (("U3", "P3"), ("D4", "P4"), ("D5", "P5")):
        b, fr = blocks[k]
        xm = (b[0] + fr) / 2 + 1.3
        arrow(ax, (xm + 1.0, b[1] - 4.2), (xm + 1.0, ym + hs(S[k]) / 2 + 0.2))
        ax.text(xm + 1.4, (b[1] - 4.2 + ym + hs(S[k]) / 2) / 2, lab, ha="left", va="center", fontsize=8.5,
                style="italic")
        xm += 1.0
        db = box(ax, xm - wc(37) / 2, ym, wc(37), hs(S[k]), DET)
        ax.text(xm, db[1] - 0.4, "37", ha="center", va="top", fontsize=7.5)
        det.append(db)
    ax.text((det[0][0] + det[2][2]) / 2, ym - hs(40) / 2 - 2.0, "per cell: box 4, score 1, coeff. 32",
            ha="center", va="top", fontsize=8)
    # coefficient vector of the selected candidate
    cell = 0.32
    cvx = det[2][2] + 9.0
    cvy0 = ym - 16 * cell
    cn = np.clip(coef / np.abs(coef).max(), -1, 1)
    for j, v in enumerate(cn[::-1]):
        ax.add_patch(Rectangle((cvx, cvy0 + j * cell), 0.9, cell, fc=plt.get_cmap("RdBu_r")(0.5 + 0.5 * v),
                               ec=INK, lw=0.25, zorder=3))
    ax.text(cvx + 1.4, ym, r"$c$", ha="left", va="center", fontsize=10)
    ax.text(cvx + 0.45, cvy0 + 32 * cell + 0.6, "best of\n2,100", ha="center", va="bottom", fontsize=8)
    for j, db in enumerate(det):                      # P3, P4, P5 outputs are concatenated
        y_out = db[1] + 0.5
        a = FancyArrowPatch((db[2] - 0.4, y_out), (cvx - 0.25, ym - 0.4 * (2 - j)), arrowstyle="-|>",
                            mutation_scale=7, lw=0.6, color=INK, connectionstyle=f"arc3,rad={0.16 + 0.06 * (2 - j)}",
                            zorder=1.8, shrinkA=0, shrinkB=0)
        a.set_path_effects([pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()])
        ax.add_patch(a)

    # ---------------- bottom row: proto branch and mask assembly
    yb = -32.0
    b3, fr3 = blocks["U3"]
    xs = b3[0] + 0.25
    ax.plot([xs, xs, xs + 1.8], [b3[1] - 0.15, yb, yb], color=INK, lw=0.8, zorder=2)
    pb, pfr = stage(ax, xs + 2.0, yb, 40, 128, ((1.0, CONV),))
    ax.text((pb[0] + pfr) / 2, pb[1] - 0.4, "Conv", ha="center", va="top", fontsize=7.5, color="#555555")
    arrow(ax, (pb[2] + 0.15, yb), (pb[2] + 1.3, yb))
    xe = pb[2] + 1.45
    box(ax, xe, yb, 0.38, hs(80), UP, alpha=0.85)
    ax.text(xe + 0.6, yb - hs(80) / 2 - 0.4, "up $\\times$2\n(transposed\nconv)", ha="center", va="top",
            fontsize=7.5, color=UP, linespacing=0.95)
    xe2 = xe + 0.38 + dvec(hs(80))[0]
    arrow(ax, (xe2 + 0.05, yb), (xe2 + 1.6, yb))

    # prototypes: a stack of planes, four of the 32 shown
    order = np.argsort(-np.abs(coef) * proto.reshape(32, -1).std(1))[:4][::-1]
    px = xe2 + 1.8
    hp = hs(80) * 1.1
    for j, kidx in enumerate(order):
        p = proto[kidx]
        pl = plane(ax, p, px + 2.3 * j, yb, hp, k=0.75, z=3 + j, vmin=np.percentile(p, 1),
                   vmax=np.percentile(p, 99))
    dxp, dyp = dvec(hp, 0.75)
    ax.text(px + 2.3 * 3 + dxp / 2 + 0.25, yb - hp / 2 + dyp / 2 - 0.25, "80", ha="center", va="top",
            fontsize=7.5, rotation=np.degrees(np.arctan2(dyp, dxp)), rotation_mode="anchor")
    ax.text(px + 0.6, yb - hp / 2 - 1.2, "Conv $\\times$2 $\\to$ 32 prototypes $P_k$", ha="left", va="top",
            fontsize=8.5)
    # combination node
    nx = cvx + 0.45
    ax.add_patch(Circle((nx, yb), 1.4, fc="white", ec=MASKC, lw=1.0, zorder=3))
    ax.text(nx, yb - 0.05, r"$\Sigma$", ha="center", va="center", fontsize=10, color=MASKC, zorder=4)
    arrow(ax, (pl[2] + 0.3, yb), (nx - 1.5, yb))
    arrow(ax, (nx, cvy0 - 0.2), (nx, yb + 1.5))
    # mask and pupil centre
    rgb = np.repeat(img[..., None], 3, axis=2).astype(np.float32)
    rgb[mask] = 0.35 * rgb[mask] + 0.65 * np.array([255, 196, 40])
    c0x, c0y = int(np.clip(mx - 80, 0, 160)), int(np.clip(my - 80, 0, 160))
    crop = rgb.astype(np.uint8)[c0y:c0y + 160, c0x:c0x + 160]
    arrow(ax, (nx + 1.5, yb), (nx + 4.2, yb), color=MASKC)
    ax.text(nx + 2.85, yb + 0.7, r"$\sigma$", ha="center", va="bottom", fontsize=9, color=MASKC)
    hm = hs(80) * 1.3
    x_m = nx + 4.4
    mp = plane(ax, crop, x_m, yb, hm, k=0.75)
    dxm, dym = dvec(hm, 0.75)
    u, v = (mx - c0x) / 160.0, 1 - (my - c0y) / 160.0
    ax.plot(x_m + dxm * u, yb - hm / 2 + dym * u + hm * v, "+", color="white", ms=9, mew=1.6, zorder=6)
    ax.text((mp[0] + mp[2]) / 2, mp[1] - 1.0, "pupil mask;\ncentroid = pupil center", ha="center", va="top",
            fontsize=8.5)

    # ---------------- legend
    lx, ly = 0.5, -21.0
    items = [(CONV, "Conv: 3$\\times$3 convolution, stride 2"),
             (CONV2, "C2f: bottleneck convolutions, features concatenated"),
             (SPPF, "SPPF: three 5$\\times$5 max-pools, concatenated"), (UP, "up $\\times$2: 2$\\times$ upsampling"),
             (DET, "detection outputs at each cell"), (MASKC, "mask assembly")]
    for j, (col, lab) in enumerate(items):
        yy = ly - j * 2.1
        ax.add_patch(Rectangle((lx, yy - 0.55), 1.3, 1.1, fc=col, ec=INK, lw=0.4))
        ax.text(lx + 1.9, yy, lab, ha="left", va="center", fontsize=8.5)
    yy = ly - len(items) * 2.1
    ax.plot([lx, lx + 1.3], [yy, yy], color="#555555", lw=0.75)
    ax.text(lx + 1.9, yy, "concatenation (input of the next C2f)", ha="left", va="center", fontsize=8.5)
    yy -= 2.6
    ax.text(lx, yy, "INT8: every convolution, also inside C2f and SPPF.\nFP32: upsampling and mask assembly.",
            ha="left", va="center", fontsize=8.5, linespacing=1.1)

    ax.set_xlim(-1.0, mp[2] + 1.5)
    ybot = min(yy - 2.5, mp[1] - 5.0)
    ax.set_ylim(ybot, 14.2)
    w_units, h_units = mp[2] + 2.5, 14.2 - ybot
    fig.set_size_inches(12.0, 12.0 * h_units / w_units)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"gazesam_architecture.{ext}"), dpi=200, facecolor="white")
    print("ok", round(w_units, 1), round(h_units, 1))


if __name__ == "__main__":
    main()

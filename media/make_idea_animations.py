#!/usr/bin/env python3
"""Schematic animations for the GazeField README.

    pip install numpy scipy matplotlib pillow
    python make_idea_animations.py <outdir>

Writes idea_gazefield_generation.gif and idea_realignment.gif. Both are
schematics with synthetic geometry (no recorded data): the shapes follow the
method in the paper (Sections 3.2 and 3.4), not any participant.
"""
import io
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon
from PIL import Image

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
DPI = 100
W, H = 9.6, 3.3                                   # inches -> 960 x 330 px
W2, H2 = 11.2, 3.4                                # realignment: 1120 x 340 px
GREEN, RED, INK, MUTED, FACE = "#2e9e4f", "#d62728", "#222222", "#8a8a8a", "#e8e8e8"
CMAP = "RdBu_r"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def gaze_to_pupil(yaw, pitch):
    """Mildly non-linear pupil position (px) for an eye-in-head direction (deg).

    The non-linearity is why GazeField keeps a dense map instead of a global
    polynomial.
    """
    x = 70 * np.tanh(yaw / 38.0) + 4 * np.tanh(pitch / 30.0) * np.tanh(yaw / 30.0)
    y = 48 * np.tanh(pitch / 34.0) - 6 * (np.tanh(yaw / 35.0) ** 2)
    return x, y


def field_image(xlim, ylim, n=240, fade=0.0):
    """Yaw of the GazeField resampled on a regular pupil grid, as an RGBA image."""
    from scipy.interpolate import griddata
    gx, gy = np.meshgrid(np.linspace(-40, 40, 160), np.linspace(-36, 36, 160))
    fx, fy = gaze_to_pupil(gx, gy)
    X, Y = np.meshgrid(np.linspace(*xlim, n), np.linspace(*ylim, n))
    yaw = griddata((fx.ravel(), fy.ravel()), gx.ravel(), (X, Y), method="linear")
    rgba = plt.get_cmap(CMAP)((yaw + 35) / 70.0)
    rgba[..., :3] = rgba[..., :3] * (1 - fade) + fade
    rgba[np.isnan(yaw)] = (1, 1, 1, 0)
    return rgba


def fig_to_frame(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_gif(frames, path, ms):
    picks = [frames[i] for i in np.linspace(0, len(frames) - 1, 8).astype(int)]
    sheet = Image.new("RGB", (picks[0].width, picks[0].height * len(picks)))
    for i, f in enumerate(picks):
        sheet.paste(f, (0, i * f.height))
    pal = sheet.quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=ms, loop=0, optimize=True)


def draw_head(ax, yaw, pitch, dot=True):
    """Front view of a head whose nose shows the head direction; the eyes keep the dot."""
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.25, 1.35); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Ellipse((0, 0), 1.5, 1.85, fc=FACE, ec=MUTED, lw=1.2))
    nx, ny = np.sin(np.radians(yaw)), np.sin(np.radians(pitch))
    for ex in (-0.32, 0.32):                        # eyes rotate opposite to the head
        cx, cy = ex + 0.55 * nx, 0.18 + 0.55 * ny
        ax.add_patch(Ellipse((cx, cy), 0.34, 0.2, fc="white", ec=MUTED, lw=0.8))
        ax.add_patch(Circle((cx - 0.09 * nx, cy - 0.06 * ny), 0.055, fc=INK))
    ax.add_patch(Circle((0.85 * nx, -0.1 + 0.85 * ny), 0.1, fc="#bdbdbd", ec=MUTED, lw=0.8))
    if dot:
        ax.add_patch(Circle((0, -1.12), 0.07, fc=RED, ec="none"))
        ax.text(0, -1.12, "   fixed dot on the phone", va="center", ha="left", fontsize=8, color=MUTED)


SKIN, SOCKET, SCLERA, IRIS, PUPIL, LID, MASK = (
    "#7d7d7d", "#6a6a6a", "#c9c9c9", "#5b5b5b", "#0b0b0b", "#2e2e2e", "#5fd47f")
IMG_SCALE = np.array([0.6, 0.45])                 # pupil-space px -> drawing units in the eye image


def almond(cx, cy, w=88.0, h=40.0, n=80):
    """Outline of the eye opening: upper lid (n points, left to right), then lower lid."""
    t = np.linspace(-1, 1, n)
    upper = np.c_[cx + w * t, cy + h * (1 - t ** 2) ** 0.85]
    lower = np.c_[cx + w * t[::-1], cy - 0.75 * h * (1 - t[::-1] ** 2) ** 1.05]
    return np.vstack([upper, lower])


def draw_eye_cam(ax, pupil, eye_c=(0.0, 0.0), trail=None, ghost=None, size=1.0):
    """Infrared eye-camera image: eyelids, iris, pupil with its segmentation mask and center."""
    ax.set_xlim(-110, 110); ax.set_ylim(-108, 78); ax.set_aspect("equal"); ax.axis("off")
    frame = FancyBboxPatch((-105, -70), 210, 140, boxstyle="round,pad=2,rounding_size=8",
                           fc=SKIN, ec="#555555", lw=1.2)
    ax.add_patch(frame)
    socket = Ellipse(eye_c, 235, 125, fc=SOCKET, ec="none")
    ax.add_patch(socket); socket.set_clip_path(frame)
    outline = almond(*eye_c, w=88 * size, h=40 * size)
    opening = Polygon(outline, closed=True, fc=SCLERA, ec="none")
    ax.add_patch(opening); opening.set_clip_path(frame)
    for patch in (Circle(pupil, 25 * size, fc=IRIS, ec="#474747", lw=1.0),
                  Circle(pupil, 11 * size, fc=PUPIL, ec="none"),
                  Circle((pupil[0] + 6 * size, pupil[1] + 5 * size), 2.6, fc="white", ec="none")):
        ax.add_patch(patch); patch.set_clip_path(opening)
    n = len(outline) // 2
    upper, lower = outline[:n], outline[n:]
    ax.plot(upper[:, 0], upper[:, 1], color=LID, lw=2.6, solid_capstyle="round")
    ax.plot(lower[:, 0], lower[:, 1], color="#565656", lw=1.2)
    for f in np.linspace(0.14, 0.86, 9):                 # eyelashes
        x, y = upper[int(f * (n - 1))]
        ax.plot([x, x + (f - 0.5) * 16 * size], [y, y + 10 * size], color=LID, lw=1.3, solid_capstyle="round")
    if ghost is not None:
        ax.add_patch(Polygon(almond(*ghost, w=88 * size, h=40 * size), closed=True, fc="none", ec="white",
                             lw=1.2, ls="--", alpha=0.9))
    if trail is not None and len(trail):
        ax.scatter(trail[:, 0], trail[:, 1], s=7, c=MASK, alpha=np.linspace(0.15, 0.85, len(trail)),
                   edgecolors="none", zorder=5)
    ax.add_patch(Circle(pupil, 11 * size, fc="none", ec=MASK, lw=1.8, zorder=6))
    ax.plot(*pupil, "+", color=MASK, ms=8, mew=1.6, zorder=7)
    ax.text(-97, -63, "eye camera (IR)", color="#ececec", fontsize=7.5, va="bottom")
    ax.text(97, -63, "green: pupil mask", color=MASK, fontsize=7.5, va="bottom", ha="right", weight="bold")


def draw_face_glasses(ax, yaw, pitch, slip=(0.0, 0.0), ghost=False):
    """Front view of a head wearing the glasses; slip moves the frame relative to the face."""
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.25, 1.35); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Ellipse((0, 0), 1.5, 1.85, fc=FACE, ec=MUTED, lw=1.2))
    nx, ny = np.sin(np.radians(yaw)), np.sin(np.radians(pitch))
    centers = [(ex + 0.55 * nx, 0.18 + 0.55 * ny) for ex in (-0.32, 0.32)]
    for cx, cy in centers:                          # eyes keep looking at the viewer
        ax.add_patch(Ellipse((cx, cy), 0.34, 0.2, fc="white", ec=MUTED, lw=0.8))
        ax.add_patch(Circle((cx - 0.09 * nx, cy - 0.06 * ny), 0.055, fc=INK))
    ax.add_patch(Circle((0.85 * nx, -0.1 + 0.85 * ny), 0.1, fc="#bdbdbd", ec=MUTED, lw=0.8))

    def glasses(dx, dy, **kw):
        for (cx, cy), side in zip(centers, (-1, 1)):
            ax.add_patch(FancyBboxPatch((cx - 0.25 + dx, cy - 0.17 + dy), 0.5, 0.34,
                                        boxstyle="round,pad=0,rounding_size=0.09", fc="none", **kw))
        (lx, ly), (rx, ry) = centers
        ax.plot([lx + 0.25 + dx, rx - 0.25 + dx], [ly + 0.08 + dy, ry + 0.08 + dy], color=kw["ec"],
                lw=kw["lw"], ls=kw.get("ls", "-"))

    if ghost:
        glasses(0.0, 0.0, ec="#9a9a9a", lw=1.2, ls="--")
    glasses(slip[0], slip[1], ec=INK, lw=2.2)
    for (cx, cy), side in zip(centers, (-1, 1)):        # eye cameras on the frame, below each lens
        ax.add_patch(Circle((cx - side * 0.17 + slip[0], cy - 0.2 + slip[1]), 0.045, fc=MASK, ec=INK, lw=0.8))
    rx, ry = centers[1]
    ax.annotate("eye camera", (rx - 0.17 + slip[0], ry - 0.24 + slip[1]), (0.3, -0.62), fontsize=7.5,
                color=MUTED, ha="center", va="top", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))


# ---------------------------------------------------------------- 1. generation
def generation():
    """Head turns around a fixed dot; the labelled pupil samples fill the field."""
    n = 84
    t = np.linspace(0, 1, n)
    r = 6 + 26 * t                                      # spiral out to about 32 deg
    ang = 2 * np.pi * 3.2 * t
    head_yaw, head_pitch = r * np.cos(ang), r * np.sin(ang)
    gaze_yaw, gaze_pitch = -head_yaw, -head_pitch      # eye-in-head direction holding the dot
    px, py = gaze_to_pupil(gaze_yaw, gaze_pitch)

    frames = []
    hold = 14
    for j, k in enumerate(list(range(n)) + [n - 1] * hold):
        fig = plt.figure(figsize=(W, H))
        a1 = fig.add_axes([0.01, 0.05, 0.25, 0.78])
        a2 = fig.add_axes([0.30, 0.03, 0.28, 0.80])
        a3 = fig.add_axes([0.66, 0.12, 0.30, 0.70])
        fig.text(0.135, 0.92, "1. Turn and tilt the head,\n    eyes stay on the dot", ha="center", va="center", fontsize=10.5, weight="bold")
        fig.text(0.44, 0.92, "2. Eye camera: the pupil moves;\n    the phone labels each frame", ha="center", va="center", fontsize=10.5, weight="bold")
        fig.text(0.81, 0.92, "3. GazeField: pupil position\n    → gaze direction (yaw)", ha="center", va="center", fontsize=10.5, weight="bold")
        draw_head(a1, head_yaw[k], head_pitch[k])
        img = np.c_[px, py] * IMG_SCALE
        draw_eye_cam(a2, img[k], trail=img[max(0, k - 14):k])
        a2.text(0, -84, f"pupil center ({px[k]:+4.0f}, {py[k]:+4.0f}) px", ha="center",
                fontsize=8.5, color=INK, family="DejaVu Sans Mono")
        a2.text(0, -99, f"label: yaw {gaze_yaw[k]:+5.1f}°, pitch {gaze_pitch[k]:+5.1f}°", ha="center",
                fontsize=8.5, color=INK, family="DejaVu Sans Mono")
        a3.set_xlim(-80, 80); a3.set_ylim(-60, 60); a3.set_aspect("equal")
        a3.set_xticks([]); a3.set_yticks([])
        a3.set_xlabel("pupil x (px)", fontsize=9); a3.set_ylabel("pupil y (px)", fontsize=9)
        for s in a3.spines.values():
            s.set_color("#bbbbbb")
        if k == n - 1:
            alpha = min(1.0, (j - n + 2) / 8)
            a3.imshow(field_image((-80, 80), (-60, 60), fade=1 - 0.85 * alpha), extent=(-80, 80, -60, 60),
                      origin="lower", interpolation="bilinear", zorder=1)
        a3.scatter(px[:k + 1], py[:k + 1], c=gaze_yaw[:k + 1], cmap=CMAP, vmin=-35, vmax=35, s=14,
                   edgecolors="white", linewidths=0.3, zorder=3)
        a3.plot(px[k], py[k], "o", ms=9, mfc="none", mec=INK, mew=1.2, zorder=4)
        if k == n - 1:
            a3.text(0, -54, "dense, personalized field", ha="center", fontsize=9, color=INK)
        frames.append(fig_to_frame(fig))
    save_gif(frames, f"{OUT}/idea_gazefield_generation.gif", ms=90)


# ---------------------------------------------------------------- 2. realignment
def realignment():
    """Glasses shift; a nod-and-shake trajectory center gives the translation t."""
    global FIELD2
    FIELD2 = field_image((-85, 95), (-62, 70), fade=0.62)
    shift = np.array([22.0, 28.0])                       # pupil-space translation from the frame shift
    slip = np.array([-0.09, -0.24])                      # glasses slide down the nose (face units)
    eye_size = 0.72                                      # smaller eye, so its shift in the image is visible
    # nod-and-shake while fixating straight ahead: left-right, then up-down
    m = 36
    s = np.linspace(0, 1, m)
    yaw = np.concatenate([24 * np.sin(2 * np.pi * s[:m // 2] * 2), np.zeros(m // 2)])
    pit = np.concatenate([np.zeros(m // 2), 20 * np.sin(2 * np.pi * s[m // 2:] * 2)])
    tx, ty = gaze_to_pupil(-yaw, -pit)                   # template-relative trajectory
    phases = [("before", 10), ("shift", 12), ("collect", m), ("estimate", 12), ("apply", 14), ("done", 14)]
    frames = []
    collected = 0
    for name, length in phases:
        for i in range(length):
            u = (i + 1) / length
            if name == "before":
                off = np.zeros(2)
            elif name == "shift":
                off = shift * u
            elif name in ("collect", "estimate"):
                off = shift
            elif name == "apply":
                off = shift * (1 - u)
            else:
                off = np.zeros(2)
            if name == "collect":
                collected = i + 1
            fig = plt.figure(figsize=(W2, H2))
            a0 = fig.add_axes([0.005, 0.08, 0.19, 0.72])
            a1 = fig.add_axes([0.205, 0.03, 0.235, 0.80])
            a2 = fig.add_axes([0.475, 0.12, 0.26, 0.68])
            a3 = fig.add_axes([0.775, 0.10, 0.215, 0.70])
            fig.text(0.10, 0.92, "1. The glasses slip\n    on the face", ha="center", va="center", fontsize=10.5, weight="bold")
            fig.text(0.322, 0.92, "2. The eye camera moves with\n    the frame: the eye shifts", ha="center", va="center",
                     fontsize=10.5, weight="bold")
            fig.text(0.605, 0.92, "3. Nod and shake, eyes on one point:\ntrajectory center vs. template center",
                     ha="center", va="center", fontsize=10.5, weight="bold")
            fig.text(0.882, 0.92, "4. Gaze estimate", ha="center", va="center", fontsize=10.5, weight="bold")

            # face with glasses, and the eye-camera image
            g = 0.0 if name == "before" else (u if name == "shift" else 1.0)
            k = collected - 1 if name == "collect" else 0
            head = (yaw[k], pit[k]) if name == "collect" else (0.0, 0.0)
            draw_face_glasses(a0, head[0], head[1], slip=slip * g, ghost=g > 0)
            face_label = {"before": "aligned", "shift": "slipping down the nose", "collect": "nod and shake",
                          "estimate": "nod and shake", "apply": "glasses stay slipped",
                          "done": "glasses stay slipped"}[name]
            a0.text(0, -1.2, face_label, ha="center", fontsize=9, color=INK)
            eye_c = shift * g * 0.85
            rel = np.c_[tx, ty] * IMG_SCALE * eye_size
            pupil = eye_c + (rel[k] if name == "collect" else 0.0)
            trail = eye_c + rel[max(0, k - 14):k] if name == "collect" else None
            draw_eye_cam(a1, pupil, eye_c=eye_c, trail=trail, ghost=(0.0, 0.0) if g > 0 else None, size=eye_size)
            eye_label = {"before": ("eye centered in the image", ""),
                         "shift": ("the eye moves in the image", "(dashed: before the slip)"),
                         "collect": ("the pupil sweeps a cross", "around the shifted center"),
                         "estimate": ("the pupil sweeps a cross", "around the shifted center"),
                         "apply": ("the eye stays shifted;", "the field is moved instead"),
                         "done": ("the eye stays shifted;", "the field is moved instead")}[name]
            a1.text(0, -84, eye_label[0], ha="center", fontsize=8.5, color=INK)
            a1.text(0, -99, eye_label[1], ha="center", fontsize=8.5, color=MUTED)

            # pupil space
            a2.set_xlim(-85, 95); a2.set_ylim(-62, 70); a2.set_aspect("equal")
            a2.set_xticks([]); a2.set_yticks([])
            for sp in a2.spines.values():
                sp.set_color("#bbbbbb")
            a2.imshow(FIELD2, extent=(-85, 95, -62, 70), origin="lower", interpolation="bilinear", zorder=1)
            a2.plot(0, 0, "x", color=GREEN, ms=12, mew=2.5, zorder=5)
            a2.text(-6, -6, "template\ncenter", color=GREEN, fontsize=8.5, va="top", ha="right", zorder=6)
            if name in ("collect", "estimate", "apply", "done"):
                n_pts = collected if name == "collect" else m
                pts_off = off if name in ("apply", "done") else shift
                a2.scatter(tx[:n_pts] + pts_off[0], ty[:n_pts] + pts_off[1], s=12, c=INK, alpha=0.75, zorder=4)
            if name in ("estimate", "apply"):
                c = off if name == "apply" else shift
                a2.plot(c[0], c[1], "+", color=RED, ms=14, mew=2.5, zorder=6)
                if name == "estimate":
                    a2.add_patch(FancyArrowPatch((shift[0], shift[1]), (2, 2), arrowstyle="-|>", mutation_scale=14,
                                                 color=RED, lw=2, zorder=6))
                    a2.text(shift[0] + 5, shift[1] + 8, "trajectory center:\nestimated shift t", color=RED, fontsize=9)
            if name == "done":
                a2.text(5, 58, "field translated by t:\naligned again", color=INK, fontsize=9, ha="center", va="top")

            # gaze estimate on a target
            a3.set_xlim(-1.2, 1.2); a3.set_ylim(-1.0, 1.2); a3.set_aspect("equal"); a3.axis("off")
            a3.add_patch(FancyBboxPatch((-1.1, -0.9), 2.2, 1.8, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        fc="#f5f5f5", ec="#cccccc"))
            for r in (0.32, 0.18):
                a3.add_patch(Circle((0, 0), r, fc="none", ec=MUTED, lw=1))
            a3.plot(0, 0, "o", color=INK, ms=3)
            err = {"before": np.zeros(2), "shift": shift * u, "collect": shift, "estimate": shift,
                   "apply": shift * (1 - u), "done": np.zeros(2)}[name] / 42.0
            a3.plot(err[0], -err[1], "o", color=RED, ms=11, alpha=0.9)
            a3.text(0, -1.05, "red: estimated gaze on the target", ha="center", fontsize=8.5, color=MUTED)
            frames.append(fig_to_frame(fig))
    save_gif(frames, f"{OUT}/idea_realignment.gif", ms=110)


if __name__ == "__main__":
    generation()
    realignment()
    print("ok")

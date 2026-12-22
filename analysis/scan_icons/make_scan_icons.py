#!/usr/bin/env python3
"""
Four scan-direction icons for the recording instructions.

Illustration only — nothing here drives the protocol, the coverage grid, or the
offline pipeline. The icons say what shape the head sweep should trace; the
grid in `MeasurementConfig` remains the thing that decides when a run is done.

All four share one bounding box (7..57 x 12..52 in a 64x64 viewBox), so the set
reads as four routes across the *same* field rather than four different fields.
That box is 50 x 40, close to the 33 deg x 28 deg yaw/pitch amplitudes the
coverage protocol actually asks for — a square icon would imply a square field
the participant is never asked to cover.

Drawn for print: a thin blue line on nothing, no fills, no frame. Each icon
emits twice from one geometry source, so the two can never drift:

* **SVG** — vector, for the paper and for slides that get resized.
* **PNG** — transparent, 1024 px, matching the format `paper/figures` already
  uses.

Usage
-----
    python make_scan_icons.py            # writes ./svg and ./png
"""

from __future__ import annotations

import math
import os

# Shared field: every icon spans exactly this box.
CX, CY = 32.0, 32.0
RX, RY = 25.0, 20.0
X0, X1 = CX - RX, CX + RX          # 7 .. 57
Y0, Y1 = CY - RY, CY + RY          # 12 .. 52

# Publication line weight, not UI icon weight. At 3 units the strokes read as a
# ribbon: the spiral's turns nearly touch and the spokes' arrowheads close into
# blobs. Figures are looked at, not tapped, so the line can be thin enough to
# stay a line. Everything else here is expressed against STROKE, so changing
# this one number rescales the heads, the dot, and the tip overshoot with it.
STROKE = 1.05
ARROW_LEN = 4.8
ARROW_HALF_WIDTH = 1.75
DOT_R = 1.7

# ColorBrewer RdBu dark blue — the same blue the gaze-field maps are already
# printed in, so a scan-direction figure sits beside them as one family rather
# than introducing a second hue to the paper.
COLOR = "#2166AC"


def arrowhead(point, direction, length=ARROW_LEN):
    """
    A solid triangle at `point`, pointing along `direction`.

    Filled rather than two trailing strokes. Barbs are drawn at the line's own
    weight, so against a thin publication line they read as a knot at the end
    of every stroke — worst on the spokes, where eight of them ring the figure.
    A filled head is the convention in print for the same reason: it states
    direction without competing with the line for weight.

    The tip overshoots the endpoint slightly so the line's round cap finishes
    inside the triangle instead of blunting its point.
    """
    x, y = point
    norm = math.hypot(*direction) or 1.0
    ux, uy = direction[0] / norm, direction[1] / norm
    px, py = -uy, ux                                   # unit normal
    tip = (x + ux * STROKE * 0.9, y + uy * STROKE * 0.9)
    back = (tip[0] - ux * length, tip[1] - uy * length)
    return [[tip,
             (back[0] + px * ARROW_HALF_WIDTH, back[1] + py * ARROW_HALF_WIDTH),
             (back[0] - px * ARROW_HALF_WIDTH, back[1] - py * ARROW_HALF_WIDTH)]]


# --------------------------------------------------------------------------- #
# The four routes
# --------------------------------------------------------------------------- #
HUB = 0.30          # spokes and spiral both clear this fraction of the rim


def eight_spoke():
    """Out to a rim point and back to centre, eight times.

    Arrowheads point outward only. The return leg is what the centre dot is
    for: every spoke starts and ends there, so drawing sixteen arrowheads
    would add no information and cost all the legibility.

    The spokes stop short of the centre rather than meeting there. Eight
    strokes converging on one point merge into a blob that swallows the dot
    at instruction size, which loses the one mark saying where a spoke begins
    and ends. Held apart, the icon reads as eight arrows around a hub.
    """
    strokes, heads = [], []
    for k in range(8):
        angle = math.radians(45 * k)
        along = (math.cos(angle), -math.sin(angle))
        root = (CX + HUB * RX * along[0], CY + HUB * RY * along[1])
        tip = (CX + RX * along[0], CY + RY * along[1])
        strokes.append([root, tip])
        # Along the spoke, not along the angle: the rim is an ellipse, so the
        # two differ everywhere except on the axes.
        heads += arrowhead(tip, (tip[0] - CX, tip[1] - CY))
    return strokes, heads, [(CX, CY)]


def spiral(turns=2.25, steps=140):
    """Archimedean spiral, centre outward, scaled to the same ellipse.

    Starts at the hub radius for the same reason the spokes do: the innermost
    part of a true Archimedean spiral has turns closer together than the
    stroke is wide, so it fills in solid and the icon reads as a dot with a
    curl. Beginning at the hub keeps the turn spacing above the stroke width
    everywhere, and the dot then marks the start instead of hiding in it.
    """
    points = []
    total = turns * 2 * math.pi
    for i in range(steps + 1):
        t = total * i / steps
        f = HUB + (1.0 - HUB) * (t / total)     # hub at t=0, rim at t=total
        points.append((CX + f * RX * math.cos(t), CY - f * RY * math.sin(t)))
    tail = (points[-1][0] - points[-2][0], points[-1][1] - points[-2][1])
    return [points], arrowhead(points[-1], tail), [(CX, CY)]


def serpentine(vertical: bool, lines=5):
    """
    Boustrophedon: each stroke reverses the last, corners joined.

    Deliberately not a literal Z with diagonal fly-backs. A head cannot jump,
    so a fly-back would either be traced as a real sweep across the field —
    contaminating the very cells it just covered — or ask the participant to
    move in a way they physically will not. The serpentine is what the
    recorded sessions already trace.
    """
    path = []
    if vertical:
        xs = [X0 + (X1 - X0) * i / (lines - 1) for i in range(lines)]
        for i, x in enumerate(xs):
            ends = (Y0, Y1) if i % 2 == 0 else (Y1, Y0)
            path += [(x, ends[0]), (x, ends[1])]
    else:
        ys = [Y0 + (Y1 - Y0) * i / (lines - 1) for i in range(lines)]
        for i, y in enumerate(ys):
            ends = (X0, X1) if i % 2 == 0 else (X1, X0)
            path += [(ends[0], y), (ends[1], y)]
    tail = (path[-1][0] - path[-2][0], path[-1][1] - path[-2][1])
    return [path], arrowhead(path[-1], tail), [path[0]]


ICONS = {
    "scan-eight-spoke": eight_spoke,
    "scan-spiral": spiral,
    "scan-z-vertical": lambda: serpentine(vertical=True),
    "scan-z-horizontal": lambda: serpentine(vertical=False),
}


# --------------------------------------------------------------------------- #
# Emitters
# --------------------------------------------------------------------------- #
def to_svg(strokes, heads, dots) -> str:
    def path_of(points):
        head = f"M{points[0][0]:.2f},{points[0][1]:.2f}"
        rest = "".join(f"L{x:.2f},{y:.2f}" for x, y in points[1:])
        return head + rest

    body = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" '
        f'width="64" height="64" fill="none" stroke="{COLOR}" '
        f'stroke-width="{STROKE}" stroke-linecap="round" stroke-linejoin="round">',
    ]
    for points in strokes:
        body.append(f'  <path d="{path_of(points)}"/>')
    for triangle in heads:
        body.append(f'  <path d="{path_of(triangle)}Z" '
                    f'fill="{COLOR}" stroke="none"/>')
    for x, y in dots:
        body.append(f'  <circle cx="{x:.2f}" cy="{y:.2f}" r="{DOT_R}" '
                    f'fill="{COLOR}" stroke="none"/>')
    body.append("</svg>")
    return "\n".join(body) + "\n"


def to_png(strokes, heads, dots, path: str, size: int = 1024) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    dpi = 100
    fig = plt.figure(figsize=(size / dpi, size / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 64)
    ax.set_ylim(64, 0)                      # SVG orientation: y grows downward
    ax.set_aspect("equal")
    ax.axis("off")

    # Points are in a 64-unit box; matplotlib wants points, and the axes is
    # `size` px wide, so one unit is size/64 px = (size/64)*(72/dpi) points.
    scale = (size / 64.0) * (72.0 / dpi)
    for points in strokes:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        ax.add_line(Line2D(xs, ys, linewidth=STROKE * scale, color=COLOR,
                           solid_capstyle="round", solid_joinstyle="round"))
    for triangle in heads:
        ax.add_patch(plt.Polygon(triangle, closed=True, color=COLOR,
                                 linewidth=0))
    for x, y in dots:
        ax.add_patch(plt.Circle((x, y), DOT_R, color=COLOR))
    fig.savefig(path, dpi=dpi, transparent=True)
    plt.close(fig)


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    svg_dir = os.path.join(here, "svg")
    png_dir = os.path.join(here, "png")
    os.makedirs(svg_dir, exist_ok=True)
    os.makedirs(png_dir, exist_ok=True)

    for name, build in ICONS.items():
        strokes, heads, dots = build()
        svg_path = os.path.join(svg_dir, f"{name}.svg")
        with open(svg_path, "w") as f:
            f.write(to_svg(strokes, heads, dots))
        png_path = os.path.join(png_dir, f"{name}.png")
        to_png(strokes, heads, dots, png_path)
        print(f"wrote {svg_path} and {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

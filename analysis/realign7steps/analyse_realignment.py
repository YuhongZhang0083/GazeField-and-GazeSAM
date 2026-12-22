#!/usr/bin/env python3
"""
Gaze error across the seven-step realignment sequence, per task.

The session alternates between two kinds of step, and the alternation is the
whole point of the figure:

    1  Generate GazeField     calibration
    2  Task                   drift accumulates
    3  Realignment 1          calibration
    4  Task                   drift accumulates
    5  Realignment 2          calibration
    6  Task                   drift accumulates
    7  Realignment 3          calibration

Every subject does all seven in order, so these are repeated measures on the
same 20 people, and the sawtooth belongs to the *individual*, not to the group
medians. A plain boxplot would show seven distributions that overlap heavily
and hide that: the question is not "is step 3 lower than step 2" but "does each
person come back down after each task". So each subject is drawn as one dashed
polyline across all seven boxes.

Subjects are given a fixed horizontal offset rather than fresh jitter per step.
Random jitter would break each polyline into a zigzag whose kinks are an artefact
of the random draw, and with 20 lines crossing seven columns that noise is
indistinguishable from signal. A constant offset keeps every line traceable
end to end and still spreads the dots inside each column.

The lines run dot to dot across the whole figure, at hairline weight and low
opacity (LINE_WIDTH, LINE_ALPHA below). Twenty opaque polylines bury the boxes;
the same twenty at a fraction of a point read as a texture instead, dark where
many subjects move together and pale where one goes its own way.

**One y-axis across every task rendered in the same run.** The reason to have a
Task 1 plate and a Task 2 plate is to compare them, and two independently scaled
axes make a 0.6 deg sawtooth and a 1.0 deg sawtooth draw the same picture. The
range is the union over every file loaded, so the plates stack on a page.

No inferential statistics here by request — a CSV of descriptives is written per
task so the numbers behind the boxes can be quoted, and nothing is starred.

Usage
-----
    python analyse_realignment.py                                  # every task
    python analyse_realignment.py realign_error_by_subject_task2.csv
"""

from __future__ import annotations

import csv
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# The seven steps, in order: axis label and family. `calib` covers the initial
# field and the three realignments; `task` is the block that runs between them,
# and its label comes from the data file, since a file holds one task.
STEP_PLAN = [
    ("Generate\nGazeField", "calib"),
    (None,                  "task"),
    ("Realignment 1",       "calib"),
    (None,                  "task"),
    ("Realignment 2",       "calib"),
    (None,                  "task"),
    ("Realignment 3",       "calib"),
]
N_STEPS = len(STEP_PLAN)

# RdBu, the diverging pair the gaze-field plates and the scan-protocol figure
# are printed in: blue for the calibration steps, red for the task blocks.
# Checked with the palette validator — worst adjacent CVD separation dE 21.1
# (protan), normal-vision 28.7, both well clear of the floor.
EDGE = {"calib": "#2166AC", "task": "#B2182B"}
FILL = {"calib": "#D1E5F0", "task": "#FDDBC7"}
# The initial field is a different event from a mid-session realignment, so it
# carries the saturated tint of its own family.
FILL_FIRST = "#92C5DE"

INK = "#3d4753"
MUTED = "#5b6672"

# The subject connectors. Both knobs are here because they are the two the
# figure gets retuned on, and they trade against each other: thinner needs more
# opacity to stay visible, fainter needs more weight.
LINE_WIDTH = .45
LINE_ALPHA = .30

# Type scale. These are points on a FIGSIZE-inch canvas, so what matters for
# legibility is the ratio between them: growing the font alone eventually runs
# the seven x-tick labels into each other, and growing the canvas with it just
# re-shrinks the text once the SVG is placed at a fixed column width. The
# canvas here grows by less than the type does, which is what makes the labels
# read larger in the placed figure.
FIGSIZE = (12.2, 6.8)
FS_TICK = 15          # x and y tick labels
FS_AXIS = 17          # the y-axis title
FS_LEGEND = 13.5
FS_STEP = 12.5        # the "step n" line under each column
STEP_OFFSET = -46     # points below the axis; clears a two-line tick label


def load(path: str) -> tuple[np.ndarray, str]:
    """
    The seven step columns and the task's display name.

    Columns are taken by **position**, not by name: the header repeats the task
    column's name once per block (`task_2` three times), so `subject,gazefield,
    task_2,realign_1,task_2,...` has three columns that a name lookup cannot
    tell apart — pandas silently mangles them to `task_2`, `task_2.1`,
    `task_2.2`, and the mangling is an artefact of read order, not of the study.
    Position is what the file actually encodes, so position is what is read; the
    header is used only to name the task and to check the shape.
    """
    with open(path, newline="") as f:
        header = next(csv.reader(f))
    if len(header) != N_STEPS + 1:
        raise SystemExit(
            f"{os.path.basename(path)} has {len(header)} columns, expected "
            f"{N_STEPS + 1} (subject + {N_STEPS} steps): {header}")

    # Steps 2, 4 and 6 are the task blocks; they should all name the same task.
    task_names = {header[i + 1] for i, (_, fam) in enumerate(STEP_PLAN)
                  if fam == "task"}
    if len(task_names) > 1:
        print(f"warning: {os.path.basename(path)} names its task columns "
              f"{sorted(task_names)}; using {sorted(task_names)[0]}")
    raw = sorted(task_names)[0]
    digits = re.findall(r"\d+", raw)
    task = f"Task {digits[0]}" if digits else raw.replace("_", " ").title()

    df = pd.read_csv(path)
    values = df.iloc[:, 1:N_STEPS + 1].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any():
        bad = df.loc[values.isna().any(axis=1)].index.tolist()
        raise SystemExit(f"{path} has missing or non-numeric values in rows "
                         f"{bad}; every subject needs all seven steps for the "
                         "paired lines to be drawn.")
    return values.to_numpy(float), task


def labels_for(task: str) -> list[str]:
    return [task if lab is None else lab for lab, _ in STEP_PLAN]


def describe(values: np.ndarray, task: str) -> pd.DataFrame:
    flat = [lab.replace("\n", " ") for lab in labels_for(task)]
    return pd.DataFrame({
        "step": range(1, N_STEPS + 1),
        "condition": flat,
        "n": [np.isfinite(col).sum() for col in values.T],
        "median": [np.median(col) for col in values.T],
        "iqr_low": [np.percentile(col, 25) for col in values.T],
        "iqr_high": [np.percentile(col, 75) for col in values.T],
        "min": values.min(axis=0),
        "max": values.max(axis=0),
        "mean": values.mean(axis=0),
        "sd": values.std(axis=0, ddof=1),
    }).round(3)


def _style() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": FS_TICK,
        "axes.linewidth": .9,
        "xtick.major.width": .9, "ytick.major.width": .9,
    })


def figure(values: np.ndarray, task: str, path_stem: str,
           ylim: tuple[float, float]) -> None:
    _style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    families = [fam for _, fam in STEP_PLAN]
    positions = np.arange(1, N_STEPS + 1)
    data = [col for col in values.T]

    fig, ax = plt.subplots(figsize=FIGSIZE)

    bp = ax.boxplot(data, positions=positions, widths=.62, showfliers=False,
                    patch_artist=True, medianprops=dict(linewidth=1.8),
                    whiskerprops=dict(linewidth=1.0), capprops=dict(linewidth=1.0),
                    zorder=1)
    for i, (patch, whisker_pair, cap_pair, median, fam) in enumerate(zip(
            bp["boxes"], zip(bp["whiskers"][::2], bp["whiskers"][1::2]),
            zip(bp["caps"][::2], bp["caps"][1::2]), bp["medians"], families)):
        edge = EDGE[fam]
        patch.set(facecolor=FILL_FIRST if i == 0 else FILL[fam],
                  edgecolor=edge, linewidth=1.1, alpha=.85)
        median.set_color(edge)
        for artist in (*whisker_pair, *cap_pair):
            artist.set_color(edge)

    # One fixed offset per subject, held across all seven steps, so a line can
    # be followed from left to right instead of dissolving into the crowd.
    n = len(values)
    offsets = np.linspace(-.20, .20, n)

    for row, dx in zip(values, offsets):
        ax.plot(positions + dx, row, linestyle=(0, (3.4, 2.6)),
                linewidth=LINE_WIDTH, color=INK, alpha=LINE_ALPHA, zorder=2)

    for pos, fam, column in zip(positions, families, values.T):
        ax.scatter(np.full(n, pos) + offsets, column, s=15,
                   facecolor="white", edgecolor=EDGE[fam],
                   linewidth=.85, alpha=.95, zorder=3)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels_for(task), fontsize=FS_TICK)
    ax.set_xlim(positions[0] - .62, positions[-1] + .62)
    ax.set_ylim(*ylim)
    ax.set_ylabel("Gaze error (deg)", fontsize=FS_AXIS)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#000000", alpha=.07, linewidth=.8)
    ax.set_axisbelow(True)

    # Step number under each column: the sequence is what the figure is about,
    # and three columns share the task's label.
    for pos in positions:
        ax.annotate(f"step {pos}", xy=(pos, 0), xytext=(0, STEP_OFFSET),
                    xycoords=("data", "axes fraction"), textcoords="offset points",
                    ha="center", va="top", fontsize=FS_STEP, color=MUTED)

    ax.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
               markeredgecolor=EDGE["calib"], markeredgewidth=1.3, markersize=9,
               label="Calibration (GazeField / realignment)"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
               markeredgecolor=EDGE["task"], markeredgewidth=1.3, markersize=9,
               label=task),
        # Drawn heavier than the plot: at hairline weight the legend key is
        # invisible against the surface, and the key has to be seen to be read.
        Line2D([], [], linestyle=(0, (3.4, 2.6)), linewidth=.9, color=INK,
               alpha=.55, label="One subject"),
    ], loc="upper left", frameon=False, fontsize=FS_LEGEND, labelcolor=INK,
        handletextpad=.8, borderaxespad=.2)

    for ext in ("png", "svg"):
        fig.savefig(f"{path_stem}.{ext}", dpi=300,
                    facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str]) -> int:
    paths = argv or sorted(glob.glob(os.path.join(
        HERE, "realign_error_by_subject_task*.csv")))
    if not paths:
        raise SystemExit("no realign_error_by_subject_task*.csv found in " + HERE)

    loaded = [(path, *load(path)) for path in paths]

    # One scale for every plate in this run — see the module docstring.
    low = min(values.min() for _, values, _ in loaded)
    high = max(values.max() for _, values, _ in loaded)
    pad = (high - low) * .10
    ylim = (max(0.0, low - pad), high + pad)

    pd.set_option("display.width", 150)
    for path, values, task in loaded:
        slug = re.sub(r"^realign_error_by_subject_", "",
                      os.path.splitext(os.path.basename(path))[0])
        descriptives = describe(values, task)
        descriptives.to_csv(os.path.join(HERE, f"descriptives_{slug}.csv"),
                            index=False)
        figure(values, task, os.path.join(HERE, f"fig_realignment_{slug}"), ylim)
        print(f"== {task}  ({os.path.basename(path)})")
        print(descriptives.to_string(index=False))
        print(f"wrote descriptives_{slug}.csv, fig_realignment_{slug}.{{png,svg}}\n")

    print(f"shared y-axis {ylim[0]:.2f}..{ylim[1]:.2f} deg across "
          f"{len(loaded)} task(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

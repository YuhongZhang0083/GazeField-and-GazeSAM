#!/usr/bin/env python3
"""
Non-parametric comparison of gaze error across scan protocols and CNN baselines.

Every subject performs every condition, so the six columns are **repeated
measures on the same 20 people**, not six independent groups. That dictates the
whole analysis: a between-groups test (Kruskal-Wallis, Mann-Whitney) would throw
away the pairing and lose the very thing that makes n=20 informative — each
subject is their own control, so a subject who is simply poor at fixating
inflates all six of their numbers together and cancels out of every comparison.

    omnibus     Friedman            repeated-measures, rank-based
    effect      Kendall's W         agreement in how subjects rank the conditions
    post-hoc    Wilcoxon signed-rank, all 15 pairs
    correction  Holm-Bonferroni     controls family-wise error, uniformly more
                                    powerful than plain Bonferroni
    effect      matched-pairs rank-biserial correlation

Rank-based throughout, as asked: nothing here assumes the errors are normal, and
with n=20 that assumption is not checkable anyway.

Usage
-----
    python analyse_scan_error.py            # writes CSVs and the figure
"""

from __future__ import annotations

import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))

# Display names and grouping. The four scan protocols are what the study
# manipulates; the two CNN rows are reference points measured on the same
# subjects, so they belong on the same axes but not in the same family.
CONDITIONS = [
    ("eight_spoke",  "8-spoke",       "scan"),
    ("spiral",       "Spiral",        "scan"),
    ("z_horizontal", "Z-horizontal",  "scan"),
    ("z_vertical",   "Z-vertical",    "scan"),
    ("cnn_generic",  "SocialEye CNN model",          "cnn"),
    ("cnn_explicit", "Generic explicit calibration", "cnn"),
]

# Axis labels wrap; the CSVs keep the single-line names above so they stay
# greppable and paste into a table without a stray newline.
WRAPPED = {
    "cnn_generic": "SocialEye\nCNN model",
    "cnn_explicit": "Generic explicit\ncalibration",
}

SIG_LEGEND = ("Wilcoxon signed-rank, Holm-adjusted:   "
              "*** p < .001    ** p < .01    * p < .05    ns = not significant")

# RdBu, the same diverging map the gaze-field plates are printed in: blue for
# the scan protocols, red for the CNN baselines, with the two best-performing
# conditions given the saturated tint of their own family.
FILL = {
    "eight_spoke": "#D1E5F0", "spiral": "#92C5DE",
    "z_horizontal": "#D1E5F0", "z_vertical": "#D1E5F0",
    "cnn_generic": "#FDDBC7", "cnn_explicit": "#F4A582",
}
EDGE = {"scan": "#2166AC", "cnn": "#B2182B"}


# Header spellings accepted for each condition, beyond the canonical key.
# The table is edited by hand in Excel between runs, and a round trip through it
# renames things — `cnn_explicit` came back as `explicit_` once. Matching on a
# normalised name means a rename costs nothing, where a hard KeyError on the
# canonical spelling would send someone editing the data file to satisfy the
# script. Column *order* is never trusted as the fallback: silently analysing
# whatever sits in the sixth position is how two conditions get swapped.
ALIASES = {
    "eight_spoke":  {"8", "eight", "spoke", "eightspoke", "8spoke"},
    "spiral":       set(),
    "z_horizontal": {"zhori", "zhorizontal", "zh", "zhoriz"},
    "z_vertical":   {"zvert", "zvertical", "zv", "zverti"},
    "cnn_generic":  {"generic", "cnngeneric"},
    "cnn_explicit": {"explicit", "cnnexplicit"},
}


def normalise(name: str) -> str:
    """Lower-case, strip punctuation and separators — `Z-hori ` -> `zhori`."""
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def load(path: str) -> pd.DataFrame:
    """Read the table and map its headers onto the canonical condition keys."""
    raw = pd.read_csv(path)
    found = {normalise(c): c for c in raw.columns}
    resolved, renamed = {}, []
    for key, _, _ in CONDITIONS:
        accepted = {normalise(key)} | {normalise(a) for a in ALIASES[key]}
        hit = next((found[n] for n in accepted if n in found), None)
        if hit is None:
            raise SystemExit(
                f"{os.path.basename(path)} has no column for '{key}'. "
                f"Columns present: {list(raw.columns)}. Rename one of them, or "
                f"add its spelling to ALIASES.")
        resolved[key] = raw[hit]
        if hit != key:
            renamed.append(f"{hit} -> {key}")
    if renamed:
        print("matched columns by alias: " + ", ".join(renamed))

    out = pd.DataFrame(resolved)
    out.insert(0, "subject", raw[found.get("subject", raw.columns[0])])
    if out[[k for k, _, _ in CONDITIONS]].isna().any().any():
        raise SystemExit(f"{path} has missing values; every subject needs all "
                         "six conditions for a repeated-measures test.")
    return out


def rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    """
    Matched-pairs rank-biserial correlation: (T+ - T-) / (T+ + T-).

    The effect size that belongs with a signed-rank test — the share of the
    signed-rank mass pointing one way. +1 means every pair moved in the same
    direction, 0 means the positive and negative ranks balance. Reported
    because a p-value on n=20 says only that a difference is detectable, not
    whether it is worth anything.
    """
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    t_plus = ranks[d > 0].sum()
    t_minus = ranks[d < 0].sum()
    total = t_plus + t_minus
    return float((t_plus - t_minus) / total) if total else 0.0


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values, kept monotone."""
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m, float)
    running = 0.0
    for rank, idx in enumerate(order):
        value = (m - rank) * pvals[idx]
        running = max(running, value)          # enforce monotonicity
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def run(df: pd.DataFrame):
    keys = [k for k, _, _ in CONDITIONS]
    labels = {k: lab for k, lab, _ in CONDITIONS}

    descriptives = pd.DataFrame({
        "condition": [labels[k] for k in keys],
        "n": [df[k].notna().sum() for k in keys],
        "median": [df[k].median() for k in keys],
        "iqr_low": [df[k].quantile(.25) for k in keys],
        "iqr_high": [df[k].quantile(.75) for k in keys],
        "min": [df[k].min() for k in keys],
        "max": [df[k].max() for k in keys],
        "mean": [df[k].mean() for k in keys],
        "sd": [df[k].std(ddof=1) for k in keys],
    }).round(3)

    stat, p_omnibus = friedmanchisquare(*[df[k].to_numpy() for k in keys])
    n, k = len(df), len(keys)
    kendall_w = stat / (n * (k - 1))

    rows = []
    for a, b in itertools.combinations(keys, 2):
        x, y = df[a].to_numpy(), df[b].to_numpy()
        stat_w, p = wilcoxon(x, y)
        rows.append({
            "condition_a": labels[a], "condition_b": labels[b],
            "median_a": float(np.median(x)), "median_b": float(np.median(y)),
            "median_diff": float(np.median(x) - np.median(y)),
            "W": float(stat_w), "p_raw": float(p),
            "rank_biserial": rank_biserial(x, y),
        })
    pairwise = pd.DataFrame(rows)
    pairwise["p_holm"] = holm(pairwise["p_raw"].tolist())
    pairwise["signif"] = [stars(p) for p in pairwise["p_holm"]]
    pairwise = pairwise.sort_values("p_holm").reset_index(drop=True)

    omnibus = pd.DataFrame([{
        "test": "Friedman", "n_subjects": n, "k_conditions": k,
        "chi2": float(stat), "df": k - 1, "p": float(p_omnibus),
        "kendalls_w": float(kendall_w),
    }])
    return descriptives, omnibus, pairwise.round(6)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _style() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "axes.linewidth": .9,
        "xtick.major.width": .9, "ytick.major.width": .9,
    })


def _p_text(p: float) -> str:
    """
    Three decimals normally, four below .01.

    At three decimals a Holm-adjusted .00132 prints as ".001" and reads as
    though it should carry three stars when it carries two. The extra digit
    appears exactly where that collision happens and nowhere else.
    """
    if p < .001:
        return "<.001"
    return (f"{p:.4f}" if p < .01 else f"{p:.3f}").lstrip("0")


def figure_box(df: pd.DataFrame, pairwise: pd.DataFrame, omnibus: pd.DataFrame,
               path_stem: str) -> None:
    """Distributions, with the contrasts the design was built to answer."""
    _style()
    import matplotlib.pyplot as plt

    keys = [k for k, _, _ in CONDITIONS]
    labels = {k: lab for k, lab, _ in CONDITIONS}
    family = {k: fam for k, _, fam in CONDITIONS}
    lookup = {(r.condition_a, r.condition_b): r for r in pairwise.itertuples()}

    def find(a, b):
        return lookup.get((labels[a], labels[b])) or lookup.get((labels[b], labels[a]))

    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    data = [df[k].to_numpy() for k in keys]
    positions = np.arange(1, len(keys) + 1)
    bp = ax.boxplot(data, positions=positions, widths=.6, showfliers=False,
                    patch_artist=True, medianprops=dict(linewidth=1.8),
                    whiskerprops=dict(linewidth=1.0), capprops=dict(linewidth=1.0))
    for patch, whisker_pair, cap_pair, median, key in zip(
            bp["boxes"], zip(bp["whiskers"][::2], bp["whiskers"][1::2]),
            zip(bp["caps"][::2], bp["caps"][1::2]), bp["medians"], keys):
        edge = EDGE[family[key]]
        patch.set(facecolor=FILL[key], edgecolor=edge, linewidth=1.1)
        median.set_color(edge)
        for artist in (*whisker_pair, *cap_pair):
            artist.set_color(edge)

    # Every subject drawn, because n=20 is small enough that the reader should
    # see the sample rather than a summary of it.
    rng = np.random.default_rng(0)
    for pos, key in zip(positions, keys):
        values = df[key].to_numpy()
        ax.scatter(pos + rng.uniform(-.17, .17, values.size), values,
                   s=13, facecolor="white", edgecolor=EDGE[family[key]],
                   linewidth=.8, alpha=.9, zorder=3)

    ax.set_xticks(positions)
    ax.set_xticklabels([WRAPPED.get(k, labels[k]) for k in keys], fontsize=11)
    ax.set_ylabel("Gaze error (deg)", fontsize=12)
    ax.tick_params(axis="y", labelsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#000000", alpha=.07, linewidth=.8)
    ax.set_axisbelow(True)

    brackets = [
        ("spiral", "eight_spoke"),
        ("spiral", "z_horizontal"),
        ("spiral", "z_vertical"),
        ("cnn_generic", "cnn_explicit"),
        ("spiral", "cnn_explicit"),
    ]
    top = max(v.max() for v in data)
    step = (top - min(v.min() for v in data)) * .115
    level = top + step * .55
    for a, b in brackets:
        row = find(a, b)
        ia, ib = keys.index(a) + 1, keys.index(b) + 1
        lo, hi = min(ia, ib), max(ia, ib)
        ax.plot([lo, lo, hi, hi],
                [level, level + step * .22, level + step * .22, level],
                color="#3d4753", linewidth=.9, clip_on=False)
        ax.text((lo + hi) / 2, level + step * .30, stars(row.p_holm),
                ha="center", va="bottom", fontsize=11, color="#3d4753")
        level += step * .82

    ax.set_ylim(0, level + step * .2)
    chi2 = omnibus.chi2.iloc[0]
    p_om = omnibus.p.iloc[0]
    w = omnibus.kendalls_w.iloc[0]
    p_text = "p < .001" if p_om < .001 else f"p = {p_om:.3f}"
    ax.set_title(
        f"Friedman $\\chi^2$({int(omnibus.df.iloc[0])}) = {chi2:.1f}, {p_text}, "
        f"Kendall's W = {w:.2f}   (n = {int(omnibus.n_subjects.iloc[0])})",
        fontsize=11, color="#3d4753", pad=10, loc="left")
    fig.text(.5, .005, SIG_LEGEND, ha="center", va="bottom",
             fontsize=9.5, color="#5b6672")

    for ext in ("png", "svg"):
        fig.savefig(f"{path_stem}.{ext}", dpi=300,
                    facecolor="white", bbox_inches="tight")
    plt.close(fig)


def figure_matrix(pairwise: pd.DataFrame, path_stem: str) -> None:
    """
    All 15 Holm-adjusted comparisons, on its own.

    The empty first row and last column of a full 6x6 lower triangle carry no
    cells, so they are dropped: the axes then run 'Spiral..last' down and
    'first..SocialEye' across, and every square on the plot holds a result.
    """
    _style()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    keys = [k for k, _, _ in CONDITIONS]
    labels = {k: lab for k, lab, _ in CONDITIONS}
    lookup = {(r.condition_a, r.condition_b): r for r in pairwise.itertuples()}

    def find(a, b):
        return lookup.get((labels[a], labels[b])) or lookup.get((labels[b], labels[a]))

    rows, cols = keys[1:], keys[:-1]
    matrix = np.full((len(rows), len(cols)), np.nan)
    for i, a in enumerate(rows):
        for j, b in enumerate(cols):
            if j <= i:
                matrix[i, j] = find(a, b).p_holm

    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    ax.imshow(np.log10(np.clip(matrix, 1e-6, 1.0)), cmap="Blues_r",
              vmin=np.log10(1e-4), vmax=0, interpolation="nearest")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if j <= i:
                p = matrix[i, j]
                ax.text(j, i, f"{_p_text(p)}\n{stars(p)}", ha="center", va="center",
                        fontsize=12, linespacing=1.5,
                        color="white" if p < .01 else "#243746")
            else:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1,
                                       facecolor="white", edgecolor="none"))
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(rows)))
    ax.set_xticklabels([WRAPPED.get(k, labels[k]) for k in cols],
                       rotation=32, ha="right", fontsize=11.5)
    ax.set_yticklabels([WRAPPED.get(k, labels[k]) for k in rows], fontsize=11.5)
    ax.set_xticks(np.arange(-.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.8)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title("Pairwise comparisons", fontsize=13, color="#243746",
                 pad=14, loc="left")
    # The key goes in the empty upper triangle. Below the axes it collided with
    # the rotated two-line tick labels, and half the plot is blank anyway.
    ax.text(.99, .97, "Wilcoxon signed-rank\nHolm-adjusted p\n\n"
                      "***   p < .001\n**     p < .01\n*       p < .05\n"
                      "ns    not significant",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=11.5, linespacing=1.6, color="#42505f")

    for ext in ("png", "svg"):
        fig.savefig(f"{path_stem}.{ext}", dpi=300,
                    facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    df = load(os.path.join(HERE, "scan_error_by_subject.csv"))
    descriptives, omnibus, pairwise = run(df)

    descriptives.to_csv(os.path.join(HERE, "descriptives.csv"), index=False)
    omnibus.to_csv(os.path.join(HERE, "omnibus_friedman.csv"), index=False)
    pairwise.to_csv(os.path.join(HERE, "pairwise_wilcoxon_holm.csv"), index=False)
    figure_box(df, pairwise, omnibus, os.path.join(HERE, "fig_scan_comparison"))
    figure_matrix(pairwise, os.path.join(HERE, "fig_pairwise_matrix"))

    pd.set_option("display.width", 150)
    print(descriptives.to_string(index=False))
    print()
    print(omnibus.to_string(index=False))
    print()
    print(pairwise[["condition_a", "condition_b", "median_diff", "W",
                    "p_raw", "p_holm", "signif", "rank_biserial"]].to_string(index=False))
    print("\nwrote descriptives.csv, omnibus_friedman.csv, "
          "pairwise_wilcoxon_holm.csv, fig_scan_comparison.{png,svg}, "
          "fig_pairwise_matrix.{png,svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

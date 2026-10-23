"""Paper figures (IEEE TLT, static PDF + PNG). All values are read from results/
(written by src/collect_results.py), so the figures can be redrawn without the raw data.

Fig. 1 Observability: coverage measures and the activity-filter selection function.
Fig. 2 Delay information: R3-R1 gains (test) and EdNet accuracy by delay and prior correctness.
Fig. 3 Learner versus item effects at the retention scale (test).
Fig. 4 Recovery of learner-specific delay slopes under real schedules (simulation).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# --style springer: sans-serif lettering, bare panel letters, files named Fig1..Fig4 (Springer journals).
STYLE = sys.argv[sys.argv.index("--style") + 1] if "--style" in sys.argv else "ieee"
RES = ROOT / "results"
OUT = ROOT / "figures" / "springer" if STYLE == "springer" else ROOT / "figures"
SPRINGER_NAMES = {"fig1_observability": "Fig1", "fig2_delay_information": "Fig2", "fig3_who_vs_what": "Fig3",
                  "fig4_identifiability": "Fig4"}

# Categorical colours checked for colour-vision-deficiency separation; markers give a second encoding.
COLOR = {"EdNet": "#2a78d6", "ASSISTments": "#eb6834", "Duolingo": "#1baf7a"}
MARKER = {"EdNet": "o", "ASSISTments": "s", "Duolingo": "^"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
KEY = {"ednet_pop": "EdNet", "assistments": "ASSISTments", "duolingo": "Duolingo"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "lines.linewidth": 1.6, "lines.markersize": 4.5, "savefig.dpi": 300,
    "pdf.fonttype": 42,
})
if STYLE == "springer":
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]})


def style(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def panel(ax, label):
    if STYLE == "springer":
        # Springer asks for no titles inside illustrations; keep only the panel letter.
        if not label.startswith("("):
            return
        label = label[1:label.index(")")]
    ax.set_title(label, loc="left", fontweight="bold", color=INK)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        stem = SPRINGER_NAMES[name] if STYLE == "springer" else name
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig1_observability():
    coverage = json.loads((RES / "coverage_summary.json").read_text())
    selection = pd.read_csv(RES / "selection_function.csv")
    at50 = selection.loc[selection["min_interactions"].eq(50)].set_index("dataset")["candidate_h180_rate"]
    values = {
        name: [coverage[name]["candidate_h180_rate"], float(at50[name]), coverage[name]["strict_matched_rate"]]
        for name in ("ASSISTments", "EdNet")
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    labels = ["Candidate\ncoverage", "Candidate coverage\nafter ≥50 filter", "Strict matched\ncoverage"]
    x = np.arange(3)
    width = 0.36
    for offset, name in ((-width / 2, "EdNet"), (width / 2, "ASSISTments")):
        bars = ax.bar(x + offset, np.array(values[name]) * 100, width - 0.03, color=COLOR[name], label=name,
                      edgecolor="white", linewidth=0.8)
        for bar, value in zip(bars, values[name]):
            ax.text(bar.get_x() + bar.get_width() / 2, value * 100 + 1.5, f"{value * 100:.1f}",
                    ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylabel("% of eligible learners")
    ax.set_ylim(0, 85)
    ax.legend(frameon=False, loc="upper right" if STYLE == "springer" else "upper left")
    style(ax)
    panel(ax, "(a) Retention observability (180-day window)")

    ax = axes[1]
    for name, key in (("EdNet", "EdNet"), ("ASSISTments", "ASSISTments")):
        part = selection.loc[selection["dataset"].eq(key)]
        ax.plot(part["min_interactions"], part["candidate_h180_rate"] * 100, color=COLOR[name],
                marker=MARKER[name], label=f"{name}: coverage among retained")
        ax.plot(part["min_interactions"], part["observable_candidates_retained_rate"] * 100, color=COLOR[name],
                marker=MARKER[name], linestyle="--", markerfacecolor="white",
                label=f"{name}: observable learners kept")
    ax.axvline(50, color=INK2, linewidth=0.6, linestyle=":")
    ax.text(52, 4, "k = 50", color=INK2, fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xlabel("Activity threshold k (minimum interactions, log scale)")
    ax.set_ylabel("%")
    ax.set_ylim(0, 102)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.30 if STYLE == "springer" else -0.24), ncol=2, fontsize=6.3)
    style(ax)
    panel(ax, "(b) Activity filtering trades reach for apparent observability")
    fig.tight_layout()
    save(fig, "fig1_observability")


def fig2_delay_information():
    test = json.loads((RES / "test_evaluation.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    rows = []
    for key, name in KEY.items():
        for scope, label in (("full_range", "all delays"), ("retention_scale", "≥ 1 day")):
            c = test[key][scope]["contrasts"]["R3_minus_R1"]
            rows.append((name, label, c["learner_weighted"], c["learner_ci"]))
    y = np.arange(len(rows))[::-1]
    for yi, (name, label, value, ci) in zip(y, rows):
        ax.errorbar(value * 100, yi, xerr=[[(value - ci[0]) * 100], [(ci[1] - value) * 100]], fmt=MARKER[name],
                    color=COLOR[name], ecolor=COLOR[name], elinewidth=1.2, capsize=2,
                    markerfacecolor=COLOR[name] if label == "≥ 1 day" else "white")
    ax.axvline(0, color=INK2, linewidth=0.6)
    ax.set_yticks(y, [f"{n}, {l}" for n, _, l in [(r[0], 0, r[1]) for r in rows]])
    ax.set_xlabel("R3 − R1 log-loss improvement (×100)\nlearner-weighted, test learners, 95% CI")
    style(ax, "x")
    panel(ax, "(a) Same-item delay beyond adjacent time")

    # Panel (b): EdNet validation suffix, accuracy by same-item delay band and prior correctness.
    names = ["<1 h", "1 h–1 d", "1–7 d", "7–30 d", "30–90 d", "90–180 d"]
    table = pd.read_csv(RES / "ednet_accuracy_by_delay.csv")
    ax = axes[1]
    for prior, style_kw, label in ((1, {"linestyle": "-"}, "previous attempt correct"),
                                   (0, {"linestyle": "--", "markerfacecolor": "white"}, "previous attempt incorrect")):
        rows_p = table.loc[table["prior_correct"].eq(prior)]
        ax.plot(np.arange(len(rows_p)), rows_p["accuracy"], marker="o", color=COLOR["EdNet"], label=label, **style_kw)
    ax.axhline(0.25, color=INK2, linewidth=0.6, linestyle=":")
    ax.text(5.05, 0.255, "chance (4 options)", color=INK2, fontsize=6.3, ha="right", va="bottom")
    ax.axvspan(-0.5, 1.5, color=GRID, alpha=0.6, linewidth=0)
    ax.text(0.5, 0.04, "< 1 day", color=INK2, fontsize=6.5, ha="center", va="bottom")
    ax.set_xticks(np.arange(len(names)), names)
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Time since the same item was last attempted")
    ax.set_ylabel("Accuracy")
    ax.legend(frameon=False, loc="lower right")
    style(ax)
    panel(ax, "(b) EdNet: accuracy by delay (validation learners)")
    fig.tight_layout()
    save(fig, "fig2_delay_information")
    return table


def fig3_who_what():
    test = json.loads((RES / "test_evaluation.json").read_text())
    components = [("learner_level_gain", "Learner level\n(ability, post-correct shift)"),
                  ("who_slope_gain", "Learner delay slope\n(who)"),
                  ("item_level_gain", "Item level"),
                  ("what_slope_gain", "Item delay slope\n(what)")]
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    base = np.arange(len(components))[::-1] * 1.0
    offsets = {"EdNet": 0.22, "ASSISTments": 0.0, "Duolingo": -0.22}
    for key, name in KEY.items():
        contrasts = test[key]["retention_scale"]["individual_and_item"]["contrasts"]
        for yi, (component, _) in zip(base, components):
            c = contrasts[component]
            value, ci = c["learner_weighted"], c["learner_ci"]
            ax.errorbar(value * 100, yi + offsets[name], xerr=[[(value - ci[0]) * 100], [(ci[1] - value) * 100]],
                        fmt=MARKER[name], color=COLOR[name], ecolor=COLOR[name], elinewidth=1.1, capsize=1.8,
                        label=name if component == "learner_level_gain" else None)
    ax.axvline(0, color=INK2, linewidth=0.6)
    ax.set_yticks(base, [label for _, label in components])
    ax.set_xlabel("Log-loss improvement (×100)\nlearner-weighted, test learners, 95% CI")
    ax.legend(frameon=False, loc="lower right")
    style(ax, "x")
    panel(ax, "Who versus what at the retention scale")
    fig.tight_layout()
    save(fig, "fig3_who_vs_what")


def fig4_identifiability():
    reps = pd.read_csv(RES / "recovery_simulation_replicates.csv")
    observed = json.loads((RES / "learner_effects_v2.json").read_text())
    observed_split = observed["ednet_pop"]["split_half_reliability_of_d"]["min_10"]["spearman_rho_halves"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3))
    specs = [("detected", "Detection rate", "(a) Detection under real schedules"),
             ("recovery_spearman_min10", "Spearman(estimate, truth)", "(b) Recovery of individual slopes"),
             ("split_half_spearman_min10", "Split-half Spearman", "(c) Calibration to observed reliability")]
    for ax, (column, ylabel, title) in zip(axes, specs):
        for (key, name), shift in ((("ednet_pop", "EdNet"), -0.012), (("assistments", "ASSISTments"), 0.012)):
            part = reps.loc[reps["dataset"].eq(key)].groupby("sigma_d")[column]
            if column == "detected":
                rate = part.mean()  # share of replicates with a detection
                ax.plot(rate.index, rate.values, marker=MARKER[name], color=COLOR[name], label=name)
                continue
            # Median over replicates (as reported in the table) with the replicate range as error bars.
            med = part.median().dropna()
            lo, hi = part.min().reindex(med.index), part.max().reindex(med.index)
            x = med.index + shift
            ax.plot(x, med.values, color=COLOR[name], linewidth=1.2)
            ax.errorbar(x, med.values, yerr=[med.values - lo.values, hi.values - med.values], fmt=MARKER[name],
                        color=COLOR[name], ecolor=COLOR[name], elinewidth=0.9, capsize=2, label=name)
        ax.set_xlabel(r"True SD of learner delay slopes, $\sigma_d$")
        ax.set_ylabel(ylabel)
        ax.set_xticks([0, 0.25, 0.5, 1.0])
        # Only the split-half panel has negative values (null replicates); keep the others at [0, 1].
        ax.set_ylim(-0.25 if column == "split_half_spearman_min10" else -0.05, 1.02)
        style(ax)
        panel(ax, title)
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].axhline(0.5, color=INK2, linewidth=0.6, linestyle=":")
    axes[1].text(0.02, 0.53, "usable for ranking", color=INK2, fontsize=6.3, ha="left")
    axes[2].axhline(observed_split, color=COLOR["EdNet"], linewidth=0.9, linestyle="--")
    axes[2].text(0.02, observed_split + 0.05, f"observed EdNet = {observed_split:.2f}", color=INK, fontsize=6.3)
    fig.tight_layout()
    save(fig, "fig4_identifiability")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig1_observability()
    table = fig2_delay_information()
    fig3_who_what()
    fig4_identifiability()
    print(table.to_string(index=False))
    print("written to", OUT)


if __name__ == "__main__":
    main()

# Figures for Benchmark v3 (English labels).
#
#   python3 -m src.benchmark.run_benchmark_v3     (first)
#   python3 scripts/make_figures_v3.py            -> docs/img/en/v3_*.png

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "benchmark_v3"
OUT = ROOT / "docs" / "img" / "en"
OUT.mkdir(parents=True, exist_ok=True)

# same colors as make_figures.py
BLUE, ORANGE, AQUA, GREY, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#7a5cc7"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
})

NICE = {
    "rule_baseline": "Simple rule",
    "cost_regression": "Cost regression",
    "engine_mix_lognormal_km": "Engine (decide once)",
    "adaptive_mix_lognormal_km": "Adaptive engine (chosen)",
    "adaptive_mix_conformal": "Adaptive + conformal bound",
    "lognormal": "Log-normal", "weibull": "Weibull", "km_cause": "Kaplan-Meier by cause",
    "mix_lognormal_km": "Log-normal + KM mix",
}
SEEDS = 3


def regret_by_duration():
    t = pd.read_csv(RES / "subgroup_regret_by_duration.csv")
    methods = ["rule_baseline", "cost_regression", "engine_mix_lognormal_km",
               "adaptive_mix_lognormal_km", "adaptive_mix_conformal"]
    colors = [GREY, PURPLE, ORANGE, BLUE, AQUA]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(t))
    w = 0.16
    for i, (m, c) in enumerate(zip(methods, colors)):
        ax.bar(x + (i - 2) * w, t[m] / SEEDS, w, color=c, label=NICE[m])
    ax.set_xticks(x, [f"{g}\n({n} closures)" for g, n in zip(t["duration_group"], t["closures"])])
    ax.set_ylabel("Regret (million $, per dataset)")
    ax.set_title("Extra cost compared with the best choice in hindsight, by real closure length",
                 loc="left", fontsize=12, weight="bold")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_ylim(0, (t[methods].to_numpy().max() / SEEDS) * 1.3)
    ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "v3_regret_by_duration.png", dpi=200)
    plt.close(fig)


def conformal_coverage():
    c = pd.read_csv(RES / "summary_conformal_coverage.csv")
    c = c[c["model"] == "mix_lognormal_km"].copy()
    c["order"] = (c["group"] != "all").astype(int)
    c = c.sort_values(["order", "group"])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(c))
    ax.bar(x - 0.2, 100 * c["raw_q10_coverage"], 0.38, color=GREY, label="Model's own 10% quantile")
    ax.bar(x + 0.2, 100 * c["conformal_coverage"], 0.38, color=BLUE, label="Conformal lower bound")
    ax.axhline(90, color=ORANGE, lw=1.5, ls="--", label="Target: 90%")
    labels = ["All closures" if g == "all" else g.replace("_", " ") for g in c["group"]]
    ax.set_xticks(x, [f"{l}\n(n={n})" for l, n in zip(labels, c["closures"])], fontsize=9.5)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Closures that lasted at least\nas long as the bound (%)")
    ax.set_title("How often is the \"closed at least this long\" bound true? (log-normal + KM mix, 3 datasets)",
                 loc="left", fontsize=12, weight="bold")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=10, loc="upper left", ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "v3_conformal_coverage.png", dpi=200)
    plt.close(fig)


def calibration():
    d = pd.read_csv(RES / "summary_duration_metrics.csv")
    order = ["lognormal", "weibull", "km_cause", "mix_lognormal_km"]
    d = d.set_index("duration_model").loc[order]
    names = [NICE[m] for m in order]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    panels = [("integrated_brier", "Integrated Brier score\n(lower is better)"),
              ("mean_dynamic_auc", "Mean time-dependent AUC\n(higher is better)"),
              ("d_cal_max_bin_gap", "D-calibration: largest bin gap\n(lower is better)")]
    for ax, (col, title) in zip(axes, panels):
        ax.barh(names, d[col], xerr=d[col + "_std"], color=BLUE, ecolor=INK2, capsize=3)
        ax.set_title(title, fontsize=11, loc="left")
        ax.invert_yaxis()
        ax.xaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        for i, v in enumerate(d[col]):
            ax.text(v * 0.04, i, f"{v:.3f}", va="center", ha="left", fontsize=9.5, color="white", weight="bold")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.suptitle("Duration models: accuracy of the probabilities (mean of 3 datasets)", x=0.01, ha="left",
                 fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "v3_calibration.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    regret_by_duration()
    conformal_coverage()
    calibration()
    print("saved to", OUT)

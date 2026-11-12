# Fair comparison of the methods (Benchmark v3).
#
# What the research suggested (Demsar 2006, Benavoli et al. 2016, Mandi et al. 2024):
#   - use REGRET: how much more a method paid than the best choice in hindsight
#   - two methods  -> Wilcoxon signed-rank test on the same closures
#   - many methods -> Friedman test, then pairwise Wilcoxon with Holm correction
#     (not the Nemenyi mean-rank test)
#   - different seeds of the same simulator are NOT independent datasets,
#     so for the Friedman test the blocks are scenario x seed groups
#   - report results per subgroup (short / long closures, cause), because a
#     dynamic policy does not win everywhere (Ramanujam & Balakrishnan 2014)

import numpy as np
import pandas as pd
from scipy import stats

DURATION_GROUPS = [(0, 1, "under 1 h"), (1, 4, "1-4 h"), (4, 12, "4-12 h"), (12, 1e9, "over 12 h")]


def holm(p_values):
    # Holm step-down correction for many tests
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def regret_per_closure(per_ship, methods):
    # per_ship: one row per test shipment, one cost column per method (+ hindsight_best)
    # -> one row per closure with the regret of every method
    g = per_ship.groupby(["seed", "scenario", "event_id", "cause", "actual_duration_h"], as_index=False)[
        methods + ["hindsight_best"]].sum()
    for m in methods:
        g[m] = g[m] - g["hindsight_best"]
    return g.drop(columns="hindsight_best")


def wilcoxon_vs_chosen(reg, chosen, others):
    # paired test on the same closures: is "chosen" really cheaper than each other method?
    rows = []
    for m in others:
        diff = reg[m] - reg[chosen]          # > 0 means the other method paid more
        nz = diff[diff.abs() > 1e-6]
        if len(nz) < 10:
            p = 1.0
        else:
            p = stats.wilcoxon(nz, alternative="greater").pvalue
        rows.append({
            "method": m,
            "closures_compared": int(len(diff)),
            "closures_different": int(len(nz)),
            "chosen_cheaper_pct": 100 * float((diff > 1e-6).mean()),
            "chosen_more_expensive_pct": 100 * float((diff < -1e-6).mean()),
            "mean_extra_regret_usd": float(diff.mean()),
            "p_value": float(p),
        })
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_value"])
    out["significant_5pct"] = out["p_holm"] < 0.05
    return out.sort_values("mean_extra_regret_usd").reset_index(drop=True)


def friedman_by_blocks(reg, methods, block_cols=("seed", "scenario")):
    # blocks = scenario x seed (24 blocks), value = mean regret per closure in the block
    blocks = reg.groupby(list(block_cols))[methods].mean()
    stat, p = stats.friedmanchisquare(*[blocks[m].to_numpy() for m in methods])
    ranks = blocks.rank(axis=1, method="average").mean().sort_values()
    return {"blocks": int(len(blocks)), "chi2": float(stat), "p_value": float(p)}, ranks.rename("mean_rank")


def pairwise_holm(reg, methods, block_cols=("seed", "scenario")):
    # after Friedman: all pairs, Wilcoxon on the block values, Holm correction
    blocks = reg.groupby(list(block_cols))[methods].mean()
    rows = []
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            d = blocks[a] - blocks[b]
            p = 1.0 if np.allclose(d, 0) else stats.wilcoxon(d).pvalue
            rows.append({"method_a": a, "method_b": b, "mean_diff_usd": float(d.mean()), "p_value": float(p)})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_value"])
    out["significant_5pct"] = out["p_holm"] < 0.05
    return out


def subgroup_table(reg, methods, by):
    # total regret (million $) of every method inside each subgroup, plus the best method there
    if by == "duration_group":
        reg = reg.copy()
        reg["duration_group"] = ""
        for lo, hi, name in DURATION_GROUPS:
            reg.loc[(reg["actual_duration_h"] >= lo) & (reg["actual_duration_h"] < hi), "duration_group"] = name
        order = [g[2] for g in DURATION_GROUPS]
    else:
        order = sorted(reg[by].unique())
    t = reg.groupby(by)[methods].sum() / 1e6
    t = t.loc[[o for o in order if o in t.index]]
    t.insert(0, "closures", reg.groupby(by).size())
    t["best_method"] = t[methods].idxmin(axis=1)
    return t.reset_index()

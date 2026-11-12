# Benchmark v3: same data and methods as v2, but a more careful comparison.
#
#   python3 -m src.benchmark.run_benchmark_v3 --seeds 42 7 2026
#
# Three things are new (see docs/BENCHMARK_V3.md for the reasons and the papers):
#   1. regret + statistical tests + subgroups   (stats_tests.py)
#   2. calibration metrics for the duration models   (survival_metrics.py)
#   3. a conformal lower bound for the closure duration (conformal.py)
#      and one new decision method that uses it: adaptive_mix_conformal
# Results go to results/benchmark_v3/.

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmark import conformal as CF
from src.benchmark import methods as M
from src.benchmark import stats_tests as ST
from src.benchmark import survival_metrics as SM
from src.benchmark.run_benchmark import run_seed

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "benchmark_v3"
CHOSEN = "adaptive_mix_lognormal_km"   # the method we picked in v2
ALPHA = 0.1                            # conformal bound should hold for 90% of closures


def mix(a, b):
    # same model mix as v2: half log-normal samples, half cause-curve samples
    return np.concatenate([a[:, ::2], b[:, 1::2]], axis=1)


def conformal_part(seed, d):
    # split the TRAIN closures again: 75% to fit the models, 25% to calibrate the bound
    ev_tr, ev_te, X_tr, X_te = d["ev_tr"], d["ev_te"], d["X_tr"], d["X_te"]
    rng = np.random.default_rng(seed)
    is_cal = rng.random(len(ev_tr)) < 0.25
    ev_fit, ev_cal = ev_tr[~is_cal], ev_tr[is_cal]
    X_fit, X_cal = X_tr[~is_cal], X_tr[is_cal]

    ln = M.fit_lognormal(X_fit, ev_fit["observed_duration_h"], ev_fit["censored"])
    km = M.fit_km_by_cause(ev_fit)
    models = {
        "lognormal": lambda X, ev: M.duration_samples(ln, X, ev, n=200),
        "km_cause": lambda X, ev: M.duration_samples(km, X, ev, n=200),
    }
    models["mix_lognormal_km"] = lambda X, ev: mix(models["lognormal"](X, ev), models["km_cause"](X, ev))

    rows, bounds = [], {}
    actual = ev_te["actual_duration_h"].to_numpy()
    for name, sample in models.items():
        q_cal = np.quantile(sample(X_cal, ev_cal), ALPHA, axis=1)
        q_te = np.quantile(sample(X_te, ev_te), ALPHA, axis=1)
        # we only use what we could really see: min(T, 72 h) = observed_duration_h
        shift = CF.conformal_shift(q_cal, ev_cal["observed_duration_h"], alpha=ALPHA, c0=72.0)
        L = CF.lower_bound(q_te, shift)
        bounds[name] = L
        rows.append({"seed": seed, "model": name, "group": "all", "closures": len(ev_te),
                     "raw_q10_coverage": CF.coverage(q_te, actual), "conformal_coverage": CF.coverage(L, actual),
                     "median_raw_q10_h": float(np.median(q_te)), "median_conformal_bound_h": float(np.median(L)),
                     "calibration_closures": int(is_cal.sum()), "shift_factor": float(np.exp(-shift))})
        for cause in sorted(ev_te["cause"].unique()):
            m = (ev_te["cause"] == cause).to_numpy()
            rows.append({"seed": seed, "model": name, "group": cause, "closures": int(m.sum()),
                         "raw_q10_coverage": CF.coverage(q_te[m], actual[m]),
                         "conformal_coverage": CF.coverage(L[m], actual[m]),
                         "median_raw_q10_h": float(np.median(q_te[m])), "median_conformal_bound_h": float(np.median(L[m]))})
    return pd.DataFrame(rows), bounds


def adaptive_with_bound(d, L):
    # New decision method: if even the GUARANTEED minimum closure (90%) already makes
    # waiting more expensive than rerouting now, reroute now. Otherwise use the
    # normal adaptive engine. This is a safety rule for urgent shipments.
    sh_te, ev_te = d["sh_te"], d["ev_te"]
    big = d["samples"]["mix_lognormal_km"][1]
    bound = dict(zip(ev_te["event_id"], L))
    by_event = dict(zip(ev_te["event_id"], big))
    actual = dict(zip(ev_te["event_id"], ev_te["actual_duration_h"]))
    costs, levels, forced = [], [], 0
    for shp in sh_te.to_dict("records"):
        e = shp["event_id"]
        if M.wait_costs(shp, [bound[e]])[0] > M.RerouteCache(shp).cost(0.0):
            costs.append(shp["cost_level_1"])
            levels.append(1)
            forced += 1
        else:
            lv, co = M.adaptive_policy(shp, by_event[e], actual[e])
            costs.append(co)
            levels.append(lv)
    return np.array(costs, dtype=float), np.array(levels), forced


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", type=int, default=[42, 7, 2026])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    per_ship_all, dur_rows, conf_all, forced_info = [], [], [], {}
    for seed in args.seeds:
        _, _, d = run_seed(seed, keep_details=True)
        ev_tr, ev_te, sh_te = d["ev_tr"], d["ev_te"], d["sh_te"]

        # ---- 2. duration model metrics (200 samples per closure) ----
        for name, (_, big) in d["samples"].items():
            row = SM.all_metrics(big, ev_te["observed_duration_h"], ev_te["censored"].to_numpy(bool),
                                 ev_tr["observed_duration_h"], ev_tr["censored"].to_numpy(bool))
            dur_rows.append({"seed": seed, "duration_model": name, **row})
        print("  duration metrics: done")

        # ---- 3. conformal bound + new decision method ----
        conf, bounds = conformal_part(seed, d)
        conf_all.append(conf)
        costs, _, forced = adaptive_with_bound(d, bounds["mix_lognormal_km"])
        forced_info[seed] = {"shipments": len(sh_te), "forced_reroute": forced}
        print(f"  conformal: done ({forced} shipments rerouted by the bound)")

        # ---- per shipment costs for the tests ----
        ps = d["per_ship"].copy()
        ps["adaptive_mix_conformal"] = costs
        cause = dict(zip(ev_te["event_id"], ev_te["cause"]))
        ps.insert(0, "seed", seed)
        ps.insert(1, "scenario", sh_te["scenario"].to_numpy())
        ps.insert(2, "event_id", sh_te["event_id"].to_numpy())
        ps.insert(3, "cause", sh_te["event_id"].map(cause).to_numpy())
        ps.insert(4, "actual_duration_h", sh_te["event_id"].map(dict(zip(ev_te["event_id"], ev_te["actual_duration_h"]))).to_numpy())
        per_ship_all.append(ps)

    per_ship = pd.concat(per_ship_all, ignore_index=True)
    dur = pd.DataFrame(dur_rows)
    conf = pd.concat(conf_all, ignore_index=True)
    dur.to_csv(OUT / "duration_metrics_by_seed.csv", index=False)
    conf.to_csv(OUT / "conformal_coverage_by_seed.csv", index=False)

    dur_sum = dur.drop(columns="seed").groupby("duration_model").agg(["mean", "std"])
    dur_sum.columns = [a + ("" if b == "mean" else "_std") for a, b in dur_sum.columns]
    dur_sum = dur_sum.sort_values("integrated_brier")
    dur_sum.to_csv(OUT / "summary_duration_metrics.csv")
    conf_sum = conf.groupby(["model", "group"])[["closures", "raw_q10_coverage", "conformal_coverage",
                                                 "median_raw_q10_h", "median_conformal_bound_h"]].agg(
        {"closures": "sum", "raw_q10_coverage": "mean", "conformal_coverage": "mean",
         "median_raw_q10_h": "mean", "median_conformal_bound_h": "mean"}).reset_index()
    conf_sum.to_csv(OUT / "summary_conformal_coverage.csv", index=False)

    # ---- 1. regret, tests, subgroups ----
    skip = ["seed", "scenario", "event_id", "cause", "actual_duration_h", "hindsight_best",
            "always_reroute_now", "always_wait_30m", "always_hold_3h", "never_reroute"]
    methods = [c for c in per_ship.columns if c not in skip]
    reg = ST.regret_per_closure(per_ship, methods)
    reg.to_csv(OUT / "regret_per_closure.csv", index=False)

    regret_sum = pd.DataFrame({
        "total_regret_musd": reg[methods].sum() / 1e6 / len(args.seeds),
        "mean_regret_per_closure_usd": reg[methods].mean(),
        "median_regret_per_closure_usd": reg[methods].median(),
        "closures_with_zero_regret_pct": 100 * (reg[methods] < 1e-6).mean(),
    }).sort_values("total_regret_musd")
    regret_sum.index.name = "method"
    regret_sum.to_csv(OUT / "summary_regret.csv")

    fried, ranks = ST.friedman_by_blocks(reg, methods)
    ranks.to_csv(OUT / "friedman_mean_ranks.csv")
    top = list(ranks.index[:6])
    pair = ST.pairwise_holm(reg, top)
    pair.to_csv(OUT / "pairwise_holm_top6.csv", index=False)
    wil = ST.wilcoxon_vs_chosen(reg, CHOSEN, [m for m in methods if m != CHOSEN])
    wil.to_csv(OUT / "wilcoxon_holm_vs_chosen.csv", index=False)

    sub_dur = ST.subgroup_table(reg, methods, "duration_group")
    sub_cause = ST.subgroup_table(reg, methods, "cause")
    sub_dur.to_csv(OUT / "subgroup_regret_by_duration.csv", index=False)
    sub_cause.to_csv(OUT / "subgroup_regret_by_cause.csv", index=False)

    meta = {"seeds": args.seeds, "chosen_in_v2": CHOSEN, "alpha": ALPHA,
            "friedman_seed_x_scenario": fried, "top6_by_mean_rank": top,
            "conformal_forced_reroutes": forced_info, "closures_tested": int(len(reg))}
    with open(OUT / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n## Regret (million $ per seed, lower is better)\n")
    print(regret_sum.round(3).head(12).to_string())
    print("\n## Friedman:", fried)
    print(ranks.round(2).head(10).to_string())
    print("\n## Wilcoxon vs", CHOSEN)
    print(wil.round(4).to_string(index=False))
    print("\n## Pairwise (top 6)\n")
    print(pair.round(4).to_string(index=False))
    print("\n## Duration metrics\n")
    print(dur_sum.round(3).to_string())
    print("\n## Conformal (all closures)\n")
    print(conf_sum[conf_sum["group"] == "all"].round(3).to_string(index=False))
    print("\n## Subgroups by duration\n")
    print(sub_dur[["duration_group", "closures", "rule_baseline", CHOSEN, "adaptive_mix_conformal",
                   "engine_mix_lognormal_km", "cost_regression", "best_method"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

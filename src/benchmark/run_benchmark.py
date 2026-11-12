# Benchmark v2: try every technique on the same data and the same test split.
#
#   python3 -m src.benchmark.run_benchmark --seeds 42 7 2026
#
# For every seed (= a different random synthetic dataset) we:
#   1. split the closures into train / test (same rule as v1)
#   2. fit 3 duration models and score them
#   3. run every decision method on the test shipments
#   4. save the results to results/benchmark_v2/
# Missing datasets are generated first.

import os

# on my Mac sklearn is super slow with many threads
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.benchmark import methods as M
from src.model.features import event_features, shipment_features
from src.model.utils import c_index, split_events

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "benchmark_v2"
ACTIONS = ["reroute_now", "wait_30m_then_reroute", "wait_3h_then_reroute", "wait_until_reopen"]
REAL_COST = {"reroute_now": "cost_level_1", "wait_30m_then_reroute": "cost_level_2",
             "wait_3h_then_reroute": "cost_level_3", "wait_until_reopen": "cost_always_wait"}


def load_or_make(seed):
    folder = ROOT / "data" / "synthetic" / f"seed_{seed}"
    if not (folder / "shipments.csv").exists():
        print(f"generating dataset for seed {seed} ...")
        subprocess.run([sys.executable, "-m", "src.data_gen.generate", "--seed", str(seed)], cwd=ROOT, check=True)
    return pd.read_csv(folder / "events.csv"), pd.read_csv(folder / "shipments.csv")


def realized_cost(sh, actions):
    # real cost of the chosen action for every shipment
    costs = []
    for i, a in enumerate(actions):
        costs.append(sh[REAL_COST[a]].iloc[i])
    return np.array(costs)


def score_method(name, family, sh, levels, costs, fit_s, decide_s):
    y = sh["level_hindsight"].to_numpy()
    levels = np.asarray(levels)
    row = {
        "method": name,
        "family": family,
        "total_cost_musd": costs.sum() / 1e6,
        "accuracy": accuracy_score(y, levels),
        "macro_f1": f1_score(y, levels, average="macro"),
        "level1_recall": recall_score(y, levels, labels=[1], average="macro", zero_division=0),
        "level2_recall": recall_score(y, levels, labels=[2], average="macro", zero_division=0),
        "level3_recall": recall_score(y, levels, labels=[3], average="macro", zero_division=0),
        "elpaso_cost_usd": costs[(sh["scenario"] == "elpaso_2026_replay").to_numpy()].sum(),
        "fit_seconds": fit_s,
        "ms_per_shipment": 1000 * decide_s / len(sh),
    }
    for scn in sorted(sh["scenario"].unique()):
        row["cost_" + scn] = costs[(sh["scenario"] == scn).to_numpy()].sum() / 1e6
    return row


def run_seed(seed, keep_details=False):
    # keep_details=True also returns the cost of every method for every test shipment
    # and the fitted duration samples (used by Benchmark v3)
    events, shipments = load_or_make(seed)
    is_test = split_events(events, 0.2, 0)
    test_ids = set(events.loc[is_test, "event_id"])
    ev_tr, ev_te = events[~is_test], events[is_test]
    sh_tr = shipments[~shipments["event_id"].isin(test_ids)].reset_index(drop=True)
    sh_te = shipments[shipments["event_id"].isin(test_ids)].reset_index(drop=True)
    X_all = event_features(events)  # features from the full table (same missing-value fill everywhere)
    X_tr, X_te = X_all.loc[ev_tr.index], X_all.loc[ev_te.index]
    print(f"\n=== seed {seed}: {len(ev_tr)} train / {len(ev_te)} test closures, {len(sh_te)} test shipments ===")

    rows, dur_rows = [], []
    per_ship = {}

    def add(name, family, sh, levels, costs, fit_s, decide_s):
        costs = np.asarray(costs, dtype=float)
        per_ship[name] = costs
        rows.append(score_method(name, family, sh, levels, costs, fit_s, decide_s))

    test_records = sh_te.to_dict("records")

    # reference policies (no model)
    for name, col, lvl in [("always_reroute_now", "cost_level_1", 1), ("always_wait_30m", "cost_level_2", 2),
                           ("always_hold_3h", "cost_level_3", 3), ("never_reroute", "cost_always_wait", 3)]:
        add(name, "reference", sh_te, np.full(len(sh_te), lvl), sh_te[col].to_numpy(), 0, 0)
    add("rule_baseline", "reference", sh_te, sh_te["level_rule_baseline"],
                             sh_te["cost_rule_baseline"].to_numpy(), 0, 0)
    add("hindsight_best", "reference", sh_te, sh_te["level_hindsight"],
                             sh_te["cost_hindsight_best"].to_numpy(), 0, 0)

    # duration models + expected cost engine + adaptive engine
    fitters = {
        "lognormal": lambda: M.fit_lognormal(X_tr, ev_tr["observed_duration_h"], ev_tr["censored"]),
        "weibull": lambda: M.fit_weibull(X_tr, ev_tr["observed_duration_h"], ev_tr["censored"]),
        "km_cause": lambda: M.fit_km_by_cause(ev_tr),
    }
    # fit every duration model once, keep its samples (40 for the engine, 200 for the adaptive engine)
    fitted_samples, fit_times = {}, {}
    for dname, fit in fitters.items():
        t0 = time.time()
        fitted = fit()
        fit_times[dname] = time.time() - t0
        fitted_samples[dname] = (M.duration_samples(fitted, X_te, ev_te, n=40),
                                 M.duration_samples(fitted, X_te, ev_te, n=200))
    # model mix: half of the samples from the log-normal model, half from the cause curves (fatter tail)
    fitted_samples["mix_lognormal_km"] = tuple(
        np.concatenate([fitted_samples["lognormal"][k][:, ::2], fitted_samples["km_cause"][k][:, 1::2]], axis=1)
        for k in range(2))
    fit_times["mix_lognormal_km"] = fit_times["lognormal"] + fit_times["km_cause"]

    engine_expected = {}
    for dname in fitted_samples:
        samples, big = fitted_samples[dname]
        fit_s = fit_times[dname]

        # duration model quality
        actual = ev_te["actual_duration_h"].to_numpy()
        med = M.median_prediction(samples)
        low, high = np.quantile(samples, 0.1, axis=1), np.quantile(samples, 0.9, axis=1)
        dur_rows.append({
            "duration_model": dname,
            "c_index": c_index(med, actual, ev_te["censored"].to_numpy(bool)),
            "median_abs_log_error": float(np.median(np.abs(np.log(med) - np.log(actual)))),
            "coverage_80pct": float(np.mean((actual >= low) & (actual <= high))),
            "brier_open_after_30m": float(np.mean((np.mean(samples > 0.5, axis=1) - (actual > 0.5)) ** 2)),
            "brier_open_after_3h": float(np.mean((np.mean(samples > 3.0, axis=1) - (actual > 3.0)) ** 2)),
        })

        by_event = dict(zip(ev_te["event_id"], samples))
        by_event_big = dict(zip(ev_te["event_id"], big))
        actual_by_event = dict(zip(ev_te["event_id"], ev_te["actual_duration_h"]))

        # expected cost engine (v1 idea)
        t0 = time.time()
        acts, exp_list = [], []
        for shp in test_records:
            exp = M.expected_cost_actions(shp, by_event[shp["event_id"]])
            exp_list.append([exp[a] for a in ACTIONS])
            acts.append(M.pick_action(exp))
        dec_s = time.time() - t0
        engine_expected[dname] = np.array(exp_list)
        add(f"engine_{dname}", "expected_cost_engine", sh_te,
                                 [M.ACTION_LEVEL[a] for a in acts], realized_cost(sh_te, acts), fit_s, dec_s)

        # adaptive engine (re-decides at every check time)
        t0 = time.time()
        lv, co = [], []
        for shp in test_records:
            level, cost = M.adaptive_policy(shp, by_event_big[shp["event_id"]], actual_by_event[shp["event_id"]])
            lv.append(level)
            co.append(cost)
        dec_s = time.time() - t0
        add(f"adaptive_{dname}", "adaptive_engine", sh_te, lv, np.array(co), fit_s, dec_s)
        print(f"  {dname}: done")

    # machine learning on shipment features
    F_tr = shipment_features(sh_tr, events)
    F_te = shipment_features(sh_te, events)
    y_tr = sh_tr["best_action_hindsight"]
    cost_tr = sh_tr[[REAL_COST[a] for a in ACTIONS]].to_numpy()

    classifiers = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
        "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced",
                                                n_jobs=1, random_state=0),
        "gradient_boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                                            class_weight="balanced", random_state=0),
    }
    for cname, clf in classifiers.items():
        t0 = time.time()
        clf.fit(F_tr, y_tr)
        fit_s = time.time() - t0
        t0 = time.time()
        acts = list(clf.predict(F_te))
        dec_s = time.time() - t0
        add(cname, "classifier", sh_te, [M.ACTION_LEVEL[a] for a in acts],
                                 realized_cost(sh_te, acts), fit_s, dec_s)
        print(f"  {cname}: done")

    # cost-sensitive: mistakes that cost a lot get a bigger weight
    sorted_costs = np.sort(cost_tr, axis=1)
    weight = 1 + np.log1p(np.maximum(0, sorted_costs[:, 1] - sorted_costs[:, 0]))
    t0 = time.time()
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0)
    clf.fit(F_tr, y_tr, sample_weight=weight)
    fit_s = time.time() - t0
    t0 = time.time()
    acts = list(clf.predict(F_te))
    dec_s = time.time() - t0
    add("gradient_boosting_cost_weighted", "classifier", sh_te,
                             [M.ACTION_LEVEL[a] for a in acts], realized_cost(sh_te, acts), fit_s, dec_s)
    print("  cost-weighted classifier: done")

    # cost regression: one model per action predicts its cost, we pick the cheapest
    t0 = time.time()
    pred = np.zeros((len(sh_te), len(ACTIONS)))
    for j in range(len(ACTIONS)):
        reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0)
        reg.fit(F_tr, cost_tr[:, j])
        pred[:, j] = reg.predict(F_te)
    fit_s = time.time() - t0
    acts = [ACTIONS[j] for j in pred.argmin(axis=1)]
    add("cost_regression", "cost_regression", sh_te, [M.ACTION_LEVEL[a] for a in acts],
                             realized_cost(sh_te, acts), fit_s, 0)
    print("  cost regression: done")

    # ensemble: average of the engine's expected cost and the regression's predicted cost
    for dname in ["lognormal", "mix_lognormal_km"]:
        avg = (engine_expected[dname] + pred) / 2
        acts = [ACTIONS[j] for j in avg.argmin(axis=1)]
        add(f"ensemble_engine_{dname}_plus_regression", "ensemble", sh_te,
                                 [M.ACTION_LEVEL[a] for a in acts], realized_cost(sh_te, acts), fit_s, 0)
    print("  ensemble: done")

    res = pd.DataFrame(rows)
    res.insert(0, "seed", seed)
    dur = pd.DataFrame(dur_rows)
    dur.insert(0, "seed", seed)
    if keep_details:
        details = {"per_ship": pd.DataFrame(per_ship), "samples": fitted_samples, "fit_times": fit_times,
                   "ev_tr": ev_tr, "ev_te": ev_te, "X_tr": X_tr, "X_te": X_te, "sh_te": sh_te}
        return res, dur, details
    return res, dur


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", type=int, default=[42, 7, 2026])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    all_res, all_dur = [], []
    for seed in args.seeds:
        res, dur = run_seed(seed)
        all_res.append(res)
        all_dur.append(dur)
    res = pd.concat(all_res, ignore_index=True)
    dur = pd.concat(all_dur, ignore_index=True)
    res.to_csv(OUT / "methods_by_seed.csv", index=False)
    dur.to_csv(OUT / "duration_models_by_seed.csv", index=False)

    # savings compared with the rule baseline and the hindsight best, per seed
    rule = res[res["method"] == "rule_baseline"].set_index("seed")["total_cost_musd"]
    best = res[res["method"] == "hindsight_best"].set_index("seed")["total_cost_musd"]
    res["saving_vs_rule_pct"] = 100 * (1 - res["total_cost_musd"] / res["seed"].map(rule))
    res["gap_closed_pct"] = 100 * (res["seed"].map(rule) - res["total_cost_musd"]) / (res["seed"].map(rule) - res["seed"].map(best))

    cols = ["total_cost_musd", "saving_vs_rule_pct", "gap_closed_pct", "accuracy", "macro_f1",
            "level1_recall", "level2_recall", "elpaso_cost_usd", "fit_seconds", "ms_per_shipment"]
    summary = res.groupby(["method", "family"])[cols].agg(["mean", "std"])
    summary.columns = [a + ("" if b == "mean" else "_std") for a, b in summary.columns]
    summary = summary.sort_values("total_cost_musd").reset_index()
    summary.to_csv(OUT / "summary_methods.csv", index=False)
    dur_summary = dur.groupby("duration_model").agg(["mean", "std"]).drop(columns="seed")
    dur_summary.columns = [a + ("" if b == "mean" else "_std") for a, b in dur_summary.columns]
    dur_summary.to_csv(OUT / "summary_duration_models.csv")

    # wins per seed
    model_rows = res[~res["family"].isin(["reference"])]
    winners = model_rows.loc[model_rows.groupby("seed")["total_cost_musd"].idxmin(), ["seed", "method"]]

    meta = {"seeds": args.seeds, "winner_by_seed": winners.to_dict("records"),
            "best_on_average": summary[~summary["family"].isin(["reference"])].iloc[0]["method"]}
    with open(OUT / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    pd.set_option("display.width", 250)
    print("\n## Methods (mean over seeds, sorted by total cost)\n")
    print(summary[["method", "family", "total_cost_musd", "total_cost_musd_std", "saving_vs_rule_pct",
                   "gap_closed_pct", "accuracy", "level1_recall", "level2_recall", "elpaso_cost_usd",
                   "ms_per_shipment"]].round(3).to_string(index=False))
    print("\n## Duration models (mean over seeds)\n")
    print(dur_summary.round(3).to_string())
    print("\nwinner by seed:", winners.to_dict("records"))


if __name__ == "__main__":
    main()

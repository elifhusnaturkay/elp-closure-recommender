# Checks how sure we can be about the benchmark result.
#
#   python3 scripts/validate_results.py
#
# For every test closure (3 datasets) we compute the real cost of
#   - the chosen method (adaptive engine + log-normal / Kaplan-Meier mix)
#   - the first version (expected cost engine + log-normal)
#   - the simple rule, "always reroute now" and the hindsight best
# Then we resample the closures 2000 times (bootstrap) to get:
#   - a 95% interval for the saving compared with the simple rule
#   - how often the chosen method is cheaper than the rule
# Results go to results/validation/.

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark import methods as M
from src.model.features import event_features
from src.model.utils import split_events

OUT = ROOT / "results" / "validation"
OUT.mkdir(parents=True, exist_ok=True)
REAL_COST = {"reroute_now": "cost_level_1", "wait_30m_then_reroute": "cost_level_2",
             "wait_3h_then_reroute": "cost_level_3", "wait_until_reopen": "cost_always_wait"}

rows = []
for seed in [7, 42, 2026]:
    folder = ROOT / "data" / "synthetic" / f"seed_{seed}"
    events = pd.read_csv(folder / "events.csv")
    ships = pd.read_csv(folder / "shipments.csv")
    is_test = split_events(events, 0.2, 0)
    ev_tr, ev_te = events[~is_test], events[is_test]
    X = event_features(events)

    # same models as in the benchmark
    ln = M.fit_lognormal(X.loc[ev_tr.index], ev_tr["observed_duration_h"], ev_tr["censored"])
    km = M.fit_km_by_cause(ev_tr)
    ln40 = M.duration_samples(ln, X.loc[ev_te.index], ev_te, n=40)
    ln200 = M.duration_samples(ln, X.loc[ev_te.index], ev_te, n=200)
    km200 = M.duration_samples(km, X.loc[ev_te.index], ev_te, n=200)
    mix = np.concatenate([ln200[:, ::2], km200[:, 1::2]], axis=1)

    for i, ev in enumerate(ev_te.to_dict("records")):
        for shp in ships[ships["event_id"] == ev["event_id"]].to_dict("records"):
            _, chosen_cost = M.adaptive_policy(shp, mix[i], ev["actual_duration_h"])
            v1_action = M.pick_action(M.expected_cost_actions(shp, ln40[i]))
            rows.append({
                "seed": seed, "event_id": ev["event_id"], "scenario": ev["scenario"],
                "chosen": chosen_cost, "first_version": shp[REAL_COST[v1_action]],
                "rule": shp["cost_rule_baseline"], "reroute_all": shp["cost_level_1"],
                "best": shp["cost_hindsight_best"],
            })
    print(f"seed {seed} done")

df = pd.DataFrame(rows)
by_event = df.groupby(["seed", "event_id", "scenario"])[["chosen", "first_version", "rule", "reroute_all", "best"]].sum().reset_index()
by_event.to_csv(OUT / "cost_per_test_closure.csv", index=False)

# bootstrap over closures
rng = np.random.default_rng(0)
n = len(by_event)
B = 2000
savings, wins, gap = [], 0, []
for _ in range(B):
    idx = rng.integers(0, n, n)
    s = by_event.iloc[idx][["chosen", "rule", "best"]].sum()
    savings.append(1 - s["chosen"] / s["rule"])
    gap.append((s["rule"] - s["chosen"]) / (s["rule"] - s["best"]))
    wins += s["chosen"] < s["rule"]
savings = np.array(savings)
gap = np.array(gap)
pd.DataFrame({"saving_vs_rule": savings, "gap_closed": gap}).to_csv(OUT / "bootstrap_samples.csv", index=False)

# closure-by-closure comparison
diff = by_event["chosen"] - by_event["rule"]
result = {
    "test_closures": int(n),
    "test_shipments": int(len(df)),
    "saving_vs_rule_pct": round(100 * (1 - by_event["chosen"].sum() / by_event["rule"].sum()), 1),
    "saving_vs_rule_95pct_interval": [round(100 * np.quantile(savings, 0.025), 1), round(100 * np.quantile(savings, 0.975), 1)],
    "gap_closed_pct": round(100 * (by_event["rule"].sum() - by_event["chosen"].sum()) / (by_event["rule"].sum() - by_event["best"].sum()), 1),
    "gap_closed_95pct_interval": [round(100 * np.quantile(gap, 0.025), 1), round(100 * np.quantile(gap, 0.975), 1)],
    "prob_cheaper_than_rule_bootstrap_pct": round(100 * wins / B, 1),
    "closures_cheaper_than_rule_pct": round(100 * float((diff < 0).mean()), 1),
    "closures_equal_to_rule_pct": round(100 * float((diff.abs() < 1).mean()), 1),
    "closures_more_expensive_than_rule_pct": round(100 * float((diff > 0).mean()), 1),
    "closures_at_hindsight_best_pct": round(100 * float(((by_event["chosen"] - by_event["best"]).abs() < 1).mean()), 1),
    "saving_vs_reroute_all_pct": round(100 * (1 - by_event["chosen"].sum() / by_event["reroute_all"].sum()), 1),
    "first_version_saving_vs_rule_pct": round(100 * (1 - by_event["first_version"].sum() / by_event["rule"].sum()), 1),
}
with open(OUT / "validation.json", "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps(result, indent=2))

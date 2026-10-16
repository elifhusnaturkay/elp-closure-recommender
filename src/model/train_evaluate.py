# Trains the models and tests them on closures they have never seen.
#
# python3 -m src.model.train_evaluate --data data/synthetic/seed_42
#
# Saves:
#   models/duration_model.json        (used later by the demo)
#   results/model_eval_<name>/        metrics.json, policy_costs.csv, test_predictions.csv, report.txt

import os

# on my Mac the classifier was super slow with many threads (6 min -> 20 s with 1 thread)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.data_gen.generate import ACTION_LEVEL
from src.model import duration_model as dm
from src.model.decision import recommend
from src.model.features import event_features, shipment_features
from src.model.utils import c_index, split_events

ROOT = Path(__file__).resolve().parents[2]

# which cost column belongs to which action
REAL_COST = {
    "reroute_now": "cost_level_1",
    "wait_30m_then_reroute": "cost_level_2",
    "wait_3h_then_reroute": "cost_level_3",
    "wait_until_reopen": "cost_always_wait",
}


def level_scores(y_true, y_pred):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 3),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 3),
        "level_1_recall": round(recall_score(y_true, y_pred, labels=[1], average="macro", zero_division=0), 3),
        "level_1_precision": round(precision_score(y_true, y_pred, labels=[1], average="macro", zero_division=0), 3),
        "confusion_matrix_rows_true_cols_pred_levels_1_2_3": confusion_matrix(y_true, y_pred, labels=[1, 2, 3]).tolist(),
    }


parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/synthetic/seed_42")
parser.add_argument("--test-share", type=float, default=0.2)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

data = ROOT / args.data
events = pd.read_csv(data / "events.csv")
shipments = pd.read_csv(data / "shipments.csv")
out = ROOT / "results" / ("model_eval_" + data.name)
out.mkdir(parents=True, exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)

# train / test split
is_test = split_events(events, args.test_share, args.seed)
test_ids = set(events.loc[is_test, "event_id"])
ev_train = events[~is_test]
ev_test = events[is_test]
sh_train = shipments[~shipments["event_id"].isin(test_ids)].reset_index(drop=True)
sh_test = shipments[shipments["event_id"].isin(test_ids)].reset_index(drop=True)
print(f"train events: {len(ev_train)}, test events: {len(ev_test)}, test shipments: {len(sh_test)}")

# 1) duration model
t0 = time.time()
model = dm.fit_duration_model(event_features(ev_train), ev_train["observed_duration_h"], ev_train["censored"])
dm.save_model(model, ROOT / "models" / "duration_model.json")

X_test = event_features(ev_test)
pred_median = dm.predict_median(model, X_test)
actual = ev_test["actual_duration_h"].to_numpy()
samples = dm.duration_samples(model, X_test, n=40)
low = np.quantile(samples, 0.1, axis=1)
high = np.quantile(samples, 0.9, axis=1)
p_longer_30m = dm.prob_longer_than(model, X_test, 0.5)
p_longer_3h = dm.prob_longer_than(model, X_test, 3.0)

duration_results = {
    "test_events": int(len(ev_test)),
    "c_index": round(c_index(pred_median, actual, ev_test["censored"].to_numpy(bool)), 3),
    "median_abs_log_error": round(float(np.median(np.abs(np.log(pred_median) - np.log(actual)))), 3),
    "coverage_80pct_interval": round(float(np.mean((actual >= low) & (actual <= high))), 3),
    "brier_longer_than_30m": round(float(np.mean((p_longer_30m - (actual > 0.5)) ** 2)), 4),
    "brier_longer_than_3h": round(float(np.mean((p_longer_3h - (actual > 3.0)) ** 2)), 4),
    "sigma": round(float(np.exp(model["log_sigma"])), 3),
    "duration_multiplier_per_1sd": dm.feature_effects(model),
}
print(f"duration model done ({time.time() - t0:.1f} s)")

# 2) decision engine on every test shipment
t0 = time.time()
samples_of_event = dict(zip(ev_test["event_id"], samples))
actions, levels, p30, p3h = [], [], [], []
for row in sh_test.to_dict("records"):
    rec = recommend(row, samples_of_event[row["event_id"]])
    actions.append(rec["action"])
    levels.append(rec["level"])
    p30.append(rec["p_open_within_30m"])
    p3h.append(rec["p_open_within_3h"])
sh_test["engine_action"] = actions
sh_test["engine_level"] = levels
sh_test["engine_p_open_30m"] = p30
sh_test["engine_p_open_3h"] = p3h
print(f"decision engine done ({time.time() - t0:.1f} s)")

# 3) classifier to compare with (learns the label directly)
t0 = time.time()
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced", random_state=0)
clf.fit(shipment_features(sh_train, events), sh_train["best_action_hindsight"])
sh_test["clf_action"] = clf.predict(shipment_features(sh_test, events))
sh_test["clf_level"] = sh_test["clf_action"].map(ACTION_LEVEL)
print(f"classifier done ({time.time() - t0:.1f} s)")

# real cost of what each model chose
engine_cost, clf_cost = [], []
for _, r in sh_test.iterrows():
    engine_cost.append(r[REAL_COST[r["engine_action"]]])
    clf_cost.append(r[REAL_COST[r["clf_action"]]])
sh_test["cost_engine"] = engine_cost
sh_test["cost_classifier"] = clf_cost

# compare all policies
policies = {
    "always_level_1_reroute_now": "cost_level_1",
    "always_level_2_wait_30m": "cost_level_2",
    "always_level_3_wait_3h": "cost_level_3",
    "always_wait_never_reroute": "cost_always_wait",
    "rule_baseline": "cost_rule_baseline",
    "classifier_gradient_boosting": "cost_classifier",
    "expected_cost_engine": "cost_engine",
    "hindsight_best_lower_bound": "cost_hindsight_best",
}
by_scenario = sh_test.groupby("scenario")[list(policies.values())].sum() / 1e6
by_scenario.columns = list(policies)
by_scenario.loc["ALL"] = by_scenario.sum()
policy_costs = by_scenario.T.round(3)
policy_costs.to_csv(out / "policy_costs.csv")

ep = sh_test[sh_test["scenario"] == "elpaso_2026_replay"]
y = sh_test["level_hindsight"]
metrics = {
    "data": args.data,
    "split": {"train_events": int(len(ev_train)), "test_events": int(len(ev_test)),
              "train_shipments": int(len(sh_train)), "test_shipments": int(len(sh_test))},
    "duration_model": duration_results,
    "levels": {
        "rule_baseline": level_scores(y, sh_test["level_rule_baseline"]),
        "classifier_gradient_boosting": level_scores(y, sh_test["clf_level"]),
        "expected_cost_engine": level_scores(y, sh_test["engine_level"]),
    },
    "total_cost_musd_all_test": policy_costs["ALL"].to_dict(),
    "elpaso_2026_replay": {
        "shipments": int(len(ep)),
        "engine_actions": ep["engine_action"].value_counts().to_dict(),
        "engine_cost_usd": round(float(ep["cost_engine"].sum()), 2),
        "reroute_now_cost_usd": round(float(ep["cost_level_1"].sum()), 2),
    },
}
with open(out / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
sh_test.to_csv(out / "test_predictions.csv", index=False)

short = {k: v for k, v in duration_results.items() if k != "duration_multiplier_per_1sd"}
report = [
    "# Model evaluation on unseen closures", "",
    f"Train/test events: {len(ev_train)}/{len(ev_test)}; test shipments: {len(sh_test)}", "",
    "## Duration model", json.dumps(short, indent=2), "",
    "## Level metrics", json.dumps(metrics["levels"], indent=2), "",
    "## Total cost by policy (USD millions)", policy_costs.to_string(), "",
    "## El Paso 2026 replay", json.dumps(metrics["elpaso_2026_replay"], indent=2),
]
with open(out / "report.txt", "w") as f:
    f.write("\n".join(report))
print("\n".join(report))

# Prints a summary of a generated dataset: how many levels of each kind and
# how much each policy would cost.
#
# python3 -m src.data_gen.summarize data/synthetic/seed_42

import sys
from pathlib import Path

import pandas as pd

POLICIES = {
    "always_level_1 (reroute now)": "cost_level_1",
    "always_level_2 (wait 30 min)": "cost_level_2",
    "always_level_3 (wait 3 h)": "cost_level_3",
    "always_wait (never reroute)": "cost_always_wait",
    "rule_baseline (announced vs TTS)": "cost_rule_baseline",
    "hindsight_best (upper bound)": "cost_hindsight_best",
}

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic/seed_42")
shp = pd.read_csv(folder / "shipments.csv")
ev = pd.read_csv(folder / "events.csv")

print("## Events per scenario\n")
table = ev.groupby("scenario").agg(events=("event_id", "count"),
                                   median_actual_h=("actual_duration_h", "median"),
                                   max_actual_h=("actual_duration_h", "max"))
print(table.round(2).to_string())

print("\n## Hindsight level mix (share of shipments)\n")
mix = pd.crosstab(shp["scenario"], shp["level_hindsight"], normalize="index").round(3)
mix.columns = ["level_" + str(c) for c in mix.columns]
mix["shipments"] = shp.groupby("scenario").size()
print(mix.to_string())

print("\n## Hindsight best action (share of shipments)\n")
print(pd.crosstab(shp["scenario"], shp["best_action_hindsight"], normalize="index").round(3).to_string())

print("\n## Total cost by policy (USD, millions)\n")
costs = shp.groupby("scenario")[list(POLICIES.values())].sum() / 1e6
costs.columns = list(POLICIES)
costs.loc["ALL"] = costs.sum()
costs = costs.round(2)
print(costs.T.to_string())

print("\n## Rule baseline accuracy vs hindsight level\n")
correct = shp["level_rule_baseline"] == shp["level_hindsight"]
print(correct.groupby(shp["scenario"]).mean().round(3).to_frame("accuracy").to_string())

costs.T.to_csv(folder / "summary_policy_costs.csv")

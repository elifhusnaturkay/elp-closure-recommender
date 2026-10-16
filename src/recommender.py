# Prototype recommendation system (Benchmark v2 winner: adaptive engine + log-normal/Kaplan-Meier mix).
#
# Train once on a synthetic dataset:
#   python3 -m src.recommender train --data data/synthetic/seed_42
# Get recommendations for a closure (at the alert, or after some hours if ELP is still closed):
#   python3 -m src.recommender recommend --event 1001
#   python3 -m src.recommender recommend --event 1729 --hours 3
# Replay a whole closure (re-decides at every check time, then shows the real result):
#   python3 -m src.recommender replay --event 1729
#
# The system only recommends. A human decides.

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmark import methods as M
from src.data_gen.generate import best_option, reroute_options
from src.model import duration_model as dm
from src.model.features import event_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT / "models" / "recommender_v2.json"
N_SAMPLES = 200
LEVEL_TEXT = {1: "Level 1 - reroute now", 2: "Level 2 - wait 30 min, then look again", 3: "Level 3 - hold, look again later"}


def train(data_folder):
    data = ROOT / data_folder
    events = pd.read_csv(data / "events.csv")
    X = event_features(events)
    lognormal = dm.fit_duration_model(X, events["observed_duration_h"], events["censored"])
    km = M.fit_km_by_cause(events)["model"]
    model = {
        "method": "adaptive engine + mix of log-normal and Kaplan-Meier (Benchmark v2 winner)",
        "trained_on": data_folder,
        "lognormal": lognormal,
        "km_cause": {cause: {"times": t.tolist(), "surv": s.tolist(), "tmax": tmax} for cause, (t, s, tmax) in km.items()},
        "announced_median": float(events["announced_duration_h"].median()),
    }
    MODEL_FILE.parent.mkdir(exist_ok=True)
    with open(MODEL_FILE, "w") as f:
        json.dump(model, f)
    print(f"saved {MODEL_FILE} (trained on {len(events)} closures)")


def load_model():
    with open(MODEL_FILE) as f:
        model = json.load(f)
    km = {c: (np.array(v["times"]), np.array(v["surv"]), v["tmax"]) for c, v in model["km_cause"].items()}
    model["_ln"] = {"kind": "lognormal", "model": model["lognormal"]}
    model["_km"] = {"kind": "km_cause", "model": km}
    return model


def closure_samples(model, event_row, events_table):
    # possible durations for one closure: half from the log-normal model, half from the cause curve
    X = event_features(events_table)
    row = events_table.index[events_table["event_id"] == event_row["event_id"]]
    one = events_table.loc[row]
    ln = M.duration_samples(model["_ln"], X.loc[row], one, n=N_SAMPLES)[0]
    km = M.duration_samples(model["_km"], X.loc[row], one, n=N_SAMPLES)[0]
    return np.concatenate([ln[::2], km[1::2]])


def recommend(model, event_row, shipments, events_table, hours_passed=0.0):
    samples = closure_samples(model, event_row, events_table)
    out = []
    for shp in shipments.to_dict("records"):
        d = M.decide_at(shp, samples, hours_passed)
        best = best_option(reroute_options(shp, hours_passed), shp)
        out.append({
            "shipment_id": shp["shipment_id"],
            "commodity": shp["commodity"],
            "criticality": shp["criticality"],
            "destination": shp["destination"],
            "level": M.level_from_first_decision(d) if hours_passed == 0 else None,
            "action": d["action"],
            "next_check_h": d["next_check_h"] if d["action"] != "reroute_now" else None,
            "best_reroute": f'{best["mode"]}:{best["via"]}',
            "cost_reroute_now": round(d["expected_cost"]["reroute_now"]),
            "cost_wait_next": round(d["expected_cost"]["wait_until_next_check"]),
            "cost_hold": round(d["expected_cost"]["hold_until_reopen"]),
            "p_open_30m": round(d["p_open_within_30m"], 2),
            "p_open_3h": round(d["p_open_within_3h"], 2),
        })
    return pd.DataFrame(out), samples


def replay(model, event_row, shipments, events_table):
    # what would the system have done during the whole closure, and what did it cost?
    samples = closure_samples(model, event_row, events_table)
    actual = event_row["actual_duration_h"]
    rows = []
    for shp in shipments.to_dict("records"):
        level, cost = M.adaptive_policy(shp, samples, actual)
        rows.append({"shipment_id": shp["shipment_id"], "commodity": shp["commodity"], "level_at_alert": level,
                     "system_cost": round(cost), "reroute_now_cost": round(shp["cost_level_1"]),
                     "never_reroute_cost": round(shp["cost_always_wait"]), "best_possible": round(shp["cost_hindsight_best"])})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_train = sub.add_parser("train")
    p_train.add_argument("--data", default="data/synthetic/seed_42")
    for name in ["recommend", "replay"]:
        p = sub.add_parser(name)
        p.add_argument("--event", type=int, required=True)
        p.add_argument("--data", default="data/synthetic/seed_42")
        if name == "recommend":
            p.add_argument("--hours", type=float, default=0.0, help="hours since the closure started (ELP still closed)")
    args = parser.parse_args()

    if args.cmd == "train":
        train(args.data)
        return

    model = load_model()
    events = pd.read_csv(ROOT / args.data / "events.csv")
    shipments = pd.read_csv(ROOT / args.data / "shipments.csv")
    ev = events[events["event_id"] == args.event].iloc[0]
    ships = shipments[shipments["event_id"] == args.event]
    announced = "unknown" if ev["announced_unknown"] else f'{ev["announced_duration_h"]} h'
    print(f'Closure #{args.event}: {ev["cause"]}, started {ev["start_time"]}, announced {announced}, {len(ships)} shipments')
    pd.set_option("display.width", 220)

    if args.cmd == "recommend":
        table, samples = recommend(model, ev, ships, events, args.hours)
        still = samples[samples > args.hours]
        print(f"{args.hours} h passed. Predicted remaining closure: median {np.median(still) - args.hours:.1f} h, "
              f"90% within {np.quantile(still, 0.9) - args.hours:.1f} h")
        if args.hours == 0:
            print(table["level"].map(LEVEL_TEXT).value_counts().to_string())
        print(table.to_string(index=False))
    else:
        table = replay(model, ev, ships, events)
        print(f'Real closure: {ev["actual_duration_h"]} h')
        print(table.to_string(index=False))
        print(f'\nTOTAL  system: ${table["system_cost"].sum():,}   reroute all now: ${table["reroute_now_cost"].sum():,}   '
              f'never reroute: ${table["never_reroute_cost"].sum():,}   best possible: ${table["best_possible"].sum():,}')
    print("\nThe system only recommends. A human decides.")


if __name__ == "__main__":
    main()

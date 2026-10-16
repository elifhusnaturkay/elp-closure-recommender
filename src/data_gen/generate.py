# Generates the synthetic dataset (airport closures at El Paso + affected shipments).
#
# How to run (from the cite folder):
#   python3 -m src.data_gen.generate --seed 42
#   python3 -m src.data_gen.generate --seed 7 --scenarios drone_incursions long_closures
#
# Output goes to data/synthetic/seed_<seed>/

import argparse
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import network as N
from .scenarios import SCENARIOS

ROOT = Path(__file__).resolve().parents[2]
SIM_START = datetime(2025, 1, 1)
SIM_DAYS = 638  # until 2026-09-30

# monsoon storms are in summer, dust storms in spring (weight for each month)
MONTH_WEIGHTS = {
    "weather_thunderstorm": [1, 1, 1, 2, 3, 6, 9, 9, 6, 2, 1, 1],
    "weather_dust_wind":    [2, 6, 8, 8, 5, 2, 1, 1, 1, 1, 2, 2],
}

# which level each action belongs to
ACTION_LEVEL = {"reroute_now": 1, "wait_30m_then_reroute": 2, "wait_3h_then_reroute": 3, "wait_until_reopen": 3}


def pick(rng, weights):
    # pick one key from a dict of weights
    keys = list(weights)
    p = np.array([weights[k] for k in keys], dtype=float)
    p = p / p.sum()
    return keys[rng.choice(len(keys), p=p)]


def random_start_time(rng, cause, night_share):
    month_w = MONTH_WEIGHTS.get(cause)
    for _ in range(100):
        day = SIM_START + timedelta(days=int(rng.integers(0, SIM_DAYS)))
        if month_w is None:
            break
        if rng.random() < month_w[day.month - 1] / max(month_w):
            break
    if rng.random() < night_share:
        hour = int(rng.choice([22, 23, 0, 1, 2, 3, 4, 5]))
    else:
        hour = int(rng.integers(6, 22))
    minute = int(rng.integers(0, 60))
    return day.replace(hour=hour, minute=minute)


def make_event(rng, event_id, scenario_name, sc):
    if "fixed_event" in sc:
        # the real El Paso case
        fixed = sc["fixed_event"]
        cause = fixed["cause"]
        start = datetime.fromisoformat(fixed["start"])
        actual = fixed["actual_h"]
        announced = fixed["announced_h"]
        unknown = False
        long_tfr = fixed["long_tfr"]
    else:
        cause = pick(rng, sc["cause_weights"])
        cp = C.CAUSES[cause]
        start = random_start_time(rng, cause, sc["night_share"])
        scale = sc.get("duration_scale", 1.0)
        actual = cp["median_h"] * scale * math.exp(rng.normal(0, cp["sigma"]))
        actual = round(max(actual, 0.25), 2)

        long_tfr = rng.random() < cp["p_long_tfr"]
        unknown = False
        if not long_tfr:
            unknown = rng.random() < cp["p_unknown"]

        if long_tfr:
            announced = C.LONG_TFR_H
        elif unknown:
            announced = np.nan
        else:
            low, high = cp["announce"]
            announced = round(actual * rng.uniform(low, high), 2)

    is_weather = cause.startswith("weather")
    if is_weather:
        weather_severity = int(rng.integers(1, 4))
    else:
        weather_severity = int(rng.random() < 0.15)
    if is_weather:
        ground_stops = int(rng.poisson(4))
    else:
        ground_stops = int(rng.poisson(1.5))
    if cause == "drone_sighting":
        drone_reports = int(rng.poisson(3))
    else:
        drone_reports = int(rng.poisson(0.3))

    event = {
        "event_id": event_id,
        "scenario": scenario_name,
        "airport": "ELP",
        "cause": cause,
        "start_time": start.strftime("%Y-%m-%d %H:%M"),
        "hour_of_day": start.hour,
        "start_clock_h": round(start.hour + start.minute / 60, 2),
        "day_of_week": start.weekday(),
        "month": start.month,
        "announced_duration_h": announced,
        "announced_unknown": int(unknown),
        "long_tfr_announced": int(long_tfr),
        "weather_severity": weather_severity,
        "concurrent_ground_stops": ground_stops,
        "drone_reports_24h": drone_reports,
        # the columns below are only known AFTER the closure (do not use them as model input!)
        "actual_duration_h": actual,
        "observed_duration_h": min(actual, C.OBSERVATION_WINDOW_H),
        "censored": int(actual > C.OBSERVATION_WINDOW_H),
    }
    return event


# cost of the different options
def truck_cost(miles, mult):
    return max(C.TRUCK_MIN_CHARGE, miles * C.TRUCK_RATE_PER_MI * mult)


def drive_hours(miles, team=False):
    hours = miles / C.TRUCK_MPH
    if team:
        return hours
    # single driver must rest 10 h after every 11 h of driving
    rests = math.floor(max(hours - 1e-9, 0) / C.HOS_DRIVE_H)
    return hours + rests * C.HOS_REST_H


def hours_to_next_flight(clock_h, departures):
    clock = clock_h % 24
    waits = []
    for d in departures:
        waits.append((d - clock) % 24)
    return min(waits)


def late_cost(arrival_h, shp):
    late_h = max(0.0, arrival_h - shp["deadline_h"])
    if late_h == 0:
        return 0.0, 0.0
    fixed = min(C.SLA_FIXED_CAP, C.SLA_FIXED_SHARE * shp["value_usd"])
    return late_h, late_h * shp["penalty_per_h"] + fixed


def wait_elp_option(shp, actual_h):
    # keep the original plan: fly from El Paso when it opens again
    backlog = min(C.REOPEN_BACKLOG_MAX_H, C.REOPEN_BACKLOG_PER_H * actual_h)
    depart = max(shp["planned_departure_h"], actual_h + backlog)
    arrival = depart + C.AIR_HANDLING_H + N.FLIGHT_H["ELP"][shp["destination"]]
    return {"mode": "wait_elp", "via": "ELP", "transport_cost": 0.0, "arrival_h": arrival}


def reroute_options(shp, t):
    # all the ways to reroute if we decide t hours after the closure started
    dest = shp["destination"]
    kg = shp["weight_kg"]
    refund = C.AIR_REFUND_SHARE * shp["original_air_cost"]
    surge = 1.0 + min(C.SPOT_SURGE_CAP, C.SPOT_SURGE_PER_H * t)
    options = []

    # 1) truck to another airport, then fly
    for alt in N.ALTERNATE_AIRPORTS:
        miles = N.ROAD_MI_FROM_ELP[alt]
        ready = t + C.TRUCK_PICKUP_H + drive_hours(miles) + C.ALT_TENDER_CUTOFF_H
        depart = ready + hours_to_next_flight(shp["closure_start_clock_h"] + ready, N.ALT_CARGO_DEPARTURES[alt])
        cost = (truck_cost(miles, C.TRUCK_EXPEDITE_MULT) + kg * C.AIR_RATE_PER_KG * C.AIR_NFO_MULT) * surge
        options.append({
            "mode": "truck_to_alt_airport_air", "via": alt,
            "transport_cost": cost + C.REROUTE_FIXED_FEE - refund,
            "arrival_h": depart + N.FLIGHT_H[alt][dest] + C.ALT_DEST_HANDLING_H,
        })

    miles = N.ROAD_MI_FROM_ELP[dest]
    # 2) truck all the way
    options.append({
        "mode": "truck_direct", "via": "road",
        "transport_cost": truck_cost(miles, C.TRUCK_EXPEDITE_MULT) * surge + C.REROUTE_FIXED_FEE - refund,
        "arrival_h": t + C.TRUCK_PICKUP_H + drive_hours(miles),
    })
    # 3) truck with two drivers (faster, more expensive)
    options.append({
        "mode": "team_truck_direct", "via": "road",
        "transport_cost": truck_cost(miles, C.TEAM_TRUCK_MULT) * surge + C.REROUTE_FIXED_FEE - refund,
        "arrival_h": t + C.TRUCK_PICKUP_H + drive_hours(miles, team=True),
    })
    # 4) train from Santa Teresa
    options.append({
        "mode": "intermodal_rail", "via": "STT",
        "transport_cost": miles * C.INTERMODAL_RATE_PER_MI + 2 * C.DRAYAGE_PER_END + C.REROUTE_FIXED_FEE - refund,
        "arrival_h": t + 1.0 + shp["rail_wait_h"] + N.RAIL_TRANSIT_H[dest] + 2.0,
    })
    return options


def score(opt, shp):
    # add lateness and total cost to an option
    late_h, lc = late_cost(opt["arrival_h"], shp)
    result = dict(opt)
    result["late_h"] = round(late_h, 2)
    result["late_cost"] = round(lc, 2)
    result["transport_cost"] = round(opt["transport_cost"], 2)
    result["arrival_h"] = round(opt["arrival_h"], 2)
    result["total_cost"] = round(result["transport_cost"] + lc, 2)
    result["meets_deadline"] = int(late_h == 0)
    return result


def best_option(options, shp):
    best = None
    for o in options:
        s = score(o, shp)
        if best is None or s["total_cost"] < best["total_cost"]:
            best = s
    return best


def policy_outcome(shp, actual_h, wait_h):
    # wait some hours. if El Paso opened -> keep plan, else take the cheapest reroute
    if actual_h <= wait_h:
        return score(wait_elp_option(shp, actual_h), shp)
    return best_option(reroute_options(shp, wait_h), shp)


def rule_level(announced_h, unknown, tts_h):
    # simple rule to compare with: announced duration vs time to survive
    if unknown or np.isnan(announced_h):
        return 2
    if announced_h > tts_h:
        return 1
    if announced_h > 0.5 * tts_h:
        return 2
    return 3


def make_shipments(rng, ev, sc, first_id):
    n = 1 + int(rng.poisson(sc["shipments_mean"]))
    rows = []
    option_rows = []
    for i in range(n):
        commodity = pick(rng, sc["commodity_weights"])
        cp = C.COMMODITIES[commodity]
        dest = pick(rng, sc["dest_weights"])
        kg = round(float(rng.uniform(*cp["kg"])), 1)
        value = round(kg * float(rng.uniform(*cp["value_per_kg"])), 2)
        planned_dep = round(float(rng.uniform(0, 4)), 2)
        planned_arr = planned_dep + C.AIR_HANDLING_H + N.FLIGHT_H["ELP"][dest]
        slack = round(float(rng.uniform(*cp["slack_h"])) * sc.get("slack_scale", 1.0), 2)
        rail_wait = round(float(rng.uniform(*C.RAIL_WAIT_RANGE_H)), 2)

        shp = {
            "shipment_id": first_id + i,
            "event_id": ev["event_id"],
            "scenario": ev["scenario"],
            "commodity": commodity,
            "criticality": cp["criticality"],
            "penalty_per_h": cp["penalty_per_h"],
            "origin": "ELP",
            "destination": dest,
            "weight_kg": kg,
            "value_usd": value,
            "planned_mode": "air",
            "planned_departure_h": planned_dep,
            "planned_arrival_h": round(planned_arr, 2),
            "deadline_h": round(planned_arr + slack, 2),
            "slack_h": slack,
            "original_air_cost": round(kg * C.AIR_RATE_PER_KG, 2),
            "rail_wait_h": rail_wait,
            "closure_start_clock_h": ev["start_clock_h"],
        }
        # time to survive = how long El Paso can stay closed and we are still on time
        shp["tts_h"] = round(shp["deadline_h"] - C.AIR_HANDLING_H - N.FLIGHT_H["ELP"][dest], 2)
        shp["level_rule_baseline"] = rule_level(ev["announced_duration_h"], ev["announced_unknown"], shp["tts_h"])

        # cost of each level if we knew the real duration
        actual = ev["actual_duration_h"]
        out1 = policy_outcome(shp, actual, C.LEVEL_WAIT_H[1])
        out2 = policy_outcome(shp, actual, C.LEVEL_WAIT_H[2])
        out3 = policy_outcome(shp, actual, C.LEVEL_WAIT_H[3])
        wait_all = score(wait_elp_option(shp, actual), shp)
        for level, out in [(1, out1), (2, out2), (3, out3)]:
            shp[f"cost_level_{level}"] = out["total_cost"]
            shp[f"choice_level_{level}"] = out["mode"] + ":" + out["via"]
        shp["cost_always_wait"] = wait_all["total_cost"]
        shp["cost_rule_baseline"] = shp[f"cost_level_{shp['level_rule_baseline']}"]

        # label = cheapest action (level 3 = wait 2-3 h and look again, so "wait until reopen" is level 3 too)
        # if two actions cost the same we take the one with the shorter wait (order of this list)
        actions = [
            ("wait_30m_then_reroute", out2["total_cost"]),
            ("wait_3h_then_reroute", out3["total_cost"]),
            ("wait_until_reopen", wait_all["total_cost"]),
            ("reroute_now", out1["total_cost"]),
        ]
        best_action, best_cost = actions[0]
        for name, cost in actions[1:]:
            if cost < best_cost:
                best_action, best_cost = name, cost
        shp["best_action_hindsight"] = best_action
        shp["level_hindsight"] = ACTION_LEVEL[best_action]
        shp["cost_hindsight_best"] = best_cost
        rows.append(shp)

        # save all options at the moment of the alert (t = 0) for the demo
        all_opts = [wait_elp_option(shp, actual)] + reroute_options(shp, 0.0)
        for o in all_opts:
            s = score(o, shp)
            s["shipment_id"] = shp["shipment_id"]
            s["event_id"] = ev["event_id"]
            s["decision_time_h"] = 0.0
            option_rows.append(s)
    return rows, option_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenarios", nargs="*", default=list(SCENARIOS), choices=list(SCENARIOS))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.out:
        out = Path(args.out)
    else:
        out = ROOT / "data" / "synthetic" / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    events = []
    shipments = []
    options = []
    for idx, name in enumerate(args.scenarios):
        sc = SCENARIOS[name]
        rng = np.random.default_rng([args.seed, idx])  # same seed -> same data
        for _ in range(sc["n_events"]):
            ev = make_event(rng, len(events) + 1, name, sc)
            events.append(ev)
            rows, opts = make_shipments(rng, ev, sc, len(shipments) + 1)
            shipments.extend(rows)
            options.extend(opts)

    pd.DataFrame(events).to_csv(out / "events.csv", index=False)
    pd.DataFrame(shipments).to_csv(out / "shipments.csv", index=False)
    opt_cols = ["shipment_id", "event_id", "decision_time_h", "mode", "via", "transport_cost",
                "arrival_h", "late_h", "late_cost", "total_cost", "meets_deadline"]
    pd.DataFrame(options)[opt_cols].to_csv(out / "options.csv.gz", index=False, compression="gzip")

    node_rows = []
    for node_id, (name, typ, lat, lon) in N.NODES.items():
        node_rows.append({"node_id": node_id, "name": name, "type": typ, "lat": lat, "lon": lon})
    pd.DataFrame(node_rows).to_csv(out / "nodes.csv", index=False)

    # save the settings so the experiment can be repeated
    params = {}
    for key, value in vars(C).items():
        if key.isupper():
            params[key] = value
    meta = {
        "seed": args.seed,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scenarios": {s: SCENARIOS[s]["description"] for s in args.scenarios},
        "counts": {"events": len(events), "shipments": len(shipments), "options": len(options)},
        "parameters": params,
    }
    with open(out / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)

    print(f"Wrote {len(events)} events, {len(shipments)} shipments, {len(options)} options -> {out}")


if __name__ == "__main__":
    main()

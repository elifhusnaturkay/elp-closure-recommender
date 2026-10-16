# Turns the tables into numbers the models can use.
# Only things we know when the alert comes in are used.
# (no actual duration, no costs, no labels -> that would be cheating)

import numpy as np
import pandas as pd

CAUSES = ["weather_thunderstorm", "weather_dust_wind", "drone_sighting",
          "security_threat", "equipment_atc", "runway_incident"]
COMMODITIES = ["fasteners", "retail_goods", "electronics", "medical_supplies", "perishables",
               "auto_parts_jit", "semiconductor_tools", "space_hardware"]
DESTINATIONS = ["BRO", "IAH", "SAT", "DFW"]


def event_features(events):
    X = pd.DataFrame(index=events.index)

    # one column per cause (one-hot)
    for c in CAUSES:
        X["cause_" + c] = (events["cause"] == c).astype(float)

    # announced duration. if unknown we fill with the median and set a flag
    announced = events["announced_duration_h"].fillna(events["announced_duration_h"].median())
    X["announced_log_h"] = np.log1p(announced)
    X["announced_unknown"] = events["announced_unknown"].astype(float)
    X["long_tfr_announced"] = events["long_tfr_announced"].astype(float)

    # time of day (sin/cos so 23:00 and 01:00 are close)
    hour = events["hour_of_day"]
    X["night"] = ((hour >= 22) | (hour < 6)).astype(float)
    X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    X["monsoon_season"] = events["month"].between(6, 9).astype(float)
    X["dust_season"] = events["month"].between(2, 5).astype(float)
    X["weather_severity"] = events["weather_severity"].astype(float)
    X["concurrent_ground_stops"] = events["concurrent_ground_stops"].astype(float)
    X["drone_reports_24h"] = events["drone_reports_24h"].astype(float)
    return X


def shipment_features(shipments, events):
    # event features for the event of each shipment
    ev = event_features(events.set_index("event_id"))
    X = ev.loc[shipments["event_id"]].reset_index(drop=True)
    X.index = shipments.index

    for c in COMMODITIES:
        X["commodity_" + c] = (shipments["commodity"] == c).astype(float)
    for d in DESTINATIONS:
        X["dest_" + d] = (shipments["destination"] == d).astype(float)

    X["criticality"] = shipments["criticality"].astype(float)
    X["log_penalty_per_h"] = np.log1p(shipments["penalty_per_h"])
    X["log_weight_kg"] = np.log1p(shipments["weight_kg"])
    X["log_value_usd"] = np.log1p(shipments["value_usd"])
    X["tts_h"] = shipments["tts_h"].astype(float)
    X["slack_h"] = shipments["slack_h"].astype(float)
    X["planned_departure_h"] = shipments["planned_departure_h"].astype(float)
    X["closure_start_clock_h"] = shipments["closure_start_clock_h"].astype(float)
    return X

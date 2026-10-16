# Different scenarios to test the system.
# Each one changes what causes the closure, what cargo we carry and where it goes.

BASE_CAUSE_WEIGHTS = {
    "weather_thunderstorm": 0.30, "weather_dust_wind": 0.15, "drone_sighting": 0.20,
    "security_threat": 0.10, "equipment_atc": 0.17, "runway_incident": 0.08,
}
BASE_COMMODITY_WEIGHTS = {
    "fasteners": 0.15, "retail_goods": 0.20, "electronics": 0.15, "medical_supplies": 0.08,
    "perishables": 0.10, "auto_parts_jit": 0.15, "semiconductor_tools": 0.07, "space_hardware": 0.10,
}
BASE_DEST_WEIGHTS = {"BRO": 0.25, "IAH": 0.30, "SAT": 0.20, "DFW": 0.25}

SCENARIOS = {
    "mixed_baseline": {
        "description": "Realistic mix of all causes, cargo types and destinations. Main training set.",
        "n_events": 1000, "shipments_mean": 15,
        "cause_weights": BASE_CAUSE_WEIGHTS, "commodity_weights": BASE_COMMODITY_WEIGHTS,
        "dest_weights": BASE_DEST_WEIGHTS, "night_share": 0.25,
    },
    "elpaso_2026_replay": {
        "description": "Replay of the real 10-11 Feb 2026 ELP closure: security TFR announced for 10 days "
                       "at 23:30 MST, lifted after ~7.4 h. One event, many shipments.",
        "n_events": 1, "shipments_mean": 60,
        "fixed_event": {"cause": "security_threat", "start": "2026-02-10 23:30",
                        "actual_h": 7.4, "announced_h": 240.0, "long_tfr": True},
        "cause_weights": {"security_threat": 1.0}, "commodity_weights": BASE_COMMODITY_WEIGHTS,
        "dest_weights": BASE_DEST_WEIGHTS, "night_share": 1.0,
    },
    "weather_ground_stops": {
        "description": "Summer monsoon thunderstorms and spring dust storms: frequent, mostly short closures.",
        "n_events": 300, "shipments_mean": 15,
        "cause_weights": {"weather_thunderstorm": 0.65, "weather_dust_wind": 0.35},
        "commodity_weights": BASE_COMMODITY_WEIGHTS, "dest_weights": BASE_DEST_WEIGHTS, "night_share": 0.2,
    },
    "drone_incursions": {
        "description": "Drone sightings and security threats near the border: uncertain, often over-announced.",
        "n_events": 300, "shipments_mean": 15,
        "cause_weights": {"drone_sighting": 0.65, "security_threat": 0.35},
        "commodity_weights": BASE_COMMODITY_WEIGHTS, "dest_weights": BASE_DEST_WEIGHTS, "night_share": 0.4,
    },
    "long_closures": {
        "description": "Gatwick-like long closures (runway incidents, serious security events).",
        "n_events": 150, "shipments_mean": 15,
        "cause_weights": {"runway_incident": 0.6, "security_threat": 0.4},
        "commodity_weights": BASE_COMMODITY_WEIGHTS, "dest_weights": BASE_DEST_WEIGHTS, "night_share": 0.25,
        "duration_scale": 2.5,
    },
    "space_launch_campaign": {
        "description": "Launch campaign at Starbase: many mission-critical space parts going to Brownsville.",
        "n_events": 200, "shipments_mean": 15,
        "cause_weights": BASE_CAUSE_WEIGHTS,
        "commodity_weights": {"space_hardware": 0.45, "semiconductor_tools": 0.15, "electronics": 0.15,
                              "fasteners": 0.15, "retail_goods": 0.10},
        "dest_weights": {"BRO": 0.75, "IAH": 0.15, "SAT": 0.05, "DFW": 0.05}, "night_share": 0.25,
    },
    "maquiladora_peak": {
        "description": "Cross-border manufacturing peak: just-in-time auto and electronics parts, daytime.",
        "n_events": 200, "shipments_mean": 20,
        "cause_weights": BASE_CAUSE_WEIGHTS,
        "commodity_weights": {"auto_parts_jit": 0.45, "electronics": 0.25, "semiconductor_tools": 0.10,
                              "fasteners": 0.10, "retail_goods": 0.10},
        "dest_weights": {"BRO": 0.10, "IAH": 0.25, "SAT": 0.30, "DFW": 0.35}, "night_share": 0.05,
    },
    "critical_cargo_stress_test": {
        "description": "Stress test for demos: long and uncertain closures, mostly critical cargo, tight "
                       "deadlines. Produces many level 1 cases.",
        "n_events": 150, "shipments_mean": 15,
        "cause_weights": {"runway_incident": 0.35, "security_threat": 0.35, "drone_sighting": 0.30},
        "commodity_weights": {"space_hardware": 0.30, "auto_parts_jit": 0.30, "medical_supplies": 0.20,
                              "semiconductor_tools": 0.20},
        "dest_weights": BASE_DEST_WEIGHTS, "night_share": 0.25,
        "duration_scale": 1.5, "slack_scale": 0.4,
    },
}

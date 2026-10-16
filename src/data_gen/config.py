# All the numbers used to generate the dataset.
# Sources are in the project report. "ASSUMPTION" = my own estimate.

# freight prices
TRUCK_RATE_PER_MI = 2.41       # DAT van spot rate, Feb 2026
TRUCK_EXPEDITE_MULT = 1.30     # ASSUMPTION: expedited truck is 30% more
TEAM_TRUCK_MULT = 1.70         # ASSUMPTION: team drivers (no rest stops)
TRUCK_MIN_CHARGE = 600.0       # ASSUMPTION
INTERMODAL_RATE_PER_MI = 1.39  # FreightWaves intermodal spot, Feb 2026
DRAYAGE_PER_END = 450.0        # ASSUMPTION: truck to/from the rail ramp
AIR_RATE_PER_KG = 3.00         # middle of $1.50-4.50/kg (low confidence)
AIR_NFO_MULT = 2.0             # ASSUMPTION: last minute air booking costs 2x
AIR_REFUND_SHARE = 0.5         # ASSUMPTION: half of the original air booking is refunded
REROUTE_FIXED_FEE = 150.0      # ASSUMPTION: paperwork / rebooking fee

# speeds and times (hours)
TRUCK_MPH = 50.0               # average truck speed with stops
HOS_DRIVE_H = 11.0             # FMCSA: max 11 h driving...
HOS_REST_H = 10.0              # ...then 10 h off duty
TRUCK_PICKUP_H = 1.5           # ASSUMPTION: time until the truck arrives
AIR_HANDLING_H = 3.0           # ASSUMPTION: airport handling for the ELP flight
REOPEN_BACKLOG_PER_H = 0.15    # ASSUMPTION: extra delay after reopening, per closed hour
REOPEN_BACKLOG_MAX_H = 6.0
RAIL_WAIT_RANGE_H = (4.0, 20.0)  # ASSUMPTION: waiting for the next train
ALT_TENDER_CUTOFF_H = 2.0      # ASSUMPTION: cargo must be at the alternate airport 2 h before the flight
ALT_DEST_HANDLING_H = 1.0
SPOT_SURGE_PER_H = 0.08        # ASSUMPTION: prices go up 8% per hour as everybody reroutes
SPOT_SURGE_CAP = 0.60          # max +60%

# levels: how long we wait before rerouting
LEVEL_WAIT_H = {1: 0.0, 2: 0.5, 3: 3.0}

# lateness
SLA_FIXED_SHARE = 0.02         # ASSUMPTION: 2% of cargo value as late penalty
SLA_FIXED_CAP = 5000.0

# closure causes
# real duration = median_h * exp(normal(0, sigma))  (lognormal)
# checked against real cases: Newark 2019 ~1-2 h, El Paso 2026 ~7.4 h, Gatwick 2018 ~33 h
# announce = announced duration is actual * random(low, high)
# p_long_tfr = chance of a 10 day announcement like El Paso
# p_unknown = chance that no end time is announced
CAUSES = {
    "weather_thunderstorm": {"median_h": 1.0, "sigma": 0.6, "announce": (0.6, 1.2), "p_long_tfr": 0.0, "p_unknown": 0.10},
    "weather_dust_wind":    {"median_h": 2.5, "sigma": 0.6, "announce": (0.6, 1.3), "p_long_tfr": 0.0, "p_unknown": 0.15},
    "drone_sighting":       {"median_h": 1.2, "sigma": 0.9, "announce": (1.5, 4.0), "p_long_tfr": 0.10, "p_unknown": 0.35},
    "security_threat":      {"median_h": 4.0, "sigma": 1.0, "announce": (1.5, 5.0), "p_long_tfr": 0.30, "p_unknown": 0.40},
    "equipment_atc":        {"median_h": 1.5, "sigma": 0.7, "announce": (0.8, 1.5), "p_long_tfr": 0.0, "p_unknown": 0.25},
    "runway_incident":      {"median_h": 8.0, "sigma": 0.9, "announce": (0.7, 2.0), "p_long_tfr": 0.05, "p_unknown": 0.30},
}
LONG_TFR_H = 240.0             # 10 days
OBSERVATION_WINDOW_H = 72.0    # longer closures are marked as censored

# cargo types
# penalty_per_h = cost of every hour late (ASSUMPTION)
COMMODITIES = {
    "fasteners":           {"criticality": 1,  "penalty_per_h": 20,    "value_per_kg": (5, 20),      "kg": (50, 800),   "slack_h": (24, 96)},
    "retail_goods":        {"criticality": 2,  "penalty_per_h": 50,    "value_per_kg": (10, 60),     "kg": (100, 1500), "slack_h": (24, 72)},
    "electronics":         {"criticality": 4,  "penalty_per_h": 250,   "value_per_kg": (80, 400),    "kg": (20, 400),   "slack_h": (12, 48)},
    "medical_supplies":    {"criticality": 6,  "penalty_per_h": 800,   "value_per_kg": (50, 300),    "kg": (10, 200),   "slack_h": (6, 24)},
    "perishables":         {"criticality": 5,  "penalty_per_h": 500,   "value_per_kg": (8, 40),      "kg": (100, 1200), "slack_h": (8, 30)},
    "auto_parts_jit":      {"criticality": 8,  "penalty_per_h": 3000,  "value_per_kg": (20, 120),    "kg": (50, 1000),  "slack_h": (6, 24)},
    "semiconductor_tools": {"criticality": 7,  "penalty_per_h": 2000,  "value_per_kg": (300, 2000),  "kg": (10, 300),   "slack_h": (12, 48)},
    "space_hardware":      {"criticality": 10, "penalty_per_h": 10000, "value_per_kg": (1000, 8000), "kg": (5, 900),    "slack_h": (8, 48)},
}

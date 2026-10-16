# Synthetic ELP Airport-Closure Dataset

Synthetic dataset for the AI decision-support prototype: a 3PL is shipping freight by air from
El Paso International Airport (ELP) when the airport closes. For every affected shipment the
system must recommend **Level 1** (reroute now), **Level 2** (wait 15–30 min, then re-assess)
or **Level 3** (hold 2–3 h, then re-assess). A human makes the final decision.

The data is **synthetic but calibrated** to real cases and public figures (sources are listed in
`src/data_gen/config.py`). It demonstrates that the decision logic works under stated
assumptions; it does not prove real-world accuracy. Real closure history (FAA NAS Status
collector, BTS On-Time data) should be used to re-validate it later.

## How to generate

```bash
python3 -m src.data_gen.generate --seed 42                       # all scenarios
python3 -m src.data_gen.generate --seed 7 --scenarios drone_incursions long_closures
python3 -m src.data_gen.summarize data/synthetic/seed_42        # level mix + policy cost comparison
```

The same seed always produces the same files (reproducible experiments). Requires Python 3.11+,
numpy and pandas.

## Files

| File | Rows (seed 42) | Content |
|---|---|---|
| `events.csv` | 2,301 | One row per airport closure |
| `shipments.csv` | 37,590 | One row per shipment affected by a closure, with policy costs and labels |
| `options.csv.gz` | 338,310 | Every option per shipment at the moment of the alert (t = 0) |
| `nodes.csv` | 11 | Network nodes (airports, rail terminal, destinations) for the map |
| `metadata.json` | – | Seed, scenarios and every parameter used |
| `summary.txt`, `summary_policy_costs.csv` | – | Output of `summarize` |

## Scenarios

| Scenario | Events | Purpose |
|---|---|---|
| `mixed_baseline` | 1,000 | Realistic mix of all causes, cargo and destinations. Main training set |
| `elpaso_2026_replay` | 1 | Replay of the real 10–11 Feb 2026 ELP closure (10-day TFR announced at 23:30 MST, lifted after ~7.4 h) |
| `weather_ground_stops` | 300 | Monsoon thunderstorms (Jun–Sep) and dust storms (Feb–May): frequent, short |
| `drone_incursions` | 300 | Drone sightings and security threats: uncertain, often over-announced |
| `long_closures` | 150 | Gatwick-like long closures (runway incidents, serious security events) |
| `space_launch_campaign` | 200 | Mission-critical space hardware, mostly to Brownsville (Starbase) |
| `maquiladora_peak` | 200 | Just-in-time auto/electronics parts, daytime |
| `critical_cargo_stress_test` | 150 | Long closures + critical cargo + tight deadlines; many Level 1 cases for demos |

## Column dictionary

Columns marked **(hindsight)** are only known after the closure ends. They are labels or
evaluation values and must **never** be used as model inputs (data leakage).

### events.csv
| Column | Description |
|---|---|
| `event_id` | Unique closure id |
| `scenario` | Scenario that generated the event |
| `airport` | Closed airport (always ELP in this version) |
| `cause` | `weather_thunderstorm`, `weather_dust_wind`, `drone_sighting`, `security_threat`, `equipment_atc`, `runway_incident` |
| `start_time`, `hour_of_day`, `start_clock_h`, `day_of_week`, `month` | When the closure started (local time) |
| `announced_duration_h` | Official announced duration in hours; empty when unknown |
| `announced_unknown` | 1 = no end time announced ("until further notice") |
| `long_tfr_announced` | 1 = blanket multi-day restriction announced (like the 10-day ELP TFR) |
| `weather_severity` | 0–3 |
| `concurrent_ground_stops` | Ground stops at other airports at the same time |
| `drone_reports_24h` | Drone sighting reports near the airport in the last 24 h |
| `actual_duration_h` | **(hindsight)** Real closure duration |
| `observed_duration_h`, `censored` | **(hindsight)** Duration capped at a 72 h observation window; `censored = 1` if longer (for survival analysis) |

### shipments.csv
| Column | Description |
|---|---|
| `shipment_id`, `event_id`, `scenario` | Keys |
| `commodity`, `criticality` (1–10), `penalty_per_h` | Cargo type, how critical it is, cost of each late hour (USD) |
| `origin`, `destination`, `planned_mode` | ELP → BRO / IAH / SAT / DFW by air |
| `weight_kg`, `value_usd`, `original_air_cost` | Shipment size, cargo value, booked air charge |
| `planned_departure_h`, `planned_arrival_h`, `deadline_h` | Hours after closure start |
| `slack_h` | Buffer between planned arrival and deadline |
| `tts_h` | Time to survive: how long ELP may stay closed and the original plan still meets the deadline |
| `rail_wait_h` | Wait for the next intermodal train (fixed per shipment) |
| `closure_start_clock_h` | Local clock time of closure start (for freighter departure banks) |
| `level_rule_baseline` | Level chosen by a simple rule: announced duration vs `tts_h` |
| `cost_level_1/2/3`, `choice_level_1/2/3` | **(hindsight)** Total cost and chosen option if that level is applied (wait, then reroute to the best option if ELP is still closed) |
| `cost_always_wait` | **(hindsight)** Total cost if the shipment simply waits for ELP to reopen |
| `cost_rule_baseline` | **(hindsight)** Total cost of the rule baseline |
| `best_action_hindsight` | **(hindsight)** Cheapest action knowing the real duration: `reroute_now`, `wait_30m_then_reroute`, `wait_3h_then_reroute`, `wait_until_reopen` |
| `level_hindsight` | **(hindsight) Target label.** 1 = reroute_now, 2 = wait_30m_then_reroute, 3 = wait_3h_then_reroute or wait_until_reopen |
| `cost_hindsight_best` | **(hindsight)** Cost of the best action (lower bound for any policy) |

Total cost = extra transport cost (new option − 50 % refund of the booked air charge + reroute fee)
+ lateness cost (late hours × `penalty_per_h` + fixed SLA penalty). Negative extra cost means the
alternative is cheaper than the original air booking.

### options.csv.gz
| Column | Description |
|---|---|
| `shipment_id`, `event_id`, `decision_time_h` | Keys; options are computed at t = 0 (moment of the alert) |
| `mode` | `wait_elp`, `truck_to_alt_airport_air`, `truck_direct`, `team_truck_direct`, `intermodal_rail` |
| `via` | ELP, alternate airport (ABQ, MAF, TUS, LBB, PHX), `road` or STT (UP Santa Teresa intermodal) |
| `transport_cost`, `arrival_h`, `late_h`, `late_cost`, `total_cost`, `meets_deadline` | Cost and timing of the option. `wait_elp` uses the real duration **(hindsight)** |

## Key parameters (see `src/data_gen/config.py` for all)

| Parameter | Value | Source |
|---|---|---|
| Truck rate | $2.41/mi | DAT national van spot, Feb 2026 |
| Intermodal rate | $1.39/mi + $450 drayage per end | FreightWaves, Feb 2026 (drayage: assumption) |
| Air cargo rate | $3.00/kg; ×2 next-flight-out | $1.50–4.50/kg range (low confidence); multiplier: assumption |
| Truck speed / hours of service | 50 mph; 11 h driving then 10 h rest | Rule of thumb; FMCSA 49 CFR 395.3 |
| Closure durations | Lognormal per cause | Calibrated to Newark 2019 (~1–2 h), ELP 2026 (~7.4 h), Gatwick 2018 (~33 h) |
| Spot surge | +8 %/h after closure start, max +60 % | Assumption (capacity tightens as others reroute) |
| Freighter banks at alternates | Evening/night departures per airport | Assumption |

## Known limitations

- One closed airport (ELP); road miles and flight times are approximate except ELP–TUS.
- Cost and penalty parameters are assumptions; run sensitivity experiments by editing `config.py`.
- Labels use perfect hindsight; a real model must decide with only the non-hindsight columns.

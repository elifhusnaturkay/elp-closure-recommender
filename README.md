# Airport Closure Decision Support (prototype)

This is a small research prototype I built for a feasibility study on AI decision support in supply chains.

**The question:** A 3PL is shipping freight by air and the airport suddenly closes. For every shipment, should we reroute now, wait a little, or hold until the airport opens again?

The system suggests one of three levels for each shipment:

| Level | Meaning |
|---|---|
| 1 | Reroute now |
| 2 | Wait 15–30 minutes, then look again |
| 3 | Hold 2–3 hours, then look again |

The system only recommends. **A person always makes the final decision.**

The example scenario is the El Paso International Airport (ELP) closure in February 2026, but the idea is meant to work for other kinds of disruptions too.

> **Note:** All data in this project is synthetic (made up but calibrated to public numbers). No real company or shipment data is used. The results show that the method works under my assumptions; they do not prove that it works in real life.

## How it works

![System flow](docs/img/en/fig7_system_flow.png)

1. **Alert:** the airport is closed.
2. **Duration:** a model estimates how long the closure may last (as a range, not one number).
3. **Cost:** for every shipment it compares the cost of rerouting now with the cost of waiting.
4. **Recommendation:** level 1, 2 or 3.
5. **Human decision:** the dispatcher approves, changes or rejects it.

If the airport stays closed, the estimate is renewed (at 30 min, 1 h, 2 h, ...) and the recommendation is updated.

## The synthetic dataset

I could not find enough real, labeled closure data, so I wrote a generator that creates closures, shipments and transport options.

![Dataset structure](docs/img/en/fig1_dataset_structure.png)

- 8 scenarios (weather, drone/security, long closures, the El Paso 2026 replay, ...)
- about 2,300 closures, 37,600 shipments and 338,000 transport options per dataset
- closure durations are calibrated to real cases (Newark 2019 ~45 min, El Paso 2026 ~7.5 h, Gatwick 2018 ~33 h)
- the same seed always gives the same data

![Closure durations](docs/img/en/fig5_closure_durations.png)

More details are in [data/synthetic/README.md](data/synthetic/README.md).

## What I tried

I compared 21 methods on 3 different datasets (seeds 42, 7 and 2026). For each dataset, 80% of the closures were used for training and 20% for testing.

- **Simple baselines:** a fixed rule, "reroute everything now", "always wait"
- **Duration models:** log-normal, Weibull, Kaplan–Meier and a log-normal + Kaplan–Meier mix
- **Decision engines:** an expected-cost engine that decides once, and an adaptive engine that decides again while the closure goes on
- **Machine learning:** logistic regression, random forest, gradient boosting, cost regression and two ensembles

## Results

![Results](docs/img/en/fig8_results.png)

The adaptive engine with the log-normal + Kaplan–Meier mix gave the lowest cost: about **$4.8M vs $10.4M** for the simple rule on the test closures (around 54% less). I checked this with a bootstrap (2,000 resamples); the saving stayed between about 45% and 62%.

![Validation](docs/img/en/fig10_validation.png)

These numbers come from synthetic data, so they still need to be tested with real data.

### Benchmark v3: is the difference real?

Later I checked the comparison more carefully, using methods from the literature:

- regret per closure, with Wilcoxon / Friedman tests and the Holm correction
- calibration metrics for the duration models (Uno C-index, time-dependent AUC, Integrated Brier score, D-calibration)
- a conformal lower bound ("ELP stays closed for at least X hours, 90% of the time")

![Regret by closure length](docs/img/en/v3_regret_by_duration.png)

Short version:

- The chosen method still had the lowest regret. It is significantly better than the simple rule, cost regression and all the ML classifiers.
- It is **not** significantly better than the other model-based engines on a typical closure. Its advantage comes mostly from the long closures.
- For closures over 12 hours, the simple rule is still better.
- The conformal bound reached 90.6% coverage (target 90%) but did not change any decision, so it is better used as extra information for the dispatcher.

The full explanation with all the tables and references is in [docs/BENCHMARK_V3.md](docs/BENCHMARK_V3.md).

## Demo

A small Streamlit app shows the recommendations on a map, explains them and lets the user approve or change each one. Every decision is saved to a log file.

| | |
|---|---|
| ![Alert](docs/img/1_alarm.jpg) | ![Map](docs/img/2_harita.jpg) |
| ![Recommendation card](docs/img/3_oneri_karti.jpg) | ![What really happened](docs/img/4_gercekte_ne_oldu.jpg) |

The explanation text can be written by Claude (Anthropic API) if an API key is set. Claude only explains; it cannot change the decision. If the explanation does not match the numbers, or there is no API key, a simple template text is shown instead.

## How to run

Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

Generate a dataset (seed 42 is already included):

```bash
python3 -m src.data_gen.generate --seed 42
```

Train the recommender and ask for recommendations:

```bash
python3 -m src.recommender train --data data/synthetic/seed_42
python3 -m src.recommender recommend --event 1729
python3 -m src.recommender replay --event 1729
```

Run the full comparison (this takes a while):

```bash
python3 -m src.benchmark.run_benchmark --seeds 42 7 2026
python3 scripts/validate_results.py
python3 -m src.benchmark.run_benchmark_v3 --seeds 42 7 2026
python3 scripts/make_figures_v3.py
```

Start the demo:

```bash
streamlit run src/demo/app.py
```

For the Claude explanations, set `ANTHROPIC_API_KEY` first (optional).

Draw the figures (`--en` for English labels):

```bash
python3 scripts/make_figures.py --en
```

## Project structure

```
src/data_gen/    synthetic data generator (network, scenarios, costs)
src/model/       first version: duration model + decision engine
src/benchmark/   all methods, the comparison scripts (v2, v3), tests and metrics
src/recommender.py   the final prototype (command line)
src/demo/        Streamlit demo and the explanation part
scripts/         figures and bootstrap validation
data/synthetic/  generated data (seed 42)
results/         benchmark and validation results
models/          saved model parameters
docs/            Benchmark v3 write-up, figures and demo screenshots
```

## Limitations

- All data is synthetic; nothing has been tested with real closures or real users yet.
- Only one airport and a simplified transport network are modeled; some distances are approximate.
- The system rarely recommends Level 2, so the meaning of this level may need to be revisited.

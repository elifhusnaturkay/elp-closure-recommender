# Benchmark v3: a more careful comparison

In Benchmark v2 I compared the methods mostly by their **total cost** on the test closures. The adaptive engine with the log-normal + Kaplan–Meier mix (`adaptive_mix_lognormal_km`) had the lowest cost, so I picked it. After reading more about how other people compare decision methods and survival models, I saw three weak points in that comparison:

1. A lower total does not show that the difference is real. It can come from a few big closures.
2. I only checked the duration models with the C-index and one interval coverage, but the decision engine uses the **probabilities** directly. Because of that, calibration matters more than ranking.
3. The system tells the dispatcher how long the closure will probably last, but it gives no number that comes with a guarantee.

In Benchmark v3 I added three things for these problems. The data, the train/test split and the 21 methods are the same as in v2 (3 synthetic datasets: seeds 42, 7 and 2026; 1,383 test closures in total).

```bash
python3 -m src.benchmark.run_benchmark_v3 --seeds 42 7 2026   # about 2 minutes
python3 scripts/make_figures_v3.py
```

All the numbers below are in [`results/benchmark_v3/`](../results/benchmark_v3/).

---

## 1. Regret, statistical tests and subgroups

**What I did** ([`src/benchmark/stats_tests.py`](../src/benchmark/stats_tests.py))

- **Regret** = the cost of a method − the cost of the best choice in hindsight. I calculated it for each closure, so that every method is compared on the same closures (Mandi et al., 2024).
- **Wilcoxon signed-rank test** between the chosen method and every other method, on the same 1,383 closures. I used the Holm correction because there are 16 tests (Demšar, 2006; Benavoli et al., 2016).
- **Friedman test** over all methods. The 3 datasets come from the same simulator, so they are not independent. Because of that I did not use them as 3 separate "datasets". The blocks are the 8 scenarios × 3 seeds = 24 groups.
- **Subgroups** by the real closure length and by the cause, because a dynamic policy does not have to win everywhere (Ramanujam & Balakrishnan, 2014).

**Results**

| Method | Regret per dataset (M$) | Better than the chosen one? (Wilcoxon + Holm) |
|---|---:|---|
| **adaptive_mix_lognormal_km (chosen)** | **2.32** | – |
| adaptive_km_cause | 2.82 | chosen is significantly better |
| engine_mix_lognormal_km | 3.24 | no significant difference |
| adaptive_weibull | 3.56 | no significant difference |
| adaptive_lognormal | 4.27 | no significant difference |
| cost_regression | 4.77 | chosen is significantly better |
| rule_baseline | 7.97 | chosen is significantly better |
| random_forest | 10.83 | chosen is significantly better |

- The chosen method had the lowest regret. It removed about **71%** of the simple rule's regret (2.32 vs 7.97 M$ per dataset).
- Against the rule, cost regression, all the classifiers, the Kaplan–Meier-only methods and one ensemble, the difference is **statistically significant** (9 of 16 methods, Holm-corrected p < 0.05).
- **But** against the other model-based engines (Weibull, log-normal, the "decide once" engine with the same mix), the difference is **not significant**. On a typical closure these methods behave almost the same. The Friedman test found that the methods are clearly different overall (χ² = 160.7, p < 0.001, 24 blocks). In the mean ranks, `adaptive_weibull` (5.21) was even slightly ahead of the chosen one (5.48). None of the top 6 pairs were significantly different after the Holm correction.

![Regret by closure length](img/en/v3_regret_by_duration.png)

**Where the difference comes from: long closures.** The subgroup table shows it clearly (regret per dataset, M$):

| Real closure length | Closures | Simple rule | Chosen | Engine (decide once) | Adaptive Weibull | Adaptive log-normal |
|---|---:|---:|---:|---:|---:|---:|
| under 1 h | 378 | 0.79 | 0.03 | 0.01 | 0.01 | 0.00 |
| 1–4 h | 641 | 3.51 | 0.47 | 0.42 | 0.28 | 0.09 |
| 4–12 h | 239 | 3.23 | 0.96 | 1.02 | 0.86 | 0.71 |
| over 12 h | 125 | **0.45** | 0.85 | 1.78 | 2.41 | 3.47 |

- For closures shorter than 12 hours, the log-normal and Weibull versions are a little better.
- For the few closures longer than 12 hours, the chosen method loses much less money. The Kaplan–Meier half of the mix has a fatter tail, so it reroutes earlier when a closure goes on for a long time.
- For closures over 12 hours, **the simple rule is still the best**. This is a weak point of all our models.
- By cause, the chosen method was the best for security threats, which were the most expensive cause.

## 2. Calibration metrics for the duration models

**What I did** ([`src/benchmark/survival_metrics.py`](../src/benchmark/survival_metrics.py))

scikit-survival did not install on my Python version, so I wrote these metrics with numpy:

- **Uno's C-index**: ranking quality with censoring weights (Uno et al., 2011)
- **time-dependent AUC** at 0.5, 1, 2, 3, 6, 12, 24 and 48 hours
- **Integrated Brier score (IBS)**: are the probabilities correct? (Graf et al., 1999)
- **D-calibration**: are the predicted survival probabilities evenly spread, as they should be? (Haider et al., 2020)

I checked them on toy data first. A model that always says "50%" gets an IBS of 0.25, and a correct model passes D-calibration.

**Results** (mean of 3 datasets)

| Model | Uno C | Mean AUC | AUC at 24 h | IBS | D-calibration p |
|---|---:|---:|---:|---:|---:|
| Log-normal | **0.836** | 0.913 | 0.882 | **0.034** | 0.12 |
| Weibull | 0.824 | 0.912 | 0.916 | 0.035 | 0.02 |
| Kaplan–Meier by cause | 0.738 | 0.860 | 0.914 | 0.044 | 0.22 |
| Log-normal + KM mix | 0.821 | **0.929** | **0.952** | **0.034** | 0.01 |

![Calibration](img/en/v3_calibration.png)

- Log-normal and the mix have the same IBS. Log-normal ranks closures a bit better (C-index), but the mix is clearly better at **long horizons** (AUC at 24 h: 0.95 vs 0.88). This matches the subgroup result above: the mix helps exactly with long closures.
- The D-calibration test **rejects** the mix and Weibull (p < 0.05). Their probabilities are not perfectly calibrated, even though the decisions are good. The largest gap between the expected and the observed share in one bin is about 5 percentage points. This is something to improve, for example with recalibration.

## 3. Conformal lower bound for the closure duration

**What I did** ([`src/benchmark/conformal.py`](../src/benchmark/conformal.py))

The idea is to give the dispatcher a number like *"with 90% probability, ELP stays closed for at least X hours"*, and to have a real guarantee behind it. I used conformalized survival analysis (Candès, Lei & Ren, 2023) together with the one-sided CQR idea (Romano et al., 2019).

In our data every closure is watched for exactly 72 hours (Type I censoring). Because of that, the method becomes simple split conformal on min(T, 72 h):

1. I split the training closures again: 75% to fit the models and 25% for calibration.
2. On the calibration closures, I measured how wrong the model's own 10% quantile was.
3. I shifted the bound by the right amount, so that it holds for 90% of closures.

**Results** (log-normal + KM mix, 3 datasets)

![Conformal coverage](img/en/v3_conformal_coverage.png)

- The model's own 10% quantile was a little too careful: it held for 93.7% of the closures instead of 90%. After the conformal step, coverage was **90.6%**, very close to the target, and the bound became a little longer (median 0.58 h → 0.65 h).
- The guarantee is only **on average over all closures**, not for every cause. For security threats, the coverage was only 84%. A separate calibration per cause (Mondrian conformal) could fix this, but then each cause has fewer calibration closures.
- I also tried using the bound in the decision (`adaptive_mix_conformal`): if even the guaranteed minimum closure already makes waiting more expensive than rerouting, reroute now. It triggered for 237 shipments, but the adaptive engine **already rerouted all of them at the first check**. So the result was exactly the same as the chosen method. The bound does not improve the decisions. It is useful as a **guaranteed number to show the dispatcher** next to the recommendation.

---

## So why did we choose this method?

- `adaptive_mix_lognormal_km` had the **lowest regret** on all 3 datasets together. It is significantly better than the simple rule, cost regression and all the machine-learning classifiers.
- Most of its advantage comes from **long closures**. The calibration metrics explain why: the mix has the best probabilities at long horizons (AUC at 24–48 h).
- To be honest, it is **not significantly better** than the other model-based engines on a typical closure, its probabilities **fail the D-calibration test**, and for closures longer than 12 hours the **simple rule is still better**. So I would describe it as "the best of a group of similar engines", not as a clear winner.
- I would keep it as the main method and **add the conformal lower bound to the recommendation card** as extra information for the dispatcher.

**Next steps:** recalibrate the mix, try Mondrian (per cause) conformal, and look at why all the models are worse than the rule for closures over 12 hours.

All of this is still **synthetic data**. These tests show that the comparison is fair, not that the system works in the real world.

## References

- Benavoli, A., Corani, G., & Mangili, F. (2016). Should we really use post-hoc tests based on mean-ranks? *Journal of Machine Learning Research*, 17.
- Candès, E., Lei, L., & Ren, Z. (2023). Conformalized survival analysis. *Journal of the Royal Statistical Society Series B*, 85(1), 24–45.
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research*, 7, 1–30.
- Graf, E., Schmoor, C., Sauerbrei, W., & Schumacher, M. (1999). Assessment and comparison of prognostic classification schemes for survival data. *Statistics in Medicine*, 18(17–18), 2529–2545.
- Haider, H., Hoehn, B., Davis, S., & Greiner, R. (2020). Effective ways to build and evaluate individual survival distributions. *Journal of Machine Learning Research*, 21(85), 1–63.
- Mandi, J., Kotary, J., Berden, S., Mulamba, M., Bucarey, V., Guns, T., & Fioretto, F. (2024). Decision-focused learning: Foundations, state of the art, benchmark and future opportunities. *Journal of Artificial Intelligence Research*, 81, 1623–1701.
- Ramanujam, V., & Balakrishnan, H. (2014). Increasing efficiency through flexibility in airport resource allocation. *IEEE Conference on Decision and Control (CDC)*.
- Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized quantile regression. *Advances in Neural Information Processing Systems*, 32.
- Uno, H., Cai, T., Pencina, M. J., D'Agostino, R. B., & Wei, L. J. (2011). On the C-statistics for evaluating overall adequacy of risk prediction models with censored survival data. *Statistics in Medicine*, 30(10), 1105–1117.

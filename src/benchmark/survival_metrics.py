# Extra metrics for the duration models (Benchmark v3).
#
# In v2 we only looked at the C-index and the 80% interval coverage.
# The research (Kvamme & Borgan 2021, Kantidakis et al. 2020) says that the
# ranking of models can change with the metric, and our decision engine uses the
# probabilities directly, so calibration matters a lot. So here we add:
#
#   uno_c_index      - C-index with censoring weights (Uno et al. 2011)
#   dynamic_auc      - time-dependent AUC at some time points (cumulative/dynamic)
#   integrated_brier - Integrated Brier Score with censoring weights (Graf et al. 1999)
#   d_calibration    - are the predicted survival probabilities uniform? (Haider et al. 2020)
#
# I wrote them with numpy because scikit-survival did not install on my Mac (Python 3.13).
#
# A model is given as "samples": n possible durations per closure (rows = closures).
# Survival function S(t) = share of the samples that are still longer than t.
# Here the "event" is the airport REOPENING, so a shorter predicted duration = higher risk.

import numpy as np
from scipy import stats


def survival_at(samples, times):
    # S_i(t) for every closure i and every time t  -> matrix (closures x times)
    samples = np.asarray(samples)
    times = np.atleast_1d(times)
    return (samples[:, :, None] > times[None, None, :]).mean(axis=1)


def censoring_km(durations, censored):
    # Kaplan-Meier curve of the CENSORING times: G(t) = P(still being observed after t)
    # (the roles flip: a censored closure is the "event" here)
    t = np.asarray(durations, dtype=float)
    c = np.asarray(censored, dtype=bool)
    times = np.sort(np.unique(t[c]))
    surv = []
    g = 1.0
    for ti in times:
        at_risk = np.sum(t >= ti)
        g = g * (1 - np.sum((t == ti) & c) / at_risk)
        surv.append(g)
    times = np.array(times)
    surv = np.array(surv)

    def G(x):
        x = np.atleast_1d(x)
        idx = np.searchsorted(times, x, side="right") - 1
        out = np.ones(len(x))
        out[idx >= 0] = surv[idx[idx >= 0]]
        return np.maximum(out, 1e-6)
    return G


def uno_c_index(risk, durations, censored, G, tau):
    # pairs (i, j) with T_i < T_j and T_i < tau, closure i finished (not censored)
    # weight 1 / G(T_i)^2 corrects for the closures we could not see to the end
    risk = np.asarray(risk, dtype=float)
    t = np.asarray(durations, dtype=float)
    e = ~np.asarray(censored, dtype=bool)
    num, den = 0.0, 0.0
    for i in np.where(e & (t < tau))[0]:
        w = 1.0 / G(t[i])[0] ** 2
        later = t > t[i]
        num += w * (np.sum(risk[i] > risk[later]) + 0.5 * np.sum(risk[i] == risk[later]))
        den += w * np.sum(later)
    return float(num / den)


def dynamic_auc(samples, durations, censored, G, times):
    # cumulative/dynamic AUC at time t: closures that reopened before t (cases)
    # vs closures still closed after t (controls). risk = 1 - S(t)
    t = np.asarray(durations, dtype=float)
    e = ~np.asarray(censored, dtype=bool)
    risk = 1 - survival_at(samples, times)
    out = []
    for k, tk in enumerate(times):
        cases = np.where(e & (t <= tk))[0]
        controls = np.where(t > tk)[0]
        if len(cases) == 0 or len(controls) == 0:
            out.append(np.nan)
            continue
        w = 1.0 / G(t[cases])
        r_case = risk[cases, k][:, None]
        r_ctrl = risk[controls, k][None, :]
        wins = (r_case > r_ctrl) + 0.5 * (r_case == r_ctrl)
        out.append(float(np.sum(w[:, None] * wins) / (np.sum(w) * len(controls))))
    return np.array(out)


def brier_scores(samples, durations, censored, G, times):
    # Brier score at every time t with censoring weights (Graf et al. 1999)
    t = np.asarray(durations, dtype=float)
    e = ~np.asarray(censored, dtype=bool)
    S = survival_at(samples, times)
    out = []
    for k, tk in enumerate(times):
        finished = (t <= tk) & e          # reopened before t -> true S = 0
        still = t > tk                    # still closed after t -> true S = 1
        score = np.zeros(len(t))
        score[finished] = S[finished, k] ** 2 / G(t[finished])
        score[still] = (1 - S[still, k]) ** 2 / G(np.array([tk]))[0]
        out.append(score.mean())
    return np.array(out)


def integrated_brier(samples, durations, censored, G, times):
    # average Brier score over the time grid (trapezoid rule, normalised by the time span)
    bs = brier_scores(samples, durations, censored, G, times)
    return float(np.trapezoid(bs, times) / (times[-1] - times[0]))


def d_calibration(samples, durations, censored, bins=10):
    # If the model is calibrated, S_i(T_i) should be uniform between 0 and 1.
    # A censored closure only tells us S_i(T_i) is somewhere in [0, S_i(C_i)],
    # so we spread its weight over those bins (Haider et al. 2020).
    t = np.asarray(durations, dtype=float)
    c = np.asarray(censored, dtype=bool)
    s = np.array([np.mean(samples[i] > t[i]) for i in range(len(t))])
    edges = np.linspace(0, 1, bins + 1)
    counts = np.zeros(bins)
    for si, ci in zip(s, c):
        if not ci:
            k = min(int(si * bins), bins - 1)
            counts[k] += 1
        else:
            if si <= 0:
                counts[0] += 1
                continue
            for k in range(bins):
                lo, hi = edges[k], edges[k + 1]
                if lo >= si:
                    break
                counts[k] += (min(hi, si) - lo) / si
    expected = len(t) / bins
    chi2 = float(np.sum((counts - expected) ** 2 / expected))
    p_value = float(stats.chi2.sf(chi2, bins - 1))
    return {"d_cal_chi2": chi2, "d_cal_p": p_value,
            "d_cal_max_bin_gap": float(np.max(np.abs(counts / len(t) - 1 / bins)))}


def all_metrics(samples, durations, censored, train_durations, train_censored):
    # one row of metrics for one model on the test closures
    t = np.asarray(durations, dtype=float)
    G = censoring_km(train_durations, train_censored)
    times = np.array([0.5, 1, 2, 3, 6, 12, 24, 48])  # hours, inside the 72 h observation window
    risk = -np.median(samples, axis=1)                 # shorter predicted closure = reopens "sooner"
    auc = dynamic_auc(samples, t, censored, G, times)
    grid = np.geomspace(0.25, 48, 60)
    row = {
        "uno_c_index": uno_c_index(risk, t, censored, G, tau=48),
        "mean_dynamic_auc": float(np.nanmean(auc)),
        "integrated_brier": integrated_brier(samples, t, censored, G, grid),
    }
    for tk, a in zip(times, auc):
        row[f"auc_{tk:g}h"] = a
    row.update(d_calibration(samples, t, censored))
    return row

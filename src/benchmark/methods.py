# All the techniques we compare in Benchmark v2.
#
# Part A - closure duration models (how long will ELP stay closed?)
#   1. lognormal  : log-normal survival regression (same as v1)
#   2. weibull    : Weibull survival regression
#   3. km_cause   : Kaplan-Meier curve per closure cause (no other features)
#
# Part B - decision methods (which level for each shipment?)
#   - expected cost engine with any duration model (same idea as v1)
#   - adaptive engine: looks again at 0.5, 1, 2, 3, 4, 6 ... hours and re-decides
#   - classifiers / cost regression are in run_benchmark.py (sklearn)

import numpy as np
from scipy import optimize, stats

from src.data_gen import config as C
from src.data_gen import network as N
from src.data_gen.generate import best_option, reroute_options
from src.model import duration_model as dm

CHECK_TIMES = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 18.0, 24.0, 36.0, 48.0, 72.0, 120.0, 240.0]
ACTION_LEVEL = {"reroute_now": 1, "wait_30m_then_reroute": 2, "wait_3h_then_reroute": 3, "wait_until_reopen": 3}


# ================= Part A: duration models =================

def fit_lognormal(X, duration, censored):
    return {"kind": "lognormal", "model": dm.fit_duration_model(X, duration, censored)}


def fit_weibull(X, duration, censored, l2=1e-2):
    # log(T) = a + b*x + sigma * e, e follows the (minimum) Gumbel distribution -> T is Weibull
    names = list(X.columns)
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    Z = np.column_stack([np.ones(len(X)), (X - mean) / std])
    y = np.log(np.asarray(duration, dtype=float))
    c = np.asarray(censored, dtype=bool)

    def nll(params):
        beta = params[:-1]
        log_sigma = params[-1]
        z = (y - Z @ beta) / np.exp(log_sigma)
        ll_finished = z[~c] - np.exp(z[~c]) - log_sigma
        ll_censored = -np.exp(z[c])
        return -(ll_finished.sum() + ll_censored.sum()) + l2 * np.sum(beta[1:] ** 2)

    start = np.zeros(Z.shape[1] + 1)
    start[0] = y.mean()
    res = optimize.minimize(nll, start, method="L-BFGS-B")
    model = {"features": names, "beta": res.x[:-1].tolist(), "log_sigma": float(res.x[-1]),
             "mean": mean.tolist(), "std": std.tolist()}
    return {"kind": "weibull", "model": model}


def fit_km_by_cause(events_train):
    # Kaplan-Meier survival curve for every cause (handles censored closures)
    curves = {}
    for cause, grp in events_train.groupby("cause"):
        t = grp["observed_duration_h"].to_numpy()
        e = 1 - grp["censored"].to_numpy()
        times = np.sort(np.unique(t[e == 1]))
        surv = []
        s = 1.0
        for ti in times:
            at_risk = np.sum(t >= ti)
            died = np.sum((t == ti) & (e == 1))
            s = s * (1 - died / at_risk)
            surv.append(s)
        curves[cause] = (times, np.array(surv), float(t.max()))
    return {"kind": "km_cause", "model": curves}


def duration_samples(fitted, X, events, n=40):
    # n possible durations for every closure (rows of X / events, same order)
    q = (np.arange(n) + 0.5) / n
    kind = fitted["kind"]
    m = fitted["model"]
    if kind == "lognormal":
        return dm.duration_samples(m, X, n=n)
    if kind == "weibull":
        mu = dm.predict_mu(m, X)
        sigma = np.exp(m["log_sigma"])
        return np.exp(mu[:, None] + sigma * np.log(-np.log(1 - q))[None, :])
    if kind == "km_cause":
        out = []
        for cause in events["cause"]:
            times, surv, tmax = m[cause]
            row = []
            for qi in q:
                # first time where survival drops below 1 - q
                idx = np.where(surv <= 1 - qi)[0]
                row.append(times[idx[0]] if len(idx) else tmax)
            out.append(row)
        return np.array(out)
    raise ValueError(kind)


def median_prediction(samples):
    return np.median(samples, axis=1)


# ================= Part B: decision engines =================

def wait_costs(shp, d):
    # cost of waiting for ELP for many possible durations at once (same formula as the generator)
    d = np.asarray(d, dtype=float)
    backlog = np.minimum(C.REOPEN_BACKLOG_MAX_H, C.REOPEN_BACKLOG_PER_H * d)
    depart = np.maximum(shp["planned_departure_h"], d + backlog)
    arrival = depart + C.AIR_HANDLING_H + N.FLIGHT_H["ELP"][shp["destination"]]
    late = np.maximum(0.0, arrival - shp["deadline_h"])
    fixed = min(C.SLA_FIXED_CAP, C.SLA_FIXED_SHARE * shp["value_usd"])
    return np.where(late > 0, late * shp["penalty_per_h"] + fixed, 0.0)


class RerouteCache:
    # cheapest reroute cost at time t, computed once per shipment and time
    def __init__(self, shp):
        self.shp = shp
        self.cache = {}

    def cost(self, t):
        if t not in self.cache:
            self.cache[t] = best_option(reroute_options(self.shp, t), self.shp)["total_cost"]
        return self.cache[t]


def expected_cost_actions(shp, samples, rc=None):
    # expected cost of the 4 actions over the possible durations (v1 engine)
    if rc is None:
        rc = RerouteCache(shp)
    d = np.asarray(samples)
    w = wait_costs(shp, d)
    return {
        "reroute_now": rc.cost(0.0),
        "wait_30m_then_reroute": float(np.mean(np.where(d <= 0.5, w, rc.cost(0.5)))),
        "wait_3h_then_reroute": float(np.mean(np.where(d <= 3.0, w, rc.cost(3.0)))),
        "wait_until_reopen": float(np.mean(w)),
    }


def pick_action(expected):
    # cheapest action; ties go to the shorter wait (same order as the labels)
    order = ["wait_30m_then_reroute", "wait_3h_then_reroute", "wait_until_reopen", "reroute_now"]
    best = order[0]
    for a in order[1:]:
        if round(expected[a], 2) < round(expected[best], 2):
            best = a
    return best


def decide_at(shp, samples, t, rc=None):
    # One decision at time t (hours after the closure started), ELP still closed.
    # Compares: reroute now / wait until the next check / wait until ELP reopens,
    # using only the durations that are still possible (longer than t).
    if rc is None:
        rc = RerouteCache(shp)
    s = np.sort(np.asarray(samples))
    k = CHECK_TIMES.index(t) if t in CHECK_TIMES else None
    nxt = None
    if k is not None and k + 1 < len(CHECK_TIMES):
        nxt = CHECK_TIMES[k + 1]
    elif k is None:
        later = [c for c in CHECK_TIMES if c > t]
        nxt = later[0] if later else None
    still = s[s > t]
    if len(still) == 0:
        still = np.array([s.max() * 1.5 + t])  # model thought it should be open: assume a long tail
    w = wait_costs(shp, still)
    reroute_now = rc.cost(t)
    wait_reopen = float(np.mean(w))
    wait_next = float(np.mean(np.where(still <= nxt, w, rc.cost(nxt)))) if nxt is not None else wait_reopen
    if reroute_now <= min(wait_next, wait_reopen):
        action = "reroute_now"
    elif wait_next <= wait_reopen:
        action = "wait_until_next_check"
    else:
        action = "hold_until_reopen"
    return {
        "action": action,
        "next_check_h": nxt,
        "expected_cost": {"reroute_now": reroute_now, "wait_until_next_check": wait_next, "hold_until_reopen": wait_reopen},
        "p_open_within_30m": float(np.mean(still <= t + 0.5)),
        "p_open_within_3h": float(np.mean(still <= t + 3.0)),
        "median_remaining_h": float(np.median(still) - t),
    }


def level_from_first_decision(d):
    if d["action"] == "reroute_now":
        return 1
    if d["action"] == "wait_until_next_check" and d["next_check_h"] == 0.5:
        return 2
    return 3


def adaptive_policy(shp, samples, actual_h):
    # Re-decide at every check time while ELP is closed.
    # Returns (level chosen at the alert, real cost of what we did).
    rc = RerouteCache(shp)
    level = None
    for t in CHECK_TIMES:
        if actual_h <= t:
            # ELP opened before this check -> we kept the plan
            return level or 3, float(wait_costs(shp, [actual_h])[0])
        d = decide_at(shp, samples, t, rc)
        if level is None:
            level = level_from_first_decision(d)
        if d["action"] == "reroute_now":
            return level, d["expected_cost"]["reroute_now"]
    return level or 3, float(wait_costs(shp, [actual_h])[0])

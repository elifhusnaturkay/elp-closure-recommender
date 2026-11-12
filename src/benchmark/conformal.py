# Conformal lower bound for the closure duration (Benchmark v3).
#
# Goal: give the dispatcher a number with a guarantee, like
#   "with 90% probability this closure lasts AT LEAST 2.4 hours".
#
# Method: conformalized survival analysis (Candes, Lei & Ren 2023) in its simplest
# form. In our data every closure is watched for the same 72 hours (Type I
# censoring), so the censoring time is known for every closure. Then we can
# use c0 = 72 h and work with min(T, c0), which is never censored, and the
# method becomes normal split conformal (one-sided, like CQR, Romano et al. 2019):
#
#   1. fit the duration model on one part of the training closures
#   2. on the other part (calibration) compute the score
#        s_i = log(q_lo(x_i)) - log(min(T_i, c0))
#      where q_lo is the model's own 10% quantile
#   3. the bound for a new closure is  L(x) = q_lo(x) * exp(-Q)
#      where Q is the ceil((n+1)(1-alpha))-th smallest score
#
# Then P(T >= L(x)) >= 1 - alpha on average over closures (not for every single one).

import numpy as np


def conformal_shift(q_lo_calib, actual_calib, alpha=0.1, c0=72.0):
    t = np.minimum(np.asarray(actual_calib, dtype=float), c0)
    scores = np.log(np.asarray(q_lo_calib, dtype=float)) - np.log(t)
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf  # not enough calibration closures for this alpha
    return float(np.sort(scores)[k - 1])


def lower_bound(q_lo, shift):
    return np.asarray(q_lo, dtype=float) * np.exp(-shift)


def coverage(bound, actual):
    # share of closures that really lasted at least as long as the bound
    return float(np.mean(np.asarray(actual) >= np.asarray(bound)))

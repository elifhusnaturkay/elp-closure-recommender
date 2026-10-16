# Model that predicts how long the airport will stay closed.
#
# Idea: log(duration) = a + b1*x1 + b2*x2 + ... + noise   (log-normal model)
# Closures that were still going on at the end (censored) only tell us
# "it was longer than X", so they are handled with the survival function.
# This is the same as LogNormalAFTFitter in the lifelines library.

import json

import numpy as np
from scipy import optimize, stats


def fit_duration_model(X, duration, censored, l2=1e-2):
    names = list(X.columns)
    X = np.asarray(X, dtype=float)

    # standardize the features
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    Z = (X - mean) / std
    Z = np.column_stack([np.ones(len(Z)), Z])  # first column = intercept

    y = np.log(np.asarray(duration, dtype=float))
    c = np.asarray(censored, dtype=bool)

    def negative_log_likelihood(params):
        beta = params[:-1]
        log_sigma = params[-1]
        sigma = np.exp(log_sigma)
        z = (y - Z @ beta) / sigma
        ll_finished = stats.norm.logpdf(z[~c]) - log_sigma   # we saw the end of the closure
        ll_censored = stats.norm.logsf(z[c])                 # still closed when we stopped looking
        penalty = l2 * np.sum(beta[1:] ** 2)
        return -(ll_finished.sum() + ll_censored.sum()) + penalty

    start = np.zeros(Z.shape[1] + 1)
    start[0] = y.mean()
    result = optimize.minimize(negative_log_likelihood, start, method="L-BFGS-B")

    model = {
        "features": names,
        "beta": result.x[:-1].tolist(),
        "log_sigma": float(result.x[-1]),
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    return model


def predict_mu(model, X):
    Z = (np.asarray(X, dtype=float) - np.array(model["mean"])) / np.array(model["std"])
    return model["beta"][0] + Z @ np.array(model["beta"][1:])


def predict_median(model, X):
    return np.exp(predict_mu(model, X))


def prob_longer_than(model, X, hours):
    sigma = np.exp(model["log_sigma"])
    return stats.norm.sf((np.log(hours) - predict_mu(model, X)) / sigma)


def duration_samples(model, X, n=40):
    # n possible durations for each closure (evenly spread over the predicted distribution)
    sigma = np.exp(model["log_sigma"])
    q = (np.arange(n) + 0.5) / n
    mu = predict_mu(model, X)
    return np.exp(mu[:, None] + sigma * stats.norm.ppf(q)[None, :])


def feature_effects(model):
    # how much the predicted duration is multiplied when a feature goes up by 1 std
    effects = {}
    for name, b in zip(model["features"], model["beta"][1:]):
        effects[name] = round(float(np.exp(b)), 3)
    return effects


def save_model(model, path):
    with open(path, "w") as f:
        json.dump(model, f, indent=2)


def load_model(path):
    with open(path) as f:
        return json.load(f)

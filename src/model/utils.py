# Small helpers used by train_evaluate.py and the benchmark.

import numpy as np


def split_events(events, test_share, seed):
    # 20% of the closures of each scenario go to the test set.
    # all shipments of one closure stay together (no leaking between train and test)
    # the El Paso replay is always in the test set
    rng = np.random.default_rng(seed)
    test_ids = set(events.loc[events["scenario"] == "elpaso_2026_replay", "event_id"])
    others = events[events["scenario"] != "elpaso_2026_replay"]
    for _, group in others.groupby("scenario"):
        ids = group["event_id"].to_numpy()
        n_test = max(1, int(round(len(ids) * test_share)))
        test_ids.update(rng.choice(ids, size=n_test, replace=False))
    return events["event_id"].isin(test_ids)


def c_index(pred, actual, censored, n_pairs=200_000, seed=0):
    # C-index: if closure A was shorter than B, did we also predict A shorter? (0.5 = random, 1 = perfect)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(pred), n_pairs)
    j = rng.integers(0, len(pred), n_pairs)
    ok = (actual[i] < actual[j]) & ~censored[i]
    return float(np.mean(pred[i][ok] < pred[j][ok]) + 0.5 * np.mean(pred[i][ok] == pred[j][ok]))

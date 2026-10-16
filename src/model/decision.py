# Decision engine: picks the level with the lowest EXPECTED cost.
#
# We don't know how long the airport will be closed, but the duration model gives
# us a list of possible durations. For each action we calculate the cost for every
# possible duration and take the average:
#   reroute_now           -> level 1
#   wait_30m_then_reroute -> level 2
#   wait_3h_then_reroute  -> level 3
#   wait_until_reopen     -> level 3
# The system only recommends, a human makes the decision.

import numpy as np

from src.data_gen.generate import ACTION_LEVEL, best_option, reroute_options, score, wait_elp_option


def recommend(shp, possible_durations):
    d = np.asarray(possible_durations, dtype=float)

    # cost of waiting for El Paso, for every possible duration
    wait_costs = []
    for x in d:
        wait_costs.append(score(wait_elp_option(shp, x), shp)["total_cost"])
    wait_costs = np.array(wait_costs)

    # cheapest reroute if we decide now, after 30 min, after 3 h
    reroute_0 = best_option(reroute_options(shp, 0.0), shp)
    reroute_30m = best_option(reroute_options(shp, 0.5), shp)
    reroute_3h = best_option(reroute_options(shp, 3.0), shp)

    expected = {}
    expected["reroute_now"] = reroute_0["total_cost"]
    # if it opens before we decide we keep the plan, otherwise we reroute
    expected["wait_30m_then_reroute"] = float(np.mean(np.where(d <= 0.5, wait_costs, reroute_30m["total_cost"])))
    expected["wait_3h_then_reroute"] = float(np.mean(np.where(d <= 3.0, wait_costs, reroute_3h["total_cost"])))
    expected["wait_until_reopen"] = float(np.mean(wait_costs))

    # cheapest action wins (same tie order as in the dataset labels)
    order = ["wait_30m_then_reroute", "wait_3h_then_reroute", "wait_until_reopen", "reroute_now"]
    best = order[0]
    for action in order[1:]:
        if round(expected[action], 2) < round(expected[best], 2):
            best = action

    return {
        "action": best,
        "level": ACTION_LEVEL[best],
        "expected_costs": {a: round(c, 2) for a, c in expected.items()},
        "p_open_within_30m": round(float(np.mean(d <= 0.5)), 3),
        "p_open_within_3h": round(float(np.mean(d <= 3.0)), 3),
        "median_duration_h": round(float(np.median(d)), 2),
        "best_reroute_now": {
            "mode": reroute_0["mode"], "via": reroute_0["via"],
            "transport_cost": reroute_0["transport_cost"], "arrival_h": reroute_0["arrival_h"],
            "late_h": reroute_0["late_h"], "total_cost": reroute_0["total_cost"],
        },
    }

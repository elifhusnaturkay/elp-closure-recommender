# Demo app: El Paso airport closure decision support.
#
# Run from the project folder:
#   streamlit run src/demo/app.py
#
# 1. pick a closure (default: the real El Paso Feb 2026 case)
# 2. the system recommends a level for every affected shipment
# 3. a human approves / rejects / changes each recommendation (saved to results/audit_log.csv)
# 4. "reveal what really happened" shows the real duration and what each choice would have cost

import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd
import pydeck as pdk
import streamlit as st

from src.demo.explain import ACTION_TEXT, explain
from src.model import duration_model as dm
from src.model.decision import recommend
from src import recommender as R2
from src.benchmark import methods as M
from src.model.features import event_features

AUDIT_LOG = ROOT / "results" / "audit_log.csv"
LEVEL_COLOR = {1: [214, 39, 40], 2: [255, 160, 0], 3: [44, 160, 44]}
LEVEL_NAME = {1: "Level 1 - reroute now", 2: "Level 2 - wait 30 min", 3: "Level 3 - hold 2-3 h"}
REAL_COST = {"reroute_now": "cost_level_1", "wait_30m_then_reroute": "cost_level_2",
             "wait_3h_then_reroute": "cost_level_3", "wait_until_reopen": "cost_always_wait"}

st.set_page_config(page_title="ELP Closure Decision Support", layout="wide")


def md(text):
    # streamlit reads "$...$" as a math formula, so escape the dollar signs
    return str(text).replace("$", "\\$")


@st.cache_data
def load_data(folder):
    folder = ROOT / folder
    events = pd.read_csv(folder / "events.csv")
    shipments = pd.read_csv(folder / "shipments.csv")
    options = pd.read_csv(folder / "options.csv.gz")
    nodes = pd.read_csv(folder / "nodes.csv")
    return events, shipments, options, nodes


V2_ACTION = {"reroute_now": "reroute_now", "wait_until_next_check": "wait_30m_then_reroute",
             "hold_until_reopen": "wait_until_reopen"}


@st.cache_data
def recommendations_v2(folder, event_id):
    # Benchmark v2 winner: adaptive engine + log-normal / Kaplan-Meier mix
    events, shipments, _, _ = load_data(folder)
    model = R2.load_model()
    ev = events[events["event_id"] == event_id].iloc[0]
    samples = R2.closure_samples(model, ev, events)
    recs = {}
    for shp in shipments[shipments["event_id"] == event_id].to_dict("records"):
        d = M.decide_at(shp, samples, 0.0)
        best = M.best_option(M.reroute_options(shp, 0.0), shp)
        action = V2_ACTION[d["action"]]
        if d["action"] == "wait_until_next_check" and d["next_check_h"] != 0.5:
            action = "wait_3h_then_reroute"
        _, real_cost = M.adaptive_policy(shp, samples, ev["actual_duration_h"])
        recs[shp["shipment_id"]] = {
            "action": action,
            "level": M.level_from_first_decision(d),
            "expected_costs": {"reroute_now": round(d["expected_cost"]["reroute_now"], 2),
                               "wait_30m_then_reroute": round(d["expected_cost"]["wait_until_next_check"], 2),
                               "wait_until_reopen": round(d["expected_cost"]["hold_until_reopen"], 2)},
            "p_open_within_30m": round(d["p_open_within_30m"], 3),
            "p_open_within_3h": round(d["p_open_within_3h"], 3),
            "median_duration_h": round(d["median_remaining_h"], 2),
            "best_reroute_now": {k: best[k] for k in ["mode", "via", "transport_cost", "arrival_h", "late_h", "total_cost"]},
            "real_cost": real_cost,  # what the adaptive plan really cost (used only in "what really happened")
        }
    return recs


@st.cache_data
def recommendations_for_event(folder, event_id):
    events, shipments, _, _ = load_data(folder)
    model = dm.load_model(ROOT / "models" / "duration_model.json")
    # features are made from the whole table so missing values get the same fill as in training
    X = event_features(events)
    row = events.index[events["event_id"] == event_id][0]
    samples = dm.duration_samples(model, X.loc[[row]], n=40)[0]
    recs = {}
    for shp in shipments[shipments["event_id"] == event_id].to_dict("records"):
        recs[shp["shipment_id"]] = recommend(shp, samples)
    return recs


def save_decision(event_id, shipment_id, rec, decision, final_level, reason, explanation_source):
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "event_id": event_id,
        "shipment_id": shipment_id,
        "recommended_level": rec["level"],
        "recommended_action": rec["action"],
        "decision": decision,
        "final_level": final_level,
        "reason": reason,
        "explanation_source": explanation_source,
        "model": METHOD,
    }
    AUDIT_LOG.parent.mkdir(exist_ok=True)
    pd.DataFrame([row]).to_csv(AUDIT_LOG, mode="a", header=not AUDIT_LOG.exists(), index=False)


# sidebar
st.sidebar.title("Closure selection")
folder = st.sidebar.text_input("Dataset folder", "data/synthetic/seed_42")
events, shipments, options, nodes = load_data(folder)

scenario_list = sorted(events["scenario"].unique())
default_scn = scenario_list.index("elpaso_2026_replay") if "elpaso_2026_replay" in scenario_list else 0
scenario = st.sidebar.selectbox("Scenario", scenario_list, index=default_scn)
scn_events = events[events["scenario"] == scenario]
labels = [f"#{r.event_id} - {r.cause} - {r.start_time}" for r in scn_events.itertuples()]
choice = st.sidebar.selectbox("Closure event", labels)
event_id = int(choice.split(" - ")[0][1:])
event = events[events["event_id"] == event_id].iloc[0].to_dict()

METHOD = st.sidebar.radio("Method", ["v2 adaptive engine (benchmark winner)", "v1 expected cost engine"])
use_claude = st.sidebar.checkbox("Explain with Claude (needs API key)", value=True)
reveal = st.sidebar.checkbox("Reveal what really happened", value=False)
st.sidebar.caption("Synthetic data calibrated to real cases. The system recommends, a human decides.")

# header
st.title("El Paso Airport Closure - Decision Support (demo)")
announced = "unknown (until further notice)" if event["announced_unknown"] else f"{event['announced_duration_h']:.1f} h"
if event["long_tfr_announced"]:
    announced = f"{event['announced_duration_h']:.0f} h (long restriction / TFR)"
st.error(f"ELP CLOSED - cause: **{event['cause']}** - started **{event['start_time']}** - announced duration: **{announced}**")

if METHOD.startswith("v2"):
    recs = recommendations_v2(folder, event_id)
else:
    recs = recommendations_for_event(folder, event_id)
ev_ships = shipments[shipments["event_id"] == event_id].copy()
ev_ships["rec_level"] = ev_ships["shipment_id"].map(lambda s: recs[s]["level"])
ev_ships["rec_action"] = ev_ships["shipment_id"].map(lambda s: recs[s]["action"])
ev_ships["expected_cost"] = ev_ships["shipment_id"].map(lambda s: recs[s]["expected_costs"][recs[s]["action"]])
first = recs[ev_ships["shipment_id"].iloc[0]]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Predicted closure (median)", f"{first['median_duration_h']} h")
c2.metric("Chance open within 30 min", f"{first['p_open_within_30m']:.0%}")
c3.metric("Chance open within 3 h", f"{first['p_open_within_3h']:.0%}")
c4.metric("Affected shipments", len(ev_ships))

counts = ev_ships["rec_level"].value_counts()
st.write(" | ".join(f"**{LEVEL_NAME[l]}:** {counts.get(l, 0)}" for l in [1, 2, 3]))

# map
node_xy = {r.node_id: [r.lon, r.lat] for r in nodes.itertuples()}
arcs = []
# draw level 3 first and level 1 last, so the urgent (red) arcs stay visible on top
for lvl, dest in sorted(ev_ships.groupby(["rec_level", "destination"]).size().index, reverse=True):
    # small shift per level so two levels going to the same city are both visible
    to = [node_xy[dest][0], node_xy[dest][1] + (lvl - 2) * 0.35]
    arcs.append({"from": node_xy["ELP"], "to": to, "color": LEVEL_COLOR[lvl], "width": 6 if lvl == 1 else 3,
                 "label": f"{dest}: {LEVEL_NAME[lvl]}"})
node_rows = []
for r in nodes.itertuples():
    color = [214, 39, 40] if r.node_id == "ELP" else ([31, 119, 180] if r.type == "airport_alternate" else [120, 120, 120])
    node_rows.append({"pos": [r.lon, r.lat], "name": f"{r.node_id} - {r.name}", "color": color})

st.pydeck_chart(pdk.Deck(
    map_style=None,
    initial_view_state=pdk.ViewState(latitude=31.0, longitude=-103.5, zoom=4.6),
    layers=[
        pdk.Layer("ArcLayer", arcs, get_source_position="from", get_target_position="to",
                  get_source_color="color", get_target_color="color", get_width="width", pickable=True),
        pdk.Layer("ScatterplotLayer", node_rows, get_position="pos", get_fill_color="color",
                  get_radius=25000, pickable=True),
        pdk.Layer("TextLayer", node_rows, get_position="pos", get_text="name", get_size=12,
                  get_alignment_baseline="'bottom'"),
    ],
    tooltip={"text": "{name}{label}"},
))
st.caption("Red = closed airport, blue = alternate airports, grey = destinations / rail terminal. Arc color = recommended level.")

# shipment table
st.subheader("Affected shipments")
table = ev_ships[["shipment_id", "commodity", "criticality", "destination", "weight_kg", "value_usd",
                  "deadline_h", "tts_h", "rec_level", "rec_action", "expected_cost"]].sort_values(
    ["rec_level", "criticality"], ascending=[True, False])
st.dataframe(table, hide_index=True, use_container_width=True)

# recommendation card
st.subheader("Recommendation card")
ship_id = st.selectbox("Shipment", table["shipment_id"].tolist(),
                       format_func=lambda s: f"#{s} - {ev_ships.set_index('shipment_id').loc[s, 'commodity']}")
shp = ev_ships[ev_ships["shipment_id"] == ship_id].iloc[0].to_dict()
rec = recs[ship_id]

left, right = st.columns([1, 1])
with left:
    color = {1: "red", 2: "orange", 3: "green"}[rec["level"]]
    st.markdown(f"### :{color}[{LEVEL_NAME[rec['level']]}]")
    st.write(f"Recommended: **{ACTION_TEXT[rec['action']]}**")
    st.write(f"Cargo: {shp['commodity']} (criticality {shp['criticality']}/10), {shp['weight_kg']} kg to {shp['destination']}, "
             f"deadline in {shp['deadline_h']} h, can absorb {shp['tts_h']} h of closure.")
    exp = pd.DataFrame([{"action": a, "level": {"reroute_now": 1, "wait_30m_then_reroute": 2}.get(a, 3),
                         "expected_cost_usd": c} for a, c in rec["expected_costs"].items()])
    st.write("Expected cost of each action:")
    st.dataframe(exp, hide_index=True, use_container_width=True)

    # reroute options at t = 0 (the wait_elp row needs the real duration, so it is hidden here)
    opts = options[(options["shipment_id"] == ship_id) & (options["mode"] != "wait_elp")]
    st.write("Reroute options if we act now:")
    st.dataframe(opts[["mode", "via", "transport_cost", "arrival_h", "late_h", "total_cost"]].sort_values("total_cost"),
                 hide_index=True, use_container_width=True)

with right:
    key = f"expl_{event_id}_{ship_id}_{use_claude}"
    if key not in st.session_state:
        with st.spinner("Writing explanation..."):
            st.session_state[key] = explain(event, shp, rec, use_claude=use_claude)
    expl = st.session_state[key]
    st.markdown("**Why?**  " + ("_(explained by Claude)_" if expl["source"] == "claude" else "_(template explanation)_"))
    st.write(md(expl["summary"]))
    for w in expl["why"]:
        st.write("- " + md(w))
    st.write("**Trade-off:** " + md(expl["tradeoff"]))
    st.write("**What would change the decision:** " + md(expl["what_would_change_the_decision"]))

    st.markdown("---")
    st.markdown("**Your decision** (the system only recommends)")
    final_level = st.radio("Level to apply", [1, 2, 3], index=rec["level"] - 1, horizontal=True,
                           format_func=lambda l: LEVEL_NAME[l])
    reason = st.text_input("Reason (required if you reject or change)")
    b1, b2 = st.columns(2)
    if b1.button("Approve", type="primary"):
        if final_level != rec["level"] and not reason:
            st.warning("You changed the level - please write a reason.")
        else:
            decision = "approved" if final_level == rec["level"] else "modified"
            save_decision(event_id, ship_id, rec, decision, final_level, reason, expl["source"])
            st.success(f"Saved: {decision}, level {final_level}.")
    if b2.button("Reject"):
        if not reason:
            st.warning("Please write a reason for rejecting.")
        else:
            save_decision(event_id, ship_id, rec, "rejected", None, reason, expl["source"])
            st.success("Saved: rejected.")

# after the fact
if reveal:
    st.subheader("What really happened")
    st.info(f"ELP was actually closed for **{event['actual_duration_h']} h** (announced: {announced}).")
    real = {
        "Always reroute now": ev_ships["cost_level_1"].sum(),
        "Always wait 30 min": ev_ships["cost_level_2"].sum(),
        "Always hold 3 h": ev_ships["cost_level_3"].sum(),
        "Never reroute": ev_ships["cost_always_wait"].sum(),
        "Simple rule": ev_ships["cost_rule_baseline"].sum(),
        "Our system (" + METHOD.split(" ")[0] + ")": sum(
            recs[r["shipment_id"]].get("real_cost", r[REAL_COST[a]]) for r, a in zip(ev_ships.to_dict("records"), ev_ships["rec_action"])),
        "Best possible (hindsight)": ev_ships["cost_hindsight_best"].sum(),
    }
    real_df = pd.DataFrame({"policy": list(real), "total_cost_usd": [round(v) for v in real.values()]})
    st.bar_chart(real_df, x="policy", y="total_cost_usd", horizontal=True)
    st.dataframe(real_df, hide_index=True)
    st.write(f"This shipment: the best action in hindsight was **{shp['best_action_hindsight']}** "
             f"(level {shp['level_hindsight']}); the system recommended **{rec['action']}** (level {rec['level']}).")

if AUDIT_LOG.exists():
    with st.expander("Decision log (audit trail)"):
        st.dataframe(pd.read_csv(AUDIT_LOG).tail(20), hide_index=True)

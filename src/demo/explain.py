# Explains a recommendation in plain English.
# If an Anthropic API key is set we ask Claude, otherwise we use a simple template.
# Claude only EXPLAINS the decision. It gets the numbers from the decision engine
# and cannot change the level. If its answer looks wrong we use the template instead.

import json
import re

ACTION_TEXT = {
    "reroute_now": "reroute the shipment now",
    "wait_30m_then_reroute": "wait 30 minutes, then reroute if El Paso is still closed",
    "wait_3h_then_reroute": "hold for up to 3 hours, then reroute if El Paso is still closed",
    "wait_until_reopen": "hold and wait for El Paso to reopen (re-check after 2-3 hours)",
}

SYSTEM_PROMPT = """You explain recommendations of a logistics decision-support tool to a human dispatcher at a 3PL.
El Paso International Airport (ELP) is closed and a shipment that was booked on a flight from ELP is affected.
A decision engine has already chosen a level (1 = reroute now, 2 = wait 30 min then re-assess, 3 = hold 2-3 h then re-assess).
Your job is only to explain that choice. You do not make or change the decision; the human dispatcher decides.
Use only the numbers given in the facts. Do not invent prices, times or probabilities.
Keep it short and clear for a busy dispatcher."""

SCHEMA = {
    "type": "object",
    "properties": {
        "level": {"type": "integer"},
        "summary": {"type": "string"},
        "why": {"type": "array", "items": {"type": "string"}},
        "tradeoff": {"type": "string"},
        "what_would_change_the_decision": {"type": "string"},
    },
    "required": ["level", "summary", "why", "tradeoff", "what_would_change_the_decision"],
    "additionalProperties": False,
}


def make_facts(event, shipment, rec):
    # everything the explanation is allowed to talk about
    return {
        "closure_cause": event["cause"],
        "announced_duration_h": None if event["announced_unknown"] else event["announced_duration_h"],
        "long_restriction_announced": bool(event["long_tfr_announced"]),
        "cargo": shipment["commodity"],
        "criticality_1_to_10": int(shipment["criticality"]),
        "destination": shipment["destination"],
        "weight_kg": shipment["weight_kg"],
        "hours_until_deadline_from_now": shipment["deadline_h"],
        "time_to_survive_h": shipment["tts_h"],
        "cost_per_late_hour_usd": shipment["penalty_per_h"],
        "predicted_median_closure_h": rec["median_duration_h"],
        "chance_open_within_30_min": rec["p_open_within_30m"],
        "chance_open_within_3_h": rec["p_open_within_3h"],
        "expected_cost_usd_by_action": rec["expected_costs"],
        "best_reroute_if_done_now": rec["best_reroute_now"],
        "recommended_action": rec["action"],
        "recommended_level": rec["level"],
    }


def template_explanation(facts):
    costs = facts["expected_cost_usd_by_action"]
    best = facts["recommended_action"]
    cheapest_other = min((c for a, c in costs.items() if a != best), default=costs[best])
    reroute = facts["best_reroute_if_done_now"]
    why = [
        f"Predicted closure: about {facts['predicted_median_closure_h']} h "
        f"({facts['chance_open_within_30_min']:.0%} chance it reopens within 30 min, "
        f"{facts['chance_open_within_3_h']:.0%} within 3 h).",
        f"The shipment can absorb about {facts['time_to_survive_h']} h of closure and still be on time "
        f"(cargo: {facts['cargo']}, criticality {facts['criticality_1_to_10']}/10).",
        f"Best reroute right now: {reroute['mode']} via {reroute['via']} for about ${reroute['total_cost']:,.0f} in total.",
    ]
    if facts["long_restriction_announced"]:
        why.append("A long restriction was announced, but long announcements like this were often lifted much earlier in past closures.")
    return {
        "level": facts["recommended_level"],
        "summary": f"Level {facts['recommended_level']}: {ACTION_TEXT[best]}. "
                   f"Expected cost ${costs[best]:,.0f} vs ${cheapest_other:,.0f} for the next best option.",
        "why": why,
        "tradeoff": "Rerouting early costs money for sure; waiting is cheaper only if the airport reopens in time.",
        "what_would_change_the_decision": "A new announcement about the reopening time, or a tighter deadline for this shipment.",
        "source": "template",
    }


def numbers_ok(text, facts):
    # every number Claude writes must come from the facts (small numbers like 1, 2, 3 are fine)
    allowed = [float(x) for x in re.findall(r"-?\d+\.?\d*", json.dumps(facts))]
    for n in re.findall(r"\d[\d,]*\.?\d*", text):
        value = float(n.replace(",", ""))
        if value <= 10:
            continue
        close = False
        for a in allowed:
            if abs(a - value) <= max(1.0, 0.02 * abs(a)):
                close = True
                break
        # percentages: 0.85 in the facts -> "85%" in the text
        for a in allowed:
            if 0 <= a <= 1 and abs(a * 100 - value) <= 1:
                close = True
                break
        if not close:
            return False
    return True


def explain(event, shipment, rec, use_claude=True):
    facts = make_facts(event, shipment, rec)
    if not use_claude:
        return template_explanation(facts)
    try:
        import anthropic
        client = anthropic.Anthropic()
        response = client.beta.messages.create(
            model="claude-opus-5-5",
            max_tokens=2000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": "Facts:\n" + json.dumps(facts, indent=2)}],
        )
        if response.stop_reason == "refusal":
            return template_explanation(facts)
        text = next(b.text for b in response.content if b.type == "text")
        result = json.loads(text)
        # safety checks: same level as the engine and no made-up numbers
        if result["level"] != facts["recommended_level"] or not numbers_ok(text, facts):
            return template_explanation(facts)
        result["source"] = "claude"
        return result
    except Exception:
        # no API key, no internet, etc. -> template
        return template_explanation(facts)

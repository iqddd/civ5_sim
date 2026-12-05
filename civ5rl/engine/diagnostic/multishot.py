"""Frozen multishot corpus construction and native scenario certificates."""

import numpy as np

from civ5rl.core.env import DecisionEnv
from civ5rl.protocols.diagnostic.metrics import decision_metrics
from civ5rl.protocols.diagnostic.multishot import InvalidMultishotSpecification
from civ5sim import Action


def control_episode(spec, passive=False):
    ep = {
        "spec": spec,
        "observations": [],
        "actions": [],
        "chosen": [],
        "old_log_probs": [],
        "decision_metrics": [],
    }
    with DecisionEnv(spec) as env:
        while True:
            state = env.request()
            if state["done"]:
                ep.update(result=state["result"], joint_commands=state["joint_commands"])
                break
            acts = state["actions"]
            shot = next((a for a in acts if a.kind == "ranged"), None)
            action = Action("end_turn") if passive or shot is None else shot
            chosen = acts.index(action)
            probabilities = np.zeros(len(acts), dtype=np.float32)
            probabilities[chosen] = 1
            ep["observations"].append(state["observation"])
            ep["actions"].append(acts)
            ep["chosen"].append(chosen)
            ep["old_log_probs"].append(np.where(probabilities > 0, 0, -np.inf).astype(np.float32))
            ep["decision_metrics"].append(decision_metrics(acts, chosen, probabilities))
            env.step(action)
    check_control(ep, passive)
    return ep


def check_control(ep, passive):
    r, s = ep["result"], ep["spec"]
    if r["reward"] != (0 if passive else 1) or r["reason"] == "diagnostic_decision_limit":
        raise InvalidMultishotSpecification("Multishot control outcome differs")
    if not passive and sum(m["ranged_chosen"] for m in ep["decision_metrics"]) < 2:
        raise InvalidMultishotSpecification("Control won with fewer than two shots")
    events = r["diagnostic_events"]
    own = [i for i, u in enumerate(s["scenario"]["units"]) if u["side"] == s["learner_side"]]
    if any(event["side"] != s["learner_side"] and event["action"]["kind"] != "end_turn" for event in events):
        raise InvalidMultishotSpecification("Multishot opponent used a non-end-turn action")
    if any(event["hp_after"][i] < event["hp_before"][i] for event in events for i in own):
        raise InvalidMultishotSpecification("Multishot opponent damaged the learner")

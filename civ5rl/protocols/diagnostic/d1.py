"""D1 transfer experiment: frozen original cases, fresh optimizer and schedules."""

from civ5rl.protocols.common import advance_stage_state


def is_d1(config):
    return config.get("diagnostic", {}).get("mode") == "D1-transfer"


def next_state_d1(state, passed):
    return advance_stage_state(
        state,
        passed,
        update_field="stage_updates",
        update_limit=8,
        success={"status": "passed", "reason": "D1_two_successive_evaluations"},
        failure={"status": "failed", "reason": "D1_update_limit"},
    )

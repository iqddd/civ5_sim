"""PPO boundary timing and accepted-step evidence."""

from time import perf_counter

import torch

from civ5rl.engine.ppo.core import update
from civ5rl.engine.runtime.telemetry import CompilationClock
from civ5rl.protocols.ppo.after_target_bc import check_continuation_kl, fresh_c2_continuation
from civ5rl.protocols.ppo.rules import ADAPTIVE_KL
from civ5rl.provenance.common import write_json


def update_config(config, number):
    """Resolve the optimizer and KL schedule at the saved rollout number."""
    arm = config.get("experiment", {}).get("fresh_c2_arm")
    if arm and fresh_c2_continuation(config):
        check_continuation_kl(config)
        return config
    if number >= 4 and arm in ("A", "B", "C"):
        config = {**config, "ppo": {**config["ppo"], "kl_measurement": ADAPTIVE_KL}}
        if arm == "C":
            # Group similar episode lengths for full KL only. The training
            # sampler keeps its original recurrent spans and shuffle order.
            config["performance"] = {**config["performance"], "kl_sort_sequences_by_length": True}
            config["performance"].setdefault("ppo_cell_scan_checkpointing", False)
    settings = config["optimizer"]
    first = settings.get("first_update_group_lrs")
    if number != 1 or not first:
        return config
    rates = {**settings.get("group_lrs", {}), **first}
    return {**config, "optimizer": {**settings, "group_lrs": rates}}


def run_optimization(
    session, episodes, monitor, deadline, *, decisions, number, phased=False,
    snapshot_state=False, on_step=None, backend=None,
):
    """Run one PPO operation and measure it with the protocol's existing scope."""
    policy, optimizer, device = session.policy, session.optimizer, session.device
    monitor.mark("ppo", **{"rollout" if phased else "update": number})
    delta = 0.0
    weights = None if phased else (
        lambda: policy.state_dict().values() if snapshot_state else policy.parameters()
    )
    before = [value.detach().clone() for value in weights()] if weights is not None else []
    with CompilationClock() as compiler:
        compiler.monitor = monitor
        started = perf_counter()
        extra = {"monitor": monitor, "_backend": backend} if phased else {}
        if on_step is not None:
            extra["on_step"] = on_step
        effective = update_config(session.config, number)
        metrics = update(
            policy, optimizer, episodes, effective, decisions, device, session.shuffle,
            deadline=deadline, **extra,
        )
        ended = perf_counter()
    metrics["runtime_compilation_seconds"] = sum(max(0, b - a) for a, b in compiler.intervals)
    if session.config.get("experiment", {}).get("fresh_c2_arm"):
        if fresh_c2_continuation(effective):
            metrics.update(check_continuation_kl(effective))
        metrics["kl_measurement"] = effective["ppo"]["kl_measurement"]
        metrics["kl_sort_sequences_by_length"] = effective["performance"].get(
            "kl_sort_sequences_by_length", False
        )
        if session.config["experiment"]["fresh_c2_arm"] == "C":
            metrics["cell_scan_checkpointing"] = effective["performance"].get(
                "ppo_cell_scan_checkpointing", True
            )
    if effective["experiment"].get("r464_teacher_pair"):
        from civ5rl.protocols.ppo.r464_pair import check_kl

        metrics.update(check_kl(effective))
    if phased:
        metrics["operation_seconds"] = ended - started
        metrics["operation_without_compilation_seconds"] = metrics["operation_seconds"] - compiler.seconds(
            started, ended
        )
        metrics["PPO_skipped"] = False
    else:
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        delta = float(torch.sqrt(sum(
            (value.detach() - previous).float().square().sum()
            for value, previous in zip(weights(), before)
        )))
    return metrics, delta


def first_step_observer(session, *, phased=False, grouped_counter_check=None, resumed=None):
    """Check and record the first accepted Adam step at a protocol boundary."""
    config, state, out, optimizer = session.config, session.state, session.out, session.optimizer

    def observe(step):
        if not step["accepted"] or (phased and not step.get("full_kl_checked", True)):
            return
        first = out / "first-accepted-step.json"
        first_resumed = out / "first-resumed-step.json"
        save_first = not first.exists()
        save_resumed = resumed is not None and not first_resumed.exists()
        if not (save_first or save_resumed):
            return
        if getattr(optimizer, "working_prodigy", False):
            committed = int(step["committed_accepted_steps"])
            groups = grouped_counter_check(optimizer, state, committed)
            write_json(first, dict(prodigy_steps=groups, step=step))
            return
        counters = sorted({int(value["step"]) for value in optimizer.state.values()})
        if phased:
            committed = int(step["committed_accepted_steps"])
            origin = int(state.get("origin_Adam_counter", 0))
            expected = origin + int(state["optimizer_steps"]) + committed
            if grouped_counter_check is not None:
                grouped = grouped_counter_check(optimizer, state, committed)
                adam = {"Adam_counters": grouped}
            else:
                if counters != [expected] or int(step["accepted_step"]) != committed:
                    raise RuntimeError(f"First PPO Adam counter differs: {counters} != [{expected}]")
                adam = {"Adam_counter": expected}
            write_json(first, {
                **adam,
                "inherited_Adam_counter": state.get("origin_Adam_counters", origin),
                "committed_accepted_steps": state["optimizer_steps"] + committed,
                "step": step,
            })
            return

        parent_steps = config["experiment"]["parent_optimizer_steps"]
        if save_resumed:
            expected = parent_steps + state["optimizer_steps"] + step["accepted_step"]
            if counters != [expected]:
                raise ValueError(f"Resumed Adam counter differs: {counters} != {expected}")
            write_json(first_resumed, {
                "Adam_counters": counters,
                "checkpoint": resumed["latest"],
                "restored_optimizer_steps": resumed["optimizer_steps"],
                "step": step,
            })
        if save_first:
            expected = parent_steps + 1
            if counters != [expected]:
                raise ValueError(f"First accepted Adam counter is {counters}, expected {expected}")
            write_json(first, {"Adam_counters": counters, "step": step})

    return observe

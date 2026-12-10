"""Short technical R464 pilot with one measured warm cycle per arm."""

import torch

from civ5rl.experiments.benchmarks.stock_teacher import measure_stage
from civ5rl.experiments.ppo.after_target_bc.training import train
from civ5rl.protocols.ppo.r464_pair import ARMS, POINTS
from civ5rl.provenance.common import read_json, write_json
from civ5rl.provenance.execution import execution_session


def measure(out, arms, plan, device, runtime_path, max_updates):
    if torch.device(device).type != "cuda":
        raise ValueError("The R464 performance pilot requires CUDA")
    results = {}
    for arm in ARMS:
        config, directory = arms[arm]
        state = read_json(directory / "state.json")
        resume = (directory / "execution.json").exists()
        execution_session(directory, "resume" if resume else "run")
        write_json(out / "status.json", {"status": "training", "stage": arm})
        if state["optimizer_steps"] == 0:
            train(config, plan, directory, device, runtime_path, 1, controlling_out=out)
            state = read_json(directory / "state.json")
            if state["rollouts"] != 1 or state["phase"] != "collect" or not state["optimizer_steps"]:
                raise ValueError("R464 pilot did not reach an accepted R1 boundary")
            execution_session(directory, "resume")
        (directory / "pause.request").unlink(missing_ok=True)
        results[arm] = measure_stage(config, plan, directory, device, runtime_path, max_updates or 4,
                                     controlling_out=out, warm_count=1, cold_count=0)
    forecast = {arm: POINTS[-1]/row["decisions_s"] if row["decisions_s"] else None
                for arm, row in results.items()}
    for arm, row in results.items():
        phases = ("collection", "teacher_labeling", "ppo") if arm == ARMS[0] else ("collection", "ppo")
        for phase in phases:
            evidence = row.get("nvml", {}).get(phase, {})
            load = evidence.get("gpu_core_load_percent")
            row.setdefault("utilization_status", {})[phase] = (
                "unavailable" if load is None else "short_window" if evidence["sample_span_seconds"] < 60
                else "investigate" if load < 60 else "ok"
            )
    status = "passed" if all(row["passed"] for row in results.values()) else "warm_measurement_unavailable"
    result = {"status": status, "device": torch.cuda.get_device_name(), "arms": results,
              "projected_seconds_on_debug": forecast}
    write_json(out / "pilot.json", result)
    write_json(out / "status.json", {"status": "paused", "reason": status, "stage": "pilot"})
    return result

"""Verify the frozen reply-memory result against its ten native half-turn series."""

from collections import Counter

from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.audit.r50_confirmation import series_outcomes
from civ5rl.protocols.evaluation import reply_memory as protocol
from civ5rl.provenance.common import file_sha256, read_json
from civ5sim.engine import digest


def _half_rows(out, plan, passport, series):
    from civ5rl.engine.evaluation.session import evaluation_key_for_identity

    cache = read_json(out / "evaluations.json")
    if (series.keys() != set(protocol.PANELS) or any(set(group) != set(protocol.POLICIES) for group in series.values())
            or len({path for group in series.values() for path in group.values()}) != 10 or len(cache) != 10):
        raise ValueError("Reply-memory requires exactly ten half-turn series")
    rows = {}
    for panel in protocol.PANELS:
        rows[panel] = {}
        for policy in protocol.POLICIES:
            identity = passport["policies"][policy]["half"]["identity"]
            purpose = panel
            fingerprint = identity[0]
            key = evaluation_key_for_identity(
                plan["config"], plan["cases"][panel], identity, purpose, passport["runtime"],
                opponent=protocol.OPPONENT, evaluator=passport["evaluator"],
            )
            path = f"evaluation/{purpose}/{fingerprint[:16]}/{key[:16]}/argmax/{protocol.OPPONENT}"
            row = cache[key]
            run = row["runs"]["argmax"][protocol.OPPONENT]
            if (series[panel][policy] != path or run["directory"] != path
                    or row["purpose"] != purpose or row["policy_hash"] != fingerprint
                    or row["runtime"] != passport["runtime"] or run["summary"]["matches"] != protocol.CASES
                    or set(row["runs"]) != {"argmax"} or set(row["runs"]["argmax"]) != {protocol.OPPONENT}):
                raise ValueError(f"Unbound half-turn series: {panel}/{policy}")
            outcomes = protocol.carry_outcomes(plan["cases"][panel], row["case_outcomes"])
            counts = Counter(outcomes.values())
            summary = run["summary"]
            if (any(summary[result] != counts[result] for result in protocol.WDL)
                    or summary["win_rate"] != counts["W"] / protocol.CASES):
                raise ValueError(f"Half-turn series totals differ from its case outcomes: {panel}/{policy}")
            rows[panel][policy] = outcomes
    return rows


def summarize_cache(out, plan, passport, series, *, verify_matches=False):
    carry = read_json(out / "carry.json")
    protocol.validate_carry(plan["cases"], carry)
    half = _half_rows(out, plan, passport, series)
    outcomes = {}
    for panel in protocol.PANELS:
        cases = plan["cases"][panel]
        outcomes[panel] = {}
        for policy in protocol.POLICIES:
            carry_rows = protocol.carry_outcomes(cases, carry[panel][policy])
            half_rows = half[panel][policy]
            if verify_matches and series_outcomes(
                out, cases, series[panel][policy], case_metadata_only=True,
            ) != half_rows:
                raise ValueError(f"Half-turn cache differs from native outcomes: {panel}/{policy}")
            outcomes[panel][policy] = dict(carry=carry_rows, half=half_rows)
    return protocol.summarize(plan["cases"], outcomes)


def _verify_passport(out, plan, passport):
    execution = read_json(out / "execution.json")
    if passport["plan_sha256"] != digest(plan) or passport["execution"] != execution:
        raise ValueError("Reply-memory plan or execution differs from its passport")
    for path, checksum in execution["binaries"].items():
        if file_sha256(out / "execution-binaries" / path.split("/")[-1]) != checksum:
            raise ValueError(f"Saved native binary differs: {path}")
    expected_runtime = dict(device="cuda", precision="float32", matmul_tf32=False, cudnn_tf32=False,
                            deterministic_algorithms=True, compiled_spatial_heads=True, compile_mode="default",
                            attention_backend="compact_fp32", max_batch=32, wait_seconds=0.001)
    runtime = passport["runtime"]
    if any(runtime[key] != value for key, value in expected_runtime.items()):
        raise ValueError("Reply-memory requires deterministic CUDA FP32")
    saved_runtime = read_json(out / "evaluation-runtime.json")["runtime"]
    if saved_runtime != {key: runtime[key] for key in ("device", "workers", "max_batch", "wait_seconds")}:
        raise ValueError("Reply-memory evaluation runtime differs from its passport")
    policies = passport["policies"]
    variants = {"carry": str(PolicyVariant.CURRENT_VISIBILITY),
                "half": str(PolicyVariant.CURRENT_VISIBILITY_HALF_TURN_RESET)}
    modes = {"carry": "carry", "half": "half_turn_reset"}
    for policy in protocol.POLICIES:
        fingerprints = set()
        for mode in protocol.MODES:
            binding = policies[policy][mode]
            pin = plan["config"]["policies"][policy][mode]
            fingerprint, semantics = binding["identity"]
            if ({"path": binding["path"], "sha256": binding["sha256"]} != pin
                    or semantics != dict(variant=variants[mode], gru_mode=modes[mode])):
                raise ValueError(f"Wrong reply-memory policy binding: {policy}/{mode}")
            fingerprints.add(fingerprint)
        if len(fingerprints) != 1:
            raise ValueError(f"Different carry and half policy tensors: {policy}")
    if len({policies[policy]["half"]["identity"][0] for policy in protocol.POLICIES}) != len(protocol.POLICIES):
        raise ValueError("Reply-memory checkpoint roles must be distinct")


def audit(out, plan):
    status = "incomplete"
    evidence = {}
    try:
        if read_json(out / "status.json").get("status") != "complete":
            raise ValueError("Reply-memory evaluation is incomplete")
        status = "failed"
        passport = read_json(out / "passport.json")
        _verify_passport(out, plan, passport)
        protocol.verify_panel_indices(plan["indices"])
        for role, name in (("carry", "carry.json"), ("carry_provenance", "carry-provenance.json")):
            if file_sha256(out / name) != plan["config"][role]["sha256"]:
                raise ValueError(f"Pinned reply-memory input differs: {name}")
        protocol.validate_carry_provenance(plan["config"], read_json(out / "carry-provenance.json"),
                                           passport["policies"])
        series = read_json(out / "series.json")
        summary = summarize_cache(out, plan, passport, series, verify_matches=True)
        if read_json(out / "summary.json") != summary or not (out / "report.md").is_file():
            raise ValueError("Reply-memory summary differs from matched native and carry outcomes")
        status = "passed"
        evidence = dict(half_matches=len(protocol.POLICIES) * len(protocol.PANELS) * protocol.CASES,
                        carry_matches=len(protocol.POLICIES) * len(protocol.PANELS) * protocol.CASES,
                        worlds=len(protocol.PANELS) * protocol.WORLDS)
    except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
        evidence = {"error": str(error)}
    return dict(status=status, sections={"reply_memory": dict(status=status, **evidence)})

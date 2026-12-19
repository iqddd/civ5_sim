"""Sequential evaluation sessions, checkpoint identities and simulator pools."""

from __future__ import annotations

import platform
import sys
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import torch

from civ5sim.agents import CPV2_VARIANTS

from civ5rl.core.agent import RLAgent
from civ5rl.core.model import Policy
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.evaluation.runtime import EVALUATOR_VERSION
from civ5rl.engine.runtime.shared import pool
from civ5rl.provenance.common import ROOT, file_sha256
from civ5rl.provenance.identity import policy_hash
from civ5sim import combat_ai
from civ5sim.engine import digest

_session = ContextVar("evaluation_session", default=None)


class _EvaluationSession:
    def __init__(self):
        self.policies = OrderedDict()
        self.checkpoint_hashes = {}
        self.workers = None
        self.executor = None

    def close_pool(self):
        if self.executor is not None:
            executor, self.executor = self.executor, None
            executor.shutdown(wait=True, cancel_futures=True)


@contextmanager
def evaluation_session():
    """Keep compiled checkpoints and simulator processes for one sequential run."""
    session = _EvaluationSession()
    token = _session.set(session)
    try:
        yield
    finally:
        _session.reset(token)
        session.close_pool()


@contextmanager
def evaluation_worker_pool(workers):
    session = _session.get()
    if session is None:
        with pool(workers) as executor:
            yield executor
        return
    if session.workers != workers:
        session.close_pool()
        session.workers = workers
    if session.executor is None:
        session.executor = pool(workers)
    try:
        yield session.executor
    except BaseException:
        session.close_pool()
        raise


def started_pool_workers(executor):
    """Count children started by the lazy spawn pool for warmup diagnostics."""
    return len(executor._processes or {}) if executor is not None else 0


def prepare_evaluation_policy(policy, device):
    """FP32 inference with compiled spatial/heads; no training AMP or graph pools."""
    policy = policy.to(device).eval()
    if str(device).startswith("cuda"):
        policy.configure_execution(attention_backend="compact_fp32")
        policy.enable_compile(dynamic=True, mode="default", spatial_mode="default")
    return policy


def _checkpoint_identity(checkpoint):
    path = Path(checkpoint).resolve()
    stat = path.stat()
    return path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def evaluation_policy_identity(checkpoint):
    session = _session.get()
    key = _checkpoint_identity(checkpoint) if session is not None else None
    if session is not None and key in session.checkpoint_hashes:
        return session.checkpoint_hashes[key]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    identity = checkpoint_policy_identity(saved)
    if session is not None:
        session.checkpoint_hashes[key] = identity
    return identity


def checkpoint_policy_identity(saved):
    """Return the evaluator identity of a checkpoint already loaded on the CPU."""
    fingerprint = policy_hash(saved["model"])
    # F2 v1 and v2 have identical tensor layouts but different forward scales.
    versioned = (PolicyVariant.C2_FRAME, PolicyVariant.C2_FRAME_RESET, PolicyVariant.C2_FRAME_MAP, PolicyVariant.C2_FRAME_MAP_RESET,
                 PolicyVariant.C2_FRAME_HALF_TURN_RESET, PolicyVariant.CURRENT_VISIBILITY_HALF_TURN_RESET,
                 PolicyVariant.MAP_POOL_V2, PolicyVariant.CELL_MEMORY, PolicyVariant.CELL_MEMORY_HALF_TURN,
                 PolicyVariant.MAP_HISTORY, PolicyVariant.MAP_HISTORY_OFF,
                 PolicyVariant.MOVE_REVEAL, PolicyVariant.MOVE_REVEAL_ERASED, PolicyVariant.PUBLIC_FRAME_GRU,
                 PolicyVariant.CURRENT_VISIBILITY, PolicyVariant.CURRENT_VISIBILITY_RESET)
    semantics = {"variant": saved["variant"]} if saved["variant"] in versioned else {}
    if saved["variant"] in (PolicyVariant.C2_FRAME_MAP, PolicyVariant.C2_FRAME_MAP_RESET):
        # Compact unit attention and the factored scorer may round differently.
        semantics["cell_policy_execution"] = 2
    if saved["variant"] in (PolicyVariant.PUBLIC_FRAME_GRU, PolicyVariant.CURRENT_VISIBILITY,
                            PolicyVariant.CURRENT_VISIBILITY_RESET):
        semantics["gru_mode"] = "reset" if saved["variant"] == PolicyVariant.CURRENT_VISIBILITY_RESET else "carry"
    if saved["variant"] == PolicyVariant.C2_FRAME_RESET:
        semantics["gru_mode"] = "reset"
    if saved["variant"] in (PolicyVariant.C2_FRAME_HALF_TURN_RESET, PolicyVariant.CURRENT_VISIBILITY_HALF_TURN_RESET):
        semantics["gru_mode"] = "half_turn_reset"
    a1_modes = {PolicyVariant.CURRENT_VISIBILITY_A1: "carry",
                PolicyVariant.CURRENT_VISIBILITY_A1_HALF_TURN_RESET: "half_turn_reset",
                PolicyVariant.CURRENT_VISIBILITY_A1_RESET: "reset"}
    if saved["variant"] in a1_modes:
        semantics = {"variant": saved["variant"], "gru_mode": a1_modes[saved["variant"]]}
    if saved["variant"] == PolicyVariant.LEARNED_SCOUT:
        scout = saved["scout"]
        semantics = {"variant": saved["variant"], "decode_version": scout.get("decode_version", 1), "carry": scout["carry"],
                     "threshold": scout["threshold"], "scout_weights": policy_hash(scout["weights"])}
        if semantics["decode_version"] in (2, 3):
            semantics["contact_source"] = scout["contact_source"]
        if contact := scout.get("contact_memory"):
            semantics["contact_memory"] = {"weights": policy_hash(contact["weights"]), "carry": contact["carry"],
                                           "threshold": contact["threshold"], "supported": contact["supported"]}
            if semantics["decode_version"] == 3:
                semantics["contact_memory"]["attributes"] = policy_hash(contact["attributes"])
    if readout := saved.get("action_readout"):
        semantics["action_readout"] = {
            "mode": readout["mode"], "rms": list(readout["rms"]), "gate": readout["gate"],
            "weights": policy_hash(readout["weights"]),
        }
    return fingerprint, semantics


def evaluation_policy_hash(checkpoint):
    return evaluation_policy_identity(checkpoint)[0]


def evaluator_fingerprint():
    """Fingerprint the actual rules and numerical implementation on this host."""
    return digest(
        {
            "version": EVALUATOR_VERSION,
            "platform": platform.system(),
            "torch": str(torch.__version__),
            "planner": file_sha256(combat_ai.LIBRARY_PATH),
            "kernel": file_sha256(
                ROOT / "build" / ("combat.dll" if sys.platform == "win32" else "libcombat.so")
            ),
        }
    )


def evaluation_key(config, plan, out, path, purpose, runtime_identity, *, opponent="cp", evaluator=None):
    """Return the canonical key locally or verify one from a recorded evaluator."""
    fingerprint, semantics = (
        ("cp_mirror_" + digest(config["teacher_search"])[:32], {})
        if path == "cp"
        else evaluation_policy_identity(out / path)
    )
    return fingerprint, evaluation_key_for_identity(
        config, plan[purpose], (fingerprint, semantics), purpose, runtime_identity,
        opponent=opponent, evaluator=evaluator,
    )


def evaluation_key_for_identity(config, cases, identity, purpose, runtime_identity, *, opponent, evaluator):
    """Reconstruct a series key from a verified checkpoint identity or its saved binding."""
    fingerprint, semantics = identity
    return digest(
        {
            "purpose": purpose,
            "policy": fingerprint,
            **semantics,
            "mode": "argmax",
            "temperature": config.get("policy_temperature", 1.0),
            "cases": [c["case_hash"] for c in cases],
            "evaluator": evaluator if evaluator is not None else evaluator_fingerprint(),
            "runtime": runtime_identity,
            "search": config["teacher_search"],
            **({"opponent": opponent, "agent_version": 1} if opponent == "cpv2.06" else
               {"opponent": opponent, "agent": file_sha256(ROOT / "civ5sim/cpv2_agent.py")}
               if opponent in CPV2_VARIANTS else {}),
        }
    )


def load_evaluation_policy(checkpoint, device) -> Policy:
    """Reuse the two most recent CUDA checkpoints without changing their weights."""
    session = _session.get()
    key = None
    if session is not None and str(device).startswith("cuda"):
        key = (str(device), *_checkpoint_identity(checkpoint))
        cached = session.policies.get(key)
        if cached is not None:
            session.policies.move_to_end(key)
            return cached
    agent = RLAgent.from_checkpoint(checkpoint, "cpu", "argmax")
    policy = prepare_evaluation_policy(agent.policy, device)
    if key is not None:
        session.policies[key] = policy
        if len(session.policies) > 2:
            session.policies.popitem(last=False)
    return policy

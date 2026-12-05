"""Whole-turn selection, seed schedules and persistent branch identities."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any, NamedTuple, TypedDict

from civ5rl.provenance.common import seed_for
from civ5sim.engine import digest

KIND = "rl01.turn_comparison_collection"
SEED = 17
ARGMAX_VARIANT = 0
MAX_POSITIONS_PER_BATTLE = 2
DEFAULT_POSITION_LIMIT = 512
TURN_TEMPERATURE = 0.5
NAMESPACE = "c2p_turn_comparison_v1"
SCREENING_VARIANTS = range(4)
VARIANT_PAIRS = tuple(combinations(SCREENING_VARIANTS, 2))
TURN_PAIRS_PER_POSITION = len(VARIANT_PAIRS)
SCREENING_REPETITIONS = range(4)
CONFIRMATION_REPETITIONS = range(SCREENING_REPETITIONS.stop, 12)

SOURCE_EPISODE_LIMIT = 1_000_000_000
_BRANCH_POSITION_STRIDE = 100
_BRANCH_VARIANT_STRIDE = 12


def branch_history_id(position: int, variant: int, repetition: int) -> int:
    """Encode the stable ID already stored in whole-turn datasets."""
    if type(position) is not int or position < 0:
        raise ValueError("Invalid turn position index")
    if type(variant) is not int or variant not in SCREENING_VARIANTS:
        raise ValueError("Invalid turn variant")
    if type(repetition) is not int or repetition not in range(_BRANCH_VARIANT_STRIDE):
        raise ValueError("Invalid turn repetition")
    return (
        SOURCE_EPISODE_LIMIT + position * _BRANCH_POSITION_STRIDE + variant * _BRANCH_VARIANT_STRIDE + repetition
    )


class ContinuationSpec(NamedTuple):
    position: Mapping[str, Any]
    variant: int
    repetition: int


class TurnBranch(TypedDict):
    source: str
    command: int
    seed: int
    turn_variant: int
    repetition: int
    position_key: list[int]
    sampling_seed: int


def branch_spec(
    position: Mapping[str, Any], variant: int, repetition: int, source: str | Path
) -> TurnBranch:
    key = position["key"]
    return {
        "source": str(source),
        "command": position["command"],
        "turn_variant": variant,
        "repetition": repetition,
        "position_key": key,
        "seed": seed_for(SEED, key, repetition, namespace=NAMESPACE + "_damage") or 1,
        "sampling_seed": seed_for(SEED, key, variant, namespace=NAMESPACE + "_sampling"),
    }


def position_candidates(
    episode: int,
    case: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    replay: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Require the actual first decision, never skip a forced turn opening."""
    candidates = []
    seen_turns: set[int] = set()
    side = case["learner_side"]
    for history_index, row in enumerate(history):
        turn = row["observation"]["turn"]
        if turn in seen_turns:
            continue
        seen_turns.add(turn)
        command = row["command"]
        if command == 0 or replay["steps"][command - 1]["action"]["kind"] != "end_turn":
            continue
        observation = row["observation"]
        if len(row["actions"]) <= 1 or not any(unit["side"] != side for unit in observation["units"]):
            continue
        candidates.append(
            {
                "key": [episode, turn, side],
                "episode": episode,
                "command": command,
                "world": case["parent_world"],
                "history_index": history_index,
                "observation_sha256": digest(observation),
            }
        )
    return candidates


def select_positions(
    by_world: Mapping[int, Mapping[int, Sequence[dict[str, Any]]]], maximum: int = DEFAULT_POSITION_LIMIT
) -> list[dict[str, Any]]:
    """Round-robin shuffled worlds/battles; exhaust first picks before seconds."""
    rng = random.Random(seed_for(SEED, 0, "positions", namespace=NAMESPACE + "_selection"))
    worlds = sorted(by_world)
    rng.shuffle(worlds)
    episode_order: dict[int, list[int]] = {}
    for world in worlds:
        episodes = sorted(by_world[world])
        rng.shuffle(episodes)
        episode_order[world] = episodes
    battles = []
    for index in range(max((len(episodes) for episodes in episode_order.values()), default=0)):
        for world in worlds:
            if index < len(episode_order[world]):
                battles.append((world, episode_order[world][index]))
    choices = {}
    for world, episode in battles:
        rows = sorted(by_world[world][episode], key=lambda position: tuple(position["key"]))
        choices[episode] = rng.sample(rows, min(MAX_POSITIONS_PER_BATTLE, len(rows)))
    selected = []
    for pick in range(MAX_POSITIONS_PER_BATTLE):
        for _, episode in battles:
            if len(choices[episode]) > pick:
                selected.append(choices[episode][pick])
            if len(selected) >= maximum:
                return selected
    return selected


INTERPRETATION = {
    "primary": "Equal-position mean paired win difference over all fixed candidates, including identical boundary states.",
    "positive": "CI95 lower bound > 0 supports average usefulness of selection on these positions and a subsequent policy-learning experiment; no training is started automatically.",
    "uncertain": "CI95 containing zero leaves the average advantage unresolved.",
    "negative": "CI95 upper bound < 0 supports an average disadvantage relative to argmax on these positions.",
    "scope": "Conditional on the selected positions; not a test of choosing variants from public information or of a learned policy in complete battles.",
    "individual": "Position signs are descriptive: eight repeats give a 12.5 percentage-point resolution.",
    "boundary": "Boundary hashes describe simulator state, excluding agent and GRU memory.",
}


class ScreeningPosition(TypedDict):
    key: list[int]
    world: int
    episode: int
    command: int
    history_index: int
    observation_sha256: str


class SelectedPosition(ScreeningPosition):
    selected_variant: int


class ScreeningCandidate(TypedDict):
    position_key: list[int]
    world: int
    variant: int
    screening_wins: list[int]


class ConfirmationTask(TypedDict):
    position_key: list[int]
    variant: int
    repetition: int
    damage_seed: int
    sampling_seed: int


class ConfirmationManifest(TypedDict):
    schema: int
    namespace: str
    positions: list[SelectedPosition]
    parent_sha256: str
    tasks: list[ConfirmationTask]
    repetitions: list[int]
    interpretation: dict[str, str]

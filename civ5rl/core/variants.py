from dataclasses import dataclass, replace
from enum import StrEnum

from civ5rl.core.schema import C2_HEX_BLOCKS, HEX_BLOCKS


class PolicyVariant(StrEnum):
    C2_FRAME = "C2-current-visibility"
    C2_FRAME_RESET = "C2-current-visibility-reset"
    C2_FRAME_HALF_TURN_RESET = "C2-current-visibility-army-half-turn-reset"
    C2_FRAME_MAP = "C2-current-visibility-F4"
    C2_FRAME_MAP_RESET = "C2-current-visibility-F4-half-turn-reset"
    LEARNED_SCOUT = "C2PA-learned-scouting"
    CURRENT_VISIBILITY = "C2PA-current-visibility"
    CURRENT_VISIBILITY_RESET = "C2PA-current-visibility-reset"
    CURRENT_VISIBILITY_HALF_TURN_RESET = "C2PA-current-visibility-army-half-turn-reset"
    CURRENT_VISIBILITY_A1 = "C2PA-current-visibility-A1"
    CURRENT_VISIBILITY_A1_HALF_TURN_RESET = "C2PA-current-visibility-A1-army-half-turn-reset"
    CURRENT_VISIBILITY_A1_RESET = "C2PA-current-visibility-A1-reset"
    PUBLIC_FRAME_GRU = "C2PA-public-frame"
    ENEMY_TRACE = "C2PA-enemy-trace"
    MOVE_REVEAL = "C2PA-move-reveal"
    MOVE_REVEAL_ERASED = "C2PA-move-reveal-erased"
    MAP_HISTORY = "C2PA-map-history2"
    MAP_HISTORY_OFF = "C2PA-map-history2-off"
    CELL_MEMORY = "C2PA-F4"
    CELL_MEMORY_HALF_TURN = "C2PA-F4-half-turn-reset"
    MAP_POOL = "C2PA-F2"
    MAP_POOL_V2 = "C2PA-F2-v2"
    ACTION_UNITS = "C2PA-A1"
    VALUE_UNITS = "C2PA-A2"
    BOTH_UNITS = "C2PA-A1A2"
    CURRENT_ONLY_MLP = "A"
    CONTACTS_MLP = "B"
    CONTACTS_GRU = "C"
    CONTACTS_GRU_C2 = "C2"
    CONTACTS_GRU_C2_PREVIEW = "C2P"
    CONTACTS_GRU_C2_PREVIEW_ACTIONS = "C2PA"
    CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU = "C2PA-pre-GELU"


@dataclass(frozen=True)
class VariantSpec:
    variant: PolicyVariant
    uses_contact_history: bool
    is_recurrent: bool
    hex_blocks: int
    uses_unit_attention: bool
    bounded_time_features: bool
    attack_preview: bool = False
    action_context: bool = False
    action_context_pre_gelu: bool = False
    action_units: bool = False
    value_units: bool = False
    map_pool: bool = False
    map_pool_scale: float = 1.0
    cell_memory: str | None = None
    map_history: bool = False
    move_reveal: bool = False
    enemy_trace: bool = False
    current_visibility: bool = False
    reset_army_each_decision: bool = False
    reset_army_each_half_turn: bool = False


VARIANT_SPECS: dict[PolicyVariant, VariantSpec] = {
    PolicyVariant.CONTACTS_GRU_C2_PREVIEW: VariantSpec(
        variant=PolicyVariant.CONTACTS_GRU_C2_PREVIEW, uses_contact_history=True,
        is_recurrent=True, hex_blocks=C2_HEX_BLOCKS, uses_unit_attention=True,
        bounded_time_features=True, attack_preview=True,
    ),
    PolicyVariant.CURRENT_ONLY_MLP: VariantSpec(
        variant=PolicyVariant.CURRENT_ONLY_MLP,
        uses_contact_history=False,
        is_recurrent=False,
        hex_blocks=HEX_BLOCKS,
        uses_unit_attention=False,
        bounded_time_features=False,
    ),
    PolicyVariant.CONTACTS_MLP: VariantSpec(
        variant=PolicyVariant.CONTACTS_MLP,
        uses_contact_history=True,
        is_recurrent=False,
        hex_blocks=HEX_BLOCKS,
        uses_unit_attention=False,
        bounded_time_features=False,
    ),
    PolicyVariant.CONTACTS_GRU: VariantSpec(
        variant=PolicyVariant.CONTACTS_GRU,
        uses_contact_history=True,
        is_recurrent=True,
        hex_blocks=HEX_BLOCKS,
        uses_unit_attention=False,
        bounded_time_features=False,
    ),
    PolicyVariant.CONTACTS_GRU_C2: VariantSpec(
        variant=PolicyVariant.CONTACTS_GRU_C2,
        uses_contact_history=True,
        is_recurrent=True,
        hex_blocks=C2_HEX_BLOCKS,
        uses_unit_attention=True,
        bounded_time_features=True,
    ),
}

VARIANT_SPECS[PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS] = replace(
    VARIANT_SPECS[PolicyVariant.CONTACTS_GRU_C2_PREVIEW],
    variant=PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS,
    action_context=True,
)
VARIANT_SPECS[PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU] = replace(
    VARIANT_SPECS[PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS],
    variant=PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU,
    action_context_pre_gelu=True,
)
VARIANT_SPECS[PolicyVariant.ENEMY_TRACE] = replace(
    VARIANT_SPECS[PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU],
    variant=PolicyVariant.ENEMY_TRACE, enemy_trace=True,
)
VARIANT_SPECS[PolicyVariant.PUBLIC_FRAME_GRU] = replace(
    VARIANT_SPECS[PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU],
    variant=PolicyVariant.PUBLIC_FRAME_GRU, uses_contact_history=False,
)
for variant, mode in ((PolicyVariant.C2_FRAME, None), (PolicyVariant.C2_FRAME_MAP, "carry"),
                      (PolicyVariant.C2_FRAME_MAP_RESET, "half_turn_reset")):
    VARIANT_SPECS[variant] = replace(VARIANT_SPECS[PolicyVariant.CONTACTS_GRU_C2], variant=variant,
                                     uses_contact_history=False, current_visibility=True, cell_memory=mode)
VARIANT_SPECS[PolicyVariant.C2_FRAME_RESET] = replace(
    VARIANT_SPECS[PolicyVariant.C2_FRAME], variant=PolicyVariant.C2_FRAME_RESET,
    reset_army_each_decision=True,
)

for variant in (PolicyVariant.CURRENT_VISIBILITY, PolicyVariant.CURRENT_VISIBILITY_RESET, PolicyVariant.LEARNED_SCOUT):
    VARIANT_SPECS[variant] = replace(VARIANT_SPECS[PolicyVariant.PUBLIC_FRAME_GRU], variant=variant,
                                     current_visibility=True,
                                     reset_army_each_decision=variant == PolicyVariant.CURRENT_VISIBILITY_RESET)
for base, variant in (
    (PolicyVariant.C2_FRAME, PolicyVariant.C2_FRAME_HALF_TURN_RESET),
    (PolicyVariant.CURRENT_VISIBILITY, PolicyVariant.CURRENT_VISIBILITY_HALF_TURN_RESET),
):
    VARIANT_SPECS[variant] = replace(VARIANT_SPECS[base], variant=variant, reset_army_each_half_turn=True)
for base, variant in (
    (PolicyVariant.CURRENT_VISIBILITY, PolicyVariant.CURRENT_VISIBILITY_A1),
    (PolicyVariant.CURRENT_VISIBILITY_HALF_TURN_RESET, PolicyVariant.CURRENT_VISIBILITY_A1_HALF_TURN_RESET),
    (PolicyVariant.CURRENT_VISIBILITY_RESET, PolicyVariant.CURRENT_VISIBILITY_A1_RESET),
):
    VARIANT_SPECS[variant] = replace(VARIANT_SPECS[base], variant=variant, action_units=True)
VARIANT_SPECS[PolicyVariant.MAP_HISTORY] = replace(
    VARIANT_SPECS[PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU],
    variant=PolicyVariant.MAP_HISTORY, map_history=True,
)
for variant in (PolicyVariant.MOVE_REVEAL, PolicyVariant.MOVE_REVEAL_ERASED):
    VARIANT_SPECS[variant] = replace(VARIANT_SPECS[PolicyVariant.MAP_HISTORY], variant=variant, move_reveal=True)

VARIANT_SPECS[PolicyVariant.MAP_HISTORY_OFF] = replace(
    VARIANT_SPECS[PolicyVariant.MAP_HISTORY], variant=PolicyVariant.MAP_HISTORY_OFF,
)
VARIANT_SPECS[PolicyVariant.MAP_POOL] = replace(
    VARIANT_SPECS[PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU],
    variant=PolicyVariant.MAP_POOL, map_pool=True,
)
VARIANT_SPECS[PolicyVariant.MAP_POOL_V2] = replace(
    VARIANT_SPECS[PolicyVariant.MAP_POOL], variant=PolicyVariant.MAP_POOL_V2, map_pool_scale=8.0,
)
for variant, actor, critic in ((PolicyVariant.ACTION_UNITS, True, False),
                               (PolicyVariant.VALUE_UNITS, False, True),
                               (PolicyVariant.BOTH_UNITS, True, True)):
    VARIANT_SPECS[variant] = replace(
        VARIANT_SPECS[PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU],
        variant=variant, action_units=actor, value_units=critic,
    )

for variant, mode in ((PolicyVariant.CELL_MEMORY, "carry"), (PolicyVariant.CELL_MEMORY_HALF_TURN, "half_turn_reset")):
    VARIANT_SPECS[variant] = replace(VARIANT_SPECS[PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU],
                                     variant=variant, cell_memory=mode)

RECURRENT_VARIANTS = tuple(variant for variant in PolicyVariant if VARIANT_SPECS[variant].is_recurrent)


def variant_spec(variant: PolicyVariant | str) -> VariantSpec:
    return VARIANT_SPECS[PolicyVariant(variant)]

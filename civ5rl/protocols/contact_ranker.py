"""Public eligibility rule shared by contact ranker collection and evaluation."""

from civ5rl.core.schema import TILE


def contact_kind(encoded):
    if len(encoded.sources) < 2:
        return None
    if (encoded.cells[:, TILE["enemy_type"]] > 0).any():
        return "visible"
    return "remembered" if (encoded.cells[:, TILE["contact_count"]] > 0).any() else None

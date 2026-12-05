"""Stable case-content and physically equivalent layout identities."""

import json

from civ5sim.engine import digest


def physical_hash(scenario):
    """Ignore RNG/unit ordering and identify side-permuted copies together."""
    variants = []
    for swap in (0, 1):
        units = [{**u, "side": u["side"] ^ swap} for u in scenario["units"]]
        units.sort(key=lambda u: json.dumps(u, sort_keys=True))
        variants.append(
            digest(
                {
                    "map": scenario["map"],
                    "units": units,
                    "fog": True,
                    "random_damage": True,
                }
            )
        )
    return min(variants)


def own_state_physical_hash(scenario):
    # Unlike physical_hash, hash only map digest and selected unit fields; keep its wire format.
    # Seeds, side-to-play and unit list order do not create a new physical layout.
    units = [(u["side"], u["type"], u["tile"], u.get("hp", 100)) for u in scenario["units"]]
    flipped = [(1 - s, k, t, hp) for s, k, t, hp in units]
    return digest({"map": digest(scenario["map"]), "units": min(sorted(units), sorted(flipped))})


def case_content_hash(case, key="case_hash"):
    return digest({name: value for name, value in case.items() if name != key})

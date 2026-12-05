"""Coverage for deterministic training case factories."""

from collections import Counter


class CoverageTracker:
    """Track issued physical layouts and insertion-ordered coverage counts."""

    def __init__(self):
        self.physical = set()
        self.duplicates = 0
        self.conditions = Counter()
        self.worlds = Counter()
        self.crops = Counter()

    def record(self, physical_hash, condition, world, crop):
        self.duplicates += physical_hash in self.physical
        self.physical.add(physical_hash)
        self.conditions[condition] += 1
        self.worlds[world] += 1
        self.crops[crop] += 1

    def summary(self):
        return {
            "episodes": sum(self.conditions.values()),
            "physical_unique": len(self.physical),
            "physical_repeats": self.duplicates,
            "conditions": dict(self.conditions),
            "worlds": dict(self.worlds),
            "crops": dict(self.crops),
            "historical_physical_overlap": "not_measured",
        }

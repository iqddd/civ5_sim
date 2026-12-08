"""Verify partition identity and count all learner decisions before fitting."""

from itertools import combinations

from civ5map.maps import content_hash
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json

PREPARATION = ROOT / "artifacts/preparations/m6-learned-scouting"
CORPUS = ROOT / "artifacts/preparations/m6-enemy-trace/corpus.json"
HELD_OUT = ROOT / "artifacts/preparations/m6-reveal/cases.json"
DEVELOPMENT = ROOT / "artifacts/rl/ppo-m5-cpv206-clean-v1/manifest.json"


def audit(*, publish=True, additional_holdout=None):
    corpus = read_json(CORPUS)
    if file_sha256(HELD_OUT) != corpus["cases_sha256"]:
        raise ValueError("Held-out manifest changed")
    splits = {name: [] for name in ("train", "validation", "held_out", "development")}
    lengths = {"train": 0, "validation": 0}
    for idx, source in enumerate(corpus["archives"]):
        path = ROOT / source["path"]
        if file_sha256(path) != source["sha256"]:
            raise ValueError("Changed training archive")
        episodes = load_rollout(path)
        for index, row, world in corpus["selected"]:
            if index != idx:
                continue
            ep = episodes[row]
            if ep["spec"]["parent_world"] != world:
                raise ValueError("Changed parent identity")
            split = "validation" if world in corpus["validation"] else "train"
            splits[split].append(ep["spec"])
            lengths[split] += len(ep["chosen"])
        del episodes
    splits["held_out"] = read_json(HELD_OUT)
    splits["development"] = read_json(DEVELOPMENT)["development_512"]
    if additional_holdout is not None:
        if publish:
            raise ValueError("An added holdout cannot rewrite the original split receipt")
        splits["retention"] = additional_holdout
    keys = {k: {"world": {s["parent_world"] for s in rows},
                "parent": {s["map_entry"]["parent_hash"] for s in rows},
                "geometry": {content_hash(s["scenario"]["map"]) for s in rows}}
            for k, rows in splits.items()}
    overlaps = {f"{a}-{b}": {key: sorted(keys[a][key] & keys[b][key]) for key in keys[a]}
                for a, b in combinations(keys, 2)}
    result = dict(decisions=lengths, games={k: len(v) for k, v in splits.items()},
                  worlds={k: len(v["world"]) for k, v in keys.items()}, overlap=overlaps)
    if publish:
        write_json(PREPARATION / "split-check.json", result)
    if any(v for pair in overlaps.values() for v in pair.values()):
        raise ValueError(f"Overlapping partitions: {overlaps}")
    return result


if __name__ == "__main__":
    print(audit())

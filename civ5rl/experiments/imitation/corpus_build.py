"""Parent-world splits, exact scenarios and explicit RNG stream manifests."""

from pathlib import Path

from civ5map.maps import content_hash, load, save, select_crops
from civ5rl.protocols.corpus.scenarios import manifest_path, validate_corpus
from civ5rl.protocols.corpus.worlds import CROP_SIZES, CROPS_PER_SIZE
from civ5rl.provenance.common import write_json
from civ5sim.engine import digest


def prepare_world(task):
    game, directory, split, seed = task
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    world_path = directory / "world.json"
    try:
        if world_path.exists():
            world = load(world_path)
        else:
            from civ5map.runtime import generate

            world = generate(Path(game), seed, 3, (2, 2, 2, 2, 2))
            save(world, world_path)
        entries = []
        for size in CROP_SIZES:
            crops = select_crops(world, count=CROPS_PER_SIZE, seed=seed, size=size)
            for i, crop in enumerate(crops):
                path = directory / f"crop-{size}-{i}.json"
                save(crop, path)
                entries.append(
                    {
                        "path": manifest_path(path),
                        "size": size,
                        "parent_seed": seed,
                        "parent_hash": content_hash(world),
                        "crop_hash": digest(crop),
                        "split": split,
                    }
                )
        return {"accepted": True, "split": split, "seed": seed, "maps": entries}
    except (ValueError, AttributeError) as exc:
        # Some original-script seeds fail in the existing Lua/Python adapter.
        # Preserve these as explicit generation failures, never as valid worlds.
        import traceback

        return {
            "accepted": False,
            "split": split,
            "seed": seed,
            "error": str(exc),
            "error_type": type(exc).__name__,
            "traceback": traceback.format_exc(),
        }


def prepare_corpus(config, directory, game, workers=4):
    from concurrent.futures import ProcessPoolExecutor

    directory = Path(directory).resolve()
    entries, rejections = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split, spec in config["corpus"]["parent_worlds"].items():
            needed, next_seed = spec["count"], spec["first_seed"]
            ceiling = {"train": 20000, "validation": 30000, "test": 2**32}[split]
            accepted = 0
            while accepted < needed:
                seeds = list(
                    range(next_seed, next_seed + min(workers, needed - accepted))
                )
                if seeds[-1] >= ceiling:
                    raise RuntimeError("Parent-world reserve exhausted")
                tasks = [
                    (str(game), str(directory / split / str(s)), split, s)
                    for s in seeds
                ]
                for result in pool.map(prepare_world, tasks):
                    if result["accepted"]:
                        entries.extend(result["maps"])
                        accepted += 1
                    else:
                        rejections.append(result)
                    print(
                        f"corpus {split} {accepted}/{needed}: seed {result['seed']} accepted={result['accepted']}",
                        flush=True,
                    )
                next_seed = seeds[-1] + 1
    manifest = {
        "schema": 1,
        "kind": "rl01.corpus",
        "generation": config["corpus"],
        "maps": entries,
        "rejections": rejections,
    }
    validate_corpus(manifest)
    write_json(directory / "manifest.json", manifest)
    return manifest

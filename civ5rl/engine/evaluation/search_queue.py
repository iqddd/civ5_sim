"""Resume a dependency graph of outer segments and paired inner branches."""

import json
from dataclasses import replace
from time import perf_counter

from civ5rl.engine.evaluation.search_branch import BranchFailure, Fork, Task, play
from civ5rl.protocols.comparison.repeated_search import decision, random_choice
from civ5rl.protocols.comparison.public_hypotheses import streams
from civ5sim.engine import digest


def fork_id(fork):
    from civ5rl.engine.evaluation.frozen_branches import _stable

    b = fork.boundary
    env = {k: v for k, v in b.env.items() if k != "timings"}
    return digest([_stable([env, b.battle, b.opponent, vars(fork.encoder), fork.hidden]), fork.prefix, fork.logits])


def copies_key(prefix, generator="v1"):
    """Keep the original RNG prefix independent of the placement algorithm."""
    return digest(prefix) if generator == "v1" else digest([generator, prefix])


def continuation_key(fork, public, *, fingerprint=None, generator="v1"):
    dependency = [fork.prefix, fork.logits, digest(fork.hidden.tolist()),
                  None if public else fingerprint or fork_id(fork)]
    if public and generator != "v1":
        dependency.append(generator)
    return digest(dependency)


def fork_tasks(case, fork, generated, key):
    """Emit only detached data to the public pool, including an opaque routing token."""
    pair = fork.pair()
    p = fork.prefix
    seeds = streams(p)
    if {case["scenario"]["seed"], fork.boundary.battle["state"]["rng"]}.intersection(seeds["damage"]):
        raise ValueError("External damage stream collision")
    if generated is not None:
        fork = replace(fork, boundary=None)
        case = None
    for j, seed in enumerate(seeds["damage"]):
        roster = generated["copies"][j]["units"] if generated is not None else None
        for first in (0, 1):
            yield [key, j, seed, digest(roster), pair[first]], Task(-1, case, fork, first, seed, roster)


class SearchQueue:
    def __init__(self, journal, real, public, monitor, out, *, technical, interrupt=None, profile=None):
        self.journal, self.real, self.public = journal, real, public
        self.monitor, self.out, self.technical = monitor, out, technical
        self.interrupt = interrupt
        self.profile = profile

    def _batch(self, jobs, phase, *, detached=False):
        executor = self.public if detached else self.real
        records, pending = {}, []
        for name, dependency, task in jobs:
            if detached:
                # Reject accidental fallback before pickling, not only after
                # delivery to a worker that must never see factual data.
                if (task.case is not None or task.fork is None or task.fork.boundary is not None
                        or not task.roster or len(task.roster) != sum(map(len, task.fork.prefix["armies"]))
                        or any(u["id"] != i for i, u in enumerate(task.roster))):
                    raise ValueError(f"Invalid detached task at {name}")
            record = self.journal.load(name, dependency)
            if record is None:
                pending.append((name, dependency, replace(task, token=len(pending))))
            else:
                records[name] = record[0]
        if pending:
            self.monitor.mark(phase)
            before = executor.statistics()
            start = perf_counter()
            try:
                for token, result, times in executor.run(play, (job[2] for job in pending)):
                    name, dep, _ = pending[token]
                    self.journal.save(name, dep, (result, times))
                    records[name] = result
                    if self.interrupt:
                        self.interrupt(name)
            except BranchFailure as error:
                token, reason = error.args
                name, dep, task = pending[token]
                case_hash = self.cases[name.split("/")[0]]["case_hash"]
                raise ValueError(f"{phase} {name} case={case_hash} dependency={dep} "
                                 f"candidate={task.first}: {reason}") from error
            after = executor.statistics()
            elapsed = perf_counter() - start
            stats = {k: after[k] - before[k] for k in (
                "inference_items", "inference_batches", "forward_seconds", "encoding_seconds", "batch_wait_seconds")}
            stats.update(phase=phase, elapsed_seconds=elapsed, tasks=len(pending))
            with (self.out / "throughput.jsonl").open("a", encoding="utf-8") as f:
                print(json.dumps(stats), file=f)
            print(f"{phase} {len(pending)} tasks in {elapsed:.2f}s", flush=True)
            if self.profile:
                started = perf_counter()
                self.profile(phase, executor.inference)
                if self.journal.contact:
                    elapsed = perf_counter() - started
                    with (self.out / "throughput.jsonl").open("a", encoding="utf-8") as f:
                        print(json.dumps(dict(phase="profiling", elapsed_seconds=elapsed)), file=f)
        return records

    def _generate(self, sites, phase):
        self.monitor.mark(phase)
        started = perf_counter()
        records = {}
        pending = []
        for name, fork in sites.items():
            dep = copies_key(fork.prefix, self.journal.generator)
            item = self.journal.load(name + "/copies", dep)
            if item is None:
                pending.append((name, dep, fork.prefix))
            else:
                records[name] = item[0]
        iterator = self.public.generate((p for _, _, p in pending), self.journal.generator)
        for name, dep, _ in pending:
            try:
                item = next(iterator)
            except Exception as error:
                case_hash = self.cases[name.split("/")[0]]["case_hash"]
                raise ValueError(f"{phase} {name} case={case_hash} public={dep}: {error}") from error
            records[name] = self.journal.save(name + "/copies", dep, item)[0]
        if pending:
            with (self.out / "throughput.jsonl").open("a", encoding="utf-8") as f:
                print(json.dumps(dict(phase=phase, elapsed_seconds=perf_counter() - started,
                                      tasks=len(pending))), file=f)
        return records

    def run(self, cases):
        self.cases = cases
        starts = self._batch(((i + "/start", c["case_hash"], Task(-1, c, search=True, technical=self.technical))
                              for i, c in cases.items()), "prefix")
        active = {i: starts[i + "/start"] for i in cases if isinstance(starts[i + "/start"], Fork)}
        initial = {i: fork_id(f) for i, f in active.items()}
        self._batch(((i + "/" + role, [initial[i], first], Task(-1, cases[i], f, first))
                     for i, f in active.items() for first, role in enumerate(("base", "second"))), "controls")
        for method in (("public",) if self.journal.contact else ("fact", "public")):
            public = method == "public"
            current = active
            for quota in range(1, 5):
                if not current:
                    break
                names = {i: f"{i}/{method}/{quota}" for i in current}
                stage = "first" if quota == 1 else "later"
                generated = self._generate({names[i]: f for i, f in current.items()}, "generator_" + stage) if public else {}
                fingerprints = initial if quota == 1 else {i: fork_id(f) for i, f in current.items()}
                keys = {i: continuation_key(f, public, fingerprint=fingerprints[i], generator=self.journal.generator)
                        for i, f in current.items()}
                phase = method + "_" + stage
                branches = self._batch((
                    (names[i] + f"/branch/{k}", dep, task)
                    for i, f in current.items()
                    for k, (dep, task) in enumerate(fork_tasks(cases[i], f, generated[names[i]] if public else None, keys[i]))
                ), phase, detached=public)
                jobs = []
                for i, f in current.items():
                    name = names[i]
                    choice = decision([branches[name + f"/branch/{k}"]["outcome"] for k in range(8)])
                    self.journal.seal(name + "/choice", keys[i], choice)
                    if self.interrupt:
                        self.interrupt(name + "/choice")
                    jobs.append((name + "/outer", [fingerprints[i], choice],
                                 Task(-1, cases[i], f, choice["first"], search=quota < 4, technical=self.technical)))
                results = self._batch(jobs, phase + "_outer")
                current = {i: results[n + "/outer"] for i, n in names.items() if isinstance(results[n + "/outer"], Fork)}
                if self.journal.contact and quota == 1:
                    # Reuse the entire first segment through the next decision or terminal.
                    self._random_later(current)

    def _random_later(self, current):
        for quota in range(2, 5):
            if not current:
                break
            jobs = []
            for i, fork in current.items():
                name = f"{i}/random_later/{quota}"
                choice = random_choice(fork.prefix, quota, fork.pair())
                self.journal.seal(name + "/choice", [choice["digest"], quota], choice)
                if self.interrupt:
                    self.interrupt(name + "/choice")
                jobs.append((name + "/outer", [fork_id(fork), choice],
                             Task(-1, self.cases[i], fork, choice["first"], search=quota < 4, technical=self.technical)))
            results = self._batch(jobs, "random_later_outer")
            current = {name.split("/")[0]: result for name, result in results.items() if isinstance(result, Fork)}

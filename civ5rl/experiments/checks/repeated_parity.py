"""Cross-check replay identity, isolation, grouping, and resume on technical cases."""

from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path

from civ5map.maps import passable
from civ5rl.engine.evaluation.search_branch import Fork, Task, play
from civ5rl.engine.evaluation.search_queue import SearchQueue, continuation_key, copies_key, fork_id, fork_tasks
from civ5rl.engine.evaluation.search_store import Journal
from civ5rl.protocols.comparison.repeated_search import decision, random_choice, reconstruct, summarize
from civ5rl.protocols.evaluation.comparison_stats import world_draws
from civ5sim.engine import digest


def _require(ok, message):
    if not ok:
        raise ValueError(f"R95 precheck failed: {message}")


def _control():
    rows = []
    for world in (10, 11):
        for side in (0, 1):
            for placement in ("contact", "separated"):
                calls = dict(fact=[dict(first=0)], public=[dict(first=1)])
                second = "W" if world == 10 else "L"
                arms = reconstruct("L", second, calls, dict(fact="L", public=second))
                rows.append(dict(world=world, side=side, placement=placement, arms=arms, calls=dict(fact=[], public=[])))
    result = summarize(rows)["slices"]["all"]["contrasts"]["public4-base"]
    _require(result["transitions"] == [[0]*3, [0]*3, [4, 0, 4]] and result["W"]["delta_pp"] == 50
             and result["W"]["ci95"] == [0, 100] and (world_draws(2) == [0, 0]).all(1).any(), "paired estimands")


def _contact_control():
    # Keep the byte order, domain separation and integer thresholds stable across retries.
    prefix = dict(version="fixed", decision=7)
    choices = [random_choice(prefix, k, ("A", "B")) for k in range(2, 5)]
    _require([(c["draw"], c["command"]) for c in choices] == [(65, "B"), (359, "A"), (152, "A")],
             "public PCG64 stream")
    rows = [dict(world=w, arms=dict(base="L", second="D", public1="L", public4="W" if w == 1 else "L",
                                    random_later="L"), calls=dict(public=[], random_later=[]))
            for w in (2, 1) for _ in range(4)]
    contrasts = summarize(rows, contact=True)["slices"]["all"]["contrasts"]
    primary = contrasts["public4-second"]
    _require(len(contrasts) == 8 and primary["W"]["ci95"] == [0, 100]
             and primary["transitions"] == [[0]*3, [4, 0, 4], [0]*3], "contact contrasts")


def _isolation(public, case, fork, journal):
    changed = deepcopy(fork)
    battle = changed.boundary.battle
    p = changed.prefix
    hidden = [u for u in battle["units"] if u["side"] != p["side"] and u["hp"]
              and not p["frames"][-1]["visibility"][u["tile"]]]
    occupied = {u["tile"] for u in battle["units"] if u["hp"]}
    tile = next(t for t, cell in enumerate(p["map"]["tiles"]) if passable(cell)
                and t not in occupied and not p["frames"][-1]["visibility"][t])
    hidden[0].update(tile=tile, hp=1)
    battle["state"]["rng"] ^= 177
    changed.boundary.opponent.clear()
    changed.boundary.opponent.update(queue=["changed"], memory={"changed": True})
    altered = deepcopy(case)
    altered.update(parent_world=-1, placement="unknown", case_hash="changed", agent_seeds=[77, 99])
    altered["scenario"]["map"]["spawn_candidates"] = []
    generator = journal.generator
    changed_key = continuation_key(changed, True, generator=generator)
    _require(fork_id(changed) != fork_id(fork) and changed_key == continuation_key(fork, True, generator=generator)
             and changed.pair() == fork.pair(), "public key and pair")
    copies = list(public.generate([p], generator))[0][0]
    _require(copies == journal.load("2/public/1/copies", copies_key(p, generator))[0], "hypotheses")
    if generator != "v1":
        _require(changed_key != continuation_key(fork, True) and copies_key(p, generator) != digest(p),
                 "versioned public dependencies")
        if journal.contact:
            for k in range(2, 5):
                _require(random_choice(p, k, changed.pair()) == random_choice(fork.prefix, k, fork.pair()),
                         "random choice isolation")
        else:
            _require(copies != list(public.generate([p], "v1"))[0][0], "compact placement fixture")
    jobs = list(fork_tasks(altered, changed, copies, changed_key))
    reverse = [replace(task, token=k) for k, (_, task) in reversed(list(enumerate(jobs)))]
    actual = {k: result for k, result, _ in public.run(play, reverse)}
    for k, (dep, _) in enumerate(jobs):
        _require(actual[k] == journal.load(f"2/public/1/branch/{k}", dep)[0], "hidden state or candidate order")
    _require(decision([actual[k]["outcome"] for k in range(8)]) == journal.load("2/public/1/choice", changed_key),
             "selection")


def _interruptions(out, case, journal, real, public, monitor, passport, method):
    class Stop(Exception):
        pass

    random = method == "random_later"
    site = f"2/{method}/{2 if random else 1}/"
    for suffix in (("choice",) if random else ("branch/", "choice")):
        with TemporaryDirectory() as tmp, closing(Journal(Path(tmp) / "probe.sqlite", passport)) as copy:
            # Populate only records committed before this simulated restart.
            stop = site + suffix
            completed = 0
            for record in journal.db.execute("SELECT * FROM jobs ORDER BY rowid"):
                if record[0].startswith(site + "branch/"):
                    completed += 1
                if record[0] == stop or suffix == "branch/" and completed > 6:
                    break
                copy.db.execute("INSERT INTO jobs VALUES (?,?,?,?)", record)
            copy.db.commit()

            def interrupt(name):
                if name.startswith(stop):
                    raise Stop

            queue = SearchQueue(copy, real, public, monitor, out, technical=True, interrupt=interrupt)
            try:
                queue.run({"2": case})
            except Stop:
                pass
            else:
                raise ValueError("Missing simulated interruption")
            # Consume completed jobs and reconstruct the first post-choice boundary.
            queue.interrupt = lambda name: interrupt(stop) if name == site + "outer" else None
            try:
                queue.run({"2": case})
            except Stop:
                pass
            f = copy.load("2/start", case["case_hash"])[0]
            key = continuation_key(f, method == "public", generator=journal.generator)
            if random:
                first_key = continuation_key(f, True, generator=journal.generator)
                selection = copy.load("2/public/1/choice", first_key)
                f = copy.load("2/public/1/outer", [fork_id(f), selection])[0]
                key = [digest(f.prefix), 2]
            choice = copy.load(site + "choice", key)
            _require(choice == journal.load(site + "choice", key), "resumed choice")
            dep = [fork_id(f), choice]
            saved = journal.load(site + "outer", dep)[0]
            restored = copy.load(site + "outer", dep)[0]
            if isinstance(saved, Fork):
                _require(fork_id(saved) == fork_id(restored) and restored.prefix["turn"] > f.prefix["turn"],
                         "post-restart GRU, executed history, CP, clock and RNG")
            else:
                _require(saved == restored, "post-restart terminal replay")


def verify(out, cases, real, public, monitor, passport, journal):
    if journal.contact:
        _contact_control()
    else:
        _control()
    case = cases[2]
    fork = journal.load("2/start", case["case_hash"])[0]
    base = journal.load("2/base", [fork_id(fork), 0])[0]
    direct = list(real.run(play, [Task(0, case)]))[0][1]
    _require(direct == base, "forced argmax replay")
    tasks = [Task(i, c, search=True, technical=True) for i, c in enumerate(cases[:4])]
    original = {i: f for i, f, _ in real.run(play, tasks)}
    reverse = {i: f for i, f, _ in real.run(play, reversed(tasks))}
    _require(all(fork_id(original[i]) == fork_id(reverse[i]) for i in original), "case order")
    _require(fork_id(original[2]) == fork_id(fork), "restored prefix")
    _isolation(public, case, fork, journal)
    resumed_methods = ["fact"] if journal.generator == "v1" else ["fact", "public"]
    if journal.contact:
        resumed_methods = ["public", "random_later"]
    for method in resumed_methods:
        _interruptions(out, case, journal, real, public, monitor, passport, method)
    if journal.contact:
        from civ5rl.engine.audit.repeated_search import case_result

        row = case_result(journal, "2", case)
        calls = row["calls"]
        _require(calls["random_later"][0]["boundary"] == calls["public"][1]["boundary"], "shared first segment")
        _require(decision(list("WWDLLDDL"))["first"] == 0 and decision(list("LWDLLDDL"))["first"] == 1,
                 "strict win advantage")
        # A terminal start has no eligible opportunity. Test the five-way reconstruction directly.
        journal.seal("terminal/start", case["case_hash"], (base, {}))
        terminal = case_result(journal, "terminal", case)
        _require(len(set(terminal["terminal"].values())) == 1 and len(terminal["arms"]) == 5
                 and not any(terminal["calls"].values()), "no call")
        return dict(status="passed", calls=calls, terminal=row["terminal"], isolation=True, reversed=True,
                    no_call=True, resumed_methods=resumed_methods)
    checks = []
    for method in ("fact", "public"):
        current = fork
        for quota in range(1, 5):
            name = f"2/{method}/{quota}"
            key = continuation_key(current, method == "public", generator=journal.generator)
            choice = journal.load(name + "/choice", key)
            checks.append(dict(name=name, turn=current.prefix["turn"], **choice))
            nxt = journal.load(name + "/outer", [fork_id(current), choice])[0]
            if isinstance(nxt, Fork):
                _require(nxt.prefix["turn"] > current.prefix["turn"], "same half-turn")
            current = nxt
            if not isinstance(current, Fork):
                break
        _require(isinstance(current, dict) and current["terminal_sha256"], "terminal")
    _require(any(c["delta"] == 0 and not c["first"] for c in checks) and any(c["first"] for c in checks),
             "real tie and replacement")
    # Separated first frame, then an artificial one-decision technical horizon.
    short = dict(cases[0], learner_decision_limit=1)
    no_fork = list(real.run(play, [Task(0, short, search=True, technical=True)]))[0][1]
    _require(isinstance(no_fork, dict) and no_fork["reason"] == "diagnostic_decision_limit", "no call")
    result = dict(status="passed", calls=checks, terminal=base["terminal_sha256"], groups=len(original),
                  no_call=True, isolation=True, reversed=True, resumed=["pending", "choice"])
    if journal.generator != "v1":
        result.update(generator=journal.generator, resumed_methods=resumed_methods)
    return result

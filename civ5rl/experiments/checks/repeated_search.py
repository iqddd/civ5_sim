"""Local parity and recovery probes using only the technical panel."""

from contextlib import closing

from civ5rl.engine.evaluation.search_queue import SearchQueue
from civ5rl.engine.evaluation.search_store import Journal
from civ5rl.provenance.common import write_json


def check(out, cases, real, public, monitor, passport):
    with closing(Journal(out / "checks.sqlite", passport)) as journal:
        queue = SearchQueue(journal, real, public, monitor, out, technical=True)
        queue.run({"2": cases[2]})
        from civ5rl.experiments.checks.repeated_parity import verify

        evidence = verify(out, cases, real, public, monitor, passport, journal)
    write_json(out / "precheck.json", evidence)

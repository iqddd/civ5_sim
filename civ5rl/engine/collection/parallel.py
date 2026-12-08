"""Independent inference processes sharing a GPU and a single PPO admission budget."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import shutil
import tempfile
import threading
from time import perf_counter
import traceback

from civ5rl.engine.collection.collector import Collector
from civ5rl.engine.collection.episode_transport import read_episode, write_episode
from civ5rl.engine.runtime.budget import deadline_reached
from civ5rl.protocols.corpus.manifest import validate_cases
from civ5rl.provenance.common import configure


class _EpisodeChannel:
    def __init__(self, conn, folder, count, credit, executor):
        self.conn = conn
        self.folder = folder
        self.count = count
        self.credit = credit
        self.executor = executor
        self.pending = deque()
        self.lock = threading.Lock()

    def send(self, kind, payload):
        with self.lock:
            self.conn.send((kind, payload))

    def request(self, free, idle):
        self.send("request", (free, idle))
        return self.conn.recv()

    def progress(self, count):
        self.count.value = count

    def publish(self, episode):
        if self.pending:
            while self.pending and self.pending[0].done():
                self.pending.popleft().result()
        if len(self.pending) == 2:
            self.pending.popleft().result()
        self.pending.append(self.executor.submit(self._write, episode))

    def _write(self, episode):
        episode_id = episode["spec"]["episode_id"]
        self.credit.acquire()
        write_episode(self.folder / str(episode_id), episode)
        self.send("episode", episode_id)

    def finish(self):
        while self.pending:
            self.pending.popleft().result()


def _serve(conn, config, device, out, options, folder, count, credit, make_policy, parent_checkpoint):
    from civ5rl.engine.collection.opponents import OpponentPool

    try:
        configure(config.get("seed", 17), device)
        policy = make_policy(config, device)
        pool = (
            OpponentPool(config, device, out, parent_checkpoint=parent_checkpoint)
            if config.get("self_play", {}).get("enabled")
            else None
        )
        with ThreadPoolExecutor(1) as executor:
            channel = _EpisodeChannel(conn, folder, count, credit, executor)
            with Collector(
                config, None, device, out / "errors", **options, opponent_pool=pool, episode_channel=channel
            ) as collector:
                channel.send("ready", None)
                while True:
                    request = conn.recv()
                    if request is None:
                        break
                    weights, archive = request
                    policy.load_state_dict(weights)
                    del request, weights
                    if pool is not None:
                        pool.sync_archive(archive)
                    _, _, timing = collector.collect(policy, None, 0)
                    channel.finish()
                    channel.send("done", timing)
    except (BrokenPipeError, EOFError):
        pass
    except BaseException:
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()


class ParallelCollector:
    def __init__(
        self,
        config,
        factory,
        device,
        out,
        *,
        inference_processes,
        make_policy,
        archive_provider=None,
        parent_checkpoint=None,
        **options,
    ):
        self.config, self.factory = config, factory
        self.archive_provider = archive_provider
        self.connections, self.processes, self.counts, self.credits = [], [], [], []
        self.closed = False
        # Prefer RAM-backed files where the full mapped rollout fits.
        shm = Path("/dev/shm")
        scratch = shm if shm.is_dir() and shutil.disk_usage(shm).free >= 8 * 1024**3 else None
        self.storage = tempfile.TemporaryDirectory(prefix="civ5-collection-", dir=scratch)
        self.folder = Path(self.storage.name)
        self.workers = options.pop("cpu_workers")
        self.envs = options.pop("num_envs")
        ctx = mp.get_context("spawn")
        started = perf_counter()
        try:
            for rank in range(inference_processes):

                def share(total):
                    q, r = divmod(total, inference_processes)
                    return q + (rank < r)

                local = dict(options, cpu_workers=share(self.workers), num_envs=share(self.envs))
                local["reply_size"] = min(
                    local["reply_size"], math.ceil(local["num_envs"] / local["cpu_workers"])
                )
                parent, child = ctx.Pipe()
                count, credit = ctx.Value("q", 0), ctx.Semaphore(2)
                process = ctx.Process(
                    target=_serve,
                    args=(
                        child,
                        config,
                        device,
                        out,
                        local,
                        self.folder,
                        count,
                        credit,
                        make_policy,
                        parent_checkpoint,
                    ),
                )
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.connections.append(parent)
                self.processes.append(process)
                self.counts.append(count)
                self.credits.append(credit)
            for conn in self.connections:
                if not conn.poll(300):
                    raise TimeoutError("Inference process initialization timed out")
                tag, data = conn.recv()
                if tag != "ready":
                    raise RuntimeError(data)
        except BaseException:
            self.close(failed=True)
            raise
        self.initialization_seconds = perf_counter() - started

    def collect(
        self,
        policy,
        stage,
        next_episode,
        monitor=None,
        fixed_specs=None,
        trusted_manifest=None,
        deadline=None,
        max_decisions=None,
        episode_length_hint=None,
        training_case_count=None,
    ):
        if fixed_specs is not None:
            validate_cases(fixed_specs, trusted_manifest)
        elif training_case_count is not None:
            fixed_specs = [self.factory.make(next_episode + i, stage) for i in range(training_case_count)]
            self.factory.validate_specs(fixed_specs)
        started = perf_counter()
        weights = {key: value.detach().cpu() for key, value in policy.state_dict().items()}
        archive = self.archive_provider() if self.archive_provider else []
        target = self.config["collection"]["min_learner_decisions_per_update"]
        if max_decisions is not None:
            target = max_decisions if fixed_specs is not None else min(target, max_decisions)
        active = set(self.connections)
        order, finished, timings = [], {}, []
        complete_tokens = 0
        closed_reason = None
        for count in self.counts:
            count.value = 0
        for conn in self.connections:
            conn.send((weights, archive))
        while active:
            ready = wait(active, timeout=300)
            if not ready:
                raise TimeoutError("Inference processes stopped responding")
            for conn in ready:
                kind, payload = conn.recv()
                decisions = sum(count.value for count in self.counts)
                if kind == "request":
                    if closed_reason:
                        conn.send(None)
                        continue
                    free, idle = payload
                    specs = []
                    mean = complete_tokens / len(finished) if finished else episode_length_hint or 128
                    projected = complete_tokens + (len(order) - len(finished)) * mean
                    quota = (
                        max(int(idle), math.ceil((target - projected) / max(1, mean)))
                        if fixed_specs is None
                        else free
                    )
                    for _ in range(min(free, quota)):
                        if deadline_reached(deadline):
                            closed_reason = "deadline"
                            break
                        if (fixed_specs is None or max_decisions is not None) and sum(
                            c.value for c in self.counts
                        ) >= target:
                            closed_reason = "target"
                            break
                        if fixed_specs is None:
                            spec = self.factory.make(next_episode + len(order), stage)
                            self.factory.validate_specs([spec])
                        elif len(order) < len(fixed_specs):
                            spec = fixed_specs[len(order)]
                        else:
                            closed_reason = "cases_exhausted"
                            break
                        order.append(spec["episode_id"])
                        specs.append(spec)
                    conn.send(specs or (None if closed_reason else []))
                elif kind == "episode":
                    episode = read_episode(self.folder / str(payload))
                    self.credits[self.connections.index(conn)].release()
                    if payload in finished or episode["spec"]["episode_id"] != payload:
                        raise RuntimeError("Duplicate or misrouted episode")
                    finished[payload] = episode
                    complete_tokens += len(episode["chosen"])
                elif kind == "done":
                    timings.append(payload)
                    active.remove(conn)
                else:
                    raise RuntimeError(payload)
                if monitor:
                    monitor.mark("collection", rollout_decisions=decisions)
        if len(order) != len(finished) or complete_tokens != sum(c.value for c in self.counts):
            raise RuntimeError("Incomplete parallel rollout")
        timing = dict(
            collection_seconds=perf_counter() - started,
            initialization_seconds=self.initialization_seconds,
            processes=timings,
            admitted_episodes=len(order),
            admission_stop_reason=closed_reason,
        )
        return [finished[i] for i in order], next_episode + len(order), timing

    def close(self, failed=False):
        if self.closed:
            return
        self.closed = True
        if not failed:
            for conn in self.connections:
                try:
                    conn.send(None)
                except (BrokenPipeError, EOFError, OSError):
                    pass
        for child in self.processes:
            if failed and child.is_alive():
                child.terminate()
            # Each collector bounds its own worker shutdown and unlinks its slots.
            # Wait for that cleanup before releasing the owner's resources.
            child.join()
        for conn in self.connections:
            conn.close()
        self.storage.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        self.close(failed=exc_type is not None)

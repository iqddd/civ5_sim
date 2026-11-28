"""Manual public-action previews and isolated replay branches for the local viewer."""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

from civ5rl.engine.evaluation.replay import apply_replay_step
from civ5rl.provenance.common import file_sha256
from civ5sim import Action, Battle
from civ5sim.engine import digest

FIELDS = ("tile", "hp", "moves", "attacked", "acted", "fortified", "waiting")


class BranchWorkerError(RuntimeError):
    """An exception raised during replay continuation in the isolated worker."""


def _play_branch(reply, source, frame, actions, checkpoint, out):
    """Run the branch in an isolated process so it can be cancelled on timeout."""
    from civ5rl.engine.evaluation.branching import branch_replay

    with reply:
        try:
            branch_replay(source, frame + 1, actions, checkpoint=checkpoint, out=out)
        except Exception as exc:
            reply.send(BranchWorkerError(f"Продолжение не создано: {type(exc).__name__}: {exc}"))
        else:
            reply.send(None)


def _wait_for_branch(source, frame, actions, checkpoint, out, *, timeout=600):
    context = get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_play_branch, args=(send, source, frame, actions, checkpoint, out))
    with receive, send:
        process.start()
        send.close()
        received = False
        try:
            if not receive.poll(timeout):
                raise ValueError("Процесс продолжения остановлен по истечении 10 минут")
            try:
                error = receive.recv()
                received = True
            except EOFError as exc:
                raise RuntimeError("Процесс продолжения завершился без результата") from exc
        finally:
            # The branch is finished when it sends a reply. Terminate only a
            # process that has timed out or has been interrupted while waiting.
            if not received and process.is_alive():
                process.terminate()
            process.join()
            process.close()
    if error:
        raise error


class ManualViewer:
    def __init__(self, store, policies):
        self.store, self.policies = store, policies
        self.writer = threading.Lock()

    def source(self, payload):
        path = self.store.paths().get(payload["id"])
        if path is None:
            raise ValueError("Матч не найден")
        replay = json.loads(path.read_text(encoding="utf-8"))
        frame = payload["frame"]
        if type(frame) is not int or not 0 <= frame < len(replay["steps"]):
            raise ValueError("Выберите позицию перед существующей командой")
        if payload.get("source_sha256") and payload["source_sha256"] != file_sha256(path):
            raise ValueError("Исходный реплей изменился; откройте его заново")
        return path, replay, frame

    def checkpoints(self, path, replay):
        candidates = {
            m["id"]: {"id": m["id"], "label": m.get("label", m["id"]), "checkpoint": str(m["checkpoint"])}
            for m in self.policies.models.values()
        }
        checkpoint = replay.get("experiment", {}).get("checkpoint")
        passport = self.store.root / "passport.json"
        if not checkpoint and passport.exists():
            checkpoint = json.loads(passport.read_text(encoding="utf-8")).get("checkpoint")
        if checkpoint:
            candidates["source"] = {
                "id": "source",
                "label": "Модель исходной серии",
                "checkpoint": checkpoint,
            }
        return {k: v for k, v in candidates.items() if Path(v["checkpoint"]).is_file()}

    def preview(self, payload):
        path, replay, frame = self.source(payload)
        case = json.loads(path.with_name("case.json").read_text(encoding="utf-8"))
        actions = payload.get("actions", [])
        if not isinstance(actions, list) or len(actions) > 256:
            raise ValueError("Слишком длинная последовательность")
        frames, steps = [], []
        with Battle(replay["initial"]) as battle:
            for number, step in enumerate(replay["steps"][:frame], 1):
                apply_replay_step(battle, step, mismatch=f"Реплей расходится на {number}")
            if battle.snapshot()["state"]["side"] != case["learner_side"]:
                raise ValueError("Выберите ход модели, а не CP")
            for value in actions:
                if battle.snapshot()["state"]["side"] != case["learner_side"]:
                    raise ValueError("Ход завершён: создайте вариацию для продолжения")
                action = Action(**value)
                if action not in battle.available_actions():
                    raise ValueError("Команда недопустима в текущей позиции")
                result = battle.step(action)
                snapshot = battle.snapshot()
                steps.append(
                    {"action": asdict(action), "result": asdict(result), "state_sha256": digest(snapshot)}
                )
                frames.append(
                    {
                        "turn": snapshot["state"]["turn"],
                        "side": snapshot["state"]["side"],
                        "units": [[u[k] for k in FIELDS] for u in snapshot["units"]],
                        "visibility": [
                            "".join("1" if v else "0" for v in battle.observe(s)["visibility"])
                            for s in (0, 1)
                        ],
                    }
                )
            done = battle.snapshot()["state"]["side"] != case["learner_side"] or any(
                battle.army_status()["destroyed"]
            )
            legal = [] if done else [asdict(a) for a in battle.available_actions()]
        models = self.checkpoints(path, replay)
        return {
            "frames": frames,
            "steps": steps,
            "legal": legal,
            "done": done,
            "source_sha256": file_sha256(path),
            "models": [{"id": v["id"], "label": v["label"]} for v in models.values()],
        }

    def create(self, payload):
        if not self.writer.acquire(blocking=False):
            raise ValueError("Другая вариация уже рассчитывается")
        try:
            self.preview(payload)
            if not payload.get("actions"):
                raise ValueError("Добавьте хотя бы одну команду")
            path, replay, frame = self.source(payload)
            models = self.checkpoints(path, replay)
            if payload.get("model") not in models:
                raise ValueError("Не выбран доступный checkpoint продолжения")
            identifier = "manual-" + uuid.uuid4().hex[:12]
            out = self.store.root / identifier
            _wait_for_branch(path, frame, payload["actions"], models[payload["model"]]["checkpoint"], out)
            return {"id": (out / "replay.json").relative_to(self.store.root).as_posix(), "frame": frame}
        finally:
            self.writer.release()

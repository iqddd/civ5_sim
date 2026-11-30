"""CP coordinator for staging, assault and protection of an exposed shooter."""

from dataclasses import replace

from .combat_ai import Aggression, AssignmentKind as K, SearchReason, SupportMode
from .cp_agent import CPAgent


class CPv203Agent(CPAgent):
    """Choose objectives and compare the plans returned by the CP services."""

    def reset(self, context):
        super().reset(context)
        self._opening = True
        self._first_turn = None
        self._rally = None

    def _new_turn(self):
        super()._new_turn()
        self._phase = 1

    def _observe(self, observation):
        super()._observe(observation)
        if self._opening and any(u["side"] != self.side for u in observation["units"]):
            self._opening = False

    def _assembly_tile(self, army):
        width, height, tiles = self.map["width"], self.map["height"], self.map["tiles"]
        routes = [self._distances(u["tile"]) for u in army]

        def rank(tile):
            neighbors = self._neighbors[tile]
            rough_neighbors = sum(tiles[n]["elevation"] == "hills" or bool(tiles[n]["feature"])
                                  for n in neighbors)
            center = abs(2 * (tile % width) - width + 1) + abs(2 * (tile // width) - height + 1)
            distance = sum(route.get(tile, 1_000_000) for route in routes) / len(routes)
            return (distance + center / 3 - 2 * (tiles[tile]["elevation"] == "hills")
                    + bool(tiles[tile]["feature"]) + rough_neighbors / 4, tile)

        return min(self._neighbors, key=rank)

    def _next_task(self, available, enemies, observation, eligibility=None, actions=()):
        army = [u for u in observation["units"] if u["side"] == self.side]
        if enemies:
            if self._searches >= self._search_limit:
                return None
            enemy = min(enemies, key=lambda e: (
                e["hp"] + 9 * min(self._distance(e["tile"], u["tile"]) for u in army), e["id"]
            ))
            return {"kind": "combat", "target": enemy["tile"], "enemy_id": enemy["id"],
                    "selected": self._select(available, enemy["tile"]),
                    "aggression": Aggression.MEDIUM}

        if self._opening:
            if self._first_turn is None:
                self._first_turn = observation["turn"]
                self._rally = self._assembly_tile(army)
            if observation["turn"] - self._first_turn < 12:
                # The executor can reopen approach participants after a failed
                # plan. Retry this destination only after a physical action.
                ready = [u for u in available if u["id"] not in self._phase_seen[3]
                         and (u["id"], self._rally) not in self._approach_attempts]
                if ready and self._support_calls < self._support_limit:
                    selected = self._select(ready, self._rally)
                    self._phase_seen[3].update(selected)
                    self._approach_attempts.update((uid, self._rally) for uid in selected)
                    return {"kind": "approach", "target": self._rally, "selected": selected}
                return None
        return super()._next_task(available, enemies, observation, eligibility, actions)

    def _choose_combat_plan(self, task, observation, own, enemies, planning):
        target, group = task["target"], task["selected"]
        # Compare with an existing group deployment order, including a full hold.
        deployment = planning.support(target, group, contacts=self.memory,
                                      mode=SupportMode.FORMATION_RANGED_SUPPORT)
        assault, _ = self._combat_search(task, observation, own, enemies, planning)
        guard = min((own[uid] for uid in group), key=lambda u: (
            u["hp"] + (0 if u["type"] in ("archer", "chariot_archer") else 100), u["id"]
        ))
        screen_task = {"target": guard["tile"], "selected": group, "aggression": Aggression.LOW}
        screen, _ = self._combat_search(screen_task, observation, own, enemies, planning, probe=True)

        offers = (("formation", deployment), ("assault", assault), ("screen", screen))
        scores = {}
        plans = {}
        for name, result in offers:
            if result.reason in (SearchReason.INVALID_REQUEST, SearchReason.NOT_IMPLEMENTED):
                raise RuntimeError(f"CP coordinator received {result.reason} for {name}")
            if self._has_commands(result):
                plans[name] = result
                scores[name] = planning.assess_plan(target, result.assignments)
        if not scores:
            return assault
        chosen = max(scores, key=scores.get)
        self._event("plan_comparison", target=target, guard=guard["id"], scores=scores, chosen=chosen)
        plan = plans[chosen]
        # Reassess after one real maneuver. The reverse swap record belongs to
        # the same command. A hold can still finish the remaining group.
        for i, a in enumerate(plan.assignments):
            if a.kind == K.FINISH:
                break
            if a.kind in (K.MOVE, K.RANGED, K.MELEE, K.SWAP):
                return replace(plan, assignments=plan.assignments[:i + 1 + (a.kind == K.SWAP)])
        return plan

    def on_action_result(self, action, result, observation):
        super().on_action_result(action, result, observation)
        if (self._task and self._task["kind"] == "combat" and result.ok
                and action.kind in ("move", "melee", "ranged", "swap")):
            self._task["attempts"] = 0

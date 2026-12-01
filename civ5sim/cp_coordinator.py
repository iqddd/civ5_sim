"""CP coordinator for staging, assault and protection of an exposed shooter."""

from dataclasses import asdict, replace

from .combat_ai import Aggression, AssignmentKind as K, SearchConfig, SearchReason, SupportMode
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


class CPv204Agent(CPv203Agent):
    """Assemble a mutually supporting force and budget search across its turn."""

    # Scores are expressed per passable hex or terrain feature.
    retain_damage_rolls = True
    rollout_turns = 8
    march_weights = (3.52, 8.54, 3.48, 5.6, .4, 7)
    rally_weights = (1.55, .6, 3.33, 1.76, .4, 0)
    screen_pressure = 0

    def __init__(self):
        super().__init__(SearchConfig(position_capacity=180, max_completed=36, max_branches=3))

    def reset(self, context):
        super().reset(context)
        self._scout_turn = None
        self._scout_goal = None
        self._deployed = False
        self._scout_step_turn = None

    @staticmethod
    def _ranged(unit):
        return unit["type"] in ("archer", "chariot_archer")

    def _assembly_tile(self, army):
        width, height, tiles = self.map["width"], self.map["height"], self.map["tiles"]
        routes = [self._distances(u["tile"]) for u in army]

        def quality(tile):
            ground = tiles[tile]
            return (1.3 * (ground["elevation"] == "hills") + .65 * (ground["feature"] in ("forest", "jungle"))
                    - 1.6 * (ground["feature"] in ("flood_plains", "marsh")))

        terrain = {tile: quality(tile) for tile in self._neighbors}
        slowest, average, slots, anchor, centrality, exits = self.rally_weights

        def rank(tile):
            ds = [r.get(tile, 1000) for r in routes]
            neighbors = self._neighbors[tile]
            best = sorted((terrain[n] for n in neighbors), reverse=True)[:max(1, len(army)-1)]
            center = abs(2*(tile % width)-width+1) + abs(2*(tile // width)-height+1)
            return (slowest * max(ds) + average * sum(ds)/len(ds)
                    - slots * (terrain[tile] + sum(best))/(1+len(best)) - anchor * terrain[tile]
                    + centrality * center - exits * len(neighbors), tile)

        return min(self._neighbors, key=rank)

    def act_with_planning(self, observation, actions, planning):
        army = [u for u in observation["units"] if u["side"] == self.side]
        if len(army) != len(observation["units"]):
            return super().act_with_planning(observation, actions, planning)
        if self._turn != observation["turn"]:
            self._new_turn()
            self._turn = observation["turn"]
        self._observe(observation)
        self._queue.clear()
        self._continuation_hp.clear()
        self._task = self._pending = None
        if self._first_turn is None:
            self._first_turn = self._turn
        if self._rally is None:
            self._rally = self._assembly_tile(army)
        own_turn = (self._turn - self._first_turn) // 2
        goal = self._rally
        if (self._deployed or not self._opening or own_turn >= self.rollout_turns):
            if self._last_seen:
                goal = min(self._last_seen.values(),
                           key=lambda tile: sum(self._distance(u["tile"], tile) for u in army))
            else:
                if self._scout_turn != own_turn:
                    self._scout_turn = own_turn
                    self._scout_goal = self._explore_target(army, observation)
                if self._scout_goal is not None:
                    goal = self._scout_goal

        routes = self._distances(goal)
        forward, spacing, rear, hills, woods, marsh = self.march_weights
        allies = {u["id"]: self._distances(u["tile"]) for u in army}
        def value(unit, tile):
            gaps = [r.get(tile, 1_000_000) for uid, r in allies.items() if uid != unit["id"]]
            spread = sum(max(0, d-1) for d in gaps)/max(1, len(gaps))
            ground = self.map["tiles"][tile]
            poor = ground["feature"] in ("marsh", "flood_plains")
            return (-forward * routes.get(tile, 100) - spacing * spread
                    - rear * max(0, max(gaps, default=0)-3)
                    + hills * (ground["elevation"] == "hills") + woods * (bool(ground["feature"]) and not poor)
                    - marsh * poor)

        best, gain = None, 0
        scout = scout_rank = None
        units = {u["id"]: u for u in army if u["moves"] and not u["waiting"]}
        base = {uid: value(u, u["tile"]) for uid, u in units.items()}
        for action in actions:
            if action.kind != "move" or action.unit not in units:
                continue
            unit = units[action.unit]
            delta = value(unit, action.target) - base[action.unit]
            if unit["hp"] < 90 and not unit["acted"]:
                delta -= 9
            if (self._deployed and self._scout_step_turn != own_turn and unit["hp"] >= 90
                    and routes.get(action.target, 100) < routes.get(unit["tile"], 100)
                    and any(uid != unit["id"] and r.get(action.target, 100) <= 1 for uid, r in allies.items())):
                rank = (not self._ranged(unit), delta, -routes[action.target])
                if scout_rank is None or rank > scout_rank:
                    scout, scout_rank = action, rank
            if delta > gain:
                best, gain = action, delta
        if best is not None:
            return self._issue(best)
        if scout is not None:
            self._scout_step_turn = own_turn
            self._event("coordinator_choice", chosen="scout", reason="supported_recon", target=goal)
            return self._issue(scout)
        # Once the whole force has assembled, its next objective is reconnaissance.
        if all(self._distance(u["tile"], self._rally) <= 2 for u in army):
            self._deployed = True
        return self._end("formation_in_position")

    def _next_task(self, available, enemies, observation, eligibility=None, actions=()):
        if not enemies or not self.screen_pressure:
            return super()._next_task(available, enemies, observation, eligibility, actions)
        army = [u for u in observation["units"] if u["side"] == self.side]
        def priority(enemy):
            tile = enemy["tile"]
            distances = [self._distance(u["tile"], tile) for u in army]
            near = sum(self._distance(u["tile"], tile) <= 3 for u in available)
            immediate = sum(a.kind in ("ranged", "melee") and a.target == tile for a in actions)
            threatened = sum(self._ranged(u) and d <= 2 for u, d in zip(army, distances))
            return (enemy["hp"] + 8*min(distances) - 8*self._ranged(enemy) - 9*immediate
                    - 7*near - self.screen_pressure*threatened, enemy["id"])
        target = min(enemies, key=priority)
        return {"kind": "combat", "target": target["tile"], "enemy_id": target["id"],
                "selected": self._select(available, target["tile"]), "aggression": Aggression.MEDIUM}

    def _new_turn(self):
        super()._new_turn()
        self._contact_at_search = frozenset()

    def _cancel(self, reason):
        super()._cancel(reason)
        if reason in ("casualties_changed", "continuation_changed", "precondition_failed",
                      "state_changed", "movement_interrupted", "target_changed"):
            self._contact_at_search = frozenset()

    def _choose_combat_plan(self, task, observation, own, enemies, planning):
        tile, group = task["target"], task["selected"]
        formation = planning.support(tile, group, contacts=self.memory, mode=SupportMode.GUARDED_FORMATION)
        contacts = frozenset(u["id"] for u in enemies)
        # Each newly sighted opponent can reopen tactical planning in this turn.
        if self._searches and contacts <= self._contact_at_search:
            self._event("coordinator_choice", chosen="formation", reason="contacts_already_searched")
            return formation
        self._contact_at_search |= contacts
        assault, _ = self._combat_search(task, observation, own, enemies, planning)
        plans = {"formation": formation}
        reason = "plan_scores"
        if self._has_commands(assault):
            # Score the executable maneuvers and their first action separately.
            # A second unit may be better off healing. RESTART needs a fresh observation.
            first = None
            stop = len(assault.assignments)
            for i, order in enumerate(assault.assignments):
                if order.kind in (K.RESTART, K.FINISH):
                    stop = i
                    break
                if first is None and order.kind in (K.MOVE, K.RANGED, K.MELEE, K.SWAP):
                    first = i + 1 + (order.kind == K.SWAP)
            if first is not None:
                plans["tacticai"] = replace(assault, assignments=assault.assignments[:stop])
                if first < stop:
                    plans["tacticai_first"] = replace(assault, assignments=assault.assignments[:first])
        else:
            failures = assault.diagnostics
            if failures.risk_rejections and failures.bad_units:
                reason = "unsafe_finish"
                guard = min((own[uid] for uid in failures.bad_units if uid in own),
                            key=lambda u: u["hp"], default=None)
                if guard is not None:
                    screen = planning.support(guard["tile"], group, contacts=self.memory, mode=SupportMode.SCREEN)
                    if self._has_commands(screen):
                        plans["screen"] = screen
            elif failures.budget_exhausted:
                reason = "search_budget"
            elif failures.improvement_rejections:
                reason = "no_improving_finish"
            else:
                reason = assault.reason.value

        scores = ({name: planning.assess_plan(tile, plan.assignments, guarded=True)
                   for name, plan in plans.items()} if len(plans) > 1 else {})
        chosen = max(scores, key=scores.get) if scores else "formation"
        self._event("coordinator_choice", chosen=chosen, reason=reason, scores=scores,
                    search_reason=assault.reason.value, diagnostics=asdict(assault.diagnostics))
        return plans[chosen]

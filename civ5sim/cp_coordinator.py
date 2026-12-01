"""CP coordinator for staging, assault and protection of an exposed shooter."""

from dataclasses import asdict, replace
from math import hypot

from .combat_ai import Aggression, AssignmentKind as K, BattleObjective, SearchConfig, SearchReason, SupportMode
from .cp_agent import CPAgent, hex_distance
from .engine import UNIT_TYPES


class CPv203Agent(CPAgent):
    """Choose objectives and compare the plans returned by the CP services."""

    deprecated_version = "cpv2.03"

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
        task["plan_source"] = {"assault": "tacticai", "screen": "screen", "formation": "formation"}[chosen]
        task["plan_target"] = guard["tile"] if chosen == "screen" else target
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
    deprecated_version = "cpv2.04"
    retain_damage_rolls = True
    rollout_turns = 8
    march_weights = (3.22, 8.54, 3.48, 1.95, 0.28, 5.96)
    rally_weights = (1.43, 0.85, 3.33, 1.76, 0.59, 0)
    screen_pressure = 19.14

    def __init__(self):
        super().__init__(SearchConfig(position_capacity=240, max_completed=72, max_branches=3,
                                      battle_objective=True, risk_budget_base=2))

    def reset(self, context):
        super().reset(context)
        self._scout_turn = None
        self._scout_goal = None
        self._deployed = False
        self._scout_step_turn = None
        self._last_contact_area = None
        self._sweep_goal = None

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

    def _explore_target(self, group, observation):
        if self._sweep_goal is not None and not observation["visibility"][self._sweep_goal]:
            return self._sweep_goal
        # Probe the last engagement first, then sweep unseen terrain toward
        # the middle of the map where an opposing force can approach.
        w, h = self.map["width"], self.map["height"]
        origin = self._last_contact_area if self._last_contact_area is not None else (h // 2) * w + w // 2
        routes = [self._distances(u["tile"]) for u in group]
        unseen = [t for t in self._neighbors if not observation["visibility"][t] and t in routes[0]]
        self._sweep_goal = min(unseen, key=lambda t: (
            self._seen_at[t], min(r.get(t,1000) for r in routes) + 2 * hex_distance(self.map,t,origin), t
        ), default=None)
        return self._sweep_goal

    def act_with_planning(self, observation, actions, planning):
        army = [u for u in observation["units"] if u["side"] == self.side]
        if len(army) != len(observation["units"]):
            enemies = [u for u in observation["units"] if u["side"] != self.side]
            self._last_contact_area = min(enemies, key=lambda e: (
                min(self._distance(u["tile"],e["tile"]) for u in army),e["hp"]
            ))["tile"]
            self._sweep_goal = None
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
        exploring = self._deployed or not self._opening or own_turn >= self.rollout_turns
        if exploring:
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
            if (exploring and self._scout_step_turn != own_turn and unit["hp"] >= 70
                    and routes.get(action.target, 100) < routes.get(unit["tile"], 100)
                    and (len(army) == 1 or any(uid != unit["id"] and r.get(action.target, 100) <= 2 for uid, r in allies.items()))):
                rank = (not self._ranged(unit), unit["hp"], delta, -routes[action.target])
                if scout_rank is None or rank > scout_rank:
                    scout, scout_rank = action, rank
            if delta > gain:
                best, gain = action, delta
        if scout is not None:
            self._scout_step_turn = own_turn
            self._event("coordinator_choice", chosen="scout", reason="supported_recon", target=goal)
            return self._issue(scout)
        if best is not None:
            return self._issue(best)
        # Once the whole force has assembled, its next objective is reconnaissance.
        if all(self._distance(u["tile"], self._rally) <= 2 for u in army):
            self._deployed = True
        return self._end("formation_in_position")

    def _next_task(self, available, enemies, observation, eligibility=None, actions=()):
        if not enemies or self._searches >= self._search_limit:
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
                "selected": self._select(available, target["tile"]), "aggression": Aggression.BRAVEHEART}

    def _choose_combat_plan(self, task, observation, own, enemies, planning):
        assault, _ = self._combat_search(task, observation, own, enemies, planning)
        diagnostics = assault.diagnostics
        chosen, result = "tacticai", assault
        if diagnostics.failure == "unsafe_finish":
            guard = min((own[uid] for uid in diagnostics.risk_only_units), key=lambda u: u["hp"])
            screen = planning.support(guard["tile"], task["selected"], contacts=self.memory,
                                      mode=SupportMode.SCREEN)
            if self._has_commands(screen):
                chosen, result = "screen", screen
        if not self._has_commands(result):
            chosen = "recovery"
        task["plan_source"] = chosen
        task["plan_target"] = guard["tile"] if chosen == "screen" else task["target"]
        self._event("coordinator_choice", chosen=chosen, reason=diagnostics.failure or assault.reason.value,
                    target=task["target"], diagnostics=asdict(diagnostics))
        return result


class CPv205Agent(CPv204Agent):
    """Deploy compact armies together and assign local groups in larger battles."""

    rally_weights = (1, 1, 0.5, 2, 1, 0)
    large_army_objective = BattleObjective.GROUP_EXCHANGE
    deprecated_version = None

    def config_for_army(self, army):
        # A center and its six neighbors can accommodate one compact formation.
        objective = self.large_army_objective if len(army) > 7 else BattleObjective.EXCHANGE
        return replace(self.config, battle_objective=objective)

    def reset(self, context):
        self.config = self.config_for_army(context["armies"][context["side"]])
        group = self.config.battle_objective == self.large_army_objective
        self.rally_weights = CPv204Agent.rally_weights if group else type(self).rally_weights
        super().reset(context)

    def _next_task(self, available, enemies, observation, eligibility=None, actions=()):
        task = super()._next_task(available, enemies, observation, eligibility, actions)
        if (self.config.battle_objective != self.large_army_objective or
                not task or task["kind"] != "combat" or not eligibility):
            return task
        groups = {e["id"]: [u for u in available if u["id"] in eligibility.get(e["id"], ())]
                  for e in enemies}
        candidates = [e for e in enemies if len(groups[e["id"]]) >= 2]
        if candidates:
            target = max(candidates, key=lambda e: (e["id"] == task["enemy_id"], len(groups[e["id"]])))
            task.update(enemy_id=target["id"], target=target["tile"],
                        selected=self._select(groups[target["id"]], target["tile"]))
        return task


class CPv206Agent(CPv205Agent):
    """Deploy a large force by role and assign visible contacts to tactical groups."""

    large_army_objective = BattleObjective.GROUP_ENGAGEMENT

    def reset(self, context):
        super().reset(context)
        self._posts = {}
        self._sightings = {}
        self._visible_targets = {}

    def _observe(self, observation):
        super()._observe(observation)
        if self.config.battle_objective != self.large_army_objective:
            return
        turn = observation["turn"]
        visible = {u["id"]: u for u in observation["units"] if u["side"] != self.side}
        self._visible_targets = {u["tile"]: (uid, u["hp"]) for uid, u in visible.items()}
        for uid, unit in visible.items():
            self._sightings[uid] = (UNIT_TYPES.index(unit["type"]), unit["tile"], unit["hp"], turn)
        estimates = []
        for uid, (kind, tile, hp, last_turn) in self._sightings.items():
            age = (turn - last_turn + 1) // 2
            if uid not in visible and age <= 1:
                estimates.append((kind, tile, min(100, hp + age * 5), age))
        estimates.sort(key=lambda e: (e[3], e[0] not in (1, 2)))
        self.memory = replace(self.memory, estimates=tuple(estimates))

    def on_action_result(self, action, result, observation):
        if action.kind in ("ranged", "melee") and action.target in self._visible_targets:
            target, hp = self._visible_targets[action.target]
            if result.damage >= hp:
                self._sightings.pop(target, None)
        super().on_action_result(action, result, observation)

    def _deployment_posts(self, army):
        width, height = self.map["width"], self.map["height"]
        cx = sum(u["tile"] % width for u in army) / len(army)
        cy = sum(u["tile"] // width for u in army) / len(army)
        dx, dy = (width - 1) / 2 - cx, (height - 1) / 2 - cy
        scale = max(1., hypot(dx, dy))
        dx, dy = dx / scale, dy / scale
        cx, cy = cx + 5 * dx, cy + 5 * dy
        posts = {}
        spacing = dict.fromkeys(self._neighbors, 0)
        for unit in sorted(army, key=lambda u: (not self._ranged(u), u["id"])):
            routes = self._distances(unit["tile"])
            front = 0 if self._ranged(unit) else -1
            mobile = unit["type"] in ("chariot_archer", "horseman")

            def cost(tile):
                x, y = tile % width - cx, tile // width - cy
                ground = self.map["tiles"][tile]
                cover = ((ground["elevation"] == "hills") * (1.3 if self._ranged(unit) else 1.)
                         + .5 * (ground["feature"] in ("forest", "jungle"))
                         - 1.6 * (ground["feature"] in ("marsh", "flood_plains")))
                return (abs(x * dx + y * dy - front) + .35 * abs(y * dx - x * dy)
                        + .2 * routes[tile] - 3 * cover * (.45 if mobile else 1.)
                        + 1.8 * spacing[tile], tile)

            tile = min((t for t in routes if t not in posts.values()), key=cost)
            posts[unit["id"]] = tile
            for neighbor in self._neighbors[tile]:
                spacing[neighbor] += 1
        return posts

    def act_with_planning(self, observation, actions, planning):
        if (self.config.battle_objective != self.large_army_objective
                or self._last_contact_area is not None or observation["turn"] >= 24
                or any(u["side"] != self.side for u in observation["units"])):
            return super().act_with_planning(observation, actions, planning)
        if self._turn != observation["turn"]:
            self._new_turn()
            self._turn = observation["turn"]
        self._observe(observation)
        units = {u["id"]: u for u in observation["units"]}
        if not self._posts:
            self._posts = self._deployment_posts(units.values())
        best, best_rank = None, None
        for action in actions:
            if action.kind != "move":
                continue
            unit = units[action.unit]
            routes = self._distances(self._posts[action.unit])
            gain = routes[unit["tile"]] - routes[action.target]
            rank = (gain, -routes[action.target], not self._ranged(unit), -action.unit)
            if gain > 0 and (best_rank is None or rank > best_rank):
                best, best_rank = action, rank
        if best is None:
            return self._end("formation_in_position")
        return self._issue(best)

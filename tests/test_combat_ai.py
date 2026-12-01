"""Planner ABI/ownership tests, independent of installed Civ V sources."""

import ctypes as C
import unittest
from dataclasses import replace

from civ5sim import Action, Battle
from civ5sim import _native as N
from civ5sim.combat_ai import (
    LIBRARY_PATH,
    Aggression,
    Assignment,
    AssignmentKind,
    BattleObjective,
    CallPlanningServices,
    Contact,
    ContactMemory,
    Planner,
    PlanningState,
    PlanningTile,
    PlanningUnit,
    SearchConfig,
    SearchReason,
    SearchRequest,
    SupportMode,
    _Assignment,
    _Config,
    _Contacts,
    _Request,
    _Result,
    _State,
    _Tile,
    _Unit,
)


def state():
    return PlanningState(
        16,
        16,
        tiles=(PlanningTile(0, 0, 0, 0),) * 256,
        units=(PlanningUnit(0, 0, 0, 255), PlanningUnit(1, 1, 1, 0)),
        visibility=(1,) * 256,
        fog=False,
    )


def request(**changes):
    return replace(SearchRequest(state(), 0, 0, 255, (0,)), **changes)


@unittest.skipUnless(LIBRARY_PATH.exists(), "Build tools/build_combat_ai.py first")
class PlannerTests(unittest.TestCase):
    def planner(self, **changes):
        p = Planner(replace(SearchConfig(), **changes))
        self.addCleanup(p.close)
        return p

    def test_unit_zero_tile_255_and_complete_board(self):
        p = self.planner()
        self.assertIn("CP-07", p.version)
        result = p.search(request())
        self.assertEqual(result.reason, SearchReason.NO_PLAN)
        self.assertEqual(result.assignments, ())
        self.assertGreater(result.stats.checked, 0)

    def test_formation_uses_public_enemy_state_for_counterplay(self):
        # A privileged planning envelope also contains invisible enemies and
        # private enemy movement. Neither may influence formation lookahead.
        board = replace(state(), fog=True, units=(
            PlanningUnit(0, 1, 0, 0), PlanningUnit(1, 0, 1, 1, hp=10),
            PlanningUnit(2, 4, 1, 254),
        ), visibility=tuple(int(i < 3) for i in range(256)))
        planner = self.planner()
        def plan(s):
            return planner.support(request(state=s, target=1), SupportMode.FORMATION)
        first = plan(board)
        self.assertEqual(first.reason, SearchReason.COMPLETED)
        self.assertTrue(first.assignments)
        for hidden in (replace(board.units[2], tile=66, hp=1), replace(board.units[2], hp=0)):
            changed = replace(board, units=(board.units[0],
                replace(board.units[1], moves=0, attacked=1), hidden))
            self.assertEqual(first.assignments, plan(changed).assignments)

    def test_group_plan_with_remembered_contact_ignores_actual_hidden_position(self):
        memory = ContactMemory(2, 0, (Contact(2, 0),), ((1, 13, 75, 1),))
        units = (PlanningUnit(0, 1, 0, 6), PlanningUnit(1, 0, 1, 7, hp=10),
                 PlanningUnit(2, 1, 1, 13))
        board = PlanningState(5, 5, (PlanningTile(0, 0, 0, 0),) * 25, units,
                              tuple(int(t < 12) for t in range(25)), turn=2, fog=True)
        planner = self.planner(battle_objective=BattleObjective.GROUP_ENGAGEMENT)
        def plan(board):
            return planner.search(request(state=board, expected_turn=2, target=7, contacts=memory))
        expected = plan(board)
        self.assertTrue(any(a.kind == AssignmentKind.RANGED for a in expected.assignments))
        for hidden in (replace(units[2], tile=24, hp=1), replace(units[2], hp=0)):
            self.assertEqual(expected, plan(replace(board, units=(*units[:2], hidden))))

    def test_plan_assessment_uses_visible_units_and_stops_at_contact(self):
        board = replace(state(), fog=True, units=(
            PlanningUnit(0, 1, 0, 0), PlanningUnit(1, 1, 1, 1, hp=20),
            PlanningUnit(2, 4, 1, 254),
        ), visibility=tuple(int(i <= 1) for i in range(256)))
        shot = Assignment(AssignmentKind.RANGED, 0, 0, 1, 0, 0, 0, 0, 0, -1, 1)
        wait = replace(shot, kind=AssignmentKind.FINISH, command_target=-1)
        restart = replace(shot, kind=AssignmentKind.RESTART)
        planner = self.planner()
        def score(state, *plan):
            service = CallPlanningServices(planner, state, 0, 0)
            try:
                return service.assess_plan(1, plan)
            finally:
                service.expire()
        hit = score(board, shot)
        self.assertGreater(hit, score(board, wait))
        self.assertEqual(hit, score(replace(board, units=(
            board.units[0], replace(board.units[1], moves=0, attacked=1),
            replace(board.units[2], tile=2, hp=5),
        )), shot))
        self.assertEqual(score(board, restart, wait), score(board))

    def test_damage_roll_preserves_volley_until_kill_or_route_changes(self):
        board = replace(state(), units=(PlanningUnit(0, 1, 0, 0), PlanningUnit(1, 0, 1, 1, hp=70)))
        shot = Assignment(AssignmentKind.RANGED, 0, 0, 1, 0, 0, 0, 25, 0, -1, 1)
        planner = self.planner()

        def matches(hp, expected, *orders):
            actual = replace(board, units=(board.units[0], replace(board.units[1], hp=hp)))
            service = CallPlanningServices(planner, actual, 0, 0)
            try:
                return service.continuation_matches(orders, {1: expected})
            finally:
                service.expire()

        self.assertTrue(matches(70, 73, shot))
        self.assertFalse(matches(1, 73, shot))  # Earlier than the planned kill.
        self.assertFalse(matches(70, 1, replace(shot, killed_unit=1)))  # Missed kill.
        self.assertTrue(matches(2, 1, replace(shot, killed_unit=1)))
        blocked = replace(shot, kind=AssignmentKind.MOVE)
        self.assertFalse(matches(70, 73, blocked))

    def test_formation_response_fires_from_behind_wounded_warrior(self):
        board = PlanningState(
            5, 5, (PlanningTile(0, 0, 0, 0),) * 25,
            (PlanningUnit(0, 2, 0, 11, moves=240), PlanningUnit(1, 0, 0, 12, hp=35),
             PlanningUnit(2, 0, 1, 13, hp=85)),
            (1,) * 25, fog=False, turn_reset_mode="end_turn",
        )
        plan = self.planner().support(request(state=board, target=13, selected_units=(0, 1)),
                                      SupportMode.FORMATION_RESPONSE)
        first = plan.assignments[0]
        self.assertEqual((first.kind, first.unit, first.command_target), (AssignmentKind.RANGED, 0, 13))

    def test_ranged_support_moves_into_range_and_fires_next_turn(self):
        from test_combat import scenario, unit
        from test_maps import field

        battle = scenario(
            unit("archer", 0, 0, 1), unit("warrior", 0, 1, 1, moves=0, acted=True, attacked=True),
            unit("warrior", 1, 3, 1), terrain=field(7, 4),
        )
        battle["turn_reset_mode"] = "end_turn"
        planner = self.planner()
        with Battle(battle) as sim:
            def order():
                board = PlanningState.from_battle(sim, 0)
                req = SearchRequest(board, 0, board.turn, 10, (0,))
                return planner.support(req, SupportMode.FORMATION_RANGED_SUPPORT).assignments[0]

            first = order()
            self.assertEqual(first.kind, AssignmentKind.MOVE)
            sim.step(Action("move", first.unit, first.to_tile))
            sim.step(Action("end_turn"))
            sim.step(Action("end_turn"))
            shot = order()
            if shot.kind == AssignmentKind.MOVE:
                sim.step(Action("move", shot.unit, shot.to_tile))
                shot = order()
            self.assertEqual(shot.kind, AssignmentKind.RANGED)
            self.assertGreater(sim.step(Action("ranged", shot.unit, shot.command_target)).damage, 0)

    def test_invalid_requests_do_not_poison_later_calls(self):
        p = self.planner()
        for changes in (
            {"selected_units": (-1,)},
            {"selected_units": (2,)},
            {"selected_units": (1,)},
            {"selected_units": (0, 0)},
            {"selected_units": (0,) * 14},
            {"target": -1},
            {"target": 256},
            {"side": 2},
            {"expected_turn": -1},
            {"state": replace(state(), visibility=(1,) * 255)},
            {"state": replace(state(), visibility=(2,) * 256)},
            {"state": replace(state(), width=15)},
            {"state": replace(state(), units=(replace(state().units[0], id=1),))},
            {"state": replace(state(), units=(replace(state().units[0], hp=0),))},
            {"state": replace(state(), units=(replace(state().units[0], hp=101),))},
            {
                "state": replace(
                    state(),
                    units=(state().units[0], replace(state().units[1], tile=255)),
                )
            },
        ):
            with self.subTest(changes=changes):
                self.assertEqual(
                    p.search(request(**changes)).reason, SearchReason.INVALID_REQUEST
                )
        self.assertEqual(p.search(request()).reason, SearchReason.NO_PLAN)

    def test_empty_group_and_turn_change(self):
        p = self.planner()
        self.assertEqual(
            p.search(request(selected_units=())).reason, SearchReason.NO_PLAN
        )
        for r in (request(expected_turn=1), request(side=1, selected_units=(1,))):
            self.assertEqual(p.search(r).reason, SearchReason.TURN_CHANGED)

    def test_repeated_roots_refresh_units_and_changed_terrain(self):
        # A stale root can still return a plausible plan in a normal match.
        # Compare one reused planner with fresh planners as each input changes.
        root = replace(
            state(),
            units=(PlanningUnit(0, 0, 0, 17), PlanningUnit(1, 0, 1, 18)),
        )
        injured = replace(root, units=(root.units[0], replace(root.units[1], hp=1)))
        blocked = replace(
            root,
            tiles=(*root.tiles[:18], PlanningTile(0, 2, 0, 0), *root.tiles[19:]),
        )
        reused = self.planner()
        results = []
        map_variants = (
            replace(root, width=8, height=32),
            replace(root, row_parity=1),
            replace(root, wrap_x=True),
            *(replace(root, tiles=(*root.tiles[:17], tile, *root.tiles[18:]))
              for tile in (PlanningTile(1, 0, 0, 0), PlanningTile(0, 1, 0, 0),
                           PlanningTile(0, 0, 1, 0), PlanningTile(0, 0, 0, 63))),
        )
        for current in (root, injured, blocked, *map_variants, root):
            query = SearchRequest(current, 0, 0, 18, (0,))
            with Planner() as fresh:
                expected = fresh.search(query)
            actual = reused.search(query)
            self.assertEqual(actual, expected)
            results.append(actual)
        self.assertTrue(results[0].assignments)
        self.assertNotEqual(results[0].assignments, results[1].assignments)
        self.assertEqual(results[2].reason, SearchReason.INVALID_REQUEST)
        self.assertEqual(results[0], results[-1])

    def test_contact_memory_crosses_abi_and_rejects_invalid_history(self):
        p = self.planner()
        for memory in (ContactMemory(0, 0, (Contact(1, 0),)), ContactMemory()):
            self.assertEqual(
                p.search(request(contacts=memory)).reason, SearchReason.NO_PLAN
            )
        for memory in (
            ContactMemory(-1),
            ContactMemory(1),
            ContactMemory(0, 1),
            ContactMemory(0, -1, (Contact(1, 0),)),
            ContactMemory(0, 0, (Contact(0, 0),)),
            ContactMemory(0, 0, (Contact(-1, 0),)),
            ContactMemory(0, 0, (Contact(2, 0),)),
            ContactMemory(0, 0, (Contact(1, -1),)),
            ContactMemory(0, 0, (Contact(1, 1),)),
            ContactMemory(0, 0, (Contact(1, 0), Contact(1, 0))),
            ContactMemory(0, 0, (Contact(1, 0),) * 513),
        ):
            with self.subTest(memory=memory):
                self.assertEqual(
                    p.search(request(contacts=memory)).reason,
                    SearchReason.INVALID_REQUEST,
                )
        dead_enemy = replace(state().units[1], hp=0)
        self.assertEqual(
            p.search(
                request(
                    state=replace(state(), units=(state().units[0], dead_enemy)),
                    contacts=ContactMemory(0, 0, (Contact(1, 0),)),
                )
            ).reason,
            SearchReason.NO_PLAN,
        )

    def test_thirteen_selected_does_not_limit_army_or_enemy_count(self):
        units = tuple(PlanningUnit(i, 0, 0 if i < 20 else 1, i) for i in range(256))
        p = self.planner(position_capacity=1)
        self.assertEqual(
            p.search(
                request(
                    state=replace(state(), units=units), selected_units=tuple(range(13))
                )
            ).reason,
            SearchReason.BUDGET_EXHAUSTED,
        )

    def test_config_defaults_match_native_and_invalid_budgets_fail(self):
        p = self.planner()
        native = p._lib.cai_default_config()
        self.assertEqual(
            [getattr(native, name) for name, _ in _Config._fields_],
            [6000, 2560, 5, 5, 2, 1, 0, 1, 0],
        )
        for changes in (
            {"position_capacity": 0},
            {"position_capacity": 1_000_001},
            {"max_completed": 0},
            {"max_completed": 4001},
            {"max_branches": 1},
            {"max_branches": 10},
            {"choices_per_unit": 1},
            {"choices_per_unit": 10},
            {"privileged_cp_queries": False},
            {"aggression": 99},
            {"risk_budget_base": -1},
            {"risk_budget_base": 14},
            {"risk_budget_per_kill": -1},
            {"risk_budget_per_kill": 14},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaises((ValueError, TypeError)),
            ):
                Planner(replace(SearchConfig(), **changes))

    def test_i32_overflow_and_bool_cannot_silently_become_an_id(self):
        p = self.planner()
        for ids in ((2**32,), (True,), (-(2**31) - 1,)):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                p.search(request(selected_units=ids))

    def test_independent_contexts_close_and_input_ownership(self):
        first, second = self.planner(aggression=Aggression.HIGH), self.planner()
        r = request()
        expected = second.search(r)
        first.search(request(target=-1))
        first.close()
        first.close()
        with self.assertRaises(RuntimeError):
            first.search(r)
        self.assertEqual(second.search(r), expected)
        self.assertEqual(r, request())
        with Planner() as temporary:
            self.assertEqual(temporary.search(r), expected)
        with self.assertRaises(RuntimeError):
            temporary.__enter__()

    def test_c_api_bad_pointer_resets_result(self):
        p = self.planner()
        result = _Result(0, 37)
        status = p._lib.cai_search(p._handle, None, None, 0, C.byref(result))
        self.assertEqual(status, 1)
        self.assertEqual(result.assignment_count, 0)
        self.assertEqual(result.reason, 4)
        p._lib.cai_free(None)

    def test_c_api_buffer_retry_is_deterministic_and_never_partial(self):
        p = self.planner(position_capacity=100, max_completed=10)
        tiles = (_Tile * 35)(*(_Tile(0, 0, 0, 0) for _ in range(35)))
        units = (_Unit * 2)(
            _Unit(0, 0, 0, 16, 100, 120, 0, 0, 0, 0),
            _Unit(1, 0, 1, 17, 1, 120, 0, 0, 0, 0),
        )
        visibility = (C.c_int32 * 35)(*([1] * 35))
        selected = (C.c_int32 * 1)(0)
        state = _State(7, 5, 0, 0, tiles, 35, units, 2, visibility, 35, 0, 0, 0)
        request = _Request(C.pointer(state), 0, 0, 17, selected, 1, _Contacts())
        request.contacts.side = -1
        result = _Result()
        call = p._lib.cai_search
        self.assertEqual(call(p._handle, C.byref(request), None, 0, C.byref(result)), 3)
        required = result.assignment_count
        self.assertGreater(required, 1)
        expected_stats = bytes(result.stats)
        buffer = (_Assignment * required)()
        buffer[0].unit = 123456
        self.assertEqual(call(p._handle, C.byref(request), buffer, 1, C.byref(result)), 3)
        self.assertEqual(result.assignment_count, required)
        self.assertEqual(buffer[0].unit, 123456)
        self.assertEqual(call(p._handle, C.byref(request), buffer, required, C.byref(result)), 0)
        self.assertEqual(bytes(result.stats), expected_stats)
        self.assertTrue(any(a.killed_unit == 1 for a in buffer))

    def test_accumulated_visibility_valid_but_missing_current_source_invalid(self):
        p = self.planner()
        historical = replace(state(), fog=True)
        self.assertNotEqual(p.search(request(state=historical)).reason, SearchReason.INVALID_REQUEST)
        missing = replace(historical, visibility=(0,) * len(historical.visibility))
        self.assertEqual(p.search(request(state=missing)).reason, SearchReason.INVALID_REQUEST)

    def test_later_turn_future_attack_keeps_hypothetical_contact_memory(self):
        from civ5sim.combat_ai import AssignmentKind

        s = PlanningState(
            7, 5, (PlanningTile(0, 0, 0, 0),) * 35,
            (PlanningUnit(0, 4, 0, 16, moves=240),
             PlanningUnit(1, 0, 1, 17, hp=1), PlanningUnit(2, 3, 1, 18)),
            (1,) * 35, turn=2, fog=False,
        )
        p = self.planner(position_capacity=1000, max_completed=80)
        for memory in (ContactMemory(), ContactMemory(0, 0, (Contact(1, 0),))):
            r = p.search(SearchRequest(s, 0, 2, 17, (0,), memory))
            self.assertIn(r.reason, (SearchReason.COMPLETED, SearchReason.BUDGET_EXHAUSTED))
            self.assertTrue(any(a.kind == AssignmentKind.MELEE for a in r.assignments))

    def test_unavailable_selected_units_do_not_veto_active_units(self):
        from civ5sim.combat_ai import AssignmentKind

        s = PlanningState(
            7, 5, (PlanningTile(0, 0, 0, 0),) * 35,
            (PlanningUnit(0, 1, 0, 16, hp=1, moves=0, attacked=1, acted=1),
             PlanningUnit(1, 1, 0, 9), PlanningUnit(2, 0, 1, 17)),
            (1,) * 35, fog=False,
        )
        p = self.planner(position_capacity=1000, max_completed=80, risk_budget_per_kill=0)
        expected = p.search(SearchRequest(s, 0, 0, 17, (1,)))
        self.assertTrue(expected.assignments)
        for passive in (s.units[0], replace(s.units[0], moves=120, waiting=1)):
            current = replace(s, units=(passive, *s.units[1:]))
            plan = p.search(SearchRequest(current, 0, 0, 17, (0, 1)))
            self.assertTrue(any(a.unit == 1 and a.kind in (
                AssignmentKind.MOVE, AssignmentKind.MELEE, AssignmentKind.RANGED,
            ) for a in plan.assignments))
            self.assertFalse(any(a.unit == 0 and a.kind not in (
                AssignmentKind.INITIAL, AssignmentKind.BLOCKED,
            ) for a in plan.assignments))

    @unittest.skipUnless(
        (N.ROOT / "build/combat.dll").exists()
        or (N.ROOT / "build/libcombat.so").exists(),
        "Build tools/build_combat.py first",
    )
    def test_detached_privileged_input_does_not_change_battle_or_rng(self):
        from test_combat import scenario, unit
        from test_maps import field

        with Battle(
            scenario(
                unit(x=0, y=0),
                unit(side=1, x=15, y=15),
                fog=True,
                random_damage=True,
                terrain=field(16, 16),
            )
        ) as battle:
            before = battle.snapshot()
            copied = PlanningState.from_battle(battle, 0)
            self.assertEqual(len(battle.observe(0)["units"]), 1)
            self.assertEqual(len(copied.units), 2)
            self.assertFalse(hasattr(copied, "rng"))
            p = self.planner()
            result = p.search(SearchRequest(copied, 0, copied.turn, 255, (0,)))
            # No destination in this turn's reach belongs to the distant CP
            # tactical area. This is an approach task, not a tactical plan.
            self.assertEqual(result.reason, SearchReason.NO_PLAN)
            self.assertEqual(battle.snapshot(), before)
        self.assertEqual(
            p.search(SearchRequest(copied, 0, 0, 255, (0,))).reason,
            result.reason,
        )


if __name__ == "__main__":
    unittest.main()

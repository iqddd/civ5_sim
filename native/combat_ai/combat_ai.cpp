#include "combat_ai.h"
#include "model.h"
#include "planner.h"
#include "profile.h"

#include <array>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

// No game objects, battle handles, global scratch buffers or RNG live here.
struct CaiContext {
  CaiConfig config;
  combat_ai::SearchWorkspace workspace;
  explicit CaiContext(const CaiConfig& input) : config(input) {}
};

namespace {
bool bit(int32_t value) { return value == 0 || value == 1; }
bool valid_config(const CaiConfig& c) {
  return c.position_capacity >= 1 && c.position_capacity <= 1000000 &&
         c.max_completed >= 1 && c.max_completed <= 4000 &&
         c.max_branches >= 2 && c.max_branches <= 9 &&
         c.choices_per_unit >= 2 && c.choices_per_unit <= 9 &&
         c.aggression >= CAI_NONE && c.aggression <= CAI_BRAVEHEART &&
         c.privileged_cp_queries == 1 &&
         c.risk_budget_base >= 0 && c.risk_budget_base <= 13 &&
         c.risk_budget_per_kill >= 0 && c.risk_budget_per_kill <= 13 &&
         c.battle_objective >= CAI_CP_OBJECTIVE && c.battle_objective <= CAI_GROUP_ENGAGEMENT;
}
bool valid_request(const CaiSearchRequest& r, int32_t max_selected = CAI_MAX_SELECTED) {
  CAI_PROFILE_SCOPE(ValidateRequest);
  if (!r.state || r.side < 0 || r.side > 1 || r.expected_turn < 0 ||
      r.selected_count < 0 || r.selected_count > max_selected ||
      (r.selected_count && !r.selected_units) ||
      r.aggression_override < 0 || r.aggression_override > CAI_BRAVEHEART + 1) return false;
  const auto& s = *r.state;
  if (s.width < 1 || s.width > 128 || s.height < 1 || s.height > 128 ||
      s.tile_count != s.width * s.height || s.tile_count > 4096 ||
      !s.tiles || !bit(s.row_parity) || !bit(s.wrap_x) || !bit(s.fog) ||
      s.active_side < 0 || s.active_side > 1 || s.turn < 0 ||
      s.unit_count < 0 || s.unit_count > 512 || (s.unit_count && !s.units) ||
      !s.visibility || s.visibility_count != s.tile_count ||
      r.target < 0 || r.target >= s.tile_count ||
      r.contacts.turn < 0 || r.contacts.turn > s.turn ||
      (r.contacts.side != r.side && !(r.contacts.side == -1 &&
       r.contacts.turn == 0 && r.contacts.known_enemy_count == 0)) ||
      r.contacts.known_enemy_count < 0 || r.contacts.known_enemy_count > s.unit_count ||
      (r.contacts.known_enemy_count && !r.contacts.known_enemies)) return false;
  for (int32_t i = 0; i < s.tile_count; ++i) {
    const auto& t = s.tiles[i];
    if (t.terrain < 0 || t.terrain > 6 || t.elevation < 0 || t.elevation > 3 ||
        t.feature < 0 || t.feature > 8 || t.rivers < 0 || t.rivers > 63 ||
        !bit(s.visibility[i])) return false;
  }
  std::vector<int32_t> occupied(s.tile_count, -1);
  constexpr std::array<int32_t, 5> max_moves = {120, 120, 240, 120, 240};
  for (int32_t i = 0; i < s.unit_count; ++i) {
    const auto& u = s.units[i];
    // IDs are exactly the simulator's stable roster indices, never remapped.
    if (u.id != i || u.type < 0 || u.type > 4 || u.side < 0 || u.side > 1 ||
        u.tile < 0 || u.tile >= s.tile_count || u.hp < 0 || u.hp > 100 ||
        u.moves < 0 || u.moves > max_moves[u.type] || !bit(u.attacked) ||
        !bit(u.acted) || !bit(u.fortified) || !bit(u.waiting) ||
        (u.fortified && (u.type == 2 || u.type == 4)) || u.damage_taken_last_turn < 0)
      return false;
    const auto& t = s.tiles[u.tile];
    if (t.elevation >= 2 || t.feature == 5) return false;
    if (u.hp > 0) {
      if (occupied[u.tile] != -1) return false;
      occupied[u.tile] = u.id;
    }
  }
  std::array<bool, 512> selected{};
  for (int32_t i = 0; i < r.selected_count; ++i) {
    int32_t id = r.selected_units[i];
    if (id < 0 || id >= s.unit_count || selected[id] ||
        s.units[id].side != r.side || s.units[id].hp <= 0) return false;
    selected[id] = true;
  }
  std::array<bool, 512> known{};
  int previous_side = s.active_side ^ ((s.turn - r.contacts.turn) & 1);
  int observed_turn = combat_ai::own_turn(r.contacts.turn,previous_side,r.side);
  for (int32_t i = 0; i < r.contacts.known_enemy_count; ++i) {
    const auto& contact = r.contacts.known_enemies[i];
    int32_t id = contact.id;
    if (id < 0 || id >= s.unit_count || known[id] || s.units[id].side == r.side)
      return false;
    if (contact.last_seen_own_turn < 0 || contact.last_seen_own_turn > observed_turn)
      return false;
    // Dead contacts are allowed in historical memory; CP-03 adds no threat.
    known[id] = true;
  }
  return true;
}
}  // namespace

int32_t cai_trace_enable(CaiContext* context, int32_t enabled, int32_t max_bytes) {
  if (!context || !bit(enabled) || max_bytes < 0) return CAI_BAD_ARGUMENT;
  auto& trace = context->workspace.trace;
  trace.enabled = enabled != 0;
  trace.limit = size_t(max_bytes);
  trace.reset();
  return CAI_OK;
}
const char* cai_trace_data(const CaiContext* context) {
  return context ? context->workspace.trace.data.c_str() : nullptr;
}
int32_t cai_trace_status(const CaiContext* context) {
  return context ? int32_t(context->workspace.trace.truncated) : -1;
}
int32_t cai_abi(void) { return CAI_ABI; }
const char* cai_version(void) { return "civ5sim.combat_ai/0.9.8 CP-07"; }
CaiConfig cai_default_config(void) { return {6000, 2560, 5, 5, CAI_MEDIUM, 1, 0, 1, 0}; }
CaiContext* cai_new(const CaiConfig* config) {
  if (!config || !valid_config(*config)) return nullptr;
  try { return new CaiContext(*config); } catch (...) { return nullptr; }
}
void cai_free(CaiContext* context) { delete context; }
static int32_t run_plan(CaiContext* context, const CaiSearchRequest* request, int mode,
                   CaiAssignment* assignments, int32_t capacity,
                   CaiSearchResult* result, const CaiContactEstimate* estimates = nullptr,
                   int estimate_count = 0) {
  if (context) context->workspace.trace.reset();
  if (result) *result = {CAI_INVALID_REQUEST, 0, {0, 0, 0, 0, 0}};
  if (context) context->workspace.diagnostics = {};
  if (!context || !request || !result || capacity < 0 ||
      (capacity && !assignments)) return CAI_BAD_ARGUMENT;
  try {
    if (!valid_request(*request) || mode < -1 || mode > CAI_SCREEN) return CAI_OK;
    if (request->expected_turn != request->state->turn ||
        request->side != request->state->active_side) {
      result->reason = CAI_TURN_CHANGED;
    } else if (request->selected_count == 0) {
      result->reason = CAI_NO_PLAN;
    } else {
      auto config = context->config;
      if (request->aggression_override) config.aggression = request->aggression_override - 1;
      auto* trace = context->workspace.trace.enabled ? &context->workspace.trace : nullptr;
      auto* map_cache = &context->workspace.map_cache;
      auto plan = mode < 0 && config.battle_objective == CAI_GROUP_ENGAGEMENT
                 ? combat_ai::group_engagement(*request, *map_cache, config, estimates, estimate_count)
                 : (mode < 0 || mode == CAI_SCREEN) ? combat_ai::find_assignments(context->workspace, config, *request, mode == CAI_SCREEN)
                 : mode >= CAI_FORMATION ? combat_ai::formation_plan(*request, *map_cache, static_cast<CaiSupportMode>(mode))
                 : mode == CAI_RECOVERY ? combat_ai::recovery_assignments(*request,context->workspace.diagnostics,trace,map_cache)
                 : combat_ai::support_assignments(*request, mode, trace, map_cache);
      *result = plan.result;
      if (capacity < result->assignment_count) return CAI_BUFFER_TOO_SMALL;
      std::copy(plan.assignments.begin(), plan.assignments.end(), assignments);
    }
    return CAI_OK;
  } catch (const std::invalid_argument&) {
    *result = {CAI_INVALID_REQUEST, 0, {0, 0, 0, 0, 0}};
    return CAI_OK;
  } catch (...) { return CAI_INTERNAL_ERROR; }
}
int32_t cai_group_engagement(CaiContext* context, const CaiSearchRequest* request,
    const CaiContactEstimate* estimates, int32_t count,
    CaiAssignment* assignments, int32_t capacity, CaiSearchResult* result) {
  if (!context || context->config.battle_objective != CAI_GROUP_ENGAGEMENT ||
      count < 0 || count > 512 || (count && !estimates)) return CAI_BAD_ARGUMENT;
  return run_plan(context, request, -1, assignments, capacity, result, estimates, count);
}
int32_t cai_search(CaiContext* context, const CaiSearchRequest* request,
                   CaiAssignment* assignments, int32_t capacity, CaiSearchResult* result) {
  CAI_PROFILE_SCOPE(SearchCall);
  return run_plan(context, request, -1, assignments, capacity, result);
}
int32_t cai_support(CaiContext* context, const CaiSearchRequest* request, int32_t mode,
                    CaiAssignment* assignments, int32_t capacity, CaiSearchResult* result) {
  CAI_PROFILE_SCOPE(SupportCall);
  if (mode < CAI_HEAL_BEFORE || mode > CAI_SCREEN) {
    if (context) context->workspace.diagnostics = {};
    if (result) *result = {CAI_INVALID_REQUEST, 0, {0,0,0,0,0}};
    return CAI_BAD_ARGUMENT;
  }
  return run_plan(context, request, mode, assignments, capacity, result);
}
int32_t cai_search_diagnostics(const CaiContext* context, CaiSearchDiagnostics* diagnostics) {
  if (!context || !diagnostics) return CAI_BAD_ARGUMENT;
  *diagnostics = context->workspace.diagnostics;
  return CAI_OK;
}
int32_t cai_attack_candidates(const CaiContext* context, const CaiSearchRequest* request,
                              int32_t* units, int32_t capacity, int32_t* count) {
  CAI_PROFILE_SCOPE(CandidatesCall);
  if (context) const_cast<CaiContext*>(context)->workspace.trace.reset();
  if (count) *count = 0;
  if (!context || !request || !count || capacity < 0 || (capacity && !units))
    return CAI_BAD_ARGUMENT;
  try {
    if (!valid_request(*request,512) || request->expected_turn != request->state->turn ||
        request->side != request->state->active_side) return CAI_BAD_ARGUMENT;
    auto& workspace = const_cast<CaiContext*>(context)->workspace;
    auto selected = combat_ai::attack_candidates(*request,
        workspace.trace.enabled ? &workspace.trace : nullptr, &workspace.map_cache);
    *count = int32_t(selected.size());
    if (capacity < *count) return CAI_BUFFER_TOO_SMALL;
    std::copy(selected.begin(),selected.end(),units);
    return CAI_OK;
  } catch (const std::invalid_argument&) { return CAI_BAD_ARGUMENT; }
  catch (...) { return CAI_INTERNAL_ERROR; }
}

int32_t cai_assess_plan(CaiContext* context, const CaiBattleState* board, int32_t target,
                        const CaiAssignment* plan, int32_t count, double* score) {
  if (!context || !board || !score || count < 0 || (count && !plan)) return CAI_BAD_ARGUMENT;
  CaiSearchRequest request{board, board->active_side, board->turn, target, nullptr, 0,
                           {0, -1, nullptr, 0}, 0};
  try {
    if (!valid_request(request)) return CAI_BAD_ARGUMENT;
    *score = combat_ai::assess_plan(request, context->workspace.map_cache, plan, count);
    return CAI_OK;
  } catch (...) { return CAI_INTERNAL_ERROR; }
}
int32_t cai_continuation_matches(CaiContext* context, const CaiBattleState* board,
                                 const CaiAssignment* orders, int32_t count,
                                 const int32_t* expected_hp, int32_t hp_count, int32_t* matches) {
  if (!context || !board || !matches || !expected_hp || hp_count != board->unit_count ||
      count < 0 || (count && !orders)) return CAI_BAD_ARGUMENT;
  CaiSearchRequest request{board, board->active_side, board->turn, 0, nullptr, 0,
                           {0, -1, nullptr, 0}, 0};
  try {
    if (!valid_request(request)) return CAI_BAD_ARGUMENT;
    *matches = combat_ai::continuation_matches(request, context->workspace.map_cache, orders,
                                               count, expected_hp);
    return CAI_OK;
  } catch (...) { return CAI_INTERNAL_ERROR; }
}

#ifdef CAI_PROFILE
extern "C" {
CAI_API int32_t cai_profile_count() { return combat_ai::ProfileCount; }
CAI_API const char* cai_profile_name(int32_t i) { return combat_ai::profile_names[i]; }
CAI_API uint64_t cai_profile_ns(int32_t i) { return combat_ai::profile_ns[i]; }
CAI_API uint64_t cai_profile_calls(int32_t i) { return combat_ai::profile_calls[i]; }
CAI_API void cai_profile_reset() {
  std::fill_n(combat_ai::profile_ns, combat_ai::ProfileCount, uint64_t(0));
  std::fill_n(combat_ai::profile_calls, combat_ai::ProfileCount, uint64_t(0));
}
}
#endif

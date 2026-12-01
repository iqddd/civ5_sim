// Group deployment and exchange search for the CPv2 coordinator.
#include "../combat_state.h"
#include "planner.h"
#include <cmath>

namespace combat_ai {
namespace {
using namespace combat_rules;

// A reachable firing origin for each enemy and threatened destination.
// Hypothesize a fresh enemy turn, using only the visible roster.
using Threats = std::vector<std::vector<std::pair<int, int>>>;
Threats threat_map(State &state) {
  Threats threats(state.occupied.size());
  for (int id = 0; id < int(state.units.size()); ++id) {
    const Unit &u = state.units[id];
    if (!u.hp || u.side == state.side)
      continue;
    std::vector<int> left, prev;
    state.paths(id, left, prev);
    std::vector<int> origin(left.size(), -1);
    for (int t = 0; t < int(left.size()); ++t) {
      if (left[t] <= 0 || (t != u.tile && state.occupied[t] >= 0))
        continue;
      auto mark = [&](int dest) {
        if (dest >= 0 && (origin[dest] < 0 || t == u.tile))
          origin[dest] = t;
      };
      if (ranged[u.type])
        for (int dest : state.g->targets[t])
          mark(dest);
      else
        for (int dest : state.g->neighbors[t])
          mark(dest);
    }
    for (int t = 0; t < int(left.size()); ++t)
      if (origin[t] >= 0)
        threats[t].emplace_back(id, origin[t]);
  }
  return threats;
}

double danger(State &s, const Threats &threats, int id, int tile,
              int killed = -1) {
  Unit &u = s.units[id];
  int old = u.tile;
  u.tile = tile;
  double total = 0, worst = 0;
  for (auto [enemy, origin] : threats[tile]) {
    if (enemy == killed)
      continue;
    Unit &e = s.units[enemy];
    int home = e.tile;
    e.tile = origin;
    auto hit = s.combat(enemy, id, ranged[e.type] != 0, true);
    e.tile = home;
    double loss = hit.damage - 0.35 * hit.retaliation;
    total += loss;
    worst = std::max(worst, loss);
  }
  u.tile = old;
  double incoming = .55 * total + .45 * worst;
  return .64 * std::min(incoming, double(u.hp)) +
         .85 * std::clamp(incoming - u.hp + 20, 0., 60.);
}

double position(const State &s, int id, int tile, int target) {
  const Unit &u = s.units[id];
  double score = 0;
  int allies = 0, nearest = 100;
  for (int i = 0; i < int(s.units.size()); ++i) {
    const Unit &v = s.units[i];
    if (i == id || !v.hp)
      continue;
    int d = s.g->distance(tile, v.tile);
    if (v.side == u.side) {
      allies += d <= 2;
      score -= .6 * std::min(10, d);
    } else
      nearest = std::min(nearest, d);
  }
  score += 2 * std::min(4, allies);
  if (u.type != 2 && u.type != 4)
    score += .23 * s.g->defense(tile);
  if (ranged[u.type])
    score += .45 * std::min(18, int(s.g->targets[tile].size()));
  score -= 1.2 * s.g->distance(tile, target);
  if (nearest < 100)
    score -= 2 * std::max(0, nearest - 2);
  return score;
}

struct Choice {
  double score = 0;
  Action action{END_TURN, -1, -1};
  void offer(double value, Action candidate) {
    if (value > score) {
      score = value;
      action = candidate;
    }
  }
};

Choice search(State &s, const CaiSearchRequest &r) {
  auto threats = threat_map(s);
  Choice best;
  for (int slot = 0; slot < r.selected_count; ++slot) {
    int id = r.selected_units[slot];
    Unit &u = s.units[id];
    if (!u.hp || !u.moves || u.waiting)
      continue;
    int home = u.tile;
    double base =
        position(s, id, home, r.target) - danger(s, threats, id, home);
    std::vector<int> left, prev;
    s.paths(id, left, prev);
    for (int t = 0; t < int(left.size()); ++t) {
      if (left[t] < 0 || (t != home && s.occupied[t] >= 0))
        continue;
      double terrain = position(s, id, t, r.target);
      double exposure = danger(s, threats, id, t);
      double delta = terrain - exposure - base;
      double rest_cost =
          u.acted ? 0 : std::min(10, 100 - u.hp) * 1.2 + (u.fortified ? 4 : 0);
      Action move{MOVE, id, t};
      if (t != home)
        best.offer(delta - rest_cost - 2., move);
      if (!left[t] || u.attacked)
        continue;
      bool shot = ranged[u.type] != 0;
      auto attack = [&](int dest) {
        if (dest < 0)
          return;
        int victim = s.occupied[dest];
        if (victim < 0 || s.units[victim].side == u.side)
          return;
        u.tile = t;
        auto hit = s.combat(id, victim, shot, true);
        u.tile = home;
        const Unit &v = s.units[victim];
        bool kill = hit.damage >= v.hp;
        int final = kill && !shot ? dest : t;
        double incoming =
            kill ? danger(s, threats, id, final, victim) : exposure;
        double focus = (100 - v.hp) * .18;
        double value = hit.damage * (shot ? 1.24 : 1.) -
                       hit.retaliation * 1.04 + focus + (kill ? 84 : 0) -
                       (hit.retaliation >= u.hp ? 90 : 0) +
                       .65 * (terrain - base - incoming) - rest_cost * .55 +
                       (dest == r.target ? 3 : 0) - (t != home ? 1 : 0);
        best.offer(value,
                   t == home ? Action{shot ? RANGED : MELEE, id, dest} : move);
      };
      if (shot)
        for (int dest : s.g->targets[t])
          attack(dest);
      else
        for (int dest : s.g->neighbors[t])
          attack(dest);
    }
  }
  return best;
}
struct Order {
  Action first;
  Action strike;
  double score;
};

// Enumerate both direct strikes and reachable firing positions. A move and its
// intended strike form one alternative even though the real executor checks
// the observation again between the commands.
std::vector<Order> orders(State &s, int objective, bool advance,
                          const std::vector<char> *eligible = nullptr) {
  std::vector<Order> choices;
  const Action none{END_TURN, -1, -1};
  for (int id = 0; id < int(s.units.size()); ++id) {
    Unit &u = s.units[id];
    if (!u.hp || u.side != s.side || !u.moves || u.waiting ||
        (eligible && !(*eligible)[id]))
      continue;
    int home = u.tile;
    auto distance_to_enemy = [&](int tile) {
      int d = 1000;
      for (const auto &v : s.units)
        if (v.hp && v.side != s.side)
          d = std::min(d, s.g->distance(tile, v.tile));
      return d;
    };
    int old_dist = distance_to_enemy(home);
    std::vector<int> left, prev;
    s.paths(id, left, prev);
    for (int t = 0; t < int(left.size()); ++t) {
      if (left[t] < 0 || (t != home && s.occupied[t] >= 0))
        continue;
      const Action move{MOVE, id, t};
      bool shot = ranged[u.type] != 0;
      if (!u.attacked && left[t] > 0) {
        auto offer = [&](int dest) {
          if (dest < 0)
            return;
          int victim = s.occupied[dest];
          if (victim < 0 || s.units[victim].side == s.side)
            return;
          u.tile = t;
          auto hit = s.combat(id, victim, shot, true);
          u.tile = home;
          const auto &v = s.units[victim];
          double value = hit.damage - 0.72 * hit.retaliation +
                         .32 * (100 - v.hp) + (v.hp <= hit.damage ? 82 : 0) -
                         (u.hp <= hit.retaliation ? 72 : 0) + (shot ? 8 : 0) +
                         (dest == objective ? 7 : 0) + .08 * s.g->defense(t) -
                         (t == home ? 0 : 1.5);
          Action attack{shot ? RANGED : MELEE, id, dest};
          if (value > 0)
            choices.push_back(
                {t == home ? attack : move, t == home ? none : attack, value});
        };
        if (shot)
          for (int dest : s.g->targets[t])
            offer(dest);
        else
          for (int dest : s.g->neighbors[t])
            offer(dest);
      }
      if (t == home || !advance || u.hp < 55)
        continue;
      int d = distance_to_enemy(t);
      if (d >= old_dist || old_dist <= 1)
        continue;
      double value = 2. * (old_dist - d) + .1 * s.g->defense(t) -
                     (shot && d == 1 ? 10 : 0);
      choices.push_back({move, none, value});
    }
  }
  return choices;
}

void execute(State &s, const Order &order) {
  s.step(order.first);
  if (order.strike.kind != END_TURN && s.validate(order.strike) == OK)
    s.step(order.strike);
}
void play_turn(State &s, int target, bool advance) {
  for (int n = 0; n < int(s.units.size()) * 4; ++n) {
    auto choices = orders(s, target, advance);
    if (choices.empty())
      break;
    auto best = std::max_element(
        choices.begin(), choices.end(),
        [](const Order &a, const Order &b) { return a.score < b.score; });
    execute(s, *best);
  }
  s.step({END_TURN, -1, -1});
}
double material(const State &s, int side) {
  double score = 0;
  for (const Unit &u : s.units)
    if (u.hp) {
      const double weight =
          1. + .045 * (std::max(strength[u.type], ranged[u.type]) - 8);
      score += (u.side == side ? 1 : -1) * weight *
               (60. + u.hp + .05 * s.g->defense(u.tile));
    }
  return score;
}
// The input is at the start of the enemy turn. Score the same public replies
// for a coordinated attack, a single action followed by a stop, or a full pass.
double exchange_value(State &s, int side, int target) {
  double immediate = material(s, side);
  play_turn(s, -1, true);
  double reply = material(s, side);
  play_turn(s, target, true);
  double followup = material(s, side);
  play_turn(s, -1, false);
  return .12 * immediate + .33 * reply + .16 * followup + .55 * material(s, side);
}

Choice respond_to_pass(State &root, int target, const std::vector<char> &eligible,
                       Choice hold) {
  const Action end{END_TURN, -1, -1};
  State enemy_turn = root;
  enemy_turn.step(end);
  bool under_threat = !orders(enemy_turn, -1, false).empty();
  for (auto action : root.actions()) {
    if (action.kind != MOVE && action.kind != RANGED && action.kind != MELEE)
      continue;
    if (!eligible[action.unit] || (!under_threat && action.kind != RANGED))
      continue;
    // Include lateral moves and retreats. Other units may choose to hold
    // instead of being forced into the greedy attacks of play_turn().
    State branch = root;
    branch.step(action);
    branch.step(end);
    hold.offer(exchange_value(branch, root.side, target), action);
  }
  return hold;
}

// Measure the best shot on the next activation if visible enemies hold their
// ground. A shot from the staging tile leaves more movement options open.
double next_shot(State next, int id, int target) {
  const Action end{END_TURN, -1, -1};
  next.step(end);
  next.step(end);
  std::vector<char> shooter(next.units.size());
  shooter[id] = 1;
  double best = 0;
  for (const Order &order : orders(next, target, false, &shooter))
    best = std::max(best, order.score + (order.first.kind == RANGED ? 4. : 0.));
  return best;
}

bool covers_enemy(const State &s, int tile) {
  for (int target : s.g->targets[tile]) {
    int victim = s.occupied[target];
    if (victim >= 0 && s.units[victim].side != s.side)
      return true;
  }
  return false;
}

// A multi-source search from free firing positions. Allies can be crossed.
std::vector<int> firing_distance(const State &s) {
  const int unreachable = int(s.occupied.size());
  std::vector<int> distance(s.occupied.size(), unreachable);
  std::queue<int> queue;
  for (int tile = 0; tile < unreachable; ++tile) {
    if (!s.g->passable(tile) || s.occupied[tile] >= 0 || !covers_enemy(s, tile))
      continue;
    distance[tile] = 0;
    queue.push(tile);
  }
  while (!queue.empty()) {
    int tile = queue.front();
    queue.pop();
    for (int next : s.g->neighbors[tile]) {
      if (next < 0 || !s.g->passable(next) || distance[next] != unreachable)
        continue;
      int occupant = s.occupied[next];
      if (occupant >= 0 && s.units[occupant].side != s.side)
        continue;
      distance[next] = distance[tile] + 1;
      queue.push(next);
    }
  }
  return distance;
}

Choice deploy_ranged_support(State &root, int target, const std::vector<char> &eligible,
                             Choice hold) {
  const Action end{END_TURN, -1, -1};
  std::vector<int> distance;
  for (int id = 0; id < int(root.units.size()); ++id) {
    const Unit &u = root.units[id];
    if (!eligible[id] || !u.hp || !u.moves || u.waiting || u.attacked ||
        !ranged[u.type] || covers_enemy(root, u.tile))
      continue;
    bool engaged = std::any_of(root.units.begin(), root.units.end(), [&](const Unit &ally) {
      return &ally != &u && ally.hp && ally.side == root.side &&
             (ally.attacked || ally.damage_taken_last_turn > 0);
    });
    if (!engaged)
      continue;
    const double home = next_shot(root, id, target);
    if (home == 0 && distance.empty())
      distance = firing_distance(root);
    std::vector<int> left, prev;
    root.paths(id, left, prev);
    for (int tile = 0; tile < int(left.size()); ++tile) {
      if (left[tile] < 0 || root.occupied[tile] >= 0)
        continue;
      const Action move{MOVE, id, tile};
      State branch = root;
      branch.step(move);
      double gain = next_shot(branch, id, target) - home;
      if (home == 0)
        gain += 12. * (distance[u.tile] - distance[tile]);
      if (gain <= 0)
        continue;
      branch.step(end);
      // Credit a speculative firing opportunity up to roughly one hit.
      hold.offer(exchange_value(branch, root.side, target) + std::min(gain, 30.), move);
    }
  }
  return hold;
}

Choice exchange_search(State &root, const CaiSearchRequest &request,
                       Choice formation, CaiSupportMode mode) {
  std::vector<char> eligible(root.units.size());
  for (int i = 0; i < request.selected_count; ++i)
    eligible[request.selected_units[i]] = 1;
  auto options = orders(root, request.target, true, &eligible);
  int enemy_count = 0;
  for (auto &u : root.units)
    if (u.hp && u.side != root.side)
      ++enemy_count;
  if (!enemy_count)
    return formation;
  std::stable_sort(
      options.begin(), options.end(),
      [](const Order &a, const Order &b) { return a.score > b.score; });
  std::vector<Order> starts;
  int attack_count = 0, move_count = 0;
  const Action none{END_TURN, -1, -1};
  for (const auto &order : options) {
    const auto strike =
        order.strike.kind == END_TURN ? order.first : order.strike;
    bool attack = strike.kind != MOVE;
    if (attack ? attack_count >= 7 : move_count >= 5)
      continue;
    bool duplicate = false;
    for (const auto &other : starts) {
      auto hit = other.strike.kind == END_TURN ? other.first : other.strike;
      if (hit.unit == strike.unit &&
          (attack ? hit.target == strike.target : hit.kind == MOVE))
        duplicate = true;
    }
    if (!duplicate) {
      starts.push_back(order);
      if (attack)
        ++attack_count;
      else
        ++move_count;
    }
  }
  starts.push_back({formation.action, none, 0});
  if (formation.action.kind != END_TURN)
    starts.push_back({none, none, 0});
  Choice best;
  best.score = -1e20;
  for (const auto &order : starts) {
    State s = root;
    if (order.first.kind != END_TURN) {
      execute(s, order);
      play_turn(s, request.target, false);
    } else
      s.step(order.first);
    const bool is_formation = order.first.kind == formation.action.kind &&
                              order.first.unit == formation.action.unit &&
                              order.first.target == formation.action.target;
    best.offer(exchange_value(s, root.side, request.target) +
                   .09 * order.score + (is_formation ? 5. : 0.),
               order.first);
  }
  if (mode >= CAI_FORMATION_RESPONSE && best.action.kind == END_TURN)
    best = respond_to_pass(root, request.target, eligible, best);
  if (mode == CAI_FORMATION_RANGED_SUPPORT && best.action.kind == END_TURN)
    best = deploy_ranged_support(root, request.target, eligible, best);
  return best;
}
// A visible enemy can contribute once to a concentrated attack. Use the
// total for fragile units, including attacks from a reachable firing origin.
double strike_risk(State &s, const Threats &threats, int id, int tile) {
  Unit &u=s.units[id];
  int home=u.tile;
  u.tile=tile;
  double total=0;
  for (auto [enemy, origin]:threats[tile]) {
    Unit &v=s.units[enemy];
    if (!v.hp) continue;
    int from=v.tile;
    v.tile=origin;
    total+=s.combat(enemy,id,ranged[v.type]!=0,true).damage;
    v.tile=from;
  }
  u.tile=home;
  return total;
}

// A formation order can expose a unit to several attacks even though each
// individual exchange is favorable. Compare the threatened position with
// holding or withdrawing the endangered unit on the same public board.
Choice protected_formation(State &state, const CaiSearchRequest &request) {
  const Action end{END_TURN, -1, -1};
  Choice deployment = search(state, request);
  int allies = 0, enemies = 0;
  for (const Unit &u : state.units) {
    if (u.hp) {
      allies += u.side == state.side;
      enemies += u.side != state.side;
    }
  }
  // An exchange rollout enumerates orders for both armies at each ply.
  // Keep the cheaper deployment estimate for dense engagements.
  if (allies * enemies <= 42)
    deployment = exchange_search(state, request, deployment, CAI_FORMATION_RANGED_SUPPORT);
  if (!enemies) return deployment;

  const Action proposed = deployment.action;
  if (proposed.kind != END_TURN && proposed.kind != MOVE) return deployment;

  auto risk_after = [&](int id, int tile) {
    State branch = state;
    if (tile != branch.units[id].tile) branch.step({MOVE, id, tile});
    // Compute fresh enemy routes after vacating the old blocking tile and
    // changing zones of control. Holding can also heal or fortify the defender.
    branch.step(end);
    branch.side = state.side;  // threat_map selects enemies relative to this side.
    auto threats = threat_map(branch);
    return strike_risk(branch, threats, id, tile) - branch.units[id].hp;
  };
  for (int i = 0; i < request.selected_count; ++i) {
    int id = request.selected_units[i];
    const Unit &u = state.units[id];
    if (proposed.kind == MOVE && proposed.unit != id) continue;
    int tile = proposed.kind == MOVE ? proposed.target : u.tile;
    double initial_risk = risk_after(id, tile);
    if (initial_risk < 0) continue;

    std::vector<int> remaining, previous;
    state.paths(id, remaining, previous);
    int safest = tile;
    double best_margin = initial_risk;
    double best_position = position(state, id, tile, request.target);
    for (int to = 0; to < int(remaining.size()); ++to) {
      if (to == tile || remaining[to] < 0 || (to != u.tile && state.occupied[to] >= 0)) continue;
      double margin = risk_after(id, to);
      double posture = position(state, id, to, request.target);
      if (margin < best_margin || (margin == best_margin && posture > best_position)) {
        best_margin = margin;
        best_position = posture;
        safest = to;
      }
    }
    if (safest != tile)
      return {best_position, safest == u.tile ? Action{SKIP, id, -1} : Action{MOVE, id, safest}};
  }
  return deployment;
}

State public_position(const CaiSearchRequest &r, MapCache &cache) {
  make_rules_adapter(*r.state, r.side, &cache);
  State state(cache.geometry);
  state.fog = 0;
  state.side = r.side;
  state.turn_reset_mode = r.state->turn_reset_mode;
  const auto &board = *r.state;
  for (int i = 0; i < board.unit_count; ++i) {
    const auto &u = board.units[i];
    if (!u.hp || (u.side != r.side && !board.visibility[u.tile])) {
      state.units.push_back({});
    } else if (u.side == r.side) {
      state.units.push_back({u.type, u.side, u.tile, u.hp, u.moves, u.attacked,
                             u.acted, u.fortified, u.waiting, 0, u.damage_taken_last_turn});
    } else {
      state.units.push_back({u.type, u.side, u.tile, u.hp,
                             combat_rules::moves[u.type], 0, 0, u.fortified,
                             0});
    }
  }
  state.rebuild();
  return state;
}
} // namespace

// Replay only the issued line, with the same deterministic damage rolls in both
// branches. Incoming HP may change the next attack's strength as well as a kill.
bool continuation_matches(const CaiSearchRequest &r, MapCache &cache, const CaiAssignment *orders,
                          int count, const int32_t *expected_hp) {
  State actual = public_position(r, cache);
  State forecast = actual;
  for (int id = 0; id < int(forecast.units.size()); ++id) {
    if (expected_hp[id] < 0) continue;
    if (!forecast.units[id].hp || expected_hp[id] < 1 || expected_hp[id] > 100) return false;
    forecast.units[id].hp = expected_hp[id];
  }
  for (int i = 0; i < count; ++i) {
    const auto &order = orders[i];
    int kind;
    switch (order.kind) {
      case CAI_RESTART: return true;
      case CAI_RANGED: kind = RANGED; break;
      case CAI_MELEE: kind = MELEE; break;
      case CAI_MOVE: kind = MOVE; break;
      case CAI_SWAP: kind = SWAP; break;
      case CAI_FINISH: kind = SKIP; break;
      default: continue;
    }
    int id = order.unit;
    if (id < 0 || id >= int(actual.units.size())) return false;
    if (kind == SKIP && (!actual.units[id].hp || !actual.units[id].moves || actual.units[id].waiting))
      continue;
    if (actual.units[id].tile != order.from_tile) return false;
    Action action{kind, id, order.command_target};
    int victim = -1;
    if (kind == RANGED || kind == MELEE) {
      if (action.target < 0 || action.target >= int(actual.occupied.size())) return false;
      victim = actual.occupied[action.target];
      if (victim < 0) return false;
    }
    if (forecast.step(action).code != OK || actual.step(action).code != OK) return false;
    if (victim >= 0 && ((!actual.units[victim].hp) != (order.killed_unit == victim) ||
                        bool(actual.units[victim].hp) != bool(forecast.units[victim].hp))) return false;
    const auto &u = actual.units[id], &v = forecast.units[id];
    if (bool(u.hp) != bool(v.hp) || u.tile != v.tile || u.moves != v.moves) return false;
  }
  return true;
}

double assess_plan(const CaiSearchRequest &r, MapCache &cache,
                   const CaiAssignment *plan, int count, bool guarded) {
  State state = public_position(r, cache);
  std::vector<int> staging_origins;
  if (guarded) staging_origins.assign(state.units.size(), -1);
  for (int i = 0; i < count; ++i) {
    const auto &a = plan[i];
    if (a.kind == CAI_RESTART) break;
    int kind;
    switch (a.kind) {
      case CAI_MOVE: kind = MOVE; break;
      case CAI_SWAP: kind = SWAP; break;
      case CAI_MELEE: kind = MELEE; break;
      case CAI_RANGED: kind = RANGED; break;
      case CAI_FINISH: kind = SKIP; break;
      default: continue;
    }
    if (a.unit < 0 || a.unit >= int(state.units.size())) break;
    const auto &u = state.units[a.unit];
    if (kind == SKIP && (!u.moves || u.waiting || !u.hp)) continue;
    if (guarded && kind == MOVE && ranged[u.type] && staging_origins[a.unit] < 0)
      staging_origins[a.unit] = u.tile;
    if (u.tile != a.from_tile || state.step({kind, a.unit, a.command_target}).code != OK)
      break;
  }
  double exposure = 0, firing_support = 0;
  if (guarded) {
    auto threats = threat_map(state);
    for (int id = 0; id < int(state.units.size()); ++id) {
      const Unit &u = state.units[id];
      if (u.hp && u.side == r.side) {
        double incoming = strike_risk(state, threats, id, u.tile);
        exposure = std::max(exposure, std::clamp(incoming - u.hp + 10., 0., 60.));
        // Value a newly opened firing lane for a second archer supporting an
        // ally already committed this turn. The next shot is only prospective.
        int from = staging_origins[id];
        if (from >= 0 && !u.attacked && incoming < u.hp && !covers_enemy(state, from) &&
            covers_enemy(state, u.tile)) {
          bool engaged = std::any_of(state.units.begin(), state.units.end(), [&](const Unit &other) {
            return &other != &u && other.hp && other.side == u.side && other.acted &&
                   state.g->distance(other.tile, u.tile) <= 2;
          });
          if (engaged) firing_support += 0.3 * next_shot(state, id, r.target);
        }
      }
    }
  }
  State hold = state;
  hold.step({END_TURN, -1, -1});
  double value = exchange_value(hold, r.side, r.target);
  if (!orders(state, r.target, false).empty()) {
    play_turn(state, r.target, false);
    value = std::max(value, exchange_value(state, r.side, r.target));
  }
  return value - 2 * exposure + firing_support;
}

Plan formation_plan(const CaiSearchRequest &r, MapCache &cache, CaiSupportMode mode) {
  State state = public_position(r, cache);
  auto best = mode == CAI_GUARDED_FORMATION ? protected_formation(state, r)
                                            : exchange_search(state, r, search(state, r), mode);
  Plan plan{{}, {CAI_COMPLETED, 0, {}}};
  auto cmd = best.action;
  if (cmd.kind == END_TURN) {
    for (int i = 0; i < r.selected_count; ++i) {
      const auto &u = r.state->units[r.selected_units[i]];
      plan.assignments.push_back(
          {CAI_FINISH, u.id, u.tile, u.tile, u.moves, 0, 0, 0, 0, -1, -1});
    }
  } else if (cmd.kind == SKIP) {
    const auto &u = state.units[cmd.unit];
    plan.assignments.push_back({CAI_FINISH, cmd.unit, u.tile, u.tile, u.moves, 0, 0, 0, 0, -1, -1});
  } else {
    int tile = state.units[cmd.unit].tile;
    int victim = state.occupied[cmd.target];
    auto hit = state.step(cmd);
    if (hit.code)
      throw std::logic_error("Invalid formation command");
    const auto &u = state.units[cmd.unit];
    int kind = cmd.kind == MOVE    ? CAI_MOVE
               : cmd.kind == MELEE ? CAI_MELEE
                                   : CAI_RANGED;
    plan.assignments.push_back(
        {kind, cmd.unit, tile, cmd.target, u.moves, 0, int(best.score),
         hit.damage, hit.retaliation,
         victim >= 0 && !state.units[victim].hp ? victim : -1, cmd.target});
  }
  plan.result.assignment_count = int(plan.assignments.size());
  return plan;
}
} // namespace combat_ai

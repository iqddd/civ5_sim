// Tactical search over complete turns for a group of units.
#include "formation.h"
#include <set>
#include <stdexcept>

namespace combat_ai {
using namespace combat_rules;
using namespace formation;
namespace {
constexpr int LossOfUnit = 140;

struct Deployment {
  int focus;
  double caution;
  double advance;
  int variant = 0;
};

struct GroupTurn {

  int side;
  std::vector<char> eligible;
  Threats threats;
  GroupTurn(State &s, std::vector<char> group)
      : side(s.side), eligible(std::move(group)), threats(threat_map(s)) {}

  Order choose(State &s, const Deployment &intent) const {
    Order best{{END_TURN, -1, -1}, {END_TURN, -1, -1}, 0};
    for (int id = 0; id < int(s.units.size()); ++id) {
      auto &u = s.units[id];
      if (!eligible[id] || u.side != side || !u.hp || !u.moves || u.waiting)
        continue;
      const int home = u.tile;
      bool shot = ranged[u.type] != 0;
      auto tile_value = [&](int t, int killed, int hp) {
        int friends = 0, nearest = 32, opportunities = 0;
        double incoming = 0, peak = 0;
        for (auto [enemy, origin] : threats[t]) {
          auto &v = s.units[enemy];
          if (!v.hp || enemy == killed)
            continue;
          int was = v.tile;
          v.tile = origin;
          u.tile = t;
          auto hit = s.combat(enemy, id, ranged[v.type] != 0, true);
          v.tile = was;
          u.tile = home;
          double risk =
              hit.damage - (ranged[v.type] ? 0 : .35 * hit.retaliation);
          incoming += risk;
          peak = std::max(peak, risk);
        }
        for (int j = 0; j < int(s.units.size()); ++j) {
          const auto &v = s.units[j];
          if (j == id || !v.hp || j == killed)
            continue;
          int d = s.g->distance(t, v.tile);
          if (v.side == side) {
            friends += d <= 2;
            continue;
          }
          nearest = std::min(nearest, d);
          opportunities +=
              shot ? std::binary_search(s.g->targets[t].begin(),
                                        s.g->targets[t].end(), v.tile)
                   : d == 1;
        }
        // One attacker can strike freely. Competing attack origins make the sum
        // an upper bound.
        double danger = .68 * incoming + .32 * peak;
        double death = std::clamp((danger - hp + 15.) / 32., 0., 1.);
        double hurt = (shot ? 1.28 : 1.) *
                      (std::min(double(hp), danger) + LossOfUnit * death);
        // Diversify the greedy ordering on successive branches, with no battle
        // RNG.
        unsigned jitter = (unsigned(t * 167 + id * 71 + intent.variant * 2017) *
                           2654435761u) >>
                          25;
        double noise = intent.variant ? (int(jitter) - 64) * .08 : 0.;
        double cover = 0;
        for (int dest : s.g->neighbors[t])
          if (dest >= 0) {
            int a = s.occupied[dest];
            if (a >= 0 && a != id && s.units[a].side == side &&
                !ranged[s.units[a].type])
              cover += 2.;
          }
        return noise + (shot ? cover : 0.) - intent.caution * hurt +
               2 * std::min(friends, 3) +
               (u.type == 2 || u.type == 4 ? 0 : .28 * s.g->defense(t)) +
               25 * std::min(1, opportunities) -
               intent.advance * std::max(0, nearest - (shot ? 2 : 1));
      };
      // Healing is forfeited if a fresh unit moves or attacks.
      double base = tile_value(home, -1, u.hp);
      double rest = u.acted ? 0 : std::min(10, 100 - u.hp) * 1.8;
      std::vector<int> left, prev;
      s.paths(id, left, prev);
      for (int t = 0; t < int(left.size()); ++t) {
        if (left[t] < 0 || (t != home && s.occupied[t] >= 0))
          continue;
        double pos = t == home ? base : tile_value(t, -1, u.hp);
        double change = pos - base - (t == home ? 0 : rest + 1);
        if (t != home && change > best.score)
          best = {{MOVE, id, t}, {END_TURN, -1, -1}, change};
        if (u.attacked || !left[t])
          continue;
        auto attack = [&](int dest) {
          if (dest < 0)
            return;
          int victim = s.occupied[dest];
          if (victim < 0 || s.units[victim].side == side)
            return;
          u.tile = t;
          auto hit = s.combat(id, victim, shot, true);
          u.tile = home;
          const auto &v = s.units[victim];
          bool kill = hit.damage >= v.hp;
          double enemy_value = 1. + (ranged[v.type] ? 1.2 : 0);
          double value =
              enemy_value * (hit.damage + (kill ? LossOfUnit : 0)) -
              1.7 * (hit.retaliation + (hit.retaliation >= u.hp ? 120 : 0)) +
              .28 * (100 - v.hp) + (victim == intent.focus ? 100 : 0) - rest;
          value += kill ? tile_value(shot ? t : dest, victim,
                                     std::max(1, u.hp - hit.retaliation)) -
                              base
                        : pos - base;
          Action strike{shot ? RANGED : MELEE, id, dest};
          if (intent.variant && victim != intent.focus) {
            unsigned x = (unsigned((victim + 1) * 89 + (id + 1) * 157 +
                                   intent.variant * 983) *
                          2654435761u) >>
                         25;
            value += (int(x) - 64) * .13;
          }
          if (value > best.score)
            best = {t == home ? strike : Action{MOVE, id, t},
                    t == home ? Action{END_TURN, -1, -1} : strike, value};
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
};

std::vector<Action> play_group_turn(State &s, GroupTurn &planner,
                                    Deployment intent) {
  std::vector<Action> path;
  for (int n = 0; n < int(s.units.size()) * 3; ++n) {
    auto order = planner.choose(s, intent);
    if (order.first.kind == END_TURN || s.step(order.first).code != OK)
      break;
    path.push_back(order.first);
    if (order.strike.kind != END_TURN && s.validate(order.strike) == OK) {
      s.step(order.strike);
      path.push_back(order.strike);
    }
  }
  s.step({END_TURN, -1, -1});
  return path;
}
Deployment deployment_option(const State &s, int k, int target) {
  std::vector<int> enemies;
  for (int i = 0; i < int(s.units.size()); ++i)
    if (s.units[i].hp && s.units[i].side != s.side)
      enemies.push_back(i);
  std::stable_sort(enemies.begin(), enemies.end(),
                   [&](int a, int b) { return s.units[a].hp < s.units[b].hp; });
  int focus = k < 2 && target >= 0 ? s.occupied[target]
              : enemies.empty()    ? -1
                                   : enemies[(k / 2) % enemies.size()];
  return {focus,
          (k == 0       ? 1.
           : k % 3 == 1 ? .35
           : k % 3 == 2 ? 1.9
                        : 1.),
          13. * (k % 2 ? 1.6 : .6), k / 3};
}
// Compared at the same end-of-turn boundary.
std::vector<int> end_position_key(const State &s) {
  std::vector<int> key;
  for (const auto &u : s.units)
    if (u.side == 0 || u.side == 1) {
      key.push_back(u.hp);
      key.push_back(u.tile);
      key.push_back(u.fortified);
      key.push_back(u.moves);
      key.push_back(u.acted);
      key.push_back(u.attacked);
      key.push_back(u.waiting);
    }
  return key;
}
int response_value(const State &start, int side, int depth, int alpha, int beta,
                   int target) {
  if (depth <= 0)
    return battle_value(start, side, true);
  bool maximize = start.side == side;
  State hold = start;
  hold.step({END_TURN, -1, -1});
  int best = maximize ? -9999999 : 9999999;
  std::vector<char> eligible(start.units.size(), 1);
  std::optional<GroupTurn> planner;
  std::set<std::vector<int>> seen;
  for (int k = 0; k < 4; ++k) {
    State branch = start;
    if (k == 0)
      play_turn(branch, target, false);
    else if (k == 1)
      branch = hold;
    else {
      if (!planner)
        planner.emplace(branch, eligible);
      play_group_turn(branch, *planner,
                      deployment_option(branch, k - 2, target));
    }
    if (!seen.insert(end_position_key(branch)).second)
      continue;
    int v = response_value(branch, side, depth - 1, alpha, beta, target);
    if (maximize) {
      best = std::max(best, v);
      alpha = std::max(best, alpha);
    } else {
      best = std::min(best, v);
      beta = std::min(best, beta);
    }
    if (alpha >= beta)
      break;
  }
  return best;
}

struct ContactPlacement {
  CaiContactEstimate last_seen;
  std::vector<int> tiles;
};

// Keep real strikes restricted to visible targets. A remembered unit only
// participates in one hypothetical reply, on an unseen and unoccupied tile.
std::vector<ContactPlacement>
place_contacts(const State &state, const int *visible,
               const CaiContactEstimate *observations, int count) {
  std::vector<ContactPlacement> placements;
  std::set<int> used;
  for (int i = 0; i < count; ++i) {
    const auto &u = observations[i];
    if (u.tile < 0 || u.tile >= int(state.occupied.size()) || u.hp < 1 ||
        u.hp > 100 || u.type < 0 || u.type > 4 || u.age < 0)
      throw std::invalid_argument("invalid observed contact");
    if (u.age > 1)
      continue;
    std::vector<std::pair<double, int>> tiles;
    for (int t = 0; t < int(state.occupied.size()); ++t) {
      if (visible[t] || state.occupied[t] >= 0 || !state.g->passable(t))
        continue;
      const int distance = state.g->distance(t, u.tile);
      if (distance > 1 + 2 * u.age)
        continue;
      uint32_t mix =
          uint32_t(t + 123) * 2654435761u ^ uint32_t(i + 1) * 2246822519u;
      mix ^= mix >> 16;
      mix *= 2246822519u;
      mix ^= mix >> 13;
      tiles.emplace_back(
          3.2 * distance + 100. * used.count(t) + (mix % 10000) * .00013, t);
    }
    if (tiles.empty())
      continue;
    std::sort(tiles.begin(), tiles.end());
    if (used.count(tiles.front().second))
      continue;
    ContactPlacement placement{u, {}};
    for (size_t k = 0; k < std::min<size_t>(5, tiles.size()); ++k)
      placement.tiles.push_back(tiles[k].second);
    used.insert(placement.tiles.front());
    placements.push_back(std::move(placement));
  }
  return placements;
}

int contact_reply(State candidate,
                  const std::vector<ContactPlacement> &contacts, int pov) {
  for (const auto &contact : contacts) {
    const auto &enemy = contact.last_seen;
    for (int tile : contact.tiles)
      if (candidate.occupied[tile] < 0) {
        candidate.occupied[tile] = int(candidate.units.size());
        candidate.units.push_back({enemy.type, 1 - pov, tile, enemy.hp,
                                   moves[enemy.type], 0, 0, 0, 0});
        break;
      }
  }
  int before = battle_value(candidate, pov, true);
  play_turn(candidate, -1, false);
  return (before + 3 * battle_value(candidate, pov, true)) / 4;
}
} // namespace
Plan group_engagement(const CaiSearchRequest &r, MapCache &cache,
                      const CaiConfig &config,
                      const CaiContactEstimate *sightings, int count) {
  State root = public_position(r, cache);
  std::vector<char> group(root.units.size());
  for (int i = 0; i < r.selected_count; i++)
    group[r.selected_units[i]] = 1;
  GroupTurn planner(root, group);
  const auto contacts =
      place_contacts(root, r.state->visibility, sightings, count);
  const int limit = std::min(config.max_completed, config.position_capacity);
  std::vector<Action> best;
  int value = -9999999, checked = 0;
  std::set<std::vector<int>> seen;
  auto offer = [&](State &s, const std::vector<Action> &path) {
    if (checked >= limit || !seen.insert(end_position_key(s)).second)
      return;
    // Compare completed lines, including a coordinated enemy reply and our
    // following turn.
    int score = response_value(s, r.side, 3, -9999999, 9999999, r.target);
    score = (3 * score + battle_value(s, r.side, true)) / 4;
    if (!contacts.empty()) {
      int with_contacts = contact_reply(s, contacts, r.side);
      score = (55 * score + 45 * with_contacts) / 100;
    }
    ++checked;
    if (score > value) {
      best = path;
      value = score;
    }
  };
  for (int k = 0; k < 12 && checked < limit; ++k) {
    State s = root;
    auto path =
        play_group_turn(s, planner, deployment_option(root, k, r.target));
    offer(s, path);
  }
  // Change the suffix of the best line: allies can take firing positions
  // opened by previous orders. Also allow safe early termination.
  for (int k = 0; k < 9 && checked < limit && !best.empty(); ++k) {
    State s = root;
    auto path = best;
    path.resize((k * 7 + 1) % path.size());
    for (auto a : path)
      s.step(a);
    if (k % 5 == 4)
      s.step({END_TURN, -1, -1});
    else {
      auto tail =
          play_group_turn(s, planner, deployment_option(s, k + 1, r.target));
      path.insert(path.end(), tail.begin(), tail.end());
    }
    offer(s, path);
  }
  Plan plan{{},
            {checked >= limit ? CAI_BUDGET_EXHAUSTED : CAI_COMPLETED,
             0,
             {checked, checked, checked, 0, 1}}};
  for (auto a : best) {
    auto before = root.units[a.unit];
    int victim = root.occupied[a.target];
    auto hit = root.step(a);
    const auto &u = root.units[a.unit];
    int kind = a.kind == MOVE    ? CAI_MOVE
               : a.kind == MELEE ? CAI_MELEE
                                 : CAI_RANGED;
    plan.assignments.push_back(
        {kind, a.unit, before.tile, a.target, u.moves, 0, 0, hit.damage,
         hit.retaliation, victim >= 0 && !root.units[victim].hp ? victim : -1,
         a.target});
  }
  for (int i = 0; i < r.selected_count; i++) {
    int id = r.selected_units[i];
    const auto &u = root.units[id];
    if (u.hp && u.moves && !u.waiting)
      plan.assignments.push_back(
          {CAI_FINISH, id, u.tile, u.tile, u.moves, 0, 0, 0, 0, -1, -1});
  }
  plan.result.assignment_count = int(plan.assignments.size());
  return plan;
}

} // namespace combat_ai

#pragma once
#include "../combat_state.h"
#include "planner.h"

namespace combat_ai {
int battle_value(const combat_rules::State&, int side, bool group);

namespace formation {
using Threats = std::vector<std::vector<std::pair<int, int>>>;
struct Order {
  Action first;
  Action strike;
  double score;
};
Threats threat_map(combat_rules::State&);
combat_rules::State public_position(const CaiSearchRequest&, MapCache&);
void play_turn(combat_rules::State&, int target, bool advance);
}  // namespace formation
}  // namespace combat_ai

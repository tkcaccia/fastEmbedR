#ifndef FASTEMBEDR_PAIR_FIT_OWNER_H
#define FASTEMBEDR_PAIR_FIT_OWNER_H

#include "pair_fit_plan.hpp"

namespace pairtiles {

using TileContact = std::pair<U, U>;

inline U owner_search_bytes(const Geometry& g, U cells) {
  return add(mul(cells, sizeof(Cell) + sizeof(TileContact)),
    mul(g.tiles, sizeof(U) + sizeof(Byte)));
}

inline std::vector<TileContact> tile_contacts(const std::vector<Cell>& cells) {
  std::vector<TileContact> contacts;
  contacts.reserve(cells.size());
  for (const auto& cell : cells)
    contacts.emplace_back(std::min(cell.source, cell.target),
                          std::max(cell.source, cell.target));
  std::sort(contacts.begin(), contacts.end());
  contacts.erase(std::unique(contacts.begin(), contacts.end()), contacts.end());
  return contacts;
}

inline U owner_gradient_downloads(const Geometry& g,
    const std::vector<TileContact>& contacts, U owners) {
  std::vector<U> last_group(size(g.tiles), UINT64_MAX);
  std::vector<Byte> active(size(g.tiles), Byte{0});
  U rows = 0;
  for (const auto& [a, b] : contacts) {
    const auto group = a / owners;
    active[a] = 1;
    if (group == b / owners) {
      active[b] = 1;
    } else if (last_group[b] != group) {
      last_group[b] = group;
      rows = add(rows, g.rows(b));
    }
  }
  for (U tile = 0; tile < g.tiles; ++tile)
    if (active[tile]) rows = add(rows, g.rows(tile));
  return mul(rows, 2 * sizeof(float));
}

inline OptPlan plan_owner_groups(const OptPlan& base, const Geometry& g,
    const std::vector<Cell>& cells, U ram, U vram, bool device_moments) {
  const auto contacts = tile_contacts(cells);
  OptPlan best{};
  U lowest = UINT64_MAX;
  for (U width = 1; width <= g.tiles; ++width) {
    auto plan = add_owner_budget(base, g, 2, width);
    if (plan.device_total > vram) break;
    plan = place_device_moments(plan, g.n, vram, device_moments);
    if (plan.host_total > ram) break;
    plan.modeled_gradient_downloads = owner_gradient_downloads(g, contacts, width);
    const auto moment_round_trip = mul(g.n - plan.device_moment_rows,
      8 * sizeof(float));
    const auto transfers = add(plan.modeled_gradient_downloads, moment_round_trip);
    if (transfers < lowest) {
      best = plan;
      lowest = transfers;
    }
  }
  if (lowest == UINT64_MAX)
    throw std::runtime_error("no owner tile group fits the live memory caps");
  return best;
}

}  // namespace pairtiles
#endif

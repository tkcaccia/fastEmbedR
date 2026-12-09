#ifndef FASTEMBEDR_PAIR_GRADIENT_CACHE_HPP
#define FASTEMBEDR_PAIR_GRADIENT_CACHE_HPP

#include "pair_tiles.hpp"
namespace pairtiles {
constexpr U no_gradient_cache = UINT64_MAX;

struct GradientRows {
  U first, end;
};

inline GradientRows direct_gradient_rows(U first, U rows, U batch) {
  if (!batch) return {first, first};
  const auto end = add(first, rows);
  const auto tail_aligned = end - end % batch;
  const auto lead = (batch - first % batch) % batch;
  const auto head_aligned = add(first, std::min(lead, rows));
  if (head_aligned >= tail_aligned) return {first, first};
  return {head_aligned, tail_aligned};
}

struct GradientCache {
  std::vector<U> offsets;
  U bytes = 0;
  U saved_d2h = 0;
};

struct GradientPriority { U tile, repeats; };

inline std::vector<GradientPriority> gradient_priorities(const Geometry& g,
    const std::vector<Cell>& cells) {
  // A tile flushes as source if it has a diagonal or a later neighbor.
  // Each connected earlier block also flushes it once as a target.
  std::vector<GradientPriority> order(size(g.tiles));
  std::vector<Byte> source_active(size(g.tiles), 0);
  for (const auto& c : cells) {
    if (c.source == c.target) {
      source_active[c.source] = 1;
      continue;
    }
    const auto a = std::min(c.source, c.target);
    const auto b = std::max(c.source, c.target);
    if (c.source > c.target) {
      auto same_pair = std::lower_bound(cells.begin(), cells.end(),
        std::make_pair(a, b), [](const Cell& x, const std::pair<U,U>& key) {
          return std::make_pair(x.source, x.target) < key;
        });
      if (same_pair != cells.end() && same_pair->source == a &&
          same_pair->target == b) continue;
    }
    source_active[a] = 1;
    ++order[b].repeats;
  }
  for (U tile = 0; tile < g.tiles; ++tile) {
    const auto flushes = order[tile].repeats + source_active[tile];
    order[tile] = {tile, flushes ? flushes - 1 : 0};
  }
  order.erase(std::remove_if(order.begin(), order.end(),
    [](const auto& item) { return !item.repeats; }), order.end());
  std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
    if (a.repeats != b.repeats) return a.repeats > b.repeats;
    return a.tile > b.tile;
  });
  return order;
}

inline GradientCache plan_gradient_cache(const Geometry& g, int dims,
    U cap, const std::vector<Cell>& cells) {
  if (dims != 2 && dims != 3)
    throw std::invalid_argument("invalid graph gradient dimension");
  GradientCache cache;
  cache.offsets.assign(size(g.tiles), no_gradient_cache);
  if (!cap) return cache;
  for (const auto& item : gradient_priorities(g, cells)) {
    const auto bytes = mul(mul(g.rows(item.tile), dims), sizeof(float));
    if (bytes > cap - cache.bytes) continue;
    cache.offsets[item.tile] = cache.bytes;
    cache.bytes = add(cache.bytes, bytes);
    cache.saved_d2h = add(cache.saved_d2h, mul(bytes, item.repeats));
  }
  return cache;
}
}  // namespace pairtiles

#endif

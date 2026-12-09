#ifndef FASTEMBEDR_PAIR_FIT_BALANCE_H
#define FASTEMBEDR_PAIR_FIT_BALANCE_H

#include "pair_fit_plan.hpp"
#include "pair_gradient_cache.hpp"

namespace pairtiles {
struct GradientPlacement {
  U cache_bytes = 0;
  U avoided = 0;
};

inline U avoided_gradient_transfers(const Geometry& g,
                                    const GradientPriority& item) {
  const auto rows = g.rows(item.tile);
  const auto span = direct_gradient_rows(g.first(item.tile), rows,
    update_tile_rows);
  return add(mul(rows, mul(8, item.repeats)), mul(span.end - span.first, 16));
}

inline U balance_preview_bytes(const Geometry& g, U directory_bytes) {
  return add(directory_bytes, mul(g.tiles, sizeof(GradientPriority) + 2 * sizeof(U)));
}

// All full tiles have equal byte sizes. Only the final tile can be smaller.
// Enumerating its admission on both sides of every full-slot boundary
// covers every distinct result of the Stage's greedy cache policy.
inline OptPlan balance_moments(const OptPlan& base, const Geometry& g,
    const std::vector<Cell>& cells, U ram, U vram) {
  admit(place_device_moments(base, g.n, vram, true), ram, vram);
  const auto priorities = gradient_priorities(g, cells);
  const auto full = mul(g.tile, 8);
  U short_bytes = 0, short_rank = 0, short_saved = 0;
  std::vector<U> savings{0};
  savings.reserve(priorities.size() + 1);
  for (const auto& item : priorities) {
    const auto avoided = avoided_gradient_transfers(g, item);
    if (g.rows(item.tile) == g.tile) {
      savings.push_back(add(savings.back(), avoided));
    } else {
      short_bytes = mul(g.rows(item.tile), 8);
      short_rank = savings.size() - 1;
      short_saved = avoided;
    }
  }

  OptPlan best{};
  bool selected = false;
  const auto consider = [&](const GradientPlacement& gradient) {
    const auto cap = vram - gradient.cache_bytes;
    auto candidate = place_device_moments(base, g.n, cap, true);
    if (candidate.host_total > ram || candidate.device_total > cap) return;
    candidate.gradient_cache_bytes = gradient.cache_bytes;
    candidate.modeled_avoided_transfers = add(gradient.avoided,
      mul(candidate.device_moment_rows, 32));
    if (!selected ||
        candidate.modeled_avoided_transfers > best.modeled_avoided_transfers ||
        (candidate.modeled_avoided_transfers == best.modeled_avoided_transfers &&
         candidate.host_total < best.host_total)) {
      best = candidate;
      selected = true;
    }
  };
  for (U slots = 0; slots < savings.size(); ++slots) {
    const auto budget = mul(slots, full);
    if (budget > vram - base.device_total) break;
    if (short_bytes && short_rank < slots) {
      consider({add(budget - full, short_bytes), add(savings[slots - 1], short_saved)});
    } else {
      consider({budget, savings[slots]});
    }
    if (short_bytes && short_bytes <= vram - base.device_total - budget)
      consider({add(budget, short_bytes), add(savings[slots], short_saved)});
  }
  if (!selected) throw std::runtime_error("no feasible optimizer and gradient split");
  return best;
}
}

#endif

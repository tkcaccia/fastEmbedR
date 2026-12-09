#ifndef FASTEMBEDR_PAIR_FIT_PLAN_H
#define FASTEMBEDR_PAIR_FIT_PLAN_H

#include "pair_stage_sizes.hpp"
#include "pair_direct_budget.hpp"

namespace pairtiles {

constexpr U MiB = 1024u * 1024u;
constexpr U update_tile_rows = 262144;
constexpr U runtime_device_reserve = 256u * MiB;
constexpr U filesystem_host_reserve = 1024u * MiB;
constexpr U forecast_fft_work = 256u * MiB;
enum class MomentPlacement { host, device_prefix, balanced };

struct OptPlan {
  U host_state, host_total, device_core, device_total, graph_device, graph_host;
  U build_bytes, graph_upper_bytes;
  U gradient_cache_bytes = 0;
  U direct_read_host_bytes = 0;
  U gradient_download_host_bytes = 0;
  U unary_prefix_host_bytes = 0, unary_prefix_device_bytes = 0;
  U device_moment_rows = 0;
  U modeled_avoided_transfers = 0;
  U owner_tiles = 1;
  U modeled_gradient_downloads = 0;
};

inline int default_grid(U rows) {
  if (rows < 20000) return 256;
  if (rows < 100000) return 512;
  return 1024;
}

inline void check_fit_shape(U rows, int dims, int grid) {
  if (dims != 2)
    throw std::invalid_argument("full pair optimizer requires 2D repulsion");
  if (rows < 2 || ceil_div(rows, 256) > std::uint64_t(INT32_MAX / 2))
    throw std::invalid_argument("invalid pair optimizer global reduction range");
  if (grid != 32 && grid != 64 && grid != 128 && grid != 256 &&
      grid != 512 && grid != 1024)
    throw std::invalid_argument("invalid pair optimizer FFT grid");
}

inline U align_256(U bytes) { return mul(ceil_div(bytes, 256), 256); }

inline OptPlan compute_plan(const Geometry& geometry, int dims, int grid,
    U chunk_rows, U directory_bytes, U work_bytes, bool pinned_downloads = false) {
  check_fit_shape(geometry.n, dims, grid);
  if (!chunk_rows || chunk_rows > UINT32_MAX / (2u * geometry.k))
    throw std::invalid_argument("pair optimizer chunk row count is out of range");
  const auto n = geometry.n;
  const auto layout = mul(n, 2 * sizeof(float));
  const auto update = mul(std::min(update_tile_rows, n), 2 * sizeof(float));
  const auto grid_bytes = mul(4u * grid * grid, 9 * 2 * sizeof(float));
  const auto point_blocks = ceil_div(n, 256);
  const auto reductions = mul(sizeof(double),
    std::max(4u * std::min<U>(1024, point_blocks), 2u * point_blocks));
  auto device = add(align_256(layout), mul(4, align_256(update)));
  device = add(device, add(align_256(grid_bytes), align_256(work_bytes)));
  device = add(device, add(align_256(reductions), 256u));
  const auto stage = stage_sizes(geometry, chunk_rows, dims, directory_bytes,
    pinned_downloads);
  const auto host_state = mul(layout, 3);
  const auto host = add(add(host_state, stage.host), filesystem_host_reserve);
  OptPlan plan{host_state, host, device,
    add(add(device, stage.device), runtime_device_reserve),
    stage.device, stage.host, geometry.builder_bytes(),
    add(geometry.upper_bytes(), sizeof(Header))};
  plan.gradient_download_host_bytes = pinned_downloads ?
    mul(gradient_download_slots, stage.gradient_download_bytes) :
    stage.gradient_tile;
  return plan;
}

inline OptPlan add_owner_budget(OptPlan plan, const Geometry& g, int dims,
                                U owners) {
  const auto extra = owner_gradient_bytes(g, dims, owners);
  plan.owner_tiles = owners;
  const auto active = owner_metadata_bytes(owners);
  plan.graph_host = add(plan.graph_host, active);
  plan.host_total = add(plan.host_total, active);
  plan.graph_device = add(plan.graph_device, extra);
  plan.device_total = add(plan.device_total, extra);
  return plan;
}

inline OptPlan add_direct_read_budget(OptPlan plan, U cells, bool direct) {
  if (direct) {
    plan.direct_read_host_bytes = direct_host_bytes(cells);
    plan.graph_host = add(plan.graph_host, plan.direct_read_host_bytes);
    plan.host_total = add(plan.host_total, plan.direct_read_host_bytes);
  }
  return plan;
}

inline OptPlan add_device_unary_budget(OptPlan plan, const Geometry& g,
    U chunks, U cells, bool enable) {
  if (enable) {
    const auto extra = unary_stage_sizes(g, chunks, cells);
    plan.unary_prefix_host_bytes = extra.host;
    plan.unary_prefix_device_bytes = extra.device;
    plan.graph_host = add(plan.graph_host, extra.host);
    plan.host_total = add(plan.host_total, extra.host);
    plan.graph_device = add(plan.graph_device, extra.device);
    plan.device_total = add(plan.device_total, extra.device);
  }
  return plan;
}

inline void admit(const OptPlan& p, U ram, U vram) {
  if (p.host_total > ram || p.device_total > vram)
    throw std::runtime_error("pair optimizer state, cache reserve or tiles "
      "exceed the live RAM/VRAM budget");
}

// A complete update tile is executed wholly in one memory tier.
inline OptPlan place_device_moments(OptPlan p, U rows, U cap, bool enable) {
  if (!enable || cap <= p.device_total) return p;
  const auto available = cap - p.device_total;
  const auto field = [](U n) { return mul(n, 2 * sizeof(float)); };
  const auto device_bytes = [&](U n) { return mul(2, align_256(field(n))); };
  const auto n = device_bytes(rows) <= available ? rows :
    (available / (4 * sizeof(float)) / update_tile_rows) * update_tile_rows;
  const auto saved = mul(2, field(n));
  if (saved > p.host_state || saved > p.host_total)
    throw std::invalid_argument("invalid pair optimizer host state envelope");
  p.device_moment_rows = n;
  p.host_state -= saved;
  p.host_total -= saved;
  p.device_core = add(p.device_core, device_bytes(n));
  p.device_total = add(p.device_total, device_bytes(n));
  return p;
}

inline U device_moment_span(U prefix, U first, U rows) {
  return first < prefix ? std::min(rows, prefix - first) : 0;
}

template <typename Device, typename Host>
void visit_moment_span(U prefix, U first, U rows, Device device, Host host) {
  const auto gpu_rows = device_moment_span(prefix, first, rows);
  if (gpu_rows) device(first, gpu_rows, 0);
  if (rows > gpu_rows) host(std::max(first, prefix) - prefix,
    rows - gpu_rows, gpu_rows);
}

inline U choose_tile(U n, U k, int dims, int grid, U chunk_rows,
    U ram, U vram, U builder_budget, bool packed = false) {
  check_fit_shape(n, dims, grid);
  if (!k || k >= n || k > 255) throw std::invalid_argument("invalid graph rank");
  if (ram <= add(mul(n, 6 * sizeof(float)), filesystem_host_reserve))
    throw std::runtime_error("host gradient, gains and velocity exceed RAM");
  const auto possible = std::sqrt(double(std::min(ram, builder_budget)) /
    sizeof(Cell));
  const auto max_tiles = std::min(n, static_cast<U>(possible));
  for (U tiles = 1; tiles <= max_tiles; ++tiles) {
    const auto tile = ceil_div(n, tiles);
    Geometry g(n, k, tile, input_width(n), builder_budget, packed);
    const auto p = compute_plan(g, dims, grid, chunk_rows, g.entries_arena(),
      forecast_fft_work);
    if (p.host_total <= ram && p.device_total <= vram &&
        p.build_bytes <= builder_budget) return tile;
  }
  throw std::runtime_error("no pair tile fits construction and optimizer caps");
}

}  // namespace pairtiles
#endif

#ifndef FASTEMBEDR_PAIR_STAGE_SIZES_H
#define FASTEMBEDR_PAIR_STAGE_SIZES_H

#include "pair_tiles.hpp"
#include "unary_prefix_config.hpp"

namespace pairtiles {

constexpr U prefix_block_rows = 256;
constexpr U stage_slots = 2;
constexpr U gradient_download_slots = 2;
constexpr U gradient_download_limit = 8 * 1024 * 1024;

inline U gradient_download_chunk(U tile_bytes) {
  const auto elements = tile_bytes / (gradient_download_slots * sizeof(float));
  return std::min(gradient_download_limit, mul(elements, sizeof(float)));
}

inline U owner_gradient_bytes(const Geometry& g, int dims, U owners) {
  if (!owners || owners > g.tiles)
    throw std::invalid_argument("owner gradient group exceeds graph tiles");
  return mul(mul(mul(owners - 1, g.tile), dims), sizeof(float));
}

inline U owner_metadata_bytes(U owners) {
  return owners > 1 ? mul(32, owners) : 0;
}

struct StageSizes {
  U host, device, gradient_tile, end_bytes, id_bytes, degree_bytes, anchor_bytes;
  U gradient_download_bytes;
};

inline StageSizes stage_sizes(const Geometry& g, U rows_per_batch, int dims,
                              U directory_bytes, bool pinned_downloads = false) {
  const auto rows = std::min(rows_per_batch, g.tile);
  const auto ends = mul(rows, sizeof(std::uint32_t));
  const auto ids = add(mul(mul(rows, g.k), g.out_width), target_padding);
  const auto anchors = mul(ceil_div(rows, prefix_block_rows), sizeof(std::uint32_t));
  const auto grad = mul(mul(g.tile, dims), sizeof(float));
  const auto reader = add(directory_bytes, add(mul(g.tile, 3u), add(ends, ids)));
  const auto pinned_slot = add(rows, add(anchors, ids));
  const auto metadata = mul(g.tiles, 3 * sizeof(U) + sizeof(Byte));
  const auto download = pinned_downloads ? gradient_download_chunk(grad) : 0;
  const auto download_ram = pinned_downloads ?
    mul(gradient_download_slots, download) : grad;
  const auto host = add(add(add(download_ram, reader), metadata),
    mul(stage_slots, pinned_slot));
  const auto device = add(add(mul(grad, 2), sizeof(unsigned int)),
    mul(stage_slots, add(ends, pinned_slot)));
  return {host, device, grad, ends, ids, rows, anchors, download};
}

struct UnaryStageSizes {
  U host, device, degrees, workspace;
};

inline UnaryStageSizes unary_stage_sizes(const Geometry& g, U rows_per_batch,
                                         U cells) {
  if (!g.packed || !rows_per_batch || rows_per_batch > pair_unary_row_cap ||
      !g.k || g.k > pair_unary_rank_cap)
    throw std::invalid_argument("device unary prefixes need bounded packed rank-30 data");
  const auto rows = std::min(rows_per_batch, g.tile);
  const auto bits = mul(rows, add(g.k, 1));
  const auto degrees = std::max(rows, ceil_div(add(bits, 7), 8));
  const auto words = ceil_div(bits, 64);
  const auto workspace = mul(add(words, ceil_div(words, 256)), sizeof(std::uint32_t));
  const auto anchors = mul(cells, add(ceil_div(g.tile, rows_per_batch), 1));
  const auto directory = add(mul(anchors, sizeof(U)), mul(cells, sizeof(std::vector<U>)));
  const auto slots = mul(stage_slots, degrees - rows);
  return {add(directory, slots), add(slots, workspace), degrees, workspace};
}

template <typename Degree, typename Index>
void pack_prefixes(const Index* ends, U rows, Degree* counts, Index* anchors) {
  Index previous = 0;
  for (U i = 0; i < rows; ++i) {
    if (i % prefix_block_rows == 0) anchors[i / prefix_block_rows] = previous;
    if (ends[i] < previous || ends[i] - previous > UINT8_MAX)
      throw std::runtime_error("pair row prefix exceeds byte degree");
    counts[i] = static_cast<Degree>(ends[i] - previous);
    previous = ends[i];
  }
}

}  // namespace pairtiles
#endif

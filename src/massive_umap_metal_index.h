#ifndef FASTEMBEDR_MASSIVE_UMAP_METAL_INDEX_H
#define FASTEMBEDR_MASSIVE_UMAP_METAL_INDEX_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

struct FastembedrMetalUmapShape {
  std::uint64_t rows, elements, bytes;
  std::uint32_t endpoint_bytes;
  bool wide_coordinates;
};

inline constexpr std::uint64_t fastembedr_metal_umap_extra_csr_offset_bytes(
    std::uint64_t rows, std::uint32_t chunk_rows) {
  constexpr std::uint64_t reserved_rows = 8192;
  const auto offset_rows = std::min(rows, std::uint64_t{chunk_rows});
  return offset_rows > reserved_rows ?
    (offset_rows - reserved_rows) * sizeof(std::uint64_t) : 0;
}

inline constexpr bool fastembedr_metal_umap_device_layout_fits(
    std::uint64_t bytes, std::uint64_t max_buffer,
    std::uint64_t recommended_working_set) {
  return bytes <= max_buffer && (recommended_working_set == 0 ||
    bytes <= 0.3 * recommended_working_set);
}

inline FastembedrMetalUmapShape fastembedr_metal_umap_shape(
    std::uint64_t rows, std::uint32_t dimensions,
    std::uint32_t endpoint_bytes = 0) {
  constexpr auto max_rows = (UINT64_C(1) << 53) - 1;
  if (rows < 2 || rows > max_rows || (dimensions != 2 && dimensions != 3))
    throw std::invalid_argument("Invalid Metal UMAP dimensions.");
  if (endpoint_bytes == 0) endpoint_bytes = rows > UINT32_MAX ? 8 : 4;
  if ((endpoint_bytes != 4 && endpoint_bytes != 8) ||
      (endpoint_bytes == 4 && rows > UINT32_MAX))
    throw std::invalid_argument("Insufficient Metal UMAP endpoint width.");
  const auto elements = rows * dimensions;
  if (elements > std::numeric_limits<std::size_t>::max() / sizeof(float))
    throw std::overflow_error("Metal UMAP coordinate bytes exceed size_t.");
  return {rows, elements, elements * sizeof(float), endpoint_bytes,
    rows > INT32_MAX || elements > UINT32_MAX || endpoint_bytes == 8};
}

#endif

#ifndef FASTEMBEDR_MASSIVE_UMAP_METAL_INDEX_H
#define FASTEMBEDR_MASSIVE_UMAP_METAL_INDEX_H

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

struct FastembedrMetalUmapShape {
  std::uint64_t rows, elements, bytes;
  std::uint32_t endpoint_bytes;
  bool wide_coordinates;
};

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

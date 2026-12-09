#ifndef FASTEMBEDR_PAIR_ATTRACTION_GEOMETRY_HPP
#define FASTEMBEDR_PAIR_ATTRACTION_GEOMETRY_HPP

namespace pairtiles {
constexpr unsigned pair_threads = 256;

inline unsigned pair_attraction_lanes(unsigned rows, unsigned edges) {
  const auto degree_ceiling = edges / rows + (edges % rows != 0);
  if (degree_ceiling <= 4) return 4;
  if (degree_ceiling <= 8) return 8;
  if (degree_ceiling <= 16) return 16;
  return 32;
}

inline unsigned pair_attraction_blocks(unsigned rows, unsigned lanes) {
  const auto rows_per_block = pair_threads / lanes;
  return (rows - 1) / rows_per_block + 1;
}
}  // namespace pairtiles

#endif

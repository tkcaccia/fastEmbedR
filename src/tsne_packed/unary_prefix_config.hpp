#ifndef FASTEMBEDR_EXPERIMENT_UNARY_PREFIX_CONFIG_H
#define FASTEMBEDR_EXPERIMENT_UNARY_PREFIX_CONFIG_H

#include <cstdint>

constexpr std::uint32_t pair_unary_row_cap = 262144;
constexpr std::uint32_t pair_unary_rank_cap = 30;

struct PairUnaryPrefixConfig {
  std::uint32_t rows;
  std::uint32_t edges;
  std::uint32_t bits;
  std::uint32_t bytes;
  std::uint32_t first_shift;
  std::uint32_t rank;
};
#endif

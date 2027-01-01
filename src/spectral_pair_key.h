// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>

// The low bits are the stable sort key. The opposite endpoint's tile
// and a directed offset into the current frame recover its exact arc.
// Reserve one offset bit for direction, even in a partial final frame.
struct SpectralPairKey {
  using Word = std::uint64_t;
  unsigned bits, mask, shift;

  explicit SpectralPairKey(unsigned b)
      : bits(b), mask((1u << b) - 1), shift(b + (b > 16 ? b - 16 : 0)) {}

  int capacity() const { return 1 << (shift > 41 ? 63 - shift : 22); }

#ifdef __CUDACC__
  __host__ __device__
#endif
  Word make(unsigned source, unsigned other, unsigned ordinal) const {
    return (Word(ordinal) << shift) | (Word(other >> 16) << bits) | source;
  }

#ifdef __CUDACC__
  __host__ __device__
#endif
  unsigned row(Word key) const { return unsigned(key) & mask; }

#ifdef __CUDACC__
  __host__ __device__
#endif
  unsigned column(Word key, const Word* records, unsigned& weight) const {
    const unsigned arc = key >> shift;
    const Word pair = records[arc >> 1];
    weight = unsigned(pair >> 32);
    const unsigned tile = (unsigned(key >> bits) << 16) & mask;
    return tile | ((unsigned(pair) >> ((arc & 1) ? 0 : 16)) & 65535u);
  }
};

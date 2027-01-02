#ifndef FASTEMBEDR_METAL_TSNE_FIXED_H
#define FASTEMBEDR_METAL_TSNE_FIXED_H

// Both shaders and the CPU regression test use this exact expression.
// Take the unsigned magnitude first, including INT64_MIN. For magnitudes
// wider than one word, keep the 32 leading bits and fold the discarded
// bits into bit zero. Because binary32 retains 24 bits, this preserves
// the tie and sticky bits for one round-to-nearest-even conversion.
#define FASTEMBEDR_TSNE_FIXED_FLOAT(code) code(                            \
  inline float tsne_fixed_float(uint hi, uint lo) {                        \
    const bool negative = (hi >> 31u) != 0u;                               \
    if (negative) {                                                       \
      lo = 0u - lo;                                                       \
      hi = ~hi + uint(lo == 0u);                                          \
    }                                                                     \
    if (hi == 0u) return negative ? -float(lo) : float(lo);               \
    const uint leading = clz(hi);                                         \
    uint top = hi << leading;                                             \
    if (leading != 0u) top |= lo >> (32u - leading);                       \
    top |= uint((lo << leading) != 0u);                                   \
    const float x = ldexp(float(top), int(32u - leading));                \
    return negative ? -x : x;                                             \
  }                                                                       \
)

#define FASTEMBEDR_METAL_LITERAL(...) #__VA_ARGS__

#endif

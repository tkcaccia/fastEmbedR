// SPDX-License-Identifier: MIT
// A warp sends 32 coordinate words as one offset and b payload words.
// Unsigned arithmetic preserves every bit, including the sign of zero.
namespace tsne_delta {
using Word = unsigned;
constexpr Word full = 0xffffffffu;

__device__ inline Word key(Word w) {
  return w ^ ((w >> 31) ? full : 0x80000000u);
}

__global__ void measure(const float2* current, const int* order,
    const float2* previous, Word rows, Word groups, Word* delta,
    Word* ends) {
  const Word i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i / 32 >= groups) return;
  Word z = 0;
  if (i / 2 < rows) {
    const float2 p = current[order[i / 2]], q = previous[i / 2];
    const Word d = key(__float_as_uint(i & 1 ? p.y : p.x)) -
      key(__float_as_uint(i & 1 ? q.y : q.x));
    z = (d << 1) ^ (0u - (d >> 31));
  }
  delta[i] = z;
#if __CUDA_ARCH__ >= 800
  const Word bits = __reduce_or_sync(full, z);
#else
  Word bits = z;
  for (int j = 16; j; j /= 2) bits |= __shfl_xor_sync(full, bits, j);
#endif
  if (!i) ends[0] = 0;
  if (!(i % 32)) ends[1 + i / 32] = 32 - __clz(bits);
}

__global__ void pack(const Word* delta, Word* wire, Word groups,
    Word capacity) {
  const Word i = blockIdx.x * blockDim.x + threadIdx.x;
  const Word g = i / 32, lane = i % 32;
  if (g >= groups || wire[groups] > capacity - (groups + 1)) return;
  const Word at = wire[g], b = wire[g + 1] - at;
  if (!b) return;
  // Keep all lanes participating. Each live output word intersects
  // ceil(32/b) or one more consecutive input words.
  const Word value = delta[i];
  const Word first = (32 * lane) / b;
  const Word offset = 32 * lane - first * b;
  Word word = __shfl_sync(full, value, first & 31u) >> offset;
  for (Word j = 1; j * b < 32 + b - 1; ++j) {
    const Word next = __shfl_sync(full, value, (first + j) & 31u);
    const Word shift = j * b - offset;
    if (shift < 32) word |= next << shift;
  }
  if (lane < b) wire[groups + 1 + at + lane] = word;
}

__global__ void unpack(const Word* wire, Word stride, Word groups,
    Word block_rows, Word n, float* positions) {
  const Word i = blockIdx.x * blockDim.x + threadIdx.x;
  const Word g = i / 32, lane = i % 32;
  if (g >= groups) return;
  const Word first = blockIdx.y * block_rows;
  if (first + g * 16 >= n) return;
  const Word* src = wire + std::size_t(blockIdx.y) * stride;
  const Word at = src[g], b = src[g + 1] - at;
  const Word word = lane < b ? src[groups + 1 + at + lane] : 0;
  const Word slot = lane * b / 32;
  const Word lo = __shfl_sync(full, word, slot);
  const Word hi = __shfl_sync(full, word, (slot + 1) & 31u);
  const Word z = __funnelshift_r(lo, hi, lane * b % 32) &
    (b ? full >> (32 - b) : 0);
  if (i / 2 >= block_rows || first + i / 2 >= n) return;
  auto& p = positions[2ull * first + i];
  const Word k = key(__float_as_uint(p)) + ((z >> 1) ^ (0u - (z & 1)));
  p = __uint_as_float(k ^ ((k >> 31) ? 0x80000000u : full));
}
}  // namespace tsne_delta

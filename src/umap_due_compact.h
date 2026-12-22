// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

// For objective zero weight determines when a link is visited. For
// these controls a cold link has period >= 2, so at most one positive
// visit falls in the epoch and its negative count fits in a byte.
inline bool umap_short_due(float hot, float maximum, int rate, int epochs) {
  return maximum >= 2.e-6f && hot > 0 && hot <= 0.5f * maximum &&
    rate >= 0 && rate <= 64 && epochs > 1 && epochs <= 1000000;
}

// Called only after the float32 schedule has found a positive sample.
// Mirror negative_samples_this_epoch_umap_schedule, including the two
// integer boundaries. Rounding the reciprocal changes the schedule.
inline int umap_due_negatives(float weight, float maximum, int rate,
                              int epoch) {
  if (!rate) return 0;
  const float period = maximum / std::max(weight, 1.e-6f);
  const int sample = int(float(epoch) / period);
  const float gap = period / float(rate);
  const int now = int(std::floor((float(epoch) - gap) / gap));
  if (sample <= 1) return std::max(0, now);
  const float before = std::ceil(float(sample - 1) * period);
  const int previous = int(std::floor((before - gap) / gap));
  return std::max(0, now - previous);
}

#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
#include <immintrin.h>

// Separate endpoints and weights in groups of eight, preserving order.
// Keep the same floor, ceil and division rounding as the scalar path.
__attribute__((target("avx2")))
inline int umap_pack_vectors(const std::uint64_t* words, int n,
    float maximum, int rate, int epoch, unsigned char* ids,
    unsigned char* counts) {
  const auto now = _mm256_set1_ps(float(epoch));
  const auto one = _mm256_set1_ps(1.f);
  const auto zero = _mm256_setzero_ps();
  const auto maximum8 = _mm256_set1_ps(maximum);
  const auto rate8 = _mm256_set1_ps(float(rate));
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const auto* p = reinterpret_cast<const __m256i*>(words + i);
    const auto lo = _mm256_castsi256_ps(_mm256_loadu_si256(p));
    const auto hi = _mm256_castsi256_ps(_mm256_loadu_si256(p + 1));
    const auto ids8 = _mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0));
    const auto pairs = _mm256_permute4x64_epi64(_mm256_castps_si256(ids8),
      _MM_SHUFFLE(3, 1, 2, 0));
    std::memcpy(ids + 4 * i, &pairs, 32);
    if (!rate) {
      std::memset(counts + i, 0, 8);
      continue;
    }
    const auto mix = _mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1));
    const auto w = _mm256_castpd_ps(_mm256_permute4x64_pd(
      _mm256_castps_pd(mix), _MM_SHUFFLE(3, 1, 2, 0)));
    const auto period = _mm256_div_ps(maximum8,
      _mm256_max_ps(w, _mm256_set1_ps(1.e-6f)));
    const auto sample = _mm256_floor_ps(_mm256_div_ps(now, period));
    const auto gap = _mm256_div_ps(period, rate8);
    const auto t = _mm256_ceil_ps(
      _mm256_mul_ps(_mm256_sub_ps(sample, one), period));
    const auto current = _mm256_floor_ps(
      _mm256_div_ps(_mm256_sub_ps(now, gap), gap));
    const auto prev = _mm256_floor_ps(
      _mm256_div_ps(_mm256_sub_ps(t, gap), gap));
    const auto prior = _mm256_and_ps(
      _mm256_cmp_ps(sample, one, _CMP_GT_OQ), prev);
    const auto diff = _mm256_max_ps(zero, _mm256_sub_ps(current, prior));
    const auto count = _mm256_cvttps_epi32(diff);
    const auto shorts = _mm_packs_epi32(_mm256_castsi256_si128(count),
      _mm256_extracti128_si256(count, 1));
    const auto packed = _mm_packus_epi16(shorts, shorts);
    std::memcpy(counts + i, &packed, 8);
  }
  return i;
}
#endif

inline void umap_pack_due(const std::uint64_t* words, int n, float maximum,
                          int rate, int epoch, unsigned char* ids,
                          unsigned char* counts) {
  int i = 0;
#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
  if (__builtin_cpu_supports("avx2"))
    i = umap_pack_vectors(words, n, maximum, rate, epoch, ids, counts);
#endif
  for (; i < n; ++i) {
    const auto bits = std::uint32_t(words[i] >> 32);
    float weight;
    std::memcpy(&weight, &bits, sizeof(weight));
    const auto pair = std::uint32_t(words[i]);
    std::memcpy(ids + 4 * i, &pair, sizeof(pair));
    counts[i] = umap_due_negatives(weight, maximum, rate, epoch);
  }
}

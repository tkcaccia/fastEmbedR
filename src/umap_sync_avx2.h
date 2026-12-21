#pragma once

// Included inside the synchronized CPU implementation namespace.
#define FASTEMBEDR_SYNC_AVX2_TARGET __attribute__((target("avx2,no-fma")))

namespace sync_avx2 {

inline bool supported() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
}

inline bool numeric_policy(double a, double b, int dimensions,
                           std::uint64_t vertices) {
    constexpr auto cap = static_cast<std::uint64_t>(PTRDIFF_MAX) /
        (3u * sizeof(float));
    return std::isfinite(a) && a > 0.0 && b > 0.0 && b < 1.0 &&
        (dimensions == 2 || dimensions == 3) && vertices <= cap &&
        vertices > 0 && std::fegetround() == FE_TONEAREST;
}

inline double fractional_power(double distance, double b) {
    std::uint64_t bits;
    std::memcpy(&bits, &distance, sizeof(bits));
    constexpr double bias = 1072632447.0;
    const auto high = static_cast<double>(
        static_cast<std::uint32_t>(bits >> 32));
    bits = static_cast<std::uint64_t>(b * (high - bias) + bias) << 32;
    std::memcpy(&distance, &bits, sizeof(bits));
    return distance;
}

template <int Dimensions>
bool scalar_gradient(const float* row, const float* neighbor,
    double a, double b, double gamma, double alpha, double (&out)[3]) {
    double difference[Dimensions];
    double distance = 0.0;
    for (int axis = 0; axis < Dimensions; ++axis) {
        difference[axis] = row[axis] - neighbor[axis];
        distance += difference[axis] * difference[axis];
    }
    if (distance <= 0.0) return false;
    const double power = std::isfinite(distance) ?
        fractional_power(distance, b) : fastembedr_umap_pow(distance, b);
    const double coefficient = massive_umap_l2_coefficient(
        2.0 * gamma * b / ((0.001 + distance) * (a * power + 1.0)),
        distance, 4.0);
    for (int axis = 0; axis < Dimensions; ++axis)
        out[axis] = alpha * (coefficient * difference[axis]);
    return true;
}

template <int Dimensions>
int scalar_negatives(const float* layout, std::uint64_t head,
    int dimensions, double a, double b, double gamma, double alpha,
    double scale, int negatives, std::uint64_t vertices, int seed,
    int epoch, std::uint64_t first, std::int64_t (&channels)[3],
    const std::uint64_t* prefetched) {
    (void)dimensions;
    const float* row = layout + head * Dimensions;
    int sampled = 0;
    for (int draw = 0; draw < negatives; ++draw) {
        const auto other = prefetched ? prefetched[draw] :
            fastembedr_umap_negative_vertex(vertices, seed, epoch, first, draw);
        if (other == head) continue;
        ++sampled;
        double gradient[3]{};
        if (!scalar_gradient<Dimensions>(row, layout + other * Dimensions,
                                        a, b, gamma, alpha, gradient))
            continue;
        for (int axis = 0; axis < Dimensions; ++axis)
            channels[axis] += massive_umap_fixed_delta(gradient[axis], scale);
    }
    return sampled;
}


struct LaneGradients {
    alignas(32) double gradients[3][4];
    unsigned due;
    bool admitted;
};

FASTEMBEDR_SYNC_AVX2_TARGET inline __m256d pow4(__m256d distance, double b) {
    constexpr double bias = 1072632447.0;
    const __m256i high = _mm256_srli_epi64(_mm256_castpd_si256(distance), 32);
    const __m128i lo = _mm_shuffle_epi32(_mm256_castsi256_si128(high),
                                        _MM_SHUFFLE(2, 0, 2, 0));
    const __m128i hi = _mm_shuffle_epi32(_mm256_extracti128_si256(high, 1),
                                        _MM_SHUFFLE(2, 0, 2, 0));
    const __m128i packed = _mm_unpacklo_epi64(lo, hi);
    // Positive finite binary64 high words fit in signed int32.
    const __m256d word = _mm256_cvtepi32_pd(packed);
    const __m256d interp = _mm256_add_pd(
        _mm256_mul_pd(_mm256_set1_pd(b), _mm256_sub_pd(word,
            _mm256_set1_pd(bias))), _mm256_set1_pd(bias));
    const __m256i output = _mm256_slli_epi64(
        _mm256_cvtepu32_epi64(_mm256_cvttpd_epi32(interp)), 32);
    return _mm256_castsi256_pd(output);
}

template <int Dimensions>
FASTEMBEDR_SYNC_AVX2_TARGET inline LaneGradients gradients4(const float* layout,
    const float* row, const std::uint64_t (&ids)[4], double a, double b,
    double gamma, double alpha) {
    const std::uint64_t base[4] = {ids[0] * Dimensions, ids[1] * Dimensions,
                                  ids[2] * Dimensions, ids[3] * Dimensions};
    __m256d difference[Dimensions];
    __m256d distance = _mm256_setzero_pd();
    for (int axis = 0; axis < Dimensions; ++axis) {
        const __m128 nearby = _mm_setr_ps(
            layout[base[0] + axis], layout[base[1] + axis],
            layout[base[2] + axis], layout[base[3] + axis]);
        difference[axis] =
            _mm256_cvtps_pd(_mm_sub_ps(_mm_set1_ps(row[axis]), nearby));
        distance = _mm256_add_pd(distance,
            _mm256_mul_pd(difference[axis], difference[axis]));
    }
    LaneGradients result{};
    const auto finite = _mm256_cmp_pd(distance,
        _mm256_set1_pd(std::numeric_limits<double>::max()), _CMP_LE_OQ);
    if (_mm256_movemask_pd(finite) != 15) return result;
    result.admitted = true;
    result.due = static_cast<unsigned>(_mm256_movemask_pd(
        _mm256_cmp_pd(distance, _mm256_setzero_pd(), _CMP_GT_OQ)));
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d power = pow4(distance, b);
    const __m256d denominator = _mm256_mul_pd(
        _mm256_add_pd(_mm256_set1_pd(.001), distance),
        _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(a), power), one));
    __m256d coefficient = _mm256_div_pd(_mm256_set1_pd(2.0 * gamma * b),
                                        denominator);
    const __m256d norm_squared = _mm256_mul_pd(
        _mm256_mul_pd(coefficient, coefficient), distance);
    const __m256d sign = _mm256_set1_pd(-0.0);
    const auto finite_coeff = _mm256_cmp_pd(_mm256_andnot_pd(sign, coefficient),
        _mm256_set1_pd(std::numeric_limits<double>::max()), _CMP_LE_OQ);
    const auto clipping = _mm256_and_pd(finite_coeff,
        _mm256_cmp_pd(norm_squared, _mm256_set1_pd(16.0), _CMP_GT_OQ));
    if (_mm256_movemask_pd(clipping)) {
        const __m256d need = _mm256_blendv_pd(one, distance, clipping);
        const __m256d clip = _mm256_div_pd(_mm256_set1_pd(4.0),
                                         _mm256_sqrt_pd(need));
        coefficient = _mm256_blendv_pd(coefficient,
            _mm256_or_pd(clip, _mm256_and_pd(sign, coefficient)), clipping);
    }
    for (int axis = 0; axis < Dimensions; ++axis) {
        _mm256_store_pd(result.gradients[axis], _mm256_mul_pd(
            _mm256_set1_pd(alpha), _mm256_mul_pd(coefficient,
                                                difference[axis])));
    }
    return result;
}

// Round each contribution away from zero at exact half-integers, just
// like llround. Four integral terms of magnitude <= 2^50 sum exactly in
// binary64. Larger or nonfinite terms use the checked scalar conversion.
FASTEMBEDR_SYNC_AVX2_TARGET inline std::int64_t fixed_sum4(
    const double* values, double scale) {
    const auto x = _mm256_mul_pd(_mm256_load_pd(values), _mm256_set1_pd(scale));
    const auto sign = _mm256_set1_pd(-0.0);
    const auto mag = _mm256_andnot_pd(sign, x);
    const auto safe = _mm256_cmp_pd(mag, _mm256_set1_pd(0x1p50), _CMP_LE_OQ);
    if (_mm256_movemask_pd(safe) != 15) {
        std::int64_t sum = 0;
        for (int i = 0; i < 4; ++i)
            sum += massive_umap_fixed_delta(values[i], scale);
        return sum;
    }
    const auto whole = _mm256_floor_pd(mag);
    const auto up = _mm256_cmp_pd(_mm256_sub_pd(mag, whole),
                                  _mm256_set1_pd(0.5), _CMP_GE_OQ);
    const auto rounded = _mm256_or_pd(_mm256_and_pd(x, sign),
        _mm256_add_pd(whole, _mm256_and_pd(up, _mm256_set1_pd(1.0))));
    const auto pair = _mm_add_pd(_mm256_castpd256_pd128(rounded),
                                 _mm256_extractf128_pd(rounded, 1));
    return static_cast<std::int64_t>(_mm_cvtsd_f64(
        _mm_add_sd(pair, _mm_unpackhi_pd(pair, pair))));
}

template <int Dimensions>
FASTEMBEDR_SYNC_AVX2_TARGET int avx_negatives(const float* layout,
    std::uint64_t head, int dimensions, double a, double b, double gamma,
    double alpha,
    double scale, int negatives, std::uint64_t vertices, int seed,
    int epoch, std::uint64_t first, std::int64_t (&channels)[3],
    const std::uint64_t* prefetched,
    std::uint64_t& vector_batches) {
    const float* row = layout + head * Dimensions;
    int sampled = 0;
    auto id = [&](int draw) {
        return prefetched ? prefetched[draw] :
            fastembedr_umap_negative_vertex(vertices, seed, epoch, first, draw);
    };
    int draw = 0;
    for (; negatives - draw >= 4; draw += 4) {
        const std::uint64_t ids[4] = {
            id(draw), id(draw + 1), id(draw + 2), id(draw + 3)};
        const auto group = gradients4<Dimensions>(
            layout, row, ids, a, b, gamma, alpha);
        if (!group.admitted) {
            sampled += massive_umap_pair_negatives(layout, head, dimensions,
                a, b, gamma, alpha, scale, 4, vertices, seed, epoch, first,
                channels, ids);
            continue;
        }
        // Positive distances exclude self-samples, even for tied rows.
        if (group.due == 15) {
            for (int axis = 0; axis < Dimensions; ++axis)
                channels[axis] += fixed_sum4(group.gradients[axis], scale);
            sampled += 4;
            ++vector_batches;
            continue;
        }
        bool applied = false;
        for (unsigned lane = 0; lane < 4; ++lane) {
            if (ids[lane] == head) continue;
            ++sampled;
            if (!(group.due & (1u << lane))) continue;
            applied = true;
            for (int axis = 0; axis < Dimensions; ++axis)
                channels[axis] += massive_umap_fixed_delta(
                    group.gradients[axis][lane], scale);
        }
        vector_batches += applied;
    }
    if (draw < negatives) {
        std::uint64_t remaining[3];
        for (int i = 0; i < negatives - draw; ++i) remaining[i] = id(draw + i);
        sampled += scalar_negatives<Dimensions>(layout, head, dimensions,
            a, b, gamma, alpha, scale, negatives - draw, vertices, seed,
            epoch, first, channels, remaining);
    }
    return sampled;
}


using Kernel = decltype(&avx_negatives<2>);

inline Kernel select(double a, double b, int dimensions,
                     std::uint64_t vertices) {
    if (!numeric_policy(a, b, dimensions, vertices) || !supported())
        return nullptr;
    return dimensions == 2 ? avx_negatives<2> : avx_negatives<3>;
}

} // namespace sync_avx2

#undef FASTEMBEDR_SYNC_AVX2_TARGET

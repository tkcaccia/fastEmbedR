/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace resident_umap {
using Count = std::uint64_t;
using Id = std::uint32_t;
constexpr Count exact_integer_limit = 9007199254740991ULL;

inline Id float_bits(float value) {
    Id bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

inline float bits_float(Id bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline unsigned width(Count value) {
    unsigned bits = 0;
    for (; value; value >>= 1) ++bits;
    return bits;
}

inline Count mask(unsigned bits) {
    return bits == 64 ? std::numeric_limits<Count>::max() :
        (Count(1) << bits) - 1;
}

struct WeightedRows {
    std::vector<Count> offsets, pairs;
};

template<class Vertex>
class PairCodec {
    const unsigned id_bits;
    const unsigned raw_id_bits;
    const Count index_mask;
    unsigned packed_bits = 0, rank_shift = 0;
    Count weight_mask = 0, rank_mask_ = 0;
    Id first_weight = 0;
    static constexpr bool wide = sizeof(Vertex) == 8;
    static constexpr Id signed_zero = 0x80000000u, escape = 0x3fffffffu;

public:
    explicit PairCodec(Count rows)
        : id_bits(width(rows ? rows - 1 : 0)),
          raw_id_bits(wide ? id_bits : 32),
          index_mask(mask(id_bits)) {}

    bool raw_split() const { return wide && raw_id_bits > 34; }
    bool active_split() const { return wide && rank_shift > 64; }
    bool dense_ranks() const { return wide && rank_shift >= 64; }
    Count rank_mask() const { return rank_mask_; }

    // Nonnegative float32 weights through one use 30 bits.
    Count raw(Vertex target, Id weight) const {
        if constexpr (wide) {
            if (raw_split()) return target;
            if (weight == signed_zero) weight = escape;
        }
        return Count(target) | (Count(weight) << raw_id_bits);
    }

    Vertex raw_target(Count word) const {
        if constexpr (wide) return static_cast<Vertex>(word & index_mask);
        return static_cast<Vertex>(word);
    }

    Id raw_weight(Count word) const {
        const auto bits = static_cast<Id>(word >> raw_id_bits);
        if constexpr (wide) return bits == escape ? signed_zero : bits;
        return bits;
    }

    void activate(Id first, Id last) {
        first_weight = first;
        packed_bits = width(last - first);
        rank_shift = id_bits + packed_bits;
        weight_mask = mask(packed_bits);
        rank_mask_ = rank_shift < 64 ? mask(64 - rank_shift) : 0;
    }

    Count active(Vertex target, Id weight, Count rank) const {
        if (active_split()) return target;
        const Count word = Count(target) | (Count(weight - first_weight)
                                             << id_bits);
        return dense_ranks() ? word :
            word | (std::min(rank, rank_mask_) << rank_shift);
    }

    Vertex active_target(Count word) const {
        return static_cast<Vertex>(word & index_mask);
    }

    float active_weight(Count word) const {
        return bits_float(first_weight + ((word >> id_bits) & weight_mask));
    }

    Count inline_rank(Count word) const { return word >> rank_shift; }
};

template<class Vertex>
class ResidentPairsT {
    Count n;
    PairCodec<Vertex> codec;
    std::vector<Count> offsets;
    std::vector<Count> pairs;
    std::vector<Id> separate_weights;
    std::vector<Count> active_base, overflow_pos;
    std::vector<Vertex> lower_count, overflow_rank;
    float max_weight = 0;
    Count original_edges, preload_peak = 0, packing_peak = 0;
    bool packed = false;

    Id raw_bits(Count pos) const {
        return codec.raw_split() ? separate_weights[pos] :
                                   codec.raw_weight(pairs[pos]);
    }

public:
    using vertex_type = Vertex;

    // The resident KNN builder hands off sorted upper rows without a copy.
    ResidentPairsT(WeightedRows&& graph, float maximum, Count peak)
        : n(graph.offsets.size() - 1), codec(n),
          offsets(std::move(graph.offsets)), pairs(std::move(graph.pairs)),
          max_weight(maximum), original_edges(pairs.size() * 2),
          preload_peak(peak) {
        if (n < 2 || !maximum || offsets.back() != pairs.size() ||
            n > std::numeric_limits<Id>::max() || codec.raw_split())
            throw std::runtime_error("Invalid resident UMAP pair handoff");
    }

    // The caller owns a bounded CSR reader and releases it after this call.
    template<class Visit>
    ResidentPairsT(Count rows, Count arcs, Count reader_bytes,
                   Count fit_workspace, Count spectral_workspace,
                   double memory_limit, Visit visit)
        : n(rows), codec(rows), original_edges(arcs) {
        if (rows < 2 || rows > exact_integer_limit ||
            rows > std::numeric_limits<Vertex>::max() ||
            !arcs || arcs % 2 || arcs > exact_integer_limit ||
            rows + 1 > offsets.max_size() || arcs / 2 > pairs.max_size() ||
            (codec.raw_split() && arcs / 2 > separate_weights.max_size()))
            throw std::runtime_error("Invalid resident UMAP CSR extent");
        const Count base = arcs / 2 * (codec.raw_split() ? 12 : 8) +
            (rows + 1) * 8;
        preload_peak = base + reader_bytes + rows * 8;
        const Count fit_minimum = base + (rows + 1) * 8 +
            rows * sizeof(Vertex) + fit_workspace;
        if (std::max(preload_peak, fit_minimum) > memory_limit)
            throw std::runtime_error("Resident UMAP graph exceeds RAM budget");
        if (base + spectral_workspace > memory_limit)
            throw std::runtime_error("Resident UMAP spectral initialization "
                                     "exceeds RAM budget");
        offsets.resize(rows + 1);
        pairs.reserve(arcs / 2);
        if (codec.raw_split()) separate_weights.reserve(arcs / 2);
        std::vector<Count> cursor(rows);
        Count current = 0, last_target = rows;
        visit([&](Count source, Count target, float weight) {
            if (source < current || source >= rows || target >= rows ||
                source == target)
                throw std::runtime_error("Invalid reciprocal CSR record");
            while (current < source) {
                offsets[++current] = pairs.size();
                cursor[current] = pairs.size();
                last_target = rows;
            }
            if (last_target != rows && last_target >= target)
                throw std::runtime_error("Reciprocal CSR rows must be sorted");
            last_target = target;
            const auto raw = float_bits(weight);
            if (target > source) {
                if (pairs.size() == arcs / 2)
                    throw std::runtime_error("Too many upper edge records");
                pairs.push_back(codec.raw(static_cast<Vertex>(target), raw));
                if (codec.raw_split()) separate_weights.push_back(raw);
                max_weight = std::max(max_weight, weight);
            } else {
                Count& match = cursor[target];
                if (match == offsets[target + 1] ||
                    pairs[match] != codec.raw(static_cast<Vertex>(source), raw)
                    || (codec.raw_split() && separate_weights[match] != raw))
                    throw std::runtime_error(
                        "Reciprocal edge or weight differs");
                ++match;
            }
        });
        while (current < rows) {
            offsets[++current] = pairs.size();
            if (current < rows) cursor[current] = pairs.size();
        }
        for (Count row = 0; row < rows; ++row)
            if (cursor[row] != offsets[row + 1])
                throw std::runtime_error("Missing reciprocal edge");
        if (pairs.size() != arcs / 2 || !(max_weight > 0))
            throw std::runtime_error("Invalid reciprocal CSR weights or count");
    }

    Count vertices() const { return n; }
    Count edges() const { return original_edges; }
    float maximum() const { return max_weight; }
    Count pair_bytes() const {
        return pairs.capacity() * sizeof(Count) +
            separate_weights.capacity() * sizeof(Id);
    }
    Count metadata_bytes() const {
        return (offsets.capacity() + active_base.capacity() +
            overflow_pos.capacity()) * sizeof(Count) +
            (lower_count.capacity() + overflow_rank.capacity()) *
                sizeof(Vertex);
    }
    Count retained_bytes() const { return pair_bytes() + metadata_bytes(); }
    Count preload_bytes() const { return preload_peak; }
    Count pack_bytes() const { return packing_peak; }
    Count active_pairs() const { return pairs.size(); }
    Count overflows() const { return overflow_rank.size(); }
    bool dense_ranks() const { return codec.dense_ranks(); }

    bool weighted_words_inline() const { return !codec.raw_split(); }

    const std::vector<Count>& weighted_offsets() const { return offsets; }

    WeightedRows move_weighted() {
        if (packed || !weighted_words_inline())
            throw std::logic_error("Weighted graph has no inline weights");
        return {std::move(offsets), std::move(pairs)};
    }

    void restore_weighted(WeightedRows&& rows) {
        if (packed || !weighted_words_inline() || !pairs.empty() ||
            rows.offsets.size() != n + 1 ||
            rows.pairs.size() != original_edges / 2)
            throw std::logic_error("Invalid resident weighted graph restore");
        offsets = std::move(rows.offsets);
        pairs = std::move(rows.pairs);
    }

    template<class Fn, class Interrupt>
    void visit_weighted(Fn consume, Interrupt interrupt) const {
        if (packed)
            throw std::logic_error("Weighted graph was already packed");
        for (Count row = 0; row < n; ++row) {
            for (Count pos = offsets[row]; pos < offsets[row + 1]; ++pos) {
                if ((pos & 0xfffff) == 0) interrupt();
                consume(static_cast<Vertex>(row), codec.raw_target(pairs[pos]),
                        bits_float(raw_bits(pos)));
            }
        }
    }

    template<class Interrupt>
    void pack_active(int epochs, Count fit_workspace, double memory_limit,
                     Interrupt interrupt) {
        if (packed || epochs < 2)
            throw std::invalid_argument("Invalid resident UMAP schedule");
        const double threshold = static_cast<double>(max_weight) / epochs;
        auto first_weight = float_bits(static_cast<float>(threshold));
        if (bits_float(first_weight) < threshold) ++first_weight;
        codec.activate(first_weight, float_bits(max_weight));

        active_base.assign(n + 1, 0);
        lower_count.assign(n, 0);
        Count overflow_count = 0;
        visit_weighted([&](Vertex a, Vertex b, float weight) {
            if (weight < threshold) return;
            ++active_base[Count(a) + 1];
            ++active_base[Count(b) + 1];
            if (lower_count[b]++ >= codec.rank_mask()) ++overflow_count;
        }, interrupt);
        const bool dense = codec.dense_ranks();
        const auto spill_bytes = sizeof(Vertex) + (dense ? 0 : sizeof(Count));
        packing_peak = retained_bytes() + fit_workspace +
            overflow_count * spill_bytes;
        if (packing_peak > memory_limit ||
            overflow_count > overflow_rank.max_size() ||
            (!dense && overflow_count > overflow_pos.max_size()))
            throw std::runtime_error(
                "Resident UMAP rank overflow exceeds RAM budget");
        for (Count i = 1; i <= n; ++i) {
            if ((i & 0xfffff) == 0) interrupt();
            active_base[i] += active_base[i - 1];
        }
        std::fill(lower_count.begin(), lower_count.end(), 0);
        if (!dense) overflow_pos.reserve(overflow_count);
        overflow_rank.reserve(overflow_count);

        Count output = 0, begin = 0;
        for (Count a = 0; a < n; ++a) {
            const Count end = offsets[a + 1];
            offsets[a] = output;
            for (Count pos = begin; pos < end; ++pos) {
                if ((pos & 0xfffff) == 0) interrupt();
                const auto raw = raw_bits(pos);
                if (bits_float(raw) < threshold) continue;
                const Vertex b = codec.raw_target(pairs[pos]);
                const Count rank = lower_count[b]++;
                if (rank >= codec.rank_mask()) {
                    if (!dense) overflow_pos.push_back(output);
                    overflow_rank.push_back(static_cast<Vertex>(rank));
                }
                pairs[output] = codec.active(b, raw, rank);
                if (codec.active_split()) separate_weights[output] = raw;
                ++output;
            }
            begin = end;
        }
        offsets[n] = output;
        pairs.resize(output);
        if (codec.active_split()) separate_weights.resize(output);
        else std::vector<Id>().swap(separate_weights);
        packed = true;
    }

    template<class Schedule, class Fn>
    void visit_active(Count first, Count end, Schedule due, Fn consume) const {
        if (!packed || first > end || end > n)
            throw std::invalid_argument("Invalid active graph slice");
        Count overflow = std::lower_bound(overflow_pos.begin(),
            overflow_pos.end(), offsets[first]) - overflow_pos.begin();
        for (Count a = first; a < end; ++a) {
            Count forward = active_base[a] + lower_count[a];
            for (Count pos = offsets[a]; pos < offsets[a + 1]; ++pos) {
                const Count word = pairs[pos];
                const Vertex b = codec.active_target(word);
                Count rank;
                if (codec.dense_ranks()) rank = overflow_rank[pos];
                else {
                    rank = codec.inline_rank(word);
                    if (rank == codec.rank_mask()) {
                        if (overflow >= overflow_pos.size() ||
                            overflow_pos[overflow] != pos)
                            throw std::logic_error(
                                "Missing packed reciprocal rank");
                        rank = overflow_rank[overflow++];
                    }
                }
                const float weight = codec.active_split() ?
                    bits_float(separate_weights[pos]) :
                    codec.active_weight(word);
                // Only a scheduled edge needs the remote row offset.
                const int draws = due(weight);
                if (draws >= 0)
                    consume(static_cast<Vertex>(a), b, draws, forward,
                            active_base[b] + rank);
                ++forward;
            }
        }
    }
};

using ResidentPairs = ResidentPairsT<Id>;
using WideResidentPairs = ResidentPairsT<Count>;

template<class Graph> struct is_resident : std::false_type {};
template<class Vertex>
struct is_resident<ResidentPairsT<Vertex>> : std::true_type {};

}  // namespace resident_umap

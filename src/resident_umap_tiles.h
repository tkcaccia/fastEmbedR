/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <atomic>
#include <exception>
#include <mutex>
#include <thread>

#include "parallel_executor.h"
#include "resident_umap_pairs.h"

namespace resident_umap {

constexpr Count max_spectral_tile_rows = Count(1) << 16;

struct SpectralTiles {
    Count rows, width, tiles, groups, pairs, stripe;
    int stripe_workers;

    template<class Vertex>
    SpectralTiles(const ResidentPairsT<Vertex>& graph, int workers)
        : rows(graph.vertices()), pairs(graph.active_pairs()), stripe(0) {
        const Count stripes = Count(workers) * 16;
        width = std::clamp(1 + (rows - 1) / stripes,
                           Count(512), max_spectral_tile_rows);
        tiles = 1 + (rows - 1) / width;
        groups = triangular(tiles);
        const auto& offsets = graph.weighted_offsets();
        for (Count first = 0; first < rows; first += width) {
            const auto last = std::min(rows, first + width);
            stripe = std::max(stripe, offsets[last] - offsets[first]);
        }
        // Scratch arrays share the space normally occupied by one
        // spectral column. A single large stripe is budgeted separately.
        const Count slots = rows / (stripe + std::max(tiles, width));
        stripe_workers = static_cast<int>(std::clamp<Count>(slots, 1,
            std::min<Count>(workers, tiles)));
    }

    static Count triangular(Count n) {
        // Inline raw weights permit at most 34 vertex bits.
        return n * (n + 1) / 2;
    }

    Count index(Count low, Count high) const {
        return groups - triangular(tiles - low) + (high - low);
    }

    Count graph_bytes() const { return 8 * (pairs + groups + 1); }

    Count peak(int basis, int products, int dimensions, Count reserve) const {
        const Count spectral = rows * 8 * (basis + products + 1);
        const Count handoff = 8 * (rows + 1 + stripe + tiles + width) +
            4 * rows * dimensions;
        return graph_bytes() + std::max(spectral, handoff) + reserve;
    }
};

template<class Vertex>
class TiledWeights {
    SpectralTiles shape;
    PairCodec<Vertex> codec;
    std::vector<Count> starts, pairs;

    template<class Apply>
    void visit_tile(Count low, Count high, const Apply& apply) const {
        const Count a0 = low * shape.width, b0 = high * shape.width;
        const Count group = shape.index(low, high);
        for (Count pos = starts[group]; pos < starts[group + 1]; ++pos) {
            const Count word = pairs[pos];
            const auto a = a0 + static_cast<std::uint16_t>(word);
            const auto b = b0 + static_cast<std::uint16_t>(word >> 16);
            apply(a, b, bits_float(static_cast<Id>(word >> 32)));
        }
    }

    template<class Work, class Interrupt>
    void regroup(Count size, Work block, Interrupt interrupt) {
        ParallelExecutor team(shape.stripe_workers);
        auto task = [&](auto, auto, int rank) {
            std::vector<Count> cursor(size), scratch(shape.stripe);
            for (Count low = rank; low < shape.tiles;
                 low += shape.stripe_workers) {
                block(low, cursor, scratch);
                if (!rank) interrupt();
            }
        };
        team.run(shape.stripe_workers, shape.stripe_workers, task);
    }

public:
    // Source CSR has already passed the exact reciprocal audit.
    // Each worker stably regroups a disjoint stripe in place.
    template<class Interrupt>
    TiledWeights(SpectralTiles spec, WeightedRows raw, Interrupt interrupt)
        : shape(spec), codec(spec.rows), starts(spec.groups + 1),
          pairs(std::move(raw.pairs)) {
        starts.back() = shape.pairs;
        regroup(shape.tiles, [&](Count low, auto& cursor, auto& scratch) {
            const Count first = low * shape.width;
            const Count last = std::min(shape.rows, first + shape.width);
            const Count begin = raw.offsets[first], end = raw.offsets[last];
            const Count group0 = shape.index(low, low);
            for (Count pos = begin; pos < end; ++pos) {
                const Count high = codec.raw_target(pairs[pos]) / shape.width;
                ++starts[group0 + (high - low)];
            }
            Count offset = begin;
            for (Count high = low; high < shape.tiles; ++high) {
                const Count group = group0 + (high - low);
                cursor[high] = offset - begin;
                offset += std::exchange(starts[group], offset);
            }
            for (Count a = first; a < last; ++a) {
                for (Count pos = raw.offsets[a]; pos < raw.offsets[a + 1];
                     ++pos) {
                    const Count word = pairs[pos];
                    const Count target = codec.raw_target(word);
                    const Count high = target / shape.width;
                    const Count local = target % shape.width;
                    scratch[cursor[high]++] =
                        (Count(codec.raw_weight(word)) << 32) |
                        (local << 16) | (a - first);
                }
            }
            std::copy_n(scratch.begin(), end - begin, pairs.begin() + begin);
        }, interrupt);
    }

    template<class Interrupt>
    WeightedRows restore(Interrupt interrupt) && {
        std::vector<Count> rows(shape.rows + 1);
        rows.back() = shape.pairs;
        regroup(shape.width, [&](Count low, auto& cursor, auto& scratch) {
            const Count first = low * shape.width;
            const Count rows_here = std::min(shape.rows - first, shape.width);
            const Count group0 = shape.index(low, low);
            const Count begin = starts[group0];
            const Count end = starts[group0 + (shape.tiles - low)];
            for (Count pos = begin; pos < end; ++pos)
                ++rows[first + static_cast<std::uint16_t>(pairs[pos])];
            Count offset = begin;
            for (Count row = 0; row < rows_here; ++row) {
                cursor[row] = offset - begin;
                offset += std::exchange(rows[first + row], offset);
            }
            for (Count high = low; high < shape.tiles; ++high) {
                const Count group = group0 + (high - low);
                const Count base = high * shape.width;
                for (Count pos = starts[group]; pos < starts[group + 1];
                     ++pos) {
                    const auto word = pairs[pos];
                    const auto a = static_cast<std::uint16_t>(word);
                    const auto b = static_cast<std::uint16_t>(word >> 16);
                    scratch[cursor[a]++] = codec.raw(
                        static_cast<Vertex>(base + b),
                        static_cast<Id>(word >> 32));
                }
            }
            std::copy_n(scratch.begin(), end - begin, pairs.begin() + begin);
        }, interrupt);
        return {std::move(rows), std::move(pairs)};
    }

    template<class Apply, class Interrupt>
    void visit(int workers, const Apply& apply, Interrupt interrupt) const {
        // Tile (a,b) depends only on (a,b-1) and (a-1,b). The first
        // dependency is local, the second is published by the preceding
        // lane. Each endpoint still visits its neighbors in CSR order.
        struct alignas(64) Lane {
            std::atomic<Count> next{0};
        };
        std::vector<Lane> lanes(workers);
        std::atomic<bool> stop{false};
        std::exception_ptr failure;
        std::mutex lock;
        const auto cancel = [&] {
            std::lock_guard<std::mutex> hold(lock);
            if (!failure) failure = std::current_exception();
            stop.store(true);
        };
        const auto task = [&](int rank) {
            try {
                const auto& prior = lanes[(rank + workers - 1) % workers];
                for (Count a = rank; a < shape.tiles; a += workers) {
                    Count group = shape.index(a, a);
                    Count needed = a ? shape.index(a - 1, a) + 1 : 0;
                    for (Count b = a; b < shape.tiles; ++b) {
                        if (stop.load(std::memory_order_relaxed)) return;
                        if (rank == 0 && ((b - a) & 255) == 0) interrupt();
                        if (a) {
                            unsigned polls = 0;
                            while (prior.next.load(std::memory_order_acquire)
                                   < needed) {
                                if (stop.load()) return;
                                if (!(++polls & 127u))
                                    std::this_thread::yield();
                            }
                            ++needed;
                        }
                        visit_tile(a, b, apply);
                        lanes[rank].next.store(++group,
                                               std::memory_order_release);
                    }
                }
            } catch (...) {
                cancel();
            }
        };
        std::vector<std::thread> team;
        team.reserve(workers - 1);
        try {
            for (int i = 1; i < workers; ++i) team.emplace_back(task, i);
            task(0);
        } catch (...) {
            cancel();
        }
        for (auto& worker : team) worker.join();
        if (failure) std::rethrow_exception(failure);
    }
};

}

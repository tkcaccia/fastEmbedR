/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

#include "resident_umap_pairs.h"

namespace resident_umap {

constexpr Count max_spectral_tile_rows = Count(1) << 16;

struct SpectralTiles {
    Count rows, width, tiles, groups, pairs, stripe;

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

class WaveBarrier {
    std::mutex lock;
    std::condition_variable changed;
    const unsigned workers;
    unsigned arrived = 0;
    bool phase = false;
    std::exception_ptr failure;

public:
    explicit WaveBarrier(unsigned count) : workers(count) {}

    bool next() {
        std::unique_lock<std::mutex> hold(lock);
        if (failure) return false;
        const bool previous = phase;
        if (++arrived == workers) {
            arrived = 0;
            phase = !phase;
            changed.notify_all();
        } else {
            changed.wait(hold, [&] { return failure || phase != previous; });
        }
        return !failure;
    }

    void cancel(std::exception_ptr error) {
        std::lock_guard<std::mutex> hold(lock);
        if (!failure) failure = error;
        changed.notify_all();
    }

    void rethrow() const {
        if (failure) std::rethrow_exception(failure);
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

public:
    // Source CSR has already passed the exact reciprocal audit.
    // Stable regrouping rewrites one low-source tile at a time in place.
    template<class Interrupt>
    TiledWeights(SpectralTiles spec, WeightedRows raw, Interrupt interrupt)
        : shape(spec), codec(spec.rows), starts(spec.groups + 1),
          pairs(std::move(raw.pairs)) {
        std::vector<Count> cursor(shape.tiles), scratch(shape.stripe);
        for (Count low = 0; low < shape.tiles; ++low) {
            const Count first = low * shape.width;
            const Count last = std::min(shape.rows, first + shape.width);
            const Count begin = raw.offsets[first], end = raw.offsets[last];
            const Count group0 = shape.index(low, low);
            for (Count pos = begin; pos < end; ++pos) {
                const Count high = codec.raw_target(pairs[pos]) / shape.width;
                ++starts[group0 + (high - low) + 1];
            }
            for (Count high = low; high < shape.tiles; ++high) {
                const Count group = group0 + (high - low);
                cursor[high] = starts[group] - begin;
                starts[group + 1] += starts[group];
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
            interrupt();
        }
    }

    template<class Interrupt>
    WeightedRows restore(Interrupt interrupt) && {
        std::vector<Count> rows(shape.rows + 1);
        std::vector<Count> cursor(shape.width), scratch(shape.stripe);
        for (Count low = 0; low < shape.tiles; ++low) {
            const Count first = low * shape.width;
            const Count rows_here = std::min(shape.rows - first, shape.width);
            const Count group0 = shape.index(low, low);
            const Count begin = starts[group0];
            const Count end = starts[group0 + (shape.tiles - low)];
            for (Count pos = begin; pos < end; ++pos)
                ++rows[first + static_cast<std::uint16_t>(pairs[pos]) + 1];
            for (Count row = 0; row < rows_here; ++row) {
                cursor[row] = rows[first + row] - begin;
                rows[first + row + 1] += rows[first + row];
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
            interrupt();
        }
        return {std::move(rows), std::move(pairs)};
    }

    template<class Apply, class Interrupt>
    void visit(int workers, const Apply& apply, Interrupt interrupt) const {
        WaveBarrier barrier(workers);
        const Count last = shape.tiles - 1;
        // A tile sees other tiles in increasing order as low + high grows.
        // Each wave has exclusive writers for both endpoints of every edge.
        const auto task = [&](int rank) {
            try {
                for (Count wave = 0; wave <= 2 * last; ++wave) {
                    if (rank == 0 && (wave & 15) == 0) interrupt();
                    const Count low = wave > last ? wave - last : 0;
                    const Count length = wave / 2 + 1 - low;
                    const Count from = low + length * rank / workers;
                    const Count to = low + length * (rank + 1) / workers;
                    for (Count a = from; a < to; ++a)
                        visit_tile(a, wave - a, apply);
                    if (!barrier.next()) return;
                }
            } catch (...) {
                barrier.cancel(std::current_exception());
            }
        };
        std::vector<std::thread> team;
        team.reserve(workers - 1);
        try {
            for (int i = 1; i < workers; ++i) team.emplace_back(task, i);
            task(0);
        } catch (...) {
            barrier.cancel(std::current_exception());
        }
        for (auto& worker : team) worker.join();
        barrier.rethrow();
    }
};

}

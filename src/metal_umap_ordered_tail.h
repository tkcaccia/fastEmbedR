/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "metal_umap_tail_actions.h"
#include "parallel_executor.h"
#include "umap_ordered_prefetch.h"

namespace fastembedr_metal_tail {

constexpr unsigned bucket_bits = 18;
constexpr unsigned batch_size = 16384;
constexpr unsigned head_edges = 64;
constexpr unsigned pool_size = batch_size * 8;
constexpr std::uint64_t lookup_budget = 32ULL << 20;

struct Event {
  std::uint64_t head, tail, ordinal;
  unsigned offset, draws;
};

struct Task {
  std::size_t first, last;
  unsigned wave;
};

inline std::uint64_t write_words(std::uint64_t rows) {
  return rows / 64 + (rows % 64 != 0);
}

inline std::uint64_t workspace_bytes(std::uint64_t rows, int workers,
                                     bool use_lookup) {
  return write_words(rows) * sizeof(std::uint64_t) +
    (1ULL << bucket_bits) * sizeof(std::uint32_t) +
    (pool_size + 2ULL * batch_size) * sizeof(std::uint64_t) +
    (5ULL * batch_size + 4) * sizeof(unsigned) +
    batch_size * (sizeof(Event) + sizeof(Task)) +
    (static_cast<std::uint64_t>(workers) << 20) +
    (use_lookup ? lookup_budget : 0);
}

template<class Visit, class Draw, class Attract, class Repulse>
std::pair<std::uint64_t, std::uint64_t> grouped(
    const Visit& visit, const Draw& draw, const Attract& attract,
    const Repulse& repulse, const float* layout, std::uint64_t vertices,
    int dims, int seed, int epochs, int rate, float maximum,
    double learning_rate, int workers) {
  using Count = std::uint64_t;
  using Word = std::uint32_t;
  constexpr Word access_mask = 65535;
  const auto bucket = [](Count row) {
    const auto x = static_cast<Word>(row ^ (row >> 32));
    return (x * 0x9e3779b9u) >> (32 - bucket_bits);
  };
  std::vector<Count> present(write_words(vertices), 0), pool(pool_size);
  std::vector<Word> state(1u << bucket_bits, 0), dirty_buckets;
  std::vector<Count> dirty_words, negative_counts(workers);
  std::vector<Event> pending;
  std::vector<Task> tasks;
  std::vector<unsigned> offsets, cursor, order;
  pending.reserve(batch_size);
  tasks.reserve(batch_size);
  offsets.reserve(batch_size + 2);
  cursor.reserve(batch_size + 2);
  order.reserve(batch_size);
  dirty_words.reserve(2 * batch_size);
  dirty_buckets.reserve(2 * batch_size);
  std::unique_ptr<exact_tail::Actions> actions;
  if (exact_tail::Actions::supported(maximum, epochs, rate))
    actions = std::make_unique<exact_tail::Actions>(
      maximum, epochs, rate, lookup_budget);

  const auto write_bit = [&](Count row) {
    auto& word = present[row / 64];
    if (!word) dirty_words.push_back(row / 64);
    word |= Count(1) << (row % 64);
  };
  const auto may_write = [&](Count row) {
    return (present[row / 64] & (Count(1) << (row % 64))) != 0;
  };
  const auto mark = [&](Word slot, unsigned wave, bool write) {
    const Word old = state[slot];
    if (!old) dirty_buckets.push_back(slot);
    state[slot] = write ? ((wave << 16) | wave) :
      ((old & 0xffff0000u) | std::max(old & access_mask, wave));
  };
  const exact_tail::NarrowRandom random(vertices);
  const double threshold = maximum / epochs;
  ParallelExecutor executor(workers);
  std::pair<Count, Count> counts{};
  for (int epoch = 0; epoch < epochs; ++epoch) {
    const double alpha = learning_rate *
      (1.0 - static_cast<double>(epoch) / epochs);
    const auto epoch_seed = random.epoch_seed(seed, epoch);
    const auto row = actions ? actions->epoch_row(epoch) : nullptr;
    Count ordinal = 0;
    std::size_t pool_next = 0;
    const auto flush = [&] {
      if (pending.empty()) return;
      std::fill(negative_counts.begin(), negative_counts.end(), 0);
      auto generate = [&](std::int64_t from, std::int64_t to, int worker) {
        Count number = 0;
        for (auto i = from; i < to; ++i) {
          const auto& event = pending[i];
          const auto edge_seed = random.edge_seed(epoch_seed, event.ordinal);
          for (unsigned k = 0; k < event.draws; ++k) {
            const Count negative = random.admitted() ?
              random.sample(edge_seed, k) : draw(epoch, event.ordinal, k);
            pool[event.offset + k] = negative;
            number += negative != event.head;
          }
        }
        negative_counts[worker] = number;
      };
      executor.run(pending.size(), workers, generate);
      for (const auto& event : pending) {
        write_bit(event.head);
        write_bit(event.tail);
      }
      unsigned max_wave = 0;
      // Attraction writes both endpoints. Each repulsion reads a sampled
      // row and writes its head. Honor all writes and conflicting reads.
      for (auto& task : tasks) {
        const Count head = pending[task.first].head;
        auto latest = state[bucket(head)] & access_mask;
        for (auto i = task.first; i < task.last; ++i) {
          const auto& event = pending[i];
          latest = std::max(latest, state[bucket(event.tail)] & access_mask);
          for (unsigned k = 0; k < event.draws; ++k) {
            const Count target = pool[event.offset + k];
            if (target != head && may_write(target))
              latest = std::max(latest, state[bucket(target)] >> 16);
          }
        }
        const auto wave = latest + 1;
        task.wave = wave;
        max_wave = std::max(max_wave, wave);
        mark(bucket(head), wave, true);
        for (auto i = task.first; i < task.last; ++i) {
          const auto& event = pending[i];
          mark(bucket(event.tail), wave, true);
          for (unsigned k = 0; k < event.draws; ++k) {
            const Count target = pool[event.offset + k];
            if (target != head && may_write(target))
              mark(bucket(target), wave, false);
          }
        }
      }
      offsets.assign(max_wave + 2, 0);
      for (const auto& task : tasks) ++offsets[task.wave + 1];
      std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
      cursor = offsets;
      order.resize(tasks.size());
      for (unsigned i = 0; i < tasks.size(); ++i)
        order[cursor[tasks[i].wave]++] = i;
      for (unsigned wave = 1; wave <= max_wave; ++wave) {
        const auto first = offsets[wave], end = offsets[wave + 1];
        auto update = [&](std::int64_t from, std::int64_t to, int) {
          for (auto i = first + from; i < first + to; ++i) {
            const auto& task = tasks[order[i]];
            for (auto j = task.first; j < task.last; ++j) {
              const auto& event = pending[j];
              attract(alpha, event.head, event.tail);
              const auto choose = [&](int k) { return pool[event.offset + k]; };
              const auto repel = [&](Count target) {
                if (target != event.head) repulse(alpha, event.head, target);
              };
              fastembedr_umap_ordered_negatives(
                layout, dims, event.draws, true, choose, repel);
            }
          }
        };
        executor.run(end - first, workers, update);
      }
      counts.first += pending.size();
      counts.second += std::accumulate(
        negative_counts.begin(), negative_counts.end(), Count{});
      for (auto entry : dirty_words) present[entry] = 0;
      for (auto entry : dirty_buckets) state[entry] = 0;
      pending.clear();
      tasks.clear();
      dirty_words.clear();
      dirty_buckets.clear();
      pool_next = 0;
    };
    visit([&](Count head, Count tail, float weight) {
      if (!(weight <= maximum))
        throw std::runtime_error("UMAP tail weight exceeds audited maximum.");
      if (weight < threshold) return;
      const Count slot = ordinal++;
      int draws;
      if (actions) draws = actions->lookup(row, weight);
      else {
        const auto period = massive_umap_period(maximum, weight);
        draws = massive_umap_due(epoch, period) ?
          massive_umap_negative_count(epoch, period, rate) : -1;
      }
      if (draws < 0) return;
      if (head >= vertices || tail >= vertices ||
          static_cast<std::size_t>(draws) > pool_size)
        throw std::runtime_error("Invalid grouped UMAP tail event.");
      if (pending.size() == batch_size || pool_next + draws > pool_size)
        flush();
      const auto i = pending.size();
      if (tasks.empty() || pending[tasks.back().first].head != head ||
          i - tasks.back().first == head_edges)
        tasks.push_back({i, i, 0});
      tasks.back().last = i + 1;
      pending.push_back({head, tail, slot, static_cast<unsigned>(pool_next),
                         static_cast<unsigned>(draws)});
      pool_next += draws;
    });
    flush();
  }
  return counts;
}

} // namespace fastembedr_metal_tail

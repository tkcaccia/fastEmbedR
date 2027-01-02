// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#pragma once

// Divide the remaining host budget once across all ranks. Smaller
// tails fit first. Redistribute their unused shares among larger tails.
inline void umap_share_pair_cache(std::vector<std::uint64_t>& tails,
    std::uint64_t words) {
  std::vector<std::size_t> order(tails.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](auto i, auto j) {
    return tails[i] == tails[j] ? i < j : tails[i] < tails[j];
  });
  auto ranks = tails.size();
  for (auto rank : order) {
    tails[rank] = std::min(tails[rank], words / ranks--);
    words -= tails[rank];
  }
}

// An owner consumes a contiguous interval of the reciprocal file. This
// balances physical pairs even when a single cell spans several cards.
// Coordinate ownership is independent and follows the NCCL row partition.
class UmapPairOwner {
  using Count = std::uint64_t;
  using Clock = std::chrono::steady_clock;
  const std::vector<Count>& starts;
  const Count tiles, first, last, capacity;
  std::vector<UmapPairBlock> blocks;
  std::vector<Count> scratch;
  std::unique_ptr<Count[]> host;
  Count host_words = 0, device_end = 0, device_limit = 0;
  Count active = 0, saved = 0;
  std::unique_ptr<UmapPairSchedule> due;

  Count start(Count r) const { return r * (2 * tiles + 1 - r) / 2; }

  // Recreate the same batch boundaries on replay. Only the bounded
  // intra-batch positions are 32-bit. The tile directory stays on host.
  template<class Visit>
  Count walk(Count limit, Visit visit) {
    if (first == last) return 0;
    Count pos = first, used = 0;
    Count cell = std::upper_bound(starts.begin(), starts.end(), pos) -
      starts.begin() - 1;
    Count row = 0, right = tiles;
    while (right - row > 1) {
      const auto mid = (row + right) / 2;
      if (start(mid) <= cell) row = mid;
      else right = mid;
    }
    Count col = row + cell - start(row);
    while (pos < last) {
      const Count begin = pos;
      const bool keep = limit - used >= 24;
      Count room = keep ? std::min(12 * capacity, limit - used) :
        12 * capacity;
      unsigned count = 0;
      while (pos < last && room >= 24 && count < blocks.size() &&
             pos - begin < capacity) {
        while (starts[cell + 1] == pos) {
          ++cell;
          if (++col == tiles) col = ++row;
        }
        const auto end = std::min({last, starts[cell + 1], begin + capacity,
          pos + 4096, pos + (room - 16) / 8});
        blocks[count++] = {unsigned(pos - begin), unsigned(end - pos),
          unsigned(row << 16), unsigned(col << 16)};
        room -= 16 + 8 * (end - pos);
        pos = end;
      }
      const auto bytes = 16ull * count + 8 * (pos - begin);
      visit(begin, unsigned(pos - begin), count, used, keep, bytes);
      if (keep) used += bytes;
    }
    return used;
  }

 public:
  UmapPairOwner(const std::vector<Count>& directory, Count vertices,
      Count rank, Count ranks, Count batch)
      : starts(directory), tiles((vertices + 65535) >> 16),
        first(starts.back() * rank / ranks),
        last(starts.back() * (rank + 1) / ranks),
        capacity(batch), blocks(std::max<Count>(1, batch / 4)),
        scratch(batch) {
    if (batch < 2 || batch > INT_MAX)
      throw std::runtime_error("Invalid CUDA UMAP pair batch size.");
  }

  Count requested_words() {
    return walk(UINT64_MAX, [](auto...) {}) / 8;
  }

  Count plan(Count bytes) {
    device_limit = bytes;
    device_end = first;
    if (bytes) walk(bytes, [&](Count p, unsigned n, unsigned, Count,
                              bool keep, Count) {
      if (keep) device_end = p + n;
    });
    return last - device_end;
  }

  Count device_pairs() const { return device_end - first; }

  void reserve(Count words) {
    host_words = std::min(words, last - device_end);
    if (host_words) host.reset(new Count[host_words]);
  }

  const UmapPairSchedule& schedule() const { return *due; }

  // Counting needs only weights. Read full batches across cell boundaries
  // without constructing the endpoint descriptors used by the second pass.
  Count count_tail(const PositionedGraphFile& file,
                   const umap_due::Table& table) {
    due = std::make_unique<UmapPairSchedule>(table);
    for (Count p = first; p < last;) {
      const Count n = std::min(capacity, last - p);
      file.read_at(8 * p, 8 * n, scratch.data());
      for (Count i = 0; i < n; ++i) due->count(scratch[i]);
      p += n;
    }
    return due->finish_count(device_limit / 8);
  }

  void prepare(const PositionedGraphFile& file,
      const std::filesystem::path& bucket, Count room,
      void* context, int rank, int epoch) {
    auto scan = [&](auto accept) {
      walk(0, [&](Count p, unsigned n, unsigned count, Count, bool, Count) {
        file.read_at(8 * p, 8ull * n, scratch.data());
        for (unsigned i = 0; i < count; ++i) {
          const auto cell = blocks[i];
          for (unsigned j = 0; j < cell.count; ++j) {
            const auto word = scratch[cell.first + j];
            const auto loc = static_cast<unsigned>(word);
            accept(word, cell.a + (loc & 65535u), cell.b + (loc >> 16));
          }
        }
      });
    };
    due->pack(scan, capacity, room, bucket, context, rank, epoch);
  }

  UmapRankProgress epoch(const PositionedGraphFile& file, void* context,
      int rank, int epoch, bool initial, float cutoff, Count update_rows) {
    if (due)
      return due->epoch(context, rank, epoch, initial, blocks, scratch,
                        update_rows);
    UmapRankProgress result;
    const auto began = Clock::now();
    walk(device_limit, [&](Count p, unsigned n, unsigned count, Count offset,
                           bool keep, Count bytes) {
      const Count* data = nullptr;
      if (!keep || initial) {
        const auto local = keep ? 0 : p - device_end;
        const auto held = keep || local >= host_words ? 0 :
          std::min<Count>(n, host_words - local);
        if (initial || held < n) {
          if (held && !initial)
            std::memcpy(scratch.data(), host.get() + local, 8 * held);
          const Count skip = initial ? 0 : held;
          file.read_at(8 * (p + skip), 8 * (n - skip), scratch.data() + skip);
          if (held && initial)
            std::memcpy(host.get() + local, scratch.data(), 8 * held);
          data = scratch.data();
        } else data = host.get() + local;
        if (initial) {
          Count eligible = 0;
          for (unsigned j = 0; j < n; ++j) {
            const auto bits = std::uint32_t(data[j] >> 32);
            float weight;
            std::memcpy(&weight, &bits, 4);
            eligible += weight >= cutoff;
          }
          active += 2 * eligible;
          if (keep) saved += 2 * eligible;
        }
        result.upload += bytes;
        result.pairs += n;
        result.blocks += count;
      }
      const auto started = Clock::now();
      if (fastembedr_massive_umap_multigpu_pairs(context, rank,
            blocks.data(), count, data, n, epoch, offset, keep))
        throw std::runtime_error(fastembedr_cuda_embedding_last_error());
      result.step_seconds += std::chrono::duration<double>(
        Clock::now() - started).count();
    });
    result.graph_seconds = std::max(0., std::chrono::duration<double>(
      Clock::now() - began).count() - result.step_seconds);
    result.visits = active;
    result.retained = saved;
    result.rows = update_rows;
    return result;
  }
};

template<class Scratch>
void umap_prepare_pair_team(std::vector<UmapPairOwner>& owners,
    const PositionedGraphFile& file, const umap_due::Table& table,
    const Scratch& stage, std::uint64_t words, void* context, int epoch) {
  auto run = [&](auto work) {
    if (owners.size() == 1) return work(0);
    std::vector<std::future<void>> pending;
    for (std::size_t r = 0; r < owners.size(); ++r)
      pending.emplace_back(std::async(std::launch::async, work, int(r)));
    for (auto& task : pending) task.get();
  };
  // Inactive pairs need no storage. Share one RAM budget only after
  // counting the exact scheduled tail on every card.
  std::vector<std::uint64_t> tails(owners.size());
  run([&](int r) { tails[r] = owners[r].count_tail(file, table); });
  umap_share_pair_cache(tails, words);
  run([&](int r) {
    owners[r].prepare(file, stage.bucket(r), tails[r], context, r, epoch);
  });
}

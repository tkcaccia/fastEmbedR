// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#pragma once

// The directory and row offsets describe two views of the same pair file.
// A tile receives reversed arcs from earlier tiles, then forward arcs from
// later ones. Within diagonal tiles (a,b), a<b, all incoming a precede b's
// outgoing neighbours. Stable scatter therefore restores sorted CSR order.
namespace umap_pairs {
using Count = std::uint64_t;
using Word = std::uint32_t;
constexpr Count width = 65536;
constexpr Count incidence_slots = 1u << 18;

inline Count directory_bytes(Count rows) {
  if (rows < 2 || rows > INT32_MAX)
    throw std::runtime_error("Unsupported pair graph row count.");
  const Count tiles = (rows + width - 1) / width;
  return 8 * (tiles * (tiles + 1) / 2 + 1);
}

// The process already holds R, the CUDA runtime and any existing cache.
// Keep the original stage budget as an upper bound, and leave headroom
// for transfers, thread startup and output after the cache is allocated.
inline double replay_room(double spare, double limit, double live) {
  // Allow the same 128 MiB runtime margin as the optimizer and one
  // 64 MiB decode window during growth of the parallel buffers.
  constexpr double reserve = (128. + 64.) * 1024 * 1024;
  return std::max(0., std::min(spare, limit - live - reserve));
}

inline double live_bytes() {
#ifdef __APPLE__
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO,
      reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS ||
      count < TASK_VM_INFO_REV1_COUNT)
    throw std::runtime_error("Cannot measure UMAP process memory.");
  return std::max(info.resident_size, info.phys_footprint);
#elif defined(__linux__)
  std::ifstream statm("/proc/self/statm");
  Count total = 0, rss = 0;
  const auto page = sysconf(_SC_PAGESIZE);
  if (page > 0 && (statm >> total >> rss) && rss)
    return static_cast<double>(rss) * page;
#endif
  return 0;
}

inline double process_room(double spare, double limit) {
  if (limit <= 0) return spare;
  const auto live = live_bytes();
  return live ? replay_room(spare, limit, live) : 0;
}

// Both CPU stages already reserve 128 MiB. Allow 64 MiB of that for R
// and keep at least 64 MiB free for thread startup and transient buffers.
inline double cpu_overhead(double live) {
  return std::max(0., live - 64. * 1024 * 1024);
}

// A heap allocator may retain a decoded interval after the spectral
// reader is destroyed. Return those pages before optimization starts.
struct IntervalRelease {
  std::size_t bytes = 0;
  void operator()(Word* p) const {
#if defined(__APPLE__) || defined(__linux__)
    if (bytes) {
      munmap(p, bytes);
      return;
    }
#endif
    delete[] p;
  }
};

class Reader {
  static constexpr Count window = 8u << 20;
  const Count n, arcs, tiles;
  GraphFile& payload;
  GraphFile offsets;
  // Owners share the immutable directory. Each keeps its own file
  // handles, cursors, row window and optional decoded interval.
  struct Directory {
    std::vector<Count> starts, base;
  };
  std::shared_ptr<Directory> index;
  std::vector<Count> cursors;
  Count lanes = 1, extra_bytes = 0, hits = 0, decoded = 0;
  // Scatter each ID and its weight together. Split sequentially only
  // when copying to a consumer or retaining the decoded tile.
  std::vector<Count> ordered;
  Count origin = 0, limit = 0, tail = 0, saved = 0, cache_stop = 0;
  std::unique_ptr<Word[], IntervalRelease> cache;
  std::shared_ptr<Count[]> packed;
  Count packed_end = 0, block_requests = 0;
#ifdef FASTEMBEDR_HAS_CUDA
  std::vector<int> gpu_ends;
  std::unique_ptr<PositionedGraphFile> positioned;
  std::unique_ptr<ParallelExecutor> gather;
  int slot = 0;
  bool pinned = false;
  Count gpu_first = 0, gpu_last = 0, gpu_bytes = 0, gpu_edges = 0;
  Count corner = tiles, resident_pairs = 0;
#endif
  std::unique_ptr<Count[]> staged;
  std::vector<Count> skipped;
  // For sparse block grids each column walk can otherwise trigger a seek
  // per small cell. Keep a bounded sequential window per earlier tile row.
  static constexpr Count ahead = 8192;
  std::unique_ptr<Count[]> lines;
  std::vector<Count> first, last;

  static Count ahead_bytes(Count n, Count arcs) {
    const Count groups = (n + width - 1) / width;
    if (arcs / 2 >= groups * (groups + 1) / 2 * (ahead / 2)) return 0;
    return 8 * groups * (ahead + 2);
  }

  const unsigned char* block(Count lo, Count p, Count size) {
    if (!lines || size >= ahead) {
      block_requests += 8 * size;
      return payload.read(8 * p, 8 * size);
    }
    Count* line = lines.get() + lo * ahead;
    if (p < first[lo] || p + size > last[lo]) {
      const auto end = index->starts[(lo + 1) * (2 * tiles - lo) / 2];
      const auto take = std::min(end - p, ahead);
      check(take >= size);
      block_requests += 8 * take;
      std::memcpy(line, payload.read(8 * p, 8 * take), 8 * take);
      first[lo] = p;
      last[lo] = p + take;
    }
    return reinterpret_cast<const unsigned char*>(line + (p - first[lo]));
  }

  static void check(bool ok) {
    if (!ok) throw std::runtime_error("Corrupt reciprocal UMAP graph.");
  }

  // The pair file is upper triangular. For a group of output tiles,
  // fetch one contiguous strip per earlier tile row and the remainder
  // of each group row. Each pair is staged at most once per group.
  // Only this thread uses the file cursor and read-ahead buffers.
  void stage(Count tile, Count end) {
    Count used = 0;
    for (Count lo = 0; lo < end; ++lo) {
      const Count row = lo * (2 * tiles - lo + 1) / 2;
      const Count left = row + (lo < tile ? tile - lo : 0);
      const Count right = row + (lo < tile ? end : tiles) - lo;
      Count p = std::max(packed_end, index->starts[left]);
      const Count stop = index->starts[right];
      if (p >= stop) continue;
      check(used <= p && stop - p <= ordered.size() - used);
      skipped[lo] = p - used;
      while (p < stop) {
        const Count take = std::min(width, stop - p);
        std::memcpy(staged.get() + used, block(lo, p, take), 8 * take);
        used += take;
        p += take;
      }
    }
  }

  // Each lane writes only its own row range, even for malformed input.
  // Workers read immutable memory. Only the caller touches streams or R.
  template <bool Degree = false>
  void decode(Count tile, const unsigned char* raw, Count* cursor,
              bool batch, double* sums = nullptr, Word* previous = nullptr) {
    const auto& starts = index->starts;
    const auto& base = index->base;
    const Count count = std::min(width, n - tile * width);
    check(read_u64(raw) == base[tile] &&
          read_u64(raw + 8 * count) == base[tile + 1]);
    for (Count i = 0; i < count; ++i) {
      cursor[i] = read_u64(raw + 8 * i);
      check(cursor[i] <= read_u64(raw + 8 * (i + 1)));
    }
    const auto scatter = [&](Count local, Count target, Word bits) {
      check(local < count && target < n);
      const Count p = cursor[local]++;
      check(p < base[tile + 1]);
      if constexpr (Degree) {
        check(target + 1 > previous[local]);
        previous[local] = target + 1;
        float weight;
        std::memcpy(&weight, &bits, sizeof(weight));
        sums[local] += weight;
      } else if (p >= origin && p < limit) {
        ordered[p - origin] = (Count(bits) << 32) | (target + 1);
      }
    };
    for (Count other = 0; other < tiles; ++other) {
      const Count lo = std::min(tile, other), hi = std::max(tile, other);
      const Count cell = lo * (2 * tiles - lo + 1) / 2 + hi - lo;
      for (Count p = starts[cell]; p < starts[cell + 1];) {
        const bool hit = p < packed_end;
        const auto stop = hit ? std::min(packed_end, starts[cell + 1]) :
          starts[cell + 1];
        const Count take = std::min(width, stop - p);
        const auto* data = hit ? packed.get() + p :
          batch ? staged.get() + (p - skipped[lo]) : nullptr;
        const auto* bytes = data ? nullptr : block(lo, p, take);
        for (Count j = 0; j < take; ++j) {
          const Count item = data ? data[j] : read_u64(bytes + 8 * j);
          const Count a = item & 65535, b = (item >> 16) & 65535;
          const Word bits = item >> 32;
          check(bits > 0 && bits <= 0x3f800000 && (lo != hi || a < b));
          if (lo == tile) scatter(a, hi * width + b, bits);
          if (hi == tile) scatter(b, lo * width + a, bits);
        }
        p += take;
      }
    }
    for (Count i = 0; i < count; ++i)
      check(cursor[i] == read_u64(raw + 8 * (i + 1)));
  }

  void assemble(Count pos) {
    const auto& base = index->base;
    const auto it = std::upper_bound(base.begin(), base.end(), pos);
    const Count tile = it - base.begin() - 1;
    check(tile < tiles);
    origin = base[tile] + (pos - base[tile]) / window * window;
    limit = std::min(base[tile + 1], origin + window);
    Count end = tile + 1;
    while (end < tiles && end - tile < lanes && limit == base[end] &&
           (!staged || origin == base[tile]) &&
           (saved == tail || limit < tail) &&
           base[end + 1] - base[end] <= window &&
           base[end + 1] - origin <= ordered.size()) {
      limit = base[++end];
    }
    const Count rows = std::min(n, end * width) - tile * width;
    const auto* raw = offsets.read(8 * tile * width, 8 * (rows + 1));
    const bool batch = staged && end > tile + 1;
    if (batch) stage(tile, end);
    auto run = [&](Count i) {
      const Count start = (i - tile) * width;
      decode(i, raw + 8 * start, cursors.data() + start, batch);
    };
    std::vector<std::future<void>> tasks;
    for (Count i = tile + 1; i < end; ++i)
      tasks.emplace_back(std::async(std::launch::async, run, i));
    run(tile);
    for (auto& task : tasks) task.get();
    decoded += limit - origin;
  }

  // The caller owns CUDA, the random stream and R interrupts. The
  // optional I/O worker owns only the file cursor and the new buffer.
  void load_pairs(Count count,
      const std::function<void(const Count*)>& prepare = {}) {
    packed.reset(new Count[count]);
    std::atomic<bool> stop{false};
    const auto read = [&] {
      for (Count i = 0; i < count && !stop.load();) {
        const Count k = std::min(width, count - i);
        payload.read_into(i * 8, k * 8, packed.get() + i);
        i += k;
        if (!prepare) Rcpp::checkUserInterrupt();
      }
    };
    if (prepare) {
      auto task = std::async(std::launch::async, read);
      try {
        prepare(packed.get());
        while (task.wait_for(std::chrono::milliseconds(50)) !=
               std::future_status::ready)
          Rcpp::checkUserInterrupt();
        task.get();
      } catch (...) {
        stop.store(true);
        throw;
      }
    } else {
      read();
    }
    packed_end = count;
  }

  // Reserve the scatter and input windows before filling RAM with
  // packed pairs. Oversized individual tiles still use bounded reads.
  Count stream_plan(Count first, Count room, int workers) {
    const Count buffer = 8 * ordered.size();
    const Count fixed = buffer + 8 * tiles;
    const Count lane = 2 * buffer + 16 * width + (1u << 20);
    if (tiles < 2 || room < fixed + lane) return 0;
    const Count extra = std::min<Count>({tiles - 1, 31,
      static_cast<Count>(workers - 1), (room - fixed) / lane});
    // Keep the decoded suffix when replaying it skips more work than
    // even perfectly balanced workers could save by decoding it again.
    const double remaining = 8. * (arcs - first);
    if (remaining - room <= remaining / (extra + 1)) return 0;
    extra_bytes = fixed + extra * lane;
    lanes += extra;
    cursors.resize(lanes * width);
    ordered.resize(lanes * ordered.size());
    staged.reset(new Count[ordered.size()]);
    skipped.resize(tiles);
    load_pairs((room - extra_bytes) / 8);
    return extra_bytes + 8 * packed_end;
  }

  // Retain the packed array when full expansion would exceed RAM.
  // Spend only the remaining budget on parallel windows and on decoded
  // whole tiles. Replaying a saved tile never walks the pair directory.
  Count plan_replay(Count first_arc, double room, int workers) {
    const auto per_lane = 8 * ordered.size() + 16 * width + (1u << 20);
    const auto& base = index->base;
    // At tight limits preserve one whole reusable tile if possible.
    const auto last = 8. * (arcs - std::max(first_arc, base[tiles - 1]));
    const auto parallel_room = last <= room ? room - last : room;
    const Count extra = std::min<Count>({tiles - 1, 31,
      static_cast<Count>(workers - 1), static_cast<Count>(parallel_room / per_lane)});
    extra_bytes = extra * per_lane;
    if (extra) {
      lanes += extra;
      cursors.resize(lanes * width);
      ordered.resize(lanes * ordered.size());
    }
    const Count keep = std::min<double>(arcs - first_arc,
      (room - extra_bytes) / 8);
    const auto begin = std::lower_bound(base.begin(), base.end(), arcs - keep);
    return extra_bytes + retain_interval(*begin, arcs, room - extra_bytes);
  }

 public:
  Count workers() const { return lanes; }
  Count packed_bytes() const { return 8 * packed_end; }
  Count workspace_added() const { return extra_bytes; }
  Count replayed() const { return hits; }
  Count assembled() const { return decoded; }

  static Count workspace(Count n, Count arcs) {
    return directory_bytes(n) + 8 * std::min(arcs, window) +
      (4u << 20) + ahead_bytes(n, arcs);
  }

  Reader(Count rows, Count edges, const std::string& path,
         GraphFile& pairs, GraphFile& directory, double budget,
         const Reader* peer = nullptr)
      : n(rows), arcs(edges), tiles((n + width - 1) / width),
        payload(pairs), offsets(path, 8 * (n + 1), "stream"), tail(arcs) {
    const auto shared = peer ? directory_bytes(n) : 0;
    if (budget < workspace(n, arcs) - shared)
      throw std::runtime_error("UMAP pair reader exceeds RAM budget.");
    check(arcs && !(arcs % 2));
    if (ahead_bytes(n, arcs)) {
      lines.reset(new Count[tiles * ahead]);
      first.resize(tiles);
      last.resize(tiles);
    }
    cursors.resize(std::min(n, width));
    if (peer) {
      ordered.resize(peer->ordered.size());
      check(peer->n == n && peer->arcs == arcs);
      index = peer->index;
      packed = peer->packed;
      packed_end = peer->packed_end;
      return;
    }
    index = std::make_shared<Directory>();
    auto& starts = index->starts;
    auto& base = index->base;
    starts.resize(directory_bytes(n) / 8);
    for (Count i = 0; i < starts.size();) {
      const Count k = std::min<Count>(width, starts.size() - i);
      std::memcpy(starts.data() + i, directory.read(i * 8, k * 8), k * 8);
      i += k;
    }
    check(!starts.front() && starts.back() == arcs / 2 &&
          std::is_sorted(starts.begin(), starts.end()));
    base.resize(tiles + 1);
    for (Count t = 0; t <= tiles; ++t)
      base[t] = read_u64(offsets.read(8 * std::min(n, t * width), 8));
    check(!base.front() && base.back() == arcs &&
          std::is_sorted(base.begin(), base.end()));
    Count largest = 0;
    for (Count t = 0; t < tiles; ++t)
      largest = std::max(largest, base[t + 1] - base[t]);
    ordered.resize(std::min(largest, window));
  }

#ifdef FASTEMBEDR_HAS_CUDA
  const std::vector<Count>& pair_offsets() const { return index->starts; }

  Count payload_requested() const { return block_requests; }

  // A worker owns complete row tiles, including both endpoints of
  // diagonal pairs. This keeps every row's original summation order.
  Count spectral_degrees(Count begin, Count end, double* sums,
                         const std::atomic<bool>* stop) {
    Count largest = 0;
    std::vector<Word> previous(std::min(n, width));
    for (Count t = begin; t < end && (!stop || !stop->load()); ++t) {
      const auto first_row = t * width;
      const auto rows = std::min(width, n - first_row);
      const auto* raw = offsets.read(8 * first_row, 8 * (rows + 1));
      std::fill_n(previous.data(), rows, 0u);
      decode<true>(t, raw, cursors.data(), false, sums + first_row,
                   previous.data());
      for (Count j = 0; j < rows; ++j)
        largest = std::max(largest, cursors[j] - read_u64(raw + 8 * j));
      if (!stop) Rcpp::checkUserInterrupt();
    }
    return largest;
  }

  void share_spectral_pairs(const Reader& owner) {
    check(index == owner.index && owner.packed_end == arcs / 2);
    packed = owner.packed;
    packed_end = owner.packed_end;
  }

  // Keep immutable records in file order. Under pressure each record
  // lives on the GPU, in a host interval, or in the remaining file tail.
  Count retain_spectral_pairs(SpectralPairPlan& plan, double room,
      const std::function<void(const Count*)>& prepare) {
    check(plan.total == arcs / 2 && !packed && !packed_end && !staged);
    const Count batch = plan.batch, begin = plan.cached;
    check(batch && begin <= plan.total && room >= 16. * batch);
    plan.starts = index->starts.data();
    room -= 16. * batch;
    if (room >= 8. * plan.total) {
      load_pairs(plan.total, prepare);
      plan.words = packed.get();
      return 8 * plan.total;
    }
    // Round down to a frame boundary except for the final short frame.
    const auto tail = plan.total - begin;
    const Count hold = 8. * tail <= room ? tail :
      static_cast<Count>(room / 8) / batch * batch;
    if (hold) staged.reset(new Count[hold]);
    for (Count i = 0; i < hold;) {
      const auto take = std::min(batch, hold - i);
      payload.read_into(8 * (begin + i), 8 * take, staged.get() + i);
      i += take;
      Rcpp::checkUserInterrupt();
    }
    plan.refill = [this, begin, end = begin + hold](
        Count pos, Count count, void* dst) {
      check(pos < arcs / 2 && count <= arcs / 2 - pos);
      if (pos >= begin && pos < end) {
        check(count <= end - pos);
        std::memcpy(dst, staged.get() + (pos - begin), 8 * count);
      } else {
        payload.read_into(8 * pos, 8 * count, dst);
      }
    };
    return 8 * hold;
  }

  // Size the cache from the triangle. Each pair represents two arcs.
  // Staging still validates the endpoints and their exact row order
  // before the first update, including on restart.
  float cuda_weights(std::array<Count, 1025>& bins, Count& nonempty) {
    nonempty = 0;
    for (Count i = 0; i < n; i += width) {
      const auto rows = std::min(width, n - i);
      const auto* raw = offsets.read(8 * i, 8 * (rows + 1));
      for (Count j = 0; j < rows; ++j) {
        const auto end = read_u64(raw + 8 * (j + 1));
        const auto begin = read_u64(raw + 8 * j);
        check(begin <= end && end <= arcs);
        nonempty += begin < end;
      }
      Rcpp::checkUserInterrupt();
    }
    float maximum = 0;
    for (Count i = 0; i < arcs / 2; i += width) {
      const auto size = std::min(width, arcs / 2 - i);
      const auto* raw = payload.read(8 * i, 8 * size);
      for (Count j = 0; j < size; ++j) {
        const Word bits = read_u32(raw + 8 * j + 4);
        check(bits > 0 && bits <= 0x3f800000);
        float weight;
        std::memcpy(&weight, &bits, 4);
        maximum = std::max(maximum, weight);
        bins[static_cast<int>(weight * 1024)] += 2;
      }
      Rcpp::checkUserInterrupt();
    }
    return maximum;
  }

  int cuda_capacity() const {
    const auto& base = index->base;
    for (Count t = 0; t < tiles; ++t)
      if (base[t + 1] - base[t] > window) return 0;
    return static_cast<int>(ordered.size());
  }

  static double cache_room(double budget, double limit_bytes) {
    const auto reserve = std::max(256. * (1 << 20), budget * 0.1);
    return process_room(std::max(0., budget - reserve), limit_bytes);
  }

  // A square suffix of the implicit symmetric graph needs each stored
  // pair only once. Preserve the row order by substituting the suffix
  // only during expansion, before the existing stable sort.
  Count pin_triangle(void* ctx, Count capacity, Count batch) {
    const auto& starts = index->starts;
    const auto size = starts.size();
    const auto total = starts.back();
    while (corner > 1) {
      const auto side = tiles - corner + 1;
      const auto cells = side * (side + 1) / 2 + 1;
      if (cells + total - starts[size - cells] + batch > capacity) break;
      --corner;
    }
    if (corner == tiles) return 0;
    const auto side = tiles - corner;
    const auto cells = side * (side + 1) / 2 + 1;
    const auto start = starts[size - cells];
    resident_pairs = total - start;
    if (!resident_pairs) {
      corner = tiles;
      return 0;
    }
    if (fastembedr_umap_pairs_reserve(ctx, corner, starts.data() + size - cells,
          cells))
      throw std::runtime_error(fastembedr_cuda_embedding_last_error());
    for (Count i = 0; i < resident_pairs;) {
      const auto k = std::min(width, resident_pairs - i);
      const auto* data = payload.read(8 * (start + i), 8 * k);
      if (fastembedr_umap_pairs_fill(ctx, i, k, data))
        throw std::runtime_error(fastembedr_cuda_embedding_last_error());
      i += k;
      if (i % (32 * width) == 0) Rcpp::checkUserInterrupt();
    }
    gpu_bytes += 8 * (resident_pairs + cells);
    return resident_pairs + cells;
  }
  Count device_pairs() const { return resident_pairs; }

  Count retain_cuda(double budget, double limit_bytes,
                    const std::string& path, int workers, bool pipeline) {
    hits = decoded = 0;
    // A scheduled reader reserved its workspace and cache in one pass.
    // Its live buffers already contribute to RSS by this point.
    const auto room = due ? due->room : cache_room(budget, limit_bytes);
    pinned = pipeline;
    if (!pinned) gpu_ends.resize(tiles);
    positioned = std::make_unique<PositionedGraphFile>(path, 4 * arcs);
    // Validation and replay share a worker pool. Only the caller reads
    // uncached records from the reciprocal file.
    const auto threads = std::min<Count>({due ? Count(due->lanes) : Count(workers),
      32, 1 + ordered.size() / 262144, 1 + Count(room) / (1 << 20)});
    gather = std::make_unique<ParallelExecutor>(threads);
    extra_bytes = (gather->max_threads() - 1) * (1u << 20);
    if (due) {
      extra_bytes += due->bytes;
      check(extra_bytes <= room);
    }
    const auto count = std::min<Count>((room - extra_bytes) / 8,
      arcs / 2 - resident_pairs);
    // Give priority to the packed graph. If it fits completely, use
    // spare host memory for independent scatter windows during setup.
    // Never increase the amount staged on the GPU.
    if (due && count == arcs / 2 && threads > 1) {
      const auto lane = 8 * ordered.size() + 16 * width;
      const auto spare = room - extra_bytes - 8 * count;
      lanes += std::min<Count>(threads - 1, spare / lane);
      extra_bytes += lane * (lanes - 1);
      if (lanes > 1) {
        cursors.resize(lanes * width);
        ordered.resize(lanes * ordered.size());
      }
    }
    if (count) load_pairs(count);
    return 8 * count + extra_bytes;
  }
  int gather_workers() const { return gather->max_threads(); }
  Count cuda_bytes() const { return gpu_bytes; }
  Count cuda_edges() const { return gpu_edges; }

 private:
  // Different lanes own disjoint output spans. Only the owner of an
  // incoming cell may update that earlier row's read-ahead window.
  void gather_records(Count lo, Count p, Count k, Count* out) {
    if (p < packed_end) {
      const Count hit = std::min(k, packed_end - p);
      std::memcpy(out, packed.get() + p, 8 * hit);
      p += hit;
      out += hit;
      k -= hit;
    }
    if (!k) return;
    if (!lines || lo == tiles || k >= ahead) {
      positioned->read_at(8 * p, 8 * k, out);
      return;
    }
    auto* line = lines.get() + lo * ahead;
    if (p < first[lo] || p + k > last[lo]) {
      const auto end = index->starts[(lo + 1) * (2 * tiles - lo) / 2];
      const auto take = std::min(end - p, ahead);
      check(take >= k);
      positioned->read_at(8 * p, 8 * take, line);
      first[lo] = p;
      last[lo] = p + take;
    }
    std::memcpy(out, line + (p - first[lo]), 8 * k);
  }

  Count gather_tile(Count t, int* ends, Count* words) {
    const auto& starts = index->starts;
    const auto cell = [&](Count lo) {
      return lo * (2 * tiles - lo + 1) / 2 + t - lo;
    };
    Count incoming = 0;
    for (Count lo = 0; lo < t; ++lo) {
      const auto i = cell(lo);
      incoming += starts[i + 1] - starts[i];
      check(incoming <= ordered.size());
      ends[lo] = static_cast<int>(incoming);
    }
    const auto row = cell(t);
    const auto upper = starts[row];
    const auto used = incoming + starts[row + tiles - t] - upper;
    check(used <= ordered.size());
    for (Count i = t; i < tiles; ++i)
      ends[i] = static_cast<int>(incoming + starts[row + i - t + 1] - upper);
    // Assign whole earlier cells by their starting position. Split
    // the large contiguous upper strip directly by record count.
    auto copy = [&](Count begin, Count end, int) {
      auto lo = Count(std::upper_bound(ends, ends + t, begin) - ends);
      for (; lo < t; ++lo) {
        const Count dest = lo ? ends[lo - 1] : 0;
        if (dest >= end) break;
        if (dest >= begin && dest < static_cast<Count>(ends[lo]))
          gather_records(lo, starts[cell(lo)], ends[lo] - dest, words + dest);
      }
      const auto start = std::max(begin, incoming);
      if (start < end)
        gather_records(tiles, upper + start - incoming, end - start,
                       words + start);
    };
    const Count send = t < corner ? used : ends[corner - 1];
    if (send) gather->run(send, gather->max_threads(), copy);
    return send;
  }

  // Each worker selects records in a disjoint, contiguous column range.
  // The original weight bits and both tile-local endpoints stay together.
  // Per worker, reuse the incidence table for SSD reads after staging.
  static constexpr Count scratch_words = std::max(ahead, incidence_slots / 8);
  struct Schedule {
    float hot, maximum, cutoff;
    int epochs, lanes, negatives;
    Count bytes, sent = 0, records = 0, tiles = 0, uploads = 0;
    double room;
    Count filtered = 0, kept = 0, indexed = 0;
    unsigned char* dates = nullptr;
    std::vector<int> spans, ends, splits;
    std::vector<Count> buffers;
  };
  std::unique_ptr<Schedule> due;

  static bool active(Count word, const Schedule& s, int epoch) {
    const Word bits = word >> 32;
    float w;
    std::memcpy(&w, &bits, 4);
    if (w >= s.hot || w < s.cutoff) return false;
    const float period = s.maximum / std::max(w, 1.e-6f);
    return int(float(epoch) / period) > int(float(epoch - 1) / period);
  }

#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
  // Use division at each of the same three float32 rounding points as
  // the CUDA schedule. Multiplying by the reciprocal changes edge dates.
  __attribute__((target("avx2")))
  static unsigned due_mask(const Count* src, const Schedule& s, int epoch) {
    const auto* p = reinterpret_cast<const __m256i*>(src);
    const auto low = _mm256_castsi256_ps(_mm256_loadu_si256(p));
    const auto high = _mm256_castsi256_ps(_mm256_loadu_si256(p + 1));
    const auto mix = _mm256_shuffle_ps(low, high, _MM_SHUFFLE(3, 1, 3, 1));
    const auto w = _mm256_castpd_ps(_mm256_permute4x64_pd(
      _mm256_castps_pd(mix), _MM_SHUFFLE(3, 1, 2, 0)));
    const auto valid = _mm256_and_ps(
      _mm256_cmp_ps(w, _mm256_set1_ps(s.hot), _CMP_LT_OQ),
      _mm256_cmp_ps(w, _mm256_set1_ps(s.cutoff), _CMP_GE_OQ));
    const auto period = _mm256_div_ps(_mm256_set1_ps(s.maximum),
      _mm256_max_ps(w, _mm256_set1_ps(1.e-6f)));
    const auto now = _mm256_cvttps_epi32(
      _mm256_div_ps(_mm256_set1_ps(float(epoch)), period));
    const auto prev = _mm256_cvttps_epi32(
      _mm256_div_ps(_mm256_set1_ps(float(epoch - 1)), period));
    return _mm256_movemask_ps(_mm256_and_ps(valid,
      _mm256_castsi256_ps(_mm256_cmpgt_epi32(now, prev))));
  }

  // Dispatch once per block so constants stay in vector registers.
  __attribute__((target("avx2")))
  static Count select_vectors(const Count* src, Count n, const Schedule& s,
                              int epoch, Count* out, int& pos) {
    Count i = 0;
    for (; i + 32 <= n; i += 32) {
      unsigned mask = due_mask(src + i, s, epoch) |
        (due_mask(src + i + 8, s, epoch) << 8) |
        (due_mask(src + i + 16, s, epoch) << 16) |
        (due_mask(src + i + 24, s, epoch) << 24);
      while (mask) {
        out[pos++] = src[i + __builtin_ctz(mask)];
        mask &= mask - 1;
      }
    }
    for (; i + 8 <= n; i += 8) {
      auto mask = due_mask(src + i, s, epoch);
      while (mask) {
        out[pos++] = src[i + __builtin_ctz(mask)];
        mask &= mask - 1;
      }
    }
    return i;
  }
#endif

  void select_block(const Count* src, Count n, int epoch, int& pos) {
    Count i = 0;
#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
    if (__builtin_cpu_supports("avx2"))
      i = select_vectors(src, n, *due, epoch, ordered.data(), pos);
#endif
    for (; i < n; ++i)
      if (active(src[i], *due, epoch)) ordered[pos++] = src[i];
  }

  // The next visit is the first integer epoch whose float32 quotient
  // reaches the next integer sample. Correct the product estimate using
  // the original division, including weights exactly on a boundary.
  static unsigned char next_date(Count word, const Schedule& s, int last) {
    const Word bits = word >> 32;
    float w;
    std::memcpy(&w, &bits, 4);
    const float period = s.maximum / std::max(w, 1.e-6f);
    const int next = int(float(last) / period) + 1;
    int d = int(float(next) * period);
    if (float(d) / period < next) ++d;
    if (d > last + 1 && float(d - 1) / period >= next) --d;
    return d < s.epochs ? d : 0;
  }

#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
  __attribute__((target("avx2")))
  Count dated_vectors(Count i, Count end, int epoch, int& pos, bool advance) {
    auto& s = *due;
    const auto target = _mm256_set1_epi8(static_cast<char>(epoch));
    for (; i + 32 <= end; i += 32) {
      const auto p = reinterpret_cast<const __m256i*>(s.dates + i);
      const auto eq = _mm256_cmpeq_epi8(_mm256_loadu_si256(p), target);
      unsigned mask = _mm256_movemask_epi8(eq);
      while (mask) {
        const auto j = i + __builtin_ctz(mask);
        const auto word = packed[j];
        ordered[pos++] = word;
        if (advance) s.dates[j] = next_date(word, s, epoch);
        mask &= mask - 1;
      }
    }
    return i;
  }
#endif

  // The lower endpoint's tile visits a pair first. Only the other
  // endpoint (or the single diagonal visit) advances its date.
  void indexed_cell(Count cell, int epoch, int& pos, bool advance) {
    auto& s = *due;
    Count i = index->starts[cell];
    const auto end = cell + 1 == s.filtered ? s.kept :
      index->starts[cell + 1];
    const auto stop = std::min(end, s.indexed);
#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
    if (__builtin_cpu_supports("avx2"))
      i = dated_vectors(i, stop, epoch, pos, advance);
#endif
    for (; i < stop; ++i) {
      if (s.dates[i] != epoch) continue;
      ordered[pos++] = packed[i];
      if (advance) s.dates[i] = next_date(packed[i], s, epoch);
    }
    if (i < end) select_block(packed.get() + i, end - i, epoch, pos);
  }

  Count due_cell(Count tile, Count col) const {
    const auto lo = std::min(tile, col);
    return lo * (2 * tiles - lo + 1) / 2 + std::max(tile, col) - lo;
  }

  void select_columns(Count t, int epoch, int lane) {
    auto& s = *due;
    auto* scratch = s.buffers.data() + lane * scratch_words;
    int pos = s.spans[s.splits[lane]];
    Count read_start = 0, read_end = 0;
    for (int c = s.splits[lane]; c < s.splits[lane + 1]; ++c) {
      const Count col = c;
      const auto cell = due_cell(t, col);
      if (cell < s.filtered) {
        indexed_cell(cell, epoch, pos, col <= t);
        s.ends[col] = pos;
        continue;
      }
      Count p = index->starts[cell], stop = index->starts[cell + 1];
      if (p < packed_end) {
        const auto end = std::min(packed_end, stop);
        select_block(packed.get() + p, end - p, epoch, pos);
        p = end;
      }
      while (p < stop) {
        // Earlier columns belong to separate rows of the triangle.
        // From the diagonal onward, fill the same scratch buffer across
        // adjacent cells, stopping at the end of this lane's strip.
        if (p >= read_end) {
          const auto bound = col < t ? stop :
            index->starts[due_cell(t, s.splits[lane + 1] - 1) + 1];
          read_start = p;
          read_end = p + std::min(bound - p, ahead);
          gather_records(col < t ? col : tiles, p, read_end - p, scratch);
        }
        const auto take = std::min(stop, read_end) - p;
        select_block(scratch + (p - read_start), take, epoch, pos);
        p += take;
      }
      s.ends[col] = pos;
    }
    check(pos <= s.spans[s.splits[lane + 1]]);
  }

 public:
  bool admit_schedule(double budget, double limit_bytes, int workers,
                      float hot, float maximum, int epochs, int negatives) {
    if (due || !(hot > 0 && hot <= maximum && maximum <= 1) ||
        maximum < 1.e-6f || epochs < 2 || epochs > 1000000 ||
        workers < 1 || !cuda_capacity()) return false;
    const auto threads = std::min<Count>({Count(workers), 32, tiles,
                                         1 + ordered.size() / 262144});
    const auto bytes = 8 * tiles + 4 * (threads + 2) +
      threads * scratch_words * 8;
    const auto room = cache_room(budget, limit_bytes);
    if (room < bytes + (threads << 20)) return false;
    auto s = std::make_unique<Schedule>();
    s->room = room;
    s->hot = hot;
    s->maximum = maximum;
    s->epochs = epochs;
    s->cutoff = maximum / epochs;
    s->negatives = negatives;
    s->lanes = static_cast<int>(threads);
    s->bytes = bytes;
    s->ends.resize(tiles);
    s->spans.resize(tiles + 1);
    s->splits.resize(threads + 1);
    s->buffers.resize(threads * scratch_words);
    due = std::move(s);
    return true;
  }

  // Decode one complete tile. Workers compact disjoint runs in place and
  // own whole launch windows so incidence counters never cross a split.
  // Their local offsets are combined in row order in the pinned slot.
  template <class Protect>
  Count stage_hot(Count tile, Count batch, bool cuts, Protect protect,
                  Count& cut_count, Count stored, Count* slot) {
    check(due && gather && slot && tile < tiles && batch &&
          width % batch == 0 && !due->filtered);
    const auto source = tile * width;
    const auto rows = std::min(width, n - source);
    const auto offset = tile % lanes * width;
    if (!offset) {
      const auto end = std::min(tiles, tile + lanes);
      origin = index->base[tile];
      limit = index->base[end];
      check(limit - origin <= ordered.size() &&
            (lanes == 1 || packed_end == arcs / 2));
      const auto length = std::min(n, end * width) - source;
      const auto* raw = offsets.read(8 * source, 8 * (length + 1));
      auto scatter = [&](Count begin, Count last, int) {
        for (Count i = begin; i < last; ++i)
          decode(tile + i, raw + 8 * i * width,
                 cursors.data() + i * width, false);
      };
      gather->run(end - tile, due->lanes, scatter);
      decoded += limit - origin;
    }
    const auto begin = index->base[tile] - origin;
    check(index->base[tile] >= origin && index->base[tile + 1] <= limit);
    const auto windows = (rows + batch - 1) / batch;
    const auto workers = std::min<Count>(windows, due->lanes);
    struct Run {
      Count start, end, begin, kept, visits, cuts;
    };
    std::array<Run, 32> runs{};
    auto filter = [&](Count lo, Count hi, int lane) {
      auto* seen = reinterpret_cast<unsigned char*>(
        due->buffers.data() + lane * scratch_words);
      for (auto i = lo; i < hi; ++i) {
        auto& run = runs[i];
        run.start = i * windows / workers * batch;
        run.end = std::min(rows, (i + 1) * windows / workers * batch);
        run.begin = run.start ?
          cursors[offset + run.start - 1] - origin : begin;
        Count reset = 0, read = run.begin, write = read;
        for (Count row = run.start; row < run.end; ++row) {
          Word previous = 0;
          const auto stop = cursors[offset + row] - origin;
          for (; read < stop; ++read) {
            const auto item = ordered[read];
            const Word id = item, bits = item >> 32;
            // decode() checked endpoint ranges and the exact weight bits.
            if (id <= previous || id == source + row + 1)
              throw std::runtime_error(
                "CSR graph has invalid targets or weights.");
            previous = id;
            if (cuts) protect(source + row, id - 1, seen, reset, run.cuts);
            float weight;
            std::memcpy(&weight, &bits, 4);
            run.visits += weight >= due->cutoff;
            if (weight >= due->hot) ordered[write++] = item;
          }
          slot[row] = write - run.begin;
        }
        run.kept = write - run.begin;
      }
    };
    gather->run(workers, due->lanes, filter);
    Count kept = 0, visits = 0;
    for (Count i = 0; i < workers; ++i) {
      const auto& run = runs[i];
      for (auto row = run.start; row < run.end; ++row)
        slot[row] += stored + kept;
      std::memcpy(slot + rows + kept, ordered.data() + run.begin, 8 * run.kept);
      kept += run.kept;
      visits += run.visits;
      cut_count += run.cuts;
    }
    // Other decoded tiles remain untouched until their turn to pack.
    if ((tile + 1) % lanes == 0 || tile + 1 == tiles) limit = origin;
    return visits;
  }

  // After validation the GPU owns the frequent edges. Reclaim only
  // their duplicate host slots and those of permanently inactive pairs.
  // Keep the partially cached cell and SSD suffix at original offsets.
  void index_due(int start) {
    auto& s = *due;
    check(s.filtered == 0 && start >= 0 && start < s.epochs);
    if (!packed_end || s.epochs > 256 || packed.use_count() != 1 ||
        index.use_count() != 1 || s.epochs - start < 3) return;
    auto& cells = index->starts;
    const auto stop = std::upper_bound(cells.begin(), cells.end(),
                                       packed_end);
    s.filtered = stop - cells.begin() - 1;
    for (Count c = 0; c < s.filtered; ++c) {
      const auto begin = cells[c];
      cells[c] = s.kept;
      for (Count p = begin; p < cells[c + 1]; ++p) {
        const auto word = packed[p];
        const Word bits = word >> 32;
        float w;
        std::memcpy(&w, &bits, 4);
        if (w >= s.cutoff && w < s.hot) packed[s.kept++] = word;
      }
      if (!(c % 8192)) Rcpp::checkUserInterrupt();
    }
    const auto room = 8 * (cells[s.filtered] - s.kept);
    s.indexed = std::min(s.kept, room);
    s.dates = reinterpret_cast<unsigned char*>(packed.get() + s.kept);
    auto init = [&](Count begin, Count end, int) {
      for (Count j = begin; j < end; ++j)
        s.dates[j] = next_date(packed[j], s, std::max(0, start - 1));
    };
    gather->run(s.indexed, s.lanes, init);
  }
  Count indexed_pairs() const { return due ? due->indexed : 0; }
  Count filtered_cells() const { return due ? due->filtered : 0; }

  int due_bytes() const {
    const auto& s = *due;
    return umap_short_due(s.hot, s.maximum, s.negatives, s.epochs) ? 5 : 8;
  }

  Count due_tile(Count t, int epoch, int* ends, Count* words) {
    check(t < tiles && due && gather && epoch > 0 && epoch < due->epochs);
    auto& s = *due;
    const auto lanes = s.lanes;
    Count size = 0;
    for (Count c = 0; c < tiles; ++c) {
      const auto i = due_cell(t, c);
      const auto stop = i + 1 == s.filtered ? s.kept : index->starts[i + 1];
      size += (c == t ? 2 : 1) * (stop - index->starts[i]);
      check(size <= ordered.size());
      s.spans[c + 1] = static_cast<int>(size);
    }
    const auto original = index->base[t + 1] - index->base[t];
    check(s.filtered ? size <= original : size == original);
    for (int l = 1; l < lanes; ++l)
      s.splits[l] = std::lower_bound(s.spans.begin(), s.spans.end(),
        int(size * l / lanes)) - s.spans.begin();
    s.splits[lanes] = static_cast<int>(tiles);
    origin = limit = 0;
    auto select = [&](int start, int end, int) {
      for (int l = start; l < end; ++l) select_columns(t, epoch, l);
    };
    gather->run(lanes, lanes, select);
    const int bytes = due_bytes();
    int output[33]{};
    int records = 0;
    for (int l = 0; l < lanes; ++l) {
      const int first = s.splits[l], stop = s.splits[l + 1];
      output[l] = records;
      if (first == stop) continue;
      const int base = s.spans[first];
      const int count = s.ends[stop - 1] - base;
      check(count >= 0 && Count(count) <= size - records);
      if (bytes == 8)
        std::memcpy(words + records, ordered.data() + base, 8ull * count);
      for (int c = first; c < stop; ++c)
        ends[c] = records + (s.ends[c] - base);
      records += count;
    }
    if (records && bytes == 5) {
      // Transfer endpoints and counts as two contiguous arrays. Compute
      // counts on the same bounded team that selected these records.
      output[lanes] = records;
      auto* ids = reinterpret_cast<unsigned char*>(words);
      auto* counts = ids + 4ull * records;
      auto pack = [&](int start, int end, int) {
        for (int l = start; l < end; ++l) {
          const auto* src = ordered.data() + s.spans[s.splits[l]];
          const int pos = output[l];
          umap_pack_due(src, output[l + 1] - pos, s.maximum, s.negatives,
                        epoch, ids + 4ull * pos, counts + pos);
        }
      };
      gather->run(lanes, lanes, pack);
    }
    // The GPU expands a diagonal pair twice after one transfer.
    const int diagonal = ends[t] - (t ? ends[t - 1] : 0);
    check(diagonal >= 0 && Count(diagonal) <= size - records);
    ++s.tiles;
    if (records) {
      ++s.uploads;
      gpu_bytes += Count(bytes) * records + 4 * tiles;
    }
    s.sent += records + diagonal;
    s.records += records;
    gpu_edges += records + diagonal;
    return records + diagonal;
  }

  Count scheduled_records() const { return due ? due->records : 0; }
  Count scheduled_words() const { return due ? due->sent : 0; }
  Count scheduled_tiles() const { return due ? due->tiles : 0; }
  Count scheduled_uploads() const { return due ? due->uploads : 0; }

 public:
  // The CPU has validated every arc. Replay immutable triangular cells
  // in order. Keep the sorted tile on device over consecutive batches.
  void cuda_batch(void* ctx, Count pos, int count) {
    int dest = 0;
    const auto& base = index->base;
    while (dest < count) {
      if (pos < gpu_first || pos >= gpu_last) {
        const auto it = std::upper_bound(base.begin(), base.end(), pos);
        const Count t = it - base.begin() - 1;
        check(t < tiles);
        gpu_first = base[t];
        gpu_last = base[t + 1];
        origin = limit = 0;
        int* ends = gpu_ends.data();
        Count* words = ordered.data();
        if (pinned && fastembedr_umap_pairs_acquire(ctx, slot, &ends, &words))
          throw std::runtime_error(fastembedr_cuda_embedding_last_error());
        const auto used = gather_tile(t, ends, words);
        if (fastembedr_umap_pairs_decode(ctx, t, gpu_last - gpu_first,
              ends[tiles - 1], used, ends, words))
          throw std::runtime_error(fastembedr_cuda_embedding_last_error());
        slot ^= 1;
        gpu_bytes += 8 * used + 4 * tiles;
      }
      const auto take = std::min<Count>(count - dest, gpu_last - pos);
      if (fastembedr_umap_pairs_slice(ctx, pos - gpu_first, take, dest))
        throw std::runtime_error(fastembedr_cuda_embedding_last_error());
      pos += take;
      dest += take;
      gpu_edges += take;
    }
  }
#endif

  // Cache only the graph suffix that does not fit on the GPU. If even
  // that suffix is larger than RAM, prefer the smaller pair payload when
  // it fits. Otherwise the same reader streams bounded windows.
  Count retain(Count first, double budget, int workers = 0,
               double limit_bytes = 0) {
    check(first <= arcs && workers >= 0 && !cache && !packed);
    // Exclude the degree/validation scan and the initial prefix upload.
    hits = decoded = 0;
    const auto reserve = std::max(256. * (1 << 20), budget * 0.1);
    auto room = std::max(0., budget - reserve);
#ifdef __linux__
    // A streamed reader can also retain a large decoded tail. Bound it
    // against live usage before allocating any optional graph storage.
    room = process_room(room, limit_bytes);
#endif
    if (first == arcs || room <= 0) return 0;
    if (8. * (arcs - first) > room && 4. * arcs <= room) {
      load_pairs(arcs / 2);
      const auto bytes = 4 * arcs;
      if (!workers) return bytes;
      const auto spare = process_room(room - bytes, limit_bytes);
      return bytes + (spare > 0 ? plan_replay(first, spare, workers) : 0);
    }
    if (workers > 1 && room < 4. * arcs && 8. * (arcs - first) > room) {
      const auto used = stream_plan(first, room, workers);
      if (used) return used;
    }
    const auto keep = static_cast<Count>(
      std::min<double>(arcs - first, room / 8));
    if (keep) cache.reset(new Word[2 * keep]);
    tail = saved = arcs - keep;
    cache_stop = arcs;
    return 8 * keep;
  }

  // Each worker revisits the same contiguous interval. Populate its
  // private cache on the first sequential scan without a separate pass.
  Count retain_interval(Count begin, Count end, double budget) {
    check(begin <= end && end <= arcs && !cache);
    if (budget < 8 || begin == end) return 0;
    const Count keep = static_cast<Count>(
      std::min<double>(end - begin, budget / 8));
    check(keep <= std::numeric_limits<std::size_t>::max() / 8);
#if defined(__APPLE__) || defined(__linux__)
    const std::size_t bytes = 8 * keep;
    void* address = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANON, -1, 0);
    if (address == MAP_FAILED) return 0;
    cache.get_deleter().bytes = bytes;
    cache.reset(static_cast<Word*>(address));
#else
    cache.reset(new Word[2 * keep]);
#endif
    tail = saved = begin;
    cache_stop = begin + keep;
    return 8 * keep;
  }

  void read(Count pos, Count length, void* to_ids, void* to_weights) {
    check(pos <= arcs && length <= arcs - pos);
    auto* id = static_cast<unsigned char*>(to_ids);
    auto* value = static_cast<unsigned char*>(to_weights);
    while (length) {
      const bool hit = pos >= tail && pos < saved;
      if (!hit && (pos < origin || pos >= limit)) assemble(pos);
      Count stop = hit ? saved : limit;
      if (pos < tail) stop = std::min(stop, tail);
      if (!hit && pos < cache_stop) stop = std::min(stop, cache_stop);
      const Count k = std::min(length, stop - pos);
      check(k != 0);
      if (hit) hits += k;
      if (hit) {
        const auto* source = cache.get() + (pos - tail);
        std::memcpy(id, source, 4 * k);
        std::memcpy(value, source + (cache_stop - tail), 4 * k);
      } else {
        const auto* source = ordered.data() + (pos - origin);
        for (Count i = 0; i < k; ++i) {
          const Word target = static_cast<Word>(source[i]);
          const Word bits = static_cast<Word>(source[i] >> 32);
          std::memcpy(id + 4 * i, &target, 4);
          std::memcpy(value + 4 * i, &bits, 4);
        }
        if (cache && pos == saved && saved < cache_stop) {
          auto* dest = cache.get() + (pos - tail);
          std::memcpy(dest, id, 4 * k);
          std::memcpy(dest + (cache_stop - tail), value, 4 * k);
          saved += k;
        }
      }
      id += 4 * k;
      value += 4 * k;
      pos += k;
      length -= k;
    }
  }
};
}  // namespace umap_pairs

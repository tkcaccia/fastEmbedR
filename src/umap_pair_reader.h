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

inline Count directory_bytes(Count rows) {
  if (rows < 2 || rows > INT32_MAX)
    throw std::runtime_error("Unsupported pair graph row count.");
  const Count tiles = (rows + width - 1) / width;
  return 8 * (tiles * (tiles + 1) / 2 + 1);
}

// The process already holds the packed graph, R and the CUDA runtime.
// Keep the original stage budget as an upper bound, and leave headroom
// for transfers, thread startup and output after the cache is allocated.
inline double replay_room(double spare, double limit, double live) {
  // Allow the same 128 MiB runtime margin as the optimizer and one
  // 64 MiB decode window during growth of the parallel buffers.
  constexpr double reserve = (128. + 64.) * 1024 * 1024;
  return std::max(0., std::min(spare, limit - live - reserve));
}

inline double process_room(double spare, double limit) {
  if (limit <= 0) return spare;
#ifdef __linux__
  std::ifstream statm("/proc/self/statm");
  Count total = 0, rss = 0;
  const auto page = sysconf(_SC_PAGESIZE);
  if (page > 0 && (statm >> total >> rss) && rss)
    return replay_room(spare, limit, static_cast<double>(rss) * page);
#endif
  // Keep the packed reader without optional expansion on unknown usage.
  return 0;
}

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
  std::unique_ptr<Word[]> cache;
  std::shared_ptr<Count[]> packed;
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
    if (!lines || size >= ahead)
      return payload.read(8 * p, 8 * size);
    Count* line = lines.get() + lo * ahead;
    if (p < first[lo] || p + size > last[lo]) {
      const auto end = index->starts[(lo + 1) * (2 * tiles - lo) / 2];
      const auto take = std::min(end - p, ahead);
      check(take >= size);
      std::memcpy(line, payload.read(8 * p, 8 * take), 8 * take);
      first[lo] = p;
      last[lo] = p + take;
    }
    return reinterpret_cast<const unsigned char*>(line + (p - first[lo]));
  }

  static void check(bool ok) {
    if (!ok) throw std::runtime_error("Corrupt reciprocal UMAP graph.");
  }

  // Each lane writes only its own row range, even for malformed input.
  // Workers read immutable memory. Only the caller touches streams or R.
  void decode(Count tile, const unsigned char* raw, Count* cursor) {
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
      if (p >= origin && p < limit) {
        ordered[p - origin] = (Count(bits) << 32) | (target + 1);
      }
    };
    for (Count other = 0; other < tiles; ++other) {
      const Count lo = std::min(tile, other), hi = std::max(tile, other);
      const Count cell = lo * (2 * tiles - lo + 1) / 2 + hi - lo;
      for (Count p = starts[cell]; p < starts[cell + 1];) {
        const Count take = std::min(width, starts[cell + 1] - p);
        const auto* bytes = packed ? nullptr : block(lo, p, take);
        for (Count j = 0; j < take; ++j) {
          const Count item = packed ? packed[p + j] : read_u64(bytes + 8 * j);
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
           (saved == tail || limit < tail) &&
           base[end + 1] - base[end] <= window &&
           base[end + 1] - origin <= ordered.size()) {
      limit = base[++end];
    }
    const Count rows = std::min(n, end * width) - tile * width;
    const auto* raw = offsets.read(8 * tile * width, 8 * (rows + 1));
    auto run = [&](Count i) {
      const Count start = (i - tile) * width;
      decode(i, raw + 8 * start, cursors.data() + start);
    };
    std::vector<std::future<void>> tasks;
    for (Count i = tile + 1; i < end; ++i)
      tasks.emplace_back(std::async(std::launch::async, run, i));
    run(tile);
    for (auto& task : tasks) task.get();
    decoded += limit - origin;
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

  // Cache only the graph suffix that does not fit on the GPU. If even
  // that suffix is larger than RAM, prefer the smaller pair payload when
  // it fits. Otherwise the same reader streams bounded windows.
  Count retain(Count first, double budget, int workers = 0,
               double limit_bytes = 0) {
    check(first <= arcs && workers >= 0 && !cache && !packed);
    // Exclude the degree/validation scan and the initial prefix upload.
    hits = decoded = 0;
    const auto room = std::max(0., budget - std::max(256. * (1 << 20),
                                                     budget * 0.1));
    if (first == arcs || room <= 0) return 0;
    if (8. * (arcs - first) > room && 4. * arcs <= room) {
      packed.reset(new Count[arcs / 2]);
      for (Count i = 0; i < arcs / 2;) {
        const Count k = std::min(width, arcs / 2 - i);
        std::memcpy(packed.get() + i, payload.read(i * 8, k * 8), k * 8);
        i += k;
        Rcpp::checkUserInterrupt();
      }
      const auto bytes = 4 * arcs;
      if (!workers) return bytes;
      const auto spare = process_room(room - bytes, limit_bytes);
      return bytes + (spare > 0 ? plan_replay(first, spare, workers) : 0);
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
    cache.reset(new Word[2 * keep]);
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

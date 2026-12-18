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

class Reader {
  static constexpr Count window = 8u << 20;
  const Count n, arcs, tiles;
  GraphFile& payload;
  GraphFile offsets;
  std::vector<Count> starts, base, cursor;
  std::vector<Word> ids, weights;
  Count origin = 0, limit = 0, tail = 0, saved = 0;
  std::unique_ptr<Word[]> cache;
  std::unique_ptr<Count[]> packed;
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
      const auto end = starts[(lo + 1) * (2 * tiles - lo) / 2];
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

  void assemble(Count pos) {
    const auto index = std::upper_bound(base.begin(), base.end(), pos);
    const Count tile = index - base.begin() - 1;
    check(tile < tiles);
    const Count row = tile * width;
    const Count count = std::min(width, n - row);
    const auto* raw = offsets.read(8 * row, 8 * (count + 1));
    origin = base[tile] + (pos - base[tile]) / window * window;
    limit = std::min(base[tile + 1], origin + window);
    for (Count i = 0; i < count; ++i) {
      cursor[i] = read_u64(raw + 8 * i);
      check(cursor[i] <= read_u64(raw + 8 * (i + 1)));
    }
    const auto scatter = [&](Count local, Count target, Word bits) {
      check(local < count && target < n);
      const Count p = cursor[local]++;
      if (p >= origin && p < limit) {
        ids[p - origin] = static_cast<Word>(target + 1);
        weights[p - origin] = bits;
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

 public:
  static Count workspace(Count n, Count arcs) {
    return directory_bytes(n) + 8 * std::min(arcs, window) +
      (4u << 20) + ahead_bytes(n, arcs);
  }

  Reader(Count rows, Count edges, const std::string& path,
         GraphFile& pairs, GraphFile& directory, double budget)
      : n(rows), arcs(edges), tiles((n + width - 1) / width),
        payload(pairs), offsets(path, 8 * (n + 1), "stream"), tail(arcs) {
    if (budget < workspace(n, arcs))
      throw std::runtime_error("UMAP pair reader exceeds RAM budget.");
    check(arcs && !(arcs % 2));
    if (ahead_bytes(n, arcs)) {
      lines.reset(new Count[tiles * ahead]);
      first.resize(tiles);
      last.resize(tiles);
    }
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
    cursor.resize(std::min(n, width));
    ids.resize(std::min(arcs, window));
    weights.resize(ids.size());
  }

  // Cache only the graph suffix that does not fit on the GPU. If even
  // that suffix is larger than RAM, prefer the smaller pair payload when
  // it fits. Otherwise the same reader streams bounded windows.
  Count retain(Count first, double budget) {
    check(first <= arcs);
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
      return 4 * arcs;
    }
    const auto keep = static_cast<Count>(
      std::min<double>(arcs - first, room / 8));
    if (keep) cache.reset(new Word[2 * keep]);
    tail = saved = arcs - keep;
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
      const Count k = std::min(length, stop - pos);
      check(k != 0);
      const auto* x = hit ? cache.get() + (pos - tail) :
        ids.data() + (pos - origin);
      const auto* w = hit ? cache.get() + (arcs - tail) + (pos - tail) :
        weights.data() + (pos - origin);
      if (!hit && cache && pos == saved) {
        std::memcpy(cache.get() + (pos - tail), x, 4 * k);
        std::memcpy(cache.get() + (arcs - tail) + (pos - tail), w, 4 * k);
        saved += k;
      }
      std::memcpy(id, x, 4 * k);
      std::memcpy(value, w, 4 * k);
      id += 4 * k;
      value += 4 * k;
      pos += k;
      length -= k;
    }
  }
};
}  // namespace umap_pairs

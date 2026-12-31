// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#pragma once

// Included after umap_outgoing_block to share the normal weight calculation.
namespace umap_pairs {
namespace build_detail {
using Size = std::uint64_t;
using Bits = std::uint32_t;
namespace fs = std::filesystem;
constexpr Size span = 65536;

inline Size triangle(Size n) {
  return checked_product(n, n + 1) / 2;
}

struct Staging {
  fs::path dir;
  explicit Staging(const std::string& prefix)
      : dir(prefix + ".pairwork") {
    if (!fs::create_directory(dir))
      Rcpp::stop("UMAP pair scratch directory already exists.");
  }
  ~Staging() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  fs::path bucket(Size id) const { return dir / std::to_string(id); }
  void publish(const std::string& prefix) const {
    const char* names[] = {".pairs.u64", ".tiles.u64", ".offsets.u64"};
    int done = 0;
    try {
      for (auto name : names) {
        // Atomic no-replace, including when a concurrent file appeared.
        fs::create_hard_link(dir / name, prefix + name);
        ++done;
      }
    } catch (...) {
      std::error_code ec;
      while (done) fs::remove(prefix + names[--done], ec);
      throw;
    }
  }
};

struct Packet {
  Size cell;
  Size count;
};

inline void write(std::ofstream& out, const void* data, Size bytes) {
  if (bytes && !out.write(static_cast<const char*>(data), bytes))
    Rcpp::stop("Failed to write UMAP pairs.");
}

inline void finish(std::ofstream& out) {
  out.close();
  if (!out) Rcpp::stop("Failed to close UMAP pairs.");
}

template<class Knn>
void scatter(Knn& graph, const Staging& stage, Size rows, int workers,
             Size tiles, Size stripe, std::vector<Size>& counts) {
  using Id = typename Knn::Index;
  const Size n = graph.vertices(), k = graph.k(), groups = counts.size();
  std::vector<std::ofstream> files(1 + (groups - 1) / stripe);
  for (Size i = 0; i < files.size(); ++i) {
    files[i].open(stage.bucket(i), std::ios::binary);
    if (!files[i]) Rcpp::stop("Cannot open UMAP pair bucket.");
  }
  std::vector<float> distances(rows * k);
  std::vector<UmapNeighbor<Id>> edges(rows * k);
  std::vector<Size> words(rows * k), ends(tiles);
  for (Size first = 0; first < n;) {
    Rcpp::checkUserInterrupt();
    const Size count = std::min({rows, span - first % span, n - first});
    // The global scale floor applies only if all distances are zero.
    // In that case every membership is exactly one, for any sigma.
    umap_outgoing_block(graph, first + 1, count, 0., workers, false,
                        distances, edges);
    std::fill(ends.begin(), ends.end(), 0);
    for (Size i = 0; i < count * k; ++i) {
      if (i % k && edges[i - 1].target == edges[i].target)
        Rcpp::stop("Repeated UMAP neighbor.");
      if (edges[i].weight > 0) ++ends[(edges[i].target - 1) / span];
    }
    Size offset = 0;
    for (auto& end : ends) {
      const auto size = end;
      end = offset;
      offset += size;
    }
    for (Size r = 0; r < count; ++r) {
      const Size a = first + r;
      for (Size j = r * k; j < (r + 1) * k; ++j) {
        const auto& edge = edges[j];
        if (edge.weight <= 0) continue;
        const Size b = edge.target - 1;
        const Size low = std::min(a, b) % span, high = std::max(a, b) % span;
        // Positive floats leave the sign bit free for the orientation.
        Bits value;
        std::memcpy(&value, &edge.weight, 4);
        words[ends[b / span]++] = (low << 48) | (high << 32) |
          (Size(a > b) << 31) | value;
      }
    }
    const Size tile = first / span;
    for (Size i = 0, start = 0; i < tiles; start = ends[i++]) {
      if (ends[i] == start) continue;
      const Size lo = std::min(tile, i), hi = std::max(tile, i);
      const Size cell = groups - triangle(tiles - lo) + hi - lo;
      const Packet packet{cell, ends[i] - start};
      auto& out = files[cell / stripe];
      write(out, &packet, sizeof(packet));
      write(out, words.data() + start, packet.count * sizeof(Size));
      counts[cell] += packet.count;
    }
    first += count;
  }
  for (auto& file : files) finish(file);
}

inline void gather(const fs::path& path, Size first, Size last,
                   const std::vector<Size>& starts, std::vector<Size>& words) {
  auto cursor = starts;
  std::ifstream input(path, std::ios::binary);
  if (!input) Rcpp::stop("Cannot read UMAP pair bucket.");
  Packet packet;
  while (input.peek() != std::char_traits<char>::eof()) {
    if (!input.read(reinterpret_cast<char*>(&packet), sizeof(packet)) ||
        !packet.count || packet.count > words.max_size())
      Rcpp::stop("Invalid UMAP pair packet.");
    const Size bytes = packet.count * sizeof(Size);
    if (packet.cell < first || packet.cell >= last) {
      input.seekg(bytes, std::ios::cur);
      if (!input) Rcpp::stop("Cannot skip UMAP pair packet.");
      continue;
    }
    const Size i = packet.cell - first;
    if (packet.count > starts[i + 1] - cursor[i] ||
        !input.read(reinterpret_cast<char*>(words.data() + cursor[i]), bytes))
      Rcpp::stop("Truncated UMAP pair packet.");
    cursor[i] += packet.count;
  }
  if (!input.eof() || input.bad() ||
      !std::equal(cursor.begin(), cursor.end() - 1, starts.begin() + 1))
    Rcpp::stop("Incomplete UMAP pair bucket.");
}

inline Bits unite(Bits first, Bits second) {
  float a, b;
  std::memcpy(&a, &first, 4);
  std::memcpy(&b, &second, 4);
  a = std::min(1.0f, umap_fuzzy_union(a, b));
  std::memcpy(&first, &a, 4);
  return first;
}

// Only the endpoint key participates in the sort. Stable scatter keeps
// the two memberships of a reciprocal pair in input order. A tile has
// no more than two records per key, and fuzzy union is symmetric.
inline void sort_keys(Size* words, Size count, Size* scratch) {
  if (!scratch || count < 1024) {
    std::sort(words, words + count);
    return;
  }
  for (int shift = 32; shift < 64; shift += 8) {
    Size bins[256] = {};
    for (Size i = 0; i < count; ++i)
      ++bins[(words[i] >> shift) & 255];
    Size sum = 0;
    for (auto& slot : bins) {
      const auto n = slot;
      slot = sum;
      sum += n;
    }
    for (Size i = 0; i < count; ++i)
      scratch[bins[(words[i] >> shift) & 255]++] = words[i];
    std::swap(words, scratch);
  }
}

// Each sorted key occurs once or twice. The two orientations use precisely
// the ordinary fuzzy union, without quantizing the resulting weight.
inline Size collapse(std::vector<Size>& words, Size begin, Size end,
                     Size* scratch) {
  if (begin == end) return 0;
  sort_keys(words.data() + begin, end - begin, scratch);
  Size dest = begin;
  for (Size j = begin; j < end;) {
    const Size item = words[j++], key = item >> 32;
    Bits bits = item & 0x7fffffff;
    if (j < end && (words[j] >> 32) == key) {
      const Bits other = words[j++] & 0x7fffffff;
      bits = unite(bits, other);
    }
    words[dest++] = (Size(bits) << 32) | ((key & 65535) << 16) | (key >> 16);
  }
  return dest - begin;
}

inline void save(const fs::path& path, const std::vector<Size>& data) {
  std::ofstream out(path, std::ios::binary);
  write(out, data.data(), data.size() * sizeof(Size));
  finish(out);
}

inline Size assemble(const Staging& stage, Size n, Size tiles, Size stripe,
                     Size capacity, int workers, std::vector<Size>& counts) {
  std::vector<Size> offsets(n + 1);
  std::ofstream out(stage.dir / ".pairs.u64", std::ios::binary);
  if (!out) Rcpp::stop("Cannot create UMAP pair file.");
  const Size groups = counts.size();
  Size total = 0, low = 0;
  for (Size first = 0; first < groups;) {
    Rcpp::checkUserInterrupt();
    const auto path = stage.bucket(first / stripe);
    const Size end = std::min(groups, (first / stripe + 1) * stripe);
    std::vector<Size> starts;
    starts.reserve(end - first + 1);
    starts.push_back(0);
    Size last = first;
    while (last < end && counts[last] <= capacity - starts.back()) {
      starts.push_back(starts.back() + counts[last]);
      ++last;
    }
    if (first == last) Rcpp::stop("UMAP pair cell exceeds RAM budget.");
    std::vector<Size> words(starts.back());
    gather(path, first, last, starts, words);
    if (last == end && !fs::remove(path))
      Rcpp::stop("Failed to retire UMAP pair bucket.");
    std::unique_ptr<Size[]> scratch;
    if (words.size() >= 1024 && words.size() <= capacity / 2)
      scratch.reset(new Size[words.size()]);
    parallel_rows(last - first, workers, [&](Size from, Size to, int) {
      for (Size i = from; i < to; ++i)
        counts[first + i] = collapse(words, starts[i], starts[i + 1],
          scratch ? scratch.get() + starts[i] : nullptr);
    });
    for (Size g = first; g < last; ++g) {
      while (g >= groups - triangle(tiles - low - 1)) ++low;
      const Size high = low + g - (groups - triangle(tiles - low));
      const Size pos = starts[g - first], length = counts[g];
      for (Size j = pos; j < pos + length; ++j) {
        const Size a = low * span + (words[j] & 65535);
        const Size b = high * span + ((words[j] >> 16) & 65535);
        if (a >= b || b >= n) Rcpp::stop("Invalid UMAP pair endpoints.");
        ++offsets[a + 1];
        ++offsets[b + 1];
      }
      if (length) write(out, words.data() + pos, length * sizeof(Size));
      counts[g] = total;
      total += length;
    }
    first = last;
  }
  finish(out);
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
  if (!total || offsets.back() != 2 * total)
    Rcpp::stop("Invalid UMAP pair counts.");
  counts.push_back(total);
  save(stage.dir / ".tiles.u64", counts);
  save(stage.dir / ".offsets.u64", offsets);
  return offsets.back();
}
}  // namespace build_detail

template<class Knn>
std::uint64_t build(Knn& graph, const std::string& prefix,
                    std::uint64_t budget, int workers) {
  using namespace build_detail;
  const Size n = graph.vertices(), k = graph.k();
  if (n < 2 || k < 1 || k >= n || workers < 1 ||
      checked_product(n, k) > (Size(1) << 52) - 1)
    Rcpp::stop("Invalid UMAP pair dimensions.");
  const Size tiles = 1 + (n - 1) / span, groups = triangle(tiles);
  const Size stripe = std::min(groups, std::max<Size>(
    workers, 1 + (groups - 1) / 128));
  const Size metadata = checked_product(8, groups + 1);
  const Size fixed = checked_product(8, n + 1) + 16 * (stripe + tiles + 2) +
    (16ull << 20);
  if (budget < fixed || budget - fixed < metadata ||
      budget - fixed - metadata < 64 * k)
    Rcpp::stop("Insufficient UMAP pair construction memory.");
  const Size spare = budget - fixed - metadata;
  const Size rows = std::min({span, n, spare / (64 * k)});
  // The input streams may keep their largest ID and distance buffers.
  const Size retained = rows * k * (sizeof(typename Knn::Index) + 4);
  const Size capacity = std::min<Size>((2ull << 30) / sizeof(Size),
                                       (spare - retained) / sizeof(Size));
  Staging stage(prefix);
  std::vector<Size> counts;
  counts.reserve(groups + 1);
  counts.resize(groups);
  scatter(graph, stage, rows, workers, tiles, stripe, counts);
  const Size directed = assemble(stage, n, tiles, stripe, capacity,
                                 workers, counts);
  stage.publish(prefix);
  return directed;
}
}  // namespace umap_pairs

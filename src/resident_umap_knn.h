// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#pragma once

// Build the same fuzzy union as the tile writer, entirely in memory.
// The KNN is disposable only after it has been read into private storage.
namespace resident_knn {
using Word = resident_umap::Count;
using Id = resident_umap::Id;
using Slot = std::atomic<Word>;
using resident_umap::bits_float;
using resident_umap::float_bits;
constexpr auto relaxed = std::memory_order_relaxed;
constexpr Word final_bit = Word(1) << 63;
constexpr Word segment = Word(1) << 22;

class Slots {
  std::vector<std::unique_ptr<Slot[]>> pages;
 public:
  explicit Slots(Word count) : pages(1 + (count - 1) / segment) {
    for (auto& page : pages) {
      const Word size = std::min(count, segment);
      page.reset(new Slot[size]);
      count -= size;
    }
  }

  Slot& operator[](Word index) {
    return pages[index / segment][index % segment];
  }

  // As each input segment is consumed, return it before touching further
  // output pages. The final vector is reserved once at its exact size.
  void release(Word& freed, Word end) {
    while (freed < end / segment) pages[freed++].reset();
  }
};

inline void read(KnnGraphSource& source, Slots& slots) {
  const Word n = source.vertices(), k = source.k();
  const Word chunk = std::max<Word>(1, segment / k);
  for (Word first = 0; first < n; first += chunk) {
    Rcpp::checkUserInterrupt();
    source.visit(first + 1, std::min(n - first, chunk),
        [&](Word row, Id neighbor, float distance, Word, int column) {
      slots[(row - 1) * k + column].store(
        (Word(float_bits(distance)) << 32) | (neighbor - 1), relaxed);
    });
  }
  source.close();
}

inline void membership(Slots& slots, Slot* cursor, Word n, int k,
                       int workers) {
  std::vector<float> distances(Word(workers) * k);
  std::vector<Id> ids(Word(workers) * k);
  std::atomic<bool> invalid{false};
  parallel_rows(n, workers, [&](Word begin, Word end, int t) {
    auto* d = distances.data() + Word(t) * k;
    auto* order = ids.data() + Word(t) * k;
    for (Word i = begin; i < end; ++i) {
      for (int j = 0; j < k; ++j) {
        const auto item = slots[i * k + j].load(relaxed);
        d[j] = bits_float(item >> 32);
        order[j] = static_cast<Id>(item);
      }
      std::sort(order, order + k);
      if (std::adjacent_find(order, order + k) != order + k)
        invalid.store(true, relaxed);
      const auto scale = umap_membership_scale(d, k, 0.);
      for (int j = 0; j < k; ++j) {
        auto& slot = slots[i * k + j];
        const Id target = static_cast<Id>(slot.load(relaxed));
        const float w = d[j] <= scale.rho ? 1.0f :
          std::exp(-(d[j] - scale.rho) / scale.sigma);
        slot.store(w > 0 ? (Word(float_bits(w)) << 32) | target : 0,
                   relaxed);
        if (w > 0) cursor[std::min<Word>(i, target)].fetch_add(1, relaxed);
      }
    }
  });
  if (invalid) Rcpp::stop("Repeated resident UMAP neighbor.");
}

// Each unordered pair is owned by its smaller endpoint. A worker takes
// one as-yet unplaced record, writes it to a unique destination, then
// carries on with the displaced record. The high bit marks a final slot.
// Each claim, displacement and destination assignment is indivisible.
inline void distribute(Slots& slots, Slot* cursor, Word count, Word k,
                       int workers) {
  std::atomic<bool> invalid{false};
  parallel_rows(count, workers, [&](Word first, Word end, int) {
    for (Word i = first; i < end; ++i) {
      auto& slot = slots[i];
      Word word = slot.load(relaxed);
      if (!word || (word & final_bit) ||
          !slot.compare_exchange_strong(word, 0, relaxed)) continue;
      Word pos = i;
      while (word) {
        const Word a = pos / k, b = static_cast<Id>(word);
        pos = cursor[std::min(a, b)].fetch_add(1, relaxed);
        if (pos >= count || (word & final_bit)) {
          invalid.store(true, relaxed);
          break;
        }
        const Word item = final_bit | (std::max(a, b) << 32) |
          (Word(a > b) << 31) | (word >> 32);
        word = slots[pos].exchange(item, relaxed);
      }
    }
  });
  if (invalid) Rcpp::stop("Invalid resident UMAP pair displacement.");
}

inline void merge(Slots& slots, Slot* sizes, const std::vector<Word>& off,
                  int workers, Word& peak, double budget) {
  const Word n = off.size() - 1;
  std::vector<std::vector<Word>> buffer(workers);
  for (int t = 0; t < workers; ++t) {
    Word longest = 0;
    for (Word i = n * t / workers; i < n * (t + 1) / workers; ++i) {
      if (sizes[i].load(relaxed) != off[i + 1])
        Rcpp::stop("Incomplete resident UMAP pair row.");
      longest = std::max(longest, off[i + 1] - off[i]);
    }
    peak += longest * sizeof(Word);
    if (peak > budget) Rcpp::stop("Resident UMAP hub exceeds RAM budget.");
    buffer[t].resize(longest);
  }
  parallel_rows(n, workers, [&](Word begin, Word end, int t) {
    auto& row = buffer[t];
    for (Word a = begin; a < end; ++a) {
      const Word len = off[a + 1] - off[a];
      for (Word j = 0; j < len; ++j)
        row[j] = slots[off[a] + j].load(relaxed) & ~final_bit;
      std::sort(row.begin(), row.begin() + len);
      Word out = 0;
      for (Word j = 0; j < len;) {
        const Word item = row[j++], target = item >> 32;
        Id bits = item & 0x7fffffffu;
        if (j < len && (row[j] >> 32) == target)
          bits = umap_pairs::build_detail::unite(bits, row[j++] & 0x7fffffff);
        slots[off[a] + out++].store((Word(bits) << 32) | target, relaxed);
      }
      sizes[a].store(out, relaxed);
    }
  });
}

inline resident_umap::ResidentPairs build(
    KnnGraphSource& source, int threads, Word reserve, Word spectral,
    Word fit, double budget, double& input_time) {
  const Word n = source.vertices(), cells = source.edges(), k = source.k();
  const int workers = static_cast<int>(std::min<Word>(n, threads));
  Word peak = reserve + 2 * segment * sizeof(Word) +
    (cells + n) * sizeof(Slot) + (n + 1 + workers * k) * sizeof(Word);
  if (peak > budget)
    Rcpp::stop("Resident UMAP KNN construction exceeds RAM budget.");
  const auto start = std::chrono::steady_clock::now();
  Slots slots(cells);
  read(source, slots);
  input_time = std::chrono::duration<double>(
    std::chrono::steady_clock::now() - start).count();
  Rcpp::Rcout << "Resident UMAP: KNN in RAM, computing memberships.\n";
  std::unique_ptr<Slot[]> sizes(new Slot[n]);
  for (Word i = 0; i < n; ++i) sizes[i].store(0, relaxed);
  membership(slots, sizes.get(), n, source.k(), workers);
  Rcpp::checkUserInterrupt();
  resident_umap::WeightedRows data;
  auto& offset = data.offsets;
  offset.resize(n + 1);
  for (Word i = 0; i < n; ++i) {
    offset[i + 1] = offset[i] + sizes[i].load(relaxed);
    sizes[i].store(offset[i], relaxed);
  }
  distribute(slots, sizes.get(), cells, k, workers);
  Rcpp::checkUserInterrupt();
  merge(slots, sizes.get(), offset, workers, peak, budget);
  Word total = 0;
  for (Word i = 0; i < n; ++i) total += sizes[i].load(relaxed);
  const Word base = (n + 1 + total) * sizeof(Word);
  if (!total || base + std::max(spectral, fit + 12 * n + 8) > budget)
    Rcpp::stop("Resident UMAP paired fit exceeds RAM budget.");
  data.pairs.reserve(total);
  Word freed = 0;
  Id maximum = 0;
  for (Word i = 0; i < n; ++i) {
    const Word first = offset[i], length = sizes[i].load(relaxed);
    offset[i] = data.pairs.size();
    for (Word j = 0; j < length; ++j) {
      const Word word = slots[first + j].load(relaxed);
      maximum = std::max(maximum, static_cast<Id>(word >> 32));
      data.pairs.push_back(word);
    }
    slots.release(freed, offset[i + 1]);
    if ((i & 0xfffff) == 0) Rcpp::checkUserInterrupt();
  }
  offset[n] = total;
  return resident_umap::ResidentPairs(std::move(data), bits_float(maximum),
                                      peak);
}
}  // namespace resident_knn

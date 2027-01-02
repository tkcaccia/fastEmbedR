// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#pragma once

// Group reciprocal pairs by the exact dates of their updates. This is only
// valid for synchronous deltas. All reads during an epoch see one layout.
class UmapPairSchedule {
  using Word = std::uint64_t;
  using Bits = std::uint32_t;
  using Clock = std::chrono::steady_clock;
  umap_due::Plan plan;
  Word gpu = 0, ram = 0;
  std::unique_ptr<Word[]> hot;
  std::unique_ptr<PositionedGraphFile> cold;
  UmapRankProgress setup;
  Word steps = 0, draws = 0, prior_steps = 0, prior_draws = 0;
  int next_epoch = 0;

  struct Batch {
    void* context;
    int rank, epoch;
    UmapRankProgress& progress;
    UmapPairBlock* cells;
    Word* data;
    Bits blocks = 0, used = 0;
    Word base = 0;
    bool cached = false;

    void flush(bool scatter = false, const Word* direct = nullptr) {
      if (!used) return;
      const auto started = Clock::now();
      if (fastembedr_massive_umap_multigpu_due(context, rank, cells,
            blocks, cached ? nullptr : (direct ? direct : data), used,
            epoch, base, scatter))
        throw std::runtime_error(fastembedr_cuda_embedding_last_error());
      progress.step_seconds += std::chrono::duration<double>(
        Clock::now() - started).count();
      progress.blocks += blocks;
      progress.upload += 16ull * blocks;
      if (!cached) {
        progress.upload += 8ull * used;
        progress.pairs += used;
      }
      blocks = 0;
      used = 0;
    }
  };

 public:
  explicit UmapPairSchedule(const umap_due::Table& table) : plan(table) {}
  static constexpr Word workspace() {
    return umap_due::Plan::workspace_bytes() + 8 * 262144 + 16 * 2048;
  }

  void count(Word word) { plan.add(Bits(word >> 32)); }

  Word finish_count(Word device_words) {
    plan.finish();
    gpu = std::min(plan.size(), device_words);
    return plan.size() - gpu;
  }

  template<class Scan>
  void pack(Scan scan, Word capacity, Word host_words,
      const std::filesystem::path& path, void* ctx, int rank, int epoch) {
    ram = std::min(host_words, plan.size() - gpu);
    if (ram) hot.reset(new Word[ram]);
    const Word disk = plan.size() - gpu - ram;
    std::ofstream out;
    if (disk) {
      out.exceptions(std::ios::badbit | std::ios::failbit);
      out.open(path, std::ios::binary | std::ios::trunc);
    }
    const Word limit = std::min<Word>(262144, capacity);
    std::vector<Word> words(limit);
    std::vector<UmapPairBlock> cells(std::min<Word>(limit / 4, 2048));
    Batch batch{ctx, rank, epoch, setup, cells.data(), words.data()};
    auto emit = [&](Word pos, const Word* src, Word n) {
      while (n && pos < gpu) {
        if (batch.used == limit || batch.blocks == cells.size())
          batch.flush(true);
        const auto take = std::min({gpu - pos, limit - batch.used, n});
        batch.cells[batch.blocks++] = {batch.used, Bits(take),
          Bits(pos), Bits(pos >> 32)};
        std::copy_n(src, take, batch.data + batch.used);
        src += take;
        batch.used += Bits(take);
        pos += take;
        n -= take;
      }
      if (n && pos < gpu + ram) {
        const auto take = std::min(gpu + ram - pos, n);
        std::copy_n(src, take, hot.get() + (pos - gpu));
        pos += take;
        src += take;
        n -= take;
      }
      if (n) {
        out.seekp(std::streamoff(8 * (pos - gpu - ram)));
        out.write(reinterpret_cast<const char*>(src), 8 * n);
      }
    };
    scan([&](Word word, Bits x, Bits y) {
      plan.pack(Bits(word >> 32), Word(x) | (Word(y) << 32), emit);
    });
    plan.seal(emit);
    // A resumed fit reconstitutes the cache, never the old gradients.
    for (int e = 0; e < epoch; ++e) {
      plan.spans(e, [&](Word, Word n, unsigned action) {
        if (!action) return;
        prior_steps += 2 * n;
        prior_draws += 2 * n * (action - 1);
      });
    }
    next_epoch = epoch;
    batch.flush(true);
    if (setup.pairs != gpu)
      throw std::runtime_error("Incomplete CUDA UMAP pair cache.");
    if (disk) {
      out.close();
      cold.reset(new PositionedGraphFile(path.string(), 8 * disk));
    }
  }

  UmapRankProgress epoch(void* ctx, int rank, int e, bool initial,
      std::vector<UmapPairBlock>& blocks, std::vector<Word>& scratch,
      Word update_rows) {
    const auto start = Clock::now();
    if (e != next_epoch)
      throw std::runtime_error("Unexpected CUDA UMAP epoch.");
    UmapRankProgress result;
    Batch batch{ctx, rank, e, result, blocks.data(), scratch.data()};
    // A launch spans many 4096-pair cells. Merge adjacent reads within
    // this batch only, without crossing gaps, ranks or the host cache.
    // The CUDA submitter consumes its input before returning.
    Word offset = 0, pending = 0;
    auto drain = [&](bool submit) {
      const Word* direct = nullptr;
      if (pending) {
        auto* dst = batch.data + (batch.used - pending);
        if (offset < gpu + ram) {
          const auto* src = hot.get() + (offset - gpu);
          if (submit && pending == batch.used) direct = src;
          else std::copy_n(src, pending, dst);
        } else {
          cold->read_at(8 * (offset - gpu - ram), 8 * pending, dst);
        }
        pending = 0;
      }
      if (submit) batch.flush(false, direct);
    };
    plan.spans(e, [&](Word pos, Word n, unsigned action) {
      if (!action) return;
      steps += 2 * n;
      draws += 2 * n * (action - 1);
      while (n) {
        const bool use_gpu = pos < gpu;
        if (batch.cached != use_gpu || batch.blocks == blocks.size() ||
            batch.used == scratch.size() ||
            (use_gpu && pos - batch.base > UINT32_MAX - 4096u))
          drain(true);
        if (!batch.used) {
          batch.cached = use_gpu;
          batch.base = use_gpu ? pos : 0;
        }
        Word take = std::min<Word>({4096, n, scratch.size() - batch.used});
        if (use_gpu) take = std::min(take, gpu - pos);
        else {
          if (pos < gpu + ram) take = std::min(take, gpu + ram - pos);
          if (pending && (pos != offset + pending || pos == gpu + ram))
            drain(false);
          if (!pending) offset = pos;
          pending += take;
        }
        batch.cells[batch.blocks++] = {use_gpu ? Bits(pos - batch.base) :
          batch.used, Bits(take), action, 0};
        batch.used += Bits(take);
        n -= take;
        pos += take;
      }
    });
    drain(true);
    result.graph_seconds = std::max(0., std::chrono::duration<double>(
      Clock::now() - start).count() - result.step_seconds);
    if (initial) {
      result.upload += setup.upload;
      result.pairs += setup.pairs;
      result.blocks += setup.blocks;
    }
    ++next_epoch;
    result.rows = update_rows;
    result.visits = 2 * plan.active();
    result.retained = 2 * gpu;
    return result;
  }

  Word device_pairs() const { return gpu; }
  Word host_pairs() const { return ram; }
  Word disk_bytes() const { return 8 * (plan.size() - gpu - ram); }
  Word positives() const { return steps; }
  Word negatives() const { return draws; }
  bool verified() const {
    return next_epoch == 200 && steps + prior_steps == 2 * plan.visits() &&
      draws + prior_draws == 2 * plan.draws();
  }
};

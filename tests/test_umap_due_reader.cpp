// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
// Host-only contract test for the CUDA schedule feeder.
#include <cassert>
#include <chrono>
#include <climits>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <numeric>
#include <vector>
#include "../src/umap_due.h"

using Word = std::uint64_t;
struct PositionedGraphFile {
  mutable std::ifstream input;
  const Word* fixture = nullptr;
  static inline Word reads = 0, bytes = 0;
  explicit PositionedGraphFile(const Word* w) : fixture(w) {}
  PositionedGraphFile(const std::string& path, Word n)
      : input(path, std::ios::binary) {
    assert(std::filesystem::file_size(path) == n);
  }
  void read_at(Word pos, Word n, Word* dest) const {
    if (fixture) {
      std::memcpy(dest, fixture + pos / 8, n);
      return;
    }
    input.seekg(pos);
    input.read(reinterpret_cast<char*>(dest), n);
    assert(input);
    ++reads;
    bytes += n;
  }
};
struct UmapRankProgress {
  double graph_seconds = 0, step_seconds = 0, visits = 0, rows = 0;
  Word retained = 0, upload = 0, pairs = 0, blocks = 0;
};
struct UmapPairBlock { unsigned first, count, a, b; };
struct Probe {
  std::vector<Word> gpu;
  Word visits = 0, signature = 0;
  void add(Word v) { signature = signature * 1099511628211ULL + v; }
};
const char* fastembedr_cuda_embedding_last_error() { return "mock error"; }
int fastembedr_massive_umap_multigpu_due(void* ctx, int rank, UmapPairBlock* q,
    unsigned blocks, const Word* data, unsigned n, int epoch, Word base,
    bool scatter) {
  auto& p = static_cast<Probe*>(ctx)[rank];
  p.add(epoch); p.add(n); p.add(blocks); p.add(base);
  for (unsigned i = 0; i < blocks; ++i) {
    auto cell = q[i];
    assert(cell.count && cell.first + cell.count <= (data ? n :
      p.gpu.size() - base));
    p.add(cell.first); p.add(cell.count); p.add(cell.a); p.add(cell.b);
    for (unsigned j = cell.first; j < cell.first + cell.count; ++j) {
      Word xy = data ? data[j] : p.gpu.at(base + j);
      assert(unsigned(xy) + 1000000 == xy >> 32);
      if (scatter) p.gpu.at(cell.a + j - cell.first) = xy;
      else ++p.visits;
      p.add(xy);
    }
  }
  return 0;
}

#include "../src/umap_pair_schedule.h"

int fastembedr_massive_umap_multigpu_pairs(void*, int, UmapPairBlock*,
    unsigned, const Word*, unsigned, int, Word, bool) {
  throw std::runtime_error("Unexpected unscheduled replay.");
}

#include "../src/umap_pair_owner.h"

// All pairs share one tile, but only the second rank has scheduled work.
// The GPU stores 17 records. The surplus 40 words from rank zero must
// flow to rank one rather than forcing a spill to disk.
void check_shared_cache(const umap_due::Table& table) {
  struct Scratch {
    std::filesystem::path bucket(int) const { return {}; }
  };
  std::vector<Word> starts(137, 194);
  std::fill_n(starts.begin(), 16, 0);
  Word raw[194];
  for (unsigned i = 0; i < 194; ++i) {
    const Word w = i < 97 ? 0x3a800000 : 0x3f800000;
    raw[i] = (w << 32) | (((1000000 + i) & 65535u) << 16) | i;
  }
  PositionedGraphFile file(raw);
  std::vector<UmapPairOwner> owners;
  Probe gpu[2];
  for (int r = 0; r < 2; ++r) {
    owners.emplace_back(starts, 1048576, r, 2, 33);
    owners.back().plan(17 * 8);
    gpu[r].gpu.resize(17);
  }
  umap_prepare_pair_team(owners, file, table, Scratch{}, 80, gpu, 0);
  for (int r = 0; r < 2; ++r) {
    auto& plan = owners[r].schedule();
    assert(plan.host_pairs() == 80u * r && !plan.disk_bytes());
    for (int e = 0; e < 200; ++e)
      owners[r].epoch(file, gpu, r, e, !e, .005f, 524288);
    assert(plan.verified() && gpu[r].visits == r * 97u * 199u);
  }
}

int main(int argc, char** argv) {
  assert(argc == 2 && !std::filesystem::exists(argv[1]));
  umap_due::Table table;
  check_shared_cache(table);
  for (unsigned start : {0, 63}) {
    UmapPairSchedule schedule(table);
    auto scan = [](auto accept) {
      for (unsigned i = 0; i < 90017; ++i) {
        const float weight = 1.f - .17f * (i % 5);
        unsigned bits;
        std::memcpy(&bits, &weight, 4);
        accept(Word(bits) << 32, i, i + 1000000);
      }
    };
    scan([&](Word w, unsigned, unsigned) { schedule.count(w); });
    Probe probe;
    probe.gpu.resize(5017);
    std::vector<Word> scratch(16391);
    std::vector<UmapPairBlock> cells(8);
    assert(schedule.finish_count(probe.gpu.size()) == 90017 - 5017);
    schedule.pack(scan, scratch.size(), 18601, argv[1], &probe, 0, start);
    for (unsigned e = start; e < 200; ++e)
      schedule.epoch(&probe, 0, e, e == start, cells, scratch, 90017);
    assert(schedule.verified() && 2 * probe.visits == schedule.positives());
    std::cout << start << " " << probe.signature << "\n";
  }
  std::filesystem::remove(argv[1]);
  const auto reads = PositionedGraphFile::reads;
  const auto bytes = PositionedGraphFile::bytes;
  std::cout << "payload " << bytes << " reads " << reads << "\n";
  assert(reads && reads * 4096 * 8 < bytes);
}

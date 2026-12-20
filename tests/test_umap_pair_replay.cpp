// Compile with a C++17 compiler and -pthread. No CUDA device is required.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <future>
#if defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <mach/mach.h>
#endif
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace Rcpp {
void checkUserInterrupt() {}
}

using U64 = std::uint64_t;
static U64 read_u64(const unsigned char* p) {
  U64 value;
  std::memcpy(&value, p, 8);
  return value;
}

struct GraphFile {
  std::vector<U64> entries;
  GraphFile() = default;
  GraphFile(const std::string& path, U64 bytes, const std::string&) {
    const U64 degree = path == "sparse" ? 2 : 8;
    for (U64 i = 0; i < bytes / 8; ++i) entries.push_back(degree * i);
  }
  const unsigned char* read(U64 start, U64 bytes) const {
    assert(start + bytes <= entries.size() * 8);
    return reinterpret_cast<const unsigned char*>(entries.data()) + start;
  }
};

#include "../src/umap_pair_reader.h"

// Short cells exercise the bounded read-ahead lines used by sparse grids.
// Each point links to its two cyclic neighbours, with a row-specific step.
static void sparse_strips() {
  using namespace umap_pairs;
  constexpr Count tiles = 40, n = tiles * width, arcs = 2 * n;
  GraphFile file, directory;
  for (Count a = 0; a < tiles; ++a) {
    for (Count b = a; b < tiles; ++b) {
      directory.entries.push_back(file.entries.size());
      const Count step = std::min(b - a, tiles - (b - a));
      if (!step || step == tiles / 2) continue;
      for (Count i = step - 1; i < width; i += tiles / 2 - 1)
        file.entries.push_back((Count(0x3f800000) << 32) | (i << 16) | i);
    }
  }
  directory.entries.push_back(file.entries.size());
  assert(file.entries.size() == n);
  Reader reader(n, arcs, "sparse", file, directory, Reader::workspace(n, arcs));
  const auto used = reader.retain(0, 274u << 20, 4);
  assert(used <= 18u << 20 && reader.workers() == 4);
  std::vector<Word> ids(2 * width), bits(2 * width);
  for (Count t = 0; t < tiles; ++t) {
    reader.read(2 * width * t, ids.size(), ids.data(), bits.data());
    for (Count i = 0; i < width; ++i) {
      const Count step = 1 + i % (tiles / 2 - 1);
      const Count a = (t + step) % tiles, b = (t + tiles - step) % tiles;
      assert(ids[2*i] == std::min(a, b) * width + i + 1);
      assert(ids[2*i+1] == std::max(a, b) * width + i + 1);
      assert(bits[2*i] == 0x3f800000 && bits[2*i] == bits[2*i+1]);
    }
  }
}

int main() {
  sparse_strips();
  using namespace umap_pairs;
  constexpr double mib = 1024. * 1024;
  assert(cpu_overhead(32*mib) == 0);
  assert(cpu_overhead(2048*mib) == 1984*mib);
  assert(replay_room(640*mib, 3072*mib, 2840*mib) == 40*mib);
  assert(replay_room(640*mib, 3072*mib, 3000*mib) == 0);
  assert(replay_room(640*mib, 3072*mib, 2200*mib) == 640*mib);
  constexpr Count tiles = 8, n = tiles * width, arcs = 8 * n;
  GraphFile pairs, directory;
  // Each row has four neighbors in each of two adjacent tiles.
  for (Count a = 0; a < tiles; ++a) {
    for (Count b = a; b < tiles; ++b) {
      directory.entries.push_back(pairs.entries.size());
      if (b != a + 1 && !(a == 0 && b == tiles - 1)) continue;
      for (Count i = 0; i < width; ++i) {
        for (Count j = 0; j < 4; ++j) {
          auto target = (i / 4) * 4 + j;
          pairs.entries.push_back((Count(0x3f800000 - j) << 32) |
                                  (target << 16) | i);
        }
      }
    }
  }
  directory.entries.push_back(pairs.entries.size());
  assert(2 * pairs.entries.size() == arcs);
  // Fill, replay, then destroy an interval before the next stage.
  for (int pass = 0; pass < 2; ++pass) {
    Reader scan(n, arcs, "", pairs, directory, Reader::workspace(n, arcs));
    assert(scan.retain_interval(0, arcs, 0) == 0);
    assert(scan.retain_interval(0, arcs, 8 * width + 7) == 8 * width);
    std::vector<Word> a(width), b(width), c(width), d(width);
    scan.read(0, width, a.data(), b.data());
    scan.read(0, width, c.data(), d.data());
    assert(a == c && b == d && scan.replayed() == width);
  }
  auto run = [&](int workers, Count room) {
    Reader reader(n, arcs, "", pairs, directory, Reader::workspace(n, arcs));
    const Count budget = (256u << 20) + room;
    const auto used = reader.retain(29, budget, workers);
    assert(used <= budget - (256u << 20) && reader.workers() <= Count(workers));
    assert((reader.workers() > 1) == (workers > 1 && room != 4 * arcs));
    if (room < 4 * arcs) {
      assert(reader.packed_bytes() > 0 && reader.packed_bytes() < 4 * arcs);
      assert(reader.workspace_added() + reader.packed_bytes() == used);
      assert(reader.packed_bytes() % (8 * width) != 0);
    }
    std::vector<Word> ids(arcs), weights(arcs);
    reader.read(0, arcs, ids.data(), weights.data());
    for (Count i = 0; i < n; ++i) {
      const Count t = i / width;
      const Count a = (t + tiles - 1) % tiles, b = (t + 1) % tiles;
      for (Count j = 0; j < 8; ++j) {
        const Count dst = j < 4 ? std::min(a, b) : std::max(a, b);
        const Count local = (i % width) / 4 * 4 + j % 4;
        assert(ids[8 * i + j] == dst * width + local + 1);
        assert(weights[8 * i + j] == 0x3f800000 - (dst < t ? i : j) % 4);
      }
    }
    const Count built = reader.assembled();
    std::vector<Word> targets(70001), bits(70001);
    for (Count p = 29; p < arcs;) {
      const Count len = std::min<Count>(targets.size(), arcs - p);
      reader.read(p, len, targets.data(), bits.data());
      assert(!std::memcmp(targets.data(), ids.data() + p, 4 * len));
      assert(!std::memcmp(bits.data(), weights.data() + p, 4 * len));
      p += len;
    }
    assert((reader.replayed() > 0) == (room > 4 * arcs));
    assert(reader.assembled() - built + reader.replayed() == arcs);
  };
  Reader tight(n, arcs, "", pairs, directory, Reader::workspace(n, arcs));
  const Count packed = 4 * arcs;
  const auto reserved = tight.retain(29, (267u << 20) + packed, 8, 1.);
#ifdef __linux__
  assert(reserved == 0);
#else
  assert(reserved == packed);
#endif
  assert(tight.workers() == 1 && tight.workspace_added() == 0);
  Reader suffix(n, arcs, "", pairs, directory, Reader::workspace(n, arcs));
  assert(suffix.retain(arcs / 4, 271u << 20, 8) == 15u << 20);
  assert(suffix.workers() == 1 && suffix.packed_bytes() == 0);
  run(8, packed);
  // A cap below the packed payload splits a cell mid-block. Its
  // remainder must be read once, then shared by the scatter workers.
  run(8, packed - (1u << 20) + 31);
  run(1, packed + (11u << 20));
  run(8, packed + (11u << 20));
  pairs.entries.back() = 0;
  try {
    run(8, packed + (11u << 20));
  } catch (const std::runtime_error&) {
    return 0;
  }
  return 1;
}

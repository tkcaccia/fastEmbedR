// Compile with a C++17 compiler and -pthread. No CUDA device is required.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <future>
#ifdef __linux__
#include <unistd.h>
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
  GraphFile(const std::string&, U64 bytes, const std::string&) {
    for (U64 i = 0; i < bytes / 8; ++i) entries.push_back(8 * i);
  }
  const unsigned char* read(U64 start, U64 bytes) const {
    assert(start + bytes <= entries.size() * 8);
    return reinterpret_cast<const unsigned char*>(entries.data()) + start;
  }
};

#include "../src/umap_pair_reader.h"

int main() {
  using namespace umap_pairs;
  constexpr double mib = 1024. * 1024;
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
  auto run = [&](int workers, Count extra) {
    Reader reader(n, arcs, "", pairs, directory, Reader::workspace(n, arcs));
    const Count budget = (256u << 20) + 4 * arcs + extra;
    const auto used = reader.retain(29, budget, workers);
    assert(used <= budget - (256u << 20) && reader.workers() <= Count(workers));
    assert((reader.workers() > 1) == (workers > 1 && extra > 0));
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
    assert((reader.replayed() > 0) == (extra > 0));
    assert(reader.assembled() - built + reader.replayed() == arcs);
  };
  Reader tight(n, arcs, "", pairs, directory, Reader::workspace(n, arcs));
  const Count packed = 4 * arcs;
  assert(tight.retain(29, (267u << 20) + packed, 8, 1.) == packed);
  assert(tight.workers() == 1 && tight.workspace_added() == 0);
  run(8, 0);
  run(1, 11u << 20);
  run(8, 11u << 20);
  pairs.entries.back() = 0;
  try {
    run(8, 11u << 20);
  } catch (const std::runtime_error&) {
    return 0;
  }
  return 1;
}

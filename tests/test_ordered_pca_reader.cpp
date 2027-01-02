// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
// Host-only scheduler test. CUDA arithmetic is stubbed, never timed.
#include "../src/ordered_pca_cuda.h"
#include <atomic>
#include <cassert>
#include <mutex>
#include <set>
#include <thread>

namespace {
thread_local int selected = 0;
std::atomic<int> contexts{0};
struct Source {
  std::mutex mutex;
  std::set<std::thread::id> owners;
  bool fail = false;

  std::uint64_t nrow() const { return 53; }
  void read_rows(std::uint64_t first, int n, float* out) {
    std::lock_guard<std::mutex> lock(mutex);
    owners.insert(std::this_thread::get_id());
    if (fail && first == 28) throw std::runtime_error("bad block");
    assert(first + n <= nrow());
    for (int i = 0; i < n; ++i) out[i] = first + i;
  }
};
}

extern "C" {
int fastembedr_massive_cuda_current_device(int* id) {
  *id = selected;
  return 0;
}
int fastembedr_massive_cuda_select_device(int id) {
  selected = id;
  return 0;
}
void* fastembedr_massive_pca_cuda_create(int, int, int, const float*,
    const float*, const float*, bool) {
  ++contexts;
  return new int(selected);
}
void fastembedr_massive_pca_cuda_destroy(void* ptr) {
  assert(*static_cast<int*>(ptr) == selected);
  delete static_cast<int*>(ptr);
  --contexts;
}
const char* fastembedr_massive_pca_cuda_error() { return "mock failure"; }
int fastembedr_massive_pca_cuda_project(void* ctx, const float* in, int n,
    float* out) {
  assert(*static_cast<int*>(ctx) == selected);
  std::copy_n(in, n, out);
  return 0;
}
int fastembedr_massive_pca_cuda_cross(void*, const float*, int, float*) {
  return 1;
}
}

int main() {
  for (int readers : {1, 2, 4}) {
    for (bool fail : {false, true}) {
      Source source;
      source.fail = fail;
      std::vector<float> input(4);
      std::uint64_t done = 0;
      const auto caller = std::this_thread::get_id();
      auto commit = [&](std::uint64_t first, int n, const auto& scores) {
        assert(std::this_thread::get_id() == caller && first == done);
        for (int j = 0; j < n; ++j) assert(scores[j] == first + j);
        done += n;
      };
      try {
        auto rows = fastembedr::ordered_pca_cuda(source, 0, 4, 1, 1,
          nullptr, nullptr, nullptr, {0, 1, 2, 3}, input, commit, readers);
        assert(!fail && done == 53);
        assert(rows == std::vector<double>({16, 13, 12, 12}));
      } catch (const std::runtime_error& e) {
        assert(fail && std::string(e.what()) == "bad block" && done == 16);
      }
      assert(source.owners.size() == static_cast<std::size_t>(readers));
      assert(contexts == 0 && selected == 0);
    }
  }
}

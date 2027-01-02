#pragma once

#include "massive_pca_cuda.h"
#include "parallel_executor.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace fastembedr {

// One reusable input and output per device. Parallel reads require a
// position-independent source. Only the caller commits results or calls R.
struct PcaSlot {
  std::vector<float> input;
  std::vector<float> output;
  void* context = nullptr;
  int device = -1;
  int count = 0;

  PcaSlot() = default;
  PcaSlot(const PcaSlot&) = delete;
  PcaSlot& operator=(const PcaSlot&) = delete;

  ~PcaSlot() {
    if (!context) return;
    int previous = -1;
    if (device >= 0) {
      fastembedr_massive_cuda_current_device(&previous);
      fastembedr_massive_cuda_select_device(device);
    }
    fastembedr_massive_pca_cuda_destroy(context);
    if (previous >= 0) fastembedr_massive_cuda_select_device(previous);
  }
};

template <typename Source, typename Commit>
std::vector<double> ordered_pca_cuda(Source& source, std::uint64_t first,
    int batch, int p, int rank, const float* center, const float* scale,
    const float* basis, const std::vector<int>& devices,
    std::vector<float>& input, Commit commit, int readers = 1) {
  const auto n = source.nrow();
  const int width = devices.empty() ? 1 : static_cast<int>(devices.size());
  if (!devices.empty()) {
    for (int i = 0; i < width; ++i) {
      if (devices[i] < 0 || std::find(devices.begin(),
          devices.begin() + i, devices[i]) != devices.begin() + i) {
        throw std::runtime_error("Invalid CUDA PCA devices.");
      }
    }
    if (first || static_cast<std::uint64_t>(width - 1) * batch >= n) {
      throw std::runtime_error("CUDA PCA needs a block on each device.");
    }
  }
  std::vector<PcaSlot> slots(width);
  std::vector<double> rows(width);
  slots.front().input.swap(input);
  ParallelExecutor pool(width);
  auto read = [&](std::int64_t begin, std::int64_t end, int) {
    for (auto i = begin; i < end; ++i) {
      auto& s = slots[i];
      if (s.input.empty()) {
        s.input.resize(static_cast<std::size_t>(batch) * p);
      }
      const auto start = first + static_cast<std::uint64_t>(i) * batch;
      source.read_rows(start, s.count, s.input.data());
    }
  };
  auto process = [&](std::int64_t, std::int64_t, int i) {
    auto& s = slots[i];
    if (!s.context) {
      if (!devices.empty()) {
        s.device = devices[i];
        if (fastembedr_massive_cuda_select_device(s.device)) {
          throw std::runtime_error(fastembedr_massive_pca_cuda_error());
        }
      }
      s.context = fastembedr_massive_pca_cuda_create(
        batch, p, rank, center, scale, basis);
      if (!s.context) {
        throw std::runtime_error(fastembedr_massive_pca_cuda_error());
      }
      s.output.resize(rank ? static_cast<std::size_t>(batch) * rank :
        static_cast<std::size_t>(p) * p);
    }
    const int status = rank ? fastembedr_massive_pca_cuda_project(
      s.context, s.input.data(), s.count, s.output.data()) :
      fastembedr_massive_pca_cuda_cross(
        s.context, s.input.data(), s.count, s.output.data());
    if (status) throw std::runtime_error(fastembedr_massive_pca_cuda_error());
  };
  while (first < n) {
    int active = 0;
    auto next = first;
    for (; active < width && next < n; ++active) {
      auto& s = slots[active];
      s.count = std::min<std::uint64_t>(n - next, batch);
      next += s.count;
    }
    pool.run(active, readers, read);
    pool.run(active, active, process);
    for (int i = 0; i < active; ++i) {
      auto& s = slots[i];
      commit(first, s.count, s.output);
      rows[i] += s.count;
      first += s.count;
    }
  }
  return rows;
}

}  // namespace fastembedr

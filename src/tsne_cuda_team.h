// SPDX-License-Identifier: MIT
#ifndef FASTEMBEDR_TSNE_CUDA_TEAM_H
#define FASTEMBEDR_TSNE_CUDA_TEAM_H

#ifdef FASTEMBEDR_HAS_NCCL
#include <chrono>
#include <future>
#include <nccl.h>
#include <cuda_runtime_api.h>
#include <vector>

// Only CUDA and NCCL startup run on the helper. No R objects, graph
// buffers or thread-local FFT handles are shared with this thread.
struct TsneTeamSetup {
  using Clock = std::chrono::steady_clock;
  double seconds = 0, wait = 0, peer_seconds = 0;

  // Host wall time within the single, borrowed PCA call. The graph
  // callback has its own clock and is excluded from these intervals.
  struct PcaTimes {
    double input = 0, preprocess = 0, workspace = 0, solve = 0;
    std::vector<int> device_rows;
    Clock::time_point last;
    void begin() { last = Clock::now(); }
    void mark(double& seconds) {
      const auto now = Clock::now();
      seconds = std::chrono::duration<double>(now - last).count();
      last = now;
    }
  } pca;

  static PcaTimes* pca_times() noexcept {
    return active ? &active->pca : nullptr;
  }

  static const std::vector<int>& pca_devices() { return active->order; }

  explicit TsneTeamSetup(const std::vector<int>& devices) :
      order(devices), comms(order.size(), nullptr), previous(active) {
    // The first device uploads and screens the PCA input. Initialize
    // the other CUDA contexts concurrently on a single helper. Leave
    // the root free until PCA has acquired its solver workspace.
    auto gate = screened.get_future().share();
    ready = std::async(std::launch::async, [this, gate]() {
      const auto begin = Clock::now();
      for (std::size_t r = 1; r < order.size(); ++r)
        if (cudaSetDevice(order[r]) != cudaSuccess)
          return ncclUnhandledCudaError;
      peer_seconds = elapsed(begin);
      if (!gate.get()) return ncclInvalidUsage;
      const auto init = Clock::now();
      const auto status = ncclCommInitAll(comms.data(),
        static_cast<int>(order.size()), order.data());
      seconds = elapsed(init);
      return status;
    });
    active = this;
  }

  // The R wrapper and PCA callback run on the same thread in separate TUs.
  static void after_screen() noexcept {
    if (active) active->start();
  }

  ncclResult_t take(const std::vector<int>& devices,
                    std::vector<ncclComm_t>& target) noexcept {
    if (devices != order || state == taken) return ncclInvalidArgument;
    const auto begin = Clock::now();
    start();  // A graph without repair may never call after_screen().
    state = taken;
    if (!ready.valid()) return ncclSystemError;
    try {
      const auto status = ready.get();
      wait = elapsed(begin);
      if (status == ncclSuccess) comms.swap(target);
      return status;
    } catch (...) {
      return ncclSystemError;
    }
  }

  ~TsneTeamSetup() {
    // Unlink this scope without exposing a parent while a child is active.
    auto** link = &active;
    while (*link && *link != this) link = &(*link)->previous;
    if (*link) *link = previous;
    if (state == pending) screened.set_value(false);
    if (ready.valid()) ready.wait();
    for (auto comm : comms)
      if (comm) ncclCommAbort(comm);
  }

 private:
  inline static thread_local TsneTeamSetup* active = nullptr;
  const std::vector<int> order;
  std::vector<ncclComm_t> comms;
  TsneTeamSetup* previous;
  std::promise<bool> screened;
  std::future<ncclResult_t> ready;
  enum { pending, launched, taken } state = pending;

  static double elapsed(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
  }
  void start() noexcept {
    if (state != pending) return;
    state = launched;
    screened.set_value(true);
  }
};
#endif
#endif

#ifndef FASTEMBEDR_PAIR_FIT_NATIVE_H
#define FASTEMBEDR_PAIR_FIT_NATIVE_H

#include "pair_fit_plan.hpp"

namespace pairtiles {
struct Timings {
  double fft, attraction, update;
  std::array<U, 5> traffic;
  std::array<U, 4> direct_traffic{};
  U attraction_h2d_bytes = 0, unary_chunks = 0;
  U moment_h2d_bytes = 0, moment_d2h_bytes = 0;
};

class NativeFit {
 public:
  NativeFit(const std::string& graph, const Header& header, int grid,
      U chunk_rows, U host_limit, U device_limit, int id, bool cache_gradients,
      bool direct_reads = false, bool unary_prefix = false,
      bool pinned_downloads = false,
      MomentPlacement moments = MomentPlacement::host, U owner_tiles = 1,
      bool verify_receipt = false);
  ~NativeFit();
  NativeFit(const NativeFit&) = delete;
  NativeFit& operator=(const NativeFit&) = delete;
  void upload(int field, U first, U rows, const float* values);
  void download(int field, U first, U rows, float* values);
  Timings step(float exag, float lr, float momentum, float min_gain,
               float step_norm);
  const OptPlan& plan() const;
  std::string device_identity() const;
 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}

#endif

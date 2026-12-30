// SPDX-License-Identifier: MIT
#ifndef FASTEMBEDR_PCA_CUDA_SHARDS_CUH
#define FASTEMBEDR_PCA_CUDA_SHARDS_CUH

#include "pca_cuda_rsvd.cuh"
#include <cstdint>
#include <future>
#include <memory>
#include <vector>

namespace fastembedr_pca {

// geqrf stores reflectors below the diagonal. Only R enters the second QR.
__global__ void pca_upper(const float* qr, int rows, int s, float* r) {
  for (int j = blockIdx.x; j < s; j += gridDim.x)
    for (int i = threadIdx.x; i < s; i += blockDim.x)
      r[j * s + i] = i <= j ? qr[std::size_t(j) * rows + i] : 0;
}

// Row-distributed randomized SVD with a fixed reduction tree. For each
// sketch Y_i = X_i W = Q_i R_i, stack R_i vertically and factor R = T R'.
// Then X'Q = [X_1'Q_1 ... X_b'Q_b] T. Only the small factors and the
// common right basis cross devices during the power iterations.
class ShardedRsvd {
  struct Stream {
    cudaStream_t id = nullptr;
    Stream() {
      require_cuda(cudaStreamCreateWithFlags(&id, cudaStreamNonBlocking),
        "PCA worker stream");
    }
    ~Stream() { cudaStreamDestroy(id); }
  };
  struct Worker {
    Stream stream;
    RsvdHandleCache handles;
    RsvdWorkspace local;
    float* x = nullptr;
    float* projection = nullptr;
    Worker(int rows, int p, int rank, int extra, std::size_t items)
      : local(rows, p, rank, extra, 0, stream.id, &handles) {
      const auto total = items + std::size_t(rows) * rank;
      require_cuda(cudaMalloc(&x, total * sizeof(float)), "PCA shard");
      projection = x + items;
    }
    ~Worker() {
      cudaStreamSynchronize(stream.id);
      cudaFree(x);
    }
  };
  using Owner = std::unique_ptr<Worker, fastembedr_cuda::DeviceDelete<Worker>>;
  const int n_, p_, rank_, power_, s_, blocks_, stride_;
  const std::vector<int> devices_;
  int root_ = 0;
  RsvdWorkspace merge_;
  std::vector<Owner> workers_;
  std::vector<float> triangles_, factors_, basis_;
  float* products_ = nullptr;

  int start(int i) const { return int(std::int64_t(n_) * i / blocks_); }
  int rows(int i) const { return start(i + 1) - start(i); }
  int owner(int i) const {
    return int(std::int64_t(i) * devices_.size() / blocks_);
  }

  template<typename Work>
  void parallel(Work work) {
    std::vector<std::future<void>> tasks;
    for (int d = 0; d < int(devices_.size()); ++d) {
      tasks.emplace_back(std::async(std::launch::async, [&, d] {
        require_cuda(cudaSetDevice(devices_[d]), "PCA shard device");
        work(d);
      }));
    }
    // Remaining futures join on unwind before any buffer can be released.
    for (auto& task : tasks) task.get();
  }

  void copy(float* dst, int to, const float* src, int from, int count,
            cudaStream_t stream) {
    const auto bytes = std::size_t(count) * sizeof(float);
    require_cuda(to == from ?
      cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream) :
      cudaMemcpyPeerAsync(dst, to, src, from, bytes, stream),
      "PCA row transfer");
  }

  void pass(int d, const float* matrix, float* scores) {
    auto& worker = *workers_[d];
    auto& w = worker.local;
    const auto stream = worker.stream.id;
    const auto ps = std::size_t(p_) * s_;
    const auto ss = std::size_t(s_) * s_;
    const int width = scores ? rank_ : s_;
    require_cuda(cudaMemcpyAsync(w.omega_, basis_.data(),
      std::size_t(width) * p_ * sizeof(float), cudaMemcpyHostToDevice, stream),
      "PCA common basis");
    require_cuda(cudaMemsetAsync(w.invalid_, 0, sizeof(int), stream),
      "PCA local status");
    auto* x = worker.x;
    for (int i = 0; i < blocks_; ++i) {
      if (owner(i) != d) continue;
      const int m = rows(i);
      const int first = start(i);
      if (matrix) {
        // Pad a short final row so every QR uses its queried dimensions.
        if (m < stride_)
          require_cuda(cudaMemset2DAsync(x + m, stride_ * sizeof(float),
            0, sizeof(float), p_, stream), "PCA shard padding");
        for (int j = 0; j < p_; ++j)
          copy(x + std::size_t(j) * stride_, devices_[d],
            matrix + std::size_t(j) * n_ + first, root_, m, stream);
      }
      w.multiply(CUBLAS_OP_N, CUBLAS_OP_N, stride_, width, p_, x, stride_,
        w.omega_, p_, scores ? worker.projection : w.basis_, stride_);
      if (scores) {
        for (int j = 0; j < rank_; ++j)
          copy(scores + std::size_t(j) * n_ + first, root_,
            worker.projection + std::size_t(j) * stride_, devices_[d],
            m, stream);
      } else {
        w.factor(w.basis_, stride_);
        pca_upper<<<s_, 128, 0, stream>>>(w.basis_, stride_, s_,
          w.right_basis_);
        require_cuda(cudaGetLastError(), "PCA triangular factor");
        w.expand(w.basis_, stride_);
        w.multiply(CUBLAS_OP_T, CUBLAS_OP_N, p_, s_, stride_,
          x, stride_, w.basis_, stride_, w.small_, p_);
        require_cuda(cudaMemcpyAsync(triangles_.data() + i * ss,
          w.right_basis_, ss * sizeof(float), cudaMemcpyDeviceToHost,
          stream), "PCA triangular reduction");
        require_cuda(cudaMemcpyAsync(factors_.data() + i * ps,
          w.small_, ps * sizeof(float), cudaMemcpyDeviceToHost,
          stream), "PCA projected reduction");
      }
      x += std::size_t(stride_) * p_;
    }
    w.synchronize_and_validate();
  }

  void reduce() {
    auto& w = merge_;
    const auto bytes = std::size_t(s_) * sizeof(float);
    for (int i = 0; i < blocks_; ++i)
      require_cuda(cudaMemcpy2D(w.basis_ + i * s_, blocks_ * bytes,
        triangles_.data() + std::size_t(i) * s_ * s_, bytes,
        bytes, s_, cudaMemcpyHostToDevice), "PCA stacked QR");
    w.orthonormalize(w.basis_, blocks_ * s_);
    require_cuda(cudaMemcpy(products_, factors_.data(),
      factors_.size() * sizeof(float), cudaMemcpyHostToDevice),
      "PCA stacked products");
    w.multiply(CUBLAS_OP_N, CUBLAS_OP_N, p_, s_, blocks_ * s_,
      products_, p_, w.basis_, blocks_ * s_, w.small_, p_);
  }

 public:
  // Eight logical blocks keep the reduction and GEMM shapes unchanged
  // when the number of physical workers changes on a single server.
  static bool eligible(int n, int p, int s, int count) {
    return count >= 2 && count <= 8 && s > 0 && s <= 256 &&
      n / 8 >= s && n / 8 >= p && p >= s;
  }

  ShardedRsvd(int n, int p, int rank, int extra, int power,
              const std::vector<int>& devices)
    : n_(n), p_(p), rank_(rank), power_(power), s_(rank + extra),
      blocks_(8), stride_(1 + (n - 1) / blocks_), devices_(devices),
      merge_(blocks_ * s_, p, rank, extra, 0, nullptr),
      triangles_(std::size_t(blocks_) * s_ * s_),
      factors_(std::size_t(blocks_) * s_ * p), basis_(std::size_t(s_) * p) {
    if (devices.empty() || devices.size() > std::size_t(blocks_) ||
        power < 0 || n / blocks_ < s_ || s_ > p || s_ > 256)
      throw std::invalid_argument("invalid PCA worker layout");
    require_cuda(cudaGetDevice(&root_), "PCA input device");
    for (int device : devices_)
      workers_.emplace_back(nullptr, fastembedr_cuda::DeviceDelete<Worker>{
        device});
    parallel([&](int d) {
      std::size_t items = 0;
      for (int i = 0; i < blocks_; ++i)
        if (owner(i) == d) items += std::size_t(stride_) * p_;
      workers_[d].reset(new Worker(stride_, p_, rank_, extra, items));
    });
    require_cuda(cudaMalloc(&products_, factors_.size() * sizeof(float)),
      "PCA combined products");
  }

  ~ShardedRsvd() { cudaFree(products_); }

  std::vector<int> device_rows() const {
    std::vector<int> result(devices_.size(), 0);
    for (int i = 0; i < blocks_; ++i) result[owner(i)] += rows(i);
    return result;
  }

  void solve(const float* x, unsigned long long seed, float* scores,
             float* right, float* singular) {
    auto& w = merge_;
    w.initialize_sketch(seed);
    auto* next = w.omega_;
    for (int step = 0; step <= power_; ++step) {
      require_cuda(cudaMemcpy(basis_.data(), next,
        basis_.size() * sizeof(float), cudaMemcpyDeviceToHost),
        "PCA global sketch");
      parallel([&](int d) { pass(d, step == 0 ? x : nullptr, nullptr); });
      reduce();
      if (step < power_) {
        w.orthonormalize(w.small_, p_);
        next = w.small_;
      }
    }
    w.decompose(right, singular);
    w.synchronize_and_validate();
    require_cuda(cudaMemcpy(basis_.data(), right,
      std::size_t(p_) * rank_ * sizeof(float), cudaMemcpyDeviceToHost),
      "PCA common loadings");
    parallel([&](int d) { pass(d, nullptr, scores); });
  }
};

}  // namespace fastembedr_pca
#endif

/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 *
 * Package-owned CUDA embedding, graph, and RAFT-TSVD adapter kernels. The
 * build consumes installed CUDA/cuFFT, CCCL (CUB/Thrust), and optional RAFT
 * headers/libraries; none of those dependency sources or binaries is vendored
 * in fastEmbedR. See inst/THIRD_PARTY_DEPENDENCIES.json.
 */

#include "tsne_fft_diagonal.h"
#include "umap_fuzzy_union.h"
#include "pca_cuda_borrow.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <thread>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <cufft.h>
#include <math_constants.h>
#ifdef FASTEMBEDR_HAS_NCCL
#include <nccl.h>
#include "tsne_cuda_team.h"
#endif

#ifndef CCCL_IGNORE_DEPRECATED_STREAM_REF_HEADER
#define CCCL_IGNORE_DEPRECATED_STREAM_REF_HEADER
#endif
#include <cuda/atomic>
#include <cub/cub.cuh>
#include <cub/version.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include "pca_cuda_rsvd.cuh"
#ifdef FASTEMBEDR_HAS_NCCL
#include "pca_cuda_shards.cuh"
#endif
#include "massive_umap_cuda.h"
#include "umap_due_compact.h"
#ifdef FASTEMBEDR_HAS_ORDERED_SPECTRAL
#include "ordered_provider/spectral_packed_cuda_wire.h"
#endif
#include "tsne_compact_ids.h"
#include "tsne_cuda_input.h"
#include "umap_csr_cache.h"

#ifdef FASTEMBEDR_HAS_RAFT
#include <R_ext/Print.h>
#define printf REprintf
#include <raft/core/device_mdspan.hpp>
#include <raft/core/handle.hpp>
#include <raft/linalg/tsvd.cuh>
#undef printf
#endif

namespace {

#define FASTEMBEDR_CUDA_FLOAT_INF CUDART_INF_F
constexpr double kCudaDoubleInf = 1.7976931348623157e+308;
constexpr double kCudaDoubleMin = 2.2250738585072014e-308;
constexpr int kCudaProjectionMaxK = 128;
constexpr int kCudaScoreMaxK = 64;
constexpr int kCudaSilhouetteMaxLabels = 128;
constexpr int kCudaScoreWidth = 6;

struct EmbedParams {
  int n;
  int k;
  int n_epochs;
  int negative_sample_rate;
  int objective;
  unsigned int seed;
  float learning_rate;
  float a;
  float b;
  float max_weight;
  float repulsion_strength;
};

struct KnnPrepParams {
  int n;
  int k;
  int width;
  int offset;
};

thread_local std::string embedding_last_error;
thread_local bool last_tsne_cuda_graph_capture = false;
thread_local bool last_tsne_incoming = false;
thread_local bool last_tsne_vote = false;
thread_local bool last_umap_cuda_graph_capture = false;
thread_local int last_umap_union_edges = 0;
thread_local std::size_t last_umap_union_bytes = 0;
thread_local double last_umap_graph_seconds = 0.0;
thread_local double last_umap_init_seconds = 0.0;
thread_local double last_umap_optimization_seconds = 0.0;
thread_local double last_tsne_affinity_seconds =
  std::numeric_limits<double>::quiet_NaN();
thread_local double last_tsne_optimization_seconds =
  std::numeric_limits<double>::quiet_NaN();
thread_local double last_tsne_total_seconds =
  std::numeric_limits<double>::quiet_NaN();

void set_embedding_error(const std::string& message) {
  embedding_last_error = message;
}

int fail_cuda(cudaError_t code, const char* where) {
  set_embedding_error(std::string(where) + ": " + cudaGetErrorString(code));
  return 1;
}

int check_cuda(cudaError_t code, const char* where) {
  return code == cudaSuccess ? 0 : fail_cuda(code, where);
}

int check_cuda(cudaError_t code, const std::string& where) {
  return check_cuda(code, where.c_str());
}

std::size_t align_bytes(std::size_t bytes, std::size_t alignment = 256u) {
  return (bytes + alignment - 1u) & ~(alignment - 1u);
}

class CudaWorkspace {
 public:
  explicit CudaWorkspace(bool retain_pool = true) : retain_pool_(retain_pool) {}
  CudaWorkspace(const CudaWorkspace&) = delete;
  CudaWorkspace& operator=(const CudaWorkspace&) = delete;
  ~CudaWorkspace() {
    release();
  }

  int init(std::size_t bytes, const char* label) {
    release();
    capacity_ = align_bytes(bytes);
    offset_ = 0u;
    if (capacity_ == 0u) return 0;
#if CUDART_VERSION >= 11020
    if (retain_pool_) {
      if (configure_pool()) return 1;
      return check_cuda(
        cudaMallocAsync(&base_, capacity_, nullptr),
        std::string("cudaMallocAsync(workspace ") + label + ")"
      );
    }
#endif
    return check_cuda(
      cudaMalloc(&base_, capacity_),
      std::string("cudaMalloc(workspace ") + label + ")"
    );
  }

  template <typename T>
  T* alloc(std::size_t count, const char* label) {
    if (count == 0u) return nullptr;
    const std::size_t bytes = align_bytes(count * sizeof(T));
    if (base_ == nullptr || offset_ + bytes > capacity_) {
      set_embedding_error(
        std::string("CUDA workspace exhausted while allocating ") + label +
        "; requested " + std::to_string(static_cast<unsigned long long>(bytes)) +
        " bytes, remaining " +
        std::to_string(static_cast<unsigned long long>(capacity_ > offset_ ? capacity_ - offset_ : 0u)) +
        " bytes"
      );
      return nullptr;
    }
    unsigned char* ptr = static_cast<unsigned char*>(base_) + offset_;
    offset_ += bytes;
    return reinterpret_cast<T*>(ptr);
  }

 private:
  void release() noexcept {
    if (base_ == nullptr) return;
#if CUDART_VERSION >= 11020
    if (retain_pool_) cudaFreeAsync(base_, nullptr);
    else
#endif
      cudaFree(base_);
    base_ = nullptr;
    capacity_ = 0u;
    offset_ = 0u;
  }

#if CUDART_VERSION >= 11020
  int configure_pool() {
    int device = 0;
    if (check_cuda(cudaGetDevice(&device), "cudaGetDevice(workspace)")) {
      return 1;
    }
    static thread_local int configured_device = -1;
    if (configured_device == device) return 0;
    cudaMemPool_t pool = nullptr;
    if (check_cuda(
          cudaDeviceGetDefaultMemPool(&pool, device),
          "cudaDeviceGetDefaultMemPool(workspace)"
        )) {
      return 1;
    }
    std::uint64_t threshold =
      std::numeric_limits<std::uint64_t>::max();
    if (check_cuda(
          cudaMemPoolSetAttribute(
            pool, cudaMemPoolAttrReleaseThreshold, &threshold
          ),
          "cudaMemPoolSetAttribute(workspace release threshold)"
        )) {
      return 1;
    }
    configured_device = device;
    return 0;
  }
#endif

  bool retain_pool_;
  void* base_ = nullptr;
  std::size_t capacity_ = 0u;
  std::size_t offset_ = 0u;
};

class CudaStreamOwner {
 public:
  CudaStreamOwner() = default;
  CudaStreamOwner(const CudaStreamOwner&) = delete;
  CudaStreamOwner& operator=(const CudaStreamOwner&) = delete;
  ~CudaStreamOwner() {
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
  }

  int init() {
    if (stream_ != nullptr) return 0;
    return check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                      "cudaStreamCreateWithFlags(embedding)");
  }

  cudaStream_t get() const { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

template <typename T>
T* cached_cuda_resource() {
  try {
    return &fastembedr_cuda::device_cache<T>();
  } catch (const std::exception& e) {
    set_embedding_error(e.what());
    return nullptr;
  }
}

int cuda_execution_stream(cudaStream_t& stream) {
  auto* owner = cached_cuda_resource<CudaStreamOwner>();
  if (owner == nullptr || owner->init()) return 1;
  stream = owner->get();
  return 0;
}

class CudaGraphExecOwner {
 public:
  CudaGraphExecOwner() = default;
  CudaGraphExecOwner(const CudaGraphExecOwner&) = delete;
  CudaGraphExecOwner& operator=(const CudaGraphExecOwner&) = delete;
  ~CudaGraphExecOwner() { reset(); }

  void reset() {
    if (exec_ != nullptr) cudaGraphExecDestroy(exec_);
    if (graph_ != nullptr) cudaGraphDestroy(graph_);
    exec_ = nullptr;
    graph_ = nullptr;
  }

  int instantiate(cudaGraph_t graph) {
    reset();
    graph_ = graph;
    const cudaError_t code = cudaGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0);
    if (code != cudaSuccess) {
      reset();
      return 1;
    }
    return 0;
  }

  cudaGraphExec_t get() const { return exec_; }

 private:
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t exec_ = nullptr;
};

bool cuda_graph_capture_enabled() {
  const char* env = std::getenv("FASTEMBEDR_CUDA_GRAPH_CAPTURE");
  if (env == nullptr || env[0] == '\0') return true;
  return !(std::strcmp(env, "0") == 0 ||
           std::strcmp(env, "false") == 0 ||
           std::strcmp(env, "FALSE") == 0 ||
           std::strcmp(env, "no") == 0 ||
           std::strcmp(env, "NO") == 0);
}

std::size_t cub_select_flagged_temp_bytes(int length) {
  if (length <= 0) return 0u;
  std::size_t bytes = 0u;
  thrust::counting_iterator<int> counting(0);
  cudaError_t code = cub::DeviceSelect::Flagged(
    nullptr, bytes, counting, static_cast<unsigned char*>(nullptr),
    static_cast<int*>(nullptr), static_cast<int*>(nullptr), length
  );
  if (code != cudaSuccess) {
    cudaGetLastError();
    return 0u;
  }
  return align_bytes(bytes);
}

int cub_select_valid_ids_rank_major(unsigned char* flags,
                                    int* selected_ids,
                                    int* selected_count,
                                    int length,
                                    CudaWorkspace& workspace,
                                    std::size_t temp_bytes,
                                    const char* label) {
  if (length <= 0) return 0;
  void* temp = nullptr;
  if (temp_bytes > 0u) {
    temp = workspace.alloc<unsigned char>(temp_bytes, label);
    if (temp == nullptr) return 1;
  }
  thrust::counting_iterator<int> counting(0);
  return check_cuda(
    cub::DeviceSelect::Flagged(
      temp, temp_bytes, counting, flags, selected_ids, selected_count, length
    ),
    std::string("cub::DeviceSelect::Flagged(") + label + ")"
  );
}

int check_cufft(cufftResult code, const char* where) {
  if (code == CUFFT_SUCCESS) return 0;
  set_embedding_error(std::string(where) + ": cuFFT error " + std::to_string(static_cast<int>(code)));
  return 1;
}

class CudaFftPlanCache {
 public:
  CudaFftPlanCache() = default;
  CudaFftPlanCache(const CudaFftPlanCache&) = delete;
  CudaFftPlanCache& operator=(const CudaFftPlanCache&) = delete;
  ~CudaFftPlanCache() { reset(); }

  int acquire(int fft_size, cudaStream_t stream) {
    int device = 0;
    if (check_cuda(cudaGetDevice(&device), "cudaGetDevice(cuFFT cache)")) {
      return 1;
    }
    if (device_ == device && fft_size_ == fft_size &&
        forward_ != 0 && inverse_ != 0) {
      return bind_stream(stream);
    }
    reset();
    device_ = device;
    fft_size_ = fft_size;
    int dims[2] = {fft_size, fft_size};
    int embed[2] = {fft_size, fft_size};
    if (check_cufft(cufftCreate(&forward_), "cufftCreate(forward cache)") ||
        check_cufft(cufftCreate(&inverse_), "cufftCreate(inverse cache)") ||
        check_cufft(
          cufftSetAutoAllocation(forward_, 0),
          "cufftSetAutoAllocation(forward cache)"
        ) ||
        check_cufft(
          cufftSetAutoAllocation(inverse_, 0),
          "cufftSetAutoAllocation(inverse cache)"
        ) ||
        check_cufft(
          cufftMakePlanMany(
            forward_, 2, dims, embed, 1, fft_size * fft_size,
            embed, 1, fft_size * fft_size, CUFFT_C2C, 5,
            &forward_work_bytes_
          ),
          "cufftMakePlanMany(forward cache)"
        ) ||
        check_cufft(
          cufftMakePlanMany(
            inverse_, 2, dims, embed, 1, fft_size * fft_size,
            embed, 1, fft_size * fft_size, CUFFT_C2C, 4,
            &inverse_work_bytes_
          ),
          "cufftMakePlanMany(inverse cache)"
        ) ||
        bind_stream(stream)) {
      reset();
      return 1;
    }
    return 0;
  }

  cufftHandle forward() const { return forward_; }
  cufftHandle inverse() const { return inverse_; }
  std::size_t work_bytes() const {
    return align_bytes(
      std::max(forward_work_bytes_, inverse_work_bytes_)
    );
  }

 private:
  int bind_stream(cudaStream_t stream) {
    return check_cufft(
      cufftSetStream(forward_, stream),
      "cufftSetStream(forward cache)"
    ) || check_cufft(
      cufftSetStream(inverse_, stream),
      "cufftSetStream(inverse cache)"
    );
  }

  void reset() noexcept {
    if (forward_ != 0) cufftDestroy(forward_);
    if (inverse_ != 0) cufftDestroy(inverse_);
    forward_ = 0;
    inverse_ = 0;
    fft_size_ = 0;
    device_ = -1;
    forward_work_bytes_ = 0u;
    inverse_work_bytes_ = 0u;
  }

  int device_ = -1;
  int fft_size_ = 0;
  cufftHandle forward_ = 0;
  cufftHandle inverse_ = 0;
  std::size_t forward_work_bytes_ = 0u;
  std::size_t inverse_work_bytes_ = 0u;
};

int check_embedding_memory_available(std::size_t required_bytes,
    const char* where, std::size_t fixed_reserve = 0) {
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  const cudaError_t code = cudaMemGetInfo(&free_bytes, &total_bytes);
  if (check_cuda(code, "cudaMemGetInfo(embedding preflight)")) return 1;
  const std::size_t reserve = fixed_reserve ? fixed_reserve : free_bytes / 20u;
  if (free_bytes < reserve || required_bytes > free_bytes - reserve) {
    set_embedding_error(
      std::string(where) + ": CUDA memory request exceeds available memory; required " +
      std::to_string(static_cast<unsigned long long>(required_bytes)) +
      " bytes, free " +
      std::to_string(static_cast<unsigned long long>(free_bytes)) +
      " bytes"
    );
    return 1;
  }
  return 0;
}

static __device__ __forceinline__ unsigned int mix_uint(unsigned int x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

static __device__ __forceinline__ unsigned int deterministic_vertex(unsigned int n,
                                             unsigned int seed,
                                             unsigned int epoch,
                                             unsigned int i,
                                             unsigned int edge,
                                             unsigned int sample) {
  unsigned int x = seed;
  x ^= epoch * 0x9e3779b9u;
  x ^= (i + 1u) * 0x85ebca6bu;
  x ^= (edge + 1u) * 0xc2b2ae35u;
  x ^= (sample + 1u) * 0x27d4eb2du;
  return mix_uint(x) % n;
}

static __device__ __forceinline__ float deterministic_unit(unsigned int seed,
                                    unsigned int row,
                                    unsigned int col) {
  unsigned int x = seed;
  x ^= (row + 1u) * 0x9e3779b9u;
  x ^= (col + 1u) * 0x85ebca6bu;
  const unsigned int bits = mix_uint(x);
  return static_cast<float>(bits & 0x00ffffffu) / 8388607.5f - 1.0f;
}

__device__ __forceinline__ int tsne_sign_component(float value) {
  return (value > 0.0f) - (value < 0.0f);
}

static __device__ __forceinline__ float clip4(float x) {
  return fminf(4.0f, fmaxf(-4.0f, x));
}

static __device__ __forceinline__ bool pair_less_device(double a_dist,
                                 int a_idx,
                                 double b_dist,
                                 int b_idx) {
  return (a_dist < b_dist) || (a_dist == b_dist && a_idx < b_idx);
}

static __device__ __forceinline__ double layout_d2_2d(
    const double* layout, int n, int i, int j) {
  const double dx = layout[i] - layout[j];
  const double dy = layout[static_cast<std::size_t>(n) + i] -
    layout[static_cast<std::size_t>(n) + j];
  return dx * dx + dy * dy;
}

static __device__ __forceinline__ double median_device(
    double* values, int count) {
  for (int i = 1; i < count; ++i) {
    const double value = values[i];
    int j = i - 1;
    while (j >= 0 && values[j] > value) {
      values[j + 1] = values[j];
      --j;
    }
    values[j + 1] = value;
  }
  const int mid = count / 2;
  return (count & 1) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
}

static __device__ __forceinline__ void insert_top_neighbor(
                                    double* top_dist,
                                    int* top_idx,
                                    int* top_count,
                                    int k,
                                    double dist,
                                    int idx) {
  if (*top_count < k) {
    int pos = *top_count;
    top_dist[pos] = dist;
    top_idx[pos] = idx;
    ++(*top_count);
    while (pos > 0 && pair_less_device(top_dist[pos], top_idx[pos], top_dist[pos - 1], top_idx[pos - 1])) {
      const double tmp_dist = top_dist[pos - 1];
      const int tmp_idx = top_idx[pos - 1];
      top_dist[pos - 1] = top_dist[pos];
      top_idx[pos - 1] = top_idx[pos];
      top_dist[pos] = tmp_dist;
      top_idx[pos] = tmp_idx;
      --pos;
    }
    return;
  }

  if (!pair_less_device(dist, idx, top_dist[k - 1], top_idx[k - 1])) return;
  int pos = k - 1;
  top_dist[pos] = dist;
  top_idx[pos] = idx;
  while (pos > 0 && pair_less_device(top_dist[pos], top_idx[pos], top_dist[pos - 1], top_idx[pos - 1])) {
    const double tmp_dist = top_dist[pos - 1];
    const int tmp_idx = top_idx[pos - 1];
    top_dist[pos - 1] = top_dist[pos];
    top_idx[pos - 1] = top_idx[pos];
    top_dist[pos] = tmp_dist;
    top_idx[pos] = tmp_idx;
    --pos;
  }
}

// Package-local positive-base power approximation for UMAP force kernels.
// It uses IEEE-754 exponent interpolation, following Schraudolph's published
// fast exponential idea, and is mirrored from the CPU implementation without
// vendoring third-party source.
static __device__ __forceinline__ float fast_positive_pow(float x, float b) {
  if (x <= 0.0f) return 0.0f;
  const unsigned int x_bits = __float_as_uint(x);
  constexpr float exponent_bias_word = 1064866805.0f;
  const int whole = static_cast<int>(b);
  const float fractional = b - static_cast<float>(whole);
  const unsigned int interp_bits = static_cast<unsigned int>(
      fractional * (static_cast<float>(x_bits) - exponent_bias_word) +
      exponent_bias_word);
  const float fractional_pow = __uint_as_float(interp_bits);
  float integer_pow = 1.0f;
  float base = x;
  int exponent = whole;
  while (exponent > 0) {
    if ((exponent & 1) != 0) integer_pow *= base;
    base *= base;
    exponent >>= 1;
  }
  return integer_pow * fractional_pow;
}

static __device__ __forceinline__ float attractive_coeff(
    float d2, float weight, const EmbedParams p) {
  if (p.objective == 0) {
    if (d2 <= 0.0f) return 0.0f;
    const float d2b = fast_positive_pow(d2, p.b);
    return -2.0f * p.a * p.b * (d2b / d2) / (p.a * d2b + 1.0f);
  }
  if (p.objective == 1) return -2.0f * weight / (1.0f + d2);
  if (p.objective == 2) return -2.0f * weight / (10.0f + d2);
  if (p.objective == 4) return -2.5f * weight / (0.15f + d2);
  return -2.0f * weight / (1.0f + d2);
}

static __device__ __forceinline__ float repulsive_coeff(
    float d2, const EmbedParams p) {
  if (d2 <= 0.0f) return 0.0f;
  if (p.objective == 0) {
    const float d2b = fast_positive_pow(d2, p.b);
    return p.repulsion_strength * 2.0f * p.b / ((0.001f + d2) * (p.a * d2b + 1.0f));
  }
  if (p.objective == 1) return p.repulsion_strength * 2.0f / ((1.0f + d2) * (1.0f + d2));
  if (p.objective == 2) return p.repulsion_strength * 0.4f / (1.0f + d2);
  if (p.objective == 4) return p.repulsion_strength * 0.8125f / ((0.15f + d2) * (1.0f + d2));
  return p.repulsion_strength * 2.0f / (1.0f + d2);
}

static __device__ __forceinline__ int positive_samples_this_epoch_period(
    float period, unsigned int epoch) {
  if (period <= 0.0f || !isfinite(period)) return 0;
  const float now = static_cast<float>(epoch + 1u);
  const float previous = static_cast<float>(epoch);
  const int current_sample = static_cast<int>(floorf(now / period));
  const int previous_sample = static_cast<int>(floorf(previous / period));
  const int samples = current_sample - previous_sample;
  return samples > 0 ? samples : 0;
}

static __device__ __forceinline__ int cumulative_umap_negative_samples(
    float active_epoch, float negative_period) {
  if (negative_period <= 0.0f || !isfinite(negative_period)) return 0;
  const int samples = static_cast<int>(
    floorf(((active_epoch - negative_period) / negative_period) + 1.0e-6f)
  );
  return samples > 0 ? samples : 0;
}

static __device__ __forceinline__ int negative_samples_this_epoch_period(
    float period, const EmbedParams p, unsigned int epoch) {
  if (p.negative_sample_rate <= 0 || period <= 0.0f || !isfinite(period)) return 0;
  const float now = static_cast<float>(epoch + 1u);
  const float previous = static_cast<float>(epoch);
  const int current_sample = static_cast<int>(floorf(now / period));
  const int previous_sample = static_cast<int>(floorf(previous / period));
  if (current_sample <= previous_sample) return 0;

  const float negative_period = period / static_cast<float>(p.negative_sample_rate);
  const int current_total = cumulative_umap_negative_samples(now, negative_period);
  int previous_total = 0;
  if (previous_sample > 0) {
    const float previous_active_epoch = ceilf(static_cast<float>(previous_sample) * period);
    previous_total = cumulative_umap_negative_samples(previous_active_epoch, negative_period);
  }
  const int samples = current_total - previous_total;
  return samples > 0 ? samples : 0;
}

constexpr int kCudaAffineMaxNeighbors = 12;

struct LandmarkTsneParams {
  int n_reference;
  int n_query;
  int k;
  int n_negatives;
  unsigned int seed;
  int exact_repulsion;
  float learning_rate;
  float exaggeration;
  float momentum;
  float max_grad_norm;
  float max_step_norm;
  int query_row_offset = 0;
};

static __device__ __forceinline__ float landmark_median_float(
    float* values, int count) {
  for (int i = 1; i < count; ++i) {
    const float value = values[i];
    int j = i - 1;
    while (j >= 0 && values[j] > value) {
      values[j + 1] = values[j];
      --j;
    }
    values[j + 1] = value;
  }
  const int mid = count / 2;
  return (count & 1) ? values[mid] : 0.5f * (values[mid - 1] + values[mid]);
}

static __device__ __forceinline__ unsigned int landmark_reference_sample(
                                                  unsigned int n,
                                                  unsigned int seed,
                                                  unsigned int epoch,
                                                  unsigned int row,
                                                  unsigned int sample) {
  unsigned int x = seed;
  x ^= (epoch + 1u) * 0x9e3779b9u;
  x ^= (row + 1u) * 0x85ebca6bu;
  x ^= (sample + 1u) * 0xc2b2ae35u;
  return mix_uint(x) % n;
}

template <int D>
static __device__ __forceinline__ void landmark_affine_fallback(
                                         const float* reference_layout,
                                         const int* projection_indices,
                                         const float* projection_distances,
                                         float* out,
                                         int n_reference,
                                         int n_query,
                                         int k,
                                         int index_offset,
                                         int row,
                                         float rho,
                                         float sigma) {
  constexpr float eps = 1.4901161193847656e-8f;
  float weight_sum = 0.0f;
  float value[D] = {};
  for (int j = 0; j < k; ++j) {
    const std::size_t pos = static_cast<std::size_t>(j) * n_query + row;
    const int ref = projection_indices[pos] - index_offset;
    const float d = projection_distances[pos];
    if (ref < 0 || ref >= n_reference || !isfinite(d) || d < 0.0f) continue;
    const float w = expf(-fmaxf(0.0f, d - rho) / fmaxf(sigma, eps));
    if (!isfinite(w) || w <= 0.0f) continue;
    weight_sum += w;
    for (int dim = 0; dim < D; ++dim) {
      value[dim] += w * reference_layout[
        static_cast<std::size_t>(dim) * n_reference + ref];
    }
  }
  if (!isfinite(weight_sum) || weight_sum <= 0.0f) weight_sum = 1.0f;
  for (int dim = 0; dim < D; ++dim) {
    out[static_cast<std::size_t>(row) * D + dim] = value[dim] / weight_sum;
  }
}

template <int D>
__global__ void landmark_affine_projection_kernel(const float* reference_data,
                                                   const float* query_data,
                                                   const float* reference_layout,
                                                   const int* projection_indices,
                                                   const float* projection_distances,
                                                   float* out,
                                                   int n_reference,
                                                   int n_query,
                                                   int n_features,
                                                   int k,
                                                   int index_offset,
                                                   int max_neighbors,
                                                   float ridge,
                                                   float max_extrapolation) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n_query) return;
  constexpr float eps = 1.4901161193847656e-8f;
  const int m = min(max(max_neighbors, 3), min(k, kCudaAffineMaxNeighbors));

  float all_distances[kCudaProjectionMaxK];
  float scratch[kCudaProjectionMaxK];
  float weights[kCudaAffineMaxNeighbors];
  int refs[kCudaAffineMaxNeighbors];
  float centered[kCudaAffineMaxNeighbors];
  float row_norm[kCudaAffineMaxNeighbors];
  float gram[kCudaAffineMaxNeighbors * kCudaAffineMaxNeighbors];
  float rhs[kCudaAffineMaxNeighbors * D];
  float q[kCudaAffineMaxNeighbors];

  int zero_col = -1;
  float rho = FASTEMBEDR_CUDA_FLOAT_INF;
  for (int j = 0; j < k; ++j) {
    const std::size_t pos = static_cast<std::size_t>(j) * n_query + row;
    const int ref = projection_indices[pos] - index_offset;
    const float d = projection_distances[pos];
    const bool valid = ref >= 0 && ref < n_reference && isfinite(d) && d >= 0.0f;
    all_distances[j] = valid ? d : FASTEMBEDR_CUDA_FLOAT_INF;
    if (valid && d <= eps && zero_col < 0) zero_col = j;
    if (valid) rho = fminf(rho, d);
  }
  if (!isfinite(rho)) rho = 0.0f;
  if (zero_col >= 0) {
    const int ref = projection_indices[static_cast<std::size_t>(zero_col) * n_query + row] - index_offset;
    for (int dim = 0; dim < D; ++dim) {
      out[static_cast<std::size_t>(row) * D + dim] = reference_layout[
        static_cast<std::size_t>(dim) * n_reference + ref];
    }
    return;
  }

  int positive_count = 0;
  for (int j = 0; j < k; ++j) {
    const float adjusted = fmaxf(0.0f, all_distances[j] - rho);
    if (isfinite(adjusted) && adjusted > eps) scratch[positive_count++] = adjusted;
  }
  float sigma = positive_count > 0 ? landmark_median_float(scratch, positive_count) : fmaxf(rho, eps);
  if (!isfinite(sigma) || sigma < eps) sigma = eps;

  float weight_sum = 0.0f;
  for (int j = 0; j < m; ++j) {
    const int ref = projection_indices[static_cast<std::size_t>(j) * n_query + row] - index_offset;
    refs[j] = ref;
    const float adjusted = fmaxf(0.0f, all_distances[j] - rho);
    const float w = ref >= 0 && ref < n_reference && isfinite(adjusted) ? expf(-adjusted / sigma) : 0.0f;
    weights[j] = w;
    weight_sum += w;
  }
  if (!isfinite(weight_sum) || weight_sum <= 0.0f) {
    landmark_affine_fallback<D>(
      reference_layout, projection_indices, projection_distances, out,
      n_reference, n_query, k, index_offset, row, rho, sigma
    );
    return;
  }
  for (int j = 0; j < m; ++j) weights[j] /= weight_sum;

  float y_center[D] = {};
  for (int j = 0; j < m; ++j) {
    const int ref = refs[j];
    if (ref < 0 || ref >= n_reference) continue;
    for (int dim = 0; dim < D; ++dim) {
      y_center[dim] += weights[j] * reference_layout[
        static_cast<std::size_t>(dim) * n_reference + ref];
    }
  }

  float layout_radius_sq = 0.0f;
  for (int a = 0; a < m; ++a) {
    const int ref = refs[a];
    const float sqrt_w = sqrtf(fmaxf(weights[a], 0.0f));
    float radius_sq = 0.0f;
    for (int dim = 0; dim < D; ++dim) {
      const float yc = ref >= 0 && ref < n_reference ?
        reference_layout[static_cast<std::size_t>(dim) * n_reference + ref] -
        y_center[dim] : 0.0f;
      rhs[a * D + dim] = sqrt_w * yc;
      radius_sq += yc * yc;
    }
    layout_radius_sq = fmaxf(layout_radius_sq, radius_sq);
    row_norm[a] = 0.0f;
    q[a] = 0.0f;
  }
  for (int i = 0; i < m * m; ++i) gram[i] = 0.0f;

  for (int feature = 0; feature < n_features; ++feature) {
    float x_center = 0.0f;
    const std::size_t ref_col = static_cast<std::size_t>(feature) * n_reference;
    for (int j = 0; j < m; ++j) {
      const int ref = refs[j];
      if (ref >= 0 && ref < n_reference) x_center += weights[j] * reference_data[ref_col + ref];
    }
    const float query_centered = query_data[static_cast<std::size_t>(feature) * n_query + row] - x_center;
    for (int a = 0; a < m; ++a) {
      const int ref = refs[a];
      const float value = ref >= 0 && ref < n_reference ? reference_data[ref_col + ref] - x_center : 0.0f;
      centered[a] = value;
      row_norm[a] += value * value;
      q[a] += query_centered * value;
    }
    for (int a = 0; a < m; ++a) {
      for (int b = 0; b <= a; ++b) gram[a * m + b] += centered[a] * centered[b];
    }
  }

  float trace = 0.0f;
  for (int a = 0; a < m; ++a) {
    const float sqrt_wa = sqrtf(fmaxf(weights[a], 0.0f));
    trace += weights[a] * row_norm[a];
    q[a] *= sqrt_wa;
    for (int b = 0; b <= a; ++b) {
      const float value = sqrt_wa * sqrtf(fmaxf(weights[b], 0.0f)) * gram[a * m + b];
      gram[a * m + b] = value;
      gram[b * m + a] = value;
    }
  }
  const float lambda = ridge * fmaxf(trace, eps) + eps;
  for (int a = 0; a < m; ++a) gram[a * m + a] += lambda;

  bool ok = true;
  for (int j = 0; j < m && ok; ++j) {
    float value = gram[j * m + j];
    for (int kk = 0; kk < j; ++kk) value -= gram[j * m + kk] * gram[j * m + kk];
    if (!isfinite(value) || value <= eps) { ok = false; break; }
    const float diag = sqrtf(value);
    gram[j * m + j] = diag;
    for (int i = j + 1; i < m; ++i) {
      float s = gram[i * m + j];
      for (int kk = 0; kk < j; ++kk) s -= gram[i * m + kk] * gram[j * m + kk];
      gram[i * m + j] = s / diag;
    }
  }
  if (!ok) {
    landmark_affine_fallback<D>(
      reference_layout, projection_indices, projection_distances, out,
      n_reference, n_query, k, index_offset, row, rho, sigma
    );
    return;
  }
  for (int component = 0; component < D; ++component) {
    for (int i = 0; i < m; ++i) {
      float s = rhs[i * D + component];
      for (int kk = 0; kk < i; ++kk) s -= gram[i * m + kk] * rhs[kk * D + component];
      rhs[i * D + component] = s / gram[i * m + i];
    }
    for (int i = m - 1; i >= 0; --i) {
      float s = rhs[i * D + component];
      for (int kk = i + 1; kk < m; ++kk) s -= gram[kk * m + i] * rhs[kk * D + component];
      rhs[i * D + component] = s / gram[i * m + i];
    }
  }

  float displacement[D] = {};
  for (int a = 0; a < m; ++a) {
    for (int dim = 0; dim < D; ++dim) {
      displacement[dim] += q[a] * rhs[a * D + dim];
    }
  }
  const float max_disp = max_extrapolation * sqrtf(fmaxf(layout_radius_sq, eps));
  float disp_sq = 0.0f;
  for (int dim = 0; dim < D; ++dim) {
    disp_sq += displacement[dim] * displacement[dim];
  }
  if (disp_sq > max_disp * max_disp) {
    const float scale = max_disp / (sqrtf(disp_sq) + eps);
    for (int dim = 0; dim < D; ++dim) displacement[dim] *= scale;
  }
  for (int dim = 0; dim < D; ++dim) {
    const float value = y_center[dim] + displacement[dim];
    if (!isfinite(value)) {
      landmark_affine_fallback<D>(
        reference_layout, projection_indices, projection_distances, out,
        n_reference, n_query, k, index_offset, row, rho, sigma
      );
      return;
    }
    out[static_cast<std::size_t>(row) * D + dim] = value;
  }
}

__global__ void landmark_tsne_probabilities_kernel(const float* distances,
                                                    float* probabilities,
                                                    int n_query,
                                                    int k,
                                                    float perplexity) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n_query) return;
  float beta = 1.0f;
  float min_beta = -FASTEMBEDR_CUDA_FLOAT_INF;
  float max_beta = FASTEMBEDR_CUDA_FLOAT_INF;
  float sum_p = 1.1754943508222875e-38f;
  const float target = logf(perplexity);
  for (int iter = 0; iter < 200; ++iter) {
    sum_p = 1.1754943508222875e-38f;
    float entropy_numerator = 0.0f;
    for (int j = 0; j < k; ++j) {
      const std::size_t pos = static_cast<std::size_t>(j) * n_query + row;
      const float d = distances[pos];
      const float d2 = d * d;
      const float p = expf(-beta * d2);
      probabilities[pos] = p;
      sum_p += p;
      entropy_numerator += beta * d2 * p;
    }
    const float diff = entropy_numerator / sum_p + logf(sum_p) - target;
    if (fabsf(diff) < 1.0e-5f) break;
    if (diff > 0.0f) {
      min_beta = beta;
      beta = isinf(max_beta) ? beta * 2.0f : 0.5f * (beta + max_beta);
    } else {
      max_beta = beta;
      beta = isinf(min_beta) ? beta * 0.5f : 0.5f * (beta + min_beta);
    }
  }
  const float inv_sum = 1.0f / sum_p;
  for (int j = 0; j < k; ++j) {
    probabilities[static_cast<std::size_t>(j) * n_query + row] *= inv_sum;
  }
}

template <int D>
__global__ void landmark_tsne_epoch_kernel(const float* reference_layout,
                                           const int* indices,
                                           const float* probabilities,
                                           float* current,
                                           float* gains,
                                           float* updates,
                                           LandmarkTsneParams p,
                                           unsigned int epoch,
                                           int index_offset) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= p.n_query) return;
  constexpr float eps = 1.0e-12f;
  float yi[D];
  float grad[D] = {};
  for (int dim = 0; dim < D; ++dim) {
    yi[dim] = current[static_cast<std::size_t>(row) * D + dim];
  }
  float sum_q = eps;
  const int samples = p.exact_repulsion ? p.n_reference : p.n_negatives;
  for (int sample = 0; sample < samples; ++sample) {
    const unsigned int ref = p.exact_repulsion ? static_cast<unsigned int>(sample) :
      landmark_reference_sample(p.n_reference, p.seed, epoch,
        row + p.query_row_offset, sample);
    float distance2 = 0.0f;
    for (int dim = 0; dim < D; ++dim) {
      const float delta = yi[dim] - reference_layout[
        static_cast<std::size_t>(dim) * p.n_reference + ref];
      distance2 += delta * delta;
    }
    sum_q += 1.0f / (1.0f + distance2);
  }
  for (int sample = 0; sample < samples; ++sample) {
    const unsigned int ref = p.exact_repulsion ? static_cast<unsigned int>(sample) :
      landmark_reference_sample(p.n_reference, p.seed, epoch,
        row + p.query_row_offset, sample);
    float delta[D];
    float distance2 = 0.0f;
    for (int dim = 0; dim < D; ++dim) {
      delta[dim] = yi[dim] - reference_layout[
        static_cast<std::size_t>(dim) * p.n_reference + ref];
      distance2 += delta[dim] * delta[dim];
    }
    const float q = 1.0f / (1.0f + distance2);
    const float coeff = -(q * q) / sum_q;
    for (int dim = 0; dim < D; ++dim) grad[dim] += coeff * delta[dim];
  }
  for (int j = 0; j < p.k; ++j) {
    const std::size_t pos = static_cast<std::size_t>(j) * p.n_query + row;
    const int ref = indices[pos] - index_offset;
    if (ref < 0 || ref >= p.n_reference) continue;
    float delta[D];
    float distance2 = 0.0f;
    for (int dim = 0; dim < D; ++dim) {
      delta[dim] = yi[dim] - reference_layout[
        static_cast<std::size_t>(dim) * p.n_reference + ref];
      distance2 += delta[dim] * delta[dim];
    }
    const float q = 1.0f / (1.0f + distance2);
    const float coeff = p.exaggeration * probabilities[pos] * q;
    for (int dim = 0; dim < D; ++dim) grad[dim] += coeff * delta[dim];
  }
  float grad_norm2 = 0.0f;
  for (int dim = 0; dim < D; ++dim) grad_norm2 += grad[dim] * grad[dim];
  if (isfinite(p.max_grad_norm) && p.max_grad_norm > 0.0f &&
      grad_norm2 > p.max_grad_norm * p.max_grad_norm) {
    const float scale = p.max_grad_norm / (sqrtf(grad_norm2) + eps);
    for (int dim = 0; dim < D; ++dim) grad[dim] *= scale;
  }
  float update[D];
  float gain[D];
  float step_norm2 = 0.0f;
  for (int dim = 0; dim < D; ++dim) {
    const std::size_t pos = static_cast<std::size_t>(row) * D + dim;
    update[dim] = updates[pos];
    gain[dim] = gains[pos];
    gain[dim] = tsne_sign_component(update[dim]) !=
      tsne_sign_component(grad[dim]) ?
      gain[dim] + 0.2f : gain[dim] * 0.8f + 0.01f;
    gain[dim] = fmaxf(gain[dim], 0.01f);
    update[dim] = p.momentum * update[dim] -
      p.learning_rate * gain[dim] * grad[dim];
    step_norm2 += update[dim] * update[dim];
  }
  if (isfinite(p.max_step_norm) && p.max_step_norm > 0.0f &&
      step_norm2 > p.max_step_norm * p.max_step_norm) {
    const float scale = p.max_step_norm / (sqrtf(step_norm2) + eps);
    for (int dim = 0; dim < D; ++dim) update[dim] *= scale;
  }
  for (int dim = 0; dim < D; ++dim) {
    const std::size_t pos = static_cast<std::size_t>(row) * D + dim;
    current[pos] = yi[dim] + update[dim];
    gains[pos] = gain[dim];
    updates[pos] = update[dim];
  }
}

template <int D>
__global__ void landmark_tsne_state_init_kernel(float* gains,
                                                float* updates,
                                                int n_query) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n_query) return;
  for (int dim = 0; dim < D; ++dim) {
    const std::size_t pos = static_cast<std::size_t>(row) * D + dim;
    gains[pos] = 1.0f;
    updates[pos] = 0.0f;
  }
}

__global__ void landmark_distance_sum_kernel(const float* distances,
                                             int total,
                                             float* sum,
                                             unsigned int* count) {
  const int id = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (id >= total) return;
  const float value = distances[id];
  if (isfinite(value) && value >= 0.0f) {
    atomicAdd(sum, value);
    atomicAdd(count, 1u);
  }
}

__global__ void landmark_umap_prepare_kernel(const float* distances,
                                             float* weights,
                                             float* epochs_per_sample,
                                             int n_query,
                                             int k,
                                             float global_mean) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n_query) return;
  float rho = FASTEMBEDR_CUDA_FLOAT_INF;
  float row_sum = 0.0f;
  int row_count = 0;
  for (int j = 0; j < k; ++j) {
    const float d = distances[static_cast<std::size_t>(j) * n_query + row];
    if (!isfinite(d) || d < 0.0f) continue;
    row_sum += d;
    ++row_count;
    if (d > 0.0f) rho = fminf(rho, d);
  }
  if (!isfinite(rho)) rho = 0.0f;
  const float target = log2f(fmaxf(1.0f, static_cast<float>(k)));
  float lo = 0.0f;
  float hi = FASTEMBEDR_CUDA_FLOAT_INF;
  float sigma = 1.0f;
  float best_sigma = sigma;
  float best_diff = FASTEMBEDR_CUDA_FLOAT_INF;
  for (int iter = 0; iter < 64; ++iter) {
    float psum = 0.0f;
    const float safe_sigma = fmaxf(sigma, 1.0e-12f);
    for (int j = 0; j < k; ++j) {
      const float raw = distances[static_cast<std::size_t>(j) * n_query + row];
      if (!isfinite(raw) || raw < 0.0f) continue;
      const float d = raw - rho;
      psum += d <= 0.0f ? 1.0f : expf(-d / safe_sigma);
    }
    const float diff = fabsf(psum - target);
    if (diff < best_diff) { best_diff = diff; best_sigma = sigma; }
    if (psum > target) {
      hi = sigma;
      sigma = 0.5f * (lo + hi);
    } else {
      lo = sigma;
      sigma = isinf(hi) ? sigma * 2.0f : 0.5f * (lo + hi);
    }
    if (diff < 1.0e-5f) break;
  }
  const float row_mean = row_count > 0 ? row_sum / row_count : global_mean;
  const float sigma_floor = 1.0e-3f * (rho > 0.0f ? row_mean : global_mean);
  best_sigma = fmaxf(fmaxf(best_sigma, sigma_floor), 1.0e-12f);
  for (int j = 0; j < k; ++j) {
    const std::size_t pos = static_cast<std::size_t>(j) * n_query + row;
    const float d = distances[pos];
    float w = 0.0f;
    if (isfinite(d) && d >= 0.0f) {
      w = d <= rho ? 1.0f : expf(-(d - rho) / best_sigma);
      if (!isfinite(w) || w <= 0.0f) w = 0.0f;
    }
    weights[pos] = w;
    epochs_per_sample[pos] = w > 0.0f ? 1.0f / fmaxf(w, 1.0e-6f) : 0.0f;
  }
}

template <int D>
__global__ void landmark_umap_assemble_kernel(const float* reference_layout,
                                              const float* query_layout,
                                              const int* landmark_rows,
                                              const int* query_rows,
                                              int n_reference,
                                              int n_query,
                                              float* layout) {
  const int id = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (id < n_reference) {
    const int row = landmark_rows[id] - 1;
    for (int dim = 0; dim < D; ++dim) {
      layout[static_cast<std::size_t>(row) * D + dim] =
        reference_layout[static_cast<std::size_t>(dim) * n_reference + id];
    }
  }
  if (id < n_query) {
    const int row = query_rows[id] - 1;
    for (int dim = 0; dim < D; ++dim) {
      layout[static_cast<std::size_t>(row) * D + dim] =
        query_layout[static_cast<std::size_t>(id) * D + dim];
    }
  }
}

template <int D>
__global__ void landmark_umap_refine_epoch_kernel(float* layout,
                                                  const int* indices,
                                                  const float* weights,
                                                  const float* epochs_per_sample,
                                                  const int* landmark_rows,
                                                  const int* query_rows,
                                                  int n_reference,
                                                  int n_query,
                                                  int k,
                                                  int index_offset,
                                                  int negative_reference_only,
                                                  int query_seed_offset,
                                                  EmbedParams p,
                                                  unsigned int epoch) {
  const int local_row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (local_row >= n_query) return;
  const int head = query_rows[local_row] - 1;
  if (head < 0 || head >= p.n) return;
  float yi[D];
  for (int dim = 0; dim < D; ++dim) {
    yi[dim] = layout[static_cast<std::size_t>(head) * D + dim];
  }
  const float alpha = p.learning_rate *
    (1.0f - static_cast<float>(epoch) / fmaxf(1.0f, static_cast<float>(p.n_epochs)));
  constexpr float eps = 1.1920928955078125e-7f;
  for (int j = 0; j < k; ++j) {
    const std::size_t pos = static_cast<std::size_t>(j) * n_query + local_row;
    const int ref = indices[pos] - index_offset;
    if (ref < 0 || ref >= n_reference) continue;
    const int tail = landmark_rows[ref] - 1;
    if (tail < 0 || tail >= p.n || tail == head) continue;
    const float period = epochs_per_sample[pos];
    const int positive_samples = positive_samples_this_epoch_period(period, epoch);
    if (positive_samples <= 0) continue;
    for (int sample = 0; sample < positive_samples; ++sample) {
      float delta[D];
      float d2 = 0.0f;
      for (int dim = 0; dim < D; ++dim) {
        delta[dim] = yi[dim] -
          layout[static_cast<std::size_t>(tail) * D + dim];
        d2 += delta[dim] * delta[dim];
      }
      d2 = fmaxf(eps, d2);
      const float coeff = attractive_coeff(d2, weights[pos], p);
      for (int dim = 0; dim < D; ++dim) {
        yi[dim] += alpha * clip4(coeff * delta[dim]);
      }
    }
    const int negative_samples = negative_samples_this_epoch_period(period, p, epoch);
    for (int sample = 0; sample < negative_samples; ++sample) {
      const unsigned int picked = deterministic_vertex(
        negative_reference_only ? n_reference : p.n,
        p.seed, epoch,
        negative_reference_only ? query_seed_offset + local_row : head,
        j, sample);
      const int neg = negative_reference_only ?
        landmark_rows[picked] - 1 : static_cast<int>(picked);
      if (neg == head || neg == tail) continue;
      float delta[D];
      float d2 = 0.0f;
      for (int dim = 0; dim < D; ++dim) {
        delta[dim] = yi[dim] -
          layout[static_cast<std::size_t>(neg) * D + dim];
        d2 += delta[dim] * delta[dim];
      }
      d2 = fmaxf(eps, d2);
      const float coeff = repulsive_coeff(d2, p);
      for (int dim = 0; dim < D; ++dim) {
        yi[dim] += alpha * clip4(coeff * delta[dim]);
      }
    }
    for (int dim = 0; dim < D; ++dim) {
      layout[static_cast<std::size_t>(head) * D + dim] = yi[dim];
    }
  }
}

template <typename DistanceT>
__global__ void prepare_directed_knn_kernel(const int* indices,
                                            const DistanceT* distances,
                                            int* neighbors,
                                            float* weights,
                                            KnnPrepParams p,
                                            bool binary = false) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= p.n) return;
  if (binary) {
    // Include the complete KNN support even if a fuzzy membership for
    // the same pair would underflow to zero.
    for (int j = 0; j < p.k; ++j) {
      const auto out = static_cast<std::size_t>(row) * p.width + j;
      const auto at = static_cast<std::size_t>(j) * p.n + row;
      const int peer = indices[at] >= p.offset ? indices[at] - p.offset : -1;
      neighbors[out] = peer;
      weights[out] = peer >= 0 && peer < p.n && peer != row ? 1.0f : 0.0f;
    }
    return;
  }

  float rho = FASTEMBEDR_CUDA_FLOAT_INF;
  for (int j = 0; j < p.k; ++j) {
    const float d = static_cast<float>(distances[static_cast<std::size_t>(j) * p.n + row]);
    if (d > 0.0f && d < rho) rho = d;
  }
  if (!isfinite(rho)) rho = 0.0f;

  const float target = log2f(static_cast<float>(p.k < 2 ? 2 : p.k));
  float lo = 0.0f;
  float hi = FASTEMBEDR_CUDA_FLOAT_INF;
  float sigma = 1.0f;
  for (int iter = 0; iter < 48; ++iter) {
    float psum = 0.0f;
    for (int j = 0; j < p.k; ++j) {
      const float d = static_cast<float>(distances[static_cast<std::size_t>(j) * p.n + row]) - rho;
      psum += d <= 0.0f ? 1.0f : expf(-d / sigma);
    }
    if (fabsf(psum - target) < 1.0e-5f) break;
    if (psum > target) {
      hi = sigma;
      sigma = 0.5f * (lo + hi);
    } else {
      lo = sigma;
      sigma = isinf(hi) ? sigma * 2.0f : 0.5f * (lo + hi);
    }
  }
  sigma = fmaxf(sigma, 1.0e-6f);

  for (int j = 0; j < p.k; ++j) {
    const std::size_t out = static_cast<std::size_t>(row) * p.width + j;
    const int id = indices[static_cast<std::size_t>(j) * p.n + row];
    const int nb = id >= p.offset ? id - p.offset : -1;
    const float d = static_cast<float>(distances[static_cast<std::size_t>(j) * p.n + row]);
    if (nb < 0 || nb >= p.n || nb == row) {
      neighbors[out] = row;
      weights[out] = 0.0f;
    } else {
      neighbors[out] = nb;
      weights[out] = d <= rho ? 1.0f : expf(-(d - rho) / sigma);
    }
  }
  for (int j = p.k; j < p.width; ++j) {
    const std::size_t out = static_cast<std::size_t>(row) * p.width + j;
    neighbors[out] = row;
    weights[out] = 0.0f;
  }
}

static __device__ __forceinline__ float reverse_directed_weight(
                                         const int* neighbors,
                                         const float* weights,
                                         int width,
                                         int row,
                                         int target,
                                         int k) {
  for (int j = 0; j < k; ++j) {
    const std::size_t pos = static_cast<std::size_t>(row) * width + j;
    if (neighbors[pos] == target) return fmaxf(weights[pos], 0.0f);
  }
  return 0.0f;
}

static __device__ __forceinline__ bool direct_contains(
                                const int* neighbors,
                                int width,
                                int row,
                                int target,
                                int k) {
  for (int j = 0; j < k; ++j) {
    if (neighbors[static_cast<std::size_t>(row) * width + j] == target) return true;
  }
  return false;
}

__global__ void fill_umap_union_kernel(int* neighbors,
                                       float* weights,
                                       int* row_counts,
                                       int n,
                                       int width) {
  const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int total = n * width;
  if (gid < total) {
    const int row = gid / width;
    neighbors[gid] = row;
    weights[gid] = 0.0f;
  }
  if (gid < n) row_counts[gid] = 0;
}

__global__ void binary_graph_weights_kernel(const int* neighbors,
                                            float* weights,
                                            int n,
                                            int width) {
  const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int total = n * width;
  if (gid >= total) return;
  const int row = gid / width;
  const int nb = neighbors[gid];
  weights[gid] = (nb >= 0 && nb < n && nb != row) ? 1.0f : 0.0f;
}

__global__ void add_umap_outgoing_kernel(const int* direct_neighbors,
                                         const float* direct_weights,
                                         int* union_neighbors,
                                         float* union_weights,
                                         int* row_counts,
                                         KnnPrepParams p,
                                         const int* offsets = nullptr) {
  const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int total = p.n * p.k;
  if (gid >= total) return;
  const int row = gid / p.k;
  const int col = gid - row * p.k;
  const std::size_t direct_pos = static_cast<std::size_t>(row) * p.k + col;
  const int nb = direct_neighbors[direct_pos];
  const float forward = direct_weights[direct_pos];
  if (nb < 0 || nb >= p.n || nb == row || !(forward > 0.0f)) return;

  const int pos = atomicAdd(row_counts + row, 1);
  if (offsets || pos < p.width) {
    const std::size_t out = offsets ? offsets[row] + pos :
      static_cast<std::size_t>(row) * p.width + pos;
    union_neighbors[out] = nb;
    if (union_weights) {
      const float reverse = reverse_directed_weight(direct_neighbors,
        direct_weights, p.k, nb, row, p.k);
      union_weights[out] = umap_fuzzy_union(forward, reverse);
    }
  }
}

__global__ void add_umap_incoming_kernel(const int* direct_neighbors,
                                         const float* direct_weights,
                                         int* union_neighbors,
                                         float* union_weights,
                                         int* row_counts,
                                         KnnPrepParams p,
                                         const int* offsets = nullptr,
                                         const unsigned* incoming = nullptr) {
  const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int total = p.n * p.k;
  if (gid >= total) return;
  const int row = gid / p.k;
  const int col = gid - row * p.k;
  const std::size_t direct_pos = static_cast<std::size_t>(row) * p.k + col;
  const int nb = direct_neighbors[direct_pos];
  const float w = direct_weights[direct_pos];
  if (nb < 0 || nb >= p.n || nb == row || !(w > 0.0f)) return;
  if (incoming) {
    if (!(incoming[gid / 32] & (1u << (gid % 32)))) return;
  } else if (direct_contains(direct_neighbors, p.k, nb, row, p.k)) {
    return;
  }

  const int pos = atomicAdd(row_counts + nb, 1);
  if (offsets || pos < p.width) {
    const std::size_t out = offsets ? offsets[nb] + pos :
      static_cast<std::size_t>(nb) * p.width + pos;
    union_neighbors[out] = row;
    if (union_weights) union_weights[out] = w;
  }
}

// Count the same directed records that the two union kernels will emit.
// High-degree vertices must be allowed to receive more than 2*k entries.
__global__ void count_umap_union_rows(const int* neighbors,
                                      const float* weights, int* counts,
                                      unsigned* incoming, KnnPrepParams p) {
  const int edge = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int total = p.n * p.k;
  bool add_reverse = false;
  if (edge < total) {
    const int row = edge / p.k;
    const int peer = neighbors[edge];
    if (peer >= 0 && peer < p.n && peer != row && weights[edge] > 0.0f) {
      atomicAdd(counts + row, 1);
      // A zero reverse membership contributes no outgoing record.
      add_reverse = !(reverse_directed_weight(neighbors, weights, p.k,
        peer, row, p.k) > 0.0f);
      if (add_reverse) atomicAdd(counts + peer, 1);
    }
  }
  const unsigned mask = __ballot_sync(0xffffffffu, add_reverse);
  if (edge < total && (edge % 32 == 0)) incoming[edge / 32] = mask;
}

template <typename DistanceT>
int prepare_fused_umap_rows(const int* indices, const DistanceT* distances,
                            int n, int k, int offset, bool binary,
                            CudaWorkspace& graph, int* offsets,
                            int*& neighbors, float*& weights) {
  constexpr int threads = 256;
  const auto directed = static_cast<std::size_t>(n) * k;
  const int row_blocks = 1 + (n - 1) / threads;
  const int edge_blocks = 1 + (static_cast<int>(directed) - 1) / threads;
  const auto count_bytes = static_cast<std::size_t>(n) * sizeof(int);
  std::size_t scan_bytes = 0;
  int* counts = nullptr;
  if (check_cuda(cub::DeviceScan::InclusiveSum(
        nullptr, scan_bytes, counts, offsets + 1, n),
        "CUB UMAP count workspace")) return 1;
  const auto words = (directed + 31u) / 32u;
  const auto bytes = directed * (sizeof(int) + sizeof(float)) +
    count_bytes + scan_bytes + words * sizeof(unsigned) + 5u * 256u;
  CudaWorkspace scratch;
  if (check_embedding_memory_available(bytes, "CUDA UMAP directed graph") ||
      scratch.init(bytes, "UMAP directed graph")) return 1;
  auto* ids = scratch.alloc<int>(directed, "UMAP directed IDs");
  auto* w = scratch.alloc<float>(directed, "UMAP memberships");
  counts = scratch.alloc<int>(n, "UMAP row counts");
  auto* scan = scratch.alloc<unsigned char>(scan_bytes, "UMAP offset scan");
  auto* incoming = scratch.alloc<unsigned>(words, "UMAP incoming flags");
  if (!ids || !w || !counts || !scan || !incoming) return 1;
  const KnnPrepParams p{n, k, k, offset};
  prepare_directed_knn_kernel<<<row_blocks, threads>>>(
    indices, distances, ids, w, p, binary);
  if (check_cuda(cudaGetLastError(), "CUDA UMAP directed graph") ||
      check_cuda(cudaMemset(counts, 0, count_bytes), "UMAP row counts") ||
      check_cuda(cudaMemset(offsets, 0, sizeof(int)), "UMAP first offset"))
    return 1;
  count_umap_union_rows<<<edge_blocks, threads>>>(ids, w, counts, incoming, p);
  int edges = 0;
  if (check_cuda(cudaGetLastError(), "CUDA UMAP graph count") ||
      check_cuda(cub::DeviceScan::InclusiveSum(
        scan, scan_bytes, counts, offsets + 1, n), "CUB UMAP offsets") ||
      check_cuda(cudaMemcpy(&edges, offsets + n, sizeof(int),
        cudaMemcpyDeviceToHost), "UMAP union size")) return 1;
  if (edges < 1 || static_cast<std::size_t>(edges) > 2u * directed) {
    set_embedding_error("Invalid CUDA UMAP union extent");
    return 1;
  }
  const auto payload = static_cast<std::size_t>(edges) *
    (binary ? sizeof(int) : sizeof(int) + sizeof(float));
  if (check_embedding_memory_available(payload + 512u, "CUDA UMAP CSR") ||
      graph.init(payload + 512u, "UMAP CSR")) return 1;
  neighbors = graph.alloc<int>(edges, "UMAP union IDs");
  weights = binary ? nullptr : graph.alloc<float>(edges, "UMAP union weights");
  if (!neighbors || (!binary && !weights) ||
      check_cuda(cudaMemset(counts, 0, count_bytes), "UMAP CSR cursors"))
    return 1;
  add_umap_outgoing_kernel<<<edge_blocks, threads>>>(
    ids, w, neighbors, weights, counts, p, offsets);
  if (check_cuda(cudaGetLastError(), "CUDA UMAP CSR outgoing")) return 1;
  add_umap_incoming_kernel<<<edge_blocks, threads>>>(
    ids, w, neighbors, weights, counts, p, offsets, incoming);
  if (check_cuda(cudaGetLastError(), "CUDA UMAP CSR incoming")) return 1;
  last_umap_union_edges = edges;
  last_umap_union_bytes = payload + count_bytes + sizeof(int);
  return 0;
}

__global__ void sort_umap_union_rows_kernel(int* neighbors,
                                            float* weights,
                                            const int* row_counts,
                                            int n,
                                            int width) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n) return;
  const int count = min(row_counts[row], width);
  const std::size_t base = static_cast<std::size_t>(row) * width;
  for (int i = 1; i < count; ++i) {
    const int nb = neighbors[base + i];
    const float weight = weights[base + i];
    int j = i - 1;
    while (j >= 0 && (neighbors[base + j] > nb ||
           (neighbors[base + j] == nb && weights[base + j] < weight))) {
      neighbors[base + j + 1] = neighbors[base + j];
      weights[base + j + 1] = weights[base + j];
      --j;
    }
    neighbors[base + j + 1] = nb;
    weights[base + j + 1] = weight;
  }
}

__global__ void random_init_kernel(float* values, int n, unsigned int seed,
                                   unsigned int first = 0) {
  const auto row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= static_cast<unsigned int>(n)) return;
  const auto at = static_cast<std::size_t>(row) * 2;
  values[at] = deterministic_unit(seed, first + row, 0u);
  values[at + 1] = deterministic_unit(seed, first + row, 1u);
}

__global__ void diffuse_init_kernel(const int* neighbors,
                                    const float* weights,
                                    const float* current,
                                    float* next,
                                    int n,
                                    int width, const int* offsets = nullptr) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n) return;
  float sx = 0.0f;
  float sy = 0.0f;
  float sw = 0.0f;
  const std::size_t begin = offsets ? offsets[row] :
    static_cast<std::size_t>(row) * width;
  const std::size_t end = offsets ? offsets[row + 1] : begin + width;
  for (std::size_t pos = begin; pos < end; ++pos) {
    const int nb = neighbors[pos];
    const float w = weights ? weights[pos] : 1.0f;
    if (nb < 0 || nb >= n || nb == row || w <= 0.0f) continue;
    sx += w * current[static_cast<std::size_t>(nb) * 2u];
    sy += w * current[static_cast<std::size_t>(nb) * 2u + 1u];
    sw += w;
  }
  if (sw <= 0.0f) {
    next[static_cast<std::size_t>(row) * 2u] = current[static_cast<std::size_t>(row) * 2u];
    next[static_cast<std::size_t>(row) * 2u + 1u] = current[static_cast<std::size_t>(row) * 2u + 1u];
  } else {
    next[static_cast<std::size_t>(row) * 2u] = sx / sw;
    next[static_cast<std::size_t>(row) * 2u + 1u] = sy / sw;
  }
}

__global__ void reduce_init_stats_kernel(const float* values,
                                         double* partial,
                                         int n) {
  extern __shared__ double shared[];
  double* sx = shared;
  double* sy = sx + blockDim.x;
  double* sx2 = sy + blockDim.x;
  double* sxy = sx2 + blockDim.x;
  double* sy2 = sxy + blockDim.x;
  const int tid = static_cast<int>(threadIdx.x);
  double ax = 0.0;
  double ay = 0.0;
  double ax2 = 0.0;
  double axy = 0.0;
  double ay2 = 0.0;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < static_cast<std::size_t>(n); i += gridDim.x * blockDim.x) {
    const double x = values[i * 2u];
    const double y = values[i * 2u + 1u];
    ax += x;
    ay += y;
    ax2 += x * x;
    axy += x * y;
    ay2 += y * y;
  }
  sx[tid] = ax;
  sy[tid] = ay;
  sx2[tid] = ax2;
  sxy[tid] = axy;
  sy2[tid] = ay2;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      sx[tid] += sx[tid + stride];
      sy[tid] += sy[tid + stride];
      sx2[tid] += sx2[tid + stride];
      sxy[tid] += sxy[tid + stride];
      sy2[tid] += sy2[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const std::size_t base = static_cast<std::size_t>(blockIdx.x) * 5u;
    partial[base] = sx[0];
    partial[base + 1u] = sy[0];
    partial[base + 2u] = sx2[0];
    partial[base + 3u] = sxy[0];
    partial[base + 4u] = sy2[0];
  }
}

__global__ void finalize_init_stats_kernel(const double* partial,
                                           double* stats,
                                           int n_blocks,
                                           int n) {
  extern __shared__ double shared[];
  double* sx = shared;
  double* sy = sx + blockDim.x;
  double* sx2 = sy + blockDim.x;
  double* sxy = sx2 + blockDim.x;
  double* sy2 = sxy + blockDim.x;
  const int tid = static_cast<int>(threadIdx.x);
  double ax = 0.0;
  double ay = 0.0;
  double ax2 = 0.0;
  double axy = 0.0;
  double ay2 = 0.0;
  for (int b = tid; b < n_blocks; b += static_cast<int>(blockDim.x)) {
    const std::size_t base = static_cast<std::size_t>(b) * 5u;
    ax += partial[base];
    ay += partial[base + 1u];
    ax2 += partial[base + 2u];
    axy += partial[base + 3u];
    ay2 += partial[base + 4u];
  }
  sx[tid] = ax;
  sy[tid] = ay;
  sx2[tid] = ax2;
  sxy[tid] = axy;
  sy2[tid] = ay2;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      sx[tid] += sx[tid + stride];
      sy[tid] += sy[tid + stride];
      sx2[tid] += sx2[tid + stride];
      sxy[tid] += sxy[tid + stride];
      sy2[tid] += sy2[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const double dn = static_cast<double>(max(n, 1));
    const double mean_x = sx[0] / dn;
    const double mean_y = sy[0] / dn;
    const double x_center_ss = fmax(sx2[0] - sx[0] * sx[0] / dn, 1.0e-24);
    const double y_center_ss = fmax(sy2[0] - sy[0] * sy[0] / dn, 1.0e-24);
    const double xy_center = sxy[0] - sx[0] * sy[0] / dn;
    const double norm_x = sqrt(x_center_ss);
    const double proj_y_on_x = xy_center / norm_x;
    const double y_resid_ss = fmax(y_center_ss - proj_y_on_x * proj_y_on_x, 1.0e-24);
    stats[0] = mean_x;
    stats[1] = mean_y;
    stats[2] = 1.0 / norm_x;
    stats[3] = proj_y_on_x;
    stats[4] = 1.0 / sqrt(y_resid_ss);
  }
}

__global__ void normalize_init_kernel(float* values,
                                      const double* stats,
                                      int n) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n) return;
  const std::size_t base = static_cast<std::size_t>(row) * 2u;
  const double x = (static_cast<double>(values[base]) - stats[0]) * stats[2];
  const double y_centered = static_cast<double>(values[base + 1u]) - stats[1];
  const double y = (y_centered - stats[3] * x) * stats[4];
  values[base] = static_cast<float>(x);
  values[base + 1u] = static_cast<float>(y);
}

#include "tsne_pca_scores.cuh"

__global__ void finalize_tsne_pca_init_stats_kernel(const double* partial,
                                                    double* stats,
                                                    int n_blocks,
                                                    int n) {
  extern __shared__ double shared[];
  double* sx = shared;
  double* sy = sx + blockDim.x;
  double* sx2 = sy + blockDim.x;
  double* sxy = sx2 + blockDim.x;
  double* sy2 = sxy + blockDim.x;
  const int tid = static_cast<int>(threadIdx.x);
  double ax = 0.0;
  double ay = 0.0;
  double ax2 = 0.0;
  double axy = 0.0;
  double ay2 = 0.0;
  for (int b = tid; b < n_blocks; b += static_cast<int>(blockDim.x)) {
    const std::size_t base = static_cast<std::size_t>(b) * 5u;
    ax += partial[base];
    ay += partial[base + 1u];
    ax2 += partial[base + 2u];
    axy += partial[base + 3u];
    ay2 += partial[base + 4u];
  }
  sx[tid] = ax;
  sy[tid] = ay;
  sx2[tid] = ax2;
  sxy[tid] = axy;
  sy2[tid] = ay2;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      sx[tid] += sx[tid + stride];
      sy[tid] += sy[tid + stride];
      sx2[tid] += sx2[tid + stride];
      sxy[tid] += sxy[tid + stride];
      sy2[tid] += sy2[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const double dn = static_cast<double>(max(n, 1));
    const double denom = static_cast<double>(max(n - 1, 1));
    const double mean_x = sx[0] / dn;
    const double mean_y = sy[0] / dn;
    const double ss_x = fmax(sx2[0] - sx[0] * sx[0] / dn, 0.0);
    const double ss_y = fmax(sy2[0] - sy[0] * sy[0] / dn, 0.0);
    const double sd_x = sqrt(ss_x / denom);
    const double sd_y = sqrt(ss_y / denom);
    const double max_sd = fmax(sd_x, sd_y);
    const double scale = (isfinite(max_sd) && max_sd > 0.0) ?
      (1.0e-4 / max_sd) :
      1.0;
    stats[0] = mean_x;
    stats[1] = mean_y;
    stats[2] = scale;
  }
}

__global__ void scale_tsne_pca_init_kernel(float* values,
                                           const double* stats,
                                           int n) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n) return;
  const std::size_t base = static_cast<std::size_t>(row) * 2u;
  values[base] = static_cast<float>((static_cast<double>(values[base]) - stats[0]) * stats[2]);
  values[base + 1u] = static_cast<float>((static_cast<double>(values[base + 1u]) - stats[1]) * stats[2]);
}

__global__ void fill_float_kernel(float* values, std::size_t n,
                                  float value) {
  const auto gid = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
    threadIdx.x;
  if (gid < n) values[gid] = value;
}

__global__ void standardize_stats_kernel(const double* values,
                                         double* stats,
                                         int n,
                                         int p) {
  extern __shared__ double shared[];
  double* sums = shared;
  double* sums2 = sums + blockDim.x;
  const int col = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (col >= p) return;

  double sum = 0.0;
  double sum2 = 0.0;
  const std::size_t base = static_cast<std::size_t>(col) * n;
  for (int row = tid; row < n; row += static_cast<int>(blockDim.x)) {
    const double x = values[base + row];
    sum += x;
    sum2 += x * x;
  }
  sums[tid] = sum;
  sums2[tid] = sum2;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      sums[tid] += sums[tid + stride];
      sums2[tid] += sums2[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const double dn = static_cast<double>(max(n, 1));
    const double mean = sums[0] / dn;
    const double denom = static_cast<double>(max(n - 1, 1));
    double variance = (sums2[0] - sums[0] * sums[0] / dn) / denom;
    if (!isfinite(variance) || variance <= 0.0) variance = 1.0;
    double scale = sqrt(variance);
    if (!isfinite(scale) || scale <= 0.0) scale = 1.0;
    stats[col] = mean;
    stats[static_cast<std::size_t>(p) + col] = scale;
  }
}

__global__ void standardize_apply_kernel(double* values,
                                         const double* stats,
                                         int n,
                                         int p) {
  const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int total = n * p;
  if (gid >= total) return;
  const int col = gid / n;
  const double center = stats[col];
  const double scale = stats[static_cast<std::size_t>(p) + col];
  values[gid] = (values[gid] - center) / scale;
}

__global__ void membership_project_kernel(const double* reference_layout,
                                          const int* projection_indices,
                                          const double* projection_distances,
                                          double* out,
                                          int n_reference,
                                          int n_query,
                                          int k,
                                          int n_components,
                                          int average_zeros) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n_query) return;

  constexpr double eps = 1.4901161193847656e-8;
  double adjusted[kCudaProjectionMaxK];
  double scratch[kCudaProjectionMaxK];
  int zero_count = 0;
  int first_zero = -1;
  double rho = kCudaDoubleInf;

  for (int j = 0; j < k; ++j) {
    const int idx = projection_indices[static_cast<std::size_t>(j) * n_query + row] - 1;
    double d = projection_distances[static_cast<std::size_t>(j) * n_query + row];
    if (!isfinite(d) || d < 0.0) d = 0.0;
    if (idx < 0 || idx >= n_reference) d = kCudaDoubleInf;
    if (d <= eps) {
      ++zero_count;
      if (first_zero < 0) first_zero = j;
    }
    if (d < rho) rho = d;
  }

  if (zero_count > 0) {
    const double inv_zero = average_zeros ? 1.0 / static_cast<double>(zero_count) : 1.0;
    for (int c = 0; c < n_components; ++c) {
      double value = 0.0;
      for (int j = 0; j < k; ++j) {
        double d = projection_distances[static_cast<std::size_t>(j) * n_query + row];
        if (!isfinite(d) || d < 0.0) d = 0.0;
        if ((average_zeros && d <= eps) || (!average_zeros && j == first_zero)) {
          const int idx = projection_indices[static_cast<std::size_t>(j) * n_query + row] - 1;
          if (idx >= 0 && idx < n_reference) {
            value += inv_zero * reference_layout[static_cast<std::size_t>(c) * n_reference + idx];
          }
        }
      }
      out[static_cast<std::size_t>(c) * n_query + row] = value;
    }
    return;
  }

  int positive_count = 0;
  for (int j = 0; j < k; ++j) {
    double d = projection_distances[static_cast<std::size_t>(j) * n_query + row];
    if (!isfinite(d) || d < 0.0) d = 0.0;
    const double value = fmax(0.0, d - rho);
    adjusted[j] = value;
    if (value > eps) scratch[positive_count++] = value;
  }
  if (positive_count == 0) {
    for (int j = 0; j < k; ++j) {
      double d = projection_distances[static_cast<std::size_t>(j) * n_query + row];
      if (!isfinite(d) || d < 0.0) d = 0.0;
      scratch[j] = d;
    }
    positive_count = k;
  }
  double sigma = median_device(scratch, positive_count);
  if (!isfinite(sigma) || sigma < eps) sigma = eps;

  double weight_sum = 0.0;
  for (int j = 0; j < k; ++j) {
    const double w = exp(-adjusted[j] / sigma);
    adjusted[j] = w;
    weight_sum += w;
  }
  if (!isfinite(weight_sum) || weight_sum <= 0.0) {
    weight_sum = static_cast<double>(k);
    for (int j = 0; j < k; ++j) adjusted[j] = 1.0;
  }

  for (int c = 0; c < n_components; ++c) {
    double value = 0.0;
    for (int j = 0; j < k; ++j) {
      const int idx = projection_indices[static_cast<std::size_t>(j) * n_query + row] - 1;
      if (idx >= 0 && idx < n_reference) {
        value += adjusted[j] * reference_layout[static_cast<std::size_t>(c) * n_reference + idx];
      }
    }
    out[static_cast<std::size_t>(c) * n_query + row] = value / weight_sum;
  }
}

__global__ void overwrite_landmark_rows_kernel(double* out,
                                               const double* landmark_layout,
                                               const int* landmark_indices,
                                               int n_landmarks,
                                               int n,
                                               int n_components) {
  const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int total = n_landmarks * n_components;
  if (gid >= total) return;
  const int landmark = gid % n_landmarks;
  const int component = gid / n_landmarks;
  const int row = landmark_indices[landmark] - 1;
  if (row < 0 || row >= n) return;
  out[static_cast<std::size_t>(component) * n + row] =
    landmark_layout[static_cast<std::size_t>(component) * n_landmarks + landmark];
}

static __device__ __forceinline__ int high_rank_device(const int* indices,
                                int index_rows,
                                int index_row,
                                int candidate,
                                int high_rank_limit) {
  for (int r = 0; r < high_rank_limit; ++r) {
    if (indices[static_cast<std::size_t>(r) * index_rows + index_row] - 1 == candidate) {
      return r + 1;
    }
  }
  return high_rank_limit + 1;
}

__global__ void structure_score_rows_kernel(const double* layout,
                                            const int* indices,
                                            const int* keep,
                                            const int* labels,
                                            double* row_scores,
                                            int n,
                                            int index_rows,
                                            int high_rank_limit,
                                            int preserve_k,
                                            int keep_n,
                                            int compact_indices,
                                            int n_label_levels) {
  const int kk = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (kk >= keep_n) return;

  const int query = keep[kk] - 1;
  if (query < 0 || query >= n) return;
  const int index_row = compact_indices ? kk : query;
  if (index_row < 0 || index_row >= index_rows) return;

  double low_dist[kCudaScoreMaxK];
  int low_idx[kCudaScoreMaxK];
  double high_dist[kCudaScoreMaxK];
  int high_idx[kCudaScoreMaxK];
  int low_count = 0;
  int high_count = 0;

  for (int r = 0; r < preserve_k; ++r) {
    const int high_nb = indices[static_cast<std::size_t>(r) * index_rows + index_row] - 1;
    if (high_nb < 0 || high_nb >= n) continue;
    const double d2 = layout_d2_2d(layout, n, query, high_nb);
    high_dist[high_count] = d2;
    high_idx[high_count] = high_nb;
    ++high_count;
  }
  for (int a = 1; a < high_count; ++a) {
    const double d = high_dist[a];
    const int idx = high_idx[a];
    int b = a - 1;
    while (b >= 0 && pair_less_device(d, idx, high_dist[b], high_idx[b])) {
      high_dist[b + 1] = high_dist[b];
      high_idx[b + 1] = high_idx[b];
      --b;
    }
    high_dist[b + 1] = d;
    high_idx[b + 1] = idx;
  }

  for (int candidate = 0; candidate < n; ++candidate) {
    if (candidate == query) continue;
    const double d2 = layout_d2_2d(layout, n, query, candidate);
    insert_top_neighbor(low_dist, low_idx, &low_count, preserve_k, d2, candidate);
  }
  if (low_count < preserve_k) return;

  int shared = 0;
  double trust_penalty = 0.0;
  for (int r = 0; r < preserve_k; ++r) {
    const int rank = high_rank_device(
      indices, index_rows, index_row, low_idx[r], high_rank_limit
    );
    if (rank <= preserve_k) ++shared;
    trust_penalty += fmax(0.0, static_cast<double>(rank - preserve_k));
  }

  double cont_penalty = 0.0;
  for (int t = 0; t < high_count; ++t) {
    int lower_rank_count = 0;
    for (int candidate = 0; candidate < n; ++candidate) {
      if (candidate == query) continue;
      const double d2 = layout_d2_2d(layout, n, query, candidate);
      if (pair_less_device(d2, candidate, high_dist[t], high_idx[t])) ++lower_rank_count;
    }
    const int low_rank = 1 + lower_rank_count;
    cont_penalty += fmax(0.0, static_cast<double>(low_rank - preserve_k));
  }

  double label_accuracy = 0.0;
  double label_accuracy_n = 0.0;
  if (labels != nullptr && n_label_levels > 0) {
    const int truth = labels[query];
    if (truth >= 1 && truth <= n_label_levels) {
      int best_label = 0;
      int best_count = 0;
      for (int label = 1; label <= n_label_levels; ++label) {
        int count = 0;
        for (int r = 0; r < preserve_k; ++r) {
          const int nb_label = labels[low_idx[r]];
          if (nb_label == label) ++count;
        }
        if (count > best_count) {
          best_count = count;
          best_label = label;
        }
      }
      if (best_count > 0) {
        label_accuracy = best_label == truth ? 1.0 : 0.0;
        label_accuracy_n = 1.0;
      }
    }
  }

  const double trust_denom = static_cast<double>(preserve_k) *
    static_cast<double>(max(1, high_rank_limit + 1 - preserve_k));
  const double cont_denom = static_cast<double>(preserve_k) *
    static_cast<double>(max(1, n - preserve_k));
  const double preservation = static_cast<double>(shared) / static_cast<double>(preserve_k);
  const double trust = fmax(0.0, fmin(1.0, 1.0 - trust_penalty / trust_denom));
  const double continuity = fmax(0.0, fmin(1.0, 1.0 - cont_penalty / cont_denom));
  const std::size_t base = static_cast<std::size_t>(kk) * kCudaScoreWidth;
  row_scores[base] = preservation;
  row_scores[base + 1u] = trust;
  row_scores[base + 2u] = continuity;
  row_scores[base + 3u] = label_accuracy;
  row_scores[base + 4u] = label_accuracy_n;
  row_scores[base + 5u] = 1.0;
}

__global__ void reduce_width_kernel(const double* rows,
                                    double* totals,
                                    int n_rows,
                                    int width) {
  extern __shared__ double shared[];
  const int tid = static_cast<int>(threadIdx.x);
  for (int metric = 0; metric < width; ++metric) {
    double value = 0.0;
    for (int row = tid; row < n_rows; row += static_cast<int>(blockDim.x)) {
      value += rows[static_cast<std::size_t>(row) * width + metric];
    }
    shared[static_cast<std::size_t>(metric) * blockDim.x + tid] = value;
  }
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (int metric = 0; metric < width; ++metric) {
        shared[static_cast<std::size_t>(metric) * blockDim.x + tid] +=
          shared[static_cast<std::size_t>(metric) * blockDim.x + tid + stride];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    for (int metric = 0; metric < width; ++metric) {
      totals[metric] = shared[static_cast<std::size_t>(metric) * blockDim.x];
    }
  }
}

__global__ void silhouette_rows_kernel(const double* layout,
                                       const int* labels,
                                       const int* counts,
                                       double* row_scores,
                                       int n,
                                       int n_label_levels) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n) return;
  const int own_label = labels[row];
  if (own_label < 1 || own_label > n_label_levels) return;
  const double x0 = layout[row];
  const double x1 = layout[static_cast<std::size_t>(n) + row];
  if (!isfinite(x0) || !isfinite(x1)) return;

  double sums[kCudaSilhouetteMaxLabels + 1];
  for (int label = 0; label <= n_label_levels; ++label) sums[label] = 0.0;

  for (int j = 0; j < n; ++j) {
    if (j == row) continue;
    const int label = labels[j];
    if (label < 1 || label > n_label_levels) continue;
    const double y0 = layout[j];
    const double y1 = layout[static_cast<std::size_t>(n) + j];
    if (!isfinite(y0) || !isfinite(y1)) continue;
    const double dx = x0 - y0;
    const double dy = x1 - y1;
    sums[label] += sqrt(dx * dx + dy * dy);
  }

  const int own_count = counts[own_label] - 1;
  const double a = own_count > 0 ? sums[own_label] / static_cast<double>(own_count) : 0.0;
  double b = kCudaDoubleInf;
  for (int label = 1; label <= n_label_levels; ++label) {
    if (label == own_label || counts[label] <= 0) continue;
    b = fmin(b, sums[label] / static_cast<double>(counts[label]));
  }
  double value = 0.0;
  if (isfinite(b)) {
    const double denom = fmax(a, b);
    value = denom > 0.0 ? (b - a) / denom : 0.0;
  }
  const std::size_t base = static_cast<std::size_t>(row) * 2u;
  row_scores[base] = value;
  row_scores[base + 1u] = 1.0;
}

__global__ void tsne_finalize_mean_kernel(const double* partial,
                                          double* stats,
                                          int n_blocks,
                                          std::uint64_t n) {
  extern __shared__ double shared[];
  double* sx = shared;
  double* sy = sx + blockDim.x;
  const int tid = static_cast<int>(threadIdx.x);
  double ax = 0.0;
  double ay = 0.0;
  for (int b = tid; b < n_blocks; b += static_cast<int>(blockDim.x)) {
    const std::size_t base = static_cast<std::size_t>(b) * 2u;
    ax += partial[base];
    ay += partial[base + 1u];
  }
  sx[tid] = ax;
  sy[tid] = ay;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      sx[tid] += sx[tid + stride];
      sy[tid] += sy[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const double dn = static_cast<double>((n > 0 ? n : 1));
    stats[0] = sx[0] / dn;
    stats[1] = sy[0] / dn;
  }
}

__global__ void tsne_center_kernel(float* current,
                                   const double* stats,
                                   std::uint64_t n) {
  const auto row = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= n) return;
  const std::size_t base = static_cast<std::size_t>(row) * 2u;
  current[base] -= static_cast<float>(stats[0]);
  current[base + 1u] -= static_cast<float>(stats[1]);
}

template <typename DistanceT>
__global__ void opentsne_affinity_sparse_kernel(const int* indices,
                                                const DistanceT* distances,
                                                float* probabilities,
                                                int n,
                                                int k,
                                                int offset,
                                                float perplexity,
                                                int global_n,
                                                int first,
                                                int* invalid) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n) return;

  const std::size_t row_base = static_cast<std::size_t>(row) * k;
  const int global_row = first + row;
  for (int j = 0; j < k; ++j) probabilities[row_base + j] = 0.0f;

  int valid = 0;
  for (int j = 0; j < k; ++j) {
    const int nb = indices[static_cast<std::size_t>(j) * n + row] - offset;
    const auto pos = static_cast<std::size_t>(j) * n + row;
    const double d = distances[pos];
    if (nb < 0 || nb >= global_n || !isfinite(d) || d < 0.0) {
      if (invalid != nullptr) atomicMax(invalid, 1);
      continue;
    }
    if (nb == global_row) continue;
    ++valid;
  }
  if (valid == 0) {
    // Silently omitting a row would lose its conditional probability mass.
    if (invalid != nullptr) atomicMax(invalid, 2);
    return;
  }
  // At maximum entropy the conditional distribution is exactly uniform.
  // Keep the validation above, including for rows containing a self ID.
  if (valid == 1 || perplexity >= valid) {
    const float weight = static_cast<float>(
      0.5 / (static_cast<double>(global_n) * valid));
    for (int j = 0; j < k; ++j) {
      const int nb = indices[static_cast<std::size_t>(j) * n + row] - offset;
      const auto pos = static_cast<std::size_t>(j) * n + row;
      const double d = distances[pos];
      if (nb < 0 || nb >= global_n || nb == global_row ||
          !isfinite(d) || d < 0.0) continue;
      probabilities[row_base + j] = weight;
    }
    return;
  }

  const double row_perplexity = fmax(1.0, fmin(static_cast<double>(perplexity),
                                               static_cast<double>(valid)));
  const double target_entropy = log(row_perplexity);
  double beta = 1.0;
  double beta_min = 0.0;
  double beta_max = 0.0;
  bool has_beta_min = false;
  bool has_beta_max = false;

  for (int iter = 0; iter < 200; ++iter) {
    double sum_p = kCudaDoubleMin;
    double weighted = 0.0;
    for (int j = 0; j < k; ++j) {
      const int nb = indices[static_cast<std::size_t>(j) * n + row] - offset;
      const auto pos = static_cast<std::size_t>(j) * n + row;
      const double d = distances[pos];
      if (nb < 0 || nb >= global_n || nb == global_row ||
          !isfinite(d) || d < 0.0) continue;
      const double d2 = d * d;
      const double p = exp(-d2 * beta);
      sum_p += p;
      weighted += d2 * p;
    }
    const double entropy = log(sum_p) + beta * weighted / sum_p;
    const double diff = entropy - target_entropy;
    if (fabs(diff) < 1.0e-5) break;
    if (diff > 0.0) {
      beta_min = beta;
      has_beta_min = true;
      beta = has_beta_max ? 0.5 * (beta + beta_max) : beta * 2.0;
    } else {
      beta_max = beta;
      has_beta_max = true;
      beta = has_beta_min ? 0.5 * (beta + beta_min) : beta * 0.5;
    }
    beta = fmax(beta, 1.0e-12);
  }

  double sum_p = kCudaDoubleMin;
  for (int j = 0; j < k; ++j) {
    const int nb = indices[static_cast<std::size_t>(j) * n + row] - offset;
    const auto pos = static_cast<std::size_t>(j) * n + row;
    const double d = distances[pos];
    if (nb < 0 || nb >= global_n || nb == global_row ||
        !isfinite(d) || d < 0.0) continue;
    sum_p += exp(-(d * d) * beta);
  }
  const double normalizer = 0.5 /
    (static_cast<double>(global_n) * sum_p);
  for (int j = 0; j < k; ++j) {
    const int nb = indices[static_cast<std::size_t>(j) * n + row] - offset;
    const auto pos = static_cast<std::size_t>(j) * n + row;
    const double d = distances[pos];
    if (nb < 0 || nb >= global_n || nb == global_row ||
        !isfinite(d) || d < 0.0) continue;
    probabilities[row_base + j] = static_cast<float>(exp(-(d * d) * beta) * normalizer);
  }
}

__global__ void opentsne_layout_stats_blocks_kernel(const float* current,
                                                    double* partial,
                                                    std::uint64_t n) {
  extern __shared__ double shared[];
  double* min_x = shared;
  double* max_x = min_x + blockDim.x;
  double* min_y = max_x + blockDim.x;
  double* max_y = min_y + blockDim.x;
  const int tid = static_cast<int>(threadIdx.x);
  double mnx = kCudaDoubleInf;
  double mxx = -kCudaDoubleInf;
  double mny = kCudaDoubleInf;
  double mxy = -kCudaDoubleInf;
  for (auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
         threadIdx.x; i < static_cast<std::size_t>(n);
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const double x = current[static_cast<std::size_t>(i) * 2u];
    const double y = current[static_cast<std::size_t>(i) * 2u + 1u];
    mnx = fmin(mnx, x);
    mxx = fmax(mxx, x);
    mny = fmin(mny, y);
    mxy = fmax(mxy, y);
  }
  min_x[tid] = mnx;
  max_x[tid] = mxx;
  min_y[tid] = mny;
  max_y[tid] = mxy;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      min_x[tid] = fmin(min_x[tid], min_x[tid + stride]);
      max_x[tid] = fmax(max_x[tid], max_x[tid + stride]);
      min_y[tid] = fmin(min_y[tid], min_y[tid + stride]);
      max_y[tid] = fmax(max_y[tid], max_y[tid + stride]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    const std::size_t base = static_cast<std::size_t>(blockIdx.x) * 4u;
    partial[base] = min_x[0];
    partial[base + 1u] = max_x[0];
    partial[base + 2u] = min_y[0];
    partial[base + 3u] = max_y[0];
  }
}

// An integer sum is independent of the order of concurrent deposits.
// Each point contributes at most once per cell. With p = 62 - floor(log2 n),
// n * 2^p < 2^63. Scale each axis separately so each term is at most 2^p.
using TsneBin = unsigned long long;
static_assert(sizeof(TsneBin) == sizeof(cufftComplex));
static_assert(alignof(TsneBin) <= alignof(cufftComplex));

__device__ __forceinline__ float tsne_moment_scale(double lo, double hi,
                                                    int p) {
  const double bound = fmax(fabs(lo), fabs(hi));
  if (lo > hi || !isfinite(bound)) return 0.0f;
  int exponent = 0;
  frexp(bound, &exponent);
  return ldexpf(1.0f, min(126, p - exponent));
}

__global__ void opentsne_finalize_layout_stats_kernel(
    double* partial, double* stats, int n_blocks, int grid_size,
    std::uint64_t n) {
  extern __shared__ double shared[];
  double* min_x = shared;
  double* max_x = min_x + blockDim.x;
  double* min_y = max_x + blockDim.x;
  double* max_y = min_y + blockDim.x;
  const int tid = static_cast<int>(threadIdx.x);
  double mnx = kCudaDoubleInf;
  double mxx = -kCudaDoubleInf;
  double mny = kCudaDoubleInf;
  double mxy = -kCudaDoubleInf;
  for (int b = tid; b < n_blocks; b += static_cast<int>(blockDim.x)) {
    const std::size_t base = static_cast<std::size_t>(b) * 4u;
    mnx = fmin(mnx, partial[base]);
    mxx = fmax(mxx, partial[base + 1u]);
    mny = fmin(mny, partial[base + 2u]);
    mxy = fmax(mxy, partial[base + 3u]);
  }
  min_x[tid] = mnx;
  max_x[tid] = mxx;
  min_y[tid] = mny;
  max_y[tid] = mxy;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      min_x[tid] = fmin(min_x[tid], min_x[tid + stride]);
      max_x[tid] = fmax(max_x[tid], max_x[tid + stride]);
      min_y[tid] = fmin(min_y[tid], min_y[tid + stride]);
      max_y[tid] = fmax(max_y[tid], max_y[tid + stride]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    const double cx = 0.5 * (min_x[0] + max_x[0]);
    const double cy = 0.5 * (min_y[0] + max_y[0]);
    double span = fmax(max_x[0] - min_x[0], max_y[0] - min_y[0]);
    if (!isfinite(span) || span <= 0.0) span = 1.0;
    const double half = 0.55 * span + 1.0e-3;
    const double spacing = (2.0 * half) / static_cast<double>(grid_size - 1);
    stats[0] = cx - half;
    stats[1] = cy - half;
    stats[2] = spacing;
    stats[3] = 1.0 / spacing;
    if (!n) return;
    // Reuse the consumed block bounds until the normalization reduction.
    const int p = __clzll(n) - 1;
    partial[0] = ldexpf(1.0f, p);
    partial[1] = tsne_moment_scale(min_x[0], max_x[0], p);
    partial[2] = tsne_moment_scale(min_y[0], max_y[0], p);
  }
}

__global__ void opentsne_fft_clear_kernel(
    TsneBin* mass, TsneBin* mass_x, TsneBin* mass_y,
    cufftComplex* kernel_q, cufftComplex* kernel_q2, const double* stats,
    int fft_size, int grid_size) {
  const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int total = fft_size * fft_size;
  if (gid >= total) return;
  mass[gid] = mass_x[gid] = mass_y[gid] = 0;
  kernel_q[gid].x = kernel_q[gid].y = 0.0f;
  kernel_q2[gid].x = kernel_q2[gid].y = 0.0f;

  const int y = gid / fft_size;
  const int x = gid - y * fft_size;
  const int dx = x < grid_size ? x : x - fft_size;
  const int dy = y < grid_size ? y : y - fft_size;
  if (abs(dx) < grid_size && abs(dy) < grid_size) {
    const float spacing = static_cast<float>(stats[2]);
    const float d2 = (static_cast<float>(dx * dx + dy * dy) * spacing * spacing);
    const float q = 1.0f / (1.0f + d2);
    kernel_q[gid].x = q;
    kernel_q2[gid].x = q * q;
  }
}

__device__ __forceinline__ float2 tsne_fft_grid_point(float x, float y,
    const double* stats, int grid_size) {
  const float scale = static_cast<float>(stats[3]);
  const float last = static_cast<float>(grid_size - 1);
  return make_float2(
    fminf(last, fmaxf(0.0f, (x - static_cast<float>(stats[0])) * scale)),
    fminf(last, fmaxf(0.0f, (y - static_cast<float>(stats[1])) * scale)));
}

template<bool Resident>
__device__ __forceinline__ void tsne_fft_deposit(TsneBin* cells, int pos,
    float value, float scale) {
  if constexpr (!Resident) {
    atomicAdd(&reinterpret_cast<cufftComplex*>(cells)[pos].x, value);
    return;
  }
  // Signed contributions add modulo 2^64 with unsigned CUDA atomics.
  atomicAdd(cells + pos, static_cast<TsneBin>(__float2ll_rn(value * scale)));
}

template<bool Resident = true>
__global__ void opentsne_fft_scatter_kernel(
    const float* current, TsneBin* mass, TsneBin* mass_x, TsneBin* mass_y,
    const double* stats, std::uint64_t n, int grid_size, int fft_size,
    const double* scales) {
  const auto row = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= n) return;
  const std::size_t base = static_cast<std::size_t>(row) * 2u;
  const float x = current[base];
  const float y = current[base + 1u];
  // Avoid undefined float-to-integer conversion on an invalid layout.
  // The coordinate itself remains nonfinite for the output audit.
  if (Resident && (!isfinite(x) || !isfinite(y))) return;
  const auto point = tsne_fft_grid_point(x, y, stats, grid_size);
  const float gx = point.x;
  const float gy = point.y;
  const int x0 = min(grid_size - 2, max(0, static_cast<int>(floorf(gx))));
  const int y0 = min(grid_size - 2, max(0, static_cast<int>(floorf(gy))));
  const int x1 = x0 + 1;
  const int y1 = y0 + 1;
  const float tx = gx - static_cast<float>(x0);
  const float ty = gy - static_cast<float>(y0);
  const float w00 = (1.0f - tx) * (1.0f - ty);
  const float w10 = tx * (1.0f - ty);
  const float w01 = (1.0f - tx) * ty;
  const float w11 = tx * ty;
  const int p00 = y0 * fft_size + x0;
  const int p10 = y0 * fft_size + x1;
  const int p01 = y1 * fft_size + x0;
  const int p11 = y1 * fft_size + x1;
  const float sm = Resident ? scales[0] : 1.0f;
  const float sx = Resident ? scales[1] : 1.0f;
  const float sy = Resident ? scales[2] : 1.0f;
  tsne_fft_deposit<Resident>(mass, p00, w00, sm);
  tsne_fft_deposit<Resident>(mass, p10, w10, sm);
  tsne_fft_deposit<Resident>(mass, p01, w01, sm);
  tsne_fft_deposit<Resident>(mass, p11, w11, sm);
  tsne_fft_deposit<Resident>(mass_x, p00, w00 * x, sx);
  tsne_fft_deposit<Resident>(mass_x, p10, w10 * x, sx);
  tsne_fft_deposit<Resident>(mass_x, p01, w01 * x, sx);
  tsne_fft_deposit<Resident>(mass_x, p11, w11 * x, sx);
  tsne_fft_deposit<Resident>(mass_y, p00, w00 * y, sy);
  tsne_fft_deposit<Resident>(mass_y, p10, w10 * y, sy);
  tsne_fft_deposit<Resident>(mass_y, p01, w01 * y, sy);
  tsne_fft_deposit<Resident>(mass_y, p11, w11 * y, sy);
}

__global__ void tsne_restore_fft_bins(cufftComplex* slab,
    const double* scales, int grid, int stride) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= grid * grid) return;
  const int axis = blockIdx.y;
  auto* cell = slab + axis * stride * stride + i / grid * stride + i % grid;
  TsneBin bits;
  memcpy(&bits, cell, sizeof(bits));
  const float sum = bits <= LLONG_MAX ? __ull2float_rn(bits) :
    -__ull2float_rn(~bits + 1ull);
  const float scale = scales[axis];
  const float value = scale > 0.0f ? sum * (1.0f / scale) : CUDART_NAN_F;
  *cell = make_float2(value, 0.0f);
}

__global__ void opentsne_fft_multiply_all_kernel(const cufftComplex* mass,
                                                 const cufftComplex* mass_x,
                                                 const cufftComplex* mass_y,
                                                 const cufftComplex* kernel_q,
                                                 const cufftComplex* kernel_q2,
                                                 cufftComplex* q,
                                                 cufftComplex* q2,
                                                 cufftComplex* xq2,
                                                 cufftComplex* yq2,
                                                 int total) {
  const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (gid >= total) return;
  const cufftComplex m = mass[gid];
  const cufftComplex mx = mass_x[gid];
  const cufftComplex my = mass_y[gid];
  const cufftComplex kq = kernel_q[gid];
  const cufftComplex kq2 = kernel_q2[gid];
  q[gid].x = m.x * kq.x - m.y * kq.y;
  q[gid].y = m.x * kq.y + m.y * kq.x;
  q2[gid].x = m.x * kq2.x - m.y * kq2.y;
  q2[gid].y = m.x * kq2.y + m.y * kq2.x;
  xq2[gid].x = mx.x * kq2.x - mx.y * kq2.y;
  xq2[gid].y = mx.x * kq2.y + mx.y * kq2.x;
  yq2[gid].x = my.x * kq2.x - my.y * kq2.y;
  yq2[gid].y = my.x * kq2.y + my.y * kq2.x;
}

__device__ inline float tsne_grid_real(cufftComplex x) { return x.x; }
#ifdef FASTEMBEDR_HAS_NCCL
__device__ inline float tsne_grid_real(float x) { return x; }
#endif

template <typename Sample>
static __device__ __forceinline__ float bilinear_grid_complex_real(
                                            const Sample* values,
                                            int fft_size,
                                            int grid_size,
                                            float gx,
                                            float gy) {
  const float cx = fminf(static_cast<float>(grid_size - 1), fmaxf(0.0f, gx));
  const float cy = fminf(static_cast<float>(grid_size - 1), fmaxf(0.0f, gy));
  const int x0 = min(grid_size - 2, max(0, static_cast<int>(floorf(cx))));
  const int y0 = min(grid_size - 2, max(0, static_cast<int>(floorf(cy))));
  const int x1 = x0 + 1;
  const int y1 = y0 + 1;
  const float tx = cx - static_cast<float>(x0);
  const float ty = cy - static_cast<float>(y0);
  const float w00 = (1.0f - tx) * (1.0f - ty);
  const float w10 = tx * (1.0f - ty);
  const float w01 = (1.0f - tx) * ty;
  const float w11 = tx * ty;
  return w00 * tsne_grid_real(values[y0 * fft_size + x0]) +
    w10 * tsne_grid_real(values[y0 * fft_size + x1]) +
    w01 * tsne_grid_real(values[y1 * fft_size + x0]) +
    w11 * tsne_grid_real(values[y1 * fft_size + x1]);
}

// After an owner exchange, only the remote part of the coordinator's
// permutation maps canonical rows back to their packed positions.
struct TsneFftTail {
  const float2* grouped;
  const int* inverse;
  int first;
};

// On tiny layouts, grid interpolation can underestimate self-mass by
// more than the off-diagonal sum. Match the CPU normalization policy.
constexpr unsigned kTsneDirectMassRows = 256;

template<bool Resident, bool Mapped>
__global__ void opentsne_fft_sum_q_kernel(const cufftComplex* q_grid,
                                          const float* current,
                                          const double* stats,
                                          double* partial,
                                          std::uint64_t n,
                                          int fft_size,
                                          int grid_size,
                                          float fft_scale,
                                          TsneFftTail tail) {
  extern __shared__ double shared[];
  const int tid = static_cast<int>(threadIdx.x);
  const TsneFftDiagonal diagonal(static_cast<float>(stats[2]));
  double local = 0.0;
  for (auto row = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
         threadIdx.x; row < static_cast<std::size_t>(n);
       row += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    if (Resident && n <= kTsneDirectMassRows) {
      const double x = current[2 * row];
      const double y = current[2 * row + 1];
      for (unsigned j = 0; j < n; ++j) {
        if (j == row) continue;
        const double dx = x - current[2 * j];
        const double dy = y - current[2 * j + 1];
        local += 1.0 / (1.0 + dx * dx + dy * dy);
      }
      continue;
    }
    // Keep the exact canonical row, thread and reduction order.
    const auto p = Mapped && row >= static_cast<unsigned>(tail.first) ?
      tail.grouped[tail.inverse[row]] :
      reinterpret_cast<const float2*>(current)[row];
    const auto gp = tsne_fft_grid_point(p.x, p.y, stats, grid_size);
    local += static_cast<double>(
      fft_scale * bilinear_grid_complex_real(q_grid, fft_size, grid_size, gp.x, gp.y)
    ) + diagonal.deficit(gp.x, gp.y);
  }
  shared[tid] = local;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) shared[tid] += shared[tid + stride];
    __syncthreads();
  }
  if (tid == 0) partial[blockIdx.x] = shared[0];
}

__global__ void opentsne_fft_finalize_sum_q_kernel(const double* partial,
                                                   double* stats,
                                                   int n_blocks) {
  extern __shared__ double shared[];
  const int tid = static_cast<int>(threadIdx.x);
  double total = 0.0;
  for (int b = tid; b < n_blocks; b += static_cast<int>(blockDim.x)) {
    total += partial[b];
  }
  shared[tid] = total;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) shared[tid] += shared[tid + stride];
    __syncthreads();
  }
  // The FFT has consumed the spacing, while interpolation needs both origins.
  if (tid == 0) stats[2] = shared[0];
}

template <bool Resident, bool Packed, typename Sample>
__device__ __forceinline__ float2 tsne_grid_force(
    float x, float y, const Sample* q2_grid, const Sample* xq2_grid,
    const Sample* yq2_grid, const double* stats, int fft_size,
    int grid_size, float fft_scale, std::uint64_t normalization_n) {
  const auto gp = tsne_fft_grid_point(x, y, stats, grid_size);
  // Packed updates interpolate row tiles using the full layout's mass.
  const auto estimate = stats[2] - double(normalization_n);
  const double sum_q = normalization_n <= kTsneDirectMassRows ?
    stats[2] : estimate;
  const float inv_sum_q = !Resident ?
    static_cast<float>(1.0 / fmax(estimate, 1.0e-12)) :
    (isfinite(sum_q) && sum_q > 0.0 ?
      static_cast<float>(1.0 / sum_q) : CUDART_NAN_F);
  const float q2 = fft_scale * bilinear_grid_complex_real(
    q2_grid, fft_size, grid_size, gp.x, gp.y);
  const float xq2 = fft_scale * bilinear_grid_complex_real(
    xq2_grid, fft_size, grid_size, gp.x, gp.y);
  const float yq2 = fft_scale * bilinear_grid_complex_real(
    yq2_grid, fft_size, grid_size, gp.x, gp.y);
  const float dx = -(x * q2 - xq2);
  const float dy = -(y * q2 - yq2);
  // The old two-kernel path rounded the product before adding attraction.
  if constexpr (Packed) {
    return make_float2(__fmul_rn(dx, inv_sum_q), __fmul_rn(dy, inv_sum_q));
  }
  return make_float2(dx * inv_sum_q, dy * inv_sum_q);
}

template <bool Resident = false, typename Sample>
__global__ void opentsne_fft_repulsive_gradient_kernel(
    const float* current, float* grad, const Sample* q2_grid,
    const Sample* xq2_grid, const Sample* yq2_grid, const double* stats,
    std::uint64_t n, int fft_size, int grid_size, float fft_scale,
    std::uint64_t normalization_n, bool add = false) {
  const auto row = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= n) return;
  const std::size_t base = static_cast<std::size_t>(row) * 2u;
  const auto f = tsne_grid_force<Resident, false>(current[base],
    current[base + 1u], q2_grid, xq2_grid, yq2_grid, stats,
    fft_size, grid_size, fft_scale, normalization_n);
  grad[base] = add ? grad[base] + f.x : f.x;
  grad[base + 1u] = add ? grad[base + 1u] + f.y : f.y;
}

#include "tsne_incoming_rows.cuh"

__global__ void opentsne_sparse_attractive_kernel(const int* indices,
                                                  const float* probabilities,
                                                  const float* current,
                                                  float* grad,
                                                  int n,
                                                  int k,
                                                  int offset,
                                                  int global_n,
                                                  int first,
                                                  float exaggeration,
                                                  float uniform) {
  const std::size_t gid =
    static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(n) * k;
  if (gid >= total) return;
  const int row = static_cast<int>(gid / k);
  const int col = static_cast<int>(gid -
    static_cast<std::size_t>(row) * k);
  const int global_row = first + row;
  const int nb = indices[static_cast<std::size_t>(col) * n + row] - offset;
  if (nb < 0 || nb >= global_n || nb == global_row) return;
  const float p = probabilities ? probabilities[gid] : uniform;
  if (p <= 0.0f || !isfinite(p)) return;
  const std::size_t rb = static_cast<std::size_t>(global_row) * 2u;
  const std::size_t nb_base = static_cast<std::size_t>(nb) * 2u;
  const float dx = current[rb] - current[nb_base];
  const float dy = current[rb + 1u] - current[nb_base + 1u];
  const float q = 1.0f / (1.0f + dx * dx + dy * dy);
  const float coeff = exaggeration * p * q;
  const float gx = coeff * dx;
  const float gy = coeff * dy;
  atomicAdd(grad + rb, gx);
  atomicAdd(grad + rb + 1u, gy);
  atomicAdd(grad + nb_base, -gx);
  atomicAdd(grad + nb_base + 1u, -gy);
}

__global__ void massive_tsne_attractive_kernel(
    const int* heads, const int* tails, const float* weights,
    const float* current, float* gradient, int edges,
    float exaggeration) {
  const int edge = static_cast<int>(blockIdx.x * blockDim.x +
                                    threadIdx.x);
  if (edge >= edges) return;
  const std::size_t from = static_cast<std::size_t>(heads[edge]) * 2u;
  const std::size_t to = static_cast<std::size_t>(tails[edge]) * 2u;
  const float dx = current[from] - current[to];
  const float dy = current[from + 1u] - current[to + 1u];
  const float factor = exaggeration * weights[edge] /
    (1.0f + dx * dx + dy * dy);
  atomicAdd(gradient + from, factor * dx);
  atomicAdd(gradient + from + 1u, factor * dy);
}

__global__ void massive_tsne_attractive_3d_kernel(
    const int* heads, const int* tails,
    const float* weights, const float* current,
    float* gradient, int edges, float exaggeration) {
  const int edge = static_cast<int>(blockIdx.x * blockDim.x +
                                    threadIdx.x);
  if (edge >= edges) return;
  const std::size_t from =
    static_cast<std::size_t>(heads[edge]) * 3u;
  const std::size_t to =
    static_cast<std::size_t>(tails[edge]) * 3u;
  float diff[3];
  float distance2 = 0.0f;
  for (int axis = 0; axis < 3; ++axis) {
    diff[axis] = current[from + axis] -
      current[to + axis];
    distance2 += diff[axis] * diff[axis];
  }
  const float factor = exaggeration * weights[edge] /
    (1.0f + distance2);
  for (int axis = 0; axis < 3; ++axis) {
    atomicAdd(gradient + from + axis, factor * diff[axis]);
  }
}

template <int dimensions, bool symmetric = false>
__global__ void massive_tsne_attractive_rows_kernel(
    const int* row_ends, const int* indices, const float* weights,
    const float* current, float* gradient, int first, int rows,
    int edges, int vertices, unsigned int* invalid, float exaggeration) {
  constexpr int lanes = 32;
  const int lane = threadIdx.x % lanes;
  const int row = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
  if (row >= rows) return;
  const auto from = static_cast<std::size_t>(first + row) * dimensions;
  const int start = row == 0 ? 0 : row_ends[row - 1];
  const int stop = row_ends[row];
  if (start < 0 || stop < start || stop > edges ||
      (row == rows - 1 && stop != edges)) {
    if (lane == 0) atomicOr(invalid, 1u);
    return;
  }
  const auto begin = static_cast<std::size_t>(start);
  const auto end = static_cast<std::size_t>(stop);
  float total[dimensions] = {};
  for (auto edge = begin + lane; edge < end; edge += lanes) {
    const int target = indices[edge];
    const float weight = weights[edge];
    const auto bits = __float_as_uint(weight);
    const bool bad_weight = bits > 0x3f800000u && bits != 0x80000000u;
    if (target < 1 || target > vertices || target == first + row + 1 ||
        (symmetric && target < first + row + 1) ||
        (edge > begin && target <= indices[edge - 1]) || bad_weight) {
      atomicOr(invalid, 1u);
      continue;
    }
    const auto to = static_cast<std::size_t>(target - 1) * dimensions;
    const float dx = current[from] - current[to];
    const float dy = current[from + 1] - current[to + 1];
    float dz = 0.0f;
    float denominator = 1.0f + dx * dx + dy * dy;
    if constexpr (dimensions == 3) {
      dz = current[from + 2] - current[to + 2];
      denominator = 1.0f + (dx * dx + dy * dy + dz * dz);
    }
    const float factor = exaggeration * weight / denominator;
    total[0] += factor * dx;
    total[1] += factor * dy;
    if constexpr (dimensions == 3) total[2] += factor * dz;
    if constexpr (symmetric) {
      atomicAdd(gradient + to, -factor * dx);
      atomicAdd(gradient + to + 1, -factor * dy);
      if constexpr (dimensions == 3)
        atomicAdd(gradient + to + 2, -factor * dz);
    }
  }
  for (int step = lanes / 2; step > 0; step /= 2) {
    for (int axis = 0; axis < dimensions; ++axis) {
      total[axis] += __shfl_down_sync(0xffffffffu, total[axis], step);
    }
  }
  if (lane == 0 && begin != end) {
    for (int axis = 0; axis < dimensions; ++axis) {
      if constexpr (symmetric) atomicAdd(gradient + from + axis, total[axis]);
      else gradient[from + axis] += total[axis];
    }
  }
}

template <bool Packed = false>
__global__ void opentsne_update_reduce_kernel(
    float* current, const float* grad, float* gains, float* update,
    double* partial, std::uint64_t n, float learning_rate, float momentum,
    float min_gain, float max_step_norm, const double* stats = nullptr,
    int grid = 0, float scale = 0, std::uint64_t global_rows = 0) {
  extern __shared__ double shared[];
  double* sx = shared;
  double* sy = sx + blockDim.x;
  const int tid = static_cast<int>(threadIdx.x);
  const auto row = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  double x_sum = 0.0;
  double y_sum = 0.0;
  if (row < n) {
    const std::size_t base = static_cast<std::size_t>(row) * 2u;
    float2 f;
    if constexpr (Packed) {
      const auto* q = reinterpret_cast<const float*>(stats + 4);
      f = tsne_grid_force<true, true>(current[base], current[base + 1],
        q, q + grid * grid, q + 2 * grid * grid, stats, grid, grid,
        scale, global_rows);
    }
    float step_x;
    float step_y;
    for (int d = 0; d < 2; ++d) {
      const std::size_t pos = base + static_cast<std::size_t>(d);
      float g = grad[pos];
      if constexpr (Packed) g += d == 0 ? f.x : f.y;
      const float old = update[pos];
      const bool sign_changed =
        tsne_sign_component(old) != tsne_sign_component(g);
      float gain = sign_changed ?
        gains[pos] + 0.2f : gains[pos] * 0.8f + min_gain;
      gain = fmaxf(gain, min_gain);
      const float step = momentum * old - learning_rate * gain * g;
      gains[pos] = gain;
      update[pos] = step;
      if (d == 0) step_x = step; else step_y = step;
    }
    const bool clip = isfinite(max_step_norm) && max_step_norm > 0.0f;
    if (clip) {
      const float norm2 = step_x * step_x + step_y * step_y;
      const float max2 = max_step_norm * max_step_norm;
      if (norm2 > max2) {
        const float scale = max_step_norm / sqrtf(fmaxf(norm2, 1.0e-20f));
        step_x *= scale;
        step_y *= scale;
        update[base] = step_x;
        update[base + 1u] = step_y;
      }
    }
    current[base] += step_x;
    current[base + 1u] += step_y;
    x_sum = current[base];
    y_sum = current[base + 1u];
  }
  sx[tid] = x_sum;
  sy[tid] = y_sum;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      sx[tid] += sx[tid + stride];
      sy[tid] += sy[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const std::size_t base = static_cast<std::size_t>(blockIdx.x) * 2u;
    partial[base] = sx[0];
    partial[base + 1u] = sy[0];
  }
}

__global__ void mark_valid_graph_entries_rank_major_kernel(const int* neighbors,
                                                           const float* weights,
                                                           unsigned char* flags,
                                                           int n,
                                                           int width) {
  const int id = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int total = n * width;
  if (id >= total) return;
  const int rank = id / n;
  const int row = id - rank * n;
  const int dense_id = row * width + rank;
  const int nb = neighbors[dense_id];
  const float w = weights[dense_id];
  flags[id] = static_cast<unsigned char>(nb >= 0 && nb < n && nb != row && w > 0.0f);
}

__global__ void pack_coo_graph_from_selected_rank_major_kernel(const int* selected_ids,
                                                               const int* dense_neighbors,
                                                               const float* dense_weights,
                                                               int* coo_heads,
                                                               int* coo_tails,
                                                               float* coo_weights,
                                                               float* coo_epochs_per_sample,
                                                               float max_weight,
                                                               int edge_items,
                                                               int n,
                                                               int width) {
  const int out = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (out >= edge_items) return;
  const int id = selected_ids[out];
  const int rank = id / n;
  const int row = id - rank * n;
  const int dense_id = row * width + rank;
  const int nb = dense_neighbors[dense_id];
  const float w = dense_weights[dense_id];
  coo_heads[out] = row;
  coo_tails[out] = nb;
  coo_weights[out] = w;
  coo_epochs_per_sample[out] = max_weight / fmaxf(w, 1.0e-6f);
}

static __device__ __forceinline__ int
positive_samples_this_epoch_umap_schedule(float period, unsigned int epoch) {
  if (period <= 0.0f || !isfinite(period) || epoch == 0u) return 0;
  const float now = static_cast<float>(epoch);
  const float previous = static_cast<float>(epoch - 1u);
  const int current_sample = static_cast<int>(floorf(now / period));
  const int previous_sample = static_cast<int>(floorf(previous / period));
  const int samples = current_sample - previous_sample;
  return samples > 0 ? samples : 0;
}

static __device__ __forceinline__ int
negative_samples_this_epoch_umap_schedule(float period,
                                                const EmbedParams p,
                                                unsigned int epoch) {
  if (p.negative_sample_rate <= 0 ||
      period <= 0.0f ||
      !isfinite(period) ||
      epoch == 0u) {
    return 0;
  }
  const float now = static_cast<float>(epoch);
  const float previous = static_cast<float>(epoch - 1u);
  const int current_sample = static_cast<int>(floorf(now / period));
  const int previous_sample = static_cast<int>(floorf(previous / period));
  if (current_sample <= previous_sample) return 0;

  const float negative_period = period / static_cast<float>(p.negative_sample_rate);
  if (negative_period <= 0.0f || !isfinite(negative_period)) return 0;
  const int current_total = static_cast<int>(
    floorf((now - negative_period) / negative_period)
  );
  int previous_total = 0;
  if (current_sample > 1) {
    const float previous_active_epoch =
      ceilf(static_cast<float>(current_sample - 1) * period);
    previous_total = static_cast<int>(
      floorf((previous_active_epoch - negative_period) / negative_period)
    );
  }
  const int samples = current_total - previous_total;
  return samples > 0 ? samples : 0;
}

// Read the same coordinates that other threads update with atomicAdd.
// The stochastic optimizer does not require an ordering across axes.
__device__ __forceinline__ float umap_position(float* value) {
  cuda::atomic_ref<float, cuda::thread_scope_device> x(*value);
  return x.load(cuda::memory_order_relaxed);
}

// File CSR has one-based tails. Resident rows are zero-based and may
// represent unit weights implicitly. Both refresh after each interaction.
template <bool csr, bool resident = false, bool scheduled = false>
__device__ __forceinline__ void umap_edge_2d(
    float* layout, int head, int gid, const int* tails,
    const float* weights, const float* epochs_per_sample,
    EmbedParams p, unsigned int epoch, float min_weight) {
  int tail = tails[gid];
  if constexpr (csr && !resident) {
    if (tail <= 0) return;
    --tail;
  }
  if (head < 0 || head >= p.n || tail < 0 || tail >= p.n || head == tail) return;

  float weight = 0.0f;
  // Only scheduled objective-zero edges may carry a negative sentinel.
  // It encodes one positive update and the exact negative sample count.
  const bool counted = scheduled && weights[gid] < 0;
  float period = 1.0f;
  if constexpr (csr) {
    if constexpr (resident) {
      weight = weights ? weights[gid] : 1.0f;
      if (!(weight > 0.0f)) return;
    } else {
      weight = weights[gid];
      if (!counted && weight < min_weight) return;
    }
    if (!counted) period = __fdiv_rn(p.max_weight, fmaxf(weight, 1.0e-6f));
  } else {
    period = epochs_per_sample[gid];
  }
  const int positive_samples = counted ? 1 :
    positive_samples_this_epoch_umap_schedule(period, epoch);
  if (positive_samples <= 0) return;
  if constexpr (!csr) {
    if (weights) weight = weights[gid];
  }

  const float alpha = p.learning_rate *
    (1.0f - static_cast<float>(epoch) / fmaxf(1.0f, static_cast<float>(p.n_epochs)));
  const float eps = 1.1920928955078125e-7f;

  for (int sample = 0; sample < positive_samples; ++sample) {
    const std::size_t head_base = static_cast<std::size_t>(head) * 2u;
    const std::size_t tail_base = static_cast<std::size_t>(tail) * 2u;
    const float head_x = umap_position(layout + head_base);
    const float head_y = umap_position(layout + head_base + 1u);
    const float tail_x = umap_position(layout + tail_base);
    const float tail_y = umap_position(layout + tail_base + 1u);
    const float dx = head_x - tail_x;
    const float dy = head_y - tail_y;
    const float d2 = fmaxf(eps, dx * dx + dy * dy);
    const float coeff = attractive_coeff(d2, weight, p);
    const float gx = clip4(coeff * dx) * alpha;
    const float gy = clip4(coeff * dy) * alpha;
    atomicAdd(layout + head_base, gx);
    atomicAdd(layout + head_base + 1u, gy);
    atomicAdd(layout + tail_base, -gx);
    atomicAdd(layout + tail_base + 1u, -gy);
  }

  const int neg_samples = counted ? -int(weight) - 1 :
    negative_samples_this_epoch_umap_schedule(period, p, epoch);
  const auto negative = [&](int sample) {
    return deterministic_vertex(p.n, p.seed, epoch, head, tail, sample);
  };
  unsigned next = 0;
  if constexpr (scheduled) {
    if (neg_samples) next = negative(0);
  }
  for (int s = 0; s < neg_samples; ++s) {
    const unsigned neg = scheduled ? next : negative(s);
    if constexpr (scheduled) {
      // A hint only. Reload every coordinate after the preceding move.
      if (s + 1 < neg_samples) {
        next = negative(s + 1);
        auto* pair = layout + 2ull * next;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(pair));
      }
    }
    if (static_cast<int>(neg) == head || static_cast<int>(neg) == tail) continue;

    const std::size_t head_base = static_cast<std::size_t>(head) * 2u;
    const std::size_t neg_base = static_cast<std::size_t>(neg) * 2u;
    const float head_x = umap_position(layout + head_base);
    const float head_y = umap_position(layout + head_base + 1u);
    const float neg_x = umap_position(layout + neg_base);
    const float neg_y = umap_position(layout + neg_base + 1u);
    const float ndx = head_x - neg_x;
    const float ndy = head_y - neg_y;
    const float nd2 = fmaxf(eps, ndx * ndx + ndy * ndy);
    const float rcoeff = repulsive_coeff(nd2, p);
    atomicAdd(layout + head_base, clip4(rcoeff * ndx) * alpha);
    atomicAdd(layout + head_base + 1u, clip4(rcoeff * ndy) * alpha);
  }
}

template <bool csr = false>
__global__ void embed_epoch_coo_atomic_kernel(float* layout,
                                             const int* heads,
                                             const int* tails,
                                             const float* weights,
                                             const float* epochs_per_sample,
                                             EmbedParams p,
                                             unsigned int epoch,
                                             int n_edges_capacity,
                                             float min_weight = 0.0f) {
  const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (gid >= n_edges_capacity) return;

  umap_edge_2d<csr>(layout, heads[gid], gid, tails, weights,
    epochs_per_sample, p, epoch, min_weight);
}

static __device__ __forceinline__ void add_umap_delta(
                               float* delta, std::size_t index,
                               float gradient, double) {
  atomicAdd(delta + index, gradient);
}

static __device__ __forceinline__ unsigned long long umap_fixed_bits(
    float gradient, double scale) {
  return static_cast<unsigned long long>(
    __double2ll_rn(static_cast<double>(gradient) * scale));
}

[[maybe_unused]] static __device__ __forceinline__ void add_umap_delta(
    unsigned long long* delta, std::size_t index, float gradient,
    double scale) {
  atomicAdd(delta + index, umap_fixed_bits(gradient, scale));
}

template <int Dimensions, bool Due = false, typename Delta>
__device__ __forceinline__ void embed_epoch_delta_edge(
    const float* layout, Delta* delta, int head, int tail, float weight,
    float period, EmbedParams p, unsigned int epoch, double delta_scale,
    unsigned action = 0) {
  if (head < 0 || head >= p.n || tail < 0 || tail >= p.n || head == tail) return;

  const int positive_samples = Due ? 1 :
    positive_samples_this_epoch_umap_schedule(period, epoch);
  if (positive_samples <= 0) return;

  const float alpha = p.learning_rate *
    (1.0f - static_cast<float>(epoch) / fmaxf(1.0f, static_cast<float>(p.n_epochs)));
  const float eps = 1.1920928955078125e-7f;

  for (int sample = 0; sample < positive_samples; ++sample) {
    const std::size_t head_base =
      static_cast<std::size_t>(head) * Dimensions;
    const std::size_t tail_base =
      static_cast<std::size_t>(tail) * Dimensions;
    float diff[Dimensions];
    float d2 = 0.0f;
    for (int axis = 0; axis < Dimensions; ++axis) {
      diff[axis] = layout[head_base + axis] -
        layout[tail_base + axis];
      d2 += diff[axis] * diff[axis];
    }
    d2 = fmaxf(eps, d2);
    const float coeff = attractive_coeff(d2, weight, p);
    for (int axis = 0; axis < Dimensions; ++axis) {
      const float gradient = clip4(coeff * diff[axis]) * alpha;
      add_umap_delta(delta, head_base + axis, gradient,
        delta_scale);
      add_umap_delta(delta, tail_base + axis, -gradient,
        delta_scale);
    }
  }

  const int neg_samples = Due ? static_cast<int>(action) - 1 :
    negative_samples_this_epoch_umap_schedule(period, p, epoch);
  for (int s = 0; s < neg_samples; ++s) {
    const unsigned int neg = deterministic_vertex(
      static_cast<unsigned int>(p.n),
      p.seed,
      epoch,
      static_cast<unsigned int>(head),
      static_cast<unsigned int>(tail),
      static_cast<unsigned int>(s)
    );
    if (static_cast<int>(neg) == head || static_cast<int>(neg) == tail) continue;

    const std::size_t head_base =
      static_cast<std::size_t>(head) * Dimensions;
    const std::size_t neg_base =
      static_cast<std::size_t>(neg) * Dimensions;
    float diff[Dimensions];
    float nd2 = 0.0f;
    for (int axis = 0; axis < Dimensions; ++axis) {
      diff[axis] = layout[head_base + axis] -
        layout[neg_base + axis];
      nd2 += diff[axis] * diff[axis];
    }
    nd2 = fmaxf(eps, nd2);
    const float rcoeff = repulsive_coeff(nd2, p);
    for (int axis = 0; axis < Dimensions; ++axis) {
      add_umap_delta(delta, head_base + axis,
        clip4(rcoeff * diff[axis]) * alpha, delta_scale);
    }
  }
}

template <int Dimensions, typename Delta>
__global__ void embed_epoch_coo_delta_kernel(const float* layout,
                                             Delta* delta,
                                             const int* heads,
                                             const int* tails,
                                             const float* weights,
                                             const float* epochs_per_sample,
                                             EmbedParams p,
                                             unsigned int epoch,
                                             int n_edges_capacity,
                                             double delta_scale) {
  const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (gid >= n_edges_capacity) return;

  embed_epoch_delta_edge<Dimensions>(layout, delta, heads[gid],
    tails[gid], weights ? weights[gid] : 0.0f, epochs_per_sample[gid],
    p, epoch, delta_scale);
}

__global__ void embed_epoch_row_atomic_kernel(float* layout,
                                              const int* neighbors,
                                              const float* weights,
                                              EmbedParams p,
                                              unsigned int epoch,
                                              const int* offsets) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
  const int warps_per_block = static_cast<int>(blockDim.x) >> 5;
  const int first_row = static_cast<int>(blockIdx.x) * warps_per_block +
    warp_in_block;
  const int row_stride = static_cast<int>(gridDim.x) * warps_per_block;
  const auto rows = static_cast<unsigned int>(p.n);
  for (unsigned int head = first_row; head < rows; head += row_stride) {
    int begin = offsets[head];
    const int end = offsets[head + 1];
    while (begin < end) {
      const int count = min(warpSize, end - begin);
      if (lane < count) {
        umap_edge_2d<true, true>(layout, head, begin + lane, neighbors,
          weights, nullptr, p, epoch, 0.0f);
      }
      begin += count;
      // All updates from this group must precede the next group of a hub.
      if (begin < end) __syncwarp();
    }
  }
}

template <int Dimensions>
__global__ void apply_delta_sanitize_layout_kernel(float* layout,
                                                   const float* delta,
                                                   int n,
                                                   float max_abs_coord) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n) return;
  const std::size_t base = static_cast<std::size_t>(row) * Dimensions;
  for (int axis = 0; axis < Dimensions; ++axis) {
    float value = layout[base + axis] + delta[base + axis];
    layout[base + axis] = isfinite(value) ?
      fminf(max_abs_coord, fmaxf(-max_abs_coord, value)) : value;
  }
}

static __device__ __forceinline__ float umap_fixed_update(float old,
    unsigned long long bits, float limit, double scale) {
  const double value = bits <= static_cast<unsigned long long>(LLONG_MAX) ?
    static_cast<double>(bits) : -static_cast<double>(~bits + 1ull);
  const float next = old + static_cast<float>(value / scale);
  return isfinite(next) ? fminf(limit, fmaxf(-limit, next)) : next;
}

template <int Dimensions>
__global__ void apply_fixed_delta_layout_kernel(float* layout,
    const unsigned long long* delta, int n, float max_abs_coord,
    double scale) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x +
    threadIdx.x);
  if (row >= n) return;
  const std::size_t base = static_cast<std::size_t>(row) * Dimensions;
  for (int axis = 0; axis < Dimensions; ++axis) {
    layout[base + axis] = umap_fixed_update(layout[base + axis],
      delta[base + axis], max_abs_coord, scale);
  }
}

__global__ void umap_sanitize_layout_kernel(float* layout,
                                            int n,
                                            float max_abs_coord) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n) return;
  const std::size_t base = static_cast<std::size_t>(row) * 2u;
  float x = layout[base];
  float y = layout[base + 1u];
  // Leave invalid values visible to the output and checkpoint checks.
  if (isfinite(x))
    layout[base] = fminf(max_abs_coord, fmaxf(-max_abs_coord, x));
  if (isfinite(y))
    layout[base + 1u] = fminf(max_abs_coord, fmaxf(-max_abs_coord, y));
}

template <typename DistanceT>
int prepare_device_knn_graph(const int* d_indices,
                             const DistanceT* d_distances,
                             int* d_neighbors,
                             float* d_weights,
                             int* d_counts,
                             int n,
                             int k,
                             int width,
                             int offset,
                             int objective,
                             CudaWorkspace* workspace = nullptr) {
  const KnnPrepParams params{n, k, width, offset};
  const int threads = 256;
  const int row_blocks = (n + threads - 1) / threads;
  if (objective != 0) {
    prepare_directed_knn_kernel<<<row_blocks, threads>>>(
      d_indices, d_distances, d_neighbors, d_weights, params
    );
    return check_cuda(cudaGetLastError(), "prepare_directed_knn_kernel launch");
  }

  int* d_direct_neighbors = nullptr;
  float* d_direct_weights = nullptr;
  const std::size_t graph_items = static_cast<std::size_t>(n) * width;
  const std::size_t direct_items = static_cast<std::size_t>(n) * k;
  const bool use_workspace = workspace != nullptr;
  if (use_workspace) {
    d_direct_neighbors = workspace->alloc<int>(
      direct_items, "directed graph temp neighbors");
    d_direct_weights = workspace->alloc<float>(
      direct_items, "directed graph temp weights");
    if (d_direct_neighbors == nullptr || d_direct_weights == nullptr) return 1;
  } else {
    if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_direct_neighbors),
                              direct_items * sizeof(int)),
                   "cudaMalloc(direct_neighbors)")) {
      return 1;
    }
    if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_direct_weights),
                              direct_items * sizeof(float)),
                   "cudaMalloc(direct_weights)")) {
      cudaFree(d_direct_neighbors);
      return 1;
    }
  }
  auto cleanup_direct = [&]() {
    if (!use_workspace) {
      cudaFree(d_direct_neighbors);
      cudaFree(d_direct_weights);
    }
  };

  const KnnPrepParams direct_params{n, k, k, offset};
  prepare_directed_knn_kernel<<<row_blocks, threads>>>(
    d_indices, d_distances, d_direct_neighbors, d_direct_weights, direct_params
  );
  if (check_cuda(cudaGetLastError(), "prepare_directed_knn_kernel(umap) launch")) {
    cleanup_direct();
    return 1;
  }

  const int total_blocks = (static_cast<int>(graph_items) + threads - 1) / threads;
  fill_umap_union_kernel<<<total_blocks, threads>>>(
    d_neighbors, d_weights, d_counts, n, width
  );
  if (check_cuda(cudaGetLastError(), "fill_umap_union_kernel launch")) {
    cleanup_direct();
    return 1;
  }

  const int edge_blocks = (n * k + threads - 1) / threads;
  add_umap_outgoing_kernel<<<edge_blocks, threads>>>(
    d_direct_neighbors, d_direct_weights, d_neighbors, d_weights, d_counts, params
  );
  if (check_cuda(cudaGetLastError(), "add_umap_outgoing_kernel launch")) {
    cleanup_direct();
    return 1;
  }
  add_umap_incoming_kernel<<<edge_blocks, threads>>>(
    d_direct_neighbors, d_direct_weights, d_neighbors, d_weights, d_counts, params
  );
  if (check_cuda(cudaGetLastError(), "add_umap_incoming_kernel launch")) {
    cleanup_direct();
    return 1;
  }

  cleanup_direct();
  return 0;
}

int normalize_device_init(float* d_values,
                          double* d_partial,
                          double* d_stats,
                          int n,
                          int stat_blocks,
                          int threads) {
  const std::size_t shared = static_cast<std::size_t>(threads) * 5u * sizeof(double);
  reduce_init_stats_kernel<<<stat_blocks, threads, shared>>>(d_values, d_partial, n);
  if (check_cuda(cudaGetLastError(), "reduce_init_stats_kernel launch")) return 1;
  finalize_init_stats_kernel<<<1, threads, shared>>>(d_partial, d_stats, stat_blocks, n);
  if (check_cuda(cudaGetLastError(), "finalize_init_stats_kernel launch")) return 1;
  const int blocks = (n + threads - 1) / threads;
  normalize_init_kernel<<<blocks, threads>>>(d_values, d_stats, n);
  return check_cuda(cudaGetLastError(), "normalize_init_kernel launch");
}

int scale_tsne_pca_device_init(float* d_values,
                               double* d_partial,
                               double* d_stats,
                               int n,
                               int stat_blocks,
                               int threads) {
  const std::size_t shared = static_cast<std::size_t>(threads) * 5u * sizeof(double);
  reduce_init_stats_kernel<<<stat_blocks, threads, shared>>>(d_values, d_partial, n);
  if (check_cuda(cudaGetLastError(), "reduce_init_stats_kernel(tsne pca init) launch")) return 1;
  finalize_tsne_pca_init_stats_kernel<<<1, threads, shared>>>(
    d_partial, d_stats, stat_blocks, n
  );
  if (check_cuda(cudaGetLastError(), "finalize_tsne_pca_init_stats_kernel launch")) return 1;
  const int blocks = (n + threads - 1) / threads;
  scale_tsne_pca_init_kernel<<<blocks, threads>>>(d_values, d_stats, n);
  return check_cuda(cudaGetLastError(), "scale_tsne_pca_init_kernel launch");
}

__global__ void convert_pca_input_kernel(const double* input,
                                         float* output,
                                         std::size_t count) {
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) *
    blockDim.x + threadIdx.x;
  if (index < count) output[index] = static_cast<float>(input[index]);
}

__global__ void pca_row_major_to_column_major_kernel(
    const float* input,
    float* output,
    int n,
    int p) {
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) *
    blockDim.x + threadIdx.x;
  const std::size_t count = static_cast<std::size_t>(n) * p;
  if (index >= count) return;
  const int row = static_cast<int>(index / p);
  const int column = static_cast<int>(index % p);
  output[static_cast<std::size_t>(column) * n + row] = input[index];
}

__global__ void preprocess_pca_columns_kernel(float* values,
                                              float* centers,
                                              float* scales,
                                              unsigned int* invalid,
                                              int n,
                                              int p,
                                              int apply_center,
                                              int apply_scale) {
  const int column = blockIdx.x;
  const int tid = threadIdx.x;
  if (column >= p) return;
  extern __shared__ float scratch[];
  const std::size_t offset = static_cast<std::size_t>(column) * n;
  const auto rows = static_cast<unsigned>(n);
  float sum = 0.0f;
  for (unsigned row = tid; row < rows; row += blockDim.x) {
    float value = values[offset + row];
    if (!isfinite(value)) {
      atomicExch(invalid, 1u);
      value = 0.0f;
    }
    sum += value;
  }
  scratch[tid] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) scratch[tid] += scratch[tid + stride];
    __syncthreads();
  }
  if (tid == 0) {
    const float mean = scratch[0] / static_cast<float>(n);
    scratch[0] = apply_center != 0 ? mean : 0.0f;
    centers[column] = scratch[0];
    if (!apply_scale) scales[column] = 1.0f;
  }
  // The unscaled path still validates every value and uses the same mean.
  if (!apply_scale) return;
  __syncthreads();
  const float center = scratch[0];
  __syncthreads();
  float sum_squares = 0.0f;
  for (unsigned row = tid; row < rows; row += blockDim.x) {
    const float centered = values[offset + row] - center;
    sum_squares += centered * centered;
  }
  scratch[tid] = sum_squares;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) scratch[tid] += scratch[tid + stride];
    __syncthreads();
  }
  if (tid == 0) {
    float column_scale = 1.0f;
    if (scratch[0] > 0.0f) {
      column_scale = sqrtf(
        scratch[0] / static_cast<float>(max(1, n - 1))
      );
    }
    scales[column] = isfinite(column_scale) && column_scale > 0.0f ?
      column_scale : 1.0f;
    scratch[0] = scales[column];
  }
  __syncthreads();
  const float inverse_scale = 1.0f / scratch[0];
  for (unsigned row = tid; row < rows; row += blockDim.x) {
    values[offset + row] =
      (values[offset + row] - center) * inverse_scale;
  }
}

// Independent subtractions can use many blocks per tall column.
__global__ void center_pca_columns_kernel(float* values, const float* centers,
                                          unsigned rows) {
  const auto offset = std::size_t(blockIdx.x) * rows;
  const auto first = blockIdx.y * blockDim.x + threadIdx.x;
  const float center = centers[blockIdx.x];
  for (auto row = first; row < rows; row += gridDim.y * blockDim.x)
    values[offset + row] -= center;
}

constexpr std::size_t kPcaUploadChunkItems = 1u << 20;

std::size_t cuda_pca_workspace_bytes(int n,
                                     int p,
                                     int n_components,
                                     bool input_is_double) {
  const std::size_t input_items = static_cast<std::size_t>(n) * p;
  const std::size_t component_items =
    static_cast<std::size_t>(n_components) * p;
  std::size_t bytes = align_bytes(input_items * sizeof(float));
  bytes += align_bytes(component_items * sizeof(float));
  bytes += 3u * align_bytes(
    static_cast<std::size_t>(n_components) * sizeof(float)
  );
  bytes += 2u * align_bytes(static_cast<std::size_t>(p) * sizeof(float));
  bytes += align_bytes(sizeof(unsigned int));
  if (input_is_double) {
    const std::size_t upload_items =
      std::min(input_items, kPcaUploadChunkItems);
    bytes += align_bytes(upload_items * sizeof(double));
  }
  return bytes;
}

int select_cuda_pca_decomposition(int requested_method,
                                  int n,
                                  int p,
                                  int n_components,
                                  int oversample,
                                  int power) {
  if (requested_method != 0) return requested_method;
  const int rank_limit = std::min(n - 1, p);
  const int sketch = std::min(
    rank_limit, n_components + std::max(0, oversample)
  );
  const std::size_t matrix_items = static_cast<std::size_t>(n) * p;
  const std::size_t pass_factor =
    static_cast<std::size_t>(2 * std::max(0, power) + 2);
  const std::size_t crossover = 12u * pass_factor * sketch;
  const bool truncated = sketch < rank_limit;
  const bool enough_work = matrix_items >= 250000u;
  return truncated && enough_work &&
    static_cast<std::size_t>(p) >= crossover ? 1 : 2;
}

template <typename HostT>
int cuda_pca_scores_to_device(const HostT* values,
                              int n,
                              int p,
                              int n_components,
                              float* d_scores_out,
                              unsigned int seed,
                              CudaWorkspace* workspace = nullptr,
                              bool center_input = true,
                              bool scale_input = false,
                              float* host_components_out = nullptr,
                              float* host_singular_out = nullptr,
                              float* host_center_out = nullptr,
                              float* host_scale_out = nullptr,
                              int requested_method = 0,
                              int requested_oversample = 16,
                              int requested_power = 2,
                              int* selected_method_out = nullptr,
                              const float* device_row_major = nullptr,
                              CudaPcaBorrow borrow = {}) {
  if ((values == nullptr && device_row_major == nullptr) ||
      d_scores_out == nullptr) {
    set_embedding_error("null pointer in CUDA device PCA initialization");
    return 1;
  }
  if (n < 2 || p < 2 || n_components < 1 || n_components > p) {
    set_embedding_error("invalid dimensions in CUDA device PCA initialization");
    return 1;
  }

  const std::size_t input_items = static_cast<std::size_t>(n) * p;
  const std::size_t component_items =
    static_cast<std::size_t>(n_components) * p;
#ifdef FASTEMBEDR_HAS_NCCL
  auto* times = borrow.run ? TsneTeamSetup::pca_times() : nullptr;
  if (times) times->begin();
#endif
  const bool input_is_double = std::is_same<HostT, double>::value;
  static_assert(
    std::is_same<HostT, float>::value ||
      std::is_same<HostT, double>::value,
    "CUDA PCA input must be float or double"
  );

  float* d_input = nullptr;
  float* d_components = nullptr;
  float* d_explained = nullptr;
  float* d_explained_ratio = nullptr;
  float* d_singular = nullptr;
  float* d_centers = nullptr;
  float* d_scales = nullptr;
  unsigned int* d_invalid = nullptr;
  double* d_upload = nullptr;
  const bool use_workspace = workspace != nullptr;
  auto cleanup = [&]() {
    if (!use_workspace) {
      if (d_input != nullptr) cudaFree(d_input);
      if (d_components != nullptr) cudaFree(d_components);
      if (d_explained != nullptr) cudaFree(d_explained);
      if (d_explained_ratio != nullptr) cudaFree(d_explained_ratio);
      if (d_singular != nullptr) cudaFree(d_singular);
      if (d_centers != nullptr) cudaFree(d_centers);
      if (d_scales != nullptr) cudaFree(d_scales);
      if (d_invalid != nullptr) cudaFree(d_invalid);
      if (d_upload != nullptr) cudaFree(d_upload);
    }
  };

  try {
    const std::size_t required_bytes = cuda_pca_workspace_bytes(
      n, p, n_components, input_is_double
    );
    if (!use_workspace &&
        check_embedding_memory_available(
          required_bytes, "CUDA device PCA initialization allocation preflight"
        )) {
      cleanup();
      return 1;
    }
    if (use_workspace) {
      d_input = workspace->alloc<float>(input_items, "cuda pca input");
      d_components = workspace->alloc<float>(
        component_items, "cuda pca components"
      );
      d_explained = workspace->alloc<float>(
        n_components, "cuda pca explained"
      );
      d_explained_ratio = workspace->alloc<float>(
        n_components, "cuda pca explained_ratio"
      );
      d_singular = workspace->alloc<float>(
        n_components, "cuda pca singular"
      );
      d_centers = workspace->alloc<float>(p, "cuda pca centers");
      d_scales = workspace->alloc<float>(p, "cuda pca scales");
      d_invalid = workspace->alloc<unsigned int>(
        1u, "cuda pca invalid flag"
      );
      if (input_is_double) {
        d_upload = workspace->alloc<double>(
          std::min(input_items, kPcaUploadChunkItems),
          "cuda pca double upload"
        );
      }
      if (d_input == nullptr || d_components == nullptr ||
          d_explained == nullptr || d_explained_ratio == nullptr ||
          d_singular == nullptr || d_centers == nullptr ||
          d_scales == nullptr || d_invalid == nullptr ||
          (input_is_double && d_upload == nullptr)) {
        cleanup();
        return 1;
      }
    } else {
      if (check_cuda(
            cudaMalloc(
              reinterpret_cast<void**>(&d_input),
              input_items * sizeof(float)
            ),
            "cudaMalloc(cuda pca input)"
          ) ||
          check_cuda(
            cudaMalloc(
              reinterpret_cast<void**>(&d_components),
              component_items * sizeof(float)
            ),
            "cudaMalloc(cuda pca components)"
          ) ||
          check_cuda(
            cudaMalloc(
              reinterpret_cast<void**>(&d_explained),
              n_components * sizeof(float)
            ),
            "cudaMalloc(cuda pca explained)"
          ) ||
          check_cuda(
            cudaMalloc(
              reinterpret_cast<void**>(&d_explained_ratio),
              n_components * sizeof(float)
            ),
            "cudaMalloc(cuda pca explained_ratio)"
          ) ||
          check_cuda(
            cudaMalloc(
              reinterpret_cast<void**>(&d_singular),
              n_components * sizeof(float)
            ),
            "cudaMalloc(cuda pca singular)"
          ) ||
          check_cuda(
            cudaMalloc(
              reinterpret_cast<void**>(&d_centers),
              static_cast<std::size_t>(p) * sizeof(float)
            ),
            "cudaMalloc(cuda pca centers)"
          ) ||
          check_cuda(
            cudaMalloc(
              reinterpret_cast<void**>(&d_scales),
              static_cast<std::size_t>(p) * sizeof(float)
            ),
            "cudaMalloc(cuda pca scales)"
          ) ||
          check_cuda(
            cudaMalloc(
              reinterpret_cast<void**>(&d_invalid),
              sizeof(unsigned int)
            ),
            "cudaMalloc(cuda pca invalid flag)"
          )) {
        cleanup();
        return 1;
      }
      if (input_is_double && check_cuda(
            cudaMalloc(
              reinterpret_cast<void**>(&d_upload),
              std::min(input_items, kPcaUploadChunkItems) * sizeof(double)
            ),
            "cudaMalloc(cuda pca double upload)"
          )) {
        cleanup();
        return 1;
      }
    }

    if (device_row_major != nullptr) {
      const int threads = 256;
      const int blocks = static_cast<int>(
        (input_items + threads - 1u) / threads
      );
      pca_row_major_to_column_major_kernel<<<blocks, threads>>>(
        device_row_major, d_input, n, p
      );
      if (check_cuda(
            cudaGetLastError(),
            "pca_row_major_to_column_major_kernel launch"
          )) {
        cleanup();
        return 1;
      }
    } else if constexpr (std::is_same<HostT, float>::value) {
      if (check_cuda(
            cudaMemcpy(
              d_input, values, input_items * sizeof(float),
              cudaMemcpyHostToDevice
            ),
            "cudaMemcpy(cuda pca float input H2D)"
          )) {
        cleanup();
        return 1;
      }
      if (borrow.run) {
#ifdef FASTEMBEDR_HAS_NCCL
        if (times) times->mark(times->input);
#endif
        char error[512] = {};
        if (borrow.run(borrow.plan, values, d_input, n, p,
                       error, sizeof(error))) {
          error[sizeof(error) - 1] = 0;
          set_embedding_error(std::string("CUDA graph repair: ") + error);
          cleanup();
          return 1;
        }
#ifdef FASTEMBEDR_HAS_NCCL
        if (times) times->begin();
#endif
      }
    } else {
      const int threads = 256;
      for (std::size_t offset = 0u; offset < input_items;
           offset += kPcaUploadChunkItems) {
        const std::size_t count = std::min(
          input_items - offset, kPcaUploadChunkItems
        );
        if (check_cuda(
              cudaMemcpy(
                d_upload, values + offset, count * sizeof(double),
                cudaMemcpyHostToDevice
              ),
              "cudaMemcpy(cuda pca double input H2D)"
            )) {
          cleanup();
          return 1;
        }
        const int blocks = static_cast<int>(
          (count + threads - 1u) / threads
        );
        convert_pca_input_kernel<<<blocks, threads>>>(
          d_upload, d_input + offset, count
        );
        if (check_cuda(
              cudaGetLastError(), "convert_pca_input_kernel launch"
            )) {
          cleanup();
          return 1;
        }
      }
    }

    if (check_cuda(
          cudaMemset(d_invalid, 0, sizeof(unsigned int)),
          "cudaMemset(cuda pca invalid flag)"
        )) {
      cleanup();
      return 1;
    }
    const int preprocess_threads = 256;
    preprocess_pca_columns_kernel<<<
      p, preprocess_threads, preprocess_threads * sizeof(float)
    >>>(
      d_input, d_centers, d_scales, d_invalid, n, p,
      center_input ? 1 : 0, scale_input ? 1 : 0
    );
    if (check_cuda(
          cudaGetLastError(), "preprocess_pca_columns_kernel launch"
        )) {
      cleanup();
      return 1;
    }
    if (!scale_input && center_input) {
      const int tiles = std::min((n - 1) / preprocess_threads + 1,
        std::max(1, 32768 / p));
      center_pca_columns_kernel<<<dim3(p, tiles), preprocess_threads>>>(
        d_input, d_centers, n);
      if (check_cuda(cudaGetLastError(), "center_pca_columns_kernel launch")) {
        cleanup();
        return 1;
      }
    }
    unsigned int invalid = 0u;
    if (check_cuda(
          cudaMemcpy(
            &invalid, d_invalid, sizeof(unsigned int),
            cudaMemcpyDeviceToHost
          ),
          "cudaMemcpy(cuda pca invalid flag D2H)"
        )) {
      cleanup();
      return 1;
    }
    if (invalid != 0u) {
      cleanup();
      set_embedding_error("PCA input must contain only finite values");
      return 1;
    }
    if (host_center_out != nullptr && check_cuda(
          cudaMemcpy(
            host_center_out, d_centers,
            static_cast<std::size_t>(p) * sizeof(float),
            cudaMemcpyDeviceToHost
          ),
          "cudaMemcpy(cuda pca centers D2H)"
        )) {
      cleanup();
      return 1;
    }
    if (host_scale_out != nullptr && check_cuda(
          cudaMemcpy(
            host_scale_out, d_scales,
            static_cast<std::size_t>(p) * sizeof(float),
            cudaMemcpyDeviceToHost
          ),
          "cudaMemcpy(cuda pca scales D2H)"
        )) {
      cleanup();
      return 1;
    }

    const int rank_limit = std::min(n - 1, p);
    int selected_method = select_cuda_pca_decomposition(
      requested_method, n, p, n_components,
      requested_oversample, requested_power
    );
#ifndef FASTEMBEDR_HAS_RAFT
    if (selected_method == 2) {
      if (requested_method == 2) {
        cleanup();
        set_embedding_error(
          "RAPIDS RAFT TSVD was requested but is not available in this build"
        );
        return 1;
      }
      selected_method = 1;
    }
#endif
    if (selected_method != 1 && selected_method != 2) {
      cleanup();
      set_embedding_error("invalid CUDA PCA decomposition selector");
      return 1;
    }
    if (selected_method_out != nullptr) {
      *selected_method_out = selected_method;
    }

#ifdef FASTEMBEDR_HAS_NCCL
    if (times) times->mark(times->preprocess);
#endif
    if (selected_method == 1) {
      const int oversample = std::min(
        rank_limit - n_components,
        std::max(0, requested_oversample)
      );
      const int power = std::max(0, requested_power);
#ifdef FASTEMBEDR_HAS_NCCL
      if (times && fastembedr_pca::ShardedRsvd::eligible(
            n, p, n_components + oversample,
            int(TsneTeamSetup::pca_devices().size()))) {
        fastembedr_pca::ShardedRsvd rsvd(n, p, n_components, oversample,
          power, TsneTeamSetup::pca_devices());
        times->mark(times->workspace);
        TsneTeamSetup::after_screen();
        rsvd.solve(d_input, static_cast<unsigned long long>(seed),
          d_scores_out, d_components, d_singular);
        times->device_rows = rsvd.device_rows();
      } else
#endif
      {
        fastembedr_pca::RsvdWorkspace rsvd(
          n, p, n_components, oversample, power, nullptr
        );
#ifdef FASTEMBEDR_HAS_NCCL
        if (times) times->mark(times->workspace);
        if (borrow.run) TsneTeamSetup::after_screen();
#endif
        rsvd.solve(
          d_input, static_cast<unsigned long long>(seed),
          d_scores_out, d_components, d_singular
        );
        rsvd.synchronize_and_validate();
      }
    } else {
#ifdef FASTEMBEDR_HAS_RAFT
      auto& handle = fastembedr_cuda::device_cache<raft::handle_t>();
#ifdef FASTEMBEDR_HAS_NCCL
      if (times) times->mark(times->workspace);
      if (borrow.run) TsneTeamSetup::after_screen();
#endif
      auto input_view = raft::make_device_matrix_view<
        float, std::size_t, raft::col_major
      >(d_input, static_cast<std::size_t>(n), static_cast<std::size_t>(p));
      auto scores_view = raft::make_device_matrix_view<
        float, std::size_t, raft::col_major
      >(
        d_scores_out, static_cast<std::size_t>(n),
        static_cast<std::size_t>(n_components)
      );
      auto components_view = raft::make_device_matrix_view<
        float, std::size_t, raft::col_major
      >(
        d_components, static_cast<std::size_t>(n_components),
        static_cast<std::size_t>(p)
      );
      auto explained_view = raft::make_device_vector_view<
        float, std::size_t
      >(d_explained, static_cast<std::size_t>(n_components));
      auto explained_ratio_view = raft::make_device_vector_view<
        float, std::size_t
      >(d_explained_ratio, static_cast<std::size_t>(n_components));
      auto singular_view = raft::make_device_vector_view<
        float, std::size_t
      >(d_singular, static_cast<std::size_t>(n_components));
      raft::linalg::paramsTSVD params;
      params.algorithm = raft::linalg::solver::COV_EIG_DQ;
      params.tol = 0.0f;
      params.n_iterations = 15;
      raft::linalg::tsvd_fit_transform(
        handle,
        params,
        input_view,
        scores_view,
        components_view,
        explained_view,
        explained_ratio_view,
        singular_view,
        true
      );
#else
      cleanup();
      set_embedding_error(
        "RAPIDS RAFT TSVD is not available in this build"
      );
      return 1;
#endif
    }

    if (check_cuda(
          cudaDeviceSynchronize(),
          "cudaDeviceSynchronize(cuda pca device init)"
        )) {
      cleanup();
      return 1;
    }
#ifdef FASTEMBEDR_HAS_NCCL
    if (times) times->mark(times->solve);
#endif
    if (host_components_out != nullptr &&
        check_cuda(
          cudaMemcpy(
            host_components_out,
            d_components,
            component_items * sizeof(float),
            cudaMemcpyDeviceToHost
          ),
          "cudaMemcpy(cuda pca components D2H)"
        )) {
      cleanup();
      return 1;
    }
    if (host_singular_out != nullptr &&
        check_cuda(
          cudaMemcpy(
            host_singular_out,
            d_singular,
            static_cast<std::size_t>(n_components) * sizeof(float),
            cudaMemcpyDeviceToHost
          ),
          "cudaMemcpy(cuda pca singular values D2H)"
        )) {
      cleanup();
      return 1;
    }
    cleanup();
    return 0;
  } catch (const std::exception& e) {
    cleanup();
    set_embedding_error(
      std::string("CUDA device PCA initialization failed: ") + e.what()
    );
    return 1;
  } catch (...) {
    cleanup();
    set_embedding_error(
      "CUDA device PCA initialization failed with an unknown error."
    );
    return 1;
  }
}

} // namespace

extern "C" int fastembedr_cuda_transform_tsne_from_host_knn(
    const int* indices,
    const float* distances,
    int index_offset,
    const float* reference_layout,
    const float* initial_layout,
    int n_reference,
    int n_query,
    int n_components,
    int k,
    float perplexity,
    int n_iter,
    int early_exaggeration_iter,
    float learning_rate,
    float early_exaggeration,
    float exaggeration,
    float initial_momentum,
    float final_momentum,
    float max_grad_norm,
    float max_step_norm,
    int n_negatives,
    int exact_repulsion_threshold,
    unsigned int seed,
    float* out) {
  embedding_last_error.clear();
  if (indices == nullptr || distances == nullptr ||
      reference_layout == nullptr || initial_layout == nullptr ||
      out == nullptr || n_reference < 1 || n_query < 1 || k < 1 ||
      k > kCudaProjectionMaxK || perplexity <= 0.0f ||
      (n_components != 2 && n_components != 3)) {
    set_embedding_error("invalid CUDA t-SNE transform inputs");
    return 1;
  }
  const std::size_t graph_items = static_cast<std::size_t>(n_query) * k;
  const std::size_t layout_items =
    static_cast<std::size_t>(n_reference) * n_components;
  const std::size_t query_items =
    static_cast<std::size_t>(n_query) * n_components;
  const std::size_t required_bytes =
    align_bytes(graph_items * sizeof(int)) +
    2u * align_bytes(graph_items * sizeof(float)) +
    align_bytes(layout_items * sizeof(float)) +
    3u * align_bytes(query_items * sizeof(float));
  if (check_embedding_memory_available(
        required_bytes, "CUDA t-SNE transform workspace")) return 1;
  CudaWorkspace workspace;
  if (workspace.init(required_bytes, "t-SNE transform")) return 1;
  int* d_indices = workspace.alloc<int>(graph_items, "transform indices");
  float* d_distances = workspace.alloc<float>(graph_items, "transform distances");
  float* d_probabilities = workspace.alloc<float>(graph_items, "transform probabilities");
  float* d_reference = workspace.alloc<float>(layout_items, "transform reference");
  float* d_current = workspace.alloc<float>(query_items, "transform current");
  float* d_gains = workspace.alloc<float>(query_items, "transform gains");
  float* d_updates = workspace.alloc<float>(query_items, "transform updates");
  if (d_indices == nullptr || d_distances == nullptr ||
      d_probabilities == nullptr || d_reference == nullptr ||
      d_current == nullptr || d_gains == nullptr || d_updates == nullptr) {
    return 1;
  }
  if (check_cuda(cudaMemcpy(
        d_indices, indices, graph_items * sizeof(int), cudaMemcpyHostToDevice),
        "cudaMemcpy(transform indices H2D)") ||
      check_cuda(cudaMemcpy(
        d_distances, distances, graph_items * sizeof(float),
        cudaMemcpyHostToDevice), "cudaMemcpy(transform distances H2D)") ||
      check_cuda(cudaMemcpy(
        d_reference, reference_layout, layout_items * sizeof(float),
        cudaMemcpyHostToDevice), "cudaMemcpy(transform reference H2D)") ||
      check_cuda(cudaMemcpy(
        d_current, initial_layout, query_items * sizeof(float),
        cudaMemcpyHostToDevice), "cudaMemcpy(transform initial H2D)")) {
    return 1;
  }
  constexpr int threads = 128;
  const int blocks = (n_query + threads - 1) / threads;
  landmark_tsne_probabilities_kernel<<<blocks, threads>>>(
    d_distances, d_probabilities, n_query, k, perplexity
  );
  if (n_components == 2) {
    landmark_tsne_state_init_kernel<2><<<blocks, threads>>>(
      d_gains, d_updates, n_query);
  } else {
    landmark_tsne_state_init_kernel<3><<<blocks, threads>>>(
      d_gains, d_updates, n_query);
  }
  if (check_cuda(cudaGetLastError(), "CUDA t-SNE transform setup")) return 1;
  const int total_iter = n_iter + early_exaggeration_iter;
  for (int iter = 0; iter < total_iter; ++iter) {
    const bool early = iter < early_exaggeration_iter;
    LandmarkTsneParams params{
      n_reference, n_query, k,
      std::max(1, std::min(n_negatives, n_reference)), seed,
      (n_reference <= exact_repulsion_threshold ||
       n_negatives >= n_reference) ? 1 : 0,
      learning_rate, early ? early_exaggeration : exaggeration,
      early ? initial_momentum : final_momentum,
      max_grad_norm, max_step_norm
    };
    if (n_components == 2) {
      landmark_tsne_epoch_kernel<2><<<blocks, threads>>>(
        d_reference, d_indices, d_probabilities, d_current,
        d_gains, d_updates, params, static_cast<unsigned int>(iter),
        index_offset);
    } else {
      landmark_tsne_epoch_kernel<3><<<blocks, threads>>>(
        d_reference, d_indices, d_probabilities, d_current,
        d_gains, d_updates, params, static_cast<unsigned int>(iter),
        index_offset);
    }
  }
  if (check_cuda(cudaGetLastError(), "CUDA t-SNE transform kernels") ||
      check_cuda(cudaMemcpy(
        out, d_current, query_items * sizeof(float),
        cudaMemcpyDeviceToHost),
        "cudaMemcpy(transform layout D2H)")) return 1;
  return 0;
}

extern "C" int fastembedr_cuda_landmark_tsne_from_device_knn(
    const int* device_indices,
    const float* device_distances,
    int index_offset,
    const float* reference_data,
    const float* query_data,
    const float* reference_layout,
    int n_reference,
    int n_query,
    int n_features,
    int n_components,
    int k,
    float perplexity,
    int n_iter,
    int early_exaggeration_iter,
    float learning_rate,
    float early_exaggeration,
    float exaggeration,
    float initial_momentum,
    float final_momentum,
    float max_grad_norm,
    float max_step_norm,
    int n_negatives,
    int exact_repulsion_threshold,
    unsigned int seed,
    int query_row_offset,
    int affine_neighbors,
    float affine_ridge,
    float max_extrapolation,
    float* out) {
  embedding_last_error.clear();
  if (device_indices == nullptr || device_distances == nullptr ||
      reference_data == nullptr || query_data == nullptr ||
      reference_layout == nullptr || out == nullptr) {
    set_embedding_error("null CUDA landmark t-SNE pointer");
    return 1;
  }
  if (n_reference < 1 || n_query < 1 || n_features < 1 || k < 1 ||
      k > kCudaProjectionMaxK || perplexity <= 0.0f ||
      (n_components != 2 && n_components != 3) ||
      n_iter < 0 || early_exaggeration_iter < 0 ||
      n_iter + early_exaggeration_iter < 0) {
    set_embedding_error("invalid CUDA landmark t-SNE dimensions or parameters");
    return 1;
  }
  n_negatives = std::max(1, std::min(n_negatives, n_reference));
  affine_neighbors = std::max(3, std::min(affine_neighbors, std::min(k, kCudaAffineMaxNeighbors)));
  const std::size_t reference_items = static_cast<std::size_t>(n_reference) * n_features;
  const std::size_t query_items = static_cast<std::size_t>(n_query) * n_features;
  const std::size_t layout_items =
    static_cast<std::size_t>(n_reference) * n_components;
  const std::size_t graph_items = static_cast<std::size_t>(n_query) * k;
  const std::size_t query_layout_items =
    static_cast<std::size_t>(n_query) * n_components;
  const std::size_t required_bytes =
    align_bytes(reference_items * sizeof(float)) +
    align_bytes(query_items * sizeof(float)) +
    align_bytes(layout_items * sizeof(float)) +
    align_bytes(graph_items * sizeof(float)) +
    3u * align_bytes(query_layout_items * sizeof(float));
  if (check_embedding_memory_available(required_bytes, "CUDA landmark t-SNE workspace")) return 1;
  CudaWorkspace workspace;
  if (workspace.init(required_bytes, "landmark t-SNE")) return 1;
  float* d_reference_data = workspace.alloc<float>(reference_items, "landmark t-SNE reference data");
  float* d_query_data = workspace.alloc<float>(query_items, "landmark t-SNE query data");
  float* d_reference_layout = workspace.alloc<float>(layout_items, "landmark t-SNE reference layout");
  float* d_probabilities = workspace.alloc<float>(graph_items, "landmark t-SNE probabilities");
  float* d_current = workspace.alloc<float>(query_layout_items, "landmark t-SNE current");
  float* d_gains = workspace.alloc<float>(query_layout_items, "landmark t-SNE gains");
  float* d_updates = workspace.alloc<float>(query_layout_items, "landmark t-SNE updates");
  if (d_reference_data == nullptr || d_query_data == nullptr || d_reference_layout == nullptr ||
      d_probabilities == nullptr || d_current == nullptr || d_gains == nullptr || d_updates == nullptr) return 1;
  if (check_cuda(cudaMemcpy(d_reference_data, reference_data, reference_items * sizeof(float), cudaMemcpyHostToDevice),
                 "cudaMemcpy(landmark t-SNE reference data H2D)") ||
      check_cuda(cudaMemcpy(d_query_data, query_data, query_items * sizeof(float), cudaMemcpyHostToDevice),
                 "cudaMemcpy(landmark t-SNE query data H2D)") ||
      check_cuda(cudaMemcpy(d_reference_layout, reference_layout, layout_items * sizeof(float), cudaMemcpyHostToDevice),
                 "cudaMemcpy(landmark t-SNE reference layout H2D)")) return 1;

  constexpr int threads = 128;
  const int blocks = (n_query + threads - 1) / threads;
  if (n_components == 2) {
    landmark_affine_projection_kernel<2><<<blocks, threads>>>(
      d_reference_data, d_query_data, d_reference_layout,
      device_indices, device_distances, d_current,
      n_reference, n_query, n_features, k, index_offset,
      affine_neighbors, affine_ridge, max_extrapolation);
  } else {
    landmark_affine_projection_kernel<3><<<blocks, threads>>>(
      d_reference_data, d_query_data, d_reference_layout,
      device_indices, device_distances, d_current,
      n_reference, n_query, n_features, k, index_offset,
      affine_neighbors, affine_ridge, max_extrapolation);
  }
  landmark_tsne_probabilities_kernel<<<blocks, threads>>>(
    device_distances, d_probabilities, n_query, k, perplexity
  );
  if (n_components == 2) {
    landmark_tsne_state_init_kernel<2><<<blocks, threads>>>(
      d_gains, d_updates, n_query);
  } else {
    landmark_tsne_state_init_kernel<3><<<blocks, threads>>>(
      d_gains, d_updates, n_query);
  }
  if (check_cuda(cudaGetLastError(), "CUDA landmark t-SNE setup kernels")) return 1;

  const int total_iter = n_iter + early_exaggeration_iter;
  for (int iter = 0; iter < total_iter; ++iter) {
    const bool early = iter < early_exaggeration_iter;
    LandmarkTsneParams params{
      n_reference,
      n_query,
      k,
      n_negatives,
      seed,
      (n_reference <= exact_repulsion_threshold || n_negatives >= n_reference) ? 1 : 0,
      learning_rate,
      early ? early_exaggeration : exaggeration,
      early ? initial_momentum : final_momentum,
      max_grad_norm,
      max_step_norm,
      query_row_offset
    };
    if (n_components == 2) {
      landmark_tsne_epoch_kernel<2><<<blocks, threads>>>(
        d_reference_layout, device_indices, d_probabilities,
        d_current, d_gains, d_updates, params,
        static_cast<unsigned int>(iter), index_offset);
    } else {
      landmark_tsne_epoch_kernel<3><<<blocks, threads>>>(
        d_reference_layout, device_indices, d_probabilities,
        d_current, d_gains, d_updates, params,
        static_cast<unsigned int>(iter), index_offset);
    }
  }
  if (check_cuda(cudaGetLastError(), "CUDA landmark t-SNE transform kernels") ||
      check_cuda(cudaMemcpy(out, d_current,
        query_layout_items * sizeof(float), cudaMemcpyDeviceToHost),
                 "cudaMemcpy(landmark t-SNE layout D2H)")) return 1;
  return 0;
}

extern "C" int fastembedr_cuda_landmark_umap_from_device_knn(
    const int* device_indices,
    const float* device_distances,
    int index_offset,
    const float* reference_data,
    const float* query_data,
    const float* reference_layout,
    const int* landmark_rows,
    const int* query_rows,
    int n_total,
    int n_reference,
    int n_query,
    int n_features,
    int n_components,
    int k,
    int n_epochs,
    int negative_sample_rate,
    float learning_rate,
    float a,
    float b,
    float repulsion_strength,
    unsigned int seed,
    int affine_neighbors,
    float affine_ridge,
    float max_extrapolation,
    int negative_reference_only,
    int query_seed_offset,
    float global_mean_override,
    float* out) {
  embedding_last_error.clear();
  if (device_indices == nullptr || device_distances == nullptr ||
      reference_data == nullptr || query_data == nullptr || reference_layout == nullptr ||
      landmark_rows == nullptr || query_rows == nullptr || out == nullptr) {
    set_embedding_error("null CUDA landmark UMAP pointer");
    return 1;
  }
  if (n_total < n_reference + n_query || n_reference < 1 || n_query < 1 ||
      n_features < 1 || (n_components != 2 && n_components != 3) ||
      k < 1 || k > kCudaProjectionMaxK || n_epochs < 0) {
    set_embedding_error("invalid CUDA landmark UMAP dimensions or parameters");
    return 1;
  }
  affine_neighbors = std::max(3, std::min(affine_neighbors, std::min(k, kCudaAffineMaxNeighbors)));
  const std::size_t reference_items = static_cast<std::size_t>(n_reference) * n_features;
  const std::size_t query_items = static_cast<std::size_t>(n_query) * n_features;
  const std::size_t reference_layout_items =
    static_cast<std::size_t>(n_reference) * n_components;
  const std::size_t query_layout_items =
    static_cast<std::size_t>(n_query) * n_components;
  const std::size_t full_layout_items =
    static_cast<std::size_t>(n_total) * n_components;
  const std::size_t graph_items = static_cast<std::size_t>(n_query) * k;
  const std::size_t required_bytes =
    align_bytes(reference_items * sizeof(float)) +
    align_bytes(query_items * sizeof(float)) +
    align_bytes(reference_layout_items * sizeof(float)) +
    align_bytes(static_cast<std::size_t>(n_reference) * sizeof(int)) +
    align_bytes(static_cast<std::size_t>(n_query) * sizeof(int)) +
    align_bytes(query_layout_items * sizeof(float)) +
    align_bytes(full_layout_items * sizeof(float)) +
    2u * align_bytes(graph_items * sizeof(float)) +
    align_bytes(sizeof(float)) + align_bytes(sizeof(unsigned int));
  if (check_embedding_memory_available(required_bytes, "CUDA landmark UMAP workspace")) return 1;
  CudaWorkspace workspace;
  if (workspace.init(required_bytes, "landmark UMAP")) return 1;
  float* d_reference_data = workspace.alloc<float>(reference_items, "landmark UMAP reference data");
  float* d_query_data = workspace.alloc<float>(query_items, "landmark UMAP query data");
  float* d_reference_layout = workspace.alloc<float>(reference_layout_items, "landmark UMAP reference layout");
  int* d_landmark_rows = workspace.alloc<int>(n_reference, "landmark UMAP landmark rows");
  int* d_query_rows = workspace.alloc<int>(n_query, "landmark UMAP query rows");
  float* d_query_layout = workspace.alloc<float>(query_layout_items, "landmark UMAP query layout");
  float* d_layout = workspace.alloc<float>(full_layout_items, "landmark UMAP full layout");
  float* d_weights = workspace.alloc<float>(graph_items, "landmark UMAP weights");
  float* d_epochs_per_sample = workspace.alloc<float>(graph_items, "landmark UMAP epoch schedule");
  float* d_distance_sum = workspace.alloc<float>(1u, "landmark UMAP distance sum");
  unsigned int* d_distance_count = workspace.alloc<unsigned int>(1u, "landmark UMAP distance count");
  if (d_reference_data == nullptr || d_query_data == nullptr || d_reference_layout == nullptr ||
      d_landmark_rows == nullptr || d_query_rows == nullptr || d_query_layout == nullptr ||
      d_layout == nullptr || d_weights == nullptr || d_epochs_per_sample == nullptr ||
      d_distance_sum == nullptr || d_distance_count == nullptr) return 1;
  if (check_cuda(cudaMemcpy(d_reference_data, reference_data, reference_items * sizeof(float), cudaMemcpyHostToDevice),
                 "cudaMemcpy(landmark UMAP reference data H2D)") ||
      check_cuda(cudaMemcpy(d_query_data, query_data, query_items * sizeof(float), cudaMemcpyHostToDevice),
                 "cudaMemcpy(landmark UMAP query data H2D)") ||
      check_cuda(cudaMemcpy(d_reference_layout, reference_layout, reference_layout_items * sizeof(float), cudaMemcpyHostToDevice),
                 "cudaMemcpy(landmark UMAP reference layout H2D)") ||
      check_cuda(cudaMemcpy(d_landmark_rows, landmark_rows, static_cast<std::size_t>(n_reference) * sizeof(int), cudaMemcpyHostToDevice),
                 "cudaMemcpy(landmark UMAP landmark rows H2D)") ||
      check_cuda(cudaMemcpy(d_query_rows, query_rows, static_cast<std::size_t>(n_query) * sizeof(int), cudaMemcpyHostToDevice),
                 "cudaMemcpy(landmark UMAP query rows H2D)") ||
      check_cuda(cudaMemset(d_layout, 0, full_layout_items * sizeof(float)),
                 "cudaMemset(landmark UMAP layout)") ||
      check_cuda(cudaMemset(d_distance_sum, 0, sizeof(float)),
                 "cudaMemset(landmark UMAP distance sum)") ||
      check_cuda(cudaMemset(d_distance_count, 0, sizeof(unsigned int)),
                 "cudaMemset(landmark UMAP distance count)")) return 1;

  constexpr int threads = 128;
  const int query_blocks = (n_query + threads - 1) / threads;
  if (n_components == 2) {
    landmark_affine_projection_kernel<2><<<query_blocks, threads>>>(
      d_reference_data, d_query_data, d_reference_layout,
      device_indices, device_distances, d_query_layout,
      n_reference, n_query, n_features, k, index_offset,
      affine_neighbors, affine_ridge, max_extrapolation);
  } else {
    landmark_affine_projection_kernel<3><<<query_blocks, threads>>>(
      d_reference_data, d_query_data, d_reference_layout,
      device_indices, device_distances, d_query_layout,
      n_reference, n_query, n_features, k, index_offset,
      affine_neighbors, affine_ridge, max_extrapolation);
  }
  const int assemble_items = std::max(n_reference, n_query);
  if (n_components == 2) {
    landmark_umap_assemble_kernel<2><<<
      (assemble_items + threads - 1) / threads, threads>>>(
      d_reference_layout, d_query_layout, d_landmark_rows, d_query_rows,
      n_reference, n_query, d_layout);
  } else {
    landmark_umap_assemble_kernel<3><<<
      (assemble_items + threads - 1) / threads, threads>>>(
      d_reference_layout, d_query_layout, d_landmark_rows, d_query_rows,
      n_reference, n_query, d_layout);
  }
  const int graph_count = n_query * k;
  landmark_distance_sum_kernel<<<(graph_count + threads - 1) / threads, threads>>>(
    device_distances, graph_count, d_distance_sum, d_distance_count
  );
  if (check_cuda(cudaGetLastError(), "CUDA landmark UMAP setup kernels")) return 1;
  float distance_sum = 0.0f;
  unsigned int distance_count = 0u;
  if (check_cuda(cudaMemcpy(&distance_sum, d_distance_sum, sizeof(float), cudaMemcpyDeviceToHost),
                 "cudaMemcpy(landmark UMAP distance sum D2H)") ||
      check_cuda(cudaMemcpy(&distance_count, d_distance_count, sizeof(unsigned int), cudaMemcpyDeviceToHost),
                 "cudaMemcpy(landmark UMAP distance count D2H)")) return 1;
  const float global_mean = global_mean_override > 0.0f ?
    global_mean_override :
    (distance_count > 0u ? distance_sum / distance_count : 1.0f);
  landmark_umap_prepare_kernel<<<query_blocks, threads>>>(
    device_distances, d_weights, d_epochs_per_sample, n_query, k, global_mean
  );
  EmbedParams params{
    n_total,
    k,
    n_epochs,
    negative_sample_rate,
    0,
    seed,
    learning_rate,
    a,
    b,
    1.0f,
    repulsion_strength
  };
  for (int epoch = 0; epoch < n_epochs; ++epoch) {
    if (n_components == 2) {
      landmark_umap_refine_epoch_kernel<2><<<query_blocks, threads>>>(
        d_layout, device_indices, d_weights, d_epochs_per_sample,
        d_landmark_rows, d_query_rows, n_reference, n_query, k,
        index_offset, negative_reference_only, query_seed_offset,
        params, static_cast<unsigned int>(epoch));
    } else {
      landmark_umap_refine_epoch_kernel<3><<<query_blocks, threads>>>(
        d_layout, device_indices, d_weights, d_epochs_per_sample,
        d_landmark_rows, d_query_rows, n_reference, n_query, k,
        index_offset, negative_reference_only, query_seed_offset,
        params, static_cast<unsigned int>(epoch));
    }
  }
  if (check_cuda(cudaGetLastError(), "CUDA landmark UMAP refinement kernels") ||
      check_cuda(cudaMemcpy(out, d_layout, full_layout_items * sizeof(float), cudaMemcpyDeviceToHost),
                 "cudaMemcpy(landmark UMAP layout D2H)")) return 1;
  return 0;
}

extern "C" const char* fastembedr_cuda_embedding_last_error() {
  return embedding_last_error.c_str();
}

extern "C" const char* fastembedr_cuda_workspace_allocator() {
#if CUDART_VERSION >= 11020
  return "cuda_async_default_mempool";
#else
  return "cuda_legacy_workspace";
#endif
}

extern "C" int fastembedr_cuda_last_tsne_vote() {
  return last_tsne_vote;
}

extern "C" int fastembedr_cuda_last_tsne_incoming() {
  return last_tsne_incoming;
}

extern "C" int fastembedr_cuda_last_tsne_graph_capture() {
  return last_tsne_cuda_graph_capture ? 1 : 0;
}

extern "C" int fastembedr_cuda_last_tsne_stage_times(
    double* affinity, double* optimization, double* total) {
  if (affinity == nullptr || optimization == nullptr || total == nullptr ||
      !std::isfinite(last_tsne_total_seconds)) return 1;
  *affinity = last_tsne_affinity_seconds;
  *optimization = last_tsne_optimization_seconds;
  *total = last_tsne_total_seconds;
  return 0;
}

extern "C" int fastembedr_cuda_last_umap_graph_capture() {
  return last_umap_cuda_graph_capture ? 1 : 0;
}

extern "C" void fastembedr_cuda_last_umap_union(
    int* edges, double* bytes) {
  *edges = last_umap_union_edges;
  *bytes = static_cast<double>(last_umap_union_bytes);
}

extern "C" void fastembedr_cuda_last_umap_stage_times(
    double* graph, double* initialization, double* optimization) {
  *graph = last_umap_graph_seconds;
  *initialization = last_umap_init_seconds;
  *optimization = last_umap_optimization_seconds;
}

extern "C" bool fastembedr_cuda_available() {
  int count = 0;
  cudaError_t code = cudaGetDeviceCount(&count);
  if (code != cudaSuccess) {
    set_embedding_error(std::string("cudaGetDeviceCount: ") + cudaGetErrorString(code));
    return false;
  }
  return count > 0;
}

template <typename HostT>
int fastembedr_cuda_pca_fit_impl(const HostT* values,
                                 int n,
                                 int p,
                                 int n_components,
                                 int center,
                                 int scale,
                                 float* scores,
                                 float* components,
                                 float* singular_values,
                                 float* center_values,
                                 float* scale_values,
                                 int requested_method,
                                 unsigned int seed,
                                 int oversample,
                                 int power,
                                 int* selected_method,
                                 CudaPcaBorrow borrow = {}) {
  embedding_last_error.clear();
  if (values == nullptr || scores == nullptr || components == nullptr ||
      singular_values == nullptr || center_values == nullptr ||
      scale_values == nullptr) {
    set_embedding_error("null host pointer in CUDA PCA fit");
    return 1;
  }
  if (n < 2 || p < 2 || n_components < 1 ||
      n_components > std::min(n - 1, p)) {
    set_embedding_error("invalid dimensions in CUDA PCA fit");
    return 1;
  }

  const std::size_t score_items = static_cast<std::size_t>(n) * n_components;
  const bool input_is_double = std::is_same<HostT, double>::value;
  const std::size_t workspace_bytes = align_bytes(
    score_items * sizeof(float)
  ) + cuda_pca_workspace_bytes(
    n, p, n_components, input_is_double
  );
#ifdef FASTEMBEDR_HAS_NCCL
  // Cross-device row and score copies use ordinary device allocations.
  CudaWorkspace workspace(!(borrow.run && TsneTeamSetup::pca_times()));
#else
  CudaWorkspace workspace;
#endif
  try {
    if (check_embedding_memory_available(
          workspace_bytes,
          "CUDA PCA fit allocation preflight"
        )) {
      return 1;
    }
    if (workspace.init(workspace_bytes, "cuda pca fit")) return 1;
    float* d_scores = workspace.alloc<float>(score_items, "cuda pca scores");
    if (d_scores == nullptr) return 1;
    if (cuda_pca_scores_to_device<HostT>(
          values,
          n,
          p,
          n_components,
          d_scores,
          seed,
          &workspace,
          center != 0,
          scale != 0,
          components,
          singular_values,
          center_values,
          scale_values,
          requested_method,
          oversample,
          power,
          selected_method, nullptr, borrow
        )) {
      return 1;
    }
    return check_cuda(
      cudaMemcpy(
        scores,
        d_scores,
        score_items * sizeof(float),
        cudaMemcpyDeviceToHost
      ),
      "cudaMemcpy(cuda pca scores D2H)"
    );
  } catch (const std::exception& e) {
    set_embedding_error(std::string("CUDA PCA fit failed: ") + e.what());
    return 1;
  } catch (...) {
    set_embedding_error("CUDA PCA fit failed with an unknown error.");
    return 1;
  }
}

extern "C" int fastembedr_cuda_pca_fit(const float* values,
                                        int n,
                                        int p,
                                        int n_components,
                                        int center,
                                        int scale,
                                        float* scores,
                                        float* components,
                                        float* singular_values,
                                        float* center_values,
                                        float* scale_values,
                                        int requested_method,
                                        unsigned int seed,
                                        int oversample,
                                        int power,
                                        int* selected_method,
                                        CudaPcaBorrow borrow) {
  return fastembedr_cuda_pca_fit_impl(
    values, n, p, n_components, center, scale, scores, components,
    singular_values, center_values, scale_values, requested_method,
    seed, oversample, power, selected_method, borrow
  );
}

extern "C" int fastembedr_cuda_pca_fit_double(
    const double* values,
    int n,
    int p,
    int n_components,
    int center,
    int scale,
    float* scores,
    float* components,
    float* singular_values,
    float* center_values,
    float* scale_values,
    int requested_method,
    unsigned int seed,
    int oversample,
    int power,
    int* selected_method) {
  return fastembedr_cuda_pca_fit_impl(
    values, n, p, n_components, center, scale, scores, components,
    singular_values, center_values, scale_values, requested_method,
    seed, oversample, power, selected_method
  );
}

extern "C" int fastembedr_cuda_standardize_matrix(const double* values,
                                                  int n,
                                                  int p,
                                                  double* out,
                                                  double* center,
                                                  double* scale) {
  embedding_last_error.clear();
  if (values == nullptr || out == nullptr || center == nullptr || scale == nullptr) {
    set_embedding_error("null host pointer");
    return 1;
  }
  if (n < 2 || p < 1) {
    set_embedding_error("invalid standardization dimensions");
    return 1;
  }
  const std::size_t data_items = static_cast<std::size_t>(n) * p;
  if (data_items > static_cast<std::size_t>(2147483647)) {
    set_embedding_error("CUDA standardization input is too large for one kernel launch");
    return 1;
  }
  const std::size_t data_bytes = data_items * sizeof(double);
  const std::size_t stat_bytes = static_cast<std::size_t>(p) * 2u * sizeof(double);

  double* d_values = nullptr;
  double* d_stats = nullptr;
  auto cleanup = [&]() {
    if (d_values != nullptr) cudaFree(d_values);
    if (d_stats != nullptr) cudaFree(d_stats);
  };

  if (check_embedding_memory_available(data_bytes + stat_bytes, "CUDA standardization allocation preflight")) return 1;
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_values), data_bytes), "cudaMalloc(standardize values)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_stats), stat_bytes), "cudaMalloc(standardize stats)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_values, values, data_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(standardize values H2D)")) {
    cleanup();
    return 1;
  }

  const int threads = 256;
  standardize_stats_kernel<<<p, threads, 2u * threads * sizeof(double)>>>(
    d_values, d_stats, n, p
  );
  if (check_cuda(cudaGetLastError(), "standardize_stats_kernel launch")) {
    cleanup();
    return 1;
  }
  const int blocks = (static_cast<int>(data_items) + threads - 1) / threads;
  standardize_apply_kernel<<<blocks, threads>>>(d_values, d_stats, n, p);
  if (check_cuda(cudaGetLastError(), "standardize_apply_kernel launch")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(standardization)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(out, d_values, data_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(standardized values D2H)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(center, d_stats, static_cast<std::size_t>(p) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy(standardize centers D2H)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(scale, d_stats + p, static_cast<std::size_t>(p) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy(standardize scales D2H)")) {
    cleanup();
    return 1;
  }

  cleanup();
  return 0;
}

struct MassiveProjectionCuda {
  int device = -1;
  int n_reference = 0;
  int n_components = 0;
  int k = 0;
  int capacity = 0;
  double* reference = nullptr;
  int* indices = nullptr;
  double* distances = nullptr;
  double* output = nullptr;

  ~MassiveProjectionCuda() {
    if (device < 0) return;
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess) return;
    if (previous != device && cudaSetDevice(device) != cudaSuccess) return;
    cudaFree(reference);
    cudaFree(indices);
    cudaFree(distances);
    cudaFree(output);
    if (previous != device) cudaSetDevice(previous);
  }
};

extern "C" void* fastembedr_cuda_massive_project_create(
    const double* layout, int n_reference, int n_components,
    int k, int capacity) {
  embedding_last_error.clear();
  if (!layout || n_reference < 1 || n_components < 1 ||
      k < 1 || k > kCudaProjectionMaxK || capacity < 1) {
    set_embedding_error("Invalid persistent CUDA projection inputs.");
    return nullptr;
  }
  const auto largest = std::numeric_limits<std::size_t>::max();
  if (static_cast<std::size_t>(n_reference) >
      largest / n_components / sizeof(double) ||
      static_cast<std::size_t>(capacity) >
      largest / k / (sizeof(int) + sizeof(double)) ||
      static_cast<std::size_t>(capacity) >
      largest / n_components / sizeof(double)) {
    set_embedding_error("Persistent CUDA projection size overflow.");
    return nullptr;
  }
  const auto ref_bytes = static_cast<std::size_t>(n_reference) *
      n_components * sizeof(double);
  const auto items = static_cast<std::size_t>(capacity) * k;
  const auto index_bytes = items * sizeof(int);
  const auto distance_bytes = items * sizeof(double);
  const auto output_bytes = static_cast<std::size_t>(capacity) *
      n_components * sizeof(double);
  if (index_bytes > largest - ref_bytes ||
      distance_bytes > largest - ref_bytes - index_bytes ||
      output_bytes > largest - ref_bytes - index_bytes -
      distance_bytes) {
    set_embedding_error("Persistent CUDA projection size overflow.");
    return nullptr;
  }
  const auto required = ref_bytes + index_bytes +
      distance_bytes + output_bytes;
  if (check_embedding_memory_available(required,
      "Persistent CUDA projection preflight")) return nullptr;
  auto state = std::make_unique<MassiveProjectionCuda>();
  state->n_reference = n_reference;
  state->n_components = n_components;
  state->k = k;
  state->capacity = capacity;
  if (check_cuda(cudaGetDevice(&state->device),
      "cudaGetDevice(persistent projection)")) return nullptr;
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&state->reference),
      ref_bytes), "cudaMalloc(persistent reference)")) return nullptr;
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&state->indices),
      index_bytes), "cudaMalloc(persistent indices)")) return nullptr;
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&state->distances),
      distance_bytes), "cudaMalloc(persistent distances)")) return nullptr;
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&state->output),
      output_bytes), "cudaMalloc(persistent output)")) return nullptr;
  if (check_cuda(cudaMemcpy(state->reference, layout, ref_bytes,
      cudaMemcpyHostToDevice), "cudaMemcpy(persistent reference)")) {
    return nullptr;
  }
  return state.release();
}

extern "C" int fastembedr_cuda_massive_project_run(
    void* pointer, const int* indices, const double* distances,
    int rows, double* output) {
  auto* state = static_cast<MassiveProjectionCuda*>(pointer);
  if (!state || !indices || !distances || !output ||
      rows < 1 || rows > state->capacity) {
    set_embedding_error("Invalid persistent CUDA projection batch.");
    return 1;
  }
  int device = -1;
  if (check_cuda(cudaGetDevice(&device),
      "cudaGetDevice(projection batch)")) return 1;
  if (device != state->device) {
    set_embedding_error("Persistent projection CUDA device changed.");
    return 1;
  }
  const auto items = static_cast<std::size_t>(rows) * state->k;
  const auto index_bytes = items * sizeof(int);
  const auto distance_bytes = items * sizeof(double);
  const auto output_bytes = static_cast<std::size_t>(rows) *
      state->n_components * sizeof(double);
  if (check_cuda(cudaMemcpy(state->indices, indices, index_bytes,
      cudaMemcpyHostToDevice), "cudaMemcpy(projection indices)")) return 1;
  if (check_cuda(cudaMemcpy(state->distances, distances, distance_bytes,
      cudaMemcpyHostToDevice), "cudaMemcpy(projection distances)")) {
    return 1;
  }
  const int blocks = 1 + (rows - 1) / 256;
  membership_project_kernel<<<blocks, 256>>>(
      state->reference, state->indices, state->distances,
      state->output, state->n_reference, rows, state->k,
      state->n_components, 1);
  if (check_cuda(cudaGetLastError(),
      "membership_project_kernel(persistent)")) return 1;
  if (check_cuda(cudaMemcpy(output, state->output, output_bytes,
      cudaMemcpyDeviceToHost), "cudaMemcpy(projection output)")) return 1;
  return 0;
}

extern "C" void fastembedr_cuda_massive_project_destroy(void* state) {
  delete static_cast<MassiveProjectionCuda*>(state);
}

extern "C" int fastembedr_cuda_project_embedding(const double* reference_layout,
                                                 const int* projection_indices,
                                                 const double* projection_distances,
                                                 int n_reference,
                                                 int n_query,
                                                 int k,
                                                 int n_components,
                                                 double* out) {
  embedding_last_error.clear();
  if (reference_layout == nullptr || projection_indices == nullptr ||
      projection_distances == nullptr || out == nullptr) {
    set_embedding_error("null host pointer");
    return 1;
  }
  if (n_reference < 1 || n_query < 1 || k < 1 || k > kCudaProjectionMaxK || n_components < 1) {
    set_embedding_error("invalid CUDA projection dimensions");
    return 1;
  }

  const std::size_t ref_items = static_cast<std::size_t>(n_reference) * n_components;
  const std::size_t proj_items = static_cast<std::size_t>(n_query) * k;
  const std::size_t out_items = static_cast<std::size_t>(n_query) * n_components;
  double* d_reference = nullptr;
  int* d_indices = nullptr;
  double* d_distances = nullptr;
  double* d_out = nullptr;
  auto cleanup = [&]() {
    if (d_reference != nullptr) cudaFree(d_reference);
    if (d_indices != nullptr) cudaFree(d_indices);
    if (d_distances != nullptr) cudaFree(d_distances);
    if (d_out != nullptr) cudaFree(d_out);
  };

  const std::size_t required_bytes =
    ref_items * sizeof(double) +
    proj_items * (sizeof(int) + sizeof(double)) +
    out_items * sizeof(double);
  if (check_embedding_memory_available(required_bytes, "CUDA projection allocation preflight")) return 1;
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_reference), ref_items * sizeof(double)), "cudaMalloc(projection reference)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_indices), proj_items * sizeof(int)), "cudaMalloc(projection indices)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_distances), proj_items * sizeof(double)), "cudaMalloc(projection distances)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_out), out_items * sizeof(double)), "cudaMalloc(projection output)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_reference, reference_layout, ref_items * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy(projection reference H2D)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_indices, projection_indices, proj_items * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy(projection indices H2D)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_distances, projection_distances, proj_items * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy(projection distances H2D)")) {
    cleanup();
    return 1;
  }

  const int threads = 256;
  const int blocks = (n_query + threads - 1) / threads;
  membership_project_kernel<<<blocks, threads>>>(
    d_reference, d_indices, d_distances, d_out,
    n_reference, n_query, k, n_components, 1
  );
  if (check_cuda(cudaGetLastError(), "membership_project_kernel(project) launch")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(projection)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(out, d_out, out_items * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy(projection output D2H)")) {
    cleanup();
    return 1;
  }

  cleanup();
  return 0;
}

extern "C" int fastembedr_cuda_interpolate_landmark_layout(const double* landmark_layout,
                                                           const int* landmark_indices,
                                                           const int* projection_indices,
                                                           const double* projection_distances,
                                                           int n_landmarks,
                                                           int n,
                                                           int k,
                                                           int n_components,
                                                           double* out) {
  embedding_last_error.clear();
  if (landmark_layout == nullptr || landmark_indices == nullptr ||
      projection_indices == nullptr || projection_distances == nullptr || out == nullptr) {
    set_embedding_error("null host pointer");
    return 1;
  }
  if (n_landmarks < 1 || n < 1 || k < 1 || k > kCudaProjectionMaxK || n_components < 1) {
    set_embedding_error("invalid CUDA landmark interpolation dimensions");
    return 1;
  }

  const std::size_t landmark_items = static_cast<std::size_t>(n_landmarks) * n_components;
  const std::size_t proj_items = static_cast<std::size_t>(n) * k;
  const std::size_t out_items = static_cast<std::size_t>(n) * n_components;
  double* d_landmark_layout = nullptr;
  int* d_landmark_indices = nullptr;
  int* d_projection_indices = nullptr;
  double* d_projection_distances = nullptr;
  double* d_out = nullptr;
  auto cleanup = [&]() {
    if (d_landmark_layout != nullptr) cudaFree(d_landmark_layout);
    if (d_landmark_indices != nullptr) cudaFree(d_landmark_indices);
    if (d_projection_indices != nullptr) cudaFree(d_projection_indices);
    if (d_projection_distances != nullptr) cudaFree(d_projection_distances);
    if (d_out != nullptr) cudaFree(d_out);
  };

  const std::size_t required_bytes =
    landmark_items * sizeof(double) +
    static_cast<std::size_t>(n_landmarks) * sizeof(int) +
    proj_items * (sizeof(int) + sizeof(double)) +
    out_items * sizeof(double);
  if (check_embedding_memory_available(required_bytes, "CUDA landmark interpolation allocation preflight")) return 1;
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_landmark_layout), landmark_items * sizeof(double)), "cudaMalloc(landmark layout)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_landmark_indices), static_cast<std::size_t>(n_landmarks) * sizeof(int)), "cudaMalloc(landmark indices)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_projection_indices), proj_items * sizeof(int)), "cudaMalloc(landmark projection indices)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_projection_distances), proj_items * sizeof(double)), "cudaMalloc(landmark projection distances)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_out), out_items * sizeof(double)), "cudaMalloc(landmark output)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_landmark_layout, landmark_layout, landmark_items * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy(landmark layout H2D)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_landmark_indices, landmark_indices, static_cast<std::size_t>(n_landmarks) * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy(landmark indices H2D)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_projection_indices, projection_indices, proj_items * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy(landmark projection indices H2D)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_projection_distances, projection_distances, proj_items * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy(landmark projection distances H2D)")) {
    cleanup();
    return 1;
  }

  const int threads = 256;
  const int blocks = (n + threads - 1) / threads;
  membership_project_kernel<<<blocks, threads>>>(
    d_landmark_layout, d_projection_indices, d_projection_distances, d_out,
    n_landmarks, n, k, n_components, 0
  );
  if (check_cuda(cudaGetLastError(), "membership_project_kernel(landmark) launch")) {
    cleanup();
    return 1;
  }
  const int overwrite_blocks = (n_landmarks * n_components + threads - 1) / threads;
  overwrite_landmark_rows_kernel<<<overwrite_blocks, threads>>>(
    d_out, d_landmark_layout, d_landmark_indices, n_landmarks, n, n_components
  );
  if (check_cuda(cudaGetLastError(), "overwrite_landmark_rows_kernel launch")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(landmark interpolation)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(out, d_out, out_items * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy(landmark output D2H)")) {
    cleanup();
    return 1;
  }

  cleanup();
  return 0;
}

extern "C" int fastembedr_cuda_knn_structure_score(const double* layout,
                                                   const int* indices,
                                                   const int* keep,
                                                   const int* labels,
                                                   int n,
                                                   int index_rows,
                                                   int high_rank_limit,
                                                   int preserve_k,
                                                   int keep_n,
                                                   int compact_indices,
                                                   int n_label_levels,
                                                   double* totals) {
  embedding_last_error.clear();
  if (layout == nullptr || indices == nullptr || keep == nullptr || totals == nullptr) {
    set_embedding_error("null host pointer");
    return 1;
  }
  if (n < 2 || index_rows < 1 || high_rank_limit < 1 || preserve_k < 1 ||
      preserve_k > high_rank_limit || preserve_k > kCudaScoreMaxK || keep_n < 1) {
    set_embedding_error("invalid CUDA structure-score dimensions");
    return 1;
  }
  if (n_label_levels > 0 && labels == nullptr) {
    set_embedding_error("labels pointer is null");
    return 1;
  }

  const std::size_t layout_items = static_cast<std::size_t>(n) * 2u;
  const std::size_t index_items = static_cast<std::size_t>(index_rows) * high_rank_limit;
  const std::size_t row_items = static_cast<std::size_t>(keep_n) * kCudaScoreWidth;
  double* d_layout = nullptr;
  int* d_indices = nullptr;
  int* d_keep = nullptr;
  int* d_labels = nullptr;
  double* d_rows = nullptr;
  double* d_totals = nullptr;
  auto cleanup = [&]() {
    if (d_layout != nullptr) cudaFree(d_layout);
    if (d_indices != nullptr) cudaFree(d_indices);
    if (d_keep != nullptr) cudaFree(d_keep);
    if (d_labels != nullptr) cudaFree(d_labels);
    if (d_rows != nullptr) cudaFree(d_rows);
    if (d_totals != nullptr) cudaFree(d_totals);
  };

  const std::size_t required_bytes =
    layout_items * sizeof(double) +
    index_items * sizeof(int) +
    static_cast<std::size_t>(keep_n) * sizeof(int) +
    (n_label_levels > 0 ? static_cast<std::size_t>(n) * sizeof(int) : 0u) +
    row_items * sizeof(double) +
    kCudaScoreWidth * sizeof(double);
  if (check_embedding_memory_available(required_bytes, "CUDA structure-score allocation preflight")) return 1;
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_layout), layout_items * sizeof(double)), "cudaMalloc(score layout)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_indices), index_items * sizeof(int)), "cudaMalloc(score indices)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_keep), static_cast<std::size_t>(keep_n) * sizeof(int)), "cudaMalloc(score keep)")) {
    cleanup();
    return 1;
  }
  if (n_label_levels > 0) {
    if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_labels), static_cast<std::size_t>(n) * sizeof(int)), "cudaMalloc(score labels)")) {
      cleanup();
      return 1;
    }
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_rows), row_items * sizeof(double)), "cudaMalloc(score rows)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_totals), kCudaScoreWidth * sizeof(double)), "cudaMalloc(score totals)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_layout, layout, layout_items * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy(score layout H2D)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_indices, indices, index_items * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy(score indices H2D)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_keep, keep, static_cast<std::size_t>(keep_n) * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy(score keep H2D)")) {
    cleanup();
    return 1;
  }
  if (n_label_levels > 0 && check_cuda(cudaMemcpy(d_labels, labels, static_cast<std::size_t>(n) * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy(score labels H2D)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemset(d_rows, 0, row_items * sizeof(double)), "cudaMemset(score rows)")) {
    cleanup();
    return 1;
  }

  const int threads = 128;
  const int blocks = (keep_n + threads - 1) / threads;
  structure_score_rows_kernel<<<blocks, threads>>>(
    d_layout, d_indices, d_keep, d_labels, d_rows,
    n, index_rows, high_rank_limit, preserve_k, keep_n,
    compact_indices, n_label_levels
  );
  if (check_cuda(cudaGetLastError(), "structure_score_rows_kernel launch")) {
    cleanup();
    return 1;
  }
  reduce_width_kernel<<<1, 256, static_cast<std::size_t>(kCudaScoreWidth) * 256u * sizeof(double)>>>(
    d_rows, d_totals, keep_n, kCudaScoreWidth
  );
  if (check_cuda(cudaGetLastError(), "reduce_width_kernel(score) launch")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(structure score)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(totals, d_totals, kCudaScoreWidth * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy(score totals D2H)")) {
    cleanup();
    return 1;
  }

  cleanup();
  return 0;
}

extern "C" int fastembedr_cuda_silhouette_score(const double* layout,
                                                const int* labels,
                                                const int* counts,
                                                int n,
                                                int n_label_levels,
                                                double* score) {
  embedding_last_error.clear();
  if (layout == nullptr || labels == nullptr || counts == nullptr || score == nullptr) {
    set_embedding_error("null host pointer");
    return 1;
  }
  if (n < 2 || n_label_levels < 2 || n_label_levels > kCudaSilhouetteMaxLabels) {
    set_embedding_error("invalid CUDA silhouette dimensions");
    return 1;
  }

  const std::size_t layout_items = static_cast<std::size_t>(n) * 2u;
  const std::size_t row_items = static_cast<std::size_t>(n) * 2u;
  double* d_layout = nullptr;
  int* d_labels = nullptr;
  int* d_counts = nullptr;
  double* d_rows = nullptr;
  double* d_totals = nullptr;
  auto cleanup = [&]() {
    if (d_layout != nullptr) cudaFree(d_layout);
    if (d_labels != nullptr) cudaFree(d_labels);
    if (d_counts != nullptr) cudaFree(d_counts);
    if (d_rows != nullptr) cudaFree(d_rows);
    if (d_totals != nullptr) cudaFree(d_totals);
  };

  const std::size_t required_bytes =
    layout_items * sizeof(double) +
    static_cast<std::size_t>(n) * sizeof(int) +
    static_cast<std::size_t>(n_label_levels + 1) * sizeof(int) +
    row_items * sizeof(double) +
    2u * sizeof(double);
  if (check_embedding_memory_available(required_bytes, "CUDA silhouette allocation preflight")) return 1;
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_layout), layout_items * sizeof(double)), "cudaMalloc(silhouette layout)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_labels), static_cast<std::size_t>(n) * sizeof(int)), "cudaMalloc(silhouette labels)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_counts), static_cast<std::size_t>(n_label_levels + 1) * sizeof(int)), "cudaMalloc(silhouette counts)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_rows), row_items * sizeof(double)), "cudaMalloc(silhouette rows)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_totals), 2u * sizeof(double)), "cudaMalloc(silhouette totals)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_layout, layout, layout_items * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy(silhouette layout H2D)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_labels, labels, static_cast<std::size_t>(n) * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy(silhouette labels H2D)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_counts, counts, static_cast<std::size_t>(n_label_levels + 1) * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy(silhouette counts H2D)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemset(d_rows, 0, row_items * sizeof(double)), "cudaMemset(silhouette rows)")) {
    cleanup();
    return 1;
  }

  const int threads = 128;
  const int blocks = (n + threads - 1) / threads;
  silhouette_rows_kernel<<<blocks, threads>>>(
    d_layout, d_labels, d_counts, d_rows, n, n_label_levels
  );
  if (check_cuda(cudaGetLastError(), "silhouette_rows_kernel launch")) {
    cleanup();
    return 1;
  }
  reduce_width_kernel<<<1, 256, 2u * 256u * sizeof(double)>>>(d_rows, d_totals, n, 2);
  if (check_cuda(cudaGetLastError(), "reduce_width_kernel(silhouette) launch")) {
    cleanup();
    return 1;
  }
  double totals[2] = {0.0, 0.0};
  if (check_cuda(cudaMemcpy(totals, d_totals, 2u * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy(silhouette totals D2H)")) {
    cleanup();
    return 1;
  }
  score[0] = totals[1] > 0.0 ? totals[0] / totals[1] : NAN;

  cleanup();
  return 0;
}

static bool valid_umap_layout(const float* layout, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(layout[i])) {
      set_embedding_error("CUDA UMAP produced nonfinite coordinates");
      return false;
    }
  }
  return true;
}

#include "embedding_cuda_umap_3d.cuh"

template <typename DistanceT>
int fastembedr_cuda_spectral_init_from_knn_impl(const int* indices,
                                                      const DistanceT* distances,
                                                      int n,
                                                       int k,
                                                       int graph_width,
                                                       int n_components,
                                                       int spectral_n_iter,
                                                       unsigned int seed,
                                                       int index_offset,
                                                       float* out) {
  embedding_last_error.clear();
  if (indices == nullptr || distances == nullptr || out == nullptr) {
    set_embedding_error("null host pointer");
    return 1;
  }
  if (n < 2 || k < 1 || k > 256 || graph_width < k ||
      graph_width > 256 || spectral_n_iter < 1 ||
      (n_components != 2 && n_components != 3)) {
    set_embedding_error("invalid spectral initialization dimensions or parameters");
    return 1;
  }

  const int width = graph_width;
  const std::size_t input_items = static_cast<std::size_t>(n) * k;
  const std::size_t graph_items = static_cast<std::size_t>(n) * width;
  const std::size_t embed_bytes = static_cast<std::size_t>(n) *
    n_components * sizeof(float);
  const int threads = 256;
  const int blocks = (n + threads - 1) / threads;
  const int stat_blocks = std::max(1, std::min(1024, blocks));
  const std::size_t required_bytes =
    input_items * (sizeof(int) + sizeof(DistanceT)) +
    (graph_items + input_items) * (sizeof(int) + sizeof(float)) +
    static_cast<std::size_t>(n) * sizeof(int) +
    2u * embed_bytes +
    static_cast<std::size_t>(stat_blocks) * 5u * sizeof(double) +
    (n_components == 3 ? 9u : 5u) * sizeof(double);

  int* d_indices = nullptr;
  DistanceT* d_distances = nullptr;
  int* d_neighbors = nullptr;
  float* d_weights = nullptr;
  int* d_counts = nullptr;
  float* d_current = nullptr;
  float* d_next = nullptr;
  float* d_delta = nullptr;
  double* d_partial = nullptr;
  double* d_stats = nullptr;

  auto cleanup = [&]() {
    if (d_indices != nullptr) cudaFree(d_indices);
    if (d_distances != nullptr) cudaFree(d_distances);
    if (d_neighbors != nullptr) cudaFree(d_neighbors);
    if (d_weights != nullptr) cudaFree(d_weights);
    if (d_counts != nullptr) cudaFree(d_counts);
    if (d_current != nullptr) cudaFree(d_current);
    if (d_next != nullptr) cudaFree(d_next);
    if (d_delta != nullptr) cudaFree(d_delta);
    if (d_partial != nullptr) cudaFree(d_partial);
    if (d_stats != nullptr) cudaFree(d_stats);
  };

  if (check_embedding_memory_available(required_bytes, "CUDA spectral initialization allocation preflight")) return 1;
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_indices), input_items * sizeof(int)), "cudaMalloc(spectral indices)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_distances), input_items * sizeof(DistanceT)), "cudaMalloc(spectral distances)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_neighbors), graph_items * sizeof(int)), "cudaMalloc(spectral neighbors)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_weights), graph_items * sizeof(float)), "cudaMalloc(spectral weights)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_counts), static_cast<std::size_t>(n) * sizeof(int)), "cudaMalloc(spectral row counts)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_current), embed_bytes), "cudaMalloc(spectral current)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_next), embed_bytes), "cudaMalloc(spectral next)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_partial), static_cast<std::size_t>(stat_blocks) * 5u * sizeof(double)), "cudaMalloc(spectral partial)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_stats),
                            (n_components == 3 ? 9u : 5u) * sizeof(double)),
                 "cudaMalloc(spectral stats)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_indices, indices, input_items * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy(spectral indices H2D)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_distances, distances, input_items * sizeof(DistanceT), cudaMemcpyHostToDevice), "cudaMemcpy(spectral distances H2D)")) {
    cleanup();
    return 1;
  }

  if (prepare_device_knn_graph(
        d_indices, d_distances, d_neighbors, d_weights, d_counts,
        n, k, width, index_offset, 0)) {
    cleanup();
    return 1;
  }

  std::vector<int> row_counts(static_cast<std::size_t>(n));
  if (check_cuda(cudaMemcpy(row_counts.data(), d_counts,
                            static_cast<std::size_t>(n) * sizeof(int),
                            cudaMemcpyDeviceToHost),
                 "cudaMemcpy(spectral row counts D2H)")) {
    cleanup();
    return 1;
  }
  for (int row = 0; row < n; ++row) {
    if (row_counts[static_cast<std::size_t>(row)] > width) {
      set_embedding_error("CUDA spectral graph row exceeded reserved width");
      cleanup();
      return 1;
    }
  }
  sort_umap_union_rows_kernel<<<blocks, threads>>>(
    d_neighbors, d_weights, d_counts, n, width);
  if (check_cuda(cudaGetLastError(),
                 "sort_umap_union_rows_kernel launch")) {
    cleanup();
    return 1;
  }

  if (n_components == 3) {
    umap_random_init_3d<<<blocks, threads>>>(d_current, n, seed);
  } else {
    random_init_kernel<<<blocks, threads>>>(d_current, n, seed);
  }
  if (check_cuda(cudaGetLastError(), "random_init_kernel launch")) {
    cleanup();
    return 1;
  }
  const auto normalize_init = [&](float* values) {
    return n_components == 3 ?
      normalize_device_init_3d(values, d_stats, n, blocks, threads) :
      normalize_device_init(
        values, d_partial, d_stats, n, stat_blocks, threads);
  };
  if (normalize_init(d_current)) {
    cleanup();
    return 1;
  }

  for (int iter = 0; iter < spectral_n_iter; ++iter) {
    if (n_components == 3) {
      umap_diffuse_init_3d<<<blocks, threads>>>(
        d_neighbors, d_weights, d_current, d_next, n, width);
    } else {
      diffuse_init_kernel<<<blocks, threads>>>(
        d_neighbors, d_weights, d_current, d_next, n, width);
    }
    if (check_cuda(cudaGetLastError(), "diffuse_init_kernel launch")) {
      cleanup();
      return 1;
    }
    if (normalize_init(d_next)) {
      cleanup();
      return 1;
    }
    std::swap(d_current, d_next);
  }

  if (check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(spectral init)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(out, d_current, embed_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(spectral init D2H)")) {
    cleanup();
    return 1;
  }

  cleanup();
  return 0;
}

extern "C" int fastembedr_cuda_spectral_init_from_knn(const int* indices,
                                                      const double* distances,
                                                      int n,
                                                      int k,
                                                      int graph_width,
                                                      int n_components,
                                                      int spectral_n_iter,
                                                      unsigned int seed,
                                                      int index_offset,
                                                      float* out) {
  return fastembedr_cuda_spectral_init_from_knn_impl<double>(
    indices, distances, n, k, graph_width, n_components,
    spectral_n_iter, seed,
    index_offset, out
  );
}

template <typename DistanceT>
int fastembedr_cuda_umap_from_device_knn_spectral_impl(const int* d_indices_src,
                                                       const DistanceT* d_distances_src,
                                                       int n,
                                                       int k,
                                                       int n_components,
                                                       int n_epochs,
                                                       int negative_sample_rate,
                                                       float learning_rate,
                                                       float a,
                                                       float b,
                                                       float repulsion_strength,
                                                       int spectral_n_iter,
                                                       unsigned int seed,
                                                       int index_offset,
                                                       int optimizer_mode,
                                                       bool binary_graph,
                                                       float* out) {
  embedding_last_error.clear();
  last_umap_cuda_graph_capture = false;
  const auto graph_started = std::chrono::steady_clock::now();
  if (d_indices_src == nullptr || d_distances_src == nullptr || out == nullptr) {
    set_embedding_error("null device pointer");
    return 1;
  }
  if (n < 2 || k < 1 || k > 256 || n_epochs < 1 ||
      (n_components != 2 && n_components != 3) ||
      (n_components == 3 && optimizer_mode != 0) ||
      negative_sample_rate < 0 || optimizer_mode < 0 || optimizer_mode > 1 ||
      learning_rate <= 0.0f || spectral_n_iter < 1) {
    set_embedding_error("invalid fused CUDA UMAP dimensions or parameters");
    return 1;
  }
  if (!std::isfinite(learning_rate) || !std::isfinite(repulsion_strength)) {
    set_embedding_error("CUDA UMAP parameters risk nonfinite coordinates");
    return 1;
  }

  last_umap_union_bytes = 0;
  last_umap_union_edges = 0;
  if (static_cast<std::size_t>(n) * k > INT_MAX / 2u) {
    set_embedding_error("CUDA UMAP requires the wide graph route");
    return 1;
  }
  const int objective = 0;
  const int width = std::min(256, std::max(k, 2 * k));
  const bool row_optimizer = optimizer_mode == 0;
  const std::size_t graph_items = static_cast<std::size_t>(n) * width;
  const std::size_t cub_select_temp_bytes = row_optimizer ? 0u :
    cub_select_flagged_temp_bytes(static_cast<int>(graph_items));
  const std::size_t embed_bytes = static_cast<std::size_t>(n) *
    n_components * sizeof(float);
  const int threads = 256;
  const int blocks = (n + threads - 1) / threads;
  const int stat_blocks = std::max(1, std::min(1024, blocks));
  const std::size_t coo_bytes = row_optimizer ? 0u :
    graph_items * (3u * sizeof(int) + 2u * sizeof(float) +
      sizeof(unsigned char)) + sizeof(int) + cub_select_temp_bytes;
  const std::size_t required_bytes =
    (row_optimizer ? 0u : (graph_items + static_cast<std::size_t>(n) * k) *
      (sizeof(int) + sizeof(float))) + coo_bytes +
    (optimizer_mode == 1 ? 3u : 2u) * embed_bytes +
    (static_cast<std::size_t>(n) + 1u) * sizeof(int) +
    static_cast<std::size_t>(stat_blocks) * 5u * sizeof(double) +
    (n_components == 3 ? 9u : 5u) * sizeof(double) +
    32u * 256u;

  int* d_neighbors = nullptr;
  float* d_weights = nullptr;
  int* d_counts = nullptr;
  unsigned char* d_valid_flags = nullptr;
  int* d_selected_ids = nullptr;
  int* d_selected_count = nullptr;
  int* d_coo_heads = nullptr;
  int* d_coo_tails = nullptr;
  float* d_coo_weights = nullptr;
  float* d_coo_epochs_per_sample = nullptr;
  float* d_current = nullptr;
  float* d_next = nullptr;
  float* d_delta = nullptr;
  double* d_partial = nullptr;
  double* d_stats = nullptr;

  CudaWorkspace workspace, compact_graph;
  auto cleanup = [&]() {};

  if (check_embedding_memory_available(required_bytes, "CUDA fused UMAP allocation preflight")) return 1;
  if (workspace.init(required_bytes, "fused umap")) {
    cleanup();
    return 1;
  }
  d_counts = workspace.alloc<int>(
    static_cast<std::size_t>(n) + 1u, "fused umap row directory");
  if (!row_optimizer) {
    d_neighbors = workspace.alloc<int>(graph_items, "fused umap neighbors");
    d_weights = workspace.alloc<float>(graph_items, "fused umap weights");
    d_valid_flags = workspace.alloc<unsigned char>(
      graph_items, "fused umap valid flags"
    );
    d_selected_ids = workspace.alloc<int>(
      graph_items, "fused umap selected ids"
    );
    d_selected_count = workspace.alloc<int>(
      1u, "fused umap selected count"
    );
    d_coo_heads = workspace.alloc<int>(graph_items, "fused umap coo heads");
    d_coo_tails = workspace.alloc<int>(graph_items, "fused umap coo tails");
    d_coo_weights = workspace.alloc<float>(
      graph_items, "fused umap coo weights"
    );
    d_coo_epochs_per_sample = workspace.alloc<float>(
      graph_items, "fused umap coo epochs_per_sample"
    );
  }
  d_current = workspace.alloc<float>(
    static_cast<std::size_t>(n) * n_components, "fused umap current"
  );
  d_next = workspace.alloc<float>(
    static_cast<std::size_t>(n) * n_components, "fused umap next"
  );
  d_delta = optimizer_mode == 1 ?
    workspace.alloc<float>(
      static_cast<std::size_t>(n) * n_components, "fused umap delta"
    ) :
    nullptr;
  d_partial = workspace.alloc<double>(static_cast<std::size_t>(stat_blocks) * 5u, "fused umap partial");
  d_stats = workspace.alloc<double>(
    n_components == 3 ? 9u : 5u, "fused umap stats"
  );
  const bool missing_coo = !row_optimizer &&
    (d_valid_flags == nullptr || d_selected_ids == nullptr ||
     d_selected_count == nullptr || d_coo_heads == nullptr ||
     d_coo_tails == nullptr || d_coo_weights == nullptr ||
     d_coo_epochs_per_sample == nullptr);
  if ((!row_optimizer && (!d_neighbors || !d_weights)) || !d_counts ||
      missing_coo || d_current == nullptr ||
      d_next == nullptr || (optimizer_mode == 1 && d_delta == nullptr) ||
      d_partial == nullptr || d_stats == nullptr) {
    cleanup();
    return 1;
  }

  const int* offsets = row_optimizer ? d_counts : nullptr;
  if (row_optimizer) {
    if (prepare_fused_umap_rows(d_indices_src, d_distances_src, n, k,
          index_offset, binary_graph, compact_graph, d_counts,
          d_neighbors, d_weights)) return 1;
  } else if (prepare_device_knn_graph(
        d_indices_src, d_distances_src, d_neighbors, d_weights, d_counts,
        n, k, width, index_offset, objective, &workspace)) {
    cleanup();
    return 1;
  }
  if (binary_graph && !row_optimizer) {
    const int total_blocks = (static_cast<int>(graph_items) + threads - 1) / threads;
    binary_graph_weights_kernel<<<total_blocks, threads>>>(d_neighbors, d_weights, n, width);
    if (check_cuda(cudaGetLastError(), "binary_graph_weights_kernel(fused umap) launch")) {
      cleanup();
      return 1;
    }
  }

  if (check_cuda(cudaDeviceSynchronize(),
        "cudaDeviceSynchronize(fused UMAP graph)")) return 1;
  const auto graph_finished = std::chrono::steady_clock::now();

  if (n_components == 3) {
    umap_random_init_3d<<<blocks, threads>>>(d_current, n, seed);
  } else {
    random_init_kernel<<<blocks, threads>>>(d_current, n, seed);
  }
  if (check_cuda(cudaGetLastError(), "random_init_kernel(fused umap) launch")) {
    cleanup();
    return 1;
  }
  const auto normalize_init = [&](float* values) {
    return n_components == 3 ?
      normalize_device_init_3d(values, d_stats, n, blocks, threads) :
      normalize_device_init(
        values, d_partial, d_stats, n, stat_blocks, threads
      );
  };
  if (normalize_init(d_current)) {
    cleanup();
    return 1;
  }
  for (int iter = 0; iter < spectral_n_iter; ++iter) {
    if (n_components == 3) {
      umap_diffuse_init_3d<<<blocks, threads>>>(
        d_neighbors, d_weights, d_current, d_next, n, width, offsets
      );
    } else {
      diffuse_init_kernel<<<blocks, threads>>>(
        d_neighbors, d_weights, d_current, d_next, n, width, offsets
      );
    }
    if (check_cuda(cudaGetLastError(), "diffuse_init_kernel(fused umap) launch")) {
      cleanup();
      return 1;
    }
    if (normalize_init(d_next)) {
      cleanup();
      return 1;
    }
    std::swap(d_current, d_next);
  }

  int edge_items = 0;
  const float graph_max_weight = 1.0f;
  const EmbedParams params{
    n, width, n_epochs, negative_sample_rate, objective, seed, learning_rate, a, b, graph_max_weight, repulsion_strength
  };
  int edge_blocks = 0;
  if (!row_optimizer) {
    const int graph_blocks =
      (static_cast<int>(graph_items) + threads - 1) / threads;
    mark_valid_graph_entries_rank_major_kernel<<<graph_blocks, threads>>>(
      d_neighbors, d_weights, d_valid_flags, n, width
    );
    if (check_cuda(
          cudaGetLastError(),
          "mark_valid_graph_entries_rank_major_kernel(fused umap) launch"
        )) {
      cleanup();
      return 1;
    }
    if (cub_select_valid_ids_rank_major(
          d_valid_flags, d_selected_ids, d_selected_count,
          static_cast<int>(graph_items), workspace, cub_select_temp_bytes,
          "fused umap selected edge ids")) {
      cleanup();
      return 1;
    }
    if (check_cuda(
          cudaMemcpy(
            &edge_items, d_selected_count, sizeof(int),
            cudaMemcpyDeviceToHost
          ),
          "cudaMemcpy(fused umap edge count D2H)"
        )) {
      cleanup();
      return 1;
    }
    if (edge_items < 1 ||
        static_cast<std::size_t>(edge_items) > graph_items) {
      set_embedding_error("invalid fused CUDA UMAP graph edge count");
      cleanup();
      return 1;
    }
    edge_blocks = (edge_items + threads - 1) / threads;
    pack_coo_graph_from_selected_rank_major_kernel<<<
      edge_blocks, threads
    >>>(
      d_selected_ids, d_neighbors, d_weights, d_coo_heads, d_coo_tails,
      d_coo_weights, d_coo_epochs_per_sample, graph_max_weight,
      edge_items, n, width
    );
    if (check_cuda(
          cudaGetLastError(),
          "pack_coo_graph_from_selected_rank_major_kernel(fused umap) launch"
        )) {
      cleanup();
      return 1;
    }
  }

  const float max_abs_coord = 16.0f;
  cudaStream_t stream;
  if (cuda_execution_stream(stream)) {
    cleanup();
    return 1;
  }
  const int warps_per_block = threads / 32;
  const int row_blocks = std::max(
    1, std::min(4096, (n + warps_per_block - 1) / warps_per_block)
  );
  if (check_cuda(
        cudaDeviceSynchronize(),
        "cudaDeviceSynchronize(umap setup before graph capture)"
      )) {
    cleanup();
    return 1;
  }
  const auto init_finished = std::chrono::steady_clock::now();
  auto encode_epoch = [&](int epoch, bool check_launches) -> int {
    if (optimizer_mode == 1) {
      if (check_cuda(
            cudaMemsetAsync(d_delta, 0, embed_bytes, stream),
            "cudaMemsetAsync(fused umap delta)"
          )) {
        return 1;
      }
      embed_epoch_coo_delta_kernel<2><<<
        edge_blocks, threads, 0, stream
      >>>(
        d_current, d_delta, d_coo_heads, d_coo_tails, d_coo_weights,
        d_coo_epochs_per_sample, params, static_cast<unsigned int>(epoch),
        edge_items, 1.0
      );
      if (check_launches && check_cuda(
            cudaGetLastError(),
            "embed_epoch_coo_delta_kernel(fused umap) launch"
          )) {
        return 1;
      }
      apply_delta_sanitize_layout_kernel<2><<<
        blocks, threads, 0, stream
      >>>(d_current, d_delta, n, max_abs_coord);
      if (check_launches && check_cuda(
            cudaGetLastError(),
            "apply_delta_sanitize_layout_kernel(fused umap) launch"
          )) {
        return 1;
      }
    } else {
      if (n_components == 3) {
        embed_epoch_row_atomic_3d_kernel<<<
          row_blocks, threads, 0, stream
        >>>(
          d_current, d_neighbors, d_weights, params,
          static_cast<unsigned int>(epoch), offsets
        );
      } else {
        embed_epoch_row_atomic_kernel<<<
          row_blocks, threads, 0, stream
        >>>(
          d_current, d_neighbors, d_weights, params,
          static_cast<unsigned int>(epoch), offsets
        );
      }
      if (check_launches && check_cuda(
            cudaGetLastError(),
            "embed_epoch_row_atomic_kernel(fused umap) launch"
          )) {
        return 1;
      }
      if (n_components == 3) {
        umap_sanitize_layout_3d_kernel<<<blocks, threads, 0, stream>>>(
          d_current, n, max_abs_coord
        );
      } else {
        umap_sanitize_layout_kernel<<<blocks, threads, 0, stream>>>(
          d_current, n, max_abs_coord
        );
      }
      if (check_launches && check_cuda(
            cudaGetLastError(),
            "umap_sanitize_layout_kernel(row umap) launch"
          )) {
        return 1;
      }
    }
    return 0;
  };

  bool used_graph_capture = false;
  CudaGraphExecOwner epoch_graph;
  if (cuda_graph_capture_enabled() && n_epochs > 1) {
    cudaGraph_t graph = nullptr;
    cudaError_t code = cudaStreamBeginCapture(
      stream, cudaStreamCaptureModeGlobal
    );
    bool capture_ok = code == cudaSuccess;
    if (capture_ok) {
      for (int epoch = 0; epoch < n_epochs; ++epoch) {
        if (encode_epoch(epoch, false)) {
          capture_ok = false;
          break;
        }
      }
      code = cudaStreamEndCapture(stream, &graph);
      capture_ok = capture_ok && code == cudaSuccess && graph != nullptr;
    }
    if (capture_ok) {
      const int instantiate_status = epoch_graph.instantiate(graph);
      graph = nullptr;
      if (instantiate_status == 0) {
        if (check_cuda(
              cudaGraphLaunch(epoch_graph.get(), stream),
              "cudaGraphLaunch(umap epochs)"
            )) {
          cleanup();
          return 1;
        }
        used_graph_capture = true;
      }
    }
    if (!used_graph_capture) {
      if (graph != nullptr) cudaGraphDestroy(graph);
      cudaGetLastError();
    }
  }

  if (!used_graph_capture) {
    for (int epoch = 0; epoch < n_epochs; ++epoch) {
      if (encode_epoch(epoch, true)) {
        cleanup();
        return 1;
      }
    }
  }
  last_umap_cuda_graph_capture = used_graph_capture;

  if (check_cuda(
        cudaStreamSynchronize(stream),
        "cudaStreamSynchronize(fused umap)"
      ) || check_cuda(
        cudaMemcpy(
          out, d_current, embed_bytes, cudaMemcpyDeviceToHost
        ),
        "cudaMemcpy(fused umap D2H)"
      )) {
    cleanup();
    return 1;
  }

  cleanup();
  if (!valid_umap_layout(out, embed_bytes / sizeof(float))) return 1;
  const auto finished = std::chrono::steady_clock::now();
  last_umap_graph_seconds =
    std::chrono::duration<double>(graph_finished - graph_started).count();
  last_umap_init_seconds =
    std::chrono::duration<double>(init_finished - graph_finished).count();
  last_umap_optimization_seconds =
    std::chrono::duration<double>(finished - init_finished).count();
  return 0;
}

template <typename DistanceT>
int fastembedr_cuda_umap_from_knn_spectral_impl(const int* indices,
                                                const DistanceT* distances,
                                                int n,
                                                int k,
                                                int n_components,
                                                int n_epochs,
                                                int negative_sample_rate,
                                                float learning_rate,
                                                float a,
                                                float b,
                                                float repulsion_strength,
                                                int spectral_n_iter,
                                                unsigned int seed,
                                                int index_offset,
                                                int optimizer_mode,
                                                bool binary_graph,
                                                float* out) {
  embedding_last_error.clear();
  if (indices == nullptr || distances == nullptr || out == nullptr) {
    set_embedding_error("null host pointer");
    return 1;
  }
  if (n < 2 || k < 1 || k > 256) {
    set_embedding_error("invalid host CUDA UMAP dimensions");
    return 1;
  }
  const std::size_t input_items = static_cast<std::size_t>(n) * k;
  int* d_indices = nullptr;
  DistanceT* d_distances = nullptr;
  const std::size_t workspace_bytes =
    input_items * (sizeof(int) + sizeof(DistanceT)) + 8u * 256u;
  CudaWorkspace workspace;
  auto cleanup = [&]() {};
  if (check_embedding_memory_available(workspace_bytes,
        "CUDA fused UMAP KNN upload preflight") ||
      workspace.init(workspace_bytes, "fused umap host knn copy")) {
    cleanup();
    return 1;
  }
  d_indices = workspace.alloc<int>(input_items, "fused umap indices");
  d_distances = workspace.alloc<DistanceT>(input_items, "fused umap distances");
  if (d_indices == nullptr || d_distances == nullptr) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_indices, indices, input_items * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy(fused umap indices H2D)") ||
      check_cuda(cudaMemcpy(d_distances, distances, input_items * sizeof(DistanceT), cudaMemcpyHostToDevice), "cudaMemcpy(fused umap distances H2D)")) {
    cleanup();
    return 1;
  }
  const int status = fastembedr_cuda_umap_from_device_knn_spectral_impl<DistanceT>(
    d_indices, d_distances, n, k, n_components, n_epochs,
    negative_sample_rate, learning_rate,
    a, b, repulsion_strength, spectral_n_iter, seed, index_offset, optimizer_mode,
    binary_graph, out
  );
  cleanup();
  return status;
}

extern "C" int fastembedr_cuda_umap_from_knn_spectral(const int* indices,
                                                       const double* distances,
                                                       int n,
                                                       int k,
                                                       int n_components,
                                                       int n_epochs,
                                                       int negative_sample_rate,
                                                       float learning_rate,
                                                       float a,
                                                       float b,
                                                       float repulsion_strength,
                                                       int spectral_n_iter,
                                                       unsigned int seed,
                                                       int index_offset,
                                                       int optimizer_mode,
                                                       int binary_graph,
                                                       float* out) {
  return fastembedr_cuda_umap_from_knn_spectral_impl<double>(
    indices, distances, n, k, n_components, n_epochs,
    negative_sample_rate, learning_rate,
    a, b, repulsion_strength, spectral_n_iter, seed, index_offset,
    optimizer_mode, binary_graph != 0, out
  );
}

extern "C" int fastembedr_cuda_umap_from_knn_spectral_float(const int* indices,
                                                             const float* distances,
                                                             int n,
                                                             int k,
                                                             int n_components,
                                                             int n_epochs,
                                                             int negative_sample_rate,
                                                             float learning_rate,
                                                             float a,
                                                             float b,
                                                             float repulsion_strength,
                                                             int spectral_n_iter,
                                                             unsigned int seed,
                                                             int index_offset,
                                                             int optimizer_mode,
                                                             int binary_graph,
                                                             float* out) {
  return fastembedr_cuda_umap_from_knn_spectral_impl<float>(
    indices, distances, n, k, n_components, n_epochs,
    negative_sample_rate, learning_rate,
    a, b, repulsion_strength, spectral_n_iter, seed, index_offset,
    optimizer_mode, binary_graph != 0, out
  );
}

extern "C" int fastembedr_cuda_umap_from_device_knn_spectral_float(const int* device_indices,
                                                                    const float* device_distances,
                                                                    int n,
                                                                    int k,
                                                                    int n_components,
                                                                    int n_epochs,
                                                                    int negative_sample_rate,
                                                                    float learning_rate,
                                                                    float a,
                                                                    float b,
                                                                    float repulsion_strength,
                                                                    int spectral_n_iter,
                                                                    unsigned int seed,
                                                                    int index_offset,
                                                                    int optimizer_mode,
                                                                    int binary_graph,
                                                                    float* out) {
  return fastembedr_cuda_umap_from_device_knn_spectral_impl<float>(
    device_indices, device_distances, n, k, n_components, n_epochs,
    negative_sample_rate,
    learning_rate, a, b, repulsion_strength, spectral_n_iter, seed,
    index_offset, optimizer_mode, binary_graph != 0, out
  );
}

extern "C" int fastembedr_cuda_umap_optimize_coo(const int* heads,
                                                  const int* tails,
                                                  const float* epochs_per_sample,
                                                  const float* init,
                                                  int n,
                                                  int n_components,
                                                  int n_edges_capacity,
                                                  int n_epochs,
                                                  int negative_sample_rate,
                                                  float learning_rate,
                                                  float a,
                                                  float b,
                                                  float repulsion_strength,
                                                  unsigned int seed,
                                                  int optimizer_mode,
                                                  float* out) {
  embedding_last_error.clear();
  if (heads == nullptr || tails == nullptr ||
      epochs_per_sample == nullptr || init == nullptr || out == nullptr) {
    set_embedding_error("null host pointer");
    return 1;
  }
  if (n < 2 || (n_components != 2 && n_components != 3) ||
      (n_components == 3 && optimizer_mode != 1) ||
      n_edges_capacity < 1 || n_epochs < 1 ||
      negative_sample_rate < 0 || learning_rate <= 0.0f ||
      repulsion_strength <= 0.0f) {
    set_embedding_error("invalid CUDA COO UMAP optimization parameters");
    return 1;
  }
  if (!std::isfinite(learning_rate) || !std::isfinite(repulsion_strength)) {
    set_embedding_error("CUDA UMAP parameters risk nonfinite coordinates");
    return 1;
  }

  const std::size_t edge_items = static_cast<std::size_t>(n_edges_capacity);
  const std::size_t embed_bytes =
    static_cast<std::size_t>(n) * n_components * sizeof(float);
  const std::size_t required_bytes =
    edge_items * kUmapCudaScheduleBytes +
    (optimizer_mode == 1 ? 2u : 1u) * embed_bytes;

  int* d_heads = nullptr;
  int* d_tails = nullptr;
  float* d_epochs = nullptr;
  float* d_layout = nullptr;
  float* d_delta = nullptr;
  auto cleanup = [&]() {
    if (d_heads != nullptr) cudaFree(d_heads);
    if (d_tails != nullptr) cudaFree(d_tails);
    if (d_epochs != nullptr) cudaFree(d_epochs);
    if (d_layout != nullptr) cudaFree(d_layout);
    if (d_delta != nullptr) cudaFree(d_delta);
  };

  if (check_embedding_memory_available(required_bytes, "CUDA COO UMAP optimizer allocation preflight")) return 1;
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_heads), edge_items * sizeof(int)), "cudaMalloc(coo umap heads)") ||
      check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_tails), edge_items * sizeof(int)), "cudaMalloc(coo umap tails)") ||
      check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_epochs), edge_items * sizeof(float)), "cudaMalloc(coo umap epochs)") ||
      check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_layout), embed_bytes), "cudaMalloc(coo umap layout)")) {
    cleanup();
    return 1;
  }
  if (optimizer_mode == 1 &&
      check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_delta), embed_bytes), "cudaMalloc(coo umap delta)")) {
    cleanup();
    return 1;
  }
  if (check_cuda(cudaMemcpy(d_heads, heads, edge_items * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy(coo umap heads H2D)") ||
      check_cuda(cudaMemcpy(d_tails, tails, edge_items * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy(coo umap tails H2D)") ||
      check_cuda(cudaMemcpy(d_epochs, epochs_per_sample, edge_items * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy(coo umap epochs H2D)") ||
      check_cuda(cudaMemcpy(d_layout, init, embed_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(coo umap init H2D)")) {
    cleanup();
    return 1;
  }

  const int threads = 256;
  const int row_blocks = (n - 1) / threads + 1;
  const int edge_blocks = (n_edges_capacity - 1) / threads + 1;
  const float graph_max_weight = 1.0f;
  const float max_abs_coord = 16.0f;
  const EmbedParams params{
    n, 0, n_epochs, negative_sample_rate, 0, seed, learning_rate, a, b,
    graph_max_weight, repulsion_strength
  };
  for (int epoch = 0; epoch < n_epochs; ++epoch) {
    if (optimizer_mode == 1) {
      if (check_cuda(cudaMemset(d_delta, 0, embed_bytes), "cudaMemset(coo umap delta)")) {
        cleanup();
        return 1;
      }
      if (n_components == 3) {
        embed_epoch_coo_delta_kernel<3><<<edge_blocks, threads>>>(
          d_layout, d_delta, d_heads, d_tails, nullptr, d_epochs,
          params, static_cast<unsigned int>(epoch), n_edges_capacity,
          1.0);
      } else {
        embed_epoch_coo_delta_kernel<2><<<edge_blocks, threads>>>(
          d_layout, d_delta, d_heads, d_tails, nullptr, d_epochs,
          params, static_cast<unsigned int>(epoch), n_edges_capacity,
          1.0);
      }
      if (check_cuda(cudaGetLastError(), "embed_epoch_coo_delta_kernel(coo umap) launch")) {
        cleanup();
        return 1;
      }
      if (n_components == 3) {
        apply_delta_sanitize_layout_kernel<3><<<
          row_blocks, threads>>>(d_layout, d_delta, n, max_abs_coord);
      } else {
        apply_delta_sanitize_layout_kernel<2><<<
          row_blocks, threads>>>(d_layout, d_delta, n, max_abs_coord);
      }
      if (check_cuda(cudaGetLastError(), "apply_delta_sanitize_layout_kernel(coo umap) launch")) {
        cleanup();
        return 1;
      }
    } else {
      embed_epoch_coo_atomic_kernel<<<edge_blocks, threads>>>(
        d_layout, d_heads, d_tails, nullptr, d_epochs,
        params, static_cast<unsigned int>(epoch), n_edges_capacity
      );
      if (check_cuda(cudaGetLastError(), "embed_epoch_coo_atomic_kernel(coo umap) launch")) {
        cleanup();
        return 1;
      }
      umap_sanitize_layout_kernel<<<row_blocks, threads>>>(d_layout, n, max_abs_coord);
      if (check_cuda(cudaGetLastError(), "umap_sanitize_layout_kernel(coo umap) launch")) {
        cleanup();
        return 1;
      }
    }
  }

  if (check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(coo umap)") ||
      check_cuda(cudaMemcpy(out, d_layout, embed_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(coo umap D2H)")) {
    cleanup();
    return 1;
  }
  cleanup();
  return valid_umap_layout(out, embed_bytes / sizeof(float)) ? 0 : 1;
}

#ifdef FASTEMBEDR_HAS_ORDERED_SPECTRAL
struct SpectralPackedCudaSlot {
  unsigned char* host = nullptr;
  unsigned char* device = nullptr;
  cudaEvent_t consumed = nullptr;
  const unsigned char* rows = nullptr;
  fer_a2_cuda::Shape shape{};
  fer_a2_cuda::View view{};
  unsigned rows_in_tile = 0;
  std::uint64_t edges_in_tile = 0;
  bool host_pending = false, frame_valid = false;
  bool product_open = false, tile_open = false;

  int* host_error() {
    return reinterpret_cast<int*>(host + fer_a2_cuda::kPackedFrameBytes);
  }
  int* device_error() {
    return reinterpret_cast<int*>(device + fer_a2_cuda::kPackedFrameBytes);
  }

  ~SpectralPackedCudaSlot() {
    if (consumed) cudaEventDestroy(consumed);
    if (host) cudaFreeHost(host);
    if (device) cudaFree(device);
  }
};
#endif

static int spectral_cuda_failure(const char* message) {
  set_embedding_error(message);
  return 1;
}

// Keep the basis on the GPU. Stream complete CSR rows or reciprocal pairs.
struct MassiveSpectralCudaContext {
  SpectralPairPlan pairs;
  bool pair_prefix_ready = false;
  std::uint64_t* arcs[2]{};
  std::uint64_t* records = nullptr;
  char* sort = nullptr;
  int* pair_error = nullptr;
  CudaWorkspace workspace{false};
  int vertices = 0, block = 0, cached_rows = 0, next_row = 0;
  unsigned int seed = 0, repairs = 0;
  std::uint64_t cached_edges = 0, tile_edges = 0, next_edge = 0;
  std::uint64_t* offsets = nullptr;
  std::uint32_t* neighbors = nullptr;
  float* weights = nullptr;
  float* inv_degree = nullptr;
  float* trivial = nullptr;
  float* input = nullptr;
  float* output = nullptr;
  // The reduction and the final Ritz product use the same stream and
  // never need the scratch allocation concurrently.
  double* scratch = nullptr;
  float* small = nullptr;
  cudaStream_t compute = nullptr, transfer = nullptr;
  struct Tile {
    void* neighbors = nullptr;
    void* weights = nullptr;
    cudaEvent_t copied = nullptr, done = nullptr;
    bool used = false;
  };
  Tile tiles[2];
  int slot = 0;
  std::vector<float> staging;
#ifdef FASTEMBEDR_HAS_ORDERED_SPECTRAL
  std::unique_ptr<SpectralPackedCudaSlot> packed;
#endif

  ~MassiveSpectralCudaContext() {
    if (transfer) cudaStreamSynchronize(transfer);
    if (compute) cudaStreamSynchronize(compute);
    for (auto& tile : tiles) {
      if (tile.done) cudaEventDestroy(tile.done);
      if (tile.copied) cudaEventDestroy(tile.copied);
      if (tile.weights) cudaFreeHost(tile.weights);
      if (tile.neighbors) cudaFreeHost(tile.neighbors);
    }
    if (transfer) cudaStreamDestroy(transfer);
    if (compute) cudaStreamDestroy(compute);
  }
};

#include "spectral_pair_cuda.cuh"

__global__ void massive_spectral_cuda_multiply_kernel(
    int vertices, int block, int first, int rows, std::uint64_t edge_origin,
    std::uint64_t edges,
    const std::uint64_t* offsets, const std::uint32_t* neighbors,
    const float* weights, const float* inv_degree, const float* input,
    float* output) {
  const auto local = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
    threadIdx.x;
  if (local >= static_cast<std::uint64_t>(rows)) return;
  const auto row = static_cast<std::uint64_t>(first) + local;
  float sums[9] = {};
  const auto begin = offsets[row], end = offsets[row + 1];
  bool valid = begin >= edge_origin && begin <= end &&
    end - edge_origin <= edges;
  for (auto edge = begin; valid && edge < end; ++edge) {
    const auto index = edge - edge_origin;
    const auto target = neighbors[index];
    if (target == 0 || target > static_cast<std::uint32_t>(vertices)) {
      valid = false;
      break;
    }
    const auto neighbor = static_cast<std::size_t>(target - 1);
    const float scaled = weights[index] * inv_degree[neighbor];
    for (int col = 0; col < block; ++col)
      sums[col] += scaled * input[neighbor * block + col];
  }
  for (int col = 0; col < block; ++col)
    output[row * block + col] = valid ?
      inv_degree[row] * sums[col] : CUDART_NAN_F;
}

__global__ void spectral_cuda_trivial(float* output, const float* inverse,
                                      int rows, float scale) {
  const auto row = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
    threadIdx.x;
  if (row < static_cast<std::size_t>(rows))
    output[row] = inverse[row] > 0.0f ? scale / inverse[row] : 0.0f;
}

// Accumulate [u X]'[u X] for QR or X'(AX) for the final Ritz solve.
// Entry i*(i+1)/2+j holds row j, column i of the upper triangle.
constexpr int kSpectralPartials = 8192;
constexpr int kSpectralMoments = 55;
static_assert((kSpectralPartials + 1) * kSpectralMoments * sizeof(double)
              <= kSpectralWorkspace);

template <int Width, bool Ritz>
__global__ void spectral_cuda_moments(const float* basis, const float* other,
    int rows, int block, double* partial) {
  constexpr int Prefix = Ritz ? 0 : 1;
  constexpr int Cols = Width + Prefix;
  constexpr int Count = Cols * (Cols + 1) / 2;
  const auto first = blockIdx.x * blockDim.x + threadIdx.x;
  const auto step = gridDim.x * blockDim.x;
  double sums[Count]{};
  for (std::size_t row = first; row < std::size_t(rows); row += step) {
    double x[Cols];
    if constexpr (!Ritz) x[0] = other[row];
    #pragma unroll
    for (int i = 0; i < Width; ++i)
      x[i + Prefix] = i < block ? basis[row * block + i] : 0.0f;
    #pragma unroll
    for (int i = 0; i < Cols; ++i) {
      const double y = Ritz ? (i < block ? other[row * block + i] : 0.f) :
        x[i];
      #pragma unroll
      for (int j = 0; j <= i; ++j)
        sums[i * (i + 1) / 2 + j] += y * x[j];
    }
  }
  #pragma unroll
  for (int i = 0; i < Count; ++i) {
    double sum = sums[i];
    for (int d = 16; d; d /= 2)
      sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!(first % 32)) partial[i * (step / 32) + first / 32] = sum;
  }
}

__global__ void spectral_cuda_sum_moments(const double* partial, int count,
    double* moments) {
  using Reduction = cub::BlockReduce<double, 256>;
  __shared__ typename Reduction::TempStorage shared;
  double value = 0;
  for (int i = threadIdx.x; i < count; i += blockDim.x)
    value += partial[blockIdx.x * count + i];
  const double sum = Reduction(shared).Sum(value);
  if (!threadIdx.x) moments[blockIdx.x] = sum;
}

template <int Width>
__global__ void spectral_cuda_basis_transform(float* basis,
    const float* trivial, const float* coefficients, int rows, int block) {
  const auto row = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
    threadIdx.x;
  if (row >= static_cast<std::size_t>(rows)) return;
  const auto* inverse = coefficients + block;
  float values[Width];
  #pragma unroll
  for (int i = 0; i < Width; ++i) {
    if (i < block)
      values[i] = basis[row * block + i] - trivial[row] * coefficients[i];
  }
  #pragma unroll
  for (int col = 0; col < Width; ++col) {
    if (col >= block) break;
    float value = 0.0f;
    #pragma unroll
    for (int i = 0; i <= col; ++i)
      value += values[i] * inverse[i * block + col];
    basis[row * block + col] = value;
  }
}

__global__ void spectral_cuda_repair(float* basis, int rows, int block,
                                     int col, unsigned int seed) {
  const auto row = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
    threadIdx.x;
  if (row >= static_cast<std::size_t>(rows)) return;
  const float u = (static_cast<float>(mix_uint(
    static_cast<unsigned int>(row) ^ seed) >> 8) + 0.5f) * 0x1p-24f;
  const float v = (static_cast<float>(mix_uint(
    static_cast<unsigned int>(row) ^ (seed + 0x9e3779b9u)) >> 8) + 0.5f) *
    0x1p-24f;
  basis[row * block + col] = sqrtf(-2.0f * logf(u)) * cosf(6.28318531f * v);
}

extern "C" void fastembedr_massive_spectral_cuda_destroy(void* raw) {
  delete static_cast<MassiveSpectralCudaContext*>(raw);
}

static int spectral_cuda_copy_to(MassiveSpectralCudaContext& ctx,
    float* device, const double* source, std::size_t values) {
  for (std::size_t first = 0; first < values;) {
    const auto count = std::min(ctx.staging.size(), values - first);
    std::copy_n(source + first, count, ctx.staging.begin());
    if (check_cuda(cudaMemcpyAsync(device + first, ctx.staging.data(),
          count * sizeof(float), cudaMemcpyHostToDevice, ctx.compute),
        "CUDA spectral basis upload") ||
        check_cuda(cudaStreamSynchronize(ctx.compute),
          "CUDA spectral upload completion")) return 1;
    first += count;
  }
  return 0;
}

extern "C" void* fastembedr_massive_spectral_cuda_create(
    int vertices, int block, int cached_rows, std::uint64_t cached_edges,
    std::uint64_t tile_edges, unsigned int seed,
    const SpectralPairPlan* pairs) {
  embedding_last_error.clear();
  if (vertices < 2 || block < 2 || block > 9 || cached_rows < 0 ||
      cached_rows > vertices || (cached_rows < vertices && tile_edges == 0) ||
      cached_edges > SIZE_MAX / 8 || tile_edges > SIZE_MAX / 16 ||
      cached_edges + 2 * tile_edges > SIZE_MAX / 16) {
    set_embedding_error("invalid file-backed CUDA spectral dimensions");
    return nullptr;
  }
  const auto edges = cached_edges + 2 * tile_edges;
  if (!edges) return nullptr;
  if (pairs && (!pairs->batch || !pairs->starts ||
      (!pairs->words && !pairs->refill) || pairs->cached > pairs->total ||
      (block != 8 && block != 9) || cached_rows || cached_edges ||
      tile_edges != static_cast<std::uint64_t>(pairs->batch))) {
    set_embedding_error("invalid spectral pair plan");
    return nullptr;
  }
  auto ctx = std::make_unique<MassiveSpectralCudaContext>();
  ctx->vertices = vertices;
  ctx->block = block;
  ctx->cached_rows = cached_rows;
  ctx->cached_edges = cached_edges;
  ctx->tile_edges = tile_edges;
  ctx->seed = seed;
  const auto rows = static_cast<std::size_t>(vertices);
  const auto values = rows * block;
  const auto graph_bytes = pairs ? pairs->bytes :
    align_bytes((rows + 1) * sizeof(std::uint64_t)) +
    align_bytes(edges * sizeof(std::uint32_t)) +
    align_bytes(edges * sizeof(float));
  const auto bytes = graph_bytes +
    2 * align_bytes(rows * sizeof(float)) +
    2 * align_bytes(values * sizeof(float)) +
    align_bytes(90 * sizeof(float)) + kSpectralWorkspace;
  if (check_embedding_memory_available(bytes, "CUDA spectral graph cache",
        64u * 1024u * 1024u) ||
      ctx->workspace.init(bytes, "file-backed spectral") ||
      check_cuda(cudaStreamCreateWithFlags(&ctx->compute,
        cudaStreamNonBlocking), "CUDA spectral compute stream")) return nullptr;

  if (pairs) {
    if (spectral_pair_init(*ctx, *pairs)) return nullptr;
  } else {
    auto& w = ctx->workspace;
    ctx->offsets = w.alloc<std::uint64_t>(rows + 1, "CSR offsets");
    ctx->neighbors = w.alloc<std::uint32_t>(edges, "CSR neighbors");
    ctx->weights = w.alloc<float>(edges, "CSR weights");
    if (!ctx->offsets || !ctx->neighbors || !ctx->weights) return nullptr;
  }
  ctx->inv_degree = ctx->workspace.alloc<float>(rows, "inverse degrees");
  ctx->trivial = ctx->workspace.alloc<float>(rows, "spectral trivial vector");
  ctx->input = ctx->workspace.alloc<float>(values, "spectral input");
  ctx->output = ctx->workspace.alloc<float>(values, "spectral output");
  ctx->small = ctx->workspace.alloc<float>(90, "spectral QR coefficients");
  ctx->scratch = ctx->workspace.alloc<double>(
    kSpectralWorkspace / sizeof(double), "spectral QR and Ritz scratch");
  if (!ctx->inv_degree || !ctx->trivial || !ctx->input || !ctx->output ||
      !ctx->small || !ctx->scratch) return nullptr;
  if (tile_edges) {
    if (check_cuda(cudaStreamCreateWithFlags(&ctx->transfer,
          cudaStreamNonBlocking), "CUDA spectral transfer stream"))
      return nullptr;
    for (auto& tile : ctx->tiles) {
      const auto staging_bytes = (pairs ? 8 : 4) * tile_edges;
      if (check_cuda(cudaHostAlloc(&tile.neighbors, staging_bytes,
            cudaHostAllocDefault), "CUDA spectral pinned indices") ||
          (!pairs && check_cuda(cudaHostAlloc(&tile.weights, 4 * tile_edges,
            cudaHostAllocDefault), "CUDA spectral pinned weights")) ||
          check_cuda(cudaEventCreateWithFlags(&tile.copied,
            cudaEventDisableTiming), "CUDA spectral transfer event") ||
          check_cuda(cudaEventCreateWithFlags(&tile.done,
            cudaEventDisableTiming), "CUDA spectral row completion"))
        return nullptr;
    }
  }
  ctx->staging.resize(std::min(values, kSpectralTransferValues));
  return ctx.release();
}

extern "C" int fastembedr_spectral_cuda_degrees(
    void* raw, const double* inv_degree, double inv_sqrt_volume) {
  if (!raw || !inv_degree)
    return spectral_cuda_failure("missing CUDA spectral degrees");
  auto* ctx = static_cast<MassiveSpectralCudaContext*>(raw);
  const auto vertices = ctx->vertices;
  const auto& p = ctx->pairs;
  // Only now has the optional pair preload joined. No GPU or CPU
  // consumer may dereference p.words while the reader fills the cache.
  if (p.cached && ctx->pair_prefix_ready &&
      check_cuda(cudaMemcpyAsync(ctx->records, p.words, 8 * p.cached,
        cudaMemcpyHostToDevice, ctx->compute), "spectral pair cache"))
    return 1;
  if (spectral_cuda_copy_to(*ctx, ctx->inv_degree, inv_degree, vertices))
    return 1;
  spectral_cuda_trivial<<<(vertices - 1) / 256 + 1, 256, 0, ctx->compute>>>(
    ctx->trivial, ctx->inv_degree, vertices,
    static_cast<float>(inv_sqrt_volume));
  return check_cuda(cudaGetLastError(), "CUDA spectral trivial vector");
}

extern "C" int fastembedr_massive_spectral_cuda_upload(
    void* raw, int field, std::size_t offset, std::size_t bytes,
    const void* values) {
  auto& ctx = *static_cast<MassiveSpectralCudaContext*>(raw);
  void* arrays[] = {ctx.offsets, ctx.neighbors, ctx.weights};
  const std::size_t sizes[] = {
    (static_cast<std::size_t>(ctx.vertices) + 1) * sizeof(std::uint64_t),
    ctx.cached_edges * sizeof(std::uint32_t),
    ctx.cached_edges * sizeof(float)};
  if (field < 0 || field > 2 || !values ||
      offset > sizes[field] || bytes > sizes[field] - offset) {
    set_embedding_error("CUDA spectral graph upload exceeds its extent");
    return 1;
  }
  return check_cuda(cudaMemcpyAsync(static_cast<char*>(arrays[field]) + offset,
    values, bytes, cudaMemcpyHostToDevice, ctx.compute),
    "CUDA spectral cached CSR upload") ||
    check_cuda(cudaStreamSynchronize(ctx.compute),
      "CUDA spectral cached CSR upload completion");
}

static int spectral_cuda_basis_check(const MassiveSpectralCudaContext& ctx,
    std::size_t first, std::size_t count, const void* values) {
#ifdef FASTEMBEDR_HAS_ORDERED_SPECTRAL
  if (ctx.packed && ctx.packed->product_open)
    return spectral_cuda_failure("CUDA packed product was not verified");
#endif
  const auto size = static_cast<std::size_t>(ctx.vertices) * ctx.block;
  if (first > size || count > size - first || !values) {
    set_embedding_error("CUDA spectral basis block exceeds its extent");
    return 1;
  }
  return 0;
}

extern "C" int fastembedr_massive_spectral_cuda_basis_f32(
    void* raw, std::size_t first, std::size_t count, void* bytes,
    bool upload) {
  auto& ctx = *static_cast<MassiveSpectralCudaContext*>(raw);
  if (spectral_cuda_basis_check(ctx, first, count, bytes)) return 1;
  auto* device = ctx.input + first;
  return check_cuda(cudaMemcpyAsync(upload ? device : bytes,
    upload ? bytes : device, count * sizeof(float),
    upload ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, ctx.compute),
    "CUDA spectral checkpoint transfer") ||
    check_cuda(cudaStreamSynchronize(ctx.compute),
      "CUDA spectral checkpoint completion");
}

extern "C" int fastembedr_massive_spectral_cuda_basis(
    void* raw, std::size_t first, std::size_t count, double* values,
    bool upload) {
  auto& ctx = *static_cast<MassiveSpectralCudaContext*>(raw);
  if (spectral_cuda_basis_check(ctx, first, count, values)) return 1;
  if (upload)
    return spectral_cuda_copy_to(ctx, ctx.input + first, values, count);
  for (std::size_t pos = 0; pos < count;) {
    const auto n = std::min(ctx.staging.size(), count - pos);
    if (check_cuda(cudaMemcpyAsync(ctx.staging.data(), ctx.input + first + pos,
          n * sizeof(float), cudaMemcpyDeviceToHost, ctx.compute),
        "CUDA spectral final basis block") ||
        check_cuda(cudaStreamSynchronize(ctx.compute),
          "CUDA spectral final basis completion")) return 1;
    std::copy_n(ctx.staging.data(), n, values + pos);
    pos += n;
  }
  return 0;
}

static int spectral_cuda_rows(const MassiveSpectralCudaContext& ctx,
    int first, int rows, std::uint64_t origin, std::uint64_t edges,
    std::uint64_t slot) {
  massive_spectral_cuda_multiply_kernel<<<
    (rows - 1) / 256 + 1, 256, 0, ctx.compute>>>(
    ctx.vertices, ctx.block, first, rows, origin, edges, ctx.offsets,
    ctx.neighbors + slot, ctx.weights + slot, ctx.inv_degree,
    ctx.input, ctx.output);
  return check_cuda(cudaGetLastError(), "CUDA spectral multiply launch");
}

extern "C" int fastembedr_massive_spectral_cuda_begin(void* raw) {
  auto& ctx = *static_cast<MassiveSpectralCudaContext*>(raw);
#ifdef FASTEMBEDR_HAS_ORDERED_SPECTRAL
  if (ctx.packed) {
    auto& packed = *ctx.packed;
    if (packed.product_open || packed.tile_open)
      return spectral_cuda_failure("previous CUDA packed product not drained");
    if (check_cuda(cudaMemsetAsync(packed.device_error(), 0, sizeof(int),
          ctx.transfer), "CUDA packed product error reset"))
      return 1;
    packed.frame_valid = false;
    packed.product_open = true;
  }
#endif
  ctx.next_row = ctx.cached_rows;
  ctx.next_edge = ctx.cached_edges;
  if (ctx.pairs.batch) {
    const auto bytes = 4ull * ctx.vertices * ctx.block;
    return check_cuda(cudaMemsetAsync(ctx.output, 0, bytes, ctx.compute),
        "spectral pair accumulators") ||
      check_cuda(cudaMemsetAsync(ctx.pair_error, 0, sizeof(int), ctx.compute),
        "spectral pair error reset");
  }
  return ctx.cached_rows ? spectral_cuda_rows(ctx, 0, ctx.cached_rows,
    0, ctx.cached_edges, 0) : 0;
}

static int spectral_cuda_wait_tile(const MassiveSpectralCudaContext& ctx) {
  const auto& tile = ctx.tiles[ctx.slot];
  return tile.used && check_cuda(cudaEventSynchronize(tile.done),
    "CUDA spectral tile reuse");
}

static bool spectral_cuda_tile_shape(const MassiveSpectralCudaContext& ctx,
    int first, int rows, std::uint64_t origin, std::uint64_t edges) {
  return first == ctx.next_row && rows > 0 && first <= ctx.vertices - rows &&
    edges <= ctx.tile_edges && origin == ctx.next_edge &&
    edges <= UINT64_MAX - origin;
}

static int spectral_cuda_tile_finish(MassiveSpectralCudaContext& ctx,
    int first, int rows, std::uint64_t origin, std::uint64_t edges) {
  auto& tile = ctx.tiles[ctx.slot];
  const auto start = ctx.cached_edges + ctx.slot * ctx.tile_edges;
  if (check_cuda(cudaEventRecord(tile.copied, ctx.transfer),
        "CUDA spectral tile copy event") ||
      check_cuda(cudaStreamWaitEvent(ctx.compute, tile.copied, 0),
        "CUDA spectral wait for tile copy") ||
      spectral_cuda_rows(ctx, first, rows, origin, edges, start) ||
      check_cuda(cudaEventRecord(tile.done, ctx.compute),
        "CUDA spectral completed tile event")) return 1;
  tile.used = true;
  ctx.slot ^= 1;
  ctx.next_row = first + rows;
  ctx.next_edge = origin + edges;
  return 0;
}

extern "C" int fastembedr_massive_spectral_cuda_tile_buffers(
    void* raw, void** neighbors, void** weights) {
  auto& ctx = *static_cast<MassiveSpectralCudaContext*>(raw);
#ifdef FASTEMBEDR_HAS_ORDERED_SPECTRAL
  if (ctx.packed)
    return spectral_cuda_failure("Packed CUDA rejects raw tile buffers");
#endif
  if (spectral_cuda_wait_tile(ctx)) return 1;
  auto& tile = ctx.tiles[ctx.slot];
  *neighbors = tile.neighbors;
  *weights = tile.weights;
  return 0;
}

extern "C" int fastembedr_massive_spectral_cuda_tile(
    void* raw, int first, int rows, std::uint64_t origin,
    std::uint64_t edges) {
  auto& ctx = *static_cast<MassiveSpectralCudaContext*>(raw);
  auto& tile = ctx.tiles[ctx.slot];
#ifdef FASTEMBEDR_HAS_ORDERED_SPECTRAL
  if (ctx.packed)
    return spectral_cuda_failure("CUDA packed context rejects a raw tile");
#endif
  if (!spectral_cuda_tile_shape(ctx, first, rows, origin, edges) ||
      !tile.neighbors)
    return spectral_cuda_failure("invalid CUDA spectral tile");
  const auto start = ctx.cached_edges + ctx.slot * ctx.tile_edges;
  if (check_cuda(cudaMemcpyAsync(ctx.neighbors + start, tile.neighbors,
        edges * sizeof(std::uint32_t), cudaMemcpyHostToDevice, ctx.transfer),
      "CUDA spectral tile neighbors") ||
      check_cuda(cudaMemcpyAsync(ctx.weights + start, tile.weights,
        edges * sizeof(float), cudaMemcpyHostToDevice, ctx.transfer),
      "CUDA spectral tile weights")) return 1;
  return spectral_cuda_tile_finish(ctx, first, rows, origin, edges);
}

#ifdef FASTEMBEDR_HAS_ORDERED_SPECTRAL
extern "C" int fastembedr_massive_spectral_cuda_packed_enable(void* raw) {
  auto& ctx = *static_cast<MassiveSpectralCudaContext*>(raw);
  if (ctx.packed || !ctx.transfer || ctx.tile_edges > UINT32_MAX ||
      ctx.next_row != 0 || ctx.next_edge != 0)
    return spectral_cuda_failure("invalid CUDA packed frame context");
  using namespace fer_a2_cuda;
  auto packed = std::make_unique<SpectralPackedCudaSlot>();
  if (check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&packed->host),
        kPinnedExtraBytes, cudaHostAllocDefault), "CUDA packed host slab") ||
      check_cuda(cudaMalloc(&packed->device, kDeviceExtraBytes),
        "CUDA packed device slab") ||
      check_cuda(cudaEventCreateWithFlags(&packed->consumed,
        cudaEventDisableTiming), "CUDA packed host consumption"))
    return 1;
  ctx.packed = std::move(packed);
  return 0;
}

extern "C" int fastembedr_massive_spectral_cuda_packed_upload(
    void* raw, const fer_a2_cuda::Plan& plan,
    const fer_a2_cuda::Bytes& payload) {
  auto& ctx = *static_cast<MassiveSpectralCudaContext*>(raw);
  using namespace fer_a2_cuda;
  const auto& shape = plan.shape;
  if (!ctx.packed || !ctx.packed->tile_open || !plan.binds(payload) ||
      payload.size() < 9 || payload.size() > max_payload || !shape.rows ||
      shape.rows > max_rows || shape.edges > max_edges ||
      plan.rows.size() != shape.rows ||
      plan.anchors.size() > max_rows / group_words ||
      plan.gaps.size() > max_edges / group_words ||
      plan.weights.size() > max_edges / group_words ||
      plan.literal_prefix.size() > max_edges / 32 ||
      plan.upload_bytes(payload) > kPackedFrameBytes ||
      shape.first_row > static_cast<std::uint64_t>(ctx.vertices) ||
      shape.rows > static_cast<std::uint64_t>(ctx.vertices) - shape.first_row ||
      shape.first_edge > UINT64_MAX - shape.edges)
    return spectral_cuda_failure("invalid CUDA packed frame admission");
  auto& packed = *ctx.packed;
  if (packed.frame_valid && shape.first_row <= packed.shape.first_row)
    return spectral_cuda_failure("CUDA packed frame order regressed");
  packed.frame_valid = false;
  if (shape.edges) {
    if (packed.host_pending && check_cuda(cudaEventSynchronize(packed.consumed),
          "CUDA packed host slab reuse"))
      return 1;
    const auto aligned = (payload.size() + 3) & ~std::size_t{3};
    std::memcpy(packed.host, payload.data(), payload.size());
    std::memset(packed.host + payload.size(), 0, aligned - payload.size());
    auto pos = aligned;
    const auto put = [&](const auto& entries) {
      using Value = typename std::decay_t<decltype(entries)>::value_type;
      if (entries.empty()) return static_cast<const Value*>(nullptr);
      const auto size = entries.size() * sizeof(Value);
      std::memcpy(packed.host + pos, entries.data(), size);
      const auto dest = reinterpret_cast<const Value*>(packed.device + pos);
      pos += size;
      return dest;
    };
    packed.rows = packed.host + aligned;
    packed.view = {packed.device, put(plan.rows), put(plan.anchors),
        put(plan.gaps), put(plan.weights), put(plan.literal_prefix),
        shape.edges, shape.rows, plan.ones_offset, plan.bases_offset,
        plan.ids_offset, plan.weights_offset, plan.raw};
    if (pos != plan.upload_bytes(payload))
      return spectral_cuda_failure("CUDA packed upload accounting differs");
    if (check_cuda(cudaMemcpyAsync(packed.device, packed.host, pos,
          cudaMemcpyHostToDevice, ctx.transfer), "CUDA packed frame upload") ||
        check_cuda(cudaEventRecord(packed.consumed, ctx.transfer),
          "CUDA packed frame copy completion"))
      return 1;
    packed.host_pending = true;
  }
  packed.shape = shape;
  packed.frame_valid = true;
  return 0;
}

extern "C" int fastembedr_massive_spectral_cuda_packed_tile_begin(void* raw) {
  auto& ctx = *static_cast<MassiveSpectralCudaContext*>(raw);
  if (!ctx.packed || !ctx.packed->product_open || ctx.packed->tile_open ||
      ctx.next_row >= ctx.vertices)
    return spectral_cuda_failure("invalid CUDA packed tile boundary");
  if (spectral_cuda_wait_tile(ctx)) return 1;
  auto& packed = *ctx.packed;
  packed.rows_in_tile = 0;
  packed.edges_in_tile = 0;
  packed.tile_open = true;
  return 0;
}

__global__ void spectral_packed_slice_ids(
    fer_a2_cuda::View view, unsigned first_row, unsigned row_count,
    unsigned first_edge, std::uint32_t* destination, int* error) {
  const auto local = blockIdx.x * blockDim.x + threadIdx.x;
  if (local >= row_count) return;
  const auto row = first_row + local;
  if (!fer_a2_cuda::decode_row(view, row, destination, first_edge)) {
    atomicOr(error, 1);
    const auto span = view.rows[row];
    for (auto edge = span.first; edge < span.end; ++edge)
      destination[edge - first_edge] = 0;
  }
}

__global__ void spectral_packed_slice_weights(
    fer_a2_cuda::View view, unsigned first_edge, unsigned edge_count,
    float* destination, int* error) {
  const auto local = blockIdx.x * blockDim.x + threadIdx.x;
  if (local >= edge_count) return;
  std::uint32_t word = 0;
  if (!fer_a2_cuda::decode_weight(view, first_edge + local, word))
    atomicOr(error, 2);
  destination[local] = __uint_as_float(word);
}

extern "C" int fastembedr_massive_spectral_cuda_packed_slice(
    void* raw, std::uint32_t first_local_row, std::uint32_t row_count,
    std::uint32_t first_local_edge, std::uint32_t edge_count,
    std::uint32_t tile_destination) {
  auto& ctx = *static_cast<MassiveSpectralCudaContext*>(raw);
  if (!ctx.packed || !ctx.packed->tile_open || !ctx.packed->frame_valid)
    return spectral_cuda_failure("CUDA packed slice has no admitted frame");
  auto& packed = *ctx.packed;
  const auto& shape = packed.shape;
  if (!row_count || first_local_row >= shape.rows ||
      row_count > shape.rows - first_local_row ||
      first_local_edge > shape.edges ||
      edge_count > shape.edges - first_local_edge ||
      tile_destination != packed.edges_in_tile ||
      edge_count > ctx.tile_edges - packed.edges_in_tile ||
      shape.first_row + first_local_row !=
        static_cast<std::uint64_t>(ctx.next_row) + packed.rows_in_tile ||
      packed.edges_in_tile > UINT64_MAX - ctx.next_edge ||
      shape.first_edge + first_local_edge !=
        ctx.next_edge + packed.edges_in_tile)
    return spectral_cuda_failure("CUDA packed slice is outside the stock tile");
  if (shape.edges) {
    fer_a2_cuda::Row first{}, last{};
    std::memcpy(&first, packed.rows + first_local_row * sizeof(first),
                sizeof(first));
    std::memcpy(&last, packed.rows +
      (first_local_row + row_count - 1) * sizeof(last), sizeof(last));
    if (first.first != first_local_edge ||
        last.end != first_local_edge + edge_count)
      return spectral_cuda_failure("CUDA packed slice row boundaries differ");
  }
  if (edge_count) {
    const auto start = ctx.cached_edges + ctx.slot * ctx.tile_edges +
      tile_destination;
    constexpr unsigned threads = 128;
    spectral_packed_slice_ids<<<(row_count - 1) / threads + 1, threads,
      0, ctx.transfer>>>(packed.view, first_local_row, row_count,
      first_local_edge, ctx.neighbors + start, packed.device_error());
    if (check_cuda(cudaGetLastError(), "CUDA packed ID slice")) return 1;
    spectral_packed_slice_weights<<<(edge_count - 1) / threads + 1, threads,
      0, ctx.transfer>>>(packed.view, first_local_edge, edge_count,
      ctx.weights + start, packed.device_error());
    if (check_cuda(cudaGetLastError(), "CUDA packed weight slice")) return 1;
  }
  packed.rows_in_tile += row_count;
  packed.edges_in_tile += edge_count;
  return 0;
}

extern "C" int fastembedr_massive_spectral_cuda_packed_tile_end(
    void* raw, int first, int rows, std::uint64_t origin, std::uint64_t edges) {
  auto& ctx = *static_cast<MassiveSpectralCudaContext*>(raw);
  if (!ctx.packed || !ctx.packed->tile_open ||
      !spectral_cuda_tile_shape(ctx, first, rows, origin, edges) ||
      ctx.packed->rows_in_tile != static_cast<unsigned>(rows) ||
      ctx.packed->edges_in_tile != edges)
    return spectral_cuda_failure("CUDA packed slices do not cover stock tile");
  if (spectral_cuda_tile_finish(ctx, first, rows, origin, edges)) return 1;
  ctx.packed->tile_open = false;
  return 0;
}
#endif

extern "C" int fastembedr_massive_spectral_cuda_end(void* raw) {
  auto& ctx = *static_cast<MassiveSpectralCudaContext*>(raw);
  if (ctx.next_row != ctx.vertices)
    return spectral_cuda_failure(
      "CUDA spectral multiply did not cover every row");
  if (ctx.pairs.batch) return spectral_pair_finish(ctx);
#ifdef FASTEMBEDR_HAS_ORDERED_SPECTRAL
  if (ctx.packed) {
    auto& packed = *ctx.packed;
    if (!packed.product_open || packed.tile_open)
      return spectral_cuda_failure("CUDA packed product has an open tile");
    if (check_cuda(cudaMemcpyAsync(packed.host_error(), packed.device_error(),
          sizeof(int), cudaMemcpyDeviceToHost, ctx.transfer),
          "CUDA packed product error copy") ||
        check_cuda(cudaStreamSynchronize(ctx.compute),
          "CUDA spectral multiply completion") ||
        check_cuda(cudaStreamSynchronize(ctx.transfer),
          "CUDA packed product error completion"))
      return 1;
    int error = 0;
    std::memcpy(&error, packed.host_error(), sizeof(error));
    if (error)
      return spectral_cuda_failure("CUDA packed ID or weight overflow");
    packed.product_open = false;
    packed.frame_valid = false;
    packed.host_pending = false;
    return 0;
  }
#endif
  return check_cuda(cudaStreamSynchronize(ctx.compute),
    "CUDA spectral multiply completion");
}

template <int Width, bool Ritz>
static int spectral_cuda_reduce(MassiveSpectralCudaContext& ctx,
    const float* basis, double* sums) {
  const auto groups = std::min((ctx.vertices - 1) / 128 + 1,
                               kSpectralPartials / 4);
  const int cols = ctx.block + (Ritz ? 0 : 1);
  const int count = cols * (cols + 1) / 2;
  auto* totals = ctx.scratch + kSpectralMoments * kSpectralPartials;
  spectral_cuda_moments<Width, Ritz><<<groups, 128, 0, ctx.compute>>>(
    basis, Ritz ? ctx.output : ctx.trivial, ctx.vertices, ctx.block,
    ctx.scratch);
  if (check_cuda(cudaGetLastError(), "CUDA spectral partial moments"))
    return 1;
  spectral_cuda_sum_moments<<<count, 256, 0, ctx.compute>>>(
    ctx.scratch, groups * 4, totals);
  return check_cuda(cudaGetLastError(), "CUDA spectral moment reduction") ||
    check_cuda(cudaMemcpyAsync(sums, totals, count * sizeof(double),
      cudaMemcpyDeviceToHost, ctx.compute), "CUDA spectral moments") ||
    check_cuda(cudaStreamSynchronize(ctx.compute),
      "CUDA spectral moments completion");
}

static int spectral_cholesky(const double* gram, int block, float* inverse) {
  double upper[81]{};
  double max_diagonal = 0.0;
  for (int col = 0; col < block; ++col)
    max_diagonal = std::max(max_diagonal, double(gram[col * block + col]));
  for (int col = 0; col < block; ++col) {
    for (int row = 0; row <= col; ++row) {
      double value = gram[row * block + col];
      for (int k = 0; k < row; ++k)
        value -= upper[k * block + row] * upper[k * block + col];
      if (row == col) {
        if (!std::isfinite(value) ||
            value <= std::max(1e-20, 1e-7 * max_diagonal)) return col;
        upper[row * block + col] = std::sqrt(value);
      } else {
        upper[row * block + col] = value / upper[row * block + row];
      }
    }
  }
  for (int col = 0; col < block; ++col) {
    for (int row = col; row >= 0; --row) {
      double value = row == col ? 1.0 : 0.0;
      for (int k = row + 1; k <= col; ++k)
        value -= upper[row * block + k] * inverse[k * block + col];
      inverse[row * block + col] = value / upper[row * block + row];
    }
  }
  return -1;
}

template <int Width>
static int spectral_cuda_qr(MassiveSpectralCudaContext& ctx, bool advance) {
  auto* basis = advance ? ctx.output : ctx.input;
  const auto rows = ctx.vertices, block = ctx.block;
  const auto blocks = (rows - 1) / 256 + 1;
  for (int attempt = 0; attempt <= block; ++attempt) {
    double sums[kSpectralMoments];
    if (spectral_cuda_reduce<Width, false>(ctx, basis, sums)) return 1;
    if (!(sums[0] > 0) || !std::isfinite(sums[0]))
      return spectral_cuda_failure("Invalid CUDA spectral trivial norm");
    // Project with the measured norm of the float32 direction. The Gram
    // of the projected basis is X'X - (X'u)(u'X)/(u'u).
    double gram[81];
    float coefficients[90]{};
    for (int j = 0; j < block; ++j) {
      const auto base = (j + 1) * (j + 2) / 2;
      const auto dot = sums[base] / sums[0];
      coefficients[j] = static_cast<float>(dot);
      for (int i = 0; i <= j; ++i)
        gram[i * block + j] = sums[base + i + 1] -
          dot * sums[(i + 1) * (i + 2) / 2];
    }
    const auto failed = spectral_cholesky(gram, block, coefficients + block);
    if (failed < 0) {
      if (check_cuda(cudaMemcpyAsync(ctx.small, coefficients,
          (block + block * block) * sizeof(float), cudaMemcpyHostToDevice,
          ctx.compute), "CUDA spectral QR coefficients")) return 1;
      spectral_cuda_basis_transform<Width><<<blocks, 256, 0, ctx.compute>>>(
        basis, ctx.trivial, ctx.small, rows, block);
      if (check_cuda(cudaGetLastError(), "CUDA spectral normalize basis") ||
          check_cuda(cudaStreamSynchronize(ctx.compute),
            "CUDA spectral normalize completion")) return 1;
      if (advance) std::swap(ctx.input, ctx.output);
      return 0;
    }
    const auto seed = ctx.seed + ++ctx.repairs * 0x85ebca6bu;
    spectral_cuda_repair<<<blocks, 256, 0, ctx.compute>>>(
      basis, rows, block, failed, seed);
    if (check_cuda(cudaGetLastError(), "CUDA spectral rank repair")) return 1;
  }
  set_embedding_error("CUDA spectral basis lost rank");
  return 1;
}

extern "C" int fastembedr_massive_spectral_cuda_orthogonalize(
    void* raw, bool advance) {
  auto& ctx = *static_cast<MassiveSpectralCudaContext*>(raw);
#ifdef FASTEMBEDR_HAS_ORDERED_SPECTRAL
  if (ctx.packed && ctx.packed->product_open)
    return spectral_cuda_failure("CUDA packed product was not verified");
#endif
  return ctx.block == 8 ? spectral_cuda_qr<8>(ctx, advance) :
    spectral_cuda_qr<9>(ctx, advance);
}

extern "C" int fastembedr_massive_spectral_cuda_ritz(
    void* raw, double* matrix) {
  auto& ctx = *static_cast<MassiveSpectralCudaContext*>(raw);
#ifdef FASTEMBEDR_HAS_ORDERED_SPECTRAL
  if (ctx.packed && ctx.packed->product_open)
    return spectral_cuda_failure("CUDA packed product was not verified");
#endif
  double sums[kSpectralMoments];
  const auto b = ctx.block;
  if (b == 8 ? spectral_cuda_reduce<8, true>(ctx, ctx.input, sums) :
               spectral_cuda_reduce<9, true>(ctx, ctx.input, sums)) return 1;
  for (int i = 0; i < b; ++i) {
    for (int j = 0; j <= i; ++j) {
      const double value = sums[i * (i + 1) / 2 + j];
      if (!std::isfinite(value))
        return spectral_cuda_failure("Invalid CUDA spectral Ritz product");
      matrix[j * b + i] = value;
    }
  }
  return 0;
}

extern "C" unsigned int fastembedr_massive_spectral_cuda_repairs(
    void* raw, const unsigned int* restore) {
  auto& ctx = *static_cast<MassiveSpectralCudaContext*>(raw);
  if (restore) ctx.repairs = *restore;
  return ctx.repairs;
}

// One reciprocal tile, retained across all CSR batches that intersect it.
// The radix sort is stable: incoming cells precede the diagonal, then
// outgoing cells. The two copies of a diagonal pair preserve input order.
struct UmapPairTile {
  using Key = std::uint16_t;
  using Value = std::uint64_t;
  unsigned char* storage = nullptr;
  int* ends = nullptr;
  Key* keys[2]{};
  Value* values[2]{};
  Key* heads = nullptr;
  Value* sorted = nullptr;
  std::size_t scratch = 0;
  int capacity = 0, size = 0;
  ~UmapPairTile() { if (storage) cudaFree(storage); }
};

// A copy releases the host slot. Scheduled tiles also expand and sort on
// the transfer stream. Only the ordered update stream releases their device
// slot. Ordinary CSR slices still consume the shared sort on that stream.
struct UmapPairPipeline {
  CudaStreamOwner transfer;
  cudaEvent_t copied[2]{}, consumed[2]{}, rows_copied[kUmapPairRowPages]{};
  std::uint64_t* host = nullptr;
  std::uint64_t* device = nullptr;
  std::size_t stride = 0;
  int page = 0;
  int due_tile[2]{-1, -1};
  bool filling[2]{};
  cudaEvent_t ready = nullptr;
  const std::uint64_t* due_values[2]{};

  ~UmapPairPipeline() {
    if (transfer.get()) {
      cudaStreamSynchronize(transfer.get());
      cudaStreamSynchronize(nullptr);
    }
    for (auto e : copied) if (e) cudaEventDestroy(e);
    for (auto e : consumed) if (e) cudaEventDestroy(e);
    for (auto e : rows_copied) if (e) cudaEventDestroy(e);
    if (ready) cudaEventDestroy(ready);
    if (device) cudaFree(device);
    if (host) cudaFreeHost(host);
  }

  // A short row table accompanies each logical batch. Keep the device
  // table ordered with the updates and wait only when recycling a page.
  int send_rows(int* dst, const int* src, std::size_t bytes) {
    auto* base = reinterpret_cast<int*>(host + 2 * stride);
    auto* ptr = base + page * kUmapPairPageRows;
    const auto ready = rows_copied[page];
    page = (page + 1) % kUmapPairRowPages;
    if (check_cuda(cudaEventSynchronize(ready), "UMAP row page reuse"))
      return 1;
    std::memcpy(ptr, src, bytes);
    return check_cuda(cudaMemcpyAsync(dst, ptr, bytes,
        cudaMemcpyHostToDevice, nullptr), "UMAP row page upload") ||
      check_cuda(cudaEventRecord(ready, nullptr), "UMAP row page copied");
  }
};

struct MassiveUmapCudaContext {
  UmapPairTile pairs;
  std::unique_ptr<UmapPairPipeline> pipeline;
  int vertices = 0;
  int dimensions = 2;
  int capacity = 0;
  EmbedParams params{};
  float* layout = nullptr;
  int* heads = nullptr;
  int* tails = nullptr;
  float* weights = nullptr;
  float* periods = nullptr;
  int* graph_cache = nullptr;
  std::size_t cache_capacity = 0;
  bool csr_cache = false;
  int hot_rows = 0;
  float hot_threshold = 0.0f;
  std::uint64_t hot_count = 0;
  int corner = 0;
  std::uint64_t* triangle = nullptr;
  std::uint64_t cells = 0, records = 0, filled = 0;
  std::size_t edges_uploaded = 0;
  std::vector<int> cached_batches;
};

// Keep row keys in 16 bits. The upper word stores the exact weight,
// or a negative sample-count sentinel for a preselected cold edge.
__global__ void umap_pair_expand(const std::uint64_t* words,
    const int* ends, int cells, int tile, int records, int sent, int corner,
    const std::uint64_t* triangle, std::uint64_t prefix,
    std::uint16_t* keys, std::uint64_t* values, bool compact) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= records) return;
  int lo = 0, hi = cells;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (ends[mid] <= j) lo = mid + 1;
    else hi = mid;
  }
  std::uint64_t word;
  if (compact) {
    const auto* ids = reinterpret_cast<const unsigned*>(words);
    const auto* counts = reinterpret_cast<const unsigned char*>(ids + sent);
    const auto bits = __float_as_uint(-1.0f - float(counts[j]));
    word = (std::uint64_t(bits) << 32) | ids[j];
  } else if (j < sent) {
    word = words[j];
  } else {
    const int row = min(tile, lo) - corner;
    const int cell = row * (2 * (cells - corner) - row + 1) / 2 +
      abs(tile - lo);
    const auto from = triangle[cell] - triangle[0];
    word = triangle[prefix + from + (j - ends[lo - 1])];
  }
  const auto weight = word & 0xffffffff00000000ULL;
  const auto a = static_cast<unsigned>(word & 65535);
  const auto b = static_cast<unsigned>((word >> 16) & 65535);
  const unsigned base = (static_cast<unsigned>(lo) << 16) + 1;
  const int start = tile ? ends[tile - 1] : 0;
  if (lo < tile) {
    keys[j] = b;
    values[j] = weight | (base + a);
  } else if (lo == tile) {
    const int out = 2 * j - start;
    keys[out] = a;
    values[out] = weight | (base + b);
    keys[out + 1] = b;
    values[out + 1] = weight | (base + a);
  } else {
    const int out = j + ends[tile] - start;
    keys[out] = a;
    values[out] = weight | (base + b);
  }
}

__global__ void umap_pair_split(const std::uint64_t* values, int n,
    int* targets, float* weights) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  const auto word = values[j];
  targets[j] = static_cast<int>(static_cast<unsigned>(word));
  weights[j] = __uint_as_float(static_cast<unsigned>(word >> 32));
}

extern "C" int fastembedr_umap_pairs_begin(
    void* raw, int capacity, std::uint64_t edges, double limit,
    double host_room, std::size_t* bytes) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  if (!ctx || !bytes || capacity <= 0 || ctx->pairs.storage) return 1;
  *bytes = 0;
  // Retain expanded edges when the small host remainder fits in the
  // same space as the two pinned transfer slots. For larger spills,
  // cache reciprocal pairs and expand both directions on the GPU.
  const double occupied = 4. * ctx->vertices * ctx->dimensions +
    16. * ctx->capacity;
  std::size_t free = 0, total = 0;
  if (check_cuda(cudaMemGetInfo(&free, &total), "CUDA graph replay room"))
    return 1;
  const auto held = umap_csr_cache_edges(edges, ctx->capacity, occupied,
                                         limit, free);
  const auto spill = edges - held;
  if (!spill || (spill <= 2ull * capacity && 8. * spill <= host_room))
    return 0;
  using Key = UmapPairTile::Key;
  using Value = UmapPairTile::Value;
  auto& s = ctx->pairs;
  cub::DoubleBuffer<Key> keys(nullptr, nullptr);
  cub::DoubleBuffer<Value> values(nullptr, nullptr);
  if (check_cuda(cub::DeviceRadixSort::SortPairs(nullptr, s.scratch,
        keys, values, capacity, 0, 16), "CUDA pair sort size")) return 1;
  s.scratch = (s.scratch + 255) / 256 * 256;
  const auto cells = (ctx->vertices - 1) / 65536 + 1;
  const auto need = s.scratch + 20ull * capacity + 4ull * cells;
  const auto room = std::min(limit - occupied, static_cast<double>(free));
  if (room < need + 256. * 1024 * 1024 ||
      (held && !umap_csr_cache_edges(edges, ctx->capacity,
        occupied + need, limit, free - need))) return 0;
  if (check_cuda(cudaMalloc(&s.storage, need), "CUDA pair sort tile"))
    return 1;
  s.capacity = capacity;
  s.values[0] = reinterpret_cast<Value*>(s.storage + s.scratch);
  s.values[1] = s.values[0] + capacity;
  s.keys[0] = reinterpret_cast<Key*>(s.values[1] + capacity);
  s.keys[1] = s.keys[0] + capacity;
  s.ends = reinterpret_cast<int*>(s.keys[1] + capacity);
  *bytes = need;
  return 0;
}

extern "C" int fastembedr_umap_pairs_pipeline(
    void* raw, double host_room, double device_room,
    std::size_t* host_bytes, std::size_t* device_bytes) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  if (!ctx || !host_bytes || !device_bytes ||
      ctx->pipeline || ctx->graph_cache) return 1;
  *host_bytes = *device_bytes = 0;
  const int cells = (ctx->vertices - 1) / 65536 + 1;
  // Align the record payload after the cell boundaries in each slot.
  // With a complete CSR cache only the small row-end table still moves.
  // Reuse the same pinned pages without allocating any pair payload.
  const std::size_t stride = ctx->pairs.storage ?
    std::size_t(ctx->pairs.capacity) + (cells + 1) / 2 + kUmapDueTileRows : 0;
  const auto gpu = 2 * stride * sizeof(std::uint64_t);
  const auto ram = gpu + sizeof(int) * kUmapPairRowPages * kUmapPairPageRows;
  const double minimum = gpu + 256. * 1024 * 1024 + 8. * ctx->capacity;
  if (!(host_room >= ram && device_room >= minimum)) return 0;
  std::size_t free = 0, total = 0;
  if (check_cuda(cudaMemGetInfo(&free, &total), "UMAP transfer room"))
    return 1;
  if (free < minimum) return 0;
  auto p = std::make_unique<UmapPairPipeline>();
  p->stride = stride;
  auto status = cudaMallocHost(&p->host, ram);
  if (status == cudaSuccess && gpu) status = cudaMalloc(&p->device, gpu);
  if (status == cudaErrorMemoryAllocation) {
    cudaGetLastError();
    return 0;
  }
  if (check_cuda(status, "UMAP transfer buffers") || p->transfer.init())
    return 1;
  const auto create = [](cudaEvent_t& event) {
    return check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                      "UMAP transfer event");
  };
  for (auto& e : p->copied) if (create(e)) return 1;
  for (auto& e : p->consumed) if (create(e)) return 1;
  for (auto& e : p->rows_copied) if (create(e)) return 1;
  if (stride && create(p->ready)) return 1;
  ctx->pipeline = std::move(p);
  *host_bytes = ram;
  *device_bytes = gpu;
  return 0;
}

extern "C" int fastembedr_umap_pairs_acquire(
    void* raw, int slot, int** ends, std::uint64_t** words) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  if (!ctx || !ctx->pipeline || !ctx->pipeline->stride ||
      slot < 0 || slot > 1 || !ends || !words)
    return 1;
  auto& p = *ctx->pipeline;
  if (check_cuda(cudaEventSynchronize(p.copied[slot]), "UMAP slot reuse"))
    return 1;
  const int cells = (ctx->vertices - 1) / 65536 + 1;
  *words = p.host + slot * p.stride + (cells + 1) / 2;
  *ends = reinterpret_cast<int*>(*words) - cells;
  return 0;
}

// Keep frequently sampled directed edges on the device. The cache starts
// with one cumulative uint64 end per row, followed by lossless records.
extern "C" int fastembedr_umap_hot_store(
    void* raw, int first, int rows, const std::uint64_t* offsets,
    float threshold, std::uint64_t* stored) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  if (!ctx || !ctx->pipeline || !ctx->pipeline->stride ||
      ctx->dimensions != 2 || !ctx->csr_cache || !ctx->graph_cache ||
      ctx->triangle || ctx->edges_uploaded || !offsets || !stored ||
      first != ctx->hot_rows || rows < 1 || rows > kUmapDueTileRows ||
      rows > ctx->vertices - first || offsets[rows - 1] < ctx->hot_count ||
      offsets[rows - 1] - ctx->hot_count > ctx->pairs.capacity ||
      !(threshold >= 0.0f) || !std::isfinite(threshold) ||
      (first && threshold != ctx->hot_threshold) ||
      ctx->cache_capacity < static_cast<std::size_t>(ctx->vertices)) {
    set_embedding_error("Invalid CUDA UMAP hot graph batch");
    return 1;
  }
  const auto used = offsets[rows - 1] - ctx->hot_count;
  const auto* packed = offsets + rows;
  if (offsets[rows - 1] > ctx->cache_capacity - ctx->vertices) {
    set_embedding_error("CUDA UMAP hot graph exceeds the cache");
    return 1;
  }
  auto* cache = reinterpret_cast<std::uint64_t*>(ctx->graph_cache);
  if (check_cuda(cudaMemcpy(cache + first, offsets, 8ull * rows,
        cudaMemcpyHostToDevice), "UMAP hot row ends") ||
      (used && check_cuda(cudaMemcpy(cache + ctx->vertices + ctx->hot_count,
        packed, 8ull * used, cudaMemcpyHostToDevice), "UMAP hot edges")))
    return 1;
  ctx->hot_rows += rows;
  ctx->hot_threshold = threshold;
  *stored = ctx->hot_count += used;
  return 0;
}

static UmapPairPipeline* umap_due_slot(void* raw, int slot) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  if (!ctx || ctx->hot_rows != ctx->vertices || slot < 0 || slot > 1)
    return nullptr;
  return ctx->pipeline.get();
}

// Equal keys are consecutive. Each transition owns the intervening
// empty rows as well. Include both sentinels and an empty tile.
__global__ void umap_cold_ends(const std::uint16_t* keys, int count,
                               int* ends) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i > count) return;
  const int begin = i ? keys[i - 1] : 0;
  const int end = i == count ? kUmapDueTileRows : int(keys[i]);
  for (int row = begin; row < end; ++row) ends[row] = i;
}

extern "C" int fastembedr_umap_due_buffer(
    void* raw, int slot, int** ends, std::uint64_t** words) {
  auto* p = umap_due_slot(raw, slot);
  if (!p || p->filling[slot] || p->due_tile[slot] >= 0 ||
      fastembedr_umap_pairs_acquire(raw, slot, ends, words)) return 1;
  p->filling[slot] = true;
  return 0;
}

extern "C" int fastembedr_umap_due_upload(
    void* raw, int slot, int tile, int count) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  auto* p = umap_due_slot(raw, slot);
  if (!p || !p->filling[slot] || tile < 0 ||
      tile > (ctx->vertices - 1) / kUmapDueTileRows ||
      count < 0 || count > ctx->pairs.capacity) return 1;
  const int cells = (ctx->vertices - 1) / kUmapDueTileRows + 1;
  auto* words = p->host + slot * p->stride + (cells + 1) / 2;
  auto* ends = reinterpret_cast<int*>(words) - cells;
  const int records = ends[cells - 1];
  if (count) {
    if (fastembedr_umap_pairs_decode(raw, tile, count, records, records,
          ends, words)) return 1;
  } else if (records || ends[0] < 0 || !std::is_sorted(ends, ends + cells)) {
    return 1;
  }
  auto* out = reinterpret_cast<int*>(p->device + slot * p->stride);
  const auto stream = p->transfer.get();
  if (count) {
    umap_cold_ends<<<count / 256 + 1, 256, 0, stream>>>(
      ctx->pairs.heads, count, out);
    if (check_cuda(cudaGetLastError(), "CUDA UMAP due row ends")) return 1;
  } else {
    // Empty tiles skip the upload, but still reuse the row boundaries.
    if (check_cuda(cudaStreamWaitEvent(stream, p->consumed[slot], 0),
          "UMAP empty slot reuse") ||
        check_cuda(cudaMemsetAsync(out, 0, 4ull * kUmapDueTileRows, stream),
          "UMAP empty row ends")) return 1;
  }
  if (check_cuda(cudaEventRecord(p->ready, stream), "UMAP ordered tile") ||
      check_cuda(cudaStreamWaitEvent(nullptr, p->ready, 0),
        "UMAP wait for ordered tile")) return 1;
  p->due_values[slot] = count ? ctx->pairs.sorted : ctx->pairs.values[slot];
  p->due_tile[slot] = tile;
  p->filling[slot] = false;
  return 0;
}

// Find the kth target without decoding either row. The search interval
// contains at most min(na, nb) + 1 splits of the first k targets.
// Only the low 32 bits are keys. Upper weight bits stay unchanged.
static __host__ __device__ __forceinline__ std::uint64_t umap_due_rank(
    const std::uint64_t* a, int na, const std::uint64_t* b, int nb, int k) {
  if (!nb) return a[k];
  if (!na) return b[k];
  int lo = k > nb ? k - nb : 0, hi = k < na ? k : na;
  while (lo < hi) {
    const int i = lo + (hi - lo) / 2;
    if (unsigned(a[i]) <= unsigned(b[k - i - 1])) lo = i + 1;
    else hi = i;
  }
  const int j = k - lo;
  return j == nb || (lo < na && unsigned(a[lo]) <= unsigned(b[j])) ?
    a[lo] : b[j];
}

__global__ void umap_due_kernel(float* layout, const std::uint64_t* hot,
    const int* ends, const std::uint64_t* cold, int first, int rows,
    EmbedParams p,
    unsigned epoch, float cutoff, unsigned shift) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> shift;
  if (row >= rows) return;
  const int head = first + row, local = head % kUmapDueTileRows;
  const auto h = head ? hot[head - 1] : 0;
  const int c = local ? ends[local - 1] : 0;
  const int na = static_cast<int>(hot[head] - h), nb = ends[local] - c;
  const auto* a = hot + p.n + h;
  const auto* b = cold + c;
  // Keep long rows bounded in either phase. Lanes in each row wait
  // for its preceding moves before reading the source position again.
  const int width = 1 << shift;
  const int group = na + nb > warpSize ? 8 : width;
  const int lane = threadIdx.x & (width - 1);
  const auto mask = (0xffffffffu >> (32 - width)) <<
    ((threadIdx.x & 31) - lane);
  for (int start = 0; start < na + nb; start += group) {
    if (lane < group && start + lane < na + nb) {
      const auto word = umap_due_rank(a, na, b, nb, start + lane);
      const int id = static_cast<int>(static_cast<unsigned>(word));
      const float w = __uint_as_float(static_cast<unsigned>(word >> 32));
      umap_edge_2d<true, false, true>(
        layout, head, 0, &id, &w, nullptr, p, epoch, cutoff);
    }
    if (start + group < na + nb) __syncwarp(mask);
  }
}

extern "C" int fastembedr_umap_due_step(
    void* raw, int slot, int first, int rows, int epoch, float cutoff) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  auto* p = umap_due_slot(raw, slot);
  if (!p || first < 0 || rows < 1 || rows > ctx->vertices - first ||
      first / kUmapDueTileRows != p->due_tile[slot] ||
      rows > kUmapDueTileRows - first % kUmapDueTileRows ||
      epoch < 0 || epoch >= ctx->params.n_epochs ||
      !std::isfinite(cutoff) || cutoff < 0.0f) return 1;
  // Preserve the full warp for coarse moves. Refine in groups of
  // eight once the clipped per-axis move cannot exceed one unit.
  const auto& params = ctx->params;
  const float alpha = params.learning_rate *
    (1.0f - static_cast<float>(epoch) / params.n_epochs);
  const unsigned shift = 4.0f * alpha <= 1.0f ? 3 : 5;
  const int batch = 256 >> shift;
  umap_due_kernel<<<(rows + batch - 1) / batch, 256>>>(ctx->layout,
    reinterpret_cast<const std::uint64_t*>(ctx->graph_cache),
    reinterpret_cast<const int*>(p->device + slot * p->stride),
    p->due_values[slot], first, rows, params, epoch, cutoff, shift);
  if (check_cuda(cudaGetLastError(), "CUDA scheduled UMAP row step")) return 1;
  const int end = first + rows;
  if (end < ctx->vertices && end % kUmapDueTileRows) return 0;
  p->due_tile[slot] = -1;
  return check_cuda(cudaEventRecord(p->consumed[slot], nullptr),
                    "CUDA scheduled UMAP tile consumed");
}

extern "C" int fastembedr_umap_pairs_reserve(void* raw, int first,
    const std::uint64_t* offsets, std::uint64_t length) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  if (!ctx || !ctx->csr_cache || !ctx->graph_cache || !ctx->pairs.storage ||
      !offsets || first < 1 || ctx->triangle || !length) return 1;
  const auto side = (ctx->vertices - 1) / 65536 + 1 - first;
  if (side < 1 || length != std::uint64_t(side) * (side + 1) / 2 + 1)
    return 1;
  const auto records = offsets[length - 1] - offsets[0];
  if (length >= ctx->cache_capacity ||
      records >= ctx->cache_capacity - length) return 1;
  ctx->cache_capacity -= length + records;
  ctx->triangle = reinterpret_cast<std::uint64_t*>(ctx->graph_cache) +
    ctx->cache_capacity;
  ctx->corner = first;
  ctx->cells = length;
  ctx->records = records;
  return check_cuda(cudaMemcpy(ctx->triangle, offsets, 8 * length,
      cudaMemcpyHostToDevice), "UMAP pair directory");
}

extern "C" int fastembedr_umap_pairs_fill(void* raw, std::uint64_t start,
    std::uint64_t count, const void* data) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  if (!ctx || !ctx->triangle || !data || start != ctx->filled ||
      count > ctx->records - start) return 1;
  ctx->filled += count;
  return check_cuda(cudaMemcpy(ctx->triangle + ctx->cells + start,
      data, 8 * count, cudaMemcpyHostToDevice), "UMAP pair records");
}

extern "C" int fastembedr_umap_pairs_decode(
    void* raw, int tile, int size, int records, int sent, const int* ends,
    const std::uint64_t* words) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  if (!ctx || !ends || !words || records < 1 || records > size) return 1;
  auto& s = ctx->pairs;
  const int cells = (ctx->vertices - 1) / 65536 + 1;
  if (size > s.capacity || tile < 0 || tile >= cells || ends[0] < 0 ||
      records != ends[cells - 1] || !std::is_sorted(ends, ends + cells) ||
      ctx->filled != ctx->records ||
      sent != (ctx->triangle && tile >= ctx->corner ?
        ends[ctx->corner - 1] : records) ||
      ends[tile] - (tile ? ends[tile - 1] : 0) != size - records) {
    set_embedding_error("Invalid CUDA reciprocal tile");
    return 1;
  }
  auto* input = s.values[1];
  auto* primary = s.values[0];
  auto* alternate = s.values[1];
  auto* boundaries = s.ends;
  cudaStream_t decode = nullptr;
  cudaEvent_t consumed = nullptr;
  bool compact = false;
  if (ctx->pipeline) {
    auto& p = *ctx->pipeline;
    const auto* first = p.host + (cells + 1) / 2;
    const int slot = words == first ? 0 : 1;
    const auto& prm = ctx->params;
    compact = p.filling[slot] && umap_short_due(ctx->hot_threshold,
      prm.max_weight, prm.negative_sample_rate, prm.n_epochs);
    if (compact && (sent != records || prm.objective != 0)) return 1;
    if (words != first + slot * p.stride ||
        ends != reinterpret_cast<const int*>(words) - cells) {
      set_embedding_error("Unexpected CUDA pair upload slot");
      return 1;
    }
    input = p.device + slot * p.stride + (cells + 1) / 2;
    boundaries = reinterpret_cast<int*>(input) - cells;
    const auto stream = p.transfer.get();
    const auto copied = p.copied[slot];
    consumed = p.consumed[slot];
    if (check_cuda(cudaStreamWaitEvent(stream, consumed, 0),
          "UMAP wait for expansion") ||
        check_cuda(cudaMemcpyAsync(boundaries, ends,
          4ull * cells + (compact ? 5ull : 8ull) * sent,
          cudaMemcpyHostToDevice, stream),
          "UMAP tile upload") ||
        check_cuda(cudaEventRecord(copied, stream), "UMAP tile copied"))
      return 1;
    if (p.filling[slot]) {
      // Expansion consumes the upload before CUB reuses its slot. The
      // row-end region is disjoint from both possible sorted outputs.
      decode = stream;
      primary = s.values[slot];
      alternate = p.device + slot * p.stride + kUmapDueTileRows;
      consumed = nullptr;
    } else if (check_cuda(cudaStreamWaitEvent(nullptr, copied, 0),
                 "UMAP wait for tile")) return 1;
  } else if (check_cuda(cudaMemcpy(boundaries, ends, 4ull * cells,
               cudaMemcpyHostToDevice), "CUDA pair boundaries") ||
             check_cuda(cudaMemcpy(input, words, 8ull * sent,
               cudaMemcpyHostToDevice), "CUDA pair records")) return 1;
  umap_pair_expand<<<(records + 255) / 256, 256, 0, decode>>>(input,
    boundaries, cells, tile, records, sent, ctx->corner, ctx->triangle,
    ctx->cells, s.keys[0], primary, compact);
  cub::DoubleBuffer<UmapPairTile::Key> keys(s.keys[0], s.keys[1]);
  cub::DoubleBuffer<UmapPairTile::Value> values(primary, alternate);
  auto scratch = s.scratch;
  if (check_cuda(cudaGetLastError(), "CUDA pair expansion") ||
      (consumed && check_cuda(cudaEventRecord(consumed, nullptr),
        "UMAP tile consumed")) ||
      check_cuda(cub::DeviceRadixSort::SortPairs(s.storage, scratch, keys,
        values, size, 0, 16, decode), "CUDA stable pair sort")) return 1;
  s.size = size;
  s.sorted = values.Current();
  s.heads = keys.Current();
  return 0;
}

extern "C" int fastembedr_umap_pairs_slice(
    void* raw, int from, int count, int dest) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  if (!ctx || !ctx->pairs.sorted || from < 0 || dest < 0 || count < 1 ||
      count > ctx->pairs.size - from || count > ctx->capacity - dest) {
    set_embedding_error("Invalid CUDA reciprocal tile slice");
    return 1;
  }
  umap_pair_split<<<(count + 255) / 256, 256>>>(
    ctx->pairs.sorted + from, count, ctx->tails + dest,
    ctx->weights + dest);
  return check_cuda(cudaGetLastError(), "CUDA pair slice");
}

extern "C" void fastembedr_massive_umap_cuda_destroy(void* raw) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  if (ctx == nullptr) return;
  ctx->pipeline.reset();
  if (ctx->layout != nullptr) cudaFree(ctx->layout);
  if (ctx->heads != nullptr) cudaFree(ctx->heads);
  if (ctx->tails != nullptr) cudaFree(ctx->tails);
  if (ctx->weights != nullptr) cudaFree(ctx->weights);
  if (ctx->periods != nullptr) cudaFree(ctx->periods);
  if (ctx->graph_cache != nullptr) cudaFree(ctx->graph_cache);
  delete ctx;
}

static void* create_massive_umap_cuda(
    int vertices, int dimensions, int edge_capacity,
    int epochs, int negatives,
    float learning_rate, float a, float b, float repulsion,
    float max_weight, unsigned int seed, int managed_layout,
    float** initial_layout, bool separate_staging = false) {
  embedding_last_error.clear();
  if (vertices < 2 || (dimensions != 2 && dimensions != 3) ||
      edge_capacity < 1 || epochs < 1 ||
      (managed_layout != 0 && managed_layout != 1) ||
      negatives < 0 || !(learning_rate > 0.0f) ||
      !(repulsion > 0.0f) || !(max_weight > 0.0f) ||
      !std::isfinite(learning_rate) || !std::isfinite(repulsion) ||
      !std::isfinite(max_weight) || !std::isfinite(a) || !std::isfinite(b)) {
    set_embedding_error("invalid massive CUDA UMAP settings");
    return nullptr;
  }
  const auto layout_bytes = static_cast<std::size_t>(vertices) *
    static_cast<std::size_t>(dimensions) * sizeof(float);
  const auto edge_bytes = static_cast<std::size_t>(edge_capacity) *
    (2u * sizeof(int) + 2u * sizeof(float));
  if (managed_layout != 0) {
    int device = -1;
    int concurrent = 0;
    if (check_cuda(cudaGetDevice(&device),
          "cudaGetDevice(massive UMAP)") ||
        check_cuda(cudaDeviceGetAttribute(&concurrent,
          cudaDevAttrConcurrentManagedAccess, device),
          "cudaDeviceGetAttribute(concurrent managed access)")) {
      return nullptr;
    }
    if (concurrent == 0) {
      set_embedding_error(
        "CUDA device does not support managed-memory oversubscription");
      return nullptr;
    }
  }
  const auto device_bytes = (separate_staging ? 0u : edge_bytes) +
    (managed_layout == 0 && !initial_layout ? layout_bytes : 0);
  if (check_embedding_memory_available(device_bytes,
      "massive CUDA UMAP allocation")) return nullptr;
  auto* ctx = new MassiveUmapCudaContext();
  ctx->vertices = vertices;
  ctx->dimensions = dimensions;
  ctx->capacity = edge_capacity;
  ctx->params = {vertices, 0, epochs, negatives, 0, seed,
    learning_rate, a, b, max_weight, repulsion};
  const auto alloc = [&](void** address, std::size_t bytes) {
    return check_cuda(cudaMalloc(address, bytes),
      "cudaMalloc(massive UMAP)");
  };
  int layout_status = 0;
  if (initial_layout) {
    ctx->layout = std::exchange(*initial_layout, nullptr);
  } else if (managed_layout != 0) {
    layout_status = check_cuda(cudaMallocManaged(
      reinterpret_cast<void**>(&ctx->layout), layout_bytes),
      "cudaMallocManaged(massive UMAP layout)");
  } else {
    layout_status = alloc(reinterpret_cast<void**>(&ctx->layout), layout_bytes);
  }
  // Coordinated optimizers use their own two staging slots per rank.
  if (separate_staging && !layout_status) return ctx;
  if (layout_status ||
      alloc(reinterpret_cast<void**>(&ctx->heads),
        static_cast<std::size_t>(edge_capacity) * sizeof(int)) ||
      alloc(reinterpret_cast<void**>(&ctx->tails),
        static_cast<std::size_t>(edge_capacity) * sizeof(int)) ||
      alloc(reinterpret_cast<void**>(&ctx->weights),
        static_cast<std::size_t>(edge_capacity) * sizeof(float)) ||
      alloc(reinterpret_cast<void**>(&ctx->periods),
        static_cast<std::size_t>(edge_capacity) * sizeof(float))) {
    fastembedr_massive_umap_cuda_destroy(ctx);
    return nullptr;
  }
  return ctx;
}

extern "C" void* fastembedr_massive_umap_cuda_create(
    int vertices, int dimensions, int edge_capacity,
    int epochs, int negatives,
    float learning_rate, float a, float b, float repulsion,
    float max_weight, unsigned int seed, int managed_layout) {
  return create_massive_umap_cuda(vertices, dimensions, edge_capacity, epochs,
    negatives, learning_rate, a, b, repulsion, max_weight, seed,
    managed_layout, nullptr);
}

extern "C" int fastembedr_massive_umap_cuda_upload(
    void* raw, int first, int rows, const float* layout) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  if (ctx == nullptr || layout == nullptr || first < 0 ||
      rows < 1 || first > ctx->vertices - rows) {
    set_embedding_error("invalid massive CUDA UMAP upload range");
    return 1;
  }
  return check_cuda(cudaMemcpy(ctx->layout +
    static_cast<std::size_t>(first) * ctx->dimensions, layout,
    static_cast<std::size_t>(rows) * ctx->dimensions * sizeof(float),
    cudaMemcpyHostToDevice), "cudaMemcpy(massive UMAP upload)");
}

// Cache only when the graph fits the admitted one-device budget.
extern "C" int fastembedr_massive_umap_cuda_cache_begin(
    void* raw, std::uint64_t edges, double memory_limit,
    std::uint64_t* csr_edges) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  if (ctx == nullptr || ctx->graph_cache != nullptr) {
    set_embedding_error("invalid CUDA UMAP graph cache request");
    return -1;
  }
  constexpr auto edge_bytes = 2 * sizeof(int) + 2 * sizeof(float);
  constexpr auto reserve = 64u * 1024u * 1024u;
  if (edges == 0 || edges > SIZE_MAX / edge_bytes) return 0;
  const double occupied = static_cast<double>(ctx->vertices) *
    ctx->dimensions * sizeof(float) + ctx->capacity * double(edge_bytes);
  std::size_t free = 0, total = 0;
  if (check_cuda(cudaMemGetInfo(&free, &total),
        "cudaMemGetInfo(file-backed UMAP graph cache)")) return -1;
  if (csr_edges) {
    *csr_edges = umap_csr_cache_edges(edges, ctx->capacity, occupied,
                                     memory_limit, free);
    if (!*csr_edges) return 0;
    edges = *csr_edges;
  }
  const auto bytes = static_cast<std::size_t>(edges) *
    (csr_edges ? sizeof(int) + sizeof(float) : edge_bytes);
  if (bytes > memory_limit - occupied || bytes > double(free) - reserve)
    return 0;
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&ctx->graph_cache),
        bytes), "cudaMalloc(file-backed UMAP graph cache)")) return -1;
  ctx->cache_capacity = static_cast<std::size_t>(edges);
  ctx->csr_cache = csr_edges != nullptr;
  return 1;
}

template <bool csr = false>
int massive_umap_cuda_launch(MassiveUmapCudaContext* ctx,
    const int* heads, const int* tails, const float* weights,
    const float* periods, int edges, int epoch, float min_weight = 0.0f) {
  const int blocks = (edges - 1) / 256 + 1;
  if (ctx->dimensions == 3) {
    embed_epoch_coo_atomic_3d_kernel<csr><<<blocks, 256>>>(ctx->layout,
      heads, tails, weights, periods, ctx->params,
      static_cast<unsigned int>(epoch), edges, min_weight);
  } else {
    embed_epoch_coo_atomic_kernel<csr><<<blocks, 256>>>(ctx->layout,
      heads, tails, weights, periods, ctx->params,
      static_cast<unsigned int>(epoch), edges, min_weight);
  }
  return check_cuda(cudaGetLastError(), "massive CUDA UMAP edge kernel");
}

extern "C" int fastembedr_massive_umap_cuda_cache_replay(
    void* raw, int epoch) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  if (!ctx || !ctx->graph_cache || ctx->csr_cache ||
      ctx->cached_batches.empty() ||
      epoch < 1 || epoch >= ctx->params.n_epochs) {
    set_embedding_error("invalid CUDA UMAP graph cache replay");
    return 1;
  }
  const auto capacity = ctx->cache_capacity;
  const auto* heads = ctx->graph_cache;
  const auto* tails = heads + capacity;
  const auto* weights = reinterpret_cast<const float*>(tails + capacity);
  const auto* periods = weights + capacity;
  // Reuse the same batch boundaries as streaming, including RNG edge IDs.
  for (int count : ctx->cached_batches) {
    if (massive_umap_cuda_launch(ctx, heads, tails, weights,
          periods, count, epoch)) return 1;
    heads += count;
    tails += count;
    weights += count;
    periods += count;
  }
  return check_cuda(cudaDeviceSynchronize(),
    "massive CUDA UMAP graph cache synchronization");
}

extern "C" int fastembedr_massive_umap_cuda_step(
    void* raw, const int* heads, const int* tails,
    const float* weights, const float* periods, int edges, int epoch) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  if (ctx == nullptr || heads == nullptr || tails == nullptr ||
      weights == nullptr || periods == nullptr || edges < 1 ||
      edges > ctx->capacity || epoch < 0 ||
      epoch >= ctx->params.n_epochs) {
    set_embedding_error("invalid massive CUDA UMAP edge batch");
    return 1;
  }
  const auto items = static_cast<std::size_t>(edges);
  const auto bytes = items * sizeof(float);
  auto* d_heads = ctx->heads;
  auto* d_tails = ctx->tails;
  auto* d_weights = ctx->weights;
  auto* d_periods = ctx->periods;
  if (ctx->graph_cache && !ctx->csr_cache) {
    const auto capacity = ctx->cache_capacity;
    if (items > capacity - ctx->edges_uploaded) {
      set_embedding_error("file-backed CUDA UMAP exceeded its graph cache");
      return 1;
    }
    d_heads = ctx->graph_cache + ctx->edges_uploaded;
    d_tails = d_heads + capacity;
    d_weights = reinterpret_cast<float*>(d_tails + capacity);
    d_periods = d_weights + capacity;
  }
  if (check_cuda(cudaMemcpy(d_heads, heads, bytes, cudaMemcpyHostToDevice),
        "cudaMemcpy(massive UMAP heads)") ||
      check_cuda(cudaMemcpy(d_tails, tails, bytes, cudaMemcpyHostToDevice),
        "cudaMemcpy(massive UMAP tails)") ||
      check_cuda(cudaMemcpy(d_weights, weights, bytes, cudaMemcpyHostToDevice),
        "cudaMemcpy(massive UMAP weights)") ||
      check_cuda(cudaMemcpy(d_periods, periods, bytes, cudaMemcpyHostToDevice),
        "cudaMemcpy(massive UMAP periods)") ||
      massive_umap_cuda_launch(ctx, d_heads, d_tails, d_weights, d_periods,
        edges, epoch) ||
      check_cuda(cudaDeviceSynchronize(),
        "massive CUDA UMAP edge synchronization")) return 1;
  if (ctx->graph_cache && !ctx->csr_cache) {
    ctx->cached_batches.push_back(edges);
    ctx->edges_uploaded += items;
  }
  return 0;
}

template <typename Index, typename Row>
__global__ void massive_umap_expand_csr_heads(Index* heads,
    const int* ends, Row first, int rows, float* layout = nullptr,
    const int* tails = nullptr, const float* weights = nullptr,
    int dimensions = 2, EmbedParams p = {}, unsigned int epoch = 0,
    float min_weight = 0.0f) {
  constexpr int lanes = 32;
  const int lane = threadIdx.x % lanes;
  const auto row = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
  if (row >= static_cast<unsigned int>(rows)) return;
  const auto begin = static_cast<std::size_t>(row == 0 ? 0 : ends[row - 1]);
  const auto end = static_cast<std::size_t>(ends[row]);
  const auto head = static_cast<Index>(first + row);
  // Signed 32-bit CSR uses one warp per row. Work directly from the
  // row ends and refresh the coordinates once per group of 32 edges.
  // Wide CSR uses a separate kernel and still needs the explicit heads.
  if constexpr (std::is_signed_v<Index>) {
    for (auto i = begin + lane; i < end; i += lanes) {
      if (dimensions == 2) {
        umap_edge_2d<true>(layout, head, i, tails, weights, nullptr,
          p, epoch, min_weight);
      } else {
        umap_edge_3d<true>(layout, head, i, tails, weights, nullptr,
          p, epoch, min_weight);
      }
    }
  } else {
    for (auto i = begin + lane; i < end; i += lanes) heads[i] = head;
  }
}

extern "C" int fastembedr_massive_umap_cuda_step_csr(
    void* raw, int first, int rows, const int* row_ends, const void* tails,
    const void* weights, int edges, int epoch, float min_weight,
    std::uint64_t first_edge, bool prepared) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  const bool use_cache = ctx && !ctx->hot_rows && ctx->csr_cache &&
    umap_csr_cache_contains(ctx->cache_capacity, first_edge, edges);
  const bool upload = tails && weights;
  if (!ctx || (ctx->graph_cache && !ctx->csr_cache) || row_ends == nullptr ||
      (bool(tails) != bool(weights)) || (!upload && !use_cache && !prepared) ||
      (prepared && (upload || use_cache || !ctx->pairs.sorted)) ||
      first < 0 || first >= ctx->vertices ||
      rows < 1 || rows > ctx->vertices - first || rows > ctx->capacity ||
      edges < 1 || edges > ctx->capacity || row_ends[rows - 1] != edges ||
      epoch < 0 || epoch >= ctx->params.n_epochs ||
      !std::isfinite(min_weight) || min_weight < 0.0f) {
    set_embedding_error("invalid massive CUDA UMAP CSR batch");
    return 1;
  }
  // The streamed route uses the period workspace for relative row ends.
  auto* ends = reinterpret_cast<int*>(ctx->periods);
  const auto edge_bytes = static_cast<std::size_t>(edges) * sizeof(float);
  const auto row_bytes = static_cast<std::size_t>(rows) * sizeof(int);
  auto* d_tails = ctx->tails;
  auto* d_weights = ctx->weights;
  if (use_cache) {
    if (upload ? first_edge != ctx->edges_uploaded :
        !umap_csr_cache_contains(ctx->edges_uploaded, first_edge, edges)) {
      set_embedding_error("CUDA UMAP CSR cache transfer is out of order");
      return 1;
    }
    d_tails = ctx->graph_cache + first_edge;
    d_weights = reinterpret_cast<float*>(
      ctx->graph_cache + ctx->cache_capacity) + first_edge;
  }
  const bool replay = ctx->pipeline && !upload && rows <= kUmapPairPageRows;
  if ((replay ? ctx->pipeline->send_rows(ends, row_ends, row_bytes) :
        check_cuda(cudaMemcpy(ends, row_ends, row_bytes,
          cudaMemcpyHostToDevice), "CUDA UMAP CSR row ends")) ||
      (upload && (check_cuda(cudaMemcpy(d_tails, tails, edge_bytes,
        cudaMemcpyHostToDevice), "CUDA UMAP CSR targets") ||
      check_cuda(cudaMemcpy(d_weights, weights, edge_bytes,
        cudaMemcpyHostToDevice), "CUDA UMAP CSR weights")))) return 1;
  if (upload && use_cache) ctx->edges_uploaded += edges;
  constexpr int threads = 256;
  constexpr int rows_per_block = threads / 32;
  massive_umap_expand_csr_heads<<<(rows - 1) / rows_per_block + 1, threads>>>(
    ctx->heads, ends, first, rows, ctx->layout, d_tails, d_weights,
    ctx->dimensions, ctx->params, epoch, min_weight);
  return check_cuda(cudaGetLastError(), "CUDA UMAP CSR row step") ||
    (!replay && check_cuda(cudaDeviceSynchronize(), "CUDA UMAP CSR step"));
}

extern "C" int fastembedr_massive_umap_cuda_finish_epoch(void* raw) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  if (ctx == nullptr) {
    set_embedding_error("invalid massive CUDA UMAP context");
    return 1;
  }
  const int blocks = (ctx->vertices - 1) / 256 + 1;
  if (ctx->dimensions == 3) {
    umap_sanitize_layout_3d_kernel<<<blocks, 256>>>(
      ctx->layout, ctx->vertices, 16.0f);
  } else {
    umap_sanitize_layout_kernel<<<blocks, 256>>>(
      ctx->layout, ctx->vertices, 16.0f);
  }
  return check_cuda(cudaGetLastError(),
      "massive CUDA UMAP sanitize kernel") ||
    check_cuda(cudaDeviceSynchronize(),
      "massive CUDA UMAP epoch synchronization");
}

extern "C" int fastembedr_massive_umap_cuda_download(
    void* raw, int first, int rows, float* layout) {
  auto* ctx = static_cast<MassiveUmapCudaContext*>(raw);
  if (ctx == nullptr || layout == nullptr || first < 0 ||
      rows < 1 || first > ctx->vertices - rows) {
    set_embedding_error("invalid massive CUDA UMAP download range");
    return 1;
  }
  return check_cuda(cudaMemcpy(layout, ctx->layout +
    static_cast<std::size_t>(first) * ctx->dimensions,
    static_cast<std::size_t>(rows) * ctx->dimensions * sizeof(float),
    cudaMemcpyDeviceToHost), "cudaMemcpy(massive UMAP download)");
}

namespace {

struct MassiveUmapWideCudaContext {
  ~MassiveUmapWideCudaContext() {
    if (layout) cudaFree(layout);
    if (heads) cudaFree(heads);
    if (tails) cudaFree(tails);
    if (weights) cudaFree(weights);
    if (row_ends) cudaFree(row_ends);
  }

  std::uint64_t vertices = 0;
  std::uint64_t rejection_threshold = 0;
  int dimensions = 0;
  int capacity = 0;
  std::uint32_t index_bytes = 0;
  EmbedParams params{};
  float* layout = nullptr;
  void* heads = nullptr;
  void* tails = nullptr;
  float* weights = nullptr;
  int* row_ends = nullptr;
};

__device__ __forceinline__ std::uint64_t mix_wide_umap(std::uint64_t value) {
  value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
  return value ^ (value >> 31);
}

__device__ __forceinline__ std::uint64_t wide_umap_negative(
    std::uint64_t vertices, std::uint64_t rejection_threshold,
    unsigned int seed, unsigned int epoch, std::uint64_t head,
    std::uint64_t tail, unsigned int sample) {
  if (vertices <= UINT32_MAX)
    return deterministic_vertex(static_cast<unsigned int>(vertices), seed,
      epoch, static_cast<unsigned int>(head), static_cast<unsigned int>(tail),
      sample);

  constexpr std::uint64_t stride = UINT64_C(0x9e3779b97f4a7c15);
  const auto run = (static_cast<std::uint64_t>(seed) << 32) | epoch;
  auto counter = mix_wide_umap(head + stride) ^
    mix_wide_umap(tail + UINT64_C(0xd1b54a32d192ed03)) ^ mix_wide_umap(run);
  counter += (static_cast<std::uint64_t>(sample) + 1) * stride;
  // Multiply-high with rejection covers the full range without modulo bias.
  auto value = mix_wide_umap(counter);
  while (value * vertices < rejection_threshold) {
    counter += stride;
    value = mix_wide_umap(counter);
  }
  return __umul64hi(value, vertices);
}

template <int Dimensions, bool Repulsion>
__device__ __forceinline__ void wide_umap_edge_force(float* layout,
    std::uint64_t head, std::uint64_t tail, float weight, float alpha,
    const EmbedParams& p) {
  const auto head_base = head * Dimensions;
  const auto tail_base = tail * Dimensions;
  float difference[Dimensions];
  float distance = 0.0f;
  for (int axis = 0; axis < Dimensions; ++axis) {
    difference[axis] = layout[head_base + axis] - layout[tail_base + axis];
    if constexpr (Dimensions == 3)
      distance += difference[axis] * difference[axis];
  }
  if constexpr (Dimensions == 2)
    distance = difference[0] * difference[0] + difference[1] * difference[1];
  constexpr float eps = 1.1920928955078125e-7f;
  const float d2 = fmaxf(eps, distance);
  const float coeff = Repulsion ? repulsive_coeff(d2, p) :
    attractive_coeff(d2, weight, p);
  for (int axis = 0; axis < Dimensions; ++axis) {
    const float adjustment = clip4(coeff * difference[axis]) * alpha;
    atomicAdd(layout + head_base + axis, adjustment);
    if constexpr (!Repulsion) {
      // The existing 2D COO kernel applies both head axes first.
      if constexpr (Dimensions == 3)
        atomicAdd(layout + tail_base + axis, -adjustment);
      else difference[axis] = adjustment;
    }
  }
  if constexpr (!Repulsion && Dimensions == 2) {
    atomicAdd(layout + tail_base, -difference[0]);
    atomicAdd(layout + tail_base + 1, -difference[1]);
  }
}

template <typename Index, int Dimensions>
__global__ void wide_umap_step_kernel(float* layout, const Index* heads,
    const Index* tails, const float* weights, std::uint64_t vertices,
    std::uint64_t rejection_threshold, EmbedParams p, unsigned int epoch,
    int edges, float min_weight) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= static_cast<unsigned int>(edges)) return;
  const std::uint64_t head = heads[i];
  const std::uint64_t one_based_tail = tails[i];
  if (head >= vertices || one_based_tail == 0 ||
      one_based_tail > vertices || head == one_based_tail - 1) return;
  const auto tail = one_based_tail - 1;
  const float weight = weights[i];
  if (!(weight > 0.0f) || weight < min_weight || weight > p.max_weight)
    return;
  const float period = __fdiv_rn(p.max_weight, fmaxf(weight, 1.0e-6f));
  const int positives =
    positive_samples_this_epoch_umap_schedule(period, epoch);
  if (positives <= 0) return;
  const float alpha = p.learning_rate * (1.0f -
    static_cast<float>(epoch) / fmaxf(1.0f, static_cast<float>(p.n_epochs)));
  for (int sample = 0; sample < positives; ++sample)
    wide_umap_edge_force<Dimensions, false>(layout, head, tail, weight,
      alpha, p);

  const int negatives =
    negative_samples_this_epoch_umap_schedule(period, p, epoch);
  for (int sample = 0; sample < negatives; ++sample) {
    const auto negative = wide_umap_negative(vertices, rejection_threshold,
      p.seed, epoch, head, tail, static_cast<unsigned int>(sample));
    if (negative != head && negative != tail)
      wide_umap_edge_force<Dimensions, true>(layout, head, negative,
        weight, alpha, p);
  }
}

template <int Dimensions>
__global__ void wide_umap_sanitize(float* layout, std::uint64_t vertices) {
  const auto stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (auto row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
      threadIdx.x; row < vertices; row += stride) {
    const auto base = row * Dimensions;
    for (int axis = 0; axis < Dimensions; ++axis) {
      float value = layout[base + axis];
      if (isfinite(value)) layout[base + axis] = fminf(16.0f,
        fmaxf(-16.0f, value));
    }
  }
}

template <typename Index>
int launch_wide_umap_step(MassiveUmapWideCudaContext& ctx,
    std::uint64_t first, int rows, int edges, unsigned int epoch,
    float min_weight) {
  constexpr int threads = 256;
  constexpr int rows_per_block = threads / 32;
  auto* heads = static_cast<Index*>(ctx.heads);
  const auto* tails = static_cast<const Index*>(ctx.tails);
  massive_umap_expand_csr_heads<<<(rows - 1) / rows_per_block + 1, threads>>>(
    heads, ctx.row_ends, first, rows);
  if (check_cuda(cudaGetLastError(), "wide CUDA UMAP CSR head expansion"))
    return 1;
  const int blocks = (edges - 1) / threads + 1;
  if (ctx.dimensions == 2)
    wide_umap_step_kernel<Index, 2><<<blocks, threads>>>(ctx.layout, heads,
      tails, ctx.weights, ctx.vertices, ctx.rejection_threshold,
      ctx.params, epoch, edges, min_weight);
  else
    wide_umap_step_kernel<Index, 3><<<blocks, threads>>>(ctx.layout, heads,
      tails, ctx.weights, ctx.vertices, ctx.rejection_threshold,
      ctx.params, epoch, edges, min_weight);
  return check_cuda(cudaGetLastError(), "wide CUDA UMAP edge kernel") ||
    check_cuda(cudaDeviceSynchronize(), "wide CUDA UMAP edge synchronization");
}

bool valid_wide_umap_rows(const MassiveUmapWideCudaContext* ctx,
    std::uint64_t first, int rows) {
  return ctx && rows > 0 && first < ctx->vertices &&
    static_cast<std::uint64_t>(rows) <= ctx->vertices - first;
}

}  // namespace

extern "C" void* fastembedr_massive_umap_cuda_wide_create(
    std::uint64_t vertices, int dimensions, int edge_capacity,
    int epochs, int negatives, float learning_rate, float a, float b,
    float repulsion, float max_weight, unsigned int seed,
    std::uint32_t index_bytes) {
  embedding_last_error.clear();
  constexpr std::uint64_t max_rows = (UINT64_C(1) << 53) - 1;
  // Existing sampling helpers store cumulative positive/negative counts in int.
  constexpr std::int64_t max_schedule = INT64_C(1) << 30;
  if (vertices < 2 || vertices > max_rows ||
      (dimensions != 2 && dimensions != 3) || edge_capacity < 1 ||
      (index_bytes != 4 && index_bytes != 8) ||
      (index_bytes == 4 && vertices > UINT32_MAX) ||
      epochs < 2 || negatives < 0 || negatives > 1000 ||
      static_cast<std::int64_t>(epochs) * std::max(1, negatives) >
        max_schedule ||
      !std::isfinite(learning_rate) || learning_rate <= 0 ||
      !std::isfinite(a) || !std::isfinite(b) ||
      !std::isfinite(repulsion) || repulsion <= 0 ||
      !std::isfinite(max_weight) || max_weight <= 0) {
    set_embedding_error("invalid wide CUDA UMAP settings");
    return nullptr;
  }
  const auto layout_width = dimensions * sizeof(float);
  const auto edge_width = 2 * index_bytes + sizeof(float) + sizeof(int);
  if (vertices > SIZE_MAX / layout_width ||
      static_cast<std::uint64_t>(edge_capacity) >
        (SIZE_MAX - vertices * layout_width) / edge_width) {
    set_embedding_error("wide CUDA UMAP allocation exceeds size_t");
    return nullptr;
  }
  const std::size_t layout_bytes = vertices * layout_width;
  const auto capacity = static_cast<std::size_t>(edge_capacity);
  const auto required = layout_bytes + capacity * edge_width;
  constexpr std::size_t reserve = 64u * 1024u * 1024u;
  if (check_embedding_memory_available(required, "wide CUDA UMAP", reserve))
    return nullptr;

  auto ctx = std::make_unique<MassiveUmapWideCudaContext>();
  ctx->vertices = vertices;
  ctx->rejection_threshold = (std::uint64_t{0} - vertices) % vertices;
  ctx->dimensions = dimensions;
  ctx->capacity = edge_capacity;
  ctx->index_bytes = index_bytes;
  ctx->params = {0, 0, epochs, negatives, 0, seed, learning_rate,
    a, b, max_weight, repulsion};
  if (check_cuda(cudaMalloc(&ctx->layout, layout_bytes),
        "cudaMalloc(wide UMAP layout)") ||
      check_cuda(cudaMalloc(&ctx->heads, capacity * index_bytes),
        "cudaMalloc(wide UMAP heads)") ||
      check_cuda(cudaMalloc(&ctx->tails, capacity * index_bytes),
        "cudaMalloc(wide UMAP tails)") ||
      check_cuda(cudaMalloc(&ctx->weights, capacity * sizeof(float)),
        "cudaMalloc(wide UMAP weights)") ||
      check_cuda(cudaMalloc(&ctx->row_ends, capacity * sizeof(int)),
        "cudaMalloc(wide UMAP row offsets)")) return nullptr;
  return ctx.release();
}

extern "C" int fastembedr_massive_umap_cuda_wide_upload(
    void* raw, std::uint64_t first, int rows, const float* layout) {
  const auto* ctx = static_cast<MassiveUmapWideCudaContext*>(raw);
  if (!valid_wide_umap_rows(ctx, first, rows) || !layout) {
    set_embedding_error("invalid wide CUDA UMAP upload range");
    return 1;
  }
  return check_cuda(cudaMemcpy(ctx->layout + first * ctx->dimensions,
    layout, static_cast<std::size_t>(rows) * ctx->dimensions * sizeof(float),
    cudaMemcpyHostToDevice), "cudaMemcpy(wide UMAP upload)");
}

extern "C" int fastembedr_massive_umap_cuda_wide_step(
    void* raw, std::uint64_t first, int rows, const int* row_ends,
    const void* tails, const float* weights, int edges, int epoch,
    float min_weight) {
  auto* ctx = static_cast<MassiveUmapWideCudaContext*>(raw);
  if (!valid_wide_umap_rows(ctx, first, rows) || rows > ctx->capacity ||
      !row_ends || !tails || !weights || edges < 1 || edges > ctx->capacity ||
      row_ends[0] < 0 || row_ends[rows - 1] != edges ||
      !std::is_sorted(row_ends, row_ends + rows) ||
      epoch < 0 || epoch >= ctx->params.n_epochs ||
      !std::isfinite(min_weight) || min_weight < 0) {
    set_embedding_error("invalid wide CUDA UMAP CSR batch");
    return 1;
  }
  if (check_cuda(cudaMemcpy(ctx->row_ends, row_ends,
        static_cast<std::size_t>(rows) * sizeof(int), cudaMemcpyHostToDevice),
        "cudaMemcpy(wide UMAP row offsets)") ||
      check_cuda(cudaMemcpy(ctx->tails, tails,
        static_cast<std::size_t>(edges) * ctx->index_bytes,
        cudaMemcpyHostToDevice), "cudaMemcpy(wide UMAP tails)") ||
      check_cuda(cudaMemcpy(ctx->weights, weights,
        static_cast<std::size_t>(edges) * sizeof(float),
        cudaMemcpyHostToDevice), "cudaMemcpy(wide UMAP weights)")) return 1;
  return ctx->index_bytes == 4 ?
    launch_wide_umap_step<std::uint32_t>(*ctx, first, rows, edges, epoch,
      min_weight) :
    launch_wide_umap_step<std::uint64_t>(*ctx, first, rows, edges, epoch,
      min_weight);
}

extern "C" int fastembedr_massive_umap_cuda_wide_finish_epoch(void* raw) {
  auto* ctx = static_cast<MassiveUmapWideCudaContext*>(raw);
  if (!ctx) {
    set_embedding_error("invalid wide CUDA UMAP context");
    return 1;
  }
  constexpr int threads = 256;
  const auto blocks = static_cast<int>(std::min<std::uint64_t>(65535,
    (ctx->vertices - 1) / threads + 1));
  if (ctx->dimensions == 2)
    wide_umap_sanitize<2><<<blocks, threads>>>(ctx->layout, ctx->vertices);
  else
    wide_umap_sanitize<3><<<blocks, threads>>>(ctx->layout, ctx->vertices);
  return check_cuda(cudaGetLastError(), "wide CUDA UMAP sanitize kernel") ||
    check_cuda(cudaDeviceSynchronize(), "wide CUDA UMAP epoch synchronization");
}

extern "C" int fastembedr_massive_umap_cuda_wide_download(
    void* raw, std::uint64_t first, int rows, float* layout) {
  const auto* ctx = static_cast<MassiveUmapWideCudaContext*>(raw);
  if (!valid_wide_umap_rows(ctx, first, rows) || !layout) {
    set_embedding_error("invalid wide CUDA UMAP download range");
    return 1;
  }
  return check_cuda(cudaMemcpy(layout, ctx->layout + first * ctx->dimensions,
    static_cast<std::size_t>(rows) * ctx->dimensions * sizeof(float),
    cudaMemcpyDeviceToHost), "cudaMemcpy(wide UMAP download)");
}

extern "C" void fastembedr_massive_umap_cuda_wide_destroy(void* raw) {
  delete static_cast<MassiveUmapWideCudaContext*>(raw);
}

#ifdef FASTEMBEDR_HAS_NCCL
struct MassiveUmapStageSlot {
  void* host = nullptr;
  void* device = nullptr;
  cudaEvent_t done = nullptr;
  bool submitted = false;
};

struct UmapEpochClock {
  // Start of local work, reduce, owner update, gather, and completion.
  std::array<cudaEvent_t, 5> marks{};
  std::array<double, 4> seconds{};
};

struct MassiveUmapMultiCudaContext {
  int vertices = 0;
  int dimensions = 2;
  int block_rows = 0;
  int previous_device = 0;
  double delta_scale = 1.0;
  double collective_seconds = 0.0;
  double device_limit = 0.0;
  std::size_t workspace_bytes = 0;
  std::vector<int> devices;
  std::vector<MassiveUmapCudaContext*> workers;
  std::vector<float*> owner_next;
  std::vector<unsigned long long*> deltas;
  std::vector<ncclComm_t> comms;
  std::vector<cudaStream_t> upload_streams;
  std::vector<MassiveUmapStageSlot> staged;
  std::vector<UmapEpochClock> clocks;
  bool first_epoch = true;
  bool collectives_pending = false;
  std::vector<std::uint64_t> batch_sequence;
  bool cache_enabled = false;
  std::vector<void*> cached_edges;
  std::vector<std::size_t> cached_capacity;
  std::vector<std::size_t> cached_used;
  bool bounded_batches = false;
  std::vector<std::vector<int>> cached_batches;
};

int massive_umap_nccl_check(ncclResult_t status, const char* where) {
  if (status == ncclSuccess) return 0;
  set_embedding_error(std::string(where) + ": " +
    ncclGetErrorString(status));
  return 1;
}

extern "C" void fastembedr_massive_umap_multigpu_destroy(void* raw) {
  auto* ctx = static_cast<MassiveUmapMultiCudaContext*>(raw);
  if (ctx == nullptr) return;
  // A failed group may leave streams waiting on peers. Abort every rank
  // before synchronizing any of them, and relinquish the handles once.
  if (ctx->collectives_pending) {
    for (auto& comm : ctx->comms)
      if (comm) ncclCommAbort(std::exchange(comm, nullptr));
  }
  for (std::size_t rank = 0; rank < ctx->devices.size(); ++rank) {
    cudaSetDevice(ctx->devices[rank]);
    if (ctx->upload_streams[rank] != nullptr)
      cudaStreamSynchronize(ctx->upload_streams[rank]);
    for (auto mark : ctx->clocks[rank].marks)
      if (mark) cudaEventDestroy(mark);
    for (int slot = 0; slot < 2; ++slot) {
      auto& batch = ctx->staged[2 * rank + slot];
      if (batch.done != nullptr) cudaEventDestroy(batch.done);
      if (batch.device != nullptr) cudaFree(batch.device);
      if (batch.host != nullptr) cudaFreeHost(batch.host);
    }
    if (rank < ctx->cached_edges.size() &&
        ctx->cached_edges[rank] != nullptr)
      cudaFree(ctx->cached_edges[rank]);
    if (ctx->upload_streams[rank] != nullptr)
      cudaStreamDestroy(ctx->upload_streams[rank]);
    if (ctx->comms[rank] != nullptr)
      ncclCommDestroy(ctx->comms[rank]);
    if (!ctx->owner_next.empty() && ctx->owner_next[rank])
      cudaFree(ctx->owner_next[rank]);
    if (ctx->deltas[rank] != nullptr)
      cudaFree(ctx->deltas[rank]);
    fastembedr_massive_umap_cuda_destroy(ctx->workers[rank]);
  }
  cudaSetDevice(ctx->previous_device);
  delete ctx;
}

namespace {
bool wide_owner_update(void* retained, bool& initialized);
float** wide_layout_slot(void* retained, int rank, int device,
    std::size_t items);
int wide_take_comms(void* retained, std::vector<ncclComm_t>& destination);
}

extern "C" void* fastembedr_massive_umap_multigpu_create(
    int vertices, int dimensions, int edge_capacity, int epochs,
    int negatives,
    float learning_rate, float a, float b, float repulsion,
    float max_weight, unsigned int seed, const int* devices,
    int device_count, double delta_scale, void* retained_graph,
    double device_limit) {
  embedding_last_error.clear();
  bool initialized = false;
  const bool owned = wide_owner_update(retained_graph, initialized);
  void* retained_layouts = initialized ? retained_graph : nullptr;
  if (vertices < 2 || (dimensions != 2 && dimensions != 3) ||
      edge_capacity < 1 || devices == nullptr ||
      device_count < 1 || device_count > vertices ||
      (owned && (dimensions != 2 || edge_capacity != 1)) ||
      !std::isfinite(delta_scale) || delta_scale < 256.0) {
    set_embedding_error("invalid multi-GPU UMAP device request");
    return nullptr;
  }
  int available = 0;
  int previous = 0;
  if (check_cuda(cudaGetDeviceCount(&available),
        "cudaGetDeviceCount(multi-GPU UMAP)") ||
      check_cuda(cudaGetDevice(&previous),
        "cudaGetDevice(multi-GPU UMAP)")) return nullptr;
  for (int rank = 0; rank < device_count; ++rank) {
    if (devices[rank] < 0 || devices[rank] >= available) {
      set_embedding_error("multi-GPU UMAP device is unavailable");
      return nullptr;
    }
    for (int other = 0; other < rank; ++other) {
      if (devices[rank] == devices[other]) {
        set_embedding_error("multi-GPU UMAP devices must be distinct");
        return nullptr;
      }
    }
  }
  const auto block = (static_cast<std::int64_t>(vertices) +
    device_count - 1) / device_count;
  const auto padded = block * device_count;
  if (vertices <= (device_count - 1) * block || padded > INT_MAX) {
    set_embedding_error("multi-GPU UMAP needs rows on every device");
    return nullptr;
  }
  auto* ctx = new MassiveUmapMultiCudaContext();
  ctx->vertices = vertices;
  ctx->dimensions = dimensions;
  ctx->block_rows = static_cast<int>(block);
  ctx->previous_device = previous;
  ctx->delta_scale = delta_scale;
  ctx->devices.assign(devices, devices + device_count);
  ctx->workers.resize(device_count, nullptr);
  if (owned) ctx->owner_next.resize(device_count, nullptr);
  ctx->deltas.resize(device_count, nullptr);
  ctx->comms.resize(device_count, nullptr);
  ctx->upload_streams.resize(device_count, nullptr);
  ctx->staged.resize(2 * device_count);
  ctx->clocks.resize(device_count);
  ctx->batch_sequence.resize(device_count, 0);
  ctx->cached_edges.resize(device_count, nullptr);
  ctx->cached_capacity.resize(device_count, 0);
  ctx->cached_used.resize(device_count, 0);
  ctx->cached_batches.resize(device_count);
  const auto layout_bytes = static_cast<std::size_t>(padded) *
    dimensions * sizeof(float);
  const auto edge_bytes = static_cast<std::size_t>(edge_capacity) *
    kUmapCudaScheduleBytes;
  const auto update_bytes = owned ? layout_bytes / device_count :
    2u * layout_bytes;
  ctx->workspace_bytes = layout_bytes + update_bytes + 2u * edge_bytes;
  ctx->device_limit = device_limit;
  if (device_limit > 0 && ctx->workspace_bytes > device_limit) {
    fastembedr_massive_umap_multigpu_destroy(ctx);
    set_embedding_error("CUDA UMAP optimizer exceeds the device budget");
    return nullptr;
  }
  for (int rank = 0; rank < device_count; ++rank) {
    float** initial = retained_layouts ? wide_layout_slot(retained_layouts,
      rank, devices[rank], layout_bytes / sizeof(float)) : nullptr;
    if ((retained_layouts && !initial) ||
        check_cuda(cudaSetDevice(devices[rank]),
          "cudaSetDevice(multi-GPU UMAP)") ||
        check_embedding_memory_available(ctx->workspace_bytes -
          (initial ? layout_bytes : 0), "multi-GPU UMAP allocation")) {
      fastembedr_massive_umap_multigpu_destroy(ctx);
      return nullptr;
    }
    ctx->workers[rank] = static_cast<MassiveUmapCudaContext*>(
      create_massive_umap_cuda(
        static_cast<int>(padded), dimensions, edge_capacity, epochs,
        negatives, learning_rate, a, b, repulsion, max_weight,
        seed, 0, initial, true));
    auto** update = owned ? reinterpret_cast<void**>(&ctx->owner_next[rank]) :
      reinterpret_cast<void**>(&ctx->deltas[rank]);
    if (ctx->workers[rank] == nullptr ||
        check_cuda(cudaMalloc(update, update_bytes),
          "cudaMalloc(multi-GPU UMAP update)") ||
        (!initial && check_cuda(cudaMemset(ctx->workers[rank]->layout, 0,
          layout_bytes), "cudaMemset(multi-GPU UMAP layout)"))) {
      fastembedr_massive_umap_multigpu_destroy(ctx);
      return nullptr;
    }
    ctx->workers[rank]->params.n = vertices;
    if (check_cuda(cudaStreamCreateWithFlags(
          &ctx->upload_streams[rank], cudaStreamNonBlocking),
          "cudaStreamCreate(multi-GPU UMAP uploads)")) {
      fastembedr_massive_umap_multigpu_destroy(ctx);
      return nullptr;
    }
    for (auto& mark : ctx->clocks[rank].marks) {
      if (check_cuda(cudaEventCreate(&mark), "UMAP phase event")) {
        fastembedr_massive_umap_multigpu_destroy(ctx);
        return nullptr;
      }
    }
    for (int slot = 0; slot < 2; ++slot) {
      auto& batch = ctx->staged[2 * rank + slot];
      if (check_cuda(cudaHostAlloc(&batch.host, edge_bytes,
            cudaHostAllocDefault), "cudaHostAlloc(UMAP batch)") ||
          check_cuda(cudaMalloc(&batch.device, edge_bytes),
            "cudaMalloc(UMAP batch)") ||
          check_cuda(cudaEventCreateWithFlags(&batch.done,
            cudaEventDisableTiming),
            "cudaEventCreate(UMAP batch)")) {
        fastembedr_massive_umap_multigpu_destroy(ctx);
        return nullptr;
      }
    }
  }
  if (device_count > 1 && (retained_layouts ?
      wide_take_comms(retained_layouts, ctx->comms) :
      massive_umap_nccl_check(ncclCommInitAll(ctx->comms.data(),
        device_count, devices), "ncclCommInitAll(multi-GPU UMAP)"))) {
    fastembedr_massive_umap_multigpu_destroy(ctx);
    return nullptr;
  }
  cudaSetDevice(previous);
  return ctx;
}

extern "C" int fastembedr_massive_umap_multigpu_upload(
    void* raw, int first, int rows, const float* layout) {
  auto* ctx = static_cast<MassiveUmapMultiCudaContext*>(raw);
  if (ctx == nullptr || first < 0 || rows < 1 ||
      first > ctx->vertices - rows) {
    set_embedding_error("invalid multi-GPU UMAP upload range");
    return 1;
  }
  for (std::size_t rank = 0; rank < ctx->devices.size(); ++rank) {
    if (check_cuda(cudaSetDevice(ctx->devices[rank]),
          "cudaSetDevice(multi-GPU UMAP upload)") ||
        fastembedr_massive_umap_cuda_upload(ctx->workers[rank],
          first, rows, layout)) return 1;
  }
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(multi-GPU UMAP restore)");
}

extern "C" int fastembedr_massive_umap_multigpu_start_epoch(
    void* raw) {
  auto* ctx = static_cast<MassiveUmapMultiCudaContext*>(raw);
  if (ctx == nullptr) {
    set_embedding_error("invalid multi-GPU UMAP context");
    return 1;
  }
  const auto bytes = static_cast<std::size_t>(ctx->block_rows) *
    ctx->devices.size() * ctx->dimensions *
    sizeof(unsigned long long);
  for (std::size_t rank = 0; rank < ctx->devices.size(); ++rank) {
    const auto stream = ctx->upload_streams[rank];
    // Initial uploads use the default stream. Thereafter each rank queues
    // its complete epoch on one non-blocking stream, including NCCL.
    if (check_cuda(cudaSetDevice(ctx->devices[rank]), "UMAP epoch device") ||
        (ctx->first_epoch && check_cuda(cudaStreamSynchronize(nullptr),
          "UMAP initial layout upload")) ||
        check_cuda(cudaEventRecord(ctx->clocks[rank].marks[0], stream),
          "UMAP epoch start") ||
        (ctx->owner_next.empty() && check_cuda(
          cudaMemsetAsync(ctx->deltas[rank], 0, bytes, stream),
          "UMAP clear local deltas"))) return 1;
  }
  ctx->first_epoch = false;
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(multi-GPU UMAP restore)");
}

static int umap_allocate_cache(void* raw,
    const unsigned long long* rank_edges, const std::size_t* batch_bounds,
    unsigned long long* pair_bytes) {
  auto* ctx = static_cast<MassiveUmapMultiCudaContext*>(raw);
  if (ctx == nullptr || rank_edges == nullptr || ctx->cache_enabled ||
      !ctx->owner_next.empty()) {
    set_embedding_error("invalid resident UMAP graph cache request");
    return -1;
  }
  // Resident callers request complete directed schedules. Reciprocal
  // callers size the exact payload in bytes and allow a cached prefix.
  const auto unit = pair_bytes ? sizeof(std::uint64_t) : kUmapCudaScheduleBytes;
  constexpr std::size_t reserve = 512u * 1024u * 1024u;
  for (std::size_t rank = 0; rank < ctx->devices.size(); ++rank) {
    if (rank_edges[rank] > SIZE_MAX / unit) {
      set_embedding_error("resident UMAP graph cache size overflow");
      return -1;
    }
    if (check_cuda(cudaSetDevice(ctx->devices[rank]),
          "cudaSetDevice(UMAP graph cache admission)")) return -1;
    const auto bytes = static_cast<std::size_t>(rank_edges[rank]) *
      unit;
    std::size_t free = 0, total = 0;
    if (check_cuda(cudaMemGetInfo(&free, &total),
          "cudaMemGetInfo(UMAP graph cache admission)")) return -1;
    if (pair_bytes) {
      auto room = free > reserve ? (free - reserve) / 2u : 0u;
      const auto limit = ctx->device_limit - double(ctx->workspace_bytes);
      if (ctx->device_limit > 0)
        room = std::size_t(std::min<double>(room, std::max(0., limit)));
      const auto used = std::min(bytes, room) / unit * unit;
      ctx->cached_capacity[rank] = used;
      pair_bytes[rank] = used;
      continue;
    }
    const bool exceeds_budget = ctx->device_limit > 0 &&
      static_cast<double>(ctx->workspace_bytes) + bytes > ctx->device_limit;
    if (exceeds_budget || free <= reserve || bytes > (free - reserve) / 2u) {
      return check_cuda(cudaSetDevice(ctx->previous_device),
        "cudaSetDevice(UMAP graph cache restore)") ? -1 : 0;
    }
    ctx->cached_capacity[rank] = bytes;
  }
  if (pair_bytes && std::all_of(ctx->cached_capacity.begin(),
        ctx->cached_capacity.end(), [](std::size_t x) { return x == 0; }))
    return check_cuda(cudaSetDevice(ctx->previous_device),
      "cudaSetDevice(UMAP graph cache restore)") ? -1 : 0;
  ctx->bounded_batches = batch_bounds != nullptr;
  for (std::size_t rank = 0; rank < ctx->devices.size(); ++rank) {
    if (ctx->bounded_batches)
      ctx->cached_batches[rank].reserve(batch_bounds[rank]);
    if (ctx->cached_capacity[rank] == 0) continue;
    if (check_cuda(cudaSetDevice(ctx->devices[rank]),
          "cudaSetDevice(UMAP graph cache allocation)") ||
        check_cuda(cudaMalloc(&ctx->cached_edges[rank],
          ctx->cached_capacity[rank]),
          "cudaMalloc(UMAP resident graph cache)")) return -1;
  }
  ctx->cache_enabled = true;
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(UMAP graph cache restore)") ? -1 : 1;
}

extern "C" int fastembedr_massive_umap_multigpu_cache_begin(
    void* context, const unsigned long long* rank_edges,
    const std::size_t* batch_bounds) {
  return umap_allocate_cache(context, rank_edges, batch_bounds, nullptr);
}

extern "C" int fastembedr_massive_umap_multigpu_pair_cache(
    void* context, const unsigned long long* rank_edges,
    unsigned long long* pair_bytes) {
  const auto* ctx = static_cast<MassiveUmapMultiCudaContext*>(context);
  if (!ctx || ctx->devices.empty() || !pair_bytes) {
    set_embedding_error("Invalid CUDA UMAP pair cache request");
    return -1;
  }
  return umap_allocate_cache(context, rank_edges, nullptr, pair_bytes);
}

int massive_umap_multigpu_launch(MassiveUmapMultiCudaContext* ctx,
    int rank, const char* device, int edges, int epoch,
    cudaStream_t stream) {
  const auto bytes = static_cast<std::size_t>(edges) * 4u;
  auto* heads = reinterpret_cast<const int*>(device);
  auto* tails = reinterpret_cast<const int*>(device + bytes);
  auto* periods = reinterpret_cast<const float*>(device + 2u * bytes);
  auto* worker = ctx->workers[rank];
  if (ctx->dimensions == 3) {
    embed_epoch_coo_delta_kernel<3><<<
      (edges + 255) / 256, 256, 0, stream>>>(worker->layout,
      ctx->deltas[rank], heads, tails, nullptr, periods,
      worker->params, static_cast<unsigned int>(epoch),
      edges, ctx->delta_scale);
  } else {
    embed_epoch_coo_delta_kernel<2><<<
      (edges + 255) / 256, 256, 0, stream>>>(worker->layout,
      ctx->deltas[rank], heads, tails, nullptr, periods,
      worker->params, static_cast<unsigned int>(epoch),
      edges, ctx->delta_scale);
  }
  return check_cuda(cudaGetLastError(),
    "multi-GPU UMAP delta launch");
}

extern "C" int fastembedr_massive_umap_multigpu_cache_replay(
    void* raw, int rank, int epoch) {
  auto* ctx = static_cast<MassiveUmapMultiCudaContext*>(raw);
  if (ctx == nullptr || !ctx->cache_enabled || rank < 0 ||
      rank >= static_cast<int>(ctx->devices.size()) || epoch < 1 ||
      epoch >= ctx->workers[rank]->params.n_epochs) {
    set_embedding_error("invalid resident UMAP graph cache replay");
    return 1;
  }
  if (check_cuda(cudaSetDevice(ctx->devices[rank]),
        "cudaSetDevice(UMAP graph cache replay)")) return 1;
  const auto* base = static_cast<const char*>(ctx->cached_edges[rank]);
  std::size_t offset = 0;
  for (int edges : ctx->cached_batches[rank]) {
    if (massive_umap_multigpu_launch(ctx, rank, base + offset, edges,
          epoch, ctx->upload_streams[rank])) return 1;
    offset += kUmapCudaScheduleBytes * static_cast<std::size_t>(edges);
  }
  if (offset != ctx->cached_used[rank]) {
    set_embedding_error("CUDA UMAP replay length differs from the upload");
    return 1;
  }
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(UMAP graph cache restore)");
}

// A snapshot epoch sums fixed-point deltas. Visiting the reverse arc
// immediately preserves both directed negative-sampling sequences.
template<int D>
__global__ void umap_pair_epoch(const float* layout,
    unsigned long long* delta, const UmapPairBlock* cells,
    const uint2* words, EmbedParams p, unsigned epoch, double scale) {
  const auto cell = cells[blockIdx.x];
  for (unsigned j = threadIdx.x; j < cell.count; j += blockDim.x) {
    const auto word = words[cell.first + j];
    const float w = __uint_as_float(word.y);
    if (w < p.max_weight / p.n_epochs) continue;
    const int head = cell.a + (word.x & 65535u);
    const int tail = cell.b + (word.x >> 16);
    const float period = p.max_weight / fmaxf(w, 1.e-6f);
    embed_epoch_delta_edge<D>(layout, delta, head, tail, w, period,
      p, epoch, scale);
    embed_epoch_delta_edge<D>(layout, delta, tail, head, w, period,
      p, epoch, scale);
  }
}

extern "C" int fastembedr_massive_umap_multigpu_pairs(
    void* raw, int rank, const UmapPairBlock* cells,
    unsigned blocks, const std::uint64_t* words, unsigned pairs,
    int epoch, std::size_t offset, bool cache) {
  auto* ctx = static_cast<MassiveUmapMultiCudaContext*>(raw);
  if (!ctx || rank < 0 || rank >= int(ctx->devices.size()) ||
      !ctx->owner_next.empty() || ctx->dimensions != 2 ||
      !blocks || !pairs || (!words && !cache) ||
      !cells) {
    set_embedding_error("invalid CUDA UMAP pair batch");
    return 1;
  }
  auto* w = ctx->workers[rank];
  const auto header = sizeof(*cells) * blocks;
  const auto bytes = header + sizeof(*words) * pairs;
  const auto limit = words ? ctx->cached_capacity[rank] :
    ctx->cached_used[rank];
  if (bytes > kUmapCudaScheduleBytes * w->capacity ||
      epoch < 0 || epoch >= w->params.n_epochs ||
      (cache && (offset > limit || bytes > limit - offset ||
        (words && offset != ctx->cached_used[rank])))) {
    set_embedding_error("CUDA UMAP pair batch exceeds capacity");
    return 1;
  }
  if (check_cuda(cudaSetDevice(ctx->devices[rank]),
        "cudaSetDevice(UMAP pairs)")) return 1;
  auto stream = ctx->upload_streams[rank];
  auto* base = static_cast<char*>(ctx->cached_edges[rank]);
  auto* dst = cache ? base + offset : nullptr;
  MassiveUmapStageSlot* slot = nullptr;
  if (words) {
    slot = &ctx->staged[2 * rank + (ctx->batch_sequence[rank]++ % 2)];
    if (slot->submitted && check_cuda(cudaEventSynchronize(slot->done),
          "cudaEventSynchronize(UMAP pair buffer)")) return 1;
    if (!cache) dst = static_cast<char*>(slot->device);
    std::memcpy(slot->host, cells, header);
    std::memcpy(static_cast<char*>(slot->host) + header, words,
      bytes - header);
    if (check_cuda(cudaMemcpyAsync(dst, slot->host, bytes,
          cudaMemcpyHostToDevice, stream), "upload UMAP pairs")) return 1;
    if (cache) ctx->cached_used[rank] += bytes;
  }
  const auto* tile = reinterpret_cast<const UmapPairBlock*>(dst);
  const auto* data = reinterpret_cast<const uint2*>(dst + header);
  umap_pair_epoch<2><<<blocks, 256, 0, stream>>>(w->layout,
    ctx->deltas[rank], tile, data, w->params, epoch, ctx->delta_scale);
  if (check_cuda(cudaGetLastError(), "CUDA UMAP pair update")) return 1;
  if (slot) {
    if (check_cuda(cudaEventRecord(slot->done, stream),
          "cudaEventRecord(UMAP pair batch)")) return 1;
    slot->submitted = true;
  }
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(UMAP pairs restore)");
}

// Scatter pages into disjoint bin ranges assigned by the rank-local plan.
// The plan seals each bin before replay on this same rank's stream.
__global__ void umap_due_scatter(const UmapPairBlock* cells,
    const uint2* payload, uint2* cache) {
  const auto q = cells[blockIdx.x];
  const auto start = (std::uint64_t(q.b) << 32) | q.a;
  for (unsigned j = threadIdx.x; j < q.count; j += blockDim.x)
    cache[start + j] = payload[q.first + j];
}

template<int D>
__global__ void umap_due_epoch(const float* layout,
    unsigned long long* delta, const UmapPairBlock* cells,
    const uint2* words, EmbedParams p, unsigned epoch, double scale) {
  const auto q = cells[blockIdx.x];
  for (unsigned j = threadIdx.x; j < q.count; j += blockDim.x) {
    const auto uv = words[std::size_t(q.first) + j];
    embed_epoch_delta_edge<D, true>(layout, delta, uv.x, uv.y, 1.f, 1.f,
      p, epoch, scale, q.a);
    embed_epoch_delta_edge<D, true>(layout, delta, uv.y, uv.x, 1.f, 1.f,
      p, epoch, scale, q.a);
  }
}

// Local payloads are dense. Cached batches can skip whole inactive bins,
// so their accessed word count need not equal the span of the descriptors.
static bool umap_due_ranges(const UmapPairBlock* cells, unsigned blocks,
    unsigned pairs, std::uint64_t base, bool scatter, bool local,
    std::uint64_t limit) {
  if (base > limit || (local && base)) return false;
  std::uint64_t count = 0, end = 0;
  for (unsigned i = 0; i < blocks; ++i) {
    const auto q = cells[i];
    if (!q.count || q.count > 4096 ||
        (local ? q.first != count : q.first < end)) return false;
    count += q.count;
    end = std::uint64_t(q.first) + q.count;
    if (scatter) {
      const auto dest = (std::uint64_t(q.b) << 32) | q.a;
      if (dest > limit || q.count > limit - dest) return false;
    } else if (!q.a || q.a > 11 || q.b || end > limit - base) {
      return false;
    }
  }
  return count == pairs;
}

extern "C" int fastembedr_massive_umap_multigpu_due(
    void* raw, int rank, const UmapPairBlock* cells, unsigned blocks,
    const std::uint64_t* words, unsigned pairs, int epoch,
    std::uint64_t base, bool scatter) {
  auto* ctx = static_cast<MassiveUmapMultiCudaContext*>(raw);
  if (!ctx || rank < 0 || rank >= int(ctx->devices.size()) ||
      !ctx->owner_next.empty() ||
      !blocks || blocks > pairs || blocks > INT_MAX || !cells ||
      (scatter && !words) || ((scatter || !words) &&
        (!ctx->cache_enabled || !ctx->cached_edges[rank]))) {
    set_embedding_error("invalid scheduled CUDA UMAP batch");
    return 1;
  }
  auto* w = ctx->workers[rank];
  const auto& p = w->params;
  const auto header = sizeof(*cells) * std::uint64_t(blocks);
  const auto bytes = header + (words ? sizeof(*words) * std::uint64_t(pairs)
                                    : 0);
  const auto capacity = ctx->cached_capacity[rank] / sizeof(*words);
  const auto used = ctx->cached_used[rank] / sizeof(*words);
  const auto limit = scatter ? capacity : (words ? pairs : used);
  if (p.objective || p.max_weight != 1.f || p.n_epochs != 200 ||
      p.negative_sample_rate != 5 || epoch < 0 || epoch >= 200 ||
      (!scatter && !epoch) || ctx->dimensions != 2 ||
      bytes > kUmapCudaScheduleBytes * w->capacity ||
      used > capacity || (scatter && pairs > capacity - used) ||
      !umap_due_ranges(cells, blocks, pairs, base, scatter, words, limit)) {
    set_embedding_error("invalid scheduled CUDA UMAP ranges or parameters");
    return 1;
  }
  if (check_cuda(cudaSetDevice(ctx->devices[rank]),
        "cudaSetDevice(UMAP schedule)")) return 1;
  const auto submit = [&]() {
    auto& seq = ctx->batch_sequence[rank];
    auto& slot = ctx->staged[2 * rank + seq % 2];
    if (slot.submitted && check_cuda(cudaEventSynchronize(slot.done),
          "wait for CUDA UMAP schedule buffer")) return 1;
    std::memcpy(slot.host, cells, header);
    if (words) {
      auto* host = static_cast<char*>(slot.host) + header;
      auto* payload = reinterpret_cast<std::uint64_t*>(host);
      const auto n = static_cast<unsigned>(p.n);
      bool bad = false;
      for (unsigned i = 0; i < pairs; ++i) {
        const auto word = words[i];
        const auto y = unsigned(word >> 32);
        bad |= unsigned(word) >= y || y >= n;
        payload[i] = word;
      }
      if (bad) {
        set_embedding_error("invalid scheduled CUDA UMAP endpoints");
        return 1;
      }
    }
    const auto stream = ctx->upload_streams[rank];
    if (check_cuda(cudaMemcpyAsync(slot.device, slot.host, bytes,
          cudaMemcpyHostToDevice, stream), "upload CUDA UMAP schedule"))
      return 1;
    auto* cache = static_cast<uint2*>(ctx->cached_edges[rank]);
    const auto* q = static_cast<const UmapPairBlock*>(slot.device);
    const auto* data = words ? reinterpret_cast<const uint2*>(
      static_cast<char*>(slot.device) + header) : cache + base;
    if (scatter) {
      umap_due_scatter<<<blocks, 256, 0, stream>>>(q, data, cache);
    } else {
      umap_due_epoch<2><<<blocks, 256, 0, stream>>>(w->layout,
        ctx->deltas[rank], q, data, p, epoch, ctx->delta_scale);
    }
    if (check_cuda(cudaGetLastError(), "CUDA UMAP schedule kernel") ||
        check_cuda(cudaEventRecord(slot.done, stream),
          "record CUDA UMAP schedule buffer")) return 1;
    slot.submitted = true;
    ++seq;
    if (scatter) ctx->cached_used[rank] += sizeof(*words) * pairs;
    return 0;
  };
  const auto status = submit();
  if (check_cuda(cudaSetDevice(ctx->previous_device),
        "cudaSetDevice(UMAP schedule restore)")) return 1;
  return status;
}

extern "C" int fastembedr_massive_umap_multigpu_step(
    void* raw, int rank, const int* heads, const int* tails,
    const float* weights, const float* periods, int edges,
    int epoch) {
  auto* ctx = static_cast<MassiveUmapMultiCudaContext*>(raw);
  if (ctx == nullptr || rank < 0 ||
      rank >= static_cast<int>(ctx->devices.size()) ||
      !ctx->owner_next.empty() || heads == nullptr || tails == nullptr ||
      weights == nullptr || periods == nullptr || edges < 1) {
    set_embedding_error("invalid multi-GPU UMAP edge batch");
    return 1;
  }
  auto* worker = ctx->workers[rank];
  if (edges > worker->capacity || epoch < 0 ||
      epoch >= worker->params.n_epochs) {
    set_embedding_error("multi-GPU UMAP edge batch exceeds capacity");
    return 1;
  }
  if (ctx->cache_enabled && epoch != 0) {
    set_embedding_error("resident UMAP graph cache must replay epochs");
    return 1;
  }
  const int first = rank * ctx->block_rows;
  const int last = first + ctx->block_rows;
  for (int i = 0; i < edges; ++i) {
    if (heads[i] < first || heads[i] >= last ||
        tails[i] < 0 || tails[i] >= ctx->vertices) {
      set_embedding_error("multi-GPU UMAP edge owner is inconsistent");
      return 1;
    }
  }
  if (check_cuda(cudaSetDevice(ctx->devices[rank]),
        "cudaSetDevice(multi-GPU UMAP edges)")) return 1;
  const auto ids_bytes = static_cast<std::size_t>(edges) *
    sizeof(int);
  const auto weights_bytes = static_cast<std::size_t>(edges) *
    sizeof(float);
  auto& batch = ctx->staged[2 * rank +
    (ctx->batch_sequence[rank]++ % 2)];
  if (batch.submitted && check_cuda(cudaEventSynchronize(batch.done),
        "cudaEventSynchronize(UMAP batch reuse)")) return 1;
  auto* host = static_cast<char*>(batch.host);
  std::memcpy(host, heads, ids_bytes);
  std::memcpy(host + ids_bytes, tails, ids_bytes);
  std::memcpy(host + 2 * ids_bytes, periods, weights_bytes);
  const auto payload_bytes = 2 * ids_bytes + weights_bytes;
  const auto offset = ctx->cached_used[rank];
  if (ctx->cache_enabled &&
      ((ctx->bounded_batches && ctx->cached_batches[rank].size() >=
        ctx->cached_batches[rank].capacity()) ||
       offset > ctx->cached_capacity[rank] ||
       payload_bytes > ctx->cached_capacity[rank] - offset)) {
    set_embedding_error("resident UMAP graph cache capacity exceeded");
    return 1;
  }
  auto* device = ctx->cache_enabled ?
    static_cast<char*>(ctx->cached_edges[rank]) + offset :
    static_cast<char*>(batch.device);
  auto stream = ctx->upload_streams[rank];
  if (check_cuda(cudaMemcpyAsync(device, batch.host,
        payload_bytes,
        cudaMemcpyHostToDevice, stream),
        "cudaMemcpyAsync(multi-GPU UMAP batch)")) return 1;
  if (massive_umap_multigpu_launch(ctx, rank, device,
        edges, epoch, stream) ||
      check_cuda(cudaEventRecord(batch.done, stream),
        "cudaEventRecord(UMAP batch)")) return 1;
  if (ctx->cache_enabled) {
    ctx->cached_batches[rank].push_back(edges);
    ctx->cached_used[rank] += payload_bytes;
  }
  batch.submitted = true;
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(multi-GPU UMAP restore)");
}

extern "C" int fastembedr_massive_umap_multigpu_finish_epoch(
    void* raw) {
  auto* ctx = static_cast<MassiveUmapMultiCudaContext*>(raw);
  if (ctx == nullptr) {
    set_embedding_error("invalid multi-GPU UMAP context");
    return 1;
  }
  const auto count = static_cast<std::size_t>(ctx->block_rows) *
    ctx->dimensions;
  const bool distributed = ctx->devices.size() > 1;
  // Enqueue the reductions behind each rank's own edge kernels. NCCL
  // orders the collectives across ranks. No rank reads a partial layout.
  const auto boundary = [&](int phase) {
    for (std::size_t rank = 0; rank < ctx->devices.size(); ++rank) {
      if (check_cuda(cudaSetDevice(ctx->devices[rank]), "UMAP event device") ||
          check_cuda(cudaEventRecord(ctx->clocks[rank].marks[phase],
            ctx->upload_streams[rank]), "UMAP phase boundary")) return 1;
    }
    return 0;
  };
  const bool owned = !ctx->owner_next.empty();
  if (!owned && boundary(1)) return 1;
  if (distributed && !owned) {
    ctx->collectives_pending = true;
    if (massive_umap_nccl_check(ncclGroupStart(),
          "ncclGroupStart(UMAP reduce)")) return 1;
    int failed = 0;
    for (std::size_t rank = 0; rank < ctx->devices.size(); ++rank) {
      failed |= massive_umap_nccl_check(
        ncclReduceScatter(ctx->deltas[rank],
          ctx->deltas[rank] + rank * count, count,
          ncclUint64, ncclSum, ctx->comms[rank], ctx->upload_streams[rank]),
        "ncclReduceScatter(UMAP delta)");
    }
    failed |= massive_umap_nccl_check(ncclGroupEnd(),
      "ncclGroupEnd(UMAP reduce)");
    if (failed) return 1;
  }
  if (!owned && boundary(2)) return 1;
  const int blocks = (ctx->block_rows - 1) / 256 + 1;
  for (std::size_t rank = 0; !owned && rank < ctx->devices.size(); ++rank) {
    if (check_cuda(cudaSetDevice(ctx->devices[rank]),
          "cudaSetDevice(UMAP owner update)")) return 1;
    auto* layout = ctx->workers[rank]->layout + rank * count;
    auto* delta = ctx->deltas[rank] + rank * count;
    const auto stream = ctx->upload_streams[rank];
    if (ctx->dimensions == 3) {
      apply_fixed_delta_layout_kernel<3><<<blocks, 256, 0, stream>>>(
        layout, delta, ctx->block_rows, 16.0f, ctx->delta_scale);
    } else {
      apply_fixed_delta_layout_kernel<2><<<blocks, 256, 0, stream>>>(
        layout, delta, ctx->block_rows, 16.0f, ctx->delta_scale);
    }
    if (check_cuda(cudaGetLastError(), "multi-GPU UMAP owner update"))
      return 1;
  }
  if (boundary(3)) return 1;
  if (distributed) {
    ctx->collectives_pending = true;
    if (massive_umap_nccl_check(ncclGroupStart(),
          "ncclGroupStart(UMAP gather)")) return 1;
    int failed = 0;
    for (std::size_t rank = 0; rank < ctx->devices.size(); ++rank) {
      auto* layout = ctx->workers[rank]->layout;
      auto* source = owned ? ctx->owner_next[rank] : layout + rank * count;
      failed |= massive_umap_nccl_check(
        ncclAllGather(source, layout, count, ncclFloat32,
          ctx->comms[rank], ctx->upload_streams[rank]),
        "ncclAllGather(UMAP layout)");
    }
    failed |= massive_umap_nccl_check(ncclGroupEnd(),
      "ncclGroupEnd(UMAP gather)");
    if (failed) return 1;
  } else if (owned) {
    // All rows belong to this GPU. Both buffers are owned by the context.
    // The stream finishes the epoch before the caller reads the layout.
    std::swap(ctx->workers[0]->layout, ctx->owner_next[0]);
  }
  if (boundary(4)) return 1;
  // A checkpoint or caller may read the complete layout after this return.
  double longest = 0.0;
  for (std::size_t rank = 0; rank < ctx->devices.size(); ++rank) {
    auto& clock = ctx->clocks[rank];
    if (check_cuda(cudaSetDevice(ctx->devices[rank]), "UMAP rank device") ||
        check_cuda(cudaEventSynchronize(clock.marks.back()),
          "UMAP epoch completion")) return 1;
    double collectives = 0.0;
    for (int phase = 0; phase < 4; ++phase) {
      if (!distributed && phase % 2) continue;
      if (owned && (phase == 1 || phase == 2)) continue;
      const int end = owned && phase == 0 ? 3 : phase + 1;
      float ms = 0;
      if (check_cuda(cudaEventElapsedTime(&ms, clock.marks[phase],
            clock.marks[end]), "UMAP phase time")) return 1;
      clock.seconds[phase] += ms * 0.001;
      if (phase % 2) collectives += ms * 0.001;
    }
    longest = std::max(longest, collectives);
  }
  ctx->collectives_pending = false;
  ctx->collective_seconds += longest;
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(multi-GPU UMAP restore)");
}

extern "C" void fastembedr_massive_umap_multigpu_timings(
    void* raw, double* seconds) {
  const auto* ctx = static_cast<MassiveUmapMultiCudaContext*>(raw);
  for (const auto& clock : ctx->clocks)
    seconds = std::copy(clock.seconds.begin(), clock.seconds.end(), seconds);
}

extern "C" double fastembedr_massive_umap_multigpu_collective_seconds(
    void* raw) {
  auto* ctx = static_cast<MassiveUmapMultiCudaContext*>(raw);
  return ctx == nullptr ? 0.0 : ctx->collective_seconds;
}

extern "C" int fastembedr_massive_umap_multigpu_download(
    void* raw, int first, int rows, float* layout) {
  auto* ctx = static_cast<MassiveUmapMultiCudaContext*>(raw);
  if (ctx == nullptr || first < 0 || rows < 1 ||
      first > ctx->vertices - rows) {
    set_embedding_error("invalid multi-GPU UMAP download range");
    return 1;
  }
  if (check_cuda(cudaSetDevice(ctx->devices[0]),
        "cudaSetDevice(multi-GPU UMAP download)")) return 1;
  const int status = fastembedr_massive_umap_cuda_download(
    ctx->workers[0], first, rows, layout);
  if (status != 0) return status;
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(multi-GPU UMAP restore)");
}
#endif

int resolve_cuda_tsne_fft_grid_size(const int n) {
  int grid_size = 512;
  if (n < 20000) grid_size = 256;
  if (n >= 100000) grid_size = 1024;
  const char* grid_env = std::getenv("FASTEMBEDR_TSNE_FFT_GRID");
  if (grid_env != nullptr && grid_env[0] != '\0') {
    const int requested = std::atoi(grid_env);
    if (requested == 32 || requested == 64 || requested == 128 ||
        requested == 256 || requested == 512 || requested == 1024) {
      grid_size = requested;
    }
  }
  return grid_size;
}

extern "C" int fastembedr_cuda_opentsne_fft_grid_size(const int n) {
  return resolve_cuda_tsne_fft_grid_size(n);
}

#include "tsne_fft_3d_cuda.cuh"

struct TsneFft2dIteration {
  const float* current;
  float* gradient;
  cufftComplex* slab;
  double* partial;
  double* stats;
  cufftHandle forward;
  cufftHandle inverse;
  cudaStream_t stream;
  std::uint64_t n;
  int grid_size;
  int fft_size;
  int layout_blocks;
  int point_blocks;
  int fft_blocks;
  int threads;

  template<bool Resident>
  int bounds(bool check_launches) const {
    opentsne_layout_stats_blocks_kernel<<<layout_blocks, threads,
      4u * threads * sizeof(double), stream>>>(
      current, partial, n);
    if (check_launches && check_cuda(cudaGetLastError(),
        "opentsne_layout_stats_blocks_kernel launch")) return 1;
    opentsne_finalize_layout_stats_kernel<<<1, threads,
      4u * threads * sizeof(double), stream>>>(
      partial, stats, layout_blocks, grid_size, Resident ? n : 0);
    if (check_launches && check_cuda(cudaGetLastError(),
        "opentsne_finalize_layout_stats_kernel launch")) return 1;
    return 0;
  }

  template<bool Resident>
  int convolve(bool check_launches, const TsneBin* reduced) const {
    if (!reduced && bounds<Resident>(check_launches)) return 1;
    const auto complex_items = static_cast<std::size_t>(fft_size) *
      fft_size;
    auto* mass = slab;
    auto* mass_x = slab + complex_items;
    auto* mass_y = slab + 2u * complex_items;
    auto* kernel_q = slab + 3u * complex_items;
    auto* kernel_q2 = slab + 4u * complex_items;
    auto* q = slab + 5u * complex_items;
    auto* q2 = slab + 6u * complex_items;
    auto* xq2 = slab + 7u * complex_items;
    auto* yq2 = slab + 8u * complex_items;
    // Each real input and its zero imaginary part share one 64-bit bin.
    auto* bins = reinterpret_cast<TsneBin*>(slab);
    auto* x_bins = bins + complex_items;
    auto* y_bins = x_bins + complex_items;
    opentsne_fft_clear_kernel<<<fft_blocks, threads, 0, stream>>>(
      bins, x_bins, y_bins, kernel_q, kernel_q2,
      stats, fft_size, grid_size);
    if (check_launches && check_cuda(cudaGetLastError(),
        "opentsne_fft_clear_kernel launch")) return 1;
    if (reduced) {
      const auto width = grid_size * sizeof(TsneBin);
      const auto pitch = fft_size * sizeof(TsneBin);
      for (int i = 0; i < 3; ++i) {
        if (check_cuda(cudaMemcpy2DAsync(bins + i * complex_items, pitch,
              reduced + i * grid_size * grid_size, width, width, grid_size,
              cudaMemcpyDeviceToDevice, stream), "pad t-SNE grid")) return 1;
      }
    } else {
      opentsne_fft_scatter_kernel<Resident>
          <<<point_blocks, threads, 0, stream>>>(
        current, bins, x_bins, y_bins, stats, n, grid_size, fft_size, partial);
      if (check_launches && check_cuda(cudaGetLastError(),
          "opentsne_fft_scatter_kernel launch")) return 1;
    }
    if constexpr (Resident) {
      const int blocks = (grid_size * grid_size + threads - 1) / threads;
      tsne_restore_fft_bins<<<dim3(blocks, 3), threads, 0, stream>>>(
        slab, partial, grid_size, fft_size);
      if (check_launches && check_cuda(cudaGetLastError(),
          "tsne_restore_fft_bins launch")) return 1;
    }
    if (check_cufft(cufftExecC2C(forward, slab, slab,
        CUFFT_FORWARD), "cufftExecC2C(opentsne forward batch)")) return 1;
    opentsne_fft_multiply_all_kernel<<<fft_blocks, threads, 0,
      stream>>>(mass, mass_x, mass_y, kernel_q, kernel_q2,
      q, q2, xq2, yq2, static_cast<int>(complex_items));
    if (check_launches && check_cuda(cudaGetLastError(),
        "opentsne_fft_multiply_all_kernel launch")) return 1;
    if (check_cufft(cufftExecC2C(inverse, q, q,
        CUFFT_INVERSE), "cufftExecC2C(opentsne inverse batch)")) return 1;
    return 0;
  }

  template<bool Resident = false, bool Mapped = false>
  int repulsion(bool check_launches, const TsneBin* reduced = nullptr,
      TsneFftTail tail = {}) const {
    if (convolve<Resident>(check_launches, reduced)) return 1;
    const auto items = static_cast<std::size_t>(fft_size) * fft_size;
    const auto* q = slab + 5u * items;
    const float scale = 1.0f / static_cast<float>(items);
    opentsne_fft_sum_q_kernel<Resident, Mapped><<<point_blocks, threads,
      threads * sizeof(double), stream>>>(
      q, current, stats, partial, n, fft_size, grid_size, scale, tail);
    if (check_launches && check_cuda(cudaGetLastError(),
        "opentsne_fft_sum_q_kernel launch")) return 1;
    opentsne_fft_finalize_sum_q_kernel<<<1, threads,
      threads * sizeof(double), stream>>>(
      partial, stats, point_blocks);
    if (check_launches && check_cuda(cudaGetLastError(),
        "opentsne_fft_finalize_sum_q_kernel launch")) return 1;
    return gradient ? interpolate<Resident>(check_launches, false) : 0;
  }

  template<bool Resident>
  int interpolate(bool check_launches, bool add) const {
    const auto items = static_cast<std::size_t>(fft_size) * fft_size;
    opentsne_fft_repulsive_gradient_kernel<Resident><<<point_blocks,
      threads, 0, stream>>>(
      current, gradient, slab + 6u * items, slab + 7u * items,
      slab + 8u * items, stats, n, fft_size, grid_size,
      1.0f / static_cast<float>(items), n, add);
    if (check_launches && check_cuda(cudaGetLastError(),
        "opentsne_fft_repulsive_gradient_kernel launch")) return 1;
    return 0;
  }
};

struct TsneCsrUpload {
  void* host = nullptr;
  int* extra_device = nullptr;
  cudaEvent_t ready = nullptr, done = nullptr;
  bool active = false;
};

struct CompactTsneCudaUpload {
  void* host = nullptr;
  cudaEvent_t ready = nullptr, done = nullptr;
  bool used = false;
};

// File IDs are one-based and row-major. A cached reverse row holds
// zero-based source IDs. Both arrays stay on the device for the fit.
template<bool Fill>
__global__ void tsne_compact_transpose(TsneIncoming graph, int covered,
    TsneOffset* count, std::size_t edges) {
  const auto pos = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pos >= edges) return;
  const int j = graph.out[pos] - 1;
  if (j >= covered) return;
  const auto slot = atomicAdd(count + j, 1ull);
  if (Fill) graph.in[graph.row[j] + slot] = int(pos / kTsneCompactDegree);
}

template<bool Reverse>
__global__ void massive_tsne_compact_attraction(const int* ids,
    const float* current, float* gradient, int first, int rows, float mass,
    TsneIncoming graph = {}, int covered = 0) {
  const int lane = threadIdx.x & 31;
  const auto local = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (local >= static_cast<unsigned int>(rows)) return;
  const auto i = std::size_t(first) + local;
  const bool owner = Reverse && i < std::size_t(covered);
  const auto from = 2 * i;
  const auto start = owner ? graph.row[i] : 0;
  const auto degree = kTsneCompactDegree +
    (owner ? graph.row[i + 1] - start : 0);
  float dx = 0.0f, dy = 0.0f;
  for (TsneOffset p = lane; p < degree; p += 32) {
    const int j = p < kTsneCompactDegree ?
      ids[std::size_t(local) * kTsneCompactDegree + p] - 1 :
      graph.in[start + p - kTsneCompactDegree];
    const auto to = 2 * std::size_t(j);
    const float x = current[from] - current[to];
    const float y = current[from + 1] - current[to + 1];
    const float weight = mass / (1.0f + x * x + y * y);
    const float fx = x * weight, fy = y * weight;
    dx += fx;
    dy += fy;
    if (!Reverse || (p < kTsneCompactDegree && j >= covered)) {
      atomicAdd(gradient + to, -fx);
      atomicAdd(gradient + to + 1, -fy);
    }
  }
  for (int step = 16; step > 0; step >>= 1) {
    dx += __shfl_down_sync(0xffffffffu, dx, step);
    dy += __shfl_down_sync(0xffffffffu, dy, step);
  }
  if (lane == 0) {
    if (owner) {
      gradient[from] += dx;
      gradient[from + 1] += dy;
    } else {
      atomicAdd(gradient + from, dx);
      atomicAdd(gradient + from + 1, dy);
    }
  }
}

struct MassiveTsneCudaContext {
  // Both nonblocking streams may use this allocation immediately. Allocate
  // once, synchronously, outside the iterations to order their first use.
  CudaWorkspace workspace{false};
  cudaStream_t stream = nullptr;
  CudaStreamOwner grid_stream;
  cudaEvent_t repulsion_start = nullptr;
  cudaEvent_t repulsion_end = nullptr;
  cudaEvent_t interpolate_start = nullptr;
  cudaEvent_t interpolate_end = nullptr;
  bool owns_stream = false;
  cudaStream_t compact_transfer = nullptr;
  std::array<CompactTsneCudaUpload, 2> compact_uploads;
  std::size_t compact_slot = 0;
  int compact_first = 0, compact_end = 0;
  std::uint64_t compact_rows = 0;
  TsneIncoming reverse;
  int reverse_rows = 0;
  bool csr_validation_pending = false;
  cudaStream_t csr_transfer = nullptr;
  std::array<TsneCsrUpload, 2> csr_uploads{};
  unsigned int csr_slot = 0;
  cufftHandle forward = 0;
  cufftHandle inverse = 0;
  cufftHandle fft3d = 0;
  float* current = nullptr;
  float* gradient = nullptr;
  float* gains = nullptr;
  float* update = nullptr;
  cufftComplex* slab = nullptr;
  cufftComplex* mass3d = nullptr;
  cufftComplex* kernel3d = nullptr;
  int* bin_head = nullptr;
  int* bin_next = nullptr;
  float* row_q = nullptr;
  float* inv_sum = nullptr;
  double* q_partial = nullptr;
  CudaTsneBounds3d* bounds3d = nullptr;
  CudaTsneGrid3d* params3d = nullptr;
  float* center3d = nullptr;
  double* partial = nullptr;
  double* stats = nullptr;
  int* heads = nullptr;
  int* tails = nullptr;
  float* weights = nullptr;
  int* graph_cache = nullptr;
  bool csr_cache = false;
  std::size_t edge_count = 0;
  std::size_t edges_uploaded = 0;
  std::vector<int> graph_batches;
  int n = 0;
  int state_rows = 0;
  int dimensions = 2;
  int capacity = 0;
  int grid_size = 0;
  int fft_size = 0;
  int point_blocks = 0;
  int layout_blocks = 0;
  int fft_blocks = 0;
  int bound_blocks = 0;
  int bins3d = 0;
  std::size_t cube3d = 0;

  TsneFft2dIteration fft_iteration(cudaStream_t queue, float* grad) const {
    return {current, grad, slab, partial, stats, forward, inverse, queue,
      std::uint64_t(n), grid_size, fft_size, layout_blocks, point_blocks,
      fft_blocks, 256};
  }

  unsigned int* csr_invalid() {
    // Repulsion has finished using stats. The layout update overwrites it.
    return reinterpret_cast<unsigned int*>(stats);
  }

  ~MassiveTsneCudaContext() {
    if (grid_stream.get()) cudaStreamSynchronize(grid_stream.get());
    if (interpolate_start) cudaEventDestroy(interpolate_start);
    if (interpolate_end) cudaEventDestroy(interpolate_end);
    if (csr_transfer != nullptr) {
      cudaStreamSynchronize(csr_transfer);
      cudaStreamSynchronize(stream);
      for (auto& slot : csr_uploads) {
        if (slot.host) cudaFreeHost(slot.host);
        if (slot.extra_device) cudaFree(slot.extra_device);
        if (slot.ready) cudaEventDestroy(slot.ready);
        if (slot.done) cudaEventDestroy(slot.done);
      }
      cudaStreamDestroy(csr_transfer);
    }
    if (compact_transfer) {
      cudaStreamSynchronize(compact_transfer);
      cudaStreamSynchronize(stream);
    }
    for (auto& slot : compact_uploads) {
      if (slot.ready) cudaEventDestroy(slot.ready);
      if (slot.done) cudaEventDestroy(slot.done);
      if (slot.host) cudaFreeHost(slot.host);
    }
    if (compact_transfer) cudaStreamDestroy(compact_transfer);
    if (reverse.row) cudaFree(reverse.row);
    if (fft3d != 0) cufftDestroy(fft3d);
    if (repulsion_start != nullptr) cudaEventDestroy(repulsion_start);
    if (repulsion_end != nullptr) cudaEventDestroy(repulsion_end);
    if (owns_stream && stream != nullptr) cudaStreamDestroy(stream);
    if (graph_cache != nullptr) cudaFree(graph_cache);
  }
};

extern "C" void fastembedr_massive_tsne_cuda_destroy(void* raw) {
  auto* ctx = static_cast<MassiveTsneCudaContext*>(raw);
  if (ctx == nullptr) return;
  if (ctx->stream != nullptr) cudaStreamSynchronize(ctx->stream);
  delete ctx;
}

MassiveTsneCudaContext* massive_tsne_cuda_create_impl(
    std::size_t vertices, int dimensions, int edge_capacity,
    bool fft_enabled,
    bool own_stream, int actual_vertices, int state_rows) {
  embedding_last_error.clear();
  if (vertices < 2 || (dimensions != 2 && dimensions != 3) ||
      state_rows < 1 || state_rows > actual_vertices ||
      actual_vertices < 2 || static_cast<std::size_t>(actual_vertices) >
        vertices ||
      edge_capacity < 1 || edge_capacity > INT_MAX / 3) {
    set_embedding_error("invalid massive CUDA t-SNE dimensions");
    return nullptr;
  }
  auto* ctx = new MassiveTsneCudaContext();
  ctx->n = actual_vertices;
  ctx->state_rows = state_rows;
  ctx->dimensions = dimensions;
  ctx->capacity = edge_capacity;
  ctx->grid_size = dimensions == 3 ?
    (actual_vertices < 5000 ? 16 : 64) :
    resolve_cuda_tsne_fft_grid_size(actual_vertices);
  ctx->fft_size = ctx->grid_size * 2;
  if (dimensions == 3) {
    ctx->bins3d = actual_vertices < 5000 ?
      (ctx->grid_size + 2) / 3 :
      (ctx->grid_size + 1) / 2;
    ctx->cube3d = static_cast<std::size_t>(ctx->fft_size) *
      ctx->fft_size * ctx->fft_size;
  }
  constexpr int threads = 256;
  ctx->point_blocks = (actual_vertices - 1) / threads + 1;
  ctx->layout_blocks = std::min(1024, ctx->point_blocks);
  const std::size_t fft_items = dimensions == 3 ?
    ctx->cube3d : static_cast<std::size_t>(ctx->fft_size) *
      ctx->fft_size;
  ctx->fft_blocks = static_cast<int>((fft_items - 1) /
    threads + 1);
  ctx->bound_blocks = ctx->point_blocks;
  if (!own_stream) {
    if (cuda_execution_stream(ctx->stream)) {
      delete ctx;
      return nullptr;
    }
  } else {
    if (check_cuda(cudaStreamCreateWithFlags(&ctx->stream,
          cudaStreamNonBlocking), "cudaStreamCreate(massive t-SNE)")) {
      delete ctx;
      return nullptr;
    }
    ctx->owns_stream = true;
  }
  if (fft_enabled &&
      (check_cuda(cudaEventCreate(&ctx->repulsion_start),
        "cudaEventCreate(t-SNE repulsion start)") ||
       check_cuda(cudaEventCreate(&ctx->repulsion_end),
        "cudaEventCreate(t-SNE repulsion end)"))) {
    delete ctx;
    return nullptr;
  }
  CudaFftPlanCache* cache = nullptr;
  if (fft_enabled && dimensions == 2) {
    cache = cached_cuda_resource<CudaFftPlanCache>();
    if (cache == nullptr) {
      delete ctx;
      return nullptr;
    }
    // Only the multi-GPU coordinator has both an FFT and a private stream.
    if (own_stream && (ctx->grid_stream.init() ||
        check_cuda(cudaEventCreate(&ctx->interpolate_start),
          "cudaEventCreate(t-SNE interpolation start)") ||
        check_cuda(cudaEventCreate(&ctx->interpolate_end),
          "cudaEventCreate(t-SNE interpolation end)"))) {
      delete ctx;
      return nullptr;
    }
    const auto grid = own_stream ? ctx->grid_stream.get() : ctx->stream;
    if (cache->acquire(ctx->fft_size, grid)) {
      delete ctx;
      return nullptr;
    }
    ctx->forward = cache->forward();
    ctx->inverse = cache->inverse();
  }
  if (fft_enabled && dimensions == 3 &&
      (check_cufft(cufftPlan3d(&ctx->fft3d, ctx->fft_size,
        ctx->fft_size, ctx->fft_size, CUFFT_C2C),
        "cufftPlan3d(massive t-SNE)") ||
       check_cufft(cufftSetStream(ctx->fft3d, ctx->stream),
        "cufftSetStream(massive 3D t-SNE)"))) {
    delete ctx;
    return nullptr;
  }
  const auto n = vertices;
  const std::size_t grid = fft_items;
  const std::size_t layout = n *
    static_cast<std::size_t>(dimensions);
  // All ranks read the global coordinates and contribute to the gradient.
  // File-backed owners keep local velocity and gain rows. Resident
  // row ordering also uses the padded state as scratch during setup.
  const auto state = state_rows == actual_vertices ? layout :
    static_cast<std::size_t>(state_rows) * dimensions;
  const std::size_t partial = static_cast<std::size_t>(
    std::max(ctx->layout_blocks * 4, ctx->point_blocks * 2));
  const std::size_t fft_2d_bytes = fft_enabled && dimensions == 2 ?
    grid * 9u * sizeof(cufftComplex) : 0u;
  const std::size_t fft_3d_bytes = fft_enabled && dimensions == 3 ?
    2u * grid * sizeof(cufftComplex) +
    static_cast<std::size_t>(ctx->bins3d) *
      ctx->bins3d * ctx->bins3d * sizeof(int) +
    n * (sizeof(int) + sizeof(float)) +
    ctx->bound_blocks * sizeof(double) + sizeof(float) : 0u;
  const std::size_t bounds_3d_bytes = dimensions == 3 ?
    ctx->bound_blocks * sizeof(CudaTsneBounds3d) +
    sizeof(CudaTsneGrid3d) + 3u * sizeof(float) : 0u;
  const std::size_t bytes = (layout + state) * 2u * sizeof(float) +
    fft_2d_bytes + fft_3d_bytes + bounds_3d_bytes +
    partial * sizeof(double) +
    4u * sizeof(double) +
    static_cast<std::size_t>(edge_capacity) * 12u +
    (cache == nullptr ? 0u : cache->work_bytes()) + 16u * 256u;
  if (check_embedding_memory_available(bytes,
      "massive CUDA t-SNE allocation") ||
      ctx->workspace.init(bytes, "massive t-SNE")) {
    delete ctx;
    return nullptr;
  }
  const auto work_bytes = cache == nullptr ? 0u : cache->work_bytes();
  void* work = ctx->workspace.alloc<unsigned char>(
    work_bytes, "massive t-SNE cuFFT work");
  if (work_bytes > 0u &&
      (work == nullptr || check_cufft(
        cufftSetWorkArea(ctx->forward, work),
        "cufftSetWorkArea(massive t-SNE forward)") ||
       check_cufft(cufftSetWorkArea(ctx->inverse, work),
        "cufftSetWorkArea(massive t-SNE inverse)"))) {
    delete ctx;
    return nullptr;
  }
  ctx->current = ctx->workspace.alloc<float>(layout, "t-SNE layout");
  ctx->gradient = ctx->workspace.alloc<float>(layout, "t-SNE gradient");
  ctx->gains = ctx->workspace.alloc<float>(state, "t-SNE gains");
  ctx->update = ctx->workspace.alloc<float>(state, "t-SNE update");
  if (fft_enabled && dimensions == 2) {
    ctx->slab = ctx->workspace.alloc<cufftComplex>(9u * grid,
      "t-SNE FFT slab");
  }
  if (dimensions == 3) {
    ctx->bounds3d = ctx->workspace.alloc<CudaTsneBounds3d>(
      ctx->bound_blocks, "t-SNE 3D bounds");
    ctx->params3d = ctx->workspace.alloc<CudaTsneGrid3d>(
      1u, "t-SNE 3D grid parameters");
    ctx->center3d = ctx->workspace.alloc<float>(
      3u, "t-SNE 3D center");
    if (fft_enabled) {
      ctx->mass3d = ctx->workspace.alloc<cufftComplex>(
        grid, "t-SNE 3D mass FFT");
      ctx->kernel3d = ctx->workspace.alloc<cufftComplex>(
        grid, "t-SNE 3D kernel FFT");
      ctx->bin_head = ctx->workspace.alloc<int>(
        static_cast<std::size_t>(ctx->bins3d) *
          ctx->bins3d * ctx->bins3d, "t-SNE 3D bin heads");
      ctx->bin_next = ctx->workspace.alloc<int>(
        n, "t-SNE 3D bin links");
      ctx->row_q = ctx->workspace.alloc<float>(
        n, "t-SNE 3D row Q");
      ctx->inv_sum = ctx->workspace.alloc<float>(
        1u, "t-SNE 3D inverse sum Q");
      ctx->q_partial = ctx->workspace.alloc<double>(
        ctx->bound_blocks, "t-SNE 3D Q partial sums");
    }
  }
  ctx->partial = ctx->workspace.alloc<double>(partial,
    "t-SNE reduction");
  ctx->stats = ctx->workspace.alloc<double>(4u, "t-SNE statistics");
  ctx->heads = ctx->workspace.alloc<int>(edge_capacity, "t-SNE heads");
  ctx->tails = ctx->workspace.alloc<int>(edge_capacity, "t-SNE tails");
  ctx->weights = ctx->workspace.alloc<float>(edge_capacity,
    "t-SNE weights");
  if (ctx->current == nullptr || ctx->gradient == nullptr ||
      ctx->gains == nullptr || ctx->update == nullptr ||
      (fft_enabled && dimensions == 2 && ctx->slab == nullptr) ||
      (dimensions == 3 && (ctx->bounds3d == nullptr ||
        ctx->params3d == nullptr || ctx->center3d == nullptr)) ||
      (fft_enabled && dimensions == 3 &&
        (ctx->mass3d == nullptr || ctx->kernel3d == nullptr ||
         ctx->bin_head == nullptr || ctx->bin_next == nullptr ||
         ctx->row_q == nullptr || ctx->inv_sum == nullptr ||
         ctx->q_partial == nullptr)) ||
      ctx->partial == nullptr || ctx->stats == nullptr ||
      ctx->heads == nullptr || ctx->tails == nullptr ||
      ctx->weights == nullptr ||
      check_cuda(cudaMemsetAsync(ctx->current, 0,
        layout * sizeof(float), ctx->stream),
        "cudaMemsetAsync(massive t-SNE layout)") ||
      check_cuda(cudaMemsetAsync(ctx->gradient, 0,
        layout * sizeof(float), ctx->stream),
        "cudaMemsetAsync(massive t-SNE gradient)") ||
      check_cuda(cudaMemsetAsync(ctx->update, 0,
        state * sizeof(float), ctx->stream),
        "cudaMemsetAsync(massive t-SNE update)")) {
    delete ctx;
    return nullptr;
  }
  fill_float_kernel<<<(state - 1) / threads + 1, threads, 0, ctx->stream>>>(
    ctx->gains, state, 1.0f);
  if (check_cuda(cudaGetLastError(),
      "fill_float_kernel(massive t-SNE gains)") ||
      check_cuda(cudaStreamSynchronize(ctx->stream),
      "cudaStreamSynchronize(massive t-SNE create)")) {
    delete ctx;
    return nullptr;
  }
  return ctx;
}

extern "C" void* fastembedr_massive_tsne_cuda_create(
    int vertices, int dimensions, int edge_capacity) {
  return massive_tsne_cuda_create_impl(vertices, dimensions,
    edge_capacity, true, false, vertices, vertices);
}

extern "C" int fastembedr_massive_tsne_cuda_ids_prepare(
    void* raw, std::uint64_t cached_rows) {
  auto& ctx = *static_cast<MassiveTsneCudaContext*>(raw);
  if (!ctx.compact_end) ctx.compact_end = ctx.n;
  const auto owned = std::uint64_t(ctx.compact_end - ctx.compact_first);
  if (cached_rows > owned || ctx.dimensions != 2 ||
      ctx.capacity < kTsneCompactDegree || ctx.graph_cache != nullptr) {
    set_embedding_error("invalid CUDA compact t-SNE cache request");
    return 1;
  }
  ctx.compact_rows = cached_rows;
  if (cached_rows && check_cuda(cudaMalloc(&ctx.graph_cache,
        cached_rows * kTsneCompactDegree * sizeof(std::uint32_t)),
      "CUDA compact t-SNE cached IDs")) return 1;
  if (cached_rows == owned) return 0;
  if (check_cuda(cudaStreamCreateWithFlags(&ctx.compact_transfer,
        cudaStreamNonBlocking), "CUDA compact t-SNE transfer stream")) return 1;
  for (auto& slot : ctx.compact_uploads) {
    if (check_cuda(cudaMallocHost(&slot.host,
          ctx.capacity * sizeof(std::uint32_t)), "CUDA pinned t-SNE IDs") ||
        check_cuda(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming),
          "CUDA compact t-SNE ready event") ||
        check_cuda(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming),
          "CUDA compact t-SNE done event")) return 1;
  }
  return 0;
}

extern "C" int fastembedr_massive_tsne_cuda_ids_upload(
    void* raw, int first, int rows, const void* ids) {
  auto& ctx = *static_cast<MassiveTsneCudaContext*>(raw);
  if (first < ctx.compact_first || rows < 1 || !ids ||
      std::uint64_t(first - ctx.compact_first) + rows > ctx.compact_rows) {
    set_embedding_error("CUDA compact t-SNE upload exceeds cached rows");
    return 1;
  }
  return check_cuda(cudaMemcpyAsync(ctx.graph_cache +
    std::size_t(first - ctx.compact_first) * kTsneCompactDegree, ids,
    std::size_t(rows) * kTsneCompactDegree * sizeof(std::uint32_t),
    cudaMemcpyHostToDevice, ctx.stream), "CUDA compact t-SNE cache upload") ||
    check_cuda(cudaStreamSynchronize(ctx.stream), "CUDA compact cache ready");
}

extern "C" int fastembedr_massive_tsne_cuda_ids_reverse(
    void* raw, double budget, int iterations, int* rows, double* bytes) {
  auto& c = *static_cast<MassiveTsneCudaContext*>(raw);
  *rows = 0;
  *bytes = 0;
  const auto n = std::size_t(c.n);
  if (c.compact_rows != n || iterations < 64) return 0;
  const auto edges = n * kTsneCompactDegree;
  const auto spare = budget - sizeof(int) * edges;
  constexpr auto row_bytes = 4 * kTsneCompactDegree + sizeof(TsneOffset);
  if (spare <= sizeof(TsneOffset)) return 0;
  int device, l2;
  std::size_t available, total;
  if (check_cuda(cudaGetDevice(&device), "compact t-SNE device") ||
      check_cuda(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize,
        device), "compact t-SNE L2") ||
      check_cuda(cudaMemGetInfo(&available, &total), "compact free memory"))
    return 1;
  const auto room = std::min(double(available - available / 20), spare);
  if (16 * n <= std::size_t(l2) || room <= sizeof(TsneOffset)) return 0;
  const auto slots = std::min(n,
    std::size_t((room - sizeof(TsneOffset)) / row_bytes));
  if (slots * 3 < n) return 0;
  auto& g = c.reverse;
  auto* cursor = reinterpret_cast<TsneOffset*>(c.gradient);
  std::size_t scratch = 0;
  if (check_cuda(cub::DeviceScan::InclusiveSum(nullptr, scratch, cursor,
        cursor, int(slots), c.stream), "size compact reverse scan")) return 1;
  if (scratch > n * sizeof(TsneOffset)) return 0;
  const auto size = slots * row_bytes + sizeof(TsneOffset);
  const auto directory = (slots + 1) * sizeof(TsneOffset);
  const auto status = cudaMalloc(&g.row, size);
  if (status == cudaErrorMemoryAllocation) {
    cudaGetLastError();
    g.row = nullptr;
    return 0;
  }
  if (check_cuda(status, "allocate compact reverse") ||
      check_cuda(cudaMemsetAsync(g.row, 0, directory, c.stream),
        "clear compact incoming counts")) return 1;
  g.out = c.graph_cache;
  g.in = reinterpret_cast<int*>(g.row + slots + 1);
  const unsigned blocks = unsigned((edges - 1) / 256 + 1);
  tsne_compact_transpose<false><<<blocks, 256, 0, c.stream>>>(
    g, int(slots), g.row + 1, edges);
  if (check_cuda(cudaGetLastError(), "count compact incoming edges") ||
      check_cuda(cub::DeviceScan::InclusiveSum(c.gradient, scratch,
        g.row + 1, g.row + 1, int(slots), c.stream),
        "scan compact incoming edges")) return 1;
  // Skew can fill the ID space before the last requested row. Keep only
  // complete rows. The full-coverage case needs a single scalar read.
  int left = 0, right = int(slots);
  while (left < right) {
    const int mid = right == int(slots) ? right :
      left + (right - left + 1) / 2;
    TsneOffset end;
    if (check_cuda(cudaMemcpyAsync(&end, g.row + mid, sizeof(end),
          cudaMemcpyDeviceToHost, c.stream), "read compact boundary") ||
        check_cuda(cudaStreamSynchronize(c.stream), "check reverse size"))
      return 1;
    if (end <= slots * kTsneCompactDegree) left = mid;
    else right = mid - 1;
  }
  if (left * 3ull < n) {
    if (check_cuda(cudaFree(g.row), "release compact reverse")) return 1;
    g = {};
    return 0;
  }
  if (check_cuda(cudaMemsetAsync(cursor, 0, left * sizeof(TsneOffset),
        c.stream), "reset incoming cursors")) return 1;
  tsne_compact_transpose<true><<<blocks, 256, 0, c.stream>>>(
    g, left, cursor, edges);
  if (check_cuda(cudaGetLastError(), "fill compact reverse") ||
      check_cuda(cudaStreamSynchronize(c.stream), "compact reverse ready"))
    return 1;
  *rows = c.reverse_rows = left;
  *bytes = double(size);
  return 0;
}

extern "C" int fastembedr_massive_tsne_cuda_ids_host_slot(
    void* raw, int ahead, void** output) {
  auto& ctx = *static_cast<MassiveTsneCudaContext*>(raw);
  if (ahead < 0 || ahead > 1 || !output || !ctx.compact_transfer) {
    set_embedding_error("Invalid CUDA compact t-SNE host slot");
    return 1;
  }
  const auto index = (ctx.compact_slot + ahead) % ctx.compact_uploads.size();
  auto& slot = ctx.compact_uploads[index];
  // ready fences the host write; done fences the device allocation.
  if (slot.used && check_cuda(cudaEventSynchronize(slot.ready),
        "CUDA compact t-SNE host slot ready")) return 1;
  *output = slot.host;
  return 0;
}

extern "C" int fastembedr_massive_tsne_cuda_ids_attract(
    void* raw, int first, int rows, const void* ids, float exaggeration) {
  auto& ctx = *static_cast<MassiveTsneCudaContext*>(raw);
  // Only storage offsets are local. The kernel uses global coordinates.
  const auto cached_end = ctx.compact_first + ctx.compact_rows;
  if (first < ctx.compact_first || first >= ctx.compact_end || rows < 1 ||
      rows > ctx.compact_end - first ||
      (!ids && std::uint64_t(first) + rows > cached_end) ||
      (ids && (std::uint64_t(first) < cached_end ||
        rows > ctx.capacity / kTsneCompactDegree || !ctx.compact_transfer))) {
    set_embedding_error("invalid CUDA compact t-SNE row batch");
    return 1;
  }
  int* targets = nullptr;
  CompactTsneCudaUpload* slot = nullptr;
  if (ids) {
    const auto index = ctx.compact_slot++ % ctx.compact_uploads.size();
    slot = &ctx.compact_uploads[index];
    targets = index ? ctx.heads : ctx.tails;
    if (slot->used && check_cuda(cudaEventSynchronize(slot->done),
          "CUDA compact t-SNE reuse slot")) return 1;
    const auto bytes = std::size_t(rows) * kTsneCompactDegree * sizeof(int);
    if (slot->host != ids) std::memcpy(slot->host, ids, bytes);
    if (check_cuda(cudaMemcpyAsync(targets, slot->host, bytes,
          cudaMemcpyHostToDevice, ctx.compact_transfer), "CUDA compact IDs") ||
        check_cuda(cudaEventRecord(slot->ready, ctx.compact_transfer),
          "CUDA compact t-SNE mark ready") ||
        check_cuda(cudaStreamWaitEvent(ctx.stream, slot->ready, 0),
          "CUDA compact t-SNE wait for IDs")) return 1;
  } else {
    targets = ctx.graph_cache +
      std::size_t(first - ctx.compact_first) * kTsneCompactDegree;
  }
  const float mass = static_cast<float>(exaggeration /
    (2.0 * ctx.n * kTsneCompactDegree));
  constexpr int threads = 256, warp_rows = threads / 32;
  const auto blocks = (rows - 1) / warp_rows + 1;
  if (ctx.reverse_rows) {
    massive_tsne_compact_attraction<true><<<blocks, threads, 0, ctx.stream>>>(
      targets, ctx.current, ctx.gradient, first, rows, mass, ctx.reverse,
      ctx.reverse_rows);
  } else {
    massive_tsne_compact_attraction<false><<<blocks, threads, 0, ctx.stream>>>(
      targets, ctx.current, ctx.gradient, first, rows, mass);
  }
  if (check_cuda(cudaGetLastError(), "CUDA compact attraction launch"))
    return 1;
  if (!slot) return 0;
  slot->used = true;
  return check_cuda(cudaEventRecord(slot->done, ctx.stream),
                    "CUDA compact t-SNE done");
}

extern "C" int fastembedr_massive_tsne_cuda_upload(
    void* raw, int field, int first, int rows, const float* values) {
  auto* ctx = static_cast<MassiveTsneCudaContext*>(raw);
  if (ctx == nullptr || values == nullptr || field < 0 || field > 2 ||
      first < 0 || rows < 1 ||
      rows > (field == 0 ? ctx->n : ctx->state_rows) - first) {
    set_embedding_error("invalid massive CUDA t-SNE upload");
    return 1;
  }
  float* target = field == 0 ? ctx->current :
    field == 1 ? ctx->update : ctx->gains;
  return check_cuda(cudaMemcpyAsync(target +
      static_cast<std::size_t>(first) * ctx->dimensions,
      values, static_cast<std::size_t>(rows) *
        ctx->dimensions * sizeof(float),
      cudaMemcpyHostToDevice, ctx->stream),
      "cudaMemcpyAsync(massive t-SNE upload)") ||
    check_cuda(cudaStreamSynchronize(ctx->stream),
      "cudaStreamSynchronize(massive t-SNE upload)");
}

int massive_tsne_cuda_repulsion_3d(MassiveTsneCudaContext* ctx) {
  const int n = ctx->n;
  const int threads = 256;
  cudaStream_t stream = ctx->stream;
  cuda_tsne_bounds_blocks_3d<<<ctx->bound_blocks, 1,
    0, stream>>>(ctx->current, ctx->bounds3d, n, threads);
  cuda_tsne_finalize_bounds_3d<<<1, 1, 0, stream>>>(
    ctx->bounds3d, ctx->params3d, ctx->center3d,
    ctx->bound_blocks, n, ctx->grid_size);
  cuda_tsne_clear_fft_3d<<<ctx->fft_blocks, threads,
    0, stream>>>(ctx->mass3d, ctx->kernel3d,
    ctx->bin_head, ctx->fft_size, ctx->bins3d);
  cuda_tsne_kernel_fft_3d<<<ctx->fft_blocks, threads,
    0, stream>>>(ctx->kernel3d, ctx->params3d,
    static_cast<int>(ctx->cube3d));
  cuda_tsne_scatter_fft_3d<<<ctx->point_blocks, threads,
    0, stream>>>(ctx->current, ctx->mass3d,
    ctx->bin_head, ctx->bin_next, ctx->params3d, n);
  if (check_cuda(cudaGetLastError(),
      "massive 3D t-SNE FFT preparation")) return 1;
  if (check_cufft(cufftExecC2C(ctx->fft3d, ctx->mass3d,
        ctx->mass3d, CUFFT_FORWARD),
        "cufftExecC2C(massive 3D mass forward)") ||
      check_cufft(cufftExecC2C(ctx->fft3d, ctx->kernel3d,
        ctx->kernel3d, CUFFT_FORWARD),
        "cufftExecC2C(massive 3D kernel forward)")) return 1;
  cuda_tsne_multiply_fft_3d<<<ctx->fft_blocks, threads,
    0, stream>>>(ctx->mass3d, ctx->kernel3d,
    static_cast<int>(ctx->cube3d));
  if (check_cufft(cufftExecC2C(ctx->fft3d, ctx->mass3d,
        ctx->mass3d, CUFFT_INVERSE),
        "cufftExecC2C(massive 3D inverse)")) return 1;
  const float fft_scale = 1.0f /
    static_cast<float>(ctx->cube3d);
  cuda_tsne_gather_fft_3d<<<ctx->point_blocks, threads,
    0, stream>>>(ctx->current, ctx->mass3d,
    ctx->bin_head, ctx->bin_next, ctx->gradient,
    ctx->row_q, ctx->params3d, n, fft_scale);
  cuda_tsne_sum_q_blocks_3d<<<ctx->bound_blocks, threads,
    0, stream>>>(ctx->row_q, ctx->q_partial, n);
  cuda_tsne_sum_q_3d<<<1, threads, 0, stream>>>(
    ctx->q_partial, ctx->inv_sum, ctx->bound_blocks);
  const auto coordinates = static_cast<std::size_t>(n) * 3;
  cuda_tsne_scale_repulsion_3d<<<(coordinates - 1) / threads + 1,
    threads, 0, stream>>>(ctx->gradient, ctx->inv_sum, coordinates);
  return check_cuda(cudaGetLastError(),
    "massive 3D t-SNE repulsion");
}

template<bool Resident, bool Mapped = false>
static int tsne_cuda_begin(MassiveTsneCudaContext* ctx,
    const TsneBin* reduced, TsneFftTail tail = {}) {
  if (ctx == nullptr) {
    set_embedding_error("invalid massive CUDA t-SNE context");
    return 1;
  }
  const auto grid = ctx->grid_stream.get();
  const auto queue = grid ? grid : ctx->stream;
  // Distributed deposition already recorded the FFT start on the owner.
  if (!reduced && check_cuda(cudaEventRecord(ctx->repulsion_start, queue),
        "cudaEventRecord(t-SNE repulsion start)")) return 1;
  int status = 0;
  if (ctx->dimensions == 3) {
    status = massive_tsne_cuda_repulsion_3d(ctx);
  } else {
    // With a separate grid stream, defer interpolation until attraction
    // finishes. Both streams only read the previous global layout.
    const auto repulsion = ctx->fft_iteration(
      queue, grid ? nullptr : ctx->gradient);
    status = repulsion.repulsion<Resident, Mapped>(true, reduced, tail);
  }
  if (status != 0) return status;
  return check_cuda(cudaEventRecord(ctx->repulsion_end, queue),
    "cudaEventRecord(t-SNE repulsion end)");
}

extern "C" int fastembedr_massive_tsne_cuda_begin(void* raw) {
  auto* ctx = static_cast<MassiveTsneCudaContext*>(raw);
  return tsne_cuda_begin<false>(ctx, nullptr);
}

extern "C" int fastembedr_massive_tsne_cuda_repulsion_ms(
    void* raw, float* elapsed_ms) {
  auto* ctx = static_cast<MassiveTsneCudaContext*>(raw);
  if (ctx == nullptr || elapsed_ms == nullptr ||
      ctx->repulsion_start == nullptr ||
      ctx->repulsion_end == nullptr) {
    set_embedding_error("invalid massive CUDA t-SNE FFT timer");
    return 1;
  }
  if (check_cuda(cudaEventElapsedTime(elapsed_ms,
    ctx->repulsion_start, ctx->repulsion_end),
    "cudaEventElapsedTime(t-SNE repulsion)")) return 1;
  if (ctx->grid_stream.get()) {
    float ms = 0.0f;
    if (check_cuda(cudaEventElapsedTime(&ms, ctx->interpolate_start,
          ctx->interpolate_end),
          "cudaEventElapsedTime(t-SNE interpolation)")) return 1;
    *elapsed_ms += ms;
  }
  return 0;
}

// Return 1 for an admitted cache, 0 for bounded streaming, and -1 on error.
extern "C" int fastembedr_massive_tsne_cuda_cache_begin(void* raw,
    std::uint64_t edges, double cache_budget, std::uint64_t* csr_edges) {
  auto* ctx = static_cast<MassiveTsneCudaContext*>(raw);
  if (ctx == nullptr || ctx->graph_cache != nullptr) {
    set_embedding_error("invalid file-backed t-SNE graph cache request");
    return -1;
  }
  constexpr std::size_t reserve = 512u * 1024u * 1024u;
  constexpr std::size_t edge_bytes = 2 * sizeof(int) + sizeof(float);
  if (edges == 0 || edges > SIZE_MAX / edge_bytes) return 0;
  std::size_t free = 0, total = 0;
  if (check_cuda(cudaMemGetInfo(&free, &total),
        "cudaMemGetInfo(file-backed t-SNE cache)")) return -1;
  auto bytes = static_cast<std::size_t>(edges) * edge_bytes;
  if (csr_edges) {
    const double limit = cache_budget >= 0 ? cache_budget :
      std::numeric_limits<double>::infinity();
    *csr_edges = umap_csr_cache_edges(edges, ctx->capacity, 0, limit, free);
    if (!*csr_edges) return 0;
    edges = *csr_edges;
    bytes = static_cast<std::size_t>(edges) * 8;
  } else if (free <= reserve || bytes > (free - reserve) / 2u) return 0;
  if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&ctx->graph_cache),
        bytes), "cudaMalloc(file-backed t-SNE graph cache)")) return -1;
  ctx->edge_count = static_cast<std::size_t>(edges);
  ctx->csr_cache = csr_edges != nullptr;
  return 1;
}

void massive_tsne_cuda_launch_attraction(MassiveTsneCudaContext* ctx,
    const int* heads, const int* tails, const float* weights, int edges,
    float exaggeration) {
  const int blocks = (edges - 1) / 256 + 1;
  if (ctx->dimensions == 3) {
    massive_tsne_attractive_3d_kernel<<<blocks, 256, 0, ctx->stream>>>(
      heads, tails, weights, ctx->current, ctx->gradient, edges, exaggeration);
  } else {
    massive_tsne_attractive_kernel<<<blocks, 256, 0, ctx->stream>>>(
      heads, tails, weights, ctx->current, ctx->gradient, edges, exaggeration);
  }
}

extern "C" int fastembedr_massive_tsne_cuda_cache_replay(void* raw,
    float exaggeration) {
  auto* ctx = static_cast<MassiveTsneCudaContext*>(raw);
  if (ctx == nullptr || ctx->graph_cache == nullptr || ctx->csr_cache ||
      ctx->edges_uploaded != ctx->edge_count ||
      !std::isfinite(exaggeration) || exaggeration <= 0.0f) {
    set_embedding_error("incomplete file-backed t-SNE graph cache");
    return 1;
  }
  const int* heads = ctx->graph_cache;
  const int* tails = heads + ctx->edge_count;
  const float* weights = reinterpret_cast<const float*>(tails + ctx->edge_count);
  for (int count : ctx->graph_batches) {
    massive_tsne_cuda_launch_attraction(ctx, heads, tails, weights,
      count, exaggeration);
    if (check_cuda(cudaGetLastError(),
          "file-backed t-SNE cached attraction launch")) return 1;
    heads += count;
    tails += count;
    weights += count;
  }
  return check_cuda(cudaStreamSynchronize(ctx->stream),
    "cudaStreamSynchronize(file-backed t-SNE graph cache)");
}

extern "C" int fastembedr_massive_tsne_cuda_attract(
    void* raw, const int* heads, const int* tails,
    const float* weights, int edges, float exaggeration) {
  auto* ctx = static_cast<MassiveTsneCudaContext*>(raw);
  if (ctx == nullptr || ctx->csr_cache || heads == nullptr || tails == nullptr ||
      weights == nullptr || edges < 1 || edges > ctx->capacity ||
      !std::isfinite(exaggeration) || exaggeration <= 0.0f) {
    set_embedding_error("invalid massive CUDA t-SNE edge batch");
    return 1;
  }
  const auto items = static_cast<std::size_t>(edges);
  const auto bytes = items * sizeof(float);
  auto* d_heads = ctx->heads;
  auto* d_tails = ctx->tails;
  auto* d_weights = ctx->weights;
  if (ctx->graph_cache != nullptr) {
    if (items > ctx->edge_count - ctx->edges_uploaded) {
      set_embedding_error("file-backed t-SNE graph exceeds cache capacity");
      return 1;
    }
    d_heads = ctx->graph_cache + ctx->edges_uploaded;
    d_tails = d_heads + ctx->edge_count;
    d_weights = reinterpret_cast<float*>(d_tails + ctx->edge_count);
  }
  if (check_cuda(cudaMemcpyAsync(d_heads, heads, bytes,
        cudaMemcpyHostToDevice, ctx->stream),
        "cudaMemcpyAsync(massive t-SNE heads)") ||
      check_cuda(cudaMemcpyAsync(d_tails, tails, bytes,
        cudaMemcpyHostToDevice, ctx->stream),
        "cudaMemcpyAsync(massive t-SNE tails)") ||
      check_cuda(cudaMemcpyAsync(d_weights, weights, bytes,
        cudaMemcpyHostToDevice, ctx->stream),
        "cudaMemcpyAsync(massive t-SNE weights)")) return 1;
  massive_tsne_cuda_launch_attraction(ctx, d_heads, d_tails, d_weights,
    edges, exaggeration);
  if (check_cuda(cudaGetLastError(), "massive t-SNE attraction launch") ||
      check_cuda(cudaStreamSynchronize(ctx->stream),
        "cudaStreamSynchronize(massive t-SNE attraction)")) return 1;
  if (ctx->graph_cache != nullptr) {
    ctx->edges_uploaded += items;
    ctx->graph_batches.push_back(edges);
  }
  return 0;
}

extern "C" int fastembedr_massive_tsne_cuda_pipeline_begin(void* raw) {
  auto* ctx = static_cast<MassiveTsneCudaContext*>(raw);
  if (ctx == nullptr || ctx->csr_transfer != nullptr) {
    set_embedding_error("invalid CUDA t-SNE CSR pipeline request");
    return 1;
  }
  const auto bytes = static_cast<std::size_t>(ctx->capacity) * 12;
  if (check_cuda(cudaStreamCreateWithFlags(&ctx->csr_transfer,
        cudaStreamNonBlocking), "CUDA t-SNE CSR transfer stream")) return 1;
  for (auto& slot : ctx->csr_uploads) {
    if (check_cuda(cudaHostAlloc(&slot.host, bytes, cudaHostAllocDefault),
          "CUDA t-SNE pinned CSR buffer") ||
        check_cuda(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming),
          "CUDA t-SNE CSR upload event") ||
        check_cuda(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming),
          "CUDA t-SNE CSR completion event")) return 1;
  }
  return check_cuda(cudaMalloc(&ctx->csr_uploads[1].extra_device, bytes),
                    "CUDA t-SNE second CSR device buffer");
}

extern "C" int fastembedr_massive_tsne_cuda_attract_rows(
    void* raw, int first_row, int rows, const int* row_ends,
    const void* indices, const void* weights, int edges, float exaggeration,
    std::uint64_t graph_offset, bool symmetric, bool pipelined) {
  auto* ctx = static_cast<MassiveTsneCudaContext*>(raw);
  if (ctx == nullptr || (ctx->graph_cache != nullptr && !ctx->csr_cache) ||
      row_ends == nullptr || ((indices == nullptr) != (weights == nullptr)) ||
      first_row < 0 || first_row >= ctx->n ||
      rows < 1 || rows > ctx->n - first_row || rows > ctx->capacity ||
      edges < 1 || edges > ctx->capacity ||
      !std::isfinite(exaggeration) || exaggeration <= 0.0f ||
      (pipelined && (!symmetric || ctx->csr_transfer == nullptr))) {
    set_embedding_error("invalid massive CUDA t-SNE CSR batch");
    return 1;
  }
  const bool cached = ctx->csr_cache &&
    umap_csr_cache_contains(ctx->edge_count, graph_offset, edges);
  if ((!cached && indices == nullptr) ||
      (cached && indices && graph_offset != ctx->edges_uploaded) ||
      (cached && !indices &&
       !umap_csr_cache_contains(ctx->edges_uploaded, graph_offset, edges))) {
    set_embedding_error("invalid CUDA t-SNE CSR cache access");
    return 1;
  }
  auto* d_tails = ctx->tails;
  auto* d_weights = ctx->weights;
  auto* d_heads = ctx->heads;
  auto transfer = ctx->stream;
  TsneCsrUpload* slot = nullptr;
  if (pipelined) {
    slot = &ctx->csr_uploads[ctx->csr_slot++ % ctx->csr_uploads.size()];
    if (slot->active && check_cuda(cudaEventSynchronize(slot->done),
        "CUDA t-SNE CSR recycling")) return 1;
    transfer = ctx->csr_transfer;
    if (slot->extra_device != nullptr) {
      d_heads = slot->extra_device;
      d_tails = d_heads + ctx->capacity;
      d_weights = reinterpret_cast<float*>(d_tails + ctx->capacity);
    }
  }
  if (cached) {
    d_tails = ctx->graph_cache + graph_offset;
    d_weights = reinterpret_cast<float*>(d_tails + ctx->edge_count);
  }
  if (!ctx->csr_validation_pending) {
    if (check_cuda(cudaMemsetAsync(ctx->csr_invalid(), 0, sizeof(unsigned int),
          ctx->stream), "CUDA t-SNE CSR validation reset")) return 1;
    ctx->csr_validation_pending = true;
  }
  const auto edge_bytes = static_cast<std::size_t>(edges) * sizeof(float);
  const auto row_bytes = static_cast<std::size_t>(rows) * sizeof(int);
  if (slot != nullptr) {
    auto* staging = static_cast<unsigned char*>(slot->host);
    std::memcpy(staging, row_ends, row_bytes);
    row_ends = reinterpret_cast<const int*>(staging);
    if (indices) {
      std::memcpy(staging + row_bytes, indices, edge_bytes);
      std::memcpy(staging + row_bytes + edge_bytes, weights, edge_bytes);
      indices = staging + row_bytes;
      weights = staging + row_bytes + edge_bytes;
    }
  }
  if (check_cuda(cudaMemcpyAsync(d_heads, row_ends, row_bytes,
        cudaMemcpyHostToDevice, transfer), "CUDA t-SNE CSR offsets") ||
      (indices && (check_cuda(cudaMemcpyAsync(d_tails, indices, edge_bytes,
        cudaMemcpyHostToDevice, transfer), "CUDA t-SNE CSR indices") ||
      check_cuda(cudaMemcpyAsync(d_weights, weights, edge_bytes,
        cudaMemcpyHostToDevice, transfer), "CUDA t-SNE CSR weights"))))
    return 1;
  if (slot && (check_cuda(cudaEventRecord(slot->ready, transfer),
         "CUDA t-SNE CSR uploaded event") ||
      check_cuda(cudaStreamWaitEvent(ctx->stream, slot->ready, 0),
         "CUDA t-SNE CSR upload dependency"))) return 1;
  constexpr int threads = 256;
  constexpr int rows_per_block = threads / 32;
  const int blocks = (rows - 1) / rows_per_block + 1;
  if (symmetric) {
    massive_tsne_attractive_rows_kernel<2, true>
      <<<blocks, threads, 0, ctx->stream>>>(d_heads, d_tails, d_weights,
        ctx->current, ctx->gradient, first_row, rows, edges, ctx->n,
        ctx->csr_invalid(), exaggeration);
  } else if (ctx->dimensions == 3) {
    massive_tsne_attractive_rows_kernel<3><<<blocks, threads, 0, ctx->stream>>>(
      ctx->heads, d_tails, d_weights, ctx->current, ctx->gradient,
      first_row, rows, edges, ctx->n, ctx->csr_invalid(), exaggeration);
  } else {
    massive_tsne_attractive_rows_kernel<2><<<blocks, threads, 0, ctx->stream>>>(
      ctx->heads, d_tails, d_weights, ctx->current, ctx->gradient,
      first_row, rows, edges, ctx->n, ctx->csr_invalid(), exaggeration);
  }
  if (check_cuda(cudaGetLastError(), "massive CUDA t-SNE CSR launch")) return 1;
  if (slot) {
    slot->active = true;
    return check_cuda(cudaEventRecord(slot->done, ctx->stream),
                      "CUDA t-SNE CSR done event");
  }
  if (check_cuda(cudaStreamSynchronize(ctx->stream), "CUDA t-SNE CSR batch"))
    return 1;
  if (cached && indices) ctx->edges_uploaded += edges;
  return 0;
}

extern "C" int fastembedr_massive_tsne_cuda_finish(
    void* raw, float learning_rate, float momentum,
    float min_gain, float max_step_norm) {
  auto* ctx = static_cast<MassiveTsneCudaContext*>(raw);
  if (ctx == nullptr || !std::isfinite(learning_rate) ||
      learning_rate <= 0.0f || !std::isfinite(momentum) ||
      momentum < 0.0f || !std::isfinite(min_gain) ||
      min_gain <= 0.0f || max_step_norm <= 0.0f) {
    set_embedding_error("invalid massive CUDA t-SNE update");
    return 1;
  }
  if (ctx->csr_validation_pending) {
    unsigned int invalid = 0;
    if (check_cuda(cudaMemcpyAsync(&invalid, ctx->csr_invalid(),
          sizeof(invalid), cudaMemcpyDeviceToHost, ctx->stream),
          "CUDA t-SNE CSR validation result") ||
        check_cuda(cudaStreamSynchronize(ctx->stream),
          "CUDA t-SNE CSR validation wait")) return 1;
    ctx->csr_validation_pending = false;
    if (invalid != 0u) {
      set_embedding_error("CSR graph has invalid targets or weights.");
      return 1;
    }
  }
  if (ctx->dimensions == 3) {
    cuda_tsne_update_3d<<<ctx->point_blocks, 256,
      0, ctx->stream>>>(ctx->current, ctx->gradient,
      ctx->gains, ctx->update, ctx->n, learning_rate,
      momentum, min_gain, max_step_norm);
    cuda_tsne_bounds_blocks_3d<<<ctx->bound_blocks, 1,
      0, ctx->stream>>>(ctx->current, ctx->bounds3d,
      ctx->n, 256);
    cuda_tsne_finalize_bounds_3d<<<1, 1,
      0, ctx->stream>>>(ctx->bounds3d, ctx->params3d,
      ctx->center3d, ctx->bound_blocks, ctx->n,
      ctx->grid_size);
    cuda_tsne_center_3d<<<ctx->point_blocks, 256,
      0, ctx->stream>>>(ctx->current, ctx->center3d,
      ctx->n);
    return check_cuda(cudaGetLastError(),
        "massive 3D t-SNE update") ||
      check_cuda(cudaStreamSynchronize(ctx->stream),
        "cudaStreamSynchronize(massive 3D t-SNE)");
  }
  opentsne_update_reduce_kernel<<<ctx->point_blocks, 256,
    2u * 256u * sizeof(double), ctx->stream>>>(ctx->current,
    ctx->gradient, ctx->gains, ctx->update, ctx->partial, ctx->n,
    learning_rate, momentum, min_gain, max_step_norm);
  if (check_cuda(cudaGetLastError(),
      "opentsne_update_reduce_kernel(massive)")) return 1;
  tsne_finalize_mean_kernel<<<1, 256,
    2u * 256u * sizeof(double), ctx->stream>>>(ctx->partial,
    ctx->stats, ctx->point_blocks, ctx->n);
  if (check_cuda(cudaGetLastError(),
      "tsne_finalize_mean_kernel(massive)")) return 1;
  tsne_center_kernel<<<ctx->point_blocks, 256, 0,
    ctx->stream>>>(ctx->current, ctx->stats, ctx->n);
  return check_cuda(cudaGetLastError(),
      "tsne_center_kernel(massive)") ||
    check_cuda(cudaStreamSynchronize(ctx->stream),
      "cudaStreamSynchronize(massive t-SNE iteration)");
}

extern "C" int fastembedr_massive_tsne_cuda_download(
    void* raw, int field, int first, int rows, float* values) {
  auto* ctx = static_cast<MassiveTsneCudaContext*>(raw);
  if (ctx == nullptr || values == nullptr || field < 0 || field > 2 ||
      first < 0 || rows < 1 ||
      rows > (field == 0 ? ctx->n : ctx->state_rows) - first) {
    set_embedding_error("invalid massive CUDA t-SNE download");
    return 1;
  }
  const float* source = field == 0 ? ctx->current :
    field == 1 ? ctx->update : ctx->gains;
  return check_cuda(cudaMemcpyAsync(values, source +
      static_cast<std::size_t>(first) * ctx->dimensions,
      static_cast<std::size_t>(rows) * ctx->dimensions *
        sizeof(float),
      cudaMemcpyDeviceToHost, ctx->stream),
      "cudaMemcpyAsync(massive t-SNE download)") ||
    check_cuda(cudaStreamSynchronize(ctx->stream),
      "cudaStreamSynchronize(massive t-SNE download)");
}

// Three packed columns. Hosts send only the rows belonging to this rank.
static __global__ void tsne_repair_shard(int* ids, int rows, int first,
    const int* page, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int row = page[i] - 1 - first;
  const auto at = std::size_t(kTsneCompactDegree - 2) * rows + row;
  ids[at] = page[count + i];
  ids[at + rows] = page[2 * count + i];
}

// Use unused space in the initial layout for bounded uploads. The same
// stream consumes each page before the next page or layout overwrites it.
static int tsne_upload_repairs(int* ids, float* current, int n, int first,
    int rows, TsneCudaCorrections corrections, cudaStream_t stream) {
  static_assert(sizeof(int) == sizeof(float) && alignof(int) <= alignof(float));
  auto send = [&](const int* const* columns, int count) {
    auto* page = reinterpret_cast<int*>(current);
    for (int col = 0; col < 3; ++col) {
      if (check_cuda(cudaMemcpyAsync(page + col * count, columns[col],
            std::size_t(count) * sizeof(int), cudaMemcpyHostToDevice,
            stream), "copy t-SNE corrections")) return 1;
    }
    tsne_repair_shard<<<(count + 255) / 256, 256, 0, stream>>>(
      ids, rows, first, page, count);
    return check_cuda(cudaGetLastError(), "apply t-SNE corrections");
  };
  return corrections.pages(n, first, rows, send);
}

#ifdef FASTEMBEDR_HAS_NCCL
struct MassiveTsneStageSlot {
  void* host = nullptr;
  void* device = nullptr;
  cudaEvent_t done = nullptr;
  bool submitted = false;
};

struct MassiveTsneCachedBatch {
  std::size_t offset = 0;
  int edges = 0;
};

struct TsneAssist {
  bool ordered_rows = false;
  int first = 0, rows = 0;
  TsneOffset begin = 0, edges = 0;
  std::size_t bytes = 0;
  void* allocation = nullptr;
  int* selected = nullptr;
  float2* result = nullptr;
  TsneIncoming graph;
};

struct MassiveTsneKnnShard {
  bool ordered_rows = false;
  TsneAssist assist;
  std::size_t scan_bytes = 0;
  TsneIncoming incoming;
  TsneOffset incoming_edges = 0;
  cudaEvent_t centered = nullptr, gathered = nullptr;
  cudaEvent_t bounds_ready = nullptr, bins_ready = nullptr;
  double bounds_seconds = 0.0, bin_seconds = 0.0;
  double gathered_seconds = 0.0, joined_seconds = 0.0;
  double interpolation_seconds = 0.0;
  int* order = nullptr;
  float2* grouped = nullptr;
  int* indices = nullptr;
  void* distances = nullptr;
  float* probabilities = nullptr;
  int* invalid = nullptr;
  cudaEvent_t start = nullptr, end = nullptr;
  double attraction_seconds = 0.0;
  int rows = 0;
  int first = 0;
  int k = 0;
  int offset = 0;
  bool ready = false;
};

// Canonical is the legacy path. Initial follows a canonical upload,
// gathered follows NCCL, restoring is queued on the grid stream and
// restored means the FFT owner is ready for canonical host reads.
enum class TsneLayout { canonical, initial, gathered, restoring, restored };

struct MassiveTsneMultiCudaContext {
  TsneLayout layout = TsneLayout::canonical;
  bool file_backed = false;
  int uploaded_rows = 0;
  unsigned wire_limit = 0;
  int delta_steps = 0, raw_steps = 0;
  std::uint64_t sent_bytes = 0;
  int n = 0;
  int dimensions = 2;
  int block_rows = 0;
  int previous_device = 0;
  std::vector<int> devices;
  std::vector<MassiveTsneCudaContext*> workers;
  std::vector<ncclComm_t> comms;
  std::vector<MassiveTsneStageSlot> staged;
  std::vector<std::uint64_t> batch_sequence;
  bool cache_enabled = false;
  std::vector<void*> cached_edges;
  std::vector<std::size_t> cached_capacity;
  std::vector<std::size_t> cached_used;
  std::vector<std::vector<MassiveTsneCachedBatch>> cached_batches;
  std::vector<MassiveTsneKnnShard> knn_shards;
  std::size_t grid_bytes = 0, deposit_bytes = 0;
  cudaEvent_t deposited = nullptr;
  bool bins_pending = false, reduce_ahead = false;
  int reduction_steps = 0;
  int lookahead_steps = 0, mapped_steps = 0;
  double deposit_seconds = 0.0;
  cudaEvent_t grid_packed = nullptr, grid_sent = nullptr;
  cudaEvent_t slices_done = nullptr, grid_ready = nullptr;
  double slice_seconds = 0.0, grid_wait_seconds = 0.0;
  double pack_seconds = 0.0, broadcast_seconds = 0.0;
  bool collectives_pending = false;
};

#include "tsne_nccl_group.cuh"
#include "tsne_owned_grid.cuh"

// Wait for the one global FFT only after launching every attraction shard.
static int tsne_grid_join(MassiveTsneMultiCudaContext& ctx) {
  auto& w = *ctx.workers[0];
  const auto fft = w.fft_iteration(w.stream, w.gradient);
  return check_cuda(cudaSetDevice(ctx.devices[0]), "t-SNE grid join") ||
    check_cuda(cudaStreamWaitEvent(w.stream, w.repulsion_end, 0),
      "t-SNE wait for grid") ||
    check_cuda(cudaEventRecord(w.interpolate_start, w.stream),
      "t-SNE interpolation start") ||
    (ctx.knn_shards.front().ready ? fft.interpolate<true>(true, true) :
      fft.interpolate<false>(true, true)) ||
    check_cuda(cudaEventRecord(w.interpolate_end, w.stream),
      "t-SNE interpolation end");
}

extern "C" void fastembedr_massive_tsne_multigpu_destroy(void* raw) {
  auto* ctx = static_cast<MassiveTsneMultiCudaContext*>(raw);
  if (ctx == nullptr) return;
  tsne_abort_pending(*ctx);
  for (std::size_t rank = 0; rank < ctx->devices.size(); ++rank) {
    cudaSetDevice(ctx->devices[rank]);
    if (ctx->workers[rank] != nullptr) {
      cudaStreamSynchronize(ctx->workers[rank]->stream);
      if (ctx->workers[rank]->grid_stream.get())
        cudaStreamSynchronize(ctx->workers[rank]->grid_stream.get());
    }
    if (!rank) {
      if (ctx->deposited) cudaEventDestroy(ctx->deposited);
      if (ctx->grid_sent) cudaEventDestroy(ctx->grid_sent);
      if (ctx->slices_done) cudaEventDestroy(ctx->slices_done);
      if (ctx->grid_ready) cudaEventDestroy(ctx->grid_ready);
      if (ctx->grid_packed) cudaEventDestroy(ctx->grid_packed);
    }
    for (int slot = 0; slot < 2; ++slot) {
      auto& batch = ctx->staged[2 * rank + slot];
      if (batch.done != nullptr) cudaEventDestroy(batch.done);
      if (batch.device != nullptr) cudaFree(batch.device);
      if (batch.host != nullptr) cudaFreeHost(batch.host);
    }
    if (rank < ctx->cached_edges.size() &&
        ctx->cached_edges[rank] != nullptr)
      cudaFree(ctx->cached_edges[rank]);
    if (rank < ctx->knn_shards.size()) {
      auto& shard = ctx->knn_shards[rank];
      if (shard.bounds_ready) cudaEventDestroy(shard.bounds_ready);
      if (shard.bins_ready) cudaEventDestroy(shard.bins_ready);
      if (shard.centered) cudaEventDestroy(shard.centered);
      if (shard.gathered) cudaEventDestroy(shard.gathered);
      if (shard.assist.allocation) cudaFree(shard.assist.allocation);
      if (shard.grouped) cudaFree(shard.grouped);
      if (shard.incoming.row) cudaFree(shard.incoming.row);
      if (shard.incoming.out) cudaFree(shard.incoming.out);
      if (shard.incoming.in) cudaFree(shard.incoming.in);
      if (shard.start) cudaEventDestroy(shard.start);
      if (shard.end) cudaEventDestroy(shard.end);
      if (shard.indices != nullptr) cudaFree(shard.indices);
      if (shard.distances != nullptr) cudaFree(shard.distances);
      if (shard.probabilities != nullptr)
        cudaFree(shard.probabilities);
      if (shard.invalid != nullptr) cudaFree(shard.invalid);
    }
    if (ctx->comms[rank] != nullptr)
      ncclCommDestroy(ctx->comms[rank]);
    fastembedr_massive_tsne_cuda_destroy(ctx->workers[rank]);
  }
  cudaSetDevice(ctx->previous_device);
  delete ctx;
}

extern "C" void* fastembedr_massive_tsne_multigpu_ids_owner(
    void* raw, int rank) {
  auto* ctx = static_cast<MassiveTsneMultiCudaContext*>(raw);
  if (!ctx || rank < 0 || std::size_t(rank) >= ctx->workers.size() ||
      !ctx->workers[rank]->compact_end) {
    set_embedding_error("invalid multi-GPU compact t-SNE owner");
    return nullptr;
  }
  if (check_cuda(cudaSetDevice(ctx->devices[rank]),
        "cudaSetDevice(t-SNE ID owner)")) return nullptr;
  return ctx->workers[rank];
}

extern "C" void* fastembedr_massive_tsne_multigpu_create(
    int n, int dimensions, int edge_capacity,
    const int* devices, int device_count, TsneTeamSetup* setup,
    int compact_cache_rows, std::uint64_t* direct_grid_bytes,
    bool file_backed) {
  embedding_last_error.clear();
  if (direct_grid_bytes) *direct_grid_bytes = 0;
  if (n < 2 || (dimensions != 2 && dimensions != 3) ||
      edge_capacity < 1 || compact_cache_rows < -1 ||
      (compact_cache_rows >= 0 && dimensions != 2) ||
      (setup && (file_backed || compact_cache_rows >= 0)) ||
      devices == nullptr || device_count < 2 || device_count > n) {
    set_embedding_error("invalid multi-GPU t-SNE request");
    return nullptr;
  }
  int available = 0;
  int previous = 0;
  if (check_cuda(cudaGetDeviceCount(&available),
        "cudaGetDeviceCount(t-SNE)") ||
      check_cuda(cudaGetDevice(&previous),
        "cudaGetDevice(t-SNE)")) return nullptr;
  for (int rank = 0; rank < device_count; ++rank) {
    if (devices[rank] < 0 || devices[rank] >= available) {
      set_embedding_error("multi-GPU t-SNE device is unavailable");
      return nullptr;
    }
    for (int other = 0; other < rank; ++other) {
      if (devices[rank] == devices[other]) {
        set_embedding_error("multi-GPU t-SNE devices must be distinct");
        return nullptr;
      }
    }
  }
  const int block = (n - 1) / device_count + 1;
  const auto padded = static_cast<std::size_t>(block) * device_count;
  if (static_cast<std::int64_t>(n) <=
        static_cast<std::int64_t>(device_count - 1) * block) {
    set_embedding_error("multi-GPU t-SNE needs rows on every device");
    return nullptr;
  }
  auto* ctx = new MassiveTsneMultiCudaContext();
  ctx->file_backed = file_backed || compact_cache_rows >= 0;
  ctx->n = n;
  ctx->dimensions = dimensions;
  ctx->block_rows = block;
  ctx->previous_device = previous;
  ctx->devices.assign(devices, devices + device_count);
  ctx->workers.resize(device_count, nullptr);
  ctx->comms.resize(device_count, nullptr);
  ctx->staged.resize(2 * device_count);
  ctx->batch_sequence.resize(device_count, 0);
  ctx->cached_edges.resize(device_count, nullptr);
  ctx->cached_capacity.resize(device_count, 0);
  ctx->cached_used.resize(device_count, 0);
  ctx->cached_batches.resize(device_count);
  ctx->knn_shards.resize(device_count);
  for (int rank = 0; rank < device_count; ++rank) {
    if (check_cuda(cudaSetDevice(devices[rank]),
          "cudaSetDevice(t-SNE create)")) {
      fastembedr_massive_tsne_multigpu_destroy(ctx);
      return nullptr;
    }
    ctx->workers[rank] = massive_tsne_cuda_create_impl(
      padded, dimensions, edge_capacity, rank == 0, true, n,
      ctx->file_backed ? block : n);
    if (!ctx->workers[rank]) {
      fastembedr_massive_tsne_multigpu_destroy(ctx);
      return nullptr;
    }
    if (compact_cache_rows >= 0) {
      auto* worker = ctx->workers[rank];
      worker->compact_first = rank * block;
      const int rows = std::min(block, n - worker->compact_first);
      worker->compact_end = worker->compact_first + rows;
      ctx->knn_shards[rank].first = worker->compact_first;
      ctx->knn_shards[rank].rows = rows;
      if (fastembedr_massive_tsne_cuda_ids_prepare(
            worker, std::min(rows, compact_cache_rows))) {
        fastembedr_massive_tsne_multigpu_destroy(ctx);
        return nullptr;
      }
      continue;
    }
    const auto batch_bytes = static_cast<std::size_t>(
      edge_capacity) * 3u * sizeof(float);
    if (check_embedding_memory_available(2u * batch_bytes,
          "multi-GPU t-SNE staged batches")) {
      fastembedr_massive_tsne_multigpu_destroy(ctx);
      return nullptr;
    }
    for (int slot = 0; slot < 2; ++slot) {
      auto& batch = ctx->staged[2 * rank + slot];
      if (check_cuda(cudaHostAlloc(&batch.host, batch_bytes,
            cudaHostAllocDefault), "cudaHostAlloc(t-SNE batch)") ||
          check_cuda(cudaMalloc(&batch.device, batch_bytes),
            "cudaMalloc(t-SNE batch)") ||
          check_cuda(cudaEventCreateWithFlags(&batch.done,
            cudaEventDisableTiming),
            "cudaEventCreate(t-SNE batch)")) {
        fastembedr_massive_tsne_multigpu_destroy(ctx);
        return nullptr;
      }
    }
  }
  if (compact_cache_rows >= 0) {
    const auto payload = tsne_grid_payload(device_count, block,
      ctx->workers[0]->grid_size, true);
    if (payload && tsne_deposit_workspace(*ctx)) {
      if (tsne_prepare_owner_grid(*ctx, payload) ||
          check_cuda(cudaEventCreate(&ctx->grid_ready),
            "t-SNE grid ready event")) {
        fastembedr_massive_tsne_multigpu_destroy(ctx);
        return nullptr;
      }
      if (direct_grid_bytes) *direct_grid_bytes = ctx->grid_bytes;
    }
  }
  const auto status = setup ?
    setup->take(ctx->devices, ctx->comms) :
    ncclCommInitAll(ctx->comms.data(), device_count, devices);
  if (massive_umap_nccl_check(status, "ncclCommInitAll(t-SNE)")) {
    fastembedr_massive_tsne_multigpu_destroy(ctx);
    return nullptr;
  }
  cudaSetDevice(previous);
  return ctx;
}

namespace tsne_team {
static int prepare_upload(MassiveTsneMultiCudaContext&);
}

// Preserve global checkpoint order. Split file-backed velocities and gains
// at owner boundaries, even when a host transfer spans several owners.
template <typename Value, typename Transfer>
int tsne_multigpu_transfer(void* raw, int field, int first, int rows,
    Value* values, bool broadcast, Transfer transfer) {
  auto* ctx = static_cast<MassiveTsneMultiCudaContext*>(raw);
  if (!ctx || !values || field < 0 || field > 2 || first < 0 ||
      rows < 1 || rows > ctx->n - first) {
    set_embedding_error("invalid multi-GPU t-SNE transfer");
    return 1;
  }
  const int block = ctx->block_rows;
  const bool shard = field && ctx->file_backed;
  const int begin = shard ? first / block : 0;
  const int end = shard ? (first + rows - 1) / block + 1 :
    (broadcast ? static_cast<int>(ctx->devices.size()) : 1);
  int status = 0;
  for (int rank = begin; rank < end; ++rank) {
    const int origin = shard ? rank * block : 0;
    const int skip = std::max(0, origin - first);
    const int local = first + skip - origin;
    const int take = shard ? std::min(rows - skip, block - local) : rows;
    if (check_cuda(cudaSetDevice(ctx->devices[rank]),
          "cudaSetDevice(t-SNE transfer)") ||
        transfer(ctx->workers[rank], field, local, take,
          values + static_cast<std::size_t>(skip) * ctx->dimensions)) {
      status = 1;
      break;
    }
  }
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(t-SNE restore)") || status;
}

extern "C" int fastembedr_massive_tsne_multigpu_upload(
    void* raw, int field, int first, int rows, const float* values) {
  auto* ctx = static_cast<MassiveTsneMultiCudaContext*>(raw);
  if (ctx == nullptr || values == nullptr) {
    set_embedding_error("invalid multi-GPU t-SNE upload");
    return 1;
  }
  if (field == 0) {
    ctx->bins_pending = false;
    if (tsne_team::prepare_upload(*ctx)) return 1;
    // File inputs arrive in row order, including checkpoint restores.
    // Upload once to the root and publish the live rows in one collective.
    if (ctx->file_backed && first != ctx->uploaded_rows) {
      set_embedding_error("out-of-order file-backed t-SNE layout");
      return 1;
    }
    if (ctx->file_backed || (first == 0 && rows == ctx->n &&
          ctx->dimensions == 2 && ctx->knn_shards.front().ready)) {
      if (check_cuda(cudaSetDevice(ctx->devices.front()), "t-SNE root") ||
          fastembedr_massive_tsne_cuda_upload(ctx->workers.front(),
            field, first, rows, values)) return 1;
      ctx->uploaded_rows = first + rows;
      if (ctx->uploaded_rows == ctx->n && tsne_initial_broadcast(*ctx,
            std::size_t(ctx->n) * ctx->dimensions)) return 1;
      return check_cuda(cudaSetDevice(ctx->previous_device),
        "restore t-SNE device");
    }
  }
  return tsne_multigpu_transfer(raw, field, first, rows, values, true,
    fastembedr_massive_tsne_cuda_upload);
}

extern "C" int fastembedr_massive_tsne_multigpu_knn_upload(
    void* raw, int rank, int k, int offset,
    const int* indices, const void* distances,
    int distance_bytes, float perplexity, bool uniform,
    TsneCudaCorrections corrections) {
  auto* ctx = static_cast<MassiveTsneMultiCudaContext*>(raw);
  if (ctx == nullptr || ctx->dimensions != 2 || rank < 0 ||
      rank >= static_cast<int>(ctx->devices.size()) ||
      k < 1 || k > 256 || (offset != 0 && offset != 1) ||
      indices == nullptr || distances == nullptr ||
      (uniform && perplexity != k) ||
      (corrections.count && (!uniform || offset != 1 || distance_bytes != 4 ||
        k != kTsneCompactDegree || !corrections.ids || !corrections.rows ||
        corrections.count < 0 || corrections.count > ctx->n)) ||
      (distance_bytes != 4 && distance_bytes != 8) ||
      !std::isfinite(perplexity) || perplexity <= 0.0f) {
    set_embedding_error("invalid multi-GPU t-SNE KNN upload");
    return 1;
  }
  auto& shard = ctx->knn_shards[rank];
  if (shard.indices != nullptr) {
    set_embedding_error("multi-GPU t-SNE KNN shard already uploaded");
    return 1;
  }
  const int first = rank * ctx->block_rows;
  const int rows = std::min(ctx->block_rows, ctx->n - first);
  const std::size_t items = static_cast<std::size_t>(rows) * k;
  const auto index_bytes = items * sizeof(int);
  const auto distance_size = items * distance_bytes;
  auto* worker = ctx->workers[rank];
  if (check_cuda(cudaSetDevice(ctx->devices[rank]),
        "cudaSetDevice(t-SNE KNN upload)")) return 1;
  if (check_cuda(cudaEventCreate(&shard.start),
        "cudaEventCreate(t-SNE attraction start)") ||
      check_cuda(cudaEventCreate(&shard.end),
        "cudaEventCreate(t-SNE attraction end)") ||
      check_cuda(cudaMalloc(
        reinterpret_cast<void**>(&shard.indices), index_bytes),
        "cudaMalloc(t-SNE KNN indices)")) return 1;
  if (!uniform && (
      check_cuda(cudaMalloc(&shard.distances, distance_size),
        "cudaMalloc(t-SNE KNN distances)") ||
      check_cuda(cudaMalloc(
        reinterpret_cast<void**>(&shard.probabilities),
        items * sizeof(float)),
        "cudaMalloc(t-SNE KNN probabilities)") ||
      check_cuda(cudaMalloc(
        reinterpret_cast<void**>(&shard.invalid), sizeof(int)),
        "cudaMalloc(t-SNE KNN validation)"))) return 1;
  shard.rows = rows;
  shard.first = first;
  shard.k = k;
  shard.offset = offset;
  for (int col = 0; col < k; ++col) {
    const auto source = static_cast<std::size_t>(col) * ctx->n + first;
    const auto target = static_cast<std::size_t>(col) * rows;
    if (check_cuda(cudaMemcpyAsync(shard.indices + target,
          indices + source, static_cast<std::size_t>(rows) *
            sizeof(int), cudaMemcpyHostToDevice, worker->stream),
          "cudaMemcpyAsync(t-SNE KNN indices)")) return 1;
    if (uniform) continue;
    auto* destination = static_cast<char*>(shard.distances) +
      target * distance_bytes;
    const auto* origin = static_cast<const char*>(distances) +
      source * distance_bytes;
    if (check_cuda(cudaMemcpyAsync(destination, origin,
          static_cast<std::size_t>(rows) * distance_bytes,
          cudaMemcpyHostToDevice, worker->stream),
          "cudaMemcpyAsync(t-SNE KNN distances)")) return 1;
  }
  if (tsne_upload_repairs(shard.indices, worker->current, ctx->n, first,
        rows, corrections, worker->stream)) return 1;
  if (uniform) return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(t-SNE uniform upload restore)");
  if (check_cuda(cudaMemsetAsync(shard.invalid, 0, sizeof(int),
        worker->stream), "cudaMemsetAsync(t-SNE KNN validation)")) return 1;
  const int blocks = (rows - 1) / 256 + 1;
  if (distance_bytes == 8) {
    opentsne_affinity_sparse_kernel<double>
        <<<blocks, 256, 0, worker->stream>>>(
          shard.indices, static_cast<const double*>(shard.distances),
          shard.probabilities, rows, k, offset, perplexity,
          ctx->n, first, shard.invalid);
  } else {
    opentsne_affinity_sparse_kernel<float>
        <<<blocks, 256, 0, worker->stream>>>(
          shard.indices, static_cast<const float*>(shard.distances),
          shard.probabilities, rows, k, offset, perplexity,
          ctx->n, first, shard.invalid);
  }
  if (check_cuda(cudaGetLastError(),
        "opentsne_affinity_sparse_kernel(t-SNE shard)")) return 1;
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(t-SNE KNN upload restore)");
}

#include "tsne_rows.cuh"
#include "tsne_team_order.cuh"
#include "tsne_layout_exchange.cuh"
#include "tsne_incoming_shards.cuh"
#include "tsne_assist.cuh"

extern "C" int fastembedr_massive_tsne_multigpu_knn_ready(
    void* raw, bool gather, bool* enabled, double* incoming,
    std::uint64_t* grid_bytes, double* assists, std::uint64_t* deposit_bytes) {
  if (!enabled || !incoming || !grid_bytes || !assists || !deposit_bytes)
    return 1;
  *enabled = false;
  auto* ctx = static_cast<MassiveTsneMultiCudaContext*>(raw);
  if (ctx == nullptr || ctx->dimensions != 2) {
    set_embedding_error("invalid multi-GPU t-SNE KNN context");
    return 1;
  }
  for (int rank = 0; rank < static_cast<int>(ctx->devices.size());
       ++rank) {
    auto& shard = ctx->knn_shards[rank];
    if (shard.indices == nullptr ||
        check_cuda(cudaSetDevice(ctx->devices[rank]),
          "cudaSetDevice(t-SNE KNN ready)") ||
        check_cuda(cudaStreamSynchronize(ctx->workers[rank]->stream),
          "cudaStreamSynchronize(t-SNE KNN affinity)")) return 1;
    int invalid = 0;
    if (shard.invalid &&
        check_cuda(cudaMemcpy(&invalid, shard.invalid, sizeof(int),
          cudaMemcpyDeviceToHost),
          "cudaMemcpy(t-SNE KNN validation)")) return 1;
    if (invalid != 0) {
      set_embedding_error(invalid == 2 ?
        "CUDA t-SNE requires a valid non-self neighbor in every row" :
        "invalid multi-GPU t-SNE neighbor or distance");
      return 1;
    }
    if (shard.probabilities) gather = false;
    shard.ready = true;
  }
  const auto& root = *ctx->workers[0];
  const auto payload = gather && root.grid_stream.get() ?
    tsne_grid_payload(int(ctx->devices.size()), ctx->block_rows,
                      root.grid_size) : 0;
  const auto ranks = ctx->devices.size();
  std::fill(assists, assists + 5 * ranks, 0.0);
  if (payload && tsne_prepare_incoming(*ctx, *enabled, assists + 3 * ranks))
    return 1;
  if (*enabled && tsne_prepare_owner_grid(*ctx, payload)) return 1;
  if (*enabled && tsne_team::enable_exchange(*ctx)) return 1;
  if (*enabled && tsne_assist::prepare(*ctx, assists)) return 1;
  if (*enabled && tsne_rows::prepare(*ctx, assists)) return 1;
  if (*enabled && tsne_delta::prepare(*ctx)) return 1;
  if (ctx->knn_shards[0].assist.selected &&
      (check_cuda(cudaSetDevice(ctx->devices[0]), "t-SNE return marker") ||
       check_cuda(cudaEventCreate(&ctx->slices_done),
         "create t-SNE return marker") ||
       check_cuda(cudaEventCreate(&ctx->grid_ready),
         "create t-SNE grid wait marker"))) return 1;
  *grid_bytes = ctx->grid_bytes;
  *deposit_bytes = ctx->deposit_bytes;
  for (std::size_t r = 0; r < ctx->knn_shards.size(); ++r)
    incoming[r] = double(ctx->knn_shards[r].incoming_edges);
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(t-SNE KNN ready restore)");
}

extern "C" int fastembedr_massive_tsne_multigpu_knn_attract(
    void* raw, int rank, float exaggeration) {
  auto* ctx = static_cast<MassiveTsneMultiCudaContext*>(raw);
  if (ctx == nullptr || ctx->dimensions != 2 || rank < 0 ||
      rank >= static_cast<int>(ctx->devices.size()) ||
      !std::isfinite(exaggeration) || exaggeration <= 0.0f) {
    set_embedding_error("invalid multi-GPU t-SNE KNN attraction");
    return 1;
  }
  const auto& shard = ctx->knn_shards[rank];
  if (!shard.ready) {
    set_embedding_error("multi-GPU t-SNE KNN affinity is not ready");
    return 1;
  }
  auto* worker = ctx->workers[rank];
  const std::size_t edges = static_cast<std::size_t>(shard.rows) *
    shard.k;
  const auto blocks = static_cast<unsigned int>(
    (edges + 255u) / 256u);
  if (check_cuda(cudaSetDevice(ctx->devices[rank]),
        "cudaSetDevice(t-SNE KNN attraction)") ||
      check_cuda(cudaEventRecord(shard.start, worker->stream),
        "cudaEventRecord(t-SNE attraction start)")) return 1;
  const auto weight = static_cast<float>(
    0.5 / (static_cast<double>(ctx->n) * shard.k));
  if (shard.incoming.out) {
    const auto* xy = reinterpret_cast<const float2*>(worker->current);
    auto* grad = reinterpret_cast<float2*>(worker->gradient);
    if (tsne_team::initial_layout(*ctx, rank, xy)) return 1;
    const auto& a = shard.assist;
    if (a.selected) {
      tsne_team::independent<true><<<(a.rows - 1) / 8 + 1, 256,
        0, worker->stream>>>(a.graph, shard.grouped, a.result, a.rows,
        shard.order, exaggeration * weight, a.first, a.selected,
        a.ordered_rows);
      if (check_cuda(cudaGetLastError(), "t-SNE root slice") ||
          tsne_assist::mark_ready(*ctx, rank)) return 1;
    }
    if (rank || !a.selected)
      tsne_team::independent<false><<<(shard.rows - 1) / 8 + 1, 256,
        0, worker->stream>>>(shard.incoming, shard.grouped, grad,
        shard.rows, shard.order, exaggeration * weight, shard.first,
        nullptr, shard.ordered_rows);
  } else {
    opentsne_sparse_attractive_kernel
        <<<blocks, 256, 0, worker->stream>>>(
          shard.indices, shard.probabilities, worker->current,
          worker->gradient, shard.rows, shard.k, shard.offset,
          ctx->n, shard.first, exaggeration, weight);
  }
  if (check_cuda(cudaGetLastError(),
        "opentsne_sparse_attractive_kernel(t-SNE shard)") ||
      check_cuda(cudaEventRecord(shard.end, worker->stream),
        "cudaEventRecord(t-SNE attraction end)")) return 1;
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(t-SNE KNN attraction restore)");
}

extern "C" int fastembedr_massive_tsne_multigpu_begin(void* raw) {
  auto* ctx = static_cast<MassiveTsneMultiCudaContext*>(raw);
  if (!ctx || (ctx->file_backed && ctx->uploaded_rows != ctx->n)) {
    set_embedding_error("invalid multi-GPU t-SNE context");
    return 1;
  }
  const auto& root = ctx->knn_shards.front();
  // Only the resident 2D owner path has both a reduced grid and an
  // exchanged layout. Keep "gathered" until a host read needs the tail.
  const bool mapped = ctx->layout == TsneLayout::gathered &&
    ctx->deposit_bytes && root.ready && ctx->n > int(kTsneDirectMassRows);
  if (check_cuda(cudaSetDevice(ctx->devices[0]),
        "cudaSetDevice(t-SNE FFT)") ||
      (!mapped && tsne_team::restore_root(*ctx, false))) return 1;
  const TsneBin* reduced = nullptr;
  if (ctx->deposit_bytes && tsne_deposit_grid(*ctx, reduced, mapped)) return 1;
  if (mapped) {
    if (tsne_cuda_begin<true, true>(ctx->workers[0], reduced,
          {root.grouped, root.order, root.rows})) return 1;
    ++ctx->mapped_steps;
  } else if ((root.ready || reduced) ?
      tsne_cuda_begin<true>(ctx->workers[0], reduced) :
      tsne_cuda_begin<false>(ctx->workers[0], nullptr)) return 1;
  const auto padded = ctx->devices.size() * ctx->block_rows;
  const bool overlap = ctx->workers[0]->grid_stream.get() != nullptr;
  if (ctx->grid_bytes) {
    if (tsne_pack_owner_grid(*ctx)) return 1;
    // Only the resident gather overwrites full owner rows. Direct IDs
    // still need zeroed global gradients after the integer reduction.
    if (root.ready) return check_cuda(cudaSetDevice(ctx->previous_device),
      "cudaSetDevice(t-SNE restore)");
  }
  if (!overlap && static_cast<std::size_t>(ctx->n) != padded &&
      check_cuda(cudaMemsetAsync(ctx->workers[0]->gradient +
        static_cast<std::size_t>(ctx->dimensions) * ctx->n, 0,
        static_cast<std::size_t>(padded - ctx->n) *
          ctx->dimensions * sizeof(float),
        ctx->workers[0]->stream),
        "cudaMemsetAsync(t-SNE padded gradient)")) return 1;
  for (std::size_t rank = overlap ? 0 : 1; rank < ctx->devices.size();
       ++rank) {
    if (check_cuda(cudaSetDevice(ctx->devices[rank]),
          "cudaSetDevice(t-SNE gradient)") ||
        check_cuda(cudaMemsetAsync(ctx->workers[rank]->gradient, 0,
          padded * ctx->dimensions * sizeof(float),
          ctx->workers[rank]->stream),
          "cudaMemsetAsync(t-SNE gradient)")) return 1;
  }
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(t-SNE restore)");
}

extern "C" int fastembedr_massive_tsne_multigpu_repulsion_ms(
    void* raw, float* elapsed_ms) {
  auto* ctx = static_cast<MassiveTsneMultiCudaContext*>(raw);
  if (ctx == nullptr || elapsed_ms == nullptr) {
    set_embedding_error("invalid multi-GPU t-SNE FFT timer");
    return 1;
  }
  if (check_cuda(cudaSetDevice(ctx->devices[0]),
        "cudaSetDevice(t-SNE FFT timer)")) return 1;
  auto* root = ctx->workers[0];
  if (ctx->grid_bytes) {
    // Owner timing now covers both interpolation and the local update.
    if (check_cuda(cudaEventElapsedTime(elapsed_ms, root->repulsion_start,
          root->repulsion_end), "time t-SNE FFT before sharing")) return 1;
  } else if (fastembedr_massive_tsne_cuda_repulsion_ms(root, elapsed_ms)) {
    return 1;
  }
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(t-SNE FFT timer restore)");
}

extern "C" int fastembedr_massive_tsne_multigpu_cache_begin(
    void* raw, const unsigned long long* rank_edges) {
  auto* ctx = static_cast<MassiveTsneMultiCudaContext*>(raw);
  if (ctx == nullptr || rank_edges == nullptr || ctx->cache_enabled) {
    set_embedding_error("invalid resident t-SNE graph cache request");
    return -1;
  }
  constexpr std::size_t reserve = 512u * 1024u * 1024u;
  for (std::size_t rank = 0; rank < ctx->devices.size(); ++rank) {
    if (rank_edges[rank] > SIZE_MAX / 12u) {
      set_embedding_error("resident t-SNE graph cache size overflow");
      return -1;
    }
    if (check_cuda(cudaSetDevice(ctx->devices[rank]),
          "cudaSetDevice(t-SNE graph cache admission)")) return -1;
    const auto bytes = static_cast<std::size_t>(rank_edges[rank]) * 12u;
    std::size_t free = 0, total = 0;
    if (check_cuda(cudaMemGetInfo(&free, &total),
          "cudaMemGetInfo(t-SNE graph cache admission)")) return -1;
    if (free <= reserve ||
        bytes > (free - reserve) / (ctx->file_backed ? 1u : 2u)) {
      return check_cuda(cudaSetDevice(ctx->previous_device),
        "cudaSetDevice(t-SNE graph cache restore)") ? -1 : 0;
    }
    ctx->cached_capacity[rank] = bytes;
  }
  for (std::size_t rank = 0; rank < ctx->devices.size(); ++rank) {
    if (ctx->cached_capacity[rank] == 0) continue;
    if (check_cuda(cudaSetDevice(ctx->devices[rank]),
          "cudaSetDevice(t-SNE graph cache allocation)") ||
        check_cuda(cudaMalloc(&ctx->cached_edges[rank],
          ctx->cached_capacity[rank]),
          "cudaMalloc(t-SNE resident graph cache)")) return -1;
  }
  ctx->cache_enabled = true;
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(t-SNE graph cache restore)") ? -1 : 1;
}

int massive_tsne_multigpu_launch(MassiveTsneMultiCudaContext* ctx,
    int rank, const char* device, int edges, float exaggeration) {
  const auto bytes = static_cast<std::size_t>(edges) * 4u;
  auto* heads = reinterpret_cast<const int*>(device);
  auto* tails = reinterpret_cast<const int*>(device + bytes);
  auto* weights = reinterpret_cast<const float*>(device + 2u * bytes);
  auto* worker = ctx->workers[rank];
  const int blocks = (edges - 1) / 256 + 1;
  if (ctx->dimensions == 3) {
    massive_tsne_attractive_3d_kernel<<<blocks, 256, 0,
      worker->stream>>>(heads, tails, weights,
      worker->current, worker->gradient, edges, exaggeration);
  } else {
    massive_tsne_attractive_kernel<<<blocks, 256, 0,
      worker->stream>>>(heads, tails, weights,
      worker->current, worker->gradient, edges, exaggeration);
  }
  return check_cuda(cudaGetLastError(),
    "multi-GPU t-SNE attraction launch");
}

extern "C" int fastembedr_massive_tsne_multigpu_cache_replay(
    void* raw, int rank, float exaggeration) {
  auto* ctx = static_cast<MassiveTsneMultiCudaContext*>(raw);
  if (ctx == nullptr || !ctx->cache_enabled || rank < 0 ||
      rank >= static_cast<int>(ctx->devices.size()) ||
      !std::isfinite(exaggeration) || exaggeration <= 0.0f) {
    set_embedding_error("invalid resident t-SNE graph cache replay");
    return 1;
  }
  if (check_cuda(cudaSetDevice(ctx->devices[rank]),
        "cudaSetDevice(t-SNE graph cache replay)")) return 1;
  const auto* base = static_cast<const char*>(ctx->cached_edges[rank]);
  if (ctx->cached_used[rank] != ctx->cached_capacity[rank]) {
    set_embedding_error("incomplete t-SNE graph cache");
    return 1;
  }
  for (const auto& batch : ctx->cached_batches[rank]) {
    if (massive_tsne_multigpu_launch(ctx, rank,
          base + batch.offset, batch.edges, exaggeration)) return 1;
  }
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(t-SNE graph cache restore)");
}

extern "C" int fastembedr_massive_tsne_multigpu_attract(
    void* raw, int rank, const int* heads, const int* tails,
    const float* weights, int edges, float exaggeration) {
  auto* ctx = static_cast<MassiveTsneMultiCudaContext*>(raw);
  if (ctx == nullptr || rank < 0 ||
      rank >= static_cast<int>(ctx->devices.size()) ||
      heads == nullptr || tails == nullptr || weights == nullptr ||
      edges < 1 || !std::isfinite(exaggeration) ||
      exaggeration <= 0.0f) {
    set_embedding_error("invalid multi-GPU t-SNE edge batch");
    return 1;
  }
  auto* worker = ctx->workers[rank];
  if (edges > worker->capacity) {
    set_embedding_error("multi-GPU t-SNE edge batch exceeds capacity");
    return 1;
  }
  const int first = rank * ctx->block_rows;
  const int last = first + std::min(ctx->n - first, ctx->block_rows);
  for (int i = 0; i < edges; ++i) {
    if (heads[i] < first || heads[i] >= last ||
        tails[i] < 0 || tails[i] >= ctx->n) {
      set_embedding_error("multi-GPU t-SNE edge owner is inconsistent");
      return 1;
    }
  }
  if (check_cuda(cudaSetDevice(ctx->devices[rank]),
        "cudaSetDevice(t-SNE attraction)")) return 1;
  auto& batch = ctx->staged[2 * rank +
    (ctx->batch_sequence[rank]++ % 2)];
  if (batch.submitted && check_cuda(cudaEventSynchronize(batch.done),
        "cudaEventSynchronize(t-SNE batch reuse)")) return 1;
  const auto bytes = static_cast<std::size_t>(edges) * sizeof(float);
  auto* host = static_cast<char*>(batch.host);
  std::memcpy(host, heads, bytes);
  std::memcpy(host + bytes, tails, bytes);
  std::memcpy(host + 2 * bytes, weights, bytes);
  const auto payload_bytes = 3u * bytes;
  const auto offset = ctx->cached_used[rank];
  // A file-backed owner may retain just a prefix of complete rows.
  const bool retain = ctx->cache_enabled &&
    (!ctx->file_backed || offset != ctx->cached_capacity[rank]);
  if (retain &&
      (offset > ctx->cached_capacity[rank] ||
       payload_bytes > ctx->cached_capacity[rank] - offset)) {
    set_embedding_error("t-SNE graph cache capacity exceeded");
    return 1;
  }
  auto* device = retain ?
    static_cast<char*>(ctx->cached_edges[rank]) + offset :
    static_cast<char*>(batch.device);
  if (check_cuda(cudaMemcpyAsync(device, batch.host,
        payload_bytes, cudaMemcpyHostToDevice, worker->stream),
        "cudaMemcpyAsync(t-SNE staged batch)")) return 1;
  if (massive_tsne_multigpu_launch(ctx, rank, device,
        edges, exaggeration) ||
      check_cuda(cudaEventRecord(batch.done, worker->stream),
        "cudaEventRecord(t-SNE batch)")) return 1;
  if (retain) {
    ctx->cached_batches[rank].push_back({offset, edges});
    ctx->cached_used[rank] += payload_bytes;
  }
  batch.submitted = true;
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(t-SNE restore)");
}

extern "C" int fastembedr_massive_tsne_multigpu_finish(
    void* raw, float learning_rate, float momentum,
    float min_gain, float max_step_norm, bool another_step) {
  auto* ctx = static_cast<MassiveTsneMultiCudaContext*>(raw);
  if (ctx == nullptr || !std::isfinite(learning_rate) ||
      learning_rate <= 0.0f || !std::isfinite(momentum) ||
      momentum < 0.0f || !std::isfinite(min_gain) ||
      min_gain <= 0.0f || max_step_norm <= 0.0f) {
    set_embedding_error("invalid multi-GPU t-SNE update");
    return 1;
  }
  const auto count = static_cast<std::size_t>(ctx->block_rows) *
    ctx->dimensions;
  if (ctx->grid_bytes && !ctx->workers[0]->compact_end) {
    if (tsne_join_reduction(*ctx)) return 1;
    if (ctx->slices_done) {
      // Reuse the communicator on the FFT stream only after all returns.
      auto& root = *ctx->workers[0];
      if (tsne_assist::collect(*ctx) ||
          check_cuda(cudaSetDevice(ctx->devices[0]), "t-SNE slice root") ||
          check_cuda(cudaEventRecord(ctx->slices_done, root.stream),
            "finish t-SNE returns") ||
          check_cuda(cudaStreamWaitEvent(root.grid_stream.get(),
            ctx->slices_done, 0), "order t-SNE collectives") ||
          check_cuda(cudaEventRecord(ctx->grid_ready,
            root.grid_stream.get()), "time t-SNE return wait")) return 1;
    }
    if (tsne_share_owner_grid(*ctx)) return 1;
  } else {
    // Add each row's repulsion exactly once, after this rank's attraction.
    if (!ctx->grid_bytes && ctx->workers[0]->grid_stream.get() &&
        tsne_grid_join(*ctx)) return 1;
    if (tsne_nccl_group(*ctx, "reduce t-SNE gradient", [&](int rank) {
      auto* w = ctx->workers[rank];
      return ncclReduceScatter(w->gradient, w->gradient + rank * count,
        count, ncclFloat32, ncclSum, ctx->comms[rank], w->stream);
    })) return 1;
    if (ctx->grid_bytes && tsne_share_owner_grid(*ctx)) return 1;
  }
  for (int rank = 0; rank < static_cast<int>(ctx->devices.size());
       ++rank) {
    if (check_cuda(cudaSetDevice(ctx->devices[rank]),
          "cudaSetDevice(t-SNE owner update)")) return 1;
    auto* worker = ctx->workers[rank];
    const int rows = std::min(ctx->block_rows,
      ctx->n - rank * ctx->block_rows);
    const int blocks = (rows - 1) / 256 + 1;
    const auto offset = rank * count;
    if (ctx->dimensions == 3) {
      const auto state = ctx->file_backed ? 0 : offset;
      cuda_tsne_update_3d<<<blocks, 256, 0,
        worker->stream>>>(worker->current + offset,
        worker->gradient + offset, worker->gains + state,
        worker->update + state, rows, learning_rate,
        momentum, min_gain, max_step_norm);
      if (check_cuda(cudaGetLastError(),
            "cuda_tsne_update_3d(t-SNE owner)")) return 1;
      cuda_tsne_bounds_blocks_3d<<<blocks, 1, 0,
        worker->stream>>>(worker->current + offset,
        worker->bounds3d, rows, 256);
      cuda_tsne_finalize_bounds_3d<<<1, 1, 0,
        worker->stream>>>(worker->bounds3d, worker->params3d,
        worker->center3d, blocks, ctx->n, worker->grid_size);
      if (check_cuda(cudaGetLastError(),
            "cuda_tsne_bounds_3d(t-SNE owner)")) return 1;
    } else {
      if (tsne_update_owner_2d(*ctx, rank, offset, rows, blocks,
            learning_rate, momentum, min_gain, max_step_norm)) return 1;
      tsne_finalize_mean_kernel<<<1, 256,
        2u * 256u * sizeof(double), worker->stream>>>(
        worker->partial, worker->stats, blocks, ctx->n);
      if (check_cuda(cudaGetLastError(),
            "tsne_finalize_mean_kernel(t-SNE owner)")) return 1;
    }
  }
  if (tsne_nccl_group(*ctx, "reduce t-SNE mean", [&](int rank) {
    auto* w = ctx->workers[rank];
    void* center = ctx->dimensions == 3 ?
      w->center3d : static_cast<void*>(w->stats);
    return ncclAllReduce(center, center, ctx->dimensions,
      ctx->dimensions == 3 ? ncclFloat32 : ncclFloat64, ncclSum,
      ctx->comms[rank], w->stream);
  })) return 1;
  for (int rank = 0; rank < static_cast<int>(ctx->devices.size());
       ++rank) {
    if (check_cuda(cudaSetDevice(ctx->devices[rank]),
          "cudaSetDevice(t-SNE center)")) return 1;
    auto* worker = ctx->workers[rank];
    const int rows = std::min(ctx->block_rows,
      ctx->n - rank * ctx->block_rows);
    if (ctx->dimensions == 3) {
      cuda_tsne_center_3d<<<(rows - 1) / 256 + 1,
        256, 0, worker->stream>>>(
        worker->current + rank * count,
        worker->center3d, rows);
    } else {
      tsne_center_kernel<<<(rows - 1) / 256 + 1, 256, 0,
        worker->stream>>>(worker->current + rank * count,
        worker->stats, rows);
    }
    if (check_cuda(cudaGetLastError(),
          "t-SNE owner centering kernel")) return 1;
    if (ctx->grid_bytes && check_cuda(cudaEventRecord(
          ctx->knn_shards[rank].centered, worker->stream),
          "record t-SNE centered layout")) return 1;
  }
  // All ranks submit mean, bounds, layout and then the next integer
  // reduction in that order. Overlap only independent local work.
  if (another_step && ctx->deposit_bytes &&
      ctx->layout != TsneLayout::canonical) {
    if (tsne_owner_bins(*ctx, true)) return 1;
    ctx->bins_pending = true;
    ++ctx->lookahead_steps;
  }
  bool encoded = false;
  if (ctx->wire_limit && ctx->layout == TsneLayout::gathered &&
      tsne_delta::exchange(*ctx, encoded)) return 1;
  if (!encoded && ctx->layout != TsneLayout::canonical) {
    for (int rank = 0; rank < int(ctx->devices.size()); ++rank) {
      if (check_cuda(cudaSetDevice(ctx->devices[rank]), "t-SNE XY") ||
          tsne_team::pack_local(*ctx, rank)) return 1;
    }
  }
  if (!encoded) {
    ++ctx->raw_steps;
    ctx->sent_bytes += count * sizeof(float);
  }
  if (!encoded && tsne_nccl_group(*ctx, "gather t-SNE layout",
      [&](int rank) {
    auto* w = ctx->workers[rank];
    auto* layout = ctx->layout == TsneLayout::canonical ?
      w->current : reinterpret_cast<float*>(ctx->knn_shards[rank].grouped);
    return ncclAllGather(layout + rank * count, layout, count, ncclFloat32,
      ctx->comms[rank], w->stream);
  })) return 1;
  // Queue every marker before the first host wait.
  if (ctx->grid_bytes) {
    for (std::size_t rank = 0; rank < ctx->devices.size(); ++rank) {
      const auto& s = ctx->knn_shards[rank];
      auto stream = ctx->workers[rank]->stream;
      if (check_cuda(cudaSetDevice(ctx->devices[rank]), "layout timer") ||
          check_cuda(cudaEventRecord(s.gathered, stream),
            "record gathered layout") ||
          (ctx->bins_pending && check_cuda(cudaStreamWaitEvent(
            stream, s.bins_ready, 0), "join local t-SNE bins"))) return 1;
    }
  }
  for (int rank = 0; rank < static_cast<int>(ctx->devices.size());
       ++rank) {
    if (check_cuda(cudaSetDevice(ctx->devices[rank]),
          "cudaSetDevice(t-SNE barrier)") ||
        check_cuda(cudaStreamSynchronize(ctx->workers[rank]->stream),
          "cudaStreamSynchronize(t-SNE barrier)")) return 1;
    auto& shard = ctx->knn_shards[rank];
    if (shard.ready) {
      float milliseconds = 0.0f;
      if (check_cuda(cudaEventElapsedTime(&milliseconds,
            shard.start, shard.end),
            "cudaEventElapsedTime(t-SNE attraction)")) return 1;
      shard.attraction_seconds += milliseconds / 1000.0;
    }
    if (ctx->grid_bytes && tsne_time_owner_grid(*ctx, rank)) return 1;
  }
  ctx->collectives_pending = false;
  if (ctx->layout != TsneLayout::canonical)
    ctx->layout = TsneLayout::gathered;
  return check_cuda(cudaSetDevice(ctx->previous_device),
    "cudaSetDevice(t-SNE restore)");
}

extern "C" int fastembedr_massive_tsne_multigpu_attraction_seconds(
    void* raw, int count, double* seconds, double* grid_times) {
  const auto* ctx = static_cast<const MassiveTsneMultiCudaContext*>(raw);
  if (!ctx || !seconds || !grid_times || ctx->dimensions != 2 ||
      count != static_cast<int>(ctx->knn_shards.size())) {
    set_embedding_error("invalid multi-GPU t-SNE attraction timers");
    return 1;
  }
  for (int rank = 0; rank < count; ++rank)
    seconds[rank] = ctx->knn_shards[rank].attraction_seconds;
  grid_times[0] = ctx->pack_seconds;
  grid_times[1] = ctx->broadcast_seconds;
  grid_times[2 + 5u * count] = ctx->slice_seconds;
  grid_times[3 + 5u * count] = ctx->grid_wait_seconds;
  grid_times[4 + 5u * count] = ctx->deposit_seconds;
  grid_times[5 + 5u * count] = ctx->lookahead_steps;
  grid_times[6 + 5u * count] = ctx->mapped_steps;
  grid_times[7 + 5u * count] = ctx->reduction_steps;
  grid_times[8 + 5u * count] = ctx->delta_steps;
  grid_times[9 + 5u * count] = ctx->raw_steps;
  grid_times[10 + 5u * count] = double(ctx->sent_bytes);
  for (std::size_t r = 0; r < ctx->knn_shards.size(); ++r) {
    const auto& s = ctx->knn_shards[r];
    grid_times[2 + r] = s.interpolation_seconds;
    grid_times[2 + r + count] = s.gathered_seconds;
    grid_times[2 + r + 2u * count] = s.joined_seconds;
    grid_times[2 + r + 3u * count] = s.bounds_seconds;
    grid_times[2 + r + 4u * count] = s.bin_seconds;
  }
  return 0;
}

extern "C" int fastembedr_massive_tsne_multigpu_download(
    void* raw, int field, int first, int rows, float* values) {
  auto* ctx = static_cast<MassiveTsneMultiCudaContext*>(raw);
  if (ctx == nullptr || values == nullptr) {
    set_embedding_error("invalid multi-GPU t-SNE download");
    return 1;
  }
  if (tsne_team::restore_root(*ctx, true)) return 1;
  return tsne_multigpu_transfer(raw, field, first, rows, values, false,
    fastembedr_massive_tsne_cuda_download);
}
#endif

// Device PCA reduces five moments per block. The optimizer reuses this
// storage for four layout statistics or two sums per point block.
constexpr std::size_t tsne_partial_items(int layout, int points, bool pca) {
  return std::max(layout * (pca ? 5 : 4), points * 2);
}
static_assert(tsne_partial_items(1024, 1024, true) == 5120 &&
              tsne_partial_items(1024, 1024, false) == 4096 &&
              tsne_partial_items(1024, 2561, true) == 5122,
              "Shared t-SNE scratch must fit both reductions");

template <typename DistanceT>
int fastembedr_cuda_opentsne_fft_from_knn_impl(const int* indices,
                                                       const DistanceT* distances,
                                                       const float* init,
                                                       int has_init,
                                                       const double* pca_init_double,
                                                       const float* pca_init_float,
                                                       const float* pca_init_device_row_major,
                                                       int pca_init_p,
                                                       int n,
                                                       int k,
                                                       int n_components,
                                                       float perplexity,
                                                       int early_exaggeration_iter,
                                                       int n_iter,
                                                       float early_exaggeration,
                                                       float exaggeration,
                                                       float learning_rate,
                                                       int learning_rate_auto,
                                                       float initial_momentum,
                                                       float final_momentum,
                                                       float min_gain,
                                                       float max_step_norm,
                                                       unsigned int seed,
                                                       int index_offset,
                                                       float* out,
                                            cudaMemcpyKind input_copy_kind,
                                            bool uniform = false,
    TsneCudaCorrections corrections = {}) {
  embedding_last_error.clear();
  last_tsne_cuda_graph_capture = false;
  last_tsne_incoming = false;
  last_tsne_vote = false;
  last_tsne_affinity_seconds =
    std::numeric_limits<double>::quiet_NaN();
  last_tsne_optimization_seconds =
    std::numeric_limits<double>::quiet_NaN();
  last_tsne_total_seconds =
    std::numeric_limits<double>::quiet_NaN();
  const auto tsne_started = std::chrono::steady_clock::now();
  if (indices == nullptr || distances == nullptr || out == nullptr ||
      (has_init && init == nullptr)) {
    set_embedding_error("null CUDA openTSNE input pointer");
    return 1;
  }
  if (n < 2 || k < 1 || k > 256 ||
      (corrections.count && (!uniform || index_offset != 1 ||
       k != kTsneCompactDegree || !corrections.ids || !corrections.rows ||
       corrections.count < 0 || corrections.count > n)) ||
      (uniform && (input_copy_kind != cudaMemcpyHostToDevice ||
                   n_components != 2 || perplexity != k)) ||
      (n_components != 2 && n_components != 3) ||
      ((!has_init && (pca_init_double != nullptr ||
                      pca_init_float != nullptr ||
                      pca_init_device_row_major != nullptr)) &&
       pca_init_p < n_components) ||
      !std::isfinite(perplexity) || perplexity <= 0.0f ||
      early_exaggeration_iter < 0 || n_iter < 0 ||
      early_exaggeration_iter > INT_MAX - n_iter ||
      early_exaggeration_iter + n_iter < 1 ||
      early_exaggeration <= 0.0f || exaggeration <= 0.0f ||
      (!learning_rate_auto && learning_rate <= 0.0f) ||
      initial_momentum < 0.0f || final_momentum < 0.0f || min_gain <= 0.0f) {
    set_embedding_error("invalid CUDA openTSNE FFT-grid dimensions or parameters");
    return 1;
  }

  if (n_components == 3) {
    return cuda_tsne_fft_3d_from_knn<DistanceT>(
      indices, distances, init, has_init,
      pca_init_double, pca_init_float,
      pca_init_device_row_major, pca_init_p, n, k,
      perplexity, early_exaggeration_iter, n_iter,
      early_exaggeration, exaggeration, learning_rate,
      learning_rate_auto, initial_momentum,
      final_momentum, min_gain, max_step_norm,
      seed, index_offset, out, input_copy_kind
    );
  }

  const int grid_size = resolve_cuda_tsne_fft_grid_size(n);
  const int fft_size = grid_size << 1;
  const int fft_total = fft_size * fft_size;
  const std::size_t input_items = static_cast<std::size_t>(n) * k;
  const std::size_t embed_items = static_cast<std::size_t>(n) * 2u;
  const std::size_t embed_bytes = embed_items * sizeof(float);
  const int threads = 256;
  const int point_blocks = (n - 1) / threads + 1;
  const auto edge_blocks = static_cast<unsigned int>(
    (input_items + threads - 1u) / threads);
  const int fft_blocks = (fft_total + threads - 1) / threads;
  const int layout_stat_blocks = std::min(1024, std::max(1, point_blocks));
  const bool use_device_pca_init =
    !has_init && (pca_init_double != nullptr || pca_init_float != nullptr ||
                  pca_init_device_row_major != nullptr);
  const std::size_t partial_items = tsne_partial_items(
    layout_stat_blocks, point_blocks, use_device_pca_init);
  const std::size_t complex_items = static_cast<std::size_t>(fft_total);
  const std::size_t required_bytes =
    (uniform ? 0u : input_items * sizeof(float)) +
    embed_items * 4u * sizeof(float) +
    complex_items * 9u * sizeof(cufftComplex) +
    partial_items * sizeof(double) +
    4u * sizeof(double);

  const int* d_indices = nullptr;
  int* d_indices_owned = nullptr;
  const DistanceT* d_distances = nullptr;
  float* d_probabilities = nullptr;
  float* d_current = nullptr;
  float* d_grad = nullptr;
  float* d_gains = nullptr;
  float* d_update = nullptr;
  cufftComplex* d_fft_slab = nullptr;
  cufftComplex* d_mass = nullptr;
  cufftComplex* d_mass_x = nullptr;
  cufftComplex* d_mass_y = nullptr;
  cufftComplex* d_kernel_q = nullptr;
  cufftComplex* d_kernel_q2 = nullptr;
  cufftComplex* d_q = nullptr;
  cufftComplex* d_q2 = nullptr;
  cufftComplex* d_xq2 = nullptr;
  cufftComplex* d_yq2 = nullptr;
  double* d_partial = nullptr;
  double* d_stats = nullptr;
  cufftHandle plan_forward = 0;
  cufftHandle plan_inverse = 0;
  void* d_cufft_work = nullptr;

  const bool input_on_device = input_copy_kind == cudaMemcpyDeviceToDevice;
  auto cleanup = []() {};
  cudaStream_t stream;
  if (cuda_execution_stream(stream)) return 1;
  auto* fft_cache = cached_cuda_resource<CudaFftPlanCache>();
  if (fft_cache == nullptr || fft_cache->acquire(fft_size, stream)) {
    return 1;
  }
  plan_forward = fft_cache->forward();
  plan_inverse = fft_cache->inverse();
  const std::size_t cufft_work_bytes = fft_cache->work_bytes();

  const std::size_t pca_score_bytes = use_device_pca_init ?
    static_cast<std::size_t>(n) * static_cast<std::size_t>(n_components) * sizeof(float) :
    0u;
  const std::size_t pca_tsvd_workspace_bytes = use_device_pca_init ?
    cuda_pca_workspace_bytes(
      n, pca_init_p, n_components, pca_init_double != nullptr
    ) :
    0u;
  std::size_t workspace_bytes = required_bytes +
    cufft_work_bytes +
    pca_score_bytes +
    pca_tsvd_workspace_bytes +
    (input_on_device ? 0u : input_items *
      (sizeof(int) + (uniform ? 0u : sizeof(DistanceT)))) +
    32u * 256u;
  TsneIncoming graph;
  int* order = nullptr;
  float2* grouped = nullptr;
  // Gather when coordinates and gradients outgrow the device cache.
  // Smaller graphs and short fits do not amortize the extra index.
  if (uniform && k == 30 && early_exaggeration_iter + n_iter >= 64) {
    int device, l2;
    std::size_t available, total, scratch = 0;
    TsneOffset* counts = nullptr;
    if (check_cuda(cudaGetDevice(&device), "get t-SNE device") ||
        check_cuda(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize,
          device), "get L2 size") ||
        check_cuda(cudaMemGetInfo(&available, &total), "query memory") ||
        check_cuda(cub::DeviceScan::InclusiveSum(nullptr, scratch,
          counts, counts, n), "size incoming scan")) return 1;
    const auto extra = input_items * sizeof(int) +
      (std::size_t(n) + 1) * sizeof(TsneOffset);
    if (2 * embed_bytes > std::size_t(l2) && scratch <= embed_bytes &&
        workspace_bytes + extra <= available - available / 20u) {
      workspace_bytes += extra;
      last_tsne_incoming = true;
      const auto charge = std::size_t(n) * (sizeof(int) + sizeof(float2));
      if (workspace_bytes + charge <= available - available / 20u) {
        if (tsne_vote::plan(n, last_tsne_vote)) return 1;
        if (last_tsne_vote) workspace_bytes += charge;
      }
    }
  }
  CudaWorkspace workspace;
  if (check_embedding_memory_available(workspace_bytes, "CUDA openTSNE FFT-grid allocation preflight")) return 1;
  if (workspace.init(workspace_bytes, "opentsne fft-grid")) {
    cleanup();
    return 1;
  }
  if (cufft_work_bytes > 0u) {
    d_cufft_work = workspace.alloc<unsigned char>(cufft_work_bytes, "opentsne cufft work area");
    if (d_cufft_work == nullptr ||
        check_cufft(cufftSetWorkArea(plan_forward, d_cufft_work), "cufftSetWorkArea(opentsne forward)") ||
        check_cufft(cufftSetWorkArea(plan_inverse, d_cufft_work), "cufftSetWorkArea(opentsne inverse)")) {
      cleanup();
      return 1;
    }
  }
  if (input_on_device) {
    d_indices = indices;
    d_distances = distances;
  } else {
    d_indices_owned = workspace.alloc<int>(input_items, "opentsne indices");
    DistanceT* d_distances_owned = uniform ? nullptr :
      workspace.alloc<DistanceT>(input_items, "opentsne distances");
    if (!d_indices_owned || (!uniform && !d_distances_owned)) {
      cleanup();
      return 1;
    }
    if (last_tsne_incoming) {
      graph.in = d_indices_owned;
      graph.out = workspace.alloc<int>(input_items, "outgoing IDs");
      graph.row = workspace.alloc<TsneOffset>(
        std::size_t(n) + 1, "incoming offsets");
      if (!graph.out || !graph.row) return 1;
      if (last_tsne_vote) {
        order = workspace.alloc<int>(n, "t-SNE row permutation");
        grouped = workspace.alloc<float2>(n, "grouped t-SNE positions");
        if (!order || !grouped) return 1;
      }
    }
    d_indices = d_indices_owned;
    d_distances = d_distances_owned;
    if (check_cuda(cudaMemcpy(d_indices_owned, indices, input_items * sizeof(int), cudaMemcpyHostToDevice),
                   "cudaMemcpy(opentsne indices H2D)") ||
        (!uniform && check_cuda(cudaMemcpy(d_distances_owned, distances,
          input_items * sizeof(DistanceT), cudaMemcpyHostToDevice),
          "cudaMemcpy(opentsne distances H2D)"))) {
      cleanup();
      return 1;
    }
  }
  if (!uniform) d_probabilities =
    workspace.alloc<float>(input_items, "opentsne probabilities");
  d_current = workspace.alloc<float>(embed_items, "opentsne current");
  d_grad = workspace.alloc<float>(embed_items, "opentsne gradient");
  d_gains = workspace.alloc<float>(embed_items, "opentsne gains");
  d_update = workspace.alloc<float>(embed_items, "opentsne update");
  d_fft_slab = workspace.alloc<cufftComplex>(complex_items * 9u, "opentsne batched fft slab");
  if (d_fft_slab != nullptr) {
    d_mass = d_fft_slab;
    d_mass_x = d_fft_slab + complex_items;
    d_mass_y = d_fft_slab + 2u * complex_items;
    d_kernel_q = d_fft_slab + 3u * complex_items;
    d_kernel_q2 = d_fft_slab + 4u * complex_items;
    d_q = d_fft_slab + 5u * complex_items;
    d_q2 = d_fft_slab + 6u * complex_items;
    d_xq2 = d_fft_slab + 7u * complex_items;
    d_yq2 = d_fft_slab + 8u * complex_items;
  }
  d_partial = workspace.alloc<double>(partial_items, "opentsne partial");
  d_stats = workspace.alloc<double>(4u, "opentsne stats");
  if ((!uniform && !d_probabilities) || !d_current || !d_grad ||
      d_gains == nullptr || d_update == nullptr ||
      d_fft_slab == nullptr || d_mass == nullptr || d_mass_x == nullptr || d_mass_y == nullptr ||
      d_kernel_q == nullptr || d_kernel_q2 == nullptr || d_q == nullptr ||
      d_q2 == nullptr || d_xq2 == nullptr || d_yq2 == nullptr ||
      d_partial == nullptr || d_stats == nullptr) {
    cleanup();
    return 1;
  }

  // Correct IDs before graph ordering or the incoming-edge transpose.
  if (corrections.count && tsne_upload_repairs(d_indices_owned, d_current,
        n, 0, n, corrections, nullptr)) return 1;

  // Reuse the optimizer arrays before the initial positions are loaded.
  int* inverse = order ? reinterpret_cast<int*>(d_update) : nullptr;
  if (order) {
    tsne_count_incoming<<<edge_blocks, threads>>>(
      graph.in, graph.out, nullptr, n, k, index_offset);
    if (check_cuda(cudaGetLastError(), "transpose t-SNE vote IDs") ||
        tsne_vote::prepare(graph.out, n, d_current, d_grad, grouped,
          order, inverse)) return 1;
  }
  if (graph.in && tsne_build_incoming(graph, d_grad, d_current, n, k,
      index_offset, edge_blocks, threads, order, inverse)) return 1;
  // The incoming cursors are dead. Repulsion writes every gradient later.
  auto* d_invalid = reinterpret_cast<int*>(d_grad);
  const bool validate = use_device_pca_init || !uniform;
  if (validate && check_cuda(cudaMemset(d_invalid, 0, sizeof(int)),
        "cudaMemset(t-SNE setup validation)")) {
    cleanup();
    return 1;
  }
  if (has_init) {
    if (check_cuda(cudaMemcpy(d_current, init, embed_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(opentsne init H2D)")) {
      cleanup();
      return 1;
    }
  } else if (use_device_pca_init) {
    float* d_scores = workspace.alloc<float>(
      static_cast<std::size_t>(n) * static_cast<std::size_t>(n_components),
      "opentsne cuda pca scores"
    );
    if (d_scores == nullptr) {
      cleanup();
      return 1;
    }
    int pca_status = 0;
    if (pca_init_device_row_major != nullptr) {
      pca_status = cuda_pca_scores_to_device<float>(
        nullptr, n, pca_init_p, n_components, d_scores, seed, &workspace,
        true, false, nullptr, nullptr, nullptr, nullptr,
        0, 16, 2, nullptr, pca_init_device_row_major
      );
    } else if (pca_init_double != nullptr) {
      pca_status = cuda_pca_scores_to_device<double>(
        pca_init_double, n, pca_init_p, n_components, d_scores, seed,
        &workspace
      );
    } else {
      pca_status = cuda_pca_scores_to_device<float>(
        pca_init_float, n, pca_init_p, n_components, d_scores, seed,
        &workspace
      );
    }
    if (pca_status != 0) {
      cleanup();
      return 1;
    }
    tsne_copy_pca_scores<2><<<point_blocks, threads>>>(
      d_scores, d_current, n, d_invalid);
    if (check_cuda(cudaGetLastError(), "2D t-SNE PCA scores")) {
      cleanup();
      return 1;
    }
    if (scale_tsne_pca_device_init(d_current, d_partial, d_stats, n, layout_stat_blocks, threads)) {
      cleanup();
      return 1;
    }
  } else {
    random_init_kernel<<<point_blocks, threads>>>(d_current, n, seed);
    if (check_cuda(cudaGetLastError(), "random_init_kernel(opentsne) launch")) {
      cleanup();
      return 1;
    }
  }
  if (check_cuda(cudaMemset(d_update, 0, embed_bytes), "cudaMemset(opentsne update)")) {
    cleanup();
    return 1;
  }
  fill_float_kernel<<<(embed_items - 1u) / threads + 1u, threads>>>(
    d_gains, embed_items, 1.0f);
  if (check_cuda(cudaGetLastError(), "fill_float_kernel(opentsne gains) launch")) {
    cleanup();
    return 1;
  }

  if (!uniform) {
    opentsne_affinity_sparse_kernel<DistanceT><<<point_blocks, threads>>>(
      d_indices, d_distances, d_probabilities, n, k, index_offset,
      perplexity, n, 0, d_invalid);
    if (check_cuda(cudaGetLastError(),
          "opentsne_affinity_sparse_kernel launch")) {
      cleanup();
      return 1;
    }
  }

  if (check_cuda(
        cudaDeviceSynchronize(),
        "cudaDeviceSynchronize(opentsne setup before graph capture)"
      )) {
    cleanup();
    return 1;
  }
  int invalid = 0;
  if (validate && check_cuda(cudaMemcpy(&invalid, d_invalid, sizeof(int),
        cudaMemcpyDeviceToHost), "cudaMemcpy(t-SNE setup validation)")) {
    cleanup();
    return 1;
  }
  if (invalid != 0) {
    set_embedding_error(tsne_setup_error(invalid));
    cleanup();
    return 1;
  }
  const float uniform_weight = uniform ?
    static_cast<float>(0.5 / (static_cast<double>(n) * k)) : 0.0f;
  const auto affinity_finished = std::chrono::steady_clock::now();

  const int total_iter = early_exaggeration_iter + n_iter;
  const TsneFft2dIteration repulsion = {
    d_current, d_grad, d_fft_slab,
    d_partial, d_stats, plan_forward, plan_inverse,
    stream, std::uint64_t(n), grid_size, fft_size, layout_stat_blocks,
    point_blocks, fft_blocks, threads
  };

  auto encode_iteration = [&](float current_exaggeration,
                              float current_momentum,
                              float current_learning_rate,
                              bool check_launches) -> int {
    if (repulsion.repulsion<true>(check_launches)) return 1;
    if (graph.in) {
      const int blocks = (n - 1) / (threads / 32) + 1;
      const auto* xy = reinterpret_cast<const float2*>(d_current);
      if (order) {
        tsne_keys::order_layout<<<point_blocks, threads, 0, stream>>>(
          xy, order, grouped, n);
        if (check_launches && check_cuda(cudaGetLastError(),
              "order t-SNE positions")) return 1;
        xy = grouped;
      }
      tsne_gather_incoming<<<blocks, threads, 0, stream>>>(
        graph, xy, reinterpret_cast<float2*>(d_grad), n, k,
        current_exaggeration * uniform_weight, order);
    } else {
      opentsne_sparse_attractive_kernel<<<edge_blocks, threads, 0, stream>>>(
        d_indices, d_probabilities, d_current, d_grad, n, k,
        index_offset, n, 0, current_exaggeration, uniform_weight
      );
    }
    if (check_launches &&
        check_cuda(cudaGetLastError(), "opentsne_sparse_attractive_kernel launch")) {
      return 1;
    }
    opentsne_update_reduce_kernel<<<point_blocks, threads, 2u * threads * sizeof(double), stream>>>(
      d_current, d_grad, d_gains, d_update, d_partial, n,
      current_learning_rate, current_momentum, min_gain, max_step_norm
    );
    if (check_launches &&
        check_cuda(cudaGetLastError(), "opentsne_update_reduce_kernel launch")) {
      return 1;
    }
    tsne_finalize_mean_kernel<<<1, threads, 2u * threads * sizeof(double), stream>>>(
      d_partial, d_stats, point_blocks, n
    );
    if (check_launches &&
        check_cuda(cudaGetLastError(), "tsne_finalize_mean_kernel(opentsne) launch")) {
      return 1;
    }
    tsne_center_kernel<<<point_blocks, threads, 0, stream>>>(d_current, d_stats, n);
    if (check_launches &&
        check_cuda(cudaGetLastError(), "tsne_center_kernel(opentsne) launch")) {
      return 1;
    }
    return 0;
  };

  auto capture_iteration_chunk = [&](float current_exaggeration,
                                     float current_momentum,
                                     float current_learning_rate,
                                     int repetitions,
                                     CudaGraphExecOwner& target) -> int {
    if (repetitions < 1) return 1;
    cudaGraph_t graph = nullptr;
    cudaError_t code = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    if (code != cudaSuccess) return 1;
    for (int repetition = 0; repetition < repetitions; ++repetition) {
      if (encode_iteration(current_exaggeration, current_momentum, current_learning_rate, false)) {
        cudaStreamEndCapture(stream, &graph);
        if (graph != nullptr) cudaGraphDestroy(graph);
        return 1;
      }
    }
    code = cudaStreamEndCapture(stream, &graph);
    if (code != cudaSuccess || graph == nullptr) {
      if (graph != nullptr) cudaGraphDestroy(graph);
      cudaGetLastError();
      return 1;
    }
    if (target.instantiate(graph)) {
      cudaGetLastError();
      return 1;
    }
    return 0;
  };

  const float normal_exaggeration = exaggeration;
  const float early_learning_rate = learning_rate_auto ?
    static_cast<float>(n) / early_exaggeration :
    learning_rate;
  const float normal_learning_rate = learning_rate_auto ?
    static_cast<float>(n) / normal_exaggeration :
    learning_rate;
  constexpr int graph_chunk_limit = 25;
  const int early_graph_iterations = std::min(graph_chunk_limit, early_exaggeration_iter);
  const int normal_graph_iterations = std::min(graph_chunk_limit, n_iter);
  const int early_graph_launches = early_graph_iterations > 0 ?
    early_exaggeration_iter / early_graph_iterations : 0;
  const int normal_graph_launches = normal_graph_iterations > 0 ?
    n_iter / normal_graph_iterations : 0;
  const int early_tail_iterations = early_graph_iterations > 0 ?
    early_exaggeration_iter % early_graph_iterations : 0;
  const int normal_tail_iterations = normal_graph_iterations > 0 ?
    n_iter % normal_graph_iterations : 0;
  bool used_graph_capture = false;
  CudaGraphExecOwner early_graph;
  CudaGraphExecOwner early_tail_graph;
  CudaGraphExecOwner normal_graph;
  CudaGraphExecOwner normal_tail_graph;
  if (cuda_graph_capture_enabled() && total_iter > 1) {
    bool capture_ok = true;
    if (early_exaggeration_iter > 0) {
      capture_ok = capture_iteration_chunk(
        early_exaggeration, initial_momentum, early_learning_rate,
        early_graph_iterations, early_graph
      ) == 0;
      if (capture_ok && early_tail_iterations > 0) {
        capture_ok = capture_iteration_chunk(
          early_exaggeration, initial_momentum, early_learning_rate,
          early_tail_iterations, early_tail_graph
        ) == 0;
      }
    }
    if (capture_ok && n_iter > 0) {
      capture_ok = capture_iteration_chunk(
        normal_exaggeration, final_momentum, normal_learning_rate,
        normal_graph_iterations, normal_graph
      ) == 0;
      if (capture_ok && normal_tail_iterations > 0) {
        capture_ok = capture_iteration_chunk(
          normal_exaggeration, final_momentum, normal_learning_rate,
          normal_tail_iterations, normal_tail_graph
        ) == 0;
      }
    }
    if (capture_ok) {
      used_graph_capture = true;
      for (int launch = 0; launch < early_graph_launches; ++launch) {
        if (check_cuda(cudaGraphLaunch(early_graph.get(), stream),
                       "cudaGraphLaunch(opentsne early chunk)")) {
          cleanup();
          return 1;
        }
      }
      if (early_tail_iterations > 0 &&
          check_cuda(cudaGraphLaunch(early_tail_graph.get(), stream),
                     "cudaGraphLaunch(opentsne early tail)")) {
        cleanup();
        return 1;
      }
      for (int launch = 0; launch < normal_graph_launches; ++launch) {
        if (check_cuda(cudaGraphLaunch(normal_graph.get(), stream),
                       "cudaGraphLaunch(opentsne normal chunk)")) {
          cleanup();
          return 1;
        }
      }
      if (normal_tail_iterations > 0 &&
          check_cuda(cudaGraphLaunch(normal_tail_graph.get(), stream),
                     "cudaGraphLaunch(opentsne normal tail)")) {
        cleanup();
        return 1;
      }
    }
  }

  if (!used_graph_capture) {
    for (int iter = 0; iter < total_iter; ++iter) {
      const float current_exaggeration = iter < early_exaggeration_iter ? early_exaggeration : exaggeration;
      const float current_momentum = iter < early_exaggeration_iter ? initial_momentum : final_momentum;
      const float current_learning_rate = learning_rate_auto ?
        static_cast<float>(n) / current_exaggeration :
        learning_rate;
      if (encode_iteration(current_exaggeration, current_momentum, current_learning_rate, true)) {
        cleanup();
        return 1;
      }
    }
  }

  last_tsne_cuda_graph_capture = used_graph_capture;

  if (check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(opentsne fft)") ||
      check_cuda(cudaMemcpy(out, d_current, embed_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(opentsne fft D2H)")) {
    cleanup();
    return 1;
  }
  cleanup();
  const auto tsne_finished = std::chrono::steady_clock::now();
  last_tsne_affinity_seconds =
    std::chrono::duration<double>(affinity_finished - tsne_started).count();
  last_tsne_optimization_seconds =
    std::chrono::duration<double>(tsne_finished - affinity_finished).count();
  last_tsne_total_seconds =
    last_tsne_affinity_seconds + last_tsne_optimization_seconds;
  return 0;
}

extern "C" int fastembedr_cuda_opentsne_fft_from_knn(const int* indices,
                                                       const double* distances,
                                                       const float* init,
                                                       int has_init,
                                                       int n,
                                                       int k,
                                                       int n_components,
                                                       float perplexity,
                                                       int early_exaggeration_iter,
                                                       int n_iter,
                                                       float early_exaggeration,
                                                       float exaggeration,
                                                       float learning_rate,
                                                       int learning_rate_auto,
                                                       float initial_momentum,
                                                       float final_momentum,
                                                       float min_gain,
                                                       float max_step_norm,
                                                       unsigned int seed,
                                                       int index_offset,
                                                       float* out,
                                                       bool uniform) {
  return fastembedr_cuda_opentsne_fft_from_knn_impl<double>(
    indices, distances, init, has_init, nullptr, nullptr, nullptr,
    0, n, k, n_components, perplexity,
    early_exaggeration_iter, n_iter, early_exaggeration, exaggeration,
    learning_rate, learning_rate_auto, initial_momentum, final_momentum,
    min_gain, max_step_norm, seed, index_offset, out,
    cudaMemcpyHostToDevice, uniform
  );
}

extern "C" int fastembedr_cuda_opentsne_fft_from_knn_float(const int* indices,
                                                            const float* distances,
                                                            const float* init,
                                                            int has_init,
                                                            int n,
                                                            int k,
                                                            int n_components,
                                                            float perplexity,
                                                            int early_exaggeration_iter,
                                                            int n_iter,
                                                            float early_exaggeration,
                                                            float exaggeration,
                                                            float learning_rate,
                                                            int learning_rate_auto,
                                                            float initial_momentum,
                                                            float final_momentum,
                                                            float min_gain,
                                                            float max_step_norm,
                                                            unsigned int seed,
                                                            int index_offset,
                                                            float* out,
                                                            bool uniform,
    TsneCudaCorrections corrections) {
  return fastembedr_cuda_opentsne_fft_from_knn_impl<float>(
    indices, distances, init, has_init, nullptr, nullptr, nullptr,
    0, n, k, n_components, perplexity,
    early_exaggeration_iter, n_iter, early_exaggeration, exaggeration,
    learning_rate, learning_rate_auto, initial_momentum, final_momentum,
    min_gain, max_step_norm, seed, index_offset, out,
    cudaMemcpyHostToDevice, uniform, corrections
  );
}

extern "C" int fastembedr_cuda_opentsne_fft_from_device_knn_float(const int* indices,
                                                                  const float* distances,
                                                                  const float* init,
                                                                  int has_init,
                                                                  int n,
                                                                  int k,
                                                                  int n_components,
                                                                  float perplexity,
                                                                  int early_exaggeration_iter,
                                                                  int n_iter,
                                                                  float early_exaggeration,
                                                                  float exaggeration,
                                                                  float learning_rate,
                                                                  int learning_rate_auto,
                                                                  float initial_momentum,
                                                                  float final_momentum,
                                                                  float min_gain,
                                                                  float max_step_norm,
                                                                  unsigned int seed,
                                                                  int index_offset,
                                                                  float* out) {
  return fastembedr_cuda_opentsne_fft_from_knn_impl<float>(
    indices, distances, init, has_init, nullptr, nullptr, nullptr,
    0, n, k, n_components, perplexity,
    early_exaggeration_iter, n_iter, early_exaggeration, exaggeration,
    learning_rate, learning_rate_auto, initial_momentum, final_momentum,
    min_gain, max_step_norm, seed, index_offset, out, cudaMemcpyDeviceToDevice
  );
}

extern "C" int fastembedr_cuda_opentsne_fft_from_device_knn_float_pca_double(const int* indices,
                                                                              const float* distances,
                                                                              const double* pca_init_values,
                                                                              int pca_init_p,
                                                                              int n,
                                                                              int k,
                                                                              int n_components,
                                                                              float perplexity,
                                                                              int early_exaggeration_iter,
                                                                              int n_iter,
                                                                              float early_exaggeration,
                                                                              float exaggeration,
                                                                              float learning_rate,
                                                                              int learning_rate_auto,
                                                                              float initial_momentum,
                                                                              float final_momentum,
                                                                              float min_gain,
                                                                              float max_step_norm,
                                                                              unsigned int seed,
                                                                              int index_offset,
                                                                              float* out) {
  return fastembedr_cuda_opentsne_fft_from_knn_impl<float>(
    indices, distances, nullptr, 0, pca_init_values, nullptr, nullptr,
    pca_init_p, n, k, n_components, perplexity,
    early_exaggeration_iter, n_iter, early_exaggeration, exaggeration,
    learning_rate, learning_rate_auto, initial_momentum, final_momentum,
    min_gain, max_step_norm, seed, index_offset, out, cudaMemcpyDeviceToDevice
  );
}

extern "C" int fastembedr_cuda_opentsne_fft_from_device_knn_float_pca_float(const int* indices,
                                                                             const float* distances,
                                                                             const float* pca_init_values,
                                                                             int pca_init_p,
                                                                             int n,
                                                                             int k,
                                                                             int n_components,
                                                                             float perplexity,
                                                                             int early_exaggeration_iter,
                                                                             int n_iter,
                                                                             float early_exaggeration,
                                                                             float exaggeration,
                                                                             float learning_rate,
                                                                             int learning_rate_auto,
                                                                             float initial_momentum,
                                                                             float final_momentum,
                                                                             float min_gain,
                                                                             float max_step_norm,
                                                                             unsigned int seed,
                                                                             int index_offset,
                                                                             float* out) {
  return fastembedr_cuda_opentsne_fft_from_knn_impl<float>(
    indices, distances, nullptr, 0, nullptr, pca_init_values, nullptr,
    pca_init_p, n, k, n_components, perplexity,
    early_exaggeration_iter, n_iter, early_exaggeration, exaggeration,
    learning_rate, learning_rate_auto, initial_momentum, final_momentum,
    min_gain, max_step_norm, seed, index_offset, out, cudaMemcpyDeviceToDevice
  );
}

extern "C" int
fastembedr_cuda_opentsne_fft_from_device_knn_float_pca_device(
    const int* indices,
    const float* distances,
    const float* pca_init_values,
    int pca_init_p,
    int n,
    int k,
    int n_components,
    float perplexity,
    int early_exaggeration_iter,
    int n_iter,
    float early_exaggeration,
    float exaggeration,
    float learning_rate,
    int learning_rate_auto,
    float initial_momentum,
    float final_momentum,
    float min_gain,
    float max_step_norm,
    unsigned int seed,
    int index_offset,
    float* out) {
  return fastembedr_cuda_opentsne_fft_from_knn_impl<float>(
    indices, distances, nullptr, 0, nullptr, nullptr, pca_init_values,
    pca_init_p, n, k, n_components, perplexity,
    early_exaggeration_iter, n_iter, early_exaggeration, exaggeration,
    learning_rate, learning_rate_auto, initial_momentum, final_momentum,
    min_gain, max_step_norm, seed, index_offset, out,
    cudaMemcpyDeviceToDevice
  );
}

#include "wide-csr-cuda-diffusion.cuh"

#ifdef FASTEMBEDR_HAS_PACKED_TSNE
#include "tsne_packed/pair_fit_native.cuh"
#endif

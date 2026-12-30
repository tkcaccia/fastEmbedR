/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 *
 * Package-owned sparse-affinity and openTSNE-style optimization code. The
 * implementation follows published t-SNE/FIt-SNE mathematics and documented
 * openTSNE workflow behavior; no openTSNE, FIt-SNE, t-SNE-CUDA, or Rtsne
 * source is copied, translated, linked, or vendored.
 */

#include "tsne_fft_diagonal.h"
#include <Rcpp.h>
#include "parallel_executor.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <cctype>
#include <cfloat>
#include <climits>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "tsne_affinity_common.h"
#include "massive_graph_attraction.h"
#include "massive_tsne_cuda.h"
#include "tsne_cuda_input.h"
#include "tsne_compact_ids.h"
#include "tsne_cuda_repair.h"
#ifdef FASTEMBEDR_HAS_NCCL
#include "tsne_cuda_team.h"
#endif
#include "resident_tsne_attraction.h"
#include "tsne_cached_csr.h"

extern "C" const char* fastembedr_cuda_embedding_last_error();
void record_resident_cuda_uuids(Rcpp::List& out, Rcpp::IntegerVector devices);

using Rcpp::IntegerMatrix;
using Rcpp::IntegerVector;
using Rcpp::List;
using Rcpp::NumericMatrix;
using Rcpp::NumericVector;

namespace {

struct SparseProbabilitiesF {
  std::vector<std::uint64_t> row_ptr;
  std::vector<int> col;
  std::vector<float> val;
};

struct PackedEdgeF {
  int first;
  int second;
  float value;
};

static_assert(sizeof(PackedEdgeF) == 12,
              "The resident affinity plan requires 12-byte edges");

std::uint32_t mix_uint32(std::uint32_t value) {
  value ^= value >> 16u;
  value *= 0x7feb352du;
  value ^= value >> 15u;
  value *= 0x846ca68bu;
  value ^= value >> 16u;
  return value == 0u ? 0x6d2b79f5u : value;
}

std::uint32_t xorshift32(std::uint32_t& state) {
  state ^= state << 13u;
  state ^= state >> 17u;
  state ^= state << 5u;
  return state;
}

int uniform_index(std::uint32_t& state, const int n) {
  return static_cast<int>(
    (static_cast<std::uint64_t>(xorshift32(state)) *
      static_cast<std::uint64_t>(n)) >> 32u
  );
}

int resolve_index_offset(const IntegerMatrix& indices) {
  const int n = indices.nrow();
  int min_idx = std::numeric_limits<int>::max();
  int max_idx = std::numeric_limits<int>::min();
  for (R_xlen_t slot = 0; slot < indices.size(); ++slot) {
    min_idx = std::min(min_idx, indices[slot]);
    max_idx = std::max(max_idx, indices[slot]);
  }
  return (min_idx >= 1 && max_idx <= n) ? 1 : 0;
}

int adaptive_thread_cap(std::int64_t n, int requested) {
  if (n <= 1) return 1;
  const int cap = n < 256 ? 1 :
    n < 2048 ? 2 :
    n < 8192 ? 4 :
    n < 32768 ? 8 : requested;
  return std::max(1, std::min(requested, cap));
}

int resolve_threads(int n_threads, std::int64_t n) {
  if (n_threads == NA_INTEGER) n_threads = 1;
  if (n_threads < 0) Rcpp::stop("`n_threads` must be non-negative.");
  if (n_threads == 0) {
    const unsigned int hw = std::thread::hardware_concurrency();
    n_threads = hw == 0u ? 1 : static_cast<int>(hw);
    return adaptive_thread_cap(n, n_threads);
  }
  // Honor an explicit worker request.  The size-based cap is a policy for
  // automatic selection, not a limit on the public n.cores argument.
  return static_cast<int>(std::clamp<std::int64_t>(n, 1, n_threads));
}

int resolve_pairwise_threads(const int n_threads, const int n) {
  if (n <= 1) return 1;
  const int cap = n < 64 ? 1 : n < 512 ? 2 : n_threads;
  return std::max(1, std::min(n_threads, cap));
}

thread_local ParallelExecutor* active_parallel_executor = nullptr;

class ParallelExecutorScope {
 public:
  explicit ParallelExecutorScope(ParallelExecutor* executor) :
    previous_(active_parallel_executor) {
    active_parallel_executor = executor;
  }

  ~ParallelExecutorScope() {
    active_parallel_executor = previous_;
  }

 private:
  ParallelExecutor* previous_;
};

template <typename Function>
void parallel_for(std::int64_t n, int n_threads, Function fn) {
  const int threads = resolve_threads(n_threads, n);
  if (threads <= 1 || n < 2) {
    fn(0, n, 0);
    return;
  }
  if (active_parallel_executor != nullptr &&
      threads <= active_parallel_executor->max_threads()) {
    active_parallel_executor->run(n, threads, fn);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(threads - 1));
  const auto chunk = 1 + (n - 1) / threads;
  for (int t = 1; t < threads; ++t) {
    const auto first = static_cast<std::int64_t>(t) * chunk;
    const auto begin = std::min(n, first);
    const auto end = std::min(n, first + chunk);
    if (begin < end) {
      workers.emplace_back([=, &fn]() { fn(begin, end, t); });
    }
  }
  fn(0, std::min(n, chunk), 0);
  for (auto& worker : workers) worker.join();
}

std::string lowercase(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
    return static_cast<char>(std::tolower(ch));
  });
  return value;
}

int env_positive_int(const char* name, const int fallback) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return fallback;
  char* end = nullptr;
  const long parsed = std::strtol(raw, &end, 10);
  if (end == raw || parsed <= 0L || parsed > static_cast<long>(std::numeric_limits<int>::max())) {
    return fallback;
  }
  return static_cast<int>(parsed);
}

bool is_float32_s4(SEXP x) {
  if (!Rf_isS4(x)) return false;
  Rcpp::S4 obj(x);
  return obj.is("float32");
}

IntegerMatrix float32_data_slot(SEXP x) {
  Rcpp::S4 obj(x);
  IntegerMatrix payload = obj.slot("Data");
  if (payload.nrow() < 1 || payload.ncol() < 1) {
    Rcpp::stop("float32 distance object has an invalid payload");
  }
  return payload;
}

inline float int_bits_to_float(const int value) {
  float out = 0.0f;
  static_assert(sizeof(out) == sizeof(value), "float32 payload must use 32-bit storage");
  std::memcpy(&out, &value, sizeof(out));
  return out;
}

std::pair<int, int> distance_sexp_dims(SEXP distances) {
  if (is_float32_s4(distances)) {
    IntegerMatrix payload = float32_data_slot(distances);
    return std::make_pair(payload.nrow(), payload.ncol());
  }
  if (Rf_isMatrix(distances) && Rf_isReal(distances)) {
    NumericMatrix mat(distances);
    return std::make_pair(mat.nrow(), mat.ncol());
  }
  Rcpp::stop("KNN distances must be a numeric matrix or float::float32 matrix");
}

template <bool check_layout = false>
std::vector<float> copy_distances_float_sexp(SEXP data, int threads) {
  const auto dims = distance_sexp_dims(data);
  const int n = dims.first, k = dims.second;
  std::vector<float> out(static_cast<std::size_t>(n) * k);
  std::atomic<bool> valid{true};
  auto pack = [&](auto value_at) {
    parallel_for(n, threads, [&](int begin, int end, int) {
      bool ok = true;
      for (int i = begin; i < end; ++i) {
        for (int j = 0; j < k; ++j) {
          const float value = value_at(static_cast<std::size_t>(j) * n + i);
          out[static_cast<std::size_t>(i) * k + j] = value;
          if constexpr (check_layout) ok &= std::isfinite(value);
        }
      }
      if (!ok) valid.store(false, std::memory_order_relaxed);
    });
  };
  if (is_float32_s4(data)) {
    IntegerMatrix payload = float32_data_slot(data);
    const int* bits = payload.begin();
    pack([bits](std::size_t i) { return int_bits_to_float(bits[i]); });
  } else {
    const double* values = REAL(data);
    pack([values](std::size_t i) { return static_cast<float>(values[i]); });
  }
  if (!valid.load(std::memory_order_relaxed))
    Rcpp::stop("Initial t-SNE coordinates must be finite.");
  return out;
}

std::string tsne_repulsion_mode(const int dims,
                                const std::string& requested_method) {
  const std::string requested = lowercase(requested_method);
  if (requested != "fft" && requested != "auto") {
    Rcpp::stop("Only FFT t-SNE repulsion is supported.");
  }
  if (dims != 2 && dims != 3) {
    Rcpp::stop("FFT t-SNE requires two or three output components.");
  }
  if (dims == 3) return "fft_grid_3d";
  return "fft_grid";
}

int tsne_fft_grid_size(std::int64_t n) {
  // A 64-cell 2D grid can pass force-level tolerances yet reach a worse
  // long-run KL objective. The 128-cell minimum passed the fixed trajectory.
  const int fallback = n >= 40000 ? 256 : 128;
  const int requested = env_positive_int("FASTEMBEDR_TSNE_FFT_GRID", fallback);
  int grid = 32;
  while (grid < requested && grid < 512) grid <<= 1;
  return std::max(32, std::min(512, grid));
}

int tsne_transform_batch_size(const int n_query,
                              const int k,
                              const int dims) {
  const int requested = env_positive_int("FASTEMBEDR_TSNE_TRANSFORM_BATCH_SIZE", 0);
  if (requested > 0) return std::max(1, std::min(n_query, requested));
  if (n_query < 25000) return n_query;

  const double bytes_per_row =
    static_cast<double>(k) * sizeof(double) +
    static_cast<double>(dims) * 4.0 * sizeof(double);
  const double target_bytes = 64.0 * 1024.0 * 1024.0;
  const int auto_batch = static_cast<int>(std::floor(target_bytes / std::max(1.0, bytes_per_row)));
  return std::max(1024, std::min(n_query, std::max(1, auto_batch)));
}

struct TsneTransformGradientWorkspace {
  int n_threads = 0;
  int q_size = 0;
  int n_negatives = 0;
  std::vector<std::vector<int>> sampled;
  std::vector<std::vector<double>> q_values;

  void ensure(const int requested_threads,
              const int requested_q_size,
              const int requested_n_negatives) {
    n_threads = std::max(1, requested_threads);
    q_size = std::max(1, requested_q_size);
    n_negatives = std::max(1, requested_n_negatives);
    sampled.resize(static_cast<std::size_t>(n_threads));
    q_values.resize(static_cast<std::size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
      sampled[static_cast<std::size_t>(t)].resize(static_cast<std::size_t>(n_negatives));
      q_values[static_cast<std::size_t>(t)].resize(static_cast<std::size_t>(q_size));
    }
  }
};

void compute_row_probabilities_flat(const NumericMatrix& distances,
                                    const int row,
                                    const double perplexity,
                                    double* row_p) {
  const int k = distances.ncol();
  if (k > 0 && perplexity == k) {
    std::fill(row_p, row_p + k, 1.0 / static_cast<double>(k));
    return;
  }
  std::fill(row_p, row_p + k, 0.0);

  double min_d2 = DBL_MAX;
  double max_d2 = 0.0;
  for (int j = 0; j < k; ++j) {
    const double d2 = distances(row, j) * distances(row, j);
    min_d2 = std::min(min_d2, d2);
    max_d2 = std::max(max_d2, d2);
  }
  const double spread = max_d2 - min_d2;
  if (spread <= DBL_EPSILON * std::max(1.0, max_d2)) {
    const double uniform = 1.0 / static_cast<double>(k);
    std::fill(row_p, row_p + k, uniform);
    return;
  }

  bool found = false;
  double beta = 1.0;
  double min_beta = -DBL_MAX;
  double max_beta = DBL_MAX;
  const double tol = 1e-5;
  double sum_p = DBL_MIN;

  for (int iter = 0; !found && iter < 200; ++iter) {
    sum_p = DBL_MIN;
    for (int j = 0; j < k; ++j) {
      const double d = distances(row, j);
      const double d2 = d * d - min_d2;
      const double p = std::exp(-beta * d2);
      row_p[j] = p;
      sum_p += p;
    }

    double entropy = 0.0;
    for (int j = 0; j < k; ++j) {
      const double d = distances(row, j);
      entropy += beta * ((d * d - min_d2) * row_p[j]);
    }
    entropy = entropy / sum_p + std::log(sum_p);
    const double diff = entropy - std::log(perplexity);

    if (std::abs(diff) < tol) {
      found = true;
    } else if (diff > 0.0) {
      min_beta = beta;
      beta = (max_beta == DBL_MAX || max_beta == -DBL_MAX) ?
        beta * 2.0 :
        (beta + max_beta) / 2.0;
    } else {
      max_beta = beta;
      beta = (min_beta == -DBL_MAX || min_beta == DBL_MAX) ?
        beta / 2.0 :
        (beta + min_beta) / 2.0;
    }
    if (!std::isfinite(beta)) break;
  }

  if (!std::isfinite(sum_p) || sum_p <= DBL_MIN) {
    int tied = 0;
    for (int j = 0; j < k; ++j) {
      const double d2 = distances(row, j) * distances(row, j);
      if (std::abs(d2 - min_d2) <= DBL_EPSILON * std::max(1.0, min_d2)) ++tied;
    }
    const double tied_mass = 1.0 / static_cast<double>(std::max(1, tied));
    for (int j = 0; j < k; ++j) {
      const double d2 = distances(row, j) * distances(row, j);
      row_p[j] = std::abs(d2 - min_d2) <= DBL_EPSILON * std::max(1.0, min_d2) ?
        tied_mass : 0.0;
    }
    return;
  }
  const double inv_sum_p = 1.0 / sum_p;
  for (int j = 0; j < k; ++j) row_p[j] *= inv_sum_p;
}

void compute_row_probabilities_float(const std::vector<float>& distances,
                                     const int row,
                                     const int k,
                                     const double perplexity,
                                     float* row_p) {
  const std::size_t row_base = static_cast<std::size_t>(row) * k;
  tsne_row_probabilities_float(distances.data() + row_base,
                               k, perplexity, row_p);
}

template <typename ReadRow>
SparseProbabilitiesF build_tsne_symmetric_probabilities(
    const IntegerMatrix& indices, const ReadRow& read_row,
    const double perplexity, const int n_threads) {
  const int n = indices.nrow();
  const int k = indices.ncol();
  const int offset = resolve_index_offset(indices);

  if (perplexity > static_cast<double>(k)) {
    Rcpp::warning("Perplexity is larger than the supplied KNN width; results may be unstable.");
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < k; ++j) {
      const int id = indices(i, j);
      if (id < offset || id - offset >= n)
        Rcpp::stop("KNN indices are out of range.");
    }
  }

  const std::size_t edge_capacity = static_cast<std::size_t>(n) * k;
  if (edge_capacity > std::vector<PackedEdgeF>().max_size()) {
    Rcpp::stop("t-SNE affinity edge count exceeds host capacity.");
  }
  std::vector<PackedEdgeF> edges(edge_capacity);
  constexpr int invalid_row = std::numeric_limits<int>::max();
  std::atomic<bool> invalid_distance{false};
  parallel_for(n, n_threads, [&](const int begin, const int end, const int) {
    std::vector<float> row_p(static_cast<std::size_t>(k), 0.0f);
    std::vector<float> scratch(static_cast<std::size_t>(k));
    for (int i = begin; i < end; ++i) {
      const float* row = read_row(i, scratch.data());
      for (int j = 0; j < k; ++j) {
        if (!std::isfinite(row[j]) || row[j] < 0.0f) {
          invalid_distance.store(true, std::memory_order_relaxed);
          return;
        }
      }
      tsne_row_probabilities_float(row, k, perplexity, row_p.data());
      for (int j = 0; j < k; ++j) {
        const int nb = indices(i, j) - offset;
        const std::size_t slot = static_cast<std::size_t>(i) * k + j;
        edges[slot] = nb == i ? PackedEdgeF{invalid_row, 0, 0.0f} :
          PackedEdgeF{std::min(i, nb), std::max(i, nb), row_p[j]};
      }
    }
  });
  if (invalid_distance.load(std::memory_order_relaxed)) {
    Rcpp::stop("KNN distances must be finite and non-negative.");
  }
  edges.erase(std::remove_if(edges.begin(), edges.end(),
    [](const PackedEdgeF& edge) { return edge.first == invalid_row; }),
    edges.end());

  std::sort(edges.begin(), edges.end(), [](const PackedEdgeF& a,
                                           const PackedEdgeF& b) {
    return a.first < b.first || (a.first == b.first && a.second < b.second);
  });

  SparseProbabilitiesF p;
  p.row_ptr.assign(static_cast<std::size_t>(n) + 1u, 0);
  if (edges.empty()) {
    Rcpp::stop("KNN graph produced no non-self t-SNE edges.");
  }

  std::size_t write = 0;
  double total_directed_mass = 0.0;
  for (std::size_t read = 0; read < edges.size();) {
    const auto a = edges[read].first;
    const auto b = edges[read].second;
    double sum = 0.0;
    while (read < edges.size() && edges[read].first == a &&
           edges[read].second == b) {
      sum += static_cast<double>(edges[read].value);
      ++read;
    }
    edges[write++] = {a, b, static_cast<float>(sum)};
    total_directed_mass += sum;
    ++p.row_ptr[static_cast<std::size_t>(a + 1)];
    ++p.row_ptr[static_cast<std::size_t>(b + 1)];
  }
  edges.resize(write);

  if (!std::isfinite(total_directed_mass) || total_directed_mass <= 0.0) {
    Rcpp::stop("t-SNE probability normalization failed.");
  }

  for (int i = 0; i < n; ++i) {
    p.row_ptr[static_cast<std::size_t>(i + 1)] += p.row_ptr[static_cast<std::size_t>(i)];
  }
  p.col.assign(static_cast<std::size_t>(p.row_ptr[static_cast<std::size_t>(n)]), 0);
  p.val.assign(p.col.size(), 0.0f);
  std::vector<std::uint64_t> fill = p.row_ptr;

  const float norm = static_cast<float>(0.5 / total_directed_mass);
  for (const PackedEdgeF& edge : edges) {
    const int a = edge.first;
    const int b = edge.second;
    const float value = edge.value * norm;

    std::uint64_t pos = fill[static_cast<std::size_t>(a)]++;
    p.col[static_cast<std::size_t>(pos)] = b;
    p.val[static_cast<std::size_t>(pos)] = value;

    pos = fill[static_cast<std::size_t>(b)]++;
    p.col[static_cast<std::size_t>(pos)] = a;
    p.val[static_cast<std::size_t>(pos)] = value;
  }

  return p;
}

SparseProbabilitiesF build_tsne_probabilities_float(
    const IntegerMatrix& indices, const std::vector<float>& distances,
    const double perplexity, const int n_threads) {
  const int k = indices.ncol();
  if (static_cast<std::size_t>(indices.nrow()) * k != distances.size()) {
    Rcpp::stop("float32 KNN distance payload has incompatible dimensions.");
  }
  return build_tsne_symmetric_probabilities(indices,
    [&](int row, float*) {
      return distances.data() + static_cast<std::size_t>(row) * k;
    }, perplexity, n_threads);
}

SparseProbabilitiesF build_tsne_probabilities_borrowed(
    const IntegerMatrix& indices, SEXP distances,
    const double perplexity, const int n_threads) {
  const int n = indices.nrow();
  const int k = indices.ncol();
  if (is_float32_s4(distances)) {
    const IntegerMatrix payload = float32_data_slot(distances);
    const int* values = payload.begin();
    return build_tsne_symmetric_probabilities(indices,
      [&](int row, float* scratch) {
        for (int j = 0; j < k; ++j) {
          scratch[j] = int_bits_to_float(values[static_cast<std::size_t>(j) *
                                                n + row]);
        }
        return scratch;
      }, perplexity, n_threads);
  }
  const NumericMatrix matrix(distances);
  const double* values = matrix.begin();
  return build_tsne_symmetric_probabilities(indices,
    [&](int row, float* scratch) {
      for (int j = 0; j < k; ++j) {
        scratch[j] = static_cast<float>(values[static_cast<std::size_t>(j) *
                                               n + row]);
      }
      return scratch;
    }, perplexity, n_threads);
}

#if defined(FASTEMBEDR_HAS_CUDA) && defined(FASTEMBEDR_HAS_NCCL)
SparseProbabilitiesF build_tsne_directed_probabilities_float(
    const IntegerMatrix& indices, const std::vector<float>& distances,
    double perplexity, int n_threads) {
  const int n = indices.nrow();
  const int k = indices.ncol();
  const std::size_t edges = static_cast<std::size_t>(n) * k;
  if (edges != distances.size() ||
      edges > std::vector<int>().max_size() / 2u) {
    Rcpp::stop("Invalid resident t-SNE graph capacity.");
  }
  const int offset = resolve_index_offset(indices);
  for (int row = 0; row < n; ++row) {
    const std::size_t base = static_cast<std::size_t>(row) * k;
    for (int j = 0; j < k; ++j) {
      const int nb = indices(row, j) - offset;
      const float d = distances[base + j];
      if (nb < 0 || nb >= n || !std::isfinite(d) || d < 0.0f) {
        Rcpp::stop("Invalid resident t-SNE neighbor or distance.");
      }
    }
  }
  const int threads = resolve_threads(n_threads, n);
  std::vector<float> conditional(edges, 0.0f);
  std::vector<std::uint32_t> outgoing(n, 0u);
  std::vector<std::atomic<std::uint64_t>> incoming(n);
  for (auto& count : incoming) count.store(0u);
  std::vector<double> thread_mass(threads, 0.0);
  parallel_for(n, threads, [&](int first, int last, int thread) {
    std::vector<float> row_p(k, 0.0f);
    double mass = 0.0;
    for (int row = first; row < last; ++row) {
      compute_row_probabilities_float(distances, row, k,
                                      perplexity, row_p.data());
      const std::size_t base = static_cast<std::size_t>(row) * k;
      for (int j = 0; j < k; ++j) {
        const int nb = indices(row, j) - offset;
        if (nb == row) continue;
        const float value = row_p[j];
        conditional[base + j] = value;
        ++outgoing[row];
        incoming[nb].fetch_add(1u, std::memory_order_relaxed);
        mass += value;
      }
    }
    thread_mass[thread] = mass;
  });
  const double mass = std::accumulate(thread_mass.begin(),
                                      thread_mass.end(), 0.0);
  if (!std::isfinite(mass) || mass <= 0.0) {
    Rcpp::stop("Resident t-SNE probability normalization failed.");
  }
  SparseProbabilitiesF p;
  p.row_ptr.resize(static_cast<std::size_t>(n) + 1u, 0u);
  for (int row = 0; row < n; ++row) {
    p.row_ptr[static_cast<std::size_t>(row + 1)] =
      p.row_ptr[static_cast<std::size_t>(row)] + outgoing[row] +
      incoming[row].load(std::memory_order_relaxed);
  }
  const auto total = p.row_ptr[static_cast<std::size_t>(n)];
  p.col.resize(static_cast<std::size_t>(total));
  p.val.resize(static_cast<std::size_t>(total));
  std::vector<std::atomic<std::uint64_t>> fill(n);
  for (int row = 0; row < n; ++row) {
    fill[row].store(p.row_ptr[static_cast<std::size_t>(row)] +
                    outgoing[row], std::memory_order_relaxed);
  }
  const float scale = static_cast<float>(0.5 / mass);
  parallel_for(n, threads, [&](int first, int last, int) {
    for (int row = first; row < last; ++row) {
      const std::size_t base = static_cast<std::size_t>(row) * k;
      std::uint64_t pos = p.row_ptr[static_cast<std::size_t>(row)];
      for (int j = 0; j < k; ++j) {
        const int nb = indices(row, j) - offset;
        if (nb == row) continue;
        const float value = conditional[base + j] * scale;
        p.col[static_cast<std::size_t>(pos)] = nb;
        p.val[static_cast<std::size_t>(pos++)] = value;
        const auto reverse = fill[nb].fetch_add(
          1u, std::memory_order_relaxed);
        p.col[static_cast<std::size_t>(reverse)] = row;
        p.val[static_cast<std::size_t>(reverse)] = value;
      }
    }
  });
  return p;
}
#endif

template <typename T>
struct FftPlanT {
  int size = 0;
  std::vector<int> bit_reverse;
  std::vector<std::complex<T>> forward_twiddles;
  std::vector<std::complex<T>> inverse_twiddles;
  std::vector<std::complex<T>> transpose_scratch;

  void ensure(const int requested_size) {
    if (size == requested_size) return;
    size = requested_size;
    bit_reverse.resize(static_cast<std::size_t>(size));
    int bits = 0;
    for (int value = size; value > 1; value >>= 1) ++bits;
    for (int i = 0; i < size; ++i) {
      unsigned int value = static_cast<unsigned int>(i);
      unsigned int reversed = 0u;
      for (int bit = 0; bit < bits; ++bit) {
        reversed = (reversed << 1u) | (value & 1u);
        value >>= 1u;
      }
      bit_reverse[static_cast<std::size_t>(i)] = static_cast<int>(reversed);
    }

    const int half = size >> 1;
    forward_twiddles.resize(static_cast<std::size_t>(half));
    inverse_twiddles.resize(static_cast<std::size_t>(half));
    for (int j = 0; j < half; ++j) {
      const T angle = static_cast<T>(6.283185307179586476925286766559) *
        static_cast<T>(j) / static_cast<T>(size);
      forward_twiddles[static_cast<std::size_t>(j)] =
        std::complex<T>(std::cos(angle), std::sin(angle));
      inverse_twiddles[static_cast<std::size_t>(j)] =
        std::complex<T>(std::cos(angle), -std::sin(angle));
    }
    transpose_scratch.resize(static_cast<std::size_t>(size) * size);
  }
};

template <typename T>
void fft_1d_t(std::complex<T>* a,
              const int n,
              const bool inverse,
              const FftPlanT<T>& plan) {
  for (int i = 1; i < n; ++i) {
    const int j = plan.bit_reverse[static_cast<std::size_t>(i)];
    if (i < j) std::swap(a[i], a[j]);
  }

  const auto& twiddles = inverse ?
    plan.inverse_twiddles : plan.forward_twiddles;
  for (int len = 2; len <= n; len <<= 1) {
    const int stride = n / len;
    for (int i = 0; i < n; i += len) {
      const int half = len >> 1;
      for (int j = 0; j < half; ++j) {
        const std::complex<T> u = a[i + j];
        const std::complex<T> v = a[i + j + half] *
          twiddles[static_cast<std::size_t>(j * stride)];
        a[i + j] = u + v;
        a[i + j + half] = u - v;
      }
    }
  }

  if (inverse) {
    const T scale = static_cast<T>(1.0) / static_cast<T>(n);
    for (int i = 0; i < n; ++i) a[i] *= scale;
  }
}

template <typename T>
void fft_2d_t(std::vector<std::complex<T>>& values,
              const int size,
              const bool inverse,
              const int n_threads,
              FftPlanT<T>& plan) {
  parallel_for(size, n_threads, [&](const int begin, const int end, const int) {
    for (int row = begin; row < end; ++row) {
      fft_1d_t<T>(values.data() + static_cast<std::size_t>(row) * size, size, inverse, plan);
    }
  });

  constexpr int tile_size = 32;
  const int tile_count = (size + tile_size - 1) / tile_size;
  const auto transpose_tiled = [&](const auto& input, auto& output) {
    parallel_for(tile_count, n_threads,
                 [&](const int begin, const int end, const int) {
      for (int tile = begin; tile < end; ++tile) {
        const int row_begin = tile * tile_size;
        const int row_end = std::min(size, row_begin + tile_size);
        for (int col_begin = 0; col_begin < size; col_begin += tile_size) {
          const int col_end = std::min(size, col_begin + tile_size);
          for (int row = row_begin; row < row_end; ++row) {
            for (int col = col_begin; col < col_end; ++col) {
              output[static_cast<std::size_t>(col) * size + row] =
                input[static_cast<std::size_t>(row) * size + col];
            }
          }
        }
      }
    });
  };
  transpose_tiled(values, plan.transpose_scratch);
  parallel_for(size, n_threads, [&](const int begin, const int end, const int) {
    for (int row = begin; row < end; ++row) {
      fft_1d_t<T>(plan.transpose_scratch.data() +
                    static_cast<std::size_t>(row) * size,
                  size, inverse, plan);
    }
  });
  transpose_tiled(plan.transpose_scratch, values);
}

template <typename T>
T bilinear_grid_value_t(const std::vector<T>& grid,
                        const int grid_size,
                        const T gx,
                        const T gy) {
  const T cx = std::max(static_cast<T>(0.0), std::min(static_cast<T>(grid_size - 1), gx));
  const T cy = std::max(static_cast<T>(0.0), std::min(static_cast<T>(grid_size - 1), gy));
  const int x0 = std::max(0, std::min(grid_size - 2, static_cast<int>(std::floor(cx))));
  const int y0 = std::max(0, std::min(grid_size - 2, static_cast<int>(std::floor(cy))));
  const T tx = cx - static_cast<T>(x0);
  const T ty = cy - static_cast<T>(y0);
  const int x1 = x0 + 1;
  const int y1 = y0 + 1;
  const T v00 = grid[static_cast<std::size_t>(y0) * grid_size + x0];
  const T v10 = grid[static_cast<std::size_t>(y0) * grid_size + x1];
  const T v01 = grid[static_cast<std::size_t>(y1) * grid_size + x0];
  const T v11 = grid[static_cast<std::size_t>(y1) * grid_size + x1];
  return (static_cast<T>(1.0) - tx) * (static_cast<T>(1.0) - ty) * v00 +
    tx * (static_cast<T>(1.0) - ty) * v10 +
    (static_cast<T>(1.0) - tx) * ty * v01 +
    tx * ty * v11;
}

template <typename T>
struct FftGridWorkspaceT {
  int grid_size = 0;
  int fft_size = 0;
  std::int64_t n = 0;
  int n_threads = 0;
  std::vector<T> mass;
  std::vector<T> mass_x;
  std::vector<T> mass_y;
  std::vector<T> gx;
  std::vector<T> gy;
  std::vector<T> q_grid;
  std::vector<T> q2_grid;
  std::vector<T> xq2_grid;
  std::vector<T> yq2_grid;
  std::vector<double> partial_sum_q;
  std::vector<std::complex<T>> mass_fft;
  std::vector<std::complex<T>> mass_x_fft;
  std::vector<std::complex<T>> mass_y_fft;
  std::vector<std::complex<T>> kernel_q;
  std::vector<std::complex<T>> kernel_q2;
  std::vector<std::complex<T>> work;
  FftPlanT<T> fft_plan;

  void ensure(const int requested_grid_size,
              std::int64_t requested_n,
              const int requested_threads) {
    grid_size = requested_grid_size;
    fft_size = grid_size << 1;
    n = requested_n;
    n_threads = std::max(1, requested_threads);
    const std::size_t grid_total = static_cast<std::size_t>(grid_size) * grid_size;
    const std::size_t fft_total = static_cast<std::size_t>(fft_size) * fft_size;
    mass.resize(grid_total);
    mass_x.resize(grid_total);
    mass_y.resize(grid_total);
    gx.resize(static_cast<std::size_t>(n));
    gy.resize(static_cast<std::size_t>(n));
    q_grid.resize(grid_total);
    q2_grid.resize(grid_total);
    xq2_grid.resize(grid_total);
    yq2_grid.resize(grid_total);
    partial_sum_q.resize(static_cast<std::size_t>(n_threads));
    mass_fft.resize(fft_total);
    mass_x_fft.resize(fft_total);
    mass_y_fft.resize(fft_total);
    kernel_q.resize(fft_total);
    kernel_q2.resize(fft_total);
    work.resize(fft_total);
    fft_plan.ensure(fft_size);
  }

  void clear_grid_mass() {
    std::fill(mass.begin(), mass.end(), static_cast<T>(0.0));
    std::fill(mass_x.begin(), mass_x.end(), static_cast<T>(0.0));
    std::fill(mass_y.begin(), mass_y.end(), static_cast<T>(0.0));
  }
};

template <typename T>
void copy_grid_to_fft_t(const std::vector<T>& grid,
                        const int grid_size,
                        const int fft_size,
                        std::vector<std::complex<T>>& out,
                        const int n_threads) {
  parallel_for(fft_size, n_threads, [&](const int begin, const int end, const int) {
    const std::complex<T> zero(static_cast<T>(0.0), static_cast<T>(0.0));
    for (int y_cell = begin; y_cell < end; ++y_cell) {
      std::complex<T>* output_row = out.data() + static_cast<std::size_t>(y_cell) * fft_size;
      std::fill(output_row, output_row + fft_size, zero);
      if (y_cell < grid_size) {
        const T* input_row = grid.data() + static_cast<std::size_t>(y_cell) * grid_size;
        for (int x_cell = 0; x_cell < grid_size; ++x_cell) {
          output_row[x_cell] = input_row[x_cell];
        }
      }
    }
  });
}

template <typename T>
void copy_fft_to_grid_t(const std::vector<std::complex<T>>& values,
                        const int grid_size,
                        const int fft_size,
                        std::vector<T>& out,
                        const int n_threads) {
  out.resize(static_cast<std::size_t>(grid_size) * grid_size);
  parallel_for(grid_size, n_threads, [&](const int begin, const int end, const int) {
    for (int y_cell = begin; y_cell < end; ++y_cell) {
      for (int x_cell = 0; x_cell < grid_size; ++x_cell) {
        out[static_cast<std::size_t>(y_cell) * grid_size + x_cell] =
          values[static_cast<std::size_t>(y_cell) * fft_size + x_cell].real();
      }
    }
  });
}

template <typename T>
void compute_fft_grid_convolution_workspace_t(const std::vector<T>& mass,
                                              const std::vector<T>& mass_x,
                                              const std::vector<T>& mass_y,
                                              const int grid_size,
                                              const T spacing,
                                              const int n_threads,
                                              FftGridWorkspaceT<T>& ws) {
  const int fft_size = grid_size << 1;
  const std::size_t fft_total = static_cast<std::size_t>(fft_size) * fft_size;

  copy_grid_to_fft_t<T>(mass, grid_size, fft_size, ws.mass_fft, n_threads);
  copy_grid_to_fft_t<T>(mass_x, grid_size, fft_size, ws.mass_x_fft, n_threads);
  copy_grid_to_fft_t<T>(mass_y, grid_size, fft_size, ws.mass_y_fft, n_threads);
  parallel_for(static_cast<int>(fft_total), n_threads, [&](const int begin, const int end, const int) {
    const std::complex<T> zero(static_cast<T>(0.0), static_cast<T>(0.0));
    std::fill(ws.kernel_q.begin() + begin, ws.kernel_q.begin() + end, zero);
    std::fill(ws.kernel_q2.begin() + begin, ws.kernel_q2.begin() + end, zero);
  });

  const int kernel_rows = 2 * grid_size - 1;
  parallel_for(kernel_rows, n_threads, [&](const int begin, const int end, const int) {
    for (int row = begin; row < end; ++row) {
      const int dy = row - (grid_size - 1);
      const int yy = dy < 0 ? dy + fft_size : dy;
      const T y_offset = static_cast<T>(dy) * spacing;
      for (int dx = -(grid_size - 1); dx <= grid_size - 1; ++dx) {
        const int xx = dx < 0 ? dx + fft_size : dx;
        const T x_offset = static_cast<T>(dx) * spacing;
        const T d2 = x_offset * x_offset + y_offset * y_offset;
        const T q = static_cast<T>(1.0) / (static_cast<T>(1.0) + d2);
        const T q2 = q * q;
        const std::size_t pos = static_cast<std::size_t>(yy) * fft_size + xx;
        ws.kernel_q[pos] = q;
        ws.kernel_q2[pos] = q2;
      }
    }
  });

  fft_2d_t<T>(ws.mass_fft, fft_size, false, n_threads, ws.fft_plan);
  fft_2d_t<T>(ws.mass_x_fft, fft_size, false, n_threads, ws.fft_plan);
  fft_2d_t<T>(ws.mass_y_fft, fft_size, false, n_threads, ws.fft_plan);
  fft_2d_t<T>(ws.kernel_q, fft_size, false, n_threads, ws.fft_plan);
  fft_2d_t<T>(ws.kernel_q2, fft_size, false, n_threads, ws.fft_plan);

  auto convolve = [&](const std::vector<std::complex<T>>& mass_values,
                      const std::vector<std::complex<T>>& kernel_values,
                      std::vector<T>& out) {
    parallel_for(static_cast<int>(fft_total), n_threads, [&](const int begin, const int end, const int) {
      for (int i = begin; i < end; ++i) {
        ws.work[static_cast<std::size_t>(i)] =
          mass_values[static_cast<std::size_t>(i)] * kernel_values[static_cast<std::size_t>(i)];
      }
    });
    fft_2d_t<T>(ws.work, fft_size, true, n_threads, ws.fft_plan);
    copy_fft_to_grid_t<T>(ws.work, grid_size, fft_size, out, n_threads);
  };

  convolve(ws.mass_fft, ws.kernel_q, ws.q_grid);
  convolve(ws.mass_fft, ws.kernel_q2, ws.q2_grid);
  convolve(ws.mass_x_fft, ws.kernel_q2, ws.xq2_grid);
  convolve(ws.mass_y_fft, ws.kernel_q2, ws.yq2_grid);
}

float squared_distance_f(const std::vector<float>& y,
                         const int i,
                         const int j,
                         const int dims) {
  const std::size_t ib = static_cast<std::size_t>(i) * dims;
  const std::size_t jb = static_cast<std::size_t>(j) * dims;
  float out = 0.0f;
  for (int d = 0; d < dims; ++d) {
    const float diff = y[ib + d] - y[jb + d];
    out += diff * diff;
  }
  return out;
}

float compute_sum_q_f(const std::vector<float>& y,
                      const int n,
                      const int dims,
                      const int n_threads) {
  const int threads = resolve_pairwise_threads(n_threads, n);
  std::vector<double> partial(static_cast<std::size_t>(threads), 0.0);
  auto worker = [&](const int thread_id) {
    double local = 0.0;
    for (int i = thread_id; i < n - 1; i += threads) {
      for (int j = i + 1; j < n; ++j) {
        local += 2.0 / (1.0 + static_cast<double>(squared_distance_f(y, i, j, dims)));
      }
    }
    partial[static_cast<std::size_t>(thread_id)] = local;
  };
  if (threads <= 1) {
    worker(0);
  } else {
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads - 1));
    for (int t = 1; t < threads; ++t) workers.emplace_back(worker, t);
    worker(0);
    for (auto& thread : workers) thread.join();
  }
  const double sum_q = std::accumulate(partial.begin(), partial.end(), 0.0);
  return static_cast<float>(std::max(sum_q, static_cast<double>(FLT_MIN)));
}

void add_sparse_attractive_gradient_f(const SparseProbabilitiesF& p,
                                      const std::vector<float>& y,
                                      const int n,
                                      const int dims,
                                      const float exaggeration,
                                      const int n_threads,
                                      std::vector<float>& grad) {
  parallel_for(n, n_threads, [&](const int begin, const int end, const int) {
    for (int i = begin; i < end; ++i) {
      const std::size_t ib = static_cast<std::size_t>(i) * dims;
      const auto row_begin = p.row_ptr[static_cast<std::size_t>(i)];
      const auto row_end = p.row_ptr[static_cast<std::size_t>(i + 1)];
      for (auto pos = row_begin; pos < row_end; ++pos) {
        const int j = p.col[static_cast<std::size_t>(pos)];
        const std::size_t jb = static_cast<std::size_t>(j) * dims;
        float diff[3] = {0.0f, 0.0f, 0.0f};
        float d2 = 0.0f;
        for (int d = 0; d < dims; ++d) {
          diff[d] = y[ib + d] - y[jb + d];
          d2 += diff[d] * diff[d];
        }
        const float q = 1.0f / (1.0f + d2);
        const float coeff = exaggeration * p.val[static_cast<std::size_t>(pos)] * q;
        for (int d = 0; d < dims; ++d) grad[ib + d] += coeff * diff[d];
      }
    }
  });
}

void compute_gradient_pair_symmetric_f(const SparseProbabilitiesF& p,
                                       const std::vector<float>& y,
                                       const int n,
                                       const int dims,
                                       const float exaggeration,
                                       const int n_threads,
                                       std::vector<float>& grad) {
  const int threads = resolve_pairwise_threads(n_threads, n);
  std::fill(grad.begin(), grad.end(), 0.0f);
  std::vector<std::vector<float>> local_grad(
    static_cast<std::size_t>(threads),
    std::vector<float>(grad.size(), 0.0f)
  );
  std::vector<double> partial_sum_q(static_cast<std::size_t>(threads), 0.0);
  auto repulsive_worker = [&](const int thread_id) {
    std::vector<float>& g = local_grad[static_cast<std::size_t>(thread_id)];
    double local_sum_q = 0.0;
    for (int i = thread_id; i < n - 1; i += threads) {
      const std::size_t ib = static_cast<std::size_t>(i) * dims;
      for (int j = i + 1; j < n; ++j) {
        const std::size_t jb = static_cast<std::size_t>(j) * dims;
        float d2 = 0.0f;
        for (int d = 0; d < dims; ++d) {
          const float diff = y[ib + d] - y[jb + d];
          d2 += diff * diff;
        }
        const float q = 1.0f / (1.0f + d2);
        local_sum_q += 2.0 * static_cast<double>(q);
        const float coeff = -(q * q);
        for (int d = 0; d < dims; ++d) {
          const float step = coeff * (y[ib + d] - y[jb + d]);
          g[ib + d] += step;
          g[jb + d] -= step;
        }
      }
    }
    partial_sum_q[static_cast<std::size_t>(thread_id)] = local_sum_q;
  };
  if (threads <= 1) {
    repulsive_worker(0);
  } else {
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads - 1));
    for (int t = 1; t < threads; ++t) workers.emplace_back(repulsive_worker, t);
    repulsive_worker(0);
    for (auto& thread : workers) thread.join();
  }
  const float inv_sum_q = static_cast<float>(1.0 / std::max(
    std::accumulate(partial_sum_q.begin(), partial_sum_q.end(), 0.0),
    static_cast<double>(FLT_MIN)
  ));
  parallel_for(static_cast<int>(grad.size()), threads, [&](const int begin, const int end, const int) {
    for (int index = begin; index < end; ++index) {
      float value = 0.0f;
      for (int t = 0; t < threads; ++t) {
        value += local_grad[static_cast<std::size_t>(t)][static_cast<std::size_t>(index)];
      }
      grad[static_cast<std::size_t>(index)] = value * inv_sum_q;
    }
  });
  add_sparse_attractive_gradient_f(p, y, n, dims, exaggeration, n_threads, grad);
}

#include "tsne_fft_3d.h"

template <typename Row>
void compute_gradient_fft_grid_f(const SparseProbabilitiesF* p,
                                 const std::vector<float>& y,
                                 Row n,
                                 const int dims,
                                 const float exaggeration,
                                 const int n_threads,
                                 FftGridWorkspaceT<float>* workspace,
                                 std::vector<float>& grad,
                                 const int grid_size_override) {
  if (dims != 2) {
    Rcpp::stop("Two-dimensional FFT repulsion requires two coordinates.");
  }
  std::fill(grad.begin(), grad.end(), 0.0f);
  const int grid_size = grid_size_override > 0 ?
    grid_size_override : tsne_fft_grid_size(n);
  float min_x = y[0], max_x = y[0], min_y = y[1], max_y = y[1];
  for (Row i = 1; i < n; ++i) {
    const std::size_t base = static_cast<std::size_t>(i) * 2u;
    min_x = std::min(min_x, y[base]);
    max_x = std::max(max_x, y[base]);
    min_y = std::min(min_y, y[base + 1u]);
    max_y = std::max(max_y, y[base + 1u]);
  }
  const float cx = 0.5f * (min_x + max_x);
  const float cy = 0.5f * (min_y + max_y);
  float span = std::max(max_x - min_x, max_y - min_y);
  if (!std::isfinite(span) || span <= 0.0f) span = 1.0f;
  const float half = 0.55f * span + 1.0e-3f;
  const float lower_x = cx - half;
  const float lower_y = cy - half;
  const float spacing = (2.0f * half) / static_cast<float>(grid_size - 1);
  const float inv_spacing = 1.0f / spacing;

  FftGridWorkspaceT<float> local_workspace;
  FftGridWorkspaceT<float>& ws = workspace == nullptr ? local_workspace : *workspace;
  ws.ensure(grid_size, n, n_threads);
  ws.clear_grid_mass();
  for (Row i = 0; i < n; ++i) {
    const std::size_t base = static_cast<std::size_t>(i) * 2u;
    const float x_coord = y[base];
    const float y_coord = y[base + 1u];
    const float raw_x = (x_coord - lower_x) * inv_spacing;
    const float raw_y = (y_coord - lower_y) * inv_spacing;
    const float clamped_x = std::max(0.0f, std::min(static_cast<float>(grid_size - 1), raw_x));
    const float clamped_y = std::max(0.0f, std::min(static_cast<float>(grid_size - 1), raw_y));
    const int x0 = std::max(0, std::min(grid_size - 2, static_cast<int>(std::floor(clamped_x))));
    const int y0 = std::max(0, std::min(grid_size - 2, static_cast<int>(std::floor(clamped_y))));
    const int x1 = x0 + 1;
    const int y1 = y0 + 1;
    const float tx = clamped_x - static_cast<float>(x0);
    const float ty = clamped_y - static_cast<float>(y0);
    ws.gx[static_cast<std::size_t>(i)] = clamped_x;
    ws.gy[static_cast<std::size_t>(i)] = clamped_y;
    const float w00 = (1.0f - tx) * (1.0f - ty);
    const float w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty;
    const float w11 = tx * ty;
    const std::size_t p00 = static_cast<std::size_t>(y0) * grid_size + x0;
    const std::size_t p10 = static_cast<std::size_t>(y0) * grid_size + x1;
    const std::size_t p01 = static_cast<std::size_t>(y1) * grid_size + x0;
    const std::size_t p11 = static_cast<std::size_t>(y1) * grid_size + x1;
    ws.mass[p00] += w00;
    ws.mass[p10] += w10;
    ws.mass[p01] += w01;
    ws.mass[p11] += w11;
    ws.mass_x[p00] += w00 * x_coord;
    ws.mass_x[p10] += w10 * x_coord;
    ws.mass_x[p01] += w01 * x_coord;
    ws.mass_x[p11] += w11 * x_coord;
    ws.mass_y[p00] += w00 * y_coord;
    ws.mass_y[p10] += w10 * y_coord;
    ws.mass_y[p01] += w01 * y_coord;
    ws.mass_y[p11] += w11 * y_coord;
  }

  compute_fft_grid_convolution_workspace_t<float>(
    ws.mass, ws.mass_x, ws.mass_y, grid_size, spacing, n_threads, ws
  );

  const TsneFftDiagonal diagonal(spacing);
  std::fill(ws.partial_sum_q.begin(), ws.partial_sum_q.end(), 0.0);
  parallel_for(n, n_threads, [&](Row begin, Row end, const int thread_id) {
    double local_sum_q = 0.0;
    for (Row i = begin; i < end; ++i) {
      const auto row = static_cast<std::size_t>(i);
      const float x = ws.gx[row], y_grid = ws.gy[row];
      local_sum_q += bilinear_grid_value_t<float>(
        ws.q_grid, grid_size, x, y_grid
      ) + diagonal.deficit(x, y_grid);
    }
    ws.partial_sum_q[static_cast<std::size_t>(thread_id)] = local_sum_q;
  });
  const double grid_sum_q = std::accumulate(
    ws.partial_sum_q.begin(), ws.partial_sum_q.end(), 0.0
  ) - static_cast<double>(n);
  // Subtracting self-mass is cancellation-prone for small sparse layouts.
  const double sum_q = n <= 256 ?
    compute_sum_q_f(y, static_cast<int>(n), dims, n_threads) : grid_sum_q;
  if (!std::isfinite(sum_q) || sum_q <= 0.0) {
    Rcpp::stop("FFT t-SNE repulsion normalization is invalid.");
  }
  const float inv_sum_q = static_cast<float>(1.0 / sum_q);

  parallel_for(n, n_threads, [&](Row begin, Row end, const int) {
    for (Row i = begin; i < end; ++i) {
      const std::size_t base = static_cast<std::size_t>(i) * 2u;
      const float px = ws.gx[static_cast<std::size_t>(i)];
      const float py = ws.gy[static_cast<std::size_t>(i)];
      const float q2_value = bilinear_grid_value_t<float>(ws.q2_grid, grid_size, px, py);
      const float xq2_value = bilinear_grid_value_t<float>(ws.xq2_grid, grid_size, px, py);
      const float yq2_value = bilinear_grid_value_t<float>(ws.yq2_grid, grid_size, px, py);
      grad[base] = -(y[base] * q2_value - xq2_value) * inv_sum_q;
      grad[base + 1u] = -(y[base + 1u] * q2_value - yq2_value) * inv_sum_q;
    }
  });
  if (p != nullptr) {
    add_sparse_attractive_gradient_f(*p, y, static_cast<int>(n), dims,
                                     exaggeration, n_threads, grad);
  }
}

void compute_gradient_f(const SparseProbabilitiesF& p,
                        const std::vector<float>& y,
                        const int n,
                        const int dims,
                        const float exaggeration,
                        const int n_threads,
                        const std::string& repulsion_mode,
                        FftGridWorkspaceT<float>* fft_workspace,
                        TsneFft3dWorkspace* fft_3d_workspace,
                        std::vector<float>& grad) {
  if (repulsion_mode == "fft_grid") {
    compute_gradient_fft_grid_f(
      &p, y, n, dims, exaggeration, n_threads, fft_workspace, grad, 0
    );
  } else if (repulsion_mode == "fft_grid_3d") {
    compute_gradient_fft_3d_f(
      &p, y, n, exaggeration, n_threads, *fft_3d_workspace, grad
    );
  } else {
    Rcpp::stop("Unknown t-SNE repulsion mode.");
  }
}

template <typename Row>
void zero_mean_f(std::vector<float>& y, Row n, const int dims) {
  std::array<double, 3> mean{{0.0, 0.0, 0.0}};
  for (Row i = 0; i < n; ++i) {
    const std::size_t base = static_cast<std::size_t>(i) * dims;
    for (int d = 0; d < dims; ++d) mean[static_cast<std::size_t>(d)] += y[base + d];
  }
  for (int d = 0; d < dims; ++d) mean[static_cast<std::size_t>(d)] /= static_cast<double>(n);
  for (Row i = 0; i < n; ++i) {
    const std::size_t base = static_cast<std::size_t>(i) * dims;
    for (int d = 0; d < dims; ++d) y[base + d] -= static_cast<float>(mean[static_cast<std::size_t>(d)]);
  }
}

float sign_tsne_f(float x) {
  return x == 0.0f ? 0.0f : (x < 0.0f ? -1.0f : 1.0f);
}

template <typename Row>
void apply_open_tsne_update_f(std::vector<float>& y,
                              std::vector<float>& update,
                              std::vector<float>& gains,
                              const std::vector<float>& grad,
                              Row n,
                              const int dims,
                              const float learning_rate,
                              const float momentum,
                              const float min_gain,
                              const float max_step_norm,
                              const int n_threads) {
  const bool clip_steps = std::isfinite(max_step_norm) && max_step_norm > 0.0f;
  const float max_step_norm_sq = max_step_norm * max_step_norm;
  parallel_for(n, n_threads, [&](Row begin, Row end, int) {
    for (Row i = begin; i < end; ++i) {
      const std::size_t base = static_cast<std::size_t>(i) * dims;
      float step_norm_sq = 0.0f;
      for (int d = 0; d < dims; ++d) {
        const std::size_t index = base + static_cast<std::size_t>(d);
        if (sign_tsne_f(update[index]) != sign_tsne_f(grad[index])) {
          gains[index] += 0.2f;
        } else {
          gains[index] = gains[index] * 0.8f + min_gain;
        }
        if (gains[index] < min_gain) gains[index] = min_gain;
        update[index] = momentum * update[index] - learning_rate * gains[index] * grad[index];
        step_norm_sq += update[index] * update[index];
      }
      float scale = 1.0f;
      if (clip_steps && step_norm_sq > max_step_norm_sq) {
        scale = max_step_norm / std::sqrt(std::max(step_norm_sq, FLT_MIN));
      }
      for (int d = 0; d < dims; ++d) {
        const std::size_t index = base + static_cast<std::size_t>(d);
        update[index] *= scale;
        y[index] += update[index];
      }
    }
  });
}

double evaluate_kl_f(const SparseProbabilitiesF& p,
                     const std::vector<float>& y,
                     const int n,
                     const int dims,
                     const int n_threads,
                     std::vector<double>* row_costs = nullptr) {
  // Promote before subtraction and squaring, even for float32 layouts.
  const auto distance_sq = [&](int i, int j) {
    const std::size_t a = static_cast<std::size_t>(i) * dims;
    const std::size_t b = static_cast<std::size_t>(j) * dims;
    double d2 = 0.0;
    for (int d = 0; d < dims; ++d) {
      const double delta = static_cast<double>(y[a + d]) - y[b + d];
      d2 += delta * delta;
    }
    return d2;
  };
  const int threads = resolve_threads(n_threads, n);
  const int workers = resolve_pairwise_threads(threads, n);
  std::vector<double> sums(workers, 0.0);
  parallel_for(workers, workers, [&](int, int, int t) {
    double local = 0.0;
    for (std::int64_t i = t; i < n - 1; i += workers) {
      for (int j = i + 1; j < n; ++j) {
        local += 2.0 / (1.0 + distance_sq(i, j));
      }
    }
    sums[t] = local;
  });
  const double sum_q = std::accumulate(sums.begin(), sums.end(), 0.0);
  if (!std::isfinite(sum_q) || sum_q <= 0.0) {
    Rcpp::stop("Invalid t-SNE KL normalization.");
  }
  const double log_sum_q = std::log(sum_q);
  std::vector<double> partial(static_cast<std::size_t>(threads), 0.0);
  if (row_costs != nullptr) row_costs->assign(static_cast<std::size_t>(n), 0.0);
  parallel_for(n, threads, [&](const int begin, const int end, const int thread_id) {
    double local = 0.0;
    for (int i = begin; i < end; ++i) {
      double row_total = 0.0;
      const auto row_begin = p.row_ptr[static_cast<std::size_t>(i)];
      const auto row_end = p.row_ptr[static_cast<std::size_t>(i + 1)];
      for (auto pos = row_begin; pos < row_end; ++pos) {
        const int j = p.col[static_cast<std::size_t>(pos)];
        const double p_ij = p.val[static_cast<std::size_t>(pos)];
        if (p_ij == 0.0) continue;
        row_total += p_ij * (std::log(p_ij) + log_sum_q +
                             std::log1p(distance_sq(i, j)));
      }
      if (row_costs != nullptr) (*row_costs)[static_cast<std::size_t>(i)] = row_total;
      local += row_total;
    }
    partial[static_cast<std::size_t>(thread_id)] = local;
  });
  return std::accumulate(partial.begin(), partial.end(), 0.0);
}

double sign_tsne(double x) {
  return x == 0.0 ? 0.0 : (x < 0.0 ? -1.0 : 1.0);
}

int resolve_reference_index_offset(const IntegerMatrix& indices,
                                   const int n_reference) {
  int min_idx = std::numeric_limits<int>::max();
  int max_idx = std::numeric_limits<int>::min();
  for (int i = 0; i < indices.nrow(); ++i) {
    for (int j = 0; j < indices.ncol(); ++j) {
      min_idx = std::min(min_idx, indices(i, j));
      max_idx = std::max(max_idx, indices(i, j));
    }
  }
  return (min_idx >= 1 && max_idx <= n_reference) ? 1 : 0;
}

void initialize_tsne_transform(const NumericMatrix& reference_layout,
                               const IntegerMatrix& indices,
                               const NumericMatrix& distances,
                               const int offset,
                               const std::string& initialization,
                               const int seed,
                               const int query_begin,
                               const int batch_n,
                               const int n_threads,
                               std::vector<double>& y) {
  const int k = indices.ncol();
  const int dims = reference_layout.ncol();
  const std::size_t active_size = static_cast<std::size_t>(batch_n) * dims;

  if (initialization == "random") {
    const unsigned int resolved_seed = seed == NA_INTEGER ?
      5489u :
      static_cast<unsigned int>(seed);
    parallel_for(batch_n, n_threads, [&](const int begin, const int end, const int) {
      std::normal_distribution<double> normal(0.0, 1.0e-4);
      for (int i = begin; i < end; ++i) {
        const int global_i = query_begin + i;
        std::mt19937 rng(
          mix_uint32(resolved_seed ^ (static_cast<std::uint32_t>(global_i + 1) * 0x9e3779b9u))
        );
        for (int d = 0; d < dims; ++d) {
          y[static_cast<std::size_t>(i) * dims + d] = normal(rng);
        }
      }
    });
    return;
  }

  std::fill(y.begin(), y.begin() + active_size, 0.0);
  parallel_for(batch_n, n_threads, [&](const int begin, const int end, const int) {
    std::vector<double> values(static_cast<std::size_t>(k), 0.0);
    for (int i = begin; i < end; ++i) {
      const int global_i = query_begin + i;
      const std::size_t ib = static_cast<std::size_t>(i) * dims;
      for (int d = 0; d < dims; ++d) {
        if (initialization == "weighted") {
          double numerator = 0.0;
          double denominator = DBL_MIN;
          for (int j = 0; j < k; ++j) {
            const int ref = indices(global_i, j) - offset;
            const double distance = std::max(0.0, distances(global_i, j));
            const double weight = 1.0 / (distance + 1e-6);
            numerator += weight * reference_layout(ref, d);
            denominator += weight;
          }
          y[ib + d] = numerator / denominator;
        } else {
          for (int j = 0; j < k; ++j) {
            const int ref = indices(global_i, j) - offset;
            values[static_cast<std::size_t>(j)] = reference_layout(ref, d);
          }
          const int mid = k / 2;
          std::nth_element(values.begin(), values.begin() + mid, values.end());
          double median = values[static_cast<std::size_t>(mid)];
          if ((k & 1) == 0) {
            std::nth_element(values.begin(), values.begin() + mid - 1, values.begin() + mid);
            median = 0.5 * (median + values[static_cast<std::size_t>(mid - 1)]);
          }
          y[ib + d] = median;
        }
      }
    }
  });
}

void compute_tsne_transform_gradient(const NumericMatrix& reference_layout,
                                     const IntegerMatrix& indices,
                                     const std::vector<double>& probabilities,
                                     const std::vector<double>& y,
                                     const int offset,
                                     const int query_begin,
                                     const int batch_n,
                                     const double exaggeration,
                                     const int n_negatives,
                                     const int exact_repulsion_threshold,
                                     const int n_threads,
                                     const int seed,
                                     TsneTransformGradientWorkspace& workspace,
                                     std::vector<double>& grad) {
  const int k = indices.ncol();
  const int n_reference = reference_layout.nrow();
  const int dims = reference_layout.ncol();
  const bool exact_repulsion = n_reference <= exact_repulsion_threshold ||
    n_negatives >= n_reference;
  std::fill(grad.begin(), grad.begin() + static_cast<std::size_t>(batch_n) * dims, 0.0);
  workspace.ensure(
    n_threads,
    exact_repulsion ? n_reference : std::max(1, n_negatives),
    std::max(1, n_negatives)
  );

  parallel_for(batch_n, n_threads, [&](const int begin, const int end, const int thread_id) {
    std::vector<int>& sampled = workspace.sampled[static_cast<std::size_t>(thread_id)];
    std::vector<double>& q_values = workspace.q_values[static_cast<std::size_t>(thread_id)];

    for (int i = begin; i < end; ++i) {
      const int global_i = query_begin + i;
      const std::size_t ib = static_cast<std::size_t>(i) * dims;
      double sum_q = DBL_MIN;
      std::uint32_t rng_state = mix_uint32(
        static_cast<std::uint32_t>(seed) ^
          (static_cast<std::uint32_t>(global_i + 1) * 0x9e3779b9u)
      );

      if (exact_repulsion) {
        for (int ref = 0; ref < n_reference; ++ref) {
          double d2 = 0.0;
          for (int d = 0; d < dims; ++d) {
            const double diff = y[ib + d] - reference_layout(ref, d);
            d2 += diff * diff;
          }
          const double q = 1.0 / (1.0 + d2);
          q_values[static_cast<std::size_t>(ref)] = q;
          sum_q += q;
        }
        for (int ref = 0; ref < n_reference; ++ref) {
          const double q = q_values[static_cast<std::size_t>(ref)];
          const double coeff = -(q * q) / sum_q;
          for (int d = 0; d < dims; ++d) {
            grad[ib + d] += coeff * (y[ib + d] - reference_layout(ref, d));
          }
        }
      } else {
        for (int m = 0; m < n_negatives; ++m) {
          const int ref = uniform_index(rng_state, n_reference);
          sampled[static_cast<std::size_t>(m)] = ref;
          double d2 = 0.0;
          for (int d = 0; d < dims; ++d) {
            const double diff = y[ib + d] - reference_layout(ref, d);
            d2 += diff * diff;
          }
          const double q = 1.0 / (1.0 + d2);
          q_values[static_cast<std::size_t>(m)] = q;
          sum_q += q;
        }
        for (int m = 0; m < n_negatives; ++m) {
          const int ref = sampled[static_cast<std::size_t>(m)];
          const double q = q_values[static_cast<std::size_t>(m)];
          const double coeff = -(q * q) / sum_q;
          for (int d = 0; d < dims; ++d) {
            grad[ib + d] += coeff * (y[ib + d] - reference_layout(ref, d));
          }
        }
      }

      const std::size_t p_base = static_cast<std::size_t>(i) * k;
      for (int j = 0; j < k; ++j) {
        const int ref = indices(global_i, j) - offset;
        double d2 = 0.0;
        for (int d = 0; d < dims; ++d) {
          const double diff = y[ib + d] - reference_layout(ref, d);
          d2 += diff * diff;
        }
        const double q = 1.0 / (1.0 + d2);
        const double coeff = exaggeration * probabilities[p_base + j] * q;
        for (int d = 0; d < dims; ++d) {
          grad[ib + d] += coeff * (y[ib + d] - reference_layout(ref, d));
        }
      }
    }
  });
}

void compute_tsne_transform_gradient_2d_flat(const std::vector<double>& reference_layout,
                                             const IntegerMatrix& indices,
                                             const std::vector<double>& probabilities,
                                             const std::vector<double>& y,
                                             const int offset,
                                             const int query_begin,
                                             const int batch_n,
                                             const double exaggeration,
                                             const int n_negatives,
                                             const int exact_repulsion_threshold,
                                             const int n_threads,
                                             const int seed,
                                             TsneTransformGradientWorkspace& workspace,
                                             std::vector<double>& grad) {
  const int k = indices.ncol();
  const int n_reference = static_cast<int>(reference_layout.size() / 2u);
  const bool exact_repulsion = n_reference <= exact_repulsion_threshold ||
    n_negatives >= n_reference;
  std::fill(grad.begin(), grad.begin() + static_cast<std::size_t>(batch_n) * 2u, 0.0);
  workspace.ensure(
    n_threads,
    exact_repulsion ? n_reference : std::max(1, n_negatives),
    std::max(1, n_negatives)
  );

  parallel_for(batch_n, n_threads, [&](const int begin, const int end, const int thread_id) {
    std::vector<int>& sampled = workspace.sampled[static_cast<std::size_t>(thread_id)];
    std::vector<double>& q_values = workspace.q_values[static_cast<std::size_t>(thread_id)];

    for (int i = begin; i < end; ++i) {
      const int global_i = query_begin + i;
      const std::size_t ib = static_cast<std::size_t>(i) * 2u;
      const double yi0 = y[ib];
      const double yi1 = y[ib + 1u];
      double g0 = 0.0;
      double g1 = 0.0;
      double sum_q = DBL_MIN;
      std::uint32_t rng_state = mix_uint32(
        static_cast<std::uint32_t>(seed) ^
          (static_cast<std::uint32_t>(global_i + 1) * 0x9e3779b9u)
      );

      if (exact_repulsion) {
        for (int ref = 0; ref < n_reference; ++ref) {
          const std::size_t rb = static_cast<std::size_t>(ref) * 2u;
          const double dx = yi0 - reference_layout[rb];
          const double dy = yi1 - reference_layout[rb + 1u];
          const double q = 1.0 / (1.0 + dx * dx + dy * dy);
          q_values[static_cast<std::size_t>(ref)] = q;
          sum_q += q;
        }
        const double inv_sum_q = 1.0 / sum_q;
        for (int ref = 0; ref < n_reference; ++ref) {
          const std::size_t rb = static_cast<std::size_t>(ref) * 2u;
          const double q = q_values[static_cast<std::size_t>(ref)];
          const double coeff = -(q * q) * inv_sum_q;
          g0 += coeff * (yi0 - reference_layout[rb]);
          g1 += coeff * (yi1 - reference_layout[rb + 1u]);
        }
      } else {
        for (int m = 0; m < n_negatives; ++m) {
          const int ref = uniform_index(rng_state, n_reference);
          sampled[static_cast<std::size_t>(m)] = ref;
          const std::size_t rb = static_cast<std::size_t>(ref) * 2u;
          const double dx = yi0 - reference_layout[rb];
          const double dy = yi1 - reference_layout[rb + 1u];
          const double q = 1.0 / (1.0 + dx * dx + dy * dy);
          q_values[static_cast<std::size_t>(m)] = q;
          sum_q += q;
        }
        const double inv_sum_q = 1.0 / sum_q;
        for (int m = 0; m < n_negatives; ++m) {
          const int ref = sampled[static_cast<std::size_t>(m)];
          const std::size_t rb = static_cast<std::size_t>(ref) * 2u;
          const double q = q_values[static_cast<std::size_t>(m)];
          const double coeff = -(q * q) * inv_sum_q;
          g0 += coeff * (yi0 - reference_layout[rb]);
          g1 += coeff * (yi1 - reference_layout[rb + 1u]);
        }
      }

      const std::size_t p_base = static_cast<std::size_t>(i) * k;
      for (int j = 0; j < k; ++j) {
        const int ref = indices(global_i, j) - offset;
        const std::size_t rb = static_cast<std::size_t>(ref) * 2u;
        const double dx = yi0 - reference_layout[rb];
        const double dy = yi1 - reference_layout[rb + 1u];
        const double q = 1.0 / (1.0 + dx * dx + dy * dy);
        const double coeff = exaggeration * probabilities[p_base + j] * q;
        g0 += coeff * dx;
        g1 += coeff * dy;
      }
      grad[ib] = g0;
      grad[ib + 1u] = g1;
    }
  });
}

// A padded final shard can end past INT_MAX even when all row IDs fit.
constexpr int resident_tsne_block_end(int first, int block, int n) {
  return first + std::min(block, n - first);
}
static_assert(resident_tsne_block_end(INT_MAX / 2 + 1, INT_MAX / 2 + 1,
              INT_MAX) == INT_MAX, "Last t-SNE shard must not wrap");

} // namespace

#ifdef FASTEMBEDR_HAS_CUDA
TsneUniformScan tsne_scan_neighbors(const int* ids, const void* distances,
    int n, int k, bool float_input, int requested, int& workers) {
  // Amortize worker setup over at least 64K edges per additional worker.
  const auto edges = static_cast<std::int64_t>(n) * k;
  const auto limit = std::max<std::int64_t>(1, edges / 65536);
  workers = std::min<std::int64_t>(resolve_threads(requested, n), limit);
  const auto hardware = std::thread::hardware_concurrency();
  if (hardware && hardware < static_cast<unsigned>(workers))
    workers = static_cast<int>(hardware);
  auto scan = [&](int first, int last) {
    TsneUniformScan out;
    if (float_input)
      out.scan<float>(ids, distances, n, k, first, last);
    else
      out.scan<double>(ids, distances, n, k, first, last);
    return out;
  };
  if (workers == 1) return scan(0, n);
  std::vector<TsneUniformScan> parts(workers);
  auto part = [&](int first, int last, int worker) {
    parts[worker] = scan(first, last);
  };
  ParallelExecutor executor(workers);
  executor.run(n, workers, part);
  TsneUniformScan result;
  for (const auto& part : parts) result.merge(part);
  return result;
}
#endif

#if defined(FASTEMBEDR_HAS_CUDA) && defined(FASTEMBEDR_HAS_NCCL)
void resident_tsne_cuda_check(int status) {
  if (status != 0) Rcpp::stop(std::string(
    "Resident multi-GPU t-SNE failed: ") +
    fastembedr_cuda_embedding_last_error());
}

void resident_tsne_attract(void* context,
                           const SparseProbabilitiesF& graph,
                           int rank, int begin, int end,
                           int capacity, float exaggeration) {
  std::vector<int> heads;
  std::vector<int> tails;
  std::vector<float> weights;
  heads.reserve(capacity);
  tails.reserve(capacity);
  weights.reserve(capacity);
  const auto flush = [&]() {
    if (heads.empty()) return;
    const int status = fastembedr_massive_tsne_multigpu_attract(
      context, rank, heads.data(), tails.data(), weights.data(),
      static_cast<int>(heads.size()), exaggeration);
    if (status != 0) throw std::runtime_error(
      fastembedr_cuda_embedding_last_error());
    heads.clear();
    tails.clear();
    weights.clear();
  };
  for (int row = begin; row < end; ++row) {
    const auto first = graph.row_ptr[static_cast<std::size_t>(row)];
    const auto last = graph.row_ptr[static_cast<std::size_t>(row + 1)];
    for (auto edge = first; edge < last; ++edge) {
      heads.push_back(row);
      tails.push_back(graph.col[static_cast<std::size_t>(edge)]);
      weights.push_back(graph.val[static_cast<std::size_t>(edge)]);
      if (static_cast<int>(heads.size()) == capacity) flush();
    }
  }
  flush();
}

#endif

// Preserve float32 reduction order without a full squared-score matrix.
// Use R's wide offsets even when each dimension fits a signed integer.
// [[Rcpp::export(rng = false)]]
SEXP tsne_scale_pca_cpp(SEXP data, int components) {
  if (TYPEOF(data) != INTSXP || !Rf_isMatrix(data) ||
      components < 1 || components > Rf_ncols(data) || Rf_nrows(data) < 1)
    Rcpp::stop("Invalid float32 PCA scores or component count.");
  const R_xlen_t n = Rf_nrows(data);
  Rcpp::Shield<SEXP> result(Rf_allocMatrix(INTSXP, n, components));
  const int* src = INTEGER(data);
  int* dst = INTEGER(result);
  double max_square = 0;
  for (int j = 0; j < components; ++j) {
    Rcpp::checkUserInterrupt();
    const R_xlen_t start = n * j;
    float sum = 0, squares = 0;
    for (R_xlen_t i = start; i < start + n; ++i)
      sum += int_bits_to_float(src[i]);
    const float mean = sum / static_cast<float>(n);
    for (R_xlen_t i = start; i < start + n; ++i) {
      const float value = int_bits_to_float(src[i]) - mean;
      std::memcpy(dst + i, &value, sizeof(value));
      // Round before adding, even on platforms that contract a*b+c.
      const volatile float square = value * value;
      squares += square;
    }
    const double m2 = squares / static_cast<float>(n);
    if (!std::isfinite(m2) || m2 > max_square) max_square = m2;
  }
  if (n > 1) max_square = max_square * n / (n - 1);
  if (std::isfinite(max_square) && max_square > 0) {
    const float scale = static_cast<float>(1e-4 / std::sqrt(max_square));
    for (R_xlen_t i = 0; i < n * components; ++i) {
      const float value = int_bits_to_float(dst[i]) * scale;
      std::memcpy(dst + i, &value, sizeof(value));
    }
  }
  return result;
}

// The callback stays on the R thread. Disarm even a retained handle on
// return or exception, then join startup before leaving the public fit.
// [[Rcpp::export(rng = false)]]
SEXP tsne_with_cuda_team_cpp(IntegerVector devices, Rcpp::Function fit) {
#if defined(FASTEMBEDR_HAS_CUDA) && defined(FASTEMBEDR_HAS_NCCL)
  std::vector<int> order(devices.begin(), devices.end());
  auto sorted = order;
  std::sort(sorted.begin(), sorted.end());
  if (sorted.size() < 2 || sorted.front() < 0 ||
      std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
    Rcpp::stop("Expected distinct CUDA t-SNE devices.");
  TsneTeamSetup setup(order);
  Rcpp::Shield<SEXP> handle(R_MakeExternalPtr(&setup,
    Rf_install("fastEmbedR_tsne_setup"), R_NilValue));
  struct Clear {
    SEXP ptr;
    ~Clear() { R_ClearExternalPtr(ptr); }
  } clear{handle};
  return fit(handle);
#else
  Rcpp::stop("Resident multi-GPU t-SNE requires CUDA and NCCL.");
#endif
}

// [[Rcpp::export]]
List knn_tsne_opentsne_cuda_multigpu_cpp(
    IntegerMatrix indices, SEXP distances, SEXP y_init,
    int n_components, double perplexity, int early_iter,
    int normal_iter, double early_exag, double exag,
    double learning_rate, bool learning_rate_auto,
    double initial_momentum, double final_momentum,
    double min_gain, double max_step_norm, int n_threads,
    IntegerVector devices, bool supplied_float = false,
    SEXP neighbor_corrections = R_NilValue, SEXP cuda_team = R_NilValue) {
#if defined(FASTEMBEDR_HAS_CUDA) && defined(FASTEMBEDR_HAS_NCCL)
  const int n = indices.nrow();
  const int k = indices.ncol();
  const auto dims = distance_sexp_dims(distances);
  const auto init_dims = distance_sexp_dims(y_init);
  if (n < 2 || k < 1 || dims.first != n || dims.second != k ||
      init_dims.first != n || init_dims.second != n_components ||
      (n_components != 2 && n_components != 3) ||
      devices.size() < 2 || devices.size() > n ||
      early_iter < 0 || normal_iter < 0 ||
      early_iter > INT_MAX - normal_iter ||
      early_iter + normal_iter < 1 || !std::isfinite(perplexity) ||
      perplexity <= 0 || perplexity > k ||
      early_exag <= 0 || exag <= 0 || min_gain <= 0 ||
      (!learning_rate_auto && learning_rate <= 0)) {
    Rcpp::stop("Invalid resident multi-GPU t-SNE request.");
  }
  if (!Rf_isNull(neighbor_corrections) &&
      (!supplied_float || n_components != 2 || !is_float32_s4(distances) ||
       k != kTsneCompactDegree || perplexity != k || n <= k ||
       (devices.size() != 2 && devices.size() != 4 && devices.size() != 8)))
    Rcpp::stop("Expected supplied 2D uniform float32 rank-30 t-SNE on "
               "two, four or eight GPUs for neighbor correction.");
  TsneCudaCorrections corrections;
  const int threads = resolve_threads(n_threads, n);
  const auto started = std::chrono::steady_clock::now();
  SparseProbabilitiesF graph;
  if (n_components == 3) {
    auto values = copy_distances_float_sexp(distances, threads);
    graph = build_tsne_directed_probabilities_float(
      indices, values, perplexity, threads);
  }
  const int capacity = n_components == 2 ? 1 :
    static_cast<int>(std::min<std::size_t>(1000000u,
      graph.col.size()));
  TsneTeamSetup* setup = nullptr;
  if (!Rf_isNull(cuda_team)) {
    if (TYPEOF(cuda_team) != EXTPTRSXP ||
        R_ExternalPtrTag(cuda_team) != Rf_install("fastEmbedR_tsne_setup") ||
        !R_ExternalPtrAddr(cuda_team) || !supplied_float || n_components != 2)
      Rcpp::stop("Invalid resident CUDA t-SNE setup.");
    setup = static_cast<TsneTeamSetup*>(R_ExternalPtrAddr(cuda_team));
  }
  void* raw = fastembedr_massive_tsne_multigpu_create(
    n, n_components, capacity, devices.begin(), devices.size(), setup);
  if (raw == nullptr) resident_tsne_cuda_check(1);
  std::unique_ptr<void, decltype(&fastembedr_massive_tsne_multigpu_destroy)>
    context(raw, fastembedr_massive_tsne_multigpu_destroy);
  const auto context_end = std::chrono::steady_clock::now();
  auto shard_upload_end = context_end;
  bool gather_active = false;
  std::uint64_t grid_bytes = 0, deposit_bytes = 0;
  NumericVector incoming_edges(devices.size());
  NumericMatrix assists(devices.size(), 5);
  int scan_threads = NA_INTEGER;
  bool uniform = n_components == 2 && perplexity == k;
  std::vector<float> layout;
  if (n_components == 2) {
    const bool float_input = is_float32_s4(distances);
    IntegerMatrix payload;
    NumericMatrix matrix;
    const void* distance_data = nullptr;
    if (float_input) {
      payload = float32_data_slot(distances);
      distance_data = payload.begin();
    } else {
      matrix = NumericMatrix(distances);
      distance_data = matrix.begin();
    }
    const int* index_data = indices.begin();
    int offset;
    if (uniform) {
      const auto scan = tsne_scan_neighbors(index_data, distance_data,
        n, k, float_input, threads, scan_threads);
      if (!scan.valid())
        Rcpp::stop("Invalid multi-GPU t-SNE neighbor or distance.");
      offset = scan.offset();
      // Self edges change the row denominator. Use the regular solver.
      uniform = scan.self_free();
    } else {
      offset = resolve_index_offset(indices);
    }
    corrections = resident_tsne_corrections(neighbor_corrections, n, k,
      index_data, distance_data, offset, uniform);
    std::vector<std::future<std::string>> uploads;
    uploads.reserve(devices.size());
    for (int rank = 0; rank < devices.size(); ++rank) {
      uploads.emplace_back(std::async(std::launch::async,
        [&, rank]() -> std::string {
          const int status = fastembedr_massive_tsne_multigpu_knn_upload(
            context.get(), rank, k, offset, index_data,
            distance_data, float_input ? 4 : 8,
            static_cast<float>(perplexity), uniform, corrections);
          if (status == 0) return {};
          const char* error = fastembedr_cuda_embedding_last_error();
          return error != nullptr && error[0] != '\0' ?
            std::string(error) : "CUDA KNN shard upload failed";
        }));
    }
    // Pack the independent starting layout while the GPUs load graph
    // shards. Both input matrices stay rooted until all futures complete.
    layout = copy_distances_float_sexp<true>(y_init, threads);
    std::string upload_error;
    for (auto& upload : uploads) {
      try {
        const std::string error = upload.get();
        if (upload_error.empty()) upload_error = error;
      } catch (const std::exception& error) {
        if (upload_error.empty()) upload_error = error.what();
      }
    }
    if (!upload_error.empty()) {
      Rcpp::stop("Resident CUDA KNN upload failed: %s",
                 upload_error.c_str());
    }
    shard_upload_end = std::chrono::steady_clock::now();
    resident_tsne_cuda_check(
      fastembedr_massive_tsne_multigpu_knn_ready(
        context.get(), supplied_float &&
          (devices.size() == 2 || devices.size() == 4 ||
           devices.size() == 8) &&
          is_float32_s4(distances) && uniform && k == 30 &&
          early_iter + normal_iter >= 64,
        &gather_active, incoming_edges.begin(), &grid_bytes,
        assists.begin(), &deposit_bytes));
  }
  const auto affinity_end = std::chrono::steady_clock::now();
  if (n_components == 3)
    layout = copy_distances_float_sexp<true>(y_init, threads);
  const int transfer_rows = n_components == 2 ? n : 1000000;
  for (int first = 0; first < n;) {
    const int last = resident_tsne_block_end(first, transfer_rows, n);
    resident_tsne_cuda_check(
      fastembedr_massive_tsne_multigpu_upload(context.get(), 0,
        first, last - first, layout.data() +
          static_cast<std::size_t>(first) * n_components));
    first = last;
  }
  const auto layout_upload_end = std::chrono::steady_clock::now();
  double fft_seconds = 0.0;
  double begin_seconds = 0.0;
  double attract_seconds = 0.0;
  double finish_seconds = 0.0;
  const int total = early_iter + normal_iter;
  const int block_rows = (n - 1) / devices.size() + 1;
  NumericVector attraction_edges(devices.size());
  std::vector<unsigned long long> rank_edges(devices.size());
  for (int rank = 0; rank < devices.size(); ++rank) {
    const int first = rank * block_rows;
    const int last = resident_tsne_block_end(first, block_rows, n);
    rank_edges[rank] = n_components == 2 ?
      static_cast<unsigned long long>(last - first) * k :
      graph.row_ptr[last] - graph.row_ptr[first];
    attraction_edges[rank] = rank_edges[rank];
  }
  const int cache_state = n_components == 3 && total > 1 ?
    fastembedr_massive_tsne_multigpu_cache_begin(
      context.get(), rank_edges.data()) : 0;
  if (cache_state < 0) resident_tsne_cuda_check(1);
  const bool cached = cache_state == 1;
  for (int iter = 0; iter < total; ++iter) {
    const auto begin_start = std::chrono::steady_clock::now();
    const bool early = iter < early_iter;
    const float phase_exag = static_cast<float>(
      early ? early_exag : exag);
    const float phase_lr = static_cast<float>(
      learning_rate_auto ? n / phase_exag : learning_rate);
    const float momentum = static_cast<float>(
      early ? initial_momentum : final_momentum);
    resident_tsne_cuda_check(
      fastembedr_massive_tsne_multigpu_begin(context.get()));
    const auto attract_start = std::chrono::steady_clock::now();
    begin_seconds += std::chrono::duration<double>(
      attract_start - begin_start).count();
    if (n_components == 2) {
      for (int rank = 0; rank < devices.size(); ++rank) {
        resident_tsne_cuda_check(
          fastembedr_massive_tsne_multigpu_knn_attract(
            context.get(), rank, phase_exag));
      }
    } else if (cached && iter > 0) {
      for (int rank = 0; rank < devices.size(); ++rank) {
        resident_tsne_cuda_check(
          fastembedr_massive_tsne_multigpu_cache_replay(
            context.get(), rank, phase_exag));
      }
    } else {
      std::vector<std::future<void>> pending;
      for (int rank = 0; rank < devices.size(); ++rank) {
        const int first = rank * block_rows;
        const int last = resident_tsne_block_end(first, block_rows, n);
        pending.emplace_back(std::async(std::launch::async,
          [&, rank, first, last, phase_exag]() {
            resident_tsne_attract(context.get(), graph, rank,
              first, last, capacity, phase_exag);
          }));
      }
      for (auto& task : pending) task.get();
    }
    const auto finish_start = std::chrono::steady_clock::now();
    attract_seconds += std::chrono::duration<double>(
      finish_start - attract_start).count();
    resident_tsne_cuda_check(
      fastembedr_massive_tsne_multigpu_finish(context.get(),
        phase_lr, momentum, static_cast<float>(min_gain),
        static_cast<float>(max_step_norm), iter + 1 < total));
    finish_seconds += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - finish_start).count();
    float fft_ms = 0.0f;
    resident_tsne_cuda_check(
      fastembedr_massive_tsne_multigpu_repulsion_ms(
        context.get(), &fft_ms));
    fft_seconds += fft_ms / 1000.0;
    Rcpp::checkUserInterrupt();
  }
  const auto optimization_end = std::chrono::steady_clock::now();
  NumericVector device_attraction(n_components == 2 ? devices.size() : 0);
  std::vector<double> grid_times(11 + 5 * std::size_t(devices.size()));
  auto device_times = [&](int field) {
    if (!grid_bytes) return NumericVector();
    const auto begin = grid_times.data() + 2 + field * devices.size();
    return NumericVector(begin, begin + devices.size());
  };
  if (n_components == 2) {
    resident_tsne_cuda_check(
      fastembedr_massive_tsne_multigpu_attraction_seconds(
        context.get(), devices.size(), device_attraction.begin(),
        grid_times.data()));
  }
  for (int first = 0; first < n;) {
    const int last = resident_tsne_block_end(first, transfer_rows, n);
    resident_tsne_cuda_check(
      fastembedr_massive_tsne_multigpu_download(context.get(), 0,
        first, last - first, layout.data() +
          static_cast<std::size_t>(first) * n_components));
    first = last;
  }
  const auto layout_download_end = std::chrono::steady_clock::now();
  NumericMatrix output(n, n_components);
  for (int row = 0; row < n; ++row) {
    for (int axis = 0; axis < n_components; ++axis) {
      output(row, axis) = layout[
        static_cast<std::size_t>(row) * n_components + axis];
    }
  }
  const auto finished = std::chrono::steady_clock::now();
  const auto seconds = [](auto first, auto last) {
    return std::chrono::duration<double>(last - first).count();
  };
  const int grid = n_components == 2 ?
    fastembedr_cuda_opentsne_fft_grid_size(n) : (n < 5000 ? 16 : 64);
  auto interpolation_rows = tsne_repulsion_rows(n, devices.size());
  if (grid_bytes) {
    for (int r = 0; r < devices.size(); ++r)
      interpolation_rows[r] = std::min(block_rows, n - r * block_rows);
  }
  List result = List::create(
    Rcpp::Named("Y") = output,
    Rcpp::Named("optimizer") = "cuda_resident_coordinated_nccl",
    Rcpp::Named("fft_grid_size") = grid,
    Rcpp::Named("fft_ownership") = "coordinator_global_fft",
    Rcpp::Named("per_device_repulsion_rows") = interpolation_rows,
    Rcpp::Named("repulsion") = n_components == 3 ?
      "fft_grid_3d" : "fft_grid",
    Rcpp::Named("precision") = "float32",
    Rcpp::Named("probabilities") = uniform ?
      "implicit_uniform_cuda_shards" : n_components == 2 ?
      "symmetric_sparse_knn_cuda_shards" :
      "symmetric_sparse_knn_host_linear",
    Rcpp::Named("affinity_upload_mode") = n_components == 2 ?
      "concurrent_cuda_shards" : "host_sparse_stream",
    Rcpp::Named("n_threads") = threads,
    Rcpp::Named("learning_rate_early") = learning_rate_auto ?
      n / early_exag : learning_rate,
    Rcpp::Named("learning_rate_normal") = learning_rate_auto ?
      n / exag : learning_rate,
    Rcpp::Named("fft_elapsed_sec") = fft_seconds,
    Rcpp::Named("cuda_stage_seconds") = List::create(
      Rcpp::Named("context_create") = seconds(started, context_end),
      Rcpp::Named("peer_contexts") = setup ? setup->peer_seconds : 0.0,
      Rcpp::Named("early_team_seconds") = setup ? setup->seconds : 0.0,
      Rcpp::Named("early_team_wait") = setup ? setup->wait : 0.0,
      Rcpp::Named("knn_shard_upload") =
        seconds(context_end, shard_upload_end),
      Rcpp::Named("knn_shard_ready") =
        seconds(shard_upload_end, affinity_end),
      Rcpp::Named("layout_upload") =
        seconds(affinity_end, layout_upload_end),
      Rcpp::Named("iteration_begin") = begin_seconds,
      Rcpp::Named("iteration_attract") = attract_seconds,
      Rcpp::Named("per_device_attraction") = device_attraction,
      Rcpp::Named("iteration_finish") = finish_seconds,
      Rcpp::Named("layout_download") =
        seconds(optimization_end, layout_download_end),
      Rcpp::Named("output_convert") =
        seconds(layout_download_end, finished)),
    Rcpp::Named("affinity_scan_threads") = scan_threads,
    Rcpp::Named("affinity_elapsed_sec") = seconds(started, affinity_end),
    Rcpp::Named("optimization_elapsed_sec") =
      seconds(affinity_end, optimization_end),
    Rcpp::Named("native_total_elapsed_sec") = seconds(started, finished),
    Rcpp::Named("graph_cache_mode") = gather_active ?
      "resident_uniform_owned_rows" : uniform ?
      "resident_uniform_ids" : n_components == 2 ?
      "resident_knn_shards" : cached ?
      "resident_device_shards" : "staged_batches",
    Rcpp::Named("graph_cache_bytes") = gather_active ?
      static_cast<double>(n) * k * 8.0 +
        (static_cast<double>(block_rows) + 1) * devices.size() * 8.0 :
      n_components == 2 ?
      static_cast<double>(n) * k *
        (uniform ? 4.0 : is_float32_s4(distances) ? 12.0 : 16.0) : cached ?
      static_cast<double>(graph.col.size()) * 12.0 : 0.0,
    Rcpp::Named("gpu_devices") = devices,
    Rcpp::Named("per_device_attraction_edges") = attraction_edges);
  result["repair_upload_rows"] = corrections.count;
  result["initial_layout_upload"] = n_components == 2 ?
    "root_broadcast" : "host_batches";
  if (setup && setup->pca.input > 0) {
    const auto& rows = setup->pca.device_rows;
    result["pca_distribution"] = rows.empty() ?
      "single_device" : "cuda_row_sharded_rsvd";
    if (!rows.empty()) result["pca_device_rows"] = Rcpp::wrap(rows);
    result["pca_stage_seconds"] = List::create(
      Rcpp::Named("input") = setup->pca.input,
      Rcpp::Named("preprocess") = setup->pca.preprocess,
      Rcpp::Named("workspace") = setup->pca.workspace,
      Rcpp::Named("solve") = setup->pca.solve);
  }
  record_resident_cuda_uuids(result, devices);
  if (gather_active) {
    result["attraction_storage"] = "ordered_gather_shards";
    const bool packed = grid_bytes &&
      (deposit_bytes || devices.size() == 4 || devices.size() == 8);
    const auto offset = 8 + 5 * devices.size();
    const int delta = int(grid_times[offset]);
    const int raw = int(grid_times[offset + 1]);
    result["layout_transport"] = List::create(
      Rcpp::Named("delta_steps") = delta,
      Rcpp::Named("raw_steps") = raw,
      Rcpp::Named("sent_bytes_per_device") = grid_times[offset + 2],
      Rcpp::Named("dense_bytes_per_device") =
        8.0 * block_rows * (double(delta) + raw));
    result["layout_exchange"] = packed ?
      "owner_permuted_xy" : "canonical_xy";
    result["layout_canonical_rows"] = grid_times[6 + 5 * devices.size()] > 0 ?
      "owners_local_fft_on_demand" : packed ?
      "fft_owner_full_peers_local" : "all_devices";
    result["order_setup"] = List::create(
      Rcpp::Named("method") = "owner_two_hop_vote",
      Rcpp::Named("vote_rounds") = tsne_vote_rounds,
      Rcpp::Named("allgathers") = tsne_vote_rounds + 2,
      Rcpp::Named("allgather_input_bytes_per_device") =
        4.0 * (tsne_vote_rounds + 2) * block_rows,
      Rcpp::Named("vote_input_bytes_per_device") =
        4.0 * tsne_vote_rounds * block_rows,
      Rcpp::Named("extra_vote_workspace_bytes") = 0.0);
    result["schedule_bytes_per_device"] = 12.0 * devices.size() * block_rows;
    if (assists(0, 0) > 0) {
      NumericVector rows = assists(Rcpp::_, 0);
      NumericVector edges = assists(Rcpp::_, 1);
      NumericVector workspace = assists(Rcpp::_, 2);
      for (int r = 0; r < devices.size(); ++r) {
        attraction_edges[r] += rows[r] * k;
        incoming_edges[r] += edges[r];
      }
      attraction_edges[0] -= double(block_rows) * k;
      incoming_edges[0] = edges[0];
      result["fft_owner_attraction_rows"] = rows;
      result["attraction_helper_bytes"] = workspace;
      result["gradient_return_bytes_per_iteration"] =
        8.0 * (block_rows - rows[0]);
      result["gradient_return_stream"] = deposit_bytes ?
        "peer_grid" : "owner";
    }
    result["owner_row_sort_workspace"] = NumericVector(assists(Rcpp::_, 3));
    result["helper_row_sort_workspace"] = NumericVector(assists(Rcpp::_, 4));
    result["per_device_incoming_edges"] = incoming_edges;
    result["repulsion_distribution"] = "owner_interpolation";
    result["grid_broadcast_bytes_per_iteration"] =
      static_cast<double>(grid_bytes);
    List stages = result["cuda_stage_seconds"];
    if (assists(0, 0) > 0) {
      stages["gradient_return_span"] = grid_times[2 + 5 * devices.size()];
      stages["grid_wait_for_returns"] = grid_times[3 + 5 * devices.size()];
    }
    if (deposit_bytes) {
      result["per_device_deposition_rows"] = interpolation_rows;
      result["grid_reduce_input_bytes_per_device"] = double(deposit_bytes);
      result["grid_lookahead_steps"] = int(grid_times[5 + 5 * devices.size()]);
      result["mapped_normalization_steps"] =
        int(grid_times[6 + 5 * devices.size()]);
      result["grid_async_reduction_steps"] =
        int(grid_times[7 + 5 * devices.size()]);
      stages["distributed_deposition"] = grid_times[4 + 5 * devices.size()];
      stages["lookahead_bounds"] = device_times(3);
      stages["lookahead_bins"] = device_times(4);
    }
    stages["grid_pack"] = grid_times[0];
    stages["grid_broadcast"] = grid_times[1];
    stages["layout_allgather"] = device_times(1);
    stages["grid_join_wait"] = device_times(2);
    stages["owner_interpolation_update"] = device_times(0);
    result["cuda_stage_seconds"] = stages;
  }
  return result;
#else
  Rcpp::stop("Resident multi-GPU t-SNE requires CUDA and NCCL.");
#endif
}

// Exact post-fit KL diagnostic. This is intentionally separate from the
// production optimizer timing because evaluating the dense low-dimensional
// normalization is O(n^2).
// [[Rcpp::export]]
double opentsne_kl_diagnostic_cpp(IntegerMatrix indices,
                                  SEXP distances,
                                  SEXP layout,
                                  double perplexity,
                                  int n_threads) {
  const std::pair<int, int> knn_dims = distance_sexp_dims(distances);
  const std::pair<int, int> layout_dims = distance_sexp_dims(layout);
  if (indices.nrow() != knn_dims.first || indices.ncol() != knn_dims.second) {
    Rcpp::stop("KNN `indices` and `distances` must have the same dimensions.");
  }
  if (layout_dims.first != indices.nrow() || layout_dims.second < 1 ||
      layout_dims.second > 3) {
    Rcpp::stop("`layout` must have one row per KNN row and one to three columns.");
  }
  if (!std::isfinite(perplexity) || perplexity <= 0.0 ||
      perplexity > static_cast<double>(indices.ncol())) {
    Rcpp::stop("`perplexity` must be positive and no larger than the KNN width.");
  }
  const int threads = resolve_threads(n_threads, indices.nrow());
  ParallelExecutor parallel_executor(threads);
  ParallelExecutorScope parallel_scope(&parallel_executor);
  std::vector<float> distance_values = copy_distances_float_sexp(distances, threads);
  SparseProbabilitiesF probabilities = build_tsne_probabilities_float(
    indices,
    distance_values,
    perplexity,
    threads
  );
  std::vector<float> y = copy_distances_float_sexp(layout, threads);
  return evaluate_kl_f(
    probabilities,
    y,
    indices.nrow(),
    layout_dims.second,
    threads
  );
}

// Lower-level validation surface for the native float32 t-SNE force kernels.
// This is intentionally internal: it exposes implementation components for
// regression tests and release validation, not a second embedding API.
// [[Rcpp::export]]
List opentsne_force_diagnostic_cpp(IntegerMatrix indices,
                                   SEXP distances,
                                   SEXP layout,
                                   double perplexity,
                                   double exaggeration,
                                   int grid_size,
                                   int n_threads) {
  const std::pair<int, int> knn_dims = distance_sexp_dims(distances);
  const std::pair<int, int> layout_dims = distance_sexp_dims(layout);
  if (indices.nrow() != knn_dims.first || indices.ncol() != knn_dims.second) {
    Rcpp::stop("KNN `indices` and `distances` must have the same dimensions.");
  }
  if (layout_dims.first != indices.nrow() || layout_dims.second != 2) {
    Rcpp::stop("`layout` must have one row per KNN row and exactly two columns.");
  }
  if (!std::isfinite(perplexity) || perplexity <= 0.0 ||
      perplexity > static_cast<double>(indices.ncol())) {
    Rcpp::stop("`perplexity` must be positive and no larger than the KNN width.");
  }
  if (!std::isfinite(exaggeration) || exaggeration <= 0.0) {
    Rcpp::stop("`exaggeration` must be positive and finite.");
  }
  if (grid_size < 32 || grid_size > 512 ||
      (grid_size & (grid_size - 1)) != 0) {
    Rcpp::stop("`grid_size` must be a power of two between 32 and 512.");
  }

  const int n = indices.nrow();
  const int dims = 2;
  const int threads = resolve_threads(n_threads, n);
  ParallelExecutor parallel_executor(threads);
  ParallelExecutorScope parallel_scope(&parallel_executor);
  std::vector<float> distance_values = copy_distances_float_sexp(distances, threads);
  SparseProbabilitiesF probabilities = build_tsne_probabilities_float(
    indices, distance_values, perplexity, threads
  );
  std::vector<float> y = copy_distances_float_sexp(layout, threads);
  if (!std::all_of(y.begin(), y.end(), [](const float value) {
        return std::isfinite(value);
      })) {
    Rcpp::stop("`layout` must contain only finite coordinates.");
  }

  std::vector<float> attractive(y.size(), 0.0f);
  add_sparse_attractive_gradient_f(
    probabilities, y, n, dims, static_cast<float>(exaggeration), threads,
    attractive
  );

  std::vector<float> exact_total(y.size(), 0.0f);
  compute_gradient_pair_symmetric_f(
    probabilities, y, n, dims, static_cast<float>(exaggeration), threads,
    exact_total
  );
  std::vector<float> exact_repulsive(y.size(), 0.0f);
  for (std::size_t i = 0; i < y.size(); ++i) {
    exact_repulsive[i] = exact_total[i] - attractive[i];
  }

  FftGridWorkspaceT<float> fft_workspace;
  std::vector<float> fft_total(y.size(), 0.0f);
  compute_gradient_fft_grid_f(
    &probabilities, y, n, dims, static_cast<float>(exaggeration), threads,
    &fft_workspace, fft_total, grid_size
  );
  std::vector<float> fft_repulsive(y.size(), 0.0f);
  for (std::size_t i = 0; i < y.size(); ++i) {
    fft_repulsive[i] = fft_total[i] - attractive[i];
  }

  auto as_matrix = [&](const std::vector<float>& values, const float scale) {
    NumericMatrix out(n, dims);
    for (int row = 0; row < n; ++row) {
      for (int column = 0; column < dims; ++column) {
        out(row, column) = static_cast<double>(
          values[static_cast<std::size_t>(row) * dims + column] * scale
        );
      }
    }
    return out;
  };
  auto l2_norm = [](const std::vector<float>& values) {
    double sum = 0.0;
    for (const float value : values) {
      sum += static_cast<double>(value) * static_cast<double>(value);
    }
    return std::sqrt(sum);
  };

  NumericVector row_ptr(probabilities.row_ptr.begin(),
                        probabilities.row_ptr.end());
  IntegerVector col(probabilities.col.size());
  NumericVector weight(probabilities.val.size());
  for (std::size_t i = 0; i < probabilities.col.size(); ++i) {
    col[static_cast<R_xlen_t>(i)] = probabilities.col[i] + 1;
    weight[static_cast<R_xlen_t>(i)] = static_cast<double>(probabilities.val[i]);
  }

  return List::create(
    Rcpp::Named("attractive_force") = as_matrix(attractive, 1.0f),
    Rcpp::Named("repulsive_force_exact") = as_matrix(exact_repulsive, 1.0f),
    Rcpp::Named("optimizer_gradient_exact") = as_matrix(exact_total, 1.0f),
    Rcpp::Named("objective_gradient_exact") = as_matrix(exact_total, 4.0f),
    Rcpp::Named("repulsive_force_fft") = as_matrix(fft_repulsive, 1.0f),
    Rcpp::Named("optimizer_gradient_fft") = as_matrix(fft_total, 1.0f),
    Rcpp::Named("objective_gradient_fft") = as_matrix(fft_total, 4.0f),
    Rcpp::Named("sum_q") = static_cast<double>(compute_sum_q_f(y, n, dims, threads)),
    Rcpp::Named("kl") = evaluate_kl_f(probabilities, y, n, dims, threads),
    Rcpp::Named("attractive_norm") = l2_norm(attractive),
    Rcpp::Named("repulsive_exact_norm") = l2_norm(exact_repulsive),
    Rcpp::Named("repulsive_fft_norm") = l2_norm(fft_repulsive),
    Rcpp::Named("affinity_row_ptr0") = row_ptr,
    Rcpp::Named("affinity_col1") = col,
    Rcpp::Named("affinity_weight") = weight,
    Rcpp::Named("grid_size") = grid_size,
    Rcpp::Named("perplexity") = perplexity,
    Rcpp::Named("exaggeration") = exaggeration,
    Rcpp::Named("precision") = "float32",
    Rcpp::Named("objective_gradient_scale") = 4.0
  );
}

// [[Rcpp::export]]
List tsne_fft_3d_force_diagnostic_cpp(IntegerMatrix indices,
                                      SEXP distances, SEXP layout,
                                      double perplexity,
                                      double exaggeration,
                                      int grid_size, int n_threads) {
  const auto knn_dims = distance_sexp_dims(distances);
  const auto layout_dims = distance_sexp_dims(layout);
  if (indices.nrow() != knn_dims.first ||
      indices.ncol() != knn_dims.second ||
      layout_dims.first != indices.nrow() || layout_dims.second != 3) {
    Rcpp::stop("Three-dimensional layout and KNN dimensions must match.");
  }
  if (!std::isfinite(perplexity) || perplexity <= 0.0 ||
      perplexity > indices.ncol() ||
      !std::isfinite(exaggeration) || exaggeration <= 0.0 ||
      (grid_size != 16 && grid_size != 32 && grid_size != 64 &&
       grid_size != 128)) {
    Rcpp::stop("Invalid t-SNE force diagnostic parameters.");
  }
  const int n = indices.nrow();
  const int threads = resolve_threads(n_threads, n);
  ParallelExecutor executor(threads);
  ParallelExecutorScope scope(&executor);
  const auto distance_values = copy_distances_float_sexp(distances, threads);
  const auto p = build_tsne_probabilities_float(
    indices, distance_values, perplexity, threads
  );
  const auto y = copy_distances_float_sexp(layout, threads);
  if (!std::all_of(y.begin(), y.end(), [](float value) {
        return std::isfinite(value);
      })) {
    Rcpp::stop("`layout` must contain only finite coordinates.");
  }
  std::vector<float> attractive(y.size(), 0.0f);
  std::vector<float> exact(y.size(), 0.0f);
  std::vector<float> fft(y.size(), 0.0f);
  add_sparse_attractive_gradient_f(
    p, y, n, 3, static_cast<float>(exaggeration), threads, attractive
  );
  compute_gradient_pair_symmetric_f(
    p, y, n, 3, static_cast<float>(exaggeration), threads, exact
  );
  TsneFft3dWorkspace workspace;
  compute_gradient_fft_3d_f(
    &p, y, n, static_cast<float>(exaggeration), threads,
    workspace, fft, grid_size
  );
  auto force_matrix = [&](const std::vector<float>& values) {
    NumericMatrix result(n, 3);
    for (int i = 0; i < n; ++i) {
      for (int d = 0; d < 3; ++d) {
        const std::size_t index = static_cast<std::size_t>(i) * 3 + d;
        result(i, d) = values[index] - attractive[index];
      }
    }
    return result;
  };
  return List::create(
    Rcpp::Named("repulsive_exact") = force_matrix(exact),
    Rcpp::Named("repulsive_fft") = force_matrix(fft),
    Rcpp::Named("sum_q_exact") = compute_sum_q_f(y, n, 3, threads),
    Rcpp::Named("sum_q_fft") = workspace.sum_q,
    Rcpp::Named("grid_size") = grid_size
  );
}

// [[Rcpp::export]]
List tsne_auto_parameters_cpp(const int n,
                              const int k,
                              const double perplexity,
                              const bool perplexity_missing,
                              const std::string backend,
                              const std::string negative_gradient_method) {
  if (n < 2) Rcpp::stop("`n` must be at least 2.");
  if (k < 1) Rcpp::stop("`k` must be positive.");

  const int max_perplexity_n = std::max(1, (n - 1) / 3);
  const int max_perplexity_k = std::max(1, k);
  double resolved_perplexity = perplexity_missing || !std::isfinite(perplexity) || perplexity <= 0.0 ?
    static_cast<double>(std::min(30, std::min(max_perplexity_n, max_perplexity_k))) :
    perplexity;
  const int max_resolved_perplexity = perplexity_missing ?
    std::min(max_perplexity_n, max_perplexity_k) :
    max_perplexity_n;
  resolved_perplexity = std::max(
    1.0,
    std::min(resolved_perplexity, static_cast<double>(max_resolved_perplexity))
  );

  const double early_exaggeration = 12.0;
  const int needed_k = std::max(
    1,
    std::min(n - 1, static_cast<int>(std::ceil(resolved_perplexity)))
  );
  const bool kld_auto_stop = false;

  return List::create(
    Rcpp::Named("perplexity") = resolved_perplexity,
    Rcpp::Named("n_neighbors") = needed_k,
    Rcpp::Named("early_exaggeration") = early_exaggeration,
    Rcpp::Named("exaggeration") = 1.0,
    Rcpp::Named("learning_rate") = static_cast<double>(n) / early_exaggeration,
    Rcpp::Named("early_exaggeration_iter") = 250,
    Rcpp::Named("n_iter") = 500,
    Rcpp::Named("auto_kld_stop") = kld_auto_stop,
    Rcpp::Named("auto_iter_end") = 5000.0,
    Rcpp::Named("auto_iter_buffer_ee") = 15L,
    Rcpp::Named("auto_iter_buffer_run") = 15L,
    Rcpp::Named("auto_iter_pollrate_ee") = 3L,
    Rcpp::Named("auto_iter_pollrate_run") = 5L,
    Rcpp::Named("auto_iter_ee_switch_buffer") = 2L,
    Rcpp::Named("rule") = kld_auto_stop ?
      "opt_sne_kld_sensor" :
      "opt_sne_learning_rate_fixed_iterations_no_expensive_kld_polling"
  );
}

// [[Rcpp::export]]
List knn_tsne_opentsne_float_cpp(IntegerMatrix indices,
                                 SEXP distances,
                                 NumericMatrix y_init,
                                 bool init,
                                 int n_components,
                                 double perplexity,
                                 double theta,
                                 int early_exaggeration_iter,
                                 int n_iter,
                                 double early_exaggeration,
                                 double exaggeration,
                                 double learning_rate,
                                 bool learning_rate_auto,
                                 double initial_momentum,
                                 double final_momentum,
                                 double min_gain,
                                 double max_step_norm,
                                 std::string negative_gradient_method,
                                 int n_threads,
                                 int seed,
                                 bool verbose,
                                 bool record_costs,
                                 bool auto_config,
                                 double auto_iter_end) {
  const std::pair<int, int> dims_in = distance_sexp_dims(distances);
  if (indices.nrow() != dims_in.first || indices.ncol() != dims_in.second) {
    Rcpp::stop("KNN `indices` and `distances` must have the same dimensions.");
  }
  const int n = indices.nrow();
  const int k = indices.ncol();
  if (n < 2 || k < 1) Rcpp::stop("KNN input must have at least two rows and one neighbor column.");
  if (n - 1 < 3.0 * perplexity) Rcpp::stop("perplexity is too large for the number of samples.");
  if (n_components < 2 || n_components > 3) Rcpp::stop("`n_components` must be 2 or 3 for t-SNE.");
  if (early_exaggeration_iter < 0 || n_iter < 0) Rcpp::stop("iteration counts must be non-negative.");
  if (early_exaggeration_iter + n_iter < 1) Rcpp::stop("at least one optimization iteration is required.");
  if (learning_rate <= 0.0 && !learning_rate_auto) Rcpp::stop("`learning_rate` must be positive or automatic.");
  if (early_exaggeration <= 0.0 || exaggeration <= 0.0) Rcpp::stop("exaggeration values must be positive.");
  if (initial_momentum < 0.0 || final_momentum < 0.0) Rcpp::stop("momentum values must be non-negative.");
  if (min_gain <= 0.0) Rcpp::stop("`min_gain` must be positive.");
  if (theta < 0.0 || theta > 1.0) Rcpp::stop("`theta` must lie in [0, 1].");

  const int threads = resolve_threads(n_threads, n);
  const int requested_threads = n_threads;
  ParallelExecutor parallel_executor(threads);
  ParallelExecutorScope parallel_scope(&parallel_executor);
  if (verbose) {
    Rcpp::Rcout << "fastEmbedR float32 t-SNE from KNN: n=" << n
                << ", k=" << k
                << ", perplexity=" << perplexity
                << ", threads=" << threads << "\n";
  }

  const auto native_start = std::chrono::steady_clock::now();
  SparseProbabilitiesF p = build_tsne_probabilities_borrowed(
    indices, distances, perplexity, threads);
  const auto affinity_end = std::chrono::steady_clock::now();

  const std::string repulsion_mode = tsne_repulsion_mode(
    n_components, negative_gradient_method
  );
  if (repulsion_mode == "fft_grid_3d" && n_components != 3) {
    Rcpp::stop("Three-dimensional FFT repulsion requires three coordinates.");
  }
  if (repulsion_mode == "fft_grid" && n_components != 2) {
    Rcpp::stop("FFT repulsion requires two coordinates.");
  }
  std::string optimizer_name = repulsion_mode == "fft_grid_3d" ?
    "tsne_fft_grid_3d_sparse_knn_float32" :
    "opentsne_fitsne_fft_grid_sparse_knn_float32";

  std::vector<float> y(static_cast<std::size_t>(n) * n_components);
  if (init) {
    if (y_init.nrow() != n || y_init.ncol() != n_components) {
      Rcpp::stop("`Y_init` has the wrong shape.");
    }
    for (int i = 0; i < n; ++i) {
      for (int d = 0; d < n_components; ++d) {
        y[static_cast<std::size_t>(i) * n_components + d] =
          static_cast<float>(y_init(i, d));
      }
    }
  } else {
    const unsigned int resolved_seed = seed == NA_INTEGER ?
      5489u :
      static_cast<unsigned int>(seed);
    std::mt19937 rng(resolved_seed);
    std::normal_distribution<float> normal(0.0f, 1.0e-4f);
    for (float& value : y) value = normal(rng);
  }
  zero_mean_f(y, n, n_components);

  std::vector<float> grad(y.size(), 0.0f);
  std::vector<float> update(y.size(), 0.0f);
  std::vector<float> gains(y.size(), 1.0f);
  FftGridWorkspaceT<float> fft_workspace;
  TsneFft3dWorkspace fft_3d_workspace;
  const int requested_total_iter = early_exaggeration_iter + n_iter;
  const bool profile_3d = repulsion_mode == "fft_grid_3d" &&
    std::getenv("FASTEMBEDR_TSNE_3D_PROFILE") != nullptr;
  const bool auto_kld_stop = auto_config && n <= 5000;
  const bool should_record_costs = record_costs || verbose;
  NumericVector iter_costs(should_record_costs ?
    static_cast<int>(std::ceil(static_cast<double>(requested_total_iter) / 50.0)) :
    0);
  IntegerVector itercost_iterations(should_record_costs ? iter_costs.size() : 0);
  int cost_index = 0;
  double auto_prev_error = std::numeric_limits<double>::infinity();
  double auto_prev_rc = std::numeric_limits<double>::infinity();
  bool auto_prev_valid = false;
  int auto_ee_switch_buffer = 2;
  std::string auto_stop_reason = auto_kld_stop ?
    "max_iterations_without_kld_plateau" :
    "disabled";
  if (!std::isfinite(auto_iter_end) || auto_iter_end <= 0.0) auto_iter_end = 5000.0;

  auto run_phase = [&](const int phase_iter,
                       const double phase_exaggeration,
                       const double phase_momentum,
                       const char* phase_name,
                       int& completed_iter) -> int {
    if (phase_iter <= 0) return 0;
    const bool early_phase = std::string(phase_name) == "early_exaggeration";
    const int auto_pollrate = early_phase ? 3 : 5;
    const int auto_buffer = early_phase ? 15 : 15;
    const float phase_lr = static_cast<float>(learning_rate_auto ?
      static_cast<double>(n) / std::max(phase_exaggeration, DBL_MIN) :
      learning_rate);
    const float phase_exag_f = static_cast<float>(phase_exaggeration);
    const float phase_momentum_f = static_cast<float>(phase_momentum);
    const float min_gain_f = static_cast<float>(min_gain);
    const float max_step_norm_f = std::isfinite(max_step_norm) ?
      static_cast<float>(max_step_norm) :
      std::numeric_limits<float>::quiet_NaN();
    if (verbose) {
      Rcpp::Rcout << "t-SNE float32 phase " << phase_name
                  << ": iterations=" << phase_iter
                  << ", exaggeration=" << phase_exaggeration
                  << ", learning_rate=" << phase_lr
                  << ", momentum=" << phase_momentum << "\n";
    }
    int phase_completed = 0;
    for (int iter = 0; iter < phase_iter; ++iter) {
      if (((completed_iter + iter) & 7) == 0) Rcpp::checkUserInterrupt();
      const auto iteration_start = std::chrono::steady_clock::now();
      const double fft_before = fft_3d_workspace.fft_elapsed_sec;
      const double correction_before =
        fft_3d_workspace.correction_elapsed_sec;
      compute_gradient_f(
        p, y, n, n_components, phase_exag_f, threads, repulsion_mode,
        &fft_workspace, &fft_3d_workspace, grad
      );
      const auto gradient_end = std::chrono::steady_clock::now();
      apply_open_tsne_update_f(
        y, update, gains, grad, n, n_components, phase_lr, phase_momentum_f,
        min_gain_f, max_step_norm_f, threads
      );
      zero_mean_f(y, n, n_components);
      if (profile_3d) {
        const auto update_end = std::chrono::steady_clock::now();
        const auto seconds = [](const auto first, const auto last) {
          return std::chrono::duration<double>(last - first).count();
        };
        Rcpp::Rcout << "TSNE3D_PROFILE iter=" << completed_iter + iter + 1
                    << " phase=" << phase_name
                    << " gradient_s=" << seconds(iteration_start,
                                                      gradient_end)
                    << " update_s=" << seconds(gradient_end, update_end)
                    << " fft_s=" << fft_3d_workspace.fft_elapsed_sec -
                                          fft_before
                    << " correction_s=" <<
                      fft_3d_workspace.correction_elapsed_sec -
                        correction_before
                    << " span=" << fft_3d_workspace.profile_span
                    << " cutoff=" << fft_3d_workspace.profile_cutoff
                    << " near=" << fft_3d_workspace.profile_correct_near
                    << " max_bin=" <<
                      fft_3d_workspace.profile_max_bin_occupancy
                    << std::endl;
      }

      const int global_iter = completed_iter + iter + 1;
      const bool need_auto_error = auto_kld_stop && ((iter + 1) % auto_pollrate == 0);
      const bool need_record_error = should_record_costs &&
        ((global_iter % 50 == 0) || global_iter == requested_total_iter);
      if (need_auto_error || need_record_error) {
        const double kl = evaluate_kl_f(p, y, n, n_components, threads);
        if (need_record_error && cost_index < iter_costs.size()) {
          iter_costs[cost_index] = kl;
          itercost_iterations[cost_index] = global_iter;
          ++cost_index;
        }
        if (verbose) Rcpp::Rcout << "Iteration " << global_iter << ": error is " << kl << "\n";
        if (need_auto_error) {
          const double error_diff = auto_prev_error - kl;
          const double error_rc = std::isfinite(auto_prev_error) && auto_prev_error > 0.0 ?
            100.0 * error_diff / auto_prev_error :
            std::numeric_limits<double>::infinity();
          if (auto_prev_valid) {
            if (early_phase) {
              if (error_rc < auto_prev_rc && iter + 1 > auto_buffer) {
                if (auto_ee_switch_buffer < 1) {
                  auto_stop_reason = "early_exaggeration_stopped_at_local_max_kld_relative_change";
                  ++phase_completed;
                  completed_iter += phase_completed;
                  return phase_completed;
                }
                --auto_ee_switch_buffer;
              }
            } else if (iter + 1 > auto_buffer &&
                       std::fabs(error_diff) / static_cast<double>(auto_pollrate) < kl / auto_iter_end) {
              auto_stop_reason = "normal_phase_stopped_at_kld_improvement_threshold";
              ++phase_completed;
              completed_iter += phase_completed;
              return phase_completed;
            }
          }
          auto_prev_error = kl;
          auto_prev_rc = error_rc;
          auto_prev_valid = true;
        }
      }
      ++phase_completed;
    }
    completed_iter += phase_iter;
    return phase_completed;
  };

  int completed_iter = 0;
  const int actual_early_iter = run_phase(
    early_exaggeration_iter, early_exaggeration, initial_momentum,
    "early_exaggeration", completed_iter
  );
  const int actual_normal_iter = run_phase(
    n_iter, exaggeration, final_momentum, "normal", completed_iter
  );

  NumericVector row_costs;
  if (should_record_costs) {
    std::vector<double> costs(static_cast<std::size_t>(n), 0.0);
    evaluate_kl_f(p, y, n, n_components, threads, &costs);
    row_costs = NumericVector(costs.begin(), costs.end());
  } else {
    row_costs = NumericVector(0);
  }

  NumericMatrix layout(n, n_components);
  for (int i = 0; i < n; ++i) {
    for (int d = 0; d < n_components; ++d) {
      layout(i, d) = static_cast<double>(y[static_cast<std::size_t>(i) * n_components + d]);
    }
  }
  const auto native_end = std::chrono::steady_clock::now();
  const double affinity_sec =
    std::chrono::duration<double>(affinity_end - native_start).count();
  const double optimization_sec =
    std::chrono::duration<double>(native_end - affinity_end).count();

  return List::create(
    Rcpp::Named("Y") = layout,
    Rcpp::Named("costs") = row_costs,
    Rcpp::Named("itercosts") = iter_costs,
    Rcpp::Named("itercost_iterations") = itercost_iterations,
    Rcpp::Named("optimizer") = optimizer_name,
    Rcpp::Named("repulsion") = repulsion_mode,
    Rcpp::Named("fft_grid_size") = repulsion_mode == "fft_grid" ?
      tsne_fft_grid_size(n) : repulsion_mode == "fft_grid_3d" ?
      tsne_fft_3d_grid_size(n) : NA_INTEGER,
    Rcpp::Named("fft_elapsed_sec") = repulsion_mode == "fft_grid_3d" ?
      fft_3d_workspace.fft_elapsed_sec : NA_REAL,
    Rcpp::Named("correction_elapsed_sec") =
      repulsion_mode == "fft_grid_3d" ?
      fft_3d_workspace.correction_elapsed_sec : NA_REAL,
    Rcpp::Named("theta_requested") = theta,
    Rcpp::Named("n_threads") = threads,
    Rcpp::Named("n_threads_requested") = requested_threads,
    Rcpp::Named("affinity_elapsed_sec") = affinity_sec,
    Rcpp::Named("optimization_elapsed_sec") = optimization_sec,
    Rcpp::Named("native_total_elapsed_sec") = affinity_sec + optimization_sec,
    Rcpp::Named("precision") = "float32",
    Rcpp::Named("learning_rate") = learning_rate_auto ? NA_REAL : learning_rate,
    Rcpp::Named("learning_rate_early") = learning_rate_auto ?
      static_cast<double>(n) / std::max(early_exaggeration, DBL_MIN) :
      learning_rate,
    Rcpp::Named("learning_rate_normal") = learning_rate_auto ?
      static_cast<double>(n) / std::max(exaggeration, DBL_MIN) :
      learning_rate,
    Rcpp::Named("auto_config") = auto_config,
    Rcpp::Named("auto_kld_stop") = auto_kld_stop,
    Rcpp::Named("auto_stop_reason") = auto_stop_reason,
    Rcpp::Named("early_exaggeration_iter_actual") = actual_early_iter,
    Rcpp::Named("n_iter_actual") = actual_normal_iter,
    Rcpp::Named("max_iter_actual") = completed_iter,
    Rcpp::Named("auto_iter_end") = auto_iter_end
  );
}

namespace {

void massive_tsne_read_state(const std::string& path,
    std::vector<float>& y, std::vector<float>& update,
    std::vector<float>& gains) {
  const auto bytes = y.size() * sizeof(float);
  if (!std::filesystem::exists(path) ||
      std::filesystem::file_size(path) != 3 * bytes) {
    Rcpp::stop("Massive t-SNE checkpoint state has invalid size.");
  }
  std::ifstream input(path, std::ios::binary);
  input.read(reinterpret_cast<char*>(y.data()), bytes);
  input.read(reinterpret_cast<char*>(update.data()), bytes);
  input.read(reinterpret_cast<char*>(gains.data()), bytes);
  const auto finite = [](float value) { return std::isfinite(value); };
  if (!input || !std::all_of(y.begin(), y.end(), finite) ||
      !std::all_of(update.begin(), update.end(), finite) ||
      !std::all_of(gains.begin(), gains.end(),
        [](float value) { return std::isfinite(value) && value > 0; })) {
    Rcpp::stop("Massive t-SNE checkpoint state is invalid.");
  }
}

void massive_tsne_write_state(const std::string& path,
    const std::vector<float>& y, const std::vector<float>& update,
    const std::vector<float>& gains) {
  const auto partial = path + ".part";
  if (std::filesystem::exists(path) ||
      std::filesystem::exists(partial)) {
    Rcpp::stop("Massive t-SNE checkpoint path already exists.");
  }
  std::ofstream output(partial, std::ios::binary);
  for (const auto* values : {&y, &update, &gains}) {
    output.write(reinterpret_cast<const char*>(values->data()),
                 values->size() * sizeof(float));
  }
  output.close();
  if (!output) Rcpp::stop("Massive t-SNE checkpoint write failed.");
  std::error_code error;
  std::filesystem::rename(partial, path, error);
  if (error) Rcpp::stop("Massive t-SNE checkpoint rename failed: " +
                        error.message());
}

template <typename Id>
class ResidentTsneIds {
 public:
  ResidentTsneIds(const std::string& path, std::uint64_t rows, int threads,
      int dims, std::uint64_t stored_width, int remaining,
      const EmbeddingNeighborCorrections& corrections) : rows_(rows) {
    const std::uint16_t order = 1;
    if (*reinterpret_cast<const unsigned char*>(&order) != 1 ||
        rows > std::numeric_limits<Id>::max() ||
        rows > std::numeric_limits<std::size_t>::max() /
          (sizeof(Id) * kTsneCompactDegree)) {
      Rcpp::stop("Invalid resident compact t-SNE index encoding.");
    }
    const auto edges = static_cast<std::size_t>(rows) * kTsneCompactDegree;
    constexpr std::uint64_t block_rows = 262144;
    outgoing_.reset(new Id[edges]);
    {
      std::ifstream input(path, std::ios::binary);
      std::vector<std::uint64_t> decode;
      if (stored_width > sizeof(Id))
        decode.resize(std::min(rows, block_rows) * kTsneCompactDegree);
      for (std::uint64_t first = 0; first < rows;) {
        const auto count = std::min(block_rows, rows - first);
        const auto block_edges = count * kTsneCompactDegree;
        auto* block = outgoing_.get() + first * kTsneCompactDegree;
        void* read_into = decode.empty() ? static_cast<void*>(block) :
          static_cast<void*>(decode.data());
        input.read(static_cast<char*>(read_into), block_edges * stored_width);
        if (!input)
          Rcpp::stop("Resident compact t-SNE read was incomplete.");
        if (!decode.empty()) {
          for (std::uint64_t j = 0; j < block_edges; ++j) {
            const auto id = decode[j];
            if (!id || id > rows)
              Rcpp::stop("Resident compact t-SNE graph has an invalid ID.");
            block[j] = static_cast<Id>(id);
          }
        }
        if constexpr (std::is_same_v<Id, std::uint32_t>)
          corrections.apply_compact_ids(block, first, count);
        first += count;
        Rcpp::checkUserInterrupt();
      }
    }
    std::atomic<bool> invalid{false};
    parallel_for(rows, threads, [&](std::int64_t begin, std::int64_t end,
                                   int) {
      for (auto row = begin; row < end; ++row) {
        auto* ids = outgoing_.get() + row * kTsneCompactDegree;
        auto* last = ids + kTsneCompactDegree;
        std::sort(ids, last);
        if (!*ids || *(last - 1) > rows ||
            std::binary_search(ids, last, static_cast<Id>(row + 1)) ||
            std::adjacent_find(ids, last) != last) {
          invalid.store(true, std::memory_order_relaxed);
          return;
        }
      }
    });
    if (invalid.load(std::memory_order_relaxed)) {
      Rcpp::stop("Resident compact t-SNE graph has invalid or repeated IDs.");
    }

    offsets_.resize(rows + 1);
    for (std::size_t first = 0; first < edges;) {
      const auto end = first + std::min<std::size_t>(
        edges - first, block_rows * kTsneCompactDegree);
      for (; first < end; ++first) ++offsets_[outgoing_[first]];
      Rcpp::checkUserInterrupt();
    }
    std::partial_sum(offsets_.begin(), offsets_.end(), offsets_.begin());
    incoming_.reset(new Id[edges]);
    for (auto row = rows; row > 0; --row) {
      const auto* targets = outgoing_.get() + (row - 1) * kTsneCompactDegree;
      for (int j = 0; j < kTsneCompactDegree; ++j) {
        incoming_[--offsets_[targets[j]]] = static_cast<Id>(row);
      }
      if ((row & (block_rows - 1)) == 0) Rcpp::checkUserInterrupt();
    }
    std::copy(offsets_.begin() + 1, offsets_.end(), offsets_.begin());
    offsets_.back() = edges;
    weight_ = static_cast<float>(0.5 / static_cast<double>(edges));
    lookahead_ = resident_tsne_prefetch_worthwhile(rows, dims, outgoing_.get(),
      incoming_.get(), offsets_.data());
    if constexpr (std::is_same_v<Id, std::uint32_t>) {
      premerged_ = !lookahead_ && resident_tsne_can_premerge(
        rows, dims, stored_width, remaining);
      if (premerged_) {
        parallel_for(rows, threads, [&](std::int64_t begin,
                                        std::int64_t end, int) {
          for (auto i = begin; i < end; ++i)
            tsne_merge_resident_ids(
              outgoing_.get() + i * kTsneCompactDegree,
              incoming_.get() + offsets_[i],
              incoming_.get() + offsets_[i + 1]);
        });
      }
    }
  }

  bool attraction_premerged() const { return premerged_; }
  bool attraction_lookahead() const { return lookahead_; }

  void attract(const std::vector<float>& y, int dims, float exaggeration,
               int threads, std::vector<float>& grad) const {
    if constexpr (std::is_same_v<Id, std::uint32_t>) {
      if (premerged_) {
        const float mass = exaggeration * weight_;
        parallel_for(rows_, threads, [&](std::int64_t begin,
                                         std::int64_t end, int) {
          for (auto i = begin; i < end; ++i) {
            const auto* out = outgoing_.get() + i * kTsneCompactDegree;
            const auto* tail = incoming_.get() + offsets_[i];
            const auto* last = incoming_.get() + offsets_[i + 1];
            tsne_tagged_attraction(y.data(), grad.data(), out, tail, last,
              i, mass);
          }
        });
        return;
      }
    }
    if (lookahead_) {
      if (dims == 2) attract_prefetch<2>(y, exaggeration, threads, grad);
      else attract_prefetch<3>(y, exaggeration, threads, grad);
      return;
    }
    parallel_for(rows_, threads, [&](std::int64_t begin, std::int64_t end,
                                     int) {
      for (auto row = begin; row < end; ++row) {
        const auto from = static_cast<std::size_t>(row) * dims;
        const auto* out = outgoing_.get() + row * kTsneCompactDegree;
        const auto* out_end = out + kTsneCompactDegree;
        auto in = offsets_[row];
        const auto in_end = offsets_[row + 1];
        while (out != out_end || in != in_end) {
          const bool has_out = out != out_end;
          const bool has_in = in != in_end;
          const auto target = !has_in || (has_out && *out < incoming_[in]) ?
            *out : incoming_[in];
          const bool forward = has_out && *out == target;
          const bool reverse = has_in && incoming_[in] == target;
          out += forward;
          in += reverse;
          const auto to = static_cast<std::size_t>(target - 1) * dims;
          float difference[3]{};
          float squared = 0.0f;
          for (int d = 0; d < dims; ++d) {
            difference[d] = y[from + d] - y[to + d];
            squared = tsne_add_product(squared, difference[d], difference[d]);
          }
          const float weight = forward && reverse ? 2 * weight_ : weight_;
          const float factor = exaggeration * weight / (1.0f + squared);
          for (int d = 0; d < dims; ++d) {
            grad[from + d] = tsne_add_product(
              grad[from + d], factor, difference[d]);
          }
        }
      }
    });
  }

 private:
  template <int Dimensions>
  void attract_prefetch(const std::vector<float>& y, float exaggeration,
      int threads, std::vector<float>& grad) const {
    const float weight = exaggeration * weight_;
    const float mutual = exaggeration * (2 * weight_);
    parallel_for(rows_, threads, [&](std::int64_t begin, std::int64_t end,
                                     int) {
      for (auto row = begin; row < end; ++row) {
        const auto* outgoing = outgoing_.get() + row * kTsneCompactDegree;
        const auto* incoming = incoming_.get() + offsets_[row];
        resident_tsne_attraction_row<Dimensions>(y.data(), grad.data(), row,
          outgoing, outgoing + kTsneCompactDegree, incoming,
          incoming_.get() + offsets_[row + 1], weight, mutual);
      }
    });
  }

  std::uint64_t rows_;
  float weight_ = 0.0f;
  bool lookahead_ = false;
  bool premerged_ = false;
  std::unique_ptr<Id[]> outgoing_, incoming_;
  std::vector<std::uint64_t> offsets_;
};

template <typename Row>
List massive_tsne_optimize_impl(const std::string& offsets_path,
    const std::string& indices_path, const std::string& weights_path,
    const std::string& access, const std::string& init_path,
    const std::string& output_path, Row n, int dims,
    int early_iter, int normal_iter, double early_exaggeration,
    double exaggeration, double learning_rate,
    bool learning_rate_auto, double initial_momentum,
    double final_momentum, double min_gain,
    double max_step_norm, int n_threads,
    int start_iter, const std::string& state_path,
    int checkpoint_every,
    SEXP checkpoint_callback,
    SEXP corrections) {
  if (n < 2 || (dims != 2 && dims != 3) ||
      early_iter < 0 || normal_iter < 0 ||
      static_cast<double>(early_iter) + normal_iter > INT_MAX ||
      early_iter + normal_iter < 1 ||
      !std::isfinite(early_exaggeration) ||
      early_exaggeration <= 0.0 ||
      !std::isfinite(exaggeration) || exaggeration <= 0.0 ||
      (!learning_rate_auto &&
        (!std::isfinite(learning_rate) || learning_rate <= 0.0)) ||
      !std::isfinite(initial_momentum) || initial_momentum < 0.0 ||
      !std::isfinite(final_momentum) || final_momentum < 0.0 ||
      !std::isfinite(min_gain) || min_gain <= 0.0 ||
      (std::isfinite(max_step_norm) && max_step_norm <= 0.0) ||
      start_iter < 0 ||
      start_iter > static_cast<double>(early_iter) + normal_iter ||
      checkpoint_every < 0 ||
      (start_iter > 0 && (state_path.empty() ||
        checkpoint_every == 0)) ||
      (start_iter == 0 && !state_path.empty()) ||
      (checkpoint_every > 0 && checkpoint_callback == R_NilValue) ||
      (checkpoint_every == 0 && checkpoint_callback != R_NilValue)) {
    Rcpp::stop("Invalid massive t-SNE optimizer controls.");
  }
  const auto coordinates = static_cast<std::uint64_t>(n) * dims;
  if (coordinates > std::numeric_limits<std::size_t>::max() /
      sizeof(float) / 3 ||
      coordinates > static_cast<std::uint64_t>(
        std::numeric_limits<std::streamsize>::max()) / sizeof(float)) {
    Rcpp::stop("Massive t-SNE layout or checkpoint is too large.");
  }
  const auto elements = static_cast<std::size_t>(coordinates);
  const auto bytes = elements * sizeof(float);
  if (!std::filesystem::exists(init_path) ||
      std::filesystem::file_size(init_path) != bytes ||
      std::filesystem::exists(output_path) ||
      std::filesystem::exists(output_path + ".part")) {
    Rcpp::stop("Massive t-SNE input or output file is invalid.");
  }
  const int threads = resolve_threads(n_threads, n);
  ParallelExecutor parallel_executor(threads);
  ParallelExecutorScope parallel_scope(&parallel_executor);
  const auto graph_started = std::chrono::steady_clock::now();
  using Attraction = std::function<void(const std::vector<float>&, float,
                                         std::vector<float>&)>;
  Attraction resident;
  bool attraction_lookahead = false;
  bool attraction_premerged = false;
  const bool compact = access == "resident_ids";
  const auto resident_id_width = tsne_compact_id_bytes(n);
  if (!compact && corrections != R_NilValue)
    Rcpp::stop("CPU t-SNE corrections require resident compact IDs.");
  const EmbeddingNeighborCorrections corrected(corrections, n,
                                                kTsneCompactDegree);
  const bool cached = access == "cached_uniform_csr";
  if (cached) {
    auto graph = std::make_shared<tsne_cached::Cache>(
      offsets_path, indices_path, weights_path, n, dims,
      early_iter + normal_iter - start_iter);
    attraction_premerged = true;
    resident = [graph, n, threads](const std::vector<float>& y,
                                  float exag, std::vector<float>& grad) {
      parallel_for(n, threads, [&](int first, int last, int) {
        for (int i = first; i < last; ++i)
          graph->row(y.data(), grad.data(), exag, i);
      });
    };
  } else if (compact) {
    const auto width = tsne_compact_file_id_bytes(
      n, std::filesystem::file_size(indices_path));
    if (!corrected.empty() && n > INT_MAX)
      Rcpp::stop("CPU t-SNE corrections require signed 32-bit rows.");
    const auto load = [&](auto id) -> Attraction {
      auto graph = std::make_shared<ResidentTsneIds<decltype(id)>>(
        indices_path, n, threads, dims, width,
        early_iter + normal_iter - start_iter, corrected);
      attraction_lookahead = graph->attraction_lookahead();
      attraction_premerged = graph->attraction_premerged();
      return [graph, dims, threads](const std::vector<float>& y,
                                   float exag, std::vector<float>& grad) {
        graph->attract(y, dims, exag, threads, grad);
      };
    };
    resident = resident_id_width == sizeof(std::uint64_t) ?
      load(std::uint64_t{}) : load(std::uint32_t{});
  }
  const auto graph_prepare_seconds = std::chrono::duration<double>(
    std::chrono::steady_clock::now() - graph_started).count();
  std::vector<float> y(elements);
  std::vector<float> grad(elements, 0.0f);
  std::vector<float> update(elements, 0.0f);
  std::vector<float> gains(elements, 1.0f);
  if (start_iter > 0) {
    massive_tsne_read_state(state_path, y, update, gains);
  } else {
    std::ifstream input(init_path, std::ios::binary);
    input.read(reinterpret_cast<char*>(y.data()),
               static_cast<std::streamsize>(bytes));
    if (!input || !std::all_of(y.begin(), y.end(),
        [](float value) { return std::isfinite(value); })) {
      Rcpp::stop("Massive t-SNE initialization is invalid.");
    }
    zero_mean_f(y, n, dims);
  }
  FftGridWorkspaceT<float> fft_workspace;
  TsneFft3dWorkspaceT<Row> fft_3d_workspace;
  const auto started = std::chrono::steady_clock::now();
  const int total = early_iter + normal_iter;
  int next_percent = 10;
  double repulsion_seconds = 0.0;
  double attraction_seconds = 0.0;
  double update_seconds = 0.0;
  for (int iter = start_iter; iter < total; ++iter) {
    const bool early = iter < early_iter;
    const double phase_exag = early ? early_exaggeration : exaggeration;
    const float phase_lr = static_cast<float>(learning_rate_auto ?
      static_cast<double>(n) / phase_exag : learning_rate);
    const float momentum = static_cast<float>(early ?
      initial_momentum : final_momentum);
    const auto phase_start = std::chrono::steady_clock::now();
    if (dims == 2) {
      compute_gradient_fft_grid_f(nullptr, y, n, dims, 1.0f,
        threads, &fft_workspace, grad, 0);
    } else {
      compute_gradient_fft_3d_f(nullptr, y, n, 1.0f,
        threads, fft_3d_workspace, grad);
    }
    const auto after_repulsion = std::chrono::steady_clock::now();
    if (resident) resident(y, static_cast<float>(phase_exag), grad);
    else massive_csr_attraction(offsets_path, indices_path,
      weights_path, n, access, y, dims,
      static_cast<float>(phase_exag), threads, grad);
    Rcpp::checkUserInterrupt();
    const auto after_attraction = std::chrono::steady_clock::now();
    apply_open_tsne_update_f(y, update, gains, grad, n, dims,
      phase_lr, momentum, static_cast<float>(min_gain),
      static_cast<float>(max_step_norm), threads);
    zero_mean_f(y, n, dims);
    const auto after_update = std::chrono::steady_clock::now();
    repulsion_seconds += std::chrono::duration<double>(
      after_repulsion - phase_start).count();
    attraction_seconds += std::chrono::duration<double>(
      after_attraction - after_repulsion).count();
    update_seconds += std::chrono::duration<double>(
      after_update - after_attraction).count();
    if (checkpoint_every > 0 &&
        ((iter + 1) % checkpoint_every == 0 || iter + 1 == total)) {
      const auto snapshot = output_path + ".iter_" +
        std::to_string(iter + 1) + ".state.f32";
      massive_tsne_write_state(snapshot, y, update, gains);
      Rcpp::Function callback(checkpoint_callback);
      const auto elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
      callback(iter + 1, snapshot, elapsed);
    }
    const int percent = static_cast<int>(
      100.0 * static_cast<double>(iter + 1) / total);
    if (percent >= next_percent) {
      Rcpp::Rcout << "  t-SNE iterations: " << percent << "%\n";
      next_percent = (percent / 10 + 1) * 10;
    }
    if ((iter & 7) == 0) Rcpp::checkUserInterrupt();
  }
  if (!std::all_of(y.begin(), y.end(),
      [](float value) { return std::isfinite(value); })) {
    Rcpp::stop("Massive t-SNE produced non-finite coordinates.");
  }
  std::ofstream output(output_path + ".part", std::ios::binary);
  output.write(reinterpret_cast<const char*>(y.data()),
               static_cast<std::streamsize>(bytes));
  output.close();
  if (!output) Rcpp::stop("Massive t-SNE output write failed.");
  std::filesystem::rename(output_path + ".part", output_path);
  const auto elapsed = std::chrono::duration<double>(
    std::chrono::steady_clock::now() - started).count();
  return List::create(
    Rcpp::Named("backend_used") = cached ?
      "native_cpu_fft_graph_cached" : compact ?
      "native_cpu_fft_resident_compact_knn_ids" : "native_cpu_fft_graph_stream",
    Rcpp::Named("graph_prepare_seconds") = (cached || compact) ?
      graph_prepare_seconds : 0.0,
    Rcpp::Named("neighbor_corrections_applied") = !corrected.empty(),
    Rcpp::Named("resident_attraction_lookahead") = attraction_lookahead,
    Rcpp::Named("resident_attraction_premerged") = attraction_premerged,
    Rcpp::Named("row_index_bits") = static_cast<int>(sizeof(Row) * CHAR_BIT),
    Rcpp::Named("resident_id_index_bits") = compact ?
      static_cast<int>(resident_id_width * CHAR_BIT) : NA_INTEGER,
    Rcpp::Named("repulsion") = dims == 2 ? "fft_grid" : "fft_grid_3d",
    Rcpp::Named("fft_grid_size") = dims == 2 ?
      tsne_fft_grid_size(n) : tsne_fft_3d_grid_size(n),
    Rcpp::Named("iterations") = total,
    Rcpp::Named("resumed_from_iteration") = start_iter,
    Rcpp::Named("n_threads") = threads,
    Rcpp::Named("stage_seconds") = List::create(
      Rcpp::Named("repulsion_fft") = repulsion_seconds,
      Rcpp::Named("attraction_graph") = attraction_seconds,
      Rcpp::Named("coordinate_update") = update_seconds),
    Rcpp::Named("elapsed_seconds") = elapsed
  );
}


}  // namespace

// [[Rcpp::export]]
List massive_tsne_optimize_cpp(std::string offsets_path,
    std::string indices_path, std::string weights_path,
    std::string access, std::string init_path,
    std::string output_path, double n, int dims,
    int early_iter, int normal_iter, double early_exaggeration,
    double exaggeration, double learning_rate,
    bool learning_rate_auto, double initial_momentum,
    double final_momentum, double min_gain,
    double max_step_norm, int n_threads,
    int start_iter = 0, std::string state_path = "",
    int checkpoint_every = 0,
    SEXP checkpoint_callback = R_NilValue,
    SEXP corrections = R_NilValue) {
  if (!std::isfinite(n) || n < 2 || n != std::floor(n) ||
      n >= 0x1p53) {
    Rcpp::stop("Massive t-SNE requires an exact positive row count.");
  }
  const auto run = [&](auto rows) {
    return massive_tsne_optimize_impl(offsets_path, indices_path,
      weights_path, access, init_path, output_path, rows, dims,
      early_iter, normal_iter, early_exaggeration, exaggeration,
      learning_rate, learning_rate_auto, initial_momentum, final_momentum,
      min_gain, max_step_norm, n_threads, start_iter, state_path,
      checkpoint_every, checkpoint_callback, corrections);
  };
  if (n > INT_MAX) {
    return run(static_cast<std::int64_t>(n));
  }
  return run(static_cast<int>(n));
}

// [[Rcpp::export]]
List transform_tsne_cpp(NumericMatrix reference_layout,
                        IntegerMatrix indices,
                        NumericMatrix distances,
                        NumericMatrix y_init,
                        bool init,
                        std::string initialization,
                        double perplexity,
                        int n_iter,
                        int early_exaggeration_iter,
                        double learning_rate,
                        double early_exaggeration,
                        double exaggeration,
                        double initial_momentum,
                        double final_momentum,
                        double max_grad_norm,
                        double max_step_norm,
                        int n_negatives,
                        int exact_repulsion_threshold,
                        int n_threads,
                        int seed,
                        bool verbose) {
  if (indices.nrow() != distances.nrow() || indices.ncol() != distances.ncol()) {
    Rcpp::stop("KNN `indices` and `distances` must have the same dimensions.");
  }
  const int n_query = indices.nrow();
  const int k = indices.ncol();
  const int n_reference = reference_layout.nrow();
  const int dims = reference_layout.ncol();
  if (n_reference < 1 || dims < 1) Rcpp::stop("`reference_layout` must be a non-empty matrix.");
  if (n_query < 1 || k < 1) Rcpp::stop("KNN input must have at least one query row and one neighbor column.");
  if (perplexity <= 0.0) Rcpp::stop("`perplexity` must be positive.");
  if (n_iter < 0 || early_exaggeration_iter < 0) Rcpp::stop("iteration counts must be non-negative.");
  if (n_iter + early_exaggeration_iter < 1) Rcpp::stop("at least one transform iteration is required.");
  if (learning_rate <= 0.0) Rcpp::stop("`learning_rate` must be positive.");
  if (early_exaggeration <= 0.0 || exaggeration <= 0.0) Rcpp::stop("exaggeration values must be positive.");
  if (initial_momentum < 0.0 || final_momentum < 0.0) Rcpp::stop("momentum values must be non-negative.");
  if (n_negatives < 1) Rcpp::stop("`n_negatives` must be positive.");
  if (exact_repulsion_threshold < 1) exact_repulsion_threshold = 1;
  if (max_grad_norm <= 0.0 || !std::isfinite(max_grad_norm)) {
    max_grad_norm = DBL_MAX;
  }
  if (max_step_norm <= 0.0 || !std::isfinite(max_step_norm)) {
    max_step_norm = DBL_MAX;
  }
  if (initialization != "median" && initialization != "weighted" && initialization != "random") {
    Rcpp::stop("`initialization` must be 'median', 'weighted', or 'random'.");
  }
  if (perplexity > static_cast<double>(k)) {
    Rcpp::warning("Transform perplexity exceeds the supplied KNN width.");
  }

  const int offset = resolve_reference_index_offset(indices, n_reference);
  for (int i = 0; i < n_query; ++i) {
    for (int j = 0; j < k; ++j) {
      const int ref = indices(i, j) - offset;
      if (ref < 0 || ref >= n_reference) Rcpp::stop("KNN indices are out of range for `reference_layout`.");
      const double d = distances(i, j);
      if (!std::isfinite(d) || d < 0.0) {
        Rcpp::stop("KNN distances must be finite and non-negative.");
      }
    }
  }

  const int requested_threads = n_threads;
  const int threads = resolve_threads(n_threads, n_query);
  ParallelExecutor parallel_executor(threads);
  ParallelExecutorScope parallel_scope(&parallel_executor);
  if (n_negatives > n_reference) n_negatives = n_reference;
  const bool exact_repulsion = n_reference <= exact_repulsion_threshold ||
    n_negatives >= n_reference;
  if (verbose) {
    Rcpp::Rcout << "fastEmbedR t-SNE transform: queries=" << n_query
                << ", reference=" << n_reference
                << ", k=" << k
                << ", perplexity=" << perplexity
                << ", repulsion=" << (exact_repulsion ? "exact" : "sampled")
                << ", threads=" << threads << "\n";
  }

  if (init && (y_init.nrow() != n_query || y_init.ncol() != dims)) {
    Rcpp::stop("`Y_init` has the wrong shape.");
  }

  const int batch_size = tsne_transform_batch_size(n_query, k, dims);
  const int n_batches = (n_query + batch_size - 1) / batch_size;
  std::vector<double> probabilities(static_cast<std::size_t>(batch_size) * k, 0.0);
  std::vector<double> y(static_cast<std::size_t>(batch_size) * dims, 0.0);
  std::vector<double> grad(y.size(), 0.0);
  std::vector<double> update(y.size(), 0.0);
  std::vector<double> gains(y.size(), 1.0);
  TsneTransformGradientWorkspace gradient_workspace;
  std::vector<double> reference_layout_flat;
  if (dims == 2) {
    reference_layout_flat.resize(static_cast<std::size_t>(n_reference) * 2u);
    for (int ref = 0; ref < n_reference; ++ref) {
      reference_layout_flat[static_cast<std::size_t>(ref) * 2u] = reference_layout(ref, 0);
      reference_layout_flat[static_cast<std::size_t>(ref) * 2u + 1u] = reference_layout(ref, 1);
    }
  }
  const int total_iter = early_exaggeration_iter + n_iter;
  NumericMatrix layout(n_query, dims);

  for (int query_begin = 0; query_begin < n_query; query_begin += batch_size) {
    const int batch_n = std::min(batch_size, n_query - query_begin);
    const int batch_threads = resolve_threads(threads, batch_n);
    const std::size_t active_points = static_cast<std::size_t>(batch_n);
    const std::size_t active_layout = active_points * dims;
    const std::size_t active_graph = active_points * k;

    parallel_for(batch_n, batch_threads, [&](const int begin, const int end, const int) {
      for (int i = begin; i < end; ++i) {
        compute_row_probabilities_flat(
          distances,
          query_begin + i,
          perplexity,
          probabilities.data() + static_cast<std::size_t>(i) * k
        );
      }
    });

    if (init) {
      parallel_for(batch_n, batch_threads, [&](const int begin, const int end, const int) {
        for (int i = begin; i < end; ++i) {
          const int global_i = query_begin + i;
          for (int d = 0; d < dims; ++d) {
            y[static_cast<std::size_t>(i) * dims + d] = y_init(global_i, d);
          }
        }
      });
    } else {
      initialize_tsne_transform(
        reference_layout,
        indices,
        distances,
        offset,
        initialization,
        seed,
        query_begin,
        batch_n,
        batch_threads,
        y
      );
    }
    std::fill(update.begin(), update.begin() + active_layout, 0.0);
    std::fill(gains.begin(), gains.begin() + active_layout, 1.0);
    std::fill(grad.begin(), grad.begin() + active_layout, 0.0);
    if (active_graph < probabilities.size()) {
      std::fill(probabilities.begin() + active_graph, probabilities.end(), 0.0);
    }

    for (int iter = 0; iter < total_iter; ++iter) {
      if ((iter & 7) == 0) Rcpp::checkUserInterrupt();
      const bool in_early = iter < early_exaggeration_iter;
      const double current_exaggeration = in_early ? early_exaggeration : exaggeration;
      const double current_momentum = in_early ? initial_momentum : final_momentum;
      const int iter_seed = (seed == NA_INTEGER ? 5489 : seed) + 65537 * (iter + 1);

      if (dims == 2) {
        compute_tsne_transform_gradient_2d_flat(
          reference_layout_flat,
          indices,
          probabilities,
          y,
          offset,
          query_begin,
          batch_n,
          current_exaggeration,
          n_negatives,
          exact_repulsion_threshold,
          batch_threads,
          iter_seed,
          gradient_workspace,
          grad
        );
      } else {
        compute_tsne_transform_gradient(
          reference_layout,
          indices,
          probabilities,
          y,
          offset,
          query_begin,
          batch_n,
          current_exaggeration,
          n_negatives,
          exact_repulsion_threshold,
          batch_threads,
          iter_seed,
          gradient_workspace,
          grad
        );
      }

      parallel_for(batch_n, batch_threads, [&](const int begin, const int end, const int) {
        for (int i = begin; i < end; ++i) {
          const std::size_t ib = static_cast<std::size_t>(i) * dims;
          double grad_norm_sq = 0.0;
          for (int d = 0; d < dims; ++d) {
            grad_norm_sq += grad[ib + d] * grad[ib + d];
          }
          if (grad_norm_sq > max_grad_norm * max_grad_norm) {
            const double scale = max_grad_norm / (std::sqrt(grad_norm_sq) + 1e-12);
            for (int d = 0; d < dims; ++d) grad[ib + d] *= scale;
          }

          for (int d = 0; d < dims; ++d) {
            const std::size_t index = ib + d;
            if (sign_tsne(update[index]) != sign_tsne(grad[index])) {
              gains[index] += 0.2;
            } else {
              gains[index] = gains[index] * 0.8 + 0.01;
            }
            if (gains[index] < 0.01) gains[index] = 0.01;
            update[index] = current_momentum * update[index] -
              learning_rate * gains[index] * grad[index];
          }

          double step_norm_sq = 0.0;
          for (int d = 0; d < dims; ++d) step_norm_sq += update[ib + d] * update[ib + d];
          if (step_norm_sq > max_step_norm * max_step_norm) {
            const double scale = max_step_norm / (std::sqrt(step_norm_sq) + 1e-12);
            for (int d = 0; d < dims; ++d) update[ib + d] *= scale;
          }
          for (int d = 0; d < dims; ++d) y[ib + d] += update[ib + d];
        }
      });
    }

    parallel_for(batch_n, batch_threads, [&](const int begin, const int end, const int) {
      for (int i = begin; i < end; ++i) {
        const int global_i = query_begin + i;
        for (int d = 0; d < dims; ++d) {
          layout(global_i, d) = y[static_cast<std::size_t>(i) * dims + d];
        }
      }
    });
  }

  return List::create(
    Rcpp::Named("Y") = layout,
    Rcpp::Named("optimizer") = "opentsne_style_fixed_reference_transform",
    Rcpp::Named("initialization") = initialization,
    Rcpp::Named("repulsion") = exact_repulsion ? "exact_reference" : "sampled_reference",
    Rcpp::Named("affinities") = "precomputed_query_conditional",
    Rcpp::Named("affinity_storage") = "flat_row_major_double",
    Rcpp::Named("transform_batch_size") = batch_size,
    Rcpp::Named("transform_batches") = n_batches,
    Rcpp::Named("n_negatives") = n_negatives,
    Rcpp::Named("n_threads") = threads,
    Rcpp::Named("n_threads_requested") = requested_threads
  );
}

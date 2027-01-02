#include "umap_fuzzy_union.h"
#include <Rcpp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cfloat>
#include <cmath>
#include <cfenv>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
// Keep the vector and scalar force paths on the same FP contraction policy.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(__FMA__) && !defined(__FAST_MATH__)
#define FASTEMBEDR_UMAP_SYNC_AVX2_HOST
#include <immintrin.h>
#endif

#include "massive_pca_cuda.h"
#include "ordered_pca_cuda.h"
#include "positioned_graph_file.h"
#include "massive_graph_attraction.h"
#include "massive_umap_cuda.h"
#include "umap_due_compact.h"
#include "massive_umap_metal.h"
#include "metal_umap_csr_feed.h"
#include "metal_umap_ordered_tail.h"
#include "massive_umap_metal_index.h"
#include "metal_umap_delta_slots.h"
#include "massive_umap_sampling.h"
#include "csr_edge_tiles.h"
#include "massive_tsne_cuda.h"
#include "tsne_cuda_input.h"
#ifdef FASTEMBEDR_HAS_PACKED_TSNE
#include "tsne_packed/pair_fit_native.hpp"
#include "tsne_packed/pair_initializer.hpp"
#include "tsne_packed/pair_direct_budget.hpp"
#endif
#include "louvain_objective.h"
#include "float_matrix_common.h"
#include "tsne_affinity_common.h"
#include "tsne_bucket_budget.h"
#include "tsne_compact_ids.h"
#include "embedding_neighbor_corrections.h"
#include "spectral_projection.h"
#ifdef FASTEMBEDR_HAS_CUDA
#include "tsne_id_prefetch.h"
#ifdef FASTEMBEDR_HAS_NCCL
#include "umap_due.h"
#endif
#include "parallel_executor.h"
#endif
#include "umap_membership.h"
#include "umap_optimizer_common.h"
#include "umap_csr_cache.h"
#include "resident_umap_tiles.h"
#include "resident_spectral_graph.h"
#include "ordered_provider/stream_timing.h"
#ifdef FASTEMBEDR_HAS_CUDA
#include "spectral_ordered_upload.h"
#include "graph_clustering_cuda_api.h"
#endif
#if defined(FASTEMBEDR_HAS_ORDERED_SPECTRAL) && defined(FASTEMBEDR_HAS_CUDA)
#include "spectral_cuda_packed_feed.h"
#endif
#ifdef HAVE_METAL
#include "graph_clustering_metal_api.h"
#endif

namespace {

struct ResidentPcaShard {
  int device;
  int first;
  int last;
  int completed_rows = 0;
  std::vector<double> cross;
  std::string error;
};

struct ResidentPcaInput {
  Rcpp::RObject matrix;
  int rows;
  int columns;
  bool float32;
};

ResidentPcaInput resident_pca_input(SEXP data) {
  const bool float32 = fastembedr::is_float32_matrix(data);
  Rcpp::RObject matrix(data);
  if (float32) matrix = Rcpp::S4(data).slot("Data");
  if (!Rf_isMatrix(matrix) ||
      TYPEOF(matrix) != (float32 ? INTSXP : REALSXP)) {
    Rcpp::stop("Resident CUDA PCA requires a double or float32 matrix.");
  }
  const int* dim = INTEGER(Rf_getAttrib(matrix, R_DimSymbol));
  return {matrix, dim[0], dim[1], float32};
}

double resident_pca_number(double value) { return value; }

double resident_pca_number(int bits) {
  return fastembedr::int_bits_to_float(bits);
}

template <class Source>
Rcpp::NumericVector resident_pca_means(const Source* values, int rows,
    int columns, bool centered, int workers) {
  Rcpp::NumericVector means(columns);
  double* output = REAL(means);
  // Each column keeps its original FP64 summation order across GPU counts.
  // Only raw pointers enter the workers. All R API calls stay on this thread.
  workers = std::min(workers, columns);
  auto scan = [=](int worker) {
    for (int col = worker; col < columns; col += workers) {
      const auto* column = values + static_cast<std::size_t>(col) * rows;
      double total = 0.0;
      for (int row = 0; row < rows; ++row) {
        const double value = resident_pca_number(column[row]);
        if (!std::isfinite(value) ||
            !std::isfinite(static_cast<float>(value))) {
          throw std::runtime_error(
            "Resident CUDA PCA needs finite float32 input.");
        }
        total += value;
      }
      output[col] = centered ? total / rows : 0.0;
    }
  };
  std::vector<std::future<void>> tasks;
  for (int i = 1; i < workers; ++i) {
    tasks.emplace_back(std::async(std::launch::async, scan, i));
  }
  scan(0);
  for (auto& task : tasks) task.get();
  return means;
}

std::vector<ResidentPcaShard> resident_pca_shards(
    const Rcpp::IntegerVector& devices, int rows) {
  if (devices.size() < 1 || devices.size() > rows) {
    Rcpp::stop("Resident CUDA PCA needs a row on each device.");
  }
  std::vector<ResidentPcaShard> shards;
  shards.reserve(devices.size());
  for (int i = 0; i < devices.size(); ++i) {
    for (int j = 0; j < i; ++j) {
      if (devices[i] == devices[j]) {
        Rcpp::stop("Resident CUDA PCA devices must be distinct.");
      }
    }
    shards.push_back({devices[i],
      static_cast<int>(static_cast<std::int64_t>(rows) * i /
        devices.size()),
      static_cast<int>(static_cast<std::int64_t>(rows) * (i + 1) /
        devices.size()), 0, {}, {}});
  }
  return shards;
}

template <class Source>
void resident_pca_worker(const Source* input, int rows, int columns,
    const float* center, const float* scale, const float* loadings,
    int rank, double* scores, ResidentPcaShard* shard) {
  try {
    if (fastembedr_massive_cuda_select_device(shard->device)) {
      throw std::runtime_error(fastembedr_massive_pca_cuda_error());
    }
    const int batch = std::min(8192, shard->last - shard->first);
    using Context = std::unique_ptr<void, decltype(
      &fastembedr_massive_pca_cuda_destroy)>;
    Context context(fastembedr_massive_pca_cuda_create(batch,
      columns, rank, center, scale, loadings, true),
      fastembedr_massive_pca_cuda_destroy);
    if (!context) {
      throw std::runtime_error(fastembedr_massive_pca_cuda_error());
    }
    std::vector<float> block(static_cast<std::size_t>(batch) * columns);
    std::vector<float> result(static_cast<std::size_t>(batch) * rank);
    if (rank == 0) {
      shard->cross.resize(static_cast<std::size_t>(columns) * columns);
    }
    for (int first = shard->first; first < shard->last; ) {
      const int count = std::min(batch, shard->last - first);
      // Preserve R column order, including the shorter final batch.
      for (int col = 0; col < columns; ++col) {
        const auto* source = input + static_cast<std::size_t>(col) *
          rows + first;
        auto* dest = block.data() + static_cast<std::size_t>(col) * count;
        if constexpr (std::is_same_v<Source, int>) {
          std::memcpy(dest, source, count * sizeof(float));
        } else {
          std::copy_n(source, count, dest);
        }
      }
      if (rank != 0 && !std::all_of(block.begin(),
          block.begin() + static_cast<std::size_t>(count) * columns,
          [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("PCA projection needs finite input.");
      }
      const int status = rank == 0 ?
        fastembedr_resident_pca_cuda_cross(context.get(), block.data(),
          count, first + count == shard->last ? shard->cross.data() :
          nullptr) :
        fastembedr_massive_pca_cuda_project(context.get(), block.data(),
          count, result.data());
      if (status) {
        throw std::runtime_error(fastembedr_massive_pca_cuda_error());
      }
      // Devices own disjoint row ranges of the caller's score matrix.
      for (int col = 0; col < rank; ++col) {
        const auto offset = static_cast<std::size_t>(col);
        std::copy_n(result.data() + offset * count, count,
          scores + offset * rows + first);
      }
      shard->completed_rows += count;
      first += count;
    }
  } catch (const std::exception& error) {
    shard->error = error.what();
  } catch (...) {
    shard->error = "Unknown CUDA worker failure.";
  }
}

template <class Source>
void resident_pca_run(const Source* values, int rows, int columns,
    const std::vector<float>& center,
    const std::vector<float>& scale,
    const std::vector<float>& loadings, int rank, double* scores,
    std::vector<ResidentPcaShard>& shards) {
  std::vector<std::thread> workers;
  workers.reserve(shards.size());
  try {
    for (auto& shard : shards) {
      workers.emplace_back(resident_pca_worker<Source>, values, rows,
        columns, center.data(), scale.empty() ? nullptr :
        scale.data(), loadings.empty() ? nullptr : loadings.data(),
        rank, scores, &shard);
    }
  } catch (...) {
    for (auto& worker : workers) worker.join();
    throw;
  }
  for (auto& worker : workers) worker.join();
  for (const auto& shard : shards) {
    if (!shard.error.empty()) {
      Rcpp::stop("Resident CUDA PCA device %d: %s", shard.device,
        shard.error.c_str());
    }
  }
}

void resident_pca_run(const ResidentPcaInput& input,
    const std::vector<float>& center, const std::vector<float>& scale,
    const std::vector<float>& loadings, int rank, double* scores,
    std::vector<ResidentPcaShard>& shards) {
  if (input.float32) {
    resident_pca_run(INTEGER(input.matrix), input.rows, input.columns,
      center, scale, loadings, rank, scores, shards);
  } else {
    resident_pca_run(REAL(input.matrix), input.rows, input.columns,
      center, scale, loadings, rank, scores, shards);
  }
}

Rcpp::IntegerVector resident_pca_completed(
    const std::vector<ResidentPcaShard>& shards) {
  Rcpp::IntegerVector rows(shards.size());
  for (std::size_t i = 0; i < shards.size(); ++i) {
    rows[i] = shards[i].completed_rows;
  }
  return rows;
}

std::vector<float> resident_pca_float_vector(
    const Rcpp::NumericVector& values) {
  std::vector<float> result(values.size());
  for (R_xlen_t i = 0; i < values.size(); ++i) {
    if (!std::isfinite(values[i]) ||
        !std::isfinite(static_cast<float>(values[i]))) {
      Rcpp::stop("Resident CUDA PCA needs finite float32 controls.");
    }
    result[i] = static_cast<float>(values[i]);
  }
  return result;
}

}  // namespace

// [[Rcpp::export]]
Rcpp::List pca_cuda_resident_covariance_cpp(
    SEXP input, Rcpp::IntegerVector devices,
    bool centered) {
  const auto view = resident_pca_input(input);
  const int rows = view.rows;
  const int columns = view.columns;
  if (rows < 3 || columns < 1 || columns > 2048) {
    Rcpp::stop("Resident CUDA covariance PCA needs 3+ rows and "
      "at most 2048 columns.");
  }
  auto shards = resident_pca_shards(devices, rows);
  auto means = view.float32 ? resident_pca_means(INTEGER(view.matrix),
    rows, columns, centered, shards.size()) :
    resident_pca_means(REAL(view.matrix), rows, columns, centered,
      shards.size());
  auto center = resident_pca_float_vector(means);
  const std::vector<float> empty;
  resident_pca_run(view, center, empty, empty, 0, nullptr, shards);
  Rcpp::NumericMatrix covariance(columns, columns);
  for (int col = 0; col < columns; ++col) {
    for (int other = 0; other < columns; ++other) {
      double total = 0.0;
      const auto position = static_cast<std::size_t>(col) *
        columns + other;
      for (const auto& shard : shards) total += shard.cross[position];
      covariance(col, other) = total / (rows - 1);
    }
  }
  return Rcpp::List::create(Rcpp::Named("center") = means,
    Rcpp::Named("covariance") = covariance,
    Rcpp::Named("mean_workers") = std::min<int>(columns, shards.size()),
    Rcpp::Named("covariance_reduction") = "cuda_fp64_per_device",
    Rcpp::Named("device_rows") = resident_pca_completed(shards));
}

// [[Rcpp::export]]
Rcpp::List pca_cuda_resident_project_cpp(
    SEXP input, Rcpp::IntegerVector devices,
    Rcpp::NumericVector center, Rcpp::NumericVector scale,
    Rcpp::NumericMatrix loadings) {
  const auto view = resident_pca_input(input);
  const int rows = view.rows;
  const int columns = view.columns;
  const int rank = loadings.ncol();
  if (rows < 1 || columns < 1 || rank < 1 || rank > columns ||
      loadings.nrow() != columns || center.size() != columns ||
      scale.size() != columns) {
    Rcpp::stop("Invalid resident CUDA PCA projection dimensions.");
  }
  auto shards = resident_pca_shards(devices, rows);
  for (int col = 0; col < columns; ++col) {
    if (!std::isfinite(scale[col]) || scale[col] <= 0) {
      Rcpp::stop("Resident CUDA PCA needs positive finite scales.");
    }
  }
  auto center_float = resident_pca_float_vector(center);
  auto scale_float = resident_pca_float_vector(scale);
  auto loadings_float = resident_pca_float_vector(loadings);
  Rcpp::NumericMatrix scores(rows, rank);
  resident_pca_run(view, center_float, scale_float,
    loadings_float, rank, REAL(scores), shards);
  if (loadings.hasAttribute("dimnames")) {
    Rcpp::colnames(scores) = Rcpp::colnames(loadings);
  }
  return Rcpp::List::create(Rcpp::Named("scores") = scores,
    Rcpp::Named("device_rows") = resident_pca_completed(shards));
}

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif
#include <sys/stat.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using Rcpp::List;
using Rcpp::NumericMatrix;
using Rcpp::NumericVector;

int massive_cuda_device_count_cpp();
int massive_cuda_device_cpp();
int massive_cuda_select_cpp(int device);
List massive_cuda_memory_cpp();

// [[Rcpp::export]]
int massive_compact_u32_labels_cpp(std::string path, double rows) {
  if (!std::isfinite(rows) || rows < 1 ||
      rows > static_cast<double>(INT_MAX) || rows != std::floor(rows)) {
    Rcpp::stop("Invalid community-label row count.");
  }
  const auto n = static_cast<std::uint64_t>(rows);
  std::error_code error;
  if (std::filesystem::file_size(path, error) != n * 4 || error) {
    Rcpp::stop("Community-label file size does not match row count.");
  }
  std::fstream file(path, std::ios::in | std::ios::out |
    std::ios::binary);
  if (!file) Rcpp::stop("Cannot open community-label file.");
  const auto maximum = 2 * n;
  std::vector<std::uint8_t> present(maximum / 8 + 1, 0);
  std::vector<std::uint32_t> buffer(
    static_cast<std::size_t>(std::min<std::uint64_t>(n, 1000000)));
  for (std::uint64_t first = 0; first < n; first += buffer.size()) {
    const auto count = static_cast<std::size_t>(
      std::min<std::uint64_t>(buffer.size(), n - first));
    file.read(reinterpret_cast<char*>(buffer.data()), count * 4);
    if (!file) Rcpp::stop("Cannot read community-label file.");
    for (std::size_t i = 0; i < count; ++i) {
      const auto label = buffer[i];
      if (label < 1 || label > maximum) {
        Rcpp::stop("Community label is outside the validated range.");
      }
      present[label >> 3] |= static_cast<std::uint8_t>(
        1U << (label & 7U));
    }
    Rcpp::checkUserInterrupt();
  }
  std::vector<std::uint32_t> prefix(present.size() + 1, 0);
  for (std::size_t i = 0; i < present.size(); ++i) {
    std::uint8_t bits = present[i];
    while (bits) {
      prefix[i + 1] += bits & 1U;
      bits >>= 1U;
    }
    prefix[i + 1] += prefix[i];
  }
  const auto communities = prefix.back();
  if (communities < 1 || communities > n) {
    Rcpp::stop("Community-label count is invalid.");
  }
  file.clear();
  file.seekg(0);
  for (std::uint64_t first = 0; first < n; first += buffer.size()) {
    const auto count = static_cast<std::size_t>(
      std::min<std::uint64_t>(buffer.size(), n - first));
    file.read(reinterpret_cast<char*>(buffer.data()), count * 4);
    if (!file) Rcpp::stop("Cannot reread community-label file.");
    for (std::size_t i = 0; i < count; ++i) {
      const auto label = buffer[i];
      const auto slot = label >> 3;
      const auto below = static_cast<std::uint8_t>(
        (1U << (label & 7U)) - 1U);
      std::uint8_t bits = present[slot] & below;
      std::uint32_t rank = prefix[slot] + 1;
      while (bits) {
        rank += bits & 1U;
        bits >>= 1U;
      }
      buffer[i] = rank;
    }
    file.clear();
    file.seekp(static_cast<std::streamoff>(first * 4));
    file.write(reinterpret_cast<const char*>(buffer.data()), count * 4);
    if (!file) Rcpp::stop("Cannot write compact community labels.");
    file.clear();
    file.seekg(static_cast<std::streamoff>((first + count) * 4));
    Rcpp::checkUserInterrupt();
  }
  file.flush();
  if (!file) Rcpp::stop("Cannot flush compact community labels.");
  return static_cast<int>(communities);
}

namespace {

std::uint64_t whole_number(double value, const char* name) {
  if (!std::isfinite(value) || value < 0 || std::floor(value) != value ||
      value > 9007199254740991.0) {
    Rcpp::stop(std::string(name) + " must be an exact non-negative integer.");
  }
  return static_cast<std::uint64_t>(value);
}

std::uint64_t checked_product(std::uint64_t left,
                              std::uint64_t right) {
  if (right != 0 && left > std::numeric_limits<std::uint64_t>::max() /
      right) {
    throw std::overflow_error("Massive matrix byte count overflows uint64.");
  }
  return left * right;
}

void require_little_endian() {
  const std::uint16_t value = 1;
  if (*reinterpret_cast<const unsigned char*>(&value) != 1) {
    Rcpp::stop("Experimental float32 files require a little-endian host.");
  }
}

std::uint32_t read_u32(const unsigned char* bytes) {
  return static_cast<std::uint32_t>(bytes[0]) |
    (static_cast<std::uint32_t>(bytes[1]) << 8) |
    (static_cast<std::uint32_t>(bytes[2]) << 16) |
    (static_cast<std::uint32_t>(bytes[3]) << 24);
}

std::uint64_t read_u64(const unsigned char* bytes) {
  return static_cast<std::uint64_t>(read_u32(bytes)) |
    (static_cast<std::uint64_t>(read_u32(bytes + 4)) << 32);
}

std::uint64_t graph_row_offset(std::uint64_t row, int k) {
  return checked_product(checked_product(row - 1, k), 4);
}

struct FileInfo {
  std::uint64_t rows;
  std::uint64_t columns;
  std::uint64_t bytes;
  std::uint64_t offset;
};

std::string file_stamp(const std::string& path) {
  std::error_code error;
  const auto modified = std::filesystem::last_write_time(path, error);
  if (error) throw std::runtime_error(
    "Cannot inspect massive input modification time.");
  return std::to_string(static_cast<long long>(
    modified.time_since_epoch().count()));
}

FileInfo inspect_file(const std::string& path,
                      const std::string& format,
                      double requested_rows,
                      double requested_columns) {
  require_little_endian();
  if (format != "f32" && format != "fbin") {
    Rcpp::stop("Massive file format must be 'f32' or 'fbin'.");
  }
  std::error_code error;
  const auto size = std::filesystem::file_size(path, error);
  if (error) Rcpp::stop("Cannot inspect massive input: " + error.message());
  FileInfo info{0, 0, static_cast<std::uint64_t>(size), 0};
  if (format == "fbin") {
    if (size < 8) Rcpp::stop("The .fbin header is incomplete.");
    std::ifstream stream(path, std::ios::binary);
    unsigned char header[8]{};
    stream.read(reinterpret_cast<char*>(header), 8);
    if (!stream) Rcpp::stop("Cannot read the .fbin header.");
    info.rows = read_u32(header);
    info.columns = read_u32(header + 4);
    info.offset = 8;
  } else {
    info.rows = whole_number(requested_rows, "nrow");
    info.columns = whole_number(requested_columns, "ncol");
  }
  if (info.rows < 1 || info.columns < 1) {
    Rcpp::stop("Massive matrix dimensions must be positive.");
  }
  const auto data_bytes = checked_product(
    checked_product(info.rows, info.columns), 4
  );
  if (data_bytes > std::numeric_limits<std::uint64_t>::max() -
      info.offset || info.bytes != data_bytes + info.offset) {
    Rcpp::stop("Massive input file size does not match its dimensions.");
  }
  return info;
}

class MatrixSource {
 public:
  virtual ~MatrixSource() = default;
  virtual std::uint64_t nrow() const = 0;
  virtual std::uint64_t ncol() const = 0;
  virtual void read_rows(std::uint64_t start,
                         std::uint64_t count,
                         float* output) = 0;
};

template <typename Function>
void parallel_rows(std::uint64_t rows, int requested, Function work);

class MemoryMatrixSource final : public MatrixSource {
 public:
  explicit MemoryMatrixSource(NumericMatrix matrix) : matrix_(matrix) {}
  std::uint64_t nrow() const override { return matrix_.nrow(); }
  std::uint64_t ncol() const override { return matrix_.ncol(); }

  void read_rows(std::uint64_t start,
                 std::uint64_t count,
                 float* output) override {
    for (std::uint64_t row = 0; row < count; ++row) {
      for (std::uint64_t col = 0; col < ncol(); ++col) {
        const double value = matrix_(start + row, col);
        if (!std::isfinite(value) ||
            std::abs(value) > std::numeric_limits<float>::max()) {
          Rcpp::stop("Massive input has non-finite or non-float32 values.");
        }
        output[row * ncol() + col] = static_cast<float>(value);
      }
    }
  }

 private:
  NumericMatrix matrix_;
};

class MemoryFloatMatrixSource final : public MatrixSource {
 public:
  explicit MemoryFloatMatrixSource(SEXP input, int threads = 1)
      : matrix_(Rcpp::S4(input).slot("Data")), threads_(threads) {
    if (!Rf_inherits(input, "float32") || threads < 1) {
      Rcpp::stop("Resident memory source requires float32 input.");
    }
  }
  std::uint64_t nrow() const override { return matrix_.nrow(); }
  std::uint64_t ncol() const override { return matrix_.ncol(); }

  void read_rows(std::uint64_t start,
                 std::uint64_t count,
                 float* output) override {
    if (start > nrow() || count > nrow() - start) {
      Rcpp::stop("Resident memory read exceeds input rows.");
    }
    const int* input = INTEGER(matrix_);
    const auto rows = nrow();
    const auto columns = ncol();
    parallel_rows(count, threads_, [&](std::uint64_t begin,
                                       std::uint64_t end, int) {
      constexpr std::uint64_t tile_rows = 256;
      for (auto first = begin; first < end; first += tile_rows) {
        const auto take = std::min<std::uint64_t>(
          tile_rows, end - first
        );
        for (std::uint64_t column = 0; column < columns; ++column) {
          const int* input_column = input + column * rows + start + first;
          for (std::uint64_t offset = 0; offset < take; ++offset) {
            std::memcpy(output + (first + offset) * columns + column,
                        input_column + offset, sizeof(float));
          }
        }
      }
    });
  }

 private:
  Rcpp::IntegerMatrix matrix_;
  int threads_;
};

class SyntheticMatrixSource final : public MatrixSource {
 public:
  SyntheticMatrixSource(double rows, double columns)
      : rows_(whole_number(rows, "nrow")),
        columns_(whole_number(columns, "ncol")) {
    if (rows_ < 1 || columns_ < 1) {
      Rcpp::stop("Synthetic dimensions must be positive.");
    }
  }

  std::uint64_t nrow() const override { return rows_; }
  std::uint64_t ncol() const override { return columns_; }

  void read_rows(std::uint64_t start,
                 std::uint64_t count,
                 float* output) override {
    if (start > rows_ || count > rows_ - start) {
      Rcpp::stop("Synthetic read exceeds the input row count.");
    }
    for (std::uint64_t row = 0; row < count; ++row) {
      for (std::uint64_t col = 0; col < columns_; ++col) {
        output[row * columns_ + col] =
          static_cast<float>((start + row) % 10007) / 10007.0f +
          static_cast<float>(col) * 0.01f;
      }
    }
  }

 private:
  std::uint64_t rows_;
  std::uint64_t columns_;
};

class FileMatrixSource final : public MatrixSource {
 public:
  FileMatrixSource(const std::string& path,
                   const std::string& format,
                   const std::string& access,
                   double rows,
                   double columns,
                   std::string stamp = "")
      : path_(path), stamp_(stamp.empty() ? file_stamp(path) : stamp),
        info_(inspect_file(path, format, rows, columns)),
        stream_(), mapped_(nullptr), mapped_size_(0) {
    check_identity();
    if (access == "stream") {
      stream_.open(path, std::ios::binary);
      if (!stream_) Rcpp::stop("Cannot open massive input file.");
    } else if (access == "mmap") {
#if defined(__unix__) || defined(__APPLE__)
      if (info_.bytes > std::numeric_limits<std::size_t>::max()) {
        Rcpp::stop("Massive input exceeds the mmap address range.");
      }
      const int descriptor = open(path.c_str(), O_RDONLY);
      if (descriptor < 0) Rcpp::stop("Cannot open massive input for mmap.");
      mapped_size_ = static_cast<std::size_t>(info_.bytes);
      void* address = mmap(nullptr, mapped_size_, PROT_READ,
                           MAP_PRIVATE, descriptor, 0);
      close(descriptor);
      if (address == MAP_FAILED) Rcpp::stop("Cannot mmap massive input.");
      mapped_ = static_cast<const unsigned char*>(address);
#elif defined(_WIN32)
      if (info_.bytes > std::numeric_limits<std::size_t>::max()) {
        Rcpp::stop("Massive input exceeds the mmap address range.");
      }
      const auto wide_path = std::filesystem::u8path(path).wstring();
      HANDLE file = CreateFileW(wide_path.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
      if (file == INVALID_HANDLE_VALUE) {
        Rcpp::stop("Cannot open massive input for mmap.");
      }
      HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY,
        0, 0, nullptr);
      CloseHandle(file);
      if (mapping == nullptr) Rcpp::stop("Cannot map massive input.");
      void* address = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
      CloseHandle(mapping);
      if (address == nullptr) Rcpp::stop("Cannot mmap massive input.");
      mapped_size_ = static_cast<std::size_t>(info_.bytes);
      mapped_ = static_cast<const unsigned char*>(address);
#else
      Rcpp::stop("Experimental mmap input is unavailable on this system.");
#endif
    } else {
      Rcpp::stop("Massive file access must be 'stream' or 'mmap'.");
    }
  }

  ~FileMatrixSource() override {
#if defined(__unix__) || defined(__APPLE__)
    if (mapped_ != nullptr) munmap(
      const_cast<unsigned char*>(mapped_), mapped_size_
    );
#elif defined(_WIN32)
    if (mapped_ != nullptr) UnmapViewOfFile(mapped_);
#endif
  }

  std::uint64_t nrow() const override { return info_.rows; }
  std::uint64_t ncol() const override { return info_.columns; }

  // Avoid sharing a mutable stream cursor across PCA workers.
  void enable_parallel_reads() {
    if (!mapped_) {
      positioned_.reset(new PositionedGraphFile(path_, info_.bytes));
    }
  }

  void read_rows(std::uint64_t start,
                 std::uint64_t count,
                 float* output) override {
    check_identity();
    if (start > nrow() || count > nrow() - start) {
      throw std::runtime_error("Massive read exceeds the input row count.");
    }
    const auto offset = info_.offset + checked_product(
      checked_product(start, ncol()), 4
    );
    const auto bytes = checked_product(checked_product(count, ncol()), 4);
    if (bytes > std::numeric_limits<std::size_t>::max()) {
      throw std::runtime_error(
        "Massive read chunk exceeds addressable memory.");
    }
    if (mapped_ != nullptr) {
      std::memcpy(output, mapped_ + offset, static_cast<std::size_t>(bytes));
    } else if (positioned_) {
      positioned_->read_at(offset, bytes, output);
    } else {
      if (offset > static_cast<std::uint64_t>(
          std::numeric_limits<std::streamoff>::max()) ||
          bytes > static_cast<std::uint64_t>(
          std::numeric_limits<std::streamsize>::max())) {
        Rcpp::stop("Massive file offset exceeds stream limits.");
      }
      stream_.seekg(static_cast<std::streamoff>(offset));
      stream_.read(reinterpret_cast<char*>(output),
                   static_cast<std::streamsize>(bytes));
      if (!stream_) Rcpp::stop("Massive input read was incomplete.");
    }
    const auto items = count * ncol();
    unsigned invalid = 0;
    for (std::uint64_t i = 0; i < items; ++i) {
      invalid |= !std::isfinite(output[i]);
    }
    if (invalid) {
      throw std::runtime_error("Massive input contains non-finite values.");
    }
    check_identity();
  }

 private:
  void check_identity() const {
    std::error_code error;
    const auto bytes = std::filesystem::file_size(path_, error);
    if (error || bytes != info_.bytes || file_stamp(path_) != stamp_) {
      throw std::runtime_error(
        "Massive input changed since descriptor creation.");
    }
  }

  std::string path_;
  std::string stamp_;
  FileInfo info_;
  std::ifstream stream_;
  std::unique_ptr<PositionedGraphFile> positioned_;
  const unsigned char* mapped_;
  std::size_t mapped_size_;
};

int pca_file_readers(MatrixSource& source, std::size_t devices, int workers) {
  if (devices < 2 || workers < 2) return 1;
  auto* file = dynamic_cast<FileMatrixSource*>(&source);
  if (!file) Rcpp::stop("Parallel PCA reads require f32 or fbin input.");
  file->enable_parallel_reads();
  return std::min<std::size_t>(devices, workers);
}

class RowViewSource final : public MatrixSource {
 public:
  RowViewSource(std::unique_ptr<MatrixSource> source,
                double first, double rows)
      : source_(std::move(source)),
        offset_(whole_number(first, "first") - 1),
        rows_(whole_number(rows, "nrow")) {
    if (first < 1 || rows_ < 1 || offset_ >= source_->nrow() ||
        rows_ > source_->nrow() - offset_) {
      Rcpp::stop("Massive row view exceeds its source range.");
    }
  }

  std::uint64_t nrow() const override { return rows_; }
  std::uint64_t ncol() const override { return source_->ncol(); }

  void read_rows(std::uint64_t start, std::uint64_t count,
                 float* output) override {
    if (start > rows_ || count > rows_ - start) {
      Rcpp::stop("Massive row view read exceeds its range.");
    }
    source_->read_rows(offset_ + start, count, output);
  }

 private:
  std::unique_ptr<MatrixSource> source_;
  std::uint64_t offset_;
  std::uint64_t rows_;
};

std::unique_ptr<MatrixSource> make_source(List spec) {
  const std::string format = Rcpp::as<std::string>(spec["format"]);
  if (format == "view") {
    return std::unique_ptr<MatrixSource>(new RowViewSource(
      make_source(Rcpp::as<List>(spec["source"])),
      Rcpp::as<double>(spec["first"]),
      Rcpp::as<double>(spec["nrow"])
    ));
  }
  if (format == "memory") {
    return std::unique_ptr<MatrixSource>(
      new MemoryMatrixSource(Rcpp::as<NumericMatrix>(spec["data"]))
    );
  }
  if (format == "memory_float32") {
    const int threads = spec.containsElementNamed("n_threads") ?
      Rcpp::as<int>(spec["n_threads"]) : 1;
    return std::unique_ptr<MatrixSource>(
      new MemoryFloatMatrixSource(spec["data"], threads)
    );
  }
  if (format == "synthetic") {
    return std::unique_ptr<MatrixSource>(new SyntheticMatrixSource(
      Rcpp::as<double>(spec["nrow"]), Rcpp::as<double>(spec["ncol"])
    ));
  }
  return std::unique_ptr<MatrixSource>(new FileMatrixSource(
    Rcpp::as<std::string>(spec["path"]), format,
    Rcpp::as<std::string>(spec["access"]),
    Rcpp::as<double>(spec["nrow"]), Rcpp::as<double>(spec["ncol"]),
    Rcpp::as<std::string>(spec["stamp"])
  ));
}

template <typename Function>
void parallel_rows(std::uint64_t rows, int requested, Function work) {
  const int threads = static_cast<int>(std::min<std::uint64_t>(
    rows, std::max(1, requested)
  ));
  if (threads <= 1) {
    work(0, rows, 0);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (int worker = 0; worker < threads; ++worker) {
    const auto begin = rows * worker / threads;
    const auto end = rows * (worker + 1) / threads;
    workers.emplace_back(work, begin, end, worker);
  }
  for (auto& worker : workers) worker.join();
}

class Float32Sink {
 public:
  explicit Float32Sink(const std::string& path,
                       std::uint64_t committed_bytes = 0,
                       std::uint64_t expected_bytes = 0,
                       bool resume = false)
      : path_(path), partial_(path + ".part") {
    if (std::filesystem::exists(path_) ||
        (!resume && std::filesystem::exists(partial_))) {
      Rcpp::stop("Massive output or its .part file already exists.");
    }
    if (resume) {
      std::error_code error;
      const auto size = std::filesystem::file_size(partial_, error);
      if (error || size < committed_bytes || size > expected_bytes) {
        Rcpp::stop("Massive partial output does not match checkpoint.");
      }
      stream_.open(partial_, std::ios::binary |
                     std::ios::in | std::ios::out);
      stream_.seekp(static_cast<std::streamoff>(committed_bytes));
    } else {
      stream_.open(partial_, std::ios::binary);
    }
    if (!stream_) Rcpp::stop("Cannot open massive output for writing.");
  }

  void append(const float* values, std::uint64_t count) {
    const auto bytes = checked_product(count, 4);
    if (bytes > static_cast<std::uint64_t>(
        std::numeric_limits<std::streamsize>::max())) {
      Rcpp::stop("Massive output chunk exceeds stream limits.");
    }
    stream_.write(reinterpret_cast<const char*>(values),
                  static_cast<std::streamsize>(bytes));
    if (!stream_) Rcpp::stop("Massive output write failed; .part retained.");
  }

  void finish(std::uint64_t expected_bytes) {
    flush();
    stream_.close();
    std::error_code error;
    const auto actual = std::filesystem::file_size(partial_, error);
    if (error || actual != expected_bytes) {
      Rcpp::stop("Massive output size mismatch; .part retained.");
    }
    if (std::filesystem::exists(path_)) {
      Rcpp::stop("Massive output appeared during writing; .part retained.");
    }
    std::filesystem::rename(partial_, path_, error);
    if (error) Rcpp::stop("Massive output rename failed: " + error.message());
  }

  void flush() {
    stream_.flush();
    if (!stream_) Rcpp::stop("Massive output flush failed; .part retained.");
  }

 private:
  std::string path_;
  std::string partial_;
  std::ofstream stream_;
};

class GraphFile {
 public:
  GraphFile(const std::string& path, std::uint64_t expected,
            const std::string& access)
      : mapped_(nullptr), size_(expected) {
    std::error_code error;
    const auto actual = std::filesystem::file_size(path, error);
    if (error || actual != expected) {
      Rcpp::stop("Massive graph file size does not match dimensions.");
    }
    if (access == "stream") {
      stream_.open(path, std::ios::binary);
      if (!stream_) Rcpp::stop("Cannot open massive graph file.");
    } else if (access == "mmap") {
#if defined(__unix__) || defined(__APPLE__)
      if (expected > std::numeric_limits<std::size_t>::max()) {
        Rcpp::stop("Massive graph exceeds the mmap address range.");
      }
      const int fd = open(path.c_str(), O_RDONLY);
      if (fd < 0) Rcpp::stop("Cannot open massive graph for mmap.");
      void* address = mmap(nullptr, static_cast<std::size_t>(expected),
                           PROT_READ, MAP_PRIVATE, fd, 0);
      ::close(fd);
      if (address == MAP_FAILED) Rcpp::stop("Cannot mmap massive graph.");
      mapped_ = static_cast<const unsigned char*>(address);
#elif defined(_WIN32)
      if (expected > std::numeric_limits<std::size_t>::max()) {
        Rcpp::stop("Massive graph exceeds the mmap address range.");
      }
      const auto wide_path = std::filesystem::u8path(path).wstring();
      HANDLE file = CreateFileW(wide_path.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
      if (file == INVALID_HANDLE_VALUE) {
        Rcpp::stop("Cannot open massive graph for mmap.");
      }
      HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY,
        0, 0, nullptr);
      CloseHandle(file);
      if (mapping == nullptr) Rcpp::stop("Cannot map massive graph.");
      void* address = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
      CloseHandle(mapping);
      if (address == nullptr) Rcpp::stop("Cannot mmap massive graph.");
      mapped_ = static_cast<const unsigned char*>(address);
#else
      Rcpp::stop("Massive graph mmap is unavailable on this system.");
#endif
    } else {
      Rcpp::stop("Graph access must be 'stream' or 'mmap'.");
    }
  }

  ~GraphFile() {
    close();
  }

  void close() {
#if defined(__unix__) || defined(__APPLE__)
    if (mapped_) munmap(const_cast<unsigned char*>(mapped_),
                       static_cast<std::size_t>(size_));
#elif defined(_WIN32)
    if (mapped_) UnmapViewOfFile(mapped_);
#endif
    mapped_ = nullptr;
    if (stream_.is_open()) stream_.close();
  }

#ifdef FASTEMBEDR_HAS_CUDA
  void reserve_stream_bytes(std::size_t bytes) {
    if (stream_.is_open()) buffer_.reserve(bytes);
  }
#endif

  const unsigned char* read(std::uint64_t offset, std::uint64_t bytes) {
    check_range(offset, bytes);
    if (bytes == 0) {
      static const unsigned char empty = 0;
      return &empty;
    }
    if (mapped_) return mapped_ + offset;
    buffer_.resize(static_cast<std::size_t>(bytes));
    read_stream(offset, bytes, buffer_.data());
    return buffer_.data();
  }

  void read_into(std::uint64_t offset, std::uint64_t bytes, void* target) {
    check_range(offset, bytes);
    if (!bytes) return;
    if (mapped_) std::memcpy(target, mapped_ + offset, bytes);
    else read_stream(offset, bytes, target);
  }

 private:
  void check_range(std::uint64_t offset, std::uint64_t bytes) const {
    if (offset > size_ || bytes > size_ - offset)
      throw std::out_of_range("Massive graph read exceeds file size.");
    if (offset > static_cast<std::uint64_t>(
          std::numeric_limits<std::streamoff>::max()) ||
        bytes > static_cast<std::uint64_t>(
          std::numeric_limits<std::streamsize>::max()))
      throw std::out_of_range("Massive graph offset exceeds stream limits.");
  }

  void read_stream(std::uint64_t offset, std::uint64_t bytes, void* target) {
    stream_.clear();
    stream_.seekg(static_cast<std::streamoff>(offset));
    stream_.read(static_cast<char*>(target),
                 static_cast<std::streamsize>(bytes));
    if (!stream_)
      throw std::runtime_error("Massive graph read was incomplete.");
  }

  std::ifstream stream_;
  std::vector<unsigned char> buffer_;
  const unsigned char* mapped_;
  std::uint64_t size_;
};

template <typename Id, bool Wide>
class FixedKnnGraphSource {
 public:
  FixedKnnGraphSource(const std::string& indices_path,
                 const std::string& distances_path,
                 double vertices, int k, const std::string& access,
                 const std::string& kind)
      : vertices_(whole_number(vertices, "n_vertices")), k_(k),
        weighted_(kind == "weight"),
        index_bytes_(std::filesystem::path(indices_path).extension() == ".u64"
          ? 8 : 4),
        indices_(indices_path, graph_bytes(vertices_, k, index_bytes_), access),
        distances_(distances_path, graph_bytes(vertices_, k, sizeof(float)), access) {
    require_little_endian();
    if (kind != "distance" && kind != "weight") {
      Rcpp::stop("Massive graph value kind must be distance or weight.");
    }
    if (vertices_ < 2 ||
        vertices_ > (Wide ? std::numeric_limits<Id>::max() :
          static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) ||
        (index_bytes_ == 4 && vertices_ > UINT32_MAX) ||
        k < 1 || k > 65536 ||
        static_cast<std::uint64_t>(k) >= vertices_) {
      Rcpp::stop("Invalid massive graph vertex count or k.");
    }
  }

  using Index = Id;
  std::uint64_t vertices() const { return vertices_; }
  std::uint64_t edges() const { return checked_product(vertices_, k_); }
  int k() const { return k_; }
  void close() { indices_.close(); distances_.close(); }

  void set_corrections(SEXP corrections) {
    corrections_ = EmbeddingNeighborCorrections(corrections, vertices_, k_);
  }

  template <typename Function>
  void visit(std::uint64_t first, std::uint64_t count,
             Function consume) {
    if (first < 1 || first > vertices_ ||
        count < 1 || count > vertices_ - first + 1) {
      Rcpp::stop("Invalid massive graph row range.");
    }
    const auto items = checked_product(count, k_);
    const auto start = checked_product(first - 1, k_);
    const auto* ids = indices_.read(checked_product(start, index_bytes_),
                                       checked_product(items, index_bytes_));
    const auto* values = distances_.read(checked_product(start, sizeof(float)),
                                       checked_product(items, sizeof(float)));
    auto corrected = corrections_.first(first);
    const auto end = corrections_.end();
    for (std::uint64_t row = 0; row < count; ++row) {
      const auto source = first + row;
      const bool replace = corrected != end &&
        static_cast<std::uint64_t>(*corrected) == source;
      for (int col = 0; col < k_; ++col) {
        const auto pos = row * k_ + col;
        auto target = index_bytes_ == 8 ? read_u64(ids + 8 * pos) :
          read_u32(ids + 4 * pos);
        float value = 0.0f;
        std::memcpy(&value, values + 4 * pos, 4);
        if (replace && col >= corrections_.first_slot()) {
          target = corrections_.id(corrected, col);
          const auto* original = ids + row * k_ * index_bytes_;
          for (int keep = 0; keep < corrections_.first_slot(); ++keep) {
            const auto* item = original + keep * index_bytes_;
            const auto retained = index_bytes_ == 8 ? read_u64(item) :
              read_u32(item);
            if (retained == target)
              Rcpp::stop("Embedding correction repeats a retained neighbor.");
          }
          if (!weighted_) value = corrections_.distance(corrected, col);
        }
        if (target < 1 || target > vertices_ || target == source) {
          Rcpp::stop("Massive graph has invalid or self edges.");
        }
        if (!std::isfinite(value) || value < 0 ||
            (weighted_ && value > 1)) {
          Rcpp::stop("Massive graph has invalid edge values.");
        }
        consume(source, static_cast<Id>(target), value, row, col);
      }
      if (replace) ++corrected;
    }
  }

 private:
  static std::uint64_t graph_bytes(std::uint64_t vertices, int k,
                                   std::uint64_t width) {
    if (k < 1) Rcpp::stop("Massive graph k must be positive.");
    return checked_product(checked_product(vertices, k), width);
  }

  std::uint64_t vertices_;
  int k_;
  bool weighted_;
  const std::size_t index_bytes_;
  GraphFile indices_;
  GraphFile distances_;
  EmbeddingNeighborCorrections corrections_{R_NilValue, 0, 0};
};

using KnnGraphSource = FixedKnnGraphSource<std::uint32_t, false>;

template <typename Function>
decltype(auto) with_graph_encoding(const std::string& indices, double vertices,
                                 Function use, bool preview = false) {
  if (!preview && vertices <= INT32_MAX)
    return use(std::uint32_t{}, std::false_type{});
  if (std::filesystem::path(indices).extension() == ".u64")
    return use(std::uint64_t{}, std::true_type{});
  if (vertices > INT32_MAX) return use(std::uint32_t{}, std::true_type{});
  return use(std::uint32_t{}, std::false_type{});
}

template <typename Function>
decltype(auto) with_fixed_knn_source(const std::string& indices,
    const std::string& values, double vertices, int k,
    const std::string& access, const std::string& kind, Function use,
    bool preview = false) {
  const auto open = [&](auto id, auto wide) {
    FixedKnnGraphSource<decltype(id), decltype(wide)::value> graph(
      indices, values, vertices, k, access, kind);
    return use(graph, wide);
  };
  if (preview) return with_graph_encoding(indices, vertices, open, true);
  if (vertices <= INT32_MAX) return open(std::uint32_t{}, std::false_type{});
  if (vertices <= UINT32_MAX) return open(std::uint32_t{}, std::true_type{});
  return open(std::uint64_t{}, std::true_type{});
}

std::uint64_t csr_edge_bytes(const std::string& path, std::size_t width) {
  std::error_code error;
  const auto bytes = std::filesystem::file_size(path, error);
  if (error || bytes < width || bytes % width != 0) {
    Rcpp::stop("CSR index file must contain whole unsigned %d-bit edges.",
      static_cast<int>(width * 8));
  }
  return static_cast<std::uint64_t>(bytes);
}

#include "umap_pair_reader.h"

template <typename Id, bool Wide>
class FixedCsrGraphSource {
 public:
  FixedCsrGraphSource(const std::string& offsets_path,
                 const std::string& indices_path,
                 const std::string& weights_path,
                 double vertices, const std::string& access,
                 bool contracted = false, double pair_budget = 0,
                 const FixedCsrGraphSource* peer = nullptr)
      : vertices_(whole_number(vertices, "n_vertices")),
        index_bytes_(!pair_budget &&
          std::filesystem::path(indices_path).extension() == ".u64" ? 8 : 4),
        edge_bytes_(csr_edge_bytes(indices_path, index_bytes_)),
        contracted_(contracted),
        offsets_(offsets_path, checked_product(vertices_ + 1, 8),
                 access),
        indices_(indices_path, edge_bytes_, access),
        weights_(weights_path, pair_budget ?
          umap_pairs::directory_bytes(vertices_) :
          checked_product(edges(), contracted_ ? 8 : 4), access) {
    require_little_endian();
    if (vertices_ < 2 ||
        vertices_ > (Wide ? std::numeric_limits<Id>::max() :
          static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) ||
        (index_bytes_ == 4 && vertices_ > UINT32_MAX)) {
      Rcpp::stop("Invalid CSR graph vertex count.");
    }
    if (edges() > 9007199254740991ULL)
      Rcpp::stop("CSR edge count exceeds exact R numeric range.");
    if (offset(0) != 0 || offset(vertices_) != edges()) {
      Rcpp::stop("CSR offsets must span the complete edge files.");
    }
    if (pair_budget) {
      if (Wide || contracted || access != "stream")
        Rcpp::stop("Invalid reciprocal UMAP graph reader.");
      paired_ = std::make_unique<umap_pairs::Reader>(vertices_, edges(),
        offsets_path, indices_, weights_, pair_budget,
        peer ? peer->paired_.get() : nullptr);
    }
  }

  bool paired() const { return static_cast<bool>(paired_); }
  double pair_workspace() const {
    return paired_ ? umap_pairs::Reader::workspace(vertices_, edges()) : 0;
  }
  double retain_pairs(std::uint64_t first, double budget, int workers = 0,
                      double limit = 0) {
    return paired_ ? paired_->retain(first, budget, workers, limit) : 0;
  }
#ifdef FASTEMBEDR_HAS_CUDA
  umap_pairs::Reader* pair_reader() { return paired_.get(); }
#endif
  void report_pair_plan(int requested, double ram) const {
    if (!paired_) return;
    Rcpp::Rcout << "  CUDA UMAP graph reader: " << paired_->workers()
                << " of " << requested << " workers, "
                << paired_->packed_bytes() << " packed bytes, "
                << static_cast<std::uint64_t>(ram) << " available bytes"
                << std::endl;
  }
  double pair_decode_workspace() const {
    return paired_ ? paired_->workspace_added() : 0;
  }
  void pair_stats(Rcpp::List& out) const {
    if (!paired_) return;
    out["pair_packed_bytes"] = static_cast<double>(paired_->packed_bytes());
    out["pair_decode_workspace_bytes"] = pair_decode_workspace();
    out["pair_decode_workers"] = static_cast<int>(paired_->workers());
    out["pair_edges_decoded"] = static_cast<double>(paired_->assembled());
    out["pair_edges_reused"] = static_cast<double>(paired_->replayed());
  }
  double retain_rows(std::uint64_t first, std::uint64_t last,
                     double budget) {
    if (!paired_) return 0;
    return paired_->retain_interval(offset(first), offset(last), budget);
  }
  void read_edges(std::uint64_t pos, std::uint64_t n, void* ids,
                  void* weights) {
    paired_->read(pos, n, ids, weights);
  }
  void read_offsets(std::uint64_t pos, std::uint64_t n, void* out) {
#ifdef FASTEMBEDR_HAS_CUDA
    offsets_.read_into(8 * pos, 8 * n, out);
#else
    std::memcpy(out, offsets_.read(8 * pos, 8 * n), 8 * n);
#endif
  }

  std::uint64_t vertices() const { return vertices_; }
  static constexpr std::size_t index_size() { return sizeof(Id); }
  std::size_t stored_index_size() const { return index_bytes_; }
  std::uint64_t edges() const { return edge_bytes_ / index_bytes_; }

  std::uint64_t offset(std::uint64_t row) {
    return read_u64(offsets_.read(checked_product(row, 8), 8));
  }

  std::uint64_t bounded_rows(std::uint64_t first,
                             std::uint64_t limit_rows,
                             std::uint64_t limit_edges,
                             bool allow_spanning_row = false,
                             const unsigned char** selected = nullptr) {
    const auto rows = std::min(limit_rows, vertices_ - first + 1);
    const auto* offsets = offsets_.read(
      checked_product(first - 1, 8), checked_product(rows + 1, 8));
    // Valid until the next read on offsets_. Reuse this exact window
    // when the caller immediately constructs row ends for the same tile.
    if (selected) *selected = offsets;
    const auto begin = read_u64(offsets);
    if (begin > edges()) Rcpp::stop("CSR graph has invalid offsets.");
    std::uint64_t previous = begin;
    std::uint64_t count = 0;
    for (std::uint64_t row = 1; row <= rows; ++row) {
      const auto current = read_u64(offsets + row * 8);
      if (current < previous || current > edges()) {
        Rcpp::stop("CSR graph has invalid offsets.");
      }
      if (current - begin > limit_edges) break;
      previous = current;
      count = row;
    }
    if (count == 0 && allow_spanning_row) return 1;
    if (count == 0) Rcpp::stop("CSR graph row exceeds edge budget.");
    return count;
  }

  template <typename Function>
  std::uint64_t visit(std::uint64_t first, std::uint64_t count,
                      Function consume, bool interrupt = true,
                      std::uint32_t tile_edges = 65536) {
    if (first < 1 || first > vertices_ || count < 1 ||
        count > vertices_ - first + 1) {
      Rcpp::stop("Invalid CSR graph row range.");
    }
    const auto* offsets = offsets_.read(
      checked_product(first - 1, 8), checked_product(count + 1, 8));
    const auto begin = read_u64(offsets);
    const auto end = read_u64(offsets + count * 8);
    if (end < begin || end > edges()) {
      Rcpp::stop("CSR graph has invalid offsets.");
    }
    const auto value_bytes = contracted_ ? 8 : 4;
    std::uint64_t max_degree = 0;
    for (std::uint64_t row = 0; row < count; ++row) {
      const auto row_begin = read_u64(offsets + row * 8);
      const auto row_end = read_u64(offsets + (row + 1) * 8);
      if (row_end < row_begin || row_end > end) {
        Rcpp::stop("CSR graph has invalid offsets.");
      }
      max_degree = std::max(max_degree, row_end - row_begin);
    }
    auto row_offset = [&](std::uint64_t index) {
      return read_u64(offsets + index * 8);
    };
    FastembedrCsrTileRow<decltype(row_offset)> cursor(count, row_offset);
    std::uint64_t row = 0;
    Id previous = 0;
    fastembedr_csr_edge_tiles(begin, end, tile_edges,
      [&](std::uint64_t block, std::uint32_t items) {
      const auto buffers = edge_buffers(block, items, value_bytes);
      const auto ids = buffers.first;
      const auto values = buffers.second;
      fastembedr_csr_row_fragments(cursor, row_offset, block, items,
        [&](std::uint32_t first_local, std::uint32_t length,
            std::uint64_t next_row) {
          if (next_row != row) previous = 0;
          row = next_row;
          for (std::uint32_t local = first_local;
               local < first_local + length; ++local) {
            const Id target = stored_id(ids, local);
            double weight = 0.0;
            if (contracted_) {
              std::memcpy(&weight, values + local * 8, 8);
            } else {
              float value = 0.0f;
              std::memcpy(&value, values + local * 4, 4);
              weight = value;
            }
            validate_edge(first + row, target, previous, weight);
            previous = target;
            consume(first + row, target, weight, block + local - begin);
          }
      });
      if (block + items < end && interrupt)
        Rcpp::checkUserInterrupt();
    });
    return max_degree;
  }

#ifdef FASTEMBEDR_HAS_CUDA
  void prepare_cuda_rows(int rows, int capacity) {
    offsets_.reserve_stream_bytes((static_cast<std::size_t>(rows) + 1) * 8);
    if (paired_) {
      pair_ids_.reserve(capacity);
      pair_bits_.reserve(capacity);
      return;
    }
    indices_.reserve_stream_bytes(
      checked_product(static_cast<std::uint64_t>(capacity), index_bytes_));
    if (index_bytes_ != sizeof(Id)) decoded_.reserve(capacity);
    weights_.reserve_stream_bytes(static_cast<std::size_t>(capacity) * 4);
  }

  template <bool count_eligible = false, bool validate_edges = true,
            typename Function>
  void visit_cuda_rows(std::uint64_t first, std::uint64_t count,
                       int capacity, int* row_ends, float min_weight,
                       Function consume, std::uint64_t cached_edges = 0,
                       bool device_decode = false,
                       const unsigned char* offsets = nullptr) {
    if (!offsets) offsets = offsets_.read(checked_product(first - 1, 8),
                                          checked_product(count + 1, 8));
    const auto begin = read_u64(offsets);
    const auto end = read_u64(offsets + count * 8);
    if (contracted_ || end < begin || end > edges() ||
        (count > 1 && end - begin > static_cast<std::uint64_t>(capacity))) {
      Rcpp::stop("CSR graph has invalid CUDA attraction offsets.");
    }
    std::uint64_t previous_row = 0;
    Id previous_target = 0;
    auto target_id = [](const unsigned char* ids, int edge) -> Id {
      const auto* source = ids + static_cast<std::size_t>(edge) * sizeof(Id);
      if constexpr (sizeof(Id) == 8) return read_u64(source);
      else return read_u32(source);
    };
    fastembedr_csr_edge_tiles(begin, end, capacity,
      [&](std::uint64_t block, std::uint32_t items) {
        const bool cached = umap_csr_cache_contains(cached_edges, block,
                                                    static_cast<int>(items));
        const unsigned char *ids = nullptr, *values = nullptr;
        if (!cached && !device_decode)
          std::tie(ids, values) = edge_buffers(block, items, 4);
        if (ids && index_bytes_ != sizeof(Id)) {
          decoded_.resize(items);
          for (std::uint32_t item = 0; item < items; ++item)
            decoded_[item] = stored_id(ids, item);
          ids = reinterpret_cast<const unsigned char*>(decoded_.data());
        }
        int start = 0;
        int eligible = 0;
        for (std::uint64_t row = 0; row < count; ++row) {
          const auto row_end = read_u64(offsets + (row + 1) * 8);
          if (row_end < block + start || row_end > end) {
            Rcpp::stop("CSR graph has invalid CUDA attraction offsets.");
          }
          const auto stop = static_cast<int>(
            std::min<std::uint64_t>(row_end - block, items));
          row_ends[row] = stop;
          if (previous_row != row) previous_target = 0;
          previous_row = row;
          // CUDA t-SNE checks each edge during attraction and uses this
          // boundary check to preserve ordering across fragments of a row.
          const int check_end = validate_edges ? stop :
            start + static_cast<int>(start < stop);
          for (int edge = start; ids && edge < check_end; ++edge) {
            const auto pos = static_cast<std::size_t>(edge) * 4;
            const auto target = target_id(ids, edge);
            float value;
            std::memcpy(&value, values + pos, 4);
            validate_edge(first + row, target, previous_target, value);
            previous_target = target;
            if constexpr (count_eligible) eligible += value >= min_weight;
          }
          if constexpr (!validate_edges) {
            if (ids && start < stop)
              previous_target = target_id(ids, stop - 1);
          }
          start = stop;
        }
        consume(ids, values, static_cast<int>(items), eligible, block);
        if (block + items < end) Rcpp::checkUserInterrupt();
      });
  }
#endif

 private:
  std::unique_ptr<umap_pairs::Reader> paired_;
  std::vector<std::uint32_t> pair_ids_, pair_bits_;
  std::pair<const unsigned char*, const unsigned char*> edge_buffers(
      std::uint64_t pos, std::uint32_t n, int bytes) {
    if (!paired_) return {
      indices_.read(checked_product(pos, index_bytes_),
                    checked_product(n, index_bytes_)),
      weights_.read(checked_product(pos, bytes), checked_product(n, bytes))};
    pair_ids_.resize(n);
    pair_bits_.resize(n);
    read_edges(pos, n, pair_ids_.data(), pair_bits_.data());
    return {reinterpret_cast<const unsigned char*>(pair_ids_.data()),
            reinterpret_cast<const unsigned char*>(pair_bits_.data())};
  }

  Id stored_id(const unsigned char* ids, std::size_t offset) const {
    const auto* position = ids + offset * index_bytes_;
    if (index_bytes_ == 4) return read_u32(position);
    const auto target = read_u64(position);
    if constexpr (sizeof(Id) == 4) {
      if (target > vertices_)
        Rcpp::stop("CSR graph has invalid targets or weights.");
    }
    return static_cast<Id>(target);
  }

  void validate_edge(std::uint64_t row, Id target, Id previous,
                     double weight) const {
    if (target <= previous || target > vertices_ ||
        (!contracted_ && target == row) ||
        !std::isfinite(weight) || weight < 0.0 ||
        (contracted_ && weight == 0.0) ||
        (!contracted_ && weight > 1.0)) {
      Rcpp::stop("CSR graph has invalid targets or weights.");
    }
  }

  std::uint64_t vertices_;
  const std::size_t index_bytes_;
  std::uint64_t edge_bytes_;
  bool contracted_;
  GraphFile offsets_;
  GraphFile indices_;
  GraphFile weights_;
#ifdef FASTEMBEDR_HAS_CUDA
  std::vector<Id> decoded_;
#endif
};

using CsrGraphSource = FixedCsrGraphSource<std::uint32_t, false>;

template <typename Function>
List with_csr_source(const std::string& offsets, const std::string& indices,
    const std::string& weights, double vertices, const std::string& access,
    Function use, bool preview = false) {
  return with_graph_encoding(indices, vertices, [&](auto id, auto wide) {
    FixedCsrGraphSource<decltype(id), decltype(wide)::value> graph(
      offsets, indices, weights, vertices, access);
    return use(graph, wide);
  }, preview);
}

template <typename Chunk, typename Fragment>
void visit_clustering_uploads(CsrGraphSource& graph,
    std::uint64_t n, std::uint64_t chunk_rows,
    std::uint64_t edge_budget, Chunk upload_chunk,
    Fragment upload_fragment, std::uint64_t range_first = 1,
    std::uint64_t range_last = 0,
    bool interrupt = true) {
  if (range_last == 0) range_last = n;
  if (range_first < 1 || range_first > range_last ||
      range_last > n) {
    Rcpp::stop("Invalid clustering upload row range.");
  }
  for (std::uint64_t first = range_first;
       first <= range_last;) {
    const auto rows = graph.bounded_rows(first, chunk_rows,
      edge_budget, true);
    const auto bounded = std::min(rows, range_last - first + 1);
    const auto degree = graph.offset(first) - graph.offset(first - 1);
    if (bounded == 1 && degree > edge_budget) {
      std::vector<int> col_idx;
      std::vector<float> weight;
      col_idx.reserve(static_cast<std::size_t>(edge_budget));
      weight.reserve(static_cast<std::size_t>(edge_budget));
      graph.visit(first, 1,
        [&](std::uint64_t, std::uint32_t target,
            double value, std::uint64_t) {
          if (col_idx.size() == edge_budget) {
            upload_fragment(col_idx, weight, first - 1, false);
            col_idx.clear();
            weight.clear();
          }
          col_idx.push_back(static_cast<int>(target - 1));
          weight.push_back(static_cast<float>(value));
        }, interrupt);
      upload_fragment(col_idx, weight, first - 1, true);
    } else {
      std::vector<int> row_ptr(bounded + 1, 0);
      std::vector<int> col_idx;
      std::vector<float> weight;
      graph.visit(first, bounded,
        [&](std::uint64_t source, std::uint32_t target,
            double value, std::uint64_t) {
          ++row_ptr[source - first + 1];
          col_idx.push_back(static_cast<int>(target - 1));
          weight.push_back(static_cast<float>(value));
        }, interrupt);
      std::partial_sum(row_ptr.begin(), row_ptr.end(), row_ptr.begin());
      upload_chunk(row_ptr, col_idx, weight, first - 1);
    }
    first += bounded;
    if (interrupt) Rcpp::checkUserInterrupt();
  }
}

#if defined(__unix__) || defined(__APPLE__)
template <typename T>
class MappedLouvainVector {
 public:
  MappedLouvainVector(const std::string& path, std::uint64_t count)
      : fd_(-1), data_(nullptr), bytes_(checked_product(count, sizeof(T))) {
    if (bytes_ > std::numeric_limits<std::size_t>::max() ||
        bytes_ > static_cast<std::uint64_t>(
          std::numeric_limits<off_t>::max())) {
      Rcpp::stop("Louvain state exceeds the mmap address range.");
    }
    fd_ = open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0666);
    if (fd_ < 0) Rcpp::stop("Cannot create Louvain state file: " + path);
    if (ftruncate(fd_, static_cast<off_t>(bytes_)) != 0) {
      close(fd_);
      fd_ = -1;
      Rcpp::stop("Cannot size Louvain state file: " + path);
    }
    void* address = mmap(nullptr, static_cast<std::size_t>(bytes_),
                         PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (address == MAP_FAILED) {
      close(fd_);
      fd_ = -1;
      Rcpp::stop("Cannot mmap Louvain state file: " + path);
    }
    data_ = static_cast<T*>(address);
  }

  ~MappedLouvainVector() {
    if (data_) munmap(data_, static_cast<std::size_t>(bytes_));
    if (fd_ >= 0) close(fd_);
  }

  T& operator[](std::uint64_t index) { return data_[index]; }

  void sync() {
    if (msync(data_, static_cast<std::size_t>(bytes_), MS_SYNC) != 0) {
      Rcpp::stop("Cannot flush Louvain membership file.");
    }
  }

 private:
  int fd_;
  T* data_;
  std::uint64_t bytes_;
};

class MassiveLouvainLevel {
 public:
  MassiveLouvainLevel(CsrGraphSource& graph, const std::string& output)
      : graph_(graph), n_(graph.vertices()),
        labels_(output + ".part", n_),
        counts_(output + ".counts.part", n_),
        volumes_(output + ".volumes.part", n_) {}

  void initialize(int chunk_rows, std::uint64_t edge_budget,
                  double resolution, const std::string& initial_path,
                  int initial_count) {
    std::unique_ptr<GraphFile> initial;
    if (!initial_path.empty()) {
      if (initial_count < 1 || initial_count > n_) {
        Rcpp::stop("Invalid initial Louvain community count.");
      }
      initial = std::make_unique<GraphFile>(initial_path,
        checked_product(n_, 4), "mmap");
    }
    for (std::uint64_t row = 0; row < n_; ++row) {
      counts_[row] = 0;
      volumes_[row] = 0.0;
    }
    for (std::uint64_t row = 0; row < n_; ++row) {
      const auto label = initial ? read_u32(initial->read(
        checked_product(row, 4), 4)) :
        static_cast<std::uint32_t>(row + 1);
      if (label < 1 || label > static_cast<std::uint32_t>(
          initial ? initial_count : n_)) {
        Rcpp::stop("Initial Louvain label is out of range.");
      }
      labels_[row] = label;
      ++counts_[label - 1];
    }
    double internal = 0.0;
    scan_graph(chunk_rows, edge_budget,
      [&](std::uint64_t source, std::uint32_t target, double weight) {
        const auto label = labels_[source - 1];
        volumes_[label - 1] += weight;
        graph_volume_ += weight;
        if (source <= target && label == labels_[target - 1]) {
          internal += source == target ? weight / 2.0 : weight;
        }
      });
    if (!(graph_volume_ > 0.0)) {
      Rcpp::stop("Louvain requires positive graph edge weight.");
    }
    double penalty = 0.0;
    for (std::uint64_t row = 0; row < n_; ++row) {
      if (counts_[row] == 0) continue;
      const double fraction = volumes_[row] / graph_volume_;
      penalty += fraction * fraction;
    }
    initial_modularity_ = internal / (graph_volume_ / 2.0) -
      resolution * penalty;
  }

  void optimize(int max_passes, int chunk_rows,
                std::uint64_t edge_budget, double resolution,
                std::uint64_t seed, int n_threads) {
    std::mt19937_64 generator(seed);
    const double tolerance = louvain_move_tolerance(
      graph_volume_ / 2.0);
    for (int pass = 0; pass < max_passes; ++pass) {
      const int active_threads = pass == 0 ? 1 : n_threads;
      const auto moved = scan_pass(chunk_rows, edge_budget,
        resolution, tolerance, generator, active_threads);
      moves_ += moved;
      ++passes_;
      Rcpp::Rcout << "  Louvain pass " << passes_
                  << ": " << moved << " moves\n";
      if (moved == 0) break;
    }
  }

  double modularity(int chunk_rows, std::uint64_t edge_budget,
                    double resolution) {
    double penalty = 0.0;
    for (std::uint64_t row = 0; row < n_; ++row) {
      if (counts_[row] == 0) continue;
      const double fraction = volumes_[row] / graph_volume_;
      penalty += fraction * fraction;
    }
    double internal = 0.0;
    scan_graph(chunk_rows, edge_budget,
      [&](std::uint64_t source, std::uint32_t target, double weight) {
        if (source <= target && labels_[source - 1] ==
            labels_[target - 1]) {
          internal += source == target ? weight / 2.0 : weight;
        }
      });
    return internal / (graph_volume_ / 2.0) - resolution * penalty;
  }

  std::uint32_t compact() {
    std::uint32_t communities = 0;
    for (std::uint64_t row = 0; row < n_; ++row) {
      counts_[row] = counts_[row] > 0 ? ++communities : 0;
    }
    for (std::uint64_t row = 0; row < n_; ++row) {
      labels_[row] = counts_[labels_[row] - 1];
      if (labels_[row] == 0) Rcpp::stop("Louvain label compaction failed.");
    }
    labels_.sync();
    return communities;
  }

  double initial_modularity() const { return initial_modularity_; }
  double graph_volume() const { return graph_volume_; }
  std::uint64_t moves() const { return moves_; }
  int passes() const { return passes_; }
  int effective_workers() const { return effective_workers_; }

 private:
  template <typename Function>
  void scan_graph(int chunk_rows, std::uint64_t edge_budget,
                  Function consume) {
    for (std::uint64_t first = 1; first <= n_;) {
      const auto rows = graph_.bounded_rows(first, chunk_rows,
                                            edge_budget);
      graph_.visit(first, rows,
        [&](std::uint64_t source, std::uint32_t target, double weight,
            std::uint64_t) { consume(source, target, weight); });
      first += rows;
      Rcpp::checkUserInterrupt();
    }
  }

  std::uint32_t empty_label() {
    for (std::uint64_t checked = 0; checked < n_; ++checked) {
      const auto candidate = free_cursor_++ % n_;
      if (counts_[candidate] == 0) {
        return static_cast<std::uint32_t>(candidate + 1);
      }
    }
    Rcpp::stop("Louvain could not find an empty community label.");
    return 0;
  }

  bool move_row(std::uint64_t source, double degree,
                const std::unordered_map<std::uint32_t, double>& weights,
                double resolution, double tolerance) {
    if (!(degree > 0.0)) return false;
    const auto old = labels_[source - 1];
    const auto old_index = static_cast<std::uint64_t>(old - 1);
    if (counts_[old_index] == 0) {
      Rcpp::stop("Louvain community state is inconsistent.");
    }
    --counts_[old_index];
    volumes_[old_index] -= degree;
    if (counts_[old_index] == 0) volumes_[old_index] = 0.0;
    const auto found = weights.find(old);
    const double old_weight = found == weights.end() ? 0.0 :
      found->second;
    const double old_score = louvain_move_score(old_weight, degree,
      volumes_[old_index], graph_volume_, resolution);
    std::uint32_t best = old;
    double best_score = old_score;
    if (best_score < -tolerance && counts_[old_index] > 0) {
      best = 0;
      best_score = 0.0;
    }
    std::vector<std::uint32_t> candidates;
    candidates.reserve(weights.size());
    for (const auto& candidate : weights) {
      candidates.push_back(candidate.first);
    }
    std::sort(candidates.begin(), candidates.end());
    for (const auto label : candidates) {
      const auto index = static_cast<std::uint64_t>(label - 1);
      if (label == old || counts_[index] == 0) continue;
      const double score = louvain_move_score(weights.at(label),
        degree, volumes_[index], graph_volume_, resolution);
      if (score > best_score + tolerance) {
        best = label;
        best_score = score;
      }
    }
    if (best_score <= old_score + tolerance) best = old;
    if (best == 0) best = empty_label();
    const auto best_index = static_cast<std::uint64_t>(best - 1);
    ++counts_[best_index];
    volumes_[best_index] += degree;
    labels_[source - 1] = best;
    return best != old;
  }

  std::uint64_t scan_pass(int chunk_rows,
                          std::uint64_t edge_budget,
                          double resolution, double tolerance,
                          std::mt19937_64& generator, int n_threads) {
    std::uint64_t moves = 0;
    const auto blocks = (n_ - 1) / chunk_rows + 1;
    const auto offset = generator() % blocks;
    for (std::uint64_t block = 0; block < blocks; ++block) {
      const auto first = ((offset + block) % blocks) *
        chunk_rows + 1;
      const auto end = std::min(n_, first + chunk_rows - 1);
      moves += scan_segment(first, end, edge_budget,
        resolution, tolerance, generator, n_threads);
    }
    return moves;
  }

  struct PreparedRow {
    double degree = 0.0;
    std::unordered_map<std::uint32_t, double> weights;
    std::vector<std::uint32_t> neighbor_labels;
  };

  std::uint64_t scan_rows_parallel(
      std::uint64_t first,
      const std::vector<std::pair<std::uint32_t, double>>& edges,
      const std::vector<std::uint64_t>& row_ptr,
      const std::vector<std::uint32_t>& order,
      double resolution, double tolerance, int n_threads,
      std::uint64_t edge_budget) {
    std::uint64_t moves = 0;
    const auto scratch_edges = std::max<std::uint64_t>(1,
      std::min<std::uint64_t>(65536, edge_budget / 8));
    for (std::size_t begin = 0; begin < order.size();) {
      std::size_t end = begin;
      std::uint64_t used = 0;
      while (end < order.size()) {
        const auto row = order[end];
        const auto count = row_ptr[row + 1] - row_ptr[row];
        if (end > begin && used + count > scratch_edges) break;
        used += count;
        ++end;
      }
      const auto batch = end - begin;
      std::vector<PreparedRow> ready(batch);
      const auto workers = std::min<std::size_t>(batch, n_threads);
      effective_workers_ = std::max<int>(effective_workers_, workers);
      std::vector<std::exception_ptr> errors(workers);
      auto prepare = [&](std::size_t worker) {
        try {
          for (std::size_t item = worker; item < batch;
               item += workers) {
            const auto row = order[begin + item];
            const auto source = first + row;
            auto& state = ready[item];
            state.neighbor_labels.reserve(
              row_ptr[row + 1] - row_ptr[row]);
            state.weights.reserve(std::min<std::uint64_t>(64,
              row_ptr[row + 1] - row_ptr[row]));
            for (auto edge = row_ptr[row]; edge < row_ptr[row + 1];
                 ++edge) {
              const auto& neighbor = edges[edge];
              state.degree += neighbor.second;
              const auto label = neighbor.first == source ? 0u :
                labels_[neighbor.first - 1];
              state.neighbor_labels.push_back(label);
              if (label != 0) state.weights[label] += neighbor.second;
            }
          }
        } catch (...) {
          errors[worker] = std::current_exception();
        }
      };
      std::vector<std::thread> threads;
      for (std::size_t worker = 1; worker < workers; ++worker) {
        threads.emplace_back(prepare, worker);
      }
      prepare(0);
      for (auto& thread : threads) thread.join();
      for (const auto& error : errors) {
        if (error) std::rethrow_exception(error);
      }
      for (std::size_t item = 0; item < batch; ++item) {
        const auto row = order[begin + item];
        const auto source = first + row;
        auto& state = ready[item];
        bool stale = false;
        for (auto edge = row_ptr[row]; edge < row_ptr[row + 1];
             ++edge) {
          const auto& neighbor = edges[edge];
          const auto label = neighbor.first == source ? 0u :
            labels_[neighbor.first - 1];
          if (label != state.neighbor_labels[edge - row_ptr[row]]) {
            stale = true;
            break;
          }
        }
        if (stale) {
          state.weights.clear();
          for (auto edge = row_ptr[row]; edge < row_ptr[row + 1];
               ++edge) {
            const auto& neighbor = edges[edge];
            if (neighbor.first != source) {
              state.weights[labels_[neighbor.first - 1]] +=
                neighbor.second;
            }
          }
        }
        moves += move_row(source, state.degree, state.weights,
                          resolution, tolerance);
      }
      begin = end;
    }
    return moves;
  }

  std::uint64_t scan_segment(std::uint64_t first, std::uint64_t end,
                             std::uint64_t edge_budget,
                             double resolution, double tolerance,
                             std::mt19937_64& generator,
                             int n_threads) {
    std::uint64_t moves = 0;
    std::unordered_map<std::uint32_t, double> weights;
    std::vector<std::pair<std::uint32_t, double>> edges;
    std::vector<std::uint64_t> row_ptr;
    std::vector<std::uint32_t> order;
    while (first <= end) {
      const auto rows = graph_.bounded_rows(first,
        end - first + 1, edge_budget);
      edges.clear();
      row_ptr.assign(rows + 1, 0);
      graph_.visit(first, rows,
        [&](std::uint64_t source, std::uint32_t target, double weight,
            std::uint64_t) {
          edges.emplace_back(target, weight);
          ++row_ptr[source - first + 1];
        });
      std::partial_sum(row_ptr.begin(), row_ptr.end(), row_ptr.begin());
      order.resize(rows);
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin(), order.end(), generator);
      if (n_threads > 1) {
        moves += scan_rows_parallel(first, edges, row_ptr, order,
          resolution, tolerance, n_threads, edge_budget);
      } else for (const auto row : order) {
        weights.clear();
        double degree = 0.0;
        for (auto edge = row_ptr[row]; edge < row_ptr[row + 1]; ++edge) {
          const auto& neighbor = edges[edge];
          degree += neighbor.second;
          if (neighbor.first != first + row) {
            weights[labels_[neighbor.first - 1]] += neighbor.second;
          }
        }
        moves += move_row(first + row, degree, weights,
                          resolution, tolerance);
      }
      first += rows;
      Rcpp::checkUserInterrupt();
    }
    return moves;
  }

  CsrGraphSource& graph_;
  std::uint64_t n_;
  MappedLouvainVector<std::uint32_t> labels_;
  MappedLouvainVector<std::uint32_t> counts_;
  MappedLouvainVector<double> volumes_;
  double graph_volume_ = 0.0;
  double initial_modularity_ = 0.0;
  std::uint64_t moves_ = 0;
  std::uint64_t free_cursor_ = 0;
  int passes_ = 0;
  int effective_workers_ = 1;
};

class MassiveLeidenRefinement {
 public:
  MassiveLeidenRefinement(CsrGraphSource& graph,
                         const std::string& parent_path,
                         int parent_count, const std::string& output)
      : graph_(graph), n_(graph.vertices()),
        parent_count_(parent_count),
        parent_(parent_path, checked_product(n_, 4), "mmap"),
        labels_(output + ".part", n_),
        sizes_(output + ".sizes.part", n_),
        volumes_(output + ".volumes.part", n_),
        cuts_(output + ".cuts.part", n_),
        parent_volumes_(output + ".parent_volumes.part",
                        parent_count) {}

  void initialize(int chunk_rows, std::uint64_t edge_budget) {
    for (std::uint64_t row = 0; row < n_; ++row) {
      parent_at(row);
      labels_[row] = static_cast<std::uint32_t>(row + 1);
      sizes_[row] = 1;
      volumes_[row] = 0.0;
      cuts_[row] = 0.0;
    }
    for (int group = 0; group < parent_count_; ++group) {
      parent_volumes_[group] = 0.0;
    }
    for (std::uint64_t first = 1; first <= n_;) {
      const auto rows = graph_.bounded_rows(first, chunk_rows,
                                            edge_budget);
      graph_.visit(first, rows,
        [&](std::uint64_t source, std::uint32_t target,
            double weight, std::uint64_t) {
        const auto own_parent = parent_at(source - 1);
        volumes_[source - 1] += weight;
        parent_volumes_[own_parent - 1] += weight;
        graph_volume_ += weight;
        if (source != target && own_parent == parent_at(target - 1)) {
          cuts_[source - 1] += weight;
        }
      });
      first += rows;
      Rcpp::checkUserInterrupt();
    }
    if (!(graph_volume_ > 0.0)) {
      Rcpp::stop("Leiden requires positive graph edge weight.");
    }
  }

  void optimize(int chunk_rows, std::uint64_t edge_budget,
                double resolution, std::uint64_t seed,
                int n_threads) {
    std::mt19937_64 generator(seed);
    const auto blocks = (n_ - 1) / chunk_rows + 1;
    const auto offset = generator() % blocks;
    const double tolerance = 1e-12 *
      std::max(1.0, graph_volume_ / 2.0);
    for (std::uint64_t block = 0; block < blocks; ++block) {
      const auto first = ((offset + block) % blocks) *
        chunk_rows + 1;
      const auto end = std::min(n_, first + chunk_rows - 1);
      refine_segment(first, end, edge_budget, resolution,
                     tolerance, generator, n_threads);
      Rcpp::checkUserInterrupt();
    }
  }

  std::uint32_t compact(const std::string& mapping_path) {
    std::uint32_t groups = 0;
    for (std::uint64_t row = 0; row < n_; ++row) {
      sizes_[row] = sizes_[row] > 0 ? ++groups : 0;
    }
    MappedLouvainVector<std::uint32_t> mapping(mapping_path, groups);
    for (std::uint32_t group = 0; group < groups; ++group) {
      mapping[group] = 0;
    }
    for (std::uint64_t row = 0; row < n_; ++row) {
      const auto group = sizes_[labels_[row] - 1];
      if (group == 0) Rcpp::stop("Leiden label compaction failed.");
      labels_[row] = group;
      const auto parent_label = parent_at(row);
      if (mapping[group - 1] == 0) {
        mapping[group - 1] = parent_label;
      } else if (mapping[group - 1] != parent_label) {
        Rcpp::stop("Leiden refinement crossed a parent community.");
      }
    }
    labels_.sync();
    mapping.sync();
    return groups;
  }

  std::uint64_t moves() const { return moves_; }
  int effective_workers() const { return effective_workers_; }

 private:
  struct PreparedRow {
    std::unordered_map<std::uint32_t, double> weights;
    std::vector<std::uint32_t> touched;
    std::vector<std::uint32_t> neighbor_labels;
  };

  std::uint32_t parent_at(std::uint64_t row) {
    const auto label = read_u32(parent_.read(
      checked_product(row, 4), 4));
    if (label < 1 || label > static_cast<std::uint32_t>(parent_count_)) {
      Rcpp::stop("Leiden parent label is out of range.");
    }
    return label;
  }

  void prepare_row(
      std::uint64_t row,
      const std::vector<std::pair<std::uint32_t, double>>& edges,
      std::uint64_t begin, std::uint64_t end,
      PreparedRow& prepared) {
    const auto parent_id = parent_at(row - 1);
    prepared.neighbor_labels.reserve(end - begin);
    prepared.weights.reserve(std::min<std::uint64_t>(64,
      end - begin));
    for (auto edge = begin; edge < end; ++edge) {
      const auto& neighbor = edges[edge];
      if (neighbor.first == row ||
          parent_at(neighbor.first - 1) != parent_id) {
        prepared.neighbor_labels.push_back(0);
        continue;
      }
      const auto candidate = labels_[neighbor.first - 1];
      prepared.neighbor_labels.push_back(candidate);
      if (candidate == row) continue;
      if (prepared.weights.emplace(candidate, 0.0).second) {
        prepared.touched.push_back(candidate);
      }
      prepared.weights[candidate] += neighbor.second;
    }
  }

  void refine_row(std::uint64_t row,
                  const std::vector<std::pair<std::uint32_t, double>>& edges,
                  std::uint64_t begin, std::uint64_t end,
                  double resolution, double tolerance,
                  const PreparedRow* ready = nullptr) {
    if (sizes_[row - 1] != 1) return;
    const auto parent_id = parent_at(row - 1);
    const double degree = volumes_[row - 1];
    const double parent_volume = parent_volumes_[parent_id - 1];
    const double threshold = resolution * degree *
      (parent_volume - degree) / graph_volume_;
    if (cuts_[row - 1] + tolerance < threshold) return;
    bool stale = ready == nullptr;
    if (ready != nullptr) {
      for (auto edge = begin; edge < end; ++edge) {
        const auto candidate = ready->neighbor_labels[edge - begin];
        if (candidate != 0 &&
            labels_[edges[edge].first - 1] != candidate) {
          stale = true;
          break;
        }
      }
    }
    PreparedRow current;
    if (stale) prepare_row(row, edges, begin, end, current);
    const auto& prepared = stale ? current : *ready;
    std::uint32_t best = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (const auto candidate : prepared.touched) {
      const double candidate_volume = volumes_[candidate - 1];
      const double candidate_threshold = resolution * candidate_volume *
        (parent_volume - candidate_volume) / graph_volume_;
      if (cuts_[candidate - 1] + tolerance < candidate_threshold) {
        continue;
      }
      const double score = prepared.weights.at(candidate) - resolution *
        degree * candidate_volume / graph_volume_;
      if (score >= -tolerance && score > best_score + tolerance) {
        best = candidate;
        best_score = score;
      }
    }
    if (best == 0) return;
    labels_[row - 1] = best;
    ++sizes_[best - 1];
    sizes_[row - 1] = 0;
    volumes_[best - 1] += degree;
    volumes_[row - 1] = 0.0;
    cuts_[best - 1] += cuts_[row - 1] -
      2.0 * prepared.weights.at(best);
    cuts_[row - 1] = 0.0;
    ++moves_;
  }

  void refine_rows_parallel(
      std::uint64_t first,
      const std::vector<std::pair<std::uint32_t, double>>& edges,
      const std::vector<std::uint64_t>& row_ptr,
      const std::vector<std::uint32_t>& order,
      double resolution, double tolerance, int n_threads,
      std::uint64_t edge_budget) {
    const auto scratch_edges = std::max<std::uint64_t>(1,
      std::min<std::uint64_t>(65536, edge_budget / 8));
    for (std::size_t begin = 0; begin < order.size();) {
      std::size_t end = begin;
      std::uint64_t used = 0;
      while (end < order.size()) {
        const auto row = order[end];
        const auto count = row_ptr[row + 1] - row_ptr[row];
        if (end > begin && used + count > scratch_edges) break;
        used += count;
        ++end;
      }
      const auto batch = end - begin;
      std::vector<PreparedRow> ready(batch);
      const auto workers = std::min<std::size_t>(batch, n_threads);
      effective_workers_ = std::max<int>(effective_workers_, workers);
      std::vector<std::exception_ptr> errors(workers);
      auto prepare = [&](std::size_t worker) {
        try {
          for (std::size_t item = worker; item < batch;
               item += workers) {
            const auto row = order[begin + item];
            prepare_row(first + row, edges, row_ptr[row],
                        row_ptr[row + 1], ready[item]);
          }
        } catch (...) {
          errors[worker] = std::current_exception();
        }
      };
      std::vector<std::thread> threads;
      for (std::size_t worker = 1; worker < workers; ++worker) {
        threads.emplace_back(prepare, worker);
      }
      prepare(0);
      for (auto& thread : threads) thread.join();
      for (const auto& error : errors) {
        if (error) std::rethrow_exception(error);
      }
      for (std::size_t item = 0; item < batch; ++item) {
        const auto row = order[begin + item];
        refine_row(first + row, edges, row_ptr[row],
                   row_ptr[row + 1], resolution, tolerance,
                   &ready[item]);
      }
      begin = end;
    }
  }

  void refine_segment(std::uint64_t first, std::uint64_t end,
                      std::uint64_t edge_budget, double resolution,
                      double tolerance, std::mt19937_64& generator,
                      int n_threads) {
    std::vector<std::pair<std::uint32_t, double>> edges;
    std::vector<std::uint64_t> row_ptr;
    std::vector<std::uint32_t> order;
    while (first <= end) {
      const auto rows = graph_.bounded_rows(first,
        end - first + 1, edge_budget);
      edges.clear();
      row_ptr.assign(rows + 1, 0);
      graph_.visit(first, rows,
        [&](std::uint64_t source, std::uint32_t target,
            double weight, std::uint64_t) {
        edges.emplace_back(target, weight);
        ++row_ptr[source - first + 1];
      });
      std::partial_sum(row_ptr.begin(), row_ptr.end(), row_ptr.begin());
      order.resize(rows);
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin(), order.end(), generator);
      if (n_threads > 1) {
        refine_rows_parallel(first, edges, row_ptr, order,
          resolution, tolerance, n_threads, edge_budget);
      } else for (const auto offset : order) {
        refine_row(first + offset, edges, row_ptr[offset],
                   row_ptr[offset + 1], resolution, tolerance);
      }
      first += rows;
      Rcpp::checkUserInterrupt();
    }
  }

  CsrGraphSource& graph_;
  std::uint64_t n_;
  int parent_count_;
  GraphFile parent_;
  MappedLouvainVector<std::uint32_t> labels_;
  MappedLouvainVector<std::uint32_t> sizes_;
  MappedLouvainVector<double> volumes_;
  MappedLouvainVector<double> cuts_;
  MappedLouvainVector<double> parent_volumes_;
  double graph_volume_ = 0.0;
  std::uint64_t moves_ = 0;
  int effective_workers_ = 1;
};
#endif

void checkpoint_output(Float32Sink& sink, SEXP progress,
                       std::uint64_t rows) {
  if (progress == R_NilValue) return;
  sink.flush();
  Rcpp::Function callback(progress);
  callback(static_cast<double>(rows));
}

void report_graph_progress(const char* stage, std::uint64_t done,
                           std::uint64_t total, int& next_percent) {
  if (done * 100 < static_cast<std::uint64_t>(next_percent) * total) {
    return;
  }
  const int percent = static_cast<int>(done * 100 / total);
  Rcpp::Rcout << "  " << stage << ": " << percent << "%\n";
  next_percent = (percent / 10 + 1) * 10;
}

}  // namespace

void massive_csr_attraction(const std::string& offsets_path,
                            const std::string& indices_path,
                            const std::string& weights_path,
                            std::uint64_t n, const std::string& access,
                            const std::vector<float>& y, int dims,
                            float exaggeration, int n_threads,
                            std::vector<float>& grad) {
  if (n < 2 || (dims != 2 && dims != 3) ||
      y.size() != checked_product(n, dims) || grad.size() != y.size() ||
      !std::isfinite(exaggeration) || exaggeration <= 0.0f ||
      n_threads < 1) {
    Rcpp::stop("Invalid massive t-SNE attraction buffers.");
  }
  const int threads = static_cast<int>(std::min<std::uint64_t>(n, n_threads));
  std::vector<std::exception_ptr> errors(threads);
  with_graph_encoding(indices_path, n, [&](auto id, auto wide) {
    parallel_rows(n, threads,
      [&](std::uint64_t begin, std::uint64_t end, int worker) {
        try {
          FixedCsrGraphSource<decltype(id), decltype(wide)::value> graph(
            offsets_path, indices_path, weights_path, n, access);
          for (std::uint64_t first = begin + 1; first <= end;) {
            const auto count = std::min(graph.bounded_rows(
              first, 8192, 1000000, true), end - first + 1);
            graph.visit(first, count,
              [&](std::uint64_t source, auto target,
                  double weight, std::uint64_t) {
                const auto from = static_cast<std::size_t>(source - 1) * dims;
                const auto to = static_cast<std::size_t>(target - 1) * dims;
                float difference[3] = {0.0f, 0.0f, 0.0f};
                float squared = 0.0f;
                for (int axis = 0; axis < dims; ++axis) {
                  difference[axis] = y[from + axis] - y[to + axis];
                  squared = tsne_add_product(
                    squared, difference[axis], difference[axis]);
                }
                const float factor = exaggeration *
                  static_cast<float>(weight) / (1.0f + squared);
                for (int axis = 0; axis < dims; ++axis) {
                  grad[from + axis] = tsne_add_product(
                    grad[from + axis], factor, difference[axis]);
                }
              }, false);
            first += count;
          }
        } catch (...) {
          errors[worker] = std::current_exception();
        }
    });
  });
  for (const auto& error : errors) {
    if (error) std::rethrow_exception(error);
  }
}


// [[Rcpp::export]]
List massive_file_info_cpp(std::string path,
                           std::string format,
                           double rows,
                           double columns) {
  const auto info = inspect_file(path, format, rows, columns);
  return List::create(
    Rcpp::Named("nrow") = static_cast<double>(info.rows),
    Rcpp::Named("ncol") = static_cast<double>(info.columns),
    Rcpp::Named("bytes") = static_cast<double>(info.bytes),
    Rcpp::Named("offset_bytes") = static_cast<double>(info.offset),
    Rcpp::Named("stamp") = file_stamp(path)
  );
}

// [[Rcpp::export]]
double massive_disk_available_cpp(std::string output) {
  std::error_code error;
  const auto parent = std::filesystem::path(output).parent_path();
  const auto space = std::filesystem::space(parent, error);
  if (error) Rcpp::stop("Cannot inspect output disk capacity.");
  return static_cast<double>(space.available);
}

// [[Rcpp::export]]
List massive_graph_modularity_cpp(std::string offsets_path,
                                  std::string indices_path,
                                  std::string weights_path,
                                  std::string membership_path,
                                  double n_vertices,
                                  int n_communities,
                                  double resolution,
                                  int chunk_rows,
                                  double edge_budget,
                                  bool connectivity,
                                  bool contracted = false) {
  if (n_communities < 1 || !std::isfinite(resolution) ||
      resolution <= 0.0 || chunk_rows < 1) {
    Rcpp::stop("Invalid massive modularity controls.");
  }
  const auto maximum = whole_number(edge_budget, "edge_budget");
  if (maximum < 1) Rcpp::stop("Modularity edge budget is empty.");
  CsrGraphSource graph(offsets_path, indices_path, weights_path,
                       n_vertices, "stream", contracted);
  if (connectivity && graph.vertices() > INT_MAX) {
    Rcpp::stop("Connectivity audit exceeds the vertex-ID limit.");
  }
  GraphFile labels(membership_path,
                   checked_product(graph.vertices(), 4), "mmap");
  std::vector<std::uint32_t> parent;
  std::vector<std::uint32_t> size;
  if (connectivity) {
    parent.resize(graph.vertices());
    std::iota(parent.begin(), parent.end(), 0u);
    size.assign(graph.vertices(), 1u);
  }
  auto root_of = [&](std::uint32_t row) {
    while (parent[row] != row) {
      parent[row] = parent[parent[row]];
      row = parent[row];
    }
    return row;
  };
  auto label_at = [&](std::uint64_t row) {
    const auto label = read_u32(labels.read(
      checked_product(row - 1, 4), 4));
    if (label < 1 || label > static_cast<std::uint32_t>(n_communities)) {
      Rcpp::stop("Cluster label exceeds `n_communities`.");
    }
    return static_cast<std::size_t>(label - 1);
  };
  for (std::uint64_t row = 1; row <= graph.vertices(); ++row) {
    label_at(row);
    if (row % 65536 == 0) Rcpp::checkUserInterrupt();
  }
  std::vector<double> volume(n_communities, 0.0);
  std::vector<double> internal(n_communities, 0.0);
  double total = 0.0;
  std::uint64_t pairs = 0;
  int next_percent = 10;
  for (std::uint64_t first = 1; first <= graph.vertices();) {
    const auto rows = graph.bounded_rows(first, chunk_rows,
      maximum, true);
    graph.visit(first, rows,
      [&](std::uint64_t source, std::uint32_t target,
          double weight, std::uint64_t) {
      if (source > target) return;
      const auto left = label_at(source);
      if (source == target) {
        volume[left] += weight;
        internal[left] += weight / 2.0;
        total += weight / 2.0;
        ++pairs;
        return;
      }
      const auto right = label_at(target);
      volume[left] += weight;
      volume[right] += weight;
      if (left == right) internal[left] += weight;
      if (connectivity && left == right) {
        auto a = root_of(static_cast<std::uint32_t>(source - 1));
        auto b = root_of(target - 1);
        if (a != b) {
          if (size[a] < size[b]) std::swap(a, b);
          parent[b] = a;
          size[a] += size[b];
        }
      }
      total += weight;
      ++pairs;
    });
    first += rows;
    report_graph_progress("Graph modularity", first - 1,
                          graph.vertices(), next_percent);
    Rcpp::checkUserInterrupt();
  }
  double score = NA_REAL;
  double inside = 0.0;
  if (total > 0.0) {
    score = 0.0;
    for (int community = 0; community < n_communities; ++community) {
      const auto index = static_cast<std::size_t>(community);
      const double fraction = volume[index] / (2.0 * total);
      inside += internal[index];
      score += internal[index] / total - resolution * fraction * fraction;
    }
  }
  int disconnected = NA_INTEGER;
  double component_count = NA_REAL;
  if (connectivity) {
    std::vector<int> per_label(n_communities, 0);
    component_count = 0;
    for (std::uint64_t row = 0; row < graph.vertices(); ++row) {
      const auto root = root_of(static_cast<std::uint32_t>(row));
      if (size[root] != 0) {
        ++per_label[label_at(row + 1)];
        ++component_count;
        size[root] = 0;
      }
      if (row % 65536 == 0) Rcpp::checkUserInterrupt();
    }
    disconnected = static_cast<int>(std::count_if(
      per_label.begin(), per_label.end(),
      [](int count) { return count > 1; }));
  }
  return List::create(
    Rcpp::Named("modularity") = score,
    Rcpp::Named("internal_weight") = inside,
    Rcpp::Named("total_edge_weight") = total,
    Rcpp::Named("n_edge_pairs") = static_cast<double>(pairs),
    Rcpp::Named("n_communities") = n_communities,
    Rcpp::Named("connectivity_audited") = connectivity,
    Rcpp::Named("disconnected_communities") = disconnected,
    Rcpp::Named("n_components") = component_count,
    Rcpp::Named("backend") = "cpu"
  );
}

// [[Rcpp::export]]
List massive_louvain_level_cpp(std::string offsets_path,
                               std::string indices_path,
                               std::string weights_path,
                               double n_vertices,
                               std::string output,
                               int max_passes,
                               double resolution,
                               int chunk_rows,
                               double edge_budget,
                               int seed,
                               bool contracted,
                               std::string initial_path = "",
                               int initial_count = 0,
                               int n_threads = 1) {
#if defined(__unix__) || defined(__APPLE__)
  if (max_passes < 1 || chunk_rows < 1 || seed < 0 ||
      n_threads < 1 || n_threads > 32 ||
      !std::isfinite(resolution) || resolution <= 0) {
    Rcpp::stop("Invalid massive Louvain controls.");
  }
  const auto maximum = whole_number(edge_budget, "edge_budget");
  if (maximum < 1) Rcpp::stop("Louvain edge budget is empty.");
  CsrGraphSource graph(offsets_path, indices_path, weights_path,
                       n_vertices, "stream", contracted);
  std::vector<std::string> inputs = {
    offsets_path, indices_path, weights_path};
  if (!initial_path.empty()) inputs.push_back(initial_path);
  std::vector<std::string> input_stamps;
  std::vector<std::uint64_t> input_sizes;
  for (const auto& path : inputs) {
    input_stamps.push_back(file_stamp(path));
    input_sizes.push_back(std::filesystem::file_size(path));
  }
  const std::string part = output + ".part";
  const std::string counts = output + ".counts.part";
  const std::string volumes = output + ".volumes.part";
  if (std::filesystem::exists(output) ||
      std::filesystem::exists(part) ||
      std::filesystem::exists(counts) ||
      std::filesystem::exists(volumes)) {
    Rcpp::stop("Louvain output or partial state already exists.");
  }
  double initial = 0.0;
  double final = 0.0;
  std::uint64_t moves = 0;
  int passes = 0;
  int effective_workers = 1;
  std::uint32_t communities = 0;
  double total_edge_weight = 0.0;
  {
    MassiveLouvainLevel level(graph, output);
    level.initialize(chunk_rows, maximum, resolution,
                     initial_path, initial_count);
    level.optimize(max_passes, chunk_rows, maximum, resolution,
                   static_cast<std::uint64_t>(seed), n_threads);
    initial = level.initial_modularity();
    final = level.modularity(chunk_rows, maximum, resolution);
    if (final < initial - 1e-7) {
      Rcpp::stop("Louvain local moves reduced modularity.");
    }
    communities = level.compact();
    moves = level.moves();
    passes = level.passes();
    effective_workers = level.effective_workers();
    total_edge_weight = level.graph_volume() / 2.0;
  }
  if (std::filesystem::exists(output)) {
    Rcpp::stop("Louvain output appeared during computation.");
  }
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    std::error_code inspect_error;
    const auto size = std::filesystem::file_size(inputs[index],
                                                inspect_error);
    if (inspect_error || size != input_sizes[index] ||
        file_stamp(inputs[index]) != input_stamps[index]) {
      Rcpp::stop("Massive graph files changed during Louvain.");
    }
  }
  std::error_code error;
  std::filesystem::rename(part, output, error);
  if (error) Rcpp::stop("Cannot finalize Louvain labels: " +
                        error.message());
  std::filesystem::remove(counts, error);
  if (error) Rcpp::warning("Louvain counts file was retained.");
  error.clear();
  std::filesystem::remove(volumes, error);
  if (error) Rcpp::warning("Louvain volumes file was retained.");
  return List::create(
    Rcpp::Named("membership_path") = output,
    Rcpp::Named("n_vertices") = static_cast<double>(graph.vertices()),
    Rcpp::Named("n_communities") = static_cast<int>(communities),
    Rcpp::Named("modularity_initial") = initial,
    Rcpp::Named("modularity_final") = final,
    Rcpp::Named("total_edge_weight") = total_edge_weight,
    Rcpp::Named("moves") = static_cast<double>(moves),
    Rcpp::Named("passes") = passes,
    Rcpp::Named("scan_order") = "cyclic_blocks_shuffled_rows",
    Rcpp::Named("initial_partition") = !initial_path.empty(),
    Rcpp::Named("cpu_workers") = n_threads,
    Rcpp::Named("cpu_workers_effective") = effective_workers,
    Rcpp::Named("parallel_stage") = effective_workers > 1 ?
      "row_candidate_preparation" : "none",
    Rcpp::Named("backend") = "cpu"
  );
#else
  Rcpp::stop("Massive Louvain requires POSIX memory mapping.");
#endif
}

// [[Rcpp::export]]
List massive_louvain_metal_level_cpp(std::string offsets_path,
                                    std::string indices_path,
                                    std::string weights_path,
                                    double n_vertices,
                                    std::string output,
                                    int max_passes,
                                    double resolution,
                                    int chunk_rows,
                                    double edge_budget,
                                    int seed,
                                    bool contracted = false,
                                    std::string initial_path = "",
                                    int initial_count = 0) {
#if defined(HAVE_METAL) && defined(__APPLE__)
  if (max_passes < 1 || chunk_rows < 1 || seed < 0 ||
      !std::isfinite(resolution) || resolution <= 0) {
    Rcpp::stop("Invalid Metal Louvain controls.");
  }
  const auto maximum = whole_number(edge_budget, "edge_budget");
  if (maximum < 1 || maximum > INT_MAX) {
    Rcpp::stop("Metal Louvain edge budget exceeds int32 offsets.");
  }
  CsrGraphSource graph(offsets_path, indices_path, weights_path,
                       n_vertices, "stream", contracted);
  const auto n = graph.vertices();
  std::vector<std::string> inputs = {
    offsets_path, indices_path, weights_path};
  if (!initial_path.empty()) inputs.push_back(initial_path);
  std::vector<std::string> stamps;
  std::vector<std::uint64_t> sizes;
  for (const auto& path : inputs) {
    stamps.push_back(file_stamp(path));
    sizes.push_back(std::filesystem::file_size(path));
  }
  const std::string part = output + ".part";
  if (std::filesystem::exists(output) || std::filesystem::exists(part)) {
    Rcpp::stop("Metal Louvain output already exists.");
  }

  std::vector<float> degree(n, 0.0f);
  std::vector<int> initial(n);
  if (!initial_path.empty()) {
    if (initial_count < 1 || static_cast<std::uint64_t>(initial_count) > n) {
      Rcpp::stop("Invalid initial Metal Louvain community count.");
    }
    GraphFile saved(initial_path, checked_product(n, 4), "mmap");
    for (std::uint64_t u = 0; u < n; ++u) {
      const auto label = read_u32(saved.read(checked_product(u, 4), 4));
      if (label < 1 || label > static_cast<std::uint32_t>(initial_count)) {
        Rcpp::stop("Initial Metal Louvain label is out of range.");
      }
      initial[u] = static_cast<int>(label - 1);
    }
  } else {
    std::iota(initial.begin(), initial.end(), 0);
  }
  double volume = 0.0;
  double initial_internal = 0.0;
  std::vector<double> initial_volume(n, 0.0);
  for (std::uint64_t first = 1; first <= n;) {
    const auto rows = graph.bounded_rows(first, chunk_rows,
      maximum, true);
    graph.visit(first, rows,
      [&](std::uint64_t source, std::uint32_t target, double weight,
          std::uint64_t) {
        degree[source - 1] += static_cast<float>(weight);
        initial_volume[initial[source - 1]] += weight;
        if (source <= target &&
            initial[source - 1] == initial[target - 1]) {
          initial_internal += source == target ? weight / 2.0 : weight;
        }
        volume += weight;
      });
    first += rows;
    Rcpp::checkUserInterrupt();
  }
  if (!(volume > 0.0) || volume > FLT_MAX) {
    Rcpp::stop("Metal Louvain graph volume is invalid.");
  }
  double initial_modularity = initial_internal / (volume / 2.0);
  for (double value : initial_volume) {
    const double fraction = value / volume;
    initial_modularity -= resolution * fraction * fraction;
  }
  initial_volume.clear();
  initial_volume.shrink_to_fit();
  std::unique_ptr<void, decltype(&graph_stream_metal_destroy)> handle(
    graph_stream_metal_create(degree, initial,
      static_cast<float>(volume), static_cast<float>(resolution),
      static_cast<std::uint64_t>(seed)), graph_stream_metal_destroy);
  std::uint64_t moves = 0;
  int passes = 0;
  for (int pass = 0; pass < max_passes; ++pass) {
    graph_stream_metal_begin_pass(handle.get(), pass);
    visit_clustering_uploads(graph, n, chunk_rows, maximum,
      [&](const std::vector<int>& row, const std::vector<int>& col,
          const std::vector<float>& weight, std::uint64_t first) {
        graph_stream_metal_chunk(handle.get(), row, col, weight,
          static_cast<std::uint32_t>(first));
      },
      [&](const std::vector<int>& col, const std::vector<float>& weight,
          std::uint64_t first, bool last) {
        graph_stream_metal_fragment(handle.get(), col, weight,
          static_cast<std::uint32_t>(first), last);
      });
    const auto moved = graph_stream_metal_end_pass(handle.get());
    moves += moved;
    ++passes;
    if (moved == 0) break;
  }
  auto labels = graph_stream_metal_labels(handle.get());
  auto counts = graph_stream_metal_counts(handle.get());
  handle.reset();
  std::vector<std::uint32_t> compact(n, 0);
  std::uint32_t communities = 0;
  for (std::uint64_t u = 0; u < n; ++u) {
    if (counts[u] > 0) compact[u] = ++communities;
  }
  {
    MappedLouvainVector<std::uint32_t> result(part, n);
    for (std::uint64_t u = 0; u < n; ++u) {
      const int label = labels[u];
      if (label < 0 || static_cast<std::uint64_t>(label) >= n ||
          compact[label] == 0) {
        Rcpp::stop("Metal Louvain labels are inconsistent.");
      }
      result[u] = compact[label];
    }
    result.sync();
  }
  std::vector<double> final_volume(n, 0.0);
  double final_internal = 0.0;
  for (std::uint64_t first = 1; first <= n;) {
    const auto rows = graph.bounded_rows(first, chunk_rows,
      maximum, true);
    graph.visit(first, rows,
      [&](std::uint64_t source, std::uint32_t target,
          double weight, std::uint64_t) {
        const auto left = labels[source - 1];
        final_volume[left] += weight;
        if (source <= target && left == labels[target - 1]) {
          final_internal += source == target ? weight / 2.0 : weight;
        }
      });
    first += rows;
    Rcpp::checkUserInterrupt();
  }
  double final = final_internal / (volume / 2.0);
  for (double value : final_volume) {
    const double fraction = value / volume;
    final -= resolution * fraction * fraction;
  }
  if (!std::isfinite(final) || final < initial_modularity - 1e-7) {
    Rcpp::stop("Metal Louvain local moves reduced modularity.");
  }
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    std::error_code error;
    const auto size = std::filesystem::file_size(inputs[i], error);
    if (error || size != sizes[i] || file_stamp(inputs[i]) != stamps[i]) {
      Rcpp::stop("Massive graph files changed during Metal Louvain.");
    }
  }
  std::error_code error;
  std::filesystem::rename(part, output, error);
  if (error) Rcpp::stop("Cannot finalize Metal Louvain labels: " +
                        error.message());
  return List::create(
    Rcpp::Named("membership_path") = output,
    Rcpp::Named("n_vertices") = static_cast<double>(n),
    Rcpp::Named("n_communities") = static_cast<int>(communities),
    Rcpp::Named("modularity_initial") = initial_modularity,
    Rcpp::Named("modularity_final") = final,
    Rcpp::Named("total_edge_weight") = volume / 2.0,
    Rcpp::Named("moves") = static_cast<double>(moves),
    Rcpp::Named("passes") = passes,
    Rcpp::Named("scan_order") = "metal_streamed_blocks_color_phases",
    Rcpp::Named("initial_partition") = !initial_path.empty(),
    Rcpp::Named("backend") = "metal",
    Rcpp::Named("objective_audit_backend") = "cpu");
#else
  Rcpp::stop("Metal streaming Louvain requires macOS Metal.");
#endif
}

#ifdef FASTEMBEDR_HAS_CUDA
void finalize_cuda_labels_no_replace(const std::string& part,
    const std::string& output) {
  std::error_code error;
  std::filesystem::create_hard_link(part, output, error);
  if (error) {
    Rcpp::stop("Cannot finalize CUDA labels without replacing an "
               "existing output: " + error.message());
  }
  std::filesystem::remove(part, error);
  if (error) Rcpp::warning("Completed CUDA label part was retained.");
}

double coordinated_stream_modularity(CsrGraphSource& graph,
    const std::vector<int>& labels,
    double total,
    double resolution, int chunk_rows,
    std::uint64_t edge_budget) {
  std::vector<double> volume(labels.size(), 0.0);
  double inside = 0.0;
  for (std::uint64_t first = 1; first <= graph.vertices();) {
    const auto rows = graph.bounded_rows(first, chunk_rows,
      edge_budget, true);
    graph.visit(first, rows,
      [&](std::uint64_t source, std::uint32_t target,
          double weight, std::uint64_t) {
        volume[labels[source - 1]] += weight;
        if (labels[source - 1] == labels[target - 1]) {
          inside += weight;
        }
      });
    first += rows;
    Rcpp::checkUserInterrupt();
  }
  double quality = inside / total;
  for (double value : volume) {
    const double share = value / total;
    quality -= resolution * share * share;
  }
  return quality;
}

void coordinated_stream_totals(const std::vector<int>& labels,
    const std::vector<float>& degree,
    std::vector<float>& volume, std::vector<int>& count) {
  std::fill(volume.begin(), volume.end(), 0.0f);
  std::fill(count.begin(), count.end(), 0);
  for (std::size_t u = 0; u < labels.size(); ++u) {
    const int label = labels[u];
    if (label < 0 || static_cast<std::size_t>(label) >= labels.size()) {
      Rcpp::stop("Invalid coordinated CUDA label.");
    }
    volume[label] += degree[u];
    ++count[label];
  }
}

struct CoordinatedStreamWorker {
  int device;
  std::uint64_t first;
  std::uint64_t last;
  void* session = nullptr;
  std::unique_ptr<CsrGraphSource> graph;
  std::exception_ptr failure;
  ~CoordinatedStreamWorker() {
    if (session != nullptr) {
      if (!fastembedr_massive_cuda_select_device(device)) {
        graph_stream_cuda_destroy(session);
      }
    }
  }
};

void coordinated_stream_propose(CoordinatedStreamWorker* worker,
    const std::vector<int>& labels, std::vector<int>* proposed,
    std::uint64_t chunk_rows, std::uint64_t edge_budget) {
  try {
    if (fastembedr_massive_cuda_select_device(worker->device)) {
      throw std::runtime_error("Cannot select coordinated CUDA GPU.");
    }
    visit_clustering_uploads(*worker->graph, labels.size(),
      chunk_rows, edge_budget,
      [&](const std::vector<int>& row,
          const std::vector<int>& col,
          const std::vector<float>& weight, std::uint64_t first) {
        const auto moves = graph_stream_cuda_propose_chunk(
          worker->session, row, col, weight,
          static_cast<int>(first));
        std::copy(moves.begin(), moves.end(),
          proposed->begin() + first);
      },
      [&](const std::vector<int>& col,
          const std::vector<float>& weight,
          std::uint64_t row, bool last) {
        const int move = graph_stream_cuda_propose_fragment(
          worker->session, col, weight,
          static_cast<int>(row), last);
        if (last) (*proposed)[row] = move;
      }, worker->first + 1, worker->last, false);
  } catch (...) {
    worker->failure = std::current_exception();
  }
}

fastembedr_graph_accel::Graph load_native_resident_csr(
    CsrGraphSource& source, int chunk_rows,
    std::uint64_t edge_budget, double memory_limit) {
  namespace accel = fastembedr_graph_accel;
  const auto n = source.vertices();
  const auto edges = source.edges();
  const double required = 128.0 * n + 64.0 * edges +
    512.0 * 1024 * 1024;
  if (n > INT_MAX || edges > SIZE_MAX / 64 ||
      !std::isfinite(memory_limit) ||
      required > 0.7 * memory_limit) {
    Rcpp::stop("Native resident CSR exceeds host memory admission.");
  }
  accel::Graph graph;
  graph.n = static_cast<int>(n);
  graph.col_idx.resize(edges);
  graph.weight.resize(edges);
  graph.degree.assign(n, 0.0f);
  if (edges > INT32_MAX) graph.row_ptr_wide.resize(n + 1);
  else graph.row_ptr.resize(n + 1);
  for (std::uint64_t row = 0; row <= n; ++row) {
    const auto offset = source.offset(row);
    if (edges > INT32_MAX) graph.row_ptr_wide[row] = offset;
    else graph.row_ptr[row] = static_cast<int>(offset);
  }
  graph.edges.reserve(edges / 2 + n);
  for (std::uint64_t first = 1; first <= n;) {
    const auto rows = source.bounded_rows(first, chunk_rows,
      edge_budget, true);
    source.visit(first, rows,
      [&](std::uint64_t from, std::uint32_t to,
          double value, std::uint64_t local) {
        const auto pos = graph.offset(first - 1) + local;
        const float weight = static_cast<float>(value);
        graph.col_idx[pos] = static_cast<int>(to - 1);
        graph.weight[pos] = weight;
        graph.degree[from - 1] += weight;
        if (from <= to) {
          const float half = from == to ? 0.5f : 1.0f;
          graph.edges.push_back(accel::Edge{
            static_cast<int>(from - 1),
            static_cast<int>(to - 1), weight * half});
          graph.total_edge_weight += value * half;
        }
      });
    first += rows;
    Rcpp::checkUserInterrupt();
  }
  graph.volume = static_cast<float>(
    2.0 * graph.total_edge_weight);
  if (!(graph.volume > 0.0f) ||
      !std::isfinite(graph.volume)) {
    Rcpp::stop("Native resident graph volume is invalid.");
  }
  for (std::uint64_t row = 0; row < n; ++row) {
    for (auto pos = graph.offset(row);
         pos < graph.offset(row + 1); ++pos) {
      const int target = graph.col_idx[pos];
      const auto begin = graph.col_idx.begin() +
        graph.offset(target);
      const auto end = graph.col_idx.begin() +
        graph.offset(target + 1);
      const auto reverse = std::lower_bound(begin, end,
        static_cast<int>(row));
      if (reverse == end || *reverse != static_cast<int>(row)) {
        Rcpp::stop("Native resident CSR is not symmetric.");
      }
      const auto opposite = graph.weight[
        graph.offset(target) + (reverse - begin)];
      if (std::abs(opposite - graph.weight[pos]) >
          1e-6f * std::max(1.0f, graph.weight[pos])) {
        Rcpp::stop("Native resident CSR weights are asymmetric.");
      }
    }
    if (row % 4096 == 0) Rcpp::checkUserInterrupt();
  }
  return graph;
}
#endif

// [[Rcpp::export]]
List massive_cluster_cuda_resident_csr_cpp(
    std::string offsets_path, std::string indices_path,
    std::string weights_path, double n_vertices,
    std::string output, std::string method,
    Rcpp::IntegerVector devices, int n_iterations,
    double resolution, int chunk_rows, double edge_budget,
    double memory_limit, int seed,
    bool contracted = false) {
#if defined(FASTEMBEDR_HAS_CUDA) && defined(__unix__)
  const auto budget = whole_number(edge_budget, "edge_budget");
  if (devices.size() < 2 || chunk_rows < 1 ||
      budget < 1 || budget > INT_MAX || seed < 0 ||
      (method != "louvain" && method != "leiden") ||
      std::filesystem::exists(output) ||
      std::filesystem::exists(output + ".part")) {
    Rcpp::stop("Invalid resident CUDA clustering controls.");
  }
  int available = 0;
  if (fastembedr_massive_cuda_device_count(&available)) {
    Rcpp::stop("Cannot inspect resident CUDA devices.");
  }
  std::vector<int> selected(devices.begin(), devices.end());
  std::vector<bool> seen(available, false);
  for (int device : selected) {
    if (device < 0 || device >= available || seen[device]) {
      Rcpp::stop("Resident CUDA GPUs must be distinct and visible.");
    }
    seen[device] = true;
  }
  CsrGraphSource source(offsets_path, indices_path,
    weights_path, n_vertices, "stream", contracted);
  const std::vector<std::string> paths = {
    offsets_path, indices_path, weights_path};
  std::vector<std::string> stamps;
  std::vector<std::uint64_t> sizes;
  for (const auto& path : paths) {
    stamps.push_back(file_stamp(path));
    sizes.push_back(std::filesystem::file_size(path));
  }
  const auto graph = load_native_resident_csr(source,
    chunk_rows, budget, memory_limit);
  if (selected.size() > static_cast<std::size_t>(graph.n)) {
    Rcpp::stop("Resident CUDA needs a row on each GPU.");
  }
  const auto move = [&](const fastembedr_graph_accel::Graph& level,
      const std::vector<int>& initial,
      const std::vector<int>* parent, int passes,
      float gamma, std::uint64_t run_seed,
      bool refinement) {
    return graph_local_move_cuda_devices_impl(level,
      initial, parent, passes, gamma, run_seed,
      refinement, selected);
  };
  auto result = fastembedr_graph_accel::cluster_graph(
    graph, method, resolution, n_iterations, 1,
    seed, "cuda", move);
  const auto membership = Rcpp::as<Rcpp::IntegerVector>(
    result["membership"]);
  if (membership.size() != graph.n) {
    Rcpp::stop("Native resident labels are incomplete.");
  }
  const std::string part = output + ".part";
  {
    MappedLouvainVector<std::uint32_t> labels(part, graph.n);
    for (int u = 0; u < graph.n; ++u) {
      if (membership[u] < 1 || membership[u] > graph.n) {
        Rcpp::stop("Native resident label is invalid.");
      }
      labels[u] = static_cast<std::uint32_t>(membership[u]);
    }
    labels.sync();
  }
  for (std::size_t i = 0; i < paths.size(); ++i) {
    std::error_code error;
    const auto size = std::filesystem::file_size(paths[i], error);
    if (error || size != sizes[i] ||
        file_stamp(paths[i]) != stamps[i]) {
      Rcpp::stop("Native resident graph changed during fitting.");
    }
  }
  finalize_cuda_labels_no_replace(part, output);
  result["membership"] = R_NilValue;
  result["membership_path"] = output;
  result["gpu_devices_used"] = devices;
  result["backend"] = "cuda_resident_multigpu_native";
  return result;
#else
  Rcpp::stop("Native resident multi-GPU clustering needs Linux CUDA.");
#endif
}

// [[Rcpp::export]]
List massive_louvain_cuda_devices_level_cpp(
    std::string offsets_path, std::string indices_path,
    std::string weights_path, double n_vertices,
    std::string output, Rcpp::IntegerVector devices,
    int max_passes, double resolution, int chunk_rows,
    double edge_budget, int seed, bool contracted = false,
    std::string initial_path = "", int initial_count = 0) {
#if defined(FASTEMBEDR_HAS_CUDA) && defined(__unix__)
  const auto budget = whole_number(edge_budget, "edge_budget");
  if (devices.size() < 2 || max_passes < 1 || chunk_rows < 1 ||
      budget < 1 || budget > INT_MAX || seed < 0 ||
      !std::isfinite(resolution) || resolution <= 0.0) {
    Rcpp::stop("Invalid coordinated CUDA clustering controls.");
  }
  CsrGraphSource graph(offsets_path, indices_path, weights_path,
    n_vertices, "stream", contracted);
  const auto n = graph.vertices();
  if (n > INT_MAX || devices.size() > n ||
      std::filesystem::exists(output) ||
      std::filesystem::exists(output + ".part")) {
    Rcpp::stop("Invalid coordinated CUDA graph or output.");
  }
  int available = 0;
  if (fastembedr_massive_cuda_device_count(&available)) {
    Rcpp::stop("Cannot inspect CUDA devices.");
  }
  std::vector<bool> seen(available, false);
  for (int device : devices) {
    if (device < 0 || device >= available || seen[device]) {
      Rcpp::stop("CUDA devices must be distinct and visible.");
    }
    seen[device] = true;
  }
  std::vector<std::string> paths = {
    offsets_path, indices_path, weights_path};
  if (!initial_path.empty()) paths.push_back(initial_path);
  std::vector<std::string> stamps;
  std::vector<std::uint64_t> sizes;
  for (const auto& path : paths) {
    stamps.push_back(file_stamp(path));
    sizes.push_back(std::filesystem::file_size(path));
  }
  std::vector<int> labels(n);
  if (initial_path.empty()) {
    std::iota(labels.begin(), labels.end(), 0);
  } else {
    if (initial_count < 1 || initial_count > static_cast<int>(n)) {
      Rcpp::stop("Invalid initial community count.");
    }
    GraphFile saved(initial_path, checked_product(n, 4), "mmap");
    for (std::uint64_t u = 0; u < n; ++u) {
      const auto value = read_u32(saved.read(u * 4, 4));
      if (value < 1 || value > static_cast<unsigned>(initial_count)) {
        Rcpp::stop("Initial CUDA label is out of range.");
      }
      labels[u] = static_cast<int>(value - 1);
    }
  }
  std::vector<float> degree(n, 0.0f);
  double total = 0.0;
  for (std::uint64_t first = 1; first <= n;) {
    const auto rows = graph.bounded_rows(first, chunk_rows,
      budget, true);
    graph.visit(first, rows,
      [&](std::uint64_t source, std::uint32_t,
          double weight, std::uint64_t) {
        degree[source - 1] += static_cast<float>(weight);
        total += weight;
      });
    first += rows;
    Rcpp::checkUserInterrupt();
  }
  if (!(total > 0.0) || total > FLT_MAX) {
    Rcpp::stop("Coordinated CUDA graph volume is invalid.");
  }
  const double initial_quality = coordinated_stream_modularity(
    graph, labels, total, resolution, chunk_rows, budget);
  std::vector<std::unique_ptr<CoordinatedStreamWorker>> workers;
  workers.reserve(devices.size());
  for (int i = 0; i < devices.size(); ++i) {
    auto worker = std::make_unique<CoordinatedStreamWorker>();
    worker->device = devices[i];
    worker->first = n * static_cast<std::uint64_t>(i) /
      devices.size();
    worker->last = n * static_cast<std::uint64_t>(i + 1) /
      devices.size();
    worker->graph = std::make_unique<CsrGraphSource>(
      offsets_path, indices_path, weights_path,
      n_vertices, "stream", contracted);
    if (fastembedr_massive_cuda_select_device(worker->device)) {
      Rcpp::stop("Cannot select coordinated CUDA GPU.");
    }
    worker->session = graph_stream_cuda_create(degree, labels,
      static_cast<float>(total), static_cast<float>(resolution),
      static_cast<std::uint64_t>(seed), chunk_rows,
      static_cast<int>(budget));
    if (graph_stream_cuda_device_id(worker->session) !=
        worker->device) {
      Rcpp::stop("Coordinated CUDA worker device mismatch.");
    }
    workers.emplace_back(std::move(worker));
  }
  std::vector<float> volume(n);
  std::vector<int> count(n);
  std::vector<int> proposed(n);
  std::uint64_t moves = 0;
  int passes = 0;
  for (int pass = 0; pass < max_passes; ++pass) {
    const auto previous = labels;
    const double prior = coordinated_stream_modularity(
      graph, labels, total, resolution,
      chunk_rows, budget);
    std::uint64_t pass_moves = 0;
    for (int color = 0; color < 8; ++color) {
      coordinated_stream_totals(labels, degree, volume, count);
      std::copy(labels.begin(), labels.end(), proposed.begin());
      for (auto& worker : workers) {
        if (fastembedr_massive_cuda_select_device(worker->device)) {
          Rcpp::stop("Cannot select coordinated CUDA GPU.");
        }
        graph_stream_cuda_begin_pass(worker->session, pass);
        graph_stream_cuda_set_color(worker->session, color);
        graph_stream_cuda_set_state(worker->session,
          labels, volume, count);
        worker->failure = nullptr;
      }
      std::vector<std::future<void>> tasks;
      tasks.reserve(workers.size());
      for (auto& worker : workers) {
        tasks.emplace_back(std::async(std::launch::async,
          coordinated_stream_propose,
          worker.get(), std::cref(labels), &proposed,
          static_cast<std::uint64_t>(chunk_rows), budget));
      }
      for (auto& task : tasks) task.get();
      for (const auto& worker : workers) {
        if (worker->failure) std::rethrow_exception(worker->failure);
      }
      for (std::size_t u = 0; u < n; ++u) {
        if (proposed[u] < 0 ||
            proposed[u] >= static_cast<int>(n)) {
          Rcpp::stop("Invalid coordinated CUDA proposal.");
        }
        pass_moves += proposed[u] != labels[u];
      }
      labels.swap(proposed);
      Rcpp::checkUserInterrupt();
    }
    ++passes;
    const double next = coordinated_stream_modularity(
      graph, labels, total, resolution,
      chunk_rows, budget);
    if (!std::isfinite(next) || next + 1e-9 < prior) {
      labels = previous;
      break;
    }
    moves += pass_moves;
    if (pass_moves == 0) break;
  }
  workers.clear();
  const std::string part = output + ".part";
  std::vector<std::uint32_t> compact(n, 0);
  std::uint32_t communities = 0;
  for (int label : labels) {
    if (compact[label] == 0) compact[label] = ++communities;
  }
  {
    MappedLouvainVector<std::uint32_t> result(part, n);
    for (std::uint64_t u = 0; u < n; ++u) {
      result[u] = compact[labels[u]];
    }
    result.sync();
  }
  auto audit = massive_graph_modularity_cpp(offsets_path,
    indices_path, weights_path, part, n_vertices,
    static_cast<int>(communities), resolution,
    chunk_rows, edge_budget, false, contracted);
  const double final = Rcpp::as<double>(audit["modularity"]);
  if (!std::isfinite(final) ||
      final < initial_quality - 1e-7) {
    Rcpp::stop("Coordinated CUDA clustering reduced modularity.");
  }
  for (std::size_t i = 0; i < paths.size(); ++i) {
    std::error_code error;
    const auto size = std::filesystem::file_size(paths[i], error);
    if (error || size != sizes[i] ||
        file_stamp(paths[i]) != stamps[i]) {
      Rcpp::stop("Coordinated CUDA graph changed during fitting.");
    }
  }
  finalize_cuda_labels_no_replace(part, output);
  return List::create(
    Rcpp::Named("membership_path") = output,
    Rcpp::Named("n_vertices") = static_cast<double>(n),
    Rcpp::Named("n_communities") =
      static_cast<int>(communities),
    Rcpp::Named("modularity_initial") = initial_quality,
    Rcpp::Named("modularity_final") = final,
    Rcpp::Named("total_edge_weight") = total / 2.0,
    Rcpp::Named("moves") = static_cast<double>(moves),
    Rcpp::Named("passes") = passes,
    Rcpp::Named("gpu_devices_used") = devices,
    Rcpp::Named("backend") = "cuda_streamed_multigpu_native",
    Rcpp::Named("initial_partition") =
      !initial_path.empty());
#else
  Rcpp::stop("Native multi-GPU streamed clustering needs Linux CUDA.");
#endif
}

// [[Rcpp::export]]
List massive_louvain_cuda_level_cpp(std::string offsets_path,
                                   std::string indices_path,
                                   std::string weights_path,
                                   double n_vertices,
                                   std::string output,
                                   int max_passes,
                                   double resolution,
                                   int chunk_rows,
                                   double edge_budget,
                                   int seed,
                                   bool contracted = false,
                                   std::string initial_path = "",
                                   int initial_count = 0) {
#if defined(FASTEMBEDR_HAS_CUDA) && defined(__unix__)
  if (max_passes < 1 || chunk_rows < 1 || seed < 0 ||
      !std::isfinite(resolution) || resolution <= 0) {
    Rcpp::stop("Invalid CUDA Louvain controls.");
  }
  const auto maximum = whole_number(edge_budget, "edge_budget");
  if (maximum < 1 || maximum > INT_MAX) {
    Rcpp::stop("CUDA Louvain edge budget exceeds int32 offsets.");
  }
  CsrGraphSource graph(offsets_path, indices_path, weights_path,
                       n_vertices, "stream", contracted);
  const auto n = graph.vertices();
  if (n < 2 || n > INT_MAX) {
    Rcpp::stop("CUDA streaming Louvain needs 2..2^31-1 vertices.");
  }
  const std::vector<std::string> inputs = {
    offsets_path, indices_path, weights_path};
  std::vector<std::string> paths = inputs;
  if (!initial_path.empty()) paths.push_back(initial_path);
  std::vector<std::string> stamps;
  std::vector<std::uint64_t> sizes;
  for (const auto& path : paths) {
    stamps.push_back(file_stamp(path));
    sizes.push_back(std::filesystem::file_size(path));
  }
  const std::string part = output + ".part";
  if (std::filesystem::exists(output) ||
      std::filesystem::exists(part)) {
    Rcpp::stop("CUDA Louvain output already exists.");
  }
  std::vector<int> initial(n);
  if (!initial_path.empty()) {
    if (initial_count < 1 || static_cast<std::uint64_t>(initial_count) > n) {
      Rcpp::stop("Invalid initial CUDA Louvain community count.");
    }
    GraphFile saved(initial_path, checked_product(n, 4), "mmap");
    for (std::uint64_t u = 0; u < n; ++u) {
      const auto label = read_u32(saved.read(checked_product(u, 4), 4));
      if (label < 1 || label > static_cast<std::uint32_t>(initial_count)) {
        Rcpp::stop("Initial CUDA Louvain label is out of range.");
      }
      initial[u] = static_cast<int>(label - 1);
    }
  } else {
    std::iota(initial.begin(), initial.end(), 0);
  }
  std::vector<float> degree(n, 0.0f);
  std::vector<double> initial_volume(n, 0.0);
  double graph_volume = 0.0;
  double initial_internal = 0.0;
  for (std::uint64_t first = 1; first <= n;) {
    const auto rows = graph.bounded_rows(first, chunk_rows,
      maximum, true);
    graph.visit(first, rows,
      [&](std::uint64_t source, std::uint32_t target,
          double weight, std::uint64_t) {
        degree[source - 1] += static_cast<float>(weight);
        initial_volume[initial[source - 1]] += weight;
        if (source <= target &&
            initial[source - 1] == initial[target - 1]) {
          initial_internal += source == target ? weight / 2.0 : weight;
        }
        graph_volume += weight;
      });
    first += rows;
    Rcpp::checkUserInterrupt();
  }
  if (!(graph_volume > 0.0) || graph_volume > FLT_MAX) {
    Rcpp::stop("CUDA Louvain graph volume is invalid.");
  }
  double initial_modularity = initial_internal / (graph_volume / 2.0);
  for (double value : initial_volume) {
    const double fraction = value / graph_volume;
    initial_modularity -= resolution * fraction * fraction;
  }
  initial_volume.clear();
  initial_volume.shrink_to_fit();
  std::unique_ptr<void, decltype(&graph_stream_cuda_destroy)> handle(
    graph_stream_cuda_create(degree, initial,
      static_cast<float>(graph_volume), static_cast<float>(resolution),
      static_cast<std::uint64_t>(seed), chunk_rows,
      static_cast<int>(maximum)), graph_stream_cuda_destroy);
  std::uint64_t moves = 0;
  int passes = 0;
  for (int pass = 0; pass < max_passes; ++pass) {
    graph_stream_cuda_begin_pass(handle.get(), pass);
    visit_clustering_uploads(graph, n, chunk_rows, maximum,
      [&](const std::vector<int>& row, const std::vector<int>& col,
          const std::vector<float>& weight, std::uint64_t first) {
        graph_stream_cuda_chunk(handle.get(), row, col, weight,
          static_cast<int>(first));
      },
      [&](const std::vector<int>& col, const std::vector<float>& weight,
          std::uint64_t first, bool last) {
        graph_stream_cuda_fragment(handle.get(), col, weight,
          static_cast<int>(first), last);
      });
    const auto moved = graph_stream_cuda_end_pass(handle.get());
    moves += moved;
    ++passes;
    if (moved == 0) break;
  }
  const auto labels = graph_stream_cuda_labels(handle.get());
  const auto counts = graph_stream_cuda_counts(handle.get());
  handle.reset();
  std::vector<std::uint32_t> compact(n, 0);
  std::uint32_t communities = 0;
  for (std::uint64_t u = 0; u < n; ++u) {
    if (counts[u] > 0) compact[u] = ++communities;
  }
  {
    MappedLouvainVector<std::uint32_t> result(part, n);
    for (std::uint64_t u = 0; u < n; ++u) {
      const int label = labels[u];
      if (label < 0 || static_cast<std::uint64_t>(label) >= n ||
          compact[label] == 0) {
        Rcpp::stop("CUDA Louvain labels are inconsistent.");
      }
      result[u] = compact[label];
    }
    result.sync();
  }
  auto audit = massive_graph_modularity_cpp(offsets_path,
    indices_path, weights_path, part, n_vertices,
    static_cast<int>(communities), resolution, chunk_rows,
    edge_budget, false, contracted);
  double final = Rcpp::as<double>(audit["modularity"]);
  bool quality_rollback = false;
  if (std::isfinite(final) &&
      final < initial_modularity - 1e-7) {
    std::fstream restored(part,
      std::ios::in | std::ios::out | std::ios::binary);
    if (!restored) Rcpp::stop("Cannot restore CUDA Louvain labels.");
    for (std::uint64_t u = 0; u < n; ++u) {
      const std::uint32_t label =
        static_cast<std::uint32_t>(initial[u] + 1);
      restored.write(reinterpret_cast<const char*>(&label),
        sizeof(label));
    }
    restored.flush();
    if (!restored) Rcpp::stop("Cannot flush restored CUDA Louvain labels.");
    restored.close();
    communities = initial_count > 0 ?
      static_cast<std::uint32_t>(initial_count) :
      static_cast<std::uint32_t>(n);
    audit = massive_graph_modularity_cpp(offsets_path,
      indices_path, weights_path, part, n_vertices,
      static_cast<int>(communities), resolution, chunk_rows,
      edge_budget, false, contracted);
    final = Rcpp::as<double>(audit["modularity"]);
    quality_rollback = true;
    moves = 0;
  }
  if (!std::isfinite(final) || final < initial_modularity - 1e-7) {
    Rcpp::stop("CUDA Louvain local moves reduced modularity.");
  }
  for (std::size_t i = 0; i < paths.size(); ++i) {
    std::error_code error;
    const auto size = std::filesystem::file_size(paths[i], error);
    if (error || size != sizes[i] || file_stamp(paths[i]) != stamps[i]) {
      Rcpp::stop("Massive graph files changed during CUDA Louvain.");
    }
  }
  std::error_code error;
  std::filesystem::rename(part, output, error);
  if (error) Rcpp::stop("Cannot finalize CUDA Louvain labels: " +
                        error.message());
  return List::create(
    Rcpp::Named("membership_path") = output,
    Rcpp::Named("n_vertices") = static_cast<double>(n),
    Rcpp::Named("n_communities") = static_cast<int>(communities),
    Rcpp::Named("modularity_initial") = initial_modularity,
    Rcpp::Named("modularity_final") = final,
    Rcpp::Named("total_edge_weight") = graph_volume / 2.0,
    Rcpp::Named("moves") = static_cast<double>(moves),
    Rcpp::Named("quality_rollback") = quality_rollback,
    Rcpp::Named("passes") = passes,
    Rcpp::Named("scan_order") = "cuda_streamed_blocks_color_phases",
    Rcpp::Named("initial_partition") = !initial_path.empty(),
    Rcpp::Named("backend") = "cuda",
    Rcpp::Named("objective_audit_backend") = "cpu");
#else
  Rcpp::stop("CUDA streaming Louvain requires Linux CUDA.");
#endif
}

// [[Rcpp::export]]
List massive_leiden_metal_refine_cpp(std::string offsets_path,
                                     std::string indices_path,
                                     std::string weights_path,
                                     std::string parent_path,
                                     double n_vertices,
                                     int n_parent,
                                     std::string output,
                                     double resolution,
                                     int chunk_rows,
                                     double edge_budget,
                                     int seed,
                                     bool contracted) {
#if defined(HAVE_METAL) && defined(__APPLE__)
  if (n_parent < 1 || chunk_rows < 1 || seed < 0 ||
      !std::isfinite(resolution) || resolution <= 0) {
    Rcpp::stop("Invalid Metal Leiden refinement controls.");
  }
  const auto maximum = whole_number(edge_budget, "edge_budget");
  if (maximum < 1 || maximum > INT_MAX) {
    Rcpp::stop("Metal Leiden edge budget exceeds int32 offsets.");
  }
  CsrGraphSource graph(offsets_path, indices_path, weights_path,
                       n_vertices, "stream", contracted);
  const auto n = graph.vertices();
  if (n < 2 || n > INT_MAX || static_cast<std::uint64_t>(n_parent) > n) {
    Rcpp::stop("Metal Leiden graph size is invalid.");
  }
  const std::vector<std::string> inputs = {
    offsets_path, indices_path, weights_path, parent_path};
  std::vector<std::string> stamps;
  std::vector<std::uint64_t> sizes;
  for (const auto& path : inputs) {
    stamps.push_back(file_stamp(path));
    sizes.push_back(std::filesystem::file_size(path));
  }
  const auto map = output + ".parent.u32";
  for (const auto& path : {output, output + ".part",
                            map, map + ".part"}) {
    if (std::filesystem::exists(path)) {
      Rcpp::stop("Metal Leiden output already exists.");
    }
  }
  GraphFile saved(parent_path, checked_product(n, 4), "mmap");
  std::vector<int> parent(n);
  std::vector<int> initial(n);
  std::vector<float> degree(n, 0.0f);
  std::vector<float> cuts(n, 0.0f);
  std::vector<float> parent_volume(n_parent, 0.0f);
  std::iota(initial.begin(), initial.end(), 0);
  for (std::uint64_t u = 0; u < n; ++u) {
    const auto label = read_u32(saved.read(checked_product(u, 4), 4));
    if (label < 1 || label > static_cast<std::uint32_t>(n_parent)) {
      Rcpp::stop("Metal Leiden parent label is out of range.");
    }
    parent[u] = static_cast<int>(label - 1);
  }
  double volume = 0.0;
  for (std::uint64_t first = 1; first <= n;) {
    const auto rows = graph.bounded_rows(first, chunk_rows,
      maximum, true);
    graph.visit(first, rows,
      [&](std::uint64_t source, std::uint32_t target, double weight,
          std::uint64_t) {
        const auto u = source - 1;
        degree[u] += static_cast<float>(weight);
        parent_volume[parent[u]] += static_cast<float>(weight);
        if (source != target && parent[u] == parent[target - 1]) {
          cuts[u] += static_cast<float>(weight);
        }
        volume += weight;
      });
    first += rows;
    Rcpp::checkUserInterrupt();
  }
  if (!(volume > 0.0) || volume > FLT_MAX) {
    Rcpp::stop("Metal Leiden graph volume is invalid.");
  }
  for (const auto value : parent_volume) {
    if (!std::isfinite(value)) {
      Rcpp::stop("Metal Leiden parent volume exceeds float32.");
    }
  }
  std::unique_ptr<void, decltype(&graph_stream_metal_destroy)> handle(
    graph_stream_metal_create(degree, initial,
      static_cast<float>(volume), static_cast<float>(resolution),
      static_cast<std::uint64_t>(seed), &parent, &cuts,
      &parent_volume), graph_stream_metal_destroy);
  graph_stream_metal_begin_pass(handle.get(), 0);
  for (int color = 1; color < 8; ++color) {
    graph_stream_metal_set_color(handle.get(), color);
    visit_clustering_uploads(graph, n, chunk_rows, maximum,
      [&](const std::vector<int>& row, const std::vector<int>& col,
          const std::vector<float>& weight, std::uint64_t first) {
        graph_stream_metal_chunk(handle.get(), row, col, weight,
          static_cast<std::uint32_t>(first));
      },
      [&](const std::vector<int>& col, const std::vector<float>& weight,
          std::uint64_t first, bool last) {
        graph_stream_metal_fragment(handle.get(), col, weight,
          static_cast<std::uint32_t>(first), last);
      });
  }
  const auto moves = graph_stream_metal_end_pass(handle.get());
  const auto labels = graph_stream_metal_labels(handle.get());
  const auto counts = graph_stream_metal_counts(handle.get());
  handle.reset();
  std::vector<std::uint32_t> compact(n, 0);
  std::uint32_t communities = 0;
  for (std::uint64_t u = 0; u < n; ++u) {
    if (counts[u] > 0) compact[u] = ++communities;
  }
  {
    MappedLouvainVector<std::uint32_t> result(output + ".part", n);
    MappedLouvainVector<std::uint32_t> mapping(map + ".part",
                                                communities);
    for (std::uint32_t group = 0; group < communities; ++group) {
      mapping[group] = 0;
    }
    for (std::uint64_t u = 0; u < n; ++u) {
      const int label = labels[u];
      if (label < 0 || static_cast<std::uint64_t>(label) >= n ||
          compact[label] == 0) {
        Rcpp::stop("Metal Leiden labels are inconsistent.");
      }
      const auto group = compact[label];
      result[u] = group;
      const auto parent_label =
        static_cast<std::uint32_t>(parent[u] + 1);
      if (mapping[group - 1] == 0) mapping[group - 1] = parent_label;
      if (mapping[group - 1] != parent_label) {
        Rcpp::stop("Metal Leiden crossed a parent community.");
      }
    }
    result.sync();
    mapping.sync();
  }
  if (communities < static_cast<std::uint32_t>(n_parent)) {
    Rcpp::stop("Metal Leiden refined fewer than its parent groups.");
  }
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    std::error_code error;
    const auto size = std::filesystem::file_size(inputs[index], error);
    if (error || size != sizes[index] ||
        file_stamp(inputs[index]) != stamps[index]) {
      Rcpp::stop("Massive graph or parent changed during Metal Leiden.");
    }
  }
  std::error_code error;
  std::filesystem::rename(output + ".part", output, error);
  if (error) Rcpp::stop("Cannot finalize Metal Leiden labels: " +
                        error.message());
  std::filesystem::rename(map + ".part", map, error);
  if (error) Rcpp::stop("Cannot finalize Metal Leiden parent map: " +
                        error.message());
  return List::create(
    Rcpp::Named("membership_path") = output,
    Rcpp::Named("parent_mapping_path") = map,
    Rcpp::Named("n_vertices") = static_cast<double>(n),
    Rcpp::Named("n_refined") = static_cast<int>(communities),
    Rcpp::Named("n_parent") = n_parent,
    Rcpp::Named("moves") = static_cast<double>(moves),
    Rcpp::Named("scan_order") = "global_color_streamed_blocks",
    Rcpp::Named("backend") = "metal");
#else
  Rcpp::stop("Metal streaming Leiden requires macOS Metal.");
#endif
}

// [[Rcpp::export]]
List massive_leiden_cuda_refine_cpp(std::string offsets_path,
                                    std::string indices_path,
                                    std::string weights_path,
                                    std::string parent_path,
                                    double n_vertices,
                                    int n_parent,
                                    std::string output,
                                    double resolution,
                                    int chunk_rows,
                                    double edge_budget,
                                    int seed,
                                    bool contracted) {
#if defined(FASTEMBEDR_HAS_CUDA) && defined(__unix__)
  if (n_parent < 1 || chunk_rows < 1 || seed < 0 ||
      !std::isfinite(resolution) || resolution <= 0.0) {
    Rcpp::stop("Invalid CUDA Leiden refinement controls.");
  }
  const auto maximum = whole_number(edge_budget, "edge_budget");
  if (maximum < 1 || maximum > INT_MAX) {
    Rcpp::stop("CUDA Leiden edge budget exceeds int32 offsets.");
  }
  CsrGraphSource graph(offsets_path, indices_path, weights_path,
                       n_vertices, "stream", contracted);
  const auto n = graph.vertices();
  if (n < 2 || n > INT_MAX || static_cast<std::uint64_t>(n_parent) > n) {
    Rcpp::stop("CUDA Leiden graph size is invalid.");
  }
  const std::vector<std::string> inputs = {
    offsets_path, indices_path, weights_path, parent_path};
  std::vector<std::string> stamps;
  std::vector<std::uint64_t> sizes;
  for (const auto& path : inputs) {
    stamps.push_back(file_stamp(path));
    sizes.push_back(std::filesystem::file_size(path));
  }
  const auto map = output + ".parent.u32";
  for (const auto& path : {output, output + ".part",
                            map, map + ".part"}) {
    if (std::filesystem::exists(path)) {
      Rcpp::stop("CUDA Leiden output already exists.");
    }
  }
  GraphFile saved(parent_path, checked_product(n, 4), "mmap");
  std::vector<int> parent(n);
  std::vector<int> initial(n);
  std::vector<float> degree(n, 0.0f);
  std::vector<float> cuts(n, 0.0f);
  std::vector<float> parent_volume(n_parent, 0.0f);
  std::iota(initial.begin(), initial.end(), 0);
  for (std::uint64_t u = 0; u < n; ++u) {
    const auto label = read_u32(saved.read(checked_product(u, 4), 4));
    if (label < 1 || label > static_cast<std::uint32_t>(n_parent)) {
      Rcpp::stop("CUDA Leiden parent label is out of range.");
    }
    parent[u] = static_cast<int>(label - 1);
  }
  double volume = 0.0;
  for (std::uint64_t first = 1; first <= n;) {
    const auto rows = graph.bounded_rows(first, chunk_rows,
      maximum, true);
    graph.visit(first, rows,
      [&](std::uint64_t source, std::uint32_t target, double weight,
          std::uint64_t) {
        const auto u = source - 1;
        degree[u] += static_cast<float>(weight);
        parent_volume[parent[u]] += static_cast<float>(weight);
        if (source != target && parent[u] == parent[target - 1]) {
          cuts[u] += static_cast<float>(weight);
        }
        volume += weight;
      });
    first += rows;
    Rcpp::checkUserInterrupt();
  }
  if (!(volume > 0.0) || volume > FLT_MAX) {
    Rcpp::stop("CUDA Leiden graph volume is invalid.");
  }
  for (const auto value : parent_volume) {
    if (!std::isfinite(value)) {
      Rcpp::stop("CUDA Leiden parent volume exceeds float32.");
    }
  }
  std::unique_ptr<void, decltype(&graph_stream_cuda_destroy)> handle(
    graph_stream_cuda_create(degree, initial,
      static_cast<float>(volume), static_cast<float>(resolution),
      static_cast<std::uint64_t>(seed), chunk_rows,
      static_cast<int>(maximum), &parent, &cuts, &parent_volume),
    graph_stream_cuda_destroy);
  graph_stream_cuda_begin_pass(handle.get(), 0);
  for (int color = 1; color < 8; ++color) {
    graph_stream_cuda_set_color(handle.get(), color);
    visit_clustering_uploads(graph, n, chunk_rows, maximum,
      [&](const std::vector<int>& row, const std::vector<int>& col,
          const std::vector<float>& weight, std::uint64_t first) {
        graph_stream_cuda_chunk(handle.get(), row, col, weight,
          static_cast<int>(first));
      },
      [&](const std::vector<int>& col, const std::vector<float>& weight,
          std::uint64_t first, bool last) {
        graph_stream_cuda_fragment(handle.get(), col, weight,
          static_cast<int>(first), last);
      });
  }
  const auto moves = graph_stream_cuda_end_pass(handle.get());
  const auto labels = graph_stream_cuda_labels(handle.get());
  const auto counts = graph_stream_cuda_counts(handle.get());
  handle.reset();
  std::vector<std::uint32_t> compact(n, 0);
  std::uint32_t communities = 0;
  for (std::uint64_t u = 0; u < n; ++u) {
    if (counts[u] > 0) compact[u] = ++communities;
  }
  {
    MappedLouvainVector<std::uint32_t> result(output + ".part", n);
    MappedLouvainVector<std::uint32_t> mapping(map + ".part",
                                                communities);
    for (std::uint32_t group = 0; group < communities; ++group) {
      mapping[group] = 0;
    }
    for (std::uint64_t u = 0; u < n; ++u) {
      const int label = labels[u];
      if (label < 0 || static_cast<std::uint64_t>(label) >= n ||
          compact[label] == 0) {
        Rcpp::stop("CUDA Leiden labels are inconsistent.");
      }
      const auto group = compact[label];
      result[u] = group;
      const auto parent_label =
        static_cast<std::uint32_t>(parent[u] + 1);
      if (mapping[group - 1] == 0) mapping[group - 1] = parent_label;
      if (mapping[group - 1] != parent_label) {
        Rcpp::stop("CUDA Leiden crossed a parent community.");
      }
    }
    result.sync();
    mapping.sync();
  }
  if (communities < static_cast<std::uint32_t>(n_parent)) {
    Rcpp::stop("CUDA Leiden refined fewer than its parent groups.");
  }
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    std::error_code error;
    const auto size = std::filesystem::file_size(inputs[index], error);
    if (error || size != sizes[index] ||
        file_stamp(inputs[index]) != stamps[index]) {
      Rcpp::stop("Massive graph or parent changed during CUDA Leiden.");
    }
  }
  std::error_code error;
  std::filesystem::rename(output + ".part", output, error);
  if (error) Rcpp::stop("Cannot finalize CUDA Leiden labels: " +
                        error.message());
  std::filesystem::rename(map + ".part", map, error);
  if (error) Rcpp::stop("Cannot finalize CUDA Leiden parent map: " +
                        error.message());
  return List::create(
    Rcpp::Named("membership_path") = output,
    Rcpp::Named("parent_mapping_path") = map,
    Rcpp::Named("n_vertices") = static_cast<double>(n),
    Rcpp::Named("n_refined") = static_cast<int>(communities),
    Rcpp::Named("n_parent") = n_parent,
    Rcpp::Named("moves") = static_cast<double>(moves),
    Rcpp::Named("scan_order") = "global_color_streamed_blocks",
    Rcpp::Named("backend") = "cuda");
#else
  Rcpp::stop("CUDA streaming Leiden requires Linux CUDA.");
#endif
}

// [[Rcpp::export]]
List massive_leiden_refine_cpp(std::string offsets_path,
                               std::string indices_path,
                               std::string weights_path,
                               std::string parent_path,
                               double n_vertices,
                               int n_parent,
                               std::string output,
                               double resolution,
                               int chunk_rows,
                               double edge_budget,
                               int seed,
                               bool contracted,
                               int n_threads = 1) {
#if defined(__unix__) || defined(__APPLE__)
  if (n_parent < 1 || chunk_rows < 1 || seed < 0 ||
      n_threads < 1 || n_threads > 32 ||
      !std::isfinite(resolution) || resolution <= 0) {
    Rcpp::stop("Invalid massive Leiden refinement controls.");
  }
  const auto maximum = whole_number(edge_budget, "edge_budget");
  if (maximum < 1) Rcpp::stop("Leiden edge budget is empty.");
  CsrGraphSource graph(offsets_path, indices_path, weights_path,
                       n_vertices, "stream", contracted);
  if (static_cast<std::uint64_t>(n_parent) > graph.vertices()) {
    Rcpp::stop("Leiden parent count exceeds graph vertices.");
  }
  const std::vector<std::string> inputs = {
    offsets_path, indices_path, weights_path, parent_path};
  std::vector<std::string> stamps;
  std::vector<std::uint64_t> sizes;
  for (const auto& path : inputs) {
    stamps.push_back(file_stamp(path));
    sizes.push_back(std::filesystem::file_size(path));
  }
  const std::string map = output + ".parent.u32";
  const std::vector<std::string> created = {
    output, output + ".part", map, map + ".part",
    output + ".sizes.part", output + ".volumes.part",
    output + ".cuts.part", output + ".parent_volumes.part"};
  for (const auto& path : created) {
    if (std::filesystem::exists(path)) {
      Rcpp::stop("Leiden output or partial state already exists.");
    }
  }
  std::uint32_t communities = 0;
  std::uint64_t moves = 0;
  int effective_workers = 1;
  {
    MassiveLeidenRefinement refinement(graph, parent_path,
                                       n_parent, output);
    refinement.initialize(chunk_rows, maximum);
    refinement.optimize(chunk_rows, maximum, resolution,
                        static_cast<std::uint64_t>(seed), n_threads);
    communities = refinement.compact(map + ".part");
    moves = refinement.moves();
    effective_workers = refinement.effective_workers();
  }
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    std::error_code error;
    const auto size = std::filesystem::file_size(inputs[index], error);
    if (error || size != sizes[index] ||
        file_stamp(inputs[index]) != stamps[index]) {
      Rcpp::stop("Massive graph or parent changed during Leiden.");
    }
  }
  std::error_code error;
  std::filesystem::rename(output + ".part", output, error);
  if (error) Rcpp::stop("Cannot finalize Leiden labels: " +
                        error.message());
  std::filesystem::rename(map + ".part", map, error);
  if (error) Rcpp::stop("Cannot finalize Leiden parent map: " +
                        error.message());
  for (const auto& suffix : {".sizes.part", ".volumes.part",
                              ".cuts.part", ".parent_volumes.part"}) {
    error.clear();
    std::filesystem::remove(output + suffix, error);
    if (error) Rcpp::warning("Leiden mapped state was retained.");
  }
  return List::create(
    Rcpp::Named("membership_path") = output,
    Rcpp::Named("parent_mapping_path") = map,
    Rcpp::Named("n_vertices") = static_cast<double>(graph.vertices()),
    Rcpp::Named("n_refined") = static_cast<int>(communities),
    Rcpp::Named("n_parent") = n_parent,
    Rcpp::Named("moves") = static_cast<double>(moves),
    Rcpp::Named("cpu_workers") = n_threads,
    Rcpp::Named("cpu_workers_effective") = effective_workers,
    Rcpp::Named("parallel_stage") = effective_workers > 1 ?
      "row_candidate_preparation" : "none",
    Rcpp::Named("scan_order") = "cyclic_blocks_shuffled_rows",
    Rcpp::Named("backend") = "cpu"
  );
#else
  Rcpp::stop("Massive Leiden requires POSIX memory mapping.");
#endif
}

// [[Rcpp::export]]
SEXP massive_reference_buffer_cpp(List spec) {
  auto source = make_source(spec);
  if (source->nrow() > std::numeric_limits<int>::max() ||
      source->ncol() > std::numeric_limits<int>::max()) {
    Rcpp::stop("Landmark index dimensions exceed native integer limits.");
  }
  const auto items = checked_product(source->nrow(), source->ncol());
  if (items > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    Rcpp::stop("Landmark reference exceeds addressable memory.");
  }
  Rcpp::XPtr<fastembedr::FloatMatrix> buffer(
    new fastembedr::FloatMatrix(), true
  );
  buffer->nrow = static_cast<int>(source->nrow());
  buffer->ncol = static_cast<int>(source->ncol());
  buffer->input_float32 = true;
  buffer->values.resize(static_cast<std::size_t>(items));
  source->read_rows(0, source->nrow(), buffer->values.data());
  R_SetExternalPtrTag(buffer,
    Rf_install("fastEmbedR_massive_float_buffer"));
  return buffer;
}

namespace {

void copy_float_tile_to_r_matrix(const float* source,
                                 Rcpp::IntegerMatrix& target,
                                 const int first_row,
                                 const int tile_rows) {
  static_assert(sizeof(float) == sizeof(int), "float32 needs 32-bit integers");
  const int columns = target.ncol();
  const int rows = target.nrow();
  int* output = INTEGER(target);
  for (int column = 0; column < columns; ++column) {
    int* destination = output +
      static_cast<std::size_t>(column) * rows + first_row;
    for (int row = 0; row < tile_rows; ++row) {
      const float value = source[
        static_cast<std::size_t>(row) * columns + column];
      std::memcpy(destination + row, &value, sizeof(float));
    }
  }
}

void copy_float_rows_to_numeric_matrix(const std::vector<float>& source,
                                       NumericMatrix& target) {
  const int rows = target.nrow();
  const int columns = target.ncol();
  double* output = REAL(target);
  for (int row_start = 0; row_start < rows; row_start += 128) {
    const int row_end = row_start + std::min(128, rows - row_start);
    for (int column_start = 0; column_start < columns;
         column_start += 32) {
      const int column_end = column_start +
        std::min(32, columns - column_start);
      for (int column = column_start; column < column_end; ++column) {
        double* destination = output +
          static_cast<std::size_t>(column) * rows + row_start;
        for (int row = row_start; row < row_end; ++row) {
          *destination++ = source[
            static_cast<std::size_t>(row) * columns + column];
        }
      }
    }
  }
}

}  // namespace

// [[Rcpp::export]]
Rcpp::RawVector resident_float32_row_major_block_cpp(SEXP input,
                                                      double first_row,
                                                      int count) {
  if (!Rf_inherits(input, "float32")) {
    Rcpp::stop("Resident Metal PCA blocks require float32 input.");
  }
  Rcpp::S4 object(input);
  Rcpp::IntegerMatrix values(object.slot("Data"));
  const int rows = values.nrow();
  const int columns = values.ncol();
  const auto first = whole_number(first_row, "first_row");
  if (first < 1 || count < 1 || first > static_cast<std::uint64_t>(rows) ||
      static_cast<std::uint64_t>(count) > rows - first + 1) {
    Rcpp::stop("Resident Metal PCA block row range is invalid.");
  }
  const auto items = checked_product(count, columns);
  if (items > (128u * 1024u * 1024u) / sizeof(float)) {
    Rcpp::stop("Resident Metal PCA block exceeds 128 MiB.");
  }
  Rcpp::RawVector result(items * sizeof(float));
  const int* source = INTEGER(values);
  Rbyte* destination = RAW(result);
  constexpr int tile_rows = 256;
  for (int row_base = 0; row_base < count; row_base += tile_rows) {
    const int take = std::min(tile_rows, count - row_base);
    for (int column = 0; column < columns; ++column) {
      const int* source_column = source +
        static_cast<std::size_t>(column) * rows + first - 1u + row_base;
      Rbyte* target_column = destination +
        (static_cast<std::size_t>(row_base) * columns + column) *
          sizeof(float);
      for (int offset = 0; offset < take; ++offset) {
        std::memcpy(target_column +
                    static_cast<std::size_t>(offset) * columns *
                      sizeof(float),
                    source_column + offset, sizeof(float));
      }
    }
  }
  result.attr("fastembed_row_major_float32") = true;
  result.attr("nrow") = count;
  result.attr("ncol") = columns;
  return result;
}

// [[Rcpp::export]]
Rcpp::RawVector resident_float32_column_major_block_cpp(SEXP input,
                                                         double first_row,
                                                         int count) {
  if (!Rf_inherits(input, "float32")) {
    Rcpp::stop("Resident Metal PCA blocks require float32 input.");
  }
  Rcpp::S4 object(input);
  Rcpp::IntegerMatrix values(object.slot("Data"));
  const int rows = values.nrow();
  const int columns = values.ncol();
  const auto first = whole_number(first_row, "first_row");
  if (first < 1 || count < 1 || first > static_cast<std::uint64_t>(rows) ||
      static_cast<std::uint64_t>(count) > rows - first + 1) {
    Rcpp::stop("Resident Metal PCA block row range is invalid.");
  }
  const auto items = checked_product(count, columns);
  if (items > (128u * 1024u * 1024u) / sizeof(float)) {
    Rcpp::stop("Resident Metal PCA block exceeds 128 MiB.");
  }
  Rcpp::RawVector result(items * sizeof(float));
  const int* source = INTEGER(values);
  Rbyte* destination = RAW(result);
  for (int column = 0; column < columns; ++column) {
    const std::size_t source_pos =
      static_cast<std::size_t>(column) * rows + first - 1u;
    const std::size_t target_pos =
      static_cast<std::size_t>(column) * count * sizeof(float);
    std::memcpy(destination + target_pos, source + source_pos,
                static_cast<std::size_t>(count) * sizeof(float));
  }
  result.attr("fastembed_column_major_float32") = true;
  result.attr("nrow") = count;
  result.attr("ncol") = columns;
  return result;
}

// [[Rcpp::export]]
SEXP resident_float32_score_matrix_cpp(int rows, int columns) {
  if (rows < 1 || columns < 1 ||
      checked_product(rows, columns) >
        static_cast<std::uint64_t>(R_XLEN_T_MAX)) {
    Rcpp::stop("Resident float32 score dimensions are invalid.");
  }
  Rcpp::IntegerMatrix payload(rows, columns);
  Rcpp::S4 result("float32");
  result.slot("Data") = payload;
  return result;
}

// [[Rcpp::export]]
SEXP resident_float32_score_assign_cpp(SEXP scores,
                                      double first_row,
                                      Rcpp::NumericMatrix block) {
  if (!Rf_inherits(scores, "float32")) {
    Rcpp::stop("Resident scores must be float32.");
  }
  Rcpp::S4 object(scores);
  Rcpp::IntegerMatrix payload(object.slot("Data"));
  const int rows = payload.nrow();
  const int columns = payload.ncol();
  const auto first = whole_number(first_row, "first_row");
  if (first < 1 || block.nrow() < 1 ||
      block.ncol() != columns ||
      first > static_cast<std::uint64_t>(rows) ||
      static_cast<std::uint64_t>(block.nrow()) > rows - first + 1) {
    Rcpp::stop("Resident score block dimensions are invalid.");
  }
  int* destination = INTEGER(payload);
  for (int column = 0; column < columns; ++column) {
    for (int row = 0; row < block.nrow(); ++row) {
      const double value = block(row, column);
      if (!std::isfinite(value)) Rcpp::stop("Metal scores are nonfinite.");
      const float rounded = static_cast<float>(value);
      if (!std::isfinite(rounded)) Rcpp::stop("Metal scores overflow float32.");
      const std::size_t index =
        static_cast<std::size_t>(column) * rows + first - 1u + row;
      std::memcpy(destination + index, &rounded, sizeof(float));
    }
  }
  return scores;
}

// [[Rcpp::export]]
Rcpp::List resident_float32_project_cpu_cpp(SEXP input,
                                             Rcpp::NumericMatrix loadings,
                                             Rcpp::NumericVector centers,
                                             Rcpp::NumericVector scales,
                                             int n_threads) {
  if (!Rf_inherits(input, "float32")) {
    Rcpp::stop("Resident CPU PCA projection needs float32 input.");
  }
  Rcpp::S4 object(input);
  Rcpp::IntegerMatrix values(object.slot("Data"));
  const int rows = values.nrow();
  const int columns = values.ncol();
  const int components = loadings.ncol();
  if (rows < 2 || columns < 1 || components < 1 ||
      loadings.nrow() != columns || centers.size() != columns ||
      scales.size() != columns || n_threads < 1) {
    Rcpp::stop("Resident CPU PCA projection dimensions are invalid.");
  }
  for (int column = 0; column < columns; ++column) {
    if (!std::isfinite(centers[column]) ||
        !std::isfinite(scales[column]) || scales[column] <= 0) {
      Rcpp::stop("Resident CPU PCA scaling is invalid.");
    }
    for (int component = 0; component < components; ++component) {
      if (!std::isfinite(loadings(column, component))) {
        Rcpp::stop("Resident CPU PCA loadings are nonfinite.");
      }
    }
  }
  SEXP scores = resident_float32_score_matrix_cpp(rows, components);
  Rcpp::S4 score_object(scores);
  Rcpp::IntegerMatrix payload(score_object.slot("Data"));
  const int* source = INTEGER(values);
  int* destination = INTEGER(payload);
  const int workers = std::min(rows, n_threads);
  std::atomic<bool> invalid(false);
  parallel_rows(rows, workers, [&](std::uint64_t begin,
                                   std::uint64_t end, int) {
    constexpr std::uint64_t tile_rows = 4096;
    std::vector<double> totals(
      static_cast<std::size_t>(tile_rows) * components
    );
    for (auto first = begin; first < end; first += tile_rows) {
      const auto count = std::min<std::uint64_t>(tile_rows, end - first);
      std::fill(totals.begin(),
        totals.begin() + count * components, 0.0);
      for (int column = 0; column < columns; ++column) {
        const int* input_column = source +
          static_cast<std::size_t>(column) * rows + first;
        const double center = centers[column];
        const double inverse_scale = 1.0 / scales[column];
        for (std::uint64_t offset = 0; offset < count; ++offset) {
          float value = 0.0f;
          std::memcpy(&value, input_column + offset, sizeof(float));
          const double adjusted =
            (static_cast<double>(value) - center) * inverse_scale;
          double* total = totals.data() + offset * components;
          for (int component = 0; component < components; ++component) {
            total[component] += adjusted * loadings(column, component);
          }
        }
      }
      for (std::uint64_t offset = 0; offset < count; ++offset) {
        const auto row = first + offset;
        for (int component = 0; component < components; ++component) {
          const float rounded = static_cast<float>(
            totals[offset * components + component]
          );
          if (!std::isfinite(rounded)) invalid.store(true);
          const auto position =
            static_cast<std::size_t>(component) * rows + row;
          std::memcpy(destination + position, &rounded, sizeof(float));
        }
      }
    }
  });
  if (invalid.load()) Rcpp::stop("Resident CPU PCA scores are nonfinite.");
  return Rcpp::List::create(
    Rcpp::Named("scores") = scores,
    Rcpp::Named("n_threads_effective") = workers
  );
}

// [[Rcpp::export]]
SEXP massive_read_rows_cpp(List spec,
                           double first_row,
                           int count,
                           double max_bytes,
                           bool float32 = false,
                           bool row_major = false) {
  auto source = make_source(spec);
  const auto start = whole_number(first_row, "first_row");
  if (start < 1 || count < 1 || start > source->nrow() ||
      static_cast<std::uint64_t>(count) > source->nrow() - start + 1) {
    Rcpp::stop("Requested massive row range is invalid.");
  }
  const auto items = checked_product(count, source->ncol());
  if (!std::isfinite(max_bytes) || max_bytes <= 0) {
    Rcpp::stop("Massive row read needs a positive byte limit.");
  }
  const int bytes_per_item = float32 ? 4 : 8;
  if (row_major && !float32) {
    Rcpp::stop("Row-major massive reads require float32.");
  }
  if (source->ncol() > std::numeric_limits<int>::max() ||
      items > static_cast<std::uint64_t>(
        std::floor(max_bytes / bytes_per_item))) {
    Rcpp::stop("Massive row read exceeds its byte limit.");
  }
  if (float32 && !row_major) {
    const int columns = static_cast<int>(source->ncol());
    const auto tile_bytes = static_cast<std::uint64_t>(4 * 1024 * 1024);
    const auto row_bytes = static_cast<std::uint64_t>(columns) *
      sizeof(float);
    const int tile_rows = static_cast<int>(std::min<std::uint64_t>(
      count, std::max<std::uint64_t>(1, tile_bytes / row_bytes)));
    std::vector<float> tile(
      static_cast<std::size_t>(tile_rows) * columns);
    Rcpp::IntegerMatrix payload(count, columns);
    for (int offset = 0; offset < count;) {
      const int take = std::min(tile_rows, count - offset);
      source->read_rows(start - 1 + offset, take, tile.data());
      copy_float_tile_to_r_matrix(tile.data(), payload, offset, take);
      Rcpp::checkUserInterrupt();
      offset += take;
    }
    Rcpp::S4 result("float32");
    result.slot("Data") = payload;
    return result;
  }
  std::vector<float> buffer(static_cast<std::size_t>(items));
  source->read_rows(start - 1, count, buffer.data());
  if (row_major) {
    Rcpp::RawVector payload(items * sizeof(float));
    std::memcpy(RAW(payload), buffer.data(),
      static_cast<std::size_t>(items) * sizeof(float));
    payload.attr("fastembed_row_major_float32") = true;
    payload.attr("nrow") = count;
    payload.attr("ncol") = static_cast<int>(source->ncol());
    return payload;
  }
  NumericMatrix result(count, static_cast<int>(source->ncol()));
  copy_float_rows_to_numeric_matrix(buffer, result);
  return result;
}

// [[Rcpp::export]]
List massive_validate_graph_cpp(std::string indices_path,
                                std::string distances_path,
                                double n_vertices, int k,
                                std::string access,
                                std::string kind) {
  return with_fixed_knn_source(indices_path, distances_path, n_vertices, k,
    access, kind, [&](auto& graph, auto) {
      using Id = typename std::remove_reference_t<decltype(graph)>::Index;
      std::vector<Id> neighbors(static_cast<std::size_t>(k));
      const auto rows_per_block = std::max(1, 65536 / k);
      for (std::uint64_t first = 1; first <= graph.vertices();) {
        const auto count = std::min<std::uint64_t>(
          rows_per_block, graph.vertices() - first + 1
        );
        graph.visit(first, count, [&](std::uint64_t, Id target,
                                      float, std::uint64_t, int col) {
          neighbors[static_cast<std::size_t>(col)] = target;
          if (col == k - 1) {
            std::sort(neighbors.begin(), neighbors.end());
            if (std::adjacent_find(neighbors.begin(), neighbors.end()) !=
                neighbors.end()) {
              Rcpp::stop("Massive graph has duplicate neighbors.");
            }
          }
        });
        first += count;
        Rcpp::checkUserInterrupt();
      }
      return List::create(
        Rcpp::Named("n_vertices") = static_cast<double>(graph.vertices()),
        Rcpp::Named("n_edges") = static_cast<double>(graph.edges()),
        Rcpp::Named("validated") = true
      );
    });
}

// [[Rcpp::export]]
List massive_graph_storage_cpp(double n_vertices, int k) {
  const auto vertices = whole_number(n_vertices, "n_vertices");
  if (vertices < 2 ||
      k < 1 || k > 65536 ||
      static_cast<std::uint64_t>(k) >= vertices) {
    Rcpp::stop("Invalid massive graph vertex count or k.");
  }
  const auto edges = checked_product(vertices, k);
  if (edges > 9007199254740991ULL)
    Rcpp::stop("Massive graph edge count exceeds exact R numeric range.");
  return List::create(
    Rcpp::Named("n_edges") = static_cast<double>(edges),
    Rcpp::Named("file_bytes") = static_cast<double>(
      checked_product(edges, 4)),
    Rcpp::Named("last_row_offset_bytes") = static_cast<double>(
      graph_row_offset(vertices, k))
  );
}

namespace {

std::string umap_mean_sum_text(long double total) {
  std::ostringstream stream;
  stream.imbue(std::locale::classic());
  stream << std::setprecision(
    std::numeric_limits<long double>::max_digits10) << total;
  return stream.str();
}

long double umap_mean_parse_sum(const std::string& text) {
  std::istringstream stream(text);
  stream.imbue(std::locale::classic());
  long double total = 0.0L;
  stream >> total;
  if (!stream || !stream.eof() || !std::isfinite(total) || total < 0) {
    Rcpp::stop("Invalid UMAP membership mean checkpoint sum.");
  }
  return total;
}

template <typename Graph>
double umap_mean_scan(Graph& graph, double completed_rows,
                      const std::string& sum, SEXP progress,
                      int checkpoint_every) {
  const auto k = graph.k();
  const auto rows_per_block = std::max(1, 65536 / k);
  const auto start = whole_number(completed_rows, "completed_rows");
  if (start > graph.vertices() ||
      (start < graph.vertices() && start % rows_per_block != 0) ||
      checkpoint_every < 1) {
    Rcpp::stop("Invalid UMAP membership mean resume state.");
  }
  long double total = umap_mean_parse_sum(sum);
  std::uint64_t values = checked_product(start, k);
  std::uint64_t batch = start / rows_per_block;
  int next_report = 10;
  for (std::uint64_t first = start + 1;
       first <= graph.vertices();) {
    const auto rows = std::min<std::uint64_t>(
      rows_per_block, graph.vertices() - first + 1);
    graph.visit(first, rows,
                [&](std::uint64_t, auto, float distance,
                    std::uint64_t, int) {
      total += static_cast<long double>(distance);
      ++values;
    });
    first += rows;
    ++batch;
    if (progress != R_NilValue &&
        (batch % checkpoint_every == 0 || first > graph.vertices())) {
      Rcpp::Function callback(progress);
      callback(static_cast<double>(first - 1),
               umap_mean_sum_text(total));
    }
    report_graph_progress("UMAP membership mean pass", first - 1,
                          graph.vertices(), next_report);
    Rcpp::checkUserInterrupt();
  }
  return values > 0 ? static_cast<double>(total / values) : 1.0;
}

double umap_mean_scan(const std::string& indices_path,
                      const std::string& distances_path,
                      double n_vertices, int k, double completed_rows,
                      const std::string& sum, SEXP progress,
                      int checkpoint_every, SEXP corrections) {
  return with_fixed_knn_source(indices_path, distances_path, n_vertices, k,
    "stream", "distance", [&](auto& graph, auto) {
      graph.set_corrections(corrections);
      return umap_mean_scan(graph, completed_rows, sum, progress,
                            checkpoint_every);
    });
}

}  // namespace

// [[Rcpp::export]]
double massive_umap_global_mean_cpp(std::string indices_path,
                                    std::string distances_path,
                                    double n_vertices, int k,
                                    SEXP corrections = R_NilValue) {
  return umap_mean_scan(indices_path, distances_path, n_vertices, k,
                        0, "0", R_NilValue, 1, corrections);
}

// [[Rcpp::export]]
double massive_umap_global_mean_resume_cpp(
    std::string indices_path, std::string distances_path,
    double n_vertices, int k, double completed_rows,
    std::string sum, SEXP progress, int checkpoint_every,
    SEXP corrections = R_NilValue) {
  if (progress == R_NilValue) {
    Rcpp::stop("UMAP mean resume requires a checkpoint callback.");
  }
  return umap_mean_scan(indices_path, distances_path, n_vertices, k,
                        completed_rows, sum, progress,
                        checkpoint_every, corrections);
}

namespace {

template <typename Graph>
void write_umap_memberships(Graph& graph, const std::string& output_path,
                            double global_mean, double start_row,
                            SEXP progress, bool resume, int checkpoint_every,
                            int n_threads) {
  const int k = graph.k();
  const auto start = whole_number(start_row, "start_row");
  const auto rows_per_block = std::max(1, 65536 / k);
  if (!std::isfinite(global_mean) || global_mean < 0 ||
      start > graph.vertices() ||
      (start < graph.vertices() && start % rows_per_block != 0) ||
      (start > 0 && !resume) || checkpoint_every < 1 ||
      n_threads < 1 || n_threads > 256 ||
      (resume && progress == R_NilValue)) {
    Rcpp::stop("Invalid UMAP membership resume state or controls.");
  }
  const auto expected = checked_product(graph.edges(), 4);
  Float32Sink output(output_path, checked_product(checked_product(start, k), 4),
                     expected, resume);
  std::vector<float> distances(65536 + static_cast<std::size_t>(k));
  std::vector<float> weights(65536 + static_cast<std::size_t>(k));
  std::uint64_t batch = start / rows_per_block;
  int next_report = 10;
  for (std::uint64_t first = start + 1;
       first <= graph.vertices();) {
    const auto rows = std::min<std::uint64_t>(
      rows_per_block, graph.vertices() - first + 1);
    graph.visit(first, rows,
                [&](std::uint64_t, auto, float distance,
                    std::uint64_t row, int col) {
      distances[row * k + col] = distance;
    });
    parallel_rows(rows, n_threads,
      [&](std::uint64_t begin, std::uint64_t end, int) {
        for (auto row = begin; row < end; ++row) {
          const auto* values = distances.data() + row * k;
          const auto scale = umap_membership_scale(
            values, k, global_mean);
          for (int j = 0; j < k; ++j) {
            const float d = values[j];
            weights[row * k + j] = d <= scale.rho ? 1.0f :
              std::exp(-(d - scale.rho) / scale.sigma);
          }
        }
      });
    output.append(weights.data(), checked_product(rows, k));
    first += rows;
    ++batch;
    if (batch % checkpoint_every == 0 || first > graph.vertices()) {
      checkpoint_output(output, progress, first - 1);
    }
    report_graph_progress("UMAP membership write pass", first - 1,
                          graph.vertices(), next_report);
    Rcpp::checkUserInterrupt();
  }
  output.finish(expected);
}

}  // namespace

// [[Rcpp::export]]
void massive_umap_memberships_cpp(std::string indices_path,
                                  std::string distances_path,
                                  double n_vertices, int k,
                                  std::string output_path,
                                  double global_mean,
                                  double start_row = 0,
                                  SEXP progress = R_NilValue,
                                  bool resume = false,
                                  int checkpoint_every = 100,
                                  int n_threads = 1,
                                  SEXP corrections = R_NilValue) {
  with_fixed_knn_source(indices_path, distances_path, n_vertices, k,
    "stream", "distance", [&](auto& graph, auto) {
      graph.set_corrections(corrections);
      write_umap_memberships(graph, output_path, global_mean, start_row,
                             progress, resume, checkpoint_every, n_threads);
    });
}

namespace {

template <typename Id>
struct GraphRowRecord {
  Id source;
  Id target;
  float weight;
};

template <>
struct GraphRowRecord<std::uint64_t> {
  std::uint64_t source;
  std::uint64_t target;
  float weight;
  std::uint32_t reserved = 0;
};

using RowRecord = GraphRowRecord<std::uint32_t>;
using PairRecord = RowRecord;
static_assert(sizeof(RowRecord) == 12,
              "Narrow graph scratch records must occupy 12 bytes.");

struct CoarseRowRecord {
  std::uint32_t source;
  std::uint32_t target;
  double weight;
};

struct CoarseRecord {
  std::uint32_t low;
  std::uint32_t high;
  double weight;
};

static_assert(sizeof(CoarseRecord) == 16,
              "Contracted graph records must occupy 16 bytes.");

struct CoarseLess {
  bool operator()(const CoarseRecord& left,
                  const CoarseRecord& right) const {
    if (left.low != right.low) return left.low < right.low;
    return left.high < right.high;
  }
};

template <typename Id>
struct GraphPairLess {
  bool operator()(const GraphRowRecord<Id>& left,
                  const GraphRowRecord<Id>& right) const {
    if (left.source != right.source) return left.source < right.source;
    if (left.target != right.target) return left.target < right.target;
    return std::signbit(left.weight) < std::signbit(right.weight);
  }
};

using PairLess = GraphPairLess<std::uint32_t>;

template <typename Id>
struct GraphRowLess {
  bool operator()(const GraphRowRecord<Id>& left,
                  const GraphRowRecord<Id>& right) const {
    if (left.source != right.source) return left.source < right.source;
    return left.target < right.target;
  }
};

using RowLess = GraphRowLess<std::uint32_t>;

struct CoarseRowLess {
  bool operator()(const CoarseRowRecord& left,
                  const CoarseRowRecord& right) const {
    if (left.source != right.source) return left.source < right.source;
    return left.target < right.target;
  }
};

class GraphDiskPeak {
 public:
  void add(const std::string& path) {
    const auto bytes = std::filesystem::file_size(path);
    if (!files_.emplace(path, bytes).second) {
      Rcpp::stop("Graph payload was counted twice.");
    }
    current_ += bytes;
    peak_ = std::max(peak_, current_);
    peak_with_external_ = std::max(peak_with_external_,
                                   current_ + external_);
  }

  void written(const std::string& path, std::uintmax_t bytes) {
    const auto found = files_.find(path);
    if (found == files_.end()) {
      Rcpp::stop("Graph payload was not tracked.");
    }
    found->second += bytes;
    current_ += bytes;
    peak_ = std::max(peak_, current_);
    peak_with_external_ = std::max(peak_with_external_,
                                   current_ + external_);
  }

  void remove(const std::string& path) {
    if (!std::filesystem::remove(path)) return;
    const auto found = files_.find(path);
    if (found == files_.end()) {
      Rcpp::stop("Graph payload was not tracked.");
    }
    current_ -= found->second;
    files_.erase(found);
  }

  double peak() const { return static_cast<double>(peak_); }
  double current() const { return static_cast<double>(current_); }
  double peak_with_external() const {
    return static_cast<double>(peak_with_external_);
  }
  void external(std::uintmax_t bytes) {
    external_ = bytes;
    peak_with_external_ = std::max(peak_with_external_,
                                   current_ + external_);
  }

 private:
  std::unordered_map<std::string, std::uintmax_t> files_;
  std::uintmax_t current_ = 0;
  std::uintmax_t peak_ = 0;
  std::uintmax_t external_ = 0;
  std::uintmax_t peak_with_external_ = 0;
};

template <typename Record>
class RunSink {
 public:
  explicit RunSink(const std::string& path,
                   GraphDiskPeak* disk = nullptr)
      : path_(path), disk_(disk), stream_(path, std::ios::binary) {
    if (!stream_) Rcpp::stop("Cannot create massive graph run.");
    if (disk_) disk_->add(path_);
    buffer_.reserve(16384);
  }

  void push(const Record& value) {
    buffer_.push_back(value);
    if (buffer_.size() == 16384) flush();
  }

  void finish() {
    flush();
    stream_.close();
    if (!stream_) Rcpp::stop("Massive graph run close failed.");
  }

 private:
  void flush() {
    if (buffer_.empty()) return;
    const auto bytes = buffer_.size() * sizeof(Record);
    stream_.write(reinterpret_cast<const char*>(buffer_.data()), bytes);
    if (!stream_) Rcpp::stop("Massive graph run write failed.");
    if (disk_) disk_->written(path_, bytes);
    buffer_.clear();
  }

  std::string path_;
  GraphDiskPeak* disk_;
  std::ofstream stream_;
  std::vector<Record> buffer_;
};

template <typename Record>
class RunReader {
 public:
  explicit RunReader(const std::string& path)
      : stream_(path, std::ios::binary), remaining_(0),
        position_(0), filled_(0), buffer_(4096) {
    std::error_code error;
    const auto bytes = std::filesystem::file_size(path, error);
    if (error || bytes % sizeof(Record) != 0 || !stream_) {
      Rcpp::stop("Massive graph run is invalid.");
    }
    remaining_ = bytes / sizeof(Record);
  }

  bool next(Record& value) {
    if (position_ == filled_) {
      if (remaining_ == 0) return false;
      filled_ = std::min<std::uint64_t>(remaining_, buffer_.size());
      stream_.read(reinterpret_cast<char*>(buffer_.data()),
                   filled_ * sizeof(Record));
      if (!stream_) Rcpp::stop("Massive graph run read failed.");
      remaining_ -= filled_;
      position_ = 0;
    }
    value = buffer_[position_++];
    return true;
  }

 private:
  std::ifstream stream_;
  std::uint64_t remaining_;
  std::size_t position_;
  std::size_t filled_;
  std::vector<Record> buffer_;
};

template <typename Record, typename Less, typename Consume>
void merge_graph_runs(const std::vector<std::string>& paths,
                      Less less, Consume consume,
                      GraphDiskPeak* retire = nullptr) {
  struct Item { Record value; std::size_t run; };
  auto later = [&](const Item& left, const Item& right) {
    return less(right.value, left.value);
  };
  std::priority_queue<Item, std::vector<Item>, decltype(later)> heap(later);
  std::vector<std::unique_ptr<RunReader<Record>>> readers;
  readers.reserve(paths.size());
  auto retire_run = [&](std::size_t run) {
    if (!retire) return;
    readers[run].reset();
    retire->remove(paths[run]);
  };
  for (const auto& path : paths) {
    readers.emplace_back(new RunReader<Record>(path));
    const auto run = readers.size() - 1;
    Record value{};
    if (readers.back()->next(value)) heap.push({value, run});
    else retire_run(run);
  }
  std::uint64_t visited = 0;
  while (!heap.empty()) {
    const auto item = heap.top();
    heap.pop();
    consume(item.value);
    Record next{};
    if (readers[item.run]->next(next)) heap.push({next, item.run});
    else retire_run(item.run);
    if (++visited % 65536 == 0) Rcpp::checkUserInterrupt();
  }
}

template <typename Record, typename Less>
class GraphRunSorter {
 public:
  GraphRunSorter(std::string directory, std::string label,
                 std::size_t capacity, Less less,
                 std::vector<std::string> runs = {},
                 GraphDiskPeak* disk = nullptr)
      : directory_(std::move(directory)), label_(std::move(label)),
        capacity_(capacity), less_(less), runs_(std::move(runs)),
        disk_(disk) {
    if (capacity_ < 1) Rcpp::stop("Graph sort budget is too small.");
    buffer_.reserve(capacity_);
  }

  void push(const Record& value) {
    buffer_.push_back(value);
    if (buffer_.size() == capacity_) spill();
  }

  std::vector<std::string> finish() {
    spill();
    std::vector<Record>().swap(buffer_);
    return runs_;
  }

  std::vector<std::string> checkpoint() {
    spill();
    return runs_;
  }

 private:
  void spill() {
    if (buffer_.empty()) return;
    std::sort(buffer_.begin(), buffer_.end(), less_);
    const auto path = directory_ + "/" + label_ + "_run_" +
      std::to_string(runs_.size()) + ".bin";
    RunSink<Record> sink(path, disk_);
    for (const auto& value : buffer_) sink.push(value);
    sink.finish();
    runs_.push_back(path);
    buffer_.clear();
  }

  std::string directory_;
  std::string label_;
  std::size_t capacity_;
  Less less_;
  std::vector<Record> buffer_;
  std::vector<std::string> runs_;
  GraphDiskPeak* disk_;
};

template <typename Record, typename Less>
std::vector<std::string> reduce_graph_runs(
    std::vector<std::string> runs, const std::string& directory,
    const std::string& label, Less less,
    GraphDiskPeak* disk = nullptr,
    std::function<void(const std::vector<std::string>&)> checkpoint = {}) {
  int round = 0;
  const auto prefix = label + "_merge_";
  for (const auto& path : runs) {
    const auto name = std::filesystem::path(path).filename().string();
    if (name.rfind(prefix, 0) == 0) {
      const auto separator = name.find('_', prefix.size());
      if (separator == std::string::npos) {
        Rcpp::stop("Graph merge run name is invalid.");
      }
      round = std::max(round, std::stoi(name.substr(prefix.size(),
        separator - prefix.size())) + 1);
    }
  }
  while (runs.size() > 32) {
    std::unordered_map<std::string, std::uintmax_t> sizes;
    for (const auto& path : runs) {
      sizes.emplace(path, std::filesystem::file_size(path));
    }
    std::sort(runs.begin(), runs.end(),
      [&](const std::string& left, const std::string& right) {
        if (sizes.at(left) != sizes.at(right)) {
          return sizes.at(left) < sizes.at(right);
        }
        return left < right;
      });
    const auto group_size = std::min<std::size_t>(
      32, runs.size() - 31);
    const std::vector<std::string> group(runs.begin(),
                                          runs.begin() + group_size);
    const auto path = directory + "/" + prefix +
      std::to_string(round++) + "_0.bin";
    RunSink<Record> sink(path, disk);
    merge_graph_runs<Record>(group, less,
      [&](const Record& value) { sink.push(value); });
    sink.finish();
    std::vector<std::string> reduced(
      runs.begin() + group_size, runs.end());
    reduced.push_back(path);
    if (checkpoint) checkpoint(reduced);
    for (const auto& old : group) {
      if (disk) disk->remove(old);
      else std::filesystem::remove(old);
    }
    runs = std::move(reduced);
  }
  return runs;
}

template <typename Id>
double graph_sort_row_budget(std::uint64_t pairs) {
  // The smallest 32-run merge group is at most 32/63 of all rows.
  // Final output retains the row runs, both endpoint IDs and both weights.
  const double scratch = 2.0 * sizeof(GraphRowRecord<Id>);
  const double merge = std::ceil(scratch * (1.0 + 32.0 / 63.0));
  const double output = scratch + 2.0 * (sizeof(Id) + sizeof(float));
  return std::max(merge, output) * static_cast<double>(pairs);
}

template <typename Id>
double graph_sort_budget(std::uint64_t directed, std::uint64_t pairs,
                         std::uint64_t vertices) {
  const double input = static_cast<double>(directed);
  const double unique = static_cast<double>(pairs);
  const double record = sizeof(GraphRowRecord<Id>);
  const double offsets = 8.0 * (vertices + 1);
  // Preserve the narrow input allowance and scale it by the record size.
  return std::max({(19.0 / 12.0) * record * input,
                   record * (input + 2.0 * unique),
                   graph_sort_row_budget<Id>(pairs)}) + offsets;
}

void check_graph_sort_space(const std::string& directory,
                            const GraphDiskPeak& disk,
                            double budget, bool discard_work) {
  std::error_code error;
  const auto available = std::filesystem::space(directory, error);
  if (error) Rcpp::stop("Cannot inspect graph sort disk capacity.");
  if (std::max(0.0, budget - disk.current()) >
      0.8 * static_cast<double>(available.available)) {
    if (discard_work) {
      std::filesystem::remove_all(directory, error);
    }
    Rcpp::stop("Graph remaining phases exceed the free-disk budget.");
  }
}

template <typename Record>
class GraphBucketWriter {
 public:
  GraphBucketWriter(const std::string& directory,
                    const std::string& label, std::size_t count,
                    GraphDiskPeak* disk)
      : disk_(disk), paths_(count), buffers_(count), created_(count),
        drained_(count), streams_(count) {
    for (std::size_t i = 0; i < count; ++i) {
      paths_[i] = directory + "/" + label + "_bucket_" +
        std::to_string(i) + ".bin";
    }
  }

  void push(std::size_t bucket, const Record& value) {
    if (drained_.at(bucket)) {
      Rcpp::stop("Graph bucket was already drained.");
    }
    auto& buffer = buffers_.at(bucket);
    buffer.push_back(value);
    if (buffer.size() == 1024) flush(bucket);
  }

  void flush_all() {
    for (std::size_t i = 0; i < paths_.size(); ++i) {
      flush(i);
      if (streams_[i]) {
        streams_[i]->close();
        if (!*streams_[i]) Rcpp::stop("Graph bucket close failed.");
        streams_[i].reset();
      }
    }
  }

  const std::string& path(std::size_t bucket) const {
    return paths_.at(bucket);
  }

  bool exists(std::size_t bucket) const { return created_.at(bucket); }

  template <typename Consume>
  void drain(std::size_t bucket, Consume consume) {
    flush(bucket);
    if (streams_[bucket]) {
      streams_[bucket]->close();
      if (!*streams_[bucket]) Rcpp::stop("Graph bucket close failed.");
      streams_[bucket].reset();
    }
    drained_[bucket] = true;
    if (!created_[bucket]) return;
    {
      RunReader<Record> reader(paths_[bucket]);
      Record record{};
      while (reader.next(record)) consume(record);
    }
    disk_->remove(paths_[bucket]);
  }

 private:
  void flush(std::size_t bucket) {
    auto& buffer = buffers_[bucket];
    if (buffer.empty()) return;
    const auto& path = paths_[bucket];
    if (!created_[bucket]) {
      streams_[bucket].reset(new std::ofstream(path, std::ios::binary));
      if (!*streams_[bucket]) Rcpp::stop("Cannot create graph bucket.");
      disk_->add(path);
      created_[bucket] = true;
    }
    const auto bytes = buffer.size() * sizeof(Record);
    streams_[bucket]->write(reinterpret_cast<const char*>(buffer.data()),
                            bytes);
    if (!*streams_[bucket]) Rcpp::stop("Graph bucket write failed.");
    disk_->written(path, bytes);
    buffer.clear();
  }

  GraphDiskPeak* disk_;
  std::vector<std::string> paths_;
  std::vector<std::vector<Record>> buffers_;
  std::vector<bool> created_;
  std::vector<bool> drained_;
  std::vector<std::unique_ptr<std::ofstream>> streams_;
};

class GraphBucketWork {
 public:
  explicit GraphBucketWork(const std::string& prefix,
                           std::string index_suffix = ".indices.u32")
      : prefix_(prefix), directory_(prefix + ".work"),
        index_suffix_(std::move(index_suffix)) {
    if (!std::filesystem::create_directory(directory_)) {
      Rcpp::stop("Fuzzy graph work directory already exists.");
    }
  }

  ~GraphBucketWork() {
    if (finished_) return;
    std::error_code error;
    std::filesystem::remove_all(directory_, error);
    for (const auto& suffix : {std::string(".offsets.u64"),
                              index_suffix_, std::string(".weights.f32")}) {
      std::filesystem::remove(prefix_ + suffix + ".part", error);
      std::filesystem::remove(prefix_ + suffix, error);
    }
  }

  const std::string& directory() const { return directory_; }
  void finish() { finished_ = true; }

 private:
  std::string prefix_;
  std::string directory_;
  std::string index_suffix_;
  bool finished_ = false;
};

void normalize_bucketed_affinity(const std::string& path,
                                 std::uint64_t edges,
                                 double mass) {
  std::fstream stream(path, std::ios::in | std::ios::out |
                           std::ios::binary);
  if (!stream) Rcpp::stop("Cannot normalize t-SNE affinities.");
  std::vector<float> values(65536);
  for (std::uint64_t first = 0; first < edges;) {
    const auto count = std::min<std::uint64_t>(
      values.size(), edges - first);
    const auto position = static_cast<std::streamoff>(first * 4);
    stream.seekg(position);
    stream.read(reinterpret_cast<char*>(values.data()), count * 4);
    if (!stream) Rcpp::stop("Cannot read t-SNE affinities.");
    for (std::uint64_t i = 0; i < count; ++i) {
      values[i] = static_cast<float>(values[i] * (0.5 / mass));
    }
    stream.seekp(position);
    stream.write(reinterpret_cast<const char*>(values.data()), count * 4);
    if (!stream) Rcpp::stop("Cannot write t-SNE affinities.");
    first += count;
    Rcpp::checkUserInterrupt();
  }
  stream.close();
  if (!stream) Rcpp::stop("Cannot close t-SNE affinities.");
}

template <typename Id>
struct UmapNeighbor {
  Id target;
  float weight;
};

static_assert(sizeof(UmapNeighbor<std::uint32_t>) == 8 &&
              sizeof(UmapNeighbor<std::uint64_t>) == 16 &&
              sizeof(GraphRowRecord<std::uint64_t>) == 24,
              "Unexpected UMAP graph scratch record sizes.");

template <typename Id>
struct UmapRowMerge {
  RunSink<std::uint64_t> offsets;
  RunSink<Id> indices;
  RunSink<float> weights;
  std::uint64_t edges = 0, max_degree = 0;
  std::uint64_t degree = 0;
  Id last_target = 0;

  UmapRowMerge(const std::string& path, const std::string& index_suffix,
               GraphDiskPeak& disk)
    : offsets(path + ".offsets.u64.part", &disk),
      indices(path + index_suffix + ".part", &disk),
      weights(path + ".weights.f32.part", &disk) {
    offsets.push(0);
  }

  void edge(Id target, float weight) {
    if (target <= last_target) Rcpp::stop("Repeated UMAP graph edge.");
    last_target = target;
    if (weight <= 0.0f) return;
    indices.push(target);
    weights.push(weight);
    ++edges;
    ++degree;
  }

  void finish_row() {
    offsets.push(edges);
    max_degree = std::max(max_degree, degree);
    degree = 0;
    last_target = 0;
  }

  void finish() {
    offsets.finish();
    indices.finish();
    weights.finish();
  }
};

template <typename Graph>
std::size_t umap_bucket_count(const Graph& graph, std::size_t capacity) {
  return std::min<std::uint64_t>(std::min<std::uint64_t>(64, graph.vertices()),
    std::max<std::uint64_t>(2, 1 + (graph.edges() - 1) / capacity));
}

template <typename Graph, typename Id>
void umap_outgoing_block(Graph& graph, std::uint64_t first,
    std::uint64_t rows, double mean, int workers, bool binary,
    std::vector<float>& distances, std::vector<UmapNeighbor<Id>>& outgoing) {
  const auto k = graph.k();
  graph.visit(first, rows,
    [&](std::uint64_t, Id target, float distance,
        std::uint64_t row, int column) {
      const auto position = row * k + column;
      if (!binary) distances[position] = distance;
      outgoing[position] = {target, 1.0f};
    });
  parallel_rows(rows, workers,
      [&](std::uint64_t begin, std::uint64_t end, int) {
    for (auto row = begin; row < end; ++row) {
      const auto* values = distances.data() + row * k;
      auto* edges = outgoing.data() + row * k;
      if (!binary) {
        const auto scale = umap_membership_scale(values, k, mean);
        for (int col = 0; col < k; ++col) {
          const auto d = values[col];
          edges[col].weight = d <= scale.rho ? 1.0f :
            std::exp(-(d - scale.rho) / scale.sigma);
        }
      }
      std::sort(edges, edges + k, [](const auto& a, const auto& b) {
        return a.target < b.target;
      });
    }
  });
}

#include "umap_pair_build.h"
#include "resident_umap_knn.h"

template <typename Id>
void umap_merge_bucket(GraphFile& outgoing,
    const std::vector<std::string>& runs, std::uint64_t first,
    std::uint64_t count, int k, UmapRowMerge<Id>& output) {
  const auto block_rows = std::max(1, 262144 / k);
  auto row = first;
  auto block_end = first;
  const unsigned char* block = nullptr;
  const auto current = [&]() {
    if (row == block_end) {
      const auto n = std::min<std::uint64_t>(block_rows, first + count - row);
      block = outgoing.read((row - first) * k * sizeof(UmapNeighbor<Id>),
        n * k * sizeof(UmapNeighbor<Id>));
      block_end += n;
    }
    return block;
  };
  int col = 0;
  const auto at = [&](int index) {
    UmapNeighbor<Id> value;
    std::memcpy(&value, current() + index * sizeof(value), sizeof(value));
    return value;
  };
  const auto flush = [&]() {
    for (; col < k; ++col) {
      const auto value = at(col);
      output.edge(value.target, value.weight);
    }
    output.finish_row();
    block += k * sizeof(UmapNeighbor<Id>);
    col = 0;
    ++row;
  };
  merge_graph_runs<GraphRowRecord<Id>>(runs, GraphRowLess<Id>{},
      [&](const GraphRowRecord<Id>& edge) {
    if (edge.source < row || edge.source >= first + count)
      Rcpp::stop("Incoming UMAP edge is outside its row block.");
    while (row < edge.source) flush();
    while (col < k && at(col).target < edge.target) {
      const auto value = at(col++);
      output.edge(value.target, value.weight);
    }
    float weight = edge.weight;
    if (col < k && at(col).target == edge.target) {
      const float other = at(col++).weight;
      weight = std::min(1.0f, umap_fuzzy_union(other, weight));
    }
    output.edge(edge.target, weight);
  });
  while (row < first + count) {
    flush();
    if ((row & 65535u) == 0) Rcpp::checkUserInterrupt();
  }
}

template <typename Graph>
List bucketed_umap_rows(Graph& graph, const std::string& prefix,
    const std::string& indices_path, const std::string& values_path,
    std::size_t capacity, int workers, bool binary, SEXP release_input) {
  using Id = typename Graph::Index;
  using Record = GraphRowRecord<Id>;
  using Less = GraphRowLess<Id>;
  const std::string suffix = sizeof(Id) == 8 ? ".indices.u64" : ".indices.u32";
  GraphBucketWork work(prefix, suffix);
  const auto& directory = work.directory();
  const auto n = graph.vertices();
  const auto k = graph.k();
  const auto input_bytes = checked_product(graph.edges(), sizeof(Id) + 4);
  const auto width = (n + umap_bucket_count(graph, capacity) - 1) /
    umap_bucket_count(graph, capacity);
  const auto count = (n + width - 1) / width;
  const bool consume = Rf_isFunction(release_input);
  GraphDiskPeak disk;
  disk.external(input_bytes);
  const auto mean = binary ? 0.0 :
    umap_mean_scan(graph, 0, "0", R_NilValue, 1);
  std::vector<std::unique_ptr<GraphRunSorter<Record, Less>>> incoming;
  std::vector<std::uint64_t> incoming_counts(count, 0);
  for (std::uint64_t i = 0; i < count; ++i) {
    incoming.emplace_back(new GraphRunSorter<Record, Less>(
      directory, "incoming_" + std::to_string(i), capacity / count,
      Less{}, {}, &disk));
  }
  const auto block_rows = std::max(1, 262144 / k);
  workers = std::min(block_rows,
    static_cast<int>(std::min<std::uint64_t>(width, workers)));
  std::vector<float> distances(block_rows * k);
  std::vector<UmapNeighbor<Id>> outgoing(distances.size());
  const auto path_for = [&](std::uint64_t i) {
    return directory + "/outgoing_" + std::to_string(i) + ".bin";
  };
  for (std::uint64_t part = 0; part < count; ++part) {
    const auto i = consume ? count - part - 1 : part;
    const auto begin = i * width + 1;
    const auto end = std::min(n, (i + 1) * width);
    const auto path = path_for(i);
    std::ofstream sink(path, std::ios::binary);
    if (!sink) Rcpp::stop("Cannot create UMAP outgoing block.");
    disk.add(path);
    auto remaining = end - begin + 1;
    while (remaining) {
      const auto rows = std::min<std::uint64_t>(block_rows, remaining);
      const auto first = consume ? begin + remaining - rows :
        end - remaining + 1;
      umap_outgoing_block(graph, first, rows, mean, workers, binary,
                          distances, outgoing);
      for (std::uint64_t local = 0; local < rows; ++local) {
        for (int j = 0; j < k; ++j) {
          const auto& edge = outgoing[local * k + j];
          const auto bucket = (edge.target - 1) / width;
          incoming[bucket]->push({edge.target,
            static_cast<Id>(first + local), edge.weight});
          ++incoming_counts[bucket];
        }
      }
      const auto offset = (first - begin) * k * sizeof(UmapNeighbor<Id>);
      const auto bytes = rows * k * sizeof(UmapNeighbor<Id>);
      if (consume) sink.seekp(static_cast<std::streamoff>(offset));
      sink.write(reinterpret_cast<const char*>(outgoing.data()), bytes);
      if (!sink) Rcpp::stop("Cannot write UMAP outgoing block.");
      disk.written(path, bytes);
      if (consume) {
        const auto retained = checked_product(first - 1, k);
        std::filesystem::resize_file(indices_path,
          checked_product(retained, sizeof(Id)));
        std::filesystem::resize_file(values_path, checked_product(retained, 4));
        disk.external(checked_product(retained, sizeof(Id) + 4));
      }
      remaining -= rows;
      Rcpp::checkUserInterrupt();
    }
    sink.close();
    if (!sink) Rcpp::stop("Cannot close UMAP outgoing block.");
  }
  graph.close();
  const double released = consume ? Rcpp::as<double>(
    Rcpp::Function(release_input)()) : 0;
  if (consume && released != input_bytes)
    Rcpp::stop("Consumed KNN byte count is invalid.");
  std::vector<std::vector<std::string>> runs(count);
  double live = static_cast<double>(
    sizeof(UmapNeighbor<Id>) + sizeof(Record)) * graph.edges();
  double peak = live;
  for (std::uint64_t i = 0; i < count; ++i) {
    runs[i] = incoming[i]->finish();
    const double incoming_records = static_cast<double>(incoming_counts[i]);
    const double outgoing_records = k * std::min(width, n - i * width);
    const double incoming_bytes = sizeof(Record) * incoming_records;
    const double outgoing_bytes = sizeof(UmapNeighbor<Id>) * outgoing_records;
    const double csr_bytes = (sizeof(Id) + sizeof(float)) *
      (incoming_records + outgoing_records);
    // Run reduction copies at most 32/63 of the incoming bytes.
    const double merge_bytes = runs[i].size() > 32 ?
      std::ceil(incoming_bytes * (32.0 / 63.0)) : 0.0;
    peak = std::max(peak, live + std::max(merge_bytes, csr_bytes));
    // A completed block retains its CSR and releases both scratch inputs.
    live += csr_bytes - (incoming_bytes + outgoing_bytes);
  }
  incoming.clear();
  const double disk_budget = peak + 8.0 * (n + 1);
  check_graph_sort_space(directory, disk, disk_budget, false);
  UmapRowMerge<Id> output(prefix, suffix, disk);
  for (std::uint64_t i = 0; i < count; ++i) {
    const auto path = path_for(i);
    const auto rows = std::min(width, n - i * width);
    const auto label = "incoming_" + std::to_string(i);
    auto sources = reduce_graph_runs<Record>(std::move(runs[i]),
      directory, label, Less{}, &disk);
    {
      GraphFile forward(path, rows * k * sizeof(UmapNeighbor<Id>), "stream");
      umap_merge_bucket(forward, sources, i * width + 1, rows, k, output);
    }
    disk.remove(path);
    for (const auto& run : sources) disk.remove(run);
    Rcpp::checkUserInterrupt();
  }
  output.finish();
  if (disk.peak() > disk_budget || !std::filesystem::is_empty(directory))
    Rcpp::stop("UMAP row merge exceeded its disk budget or left work files.");
  for (const auto& path : {prefix + ".offsets.u64", prefix + suffix,
                           prefix + ".weights.f32"}) {
    std::filesystem::rename(path + ".part", path);
  }
  std::filesystem::remove(directory);
  work.finish();
  return List::create(
    Rcpp::Named("n_vertices") = static_cast<double>(n),
    Rcpp::Named("n_edges") = static_cast<double>(output.edges),
    Rcpp::Named("max_degree") = static_cast<double>(output.max_degree),
    Rcpp::Named("disk_budget_bytes") = disk_budget,
    Rcpp::Named("peak_sort_payload_bytes") = disk.peak(),
    Rcpp::Named("peak_with_knn_bytes") = disk.peak_with_external(),
    Rcpp::Named("released_input_bytes") = released,
    Rcpp::Named("membership_workers") = workers,
    Rcpp::Named("merge") = "outgoing_incoming_row_blocks");
}

List bucketed_tsne_affinities(KnnGraphSource& graph,
                               const std::string& output_prefix,
                               const std::string& indices_path,
                               const std::string& values_path,
                               std::size_t capacity,
                               double perplexity, int n_threads,
                               SEXP release_input) {
  GraphBucketWork work(output_prefix);
  const auto& directory = work.directory();
  const auto count = static_cast<std::size_t>(std::min<std::uint64_t>(
    std::min<std::uint64_t>(64, graph.vertices()),
    std::max<std::uint64_t>(2,
      (graph.edges() + capacity - 1) / capacity)));
  const auto width = (graph.vertices() + count - 1) / count;
  const auto bucket = [&](std::uint64_t row) {
    return std::min<std::size_t>((row - 1) / width, count - 1);
  };
  GraphDiskPeak disk;
  const auto input_bytes = checked_product(graph.edges(), 8);
  disk.external(input_bytes);
  std::vector<std::unique_ptr<GraphRunSorter<PairRecord, PairLess>>>
    pair_sorters;
  pair_sorters.reserve(count);
  const auto pair_capacity = std::max<std::size_t>(1, capacity / count);
  for (std::size_t i = 0; i < count; ++i) {
    pair_sorters.emplace_back(new GraphRunSorter<PairRecord, PairLess>(
      directory, "pairs_sort_" + std::to_string(i), pair_capacity,
      PairLess{}, {}, &disk));
  }
  std::vector<fastembedr::TsneBucketCounts> traffic(count);
  constexpr int input_edges = 1048576;
  const auto block_rows = std::max(1, input_edges / graph.k());
  std::vector<float> distances(input_edges + graph.k());
  std::vector<std::uint32_t> targets(input_edges + graph.k());
  std::vector<float> probabilities(distances.size());
  const bool consume = Rf_isFunction(release_input);
  std::uint64_t remaining = graph.vertices();
  for (std::uint64_t first = 1; first <= graph.vertices();) {
    if (consume) first = remaining - std::min<std::uint64_t>(
      block_rows, remaining) + 1;
    const auto rows = std::min<std::uint64_t>(
      block_rows, consume ? remaining : graph.vertices() - first + 1);
    graph.visit(first, rows,
      [&](std::uint64_t, std::uint32_t target, float distance,
          std::uint64_t row, int col) {
        const auto pos = row * graph.k() + col;
        distances[pos] = distance;
        targets[pos] = target;
      });
    parallel_rows(rows, n_threads,
        [&](std::uint64_t begin, std::uint64_t end, int) {
          for (auto row = begin; row < end; ++row) {
            const auto pos = row * graph.k();
            tsne_row_probabilities_float(distances.data() + pos,
              graph.k(), perplexity, probabilities.data() + pos);
          }
        });
    for (std::uint64_t row = 0; row < rows; ++row) {
      const auto source = first + row;
      const auto pos = row * graph.k();
      for (int col = 0; col < graph.k(); ++col) {
        const auto target = targets[pos + col];
        const float weight = probabilities[pos + col];
        const auto low = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(source, target));
        const auto high = static_cast<std::uint32_t>(
          std::max<std::uint64_t>(source, target));
        const auto first_bucket = bucket(low);
        const auto last_bucket = bucket(high);
        ++traffic[first_bucket].pairs;
        if (first_bucket != last_bucket) {
          ++traffic[first_bucket].outgoing;
          ++traffic[last_bucket].incoming;
        }
        pair_sorters[first_bucket]->push({low, high, std::copysign(weight,
          source == low ? 1.0f : -1.0f)});
      }
    }
    if (consume) {
      const auto bytes = checked_product(
        checked_product(first - 1, graph.k()), 4);
      std::filesystem::resize_file(indices_path, bytes);
      std::filesystem::resize_file(values_path, bytes);
      disk.external(2 * bytes);
      remaining = first - 1;
      if (!remaining) break;
    } else {
      first += rows;
    }
    Rcpp::checkUserInterrupt();
  }
  std::vector<std::vector<std::string>> pair_runs(count);
  for (std::size_t i = 0; i < count; ++i) {
    pair_runs[i] = pair_sorters[i]->finish();
  }
  pair_sorters.clear();
  double released_input_bytes = 0;
  if (consume) {
    graph.close();
    Rcpp::Function release(release_input);
    released_input_bytes = Rcpp::as<double>(release());
    if (released_input_bytes != input_bytes) {
      Rcpp::stop("Consumed KNN byte count is invalid.");
    }
  }
  static_assert(sizeof(PairRecord) == 12 && sizeof(RowRecord) == 12,
                "Unexpected t-SNE graph scratch record sizes.");
  const double disk_budget = fastembedr::tsne_bucket_disk_budget(
    traffic, graph.edges(), graph.vertices(), capacity);
  check_graph_sort_space(directory, disk, disk_budget, false);
  GraphBucketWriter<RowRecord> row_buckets(directory, "rows", count,
                                            &disk);
  const auto offsets_path = output_prefix + ".offsets.u64";
  const auto output_indices = output_prefix + ".indices.u32";
  const auto weights_path = output_prefix + ".weights.f32";
  RunSink<std::uint64_t> offsets(offsets_path + ".part", &disk);
  RunSink<std::uint32_t> indices(output_indices + ".part", &disk);
  RunSink<float> weights(weights_path + ".part", &disk);
  offsets.push(0);
  std::uint64_t source = 1;
  std::uint64_t edges = 0;
  std::uint64_t degree = 0;
  std::uint64_t max_degree = 0;
  std::uint32_t last_target = 0;
  double total_mass = 0;
  for (std::size_t i = 0; i < count; ++i) {
    GraphRunSorter<RowRecord, RowLess> rows(directory,
      "rows_sort_" + std::to_string(i), capacity, RowLess{}, {}, &disk);
    if (!pair_runs[i].empty()) {
      check_graph_sort_space(directory, disk,
        disk.current() + sizeof(PairRecord) * traffic[i].pairs,
        false);
      auto runs = reduce_graph_runs<PairRecord>(pair_runs[i], directory,
        "pairs_sort_" + std::to_string(i), PairLess{}, &disk);
      PairRecord current{};
      float forward = 0.0f;
      float backward = 0.0f;
      std::uint32_t seen = 0;
      auto emit = [&]() {
        if (!seen) return;
        const float weight = forward + backward;
        if (weight <= 0.0f) return;
        rows.push({current.source, current.target, weight});
        if (bucket(current.target) == i) {
          rows.push({current.target, current.source, weight});
        } else {
          row_buckets.push(bucket(current.target),
            {current.target, current.source, weight});
        }
        total_mass += weight;
      };
      merge_graph_runs<PairRecord>(runs, PairLess{},
        [&](const PairRecord& edge) {
          if (seen && (edge.source != current.source ||
                       edge.target != current.target)) {
            emit();
            seen = 0;
            forward = backward = 0.0f;
          }
          current = edge;
          const bool reverse = std::signbit(edge.weight);
          const auto bit = reverse ? 2u : 1u;
          if (seen & bit) {
            Rcpp::stop("Graph has duplicate directed pair edges.");
          }
          seen |= bit;
          if (reverse) backward = std::fabs(edge.weight);
          else forward = edge.weight;
        }, &disk);
      emit();
    }
    row_buckets.drain(i, [&](const RowRecord& edge) {
      rows.push(edge);
    });
    auto row_runs = rows.finish();
    row_runs = reduce_graph_runs<RowRecord>(row_runs, directory,
      "rows_sort_" + std::to_string(i), RowLess{}, &disk);
    merge_graph_runs<RowRecord>(row_runs, RowLess{},
      [&](const RowRecord& edge) {
        if (edge.source < source || edge.source > graph.vertices() ||
            edge.target < 1 || edge.target > graph.vertices() ||
            edge.source == edge.target) {
          Rcpp::stop("Fuzzy graph row sort produced invalid edges.");
        }
        while (source < edge.source) {
          offsets.push(edges);
          max_degree = std::max(max_degree, degree);
          ++source;
          degree = 0;
          last_target = 0;
        }
        if (edge.target <= last_target) {
          Rcpp::stop("Fuzzy graph row has duplicate edges.");
        }
        indices.push(edge.target);
        weights.push(edge.weight);
        ++edges;
        ++degree;
        last_target = edge.target;
      }, &disk);
    const auto end_row = std::min<std::uint64_t>(
      graph.vertices(), (i + 1) * width);
    while (source <= end_row) {
      offsets.push(edges);
      max_degree = std::max(max_degree, degree);
      ++source;
      degree = 0;
      last_target = 0;
    }
    Rcpp::checkUserInterrupt();
  }
  if (!std::isfinite(total_mass) || total_mass <= 0.0) {
    Rcpp::stop("t-SNE affinity normalization failed.");
  }
  row_buckets.flush_all();
  offsets.finish();
  indices.finish();
  weights.finish();
  normalize_bucketed_affinity(weights_path + ".part", edges, total_mass);
  if (!std::filesystem::is_empty(directory)) {
    Rcpp::stop("Bucketed graph sort left work files.");
  }
  if (disk.peak() > disk_budget) {
    Rcpp::stop("Bucketed graph sort exceeded its disk budget.");
  }
  for (const auto& path : {offsets_path, output_indices, weights_path}) {
    std::filesystem::rename(path + ".part", path);
  }
  std::filesystem::remove(directory);
  work.finish();
  return List::create(
    Rcpp::Named("n_vertices") = static_cast<double>(graph.vertices()),
    Rcpp::Named("n_edges") = static_cast<double>(edges),
    Rcpp::Named("max_degree") = static_cast<double>(max_degree),
    Rcpp::Named("disk_budget_bytes") = disk_budget,
    Rcpp::Named("peak_sort_payload_bytes") = disk.peak(),
    Rcpp::Named("peak_with_knn_bytes") = disk.peak_with_external(),
    Rcpp::Named("released_input_bytes") = released_input_bytes);
}

template <typename Graph>
List restartable_graph_sort(Graph& graph, const std::string& output_prefix,
    double memory_limit_bytes, bool tsne, bool binary, double perplexity,
    int n_threads, bool resume, double completed_rows,
    const Rcpp::CharacterVector& resume_runs, const std::string& resume_phase,
    double resume_mass, int checkpoint_every, SEXP progress,
    bool defer_publication) {
  using Id = typename Graph::Index;
  using Record = GraphRowRecord<Id>;
  const auto k = graph.k();
  const auto capacity = static_cast<std::size_t>(
    std::min(memory_limit_bytes * 0.25, 512.0 * 1024 * 1024) /
      sizeof(Record));
  const auto directory = output_prefix + ".work";
  const auto offsets_path = output_prefix + ".offsets.u64";
  const auto indices_out = output_prefix +
    (sizeof(Id) == 8 ? ".indices.u64" : ".indices.u32");
  const auto other_indices = output_prefix +
    (sizeof(Id) == 8 ? ".indices.u32" : ".indices.u64");
  if (std::filesystem::exists(other_indices) ||
      std::filesystem::exists(other_indices + ".part")) {
    Rcpp::stop("Fuzzy graph output or partial file already exists.");
  }
  constexpr auto max_exact = UINT64_C(9007199254740991);
  if (graph.edges() > max_exact)
    Rcpp::stop("Graph input edge count exceeds exact R numeric range.");
  const auto weights_out = output_prefix + ".weights.f32";
  for (const auto& path : {offsets_path, indices_out, weights_out}) {
    if (std::filesystem::exists(path) ||
        (!resume && std::filesystem::exists(path + ".part"))) {
      Rcpp::stop("Fuzzy graph output or partial file already exists.");
    }
  }
  const auto rows_per_block = std::max(1, 65536 / k);
  const bool resume_reduced = resume_phase == "pairs_reduced";
  const bool resume_reduced_rows = resume_phase == "rows_reduced";
  const bool resume_rows = resume_phase == "rows_generated" ||
    resume_reduced_rows;
  if (!std::isfinite(completed_rows) || completed_rows < 0 ||
      completed_rows > graph.vertices() ||
      completed_rows != std::floor(completed_rows) ||
      (completed_rows != graph.vertices() &&
       static_cast<std::uint64_t>(completed_rows) % rows_per_block != 0) ||
      (resume_phase != "pairs_input" && !resume_reduced &&
       !resume_rows) ||
      ((resume_reduced || resume_rows) && (!resume ||
       completed_rows != graph.vertices() || resume_runs.size() == 0)) ||
      !std::isfinite(resume_mass) || resume_mass < 0 ||
      (!resume_rows && resume_mass != 0) ||
      (resume_rows && tsne && resume_mass <= 0) ||
      (resume && !Rf_isFunction(progress)) ||
      (Rf_isFunction(progress) && checkpoint_every < 1) ||
      (!Rf_isFunction(progress) && checkpoint_every != 0)) {
    Rcpp::stop("Invalid graph sort checkpoint controls.");
  }
  std::vector<std::string> saved_runs;
  for (R_xlen_t i = 0; i < resume_runs.size(); ++i) {
    const auto saved = Rcpp::as<std::string>(resume_runs[i]);
    const auto name = std::filesystem::path(saved).filename().string();
    const auto expected = (resume_reduced || resume_rows) ?
      directory + "/" + name :
      directory + "/pairs_run_" + std::to_string(i) + ".bin";
    if (resume_reduced &&
        ((name.rfind("pairs_merge_", 0) != 0 &&
          name.rfind("pairs_run_", 0) != 0) ||
         name.size() < 5 || name.substr(name.size() - 4) != ".bin")) {
      Rcpp::stop("Reduced graph run path is invalid.");
    }
    if (resume_phase == "rows_generated" &&
        (name.rfind("rows_run_", 0) != 0 ||
         name.size() < 5 || name.substr(name.size() - 4) != ".bin")) {
      Rcpp::stop("Row graph run path is invalid.");
    }
    if (resume_reduced_rows &&
        ((name.rfind("rows_merge_", 0) != 0 &&
          name.rfind("rows_run_", 0) != 0) ||
         name.size() < 5 || name.substr(name.size() - 4) != ".bin")) {
      Rcpp::stop("Reduced row run path is invalid.");
    }
    std::error_code path_error;
    if (!std::filesystem::equivalent(saved, expected, path_error) ||
        path_error) {
      Rcpp::stop("Graph sort checkpoint run path is invalid.");
    }
    saved_runs.push_back(
      std::filesystem::path(expected).generic_string());
  }
  const std::unordered_set<std::string> retained(
    saved_runs.begin(), saved_runs.end());
  if (resume) {
    if (!std::filesystem::is_directory(directory)) {
      if (completed_rows != 0 || !saved_runs.empty() ||
          !std::filesystem::create_directory(directory)) {
        Rcpp::stop("Graph sort work directory is missing.");
      }
    }
    for (const auto& entry :
         std::filesystem::directory_iterator(directory)) {
      const auto path = entry.path().generic_string();
      if (retained.count(path) != 0) continue;
      const auto name = entry.path().filename().string();
      if (!entry.is_regular_file() ||
          (name.rfind("pairs_run_", 0) != 0 &&
           name.rfind("pairs_merge_", 0) != 0 &&
           name.rfind("rows_run_", 0) != 0 &&
           name.rfind("rows_merge_", 0) != 0)) {
        Rcpp::stop("Graph sort work directory contains unknown files.");
      }
      std::filesystem::remove(path);
    }
    for (const auto& path : {offsets_path, indices_out, weights_out}) {
      const auto part = path + ".part";
      if (std::filesystem::is_symlink(part) ||
          (std::filesystem::exists(part) &&
           !std::filesystem::is_regular_file(part))) {
        Rcpp::stop("Graph sort output draft is not an owned regular file.");
      }
      std::filesystem::remove(part);
    }
  } else if (!std::filesystem::create_directory(directory)) {
    Rcpp::stop("Fuzzy graph work directory already exists.");
  }
  GraphDiskPeak disk;
  for (const auto& entry :
       std::filesystem::directory_iterator(directory)) {
    disk.add(entry.path().generic_string());
  }
  std::vector<std::string> row_runs = resume_rows ? saved_runs :
    std::vector<std::string>{};
  double total_mass = resume_mass;
  double disk_budget = 0;
  if (!resume_rows) {
  GraphRunSorter<Record, GraphPairLess<Id>> pairs(
    directory, "pairs", capacity, GraphPairLess<Id>{}, saved_runs, &disk);
  const auto block_items = static_cast<std::size_t>(rows_per_block) * k;
  std::vector<float> distances(tsne ? block_items : 0);
  std::vector<float> probabilities(tsne ? block_items : 0);
  std::vector<Id> targets(tsne ? block_items : 0);
  std::uint64_t block = 0;
  for (std::uint64_t first =
       static_cast<std::uint64_t>(completed_rows) + 1;
       first <= graph.vertices();) {
    const auto count = std::min<std::uint64_t>(
      rows_per_block, graph.vertices() - first + 1);
    graph.visit(first, count,
      [&](std::uint64_t source, Id target,
          float weight, std::uint64_t row, int column) {
      if (tsne) {
        const auto pos = static_cast<std::size_t>(row) * k + column;
        distances[pos] = weight;
        targets[pos] = target;
        return;
      }
      const auto low = static_cast<Id>(
        std::min<std::uint64_t>(source, target));
      const auto high = static_cast<Id>(
        std::max<std::uint64_t>(source, target));
      pairs.push({low, high, std::copysign(binary ? 1.0f : weight,
        source == low ? 1.0f : -1.0f)});
    });
    if (tsne) {
      parallel_rows(count, n_threads,
        [&](std::uint64_t begin, std::uint64_t end, int) {
        for (auto row = begin; row < end; ++row) {
          const auto pos = static_cast<std::size_t>(row) * k;
          tsne_row_probabilities_float(distances.data() + pos, k,
                                       perplexity, probabilities.data() + pos);
        }
      });
      for (std::uint64_t row = 0; row < count; ++row) {
        const auto source = first + row;
        const auto pos = static_cast<std::size_t>(row) * k;
        for (int j = 0; j < k; ++j) {
          const auto low = static_cast<Id>(
            std::min<std::uint64_t>(source, targets[pos + j]));
          const auto high = static_cast<Id>(
            std::max<std::uint64_t>(source, targets[pos + j]));
          pairs.push({low, high, std::copysign(
            probabilities[pos + j],
            source == low ? 1.0f : -1.0f)});
        }
      }
    }
    first += count;
    if (Rf_isFunction(progress) &&
        (++block % checkpoint_every == 0 || first > graph.vertices())) {
      Rcpp::Function callback(progress);
      callback(static_cast<double>(first - 1),
               Rcpp::wrap(pairs.checkpoint()));
    }
    Rcpp::checkUserInterrupt();
  }
  const auto original_runs = pairs.finish();
  if (Rf_isFunction(progress) && completed_rows == graph.vertices()) {
    Rcpp::Function callback(progress);
    callback(completed_rows, Rcpp::wrap(original_runs));
  }
  std::function<void(const std::vector<std::string>&)> pair_checkpoint;
  if (Rf_isFunction(progress)) {
    pair_checkpoint = [&](const std::vector<std::string>& runs) {
      Rcpp::Function callback(progress);
      callback(static_cast<double>(graph.vertices()),
               Rcpp::wrap(runs), "pairs_reduced");
    };
  }
  auto pair_runs = reduce_graph_runs<Record>(
    original_runs, directory, "pairs", GraphPairLess<Id>{}, &disk,
    pair_checkpoint);
  std::uint64_t unique_pairs = 0;
  Record previous_pair{};
  bool have_pair = false;
  float first_weight = 0.0f;
  float second_weight = 0.0f;
  std::uint32_t directions = 0;
  std::uint64_t counted_edges = 0;
  std::uint64_t next_count_check = 65536;
  int next_count_report = 10;
  auto count_pair = [&]() {
    if (have_pair && first_weight + second_weight > 0.0f) {
      ++unique_pairs;
    }
  };
  merge_graph_runs<Record>(pair_runs, GraphPairLess<Id>{},
    [&](const Record& edge) {
      if (!have_pair || edge.source != previous_pair.source ||
          edge.target != previous_pair.target) {
        count_pair();
        first_weight = second_weight = 0.0f;
        directions = 0;
      }
      const bool backward_edge = std::signbit(edge.weight);
      const auto bit = backward_edge ? 2u : 1u;
      if ((directions & bit) != 0) {
        Rcpp::stop("Graph has duplicate directed pair edges.");
      }
      directions |= bit;
      if (backward_edge) second_weight = std::fabs(edge.weight);
      else first_weight = edge.weight;
      previous_pair = edge;
      have_pair = true;
      ++counted_edges;
      if (counted_edges == next_count_check) {
        report_graph_progress("Distinct pair count", counted_edges,
                              graph.edges(), next_count_report);
        next_count_check += 65536;
      }
    });
  count_pair();
  report_graph_progress("Distinct pair count", counted_edges,
                        graph.edges(), next_count_report);
  if (unique_pairs > max_exact / 2)
    Rcpp::stop("Graph output edge count exceeds exact R numeric range.");
  disk_budget = graph_sort_budget<Id>(graph.edges(), unique_pairs,
                                      graph.vertices());
  check_graph_sort_space(directory, disk, std::max(
    sizeof(Record) * (static_cast<double>(graph.edges()) +
                       2.0 * unique_pairs),
    graph_sort_row_budget<Id>(unique_pairs)) +
      8.0 * (graph.vertices() + 1), !Rf_isFunction(progress));
  Rcpp::Rcout << "  Graph pair sorting: 100%\n";
  GraphRunSorter<Record, GraphRowLess<Id>> rows(
    directory, "rows", capacity, GraphRowLess<Id>{}, {}, &disk);
  Record current{};
  float forward = 0.0f;
  float backward = 0.0f;
  std::uint32_t seen = 0;
  auto emit_pair = [&]() {
    if (seen == 0) return;
    const float weight = tsne ? forward + backward :
      std::min(1.0f, umap_fuzzy_union(forward, backward));
    if (weight > 0.0f) {
      rows.push({current.source, current.target, weight});
      rows.push({current.target, current.source, weight});
      if (tsne) total_mass += weight;
    }
  };
  merge_graph_runs<Record>(pair_runs, GraphPairLess<Id>{},
    [&](const Record& edge) {
      if (seen != 0 && (edge.source != current.source ||
                        edge.target != current.target)) {
        emit_pair();
        seen = 0;
        forward = backward = 0.0f;
      }
      current = edge;
      const bool backward_edge = std::signbit(edge.weight);
      const auto bit = backward_edge ? 2u : 1u;
      if ((seen & bit) != 0) {
        Rcpp::stop("Graph has duplicate directed pair edges.");
      }
      seen |= bit;
      if (backward_edge) backward = std::fabs(edge.weight);
      else forward = edge.weight;
    });
  emit_pair();
  if (tsne && (!std::isfinite(total_mass) || total_mass <= 0.0)) {
    Rcpp::stop("t-SNE affinity normalization failed.");
  }
  row_runs = rows.finish();
  if (row_runs.empty()) Rcpp::stop("Graph has no positive edges.");
  if (Rf_isFunction(progress)) {
    Rcpp::Function callback(progress);
    callback(static_cast<double>(graph.vertices()),
             Rcpp::wrap(row_runs), "rows_generated", total_mass);
  }
  for (const auto& path : pair_runs) disk.remove(path);
  for (const auto& path : original_runs) disk.remove(path);
  }
  if (row_runs.empty()) Rcpp::stop("Graph has no positive edges.");
  if (resume_rows) {
    std::uint64_t row_bytes = 0;
    for (const auto& path : row_runs) {
      row_bytes += std::filesystem::file_size(path);
    }
    if (row_bytes % (2 * sizeof(Record)) != 0) {
      Rcpp::stop("Graph row runs have invalid pair count.");
    }
    const auto unique = row_bytes / (2 * sizeof(Record));
    if (unique > max_exact / 2 || unique > graph.edges())
      Rcpp::stop("Graph row runs exceed their expected edge count.");
    disk_budget = graph_sort_budget<Id>(graph.edges(), unique,
                                        graph.vertices());
    check_graph_sort_space(directory, disk,
      graph_sort_row_budget<Id>(unique) + 8.0 * (graph.vertices() + 1),
      false);
  }
  std::function<void(const std::vector<std::string>&)> row_checkpoint;
  if (Rf_isFunction(progress)) {
    row_checkpoint = [&](const std::vector<std::string>& runs) {
      Rcpp::Function callback(progress);
      callback(static_cast<double>(graph.vertices()),
               Rcpp::wrap(runs), "rows_reduced", total_mass);
    };
  }
  row_runs = reduce_graph_runs<Record>(
    row_runs, directory, "rows", GraphRowLess<Id>{}, &disk,
    row_checkpoint);
  Rcpp::Rcout << "  Graph symmetrization and row sorting: 100%\n";
  RunSink<std::uint64_t> offsets(offsets_path + ".part", &disk);
  RunSink<Id> indices(indices_out + ".part", &disk);
  RunSink<float> weights(weights_out + ".part", &disk);
  offsets.push(0);
  std::uint64_t source_row = 1;
  std::uint64_t edge_count = 0;
  std::uint64_t degree = 0;
  std::uint64_t max_degree = 0;
  Id last_target = 0;
  merge_graph_runs<Record>(row_runs, GraphRowLess<Id>{},
    [&](const Record& edge) {
      if (edge.source < source_row || edge.source > graph.vertices() ||
          edge.target < 1 || edge.target > graph.vertices() ||
          edge.source == edge.target) {
        Rcpp::stop("Fuzzy graph row sort produced invalid edges.");
      }
      while (source_row < edge.source) {
        offsets.push(edge_count);
        max_degree = std::max(max_degree, degree);
        ++source_row;
        degree = 0;
        last_target = 0;
      }
      if (edge.target <= last_target) {
        Rcpp::stop("Fuzzy graph row has duplicate edges.");
      }
      indices.push(edge.target);
      weights.push(tsne ?
        static_cast<float>(edge.weight * (0.5 / total_mass)) :
        edge.weight);
      ++degree;
      ++edge_count;
      last_target = edge.target;
    });
  while (source_row <= graph.vertices()) {
    offsets.push(edge_count);
    max_degree = std::max(max_degree, degree);
    ++source_row;
    degree = 0;
  }
  offsets.finish();
  indices.finish();
  weights.finish();
  if (disk.peak() > disk_budget)
    Rcpp::stop("Graph sort exceeded its disk budget.");
  if (!defer_publication) {
    for (const auto& path : row_runs) disk.remove(path);
    for (const auto& path : {offsets_path, indices_out, weights_out}) {
      std::filesystem::rename(path + ".part", path);
    }
    for (const auto& entry : std::filesystem::directory_iterator(directory))
      Rcpp::stop("Graph sort left a work file: " +
                 entry.path().filename().string());
    std::filesystem::remove(directory);
  }
  Rcpp::Rcout << "  Graph CSR output: 100%\n";
  return List::create(
    Rcpp::Named("n_vertices") = static_cast<double>(graph.vertices()),
    Rcpp::Named("n_edges") = static_cast<double>(edge_count),
    Rcpp::Named("max_degree") = static_cast<double>(max_degree),
    Rcpp::Named("disk_budget_bytes") = disk_budget,
    Rcpp::Named("peak_sort_payload_bytes") = disk.peak(),
    Rcpp::Named("scratch_record_bytes") = static_cast<int>(sizeof(Record)));
}

}  // namespace

// [[Rcpp::export]]
double massive_umap_pair_build_cpp(std::string indices, std::string distances,
    double n, int k, std::string prefix, double budget, int workers,
    SEXP corrections = R_NilValue) {
  if (!std::isfinite(budget) || budget < 1 || budget > 9007199254740991. ||
      workers < 1 || workers > 256 || k < 1 || k > 65536)
    Rcpp::stop("Invalid reciprocal UMAP build controls.");
  require_little_endian();
  KnnGraphSource graph(indices, distances, n, k, "stream", "distance");
  graph.set_corrections(corrections);
  return umap_pairs::build(graph, prefix, static_cast<std::uint64_t>(budget),
                           workers);
}

// [[Rcpp::export]]
List massive_symmetrize_graph_cpp(std::string indices_path,
                                 std::string values_path,
                                 double n_vertices, int k,
                                 std::string output_prefix,
                                 double memory_limit_bytes,
                                 std::string method,
                                 double perplexity,
                                 int n_threads,
                                 bool resume,
                                 double completed_rows,
                                 Rcpp::CharacterVector resume_runs,
                                 std::string resume_phase,
                                 double resume_mass,
                                 int checkpoint_every,
                                 SEXP progress,
                                 SEXP release_input = R_NilValue,
                                 bool defer_publication = false,
                                 SEXP corrections = R_NilValue) {
  require_little_endian();
  if (!Rf_isNull(release_input) && !Rf_isFunction(release_input)) {
    Rcpp::stop("KNN release callback must be a function or NULL.");
  }
  const bool tsne = method == "tsne" || method == "tsne_bucketed";
  const bool binary = method == "umap_binary" ||
    method == "umap_binary_bucketed";
  const bool bucketed = method == "umap_bucketed" ||
    method == "umap_binary_bucketed" || method == "tsne_bucketed";
  if (!tsne && !binary && method != "umap" && !bucketed) {
    Rcpp::stop("Unsupported graph sort method.");
  }
  if (defer_publication && (bucketed || !Rf_isFunction(progress)))
    Rcpp::stop("Deferred graph publication requires a global checkpoint.");
  if (tsne && (!std::isfinite(perplexity) || perplexity <= 0.0 ||
               perplexity > k)) {
    Rcpp::stop("t-SNE perplexity must be positive and at most k.");
  }
  if (n_threads < 1 || n_threads > 256 ||
      (!tsne && !bucketed && n_threads != 1)) {
    Rcpp::stop("Invalid graph-sorting worker count.");
  }
  if (!std::isfinite(memory_limit_bytes) ||
      memory_limit_bytes < 64.0 * 1024 * 1024) {
    Rcpp::stop("Fuzzy graph sorting needs at least 64 MB RAM budget.");
  }
  if (bucketed) {
    if (resume || completed_rows != 0 || resume_runs.size() ||
        resume_phase != "pairs_input" || resume_mass != 0 ||
        Rf_isFunction(progress)) {
      Rcpp::stop("Bucketed graph sort does not support checkpointing.");
    }
    for (const auto& suffix : {".offsets.u64", ".indices.u32",
                               ".indices.u64", ".weights.f32"}) {
      if (std::filesystem::exists(output_prefix + suffix) ||
          std::filesystem::exists(output_prefix + suffix + ".part")) {
        Rcpp::stop("Fuzzy graph output or partial file already exists.");
      }
    }
    if (!tsne) {
      return with_fixed_knn_source(indices_path, values_path, n_vertices, k,
        "stream", "distance", [&](auto& graph, auto) {
          graph.set_corrections(corrections);
          using Id = typename std::decay_t<decltype(graph)>::Index;
          const auto row_capacity = static_cast<std::size_t>(
            std::min(memory_limit_bytes * 0.375, 2048.0 * 1024 * 1024) /
            sizeof(GraphRowRecord<Id>));
          return bucketed_umap_rows(graph, output_prefix, indices_path,
            values_path, row_capacity, n_threads, binary, release_input);
        });
    }
    if (n_vertices > std::numeric_limits<std::int32_t>::max()) {
      Rcpp::stop("Wide t-SNE affinities require the global sort.");
    }
    const auto capacity = static_cast<std::size_t>(
      std::min(memory_limit_bytes * 0.25, 4096.0 * 1024 * 1024) /
        sizeof(PairRecord));
    KnnGraphSource graph(indices_path, values_path, n_vertices,
                         k, "stream", "distance");
    graph.set_corrections(corrections);
    return bucketed_tsne_affinities(graph, output_prefix,
      indices_path, values_path, capacity, perplexity, n_threads,
      release_input);
  }
  if (Rf_isFunction(release_input)) {
    Rcpp::stop("KNN consumption requires bucketed graph sorting.");
  }
  return with_fixed_knn_source(indices_path, values_path, n_vertices, k,
    "stream", tsne || binary ? "distance" : "weight", [&](auto& graph, auto) {
      graph.set_corrections(corrections);
      return restartable_graph_sort(graph, output_prefix, memory_limit_bytes,
        tsne, binary, perplexity, n_threads, resume, completed_rows,
        resume_runs, resume_phase, resume_mass, checkpoint_every, progress,
        defer_publication);
    });
}

namespace {

std::string graph_file_identity(const std::string& path, bool input) {
  const auto message = "Cannot identify graph " +
    std::string(input ? "input file: " : "publication file: ") + path;
  std::ostringstream identity;
#if defined(__unix__) || defined(__APPLE__)
  struct stat info {};
  const int status = input ? stat(path.c_str(), &info) :
    lstat(path.c_str(), &info);
  if (status != 0 || !S_ISREG(info.st_mode)) Rcpp::stop(message);
  identity << info.st_dev << '/' << info.st_ino << '/' << info.st_size;
#ifdef __APPLE__
  const auto modified = info.st_mtimespec;
  const auto changed = info.st_ctimespec;
#else
  const auto modified = info.st_mtim;
  const auto changed = info.st_ctim;
#endif
  identity << '/' << modified.tv_sec << '/' << modified.tv_nsec;
  if (input) identity << '/' << changed.tv_sec << '/' << changed.tv_nsec;
#elif defined(_WIN32)
  const auto wide = std::filesystem::u8path(path).wstring();
  const HANDLE file = CreateFileW(wide.c_str(), FILE_READ_ATTRIBUTES,
    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
    OPEN_EXISTING, input ? 0 : FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
  if (file == INVALID_HANDLE_VALUE) Rcpp::stop(message);
  BY_HANDLE_FILE_INFORMATION info {};
  FILE_BASIC_INFO basic {};
  const bool ok = GetFileInformationByHandle(file, &info) &&
    (!input || GetFileInformationByHandleEx(file, FileBasicInfo,
      &basic, sizeof(basic)));
  CloseHandle(file);
  if (!ok || (info.dwFileAttributes &
      (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)))
    Rcpp::stop(message);
  identity << info.dwVolumeSerialNumber << '/' << info.nFileIndexHigh
    << '/' << info.nFileIndexLow << '/' << info.nFileSizeHigh
    << '/' << info.nFileSizeLow << '/' << info.ftLastWriteTime.dwHighDateTime
    << '/' << info.ftLastWriteTime.dwLowDateTime;
  if (input) identity << '/' << basic.ChangeTime.QuadPart;
#else
  Rcpp::stop(message);
#endif
  return identity.str();
}

}  // namespace

// file.remove() cannot retire directories on Windows. Never use recursive
// removal here: another process may have added files since the ownership check.
// [[Rcpp::export]]
bool massive_graph_remove_empty_cpp(std::string directory) {
  namespace fs = std::filesystem;
  const auto path = fs::u8path(directory);
  std::error_code error;
  return fs::is_directory(fs::symlink_status(path, error)) &&
    fs::remove(path, error);
}

// [[Rcpp::export]]
Rcpp::CharacterVector massive_graph_publication_identity_cpp(
    Rcpp::CharacterVector paths) {
  Rcpp::CharacterVector result(paths.size(), NA_STRING);
  for (R_xlen_t i = 0; i < paths.size(); ++i) {
    const auto path = Rcpp::as<std::string>(paths[i]);
    std::error_code error;
    const auto status = std::filesystem::symlink_status(path, error);
    if (status.type() == std::filesystem::file_type::not_found) continue;
    if (error || !std::filesystem::is_regular_file(status))
      Rcpp::stop("Graph publication needs regular files: " + path);
    // Changing the hard-link count may change ctime.
    result[i] = graph_file_identity(path, false);
  }
  return result;
}

// [[Rcpp::export]]
List massive_contract_louvain_cpp(std::string offsets_path,
                                  std::string indices_path,
                                  std::string weights_path,
                                  std::string membership_path,
                                  double n_vertices,
                                  int n_communities,
                                  std::string output_path,
                                  double memory_limit_bytes,
                                  int chunk_rows,
                                  double edge_budget,
                                  bool contracted) {
  if (n_communities < 1 || chunk_rows < 1 ||
      !std::isfinite(memory_limit_bytes) ||
      memory_limit_bytes < 64.0 * 1024 * 1024) {
    Rcpp::stop("Invalid Louvain contraction controls.");
  }
  const auto maximum = whole_number(edge_budget, "edge_budget");
  CsrGraphSource graph(offsets_path, indices_path, weights_path,
                       n_vertices, "stream", contracted);
  GraphFile labels(membership_path,
                   checked_product(graph.vertices(), 4), "mmap");
  const std::string work = output_path + ".work";
  if (std::filesystem::exists(output_path) ||
      std::filesystem::exists(output_path + ".part") ||
      std::filesystem::exists(work)) {
    Rcpp::stop("Louvain contraction output or work already exists.");
  }
  if (!std::filesystem::create_directory(work)) {
    Rcpp::stop("Cannot create Louvain contraction work directory.");
  }
  const auto capacity = static_cast<std::size_t>(
    std::min(memory_limit_bytes * 0.25, 512.0 * 1024 * 1024) /
    sizeof(CoarseRecord));
  GraphRunSorter<CoarseRecord, CoarseLess> sorter(
    work, "coarse", capacity, CoarseLess{});
  auto label_at = [&](std::uint64_t row) {
    const auto label = read_u32(labels.read((row - 1) * 4, 4));
    if (label < 1 || label > static_cast<std::uint32_t>(n_communities)) {
      Rcpp::stop("First-level Louvain label is out of range.");
    }
    return label;
  };
  const std::vector<std::string> inputs = {
    offsets_path, indices_path, weights_path, membership_path};
  std::vector<std::string> stamps;
  std::vector<std::uint64_t> sizes;
  for (const auto& path : inputs) {
    stamps.push_back(file_stamp(path));
    sizes.push_back(std::filesystem::file_size(path));
  }
  std::uint64_t original_pairs = 0;
  for (std::uint64_t first = 1; first <= graph.vertices();) {
    const auto rows = graph.bounded_rows(first, chunk_rows, maximum);
    graph.visit(first, rows,
      [&](std::uint64_t source, std::uint32_t target, double weight,
          std::uint64_t) {
        if (source > target || (!contracted && source == target)) return;
        const auto left = label_at(source);
        const auto right = label_at(target);
        sorter.push({std::min(left, right), std::max(left, right),
                     source == target ? weight / 2.0 : weight});
        ++original_pairs;
      });
    first += rows;
    Rcpp::checkUserInterrupt();
  }
  auto runs = reduce_graph_runs<CoarseRecord>(
    sorter.finish(), work, "coarse", CoarseLess{});
  RunSink<CoarseRecord> output(output_path + ".part");
  CoarseRecord current{};
  std::uint64_t edge_count = 0;
  double total_weight = 0.0;
  auto emit = [&]() {
    if (current.weight <= 0.0) return;
    if (!std::isfinite(current.weight)) {
      Rcpp::stop("Contracted Louvain weight is not finite.");
    }
    output.push(current);
    total_weight += current.weight;
    ++edge_count;
  };
  merge_graph_runs<CoarseRecord>(runs, CoarseLess{},
    [&](const CoarseRecord& edge) {
      if (edge.low != current.low || edge.high != current.high) {
        emit();
        current = edge;
      } else {
        current.weight += edge.weight;
      }
    });
  emit();
  output.finish();
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    std::error_code error;
    const auto bytes = std::filesystem::file_size(inputs[index], error);
    if (error || bytes != sizes[index] ||
        file_stamp(inputs[index]) != stamps[index]) {
      Rcpp::stop("Louvain contraction inputs changed during the scan.");
    }
  }
  std::filesystem::rename(output_path + ".part", output_path);
  for (const auto& path : runs) std::filesystem::remove(path);
  std::filesystem::remove(work);
  return List::create(
    Rcpp::Named("path") = output_path,
    Rcpp::Named("n_vertices") = n_communities,
    Rcpp::Named("n_edges") = static_cast<double>(edge_count),
    Rcpp::Named("original_edge_pairs") =
      static_cast<double>(original_pairs),
    Rcpp::Named("total_edge_weight") = total_weight,
    Rcpp::Named("backend") = "cpu");
}

// [[Rcpp::export]]
List massive_coarse_csr_cpp(std::string input, double n_vertices,
                            double n_edges, std::string output,
                            double memory_limit_bytes) {
  require_little_endian();
  const auto vertices = whole_number(n_vertices, "n_vertices");
  const auto pairs = whole_number(n_edges, "n_edges");
  if (vertices < 2 || vertices > INT32_MAX || pairs < 1 ||
      memory_limit_bytes < 64.0 * 1024 * 1024 ||
      !std::isfinite(memory_limit_bytes)) {
    Rcpp::stop("Invalid contracted Louvain CSR controls.");
  }
  std::error_code error;
  if (std::filesystem::file_size(input, error) !=
      checked_product(pairs, sizeof(CoarseRecord)) || error) {
    Rcpp::stop("Contracted Louvain edge file size is invalid.");
  }
  const auto input_stamp = file_stamp(input);
  const std::string offsets = output + ".offsets.u64";
  const std::string indices = output + ".indices.u32";
  const std::string weights = output + ".weights.f64";
  const std::string work = output + ".work";
  for (const auto& path : {offsets, indices, weights,
                           offsets + ".part", indices + ".part",
                           weights + ".part", work}) {
    if (std::filesystem::exists(path)) {
      Rcpp::stop("Contracted CSR output or work already exists.");
    }
  }
  const auto available = std::filesystem::space(
    std::filesystem::path(output).parent_path(), error);
  if (error || 64.0 * pairs + 8.0 * vertices >
      0.8 * static_cast<double>(available.available)) {
    Rcpp::stop("Contracted CSR exceeds the free-disk budget.");
  }
  std::filesystem::create_directory(work);
  const auto capacity = static_cast<std::size_t>(
    std::min(memory_limit_bytes * 0.25, 512.0 * 1024 * 1024) /
    sizeof(CoarseRowRecord));
  GraphRunSorter<CoarseRowRecord, CoarseRowLess> sorter(
    work, "rows", capacity, CoarseRowLess{});
  RunReader<CoarseRecord> reader(input);
  CoarseRecord edge{};
  std::uint32_t previous_low = 0;
  std::uint32_t previous_high = 0;
  double total = 0.0;
  for (std::uint64_t index = 0; index < pairs; ++index) {
    if (!reader.next(edge) || edge.low < 1 || edge.high < edge.low ||
        edge.high > vertices || !std::isfinite(edge.weight) ||
        edge.weight <= 0.0 ||
        edge.low < previous_low ||
        (edge.low == previous_low && edge.high <= previous_high)) {
      Rcpp::stop("Contracted Louvain edge is invalid or unsorted.");
    }
    previous_low = edge.low;
    previous_high = edge.high;
    total += edge.weight;
    if (!std::isfinite(total)) Rcpp::stop("Coarse weight overflow.");
    const double diagonal = 2.0 * edge.weight;
    if (edge.low == edge.high) {
      if (!std::isfinite(diagonal)) Rcpp::stop("Coarse loop overflow.");
      sorter.push({edge.low, edge.high, diagonal});
    } else {
      sorter.push({edge.low, edge.high, edge.weight});
      sorter.push({edge.high, edge.low, edge.weight});
    }
    if (index % 65536 == 0) Rcpp::checkUserInterrupt();
  }
  auto runs = reduce_graph_runs<CoarseRowRecord>(
    sorter.finish(), work, "rows", CoarseRowLess{});
  RunSink<std::uint64_t> offset_sink(offsets + ".part");
  RunSink<std::uint32_t> index_sink(indices + ".part");
  RunSink<double> weight_sink(weights + ".part");
  offset_sink.push(0);
  std::uint64_t row = 1;
  std::uint64_t count = 0;
  std::uint64_t degree = 0;
  std::uint64_t max_degree = 0;
  std::uint32_t last_target = 0;
  merge_graph_runs<CoarseRowRecord>(runs, CoarseRowLess{},
    [&](const CoarseRowRecord& item) {
      while (row < item.source) {
        offset_sink.push(count);
        max_degree = std::max(max_degree, degree);
        ++row;
        degree = 0;
        last_target = 0;
      }
      if (row != item.source || item.target <= last_target) {
        Rcpp::stop("Contracted CSR row ordering is invalid.");
      }
      index_sink.push(item.target);
      weight_sink.push(item.weight);
      last_target = item.target;
      ++degree;
      ++count;
    });
  while (row <= vertices) {
    offset_sink.push(count);
    max_degree = std::max(max_degree, degree);
    ++row;
    degree = 0;
  }
  offset_sink.finish();
  index_sink.finish();
  weight_sink.finish();
  if (std::filesystem::file_size(input, error) !=
      checked_product(pairs, sizeof(CoarseRecord)) || error ||
      file_stamp(input) != input_stamp) {
    Rcpp::stop("Contracted Louvain input changed during CSR build.");
  }
  std::filesystem::rename(offsets + ".part", offsets);
  std::filesystem::rename(indices + ".part", indices);
  std::filesystem::rename(weights + ".part", weights);
  for (const auto& path : runs) std::filesystem::remove(path);
  std::filesystem::remove(work);
  return List::create(
    Rcpp::Named("offsets_path") = offsets,
    Rcpp::Named("indices_path") = indices,
    Rcpp::Named("weights_path") = weights,
    Rcpp::Named("n_vertices") = n_vertices,
    Rcpp::Named("n_edges") = static_cast<double>(count),
    Rcpp::Named("max_degree") = static_cast<double>(max_degree),
    Rcpp::Named("total_edge_weight") = total);
}

// [[Rcpp::export]]
void massive_remap_louvain_cpp(std::string labels_path,
                               std::string mapping_path,
                               double n_vertices,
                               double n_mapping_vertices) {
  require_little_endian();
  const auto vertices = whole_number(n_vertices, "n_vertices");
  const auto mapped = whole_number(n_mapping_vertices,
                                   "n_mapping_vertices");
  if (vertices < 1 || mapped < 1 || mapped > INT32_MAX) {
    Rcpp::stop("Invalid Louvain label remapping dimensions.");
  }
  std::error_code error;
  if (std::filesystem::file_size(labels_path, error) !=
      checked_product(vertices, 4) || error) {
    Rcpp::stop("Louvain label file size is invalid.");
  }
  GraphFile mapping(mapping_path, checked_product(mapped, 4), "mmap");
  std::fstream labels(labels_path,
                      std::ios::in | std::ios::out | std::ios::binary);
  if (!labels) Rcpp::stop("Cannot open Louvain labels for remapping.");
  std::vector<std::uint32_t> buffer(65536);
  for (std::uint64_t first = 0; first < vertices;) {
    const auto count = static_cast<std::size_t>(
      std::min<std::uint64_t>(buffer.size(), vertices - first));
    const auto offset = checked_product(first, 4);
    labels.seekg(static_cast<std::streamoff>(offset));
    labels.read(reinterpret_cast<char*>(buffer.data()), count * 4);
    if (!labels) Rcpp::stop("Louvain labels could not be read.");
    for (std::size_t index = 0; index < count; ++index) {
      const auto old = buffer[index];
      if (old < 1 || old > mapped) {
        Rcpp::stop("Louvain label exceeds the contracted graph.");
      }
      buffer[index] = read_u32(mapping.read((old - 1) * 4, 4));
      if (buffer[index] < 1 || buffer[index] > mapped) {
        Rcpp::stop("Contracted Louvain mapping is invalid.");
      }
    }
    labels.seekp(static_cast<std::streamoff>(offset));
    labels.write(reinterpret_cast<const char*>(buffer.data()), count * 4);
    if (!labels) Rcpp::stop("Louvain labels could not be remapped.");
    first += count;
    Rcpp::checkUserInterrupt();
  }
  labels.flush();
  if (!labels) Rcpp::stop("Louvain label remapping flush failed.");
}

// [[Rcpp::export]]
List massive_read_contracted_cpp(std::string path,
                                 int n_vertices,
                                 double n_edges) {
  const auto count = whole_number(n_edges, "n_edges");
  if (n_vertices < 1 ||
      count > static_cast<std::uint64_t>(R_XLEN_T_MAX)) {
    Rcpp::stop("Contracted graph exceeds resident R limits.");
  }
  std::error_code error;
  if (std::filesystem::file_size(path, error) !=
        checked_product(count, sizeof(CoarseRecord)) || error) {
    Rcpp::stop("Contracted graph file size is invalid.");
  }
  RunReader<CoarseRecord> reader(path);
  Rcpp::IntegerVector from(count), to(count);
  Rcpp::NumericVector weight(count);
  CoarseRecord edge{};
  for (std::uint64_t index = 0; index < count; ++index) {
    if (!reader.next(edge) || edge.low < 1 || edge.high < edge.low ||
        edge.high > static_cast<std::uint32_t>(n_vertices) ||
        !std::isfinite(edge.weight) || edge.weight <= 0.0) {
      Rcpp::stop("Contracted Louvain edge is invalid.");
    }
    from[index] = edge.low;
    to[index] = edge.high;
    weight[index] = edge.weight;
  }
  return List::create(Rcpp::Named("from") = from,
                      Rcpp::Named("to") = to,
                      Rcpp::Named("weight") = weight,
                      Rcpp::Named("n_vertices") = n_vertices);
}

namespace {

double massive_umap_l2_coefficient(double coefficient,
    double squared_distance, double limit) {
  if (std::isfinite(coefficient) &&
      coefficient * coefficient * squared_distance > limit * limit) {
    return std::copysign(limit / std::sqrt(squared_distance), coefficient);
  }
  return coefficient;
}

void massive_umap_attract(float* layout,
                          std::uint64_t head, std::uint64_t tail,
                          int dimensions, double a, double b,
                          double alpha) {
  double difference[3]{};
  double distance = 0.0;
  for (int axis = 0; axis < dimensions; ++axis) {
    difference[axis] = layout[head * dimensions + axis] -
      layout[tail * dimensions + axis];
    distance += difference[axis] * difference[axis];
  }
  if (distance <= 0.0) return;
  const double power = fastembedr_umap_pow(distance, b);
  const double coefficient = massive_umap_l2_coefficient(
    -2.0 * a * b * power / (distance * (a * power + 1.0)), distance, 4.0);
  for (int axis = 0; axis < dimensions; ++axis) {
    const auto gradient = alpha * (coefficient * difference[axis]);
    layout[head * dimensions + axis] += gradient;
    layout[tail * dimensions + axis] -= gradient;
  }
}

void massive_umap_repulse(float* layout,
                          std::uint64_t head, std::uint64_t negative,
                          int dimensions, double a, double b,
                          double gamma, double alpha) {
  double difference[3]{};
  double distance = 0.0;
  for (int axis = 0; axis < dimensions; ++axis) {
    difference[axis] = layout[head * dimensions + axis] -
      layout[negative * dimensions + axis];
    distance += difference[axis] * difference[axis];
  }
  if (distance <= 0.0) return;
  const double coefficient = massive_umap_l2_coefficient(
    2.0 * gamma * b / ((0.001 + distance) *
      (a * fastembedr_umap_pow(distance, b) + 1.0)), distance, 4.0);
  for (int axis = 0; axis < dimensions; ++axis) {
    layout[head * dimensions + axis] +=
      alpha * (coefficient * difference[axis]);
  }
}

template <typename Graph, typename Function>
void massive_umap_scan(Graph& graph, int chunk_rows,
    std::uint64_t max_edges, Function consume, std::uint64_t first = 1);

std::int64_t massive_umap_fixed_delta(double value, double scale) {
  if (!std::isfinite(value) ||
      std::abs(value) * scale >= std::ldexp(1.0, 62)) {
    throw std::runtime_error(
      "Synchronized UMAP gradient is non-finite or exceeds its budget.");
  }
  return static_cast<std::int64_t>(std::llround(value * scale));
}

void massive_umap_delta_add(std::atomic<std::int64_t>* delta,
                            std::uint64_t index, double value,
                            double scale) {
  delta[index].fetch_add(massive_umap_fixed_delta(value, scale),
                         std::memory_order_relaxed);
}

// Bound an interaction without changing its direction or its uncapped value.


int massive_umap_synchronized_edge(const float* layout,
    std::atomic<std::int64_t>* delta, std::uint64_t head,
    std::uint64_t tail, int dimensions, double a, double b,
    double gamma, double alpha, double scale,
    int negatives, std::uint64_t vertices, int seed, int epoch,
    std::uint64_t sample_edge) {
  double difference[3]{};
  double distance = 0.0;
  for (int axis = 0; axis < dimensions; ++axis) {
    difference[axis] = layout[head * dimensions + axis] -
      layout[tail * dimensions + axis];
    distance += difference[axis] * difference[axis];
  }
  if (distance > 0.0) {
    const double power = fastembedr_umap_pow(distance, b);
    const double coefficient = massive_umap_l2_coefficient(
      -2.0 * a * b * power / (distance * (a * power + 1.0)),
      distance, 4.0);
    for (int axis = 0; axis < dimensions; ++axis) {
      const auto gradient = alpha * (coefficient * difference[axis]);
      massive_umap_delta_add(delta, head * dimensions + axis,
                             gradient, scale);
      massive_umap_delta_add(delta, tail * dimensions + axis,
                             -gradient, scale);
    }
  }
  int sampled = 0;
  for (int sample = 0; sample < negatives; ++sample) {
    const auto negative = fastembedr_umap_negative_vertex(
      vertices, seed, epoch, sample_edge, sample);
    if (negative == head) continue;
    ++sampled;
    double negative_distance = 0.0;
    for (int axis = 0; axis < dimensions; ++axis) {
      difference[axis] = layout[head * dimensions + axis] -
        layout[negative * dimensions + axis];
      negative_distance += difference[axis] * difference[axis];
    }
    if (negative_distance <= 0.0) continue;
    const double coefficient = massive_umap_l2_coefficient(
      2.0 * gamma * b / ((0.001 + negative_distance) *
        (a * fastembedr_umap_pow(negative_distance, b) + 1.0)),
      negative_distance, 4.0);
    for (int axis = 0; axis < dimensions; ++axis) {
      massive_umap_delta_add(delta, head * dimensions + axis,
        alpha * (coefficient * difference[axis]),
        scale);
    }
  }
  return sampled;
}

// The epoch-wide bound on clipped fixed-point contributions also bounds
// these partial integer sums, irrespective of the worker or edge order.
int massive_umap_pair_negatives(const float* layout, std::uint64_t head,
    int dimensions, double a, double b, double gamma, double alpha,
    double scale, int negatives, std::uint64_t vertices, int seed,
    int epoch, std::uint64_t ordinal, std::int64_t (&channels)[3],
    const std::uint64_t* prefetched) {
  const auto* row = layout + head * dimensions;
  int sampled = 0;
  for (int sample = 0; sample < negatives; ++sample) {
    const auto other = prefetched ? prefetched[sample] :
      fastembedr_umap_negative_vertex(vertices, seed, epoch, ordinal, sample);
    if (other == head) continue;
    ++sampled;
    double difference[3]{};
    double distance = 0.0;
    const auto* neighbor = layout + other * dimensions;
    for (int axis = 0; axis < dimensions; ++axis) {
      difference[axis] = row[axis] - neighbor[axis];
      distance += difference[axis] * difference[axis];
    }
    if (distance <= 0.0) continue;
    const double coefficient = massive_umap_l2_coefficient(
      2.0 * gamma * b /
        ((0.001 + distance) * (a * fastembedr_umap_pow(distance, b) + 1.0)),
      distance, 4.0);
    for (int axis = 0; axis < dimensions; ++axis) {
      const double gradient = alpha * (coefficient * difference[axis]);
      channels[axis] += massive_umap_fixed_delta(gradient, scale);
    }
  }
  return sampled;
}

#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
#include "umap_sync_avx2.h"
#endif

int massive_umap_synchronized_pair(const float* layout,
    std::atomic<std::int64_t>* delta, std::uint64_t head,
    std::uint64_t tail, int dimensions, double a, double b,
    double gamma, double alpha, double scale,
    int negatives, std::uint64_t vertices, int seed, int epoch,
    std::uint64_t forward, std::uint64_t reverse,
    std::int64_t (&head_delta)[3], const std::uint64_t* front,
    const std::uint64_t* back
#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
    , sync_avx2::Kernel kernel, std::uint64_t& avx_batches
#endif
    ) {
  std::int64_t to_head[3]{};
  std::int64_t to_tail[3]{};
  double difference[3]{};
  double distance = 0.0;
  for (int axis = 0; axis < dimensions; ++axis) {
    difference[axis] = layout[head * dimensions + axis] -
      layout[tail * dimensions + axis];
    distance += difference[axis] * difference[axis];
  }
  if (distance > 0.0) {
    const double power = fastembedr_umap_pow(distance, b);
    const double coefficient = massive_umap_l2_coefficient(
      -2.0 * a * b * power / (distance * (a * power + 1.0)),
      distance, 4.0);
    for (int axis = 0; axis < dimensions; ++axis) {
      const double gradient = alpha * (coefficient * difference[axis]);
      const auto fixed = massive_umap_fixed_delta(gradient, scale);
      to_head[axis] = fixed * 2;
      to_tail[axis] = -to_head[axis];
    }
  }
#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
  const int first = kernel ? kernel(layout, head, dimensions,
    a, b, gamma, alpha, scale, negatives, vertices, seed, epoch,
    forward, to_head, front, avx_batches) :
    massive_umap_pair_negatives(layout, head, dimensions, a, b, gamma,
      alpha, scale, negatives, vertices, seed, epoch, forward, to_head, front);
  const int second = kernel ? kernel(layout, tail, dimensions,
    a, b, gamma, alpha, scale, negatives, vertices, seed, epoch,
    reverse, to_tail, back, avx_batches) :
    massive_umap_pair_negatives(layout, tail, dimensions, a, b, gamma,
      alpha, scale, negatives, vertices, seed, epoch, reverse, to_tail, back);
#else
  const int first = massive_umap_pair_negatives(layout, head, dimensions,
    a, b, gamma, alpha, scale, negatives, vertices, seed, epoch,
    forward, to_head, front);
  const int second = massive_umap_pair_negatives(layout, tail, dimensions,
    a, b, gamma, alpha, scale, negatives, vertices, seed, epoch,
    reverse, to_tail, back);
#endif
  for (int axis = 0; axis < dimensions; ++axis) {
    head_delta[axis] += to_head[axis];
    if (to_tail[axis] != 0) {
      delta[tail * dimensions + axis].fetch_add(to_tail[axis],
        std::memory_order_relaxed);
    }
  }
  return first + second;
}

struct MassiveUmapPairBatch {
  struct Entry {
    std::uint64_t head, tail, forward, reverse;
    int negatives;
    std::uint64_t front[12], back[12];
  };

  Entry slots[12];
  std::size_t count = 0;
  std::uint64_t head = 0;
  std::int64_t head_delta[3]{};

  void publish(std::atomic<std::int64_t>* delta, int dimensions) {
    for (int axis = 0; axis < dimensions; ++axis) {
      if (head_delta[axis] != 0) {
        delta[head * dimensions + axis].fetch_add(head_delta[axis],
          std::memory_order_relaxed);
        head_delta[axis] = 0;
      }
    }
  }

  void enqueue(const float* layout, int dimensions, std::uint64_t vertices,
      int seed, int epoch, std::uint64_t from, std::uint64_t to,
      int negatives, std::uint64_t forward, std::uint64_t reverse) {
    auto& edge = slots[count++];
    edge.head = from;
    edge.tail = to;
    edge.forward = forward;
    edge.reverse = reverse;
    edge.negatives = negatives;
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(layout + dimensions * from, 0, 1);
    __builtin_prefetch(layout + dimensions * to, 0, 1);
#endif
    if (negatives > 12) return;
    for (int sample = 0; sample < negatives; ++sample) {
      edge.front[sample] = fastembedr_umap_negative_vertex(
        vertices, seed, epoch, forward, sample);
      edge.back[sample] = fastembedr_umap_negative_vertex(
        vertices, seed, epoch, reverse, sample);
#if defined(__GNUC__) || defined(__clang__)
      __builtin_prefetch(layout + dimensions * edge.front[sample], 0, 1);
      __builtin_prefetch(layout + dimensions * edge.back[sample], 0, 1);
#endif
    }
  }

  std::uint64_t flush(const float* layout, std::atomic<std::int64_t>* delta,
      int dimensions, double a, double b, double gamma, double alpha,
      double scale, std::uint64_t vertices, int seed, int epoch
#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
    , sync_avx2::Kernel kernel, std::uint64_t& avx_batches
#endif
      ) {
    std::uint64_t negatives = 0;
    for (std::size_t i = 0; i < count; ++i) {
      const Entry& edge = slots[i];
      if (head != edge.head) {
        publish(delta, dimensions);
        head = edge.head;
      }
      negatives += massive_umap_synchronized_pair(layout, delta, edge.head,
        edge.tail, dimensions, a, b, gamma, alpha, scale, edge.negatives,
        vertices, seed, epoch, edge.forward, edge.reverse, head_delta,
        edge.negatives <= 12 ? edge.front : nullptr,
        edge.negatives <= 12 ? edge.back : nullptr
#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
        , kernel, avx_batches
#endif
        );
    }
    count = 0;
    return negatives;
  }
};

template <typename Graph>
std::vector<std::uint64_t> massive_umap_worker_offsets(
    Graph& graph, int workers, int chunk_rows,
    std::uint64_t max_edges, double min_weight) {
  std::vector<std::uint64_t> offsets(workers + 1, 0);
  int worker = 0;
  massive_umap_scan(graph, chunk_rows, max_edges,
    [&](std::uint64_t head, std::uint64_t, float weight,
        std::uint64_t) {
      while (worker + 1 < workers &&
             head >= graph.vertices() * (worker + 1) / workers) {
        ++worker;
      }
      if (weight >= min_weight) ++offsets[worker + 1];
    });
  for (int i = 1; i <= workers; ++i) offsets[i] += offsets[i - 1];
  return offsets;
}

// Process disjoint row stripes so both directions of each pair see the
// same coordinates. Neither the stripe order nor the draw IDs depend on
// worker count. Rotate the first stripe group to avoid a fixed last group.
constexpr std::uint64_t kUmapStripeRows = 1024;

template <typename Graph>
std::pair<std::uint64_t, std::uint64_t>
massive_umap_synchronized_phase(Graph& graph, int phase, int phases,
    const std::vector<Graph*>& readers, float* layout,
    std::atomic<std::int64_t>* delta, std::uint64_t elements,
    int dimensions, int chunk_rows, std::uint64_t max_edges,
    int workers, int epoch, int n_epochs, int negative_rate,
    double learning_rate, double a, double b, double gamma,
    int seed, float max_weight, double scale,
    const std::vector<std::uint64_t>& worker_offsets
#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
    , sync_avx2::Kernel kernel, std::uint64_t& avx_batches
#endif
    ) {
  if (phase == 0) {
    parallel_rows(elements, workers,
      [&](std::uint64_t begin, std::uint64_t end, int) {
        for (auto i = begin; i < end; ++i) {
          delta[i].store(0, std::memory_order_relaxed);
        }
      });
  }
  const double alpha = learning_rate * (1.0 -
    static_cast<double>(epoch) / n_epochs);
  const double threshold = static_cast<double>(max_weight) / n_epochs;
  const bool round_to_nearest = std::fegetround() == FE_TONEAREST;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> counts(workers);
  std::vector<std::exception_ptr> errors(workers);
#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
  std::vector<std::uint64_t> worker_batches(workers, 0);
#endif
  parallel_rows(graph.vertices(), workers,
    [&](std::uint64_t begin, std::uint64_t end, int worker) {
      try {
        std::uint64_t positive = 0, negative = 0;
        const auto update = [&](std::uint64_t head, std::uint64_t tail,
            int negatives, std::uint64_t sample_edge) {
          const int sampled = massive_umap_synchronized_edge(
            layout, delta, head, tail, dimensions, a, b, gamma,
            alpha, scale, negatives, graph.vertices(), seed,
            epoch, sample_edge);
          ++positive;
          negative += sampled;
        };
        const auto due = [&](float weight) {
          // Only positive, eligible weights reach this scheduler.
          const double period = static_cast<double>(max_weight) / weight;
          return massive_umap_due(epoch, period) ?
            massive_umap_negative_count(epoch, period, negative_rate) : -1;
        };
        if constexpr (resident_umap::is_resident<Graph>::value) {
          MassiveUmapPairBatch batch;
#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
          std::uint64_t local_avx_batches = 0;
#endif
          const auto apply_batch = [&] {
            negative += batch.flush(layout, delta, dimensions,
              a, b, gamma, alpha, scale, graph.vertices(), seed, epoch
#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
              , kernel, local_avx_batches
#endif
              );
          };
          const auto visit =
            [&](std::uint64_t head, std::uint64_t tail, int negatives,
                std::uint64_t forward, std::uint64_t reverse) {
              if (round_to_nearest) {
                batch.enqueue(layout, dimensions, graph.vertices(), seed,
                  epoch, head, tail, negatives, forward, reverse);
                if (batch.count == 12) apply_batch();
                positive += 2;
              } else {
                update(head, tail, negatives, forward);
                update(tail, head, negatives, reverse);
              }
            };
          // The lower endpoint owns each reciprocal pair. Contiguous
          // row ranges leave the last workers with far fewer pairs.
          // Reuse resident stripes even for a single cached pass when
          // every worker can receive at least one full stripe.
          if (phases == 1 && (workers == 1 ||
              graph.vertices() < kUmapStripeRows * workers)) {
            graph.visit_active(begin, end, due, visit);
          } else {
            const auto span = kUmapStripeRows * phases;
            auto first = span * worker +
              kUmapStripeRows * ((epoch % phases + phase) % phases);
            for (; first < graph.vertices(); first += span * workers) {
              const auto last = std::min(first + kUmapStripeRows,
                graph.vertices());
              graph.visit_active(first, last, due, visit);
            }
          }
          apply_batch();
          batch.publish(delta, dimensions);
#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
          worker_batches[worker] = local_avx_batches;
#endif
        } else {
          Graph& source = *readers[worker];
          auto active_edge = worker_offsets[worker];
          for (auto first = begin + 1; first <= end;) {
            const auto rows = std::min(source.bounded_rows(first,
              chunk_rows, max_edges, true), end - first + 1);
            source.visit(first, rows,
              [&](std::uint64_t head, std::uint64_t tail,
                  float weight, std::uint64_t) {
                if (weight < threshold) return;
                const auto sample_edge = active_edge++;
                const int negatives = due(weight);
                if (negatives >= 0)
                  update(head - 1, tail - 1, negatives, sample_edge);
              }, false);
            first += rows;
          }
        }
        counts[worker] = {positive, negative};
      } catch (...) {
        errors[worker] = std::current_exception();
      }
    });
  for (const auto& error : errors) {
    if (error) std::rethrow_exception(error);
  }
  parallel_rows(graph.vertices(), workers,
    [&](std::uint64_t begin, std::uint64_t end, int) {
      for (auto row = begin; row < end; ++row) {
        const auto base = row * dimensions;
        double update[3];
        double squared_step = 0.0;
        for (int axis = 0; axis < dimensions; ++axis) {
          update[axis] = static_cast<double>(
            delta[base + axis].load(std::memory_order_relaxed)) / scale;
          squared_step += update[axis] * update[axis];
          if (phase + 1 < phases)
            delta[base + axis].store(0, std::memory_order_relaxed);
        }
        // A single streamed pass accumulates all four stripes. Allow
        // the same total movement as four sequential resident steps.
        const double limit = graph.vertices() <= kUmapStripeRows ? 16.0 :
          phases == 1 ? std::min(16.0, 16.0 * alpha) :
          std::min(16.0 / phases, 4.0 * alpha);
        const double step = massive_umap_l2_coefficient(
          1.0, squared_step, limit);
        for (int axis = 0; axis < dimensions; ++axis)
          layout[base + axis] += static_cast<float>(step * update[axis]);
      }
    });
  std::pair<std::uint64_t, std::uint64_t> total{};
  for (const auto& count : counts) {
    total.first += count.first;
    total.second += count.second;
  }
#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
  constexpr std::uint64_t exact = UINT64_C(9007199254740991);
  for (const auto count : worker_batches) {
    if (count > exact - avx_batches)
      Rcpp::stop("Synchronized UMAP vector batch count exceeds exact range.");
    avx_batches += count;
  }
#endif
  return total;
}

template <typename Graph, typename Function>
void massive_umap_scan(Graph& graph, int chunk_rows,
    std::uint64_t max_edges, Function consume, std::uint64_t first) {
  while (first <= graph.vertices()) {
    const auto count = graph.bounded_rows(first, chunk_rows,
                                          max_edges, true);
    const auto edge_start = graph.offset(first - 1);
    graph.visit(first, count,
      [&](std::uint64_t source, std::uint64_t target,
          float weight, std::uint64_t position) {
      consume(source - 1, target - 1, weight,
              edge_start + position);
    }, true, static_cast<std::uint32_t>(
      std::min<std::uint64_t>(65536, max_edges)));
    first += count;
    Rcpp::checkUserInterrupt();
  }
}

template <typename Graph>
std::pair<std::uint64_t, std::uint64_t> massive_umap_ordered_tail(
    Graph& graph, float* layout, int dimensions,
    int chunk_rows, std::uint64_t max_edges, int start_epoch,
    int end_epoch, int total_epochs,
    int negative_rate, double learning_rate, double a, double b,
    double gamma, int seed, float max_weight) {
  std::pair<std::uint64_t, std::uint64_t> counts{};
  const double threshold = max_weight / total_epochs;
  for (int epoch = start_epoch; epoch < end_epoch; ++epoch) {
    const double alpha = learning_rate *
      (1.0 - static_cast<double>(epoch) / total_epochs);
    std::uint64_t active_edge = 0;
    massive_umap_scan(graph, chunk_rows, max_edges,
      [&](std::uint64_t head, std::uint64_t tail,
          float weight, std::uint64_t) {
        if (weight < threshold) return;
        const auto sample_edge = active_edge++;
        const double period = max_weight /
          std::max(static_cast<double>(weight), 1e-6);
        if (!massive_umap_due(epoch, period)) return;
        massive_umap_attract(layout, head, tail, dimensions,
                              a, b, alpha);
        ++counts.first;
        const int samples = massive_umap_negative_count(
          epoch, period, negative_rate);
        for (int sample = 0; sample < samples; ++sample) {
          const auto negative = fastembedr_umap_negative_vertex(
            graph.vertices(), seed, epoch, sample_edge, sample);
          if (negative == head) continue;
          massive_umap_repulse(layout, head, negative, dimensions,
                                a, b, gamma, alpha);
          ++counts.second;
        }
      });
  }
  return counts;
}

void massive_umap_write_layout(const float* layout,
                               const std::string& path,
                               std::uint64_t vertices, int dimensions,
                               int chunk_rows, std::uint64_t bytes) {
  Float32Sink sink(path);
  for (std::uint64_t row = 0; row < vertices;) {
    const auto count = std::min<std::uint64_t>(chunk_rows,
      vertices - row);
    sink.append(layout + row * dimensions, count * dimensions);
    row += count;
  }
  sink.finish(bytes);
}

class MappedUmapLayout {
 public:
  MappedUmapLayout(const std::string& output, std::uint64_t bytes, bool resume)
      : partial_(output + ".part"), mapped_(nullptr), bytes_(bytes) {
#if defined(__unix__) || defined(__APPLE__)
    if (bytes > std::numeric_limits<std::size_t>::max() ||
        bytes > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max())) {
      Rcpp::stop("UMAP layout exceeds the mmap address range.");
    }
    const int flags = resume ? O_RDWR | O_NOFOLLOW :
      O_RDWR | O_CREAT | O_EXCL;
    fd_ = open(partial_.c_str(), flags, 0666);
    if (fd_ < 0) Rcpp::stop("Cannot open UMAP mapped output .part file.");
    struct stat info{};
    if (fstat(fd_, &info) != 0 || !S_ISREG(info.st_mode) ||
        (resume && (info.st_size < 0 ||
         static_cast<std::uint64_t>(info.st_size) != bytes)) ||
        (!resume && ftruncate(fd_, static_cast<off_t>(bytes)) != 0)) {
      close(fd_);
      fd_ = -1;
      Rcpp::stop("UMAP mapped .part file does not match the output extent.");
    }
#else
    Rcpp::stop("Writable UMAP mmap is unavailable on this system.");
#endif
  }

  MappedUmapLayout(const std::string& output, MatrixSource& init,
                   std::uint64_t vertices, int dimensions,
                   int chunk_rows, std::uint64_t bytes, bool resume)
      : MappedUmapLayout(output, bytes, resume) {
    fill(vertices, dimensions, chunk_rows,
      [&](std::uint64_t row, std::uint64_t count, float* buffer) {
        init.read_rows(row, count, buffer);
      });
  }

  template<class ReadRows>
  void fill(std::uint64_t vertices, int dimensions, int chunk_rows,
            const ReadRows& read) {
#if defined(__unix__) || defined(__APPLE__)
    const int copy = dup(fd_);
    if (copy < 0) Rcpp::stop("Cannot duplicate UMAP mapped output descriptor.");
    std::FILE* raw_stream = fdopen(copy, "r+b");
    if (raw_stream == nullptr) {
      close(copy);
      Rcpp::stop("Cannot open UMAP mapped output stream.");
    }
    const auto close_stream = [](std::FILE* handle) {
      std::fclose(handle);
    };
    std::unique_ptr<std::FILE, decltype(close_stream)> stream(
      raw_stream, close_stream);
    const auto block = std::min(chunk_rows, 8192);
    std::vector<float> buffer(static_cast<std::size_t>(block) *
                              dimensions);
    for (std::uint64_t row = 0; row < vertices;) {
      const auto count = std::min<std::uint64_t>(block,
                                                vertices - row);
      read(row, count, buffer.data());
      const auto elements = static_cast<std::size_t>(count) * dimensions;
      if (std::fwrite(buffer.data(), sizeof(float), elements,
                      stream.get()) != elements) {
        Rcpp::stop("UMAP mapped output write failed.");
      }
      row += count;
      Rcpp::checkUserInterrupt();
    }
    if (std::fclose(stream.release()) != 0) {
      Rcpp::stop("UMAP mapped output close failed.");
    }
    void* address = mmap(nullptr, static_cast<std::size_t>(bytes_),
                         PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (address == MAP_FAILED) Rcpp::stop("Cannot mmap UMAP output.");
    mapped_ = static_cast<float*>(address);
#else
    Rcpp::stop("Writable UMAP mmap is unavailable on this system.");
#endif
  }

  ~MappedUmapLayout() {
#if defined(__unix__) || defined(__APPLE__)
    if (fd_ >= 0) close(fd_);
    if (mapped_ != nullptr) munmap(mapped_,
                                  static_cast<std::size_t>(bytes_));
#endif
  }

  float* data() { return mapped_; }

  void finish(const std::string& output) {
#if defined(__unix__) || defined(__APPLE__)
    if (msync(mapped_, static_cast<std::size_t>(bytes_), MS_SYNC) != 0) {
      Rcpp::stop("UMAP mapped output sync failed; .part retained.");
    }
    if (munmap(mapped_, static_cast<std::size_t>(bytes_)) != 0) {
      Rcpp::stop("UMAP mapped output unmap failed; .part retained.");
    }
    mapped_ = nullptr;
    if (std::filesystem::exists(output)) {
      Rcpp::stop("UMAP output appeared during fitting; .part retained.");
    }
    std::error_code error;
    std::filesystem::rename(partial_, output, error);
    if (error) Rcpp::stop("UMAP output rename failed: " +
                          error.message());
#endif
  }

 private:
  std::string partial_;
  float* mapped_;
  std::uint64_t bytes_;
  int fd_ = -1;
};

template <typename Graph>
List massive_umap_cpu_fit(Graph& graph, int row_bits,
    const std::string& offsets_path, const std::string& indices_path,
    const std::string& weights_path, const std::string& init_path,
    const std::string& init_format, const std::string& output, int dimensions,
    int n_epochs, int negative_sample_rate, double learning_rate,
    double min_dist, double repulsion_strength, int seed, int chunk_rows,
    double memory_limit_bytes, int start_epoch, std::uint64_t initial_positive,
    std::uint64_t initial_negative, int checkpoint_every,
    SEXP checkpoint_callback,
    const std::string& layout_storage, int n_threads,
    const std::string& cpu_update, bool resident_graph,
    std::vector<float> resident = {}) {
  const double n_vertices = static_cast<double>(graph.vertices());
  const auto elements = checked_product(graph.vertices(), dimensions);
  const auto bytes = checked_product(elements, 4);
  if (static_cast<std::uint64_t>(n_threads) > graph.vertices()) {
    Rcpp::stop("UMAP CPU workers exceed graph vertices.");
  }
  const auto resident_bytes = layout_storage == "memory" ? bytes :
    static_cast<std::uint64_t>(std::min(chunk_rows, 8192)) *
      dimensions * 4;
  const auto delta_bytes = cpu_update == "synchronized" ?
    checked_product(elements, 8) : 0;
  if (!std::isfinite(memory_limit_bytes) ||
      memory_limit_bytes < 128.0 * 1024 * 1024 +
        resident_bytes * 1.25 + delta_bytes ||
      elements > std::numeric_limits<std::size_t>::max()) {
    Rcpp::stop("UMAP layout exceeds the experimental RAM budget.");
  }
  const auto edge_capacity = std::min(4000000.0,
    std::max(65536.0, (memory_limit_bytes - resident_bytes -
      delta_bytes) / 64.0));
  const auto max_edges = static_cast<std::uint64_t>(edge_capacity);
  std::unique_ptr<MappedUmapLayout> mapped;
  if (resident.empty()) {
    FileMatrixSource init(init_path, init_format, "stream", n_vertices,
                          dimensions);
    if (layout_storage == "mmap") {
      mapped = std::make_unique<MappedUmapLayout>(output, init, graph.vertices(),
        dimensions, chunk_rows, bytes, start_epoch > 0);
    } else {
      resident.resize(static_cast<std::size_t>(elements));
      for (std::uint64_t row = 0; row < graph.vertices();) {
        const auto count = std::min<std::uint64_t>(chunk_rows,
          graph.vertices() - row);
        init.read_rows(row, count, resident.data() + row * dimensions);
        row += count;
      }
    }
  }
  float* layout = mapped ? mapped->data() : resident.data();
  constexpr bool reciprocal =
    resident_umap::is_resident<Graph>::value;
  std::vector<std::unique_ptr<Graph>> additional;
  std::vector<Graph*> readers{&graph};
  double cpu_cache = 0, cpu_reader = 0;
  const double base = 128.0 * 1024 * 1024 + resident_bytes * 1.25 +
    delta_bytes;
  if constexpr (!reciprocal) {
    if (graph.paired()) {
      cpu_reader = graph.pair_workspace() + 1024 * 1024 +
        8.0 * (std::min(n_vertices, static_cast<double>(chunk_rows)) + 1);
      if (base + cpu_reader > memory_limit_bytes)
        Rcpp::stop("UMAP pair reader and layout exceed RAM budget.");
      n_threads = std::max(1, static_cast<int>(std::min<double>(n_threads,
        std::floor((memory_limit_bytes - base) / cpu_reader))));
    }
    for (int i = 1; i < n_threads; ++i) {
      additional.push_back(std::make_unique<Graph>(offsets_path,
        indices_path, weights_path, n_vertices, "stream", false,
        graph.pair_workspace(), &graph));
      readers.push_back(additional.back().get());
    }
    if (graph.paired() && cpu_update == "sgd")
      cpu_cache = graph.retain_rows(0, graph.vertices(),
        memory_limit_bytes - base - cpu_reader);
  }
  float max_weight = 0.0f;
  if constexpr (reciprocal) max_weight = graph.maximum();
  else massive_umap_scan(graph, chunk_rows, max_edges,
    [&](std::uint64_t, std::uint64_t, float weight, std::uint64_t) {
      max_weight = std::max(max_weight, weight);
    });
  if (!(max_weight > 0.0f)) {
    Rcpp::stop("The experimental UMAP graph has no positive edges.");
  }
  const double min_sample_weight =
    static_cast<double>(max_weight) / n_epochs;
  const auto curve = fastembedr_umap_curve(min_dist);
  std::unique_ptr<std::atomic<std::int64_t>[]> delta;
  std::vector<std::uint64_t> worker_offsets;
  double delta_scale = 0.0;
  if (cpu_update == "synchronized") {
    for (std::uint64_t element = 0; element < elements; ++element) {
      if (!std::isfinite(layout[element])) {
        Rcpp::stop("Synchronized UMAP initialization is non-finite.");
      }
    }
    const double contributions = static_cast<double>(graph.edges()) *
      (1.0 + negative_sample_rate);
    const double limit = std::ldexp(1.0, 61) /
      (4.0 * learning_rate * contributions);
    if (!std::isfinite(limit) || limit < 256.0) {
      Rcpp::stop("Synchronized UMAP delta exceeds the fixed-point "
                 "overflow budget.");
    }
    delta_scale = std::exp2(std::floor(std::log2(
      std::min(limit, std::ldexp(1.0, 20)))));
    // An edge contributes to two positive endpoints and can catch up
    // at most two epochs' worth of negative sampling plus rounding.
    const long double max_samples = negative_sample_rate == 0 ? 2.0L :
      2.0L + 2.0L * negative_sample_rate + 2.0L;
    const long double max_update = std::ceil(
      static_cast<long double>(4.0 * learning_rate) * delta_scale + 0.5L);
    if (graph.edges() * max_samples * max_update >= std::ldexp(1.0L, 63))
      Rcpp::stop("Synchronized UMAP delta exceeds the fixed-point range.");
    delta.reset(new std::atomic<std::int64_t>[
      static_cast<std::size_t>(elements)]);
    if constexpr (!reciprocal) {
      worker_offsets = massive_umap_worker_offsets(
        graph, n_threads, chunk_rows, max_edges, min_sample_weight);
      if (graph.paired()) {
        const auto room = memory_limit_bytes - base - n_threads * cpu_reader;
        for (int i = 0; i < n_threads; ++i) {
          cpu_cache += readers[i]->retain_rows(
            graph.vertices() * i / n_threads,
            graph.vertices() * (i + 1) / n_threads,
            (room - cpu_cache) / (n_threads - i));
        }
      }
    }
  }
  std::uint64_t positive_updates = initial_positive;
  std::uint64_t negative_updates = initial_negative;
  std::uint64_t avx_batches = 0;
#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
  const auto vector_kernel = reciprocal && cpu_update == "synchronized" ?
    sync_avx2::select(curve.first, curve.second, dimensions,
                      graph.vertices()) : nullptr;
#endif
  // A file-backed fit may cache pairs opportunistically. Its numerical
  // schedule must not depend on the cache admission decision.
  const int phases = resident_graph ? static_cast<int>(
    std::min<std::uint64_t>(4, (graph.vertices() - 1) / kUmapStripeRows + 1))
    : 1;
  int next_percent = (static_cast<std::int64_t>(start_epoch) * 10 / n_epochs +
    1) * 10;
  for (int epoch = start_epoch; epoch < n_epochs; ++epoch) {
    std::pair<std::uint64_t, std::uint64_t> counts{};
    if (cpu_update == "synchronized") {
      for (int phase = 0; phase < phases; ++phase) {
        const auto part = massive_umap_synchronized_phase(graph, phase, phases,
          readers, layout, delta.get(), elements, dimensions, chunk_rows,
          max_edges, n_threads, epoch, n_epochs,
          negative_sample_rate, learning_rate, curve.first,
          curve.second, repulsion_strength, seed, max_weight,
          delta_scale, worker_offsets
#ifdef FASTEMBEDR_UMAP_SYNC_AVX2_HOST
          , vector_kernel, avx_batches
#endif
          );
        counts.first += part.first;
        counts.second += part.second;
      }
    } else if constexpr (!reciprocal) {
      counts = massive_umap_ordered_tail(graph, layout,
        dimensions, chunk_rows, max_edges, epoch, epoch + 1,
        n_epochs, negative_sample_rate, learning_rate,
        curve.first, curve.second, repulsion_strength, seed,
        max_weight);
    }
    constexpr std::uint64_t exact_limit = 9007199254740991ULL;
    if (counts.first > exact_limit - positive_updates ||
        counts.second > exact_limit - negative_updates) {
      Rcpp::stop("UMAP update counts exceed exact R numeric range.");
    }
    positive_updates += counts.first;
    negative_updates += counts.second;
    for (std::uint64_t element = 0; element < elements; ++element) {
      if (!std::isfinite(layout[element])) {
        Rcpp::stop("Experimental UMAP layout became non-finite.");
      }
    }
    report_graph_progress("UMAP epochs", epoch + 1, n_epochs,
                          next_percent);
    if (checkpoint_every > 0 &&
        ((epoch + 1) % checkpoint_every == 0 || epoch + 1 == n_epochs)) {
      const auto snapshot = output + ".epoch_" +
        std::to_string(epoch + 1) + ".f32";
      massive_umap_write_layout(layout, snapshot, graph.vertices(),
                                dimensions, chunk_rows, bytes);
      Rcpp::Function callback(checkpoint_callback);
      callback(epoch + 1, snapshot,
        static_cast<double>(positive_updates),
        static_cast<double>(negative_updates));
    }
  }
  if (mapped) mapped->finish(output);
  else massive_umap_write_layout(layout, output, graph.vertices(),
                                 dimensions, chunk_rows, bytes);
  auto built = List::create(
    Rcpp::Named("n_vertices") = static_cast<double>(graph.vertices()),
    Rcpp::Named("n_edges") = static_cast<double>(graph.edges()),
    Rcpp::Named("optimizer_row_bits") = row_bits,
    Rcpp::Named("synchronized_clipping") =
      cpu_update != "synchronized" ? "" :
      phases > 1 ? "l2_interaction_and_tapered_phase" :
      graph.vertices() > kUmapStripeRows ? "l2_tapered_total" :
        "l2_interaction_and_epoch",
    Rcpp::Named("resident_update_strategy") =
      reciprocal && std::fegetround() == FE_TONEAREST ?
        "paired_prefetch_fixed_point" : "direct_fixed_point",
    Rcpp::Named("positive_updates") =
      static_cast<double>(positive_updates),
    Rcpp::Named("negative_updates") =
       static_cast<double>(negative_updates));
  if (cpu_reader > 0) {
    built["backend_used"] = "native_cpu_umap_reciprocal_stream";
    built["cpu_graph_workers"] = n_threads;
    built["cpu_graph_cache_bytes"] = cpu_cache;
    built["estimated_peak_ram_bytes"] = base + n_threads * cpu_reader +
      cpu_cache;
    built["reciprocal_graph"] = true;
  }
  if (cpu_update == "synchronized") built["synchronized_phases"] = phases;
  if constexpr (reciprocal) {
    built["synchronized_negative_force"] = avx_batches > 0 ? "avx2" : "scalar";
    built["synchronized_avx2_negative_batches"] =
      static_cast<double>(avx_batches);
  }
  return built;
}

constexpr std::uint64_t kResidentUmapReserve = 128ULL * 1024 * 1024;
constexpr int kResidentSpectralIterations = 50;

int spectral_basis_columns(std::uint64_t rows, int dimensions) {
  return static_cast<int>(std::min<std::uint64_t>(
    rows - 1, std::max(dimensions + 6, 8)));
}

struct ResidentSpectral {
  std::vector<float> layout;
  std::uint64_t peak_bytes = 0;
  int workers = 0, products = 0;
  double reformat_seconds = 0.0;
};

template<class Vertex>
ResidentSpectral massive_umap_resident_spectral(
    resident_umap::ResidentPairsT<Vertex>& graph, int dimensions, int block,
    int seed, int chunk_rows, int workers, double memory_limit);

template<class Vertex, bool Wide>
resident_umap::ResidentPairsT<Vertex> massive_umap_preload_resident(
    const std::string& offsets, const std::string& indices,
    const std::string& weights, double vertices, int chunk_rows,
    std::uint64_t workspace, std::uint64_t spectral_workspace,
    double memory_limit, bool reciprocal) {
  using Graph = FixedCsrGraphSource<Vertex, Wide>;
  Graph source(offsets, indices, weights, vertices, "stream", false,
               reciprocal ? memory_limit : 0);
  const auto block = static_cast<std::uint64_t>(std::min(chunk_rows, 8192));
  const auto reader = (block + 1) * 8 +
    65536 * (source.stored_index_size() + 4) +
    static_cast<std::uint64_t>(source.pair_workspace());
  return resident_umap::ResidentPairsT<Vertex>(
    source.vertices(), source.edges(), reader + kResidentUmapReserve,
    workspace, spectral_workspace, memory_limit, [&](auto consume) {
      for (std::uint64_t first = 1; first <= source.vertices();) {
        const auto rows = std::min(block, source.vertices() - first + 1);
        source.visit(first, rows, [&](std::uint64_t head, std::uint64_t tail,
                     float weight, std::uint64_t) {
          consume(head - 1, tail - 1, weight);
        });
        first += rows;
        Rcpp::checkUserInterrupt();
      }
    });
}

// Use the actual row degrees to bound any reverse-rank overflow records.
// The active lower neighbors of a vertex are a subset of its full row.
// Every positive fuzzy weight through one fits in 30 bits, so this bound
// also holds for any tighter range selected by the epoch schedule.
bool can_cache_cpu_pairs(const std::string& path, std::uint64_t rows,
                         std::uint64_t arcs, double limit) {
  if (rows < 2 || rows > INT32_MAX || !arcs || arcs % 2) return false;
  const double minimum = kResidentUmapReserve + 2.0 * 1024 * 1024 +
    64.0 * rows + 4.0 * arcs + umap_pairs::Reader::workspace(rows, arcs);
  if (minimum > limit) return false;
  if (minimum + 6.0 * arcs <= limit) return true;
  resident_umap::PairCodec<std::uint32_t> codec(rows);
  codec.activate(0, resident_umap::float_bits(1.0f));
  if (codec.rank_mask() >= rows - 1) return true;
  GraphFile offsets(path, 8 * (rows + 1), "stream");
  double used = minimum;
  for (std::uint64_t first = 0; first < rows;) {
    const auto count = std::min<std::uint64_t>(rows - first, 65536);
    const auto* raw = offsets.read(8 * first, 8 * (count + 1));
    auto previous = read_u64(raw);
    for (std::uint64_t i = 1; i <= count; ++i) {
      const auto end = read_u64(raw + 8 * i);
      if (end < previous || end > arcs)
        Rcpp::stop("Invalid reciprocal UMAP offsets.");
      const auto degree = end - previous;
      if (degree > codec.rank_mask())
        used += 12.0 * (degree - codec.rank_mask());
      previous = end;
    }
    if (used > limit) return false;
    first += count;
    Rcpp::checkUserInterrupt();
  }
  return true;
}

}  // namespace

// [[Rcpp::export]]
List massive_umap_optimize_cpp(std::string offsets_path,
                               std::string indices_path,
                               std::string weights_path,
                               double n_vertices,
                               std::string init_path,
                               std::string init_format,
                               int dimensions, std::string output,
                               int n_epochs, int negative_sample_rate,
                               double learning_rate, double min_dist,
                               double repulsion_strength, int seed,
                               int chunk_rows, double memory_limit_bytes,
                               int start_epoch = 0,
                               double positive_done = 0,
                               double negative_done = 0,
                               int checkpoint_every = 0,
                               SEXP checkpoint_callback = R_NilValue,
                               std::string layout_storage = "memory",
                               int n_threads = 1,
                               std::string cpu_update = "sgd",
                               bool resident_graph = false,
                               bool reciprocal = false,
                               SEXP resident_knn = R_NilValue) {
  require_little_endian();
  const bool spectral = init_format == "spectral";
  if ((spectral && (!resident_graph || !init_path.empty() || start_epoch != 0)) ||
      dimensions < 2 || dimensions > 3 || n_epochs < 2 ||
      negative_sample_rate < 0 || negative_sample_rate > 1000 ||
      !std::isfinite(learning_rate) || learning_rate <= 0.0 ||
      !std::isfinite(min_dist) || min_dist < 0.0 || min_dist > 1.0 ||
      !std::isfinite(repulsion_strength) || repulsion_strength <= 0.0 ||
      chunk_rows < 1 || start_epoch < 0 || start_epoch > n_epochs ||
      checkpoint_every < 0 ||
      (start_epoch > 0 && checkpoint_every == 0) ||
      (checkpoint_every > 0 && checkpoint_callback == R_NilValue) ||
      (checkpoint_every == 0 && checkpoint_callback != R_NilValue) ||
      (layout_storage != "memory" && layout_storage != "mmap") ||
      n_threads < 1 || n_threads > 128 ||
      (cpu_update != "sgd" && cpu_update != "synchronized") ||
      (cpu_update == "sgd" && n_threads != 1) ||
      (resident_graph && (layout_storage != "memory" ||
                         cpu_update != "synchronized"))) {
    Rcpp::stop("Invalid experimental UMAP optimizer settings.");
  }
  const auto initial_positive = whole_number(positive_done,
                                             "positive updates");
  const auto initial_negative = whole_number(negative_done,
                                             "negative updates");
  if (layout_storage == "mmap" &&
      init_path == output + ".part") {
    Rcpp::stop("UMAP mapped input cannot be its output .part file.");
  }
  const bool from_knn = !Rf_isNull(resident_knn);
  if (from_knn && (!resident_graph || !spectral || reciprocal ||
      !offsets_path.empty() || n_vertices > INT32_MAX || checkpoint_every ||
      std::filesystem::path(indices_path).extension() != ".u32"))
    Rcpp::stop("Invalid resident UMAP KNN controls.");
  if ((!from_knn && offsets_path.empty()) || indices_path.empty() ||
      weights_path.empty())
    Rcpp::stop("UMAP requires raw CSR offsets, indices, and weights.");
  if (reciprocal && (!std::isfinite(memory_limit_bytes) ||
      memory_limit_bytes <= 0 || n_vertices > INT32_MAX))
    Rcpp::stop("Reciprocal CPU UMAP requires a bounded 32-bit graph.");
  // File-backed optimization can inherit live memory from initialization.
  // Charge it before admitting either a full pair cache or row windows.
  const double inherited = reciprocal && !resident_graph ?
    umap_pairs::cpu_overhead(umap_pairs::live_bytes()) : 0;
  memory_limit_bytes -= inherited;
  if (memory_limit_bytes <= 0)
    Rcpp::stop("UMAP process already exceeds RAM budget.");
  const bool cache_pairs = reciprocal && !resident_graph &&
    cpu_update == "synchronized" && layout_storage == "memory" &&
    can_cache_cpu_pairs(offsets_path, whole_number(n_vertices, "n_vertices"),
      csr_edge_bytes(indices_path, 4) / 4, memory_limit_bytes);
  if (resident_graph || cache_pairs) {
    const auto rows = whole_number(n_vertices, "n_vertices");
    if (!std::isfinite(memory_limit_bytes))
      Rcpp::stop("Resident UMAP requires a finite RAM budget.");
    const auto workspace = kResidentUmapReserve + rows * dimensions * 12;
    const int block = spectral ? spectral_basis_columns(rows, dimensions) : 0;
    if (spectral && (rows <= static_cast<std::uint64_t>(dimensions) ||
        checked_product(rows, block) > std::vector<double>().max_size()))
      Rcpp::stop("Invalid resident UMAP spectral basis extent.");
    // One FP64 basis, a product column, and the inverse-degree vector.
    const auto spectral_workspace = spectral ?
      kResidentUmapReserve + rows * (block + 2) * sizeof(double) : 0;
    using Clock = std::chrono::steady_clock;
    const auto elapsed_since = [](Clock::time_point start) {
      return std::chrono::duration<double>(Clock::now() - start).count();
    };
    auto fit = [&](auto id, auto wide) {
      const auto started = Clock::now();
      using Vertex = decltype(id);
      double input_seconds = 0;
      auto graph = [&] {
        if constexpr (std::is_same_v<Vertex, std::uint32_t>) {
          if (from_knn) {
            const Rcpp::List input(resident_knn);
            const auto k = Rcpp::as<int>(input["k"]);
            KnnGraphSource source(indices_path, weights_path, n_vertices,
                                  k, "stream", "distance");
            source.set_corrections(input["corrections"]);
            return resident_knn::build(source, n_threads, kResidentUmapReserve,
              spectral_workspace, workspace, memory_limit_bytes, input_seconds);
          }
        }
        return massive_umap_preload_resident<Vertex, decltype(wide)::value>(
          offsets_path, indices_path, weights_path, n_vertices, chunk_rows,
          workspace, spectral_workspace, memory_limit_bytes, reciprocal);
      }();
      const auto graph_seconds = elapsed_since(started) - input_seconds;
      const auto spectral_started = Clock::now();
      auto initial = spectral ? massive_umap_resident_spectral(
        graph, dimensions, block, seed, chunk_rows, n_threads,
        memory_limit_bytes) : ResidentSpectral{};
      const auto spectral_peak = initial.peak_bytes;
      const double spectral_seconds = spectral ?
        elapsed_since(spectral_started) : 0.0;
      graph.pack_active(n_epochs, workspace, memory_limit_bytes,
                        [] { Rcpp::checkUserInterrupt(); });
      const double elapsed = elapsed_since(started) - spectral_seconds;
      auto built = massive_umap_cpu_fit(graph, sizeof(Vertex) * 8, "", "", "",
        init_path,
        init_format, output, dimensions, n_epochs, negative_sample_rate,
        learning_rate, min_dist, repulsion_strength, seed, chunk_rows,
        memory_limit_bytes, start_epoch, initial_positive, initial_negative,
        checkpoint_every, checkpoint_callback, layout_storage, n_threads,
        cpu_update, resident_graph, std::move(initial.layout));
      built["backend_used"] = "native_cpu_umap_resident_reciprocal";
      built["resident_pair_bytes"] = static_cast<double>(graph.pair_bytes());
      built["resident_graph_bytes"] =
        static_cast<double>(graph.retained_bytes());
      built["resident_active_pairs"] =
        static_cast<double>(graph.active_pairs());
      built["resident_overflow_pairs"] =
        static_cast<double>(graph.overflows());
      built["resident_vertex_id_bits"] = static_cast<int>(sizeof(Vertex) * 8);
      built["resident_rank_storage"] = graph.dense_ranks() ?
        "separate_dense" : "packed_with_overflow";
      built["resident_packing_peak_bytes"] = static_cast<double>(
        graph.pack_bytes());
      built["directed_csr_retained_bytes"] = 0.0;
      built["resident_input_encoding"] = reciprocal ?
        "reciprocal" : "raw_directed_csr";
      if (reciprocal) {
        built["reciprocal_graph"] = true;
        built["cpu_graph_workers"] = n_threads;
        built["cpu_graph_cache_bytes"] =
          static_cast<double>(graph.retained_bytes());
        if (!resident_graph)
          built["backend_used"] = "native_cpu_umap_reciprocal_cached";
      }
      if (from_knn) {
        built["resident_input_encoding"] = "knn_float32";
        built["resident_input_seconds"] = input_seconds;
        built["resident_graph_build_seconds"] = graph_seconds;
      }
      built["resident_preparation_seconds"] = elapsed;
      built["resident_spectral_seconds"] = spectral_seconds;
      built["resident_spectral_peak_bytes"] =
        static_cast<double>(spectral_peak);
      built["resident_spectral_basis_columns"] = block;
      built["resident_spectral_product_columns"] = initial.products;
      built["resident_spectral_workers"] = initial.workers;
      built["resident_spectral_reformat_seconds"] = initial.reformat_seconds;
      built["resident_spectral_iterations"] =
        spectral ? kResidentSpectralIterations : 0;
      built["estimated_peak_ram_bytes"] = inherited + std::max({
        graph.preload_bytes(), graph.pack_bytes(), spectral_peak,
        graph.retained_bytes() + workspace
      });
      return built;
    };
    if (reciprocal) return fit(std::uint32_t{}, std::false_type{});
    return with_graph_encoding(indices_path, n_vertices, fit);
  }
  auto fit = [&](auto& graph, auto wide) {
      const int row_bits = decltype(wide)::value ? 64 : 32;
      return massive_umap_cpu_fit(graph, row_bits, offsets_path, indices_path,
        weights_path, init_path, init_format, output, dimensions, n_epochs,
        negative_sample_rate, learning_rate, min_dist, repulsion_strength,
        seed, chunk_rows, memory_limit_bytes, start_epoch, initial_positive,
        initial_negative, checkpoint_every, checkpoint_callback,
        layout_storage, n_threads, cpu_update, false);
  };
  if (reciprocal) {
    CsrGraphSource graph(offsets_path, indices_path, weights_path,
      n_vertices, "stream", false, memory_limit_bytes);
    auto built = fit(graph, std::false_type{});
    built["estimated_peak_ram_bytes"] = inherited +
      Rcpp::as<double>(built["estimated_peak_ram_bytes"]);
    return built;
  }
  return with_csr_source(offsets_path, indices_path, weights_path,
    n_vertices, "stream", fit);
}

template <typename Graph>
List massive_umap_metal_fit(Graph& graph, const std::string& init_path,
    const std::string& init_format, int n_components, const std::string& output,
    int n_epochs, int negative_sample_rate, double learning_rate,
    double min_dist, double repulsion_strength, int seed, int chunk_rows,
    int edge_capacity, double memory_limit_bytes, int start_epoch,
    std::uint64_t initial_positive, std::uint64_t initial_negative,
    int checkpoint_every, SEXP checkpoint_callback,
    const std::string& layout_storage, int cpu_workers,
    double process_limit_bytes) {
  edge_capacity = static_cast<int>(std::min<std::uint64_t>(
    edge_capacity, std::max<std::uint64_t>(graph.edges(), 1)));
  constexpr auto endpoint_width = Graph::index_size();
  using Endpoint = std::conditional_t<endpoint_width == 8,
                                      std::uint64_t, std::uint32_t>;
  const auto shape = fastembedr_metal_umap_shape(graph.vertices(),
    n_components, endpoint_width);
  FileMatrixSource init(init_path, init_format, "stream",
                        graph.vertices(), n_components);
  const auto elements = shape.elements;
  const auto bytes = shape.bytes;
  const auto staging_bytes = static_cast<std::uint64_t>(
    std::min(chunk_rows, 8192)) * n_components * 4;
  const auto offset_bytes = fastembedr_metal_umap_extra_csr_offset_bytes(
    graph.vertices(), chunk_rows);
  SEXP cached_setting = Rf_GetOption1(
    Rf_install("fastEmbedR.metal_umap_cache_graph"));
  const bool cache_graph = Rf_isNull(cached_setting) ?
    graph.vertices() >= 100000 :
    Rf_isLogical(cached_setting) && Rf_xlength(cached_setting) == 1 &&
      LOGICAL(cached_setting)[0] == TRUE;
  const bool cached = cache_graph && n_components == 2 &&
    checkpoint_every == 0 && start_epoch == 0 && !shape.wide_coordinates;
  const auto delta = metal_umap_delta::delta_bytes(
    graph.vertices(), edge_capacity, n_components);
  const auto labels = metal_umap_delta::label_bytes(edge_capacity);
  const auto reader_bytes = graph.pair_workspace();
  const auto host_bytes = bytes + reader_bytes + static_cast<double>(
    staging_bytes + offset_bytes + metal_umap_delta::workspace_bytes(
      edge_capacity, endpoint_width)) +
    edge_capacity * (2.0 * endpoint_width + 12.0) + 128.0 * 1024 * 1024;
  const auto device_bytes = bytes + static_cast<double>(delta + labels) +
    edge_capacity * (2.0 * endpoint_width + 16.0) + 8.0 * 65536;
  const double required = host_bytes + device_bytes;
  if (!std::isfinite(memory_limit_bytes) || memory_limit_bytes > (1ULL << 53) ||
      memory_limit_bytes <= 0 || (!cached && required > memory_limit_bytes)) {
    Rcpp::stop("Metal UMAP layout exceeds the shared-memory budget.");
  }
  if (reader_bytes + offset_bytes + staging_bytes > memory_limit_bytes)
    Rcpp::stop("Metal UMAP graph reader exceeds the memory budget.");
  if (layout_storage == "mmap" && init_path == output + ".part") {
    Rcpp::stop("Metal UMAP mapped input cannot be its output .part file.");
  }
  // Wide layouts cannot use the compact optimizer. Check the snapshot
  // device limit before scanning the graph for its maximum edge weight.
  if (shape.wide_coordinates)
    fastembedr_massive_umap_metal_validate_device_layout(bytes);
  float max_weight = 0.0f, row_max = 0.0f, row_floor = 1.0f;
  std::uint64_t rows_seen = 0;
  // Consecutive active heads are guaranteed when every row has a
  // non-self edge above the epoch cutoff. Check during the maximum scan.
  massive_umap_scan(graph, chunk_rows, edge_capacity,
    [&](std::uint64_t head, std::uint64_t tail, float weight, std::uint64_t) {
      max_weight = std::max(max_weight, weight);
      if (!cached) return;
      if (head == rows_seen) {
        if (rows_seen) row_floor = std::min(row_floor, row_max);
        row_max = 0;
        ++rows_seen;
      }
      if (head != tail) row_max = std::max(row_max, weight);
    });
  const bool contiguous = rows_seen == graph.vertices() &&
    std::min(row_floor, row_max) >= max_weight / n_epochs;
  if (!(max_weight > 0.0f)) {
    Rcpp::stop("The full-graph Metal UMAP graph has no positive edges.");
  }
  const auto curve = fastembedr_umap_curve(min_dist);
  if (cached) {
    const auto scan = [&](std::uint64_t first, const auto& consume) {
      massive_umap_scan(graph, chunk_rows, edge_capacity, consume, first);
    };
    fastembedr::MetalUmapCsrCursor tail{graph.vertices() + 1, graph.edges()};
    const auto fill = [&](std::uint64_t cache_edges,
                          const FastembedrUmapCompactAppend& append) {
      fastembedr::metal_umap_csr_fill(scan, {}, max_weight, n_epochs,
        cache_edges, cache_edges < graph.edges() ? &tail : nullptr, append);
    };
    const auto replay_tail = [&](const FastembedrUmapCompactAppend& append) {
      fastembedr::metal_umap_csr_fill(scan, tail, max_weight, n_epochs,
        0, nullptr, append);
    };
    const double host_workspace = staging_bytes + offset_bytes +
      edge_capacity * 32.0 + 65536.0 * 12.0;
    const auto block_rows = std::min(chunk_rows, 8192);
    const auto layout_workspace = static_cast<std::size_t>(block_rows) * 2;
    std::vector<float> block(layout_workspace);
    const auto visit_layout = [&](const auto& visit) {
      for (std::uint64_t row = 0; row < graph.vertices();) {
        const auto count = std::min<std::uint64_t>(
          block_rows, graph.vertices() - row);
        init.read_rows(row, count, block.data());
        visit(2 * row, 2 * count);
        row += count;
      }
    };
    constexpr float fixed_scale = 65536.0f;
    const auto to_fixed = [](float value) {
      if (!std::isfinite(value) || std::abs(value) > 16000.0f)
        Rcpp::stop("Cached Metal UMAP initialization is invalid.");
      return static_cast<std::int32_t>(value * fixed_scale);
    };
    const auto initialize = [&](std::int32_t* fixed) {
      visit_layout([&](std::uint64_t offset, std::uint64_t count) {
        for (std::uint64_t i = 0; i < count; ++i)
          fixed[offset + i] = to_fixed(block[i]);
      });
    };
    const auto finish = [&](const std::int32_t* fixed) {
      Float32Sink sink(output);
      std::uint64_t changed = 0;
      visit_layout([&](std::uint64_t offset, std::uint64_t count) {
        for (std::uint64_t i = 0; i < count; ++i) {
          const auto initial = to_fixed(block[i]);
          changed += (initial != fixed[offset + i]);
          block[i] = static_cast<float>(fixed[offset + i]) / fixed_scale;
        }
        sink.append(block.data(), count);
      });
      sink.finish(bytes);
      return changed;
    };
    const auto result = fastembedr_massive_umap_metal_compact(
      static_cast<int>(graph.vertices()), n_epochs,
      negative_sample_rate, learning_rate, curve.first, curve.second,
      repulsion_strength, seed, graph.edges(), contiguous,
      memory_limit_bytes - reader_bytes,
      process_limit_bytes, host_workspace, output, fill, replay_tail,
      initialize, finish);
    if (result.bytes > 0) {
      return List::create(
        Rcpp::Named("n_vertices") = static_cast<double>(graph.vertices()),
        Rcpp::Named("n_edges") = static_cast<double>(graph.edges()),
        Rcpp::Named("positive_updates") = NA_REAL,
        Rcpp::Named("negative_updates") = NA_REAL,
        Rcpp::Named("backend_used") = "metal_cached_compact_sgd",
        Rcpp::Named("metal_epochs") = n_epochs,
        Rcpp::Named("cpu_tail_epochs") = 0,
        Rcpp::Named("metal_seconds") = result.device_seconds,
        Rcpp::Named("cache_prepare_seconds") = result.prepare_seconds,
        Rcpp::Named("metal_guarded_vertices") =
          static_cast<double>(result.guarded_vertices),
        Rcpp::Named("metal_head_encoding") =
          result.packed_heads ? "base_mask32" : "uint32",
        Rcpp::Named("cached_edges") = static_cast<double>(result.cached_edges),
        Rcpp::Named("packed_scratch_bytes") =
          static_cast<double>(result.spill_bytes),
        Rcpp::Named("csr_tail_edges_per_epoch") =
          static_cast<double>(result.csr_tail_edges),
        Rcpp::Named("optimizer_workspace_estimate_bytes") =
          static_cast<double>(result.bytes) + host_workspace +
            result.live_process_bytes,
        Rcpp::Named("metal_live_process_bytes") =
          static_cast<double>(result.live_process_bytes),
        Rcpp::Named("metal_additional_buffer_budget_bytes") =
          static_cast<double>(result.buffer_budget_bytes),
        Rcpp::Named("active_edges") = static_cast<double>(result.active_edges),
        Rcpp::Named("coordinates_changed") =
          static_cast<double>(result.coordinates_changed),
        Rcpp::Named("epochs_dispatched") = result.epochs_dispatched,
        Rcpp::Named("cpu_tail_seconds") = 0.0,
        Rcpp::Named("observed_metal_owned_buffer_peak_bytes") =
          static_cast<double>(result.bytes));
    }
  }
  if (required > memory_limit_bytes)
    Rcpp::stop("Metal UMAP snapshot workspace exceeds the memory budget.");
  std::unique_ptr<MappedUmapLayout> mapped;
  if (layout_storage == "mmap")
    mapped = std::make_unique<MappedUmapLayout>(output, bytes, start_epoch > 0);
  const auto read_init = [&](std::uint64_t row, std::uint64_t count,
                             float* values) {
    init.read_rows(row, count, values);
  };
  using MetalContext = std::unique_ptr<void, decltype(
    &fastembedr_massive_umap_metal_destroy)>;
  MetalContext context(fastembedr_massive_umap_metal_create_streamed(
    read_init, graph.vertices(), n_components, std::min(chunk_rows, 8192),
    n_epochs, negative_sample_rate, learning_rate,
    curve.first, curve.second, repulsion_strength, seed, endpoint_width),
    fastembedr_massive_umap_metal_destroy);
  const auto read_layout = [&](std::uint64_t row, std::uint64_t count,
                               float* values) {
    fastembedr_massive_umap_metal_download_rows(
      context.get(), row, count, values);
  };
  fastembedr_massive_umap_metal_set_budget(context.get(),
    static_cast<std::uint64_t>(memory_limit_bytes - host_bytes));
  std::vector<Endpoint> heads(edge_capacity), tails(edge_capacity);
  std::vector<int> negatives(edge_capacity);
  std::vector<std::uint64_t> edge_ordinals(edge_capacity);
  auto positive = initial_positive;
  auto negative = initial_negative;
  const double min_weight = max_weight / n_epochs;
  int next_percent = (start_epoch * 100 / n_epochs / 10 + 1) * 10;
  const auto metal_started = std::chrono::steady_clock::now();
  for (int epoch = start_epoch; epoch < n_epochs; ++epoch) {
    int active = 0;
    std::uint64_t sample_edge = 0;
    auto flush = [&]() {
      negative += fastembedr_massive_umap_metal_step(
        context.get(), heads.data(), tails.data(),
        negatives.data(), edge_ordinals.data(), active, epoch);
      active = 0;
      Rcpp::checkUserInterrupt();
    };
    massive_umap_scan(graph, chunk_rows, edge_capacity,
      [&](std::uint64_t head, std::uint64_t tail, float weight, std::uint64_t) {
        if (weight < min_weight) return;
        const auto edge = sample_edge++;
        const auto period = massive_umap_period(max_weight, weight);
        if (!massive_umap_due(epoch, period)) return;
        heads[active] = static_cast<Endpoint>(head);
        tails[active] = static_cast<Endpoint>(tail);
        edge_ordinals[active] = edge;
        negatives[active] = massive_umap_negative_count(
          epoch, period, negative_sample_rate);
        ++positive;
        if (++active == edge_capacity) flush();
      });
    flush();
    report_graph_progress("Metal UMAP epochs", epoch + 1,
                          n_epochs, next_percent);
    if (checkpoint_every > 0 &&
        ((epoch + 1) % checkpoint_every == 0 ||
          epoch + 1 == n_epochs)) {
      const auto snapshot = output + ".epoch_" +
        std::to_string(epoch + 1) + ".f32";
      Float32Sink sink(snapshot);
      const auto block = std::min(chunk_rows, 8192);
      std::vector<float> buffer(static_cast<std::size_t>(block) * n_components);
      for (std::uint64_t row = 0; row < graph.vertices();) {
        const auto count = std::min<std::uint64_t>(
          block, graph.vertices() - row);
        read_layout(row, count, buffer.data());
        sink.append(buffer.data(), count * n_components);
        row += count;
        Rcpp::checkUserInterrupt();
      }
      sink.finish(bytes);
      Rcpp::Function callback(checkpoint_callback);
      callback(epoch + 1, snapshot,
        static_cast<double>(positive),
        static_cast<double>(negative));
    }
  }
  std::vector<float> resident;
  if (mapped) {
    mapped->fill(graph.vertices(), n_components, chunk_rows, read_layout);
  } else {
    resident.resize(static_cast<std::size_t>(elements));
    fastembedr_massive_umap_metal_download(context.get(), resident.data());
  }
  float* layout = mapped ? mapped->data() : resident.data();
  const auto peak_buffers =
    fastembedr_massive_umap_metal_peak_buffers(context.get());
  context.reset();
  const double metal_seconds = std::chrono::duration<double>(
    std::chrono::steady_clock::now() - metal_started).count();
  const int tail_epochs = n_components == 2 ? 25 : 50;
  const auto tail_started = std::chrono::steady_clock::now();
  const int requested_workers = std::min(cpu_workers, 32);
  const auto workspace = fastembedr_metal_tail::workspace_bytes(
    graph.vertices(), requested_workers, exact_tail::Actions::supported(
      max_weight, tail_epochs, negative_sample_rate));
  const bool grouped = requested_workers > 1 &&
    workspace <= memory_limit_bytes - required - edge_capacity * 4.0;
  const auto tail = grouped ? fastembedr_metal_tail::grouped(
    [&](const auto& consume) {
      massive_umap_scan(graph, chunk_rows, edge_capacity,
        [&](std::uint64_t head, std::uint64_t tail, float weight,
            std::uint64_t) { consume(head, tail, weight); });
    },
    [&](int epoch, std::uint64_t ordinal, int draw) {
      return fastembedr_umap_negative_vertex(
        graph.vertices(), seed, epoch, ordinal, draw);
    },
    [&](double alpha, std::uint64_t head, std::uint64_t tail) {
      massive_umap_attract(layout, head, tail, n_components,
                           curve.first, curve.second, alpha);
    },
    [&](double alpha, std::uint64_t head, std::uint64_t tail) {
      massive_umap_repulse(layout, head, tail, n_components,
        curve.first, curve.second, repulsion_strength, alpha);
    },
    layout, graph.vertices(), n_components, seed, tail_epochs,
    negative_sample_rate, max_weight, learning_rate, requested_workers) :
    massive_umap_ordered_tail(graph, layout,
      n_components, chunk_rows, edge_capacity, 0, tail_epochs,
      tail_epochs, negative_sample_rate, learning_rate, curve.first,
      curve.second, repulsion_strength, seed, max_weight);
  positive += tail.first;
  negative += tail.second;
  const double cpu_tail_seconds = std::chrono::duration<double>(
    std::chrono::steady_clock::now() - tail_started).count();
  for (std::size_t i = 0; i < elements; ++i) {
    if (!std::isfinite(layout[i])) {
      Rcpp::stop("Full-graph Metal UMAP produced nonfinite coordinates.");
    }
  }
  if (mapped) mapped->finish(output);
  else massive_umap_write_layout(layout, output,
                                graph.vertices(), n_components,
                                chunk_rows, bytes);
  return List::create(
    Rcpp::Named("n_vertices") =
      static_cast<double>(graph.vertices()),
    Rcpp::Named("n_edges") = static_cast<double>(graph.edges()),
    Rcpp::Named("positive_updates") =
      static_cast<double>(positive),
    Rcpp::Named("negative_updates") =
      static_cast<double>(negative),
    Rcpp::Named("backend_used") = "metal_snapshot_cpu_ordered_tail",
    Rcpp::Named("coordinate_offset_bits") =
      shape.wide_coordinates ? 64 : 32,
    Rcpp::Named("endpoint_index_bits") = static_cast<int>(endpoint_width * 8),
    Rcpp::Named("metal_epochs") = n_epochs,
    Rcpp::Named("cpu_tail_epochs") = tail_epochs,
    Rcpp::Named("cpu_tail_execution") = grouped ? "grouped" :
      (requested_workers > 1 ? "serial_memory_limit" : "serial"),
    Rcpp::Named("cpu_tail_workers") = grouped ? requested_workers : 1,
    Rcpp::Named("cpu_tail_workspace_estimate_bytes") =
      grouped ? static_cast<double>(workspace) : 0.0,
    Rcpp::Named("metal_seconds") = metal_seconds,
    Rcpp::Named("snapshot_edge_reader") = "csr_scan",
    Rcpp::Named("metal_epoch_host_layout_bytes") = 0.0,
    Rcpp::Named("metal_device_buffer_bytes_bound") = device_bytes,
    Rcpp::Named("metal_optimizer_workspace_bound") = required,
    Rcpp::Named("metal_delta_storage") = "bounded_touched_vertex_slots",
    Rcpp::Named("metal_coordinate_update_policy") = "euclidean_norm_limited",
    Rcpp::Named("metal_fixed_point_policy") = "checked_q16_stop_before_output",
    Rcpp::Named("cache_budget_insufficient") = cached,
    Rcpp::Named("observed_metal_owned_buffer_peak_bytes") =
      static_cast<double>(peak_buffers),
        Rcpp::Named("cpu_tail_seconds") = cpu_tail_seconds);
}

// [[Rcpp::export]]
List massive_umap_optimize_metal_cpp(std::string offsets_path,
    std::string indices_path, std::string weights_path,
    double n_vertices, std::string init_path,
    std::string init_format, int n_components, std::string output,
    int n_epochs, int negative_sample_rate,
    double learning_rate, double min_dist,
    double repulsion_strength, int seed, int chunk_rows,
    int edge_capacity, double memory_limit_bytes,
    int start_epoch = 0, double positive_done = 0,
    double negative_done = 0, int checkpoint_every = 0,
    SEXP checkpoint_callback = R_NilValue,
    std::string layout_storage = "memory", int cpu_workers = 1,
    double process_limit_bytes = 0, bool reciprocal = false) {
  require_little_endian();
  if ((n_components != 2 && n_components != 3) ||
      n_epochs < 2 || negative_sample_rate < 0 ||
      negative_sample_rate > 1000 || chunk_rows < 1 ||
      edge_capacity < 1 || start_epoch < 0 || cpu_workers < 1 ||
      !std::isfinite(process_limit_bytes) || process_limit_bytes < 0 ||
      start_epoch > n_epochs || checkpoint_every < 0 ||
      (start_epoch > 0 && checkpoint_every == 0) ||
      (checkpoint_every > 0 && checkpoint_callback == R_NilValue) ||
      (layout_storage != "memory" && layout_storage != "mmap")) {
    Rcpp::stop("Invalid full-graph Metal UMAP controls.");
  }
  const auto initial_positive = whole_number(positive_done,
                                              "positive updates");
  const auto initial_negative = whole_number(negative_done,
                                              "negative updates");
  const auto optimize = [&](auto& graph, auto) {
      auto fit = massive_umap_metal_fit(graph, init_path, init_format,
        n_components, output, n_epochs, negative_sample_rate, learning_rate,
        min_dist, repulsion_strength, seed, chunk_rows, edge_capacity,
        memory_limit_bytes, start_epoch, initial_positive, initial_negative,
        checkpoint_every, checkpoint_callback, layout_storage, cpu_workers,
        process_limit_bytes);
      fit["reciprocal_graph"] = graph.paired();
      fit["pair_reader_bytes"] = graph.pair_workspace();
      return fit;
  };
  if (reciprocal) {
    if (!std::isfinite(memory_limit_bytes) || memory_limit_bytes <= 0)
      Rcpp::stop("Metal UMAP requires a bounded pair reader.");
    CsrGraphSource graph(offsets_path, indices_path, weights_path,
      n_vertices, "stream", false, memory_limit_bytes);
    return optimize(graph, std::false_type{});
  }
  return with_csr_source(offsets_path, indices_path, weights_path,
    n_vertices, "stream", optimize);
}

#ifdef FASTEMBEDR_HAS_CUDA
namespace {

void massive_umap_cuda_check(int status) {
  if (status != 0) {
    Rcpp::stop(std::string("Massive CUDA UMAP failed: ") +
               fastembedr_cuda_embedding_last_error());
  }
}

#ifdef FASTEMBEDR_HAS_NCCL
struct UmapRankProgress {
  double graph_seconds = 0;
  double step_seconds = 0;
  double visits = 0;
  double rows = 0;
  std::uint64_t retained = 0, upload = 0, pairs = 0, blocks = 0;
};

#include "umap_pair_schedule.h"
#include "umap_pair_owner.h"

UmapRankProgress massive_umap_rank_epoch(CsrGraphSource& graph,
    void* context, int rank, std::uint64_t owner_rows,
    int chunk_rows, int edge_capacity, float min_weight,
    float max_weight, int epoch) {
  UmapRankProgress progress;
  std::vector<int> heads(edge_capacity), tails(edge_capacity);
  std::vector<float> weights(edge_capacity), periods(edge_capacity);
  const auto first_row = static_cast<std::uint64_t>(rank) *
    owner_rows + 1;
  const auto last_row = std::min(graph.vertices(),
    first_row + owner_rows - 1);
  for (auto first = first_row; first <= last_row;) {
    const auto rows = std::min(graph.bounded_rows(first,
      chunk_rows, edge_capacity, true), last_row - first + 1);
    int active = 0;
    auto flush = [&]() {
      if (active == 0) return;
      const auto started = std::chrono::steady_clock::now();
      const int status = fastembedr_massive_umap_multigpu_step(
        context, rank, heads.data(), tails.data(), weights.data(),
        periods.data(), active, epoch);
      if (status != 0) throw std::runtime_error(
        fastembedr_cuda_embedding_last_error());
      progress.step_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
      progress.visits += active;
      active = 0;
    };
    const auto visit_started = std::chrono::steady_clock::now();
    const auto before_steps = progress.step_seconds;
    graph.visit(first, rows,
      [&](std::uint64_t source, std::uint32_t target,
          float weight, std::uint64_t) {
        if (weight < min_weight) return;
        heads[active] = static_cast<int>(source - 1);
        tails[active] = static_cast<int>(target - 1);
        weights[active] = weight;
        periods[active] = max_weight /
          std::max(weight, 1.0e-6f);
        if (++active == edge_capacity) flush();
      }, false);
    progress.rows += rows;
    progress.graph_seconds += std::max(0.0,
      std::chrono::duration<double>(
        std::chrono::steady_clock::now() - visit_started).count() -
      (progress.step_seconds - before_steps));
    flush();
    first += rows;
  }
  return progress;
}
#endif

template <typename Verify>
void massive_umap_cuda_write(void* context, const std::string& output,
                             std::uint64_t vertices, int chunk_rows,
                             int dimensions, bool multi_device,
                             Verify verify_inputs, bool wide = false) {
  verify_inputs();
  const auto rows = std::min(chunk_rows, 8192);
  std::vector<float> buffer(
    static_cast<std::size_t>(rows) * dimensions);
  Float32Sink sink(output);
  for (std::uint64_t first = 0; first < vertices;) {
    const auto count = static_cast<int>(std::min<std::uint64_t>(
      rows, vertices - first));
    int status = 1;
#ifdef FASTEMBEDR_HAS_NCCL
    if (multi_device) status =
      fastembedr_massive_umap_multigpu_download(context,
        static_cast<int>(first), count, buffer.data());
    else
#endif
    if (wide) status = fastembedr_massive_umap_cuda_wide_download(
      context, first, count, buffer.data());
    else status = fastembedr_massive_umap_cuda_download(context,
      static_cast<int>(first), count, buffer.data());
    massive_umap_cuda_check(status);
    for (int i = 0; i < count * dimensions; ++i) {
      if (!std::isfinite(buffer[i])) {
        Rcpp::stop("Massive CUDA UMAP produced non-finite coordinates.");
      }
    }
    sink.append(buffer.data(),
      static_cast<std::uint64_t>(count) * dimensions);
    first += count;
    Rcpp::checkUserInterrupt();
  }
  verify_inputs();
  sink.finish(checked_product(vertices, dimensions * 4));
}

struct WideUmapCudaControls {
  int epochs, negatives, seed, chunk_rows, edge_capacity, start_epoch, every;
  int dimensions;
  double learning_rate, min_dist, repulsion, ram_limit, device_limit, visits;
  SEXP checkpoint;
};

struct WideUmapCudaProgress {
  double graph_seconds = 0, device_seconds = 0, finalize_seconds = 0;
  double uploaded_edges = 0, uploaded_bytes = 0;
  std::uint64_t visits = 0;
};

template <typename Graph>
void massive_umap_cuda_wide_epoch(Graph& graph, void* device, int epoch,
    int capacity, float minimum, std::vector<int>& ends,
    WideUmapCudaProgress& progress) {
  constexpr std::uint64_t exact_limit = UINT64_C(9007199254740991);
  const auto begin = std::chrono::steady_clock::now();
  const auto previous_steps = progress.device_seconds;
  for (std::uint64_t first = 1; first <= graph.vertices();) {
    const auto rows = graph.bounded_rows(first, ends.size(), capacity, true);
    graph.template visit_cuda_rows<true>(first, rows, capacity, ends.data(),
      minimum, [&](const void* ids, const void* values,
                   int edges, int eligible, std::uint64_t) {
        if (static_cast<std::uint64_t>(eligible) >
            exact_limit - progress.visits)
          Rcpp::stop("Wide CUDA UMAP edge visits exceed exact R range.");
        progress.visits += eligible;
        if (!eligible || !epoch) return;
        const auto step = std::chrono::steady_clock::now();
        massive_umap_cuda_check(fastembedr_massive_umap_cuda_wide_step(
          device, first - 1, static_cast<int>(rows), ends.data(), ids,
          static_cast<const float*>(values), edges, epoch, minimum));
        progress.device_seconds += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - step).count();
        progress.uploaded_edges += edges;
        progress.uploaded_bytes += double(edges) * (Graph::index_size() + 4)
          + 4.0 * rows;
      });
    first += rows;
    Rcpp::checkUserInterrupt();
  }
  progress.graph_seconds += std::max(0.0, std::chrono::duration<double>(
    std::chrono::steady_clock::now() - begin).count() -
    (progress.device_seconds - previous_steps));
  const auto finish = std::chrono::steady_clock::now();
  massive_umap_cuda_check(fastembedr_massive_umap_cuda_wide_finish_epoch(
    device));
  progress.finalize_seconds += std::chrono::duration<double>(
    std::chrono::steady_clock::now() - finish).count();
}

void massive_umap_cuda_wide_load(void* device, FileMatrixSource& init,
    std::uint64_t vertices, int staged_rows, int dimensions) {
  std::vector<float> values(static_cast<std::size_t>(staged_rows) * dimensions);
  for (std::uint64_t first = 0; first < vertices;) {
    const auto rows = static_cast<int>(std::min<std::uint64_t>(
      staged_rows, vertices - first));
    init.read_rows(first, rows, values.data());
    if (std::any_of(values.begin(), values.begin() + rows * dimensions,
        [](float value) { return !std::isfinite(value); }))
      Rcpp::stop("Wide CUDA UMAP initialization is non-finite.");
    massive_umap_cuda_check(fastembedr_massive_umap_cuda_wide_upload(
      device, first, rows, values.data()));
    first += rows;
    Rcpp::checkUserInterrupt();
  }
}

template <typename Id>
List massive_umap_cuda_wide_fit(const std::string& offsets,
    const std::string& indices, const std::string& weights, double vertices,
    const std::string& init_path, const std::string& init_format,
    const std::string& output, const WideUmapCudaControls& controls) {
  constexpr double mib = 1024.0 * 1024;
  constexpr std::uint32_t width = sizeof(Id);
  using Clock = std::chrono::steady_clock;
  using Graph = FixedCsrGraphSource<Id, true>;
  Graph graph(offsets, indices, weights, vertices, "stream");
  const int rows = std::min(controls.chunk_rows, controls.edge_capacity);
  const int staged = std::min(rows, 8192);
  const int dims = controls.dimensions;
  const auto layout_bytes = checked_product(graph.vertices(), dims * 4);
  const double host_bytes = 128 * mib + 8.0 * staged * dims +
    (width + 4.0) * controls.edge_capacity + 12.0 * rows + 8;
  const double vram_bytes = layout_bytes +
    (2 * width + 8.0) * controls.edge_capacity;
  const double free_bytes = Rcpp::as<double>(
    massive_cuda_memory_cpp()["free_bytes"]);
  if (!std::isfinite(controls.ram_limit) ||
      host_bytes > controls.ram_limit || std::isnan(controls.device_limit) ||
      vram_bytes > std::min(controls.device_limit, free_bytes - 64 * mib))
    Rcpp::stop("Wide CUDA UMAP exceeds its RAM or VRAM budget.");
  const auto source_identity = [&]() {
    return std::array<std::string, 4>{graph_file_identity(offsets, true),
      graph_file_identity(indices, true), graph_file_identity(weights, true),
      graph_file_identity(init_path, true)};
  };
  const auto identity = source_identity();
  const auto verify = [&]() {
    if (source_identity() != identity)
      Rcpp::stop("Wide CUDA UMAP graph or initialization changed.");
  };
  graph.prepare_cuda_rows(rows, controls.edge_capacity);
  WideUmapCudaProgress progress;
  progress.visits = whole_number(controls.visits, "edge visits");
  const auto scan_started = Clock::now();
  float maximum = 0.0f;
  massive_umap_scan(graph, rows, controls.edge_capacity,
    [&](std::uint64_t, std::uint64_t, float value, std::uint64_t) {
      maximum = std::max(maximum, value);
    });
  progress.graph_seconds = std::chrono::duration<double>(
    Clock::now() - scan_started).count();
  if (!(maximum > 0))
    Rcpp::stop("Wide CUDA UMAP graph has no positive edges.");
  verify();
  const auto curve = fastembedr_umap_curve(controls.min_dist);
  auto destroy = &fastembedr_massive_umap_cuda_wide_destroy;
  std::unique_ptr<void, decltype(destroy)> device(
    fastembedr_massive_umap_cuda_wide_create(graph.vertices(), dims,
      controls.edge_capacity, controls.epochs, controls.negatives,
      static_cast<float>(controls.learning_rate),
      static_cast<float>(curve.first), static_cast<float>(curve.second),
      static_cast<float>(controls.repulsion), maximum,
      static_cast<unsigned int>(controls.seed), width), destroy);
  if (!device) massive_umap_cuda_check(1);
  FileMatrixSource init(init_path, init_format, "stream", vertices, dims);
  massive_umap_cuda_wide_load(device.get(), init, graph.vertices(),
                             staged, dims);
  std::vector<int> row_ends(rows);
  const float minimum = maximum / static_cast<float>(controls.epochs);
  int next = (static_cast<std::int64_t>(controls.start_epoch) * 10 /
              controls.epochs + 1) * 10;
  for (int epoch = controls.start_epoch; epoch < controls.epochs; ++epoch) {
    verify();
    massive_umap_cuda_wide_epoch(graph, device.get(), epoch,
      controls.edge_capacity, minimum, row_ends, progress);
    report_graph_progress("Wide CUDA UMAP epochs", epoch + 1,
                          controls.epochs, next);
    if (controls.every > 0 &&
        ((epoch + 1) % controls.every == 0 || epoch + 1 == controls.epochs)) {
      const auto path = output + ".epoch_" + std::to_string(epoch + 1) + ".f32";
      massive_umap_cuda_write(device.get(), path, graph.vertices(), staged,
                              dims, false, verify, true);
      Rcpp::Function callback(controls.checkpoint);
      callback(epoch + 1, path, 0.0, 0.0, double(progress.visits));
    }
  }
  massive_umap_cuda_write(device.get(), output, graph.vertices(), staged,
                          dims, false, verify, true);
  const auto stream = List::create(
    Rcpp::Named("uploaded_graph_edges_this_call") = progress.uploaded_edges,
    Rcpp::Named("graph_upload_payload_bytes") = progress.uploaded_bytes);
  return List::create(
    Rcpp::Named("backend_used") = "native_cuda_umap_wide_csr",
    Rcpp::Named("graph_feeder") = "wide_csr_rows",
    Rcpp::Named("n_vertices") = double(graph.vertices()),
    Rcpp::Named("n_edges") = double(graph.edges()),
    Rcpp::Named("optimizer_row_bits") = 64,
    Rcpp::Named("endpoint_index_bits") = int(width * 8),
    Rcpp::Named("stream_resources") = stream,
    Rcpp::Named("host_workspace_bytes_estimate") = host_bytes,
    Rcpp::Named("edge_visits") = double(progress.visits),
    Rcpp::Named("graph_visit_seconds") = progress.graph_seconds,
    Rcpp::Named("device_step_seconds") = progress.device_seconds,
    Rcpp::Named("synchronization_seconds") = 0.0,
    Rcpp::Named("finalization_block_seconds") = progress.finalize_seconds,
    Rcpp::Named("positive_updates") = NA_REAL,
    Rcpp::Named("negative_updates") = NA_REAL);
}

}  // namespace
#endif

// [[Rcpp::export]]
bool massive_nccl_available_cpp() {
#ifdef FASTEMBEDR_HAS_NCCL
  return true;
#else
  return false;
#endif
}

// [[Rcpp::export]]
List massive_umap_optimize_cuda_cpp(std::string offsets_path,
    std::string indices_path, std::string weights_path,
    double n_vertices, std::string init_path,
    std::string init_format, std::string output,
    int n_epochs, int negative_sample_rate,
    double learning_rate, double min_dist,
    double repulsion_strength, int seed, int chunk_rows,
    int edge_capacity, double memory_limit_bytes,
    int start_epoch = 0, int checkpoint_every = 0,
    SEXP checkpoint_callback = R_NilValue,
    double visits_done = 0, int dimensions = 2,
    std::string layout_storage = "memory",
    SEXP devices = R_NilValue, bool cache_graph = true,
    double device_memory_limit = 0, int wide_index_bytes = 0,
    bool reciprocal = false, int cpu_workers = 1) {
#ifndef FASTEMBEDR_HAS_CUDA
  Rcpp::stop("Native massive CUDA UMAP is unavailable; no CPU fallback.");
#else
  require_little_endian();
  Rcpp::IntegerVector device_ids =
    Rf_isNull(devices) ? Rcpp::IntegerVector() :
    Rcpp::as<Rcpp::IntegerVector>(devices);
  const bool multi_device = device_ids.size() > 0;
#ifndef FASTEMBEDR_HAS_NCCL
  if (multi_device) Rcpp::stop(
    "Coordinated CUDA UMAP needs a build linked with NCCL.");
#endif
  if (cpu_workers < 1) Rcpp::stop("Invalid CUDA UMAP worker count.");
  if (reciprocal && (wide_index_bytes || layout_storage != "memory" ||
      !std::isfinite(memory_limit_bytes) || memory_limit_bytes <= 0))
    Rcpp::stop("Reciprocal CUDA UMAP requires a bounded device layout.");
  if (multi_device && layout_storage != "memory") Rcpp::stop(
    "Coordinated CUDA UMAP needs device storage.");
  if (n_epochs < 2 || negative_sample_rate < 0 ||
      negative_sample_rate > 1000 || chunk_rows < 1 ||
      edge_capacity < 1 || start_epoch < 0 ||
      (dimensions != 2 && dimensions != 3) ||
      (layout_storage != "memory" && layout_storage != "managed") ||
      start_epoch > n_epochs || checkpoint_every < 0 ||
      (start_epoch > 0 && checkpoint_every == 0) ||
      (checkpoint_every > 0 && checkpoint_callback == R_NilValue) ||
      (checkpoint_every == 0 && checkpoint_callback != R_NilValue) ||
      !std::isfinite(static_cast<float>(learning_rate)) ||
      !(static_cast<float>(learning_rate) > 0) ||
      !std::isfinite(min_dist) ||
      min_dist < 0 || min_dist > 1 ||
      !std::isfinite(static_cast<float>(repulsion_strength)) ||
      !(static_cast<float>(repulsion_strength) > 0)) {
    Rcpp::stop("Invalid massive CUDA UMAP controls.");
  }
  if (wide_index_bytes != 0) {
    const bool uint64_file = std::filesystem::path(indices_path).extension()
      == ".u64";
    if (multi_device || layout_storage != "memory" ||
        wide_index_bytes != (uint64_file ? 8 : 4))
      Rcpp::stop("Wide CUDA UMAP needs one device, memory, and matching IDs.");
    const WideUmapCudaControls controls{n_epochs, negative_sample_rate, seed,
      chunk_rows, edge_capacity, start_epoch, checkpoint_every, dimensions,
      learning_rate, min_dist, repulsion_strength, memory_limit_bytes,
      device_memory_limit == 0 ? memory_limit_bytes : device_memory_limit,
      visits_done, checkpoint_callback};
    if (wide_index_bytes == 8)
      return massive_umap_cuda_wide_fit<std::uint64_t>(offsets_path,
        indices_path, weights_path, n_vertices, init_path, init_format,
        output, controls);
    return massive_umap_cuda_wide_fit<std::uint32_t>(offsets_path,
      indices_path, weights_path, n_vertices, init_path, init_format,
      output, controls);
  }
  int previous_device = -1;
  if (device_ids.size() == 1) {
    previous_device = massive_cuda_device_cpp();
    massive_cuda_select_cpp(device_ids[0]);
  }
  struct DeviceRestore {
    int previous;
    ~DeviceRestore() {
      if (previous >= 0)
        fastembedr_massive_cuda_select_device(previous);
    }
  } restore{previous_device};
  const auto csr_option = Rf_GetOption1(
    Rf_install("fastEmbedR.cuda_umap_csr_device_cache"));
  const bool want_csr_cache = Rf_isNull(csr_option) ? cache_graph :
    TYPEOF(csr_option) == LGLSXP && Rf_xlength(csr_option) == 1 &&
    LOGICAL(csr_option)[0] == TRUE;
  const bool direct_csr = !multi_device && want_csr_cache;
  const auto row_capacity = std::min(chunk_rows, edge_capacity);
  const auto counts_option = Rf_GetOption1(
    Rf_install("fastEmbedR.cuda_umap_csr_tile_counts"));
  const bool use_counts = direct_csr &&
    (Rf_isNull(counts_option) || (TYPEOF(counts_option) == LGLSXP &&
     Rf_xlength(counts_option) == 1 && LOGICAL(counts_option)[0] == TRUE));
  const auto graph_identity = [&]() {
    return std::array<std::string, 3>{graph_file_identity(offsets_path, true),
      graph_file_identity(indices_path, true),
      graph_file_identity(weights_path, true)};
  };
  // Only coordinated snapshots allow reordering. Prefer a complete
  // directed cache on every device when it fits.
  const bool pair_candidate = reciprocal && multi_device &&
    cache_graph && dimensions == 2 && n_epochs == 200 &&
    negative_sample_rate == 5 && edge_capacity >= 4 && start_epoch < n_epochs;
  const auto identity = use_counts || pair_candidate ? graph_identity() :
    std::array<std::string, 3>{};
  const auto initial_visits = whole_number(visits_done, "edge visits");
  CsrGraphSource graph(offsets_path, indices_path, weights_path,
                       n_vertices, "stream", false,
                       reciprocal ? memory_limit_bytes : 0);
  FileMatrixSource init(init_path, init_format, "stream",
                        n_vertices, dimensions);
  const auto staged_rows = std::min(chunk_rows, 8192);
  const double staging_bytes = static_cast<double>(staged_rows) * dimensions * 4;
  const auto ranks = std::max<R_xlen_t>(1, device_ids.size());
  // Each owner keeps one host batch, plus two pinned upload buffers.
  const double edge_bytes = (multi_device ?
    16. + 2. * kUmapCudaScheduleBytes : 16.) * edge_capacity * ranks;
  // Each COO reader loads the entire offset window before limiting the
  // batch by edge count. Bound the window even for very sparse graphs.
  const int coo_rows = std::min(chunk_rows, static_cast<int>(
    std::min<std::uint64_t>(graph.vertices(), 65536)));
  const double owner_workspace = reciprocal && multi_device ?
    (ranks - 1) * (graph.pair_workspace() -
      umap_pairs::directory_bytes(graph.vertices())) : 0;
  const double target_bytes = graph.stored_index_size() == 8 ? 16.0 : 8.0;
  const double csr_bytes = target_bytes * edge_capacity +
    12.0 * row_capacity + 8.0;
  // The scan below already visits every directed edge. Each source row
  // has distinct targets. End the launch after the 16-row group where
  // any target reaches 17 links, so at most 32 can update it together.
  // Hash collisions can split a batch early but cannot miss a hot target.
  constexpr std::uint64_t group = 16;
  const bool protect = direct_csr && row_capacity > 32 && graph.vertices() > 32;
  const auto slots = protect ? std::min<std::uint64_t>(
    graph.vertices(), umap_pairs::incidence_slots) : 0;
  const auto groups = protect ? (graph.vertices() + group - 1) / group : 0;
  // The initial validation scan always uses one reader. Extra directed
  // readers are needed only if ranks subsequently expand their own CSR.
  auto host_bytes = 128.0 * 1024 * 1024 + graph.pair_workspace() +
    staging_bytes + slots + groups +
    (direct_csr ? std::max(edge_bytes, csr_bytes) :
      edge_bytes + 8.0 * (coo_rows + 1) * ranks) +
    (layout_storage == "managed" ?
      static_cast<double>(graph.vertices()) * dimensions * 4 : 0);
  if (!std::isfinite(memory_limit_bytes) || host_bytes > memory_limit_bytes ||
      (!pair_candidate && owner_workspace > memory_limit_bytes - host_bytes)) {
    Rcpp::stop("Massive CUDA UMAP exceeds the RAM budget.");
  }
  if (direct_csr) graph.prepare_cuda_rows(row_capacity, edge_capacity);
  const auto owner_rows = multi_device ?
    (graph.vertices() + device_ids.size() - 1) /
      device_ids.size() :
    graph.vertices();
  // Count visits independently of the worker scans. Fuzzy graphs normally
  // reach weight one, so the validation pass also sizes the device caches.
  const bool owners = reciprocal && multi_device;
  std::vector<unsigned long long> eligible(owners ? ranks : 0);
  // A single cutoff selects complete bins without dropping ties.
  const bool plan = use_counts && reciprocal && dimensions == 2 &&
    protect && row_capacity % group == 0 && kUmapDueTileRows % row_capacity == 0 &&
    n_epochs - start_epoch > 1 && graph.pair_reader()->cuda_capacity() > 0 &&
    graph.pair_reader()->cuda_capacity() <= edge_capacity;
  std::array<std::uint64_t, 1025> frequency{};
  const double device_limit = device_memory_limit == 0 ?
    memory_limit_bytes : device_memory_limit;
  // Avoid another pass over graphs likely to fit in device memory.
  // The actual allocation below still determines the execution plan.
  const double occupied = 4. * graph.vertices() * dimensions + edge_bytes;
  const bool packed_scan = plan && umap_csr_cache_edges(graph.edges(),
    edge_capacity, occupied, device_limit, device_limit) < graph.edges();
  std::uint64_t nonempty = 0, last_source = graph.vertices();
  float max_weight = 0.0f;
  std::vector<unsigned char> stops(groups);
  std::vector<unsigned char> incidences(slots);
  std::uint64_t reset_at = 0, stops_count = 0;
  const auto protect_target = [&](std::uint64_t source, std::uint64_t target,
                                  unsigned char* seen, std::uint64_t& until,
                                  std::uint64_t& cuts) {
    if (source >= until) {
      std::fill_n(seen, slots, 0);
      until = (source / row_capacity + 1) * row_capacity;
    }
    const auto bucket = target & (umap_pairs::incidence_slots - 1);
    if (!stops[source / group] && ++seen[bucket] == 17) {
      stops[source / group] = 1;
      until = std::min(until, (source / group + 1) * group);
      ++cuts;
    }
  };
  auto scan = [&](float cutoff) {
    massive_umap_scan(graph, std::min(staged_rows, edge_capacity),
      edge_capacity, [&](std::uint64_t source, std::uint64_t target,
                         float weight, std::uint64_t) {
        if (protect)
          protect_target(source, target, incidences.data(), reset_at,
                         stops_count);
        if (plan && !packed_scan) {
          if (last_source != source) ++nonempty;
          last_source = source;
          ++frequency[static_cast<int>(weight * 1024)];
        }
        max_weight = std::max(max_weight, weight);
        if (owners && weight >= cutoff) ++eligible[source / owner_rows];
      });
  };
  if (packed_scan)
    max_weight = graph.pair_reader()->cuda_weights(frequency, nonempty);
  else scan(1.0f / n_epochs);
  const bool can_stream_pairs = pair_candidate && max_weight == 1.0f;
  if (!can_stream_pairs && owner_workspace > memory_limit_bytes - host_bytes)
    Rcpp::stop("Directed CUDA UMAP readers exceed the RAM budget.");
  if (owners && max_weight != 1.0f) {
    std::fill(eligible.begin(), eligible.end(), 0);
    scan(max_weight / n_epochs);
  }
  if (!(max_weight > 0.0f)) {
    Rcpp::stop("Massive CUDA UMAP graph has no positive edges.");
  }
  double delta_scale = NA_REAL;
  if (multi_device) {
    const double contributions = static_cast<double>(graph.edges()) *
      (1.0 + static_cast<double>(n_epochs) * negative_sample_rate);
    const double scale_limit =
      (std::ldexp(1.0, 62) / contributions - 0.5) /
      (4.0 * learning_rate);
    if (!std::isfinite(scale_limit) || scale_limit < 256.0) {
      Rcpp::stop("Coordinated CUDA UMAP fixed-point delta exceeds "
        "the precision or overflow budget.");
    }
    delta_scale = std::exp2(std::floor(std::log2(
      std::min(scale_limit, std::ldexp(1.0, 24)))));
  }
  const auto curve = fastembedr_umap_curve(min_dist);
  void* raw = nullptr;
  auto destroy = &fastembedr_massive_umap_cuda_destroy;
#ifdef FASTEMBEDR_HAS_NCCL
  if (multi_device) {
    raw = fastembedr_massive_umap_multigpu_create(
      static_cast<int>(graph.vertices()), dimensions,
      edge_capacity, n_epochs, negative_sample_rate,
      static_cast<float>(learning_rate),
      static_cast<float>(curve.first), static_cast<float>(curve.second),
      static_cast<float>(repulsion_strength), max_weight,
      static_cast<unsigned int>(seed), INTEGER(device_ids),
      device_ids.size(), delta_scale, nullptr, device_limit);
    destroy = &fastembedr_massive_umap_multigpu_destroy;
  } else
#endif
    raw = fastembedr_massive_umap_cuda_create(
      static_cast<int>(graph.vertices()), dimensions, edge_capacity,
      n_epochs, negative_sample_rate,
      static_cast<float>(learning_rate),
      static_cast<float>(curve.first), static_cast<float>(curve.second),
      static_cast<float>(repulsion_strength), max_weight,
      static_cast<unsigned int>(seed),
      layout_storage == "managed" ? 1 : 0);
  if (raw == nullptr) massive_umap_cuda_check(1);
  std::unique_ptr<void, decltype(destroy)> context(raw, destroy);
  // Reserve scratch before filling the device cache. Retain the small
  // eligibility table, otherwise the optimizer must recount on the CPU.
  std::size_t decode_bytes = 0;
  constexpr double metadata = 4. * 1024 * 1024;
  constexpr double end_bytes = 32768. * sizeof(int);
  if (reciprocal && use_counts && n_epochs - start_epoch > 1 &&
      host_bytes + metadata + end_bytes <= memory_limit_bytes &&
      graph.pair_reader()->cuda_capacity()) {
    massive_umap_cuda_check(fastembedr_umap_pairs_begin(context.get(),
      graph.pair_reader()->cuda_capacity(), graph.edges(), device_limit,
      umap_pairs::Reader::cache_room(memory_limit_bytes - host_bytes,
        memory_limit_bytes), &decode_bytes));
  }
  std::size_t pinned = 0, transfer = 0;
  const bool replay_rows = want_csr_cache && !multi_device &&
    n_epochs - start_epoch > 1 && host_bytes + metadata < memory_limit_bytes;
  if (decode_bytes || replay_rows) {
    if (decode_bytes) host_bytes += end_bytes;
    const auto spare = memory_limit_bytes - host_bytes - metadata;
    const auto device_room = device_limit - decode_bytes -
      4. * graph.vertices() * dimensions - 16. * edge_capacity;
    massive_umap_cuda_check(fastembedr_umap_pairs_pipeline(context.get(),
      umap_pairs::Reader::cache_room(spare, memory_limit_bytes),
      device_room, &pinned, &transfer));
    host_bytes += pinned;
    decode_bytes += transfer;
  }
  std::uint64_t csr_prefix = 0;
  const int cache = ((cache_graph || want_csr_cache) && !multi_device &&
      n_epochs - start_epoch > 1) ?
    fastembedr_massive_umap_cuda_cache_begin(context.get(), graph.edges(),
      device_limit - decode_bytes, want_csr_cache ? &csr_prefix : nullptr) : 0;
  if (cache == 0) csr_prefix = 0;
  if (cache < 0) massive_umap_cuda_check(1);
  const auto allocated_csr = csr_prefix;
  // Keep the complete directed path when all edges already fit. A cache
  // holding most pairs can also replay both directions without host scans.
  std::uint64_t hot_count = 0, hot_expected = 0;
  float threshold = 0.f;
  if (plan && pinned && decode_bytes && nonempty == graph.vertices() &&
      csr_prefix > graph.vertices() && csr_prefix * 3 < graph.edges()) {
    for (int bin = 1024; bin > 0; --bin) {
      if (frequency[bin] > csr_prefix - graph.vertices() - hot_expected)
        break;
      if (frequency[bin]) threshold = float(bin) / 1024.f;
      hot_expected += frequency[bin];
    }
  }
  const bool scheduled = threshold > 0 && graph.pair_reader()->admit_schedule(
    memory_limit_bytes - host_bytes - metadata, memory_limit_bytes,
    cpu_workers, threshold, max_weight, n_epochs, negative_sample_rate);
  if (scheduled) csr_prefix = 0;
  else if (packed_scan) scan(max_weight / n_epochs);
  if (!scheduled && decode_bytes && pinned &&
      csr_prefix > static_cast<unsigned>(edge_capacity))
    csr_prefix -= graph.pair_reader()->pin_triangle(context.get(),
      csr_prefix, edge_capacity);
  double pair_cache = decode_bytes ? graph.pair_reader()->retain_cuda(
    memory_limit_bytes - host_bytes - metadata, memory_limit_bytes,
    indices_path, cpu_workers, pinned != 0) :
    multi_device ? 0 : graph.retain_pairs(
    cache && !csr_prefix ? graph.edges() : csr_prefix,
    memory_limit_bytes - host_bytes, cpu_workers, memory_limit_bytes);
  host_bytes += pair_cache;
  if (decode_bytes)
    Rcpp::Rcout << "  CUDA UMAP device pair decoder, " << decode_bytes
                << " workspace bytes, " << graph.pair_reader()->gather_workers()
                << " host gather workers, " << (pinned ? 2 : 0)
                << " pinned slots" << std::endl;
  else if (!multi_device)
    graph.report_pair_plan(cpu_workers, memory_limit_bytes);
  double owner_device_bytes = 0;
  {
    std::vector<float> init_buffer(
      static_cast<std::size_t>(staged_rows) * dimensions);
    for (std::uint64_t first = 0; first < graph.vertices();) {
      const auto count = static_cast<int>(std::min<std::uint64_t>(
        staged_rows, graph.vertices() - first));
      init.read_rows(first, count, init_buffer.data());
      for (int i = 0; i < count * dimensions; ++i) {
        if (!std::isfinite(init_buffer[i])) {
          Rcpp::stop("Massive CUDA UMAP initialization is non-finite.");
        }
      }
      int upload_status = 1;
#ifdef FASTEMBEDR_HAS_NCCL
      if (multi_device) upload_status =
        fastembedr_massive_umap_multigpu_upload(context.get(),
          static_cast<int>(first), count, init_buffer.data());
      else
#endif
        upload_status = fastembedr_massive_umap_cuda_upload(
          context.get(), static_cast<int>(first), count,
          init_buffer.data());
      massive_umap_cuda_check(upload_status);
      first += count;
    }
  }
  const auto coo_capacity = !multi_device && !direct_csr ? edge_capacity : 0;
  std::vector<int> heads(coo_capacity), tails(coo_capacity);
  std::vector<float> weights(coo_capacity), periods(coo_capacity);
  std::vector<int> row_ends(direct_csr ? row_capacity : 0);
  const float min_weight = max_weight / n_epochs;
  // Retain eligibility counts with original spans after structural validation.
  // The optimizer still receives the complete, unmodified CSR tiles.
  struct TileCount {
    std::uint64_t start;
    int first_row;
    int rows;
    int length;
    int eligible;
  };
  constexpr std::size_t count_limit = 4 * 1024 * 1024 / sizeof(TileCount);
  const bool reuse_counts = !scheduled && use_counts && direct_csr &&
    csr_prefix < graph.edges();
  const auto count_capacity = reuse_counts ? static_cast<std::size_t>(
    std::min({static_cast<double>(count_limit),
      (memory_limit_bytes - host_bytes) / sizeof(TileCount),
      static_cast<double>(graph.vertices()) + graph.edges() / edge_capacity})) : 0;
  std::vector<TileCount> tile_counts;
  tile_counts.reserve(count_capacity);
  // Retain exactly the same high-incidence cuts on every replay.
  const auto protected_rows = [&](std::uint64_t row) {
    auto limit = std::min<std::uint64_t>(row_capacity,
                                         graph.vertices() - row);
    if (protect) {
      limit = std::min<std::uint64_t>(limit, row_capacity - row % row_capacity);
      for (auto pos = row / group; (pos + 1) * group < row + limit; ++pos)
        if (stops[pos]) return (pos + 1) * group - row;
    }
    return limit;
  };
  const auto verify_identity = [&]() {
    if ((scheduled || count_capacity || pair_candidate) &&
        graph_identity() != identity) {
      Rcpp::stop("CUDA UMAP CSR source changed during optimization.");
    }
  };
  verify_identity();
  double edge_visits = static_cast<double>(initial_visits);
  double uploaded_edges = 0;
  std::uint64_t csr_cached_used = 0;
  double uploaded_bytes = 0;
  Rcpp::NumericVector per_device_visits(device_ids.size());
  Rcpp::NumericVector per_device_rows(device_ids.size());
  double finalization_block_seconds = 0;
  double graph_visit_seconds = 0;
  double cached_edge_visits = 0;
  double device_step_seconds = 0;
  double owner_wall_seconds = 0;
  bool pair_stream = false;
#ifdef FASTEMBEDR_HAS_NCCL
  std::vector<std::unique_ptr<CsrGraphSource>> rank_graphs;
  // A full row block consumes coo_rows rows. Two adjacent blocks
  // separated by the edge cap contain more than edge_capacity edges.
  // Oversized individual rows add at most one batch per full edge cap.
  // Account for one final partial block per owner.
  std::vector<std::size_t> batch_bounds(eligible.size());
  double batch_bytes = 0;
  for (std::size_t r = 0; r < eligible.size(); ++r) {
    const auto bound = 3 + owner_rows / coo_rows +
      3 * (graph.edges() / edge_capacity);
    batch_bounds[r] = std::min<std::uint64_t>(eligible[r], bound);
    batch_bytes += sizeof(int) * batch_bounds[r];
  }
  const int replay = owners && cache_graph && !start_epoch &&
    batch_bytes + owner_workspace <= memory_limit_bytes - host_bytes ?
    fastembedr_massive_umap_multigpu_cache_begin(context.get(),
      eligible.data(), batch_bounds.data()) : 0;
  if (replay < 0) massive_umap_cuda_check(1);
  if (replay) host_bytes += batch_bytes;
  std::unique_ptr<PositionedGraphFile> pair_file;
  std::unique_ptr<umap_due::Table> dates;
  std::unique_ptr<umap_pairs::build_detail::Staging> stage;
  std::vector<UmapPairOwner> readers;
  double pair_uploads = 0, block_uploads = 0, regroup_seconds = 0;
  double workspace = 0, spill_bytes = 0;
  const auto active = std::accumulate(eligible.begin(), eligible.end(), 0ULL);
  NumericVector device_pairs(eligible.size()), retained(eligible.size());
  NumericVector host_pairs(eligible.size()), owner_upload(eligible.size());
  NumericVector owner_cache(eligible.size());
  pair_stream = can_stream_pairs && !replay;
  if (pair_stream) {
    if (double(initial_visits) != double(active) * start_epoch)
      Rcpp::stop("CUDA UMAP checkpoint edge count differs from the graph.");
    pair_file = std::make_unique<PositionedGraphFile>(
      indices_path, 4 * graph.edges());
    std::vector<unsigned long long> request(ranks), capacity(ranks);
    readers.reserve(ranks);
    for (int r = 0; r < ranks; ++r) {
      readers.emplace_back(graph.pair_reader()->pair_offsets(),
        graph.vertices(), r, ranks, edge_capacity);
      request[r] = readers.back().requested_words();
    }
    if (n_epochs > start_epoch + 1 &&
        fastembedr_massive_umap_multigpu_pair_cache(context.get(),
          request.data(), capacity.data()) < 0) massive_umap_cuda_check(1);
    std::vector<std::uint64_t> tails(ranks);
    std::uint64_t remaining = 0;
    for (int r = 0; r < ranks; ++r) {
      owner_cache[r] = double(capacity[r]);
      owner_device_bytes += owner_cache[r];
      tails[r] = readers[r].plan(capacity[r]);
      remaining += tails[r];
    }
    const auto room = umap_pairs::Reader::cache_room(
      memory_limit_bytes - host_bytes, memory_limit_bytes);
    const double needed = umap_due::Table::workspace_bytes() +
      ranks * double(UmapPairSchedule::workspace());
    if (remaining && n_epochs - start_epoch > 2 && room >= needed &&
        std::fegetround() == FE_TONEAREST) {
      const double spill = std::max(0., 8. * remaining - (room - needed));
      std::error_code ec;
      const auto dir = std::filesystem::absolute(output).parent_path();
      const auto space = std::filesystem::space(dir, ec);
      const auto copies = checkpoint_every ? 2 : 1;
      const double outputs = 4. * dimensions * graph.vertices() * copies;
      if (!ec && spill + outputs + 8192. * (1 + ranks) <= .8 * space.available)
        workspace = needed;
    }
    const auto words = std::uint64_t((room - workspace) / 8);
    if (workspace) {
      const auto started = std::chrono::steady_clock::now();
      dates = std::make_unique<umap_due::Table>();
      // Do not reuse or remove an older scratch path, even a broken link.
      for (unsigned i = 0; i < 128 && !stage; ++i) {
        const auto prefix = output + ".schedule." + std::to_string(i);
        const auto status = std::filesystem::symlink_status(
          prefix + ".pairwork");
        if (status.type() == std::filesystem::file_type::not_found)
          stage = std::make_unique<umap_pairs::build_detail::Staging>(prefix);
      }
      if (!stage) Rcpp::stop("No free UMAP schedule scratch path.");
      // No R objects in worker threads. Each rank has a distinct cache,
      // stream and spill file. Join all workers before starting any epoch.
      umap_prepare_pair_team(readers, *pair_file, *dates, *stage, words,
        context.get(), start_epoch);
      verify_identity();
      regroup_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    } else umap_share_pair_cache(tails, words);
    for (int r = 0; r < ranks; ++r) {
      if (dates) {
        const auto& feeder = readers[r].schedule();
        device_pairs[r] = double(feeder.device_pairs());
        host_pairs[r] = double(feeder.host_pairs());
        spill_bytes += double(feeder.disk_bytes());
      } else {
        readers[r].reserve(tails[r]);
        device_pairs[r] = double(readers[r].device_pairs());
        host_pairs[r] = double(tails[r]);
      }
      pair_cache += 8. * host_pairs[r];
    }
    host_bytes += workspace + pair_cache;
  } else if (multi_device) {
    host_bytes += owner_workspace;
    const auto spare = memory_limit_bytes - host_bytes;
    const double room = std::max(0., spare - std::max(256. * (1 << 20),
                                                       spare * 0.1));
    const bool packed = owners && !replay && 4. * graph.edges() <= room &&
      8. * graph.edges() > room;
    if (packed) pair_cache = graph.retain_pairs(0, spare);
    for (int rank = 0; rank < device_ids.size(); ++rank) {
      if (rank) rank_graphs.emplace_back(std::make_unique<CsrGraphSource>(
        offsets_path, indices_path, weights_path, n_vertices, "stream",
        false, owners ? memory_limit_bytes : 0, &graph));
      if (!owners) continue;
      if (replay)
        owner_device_bytes += kUmapCudaScheduleBytes * eligible[rank];
      if (packed || replay) continue;
      auto& reader = rank ? *rank_graphs.back() : graph;
      const auto first = rank * owner_rows;
      pair_cache += reader.retain_rows(first,
        std::min(graph.vertices(), first + owner_rows), room / ranks);
    }
    host_bytes += pair_cache;
  }
#endif
  int next_percent = (start_epoch * 100 / n_epochs / 10 + 1) * 10;
  // A resumed fit must rebuild the cache before its first active
  // update. Keep staging separate from sampling and checkpointing.
  bool preparing = scheduled;
  for (int epoch = start_epoch; epoch < n_epochs;) {
#ifdef FASTEMBEDR_HAS_NCCL
    if (multi_device) massive_umap_cuda_check(
      fastembedr_massive_umap_multigpu_start_epoch(context.get()));
    if (multi_device) {
      const auto owner_started = std::chrono::steady_clock::now();
      if (pair_stream) verify_identity();
      std::vector<std::future<UmapRankProgress>> pending;
      for (int rank = 0; rank < device_ids.size(); ++rank) {
        pending.emplace_back(std::async(std::launch::async,
          [&, rank]() {
            if (pair_stream)
              return readers[rank].epoch(*pair_file, context.get(), rank,
                epoch, epoch == start_epoch, min_weight,
                std::min(owner_rows, graph.vertices() - rank * owner_rows));
            if (replay && epoch) {
              const auto began = std::chrono::steady_clock::now();
              if (fastembedr_massive_umap_multigpu_cache_replay(
                    context.get(), rank, epoch))
                throw std::runtime_error(
                  fastembedr_cuda_embedding_last_error());
              UmapRankProgress progress;
              progress.visits = eligible[rank];
              progress.rows = std::min(owner_rows,
                graph.vertices() - rank * owner_rows);
              progress.step_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - began).count();
              return progress;
            }
            auto& source = rank ? *rank_graphs[rank - 1] : graph;
            return massive_umap_rank_epoch(source,
              context.get(), rank, owner_rows, coo_rows,
              edge_capacity, min_weight, max_weight, epoch);
          }));
      }
      double graph_peak = 0;
      double step_peak = 0;
      for (int rank = 0; rank < device_ids.size(); ++rank) {
        const auto progress = pending[rank].get();
        // Contiguous physical pairs and contiguous layout rows have
        // different owners. Audit their common directed total below.
        if (pair_stream && epoch == start_epoch)
          eligible[rank] = static_cast<unsigned long long>(progress.visits);
        if (owners && progress.visits != eligible[rank])
          Rcpp::stop("CUDA UMAP owner visited an unexpected edge count.");
        if (pair_stream) {
          retained[rank] = double(progress.retained);
          owner_upload[rank] += progress.upload;
          uploaded_edges += dates ? 2. * progress.pairs :
            progress.visits - (epoch == start_epoch ? 0 : retained[rank]);
          uploaded_bytes += progress.upload;
          pair_uploads += progress.pairs;
          block_uploads += progress.blocks;
        } else if (owners && (!replay || epoch == 0)) {
          uploaded_edges += progress.visits;
          uploaded_bytes += kUmapCudaScheduleBytes * progress.visits;
        }
        graph_peak = std::max(graph_peak,
          progress.graph_seconds);
        step_peak = std::max(step_peak,
          progress.step_seconds);
        edge_visits += progress.visits;
        per_device_visits[rank] += progress.visits;
        per_device_rows[rank] += progress.rows;
      }
      if (pair_stream && epoch == start_epoch &&
          (std::accumulate(eligible.begin(), eligible.end(), 0ULL) != active ||
           (!dates && 2 * pair_uploads != graph.edges())))
        Rcpp::stop("CUDA UMAP pair counts differ from the directed graph.");
      graph_visit_seconds += graph_peak;
      device_step_seconds += step_peak;
      owner_wall_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - owner_started).count();
      Rcpp::checkUserInterrupt();
    } else
#endif
    if (preparing) {
      verify_identity();
      auto& reader = *graph.pair_reader();
      const auto began = std::chrono::steady_clock::now();
      int* unused = nullptr;
      std::uint64_t* slot = nullptr;
      massive_umap_cuda_check(fastembedr_umap_pairs_acquire(
        context.get(), 0, &unused, &slot));
      for (std::uint64_t row = 0; row < graph.vertices();
           row += kUmapDueTileRows) {
        const auto rows = std::min<std::uint64_t>(
          kUmapDueTileRows, graph.vertices() - row);
        cached_edge_visits += reader.stage_hot(row / kUmapDueTileRows,
          row_capacity, packed_scan, protect_target, stops_count, hot_count,
          slot);
        massive_umap_cuda_check(fastembedr_umap_hot_store(context.get(),
          static_cast<int>(row), static_cast<int>(rows), slot, threshold,
          &hot_count));
        Rcpp::checkUserInterrupt();
      }
      graph_visit_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - began).count();
      if (hot_count != hot_expected)
        Rcpp::stop("CUDA UMAP scheduled cache count changed.");
      uploaded_bytes += 8. * (graph.vertices() + hot_count);
      uploaded_edges += hot_count;
      if (!epoch) edge_visits += cached_edge_visits;
      verify_identity();
    } else if (scheduled) {
      verify_identity();
      auto& reader = *graph.pair_reader();
      for (std::uint64_t row = 0; row < graph.vertices();) {
        const auto tile = static_cast<int>(row / kUmapDueTileRows);
        const int slot = tile % 2;
        if (!(row % kUmapDueTileRows)) {
          const auto began = std::chrono::steady_clock::now();
          int* ends = nullptr;
          std::uint64_t* words = nullptr;
          massive_umap_cuda_check(fastembedr_umap_due_buffer(
            context.get(), slot, &ends, &words));
          const auto due = reader.due_tile(tile, epoch, ends, words);
          massive_umap_cuda_check(fastembedr_umap_due_upload(
            context.get(), slot, tile, static_cast<int>(due)));
          uploaded_edges += due;
          graph_visit_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - began).count();
          Rcpp::checkUserInterrupt();
        }
        const auto rows = protected_rows(row);
        const auto began = std::chrono::steady_clock::now();
        massive_umap_cuda_check(fastembedr_umap_due_step(context.get(),
          slot, static_cast<int>(row), static_cast<int>(rows), epoch,
          min_weight));
        device_step_seconds += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - began).count();
        row += rows;
      }
      edge_visits += cached_edge_visits;
      verify_identity();
    } else if (cache && !csr_prefix && epoch > start_epoch) {
      const auto began = std::chrono::steady_clock::now();
      massive_umap_cuda_check(
        fastembedr_massive_umap_cuda_cache_replay(context.get(), epoch));
      device_step_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - began).count();
      edge_visits += cached_edge_visits;
    } else if (!row_ends.empty()) {
      verify_identity();
      std::size_t tile_index = 0;
      for (std::uint64_t first = 1; first <= graph.vertices();) {
        const auto visit_started = std::chrono::steady_clock::now();
        const unsigned char* offsets = nullptr;
        const auto limit = protected_rows(first - 1);
        const auto rows = graph.bounded_rows(first, limit,
                                             edge_capacity, true, &offsets);
        const auto before_steps = device_step_seconds;
        // A high-degree row can span batches and exhaust the count cache
        // midway through the row. Keep full validation for spanning rows.
        const bool saved_count = epoch > start_epoch &&
          tile_index < tile_counts.size() &&
          (rows > 1 || read_u64(offsets + 8) - read_u64(offsets) <=
            static_cast<std::uint64_t>(edge_capacity));
        const auto consume = [&](const void* ids, const void* values,
                                  int edges, int eligible, std::uint64_t block) {
            if (count_capacity) {
              if (epoch == start_epoch && tile_counts.size() < count_capacity) {
                tile_counts.push_back({block, static_cast<int>(first),
                  static_cast<int>(rows), edges, eligible});
              } else if (tile_index < tile_counts.size()) {
                const auto& saved = tile_counts[tile_index];
                if (saved.start != block || saved.length != edges ||
                    saved.first_row != static_cast<int>(first) ||
                    saved.rows != static_cast<int>(rows))
                  Rcpp::stop("CUDA UMAP CSR tile changed during optimization.");
                if (saved_count && (ids || (decode_bytes &&
                    !umap_csr_cache_contains(csr_prefix, block, edges))))
                  eligible = saved.eligible;
              }
              ++tile_index;
            }
            const bool keep = umap_csr_cache_contains(csr_prefix, block, edges);
            if (count_capacity && epoch == 0 && !keep) {
              edge_visits += eligible;
              return;
            }
            if (eligible == 0 && !keep) return;
            const bool prepare = decode_bytes && !keep && !ids;
            if (prepare)
              graph.pair_reader()->cuda_batch(context.get(), block, edges);
            const auto start = std::chrono::steady_clock::now();
            massive_umap_cuda_check(fastembedr_massive_umap_cuda_step_csr(
              context.get(), static_cast<int>(first - 1),
              static_cast<int>(rows), row_ends.data(), ids, values,
              edges, epoch, min_weight, block, prepare));
            device_step_seconds += std::chrono::duration<double>(
              std::chrono::steady_clock::now() - start).count();
            edge_visits += eligible;
            uploaded_bytes += 4.0 * rows;
            if (ids) {
              uploaded_edges += edges;
              uploaded_bytes += 8.0 * edges;
              if (keep) {
                cached_edge_visits += eligible;
                csr_cached_used += edges;
              }
            }
          };
        const auto cached = epoch > start_epoch ? csr_prefix : 0;
        if (saved_count) {
          graph.visit_cuda_rows<false, false>(first, rows, edge_capacity,
            row_ends.data(), min_weight, consume, cached, decode_bytes != 0,
            offsets);
        } else {
          graph.visit_cuda_rows<true>(first, rows, edge_capacity,
            row_ends.data(), min_weight, consume, cached, false, offsets);
        }
        graph_visit_seconds += std::max(0.0,
          std::chrono::duration<double>(
            std::chrono::steady_clock::now() - visit_started).count() -
          (device_step_seconds - before_steps));
        first += rows;
        Rcpp::checkUserInterrupt();
      }
      if (csr_prefix && epoch > start_epoch)
        edge_visits += cached_edge_visits;
      verify_identity();
    } else {
      const double before_visits = edge_visits;
      for (std::uint64_t first = 1; first <= graph.vertices();) {
        const auto rows = graph.bounded_rows(first, coo_rows,
                                             edge_capacity, true);
        int active = 0;
        auto flush = [&]() {
          if (active == 0) return;
          const auto started = std::chrono::steady_clock::now();
          massive_umap_cuda_check(fastembedr_massive_umap_cuda_step(
            context.get(), heads.data(), tails.data(), weights.data(),
            periods.data(), active, epoch));
          device_step_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
          edge_visits += active;
          active = 0;
        };
        const auto visit_started = std::chrono::steady_clock::now();
        const auto before_steps = device_step_seconds;
        graph.visit(first, rows,
          [&](std::uint64_t source, std::uint32_t target,
              float weight, std::uint64_t) {
            if (weight < min_weight) return;
            heads[active] = static_cast<int>(source - 1);
            tails[active] = static_cast<int>(target - 1);
            weights[active] = weight;
            periods[active] = max_weight /
              std::max(weight, 1.0e-6f);
            if (++active == edge_capacity) flush();
          });
        graph_visit_seconds += std::max(0.0,
          std::chrono::duration<double>(
            std::chrono::steady_clock::now() - visit_started).count() -
          (device_step_seconds - before_steps));
        flush();
        first += rows;
        Rcpp::checkUserInterrupt();
      }
      if (cache) cached_edge_visits = edge_visits - before_visits;
    }
    if (preparing) {
      graph.pair_reader()->index_due(start_epoch);
      preparing = false;
      if (start_epoch) continue;
    }
    const auto finalizing = std::chrono::steady_clock::now();
    int epoch_status = 1;
#ifdef FASTEMBEDR_HAS_NCCL
    if (multi_device)
      epoch_status = fastembedr_massive_umap_multigpu_finish_epoch(
        context.get());
    else
#endif
      epoch_status = fastembedr_massive_umap_cuda_finish_epoch(
        context.get());
    finalization_block_seconds += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - finalizing).count();
    massive_umap_cuda_check(epoch_status);
#ifdef FASTEMBEDR_HAS_NCCL
    if (dates && epoch + 1 == n_epochs) {
      for (const auto& reader : readers)
        if (!reader.schedule().verified())
          Rcpp::stop("CUDA UMAP sampling counts differ from the schedule.");
    }
#endif
    if (epoch == start_epoch && reciprocal)
      Rcpp::Rcout << "  CUDA UMAP completed epoch " << epoch + 1
                  << " of " << n_epochs << std::endl;
    report_graph_progress("CUDA UMAP epochs", epoch + 1,
                          n_epochs, next_percent);
    if (checkpoint_every > 0 &&
        ((epoch + 1) % checkpoint_every == 0 ||
         epoch + 1 == n_epochs)) {
      const auto snapshot = output + ".epoch_" +
        std::to_string(epoch + 1) + ".f32";
      massive_umap_cuda_write(context.get(), snapshot,
                              graph.vertices(), chunk_rows,
                              dimensions, multi_device, verify_identity);
      Rcpp::Function callback(checkpoint_callback);
      callback(epoch + 1, snapshot, 0.0, 0.0, edge_visits);
    }
    ++epoch;
  }
  massive_umap_cuda_write(context.get(), output, graph.vertices(),
                          chunk_rows, dimensions, multi_device, verify_identity);
  double synchronization_seconds = 0;
  NumericMatrix device_phases(4, multi_device ? device_ids.size() : 0);
#ifdef FASTEMBEDR_HAS_NCCL
  if (multi_device) fastembedr_massive_umap_multigpu_timings(
    context.get(), device_phases.begin());
  if (multi_device) synchronization_seconds =
    fastembedr_massive_umap_multigpu_collective_seconds(
      context.get());
#endif
  List stream_resources;
  if (!row_ends.empty() || owners) stream_resources = List::create(
    Rcpp::Named("reciprocal_graph") = reciprocal,
    Rcpp::Named("owner_active_edges") =
      Rcpp::NumericVector(eligible.begin(), eligible.end()),
    Rcpp::Named("host_graph_cache_bytes") =
      pair_cache - graph.pair_decode_workspace(),
    Rcpp::Named("uploaded_graph_edges_this_call") = uploaded_edges,
    Rcpp::Named("graph_upload_payload_bytes") = uploaded_bytes,
    Rcpp::Named("cached_csr_edges") = static_cast<double>(csr_cached_used),
    Rcpp::Named("eligibility_metadata_bytes") =
      static_cast<double>(tile_counts.capacity()) * sizeof(TileCount));
#ifdef FASTEMBEDR_HAS_NCCL
  if (pair_stream) {
    stream_resources["shared_reader_savings_bytes"] = owner_workspace;
    stream_resources["scheduled_pair_updates"] = bool(dates);
    if (dates) {
      double positives = 0, negatives = 0;
      for (const auto& reader : readers) {
        positives += double(reader.schedule().positives());
        negatives += double(reader.schedule().negatives());
      }
      stream_resources["positive_updates_this_call"] = positives;
      stream_resources["negative_draws_this_call"] = negatives;
      stream_resources["schedule_setup_seconds"] = regroup_seconds;
      stream_resources["schedule_scratch_bytes"] = spill_bytes;
      stream_resources["schedule_workspace_budget"] = workspace;
    }
    stream_resources["per_device_graph_cache_bytes"] = owner_cache;
    stream_resources["per_device_graph_upload_bytes"] = owner_upload;
    stream_resources["pair_records_uploaded"] = pair_uploads;
    stream_resources["pair_blocks_uploaded"] = block_uploads;
    stream_resources["active_directed_edges"] = double(active);
    stream_resources["owner_cached_edges"] = retained;
    stream_resources["device_cached_pairs"] = device_pairs;
    stream_resources["host_cached_pairs"] = host_pairs;
  }
#endif
  if (direct_csr) {
    stream_resources["incoming_cuts"] = static_cast<double>(stops_count);
    stream_resources["row_page_bytes"] = static_cast<double>(pinned - transfer);
  }
  if (!multi_device && reciprocal) graph.pair_stats(stream_resources);
  if (decode_bytes) {
    const auto& pairs = *graph.pair_reader();
    if (scheduled) {
      stream_resources["packed_weight_scan"] = packed_scan;
      stream_resources["device_frequent_edges"] = double(hot_count);
      stream_resources["frequent_weight_threshold"] = threshold;
      stream_resources["scheduled_cold_edges"] =
        double(pairs.scheduled_words());
      stream_resources["scheduled_record_bytes"] = pairs.due_bytes();
      stream_resources["indexed_pairs"] = double(pairs.indexed_pairs());
      stream_resources["filtered_cells"] = double(pairs.filtered_cells());
      stream_resources["scheduled_cold_records"] =
        double(pairs.scheduled_records());
      stream_resources["scheduled_tiles_processed"] =
        double(pairs.scheduled_tiles());
      stream_resources["scheduled_tile_uploads"] =
        double(pairs.scheduled_uploads());
    }
    stream_resources["device_cached_pairs"] =
      static_cast<double>(pairs.device_pairs());
    stream_resources["pair_gather_workers"] = pairs.gather_workers();
    stream_resources["pair_pinned_slots"] = pinned ? 2 : 0;
    stream_resources["pair_pinned_bytes"] = static_cast<double>(pinned);
    stream_resources["pair_transfer_bytes"] = static_cast<double>(transfer);
    stream_resources["device_decode_workspace_bytes"] =
      static_cast<double>(decode_bytes);
    stream_resources["device_decoded_edges"] =
      static_cast<double>(pairs.cuda_edges());
    stream_resources["pair_upload_bytes"] =
      static_cast<double>(pairs.cuda_bytes());
    stream_resources["graph_upload_payload_bytes"] =
      uploaded_bytes + pairs.cuda_bytes();
  }
  return List::create(
    Rcpp::Named("backend_used") = multi_device ?
      "native_cuda_umap_coordinated_nccl" :
      cache ? "native_cuda_umap_cached" : "native_cuda_umap_stream",
    Rcpp::Named("optimizer_row_bits") = 32,
    Rcpp::Named("endpoint_index_bits") = 32,
    Rcpp::Named("device_graph_cache_bytes") =
      allocated_csr ? 8.0 * allocated_csr :
        cache ? 16.0 * graph.edges() : owner_device_bytes,
    Rcpp::Named("stream_resources") = stream_resources,
    Rcpp::Named("graph_feeder") = pair_stream ? "concurrent_reciprocal_pairs" :
      allocated_csr ? "cached_csr_device" :
      (cache ? "cached_device" : multi_device ? "concurrent_owner" :
        direct_csr ? "csr_rows" : "serial"),
    Rcpp::Named("devices") = device_ids,
    Rcpp::Named("n_vertices") = static_cast<double>(graph.vertices()),
    Rcpp::Named("n_edges") = static_cast<double>(graph.edges()),
    Rcpp::Named("edge_visits") = edge_visits,
    Rcpp::Named("max_weight") = static_cast<double>(max_weight),
    Rcpp::Named("per_device_edge_visits") = per_device_visits,
    Rcpp::Named("per_device_row_visits") = per_device_rows,
    Rcpp::Named("delta_scale") = delta_scale,
    Rcpp::Named("host_workspace_bytes_estimate") = host_bytes +
      static_cast<double>(tile_counts.capacity()) * sizeof(TileCount),
    Rcpp::Named("graph_visit_seconds") = graph_visit_seconds,
    Rcpp::Named("device_step_seconds") = device_step_seconds,
    Rcpp::Named("owner_wall_seconds") = owner_wall_seconds,
    Rcpp::Named("device_phase_seconds") = device_phases,
    Rcpp::Named("synchronization_seconds") =
      synchronization_seconds,
    Rcpp::Named("finalization_block_seconds") =
      finalization_block_seconds,
    Rcpp::Named("positive_updates") = NA_REAL,
    Rcpp::Named("negative_updates") = NA_REAL);
#endif
}

#ifdef FASTEMBEDR_HAS_CUDA
namespace {

void massive_tsne_cuda_check(int status) {
  if (status != 0) Rcpp::stop(std::string(
    "Massive CUDA t-SNE failed: ") +
    fastembedr_cuda_embedding_last_error());
}

int massive_tsne_cuda_upload(void* context, bool multi, int field,
                             int first, int rows, const float* values) {
#ifdef FASTEMBEDR_HAS_NCCL
  if (multi) return fastembedr_massive_tsne_multigpu_upload(
    context, field, first, rows, values);
#endif
  return fastembedr_massive_tsne_cuda_upload(
    context, field, first, rows, values);
}

int massive_tsne_cuda_download(void* context, bool multi, int field,
                               int first, int rows, float* values) {
#ifdef FASTEMBEDR_HAS_NCCL
  if (multi) return fastembedr_massive_tsne_multigpu_download(
    context, field, first, rows, values);
#endif
  return fastembedr_massive_tsne_cuda_download(
    context, field, first, rows, values);
}

template <typename Download, typename Append>
void massive_tsne_write_rows(Download download, Append append,
                             std::uint64_t n, int dims, int fields) {
  constexpr int block_rows = 8192;
  std::vector<float> buffer(block_rows * dims);
  for (int field = 0; field < fields; ++field) {
    for (std::uint64_t first = 0; first < n;) {
      const auto rows = static_cast<int>(
        std::min<std::uint64_t>(block_rows, n - first));
      download(field, first, rows, buffer.data());
      for (int i = 0; i < rows * dims; ++i) {
        if (!std::isfinite(buffer[i]) ||
            (field == 2 && buffer[i] <= 0.0f)) {
          Rcpp::stop("Massive CUDA t-SNE state is non-finite.");
        }
      }
      append(buffer.data(), static_cast<std::uint64_t>(rows) * dims);
      first += rows;
    }
  }
}

template <typename Download>
void massive_tsne_write_state(Download download, const std::string& path,
                              std::uint64_t n, int dims, int fields) {
  Float32Sink sink(path);
  massive_tsne_write_rows(download, [&](const float* values, auto count) {
    sink.append(values, count);
  }, n, dims, fields);
  sink.finish(checked_product(
    checked_product(n, fields * dims), sizeof(float)));
}

template <typename Upload>
void massive_tsne_load_state(Upload upload, FileMatrixSource& init,
                             std::uint64_t n, int dims, int start_iter,
                             const std::string& state_path) {
  constexpr int block_rows = 8192;
  std::vector<float> buffer(block_rows * dims);
  const auto layout_bytes = checked_product(
    checked_product(n, dims), sizeof(float));
  if (start_iter > 0) {
    std::error_code error;
    const auto bytes = std::filesystem::file_size(state_path, error);
    if (error || bytes != 3 * layout_bytes) {
      Rcpp::stop("Massive CUDA t-SNE checkpoint size is invalid.");
    }
    std::ifstream input(state_path, std::ios::binary);
    for (int field = 0; field < 3; ++field) {
      for (std::uint64_t first = 0; first < n;) {
        const auto rows = static_cast<int>(
          std::min<std::uint64_t>(block_rows, n - first));
        const auto bytes_read = static_cast<std::streamsize>(
          rows * dims * sizeof(float));
        input.read(reinterpret_cast<char*>(buffer.data()), bytes_read);
        if (!input) Rcpp::stop(
          "Massive CUDA t-SNE checkpoint read failed.");
        for (int i = 0; i < rows * dims; ++i) {
          if (!std::isfinite(buffer[i]) ||
              (field == 2 && buffer[i] <= 0.0f)) {
            Rcpp::stop("Massive CUDA t-SNE checkpoint is invalid.");
          }
        }
        upload(field, first, rows, buffer.data());
        first += rows;
      }
    }
    return;
  }
  double sums[3] = {0.0, 0.0, 0.0};
  for (std::uint64_t first = 0; first < n;) {
    const auto rows = static_cast<int>(
        std::min<std::uint64_t>(block_rows, n - first));
    init.read_rows(first, rows, buffer.data());
    for (int i = 0; i < rows; ++i) {
      for (int axis = 0; axis < dims; ++axis) {
        const float value = buffer[dims * i + axis];
        if (!std::isfinite(value)) Rcpp::stop(
          "Massive CUDA t-SNE initialization is non-finite.");
        sums[axis] += value;
      }
    }
    first += rows;
  }
  float means[3] = {0.0f, 0.0f, 0.0f};
  for (int axis = 0; axis < dims; ++axis) {
    means[axis] = static_cast<float>(sums[axis] / n);
  }
  for (std::uint64_t first = 0; first < n;) {
    const auto rows = static_cast<int>(
        std::min<std::uint64_t>(block_rows, n - first));
    init.read_rows(first, rows, buffer.data());
    for (int i = 0; i < rows; ++i) {
      for (int axis = 0; axis < dims; ++axis) {
        buffer[dims * i + axis] -= means[axis];
      }
    }
    upload(0, first, rows, buffer.data());
    first += rows;
  }
}

void massive_tsne_cuda_write(void* context, const std::string& path,
                             int n, int dims, int fields, bool multi) {
  massive_tsne_write_state(
    [&](int field, int first, int rows, float* data) {
      massive_tsne_cuda_check(massive_tsne_cuda_download(context,
        multi, field, first, rows, data));
    }, path, n, dims, fields);
}

void massive_tsne_cuda_load(void* context, FileMatrixSource& init,
                            int n, int dims, int start_iter,
                            const std::string& state_path, bool multi) {
  massive_tsne_load_state(
    [&](int field, int first, int rows, const float* data) {
      massive_tsne_cuda_check(massive_tsne_cuda_upload(context,
        multi, field, first, rows, data));
    }, init, n, dims, start_iter, state_path);
}

#ifdef FASTEMBEDR_HAS_NCCL
struct TsneRankProgress {
  double graph_seconds = 0;
  double attraction_seconds = 0;
  double edges = 0;
  double slot_seconds = 0;
  double bytes = 0;
  double reads = 0;
};

TsneRankProgress massive_tsne_rank_ids(void* context, int rank, int n,
    int block, int cached_rows, int capacity, float exaggeration,
    const PositionedGraphFile* stream, GraphFile* mapped,
    const EmbeddingNeighborCorrections& corrected) {
  TsneRankProgress progress;
  auto* owner = fastembedr_massive_tsne_multigpu_ids_owner(context, rank);
  if (!owner) throw std::runtime_error(fastembedr_cuda_embedding_last_error());
  const int start = rank * block;
  const int end = start + std::min(block, n - start);
  const int cached_end = start + std::min(cached_rows, end - start);
  constexpr int row_bytes = 4 * kTsneCompactDegree;
  using Clock = std::chrono::steady_clock;
  using Seconds = std::chrono::duration<double>;
  for (int first = start; first < end;) {
    const bool cached = first < cached_end;
    const int rows = cached ? std::min(1048576, cached_end - first) :
      std::min(capacity / kTsneCompactDegree, end - first);
    void* ids = nullptr;
    if (!cached) {
      const auto wait = Clock::now();
      if (fastembedr_massive_tsne_cuda_ids_host_slot(owner, 0, &ids))
        throw std::runtime_error(fastembedr_cuda_embedding_last_error());
      const auto read = Clock::now();
      progress.slot_seconds += Seconds(read - wait).count();
      const auto offset = std::uint64_t(first) * row_bytes;
      const auto bytes = std::uint64_t(rows) * row_bytes;
      if (stream) stream->read_at(offset, bytes, ids);
      else mapped->read_into(offset, bytes, ids);
      corrected.apply_compact_ids(
        static_cast<std::uint32_t*>(ids), first, rows, false);
      progress.graph_seconds += Seconds(Clock::now() - read).count();
      progress.bytes += bytes;
      ++progress.reads;
    }
    const auto began = Clock::now();
    if (fastembedr_massive_tsne_cuda_ids_attract(
          owner, first, rows, ids, exaggeration))
      throw std::runtime_error(fastembedr_cuda_embedding_last_error());
    progress.attraction_seconds += Seconds(Clock::now() - began).count();
    progress.edges += double(rows) * kTsneCompactDegree;
    first += rows;
  }
  progress.attraction_seconds += progress.slot_seconds;
  return progress;
}

TsneRankProgress massive_tsne_rank_attraction(
    CsrGraphSource& graph, void* context, int rank,
    std::uint64_t owner_rows, int edge_capacity,
    float exaggeration, TsneOwnerCache cache, bool replay) {
  TsneRankProgress progress;
  const auto first_row = static_cast<std::uint64_t>(rank) *
    owner_rows + 1;
  const auto last_row = std::min(graph.vertices(),
    first_row + owner_rows - 1);
  const auto after_cache = first_row + cache.rows;
  if (replay && cache.edges) {
    const auto start = std::chrono::steady_clock::now();
    if (fastembedr_massive_tsne_multigpu_cache_replay(
          context, rank, exaggeration))
      throw std::runtime_error(fastembedr_cuda_embedding_last_error());
    progress.attraction_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start).count();
    progress.edges = cache.edges;
  }
  auto first = replay ? after_cache : first_row;
  if (first > last_row) return progress;
  std::vector<int> heads(edge_capacity), tails(edge_capacity);
  std::vector<float> weights(edge_capacity);
  while (first <= last_row) {
    const auto stop = first < after_cache ? after_cache : last_row + 1;
    const auto rows = graph.bounded_rows(first,
      std::min<std::uint64_t>(8192, stop - first), edge_capacity, true);
    int active = 0;
    auto flush = [&]() {
      if (active == 0) return;
      const auto started = std::chrono::steady_clock::now();
      const int status = fastembedr_massive_tsne_multigpu_attract(
        context, rank, heads.data(), tails.data(), weights.data(),
        active, exaggeration);
      if (status != 0) throw std::runtime_error(
        fastembedr_cuda_embedding_last_error());
      progress.attraction_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
      progress.edges += active;
      progress.bytes += 12.0 * active;
      active = 0;
    };
    const auto read_started = std::chrono::steady_clock::now();
    const auto before_attraction = progress.attraction_seconds;
    graph.visit(first, rows,
      [&](std::uint64_t source, std::uint32_t target,
          float weight, std::uint64_t) {
        heads[active] = static_cast<int>(source - 1);
        tails[active] = static_cast<int>(target - 1);
        weights[active] = weight;
        if (++active == edge_capacity) flush();
      }, false);
    progress.graph_seconds += std::max(0.0,
      std::chrono::duration<double>(
        std::chrono::steady_clock::now() - read_started).count() -
      (progress.attraction_seconds - before_attraction));
    flush();
    first += rows;
  }
  return progress;
}
#endif

struct TsneSymmetricBatch {
  int first, rows, edges;
  std::size_t ends;
  std::uint64_t edge, host;
  bool cached;
};

class TsneSymmetricCsr {
 public:
  TsneSymmetricCsr(std::uint64_t host_edges, std::size_t end_count,
                   std::uint64_t device_edges, int capacity)
      : host_ids_(new std::uint32_t[host_edges]),
        host_weights_(new float[host_edges]), host_limit_(host_edges),
        device_limit_(device_edges), ids_(capacity), weights_(capacity) {
    ends_.reserve(end_count);
  }

  void pack(int first, int rows, const int* ends, const void* indices,
            const void* weights, void* context, float exaggeration) {
    const auto* targets = static_cast<const unsigned char*>(indices);
    const auto* values = static_cast<const unsigned char*>(weights);
    const auto begin = ends_.size();
    int active = 0;
    for (int row = 0; row < rows; ++row) {
      int lower = row == 0 ? 0 : ends[row - 1];
      int upper = ends[row];
      const auto source = static_cast<std::uint32_t>(first + row + 1);
      while (lower < upper) {
        const int mid = lower + (upper - lower) / 2;
        if (read_u32(targets + 4 * mid) <= source) lower = mid + 1;
        else upper = mid;
      }
      const int kept = ends[row] - lower;
      const auto bytes = static_cast<std::size_t>(kept) * 4;
      std::memcpy(ids_.data() + active, targets + 4 * lower, bytes);
      std::memcpy(weights_.data() + active, values + 4 * lower, bytes);
      active += kept;
      ends_.push_back(active);
    }
    if (active == 0) {
      ends_.resize(begin);
      return;
    }
    const bool cached = umap_csr_cache_contains(device_limit_, edges_, active);
    const TsneSymmetricBatch batch{
      first, rows, active, begin, edges_, host_used_, cached};
    if (cached) cached_edges_ += active;
    else {
      if (host_used_ + active > host_limit_)
        Rcpp::stop("Symmetric t-SNE graph exceeds its host cache admission.");
      std::copy_n(ids_.data(), active, host_ids_.get() + host_used_);
      std::copy_n(weights_.data(), active, host_weights_.get() + host_used_);
      host_used_ += active;
    }
    launch(batch, context, ids_.data(), weights_.data(), exaggeration, false);
    edges_ += active;
    batches_.push_back(batch);
  }

  void replay(void* context, float exaggeration) const {
    for (const auto& batch : batches_) {
      launch(batch, context,
        batch.cached ? nullptr : host_ids_.get() + batch.host,
        batch.cached ? nullptr : host_weights_.get() + batch.host,
        exaggeration, true);
      Rcpp::checkUserInterrupt();
    }
  }

  std::uint64_t edges() const { return edges_; }
  std::uint64_t cached_edges() const { return cached_edges_; }
  double ram_bytes() const {
    return 8.0 * (host_limit_ + ids_.size()) + 4.0 * ends_.capacity() +
      batches_.capacity() * sizeof(TsneSymmetricBatch);
  }
  double upload_bytes(bool assembled) const {
    return 4.0 * ends_.size() + 8.0 * (assembled ? edges_ : host_used_);
  }

 private:
  void launch(const TsneSymmetricBatch& batch, void* context,
              const void* ids, const void* weights, float exaggeration,
              bool pipelined) const {
    massive_tsne_cuda_check(fastembedr_massive_tsne_cuda_attract_rows(
      context, batch.first, batch.rows, ends_.data() + batch.ends,
      ids, weights, batch.edges, exaggeration, batch.edge, true, pipelined));
  }
  std::unique_ptr<std::uint32_t[]> host_ids_;
  std::unique_ptr<float[]> host_weights_;
  std::uint64_t host_limit_, device_limit_;
  std::vector<std::uint32_t> ids_;
  std::vector<float> weights_;
  std::vector<int> ends_;
  std::vector<TsneSymmetricBatch> batches_;
  std::uint64_t edges_ = 0, cached_edges_ = 0, host_used_ = 0;
};

}  // namespace
#endif

// [[Rcpp::export]]
bool massive_tsne_packed_cuda_available_cpp() {
#ifdef FASTEMBEDR_HAS_PACKED_TSNE
  return true;
#else
  return false;
#endif
}

// [[Rcpp::export]]
List massive_tsne_pack_corrected_cpp(std::string input_path,
    std::string output_path, double n_vertices, double tile_rows,
    double ram_bytes, double disk_bytes, SEXP corrections) {
#ifndef FASTEMBEDR_HAS_PACKED_TSNE
  Rcpp::stop("Packed t-SNE requires a Linux CUDA build with libcrypto.");
#else
  const auto n = whole_number(n_vertices, "packed graph row count");
  const auto tile = whole_number(tile_rows, "packed graph tile rows");
  const auto ram = whole_number(ram_bytes, "packed graph RAM cap");
  const auto disk = whole_number(disk_bytes, "packed graph disk cap");
  pairtiles::check_fit_shape(n, 2, pairtiles::default_grid(n));
  const auto width = tsne_compact_file_id_bytes(
    n, std::filesystem::file_size(input_path));
  if (!Rf_isNull(corrections) && (width != 4 || n > INT_MAX))
    Rcpp::stop("Packed t-SNE corrections require signed rows and uint32 IDs.");
  const EmbeddingNeighborCorrections edit(corrections, n, 30);
  if (!Rf_isNull(corrections) && edit.empty())
    Rcpp::stop("No embedding neighbor corrections to pack.");
  const pairtiles::Geometry geometry(n, 30, tile, width, ram, true);
  const auto upper = pairtiles::add(geometry.upper_bytes(),
                                   sizeof(pairtiles::Header));
  if (upper > disk)
    Rcpp::stop("Packed t-SNE graph exceeds the disk budget.");
  const auto header = pairtiles::build(input_path, output_path, geometry,
    [&](auto* ids, pairtiles::U first, pairtiles::U rows) {
      Rcpp::checkUserInterrupt();
      if constexpr (sizeof(*ids) == sizeof(std::uint32_t))
        edit.apply_compact_ids(ids, first, rows);
    });
  const auto actual = pairtiles::add(header.directory,
    pairtiles::mul(header.cells, sizeof(pairtiles::Cell)));
  return List::create(
    Rcpp::Named("source_sha256") = pairtiles::hex(header.source_sha),
    Rcpp::Named("payload_sha256") = pairtiles::hex(header.payload_sha),
    Rcpp::Named("tile_rows") = tile_rows,
    Rcpp::Named("builder_bytes") = static_cast<double>(geometry.builder_bytes()),
    Rcpp::Named("disk_upper_bytes") = static_cast<double>(upper),
    Rcpp::Named("encoded_bytes") = static_cast<double>(actual));
#endif
}

// [[Rcpp::export]]
List massive_tsne_optimize_cuda_packed_cpp(List plan, List saved,
                                           std::string init_path) {
#ifndef FASTEMBEDR_HAS_PACKED_TSNE
  Rcpp::stop("Packed t-SNE requires a Linux CUDA build with libcrypto.");
#else
  require_little_endian();
  const List artifact = plan["packed_graph"];
  const List parameters = plan["parameters"];
  const Rcpp::IntegerVector devices = plan["devices"];
  const auto n = whole_number(Rcpp::as<double>(plan["n_vertices"]), "row count");
  const auto ram = whole_number(Rcpp::as<double>(plan["packed_ram_cap"]),
                                "host cap");
  const auto vram = whole_number(Rcpp::as<double>(plan["device_memory_limit"]),
                                 "device cap");
  const int workers = Rcpp::as<int>(plan["workers"]);
  const int early = Rcpp::as<int>(plan["early_iter"]);
  const int normal = Rcpp::as<int>(plan["normal_iter"]);
  const int start = Rcpp::as<int>(saved["iteration"]);
  const int every = Rcpp::as<int>(saved["every"]);
  const SEXP progress = saved["progress"];
  if (n <= 30 || devices.size() != 1 || devices[0] < 0 ||
      Rcpp::as<int>(plan["dimensions"]) != 2 || early < 0 || normal < 0 ||
      normal > INT_MAX - early || early + normal == 0 ||
      start < 0 || start > early + normal || every < 0 ||
      (every == 0 && start > 0) ||
      (every > 0 && progress == R_NilValue) ||
      workers < int(pairtiles::direct_read_workers) + 1)
    Rcpp::stop("Invalid packed CUDA t-SNE plan.");

  const auto graph = Rcpp::as<std::string>(artifact["path"]);
  const auto output = Rcpp::as<std::string>(plan["output"]);
  const auto start_time = std::chrono::steady_clock::now();
  const auto elapsed = [&] {
    return std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start_time).count();
  };
  const auto grid = Rcpp::as<int>(plan["fft_grid_size"]);
  pairtiles::File packed(graph);
  pairtiles::Header header{};
  packed.read(&header, sizeof(header));
  const auto dtype = Rcpp::as<std::string>(parameters["graph_index_dtype"]);
  if (header.signature != pairtiles::packed_magic || header.n != n ||
      header.k != 30 || header.edges != checked_product(n, 30) ||
      !((dtype == "uint32" && header.source_width == 4) ||
        (dtype == "uint64" && header.source_width == 8)) ||
      pairtiles::hex(header.source_sha) !=
        Rcpp::as<std::string>(artifact["source_sha256"]) ||
      pairtiles::hex(header.payload_sha) !=
        Rcpp::as<std::string>(artifact["payload_sha256"]))
    Rcpp::stop("Packed CUDA t-SNE graph or receipt does not match.");
  if (std::filesystem::exists(output) ||
      std::filesystem::exists(output + ".part"))
    Rcpp::stop("Packed CUDA t-SNE output already exists.");

  struct RestoreDevice {
    int id;
    ~RestoreDevice() { fastembedr_massive_cuda_select_device(id); }
  } restore{massive_cuda_device_cpp()};
  const auto checked_initializer = start == 0
    ? pairtiles::inspect_init(init_path, n) : pairtiles::Initialization{};
  constexpr std::uint64_t chunk = 262144;
  pairtiles::NativeFit fit(graph, header, grid, chunk, ram, vram,
    devices[0], false, true, true, true,
    pairtiles::MomentPlacement::device_prefix, 0, true);
  const auto upload = [&](int field, std::uint64_t from, int rows,
                           const float* value) {
    fit.upload(field, from, rows, value);
  };
  const auto download = [&](int field, std::uint64_t from, int rows,
                             float* value) {
    fit.download(field, from, rows, value);
  };
  const auto write = [&](const std::string& path, int fields) {
    pairtiles::Output sink(path);
    massive_tsne_write_rows(download, [&](const float* values, auto count) {
      sink.file.write(values, checked_product(count, sizeof(float)));
    }, n, 2, fields);
    sink.publish();
  };
  if (start == 0) {
    pairtiles::load_initial(fit, init_path, n, checked_initializer);
  } else {
    FileMatrixSource init(init_path, "f32", "stream", double(n), 2);
    massive_tsne_load_state(upload, init, n, 2, start,
      Rcpp::as<std::string>(saved["state_path"]));
  }
  const auto prepared = elapsed();
  const float early_exag = Rcpp::as<float>(parameters["early_exaggeration"]);
  const float normal_exag = Rcpp::as<float>(parameters["exaggeration"]);
  const float initial_momentum = Rcpp::as<float>(parameters["initial_momentum"]);
  const float final_momentum = Rcpp::as<float>(parameters["final_momentum"]);
  const float min_gain = Rcpp::as<float>(parameters["min_gain"]);
  const float max_step = Rcpp::as<float>(parameters["max_step_norm"]);
  const bool auto_rate = Rcpp::as<bool>(plan["learning_rate_auto"]);
  const float learning_rate = Rcpp::as<float>(plan["learning_rate"]);
  double fft = 0, attraction = 0, update = 0;
  double visits = 0, reads = 0, gradients = 0, moments = 0;
  const int total = early + normal;
  int next_percent = 10;
  for (int iter = start; iter < total; ++iter) {
    Rcpp::checkUserInterrupt();
    const bool is_early = iter < early;
    const float exag = is_early ? early_exag : normal_exag;
    const float rate = auto_rate ? static_cast<float>(double(n) / exag) :
      learning_rate;
    const float momentum = is_early ? initial_momentum : final_momentum;
    const auto step = fit.step(exag, rate, momentum, min_gain, max_step);
    fft += step.fft;
    attraction += step.attraction;
    update += step.update;
    visits += double(step.traffic[0]);
    reads += double(step.direct_traffic[1]);
    gradients += double(step.traffic[4]);
    moments += double(step.moment_h2d_bytes) + double(step.moment_d2h_bytes);
    if (every > 0 && ((iter + 1) % every == 0 || iter + 1 == total)) {
      const auto snapshot = output + ".iter_" +
        std::to_string(iter + 1) + ".state.f32";
      write(snapshot, 3);
      Rcpp::Function callback(progress);
      callback(iter + 1, snapshot, elapsed());
    }
    report_graph_progress("Packed CUDA t-SNE iterations", iter + 1,
                          total, next_percent);
  }
  const auto expected = double(header.edges) * (total - start);
  if (visits != expected)
    Rcpp::stop("Packed CUDA t-SNE missed graph edges.");
  const auto output_start = elapsed();
  write(output, 1);
  const auto output_seconds = elapsed() - output_start;
  const auto& placed = fit.plan();
  return List::create(
    Rcpp::Named("backend_used") = "native_cuda_fft_compact_knn_ids",
    Rcpp::Named("repulsion") = "fft_grid_cuda_cufft",
    Rcpp::Named("packed_ids") = true,
    Rcpp::Named("row_index_bits") = 64,
    Rcpp::Named("fft_grid_size") = grid,
    Rcpp::Named("iterations") = total,
    Rcpp::Named("resumed_from_iteration") = start,
    Rcpp::Named("per_device_attraction_edges") = visits,
    Rcpp::Named("per_device_expected_edges") = expected,
    Rcpp::Named("packed_prepare_seconds") = prepared,
    Rcpp::Named("initializer_cache_release_advised_bytes") =
      double(checked_initializer.advised_bytes),
    Rcpp::Named("packed_graph_bytes") = double(packed.info().st_size),
    Rcpp::Named("packed_graph_physical_read_bytes") = reads,
    Rcpp::Named("packed_owner_tiles") = double(placed.owner_tiles),
    Rcpp::Named("gradient_download_bytes") = gradients,
    Rcpp::Named("state_transfer_bytes") = moments,
    Rcpp::Named("optimizer_state_device_prefix_rows") =
      double(placed.device_moment_rows),
    Rcpp::Named("admitted_ram_bytes") = double(placed.host_total),
    Rcpp::Named("admitted_vram_bytes") = double(placed.device_total),
    Rcpp::Named("effective_cpu_workers") =
      int(pairtiles::direct_read_workers) + 1,
    Rcpp::Named("stage_seconds") = List::create(
      Rcpp::Named("fft") = fft,
      Rcpp::Named("attraction_sync") = attraction,
      Rcpp::Named("update_sync") = update,
      Rcpp::Named("output_write") = output_seconds),
    Rcpp::Named("elapsed_seconds") = elapsed());
#endif
}

// [[Rcpp::export]]
List massive_tsne_optimize_cuda_cpp(
    std::string offsets_path, std::string indices_path,
    std::string weights_path, std::string access,
    std::string init_path, std::string output_path,
    int n, int dims, int early_iter, int normal_iter,
    double early_exaggeration, double exaggeration,
    double learning_rate, bool learning_rate_auto,
    double initial_momentum, double final_momentum,
    double min_gain, double max_step_norm, int start_iter,
    std::string state_path, int checkpoint_every,
    SEXP checkpoint_callback, int edge_capacity,
    Rcpp::IntegerVector devices, double graph_cache_budget = -1,
    double host_cache_budget = 0, int validation_workers = 1,
    SEXP corrections = R_NilValue, bool prefetch_ids = false) {
#ifndef FASTEMBEDR_HAS_CUDA
  Rcpp::stop("Native massive CUDA t-SNE is unavailable; no CPU fallback.");
#else
  require_little_endian();
  if (n < 2 || (dims != 2 && dims != 3) ||
      early_iter < 0 || normal_iter < 0 ||
      static_cast<double>(early_iter) + normal_iter < 1 ||
      static_cast<double>(early_iter) + normal_iter > INT_MAX ||
      !std::isfinite(early_exaggeration) ||
      early_exaggeration <= 0.0 ||
      !std::isfinite(exaggeration) || exaggeration <= 0.0 ||
      (!learning_rate_auto && (!std::isfinite(learning_rate) ||
        learning_rate <= 0.0)) ||
      !std::isfinite(initial_momentum) || initial_momentum < 0.0 ||
      !std::isfinite(final_momentum) || final_momentum < 0.0 ||
      !std::isfinite(min_gain) || min_gain <= 0.0 ||
      max_step_norm <= 0.0 || edge_capacity < 1 ||
      start_iter < 0 || start_iter > early_iter + normal_iter ||
      checkpoint_every < 0 ||
      (start_iter > 0 && (state_path.empty() ||
        checkpoint_every == 0)) ||
      (start_iter == 0 && !state_path.empty()) ||
      (checkpoint_every > 0 && checkpoint_callback == R_NilValue) ||
      (checkpoint_every == 0 && checkpoint_callback != R_NilValue)) {
    Rcpp::stop("Invalid massive CUDA t-SNE controls.");
  }
  if (validation_workers < 1) Rcpp::stop("Invalid t-SNE worker count.");
  if (devices.size() < 1 || devices.size() > n) {
    Rcpp::stop("CUDA t-SNE needs a row on each device.");
  }
  for (int rank = 0; rank < devices.size(); ++rank) {
    const int device = devices[rank];
    if (device == NA_INTEGER || device < 0 ||
        device >= massive_cuda_device_count_cpp()) {
      Rcpp::stop("CUDA t-SNE device is unavailable.");
    }
    for (int other = 0; other < rank; ++other) {
      if (device == devices[other]) {
        Rcpp::stop("CUDA t-SNE devices must be distinct.");
      }
    }
  }
  const bool multi = devices.size() > 1;
#ifndef FASTEMBEDR_HAS_NCCL
  if (multi) Rcpp::stop(
    "Multi-GPU t-SNE requires NCCL; no fallback was used.");
#endif
  const bool direct = offsets_path.empty() && weights_path.empty();
  const auto compact_edges = checked_product(n, kTsneCompactDegree);
  const EmbeddingNeighborCorrections corrected(
    corrections, n, kTsneCompactDegree);
  if (!direct && !corrected.empty())
    Rcpp::stop("Sparse t-SNE neighbor changes require compact IDs.");
  std::unique_ptr<CsrGraphSource> graph;
  std::unique_ptr<GraphFile> compact;
  std::unique_ptr<PositionedGraphFile> positioned_ids;
  int cached_rows = 0;
  unsigned io_workers = 0;
  if (direct) {
    if (dims != 2 || n <= kTsneCompactDegree ||
        edge_capacity < kTsneCompactDegree ||
        !std::isfinite(graph_cache_budget) || graph_cache_budget < 0)
      Rcpp::stop("Invalid CUDA compact-ID t-SNE plan.");
    constexpr auto row_bytes = 4 * kTsneCompactDegree;
    cached_rows = static_cast<int>(std::min<double>(
      (n - 1) / devices.size() + 1,
      std::floor(graph_cache_budget / row_bytes)));
    if (multi && access == "stream") {
      positioned_ids = std::make_unique<PositionedGraphFile>(
        indices_path, 4 * compact_edges);
    } else if (prefetch_ids && access == "stream" && cached_rows < n &&
               validation_workers > 1) {
      io_workers = static_cast<unsigned>(std::min(3, validation_workers - 1));
      positioned_ids = std::make_unique<PositionedGraphFile>(
        indices_path, 4 * compact_edges);
    } else {
      compact = std::make_unique<GraphFile>(
        indices_path, 4 * compact_edges, access);
    }
  } else {
    graph = std::make_unique<CsrGraphSource>(
      offsets_path, indices_path, weights_path, n, access);
  }
  FileMatrixSource init(init_path, "f32", "stream", n, dims);
  if (std::filesystem::exists(output_path) ||
      std::filesystem::exists(output_path + ".part")) {
    Rcpp::stop("Massive CUDA t-SNE output already exists.");
  }
  struct DeviceRestore {
    int previous;
    ~DeviceRestore() {
      fastembedr_massive_cuda_select_device(previous);
    }
  } restore{massive_cuda_device_cpp()};
  massive_cuda_select_cpp(devices[0]);
  void* raw = nullptr;
  std::uint64_t direct_grid_bytes = 0;
#ifdef FASTEMBEDR_HAS_NCCL
  if (multi) raw = fastembedr_massive_tsne_multigpu_create(
    n, dims, edge_capacity, devices.begin(), devices.size(),
    nullptr, direct ? cached_rows : -1, &direct_grid_bytes, true);
#endif
  if (!multi) raw = fastembedr_massive_tsne_cuda_create(
    n, dims, edge_capacity);
  if (raw == nullptr) massive_tsne_cuda_check(1);
  auto destroy = [multi](void* pointer) {
#ifdef FASTEMBEDR_HAS_NCCL
    if (multi) {
      fastembedr_massive_tsne_multigpu_destroy(pointer);
      return;
    }
#endif
    fastembedr_massive_tsne_cuda_destroy(pointer);
  };
  std::unique_ptr<void, decltype(destroy)> context(raw, destroy);
  massive_tsne_cuda_load(context.get(), init, n, dims, start_iter,
                         state_path, multi);
  const int total = early_iter + normal_iter;
  int next_percent = 10;
  // The first attraction sync may include the queued FFT repulsion.
  double repulsion_enqueue_seconds = 0.0;
  double repulsion_gpu_seconds = 0.0;
  double graph_visit_seconds = 0.0;
  double attraction_sync_seconds = 0.0;
  double update_sync_seconds = 0.0;
  double owner_wall_seconds = 0.0;
  std::vector<double> attraction_edges(devices.size(), 0.0);
  const auto owner_rows = static_cast<std::uint64_t>(
    (n - 1) / devices.size() + 1);
  std::vector<TsneOwnerCache> owners(devices.size());
  std::vector<double> cache_bytes(devices.size(), 0);
  double largest_cache = 0;
#ifdef FASTEMBEDR_HAS_NCCL
  std::vector<std::unique_ptr<CsrGraphSource>> rank_graphs;
  if (multi && !direct) {
    std::vector<unsigned long long> counts(devices.size());
    // A short final batch and an edge-limited batch can both occur
    // within one block. Bound the replay directory as well as the data.
    const auto batch_limit = (1u << 17) / devices.size();
    const auto edge_limit = std::min<std::uint64_t>(graph->edges(),
      std::uint64_t(edge_capacity) * batch_limit);
    const auto cap = total - start_iter > 1 && graph_cache_budget > 0 ?
      std::uint64_t(std::min(graph_cache_budget / 12, double(edge_limit))) : 0;
    for (int rank = 0; rank < devices.size(); ++rank) {
      rank_graphs.emplace_back(std::make_unique<CsrGraphSource>(
        offsets_path, indices_path, weights_path, n, access));
      const auto begin = rank * owner_rows;
      const auto end = std::min(graph->vertices(), begin + owner_rows);
      owners[rank] = tsne_owner_cache(begin, end, cap, graph->edges(),
        [&](auto row) { return graph->offset(row); });
      counts[rank] = owners[rank].edges;
      cache_bytes[rank] = 12.0 * counts[rank];
      largest_cache = std::max(largest_cache, cache_bytes[rank]);
    }
    if (largest_cache) {
      const int admitted = fastembedr_massive_tsne_multigpu_cache_begin(
        context.get(), counts.data());
      if (admitted < 0) massive_tsne_cuda_check(1);
      if (!admitted) {
        largest_cache = 0;
        owners.assign(devices.size(), TsneOwnerCache{});
        cache_bytes.assign(devices.size(), 0);
      }
    }
  }
#endif
  const auto started = std::chrono::steady_clock::now();
  const auto graph_edges = direct ? compact_edges : graph->edges();
  constexpr int validation_rows = 65536;
  int reverse_rows = 0;
  double reverse_bytes = 0;
  double compact_prepare_seconds = 0.0;
  int stream_owners = 0, total_cached_rows = 0;
  double graph_upload_bytes = 0.0;
  if (direct) {
    std::vector<std::uint32_t> validation_buffer(
      positioned_ids || !corrected.empty() ?
      std::min(n, validation_rows) * kTsneCompactDegree : 0);
    if (!multi) massive_tsne_cuda_check(
      fastembedr_massive_tsne_cuda_ids_prepare(context.get(), cached_rows));
    for (int first = 0; first < n;) {
      const auto start = first / owner_rows * owner_rows;
      const auto last = std::min<std::uint64_t>(n, start + owner_rows);
      const auto cached_end = std::min(last, start + cached_rows);
      if (first == start && cached_end < last) ++stream_owners;
      const int end = first < cached_end ? cached_end : last;
      const auto rows = std::min(validation_rows, end - first);
      const auto pos = std::uint64_t(first) * kTsneCompactDegree;
      const auto bytes = std::uint64_t(rows) * kTsneCompactDegree * 4;
      const unsigned char* ids = nullptr;
      if (positioned_ids) {
        positioned_ids->read_at(4 * pos, bytes, validation_buffer.data());
        ids = reinterpret_cast<const unsigned char*>(validation_buffer.data());
      } else if (!corrected.empty()) {
        compact->read_into(4 * pos, bytes, validation_buffer.data());
        ids = reinterpret_cast<const unsigned char*>(validation_buffer.data());
      } else {
        ids = compact->read(4 * pos, bytes);
      }
      corrected.apply_compact_ids(validation_buffer.data(), first, rows);
      std::atomic<bool> valid{true};
      parallel_rows(rows, std::min(validation_workers, 4),
        [&](std::uint64_t begin, std::uint64_t end, int) {
        const auto* seed = reinterpret_cast<const std::uint32_t*>(ids);
        if (!tsne_compact_ids_valid(seed + begin * kTsneCompactDegree,
              first + begin, end - begin, n)) valid = false;
      });
      if (!valid) Rcpp::stop("Invalid or repeated compact t-SNE neighbor ID.");
      if (first < cached_end) {
        void* owner = context.get();
#ifdef FASTEMBEDR_HAS_NCCL
        if (multi) owner = fastembedr_massive_tsne_multigpu_ids_owner(
          context.get(), first / owner_rows);
#endif
        if (!owner) massive_tsne_cuda_check(1);
        massive_tsne_cuda_check(fastembedr_massive_tsne_cuda_ids_upload(
          owner, first, rows, ids));
        graph_upload_bytes += bytes;
        total_cached_rows += rows;
      }
      first += rows;
      Rcpp::checkUserInterrupt();
    }
    if (!multi) massive_tsne_cuda_check(
      fastembedr_massive_tsne_cuda_ids_reverse(context.get(),
        graph_cache_budget, total - start_iter, &reverse_rows, &reverse_bytes));
    compact_prepare_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  }
  std::unique_ptr<TsneIdPrefetch> prefetch;
  if (positioned_ids && !multi) {
    prefetch = std::make_unique<TsneIdPrefetch>([&](const TsneIdRead& read) {
      positioned_ids->read_at(read.offset, read.bytes, read.pointer);
    }, io_workers);
  }
  double compact_read_wait = 0.0, compact_slot_wait = 0.0;
  double compact_stream_bytes = 0.0, owner_reads = 0.0;
  constexpr double cache_bytes_per_edge = 12;
  const bool cache_fits_budget = graph_cache_budget < 0 ||
    graph_edges <= graph_cache_budget / cache_bytes_per_edge;
  const auto csr_option = Rf_GetOption1(
    Rf_install("fastEmbedR.cuda_tsne_csr_device_cache"));
  const bool default_csr = Rf_isNull(csr_option);
  const bool explicit_csr = !direct && !multi && (default_csr ||
    (TYPEOF(csr_option) == LGLSXP && Rf_xlength(csr_option) == 1 &&
     LOGICAL(csr_option)[0] != NA_LOGICAL));
  const bool want_csr_cache = explicit_csr &&
    (default_csr || LOGICAL(csr_option)[0] == TRUE);
  const bool try_symmetric = !direct && !multi && dims == 2 &&
    access == "stream" &&
    host_cache_budget > 0 && graph_edges % 2 == 0 &&
    total - start_iter > 1;
  const double upload_device_bytes = 12.0 * edge_capacity;
  const auto csr_budget = try_symmetric && graph_cache_budget >= 0
    ? std::max(0.0, graph_cache_budget - upload_device_bytes) :
      graph_cache_budget;
  std::uint64_t csr_capacity = 0, csr_uploaded = 0;
  const int cache = !direct && !multi && total - start_iter > 1 &&
      (want_csr_cache || (!explicit_csr && cache_fits_budget)) ?
    fastembedr_massive_tsne_cuda_cache_begin(context.get(), graph_edges,
      csr_budget, want_csr_cache ? &csr_capacity : nullptr) : 0;
  if (cache < 0) massive_tsne_cuda_check(1);
  const bool coo_cache = cache == 1 && !csr_capacity;
  std::unique_ptr<TsneSymmetricCsr> symmetric;
  if (try_symmetric && !coo_cache &&
      (graph_cache_budget < 0 || graph_cache_budget >= upload_device_bytes)) {
    const auto half = graph_edges / 2;
    const auto cached = std::min(half, csr_capacity);
    const auto slack = std::min(cached, static_cast<std::uint64_t>(
      edge_capacity));
    const auto host_edges = half - cached + slack;
    const auto ends = graph->vertices() + graph_edges / edge_capacity;
    const auto bytes = 8.0 * host_edges + 32.0 * edge_capacity + 4.0 * ends;
    if (bytes + 16 * 1024 * 1024 <= host_cache_budget) {
      symmetric = std::make_unique<TsneSymmetricCsr>(
        host_edges, ends, csr_capacity, edge_capacity);
      massive_tsne_cuda_check(fastembedr_massive_tsne_cuda_pipeline_begin(
        context.get()));
    }
  }
  std::vector<int> heads(coo_cache ? edge_capacity : 0);
  std::vector<int> tails(coo_cache ? edge_capacity : 0);
  std::vector<float> weights(coo_cache ? edge_capacity : 0);
  const auto row_capacity = std::min(edge_capacity, symmetric ? 131072 : 32768);
  std::vector<int> row_ends(!direct && !multi && !coo_cache ? row_capacity : 0);
  if (!row_ends.empty()) graph->prepare_cuda_rows(row_capacity, edge_capacity);
  for (int iter = start_iter; iter < total; ++iter) {
    const bool early = iter < early_iter;
    const float phase_exag = static_cast<float>(early ?
      early_exaggeration : exaggeration);
    const float phase_lr = static_cast<float>(learning_rate_auto ?
      static_cast<double>(n) / phase_exag : learning_rate);
    const float momentum = static_cast<float>(early ?
      initial_momentum : final_momentum);
    const auto repulsion_started = std::chrono::steady_clock::now();
    int begin_status = 0;
#ifdef FASTEMBEDR_HAS_NCCL
    if (multi) begin_status = fastembedr_massive_tsne_multigpu_begin(
      context.get());
#endif
    if (!multi) begin_status = fastembedr_massive_tsne_cuda_begin(
      context.get());
    massive_tsne_cuda_check(begin_status);
    repulsion_enqueue_seconds += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - repulsion_started).count();
#ifdef FASTEMBEDR_HAS_NCCL
    if (multi) {
      const auto owner_started = std::chrono::steady_clock::now();
      const int ranks = static_cast<int>(devices.size());
      const int readers = std::min(ranks, validation_workers);
      std::vector<TsneRankProgress> work(ranks);
      std::vector<std::future<void>> pending;
      for (int lane = 0; lane < readers; ++lane) {
        pending.emplace_back(std::async(std::launch::async, [&, lane]() {
          for (int rank = lane; rank < ranks; rank += readers) {
            work[rank] = direct ?
              massive_tsne_rank_ids(context.get(), rank, n, owner_rows,
                cached_rows, edge_capacity, phase_exag, positioned_ids.get(),
                compact.get(), corrected) :
              massive_tsne_rank_attraction(*rank_graphs[rank], context.get(),
                rank, owner_rows, edge_capacity, phase_exag,
                owners[rank], iter > start_iter);
          }
        }));
      }
      for (auto& task : pending) task.get();
      double graph_peak = 0;
      double attraction_peak = 0;
      for (int rank = 0; rank < devices.size(); ++rank) {
        const auto& progress = work[rank];
        graph_peak = std::max(graph_peak, progress.graph_seconds);
        attraction_peak = std::max(attraction_peak,
          progress.attraction_seconds);
        attraction_edges[rank] += progress.edges;
        if (direct) compact_stream_bytes += progress.bytes;
        graph_upload_bytes += progress.bytes;
        owner_reads += progress.reads;
        compact_slot_wait += progress.slot_seconds;
        if (direct) compact_read_wait += progress.graph_seconds;
      }
      graph_visit_seconds += graph_peak;
      attraction_sync_seconds += attraction_peak;
      owner_wall_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - owner_started).count();
      Rcpp::checkUserInterrupt();
    } else
#endif
    if (direct) {
      const auto began = std::chrono::steady_clock::now();
      const auto streamed_rows = edge_capacity / kTsneCompactDegree;
      constexpr auto row_bytes = 4 * kTsneCompactDegree;
      int next_read = cached_rows;
      const auto queue_read = [&](unsigned slot, int ahead) {
        if (next_read == n) return;
        const auto rows = std::min(streamed_rows, n - next_read);
        void* host = nullptr;
        const auto wait = std::chrono::steady_clock::now();
        massive_tsne_cuda_check(fastembedr_massive_tsne_cuda_ids_host_slot(
          context.get(), ahead, &host));
        compact_slot_wait += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - wait).count();
        prefetch->submit({std::uint64_t(next_read) * row_bytes,
          std::uint64_t(rows) * row_bytes, host, slot});
        next_read += rows;
      };
      if (prefetch) {
        queue_read(0, 0);
        queue_read(1, 1);
      }
      unsigned slot = 0;
      for (int first = 0; first < n;) {
        const bool cached = first < cached_rows;
        const int rows = cached ? std::min(1048576, cached_rows - first) :
          std::min(streamed_rows, n - first);
        const auto bytes = std::uint64_t(rows) * row_bytes;
        const void* ids = nullptr;
        if (!cached) {
          const auto wait = std::chrono::steady_clock::now();
          const auto offset = std::uint64_t(first) * row_bytes;
          if (prefetch) {
            ids = prefetch->take(slot);
            corrected.apply_compact_ids(static_cast<std::uint32_t*>(
              const_cast<void*>(ids)), first, rows, false);
          } else if (!corrected.empty()) {
            void* host = nullptr;
            massive_tsne_cuda_check(fastembedr_massive_tsne_cuda_ids_host_slot(
              context.get(), 0, &host));
            compact->read_into(offset, bytes, host);
            corrected.apply_compact_ids(
              static_cast<std::uint32_t*>(host), first, rows, false);
            ids = host;
          } else {
            ids = compact->read(offset, bytes);
          }
          compact_read_wait += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wait).count();
        }
        massive_tsne_cuda_check(fastembedr_massive_tsne_cuda_ids_attract(
          context.get(), first, rows, ids, phase_exag));
        if (!cached) {
          graph_upload_bytes += bytes;
          compact_stream_bytes += bytes;
          if (prefetch) {
            queue_read(slot, 1);
            slot = 1 - slot;
          }
        }
        attraction_edges[0] += static_cast<double>(rows) * kTsneCompactDegree;
        first += rows;
        Rcpp::checkUserInterrupt();
      }
      attraction_sync_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - began).count();
    } else if (symmetric) {
      const auto begin = std::chrono::steady_clock::now();
      const bool assemble = iter == start_iter;
      if (assemble) {
        for (std::uint64_t first = 1; first <= graph->vertices();) {
          const auto rows = graph->bounded_rows(first, row_capacity,
            edge_capacity, true);
          graph->visit_cuda_rows<false, false>(first, rows, edge_capacity,
            row_ends.data(), 0.0f,
            [&](const void* ids, const void* values, int, int,
                std::uint64_t) {
              symmetric->pack(static_cast<int>(first - 1),
                static_cast<int>(rows), row_ends.data(), ids, values,
                context.get(), phase_exag);
            });
          first += rows;
          Rcpp::checkUserInterrupt();
        }
        if (symmetric->edges() != graph_edges / 2)
          Rcpp::stop("CUDA t-SNE affinity graph is missing reciprocal edges.");
        csr_uploaded = symmetric->cached_edges();
        graph_visit_seconds += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - begin).count();
      } else {
        symmetric->replay(context.get(), phase_exag);
        attraction_sync_seconds += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - begin).count();
      }
      graph_upload_bytes += symmetric->upload_bytes(assemble);
      attraction_edges[0] += 2.0 * symmetric->edges();
    } else if (coo_cache && iter > start_iter) {
      const auto begin = std::chrono::steady_clock::now();
      massive_tsne_cuda_check(fastembedr_massive_tsne_cuda_cache_replay(
        context.get(), phase_exag));
      attraction_sync_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - begin).count();
      attraction_edges[0] += graph_edges;
      Rcpp::checkUserInterrupt();
    } else if (!coo_cache) {
      const auto skip = iter > start_iter ? csr_uploaded : 0;
      for (std::uint64_t first = 1; first <= graph->vertices();) {
        const auto read_started = std::chrono::steady_clock::now();
        const auto rows = graph->bounded_rows(first, row_capacity,
          edge_capacity, true);
        const auto before = attraction_sync_seconds;
        graph->visit_cuda_rows<false, false>(
          first, rows, edge_capacity, row_ends.data(),
          0.0f, [&](const void* ids, const void* values, int edges, int,
                    std::uint64_t edge_offset) {
            const auto started = std::chrono::steady_clock::now();
            massive_tsne_cuda_check(fastembedr_massive_tsne_cuda_attract_rows(
              context.get(), static_cast<int>(first - 1),
              static_cast<int>(rows), row_ends.data(), ids, values, edges,
              phase_exag, edge_offset));
            attraction_edges[0] += edges;
            if (explicit_csr) {
              graph_upload_bytes += 4.0 * rows + (ids ? 8.0 * edges : 0.0);
              if (ids && umap_csr_cache_contains(
                    csr_capacity, edge_offset, edges)) csr_uploaded += edges;
            }
            attraction_sync_seconds += std::chrono::duration<double>(
              std::chrono::steady_clock::now() - started).count();
          }, skip);
        graph_visit_seconds += std::max(0.0,
          std::chrono::duration<double>(
            std::chrono::steady_clock::now() - read_started).count() -
          (attraction_sync_seconds - before));
        first += rows;
        Rcpp::checkUserInterrupt();
      }
    } else {
      int active = 0;
      auto flush = [&]() {
        if (active == 0) return;
        const auto started = std::chrono::steady_clock::now();
        massive_tsne_cuda_check(fastembedr_massive_tsne_cuda_attract(
          context.get(), heads.data(), tails.data(),
          weights.data(), active, phase_exag));
        attraction_edges[0] += active;
        attraction_sync_seconds += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - started).count();
        active = 0;
      };
      for (std::uint64_t first = 1; first <= graph->vertices();) {
        const auto read_started = std::chrono::steady_clock::now();
        const auto rows = graph->bounded_rows(first, 8192,
          edge_capacity, true);
        const auto before_attraction = attraction_sync_seconds;
        graph->visit(first, rows,
          [&](std::uint64_t source, std::uint32_t target,
              float weight, std::uint64_t) {
            heads[active] = static_cast<int>(source - 1);
            tails[active] = static_cast<int>(target - 1);
            weights[active] = weight;
            if (++active == edge_capacity) flush();
          });
        graph_visit_seconds += std::max(0.0,
          std::chrono::duration<double>(
            std::chrono::steady_clock::now() - read_started).count() -
          (attraction_sync_seconds - before_attraction));
        first += rows;
        Rcpp::checkUserInterrupt();
      }
      flush();
    }
    const auto update_started = std::chrono::steady_clock::now();
    int finish_status = 0;
#ifdef FASTEMBEDR_HAS_NCCL
    if (multi) finish_status = fastembedr_massive_tsne_multigpu_finish(
      context.get(), phase_lr, momentum,
      static_cast<float>(min_gain),
      static_cast<float>(max_step_norm));
#endif
    if (!multi) finish_status = fastembedr_massive_tsne_cuda_finish(
      context.get(), phase_lr, momentum,
      static_cast<float>(min_gain),
      static_cast<float>(max_step_norm));
    massive_tsne_cuda_check(finish_status);
    float repulsion_ms = 0.0f;
    int timing_status = 0;
#ifdef FASTEMBEDR_HAS_NCCL
    if (multi) timing_status =
      fastembedr_massive_tsne_multigpu_repulsion_ms(
        context.get(), &repulsion_ms);
#endif
    if (!multi) timing_status = fastembedr_massive_tsne_cuda_repulsion_ms(
      context.get(), &repulsion_ms);
    massive_tsne_cuda_check(timing_status);
    if (!std::isfinite(repulsion_ms) || repulsion_ms < 0.0f) {
      Rcpp::stop("CUDA t-SNE FFT timing is invalid.");
    }
    repulsion_gpu_seconds += repulsion_ms / 1000.0;
    update_sync_seconds += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - update_started).count();
    if (checkpoint_every > 0 &&
        ((iter + 1) % checkpoint_every == 0 || iter + 1 == total)) {
      const auto snapshot = output_path + ".iter_" +
        std::to_string(iter + 1) + ".state.f32";
      massive_tsne_cuda_write(context.get(), snapshot, n,
                              dims, 3,
                              multi);
      Rcpp::Function callback(checkpoint_callback);
      const auto elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
      callback(iter + 1, snapshot, elapsed);
    }
    report_graph_progress("CUDA t-SNE iterations", iter + 1,
                          total, next_percent);
  }
  std::vector<double> expected_edges(devices.size(), 0.0);
  if (!multi) {
    expected_edges[0] = static_cast<double>(graph_edges) * (total - start_iter);
    if (attraction_edges[0] != expected_edges[0]) Rcpp::stop(
      "CUDA t-SNE attraction did not visit every graph edge.");
  }
  if (multi) for (int rank = 0; rank < devices.size(); ++rank) {
    const auto first = static_cast<std::uint64_t>(rank) * owner_rows;
    const auto last = std::min<std::uint64_t>(n, first + owner_rows);
    expected_edges[rank] = static_cast<double>(direct ?
      (last - first) * kTsneCompactDegree :
      graph->offset(last) - graph->offset(first)) *
      (total - start_iter);
    if (attraction_edges[rank] != expected_edges[rank]) Rcpp::stop(
      "Coordinated CUDA t-SNE missed owner attraction edges.");
  }
  const auto output_started = std::chrono::steady_clock::now();
  massive_tsne_cuda_write(context.get(), output_path, n,
                          dims, 1,
                          multi);
  const auto output_seconds = std::chrono::duration<double>(
    std::chrono::steady_clock::now() - output_started).count();
  const auto elapsed = std::chrono::duration<double>(
    std::chrono::steady_clock::now() - started).count();
  const int grid = dims == 3 ? (n < 5000 ? 16 : 64) :
    fastembedr_cuda_opentsne_fft_grid_size(n);
  const auto rows = tsne_repulsion_rows(n, devices.size(),
    direct_grid_bytes != 0);
  List grid_work;
#ifdef FASTEMBEDR_HAS_NCCL
  if (direct_grid_bytes) {
    const auto ranks = std::size_t(devices.size());
    std::vector<double> seconds(ranks), times(11 + 5 * ranks);
    massive_tsne_cuda_check(
      fastembedr_massive_tsne_multigpu_attraction_seconds(
        context.get(), ranks, seconds.data(), times.data()));
    const auto* first = times.data() + 2;
    grid_work = List::create(
      Rcpp::Named("deposition_rows") = rows,
      Rcpp::Named("reduce_input_bytes_per_device") = 24.0 * grid * grid,
      Rcpp::Named("broadcast_bytes") = double(direct_grid_bytes),
      Rcpp::Named("deposition_seconds") = times[4 + 5 * ranks],
      Rcpp::Named("pack_seconds") = times[0],
      Rcpp::Named("broadcast_seconds") = times[1],
      Rcpp::Named("interpolation_update_seconds") =
        Rcpp::NumericVector(first, first + ranks),
      Rcpp::Named("layout_gather_seconds") =
        Rcpp::NumericVector(first + ranks, first + 2 * ranks));
  }
#endif
  return List::create(
    Rcpp::Named("backend_used") = multi ?
      "native_cuda_fft_graph_coordinated_nccl" :
      direct ? "native_cuda_fft_compact_knn_ids" :
      "native_cuda_fft_graph_stream",
    Rcpp::Named("repulsion") = "fft_grid_cuda_cufft",
    Rcpp::Named("fft_grid_size") = grid,
    Rcpp::Named("fft_ownership") = "coordinator_global_fft",
    Rcpp::Named("per_device_repulsion_rows") = rows,
    Rcpp::Named("owner_grid") = grid_work,
    Rcpp::Named("iterations") = total,
    Rcpp::Named("resumed_from_iteration") = start_iter,
    Rcpp::Named("n_threads") = 1,
    Rcpp::Named("devices") = devices,
    Rcpp::Named("per_device_attraction_edges") = attraction_edges,
    Rcpp::Named("per_device_expected_edges") = expected_edges,
    Rcpp::Named("owner_wall_seconds") = owner_wall_seconds,
    Rcpp::Named("device_graph_cache_bytes") =
      direct ? 4.0 * cached_rows * kTsneCompactDegree + reverse_bytes :
      multi ? largest_cache : coo_cache ? 12.0 * graph_edges :
      8.0 * csr_capacity,
    Rcpp::Named("weighted_cache_bytes_per_device") = cache_bytes,
    Rcpp::Named("optimizer_state_bytes_per_device") =
      8.0 * dims * owner_rows,
    Rcpp::Named("layout_host_upload_bytes") = 4.0 * dims * n,
    Rcpp::Named("compact_ids") = direct,
    Rcpp::Named("neighbor_corrections_applied") = !corrected.empty(),
    Rcpp::Named("compact_stream_owners") = stream_owners,
    Rcpp::Named("compact_cached_rows") = total_cached_rows,
    Rcpp::Named("reverse_rows") = reverse_rows,
    Rcpp::Named("reverse_bytes") = reverse_bytes,
    Rcpp::Named("compact_prepare_seconds") = compact_prepare_seconds,
    Rcpp::Named("compact_graph_io") = List::create(
      Rcpp::Named("prefetch") = prefetch != nullptr,
      Rcpp::Named("streamed_bytes") = compact_stream_bytes,
      Rcpp::Named("workers") = multi && direct ?
        std::min(stream_owners, validation_workers) : io_workers,
      Rcpp::Named("read_requests") = prefetch ?
        double(prefetch->requests()) : owner_reads,
      Rcpp::Named("max_in_flight") = prefetch ?
        double(prefetch->max_in_flight()) : 0.0,
      Rcpp::Named("read_wait_seconds") = compact_read_wait,
      Rcpp::Named("read_seconds") = prefetch ?
        prefetch->read_seconds() : compact_read_wait,
      Rcpp::Named("host_slot_wait_seconds") = compact_slot_wait),
    Rcpp::Named("cached_csr_edges") = static_cast<double>(csr_uploaded),
    Rcpp::Named("symmetric_csr") = symmetric != nullptr,
    Rcpp::Named("host_graph_cache_bytes") =
      symmetric == nullptr ? 0.0 : symmetric->ram_bytes(),
    Rcpp::Named("symmetric_upload_device_bytes") =
      symmetric == nullptr ? 0.0 : upload_device_bytes,
    Rcpp::Named("graph_upload_payload_bytes") = graph_upload_bytes,
    Rcpp::Named("csr_row_stream") = !direct && !multi && !coo_cache,
    Rcpp::Named("repulsion_gpu_seconds") = repulsion_gpu_seconds,
    Rcpp::Named("stage_seconds") = List::create(
      Rcpp::Named("repulsion_enqueue") = repulsion_enqueue_seconds,
      Rcpp::Named("graph_visit") = graph_visit_seconds,
      Rcpp::Named("attraction_sync") = attraction_sync_seconds,
      Rcpp::Named("update_sync") = update_sync_seconds,
      Rcpp::Named("output_write") = output_seconds),
    Rcpp::Named("elapsed_seconds") = elapsed);
#endif
}

// [[Rcpp::export]]
List massive_read_compact_tsne_edges_cpp(std::string indices_path,
    double n_vertices, double first_row, int count, double max_bytes,
    SEXP corrections = R_NilValue) {
  require_little_endian();
  const auto vertices = whole_number(n_vertices, "n_vertices");
  const auto start = whole_number(first_row, "first_row");
  if (start < 1 || count < 1 || !std::isfinite(max_bytes) || max_bytes <= 0)
    Rcpp::stop("Invalid compact t-SNE read count or byte limit.");
  std::error_code error;
  const auto file_bytes = std::filesystem::file_size(indices_path, error);
  if (error) Rcpp::stop("Cannot inspect compact t-SNE ID file.");
  const auto width = tsne_compact_file_id_bytes(vertices, file_bytes);
  const auto items = checked_product(count, kTsneCompactDegree);
  const auto bytes = checked_product(items, 3u * sizeof(double) + width);
  if (bytes > max_bytes || items > static_cast<std::uint64_t>(R_XLEN_T_MAX))
    Rcpp::stop("Compact t-SNE graph read exceeds its byte limit.");
  const auto first = start - 1;
  const auto tile = tsne_compact_tile(vertices, first, count, width);
  GraphFile graph(indices_path, file_bytes, "stream");
  const auto* ids = graph.read(tile.offset, tile.bytes);
  const EmbeddingNeighborCorrections corrected(
    corrections, vertices, kTsneCompactDegree);
  if (!corrected.empty()) {
    if (width != sizeof(std::uint32_t))
      Rcpp::stop("Sparse t-SNE neighbor changes require uint32 IDs.");
    auto* stream_buffer = const_cast<unsigned char*>(ids);
    corrected.apply_compact_ids(reinterpret_cast<std::uint32_t*>(stream_buffer),
                        first, count);
  }
  const bool valid = width == sizeof(std::uint64_t) ?
    tsne_compact_ids_valid(reinterpret_cast<const std::uint64_t*>(ids),
      first, count, vertices) :
    tsne_compact_ids_valid(reinterpret_cast<const std::uint32_t*>(ids),
      first, count, vertices);
  if (!valid)
    Rcpp::stop("Invalid or repeated compact t-SNE neighbor ID.");
  const auto length = static_cast<R_xlen_t>(items);
  Rcpp::NumericVector from(length), to(length);
  Rcpp::NumericVector weight(length, 1.0 / (2.0 * vertices *
                                          kTsneCompactDegree));
  for (R_xlen_t i = 0; i < length; ++i) {
    from[i] = static_cast<double>(start + i / kTsneCompactDegree);
    const auto* item = ids + i * width;
    to[i] = static_cast<double>(width == 8 ? read_u64(item) : read_u32(item));
  }
  return List::create(Rcpp::Named("from") = from,
    Rcpp::Named("to") = to, Rcpp::Named("weight") = weight);
}

// [[Rcpp::export]]
List massive_read_graph_edges_cpp(std::string indices_path,
                                  std::string distances_path,
                                  double n_vertices, int k,
                                  std::string access, double first_row,
                                  int count, double max_bytes,
                                  std::string kind,
                                  SEXP corrections = R_NilValue) {
  return with_fixed_knn_source(indices_path, distances_path, n_vertices, k,
    access, kind, [&](auto& graph, auto wide) {
      graph.set_corrections(corrections);
      using Wide = decltype(wide);
      const auto first = whole_number(first_row, "first_row");
      if (count < 1 || !std::isfinite(max_bytes) || max_bytes <= 0) {
        Rcpp::stop("Invalid massive graph read count or byte limit.");
      }
      if (first < 1 || first > graph.vertices() ||
          static_cast<std::uint64_t>(count) > graph.vertices() - first + 1) {
        Rcpp::stop("Invalid massive graph row range.");
      }
      const auto items = checked_product(count, k);
      constexpr int bytes_per_edge = Wide::value ? 24 : 20;
      if (static_cast<double>(items) * bytes_per_edge > max_bytes ||
          items > static_cast<std::uint64_t>(R_XLEN_T_MAX)) {
        Rcpp::stop("Massive graph read exceeds its byte limit.");
      }
      Rcpp::NumericVector from(static_cast<R_xlen_t>(items));
      Rcpp::Vector<Wide::value ? REALSXP : INTSXP> to(
        static_cast<R_xlen_t>(items));
      Rcpp::NumericVector distance(static_cast<R_xlen_t>(items));
      graph.visit(first, count,
                  [&](std::uint64_t source, auto target,
                      float value, std::uint64_t row, int col) {
        const auto pos = static_cast<R_xlen_t>(row * k + col);
        from[pos] = static_cast<double>(source);
        if constexpr (Wide::value) to[pos] = static_cast<double>(target);
        else to[pos] = static_cast<int>(target);
        distance[pos] = value;
      });
      if (kind == "weight") {
        return List::create(Rcpp::Named("from") = from,
                            Rcpp::Named("to") = to,
                            Rcpp::Named("weight") = distance);
      }
      return List::create(Rcpp::Named("from") = from,
                          Rcpp::Named("to") = to,
                          Rcpp::Named("distance") = distance);
    }, true);
}

namespace {

template <typename Graph, typename Function>
std::uint64_t spectral_stream_scan(Graph& graph, int chunk_rows,
    Function consume, std::uint64_t first, std::uint64_t last,
    const std::atomic<bool>* stop = nullptr) {
  std::uint64_t max_degree = 0;
  while (first < last && (!stop || !stop->load())) {
    const auto begin = graph.offset(first - 1);
    const auto end = graph.offset(first);
    const auto budget = std::max<std::uint64_t>(65536, end - begin);
    const auto count = std::min<std::uint64_t>(chunk_rows, last - first);
    const auto rows = graph.bounded_rows(first, count, budget);
    max_degree = std::max(max_degree, graph.visit(first, rows, consume, !stop));
    first += rows;
    if (!stop) Rcpp::checkUserInterrupt();
  }
  return max_degree;
}

template <typename Scan>
std::uint64_t spectral_partitions(std::uint64_t count, std::size_t workers,
                                  Scan scan) {
  if (workers == 1) return scan(0, 0, count, nullptr);
  const auto boundary = [&](std::size_t rank) {
    return count / workers * rank + count % workers * rank / workers;
  };
  std::atomic<bool> stop{false};
  std::vector<std::future<std::uint64_t>> tasks;
  tasks.reserve(workers);
  std::uint64_t max_degree = 0;
  try {
    for (std::size_t rank = 0; rank < workers; ++rank) {
      tasks.emplace_back(std::async(std::launch::async, [&, rank]() {
        try {
          const auto first = boundary(rank);
          const auto last = boundary(rank + 1);
          return scan(rank, first, last, &stop);
        } catch (...) {
          stop.store(true);
          throw;
        }
      }));
    }
    for (auto& task : tasks) {
      while (task.wait_for(std::chrono::milliseconds(50)) !=
             std::future_status::ready) {
        Rcpp::checkUserInterrupt();
      }
      max_degree = std::max(max_degree, task.get());
    }
  } catch (...) {
    stop.store(true);
    throw;
  }
  return max_degree;
}

template <typename Graph, typename Function>
std::uint64_t spectral_scan_rows(const std::vector<Graph*>& readers,
    int chunk_rows, Function consume) {
  return spectral_partitions(readers[0]->vertices(), readers.size(),
    [&](auto rank, auto first, auto last, const std::atomic<bool>* stop) {
      return spectral_stream_scan(*readers[rank], chunk_rows, consume,
                                  first + 1, last + 1, stop);
    });
}

#ifdef FASTEMBEDR_HAS_CUDA
struct SpectralCudaCache {
  std::uint64_t rows, edges, tile;
};

double spectral_cuda_fixed(std::uint64_t n, int block) {
  return (8.0 * block + 16.0) * n + kSpectralWorkspace + 4096;
}

template <typename Graph>
SpectralCudaCache spectral_cuda_cache(Graph& graph, int block,
    std::uint64_t max_degree, double available, double host, bool stream) {
  const auto n = graph.vertices();
  const auto edges = graph.edges();
  const double fixed = spectral_cuda_fixed(n, block);
  if (!(available >= fixed))
    Rcpp::stop("CUDA spectral budget cannot hold the device basis.");
  const auto capacity = static_cast<std::uint64_t>(
    std::min<double>(edges, (available - fixed) / 8.0));
  if (capacity == edges) return {n, edges, 0};
  if (!stream || capacity / 2 < max_degree || host / 16.0 < max_degree)
    Rcpp::stop("CUDA spectral budget cannot hold the requested graph blocks.");
  const auto host_cap = static_cast<std::uint64_t>(std::min(host / 16.0,
    static_cast<double>(std::max<std::uint64_t>(1024u * 1024u, max_degree))));
  const auto tile = std::min(host_cap,
    std::max(max_degree, std::min<std::uint64_t>(1024u * 1024u, capacity / 8)));
  std::uint64_t lo = 0, hi = n;
  while (lo < hi) {
    const auto mid = lo + (hi - lo + 1) / 2;
    if (graph.offset(mid) <= capacity - 2 * tile) lo = mid;
    else hi = mid - 1;
  }
  return {lo, graph.offset(lo), tile};
}
constexpr double spectral_packed_host_bytes = 96.0 * 1024 * 1024;
constexpr double spectral_packed_device_bytes = 24.0 * 1024 * 1024;
#endif

template <bool ColumnMajor>
std::uint64_t spectral_basis_offset(std::uint64_t row, int col,
                                    std::uint64_t n, int block) {
  if constexpr (ColumnMajor) return col * n + row;
  return row * block + col;
}

template <bool ColumnMajor, typename Normalize, typename Reference>
double spectral_stream_project(std::vector<double>& q, std::uint64_t n,
                               int block, int first, int last,
                               Normalize normalized, Reference reference) {
  std::array<double, 9> dots{};
  for (std::uint64_t row = 0; row < n; ++row) {
    const double direction = normalized(row);
    for (int col = first; col < last; ++col) {
      dots[col] += q[spectral_basis_offset<ColumnMajor>(row, col, n, block)]
        * direction;
    }
  }
  double norm = 0.0;
  for (std::uint64_t row = 0; row < n; ++row) {
    const double direction = reference(row);
    for (int col = first; col < last; ++col) {
      q[spectral_basis_offset<ColumnMajor>(row, col, n, block)] -=
        dots[col] * direction;
    }
    const double value =
      q[spectral_basis_offset<ColumnMajor>(row, first, n, block)];
    norm += value * value;
  }
  return norm;
}

template <bool ColumnMajor = false>
void spectral_stream_orthogonalize(std::vector<double>& q,
                                   std::uint64_t n, int block,
                                   const std::vector<double>& inv_degree,
                                   double inv_sqrt_volume,
                                   std::mt19937& rng,
                                   SpectralProjection* pool = nullptr,
                                   ParallelExecutor* team = nullptr,
                                   double* pivot = nullptr) {
  SpectralProjection::Pass pass;
  const auto project = [&](int first, int last, auto unit, auto ref) {
    if constexpr (!ColumnMajor) {
      if (pool) return pool->project(pass, q, block, first, last, unit, ref);
    } else if (team) {
      // Preserve every FP64 sum in row order. Normalize the pivot once,
      // then assign each entire remaining column to one worker.
      auto prepare = [&](auto begin, auto end, int) {
        for (auto row = begin; row < end; ++row) pivot[row] = unit(row);
      };
      team->run(n, team->max_threads(), prepare);
      double norm = 0;
      auto reduce = [&](auto begin, auto end, int) {
        for (auto col = begin; col < end; ++col) {
          auto* x = q.data() + (first + col) * n;
          double dot = 0;
          for (std::uint64_t row = 0; row < n; ++row)
            dot += x[row] * pivot[row];
          for (std::uint64_t row = 0; row < n; ++row)
            x[row] -= pivot[row] * dot;
          if (col == 0)
            for (std::uint64_t row = 0; row < n; ++row)
              norm += x[row] * x[row];
        }
      };
      team->run(last - first, team->max_threads(), reduce);
      return norm;
    }
    return spectral_stream_project<ColumnMajor>(
      q, n, block, first, last, unit, ref);
  };
  const auto value = [&](std::uint64_t row, int col) -> double& {
    return q[spectral_basis_offset<ColumnMajor>(row, col, n, block)];
  };
  const auto trivial = [&](std::uint64_t row) {
    const double inv = inv_degree[row];
    return inv > 0.0 ? inv_sqrt_volume / inv : 0.0;
  };
  // Accumulate the next column's norm as each row is projected.
  double norm = project(
    0, block, trivial, trivial);
  std::normal_distribution<double> normal(0.0, 1.0);
  for (int col = 0; col < block; ++col) {
    if (!std::isfinite(norm) || norm <= 1e-20) {
      for (std::uint64_t row = 0; row < n; ++row) {
        value(row, col) = normal(rng);
      }
      pass.next = 0;
      norm = project(col, col + 1, trivial, trivial);
      for (int prior = 0; prior < col; ++prior) {
        const auto reference = [&](std::uint64_t row) {
          return value(row, prior);
        };
        norm = project(
          col, col + 1, reference, reference);
      }
      if (!std::isfinite(norm) || norm <= 1e-20) {
        Rcpp::stop("Streamed spectral basis lost rank.");
      }
    }
    const double scale = 1.0 / std::sqrt(norm);
    const auto entry = [&](std::uint64_t row) -> double& {
      return value(row, col);
    };
    if (col + 1 < block) {
      // The panel sum can be scaled before the next projection.
      norm = project(
        col + 1, block,
        [&](std::uint64_t row) { return entry(row) *= scale; }, entry);
    } else {
      if (pool) {
        pool->scale(entry, scale);
        continue;
      }
      for (std::uint64_t row = 0; row < n; ++row) entry(row) *= scale;
    }
  }
}

std::vector<int> spectral_stream_ritz(std::vector<double>& projected,
                                      std::vector<double>& rotation,
                                      int block) {
  for (int a = 0; a < block; ++a) {
    for (int b = a + 1; b < block; ++b) {
      projected[b * block + a] = projected[a * block + b];
    }
  }
  rotation.assign(static_cast<std::size_t>(block) * block, 0.0);
  for (int col = 0; col < block; ++col) {
    rotation[static_cast<std::size_t>(col) * block + col] = 1.0;
  }
  for (int sweep = 0; sweep < 80; ++sweep) {
    int p = 0;
    int q = 1;
    double largest = 0.0;
    for (int row = 0; row < block; ++row) {
      for (int col = row + 1; col < block; ++col) {
        const double value = std::abs(projected[row * block + col]);
        if (value > largest) {
          largest = value;
          p = row;
          q = col;
        }
      }
    }
    if (largest < 1e-10) break;
    const double app = projected[p * block + p];
    const double aqq = projected[q * block + q];
    const double apq = projected[p * block + q];
    const double tau = (aqq - app) / (2.0 * apq);
    const double t = (tau >= 0.0 ? 1.0 : -1.0) /
      (std::abs(tau) + std::sqrt(1.0 + tau * tau));
    const double cs = 1.0 / std::sqrt(1.0 + t * t);
    const double sn = t * cs;
    for (int row = 0; row < block; ++row) {
      if (row == p || row == q) continue;
      const double rp = projected[row * block + p];
      const double rq = projected[row * block + q];
      projected[row * block + p] = cs * rp - sn * rq;
      projected[p * block + row] = projected[row * block + p];
      projected[row * block + q] = sn * rp + cs * rq;
      projected[q * block + row] = projected[row * block + q];
    }
    projected[p * block + p] = cs * cs * app -
      2.0 * sn * cs * apq + sn * sn * aqq;
    projected[q * block + q] = sn * sn * app +
      2.0 * sn * cs * apq + cs * cs * aqq;
    projected[p * block + q] = 0.0;
    projected[q * block + p] = 0.0;
    for (int row = 0; row < block; ++row) {
      const double rp = rotation[row * block + p];
      const double rq = rotation[row * block + q];
      rotation[row * block + p] = cs * rp - sn * rq;
      rotation[row * block + q] = sn * rp + cs * rq;
    }
  }
  std::vector<int> order(block);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return projected[a * block + a] > projected[b * block + b];
  });
  return order;
}

struct SpectralRows {
  const double* values;
  std::uint64_t row_stride;
  std::uint64_t column_stride;
};

double spectral_layout_coordinate(SpectralRows rows, std::uint64_t row,
    int eigen_col,
    const std::vector<double>& rotation, int block) {
  double value = 0.0;
  const auto* values = rows.values + row * rows.row_stride;
  for (int basis = 0; basis < block; ++basis)
    value += values[basis * rows.column_stride] *
      rotation[basis * block + eigen_col];
  return value;
}

template <typename BasisRows>
double spectral_layout_scale(std::uint64_t n, int n_components, int block,
    int chunk_rows, const BasisRows& basis_rows,
    const std::vector<int>& order, const std::vector<double>& rotation,
    std::vector<double>& mean) {
  std::vector<double> minimum(n_components, std::numeric_limits<double>::max());
  std::vector<double> maximum(n_components,
    -std::numeric_limits<double>::max());
  for (std::uint64_t first = 0; first < n;) {
    const auto rows = std::min<std::uint64_t>(chunk_rows, n - first);
    const auto basis = basis_rows(first, rows);
    for (std::uint64_t row = 0; row < rows; ++row) {
      for (int col = 0; col < n_components; ++col) {
        const auto value = spectral_layout_coordinate(basis, row, order[col],
          rotation, block);
        if (!std::isfinite(value)) Rcpp::stop("Spectral basis is nonfinite.");
        mean[col] += value;
        minimum[col] = std::min(minimum[col], value);
        maximum[col] = std::max(maximum[col], value);
      }
    }
    first += rows;
    Rcpp::checkUserInterrupt();
  }
  double max_abs = 0.0;
  for (int col = 0; col < n_components; ++col) {
    mean[col] /= static_cast<double>(n);
    max_abs = std::max({max_abs, maximum[col] - mean[col],
      mean[col] - minimum[col]});
  }
  if (!std::isfinite(max_abs) || max_abs <= 0.0) {
    Rcpp::stop("Streamed spectral initialization collapsed.");
  }
  return 10.0 / max_abs;
}

void spectral_layout_block(SpectralRows basis, std::uint64_t rows,
    int n_components, int block, const std::vector<int>& order,
    const std::vector<double>& rotation, const std::vector<double>& mean,
    double scale, std::normal_distribution<double>& jitter,
    std::mt19937& rng, float* target) {
  for (std::uint64_t row = 0; row < rows; ++row) {
    for (int col = 0; col < n_components; ++col) {
      const double value = (spectral_layout_coordinate(basis, row,
        order[col], rotation, block) - mean[col]) * scale + jitter(rng);
      if (!std::isfinite(value) ||
          std::abs(value) > std::numeric_limits<float>::max())
        Rcpp::stop("Streamed spectral coordinate is invalid.");
      target[row * n_components + col] = static_cast<float>(value);
    }
  }
}

template<class Scan>
std::vector<float> massive_umap_spectral_fit(std::uint64_t n,
    int dimensions, int block, int seed, int chunk_rows, int products,
    int workers, const Scan& scan) {
  std::mt19937 rng(static_cast<std::uint32_t>(seed));
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<double> q(checked_product(n, block));
  std::vector<double> projected(block * block, 0.0);
  const auto interrupt = [] { Rcpp::checkUserInterrupt(); };
  {
    std::vector<double> inv_degree(n, 0.0);
    std::vector<double> product(checked_product(n, products));
    scan([&](auto a, auto b, float weight) {
      inv_degree[a] += weight;
      inv_degree[b] += weight;
    }, interrupt);
    const double volume = std::accumulate(inv_degree.begin(),
                                          inv_degree.end(), 0.0);
    if (!std::isfinite(volume) || volume <= 0.0)
      Rcpp::stop("Resident spectral graph has no positive edges.");
    for (double& degree : inv_degree)
      degree = degree > 0.0 ? 1.0 / std::sqrt(degree) : 0.0;
    const double inv_sqrt_volume = 1.0 / std::sqrt(volume);

    // Draw the original row-major RNG sequence into column-major storage.
    for (std::uint64_t row = 0; row < n; ++row)
      for (int col = 0; col < block; ++col)
        q[col * n + row] = normal(rng);
    ParallelExecutor team(std::min(workers, block));
    const auto orthogonalize = [&] {
      spectral_stream_orthogonalize<true>(q, n, block, inv_degree,
        inv_sqrt_volume, rng, nullptr, &team, product.data());
    };
    orthogonalize();
    const auto multiply = [&](int col, int count, bool ritz) {
      auto* columns = q.data() + col * n;
      // Interleave columns for both endpoints during the scan. The last
      // (Ritz) pass must leave the full basis in its original order.
      auto interleave = [&](auto begin, auto end, int) {
        for (auto row = begin; row < end; ++row)
          for (int c = 0; c < count; ++c)
            product[row * count + c] =
              std::exchange(columns[c * n + row], 0.0);
      };
      if (!ritz) team.run(n, workers, interleave);
      const auto* src = ritz ? columns : product.data();
      auto* dst = ritz ? product.data() : columns;
      const std::uint64_t step = ritz ? n : 1;
      const int stride = ritz ? 1 : count;
      if (ritz) std::fill_n(dst, n * count, 0.0);
      scan([&](std::uint64_t a, std::uint64_t b, float weight) {
        const double ab = weight * inv_degree[a] * inv_degree[b];
        const double ba = weight * inv_degree[b] * inv_degree[a];
        if (count == 8 && !ritz) {
          // Expose the complete 2D panel to the vectorizer. Arithmetic
          // within each individual column stays in edge order.
          for (int c = 0; c < 8; ++c) {
            dst[a * 8 + c] += ab * src[b * 8 + c];
            dst[b * 8 + c] += ba * src[a * 8 + c];
          }
        } else {
          for (int c = 0; c < count; ++c) {
            dst[a * count + c] += ab * src[b * stride + c * step];
            dst[b * count + c] += ba * src[a * stride + c * step];
          }
        }
      }, interrupt);
      if (ritz) return;
      auto restore = [&](auto begin, auto end, int) {
        for (auto row = begin; row < end; ++row)
          for (int c = 0; c < count; ++c)
            product[c * n + row] = columns[row * count + c];
      };
      team.run(n, workers, restore);
      if (count == block) {
        q.swap(product);
      } else {
        auto copy = [&](auto begin, auto end, int) {
          std::copy_n(product.data() + begin, end - begin, columns + begin);
        };
        team.run(n * count, workers, copy);
      }
    };
    for (int iter = 0; iter < kResidentSpectralIterations; ++iter) {
      for (int col = 0; col < block; col += products)
        multiply(col, std::min(products, block - col), false);
      orthogonalize();
    }
    for (int b = 0; b < block; b += products) {
      const int count = std::min(products, block - b);
      multiply(b, count, true);
      for (std::uint64_t row = 0; row < n; ++row)
        for (int c = 0; c < count; ++c)
          for (int a = 0; a <= b + c; ++a)
            projected[a * block + b + c] +=
              q[a * n + row] * product[row * count + c];
    }
  }
  std::vector<double> rotation;
  const auto order = spectral_stream_ritz(projected, rotation, block);
  const auto basis_rows = [&](std::uint64_t first, std::uint64_t) {
    return SpectralRows{q.data() + first, 1, n};
  };
  std::vector<double> mean(dimensions, 0.0);
  const double scale = spectral_layout_scale(n, dimensions, block,
    chunk_rows, basis_rows, order, rotation, mean);
  std::vector<float> layout(checked_product(n, dimensions));
  std::normal_distribution<double> jitter(0.0, 1e-4);
  for (std::uint64_t first = 0; first < n;) {
    const auto rows = std::min<std::uint64_t>(chunk_rows, n - first);
    spectral_layout_block(basis_rows(first, rows), rows, dimensions, block,
      order, rotation, mean, scale, jitter, rng,
      layout.data() + first * dimensions);
    first += rows;
    interrupt();
  }
  return layout;
}

template<class Vertex>
ResidentSpectral massive_umap_resident_spectral(
    resident_umap::ResidentPairsT<Vertex>& graph, int dimensions, int block,
    int seed, int chunk_rows, int workers, double memory_limit) {
  using Clock = std::chrono::steady_clock;
  const auto n = graph.vertices();
  ResidentSpectral result;
  if (graph.weighted_words_inline()) {
    const resident_umap::SpectralTiles shape(graph, workers);
    workers = static_cast<int>(std::min<std::uint64_t>(
      std::min(workers, 40), (shape.tiles + 1) / 2));
    const auto cap_peak = [&](int products) {
      return shape.peak(block, products, dimensions, kResidentUmapReserve);
    };
    if (workers > 1 && cap_peak(1) <= memory_limit) {
      result.workers = workers;
      // Use the fewest passes that fit, then the narrowest scratch panel
      // giving that pass count. Eight columns in two passes need only four.
      int width = block;
      while (width > 1 && cap_peak(width) > memory_limit) --width;
      const int passes = (block + width - 1) / width;
      result.products = (block + passes - 1) / passes;
      result.peak_bytes = cap_peak(result.products);
      const auto convert_start = Clock::now();
      const auto interrupt = [] { Rcpp::checkUserInterrupt(); };
      resident_umap::TiledWeights<Vertex> tiled(
        shape, graph.move_weighted(), interrupt);
      result.reformat_seconds =
        std::chrono::duration<double>(Clock::now() - convert_start).count();
      result.layout = massive_umap_spectral_fit(n, dimensions, block, seed,
        chunk_rows, result.products, workers,
        [&](const auto& apply, const auto& stop) {
          tiled.visit(workers, apply, stop);
        });
      const auto restore_start = Clock::now();
      graph.restore_weighted(std::move(tiled).restore(interrupt));
      result.reformat_seconds +=
        std::chrono::duration<double>(Clock::now() - restore_start).count();
      return result;
    }
  }
  result.workers = 1;
  result.products = 1;
  result.peak_bytes = graph.retained_bytes() +
    n * (block + 2) * sizeof(double) + kResidentUmapReserve;
  result.layout = massive_umap_spectral_fit(
    n, dimensions, block, seed, chunk_rows, 1, 1,
    [&](const auto& apply, const auto& stop) {
      graph.visit_weighted(apply, stop);
    });

  return result;
}


#ifdef FASTEMBEDR_HAS_CUDA
int spectral_basis_load(const std::string& path, const std::string& signature,
    int maximum, std::uint64_t count, std::vector<double>& buffer,
    std::mt19937& rng, void* cuda) {
  std::ifstream input(path, std::ios::binary);
  std::string format, source, state;
  std::getline(input, format);
  std::getline(input, source);
  std::getline(input, state);
  int completed = 0;
  unsigned int repairs = 0;
  std::istringstream tokens(state);
  const auto head = input.tellg();
  const bool legacy = format == "cuda-device-basis-1";
  const auto width = legacy ? sizeof(double) : sizeof(float);
  if ((!legacy && format != "cuda-device-basis-2") || source != signature ||
      !(tokens >> completed >> repairs >> rng) ||
      completed < 1 || completed > maximum || head < 0 ||
      std::filesystem::file_size(path) !=
        static_cast<std::uint64_t>(head) + checked_product(count, width)) {
    Rcpp::stop("Invalid or mismatched CUDA spectral checkpoint.");
  }
  fastembedr_massive_spectral_cuda_repairs(cuda, &repairs);
  const auto capacity = buffer.size() * sizeof(double) / width;
  for (std::uint64_t first = 0; first < count;) {
    const auto values = std::min<std::uint64_t>(capacity, count - first);
    input.read(reinterpret_cast<char*>(buffer.data()), values * width);
    if (!input) Rcpp::stop("Cannot read CUDA spectral checkpoint.");
    massive_umap_cuda_check(legacy ?
      fastembedr_massive_spectral_cuda_basis(
        cuda, first, values, buffer.data(), true) :
      fastembedr_massive_spectral_cuda_basis_f32(
        cuda, first, values, buffer.data(), true));
    first += values;
    Rcpp::checkUserInterrupt();
  }
  return completed;
}

void spectral_basis_save(const std::string& path, const std::string& signature,
    int completed, std::uint64_t count, std::vector<double>& buffer,
    const std::mt19937& rng, void* cuda) {
  const auto temporary = path + ".tmp";
  std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
  output << "cuda-device-basis-2" << '\n' << signature << '\n'
         << completed << ' ' << fastembedr_massive_spectral_cuda_repairs(cuda)
         << ' ' << rng << '\n';
  // Store the GPU basis verbatim. Reuse the layout buffer as byte storage.
  const auto capacity = buffer.size() * sizeof(double) / sizeof(float);
  for (std::uint64_t first = 0; first < count;) {
    const auto values = std::min<std::uint64_t>(capacity, count - first);
    massive_umap_cuda_check(fastembedr_massive_spectral_cuda_basis_f32(
      cuda, first, values, buffer.data(), false));
    output.write(reinterpret_cast<const char*>(buffer.data()),
                 values * sizeof(float));
    if (!output) Rcpp::stop("Cannot write CUDA spectral checkpoint.");
    first += values;
    Rcpp::checkUserInterrupt();
  }
  output.close();
  if (!output) Rcpp::stop("Cannot close CUDA spectral checkpoint.");
  std::filesystem::rename(temporary, path);
}
#endif

template <typename Graph, bool Wide, bool Ordered = false>
List massive_spectral_stream(Graph& graph, std::bool_constant<Wide>,
    const std::string& offsets_path, const std::string& indices_path,
    const std::string& weights_path, double n_vertices,
    const std::string& output, int n_components, int spectral_n_iter,
    int seed, int chunk_rows, double memory_limit, bool use_metal,
    bool use_cuda, double device_memory_limit, int cpu_workers,
    bool stream_cuda, const std::string& checkpoint_signature) {
  constexpr bool resident = std::is_same_v<Graph, ResidentSpectralGraph>;
  constexpr std::size_t upload_tile = 4 * 1024 * 1024;
  namespace timing = ordered_stream_timing;
  timing::Ledger* ledger = nullptr;
  double source_bytes = 0.0;
  if constexpr (Ordered) {
    static_assert(!Wide && Graph::index_size() == 4,
      "Ordered spectral initialization requires uint32 target IDs.");
    if (use_metal || cpu_workers != 1 || !offsets_path.empty() ||
        !indices_path.empty() || !weights_path.empty() ||
        (!use_cuda && (stream_cuda || !checkpoint_signature.empty())))
      Rcpp::stop("Invalid ordered spectral source, reader, or accelerator.");
#ifndef FASTEMBEDR_HAS_CUDA
    if (use_cuda) Rcpp::stop("Ordered spectral requires a CUDA build.");
#endif
    source_bytes = static_cast<double>(graph.workspace_bytes());
    ledger = graph.timing();
  }
  const auto n = graph.vertices();
  bool paired = false;
  if constexpr (!Ordered && !resident) {
    paired = graph.paired();
    source_bytes = graph.pair_workspace();
  }
  const int block = spectral_basis_columns(n, n_components);
  if ((n_components != 2 && n_components != 3) ||
      block < n_components || spectral_n_iter < 1 ||
      spectral_n_iter > 1000 || chunk_rows < 1 || cpu_workers < 1 ||
      !std::isfinite(memory_limit) || memory_limit <= 0) {
    Rcpp::stop("Invalid streamed spectral initialization controls.");
  }
  const auto values = checked_product(n, block);
  const auto basis_tile = checked_product(
    std::min<std::uint64_t>(n, chunk_rows), block);
  auto cpu_bytes = (use_cuda ? checked_product(basis_tile, 8) :
    checked_product(values, use_metal ? 8 : 16)) + checked_product(n, 8) +
    checked_product(chunk_rows, n_components * 4) + 16 * 1024 * 1024;
  const double metal_bytes = use_metal ? (paired ? 0.0 : 8.0 * graph.edges()) +
    8.0 * (n + 1) + 4.0 * n + 8.0 * values + 6.0 * 65536 : 0.0;
  const double transfer_bytes =
    4.0 * std::min<std::uint64_t>(values, kSpectralTransferValues);
  const double cuda_host_bytes = use_cuda ?
    transfer_bytes + (resident || Ordered || paired ? 2 : 1) * upload_tile : 0.0;
  double cuda_device_bytes = 0.0;
  // Reserve the same host headroom as CPU optimization before filling the
  // spectral cache. The basis estimate already includes 16 MiB of slack.
  const double runtime = paired && !use_metal && !use_cuda ?
    kResidentUmapReserve - 16. * 1024 * 1024 +
      umap_pairs::cpu_overhead(umap_pairs::live_bytes()) : 0;
  double estimated = cpu_bytes + metal_bytes + cuda_host_bytes + source_bytes +
    runtime + (resident ? 8.0 * n * n_components : 0.0);
  const double device_limit = device_memory_limit == 0 ?
    memory_limit : device_memory_limit;
  // An automatic CUDA limit is bounded by live free device memory below.
  if (estimated > memory_limit || (use_cuda &&
      (std::isnan(device_limit) || device_limit <= 0)) ||
      values > std::numeric_limits<std::size_t>::max() / sizeof(double)) {
    Rcpp::stop("Streamed spectral initialization exceeds RAM budget.");
  }
  const auto checkpoint_path = output + ".basis.chk";
  const bool has_checkpoint = !checkpoint_signature.empty() &&
    std::filesystem::exists(checkpoint_path);
  if (!resident && !has_checkpoint && (std::filesystem::exists(output) ||
      std::filesystem::exists(output + ".part"))) {
    Rcpp::stop("Spectral initialization output already exists.");
  }
  using Clock = std::chrono::steady_clock;
  const auto seconds_since = [](Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
  };
#ifdef FASTEMBEDR_HAS_CUDA
  const auto pair_identity = [&] {
    return std::array<std::string, 3>{graph_file_identity(offsets_path, true),
      graph_file_identity(indices_path, true),
      graph_file_identity(weights_path, true)};
  };
  const auto original = use_cuda && paired ? pair_identity() :
    std::array<std::string, 3>{};
#endif
  const auto degree_started = Clock::now();
  // Each additional reader keeps its own bounded offsets and edge tiles.
  const std::size_t encoded_index_bytes = [&]() {
    if constexpr (Ordered) return Graph::index_size();
    else return graph.stored_index_size();
  }();
  const double reader_bytes = (static_cast<double>(chunk_rows) + 1) * 8 +
    65536.0 * (encoded_index_bytes + sizeof(float)) + 128 * 1024 +
    (paired ? source_bytes - umap_pairs::directory_bytes(n) : 0.);
  const auto rows_per_scan = (n - 1) / chunk_rows + 1;
  const int workers = use_metal && !paired ? 1 :
    static_cast<int>(std::min({static_cast<double>(cpu_workers),
      static_cast<double>(rows_per_scan),
      1 + std::floor((memory_limit - estimated) / reader_bytes)}));
  std::vector<std::unique_ptr<Graph>> additional;
  std::vector<Graph*> readers{&graph};
  if constexpr (!Ordered && !resident) {
    for (int rank = 1; rank < workers; ++rank) {
      additional.push_back(std::make_unique<Graph>(offsets_path,
        indices_path, weights_path, n_vertices, "stream", false,
        paired ? reader_bytes : 0, &graph));
      readers.push_back(additional.back().get());
    }
  }
  double cpu_cache = 0;
  if constexpr (!Ordered && !resident) {
    if (paired && !use_cuda && !use_metal) {
      const auto room = memory_limit - estimated - (workers - 1) * reader_bytes;
      for (int rank = 0; rank < workers; ++rank) {
        cpu_cache += readers[rank]->retain_rows(
          n * rank / workers, n * (rank + 1) / workers,
          (room - cpu_cache) / (workers - rank));
      }
      estimated += cpu_cache;
    }
  }
  std::vector<double> inv_degree(n, 0.0);
  std::mt19937 rng(static_cast<std::uint32_t>(seed));
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<double> basis_buffer(use_cuda ? basis_tile : 0);
  double preload_seconds = 0, scan_transfer_bytes = 0;
#ifdef FASTEMBEDR_HAS_CUDA
  std::unique_ptr<void, decltype(&fastembedr_massive_spectral_cuda_destroy)>
    cuda(nullptr, fastembedr_massive_spectral_cuda_destroy);
  SpectralPairPlan replay;
  bool overlapped = false;
  const auto seed_basis = [&] {
    for (std::uint64_t first = 0; first < values;) {
      const auto count = std::min<std::uint64_t>(basis_buffer.size(),
        values - first);
      for (std::uint64_t i = 0; i < count; ++i) basis_buffer[i] = normal(rng);
      massive_umap_cuda_check(fastembedr_massive_spectral_cuda_basis(
        cuda.get(), first, count, basis_buffer.data(), true));
      first += count;
      Rcpp::checkUserInterrupt();
    }
  };
  const int tile_rows = std::max(chunk_rows, 65536);
  const auto fixed = spectral_cuda_fixed(n, block);
  constexpr double context_bytes = 256.0 * 1024 * 1024;
  const auto context_reserve = std::min(context_bytes, device_limit / 2);
  const auto available = !use_cuda ? 0. :
    std::min(device_limit - context_reserve,
      Rcpp::as<double>(massive_cuda_memory_cpp()["free_bytes"]) -
      context_bytes);
  const auto host_room = [&]() {
    return memory_limit - estimated - (readers.size() - 1) * reader_bytes -
      8.0 * (tile_rows + 1.0);
  };
  // Keep the original GPU-resident CSR when it fits. Otherwise reserve
  // every live reader and both transfer slots before preloading pairs.
  // If a full cache needs the scan workers' space, plan again after they
  // have been released. Partial caches always scan in file order.
  const auto cache_pairs = [&](bool before_scan) {
    if constexpr (!Ordered && !resident && !Wide) {
      if (!paired || !stream_cuda || block < 8 ||
          available >= fixed + 8. * graph.edges()) return;
      const auto host = host_room();
      const double room = umap_pairs::Reader::cache_room(host, memory_limit);
      const double packed_bytes = 4. * graph.edges();
      const auto plan = [&](double bytes) {
        massive_umap_cuda_check(fastembedr_spectral_pair_plan(
          &replay, static_cast<int>(n), graph.edges() / 2,
          available - fixed + 8. * n, bytes));
      };
      if (room > packed_bytes) plan(room - packed_bytes);
      // Up to 16 MiB for transfer slots, never for an optional cache.
      if (!before_scan && !replay.batch)
        plan(std::max(room, std::min(host, 16. * (1 << 20))));
      if (!replay.batch) return;
      auto* owner = graph.pair_reader();
      std::function<void(const std::uint64_t*)> prepare;
      if (before_scan && !has_checkpoint && workers > 1) {
        prepare = [&](const std::uint64_t* words) {
          replay.words = words;
          cuda.reset(fastembedr_massive_spectral_cuda_create(
            static_cast<int>(n), block, 0, 0, replay.batch,
            static_cast<unsigned int>(seed), &replay));
          massive_umap_cuda_check(cuda ? 0 : 1);
          seed_basis();
          // Both pinned slots are live while the degree workers run.
          scan_transfer_bytes = 16. * replay.batch;
          overlapped = true;
        };
      }
      cpu_cache = owner->retain_spectral_pairs(
        replay, std::max(room, 16. * replay.batch), prepare);
      estimated += cpu_cache;
      for (std::size_t i = 1; i < readers.size(); ++i)
        readers[i]->pair_reader()->share_spectral_pairs(*owner);
    }
  };
  double degree_requests = 0;
  if (use_cuda && paired) {
    const auto start = Clock::now();
    cache_pairs(true);
    if (replay.batch) preload_seconds = seconds_since(start);
  }
  const bool preloaded = replay.batch != 0;
#endif
  const auto max_degree = [&] {
#ifdef FASTEMBEDR_HAS_CUDA
    if constexpr (!Ordered && !resident && !Wide) {
      if (use_cuda && paired) {
        const auto tiles = 1 + (n - 1) / umap_pairs::width;
        return spectral_partitions(tiles, readers.size(),
          [&](auto rank, auto first, auto last, const std::atomic<bool>* stop) {
            return readers[rank]->pair_reader()->spectral_degrees(
              first, last, inv_degree.data(), stop);
          });
      }
    }
#endif
    return spectral_scan_rows(readers, chunk_rows,
      [&](std::uint64_t source, std::uint64_t, double weight,
          std::uint64_t) {
        inv_degree[source - 1] += weight;
      });
  }();
  const double volume = std::accumulate(inv_degree.begin(),
                                        inv_degree.end(), 0.0);
  if (!std::isfinite(volume) || volume <= 0.0) {
    Rcpp::stop("Streamed spectral graph has no positive edges.");
  }
  for (double& degree : inv_degree) {
    degree = degree > 0.0 ? 1.0 / std::sqrt(degree) : 0.0;
  }
  const double scan_peak = estimated + scan_transfer_bytes +
    (workers - 1) * reader_bytes;
  if (paired && use_metal) {
    // A full shared decode takes priority over extra workers. For a
    // streaming window keep only the primary reader after the degree scan.
    const int lanes = SpectralProjection::worker_limit(n, cpu_workers);
    const auto room = umap_pairs::process_room(memory_limit - estimated,
      memory_limit) - 8. * graph.edges() - (lanes - 1) * (1 << 20);
    const int extra = std::min<double>(std::min(lanes, workers) - 1,
      std::max(0., std::floor(room / reader_bytes)));
    additional.resize(extra);
    readers.resize(1 + extra);
  }
  if (paired && use_cuda) {
#ifdef FASTEMBEDR_HAS_CUDA
    if constexpr (!Ordered && !resident && !Wide) {
      for (auto* reader : readers)
        degree_requests += reader->pair_reader()->payload_requested();
    }
#endif
    additional.clear();
    readers.resize(1);
  }
  const double degree_seconds = seconds_since(degree_started) - preload_seconds;
  // Metal reads q into its shared input before returning a product.
  // Overwrite q after synchronization and borrow the final float product
  // directly for the Ritz matrix. Only the CPU needs a second double basis.
  std::vector<double> q(use_cuda ? 0 : values), z(use_metal ? 0 : q.size());
  for (double& value : q) value = normal(rng);
  int resumed = 0;
  double checkpoint_seconds = 0.0;
  const double inv_sqrt_volume = 1.0 / std::sqrt(volume);
  std::unique_ptr<SpectralProjection> projection;
  if (use_metal) {
    // The 16 MiB allowance includes the <=144 KiB partial sums.
    // Budget one additional MiB for each extra worker before graph caching.
    const auto room = std::max(0., memory_limit - estimated);
    const auto lanes = std::min<double>(cpu_workers,
      1 + std::floor(room / (1 << 20)));
    projection = std::make_unique<SpectralProjection>(n, int(lanes));
    const auto extra = (projection->workers() - 1) * (1 << 20);
    cpu_bytes += extra;
    estimated += extra;
  }
  double project_seconds = 0.0;
  const auto orthogonalize = [&](std::vector<double>& basis) {
    const auto started = Clock::now();
    spectral_stream_orthogonalize(basis, n, block, inv_degree,
                                   inv_sqrt_volume, rng, projection.get());
    project_seconds += seconds_since(started);
  };
  if (!use_cuda) orthogonalize(q);
  double multiply_seconds = 0.0;
  double metal_owned_bytes = 0.0;
  std::uint64_t metal_window = 0;
  int metal_fill_workers = 1;
  double metal_fill_bytes = 0.;
  double metal_prepare_seconds = 0.0;
#ifdef HAVE_METAL
  std::unique_ptr<void, decltype(&fastembedr_umap_spectral_metal_destroy)>
    device(nullptr, fastembedr_umap_spectral_metal_destroy);
  if (use_metal) {
    const auto started = Clock::now();
    FastembedrMetalReadPairs decode;
    double cache_room = 0.;
    if constexpr (!Ordered && !resident) {
      if (paired) decode = [&](auto first, auto count, void* ids, void* bits) {
        if (count == graph.edges())
          projection->decode(readers, count, ids, bits);
        else
          graph.read_edges(first, count, ids, bits);
      };
    }
    const auto extra = additional.size() * reader_bytes;
    const auto room = memory_limit - cpu_bytes - source_bytes - extra;
    device.reset(fastembedr_umap_spectral_metal_create(
      offsets_path, indices_path, weights_path, static_cast<int>(n), block,
      graph.edges(), inv_degree.data(), room,
      memory_limit, decode, max_degree, metal_window, cache_room));
    metal_owned_bytes = fastembedr_umap_spectral_metal_buffers(device.get());
    if (paired) {
      if (metal_window == graph.edges())
        metal_fill_workers = std::min<int>(readers.size(),
                                            projection->workers());
      additional.clear();
      readers.resize(1);
      estimated = cpu_bytes + source_bytes + metal_owned_bytes +
        8.0 * (n + 1) + 65536;
      metal_fill_bytes = estimated + extra;
      if (metal_fill_bytes > memory_limit)
        Rcpp::stop("Metal shared buffers exceed the memory budget.");
      if constexpr (!Ordered && !resident) {
        if (metal_window < graph.edges() && cache_room > 0.) {
          // Both shared slots and the basis coexist with the replay cache.
          const auto room = std::min(memory_limit - estimated, cache_room);
          const auto held = graph.retain_pairs(0, room, cpu_workers);
          estimated += held;
          cpu_cache = held - graph.pair_decode_workspace();
        }
      }
    }
    metal_prepare_seconds = seconds_since(started);
  }
#endif
  double cuda_prepare_seconds = 0.0;
  std::uint64_t cached_edges = 0, streamed_edges = 0;
#ifdef FASTEMBEDR_HAS_CUDA
  SpectralCudaCache cache{n, graph.edges(), 0};
#ifdef FASTEMBEDR_HAS_ORDERED_SPECTRAL
  fer_a2_cuda::FeedTiming packed_stats;
#endif
  std::unique_ptr<GraphFile> tail_ids, tail_weights;
  if (use_cuda) {
    const auto started = Clock::now();
    if (!replay.batch) cache_pairs(false);
    const auto host = host_room();
    if constexpr (!Wide) {
      if (replay.batch)
        cache = {0, 0, static_cast<std::uint64_t>(replay.batch)};
      else
        cache = spectral_cuda_cache(graph, block, max_degree,
          available, host, stream_cuda);
    }
    if constexpr (Ordered) {
      if (cache.tile) {
        cache = spectral_cuda_cache(graph, block, max_degree,
          available - spectral_packed_device_bytes,
          host - spectral_packed_host_bytes, stream_cuda);
        estimated += spectral_packed_host_bytes;
      } else if (graph.prefetch_enabled() || graph.tail_ceiling()) {
        Rcpp::stop("Ordered tail cache and prefetch need a streamed tail.");
      }
    }
    estimated += 16.0 * cache.tile +
      (cache.tile ? 8.0 * (tile_rows + 1.0) : 0.0);
    cached_edges = replay.batch ? 2 * replay.cached : cache.edges;
    streamed_edges = graph.edges() - cached_edges;
    cuda_device_bytes = replay.batch ? fixed - 8. * n + replay.bytes :
      fixed + (Ordered && cache.tile ? spectral_packed_device_bytes : 0.0) +
      8.0 * (cache.edges + 2 * cache.tile);
    if (paired && pair_identity() != original)
      Rcpp::stop("Reciprocal graph changed during spectral preparation.");
    if (!overlapped) {
      cuda.reset(fastembedr_massive_spectral_cuda_create(
        static_cast<int>(n), block, static_cast<int>(cache.rows),
        cache.edges, cache.tile, static_cast<unsigned int>(seed),
        replay.batch ? &replay : nullptr));
      massive_umap_cuda_check(cuda ? 0 : 1);
    }
    massive_umap_cuda_check(fastembedr_spectral_cuda_degrees(
      cuda.get(), inv_degree.data(), inv_sqrt_volume));
    if constexpr (Ordered) {
#ifdef FASTEMBEDR_HAS_ORDERED_SPECTRAL
      if (cache.tile)
        massive_umap_cuda_check(
          fastembedr_massive_spectral_cuda_packed_enable(cuda.get()));
#endif
      spectral_ordered::upload_prefix(graph, cache.edges,
        [&](int field, std::uint64_t offset, std::uint64_t bytes,
            const void* payload) {
          massive_umap_cuda_check(fastembedr_massive_spectral_cuda_upload(
            cuda.get(), field, offset, bytes, payload));
        }, [] { Rcpp::checkUserInterrupt(); });
      if (graph.tail_ceiling() && streamed_edges) {
        const auto reserve = std::max(256.0 * 1024 * 1024, memory_limit / 20);
        const auto room = std::max(0.0, memory_limit - estimated - reserve);
        const auto cache_budget = static_cast<std::uint64_t>(
          std::min<double>(room, graph.tail_ceiling()));
        estimated += graph.retain_tail(cached_edges, cache_budget);
      }
    } else if (paired || resident) {
      // The pair path manages its own directory and device prefix.
      if (!replay.batch) {
        spectral_ordered::upload_prefix(graph, cache.edges,
          [&](int field, std::uint64_t offset, std::uint64_t bytes,
              const void* payload) {
            massive_umap_cuda_check(fastembedr_massive_spectral_cuda_upload(
              cuda.get(), field, offset, bytes, payload));
          }, [] { Rcpp::checkUserInterrupt(); });
      }
    } else {
      const std::array<std::string, 3> paths{
        offsets_path, indices_path, weights_path};
      const std::array<std::uint64_t, 3> sizes{
        checked_product(n + 1, 8), checked_product(graph.edges(), 4),
        checked_product(graph.edges(), 4)};
      for (int field = 0; field < 3; ++field) {
        GraphFile payload(paths[field], sizes[field], "stream");
        const auto upload_bytes = field == 0 ? sizes[field] : 4 * cache.edges;
        for (std::uint64_t offset = 0; offset < upload_bytes;) {
          const auto bytes = std::min<std::uint64_t>(
            upload_tile, upload_bytes - offset);
          massive_umap_cuda_check(fastembedr_massive_spectral_cuda_upload(
            cuda.get(), field, offset, bytes, payload.read(offset, bytes)));
          offset += bytes;
          Rcpp::checkUserInterrupt();
        }
      }
      if (streamed_edges) {
        tail_ids = std::make_unique<GraphFile>(paths[1], sizes[1], "stream");
        tail_weights = std::make_unique<GraphFile>(
          paths[2], sizes[2], "stream");
      }
    }
    if (has_checkpoint) {
      resumed = spectral_basis_load(checkpoint_path, checkpoint_signature,
        spectral_n_iter, values, basis_buffer, rng, cuda.get());
      if (std::filesystem::exists(output) ||
          std::filesystem::exists(output + ".part")) {
        if (resumed != spectral_n_iter)
          Rcpp::stop("Spectral output does not match its basis checkpoint.");
        std::filesystem::remove(output);
        std::filesystem::remove(output + ".part");
      }
    } else {
      if (!overlapped) seed_basis();
      const auto normalize = Clock::now();
      massive_umap_cuda_check(fastembedr_massive_spectral_cuda_orthogonalize(
        cuda.get(), false));
      project_seconds += seconds_since(normalize);
    }
    // CUDA has synchronized the degree upload and initialized its basis.
    // Discard the host degrees before sizing the optional replay buffers.
    std::vector<double>().swap(inv_degree);
    if constexpr (!Ordered && !resident) {
      if (paired && streamed_edges && !replay.batch) {
        const auto held = graph.retain_pairs(cache.edges,
          memory_limit - estimated, cpu_workers, memory_limit);
        estimated += held;
        cpu_cache = held - graph.pair_decode_workspace();
      }
    }
    cuda_prepare_seconds = seconds_since(started) + preload_seconds -
      project_seconds;
  }
#else
  (void)max_degree;
#endif
  const float* metal_product = nullptr;
  auto multiply = [&](const std::vector<double>& input,
                      std::vector<double>& result) {
    const auto started = Clock::now();
#ifdef HAVE_METAL
    if (device) {
      metal_product = fastembedr_umap_spectral_metal_multiply(
        device.get(), input.data(), *projection);
      if (!result.empty())
        projection->transfer(metal_product, result.data(), block);
      multiply_seconds += seconds_since(started);
      return;
    }
#endif
#ifdef FASTEMBEDR_HAS_CUDA
    if (cuda) {
#ifdef FASTEMBEDR_HAS_ORDERED_SPECTRAL
      if constexpr (Ordered) {
        if (cache.tile) {
          ++packed_stats.products;
          fer_a2_cuda::feed_product(graph, cuda.get(), cache.rows, cache.edges,
            cache.tile, tile_rows, packed_stats);
          multiply_seconds += seconds_since(started);
          Rcpp::checkUserInterrupt();
          return;
        }
      }
#endif
      massive_umap_cuda_check(timing::measure(ledger, timing::Step::begin,
        [&] { return fastembedr_massive_spectral_cuda_begin(cuda.get()); }));
      if constexpr (!Ordered) {
        for (std::uint64_t pos = 0; pos < replay.total; pos += replay.batch) {
          massive_umap_cuda_check(fastembedr_spectral_pair_step(
            cuda.get(), pos));
          Rcpp::checkUserInterrupt();
        }
        auto origin = cache.edges;
        for (auto first = replay.batch ? n : cache.rows; first < n;) {
          const auto [rows, end] = timing::measure(ledger,
            timing::Step::row_plan, [&] {
              const auto count = graph.bounded_rows(first + 1, tile_rows,
                                                    cache.tile);
              return std::make_pair(count, graph.offset(first + count));
            });
          const auto bytes = checked_product(end - origin, 4);
          void* ids = nullptr;
          void* weights = nullptr;
          massive_umap_cuda_check(timing::measure(ledger,
            timing::Step::slot_wait, [&] {
              return fastembedr_massive_spectral_cuda_tile_buffers(
                cuda.get(), &ids, &weights);
            }));
          if (paired || resident)
            graph.read_edges(origin, end - origin, ids, weights);
          else {
            tail_ids->read_into(4 * origin, bytes, ids);
            tail_weights->read_into(4 * origin, bytes, weights);
          }
          massive_umap_cuda_check(timing::measure(ledger, timing::Step::enqueue,
            [&] { return fastembedr_massive_spectral_cuda_tile(cuda.get(),
              static_cast<int>(first), static_cast<int>(rows),
              origin, end - origin); }));
          first += rows;
          origin = end;
          Rcpp::checkUserInterrupt();
        }
      }
      massive_umap_cuda_check(timing::measure(ledger, timing::Step::drain,
        [&] { return fastembedr_massive_spectral_cuda_end(cuda.get()); }));
      if (replay.refill && pair_identity() != original)
        Rcpp::stop("Reciprocal graph changed during spectral replay.");
      multiply_seconds += seconds_since(started);
      Rcpp::checkUserInterrupt();
      return;
    }
#endif
    std::fill(result.begin(), result.end(), 0.0);
    spectral_scan_rows(readers, chunk_rows,
      [&](std::uint64_t source, std::uint64_t target, double weight,
          std::uint64_t) {
        const auto row = source - 1;
        const auto neighbor = target - 1;
        const double scaled = weight * inv_degree[row] *
          inv_degree[neighbor];
        for (int col = 0; col < block; ++col) {
          result[row * block + col] +=
            scaled * input[neighbor * block + col];
        }
      });
    multiply_seconds += seconds_since(started);
  };
  const auto profile_before = ledger ? ledger->snapshot() : timing::Snapshot{};
  for (int iter = resumed; iter < spectral_n_iter; ++iter) {
    if (use_metal) {
      multiply(q, q);
      orthogonalize(q);
      continue;
    }
    multiply(q, z);
#ifdef FASTEMBEDR_HAS_CUDA
    if (cuda) {
      const auto started = Clock::now();
      massive_umap_cuda_check(fastembedr_massive_spectral_cuda_orthogonalize(
        cuda.get(), true));
      project_seconds += seconds_since(started);
      const int completed = iter + 1;
      if (!checkpoint_signature.empty() &&
          (completed % 5 == 0 || completed == spectral_n_iter)) {
        const auto saving = Clock::now();
        spectral_basis_save(checkpoint_path, checkpoint_signature, completed,
                            values, basis_buffer, rng, cuda.get());
        checkpoint_seconds += seconds_since(saving);
      }
      continue;
    }
#endif
    orthogonalize(z);
    q.swap(z);
  }
  multiply(q, z);
  const auto profile_after = ledger ? ledger->snapshot() : timing::Snapshot{};
  const auto ritz_started = Clock::now();
  std::vector<double> projected(block * block, 0.0);
#ifdef FASTEMBEDR_HAS_CUDA
  if (cuda) {
    massive_umap_cuda_check(fastembedr_massive_spectral_cuda_ritz(
      cuda.get(), projected.data()));
  } else
#endif
  {
    const auto accumulate = [&](const auto* product) {
      for (std::uint64_t row = 0; row < n; ++row) {
        const auto offset = row * block;
        for (int a = 0; a < block; ++a) {
          if (!std::isfinite(product[offset + a]))
            Rcpp::stop("Invalid spectral product in Ritz projection.");
          for (int b = a; b < block; ++b)
            projected[a * block + b] +=
              q[offset + a] * product[offset + b];
        }
      }
    };
    if (metal_product) accumulate(metal_product);
    else accumulate(z.data());
  }
  std::vector<double> rotation;
  const auto order = spectral_stream_ritz(projected, rotation, block);
  const auto basis_rows = [&](std::uint64_t first, std::uint64_t rows) {
#ifdef FASTEMBEDR_HAS_CUDA
    if (cuda) {
      massive_umap_cuda_check(fastembedr_massive_spectral_cuda_basis(
        cuda.get(), first * block, rows * block, basis_buffer.data(), false));
      return SpectralRows{basis_buffer.data(),
        static_cast<std::uint64_t>(block), 1};
    }
#else
    (void)rows;
#endif
    return SpectralRows{q.data() + first * block,
      static_cast<std::uint64_t>(block), 1};
  };
  std::vector<double> mean(n_components, 0.0);
  const double scale = spectral_layout_scale(n, n_components, block,
    chunk_rows, basis_rows, order, rotation, mean);
  const double ritz_seconds = seconds_since(ritz_started);
  const auto write_started = Clock::now();
  std::unique_ptr<Float32Sink> sink;
  Rcpp::NumericMatrix layout;
  if constexpr (resident)
    layout = Rcpp::NumericMatrix(static_cast<int>(n), n_components);
  else
    sink = std::make_unique<Float32Sink>(output);
  std::normal_distribution<double> jitter(0.0, 1e-4);
  std::vector<float> buffer(checked_product(chunk_rows, n_components));
  for (std::uint64_t first = 0; first < n;) {
    const auto rows = std::min<std::uint64_t>(chunk_rows, n - first);
    spectral_layout_block(basis_rows(first, rows), rows, n_components, block,
      order, rotation, mean, scale, jitter, rng, buffer.data());
    if constexpr (resident) {
      for (int d = 0; d < n_components; ++d)
        for (std::uint64_t i = 0; i < rows; ++i)
          layout.begin()[d * n + first + i] = buffer[i * n_components + d];
    } else {
      sink->append(buffer.data(), rows * n_components);
    }
    first += rows;
    Rcpp::checkUserInterrupt();
  }
  if (sink) sink->finish(checked_product(n, n_components * 4));
  Rcpp::NumericVector stage_seconds = Rcpp::NumericVector::create(
    Rcpp::Named("degree_scan") = degree_seconds,
    Rcpp::Named("metal_prepare") = metal_prepare_seconds,
    Rcpp::Named("graph_multiply") = multiply_seconds,
    Rcpp::Named("orthogonalization") = project_seconds,
    Rcpp::Named("ritz_projection") = ritz_seconds,
    Rcpp::Named("layout_write") = seconds_since(write_started));
  if (use_cuda) stage_seconds.push_back(cuda_prepare_seconds, "cuda_prepare");
  if (!checkpoint_signature.empty())
    stage_seconds.push_back(checkpoint_seconds, "checkpoint_write");
  const auto graph_passes = spectral_n_iter - resumed + 2;
  auto result = List::create(
    Rcpp::Named("backend_used") = (use_metal ? "native_metal_mapped_spectral" :
      streamed_edges ? "native_cuda_partially_cached_spectral" :
      use_cuda ? "native_cuda_cached_spectral" : "native_cpu_streamed_spectral"),
    Rcpp::Named("n_vertices") = static_cast<double>(n),
    Rcpp::Named("dimensions") = n_components,
    Rcpp::Named("index_dtype") =
      encoded_index_bytes == 8 ? "uint64" : "uint32",
    Rcpp::Named("iterations") = spectral_n_iter,
    Rcpp::Named("resumed_iterations") = resumed,
    Rcpp::Named("graph_passes") = graph_passes,
    Rcpp::Named("cpu_graph_passes") = use_metal ? 1 :
      streamed_edges ? 1 : use_cuda ? 2 : graph_passes,
    Rcpp::Named("reciprocal_graph") = paired,
    Rcpp::Named("cpu_graph_workers") = workers,
    Rcpp::Named("cpu_graph_cache_bytes") = cpu_cache,
    Rcpp::Named("graph_access") = use_metal ? "read_only_mmap" :
      streamed_edges ? "device_cached_and_streamed" :
      use_cuda ? "device_cached" : "stream",
    Rcpp::Named("basis_residency") = use_cuda ? "cuda" : "host",
    Rcpp::Named("cuda_streaming_slots") = streamed_edges ? 2 : 0,
    Rcpp::Named("multiply_precision") = use_metal || use_cuda ?
      "float32" : "float64",
    Rcpp::Named("cuda_workspace_estimate_bytes") = cuda_device_bytes,
    Rcpp::Named("cuda_cached_edges") = static_cast<double>(cached_edges),
    Rcpp::Named("cuda_streamed_edges_per_multiply") =
      static_cast<double>(streamed_edges),
    Rcpp::Named("metal_owned_workspace_bytes") = metal_owned_bytes,
    Rcpp::Named("memory_bytes_estimate") =
      std::max({scan_peak, metal_fill_bytes,
        estimated + (readers.size() - 1) * reader_bytes}),
    Rcpp::Named("stage_seconds") = stage_seconds,
    Rcpp::Named("output") = output);
  if constexpr (!Ordered && !resident) {
    if (paired && ((use_cuda && streamed_edges) ||
        (use_metal && metal_window < graph.edges()))) graph.pair_stats(result);
  }
#ifdef FASTEMBEDR_HAS_CUDA
  if (replay.batch) {
    if constexpr (!Ordered && !resident) {
      if (!streamed_edges) graph.pair_stats(result);
    }
    // The first product fills the device prefix. Subsequent products
    // read only the uncached tail. Logical reads exclude the degree scan.
    const auto file_bytes = replay.refill ?
      4. * streamed_edges - cpu_cache : 0.;
    result["cpu_graph_passes"] = file_bytes ? graph_passes : 2;
    result["graph_access"] = replay.refill ? "cuda_reciprocal_stream" :
      "cuda_reciprocal_single_pass";
    result["pair_packed_bytes"] = cpu_cache;
    result["cuda_pair_file_bytes_per_multiply"] = file_bytes;
    result["cuda_pair_upload_bytes"] = 4. * graph.edges() +
      (graph_passes - 2) * 4. * streamed_edges;
    result["cuda_pair_file_bytes"] =
      4. * graph.edges() + (graph_passes - 2) * file_bytes;
    result["cuda_pair_sort_key_bytes"] = 8;
    result["cuda_pair_batch"] = replay.batch;
    result["cuda_pair_sort_bytes"] = static_cast<double>(replay.scratch);
    result["cuda_pair_bytes_per_multiply"] = 4. * streamed_edges;
    // The two host passes are cache population and degree calculation.
    // A preloaded degree scan reads RAM only. Stream byte requests are
    // distinct from physical SSD reads, which the runner measures.
    result["cuda_pair_degree_scan"] = "direct_weighted_tiles";
    result["cuda_pair_preloaded"] = preloaded;
    result["cuda_basis_preload_overlap"] = overlapped;
    result["cuda_pair_degree_requested_bytes"] = degree_requests;
    result["cuda_pair_total_requested_bytes"] = degree_requests +
      4. * graph.edges() + (graph_passes - 2) * file_bytes;
    result["cuda_pair_preload_seconds"] = preload_seconds;
    result["cuda_pair_directory_bytes"] = 8. * (replay.cells + 1);
  }
#endif
  if constexpr (resident) {
    result["layout"] = layout;
    result["output"] = R_NilValue;
  }
  if (projection) {
    result["metal_projection_workers"] = projection->workers();
    result["metal_host_basis_bytes"] = 8. * values;
    result["metal_projection_scratch_bytes"] =
      static_cast<double>(projection->scratch());
  }
  if (use_metal && paired) {
    const bool cached = metal_window == graph.edges();
    result["backend_used"] = "native_metal_paired_spectral";
    result["graph_access"] = cached ? "decoded_shared" : "paired_stream";
    result["metal_window_edges"] = static_cast<double>(metal_window);
    result["metal_edge_slots"] = cached ? 1 : 2;
    result["metal_fill_workers"] = metal_fill_workers;
    result["metal_scaled_weights"] = cached;
    result["cpu_graph_passes"] = cached ? 2 : graph_passes;
  }
  if constexpr (Ordered) {
    result["backend_used"] = use_cuda ? "native_cuda_ordered_spectral" :
      "native_cpu_ordered_spectral";
    result["ordered_graph_source"] = true;
    result["ordered_graph_workspace_bytes"] = source_bytes;
    result["ordered_spectral_decoder"] = streamed_edges ?
      "gpu_packed_tail" : "cached_csr";
#if defined(FASTEMBEDR_HAS_ORDERED_SPECTRAL) && defined(FASTEMBEDR_HAS_CUDA)
    if (cache.tile) {
      result["ordered_stream_packed_cuda"] = packed_stats.to_list(
        cache.rows, cache.tile, streamed_edges, graph.prefetch_enabled(),
        spectral_packed_host_bytes, spectral_packed_device_bytes);
    }
#endif
    if (ledger) {
      constexpr auto steps = static_cast<std::size_t>(timing::Step::count);
      static constexpr std::array<const char*, steps> names{{
        "pread_thread", "decode_thread", "decode_wave_wall",
        "row_prefix_wall", "row_plan_wall", "cuda_slot_wait_wall",
        "tile_feed_wall", "cuda_enqueue_wall", "cuda_begin_wall",
        "cuda_drain_wall"
      }};
      Rcpp::List profile;
      for (std::size_t i = 0; i < names.size(); ++i) {
        const auto a = profile_before[i];
        const auto b = profile_after[i];
        profile.push_back(List::create(
          Rcpp::Named("pre_multiply_calls") = static_cast<double>(a.calls),
          Rcpp::Named("pre_multiply_s") = a.nanoseconds * 1e-9,
          Rcpp::Named("multiply_calls") = static_cast<double>(b.calls - a.calls),
          Rcpp::Named("multiply_s") = (b.nanoseconds - a.nanoseconds) * 1e-9),
          names[i]);
      }
      result["ordered_stream_profile"] = profile;
    }
  }
  return result;
}

}  // namespace

#if defined(FASTEMBEDR_HAS_ORDERED_SPECTRAL) && defined(FASTEMBEDR_HAS_CUDA)
#include "ordered_spectral_entry.inc"
#endif

// [[Rcpp::export]]
List resident_cuda_spectral_cpp(SEXP offsets, Rcpp::IntegerVector neighbors,
    SEXP weights, int n_components, int spectral_n_iter, int seed,
    int chunk_rows, double memory_limit, double device_memory_limit) {
#ifdef FASTEMBEDR_HAS_CUDA
  ResidentSpectralGraph graph(offsets, neighbors, weights);
  return massive_spectral_stream(graph, std::false_type{}, "", "", "",
    graph.vertices(), "", n_components, spectral_n_iter, seed, chunk_rows,
    memory_limit, false, true, device_memory_limit, 1, true, "");
#else
  Rcpp::stop("Resident UMAP spectral initialization requires CUDA.");
#endif
}

// [[Rcpp::export]]
List massive_spectral_init_ordered_cpp(std::string path, SEXP descriptor,
    std::string output, SEXP n_components, SEXP spectral_n_iter, SEXP seed,
    SEXP chunk_rows, SEXP memory_limit, SEXP device_memory_limit,
    SEXP decode_workers, SEXP tail_cache_bytes, SEXP direct_io, SEXP prefetch) {
#if defined(FASTEMBEDR_HAS_ORDERED_SPECTRAL) && defined(FASTEMBEDR_HAS_CUDA)
  return run_ordered_spectral(path, descriptor, output, n_components,
    spectral_n_iter, seed, chunk_rows, memory_limit, device_memory_limit,
    decode_workers, tail_cache_bytes, direct_io, prefetch);
#else
  Rcpp::stop(
    "Compressed UMAP spectral initialization needs ordered Linux CUDA.");
#endif
}

// [[Rcpp::export]]
List massive_spectral_init_stream_cpp(std::string offsets_path,
    std::string indices_path, std::string weights_path,
    double n_vertices, std::string output, int n_components,
    int spectral_n_iter, int seed, int chunk_rows,
    double memory_limit, bool use_metal = false, bool use_cuda = false,
    double device_memory_limit = 0, int cpu_workers = 1,
    bool stream_cuda = false, std::string checkpoint_signature = "",
    bool reciprocal = false) {
#ifndef HAVE_METAL
  if (use_metal) Rcpp::stop("Metal UMAP spectral initialization needs Metal.");
#endif
#ifndef FASTEMBEDR_HAS_CUDA
  if (use_cuda) Rcpp::stop("CUDA UMAP spectral initialization needs CUDA.");
#endif
  if (use_metal && use_cuda) {
    Rcpp::stop("Select one UMAP spectral accelerator.");
  }
  if (stream_cuda && !use_cuda) {
    Rcpp::stop("Streamed CUDA spectral initialization needs CUDA.");
  }
  if (!checkpoint_signature.empty() && !use_cuda) {
    Rcpp::stop("Spectral checkpoints require CUDA.");
  }
  if (reciprocal) {
    if (!std::isfinite(memory_limit) || memory_limit <= 0)
      Rcpp::stop("Reciprocal spectral UMAP requires a bounded reader.");
    CsrGraphSource graph(offsets_path, indices_path, weights_path,
                         n_vertices, "stream", false, memory_limit);
    return massive_spectral_stream(graph, std::false_type{}, offsets_path,
      indices_path, weights_path, n_vertices, output, n_components,
      spectral_n_iter, seed, chunk_rows, memory_limit, use_metal, use_cuda,
      device_memory_limit, cpu_workers, stream_cuda, checkpoint_signature);
  }
  return with_csr_source(offsets_path, indices_path, weights_path,
    n_vertices, "stream", [&](auto& graph, auto wide) {
      if (decltype(wide)::value && (use_cuda || use_metal)) {
        Rcpp::stop("Wide CSR UMAP spectral initialization requires CPU.");
      }
      return massive_spectral_stream(graph, wide, offsets_path, indices_path,
        weights_path, n_vertices, output, n_components, spectral_n_iter, seed,
        chunk_rows, memory_limit, use_metal, use_cuda, device_memory_limit,
        cpu_workers, stream_cuda, checkpoint_signature);
    });
}

// [[Rcpp::export]]
List massive_validate_csr_graph_cpp(std::string offsets_path,
                                    std::string indices_path,
                                    std::string weights_path,
                                    double n_vertices) {
  return with_csr_source(offsets_path, indices_path, weights_path,
    n_vertices, "stream", [&](auto& graph, auto) {
      std::uint64_t max_degree = 0;
      for (std::uint64_t first = 1; first <= graph.vertices();) {
        const auto begin = graph.offset(first - 1);
        const auto end = graph.offset(first);
        const auto budget = std::max<std::uint64_t>(65536,
          end >= begin ? end - begin : 0);
        const auto count = graph.bounded_rows(first, 8192, budget);
        max_degree = std::max(max_degree, graph.visit(
          first, count, [](std::uint64_t, auto, double,
                           std::uint64_t) {}));
        first += count;
        Rcpp::checkUserInterrupt();
      }
      return List::create(
        Rcpp::Named("n_vertices") = static_cast<double>(graph.vertices()),
        Rcpp::Named("n_edges") = static_cast<double>(graph.edges()),
        Rcpp::Named("max_degree") = static_cast<double>(max_degree),
        Rcpp::Named("validated") = true
      );
    });
}

// [[Rcpp::export]]
List massive_read_csr_graph_edges_cpp(std::string offsets_path,
                                      std::string indices_path,
                                      std::string weights_path,
                                      double n_vertices,
                                      std::string access,
                                      double first_row, int count,
                                      double max_bytes) {
  return with_csr_source(offsets_path, indices_path, weights_path,
    n_vertices, access, [&](auto& graph, auto wide) {
      using Wide = decltype(wide);
      const auto first = whole_number(first_row, "first_row");
      if (count < 1 || first < 1 || first > graph.vertices() ||
          static_cast<std::uint64_t>(count) > graph.vertices() - first + 1 ||
          !std::isfinite(max_bytes) || max_bytes <= 0) {
        Rcpp::stop("Invalid CSR graph read range or byte limit.");
      }
      const auto begin = graph.offset(first - 1);
      const auto end = graph.offset(first + count - 1);
      if (end < begin || end > graph.edges() ||
          static_cast<double>(end - begin) * (Wide::value ? 24 : 20) > max_bytes ||
          end - begin > static_cast<std::uint64_t>(R_XLEN_T_MAX)) {
        Rcpp::stop("CSR graph read exceeds its byte limit.");
      }
      const auto items = static_cast<R_xlen_t>(end - begin);
      Rcpp::NumericVector from(items);
      Rcpp::Vector<Wide::value ? REALSXP : INTSXP> to(items);
      Rcpp::NumericVector weight(items);
      graph.visit(first, count,
                  [&](std::uint64_t source, auto target,
                      float value, std::uint64_t position) {
        const auto pos = static_cast<R_xlen_t>(position);
        from[pos] = static_cast<double>(source);
        if constexpr (Wide::value) to[pos] = static_cast<double>(target);
        else to[pos] = static_cast<int>(target);
        weight[pos] = value;
      });
      return List::create(Rcpp::Named("from") = from,
                          Rcpp::Named("to") = to,
                          Rcpp::Named("weight") = weight);
    }, true);
}

// [[Rcpp::export]]
List massive_vote_landmarks_cpp(Rcpp::IntegerMatrix indices,
                               NumericMatrix distances,
                               Rcpp::IntegerVector landmark_labels,
                               int n_threads) {
  const int rows = indices.nrow();
  const int k = indices.ncol();
  const int landmarks = landmark_labels.size();
  if (rows < 1 || k < 1 || landmarks < 1 || n_threads < 1 ||
      distances.nrow() != rows || distances.ncol() != k) {
    Rcpp::stop("Invalid landmark vote dimensions or worker count.");
  }
  int communities = 0;
  for (int i = 0; i < landmarks; ++i) {
    const int label = landmark_labels[i];
    if (label < 1 || label > landmarks) {
      Rcpp::stop("Landmark labels must be one-based community IDs.");
    }
    communities = std::max(communities, label);
  }
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < k; ++col) {
      const int id = indices(row, col);
      const double distance = distances(row, col);
      if (id < 1 || id > landmarks || !std::isfinite(distance) ||
          distance < 0) {
        Rcpp::stop("Landmark vote has an invalid neighbor or distance.");
      }
    }
  }
  Rcpp::IntegerVector membership(rows);
  NumericVector confidence(rows);
  parallel_rows(rows, n_threads, [&](std::uint64_t begin,
                                     std::uint64_t end, int) {
    const bool sparse = communities > 65536;
    std::vector<double> dense_votes;
    std::unordered_map<int, double> votes;
    if (sparse) {
      votes.reserve(k);
    } else {
      dense_votes.resize(static_cast<std::size_t>(communities) + 1, 0.0);
    }
    std::vector<int> touched;
    touched.reserve(k);
    for (std::uint64_t row = begin; row < end; ++row) {
      if (sparse) votes.clear();
      touched.clear();
      double total = 0.0;
      for (int col = 0; col < k; ++col) {
        const int label = landmark_labels[indices(row, col) - 1];
        const double weight = 1.0 / (distances(row, col) + 1e-3);
        if (sparse) {
          const auto entry = votes.emplace(label, 0.0);
          if (entry.second) touched.push_back(label);
          entry.first->second += weight;
        } else {
          if (dense_votes[label] == 0.0) touched.push_back(label);
          dense_votes[label] += weight;
        }
        total += weight;
      }
      int best = landmarks;
      double strongest = -1.0;
      for (const int label : touched) {
        const double score = sparse ? votes.at(label) :
          dense_votes[label];
        if (score > strongest ||
            (score == strongest && label < best)) {
          best = label;
          strongest = score;
        }
        if (!sparse) dense_votes[label] = 0.0;
      }
      membership[row] = best;
      confidence[row] = strongest / total;
    }
  });
  return List::create(
    Rcpp::Named("membership") = membership,
    Rcpp::Named("confidence") = confidence
  );
}

// [[Rcpp::export]]
List massive_read_cluster_rows_cpp(std::string labels_path,
                                   std::string confidence_path,
                                   double n_rows,
                                   double first_row,
                                   int count,
                                   double max_bytes) {
  require_little_endian();
  const auto rows = whole_number(n_rows, "n_rows");
  const auto first = whole_number(first_row, "first_row");
  if (count < 1 || first < 1 || first > rows ||
      static_cast<std::uint64_t>(count) > rows - first + 1 ||
      !std::isfinite(max_bytes) || max_bytes < 24.0 * count) {
    Rcpp::stop("Invalid massive cluster row range or byte limit.");
  }
  const auto expected = checked_product(rows, 4);
  const auto offset = checked_product(first - 1, 4);
  if (offset > static_cast<std::uint64_t>(
      std::numeric_limits<std::streamoff>::max())) {
    Rcpp::stop("Massive cluster file offset exceeds stream limits.");
  }
  std::error_code error;
  const auto label_size = std::filesystem::file_size(labels_path, error);
  if (error || label_size != expected) {
    Rcpp::stop("Massive cluster label file size mismatch.");
  }
  const auto confidence_size = std::filesystem::file_size(
    confidence_path, error
  );
  if (error || confidence_size != expected) {
    Rcpp::stop("Massive cluster confidence file size mismatch.");
  }
  std::ifstream label_stream(labels_path, std::ios::binary);
  std::ifstream confidence_stream(confidence_path, std::ios::binary);
  label_stream.seekg(static_cast<std::streamoff>(offset));
  confidence_stream.seekg(static_cast<std::streamoff>(offset));
  std::vector<unsigned char> ids(checked_product(count, 4));
  std::vector<unsigned char> values(checked_product(count, 4));
  label_stream.read(reinterpret_cast<char*>(ids.data()), ids.size());
  confidence_stream.read(reinterpret_cast<char*>(values.data()),
                         values.size());
  if (!label_stream || !confidence_stream) {
    Rcpp::stop("Cannot read massive cluster row range.");
  }
  Rcpp::IntegerVector membership(count);
  NumericVector confidence(count);
  for (int i = 0; i < count; ++i) {
    const auto label = read_u32(ids.data() + 4 * i);
    float value = 0.0f;
    std::memcpy(&value, values.data() + 4 * i, 4);
    if (label < 1 || label > static_cast<std::uint32_t>(
        std::numeric_limits<int>::max()) ||
        !std::isfinite(value) || value < 0 || value > 1) {
      Rcpp::stop("Massive cluster output contains invalid values.");
    }
    membership[i] = static_cast<int>(label);
    confidence[i] = value;
  }
  return List::create(
    Rcpp::Named("membership") = membership,
    Rcpp::Named("confidence") = confidence
  );
}

namespace {

NumericVector pca_streamed_means(MatrixSource& source,
                                  int chunk_rows,
                                  int workers,
                                  bool center,
                                  std::vector<float>& block,
                                  int readers = 1) {
  const auto n = source.nrow();
  const auto p = source.ncol();
  NumericVector means(p);
  if (!center) return means;
  std::vector<std::vector<double>> local_mean(
    workers, std::vector<double>(p, 0)
  );
  ParallelExecutor pool(workers);
  for (std::uint64_t start = 0; start < n; start += chunk_rows) {
    const auto count = std::min<std::uint64_t>(chunk_rows, n - start);
    auto read = [&](std::int64_t begin, std::int64_t end, int) {
      source.read_rows(start + begin, end - begin, block.data() + begin * p);
    };
    pool.run(count, readers, read);
    // Keep the original per-worker summation order, even for a short tail.
    const int active = std::min<std::uint64_t>(count, workers);
    auto sum = [&](std::int64_t, std::int64_t, int worker) {
      const auto begin = count * worker / active;
      const auto end = count * (worker + 1) / active;
      auto& sums = local_mean[worker];
      for (auto row = begin; row < end; ++row) {
        const float* values = block.data() + row * p;
        for (std::uint64_t col = 0; col < p; ++col) {
          sums[col] += values[col];
        }
      }
    };
    pool.run(active, active, sum);
    Rcpp::checkUserInterrupt();
  }
  for (const auto& sums : local_mean) {
    for (std::uint64_t col = 0; col < p; ++col) {
      means[col] += sums[col] / static_cast<double>(n);
    }
  }
  Rcpp::Rcout << "  PCA mean pass: 100%\n";
  return means;
}

void check_massive_pca_source(const MatrixSource& source,
                              int chunk_rows, int n_threads,
                              std::uint64_t max_columns) {
  if (source.nrow() < 2 || source.ncol() > max_columns ||
      chunk_rows < 1 || n_threads < 1) {
    Rcpp::stop("Streamed PCA needs n >= 2, p <= ", max_columns,
               ", and positive chunk rows and threads.");
  }
}

std::vector<double> pca_cross_state(SEXP saved, double completed_rows,
                                    std::uint64_t n, int chunk_rows,
                                    int p, int workers,
                                    SEXP progress, int every,
                                    std::uint64_t& start) {
  start = whole_number(completed_rows, "completed_rows");
  if (start > n || (start != n && start % chunk_rows != 0) ||
      every < 0 || (progress == R_NilValue) != (every == 0) ||
      (start > 0 && (saved == R_NilValue || every == 0))) {
    Rcpp::stop("Invalid PCA covariance checkpoint controls.");
  }
  const auto width = checked_product(p, p);
  const auto length = checked_product(width, workers);
  std::vector<double> cross(length, 0.0);
  if (saved != R_NilValue) {
    NumericMatrix previous(saved);
    if (previous.nrow() != static_cast<int>(width) ||
        previous.ncol() != workers ||
        std::any_of(previous.begin(), previous.end(),
                    [](double x) { return !std::isfinite(x); })) {
      Rcpp::stop("Saved PCA covariance sums are invalid.");
    }
    std::copy(previous.begin(), previous.end(), cross.begin());
  }
  return cross;
}

void pca_cross_checkpoint(SEXP progress, std::uint64_t rows,
                          const std::vector<double>& cross,
                          int p, int workers) {
  if (progress == R_NilValue) return;
  NumericMatrix snapshot(checked_product(p, p), workers);
  std::copy(cross.begin(), cross.end(), snapshot.begin());
  Rcpp::Function callback(progress);
  callback(static_cast<double>(rows), snapshot);
}

}  // namespace

// [[Rcpp::export]]
NumericVector massive_pca_means_cpp(List spec, int chunk_rows,
                                    int n_threads, bool center) {
  auto source = make_source(spec);
  check_massive_pca_source(*source, chunk_rows, n_threads, 2048);
  const int workers = static_cast<int>(std::min<std::uint64_t>(
    n_threads, chunk_rows
  ));
  std::vector<float> block(checked_product(chunk_rows, source->ncol()));
  return pca_streamed_means(*source, chunk_rows, workers, center, block);
}

// [[Rcpp::export]]
NumericMatrix massive_pca_mean_chunk_cpp(List spec, double first,
                                          int rows, int n_threads,
                                          NumericMatrix previous) {
  auto source = make_source(spec);
  check_massive_pca_source(*source, rows, n_threads, 2048);
  if (previous.nrow() != n_threads ||
      previous.ncol() != static_cast<int>(source->ncol()) ||
      std::any_of(previous.begin(), previous.end(),
                  [](double value) { return !std::isfinite(value); })) {
    Rcpp::stop("Invalid saved PCA worker sums.");
  }
  const auto start = whole_number(first, "first");
  if (start < 1 || start > source->nrow() ||
      static_cast<std::uint64_t>(rows) > source->nrow() - start + 1) {
    Rcpp::stop("Invalid PCA mean-pass row range.");
  }
  const auto p = source->ncol();
  std::vector<float> block(checked_product(rows, p));
  source->read_rows(start - 1, rows, block.data());
  NumericMatrix sums = Rcpp::clone(previous);
  parallel_rows(rows, n_threads, [&](std::uint64_t begin,
                                     std::uint64_t end, int worker) {
    for (auto row = begin; row < end; ++row) {
      const float* values = block.data() + row * p;
      for (std::uint64_t col = 0; col < p; ++col) {
        sums(worker, col) += values[col];
      }
    }
  });
  return sums;
}

// [[Rcpp::export]]
List massive_pca_covariance_cpp(List spec,
                                int chunk_rows,
                                int n_threads,
                                bool center,
                                SEXP saved_means = R_NilValue,
                                double completed_rows = 0,
                                SEXP saved_cross = R_NilValue,
                                SEXP progress = R_NilValue,
                                int checkpoint_every = 0) {
  auto source = make_source(spec);
  const auto n = source->nrow();
  const auto p = source->ncol();
  check_massive_pca_source(*source, chunk_rows, n_threads, 1024);
  const int workers = static_cast<int>(std::min<std::uint64_t>(
    n_threads, chunk_rows
  ));
  const auto capacity = checked_product(chunk_rows, p);
  std::vector<float> block(static_cast<std::size_t>(capacity));
  NumericVector means = saved_means == R_NilValue ?
    pca_streamed_means(*source, chunk_rows, workers, center, block) :
    Rcpp::as<NumericVector>(saved_means);
  if (means.size() != static_cast<R_xlen_t>(p) ||
      std::any_of(means.begin(), means.end(),
                  [](double value) { return !std::isfinite(value); })) {
    Rcpp::stop("Saved PCA means are invalid.");
  }
  std::uint64_t first = 0;
  auto local_cross = pca_cross_state(saved_cross, completed_rows, n,
    chunk_rows, p, workers, progress, checkpoint_every, first);
  std::uint64_t blocks = 0;
  for (std::uint64_t start = first; start < n; start += chunk_rows) {
    const auto count = std::min<std::uint64_t>(chunk_rows, n - start);
    source->read_rows(start, count, block.data());
    parallel_rows(count, workers, [&](std::uint64_t begin,
                                      std::uint64_t end, int worker) {
      double* cross = local_cross.data() +
        static_cast<std::size_t>(worker) * p * p;
      for (auto row = begin; row < end; ++row) {
        const float* values = block.data() + row * p;
        for (std::uint64_t col = 0; col < p; ++col) {
          const double value = values[col] - means[col];
          for (std::uint64_t other = col; other < p; ++other) {
            cross[col * p + other] +=
              value * (values[other] - means[other]);
          }
        }
      }
    });
    ++blocks;
    if (checkpoint_every > 0 &&
        (blocks % checkpoint_every == 0 || start + count == n)) {
      pca_cross_checkpoint(progress, start + count, local_cross,
                           p, workers);
    }
    Rcpp::checkUserInterrupt();
  }
  Rcpp::Rcout << "  PCA covariance pass: 100%\n";
  NumericMatrix covariance(p, p);
  for (int worker = 0; worker < workers; ++worker) {
    const double* cross = local_cross.data() +
      static_cast<std::size_t>(worker) * p * p;
    for (std::uint64_t col = 0; col < p; ++col) {
      for (std::uint64_t other = col; other < p; ++other) {
        covariance(col, other) += cross[col * p + other] /
          static_cast<double>(n - 1);
      }
    }
  }
  for (std::uint64_t col = 0; col < p; ++col) {
    for (std::uint64_t other = col + 1; other < p; ++other) {
      covariance(other, col) = covariance(col, other);
    }
  }
  return List::create(Rcpp::Named("center") = means,
                      Rcpp::Named("covariance") = covariance);
}

// [[Rcpp::export]]
List massive_pca_wide_moments_cpp(List spec,
                                  int chunk_rows,
                                  int n_threads,
                                  bool center,
                                  bool scale) {
  auto source = make_source(spec);
  const auto n = source->nrow();
  const auto p = source->ncol();
  if (n < 2 || p <= 1024 ||
      p > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
      chunk_rows < 1 || n_threads < 1) {
    Rcpp::stop("Wide streamed PCA needs n >= 2, p > 1024, "
               "and positive chunk rows and threads.");
  }
  const int workers = std::min(n_threads, chunk_rows);
  std::vector<float> block(checked_product(chunk_rows, p));
  NumericVector means = pca_streamed_means(
    *source, chunk_rows, workers, center, block
  );
  NumericVector deviations(p, 1.0);
  if (scale) {
    std::fill(deviations.begin(), deviations.end(), 0.0);
    std::vector<std::vector<double>> local(
      workers, std::vector<double>(p, 0.0)
    );
    for (std::uint64_t start = 0; start < n; start += chunk_rows) {
      const auto count = std::min<std::uint64_t>(chunk_rows, n - start);
      source->read_rows(start, count, block.data());
      parallel_rows(count, workers, [&](std::uint64_t begin,
                                        std::uint64_t end, int worker) {
        auto& sums = local[worker];
        for (auto row = begin; row < end; ++row) {
          const float* values = block.data() + row * p;
          for (std::uint64_t col = 0; col < p; ++col) {
            const double delta = values[col] - means[col];
            sums[col] += delta * delta;
          }
        }
      });
      Rcpp::checkUserInterrupt();
    }
    for (const auto& sums : local) {
      for (std::uint64_t col = 0; col < p; ++col) {
        deviations[col] += sums[col] / static_cast<double>(n - 1);
      }
    }
    for (std::uint64_t col = 0; col < p; ++col) {
      const double variance = deviations[col];
      if (!std::isfinite(variance) || variance <= 0.0) {
        Rcpp::stop("PCA scaling requires positive column variance.");
      }
      deviations[col] = std::sqrt(variance);
    }
    Rcpp::Rcout << "  PCA scale pass: 100%\n";
  }
  return List::create(Rcpp::Named("center") = means,
                      Rcpp::Named("scale") = deviations);
}

// [[Rcpp::export]]
NumericMatrix massive_pca_wide_action_cpp(List spec,
                                           NumericVector center,
                                           NumericVector scale,
                                           NumericMatrix basis,
                                           int chunk_rows,
                                           int n_threads) {
  auto source = make_source(spec);
  const auto n = source->nrow();
  const auto p = source->ncol();
  const int width = basis.ncol();
  if (n < 2 || p <= 1024 ||
      p > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
      center.size() != static_cast<int>(p) ||
      scale.size() != static_cast<int>(p) ||
      basis.nrow() != static_cast<int>(p) ||
      width < 1 || chunk_rows < 1 || n_threads < 1) {
    Rcpp::stop("Invalid wide streamed PCA sketch dimensions.");
  }
  for (std::uint64_t col = 0; col < p; ++col) {
    if (!std::isfinite(center[col]) || !std::isfinite(scale[col]) ||
        scale[col] <= 0.0) {
      Rcpp::stop("Wide streamed PCA needs finite center and scale.");
    }
  }
  for (double value : basis) {
    if (!std::isfinite(value)) {
      Rcpp::stop("Wide streamed PCA basis must be finite.");
    }
  }
  const int workers = std::min(n_threads, chunk_rows);
  const auto size = checked_product(p, width);
  std::vector<std::vector<double>> local(
    workers, std::vector<double>(size, 0.0)
  );
  std::vector<float> block(checked_product(chunk_rows, p));
  for (std::uint64_t start = 0; start < n; start += chunk_rows) {
    const auto count = std::min<std::uint64_t>(chunk_rows, n - start);
    source->read_rows(start, count, block.data());
    parallel_rows(count, workers, [&](std::uint64_t begin,
                                      std::uint64_t end, int worker) {
      auto& cross = local[worker];
      std::vector<double> values(p), projected(width);
      for (auto row = begin; row < end; ++row) {
        const float* input = block.data() + row * p;
        for (std::uint64_t col = 0; col < p; ++col) {
          values[col] = (input[col] - center[col]) / scale[col];
        }
        for (int component = 0; component < width; ++component) {
          const double* weights = basis.begin() +
            static_cast<std::size_t>(component) * p;
          double sum = 0.0;
          for (std::uint64_t col = 0; col < p; ++col) {
            sum += values[col] * weights[col];
          }
          projected[component] = sum;
        }
        for (int component = 0; component < width; ++component) {
          double* output = cross.data() +
            static_cast<std::size_t>(component) * p;
          for (std::uint64_t col = 0; col < p; ++col) {
            output[col] += values[col] * projected[component];
          }
        }
      }
    });
    Rcpp::checkUserInterrupt();
  }
  NumericMatrix action(p, width);
  for (const auto& cross : local) {
    for (std::size_t i = 0; i < size; ++i) action[i] += cross[i];
  }
  Rcpp::Rcout << "  PCA sketch pass: 100%\n";
  return action;
}

// [[Rcpp::export]]
NumericMatrix massive_pca_wide_action_cuda_cpp(List spec,
                                                NumericVector center,
                                                NumericVector scale,
                                                NumericMatrix basis,
                                                int chunk_rows) {
  auto source = make_source(spec);
  const auto n = source->nrow();
  const auto p = source->ncol();
  const int width = basis.ncol();
  if (n < 2 || p <= 1024 ||
      p > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
      center.size() != static_cast<int>(p) ||
      scale.size() != static_cast<int>(p) ||
      basis.nrow() != static_cast<int>(p) ||
      width < 1 || chunk_rows < 1) {
    Rcpp::stop("Invalid wide CUDA PCA sketch dimensions.");
  }
  std::vector<float> center_float(p), scale_float(p);
  std::vector<float> components(checked_product(p, width));
  for (std::uint64_t col = 0; col < p; ++col) {
    center_float[col] = static_cast<float>(center[col]);
    scale_float[col] = static_cast<float>(scale[col]);
    if (!std::isfinite(center_float[col]) ||
        !std::isfinite(scale_float[col]) || scale_float[col] <= 0) {
      Rcpp::stop("Wide CUDA PCA needs finite center and scale.");
    }
  }
  for (std::size_t i = 0; i < components.size(); ++i) {
    components[i] = static_cast<float>(basis[i]);
    if (!std::isfinite(components[i])) {
      Rcpp::stop("Wide CUDA PCA basis must be finite.");
    }
  }
  using CudaContext = std::unique_ptr<void, decltype(
    &fastembedr_massive_pca_cuda_destroy)>;
  CudaContext context(fastembedr_massive_pca_cuda_create(
    chunk_rows, static_cast<int>(p), width, center_float.data(),
    scale_float.data(), components.data()
  ), fastembedr_massive_pca_cuda_destroy);
  if (!context) Rcpp::stop(fastembedr_massive_pca_cuda_error());
  std::vector<float> block(checked_product(chunk_rows, p));
  std::vector<float> chunk_cross(checked_product(p, width));
  NumericMatrix action(p, width);
  for (std::uint64_t start = 0; start < n; start += chunk_rows) {
    const int count = static_cast<int>(std::min<std::uint64_t>(
      chunk_rows, n - start
    ));
    source->read_rows(start, count, block.data());
    if (fastembedr_massive_pca_cuda_action(
          context.get(), block.data(), count, chunk_cross.data())) {
      Rcpp::stop(fastembedr_massive_pca_cuda_error());
    }
    for (std::size_t i = 0; i < chunk_cross.size(); ++i) {
      action[i] += chunk_cross[i];
    }
    Rcpp::checkUserInterrupt();
  }
  Rcpp::Rcout << "  CUDA PCA sketch pass: 100%\n";
  return action;
}

// [[Rcpp::export]]
List massive_pca_covariance_cuda_cpp(List spec,
                                     int chunk_rows,
                                     int n_threads,
                                     bool center,
                                     SEXP saved_means = R_NilValue,
                                     double completed_rows = 0,
                                     SEXP saved_cross = R_NilValue,
                                     SEXP progress = R_NilValue,
                                     int checkpoint_every = 0,
                                     SEXP devices = R_NilValue) {
  auto source = make_source(spec);
  check_massive_pca_source(*source, chunk_rows, n_threads, 2048);
  const auto n = source->nrow();
  const int p = static_cast<int>(source->ncol());
  const int workers = std::min(n_threads, chunk_rows);
  const bool distributed = devices != R_NilValue;
  if (distributed && (saved_means != R_NilValue || checkpoint_every ||
      saved_cross != R_NilValue || completed_rows != 0)) {
    Rcpp::stop("Ordered CUDA PCA needs a fresh covariance pass.");
  }
  const auto ids = distributed ? Rcpp::as<std::vector<int>>(devices) :
    std::vector<int>();
  const int readers = pca_file_readers(*source, ids.size(), n_threads);
  std::vector<float> block(checked_product(chunk_rows, p));
  NumericVector means = saved_means == R_NilValue ?
    pca_streamed_means(*source, chunk_rows, workers, center, block, readers) :
    Rcpp::as<NumericVector>(saved_means);
  if (means.size() != p ||
      std::any_of(means.begin(), means.end(),
                  [](double value) { return !std::isfinite(value); })) {
    Rcpp::stop("Saved PCA means are invalid.");
  }
  std::vector<float> center_float(p);
  for (int col = 0; col < p; ++col) {
    center_float[col] = static_cast<float>(means[col]);
  }
  std::uint64_t first = 0;
  auto cross = pca_cross_state(saved_cross, completed_rows, n,
    chunk_rows, p, 1, progress, checkpoint_every, first);
  std::uint64_t blocks = 0;
  auto commit = [&](std::uint64_t start, int count,
                    const std::vector<float>& chunk_cross) {
    for (std::size_t i = 0; i < cross.size(); ++i) {
      cross[i] += chunk_cross[i];
    }
    ++blocks;
    if (checkpoint_every > 0 &&
        (blocks % checkpoint_every == 0 || start + count == n)) {
      pca_cross_checkpoint(progress, start + count, cross, p, 1);
    }
    Rcpp::checkUserInterrupt();
  };
  const auto rows = fastembedr::ordered_pca_cuda(*source, first, chunk_rows,
    p, 0, center_float.data(), nullptr, nullptr, ids, block, commit, readers);
  if (Rcpp::as<std::string>(spec["format"]) != "memory_float32")
    Rcpp::Rcout << "  CUDA PCA covariance pass: 100%\n";
  NumericMatrix covariance(p, p);
  for (int col = 0; col < p; ++col) {
    for (int other = col; other < p; ++other) {
      const double value = 0.5 * (
        cross[col * p + other] + cross[other * p + col]
      ) / static_cast<double>(n - 1);
      covariance(col, other) = value;
      covariance(other, col) = value;
    }
  }
  List result = List::create(Rcpp::Named("center") = means,
    Rcpp::Named("covariance") = covariance);
  if (distributed) result["device_rows"] = rows;
  return result;
}

// Saving the caller's device must not query VRAM on an unselected GPU.
// [[Rcpp::export]]
int massive_cuda_device_cpp() {
  int device = -1;
  if (fastembedr_massive_cuda_current_device(&device))
    Rcpp::stop(fastembedr_massive_pca_cuda_error());
  return device;
}

// [[Rcpp::export]]
List massive_cuda_memory_cpp() {
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  int device = -1;
  if (fastembedr_massive_pca_cuda_memory(
        &free_bytes, &total_bytes, &device)) {
    Rcpp::stop(fastembedr_massive_pca_cuda_error());
  }
  return List::create(
    Rcpp::Named("free_bytes") = static_cast<double>(free_bytes),
    Rcpp::Named("total_bytes") = static_cast<double>(total_bytes),
    Rcpp::Named("device") = device
  );
}

// [[Rcpp::export]]
int massive_cuda_device_count_cpp() {
  int count = 0;
  if (fastembedr_massive_cuda_device_count(&count)) {
    Rcpp::stop(fastembedr_massive_pca_cuda_error());
  }
  return count;
}

// [[Rcpp::export]]
int massive_cuda_select_cpp(int device) {
  const int count = massive_cuda_device_count_cpp();
  if (device < 0 || device >= count ||
      fastembedr_massive_cuda_select_device(device)) {
    Rcpp::stop("Requested CUDA device is unavailable; no fallback was used.");
  }
  return device;
}

// [[Rcpp::export]]
void massive_concat_word_files_cpp(Rcpp::CharacterVector paths,
                                    std::string output,
                                    Rcpp::NumericVector byte_counts,
                                    bool resume = false) {
  if (paths.size() != byte_counts.size() || paths.size() == 0) {
    Rcpp::stop("Shards and byte counts must match.");
  }
  std::uint64_t total = 0;
  for (R_xlen_t i = 0; i < paths.size(); ++i) {
    const auto bytes = whole_number(byte_counts[i], "shard byte count");
    if (bytes % 4 != 0) Rcpp::stop("Shard is not four-byte aligned.");
    const std::string path = Rcpp::as<std::string>(paths[i]);
    std::error_code error;
    if (std::filesystem::file_size(path, error) != bytes || error) {
      Rcpp::stop("Shard size mismatch.");
    }
    if (bytes > std::numeric_limits<std::uint64_t>::max() - total) {
      Rcpp::stop("Shard byte count overflows uint64.");
    }
    total += bytes;
  }
  std::vector<float> buffer(1048576);
  std::uint64_t committed = 0;
  if (resume) {
    std::error_code error;
    const auto size = std::filesystem::file_size(output + ".part", error);
    if (error || size > total) {
      Rcpp::stop("Shard merge partial size is invalid.");
    }
    const auto block = buffer.size() * sizeof(float);
    committed = size - size % block;
  }
  Float32Sink sink(output, committed, total, resume);
  auto skip = committed;
  for (R_xlen_t i = 0; i < paths.size(); ++i) {
    std::ifstream input(Rcpp::as<std::string>(paths[i]), std::ios::binary);
    const auto shard_bytes = whole_number(byte_counts[i],
                                          "shard byte count");
    if (skip >= shard_bytes) {
      skip -= shard_bytes;
      continue;
    }
    input.seekg(static_cast<std::streamoff>(skip));
    auto remaining = shard_bytes - skip;
    skip = 0;
    while (remaining > 0) {
      const auto bytes = std::min<std::uint64_t>(
        remaining, buffer.size() * sizeof(float));
      input.read(reinterpret_cast<char*>(buffer.data()), bytes);
      if (!input) Rcpp::stop("Projection shard read failed.");
      sink.append(buffer.data(), bytes / 4);
      remaining -= bytes;
      Rcpp::checkUserInterrupt();
    }
  }
  sink.finish(total);
}

// [[Rcpp::export]]
void massive_pca_project_cpp(List spec,
                              std::string output,
                              NumericMatrix loadings,
                              NumericVector center,
                              NumericVector scale,
                              int chunk_rows,
                              int n_threads,
                              double start_row = 0,
                              SEXP progress = R_NilValue,
                              bool resume = false) {
  auto source = make_source(spec);
  const auto n = source->nrow();
  const auto p = source->ncol();
  const auto rank = loadings.ncol();
  const auto first = whole_number(start_row, "start_row");
  if (loadings.nrow() != static_cast<int>(p) ||
      center.size() != static_cast<int>(p) ||
      scale.size() != static_cast<int>(p) ||
      chunk_rows < 1 || n_threads < 1 || rank < 1 || first > n ||
      (first != n && first % chunk_rows != 0) ||
      (first > 0 && !resume) || (resume && progress == R_NilValue)) {
    Rcpp::stop("Invalid streamed PCA projection dimensions or controls.");
  }
  const auto expected = checked_product(checked_product(n, rank), 4);
  const auto input_capacity = checked_product(chunk_rows, p);
  const auto output_capacity = checked_product(chunk_rows, rank);
  std::vector<float> block(static_cast<std::size_t>(input_capacity));
  std::vector<float> scores(static_cast<std::size_t>(output_capacity));
  Float32Sink sink(output,
    checked_product(checked_product(first, rank), 4), expected, resume);
  for (std::uint64_t start = first; start < n; start += chunk_rows) {
    const auto count = std::min<std::uint64_t>(chunk_rows, n - start);
    source->read_rows(start, count, block.data());
    parallel_rows(count, n_threads, [&](std::uint64_t begin,
                                        std::uint64_t end, int) {
      for (auto row = begin; row < end; ++row) {
        const float* values = block.data() + row * p;
        for (int component = 0; component < rank; ++component) {
          double value = 0;
          for (std::uint64_t col = 0; col < p; ++col) {
            value += ((values[col] - center[col]) / scale[col]) *
              loadings(col, component);
          }
          scores[row * rank + component] = static_cast<float>(value);
        }
      }
    });
    sink.append(scores.data(), checked_product(count, rank));
    checkpoint_output(sink, progress, start + count);
    Rcpp::checkUserInterrupt();
  }
  Rcpp::Rcout << "  PCA projection pass: 100%\n";
  sink.finish(expected);
}

// [[Rcpp::export]]
SEXP massive_pca_project_cuda_cpp(List spec,
                                   std::string output,
                                   NumericMatrix loadings,
                                   NumericVector center,
                                   NumericVector scale,
                                   int chunk_rows,
                                   double start_row = 0,
                                   SEXP progress = R_NilValue,
                                   bool resume = false,
                                   SEXP devices = R_NilValue) {
  auto source = make_source(spec);
  const auto n = source->nrow();
  const int p = static_cast<int>(source->ncol());
  const int rank = loadings.ncol();
  const auto first = whole_number(start_row, "start_row");
  if (loadings.nrow() != p || center.size() != p ||
      scale.size() != p || chunk_rows < 1 || rank < 1 || first > n ||
      (first != n && first % chunk_rows != 0) ||
      (first > 0 && !resume) || (resume && progress == R_NilValue)) {
    Rcpp::stop("Invalid streamed CUDA PCA projection dimensions.");
  }
  const bool resident = output.empty();
  if (resident && (Rcpp::as<std::string>(spec["format"]) != "memory_float32" ||
      resume || progress != R_NilValue || n > INT_MAX)) {
    Rcpp::stop("Resident CUDA PCA needs float32 input and no checkpoint.");
  }
  const auto expected = checked_product(checked_product(n, rank), 4);
  std::vector<float> center_float(p), scale_float(p);
  std::vector<float> components(checked_product(p, rank));
  for (int col = 0; col < p; ++col) {
    center_float[col] = static_cast<float>(center[col]);
    scale_float[col] = static_cast<float>(scale[col]);
    if (!std::isfinite(scale_float[col]) || scale_float[col] <= 0) {
      Rcpp::stop("Invalid streamed CUDA PCA scale.");
    }
  }
  for (std::size_t i = 0; i < components.size(); ++i) {
    components[i] = static_cast<float>(loadings[i]);
  }
  const bool distributed = devices != R_NilValue;
  if (distributed && (resident || first || resume || progress != R_NilValue))
    Rcpp::stop("Ordered CUDA PCA needs a fresh output file.");
  const auto ids = distributed ? Rcpp::as<std::vector<int>>(devices) :
    std::vector<int>();
  std::vector<float> block(checked_product(chunk_rows, p));
  std::unique_ptr<Float32Sink> sink;
  Rcpp::RObject result;
  int* payload = nullptr;
  if (resident) {
    result = resident_float32_score_matrix_cpp(static_cast<int>(n), rank);
    Rcpp::S4 matrix(result);
    Rcpp::IntegerMatrix values(matrix.slot("Data"));
    payload = INTEGER(values);
  } else {
    sink.reset(new Float32Sink(output,
      checked_product(checked_product(first, rank), 4), expected, resume));
  }
  auto commit = [&](std::uint64_t start, int count,
                    const std::vector<float>& scores) {
    if (resident) {
      for (int col = 0; col < rank; ++col) {
        for (int row = 0; row < count; ++row) {
          const float value = scores[static_cast<std::size_t>(row) * rank +
            col];
          if (!std::isfinite(value)) Rcpp::stop("CUDA scores are nonfinite.");
          const auto index = static_cast<std::uint64_t>(col) * n + start + row;
          std::memcpy(payload + index, &value, sizeof(value));
        }
      }
    } else {
      sink->append(scores.data(), checked_product(count, rank));
      checkpoint_output(*sink, progress, start + count);
    }
    Rcpp::checkUserInterrupt();
  };
  const int workers = distributed && spec.containsElementNamed("n_threads") ?
    Rcpp::as<int>(spec["n_threads"]) : 1;
  const int readers = pca_file_readers(*source, ids.size(), workers);
  const auto rows = fastembedr::ordered_pca_cuda(*source, first, chunk_rows,
    p, rank, center_float.data(), scale_float.data(), components.data(),
    ids, block, commit, readers);
  if (distributed) result = Rcpp::wrap(rows);
  if (sink) {
    Rcpp::Rcout << "  CUDA PCA projection pass: 100%\n";
    sink->finish(expected);
  }
  return result;
}

// [[Rcpp::export]]
NumericVector massive_landmark_sample_cpp(List spec,
                                           int landmarks,
                                           int seed,
                                           int chunk_rows,
                                           std::string output,
                                           std::string method) {
  auto source = make_source(spec);
  const auto n = source->nrow();
  const auto p = source->ncol();
  if (landmarks < 1 || static_cast<std::uint64_t>(landmarks) > n ||
      chunk_rows < 1) {
    Rcpp::stop("Invalid reservoir count or chunk size.");
  }
  std::vector<std::uint64_t> selected;
  selected.reserve(landmarks);
  std::mt19937_64 generator(static_cast<std::uint32_t>(seed));
  if (method == "reservoir") {
    selected.resize(landmarks);
    std::iota(selected.begin(), selected.end(), std::uint64_t(0));
    for (std::uint64_t row = landmarks; row < n; ++row) {
      std::uniform_int_distribution<std::uint64_t> draw(0, row);
      const auto slot = draw(generator);
      if (slot < static_cast<std::uint64_t>(landmarks)) {
        selected[slot] = row;
      }
      if ((row & 1048575) == 0) Rcpp::checkUserInterrupt();
    }
  } else if (method == "random") {
    std::unordered_set<std::uint64_t> sampled;
    sampled.reserve(landmarks);
    for (std::uint64_t row = n - landmarks; row < n; ++row) {
      std::uniform_int_distribution<std::uint64_t> draw(0, row);
      const auto candidate = draw(generator);
      if (!sampled.insert(candidate).second) sampled.insert(row);
      if ((sampled.size() & 1048575) == 0) Rcpp::checkUserInterrupt();
    }
    selected.assign(sampled.begin(), sampled.end());
  } else {
    Rcpp::stop("Unknown experimental landmark method.");
  }
  Rcpp::Rcout << "  Landmark selection: 100%\n";
  std::sort(selected.begin(), selected.end());
  std::vector<float> block(static_cast<std::size_t>(
    checked_product(chunk_rows, p)
  ));
  Float32Sink sink(output);
  std::uint64_t next = 0;
  if (method == "reservoir") {
    for (std::uint64_t start = 0; start < n; start += chunk_rows) {
      const auto count = std::min<std::uint64_t>(chunk_rows, n - start);
      source->read_rows(start, count, block.data());
      while (next < static_cast<std::uint64_t>(landmarks) &&
             selected[next] < start + count) {
        const auto offset = checked_product(selected[next] - start, p);
        sink.append(block.data() + offset, p);
        ++next;
      }
      Rcpp::checkUserInterrupt();
    }
  } else {
    while (next < static_cast<std::uint64_t>(landmarks)) {
      const auto count = std::min<std::uint64_t>(chunk_rows,
        landmarks - next);
      for (std::uint64_t row = 0; row < count; ++row) {
        source->read_rows(selected[next + row], 1,
          block.data() + checked_product(row, p));
      }
      sink.append(block.data(), checked_product(count, p));
      next += count;
      Rcpp::checkUserInterrupt();
    }
  }
  if (next != static_cast<std::uint64_t>(landmarks)) {
    Rcpp::stop("Reservoir extraction missed selected rows.");
  }
  sink.finish(checked_product(checked_product(landmarks, p), 4));
  Rcpp::Rcout << "  Landmark extraction: 100%\n";
  NumericVector indices(landmarks);
  for (int i = 0; i < landmarks; ++i) {
    indices[i] = static_cast<double>(selected[i] + 1);
  }
  return indices;
}

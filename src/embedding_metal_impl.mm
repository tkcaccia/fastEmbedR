/*
 * SPDX-FileCopyrightText: 2026 Mohamed Amine Bergach
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 *
 * Package-owned Objective-C++/Metal embedding implementation. The 512-point
 * radix-4 Stockham organization in opentsne_fft_stockham512_core and its row
 * and column kernels is adapted from AppleSiliconFFT commit
 * 5d0d51dbd983691ee99822ed74bc3f9a47136511, principally
 * src/fft_multisize.metal::fft_512_stockham. The upstream MIT notice is
 * retained in inst/LICENSES/APPLESILICONFFT-LICENSE.
 */

#include "umap_fuzzy_union.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <Rcpp.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "csr_edge_tiles.h"
#include "massive_umap_metal.h"
#include "spectral_projection.h"
#include "resident_csr_view.h"
#include "metal_umap_csr_feed.h"
#include "massive_umap_metal_index.h"
#include "metal_umap_delta_slots.h"
#include "metal_tsne_fixed.h"

using Rcpp::IntegerMatrix;
using Rcpp::IntegerVector;
using Rcpp::List;
using Rcpp::NumericMatrix;
using Rcpp::NumericVector;

namespace {

bool metal_is_float32_s4(SEXP x) {
  if (!Rf_isS4(x)) return false;
  Rcpp::S4 obj(x);
  return obj.is("float32");
}

float metal_int_bits_to_float(const int value) {
  float out = 0.0f;
  static_assert(sizeof(out) == sizeof(value), "float32 payload must use 32-bit storage");
  std::memcpy(&out, &value, sizeof(float));
  return out;
}

int metal_float_to_int_bits(const float value) {
  int out = 0;
  static_assert(sizeof(out) == sizeof(value), "float32 payload must use 32-bit storage");
  std::memcpy(&out, &value, sizeof(float));
  return out;
}

Rcpp::S4 metal_make_float32_matrix(const float* values,
                                    const int nrow,
                                    const int ncol,
                                    const std::size_t row_stride) {
  IntegerMatrix payload(nrow, ncol);
  int* destination = INTEGER(payload);
  for (int column = 0; column < ncol; ++column) {
    for (int row = 0; row < nrow; ++row) {
      destination[static_cast<std::size_t>(column) * nrow + row] =
        metal_float_to_int_bits(values[static_cast<std::size_t>(row) * row_stride + column]);
    }
  }
  Rcpp::S4 out("float32");
  out.slot("Data") = payload;
  return out;
}

template <class Read>
Rcpp::RObject metal_umap_layout(int rows, int dims, bool packed, Read value) {
  if (packed) {
    IntegerMatrix payload(rows, dims);
    for (int col = 0; col < dims; ++col) {
      for (int row = 0; row < rows; ++row) {
        payload(row, col) = metal_float_to_int_bits(value(row, col));
      }
    }
    Rcpp::S4 out("float32");
    out.slot("Data") = payload;
    return Rcpp::RObject(static_cast<SEXP>(out));
  }
  NumericMatrix out(rows, dims);
  for (int col = 0; col < dims; ++col) {
    for (int row = 0; row < rows; ++row) out(row, col) = value(row, col);
  }
  return Rcpp::RObject(static_cast<SEXP>(out));
}

std::vector<float> metal_copy_float_vector(SEXP values,
                                           const char* name) {
  if (metal_is_float32_s4(values)) {
    Rcpp::S4 obj(values);
    SEXP data = obj.slot("Data");
    if (TYPEOF(data) != INTSXP) {
      Rcpp::stop("%s has an invalid float32 payload", name);
    }
    IntegerVector payload(data);
    std::vector<float> out(static_cast<std::size_t>(payload.size()));
    const int* src = INTEGER(payload);
    for (R_xlen_t i = 0; i < payload.size(); ++i) {
      out[static_cast<std::size_t>(i)] = metal_int_bits_to_float(src[i]);
    }
    return out;
  }
  if (TYPEOF(values) != REALSXP) {
    Rcpp::stop("%s must be a numeric vector or float::float32 vector", name);
  }
  NumericVector numeric(values);
  std::vector<float> out(static_cast<std::size_t>(numeric.size()));
  for (R_xlen_t i = 0; i < numeric.size(); ++i) {
    out[static_cast<std::size_t>(i)] = static_cast<float>(numeric[i]);
  }
  return out;
}

std::pair<int, int> metal_matrix_dims(SEXP values, const char* name) {
  if (metal_is_float32_s4(values)) {
    Rcpp::S4 obj(values);
    SEXP data = obj.slot("Data");
    SEXP dims = Rf_getAttrib(data, R_DimSymbol);
    if (TYPEOF(data) != INTSXP || TYPEOF(dims) != INTSXP || Rf_length(dims) != 2) {
      Rcpp::stop("%s has an invalid float32 matrix payload", name);
    }
    const int* dim_ptr = INTEGER(dims);
    return std::make_pair(dim_ptr[0], dim_ptr[1]);
  }
  if (Rf_isMatrix(values) && Rf_isReal(values)) {
    NumericMatrix mat(values);
    return std::make_pair(mat.nrow(), mat.ncol());
  }
  Rcpp::stop("%s must be a numeric matrix or float::float32 matrix", name);
}

std::pair<int, int> metal_row_major_float_dims(SEXP values,
                                                const char* name) {
  SEXP marker = Rf_getAttrib(values,
    Rf_install("fastembed_row_major_float32"));
  SEXP nrow = Rf_getAttrib(values, Rf_install("nrow"));
  SEXP ncol = Rf_getAttrib(values, Rf_install("ncol"));
  if (TYPEOF(values) != RAWSXP || TYPEOF(marker) != LGLSXP ||
      Rf_length(marker) != 1 || LOGICAL(marker)[0] != TRUE ||
      TYPEOF(nrow) != INTSXP || Rf_length(nrow) != 1 ||
      TYPEOF(ncol) != INTSXP || Rf_length(ncol) != 1) {
    Rcpp::stop("%s requires a row-major float32 block.", name);
  }
  const int rows = INTEGER(nrow)[0];
  const int columns = INTEGER(ncol)[0];
  if (rows < 1 || columns < 1 ||
      static_cast<std::uint64_t>(rows) * columns * sizeof(float) !=
        static_cast<std::uint64_t>(XLENGTH(values))) {
    Rcpp::stop("%s has invalid row-major float32 dimensions.", name);
  }
  return std::make_pair(rows, columns);
}

std::pair<int, int> metal_pca_project_block_dims(SEXP values,
                                                bool& column_major) {
  SEXP marker = Rf_getAttrib(values,
    Rf_install("fastembed_column_major_float32"));
  column_major = TYPEOF(marker) == LGLSXP &&
    Rf_length(marker) == 1 && LOGICAL(marker)[0] == TRUE;
  if (!column_major) return metal_row_major_float_dims(values, "block");
  SEXP nrow = Rf_getAttrib(values, Rf_install("nrow"));
  SEXP ncol = Rf_getAttrib(values, Rf_install("ncol"));
  if (TYPEOF(values) != RAWSXP || TYPEOF(nrow) != INTSXP ||
      Rf_length(nrow) != 1 || TYPEOF(ncol) != INTSXP ||
      Rf_length(ncol) != 1) {
    Rcpp::stop("Metal PCA needs a column-major float32 block.");
  }
  const int rows = INTEGER(nrow)[0];
  const int columns = INTEGER(ncol)[0];
  if (rows < 1 || columns < 1 ||
      static_cast<std::uint64_t>(rows) * columns * sizeof(float) !=
        static_cast<std::uint64_t>(XLENGTH(values))) {
    Rcpp::stop("Metal PCA column-major block dimensions are invalid.");
  }
  return std::make_pair(rows, columns);
}

std::vector<float> metal_copy_float_matrix_row_major(SEXP values,
                                                      const char* name) {
  const std::pair<int, int> dims = metal_matrix_dims(values, name);
  const int nrow = dims.first;
  const int ncol = dims.second;
  std::vector<float> column_major = metal_copy_float_vector(values, name);
  std::vector<float> row_major(static_cast<std::size_t>(nrow) * ncol);
  for (int column = 0; column < ncol; ++column) {
    for (int row = 0; row < nrow; ++row) {
      row_major[static_cast<std::size_t>(row) * ncol + column] =
        column_major[static_cast<std::size_t>(column) * nrow + row];
    }
  }
  return row_major;
}

struct EmbedParams {
  std::uint32_t n;
  std::uint32_t k;
  std::uint32_t n_epochs;
  std::uint32_t negative_sample_rate;
  std::uint32_t objective;
  std::uint32_t seed;
  float learning_rate;
  float a;
  float b;
  float max_weight;
  float repulsion_strength;
};

struct RefinePrepareParams {
  std::uint32_t n_total;
  std::uint32_t n_rows;
  std::uint32_t k;
  std::uint32_t n_epochs;
  float global_mean;
};

struct MetalEmbeddingState {
  id<MTLDevice> device;
  id<MTLLibrary> library;
  id<MTLComputePipelineState> embed_atomic_inplace_pipeline;
  id<MTLComputePipelineState> embed_clean_atomic_inplace_pipeline;
  id<MTLComputePipelineState> umap_compact_edge_pipeline;
  id<MTLComputePipelineState> embed_clean_snapshot_pipeline;
  id<MTLComputePipelineState> embed_apply_delta_pipeline;
  id<MTLComputePipelineState> massive_umap_batch_pipeline;
  id<MTLComputePipelineState> massive_umap_batch_3d_pipeline;
  id<MTLComputePipelineState> massive_umap_snapshot_pipeline;
  id<MTLComputePipelineState> massive_umap_apply_pipeline;
  id<MTLComputePipelineState> massive_umap_snapshot_wide[2];
  id<MTLComputePipelineState> massive_umap_apply_wide[2];
  id<MTLComputePipelineState> embed_atomic_3d_pipeline;
  id<MTLComputePipelineState> embed_clean_atomic_3d_pipeline;
  id<MTLComputePipelineState> refine_prepare_pipeline;
  id<MTLComputePipelineState> refine_rows_pipeline;
  id<MTLComputePipelineState> refine_rows_3d_pipeline;
  id<MTLComputePipelineState> standardize_stats_pipeline;
  id<MTLComputePipelineState> standardize_apply_pipeline;
  id<MTLComputePipelineState> project_pipeline;
  id<MTLComputePipelineState> affine_project_pipeline;
  id<MTLComputePipelineState> overwrite_landmarks_pipeline;
  id<MTLComputePipelineState> structure_score_pipeline;
  id<MTLComputePipelineState> silhouette_pipeline;
  id<MTLComputePipelineState> matrix_multiply_pipeline;
  id<MTLComputePipelineState> pca_project_block_pipeline;
  id<MTLComputePipelineState> pca_center_block_pipeline;
  id<MTLComputePipelineState> pca_center_scale_pipeline;
  id<MTLComputePipelineState> spectral_random_pipeline;
  id<MTLComputePipelineState> spectral_diffuse_pipeline;
  id<MTLComputePipelineState> spectral_stats_pipeline;
  id<MTLComputePipelineState> spectral_normalize_pipeline;
  id<MTLComputePipelineState> spectral_random_3d_pipeline;
  id<MTLComputePipelineState> spectral_diffuse_3d_pipeline;
  id<MTLComputePipelineState> spectral_stats_3d_pipeline;
  id<MTLComputePipelineState> spectral_normalize_3d_pipeline;
  id<MTLComputePipelineState> tsne_transform_pipeline;
  id<MTLComputePipelineState> tsne_transform_3d_pipeline;
  id<MTLComputePipelineState> opentsne_center_pipeline;
  id<MTLComputePipelineState> opentsne_fft_clear_pipeline;
  id<MTLComputePipelineState> opentsne_fft_scatter_pipeline;
  id<MTLComputePipelineState> opentsne_fft_load_pipeline;
  id<MTLComputePipelineState> opentsne_mpsgraph_load_real_pipeline;
  id<MTLComputePipelineState> opentsne_fft_pack_real4_pipeline;
  id<MTLComputePipelineState> opentsne_fft_bit_reverse_rows_pipeline;
  id<MTLComputePipelineState> opentsne_fft_bit_reverse_cols_pipeline;
  id<MTLComputePipelineState> opentsne_fft_butterfly_rows_pipeline;
  id<MTLComputePipelineState> opentsne_fft_butterfly_cols_pipeline;
  id<MTLComputePipelineState> opentsne_fft_512_rows_stockham_pipeline;
  id<MTLComputePipelineState> opentsne_fft_512_cols_stockham_pipeline;
  id<MTLComputePipelineState> opentsne_fft_multiply_pipeline;
  id<MTLComputePipelineState> opentsne_fft_scale_pipeline;
  id<MTLComputePipelineState> opentsne_fft_sum_q_pipeline;
  id<MTLComputePipelineState> opentsne_fft_sum_q_blocks_pipeline;
  id<MTLComputePipelineState> opentsne_fft_finalize_sum_q_pipeline;
  id<MTLComputePipelineState> opentsne_fft_layout_stats_blocks_pipeline;
  id<MTLComputePipelineState> opentsne_fft_finalize_layout_stats_pipeline;
  id<MTLComputePipelineState> opentsne_fft_epoch_pipeline;
  id<MTLComputePipelineState> opentsne_fft_epoch_debug_pipeline;
  id<MTLCommandQueue> queue;
};

struct MatrixMultiplyParams {
  std::uint32_t left_rows;
  std::uint32_t left_cols;
  std::uint32_t right_cols;
  std::uint32_t transpose_left;
};

struct TsneTransformParams {
  std::uint32_t n_reference;
  std::uint32_t n_query;
  std::uint32_t k;
  std::uint32_t n_negatives;
  std::uint32_t seed;
  std::uint32_t exact_repulsion;
  float learning_rate;
  float exaggeration;
  float momentum;
  float max_grad_norm;
  float max_step_norm;
};

struct OpenTsneMetalParams {
  std::uint32_t n;
  std::uint32_t seed;
  float learning_rate;
  float exaggeration;
  float momentum;
  float min_gain;
  float max_step_norm;
  float inv_sum_q;
};

struct OpenTsneFFTGridParams {
  std::uint32_t n;
  std::uint32_t grid_size;
  std::uint32_t fft_size;
  float lower_x;
  float lower_y;
  float inv_spacing;
  float spacing;
  float inv_sum_q;
};

struct Center2 {
  float x;
  float y;
};

struct OpenTsneLayoutStats {
  float min_x;
  float max_x;
  float min_y;
  float max_y;
  float sum_x;
  float sum_y;
};


struct WeightedEdge {
  std::uint64_t key;
  float weight;
  std::uint8_t direction;
};

enum ObjectiveId : std::uint32_t {
  kObjectiveUmap = 0,
  kObjectiveTsne = 1,
  kObjectivePacmap = 2,
  kObjectiveTrimap = 3,
  kObjectiveLocalmap = 4
};

constexpr int kMaxMetalNeighbors = 256;
constexpr int kMaxMetalProjectionNeighbors = 128;
constexpr int kMaxMetalTsneTransformNeighbors = 256;
constexpr int kMaxMetalScoreNeighbors = 64;
constexpr int kMaxMetalSilhouetteLabels = 128;
constexpr int kMetalScoreWidth = 6;
constexpr std::uint32_t kMetalEmbeddingEpochsPerCommand = 64u;

const char* metal_embed_kernel_source();

std::uint64_t edge_key(const int a, const int b) {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) |
         static_cast<std::uint32_t>(b);
}

int key_head(const std::uint64_t key) {
  return static_cast<int>(key >> 32);
}

int key_tail(const std::uint64_t key) {
  return static_cast<int>(key & 0xffffffffu);
}

bool weighted_edge_less(const WeightedEdge& a, const WeightedEdge& b) {
  return a.key < b.key;
}

std::string ns_error_message(NSError* error) {
  if (error == nil) return "";
  NSString* description = [error description];
  if (description == nil) return "unknown Metal error";
  return std::string([description UTF8String]);
}

id<MTLComputePipelineState> make_pipeline(MetalEmbeddingState& state,
                                          const char* function_name) {
  NSError* error = nil;
  NSString* name = [NSString stringWithUTF8String:function_name];
  id<MTLFunction> function = [state.library newFunctionWithName:name];
  if (function == nil) {
    Rcpp::stop("Failed to load Metal function `%s`.", function_name);
  }
  id<MTLComputePipelineState> pipeline =
    [state.device newComputePipelineStateWithFunction:function error:&error];
  [function release];
  if (pipeline == nil) {
    Rcpp::stop(
      "Failed to create Metal pipeline `%s`: %s",
      function_name,
      ns_error_message(error).c_str()
    );
  }
  return pipeline;
}

MTLCompileOptions* metal_embedding_compile_options() {
  MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
  if (@available(macOS 14.0, *)) {
    options.languageVersion = MTLLanguageVersion3_1;
    return options;
  }
#endif
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 130000
  if (@available(macOS 13.0, *)) {
    options.languageVersion = MTLLanguageVersion3_0;
    return options;
  }
#endif
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 120000
  if (@available(macOS 12.0, *)) {
    options.languageVersion = MTLLanguageVersion2_4;
    return options;
  }
#endif
  options.languageVersion = MTLLanguageVersion2_3;
  return options;
}

MetalEmbeddingState& metal_embedding_state() {
  static MetalEmbeddingState state{};
  if (state.device != nil &&
      state.embed_atomic_inplace_pipeline != nil &&
      state.embed_clean_atomic_inplace_pipeline != nil &&
      state.umap_compact_edge_pipeline != nil &&
      state.embed_clean_snapshot_pipeline != nil &&
      state.embed_apply_delta_pipeline != nil &&
      state.massive_umap_batch_pipeline != nil &&
      state.massive_umap_batch_3d_pipeline != nil &&
      state.massive_umap_snapshot_pipeline != nil &&
      state.massive_umap_apply_pipeline != nil &&
      state.embed_atomic_3d_pipeline != nil &&
      state.embed_clean_atomic_3d_pipeline != nil &&
      state.refine_prepare_pipeline != nil &&
      state.refine_rows_pipeline != nil &&
      state.refine_rows_3d_pipeline != nil &&
      state.spectral_random_3d_pipeline != nil &&
      state.spectral_diffuse_3d_pipeline != nil &&
      state.spectral_stats_3d_pipeline != nil &&
      state.spectral_normalize_3d_pipeline != nil &&
      state.affine_project_pipeline != nil &&
      state.pca_project_block_pipeline != nil &&
      state.pca_center_block_pipeline != nil &&
      state.pca_center_scale_pipeline != nil &&
      state.opentsne_center_pipeline != nil &&
      state.opentsne_fft_clear_pipeline != nil &&
      state.opentsne_fft_scatter_pipeline != nil &&
      state.opentsne_fft_load_pipeline != nil &&
      state.opentsne_mpsgraph_load_real_pipeline != nil &&
      state.opentsne_fft_pack_real4_pipeline != nil &&
      state.opentsne_fft_bit_reverse_rows_pipeline != nil &&
      state.opentsne_fft_bit_reverse_cols_pipeline != nil &&
      state.opentsne_fft_butterfly_rows_pipeline != nil &&
      state.opentsne_fft_butterfly_cols_pipeline != nil &&
      state.opentsne_fft_512_rows_stockham_pipeline != nil &&
      state.opentsne_fft_512_cols_stockham_pipeline != nil &&
      state.opentsne_fft_multiply_pipeline != nil &&
      state.opentsne_fft_scale_pipeline != nil &&
      state.opentsne_fft_sum_q_pipeline != nil &&
      state.opentsne_fft_sum_q_blocks_pipeline != nil &&
      state.opentsne_fft_finalize_sum_q_pipeline != nil &&
      state.opentsne_fft_layout_stats_blocks_pipeline != nil &&
      state.opentsne_fft_finalize_layout_stats_pipeline != nil &&
      state.opentsne_fft_epoch_pipeline != nil &&
      state.opentsne_fft_epoch_debug_pipeline != nil &&
      state.tsne_transform_3d_pipeline != nil &&
      state.queue != nil) {
    return state;
  }

  state.device = MTLCreateSystemDefaultDevice();
  if (state.device == nil) {
    Rcpp::stop("No Metal device is available.");
  }

  NSError* error = nil;
  NSString* source = [NSString stringWithUTF8String:metal_embed_kernel_source()];
  MTLCompileOptions* compile_options = metal_embedding_compile_options();
  state.library = [state.device newLibraryWithSource:source options:compile_options error:&error];
  [compile_options release];
  if (state.library == nil) {
    Rcpp::stop("Failed to compile Metal embedding kernel: %s", ns_error_message(error).c_str());
  }

  state.embed_atomic_inplace_pipeline = make_pipeline(state, "embed_epoch_atomic_inplace");
  state.embed_clean_atomic_inplace_pipeline = make_pipeline(state, "embed_epoch_clean_atomic_inplace");
  state.umap_compact_edge_pipeline =
    make_pipeline(state, "umap_epoch_compact_edges");
  state.embed_clean_snapshot_pipeline = make_pipeline(
    state, "embed_epoch_clean_snapshot");
  state.embed_apply_delta_pipeline = make_pipeline(
    state, "embed_apply_snapshot_delta");
  state.massive_umap_batch_pipeline = make_pipeline(
    state, "massive_umap_batch");
  state.massive_umap_batch_3d_pipeline = make_pipeline(
    state, "massive_umap_batch_3d");
  state.massive_umap_snapshot_pipeline = make_pipeline(
    state, "massive_umap_batch_snapshot");
  state.massive_umap_apply_pipeline = make_pipeline(
    state, "massive_umap_apply_batch_delta");
  state.embed_atomic_3d_pipeline =
    make_pipeline(state, "embed_epoch_atomic_3d");
  state.embed_clean_atomic_3d_pipeline =
    make_pipeline(state, "embed_epoch_clean_atomic_3d");
  state.refine_prepare_pipeline = make_pipeline(state, "umap_refine_prepare_rows");
  state.refine_rows_pipeline = make_pipeline(state, "umap_refine_rows_atomic_inplace");
  state.refine_rows_3d_pipeline = make_pipeline(
    state, "umap_refine_rows_atomic_inplace_3d");
  state.standardize_stats_pipeline = make_pipeline(state, "standardize_stats");
  state.standardize_apply_pipeline = make_pipeline(state, "standardize_apply");
  state.project_pipeline = make_pipeline(state, "project_membership");
  state.affine_project_pipeline = make_pipeline(state, "project_embedding_affine_rows");
  state.overwrite_landmarks_pipeline = make_pipeline(state, "overwrite_landmark_rows");
  state.structure_score_pipeline = make_pipeline(state, "structure_score_rows");
  state.silhouette_pipeline = make_pipeline(state, "silhouette_rows");
  state.matrix_multiply_pipeline = make_pipeline(state, "matrix_multiply");
  state.pca_project_block_pipeline = make_pipeline(
    state, "pca_project_block"
  );
  state.pca_center_block_pipeline = make_pipeline(
    state, "pca_center_block"
  );
  state.pca_center_scale_pipeline = make_pipeline(state, "pca_center_scale_columns");
  state.spectral_random_pipeline = make_pipeline(state, "spectral_random_init");
  state.spectral_diffuse_pipeline = make_pipeline(state, "spectral_diffuse");
  state.spectral_stats_pipeline = make_pipeline(state, "spectral_init_stats");
  state.spectral_normalize_pipeline = make_pipeline(state, "spectral_normalize");
  state.spectral_random_3d_pipeline = make_pipeline(
    state, "spectral_random_init_3d");
  state.spectral_diffuse_3d_pipeline = make_pipeline(
    state, "spectral_diffuse_3d");
  state.spectral_stats_3d_pipeline = make_pipeline(
    state, "spectral_init_stats_3d");
  state.spectral_normalize_3d_pipeline = make_pipeline(
    state, "spectral_normalize_3d");
  state.tsne_transform_pipeline = make_pipeline(state, "tsne_transform_epoch");
  state.tsne_transform_3d_pipeline = make_pipeline(
    state, "tsne_transform_epoch_3d");
  state.opentsne_center_pipeline = make_pipeline(state, "opentsne_apply_center");
  state.opentsne_fft_clear_pipeline = make_pipeline(state, "opentsne_fft_clear_grids");
  state.opentsne_fft_scatter_pipeline = make_pipeline(state, "opentsne_fft_scatter_bilinear");
  state.opentsne_fft_load_pipeline = make_pipeline(state, "opentsne_fft_load_inputs");
  state.opentsne_mpsgraph_load_real_pipeline = make_pipeline(state, "opentsne_mpsgraph_load_real_inputs");
  state.opentsne_fft_pack_real4_pipeline = make_pipeline(state, "opentsne_fft_pack_real_to_complex4");
  state.opentsne_fft_bit_reverse_rows_pipeline = make_pipeline(state, "opentsne_fft_bit_reverse_rows");
  state.opentsne_fft_bit_reverse_cols_pipeline = make_pipeline(state, "opentsne_fft_bit_reverse_cols");
  state.opentsne_fft_butterfly_rows_pipeline = make_pipeline(state, "opentsne_fft_butterfly_rows");
  state.opentsne_fft_butterfly_cols_pipeline = make_pipeline(state, "opentsne_fft_butterfly_cols");
  state.opentsne_fft_512_rows_stockham_pipeline = make_pipeline(state, "opentsne_fft_512_rows_stockham");
  state.opentsne_fft_512_cols_stockham_pipeline = make_pipeline(state, "opentsne_fft_512_cols_stockham");
  state.opentsne_fft_multiply_pipeline = make_pipeline(state, "opentsne_fft_multiply");
  state.opentsne_fft_scale_pipeline = make_pipeline(state, "opentsne_fft_scale");
  state.opentsne_fft_sum_q_pipeline = make_pipeline(state, "opentsne_fft_sum_q_rows");
  state.opentsne_fft_sum_q_blocks_pipeline = make_pipeline(state, "opentsne_fft_sum_q_blocks");
  state.opentsne_fft_finalize_sum_q_pipeline = make_pipeline(state, "opentsne_fft_finalize_sum_q");
  state.opentsne_fft_layout_stats_blocks_pipeline = make_pipeline(state, "opentsne_fft_layout_stats_blocks");
  state.opentsne_fft_finalize_layout_stats_pipeline = make_pipeline(state, "opentsne_fft_finalize_layout_stats");
  state.opentsne_fft_epoch_pipeline = make_pipeline(state, "opentsne_epoch_fft_grid");
  state.opentsne_fft_epoch_debug_pipeline = make_pipeline(state, "opentsne_epoch_fft_grid_debug");

  state.queue = [state.device newCommandQueue];
  if (state.queue == nil) {
    Rcpp::stop("Failed to create Metal embedding command queue.");
  }

  return state;
}

std::pair<double, double> find_ab_params(const double spread, const double min_dist) {
  if (std::abs(spread - 1.0) < 1e-12 && std::abs(min_dist - 0.1) < 1e-12) {
    return {1.5769434601962196, 0.8950608781227859};
  }

  std::vector<double> xs;
  std::vector<double> ys;
  xs.reserve(300);
  ys.reserve(300);
  for (int i = 0; i < 300; ++i) {
    const double x = (spread * 3.0) * static_cast<double>(i) / 299.0;
    xs.push_back(x);
    ys.push_back(x < min_dist ? 1.0 : std::exp(-(x - min_dist) / spread));
  }

  double best_a = 1.5769434601962196;
  double best_b = 0.8950608781227859;
  double best_loss = std::numeric_limits<double>::infinity();

  for (double loga = -4.0; loga <= 4.0001; loga += 0.2) {
    for (double b = 0.25; b <= 2.0001; b += 0.05) {
      const double a = std::exp(loga);
      double loss = 0.0;
      for (std::size_t i = 0; i < xs.size(); ++i) {
        const double x2b = std::pow(xs[i], 2.0 * b);
        const double yhat = 1.0 / (1.0 + a * x2b);
        const double e = yhat - ys[i];
        loss += e * e;
      }
      if (loss < best_loss) {
        best_loss = loss;
        best_a = a;
        best_b = b;
      }
    }
  }

  for (int iter = 0; iter < 80; ++iter) {
    double ga = 0.0;
    double gb = 0.0;
    for (std::size_t i = 0; i < xs.size(); ++i) {
      const double x = std::max(xs[i], 1e-6);
      const double x2b = std::pow(x, 2.0 * best_b);
      const double denom = 1.0 + best_a * x2b;
      const double yhat = 1.0 / denom;
      const double e = yhat - ys[i];
      ga += e * (-x2b / (denom * denom));
      gb += e * (-(best_a * x2b * 2.0 * std::log(x)) / (denom * denom));
    }
    best_a = std::max(1e-4, best_a - 0.01 * ga);
    best_b = std::max(0.1, best_b - 0.01 * gb);
  }

  return {best_a, best_b};
}

void prepare_umap_graph_adjacency(const IntegerMatrix& indices,
                                  const NumericMatrix& distances,
                                  const int n_epochs,
                                  std::vector<std::int32_t>& neighbors,
                                  std::vector<float>& weights) {
  const int n = indices.nrow();
  const int k = indices.ncol();
  int min_idx = std::numeric_limits<int>::max();
  int max_idx = std::numeric_limits<int>::min();
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < k; ++j) {
      min_idx = std::min(min_idx, indices(i, j));
      max_idx = std::max(max_idx, indices(i, j));
    }
  }
  const int offset = (min_idx >= 1 && max_idx <= n) ? 1 : 0;

  const double target = std::log2(static_cast<double>(std::max(2, k)));
  std::vector<double> sigmas(static_cast<std::size_t>(n), 1.0);
  std::vector<double> rhos(static_cast<std::size_t>(n), 0.0);
  for (int i = 0; i < n; ++i) {
    double rho = std::numeric_limits<double>::infinity();
    for (int j = 0; j < k; ++j) {
      const double d = distances(i, j);
      if (d > 0.0 && d < rho) rho = d;
    }
    if (!std::isfinite(rho)) rho = 0.0;
    rhos[static_cast<std::size_t>(i)] = rho;

    double lo = 0.0;
    double hi = std::numeric_limits<double>::infinity();
    double sigma = 1.0;
    for (int iter = 0; iter < 48; ++iter) {
      double psum = 0.0;
      for (int j = 0; j < k; ++j) {
        const double d = distances(i, j) - rho;
        psum += d <= 0.0 ? 1.0 : std::exp(-d / sigma);
      }
      if (std::abs(psum - target) < 1e-5) break;
      if (psum > target) {
        hi = sigma;
        sigma = (lo + hi) / 2.0;
      } else {
        lo = sigma;
        sigma = std::isinf(hi) ? sigma * 2.0 : (lo + hi) / 2.0;
      }
    }
    sigmas[static_cast<std::size_t>(i)] = std::max(sigma, 1e-6);
  }

  std::vector<WeightedEdge> directed;
  directed.reserve(static_cast<std::size_t>(n) * k);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < k; ++j) {
      const int nb = indices(i, j) - offset;
      if (nb < 0 || nb >= n || nb == i) continue;
      const double d = distances(i, j);
      const double rho = rhos[static_cast<std::size_t>(i)];
      const double sigma = sigmas[static_cast<std::size_t>(i)];
      const float w = static_cast<float>(d <= rho ? 1.0 : std::exp(-(d - rho) / sigma));
      if (w > 0.0f) directed.push_back({edge_key(i, nb), w, 0u});
    }
  }

  std::sort(directed.begin(), directed.end(), weighted_edge_less);
  std::size_t write = 0;
  for (std::size_t read = 0; read < directed.size(); ++read) {
    if (write > 0 && directed[write - 1].key == directed[read].key) {
      directed[write - 1].weight = std::max(directed[write - 1].weight, directed[read].weight);
    } else {
      if (write != read) directed[write] = directed[read];
      ++write;
    }
  }
  directed.resize(write);
  std::vector<double>().swap(sigmas);
  std::vector<double>().swap(rhos);

  for (auto& edge : directed) {
    const int head = key_head(edge.key);
    const int tail = key_tail(edge.key);
    edge.direction = head <= tail ? 1u : 0u;
    edge.key = edge_key(std::min(head, tail), std::max(head, tail));
  }
  std::sort(directed.begin(), directed.end(), weighted_edge_less);

  write = 0;
  for (std::size_t pos = 0; pos < directed.size();) {
    const std::uint64_t key = directed[pos].key;
    float forward = 0.0f;
    float reverse = 0.0f;
    while (pos < directed.size() && directed[pos].key == key) {
      if (directed[pos].direction == 1u) {
        forward = std::max(forward, directed[pos].weight);
      } else {
        reverse = std::max(reverse, directed[pos].weight);
      }
      ++pos;
    }
    const float w = umap_fuzzy_union(forward, reverse);
    if (w > 1.0e-6f) {
      directed[write++] = {key, w, 0u};
    }
  }
  directed.resize(write);

  float max_weight = 0.0f;
  for (const auto& edge : directed) {
    max_weight = std::max(max_weight, edge.weight);
  }
  const float min_sample_weight = n_epochs > 0 ?
    max_weight / static_cast<float>(n_epochs) :
    0.0f;

  std::vector<int> row_counts(static_cast<std::size_t>(n), 0);
  for (const auto& edge : directed) {
    if (edge.weight < min_sample_weight) continue;
    const int head = key_head(edge.key);
    const int tail = key_tail(edge.key);
    ++row_counts[static_cast<std::size_t>(head)];
    ++row_counts[static_cast<std::size_t>(tail)];
  }

  std::vector<int> offsets(static_cast<std::size_t>(n) + 1u, 0);
  for (int i = 0; i < n; ++i) {
    offsets[static_cast<std::size_t>(i + 1)] =
      offsets[static_cast<std::size_t>(i)] + row_counts[static_cast<std::size_t>(i)];
  }
  const int flat_size = offsets[static_cast<std::size_t>(n)];
  std::vector<int> flat_neighbors(static_cast<std::size_t>(flat_size));
  std::vector<float> flat_weights(static_cast<std::size_t>(flat_size));
  std::vector<int> fill = offsets;

  for (const auto& edge : directed) {
    if (edge.weight < min_sample_weight) continue;
    const int head = key_head(edge.key);
    const int tail = key_tail(edge.key);
    int pos = fill[static_cast<std::size_t>(head)]++;
    flat_neighbors[static_cast<std::size_t>(pos)] = tail;
    flat_weights[static_cast<std::size_t>(pos)] = edge.weight;
    pos = fill[static_cast<std::size_t>(tail)]++;
    flat_neighbors[static_cast<std::size_t>(pos)] = head;
    flat_weights[static_cast<std::size_t>(pos)] = edge.weight;
  }
  std::vector<WeightedEdge>().swap(directed);

  int width = 1;
  std::vector<std::pair<int, float>> row;
  for (int i = 0; i < n; ++i) {
    const int begin = offsets[static_cast<std::size_t>(i)];
    const int end = offsets[static_cast<std::size_t>(i + 1)];
    row.clear();
    row.reserve(static_cast<std::size_t>(end - begin));
    for (int pos = begin; pos < end; ++pos) {
      row.push_back({
        flat_neighbors[static_cast<std::size_t>(pos)],
        flat_weights[static_cast<std::size_t>(pos)]
      });
    }
    auto row_less = [](const auto& a, const auto& b) {
      if (a.second == b.second) return a.first < b.first;
      return a.second > b.second;
    };
    if (static_cast<int>(row.size()) > kMaxMetalNeighbors) {
      std::nth_element(
        row.begin(),
        row.begin() + kMaxMetalNeighbors,
        row.end(),
        row_less
      );
      row.resize(kMaxMetalNeighbors);
    }
    std::sort(row.begin(), row.end(), row_less);
    const int row_size = static_cast<int>(row.size());
    row_counts[static_cast<std::size_t>(i)] = row_size;
    width = std::max(width, row_size);
    for (int j = 0; j < row_size; ++j) {
      flat_neighbors[static_cast<std::size_t>(begin + j)] = row[static_cast<std::size_t>(j)].first;
      flat_weights[static_cast<std::size_t>(begin + j)] = row[static_cast<std::size_t>(j)].second;
    }
  }

  neighbors.assign(static_cast<std::size_t>(n) * width, 0);
  weights.assign(static_cast<std::size_t>(n) * width, 0.0f);
  for (int i = 0; i < n; ++i) {
    const int begin = offsets[static_cast<std::size_t>(i)];
    const int row_size = row_counts[static_cast<std::size_t>(i)];
    for (int j = 0; j < width; ++j) {
      const std::size_t out = static_cast<std::size_t>(i) * width + j;
      if (j < row_size) {
        neighbors[out] = flat_neighbors[static_cast<std::size_t>(begin + j)];
        weights[out] = flat_weights[static_cast<std::size_t>(begin + j)];
      } else {
        neighbors[out] = i;
      }
    }
  }
}

struct TsneSparseMetalGraph {
  std::vector<std::uint64_t> row_ptr;
  std::vector<std::int32_t> col;
  std::vector<float> val;
};

struct TsnePackedEdge {
  std::uint64_t key;
  double value;
};

int metal_cpu_prep_threads(const int n) {
  const char* raw = std::getenv("FASTEMBEDR_N_THREADS");
  int requested = 1;
  if (raw != nullptr && raw[0] != '\0') {
    char* end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    if (end != raw && parsed > 0L &&
        parsed <= static_cast<long>(std::numeric_limits<int>::max())) {
      requested = static_cast<int>(parsed);
    }
  }
  const unsigned int hw = std::thread::hardware_concurrency();
  const int available = hw == 0u ? requested : static_cast<int>(hw);
  return std::max(1, std::min(std::max(1, n), std::min(requested, available)));
}

template <typename Function>
void metal_parallel_for(const int n, const int n_threads, Function fn) {
  if (n_threads <= 1 || n < 2) {
    fn(0, n, 0);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(n_threads - 1));
  const auto chunk = 1 + (static_cast<std::int64_t>(n) - 1) / n_threads;
  for (int t = 1; t < n_threads; ++t) {
    const auto first = t * chunk;
    if (first >= n) break;
    const auto end = std::min<std::int64_t>(n, first + chunk);
    workers.emplace_back([=, &fn]() {
      fn(static_cast<int>(first), static_cast<int>(end), t);
    });
  }
  fn(0, static_cast<int>(std::min<std::int64_t>(n, chunk)), 0);
  for (auto& worker : workers) worker.join();
}

void compute_tsne_row_probabilities_metal(const std::vector<float>& distances,
                                          const int n,
                                          const int k,
                                          const int row,
                                          const double perplexity,
                                          std::vector<double>& row_p) {
  row_p.assign(static_cast<std::size_t>(k), 0.0);
  bool found = false;
  double beta = 1.0;
  double min_beta = -std::numeric_limits<double>::max();
  double max_beta = std::numeric_limits<double>::max();
  const double target_entropy = std::log(perplexity);
  const double tol = 1e-5;
  double sum_p = std::numeric_limits<double>::min();

  for (int iter = 0; !found && iter < 200; ++iter) {
    sum_p = std::numeric_limits<double>::min();
    for (int j = 0; j < k; ++j) {
      const double d = static_cast<double>(
        distances[static_cast<std::size_t>(row) + static_cast<std::size_t>(n) * j]
      );
      const double p = std::exp(-beta * d * d);
      row_p[static_cast<std::size_t>(j)] = p;
      sum_p += p;
    }
    double entropy = 0.0;
    for (int j = 0; j < k; ++j) {
      const double d = static_cast<double>(
        distances[static_cast<std::size_t>(row) + static_cast<std::size_t>(n) * j]
      );
      entropy += beta * d * d * row_p[static_cast<std::size_t>(j)];
    }
    entropy = entropy / sum_p + std::log(sum_p);
    const double diff = entropy - target_entropy;
    if (std::abs(diff) < tol) {
      found = true;
    } else if (diff > 0.0) {
      min_beta = beta;
      beta = max_beta == std::numeric_limits<double>::max() ?
        beta * 2.0 :
        (beta + max_beta) / 2.0;
    } else {
      max_beta = beta;
      beta = min_beta == -std::numeric_limits<double>::max() ?
        beta / 2.0 :
        (beta + min_beta) / 2.0;
    }
  }
  const double inv_sum = 1.0 / sum_p;
  for (double& value : row_p) value *= inv_sum;
}

TsneSparseMetalGraph build_tsne_sparse_graph_metal(const IntegerMatrix& indices,
                                                   const std::vector<float>& distances,
                                                   const double perplexity) {
  const int n = indices.nrow();
  const int k = indices.ncol();
  int min_idx = std::numeric_limits<int>::max();
  int max_idx = std::numeric_limits<int>::min();
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < k; ++j) {
      min_idx = std::min(min_idx, indices(i, j));
      max_idx = std::max(max_idx, indices(i, j));
    }
  }
  const int offset = (min_idx >= 1 && max_idx <= n) ? 1 : 0;

  const int n_threads = metal_cpu_prep_threads(n);
  std::vector<std::vector<TsnePackedEdge>> local_edges(static_cast<std::size_t>(n_threads));
  metal_parallel_for(n, n_threads, [&](const int begin, const int end, const int thread_id) {
    std::vector<double> row_p;
    row_p.reserve(static_cast<std::size_t>(k));
    std::vector<TsnePackedEdge>& edges = local_edges[static_cast<std::size_t>(thread_id)];
    edges.reserve(edges.size() + static_cast<std::size_t>(std::max(0, end - begin)) * k);
    for (int i = begin; i < end; ++i) {
      compute_tsne_row_probabilities_metal(distances, n, k, i, perplexity, row_p);
      for (int j = 0; j < k; ++j) {
        const int nb = indices(i, j) - offset;
        if (nb < 0 || nb >= n) Rcpp::stop("KNN indices are out of range.");
        const double d = static_cast<double>(
          distances[static_cast<std::size_t>(i) + static_cast<std::size_t>(n) * j]
        );
        if (!std::isfinite(d) || d < 0.0) {
          Rcpp::stop("KNN distances must be finite and non-negative.");
        }
        if (nb == i) continue;
        const int a = std::min(i, nb);
        const int b = std::max(i, nb);
        edges.push_back({edge_key(a, b), row_p[static_cast<std::size_t>(j)]});
      }
    }
  });
  std::size_t edge_count = 0;
  for (const auto& edges : local_edges) edge_count += edges.size();
  std::vector<TsnePackedEdge> edges;
  edges.reserve(edge_count);
  for (auto& local : local_edges) {
    edges.insert(edges.end(), local.begin(), local.end());
    std::vector<TsnePackedEdge>().swap(local);
  }
  if (edges.empty()) Rcpp::stop("KNN graph produced no non-self t-SNE edges.");
  std::sort(edges.begin(), edges.end(), [](const TsnePackedEdge& a, const TsnePackedEdge& b) {
    return a.key < b.key;
  });

  std::size_t write = 0;
  double total_directed_mass = 0.0;
  TsneSparseMetalGraph graph;
  graph.row_ptr.assign(static_cast<std::size_t>(n) + 1u, 0);
  for (std::size_t read = 0; read < edges.size();) {
    const std::uint64_t key = edges[read].key;
    double sum = 0.0;
    while (read < edges.size() && edges[read].key == key) {
      sum += edges[read].value;
      ++read;
    }
    edges[write++] = {key, sum};
    total_directed_mass += sum;
    ++graph.row_ptr[static_cast<std::size_t>(key_head(key) + 1)];
    ++graph.row_ptr[static_cast<std::size_t>(key_tail(key) + 1)];
  }
  edges.resize(write);
  if (!std::isfinite(total_directed_mass) || total_directed_mass <= 0.0) {
    Rcpp::stop("t-SNE probability normalization failed.");
  }
  for (int i = 0; i < n; ++i) {
    graph.row_ptr[static_cast<std::size_t>(i + 1)] += graph.row_ptr[static_cast<std::size_t>(i)];
  }
  graph.col.assign(static_cast<std::size_t>(graph.row_ptr[static_cast<std::size_t>(n)]), 0);
  graph.val.assign(graph.col.size(), 0.0f);
  std::vector<std::uint64_t> fill = graph.row_ptr;
  for (const auto& edge : edges) {
    const int a = key_head(edge.key);
    const int b = key_tail(edge.key);
    const float value = static_cast<float>(0.5 * edge.value / total_directed_mass);
    std::uint64_t pos = fill[static_cast<std::size_t>(a)]++;
    graph.col[static_cast<std::size_t>(pos)] = b;
    graph.val[static_cast<std::size_t>(pos)] = value;
    pos = fill[static_cast<std::size_t>(b)]++;
    graph.col[static_cast<std::size_t>(pos)] = a;
    graph.val[static_cast<std::size_t>(pos)] = value;
  }
  return graph;
}

double squared_distance_2d_float_layout(const std::vector<float>& y,
                                        const int i,
                                        const int j) {
  const std::size_t ib = static_cast<std::size_t>(i) * 2u;
  const std::size_t jb = static_cast<std::size_t>(j) * 2u;
  const double dx = static_cast<double>(y[ib]) - static_cast<double>(y[jb]);
  const double dy = static_cast<double>(y[ib + 1u]) - static_cast<double>(y[jb + 1u]);
  return dx * dx + dy * dy;
}

double compute_sum_q_metal_layout(const std::vector<float>& y,
                                  const int n,
                                  const int n_threads) {
  std::vector<double> partial(static_cast<std::size_t>(n_threads), 0.0);
  metal_parallel_for(std::max(0, n - 1), n_threads, [&](const int begin, const int end, const int thread_id) {
    double local = 0.0;
    for (int i = begin; i < end; ++i) {
      for (int j = i + 1; j < n; ++j) {
        local += 2.0 / (1.0 + squared_distance_2d_float_layout(y, i, j));
      }
    }
    partial[static_cast<std::size_t>(thread_id)] = local;
  });
  return std::max(
    std::accumulate(partial.begin(), partial.end(), 0.0),
    std::numeric_limits<double>::min()
  );
}

double evaluate_kl_metal_graph(const TsneSparseMetalGraph& graph,
                               const std::vector<float>& y,
                               const int n,
                               const int n_threads) {
  const double sum_q = compute_sum_q_metal_layout(y, n, n_threads);
  std::vector<double> partial(static_cast<std::size_t>(n_threads), 0.0);
  metal_parallel_for(n, n_threads, [&](const int begin, const int end, const int thread_id) {
    double local = 0.0;
    for (int i = begin; i < end; ++i) {
      const auto row_begin = graph.row_ptr[static_cast<std::size_t>(i)];
      const auto row_end = graph.row_ptr[static_cast<std::size_t>(i + 1)];
      for (std::uint64_t pos = row_begin; pos < row_end; ++pos) {
        const int j = graph.col[static_cast<std::size_t>(pos)];
        const double p_ij = static_cast<double>(graph.val[static_cast<std::size_t>(pos)]);
        const double q_ij =
          (1.0 / (1.0 + squared_distance_2d_float_layout(y, i, j))) / sum_q;
        local += p_ij * std::log((p_ij + 1e-9) / (q_ij + 1e-9));
      }
    }
    partial[static_cast<std::size_t>(thread_id)] = local;
  });
  return std::accumulate(partial.begin(), partial.end(), 0.0);
}

std::vector<float> initialize_opentsne_metal_layout(const NumericMatrix& y_init,
                                                    const bool init,
                                                    const int n,
                                                    const int n_components,
                                                    const int seed) {
  std::vector<float> out(
    static_cast<std::size_t>(n) * n_components, 0.0f
  );
  if (init) {
    if (y_init.nrow() != n || y_init.ncol() != n_components) {
      Rcpp::stop("`Y_init` has incompatible Metal t-SNE dimensions.");
    }
    for (int i = 0; i < n; ++i) {
      for (int axis = 0; axis < n_components; ++axis) {
        out[static_cast<std::size_t>(i) * n_components + axis] =
          static_cast<float>(y_init(i, axis));
      }
    }
  } else {
    const unsigned int resolved_seed = seed == NA_INTEGER ? 5489u : static_cast<unsigned int>(seed);
    std::mt19937 rng(resolved_seed);
    std::normal_distribution<float> normal(0.0f, 1.0e-4f);
    for (float& value : out) value = normal(rng);
  }
  double means[3] = {};
  for (int i = 0; i < n; ++i) {
    for (int axis = 0; axis < n_components; ++axis) {
      means[axis] += out[
        static_cast<std::size_t>(i) * n_components + axis
      ];
    }
  }
  for (int axis = 0; axis < n_components; ++axis) {
    means[axis] /= static_cast<double>(n);
  }
  for (int i = 0; i < n; ++i) {
    for (int axis = 0; axis < n_components; ++axis) {
      out[static_cast<std::size_t>(i) * n_components + axis] -=
        static_cast<float>(means[axis]);
    }
  }
  return out;
}

const char* metal_embed_kernel_source() {
  return R"METAL(
#include <metal_stdlib>
using namespace metal;

struct EmbedParams {
  uint n;
  uint k;
  uint n_epochs;
  uint negative_sample_rate;
  uint objective;
  uint seed;
  float learning_rate;
  float a;
  float b;
  float max_weight;
  float repulsion_strength;
};

struct RefinePrepareParams {
  uint n_total;
  uint n_rows;
  uint k;
  uint n_epochs;
  float global_mean;
};

struct MatrixMultiplyParams {
  uint left_rows;
  uint left_cols;
  uint right_cols;
  uint transpose_left;
};

struct TsneTransformParams {
  uint n_reference;
  uint n_query;
  uint k;
  uint n_negatives;
  uint seed;
  uint exact_repulsion;
  float learning_rate;
  float exaggeration;
  float momentum;
  float max_grad_norm;
  float max_step_norm;
};

struct OpenTsneMetalParams {
  uint n;
  uint seed;
  float learning_rate;
  float exaggeration;
  float momentum;
  float min_gain;
  float max_step_norm;
  float inv_sum_q;
};

struct OpenTsneFFTGridParams {
  uint n;
  uint grid_size;
  uint fft_size;
  float lower_x;
  float lower_y;
  float inv_spacing;
  float spacing;
  float inv_sum_q;
};

struct OpenTsneLayoutStats {
  float min_x;
  float max_x;
  float min_y;
  float max_y;
  float sum_x;
  float sum_y;
};

uint mix_uint(uint x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

uint deterministic_vertex(uint n, uint seed, uint epoch, uint i, uint edge, uint sample) {
  uint x = seed;
  x ^= epoch * 0x9e3779b9u;
  x ^= (i + 1u) * 0x85ebca6bu;
  x ^= (edge + 1u) * 0xc2b2ae35u;
  x ^= (sample + 1u) * 0x27d4eb2du;
  return mix_uint(x) % n;
}

uint deterministic_edge_vertex(uint n, uint seed, uint epoch,
                               uint edge_low, uint edge_high,
                               uint sample) {
  uint x = seed;
  x ^= epoch * 0x9e3779b9u;
  x ^= (edge_low + 1u) * 0x85ebca6bu;
  x ^= edge_high * 0x7feb352du;
  x ^= (sample + 1u) * 0xc2b2ae35u;
  return mix_uint(x) % n;
}

uint deterministic_reference(uint n, uint seed, uint epoch, uint row, uint sample) {
  uint x = seed;
  x ^= (epoch + 1u) * 0x9e3779b9u;
  x ^= (row + 1u) * 0x85ebca6bu;
  x ^= (sample + 1u) * 0xc2b2ae35u;
  return mix_uint(x) % n;
}

float sign_component(float x) {
  if (x > 0.0f) return 1.0f;
  if (x < 0.0f) return -1.0f;
  return 0.0f;
}

float deterministic_unit_signed(uint seed, uint row, uint component) {
  uint x = seed;
  x ^= (row + 1u) * 0x9e3779b9u;
  x ^= (component + 1u) * 0x85ebca6bu;
  x = mix_uint(x);
  return (float(x & 0x00ffffffu) / 8388608.0f) - 1.0f;
}

float clip4(float x) {
  return clamp(x, -4.0f, 4.0f);
}

// Package-local positive-base power approximation for UMAP force kernels.
// It uses IEEE-754 exponent interpolation, following Schraudolph's published
// fast exponential idea, and is mirrored from the CPU implementation without
// vendoring third-party source.
float fast_positive_pow(float x, float b) {
  if (x <= 0.0f) return 0.0f;
  uint x_bits = as_type<uint>(x);
  const float exponent_bias_word = 1064866805.0f;
  int whole = int(b);
  float fractional = b - float(whole);
  uint interp_bits = uint(
    fractional * (float(x_bits) - exponent_bias_word) + exponent_bias_word
  );
  float fractional_pow = as_type<float>(interp_bits);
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

float attractive_coeff(float d2, float weight, constant EmbedParams& p) {
  if (p.objective == 0u) {
    if (d2 <= 0.0f) return 0.0f;
    float d2b = fast_positive_pow(d2, p.b);
    return -2.0f * p.a * p.b * (d2b / d2) / (p.a * d2b + 1.0f);
  }
  if (p.objective == 1u) return -2.0f * weight / (1.0f + d2);
  if (p.objective == 2u) return -2.0f * weight / (10.0f + d2);
  if (p.objective == 4u) return -2.5f * weight / (0.15f + d2);
  return -2.0f * weight / (1.0f + d2);
}

float repulsive_coeff(float d2, constant EmbedParams& p) {
  if (d2 <= 0.0f) return 0.0f;
  if (p.objective == 0u) {
    float d2b = fast_positive_pow(d2, p.b);
    return p.repulsion_strength * 2.0f * p.b / ((0.001f + d2) * (p.a * d2b + 1.0f));
  }
  if (p.objective == 1u) return p.repulsion_strength * 2.0f / ((1.0f + d2) * (1.0f + d2));
  if (p.objective == 2u) return p.repulsion_strength * 0.2f * 2.0f / (1.0f + d2);
  if (p.objective == 4u) return p.repulsion_strength * 0.8125f / ((0.15f + d2) * (1.0f + d2));
  return p.repulsion_strength * 2.0f / (1.0f + d2);
}

int positive_samples_this_epoch_period(float period, constant EmbedParams& p, uint epoch) {
  if (p.objective != 0u) return 1;
  if (period <= 0.0f || !isfinite(period) || epoch == 0u) return 0;
  float now = float(epoch);
  float previous = float(epoch - 1u);
  int current_sample = int(floor(now / period));
  int previous_sample = int(floor(previous / period));
  int samples = current_sample - previous_sample;
  return samples > 0 ? samples : 0;
}

int negative_samples_this_epoch_period(float period, constant EmbedParams& p, uint epoch) {
  if (p.objective != 0u) return int(p.negative_sample_rate);
  if (period <= 0.0f || !isfinite(period) ||
      p.negative_sample_rate == 0u || epoch == 0u) return 0;
  float now = float(epoch);
  float previous = float(epoch - 1u);
  int current_sample = int(floor(now / period));
  int previous_sample = int(floor(previous / period));
  if (current_sample <= previous_sample) return 0;

  float negative_period = period / float(p.negative_sample_rate);
  if (negative_period <= 0.0f || !isfinite(negative_period)) return 0;
  int current_total = int(floor(
    (now - negative_period) / negative_period));
  int previous_total = 0;
  if (current_sample > 1) {
    float previous_active_epoch = ceil(float(current_sample - 1) * period);
    previous_total = int(floor(
      (previous_active_epoch - negative_period) / negative_period));
  }
  int samples = current_total - previous_total;
  return samples > 0 ? samples : 0;
}

int fixed_delta(float value) {
  constexpr float scale = 65536.0f;
  return int(clamp(value * scale, -2140000000.0f, 2140000000.0f));
}

kernel void embed_epoch_atomic_inplace(
  device atomic_int* layout [[buffer(0)]],
  device const int* neighbors [[buffer(1)]],
  device const float* weights [[buffer(2)]],
  device const float* epochs_per_sample [[buffer(3)]],
  constant EmbedParams& p [[buffer(4)]],
  constant uint& epoch [[buffer(5)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid >= p.n) return;

  constexpr float inv_scale = 1.0f / 65536.0f;
  float alpha = p.learning_rate * (1.0f - float(epoch) / max(1.0f, float(p.n_epochs)));

  for (uint e = 0; e < p.k; ++e) {
    uint pos = gid * p.k + e;
    int nb_i = neighbors[pos];
    if (nb_i < 0 || uint(nb_i) >= p.n || uint(nb_i) == gid) continue;
    float period = epochs_per_sample[pos];
    int positive_samples = positive_samples_this_epoch_period(period, p, epoch);
    if (positive_samples <= 0) continue;

    uint nb = uint(nb_i);
    uint head_base = gid * 2u;
    uint tail_base = nb * 2u;
    float head_x = float(atomic_load_explicit(&layout[head_base], memory_order_relaxed)) * inv_scale;
    float head_y = float(atomic_load_explicit(&layout[head_base + 1u], memory_order_relaxed)) * inv_scale;
    float tail_x = float(atomic_load_explicit(&layout[tail_base], memory_order_relaxed)) * inv_scale;
    float tail_y = float(atomic_load_explicit(&layout[tail_base + 1u], memory_order_relaxed)) * inv_scale;

    float2 diff = float2(head_x - tail_x, head_y - tail_y);
    float d2 = max(1.1920928955078125e-7f, dot(diff, diff));
    float w = weights[pos];
    float coeff = attractive_coeff(d2, w, p);
    float2 attractive = alpha * float2(clip4(coeff * diff.x), clip4(coeff * diff.y));

    atomic_fetch_add_explicit(&layout[head_base], fixed_delta(attractive.x), memory_order_relaxed);
    atomic_fetch_add_explicit(&layout[head_base + 1u], fixed_delta(attractive.y), memory_order_relaxed);
    atomic_fetch_add_explicit(&layout[tail_base], fixed_delta(-attractive.x), memory_order_relaxed);
    atomic_fetch_add_explicit(&layout[tail_base + 1u], fixed_delta(-attractive.y), memory_order_relaxed);

    uint neg_samples = uint(negative_samples_this_epoch_period(period, p, epoch));
    for (uint s = 0; s < neg_samples; ++s) {
      uint neg = deterministic_vertex(p.n, p.seed, epoch, gid, e, s);
      if (neg == gid || neg == nb) continue;
      uint neg_base = neg * 2u;
      head_x = float(atomic_load_explicit(&layout[head_base], memory_order_relaxed)) * inv_scale;
      head_y = float(atomic_load_explicit(&layout[head_base + 1u], memory_order_relaxed)) * inv_scale;
      float neg_x = float(atomic_load_explicit(&layout[neg_base], memory_order_relaxed)) * inv_scale;
      float neg_y = float(atomic_load_explicit(&layout[neg_base + 1u], memory_order_relaxed)) * inv_scale;
      float2 ndiff = float2(head_x - neg_x, head_y - neg_y);
      float nd2 = max(1.1920928955078125e-7f, dot(ndiff, ndiff));
      float rcoeff = repulsive_coeff(nd2, p);
      float2 repulsive = alpha * float2(clip4(rcoeff * ndiff.x), clip4(rcoeff * ndiff.y));
      atomic_fetch_add_explicit(&layout[head_base], fixed_delta(repulsive.x), memory_order_relaxed);
      atomic_fetch_add_explicit(&layout[head_base + 1u], fixed_delta(repulsive.y), memory_order_relaxed);
    }
  }
}

uint clean_metal_hash(uint seed, uint epoch, uint head, uint tail, uint edge, uint sample, uint stream) {
  uint x = seed;
  x ^= (epoch + 1u) * 0x9e3779b9u;
  x ^= (head + 1u) * 0x85ebca6bu;
  x ^= (tail + 1u) * 0xc2b2ae35u;
  x ^= (edge + 1u) * 0x27d4eb2du;
  x ^= (sample + 1u) * 0x165667b1u;
  x ^= (stream + 1u) * 0xd3a2646cu;
  return mix_uint(x);
}

float clean_metal_uniform01(uint seed, uint epoch, uint head, uint tail, uint edge, uint sample, uint stream) {
  return float(clean_metal_hash(seed, epoch, head, tail, edge, sample, stream) & 0x00ffffffu) / 16777216.0f;
}

kernel void embed_epoch_clean_atomic_inplace(
  device atomic_int* layout [[buffer(0)]],
  device const int* neighbors [[buffer(1)]],
  device const float* weights [[buffer(2)]],
  device const float* epochs_per_sample [[buffer(3)]],
  constant EmbedParams& p [[buffer(4)]],
  constant uint& epoch [[buffer(5)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid >= p.n) return;

  constexpr float inv_scale = 1.0f / 65536.0f;
  float progress = float(epoch) / max(1.0f, float(p.n_epochs - 1u));
  float alpha = p.learning_rate * (1.0f - progress);

  for (uint e = 0; e < p.k; ++e) {
    uint pos = gid * p.k + e;
    int nb_i = neighbors[pos];
    if (nb_i < 0 || uint(nb_i) >= p.n || uint(nb_i) == gid) continue;
    uint nb = uint(nb_i);
    float w = weights[pos];
    float edge_prob = clamp(w / max(p.max_weight, 1.0e-6f), 0.0f, 1.0f);
    if (edge_prob < 1.0f && clean_metal_uniform01(p.seed, epoch, gid, nb, e, 0u, 3u) >= edge_prob) continue;

    uint head_base = gid * 2u;
    uint tail_base = nb * 2u;
    float head_x = float(atomic_load_explicit(&layout[head_base], memory_order_relaxed)) * inv_scale;
    float head_y = float(atomic_load_explicit(&layout[head_base + 1u], memory_order_relaxed)) * inv_scale;
    float tail_x = float(atomic_load_explicit(&layout[tail_base], memory_order_relaxed)) * inv_scale;
    float tail_y = float(atomic_load_explicit(&layout[tail_base + 1u], memory_order_relaxed)) * inv_scale;

    float2 diff = float2(head_x - tail_x, head_y - tail_y);
    float d2 = max(1.1920928955078125e-7f, dot(diff, diff));
    float coeff = attractive_coeff(d2, w, p);
    float2 attractive = alpha * float2(clip4(coeff * diff.x), clip4(coeff * diff.y));

    atomic_fetch_add_explicit(&layout[head_base], fixed_delta(attractive.x), memory_order_relaxed);
    atomic_fetch_add_explicit(&layout[head_base + 1u], fixed_delta(attractive.y), memory_order_relaxed);
    atomic_fetch_add_explicit(&layout[tail_base], fixed_delta(-attractive.x), memory_order_relaxed);
    atomic_fetch_add_explicit(&layout[tail_base + 1u], fixed_delta(-attractive.y), memory_order_relaxed);

    for (uint s = 0; s < p.negative_sample_rate; ++s) {
      uint neg = clean_metal_hash(p.seed, epoch, gid, nb, e, s, 17u) % p.n;
      if (neg == gid || neg == nb) continue;
      uint neg_base = neg * 2u;
      head_x = float(atomic_load_explicit(&layout[head_base], memory_order_relaxed)) * inv_scale;
      head_y = float(atomic_load_explicit(&layout[head_base + 1u], memory_order_relaxed)) * inv_scale;
      float neg_x = float(atomic_load_explicit(&layout[neg_base], memory_order_relaxed)) * inv_scale;
      float neg_y = float(atomic_load_explicit(&layout[neg_base + 1u], memory_order_relaxed)) * inv_scale;
      float2 ndiff = float2(head_x - neg_x, head_y - neg_y);
      float nd2 = max(1.1920928955078125e-7f, dot(ndiff, ndiff));
      float rcoeff = repulsive_coeff(nd2, p);
      float2 repulsive = alpha * float2(clip4(rcoeff * ndiff.x), clip4(rcoeff * ndiff.y));
      atomic_fetch_add_explicit(&layout[head_base], fixed_delta(repulsive.x), memory_order_relaxed);
      atomic_fetch_add_explicit(&layout[head_base + 1u], fixed_delta(repulsive.y), memory_order_relaxed);
    }
  }
}

struct UmapCompactEdge {
  uint head;
  uint tail;
  float period;
};

int2 umap_compact_point(device atomic_int* layout, uint v) {
  return int2(
    atomic_load_explicit(layout + 2u * v, memory_order_relaxed),
    atomic_load_explicit(layout + 2u * v + 1u, memory_order_relaxed));
}

// The step was calculated at base. Concurrent edges may already have
// moved the vertex in that direction. Bound their common displacement
// by one clipped gradient, or by this edge's full step if larger.
// An uncontended edge always applies its full fixed-point update.
void umap_compact_commit(device atomic_int* x, int base, int step, int unit) {
  if (!step) return;
  const int bound = step > 0 ? max(step, unit) : min(step, -unit);
  const int end = step > 0 ? min(base, 2147483647 - bound) + bound :
    max(base, (-2147483647 - 1) - bound) + bound;
  int seen = base == end ? atomic_load_explicit(x, memory_order_relaxed) :
    base;
  do {
    if (step > 0 ? seen >= end : seen <= end) return;
    const int next = step > 0 ? min(seen, end - step) + step :
      max(seen, end - step) + step;
    if (atomic_compare_exchange_weak_explicit(x, &seen, next,
        memory_order_relaxed, memory_order_relaxed)) return;
  } while (true);
}

void umap_compact_add(device atomic_int* layout, uint v, int2 base,
                      int2 delta, int unit, uint rows) {
  // Ordinary rows retain the original asynchronous updates. The read-only
  // bitmap follows the coordinates, and may cross the 32-bit word boundary.
  const uint mask = rows == 0u ? 0u : uint(atomic_load_explicit(
    layout + 2ul * rows + (v >> 5u), memory_order_relaxed));
  if (!(mask & (1u << (v & 31u)))) {
    atomic_fetch_add_explicit(layout + 2u * v, delta.x, memory_order_relaxed);
    atomic_fetch_add_explicit(layout + 2u * v + 1u, delta.y,
      memory_order_relaxed);
    return;
  }
  umap_compact_commit(layout + 2u * v, base.x, delta.x, unit);
  umap_compact_commit(layout + 2u * v + 1u, base.y, delta.y, unit);
}

kernel void umap_epoch_compact_edges(
  device atomic_int* layout [[buffer(0)]],
  device const uint* words [[buffer(1)]],
  constant EmbedParams& p [[buffer(2)]],
  constant uint& epoch [[buffer(3)]],
  constant uint& flags [[buffer(4)]],
  uint gid [[thread_position_in_grid]]
) {
  // Guarded layouts include a bitmap after the coordinates.
  const bool packed_heads = (flags & 1u) != 0u;
  const uint guard_rows = (flags & 2u) ? p.n : 0u;
  // In each group of 32 ordered edges, one bit records each row change.
  const uint lane = gid & 31u;
  const uint group = 66u * (gid >> 5u);
  const uint offset = packed_heads ? group + 2u + lane * 2u : gid * 3u + 1u;
  const float period = as_type<float>(words[offset + 1u]);
  if (float(epoch) < period) return;
  const int sample = int(floor(float(epoch) / period));
  if (sample == int(floor(float(epoch - 1u) / period))) return;

  const float alpha = p.learning_rate *
    (1.0f - float(epoch) / float(p.n_epochs));
  constexpr float eps = 1.1920928955078125e-7f;
  constexpr float inv_scale = 1.0f / 65536.0f;
  const uint source = packed_heads
    ? words[group] + popcount(words[group + 1u] & (0xffffffffu >> (31u - lane)))
    : words[gid * 3u];
  const UmapCompactEdge edge = {source, words[offset], period};
  const int2 origin = umap_compact_point(layout, edge.head);
  const int2 tail = umap_compact_point(layout, edge.tail);
  const int unit = fixed_delta(4.0f * alpha);
  float2 head = float2(origin) * inv_scale;
  const float2 diff = head - float2(tail) * inv_scale;
  const float attraction = attractive_coeff(max(eps, dot(diff, diff)), 1, p);
  const float2 change = clamp(attraction * diff, -4.0f, 4.0f) * alpha;
  int2 delta = int2(fixed_delta(change.x), fixed_delta(change.y));
  umap_compact_add(layout, edge.tail, tail, -delta, unit, guard_rows);
  head += float2(delta) * inv_scale;

  if (p.negative_sample_rate > 0u) {
    const float neg_period = period / float(p.negative_sample_rate);
    const int count = int(floor((float(epoch) - neg_period) / neg_period));
    const float prev = ceil(float(sample - 1) * period);
    const int previous = sample == 1 ? 0 :
      int(floor((prev - neg_period) / neg_period));
    for (int j = 0; j < count - previous; ++j) {
      const uint other = deterministic_vertex(
        p.n, p.seed, epoch, edge.head, edge.tail, uint(j));
      if (other == edge.head || other == edge.tail) continue;
      const int2 point = umap_compact_point(layout, other);
      const float2 d = head - float2(point) * inv_scale;
      const float repulsion = repulsive_coeff(max(eps, dot(d, d)), p);
      const float2 move = clamp(repulsion * d, -4.0f, 4.0f) * alpha;
      const int2 step = int2(fixed_delta(move.x), fixed_delta(move.y));
      delta += step;
      head += float2(step) * inv_scale;
    }
  }
  umap_compact_add(layout, edge.head, origin, delta, unit, guard_rows);
}

kernel void embed_epoch_clean_snapshot(
  device const int* layout [[buffer(0)]],
  device atomic_int* delta [[buffer(1)]],
  device const int* neighbors [[buffer(2)]],
  device const float* weights [[buffer(3)]],
  constant EmbedParams& p [[buffer(4)]],
  constant uint& epoch [[buffer(5)]],
  constant uint& n_components [[buffer(6)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid >= p.n) return;
  constexpr float inv_scale = 1.0f / 65536.0f;
  float alpha = p.learning_rate *
    (1.0f - float(epoch) / max(1.0f, float(p.n_epochs - 1u)));
  uint head_base = gid * n_components;
  float head[3];
  for (uint axis = 0u; axis < n_components; ++axis) {
    head[axis] = float(layout[head_base + axis]) * inv_scale;
  }
  for (uint e = 0u; e < p.k; ++e) {
    uint pos = gid * p.k + e;
    int nb_i = neighbors[pos];
    if (nb_i < 0 || uint(nb_i) >= p.n || uint(nb_i) == gid) continue;
    uint nb = uint(nb_i);
    float w = weights[pos];
    float probability = clamp(w / max(p.max_weight, 1.0e-6f),
                              0.0f, 1.0f);
    if (probability < 1.0f && clean_metal_uniform01(
          p.seed, epoch, gid, nb, e, 0u, 3u) >= probability) continue;

    uint tail_base = nb * n_components;
    float diff[3];
    float d2 = 0.0f;
    for (uint axis = 0u; axis < n_components; ++axis) {
      diff[axis] = head[axis] -
        float(layout[tail_base + axis]) * inv_scale;
      d2 += diff[axis] * diff[axis];
    }
    float coeff = attractive_coeff(
      max(1.1920928955078125e-7f, d2), w, p);
    for (uint axis = 0u; axis < n_components; ++axis) {
      int update = fixed_delta(alpha * clip4(coeff * diff[axis]));
      atomic_fetch_add_explicit(&delta[head_base + axis],
                                update, memory_order_relaxed);
      atomic_fetch_add_explicit(&delta[tail_base + axis],
                                -update, memory_order_relaxed);
    }

    for (uint s = 0u; s < p.negative_sample_rate; ++s) {
      uint neg = clean_metal_hash(
        p.seed, epoch, gid, nb, e, s, 17u) % p.n;
      if (neg == gid || neg == nb) continue;
      uint neg_base = neg * n_components;
      float ndiff[3];
      float nd2 = 0.0f;
      for (uint axis = 0u; axis < n_components; ++axis) {
        ndiff[axis] = head[axis] -
          float(layout[neg_base + axis]) * inv_scale;
        nd2 += ndiff[axis] * ndiff[axis];
      }
      float rcoeff = repulsive_coeff(
        max(1.1920928955078125e-7f, nd2), p);
      for (uint axis = 0u; axis < n_components; ++axis) {
        int update = fixed_delta(alpha * clip4(rcoeff * ndiff[axis]));
        atomic_fetch_add_explicit(&delta[head_base + axis],
                                  update, memory_order_relaxed);
      }
    }
  }
}

kernel void embed_apply_snapshot_delta(
  device int* layout [[buffer(0)]],
  device const atomic_int* delta [[buffer(1)]],
  constant uint& n_values [[buffer(2)]],
  uint pos [[thread_position_in_grid]]
) {
  if (pos >= n_values) return;
  layout[pos] += atomic_load_explicit(&delta[pos],
                                     memory_order_relaxed);
}

kernel void massive_umap_batch(
  device atomic_int* layout [[buffer(0)]],
  device const int* heads [[buffer(1)]],
  device const int* tails [[buffer(2)]],
  device const int* negative_counts [[buffer(3)]],
  device uint* completed [[buffer(4)]],
  constant EmbedParams& p [[buffer(5)]],
  constant uint& epoch [[buffer(6)]],
  constant uint& count [[buffer(7)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid >= count) return;
  const uint head = uint(heads[gid]);
  const uint tail = uint(tails[gid]);
  const uint hb = 2u * head;
  const uint tb = 2u * tail;
  constexpr float scale = 1.0f / 65536.0f;
  const float alpha = p.learning_rate *
    (1.0f - float(epoch) / float(p.n_epochs));
  float2 a = float2(
    float(atomic_load_explicit(&layout[hb],
      memory_order_relaxed)),
    float(atomic_load_explicit(&layout[hb + 1u],
      memory_order_relaxed))) * scale;
  float2 b = float2(
    float(atomic_load_explicit(&layout[tb],
      memory_order_relaxed)),
    float(atomic_load_explicit(&layout[tb + 1u],
      memory_order_relaxed))) * scale;
  float2 diff = a - b;
  float d2 = dot(diff, diff);
  if (d2 > 0.0f) {
    float coeff = attractive_coeff(d2, 1.0f, p);
    float2 delta = alpha * float2(
      clip4(coeff * diff.x), clip4(coeff * diff.y));
    atomic_fetch_add_explicit(&layout[hb],
      fixed_delta(delta.x), memory_order_relaxed);
    atomic_fetch_add_explicit(&layout[hb + 1u],
      fixed_delta(delta.y), memory_order_relaxed);
    atomic_fetch_add_explicit(&layout[tb],
      fixed_delta(-delta.x), memory_order_relaxed);
    atomic_fetch_add_explicit(&layout[tb + 1u],
      fixed_delta(-delta.y), memory_order_relaxed);
  }
  uint done = 0u;
  for (int s = 0; s < negative_counts[gid]; ++s) {
    const uint neg = deterministic_vertex(p.n, p.seed,
      epoch, head, tail, uint(s));
    if (neg == head) continue;
    const uint nb = 2u * neg;
    a = float2(
      float(atomic_load_explicit(&layout[hb],
        memory_order_relaxed)),
      float(atomic_load_explicit(&layout[hb + 1u],
        memory_order_relaxed))) * scale;
    b = float2(
      float(atomic_load_explicit(&layout[nb],
        memory_order_relaxed)),
      float(atomic_load_explicit(&layout[nb + 1u],
        memory_order_relaxed))) * scale;
    diff = a - b;
    d2 = dot(diff, diff);
    if (d2 > 0.0f) {
      float coeff = repulsive_coeff(d2, p);
      float2 delta = alpha * float2(
        clip4(coeff * diff.x), clip4(coeff * diff.y));
      atomic_fetch_add_explicit(&layout[hb],
        fixed_delta(delta.x), memory_order_relaxed);
      atomic_fetch_add_explicit(&layout[hb + 1u],
        fixed_delta(delta.y), memory_order_relaxed);
    }
    ++done;
  }
  completed[gid] = done;
}

float3 load_layout_3d(device atomic_int* layout, uint row) {
  constexpr float inv_scale = 1.0f / 65536.0f;
  uint base = row * 3u;
  return float3(
    float(atomic_load_explicit(&layout[base],
                               memory_order_relaxed)) * inv_scale,
    float(atomic_load_explicit(&layout[base + 1u],
                               memory_order_relaxed)) * inv_scale,
    float(atomic_load_explicit(&layout[base + 2u],
                               memory_order_relaxed)) * inv_scale
  );
}

void add_layout_3d(device atomic_int* layout, uint row, float3 delta) {
  uint base = row * 3u;
  atomic_fetch_add_explicit(&layout[base], fixed_delta(delta.x),
                            memory_order_relaxed);
  atomic_fetch_add_explicit(&layout[base + 1u], fixed_delta(delta.y),
                            memory_order_relaxed);
  atomic_fetch_add_explicit(&layout[base + 2u], fixed_delta(delta.z),
                            memory_order_relaxed);
}

kernel void massive_umap_batch_3d(
  device atomic_int* layout [[buffer(0)]],
  device const int* heads [[buffer(1)]],
  device const int* tails [[buffer(2)]],
  device const int* negative_counts [[buffer(3)]],
  device uint* completed [[buffer(4)]],
  constant EmbedParams& p [[buffer(5)]],
  constant uint& epoch [[buffer(6)]],
  constant uint& count [[buffer(7)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid >= count) return;
  const uint head = uint(heads[gid]);
  const uint tail = uint(tails[gid]);
  const float alpha = p.learning_rate *
    (1.0f - float(epoch) / float(p.n_epochs));
  float3 diff = load_layout_3d(layout, head) -
    load_layout_3d(layout, tail);
  float d2 = dot(diff, diff);
  if (d2 > 0.0f) {
    float coeff = attractive_coeff(d2, 1.0f, p);
    float3 delta = alpha * clamp(coeff * diff, -4.0f, 4.0f);
    add_layout_3d(layout, head, delta);
    add_layout_3d(layout, tail, -delta);
  }
  uint done = 0u;
  for (int s = 0; s < negative_counts[gid]; ++s) {
    const uint neg = deterministic_vertex(p.n, p.seed,
      epoch, head, tail, uint(s));
    if (neg == head) continue;
    diff = load_layout_3d(layout, head) -
      load_layout_3d(layout, neg);
    d2 = dot(diff, diff);
    if (d2 > 0.0f) {
      float coeff = repulsive_coeff(d2, p);
      add_layout_3d(layout, head,
        alpha * clamp(coeff * diff, -4.0f, 4.0f));
    }
    ++done;
  }
  completed[gid] = done;
}

uint umap_snapshot_negative(uint rows, uint seed, uint epoch,
    uint low, uint high, uint sample) {
  return deterministic_edge_vertex(rows, seed, epoch, low, high, sample);
}

ulong umap_snapshot_mix(ulong x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ul;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebul;
  return x ^ (x >> 31);
}

ulong umap_snapshot_negative(ulong rows, uint seed, uint epoch,
    uint low, uint high, uint sample) {
  if (rows <= ulong(0xffffffffu)) {
    return umap_snapshot_negative(uint(rows), seed, epoch, low, high, sample);
  }
  const ulong ordinal = (ulong(high) << 32) | low;
  const ulong run = (ulong(seed) << 32) | epoch;
  ulong counter = umap_snapshot_mix(ordinal) ^ umap_snapshot_mix(run) ^
    umap_snapshot_mix(ulong(sample) + 0xd1b54a32d192ed03ul);
  const ulong threshold = (ulong(0) - rows) % rows;
  ulong draw = umap_snapshot_mix(counter);
  while (draw < threshold) {
    counter += 0x9e3779b97f4a7c15ul;
    draw = umap_snapshot_mix(counter);
  }
  return draw % rows;
}

template <typename Offset>
Offset umap_snapshot_base(Offset row, uint dimensions) {
  return row * dimensions;
}

uint umap_q16_crossing(int before, int update, uint slot) {
  if (update > 0 && before > 2147483647 - update) return slot;
  if (update < 0 && before < (-2147483647 - 1) - update) return slot << 1;
  return 0u;
}

uint umap_checked_q16_add(device atomic_uint* position, int update,
    uint slot) {
  const uint before = atomic_fetch_add_explicit(position,
    as_type<uint>(update), memory_order_relaxed);
  return umap_q16_crossing(as_type<int>(before), update, slot);
}

uint umap_checked_q16_local(thread uint& value, int update) {
  const uint before = value;
  value += as_type<uint>(update);
  return umap_q16_crossing(as_type<int>(before), update, 1u << 28);
}

float umap_radial_coefficient(float coefficient, float distance) {
  if (isfinite(coefficient) && coefficient * coefficient * distance > 16.0f) {
    return copysign(4.0f / sqrt(distance), coefficient);
  }
  return coefficient;
}

uint umap_q16_encode(float value, thread int& update) {
  const float fixed = value * 65536.0f;
  if (!isfinite(fixed) || fabs(fixed) >= 2147483648.0f) {
    update = 0;
    return 1u << 27;
  }
  update = int(fixed);
  return 0u;
}

template <typename Id, typename Offset>
void massive_umap_snapshot_impl(device const int* layout,
    device atomic_uint* delta, device const Id* heads, device const Id* tails,
    device const int* negative_counts, device const uint* edge_ordinals,
    device uint* completed, constant EmbedParams& p, uint epoch, uint count,
    uint dimensions, uint gid, Offset rows, device const uint2* slots) {
  if (gid >= count) return;
  uint faults = 0u;
  const Offset head = Offset(heads[gid]);
  const Offset tail = Offset(tails[gid]);
  const Offset hb = umap_snapshot_base(head, dimensions);
  const Offset tb = umap_snapshot_base(tail, dimensions);
  const uint hd = slots[gid].x * dimensions;
  const uint td = slots[gid].y * dimensions;
  constexpr float scale = 1.0f / 65536.0f;
  const float alpha = p.learning_rate *
    (1.0f - float(epoch) / float(p.n_epochs));
  uint source_updates[3] = {0u, 0u, 0u};
  float head_pos[3];
  float diff[3];
  float d2 = 0.0f;
  for (uint axis = 0u; axis < dimensions; ++axis) {
    head_pos[axis] = float(layout[hb + axis]) * scale;
    diff[axis] = head_pos[axis] -
      float(layout[tb + axis]) * scale;
    d2 += diff[axis] * diff[axis];
  }
  if (d2 > 0.0f) {
    const float coeff = umap_radial_coefficient(
      attractive_coeff(d2, 1.0f, p), d2);
    for (uint axis = 0u; axis < dimensions; ++axis) {
      int update = 0;
      faults |= umap_q16_encode(alpha * coeff * diff[axis], update);
      faults |= umap_checked_q16_local(source_updates[axis], update);
      faults |= umap_checked_q16_add(&delta[td + axis], -update, 1u << 28);
    }
  }
  uint done = 0u;
  for (int sample = 0; sample < negative_counts[gid]; ++sample) {
    const Offset neg = umap_snapshot_negative(rows, p.seed,
      epoch, edge_ordinals[2u * gid],
      edge_ordinals[2u * gid + 1u], uint(sample));
    if (neg == head) continue;
    const Offset nb = umap_snapshot_base(neg, dimensions);
    float negative_d2 = 0.0f;
    for (uint axis = 0u; axis < dimensions; ++axis) {
      diff[axis] = head_pos[axis] -
        float(layout[nb + axis]) * scale;
      negative_d2 += diff[axis] * diff[axis];
    }
    if (negative_d2 > 0.0f) {
      const float coeff = umap_radial_coefficient(
        repulsive_coeff(negative_d2, p), negative_d2);
      for (uint axis = 0u; axis < dimensions; ++axis) {
        int update = 0;
        faults |= umap_q16_encode(alpha * coeff * diff[axis], update);
        faults |= umap_checked_q16_local(source_updates[axis], update);
      }
    }
    ++done;
  }
  for (uint axis = 0u; axis < dimensions; ++axis) {
    if (source_updates[axis] != 0u) {
      faults |= umap_checked_q16_add(&delta[hd + axis],
        as_type<int>(source_updates[axis]), 1u << 28);
    }
  }
  completed[gid] = done | faults;
}

template <typename Id, typename Offset>
void massive_umap_apply_impl(device atomic_uint* layout,
    device atomic_uint* delta, device const Id* heads, device const Id* tails,
    device uint* completed, uint count, uint dimensions, uint gid,
    device const uint2* slots) {
  if (gid >= count) return;
  uint faults = 0u;
  const Offset vertices[2] = {Offset(heads[gid]), Offset(tails[gid])};
  // Only heads and positive tails can receive updates. Exchange each
  // accumulated value once even when many edges share the same vertex.
  const uint2 local_slots = slots[gid];
  for (uint endpoint = 0; endpoint < 2u; ++endpoint) {
    const Offset base = umap_snapshot_base(vertices[endpoint], dimensions);
    const uint local_base = local_slots[endpoint] * dimensions;
    for (uint axis = 0; axis < dimensions; ++axis) {
      const Offset pos = base + axis;
      const int update = as_type<int>(atomic_exchange_explicit(
        &delta[local_base + axis], 0u, memory_order_relaxed));
      if (update != 0) {
        faults |= umap_checked_q16_add(&layout[pos], update, 1u << 30);
      }
    }
  }
  completed[gid] |= faults;
}

kernel void massive_umap_batch_snapshot(
  device const int* layout [[buffer(0)]],
  device atomic_uint* delta [[buffer(1)]],
  device const int* heads [[buffer(2)]],
  device const int* tails [[buffer(3)]],
  device const int* negative_counts [[buffer(4)]],
  device const uint* edge_ordinals [[buffer(5)]],
  device uint* completed [[buffer(6)]],
  constant EmbedParams& p [[buffer(7)]],
  constant uint& epoch [[buffer(8)]],
  constant uint& count [[buffer(9)]],
  constant uint& dimensions [[buffer(10)]],
  device const uint2* slots [[buffer(12)]],
  uint gid [[thread_position_in_grid]]
) {
  massive_umap_snapshot_impl<int, uint>(layout, delta, heads, tails,
    negative_counts, edge_ordinals, completed, p, epoch, count,
    dimensions, gid, p.n, slots);
}

kernel void massive_umap_apply_batch_delta(
  device atomic_uint* layout [[buffer(0)]],
  device atomic_uint* delta [[buffer(1)]],
  device const int* heads [[buffer(2)]],
  device const int* tails [[buffer(3)]],
  constant uint& count [[buffer(4)]],
  constant uint& dimensions [[buffer(5)]],
  device uint* completed [[buffer(6)]],
  device const uint2* slots [[buffer(7)]],
  uint gid [[thread_position_in_grid]]
) {
  massive_umap_apply_impl<int, uint>(layout, delta, heads, tails,
    completed, count, dimensions, gid, slots);
}

kernel void massive_umap_batch_snapshot_u32(
  device const int* layout [[buffer(0)]],
  device atomic_uint* delta [[buffer(1)]],
  device const uint* heads [[buffer(2)]],
  device const uint* tails [[buffer(3)]],
  device const int* negative_counts [[buffer(4)]],
  device const uint* edge_ordinals [[buffer(5)]],
  device uint* completed [[buffer(6)]],
  constant EmbedParams& p [[buffer(7)]],
  constant uint& epoch [[buffer(8)]],
  constant uint& count [[buffer(9)]],
  constant uint& dimensions [[buffer(10)]],
  constant ulong& rows [[buffer(11)]],
  device const uint2* slots [[buffer(12)]],
  uint gid [[thread_position_in_grid]]
) {
  massive_umap_snapshot_impl<uint, ulong>(layout, delta, heads, tails,
    negative_counts, edge_ordinals, completed, p, epoch, count,
    dimensions, gid, rows, slots);
}

kernel void massive_umap_apply_batch_delta_u32(
  device atomic_uint* layout [[buffer(0)]],
  device atomic_uint* delta [[buffer(1)]],
  device const uint* heads [[buffer(2)]],
  device const uint* tails [[buffer(3)]],
  constant uint& count [[buffer(4)]],
  constant uint& dimensions [[buffer(5)]],
  device uint* completed [[buffer(6)]],
  device const uint2* slots [[buffer(7)]],
  uint gid [[thread_position_in_grid]]
) {
  massive_umap_apply_impl<uint, ulong>(layout, delta, heads, tails,
    completed, count, dimensions, gid, slots);
}

kernel void massive_umap_batch_snapshot_u64(
  device const int* layout [[buffer(0)]],
  device atomic_uint* delta [[buffer(1)]],
  device const ulong* heads [[buffer(2)]],
  device const ulong* tails [[buffer(3)]],
  device const int* negative_counts [[buffer(4)]],
  device const uint* edge_ordinals [[buffer(5)]],
  device uint* completed [[buffer(6)]],
  constant EmbedParams& p [[buffer(7)]],
  constant uint& epoch [[buffer(8)]],
  constant uint& count [[buffer(9)]],
  constant uint& dimensions [[buffer(10)]],
  constant ulong& rows [[buffer(11)]],
  device const uint2* slots [[buffer(12)]],
  uint gid [[thread_position_in_grid]]
) {
  massive_umap_snapshot_impl<ulong, ulong>(layout, delta, heads, tails,
    negative_counts, edge_ordinals, completed, p, epoch, count,
    dimensions, gid, rows, slots);
}

kernel void massive_umap_apply_batch_delta_u64(
  device atomic_uint* layout [[buffer(0)]],
  device atomic_uint* delta [[buffer(1)]],
  device const ulong* heads [[buffer(2)]],
  device const ulong* tails [[buffer(3)]],
  constant uint& count [[buffer(4)]],
  constant uint& dimensions [[buffer(5)]],
  device uint* completed [[buffer(6)]],
  device const uint2* slots [[buffer(7)]],
  uint gid [[thread_position_in_grid]]
) {
  massive_umap_apply_impl<ulong, ulong>(layout, delta, heads, tails,
    completed, count, dimensions, gid, slots);
}

void embed_epoch_atomic_3d_impl(
  device atomic_int* layout, device const int* neighbors,
  device const float* weights, device const float* periods,
  constant EmbedParams& p, uint epoch, uint gid, bool clean
) {
  if (gid >= p.n) return;
  float progress = clean ?
    float(epoch) / max(1.0f, float(p.n_epochs - 1u)) :
    float(epoch) / max(1.0f, float(p.n_epochs));
  float alpha = p.learning_rate * (1.0f - progress);
  for (uint e = 0; e < p.k; ++e) {
    uint pos = gid * p.k + e;
    int nb_i = neighbors[pos];
    if (nb_i < 0 || uint(nb_i) >= p.n || uint(nb_i) == gid) continue;
    uint nb = uint(nb_i);
    float period = periods[pos];
    if (clean) {
      float probability = clamp(weights[pos] /
        max(p.max_weight, 1.0e-6f), 0.0f, 1.0f);
      if (probability < 1.0f && clean_metal_uniform01(
          p.seed, epoch, gid, nb, e, 0u, 3u) >= probability) continue;
    } else if (positive_samples_this_epoch_period(
        period, p, epoch) <= 0) {
      continue;
    }
    float3 diff = load_layout_3d(layout, gid) -
      load_layout_3d(layout, nb);
    float d2 = max(1.1920928955078125e-7f, dot(diff, diff));
    float coeff = attractive_coeff(d2, weights[pos], p);
    float3 delta = alpha * clamp(coeff * diff, -4.0f, 4.0f);
    add_layout_3d(layout, gid, delta);
    add_layout_3d(layout, nb, -delta);
    uint neg_samples = clean ? p.negative_sample_rate :
      uint(negative_samples_this_epoch_period(period, p, epoch));
    for (uint s = 0; s < neg_samples; ++s) {
      uint neg = clean ? clean_metal_hash(
        p.seed, epoch, gid, nb, e, s, 17u) % p.n :
        deterministic_vertex(p.n, p.seed, epoch, gid, e, s);
      if (neg == gid || neg == nb) continue;
      float3 ndiff = load_layout_3d(layout, gid) -
        load_layout_3d(layout, neg);
      float nd2 = max(1.1920928955078125e-7f,
                      dot(ndiff, ndiff));
      float rcoeff = repulsive_coeff(nd2, p);
      add_layout_3d(layout, gid,
                    alpha * clamp(rcoeff * ndiff, -4.0f, 4.0f));
    }
  }
}

kernel void embed_epoch_atomic_3d(
  device atomic_int* layout [[buffer(0)]],
  device const int* neighbors [[buffer(1)]],
  device const float* weights [[buffer(2)]],
  device const float* periods [[buffer(3)]],
  constant EmbedParams& p [[buffer(4)]],
  constant uint& epoch [[buffer(5)]],
  uint gid [[thread_position_in_grid]]
) {
  embed_epoch_atomic_3d_impl(layout, neighbors, weights, periods,
                             p, epoch, gid, false);
}

kernel void embed_epoch_clean_atomic_3d(
  device atomic_int* layout [[buffer(0)]],
  device const int* neighbors [[buffer(1)]],
  device const float* weights [[buffer(2)]],
  device const float* periods [[buffer(3)]],
  constant EmbedParams& p [[buffer(4)]],
  constant uint& epoch [[buffer(5)]],
  uint gid [[thread_position_in_grid]]
) {
  embed_epoch_atomic_3d_impl(layout, neighbors, weights, periods,
                             p, epoch, gid, true);
}

kernel void umap_refine_prepare_rows(
  device const int* row_ids [[buffer(0)]],
  device const int* neighbors [[buffer(1)]],
  device const float* distances [[buffer(2)]],
  device float* weights [[buffer(3)]],
  device float* epochs_per_sample [[buffer(4)]],
  constant RefinePrepareParams& p [[buffer(5)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid >= p.n_rows) return;

  uint row = uint(row_ids[gid]);
  uint base = gid * p.k;
  float rho = INFINITY;
  float row_sum = 0.0f;
  uint row_count = 0u;

  for (uint e = 0; e < p.k; ++e) {
    float d = distances[base + e];
    if (!isfinite(d)) continue;
    if (d >= 0.0f) {
      row_sum += d;
      row_count += 1u;
    }
    if (d > 0.0f && d < rho) rho = d;
  }
  if (!isfinite(rho)) rho = 0.0f;

  float target = log2(max(1.0f, float(p.k)));
  float lo = 0.0f;
  float hi = INFINITY;
  float sigma = 1.0f;
  float best_sigma = sigma;
  float best_diff = INFINITY;

  for (uint iter = 0u; iter < 64u; ++iter) {
    float psum = 0.0f;
    float safe_sigma = max(sigma, 1.0e-12f);
    for (uint e = 0; e < p.k; ++e) {
      float raw = distances[base + e];
      if (!isfinite(raw)) continue;
      float d = raw - rho;
      psum += d <= 0.0f ? 1.0f : exp(-d / safe_sigma);
    }
    float diff = abs(psum - target);
    if (diff < best_diff) {
      best_diff = diff;
      best_sigma = sigma;
    }
    if (psum > target) {
      hi = sigma;
      sigma = 0.5f * (lo + hi);
    } else {
      lo = sigma;
      sigma = isinf(hi) ? sigma * 2.0f : 0.5f * (lo + hi);
    }
    if (diff < 1.0e-5f) break;
  }

  float row_mean = row_count > 0u ? row_sum / float(row_count) : p.global_mean;
  float sigma_floor = 1.0e-3f * (rho > 0.0f ? row_mean : p.global_mean);
  best_sigma = max(max(best_sigma, sigma_floor), 1.0e-12f);

  for (uint e = 0; e < p.k; ++e) {
    uint pos = base + e;
    int nb_i = neighbors[pos];
    float d = distances[pos];
    float w = 0.0f;
    if (nb_i >= 0 && uint(nb_i) < p.n_total && uint(nb_i) != row &&
        isfinite(d) && d >= 0.0f) {
      w = d <= rho ? 1.0f : exp(-(d - rho) / best_sigma);
      if (!isfinite(w) || w <= 0.0f) w = 0.0f;
    }
    weights[pos] = w;
    epochs_per_sample[pos] = w > 0.0f ? 1.0f / max(w, 1.0e-6f) : 0.0f;
  }
}

kernel void umap_refine_rows_atomic_inplace(
  device atomic_int* layout [[buffer(0)]],
  device const int* row_ids [[buffer(1)]],
  device const int* neighbors [[buffer(2)]],
  device const float* weights [[buffer(3)]],
  device const float* epochs_per_sample [[buffer(4)]],
  constant EmbedParams& p [[buffer(5)]],
  constant uint& n_rows [[buffer(6)]],
  constant uint& epoch [[buffer(7)]],
  device const uchar* update_mask [[buffer(8)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid >= n_rows) return;

  constexpr float inv_scale = 1.0f / 65536.0f;
  float alpha = p.learning_rate * (1.0f - float(epoch) / max(1.0f, float(p.n_epochs)));
  uint row = uint(row_ids[gid]);
  if (row >= p.n) return;
  uint head_base = row * 2u;

  for (uint e = 0; e < p.k; ++e) {
    uint pos = gid * p.k + e;
    int nb_i = neighbors[pos];
    if (nb_i < 0 || uint(nb_i) >= p.n || uint(nb_i) == row) continue;
    float period = epochs_per_sample[pos];
    int positive_samples = positive_samples_this_epoch_period(period, p, epoch);
    if (positive_samples <= 0) continue;

    uint nb = uint(nb_i);
    uint tail_base = nb * 2u;
    float head_x = float(atomic_load_explicit(&layout[head_base], memory_order_relaxed)) * inv_scale;
    float head_y = float(atomic_load_explicit(&layout[head_base + 1u], memory_order_relaxed)) * inv_scale;
    float tail_x = float(atomic_load_explicit(&layout[tail_base], memory_order_relaxed)) * inv_scale;
    float tail_y = float(atomic_load_explicit(&layout[tail_base + 1u], memory_order_relaxed)) * inv_scale;

    float2 diff = float2(head_x - tail_x, head_y - tail_y);
    float d2 = max(1.1920928955078125e-7f, dot(diff, diff));
    float coeff = attractive_coeff(d2, weights[pos], p);
    float2 attractive = alpha * float2(clip4(coeff * diff.x), clip4(coeff * diff.y));

    atomic_fetch_add_explicit(&layout[head_base], fixed_delta(attractive.x), memory_order_relaxed);
    atomic_fetch_add_explicit(&layout[head_base + 1u], fixed_delta(attractive.y), memory_order_relaxed);
    if (update_mask[nb] != uchar(0)) {
      atomic_fetch_add_explicit(&layout[tail_base], fixed_delta(-attractive.x), memory_order_relaxed);
      atomic_fetch_add_explicit(&layout[tail_base + 1u], fixed_delta(-attractive.y), memory_order_relaxed);
    }

    uint neg_samples = uint(negative_samples_this_epoch_period(period, p, epoch));
    for (uint s = 0; s < neg_samples; ++s) {
      uint neg = deterministic_vertex(p.n, p.seed, epoch, row, e, s);
      if (neg == row || neg == nb) continue;
      uint neg_base = neg * 2u;
      head_x = float(atomic_load_explicit(&layout[head_base], memory_order_relaxed)) * inv_scale;
      head_y = float(atomic_load_explicit(&layout[head_base + 1u], memory_order_relaxed)) * inv_scale;
      float neg_x = float(atomic_load_explicit(&layout[neg_base], memory_order_relaxed)) * inv_scale;
      float neg_y = float(atomic_load_explicit(&layout[neg_base + 1u], memory_order_relaxed)) * inv_scale;
      float2 ndiff = float2(head_x - neg_x, head_y - neg_y);
      float nd2 = max(1.1920928955078125e-7f, dot(ndiff, ndiff));
      float rcoeff = repulsive_coeff(nd2, p);
      float2 repulsive = alpha * float2(clip4(rcoeff * ndiff.x), clip4(rcoeff * ndiff.y));
      atomic_fetch_add_explicit(&layout[head_base], fixed_delta(repulsive.x), memory_order_relaxed);
      atomic_fetch_add_explicit(&layout[head_base + 1u], fixed_delta(repulsive.y), memory_order_relaxed);
    }
  }
}

float3 load_refine_position_3d(device atomic_int* layout, uint base) {
  constexpr float inv_scale = 1.0f / 65536.0f;
  return float3(
    float(atomic_load_explicit(&layout[base], memory_order_relaxed)) *
      inv_scale,
    float(atomic_load_explicit(&layout[base + 1u], memory_order_relaxed)) *
      inv_scale,
    float(atomic_load_explicit(&layout[base + 2u], memory_order_relaxed)) *
      inv_scale);
}

void add_refine_position_3d(device atomic_int* layout, uint base,
                            float3 delta) {
  atomic_fetch_add_explicit(
    &layout[base], fixed_delta(delta.x), memory_order_relaxed);
  atomic_fetch_add_explicit(
    &layout[base + 1u], fixed_delta(delta.y), memory_order_relaxed);
  atomic_fetch_add_explicit(
    &layout[base + 2u], fixed_delta(delta.z), memory_order_relaxed);
}

kernel void umap_refine_rows_atomic_inplace_3d(
  device atomic_int* layout [[buffer(0)]],
  device const int* row_ids [[buffer(1)]],
  device const int* neighbors [[buffer(2)]],
  device const float* weights [[buffer(3)]],
  device const float* epochs_per_sample [[buffer(4)]],
  constant EmbedParams& p [[buffer(5)]],
  constant uint& n_rows [[buffer(6)]],
  constant uint& epoch [[buffer(7)]],
  device const uchar* update_mask [[buffer(8)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid >= n_rows) return;
  uint row = uint(row_ids[gid]);
  if (row >= p.n) return;
  uint head_base = row * 3u;
  float alpha = p.learning_rate *
    (1.0f - float(epoch) / max(1.0f, float(p.n_epochs)));

  for (uint e = 0u; e < p.k; ++e) {
    uint pos = gid * p.k + e;
    int nb_i = neighbors[pos];
    if (nb_i < 0 || uint(nb_i) >= p.n || uint(nb_i) == row) continue;
    float period = epochs_per_sample[pos];
    int positive_samples = positive_samples_this_epoch_period(
      period, p, epoch);
    if (positive_samples <= 0) continue;

    uint nb = uint(nb_i);
    uint tail_base = nb * 3u;
    for (int sample = 0; sample < positive_samples; ++sample) {
      float3 diff = load_refine_position_3d(layout, head_base) -
        load_refine_position_3d(layout, tail_base);
      float d2 = max(1.1920928955078125e-7f, dot(diff, diff));
      float coeff = attractive_coeff(d2, weights[pos], p);
      float3 attractive = alpha * float3(
        clip4(coeff * diff.x), clip4(coeff * diff.y),
        clip4(coeff * diff.z));
      add_refine_position_3d(layout, head_base, attractive);
      if (update_mask[nb] != uchar(0)) {
        add_refine_position_3d(layout, tail_base, -attractive);
      }
    }

    uint neg_samples = uint(negative_samples_this_epoch_period(
      period, p, epoch));
    for (uint sample = 0u; sample < neg_samples; ++sample) {
      uint neg = deterministic_vertex(p.n, p.seed, epoch, row, e, sample);
      if (neg == row || neg == nb) continue;
      float3 diff = load_refine_position_3d(layout, head_base) -
        load_refine_position_3d(layout, neg * 3u);
      float d2 = max(1.1920928955078125e-7f, dot(diff, diff));
      float coeff = repulsive_coeff(d2, p);
      float3 repulsive = alpha * float3(
        clip4(coeff * diff.x), clip4(coeff * diff.y),
        clip4(coeff * diff.z));
      add_refine_position_3d(layout, head_base, repulsive);
    }
  }
}

kernel void matrix_multiply(
  device const float* left [[buffer(0)]],
  device const float* right [[buffer(1)]],
  device float* out [[buffer(2)]],
  constant MatrixMultiplyParams& p [[buffer(3)]],
  uint2 gid [[thread_position_in_grid]]
) {
  uint row = gid.y;
  uint col = gid.x;
  uint out_rows = p.transpose_left == 0u ? p.left_rows : p.left_cols;
  uint inner = p.transpose_left == 0u ? p.left_cols : p.left_rows;
  if (row >= out_rows || col >= p.right_cols) return;

  float total = 0.0f;
  if (p.transpose_left != 0u) {
    for (uint t = 0u; t < inner; ++t) {
      total += left[t + row * p.left_rows] * right[t + col * p.left_rows];
    }
  } else {
    for (uint t = 0u; t < inner; ++t) {
      total += left[row + t * p.left_rows] * right[t + col * p.left_cols];
    }
  }
  out[row + col * out_rows] = total;
}

kernel void pca_project_block(
  device const float* input [[buffer(0)]],
  device const float* loadings [[buffer(1)]],
  device const float* centers [[buffer(2)]],
  device const float* scales [[buffer(3)]],
  device float* output [[buffer(4)]],
  constant uint& rows [[buffer(5)]],
  constant uint& columns [[buffer(6)]],
  constant uint& components [[buffer(7)]],
  constant uint& column_major [[buffer(8)]],
  uint2 gid [[thread_position_in_grid]]
) {
  const uint row = gid.x;
  const uint component = gid.y;
  if (row >= rows || component >= components) return;
  float total = 0.0f;
  for (uint column = 0u; column < columns; ++column) {
    const float value = column_major != 0u ?
      input[column * rows + row] : input[row * columns + column];
    total += ((value - centers[column]) / scales[column]) *
      loadings[component * columns + column];
  }
  output[component * rows + row] = total;
}

kernel void pca_center_block(
  device float* input [[buffer(0)]],
  device const float* centers [[buffer(1)]],
  constant uint& rows [[buffer(2)]],
  constant uint& columns [[buffer(3)]],
  constant uint& stride [[buffer(4)]],
  uint2 gid [[thread_position_in_grid]]
) {
  const uint column = gid.x;
  const uint row = gid.y;
  if (row >= rows || column >= columns) return;
  input[row * stride + column] -= centers[column];
}

kernel void pca_center_scale_columns(
  device float* values [[buffer(0)]],
  device float* centers [[buffer(1)]],
  device float* scales [[buffer(2)]],
  device atomic_uint* invalid [[buffer(3)]],
  constant uint& rows [[buffer(4)]],
  constant uint& columns [[buffer(5)]],
  constant uint& stride [[buffer(6)]],
  constant uint& apply_center [[buffer(7)]],
  constant uint& apply_scale [[buffer(8)]],
  threadgroup float* scratch [[threadgroup(0)]],
  uint tid [[thread_index_in_threadgroup]],
  uint3 group [[threadgroup_position_in_grid]],
  uint3 threads_per_group [[threads_per_threadgroup]]
) {
  const uint column = group.x;
  if (column >= columns) return;
  const uint workers = threads_per_group.x;
  float sum = 0.0f;
  float sum_squares = 0.0f;
  for (uint row = tid; row < rows; row += workers) {
    float value = values[column * stride + row];
    if (!isfinite(value)) {
      atomic_store_explicit(invalid, 1u, memory_order_relaxed);
      value = 0.0f;
    }
    sum += value;
    sum_squares += value * value;
  }
  scratch[tid] = sum;
  scratch[workers + tid] = sum_squares;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint offset = workers >> 1u; offset > 0u; offset >>= 1u) {
    if (tid < offset) {
      scratch[tid] += scratch[tid + offset];
      scratch[workers + tid] += scratch[workers + tid + offset];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    const float raw_mean = rows > 0u ? scratch[0] / float(rows) : 0.0f;
    float variance = 0.0f;
    if (rows > 1u) {
      variance = max(
        0.0f,
        (scratch[workers] - scratch[0] * raw_mean) / float(rows - 1u)
      );
    }
    const float column_center = apply_center != 0u ? raw_mean : 0.0f;
    const float column_scale =
      apply_scale != 0u && variance > 0.0f ? sqrt(variance) : 1.0f;
    centers[column] = column_center;
    scales[column] = column_scale;
    scratch[0] = column_center;
    scratch[1] = column_scale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float column_center = scratch[0];
  const float column_scale = scratch[1];
  for (uint row = tid; row < rows; row += workers) {
    values[column * stride + row] =
      (values[column * stride + row] - column_center) / column_scale;
  }
}

kernel void spectral_random_init(
  device float2* values [[buffer(0)]],
  constant uint& n [[buffer(1)]],
  constant uint& seed [[buffer(2)]],
  uint row [[thread_position_in_grid]]
) {
  if (row >= n) return;
  values[row] = float2(
    deterministic_unit_signed(seed, row, 0u),
    deterministic_unit_signed(seed, row, 1u)
  );
}

kernel void spectral_diffuse(
  device const int* neighbors [[buffer(0)]],
  device const float* weights [[buffer(1)]],
  device const float2* current [[buffer(2)]],
  device float2* next [[buffer(3)]],
  constant uint& n [[buffer(4)]],
  constant uint& width [[buffer(5)]],
  uint row [[thread_position_in_grid]]
) {
  if (row >= n) return;
  float2 total = float2(0.0f, 0.0f);
  float weight_sum = 0.0f;
  for (uint j = 0u; j < width; ++j) {
    uint pos = row * width + j;
    int nb = neighbors[pos];
    float w = weights[pos];
    if (nb < 0 || uint(nb) >= n || uint(nb) == row || w <= 0.0f) continue;
    total += w * current[uint(nb)];
    weight_sum += w;
  }
  next[row] = weight_sum > 0.0f ? total / weight_sum : current[row];
}

// Fold the stationary neighbour factor into the private decoded weights
// once. Keep CSR files and shared streaming windows unmodified.
kernel void umap_spectral_scale_weights(
  device const uint* ids [[buffer(0)]],
  device float* weights [[buffer(1)]],
  device const float* degrees [[buffer(2)]],
  constant uint& rows [[buffer(3)]],
  uint gid [[thread_position_in_grid]]) {
  const uint id = ids[gid] - 1u;
  weights[gid] = id < rows ? weights[gid] * degrees[id] : NAN;
}

kernel void umap_spectral_csr_multiply(
  device const ulong* offsets [[buffer(0)]],
  device const uint* neighbors [[buffer(1)]],
  device const float* weights [[buffer(2)]],
  device const float* inv_degree [[buffer(3)]],
  device const float* input [[buffer(4)]],
  device float* output [[buffer(5)]],
  constant uint4& rows_block_first [[buffer(6)]],
  constant ulong& n_edges [[buffer(7)]],
  uint gid [[thread_position_in_grid]]) {
  const uint row = rows_block_first.z + gid;
  const uint rows = rows_block_first.x;
  const uint block = rows_block_first.y;
  const bool scaled = rows_block_first.w == 2u;
  const ulong start = rows_block_first.w == 1u ?
    offsets[rows_block_first.z] : 0;
  const ulong first = offsets[row] - start, end = offsets[row + 1] - start;
  const ulong base = ulong(row) * block;
  if (first > end || end > n_edges) {
    for (uint col = 0; col < block; ++col) output[base + col] = NAN;
    return;
  }
  if (block == 8) {
    device const float4* vectors =
      reinterpret_cast<device const float4*>(input);
    device float4* result = reinterpret_cast<device float4*>(output);
    float4 lo = 0.0f, hi = 0.0f;
    for (ulong edge = first; edge < end; ++edge) {
      const uint id = neighbors[edge] - 1;
      if (id >= rows) { lo = NAN; break; }
      const float w = scaled ? weights[edge] : weights[edge] * inv_degree[id];
      lo = fma(float4(w), vectors[ulong(id) * 2], lo);
      hi = fma(float4(w), vectors[ulong(id) * 2 + 1], hi);
    }
    result[ulong(row) * 2] = inv_degree[row] * lo;
    result[ulong(row) * 2 + 1] = inv_degree[row] * hi;
    return;
  }
  float total[9] = {};
  for (ulong edge = first; edge < end; ++edge) {
    const uint id = neighbors[edge] - 1;
    if (id >= rows) {
      for (uint col = 0; col < block; ++col) output[base + col] = NAN;
      return;
    }
    const float w = scaled ? weights[edge] : weights[edge] * inv_degree[id];
    for (uint col = 0; col < block; ++col) {
      total[col] = fma(w, input[ulong(id) * block + col], total[col]);
    }
  }
  for (uint col = 0; col < block; ++col) {
    output[base + col] = inv_degree[row] * total[col];
  }
}

kernel void umap_spectral_diffuse_csr(
  device const ulong* offsets [[buffer(0)]],
  device const uint* neighbors [[buffer(1)]],
  device const float* weights [[buffer(2)]],
  device const float* current [[buffer(3)]],
  device float* output [[buffer(4)]],
  constant uint& dims [[buffer(5)]],
  uint row [[thread_position_in_grid]]) {
  // Each 2D point is an aligned float2. Keep the scalar edge order
  // and the same fused multiply-add in each coordinate.
  if (dims == 2u) {
    device const float2* points =
      reinterpret_cast<device const float2*>(current);
    float2 sum = float2(0.0f);
    float mass = 0.0f;
    for (ulong e = offsets[row]; e < offsets[row + 1]; ++e) {
      const uint j = neighbors[e];
      const float w = weights[e];
      if (j == row || w == 0.0f) continue;
      sum = fma(float2(w), points[j], sum);
      mass += w;
    }
    reinterpret_cast<device float2*>(output)[row] =
      mass > 0.0f ? sum / mass : points[row];
    return;
  }
  float sums[3] = {};
  float weight_sum = 0.0f;
  for (ulong edge = offsets[row]; edge < offsets[row + 1]; ++edge) {
    const uint neighbor = neighbors[edge];
    const float weight = weights[edge];
    if (neighbor == row || weight == 0.0f) continue;
    const ulong base = ulong(neighbor) * dims;
    for (uint col = 0; col < dims; ++col) {
      sums[col] = fma(weight, current[base + col], sums[col]);
    }
    weight_sum += weight;
  }
  const ulong base = ulong(row) * dims;
  for (uint col = 0; col < dims; ++col) {
    output[base + col] = weight_sum > 0.0f ?
      sums[col] / weight_sum : current[base + col];
  }
}

inline void spectral_reduce_group(threadgroup float (*shared)[128],
                                  uint tid) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 64; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (uint j = 0; j < 9; ++j) shared[j][tid] += shared[j][tid + stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void umap_spectral_moments(
  device const float* layout [[buffer(0)]],
  device float* partial [[buffer(1)]],
  constant uint3& spec [[buffer(2)]],
  uint group [[threadgroup_position_in_grid]],
  uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float shared[9][128];
  float moments[9] = {};
  const uint first = group * 2048u;
  const uint last = min(first + 2048u, spec.x);
  for (uint row = first + tid; row < last; row += 128u) {
    const ulong base = ulong(row) * spec.y;
    const float x = layout[base], y = layout[base + 1u];
    const float z = spec.y == 3u ? layout[base + 2u] : 0.0f;
    moments[0] += x; moments[1] += y; moments[2] += z;
    moments[3] += x*x; moments[4] += x*y; moments[5] += x*z;
    moments[6] += y*y; moments[7] += y*z; moments[8] += z*z;
  }
  for (uint j = 0; j < 9; ++j) shared[j][tid] = moments[j];
  spectral_reduce_group(shared, tid);
  if (tid == 0) {
    for (uint j = 0; j < 9; ++j) partial[group * 9u + j] = shared[j][0];
  }
}

kernel void umap_spectral_gram(
  device const float* partial [[buffer(0)]],
  device float* stats [[buffer(1)]],
  constant uint3& spec [[buffer(2)]],
  uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float shared[9][128];
  for (uint j = 0; j < 9; ++j) {
    float total = 0;
    for (uint group = tid; group < spec.z; group += 128u) {
      total += partial[group * 9u + j];
    }
    shared[j][tid] = total;
  }
  spectral_reduce_group(shared, tid);
  if (tid != 0) return;
  const float inv_n = 1.0f / float(spec.x);
  const float sx = shared[0][0], sy = shared[1][0], sz = shared[2][0];
  const float xx = max(shared[3][0] - sx * sx * inv_n, 1e-24f);
  const float xy = shared[4][0] - sx * sy * inv_n;
  const float xz = shared[5][0] - sx * sz * inv_n;
  const float yy = shared[6][0] - sy * sy * inv_n;
  const float yz = shared[7][0] - sy * sz * inv_n;
  const float zz = shared[8][0] - sz * sz * inv_n;
  const float nx = sqrt(xx), yx = xy / nx;
  const float ny = sqrt(max(yy - yx*yx, 1e-24f));
  stats[0] = sx * inv_n; stats[1] = sy * inv_n;
  if (spec.y == 2u) {
    stats[2] = 1.0f / nx; stats[3] = yx; stats[4] = 1.0f / ny;
  } else {
    const float zx = xz / nx, zy = (yz - yx*zx) / ny;
    const float nz = sqrt(max(zz - zx*zx - zy*zy, 1e-24f));
    stats[2] = sz * inv_n; stats[3] = 1.0f / nx;
    stats[4] = yx; stats[5] = 1.0f / ny;
    stats[6] = zx; stats[7] = zy; stats[8] = 1.0f / nz;
  }
}

kernel void spectral_init_stats(
  device const float2* values [[buffer(0)]],
  device float* stats [[buffer(1)]],
  constant uint& n [[buffer(2)]],
  constant uint& threads [[buffer(3)]],
  uint tid [[thread_index_in_threadgroup]]
) {
  threadgroup float sx[256];
  threadgroup float sy[256];
  threadgroup float sx2[256];
  threadgroup float sxy[256];
  threadgroup float sy2[256];

  float ax = 0.0f;
  float ay = 0.0f;
  float ax2 = 0.0f;
  float axy = 0.0f;
  float ay2 = 0.0f;
  for (uint row = tid; row < n; row += threads) {
    float2 v = values[row];
    ax += v.x;
    ay += v.y;
    ax2 += v.x * v.x;
    axy += v.x * v.y;
    ay2 += v.y * v.y;
  }
  sx[tid] = ax;
  sy[tid] = ay;
  sx2[tid] = ax2;
  sxy[tid] = axy;
  sy2[tid] = ay2;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint stride = threads >> 1; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      sx[tid] += sx[tid + stride];
      sy[tid] += sy[tid + stride];
      sx2[tid] += sx2[tid + stride];
      sxy[tid] += sxy[tid + stride];
      sy2[tid] += sy2[tid + stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    float dn = max(float(n), 1.0f);
    float mean_x = sx[0] / dn;
    float mean_y = sy[0] / dn;
    float x_center_ss = max(sx2[0] - sx[0] * sx[0] / dn, 1.0e-24f);
    float y_center_ss = max(sy2[0] - sy[0] * sy[0] / dn, 1.0e-24f);
    float xy_center = sxy[0] - sx[0] * sy[0] / dn;
    float norm_x = sqrt(x_center_ss);
    if (!isfinite(norm_x) || norm_x <= 0.0f) norm_x = 1.0f;
    float proj_y_on_x = xy_center / norm_x;
    float y_resid_ss = max(y_center_ss - proj_y_on_x * proj_y_on_x, 1.0e-24f);
    float norm_y = sqrt(y_resid_ss);
    if (!isfinite(norm_y) || norm_y <= 0.0f) norm_y = 1.0f;
    stats[0] = mean_x;
    stats[1] = mean_y;
    stats[2] = 1.0f / norm_x;
    stats[3] = proj_y_on_x;
    stats[4] = 1.0f / norm_y;
  }
}

kernel void spectral_normalize(
  device float2* values [[buffer(0)]],
  device const float* stats [[buffer(1)]],
  constant uint& n [[buffer(2)]],
  uint row [[thread_position_in_grid]]
) {
  if (row >= n) return;
  float2 v = values[row];
  float x = (v.x - stats[0]) * stats[2];
  float y_centered = v.y - stats[1];
  float y = (y_centered - stats[3] * x) * stats[4];
  values[row] = float2(x, y);
}

kernel void spectral_random_init_3d(
  device float* values [[buffer(0)]],
  constant uint& n [[buffer(1)]],
  constant uint& seed [[buffer(2)]],
  uint row [[thread_position_in_grid]]
) {
  if (row >= n) return;
  uint base = row * 3u;
  for (uint axis = 0u; axis < 3u; ++axis) {
    values[base + axis] = deterministic_unit_signed(seed, row, axis);
  }
}

kernel void spectral_diffuse_3d(
  device const int* neighbors [[buffer(0)]],
  device const float* weights [[buffer(1)]],
  device const float* current [[buffer(2)]],
  device float* next [[buffer(3)]],
  constant uint& n [[buffer(4)]],
  constant uint& width [[buffer(5)]],
  uint row [[thread_position_in_grid]]
) {
  if (row >= n) return;
  float sum[3] = {0.0f, 0.0f, 0.0f};
  float weight_sum = 0.0f;
  for (uint j = 0u; j < width; ++j) {
    uint pos = row * width + j;
    int nb = neighbors[pos];
    float w = weights[pos];
    if (nb < 0 || uint(nb) >= n || uint(nb) == row || w <= 0.0f) continue;
    uint base = uint(nb) * 3u;
    for (uint axis = 0u; axis < 3u; ++axis) {
      sum[axis] += w * current[base + axis];
    }
    weight_sum += w;
  }
  uint base = row * 3u;
  for (uint axis = 0u; axis < 3u; ++axis) {
    next[base + axis] = weight_sum > 0.0f ?
      sum[axis] / weight_sum : current[base + axis];
  }
}

kernel void spectral_init_stats_3d(
  device const float* values [[buffer(0)]],
  device float* stats [[buffer(1)]],
  constant uint& n [[buffer(2)]],
  constant uint& threads [[buffer(3)]],
  uint tid [[thread_index_in_threadgroup]]
) {
  threadgroup float shared[9][256];
  float moments[9] = {};
  for (uint row = tid; row < n; row += threads) {
    uint base = row * 3u;
    float x = values[base];
    float y = values[base + 1u];
    float z = values[base + 2u];
    moments[0] += x; moments[1] += y; moments[2] += z;
    moments[3] += x * x; moments[4] += x * y;
    moments[5] += x * z; moments[6] += y * y;
    moments[7] += y * z; moments[8] += z * z;
  }
  for (uint j = 0u; j < 9u; ++j) shared[j][tid] = moments[j];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = threads >> 1; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      for (uint j = 0u; j < 9u; ++j) {
        shared[j][tid] += shared[j][tid + stride];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid != 0u) return;
  float inv_n = 1.0f / max(float(n), 1.0f);
  float sx = shared[0][0];
  float sy = shared[1][0];
  float sz = shared[2][0];
  float xx = max(shared[3][0] - sx * sx * inv_n, 1.0e-24f);
  float xy = shared[4][0] - sx * sy * inv_n;
  float xz = shared[5][0] - sx * sz * inv_n;
  float yy = shared[6][0] - sy * sy * inv_n;
  float yz = shared[7][0] - sy * sz * inv_n;
  float zz = shared[8][0] - sz * sz * inv_n;
  float nx = sqrt(xx);
  float yx = xy / nx;
  float ny = sqrt(max(yy - yx * yx, 1.0e-24f));
  float zx = xz / nx;
  float zy = (yz - yx * zx) / ny;
  float nz = sqrt(max(zz - zx * zx - zy * zy, 1.0e-24f));
  stats[0] = sx * inv_n; stats[1] = sy * inv_n;
  stats[2] = sz * inv_n; stats[3] = 1.0f / nx;
  stats[4] = yx; stats[5] = 1.0f / ny;
  stats[6] = zx; stats[7] = zy;
  stats[8] = 1.0f / nz;
}

kernel void spectral_normalize_3d(
  device float* values [[buffer(0)]],
  device const float* stats [[buffer(1)]],
  constant uint& n [[buffer(2)]],
  uint row [[thread_position_in_grid]]
) {
  if (row >= n) return;
  uint base = row * 3u;
  float x = (values[base] - stats[0]) * stats[3];
  float y = ((values[base + 1u] - stats[1]) - stats[4] * x) *
    stats[5];
  float z = ((values[base + 2u] - stats[2]) - stats[6] * x -
             stats[7] * y) * stats[8];
  values[base] = x;
  values[base + 1u] = y;
  values[base + 2u] = z;
}

#define FASTEMBEDR_METAL_PROJECTION_MAX_K 128
#define FASTEMBEDR_METAL_AFFINE_MAX_NEIGHBORS 12
#define FASTEMBEDR_METAL_SCORE_MAX_K 64
#define FASTEMBEDR_METAL_SCORE_WIDTH 6
#define FASTEMBEDR_METAL_MAX_LABELS 128

float median_local(thread float* values, int count) {
  if (count <= 0) return 0.0f;
  for (int i = 1; i < count; ++i) {
    float v = values[i];
    int j = i - 1;
    while (j >= 0 && values[j] > v) {
      values[j + 1] = values[j];
      --j;
    }
    values[j + 1] = v;
  }
  int mid = count / 2;
  if ((count & 1) != 0) return values[mid];
  return 0.5f * (values[mid - 1] + values[mid]);
}

bool pair_less_metal(float d, int idx, float other_d, int other_idx) {
  if (d < other_d) return true;
  if (d > other_d) return false;
  return idx < other_idx;
}

void insert_top_neighbor_metal(thread float* distances,
                               thread int* indices,
                               thread int& count,
                               int k,
                               float distance,
                               int index) {
  if (count < k) {
    int pos = count;
    ++count;
    while (pos > 0 && pair_less_metal(distance, index, distances[pos - 1], indices[pos - 1])) {
      distances[pos] = distances[pos - 1];
      indices[pos] = indices[pos - 1];
      --pos;
    }
    distances[pos] = distance;
    indices[pos] = index;
    return;
  }
  if (!pair_less_metal(distance, index, distances[k - 1], indices[k - 1])) return;
  int pos = k - 1;
  while (pos > 0 && pair_less_metal(distance, index, distances[pos - 1], indices[pos - 1])) {
    distances[pos] = distances[pos - 1];
    indices[pos] = indices[pos - 1];
    --pos;
  }
  distances[pos] = distance;
  indices[pos] = index;
}

float layout_d2_2d_metal(device const float* layout, uint n, int a, int b) {
  float dx = layout[uint(a)] - layout[uint(b)];
  float dy = layout[n + uint(a)] - layout[n + uint(b)];
  return dx * dx + dy * dy;
}

int high_rank_metal(device const int* indices,
                    uint index_rows,
                    int index_row,
                    int candidate,
                    int high_rank_limit) {
  for (int r = 0; r < high_rank_limit; ++r) {
    if (indices[uint(r) * index_rows + uint(index_row)] - 1 == candidate) return r + 1;
  }
  return high_rank_limit + 1;
}

kernel void standardize_stats(
  device const float* values [[buffer(0)]],
  device float* centers [[buffer(1)]],
  device float* scales [[buffer(2)]],
  constant uint& n [[buffer(3)]],
  constant uint& threads [[buffer(4)]],
  uint col [[threadgroup_position_in_grid]],
  uint tid [[thread_index_in_threadgroup]]
) {
  threadgroup float sums[256];
  threadgroup float sums2[256];

  float sum = 0.0f;
  float sum2 = 0.0f;
  uint base = col * n;
  for (uint row = tid; row < n; row += threads) {
    float x = values[base + row];
    sum += x;
    sum2 += x * x;
  }
  sums[tid] = sum;
  sums2[tid] = sum2;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint stride = threads >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) {
      sums[tid] += sums[tid + stride];
      sums2[tid] += sums2[tid + stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    float dn = max(float(n), 1.0f);
    float mean = sums[0] / dn;
    float denom = max(float(n > 0u ? n - 1u : 1u), 1.0f);
    float variance = (sums2[0] - sums[0] * sums[0] / dn) / denom;
    if (!isfinite(variance) || variance <= 0.0f) variance = 1.0f;
    float scale = sqrt(variance);
    if (!isfinite(scale) || scale <= 0.0f) scale = 1.0f;
    centers[col] = mean;
    scales[col] = scale;
  }
}

kernel void standardize_apply(
  device float* values [[buffer(0)]],
  device const float* centers [[buffer(1)]],
  device const float* scales [[buffer(2)]],
  constant uint& n [[buffer(3)]],
  constant uint& total [[buffer(4)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid >= total) return;
  uint col = gid / n;
  values[gid] = (values[gid] - centers[col]) / scales[col];
}

kernel void project_membership(
  device const float* reference_layout [[buffer(0)]],
  device const int* projection_indices [[buffer(1)]],
  device const float* projection_distances [[buffer(2)]],
  device float* out [[buffer(3)]],
  constant uint& n_reference [[buffer(4)]],
  constant uint& n_query [[buffer(5)]],
  constant uint& k [[buffer(6)]],
  constant uint& n_components [[buffer(7)]],
  constant uint& average_zeros [[buffer(8)]],
  uint row [[thread_position_in_grid]]
) {
  if (row >= n_query) return;

  constexpr float eps = 1.4901161193847656e-8f;
  constexpr float inf = 3.4028234663852886e+38f;
  float adjusted[FASTEMBEDR_METAL_PROJECTION_MAX_K];
  float scratch[FASTEMBEDR_METAL_PROJECTION_MAX_K];
  int zero_count = 0;
  int first_zero = -1;
  float rho = inf;

  for (uint j = 0u; j < k; ++j) {
    int idx = projection_indices[j * n_query + row] - 1;
    float d = projection_distances[j * n_query + row];
    if (!isfinite(d) || d < 0.0f) d = 0.0f;
    if (idx < 0 || uint(idx) >= n_reference) d = inf;
    if (d <= eps) {
      ++zero_count;
      if (first_zero < 0) first_zero = int(j);
    }
    if (d < rho) rho = d;
  }

  if (zero_count > 0) {
    float inv_zero = average_zeros != 0u ? 1.0f / float(zero_count) : 1.0f;
    for (uint c = 0u; c < n_components; ++c) {
      float value = 0.0f;
      for (uint j = 0u; j < k; ++j) {
        float d = projection_distances[j * n_query + row];
        if (!isfinite(d) || d < 0.0f) d = 0.0f;
        if ((average_zeros != 0u && d <= eps) || (average_zeros == 0u && int(j) == first_zero)) {
          int idx = projection_indices[j * n_query + row] - 1;
          if (idx >= 0 && uint(idx) < n_reference) {
            value += inv_zero * reference_layout[c * n_reference + uint(idx)];
          }
        }
      }
      out[c * n_query + row] = value;
    }
    return;
  }

  int positive_count = 0;
  for (uint j = 0u; j < k; ++j) {
    float d = projection_distances[j * n_query + row];
    if (!isfinite(d) || d < 0.0f) d = 0.0f;
    float value = max(0.0f, d - rho);
    adjusted[j] = value;
    if (value > eps) scratch[positive_count++] = value;
  }
  if (positive_count == 0) {
    for (uint j = 0u; j < k; ++j) {
      float d = projection_distances[j * n_query + row];
      if (!isfinite(d) || d < 0.0f) d = 0.0f;
      scratch[j] = d;
    }
    positive_count = int(k);
  }

  float sigma = median_local(scratch, positive_count);
  if (!isfinite(sigma) || sigma < eps) sigma = eps;

  float weight_sum = 0.0f;
  for (uint j = 0u; j < k; ++j) {
    float w = exp(-adjusted[j] / sigma);
    adjusted[j] = w;
    weight_sum += w;
  }
  if (!isfinite(weight_sum) || weight_sum <= 0.0f) {
    weight_sum = float(k);
    for (uint j = 0u; j < k; ++j) adjusted[j] = 1.0f;
  }

  for (uint c = 0u; c < n_components; ++c) {
    float value = 0.0f;
    for (uint j = 0u; j < k; ++j) {
      int idx = projection_indices[j * n_query + row] - 1;
      if (idx >= 0 && uint(idx) < n_reference) {
        value += adjusted[j] * reference_layout[c * n_reference + uint(idx)];
      }
    }
    out[c * n_query + row] = value / weight_sum;
  }
}

kernel void tsne_transform_epoch(
  device const float* reference_layout [[buffer(0)]],
  device const int* indices [[buffer(1)]],
  device const float* probabilities [[buffer(2)]],
  device float2* current [[buffer(3)]],
  device float2* gains [[buffer(4)]],
  device float2* updates [[buffer(5)]],
  constant TsneTransformParams& p [[buffer(6)]],
  constant uint& epoch [[buffer(7)]],
  uint row [[thread_position_in_grid]]
) {
  if (row >= p.n_query) return;

  constexpr float eps = 1.0e-12f;
  float2 yi = current[row];
  float2 grad = float2(0.0f, 0.0f);
  float sum_q = eps;

  if (p.exact_repulsion != 0u || p.n_negatives >= p.n_reference) {
    for (uint ref = 0u; ref < p.n_reference; ++ref) {
      float2 yr = float2(reference_layout[ref], reference_layout[p.n_reference + ref]);
      float2 diff = yi - yr;
      float d2 = dot(diff, diff);
      float q = 1.0f / (1.0f + d2);
      sum_q += q;
    }
    for (uint ref = 0u; ref < p.n_reference; ++ref) {
      float2 yr = float2(reference_layout[ref], reference_layout[p.n_reference + ref]);
      float2 diff = yi - yr;
      float d2 = dot(diff, diff);
      float q = 1.0f / (1.0f + d2);
      float coeff = -(q * q) / sum_q;
      grad += coeff * diff;
    }
  } else {
    for (uint sample = 0u; sample < p.n_negatives; ++sample) {
      uint ref = deterministic_reference(p.n_reference, p.seed, epoch, row, sample);
      float2 yr = float2(reference_layout[ref], reference_layout[p.n_reference + ref]);
      float2 diff = yi - yr;
      float d2 = dot(diff, diff);
      float q = 1.0f / (1.0f + d2);
      sum_q += q;
    }
    for (uint sample = 0u; sample < p.n_negatives; ++sample) {
      uint ref = deterministic_reference(p.n_reference, p.seed, epoch, row, sample);
      float2 yr = float2(reference_layout[ref], reference_layout[p.n_reference + ref]);
      float2 diff = yi - yr;
      float d2 = dot(diff, diff);
      float q = 1.0f / (1.0f + d2);
      float coeff = -(q * q) / sum_q;
      grad += coeff * diff;
    }
  }

  for (uint j = 0u; j < p.k; ++j) {
    uint pos = j * p.n_query + row;
    int ref_i = indices[pos];
    if (ref_i < 0 || uint(ref_i) >= p.n_reference) continue;
    uint ref = uint(ref_i);
    float2 yr = float2(reference_layout[ref], reference_layout[p.n_reference + ref]);
    float2 diff = yi - yr;
    float d2 = dot(diff, diff);
    float q = 1.0f / (1.0f + d2);
    float coeff = p.exaggeration * probabilities[pos] * q;
    grad += coeff * diff;
  }

  float grad_norm2 = dot(grad, grad);
  float max_grad2 = p.max_grad_norm * p.max_grad_norm;
  if (isfinite(max_grad2) && max_grad2 > 0.0f && grad_norm2 > max_grad2) {
    grad *= p.max_grad_norm / (sqrt(grad_norm2) + eps);
  }

  float2 gain = gains[row];
  float2 update = updates[row];
  float sx0 = sign_component(update.x);
  float sx1 = sign_component(update.y);
  float sg0 = sign_component(grad.x);
  float sg1 = sign_component(grad.y);
  gain.x = sx0 != sg0 ? gain.x + 0.2f : gain.x * 0.8f + 0.01f;
  gain.y = sx1 != sg1 ? gain.y + 0.2f : gain.y * 0.8f + 0.01f;
  gain = max(gain, float2(0.01f, 0.01f));

  update = p.momentum * update - p.learning_rate * gain * grad;
  float step_norm2 = dot(update, update);
  float max_step2 = p.max_step_norm * p.max_step_norm;
  if (isfinite(max_step2) && max_step2 > 0.0f && step_norm2 > max_step2) {
    update *= p.max_step_norm / (sqrt(step_norm2) + eps);
  }

  current[row] = yi + update;
  gains[row] = gain;
  updates[row] = update;
}

kernel void tsne_transform_epoch_3d(
  device const float* reference_layout [[buffer(0)]],
  device const int* indices [[buffer(1)]],
  device const float* probabilities [[buffer(2)]],
  device float* current [[buffer(3)]],
  device float* gains [[buffer(4)]],
  device float* updates [[buffer(5)]],
  constant TsneTransformParams& p [[buffer(6)]],
  constant uint& epoch [[buffer(7)]],
  uint row [[thread_position_in_grid]]
) {
  if (row >= p.n_query) return;

  constexpr float eps = 1.0e-12f;
  uint base = row * 3u;
  float3 yi = float3(current[base], current[base + 1u],
                     current[base + 2u]);
  float3 grad = float3(0.0f);
  float sum_q = eps;
  bool exact = p.exact_repulsion != 0u ||
    p.n_negatives >= p.n_reference;
  uint n_samples = exact ? p.n_reference : p.n_negatives;

  for (uint sample = 0u; sample < n_samples; ++sample) {
    uint ref = exact ? sample : deterministic_reference(
      p.n_reference, p.seed, epoch, row, sample);
    float3 yr = float3(reference_layout[ref],
      reference_layout[p.n_reference + ref],
      reference_layout[2u * p.n_reference + ref]);
    float3 diff = yi - yr;
    sum_q += 1.0f / (1.0f + dot(diff, diff));
  }
  for (uint sample = 0u; sample < n_samples; ++sample) {
    uint ref = exact ? sample : deterministic_reference(
      p.n_reference, p.seed, epoch, row, sample);
    float3 yr = float3(reference_layout[ref],
      reference_layout[p.n_reference + ref],
      reference_layout[2u * p.n_reference + ref]);
    float3 diff = yi - yr;
    float q = 1.0f / (1.0f + dot(diff, diff));
    grad -= (q * q / sum_q) * diff;
  }

  for (uint j = 0u; j < p.k; ++j) {
    uint pos = j * p.n_query + row;
    int ref_i = indices[pos];
    if (ref_i < 0 || uint(ref_i) >= p.n_reference) continue;
    uint ref = uint(ref_i);
    float3 yr = float3(reference_layout[ref],
      reference_layout[p.n_reference + ref],
      reference_layout[2u * p.n_reference + ref]);
    float3 diff = yi - yr;
    float q = 1.0f / (1.0f + dot(diff, diff));
    grad += (p.exaggeration * probabilities[pos] * q) * diff;
  }

  float grad_norm2 = dot(grad, grad);
  float max_grad2 = p.max_grad_norm * p.max_grad_norm;
  if (isfinite(max_grad2) && max_grad2 > 0.0f &&
      grad_norm2 > max_grad2) {
    grad *= p.max_grad_norm / (sqrt(grad_norm2) + eps);
  }

  float3 gain = float3(gains[base], gains[base + 1u],
                       gains[base + 2u]);
  float3 update = float3(updates[base], updates[base + 1u],
                         updates[base + 2u]);
  gain.x = sign_component(update.x) != sign_component(grad.x) ?
    gain.x + 0.2f : gain.x * 0.8f + 0.01f;
  gain.y = sign_component(update.y) != sign_component(grad.y) ?
    gain.y + 0.2f : gain.y * 0.8f + 0.01f;
  gain.z = sign_component(update.z) != sign_component(grad.z) ?
    gain.z + 0.2f : gain.z * 0.8f + 0.01f;
  gain = max(gain, float3(0.01f));

  update = p.momentum * update - p.learning_rate * gain * grad;
  float step_norm2 = dot(update, update);
  float max_step2 = p.max_step_norm * p.max_step_norm;
  if (isfinite(max_step2) && max_step2 > 0.0f &&
      step_norm2 > max_step2) {
    update *= p.max_step_norm / (sqrt(step_norm2) + eps);
  }

  float3 next = yi + update;
  current[base] = next.x;
  current[base + 1u] = next.y;
  current[base + 2u] = next.z;
  gains[base] = gain.x;
  gains[base + 1u] = gain.y;
  gains[base + 2u] = gain.z;
  updates[base] = update.x;
  updates[base + 1u] = update.y;
  updates[base + 2u] = update.z;
}

kernel void opentsne_apply_center(
  device float2* current [[buffer(0)]],
  constant float2& center [[buffer(1)]],
  constant uint& n [[buffer(2)]],
  uint row [[thread_position_in_grid]]
) {
  if (row >= n) return;
  current[row] -= center;
}

float2 complex_mul(float2 a, float2 b) {
  return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

uint reverse_bits_limited(uint value, uint n_bits) {
  uint out = 0u;
  for (uint bit = 0u; bit < n_bits; ++bit) {
    out = (out << 1u) | (value & 1u);
    value >>= 1u;
  }
  return out;
}

kernel void opentsne_fft_clear_grids(
  device atomic_float* mass [[buffer(0)]],
  device atomic_float* mass_x [[buffer(1)]],
  device atomic_float* mass_y [[buffer(2)]],
  constant OpenTsneFFTGridParams& g [[buffer(3)]],
  uint cell [[thread_position_in_grid]]
) {
  uint total = g.grid_size * g.grid_size;
  if (cell >= total) return;
  atomic_store_explicit(&mass[cell], 0.0f, memory_order_relaxed);
  atomic_store_explicit(&mass_x[cell], 0.0f, memory_order_relaxed);
  atomic_store_explicit(&mass_y[cell], 0.0f, memory_order_relaxed);
}

kernel void opentsne_fft_scatter_bilinear(
  device const float2* current [[buffer(0)]],
  device atomic_float* mass [[buffer(1)]],
  device atomic_float* mass_x [[buffer(2)]],
  device atomic_float* mass_y [[buffer(3)]],
  constant OpenTsneFFTGridParams& g [[buffer(4)]],
  uint row [[thread_position_in_grid]]
) {
  if (row >= g.n) return;
  float2 yi = current[row];
  if (!isfinite(yi.x)) yi.x = 0.0f;
  if (!isfinite(yi.y)) yi.y = 0.0f;
  float raw_x = (yi.x - g.lower_x) * g.inv_spacing;
  float raw_y = (yi.y - g.lower_y) * g.inv_spacing;
  float max_cell = float(g.grid_size - 1u);
  raw_x = clamp(raw_x, 0.0f, max_cell);
  raw_y = clamp(raw_y, 0.0f, max_cell);
  uint x0 = min(uint(floor(raw_x)), g.grid_size - 2u);
  uint y0 = min(uint(floor(raw_y)), g.grid_size - 2u);
  uint x1 = x0 + 1u;
  uint y1 = y0 + 1u;
  float tx = raw_x - float(x0);
  float ty = raw_y - float(y0);
  float w00 = (1.0f - tx) * (1.0f - ty);
  float w10 = tx * (1.0f - ty);
  float w01 = (1.0f - tx) * ty;
  float w11 = tx * ty;
  uint p00 = y0 * g.grid_size + x0;
  uint p10 = y0 * g.grid_size + x1;
  uint p01 = y1 * g.grid_size + x0;
  uint p11 = y1 * g.grid_size + x1;
  atomic_fetch_add_explicit(&mass[p00], w00, memory_order_relaxed);
  atomic_fetch_add_explicit(&mass[p10], w10, memory_order_relaxed);
  atomic_fetch_add_explicit(&mass[p01], w01, memory_order_relaxed);
  atomic_fetch_add_explicit(&mass[p11], w11, memory_order_relaxed);
  atomic_fetch_add_explicit(&mass_x[p00], w00 * yi.x, memory_order_relaxed);
  atomic_fetch_add_explicit(&mass_x[p10], w10 * yi.x, memory_order_relaxed);
  atomic_fetch_add_explicit(&mass_x[p01], w01 * yi.x, memory_order_relaxed);
  atomic_fetch_add_explicit(&mass_x[p11], w11 * yi.x, memory_order_relaxed);
  atomic_fetch_add_explicit(&mass_y[p00], w00 * yi.y, memory_order_relaxed);
  atomic_fetch_add_explicit(&mass_y[p10], w10 * yi.y, memory_order_relaxed);
  atomic_fetch_add_explicit(&mass_y[p01], w01 * yi.y, memory_order_relaxed);
  atomic_fetch_add_explicit(&mass_y[p11], w11 * yi.y, memory_order_relaxed);
}

kernel void opentsne_fft_load_inputs(
  device const atomic_float* mass [[buffer(0)]],
  device const atomic_float* mass_x [[buffer(1)]],
  device const atomic_float* mass_y [[buffer(2)]],
  device float2* mass_fft [[buffer(3)]],
  device float2* mass_x_fft [[buffer(4)]],
  device float2* mass_y_fft [[buffer(5)]],
  device float2* kernel_q [[buffer(6)]],
  device float2* kernel_q2 [[buffer(7)]],
  constant OpenTsneFFTGridParams& g [[buffer(8)]],
  uint2 gid [[thread_position_in_grid]]
) {
  if (gid.x >= g.fft_size || gid.y >= g.fft_size) return;
  uint fft_pos = gid.y * g.fft_size + gid.x;
  float m = 0.0f;
  float mx = 0.0f;
  float my = 0.0f;
  if (gid.x < g.grid_size && gid.y < g.grid_size) {
    uint grid_pos = gid.y * g.grid_size + gid.x;
    m = atomic_load_explicit(&mass[grid_pos], memory_order_relaxed);
    mx = atomic_load_explicit(&mass_x[grid_pos], memory_order_relaxed);
    my = atomic_load_explicit(&mass_y[grid_pos], memory_order_relaxed);
  }
  mass_fft[fft_pos] = float2(m, 0.0f);
  mass_x_fft[fft_pos] = float2(mx, 0.0f);
  mass_y_fft[fft_pos] = float2(my, 0.0f);

  bool x_ok = gid.x < g.grid_size || gid.x > g.grid_size;
  bool y_ok = gid.y < g.grid_size || gid.y > g.grid_size;
  float q = 0.0f;
  float q2 = 0.0f;
  if (x_ok && y_ok) {
    int dx = gid.x < g.grid_size ? int(gid.x) : int(gid.x) - int(g.fft_size);
    int dy = gid.y < g.grid_size ? int(gid.y) : int(gid.y) - int(g.fft_size);
    if (abs(dx) < int(g.grid_size) && abs(dy) < int(g.grid_size)) {
      float x_offset = float(dx) * g.spacing;
      float y_offset = float(dy) * g.spacing;
      float d2 = x_offset * x_offset + y_offset * y_offset;
      q = 1.0f / (1.0f + d2);
      q2 = q * q;
    }
  }
  kernel_q[fft_pos] = float2(q, 0.0f);
  kernel_q2[fft_pos] = float2(q2, 0.0f);
}
)METAL"
FASTEMBEDR_TSNE_FIXED_FLOAT(FASTEMBEDR_METAL_LITERAL)
R"METAL(

void opentsne_fixed_add(device atomic_uint* low,
                        device atomic_uint* high,
                        uint pos, float value) {
  long fixed = long(rint(value * 262144.0f));
  ulong bits = as_type<ulong>(fixed);
  uint lo = uint(bits);
  uint hi = uint(bits >> 32u);
  uint previous = atomic_fetch_add_explicit(
    &low[pos], lo, memory_order_relaxed);
  uint carry = previous + lo < previous ? 1u : 0u;
  atomic_fetch_add_explicit(&high[pos], hi + carry,
                            memory_order_relaxed);
}

kernel void opentsne_fft_clear_fixed(
  device atomic_uint* mass_lo [[buffer(0)]],
  device atomic_uint* mass_hi [[buffer(1)]],
  device atomic_uint* x_lo [[buffer(2)]],
  device atomic_uint* x_hi [[buffer(3)]],
  device atomic_uint* y_lo [[buffer(4)]],
  device atomic_uint* y_hi [[buffer(5)]],
  constant OpenTsneFFTGridParams& g [[buffer(6)]],
  uint cell [[thread_position_in_grid]]
) {
  if (cell >= g.grid_size * g.grid_size) return;
  atomic_store_explicit(&mass_lo[cell], 0u, memory_order_relaxed);
  atomic_store_explicit(&mass_hi[cell], 0u, memory_order_relaxed);
  atomic_store_explicit(&x_lo[cell], 0u, memory_order_relaxed);
  atomic_store_explicit(&x_hi[cell], 0u, memory_order_relaxed);
  atomic_store_explicit(&y_lo[cell], 0u, memory_order_relaxed);
  atomic_store_explicit(&y_hi[cell], 0u, memory_order_relaxed);
}

kernel void opentsne_fft_scatter_fixed(
  device const float2* current [[buffer(0)]],
  device atomic_uint* mass_lo [[buffer(1)]],
  device atomic_uint* mass_hi [[buffer(2)]],
  device atomic_uint* x_lo [[buffer(3)]],
  device atomic_uint* x_hi [[buffer(4)]],
  device atomic_uint* y_lo [[buffer(5)]],
  device atomic_uint* y_hi [[buffer(6)]],
  constant OpenTsneFFTGridParams& g [[buffer(7)]],
  uint row [[thread_position_in_grid]]
) {
  if (row >= g.n) return;
  float2 yi = current[row];
  if (!isfinite(yi.x)) yi.x = 0.0f;
  if (!isfinite(yi.y)) yi.y = 0.0f;
  float2 raw = clamp((yi - float2(g.lower_x, g.lower_y)) *
                     g.inv_spacing, 0.0f,
                     float(g.grid_size - 1u));
  uint x0 = min(uint(floor(raw.x)), g.grid_size - 2u);
  uint y0 = min(uint(floor(raw.y)), g.grid_size - 2u);
  float tx = raw.x - float(x0);
  float ty = raw.y - float(y0);
  float w[4] = {(1.0f - tx) * (1.0f - ty),
                tx * (1.0f - ty),
                (1.0f - tx) * ty, tx * ty};
  uint pos[4] = {y0 * g.grid_size + x0,
                 y0 * g.grid_size + x0 + 1u,
                 (y0 + 1u) * g.grid_size + x0,
                 (y0 + 1u) * g.grid_size + x0 + 1u};
  for (uint k = 0u; k < 4u; ++k) {
    opentsne_fixed_add(mass_lo, mass_hi, pos[k], w[k]);
    opentsne_fixed_add(x_lo, x_hi, pos[k], w[k] * yi.x);
    opentsne_fixed_add(y_lo, y_hi, pos[k], w[k] * yi.y);
  }
}

float opentsne_fixed_value(device const atomic_uint* low,
                           device const atomic_uint* high,
                           uint pos) {
  const uint hi = atomic_load_explicit(&high[pos], memory_order_relaxed);
  const uint lo = atomic_load_explicit(&low[pos], memory_order_relaxed);
  return tsne_fixed_float(hi, lo) * (1.0f / 262144.0f);
}

kernel void opentsne_fft_convert_fixed(
  device const atomic_uint* mass_lo [[buffer(0)]],
  device const atomic_uint* mass_hi [[buffer(1)]],
  device const atomic_uint* x_lo [[buffer(2)]],
  device const atomic_uint* x_hi [[buffer(3)]],
  device const atomic_uint* y_lo [[buffer(4)]],
  device const atomic_uint* y_hi [[buffer(5)]],
  device float* mass [[buffer(6)]],
  device float* mass_x [[buffer(7)]],
  device float* mass_y [[buffer(8)]],
  constant OpenTsneFFTGridParams& g [[buffer(9)]],
  uint cell [[thread_position_in_grid]]
) {
  if (cell >= g.grid_size * g.grid_size) return;
  mass[cell] = opentsne_fixed_value(mass_lo, mass_hi, cell);
  mass_x[cell] = opentsne_fixed_value(x_lo, x_hi, cell);
  mass_y[cell] = opentsne_fixed_value(y_lo, y_hi, cell);
}

kernel void opentsne_fft_load_fixed(
  device const float* mass [[buffer(0)]],
  device const float* mass_x [[buffer(1)]],
  device const float* mass_y [[buffer(2)]],
  device float2* mass_fft [[buffer(3)]],
  device float2* mass_x_fft [[buffer(4)]],
  device float2* mass_y_fft [[buffer(5)]],
  device float2* kernel_q [[buffer(6)]],
  device float2* kernel_q2 [[buffer(7)]],
  constant OpenTsneFFTGridParams& g [[buffer(8)]],
  uint2 gid [[thread_position_in_grid]]
) {
  if (gid.x >= g.fft_size || gid.y >= g.fft_size) return;
  uint fft_pos = gid.y * g.fft_size + gid.x;
  float m = 0.0f, mx = 0.0f, my = 0.0f;
  if (gid.x < g.grid_size && gid.y < g.grid_size) {
    uint grid_pos = gid.y * g.grid_size + gid.x;
    m = mass[grid_pos];
    mx = mass_x[grid_pos];
    my = mass_y[grid_pos];
  }
  mass_fft[fft_pos] = float2(m, 0.0f);
  mass_x_fft[fft_pos] = float2(mx, 0.0f);
  mass_y_fft[fft_pos] = float2(my, 0.0f);
  bool x_ok = gid.x < g.grid_size || gid.x > g.grid_size;
  bool y_ok = gid.y < g.grid_size || gid.y > g.grid_size;
  float q = 0.0f, q2 = 0.0f;
  if (x_ok && y_ok) {
    int dx = gid.x < g.grid_size ? int(gid.x) :
      int(gid.x) - int(g.fft_size);
    int dy = gid.y < g.grid_size ? int(gid.y) :
      int(gid.y) - int(g.fft_size);
    if (abs(dx) < int(g.grid_size) &&
        abs(dy) < int(g.grid_size)) {
      float x_offset = float(dx) * g.spacing;
      float y_offset = float(dy) * g.spacing;
      float d2 = x_offset * x_offset + y_offset * y_offset;
      q = 1.0f / (1.0f + d2);
      q2 = q * q;
    }
  }
  kernel_q[fft_pos] = float2(q, 0.0f);
  kernel_q2[fft_pos] = float2(q2, 0.0f);
}

kernel void opentsne_mpsgraph_load_real_inputs(
  device const atomic_float* mass [[buffer(0)]],
  device const atomic_float* mass_x [[buffer(1)]],
  device const atomic_float* mass_y [[buffer(2)]],
  device float* mass_real [[buffer(3)]],
  device float* mass_x_real [[buffer(4)]],
  device float* mass_y_real [[buffer(5)]],
  device float* kernel_q_real [[buffer(6)]],
  device float* kernel_q2_real [[buffer(7)]],
  constant OpenTsneFFTGridParams& g [[buffer(8)]],
  uint2 gid [[thread_position_in_grid]]
) {
  if (gid.x >= g.fft_size || gid.y >= g.fft_size) return;
  uint fft_pos = gid.y * g.fft_size + gid.x;
  float m = 0.0f;
  float mx = 0.0f;
  float my = 0.0f;
  if (gid.x < g.grid_size && gid.y < g.grid_size) {
    uint grid_pos = gid.y * g.grid_size + gid.x;
    m = atomic_load_explicit(&mass[grid_pos], memory_order_relaxed);
    mx = atomic_load_explicit(&mass_x[grid_pos], memory_order_relaxed);
    my = atomic_load_explicit(&mass_y[grid_pos], memory_order_relaxed);
  }
  mass_real[fft_pos] = m;
  mass_x_real[fft_pos] = mx;
  mass_y_real[fft_pos] = my;

  bool x_ok = gid.x < g.grid_size || gid.x > g.grid_size;
  bool y_ok = gid.y < g.grid_size || gid.y > g.grid_size;
  float q = 0.0f;
  float q2 = 0.0f;
  if (x_ok && y_ok) {
    int dx = gid.x < g.grid_size ? int(gid.x) : int(gid.x) - int(g.fft_size);
    int dy = gid.y < g.grid_size ? int(gid.y) : int(gid.y) - int(g.fft_size);
    if (abs(dx) < int(g.grid_size) && abs(dy) < int(g.grid_size)) {
      float x_offset = float(dx) * g.spacing;
      float y_offset = float(dy) * g.spacing;
      float d2 = x_offset * x_offset + y_offset * y_offset;
      q = 1.0f / (1.0f + d2);
      q2 = q * q;
    }
  }
  kernel_q_real[fft_pos] = q;
  kernel_q2_real[fft_pos] = q2;
}

kernel void opentsne_fft_pack_real_to_complex4(
  device const float* q_real [[buffer(0)]],
  device const float* q2_real [[buffer(1)]],
  device const float* xq2_real [[buffer(2)]],
  device const float* yq2_real [[buffer(3)]],
  device float2* q_complex [[buffer(4)]],
  device float2* q2_complex [[buffer(5)]],
  device float2* xq2_complex [[buffer(6)]],
  device float2* yq2_complex [[buffer(7)]],
  constant uint& n_total [[buffer(8)]],
  uint row [[thread_position_in_grid]]
) {
  if (row >= n_total) return;
  q_complex[row] = float2(q_real[row], 0.0f);
  q2_complex[row] = float2(q2_real[row], 0.0f);
  xq2_complex[row] = float2(xq2_real[row], 0.0f);
  yq2_complex[row] = float2(yq2_real[row], 0.0f);
}

kernel void opentsne_fft_bit_reverse_rows(
  device const float2* input [[buffer(0)]],
  device float2* output [[buffer(1)]],
  constant uint& n_fft [[buffer(2)]],
  constant uint& log_n [[buffer(3)]],
  uint2 gid [[thread_position_in_grid]]
) {
  if (gid.x >= n_fft || gid.y >= n_fft) return;
  uint rev = reverse_bits_limited(gid.x, log_n);
  output[gid.y * n_fft + rev] = input[gid.y * n_fft + gid.x];
}

kernel void opentsne_fft_bit_reverse_cols(
  device const float2* input [[buffer(0)]],
  device float2* output [[buffer(1)]],
  constant uint& n_fft [[buffer(2)]],
  constant uint& log_n [[buffer(3)]],
  uint2 gid [[thread_position_in_grid]]
) {
  if (gid.x >= n_fft || gid.y >= n_fft) return;
  uint rev = reverse_bits_limited(gid.y, log_n);
  output[rev * n_fft + gid.x] = input[gid.y * n_fft + gid.x];
}

kernel void opentsne_fft_butterfly_rows(
  device float2* values [[buffer(0)]],
  constant uint& n_fft [[buffer(1)]],
  constant uint& stage [[buffer(2)]],
  constant uint& inverse [[buffer(3)]],
  device const float2* twiddles [[buffer(4)]],
  uint2 gid [[thread_position_in_grid]]
) {
  uint half_count = n_fft >> 1u;
  if (gid.x >= half_count || gid.y >= n_fft) return;
  uint span_half = 1u << (stage - 1u);
  uint width = span_half << 1u;
  uint group = gid.x / span_half;
  uint j = gid.x - group * span_half;
  uint base = gid.y * n_fft + group * width + j;
  float2 w = twiddles[(stage - 1u) * half_count + j];
  if (inverse != 0u) w.y = -w.y;
  float2 u = values[base];
  float2 v = complex_mul(values[base + span_half], w);
  values[base] = u + v;
  values[base + span_half] = u - v;
}

kernel void opentsne_fft_butterfly_cols(
  device float2* values [[buffer(0)]],
  constant uint& n_fft [[buffer(1)]],
  constant uint& stage [[buffer(2)]],
  constant uint& inverse [[buffer(3)]],
  device const float2* twiddles [[buffer(4)]],
  uint2 gid [[thread_position_in_grid]]
) {
  uint half_count = n_fft >> 1u;
  if (gid.x >= n_fft || gid.y >= half_count) return;
  uint span_half = 1u << (stage - 1u);
  uint width = span_half << 1u;
  uint group = gid.y / span_half;
  uint j = gid.y - group * span_half;
  uint row0 = group * width + j;
  uint idx0 = row0 * n_fft + gid.x;
  uint idx1 = (row0 + span_half) * n_fft + gid.x;
  float2 w = twiddles[(stage - 1u) * half_count + j];
  if (inverse != 0u) w.y = -w.y;
  float2 u = values[idx0];
  float2 v = complex_mul(values[idx1], w);
  values[idx0] = u + v;
  values[idx1] = u - v;
}

kernel void opentsne_fft_multiply(
  device const float2* a [[buffer(0)]],
  device const float2* b [[buffer(1)]],
  device float2* out [[buffer(2)]],
  constant uint& total [[buffer(3)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid >= total) return;
  out[gid] = complex_mul(a[gid], b[gid]);
}

kernel void opentsne_fft_scale(
  device float2* values [[buffer(0)]],
  constant uint& total [[buffer(1)]],
  constant float& scale [[buffer(2)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid >= total) return;
  values[gid] *= scale;
}

// Stockham 512 kernels implemented for fastEmbedR using the MIT-licensed
// AppleSiliconFFT radix-4 Stockham design by Mohamed Amine Bergach as a
// reference. Attribution is recorded in inst/NOTICE. They are used only for
// validated 512x512 openTSNE FFT grids; other sizes stay on the generic
// Cooley-Tukey Metal path.
inline void opentsne_fft_radix4(thread float2& x0, thread float2& x1,
                                thread float2& x2, thread float2& x3,
                                bool inverse) {
  float2 t0 = x0 + x2;
  float2 t1 = x1 + x3;
  float2 t2 = x0 - x2;
  float2 t3 = x1 - x3;
  float2 t3r = inverse ? float2(t3.y, -t3.x) : float2(-t3.y, t3.x);
  x0 = t0 + t1;
  x1 = t2 + t3r;
  x2 = t0 - t1;
  x3 = t2 - t3r;
}

inline void opentsne_fft_radix2(thread float2& x0, thread float2& x1) {
  float2 t = x0;
  x0 = t + x1;
  x1 = t - x1;
}

inline void opentsne_fft_apply_twiddle3(thread float2& x1,
                                        thread float2& x2,
                                        thread float2& x3,
                                        float2 w1) {
  float2 w2 = complex_mul(w1, w1);
  float2 w3 = complex_mul(w2, w1);
  x1 = complex_mul(x1, w1);
  x2 = complex_mul(x2, w2);
  x3 = complex_mul(x3, w3);
}

inline void opentsne_fft_stockham512_core(device const float2* input,
                                          device float2* output,
                                          threadgroup float2* buf,
                                          uint tid,
                                          uint lane,
                                          bool column_major,
                                          bool inverse) {
  constexpr uint N = 512u;
  constexpr uint T = 128u;
  float sign = inverse ? -2.0f : 2.0f;
  float two_pi_over_n = sign * M_PI_F / float(N);

  {
    uint off0 = tid;
    uint off1 = tid + T;
    uint off2 = tid + 2u * T;
    uint off3 = tid + 3u * T;
    float2 x0 = column_major ? input[off0 * N + lane] : input[lane * N + off0];
    float2 x1 = column_major ? input[off1 * N + lane] : input[lane * N + off1];
    float2 x2 = column_major ? input[off2 * N + lane] : input[lane * N + off2];
    float2 x3 = column_major ? input[off3 * N + lane] : input[lane * N + off3];
    opentsne_fft_radix4(x0, x1, x2, x3, inverse);
    uint wr = tid << 2u;
    buf[wr] = x0;
    buf[wr + 1u] = x1;
    buf[wr + 2u] = x2;
    buf[wr + 3u] = x3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  {
    uint pos = tid & 3u;
    uint grp = tid >> 2u;
    float2 x0 = buf[tid];
    float2 x1 = buf[tid + T];
    float2 x2 = buf[tid + 2u * T];
    float2 x3 = buf[tid + 3u * T];
    float a1 = two_pi_over_n * float(pos * 32u);
    float c1;
    float s1 = sincos(a1, c1);
    opentsne_fft_apply_twiddle3(x1, x2, x3, float2(c1, s1));
    opentsne_fft_radix4(x0, x1, x2, x3, inverse);
    uint wr = grp * 16u + pos;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf[wr] = x0;
    buf[wr + 4u] = x1;
    buf[wr + 8u] = x2;
    buf[wr + 12u] = x3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  {
    uint pos = tid & 15u;
    uint grp = tid >> 4u;
    float2 x0 = buf[tid];
    float2 x1 = buf[tid + T];
    float2 x2 = buf[tid + 2u * T];
    float2 x3 = buf[tid + 3u * T];
    float a1 = two_pi_over_n * float(pos * 8u);
    float c1;
    float s1 = sincos(a1, c1);
    opentsne_fft_apply_twiddle3(x1, x2, x3, float2(c1, s1));
    opentsne_fft_radix4(x0, x1, x2, x3, inverse);
    uint wr = grp * 64u + pos;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf[wr] = x0;
    buf[wr + 16u] = x1;
    buf[wr + 32u] = x2;
    buf[wr + 48u] = x3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  {
    uint pos = tid & 63u;
    uint grp = tid >> 6u;
    float2 x0 = buf[tid];
    float2 x1 = buf[tid + T];
    float2 x2 = buf[tid + 2u * T];
    float2 x3 = buf[tid + 3u * T];
    float a1 = two_pi_over_n * float(pos * 2u);
    float c1;
    float s1 = sincos(a1, c1);
    opentsne_fft_apply_twiddle3(x1, x2, x3, float2(c1, s1));
    opentsne_fft_radix4(x0, x1, x2, x3, inverse);
    uint wr = grp * 256u + pos;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf[wr] = x0;
    buf[wr + 64u] = x1;
    buf[wr + 128u] = x2;
    buf[wr + 192u] = x3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint b = 0u; b < 2u; ++b) {
    uint j = tid + b * T;
    float2 x0 = buf[j];
    float2 x1 = buf[j + 256u];
    float a1 = two_pi_over_n * float(j);
    float c1;
    float s1 = sincos(a1, c1);
    x1 = complex_mul(x1, float2(c1, s1));
    opentsne_fft_radix2(x0, x1);
    uint off0 = j;
    uint off1 = j + 256u;
    if (column_major) {
      output[off0 * N + lane] = x0;
      output[off1 * N + lane] = x1;
    } else {
      output[lane * N + off0] = x0;
      output[lane * N + off1] = x1;
    }
  }
}

kernel void opentsne_fft_512_rows_stockham(
  device const float2* input [[buffer(0)]],
  device float2* output [[buffer(1)]],
  constant uint& inverse_u [[buffer(2)]],
  uint tid [[thread_index_in_threadgroup]],
  uint row [[threadgroup_position_in_grid]]
) {
  threadgroup float2 buf[512];
  opentsne_fft_stockham512_core(input, output, buf, tid, row, false, inverse_u != 0u);
}

kernel void opentsne_fft_512_cols_stockham(
  device const float2* input [[buffer(0)]],
  device float2* output [[buffer(1)]],
  constant uint& inverse_u [[buffer(2)]],
  uint tid [[thread_index_in_threadgroup]],
  uint col [[threadgroup_position_in_grid]]
) {
  threadgroup float2 buf[512];
  opentsne_fft_stockham512_core(input, output, buf, tid, col, true, inverse_u != 0u);
}

float opentsne_sample_grid_value(device const float2* grid,
                                 constant OpenTsneFFTGridParams& g,
                                 float2 yi) {
  float raw_x = (yi.x - g.lower_x) * g.inv_spacing;
  float raw_y = (yi.y - g.lower_y) * g.inv_spacing;
  float max_cell = float(g.grid_size - 1u);
  raw_x = clamp(raw_x, 0.0f, max_cell);
  raw_y = clamp(raw_y, 0.0f, max_cell);
  uint x0 = min(uint(floor(raw_x)), g.grid_size - 2u);
  uint y0 = min(uint(floor(raw_y)), g.grid_size - 2u);
  uint x1 = x0 + 1u;
  uint y1 = y0 + 1u;
  float tx = raw_x - float(x0);
  float ty = raw_y - float(y0);
  float v00 = grid[y0 * g.fft_size + x0].x;
  float v10 = grid[y0 * g.fft_size + x1].x;
  float v01 = grid[y1 * g.fft_size + x0].x;
  float v11 = grid[y1 * g.fft_size + x1].x;
  return (1.0f - tx) * (1.0f - ty) * v00 +
    tx * (1.0f - ty) * v10 +
    (1.0f - tx) * ty * v01 +
    tx * ty * v11;
}

kernel void opentsne_fft_sum_q_rows(
  device const float2* current [[buffer(0)]],
  device const float2* q_grid [[buffer(1)]],
  device float* row_sums [[buffer(2)]],
  constant OpenTsneFFTGridParams& g [[buffer(3)]],
  uint row [[thread_position_in_grid]]
) {
  if (row >= g.n) return;
  float2 yi = current[row];
  if (!isfinite(yi.x)) yi.x = 0.0f;
  if (!isfinite(yi.y)) yi.y = 0.0f;
  row_sums[row] = opentsne_sample_grid_value(q_grid, g, yi);
}

kernel void opentsne_fft_sum_q_blocks(
  device const float2* current [[buffer(0)]],
  device const float2* q_grid [[buffer(1)]],
  device float* block_sums [[buffer(2)]],
  constant OpenTsneFFTGridParams& g [[buffer(3)]],
  constant uint& block_size [[buffer(4)]],
  uint block_id [[thread_position_in_grid]]
) {
  uint begin = block_id * block_size;
  if (begin >= g.n) return;
  uint end = min(g.n, begin + block_size);
  float sum = 0.0f;
  for (uint row = begin; row < end; ++row) {
    float2 yi = current[row];
    if (!isfinite(yi.x)) yi.x = 0.0f;
    if (!isfinite(yi.y)) yi.y = 0.0f;
    sum += opentsne_sample_grid_value(q_grid, g, yi);
  }
  block_sums[block_id] = sum;
}

kernel void opentsne_fft_finalize_sum_q(
  device const float* block_sums [[buffer(0)]],
  device float* inv_sum_q [[buffer(1)]],
  constant uint& block_count [[buffer(2)]],
  constant uint& n [[buffer(3)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid > 0u) return;
  float sum_q = -float(n);
  for (uint i = 0; i < block_count; ++i) {
    sum_q += block_sums[i];
  }
  if (!isfinite(sum_q) || sum_q <= 0.0f) {
    sum_q = 1.1754943508222875e-38f;
  }
  inv_sum_q[0] = 1.0f / sum_q;
}

kernel void opentsne_fft_layout_stats_blocks(
  device const float2* current [[buffer(0)]],
  device OpenTsneLayoutStats* block_stats [[buffer(1)]],
  constant uint& n [[buffer(2)]],
  constant uint& block_size [[buffer(3)]],
  uint block_id [[thread_position_in_grid]]
) {
  uint begin = block_id * block_size;
  if (begin >= n) return;
  uint end = min(n, begin + block_size);
  float min_x = INFINITY;
  float max_x = -INFINITY;
  float min_y = INFINITY;
  float max_y = -INFINITY;
  float sum_x = 0.0f;
  float sum_y = 0.0f;
  for (uint row = begin; row < end; ++row) {
    float2 yi = current[row];
    if (!isfinite(yi.x)) yi.x = 0.0f;
    if (!isfinite(yi.y)) yi.y = 0.0f;
    min_x = min(min_x, yi.x);
    max_x = max(max_x, yi.x);
    min_y = min(min_y, yi.y);
    max_y = max(max_y, yi.y);
    sum_x += yi.x;
    sum_y += yi.y;
  }
  block_stats[block_id] = OpenTsneLayoutStats{min_x, max_x, min_y, max_y, sum_x, sum_y};
}

kernel void opentsne_fft_finalize_layout_stats(
  device const OpenTsneLayoutStats* block_stats [[buffer(0)]],
  device OpenTsneFFTGridParams* grid_params_out [[buffer(1)]],
  device float2* center_out [[buffer(2)]],
  constant uint& block_count [[buffer(3)]],
  constant uint& n [[buffer(4)]],
  constant uint& grid_size [[buffer(5)]],
  constant uint& fft_size [[buffer(6)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid > 0u) return;
  float min_x = INFINITY;
  float max_x = -INFINITY;
  float min_y = INFINITY;
  float max_y = -INFINITY;
  float sum_x = 0.0f;
  float sum_y = 0.0f;
  for (uint i = 0u; i < block_count; ++i) {
    OpenTsneLayoutStats s = block_stats[i];
    min_x = min(min_x, s.min_x);
    max_x = max(max_x, s.max_x);
    min_y = min(min_y, s.min_y);
    max_y = max(max_y, s.max_y);
    sum_x += s.sum_x;
    sum_y += s.sum_y;
  }
  float cx = 0.5f * (min_x + max_x);
  float cy = 0.5f * (min_y + max_y);
  float span = max(max_x - min_x, max_y - min_y);
  if (!isfinite(span) || span <= 0.0f) span = 1.0f;
  float half_span = 0.55f * span + 1.0e-3f;
  float spacing = (2.0f * half_span) / float(max(2u, grid_size) - 1u);
  if (!isfinite(spacing) || spacing <= 0.0f) spacing = 1.0f;
  grid_params_out[0] = OpenTsneFFTGridParams{
    n,
    grid_size,
    fft_size,
    cx - half_span,
    cy - half_span,
    1.0f / spacing,
    spacing,
    1.0f
  };
  float inv_n = n > 0u ? 1.0f / float(n) : 0.0f;
  center_out[0] = float2(sum_x * inv_n, sum_y * inv_n);
}

// In compact mode every input ID contributes the same force at both ends.
kernel void opentsne_compact_attraction(
    device const uint* ids [[buffer(0)]],
    device const float2* current [[buffer(1)]],
    device atomic_float* attraction [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant float& mass [[buffer(4)]],
    constant uint& first [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint local = group * 8u + sg;
  if (local >= rows) return;
  const uint row = first + local;
  float2 force = float2(0.0f);
  if (lane < 30u) {
    const uint peer = ids[ulong(local) * 30u + lane] - 1u;
    const float2 delta = current[row] - current[peer];
    force = (mass / (1.0f + dot(delta, delta))) * delta;
    atomic_fetch_add_explicit(attraction + 2ul * peer,
      -force.x, memory_order_relaxed);
    atomic_fetch_add_explicit(attraction + 2ul * peer + 1u,
      -force.y, memory_order_relaxed);
  }
  const float fx = simd_sum(force.x), fy = simd_sum(force.y);
  if (lane == 0u) {
    atomic_fetch_add_explicit(attraction + 2ul * row, fx, memory_order_relaxed);
    atomic_fetch_add_explicit(attraction + 2ul * row + 1u, fy,
      memory_order_relaxed);
  }
}

kernel void opentsne_epoch_fft_grid(
  device const ulong* row_ptr [[buffer(0)]],
  device const int* col_idx [[buffer(1)]],
  device const float* p_val [[buffer(2)]],
  device const float2* current [[buffer(3)]],
  device float2* next_current [[buffer(4)]],
  device float2* gains [[buffer(5)]],
  device float2* updates [[buffer(6)]],
  device const float2* q2_grid [[buffer(7)]],
  device const float2* xq2_grid [[buffer(8)]],
  device const float2* yq2_grid [[buffer(9)]],
  constant OpenTsneMetalParams& p [[buffer(10)]],
  constant OpenTsneFFTGridParams& g [[buffer(11)]],
  device const float* inv_sum_q_device [[buffer(12)]],
  constant uint& first_row [[buffer(18)]],
  constant ulong& edge_base [[buffer(19)]],
  constant uint& index_base [[buffer(20)]],
  uint local_row [[thread_position_in_grid]]
) {
  uint row = first_row + local_row;
  if (row >= p.n) return;
  constexpr float eps = 1.0e-12f;
  float2 yi = current[row];
  if (!isfinite(yi.x)) yi.x = 0.0f;
  if (!isfinite(yi.y)) yi.y = 0.0f;
  float q2_value = opentsne_sample_grid_value(q2_grid, g, yi);
  float xq2_value = opentsne_sample_grid_value(xq2_grid, g, yi);
  float yq2_value = opentsne_sample_grid_value(yq2_grid, g, yi);
  float inv_sum_q = inv_sum_q_device[0];
  float2 grad = float2(
    -(yi.x * q2_value - xq2_value) * inv_sum_q,
    -(yi.y * q2_value - yq2_value) * inv_sum_q
  );

  if (index_base == 2u) {
    // Compact mode binds the already accumulated attraction in this slot.
    grad += reinterpret_cast<device const float2*>(row_ptr)[row];
  } else {
    ulong begin = row_ptr[local_row] - edge_base;
    ulong end = row_ptr[local_row + 1u] - edge_base;
    for (ulong pos = begin; pos < end; ++pos) {
      int j = col_idx[pos] - int(index_base);
      if (j < 0 || uint(j) >= p.n || uint(j) == row) continue;
      float2 diff = yi - current[uint(j)];
      float d2 = dot(diff, diff);
      float q = 1.0f / (1.0f + d2);
      grad += (p.exaggeration * p_val[pos] * q) * diff;
    }
  }

  float2 gain = gains[row];
  float2 update = updates[row];
  float sx0 = sign_component(update.x);
  float sx1 = sign_component(update.y);
  float sg0 = sign_component(grad.x);
  float sg1 = sign_component(grad.y);
  gain.x = sx0 != sg0 ? gain.x + 0.2f : gain.x * 0.8f + p.min_gain;
  gain.y = sx1 != sg1 ? gain.y + 0.2f : gain.y * 0.8f + p.min_gain;
  gain = max(gain, float2(p.min_gain, p.min_gain));

  update = p.momentum * update - p.learning_rate * gain * grad;
  float step_norm2 = dot(update, update);
  float max_step2 = p.max_step_norm * p.max_step_norm;
  if (isfinite(max_step2) && max_step2 > 0.0f && step_norm2 > max_step2) {
    update *= p.max_step_norm / (sqrt(step_norm2) + eps);
  }

  next_current[row] = yi + update;
  gains[row] = gain;
  updates[row] = update;
}

kernel void opentsne_epoch_fft_grid_debug(
  device const ulong* row_ptr [[buffer(0)]],
  device const int* col_idx [[buffer(1)]],
  device const float* p_val [[buffer(2)]],
  device const float2* current [[buffer(3)]],
  device float2* next_current [[buffer(4)]],
  device float2* gains [[buffer(5)]],
  device float2* updates [[buffer(6)]],
  device const float2* q2_grid [[buffer(7)]],
  device const float2* xq2_grid [[buffer(8)]],
  device const float2* yq2_grid [[buffer(9)]],
  constant OpenTsneMetalParams& p [[buffer(10)]],
  constant OpenTsneFFTGridParams& g [[buffer(11)]],
  device const float* inv_sum_q_device [[buffer(12)]],
  device float* repulsive_norm2 [[buffer(13)]],
  device float* attractive_norm2 [[buffer(14)]],
  device float* gradient_norm2 [[buffer(15)]],
  device float* update_norm2 [[buffer(16)]],
  device float* layout_norm2 [[buffer(17)]],
  constant uint& first_row [[buffer(18)]],
  constant ulong& edge_base [[buffer(19)]],
  constant uint& index_base [[buffer(20)]],
  uint local_row [[thread_position_in_grid]]
) {
  uint row = first_row + local_row;
  if (row >= p.n) return;
  constexpr float eps = 1.0e-12f;
  float2 yi = current[row];
  if (!isfinite(yi.x)) yi.x = 0.0f;
  if (!isfinite(yi.y)) yi.y = 0.0f;

  float q2_value = opentsne_sample_grid_value(q2_grid, g, yi);
  float xq2_value = opentsne_sample_grid_value(xq2_grid, g, yi);
  float yq2_value = opentsne_sample_grid_value(yq2_grid, g, yi);
  float inv_sum_q = inv_sum_q_device[0];
  float2 repulsive = float2(
    -(yi.x * q2_value - xq2_value) * inv_sum_q,
    -(yi.y * q2_value - yq2_value) * inv_sum_q
  );
  float2 attractive = float2(0.0f, 0.0f);

  ulong begin = row_ptr[local_row] - edge_base;
  ulong end = row_ptr[local_row + 1u] - edge_base;
  for (ulong pos = begin; pos < end; ++pos) {
    int j = col_idx[pos] - int(index_base);
    if (j < 0 || uint(j) >= p.n || uint(j) == row) continue;
    float2 diff = yi - current[uint(j)];
    float d2 = dot(diff, diff);
    float q = 1.0f / (1.0f + d2);
    attractive += (p.exaggeration * p_val[pos] * q) * diff;
  }

  float2 grad = repulsive + attractive;
  float2 gain = gains[row];
  float2 update = updates[row];
  float sx0 = sign_component(update.x);
  float sx1 = sign_component(update.y);
  float sg0 = sign_component(grad.x);
  float sg1 = sign_component(grad.y);
  gain.x = sx0 != sg0 ? gain.x + 0.2f : gain.x * 0.8f + p.min_gain;
  gain.y = sx1 != sg1 ? gain.y + 0.2f : gain.y * 0.8f + p.min_gain;
  gain = max(gain, float2(p.min_gain, p.min_gain));

  update = p.momentum * update - p.learning_rate * gain * grad;
  float step_norm2 = dot(update, update);
  float max_step2 = p.max_step_norm * p.max_step_norm;
  if (isfinite(max_step2) && max_step2 > 0.0f && step_norm2 > max_step2) {
    update *= p.max_step_norm / (sqrt(step_norm2) + eps);
    step_norm2 = dot(update, update);
  }

  float2 next = yi + update;
  next_current[row] = next;
  gains[row] = gain;
  updates[row] = update;

  repulsive_norm2[row] = dot(repulsive, repulsive);
  attractive_norm2[row] = dot(attractive, attractive);
  gradient_norm2[row] = dot(grad, grad);
  update_norm2[row] = step_norm2;
  layout_norm2[row] = dot(next, next);
}

void affine_weighted_fallback(
  device const float* reference_layout,
  device const int* projection_indices,
  device const float* projection_distances,
  device float* out,
  device float* confidence_out,
  device int* used_neighbors_out,
  device int* fallback_out,
  uint n_reference,
  uint n_query,
  uint projection_k,
  uint used_neighbors,
  uint n_components,
  uint row,
  float rho,
  float sigma
) {
  float all_weight_sum = 0.0f;
  float y[3] = {0.0f, 0.0f, 0.0f};
  for (uint j = 0u; j < projection_k; ++j) {
    int idx = projection_indices[j * n_query + row] - 1;
    if (idx < 0 || uint(idx) >= n_reference) continue;
    float d = projection_distances[j * n_query + row];
    if (!isfinite(d) || d < 0.0f) continue;
    float adjusted = max(0.0f, d - rho);
    float w = exp(-adjusted / max(sigma, 1.4901161193847656e-8f));
    if (!isfinite(w) || w <= 0.0f) continue;
    all_weight_sum += w;
    for (uint dim = 0u; dim < n_components; ++dim) {
      y[dim] += w * reference_layout[dim * n_reference + uint(idx)];
    }
  }
  if (!isfinite(all_weight_sum) || all_weight_sum <= 0.0f) {
    all_weight_sum = 1.0f;
  }
  for (uint dim = 0u; dim < n_components; ++dim) {
    out[dim * n_query + row] = y[dim] / all_weight_sum;
  }
  confidence_out[row] = 0.0f;
  used_neighbors_out[row] = int(used_neighbors);
  fallback_out[row] = 1;
}

kernel void project_embedding_affine_rows(
  device const float* reference_data [[buffer(0)]],
  device const float* query_data [[buffer(1)]],
  device const float* reference_layout [[buffer(2)]],
  device const int* projection_indices [[buffer(3)]],
  device const float* projection_distances [[buffer(4)]],
  device float* out [[buffer(5)]],
  device float* confidence_out [[buffer(6)]],
  device int* used_neighbors_out [[buffer(7)]],
  device int* fallback_out [[buffer(8)]],
  constant uint& n_reference [[buffer(9)]],
  constant uint& n_query [[buffer(10)]],
  constant uint& n_features [[buffer(11)]],
  constant uint& projection_k [[buffer(12)]],
  constant uint& max_neighbors [[buffer(13)]],
  constant float& ridge [[buffer(14)]],
  constant float& max_extrapolation [[buffer(15)]],
  constant uint& n_components [[buffer(16)]],
  uint row [[thread_position_in_grid]]
) {
  if (row >= n_query) return;

  constexpr float eps = 1.4901161193847656e-8f;
  constexpr float inf = 3.4028234663852886e+38f;
  uint m = min(max(max_neighbors, 3u), min(projection_k, uint(FASTEMBEDR_METAL_AFFINE_MAX_NEIGHBORS)));

  float distances[FASTEMBEDR_METAL_PROJECTION_MAX_K];
  float scratch[FASTEMBEDR_METAL_PROJECTION_MAX_K];
  float weights[FASTEMBEDR_METAL_AFFINE_MAX_NEIGHBORS];
  int refs[FASTEMBEDR_METAL_AFFINE_MAX_NEIGHBORS];
  float centered[FASTEMBEDR_METAL_AFFINE_MAX_NEIGHBORS];
  float row_norm[FASTEMBEDR_METAL_AFFINE_MAX_NEIGHBORS];
  float y_center[3];
  float gram[FASTEMBEDR_METAL_AFFINE_MAX_NEIGHBORS * FASTEMBEDR_METAL_AFFINE_MAX_NEIGHBORS];
  float rhs[FASTEMBEDR_METAL_AFFINE_MAX_NEIGHBORS * 3];
  float q[FASTEMBEDR_METAL_AFFINE_MAX_NEIGHBORS];

  int zero_col = -1;
  float rho = inf;
  for (uint j = 0u; j < projection_k; ++j) {
    uint pos = j * n_query + row;
    int idx = projection_indices[pos] - 1;
    float d = projection_distances[pos];
    bool valid = idx >= 0 && uint(idx) < n_reference && isfinite(d) && d >= 0.0f;
    distances[j] = valid ? d : inf;
    if (valid && d <= eps && zero_col < 0) zero_col = int(j);
    if (valid) rho = min(rho, d);
  }
  if (!isfinite(rho)) rho = 0.0f;

  if (zero_col >= 0) {
    int ref = projection_indices[uint(zero_col) * n_query + row] - 1;
    for (uint dim = 0u; dim < n_components; ++dim) {
      out[dim * n_query + row] =
        reference_layout[dim * n_reference + uint(ref)];
    }
    confidence_out[row] = 1.0f;
    used_neighbors_out[row] = 1;
    fallback_out[row] = 0;
    return;
  }

  int positive_count = 0;
  for (uint j = 0u; j < projection_k; ++j) {
    float adjusted = max(0.0f, distances[j] - rho);
    if (isfinite(adjusted) && adjusted > eps) scratch[positive_count++] = adjusted;
  }
  float sigma = positive_count > 0 ? median_local(scratch, positive_count) : max(rho, eps);
  if (!isfinite(sigma) || sigma < eps) sigma = eps;

  float weight_sum = 0.0f;
  float weight_sq_sum = 0.0f;
  for (uint j = 0u; j < m; ++j) {
    int idx = projection_indices[j * n_query + row] - 1;
    refs[j] = idx;
    float adjusted = max(0.0f, distances[j] - rho);
    float w = (idx >= 0 && uint(idx) < n_reference && isfinite(adjusted)) ? exp(-adjusted / sigma) : 0.0f;
    weights[j] = w;
    weight_sum += w;
    weight_sq_sum += w * w;
  }

  if (!isfinite(weight_sum) || weight_sum <= 0.0f) {
    affine_weighted_fallback(
      reference_layout, projection_indices, projection_distances, out,
      confidence_out, used_neighbors_out, fallback_out, n_reference, n_query,
      projection_k, m, n_components, row, rho, sigma
    );
    return;
  }
  for (uint j = 0u; j < m; ++j) weights[j] /= weight_sum;

  for (uint dim = 0u; dim < n_components; ++dim) {
    y_center[dim] = 0.0f;
  }
  for (uint j = 0u; j < m; ++j) {
    int ref = refs[j];
    if (ref < 0 || uint(ref) >= n_reference) continue;
    float w = weights[j];
    for (uint dim = 0u; dim < n_components; ++dim) {
      y_center[dim] +=
        w * reference_layout[dim * n_reference + uint(ref)];
    }
  }

  float layout_radius_sq = 0.0f;
  for (uint a = 0u; a < m; ++a) {
    int ref_a = refs[a];
    float sqrt_wa = sqrt(max(weights[a], 0.0f));
    float radius_sq = 0.0f;
    for (uint dim = 0u; dim < n_components; ++dim) {
      float yc = (ref_a >= 0 && uint(ref_a) < n_reference) ?
        reference_layout[dim * n_reference + uint(ref_a)] -
          y_center[dim] : 0.0f;
      rhs[a * n_components + dim] = sqrt_wa * yc;
      radius_sq += yc * yc;
    }
    layout_radius_sq = max(layout_radius_sq, radius_sq);
    row_norm[a] = 0.0f;
    q[a] = 0.0f;
  }

  for (uint a = 0u; a < m * m; ++a) gram[a] = 0.0f;
  for (uint f = 0u; f < n_features; ++f) {
    float x_center_f = 0.0f;
    for (uint j = 0u; j < m; ++j) {
      int ref_j = refs[j];
      if (ref_j >= 0 && uint(ref_j) < n_reference) {
        x_center_f += weights[j] * reference_data[uint(ref_j) + f * n_reference];
      }
    }
    float query_centered = query_data[row + f * n_query] - x_center_f;
    for (uint a = 0u; a < m; ++a) {
      int ref_a = refs[a];
      float value = (ref_a >= 0 && uint(ref_a) < n_reference) ?
        reference_data[uint(ref_a) + f * n_reference] - x_center_f :
        0.0f;
      centered[a] = value;
      row_norm[a] += value * value;
      q[a] += query_centered * value;
    }
    for (uint a = 0u; a < m; ++a) {
      for (uint b = 0u; b <= a; ++b) {
        gram[a * m + b] += centered[a] * centered[b];
      }
    }
  }

  float trace = 0.0f;
  for (uint a = 0u; a < m; ++a) {
    float sqrt_wa = sqrt(max(weights[a], 0.0f));
    trace += weights[a] * row_norm[a];
    q[a] *= sqrt_wa;
    for (uint b = 0u; b <= a; ++b) {
      float sqrt_wb = sqrt(max(weights[b], 0.0f));
      float value = sqrt_wa * sqrt_wb * gram[a * m + b];
      gram[a * m + b] = value;
      gram[b * m + a] = value;
    }
  }
  float lambda = ridge * max(trace, eps) + eps;
  for (uint a = 0u; a < m; ++a) gram[a * m + a] += lambda;

  bool ok = true;
  for (uint j = 0u; j < m && ok; ++j) {
    float sum_value = gram[j * m + j];
    for (uint kk = 0u; kk < j; ++kk) {
      float l = gram[j * m + kk];
      sum_value -= l * l;
    }
    if (!isfinite(sum_value) || sum_value <= eps) {
      ok = false;
      break;
    }
    float diag = sqrt(sum_value);
    gram[j * m + j] = diag;
    for (uint i = j + 1u; i < m; ++i) {
      float s = gram[i * m + j];
      for (uint kk = 0u; kk < j; ++kk) s -= gram[i * m + kk] * gram[j * m + kk];
      gram[i * m + j] = s / diag;
    }
  }
  if (!ok) {
    affine_weighted_fallback(
      reference_layout, projection_indices, projection_distances, out,
      confidence_out, used_neighbors_out, fallback_out, n_reference, n_query,
      projection_k, m, n_components, row, rho, sigma
    );
    return;
  }

  for (uint c = 0u; c < n_components; ++c) {
    for (uint i = 0u; i < m; ++i) {
      float s = rhs[i * n_components + c];
      for (uint kk = 0u; kk < i; ++kk) {
        s -= gram[i * m + kk] * rhs[kk * n_components + c];
      }
      rhs[i * n_components + c] = s / gram[i * m + i];
    }
    for (int ii = int(m) - 1; ii >= 0; --ii) {
      uint i = uint(ii);
      float s = rhs[i * n_components + c];
      for (uint kk = i + 1u; kk < m; ++kk) {
        s -= gram[kk * m + i] * rhs[kk * n_components + c];
      }
      rhs[i * n_components + c] = s / gram[i * m + i];
    }
  }

  float displacement[3] = {0.0f, 0.0f, 0.0f};
  for (uint a = 0u; a < m; ++a) {
    for (uint dim = 0u; dim < n_components; ++dim) {
      displacement[dim] += q[a] * rhs[a * n_components + dim];
    }
  }
  float disp_sq = 0.0f;
  for (uint dim = 0u; dim < n_components; ++dim) {
    disp_sq += displacement[dim] * displacement[dim];
  }
  float max_disp = max_extrapolation * sqrt(max(layout_radius_sq, eps));
  if (disp_sq > max_disp * max_disp) {
    float scale = max_disp / (sqrt(disp_sq) + eps);
    for (uint dim = 0u; dim < n_components; ++dim) {
      displacement[dim] *= scale;
    }
  }

  for (uint dim = 0u; dim < n_components; ++dim) {
    float value = y_center[dim] + displacement[dim];
    if (!isfinite(value)) {
      affine_weighted_fallback(
        reference_layout, projection_indices, projection_distances, out,
        confidence_out, used_neighbors_out, fallback_out, n_reference,
        n_query, projection_k, m, n_components, row, rho, sigma
      );
      return;
    }
    out[dim * n_query + row] = value;
  }
  float effective_n = weight_sq_sum > 0.0f ? (weight_sum * weight_sum) / weight_sq_sum : 1.0f;
  confidence_out[row] = clamp(effective_n / float(m), 0.0f, 1.0f);
  used_neighbors_out[row] = int(m);
  fallback_out[row] = 0;
}

kernel void overwrite_landmark_rows(
  device float* out [[buffer(0)]],
  device const float* landmark_layout [[buffer(1)]],
  device const int* landmark_indices [[buffer(2)]],
  constant uint& n_landmarks [[buffer(3)]],
  constant uint& n [[buffer(4)]],
  constant uint& n_components [[buffer(5)]],
  uint gid [[thread_position_in_grid]]
) {
  uint total = n_landmarks * n_components;
  if (gid >= total) return;
  uint landmark = gid % n_landmarks;
  uint component = gid / n_landmarks;
  int row = landmark_indices[landmark] - 1;
  if (row < 0 || uint(row) >= n) return;
  out[component * n + uint(row)] = landmark_layout[component * n_landmarks + landmark];
}

kernel void structure_score_rows(
  device const float* layout [[buffer(0)]],
  device const int* indices [[buffer(1)]],
  device const int* keep [[buffer(2)]],
  device const int* labels [[buffer(3)]],
  device float* row_scores [[buffer(4)]],
  constant uint& n [[buffer(5)]],
  constant uint& index_rows [[buffer(6)]],
  constant uint& high_rank_limit [[buffer(7)]],
  constant uint& preserve_k [[buffer(8)]],
  constant uint& keep_n [[buffer(9)]],
  constant uint& compact_indices [[buffer(10)]],
  constant uint& n_label_levels [[buffer(11)]],
  uint kk [[thread_position_in_grid]]
) {
  if (kk >= keep_n) return;
  int query = keep[kk] - 1;
  if (query < 0 || uint(query) >= n) return;
  int index_row = compact_indices != 0u ? int(kk) : query;
  if (index_row < 0 || uint(index_row) >= index_rows) return;

  float low_dist[FASTEMBEDR_METAL_SCORE_MAX_K];
  int low_idx[FASTEMBEDR_METAL_SCORE_MAX_K];
  float high_dist[FASTEMBEDR_METAL_SCORE_MAX_K];
  int high_idx[FASTEMBEDR_METAL_SCORE_MAX_K];
  int low_count = 0;
  int high_count = 0;

  for (uint r = 0u; r < preserve_k; ++r) {
    int high_nb = indices[r * index_rows + uint(index_row)] - 1;
    if (high_nb < 0 || uint(high_nb) >= n) continue;
    float d2 = layout_d2_2d_metal(layout, n, query, high_nb);
    int pos = high_count;
    ++high_count;
    while (pos > 0 && pair_less_metal(d2, high_nb, high_dist[pos - 1], high_idx[pos - 1])) {
      high_dist[pos] = high_dist[pos - 1];
      high_idx[pos] = high_idx[pos - 1];
      --pos;
    }
    high_dist[pos] = d2;
    high_idx[pos] = high_nb;
  }

  for (uint candidate = 0u; candidate < n; ++candidate) {
    if (int(candidate) == query) continue;
    float d2 = layout_d2_2d_metal(layout, n, query, int(candidate));
    insert_top_neighbor_metal(low_dist, low_idx, low_count, int(preserve_k), d2, int(candidate));
  }
  if (low_count < int(preserve_k)) return;

  int shared = 0;
  float trust_penalty = 0.0f;
  for (uint r = 0u; r < preserve_k; ++r) {
    int rank = high_rank_metal(indices, index_rows, index_row, low_idx[r], int(high_rank_limit));
    if (rank <= int(preserve_k)) ++shared;
    trust_penalty += max(0.0f, float(rank - int(preserve_k)));
  }

  float cont_penalty = 0.0f;
  for (int t = 0; t < high_count; ++t) {
    int lower_rank_count = 0;
    for (uint candidate = 0u; candidate < n; ++candidate) {
      if (int(candidate) == query) continue;
      float d2 = layout_d2_2d_metal(layout, n, query, int(candidate));
      if (pair_less_metal(d2, int(candidate), high_dist[t], high_idx[t])) ++lower_rank_count;
    }
    int low_rank = 1 + lower_rank_count;
    cont_penalty += max(0.0f, float(low_rank - int(preserve_k)));
  }

  float label_accuracy = 0.0f;
  float label_accuracy_n = 0.0f;
  if (n_label_levels > 0u) {
    int truth = labels[query];
    if (truth >= 1 && uint(truth) <= n_label_levels) {
      int best_label = 0;
      int best_count = 0;
      for (uint label = 1u; label <= n_label_levels; ++label) {
        int count = 0;
        for (uint r = 0u; r < preserve_k; ++r) {
          if (labels[low_idx[r]] == int(label)) ++count;
        }
        if (count > best_count) {
          best_count = count;
          best_label = int(label);
        }
      }
      if (best_count > 0) {
        label_accuracy = best_label == truth ? 1.0f : 0.0f;
        label_accuracy_n = 1.0f;
      }
    }
  }

  float trust_denom = float(preserve_k) * max(1.0f, float(high_rank_limit + 1u - preserve_k));
  float cont_denom = float(preserve_k) * max(1.0f, float(n - preserve_k));
  float preservation = float(shared) / float(preserve_k);
  float trust = clamp(1.0f - trust_penalty / trust_denom, 0.0f, 1.0f);
  float continuity = clamp(1.0f - cont_penalty / cont_denom, 0.0f, 1.0f);
  uint base = kk * FASTEMBEDR_METAL_SCORE_WIDTH;
  row_scores[base] = preservation;
  row_scores[base + 1u] = trust;
  row_scores[base + 2u] = continuity;
  row_scores[base + 3u] = label_accuracy;
  row_scores[base + 4u] = label_accuracy_n;
  row_scores[base + 5u] = 1.0f;
}

kernel void silhouette_rows(
  device const float* layout [[buffer(0)]],
  device const int* labels [[buffer(1)]],
  device const int* counts [[buffer(2)]],
  device float* row_scores [[buffer(3)]],
  constant uint& n [[buffer(4)]],
  constant uint& n_label_levels [[buffer(5)]],
  uint row [[thread_position_in_grid]]
) {
  if (row >= n) return;
  int own_label = labels[row];
  if (own_label < 1 || uint(own_label) > n_label_levels) return;
  float x0 = layout[row];
  float x1 = layout[n + row];
  if (!isfinite(x0) || !isfinite(x1)) return;

  float sums[FASTEMBEDR_METAL_MAX_LABELS + 1];
  for (uint label = 0u; label <= n_label_levels; ++label) sums[label] = 0.0f;

  for (uint j = 0u; j < n; ++j) {
    if (j == row) continue;
    int label = labels[j];
    if (label < 1 || uint(label) > n_label_levels) continue;
    float y0 = layout[j];
    float y1 = layout[n + j];
    if (!isfinite(y0) || !isfinite(y1)) continue;
    float dx = x0 - y0;
    float dy = x1 - y1;
    sums[label] += sqrt(dx * dx + dy * dy);
  }

  int own_count = counts[own_label] - 1;
  float a = own_count > 0 ? sums[own_label] / float(own_count) : 0.0f;
  float b = 3.4028234663852886e+38f;
  for (uint label = 1u; label <= n_label_levels; ++label) {
    if (int(label) == own_label || counts[label] <= 0) continue;
    b = min(b, sums[label] / float(counts[label]));
  }
  float value = 0.0f;
  if (isfinite(b)) {
    float denom = max(a, b);
    value = denom > 0.0f ? (b - a) / denom : 0.0f;
  }
  uint base = row * 2u;
  row_scores[base] = value;
  row_scores[base + 1u] = 1.0f;
}
)METAL";
}

NSUInteger bounded_threads(id<MTLComputePipelineState> pipeline,
                           const NSUInteger cap = 256) {
  const NSUInteger max_threads = [pipeline maxTotalThreadsPerThreadgroup];
  if (max_threads < 1) Rcpp::stop("Metal pipeline reports no available threads.");
  NSUInteger threads = std::min<NSUInteger>(max_threads, cap);
  NSUInteger power = 1;
  while ((power << 1u) <= threads) power <<= 1u;
  return power;
}

void wait_for_command(id<MTLCommandBuffer> command_buffer,
                      const char* stage) {
  [command_buffer commit];
  [command_buffer waitUntilCompleted];
  if (command_buffer.status == MTLCommandBufferStatusError) {
    Rcpp::stop("Metal %s command failed: %s", stage, ns_error_message(command_buffer.error).c_str());
  }
}

id<MTLBuffer> metal_private_buffer_from_bytes(MetalEmbeddingState& state,
                                              const void* data,
                                              const std::size_t length,
                                              const char* label) {
  if (length == 0u) {
    return [state.device newBufferWithLength:1u options:MTLResourceStorageModePrivate];
  }
  id<MTLBuffer> staging = [state.device newBufferWithBytes:data
                                                     length:length
                                                    options:MTLResourceStorageModeShared];
  id<MTLBuffer> device_buffer = [state.device newBufferWithLength:length
                                                          options:MTLResourceStorageModePrivate];
  if (staging == nil || device_buffer == nil) {
    if (staging != nil) [staging release];
    if (device_buffer != nil) [device_buffer release];
    Rcpp::stop("Failed to allocate Metal staging buffer for %s.", label);
  }
  id<MTLCommandBuffer> command_buffer = [state.queue commandBuffer];
  id<MTLBlitCommandEncoder> blit = [command_buffer blitCommandEncoder];
  [blit copyFromBuffer:staging
          sourceOffset:0
              toBuffer:device_buffer
     destinationOffset:0
                  size:length];
  [blit endEncoding];
  wait_for_command(command_buffer, label);
  [staging release];
  return device_buffer;
}

void metal_copy_buffer_to_host(MetalEmbeddingState& state,
                               id<MTLBuffer> device_buffer,
                               void* out,
                               const std::size_t length,
                               const char* label) {
  if (length == 0u) return;
  id<MTLBuffer> staging = [state.device newBufferWithLength:length
                                                    options:MTLResourceStorageModeShared];
  if (staging == nil) {
    Rcpp::stop("Failed to allocate Metal readback buffer for %s.", label);
  }
  id<MTLCommandBuffer> command_buffer = [state.queue commandBuffer];
  id<MTLBlitCommandEncoder> blit = [command_buffer blitCommandEncoder];
  [blit copyFromBuffer:device_buffer
          sourceOffset:0
              toBuffer:staging
     destinationOffset:0
                  size:length];
  [blit endEncoding];
  wait_for_command(command_buffer, label);
  std::memcpy(out, [staging contents], length);
  [staging release];
}

struct MetalStageTimingEntry {
  std::string stage;
  int command_count = 0;
  double wall_sec = 0.0;
  double gpu_sec = 0.0;
  int gpu_timestamp_count = 0;
};

bool metal_stage_timing_enabled() {
  const char* raw = std::getenv("FASTEMBEDR_METAL_STAGE_TIMING");
  if (raw == nullptr || raw[0] == '\0') return false;
  std::string value(raw);
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
    return static_cast<char>(std::tolower(ch));
  });
  return value != "0" && value != "false" && value != "no" && value != "off";
}

class MetalStageTimer {
 public:
  explicit MetalStageTimer(const bool enabled) : enabled_(enabled) {}

  bool enabled() const { return enabled_; }

  void record(id<MTLCommandBuffer> command_buffer,
              const char* stage,
              const std::chrono::steady_clock::time_point start) {
    if (!enabled_) return;
    const auto stop = std::chrono::steady_clock::now();
    const double wall_sec =
      std::chrono::duration<double>(stop - start).count();
    MetalStageTimingEntry& entry = entry_for(stage);
    entry.command_count += 1;
    entry.wall_sec += wall_sec;

    bool has_gpu_timestamp = false;
    double gpu_sec = 0.0;
    if (command_buffer != nil &&
        [command_buffer respondsToSelector:@selector(GPUStartTime)] &&
        [command_buffer respondsToSelector:@selector(GPUEndTime)]) {
      const double gpu_start = [command_buffer GPUStartTime];
      const double gpu_end = [command_buffer GPUEndTime];
      if (std::isfinite(gpu_start) && std::isfinite(gpu_end) && gpu_end > gpu_start) {
        has_gpu_timestamp = true;
        gpu_sec = gpu_end - gpu_start;
      }
    }
    if (has_gpu_timestamp) {
      entry.gpu_sec += gpu_sec;
      entry.gpu_timestamp_count += 1;
    }
  }

  Rcpp::DataFrame to_data_frame() const {
    const R_xlen_t n = static_cast<R_xlen_t>(entries_.size());
    Rcpp::CharacterVector stage(n);
    Rcpp::IntegerVector command_count(n);
    Rcpp::NumericVector wall_sec(n);
    Rcpp::NumericVector gpu_sec(n);
    Rcpp::LogicalVector gpu_timestamps_available(n);
    for (R_xlen_t i = 0; i < n; ++i) {
      const MetalStageTimingEntry& entry = entries_[static_cast<std::size_t>(i)];
      stage[i] = entry.stage;
      command_count[i] = entry.command_count;
      wall_sec[i] = entry.wall_sec;
      if (entry.gpu_timestamp_count > 0) {
        gpu_sec[i] = entry.gpu_sec;
        gpu_timestamps_available[i] = true;
      } else {
        gpu_sec[i] = NA_REAL;
        gpu_timestamps_available[i] = false;
      }
    }
    return Rcpp::DataFrame::create(
      Rcpp::Named("stage") = stage,
      Rcpp::Named("command_count") = command_count,
      Rcpp::Named("wall_sec") = wall_sec,
      Rcpp::Named("gpu_sec") = gpu_sec,
      Rcpp::Named("gpu_timestamps_available") = gpu_timestamps_available,
      Rcpp::Named("stringsAsFactors") = false
    );
  }

 private:
  MetalStageTimingEntry& entry_for(const char* stage) {
    for (MetalStageTimingEntry& entry : entries_) {
      if (entry.stage == stage) return entry;
    }
    entries_.push_back(MetalStageTimingEntry{std::string(stage), 0, 0.0, 0.0, 0});
    return entries_.back();
  }

  bool enabled_;
  std::vector<MetalStageTimingEntry> entries_;
};

template <typename EncodeFn>
void run_timed_metal_stage(MetalEmbeddingState& state,
                           MetalStageTimer& timer,
                           const char* stage,
                           EncodeFn encode) {
  id<MTLCommandBuffer> command_buffer = [state.queue commandBuffer];
  const auto start = std::chrono::steady_clock::now();
  encode(command_buffer);
  wait_for_command(command_buffer, stage);
  timer.record(command_buffer, stage, start);
}

void dispatch_rows(id<MTLComputeCommandEncoder> encoder,
                   id<MTLComputePipelineState> pipeline,
                   const int n) {
  const NSUInteger threads = bounded_threads(pipeline);
  [encoder dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(n), 1, 1)
    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

MTLSize metal_threadgroup_2d(id<MTLComputePipelineState> pipeline) {
  const NSUInteger max_threads = [pipeline maxTotalThreadsPerThreadgroup];
  if (max_threads >= 256) return MTLSizeMake(16, 16, 1);
  if (max_threads >= 64) return MTLSizeMake(8, 8, 1);
  return MTLSizeMake(std::max<NSUInteger>(1, max_threads), 1, 1);
}

int metal_env_positive_int(const char* name, const int fallback) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return fallback;
  char* end = nullptr;
  const long parsed = std::strtol(raw, &end, 10);
  if (end == raw || parsed <= 0L || parsed > static_cast<long>(std::numeric_limits<int>::max())) {
    return fallback;
  }
  return static_cast<int>(parsed);
}

bool metal_env_flag(const char* name, const bool fallback) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return fallback;
  std::string value(raw);
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
    return static_cast<char>(std::tolower(ch));
  });
  return value == "1" || value == "true" || value == "yes" || value == "on";
}

int metal_tsne_fft_grid_size(const int n) {
  // The native Metal path uses the same FFT-grid objective as the CPU path. On
  // MNIST-scale data, 128 cells is too coarse, while 512 costs too much without
  // improving the plot once Metal uses stable step clipping. Use 256 for large
  // runs by default; FASTEMBEDR_TSNE_FFT_GRID remains an explicit override.
  // Match the CPU accuracy floor for small-data FFT runs.
  const int fallback = n >= 50000 ? 256 : (n >= 10000 ? 256 : 128);
  const int requested = metal_env_positive_int("FASTEMBEDR_TSNE_FFT_GRID", fallback);
  int grid = 32;
  while (grid < requested && grid < 512) grid <<= 1;
  return std::max(32, std::min(512, grid));
}

std::uint32_t log2_power_of_two(const std::uint32_t value) {
  std::uint32_t out = 0;
  std::uint32_t current = value;
  while (current > 1u) {
    current >>= 1u;
    ++out;
  }
  return out;
}

std::vector<float> make_fft_twiddles(const std::uint32_t fft_size,
                                     const std::uint32_t log_fft) {
  const std::uint32_t half_count = fft_size >> 1u;
  std::vector<float> twiddles(static_cast<std::size_t>(log_fft) * half_count * 2u, 0.0f);
  constexpr double two_pi = 6.283185307179586476925286766559;
  for (std::uint32_t stage = 1u; stage <= log_fft; ++stage) {
    const std::uint32_t span_half = 1u << (stage - 1u);
    const std::uint32_t width = span_half << 1u;
    const std::size_t base = static_cast<std::size_t>(stage - 1u) * half_count * 2u;
    for (std::uint32_t j = 0u; j < span_half; ++j) {
      const double angle = two_pi * static_cast<double>(j) / static_cast<double>(width);
      const std::size_t pos = base + static_cast<std::size_t>(j) * 2u;
      twiddles[pos] = static_cast<float>(std::cos(angle));
      twiddles[pos + 1u] = static_cast<float>(std::sin(angle));
    }
  }
  return twiddles;
}

void encode_fft_512_stockham_metal(MetalEmbeddingState& state,
                                   id<MTLCommandBuffer> command_buffer,
                                   id<MTLBuffer> values,
                                   id<MTLBuffer> scratch,
                                   const bool inverse);

void encode_fft_2d_metal_generic(MetalEmbeddingState& state,
                                 id<MTLCommandBuffer> command_buffer,
                                 id<MTLBuffer> values,
                                 id<MTLBuffer> scratch,
                                 id<MTLBuffer> twiddles,
                                 const std::uint32_t fft_size,
                                 const std::uint32_t log_fft,
                                 const bool inverse);

void encode_fft_2d_metal(MetalEmbeddingState& state,
                         id<MTLCommandBuffer> command_buffer,
                         id<MTLBuffer> values,
                         id<MTLBuffer> scratch,
                         id<MTLBuffer> twiddles,
                         const std::uint32_t fft_size,
                         const std::uint32_t log_fft,
                         const bool inverse) {
  if (fft_size == 512u &&
      state.opentsne_fft_512_rows_stockham_pipeline != nil &&
      state.opentsne_fft_512_cols_stockham_pipeline != nil) {
    encode_fft_512_stockham_metal(state, command_buffer, values, scratch, inverse);
    return;
  }

  encode_fft_2d_metal_generic(
    state, command_buffer, values, scratch, twiddles, fft_size, log_fft, inverse
  );
}

void encode_fft_2d_metal_generic(MetalEmbeddingState& state,
                                 id<MTLCommandBuffer> command_buffer,
                                 id<MTLBuffer> values,
                                 id<MTLBuffer> scratch,
                                 id<MTLBuffer> twiddles,
                                 const std::uint32_t fft_size,
                                 const std::uint32_t log_fft,
                                 const bool inverse) {
  const std::uint32_t inverse_u = inverse ? 1u : 0u;
  const MTLSize full_grid = MTLSizeMake(static_cast<NSUInteger>(fft_size),
                                       static_cast<NSUInteger>(fft_size),
                                       1);
  const MTLSize half_row_grid = MTLSizeMake(static_cast<NSUInteger>(fft_size / 2u),
                                           static_cast<NSUInteger>(fft_size),
                                           1);
  const MTLSize half_col_grid = MTLSizeMake(static_cast<NSUInteger>(fft_size),
                                           static_cast<NSUInteger>(fft_size / 2u),
                                           1);

  {
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:state.opentsne_fft_bit_reverse_rows_pipeline];
    [encoder setBuffer:values offset:0 atIndex:0];
    [encoder setBuffer:scratch offset:0 atIndex:1];
    [encoder setBytes:&fft_size length:sizeof(std::uint32_t) atIndex:2];
    [encoder setBytes:&log_fft length:sizeof(std::uint32_t) atIndex:3];
    [encoder dispatchThreads:full_grid
       threadsPerThreadgroup:metal_threadgroup_2d(state.opentsne_fft_bit_reverse_rows_pipeline)];
    [encoder endEncoding];
  }

  for (std::uint32_t stage = 1u; stage <= log_fft; ++stage) {
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:state.opentsne_fft_butterfly_rows_pipeline];
    [encoder setBuffer:scratch offset:0 atIndex:0];
    [encoder setBytes:&fft_size length:sizeof(std::uint32_t) atIndex:1];
    [encoder setBytes:&stage length:sizeof(std::uint32_t) atIndex:2];
    [encoder setBytes:&inverse_u length:sizeof(std::uint32_t) atIndex:3];
    [encoder setBuffer:twiddles offset:0 atIndex:4];
    [encoder dispatchThreads:half_row_grid
       threadsPerThreadgroup:metal_threadgroup_2d(state.opentsne_fft_butterfly_rows_pipeline)];
    [encoder endEncoding];
  }

  {
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:state.opentsne_fft_bit_reverse_cols_pipeline];
    [encoder setBuffer:scratch offset:0 atIndex:0];
    [encoder setBuffer:values offset:0 atIndex:1];
    [encoder setBytes:&fft_size length:sizeof(std::uint32_t) atIndex:2];
    [encoder setBytes:&log_fft length:sizeof(std::uint32_t) atIndex:3];
    [encoder dispatchThreads:full_grid
       threadsPerThreadgroup:metal_threadgroup_2d(state.opentsne_fft_bit_reverse_cols_pipeline)];
    [encoder endEncoding];
  }

  for (std::uint32_t stage = 1u; stage <= log_fft; ++stage) {
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:state.opentsne_fft_butterfly_cols_pipeline];
    [encoder setBuffer:values offset:0 atIndex:0];
    [encoder setBytes:&fft_size length:sizeof(std::uint32_t) atIndex:1];
    [encoder setBytes:&stage length:sizeof(std::uint32_t) atIndex:2];
    [encoder setBytes:&inverse_u length:sizeof(std::uint32_t) atIndex:3];
    [encoder setBuffer:twiddles offset:0 atIndex:4];
    [encoder dispatchThreads:half_col_grid
       threadsPerThreadgroup:metal_threadgroup_2d(state.opentsne_fft_butterfly_cols_pipeline)];
    [encoder endEncoding];
  }

  if (inverse) {
    const std::uint32_t total = fft_size * fft_size;
    const float scale = 1.0f / static_cast<float>(total);
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:state.opentsne_fft_scale_pipeline];
    [encoder setBuffer:values offset:0 atIndex:0];
    [encoder setBytes:&total length:sizeof(std::uint32_t) atIndex:1];
    [encoder setBytes:&scale length:sizeof(float) atIndex:2];
    [encoder dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(total), 1, 1)
       threadsPerThreadgroup:MTLSizeMake(bounded_threads(state.opentsne_fft_scale_pipeline), 1, 1)];
    [encoder endEncoding];
  }
}

void encode_fft_convolution_metal(MetalEmbeddingState& state,
                                  id<MTLCommandBuffer> command_buffer,
                                  id<MTLBuffer> transformed_mass,
                                  id<MTLBuffer> transformed_kernel,
                                  id<MTLBuffer> out,
                                  id<MTLBuffer> scratch,
                                  id<MTLBuffer> twiddles,
                                  const std::uint32_t fft_size,
                                  const std::uint32_t log_fft,
                                  const std::uint32_t total) {
  {
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:state.opentsne_fft_multiply_pipeline];
    [encoder setBuffer:transformed_mass offset:0 atIndex:0];
    [encoder setBuffer:transformed_kernel offset:0 atIndex:1];
    [encoder setBuffer:out offset:0 atIndex:2];
    [encoder setBytes:&total length:sizeof(std::uint32_t) atIndex:3];
    [encoder dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(total), 1, 1)
       threadsPerThreadgroup:MTLSizeMake(bounded_threads(state.opentsne_fft_multiply_pipeline), 1, 1)];
    [encoder endEncoding];
  }
  encode_fft_2d_metal(state, command_buffer, out, scratch, twiddles, fft_size, log_fft, true);
}

void encode_fft_512_stockham_metal(MetalEmbeddingState& state,
                                   id<MTLCommandBuffer> command_buffer,
                                   id<MTLBuffer> values,
                                   id<MTLBuffer> scratch,
                                   const bool inverse) {
  const std::uint32_t inverse_u = inverse ? 1u : 0u;
  const MTLSize groups = MTLSizeMake(512, 1, 1);
  const MTLSize threads = MTLSizeMake(128, 1, 1);
  {
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:state.opentsne_fft_512_rows_stockham_pipeline];
    [encoder setBuffer:values offset:0 atIndex:0];
    [encoder setBuffer:scratch offset:0 atIndex:1];
    [encoder setBytes:&inverse_u length:sizeof(std::uint32_t) atIndex:2];
    [encoder dispatchThreadgroups:groups threadsPerThreadgroup:threads];
    [encoder endEncoding];
  }
  {
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:state.opentsne_fft_512_cols_stockham_pipeline];
    [encoder setBuffer:scratch offset:0 atIndex:0];
    [encoder setBuffer:values offset:0 atIndex:1];
    [encoder setBytes:&inverse_u length:sizeof(std::uint32_t) atIndex:2];
    [encoder dispatchThreadgroups:groups threadsPerThreadgroup:threads];
    [encoder endEncoding];
  }
  if (inverse) {
    const std::uint32_t total = 512u * 512u;
    const float scale = 1.0f / static_cast<float>(total);
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:state.opentsne_fft_scale_pipeline];
    [encoder setBuffer:values offset:0 atIndex:0];
    [encoder setBytes:&total length:sizeof(std::uint32_t) atIndex:1];
    [encoder setBytes:&scale length:sizeof(float) atIndex:2];
    [encoder dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(total), 1, 1)
       threadsPerThreadgroup:MTLSizeMake(bounded_threads(state.opentsne_fft_scale_pipeline), 1, 1)];
    [encoder endEncoding];
  }
}

std::vector<float> numeric_matrix_to_float(const NumericMatrix& x) {
  const std::size_t size = static_cast<std::size_t>(x.nrow()) * x.ncol();
  std::vector<float> out(size);
  const double* begin = x.begin();
  for (std::size_t i = 0; i < size; ++i) {
    out[i] = static_cast<float>(begin[i]);
  }
  return out;
}

NumericMatrix float_to_numeric_matrix(const std::vector<float>& values,
                                      const int nrow,
                                      const int ncol) {
  NumericMatrix out(nrow, ncol);
  const std::size_t size = static_cast<std::size_t>(nrow) * ncol;
  for (std::size_t i = 0; i < size; ++i) {
    out.begin()[i] = static_cast<double>(values[i]);
  }
  return out;
}

NSUInteger mps_float_stride(const NSUInteger columns) {
  return [MPSMatrixDescriptor rowBytesForColumns:columns
                                        dataType:MPSDataTypeFloat32] / sizeof(float);
}

MPSMatrix* make_mps_float_matrix(id<MTLBuffer> buffer,
                                 const NSUInteger rows,
                                 const NSUInteger columns,
                                 const NSUInteger stride) {
  MPSMatrixDescriptor* descriptor = [MPSMatrixDescriptor
    matrixDescriptorWithRows:rows
                     columns:columns
                    rowBytes:stride * sizeof(float)
                    dataType:MPSDataTypeFloat32];
  return [[MPSMatrix alloc] initWithBuffer:buffer descriptor:descriptor];
}

void orthonormalize_float_columns(float* values,
                                  const int rows,
                                  const int columns,
                                  const int stride) {
  constexpr float kMinNorm = 1.0e-12f;
  for (int column = 0; column < columns; ++column) {
    for (int reorthogonalize = 0; reorthogonalize < 2; ++reorthogonalize) {
      for (int previous = 0; previous < column; ++previous) {
        float projection = 0.0f;
        for (int row = 0; row < rows; ++row) {
          projection += values[static_cast<std::size_t>(row) * stride + previous] *
                        values[static_cast<std::size_t>(row) * stride + column];
        }
        for (int row = 0; row < rows; ++row) {
          values[static_cast<std::size_t>(row) * stride + column] -=
            projection * values[static_cast<std::size_t>(row) * stride + previous];
        }
      }
    }
    float norm_squared = 0.0f;
    for (int row = 0; row < rows; ++row) {
      const float value = values[static_cast<std::size_t>(row) * stride + column];
      norm_squared += value * value;
    }
    if (!(norm_squared > kMinNorm) || !std::isfinite(norm_squared)) {
      for (int row = 0; row < rows; ++row) {
        values[static_cast<std::size_t>(row) * stride + column] =
          row == (column % rows) ? 1.0f : 0.0f;
      }
      for (int previous = 0; previous < column; ++previous) {
        float projection = 0.0f;
        for (int row = 0; row < rows; ++row) {
          projection += values[static_cast<std::size_t>(row) * stride + previous] *
                        values[static_cast<std::size_t>(row) * stride + column];
        }
        for (int row = 0; row < rows; ++row) {
          values[static_cast<std::size_t>(row) * stride + column] -=
            projection * values[static_cast<std::size_t>(row) * stride + previous];
        }
      }
      norm_squared = 0.0f;
      for (int row = 0; row < rows; ++row) {
        const float value = values[static_cast<std::size_t>(row) * stride + column];
        norm_squared += value * value;
      }
    }
    const float inverse_norm = 1.0f / std::sqrt(std::max(norm_squared, kMinNorm));
    for (int row = 0; row < rows; ++row) {
      values[static_cast<std::size_t>(row) * stride + column] *= inverse_norm;
    }
  }
}

void symmetric_jacobi_float(std::vector<float> matrix,
                            const int size,
                            std::vector<float>& eigenvalues,
                            std::vector<float>& eigenvectors) {
  eigenvectors.assign(static_cast<std::size_t>(size) * size, 0.0f);
  for (int i = 0; i < size; ++i) eigenvectors[static_cast<std::size_t>(i) * size + i] = 1.0f;

  const int max_iterations = std::max(64, 40 * size * size);
  for (int iteration = 0; iteration < max_iterations; ++iteration) {
    int pivot_row = 0;
    int pivot_column = 1;
    float largest = 0.0f;
    for (int row = 0; row < size; ++row) {
      for (int column = row + 1; column < size; ++column) {
        const float value = std::abs(matrix[static_cast<std::size_t>(row) * size + column]);
        if (value > largest) {
          largest = value;
          pivot_row = row;
          pivot_column = column;
        }
      }
    }
    if (largest <= 1.0e-6f) break;

    const float app = matrix[static_cast<std::size_t>(pivot_row) * size + pivot_row];
    const float aqq = matrix[static_cast<std::size_t>(pivot_column) * size + pivot_column];
    const float apq = matrix[static_cast<std::size_t>(pivot_row) * size + pivot_column];
    const float angle = 0.5f * std::atan2(2.0f * apq, aqq - app);
    const float cosine = std::cos(angle);
    const float sine = std::sin(angle);

    for (int index = 0; index < size; ++index) {
      if (index == pivot_row || index == pivot_column) continue;
      const float aip = matrix[static_cast<std::size_t>(index) * size + pivot_row];
      const float aiq = matrix[static_cast<std::size_t>(index) * size + pivot_column];
      const float rotated_p = cosine * aip - sine * aiq;
      const float rotated_q = sine * aip + cosine * aiq;
      matrix[static_cast<std::size_t>(index) * size + pivot_row] = rotated_p;
      matrix[static_cast<std::size_t>(pivot_row) * size + index] = rotated_p;
      matrix[static_cast<std::size_t>(index) * size + pivot_column] = rotated_q;
      matrix[static_cast<std::size_t>(pivot_column) * size + index] = rotated_q;
    }
    matrix[static_cast<std::size_t>(pivot_row) * size + pivot_row] =
      cosine * cosine * app - 2.0f * sine * cosine * apq + sine * sine * aqq;
    matrix[static_cast<std::size_t>(pivot_column) * size + pivot_column] =
      sine * sine * app + 2.0f * sine * cosine * apq + cosine * cosine * aqq;
    matrix[static_cast<std::size_t>(pivot_row) * size + pivot_column] = 0.0f;
    matrix[static_cast<std::size_t>(pivot_column) * size + pivot_row] = 0.0f;

    for (int row = 0; row < size; ++row) {
      const float vip = eigenvectors[static_cast<std::size_t>(row) * size + pivot_row];
      const float viq = eigenvectors[static_cast<std::size_t>(row) * size + pivot_column];
      eigenvectors[static_cast<std::size_t>(row) * size + pivot_row] = cosine * vip - sine * viq;
      eigenvectors[static_cast<std::size_t>(row) * size + pivot_column] = sine * vip + cosine * viq;
    }
  }

  std::vector<int> order(size);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](const int left, const int right) {
    return matrix[static_cast<std::size_t>(left) * size + left] >
           matrix[static_cast<std::size_t>(right) * size + right];
  });
  eigenvalues.resize(size);
  std::vector<float> sorted_vectors(static_cast<std::size_t>(size) * size);
  for (int column = 0; column < size; ++column) {
    const int source = order[column];
    eigenvalues[column] = matrix[static_cast<std::size_t>(source) * size + source];
    for (int row = 0; row < size; ++row) {
      sorted_vectors[static_cast<std::size_t>(row) * size + column] =
        eigenvectors[static_cast<std::size_t>(row) * size + source];
    }
  }
  eigenvectors.swap(sorted_vectors);
}

void preprocess_pca_input_metal(MetalEmbeddingState& state,
                                id<MTLBuffer> data_buffer,
                                int n,
                                int p,
                                NSUInteger data_stride,
                                bool center_input,
                                bool scale_input,
                                NumericVector& centers,
                                NumericVector& scales) {
  id<MTLBuffer> center_buffer = [state.device
    newBufferWithLength:static_cast<std::size_t>(p) * sizeof(float)
               options:MTLResourceStorageModeShared];
  id<MTLBuffer> scale_buffer = [state.device
    newBufferWithLength:static_cast<std::size_t>(p) * sizeof(float)
               options:MTLResourceStorageModeShared];
  id<MTLBuffer> invalid_buffer = [state.device
    newBufferWithLength:sizeof(std::uint32_t)
               options:MTLResourceStorageModeShared];
  if (center_buffer == nil || scale_buffer == nil || invalid_buffer == nil) {
    if (invalid_buffer != nil) [invalid_buffer release];
    if (scale_buffer != nil) [scale_buffer release];
    if (center_buffer != nil) [center_buffer release];
    Rcpp::stop("Failed to allocate Metal PCA preprocessing buffers.");
  }
  std::memset([invalid_buffer contents], 0, sizeof(std::uint32_t));
  const std::uint32_t rows = static_cast<std::uint32_t>(n);
  const std::uint32_t columns = static_cast<std::uint32_t>(p);
  const std::uint32_t stride = static_cast<std::uint32_t>(data_stride);
  const std::uint32_t apply_center = center_input ? 1u : 0u;
  const std::uint32_t apply_scale = scale_input ? 1u : 0u;
  NSUInteger threads = 1u;
  const NSUInteger limit = std::min<NSUInteger>(
    256u, state.pca_center_scale_pipeline.maxTotalThreadsPerThreadgroup
  );
  while ((threads << 1u) <= limit) threads <<= 1u;
  id<MTLCommandBuffer> command = [state.queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:state.pca_center_scale_pipeline];
  [encoder setBuffer:data_buffer offset:0 atIndex:0];
  [encoder setBuffer:center_buffer offset:0 atIndex:1];
  [encoder setBuffer:scale_buffer offset:0 atIndex:2];
  [encoder setBuffer:invalid_buffer offset:0 atIndex:3];
  [encoder setBytes:&rows length:sizeof(rows) atIndex:4];
  [encoder setBytes:&columns length:sizeof(columns) atIndex:5];
  [encoder setBytes:&stride length:sizeof(stride) atIndex:6];
  [encoder setBytes:&apply_center length:sizeof(apply_center) atIndex:7];
  [encoder setBytes:&apply_scale length:sizeof(apply_scale) atIndex:8];
  [encoder setThreadgroupMemoryLength:2u * threads * sizeof(float)
                                 atIndex:0];
  [encoder dispatchThreadgroups:MTLSizeMake(p, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  [encoder endEncoding];
  wait_for_command(command, "Metal rSVD PCA preprocessing");
  const std::uint32_t invalid =
    *static_cast<const std::uint32_t*>([invalid_buffer contents]);
  if (invalid != 0u) {
    [invalid_buffer release];
    [scale_buffer release];
    [center_buffer release];
    Rcpp::stop("data must contain only finite values.");
  }
  const float* center_values =
    static_cast<const float*>([center_buffer contents]);
  const float* scale_values =
    static_cast<const float*>([scale_buffer contents]);
  for (int column = 0; column < p; ++column) {
    centers[column] = center_values[column];
    scales[column] = scale_values[column];
  }
  [invalid_buffer release];
  [scale_buffer release];
  [center_buffer release];
}

List run_rsvd_pca_metal(SEXP data_sexp,
                        int n_components,
                        bool center,
                        bool scale,
                        int seed,
                        int oversample,
                        int power_iterations) {
  using Clock = std::chrono::steady_clock;
  const auto started = Clock::now();
  const std::pair<int, int> dims = metal_matrix_dims(data_sexp, "data");
  const int n = dims.first;
  const int p = dims.second;
  const int max_rank = std::min(n - 1, p);
  n_components = std::min(n_components, max_rank);
  if (n < 2 || p < 1 || n_components < 1) {
    Rcpp::stop(
      "Metal rSVD PCA requires at least two rows and one usable component."
    );
  }
  oversample = std::max(0, oversample);
  const int block_rank = max_rank <= 64 ? max_rank : std::min(
    max_rank, n_components + oversample
  );
  if (block_rank == max_rank) power_iterations = 0;
  power_iterations = std::max(0, power_iterations);

  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();
    const NSUInteger data_stride = mps_float_stride(static_cast<NSUInteger>(n));
    const NSUInteger basis_stride = mps_float_stride(static_cast<NSUInteger>(block_rank));
    const NSUInteger score_stride = mps_float_stride(static_cast<NSUInteger>(n_components));
    const NSUInteger gram_stride = mps_float_stride(static_cast<NSUInteger>(block_rank));
    const std::uint64_t max_mps_elements =
      static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
    if (static_cast<std::uint64_t>(p) * data_stride > max_mps_elements ||
        static_cast<std::uint64_t>(n) * basis_stride > max_mps_elements ||
        static_cast<std::uint64_t>(n) * score_stride > max_mps_elements ||
        static_cast<std::uint64_t>(p) * basis_stride > max_mps_elements ||
        static_cast<std::uint64_t>(block_rank) * gram_stride >
          max_mps_elements) {
      Rcpp::stop("Metal PCA matrix exceeds the safe MPS size limit.");
    }

    id<MTLBuffer> data_buffer = [state.device
      newBufferWithLength:static_cast<std::size_t>(p) * data_stride * sizeof(float)
                 options:MTLResourceStorageModeShared];
    if (data_buffer == nil) Rcpp::stop("Failed to allocate the Metal PCA input buffer.");
    float* data_values = static_cast<float*>([data_buffer contents]);
    std::memset(data_values, 0, static_cast<std::size_t>(p) * data_stride * sizeof(float));

    const bool float_input = metal_is_float32_s4(data_sexp);
    NumericVector centers(p);
    NumericVector scales(p, 1.0);
    if (float_input) {
      Rcpp::S4 object(data_sexp);
      IntegerVector payload(object.slot("Data"));
      const int* float_bits = INTEGER(payload);
      for (int column = 0; column < p; ++column) {
        std::memcpy(
          data_values + static_cast<std::size_t>(column) * data_stride,
          float_bits + static_cast<std::size_t>(column) * n,
          static_cast<std::size_t>(n) * sizeof(float)
        );
      }
    } else {
      NumericMatrix numeric(data_sexp);
      const double* double_values = REAL(numeric);
      for (int column = 0; column < p; ++column) {
        const std::size_t input_offset = static_cast<std::size_t>(column) * n;
        float* destination =
          data_values + static_cast<std::size_t>(column) * data_stride;
        for (int row = 0; row < n; ++row) {
          destination[row] = static_cast<float>(
            double_values[input_offset + row]
          );
        }
      }
    }
    preprocess_pca_input_metal(
      state, data_buffer, n, p, data_stride, center, scale,
      centers, scales
    );
    const auto converted = Clock::now();

    id<MTLBuffer> basis_buffer = [state.device
      newBufferWithLength:static_cast<std::size_t>(p) * basis_stride * sizeof(float)
                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> next_basis_buffer = [state.device
      newBufferWithLength:static_cast<std::size_t>(p) * basis_stride * sizeof(float)
                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> projected_buffer = [state.device
      newBufferWithLength:static_cast<std::size_t>(n) * basis_stride * sizeof(float)
                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> gram_buffer = [state.device
      newBufferWithLength:static_cast<std::size_t>(block_rank) * gram_stride * sizeof(float)
                 options:MTLResourceStorageModeShared];
    if (basis_buffer == nil || next_basis_buffer == nil || projected_buffer == nil || gram_buffer == nil) {
      Rcpp::stop("Failed to allocate Metal rSVD work buffers.");
    }
    std::memset([basis_buffer contents], 0, static_cast<std::size_t>(p) * basis_stride * sizeof(float));
    std::memset([next_basis_buffer contents], 0, static_cast<std::size_t>(p) * basis_stride * sizeof(float));
    std::memset([projected_buffer contents], 0, static_cast<std::size_t>(n) * basis_stride * sizeof(float));
    std::memset([gram_buffer contents], 0, static_cast<std::size_t>(block_rank) * gram_stride * sizeof(float));

    float* basis_values = static_cast<float*>([basis_buffer contents]);
    std::mt19937 random(static_cast<std::uint32_t>(seed));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (int row = 0; row < p; ++row) {
      for (int column = 0; column < block_rank; ++column) {
        basis_values[static_cast<std::size_t>(row) * basis_stride + column] = normal(random);
      }
    }
    orthonormalize_float_columns(basis_values, p, block_rank, static_cast<int>(basis_stride));

    MPSMatrix* data_matrix = make_mps_float_matrix(
      data_buffer, static_cast<NSUInteger>(p), static_cast<NSUInteger>(n), data_stride
    );
    MPSMatrix* basis_matrix = make_mps_float_matrix(
      basis_buffer, static_cast<NSUInteger>(p), static_cast<NSUInteger>(block_rank), basis_stride
    );
    MPSMatrix* next_basis_matrix = make_mps_float_matrix(
      next_basis_buffer, static_cast<NSUInteger>(p), static_cast<NSUInteger>(block_rank), basis_stride
    );
    MPSMatrix* projected_matrix = make_mps_float_matrix(
      projected_buffer, static_cast<NSUInteger>(n), static_cast<NSUInteger>(block_rank), basis_stride
    );
    MPSMatrix* gram_matrix = make_mps_float_matrix(
      gram_buffer, static_cast<NSUInteger>(block_rank), static_cast<NSUInteger>(block_rank), gram_stride
    );

    MPSMatrixMultiplication* project = [[MPSMatrixMultiplication alloc]
      initWithDevice:state.device
      transposeLeft:YES
      transposeRight:NO
      resultRows:static_cast<NSUInteger>(n)
      resultColumns:static_cast<NSUInteger>(block_rank)
      interiorColumns:static_cast<NSUInteger>(p)
      alpha:1.0
      beta:0.0];
    MPSMatrixMultiplication* back_project = [[MPSMatrixMultiplication alloc]
      initWithDevice:state.device
      transposeLeft:NO
      transposeRight:NO
      resultRows:static_cast<NSUInteger>(p)
      resultColumns:static_cast<NSUInteger>(block_rank)
      interiorColumns:static_cast<NSUInteger>(n)
      alpha:1.0
      beta:0.0];
    MPSMatrixMultiplication* gram_product = [[MPSMatrixMultiplication alloc]
      initWithDevice:state.device
      transposeLeft:YES
      transposeRight:NO
      resultRows:static_cast<NSUInteger>(block_rank)
      resultColumns:static_cast<NSUInteger>(block_rank)
      interiorColumns:static_cast<NSUInteger>(n)
      alpha:1.0
      beta:0.0];

    for (int iteration = 0; iteration < power_iterations; ++iteration) {
      id<MTLCommandBuffer> command = [state.queue commandBuffer];
      [project encodeToCommandBuffer:command
                          leftMatrix:data_matrix
                         rightMatrix:basis_matrix
                        resultMatrix:projected_matrix];
      [back_project encodeToCommandBuffer:command
                               leftMatrix:data_matrix
                              rightMatrix:projected_matrix
                             resultMatrix:next_basis_matrix];
      wait_for_command(command, "Metal rSVD subspace iteration");
      float* next_values = static_cast<float*>([next_basis_buffer contents]);
      orthonormalize_float_columns(next_values, p, block_rank, static_cast<int>(basis_stride));
      std::swap(basis_buffer, next_basis_buffer);
      std::swap(basis_matrix, next_basis_matrix);
    }

    id<MTLCommandBuffer> gram_command = [state.queue commandBuffer];
    [project encodeToCommandBuffer:gram_command
                        leftMatrix:data_matrix
                       rightMatrix:basis_matrix
                      resultMatrix:projected_matrix];
    [gram_product encodeToCommandBuffer:gram_command
                             leftMatrix:projected_matrix
                            rightMatrix:projected_matrix
                           resultMatrix:gram_matrix];
    wait_for_command(gram_command, "Metal rSVD Rayleigh projection");
    const auto subspace_done = Clock::now();

    const float* gram_values = static_cast<const float*>([gram_buffer contents]);
    std::vector<float> gram(static_cast<std::size_t>(block_rank) * block_rank);
    for (int row = 0; row < block_rank; ++row) {
      for (int column = 0; column < block_rank; ++column) {
        const float left = gram_values[static_cast<std::size_t>(row) * gram_stride + column];
        const float right = gram_values[static_cast<std::size_t>(column) * gram_stride + row];
        gram[static_cast<std::size_t>(row) * block_rank + column] = 0.5f * (left + right);
      }
    }
    std::vector<float> eigenvalues;
    std::vector<float> eigenvectors;
    symmetric_jacobi_float(gram, block_rank, eigenvalues, eigenvectors);

    const NSUInteger loading_stride = mps_float_stride(static_cast<NSUInteger>(n_components));
    id<MTLBuffer> loading_buffer = [state.device
      newBufferWithLength:static_cast<std::size_t>(p) * loading_stride * sizeof(float)
                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> score_buffer = [state.device
      newBufferWithLength:static_cast<std::size_t>(n) * score_stride * sizeof(float)
                 options:MTLResourceStorageModeShared];
    if (loading_buffer == nil || score_buffer == nil) {
      Rcpp::stop("Failed to allocate final Metal PCA buffers.");
    }
    std::uint64_t metal_allocated_bytes_observed =
      static_cast<std::uint64_t>(state.device.currentAllocatedSize);
    std::memset([loading_buffer contents], 0, static_cast<std::size_t>(p) * loading_stride * sizeof(float));
    std::memset([score_buffer contents], 0, static_cast<std::size_t>(n) * score_stride * sizeof(float));
    const float* final_basis = static_cast<const float*>([basis_buffer contents]);
    float* loading_values = static_cast<float*>([loading_buffer contents]);
    for (int component = 0; component < n_components; ++component) {
      for (int row = 0; row < p; ++row) {
        float value = 0.0f;
        for (int column = 0; column < block_rank; ++column) {
          value += final_basis[static_cast<std::size_t>(row) * basis_stride + column] *
                   eigenvectors[static_cast<std::size_t>(column) * block_rank + component];
        }
        loading_values[static_cast<std::size_t>(row) * loading_stride + component] = value;
      }
      int pivot = 0;
      float largest = 0.0f;
      for (int row = 0; row < p; ++row) {
        const float magnitude = std::abs(
          loading_values[static_cast<std::size_t>(row) * loading_stride + component]
        );
        if (magnitude > largest) { largest = magnitude; pivot = row; }
      }
      if (loading_values[static_cast<std::size_t>(pivot) * loading_stride + component] < 0.0f) {
        for (int row = 0; row < p; ++row) {
          loading_values[static_cast<std::size_t>(row) * loading_stride + component] *= -1.0f;
        }
      }
    }
    MPSMatrix* loading_matrix = make_mps_float_matrix(
      loading_buffer, static_cast<NSUInteger>(p), static_cast<NSUInteger>(n_components), loading_stride
    );
    MPSMatrix* score_matrix = make_mps_float_matrix(
      score_buffer, static_cast<NSUInteger>(n), static_cast<NSUInteger>(n_components), score_stride
    );
    MPSMatrixMultiplication* final_projection = [[MPSMatrixMultiplication alloc]
      initWithDevice:state.device
      transposeLeft:YES
      transposeRight:NO
      resultRows:static_cast<NSUInteger>(n)
      resultColumns:static_cast<NSUInteger>(n_components)
      interiorColumns:static_cast<NSUInteger>(p)
      alpha:1.0
      beta:0.0];
    id<MTLCommandBuffer> score_command = [state.queue commandBuffer];
    [final_projection encodeToCommandBuffer:score_command
                                  leftMatrix:data_matrix
                                 rightMatrix:loading_matrix
                                resultMatrix:score_matrix];
    wait_for_command(score_command, "Metal rSVD score projection");
    metal_allocated_bytes_observed = std::max<std::uint64_t>(
      metal_allocated_bytes_observed,
      static_cast<std::uint64_t>(state.device.currentAllocatedSize));
    const auto scores_done = Clock::now();

    NumericVector singular_values(n_components);
    const float* score_values = static_cast<const float*>([score_buffer contents]);
    for (int component = 0; component < n_components; ++component) {
      singular_values[component] = std::sqrt(std::max(0.0f, eigenvalues[component]));
    }
    Rcpp::RObject scores;
    Rcpp::RObject loadings;
    if (float_input) {
      scores = metal_make_float32_matrix(
        score_values,
        n,
        n_components,
        static_cast<std::size_t>(score_stride)
      );
      loadings = metal_make_float32_matrix(
        loading_values,
        p,
        n_components,
        static_cast<std::size_t>(loading_stride)
      );
    } else {
      NumericMatrix numeric_scores(n, n_components);
      NumericMatrix numeric_loadings(p, n_components);
      for (int component = 0; component < n_components; ++component) {
        for (int row = 0; row < n; ++row) {
          numeric_scores(row, component) =
            score_values[static_cast<std::size_t>(row) * score_stride + component];
        }
        for (int row = 0; row < p; ++row) {
          numeric_loadings(row, component) =
            loading_values[static_cast<std::size_t>(row) * loading_stride + component];
        }
      }
      scores = numeric_scores;
      loadings = numeric_loadings;
    }
    const auto returned = Clock::now();

    [final_projection release];
    [score_matrix release];
    [loading_matrix release];
    [gram_product release];
    [back_project release];
    [project release];
    [gram_matrix release];
    [projected_matrix release];
    [next_basis_matrix release];
    [basis_matrix release];
    [data_matrix release];
    [score_buffer release];
    [loading_buffer release];
    [gram_buffer release];
    [projected_buffer release];
    [next_basis_buffer release];
    [basis_buffer release];
    [data_buffer release];

    return List::create(
      Rcpp::Named("scores") = scores,
      Rcpp::Named("loadings") = loadings,
      Rcpp::Named("singular_values") = singular_values,
      Rcpp::Named("center") = centers,
      Rcpp::Named("scale") = scales,
      Rcpp::Named("backend") = "metal_mps_rsvd",
      Rcpp::Named("method") = "rsvd",
      Rcpp::Named("precision") = "float32",
      Rcpp::Named("metal_allocated_bytes_observed") =
        static_cast<double>(metal_allocated_bytes_observed),
      Rcpp::Named("oversample") = block_rank - n_components,
      Rcpp::Named("power") = power_iterations,
      Rcpp::Named("seed") = seed,
      Rcpp::Named("timing") = NumericVector::create(
        Rcpp::Named("convert_center_upload") = std::chrono::duration<double>(converted - started).count(),
        Rcpp::Named("subspace") = std::chrono::duration<double>(subspace_done - converted).count(),
        Rcpp::Named("scores") = std::chrono::duration<double>(scores_done - subspace_done).count(),
        Rcpp::Named("return") = std::chrono::duration<double>(returned - scores_done).count(),
        Rcpp::Named("total") = std::chrono::duration<double>(returned - started).count()
      )
    );
  }
}

NumericMatrix run_rsvd_multiply_metal(NumericMatrix left,
                                      NumericMatrix right,
                                      bool transpose_left) {
  if (left.nrow() < 1 || left.ncol() < 1 || right.nrow() < 1 || right.ncol() < 1) {
    Rcpp::stop("Metal RSVD matrix multiply requires non-empty matrices.");
  }
  if (transpose_left) {
    if (left.nrow() != right.nrow()) {
      Rcpp::stop("Metal RSVD cross-product received non-conformable matrices.");
    }
  } else if (left.ncol() != right.nrow()) {
    Rcpp::stop("Metal RSVD matrix multiply received non-conformable matrices.");
  }

  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();
    const int out_rows = transpose_left ? left.ncol() : left.nrow();
    const int out_cols = right.ncol();
    std::vector<float> left_values = numeric_matrix_to_float(left);
    std::vector<float> right_values = numeric_matrix_to_float(right);
    std::vector<float> out_values(static_cast<std::size_t>(out_rows) * out_cols, 0.0f);
    MatrixMultiplyParams params{
      static_cast<std::uint32_t>(left.nrow()),
      static_cast<std::uint32_t>(left.ncol()),
      static_cast<std::uint32_t>(right.ncol()),
      transpose_left ? 1u : 0u
    };

    id<MTLBuffer> left_buffer = [state.device newBufferWithBytes:left_values.data()
                                                          length:left_values.size() * sizeof(float)
                                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> right_buffer = [state.device newBufferWithBytes:right_values.data()
                                                           length:right_values.size() * sizeof(float)
                                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> out_buffer = [state.device newBufferWithBytes:out_values.data()
                                                         length:out_values.size() * sizeof(float)
                                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> params_buffer = [state.device newBufferWithBytes:&params
                                                            length:sizeof(MatrixMultiplyParams)
                                                           options:MTLResourceStorageModeShared];
    if (left_buffer == nil || right_buffer == nil || out_buffer == nil || params_buffer == nil) {
      Rcpp::stop("Failed to allocate Metal RSVD matrix multiply buffers.");
    }

    id<MTLCommandBuffer> command_buffer = [state.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:state.matrix_multiply_pipeline];
    [encoder setBuffer:left_buffer offset:0 atIndex:0];
    [encoder setBuffer:right_buffer offset:0 atIndex:1];
    [encoder setBuffer:out_buffer offset:0 atIndex:2];
    [encoder setBuffer:params_buffer offset:0 atIndex:3];
    const NSUInteger width = std::min<NSUInteger>(16, [state.matrix_multiply_pipeline threadExecutionWidth]);
    const NSUInteger height = std::max<NSUInteger>(
      1,
      std::min<NSUInteger>(16, [state.matrix_multiply_pipeline maxTotalThreadsPerThreadgroup] / width)
    );
    [encoder dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(out_cols), static_cast<NSUInteger>(out_rows), 1)
       threadsPerThreadgroup:MTLSizeMake(width, height, 1)];
    [encoder endEncoding];
    wait_for_command(command_buffer, "RSVD matrix multiply");

    std::memcpy(out_values.data(), [out_buffer contents], out_values.size() * sizeof(float));
    [left_buffer release];
    [right_buffer release];
    [out_buffer release];
    [params_buffer release];
    return float_to_numeric_matrix(out_values, out_rows, out_cols);
  }
}

void validate_projection_inputs(const NumericMatrix& reference_layout,
                                const IntegerMatrix& projection_indices,
                                const NumericMatrix& projection_distances) {
  const int n_reference = reference_layout.nrow();
  const int n_components = reference_layout.ncol();
  const int n_query = projection_indices.nrow();
  const int k = projection_indices.ncol();
  if (n_reference < 1) Rcpp::stop("reference_layout must have at least one row");
  if (n_components < 1) Rcpp::stop("reference_layout must have at least one column");
  if (n_query < 1) Rcpp::stop("projection_indices must have at least one row");
  if (k < 1) Rcpp::stop("projection_indices must have at least one column");
  if (k > kMaxMetalProjectionNeighbors) {
    Rcpp::stop("Metal projection currently supports at most %d neighbors.", kMaxMetalProjectionNeighbors);
  }
  if (projection_distances.nrow() != n_query || projection_distances.ncol() != k) {
    Rcpp::stop("projection_indices and projection_distances must have the same dimensions");
  }
  for (int i = 0; i < n_query; ++i) {
    for (int j = 0; j < k; ++j) {
      const int idx = projection_indices(i, j);
      const double d = projection_distances(i, j);
      if (idx < 1 || idx > n_reference) Rcpp::stop("projection indices out of range");
      if (!std::isfinite(d) || d < 0.0) {
        Rcpp::stop("projection distances must be finite and non-negative");
      }
    }
  }
}

NumericVector structure_score_na() {
  return NumericVector::create(
    Rcpp::Named("knn_preservation") = NA_REAL,
    Rcpp::Named("local_trustworthiness") = NA_REAL,
    Rcpp::Named("local_continuity") = NA_REAL,
    Rcpp::Named("structure_score") = NA_REAL,
    Rcpp::Named("embedding_knn_accuracy") = NA_REAL
  );
}

std::vector<float> run_projection_metal(MetalEmbeddingState& state,
                                        const NumericMatrix& reference_layout,
                                        const IntegerMatrix& projection_indices,
                                        const NumericMatrix& projection_distances,
                                        const bool average_zeros) {
  const int n_reference = reference_layout.nrow();
  const int n_query = projection_indices.nrow();
  const int k = projection_indices.ncol();
  const int n_components = reference_layout.ncol();

  std::vector<float> reference = numeric_matrix_to_float(reference_layout);
  std::vector<float> distances = numeric_matrix_to_float(projection_distances);
  std::vector<float> out(static_cast<std::size_t>(n_query) * n_components, 0.0f);

  id<MTLBuffer> reference_buffer = [state.device newBufferWithBytes:reference.data()
                                                             length:reference.size() * sizeof(float)
                                                            options:MTLResourceStorageModeShared];
  id<MTLBuffer> index_buffer = [state.device newBufferWithBytes:projection_indices.begin()
                                                         length:static_cast<std::size_t>(n_query) * k * sizeof(int)
                                                        options:MTLResourceStorageModeShared];
  id<MTLBuffer> distance_buffer = [state.device newBufferWithBytes:distances.data()
                                                            length:distances.size() * sizeof(float)
                                                           options:MTLResourceStorageModeShared];
  id<MTLBuffer> out_buffer = [state.device newBufferWithLength:out.size() * sizeof(float)
                                                       options:MTLResourceStorageModeShared];
  if (reference_buffer == nil || index_buffer == nil || distance_buffer == nil || out_buffer == nil) {
    Rcpp::stop("Failed to allocate Metal projection buffers.");
  }

  const std::uint32_t n_reference_u = static_cast<std::uint32_t>(n_reference);
  const std::uint32_t n_query_u = static_cast<std::uint32_t>(n_query);
  const std::uint32_t k_u = static_cast<std::uint32_t>(k);
  const std::uint32_t n_components_u = static_cast<std::uint32_t>(n_components);
  const std::uint32_t average_zeros_u = average_zeros ? 1u : 0u;

  id<MTLCommandBuffer> command_buffer = [state.queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
  [encoder setComputePipelineState:state.project_pipeline];
  [encoder setBuffer:reference_buffer offset:0 atIndex:0];
  [encoder setBuffer:index_buffer offset:0 atIndex:1];
  [encoder setBuffer:distance_buffer offset:0 atIndex:2];
  [encoder setBuffer:out_buffer offset:0 atIndex:3];
  [encoder setBytes:&n_reference_u length:sizeof(std::uint32_t) atIndex:4];
  [encoder setBytes:&n_query_u length:sizeof(std::uint32_t) atIndex:5];
  [encoder setBytes:&k_u length:sizeof(std::uint32_t) atIndex:6];
  [encoder setBytes:&n_components_u length:sizeof(std::uint32_t) atIndex:7];
  [encoder setBytes:&average_zeros_u length:sizeof(std::uint32_t) atIndex:8];
  dispatch_rows(encoder, state.project_pipeline, n_query);
  [encoder endEncoding];
  wait_for_command(command_buffer, "projection");

  std::memcpy(out.data(), [out_buffer contents], out.size() * sizeof(float));
  [reference_buffer release];
  [index_buffer release];
  [distance_buffer release];
  [out_buffer release];
  return out;
}

void encode_spectral_normalize(MetalEmbeddingState& state,
                               id<MTLCommandBuffer> command_buffer,
                               id<MTLBuffer> value_buffer,
                               id<MTLBuffer> stats_buffer,
                               const std::uint32_t n_u,
                               const int n_components) {
  id<MTLComputePipelineState> stats_pipeline = n_components == 3 ?
    state.spectral_stats_3d_pipeline : state.spectral_stats_pipeline;
  id<MTLComputePipelineState> normalize_pipeline = n_components == 3 ?
    state.spectral_normalize_3d_pipeline : state.spectral_normalize_pipeline;
  const NSUInteger stats_threads = bounded_threads(stats_pipeline);
  const std::uint32_t stats_threads_u = static_cast<std::uint32_t>(stats_threads);

  id<MTLComputeCommandEncoder> stats_encoder = [command_buffer computeCommandEncoder];
  [stats_encoder setComputePipelineState:stats_pipeline];
  [stats_encoder setBuffer:value_buffer offset:0 atIndex:0];
  [stats_encoder setBuffer:stats_buffer offset:0 atIndex:1];
  [stats_encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:2];
  [stats_encoder setBytes:&stats_threads_u length:sizeof(std::uint32_t) atIndex:3];
  [stats_encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(stats_threads, 1, 1)];
  [stats_encoder endEncoding];

  id<MTLComputeCommandEncoder> normalize_encoder = [command_buffer computeCommandEncoder];
  [normalize_encoder setComputePipelineState:normalize_pipeline];
  [normalize_encoder setBuffer:value_buffer offset:0 atIndex:0];
  [normalize_encoder setBuffer:stats_buffer offset:0 atIndex:1];
  [normalize_encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:2];
  dispatch_rows(normalize_encoder, normalize_pipeline, static_cast<int>(n_u));
  [normalize_encoder endEncoding];
}

std::vector<int> zero_based_reference_indices_metal(const IntegerMatrix& indices,
                                                    const NumericMatrix& distances,
                                                    const int n_reference) {
  const int n_query = indices.nrow();
  const int k = indices.ncol();
  int min_idx = std::numeric_limits<int>::max();
  int max_idx = std::numeric_limits<int>::min();
  for (int j = 0; j < k; ++j) {
    for (int i = 0; i < n_query; ++i) {
      min_idx = std::min(min_idx, indices(i, j));
      max_idx = std::max(max_idx, indices(i, j));
    }
  }
  const int offset = (min_idx >= 1 && max_idx <= n_reference) ? 1 : 0;
  std::vector<int> out(static_cast<std::size_t>(n_query) * k);
  for (int j = 0; j < k; ++j) {
    for (int i = 0; i < n_query; ++i) {
      const int ref = indices(i, j) - offset;
      if (ref < 0 || ref >= n_reference) {
        Rcpp::stop("KNN indices are out of range for `reference_layout`.");
      }
      const double d = distances(i, j);
      if (!std::isfinite(d) || d < 0.0) {
        Rcpp::stop("KNN distances must be finite and non-negative.");
      }
      out[static_cast<std::size_t>(j) * n_query + i] = ref;
    }
  }
  return out;
}

std::vector<float> tsne_transform_probabilities_metal(const NumericMatrix& distances,
                                                      const double perplexity) {
  const int n_query = distances.nrow();
  const int k = distances.ncol();
  std::vector<float> out(static_cast<std::size_t>(n_query) * k, 0.0f);
  std::vector<double> row(static_cast<std::size_t>(k), 0.0);
  const double target_entropy = std::log(perplexity);
  const double tol = 1e-5;

  for (int i = 0; i < n_query; ++i) {
    bool found = false;
    double beta = 1.0;
    double min_beta = -std::numeric_limits<double>::max();
    double max_beta = std::numeric_limits<double>::max();
    double sum_p = std::numeric_limits<double>::min();

    for (int iter = 0; !found && iter < 200; ++iter) {
      sum_p = std::numeric_limits<double>::min();
      for (int j = 0; j < k; ++j) {
        const double d = distances(i, j);
        const double p = std::exp(-beta * d * d);
        row[static_cast<std::size_t>(j)] = p;
        sum_p += p;
      }
      double entropy = 0.0;
      for (int j = 0; j < k; ++j) {
        const double d = distances(i, j);
        entropy += beta * (d * d * row[static_cast<std::size_t>(j)]);
      }
      entropy = entropy / sum_p + std::log(sum_p);
      const double diff = entropy - target_entropy;
      if (std::abs(diff) < tol) {
        found = true;
      } else if (diff > 0.0) {
        min_beta = beta;
        beta = max_beta == std::numeric_limits<double>::max() ?
          beta * 2.0 :
          (beta + max_beta) / 2.0;
      } else {
        max_beta = beta;
        beta = min_beta == -std::numeric_limits<double>::max() ?
          beta / 2.0 :
          (beta + min_beta) / 2.0;
      }
    }
    for (int j = 0; j < k; ++j) {
      out[static_cast<std::size_t>(j) * n_query + i] =
        static_cast<float>(row[static_cast<std::size_t>(j)] / sum_p);
    }
  }
  return out;
}

std::vector<float> initialize_tsne_transform_metal(const NumericMatrix& reference_layout,
                                                   const std::vector<int>& indices,
                                                   const NumericMatrix& distances,
                                                   const NumericMatrix& y_init,
                                                   const bool init,
                                                   const std::string& initialization,
                                                   const int seed) {
  const int n_reference = reference_layout.nrow();
  const int n_query = distances.nrow();
  const int k = distances.ncol();
  const int n_components = reference_layout.ncol();
  std::vector<float> out(
    static_cast<std::size_t>(n_query) * n_components, 0.0f);
  if (init) {
    if (y_init.nrow() != n_query || y_init.ncol() != n_components) {
      Rcpp::stop("`Y_init` must match the Metal transform dimensions.");
    }
    for (int i = 0; i < n_query; ++i) {
      for (int dim = 0; dim < n_components; ++dim) {
        out[static_cast<std::size_t>(i) * n_components + dim] =
          static_cast<float>(y_init(i, dim));
      }
    }
    return out;
  }

  if (initialization == "random") {
    const unsigned int resolved_seed = seed == NA_INTEGER ?
      5489u :
      static_cast<unsigned int>(seed);
    std::mt19937 rng(resolved_seed);
    std::normal_distribution<float> normal(0.0f, 1.0e-4f);
    for (float& value : out) value = normal(rng);
    return out;
  }

  std::vector<float> values(static_cast<std::size_t>(k), 0.0f);
  for (int i = 0; i < n_query; ++i) {
    for (int dim = 0; dim < n_components; ++dim) {
      if (initialization == "weighted") {
        double numerator = 0.0;
        double denominator = std::numeric_limits<double>::min();
        for (int j = 0; j < k; ++j) {
          const int ref = indices[static_cast<std::size_t>(j) * n_query + i];
          const double d = std::max(0.0, distances(i, j));
          const double w = 1.0 / (d + 1e-6);
          numerator += w * reference_layout(ref, dim);
          denominator += w;
        }
        out[static_cast<std::size_t>(i) * n_components + dim] =
          static_cast<float>(numerator / denominator);
      } else {
        for (int j = 0; j < k; ++j) {
          const int ref = indices[static_cast<std::size_t>(j) * n_query + i];
          if (ref < 0 || ref >= n_reference) Rcpp::stop("KNN indices are out of range.");
          values[static_cast<std::size_t>(j)] = static_cast<float>(reference_layout(ref, dim));
        }
        const int mid = k / 2;
        std::nth_element(values.begin(), values.begin() + mid, values.end());
        float median = values[static_cast<std::size_t>(mid)];
        if ((k & 1) == 0) {
          std::nth_element(values.begin(), values.begin() + mid - 1, values.begin() + mid);
          median = 0.5f * (median + values[static_cast<std::size_t>(mid - 1)]);
        }
        out[static_cast<std::size_t>(i) * n_components + dim] = median;
      }
    }
  }
  return out;
}

} // namespace

NumericMatrix spectral_knn_init_metal_impl(IntegerMatrix indices,
                                          NumericMatrix distances,
                                          int n_components,
                                          int spectral_n_iter,
                                          int seed) {
  if (indices.nrow() != distances.nrow() || indices.ncol() != distances.ncol()) {
    Rcpp::stop("indices and distances must have the same dimensions");
  }
  if (n_components != 2 && n_components != 3) {
    Rcpp::stop("Metal spectral initialization supports two or three components.");
  }
  if (indices.ncol() > kMaxMetalNeighbors) {
    Rcpp::stop("Metal spectral initialization currently supports at most %d neighbors.", kMaxMetalNeighbors);
  }
  if (spectral_n_iter < 1) Rcpp::stop("spectral_n_iter must be positive");

  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();
    const int n = indices.nrow();
    std::vector<std::int32_t> neighbors;
    std::vector<float> weights;
    prepare_umap_graph_adjacency(indices, distances, 0, neighbors, weights);
    const int width = static_cast<int>(neighbors.size() / static_cast<std::size_t>(n));
    if (width < 1) Rcpp::stop("Metal spectral initialization produced an empty graph.");

    std::vector<float> current(
      static_cast<std::size_t>(n) * n_components, 0.0f);
    const std::uint32_t n_u = static_cast<std::uint32_t>(n);
    const std::uint32_t width_u = static_cast<std::uint32_t>(width);
    const std::uint32_t seed_u = static_cast<std::uint32_t>(seed);

    id<MTLBuffer> neighbor_buffer = [state.device newBufferWithBytes:neighbors.data()
                                                              length:neighbors.size() * sizeof(std::int32_t)
                                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> weight_buffer = [state.device newBufferWithBytes:weights.data()
                                                            length:weights.size() * sizeof(float)
                                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> current_buffer = [state.device newBufferWithLength:current.size() * sizeof(float)
                                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> next_buffer = [state.device newBufferWithLength:current.size() * sizeof(float)
                                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> stats_buffer = [state.device newBufferWithLength:
      (n_components == 3 ? 9u : 5u) * sizeof(float)
                                                           options:MTLResourceStorageModeShared];
    if (neighbor_buffer == nil || weight_buffer == nil || current_buffer == nil ||
        next_buffer == nil || stats_buffer == nil) {
      Rcpp::stop("Failed to allocate Metal spectral initialization buffers.");
    }

    id<MTLCommandBuffer> command_buffer = [state.queue commandBuffer];

    id<MTLComputeCommandEncoder> random_encoder = [command_buffer computeCommandEncoder];
    id<MTLComputePipelineState> random_pipeline = n_components == 3 ?
      state.spectral_random_3d_pipeline : state.spectral_random_pipeline;
    id<MTLComputePipelineState> diffuse_pipeline = n_components == 3 ?
      state.spectral_diffuse_3d_pipeline : state.spectral_diffuse_pipeline;
    [random_encoder setComputePipelineState:random_pipeline];
    [random_encoder setBuffer:current_buffer offset:0 atIndex:0];
    [random_encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:1];
    [random_encoder setBytes:&seed_u length:sizeof(std::uint32_t) atIndex:2];
    dispatch_rows(random_encoder, random_pipeline, n);
    [random_encoder endEncoding];
    encode_spectral_normalize(state, command_buffer, current_buffer,
                              stats_buffer, n_u, n_components);

    for (int iter = 0; iter < spectral_n_iter; ++iter) {
      id<MTLComputeCommandEncoder> diffuse_encoder = [command_buffer computeCommandEncoder];
      [diffuse_encoder setComputePipelineState:diffuse_pipeline];
      [diffuse_encoder setBuffer:neighbor_buffer offset:0 atIndex:0];
      [diffuse_encoder setBuffer:weight_buffer offset:0 atIndex:1];
      [diffuse_encoder setBuffer:current_buffer offset:0 atIndex:2];
      [diffuse_encoder setBuffer:next_buffer offset:0 atIndex:3];
      [diffuse_encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:4];
      [diffuse_encoder setBytes:&width_u length:sizeof(std::uint32_t) atIndex:5];
      dispatch_rows(diffuse_encoder, diffuse_pipeline, n);
      [diffuse_encoder endEncoding];
      encode_spectral_normalize(state, command_buffer, next_buffer,
                                stats_buffer, n_u, n_components);
      std::swap(current_buffer, next_buffer);
    }

    wait_for_command(command_buffer, "spectral initialization");
    std::memcpy(current.data(), [current_buffer contents], current.size() * sizeof(float));

    NumericMatrix out(n, n_components);
    for (int i = 0; i < n; ++i) {
      for (int axis = 0; axis < n_components; ++axis) {
        out(i, axis) = static_cast<double>(
          current[static_cast<std::size_t>(i) * n_components + axis]);
      }
    }
    [neighbor_buffer release];
    [weight_buffer release];
    [current_buffer release];
    [next_buffer release];
    [stats_buffer release];
    return out;
  }
}

namespace {

void encode_umap_spectral_normalize(MetalEmbeddingState& state,
    id<MTLCommandBuffer> command, id<MTLComputePipelineState> moments,
    id<MTLComputePipelineState> gram, id<MTLBuffer> values,
    id<MTLBuffer> partial, id<MTLBuffer> stats,
    const std::uint32_t (&spec)[4]) {
  const auto threads = MTLSizeMake(128, 1, 1);
  auto encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:moments];
  [encoder setBuffer:values offset:0 atIndex:0];
  [encoder setBuffer:partial offset:0 atIndex:1];
  [encoder setBytes:spec length:sizeof(spec) atIndex:2];
  [encoder dispatchThreadgroups:MTLSizeMake(spec[2], 1, 1)
    threadsPerThreadgroup:threads];
  [encoder endEncoding];

  encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:gram];
  [encoder setBuffer:partial offset:0 atIndex:0];
  [encoder setBuffer:stats offset:0 atIndex:1];
  [encoder setBytes:spec length:sizeof(spec) atIndex:2];
  [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
    threadsPerThreadgroup:threads];
  [encoder endEncoding];

  encoder = [command computeCommandEncoder];
  const auto normalize = spec[1] == 3u ? state.spectral_normalize_3d_pipeline :
    state.spectral_normalize_pipeline;
  [encoder setComputePipelineState:normalize];
  [encoder setBuffer:values offset:0 atIndex:0];
  [encoder setBuffer:stats offset:0 atIndex:1];
  [encoder setBytes:spec length:sizeof(std::uint32_t) atIndex:2];
  dispatch_rows(encoder, normalize, static_cast<int>(spec[0]));
  [encoder endEncoding];
}

void copy_umap_spectral_csr(SEXP offsets, const IntegerVector& neighbors,
    SEXP weights, std::uint32_t n, id<MTLBuffer> offset_buffer,
    id<MTLBuffer> neighbor_buffer, id<MTLBuffer> weight_buffer) {
  const auto* oi = TYPEOF(offsets) == INTSXP ? INTEGER(offsets) : nullptr;
  const auto* od = TYPEOF(offsets) == REALSXP ? REAL(offsets) : nullptr;
  const bool packed = metal_is_float32_s4(weights);
  SEXP payload = packed ? static_cast<SEXP>(Rcpp::S4(weights).slot("Data")) :
    weights;
  if ((!oi && !od) || XLENGTH(payload) != neighbors.size() ||
      TYPEOF(payload) != (packed ? INTSXP : REALSXP)) {
    Rcpp::stop("Invalid Metal CSR spectral graph payload");
  }
  auto* starts = static_cast<std::uint64_t*>([offset_buffer contents]);
  const double nnz = static_cast<double>(neighbors.size());
  for (std::uint32_t row = 0; row <= n; ++row) {
    const double value = oi ? oi[row] : od[row];
    if (!std::isfinite(value) || value < 0 || value > nnz ||
        std::floor(value) != value ||
        (row != 0 && value < starts[row - 1])) {
      Rcpp::stop("Invalid Metal CSR spectral offset");
    }
    starts[row] = static_cast<std::uint64_t>(value);
  }
  if (starts[0] != 0 || starts[n] != neighbors.size()) {
    Rcpp::stop("Metal CSR spectral offsets do not span the graph");
  }
  const auto* ids = INTEGER(neighbors);
  auto* edges = static_cast<std::uint32_t*>([neighbor_buffer contents]);
  auto* w = static_cast<float*>([weight_buffer contents]);
  const auto* bits = packed ? INTEGER(payload) : nullptr;
  const auto* numeric = packed ? nullptr : REAL(payload);
  if (packed) {
    // Validate packed float32 and zero-based IDs in vectorizable blocks.
    // Unsigned comparisons also reject negative IDs and nonfinite values.
    // Negative zero is a valid zero weight.
    constexpr R_xlen_t tile = 8192;
    const auto size = neighbors.size();
    for (R_xlen_t first = 0; first < size; first += tile) {
      const auto end = std::min(size, first + tile);
      unsigned invalid = 0;
      for (auto i = first; i < end; ++i) {
        const auto word = static_cast<std::uint32_t>(bits[i]);
        invalid |= static_cast<std::uint32_t>(ids[i]) >= n;
        invalid |= (word >= 0x7f800000u) & (word != 0x80000000u);
      }
      if (invalid) Rcpp::stop("Invalid Metal CSR spectral edge");
      const auto bytes = (end - first) * sizeof(float);
      std::memcpy(edges + first, ids + first, bytes);
      std::memcpy(w + first, bits + first, bytes);
    }
    return;
  }
  for (R_xlen_t i = 0; i < neighbors.size(); ++i) {
    const float weight = static_cast<float>(numeric[i]);
    if (ids[i] < 0 || static_cast<std::uint32_t>(ids[i]) >= n ||
        !std::isfinite(weight) || weight < 0) {
      Rcpp::stop("Invalid Metal CSR spectral edge");
    }
    edges[i] = ids[i];
    w[i] = weight;
  }
}

} // namespace

SEXP umap_csr_spectral_metal_impl(SEXP offsets, IntegerVector neighbors,
    SEXP weights, int dims, int iterations, int seed, double memory_limit,
    bool return_float32, double target_sdev) {
  const auto rows = XLENGTH(offsets) - 1;
  if (rows < 2 || rows > std::numeric_limits<int>::max() ||
      neighbors.size() == 0 || (dims != 2 && dims != 3) ||
      iterations < 1 || !std::isfinite(memory_limit) || memory_limit <= 0) {
    Rcpp::stop("Invalid Metal CSR spectral dimensions or budget");
  }
  @autoreleasepool {
    auto& state = metal_embedding_state();
    const auto n = static_cast<std::uint32_t>(rows);
    const auto d = static_cast<std::uint32_t>(dims);
    const auto blocks = (n + 2047u) / 2048u;
    const auto edge_bytes = static_cast<std::uint64_t>(neighbors.size()) * 4;
    const auto offset_bytes = static_cast<std::uint64_t>(n + 1) * 8;
    const auto layout_bytes = static_cast<std::uint64_t>(n) * d * 4;
    const auto partial_bytes = static_cast<std::uint64_t>(blocks) * 36;
    const auto need = 2 * edge_bytes + offset_bytes + 2 * layout_bytes +
      partial_bytes + 36;
    const double available = 0.7 * state.device.recommendedMaxWorkingSetSize -
      state.device.currentAllocatedSize;
    if (need > available || need + 2 * layout_bytes > memory_limit) {
      Rcpp::stop("Metal CSR spectral workspace exceeds the memory budget");
    }
    auto allocate = [&](std::uint64_t bytes) {
      if (bytes > state.device.maxBufferLength) {
        Rcpp::stop("Metal CSR spectral workspace exceeds a buffer limit");
      }
      id<MTLBuffer> buffer = [[state.device newBufferWithLength:bytes
        options:MTLResourceStorageModeShared] autorelease];
      if (buffer == nil) Rcpp::stop("Failed to allocate Metal spectral buffer");
      return buffer;
    };
    auto starts = allocate(offset_bytes), ids = allocate(edge_bytes);
    auto edges = allocate(edge_bytes), partial = allocate(partial_bytes);
    auto current = allocate(layout_bytes), next = allocate(layout_bytes);
    auto stats = allocate(36);
    copy_umap_spectral_csr(offsets, neighbors, weights, n, starts, ids, edges);
    auto diffuse = [make_pipeline(state, "umap_spectral_diffuse_csr") autorelease];
    auto moments = [make_pipeline(state, "umap_spectral_moments") autorelease];
    auto gram = [make_pipeline(state, "umap_spectral_gram") autorelease];
    const auto random = dims == 3 ? state.spectral_random_3d_pipeline :
      state.spectral_random_pipeline;
    const std::uint32_t spec[4] = {n, d, blocks, 0};
    const auto rng = static_cast<std::uint32_t>(seed);
    auto init = [state.queue commandBuffer];
    auto encoder = [init computeCommandEncoder];
    if (encoder == nil) Rcpp::stop("Cannot encode Metal spectral start");
    [encoder setComputePipelineState:random];
    [encoder setBuffer:current offset:0 atIndex:0];
    [encoder setBytes:&n length:sizeof(n) atIndex:1];
    [encoder setBytes:&rng length:sizeof(rng) atIndex:2];
    dispatch_rows(encoder, random, rows);
    [encoder endEncoding];
    encode_umap_spectral_normalize(state, init, moments, gram, current,
      partial, stats, spec);
    wait_for_command(init, "CSR spectral start");
    for (int iter = 0; iter < iterations; ++iter) {
      @autoreleasepool {
        auto command = [state.queue commandBuffer];
        auto step = [command computeCommandEncoder];
        if (step == nil) Rcpp::stop("Cannot encode Metal spectral diffusion");
        [step setComputePipelineState:diffuse];
        [step setBuffer:starts offset:0 atIndex:0];
        [step setBuffer:ids offset:0 atIndex:1];
        [step setBuffer:edges offset:0 atIndex:2];
        [step setBuffer:current offset:0 atIndex:3];
        [step setBuffer:next offset:0 atIndex:4];
        [step setBytes:&d length:sizeof(d) atIndex:5];
        dispatch_rows(step, diffuse, rows);
        [step endEncoding];
        encode_umap_spectral_normalize(state, command, moments, gram, next,
          partial, stats, spec);
        wait_for_command(command, "CSR spectral diffusion");
      }
      std::swap(current, next);
      Rcpp::checkUserInterrupt();
    }
    const auto* result = static_cast<const float*>([current contents]);
    std::array<float, 3> center{}, factor{1.0f, 1.0f, 1.0f};
    if (return_float32 && std::isfinite(target_sdev) && target_sdev > 0) {
      for (int col = 0; col < dims; ++col) {
        double sum = 0.0, sum_squared = 0.0;
        for (std::uint32_t row = 0; row < n; ++row) {
          const double value = result[static_cast<std::uint64_t>(row) * d + col];
          sum += value;
          sum_squared += value * value;
        }
        const double mean = sum / n;
        const double variance = (sum_squared - sum * mean) / (n - 1u);
        center[col] = static_cast<float>(mean);
        factor[col] = static_cast<float>(target_sdev /
          (variance > 0.0 ? std::sqrt(variance) : 1.0));
      }
    }
    auto out = metal_umap_layout(static_cast<int>(rows), dims, return_float32,
      [&](int row, int col) {
        const float value = (result[static_cast<std::uint64_t>(row) * d + col] -
          center[col]) * factor[col];
        if (!std::isfinite(value)) Rcpp::stop("Nonfinite Metal spectral layout");
        return value;
      });
    out.attr("backend") = "metal_csr_diffusion";
    out.attr("metal_spectral_buffer_bytes") = static_cast<double>(
      starts.allocatedSize + ids.allocatedSize + edges.allocatedSize +
      partial.allocatedSize + current.allocatedSize + next.allocatedSize +
      stats.allocatedSize);
    return out;
  }
}

NumericMatrix rsvd_multiply_metal_impl(NumericMatrix left,
                                       NumericMatrix right,
                                       bool transpose_left) {
  return run_rsvd_multiply_metal(left, right, transpose_left);
}

NumericMatrix pca_project_block_metal_impl(SEXP block,
                                           NumericMatrix loadings,
                                           NumericVector centers,
                                           NumericVector scales) {
  bool column_major = false;
  const auto dims = metal_pca_project_block_dims(block, column_major);
  const int rows = dims.first;
  const int columns = dims.second;
  const int components = loadings.ncol();
  const std::uint64_t input_items =
    static_cast<std::uint64_t>(rows) * columns;
  const std::uint64_t output_items =
    static_cast<std::uint64_t>(rows) * components;
  if (rows < 1 || columns < 1 || components < 1 ||
      loadings.nrow() != columns || centers.size() != columns ||
      scales.size() != columns ||
      input_items > std::numeric_limits<std::int32_t>::max() ||
      output_items > std::numeric_limits<std::int32_t>::max()) {
    Rcpp::stop("Metal PCA block projection has invalid dimensions.");
  }
  std::vector<float> center_values(columns);
  std::vector<float> scale_values(columns);
  for (int column = 0; column < columns; ++column) {
    if (!std::isfinite(centers[column]) ||
        !std::isfinite(scales[column]) || scales[column] <= 0) {
      Rcpp::stop("Metal PCA block projection has invalid scaling.");
    }
    center_values[column] = static_cast<float>(centers[column]);
    scale_values[column] = static_cast<float>(scales[column]);
  }
  std::vector<float> loading_values = numeric_matrix_to_float(loadings);
  Rcpp::RawVector payload(block);

  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();
    id<MTLBuffer> input_buffer = [state.device
      newBufferWithBytes:RAW(payload)
                length:input_items * sizeof(float)
               options:MTLResourceStorageModeShared];
    id<MTLBuffer> loading_buffer = [state.device
      newBufferWithBytes:loading_values.data()
                length:loading_values.size() * sizeof(float)
               options:MTLResourceStorageModeShared];
    id<MTLBuffer> center_buffer = [state.device
      newBufferWithBytes:center_values.data()
                length:center_values.size() * sizeof(float)
               options:MTLResourceStorageModeShared];
    id<MTLBuffer> scale_buffer = [state.device
      newBufferWithBytes:scale_values.data()
                length:scale_values.size() * sizeof(float)
               options:MTLResourceStorageModeShared];
    id<MTLBuffer> output_buffer = [state.device
      newBufferWithLength:output_items * sizeof(float)
                 options:MTLResourceStorageModeShared];
    if (input_buffer == nil || loading_buffer == nil ||
        center_buffer == nil || scale_buffer == nil ||
        output_buffer == nil) {
      if (input_buffer != nil) [input_buffer release];
      if (loading_buffer != nil) [loading_buffer release];
      if (center_buffer != nil) [center_buffer release];
      if (scale_buffer != nil) [scale_buffer release];
      if (output_buffer != nil) [output_buffer release];
      Rcpp::stop("Failed to allocate Metal PCA block buffers.");
    }
    const std::uint32_t rows_u = static_cast<std::uint32_t>(rows);
    const std::uint32_t columns_u = static_cast<std::uint32_t>(columns);
    const std::uint32_t components_u =
      static_cast<std::uint32_t>(components);
    id<MTLCommandBuffer> command = [state.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:state.pca_project_block_pipeline];
    [encoder setBuffer:input_buffer offset:0 atIndex:0];
    [encoder setBuffer:loading_buffer offset:0 atIndex:1];
    [encoder setBuffer:center_buffer offset:0 atIndex:2];
    [encoder setBuffer:scale_buffer offset:0 atIndex:3];
    [encoder setBuffer:output_buffer offset:0 atIndex:4];
    [encoder setBytes:&rows_u length:sizeof(rows_u) atIndex:5];
    [encoder setBytes:&columns_u length:sizeof(columns_u) atIndex:6];
    [encoder setBytes:&components_u length:sizeof(components_u) atIndex:7];
    const std::uint32_t layout_u = column_major ? 1u : 0u;
    [encoder setBytes:&layout_u length:sizeof(layout_u) atIndex:8];
    const NSUInteger width = std::min<NSUInteger>(
      256u, state.pca_project_block_pipeline.maxTotalThreadsPerThreadgroup
    );
    [encoder dispatchThreads:MTLSizeMake(rows_u, components_u, 1)
       threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    wait_for_command(command, "Metal PCA block projection");
    NumericMatrix scores(rows, components);
    const float* values = static_cast<const float*>([output_buffer contents]);
    bool finite = true;
    for (std::uint64_t index = 0; index < output_items; ++index) {
      finite = finite && std::isfinite(values[index]);
      scores[index] = static_cast<double>(values[index]);
    }
    scores.attr("metal_allocated_bytes_observed") =
      static_cast<double>(state.device.currentAllocatedSize);
    [output_buffer release];
    [scale_buffer release];
    [center_buffer release];
    [loading_buffer release];
    [input_buffer release];
    if (!finite) Rcpp::stop("Metal PCA block scores are nonfinite.");
    return scores;
  }
}

List pca_crossprod_block_metal_impl(SEXP block, bool center) {
  const auto dims = metal_row_major_float_dims(block, "block");
  const int rows = dims.first;
  const int columns = dims.second;
  Rcpp::RawVector payload(block);
  const Rbyte* bits = RAW(payload);
  NumericVector means(columns);
  std::vector<float> center_values(columns, 0.0f);
  std::vector<double> center_residual(columns, 0.0);
  std::vector<double> sums(columns, 0.0);
  for (int row = 0; row < rows; ++row) {
    for (int column = 0; column < columns; ++column) {
      float value = 0.0f;
      const std::size_t item =
        static_cast<std::size_t>(row) * columns + column;
      std::memcpy(&value, bits + item * sizeof(float), sizeof(float));
      if (!std::isfinite(value)) {
        Rcpp::stop("Metal PCA block covariance has nonfinite input.");
      }
      if (center) sums[column] += value;
    }
  }
  for (int column = 0; column < columns; ++column) {
    if (center) {
      means[column] = sums[column] / rows;
      center_values[column] = static_cast<float>(means[column]);
      center_residual[column] =
        means[column] - static_cast<double>(center_values[column]);
    }
  }

  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();
    const NSUInteger data_stride = mps_float_stride(columns);
    const NSUInteger cross_stride = mps_float_stride(columns);
    const std::uint64_t max_elements =
      static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
    if (static_cast<std::uint64_t>(rows) * data_stride >
          max_elements ||
        static_cast<std::uint64_t>(columns) * cross_stride >
          max_elements) {
      Rcpp::stop("Metal PCA block covariance exceeds the MPS size limit.");
    }
    id<MTLBuffer> data_buffer = [state.device
      newBufferWithLength:static_cast<std::size_t>(rows) *
        data_stride * sizeof(float)
                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> cross_buffer = [state.device
      newBufferWithLength:static_cast<std::size_t>(columns) *
        cross_stride * sizeof(float)
                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> center_buffer = center ? [state.device
      newBufferWithBytes:center_values.data()
                length:center_values.size() * sizeof(float)
               options:MTLResourceStorageModeShared] : nil;
    if (data_buffer == nil || cross_buffer == nil ||
        (center && center_buffer == nil)) {
      if (data_buffer != nil) [data_buffer release];
      if (cross_buffer != nil) [cross_buffer release];
      if (center_buffer != nil) [center_buffer release];
      Rcpp::stop("Failed to allocate Metal PCA covariance buffers.");
    }
    float* values = static_cast<float*>([data_buffer contents]);
    if (data_stride == static_cast<NSUInteger>(columns)) {
      std::memcpy(values, bits,
        static_cast<std::size_t>(rows) * columns * sizeof(float));
    } else {
      for (int row = 0; row < rows; ++row) {
        float* destination = values +
          static_cast<std::size_t>(row) * data_stride;
        std::memcpy(destination,
          bits + static_cast<std::size_t>(row) * columns * sizeof(float),
          static_cast<std::size_t>(columns) * sizeof(float));
        std::fill(destination + columns,
          destination + data_stride, 0.0f);
      }
    }
    if (center) {
      const std::uint32_t rows_u = static_cast<std::uint32_t>(rows);
      const std::uint32_t columns_u =
        static_cast<std::uint32_t>(columns);
      const std::uint32_t stride_u =
        static_cast<std::uint32_t>(data_stride);
      id<MTLCommandBuffer> center_command = [state.queue commandBuffer];
      id<MTLComputeCommandEncoder> encoder =
        [center_command computeCommandEncoder];
      [encoder setComputePipelineState:state.pca_center_block_pipeline];
      [encoder setBuffer:data_buffer offset:0 atIndex:0];
      [encoder setBuffer:center_buffer offset:0 atIndex:1];
      [encoder setBytes:&rows_u length:sizeof(rows_u) atIndex:2];
      [encoder setBytes:&columns_u length:sizeof(columns_u) atIndex:3];
      [encoder setBytes:&stride_u length:sizeof(stride_u) atIndex:4];
      const NSUInteger width = std::min<NSUInteger>(columns,
        state.pca_center_block_pipeline.maxTotalThreadsPerThreadgroup);
      [encoder dispatchThreads:MTLSizeMake(columns_u, rows_u, 1)
         threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
      [encoder endEncoding];
      wait_for_command(center_command, "Metal PCA block centering");
    }
    MPSMatrix* data_matrix = make_mps_float_matrix(
      data_buffer, rows, columns, data_stride);
    MPSMatrix* cross_matrix = make_mps_float_matrix(
      cross_buffer, columns, columns, cross_stride);
    MPSMatrixMultiplication* product = [[MPSMatrixMultiplication alloc]
      initWithDevice:state.device
      transposeLeft:YES
      transposeRight:NO
      resultRows:columns
      resultColumns:columns
      interiorColumns:rows
      alpha:1.0
      beta:0.0];
    if (data_matrix == nil || cross_matrix == nil || product == nil) {
      if (product != nil) [product release];
      if (cross_matrix != nil) [cross_matrix release];
      if (data_matrix != nil) [data_matrix release];
      [center_buffer release];
      [cross_buffer release];
      [data_buffer release];
      Rcpp::stop("Failed to create Metal PCA covariance matrices.");
    }
    id<MTLCommandBuffer> command = [state.queue commandBuffer];
    [product encodeToCommandBuffer:command
                        leftMatrix:data_matrix
                       rightMatrix:data_matrix
                      resultMatrix:cross_matrix];
    wait_for_command(command, "Metal PCA block covariance");
    NumericMatrix cross(columns, columns);
    const float* cross_values =
      static_cast<const float*>([cross_buffer contents]);
    bool finite = true;
    for (int row = 0; row < columns; ++row) {
      for (int column = 0; column < columns; ++column) {
        const float value = cross_values[
          static_cast<std::size_t>(row) * cross_stride + column];
        finite = finite && std::isfinite(value);
        cross(row, column) = static_cast<double>(value) -
          rows * center_residual[row] * center_residual[column];
      }
    }
    const double allocated_bytes =
      static_cast<double>(state.device.currentAllocatedSize);
    [product release];
    [cross_matrix release];
    [data_matrix release];
    [center_buffer release];
    [cross_buffer release];
    [data_buffer release];
    if (!finite) Rcpp::stop("Metal PCA block covariance is nonfinite.");
    return List::create(
      Rcpp::Named("center") = means,
      Rcpp::Named("cross") = cross,
      Rcpp::Named("metal_allocated_bytes_observed") = allocated_bytes
    );
  }
}

List pca_tsvd_metal_impl(SEXP data,
                         int n_components,
                         bool center,
                         bool scale,
                         int seed,
                         int oversample,
                         int power) {
  return run_rsvd_pca_metal(
    data, n_components, center, scale, seed, oversample, power
  );
}

bool embedding_metal_available_impl() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    return device != nil;
  }
}

List standardize_metal_impl(NumericMatrix data) {
  const int n = data.nrow();
  const int p = data.ncol();
  if (n < 2 || p < 1) Rcpp::stop("data must have at least two rows and one column");

  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();
    std::vector<float> values = numeric_matrix_to_float(data);
    std::vector<float> centers(static_cast<std::size_t>(p), 0.0f);
    std::vector<float> scales(static_cast<std::size_t>(p), 1.0f);

    id<MTLBuffer> value_buffer = [state.device newBufferWithBytes:values.data()
                                                           length:values.size() * sizeof(float)
                                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> center_buffer = [state.device newBufferWithBytes:centers.data()
                                                            length:centers.size() * sizeof(float)
                                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> scale_buffer = [state.device newBufferWithBytes:scales.data()
                                                           length:scales.size() * sizeof(float)
                                                          options:MTLResourceStorageModeShared];
    if (value_buffer == nil || center_buffer == nil || scale_buffer == nil) {
      Rcpp::stop("Failed to allocate Metal standardization buffers.");
    }

    const std::uint32_t n_u = static_cast<std::uint32_t>(n);
    const std::uint32_t total_u = static_cast<std::uint32_t>(values.size());
    const NSUInteger stats_threads = bounded_threads(state.standardize_stats_pipeline);
    const std::uint32_t stats_threads_u = static_cast<std::uint32_t>(stats_threads);

    id<MTLCommandBuffer> command_buffer = [state.queue commandBuffer];
    id<MTLComputeCommandEncoder> stats_encoder = [command_buffer computeCommandEncoder];
    [stats_encoder setComputePipelineState:state.standardize_stats_pipeline];
    [stats_encoder setBuffer:value_buffer offset:0 atIndex:0];
    [stats_encoder setBuffer:center_buffer offset:0 atIndex:1];
    [stats_encoder setBuffer:scale_buffer offset:0 atIndex:2];
    [stats_encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:3];
    [stats_encoder setBytes:&stats_threads_u length:sizeof(std::uint32_t) atIndex:4];
    [stats_encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(p), 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(stats_threads, 1, 1)];
    [stats_encoder endEncoding];

    id<MTLComputeCommandEncoder> apply_encoder = [command_buffer computeCommandEncoder];
    [apply_encoder setComputePipelineState:state.standardize_apply_pipeline];
    [apply_encoder setBuffer:value_buffer offset:0 atIndex:0];
    [apply_encoder setBuffer:center_buffer offset:0 atIndex:1];
    [apply_encoder setBuffer:scale_buffer offset:0 atIndex:2];
    [apply_encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:3];
    [apply_encoder setBytes:&total_u length:sizeof(std::uint32_t) atIndex:4];
    dispatch_rows(apply_encoder, state.standardize_apply_pipeline, static_cast<int>(values.size()));
    [apply_encoder endEncoding];
    wait_for_command(command_buffer, "standardization");

    std::memcpy(values.data(), [value_buffer contents], values.size() * sizeof(float));
    std::memcpy(centers.data(), [center_buffer contents], centers.size() * sizeof(float));
    std::memcpy(scales.data(), [scale_buffer contents], scales.size() * sizeof(float));
    [value_buffer release];
    [center_buffer release];
    [scale_buffer release];

    NumericVector center_out(p);
    NumericVector scale_out(p);
    for (int j = 0; j < p; ++j) {
      center_out[j] = static_cast<double>(centers[static_cast<std::size_t>(j)]);
      scale_out[j] = static_cast<double>(scales[static_cast<std::size_t>(j)]);
    }
    return List::create(
      Rcpp::Named("data") = float_to_numeric_matrix(values, n, p),
      Rcpp::Named("center") = center_out,
      Rcpp::Named("scale") = scale_out
    );
  }
}

List transform_tsne_metal_impl(NumericMatrix reference_layout,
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
                               int seed) {
  const int n_reference = reference_layout.nrow();
  const int n_query = indices.nrow();
  const int k = indices.ncol();
  const int n_components = reference_layout.ncol();
  if (n_reference < 1 ||
      (n_components != 2 && n_components != 3)) {
    Rcpp::stop("Metal t-SNE transform requires a non-empty 2D or 3D reference layout.");
  }
  if (n_query < 1 || k < 1) {
    Rcpp::stop("KNN input must have at least one query row and one neighbor column.");
  }
  if (k > kMaxMetalTsneTransformNeighbors) {
    Rcpp::stop("Metal t-SNE transform currently supports at most %d neighbors.", kMaxMetalTsneTransformNeighbors);
  }
  if (distances.nrow() != n_query || distances.ncol() != k) {
    Rcpp::stop("KNN `indices` and `distances` must have the same dimensions.");
  }
  if (perplexity <= 0.0 || !std::isfinite(perplexity)) {
    Rcpp::stop("`perplexity` must be positive.");
  }
  if (n_iter < 0 || early_exaggeration_iter < 0 || n_iter + early_exaggeration_iter < 1) {
    Rcpp::stop("Metal t-SNE transform iteration counts must sum to at least one.");
  }
  if (learning_rate <= 0.0 || !std::isfinite(learning_rate)) {
    Rcpp::stop("`learning_rate` must be positive.");
  }
  if (early_exaggeration <= 0.0 || exaggeration <= 0.0 ||
      !std::isfinite(early_exaggeration) || !std::isfinite(exaggeration)) {
    Rcpp::stop("exaggeration values must be positive.");
  }
  if (initial_momentum < 0.0 || final_momentum < 0.0 ||
      !std::isfinite(initial_momentum) || !std::isfinite(final_momentum)) {
    Rcpp::stop("momentum values must be non-negative.");
  }
  if (initialization != "median" && initialization != "weighted" && initialization != "random") {
    Rcpp::stop("`initialization` must be 'median', 'weighted', or 'random'.");
  }
  if (exact_repulsion_threshold < 1) exact_repulsion_threshold = 1;
  if (n_negatives < 1) n_negatives = 1;
  n_negatives = std::min(n_negatives, n_reference);

  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();
    std::vector<int> ref_indices = zero_based_reference_indices_metal(
      indices,
      distances,
      n_reference
    );
    std::vector<float> probabilities = tsne_transform_probabilities_metal(
      distances,
      perplexity
    );
    std::vector<float> reference = numeric_matrix_to_float(reference_layout);
    std::vector<float> current = initialize_tsne_transform_metal(
      reference_layout,
      ref_indices,
      distances,
      y_init,
      init,
      initialization,
      seed
    );
    std::vector<float> gains(current.size(), 1.0f);
    std::vector<float> updates(current.size(), 0.0f);

    id<MTLBuffer> reference_buffer = [state.device newBufferWithBytes:reference.data()
                                                               length:reference.size() * sizeof(float)
                                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> index_buffer = [state.device newBufferWithBytes:ref_indices.data()
                                                           length:ref_indices.size() * sizeof(int)
                                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> probability_buffer = [state.device newBufferWithBytes:probabilities.data()
                                                                 length:probabilities.size() * sizeof(float)
                                                                options:MTLResourceStorageModeShared];
    id<MTLBuffer> current_buffer = [state.device newBufferWithBytes:current.data()
                                                             length:current.size() * sizeof(float)
                                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> gain_buffer = [state.device newBufferWithBytes:gains.data()
                                                          length:gains.size() * sizeof(float)
                                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> update_buffer = [state.device newBufferWithBytes:updates.data()
                                                            length:updates.size() * sizeof(float)
                                                           options:MTLResourceStorageModeShared];
    if (reference_buffer == nil || index_buffer == nil || probability_buffer == nil ||
        current_buffer == nil || gain_buffer == nil || update_buffer == nil) {
      Rcpp::stop("Failed to allocate Metal t-SNE transform buffers.");
    }

    const bool exact_repulsion = n_reference <= exact_repulsion_threshold ||
      n_negatives >= n_reference;
    id<MTLComputePipelineState> transform_pipeline =
      n_components == 3 ? state.tsne_transform_3d_pipeline :
      state.tsne_transform_pipeline;
    const NSUInteger threads_per_group = bounded_threads(
      transform_pipeline);
    const MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_query), 1, 1);
    const MTLSize threadgroup_size = MTLSizeMake(threads_per_group, 1, 1);
    const std::uint32_t epochs_per_command = kMetalEmbeddingEpochsPerCommand;
    const int total_iter = n_iter + early_exaggeration_iter;
    const float grad_clip = (max_grad_norm > 0.0 && std::isfinite(max_grad_norm)) ?
      static_cast<float>(max_grad_norm) :
      std::numeric_limits<float>::max();
    const float step_clip = (max_step_norm > 0.0 && std::isfinite(max_step_norm)) ?
      static_cast<float>(max_step_norm) :
      std::numeric_limits<float>::max();

    for (std::uint32_t epoch0 = 0; epoch0 < static_cast<std::uint32_t>(total_iter); epoch0 += epochs_per_command) {
      id<MTLCommandBuffer> command_buffer = [state.queue commandBuffer];
      const std::uint32_t epoch_end = std::min<std::uint32_t>(
        static_cast<std::uint32_t>(total_iter),
        epoch0 + epochs_per_command
      );
      for (std::uint32_t epoch = epoch0; epoch < epoch_end; ++epoch) {
        const bool in_early = epoch < static_cast<std::uint32_t>(early_exaggeration_iter);
        TsneTransformParams params{
          static_cast<std::uint32_t>(n_reference),
          static_cast<std::uint32_t>(n_query),
          static_cast<std::uint32_t>(k),
          static_cast<std::uint32_t>(n_negatives),
          static_cast<std::uint32_t>(seed == NA_INTEGER ? 5489 : seed),
          exact_repulsion ? 1u : 0u,
          static_cast<float>(learning_rate),
          static_cast<float>(in_early ? early_exaggeration : exaggeration),
          static_cast<float>(in_early ? initial_momentum : final_momentum),
          grad_clip,
          step_clip
        };

        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        [encoder setComputePipelineState:transform_pipeline];
        [encoder setBuffer:reference_buffer offset:0 atIndex:0];
        [encoder setBuffer:index_buffer offset:0 atIndex:1];
        [encoder setBuffer:probability_buffer offset:0 atIndex:2];
        [encoder setBuffer:current_buffer offset:0 atIndex:3];
        [encoder setBuffer:gain_buffer offset:0 atIndex:4];
        [encoder setBuffer:update_buffer offset:0 atIndex:5];
        [encoder setBytes:&params length:sizeof(TsneTransformParams) atIndex:6];
        [encoder setBytes:&epoch length:sizeof(std::uint32_t) atIndex:7];
        [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];
        [encoder endEncoding];
      }
      [command_buffer commit];
      [command_buffer waitUntilCompleted];
      if (command_buffer.status == MTLCommandBufferStatusError) {
        Rcpp::stop("Metal t-SNE transform command failed: %s", ns_error_message(command_buffer.error).c_str());
      }
    }

    std::memcpy(current.data(), [current_buffer contents], current.size() * sizeof(float));
    NumericMatrix layout(n_query, n_components);
    for (int i = 0; i < n_query; ++i) {
      for (int dim = 0; dim < n_components; ++dim) {
        layout(i, dim) = static_cast<double>(
          current[static_cast<std::size_t>(i) * n_components + dim]);
      }
    }

    [reference_buffer release];
    [index_buffer release];
    [probability_buffer release];
    [current_buffer release];
    [gain_buffer release];
    [update_buffer release];

    return List::create(
      Rcpp::Named("Y") = layout,
      Rcpp::Named("optimizer") = "opentsne_style_fixed_reference_transform_metal",
      Rcpp::Named("initialization") = initialization,
      Rcpp::Named("repulsion") = exact_repulsion ? "exact_reference_metal" : "sampled_reference_metal",
      Rcpp::Named("n_negatives") = n_negatives,
      Rcpp::Named("backend") = "metal"
    );
  }
}

#include "tsne_fft_3d_metal.h"

List knn_tsne_opentsne_metal_impl(IntegerMatrix indices,
                                  SEXP distances,
                                  NumericMatrix y_init,
                                  bool init,
                                  int n_components,
                                  double perplexity,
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
                                  int seed,
                                  bool record_costs,
                                  bool auto_config,
                                  double auto_iter_end) {
  const int n = indices.nrow();
  const int k = indices.ncol();
  if (n < 2 || k < 1) Rcpp::stop("KNN input must have at least two rows and one neighbor column.");
  if (n_components != 2 && n_components != 3) {
    Rcpp::stop("Metal t-SNE supports two or three output components.");
  }
  const std::pair<int, int> distance_dims = metal_matrix_dims(distances, "KNN distances");
  if (distance_dims.first != n || distance_dims.second != k) {
    Rcpp::stop("KNN `indices` and `distances` must have the same dimensions.");
  }
  if (perplexity <= 0.0 || !std::isfinite(perplexity) || n - 1 < 3.0 * perplexity) {
    Rcpp::stop("perplexity is too large for the number of samples.");
  }
  if (early_exaggeration_iter < 0 || n_iter < 0 || early_exaggeration_iter + n_iter < 1) {
    Rcpp::stop("Metal openTSNE iteration counts must be non-negative and sum to at least one.");
  }
  if (learning_rate <= 0.0 && !learning_rate_auto) Rcpp::stop("`learning_rate` must be positive or automatic.");
  if (early_exaggeration <= 0.0 || exaggeration <= 0.0) Rcpp::stop("exaggeration values must be positive.");
  if (initial_momentum < 0.0 || final_momentum < 0.0) Rcpp::stop("momentum values must be non-negative.");
  if (min_gain <= 0.0) Rcpp::stop("`min_gain` must be positive.");

  std::string method = negative_gradient_method;
  std::transform(method.begin(), method.end(), method.begin(), [](unsigned char ch) {
    return static_cast<char>(std::tolower(ch));
  });
  if (method != "auto" && method != "fft") {
    Rcpp::stop("Only FFT t-SNE repulsion is supported.");
  }
  if (n_components == 3 && record_costs) {
    Rcpp::stop("Metal 3D t-SNE optimizer tracing is not available.");
  }
  const bool use_private_fft_buffers = !record_costs;

  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();
    std::vector<float> distance_values = metal_copy_float_vector(distances, "KNN distances");
    TsneSparseMetalGraph graph = build_tsne_sparse_graph_metal(indices, distance_values, perplexity);
    std::vector<float>().swap(distance_values);
    std::vector<float> current = initialize_opentsne_metal_layout(
      y_init, init, n, n_components, seed
    );
    if (n_components == 3) {
      return run_metal_tsne_3d(
        state, &graph, current, n, early_exaggeration_iter,
        n_iter, early_exaggeration, exaggeration,
        learning_rate, learning_rate_auto,
        initial_momentum, final_momentum, min_gain,
        max_step_norm, auto_config
      );
    }
    std::vector<float> gains(current.size(), 1.0f);
    std::vector<float> updates(current.size(), 0.0f);
    std::vector<float> row_sums(static_cast<std::size_t>(n), 0.0f);
    float inv_sum_q_initial = 1.0f;

    auto input_buffer = [&](const void* data, const std::size_t length, const char* label) -> id<MTLBuffer> {
      if (use_private_fft_buffers) {
        return metal_private_buffer_from_bytes(state, data, length, label);
      }
      return [state.device newBufferWithBytes:data
                                       length:length
                                      options:MTLResourceStorageModeShared];
    };
    auto work_buffer = [&](const std::size_t length) -> id<MTLBuffer> {
      return [state.device newBufferWithLength:length
                                       options:(use_private_fft_buffers ?
                                                MTLResourceStorageModePrivate :
                                                MTLResourceStorageModeShared)];
    };

    id<MTLBuffer> row_ptr_buffer = input_buffer(
      graph.row_ptr.data(),
      graph.row_ptr.size() * sizeof(std::uint64_t),
      "openTSNE row pointers"
    );
    id<MTLBuffer> col_buffer = input_buffer(
      graph.col.data(),
      graph.col.size() * sizeof(std::int32_t),
      "openTSNE column indices"
    );
    id<MTLBuffer> val_buffer = input_buffer(
      graph.val.data(),
      graph.val.size() * sizeof(float),
      "openTSNE probabilities"
    );
    id<MTLBuffer> current_buffer = input_buffer(
      current.data(),
      current.size() * sizeof(float),
      "openTSNE initial layout"
    );
    id<MTLBuffer> next_buffer = work_buffer(current.size() * sizeof(float));
    id<MTLBuffer> gains_buffer = input_buffer(
      gains.data(),
      gains.size() * sizeof(float),
      "openTSNE gains"
    );
    id<MTLBuffer> updates_buffer = input_buffer(
      updates.data(),
      updates.size() * sizeof(float),
      "openTSNE updates"
    );
    id<MTLBuffer> row_sums_buffer = use_private_fft_buffers ?
      work_buffer(row_sums.size() * sizeof(float)) :
      [state.device newBufferWithBytes:row_sums.data()
                                length:row_sums.size() * sizeof(float)
                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> inv_sum_q_buffer = use_private_fft_buffers ?
      work_buffer(sizeof(float)) :
      [state.device newBufferWithBytes:&inv_sum_q_initial
                                length:sizeof(float)
                               options:MTLResourceStorageModeShared];
    if (row_ptr_buffer == nil || col_buffer == nil || val_buffer == nil ||
        current_buffer == nil || next_buffer == nil ||
        gains_buffer == nil || updates_buffer == nil ||
        row_sums_buffer == nil || inv_sum_q_buffer == nil) {
      Rcpp::stop("Failed to allocate Metal openTSNE buffers.");
    }

    const int total_iter = early_exaggeration_iter + n_iter;
    const std::uint32_t n_u = static_cast<std::uint32_t>(n);
    const std::uint32_t first_row = 0u;
    const std::uint64_t edge_base = 0u;
    const std::uint32_t index_base = 0u;
    const float max_step = (max_step_norm > 0.0 && std::isfinite(max_step_norm)) ?
      static_cast<float>(max_step_norm) :
      std::numeric_limits<float>::max();

    {
      const int requested_early_iter = early_exaggeration_iter;
      const int requested_normal_iter = n_iter;
      const int requested_total_iter = total_iter;
      const bool metal_auto_kld_stop = auto_config && n <= 5000;
      if (!std::isfinite(auto_iter_end) || auto_iter_end <= 0.0) auto_iter_end = 5000.0;
      int target_total_iter = requested_total_iter;
      int actual_early_iter = metal_auto_kld_stop ? 0 : requested_early_iter;
      int actual_normal_iter = metal_auto_kld_stop ? 0 : requested_normal_iter;
      double auto_prev_error = std::numeric_limits<double>::infinity();
      double auto_prev_rc = std::numeric_limits<double>::infinity();
      bool auto_prev_valid = false;
      int auto_ee_switch_buffer = 2;
      std::string auto_stop_reason = metal_auto_kld_stop ?
        "max_iterations_without_kld_plateau" :
        "disabled";
      const int kld_threads = metal_cpu_prep_threads(n);
      const std::uint32_t grid_n = static_cast<std::uint32_t>(metal_tsne_fft_grid_size(n));
      const std::uint32_t fft_n = grid_n << 1u;
      const std::uint32_t log_fft = log2_power_of_two(fft_n);
      const std::uint32_t grid_total = grid_n * grid_n;
      const std::uint32_t fft_total = fft_n * fft_n;
      const std::size_t grid_bytes = static_cast<std::size_t>(grid_total) * sizeof(float);
      const std::size_t real_fft_bytes = static_cast<std::size_t>(fft_total) * sizeof(float);
      const std::size_t complex_bytes = static_cast<std::size_t>(fft_total) * sizeof(float) * 2u;
      std::vector<float> fft_twiddles = make_fft_twiddles(fft_n, log_fft);
      const std::uint32_t stats_block_size = 256u;
      const std::uint32_t stats_block_count =
        (static_cast<std::uint32_t>(n) + stats_block_size - 1u) / stats_block_size;
      bool use_mpsgraph_convolution = false;
      if (!record_costs && !metal_auto_kld_stop) {
        if (@available(macOS 14.0, *)) {
          use_mpsgraph_convolution =
            metal_env_flag("FASTEMBEDR_METAL_OPENTSNE_MPSGRAPH", false);
        }
      }

      id<MTLBuffer> mass_buffer = [state.device newBufferWithLength:grid_bytes
                                                            options:MTLResourceStorageModePrivate];
      id<MTLBuffer> mass_x_buffer = [state.device newBufferWithLength:grid_bytes
                                                              options:MTLResourceStorageModePrivate];
      id<MTLBuffer> mass_y_buffer = [state.device newBufferWithLength:grid_bytes
                                                              options:MTLResourceStorageModePrivate];
      id<MTLBuffer> mass_fft_buffer = [state.device newBufferWithLength:complex_bytes
                                                                 options:MTLResourceStorageModePrivate];
      id<MTLBuffer> mass_x_fft_buffer = [state.device newBufferWithLength:complex_bytes
                                                                   options:MTLResourceStorageModePrivate];
      id<MTLBuffer> mass_y_fft_buffer = [state.device newBufferWithLength:complex_bytes
                                                                   options:MTLResourceStorageModePrivate];
      id<MTLBuffer> kernel_q_buffer = [state.device newBufferWithLength:complex_bytes
                                                                 options:MTLResourceStorageModePrivate];
      id<MTLBuffer> kernel_q2_buffer = [state.device newBufferWithLength:complex_bytes
                                                                  options:MTLResourceStorageModePrivate];
      id<MTLBuffer> q_grid_buffer = [state.device newBufferWithLength:complex_bytes
                                                              options:MTLResourceStorageModePrivate];
      id<MTLBuffer> q2_grid_buffer = [state.device newBufferWithLength:complex_bytes
                                                               options:MTLResourceStorageModePrivate];
      id<MTLBuffer> xq2_grid_buffer = [state.device newBufferWithLength:complex_bytes
                                                                options:MTLResourceStorageModePrivate];
      id<MTLBuffer> yq2_grid_buffer = [state.device newBufferWithLength:complex_bytes
                                                                options:MTLResourceStorageModePrivate];
      id<MTLBuffer> mass_real_buffer = nil;
      id<MTLBuffer> mass_x_real_buffer = nil;
      id<MTLBuffer> mass_y_real_buffer = nil;
      id<MTLBuffer> kernel_q_real_buffer = nil;
      id<MTLBuffer> kernel_q2_real_buffer = nil;
      id<MTLBuffer> q_grid_real_buffer = nil;
      id<MTLBuffer> q2_grid_real_buffer = nil;
      id<MTLBuffer> xq2_grid_real_buffer = nil;
      id<MTLBuffer> yq2_grid_real_buffer = nil;
      if (use_mpsgraph_convolution) {
        mass_real_buffer = [state.device newBufferWithLength:real_fft_bytes
                                                     options:MTLResourceStorageModePrivate];
        mass_x_real_buffer = [state.device newBufferWithLength:real_fft_bytes
                                                       options:MTLResourceStorageModePrivate];
        mass_y_real_buffer = [state.device newBufferWithLength:real_fft_bytes
                                                       options:MTLResourceStorageModePrivate];
        kernel_q_real_buffer = [state.device newBufferWithLength:real_fft_bytes
                                                         options:MTLResourceStorageModePrivate];
        kernel_q2_real_buffer = [state.device newBufferWithLength:real_fft_bytes
                                                          options:MTLResourceStorageModePrivate];
        q_grid_real_buffer = [state.device newBufferWithLength:real_fft_bytes
                                                       options:MTLResourceStorageModePrivate];
        q2_grid_real_buffer = [state.device newBufferWithLength:real_fft_bytes
                                                        options:MTLResourceStorageModePrivate];
        xq2_grid_real_buffer = [state.device newBufferWithLength:real_fft_bytes
                                                         options:MTLResourceStorageModePrivate];
        yq2_grid_real_buffer = [state.device newBufferWithLength:real_fft_bytes
                                                         options:MTLResourceStorageModePrivate];
      }
      id<MTLBuffer> fft_scratch_buffer = [state.device newBufferWithLength:complex_bytes
                                                                   options:MTLResourceStorageModePrivate];
      id<MTLBuffer> fft_twiddle_buffer = [state.device newBufferWithBytes:fft_twiddles.data()
                                                                   length:fft_twiddles.size() * sizeof(float)
                                                                  options:MTLResourceStorageModeShared];
      id<MTLBuffer> layout_stats_buffer = [state.device newBufferWithLength:static_cast<std::size_t>(stats_block_count) * sizeof(OpenTsneLayoutStats)
                                                                     options:MTLResourceStorageModePrivate];
      id<MTLBuffer> fft_grid_params_buffer = [state.device newBufferWithLength:sizeof(OpenTsneFFTGridParams)
                                                                       options:MTLResourceStorageModePrivate];
      id<MTLBuffer> center_buffer = [state.device newBufferWithLength:sizeof(Center2)
                                                              options:MTLResourceStorageModePrivate];
      id<MTLBuffer> repulsive_norm_buffer = nil;
      id<MTLBuffer> attractive_norm_buffer = nil;
      id<MTLBuffer> gradient_norm_buffer = nil;
      id<MTLBuffer> update_norm_buffer = nil;
      id<MTLBuffer> layout_norm_buffer = nil;
      if (record_costs) {
        const std::size_t norm_bytes = static_cast<std::size_t>(n) * sizeof(float);
        repulsive_norm_buffer = [state.device newBufferWithLength:norm_bytes options:MTLResourceStorageModeShared];
        attractive_norm_buffer = [state.device newBufferWithLength:norm_bytes options:MTLResourceStorageModeShared];
        gradient_norm_buffer = [state.device newBufferWithLength:norm_bytes options:MTLResourceStorageModeShared];
        update_norm_buffer = [state.device newBufferWithLength:norm_bytes options:MTLResourceStorageModeShared];
        layout_norm_buffer = [state.device newBufferWithLength:norm_bytes options:MTLResourceStorageModeShared];
      }
      if (mass_buffer == nil || mass_x_buffer == nil || mass_y_buffer == nil ||
          mass_fft_buffer == nil || mass_x_fft_buffer == nil || mass_y_fft_buffer == nil ||
          kernel_q_buffer == nil || kernel_q2_buffer == nil || q_grid_buffer == nil ||
          q2_grid_buffer == nil || xq2_grid_buffer == nil || yq2_grid_buffer == nil ||
          fft_scratch_buffer == nil || fft_twiddle_buffer == nil || layout_stats_buffer == nil ||
          fft_grid_params_buffer == nil || center_buffer == nil ||
          (use_mpsgraph_convolution &&
           (mass_real_buffer == nil || mass_x_real_buffer == nil || mass_y_real_buffer == nil ||
            kernel_q_real_buffer == nil || kernel_q2_real_buffer == nil ||
            q_grid_real_buffer == nil || q2_grid_real_buffer == nil ||
            xq2_grid_real_buffer == nil || yq2_grid_real_buffer == nil)) ||
          (record_costs && (repulsive_norm_buffer == nil || attractive_norm_buffer == nil ||
                            gradient_norm_buffer == nil || update_norm_buffer == nil ||
                            layout_norm_buffer == nil))) {
        Rcpp::stop("Failed to allocate Metal openTSNE FFT-grid buffers.");
      }

      const NSUInteger threads_clear = bounded_threads(state.opentsne_fft_clear_pipeline);
      const NSUInteger threads_scatter = bounded_threads(state.opentsne_fft_scatter_pipeline);
      const NSUInteger threads_epoch = bounded_threads(state.opentsne_fft_epoch_pipeline);
      const NSUInteger threads_center = bounded_threads(state.opentsne_center_pipeline);
      const MTLSize point_grid = MTLSizeMake(static_cast<NSUInteger>(n), 1, 1);
      const MTLSize grid_cells = MTLSizeMake(static_cast<NSUInteger>(grid_total), 1, 1);
      const MTLSize fft_grid = MTLSizeMake(static_cast<NSUInteger>(fft_n),
                                          static_cast<NSUInteger>(fft_n),
                                          1);
      const std::uint32_t sum_block_size = 256u;
      const std::uint32_t sum_block_count =
        (static_cast<std::uint32_t>(n) + sum_block_size - 1u) / sum_block_size;
      const MTLSize sum_blocks = MTLSizeMake(static_cast<NSUInteger>(sum_block_count), 1, 1);
      const MTLSize stats_blocks = MTLSizeMake(static_cast<NSUInteger>(stats_block_count), 1, 1);
      MetalStageTimer stage_timer(metal_stage_timing_enabled() && !record_costs && !metal_auto_kld_stop);
      NumericVector trace_iter(record_costs ? requested_total_iter : 0);
      NumericVector trace_sum_q(record_costs ? requested_total_iter : 0);
      NumericVector trace_repulsive_norm(record_costs ? requested_total_iter : 0);
      NumericVector trace_attractive_norm(record_costs ? requested_total_iter : 0);
      NumericVector trace_gradient_norm(record_costs ? requested_total_iter : 0);
      NumericVector trace_update_norm(record_costs ? requested_total_iter : 0);
      NumericVector trace_embedding_norm(record_costs ? requested_total_iter : 0);
      const int fft_sync_interval = std::max(
        1,
        metal_env_positive_int("FASTEMBEDR_METAL_OPENTSNE_SYNC_INTERVAL", 32)
      );
      const int fft_iterations_per_command = 16;
      std::vector<id<MTLCommandBuffer>> pending_fft_commands;
      id<MTLCommandBuffer> fft_batch_command = nil;
      int fft_batch_iterations = 0;
      auto flush_pending_fft_commands = [&](const char* context) {
        for (id<MTLCommandBuffer> command_buffer : pending_fft_commands) {
          [command_buffer waitUntilCompleted];
          if (command_buffer.status == MTLCommandBufferStatusError) {
            std::string message = ns_error_message(command_buffer.error);
            for (id<MTLCommandBuffer> pending : pending_fft_commands) {
              if (pending != command_buffer) [pending release];
            }
            pending_fft_commands.clear();
            Rcpp::stop("Metal openTSNE FFT-grid command failed during %s: %s",
                       context,
                       message.c_str());
          }
          [command_buffer release];
        }
        pending_fft_commands.clear();
      };

      MPSGraph* mpsgraph = nil;
      MPSGraphTensorDataDictionary* mpsgraph_feeds = nil;
      MPSGraphTensorDataDictionary* mpsgraph_results = nil;
      if (use_mpsgraph_convolution) {
        if (@available(macOS 14.0, *)) {
          mpsgraph = [[MPSGraph alloc] init];
          MPSShape* real_shape = @[ @(static_cast<NSUInteger>(fft_n)),
                                    @(static_cast<NSUInteger>(fft_n)) ];
          MPSGraphTensor* mass_tensor = [mpsgraph placeholderWithShape:real_shape
                                                               dataType:MPSDataTypeFloat32
                                                                   name:@"mass"];
          MPSGraphTensor* mass_x_tensor = [mpsgraph placeholderWithShape:real_shape
                                                                 dataType:MPSDataTypeFloat32
                                                                     name:@"mass_x"];
          MPSGraphTensor* mass_y_tensor = [mpsgraph placeholderWithShape:real_shape
                                                                 dataType:MPSDataTypeFloat32
                                                                     name:@"mass_y"];
          MPSGraphTensor* kernel_q_tensor = [mpsgraph placeholderWithShape:real_shape
                                                                  dataType:MPSDataTypeFloat32
                                                                      name:@"kernel_q"];
          MPSGraphTensor* kernel_q2_tensor = [mpsgraph placeholderWithShape:real_shape
                                                                   dataType:MPSDataTypeFloat32
                                                                       name:@"kernel_q2"];
          MPSGraphFFTDescriptor* forward_desc = [MPSGraphFFTDescriptor descriptor];
          forward_desc.inverse = NO;
          forward_desc.scalingMode = MPSGraphFFTScalingModeNone;
          MPSGraphFFTDescriptor* inverse_desc = [MPSGraphFFTDescriptor descriptor];
          inverse_desc.inverse = YES;
          inverse_desc.scalingMode = MPSGraphFFTScalingModeSize;
          MPSGraphTensor* mass_fft = [mpsgraph realToHermiteanFFTWithTensor:mass_tensor
                                                                       axes:@[@0, @1]
                                                                 descriptor:forward_desc
                                                                       name:@"mass_rfft2"];
          MPSGraphTensor* mass_x_fft = [mpsgraph realToHermiteanFFTWithTensor:mass_x_tensor
                                                                         axes:@[@0, @1]
                                                                   descriptor:forward_desc
                                                                         name:@"mass_x_rfft2"];
          MPSGraphTensor* mass_y_fft = [mpsgraph realToHermiteanFFTWithTensor:mass_y_tensor
                                                                         axes:@[@0, @1]
                                                                   descriptor:forward_desc
                                                                         name:@"mass_y_rfft2"];
          MPSGraphTensor* kernel_q_fft = [mpsgraph realToHermiteanFFTWithTensor:kernel_q_tensor
                                                                           axes:@[@0, @1]
                                                                     descriptor:forward_desc
                                                                           name:@"kernel_q_rfft2"];
          MPSGraphTensor* kernel_q2_fft = [mpsgraph realToHermiteanFFTWithTensor:kernel_q2_tensor
                                                                            axes:@[@0, @1]
                                                                      descriptor:forward_desc
                                                                            name:@"kernel_q2_rfft2"];
          MPSGraphTensor* q_spectrum = [mpsgraph multiplicationWithPrimaryTensor:mass_fft
                                                                 secondaryTensor:kernel_q_fft
                                                                            name:@"q_spectrum"];
          MPSGraphTensor* q2_spectrum = [mpsgraph multiplicationWithPrimaryTensor:mass_fft
                                                                  secondaryTensor:kernel_q2_fft
                                                                             name:@"q2_spectrum"];
          MPSGraphTensor* xq2_spectrum = [mpsgraph multiplicationWithPrimaryTensor:mass_x_fft
                                                                   secondaryTensor:kernel_q2_fft
                                                                              name:@"xq2_spectrum"];
          MPSGraphTensor* yq2_spectrum = [mpsgraph multiplicationWithPrimaryTensor:mass_y_fft
                                                                   secondaryTensor:kernel_q2_fft
                                                                              name:@"yq2_spectrum"];
          MPSGraphTensor* q_grid_tensor = [mpsgraph HermiteanToRealFFTWithTensor:q_spectrum
                                                                            axes:@[@0, @1]
                                                                      descriptor:inverse_desc
                                                                            name:@"q_grid"];
          MPSGraphTensor* q2_grid_tensor = [mpsgraph HermiteanToRealFFTWithTensor:q2_spectrum
                                                                             axes:@[@0, @1]
                                                                       descriptor:inverse_desc
                                                                             name:@"q2_grid"];
          MPSGraphTensor* xq2_grid_tensor = [mpsgraph HermiteanToRealFFTWithTensor:xq2_spectrum
                                                                              axes:@[@0, @1]
                                                                        descriptor:inverse_desc
                                                                              name:@"xq2_grid"];
          MPSGraphTensor* yq2_grid_tensor = [mpsgraph HermiteanToRealFFTWithTensor:yq2_spectrum
                                                                              axes:@[@0, @1]
                                                                        descriptor:inverse_desc
                                                                              name:@"yq2_grid"];

          MPSGraphTensorData* mass_data = [[[MPSGraphTensorData alloc] initWithMTLBuffer:mass_real_buffer
                                                                                   shape:real_shape
                                                                                dataType:MPSDataTypeFloat32] autorelease];
          MPSGraphTensorData* mass_x_data = [[[MPSGraphTensorData alloc] initWithMTLBuffer:mass_x_real_buffer
                                                                                     shape:real_shape
                                                                                  dataType:MPSDataTypeFloat32] autorelease];
          MPSGraphTensorData* mass_y_data = [[[MPSGraphTensorData alloc] initWithMTLBuffer:mass_y_real_buffer
                                                                                     shape:real_shape
                                                                                  dataType:MPSDataTypeFloat32] autorelease];
          MPSGraphTensorData* kernel_q_data = [[[MPSGraphTensorData alloc] initWithMTLBuffer:kernel_q_real_buffer
                                                                                       shape:real_shape
                                                                                    dataType:MPSDataTypeFloat32] autorelease];
          MPSGraphTensorData* kernel_q2_data = [[[MPSGraphTensorData alloc] initWithMTLBuffer:kernel_q2_real_buffer
                                                                                        shape:real_shape
                                                                                     dataType:MPSDataTypeFloat32] autorelease];
          MPSGraphTensorData* q_grid_data = [[[MPSGraphTensorData alloc] initWithMTLBuffer:q_grid_real_buffer
                                                                                     shape:real_shape
                                                                                  dataType:MPSDataTypeFloat32] autorelease];
          MPSGraphTensorData* q2_grid_data = [[[MPSGraphTensorData alloc] initWithMTLBuffer:q2_grid_real_buffer
                                                                                      shape:real_shape
                                                                                   dataType:MPSDataTypeFloat32] autorelease];
          MPSGraphTensorData* xq2_grid_data = [[[MPSGraphTensorData alloc] initWithMTLBuffer:xq2_grid_real_buffer
                                                                                       shape:real_shape
                                                                                    dataType:MPSDataTypeFloat32] autorelease];
          MPSGraphTensorData* yq2_grid_data = [[[MPSGraphTensorData alloc] initWithMTLBuffer:yq2_grid_real_buffer
                                                                                       shape:real_shape
                                                                                    dataType:MPSDataTypeFloat32] autorelease];
          mpsgraph_feeds = [@{
            mass_tensor: mass_data,
            mass_x_tensor: mass_x_data,
            mass_y_tensor: mass_y_data,
            kernel_q_tensor: kernel_q_data,
            kernel_q2_tensor: kernel_q2_data
          } retain];
          mpsgraph_results = [@{
            q_grid_tensor: q_grid_data,
            q2_grid_tensor: q2_grid_data,
            xq2_grid_tensor: xq2_grid_data,
            yq2_grid_tensor: yq2_grid_data
          } retain];
        }
      }

      for (int iter = 0; iter < requested_total_iter; ++iter) {
        if (iter >= target_total_iter) break;
        const bool in_early = iter < early_exaggeration_iter;
        const int phase_iter_index = in_early ? iter : iter - early_exaggeration_iter;
        const double phase_exaggeration = in_early ? early_exaggeration : exaggeration;
        const double phase_lr = learning_rate_auto ?
          static_cast<double>(n) / std::max(phase_exaggeration, std::numeric_limits<double>::min()) :
          learning_rate;
        OpenTsneMetalParams params{
          static_cast<std::uint32_t>(n),
          static_cast<std::uint32_t>(seed == NA_INTEGER ? 5489 : seed),
          static_cast<float>(phase_lr),
          static_cast<float>(phase_exaggeration),
          static_cast<float>(in_early ? initial_momentum : final_momentum),
          static_cast<float>(min_gain),
          max_step,
          1.0f
        };

        if (use_mpsgraph_convolution) {
          id<MTLCommandBuffer> load_command = [state.queue commandBuffer];
          {
            id<MTLComputeCommandEncoder> encoder = [load_command computeCommandEncoder];
            [encoder setComputePipelineState:state.opentsne_fft_layout_stats_blocks_pipeline];
            [encoder setBuffer:current_buffer offset:0 atIndex:0];
            [encoder setBuffer:layout_stats_buffer offset:0 atIndex:1];
            [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:2];
            [encoder setBytes:&stats_block_size length:sizeof(std::uint32_t) atIndex:3];
            [encoder dispatchThreads:stats_blocks
               threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [encoder endEncoding];
          }
          {
            id<MTLComputeCommandEncoder> encoder = [load_command computeCommandEncoder];
            [encoder setComputePipelineState:state.opentsne_fft_finalize_layout_stats_pipeline];
            [encoder setBuffer:layout_stats_buffer offset:0 atIndex:0];
            [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:1];
            [encoder setBuffer:center_buffer offset:0 atIndex:2];
            [encoder setBytes:&stats_block_count length:sizeof(std::uint32_t) atIndex:3];
            [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:4];
            [encoder setBytes:&grid_n length:sizeof(std::uint32_t) atIndex:5];
            [encoder setBytes:&fft_n length:sizeof(std::uint32_t) atIndex:6];
            [encoder dispatchThreads:MTLSizeMake(1, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [encoder endEncoding];
          }
          {
            id<MTLComputeCommandEncoder> encoder = [load_command computeCommandEncoder];
            [encoder setComputePipelineState:state.opentsne_fft_clear_pipeline];
            [encoder setBuffer:mass_buffer offset:0 atIndex:0];
            [encoder setBuffer:mass_x_buffer offset:0 atIndex:1];
            [encoder setBuffer:mass_y_buffer offset:0 atIndex:2];
            [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:3];
            [encoder dispatchThreads:grid_cells
               threadsPerThreadgroup:MTLSizeMake(threads_clear, 1, 1)];
            [encoder endEncoding];
          }
          {
            id<MTLComputeCommandEncoder> encoder = [load_command computeCommandEncoder];
            [encoder setComputePipelineState:state.opentsne_fft_scatter_pipeline];
            [encoder setBuffer:current_buffer offset:0 atIndex:0];
            [encoder setBuffer:mass_buffer offset:0 atIndex:1];
            [encoder setBuffer:mass_x_buffer offset:0 atIndex:2];
            [encoder setBuffer:mass_y_buffer offset:0 atIndex:3];
            [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:4];
            [encoder dispatchThreads:point_grid
               threadsPerThreadgroup:MTLSizeMake(threads_scatter, 1, 1)];
            [encoder endEncoding];
          }
          {
            id<MTLComputeCommandEncoder> encoder = [load_command computeCommandEncoder];
            [encoder setComputePipelineState:state.opentsne_mpsgraph_load_real_pipeline];
            [encoder setBuffer:mass_buffer offset:0 atIndex:0];
            [encoder setBuffer:mass_x_buffer offset:0 atIndex:1];
            [encoder setBuffer:mass_y_buffer offset:0 atIndex:2];
            [encoder setBuffer:mass_real_buffer offset:0 atIndex:3];
            [encoder setBuffer:mass_x_real_buffer offset:0 atIndex:4];
            [encoder setBuffer:mass_y_real_buffer offset:0 atIndex:5];
            [encoder setBuffer:kernel_q_real_buffer offset:0 atIndex:6];
            [encoder setBuffer:kernel_q2_real_buffer offset:0 atIndex:7];
            [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:8];
            [encoder dispatchThreads:fft_grid
               threadsPerThreadgroup:metal_threadgroup_2d(state.opentsne_mpsgraph_load_real_pipeline)];
            [encoder endEncoding];
          }
          [load_command commit];
          [load_command waitUntilCompleted];
          if (load_command.status == MTLCommandBufferStatusError) {
            Rcpp::stop("Metal openTSNE MPSGraph preparation failed: %s",
                       ns_error_message(load_command.error).c_str());
          }
          if (@available(macOS 14.0, *)) {
            [mpsgraph runWithMTLCommandQueue:state.queue
                                       feeds:mpsgraph_feeds
                            targetOperations:nil
                           resultsDictionary:mpsgraph_results];
          }

          id<MTLCommandBuffer> update_command = [state.queue commandBuffer];
          {
            id<MTLComputeCommandEncoder> encoder = [update_command computeCommandEncoder];
            [encoder setComputePipelineState:state.opentsne_fft_pack_real4_pipeline];
            [encoder setBuffer:q_grid_real_buffer offset:0 atIndex:0];
            [encoder setBuffer:q2_grid_real_buffer offset:0 atIndex:1];
            [encoder setBuffer:xq2_grid_real_buffer offset:0 atIndex:2];
            [encoder setBuffer:yq2_grid_real_buffer offset:0 atIndex:3];
            [encoder setBuffer:q_grid_buffer offset:0 atIndex:4];
            [encoder setBuffer:q2_grid_buffer offset:0 atIndex:5];
            [encoder setBuffer:xq2_grid_buffer offset:0 atIndex:6];
            [encoder setBuffer:yq2_grid_buffer offset:0 atIndex:7];
            [encoder setBytes:&fft_total length:sizeof(std::uint32_t) atIndex:8];
            [encoder dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(fft_total), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(bounded_threads(state.opentsne_fft_pack_real4_pipeline), 1, 1)];
            [encoder endEncoding];
          }
          {
            id<MTLComputeCommandEncoder> encoder = [update_command computeCommandEncoder];
            [encoder setComputePipelineState:state.opentsne_fft_sum_q_blocks_pipeline];
            [encoder setBuffer:current_buffer offset:0 atIndex:0];
            [encoder setBuffer:q_grid_buffer offset:0 atIndex:1];
            [encoder setBuffer:row_sums_buffer offset:0 atIndex:2];
            [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:3];
            [encoder setBytes:&sum_block_size length:sizeof(std::uint32_t) atIndex:4];
            [encoder dispatchThreads:sum_blocks
               threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [encoder endEncoding];
          }
          {
            id<MTLComputeCommandEncoder> encoder = [update_command computeCommandEncoder];
            [encoder setComputePipelineState:state.opentsne_fft_finalize_sum_q_pipeline];
            [encoder setBuffer:row_sums_buffer offset:0 atIndex:0];
            [encoder setBuffer:inv_sum_q_buffer offset:0 atIndex:1];
            [encoder setBytes:&sum_block_count length:sizeof(std::uint32_t) atIndex:2];
            [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:3];
            [encoder dispatchThreads:MTLSizeMake(1, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [encoder endEncoding];
          }
          {
            id<MTLComputeCommandEncoder> encoder = [update_command computeCommandEncoder];
            [encoder setComputePipelineState:state.opentsne_fft_epoch_pipeline];
            [encoder setBuffer:row_ptr_buffer offset:0 atIndex:0];
            [encoder setBuffer:col_buffer offset:0 atIndex:1];
            [encoder setBuffer:val_buffer offset:0 atIndex:2];
            [encoder setBuffer:current_buffer offset:0 atIndex:3];
            [encoder setBuffer:next_buffer offset:0 atIndex:4];
            [encoder setBuffer:gains_buffer offset:0 atIndex:5];
            [encoder setBuffer:updates_buffer offset:0 atIndex:6];
            [encoder setBuffer:q2_grid_buffer offset:0 atIndex:7];
            [encoder setBuffer:xq2_grid_buffer offset:0 atIndex:8];
            [encoder setBuffer:yq2_grid_buffer offset:0 atIndex:9];
            [encoder setBytes:&params length:sizeof(OpenTsneMetalParams) atIndex:10];
            [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:11];
            [encoder setBuffer:inv_sum_q_buffer offset:0 atIndex:12];
            [encoder setBytes:&first_row length:sizeof(first_row)
              atIndex:18];
            [encoder setBytes:&edge_base length:sizeof(edge_base)
              atIndex:19];
            [encoder setBytes:&index_base length:sizeof(index_base)
              atIndex:20];
            [encoder dispatchThreads:point_grid
               threadsPerThreadgroup:MTLSizeMake(threads_epoch, 1, 1)];
            [encoder endEncoding];
          }
          {
            id<MTLComputeCommandEncoder> encoder = [update_command computeCommandEncoder];
            [encoder setComputePipelineState:state.opentsne_fft_layout_stats_blocks_pipeline];
            [encoder setBuffer:next_buffer offset:0 atIndex:0];
            [encoder setBuffer:layout_stats_buffer offset:0 atIndex:1];
            [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:2];
            [encoder setBytes:&stats_block_size length:sizeof(std::uint32_t) atIndex:3];
            [encoder dispatchThreads:stats_blocks
               threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [encoder endEncoding];
          }
          {
            id<MTLComputeCommandEncoder> encoder = [update_command computeCommandEncoder];
            [encoder setComputePipelineState:state.opentsne_fft_finalize_layout_stats_pipeline];
            [encoder setBuffer:layout_stats_buffer offset:0 atIndex:0];
            [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:1];
            [encoder setBuffer:center_buffer offset:0 atIndex:2];
            [encoder setBytes:&stats_block_count length:sizeof(std::uint32_t) atIndex:3];
            [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:4];
            [encoder setBytes:&grid_n length:sizeof(std::uint32_t) atIndex:5];
            [encoder setBytes:&fft_n length:sizeof(std::uint32_t) atIndex:6];
            [encoder dispatchThreads:MTLSizeMake(1, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [encoder endEncoding];
          }
          {
            id<MTLComputeCommandEncoder> center_encoder = [update_command computeCommandEncoder];
            [center_encoder setComputePipelineState:state.opentsne_center_pipeline];
            [center_encoder setBuffer:next_buffer offset:0 atIndex:0];
            [center_encoder setBuffer:center_buffer offset:0 atIndex:1];
            [center_encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:2];
            [center_encoder dispatchThreads:point_grid
              threadsPerThreadgroup:MTLSizeMake(threads_center, 1, 1)];
            [center_encoder endEncoding];
          }
          [update_command commit];
          [update_command waitUntilCompleted];
          if (update_command.status == MTLCommandBufferStatusError) {
            Rcpp::stop("Metal openTSNE MPSGraph update failed: %s",
                       ns_error_message(update_command.error).c_str());
          }
          std::swap(current_buffer, next_buffer);
          continue;
        }

        if (stage_timer.enabled()) {
          auto encode_layout_stats = [&](id<MTLCommandBuffer> command_buffer) {
            {
              id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
              [encoder setComputePipelineState:state.opentsne_fft_layout_stats_blocks_pipeline];
              [encoder setBuffer:current_buffer offset:0 atIndex:0];
              [encoder setBuffer:layout_stats_buffer offset:0 atIndex:1];
              [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:2];
              [encoder setBytes:&stats_block_size length:sizeof(std::uint32_t) atIndex:3];
              [encoder dispatchThreads:stats_blocks
                 threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
              [encoder endEncoding];
            }
            {
              id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
              [encoder setComputePipelineState:state.opentsne_fft_finalize_layout_stats_pipeline];
              [encoder setBuffer:layout_stats_buffer offset:0 atIndex:0];
              [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:1];
              [encoder setBuffer:center_buffer offset:0 atIndex:2];
              [encoder setBytes:&stats_block_count length:sizeof(std::uint32_t) atIndex:3];
              [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:4];
              [encoder setBytes:&grid_n length:sizeof(std::uint32_t) atIndex:5];
              [encoder setBytes:&fft_n length:sizeof(std::uint32_t) atIndex:6];
              [encoder dispatchThreads:MTLSizeMake(1, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
              [encoder endEncoding];
            }
          };

          auto encode_clear_scatter_load = [&](id<MTLCommandBuffer> command_buffer) {
            {
              id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
              [encoder setComputePipelineState:state.opentsne_fft_clear_pipeline];
              [encoder setBuffer:mass_buffer offset:0 atIndex:0];
              [encoder setBuffer:mass_x_buffer offset:0 atIndex:1];
              [encoder setBuffer:mass_y_buffer offset:0 atIndex:2];
              [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:3];
              [encoder dispatchThreads:grid_cells
                 threadsPerThreadgroup:MTLSizeMake(threads_clear, 1, 1)];
              [encoder endEncoding];
            }
            {
              id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
              [encoder setComputePipelineState:state.opentsne_fft_scatter_pipeline];
              [encoder setBuffer:current_buffer offset:0 atIndex:0];
              [encoder setBuffer:mass_buffer offset:0 atIndex:1];
              [encoder setBuffer:mass_x_buffer offset:0 atIndex:2];
              [encoder setBuffer:mass_y_buffer offset:0 atIndex:3];
              [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:4];
              [encoder dispatchThreads:point_grid
                 threadsPerThreadgroup:MTLSizeMake(threads_scatter, 1, 1)];
              [encoder endEncoding];
            }
            {
              id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
              [encoder setComputePipelineState:state.opentsne_fft_load_pipeline];
              [encoder setBuffer:mass_buffer offset:0 atIndex:0];
              [encoder setBuffer:mass_x_buffer offset:0 atIndex:1];
              [encoder setBuffer:mass_y_buffer offset:0 atIndex:2];
              [encoder setBuffer:mass_fft_buffer offset:0 atIndex:3];
              [encoder setBuffer:mass_x_fft_buffer offset:0 atIndex:4];
              [encoder setBuffer:mass_y_fft_buffer offset:0 atIndex:5];
              [encoder setBuffer:kernel_q_buffer offset:0 atIndex:6];
              [encoder setBuffer:kernel_q2_buffer offset:0 atIndex:7];
              [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:8];
              [encoder dispatchThreads:fft_grid
                 threadsPerThreadgroup:metal_threadgroup_2d(state.opentsne_fft_load_pipeline)];
              [encoder endEncoding];
            }
          };

          auto encode_fft_forward = [&](id<MTLCommandBuffer> command_buffer) {
            encode_fft_2d_metal(state, command_buffer, mass_fft_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, false);
            encode_fft_2d_metal(state, command_buffer, mass_x_fft_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, false);
            encode_fft_2d_metal(state, command_buffer, mass_y_fft_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, false);
            encode_fft_2d_metal(state, command_buffer, kernel_q_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, false);
            encode_fft_2d_metal(state, command_buffer, kernel_q2_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, false);
          };

          auto encode_fft_convolution = [&](id<MTLCommandBuffer> command_buffer) {
            encode_fft_convolution_metal(state, command_buffer, mass_fft_buffer, kernel_q_buffer,
                                         q_grid_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, fft_total);
            encode_fft_convolution_metal(state, command_buffer, mass_fft_buffer, kernel_q2_buffer,
                                         q2_grid_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, fft_total);
            encode_fft_convolution_metal(state, command_buffer, mass_x_fft_buffer, kernel_q2_buffer,
                                         xq2_grid_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, fft_total);
            encode_fft_convolution_metal(state, command_buffer, mass_y_fft_buffer, kernel_q2_buffer,
                                         yq2_grid_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, fft_total);
          };

          auto encode_sum_q = [&](id<MTLCommandBuffer> command_buffer) {
            {
              id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
              [encoder setComputePipelineState:state.opentsne_fft_sum_q_blocks_pipeline];
              [encoder setBuffer:current_buffer offset:0 atIndex:0];
              [encoder setBuffer:q_grid_buffer offset:0 atIndex:1];
              [encoder setBuffer:row_sums_buffer offset:0 atIndex:2];
              [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:3];
              [encoder setBytes:&sum_block_size length:sizeof(std::uint32_t) atIndex:4];
              [encoder dispatchThreads:sum_blocks
                 threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
              [encoder endEncoding];
            }
            {
              id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
              [encoder setComputePipelineState:state.opentsne_fft_finalize_sum_q_pipeline];
              [encoder setBuffer:row_sums_buffer offset:0 atIndex:0];
              [encoder setBuffer:inv_sum_q_buffer offset:0 atIndex:1];
              [encoder setBytes:&sum_block_count length:sizeof(std::uint32_t) atIndex:2];
              [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:3];
              [encoder dispatchThreads:MTLSizeMake(1, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
              [encoder endEncoding];
            }
          };

          auto encode_epoch_update = [&](id<MTLCommandBuffer> command_buffer) {
            id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
            [encoder setComputePipelineState:state.opentsne_fft_epoch_pipeline];
            [encoder setBuffer:row_ptr_buffer offset:0 atIndex:0];
            [encoder setBuffer:col_buffer offset:0 atIndex:1];
            [encoder setBuffer:val_buffer offset:0 atIndex:2];
            [encoder setBuffer:current_buffer offset:0 atIndex:3];
            [encoder setBuffer:next_buffer offset:0 atIndex:4];
            [encoder setBuffer:gains_buffer offset:0 atIndex:5];
            [encoder setBuffer:updates_buffer offset:0 atIndex:6];
            [encoder setBuffer:q2_grid_buffer offset:0 atIndex:7];
            [encoder setBuffer:xq2_grid_buffer offset:0 atIndex:8];
            [encoder setBuffer:yq2_grid_buffer offset:0 atIndex:9];
            [encoder setBytes:&params length:sizeof(OpenTsneMetalParams) atIndex:10];
            [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:11];
            [encoder setBuffer:inv_sum_q_buffer offset:0 atIndex:12];
            [encoder setBytes:&first_row length:sizeof(first_row)
              atIndex:18];
            [encoder setBytes:&edge_base length:sizeof(edge_base)
              atIndex:19];
            [encoder setBytes:&index_base length:sizeof(index_base)
              atIndex:20];
            [encoder dispatchThreads:point_grid
               threadsPerThreadgroup:MTLSizeMake(threads_epoch, 1, 1)];
            [encoder endEncoding];
          };

          auto encode_center = [&](id<MTLCommandBuffer> command_buffer) {
            {
              id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
              [encoder setComputePipelineState:state.opentsne_fft_layout_stats_blocks_pipeline];
              [encoder setBuffer:next_buffer offset:0 atIndex:0];
              [encoder setBuffer:layout_stats_buffer offset:0 atIndex:1];
              [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:2];
              [encoder setBytes:&stats_block_size length:sizeof(std::uint32_t) atIndex:3];
              [encoder dispatchThreads:stats_blocks
                 threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
              [encoder endEncoding];
            }
            {
              id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
              [encoder setComputePipelineState:state.opentsne_fft_finalize_layout_stats_pipeline];
              [encoder setBuffer:layout_stats_buffer offset:0 atIndex:0];
              [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:1];
              [encoder setBuffer:center_buffer offset:0 atIndex:2];
              [encoder setBytes:&stats_block_count length:sizeof(std::uint32_t) atIndex:3];
              [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:4];
              [encoder setBytes:&grid_n length:sizeof(std::uint32_t) atIndex:5];
              [encoder setBytes:&fft_n length:sizeof(std::uint32_t) atIndex:6];
              [encoder dispatchThreads:MTLSizeMake(1, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
              [encoder endEncoding];
            }
            id<MTLComputeCommandEncoder> center_encoder = [command_buffer computeCommandEncoder];
            [center_encoder setComputePipelineState:state.opentsne_center_pipeline];
            [center_encoder setBuffer:next_buffer offset:0 atIndex:0];
            [center_encoder setBuffer:center_buffer offset:0 atIndex:1];
            [center_encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:2];
            [center_encoder dispatchThreads:point_grid
              threadsPerThreadgroup:MTLSizeMake(threads_center, 1, 1)];
            [center_encoder endEncoding];
          };

          run_timed_metal_stage(state, stage_timer, "layout_stats", encode_layout_stats);
          run_timed_metal_stage(state, stage_timer, "clear_scatter_load", encode_clear_scatter_load);
          run_timed_metal_stage(state, stage_timer, "fft_forward", encode_fft_forward);
          run_timed_metal_stage(state, stage_timer, "fft_convolution", encode_fft_convolution);
          run_timed_metal_stage(state, stage_timer, "sum_q", encode_sum_q);
          run_timed_metal_stage(state, stage_timer, "epoch_update", encode_epoch_update);
          run_timed_metal_stage(state, stage_timer, "center", encode_center);
          std::swap(current_buffer, next_buffer);
          continue;
        }

        if (fft_batch_command == nil) {
          fft_batch_command = [state.queue commandBuffer];
          fft_batch_iterations = 0;
        }
        id<MTLCommandBuffer> fft_command = fft_batch_command;
        {
          id<MTLComputeCommandEncoder> encoder = [fft_command computeCommandEncoder];
          [encoder setComputePipelineState:state.opentsne_fft_layout_stats_blocks_pipeline];
          [encoder setBuffer:current_buffer offset:0 atIndex:0];
          [encoder setBuffer:layout_stats_buffer offset:0 atIndex:1];
          [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:2];
          [encoder setBytes:&stats_block_size length:sizeof(std::uint32_t) atIndex:3];
          [encoder dispatchThreads:stats_blocks
             threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
          [encoder endEncoding];
        }
        {
          id<MTLComputeCommandEncoder> encoder = [fft_command computeCommandEncoder];
          [encoder setComputePipelineState:state.opentsne_fft_finalize_layout_stats_pipeline];
          [encoder setBuffer:layout_stats_buffer offset:0 atIndex:0];
          [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:1];
          [encoder setBuffer:center_buffer offset:0 atIndex:2];
          [encoder setBytes:&stats_block_count length:sizeof(std::uint32_t) atIndex:3];
          [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:4];
          [encoder setBytes:&grid_n length:sizeof(std::uint32_t) atIndex:5];
          [encoder setBytes:&fft_n length:sizeof(std::uint32_t) atIndex:6];
          [encoder dispatchThreads:MTLSizeMake(1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
          [encoder endEncoding];
        }
        {
          id<MTLComputeCommandEncoder> encoder = [fft_command computeCommandEncoder];
          [encoder setComputePipelineState:state.opentsne_fft_clear_pipeline];
          [encoder setBuffer:mass_buffer offset:0 atIndex:0];
          [encoder setBuffer:mass_x_buffer offset:0 atIndex:1];
          [encoder setBuffer:mass_y_buffer offset:0 atIndex:2];
          [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:3];
          [encoder dispatchThreads:grid_cells
             threadsPerThreadgroup:MTLSizeMake(threads_clear, 1, 1)];
          [encoder endEncoding];
        }
        {
          id<MTLComputeCommandEncoder> encoder = [fft_command computeCommandEncoder];
          [encoder setComputePipelineState:state.opentsne_fft_scatter_pipeline];
          [encoder setBuffer:current_buffer offset:0 atIndex:0];
          [encoder setBuffer:mass_buffer offset:0 atIndex:1];
          [encoder setBuffer:mass_x_buffer offset:0 atIndex:2];
          [encoder setBuffer:mass_y_buffer offset:0 atIndex:3];
          [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:4];
          [encoder dispatchThreads:point_grid
             threadsPerThreadgroup:MTLSizeMake(threads_scatter, 1, 1)];
          [encoder endEncoding];
        }
        {
          id<MTLComputeCommandEncoder> encoder = [fft_command computeCommandEncoder];
          [encoder setComputePipelineState:state.opentsne_fft_load_pipeline];
          [encoder setBuffer:mass_buffer offset:0 atIndex:0];
          [encoder setBuffer:mass_x_buffer offset:0 atIndex:1];
          [encoder setBuffer:mass_y_buffer offset:0 atIndex:2];
          [encoder setBuffer:mass_fft_buffer offset:0 atIndex:3];
          [encoder setBuffer:mass_x_fft_buffer offset:0 atIndex:4];
          [encoder setBuffer:mass_y_fft_buffer offset:0 atIndex:5];
          [encoder setBuffer:kernel_q_buffer offset:0 atIndex:6];
          [encoder setBuffer:kernel_q2_buffer offset:0 atIndex:7];
          [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:8];
          [encoder dispatchThreads:fft_grid
             threadsPerThreadgroup:metal_threadgroup_2d(state.opentsne_fft_load_pipeline)];
          [encoder endEncoding];
        }

        encode_fft_2d_metal(state, fft_command, mass_fft_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, false);
        encode_fft_2d_metal(state, fft_command, mass_x_fft_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, false);
        encode_fft_2d_metal(state, fft_command, mass_y_fft_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, false);
        encode_fft_2d_metal(state, fft_command, kernel_q_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, false);
        encode_fft_2d_metal(state, fft_command, kernel_q2_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, false);
        encode_fft_convolution_metal(state, fft_command, mass_fft_buffer, kernel_q_buffer,
                                     q_grid_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, fft_total);
        encode_fft_convolution_metal(state, fft_command, mass_fft_buffer, kernel_q2_buffer,
                                     q2_grid_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, fft_total);
        encode_fft_convolution_metal(state, fft_command, mass_x_fft_buffer, kernel_q2_buffer,
                                     xq2_grid_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, fft_total);
        encode_fft_convolution_metal(state, fft_command, mass_y_fft_buffer, kernel_q2_buffer,
                                     yq2_grid_buffer, fft_scratch_buffer, fft_twiddle_buffer, fft_n, log_fft, fft_total);
        {
          id<MTLComputeCommandEncoder> encoder = [fft_command computeCommandEncoder];
          [encoder setComputePipelineState:state.opentsne_fft_sum_q_blocks_pipeline];
          [encoder setBuffer:current_buffer offset:0 atIndex:0];
          [encoder setBuffer:q_grid_buffer offset:0 atIndex:1];
          [encoder setBuffer:row_sums_buffer offset:0 atIndex:2];
          [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:3];
          [encoder setBytes:&sum_block_size length:sizeof(std::uint32_t) atIndex:4];
          [encoder dispatchThreads:sum_blocks
             threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
          [encoder endEncoding];
        }
        {
          id<MTLComputeCommandEncoder> encoder = [fft_command computeCommandEncoder];
          [encoder setComputePipelineState:state.opentsne_fft_finalize_sum_q_pipeline];
          [encoder setBuffer:row_sums_buffer offset:0 atIndex:0];
          [encoder setBuffer:inv_sum_q_buffer offset:0 atIndex:1];
          [encoder setBytes:&sum_block_count length:sizeof(std::uint32_t) atIndex:2];
          [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:3];
          [encoder dispatchThreads:MTLSizeMake(1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
          [encoder endEncoding];
        }
        {
          id<MTLComputeCommandEncoder> encoder = [fft_command computeCommandEncoder];
          [encoder setComputePipelineState:record_costs ?
             state.opentsne_fft_epoch_debug_pipeline :
             state.opentsne_fft_epoch_pipeline];
          [encoder setBuffer:row_ptr_buffer offset:0 atIndex:0];
          [encoder setBuffer:col_buffer offset:0 atIndex:1];
          [encoder setBuffer:val_buffer offset:0 atIndex:2];
          [encoder setBuffer:current_buffer offset:0 atIndex:3];
          [encoder setBuffer:next_buffer offset:0 atIndex:4];
          [encoder setBuffer:gains_buffer offset:0 atIndex:5];
          [encoder setBuffer:updates_buffer offset:0 atIndex:6];
          [encoder setBuffer:q2_grid_buffer offset:0 atIndex:7];
          [encoder setBuffer:xq2_grid_buffer offset:0 atIndex:8];
          [encoder setBuffer:yq2_grid_buffer offset:0 atIndex:9];
          [encoder setBytes:&params length:sizeof(OpenTsneMetalParams) atIndex:10];
          [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:11];
          [encoder setBuffer:inv_sum_q_buffer offset:0 atIndex:12];
          [encoder setBytes:&first_row length:sizeof(first_row)
            atIndex:18];
          [encoder setBytes:&edge_base length:sizeof(edge_base)
            atIndex:19];
          [encoder setBytes:&index_base length:sizeof(index_base)
            atIndex:20];
          if (record_costs) {
            [encoder setBuffer:repulsive_norm_buffer offset:0 atIndex:13];
            [encoder setBuffer:attractive_norm_buffer offset:0 atIndex:14];
            [encoder setBuffer:gradient_norm_buffer offset:0 atIndex:15];
            [encoder setBuffer:update_norm_buffer offset:0 atIndex:16];
            [encoder setBuffer:layout_norm_buffer offset:0 atIndex:17];
          }
          [encoder dispatchThreads:point_grid
             threadsPerThreadgroup:MTLSizeMake(threads_epoch, 1, 1)];
          [encoder endEncoding];
        }
        {
          id<MTLComputeCommandEncoder> encoder = [fft_command computeCommandEncoder];
          [encoder setComputePipelineState:state.opentsne_fft_layout_stats_blocks_pipeline];
          [encoder setBuffer:next_buffer offset:0 atIndex:0];
          [encoder setBuffer:layout_stats_buffer offset:0 atIndex:1];
          [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:2];
          [encoder setBytes:&stats_block_size length:sizeof(std::uint32_t) atIndex:3];
          [encoder dispatchThreads:stats_blocks
             threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
          [encoder endEncoding];
        }
        {
          id<MTLComputeCommandEncoder> encoder = [fft_command computeCommandEncoder];
          [encoder setComputePipelineState:state.opentsne_fft_finalize_layout_stats_pipeline];
          [encoder setBuffer:layout_stats_buffer offset:0 atIndex:0];
          [encoder setBuffer:fft_grid_params_buffer offset:0 atIndex:1];
          [encoder setBuffer:center_buffer offset:0 atIndex:2];
          [encoder setBytes:&stats_block_count length:sizeof(std::uint32_t) atIndex:3];
          [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:4];
          [encoder setBytes:&grid_n length:sizeof(std::uint32_t) atIndex:5];
          [encoder setBytes:&fft_n length:sizeof(std::uint32_t) atIndex:6];
          [encoder dispatchThreads:MTLSizeMake(1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
          [encoder endEncoding];
        }
        {
          id<MTLComputeCommandEncoder> center_encoder = [fft_command computeCommandEncoder];
          [center_encoder setComputePipelineState:state.opentsne_center_pipeline];
          [center_encoder setBuffer:next_buffer offset:0 atIndex:0];
          [center_encoder setBuffer:center_buffer offset:0 atIndex:1];
          [center_encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:2];
          [center_encoder dispatchThreads:point_grid
            threadsPerThreadgroup:MTLSizeMake(threads_center, 1, 1)];
          [center_encoder endEncoding];
        }
        const bool defer_fft_sync = !record_costs && !metal_auto_kld_stop;
        ++fft_batch_iterations;
        const int command_iteration_limit = defer_fft_sync ? fft_iterations_per_command : 1;
        const bool finish_command =
          fft_batch_iterations >= command_iteration_limit ||
          iter + 1 >= target_total_iter ||
          iter + 1 >= requested_total_iter;
        if (finish_command) {
          [fft_command commit];
          if (defer_fft_sync) {
            [fft_command retain];
            pending_fft_commands.push_back(fft_command);
            if (static_cast<int>(pending_fft_commands.size()) >= fft_sync_interval) {
              flush_pending_fft_commands("batched synchronization");
            }
          } else {
            [fft_command waitUntilCompleted];
            if (fft_command.status == MTLCommandBufferStatusError) {
              Rcpp::stop("Metal openTSNE FFT-grid command failed: %s", ns_error_message(fft_command.error).c_str());
            }
          }
          fft_batch_command = nil;
          fft_batch_iterations = 0;
        }
        std::swap(current_buffer, next_buffer);
        if (in_early) {
          actual_early_iter = phase_iter_index + 1;
        } else {
          actual_normal_iter = phase_iter_index + 1;
        }

        bool stop_after_this_iter = false;
        if (metal_auto_kld_stop) {
          const int auto_pollrate = in_early ? 3 : 5;
          const int auto_buffer = 15;
          if ((phase_iter_index + 1) % auto_pollrate == 0) {
            if (use_private_fft_buffers) {
              metal_copy_buffer_to_host(
                state,
                current_buffer,
                current.data(),
                current.size() * sizeof(float),
                "openTSNE Metal KLD layout"
              );
            } else {
              std::memcpy(current.data(), [current_buffer contents], current.size() * sizeof(float));
            }
            const double kl = evaluate_kl_metal_graph(graph, current, n, kld_threads);
            const double error_diff = auto_prev_error - kl;
            const double error_rc = std::isfinite(auto_prev_error) && auto_prev_error > 0.0 ?
              100.0 * error_diff / auto_prev_error :
              std::numeric_limits<double>::infinity();
            if (auto_prev_valid) {
              if (in_early) {
                if (error_rc < auto_prev_rc && phase_iter_index + 1 > auto_buffer) {
                  if (auto_ee_switch_buffer < 1) {
                    auto_stop_reason = "early_exaggeration_stopped_at_local_max_kld_relative_change";
                    early_exaggeration_iter = iter + 1;
                    target_total_iter = early_exaggeration_iter + requested_normal_iter;
                  } else {
                    --auto_ee_switch_buffer;
                  }
                }
              } else if (phase_iter_index + 1 > auto_buffer &&
                         std::fabs(error_diff) / static_cast<double>(auto_pollrate) < kl / auto_iter_end) {
                auto_stop_reason = "normal_phase_stopped_at_kld_improvement_threshold";
                target_total_iter = iter + 1;
                stop_after_this_iter = true;
              }
            }
            auto_prev_error = kl;
            auto_prev_rc = error_rc;
            auto_prev_valid = true;
          }
        }
        if (record_costs) {
          auto sum_norm_buffer = [&](id<MTLBuffer> buffer) -> double {
            const float* values = static_cast<const float*>([buffer contents]);
            double total = 0.0;
            for (int row = 0; row < n; ++row) {
              total += static_cast<double>(values[row]);
            }
            return std::sqrt(std::max(0.0, total));
          };
          const float inv_sum_q_value = *static_cast<const float*>([inv_sum_q_buffer contents]);
          std::memcpy(current.data(), [current_buffer contents], current.size() * sizeof(float));
          double layout2 = 0.0;
          for (float value : current) {
            layout2 += static_cast<double>(value) * static_cast<double>(value);
          }
          trace_iter[iter] = iter + 1;
          trace_sum_q[iter] = inv_sum_q_value > 0.0f ?
            1.0 / static_cast<double>(inv_sum_q_value) :
            NA_REAL;
          trace_repulsive_norm[iter] = sum_norm_buffer(repulsive_norm_buffer);
          trace_attractive_norm[iter] = sum_norm_buffer(attractive_norm_buffer);
          trace_gradient_norm[iter] = sum_norm_buffer(gradient_norm_buffer);
          trace_update_norm[iter] = sum_norm_buffer(update_norm_buffer);
          trace_embedding_norm[iter] = std::sqrt(std::max(0.0, layout2));
        }
        if (stop_after_this_iter) break;
      }

      flush_pending_fft_commands("final synchronization");
      if (use_private_fft_buffers) {
        metal_copy_buffer_to_host(
          state,
          current_buffer,
          current.data(),
          current.size() * sizeof(float),
          "openTSNE FFT final layout"
        );
      } else {
        std::memcpy(current.data(), [current_buffer contents], current.size() * sizeof(float));
      }
      NumericMatrix layout(n, 2);
      for (int i = 0; i < n; ++i) {
        layout(i, 0) = static_cast<double>(current[static_cast<std::size_t>(i) * 2u]);
        layout(i, 1) = static_cast<double>(current[static_cast<std::size_t>(i) * 2u + 1u]);
      }

      const double metal_allocated_bytes_observed =
        static_cast<double>(state.device.currentAllocatedSize);
      [row_ptr_buffer release];
      [col_buffer release];
      [val_buffer release];
      [current_buffer release];
      [next_buffer release];
      [gains_buffer release];
      [updates_buffer release];
      [row_sums_buffer release];
      [mass_buffer release];
      [mass_x_buffer release];
      [mass_y_buffer release];
      [mass_fft_buffer release];
      [mass_x_fft_buffer release];
      [mass_y_fft_buffer release];
      [kernel_q_buffer release];
      [kernel_q2_buffer release];
      [q_grid_buffer release];
      [q2_grid_buffer release];
      [xq2_grid_buffer release];
      [yq2_grid_buffer release];
      if (mass_real_buffer != nil) [mass_real_buffer release];
      if (mass_x_real_buffer != nil) [mass_x_real_buffer release];
      if (mass_y_real_buffer != nil) [mass_y_real_buffer release];
      if (kernel_q_real_buffer != nil) [kernel_q_real_buffer release];
      if (kernel_q2_real_buffer != nil) [kernel_q2_real_buffer release];
      if (q_grid_real_buffer != nil) [q_grid_real_buffer release];
      if (q2_grid_real_buffer != nil) [q2_grid_real_buffer release];
      if (xq2_grid_real_buffer != nil) [xq2_grid_real_buffer release];
      if (yq2_grid_real_buffer != nil) [yq2_grid_real_buffer release];
      [fft_scratch_buffer release];
      [fft_twiddle_buffer release];
      [layout_stats_buffer release];
      [fft_grid_params_buffer release];
      [center_buffer release];
      [inv_sum_q_buffer release];
      if (mpsgraph_feeds != nil) [mpsgraph_feeds release];
      if (mpsgraph_results != nil) [mpsgraph_results release];
      if (mpsgraph != nil) [mpsgraph release];
      if (repulsive_norm_buffer != nil) [repulsive_norm_buffer release];
      if (attractive_norm_buffer != nil) [attractive_norm_buffer release];
      if (gradient_norm_buffer != nil) [gradient_norm_buffer release];
      if (update_norm_buffer != nil) [update_norm_buffer release];
      if (layout_norm_buffer != nil) [layout_norm_buffer release];

      Rcpp::DataFrame metal_trace = Rcpp::DataFrame::create(
        Rcpp::Named("iter") = trace_iter,
        Rcpp::Named("sum_q") = trace_sum_q,
        Rcpp::Named("repulsive_norm") = trace_repulsive_norm,
        Rcpp::Named("attractive_norm") = trace_attractive_norm,
        Rcpp::Named("gradient_norm") = trace_gradient_norm,
        Rcpp::Named("update_norm") = trace_update_norm,
        Rcpp::Named("embedding_norm") = trace_embedding_norm
      );

      return List::create(
        Rcpp::Named("Y") = layout,
        Rcpp::Named("costs") = NumericVector(0),
        Rcpp::Named("itercosts") = NumericVector(0),
        Rcpp::Named("metal_trace") = metal_trace,
        Rcpp::Named("metal_allocated_bytes_observed") =
          metal_allocated_bytes_observed,
        Rcpp::Named("optimizer") = "opentsne_fitsne_fft_grid_native_metal",
        Rcpp::Named("repulsion") = use_mpsgraph_convolution ?
          "fft_grid_mpsgraph_metal" : "fft_grid_metal",
        Rcpp::Named("fft_grid_size") = static_cast<int>(grid_n),
        Rcpp::Named("probabilities") = "symmetric_sparse_knn_cpu_prepared_for_metal",
        Rcpp::Named("precision") = "float32",
        Rcpp::Named("n_threads") = NA_INTEGER,
	        Rcpp::Named("learning_rate") = learning_rate_auto ? NA_REAL : learning_rate,
	        Rcpp::Named("learning_rate_early") = static_cast<double>(n) / std::max(early_exaggeration, std::numeric_limits<double>::min()),
	        Rcpp::Named("learning_rate_normal") = static_cast<double>(n) / std::max(exaggeration, std::numeric_limits<double>::min()),
	        Rcpp::Named("auto_config") = auto_config,
	        Rcpp::Named("auto_kld_stop") = metal_auto_kld_stop,
	        Rcpp::Named("auto_stop_reason") = auto_stop_reason,
	        Rcpp::Named("early_exaggeration_iter_actual") = actual_early_iter,
	        Rcpp::Named("n_iter_actual") = actual_normal_iter,
	        Rcpp::Named("max_iter_actual") = actual_early_iter + actual_normal_iter,
	        Rcpp::Named("auto_iter_end") = auto_iter_end,
	        Rcpp::Named("metal_stage_timing") = stage_timer.to_data_frame()
	      );
    }

  }
}

NumericMatrix project_embedding_knn_metal_impl(NumericMatrix reference_layout,
                                               IntegerMatrix projection_indices,
                                               NumericMatrix projection_distances) {
  validate_projection_inputs(reference_layout, projection_indices, projection_distances);
  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();
    std::vector<float> out = run_projection_metal(
      state,
      reference_layout,
      projection_indices,
      projection_distances,
      true
    );
    return float_to_numeric_matrix(
      out,
      projection_indices.nrow(),
      reference_layout.ncol()
    );
  }
}

List project_embedding_affine_metal_impl(SEXP reference_data,
                                         SEXP query_data,
                                         SEXP reference_layout,
                                         IntegerMatrix projection_indices,
                                         SEXP projection_distances,
                                         int max_neighbors,
                                         double ridge,
                                         double max_extrapolation) {
  const std::pair<int, int> reference_data_dims =
    metal_matrix_dims(reference_data, "reference_data");
  const std::pair<int, int> query_data_dims =
    metal_matrix_dims(query_data, "query_data");
  const std::pair<int, int> reference_layout_dims =
    metal_matrix_dims(reference_layout, "reference_layout");
  const std::pair<int, int> distance_dims =
    metal_matrix_dims(projection_distances, "projection_distances");
  const int n_reference = reference_layout_dims.first;
  const int n_components = reference_layout_dims.second;
  const int n_query = projection_indices.nrow();
  const int projection_k = projection_indices.ncol();
  const int n_features = reference_data_dims.second;

  if (n_reference < 1) Rcpp::stop("reference_layout must have at least one row");
  if (reference_data_dims.first != n_reference) {
    Rcpp::stop("reference_data and reference_layout must have the same number of rows");
  }
  if (query_data_dims.first != n_query) {
    Rcpp::stop("query_data and projection_indices must have the same number of rows");
  }
  if (query_data_dims.second != n_features) {
    Rcpp::stop("reference_data and query_data must have the same number of columns");
  }
  if (n_components != 2 && n_components != 3) {
    Rcpp::stop("Metal affine landmark projection requires a 2D or 3D layout.");
  }
  if (n_query < 1) Rcpp::stop("projection_indices must have at least one row");
  if (projection_k < 1) Rcpp::stop("projection_indices must have at least one column");
  if (projection_k > kMaxMetalProjectionNeighbors) {
    Rcpp::stop("Metal affine landmark projection supports at most %d projection neighbors.", kMaxMetalProjectionNeighbors);
  }
  if (distance_dims.first != n_query || distance_dims.second != projection_k) {
    Rcpp::stop("projection_indices and projection_distances must have the same dimensions");
  }
  if (max_neighbors < 3) max_neighbors = 3;
  max_neighbors = std::min(max_neighbors, projection_k);
  max_neighbors = std::min(max_neighbors, 12);
  if (!std::isfinite(ridge) || ridge <= 0.0) ridge = 1e-3;
  if (!std::isfinite(max_extrapolation) || max_extrapolation <= 0.0) {
    max_extrapolation = 2.5;
  }
  std::vector<float> distance_values = metal_copy_float_vector(
    projection_distances, "projection_distances"
  );
  for (int i = 0; i < n_query; ++i) {
    for (int j = 0; j < projection_k; ++j) {
      const int idx = projection_indices(i, j);
      const float d = distance_values[
        static_cast<std::size_t>(j) * n_query + i
      ];
      if (idx < 1 || idx > n_reference) Rcpp::stop("projection indices out of range");
      if (!std::isfinite(d) || d < 0.0) {
        Rcpp::stop("projection distances must be finite and non-negative");
      }
    }
  }

  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();
    std::vector<float> reference_values = metal_copy_float_vector(
      reference_data, "reference_data"
    );
    std::vector<float> query_values = metal_copy_float_vector(
      query_data, "query_data"
    );
    std::vector<float> layout_values = metal_copy_float_vector(
      reference_layout, "reference_layout"
    );
    std::vector<float> out(
      static_cast<std::size_t>(n_query) * n_components, 0.0f);
    std::vector<float> confidence(static_cast<std::size_t>(n_query), 0.0f);
    std::vector<std::int32_t> used(static_cast<std::size_t>(n_query), 0);
    std::vector<std::int32_t> fallback(static_cast<std::size_t>(n_query), 0);

    const std::uint32_t n_reference_u = static_cast<std::uint32_t>(n_reference);
    const std::uint32_t n_query_u = static_cast<std::uint32_t>(n_query);
    const std::uint32_t n_features_u = static_cast<std::uint32_t>(n_features);
    const std::uint32_t projection_k_u = static_cast<std::uint32_t>(projection_k);
    const std::uint32_t max_neighbors_u = static_cast<std::uint32_t>(max_neighbors);
    const std::uint32_t n_components_u =
      static_cast<std::uint32_t>(n_components);
    const float ridge_f = static_cast<float>(ridge);
    const float max_extrapolation_f = static_cast<float>(max_extrapolation);

    id<MTLBuffer> reference_buffer = [state.device newBufferWithBytes:reference_values.data()
                                                               length:reference_values.size() * sizeof(float)
                                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> query_buffer = [state.device newBufferWithBytes:query_values.data()
                                                           length:query_values.size() * sizeof(float)
                                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> layout_buffer = [state.device newBufferWithBytes:layout_values.data()
                                                            length:layout_values.size() * sizeof(float)
                                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> index_buffer = [state.device newBufferWithBytes:projection_indices.begin()
                                                           length:static_cast<std::size_t>(n_query) * projection_k * sizeof(int)
                                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> distance_buffer = [state.device newBufferWithBytes:distance_values.data()
                                                              length:distance_values.size() * sizeof(float)
                                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> out_buffer = [state.device newBufferWithBytes:out.data()
                                                        length:out.size() * sizeof(float)
                                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> confidence_buffer = [state.device newBufferWithBytes:confidence.data()
                                                                length:confidence.size() * sizeof(float)
                                                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> used_buffer = [state.device newBufferWithBytes:used.data()
                                                         length:used.size() * sizeof(std::int32_t)
                                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> fallback_buffer = [state.device newBufferWithBytes:fallback.data()
                                                             length:fallback.size() * sizeof(std::int32_t)
                                                            options:MTLResourceStorageModeShared];
    if (reference_buffer == nil || query_buffer == nil || layout_buffer == nil ||
        index_buffer == nil || distance_buffer == nil || out_buffer == nil ||
        confidence_buffer == nil || used_buffer == nil || fallback_buffer == nil) {
      Rcpp::stop("Failed to allocate Metal affine projection buffers.");
    }

    id<MTLCommandBuffer> command_buffer = [state.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:state.affine_project_pipeline];
    [encoder setBuffer:reference_buffer offset:0 atIndex:0];
    [encoder setBuffer:query_buffer offset:0 atIndex:1];
    [encoder setBuffer:layout_buffer offset:0 atIndex:2];
    [encoder setBuffer:index_buffer offset:0 atIndex:3];
    [encoder setBuffer:distance_buffer offset:0 atIndex:4];
    [encoder setBuffer:out_buffer offset:0 atIndex:5];
    [encoder setBuffer:confidence_buffer offset:0 atIndex:6];
    [encoder setBuffer:used_buffer offset:0 atIndex:7];
    [encoder setBuffer:fallback_buffer offset:0 atIndex:8];
    [encoder setBytes:&n_reference_u length:sizeof(std::uint32_t) atIndex:9];
    [encoder setBytes:&n_query_u length:sizeof(std::uint32_t) atIndex:10];
    [encoder setBytes:&n_features_u length:sizeof(std::uint32_t) atIndex:11];
    [encoder setBytes:&projection_k_u length:sizeof(std::uint32_t) atIndex:12];
    [encoder setBytes:&max_neighbors_u length:sizeof(std::uint32_t) atIndex:13];
    [encoder setBytes:&ridge_f length:sizeof(float) atIndex:14];
    [encoder setBytes:&max_extrapolation_f length:sizeof(float) atIndex:15];
    [encoder setBytes:&n_components_u length:sizeof(std::uint32_t) atIndex:16];
    dispatch_rows(encoder, state.affine_project_pipeline, n_query);
    [encoder endEncoding];
    wait_for_command(command_buffer, "Metal affine landmark projection");

    std::memcpy(out.data(), [out_buffer contents], out.size() * sizeof(float));
    std::memcpy(confidence.data(), [confidence_buffer contents], confidence.size() * sizeof(float));
    std::memcpy(used.data(), [used_buffer contents], used.size() * sizeof(std::int32_t));
    std::memcpy(fallback.data(), [fallback_buffer contents], fallback.size() * sizeof(std::int32_t));

    NumericMatrix layout = float_to_numeric_matrix(
      out, n_query, n_components);
    NumericVector confidence_out(n_query);
    IntegerVector used_out(n_query);
    IntegerVector fallback_out(n_query);
    for (int i = 0; i < n_query; ++i) {
      confidence_out[i] = static_cast<double>(confidence[static_cast<std::size_t>(i)]);
      used_out[i] = used[static_cast<std::size_t>(i)];
      fallback_out[i] = fallback[static_cast<std::size_t>(i)];
    }
    layout.attr("projection_method") = "local_affine_knn_projection_metal";
    layout.attr("projection_backend") = "metal";

    [reference_buffer release];
    [query_buffer release];
    [layout_buffer release];
    [index_buffer release];
    [distance_buffer release];
    [out_buffer release];
    [confidence_buffer release];
    [used_buffer release];
    [fallback_buffer release];

    return List::create(
      Rcpp::Named("layout") = layout,
      Rcpp::Named("confidence") = confidence_out,
      Rcpp::Named("used_neighbors") = used_out,
      Rcpp::Named("fallback") = fallback_out,
      Rcpp::Named("method") = "local_affine_knn_projection_metal",
      Rcpp::Named("backend") = "metal",
      Rcpp::Named("max_neighbors") = max_neighbors,
      Rcpp::Named("ridge") = ridge,
      Rcpp::Named("max_extrapolation") = max_extrapolation
    );
  }
}

NumericMatrix interpolate_landmark_layout_metal_impl(NumericMatrix landmark_layout,
                                                     IntegerVector landmark_indices,
                                                     IntegerMatrix projection_indices,
                                                     NumericMatrix projection_distances,
                                                     int n) {
  validate_projection_inputs(landmark_layout, projection_indices, projection_distances);
  const int n_landmarks = landmark_layout.nrow();
  const int n_components = landmark_layout.ncol();
  const int k = projection_indices.ncol();
  if (landmark_indices.size() != n_landmarks) {
    Rcpp::stop("landmark_indices length must match landmark_layout rows");
  }
  if (n < 1 || projection_indices.nrow() != n) {
    Rcpp::stop("projection_indices row count must equal n");
  }
  for (int i = 0; i < landmark_indices.size(); ++i) {
    if (landmark_indices[i] < 1 || landmark_indices[i] > n) {
      Rcpp::stop("landmark indices out of range");
    }
  }

  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();
    std::vector<float> reference = numeric_matrix_to_float(landmark_layout);
    std::vector<float> distances = numeric_matrix_to_float(projection_distances);
    std::vector<float> out(static_cast<std::size_t>(n) * n_components, 0.0f);

    id<MTLBuffer> reference_buffer = [state.device newBufferWithBytes:reference.data()
                                                               length:reference.size() * sizeof(float)
                                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> index_buffer = [state.device newBufferWithBytes:projection_indices.begin()
                                                           length:static_cast<std::size_t>(n) * k * sizeof(int)
                                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> distance_buffer = [state.device newBufferWithBytes:distances.data()
                                                              length:distances.size() * sizeof(float)
                                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> landmark_index_buffer = [state.device newBufferWithBytes:landmark_indices.begin()
                                                                    length:static_cast<std::size_t>(n_landmarks) * sizeof(int)
                                                                   options:MTLResourceStorageModeShared];
    id<MTLBuffer> out_buffer = [state.device newBufferWithLength:out.size() * sizeof(float)
                                                         options:MTLResourceStorageModeShared];
    if (reference_buffer == nil || index_buffer == nil || distance_buffer == nil ||
        landmark_index_buffer == nil || out_buffer == nil) {
      Rcpp::stop("Failed to allocate Metal landmark interpolation buffers.");
    }

    const std::uint32_t n_landmarks_u = static_cast<std::uint32_t>(n_landmarks);
    const std::uint32_t n_u = static_cast<std::uint32_t>(n);
    const std::uint32_t k_u = static_cast<std::uint32_t>(k);
    const std::uint32_t n_components_u = static_cast<std::uint32_t>(n_components);
    const std::uint32_t average_zeros_u = 0u;

    id<MTLCommandBuffer> command_buffer = [state.queue commandBuffer];
    id<MTLComputeCommandEncoder> project_encoder = [command_buffer computeCommandEncoder];
    [project_encoder setComputePipelineState:state.project_pipeline];
    [project_encoder setBuffer:reference_buffer offset:0 atIndex:0];
    [project_encoder setBuffer:index_buffer offset:0 atIndex:1];
    [project_encoder setBuffer:distance_buffer offset:0 atIndex:2];
    [project_encoder setBuffer:out_buffer offset:0 atIndex:3];
    [project_encoder setBytes:&n_landmarks_u length:sizeof(std::uint32_t) atIndex:4];
    [project_encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:5];
    [project_encoder setBytes:&k_u length:sizeof(std::uint32_t) atIndex:6];
    [project_encoder setBytes:&n_components_u length:sizeof(std::uint32_t) atIndex:7];
    [project_encoder setBytes:&average_zeros_u length:sizeof(std::uint32_t) atIndex:8];
    dispatch_rows(project_encoder, state.project_pipeline, n);
    [project_encoder endEncoding];

    id<MTLComputeCommandEncoder> overwrite_encoder = [command_buffer computeCommandEncoder];
    [overwrite_encoder setComputePipelineState:state.overwrite_landmarks_pipeline];
    [overwrite_encoder setBuffer:out_buffer offset:0 atIndex:0];
    [overwrite_encoder setBuffer:reference_buffer offset:0 atIndex:1];
    [overwrite_encoder setBuffer:landmark_index_buffer offset:0 atIndex:2];
    [overwrite_encoder setBytes:&n_landmarks_u length:sizeof(std::uint32_t) atIndex:3];
    [overwrite_encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:4];
    [overwrite_encoder setBytes:&n_components_u length:sizeof(std::uint32_t) atIndex:5];
    dispatch_rows(overwrite_encoder, state.overwrite_landmarks_pipeline, n_landmarks * n_components);
    [overwrite_encoder endEncoding];
    wait_for_command(command_buffer, "landmark interpolation");

    std::memcpy(out.data(), [out_buffer contents], out.size() * sizeof(float));
    [reference_buffer release];
    [index_buffer release];
    [distance_buffer release];
    [landmark_index_buffer release];
    [out_buffer release];
    return float_to_numeric_matrix(out, n, n_components);
  }
}

NumericVector knn_structure_score_metal_impl(NumericMatrix layout,
                                             IntegerMatrix indices,
                                             IntegerVector keep,
                                             int preserve_k,
                                             IntegerVector labels,
                                             int n_label_levels) {
  const int n = layout.nrow();
  const bool compact_indices = indices.nrow() == keep.size();
  if (layout.ncol() != 2) {
    Rcpp::stop("Metal structure scoring currently supports two-dimensional embeddings.");
  }
  if (indices.nrow() != n && !compact_indices) {
    Rcpp::stop("indices row count must match layout row count or keep length");
  }
  if (preserve_k < 1 || preserve_k > indices.ncol()) Rcpp::stop("invalid preserve_k");
  if (preserve_k > kMaxMetalScoreNeighbors) {
    Rcpp::stop("Metal structure scoring currently supports at most %d neighbors.", kMaxMetalScoreNeighbors);
  }
  if (labels.size() != 0 && labels.size() != n) Rcpp::stop("labels length must match layout row count");
  if (keep.size() == 0) return structure_score_na();

  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();
    const int keep_n = keep.size();
    const int index_rows = indices.nrow();
    const int high_rank_limit = indices.ncol();
    std::vector<float> layout_values = numeric_matrix_to_float(layout);
    std::vector<int> labels_values(static_cast<std::size_t>(n), 0);
    if (labels.size() == n && n_label_levels > 0) {
      for (int i = 0; i < n; ++i) labels_values[static_cast<std::size_t>(i)] = labels[i];
    }
    std::vector<float> row_scores(static_cast<std::size_t>(keep_n) * kMetalScoreWidth, 0.0f);

    id<MTLBuffer> layout_buffer = [state.device newBufferWithBytes:layout_values.data()
                                                            length:layout_values.size() * sizeof(float)
                                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> index_buffer = [state.device newBufferWithBytes:indices.begin()
                                                           length:static_cast<std::size_t>(index_rows) * high_rank_limit * sizeof(int)
                                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> keep_buffer = [state.device newBufferWithBytes:keep.begin()
                                                         length:static_cast<std::size_t>(keep_n) * sizeof(int)
                                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> label_buffer = [state.device newBufferWithBytes:labels_values.data()
                                                          length:labels_values.size() * sizeof(int)
                                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> row_buffer = [state.device newBufferWithBytes:row_scores.data()
                                                        length:row_scores.size() * sizeof(float)
                                                       options:MTLResourceStorageModeShared];
    if (layout_buffer == nil || index_buffer == nil || keep_buffer == nil ||
        label_buffer == nil || row_buffer == nil) {
      Rcpp::stop("Failed to allocate Metal structure scoring buffers.");
    }

    const std::uint32_t n_u = static_cast<std::uint32_t>(n);
    const std::uint32_t index_rows_u = static_cast<std::uint32_t>(index_rows);
    const std::uint32_t high_rank_limit_u = static_cast<std::uint32_t>(high_rank_limit);
    const std::uint32_t preserve_k_u = static_cast<std::uint32_t>(preserve_k);
    const std::uint32_t keep_n_u = static_cast<std::uint32_t>(keep_n);
    const std::uint32_t compact_u = compact_indices ? 1u : 0u;
    const std::uint32_t n_label_levels_u = labels.size() == n ? static_cast<std::uint32_t>(n_label_levels) : 0u;

    id<MTLCommandBuffer> command_buffer = [state.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:state.structure_score_pipeline];
    [encoder setBuffer:layout_buffer offset:0 atIndex:0];
    [encoder setBuffer:index_buffer offset:0 atIndex:1];
    [encoder setBuffer:keep_buffer offset:0 atIndex:2];
    [encoder setBuffer:label_buffer offset:0 atIndex:3];
    [encoder setBuffer:row_buffer offset:0 atIndex:4];
    [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:5];
    [encoder setBytes:&index_rows_u length:sizeof(std::uint32_t) atIndex:6];
    [encoder setBytes:&high_rank_limit_u length:sizeof(std::uint32_t) atIndex:7];
    [encoder setBytes:&preserve_k_u length:sizeof(std::uint32_t) atIndex:8];
    [encoder setBytes:&keep_n_u length:sizeof(std::uint32_t) atIndex:9];
    [encoder setBytes:&compact_u length:sizeof(std::uint32_t) atIndex:10];
    [encoder setBytes:&n_label_levels_u length:sizeof(std::uint32_t) atIndex:11];
    dispatch_rows(encoder, state.structure_score_pipeline, keep_n);
    [encoder endEncoding];
    wait_for_command(command_buffer, "structure scoring");

    std::memcpy(row_scores.data(), [row_buffer contents], row_scores.size() * sizeof(float));
    [layout_buffer release];
    [index_buffer release];
    [keep_buffer release];
    [label_buffer release];
    [row_buffer release];

    double totals[kMetalScoreWidth] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int row = 0; row < keep_n; ++row) {
      const std::size_t base = static_cast<std::size_t>(row) * kMetalScoreWidth;
      for (int c = 0; c < kMetalScoreWidth; ++c) {
        totals[c] += static_cast<double>(row_scores[base + static_cast<std::size_t>(c)]);
      }
    }
    const int scored = static_cast<int>(totals[5]);
    if (scored == 0) return structure_score_na();
    const double preservation = totals[0] / scored;
    const double trustworthiness = totals[1] / scored;
    const double continuity = totals[2] / scored;
    const double structure = (preservation + trustworthiness + continuity) / 3.0;
    const double label_accuracy = totals[4] > 0.0 ? totals[3] / totals[4] : R_NaN;
    return NumericVector::create(
      Rcpp::Named("knn_preservation") = preservation,
      Rcpp::Named("local_trustworthiness") = trustworthiness,
      Rcpp::Named("local_continuity") = continuity,
      Rcpp::Named("structure_score") = structure,
      Rcpp::Named("embedding_knn_accuracy") = label_accuracy
    );
  }
}

double silhouette_score_metal_impl(NumericMatrix layout,
                                   IntegerVector labels,
                                   int n_label_levels) {
  const int n = layout.nrow();
  if (layout.ncol() != 2) {
    Rcpp::stop("Metal silhouette scoring currently supports two-dimensional embeddings.");
  }
  if (labels.size() != n) Rcpp::stop("labels length must match layout row count");
  if (n_label_levels < 2 || n_label_levels > kMaxMetalSilhouetteLabels) {
    Rcpp::stop("Metal silhouette scoring supports between 2 and %d label levels.", kMaxMetalSilhouetteLabels);
  }
  std::vector<int> counts(static_cast<std::size_t>(n_label_levels) + 1u, 0);
  for (int i = 0; i < n; ++i) {
    const int label = labels[i];
    if (label >= 1 && label <= n_label_levels) {
      ++counts[static_cast<std::size_t>(label)];
    }
  }
  int non_empty = 0;
  for (int label = 1; label <= n_label_levels; ++label) {
    if (counts[static_cast<std::size_t>(label)] > 0) ++non_empty;
  }
  if (non_empty < 2) return NA_REAL;

  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();
    std::vector<float> layout_values = numeric_matrix_to_float(layout);
    std::vector<float> row_scores(static_cast<std::size_t>(n) * 2u, 0.0f);

    id<MTLBuffer> layout_buffer = [state.device newBufferWithBytes:layout_values.data()
                                                            length:layout_values.size() * sizeof(float)
                                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> label_buffer = [state.device newBufferWithBytes:labels.begin()
                                                          length:static_cast<std::size_t>(n) * sizeof(int)
                                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> count_buffer = [state.device newBufferWithBytes:counts.data()
                                                          length:counts.size() * sizeof(int)
                                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> row_buffer = [state.device newBufferWithBytes:row_scores.data()
                                                        length:row_scores.size() * sizeof(float)
                                                       options:MTLResourceStorageModeShared];
    if (layout_buffer == nil || label_buffer == nil || count_buffer == nil || row_buffer == nil) {
      Rcpp::stop("Failed to allocate Metal silhouette scoring buffers.");
    }

    const std::uint32_t n_u = static_cast<std::uint32_t>(n);
    const std::uint32_t n_label_levels_u = static_cast<std::uint32_t>(n_label_levels);

    id<MTLCommandBuffer> command_buffer = [state.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:state.silhouette_pipeline];
    [encoder setBuffer:layout_buffer offset:0 atIndex:0];
    [encoder setBuffer:label_buffer offset:0 atIndex:1];
    [encoder setBuffer:count_buffer offset:0 atIndex:2];
    [encoder setBuffer:row_buffer offset:0 atIndex:3];
    [encoder setBytes:&n_u length:sizeof(std::uint32_t) atIndex:4];
    [encoder setBytes:&n_label_levels_u length:sizeof(std::uint32_t) atIndex:5];
    dispatch_rows(encoder, state.silhouette_pipeline, n);
    [encoder endEncoding];
    wait_for_command(command_buffer, "silhouette scoring");

    std::memcpy(row_scores.data(), [row_buffer contents], row_scores.size() * sizeof(float));
    [layout_buffer release];
    [label_buffer release];
    [count_buffer release];
    [row_buffer release];

    double total = 0.0;
    double scored = 0.0;
    for (int i = 0; i < n; ++i) {
      const std::size_t base = static_cast<std::size_t>(i) * 2u;
      total += static_cast<double>(row_scores[base]);
      scored += static_cast<double>(row_scores[base + 1u]);
    }
    return scored > 0.0 ? total / scored : NA_REAL;
  }
}

void pack_umap_csr_for_metal(const IntegerVector& offsets,
                             const IntegerVector& csr_neighbors,
                             const std::vector<float>& csr_weights,
                             const int n,
                             const int n_epochs,
                             const double max_weight_input,
                             std::vector<std::int32_t>& neighbors,
                             std::vector<float>& weights,
                             float& max_weight,
                             int& truncated_edges) {
  if (offsets.size() != n + 1) {
    Rcpp::stop("CSR offsets length must be n + 1.");
  }
  if (static_cast<std::size_t>(csr_neighbors.size()) != csr_weights.size()) {
    Rcpp::stop("CSR neighbors and weights must have the same length.");
  }
  if (offsets[0] != 0) {
    Rcpp::stop("CSR offsets must be zero-based.");
  }
  const int nnz = csr_neighbors.size();
  for (int i = 0; i < n; ++i) {
    const int begin = offsets[i];
    const int end = offsets[i + 1];
    if (begin < 0 || end < begin || end > nnz) {
      Rcpp::stop("CSR offsets are not monotone or are out of range.");
    }
  }

  max_weight = std::isfinite(max_weight_input) && max_weight_input > 0.0 ?
    static_cast<float>(max_weight_input) :
    0.0f;
  if (max_weight <= 0.0f) {
    for (int pos = 0; pos < nnz; ++pos) {
      const double w = static_cast<double>(csr_weights[static_cast<std::size_t>(pos)]);
      if (std::isfinite(w) && w > 0.0) {
        max_weight = std::max(max_weight, static_cast<float>(w));
      }
    }
  }
  if (max_weight <= 0.0f) Rcpp::stop("The CSR graph has no positive UMAP weights.");

  const float min_sample_weight = n_epochs > 0 ?
    max_weight / static_cast<float>(n_epochs) :
    0.0f;
  std::vector<int> row_counts(static_cast<std::size_t>(n), 0);
  int width = 1;
  int active_edges = 0;
  for (int i = 0; i < n; ++i) {
    int count = 0;
    for (int pos = offsets[i]; pos < offsets[i + 1]; ++pos) {
      const int nb = csr_neighbors[pos];
      const double w = static_cast<double>(csr_weights[static_cast<std::size_t>(pos)]);
      if (nb < 0 || nb >= n || nb == i || !std::isfinite(w) || w <= 0.0) continue;
      if (w < min_sample_weight) continue;
      ++count;
    }
    row_counts[static_cast<std::size_t>(i)] = count;
    active_edges += count;
    width = std::max(width, std::min(count, kMaxMetalNeighbors));
  }
  if (active_edges == 0) {
    Rcpp::stop("The CSR graph has no edges sampled by n_epochs.");
  }

  neighbors.assign(static_cast<std::size_t>(n) * static_cast<std::size_t>(width), 0);
  weights.assign(static_cast<std::size_t>(n) * static_cast<std::size_t>(width), 0.0f);
  truncated_edges = 0;

  std::vector<std::pair<int, float>> row;
  for (int i = 0; i < n; ++i) {
    row.clear();
    const int count = row_counts[static_cast<std::size_t>(i)];
    row.reserve(static_cast<std::size_t>(std::min(count, kMaxMetalNeighbors)));
    for (int pos = offsets[i]; pos < offsets[i + 1]; ++pos) {
      const int nb = csr_neighbors[pos];
      const double wd = static_cast<double>(csr_weights[static_cast<std::size_t>(pos)]);
      if (nb < 0 || nb >= n || nb == i || !std::isfinite(wd) || wd <= 0.0) continue;
      if (wd < min_sample_weight) continue;
      row.push_back({nb, static_cast<float>(wd)});
    }
    if (static_cast<int>(row.size()) > kMaxMetalNeighbors) {
      Rcpp::stop(
        "Metal CSR row exceeds 256 dense neighbors; use tiled traversal.");
    }
    const int row_size = static_cast<int>(row.size());
    for (int j = 0; j < width; ++j) {
      const std::size_t out =
        static_cast<std::size_t>(i) * static_cast<std::size_t>(width) +
        static_cast<std::size_t>(j);
      if (j < row_size) {
        neighbors[out] = row[static_cast<std::size_t>(j)].first;
        weights[out] = row[static_cast<std::size_t>(j)].second;
      } else {
        neighbors[out] = i;
      }
    }
  }
}

namespace {

static_assert(sizeof(FastembedrUmapCompactEdge) == 12, "Metal edge layout");

constexpr std::size_t kMetalHeadBlockBytes = 66 * sizeof(std::uint32_t);

void metal_pack_head(std::uint32_t* words, std::size_t cursor,
    const FastembedrUmapCompactEdge& edge, std::uint32_t& previous) {
  const auto lane = cursor & 31u;
  auto* block = words + (cursor >> 5u) * 66u;
  if (lane == 0) {
    block[0] = edge.head;
    block[1] = 0;
  } else if (edge.head != previous) {
    if (edge.head != previous + 1)
      Rcpp::stop("Nonconsecutive Metal UMAP head within a packed block.");
    block[1] |= std::uint32_t{1} << lane;
  }
  block[2 + 2 * lane] = edge.tail;
  std::memcpy(block + 3 + 2 * lane, &edge.period, sizeof(edge.period));
  previous = edge.head;
}

struct MetalBufferRelease {
  using pointer = id<MTLBuffer>;
  void operator()(id<MTLBuffer> buffer) const { [buffer release]; }
};

using CompactUmapBuffer = std::unique_ptr<void, MetalBufferRelease>;

std::uint64_t metal_umap_live_process_bytes() {
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO,
      reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS ||
      count < TASK_VM_INFO_REV1_COUNT) {
    Rcpp::stop("Cannot measure live memory for file-backed Metal UMAP.");
  }
  return std::max(info.resident_size, info.phys_footprint);
}

CompactUmapBuffer compact_umap_buffer(MetalEmbeddingState& state,
    std::size_t item, std::size_t& count, std::size_t budget) {
  const auto page = static_cast<std::size_t>(getpagesize());
  budget -= budget % page;
  count = std::min(count, static_cast<std::size_t>(std::min<std::uint64_t>(
    budget, state.device.maxBufferLength)) / item);
  while (count > 0) {
    CompactUmapBuffer buffer([state.device newBufferWithLength:count * item
      options:MTLResourceStorageModeShared]);
    if (buffer && buffer.get().allocatedSize <= budget) return buffer;
    count /= 2;
  }
  return {};
}

void encode_compact_umap_epoch(MetalEmbeddingState& state,
    id<MTLCommandBuffer> command, id<MTLBuffer> layout, id<MTLBuffer> graph,
    std::size_t count, const EmbedParams& params, std::uint32_t epoch,
    bool packed_heads = false, bool guard_hubs = false) {
  if (count == 0) return;
  const auto pipeline = state.umap_compact_edge_pipeline;
  const auto threads = MTLSizeMake(bounded_threads(pipeline), 1, 1);
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  if (encoder == nil) Rcpp::stop("Failed to encode Metal UMAP epoch.");
  [encoder setComputePipelineState:pipeline];
  [encoder setBuffer:layout offset:0 atIndex:0];
  [encoder setBuffer:graph offset:0 atIndex:1];
  [encoder setBytes:&params length:sizeof(params) atIndex:2];
  [encoder setBytes:&epoch length:sizeof(epoch) atIndex:3];
  const std::uint32_t flags = (packed_heads ? 1u : 0u) |
    (guard_hubs ? 2u : 0u);
  [encoder setBytes:&flags length:sizeof(flags) atIndex:4];
  static_assert(kMetalUmapCompactTileEdges % 32 == 0, "Unaligned Metal tile.");
  fastembedr_csr_edge_tiles(0, count, kMetalUmapCompactTileEdges,
    [&](std::uint64_t base, std::uint32_t edges) {
      const auto offset = packed_heads ? base / 32 * kMetalHeadBlockBytes
        : base * sizeof(FastembedrUmapCompactEdge);
      [encoder setBufferOffset:offset atIndex:1];
      [encoder dispatchThreads:MTLSizeMake(edges, 1, 1)
        threadsPerThreadgroup:threads];
    });
  [encoder endEncoding];
}

std::uint32_t metal_umap_compact_epochs(MetalEmbeddingState& state,
    id<MTLBuffer> layout, id<MTLBuffer> graph, std::size_t count,
    const EmbedParams& params, bool packed_heads = false,
    bool guard_hubs = false) {
  const std::uint32_t batch = 16u;
  std::uint32_t completed_epochs = 0;
  for (std::uint32_t first = 1; first < params.n_epochs; first += batch) {
    @autoreleasepool {
      id<MTLCommandBuffer> command = [state.queue commandBuffer];
      if (command == nil) Rcpp::stop("Failed to create Metal UMAP command.");
      const auto last = std::min(first + batch, params.n_epochs);
      for (auto epoch = first; epoch < last; ++epoch)
        encode_compact_umap_epoch(state, command, layout, graph, count,
          params, epoch, packed_heads, guard_hubs);
      wait_for_command(command, "compact UMAP epochs");
      if (command.status != MTLCommandBufferStatusCompleted)
        Rcpp::stop("Compact Metal UMAP epochs did not complete.");
      completed_epochs += last - first;
    }
    Rcpp::checkUserInterrupt();
  }
  return completed_epochs;
}

using MetalUmapSpill = std::unique_ptr<std::FILE, decltype(&std::fclose)>;

MetalUmapSpill open_umap_spill(const std::string& output) {
  auto path = output + ".metal-edges.XXXXXX";
  const int descriptor = mkstemp(path.data());
  if (descriptor < 0) Rcpp::stop("Cannot create Metal UMAP edge scratch.");
  if (unlink(path.c_str()) != 0) {
    close(descriptor);
    Rcpp::stop("Cannot unlink Metal UMAP edge scratch.");
  }
  auto* file = fdopen(descriptor, "w+b");
  if (file == nullptr) {
    close(descriptor);
    Rcpp::stop("Cannot open Metal UMAP edge scratch.");
  }
  return MetalUmapSpill(file, &std::fclose);
}

void compact_umap_step(MetalEmbeddingState& state, id<MTLBuffer> layout,
    id<MTLBuffer> graph, std::size_t count, const EmbedParams& params,
    std::uint32_t epoch) {
  if (count == 0) return;
  @autoreleasepool {
    id<MTLCommandBuffer> command = [state.queue commandBuffer];
    if (command == nil) Rcpp::stop("Failed to create Metal UMAP command.");
    encode_compact_umap_epoch(state, command, layout, graph, count,
      params, epoch, false, true);
    wait_for_command(command, "compact UMAP graph tile");
    if (command.status != MTLCommandBufferStatusCompleted)
      Rcpp::stop("Compact Metal UMAP graph tile did not complete.");
  }
  Rcpp::checkUserInterrupt();
}

std::uint32_t run_compact_umap_spill(MetalEmbeddingState& state,
    id<MTLBuffer> layout, id<MTLBuffer> cache, std::size_t cached,
    id<MTLBuffer> tile, std::size_t tile_edges, std::FILE* file,
    std::size_t spilled, const EmbedParams& params) {
  for (std::uint32_t epoch = 1; epoch < params.n_epochs; ++epoch) {
    compact_umap_step(state, layout, cache, cached, params, epoch);
    if (std::fseek(file, 0, SEEK_SET) != 0)
      Rcpp::stop("Cannot rewind Metal UMAP edge scratch.");
    for (std::size_t offset = 0; offset < spilled;) {
      const auto count = std::min(tile_edges, spilled - offset);
      if (std::fread([tile contents], sizeof(FastembedrUmapCompactEdge),
          count, file) != count)
        Rcpp::stop("Cannot read Metal UMAP edge scratch.");
      compact_umap_step(state, layout, tile, count, params, epoch);
      offset += count;
    }
  }
  return params.n_epochs - 1;
}

std::uint32_t run_compact_umap_csr_tail(MetalEmbeddingState& state,
    id<MTLBuffer> layout, id<MTLBuffer> cache, std::size_t cached,
    id<MTLBuffer> tile, std::size_t tile_edges, std::size_t tail_edges,
    const FastembedrUmapCompactTail& replay, const EmbedParams& params) {
  auto* target = static_cast<FastembedrUmapCompactEdge*>([tile contents]);
  for (std::uint32_t epoch = 1; epoch < params.n_epochs; ++epoch) {
    compact_umap_step(state, layout, cache, cached, params, epoch);
    fastembedr::metal_umap_csr_tiles(replay, target, tile_edges, tail_edges,
      [&](std::size_t count) {
        compact_umap_step(state, layout, tile, count, params, epoch);
      });
  }
  return params.n_epochs - 1;
}

// A reciprocal link supplies two positive updates to each endpoint.
// Guard a SIMD group's worth of updates due every epoch and unusually
// large rows spanning a full threadgroup of less frequent links.
// Earlier bounds on high degree and Q16 movement take precedence.
class MetalUmapHubMask {
 public:
  static std::size_t bytes(std::size_t n) {
    return (2 * n + (n + 31) / 32) * sizeof(std::uint32_t);
  }
  MetalUmapHubMask(void* contents, std::size_t n, std::size_t edges,
                   id<MTLComputePipelineState> pipeline,
                   std::size_t safety_limit)
      : bits_(static_cast<std::uint32_t*>(contents) + 2 * n),
        recurrent_((pipeline.threadExecutionWidth + 1) / 2),
        threshold_(std::max<std::size_t>(
          std::min<std::size_t>(bounded_threads(pipeline), safety_limit),
          2 * ((edges + n - 1) / n))) {
    std::fill_n(bits_, (n + 31) / 32, 0u);
  }
  void add(std::uint32_t head, float period) {
    if (head != previous_) {
      previous_ = head;
      run_ = strong_ = 0;
    }
    if (++run_ == threshold_ ||
        (period == 1.0f && ++strong_ == recurrent_)) {
      auto& word = bits_[head >> 5];
      const auto mask = 1u << (head & 31);
      count_ += (word & mask) == 0;
      word |= mask;
    }
  }
  std::size_t count() const { return count_; }
 private:
  std::size_t count_ = 0;
  std::uint32_t* bits_;
  std::size_t recurrent_, threshold_, run_ = 0, strong_ = 0;
  std::uint32_t previous_ = 0;
};

Rcpp::RObject metal_umap_compact_fit(SEXP offsets,
    const IntegerVector& neighbors, SEXP weights, SEXP init,
    const EmbedParams& params, double available, double process_limit) {
  const auto started = std::chrono::steady_clock::now();
  const int n = metal_matrix_dims(init, "initialization").first;
  const auto csr = resident_csr_view(offsets, neighbors, weights, n);
  const auto nnz = csr.edges;
  const bool wide = csr.wide_offsets != nullptr;
  // Validate the original doubles before any narrowing or unsigned cast.
  double previous_offset = 0.0;
  for (R_xlen_t row = 0; row <= n; ++row) {
    const double v = csr.wide_offsets ?
      csr.wide_offsets[row] : csr.narrow_offsets[row];
    if (!std::isfinite(v) || std::floor(v) != v ||
        v < previous_offset || v > static_cast<double>(nnz) ||
        (row == 0 && v != 0) || (row == n && v != static_cast<double>(nnz))) {
      Rcpp::stop("Invalid compact Metal UMAP CSR offsets.");
    }
    previous_offset = v;
  }
  const float threshold = params.max_weight / params.n_epochs;
  const int* ids = csr.neighbors;
  const auto active = [&](int row, std::uint64_t i, float value) {
    return ids[i] != row && value > 0 && value >= threshold;
  };
  std::size_t count = 0;
  float max_weight = 0;
  bool packed_heads = true;
  int previous = -1;
  for (int row = 0; row < n; ++row) {
    const auto last = csr.offset(row + 1);
    for (auto i = csr.offset(row); i < last; ++i) {
      const int tail = ids[i];
      const float w = csr.weight(i);
      if (tail < 0 || tail >= n || !std::isfinite(w) ||
          (wide && w < 0)) {
        Rcpp::stop("Invalid compact Metal UMAP edge.");
      }
      if (wide) max_weight = std::max(max_weight, w);
      if (!active(row, i, w)) continue;
      if ((count & 31u) != 0 && row - previous > 1) packed_heads = false;
      previous = row;
      ++count;
    }
  }
  if (wide && params.max_weight != max_weight)
    Rcpp::stop("Incorrect maximum weight for wide Metal UMAP.");
  if (count == 0) Rcpp::stop("No compact Metal UMAP edges are sampled.");

  MetalEmbeddingState& state = metal_embedding_state();
  using Buffer = std::unique_ptr<void, MetalBufferRelease>;
  const auto raw_bytes = count * sizeof(FastembedrUmapCompactEdge);
  const auto packed_bytes = ((count + 31) / 32) * kMetalHeadBlockBytes;
  packed_heads = packed_heads && packed_bytes < raw_bytes;
  const auto edge_bytes = packed_heads ? packed_bytes : raw_bytes;
  const auto layout_bytes = MetalUmapHubMask::bytes(n);
  const bool float_init = metal_is_float32_s4(init);
  double budget = 0;
  if (wide) {
    const auto allocated = state.device.currentAllocatedSize;
    const auto live = std::max<std::uint64_t>(
      metal_umap_live_process_bytes(), allocated);
    // The R result overlaps the shared Metal graph and layout during export.
    const double result = 2.0 * n * (float_init ? 4 : 8);
    const double room = process_limit > 0 ?
      std::min(available, process_limit - live) : available;
    const double reserve = std::max(64.0 * 1024 * 1024, room / 32);
    budget = std::min(room - result - reserve,
      0.7 * state.device.recommendedMaxWorkingSetSize - allocated);
    if (!std::isfinite(budget) || edge_bytes + layout_bytes > budget)
      return Rcpp::RObject(R_NilValue);
  }
  if (edge_bytes > state.device.maxBufferLength ||
      layout_bytes > state.device.maxBufferLength) {
    if (wide) return Rcpp::RObject(R_NilValue);
    Rcpp::stop("Compact Metal UMAP graph or layout exceeds device limits.");
  }
  id<MTLBuffer> graph = [state.device newBufferWithLength:edge_bytes
    options:MTLResourceStorageModeShared];
  Buffer graph_ptr(graph);
  id<MTLBuffer> layout = [state.device newBufferWithLength:layout_bytes
    options:MTLResourceStorageModeShared];
  Buffer layout_ptr(layout);
  if (wide && (graph == nil || layout == nil ||
      graph.allocatedSize + layout.allocatedSize > budget)) {
    return Rcpp::RObject(R_NilValue);
  }
  if (graph == nil || layout == nil) {
    Rcpp::stop("Unable to allocate compact Metal UMAP buffers.");
  }
  MetalUmapHubMask hubs([layout contents], n, nnz,
    state.umap_compact_edge_pipeline, wide ? 32 : n + std::size_t{1});
  auto* edge = static_cast<FastembedrUmapCompactEdge*>([graph contents]);
  auto* words = static_cast<std::uint32_t*>([graph contents]);
  std::size_t cursor = 0;
  std::uint32_t last_head = 0;
  for (int row = 0; row < n; ++row) {
    const auto last = csr.offset(row + 1);
    for (auto i = csr.offset(row); i < last; ++i) {
      const float w = csr.weight(i);
      if (!active(row, i, w)) continue;
      const auto head = static_cast<std::uint32_t>(row);
      const auto tail = static_cast<std::uint32_t>(ids[i]);
      const auto period = std::max(1.0f,
        params.max_weight / std::max(w, 1e-6f));
      hubs.add(head, period);
      if (!packed_heads) {
        edge[cursor++] = {head, tail, period};
        continue;
      }
      metal_pack_head(words, cursor++, {head, tail, period}, last_head);
    }
  }
  if (cursor != count) Rcpp::stop("Compact Metal UMAP edge count changed.");
  auto* coordinates = static_cast<std::int32_t*>([layout contents]);
  const int* init_bits = float_init ?
    INTEGER(Rcpp::S4(init).slot("Data")) : nullptr;
  const double* init_numeric = float_init ? nullptr : REAL(init);
  for (int col = 0; col < 2; ++col) {
    for (int row = 0; row < n; ++row) {
      const auto at = static_cast<std::size_t>(col) * n + row;
      const float v = float_init ? metal_int_bits_to_float(init_bits[at]) :
        static_cast<float>(init_numeric[at]);
      if (!std::isfinite(v)) Rcpp::stop("Nonfinite Metal UMAP coordinates.");
      coordinates[static_cast<std::size_t>(row) * 2 + col] =
        static_cast<std::int32_t>(
          std::clamp(v * 65536.0f, -2140000000.0f, 2140000000.0f));
    }
  }
  const auto device_started = std::chrono::steady_clock::now();
  metal_umap_compact_epochs(state, layout, graph, count, params,
    packed_heads, hubs.count() > 0);
  const auto done = std::chrono::steady_clock::now();
  auto out = metal_umap_layout(n, 2, float_init, [&](int row, int col) {
    return coordinates[static_cast<std::size_t>(row) * 2 + col] / 65536.0f;
  });
  out.attr("metal_optimizer") = "compact_edges_atomic_head_aggregated";
  out.attr("metal_graph_input") = "resident_compact_edges";
  out.attr("metal_head_encoding") = packed_heads ? "base_mask32" : "uint32";
  out.attr("metal_guarded_vertices") = static_cast<double>(hubs.count());
  if (wide || hubs.count()) {
    out.attr("metal_active_edges") = static_cast<double>(count);
    out.attr("metal_hub_guard") = hubs.count() ? "stale_step_cas" : "none";
  }
  out.attr("metal_active_edge_bytes") = static_cast<double>(edge_bytes);
  out.attr("metal_truncated_edges") = 0;
  out.attr("metal_allocated_bytes_observed") =
    static_cast<double>(graph.allocatedSize + layout.allocatedSize);
  out.attr("metal_optimizer_seconds") = NumericVector::create(
    Rcpp::Named("prepare") =
      std::chrono::duration<double>(device_started - started).count(),
    Rcpp::Named("device_epochs") =
      std::chrono::duration<double>(done - device_started).count());
  return out;
}

}  // namespace

FastembedrUmapCompactResult fastembedr_massive_umap_metal_compact(
    int n, int epochs, int negatives, double learning_rate,
    double a, double b, double repulsion, int seed, std::uint64_t edge_bound,
    bool contiguous, double memory_limit, double process_limit,
    double host_workspace,
    const std::string& output,
    const FastembedrUmapCompactFill& fill,
    const FastembedrUmapCompactTail& replay_tail,
    const std::function<void(std::int32_t*)>& initialize,
    const std::function<std::uint64_t(const std::int32_t*)>& finish) {
  using Clock = std::chrono::steady_clock;
  const auto started = Clock::now();
  @autoreleasepool {
    auto& state = metal_embedding_state();
    if (edge_bound == 0 ||
        edge_bound > std::numeric_limits<std::size_t>::max() /
          sizeof(FastembedrUmapCompactEdge)) {
      Rcpp::stop("Invalid graph size for compact Metal UMAP.");
    }
    constexpr auto stride = sizeof(FastembedrUmapCompactEdge);
    const auto layout_bytes = MetalUmapHubMask::bytes(n);
    const auto device_allocated = state.device.currentAllocatedSize;
    const auto live = std::max<std::uint64_t>(metal_umap_live_process_bytes(),
      device_allocated);
    const auto reserve = std::max(64.0 * 1024 * 1024, memory_limit / 32);
    const double host_budget = process_limit > 0
      ? std::min(memory_limit, process_limit - live) : memory_limit;
    const double budget = std::min(host_budget - host_workspace - reserve,
      0.7 * state.device.recommendedMaxWorkingSetSize - device_allocated);
    if (!std::isfinite(budget) || budget <= layout_bytes ||
        layout_bytes > state.device.maxBufferLength) {
      Rcpp::stop("Metal UMAP coordinates do not fit under the memory cap.");
    }
    CompactUmapBuffer coords([state.device newBufferWithLength:layout_bytes
      options:MTLResourceStorageModeShared]);
    if (!coords || coords.get().allocatedSize >= budget) {
      Rcpp::stop("Cannot fit Metal UMAP coordinates under the memory cap.");
    }
    const auto edge_budget = static_cast<std::size_t>(budget) -
      coords.get().allocatedSize;
    auto cache_edges = static_cast<std::size_t>(edge_bound);
    CompactUmapBuffer cache, tile;
    if (edge_bound <= edge_budget / stride &&
        edge_bound <= state.device.maxBufferLength / stride) {
      cache = compact_umap_buffer(state, stride, cache_edges, edge_budget);
      if (cache_edges != edge_bound) cache.reset();
    }
    bool packed_heads = false;
    if (contiguous && !cache) {
      // Avoid a spilled suffix only if every possible active edge fits.
      const auto needed = static_cast<std::size_t>((edge_bound + 31) / 32);
      auto blocks = needed;
      if (needed <= edge_budget / kMetalHeadBlockBytes &&
          needed <= state.device.maxBufferLength / kMetalHeadBlockBytes) {
        cache = compact_umap_buffer(state, kMetalHeadBlockBytes,
          blocks, edge_budget);
        if (blocks != needed) cache.reset();
        packed_heads = cache != nullptr;
        if (packed_heads) cache_edges = edge_bound;
      }
    }
    std::uint32_t last_head = 0;
    std::size_t tile_edges = 0;
    if (!cache) {
      tile_edges = std::min<std::size_t>(1u << 22,
        std::max<std::size_t>(1, edge_budget / (8 * stride)));
      tile = compact_umap_buffer(state, stride, tile_edges, edge_budget);
      if (!tile) Rcpp::stop("Cannot fit a Metal UMAP edge tile under the cap.");
      const auto room = edge_budget - tile.get().allocatedSize;
      const auto spill_room = std::min<std::size_t>(384u * 1024 * 1024,
        room / 8);
      cache_edges = edge_bound;
      cache = compact_umap_buffer(state, stride, cache_edges,
                                  room - spill_room);
    }
    const auto peak_buffer_bytes = [coords.get() allocatedSize] +
      [cache.get() allocatedSize] + [tile.get() allocatedSize];
    bool stream_csr_tail = false;
    if (edge_bound > cache_edges) {
      auto folder = std::filesystem::path(output).parent_path();
      if (folder.empty()) folder = ".";
      const auto bytes = (edge_bound - cache_edges) * stride;
      const auto available = std::filesystem::space(folder).available;
      if (available < layout_bytes)
        Rcpp::stop("Insufficient disk space for the Metal UMAP layout.");
      stream_csr_tail = available - layout_bytes < bytes;
    }
    // On the Q16 grid, allow for both reciprocal positive updates and
    // the negative samples at the largest admitted initial coordinate.
    const double moves = 4. * learning_rate * (2. + negatives);
    const auto unsafe = 1 + static_cast<std::size_t>(
      std::min<double>(n, (32768. - 16000.) / moves));
    MetalUmapHubMask hubs([coords.get() contents], n, edge_bound,
      state.umap_compact_edge_pipeline, std::max<std::size_t>(32, unsafe));
    std::size_t cached = 0, spilled = 0;
    MetalUmapSpill spill(nullptr, &std::fclose);
    const auto append = [&](const FastembedrUmapCompactEdge* edges,
                            std::size_t count) {
      if (count > edge_bound - cached - spilled)
        Rcpp::stop("Metal UMAP active edges exceed the graph size.");
      for (std::size_t j = 0; j < count; ++j)
        hubs.add(edges[j].head, edges[j].period);
      const auto keep = std::min(count, cache_edges - cached);
      if (packed_heads) {
        auto* words = static_cast<std::uint32_t*>([cache.get() contents]);
        for (std::size_t j = 0; j < keep; ++j)
          metal_pack_head(words, cached + j, edges[j], last_head);
      } else if (keep > 0) {
        auto* destination =
          static_cast<FastembedrUmapCompactEdge*>([cache.get() contents]);
        std::copy_n(edges, keep, destination + cached);
      }
      cached += keep;
      if (keep == count) return;
      if (!stream_csr_tail) {
        if (!spill) spill = open_umap_spill(output);
        if (std::fwrite(edges + keep, stride, count - keep,
            spill.get()) != count - keep)
          Rcpp::stop("Cannot write Metal UMAP edge scratch.");
      }
      spilled += count - keep;
    };
    fill(stream_csr_tail ? cache_edges : edge_bound, append);
    if (cached + spilled == 0)
      Rcpp::stop("Compact Metal UMAP has no active edges.");
    if (spill && std::fflush(spill.get()) != 0)
      Rcpp::stop("Could not flush Metal UMAP edge scratch.");
    if (!spilled) tile.reset();
    auto* fixed = static_cast<std::int32_t*>([coords.get() contents]);
    initialize(fixed);
    const EmbedParams params{static_cast<std::uint32_t>(n), 0u,
      static_cast<std::uint32_t>(epochs), static_cast<std::uint32_t>(negatives),
      kObjectiveUmap, static_cast<std::uint32_t>(seed),
      static_cast<float>(learning_rate), static_cast<float>(a),
      static_cast<float>(b), 1.0f, static_cast<float>(repulsion)};
    const auto ready = Clock::now();
    std::uint32_t completed;
    if (!spilled) {
      completed = metal_umap_compact_epochs(state, coords.get(), cache.get(),
        cached, params, packed_heads, hubs.count() > 0);
    } else if (stream_csr_tail) {
      completed = run_compact_umap_csr_tail(state, coords.get(), cache.get(),
        cached, tile.get(), tile_edges, spilled, replay_tail, params);
    } else {
      completed = run_compact_umap_spill(state, coords.get(), cache.get(),
        cached, tile.get(), tile_edges, spill.get(), spilled, params);
    }
    const auto done = Clock::now();
    tile.reset();
    cache.reset();
    const auto changed = finish(fixed);
    return {peak_buffer_bytes,
      std::chrono::duration<double>(ready - started).count(),
      std::chrono::duration<double>(done - ready).count(),
      cached + spilled, changed, completed, cached,
      stream_csr_tail ? 0 : spilled * stride, stream_csr_tail ? spilled : 0,
      live, static_cast<std::uint64_t>(budget), packed_heads, hubs.count()};
  }
}

SEXP knn_embed_metal_csr_impl(SEXP offsets,
                                       IntegerVector csr_neighbors,
                                       SEXP csr_weights,
                                       SEXP init_input,
                                       int n_epochs,
                                       int negative_sample_rate,
                                       double learning_rate,
                                       double min_dist,
                                       double max_weight_input,
                                       double repulsion_strength,
                                       int seed,
                                       int sampler_mode,
                                       int start_epoch,
                                       int total_epochs,
                                       double available,
                                       double process_limit) {
  const auto dims = metal_matrix_dims(init_input, "initialization");
  const int n = dims.first;
  const int n_components = dims.second;
  if (n < 1 || (n_components != 2 && n_components != 3)) {
    Rcpp::stop("Metal CSR embedding requires a 2D or 3D initialization.");
  }
  if (n_epochs < 1) Rcpp::stop("n_epochs must be positive");
  if (total_epochs < 0) total_epochs = n_epochs;
  if (start_epoch < 0 || total_epochs < n_epochs ||
      start_epoch > total_epochs - n_epochs) {
    Rcpp::stop("Invalid resumed Metal UMAP epoch range.");
  }
  if (negative_sample_rate < 0) Rcpp::stop("negative_sample_rate must be non-negative");
  if (learning_rate <= 0.0) Rcpp::stop("learning_rate must be positive");
  if (min_dist < 0.0) Rcpp::stop("min_dist must be non-negative");
  if (repulsion_strength <= 0.0) Rcpp::stop("repulsion_strength must be positive");

  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();

    if (sampler_mode == 3) {
      if (n_components != 2 || start_epoch != 0 || total_epochs != n_epochs ||
          !std::isfinite(max_weight_input) || max_weight_input <= 0.0) {
        Rcpp::stop("Compact Metal UMAP requires a full 2D epoch schedule.");
      }
      const auto ab = find_ab_params(1.0, min_dist);
      const EmbedParams params{
        static_cast<std::uint32_t>(n), 0u,
        static_cast<std::uint32_t>(n_epochs),
        static_cast<std::uint32_t>(negative_sample_rate), kObjectiveUmap,
        static_cast<std::uint32_t>(seed), static_cast<float>(learning_rate),
        static_cast<float>(ab.first), static_cast<float>(ab.second),
        static_cast<float>(max_weight_input),
        static_cast<float>(repulsion_strength)};
      return metal_umap_compact_fit(offsets, csr_neighbors,
        csr_weights, init_input, params, available, process_limit);
    }
    if (sampler_mode < 0 || sampler_mode > 2) {
      Rcpp::stop("Metal UMAP sampler mode must be between 0 and 3.");
    }
    const NumericMatrix init(init_input);
    const bool snapshot_sampler = sampler_mode == 2;
    const bool clean_sampler = sampler_mode != 0;
    std::vector<std::int32_t> neighbors;
    std::vector<float> csr_weight_values = metal_copy_float_vector(csr_weights, "CSR weights");
    std::vector<float> weights;
    float max_weight = 0.0f;
    int truncated_edges = 0;
    pack_umap_csr_for_metal(
      IntegerVector(offsets),
      csr_neighbors,
      csr_weight_values,
      n,
      total_epochs,
      max_weight_input,
      neighbors,
      weights,
      max_weight,
      truncated_edges
    );

    const int k = static_cast<int>(neighbors.size() / static_cast<std::size_t>(n));
    std::vector<float> current =
      metal_copy_float_matrix_row_major(init, "initialization");
    const auto ab = find_ab_params(1.0, min_dist);
    std::vector<float> epochs_per_sample;
    if (!clean_sampler) {
      epochs_per_sample.resize(weights.size(), 0.0f);
      for (std::size_t i = 0; i < weights.size(); ++i) {
        const float w = weights[i];
        epochs_per_sample[i] = w > 0.0f ? max_weight / std::max(w, 1.0e-6f) : 0.0f;
      }
    }

    EmbedParams params{
      static_cast<std::uint32_t>(n),
      static_cast<std::uint32_t>(k),
      static_cast<std::uint32_t>(total_epochs),
      static_cast<std::uint32_t>(negative_sample_rate),
      kObjectiveUmap,
      static_cast<std::uint32_t>(seed),
      static_cast<float>(learning_rate),
      static_cast<float>(ab.first),
      static_cast<float>(ab.second),
      max_weight,
      static_cast<float>(repulsion_strength)
    };

    std::vector<std::int32_t> fixed_layout(current.size());
    constexpr float fixed_scale = 65536.0f;
    for (std::size_t i = 0; i < current.size(); ++i) {
      const float value = std::max(-2140000000.0f, std::min(2140000000.0f, current[i] * fixed_scale));
      fixed_layout[i] = static_cast<std::int32_t>(value);
    }

    id<MTLBuffer> fixed_layout_buffer = [state.device newBufferWithBytes:fixed_layout.data()
                                                                  length:fixed_layout.size() * sizeof(std::int32_t)
                                                                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> delta_buffer = snapshot_sampler ?
      [state.device newBufferWithLength:fixed_layout.size() * sizeof(std::int32_t)
                                options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> neighbors_buffer = [state.device newBufferWithBytes:neighbors.data()
                                                               length:neighbors.size() * sizeof(std::int32_t)
                                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> weights_buffer = [state.device newBufferWithBytes:weights.data()
                                                             length:weights.size() * sizeof(float)
                                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> epochs_buffer = clean_sampler ? nil :
      [state.device newBufferWithBytes:epochs_per_sample.data()
                                length:epochs_per_sample.size() * sizeof(float)
                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> schedule_buffer = clean_sampler ? weights_buffer : epochs_buffer;
    id<MTLBuffer> params_buffer = [state.device newBufferWithBytes:&params
                                                            length:sizeof(EmbedParams)
                                                           options:MTLResourceStorageModeShared];
    if (fixed_layout_buffer == nil || neighbors_buffer == nil ||
        weights_buffer == nil || schedule_buffer == nil || params_buffer == nil ||
        (snapshot_sampler && delta_buffer == nil)) {
      Rcpp::stop("Failed to allocate Metal CSR embedding buffers.");
    }

    const char* metal_optimizer = snapshot_sampler ?
      "clean_snapshot_atomic_delta" :
      (clean_sampler ? "clean_atomic_inplace" : "atomic_inplace");
    const MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n), 1, 1);
    const std::uint32_t epochs_per_command = kMetalEmbeddingEpochsPerCommand;

    id<MTLComputePipelineState> selected_pipeline =
      snapshot_sampler ? state.embed_clean_snapshot_pipeline :
      n_components == 3 ?
        (clean_sampler ? state.embed_clean_atomic_3d_pipeline :
                         state.embed_atomic_3d_pipeline) :
        (clean_sampler ? state.embed_clean_atomic_inplace_pipeline :
                         state.embed_atomic_inplace_pipeline);
    const NSUInteger embed_threads = bounded_threads(selected_pipeline);
    const MTLSize embed_threadgroup_size = MTLSizeMake(embed_threads, 1, 1);
    const std::uint32_t final_epoch =
      static_cast<std::uint32_t>(start_epoch + n_epochs);
    for (std::uint32_t epoch0 = start_epoch;
         epoch0 < final_epoch; epoch0 += epochs_per_command) {
      id<MTLCommandBuffer> command_buffer = [state.queue commandBuffer];
      const std::uint32_t epoch_end = std::min<std::uint32_t>(
        final_epoch,
        epoch0 + epochs_per_command
      );
      for (std::uint32_t epoch = epoch0; epoch < epoch_end; ++epoch) {
        if (snapshot_sampler) {
          id<MTLBlitCommandEncoder> clear = [command_buffer blitCommandEncoder];
          [clear fillBuffer:delta_buffer
                    range:NSMakeRange(0, fixed_layout.size() * sizeof(std::int32_t))
                    value:0];
          [clear endEncoding];
        }
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        [encoder setComputePipelineState:selected_pipeline];
        [encoder setBuffer:fixed_layout_buffer offset:0 atIndex:0];
        [encoder setBuffer:snapshot_sampler ? delta_buffer : neighbors_buffer
                    offset:0 atIndex:1];
        [encoder setBuffer:snapshot_sampler ? neighbors_buffer : weights_buffer
                    offset:0 atIndex:2];
        [encoder setBuffer:snapshot_sampler ? weights_buffer : schedule_buffer
                    offset:0 atIndex:3];
        [encoder setBuffer:params_buffer offset:0 atIndex:4];
        [encoder setBytes:&epoch length:sizeof(std::uint32_t) atIndex:5];
        if (snapshot_sampler) {
          const std::uint32_t components_u =
            static_cast<std::uint32_t>(n_components);
          [encoder setBytes:&components_u length:sizeof(std::uint32_t) atIndex:6];
        }
        [encoder dispatchThreads:grid_size threadsPerThreadgroup:embed_threadgroup_size];
        [encoder endEncoding];
        if (snapshot_sampler) {
          const std::uint32_t n_values =
            static_cast<std::uint32_t>(fixed_layout.size());
          id<MTLComputeCommandEncoder> apply =
            [command_buffer computeCommandEncoder];
          [apply setComputePipelineState:state.embed_apply_delta_pipeline];
          [apply setBuffer:fixed_layout_buffer offset:0 atIndex:0];
          [apply setBuffer:delta_buffer offset:0 atIndex:1];
          [apply setBytes:&n_values length:sizeof(std::uint32_t) atIndex:2];
          dispatch_rows(apply, state.embed_apply_delta_pipeline,
                        static_cast<int>(n_values));
          [apply endEncoding];
        }
      }
      [command_buffer commit];
      [command_buffer waitUntilCompleted];
      if (command_buffer.status == MTLCommandBufferStatusError) {
        Rcpp::stop("Metal CSR atomic in-place embedding command failed: %s", ns_error_message(command_buffer.error).c_str());
      }
    }

    std::memcpy(fixed_layout.data(), [fixed_layout_buffer contents], fixed_layout.size() * sizeof(std::int32_t));
    constexpr float inv_fixed_scale = 1.0f / 65536.0f;
    for (std::size_t i = 0; i < current.size(); ++i) {
      current[i] = static_cast<float>(fixed_layout[i]) * inv_fixed_scale;
    }

    NumericMatrix out(n, n_components);
    for (int i = 0; i < n; ++i) {
      for (int dim = 0; dim < n_components; ++dim) {
        out(i, dim) = static_cast<double>(
          current[static_cast<std::size_t>(i) * n_components + dim]
        );
      }
    }
    out.attr("metal_epoch_schedule") = clean_sampler ?
      "bernoulli_weight_sampling" : "precomputed_epochs_per_sample";
    out.attr("metal_optimizer") = metal_optimizer;
    out.attr("metal_graph_input") = "cpu_csr_fuzzy_graph";
    out.attr("metal_csr_width") = k;
    out.attr("metal_truncated_edges") = truncated_edges;
    out.attr("metal_allocated_bytes_observed") =
      static_cast<double>(state.device.currentAllocatedSize);
    [fixed_layout_buffer release];
    if (delta_buffer != nil) [delta_buffer release];
    [neighbors_buffer release];
    [weights_buffer release];
    if (epochs_buffer != nil) [epochs_buffer release];
    [params_buffer release];
    return out;
  }
}

NumericMatrix knn_umap_refine_rows_metal_impl(IntegerMatrix indices,
                                              SEXP distances,
                                              IntegerVector row_ids,
                                              NumericMatrix init_embedding,
                                              int n_epochs,
                                              double min_dist,
                                              int negative_sample_rate,
                                              double learning_rate,
                                              double repulsion_strength,
                                              int seed) {
  const std::pair<int, int> distance_dims = metal_matrix_dims(
    distances, "projection distances"
  );
  if (indices.nrow() != distance_dims.first || indices.ncol() != distance_dims.second) {
    Rcpp::stop("indices and distances must have the same dimensions");
  }
  if (row_ids.size() != indices.nrow()) {
    Rcpp::stop("row_ids length must match the number of KNN rows");
  }
  const int n_components = init_embedding.ncol();
  if (n_components != 2 && n_components != 3) {
    Rcpp::stop("Metal UMAP landmark refinement requires a 2D or 3D layout.");
  }
  if (n_epochs < 1) Rcpp::stop("n_epochs must be positive");
  if (min_dist < 0.0) Rcpp::stop("min_dist must be non-negative");
  if (negative_sample_rate < 0) Rcpp::stop("negative_sample_rate must be non-negative");
  if (learning_rate <= 0.0) Rcpp::stop("learning_rate must be positive");
  if (repulsion_strength <= 0.0) Rcpp::stop("repulsion_strength must be positive");

  const int n = init_embedding.nrow();
  const int m = indices.nrow();
  const int k = indices.ncol();
  if (n < 2) Rcpp::stop("init_embedding must have at least two rows");
  if (m < 1) return Rcpp::clone(init_embedding);
  if (k < 1) Rcpp::stop("indices must have at least one neighbor column");
  if (k > kMaxMetalNeighbors) {
    Rcpp::stop("Metal UMAP landmark refinement currently supports at most %d neighbors.", kMaxMetalNeighbors);
  }

  std::vector<std::int32_t> rows(static_cast<std::size_t>(m));
  std::vector<std::uint8_t> update_mask(static_cast<std::size_t>(n), 0u);
  for (int i = 0; i < m; ++i) {
    const int row = row_ids[i] - 1;
    if (row < 0 || row >= n) Rcpp::stop("row_ids must contain 1-based row indices");
    rows[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(row);
    update_mask[static_cast<std::size_t>(row)] = 1u;
  }

  int min_idx = std::numeric_limits<int>::max();
  int max_idx = std::numeric_limits<int>::min();
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < k; ++j) {
      const int idx = indices(i, j);
      min_idx = std::min(min_idx, idx);
      max_idx = std::max(max_idx, idx);
    }
  }
  const int index_offset = (min_idx >= 1 && max_idx <= n) ? 1 : 0;

  std::vector<std::int32_t> neighbors(static_cast<std::size_t>(m) * static_cast<std::size_t>(k));
  std::vector<float> column_major_distances = metal_copy_float_vector(
    distances, "projection distances"
  );
  std::vector<float> distance_values(neighbors.size(), std::numeric_limits<float>::infinity());
  long double distance_sum = 0.0L;
  std::size_t distance_count = 0u;
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < k; ++j) {
      const std::size_t pos =
        static_cast<std::size_t>(i) * static_cast<std::size_t>(k) +
        static_cast<std::size_t>(j);
      const int nb = indices(i, j) - index_offset;
      neighbors[pos] = (nb >= 0 && nb < n) ? static_cast<std::int32_t>(nb) : -1;
      const float d = column_major_distances[
        static_cast<std::size_t>(j) * m + i
      ];
      if (std::isfinite(d)) {
        distance_values[pos] = static_cast<float>(d);
        if (d >= 0.0) {
          distance_sum += static_cast<long double>(d);
          ++distance_count;
        }
      }
    }
  }
  const float global_mean = distance_count > 0u ?
    static_cast<float>(distance_sum / static_cast<long double>(distance_count)) :
    1.0f;

  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();

    std::vector<float> current = metal_copy_float_matrix_row_major(
      init_embedding, "initialization");
    std::vector<std::int32_t> fixed_layout(current.size());
    constexpr float fixed_scale = 65536.0f;
    for (std::size_t i = 0; i < current.size(); ++i) {
      const float value = std::max(-2140000000.0f, std::min(2140000000.0f, current[i] * fixed_scale));
      fixed_layout[i] = static_cast<std::int32_t>(value);
    }

    std::vector<float> weights(neighbors.size(), 0.0f);
    std::vector<float> epochs_per_sample(neighbors.size(), 0.0f);
    const auto ab = find_ab_params(1.0, min_dist);
    EmbedParams embed_params{
      static_cast<std::uint32_t>(n),
      static_cast<std::uint32_t>(k),
      static_cast<std::uint32_t>(n_epochs),
      static_cast<std::uint32_t>(negative_sample_rate),
      kObjectiveUmap,
      static_cast<std::uint32_t>(seed),
      static_cast<float>(learning_rate),
      static_cast<float>(ab.first),
      static_cast<float>(ab.second),
      1.0f,
      static_cast<float>(repulsion_strength)
    };
    RefinePrepareParams prepare_params{
      static_cast<std::uint32_t>(n),
      static_cast<std::uint32_t>(m),
      static_cast<std::uint32_t>(k),
      static_cast<std::uint32_t>(n_epochs),
      global_mean
    };
    const std::uint32_t n_rows_u = static_cast<std::uint32_t>(m);

    id<MTLBuffer> layout_buffer = [state.device newBufferWithBytes:fixed_layout.data()
                                                            length:fixed_layout.size() * sizeof(std::int32_t)
                                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> row_buffer = [state.device newBufferWithBytes:rows.data()
                                                         length:rows.size() * sizeof(std::int32_t)
                                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> neighbor_buffer = [state.device newBufferWithBytes:neighbors.data()
                                                              length:neighbors.size() * sizeof(std::int32_t)
                                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> distance_buffer = [state.device newBufferWithBytes:distance_values.data()
                                                              length:distance_values.size() * sizeof(float)
                                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> weight_buffer = [state.device newBufferWithBytes:weights.data()
                                                            length:weights.size() * sizeof(float)
                                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> epoch_buffer = [state.device newBufferWithBytes:epochs_per_sample.data()
                                                           length:epochs_per_sample.size() * sizeof(float)
                                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> mask_buffer = [state.device newBufferWithBytes:update_mask.data()
                                                          length:update_mask.size() * sizeof(std::uint8_t)
                                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> embed_params_buffer = [state.device newBufferWithBytes:&embed_params
                                                                  length:sizeof(EmbedParams)
                                                                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> prepare_params_buffer = [state.device newBufferWithBytes:&prepare_params
                                                                    length:sizeof(RefinePrepareParams)
                                                                   options:MTLResourceStorageModeShared];
    if (layout_buffer == nil || row_buffer == nil || neighbor_buffer == nil ||
        distance_buffer == nil || weight_buffer == nil || epoch_buffer == nil ||
        mask_buffer == nil || embed_params_buffer == nil || prepare_params_buffer == nil) {
      Rcpp::stop("Failed to allocate Metal UMAP landmark refinement buffers.");
    }

    {
      id<MTLCommandBuffer> command_buffer = [state.queue commandBuffer];
      id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
      [encoder setComputePipelineState:state.refine_prepare_pipeline];
      [encoder setBuffer:row_buffer offset:0 atIndex:0];
      [encoder setBuffer:neighbor_buffer offset:0 atIndex:1];
      [encoder setBuffer:distance_buffer offset:0 atIndex:2];
      [encoder setBuffer:weight_buffer offset:0 atIndex:3];
      [encoder setBuffer:epoch_buffer offset:0 atIndex:4];
      [encoder setBuffer:prepare_params_buffer offset:0 atIndex:5];
      dispatch_rows(encoder, state.refine_prepare_pipeline, m);
      [encoder endEncoding];
      wait_for_command(command_buffer, "Metal UMAP landmark refinement preparation");
    }

    id<MTLComputePipelineState> refine_pipeline =
      n_components == 3 ? state.refine_rows_3d_pipeline :
      state.refine_rows_pipeline;
    const NSUInteger refine_threads = bounded_threads(refine_pipeline);
    const MTLSize refine_grid = MTLSizeMake(static_cast<NSUInteger>(m), 1, 1);
    const MTLSize refine_threadgroup = MTLSizeMake(refine_threads, 1, 1);
    const std::uint32_t epochs_per_command = kMetalEmbeddingEpochsPerCommand;
    for (std::uint32_t epoch0 = 0; epoch0 < static_cast<std::uint32_t>(n_epochs); epoch0 += epochs_per_command) {
      id<MTLCommandBuffer> command_buffer = [state.queue commandBuffer];
      const std::uint32_t epoch_end = std::min<std::uint32_t>(
        static_cast<std::uint32_t>(n_epochs),
        epoch0 + epochs_per_command
      );
      for (std::uint32_t epoch = epoch0; epoch < epoch_end; ++epoch) {
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        [encoder setComputePipelineState:refine_pipeline];
        [encoder setBuffer:layout_buffer offset:0 atIndex:0];
        [encoder setBuffer:row_buffer offset:0 atIndex:1];
        [encoder setBuffer:neighbor_buffer offset:0 atIndex:2];
        [encoder setBuffer:weight_buffer offset:0 atIndex:3];
        [encoder setBuffer:epoch_buffer offset:0 atIndex:4];
        [encoder setBuffer:embed_params_buffer offset:0 atIndex:5];
        [encoder setBytes:&n_rows_u length:sizeof(std::uint32_t) atIndex:6];
        [encoder setBytes:&epoch length:sizeof(std::uint32_t) atIndex:7];
        [encoder setBuffer:mask_buffer offset:0 atIndex:8];
        [encoder dispatchThreads:refine_grid threadsPerThreadgroup:refine_threadgroup];
        [encoder endEncoding];
      }
      [command_buffer commit];
      [command_buffer waitUntilCompleted];
      if (command_buffer.status == MTLCommandBufferStatusError) {
        Rcpp::stop(
          "Metal UMAP landmark refinement command failed: %s",
          ns_error_message(command_buffer.error).c_str()
        );
      }
    }

    std::memcpy(fixed_layout.data(), [layout_buffer contents], fixed_layout.size() * sizeof(std::int32_t));
    constexpr float inv_fixed_scale = 1.0f / 65536.0f;
    NumericMatrix out(n, n_components);
    for (int i = 0; i < n; ++i) {
      const std::size_t base =
        static_cast<std::size_t>(i) * n_components;
      for (int dim = 0; dim < n_components; ++dim) {
        out(i, dim) = static_cast<double>(
          fixed_layout[base + dim]) * inv_fixed_scale;
      }
    }
    out.attr("metal_refinement") = "landmark_rows_atomic_inplace";
    out.attr("metal_refinement_weight_prep") = "smooth_knn_dist_rows";
    out.attr("metal_refinement_rows") = m;
    out.attr("metal_refinement_neighbors") = k;

    [layout_buffer release];
    [row_buffer release];
    [neighbor_buffer release];
    [distance_buffer release];
    [weight_buffer release];
    [epoch_buffer release];
    [mask_buffer release];
    [embed_params_buffer release];
    [prepare_params_buffer release];
    return out;
  }
}

struct MassiveMetalUmapContext {
  id<MTLBuffer> layout;
  metal_umap_delta::Slots<std::uint32_t> slots32;
  metal_umap_delta::Slots<std::uint64_t> slots64;
  EmbedParams params;
  FastembedrMetalUmapShape shape;
  int dimensions;
  std::uint64_t resident_buffer_bytes;
  std::uint64_t peak_buffer_bytes;
  std::uint64_t capped_bytes, resident_allocated_bytes;
};

static void validate_massive_metal_umap_device_layout(
    id<MTLDevice> device, std::uint64_t bytes) {
  if (device == nil) Rcpp::stop("No Metal device is available.");
  if (!fastembedr_metal_umap_device_layout_fits(bytes, device.maxBufferLength,
      device.recommendedMaxWorkingSetSize)) {
    Rcpp::stop("Metal UMAP layout exceeds device shared memory.");
  }
}

void fastembedr_massive_umap_metal_validate_device_layout(
    std::uint64_t bytes) {
  @autoreleasepool {
    validate_massive_metal_umap_device_layout(
      MTLCreateSystemDefaultDevice(), bytes);
  }
}

void* fastembedr_massive_umap_metal_create_streamed(
    const MetalUmapLayoutReader& read, std::uint64_t vertices,
    int dimensions, int block_rows, int epochs, int negatives,
    double learning_rate, double a, double b, double repulsion,
    int seed, std::uint32_t endpoint_bytes) {
  if (!read || block_rows < 1) {
    Rcpp::stop("Invalid full-graph Metal UMAP layout reader.");
  }
  constexpr std::uint64_t visit_mask = (1ull << 27) - 1;
  if (epochs < 1 || negatives < 0 ||
      static_cast<std::uint64_t>(epochs) * negatives > visit_mask) {
    Rcpp::stop("Metal UMAP negative visits exceed the checked encoding.");
  }
  const auto shape =
    fastembedr_metal_umap_shape(vertices, dimensions, endpoint_bytes);
  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();
    const auto bytes = static_cast<std::size_t>(shape.bytes);
    validate_massive_metal_umap_device_layout(state.device, bytes);
    if (shape.wide_coordinates) {
      const auto slot = shape.endpoint_bytes == 8 ? 1 : 0;
      if (state.massive_umap_snapshot_wide[slot] == nil)
        state.massive_umap_snapshot_wide[slot] = make_pipeline(state,
          slot ? "massive_umap_batch_snapshot_u64" :
                 "massive_umap_batch_snapshot_u32");
      if (state.massive_umap_apply_wide[slot] == nil)
        state.massive_umap_apply_wide[slot] = make_pipeline(state,
          slot ? "massive_umap_apply_batch_delta_u64" :
                 "massive_umap_apply_batch_delta_u32");
    }
    std::unique_ptr<MassiveMetalUmapContext, decltype(
      &fastembedr_massive_umap_metal_destroy)> context(
      new MassiveMetalUmapContext{}, fastembedr_massive_umap_metal_destroy);
    context->layout = [state.device newBufferWithLength:bytes
      options:MTLResourceStorageModeShared];
    if (context->layout == nil) {
      Rcpp::stop("Metal UMAP fixed layout allocation failed.");
    }
    auto* fixed = static_cast<std::int32_t*>([context->layout contents]);
    const auto block = std::min<std::uint64_t>(vertices, block_rows);
    std::vector<float> buffer(static_cast<std::size_t>(block) * dimensions);
    for (std::uint64_t row = 0; row < vertices;) {
      const auto count = std::min(block, vertices - row);
      read(row, count, buffer.data());
      for (std::size_t i = 0; i < count * dimensions; ++i) {
        if (!std::isfinite(buffer[i]) || std::abs(buffer[i]) > 16000.0f) {
          Rcpp::stop("Metal UMAP initialization is nonfinite or too large.");
        }
        fixed[row * dimensions + i] =
          static_cast<std::int32_t>(buffer[i] * 65536.0f);
      }
      row += count;
      Rcpp::checkUserInterrupt();
    }
    context->dimensions = dimensions;
    context->shape = shape;
    context->resident_buffer_bytes = [context->layout length];
    context->peak_buffer_bytes = context->resident_buffer_bytes;
    context->params = EmbedParams{
      vertices <= UINT32_MAX ? static_cast<std::uint32_t>(vertices) : 0u, 1u,
      static_cast<std::uint32_t>(epochs),
      static_cast<std::uint32_t>(negatives), kObjectiveUmap,
      static_cast<std::uint32_t>(seed),
      static_cast<float>(learning_rate), static_cast<float>(a),
      static_cast<float>(b), 1.0f, static_cast<float>(repulsion)};
    return context.release();
  }
}

extern "C" void* fastembedr_massive_umap_metal_create(
    const float* init, std::uint64_t vertices, int dimensions, int epochs,
    int negatives, double learning_rate, double a, double b,
    double repulsion, int seed, std::uint32_t endpoint_bytes) {
  if (!init) Rcpp::stop("Full-graph Metal UMAP needs a 2D or 3D layout.");
  return fastembedr_massive_umap_metal_create_streamed(
    [&](std::uint64_t row, std::uint64_t count, float* output) {
      std::copy_n(init + row * dimensions, count * dimensions, output);
    },
    vertices, dimensions, 8192, epochs, negatives, learning_rate, a, b,
    repulsion, seed, endpoint_bytes);
}

extern "C" void fastembedr_massive_umap_metal_set_budget(
    void* raw, std::uint64_t bytes) {
  auto* context = static_cast<MassiveMetalUmapContext*>(raw);
  if (!context || !bytes)
    Rcpp::stop("Invalid direct Metal UMAP allocation budget.");
  const auto actual = [context->layout allocatedSize];
  if (actual > bytes)
    Rcpp::stop("Metal UMAP fixed state exceeds its allocation budget.");
  context->resident_allocated_bytes = actual;
  context->capped_bytes = bytes;
  context->peak_buffer_bytes = actual;
}

extern "C" std::uint64_t fastembedr_massive_umap_metal_step(
    void* raw, const void* heads, const void* tails,
    const int* negative_counts, const std::uint64_t* edge_ordinals,
    int count, int epoch) {
  if (raw == nullptr || count < 0) {
    Rcpp::stop("Invalid Metal UMAP edge batch.");
  }
  if (count == 0) return 0;
  @autoreleasepool {
    auto* context = static_cast<MassiveMetalUmapContext*>(raw);
    MetalEmbeddingState& state = metal_embedding_state();
    const auto count_u = static_cast<std::uint32_t>(count);
    const auto rows = context->shape.rows;
    const bool wide = context->shape.wide_coordinates;
    const auto slot = context->shape.endpoint_bytes == 8 ? 1 : 0;
    const auto bytes = static_cast<std::size_t>(count) * sizeof(int);
    const auto endpoints = static_cast<std::size_t>(count) *
      context->shape.endpoint_bytes;
    const auto edge_bytes = static_cast<std::size_t>(count) *
      sizeof(std::uint64_t);
    const auto slots_bytes = metal_umap_delta::label_bytes(count);
    const auto delta_max = metal_umap_delta::delta_bytes(rows, count,
                                                        context->dimensions);
    if (context->capped_bytes &&
        2 * endpoints + 2 * bytes + edge_bytes + slots_bytes + delta_max >
          context->capped_bytes - context->resident_allocated_bytes)
      Rcpp::stop("Metal UMAP edge batch cannot fit its allocation budget.");
    using Buffer = std::unique_ptr<void, MetalBufferRelease>;
    Buffer h([state.device newBufferWithBytes:heads
      length:endpoints options:MTLResourceStorageModeShared]);
    Buffer t([state.device newBufferWithBytes:tails
      length:endpoints options:MTLResourceStorageModeShared]);
    Buffer neg([state.device newBufferWithBytes:negative_counts
      length:bytes options:MTLResourceStorageModeShared]);
    Buffer edge([state.device newBufferWithBytes:edge_ordinals
      length:edge_bytes options:MTLResourceStorageModeShared]);
    Buffer done([state.device newBufferWithLength:bytes
      options:MTLResourceStorageModeShared]);
    Buffer slots([state.device newBufferWithLength:slots_bytes
      options:MTLResourceStorageModeShared]);
    if (!h || !t || !neg || !edge || !done || !slots)
      Rcpp::stop("Metal UMAP edge-buffer allocation failed.");
    auto* labels = static_cast<metal_umap_delta::SlotPair*>(
      [slots.get() contents]);
    const auto touched = slot ? context->slots64.assign(
      static_cast<const std::uint64_t*>(heads),
      static_cast<const std::uint64_t*>(tails), count, labels) :
      context->slots32.assign(static_cast<const std::uint32_t*>(heads),
        static_cast<const std::uint32_t*>(tails), count, labels);
    if (touched > rows || touched > UINT32_MAX / context->dimensions)
      Rcpp::stop("Metal UMAP local delta offsets exceed their range.");
    const auto delta_bytes = touched * context->dimensions * sizeof(int);
    Buffer delta([state.device newBufferWithLength:delta_bytes
      options:MTLResourceStorageModeShared]);
    if (!delta) Rcpp::stop("Metal UMAP could not allocate batch deltas.");
    std::memset([delta.get() contents], 0, delta_bytes);
    std::uint64_t live = context->resident_buffer_bytes +
      [h.get() length] + [t.get() length] + [neg.get() length] +
      [edge.get() length] + [done.get() length] +
      [slots.get() length] + [delta.get() length];
    if (context->capped_bytes) {
      live = context->resident_allocated_bytes + [h.get() allocatedSize] +
        [t.get() allocatedSize] + [neg.get() allocatedSize] +
        [edge.get() allocatedSize] + [done.get() allocatedSize] +
        [slots.get() allocatedSize] + [delta.get() allocatedSize];
      if (live > context->capped_bytes)
        Rcpp::stop("Metal UMAP edge batch exceeded its allocation budget.");
    }
    context->peak_buffer_bytes = std::max(context->peak_buffer_bytes, live);
    const auto epoch_u = static_cast<std::uint32_t>(epoch);
    id<MTLCommandBuffer> command = [state.queue commandBuffer];
    id<MTLComputePipelineState> pipeline = wide ?
      state.massive_umap_snapshot_wide[slot] :
      state.massive_umap_snapshot_pipeline;
    id<MTLComputeCommandEncoder> encoder =
      [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:context->layout offset:0 atIndex:0];
    [encoder setBuffer:delta.get() offset:0 atIndex:1];
    [encoder setBuffer:h.get() offset:0 atIndex:2];
    [encoder setBuffer:t.get() offset:0 atIndex:3];
    [encoder setBuffer:neg.get() offset:0 atIndex:4];
    [encoder setBuffer:edge.get() offset:0 atIndex:5];
    [encoder setBuffer:done.get() offset:0 atIndex:6];
    [encoder setBytes:&context->params length:sizeof(EmbedParams)
      atIndex:7];
    [encoder setBytes:&epoch_u length:sizeof(epoch_u) atIndex:8];
    [encoder setBytes:&count_u length:sizeof(count_u) atIndex:9];
    const auto dimensions_u =
      static_cast<std::uint32_t>(context->dimensions);
    [encoder setBytes:&dimensions_u length:sizeof(dimensions_u)
      atIndex:10];
    if (wide) [encoder setBytes:&rows length:sizeof(rows) atIndex:11];
    [encoder setBuffer:slots.get() offset:0 atIndex:12];
    dispatch_rows(encoder, pipeline, count);
    [encoder endEncoding];
    id<MTLComputeCommandEncoder> apply =
      [command computeCommandEncoder];
    const auto apply_pipeline = wide ? state.massive_umap_apply_wide[slot] :
      state.massive_umap_apply_pipeline;
    [apply setComputePipelineState:apply_pipeline];
    [apply setBuffer:context->layout offset:0 atIndex:0];
    [apply setBuffer:delta.get() offset:0 atIndex:1];
    [apply setBuffer:h.get() offset:0 atIndex:2];
    [apply setBuffer:t.get() offset:0 atIndex:3];
    [apply setBytes:&count_u length:sizeof(count_u) atIndex:4];
    [apply setBytes:&dimensions_u length:sizeof(dimensions_u) atIndex:5];
    [apply setBuffer:done.get() offset:0 atIndex:6];
    [apply setBuffer:slots.get() offset:0 atIndex:7];
    dispatch_rows(apply, apply_pipeline, count);
    [apply endEncoding];
    wait_for_command(command, "full-graph UMAP edge batch");
    const auto* values = static_cast<const std::uint32_t*>(
      [done.get() contents]);
    std::uint64_t completed = 0;
    constexpr auto visit_mask = (1u << 27) - 1;
    for (int i = 0; i < count; ++i) {
      const auto fault = values[i] & ~visit_mask;
      if (fault != 0u) {
        Rcpp::stop("Metal UMAP invalid Q16 update after epoch %d, edge %s "
                   "(checked status %u).", epoch + 1,
                   std::to_string(edge_ordinals[i]).c_str(), fault >> 27);
      }
      completed += values[i];
    }
    return completed;
  }
}

void fastembedr_massive_umap_metal_download_rows(
    void* raw, std::uint64_t start, std::uint64_t count, float* output) {
  if (!raw || !output) Rcpp::stop("Invalid Metal UMAP layout download.");
  auto* context = static_cast<MassiveMetalUmapContext*>(raw);
  if (start > context->shape.rows || count > context->shape.rows - start)
    Rcpp::stop("Metal UMAP layout download is out of range.");
  const auto* fixed = static_cast<const std::int32_t*>(
    [context->layout contents]) + start * context->dimensions;
  for (std::size_t i = 0; i < count * context->dimensions; ++i)
    output[i] = static_cast<float>(fixed[i]) / 65536.0f;
}

extern "C" void fastembedr_massive_umap_metal_download(
    void* raw, float* output) {
  if (!raw) Rcpp::stop("Invalid Metal UMAP layout download.");
  const auto* context = static_cast<const MassiveMetalUmapContext*>(raw);
  fastembedr_massive_umap_metal_download_rows(raw, 0, context->shape.rows,
                                             output);
}

extern "C" std::uint64_t fastembedr_massive_umap_metal_peak_buffers(
    const void* raw) {
  return static_cast<const MassiveMetalUmapContext*>(raw)->peak_buffer_bytes;
}

extern "C" void fastembedr_massive_umap_metal_destroy(void* raw) {
  if (raw == nullptr) return;
  auto* context = static_cast<MassiveMetalUmapContext*>(raw);
  [context->layout release];
  delete context;
}

namespace {

class MetalMappedGraphFile {
 public:
  MetalMappedGraphFile(const std::string& path, std::size_t bytes,
                      id<MTLDevice> device, bool metal_buffer) {
    const auto page = static_cast<std::size_t>(getpagesize());
    if (bytes > SIZE_MAX - (page - 1)) {
      Rcpp::stop("Metal graph mapping is too large.");
    }
    bytes_ = ((bytes + page - 1) / page) * page;
    std::error_code error;
    const auto actual = std::filesystem::file_size(path, error);
    if (error || actual != bytes || bytes == 0 ||
        (metal_buffer && bytes_ > device.maxBufferLength)) {
      Rcpp::stop("Metal graph file size or buffer limit is invalid.");
    }
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) Rcpp::stop("Cannot open Metal graph file.");
    data_ = mmap(nullptr, bytes_, PROT_READ, MAP_SHARED, fd_, 0);
    if (data_ == MAP_FAILED) {
      data_ = nullptr;
      close(fd_);
      fd_ = -1;
      Rcpp::stop("Cannot map Metal graph file read-only.");
    }
    if (metal_buffer) buffer_ = [device newBufferWithBytesNoCopy:data_
      length:bytes_ options:MTLResourceStorageModeShared
      deallocator:nil];
    if (metal_buffer && buffer_ == nil) {
      munmap(data_, bytes_);
      close(fd_);
      data_ = nullptr;
      fd_ = -1;
      Rcpp::stop("Metal rejected a read-only graph mapping.");
    }
  }

  ~MetalMappedGraphFile() {
    if (buffer_ != nil) [buffer_ release];
    if (data_ != nullptr) munmap(data_, bytes_);
    if (fd_ >= 0) close(fd_);
  }
  MetalMappedGraphFile(const MetalMappedGraphFile&) = delete;
  MetalMappedGraphFile& operator=(const MetalMappedGraphFile&) = delete;
  id<MTLBuffer> buffer() const { return buffer_; }
  const void* data() const { return data_; }

 private:
  int fd_ = -1;
  void* data_ = nullptr;
  std::size_t bytes_ = 0;
  id<MTLBuffer> buffer_ = nil;
};

struct MetalUmapSpectralCsr {
  using Buffer = std::unique_ptr<void, MetalBufferRelease>;
  MetalMappedGraphFile offsets;
  std::unique_ptr<MetalMappedGraphFile> indices, weights;
  Buffer degrees, input, output, ids[2], bits[2];
  FastembedrMetalReadPairs read;
  id<MTLComputePipelineState> pipeline;
  std::uint32_t rows, block;
  std::uint64_t edges, window;

  MetalUmapSpectralCsr(MetalEmbeddingState& state,
      const std::string& offset_path, const std::string& index_path,
      const std::string& weight_path, std::uint32_t n, std::uint32_t width,
      std::uint64_t nnz, const FastembedrMetalReadPairs& decode,
      std::uint64_t capacity)
      : offsets(offset_path, (std::uint64_t{n} + 1) * 8, state.device, true),
        read(decode), rows(n), block(width), edges(nnz), window(capacity) {
    if (!read) {
      indices = std::make_unique<MetalMappedGraphFile>(
        index_path, nnz * 4, state.device, true);
      weights = std::make_unique<MetalMappedGraphFile>(
        weight_path, nnz * 4, state.device, true);
    } else {
      for (int i = 0; i < (window < edges ? 2 : 1); ++i) {
        for (auto* slot : {&ids[i], &bits[i]}) {
          slot->reset([state.device newBufferWithLength:window * 4
            options:MTLResourceStorageModeShared]);
          if (!*slot) Rcpp::stop("Metal pair workspace unavailable.");
        }
      }
      if (window == edges) feed(0, 0, edges);
    }
    pipeline = make_pipeline(state, "umap_spectral_csr_multiply");
  }
  void feed(int slot, std::uint64_t first, std::uint64_t length) {
    read(first, length, [ids[slot].get() contents], [bits[slot].get() contents]);
  }
  void normalize(MetalEmbeddingState& state) {
    auto pipe = [make_pipeline(state,
      "umap_spectral_scale_weights") autorelease];
    auto command = [state.queue commandBuffer];
    auto step = [command computeCommandEncoder];
    if (step == nil) Rcpp::stop("Cannot encode spectral weight scaling.");
    [step setComputePipelineState:pipe];
    [step setBuffer:degrees.get() offset:0 atIndex:2];
    [step setBytes:&rows length:sizeof(rows) atIndex:3];
    fastembedr_csr_edge_tiles(0, edges, kMetalUmapCompactTileEdges,
      [&](std::uint64_t first, std::uint32_t count) {
        [step setBuffer:ids[0].get() offset:4 * first atIndex:0];
        [step setBuffer:bits[0].get() offset:4 * first atIndex:1];
        dispatch_rows(step, pipe, count);
      });
    [step endEncoding];
    wait_for_command(command, "spectral weight scaling");
  }
  ~MetalUmapSpectralCsr() { [pipeline release]; }
};

// Retain a single pending multiply while filling the other shared buffer.
// Drain the device even if decoding or a user interrupt throws.
struct MetalUmapProduct {
  id<MTLCommandBuffer> pending = nil;
  void finish() {
    if (!pending) return;
    [pending waitUntilCompleted];
    const auto status = [pending status];
    [pending release];
    pending = nil;
    if (status != MTLCommandBufferStatusCompleted)
      Rcpp::stop("Metal UMAP spectral product failed.");
  }
  ~MetalUmapProduct() {
    [pending waitUntilCompleted];
    [pending release];
  }
};

std::size_t metal_tsne_graph_edges(const std::string& path) {
  std::error_code error;
  const auto bytes = std::filesystem::file_size(path, error);
  if (error || bytes < sizeof(std::uint32_t) ||
      bytes % sizeof(std::uint32_t) != 0) {
    Rcpp::stop("Metal t-SNE CSR indices have invalid size.");
  }
  return bytes / sizeof(std::uint32_t);
}

void metal_tsne_validate_mapped_graph(
    const MetalMappedGraphFile& offsets,
    const MetalMappedGraphFile& indices,
    const MetalMappedGraphFile& weights,
    int n, std::size_t edges) {
  const auto* row_ptr = static_cast<const std::uint64_t*>(
    offsets.data());
  const auto* col = static_cast<const std::uint32_t*>(
    indices.data());
  const auto* prob = static_cast<const float*>(weights.data());
  if (row_ptr[0] != 0 || row_ptr[n] != edges) {
    Rcpp::stop("Metal t-SNE CSR offsets do not span the graph.");
  }
  for (int row = 0; row < n; ++row) {
    if (row_ptr[row] > row_ptr[row + 1] ||
        row_ptr[row + 1] > edges) {
      Rcpp::stop("Metal t-SNE CSR offsets are not monotone.");
    }
  }
  for (std::size_t edge = 0; edge < edges; ++edge) {
    if (col[edge] < 1 || col[edge] > static_cast<std::uint32_t>(n) ||
        !std::isfinite(prob[edge]) || prob[edge] < 0.0f ||
        prob[edge] > 1.0f) {
      Rcpp::stop("Metal t-SNE CSR target or affinity is invalid.");
    }
  }
}

std::vector<float> metal_tsne_read_initial(
    const std::string& path, int n, int dims) {
  const auto elements = static_cast<std::size_t>(n) * dims;
  const auto bytes = elements * sizeof(float);
  std::error_code error;
  if (std::filesystem::file_size(path, error) != bytes || error) {
    Rcpp::stop("Metal t-SNE initialization has invalid size.");
  }
  std::vector<float> initial(elements);
  std::ifstream input(path, std::ios::binary);
  input.read(reinterpret_cast<char*>(initial.data()),
             static_cast<std::streamsize>(bytes));
  if (!input || !std::all_of(initial.begin(), initial.end(),
                            [](float x) { return std::isfinite(x); })) {
    Rcpp::stop("Metal t-SNE initialization is invalid.");
  }
  double center[3] = {};
  for (int row = 0; row < n; ++row) {
    for (int axis = 0; axis < dims; ++axis) {
      center[axis] += initial[static_cast<std::size_t>(row) * dims + axis];
    }
  }
  for (int axis = 0; axis < dims; ++axis) center[axis] /= n;
  for (int row = 0; row < n; ++row) {
    for (int axis = 0; axis < dims; ++axis) {
      initial[static_cast<std::size_t>(row) * dims + axis] -=
        static_cast<float>(center[axis]);
    }
  }
  return initial;
}

}  // namespace

void* fastembedr_umap_spectral_metal_create(const std::string& offsets,
    const std::string& indices, const std::string& weights,
    int rows, int block, std::uint64_t edges, const double* inv_degree,
    double device_budget, double process_limit,
    const FastembedrMetalReadPairs& read,
    std::uint64_t max_degree, std::uint64_t& window, double& cache_room) {
  @autoreleasepool {
    auto& state = metal_embedding_state();
    const std::uint64_t basis_bytes = std::uint64_t{4} * rows * block;
    const std::uint64_t degree_bytes = std::uint64_t{4} * rows;
    const double fixed = 2.0 * basis_bytes + degree_bytes +
      8.0 * (rows + 1.0) + (read ? 16.0 : 6.0) * getpagesize();
    const double available = 0.7 * state.device.recommendedMaxWorkingSetSize -
      state.device.currentAllocatedSize;
    const auto room = std::min(device_budget, available) - fixed;
    const std::uint64_t limit = state.device.maxBufferLength / 4;
    window = edges;
    cache_room = 0.;
    if (read) {
      const double spare = process_limit - metal_umap_live_process_bytes() -
        fixed - 192. * 1024 * 1024;
      window = fastembedr_metal_spectral_window(
        edges, max_degree, limit, room, spare);
      if (window < edges)
        cache_room = std::max(0., spare - 16. * window);
    }
    if (room < (window == edges ? 8.0 : 16.0) * window ||
        !window || window < max_degree || window > limit ||
        basis_bytes > state.device.maxBufferLength)
      Rcpp::stop("Metal UMAP spectral graph exceeds its memory budget.");
    auto ctx = std::make_unique<MetalUmapSpectralCsr>(state, offsets, indices,
      weights, rows, block, edges, read, window);
    const auto options = MTLResourceStorageModeShared;
    ctx->degrees.reset([state.device newBufferWithLength:degree_bytes
      options:options]);
    ctx->input.reset([state.device newBufferWithLength:basis_bytes
      options:options]);
    ctx->output.reset([state.device newBufferWithLength:basis_bytes
      options:options]);
    if (ctx->pipeline == nil || !ctx->degrees || !ctx->input || !ctx->output) {
      Rcpp::stop("Unable to allocate Metal UMAP spectral workspace.");
    }
    auto* degrees = static_cast<float*>([ctx->degrees.get() contents]);
    std::copy_n(inv_degree, rows, degrees);
    if (read && window == edges) ctx->normalize(state);
    return ctx.release();
  }
}

// The product is borrowed until the next multiply or context destruction.
const float* fastembedr_umap_spectral_metal_multiply(void* context,
    const double* input, SpectralProjection& projection) {
  auto& ctx = *static_cast<MetalUmapSpectralCsr*>(context);
  auto& state = metal_embedding_state();
  projection.transfer(input, static_cast<float*>([ctx.input.get() contents]),
                      ctx.block);
  const auto threads = MTLSizeMake(bounded_threads(ctx.pipeline), 1, 1);
  const auto* offsets = static_cast<const std::uint64_t*>(ctx.offsets.data());
  const bool stream = ctx.window < ctx.edges;
  const std::uint32_t tile = stream ? 1u << 20 : 1u << 23;
  const std::uint32_t mode = stream ? 1u : ctx.read ? 2u : 0u;
  MetalUmapProduct product;
  int slot = 0;
  for (std::uint32_t first = 0; first < ctx.rows;) {
    @autoreleasepool {
      auto end = first + std::min(tile, ctx.rows - first);
      if (stream) {
        const auto upper = offsets[first] + ctx.window;
        end = std::upper_bound(offsets + first, offsets + end + 1, upper) -
          offsets - 1;
        if (end <= first || offsets[end] < offsets[first] ||
            offsets[end] - offsets[first] > ctx.window)
          Rcpp::stop("Invalid Metal spectral row window.");
        ctx.feed(slot, offsets[first], offsets[end] - offsets[first]);
      }
      product.finish();
      auto command = [state.queue commandBuffer];
      auto encoder = [command computeCommandEncoder];
      if (encoder == nil) Rcpp::stop("Unable to encode Metal spectral tile.");
      [encoder setComputePipelineState:ctx.pipeline];
      [encoder setBuffer:ctx.offsets.buffer() offset:0 atIndex:0];
      id<MTLBuffer> ids = ctx.read ? ctx.ids[slot].get() : ctx.indices->buffer();
      id<MTLBuffer> bits = ctx.read ? ctx.bits[slot].get() :
        ctx.weights->buffer();
      [encoder setBuffer:ids offset:0 atIndex:1];
      [encoder setBuffer:bits offset:0 atIndex:2];
      [encoder setBuffer:ctx.degrees.get() offset:0 atIndex:3];
      [encoder setBuffer:ctx.input.get() offset:0 atIndex:4];
      [encoder setBuffer:ctx.output.get() offset:0 atIndex:5];
      const std::uint32_t params[4] = {ctx.rows, ctx.block, first, mode};
      [encoder setBytes:params length:sizeof(params) atIndex:6];
      const auto edges = stream ? offsets[end] - offsets[first] : ctx.edges;
      [encoder setBytes:&edges length:sizeof(edges) atIndex:7];
      [encoder dispatchThreads:MTLSizeMake(end - first, 1, 1)
        threadsPerThreadgroup:threads];
      [encoder endEncoding];
      product.pending = [command retain];
      [command commit];
      if (stream) slot ^= 1;
      first = end;
    }
    Rcpp::checkUserInterrupt();
  }
  product.finish();
  return static_cast<const float*>([ctx.output.get() contents]);
}

std::uint64_t fastembedr_umap_spectral_metal_buffers(const void* context) {
  const auto& ctx = *static_cast<const MetalUmapSpectralCsr*>(context);
  auto bytes = ctx.degrees.get().allocatedSize + ctx.input.get().allocatedSize +
    ctx.output.get().allocatedSize;
  for (int i = 0; i < 2; ++i)
    bytes += ctx.ids[i].get().allocatedSize + ctx.bits[i].get().allocatedSize;
  return bytes;
}

void fastembedr_umap_spectral_metal_destroy(void* context) {
  delete static_cast<MetalUmapSpectralCsr*>(context);
}

#include "tsne_compact_ids.h"
#include "embedding_neighbor_corrections.h"
#include "tsne_fft_2d_file_metal.h"

bool massive_tsne_mmap_fits_impl(int rows, int dims, double edges,
                                double host_limit) {
  if (rows < 2 || (dims != 2 && dims != 3) || !std::isfinite(edges) ||
      edges < 1 || edges >= 9007199254740992.0 || std::floor(edges) != edges ||
      !std::isfinite(host_limit) || host_limit <= 0) {
    Rcpp::stop("Invalid Metal t-SNE graph admission request.");
  }
  @autoreleasepool {
    auto& state = metal_embedding_state();
    return metal_tsne_mmap_fits(rows, dims, static_cast<std::uint64_t>(edges),
      host_limit, state.device.currentAllocatedSize,
      state.device.recommendedMaxWorkingSetSize, state.device.maxBufferLength,
      getpagesize());
  }
}

List massive_tsne_optimize_metal_impl(
    const std::string& offsets_path,
    const std::string& indices_path,
    const std::string& weights_path,
    const std::string& init_path,
    const std::string& output_path,
    int n, int dims, int early_iter, int normal_iter,
    double early_exaggeration, double exaggeration,
    double learning_rate, bool learning_rate_auto,
    double initial_momentum, double final_momentum,
    double min_gain, double max_step_norm,
    int start_iter, const std::string& state_path,
    int checkpoint_every, SEXP checkpoint_callback,
    const std::string& graph_access, int edge_chunk_capacity,
    SEXP corrections) {
  if (n < 2 || (dims != 2 && dims != 3) ||
      early_iter < 0 || normal_iter < 0 ||
      static_cast<double>(early_iter) + normal_iter < 1 ||
      static_cast<double>(early_iter) + normal_iter > INT_MAX ||
      !std::isfinite(early_exaggeration) ||
      early_exaggeration <= 0.0 ||
      !std::isfinite(exaggeration) || exaggeration <= 0.0 ||
      (!learning_rate_auto &&
       (!std::isfinite(learning_rate) || learning_rate <= 0.0)) ||
      !std::isfinite(initial_momentum) || initial_momentum < 0.0 ||
      !std::isfinite(final_momentum) || final_momentum < 0.0 ||
      !std::isfinite(min_gain) || min_gain <= 0.0 ||
      max_step_norm <= 0.0 || start_iter < 0 ||
      start_iter > early_iter + normal_iter ||
      checkpoint_every < 0 ||
      (start_iter > 0 && (state_path.empty() ||
        checkpoint_every == 0)) ||
      (start_iter == 0 && !state_path.empty()) ||
      (checkpoint_every > 0 && checkpoint_callback == R_NilValue) ||
      (graph_access != "mmap" && graph_access != "stream" &&
       graph_access != "resident_ids" && graph_access != "stream_ids") ||
      edge_chunk_capacity < 1) {
    Rcpp::stop("Invalid file-backed Metal t-SNE controls.");
  }
  if (std::filesystem::exists(output_path) ||
      std::filesystem::exists(output_path + ".part")) {
    Rcpp::stop("Metal t-SNE output already exists.");
  }
  @autoreleasepool {
    MetalEmbeddingState& state = metal_embedding_state();
    const auto layout_bytes = std::uint64_t(n) * dims * sizeof(float);
    if (layout_bytes > state.device.maxBufferLength) {
      Rcpp::stop("Metal t-SNE layout exceeds the device buffer limit.");
    }
    const auto edges = metal_tsne_graph_edges(indices_path);
    const bool stream = graph_access == "stream";
    const bool stream_ids = graph_access == "stream_ids";
    const bool direct = graph_access == "resident_ids" || stream_ids;
    if (!direct && corrections != R_NilValue)
      Rcpp::stop("Metal t-SNE corrections require a compact ID graph.");
    const auto id_chunk_rows = std::max(1,
      edge_chunk_capacity / kTsneCompactDegree);
    if (direct && (dims != 2 || !offsets_path.empty() || !weights_path.empty() ||
        n <= kTsneCompactDegree ||
        edges != std::uint64_t(n) * kTsneCompactDegree))
      Rcpp::stop("Invalid Metal compact-ID t-SNE input.");
    auto budget = metal_tsne_state_budget(
      static_cast<std::uint64_t>(n),
      static_cast<std::uint32_t>(dims), edges,
      static_cast<std::uint32_t>(edge_chunk_capacity), stream);
    if (direct) {
      budget.total_bytes -= budget.graph_upload_bytes;
      const auto upload_edges = stream_ids ?
        std::uint64_t(id_chunk_rows) * kTsneCompactDegree : edges;
      budget.graph_upload_bytes = 4 * upload_edges;
      budget.total_bytes += budget.graph_upload_bytes + 8 * std::uint64_t(n);
    }
    const auto recommended = static_cast<std::uint64_t>(
      state.device.recommendedMaxWorkingSetSize);
    const auto allocated = static_cast<std::uint64_t>(
      state.device.currentAllocatedSize);
    if (!metal_tsne_state_fits(budget, allocated, recommended)) {
      Rcpp::stop("Metal t-SNE resident state and FFT reserve exceed "
                 "70%% of the recommended device working set.");
    }
    const auto working_set_cap = recommended / 10 * 7;
    const auto resident_buffer_cap =
      working_set_cap - budget.fft_reserve_bytes;
    if (direct) {
      const auto started = std::chrono::steady_clock::now();
      const EmbeddingNeighborCorrections corrected(corrections, n,
                                                    kTsneCompactDegree);
      MetalTsne3dBuffers graph_buffers(state.device, resident_buffer_cap);
      const auto id_rows = stream_ids ? std::min(n, id_chunk_rows) : n;
      const auto ids = graph_buffers.make(
        std::uint64_t(id_rows) * kTsneCompactDegree * sizeof(std::uint32_t));
      auto* values = static_cast<std::uint32_t*>([ids contents]);
      std::ifstream source(indices_path, std::ios::binary);
      for (int first = 0; first < n;) {
        const auto rows = std::min({n - first, 65536, id_rows});
        auto* block = values + (stream_ids ? 0 : std::size_t(first)) *
          kTsneCompactDegree;
        const auto bytes = std::size_t(rows) * kTsneCompactDegree * 4;
        source.read(reinterpret_cast<char*>(block), bytes);
        if (!source || !tsne_compact_ids_valid(block, first, rows, n))
          Rcpp::stop("Invalid or repeated compact Metal t-SNE neighbor ID.");
        corrected.apply_compact_ids(block, first, rows, false);
        first += rows;
        Rcpp::checkUserInterrupt();
      }
      auto initial = metal_tsne_read_initial(init_path, n, dims);
      const auto prep = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
      auto fit = run_metal_tsne_2d_file(state, initial, n, early_iter, normal_iter,
        early_exaggeration, exaggeration, learning_rate, learning_rate_auto,
        initial_momentum, final_momentum, min_gain, max_step_norm, nil, ids, nil,
        nullptr, output_path, start_iter, state_path, checkpoint_every,
        checkpoint_callback, resident_buffer_cap, working_set_cap, true,
        stream_ids ? &source : nullptr, id_rows,
        corrected.empty() ? nullptr : &corrected);
      fit["compact_prepare_seconds"] = prep;
      fit["neighbor_corrections_applied"] = !corrected.empty();
      fit["metal_state_admission_bytes"] = static_cast<double>(budget.total_bytes);
      fit["metal_working_set_cap_bytes"] = static_cast<double>(working_set_cap);
      return fit;
    }
    MetalMappedGraphFile offsets(offsets_path,
      (static_cast<std::size_t>(n) + 1) * sizeof(std::uint64_t),
      state.device, !stream);
    MetalMappedGraphFile indices(indices_path,
      edges * sizeof(std::uint32_t), state.device, !stream);
    MetalMappedGraphFile weights(weights_path,
      edges * sizeof(float), state.device, !stream);
    metal_tsne_validate_mapped_graph(offsets, indices, weights,
                                     n, edges);
    std::vector<float> initial = metal_tsne_read_initial(init_path,
                                                         n, dims);
    const MetalTsne3dStream tiles = {
      static_cast<const std::uint64_t*>(offsets.data()),
      static_cast<const std::uint32_t*>(indices.data()),
      static_cast<const float*>(weights.data()),
      static_cast<std::uint32_t>(edge_chunk_capacity)
    };
    List fit;
    if (dims == 2) fit = run_metal_tsne_2d_file(
      state, initial, n, early_iter, normal_iter,
      early_exaggeration, exaggeration, learning_rate,
      learning_rate_auto, initial_momentum, final_momentum,
      min_gain, max_step_norm, offsets.buffer(), indices.buffer(),
      weights.buffer(), stream ? &tiles : nullptr,
      output_path, start_iter, state_path, checkpoint_every,
      checkpoint_callback, resident_buffer_cap, working_set_cap);
    else fit = run_metal_tsne_3d(state, nullptr, initial, n,
      early_iter, normal_iter, early_exaggeration, exaggeration,
      learning_rate, learning_rate_auto, initial_momentum,
      final_momentum, min_gain, max_step_norm, false,
      offsets.buffer(), indices.buffer(), weights.buffer(),
      output_path, start_iter, state_path,
      checkpoint_every, checkpoint_callback,
      stream ? &tiles : nullptr, resident_buffer_cap,
      working_set_cap);
    fit["metal_state_admission_bytes"] =
      static_cast<double>(budget.total_bytes);
    fit["metal_working_set_cap_bytes"] =
      static_cast<double>(working_set_cap);
    return fit;
  }
}

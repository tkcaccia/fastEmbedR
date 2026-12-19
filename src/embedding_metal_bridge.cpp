#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "csr_edge_tiles.h"
#include "massive_umap_metal.h"
#include "resident_csr_view.h"
#include "umap_optimizer_common.h"

using Rcpp::IntegerMatrix;
using Rcpp::IntegerVector;
using Rcpp::List;
using Rcpp::NumericMatrix;
using Rcpp::NumericVector;

bool embedding_metal_available_impl();
SEXP umap_csr_spectral_metal_impl(SEXP offsets, IntegerVector neighbors,
    SEXP weights, int dims, int iterations, int seed, double memory_limit,
    bool return_float32, double target_sdev);

NumericMatrix spectral_knn_init_metal_impl(IntegerMatrix indices,
                                           NumericMatrix distances,
                                           int n_components,
                                           int spectral_n_iter,
                                           int seed);
List standardize_metal_impl(NumericMatrix data);
NumericMatrix project_embedding_knn_metal_impl(NumericMatrix reference_layout,
                                               IntegerMatrix projection_indices,
                                               NumericMatrix projection_distances);
List project_embedding_affine_metal_impl(SEXP reference_data,
                                         SEXP query_data,
                                         SEXP reference_layout,
                                         IntegerMatrix projection_indices,
                                         SEXP projection_distances,
                                         int max_neighbors,
                                         double ridge,
                                         double max_extrapolation);
NumericMatrix interpolate_landmark_layout_metal_impl(NumericMatrix landmark_layout,
                                                     IntegerVector landmark_indices,
                                                     IntegerMatrix projection_indices,
                                                     NumericMatrix projection_distances,
                                                     int n);
NumericVector knn_structure_score_metal_impl(NumericMatrix layout,
                                             IntegerMatrix indices,
                                             IntegerVector keep,
                                             int preserve_k,
                                             IntegerVector labels,
                                             int n_label_levels);
double silhouette_score_metal_impl(NumericMatrix layout,
                                   IntegerVector labels,
                                   int n_label_levels);
SEXP knn_embed_metal_csr_impl(SEXP offsets,
                                       IntegerVector neighbors,
                                       SEXP weights,
                                       SEXP init,
                                       int n_epochs,
                                       int negative_sample_rate,
                                       double learning_rate,
                                       double min_dist,
                                       double max_weight,
                                       double repulsion_strength,
                                       int seed,
                                       int sampler_mode,
                                       int start_epoch,
                                       int total_epochs,
                                       double available,
                                       double process_limit);
NumericMatrix knn_umap_refine_rows_metal_impl(IntegerMatrix indices,
                                              SEXP distances,
                                              IntegerVector row_ids,
                                              NumericMatrix init_embedding,
                                              int n_epochs,
                                              double min_dist,
                                              int negative_sample_rate,
                                              double learning_rate,
                                              double repulsion_strength,
                                              int seed);
NumericMatrix rsvd_multiply_metal_impl(NumericMatrix left,
                                       NumericMatrix right,
                                       bool transpose_left);
NumericMatrix pca_project_block_metal_impl(SEXP block,
                                           NumericMatrix loadings,
                                           NumericVector centers,
                                           NumericVector scales);
List pca_crossprod_block_metal_impl(SEXP block, bool center);
List pca_tsvd_metal_impl(SEXP data,
                         int n_components,
                         bool center,
                         bool scale,
                         int seed,
                         int oversample,
                         int power);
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
                               int seed);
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
                                  double auto_iter_end);
bool massive_tsne_mmap_fits_impl(int rows, int dims, double edges,
                                double host_limit);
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
    SEXP corrections);
// [[Rcpp::export]]
bool embedding_metal_available_cpp() {
  return embedding_metal_available_impl();
}

// [[Rcpp::export]]
NumericMatrix spectral_knn_init_metal_cpp(IntegerMatrix indices,
                                          NumericMatrix distances,
                                          int n_components,
                                          int spectral_n_iter,
                                          int seed) {
  return spectral_knn_init_metal_impl(
    indices, distances, n_components, spectral_n_iter, seed
  );
}

// [[Rcpp::export]]
SEXP umap_csr_spectral_metal_cpp(SEXP offsets, IntegerVector neighbors,
    SEXP weights, int n_components, int n_iterations, int seed,
    double memory_limit, bool return_float32 = false,
    double target_sdev = 0.0) {
  return umap_csr_spectral_metal_impl(offsets, neighbors, weights, n_components,
    n_iterations, seed, memory_limit, return_float32, target_sdev);
}

// [[Rcpp::export]]
List standardize_metal_cpp(NumericMatrix data) {
  return standardize_metal_impl(data);
}

// [[Rcpp::export]]
NumericMatrix project_embedding_knn_metal_cpp(NumericMatrix reference_layout,
                                              IntegerMatrix projection_indices,
                                              NumericMatrix projection_distances) {
  return project_embedding_knn_metal_impl(
    reference_layout, projection_indices, projection_distances
  );
}

// [[Rcpp::export]]
List project_embedding_affine_metal_cpp(SEXP reference_data,
                                        SEXP query_data,
                                        SEXP reference_layout,
                                        IntegerMatrix projection_indices,
                                        SEXP projection_distances,
                                        int max_neighbors = 12,
                                        double ridge = 1e-3,
                                        double max_extrapolation = 2.5) {
  return project_embedding_affine_metal_impl(
    reference_data,
    query_data,
    reference_layout,
    projection_indices,
    projection_distances,
    max_neighbors,
    ridge,
    max_extrapolation
  );
}

// [[Rcpp::export]]
NumericMatrix interpolate_landmark_layout_metal_cpp(NumericMatrix landmark_layout,
                                                    IntegerVector landmark_indices,
                                                    IntegerMatrix projection_indices,
                                                    NumericMatrix projection_distances,
                                                    int n) {
  return interpolate_landmark_layout_metal_impl(
    landmark_layout,
    landmark_indices,
    projection_indices,
    projection_distances,
    n
  );
}

// [[Rcpp::export]]
NumericVector knn_structure_score_metal_cpp(NumericMatrix layout,
                                            IntegerMatrix indices,
                                            IntegerVector keep,
                                            int preserve_k,
                                            IntegerVector labels,
                                            int n_label_levels) {
  return knn_structure_score_metal_impl(
    layout, indices, keep, preserve_k, labels, n_label_levels
  );
}

// [[Rcpp::export]]
double silhouette_score_metal_cpp(NumericMatrix layout,
                                  IntegerVector labels,
                                  int n_label_levels) {
  return silhouette_score_metal_impl(layout, labels, n_label_levels);
}

// [[Rcpp::export]]
SEXP knn_embed_metal_csr_cpp(IntegerVector offsets,
                                      IntegerVector neighbors,
                                      SEXP weights,
                                      SEXP init,
                                      int n_epochs,
                                      int negative_sample_rate,
                                      double learning_rate,
                                      double min_dist,
                                      double max_weight,
                                      double repulsion_strength,
                                      int seed,
                                      int sampler_mode = 0,
                                      int start_epoch = 0,
                                      int total_epochs = -1) {
  return knn_embed_metal_csr_impl(
    offsets, neighbors, weights, init, n_epochs,
    negative_sample_rate, learning_rate, min_dist, max_weight,
    repulsion_strength, seed, sampler_mode,
    start_epoch, total_epochs, 0.0, 0.0
  );
}

// Only a capacity miss can return NULL. The caller then retains the
// wide Metal tile optimizer. Invalid input and kernel errors propagate.
// [[Rcpp::export]]
SEXP umap_metal_compact_wide_cpp(Rcpp::NumericVector offsets,
    IntegerVector neighbors, SEXP weights, SEXP init, int n_epochs,
    int negative_sample_rate, double learning_rate, double min_dist,
    double max_weight, double repulsion_strength, int seed,
    double available, double process_limit) {
  if (!std::isfinite(learning_rate) || !std::isfinite(min_dist) ||
      !std::isfinite(repulsion_strength) || seed < 0) {
    Rcpp::stop("Invalid wide resident Metal UMAP controls.");
  }
  if (!std::isfinite(available) || available <= 0 ||
      !std::isfinite(process_limit) || process_limit < 0) {
    Rcpp::stop("Invalid resident Metal UMAP capacity.");
  }
  return knn_embed_metal_csr_impl(offsets, neighbors, weights, init,
    n_epochs, negative_sample_rate, learning_rate, min_dist, max_weight,
    repulsion_strength, seed, 3, 0, n_epochs, available, process_limit);
}

namespace {

bool resident_metal_due(int epoch, double period) {
  return epoch > 0 &&
    std::floor(epoch / period) >
    std::floor((epoch - 1) / period);
}

int resident_metal_negatives(int epoch, double period, int rate) {
  if (rate == 0) return 0;
  const double sample = std::floor(epoch / period);
  const int previous_epoch = sample <= 1.0 ? 0 :
    static_cast<int>(std::ceil((sample - 1.0) * period));
  const double negative_period = period / rate;
  const double due = std::max(0.0,
    std::floor(epoch / negative_period - 1.0));
  const double previous = previous_epoch == 0 ? 0.0 :
    std::max(0.0,
      std::floor(previous_epoch / negative_period - 1.0));
  return static_cast<int>(std::max(0.0, due - previous));
}

}  // namespace

// [[Rcpp::export]]
SEXP umap_metal_optimize_csr_wide_cpp(
    NumericVector offsets, IntegerVector neighbors, SEXP weights,
    SEXP init, int n_epochs, int negative_sample_rate,
    double learning_rate, double min_dist,
    double repulsion_strength, int seed,
    int edge_capacity = 1000000) {
  if (!embedding_metal_available_impl()) Rcpp::stop(
    "Native Metal UMAP is unavailable in this build.");
  const bool packed = Rf_isS4(init) && Rcpp::S4(init).is("float32");
  SEXP init_data = packed ?
    static_cast<SEXP>(Rcpp::S4(init).slot("Data")) : init;
  if (!Rf_isMatrix(init_data) ||
      TYPEOF(init_data) != (packed ? INTSXP : REALSXP))
    Rcpp::stop("Invalid resident Metal UMAP initialization.");
  const int n = Rf_nrows(init_data);
  const int dimensions = Rf_ncols(init_data);
  if (n < 2 || (dimensions != 2 && dimensions != 3) ||
      n_epochs < 1 || negative_sample_rate < 0 ||
      !std::isfinite(learning_rate) || learning_rate <= 0 ||
      !std::isfinite(min_dist) || min_dist < 0 ||
      !std::isfinite(repulsion_strength) ||
      repulsion_strength <= 0 || seed < 0 ||
      edge_capacity < 1 || edge_capacity > 1000000) {
    Rcpp::stop("Invalid wide resident Metal UMAP controls.");
  }
  const auto graph = resident_csr_view(offsets, neighbors,
    weights, n);
  const float max_weight = resident_csr_max_weight(graph);
  const auto curve = fastembedr_umap_curve(min_dist);
  std::vector<float> layout(
    static_cast<std::size_t>(n) * dimensions);
  const int* bits = packed ? INTEGER(init_data) : nullptr;
  const double* numeric = packed ? nullptr : REAL(init_data);
  for (int row = 0; row < n; ++row) {
    for (int axis = 0; axis < dimensions; ++axis) {
      const auto at = static_cast<std::size_t>(axis) * n + row;
      float value;
      if (packed) std::memcpy(&value, bits + at, sizeof(float));
      else value = static_cast<float>(numeric[at]);
      if (!std::isfinite(value)) Rcpp::stop(
        "Metal UMAP initialization must be finite.");
      layout[static_cast<std::size_t>(row) * dimensions + axis] =
        value;
    }
  }
  using MetalContext = std::unique_ptr<void, decltype(
    &fastembedr_massive_umap_metal_destroy)>;
  MetalContext context(fastembedr_massive_umap_metal_create(
    layout.data(), n, dimensions, n_epochs,
    negative_sample_rate, learning_rate, curve.first,
    curve.second, repulsion_strength, seed),
    fastembedr_massive_umap_metal_destroy);
  std::vector<int> heads(edge_capacity), tails(edge_capacity);
  std::vector<int> negatives(edge_capacity);
  std::vector<std::uint64_t> ordinals(edge_capacity);
  const float min_weight = max_weight / n_epochs;
  std::uint64_t positive_edges = 0;
  std::uint64_t negative_samples = 0;
  for (int epoch = 0; epoch < n_epochs; ++epoch) {
    int active = 0;
    std::uint64_t sample_edge = 0;
    const auto flush = [&]() {
      if (active == 0) return;
      negative_samples += fastembedr_massive_umap_metal_step(context.get(),
        heads.data(), tails.data(), negatives.data(),
        ordinals.data(), active, epoch);
      positive_edges += static_cast<std::uint64_t>(active);
      active = 0;
    };
    for (int row = 0; row < n; ++row) {
      fastembedr_csr_edge_tiles(graph.offset(row),
        graph.offset(row + 1),
        static_cast<std::uint32_t>(edge_capacity),
        [&](std::uint64_t base, std::uint32_t count) {
        for (std::uint32_t local = 0; local < count; ++local) {
          const auto edge = base + local;
          const float weight = graph.weight(edge);
          if (weight < min_weight) continue;
          const auto ordinal = sample_edge++;
          const double period = max_weight /
            std::max(static_cast<double>(weight), 1e-6);
          if (!resident_metal_due(epoch, period)) continue;
          heads[active] = row;
          tails[active] = graph.neighbors[edge];
          negatives[active] = resident_metal_negatives(
            epoch, period, negative_sample_rate);
          ordinals[active] = ordinal;
          if (++active == edge_capacity) flush();
        }
      });
    }
    flush();
    Rcpp::checkUserInterrupt();
  }
  fastembedr_massive_umap_metal_download(
    context.get(), layout.data());
  const double peak_buffer_bytes = static_cast<double>(
    fastembedr_massive_umap_metal_peak_buffers(context.get()));
  context.reset();
  Rcpp::IntegerMatrix payload(n, dimensions);
  for (int row = 0; row < n; ++row) {
    for (int axis = 0; axis < dimensions; ++axis) {
      const float value = layout[
        static_cast<std::size_t>(row) * dimensions + axis];
      if (!std::isfinite(value)) Rcpp::stop(
        "Metal UMAP returned nonfinite coordinates.");
      int bits;
      std::memcpy(&bits, &value, sizeof(bits));
      payload(row, axis) = bits;
    }
  }
  Rcpp::S4 result("float32");
  result.slot("Data") = payload;
  result.attr("csr_offset_dtype") = "uint64";
  result.attr("metal_graph_input") = "resident_csr_wide_tiles";
  result.attr("metal_gpu_epochs") = n_epochs;
  result.attr("metal_positive_edges") =
    std::to_string(positive_edges);
  result.attr("metal_negative_samples") =
    std::to_string(negative_samples);
  result.attr("metal_cpu_warm_epochs") = 0;
  result.attr("metal_optimizer_pipeline") =
    "metal_wide_edge_tiles";
  result.attr("metal_allocated_bytes_observed") = peak_buffer_bytes;
  result.attr("metal_memory_measurement_scope") =
    "peak_owned_optimizer_buffers";
  return result;
}

// [[Rcpp::export]]
NumericMatrix knn_umap_refine_rows_metal_cpp(IntegerMatrix indices,
                                             SEXP distances,
                                             IntegerVector row_ids,
                                             NumericMatrix init_embedding,
                                             int n_epochs,
                                             double min_dist,
                                             int negative_sample_rate,
                                             double learning_rate,
                                             double repulsion_strength,
                                             int seed) {
  return knn_umap_refine_rows_metal_impl(
    indices,
    distances,
    row_ids,
    init_embedding,
    n_epochs,
    min_dist,
    negative_sample_rate,
    learning_rate,
    repulsion_strength,
    seed
  );
}

// [[Rcpp::export]]
NumericMatrix rsvd_multiply_metal_cpp(NumericMatrix left,
                                      NumericMatrix right,
                                      bool transpose_left) {
  return rsvd_multiply_metal_impl(left, right, transpose_left);
}

// [[Rcpp::export]]
NumericMatrix pca_project_block_metal_cpp(SEXP block,
                                          NumericMatrix loadings,
                                          NumericVector centers,
                                          NumericVector scales) {
  return pca_project_block_metal_impl(
    block, loadings, centers, scales
  );
}

// [[Rcpp::export]]
List pca_crossprod_block_metal_cpp(SEXP block, bool center) {
  return pca_crossprod_block_metal_impl(block, center);
}

// [[Rcpp::export]]
List pca_tsvd_metal_cpp(SEXP data,
                        int n_components,
                        bool center = true,
                        bool scale = false,
                        int seed = 4,
                        int oversample = 16,
                        int power = 1) {
  return pca_tsvd_metal_impl(
    data, n_components, center, scale, seed, oversample, power
  );
}

// [[Rcpp::export]]
List transform_tsne_metal_cpp(NumericMatrix reference_layout,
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
  return transform_tsne_metal_impl(
    reference_layout,
    indices,
    distances,
    y_init,
    init,
    initialization,
    perplexity,
    n_iter,
    early_exaggeration_iter,
    learning_rate,
    early_exaggeration,
    exaggeration,
    initial_momentum,
    final_momentum,
    max_grad_norm,
    max_step_norm,
    n_negatives,
    exact_repulsion_threshold,
    seed
  );
}

// [[Rcpp::export]]
List knn_tsne_opentsne_metal_cpp(IntegerMatrix indices,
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
  return knn_tsne_opentsne_metal_impl(
    indices,
    distances,
    y_init,
    init,
    n_components,
    perplexity,
    early_exaggeration_iter,
    n_iter,
    early_exaggeration,
    exaggeration,
    learning_rate,
    learning_rate_auto,
    initial_momentum,
    final_momentum,
    min_gain,
    max_step_norm,
    negative_gradient_method,
    seed,
    record_costs,
    auto_config,
    auto_iter_end
  );
}

// [[Rcpp::export]]
bool massive_tsne_mmap_fits_cpp(int rows, int dims, double edges,
                               double host_limit) {
  return massive_tsne_mmap_fits_impl(rows, dims, edges, host_limit);
}

// [[Rcpp::export]]
List massive_tsne_optimize_metal_cpp(
    std::string offsets_path, std::string indices_path,
    std::string weights_path, std::string init_path,
    std::string output_path, int n, int dims,
    int early_iter, int normal_iter,
    double early_exaggeration, double exaggeration,
    double learning_rate, bool learning_rate_auto,
    double initial_momentum, double final_momentum,
    double min_gain, double max_step_norm,
    int start_iter, std::string state_path,
    int checkpoint_every, SEXP checkpoint_callback,
    std::string graph_access, int edge_chunk_capacity,
    SEXP corrections = R_NilValue) {
  return massive_tsne_optimize_metal_impl(
    offsets_path, indices_path, weights_path, init_path,
    output_path, n, dims, early_iter, normal_iter,
    early_exaggeration, exaggeration, learning_rate,
    learning_rate_auto, initial_momentum, final_momentum,
    min_gain, max_step_norm, start_iter, state_path,
    checkpoint_every, checkpoint_callback,
    graph_access, edge_chunk_capacity, corrections);
}

#include <Rcpp.h>
#include "massive_umap_metal.h"

using Rcpp::IntegerMatrix;
using Rcpp::IntegerVector;
using Rcpp::List;
using Rcpp::NumericMatrix;
using Rcpp::NumericVector;

FastembedrUmapCompactResult fastembedr_massive_umap_metal_compact(
    int, int, int, double, double, double, double, int, std::uint64_t,
    bool, double, double, double, const std::string&,
    const FastembedrUmapCompactFill&, const FastembedrUmapCompactTail&,
    const std::function<void(std::int32_t*)>&,
    const std::function<std::uint64_t(const std::int32_t*)>&) {
  Rcpp::stop("Full-graph Metal UMAP requires macOS Metal.");
}

void fastembedr_massive_umap_metal_validate_device_layout(std::uint64_t) {
  Rcpp::stop("Full-graph Metal UMAP requires macOS Metal.");
}

void* fastembedr_massive_umap_metal_create_streamed(
    const MetalUmapLayoutReader&, std::uint64_t, int, int, int, int,
    double, double, double, double, int, std::uint32_t) {
  Rcpp::stop("Full-graph Metal UMAP requires macOS Metal.");
}

void fastembedr_massive_umap_metal_download_rows(
    void*, std::uint64_t, std::uint64_t, float*) {
  Rcpp::stop("Full-graph Metal UMAP requires macOS Metal.");
}

extern "C" void* fastembedr_massive_umap_metal_create(
    const float*, std::uint64_t, int, int, int, double, double, double,
    double, int, std::uint32_t) {
  Rcpp::stop("Full-graph Metal UMAP requires macOS Metal.");
}

extern "C" void fastembedr_massive_umap_metal_set_budget(
    void*, std::uint64_t) {
  Rcpp::stop("Full-graph Metal UMAP requires macOS Metal.");
}

extern "C" std::uint64_t fastembedr_massive_umap_metal_step(
    void*, const void*, const void*, const int*,
    const std::uint64_t*, int, int) {
  Rcpp::stop("Full-graph Metal UMAP requires macOS Metal.");
}

extern "C" void fastembedr_massive_umap_metal_download(
    void*, float*) {
  Rcpp::stop("Full-graph Metal UMAP requires macOS Metal.");
}

extern "C" std::uint64_t fastembedr_massive_umap_metal_peak_buffers(
    const void*) {
  Rcpp::stop("Native Metal full-graph UMAP is unavailable.");
}
extern "C" void fastembedr_massive_umap_metal_destroy(void*) {}

bool embedding_metal_available_impl() {
  return false;
}

NumericMatrix spectral_knn_init_metal_impl(IntegerMatrix,
                                           NumericMatrix,
                                           int,
                                           int,
                                           int) {
  Rcpp::stop("Metal spectral initialization is only available on macOS with Metal support.");
}

SEXP umap_csr_spectral_metal_impl(SEXP, IntegerVector, SEXP,
    int, int, int, double, bool, double) {
  Rcpp::stop("Metal CSR spectral initialization requires macOS Metal.");
}

List standardize_metal_impl(NumericMatrix) {
  Rcpp::stop("Metal preprocessing backend is only available on macOS with Metal support.");
}

NumericMatrix project_embedding_knn_metal_impl(NumericMatrix,
                                               IntegerMatrix,
                                               NumericMatrix) {
  Rcpp::stop("Metal projection backend is only available on macOS with Metal support.");
}

List project_embedding_affine_metal_impl(SEXP,
                                         SEXP,
                                         SEXP,
                                         IntegerMatrix,
                                         SEXP,
                                         int,
                                         double,
                                         double) {
  Rcpp::stop("Metal affine projection backend is only available on macOS with Metal support.");
}

NumericMatrix interpolate_landmark_layout_metal_impl(NumericMatrix,
                                                     IntegerVector,
                                                     IntegerMatrix,
                                                     NumericMatrix,
                                                     int) {
  Rcpp::stop("Metal landmark interpolation backend is only available on macOS with Metal support.");
}

NumericVector knn_structure_score_metal_impl(NumericMatrix,
                                             IntegerMatrix,
                                             IntegerVector,
                                             int,
                                             IntegerVector,
                                             int) {
  Rcpp::stop("Metal structure scoring backend is only available on macOS with Metal support.");
}

double silhouette_score_metal_impl(NumericMatrix,
                                   IntegerVector,
                                   int) {
  Rcpp::stop("Metal silhouette scoring backend is only available on macOS with Metal support.");
}

SEXP knn_embed_metal_csr_impl(SEXP,
                                       IntegerVector,
                                       SEXP,
                                       SEXP,
                                       int,
                                       int,
                                       double,
                                       double,
                                       double,
                                       double,
                                       int,
                                       int,
                                       int,
                                       int,
                                       double,
                                       double) {
  Rcpp::stop("Metal CSR embedding backend is only available on macOS with Metal support.");
}

NumericMatrix knn_umap_refine_rows_metal_impl(IntegerMatrix,
                                              SEXP,
                                              IntegerVector,
                                              NumericMatrix,
                                              int,
                                              double,
                                              int,
                                              double,
                                              double,
                                              int) {
  Rcpp::stop("Metal UMAP landmark refinement backend is only available on macOS with Metal support.");
}

NumericMatrix rsvd_multiply_metal_impl(NumericMatrix,
                                       NumericMatrix,
                                       bool) {
  Rcpp::stop("Metal RSVD matrix multiply is only available on macOS with Metal support.");
}

NumericMatrix pca_project_block_metal_impl(SEXP,
                                           NumericMatrix,
                                           NumericVector,
                                           NumericVector) {
  Rcpp::stop("Metal PCA block projection requires macOS Metal support.");
}

List pca_crossprod_block_metal_impl(SEXP, bool) {
  Rcpp::stop("Metal PCA block covariance requires macOS Metal support.");
}

List pca_tsvd_metal_impl(SEXP,
                         int,
                         bool,
                         bool,
                         int,
                         int,
                         int) {
  Rcpp::stop("Metal rSVD PCA is only available on macOS with Metal support.");
}

List transform_tsne_metal_impl(NumericMatrix,
                               IntegerMatrix,
                               NumericMatrix,
                               NumericMatrix,
                               bool,
                               std::string,
                               double,
                               int,
                               int,
                               double,
                               double,
                               double,
                               double,
                               double,
                               double,
                               double,
                               int,
                               int,
                               int) {
  Rcpp::stop("Metal t-SNE transform is only available on macOS with Metal support.");
}

List knn_tsne_opentsne_metal_impl(IntegerMatrix,
                                  SEXP,
                                  NumericMatrix,
                                  bool,
                                  int,
                                  double,
                                  int,
                                  int,
                                  double,
                                  double,
                                  double,
                                  bool,
                                  double,
                                  double,
                                  double,
                                  double,
                                  std::string,
                                  int,
                                  bool,
                                  bool,
                                  double) {
  Rcpp::stop("Metal t-SNE optimizer is only available on macOS with Metal support.");
}

bool massive_tsne_mmap_fits_impl(int, int, double, double) {
  Rcpp::stop("File-backed Metal t-SNE requires macOS with Metal support.");
}

List massive_tsne_optimize_metal_impl(
    const std::string&, const std::string&, const std::string&,
    const std::string&, const std::string&, int, int, int, int,
    double, double, double, bool, double, double, double,
    double, int, const std::string&, int, SEXP,
    const std::string&, int, SEXP) {
  Rcpp::stop("File-backed Metal t-SNE requires macOS with Metal support.");
}

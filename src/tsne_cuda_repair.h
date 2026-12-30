// SPDX-License-Identifier: MIT
#ifndef FASTEMBEDR_TSNE_CUDA_REPAIR_H
#define FASTEMBEDR_TSNE_CUDA_REPAIR_H

#include "embedding_neighbor_corrections.h"
#include "tsne_cuda_input.h"

// Validate the sparse replacements only after the entire original graph
// passed TsneUniformScan. No R calls are made on device upload workers.
inline TsneCudaCorrections resident_tsne_corrections(SEXP patch,
    int n, int k, const int* ids, const void* values, int base, bool uniform) {
  if (Rf_isNull(patch)) return {};
  if (base != 1 || !uniform || k != kTsneCompactDegree || n <= k ||
      TYPEOF(patch) != VECSXP || XLENGTH(patch) != 3 ||
      TYPEOF(Rf_getAttrib(patch, R_NamesSymbol)) != STRSXP ||
      Rf_any_duplicated(Rf_getAttrib(patch, R_NamesSymbol), FALSE))
    Rcpp::stop("Expected one-based, self-free t-SNE neighbor corrections.");
  const Rcpp::List input(patch);
  const SEXP rows = input["rows"], anchors = input["ids"];
  const SEXP dists = input["distances"];
  if (!Rf_isNull(Rf_getAttrib(rows, R_DimSymbol)) || !Rf_isMatrix(anchors) ||
      !Rf_isMatrix(dists))
    Rcpp::stop("Invalid t-SNE neighbor correction shape.");
  const EmbeddingNeighborCorrections edits(patch, n, k);
  if (edits.empty() || edits.first_slot() != k - 2)
    Rcpp::stop("Expected two t-SNE replacements per corrected row.");
  const auto positive = [&](int row, int col) {
    const auto pos = static_cast<std::size_t>(col) * n + row - 1;
    float d;
    std::memcpy(&d, static_cast<const char*>(values) + pos * sizeof(d),
      sizeof(d));
    return d > 0;
  };
  for (auto row = edits.first(1); row != edits.end(); ++row) {
    int original[kTsneCompactDegree];
    for (int col = 0; col < k; ++col) {
      original[col] = ids[static_cast<std::size_t>(col) * n + *row - 1];
      if (positive(*row, col))
        Rcpp::stop("t-SNE repair requires a duplicate-only row.");
    }
    if (!tsne_compact_ids_valid(original, *row - 1, 1, n))
      Rcpp::stop("Invalid original t-SNE correction row.");
    if (edits.distance(row, k - 2) > edits.distance(row, k - 1))
      Rcpp::stop("Unsorted t-SNE neighbor corrections.");
    for (int col = k - 2; col < k; ++col) {
      const int id = edits.id(row, col);
      if (std::find(original, original + k, id) != original + k)
        Rcpp::stop("t-SNE correction repeats an original neighbor.");
      // faissR excludes all verified duplicate-only rows from its search.
      if (std::binary_search(edits.first(1), edits.end(), id))
        Rcpp::stop("Duplicate-only t-SNE anchor.");
    }
  }
  return {INTEGER(rows), INTEGER(anchors), static_cast<int>(XLENGTH(rows))};
}
#endif

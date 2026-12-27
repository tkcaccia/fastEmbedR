#ifndef FASTEMBEDR_UMAP_RESIDENT_REPAIRS_H
#define FASTEMBEDR_UMAP_RESIDENT_REPAIRS_H

#include <Rcpp.h>
#include <cmath>
#include "massive_umap_cuda.h"

// Borrow the same sorted one-slot repair for the connectivity scan and the
// GPU upload. The R call owns all three arrays until the workers join.
inline UmapNeighborCorrections umap_repair_view(
    Rcpp::Nullable<Rcpp::List> patch, int n, int k, int base) {
  if (patch.isNull()) return {};
  const SEXP data = patch.get();
  if (base != 1 || k < 2 || TYPEOF(data) != VECSXP ||
      Rf_any_duplicated(Rf_getAttrib(data, R_NamesSymbol), FALSE))
    Rcpp::stop("Expected one-based CUDA neighbor corrections.");
  const Rcpp::List input(data);
  const SEXP rows = input["rows"], ids = input["idx"], dist = input["dist"];
  const auto cells = XLENGTH(rows);
  const auto column = [cells](SEXP x) {
    return TYPEOF(x) == REALSXP && Rf_isMatrix(x) && Rf_ncols(x) == 1 &&
      Rf_nrows(x) == cells && XLENGTH(x) == cells;
  };
  if (TYPEOF(rows) != REALSXP ||
      !Rf_isNull(Rf_getAttrib(rows, R_DimSymbol)) || cells < 1 || cells > n ||
      !column(ids) || !column(dist))
    Rcpp::stop("Expected one replacement per corrected CUDA neighbor row.");
  const UmapNeighborCorrections result{
    static_cast<int>(cells), REAL(rows), REAL(ids), REAL(dist)};
  int previous = 0;
  for (int i = 0; i < result.count; ++i) {
    const double row = result.rows[i], id = result.ids[i];
    const double d = result.distances[i];
    if (!(row > previous && row <= n && row == std::floor(row) &&
          id >= 1 && id <= n && id == std::floor(id) && id != row &&
          // Round to positive finite float32, excluding both midpoint ties.
          d > 0x1p-150 && d < 0x1.ffffffp127))
      Rcpp::stop("Invalid sorted CUDA neighbor correction.");
    previous = static_cast<int>(row);
  }
  return result;
}

#endif

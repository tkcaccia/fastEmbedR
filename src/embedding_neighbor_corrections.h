// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#ifndef FASTEMBEDR_EMBEDDING_NEIGHBOR_CORRECTIONS_H
#define FASTEMBEDR_EMBEDDING_NEIGHBOR_CORRECTIONS_H
#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

class EmbeddingNeighborCorrections {
 public:
  EmbeddingNeighborCorrections(SEXP corrections, std::uint64_t vertices,
      int k) : k_(k) {
    if (Rf_isNull(corrections)) return;
    const Rcpp::List data(corrections);
    const SEXP row_input = data["rows"], id_input = data["ids"],
      value_input = data["distances"];
    if (TYPEOF(row_input) != INTSXP || TYPEOF(id_input) != INTSXP ||
        TYPEOF(value_input) != REALSXP)
      Rcpp::stop("Invalid embedding graph correction types.");
    const Rcpp::IntegerVector rows(row_input);
    const Rcpp::IntegerMatrix ids(id_input);
    const Rcpp::NumericMatrix values(value_input);
    const int cols = ids.ncol();
    if (cols < 1 || cols > 3 || cols >= k_ || rows.size() != ids.nrow() ||
        ids.nrow() != values.nrow() || cols != values.ncol()) {
      Rcpp::stop("Invalid embedding graph correction dimensions.");
    }
    for (int i = 0; i < ids.nrow(); ++i) {
      if (rows[i] < 1 || static_cast<std::uint64_t>(rows[i]) > vertices ||
          (i && rows[i] <= rows[i - 1])) {
        Rcpp::stop("Invalid embedding graph correction row.");
      }
      for (int j = 0; j < cols; ++j) {
        const float value = static_cast<float>(values(i, j));
        if (ids(i, j) < 1 || ids(i, j) == rows[i] ||
            static_cast<std::uint64_t>(ids(i, j)) > vertices ||
            !std::isfinite(value) || value <= 0) {
          Rcpp::stop("Invalid embedding graph correction edge.");
        }
        for (int prior = 0; prior < j; ++prior)
          if (ids(i, j) == ids(i, prior))
            Rcpp::stop("Repeated embedding graph correction edge.");
      }
    }
    correction_count_ = ids.nrow();
    correction_slots_ = cols;
    correction_rows_ = INTEGER(rows);
    correction_ids_ = INTEGER(ids);
    correction_values_ = REAL(values);
  }

  bool empty() const { return correction_count_ == 0; }
  int first_slot() const { return k_ - correction_slots_; }
  const int* end() const {
    return empty() ? nullptr : correction_rows_ + correction_count_;
  }
  const int* first(std::uint64_t row) const {
    return empty() ? nullptr : std::lower_bound(correction_rows_, end(), row);
  }
  int id(const int* row, int col) const {
    return correction_ids_[index(row, col)];
  }
  float distance(const int* row, int col) const {
    return static_cast<float>(correction_values_[index(row, col)]);
  }

  void apply_ids(std::uint32_t* ids, std::uint64_t origin,
      std::uint64_t rows) const {
    for (auto row = first(origin + 1);
        row != end() && static_cast<std::uint64_t>(*row) - origin <= rows;
        ++row) {
      auto* neighbors = ids + (*row - origin - 1) * k_;
      for (int col = first_slot(); col < k_; ++col) {
        const auto target = static_cast<std::uint32_t>(id(row, col));
        if (std::find(neighbors, neighbors + col, target) != neighbors + col)
          Rcpp::stop("Embedding correction repeats a retained neighbor.");
        neighbors[col] = target;
      }
    }
  }

 private:
  std::ptrdiff_t index(const int* row, int col) const {
    return row - correction_rows_ +
      static_cast<std::ptrdiff_t>(col - first_slot()) * correction_count_;
  }
  int k_;
  const int* correction_rows_ = nullptr;
  const int* correction_ids_ = nullptr;
  const double* correction_values_ = nullptr;
  int correction_count_ = 0;
  int correction_slots_ = 0;
};

#endif

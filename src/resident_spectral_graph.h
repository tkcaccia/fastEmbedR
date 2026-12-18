#ifndef FASTEMBEDR_RESIDENT_SPECTRAL_GRAPH_H
#define FASTEMBEDR_RESIDENT_SPECTRAL_GRAPH_H

#include "resident_csr_view.h"

// Borrow the optimizer's validated CSR. The CUDA spectral kernels use
// one-based targets and zero-based offsets, regardless of storage.
class ResidentSpectralGraph {
  using Size = std::uint64_t;
  ResidentCsrView csr;

 public:
  ResidentSpectralGraph(SEXP offsets, Rcpp::IntegerVector neighbors,
                        SEXP weights) {
    const auto count = XLENGTH(offsets);
    if (count < 3 || count - 1 > INT_MAX)
      Rcpp::stop("Invalid resident CUDA spectral graph size.");
    csr = resident_csr_view(offsets, neighbors, weights, count - 1);
    resident_csr_max_weight(csr);
  }

  Size vertices() const { return csr.rows; }
  Size edges() const { return csr.edges; }
  Size offset(Size row) const { return csr.offset(static_cast<int>(row)); }
  static constexpr Size stored_index_size() { return 4; }

  Size bounded_rows(Size first, Size count, Size capacity) const {
    const auto start = first - 1;
    Size lo = 0, hi = std::min(count, vertices() - start);
    while (lo < hi) {
      const Size mid = lo + (hi - lo + 1) / 2;
      if (offset(start + mid) - offset(start) <= capacity) lo = mid;
      else hi = mid - 1;
    }
    if (!lo) Rcpp::stop("Resident spectral row exceeds CUDA tile capacity.");
    return lo;
  }

  template<class Consume>
  Size visit(Size first, Size count, Consume consume, bool) const {
    Size degree = 0;
    for (Size i = first; i < first + count; ++i) {
      const Size begin = offset(i - 1), end = offset(i);
      degree = std::max(degree, end - begin);
      for (Size j = begin; j < end; ++j)
        consume(i, csr.neighbors[j] + 1, csr.weight(j), j);
    }
    return degree;
  }

  void read_offsets(Size first, Size count, void* dst) const {
    auto* out = static_cast<Size*>(dst);
    for (Size i = 0; i < count; ++i) out[i] = offset(first + i);
  }

  void read_edges(Size first, Size count, void* ids, void* values) const {
    auto* targets = static_cast<std::uint32_t*>(ids);
    auto* weights = static_cast<float*>(values);
    for (Size i = 0; i < count; ++i) {
      targets[i] = csr.neighbors[first + i] + 1;
      weights[i] = csr.weight(first + i);
    }
  }
};
#endif

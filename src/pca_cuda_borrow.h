// SPDX-License-Identifier: MIT
#ifndef FASTEMBEDR_PCA_CUDA_BORROW_H
#define FASTEMBEDR_PCA_CUDA_BORROW_H
#include <cstddef>

// A synchronous faissR operation on the unmodified, column-major PCA
// input. The device matrix remains owned by this call to PCA.
struct CudaPcaBorrow {
  using Run = int (*)(void*, const float*, const float*, int, int,
                      char*, std::size_t);
  Run run = nullptr;
  void* plan = nullptr;
};
#endif

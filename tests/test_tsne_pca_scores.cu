// Compile with nvcc -std=c++17, then run on one CUDA device.
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include "../src/tsne_pca_scores.cuh"

static void check(cudaError_t result) {
  if (result != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(result));
}

template <int dims>
static void verify() {
  constexpr int n = 257;
  float *x, *y;
  int* status;
  check(cudaMallocManaged(&x, n * dims * sizeof(float)));
  check(cudaMallocManaged(&y, n * dims * sizeof(float)));
  check(cudaMallocManaged(&status, sizeof(int)));
  for (int i = 0; i < n * dims; ++i) x[i] = float(i) - 128.5f;
  const auto copy = [&]() {
    check(cudaMemset(status, 0, sizeof(int)));
    tsne_copy_pca_scores<dims><<<2, 256>>>(x, y, n, status);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
  };
  const float bad[] = {NAN, INFINITY, -INFINITY};
  for (int col = 0; col < dims; ++col) {
    const int pos = (col + 1) * n - 1;
    const float saved = x[pos];
    for (float value : bad) {
      x[pos] = value;
      copy();
      if (*status != tsne_bad_pca ||
          !std::strstr(tsne_setup_error(*status), "finite"))
        throw std::runtime_error("Invalid PCA score went undetected");
    }
    x[pos] = saved;
  }
  copy();
  if (*status) throw std::runtime_error("Valid scores rejected");
  for (int i = 0; i < n; ++i) {
    for (int d = 0; d < dims; ++d) {
      const float expected = x[d * n + i];
      if (y[i * dims + d] != expected)
        throw std::runtime_error("Wrong PCA score or stride");
    }
  }
  check(cudaFree(x));
  check(cudaFree(y));
  check(cudaFree(status));
}

int main() {
  verify<2>();
  verify<3>();
}

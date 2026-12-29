#pragma once

// Report invalid device scores through the pre-optimization setup check.
constexpr int tsne_bad_pca = 3;

template <int dims>
__global__ void tsne_copy_pca_scores(const float* scores, float* y,
    int n, int* invalid) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n) return;
  for (int d = 0; d < dims; ++d) {
    const float v = scores[static_cast<std::size_t>(d) * n + row];
    if (!isfinite(v)) atomicExch(invalid, tsne_bad_pca);
    y[static_cast<std::size_t>(row) * dims + d] = v;
  }
}

static const char* tsne_setup_error(int error) {
  if (error == tsne_bad_pca) return "CUDA t-SNE PCA scores must be finite";
  return error == 2 ?
    "CUDA t-SNE requires a valid non-self neighbor in every row" :
    "invalid CUDA t-SNE neighbor or distance";
}

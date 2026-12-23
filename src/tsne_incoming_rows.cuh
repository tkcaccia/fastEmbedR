// SPDX-License-Identifier: MIT
// Each directed edge contributes once at each endpoint. Keep duplicates,
// including reciprocal links, and never update a remote gradient entry.
using TsneOffset = unsigned long long;

struct TsneIncoming {
  int* out = nullptr;
  int* in = nullptr;
  TsneOffset* row = nullptr;
};

// Transpose the column-major R matrix while counting incoming neighbors.
// tsne_host_affinity has already checked the index base and self links.
__global__ void tsne_count_incoming(const int* ids, int* out,
    TsneOffset* count, int n, int k, int base) {
  const auto p = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= std::size_t(n) * k) return;
  const int j = ids[p] - base;
  out[(p % n) * k + p / n] = j;
  atomicAdd(count + j, 1ull);
}

__global__ void tsne_fill_incoming(TsneIncoming graph, TsneOffset* cursor,
    int n, int k) {
  const auto p = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= std::size_t(n) * k) return;
  const int j = graph.out[p];
  graph.in[graph.row[j] + atomicAdd(cursor + j, 1ull)] = int(p / k);
}

// Reuse optimizer buffers before initialization and the original ID storage
// after the transpose. The only persistent extra space is one ID per edge
// and one 64-bit offset per row plus a sentinel.
static int tsne_build_incoming(TsneIncoming graph, float* grad, float* xy,
    int n, int k, int base, unsigned blocks, int threads) {
  auto* count = reinterpret_cast<TsneOffset*>(grad);
  const auto bytes = sizeof(TsneOffset) * n;
  if (check_cuda(cudaMemset(count, 0, bytes), "clear in-degrees") ||
      check_cuda(cudaMemset(graph.row, 0, sizeof(TsneOffset)),
                 "first incoming offset")) return 1;
  tsne_count_incoming<<<blocks, threads>>>(graph.in, graph.out, count,
                                          n, k, base);
  if (check_cuda(cudaGetLastError(), "count incoming neighbors")) return 1;
  std::size_t scratch = bytes;
  if (check_cuda(cub::DeviceScan::InclusiveSum(
        xy, scratch, count, graph.row + 1, n), "scan incoming counts") ||
      check_cuda(cudaMemset(count, 0, bytes), "clear incoming cursor"))
    return 1;
  tsne_fill_incoming<<<blocks, threads>>>(graph, count, n, k);
  return check_cuda(cudaGetLastError(), "fill incoming neighbors");
}

__global__ void tsne_gather_incoming(TsneIncoming graph, const float2* xy,
    float2* grad, int n, int k, float mass) {
  const int i = int(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (i >= n) return;
  const int lane = threadIdx.x % 32;
  const float2 a = xy[i];
  const auto first = graph.row[i];
  const auto degree = graph.row[i + 1] - first + k;
  float x = 0.0f, y = 0.0f;
  for (TsneOffset p = lane; p < degree; p += 32) {
    const int j = p < k ? graph.out[std::size_t(i) * k + p] :
      graph.in[first + p - k];
    const float2 b = xy[j];
    const float dx = a.x - b.x, dy = a.y - b.y;
    const float w = mass * (1.0f / (1.0f + dx * dx + dy * dy));
    x += dx * w;
    y += dy * w;
  }
  for (int s = 16; s; s /= 2) {
    x += __shfl_down_sync(0xffffffffu, x, s);
    y += __shfl_down_sync(0xffffffffu, y, s);
  }
  if (!lane) {
    const auto old = grad[i];
    grad[i] = make_float2(old.x + x, old.y + y);
  }
}

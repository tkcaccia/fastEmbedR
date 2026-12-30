// SPDX-License-Identifier: MIT
// Each directed edge contributes once at each endpoint. Keep duplicates,
// including reciprocal links, and never update a remote gradient entry.
using TsneOffset = unsigned long long;

struct TsneIncoming {
  int* out = nullptr;
  int* in = nullptr;
  TsneOffset* row = nullptr;
};

#include "tsne_order_keys.cuh"
#include "tsne_vote_order.cuh"

// Sort reverse IDs once on each device. Repeated IDs are retained.
template<typename Size>
__device__ __forceinline__ void tsne_order_long_row(int* keys, Size count,
    int lane) {
  for (Size half = 1; half < count; half *= 2) {
    const Size span = ((count - 1) | (2 * half - 1)) + 1;
    for (Size step = half; step; step /= 2) {
      const Size mask = step == half ? 2 * step - 1 : step;
      for (Size pair = lane; pair < span / 2; pair += 32) {
        const Size lo = pair + (pair & ~(step - 1));
        const Size hi = lo ^ mask;
        if (hi < count) {
          const int a = keys[lo], b = keys[hi];
          if (a > b) {
            keys[lo] = b;
            keys[hi] = a;
          }
        }
      }
      __syncwarp();
    }
  }
}

__global__ void tsne_order_sources(TsneIncoming graph, int rows) {
  __shared__ int scratch[8][256];
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const auto i = TsneOffset(blockIdx.x) * 8 + warp;
  if (i >= TsneOffset(rows)) return;
  const auto start = graph.row[i];
  const auto count = graph.row[i + 1] - start;
  if (count < 2) return;
  auto* keys = graph.in + start;
  if (count <= 32) {
    int x = lane < int(count) ? keys[lane] : INT_MAX;
    for (int half = 1; half < int(count); half *= 2) {
      for (int step = half; step; step /= 2) {
        const int mask = step == half ? 2 * step - 1 : step;
        const int y = __shfl_xor_sync(0xffffffffu, x, mask);
        if ((lane & step) ? y > x : y < x) x = y;
      }
    }
    if (lane < int(count)) keys[lane] = x;
  } else if (count <= 256) {
    auto* local = scratch[warp];
    for (int j = lane; j < int(count); j += 32) local[j] = keys[j];
    __syncwarp();
    tsne_order_long_row(local, int(count), lane);
    for (int j = lane; j < int(count); j += 32) keys[j] = local[j];
  } else {
    // The tail needs no degree limit, padding or global work array.
    tsne_order_long_row(keys, count, lane);
  }
}

static int tsne_order_incoming(TsneIncoming graph, int rows,
    cudaStream_t stream) {
  if (rows <= 0) return 0;
  tsne_order_sources<<<(rows - 1) / 8 + 1, 256, 0, stream>>>(graph, rows);
  return check_cuda(cudaGetLastError(), "order incoming t-SNE sources");
}

// Transpose the column-major R matrix while counting incoming neighbors.
// tsne_host_affinity has already checked the index base and self links.
__global__ void tsne_count_incoming(const int* ids, int* out,
    TsneOffset* count, int n, int k, int base,
    const int* inverse = nullptr) {
  const auto p = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= std::size_t(n) * k) return;
  const int j = ids[p] - base;
  const auto dst = inverse ? std::size_t(inverse[p % n]) : p % n;
  const int target = inverse ? inverse[j] : j;
  out[dst * k + p / n] = target;
  if (count) atomicAdd(count + target, 1ull);
}

__global__ void tsne_fill_incoming(TsneIncoming graph, TsneOffset* cursor,
    int n, int k, const int* order) {
  const auto p = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= std::size_t(n) * k) return;
  const int j = graph.out[p];
  // Keep canonical source IDs until the original tie order is fixed.
  const int source = order ? order[p / k] : int(p / k);
  graph.in[graph.row[j] + atomicAdd(cursor + j, 1ull)] = source;
}

// Reuse optimizer buffers before initialization and the original ID storage
// after the transpose. Keep one extra ID per edge, 64-bit row offsets and
// a sentinel. Ordering adds one ID and one float2 per row for packed reads.
static int tsne_build_incoming(TsneIncoming graph, float* grad, float* xy,
    int n, int k, int base, unsigned blocks, int threads,
    const int* order, const int* inverse) {
  auto* count = reinterpret_cast<TsneOffset*>(grad);
  const auto bytes = sizeof(TsneOffset) * n;
  if (check_cuda(cudaMemset(count, 0, bytes), "clear in-degrees") ||
      check_cuda(cudaMemset(graph.row, 0, sizeof(TsneOffset)),
                 "first incoming offset")) return 1;
  tsne_count_incoming<<<blocks, threads>>>(graph.in, graph.out, count,
                                          n, k, base, inverse);
  if (check_cuda(cudaGetLastError(), "count incoming neighbors")) return 1;
  std::size_t scratch = bytes;
  if (check_cuda(cub::DeviceScan::InclusiveSum(
        xy, scratch, count, graph.row + 1, n), "scan incoming counts") ||
      check_cuda(cudaMemset(count, 0, bytes), "clear incoming cursor"))
    return 1;
  tsne_fill_incoming<<<blocks, threads>>>(graph, count, n, k, order);
  // Device scheduling determines fill order. Match the sharded gather
  // before accumulating float32 attraction over many iterations.
  if (check_cuda(cudaGetLastError(), "fill incoming neighbors")) return 1;
  if (tsne_order_incoming(graph, n, nullptr)) return 1;
  if (!order) return 0;
  tsne_keys::relocate<<<blocks, threads>>>(
    graph, inverse, std::size_t(n) * k, 0);
  return check_cuda(cudaGetLastError(), "map t-SNE incoming IDs");
}

__global__ void tsne_gather_incoming(TsneIncoming graph, const float2* xy,
    float2* grad, int n, int k, float mass, const int* order) {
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
    const int row = order ? order[i] : i;
    const auto old = grad[row];
    grad[row] = make_float2(old.x + x, old.y + y);
  }
}

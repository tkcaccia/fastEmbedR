// SPDX-License-Identifier: MIT
// Permute complete rows, preserving the order of both lists. After this
// operation the warp's output still goes to the original coordinate row.
namespace tsne_rows {
using tsne_keys::K;
struct Part {
  TsneIncoming graph;
  int first, rows;
  std::size_t edges;
  const int *order, *selected;
  __device__ int source(int pos) const {
    return order[selected ? selected[pos] : first + pos] - first;
  }
};

__global__ void count(Part a, TsneOffset* row) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= a.rows) return;
  const auto i = a.source(p);
  row[p + 1] = a.graph.row[i + 1] - a.graph.row[i];
}

template<bool Incoming>
__global__ void reorder(Part a, const TsneOffset* row, int* dst,
                        std::size_t limit = 0, int* spill = nullptr) {
  const int p = blockIdx.x * 8 + threadIdx.x / 32;
  if (p >= a.rows) return;
  const int lane = threadIdx.x % 32;
  const int i = a.source(p);
  const auto& g = a.graph;
  if (Incoming) {
    const auto start = g.row[i] - g.row[0];
    for (TsneOffset j = lane; j < row[p + 1] - row[p]; j += 32) {
      const auto at = row[p] + j;
      const int id = g.in[start + j];
      if (spill && at >= limit) spill[at - limit] = id;
      else dst[at] = id;
    }
  } else if (lane < K) {
    dst[std::size_t(p) * K + lane] =
      g.out[std::size_t(i) * K + lane];
  }
}

// Pack one direction at a time. With two owners, borrow the old column
// IDs and spill only into the lower half of current. The upper half still
// holds the permutation. After helper assignment on larger teams the
// entire contiguous four-vector state is free instead.
static int pack(Part a, MassiveTsneCudaContext& w, void* workspace,
                std::size_t padded, double& used, int* columns = nullptr) {
  used = 0;
  if (a.rows <= 0) return 0;
  const auto n = std::size_t(a.rows);
  const auto out = n * K;
  const auto items = std::max(a.edges, out);
  const auto bytes = (n + 1) * sizeof(TsneOffset);
  const auto offset = align_bytes(bytes);
  const auto capacity = columns ? out : 8 * padded;
  const auto prefix = std::min(capacity, a.edges);
  const auto spill = a.edges - prefix;
  const auto room = padded * sizeof(float2);
  if (out > capacity || spill > (columns ? padded : 0) || offset > room)
    return 0;
  auto* row = static_cast<TsneOffset*>(workspace);
  auto* state = reinterpret_cast<int*>(w.current);
  auto* ids = columns ? columns : state;
  auto* tmp = static_cast<unsigned char*>(workspace) + offset;
  const auto stream = w.stream;
  std::size_t scratch = 0;
  if (check_cuda(cub::DeviceScan::InclusiveSum(nullptr, scratch,
        row + 1, row + 1, a.rows, stream), "size t-SNE row scan"))
    return 1;
  if (scratch > room - offset) return 0;
  if (check_cuda(cudaMemsetAsync(row, 0, sizeof(*row), stream),
        "reset t-SNE row offsets")) return 1;
  count<<<(n + 255) / 256, 256, 0, stream>>>(a, row);
  if (check_cuda(cudaGetLastError(), "count reordered t-SNE edges") ||
      check_cuda(cub::DeviceScan::InclusiveSum(tmp, scratch,
        row + 1, row + 1, a.rows, stream), "scan reordered t-SNE rows"))
    return 1;
  reorder<false><<<(n + 7) / 8, 256, 0, stream>>>(a, row, ids);
  if (check_cuda(cudaGetLastError(), "order outgoing t-SNE IDs") ||
      check_cuda(cudaMemcpyAsync(a.graph.out, ids, out * sizeof(int),
        cudaMemcpyDeviceToDevice, stream), "store outgoing t-SNE IDs"))
    return 1;
  if (a.edges) {
    reorder<true><<<(n + 7) / 8, 256, 0, stream>>>(
      a, row, ids, capacity, spill ? state : nullptr);
    if (check_cuda(cudaGetLastError(), "order incoming t-SNE IDs") ||
        check_cuda(cudaMemcpyAsync(a.graph.in, ids, prefix * sizeof(int),
          cudaMemcpyDeviceToDevice, stream), "store incoming t-SNE IDs"))
      return 1;
    if (spill && check_cuda(cudaMemcpyAsync(a.graph.in + prefix, state,
          spill * sizeof(int), cudaMemcpyDeviceToDevice, stream),
          "store t-SNE incoming tail")) return 1;
  }
  used = double(items * sizeof(int) + offset + scratch);
  return check_cuda(cudaMemcpyAsync(a.graph.row, row, bytes,
    cudaMemcpyDeviceToDevice, stream), "store reordered t-SNE offsets");
}

static int prepare(MassiveTsneMultiCudaContext& c, double* info) {
  const auto ranks = c.devices.size();
  if (!c.grid_bytes || (ranks != 4 && ranks != 8)) return 0;
  const auto padded = ranks * c.block_rows;
  const auto stride = align_bytes(padded * sizeof(float2));
  for (std::size_t r = 0; r < ranks; ++r) {
    auto& s = c.knn_shards[r];
    auto& a = s.assist;
    auto& w = *c.workers[r];
    if (check_cuda(cudaSetDevice(c.devices[r]), "prepare t-SNE rows"))
      return 1;
    const auto base = reinterpret_cast<std::uintptr_t>(w.current);
    if (reinterpret_cast<std::uintptr_t>(w.gradient) != base + stride ||
        reinterpret_cast<std::uintptr_t>(w.gains) != base + 2 * stride ||
        reinterpret_cast<std::uintptr_t>(w.update) != base + 3 * stride)
      continue;
    double& main = info[3 * ranks + r];
    double& help = info[4 * ranks + r];
    if (r || !a.selected) {
      Part p{s.incoming, s.first, s.rows, std::size_t(s.incoming_edges),
        s.order, nullptr};
      if (pack(p, w, s.grouped, padded, main)) return 1;
      s.ordered_rows = main > 0;
    }
    if (a.selected) {
      Part p{a.graph, a.first, a.rows, std::size_t(a.edges),
        s.order, a.selected};
      if (pack(p, w, s.grouped, padded, help)) return 1;
      a.ordered_rows = help > 0;
    }
    if (main == 0 && help == 0) continue;
    // All rows, including the last owner's padding, start at rest.
    if (check_cuda(cudaMemsetAsync(w.current, 0, 4 * stride, w.stream),
          "reset t-SNE state")) return 1;
    fill_float_kernel<<<(2 * padded + 255) / 256, 256, 0, w.stream>>>(
      w.gains, 2 * padded, 1.0f);
    if (check_cuda(cudaGetLastError(), "reset t-SNE gain")) return 1;
  }
  // Finish all graphs before charging time to the initial layout upload.
  for (std::size_t r = 0; r < ranks; ++r) {
    if (info[3 * ranks + r] == 0 && info[4 * ranks + r] == 0) continue;
    if (check_cuda(cudaSetDevice(c.devices[r]), "finish t-SNE rows") ||
        check_cuda(cudaStreamSynchronize(c.workers[r]->stream),
          "finish t-SNE row ordering")) return 1;
  }
  return 0;
}
}  // namespace tsne_rows

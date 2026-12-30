// SPDX-License-Identifier: MIT
// Rank zero owns the global FFT. Delegate complete attraction rows only.
// Coordinates, optimizer state, interpolation and centering keep their owners.
namespace tsne_assist {
// The preceding iteration's timers have been consumed. Reuse the two
// events until centering starts. Only the helper slice is ready here.
static int mark_ready(MassiveTsneMultiCudaContext& c, int rank) {
  if (!rank || !c.deposit_bytes) return 0;
  auto& w = *c.workers[rank];
  const auto event = c.knn_shards[rank].centered;
  return check_cuda(cudaEventRecord(event, w.stream),
      "mark t-SNE helper ready") ||
    check_cuda(cudaStreamWaitEvent(w.grid_stream.get(), event, 0),
      "wait for t-SNE helper");
}

#if NCCL_MAJOR > 2 || (NCCL_MAJOR == 2 && NCCL_MINOR >= 7)

// Balance logical bytes, independent of the input or timing samples.
// One owner reads all coordinates and four real values for sum Q, plus
// five forward and four inverse complex transforms, one read and write
// each. Every row has K outgoing and, on average, K incoming endpoints.
// Helpers send one float2 per delegated row back to the FFT owner.
static TsneOffset fft_bytes(int n, int fft_size) {
  const auto field = TsneOffset(fft_size) * fft_size;
  return n * (sizeof(float2) + 4 * sizeof(float)) +
    2 * (5 + 4) * field * sizeof(cufftComplex);
}

static int moved_rows(int n, int block, int ranks, int fft_size) {
  const auto global = fft_bytes(n, fft_size);
  const auto xy = sizeof(float2);
  const auto row = 2 * tsne_keys::K * (sizeof(int) + xy);
  // Equate root work after delegation to the mean peer workload.
  const auto pad = std::uint64_t(block) * ranks - n;
  const auto extra = global * (ranks - 1) + pad * row;
  const auto shift = ranks * row - (ranks - 2) * xy;
  return int(std::min<std::uint64_t>(block - 1, extra / shift));
}

struct Limit {
  TsneOffset space, work;
  int wave;
};

struct Plan {
  int first[9];
  TsneOffset start[9];
};

static TsneOffset credit(int rows, std::size_t padded, std::size_t free) {
  const auto ids = std::size_t(rows) * tsne_keys::K * sizeof(int);
  const auto used = padded * (sizeof(float2) + sizeof(int));
  return ids < used ? 0 : std::min(ids - used, free - free / 20);
}

__host__ __device__ static TsneOffset cost(int rows, TsneOffset edges) {
  return (TsneOffset(rows) * tsne_keys::K + edges) *
    (sizeof(int) + sizeof(float2));
}

__host__ __device__ static TsneOffset bytes(int rows, TsneOffset edges) {
  return (TsneOffset(rows) + 1) * sizeof(TsneOffset) +
    rows * (sizeof(float2) + sizeof(int)) +
    (TsneOffset(rows) * tsne_keys::K + edges) * sizeof(int);
}

// For fixed end, storage and work increase monotonically with length.
// Do this once before training. No host copy of the incoming offsets.
__host__ __device__ static Plan assign(const TsneOffset* row, int n,
    int moved, int ranks, const Limit* limits) {
  Plan plan{};
  plan.start[0] = row[0];
  plan.first[ranks] = n;
  plan.start[ranks] = row[n];
  for (int r = ranks - 1; r >= 1; --r) {
    const auto end = plan.first[r + 1];
    const auto limit = limits[r];
    int lo = 0;
    int hi = int(TsneOffset(moved) * r / (ranks - 1) -
      TsneOffset(moved) * (r - 1) / (ranks - 1));
    while (lo < hi) {
      const int count = lo + (hi - lo + 1) / 2;
      const auto edges = row[end] - row[end - count];
      if (edges <= row[n] && bytes(count, edges) <= limit.space &&
          cost(count, edges) + count * sizeof(float2) < limit.work)
        lo = count;
      else
        hi = count - 1;
    }
    plan.first[r] = end - lo;
    plan.start[r] = row[end - lo];
  }
  return plan;
}

struct Limits { Limit rank[8]; };

__global__ void split(const TsneOffset* row, int n, int moved, int ranks,
                      Limits limits, Plan* plan) {
  *plan = assign(row, n, moved, ranks, limits.rank);
}

__global__ void label(const int* perm, int rows, unsigned* keys, int* ids,
                      Plan plan, int ranks) {
  const int p = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (p >= rows) return;
  unsigned owner = 0;
  while (owner + 1 < unsigned(ranks) && perm[p] >= plan.first[owner + 1])
    ++owner;
  keys[p] = owner;
  ids[p] = p;
}

static void exchange(MassiveTsneMultiCudaContext& c, int src, int dst,
    const void* from, void* to, std::size_t bytes, ncclResult_t& first,
    cudaStream_t sender = nullptr) {
  if (!bytes) return;
  // Submit both peers even if the sender returns an error.
  const auto send = ncclSend(from, bytes, ncclUint8, dst,
    c.comms[src], sender ? sender : c.workers[src]->stream);
  const auto recv = ncclRecv(to, bytes, ncclUint8, src,
    c.comms[dst], c.workers[dst]->stream);
  if (first == ncclSuccess) first = send == ncclSuccess ? recv : send;
}

static int distribute(MassiveTsneMultiCudaContext& c) {
  const auto& root = c.knn_shards[0].assist;
  return tsne_nccl_group(c, "distribute t-SNE slices", [&](int r) {
    if (!r) return ncclSuccess;
    const auto& a = c.knn_shards[r].assist;
    ncclResult_t first = ncclSuccess;
    exchange(c, 0, r, root.graph.row + a.first, a.graph.row,
      (a.rows + 1) * sizeof(TsneOffset), first);
    exchange(c, 0, r, root.graph.out + std::size_t(a.first) * 30,
      a.graph.out, std::size_t(a.rows) * 30 * sizeof(int), first);
    if (a.edges)
      exchange(c, 0, r, root.graph.in + a.begin, a.graph.in,
        a.edges * sizeof(int), first);
    exchange(c, 0, r, root.selected + a.first, a.selected,
      a.rows * sizeof(int), first);
    return first;
  });
}

static int prepare(MassiveTsneMultiCudaContext& c, double* info) {
  const int ranks = int(c.devices.size());
  if (ranks != 4 && ranks != 8) return 0;
  const int n = c.block_rows;
  const int moved = moved_rows(c.n, n, ranks, c.workers[0]->fft_size);
  if (moved < ranks - 1) return 0;
  const auto padded = std::size_t(ranks) * n;
  auto& root = c.knn_shards[0];
  auto& w = *c.workers[0];
  const auto stream = w.stream;
  if (check_cuda(cudaSetDevice(c.devices[0]), "select t-SNE root"))
    return 1;
  // Both workspaces are scratch until the initial coordinates arrive.
  auto* keys = reinterpret_cast<unsigned*>(w.current);
  auto* sorted = keys + n;
  auto* ids = reinterpret_cast<int*>(w.gradient);
  int* output = ids + n;
  std::size_t scratch = 0;
  if (check_cuda(cub::DeviceRadixSort::SortPairs(nullptr, scratch,
        keys, sorted, ids, output, n, 0, 3, stream),
        "size t-SNE row selection")) return 1;
  if (scratch > padded * sizeof(float2)) return 0;
  Limits limits{};
  const auto peak = fft_bytes(c.n, w.fft_size) + cost(n, root.incoming_edges);
  for (int r = 0; r < ranks; ++r) {
    const auto& s = c.knn_shards[r];
    std::size_t free, total;
    int sm;
    if (check_cuda(cudaSetDevice(c.devices[r]), "check t-SNE peer") ||
        check_cuda(cudaMemGetInfo(&free, &total), "check t-SNE room") ||
        check_cuda(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount,
          c.devices[r]), "check t-SNE compute units")) return 1;
    const auto load = cost(s.rows, s.incoming_edges);
    // One block covers eight rows. Skip helpers below a full SM wave.
    if (load >= peak || sm <= 0 || sm > n / 8) return 0;
    limits.rank[r] = {credit(s.rows, padded, free), peak - load, 8 * sm};
  }
  if (check_cuda(cudaSetDevice(c.devices[0]), "plan t-SNE slices")) return 1;
  Plan plan;
  auto* tmp = reinterpret_cast<Plan*>(root.grouped);
  if (sizeof(plan) > padded * sizeof(float2)) return 0;
  split<<<1, 1, 0, stream>>>(root.incoming.row, n, moved, ranks, limits, tmp);
  if (check_cuda(cudaGetLastError(), "split t-SNE rows") ||
      check_cuda(cudaMemcpyAsync(&plan, tmp, sizeof(plan),
        cudaMemcpyDeviceToHost, stream), "inspect t-SNE slices") ||
      check_cuda(cudaStreamSynchronize(stream), "inspect root rows"))
    return 1;
  const auto* starts = plan.start;
  if (starts[0] || starts[ranks] != root.incoming_edges) {
    set_embedding_error("Invalid t-SNE root row offsets.");
    return 1;
  }
  for (int r = 0; r < ranks; ++r) {
    auto& a = c.knn_shards[r].assist;
    if (starts[r] > starts[r + 1] || starts[r + 1] > starts[ranks]) {
      set_embedding_error("Inconsistent t-SNE slice offsets.");
      return 1;
    }
    a.first = plan.first[r];
    a.rows = plan.first[r + 1] - a.first;
    a.begin = starts[r];
    a.edges = starts[r + 1] - a.begin;
    a.bytes = r ? bytes(a.rows, a.edges) : n * sizeof(int);
    const auto& limit = limits.rank[r];
    if (a.rows < limit.wave || a.bytes > limit.space) return 0;
  }
  for (int r = 0; r < ranks; ++r) {
    auto& a = c.knn_shards[r].assist;
    if (check_cuda(cudaSetDevice(c.devices[r]), "allocate t-SNE peer") ||
        check_cuda(cudaMalloc(&a.allocation, a.bytes), "t-SNE slice"))
      return 1;
    if (r) {
      a.graph.row = static_cast<TsneOffset*>(a.allocation);
      a.result = reinterpret_cast<float2*>(a.graph.row + a.rows + 1);
      a.selected = reinterpret_cast<int*>(a.result + a.rows);
      a.graph.out = a.selected + a.rows;
      a.graph.in = a.graph.out + std::size_t(a.rows) * 30;
    } else {
      a.selected = static_cast<int*>(a.allocation);
      a.result = reinterpret_cast<float2*>(w.gradient);
      a.graph = root.incoming;
    }
    info[r] = a.rows;
    info[r + ranks] = double(a.edges);
    info[r + 2 * ranks] = double(a.bytes);
  }
  if (check_cuda(cudaSetDevice(c.devices[0]), "label t-SNE root")) return 1;
  label<<<(n - 1) / 256 + 1, 256, 0, stream>>>(
    root.order, n, keys, ids, plan, ranks);
  return check_cuda(cudaGetLastError(), "label t-SNE slices") ||
    check_cuda(cub::DeviceRadixSort::SortPairs(root.grouped, scratch,
      keys, sorted, ids, root.assist.selected, n, 0, 3, stream),
      "select t-SNE rows") || distribute(c);
}

// Each helper writes a disjoint, complete range on the owner. The FFT
// stream packs the grid beyond the owner's range, never over these rows.
static int collect(MassiveTsneMultiCudaContext& c) {
  auto* dest = c.knn_shards[0].assist.result;
  // The grid stream has finished the integer reduction and waits only
  // for the helper slice. Its send can overlap the peer's own rows.
  if (tsne_nccl_group(c, "return t-SNE gradients", [&](int r) {
    if (!r) return ncclSuccess;
    const auto& a = c.knn_shards[r].assist;
    ncclResult_t first = ncclSuccess;
    exchange(c, r, 0, a.result, dest + a.first, a.rows * sizeof(float2),
      first, c.deposit_bytes ? c.workers[r]->grid_stream.get() : nullptr);
    return first;
  })) return 1;
  if (!c.deposit_bytes) return 0;
  // Join before the next broadcast reuses the peer communicator.
  for (int r = 1; r < int(c.devices.size()); ++r) {
    auto& w = *c.workers[r];
    const auto sent = c.knn_shards[r].gathered;
    if (check_cuda(cudaSetDevice(c.devices[r]), "select t-SNE helper") ||
        check_cuda(cudaEventRecord(sent, w.grid_stream.get()),
          "mark t-SNE helper sent") ||
        check_cuda(cudaStreamWaitEvent(w.stream, sent, 0),
          "join t-SNE helper send")) return 1;
  }
  return 0;
}
#else
static int prepare(MassiveTsneMultiCudaContext&, double*) { return 0; }
static int collect(MassiveTsneMultiCudaContext&) { return 1; }
#endif
}  // namespace tsne_assist

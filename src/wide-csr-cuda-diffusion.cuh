// Resident 2D UMAP diffusion on sharded wide CSR graphs.
#ifdef FASTEMBEDR_HAS_NCCL
namespace {

using DiffusionClock = std::chrono::steady_clock;

double diffusion_seconds(DiffusionClock::time_point start) {
  return std::chrono::duration<double>(DiffusionClock::now() - start).count();
}

__global__ void wide_diffusion_rows(
    int first, int rows, const std::uint64_t* offsets, const int* neighbors,
    const float* weights, const float* current, float* next) {
  const auto local = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
    threadIdx.x;
  if (local >= static_cast<std::size_t>(rows)) return;
  float sx = 0, sy = 0, sw = 0;
  for (auto pos = offsets[local]; pos < offsets[local + 1]; ++pos) {
    const auto at = static_cast<std::size_t>(neighbors[pos]) * 2;
    const float weight = weights[pos];
    sx += weight * current[at];
    sy += weight * current[at + 1];
    sw += weight;
  }
  const auto out = (static_cast<std::size_t>(first) + local) * 2;
  next[2 * local] = sw > 0 ? sx / sw : current[out];
  next[2 * local + 1] = sw > 0 ? sy / sw : current[out + 1];
}

struct WideDiffusionShard {
  explicit WideDiffusionShard(int id) : device(id) {}
  ~WideDiffusionShard() {
    cudaSetDevice(device);
    if (retained_comm) ncclCommDestroy(retained_comm);
    if (retained_layout) cudaFree(retained_layout);
  }
  CudaWorkspace graph{false};
  CudaWorkspace scratch{false};
  const int device;
  int first = 0;
  int rows = 0;
  std::uint64_t edges = 0;
  std::uint64_t* offsets = nullptr;
  int* neighbors = nullptr;
  float* weights = nullptr;
  ncclComm_t retained_comm = nullptr;
  float* retained_layout = nullptr;
  bool reciprocal_weights = false;
  std::size_t layout_items = 0;
  // Each device reads the global layout and emits only its own rows.
  float* current = nullptr;
  float* next = nullptr;
  double* partial = nullptr;
  double* stats = nullptr;
  std::size_t graph_bytes = 0;
  std::size_t scratch_bytes = 0;
};

struct WideDiffusionComms {
  explicit WideDiffusionComms(int devices) : values(devices, nullptr) {}
  WideDiffusionComms(const WideDiffusionComms&) = delete;
  WideDiffusionComms& operator=(const WideDiffusionComms&) = delete;
  ~WideDiffusionComms() {
    for (auto comm : values) {
      if (!comm) continue;
      if (complete) ncclCommDestroy(comm);
      else ncclCommAbort(comm);
    }
  }
  // Abort an incomplete group before releasing any pending buffers.
  std::vector<std::unique_ptr<WideDiffusionShard>> basis;
  std::vector<ncclComm_t> values;
  bool complete = false;
};

struct WideDiffusionDevice {
  int previous = -1;
  ~WideDiffusionDevice() {
    if (previous >= 0) cudaSetDevice(previous);
  }
};

using WideDeviceGraph = std::vector<std::unique_ptr<WideDiffusionShard>>;

bool wide_owner_update(void* retained, bool& initialized) {
  if (!retained) return false;
  const auto& graph = *static_cast<WideDeviceGraph*>(retained);
  if (graph.empty()) return false;
  initialized = graph.front()->layout_items != 0;
  return graph.front()->reciprocal_weights;
}

float** wide_layout_slot(void* retained, int rank, int device,
    std::size_t items) {
  auto& graph = *static_cast<WideDeviceGraph*>(retained);
  if (static_cast<std::size_t>(rank) < graph.size()) {
    auto& shard = *graph[rank];
    if (shard.device == device && shard.layout_items == items &&
        shard.retained_layout) return &shard.retained_layout;
  }
  set_embedding_error("wide UMAP layout does not match optimizer ownership");
  return nullptr;
}

// Layout slots have already verified device identity and rank order.
// Transfer every communicator together, after all optimizer allocations.
int wide_take_comms(void* retained, std::vector<ncclComm_t>& destination) {
  auto& graph = *static_cast<WideDeviceGraph*>(retained);
  if (graph.size() != destination.size() ||
      std::any_of(graph.begin(), graph.end(), [](const auto& shard) {
        return !shard->retained_comm;
      })) {
    set_embedding_error("wide UMAP communicator ownership is incomplete");
    return 1;
  }
  for (std::size_t rank = 0; rank < graph.size(); ++rank)
    std::swap(destination[rank], graph[rank]->retained_comm);
  return 0;
}

std::size_t wide_graph_bytes(int rows, std::uint64_t edges) {
  const auto storage = std::max<std::uint64_t>(edges, 1);
  return align_bytes((static_cast<std::size_t>(rows) + 1) *
      sizeof(std::uint64_t)) + align_bytes(storage * sizeof(int)) +
    align_bytes(storage * sizeof(float));
}

int allocate_wide_graph(WideDiffusionShard& shard) {
  const auto storage = std::max<std::uint64_t>(shard.edges, 1);
  if (shard.graph.init(shard.graph_bytes, "wide CSR graph")) return 1;
  shard.offsets = shard.graph.alloc<std::uint64_t>(shard.rows + 1, "offsets");
  shard.neighbors = shard.graph.alloc<int>(storage, "neighbors");
  shard.weights = shard.graph.alloc<float>(storage, "weights");
  return !shard.offsets || !shard.neighbors || !shard.weights;
}

std::size_t wide_diffusion_bytes(std::size_t items, std::size_t local,
    int stat_blocks) {
  return align_bytes(items * sizeof(float)) +
    align_bytes(local * sizeof(float)) +
    align_bytes(static_cast<std::size_t>(stat_blocks) * 5 * sizeof(double)) +
    align_bytes(5 * sizeof(double));
}

int wide_graph_upload(WideDiffusionShard& shard, const double* offsets,
    const int* neighbors, const int* weight_bits) {
  std::vector<std::uint64_t> local_offsets(shard.rows + 1);
  const auto begin = static_cast<std::uint64_t>(offsets[shard.first]);
  for (int i = 0; i <= shard.rows; ++i) {
    local_offsets[i] = static_cast<std::uint64_t>(offsets[shard.first + i]) -
      begin;
  }
  static_assert(sizeof(int) == sizeof(float));
  const auto edges = local_offsets.back();
  if (allocate_wide_graph(shard)) return 1;
  if (check_cuda(cudaMemcpy(shard.offsets, local_offsets.data(),
        local_offsets.size() * sizeof(std::uint64_t), cudaMemcpyHostToDevice),
        "wide CSR offsets upload") ||
      check_cuda(cudaMemcpy(shard.neighbors, neighbors + begin,
        edges * sizeof(int), cudaMemcpyHostToDevice),
        "wide CSR neighbors upload") ||
      check_cuda(cudaMemcpy(shard.weights, weight_bits + begin,
        edges * sizeof(float), cudaMemcpyHostToDevice),
        "wide CSR weights upload")) return 1;
  return 0;
}

int allocate_wide_diffusion(WideDiffusionShard& shard, int block,
    int stat_blocks, std::size_t items, int iterations, bool retain_layout) {
  const auto stats = static_cast<std::size_t>(stat_blocks) * 5;
  const auto retained_bytes = retain_layout ?
    align_bytes(items * sizeof(float)) : 0;
  if (shard.scratch.init(shard.scratch_bytes - retained_bytes,
        "wide CSR diffusion")) return 1;
  const auto count = static_cast<std::size_t>(block) * 2;
  shard.next = shard.scratch.alloc<float>(count, "local layout");
  if (retain_layout) {
    if (check_cuda(cudaMalloc(reinterpret_cast<void**>(&shard.retained_layout),
          items * sizeof(float)), "wide UMAP retained layout")) return 1;
    shard.layout_items = items;
    shard.current = shard.retained_layout;
    // A single device swaps once for the seed and once per iteration.
    if (count == items && iterations % 2 == 0)
      std::swap(shard.current, shard.next);
  } else {
    shard.current = shard.scratch.alloc<float>(items, "current layout");
  }
  shard.partial = shard.scratch.alloc<double>(stats, "partial layout norms");
  shard.stats = shard.scratch.alloc<double>(5, "layout norms");
  if (!shard.current || !shard.next || !shard.partial || !shard.stats) return 1;
  const auto padding = static_cast<std::size_t>(block - shard.rows) * 2;
  if (!padding) return 0;
  return check_cuda(cudaMemset(shard.next + count - padding, 0,
    padding * sizeof(float)), "wide CSR next padding");
}

__global__ void finalize_wide_layout_scale(const double* partial,
    double* stats, int blocks, int n, double target) {
  const int axis = threadIdx.x;
  double sum = 0, squares = 0;
  for (int block = 0; block < blocks; ++block) {
    const auto offset = static_cast<std::size_t>(block) * 5;
    sum += partial[offset + axis];
    squares += partial[offset + 2 + 2 * axis];
  }
  const double mean = sum / n;
  const double sd = sqrt(fmax(0.0, squares - sum * mean) / (n - 1));
  stats[axis] = mean;
  stats[2 + 2 * axis] = target / (sd > 0 ? sd : 1.0);
  if (axis == 0) stats[3] = 0;
}

// Reduction and gather use the same per-device default streams as the
// kernels. The final owner excludes padded rows from all five statistics.
enum class WideCollect { moments, layout };

int wide_exchange(const WideDeviceGraph& shards,
    const WideDiffusionComms& comms, WideCollect kind, std::size_t count) {
  if (shards.size() == 1) {
    auto& shard = *shards.front();
    if (kind == WideCollect::layout) std::swap(shard.current, shard.next);
    return 0;
  }
  // Check all devices before opening a group. A failed device switch must
  // never leave a subset of ranks trying to enter the collective.
  for (const auto& shard : shards) {
    if (check_cuda(cudaSetDevice(shard->device), "wide CSR exchange"))
      return 1;
  }
  if (massive_umap_nccl_check(ncclGroupStart(), "wide CSR group")) return 1;
  int status = 0;
  for (std::size_t rank = 0; rank < shards.size(); ++rank) {
    const auto& shard = *shards[rank];
    const auto comm = comms.values[rank];
    if (kind == WideCollect::moments) {
      status |= massive_umap_nccl_check(ncclAllReduce(
        shard.partial, shard.partial, count, ncclDouble, ncclSum, comm,
        nullptr), "wide CSR moments");
    } else {
      status |= massive_umap_nccl_check(ncclAllGather(
        shard.next, shard.current, count, ncclFloat,
        comm, nullptr), "wide CSR normalized layout");
    }
  }
  status |= massive_umap_nccl_check(ncclGroupEnd(), "wide CSR group end");
  return status;
}

// Reducing matching block totals needs <= 40 KiB per rank. Dividing by
// global n only after the reduction preserves global orthonormalization.
int normalize_wide_owned(const WideDeviceGraph& shards,
    const WideDiffusionComms& comms, int n, int stat_blocks, int threads,
    std::size_t send_count, double target = 0.0) {
  const auto shared = static_cast<std::size_t>(threads) * 5 * sizeof(double);
  for (const auto& owner : shards) {
    auto& shard = *owner;
    if (check_cuda(cudaSetDevice(shard.device), "wide CSR moments")) return 1;
    reduce_init_stats_kernel<<<stat_blocks, threads, shared>>>(
      shard.next, shard.partial, shard.rows);
    if (check_cuda(cudaGetLastError(), "wide CSR local moments")) return 1;
  }
  if (wide_exchange(shards, comms, WideCollect::moments, 5 * stat_blocks))
    return 1;
  for (const auto& owner : shards) {
    auto& shard = *owner;
    if (check_cuda(cudaSetDevice(shard.device), "wide CSR normalize"))
      return 1;
    if (target > 0) {
      finalize_wide_layout_scale<<<1, 2>>>(shard.partial, shard.stats,
        stat_blocks, n, target);
    } else {
      finalize_init_stats_kernel<<<1, threads, shared>>>(
        shard.partial, shard.stats, stat_blocks, n);
    }
    if (check_cuda(cudaGetLastError(), "wide CSR global statistics")) return 1;
    normalize_init_kernel<<<(shard.rows - 1) / threads + 1, threads>>>(
      shard.next, shard.stats, shard.rows);
    if (check_cuda(cudaGetLastError(), "wide CSR block normalization"))
      return 1;
  }
  // The final target scaling consumes local values before gathering.
  return send_count ?
    wide_exchange(shards, comms, WideCollect::layout, send_count) : 0;
}

int seed_wide_owned(const WideDeviceGraph& shards,
    const WideDiffusionComms& comms, int n, int stat_blocks,
    std::size_t send_count, unsigned seed) {
  constexpr int threads = 256;
  for (const auto& shard : shards) {
    if (check_cuda(cudaSetDevice(shard->device),
        "wide CSR initial layout device")) return 1;
    random_init_kernel<<<(shard->rows - 1) / threads + 1, threads>>>(
      shard->next, shard->rows, seed, shard->first);
    if (check_cuda(cudaGetLastError(), "wide CSR random layout")) return 1;
  }
  if (normalize_wide_owned(shards, comms, n, stat_blocks, threads,
        send_count)) return 1;
  return 0;
}

// The graph takes the seeded layout. The team lends the moments until
// the last gather. Only a local output block needs another allocation.
int join_wide_basis(WideDiffusionShard& shard, WideDiffusionShard& early,
    int block, std::size_t items) {
  if (shard.device != early.device || shard.first != early.first ||
      shard.rows != early.rows || early.layout_items != items ||
      !early.retained_layout || !early.partial || !early.stats) {
    set_embedding_error("incompatible early CUDA UMAP basis");
    return 1;
  }
  const auto count = static_cast<std::size_t>(block) * 2;
  if (shard.scratch.init(count * sizeof(float), "local UMAP basis"))
    return 1;
  shard.next = shard.scratch.alloc<float>(count, "local layout");
  if (!shard.next) return 1;
  std::swap(shard.retained_layout, early.retained_layout);
  shard.current = shard.retained_layout;
  shard.layout_items = items;
  shard.partial = early.partial;
  shard.stats = early.stats;
  const auto pad = static_cast<std::size_t>(block - shard.rows) * 2;
  return pad && check_cuda(cudaMemset(shard.next + count - pad, 0,
    pad * sizeof(float)), "wide UMAP next padding");
}

}  // namespace

#include "wide-csr-cuda-build.cuh"

namespace {

// A blocking wait on one GPU can miss a failed peer. Check every
// communicator until the streams finish, with a common watchdog.
void wait_wide_basis(const WideDiffusionComms& team) {
  const auto deadline = DiffusionClock::now() + std::chrono::minutes(2);
  while (true) {
    bool ready = true;
    for (std::size_t i = 0; i < team.basis.size(); ++i) {
      wide_build_check(cudaSetDevice(team.basis[i]->device),
        "UMAP basis completion");
      const auto state = cudaStreamQuery(nullptr);
      if (state == cudaErrorNotReady) ready = false;
      else wide_build_check(state, "UMAP basis stream");
      ncclResult_t status = ncclSuccess;
      if (massive_umap_nccl_check(
            ncclCommGetAsyncError(team.values[i], &status),
            "UMAP basis status") ||
          massive_umap_nccl_check(status, "UMAP basis collective"))
        throw std::runtime_error(embedding_last_error);
    }
    if (ready) return;
    if (DiffusionClock::now() >= deadline)
      throw std::runtime_error("UMAP initial basis transfer timed out");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

}  // namespace

// Only the calling R thread inspects the graph. This worker owns its device
// list and returns before the graph builder probes available memory.
UmapEarlyTeam umap_start_team(const int* devices, int cards,
    int n, int k, unsigned seed) {
  const auto started = DiffusionClock::now();
  // This thread exits after setup. Keep it on selected devices only.
  auto free_bytes = [](int device) {
    std::size_t free = 0, total = 0;
    if (check_cuda(cudaSetDevice(device), "UMAP communication device") ||
        check_cuda(cudaMemGetInfo(&free, &total), "UMAP team memory"))
      throw std::runtime_error(embedding_last_error);
    return free;
  };
  UmapEarlyTeam out;
  out.origin = started;
  out.trace.reserve(3 * cards + 5);
  auto stamp = [&] { out.trace.push_back(diffusion_seconds(started)); };
  std::vector<std::size_t> before(cards);
  for (int i = 0; i < cards; ++i) {
    before[i] = free_bytes(devices[i]);
    stamp();
  }
  auto team = std::make_unique<WideDiffusionComms>(cards);
  if (massive_umap_nccl_check(
      ncclCommInitAll(team->values.data(), cards, devices),
      "UMAP early NCCL setup")) throw std::runtime_error(embedding_last_error);
  stamp();
  const auto basis_start = DiffusionClock::now();
  const int block = (n - 1) / cards + 1;
  const auto count = static_cast<std::size_t>(block) * 2;
  const auto items = count * cards;
  const int blocks = std::min((block - 1) / 256 + 1, 1024);
  const auto layout = align_bytes(items * sizeof(float));
  const auto local = align_bytes(count * sizeof(float));
  const auto bytes = wide_diffusion_bytes(items, count, blocks) - local;
  // Only automatic budgets enter here. Keep the full graph bound
  // plus room for a global input and a local output on every device.
  if (std::int64_t(block) * (cards - 1) < n &&
      wide_can_exchange(n, k, block, devices, cards, INFINITY,
        bytes + local)) {
    stamp();
    for (int rank = 0; rank < cards; ++rank) {
      wide_build_check(cudaSetDevice(devices[rank]), "UMAP basis device");
      auto& b = *team->basis.emplace_back(
        std::make_unique<WideDiffusionShard>(devices[rank]));
      b.first = block * rank;
      b.rows = std::min(block, n - b.first);
      b.layout_items = items;
      wide_build_check(cudaMalloc(reinterpret_cast<void**>(&b.retained_layout),
        items * sizeof(float)), "UMAP initial basis");
      b.current = b.retained_layout;
      // Seed once with an in-place gather before attaching the graph.
      b.next = b.current + count * rank;
      const auto pad = static_cast<std::size_t>(block - b.rows) * 2;
      if (pad) wide_build_check(cudaMemset(b.current + items - pad, 0,
        pad * sizeof(float)), "UMAP basis padding");
      if (b.scratch.init(bytes - layout, "UMAP initial statistics"))
        throw std::runtime_error(embedding_last_error);
      b.partial = b.scratch.alloc<double>(5 * blocks, "partial norms");
      b.stats = b.scratch.alloc<double>(5, "global norms");
      if (!b.partial || !b.stats)
        throw std::runtime_error(embedding_last_error);
      stamp();
    }
    if (seed_wide_owned(team->basis, *team, n, blocks, count, seed))
      throw std::runtime_error(embedding_last_error);
    stamp();
    wait_wide_basis(*team);
    stamp();
    // Lazy transport buffers can consume VRAM at the first exchange.
    // Do not displace a device graph just to keep this starting layout.
    if (wide_can_exchange(n, k, block, devices, cards, INFINITY, local))
      out.basis_bytes = bytes;
    else team->basis.clear();
    out.basis_seconds = diffusion_seconds(basis_start);
    stamp();
  } else {
    stamp();
    const double skipped = out.trace.back();
    out.trace.resize(2 * cards + 5, skipped);
  }
  for (int i = 0; i < cards; ++i) {
    const auto after = free_bytes(devices[i]);
    if (before[i] > after)
      out.reserved = std::max(out.reserved, before[i] - after);
    stamp();
  }
  out.owner = {team.release(), [](void* value) {
    WideDiffusionDevice restore;
    if (cudaGetDevice(&restore.previous) != cudaSuccess) restore.previous = -1;
    delete static_cast<WideDiffusionComms*>(value);
  }};
  out.seconds = diffusion_seconds(started);
  return out;
}

// CSR structure and device uniqueness are checked by the Rcpp bridge.
extern "C" int fastembedr_cuda_umap_wide_init(
    int n, const double* offsets, const int* neighbors, const int* weight_bits,
    int iterations, unsigned int seed, const int* devices, int cards,
    double device_limit, float* output, int* shard_rows,
    double* edges, double* clocks, UmapSetupTimes* setup, void** retained,
    double layout_scale, void* early_team) try {
  const bool retain_layout = !output && retained;
  auto* existing = retained ? static_cast<WideDeviceGraph*>(*retained) : nullptr;
  embedding_last_error.clear();
  if (n <= 1 || n > INT_MAX - 256 || cards < 1 || cards > n ||
      iterations < 1 || !(device_limit > 0) || !devices ||
      (!output && !retained) ||
      !shard_rows || !edges || !clocks || !setup ||
      (existing && existing->size() != static_cast<std::size_t>(cards)) ||
      (!existing && (!offsets || !neighbors || !weight_bits))) {
    set_embedding_error("invalid wide CSR diffusion controls");
    return 1;
  }
  constexpr int threads = 256;
  const int block = (n - 1) / cards + 1;
  if (static_cast<std::int64_t>(block) * (cards - 1) >= n) {
    set_embedding_error("wide CSR diffusion needs rows on every device");
    return 1;
  }
  const auto send_count = static_cast<std::size_t>(block) * 2;
  const auto items = send_count * cards;
  const int stat_blocks = std::min((block - 1) / threads + 1, 1024);
  const bool rescale = retain_layout && std::isfinite(layout_scale) &&
    layout_scale > 0;
  const auto started = DiffusionClock::now();
  WideDiffusionDevice restore;
  if (check_cuda(cudaGetDevice(&restore.previous),
      "cudaGetDevice(wide CSR)")) return 1;
  auto* prepared = static_cast<WideDiffusionComms*>(early_team);
  const bool seeded = prepared && !prepared->basis.empty();
  if (seeded && (!existing || !retain_layout ||
      prepared->basis.size() != static_cast<std::size_t>(cards))) {
    set_embedding_error("incomplete early CUDA UMAP basis");
    return 1;
  }
  WideDeviceGraph uploaded;
  auto& shards = existing ? *existing : uploaded;
  clocks[3] = 0;
  for (int rank = 0; rank < cards; ++rank) {
    if (check_cuda(cudaSetDevice(devices[rank]), "wide CSR device")) return 1;
    const int first = block * rank;
    const int rows = std::min(block, n - first);
    if (!existing) {
      auto shard = std::make_unique<WideDiffusionShard>(devices[rank]);
      shard->first = first;
      shard->rows = rows;
      shard->edges = offsets[first + rows] - offsets[first];
      shard->graph_bytes = wide_graph_bytes(rows, shard->edges);
      shards.push_back(std::move(shard));
    }
    auto& shard = *shards[rank];
    if (shard.device != devices[rank] || shard.first != first ||
        shard.rows != rows || shard.retained_layout) {
      set_embedding_error("wide diffusion CSR owners do not match");
      return 1;
    }
    shard.scratch_bytes = wide_diffusion_bytes(items, send_count, stat_blocks);
    const auto bytes = shard.graph_bytes + shard.scratch_bytes;
    const auto layout_bytes = items * sizeof(float);
    const auto update_bytes = shard.reciprocal_weights ?
      send_count * sizeof(float) : 2 * layout_bytes;
    const auto fit_scratch = align_bytes(layout_bytes) + update_bytes + 3 * 16;
    const auto scratch = retained ?
      std::max(shard.scratch_bytes, fit_scratch) : shard.scratch_bytes;
    std::size_t free = 0, total = 0;
    if (check_cuda(cudaMemGetInfo(&free, &total),
        "wide CSR workspace preflight")) return 1;
    // Free memory already excludes the live basis and its moments.
    const auto local = align_bytes(send_count * sizeof(float));
    const auto live = seeded ? shard.scratch_bytes - local : 0;
    const auto need = scratch - live + (existing ? 0 : shard.graph_bytes);
    if (need > free - free / 20 ||
        static_cast<double>(scratch + shard.graph_bytes) > device_limit) {
      return 2;
    }
    shard_rows[rank] = rows;
    edges[rank] = static_cast<double>(shard.edges);
    clocks[3] = std::max(clocks[3], static_cast<double>(bytes));
  }
  WideDiffusionComms comms(cards);
  setup->device_checks = diffusion_seconds(started);
  if (early_team) {
    auto& team = *static_cast<WideDiffusionComms*>(early_team);
    if (!existing || cards < 2 || team.values.size() != comms.values.size() ||
        std::any_of(team.values.begin(), team.values.end(),
          [](auto comm) { return !comm; })) {
      set_embedding_error("incomplete UMAP startup team");
      return 1;
    }
    comms.values.swap(team.values);
    comms.basis.swap(team.basis);
  } else if (cards > 1 && massive_umap_nccl_check(
        ncclCommInitAll(comms.values.data(), cards, devices),
        "wide CSR NCCL setup")) return 1;
  const auto ready = cards > 1 ? diffusion_seconds(started) :
    setup->device_checks;
  setup->nccl_startup = ready - setup->device_checks;
  for (std::size_t rank = 0; rank < shards.size(); ++rank) {
    const auto& shard = shards[rank];
    if (check_cuda(cudaSetDevice(shard->device), "wide CSR upload device") ||
        (!existing && wide_graph_upload(*shard, offsets, neighbors,
          weight_bits)) ||
        (seeded ? join_wide_basis(*shard, *comms.basis[rank], block,
                    items) :
          allocate_wide_diffusion(*shard, block, stat_blocks, items,
            iterations, retain_layout))) return 1;
  }
  clocks[0] = diffusion_seconds(started);
  setup->allocation_and_upload = clocks[0] - ready;
  const auto iteration_start = DiffusionClock::now();
  if (comms.basis.empty() && seed_wide_owned(shards, comms, n,
        stat_blocks, send_count, seed)) return 1;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    for (const auto& shard : shards) {
      if (check_cuda(cudaSetDevice(shard->device),
          "wide CSR diffusion device")) return 1;
      wide_diffusion_rows<<<(shard->rows - 1) / threads + 1, threads>>>(
        shard->first, shard->rows, shard->offsets, shard->neighbors,
        shard->weights, shard->current, shard->next);
      if (check_cuda(cudaGetLastError(), "wide CSR diffusion rows")) return 1;
    }
    const bool scale_next = rescale && iteration + 1 == iterations;
    if (normalize_wide_owned(shards, comms, n, stat_blocks, threads,
          scale_next ? 0 : send_count)) return 1;
  }
  for (const auto& shard : shards) {
    if (check_cuda(cudaSetDevice(shard->device), "wide CSR sync device") ||
        check_cuda(cudaDeviceSynchronize(), "wide CSR diffusion sync")) {
      return 1;
    }
  }
  clocks[1] = diffusion_seconds(iteration_start);
  const auto export_start = DiffusionClock::now();
  if (retain_layout) {
    if (rescale) {
      if (normalize_wide_owned(shards, comms, n, stat_blocks, threads,
            send_count, layout_scale)) return 1;
      for (const auto& shard : shards) {
        if (check_cuda(cudaSetDevice(shard->device),
            "wide UMAP scale device") ||
            check_cuda(cudaDeviceSynchronize(), "wide UMAP scale sync")) {
          return 1;
        }
      }
    }
  } else if (check_cuda(cudaSetDevice(devices[0]),
             "wide CSR download device") ||
             check_cuda(cudaMemcpy(output, shards[0]->current,
               static_cast<std::size_t>(n) * 2 * sizeof(float),
               cudaMemcpyDeviceToHost), "wide CSR layout download")) {
    return 1;
  }
  clocks[2] = diffusion_seconds(export_start);
  comms.complete = true;
  if (retained) {
    for (const auto& shard : shards) {
      if (check_cuda(cudaSetDevice(shard->device),
          "wide CSR release diffusion device") ||
          shard->scratch.init(0, "release diffusion workspace")) return 1;
    }
    if (retain_layout && cards > 1) {
      for (int rank = 0; rank < cards; ++rank)
        std::swap(shards[rank]->retained_comm, comms.values[rank]);
    }
    if (!existing) *retained = new WideDeviceGraph(std::move(uploaded));
  }
  return 0;
} catch (const std::exception& error) {
  set_embedding_error(error.what());
  return 1;
}

extern "C" double fastembedr_cuda_umap_wide_graph_allocated_bytes(
    const void* graph) {
  double bytes = 0.0;
  for (const auto& shard : *static_cast<const WideDeviceGraph*>(graph)) {
    bytes += shard->graph_bytes;
  }
  return bytes;
}

extern "C" void fastembedr_cuda_umap_wide_graph_destroy(void* graph) {
  WideDiffusionDevice restore;
  cudaGetDevice(&restore.previous);
  delete static_cast<WideDeviceGraph*>(graph);
}

namespace {

__global__ void wide_csr_delta_kernel(const float* layout,
    unsigned long long* delta, int first, int rows,
    const std::uint64_t* offsets, const int* neighbors, const float* weights,
    EmbedParams params, unsigned int epoch, double scale) {
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows) return;
  const auto last = offsets[row + 1];
  const float min_weight = params.max_weight / params.n_epochs;
  for (auto edge = offsets[row] + threadIdx.x % 32; edge < last; edge += 32) {
    const float weight = weights[edge];
    if (weight < min_weight) continue;
    embed_epoch_delta_edge<2>(layout, delta, first + row, neighbors[edge],
      weight, params.max_weight / fmaxf(weight, 1e-6f), params, epoch, scale);
  }
}

struct UmapOwnerDelta {
  unsigned long long axis[2];
};

template <bool Positive>
__device__ __forceinline__ void wide_owner_force(UmapOwnerDelta& sum,
    float2 head, float2 tail, float weight, EmbedParams p, float alpha,
    double scale, unsigned long long count = 1) {
  const float dx = head.x - tail.x, dy = head.y - tail.y;
  float d2 = 0.f;
  d2 += dx * dx;
  d2 += dy * dy;
  d2 = fmaxf(1.1920928955078125e-7f, d2);
  const float c = Positive ? attractive_coeff(d2, weight, p) :
    repulsive_coeff(d2, p);
  sum.axis[0] += count * umap_fixed_bits(clip4(c * dx) * alpha, scale);
  sum.axis[1] += count * umap_fixed_bits(clip4(c * dy) * alpha, scale);
}

__device__ __forceinline__ UmapOwnerDelta wide_owner_lane(
    const float* layout, int first, int row, unsigned lane,
    const std::uint64_t* offsets, const int* neighbors, const float* weights,
    EmbedParams p, unsigned epoch, double scale) {
  constexpr unsigned all = 0xffffffffu;
  constexpr int teams = 32 / kUmapOwnerTeam;
  static_assert(kUmapOwnerTeam > 0 && 32 % kUmapOwnerTeam == 0);
  const int head = first + row;
  const auto* xy = reinterpret_cast<const float2*>(layout);
  const float2 start = xy[head];
  const float minimum = p.max_weight / p.n_epochs;
  const float alpha = p.learning_rate *
    (1.f - static_cast<float>(epoch) / fmaxf(1.f, float(p.n_epochs)));
  const auto last = offsets[row + 1];
  UmapOwnerDelta sum{};
  for (auto base = offsets[row]; base < last; base += 32) {
    const auto i = base + lane;
    const float weight = i < last ? weights[i] : 0.f;
    const int tail = i < last ? neighbors[i] : -1;
    const float period = p.max_weight / fmaxf(weight, 1e-6f);
    const int pos = weight >= minimum && tail >= 0 && tail < p.n &&
      head != tail ? positive_samples_this_epoch_umap_schedule(period, epoch)
                   : 0;
    const unsigned mask = __ballot_sync(all, pos > 0);
    if (!mask) continue;
    int negatives = 0;
    if (pos > 0) {
      // Reciprocal arcs share a frozen layout, weight and schedule.
      // Double the rounded attraction only. Negative draws are directed.
      wide_owner_force<true>(sum, start, xy[tail], weight, p, alpha, scale,
        2ull * static_cast<unsigned>(pos));
      negatives = negative_samples_this_epoch_umap_schedule(period, p, epoch);
    }
    const int active = __popc(mask);
    for (int base_rank = 0; base_rank < active; base_rank += teams) {
      const int rank = base_rank + lane / kUmapOwnerTeam;
      // All lanes must shuffle, even empty teams in the last group.
      const unsigned src = __fns(mask, 0, rank + 1) & 31u;
      const unsigned dst = __shfl_sync(all, tail, src);
      const unsigned n = __shfl_sync(all, negatives, src);
      if (rank >= active) continue;
      for (unsigned s = lane % kUmapOwnerTeam; s < n; s += kUmapOwnerTeam) {
        const unsigned neg = deterministic_vertex(p.n, p.seed, epoch, head,
          dst, s);
        if (neg == static_cast<unsigned>(head) || neg == dst) continue;
        wide_owner_force<false>(sum, start, xy[neg], 0.f, p, alpha, scale);
      }
    }
  }
  return sum;
}

// Each warp owns one row. Keep the full input layout immutable until
// every local warp finishes, then gather the disjoint next-row buffers.
__global__ void wide_csr_owner_kernel(const float* layout, float* next,
    int first, int rows, int padded, const std::uint64_t* offsets,
    const int* neighbors, const float* weights, EmbedParams params,
    unsigned int epoch, double scale) {
  const unsigned lane = threadIdx.x % 32;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= padded) return;
  if (row >= rows) {
    if (lane < 2) next[2ull * row + lane] = 0.f;
    return;
  }
  auto sum = wide_owner_lane(layout, first, row, lane, offsets, neighbors,
    weights, params, epoch, scale);
  #pragma unroll
  for (int step = 16; step; step /= 2) {
    #pragma unroll
    for (int j = 0; j < 2; ++j)
      sum.axis[j] += __shfl_down_sync(0xffffffffu, sum.axis[j], step);
  }
  if (lane == 0) {
    #pragma unroll
    for (int j = 0; j < 2; ++j)
      next[2ull * row + j] = umap_fixed_update(
        layout[2ull * (first + row) + j], sum.axis[j], 16.f, scale);
  }
}

}  // namespace

extern "C" int fastembedr_cuda_umap_wide_graph_step(
    void* raw, void* csr, int epoch) {
  auto* context = static_cast<MassiveUmapMultiCudaContext*>(raw);
  auto* graph = static_cast<WideDeviceGraph*>(csr);
  if (!context || !graph || context->dimensions != 2 || epoch < 0 ||
      graph->size() != context->devices.size()) {
    set_embedding_error("invalid wide CSR optimizer request");
    return 1;
  }
  WideDiffusionDevice restore;
  if (check_cuda(cudaGetDevice(&restore.previous),
      "wide CSR optimizer current device")) return 1;
  constexpr int threads = 256;
  for (std::size_t rank = 0; rank < graph->size(); ++rank) {
    const auto& shard = *(*graph)[rank];
    auto* worker = context->workers[rank];
    const bool owned = !context->owner_next.empty();
    if (owned != shard.reciprocal_weights ||
        shard.device != context->devices[rank] ||
        shard.first != static_cast<int>(rank) * context->block_rows ||
        shard.rows != std::min(context->block_rows,
          context->vertices - shard.first) || epoch >= worker->params.n_epochs) {
      set_embedding_error("wide CSR optimizer does not match graph owners");
      return 1;
    }
    if (check_cuda(cudaSetDevice(shard.device),
        "wide CSR optimizer device")) return 1;
    const int rows = owned ? context->block_rows : shard.rows;
    const int blocks = (rows - 1) / (threads / 32) + 1;
    const auto stream = context->upload_streams[rank];
    if (owned) {
      wide_csr_owner_kernel<<<blocks, threads, 0, stream>>>(
        worker->layout, context->owner_next[rank], shard.first, shard.rows,
        rows, shard.offsets, shard.neighbors, shard.weights, worker->params,
        static_cast<unsigned int>(epoch), context->delta_scale);
    } else {
      wide_csr_delta_kernel<<<blocks, threads, 0, stream>>>(
        worker->layout, context->deltas[rank], shard.first, shard.rows,
        shard.offsets, shard.neighbors, shard.weights, worker->params,
        static_cast<unsigned int>(epoch), context->delta_scale);
    }
    if (check_cuda(cudaGetLastError(), "wide CSR optimizer launch")) return 1;
  }
  return 0;
}
#endif

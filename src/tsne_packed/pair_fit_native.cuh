#include "pair_fit_balance.hpp"
#include "pair_fit_owner.hpp"
#include "pair_fit_native.hpp"
#include "pair_stage_api.h"
#include <fstream>

namespace pairtiles {
namespace {
void checked(int status) {
  if (status) throw std::runtime_error(fastembedr_cuda_embedding_last_error());
}

__global__ void add_attraction(float* gradient, const float* attraction, U n) {
  const auto i = U(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) gradient[i] += attraction[i];
}

U live_host_bytes() {
  if (const char* path = "/proc/meminfo") {
    if (FILE* mem = std::fopen(path, "r")) {
      char line[256];
      unsigned long long kb = 0;
      while (std::fgets(line, sizeof(line), mem)) {
        if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
          std::fclose(mem);
          return mul(kb, 1024);
        }
      }
      std::fclose(mem);
    }
  }
  const auto pages = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGESIZE);
  if (pages <= 0 || page <= 0) throw std::runtime_error(
    "cannot determine available host memory");
  return mul(pages, page);
}

U memory_cgroup_headroom() {
  const auto read_limit = [](const char* path) {
    std::ifstream input(path);
    std::string value;
    if (input >> value && value != "max") {
      std::size_t end = 0;
      const auto result = std::stoull(value, &end);
      if (end == value.size()) return static_cast<U>(result);
    }
    return std::numeric_limits<U>::max();
  };
  const std::filesystem::path root("/sys/fs/cgroup");
  auto group = root;
  std::ifstream cgroups("/proc/self/cgroup");
  std::string line;
  while (std::getline(cgroups, line)) {
    if (line.rfind("0::", 0) == 0) {
      group /= std::filesystem::path(line.substr(3)).relative_path();
      break;
    }
  }
  U headroom = UINT64_MAX;
  for (; ; group = group.parent_path()) {
    const auto limit = read_limit((group / "memory.max").c_str());
    const auto use = read_limit((group / "memory.current").c_str());
    if (limit != UINT64_MAX && use != UINT64_MAX)
      headroom = std::min(headroom, limit > use ? limit - use : 0);
    if (group == root || group.empty()) break;
  }
  return headroom;
}
}  // namespace

class NativeFit::Impl {
 public:
  const U n_;
  const int grid_;
  const int point_blocks_;
  const int layout_blocks_;
  const int fft_size_;
  const U global_elements_;
  const U tile_elements_;
  std::vector<float> states_;
  OptPlan plan_{};
  int device_ = 0;
  CudaStreamOwner stream_;
  CudaWorkspace storage_{false};
  CudaFftPlanCache fft_;
  // The graph stage borrows the stream and must finish before it is destroyed.
  std::unique_ptr<void, decltype(&fastembedr_pair_tsne_stage_destroy)> graph_;
  float* y_ = nullptr;
  float* gpu_attraction_ = nullptr;
  float* gradient_ = nullptr;
  float* velocity_ = nullptr;
  float* gains_ = nullptr;
  float* device_velocity_ = nullptr;
  float* device_gains_ = nullptr;
  cufftComplex* slabs_ = nullptr;
  double* partial_ = nullptr;
  double* stats_ = nullptr;

  Impl(const std::string& path, const Header& h, int grid, U chunks,
       U host_limit, U device_limit, int device, bool cache_gradients,
       bool direct_reads, bool unary_prefix, bool pinned_downloads,
       MomentPlacement moments, U owner_tiles, bool verify_receipt)
      : n_(h.n), grid_(grid), point_blocks_(ceil_div(n_, 256)),
        layout_blocks_(std::min(1024, point_blocks_)), fft_size_(grid * 2),
        global_elements_(mul(n_, 2)),
        tile_elements_(std::min(n_, update_tile_rows) * 2), device_(device),
        graph_(nullptr, &fastembedr_pair_tsne_stage_destroy) {
    check_fit_shape(n_, 2, grid_);
    const Geometry geometry(n_, h.k, h.tile, h.source_width, host_limit,
      h.signature == packed_magic);
    const auto directory = mul(h.cells, sizeof(Cell));
    const auto available_host = std::min(
      host_limit, std::min(live_host_bytes(), memory_cgroup_headroom()));
    const auto graph_plan = [&](U fft_bytes) {
      return add_owner_budget(add_device_unary_budget(add_direct_read_budget(
        compute_plan(geometry, 2, grid_, chunks, directory, fft_bytes,
          pinned_downloads), h.cells, direct_reads), geometry, chunks, h.cells,
        unary_prefix), geometry, 2, owner_tiles ? owner_tiles : 1);
    };
    const auto minimal = graph_plan(0);
    const bool device_moments = moments != MomentPlacement::host;
    admit(place_device_moments(minimal, n_, device_limit, device_moments),
      available_host, device_limit);
    int visible = 0;
    checked(check_cuda(cudaGetDeviceCount(&visible), "pair CUDA device count"));
    if (device < 0 || device >= visible)
      throw std::runtime_error("pair CUDA device is unavailable");
    checked(check_cuda(cudaSetDevice(device), "pair CUDA device selection"));
    std::size_t free = 0, total = 0;
    checked(check_cuda(cudaMemGetInfo(&free, &total), "pair CUDA free memory"));
    const auto available_device = std::min(device_limit, U(free) - U(free / 20));
    admit(place_device_moments(minimal, n_, available_device, device_moments),
      available_host, available_device);
    checked(stream_.init());
    checked(fft_.acquire(fft_size_, stream_.get()));
    checked(check_cuda(cudaMemGetInfo(&free, &total), "pair memory after FFT plans"));
    const auto device_headroom = std::min(available_device, U(free) - free / 20);
    const auto base = graph_plan(fft_.work_bytes());
    const bool balance = moments == MomentPlacement::balanced && cache_gradients;
    if (!owner_tiles || balance) {
      const auto preview_bytes = owner_tiles ?
        balance_preview_bytes(geometry, directory) :
        owner_search_bytes(geometry, h.cells);
      if (preview_bytes > available_host)
        throw std::runtime_error("pair planning metadata exceeds host memory");
      const Reader preview(path, available_host, 0, false, true);
      if (preview.header().source_sha != h.source_sha ||
          preview.header().payload_sha != h.payload_sha ||
          preview.header().cells != h.cells)
        throw std::runtime_error("pair graph header changed before planning");
      plan_ = owner_tiles ?
        balance_moments(base, geometry, preview.cells(), available_host,
                        device_headroom) :
        plan_owner_groups(base, geometry, preview.cells(), available_host,
                          device_headroom, device_moments);
    } else {
      plan_ = place_device_moments(base, n_, device_headroom, device_moments);
    }
    admit(plan_, available_host, device_headroom);
    const auto expected_cache = plan_.gradient_cache_bytes;
    const auto spare = balance ? expected_cache :
      (cache_gradients ? device_headroom - plan_.device_total : 0);
    graph_.reset(fastembedr_pair_tsne_stage_create_mode(path.c_str(), 2, chunks,
      plan_.graph_host, add(plan_.graph_device, spare), hex(h.source_sha).c_str(),
      hex(h.payload_sha).c_str(), stream_.get(), direct_reads, unary_prefix,
      pinned_downloads, plan_.owner_tiles, verify_receipt));
    if (!graph_) throw std::runtime_error(fastembedr_pair_tsne_last_error());
    if (fastembedr_pair_tsne_stage_device_update(graph_.get(), update_tile_rows))
      throw std::runtime_error("cannot configure resident attraction updates");
    plan_.gradient_cache_bytes = fastembedr_pair_tsne_stage_cache_bytes(graph_.get());
    if (balance && plan_.gradient_cache_bytes != expected_cache)
      throw std::runtime_error("pair gradient cache differs from admitted placement");
    plan_.graph_device = add(plan_.graph_device, plan_.gradient_cache_bytes);
    plan_.device_total = add(plan_.device_total, plan_.gradient_cache_bytes);
    states_.resize(size(plan_.host_state / sizeof(float)));
    std::fill_n(moment_host(2), size(mul(n_ - plan_.device_moment_rows, 2)), 1.0f);
    checked(storage_.init(size(plan_.device_core), "pair t-SNE"));
    y_ = storage_.alloc<float>(size(global_elements_), "pair coordinates");
    gpu_attraction_ = storage_.alloc<float>(size(tile_elements_), "pair attraction");
    gradient_ = storage_.alloc<float>(size(tile_elements_), "pair gradient");
    velocity_ = storage_.alloc<float>(size(tile_elements_), "pair velocity");
    gains_ = storage_.alloc<float>(size(tile_elements_), "pair gains");
    const auto slab_elements = mul(fft_size_, fft_size_);
    slabs_ = storage_.alloc<cufftComplex>(9 * slab_elements, "pair FFT slabs");
    partial_ = storage_.alloc<double>(
      std::max(layout_blocks_ * 4, point_blocks_ * 2), "pair reductions");
    stats_ = storage_.alloc<double>(4, "pair statistics");
    const auto fft_bytes = fft_.work_bytes();
    auto* work = storage_.alloc<Byte>(fft_bytes, "pair FFT workspace");
    if (!y_ || !gpu_attraction_ || !gradient_ || !velocity_ || !gains_ ||
        !slabs_ || !partial_ || !stats_ || (fft_bytes && !work))
      throw std::runtime_error(fastembedr_cuda_embedding_last_error());
    if (fft_bytes) {
      checked(check_cufft(cufftSetWorkArea(fft_.forward(), work), "pair FFT forward"));
      checked(check_cufft(cufftSetWorkArea(fft_.inverse(), work), "pair FFT inverse"));
    }
    const auto device_elements = size(mul(plan_.device_moment_rows, 2));
    if (device_elements) {
      device_velocity_ = storage_.alloc<float>(device_elements, "pair device velocity");
      device_gains_ = storage_.alloc<float>(device_elements, "pair device gains");
      if (!device_velocity_ || !device_gains_)
        throw std::runtime_error(fastembedr_cuda_embedding_last_error());
      checked(check_cuda(cudaMemsetAsync(device_velocity_, 0,
        mul(device_elements, sizeof(float)), stream_.get()), "initial device velocity"));
      constexpr unsigned threads = 256;
      fill_float_kernel<<<ceil_div(device_elements, threads), threads, 0,
        stream_.get()>>>(device_gains_, device_elements, 1.0f);
      checked(check_cuda(cudaGetLastError(), "initial device gains"));
      sync("initialize device optimizer states");
    }
  }

  float* attraction_host() { return states_.data(); }

  float* moment_host(int field) {
    const auto suffix = mul(n_ - plan_.device_moment_rows, 2);
    return states_.data() + size(add(global_elements_, (field - 1) * suffix));
  }

  float* moment_device(int field) {
    return field == 1 ? device_velocity_ : device_gains_;
  }

  void sync(const char* where) {
    checked(check_cuda(cudaStreamSynchronize(stream_.get()), where));
  }

  void copy(float* to, const float* from, U elements, cudaMemcpyKind kind) {
    checked(check_cuda(cudaMemcpyAsync(to, from, size(mul(elements, 4)), kind,
      stream_.get()), "pair t-SNE tile transfer"));
  }

  void transfer(int field, U first, U rows, const float* input, float* output) {
    if (field < 0 || field > 2 || first >= n_ || !rows || rows > n_ - first ||
        (bool(input) == bool(output))) throw std::runtime_error(
      "invalid pair checkpoint field or row interval");
    const auto prefix = field ? plan_.device_moment_rows : n_;
    visit_moment_span(prefix, first, rows, [&](U begin, U take, U) {
      auto* state = field ? moment_device(field) : y_;
      state += size(mul(begin, 2));
      if (input) copy(state, input, mul(take, 2), cudaMemcpyHostToDevice);
      else copy(output, state, mul(take, 2), cudaMemcpyDeviceToHost);
      sync("pair checkpoint device transfer");
    }, [&](U begin, U take, U offset) {
      auto* state = moment_host(field) + size(mul(begin, 2));
      if (input) std::copy_n(input + size(mul(offset, 2)), size(mul(take, 2)), state);
      else std::copy_n(state, size(mul(take, 2)), output + size(mul(offset, 2)));
    });
  }

  Timings step(float exag, float lr, float momentum, float min_gain,
               float step_norm) {
    if (!std::isfinite(exag) || exag <= 0 || !std::isfinite(lr) || lr <= 0 ||
        !std::isfinite(momentum) || momentum < 0 ||
        !std::isfinite(min_gain) || min_gain <= 0 || !(step_norm > 0))
      throw std::runtime_error("invalid pair optimizer controls");
    constexpr int threads = 256;
    const auto fft_elements = mul(fft_size_, fft_size_);
    const auto fft_blocks = static_cast<int>(ceil_div(fft_elements, threads));
    const auto begin = std::chrono::steady_clock::now();
    cudaStream_t s = stream_.get();
    const TsneFft2dIteration state{y_, nullptr, slabs_, partial_, stats_,
      fft_.forward(), fft_.inverse(), s, n_, grid_, fft_size_, layout_blocks_,
      point_blocks_, fft_blocks, threads};
    checked(state.repulsion(true));
    sync("pair global FFT");
    const auto fft_done = std::chrono::steady_clock::now();
    Timings timing{};
    if (fastembedr_pair_tsne_stage_attract(graph_.get(), y_, attraction_host(),
          exag, timing.traffic.data()))
      throw std::runtime_error(fastembedr_pair_tsne_last_error());
    fastembedr_pair_tsne_stage_direct_traffic(graph_.get(), timing.direct_traffic.data());
    timing.unary_chunks = fastembedr_pair_tsne_stage_unary_chunks(graph_.get());
    const auto attraction_done = std::chrono::steady_clock::now();

    for (U first = 0; first < n_;) {
      const auto rows = std::min(update_tile_rows, n_ - first);
      const auto elements = mul(rows, 2), offset = mul(first, 2);
      const auto blocks = static_cast<int>(ceil_div(rows, threads));
      const float* attraction = fastembedr_pair_tsne_stage_device_gradient(
        graph_.get(), first, rows);
      if (!attraction) {
        copy(gpu_attraction_, attraction_host() + offset, elements,
          cudaMemcpyHostToDevice);
        attraction = gpu_attraction_;
        timing.attraction_h2d_bytes = add(timing.attraction_h2d_bytes,
          mul(elements, sizeof(float)));
      }
      const bool resident = first < plan_.device_moment_rows;
      float* gain = resident ? device_gains_ + offset : gains_;
      float* velocity = resident ? device_velocity_ + offset : velocity_;
      const auto host_state_offset = resident ? 0 : mul(first - plan_.device_moment_rows, 2);
      if (!resident) {
        copy(gain, moment_host(2) + host_state_offset, elements, cudaMemcpyHostToDevice);
        copy(velocity, moment_host(1) + host_state_offset, elements, cudaMemcpyHostToDevice);
        timing.moment_h2d_bytes = add(timing.moment_h2d_bytes,
          mul(elements, 2 * sizeof(float)));
      }
      opentsne_fft_repulsive_gradient_kernel<<<blocks, threads, 0, s>>>(
        y_ + offset, gradient_, slabs_ + 6 * fft_elements,
        slabs_ + 7 * fft_elements, slabs_ + 8 * fft_elements,
        stats_, rows, fft_size_, grid_, 1.0f / static_cast<float>(fft_elements), n_);
      checked(check_cuda(cudaGetLastError(), "pair FFT interpolate update tile"));
      add_attraction<<<ceil_div(elements, threads), threads, 0, s>>>(
        gradient_, attraction, elements);
      checked(check_cuda(cudaGetLastError(), "pair sum attraction and repulsion"));
      opentsne_update_reduce_kernel<<<blocks, threads, 2 * threads * sizeof(double),
        s>>>(y_ + offset, gradient_, gain, velocity,
        partial_ + 2 * (first / threads), rows, lr, momentum, min_gain, step_norm);
      checked(check_cuda(cudaGetLastError(), "pair CUDA update tile"));
      if (!resident) {
        copy(moment_host(2) + host_state_offset, gain, elements, cudaMemcpyDeviceToHost);
        copy(moment_host(1) + host_state_offset, velocity, elements, cudaMemcpyDeviceToHost);
        timing.moment_d2h_bytes = add(timing.moment_d2h_bytes,
          mul(elements, 2 * sizeof(float)));
      }
      first += rows;
    }
    tsne_finalize_mean_kernel<<<1, threads, 2 * threads * sizeof(double), s>>>(
      partial_, stats_, point_blocks_, n_);
    checked(check_cuda(cudaGetLastError(), "pair CUDA mean"));
    tsne_center_kernel<<<point_blocks_, threads, 0, s>>>(y_, stats_, n_);
    checked(check_cuda(cudaGetLastError(), "pair CUDA global center"));
    sync("pair CUDA iteration");
    const auto end = std::chrono::steady_clock::now();
    timing.fft = std::chrono::duration<double>(fft_done - begin).count();
    timing.attraction = std::chrono::duration<double>(attraction_done - fft_done).count();
    timing.update = std::chrono::duration<double>(end - attraction_done).count();
    return timing;
  }
};

NativeFit::NativeFit(const std::string& path, const Header& header, int grid,
    U chunk_rows, U host_limit, U device_limit, int device, bool cache_gradients,
    bool direct_reads, bool unary_prefix, bool pinned_downloads,
    MomentPlacement moments, U owner_tiles, bool verify_receipt)
    : impl_(std::make_unique<Impl>(path, header, grid, chunk_rows, host_limit,
        device_limit, device, cache_gradients, direct_reads, unary_prefix,
        pinned_downloads, moments, owner_tiles, verify_receipt)) {}
NativeFit::~NativeFit() = default;
void NativeFit::upload(int field, U first, U rows, const float* data) {
  impl_->transfer(field, first, rows, data, nullptr);
}
void NativeFit::download(int field, U first, U rows, float* data) {
  impl_->transfer(field, first, rows, nullptr, data);
}
Timings NativeFit::step(float exag, float lr, float momentum, float min_gain,
                       float step_norm) {
  return impl_->step(exag, lr, momentum, min_gain, step_norm);
}
const OptPlan& NativeFit::plan() const { return impl_->plan_; }
std::string NativeFit::device_identity() const {
  cudaDeviceProp p{};
  checked(check_cuda(cudaGetDeviceProperties(&p, impl_->device_), "GPU UUID"));
  return hex([&] {
    Digest out{};
    std::copy_n(reinterpret_cast<const Byte*>(p.uuid.bytes), 16, out.begin());
    return out;
  }()).substr(0, 32);
}
}  // namespace pairtiles

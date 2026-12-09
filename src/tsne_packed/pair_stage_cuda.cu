#include "pair_stage_sizes.hpp"
#include "pair_gradient_cache.hpp"
#include "pair_stage_api.h"
#include "pair_direct_budget.hpp"
#include "ordered_pair_adapter.hpp"
#include "unary_pair_carrier.hpp"
#include "unary_prefix_cuda.hpp"
#include <cuda_runtime.h>
#include <array>
#include <cstring>

extern "C" cudaError_t fastembedr_pair_tsne_attract(int, unsigned int,
    unsigned int, unsigned int,
    const std::uint32_t*, const void*, const float*, float*, float*,
    std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
    std::uint64_t, std::uint64_t, unsigned int, unsigned int,
    int, float, unsigned int*, cudaStream_t);

extern "C" cudaError_t fastembedr_pair_tsne_attract_unary(int, unsigned int,
    unsigned int, unsigned int,
    const std::uint32_t*, const void*, const float*, float*, float*,
    std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
    std::uint64_t, std::uint64_t, unsigned int, unsigned int,
    int, float, unsigned int*, cudaStream_t);

extern "C" cudaError_t fastembedr_pair_tsne_prefix(const unsigned char*,
    const std::uint32_t*, unsigned int, std::uint32_t*, cudaStream_t);

extern "C" cudaError_t fastembedr_pair_tsne_add_tile(float*, const float*,
    std::uint64_t, cudaStream_t);

namespace {
using namespace pairtiles;
thread_local std::string last_error;

void check(cudaError_t status, const char* where) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
}

class DeviceBytes {
 public:
  DeviceBytes() = default;
  ~DeviceBytes() { if (ptr_) cudaFree(ptr_); }
  DeviceBytes(const DeviceBytes&) = delete;
  DeviceBytes& operator=(const DeviceBytes&) = delete;
  void reserve(U bytes) { check(cudaMalloc(&ptr_, size(bytes)), "device allocation"); }
  template <typename T> T* get() { return static_cast<T*>(ptr_); }
 private:
  void* ptr_ = nullptr;
};

class PinnedBytes {
 public:
  PinnedBytes() = default;
  ~PinnedBytes() { if (ptr_) cudaFreeHost(ptr_); }
  PinnedBytes(const PinnedBytes&) = delete;
  PinnedBytes& operator=(const PinnedBytes&) = delete;
  void reserve(U bytes) {
    check(cudaHostAlloc(&ptr_, size(bytes), cudaHostAllocDefault),
      "pinned pair allocation");
  }
  template <typename T> T* get() { return static_cast<T*>(ptr_); }
 private:
  void* ptr_ = nullptr;
};

class UploadStream {
 public:
  UploadStream() = default;
  ~UploadStream() { if (stream_) cudaStreamDestroy(stream_); }
  UploadStream(const UploadStream&) = delete;
  UploadStream& operator=(const UploadStream&) = delete;
  void create() {
    check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
      "create pair upload stream");
  }
  cudaStream_t get() const { return stream_; }
 private:
  cudaStream_t stream_ = nullptr;
};

class Event {
 public:
  Event() = default;
  ~Event() { if (event_) cudaEventDestroy(event_); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  void create() {
    check(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming),
      "create pair staging event");
  }
  cudaEvent_t get() const { return event_; }
 private:
  cudaEvent_t event_ = nullptr;
};

struct UploadSlot {
  PinnedBytes degrees, anchors, ids;
  DeviceBytes device_degrees, device_anchors, device_ids, device_ends;
  Event uploaded, consumed;
  bool used = false;

  void reserve(const StageSizes& bytes) {
    degrees.reserve(bytes.degree_bytes);
    anchors.reserve(bytes.anchor_bytes);
    ids.reserve(bytes.id_bytes);
    device_degrees.reserve(bytes.degree_bytes);
    device_anchors.reserve(bytes.anchor_bytes);
    device_ids.reserve(bytes.id_bytes);
    device_ends.reserve(bytes.end_bytes);
    uploaded.create();
    consumed.create();
  }

  void acquire() {
    if (!used) return;
    check(cudaEventSynchronize(consumed.get()), "reuse pair upload slot");
    used = false;
  }
};

class GradientDownloads {
 public:
  void reserve(U chunk_bytes) {
    chunk_ = chunk_bytes / sizeof(float);
    for (auto& slot : slots_) {
      slot.values.reserve(chunk_bytes);
      slot.ready.create();
    }
  }

  void enqueue(const float* source, float* target, U elements,
               cudaStream_t stream) {
    for (U first = 0; first < elements;) {
      if (count_ == slots_.size()) consume();
      auto& slot = slots_[(first_slot_ + count_) % slots_.size()];
      const auto take = std::min(chunk_, elements - first);
      check(cudaMemcpyAsync(slot.values.get<float>(), source + size(first),
          size(mul(take, sizeof(float))), cudaMemcpyDeviceToHost, stream),
        "download pinned pair gradient");
      check(cudaEventRecord(slot.ready.get(), stream), "mark pair gradient ready");
      slot.target = target + size(first);
      slot.elements = take;
      ++count_;
      first += take;
    }
  }

  void finish() {
    while (count_ > 0) consume();
  }

 private:
  void consume() {
    auto& slot = slots_[first_slot_];
    check(cudaEventSynchronize(slot.ready.get()), "wait for pinned pair gradient");
    const auto* values = slot.values.get<float>();
    for (U j = 0; j < slot.elements; ++j) slot.target[j] += values[j];
    first_slot_ = (first_slot_ + 1) % slots_.size();
    --count_;
  }

  struct Download {
    PinnedBytes values;
    Event ready;
    float* target = nullptr;
    U elements = 0;
  };
  std::array<Download, gradient_download_slots> slots_;
  U chunk_ = 0, first_slot_ = 0, count_ = 0;
};

struct Traffic {
  U edges = 0;
  U graph_payload = 0;
  U degree_prefix_h2d = 0;
  U ids_h2d = 0;
  U gradient_d2h = 0;
};

class Stage {
 public:
  Stage(const char* path, int dims, U rows_per_batch, U host_cap, U device_cap,
        const char* input_sha, const char* tile_sha, cudaStream_t stream,
        bool direct = false, bool unary = false, bool pinned_downloads = false,
        U owners = 1, bool verify_receipt = false)
      : reader_(path, host_cap, rows_per_batch, false), dims_(dims),
        stream_(stream), chunk_rows_(rows_per_batch), owner_tiles_(owners) {
    const auto& g = reader_.geometry();
    if ((dims != 2 && dims != 3) || !rows_per_batch || !input_sha || !tile_sha ||
        hex(reader_.header().source_sha) != input_sha ||
        hex(reader_.header().payload_sha) != tile_sha)
      throw std::runtime_error("invalid pair stage config or graph receipt");
    bytes_ = stage_sizes(g, rows_per_batch, dims,
      mul(reader_.cells().size(), sizeof(Cell)), pinned_downloads);
    if (unary && !direct)
      throw std::invalid_argument("device unary prefixes require ordered direct reads");
    if (verify_receipt && (!direct || !g.packed))
      throw std::invalid_argument("receipt verification requires direct packed reads");
    if (unary) unary_bytes_ = unary_stage_sizes(g, rows_per_batch, reader_.cells().size());
    const auto direct_host = direct ? direct_host_bytes(reader_.cells().size()) : 0;
    const auto host = add(add(add(bytes_.host, direct_host), unary_bytes_.host),
      owner_metadata_bytes(owner_tiles_));
    const auto device = add(add(bytes_.device, unary_bytes_.device),
      owner_gradient_bytes(g, dims, owner_tiles_));
    if (device > device_cap || host > host_cap)
      throw std::runtime_error("pair stage scratch exceeds its caps");
    if (direct) {
      direct_file_ = std::make_unique<ordered_reads::DirectFile>(path);
      direct_identity_ = direct_file_->info();
      check_direct_identity();
    }
    if (unary) unary_anchors_.resize(reader_.cells().size());
    const auto index_degrees = [&](const Cell& cell, const Byte* degree,
                                   U degree_bytes) {
      if (unary && cell.bitmap == 2) {
        const auto index = &cell - reader_.cells().data();
        const auto rows = g.rows(cell.source);
        unary_anchors_[index] = verify_receipt ?
          ordered_pairs::unary_receipt_anchors(cell, degree, degree_bytes,
            rows, rows_per_batch, g.k) :
          ordered_pairs::unary_chunk_anchors(cell, degree, rows,
            rows_per_batch, g.k);
      }
    };
    if (verify_receipt) reader_.scan_receipt(tile_sha, index_degrees);
    else reader_.scan_indexed([](U, U){}, index_degrees);
    if (direct) {
      check_direct_identity();
      sequence_ = std::make_unique<ordered_pairs::Sequence>(reader_, owner_tiles_);
    }
    check(cudaGetDevice(&device_), "select device for pair stage");
    cache_ = plan_gradient_cache(g, dims, device_cap - device, reader_.cells());
    if (unary) {
      bytes_.degree_bytes = unary_bytes_.degrees;
      unary_workspace_.reserve(unary_bytes_.workspace);
    }
    if (cache_.bytes) cached_gradients_.reserve(cache_.bytes);
    if (owner_tiles_ > 1) {
      owners_ = std::make_unique<DeviceBytes[]>(size(owner_tiles_ - 1));
      for (U i = 0; i < owner_tiles_ - 1; ++i)
        owners_[i].reserve(bytes_.gradient_tile);
      active_.resize(size(owner_tiles_));
    }
    source_.reserve(bytes_.gradient_tile);
    target_.reserve(bytes_.gradient_tile);
    invalid_.reserve(sizeof(unsigned int));
    if (bytes_.gradient_download_bytes) downloads_.reserve(bytes_.gradient_download_bytes);
    else transfer_.resize(size(bytes_.gradient_tile / sizeof(float)));
    upload_.create();
    for (auto& slot : slots_) slot.reserve(bytes_);
  }

  ~Stage() { drain(); }

  U cached_gradient_bytes() const { return cache_.bytes; }

  ordered_reads::Counters direct_traffic() const { return direct_traffic_; }
  U unary_chunks() const { return unary_chunks_; }

  bool set_device_update(U batch) {
    if (pending_ || ready_ || failed_) return false;
    device_update_rows_ = batch;
    return true;
  }

  const float* device_gradient(U first, U rows) {
    const auto& g = reader_.geometry();
    if (!ready_ || !rows || first >= g.n || rows > g.n - first) return nullptr;
    const auto tile = first / g.tile;
    if (cache_.offsets[tile] == no_gradient_cache) return nullptr;
    const auto span = direct_gradient_rows(g.first(tile), g.rows(tile),
      device_update_rows_);
    if (first < span.first || first >= span.end || rows > span.end - first)
      return nullptr;
    return cached_view(tile, first);
  }

  // An error in either stream cannot safely be followed by another fit step.
  void iterate(const float* y, float* gradient, float exaggeration, Traffic& io) {
    if (failed_) throw std::runtime_error("pair stage failed in a previous iteration");
    try {
      run(y, gradient, exaggeration, io);
    } catch (...) {
      failed_ = true;
      drain();
      throw;
    }
  }

 private:
  void drain() noexcept {
    if (!pending_) return;
    cudaStreamSynchronize(upload_.get());
    cudaStreamSynchronize(stream_);
    pending_ = false;
  }

  void check_direct_identity() const {
    if (!ordered_reads::same_file(direct_identity_, reader_.file_info()) ||
        !ordered_reads::same_file(direct_identity_, direct_file_->info()))
      throw std::runtime_error("packed graph identity changed during direct read");
  }

  void run(const float* y, float* gradient, float exaggeration, Traffic& io) {
    ready_ = false;
    const auto& g = reader_.geometry();
    int active_device = -1;
    check(cudaGetDevice(&active_device), "pair iteration device");
    cudaPointerAttributes attrs{};
    check(cudaPointerGetAttributes(&attrs, y), "pair coordinate residency");
    if (active_device != device_ || attrs.type != cudaMemoryTypeDevice ||
        attrs.device != device_ || !gradient)
      throw std::runtime_error("pair stage needs local device coordinates");
    io = {};
    direct_traffic_ = {};
    unary_chunks_ = 0;
    std::unique_ptr<ordered_reads::Reader> pass;
    if (direct_file_) {
      check_direct_identity();
      pass = std::make_unique<ordered_reads::Reader>(sequence_->ranges,
        direct_identity_.st_size, direct_read_alignment, direct_read_block_bytes,
        direct_read_depth, direct_read_workers, direct_read_ring_bytes,
        [&](void* ptr, std::size_t bytes, U offset, U) {
          return direct_file_->read(ptr, bytes, offset);
        });
    }
    U cell_index = 0;
    std::fill_n(gradient, size(mul(g.n, dims_)), 0.0f);
    pending_ = true;
    if (cache_.bytes)
      check(cudaMemsetAsync(cached_gradients_.get<void>(), 0, size(cache_.bytes),
        stream_), "reset cached pair gradients");
    check(cudaMemsetAsync(invalid_.get<void>(), 0, sizeof(unsigned int), stream_),
      "reset pair validation flag");
    run_owner_groups(y, gradient, exaggeration, io, pass.get(), cell_index);
    downloads_.finish();
    if (cache_.bytes) {
      for (U tile = 0; tile < g.tiles; ++tile) {
        const auto offset = cache_.offsets[tile];
        if (offset == no_gradient_cache) continue;
        const auto first = g.first(tile), end = add(first, g.rows(tile));
        const auto span = direct_gradient_rows(first, g.rows(tile),
          device_update_rows_);
        download_cache(tile, first, span.first - first, gradient, io);
        download_cache(tile, span.end, end - span.end, gradient, io);
      }
    }
    if (pass) {
      direct_traffic_ = pass->finish();
      check_direct_identity();
      if (cell_index != sequence_->cells.size() ||
          direct_traffic_.logical_bytes != io.graph_payload)
        throw std::runtime_error("direct pair stage did not consume its graph");
    }
    invalid_host_ = 0;
    check(cudaMemcpyAsync(&invalid_host_, invalid_.get<void>(), sizeof(invalid_host_),
      cudaMemcpyDeviceToHost, stream_), "read pair validation flag");
    check(cudaStreamSynchronize(stream_), "wait for pair iteration");
    pending_ = false;
    for (auto& slot : slots_) slot.used = false;
    if (invalid_host_ || io.edges != reader_.header().edges)
      throw std::runtime_error("pair stage missed or rejected directed edges");
    ready_ = true;
  }

  DeviceBytes& owner(U local) { return local ? owners_[local - 1] : source_; }

  void run_owner_groups(const float* y, float* gradient, float exaggeration,
                        Traffic& io, ordered_reads::Reader* pass,
                        U& cell_index) {
    const auto& g = reader_.geometry();
    const auto consume = [&](const Cell* cell, DeviceBytes& a, DeviceBytes& b) {
      process(cell, a, b, y, exaggeration, io, pass, cell_index);
    };
    Byte single_active = 0;
    auto* active = owner_tiles_ > 1 ? active_.data() : &single_active;
    for (U first = 0; first < g.tiles;) {
      const auto end = first + std::min(owner_tiles_, g.tiles - first);
      std::fill_n(active, end - first, Byte{0});
      for (U a = first; a < end; ++a) zero(owner(a - first), a);

      for (U a = first; a < end; ++a) {
        auto& left = owner(a - first);
        for (U b = a; b < end; ++b) {
          const auto* ab = reader_.find(a, b);
          const auto* ba = a == b ? nullptr : reader_.find(b, a);
          if (!ab && !ba) continue;
          auto& right = owner(b - first);
          consume(ab, left, right);
          consume(ba, right, left);
          active[a - first] = active[b - first] = 1;
        }
      }

      // Each later tile accumulates all contributions from this owner
      // group before it leaves device memory.
      for (U b = end; b < g.tiles; ++b) {
        bool touched = false;
        for (U a = first; a < end; ++a) {
          const auto* ab = reader_.find(a, b);
          const auto* ba = reader_.find(b, a);
          if (!ab && !ba) continue;
          if (!touched) zero(target_, b);
          auto& left = owner(a - first);
          consume(ab, left, target_);
          consume(ba, target_, left);
          active[a - first] = 1;
          touched = true;
        }
        if (touched) flush(target_, b, gradient, io);
      }
      for (U a = first; a < end; ++a)
        if (active[a - first]) flush(owner(a - first), a, gradient, io);
      first = end;
    }
  }

  void launch(UploadSlot& slot, const Cell& cell, U first, U rows,
              unsigned bits, unsigned shift, U edges, U degree_bytes,
              U anchor_bytes, U target_bytes, DeviceBytes& source,
              DeviceBytes& destination, const float* y, float exaggeration,
              Traffic& io, const PairUnaryPrefixConfig* unary) {
    const auto& g = reader_.geometry();
    const auto transfer = upload_.get();
    check(cudaMemcpyAsync(slot.device_degrees.get<void>(), slot.degrees.get<void>(),
      size(degree_bytes), cudaMemcpyHostToDevice, transfer), "upload pair degrees");
    if (anchor_bytes) check(cudaMemcpyAsync(slot.device_anchors.get<void>(),
      slot.anchors.get<void>(), size(anchor_bytes), cudaMemcpyHostToDevice,
      transfer), "upload pair prefix anchors");
    if (target_bytes) check(cudaMemcpyAsync(slot.device_ids.get<void>(),
      slot.ids.get<void>(), size(target_bytes), cudaMemcpyHostToDevice,
      transfer), "upload pair IDs");
    check(cudaEventRecord(slot.uploaded.get(), transfer), "record pair upload");
    check(cudaStreamWaitEvent(stream_, slot.uploaded.get(), 0), "await pair upload");
    if (unary) {
      check(fastembedr_pair_unary_prefix(slot.device_degrees.get<Byte>(), *unary,
        slot.device_ends.get<std::uint32_t>(), unary_workspace_.get<void>(),
        size(unary_bytes_.workspace), invalid_.get<unsigned int>(), stream_),
        "expand device unary pair prefix");
      ++unary_chunks_;
    } else check(fastembedr_pair_tsne_prefix(slot.device_degrees.get<Byte>(),
      slot.device_anchors.get<std::uint32_t>(), rows,
      slot.device_ends.get<std::uint32_t>(), stream_), "expand bounded pair prefixes");
    const auto attract = unary ? fastembedr_pair_tsne_attract_unary :
      fastembedr_pair_tsne_attract;
    check(attract(dims_, cell.width, bits, shift,
      slot.device_ends.get<std::uint32_t>(), slot.device_ids.get<void>(),
      y, source.get<float>(), destination.get<float>(),
      g.n, g.first(cell.source), g.rows(cell.source),
      g.first(cell.target), g.rows(cell.target), first, rows, edges, g.k,
      exaggeration, invalid_.get<unsigned int>(), stream_), "launch pair attraction");
    check(cudaEventRecord(slot.consumed.get(), stream_), "record pair slot consumption");
    slot.used = true;
    next_slot_ = (next_slot_ + 1) % stage_slots;
    io.edges = add(io.edges, edges);
    io.degree_prefix_h2d = add(io.degree_prefix_h2d, add(degree_bytes, anchor_bytes));
    io.ids_h2d = add(io.ids_h2d, target_bytes);
  }

  U process_unary(const Cell& cell, DeviceBytes& source, DeviceBytes& destination,
                  const float* y, float exaggeration, Traffic& io,
                  ordered_reads::Reader& pass, U sequence_index) {
    pass.begin_range(sequence_->ranges[sequence_index]);
    return reader_.with_wire_buffers([&](auto& degree, auto& targets) {
      return ordered_pairs::unary_wire_frames(reader_.geometry(), cell,
        unary_anchors_[&cell - reader_.cells().data()], chunk_rows_, degree, targets,
        [&](void* data, U count) { pass.read_exact(data, count); },
        [&](const ordered_pairs::UnaryFrame& frame, const Byte* degree_data,
            const Byte* ids) {
          const auto target_bytes = mul(ceil_div(frame.targets.bytes, 4), 4);
          if (frame.degrees.bytes > bytes_.degree_bytes || target_bytes > bytes_.id_bytes ||
              frame.config.rows > bytes_.end_bytes / sizeof(std::uint32_t))
            throw std::runtime_error("device unary chunk exceeds admitted upload slot");
          auto& slot = slots_[next_slot_];
          slot.acquire();
          std::memcpy(slot.degrees.get<void>(), degree_data, size(frame.degrees.bytes));
          if (target_bytes) std::memcpy(slot.ids.get<void>(), ids, size(target_bytes));
          launch(slot, cell, frame.first_row, frame.config.rows, frame.target_bits,
            frame.target_shift, frame.config.edges, frame.degrees.bytes, 0,
            target_bytes, source, destination, y, exaggeration, io, &frame.config);
        });
    });
  }

  void process(const Cell* c, DeviceBytes& source, DeviceBytes& destination,
               const float* y, float exaggeration, Traffic& io,
               ordered_reads::Reader* pass, U& cell_index) {
    if (!c) return;
    const auto degrees = [](const Byte*, U) {};
    const auto upload = [&](U first, U rows, const std::uint32_t* ends,
                            const TailSpan& ids, U edges) {
      const auto anchors = mul(ceil_div(rows, prefix_block_rows), sizeof(std::uint32_t));
      const auto targets = mul(ceil_div(ids.bytes, sizeof(std::uint32_t)), sizeof(std::uint32_t));
      if (rows > bytes_.degree_bytes || anchors > bytes_.anchor_bytes || targets > bytes_.id_bytes)
        throw std::runtime_error("pair chunk exceeds its admitted upload slot");
      auto& slot = slots_[next_slot_];
      slot.acquire();
      pack_prefixes(ends, rows, slot.degrees.get<Byte>(), slot.anchors.get<std::uint32_t>());
      if (targets) std::memcpy(slot.ids.get<void>(), ids.data, size(targets));
      launch(slot, *c, first, rows, ids.bits, ids.shift, edges, rows, anchors,
        targets, source, destination, y, exaggeration, io, nullptr);
    };
    U graph_payload;
    if (pass) {
      if (cell_index >= sequence_->cells.size() || sequence_->cells[cell_index] != c)
        throw std::runtime_error("direct pair cell order changed");
      const auto index = cell_index++;
      if (unary_bytes_.workspace && c->bitmap == 2)
        graph_payload = process_unary(*c, source, destination, y, exaggeration, io,
          *pass, index);
      else graph_payload = ordered_pairs::ordered_wire(reader_, *pass, *c,
        sequence_->ranges[index], degrees, upload);
    } else graph_payload = reader_.wire_chunks(*c, degrees, upload);
    io.graph_payload = add(io.graph_payload, graph_payload);
  }

  const float* cached_view(U tile, U first) {
    const auto offset = cache_.offsets[tile];
    const U row_offset = first - reader_.geometry().first(tile);
    const auto delta = mul(mul(row_offset, dims_), sizeof(float));
    return reinterpret_cast<const float*>(
      cached_gradients_.get<Byte>() + add(offset, delta));
  }

  void download_cache(U tile, U first, U rows, float* gradient, Traffic& io) {
    if (!rows) return;
    const auto bytes = mul(mul(rows, dims_), sizeof(float));
    check(cudaMemcpyAsync(gradient + mul(first, dims_), cached_view(tile, first),
       size(bytes), cudaMemcpyDeviceToHost, stream_), "download merged tile boundary");
    io.gradient_d2h = add(io.gradient_d2h, bytes);
  }

  U count(U tile) const { return mul(dims_, reader_.geometry().rows(tile)); }
  void zero(DeviceBytes& tile, U i) {
    check(cudaMemsetAsync(tile.get<void>(), 0, size(mul(count(i), sizeof(float))),
      stream_), "zero pair gradient");
  }
  void flush(DeviceBytes& tile, U i, float* gradient, Traffic& io) {
    const auto elements = count(i);
    const auto offset = cache_.offsets[i];
    if (offset != no_gradient_cache) {
      auto* cache = reinterpret_cast<float*>(cached_gradients_.get<Byte>() + offset);
      check(fastembedr_pair_tsne_add_tile(cache, tile.get<float>(), elements, stream_),
        "merge pair gradient in device cache");
      return;
    }
    const auto bytes = mul(elements, sizeof(float));
    auto* output = gradient + size(mul(dims_, reader_.geometry().first(i)));
    if (bytes_.gradient_download_bytes) {
      downloads_.enqueue(tile.get<float>(), output, elements, stream_);
    } else {
      check(cudaMemcpyAsync(transfer_.data(), tile.get<void>(), size(bytes),
        cudaMemcpyDeviceToHost, stream_), "download pair gradient");
      check(cudaStreamSynchronize(stream_), "wait for pair gradient");
      for (U j = 0; j < elements; ++j) output[j] += transfer_[j];
    }
    io.gradient_d2h = add(io.gradient_d2h, bytes);
  }

  Reader reader_;
  std::unique_ptr<ordered_reads::DirectFile> direct_file_;
  std::unique_ptr<ordered_pairs::Sequence> sequence_;
  struct stat direct_identity_{};
  ordered_reads::Counters direct_traffic_{};
  int dims_;
  cudaStream_t stream_;
  int device_ = -1;
  StageSizes bytes_{};
  DeviceBytes source_, target_, invalid_, cached_gradients_;
  GradientCache cache_;
  UploadStream upload_;
  std::array<UploadSlot, stage_slots> slots_;
  U next_slot_ = 0;
  unsigned int invalid_host_ = 0;
  bool pending_ = false, failed_ = false, ready_ = false;
  U device_update_rows_ = 0;
  U chunk_rows_ = 0, unary_chunks_ = 0, owner_tiles_ = 1;
  std::unique_ptr<DeviceBytes[]> owners_;
  std::vector<Byte> active_;
  UnaryStageSizes unary_bytes_{};
  DeviceBytes unary_workspace_;
  std::vector<std::vector<U>> unary_anchors_;
  std::vector<float> transfer_;
  GradientDownloads downloads_;
};
}  // namespace

extern "C" const char* fastembedr_pair_tsne_last_error() {
  return last_error.c_str();
}

extern "C" void* fastembedr_pair_tsne_stage_create(const char* path, int dims,
    std::uint64_t chunk_rows, std::uint64_t host_cap, std::uint64_t device_cap,
    const char* input_sha, const char* tile_sha, cudaStream_t stream) {
  try {
    return new Stage(path, dims, chunk_rows, host_cap, device_cap,
      input_sha, tile_sha, stream);
  } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}

extern "C" void* fastembedr_pair_tsne_stage_create_direct(const char* path, int dims,
    std::uint64_t chunk_rows, std::uint64_t host_cap, std::uint64_t device_cap,
    const char* input_sha, const char* tile_sha, cudaStream_t stream) {
  try {
    return new Stage(path, dims, chunk_rows, host_cap, device_cap,
      input_sha, tile_sha, stream, true);
  } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}

extern "C" void* fastembedr_pair_tsne_stage_create_unary(const char* path, int dims,
    std::uint64_t chunk_rows, std::uint64_t host_cap, std::uint64_t device_cap,
    const char* input_sha, const char* tile_sha, cudaStream_t stream) {
  try {
    return new Stage(path, dims, chunk_rows, host_cap, device_cap,
      input_sha, tile_sha, stream, true, true);
  } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}

extern "C" void* fastembedr_pair_tsne_stage_create_mode(const char* path,
    int dims, std::uint64_t chunk_rows, std::uint64_t host_cap,
    std::uint64_t device_cap, const char* input_sha, const char* tile_sha,
    cudaStream_t stream, bool direct, bool unary, bool pinned_downloads,
    std::uint64_t owner_tiles, bool verify_receipt) {
  try {
    return new Stage(path, dims, chunk_rows, host_cap, device_cap,
      input_sha, tile_sha, stream, direct, unary, pinned_downloads, owner_tiles,
      verify_receipt);
  } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}

extern "C" std::uint64_t fastembedr_pair_tsne_stage_unary_chunks(void* raw) {
  return raw ? static_cast<Stage*>(raw)->unary_chunks() : 0;
}

extern "C" void fastembedr_pair_tsne_stage_direct_traffic(void* raw, std::uint64_t* out) {
  const auto io = static_cast<Stage*>(raw)->direct_traffic();
  out[0] = io.request_bytes;
  out[1] = io.returned_bytes;
  out[2] = io.logical_bytes;
  out[3] = io.storage_wait_ns;
}

extern "C" int fastembedr_pair_tsne_stage_attract(void* raw, const float* y,
    float* host_gradient, float exaggeration, std::uint64_t* counters) {
  try {
    if (!raw || !counters) throw std::runtime_error("missing pair stage context");
    Traffic io;
    static_cast<Stage*>(raw)->iterate(y, host_gradient, exaggeration, io);
    counters[0] = io.edges;
    counters[1] = io.graph_payload;
    counters[2] = io.degree_prefix_h2d;
    counters[3] = io.ids_h2d;
    counters[4] = io.gradient_d2h;
    return 0;
  } catch (const std::exception& e) { last_error = e.what(); return 1; }
}

extern "C" int fastembedr_pair_tsne_stage_device_update(void* raw, std::uint64_t rows) {
  return !raw || !static_cast<Stage*>(raw)->set_device_update(rows);
}

extern "C" const float* fastembedr_pair_tsne_stage_device_gradient(void* raw,
    std::uint64_t first, std::uint64_t rows) {
  return raw ? static_cast<Stage*>(raw)->device_gradient(first, rows) : nullptr;
}

extern "C" std::uint64_t fastembedr_pair_tsne_stage_cache_bytes(void* raw) {
  return raw ? static_cast<Stage*>(raw)->cached_gradient_bytes() : 0;
}

extern "C" void fastembedr_pair_tsne_stage_destroy(void* raw) {
  delete static_cast<Stage*>(raw);
}

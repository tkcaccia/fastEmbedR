#ifndef FER_SPECTRAL_PACKED_TAIL_READ_H
#define FER_SPECTRAL_PACKED_TAIL_READ_H

#include "stream_timing.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unistd.h>

namespace fer_spectral_provider {
namespace detail {

class DirectPackedRead {
 public:
  using Byte = unsigned char;
  using Count = std::uint64_t;

  DirectPackedRead(int fd, Count bytes, std::size_t alignment,
                   Count slab_bytes = 8U << 20,
                   ordered_stream_timing::Ledger* timing = nullptr)
      : fd_(fd), size_(bytes), alignment_(alignment), slab_bytes_(slab_bytes),
        timing_(timing) {
    static_assert(sizeof(off_t) >= 8, "Direct spectral reads need large files");
    require(alignment >= sizeof(void*) && alignment <= (64U << 10) &&
        (alignment & (alignment - 1)) == 0,
        "Unsupported ordered graph direct I/O alignment");
    require(slab_bytes && slab_bytes % alignment == 0,
        "Packed cache slab must satisfy direct I/O alignment");
  }

  Count scratch_bytes(Count largest_request) const {
    return std::max(largest_request, slab_bytes_) + 3 * alignment_;
  }

  Count charge(Count first, Count end) const {
    require(first < end && end <= size_, "Invalid packed tail frame extent");
    const auto start = align_down(first);
    const auto bytes = std::min(size_, align_up(end)) - start;
    const auto overhead = sizeof(Slab) + 2 * alignment_;
    const auto slabs = count_slabs(bytes);
    require(slabs <= (UINT64_MAX - bytes) / overhead,
        "Packed tail allocation charge overflows");
    return bytes + slabs * overhead;
  }

  // Call once at a quiescent point, after authentication and prefix upload.
  void retain(Count first, Count end, Count ceiling) {
    require(!slabs_ && charge(first, end) <= ceiling,
        "Packed tail span exceeds its cache ceiling");
    const auto start = align_down(first);
    const auto last = std::min(size_, align_up(end));
    const auto n = count_slabs(last - start);
    require(n <= SIZE_MAX / sizeof(Slab), "Packed tail index exceeds size_t");
    auto slots = std::make_unique<Slab[]>(static_cast<std::size_t>(n));
    start_ = start;
    end_ = last;
    charged_ = charge(first, end);
    slabs_ = std::move(slots);
  }

  Count charged_bytes() const { return charged_; }
  Count direct_read_bytes() const { return direct_read_bytes_.load(); }
  Count cache_fill_bytes() const { return cache_fill_bytes_.load(); }
  Count cache_hit_bytes() const { return cache_hit_bytes_.load(); }

  void read(Count at, std::size_t count, void* output) const {
    require(at <= size_ && count <= size_ - at && (!count || output),
        "Ordered direct read exceeds file");
    auto* dest = static_cast<Byte*>(output);
    while (count) {
      if (!slabs_ || at >= end_) {
        read_direct(at, count, dest);
        return;
      }
      const auto take = static_cast<std::size_t>(std::min<Count>(
          count, at < start_ ? start_ - at : end_ - at));
      if (at < start_) read_direct(at, take, dest);
      else read_cache(at, take, dest);
      at += take;
      count -= take;
      dest += take;
    }
  }

 private:
  using Aligned = std::unique_ptr<Byte, decltype(&std::free)>;
  struct Slab {
    std::mutex mutex;
    Aligned data{nullptr, &std::free};
  };

  static void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
  }

  static void record(std::atomic<Count>& counter, Count bytes) {
    require(counter.fetch_add(bytes, std::memory_order_relaxed) <=
        UINT64_MAX - bytes, "Packed direct I/O counter overflow");
  }

  Count align_down(Count n) const { return n & ~(Count(alignment_) - 1); }
  Count align_up(Count n) const { return align_down(n + alignment_ - 1); }
  Count count_slabs(Count n) const {
    return n / slab_bytes_ + (n % slab_bytes_ != 0);
  }

  Aligned aligned(Count bytes) const {
    require(bytes <= SIZE_MAX, "Packed direct buffer exceeds size_t");
    void* address = nullptr;
    const auto status = ::posix_memalign(&address, alignment_,
                                        static_cast<std::size_t>(bytes));
    require(status == 0, "Cannot allocate ordered graph direct I/O buffer");
    return Aligned(static_cast<Byte*>(address), &std::free);
  }

  void read_aligned(Count at, Count count, Count required, Byte* out) const {
    require(count <= SSIZE_MAX, "Packed direct transfer exceeds ssize_t");
    while (required) {
      using namespace ordered_stream_timing;
      const auto got = measure(timing_, Step::read, [&] {
        return ::pread(fd_, out, static_cast<std::size_t>(count),
            static_cast<off_t>(at));
      });
      if (got < 0 && errno == EINTR) continue;
      require(got > 0, "Ordered graph direct read failed or was incomplete");
      const auto n = static_cast<Count>(got);
      record(direct_read_bytes_, n);
      if (n >= required) return;
      require(n % alignment_ == 0, "Unaligned short ordered graph direct read");
      at += n;
      count -= n;
      required -= n;
      out += n;
    }
  }

  void read_direct(Count at, std::size_t count, Byte* out) const {
    const auto start = align_down(at);
    const auto end = align_up(at + count);
    if (at == start && count == end - start &&
        reinterpret_cast<std::uintptr_t>(out) % alignment_ == 0) {
      read_aligned(at, count, count, out);
    } else {
      auto staging = aligned(end - start);
      read_aligned(start, end - start, at + count - start, staging.get());
      std::memcpy(out, staging.get() + (at - start), count);
    }
  }

  void read_cache(Count at, std::size_t count, Byte* out) const {
    while (count) {
      const auto slot = (at - start_) / slab_bytes_;
      const auto begin = start_ + slot * slab_bytes_;
      const auto size = std::min(slab_bytes_, end_ - begin);
      const auto offset = at - begin;
      const auto take = std::min<Count>(count, size - offset);
      auto& slab = slabs_[slot];
      const Byte* data = nullptr;
      {
        std::lock_guard<std::mutex> lock(slab.mutex);
        if (slab.data) {
          record(cache_hit_bytes_, take);
        } else {
          // Tail slabs begin at an aligned offset. Keep only real file bytes.
          auto storage = aligned(size);
          read_direct(begin, static_cast<std::size_t>(size), storage.get());
          slab.data = std::move(storage);
          record(cache_fill_bytes_, size);
        }
        data = slab.data.get();
      }
      std::memcpy(out, data + offset, take);
      at += take;
      count -= static_cast<std::size_t>(take);
      out += take;
    }
  }

  int fd_;
  Count size_;
  std::size_t alignment_;
  Count slab_bytes_;
  ordered_stream_timing::Ledger* timing_;
  Count start_ = 0, end_ = 0, charged_ = 0;
  std::unique_ptr<Slab[]> slabs_;
  mutable std::atomic<Count> direct_read_bytes_{0};
  mutable std::atomic<Count> cache_fill_bytes_{0}, cache_hit_bytes_{0};
};

}  // namespace detail
}  // namespace fer_spectral_provider

#endif

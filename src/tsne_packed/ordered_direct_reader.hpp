#ifndef FASTEMBEDR_EXPERIMENT_ORDERED_DIRECT_READER_H
#define FASTEMBEDR_EXPERIMENT_ORDERED_DIRECT_READER_H

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace ordered_reads {
using U = std::uint64_t;
using Byte = unsigned char;
using Clock = std::chrono::steady_clock;
struct Range { U offset, bytes; };

inline U add(U a, U b) {
  if (b > UINT64_MAX - a) throw std::overflow_error("read extent overflow");
  return a + b;
}

inline bool same_file(const struct stat& a, const struct stat& b) {
  return a.st_dev == b.st_dev && a.st_ino == b.st_ino &&
    a.st_size == b.st_size && a.st_mtim.tv_sec == b.st_mtim.tv_sec &&
    a.st_mtim.tv_nsec == b.st_mtim.tv_nsec &&
    a.st_ctim.tv_sec == b.st_ctim.tv_sec &&
    a.st_ctim.tv_nsec == b.st_ctim.tv_nsec;
}

class DirectFile {
 public:
  explicit DirectFile(const std::string& path) :
      fd_(::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC)) {
    if (fd_ == -1)
      throw std::runtime_error("cannot open pinned graph for direct I/O");
  }
  ~DirectFile() { ::close(fd_); }
  DirectFile(const DirectFile&) = delete;
  DirectFile& operator=(const DirectFile&) = delete;
  struct stat info() const {
    struct stat out{};
    if (::fstat(fd_, &out) || !S_ISREG(out.st_mode) || out.st_size < 0)
      throw std::runtime_error("invalid direct graph file");
    return out;
  }
  ssize_t read(void* ptr, std::size_t bytes, U offset) const {
    if (offset > U(std::numeric_limits<off_t>::max()))
      throw std::overflow_error("direct file offset overflow");
    return ::pread(fd_, ptr, bytes, static_cast<off_t>(offset));
  }
 private:
  int fd_;
};

struct Counters {
  U blocks = 0, request_bytes = 0, returned_bytes = 0, logical_bytes = 0;
  U read_calls = 0, storage_wait_ns = 0, summed_worker_ns = 0;
};

class Reader {
 public:
  using Read = std::function<ssize_t(void*, std::size_t, U, U)>;

  Reader(std::vector<Range> ranges, U size, U alignment, U block_bytes,
         U depth, U workers, U budget, Read read)
      : ranges_(std::move(ranges)), align_(alignment),
        block_bytes_(block_bytes), read_(std::move(read)) {
    if (!depth || depth > 64 || !workers || workers > depth ||
        alignment < sizeof(void*) || (alignment & (alignment - 1)) ||
        !block_bytes || block_bytes % alignment || block_bytes > budget / depth ||
        block_bytes > size_t(std::numeric_limits<ssize_t>::max()) ||
        size > U(std::numeric_limits<off_t>::max()) || !read_)
      throw std::invalid_argument("invalid or over-cap direct read ring");
    for (const auto& range : ranges_) {
      if (!range.bytes || add(range.offset, range.bytes) > size)
        throw std::invalid_argument("direct read range outside source");
    }
    slots_.resize(depth);
    for (auto& slot : slots_) {
      void* ptr = nullptr;
      if (::posix_memalign(&ptr, alignment, block_bytes))
        throw std::bad_alloc();
      slot.storage.reset(static_cast<Byte*>(ptr));
    }
    if (!ranges_.empty()) physical_ = aligned_start(ranges_[0].offset);
    try {
      for (U i = 0; i < workers; ++i)
        workers_.emplace_back([this] { worker(); });
    } catch (...) {
      stop();
      throw;
    }
  }

  ~Reader() { stop(); }
  Reader(const Reader&) = delete;
  Reader& operator=(const Reader&) = delete;

  void begin_range(Range range) {
    if (remaining_ || input_range_ >= ranges_.size() ||
        ranges_[input_range_].offset != range.offset ||
        ranges_[input_range_].bytes != range.bytes)
      throw std::runtime_error("direct graph range order or size mismatch");
    remaining_ = range.bytes;
    ++input_range_;
  }

  void read_exact(void* destination, U bytes) {
    if (bytes > remaining_ || (bytes && !destination))
      throw std::runtime_error("direct read crosses logical range boundary");
    auto* out = static_cast<Byte*>(destination);
    for (U done = 0; done < bytes;) {
      std::unique_lock<std::mutex> guard(mutex_);
      auto& slot = slots_[sequence_ % slots_.size()];
      const auto waiting = Clock::now();
      ready_.wait(guard, [&] { return failure_ || slot.state == State::ready; });
      totals_.storage_wait_ns += elapsed(waiting);
      if (failure_) std::rethrow_exception(failure_);
      if (slot.work.number != sequence_ || slot.work.range + 1 != input_range_)
        throw std::runtime_error("direct reader lost its FIFO sequence");
      const U avail = slot.work.count - consumed_;
      const U copy = std::min(avail, bytes - done);
      const auto* source = slot.storage.get() + slot.work.trim + consumed_;
      guard.unlock();
      std::memcpy(out + done, source, copy);
      guard.lock();
      consumed_ += copy;
      done += copy;
      if (consumed_ == slot.work.count) {
        ++sequence_;
        consumed_ = 0;
        slot.state = State::empty;
        ready_.notify_all();
      }
      totals_.logical_bytes += copy;
    }
    remaining_ -= bytes;
  }

  Counters finish() const {
    std::lock_guard<std::mutex> guard(mutex_);
    if (failure_) std::rethrow_exception(failure_);
    if (remaining_ || input_range_ != ranges_.size() ||
        sequence_ != totals_.blocks)
      throw std::runtime_error("direct graph scan is incomplete");
    return totals_;
  }

 private:
  enum class State { empty, loading, ready };
  struct Work { U number, range, offset, requested, trim, count; };
  struct Slot {
    std::unique_ptr<Byte, decltype(&std::free)> storage{nullptr, &std::free};
    State state = State::empty;
    Work work{};
  };

  U aligned_start(U x) const { return x / align_ * align_; }

  Work take() {
    const auto range = ranges_[next_range_];
    const auto end = range.offset + range.bytes;
    const auto spare = end - physical_;
    const auto blocks = (spare - 1) / align_ + 1;
    const auto bytes = std::min(block_bytes_, blocks * align_);
    const auto start = std::max(physical_, range.offset);
    const auto next = std::min(end, physical_ + bytes);
    Work work{issued_++, next_range_, physical_, bytes, start - physical_,
              next - start};
    physical_ += bytes;
    if (next == end && ++next_range_ < ranges_.size())
      physical_ = aligned_start(ranges_[next_range_].offset);
    return work;
  }

  static U elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
      Clock::now() - start).count();
  }

  void worker() noexcept {
    try {
      for (;;) {
        std::unique_lock<std::mutex> guard(mutex_);
        ready_.wait(guard, [&] {
          return stopped_ || failure_ || next_range_ == ranges_.size() ||
            slots_[issued_ % slots_.size()].state == State::empty;
        });
        if (stopped_ || failure_ || next_range_ == ranges_.size()) return;
        auto& slot = slots_[issued_ % slots_.size()];
        slot.work = take();
        slot.state = State::loading;
        const auto work = slot.work;
        guard.unlock();
        const auto began = Clock::now();
        U requested = 0, received = 0, calls = 0;
        while (received < work.trim + work.count) {
          const U length = work.requested - received;
          requested = add(requested, length);
          ++calls;
          const auto n = read_(slot.storage.get() + received, length,
                               work.offset + received, work.number);
          if (n < 0 && errno == EINTR) continue;
          if (n <= 0 || U(n) > length)
            throw std::runtime_error("incomplete or failed direct graph read");
          received += U(n);
          if (received < work.trim + work.count && received % align_)
            throw std::runtime_error("unaligned short direct graph read");
        }
        guard.lock();
        slot.state = State::ready;
        ++totals_.blocks;
        totals_.request_bytes += requested;
        totals_.returned_bytes += received;
        totals_.read_calls += calls;
        totals_.summed_worker_ns += elapsed(began);
        ready_.notify_all();
      }
    } catch (...) {
      std::lock_guard<std::mutex> guard(mutex_);
      if (!failure_) failure_ = std::current_exception();
      ready_.notify_all();
    }
  }

  void stop() noexcept {
    {
      std::lock_guard<std::mutex> guard(mutex_);
      stopped_ = true;
      ready_.notify_all();
    }
    for (auto& worker : workers_)
      if (worker.joinable()) worker.join();
  }

  std::vector<Range> ranges_;
  U align_, block_bytes_, issued_ = 0, physical_ = 0;
  U next_range_ = 0, input_range_ = 0, remaining_ = 0, sequence_ = 0, consumed_ = 0;
  Read read_;
  std::vector<Slot> slots_;
  std::vector<std::thread> workers_;
  mutable std::mutex mutex_;
  std::condition_variable ready_;
  std::exception_ptr failure_;
  Counters totals_;
  bool stopped_ = false;
};
}  // namespace ordered_reads
#endif

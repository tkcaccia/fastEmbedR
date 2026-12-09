#ifndef FASTEMBEDR_TSNE_ID_PREFETCH_H
#define FASTEMBEDR_TSNE_ID_PREFETCH_H

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <ios>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

struct TsneIdRead {
  std::uint64_t offset, bytes;
  void* pointer;
  unsigned slot;
};

class TsneIdPrefetch {
public:
  using Read = std::function<void(const TsneIdRead&)>;

  // The callback must read exactly the requested slice or throw. A callback
  // serving multiple workers must support concurrent positional reads.
  explicit TsneIdPrefetch(Read read, unsigned workers = 1,
                          std::uint64_t slice_bytes = 0)
      : read_(std::move(read)),
        slice_bytes_(slice_bytes ? slice_bytes :
          (workers > 1 ? 4 * 1024 * 1024 :
           std::numeric_limits<std::uint64_t>::max())) {
    if (!read_ || !workers || workers > workers_.size())
      throw std::runtime_error("Invalid compact t-SNE prefetch workers.");
    try {
      for (unsigned i = 0; i < workers; ++i)
        workers_[i] = std::thread([this] { read_loop(); });
    } catch (...) {
      stop_and_join();
      throw;
    }
  }

  // Sum of callback times, which can overlap across workers.
  double read_seconds() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return read_seconds_;
  }

  std::uint64_t requests() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return requests_;
  }

  unsigned max_in_flight() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return max_in_flight_;
  }

  TsneIdPrefetch(const TsneIdPrefetch&) = delete;
  TsneIdPrefetch& operator=(const TsneIdPrefetch&) = delete;

  ~TsneIdPrefetch() { stop_and_join(); }

  void submit(TsneIdRead read) {
    const auto limit = std::uint64_t(
      std::numeric_limits<std::streamoff>::max());
    if (read.slot >= slots_.size() || !read.pointer || !read.bytes ||
        read.offset > limit || read.bytes > limit - read.offset ||
        read.bytes > std::uint64_t(std::numeric_limits<std::streamsize>::max())
        || read.bytes >
          std::uint64_t(std::numeric_limits<std::ptrdiff_t>::max()))
      throw std::runtime_error("Invalid compact t-SNE prefetch range.");
    {
      std::lock_guard<std::mutex> lock(mutex_);
      check_error();
      auto& slot = slots_[read.slot];
      if (slot.waiting)
        throw std::runtime_error("Compact t-SNE buffer is still in use.");
      pending_.push_back(read.slot);
      slot = {read, 0, read.bytes, true};
    }
    wake_.notify_all();
  }

  const void* take(unsigned index) {
    std::unique_lock<std::mutex> lock(mutex_);
    auto& slot = slots_.at(index);
    if (!slot.waiting)
      throw std::runtime_error("Compact t-SNE buffer was not requested.");
    wake_.wait(lock, [&] {
      return error_ ? in_flight_ == 0 : slot.remaining == 0;
    });
    check_error();
    slot.waiting = false;
    return slot.read.pointer;
  }

private:
  struct Slot {
    TsneIdRead read{};
    std::uint64_t dispatched = 0, remaining = 0;
    bool waiting = false;
  };

  void check_error() const {
    if (error_) std::rethrow_exception(error_);
  }

  void stop_and_join() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    wake_.notify_all();
    for (auto& worker : workers_)
      if (worker.joinable()) worker.join();
  }

  void read_loop() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
      wake_.wait(lock, [&] { return stopping_ || !pending_.empty(); });
      if (stopping_) return;
      auto& slot = slots_[pending_.front()];
      const auto skip = slot.dispatched;
      const auto bytes = std::min(slice_bytes_, slot.read.bytes - skip);
      const TsneIdRead read{slot.read.offset + skip, bytes,
        static_cast<unsigned char*>(slot.read.pointer) + skip, slot.read.slot};
      slot.dispatched += bytes;
      if (slot.dispatched == slot.read.bytes) pending_.pop_front();
      ++requests_;
      max_in_flight_ = std::max(max_in_flight_, ++in_flight_);
      lock.unlock();

      const auto started = std::chrono::steady_clock::now();
      std::exception_ptr failure;
      try {
        read_(read);
      } catch (...) {
        failure = std::current_exception();
      }
      const auto elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();

      lock.lock();
      --in_flight_;
      read_seconds_ += elapsed;
      if (failure) {
        if (!error_) error_ = failure;
        stopping_ = true;
      } else {
        slot.remaining -= bytes;
      }
      if (!slot.remaining || stopping_) wake_.notify_all();
    }
  }

  Read read_;
  const std::uint64_t slice_bytes_;
  double read_seconds_ = 0.0;
  std::uint64_t requests_ = 0;
  unsigned in_flight_ = 0, max_in_flight_ = 0;
  mutable std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<unsigned> pending_;
  std::array<Slot, 2> slots_{};
  std::exception_ptr error_;
  bool stopping_ = false;
  std::array<std::thread, 3> workers_{};
};

#endif

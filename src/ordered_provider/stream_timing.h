#ifndef FASTEMBEDR_ORDERED_STREAM_TIMING_H
#define FASTEMBEDR_ORDERED_STREAM_TIMING_H

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace ordered_stream_timing {

enum class Step {
  read, decode, wave, row_prefix, row_plan, slot_wait, feed, enqueue,
  begin, drain, count
};

struct Measure {
  std::uint64_t calls = 0;
  std::uint64_t nanoseconds = 0;
};

using Snapshot = std::array<Measure, static_cast<std::size_t>(Step::count)>;
using Clock = std::chrono::steady_clock;

class Ledger {
 public:
  void add(Step step, std::uint64_t nanoseconds) {
    auto& measure = values_[static_cast<std::size_t>(step)];
    measure.calls.fetch_add(1, std::memory_order_relaxed);
    measure.nanoseconds.fetch_add(nanoseconds, std::memory_order_relaxed);
  }

  // Call when all of the stage's workers have joined.
  Snapshot snapshot() const {
    Snapshot result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
      result[i].calls = values_[i].calls.load(std::memory_order_relaxed);
      result[i].nanoseconds =
        values_[i].nanoseconds.load(std::memory_order_relaxed);
    }
    return result;
  }

 private:
  struct Counter {
    std::atomic<std::uint64_t> calls{0};
    std::atomic<std::uint64_t> nanoseconds{0};
  };
  std::array<Counter, static_cast<std::size_t>(Step::count)> values_{};
};

class Scope {
 public:
  Scope(Ledger* ledger, Step step)
      : ledger_(ledger), step_(step),
        start_(ledger ? Clock::now() : Clock::time_point{}) {}
  ~Scope() {
    if (ledger_) {
      const int error = errno;
      const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now() - start_).count();
      ledger_->add(step_, static_cast<std::uint64_t>(ns));
      errno = error;
    }
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;

 private:
  Ledger* ledger_;
  Step step_;
  Clock::time_point start_;
};

template<class Apply>
decltype(auto) measure(Ledger* ledger, Step step, Apply&& apply) {
  const Scope scope(ledger, step);
  return apply();
}

}  // namespace ordered_stream_timing
#endif

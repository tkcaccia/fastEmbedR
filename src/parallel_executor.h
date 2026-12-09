/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

class ParallelExecutor {
 public:
  explicit ParallelExecutor(const int max_threads) :
    max_threads_(std::max(1, max_threads)) {
    workers_.reserve(static_cast<std::size_t>(max_threads_ - 1));
    try {
      for (int thread_id = 1; thread_id < max_threads_; ++thread_id) {
        workers_.emplace_back([this, thread_id]() { worker_loop(thread_id); });
      }
    } catch (...) {
      stop_workers();
      throw;
    }
  }

  ParallelExecutor(const ParallelExecutor&) = delete;
  ParallelExecutor& operator=(const ParallelExecutor&) = delete;

  ~ParallelExecutor() { stop_workers(); }

  int max_threads() const {
    return max_threads_;
  }

  template <typename Function>
  void run(std::int64_t n, int requested_threads, Function& fn) {
    const int active_threads = static_cast<int>(std::clamp<std::int64_t>(
      n, 1, std::max(1, std::min(requested_threads, max_threads_))));
    if (active_threads <= 1 || n < 2) {
      fn(0, n, 0);
      return;
    }

    const auto chunk = 1 + (n - 1) / active_threads;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      task_ = [&fn](std::int64_t begin, std::int64_t end, int thread_id) {
        fn(begin, end, thread_id);
      };
      n_ = n;
      active_threads_ = active_threads;
      chunk_ = chunk;
      completed_workers_ = 0;
      worker_error_ = nullptr;
      ++generation_;
    }
    start_cv_.notify_all();

    std::exception_ptr main_error;
    try {
      fn(0, std::min(n, chunk), 0);
    } catch (...) {
      main_error = std::current_exception();
    }

    std::exception_ptr worker_error;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      done_cv_.wait(lock, [this]() {
        return completed_workers_ == static_cast<int>(workers_.size());
      });
      worker_error = worker_error_;
      task_ = nullptr;
    }
    if (main_error != nullptr) std::rethrow_exception(main_error);
    if (worker_error != nullptr) std::rethrow_exception(worker_error);
  }

 private:
  void stop_workers() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
      ++generation_;
    }
    start_cv_.notify_all();
    for (std::thread& worker : workers_) worker.join();
  }

  void worker_loop(const int thread_id) {
    std::uint64_t observed_generation = 0;
    while (true) {
      std::function<void(std::int64_t, std::int64_t, int)> task;
      std::int64_t begin = 0;
      std::int64_t end = 0;
      bool active = false;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        start_cv_.wait(lock, [this, observed_generation]() {
          return stop_ || generation_ != observed_generation;
        });
        if (stop_) return;
        observed_generation = generation_;
        task = task_;
        active = thread_id < active_threads_;
        if (active) {
          const auto first = static_cast<std::int64_t>(thread_id) * chunk_;
          begin = std::min(n_, first);
          end = std::min(n_, first + chunk_);
          active = begin < end;
        }
      }

      if (active) {
        try {
          task(begin, end, thread_id);
        } catch (...) {
          std::lock_guard<std::mutex> lock(mutex_);
          if (worker_error_ == nullptr)
            worker_error_ = std::current_exception();
        }
      }

      {
        std::lock_guard<std::mutex> lock(mutex_);
        ++completed_workers_;
        if (completed_workers_ == static_cast<int>(workers_.size())) {
          done_cv_.notify_one();
        }
      }
    }
  }

  int max_threads_ = 1;
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable start_cv_;
  std::condition_variable done_cv_;
  std::function<void(std::int64_t, std::int64_t, int)> task_;
  std::uint64_t generation_ = 0;
  std::int64_t n_ = 0;
  int active_threads_ = 1;
  std::int64_t chunk_ = 0;
  int completed_workers_ = 0;
  std::exception_ptr worker_error_;
  bool stop_ = false;
};

#ifndef FER_SPECTRAL_CUDA_PACKED_FEED_H
#define FER_SPECTRAL_CUDA_PACKED_FEED_H

#include "massive_umap_cuda.h"
#include "ordered_provider/spectral_packed_cuda_plan.h"
#include "ordered_provider/graph.h"

namespace fer_a2_cuda {
namespace timing = ordered_stream_timing;

struct FeedTiming {
  using Clock = std::chrono::steady_clock;
  using Count = std::uint64_t;
  Count products = 0, reads = 0, uploads = 0, slices = 0, windows = 0;
  Count upload_bytes = 0, descriptor_bytes = 0;
  double wire_s = 0, plan_s = 0, window_s = 0, upload_s = 0, slice_s = 0;

  static double seconds_since(Clock::time_point began) {
    return std::chrono::duration<double>(Clock::now() - began).count();
  }

  Rcpp::List to_list(Count cached_rows, Count tile_edges,
      Count streamed_edges, bool prefetch,
      double host_bytes, double device_bytes) const {
    return Rcpp::List::create(
      Rcpp::Named("mode") = "device",
      Rcpp::Named("products") = static_cast<double>(products),
      Rcpp::Named("prefetch") = prefetch,
      Rcpp::Named("frame_windows") = static_cast<double>(windows),
      Rcpp::Named("unique_wire_reads") = static_cast<double>(reads),
      Rcpp::Named("unique_encoded_uploads") = static_cast<double>(uploads),
      Rcpp::Named("encoded_upload_bytes") = static_cast<double>(upload_bytes),
      Rcpp::Named("descriptor_upload_bytes") =
        static_cast<double>(descriptor_bytes),
      Rcpp::Named("duplicate_uploads") = 0.0,
      Rcpp::Named("slices") = static_cast<double>(slices),
      Rcpp::Named("stock_cached_rows") = static_cast<double>(cached_rows),
      Rcpp::Named("stock_tile_edges") = static_cast<double>(tile_edges),
      Rcpp::Named("streamed_edges") = static_cast<double>(streamed_edges),
      Rcpp::Named("host_wire_read_seconds") = wire_s,
      Rcpp::Named("host_plan_seconds") = plan_s,
      Rcpp::Named("host_feed_window_seconds") = window_s,
      Rcpp::Named("host_upload_enqueue_seconds") = upload_s,
      Rcpp::Named("host_slice_enqueue_seconds") = slice_s,
      Rcpp::Named("reserved_host_bytes") = host_bytes,
      Rcpp::Named("reserved_device_bytes") = device_bytes);
  }
};

class PackedTail {
 public:
  using Count = FeedTiming::Count;

  PackedTail(fer_spectral_provider::Graph& graph, void* device,
      FeedTiming& timing) : graph_(graph), device_(device), timing_(timing) {}

  void fill(Count first, Count rows, Count origin, Count end) {
    invoke(timing::measure(graph_.timing(), timing::Step::slot_wait, [&] {
      return fastembedr_massive_spectral_cuda_packed_tile_begin(device_);
    }));
    const auto stop = first + rows;
    auto edge = origin;
    for (auto row = first; row < stop;) {
      const auto& frame = graph_.encoded_frame(row);
      const auto& planned = select_frame(frame);
      const auto local = static_cast<Word>(row - frame.first_row);
      const auto count = static_cast<Word>(
        std::min(stop - row, static_cast<Count>(frame.rows - local)));
      const auto begin_edge = planned.rows[local].first;
      const auto end_edge = planned.rows[local + count - 1].end;
      const auto edges = end_edge - begin_edge;
      if (edge != frame.first_edge + begin_edge || edges > end - edge)
        Rcpp::stop("Packed spectral tile disagrees with ordered offsets.");
      const auto started = FeedTiming::Clock::now();
      invoke(fastembedr_massive_spectral_cuda_packed_slice(
        device_, local, count, begin_edge, edges, edge - origin));
      timing_.slice_s += FeedTiming::seconds_since(started);
      ++timing_.slices;
      row += count;
      edge += edges;
    }
    if (edge != end)
      Rcpp::stop("Packed spectral tile did not cover all ordered edges.");
    invoke(timing::measure(graph_.timing(), timing::Step::enqueue, [&] {
      return fastembedr_massive_spectral_cuda_packed_tile_end(
        device_, first, rows, origin, end - origin);
    }));
  }

  static void invoke(int status) {
    if (status == 0) return;
    Rcpp::stop(std::string(fastembedr_cuda_embedding_last_error()));
  }

 private:
  using Frame = fer_spectral_provider::detail::Frame;
  struct Prepared {
    const Frame* frame = nullptr;
    Bytes payload;
    Plan plan;
  };

  void prepare_window(Count row) {
    const auto start = FeedTiming::Clock::now();
    std::array<fer_spectral_provider::Graph::EncodedBuffer, 8> buffers;
    used_ = 0;
    const auto limit = graph_.prefetch_enabled() ? window_.size() : 1;
    while (row < graph_.vertices() && used_ < limit) {
      auto& item = window_[used_];
      item.frame = &graph_.encoded_frame(row);
      item.plan = {};
      item.payload.reserve(fer_spectral_provider::detail::max_payload);
      buffers[used_++] = {item.frame, &item.payload};
      row += item.frame->rows;
    }
    std::array<double, 8> reads{}, plans{};
    auto plan = [&](std::size_t i, const auto& read) {
      const auto before_read = FeedTiming::Clock::now();
      read();
      reads[i] = FeedTiming::seconds_since(before_read);
      const auto before_plan = FeedTiming::Clock::now();
      auto& item = window_[i];
      const auto& frame = *item.frame;
      item.plan = parse(item.payload,
        {frame.rows, frame.edges, frame.plain, frame.crc,
         frame.first_row, frame.first_edge});
      plans[i] = FeedTiming::seconds_since(before_plan);
    };
    graph_.prepare_encoded_frames(buffers, used_, plan);
    ++timing_.windows;
    timing_.reads += used_;
    timing_.wire_s += std::accumulate(reads.begin(), reads.end(), 0.0);
    timing_.plan_s += std::accumulate(plans.begin(), plans.end(), 0.0);
    timing_.window_s += FeedTiming::seconds_since(start);
    current_ = 0;
  }

  const Plan& select_frame(const Frame& frame) {
    if (active_ == &frame) return window_[current_].plan;
    if (active_ && frame.first_row <= active_->first_row)
      Rcpp::stop("Packed spectral frame traversal must be increasing.");
    if (!active_ || ++current_ == used_) prepare_window(frame.first_row);
    const auto& item = window_[current_];
    if (item.frame != &frame)
      Rcpp::stop("Packed spectral frame window has a row gap.");
    active_ = &frame;
    const auto upload_start = FeedTiming::Clock::now();
    invoke(fastembedr_massive_spectral_cuda_packed_upload(
      device_, item.plan, item.payload));
    timing_.upload_s += FeedTiming::seconds_since(upload_start);
    if (frame.edges) {
      ++timing_.uploads;
      const auto descriptor = item.plan.descriptor_bytes();
      timing_.descriptor_bytes += descriptor;
      timing_.upload_bytes += item.plan.upload_bytes(item.payload) - descriptor;
    }
    return item.plan;
  }

  fer_spectral_provider::Graph& graph_;
  void* device_;
  FeedTiming& timing_;
  const Frame* active_ = nullptr;
  std::array<Prepared, 8> window_;
  std::size_t current_ = 0, used_ = 0;
};

inline void feed_product(fer_spectral_provider::Graph& graph, void* device,
    std::uint64_t first, std::uint64_t origin, std::uint64_t tile_edges,
    int tile_rows, FeedTiming& stats) {
  PackedTail tail(graph, device, stats);
  PackedTail::invoke(timing::measure(
    graph.timing(), timing::Step::begin,
    [&] { return fastembedr_massive_spectral_cuda_begin(device); }));
  const auto n = graph.vertices();
  while (first < n) {
    const auto [rows, end] = timing::measure(
      graph.timing(), timing::Step::row_plan, [&] {
        const auto count = graph.bounded_rows(first + 1, tile_rows, tile_edges);
        return std::make_pair(count, graph.offset(first + count));
      });
    if (end < origin || end - origin > tile_edges)
      Rcpp::stop("Packed spectral tile exceeds its stock capacity.");
    tail.fill(first, rows, origin, end);
    first += rows;
    origin = end;
    Rcpp::checkUserInterrupt();
  }
  PackedTail::invoke(timing::measure(
    graph.timing(), timing::Step::drain,
    [&] { return fastembedr_massive_spectral_cuda_end(device); }));
}

}  // namespace fer_a2_cuda

#endif

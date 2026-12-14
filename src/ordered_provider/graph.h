#ifndef FER_SPECTRAL_ORDERED_PROVIDER_H
#define FER_SPECTRAL_ORDERED_PROVIDER_H

#include "split_anchors.h"
#include "packed_tail_read.h"
#include "../parallel_executor.h"

#include <array>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <lz4.h>
#include <openssl/evp.h>
#include <zlib.h>

namespace fer_spectral_provider {
using Count = std::uint64_t;
using fer_spectral::Bytes;
using fer_spectral::Rows;
using fer_spectral::Word;
using fer_spectral::check;

// These names describe the container's externally authenticated encoding.
enum class Encoding { ordered, split, lz4 };

struct Expected {
  Encoding encoding;
  Count rows, edges, frames, bytes;
  std::string compressed_sha256;
  // Canonical ordered bytes: little-endian offsets, IDs, original FP32 words.
  std::array<std::string, 3> csr_sha256;
  std::string graph_sha256, repair_sha256;
};

struct Telemetry {
  Count authenticated_input_bytes = 0;
  Count split_frames = 0;
  Count literal_frames = 0;
  Count frames_decoded_after_open = 0;
  Count requested_compressed_payload_bytes = 0;
  Count paired_output_edges = 0;
  Count cache_hits = 0;
  Count decode_workers = 1;
  Count row_prefix_reads = 0;
  Count row_prefix_requested_bytes = 0;
  Count encoded_frame_reads = 0;
  Count encoded_frame_requested_bytes = 0;
};

namespace detail {
constexpr Count frame_charge = 64ULL << 20;
constexpr Count max_payload =
    9 + 4 * (fer_spectral::max_rows + 2 * fer_spectral::max_edges);
constexpr Count ordinary_frame_header = 16;

inline Count add(Count a, Count b) {
  check(b <= UINT64_MAX - a, "ordered provider count overflow");
  return a + b;
}

inline Count multiply(Count a, Count b) {
  check(!a || b <= UINT64_MAX / a, "ordered provider size overflow");
  return a * b;
}

inline bool sha256_shape(const std::string& word) {
  return word.size() == 64 && word.find_first_not_of("0123456789abcdef") ==
      std::string::npos;
}

inline bool same_stamp(const struct stat& a, const struct stat& b) {
#if defined(__APPLE__)
  const auto& am = a.st_mtimespec;
  const auto& bm = b.st_mtimespec;
  const auto& ac = a.st_ctimespec;
  const auto& bc = b.st_ctimespec;
#else
  const auto& am = a.st_mtim;
  const auto& bm = b.st_mtim;
  const auto& ac = a.st_ctim;
  const auto& bc = b.st_ctim;
#endif
  return S_ISREG(a.st_mode) && S_ISREG(b.st_mode) && a.st_dev == b.st_dev &&
      a.st_ino == b.st_ino && a.st_size == b.st_size &&
      am.tv_sec == bm.tv_sec && am.tv_nsec == bm.tv_nsec &&
      ac.tv_sec == bc.tv_sec && ac.tv_nsec == bc.tv_nsec;
}

class File {
 public:
  explicit File(const std::string& path, bool direct = false,
                ordered_stream_timing::Ledger* timing = nullptr)
      : path_(path), timing_(timing) {
    check(!path.empty() && path.size() < 4096 &&
        path.find('\0') == std::string::npos, "invalid ordered graph path");
    const int flags = O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK;
    fd_ = ::open(path_.c_str(), flags | (direct ? O_DIRECT : 0));
    check(fd_ >= 0, direct ? "Cannot open ordered graph for direct I/O" :
          "cannot open ordered graph");
    try {
      check(::fstat(fd_, &stamp_) == 0 && S_ISREG(stamp_.st_mode) &&
          stamp_.st_size >= 0, "ordered graph must be a regular file");
      verify();
      if (direct) {
        const auto current_flags = ::fcntl(fd_, F_GETFL);
        const auto page = ::sysconf(_SC_PAGESIZE);
        check(current_flags >= 0 && (current_flags & O_DIRECT) && page > 0 &&
            stamp_.st_blksize > 0, "Cannot admit ordered graph direct I/O");
        direct_ = std::make_unique<DirectPackedRead>(fd_, size(),
            std::max<std::size_t>(page, stamp_.st_blksize), 8U << 20, timing_);
      }
    } catch (...) {
      ::close(fd_);
      throw;
    }
  }
  ~File() { ::close(fd_); }
  File(const File&) = delete;
  File& operator=(const File&) = delete;

  Count size() const { return static_cast<Count>(stamp_.st_size); }

  DirectPackedRead* direct() const { return direct_.get(); }

  void verify() const {
    struct stat held{}, named{};
    check(::fstat(fd_, &held) == 0 && ::lstat(path_.c_str(), &named) == 0 &&
        same_stamp(stamp_, held) && same_stamp(stamp_, named),
        "ordered graph file identity changed");
  }

  void read(Count at, std::size_t count, void* output) const {
    check(at <= size() && count <= size() - at, "ordered graph read exceeds file");
    if (direct_) {
      direct_->read(at, count, output);
      return;
    }
    auto* destination = static_cast<unsigned char*>(output);
    while (count) {
      using namespace ordered_stream_timing;
      const auto got = measure(timing_, Step::read, [&] {
        return ::pread(fd_, destination, count, static_cast<off_t>(at));
      });
      if (got < 0 && errno == EINTR) continue;
      check(got > 0, "ordered graph read was incomplete");
      count -= static_cast<std::size_t>(got);
      destination += got;
      at += static_cast<Count>(got);
    }
  }

 private:
  std::string path_;
  ordered_stream_timing::Ledger* timing_;
  int fd_;
  struct stat stamp_{};
  std::unique_ptr<DirectPackedRead> direct_;
};

class Sha256 {
 public:
  Sha256() : ctx_(EVP_MD_CTX_new(), EVP_MD_CTX_free) {
    check(ctx_ && EVP_DigestInit_ex(ctx_.get(), EVP_sha256(), nullptr) == 1,
          "cannot initialize ordered graph digest");
  }
  void update(const void* bytes, std::size_t size) {
    if (!size) return;
    check(EVP_DigestUpdate(ctx_.get(), bytes, size) == 1, "ordered digest update failed");
  }
  std::string finish() {
    std::array<unsigned char, 32> digest{};
    unsigned size = 0;
    check(EVP_DigestFinal_ex(ctx_.get(), digest.data(), &size) == 1 &&
        size == digest.size(), "ordered digest finalization failed");
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
    result.reserve(2 * size);
    for (const auto byte : digest) {
      result.push_back(hex[byte >> 4]);
      result.push_back(hex[byte & 15]);
    }
    return result;
  }

 private:
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx_;
};

struct Frame {
  Count file_at, first_row, first_edge;
  Word stored, plain, crc, rows, edges;
  Word row_lengths_crc = 0;
};

template<class Projection>
std::size_t find_frame(const std::vector<Frame>& frames, Count at,
                       Projection start) {
  const auto it = std::upper_bound(frames.begin(), frames.end(), at,
      [&](Count key, const Frame& frame) { return key < start(frame); });
  check(it != frames.begin(), "ordered graph directory has a gap");
  return static_cast<std::size_t>(it - frames.begin() - 1);
}

inline Frame parse_header(const Bytes& header, Count payload_at, Count edge) {
  fer_spectral::View view{header};
  const auto row = view.take(4);
  const auto stored = view.take(4);
  const auto plain = view.take(4);
  const auto crc = view.take(4);
  check(stored && stored <= plain && plain <= max_payload,
        "invalid ordered graph frame extent");
  return {payload_at, row, edge, stored, plain, crc, 0, 0};
}

inline float float_word(Word bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(bits));
  return value;
}

inline void verify_environment(const Expected& expected) {
  const Word endian = 1;
  check(*reinterpret_cast<const unsigned char*>(&endian) == 1 &&
      sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
      "ordered graph requires little-endian IEEE float32");
  // The Ordered solver is the existing uint32/signed-row CUDA ingress.
  check(expected.rows >= 2 && expected.rows <= INT32_MAX && expected.edges &&
      expected.edges <= 9007199254740991ULL && expected.frames &&
      expected.frames <= expected.rows &&
      expected.frames >= (expected.rows + fer_spectral::max_rows - 1) /
          fer_spectral::max_rows &&
      expected.frames <= expected.bytes / (ordinary_frame_header + 9),
      "invalid ordered graph descriptor shape");
  check(expected.encoding == Encoding::ordered ||
        expected.encoding == Encoding::split || expected.encoding == Encoding::lz4,
        "unknown ordered graph descriptor codec");
  for (const auto* value : {&expected.compressed_sha256, &expected.csr_sha256[0],
      &expected.csr_sha256[1], &expected.csr_sha256[2], &expected.graph_sha256,
      &expected.repair_sha256})
    check(sha256_shape(*value), "invalid ordered graph descriptor digest");
}
}  // namespace detail

class Graph {
 public:
  // expected must be authenticated by the owner and kept independent of this file.
  Graph(const std::string& path, Expected expected, Count workspace_cap,
        std::function<void()> interrupt = {}, int requested_readers = 1,
        bool direct = false, Count tail_ceiling = 0,
        ordered_stream_timing::Ledger* timing = nullptr, bool prefetch = false)
      : expected_(std::move(expected)), file_(path, direct, timing),
        interrupt_(std::move(interrupt)), tail_ceiling_(tail_ceiling),
        timing_(timing), prefetch_enabled_(prefetch) {
    check(requested_readers >= 1 && (!tail_ceiling || direct),
        "Packed tail cache needs explicit direct I/O");
    check(!prefetch || (direct && expected_.encoding == Encoding::split &&
          requested_readers >= 2), "Prefetch needs split input and two readers.");
    detail::verify_environment(expected_);
    check(file_.size() == expected_.bytes, "ordered graph extent differs");
    const auto direct_scratch = file_.direct() ?
        detail::multiply(static_cast<Count>(requested_readers),
            file_.direct()->scratch_bytes(detail::max_payload)) : 0;
    const auto base = detail::add(detail::frame_charge, direct_scratch);
    const auto requested = detail::add(base,
        detail::multiply(expected_.frames, sizeof(detail::Frame)));
    check(requested <= workspace_cap &&
        expected_.frames <= directory_.max_size(), "ordered reader workspace exceeds cap");
    directory_.reserve(static_cast<std::size_t>(expected_.frames));
    workspace_ = detail::add(base,
        detail::multiply(directory_.capacity(), sizeof(detail::Frame)));
    check(workspace_ <= workspace_cap, "ordered directory allocation exceeds cap");
    configure_waves(workspace_cap, requested_readers);
    check(!prefetch || executor_, "Insufficient ordered prefetch workspace.");
    authenticate();
  }

  static constexpr std::size_t index_size() { return sizeof(Word); }
  Count vertices() const { return expected_.rows; }
  Count edges() const { return expected_.edges; }
  Count workspace_bytes() const { return workspace_; }
  const Expected& identity() const { return expected_; }
  const Telemetry& telemetry() const { return telemetry_; }
  ordered_stream_timing::Ledger* timing() const { return timing_; }
  bool prefetch_enabled() const { return prefetch_enabled_; }

  const detail::Frame& encoded_frame(Count row) const {
    check(expected_.encoding == Encoding::split && row < vertices(),
          "Encoded frame needs an in-range row in a split graph.");
    return directory_[row_frame(row)];
  }

  struct EncodedBuffer {
    const detail::Frame* frame = nullptr;
    Bytes* payload = nullptr;
  };

  // The caller validates each frame CRC while planning it on the same worker.
  template <class Prepare>
  void prepare_encoded_frames(const std::array<EncodedBuffer, 8>& inputs,
      std::size_t count, Prepare& prepare) {
    check(count > 0 && count <= inputs.size(),
          "Invalid ordered encoded frame window.");
    file_.verify();
    Count bytes = 0;
    for (std::size_t i = 0; i < count; ++i) {
      const auto& item = inputs[i];
      check(item.frame && item.payload &&
            item.frame == &encoded_frame(item.frame->first_row),
            "Encoded frame does not belong to this graph.");
      check(i == 0 || item.frame->first_row ==
            inputs[i - 1].frame->first_row + inputs[i - 1].frame->rows,
            "Encoded frame window must contain consecutive rows.");
      for (std::size_t previous = 0; previous < i; ++previous)
        check(inputs[previous].payload != item.payload,
              "Encoded frame window reused a destination buffer.");
      check(item.frame->stored >= 9 &&
            item.frame->stored <= item.payload->capacity(),
            "Encoded frame exceeds the caller's buffer capacity.");
      item.payload->resize(item.frame->stored);
      bytes = detail::add(bytes, item.frame->stored);
    }
    auto load = [&](std::int64_t first, std::int64_t last, int) {
      for (auto i = first; i < last; ++i) {
        const auto& item = inputs[i];
        prepare(i, [&] {
          auto& payload = *item.payload;
          file_.read(item.frame->file_at, payload.size(), payload.data());
          check(payload[8] == 0 || payload[8] == 2,
                "Unsupported encoded mode in the split graph.");
        });
      }
    };
    if (executor_) executor_->run(count, executor_->max_threads(), load);
    else load(0, count, 0);
    file_.verify();
    telemetry_.encoded_frame_reads = detail::add(
      telemetry_.encoded_frame_reads, count);
    telemetry_.encoded_frame_requested_bytes = detail::add(
      telemetry_.encoded_frame_requested_bytes, bytes);
    telemetry_.requested_compressed_payload_bytes = detail::add(
      telemetry_.requested_compressed_payload_bytes, bytes);
  }

  Count tail_ceiling() const { return tail_ceiling_; }
  const detail::DirectPackedRead* direct_io() const { return file_.direct(); }

  Count retain_tail(Count first_edge, Count budget) {
    if (!tail_ceiling_ || first_edge == edges()) return 0;
    auto* direct = file_.direct();
    check(first_edge < edges() && direct, "Invalid ordered graph tail");
    file_.verify();
    const auto first = edge_frame(first_edge);
    const auto begin = directory_[first].file_at;
    const auto ceiling = std::min(tail_ceiling_, budget);
    auto end = begin;
    for (auto i = first; i < directory_.size(); ++i) {
      const auto candidate = directory_[i].file_at + directory_[i].stored;
      if (direct->charge(begin, candidate) > ceiling) break;
      end = candidate;
    }
    check(end > begin, "Packed graph cache cannot admit its first tail frame");
    direct->retain(begin, end, ceiling);
    file_.verify();
    return direct->charged_bytes();
  }

  Count offset(Count row) {
    Count value = 0;
    read_offsets(row, 1, &value);
    return value;
  }

  void read_offsets(Count first, Count count, Count* output) {
    check(first <= vertices() + 1 && count <= vertices() + 1 - first &&
          count <= SIZE_MAX / sizeof(Count) && (!count || output),
          "invalid ordered offset span");
    file_.verify();
    while (count && first < vertices()) {
      const auto selected = row_frame(first);
      const auto& frame = directory_[selected];
      const auto local = first - frame.first_row;
      if (count == 1 && local == 0) {
        *output = frame.first_edge;
        count = 0;
        break;
      }
      const auto& offsets = row_offsets(selected);
      const auto take = std::min(count, frame.rows - local);
      for (Count item = 0; item < take; ++item)
        *output++ = frame.first_edge + offsets[local + item];
      count -= take;
      first += take;
    }
    if (count) *output = edges();
    file_.verify();
  }

  Count bounded_rows(Count first, Count limit_rows, Count limit_edges) {
    check(first && first <= vertices() && limit_rows, "invalid ordered row budget");
    file_.verify();
    Count row = first - 1, selected = 0, used = 0;
    const auto stop = row + std::min(limit_rows, vertices() - row);
    while (row < stop) {
      const auto selected_frame = row_frame(row);
      const auto& frame = directory_[selected_frame];
      const auto local = row - frame.first_row;
      const auto end = std::min<Count>(frame.rows, local + stop - row);
      if (local == 0 && end == frame.rows && frame.edges <= limit_edges - used) {
        used += frame.edges;
        selected += frame.rows;
        row += frame.rows;
        continue;
      }
      const auto& offsets = row_offsets(selected_frame);
      for (auto pos = local; pos < end; ++pos) {
        const auto degree = offsets[pos + 1] - offsets[pos];
        if (degree > limit_edges - used) {
          file_.verify();
          check(selected != 0, "CSR graph row exceeds edge budget.");
          return selected;
        }
        used += degree;
        ++selected;
        ++row;
      }
    }
    file_.verify();
    return selected;
  }

  template<class Consume>
  Count visit(Count first, Count count, Consume&& consume, bool interrupt = true) {
    check(first && first <= vertices() && count && count <= vertices() - first + 1,
          "invalid ordered row visit");
    file_.verify();
    Count row = first - 1, ordinal = 0, maximum = 0;
    const auto stop = row + count;
    while (row < stop) {
      const auto& frame = load(row_frame(row));
      const auto local = row - frame.first_row;
      const auto limit = std::min<Count>(frame.rows, local + stop - row);
      for (auto pos = local; pos < limit; ++pos, ++row) {
        const auto degree = block_->lengths[pos];
        maximum = std::max<Count>(maximum, degree);
        const auto begin = local_offsets_[pos];
        const auto end = local_offsets_[pos + 1];
        for (auto slot = begin; slot < end; ++slot)
          consume(row + 1, block_->ids[slot],
                  static_cast<double>(detail::float_word(block_->weights[slot])),
                  ordinal++);
      }
      if (interrupt && interrupt_) interrupt_();
    }
    file_.verify();
    return maximum;
  }

  void read_edges(Count first, Count count, Word* ids, float* weights) {
    check(first <= edges() && count <= edges() - first &&
          count <= SIZE_MAX / sizeof(Word) && (!count || (ids && weights)),
          "invalid ordered paired edge span");
    file_.verify();
    while (count) {
      const auto& frame = load(edge_frame(first));
      const auto local = first - frame.first_edge;
      check(local < frame.edges, "ordered graph edge directory has a gap");
      const auto take = std::min(count, frame.edges - local);
      const auto bytes = static_cast<std::size_t>(take) * sizeof(Word);
      std::memcpy(ids, block_->ids.data() + local, bytes);
      std::memcpy(weights, block_->weights.data() + local, bytes);
      ids += take;
      weights += take;
      first += take;
      count -= take;
      telemetry_.paired_output_edges = detail::add(telemetry_.paired_output_edges, take);
    }
    file_.verify();
  }

 private:
  Rows read_frame(const detail::Frame& frame) const {
    Bytes payload(frame.stored);
    file_.read(frame.file_at, payload.size(), payload.data());
    return decode_payload(frame, std::move(payload));
  }

  Rows decode_payload(const detail::Frame& frame, Bytes payload) const {
    using namespace ordered_stream_timing;
    const Scope measured(timing_, Step::decode);
    check(crc32_z(0, payload.data(), payload.size()) == frame.crc,
          "ordered frame CRC differs");
    if (expected_.encoding == Encoding::lz4 && frame.plain != frame.stored) {
      Bytes literal(frame.plain);
      const auto actual = LZ4_decompress_safe(
          reinterpret_cast<const char*>(payload.data()),
          reinterpret_cast<char*>(literal.data()),
          static_cast<int>(payload.size()), static_cast<int>(literal.size()));
      check(actual >= 0 && static_cast<Word>(actual) == frame.plain,
            "ordered frame LZ4 extent differs");
      payload.swap(literal);
    }
    check(payload.size() >= 9, "truncated ordered frame controls");
    const auto mode = payload[8];
    check(mode == 0 || (mode == 1 && expected_.encoding == Encoding::ordered) ||
        (mode == 2 && expected_.encoding == Encoding::split),
        "ordered frame codec differs from its descriptor");
    auto decoded = mode == 2 ? fer_spectral::split_decode(payload) :
                              fer_spectral::decode(payload);
    check(frame.plain == 9 + 4 * (decoded.lengths.size() + 2 * decoded.ids.size()),
          "ordered frame decoded extent differs");
    return decoded;
  }

  struct PendingFrame {
    detail::Frame frame;
    Bytes payload;
    Rows decoded;
  };

  void read_auth_batch(std::vector<PendingFrame>& pending,
                       detail::Sha256& compressed, Count& position) {
    pending.clear();
    Bytes header(detail::ordinary_frame_header);
    const auto limit = executor_ ? wave_frames_ : 1;
    while (position < expected_.bytes && pending.size() < limit) {
      check(pending.size() < expected_.frames - directory_.size(),
            "extra ordered frame data");
      file_.read(position, header.size(), header.data());
      const auto at = detail::add(position, header.size());
      auto frame = detail::parse_header(header, at, 0);
      Bytes payload(frame.stored);
      file_.read(at, payload.size(), payload.data());
      if (expected_.encoding == Encoding::split && payload.size() >= 9) {
        telemetry_.split_frames += payload[8] == 2;
        telemetry_.literal_frames += payload[8] == 0;
      }
      compressed.update(header.data(), header.size());
      compressed.update(payload.data(), payload.size());
      pending.push_back({frame, std::move(payload), {}});
      position = detail::add(at, frame.stored);
    }
    auto decode = [&](std::int64_t begin, std::int64_t end, int) {
      for (auto slot = begin; slot < end; ++slot) {
        auto& item = pending[slot];
        item.decoded = decode_payload(item.frame, std::move(item.payload));
      }
    };
    if (executor_) executor_->run(pending.size(), executor_->max_threads(), decode);
    else decode(0, pending.size(), 0);
  }

  void authenticate() {
    detail::Sha256 compressed, offsets, indices, weights;
    std::vector<Count> offsets_slab;
    std::vector<PendingFrame> pending;
    Count row = 0, edge = 0, position = 0;
    offsets.update(&edge, sizeof(edge));
    while (position < expected_.bytes) {
      read_auth_batch(pending, compressed, position);
      for (const auto& item : pending) {
        auto frame = item.frame;
        const auto& decoded = item.decoded;
        check(frame.first_row == row, "ordered frame row origin differs");
        frame.first_edge = edge;
        frame.rows = static_cast<Word>(decoded.lengths.size());
        frame.edges = static_cast<Word>(decoded.ids.size());
        check(frame.rows <= vertices() - row && frame.edges <= edges() - edge,
              "ordered frame exceeds graph shape");
        frame.row_lengths_crc = static_cast<Word>(crc32_z(
            0, reinterpret_cast<const Bytef*>(decoded.lengths.data()),
            decoded.lengths.size() * sizeof(Word)));
        // Native noncontracted CSR accepts strictly increasing distinct targets,
        // no self edges, and finite weights in [0, 1], including signed zero.
        make_local_offsets(decoded);
        offsets_slab.resize(frame.rows);
        for (Word local = 0; local < frame.rows; ++local) {
          const auto begin = local_offsets_[local];
          const auto end = local_offsets_[local + 1];
          Word previous = 0;
          for (auto slot = begin; slot < end; ++slot) {
            const auto target = decoded.ids[slot];
            const auto weight = detail::float_word(decoded.weights[slot]);
            check(target > previous && target <= vertices() &&
                target != row + local + 1 && std::isfinite(weight) &&
                weight >= 0 && weight <= 1, "invalid ordered CSR edge");
            previous = target;
          }
          offsets_slab[local] = edge + end;
        }
        offsets.update(offsets_slab.data(), offsets_slab.size() * sizeof(Count));
        indices.update(decoded.ids.data(), decoded.ids.size() * sizeof(Word));
        weights.update(decoded.weights.data(), decoded.weights.size() * sizeof(Word));
        directory_.push_back(frame);
        row += frame.rows;
        edge += frame.edges;
        if (interrupt_) interrupt_();
      }
    }
    check(row == vertices() && edge == edges() &&
          directory_.size() == expected_.frames, "incomplete ordered graph extent");
    file_.verify();
    check(compressed.finish() == expected_.compressed_sha256 &&
          offsets.finish() == expected_.csr_sha256[0] &&
          indices.finish() == expected_.csr_sha256[1] &&
          weights.finish() == expected_.csr_sha256[2],
          "ordered graph payload or provenance digest differs");
    telemetry_.authenticated_input_bytes = position;
  }

  static void make_offsets(const fer_spectral::Words& lengths,
                           std::vector<Word>& offsets) {
    offsets.resize(lengths.size() + 1);
    offsets[0] = 0;
    for (std::size_t i = 0; i < lengths.size(); ++i)
      offsets[i + 1] = offsets[i] + lengths[i];
  }

  void make_local_offsets(const Rows& rows) {
    make_offsets(rows.lengths, local_offsets_);
  }

  const std::vector<Word>& row_offsets(std::size_t selected) {
    if (selected == cache_) return local_offsets_;
    if (expected_.encoding == Encoding::lz4) {
      load(selected);
      return local_offsets_;
    }
    if (selected == row_cache_) return row_offsets_;
    using namespace ordered_stream_timing;
    const Scope measured(timing_, Step::row_prefix);
    const auto& frame = directory_[selected];
    const auto blocks = (frame.rows + fer_spectral::group_size - 1) /
        fer_spectral::group_size;
    const auto extent = std::min<Count>(frame.stored, 9 + 4 * frame.rows + blocks);
    Bytes prefix(extent);
    file_.read(frame.file_at, prefix.size(), prefix.data());
    fer_spectral::View view{prefix};
    check(view.take(4) == frame.rows && view.take(4) == frame.edges,
          "ordered row-prefix shape differs from authenticated frame");
    const auto mode = view.take(1);
    check(mode == 0 || (mode == 1 && expected_.encoding == Encoding::ordered) ||
          (mode == 2 && expected_.encoding == Encoding::split),
          "ordered row-prefix codec differs from its descriptor");
    fer_spectral::Words lengths;
    if (mode == 0) {
      lengths.resize(frame.rows);
      for (auto& length : lengths) length = view.take(4);
    } else {
      lengths = fer_spectral::unpack(view, frame.rows);
    }
    check(crc32_z(0, reinterpret_cast<const Bytef*>(lengths.data()),
                 lengths.size() * sizeof(Word)) == frame.row_lengths_crc,
          "ordered row-prefix CRC differs from authenticated frame");
    make_offsets(lengths, row_offsets_);
    check(row_offsets_.back() == frame.edges,
          "ordered row-prefix arc count differs");
    row_cache_ = selected;
    ++telemetry_.row_prefix_reads;
    telemetry_.row_prefix_requested_bytes = detail::add(
        telemetry_.row_prefix_requested_bytes, extent);
    telemetry_.requested_compressed_payload_bytes = detail::add(
        telemetry_.requested_compressed_payload_bytes, extent);
    return row_offsets_;
  }

  struct Wave {
    std::size_t first = SIZE_MAX;
    std::vector<Rows> rows;
  };

  static bool covers(const Wave& wave, std::size_t frame) {
    return frame >= wave.first && frame - wave.first < wave.rows.size();
  }

  void configure_waves(Count limit, int requested_readers) {
    check(requested_readers >= 1, "ordered decode needs at least one worker");
    constexpr auto charge = detail::frame_charge + 4 *
        (detail::max_payload + sizeof(Rows));
    const auto workers = std::min({static_cast<Count>(requested_readers),
        expected_.frames, (limit - workspace_) / charge});
    if (workers < 2) return;
    check(workers <= INT_MAX && workers <= SIZE_MAX / 2,
          "ordered decode worker count exceeds range");
    executor_ = std::make_unique<ParallelExecutor>(static_cast<int>(workers));
    wave_frames_ = static_cast<std::size_t>(2 * workers);
    for (auto& wave : waves_) wave.rows.reserve(wave_frames_);
    telemetry_.decode_workers = workers;
    workspace_ = detail::add(workspace_, detail::multiply(workers, charge));
  }

  void record_decode(const detail::Frame& frame) {
    ++telemetry_.frames_decoded_after_open;
    telemetry_.requested_compressed_payload_bytes = detail::add(
        telemetry_.requested_compressed_payload_bytes, frame.stored);
  }

  void decode_wave(std::size_t slot, std::size_t first, std::size_t length) {
    auto& rows = waves_[slot].rows;
    rows.clear();
    rows.resize(length);
    auto decode = [&](std::int64_t begin, std::int64_t end, int) {
      for (auto slot = begin; slot != end; ++slot) {
        const auto& frame = directory_[first + slot];
        auto decoded = read_frame(frame);
        check(decoded.lengths.size() == frame.rows &&
              decoded.ids.size() == frame.edges,
              "ordered frame changed after verification");
        rows[slot] = std::move(decoded);
      }
    };
    using namespace ordered_stream_timing;
    measure(timing_, Step::wave,
      [&] { executor_->run(length, executor_->max_threads(), decode); });
  }

  const Rows& wave_frame(std::size_t first) {
    for (std::size_t same = 0; same < waves_.size(); ++same) {
      const auto& wave = waves_[same];
      if (covers(wave, first)) {
        recent_ = same;
        ++telemetry_.cache_hits;
        return wave.rows[first - wave.first];
      }
    }
    const auto& prior = waves_[recent_];
    recent_ = 1 - recent_;
    auto& current = waves_[recent_];
    const auto stop = prior.first > first ? std::min(prior.first,
        directory_.size()) : directory_.size();
    current.first = SIZE_MAX;
    decode_wave(recent_, first, std::min(wave_frames_, stop - first));
    current.first = first;
    for (std::size_t slot = 0; slot < current.rows.size(); ++slot)
      record_decode(directory_[first + slot]);
    return current.rows.front();
  }

  const detail::Frame& load(std::size_t selected) {
    const auto& frame = directory_[selected];
    if (selected != cache_) {
      cache_ = SIZE_MAX;
      if (executor_) {
        block_ = &wave_frame(selected);
      } else {
        single_block_ = read_frame(frame);
        block_ = &single_block_;
        check(block_->lengths.size() == frame.rows && block_->ids.size() == frame.edges,
              "ordered frame changed after verification");
        record_decode(frame);
      }
      make_local_offsets(*block_);
      cache_ = selected;
    } else {
      ++telemetry_.cache_hits;
    }
    return frame;
  }

  std::size_t row_frame(Count row) const {
    return detail::find_frame(directory_, row,
        [](const detail::Frame& frame) { return frame.first_row; });
  }
  std::size_t edge_frame(Count edge) const {
    return detail::find_frame(directory_, edge,
        [](const detail::Frame& frame) { return frame.first_edge; });
  }

  Expected expected_;
  detail::File file_;
  std::function<void()> interrupt_;
  Count tail_ceiling_ = 0;
  ordered_stream_timing::Ledger* timing_;
  bool prefetch_enabled_ = false;
  std::vector<detail::Frame> directory_;
  Count workspace_ = 0;
  Rows single_block_;
  const Rows* block_ = nullptr;
  std::vector<Word> local_offsets_;
  std::size_t cache_ = SIZE_MAX;
  std::vector<Word> row_offsets_;
  std::size_t row_cache_ = SIZE_MAX;
  Telemetry telemetry_;
  std::unique_ptr<ParallelExecutor> executor_;
  std::array<Wave, 2> waves_;
  std::size_t wave_frames_ = 0;
  std::size_t recent_ = 0;
};
}  // namespace fer_spectral_provider
#endif

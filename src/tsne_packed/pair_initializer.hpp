#ifndef FASTEMBEDR_PAIR_INITIALIZER_H
#define FASTEMBEDR_PAIR_INITIALIZER_H

#include "pair_tiles.hpp"

namespace pairtiles {
constexpr U initializer_tile = 8192;

class InitializerInput {
 public:
  InitializerInput(const std::string& path, U rows)
      : file_(path), extent_(mul(rows, 8)) {
    if (!rows || U(file_.info().st_size) != extent_)
      throw std::runtime_error("pair initialization is not a complete 2D f32 file");
#if defined(__linux__)
    const auto page = sysconf(_SC_PAGESIZE);
    if (page > 0) page_ = static_cast<U>(page);
#endif
  }

  ~InitializerInput() { retire(); }

  void read(void* buffer, U count) {
    if (count > extent_ - consumed_)
      throw std::runtime_error("read outside pair initialization extent");
    file_.read(buffer, count);
    consumed_ += count;
    if (consumed_ - retired_ >= release_window || consumed_ == extent_)
      retire();
  }

  U advised_bytes() const { return advised_; }

 private:
  void retire() noexcept {
#if defined(__linux__)
    if (!page_) return;
    const auto end = consumed_ - consumed_ % page_;
    if (end == retired_) return;
    const auto count = end - retired_;
    // Suggest reclaiming only the complete pages already read on this handle.
    if (posix_fadvise(file_.fd(), static_cast<off_t>(retired_),
          static_cast<off_t>(count), POSIX_FADV_DONTNEED) == 0)
      advised_ += count;
    retired_ = end;
#endif
  }

  static constexpr U release_window = 8u * 1024u * 1024u;
  File file_;
  const U extent_;
  U consumed_ = 0, retired_ = 0, advised_ = 0, page_ = 0;
};

struct Initialization {
  Digest digest;
  std::array<float, 2> means;
  U advised_bytes = 0;
};

inline Initialization inspect_init(const std::string& path, U n) {
  InitializerInput input(path, n);
  Sha hash;
  std::vector<float> y(2 * initializer_tile);
  double sums[2]{};
  for (U first = 0; first < n;) {
    const auto take = std::min(initializer_tile, n - first);
    input.read(y.data(), 8 * take);
    hash.write(y.data(), 8 * take);
    if (!std::all_of(y.begin(), y.begin() + 2 * take,
          [](float value) { return std::isfinite(value); }))
      throw std::runtime_error("pair initialization is non-finite");
    for (U row = 0; row < take; ++row) {
      sums[0] += y[2 * row];
      sums[1] += y[2 * row + 1];
    }
    first += take;
  }
  return {hash.finish(), {float(sums[0] / n), float(sums[1] / n)},
    input.advised_bytes()};
}

template <typename Engine>
void load_initial(Engine& engine, const std::string& path, U n,
                  const Initialization& checked) {
  InitializerInput input(path, n);
  Sha hash;
  std::vector<float> buf(2 * initializer_tile);
  for (U first = 0; first < n;) {
    const auto take = std::min(initializer_tile, n - first);
    input.read(buf.data(), 8 * take);
    hash.write(buf.data(), 8 * take);
    for (U i = 0; i < 2 * take; ++i) buf[i] -= checked.means[i % 2];
    engine.upload(0, first, take, buf.data());
    first += take;
  }
  if (hash.finish() != checked.digest)
    throw std::runtime_error("pair initialization changed before fitting");
}

}  // namespace pairtiles

#endif

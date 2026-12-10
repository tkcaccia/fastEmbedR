#ifndef FASTEMBEDR_PAIR_TILES_HPP
#define FASTEMBEDR_PAIR_TILES_HPP

#include "pair_id_bits.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <openssl/evp.h>

namespace pairtiles {
using U = std::uint64_t;
using Byte = unsigned char;
using Digest = std::array<Byte, 32>;

inline U add(U a, U b) {
  if (a > UINT64_MAX - b) throw std::overflow_error("pair tile byte sum");
  return a + b;
}
inline U mul(U a, U b) {
  if (b && a > UINT64_MAX / b) throw std::overflow_error("pair tile product");
  return a * b;
}
inline std::size_t size(U x) {
  if (x > SIZE_MAX) throw std::overflow_error("pair tile allocation size");
  return static_cast<std::size_t>(x);
}
inline U ceil_div(U n, U tile) { return n / tile + (n % tile != 0); }
inline U input_width(U n) { return n > UINT32_MAX ? 8 : 4; }
inline U local_width(U rows) { return rows > U(UINT32_MAX) + 1 ? 8 : 4; }

constexpr std::array<char, 8> magic{'F', 'E', 'R', 'P', 'A', 'I', 'R', '1'};
constexpr std::array<char, 8> packed_magic{'F', 'E', 'R', 'P', 'A', 'I', 'R', '2'};
constexpr U target_padding = 8;
struct Header {
  std::array<char, 8> signature;
  U n, tile, k, source_width, edges, directory, cells;
  Digest source_sha, payload_sha;
};
struct Cell {
  U source, target, offset, edges, active, degree_bytes, width, bitmap;
};
static_assert(sizeof(Header) == 128 && sizeof(Cell) == 64);

inline std::string hex(const Digest& bytes) {
  constexpr char digits[] = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (Byte c : bytes) {
    out.push_back(digits[c >> 4]);
    out.push_back(digits[c & 15]);
  }
  return out;
}

class Sha {
 public:
  Sha() : state_(EVP_MD_CTX_new(), &EVP_MD_CTX_free) {
    if (!state_ || EVP_DigestInit_ex(state_.get(), EVP_sha256(), nullptr) != 1)
      throw std::runtime_error("cannot initialize SHA256");
  }
  void write(const void* bytes, U length) {
    if (length && EVP_DigestUpdate(state_.get(), bytes, size(length)) != 1)
      throw std::runtime_error("cannot update SHA256");
  }
  Digest finish() {
    Digest out{};
    unsigned int written = 0;
    if (EVP_DigestFinal_ex(state_.get(), out.data(), &written) != 1 ||
        written != out.size()) throw std::runtime_error("cannot finish SHA256");
    return out;
  }
 private:
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> state_;
};

class File {
 public:
  explicit File(const std::string& path) : File(std::fopen(path.c_str(), "rb")) {}
  explicit File(FILE* file) : file_(file, &std::fclose) {
    if (!file) throw std::runtime_error("cannot open pair tile file");
  }
  int fd() const { return fileno(file_.get()); }
  void seek(U offset) {
    if (offset > U(std::numeric_limits<off_t>::max()) ||
        fseeko(file_.get(), static_cast<off_t>(offset), SEEK_SET))
      throw std::runtime_error("cannot seek pair tile file");
  }
  void read(void* out, U n) {
    if (n && std::fread(out, 1, size(n), file_.get()) != size(n))
      throw std::runtime_error("incomplete pair tile read");
  }
  void write(const void* bytes, U n) {
    if (n && std::fwrite(bytes, 1, size(n), file_.get()) != size(n))
      throw std::runtime_error("incomplete pair tile write");
  }
  struct stat info() const {
    struct stat result{};
    if (fstat(fd(), &result) || !S_ISREG(result.st_mode))
      throw std::runtime_error("expected a regular pair tile file");
    return result;
  }
  void sync() {
    if (std::fflush(file_.get()) || fsync(fd()))
      throw std::runtime_error("cannot synchronize pair tile file");
  }
 private:
  std::unique_ptr<FILE, decltype(&std::fclose)> file_;
};

inline FILE* open_part(const std::string& path) {
  int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (fd < 0) throw std::runtime_error("cannot reserve pair tile output");
  FILE* file = fdopen(fd, "wb");
  if (!file) {
    close(fd);
    unlink(path.c_str());
    throw std::runtime_error("cannot initialize pair tile output");
  }
  return file;
}

class Output {
 public:
  explicit Output(const std::string& path) :
    path_(path), temporary_(path + ".part"), file(open_part(temporary_)) {}
  ~Output() { unlink(temporary_.c_str()); }
  void publish() {
    file.sync();
    if (link(temporary_.c_str(), path_.c_str()) != 0)
      throw std::runtime_error("cannot publish pair tile output without overwrite");
  }
 private:
  std::string path_, temporary_;
 public:
  File file;
};

struct Geometry {
  U n, k, tile, tiles, width, out_width, budget;
  bool packed;

  Geometry(U rows, U degree, U tile_rows, U width_bytes, U ram,
           bool packed_ids = false) :
    n(rows), k(degree), tile(tile_rows), tiles(tile ? ceil_div(n, tile) : 0),
    width(width_bytes), out_width(local_width(tile)), budget(ram),
    packed(packed_ids) {
    const std::uint32_t endian = 1;
    if (*reinterpret_cast<const Byte*>(&endian) != 1 || n < 2 || !tile ||
        tile > n || !k || k >= n || k > 255 ||
        (width != 4 && width != 8) || width < input_width(n))
      throw std::invalid_argument("invalid pair tile geometry or host byte order");
    const auto max_file = add(upper_bytes(), sizeof(Header));
    if (max_file > U(std::numeric_limits<off_t>::max()))
      throw std::overflow_error("pair tile layout exceeds file offsets");
  }

  U first(U i) const { return mul(i, tile); }
  U rows(U i) const { return std::min(tile, n - first(i)); }
  U degree_arena() const { return mul(tile, tiles); }
  U source_arena() const { return mul(mul(tile, k), width); }
  U target_arena() const { return mul(mul(tile, k), out_width); }
  U entries_arena() const { return mul(mul(tiles, tiles), sizeof(Cell)); }
  U builder_bytes() const {
    U bytes = add(add(source_arena(), target_arena()), degree_arena());
    bytes = add(bytes, entries_arena());
    bytes = add(bytes, mul(2 * sizeof(U), tiles));
    return add(bytes, add(tile, ceil_div(tile, 8)));
  }
  unsigned local_bits(U d) const {
    if (packed) return id_bit_width(rows(d) - 1);
    return static_cast<unsigned>(8 * local_width(rows(d)));
  }
  U target_bytes(U edges, U d) const {
    return ceil_div(mul(edges, local_bits(d)), 8);
  }
  U upper_bytes() const {
    const auto edges = mul(n, k);
    const auto max_cells = entries_arena() / sizeof(Cell);
    const auto targets = add(target_bytes(edges, 0), packed ? max_cells : 0);
    const auto dense_degrees = mul(n, tiles);
    const auto degree_bytes = packed ?
      std::min(dense_degrees, add(ceil_div(add(dense_degrees, edges), 8), max_cells)) :
      dense_degrees;
    return add(add(targets, degree_bytes), entries_arena());
  }
};

inline U load_id(const Byte* data, U index, U width) {
  U value = 0;
  std::memcpy(&value, data + index * width, size(width));
  return value;
}

// Compact forward in the same array. Every emitted byte precedes the next
// unread raw ID because the output bit width never exceeds the raw width.
inline void pack_ids(Byte* data, U count, U width, unsigned bits) {
  const U mask = bits ? UINT64_MAX >> (64 - bits) : 0;
  U word = 0, offset = 0;
  unsigned used = 0;
  for (U i = 0; i < count; ++i) {
    const auto value = load_id(data, i, width);
    if (value > mask) throw std::runtime_error("pair target exceeds its packed bit width");
    word |= value << used;
    used += bits;
    if (used >= 64) {
      std::memcpy(data + offset, &word, sizeof(word));
      offset += sizeof(word);
      used -= 64;
      word = used ? value >> (bits - used) : 0;
    }
  }
  const auto remaining = ceil_div(used, 8);
  if (remaining) std::memcpy(data + offset, &word, size(remaining));
}

struct TailSpan {
  const Byte* data;
  U bytes, offset;
  unsigned bits, shift;
  bool packed;

  U at(U edge, U width) const {
    if (!packed) return load_id(data, edge, width);
    if (!bits) return 0;
    const auto bit = shift + edge * bits;
    const auto byte = bit / 8;
    const auto start = static_cast<unsigned>(bit % 8);
    if (start + bits > 64 || bytes - byte < sizeof(U))
      return read_id_bytes(data, bit, bits);
    U word = 0;
    std::memcpy(&word, data + byte, sizeof(word));
    return (word >> start) & (UINT64_MAX >> (64 - bits));
  }
};

template <typename Id>
void encode_tile(const Geometry& g, U s, const Id* input, Byte* degrees,
    Byte* ordered, std::vector<U>& counts, std::vector<U>& cursors) {
  const U rows = g.rows(s);
  const U first = g.first(s);
  std::fill(counts.begin(), counts.end(), 0);
  std::memset(degrees, 0, size(rows * g.tiles));
  U table_size = 1;
  while (table_size < 2 * g.k) table_size *= 2;
  std::array<U, 512> seen;
  for (U row = 0; row < rows; ++row) {
    std::fill_n(seen.begin(), table_size, 0);
    for (U edge = 0; edge < g.k; ++edge) {
      const U id = input[row * g.k + edge];
      if (!id || id > g.n || id == first + row + 1)
        throw std::runtime_error("pair tile source has out-of-range or self ID");
      U slot = ((id ^ (id >> 32)) * 2654435761u) & (table_size - 1);
      while (seen[slot] && seen[slot] != id) slot = (slot + 1) & (table_size - 1);
      if (seen[slot] == id) throw std::runtime_error("duplicate neighbor ID");
      seen[slot] = id;
      const U d = (id - 1) / g.tile;
      ++degrees[d * rows + row];
      ++counts[d];
    }
  }
  U bytes = 0;
  for (U d = 0; d < g.tiles; ++d) {
    cursors[d] = bytes;
    bytes = add(bytes, mul(counts[d], local_width(g.rows(d))));
  }
  for (U edge = 0; edge < rows * g.k; ++edge) {
    const U index = U(input[edge]) - 1;
    const auto d = index / g.tile;
    const auto local = index - g.first(d);
    const auto width = local_width(g.rows(d));
    std::memcpy(ordered + cursors[d], &local, size(width));
    cursors[d] += width;
  }
}

inline U pack_degrees(const Byte* degrees, U rows, Byte* packed) {
  const auto map_bytes = ceil_div(rows, 8);
  std::memset(packed, 0, size(map_bytes));
  U used = map_bytes;
  for (U row = 0; row < rows; ++row) {
    const Byte degree = degrees[row];
    if (!degree) continue;
    packed[row / 8] |= 1u << (row % 8);
    packed[used++] = degree;
  }
  return used;
}

inline void pack_unary_degrees(const Byte* degrees, U rows, Byte* packed,
                               U bytes) {
  std::memset(packed, 0, size(bytes));
  U bit = 0;
  for (U row = 0; row < rows; ++row) {
    bit += degrees[row];
    packed[bit / 8] |= Byte(1u << (bit % 8));
    ++bit;
  }
}

class DegreeCursor {
 public:
  DegreeCursor(const Cell& cell, const Byte* bytes, U rows, U rank) :
    cell_(cell), bytes_(bytes), rank_(rank),
    limit_(cell.bitmap == 2 ? add(rows, cell.edges) : cell.degree_bytes),
    offset_(cell.bitmap == 1 ? ceil_div(rows, 8) : 0) {}

  U next(U row) {
    U degree = 0;
    if (cell_.bitmap == 2) {
      for (;;) {
        if (offset_ >= limit_) throw std::runtime_error("short unary pair degrees");
        const auto shift = static_cast<unsigned>(offset_ % 8);
        const unsigned marks = bytes_[offset_ / 8] >> shift;
        if (marks) {
          const unsigned zeros = __builtin_ctz(marks);
          degree += zeros;
          offset_ += zeros + 1;
          break;
        }
        degree += 8 - shift;
        offset_ += 8 - shift;
        if (degree > rank_) throw std::runtime_error("invalid unary pair degree");
      }
    } else if (!cell_.bitmap || bytes_[row / 8] & (1u << (row % 8))) {
      if (offset_ >= limit_) throw std::runtime_error("short pair degrees");
      degree = bytes_[offset_++];
      if (cell_.bitmap && !degree)
        throw std::runtime_error("invalid sparse pair degree");
    }
    if (degree > rank_) throw std::runtime_error("pair degree exceeds rank");
    active_ += degree != 0;
    return degree;
  }

  void finish() const {
    if (offset_ != limit_ || active_ != cell_.active)
      throw std::runtime_error("pair degree totals disagree with cell");
    if (cell_.bitmap == 2 && offset_ % 8 &&
        bytes_[offset_ / 8] >> (offset_ % 8))
      throw std::runtime_error("nonzero unary pair degree padding");
  }

 private:
  const Cell& cell_;
  const Byte* bytes_;
  U rank_, limit_, offset_, active_ = 0;
};

struct KeepInputIds {
  template <typename Id>
  void operator()(Id*, U, U) const {}
};

template <typename Id, typename Edit = KeepInputIds>
Header build_typed(File& input, const std::string& output,
    const Geometry& g, const Edit& edit = Edit{}) {
  const auto initial = input.info();
  if (initial.st_size < 0 || U(initial.st_size) != mul(mul(g.n, g.k), g.width))
    throw std::runtime_error("compact KNN byte count does not match geometry");
  if (g.builder_bytes() > g.budget)
    throw std::runtime_error("pair tile construction exceeds the RAM budget");

  std::vector<Id> raw(size(g.source_arena() / sizeof(Id)));
  std::vector<Byte> degrees(size(g.degree_arena()));
  std::vector<Byte> ordered(size(g.target_arena()));
  std::vector<Byte> sparse(size(add(g.tile, ceil_div(g.tile, 8))));
  std::vector<U> counts(size(g.tiles)), cursors(size(g.tiles));
  std::vector<Cell> directory;
  directory.reserve(size(g.entries_arena() / sizeof(Cell)));
  Output result(output);
  Header header{g.packed ? packed_magic : magic, g.n, g.tile, g.k, g.width,
    mul(g.n, g.k), 0, 0, {}, {}};
  result.file.write(&header, sizeof(header));
  Sha input_sha, output_sha;
  U offset = sizeof(Header);
  const auto write = [&](const void* bytes, U n) {
    result.file.write(bytes, n);
    output_sha.write(bytes, n);
    offset = add(offset, n);
  };
  for (U s = 0; s < g.tiles; ++s) {
    const auto rows = g.rows(s);
    const auto raw_bytes = mul(mul(rows, g.k), g.width);
    input.read(raw.data(), raw_bytes);
    edit(raw.data(), g.first(s), rows);
    input_sha.write(raw.data(), raw_bytes);
    encode_tile(g, s, raw.data(), degrees.data(), ordered.data(), counts, cursors);
    U targets = 0;
    for (U d = 0; d < g.tiles; ++d) {
      if (!counts[d]) continue;
      const auto* degree = degrees.data() + d * rows;
      const auto packed = pack_degrees(degree, rows, sparse.data());
      const auto width = local_width(g.rows(d));
      const auto active = packed - ceil_div(rows, 8);
      const auto target_bytes = mul(counts[d], width);
      auto degree_bytes = std::min(packed, rows);
      U encoding = packed < rows ? 1 : 0;
      if (g.packed) {
        const auto unary = ceil_div(add(rows, counts[d]), 8);
        if (unary < degree_bytes) {
          pack_unary_degrees(degree, rows, sparse.data(), unary);
          degree_bytes = unary;
          encoding = 2;
        }
      }
      directory.push_back({s, d, offset, counts[d], active,
        degree_bytes, width, encoding});
      write(encoding ? sparse.data() : degree, degree_bytes);
      auto* payload = ordered.data() + targets;
      if (g.local_bits(d) < 8 * width)
        pack_ids(payload, counts[d], width, g.local_bits(d));
      write(payload, g.target_bytes(counts[d], d));
      targets = add(targets, target_bytes);
      if (targets != cursors[d])
        throw std::runtime_error("pair tile target cursor disagrees with counts");
    }
  }
  const auto terminal = input.info();
#if defined(__APPLE__)
  const auto a = initial.st_mtimespec, b = terminal.st_mtimespec;
#else
  const auto a = initial.st_mtim, b = terminal.st_mtim;
#endif
  if (terminal.st_size != initial.st_size || a.tv_sec != b.tv_sec ||
      a.tv_nsec != b.tv_nsec) throw std::runtime_error("compact KNN changed");
  header.directory = offset;
  header.cells = directory.size();
  write(directory.data(), mul(header.cells, sizeof(Cell)));
  header.source_sha = input_sha.finish();
  header.payload_sha = output_sha.finish();
  result.file.seek(0);
  result.file.write(&header, sizeof(header));
  result.publish();
  return header;
}

template <typename Edit = KeepInputIds>
Header build(const std::string& path, const std::string& output,
    const Geometry& geometry, const Edit& edit = Edit{}) {
  if (std::filesystem::exists(output))
    throw std::runtime_error("pair tile output already exists");
  File source(path);
  if (geometry.width == 4) return build_typed<std::uint32_t>(
    source, output, geometry, edit);
  return build_typed<U>(source, output, geometry, edit);
}

class Reader {
 public:
  explicit Reader(const std::string& path, U budget, U chunk_rows = 0,
                  bool expanded = true, bool directory_only = false) :
      file_(path), header_(read_header()),
      geometry_(header_.n, header_.k, header_.tile, header_.source_width,
                budget, header_.signature == packed_magic),
      chunk_rows_(std::min(chunk_rows, geometry_.tile)) {
    const auto& g = geometry_;
    const auto& h = header_;
    const auto file_bytes = U(file_.info().st_size);
    const auto directory_bytes = mul(h.cells, sizeof(Cell));
    if (!h.cells || directory_bytes > g.entries_arena() ||
        h.directory < sizeof(Header) || h.directory > file_bytes ||
        directory_bytes != file_bytes - h.directory ||
        h.edges != mul(g.n, g.k) || directory_bytes > budget)
      throw std::runtime_error("invalid pair tile directory bounds");
    file_.seek(h.directory);
    cells_.resize(size(h.cells));
    file_.read(cells_.data(), directory_bytes);
    U next = sizeof(Header), previous = 0, edges = 0, largest = 0;
    for (const auto& c : cells_) {
      if (c.source >= g.tiles || c.target >= g.tiles ||
          c.width != local_width(g.rows(c.target)) || !c.active ||
          !c.edges || c.edges > mul(g.rows(c.source), g.k) ||
          c.active > g.rows(c.source) || c.active > c.edges ||
          c.bitmap > (g.packed ? 2 : 1) || c.offset != next)
        throw std::runtime_error("invalid pair tile cell");
      const auto key = add(mul(c.source, g.tiles), c.target);
      if (&c != cells_.data() && key <= previous)
        throw std::runtime_error("unordered or duplicated pair tile cell");
      const auto rows = g.rows(c.source);
      auto expected = rows;
      if (c.bitmap == 1) expected = add(c.active, ceil_div(rows, 8));
      if (c.bitmap == 2) expected = ceil_div(add(rows, c.edges), 8);
      if (c.degree_bytes != expected || c.degree_bytes > rows)
        throw std::runtime_error("invalid pair tile degree extent");
      previous = key;
      const auto payload = add(c.degree_bytes, g.target_bytes(c.edges, c.target));
      largest = std::max(largest, payload);
      next = add(next, payload);
      edges = add(edges, c.edges);
    }
    if (next != h.directory || edges != h.edges)
      throw std::runtime_error("pair tile counts do not match directory");
    if (directory_only) return;
    U scratch = largest, ids = 0;
    if (chunk_rows_) {
      const auto prefix = mul(chunk_rows_, sizeof(std::uint32_t));
      ids = mul(mul(chunk_rows_, g.k), g.out_width);
      scratch = add(g.tile, add(prefix, add(ids, target_padding)));
      if (expanded && g.packed) scratch = add(scratch, ids);
    }
    if (add(add(directory_bytes, scratch), mul(g.tile, sizeof(unsigned short))) >
          budget) throw std::runtime_error("pair tile counts or RAM cap failed");
    if (chunk_rows_) {
      if (mul(chunk_rows_, g.k) > UINT32_MAX)
        throw std::runtime_error("pair tile chunk offsets exceed uint32");
      degrees_.resize(size(g.tile));
      ends_.resize(size(chunk_rows_));
      tails_.resize(size(add(ids, target_padding)));
      if (expanded && g.packed) expanded_.resize(size(ids));
    } else buffer_.resize(size(largest));
  }
  const Header& header() const { return header_; }
  struct stat file_info() const { return file_.info(); }
  const Geometry& geometry() const { return geometry_; }
  const std::vector<Cell>& cells() const { return cells_; }

  const Byte* payload(const Cell& c) {
    if (buffer_.empty()) throw std::runtime_error("reader needs bounded chunks");
    file_.seek(c.offset);
    file_.read(buffer_.data(), add(c.degree_bytes, geometry_.target_bytes(c.edges, c.target)));
    return buffer_.data();
  }

  const Cell* find(U source, U target) const {
    const auto key = std::make_pair(source, target);
    const auto it = std::lower_bound(cells_.begin(), cells_.end(), key,
      [](const Cell& cell, const std::pair<U, U>& sought) {
        return std::make_pair(cell.source, cell.target) < sought;
      });
    return it != cells_.end() &&
      std::make_pair(it->source, it->target) == key ? &*it : nullptr;
  }

  template <typename Degrees, typename Chunk>
  U wire_chunks(const Cell& c, Degrees read_degrees, Chunk consume) {
    if (!chunk_rows_) throw std::runtime_error("reader needs a chunk cap");
    file_.seek(c.offset);
    return wire_chunks_input(c, [&](void* into, U bytes) {
      file_.read(into, bytes);
    }, read_degrees, consume);
  }

  template <typename Input, typename Degrees, typename Chunk>
  U wire_chunks_input(const Cell& c, Input input, Degrees read_degrees,
                      Chunk consume) {
    if (!chunk_rows_) throw std::runtime_error("reader needs a chunk cap");
    const auto& g = geometry_;
    const auto rows = g.rows(c.source);
    input(degrees_.data(), c.degree_bytes);
    read_degrees(degrees_.data(), c.degree_bytes);
    DegreeCursor degrees(c, degrees_.data(), rows, g.k);
    U index = 0, target_read = 0;
    Byte last_target_byte = 0;
    for (U first = 0; first < rows;) {
      const auto count = std::min(chunk_rows_, rows - first);
      std::uint32_t local = 0;
      for (U row = 0; row < count; ++row) {
        local += degrees.next(first + row);
        ends_[row] = local;
      }
      if (local > c.edges - index)
        throw std::runtime_error("pair tile chunk exceeds cell edges");
      if (local) {
        const auto bits = g.local_bits(c.target);
        const auto begin_bit = mul(index, bits), end_bit = mul(index + local, bits);
        const auto begin = begin_bit / 8;
        const auto payload_bytes = ceil_div(end_bit, 8) - begin;
        if (begin > target_read || target_read - begin > 1 ||
            target_read - begin > payload_bytes)
          throw std::runtime_error("noncontiguous pair target span");
        const auto overlap = target_read - begin;
        if (overlap) tails_[0] = last_target_byte;
        input(tails_.data() + overlap, payload_bytes - overlap);
        if (payload_bytes) last_target_byte = tails_[payload_bytes - 1];
        target_read = add(begin, payload_bytes);
        const auto aligned = ceil_div(payload_bytes, sizeof(std::uint32_t)) *
          sizeof(std::uint32_t);
        std::fill_n(tails_.data() + payload_bytes, aligned - payload_bytes, Byte{0});
        consume(first, count, ends_.data(), TailSpan{tails_.data(), payload_bytes,
          begin, bits, static_cast<unsigned>(begin_bit % 8), bits < 8 * c.width},
          local);
        index += local;
      }
      first += count;
    }
    degrees.finish();
    if (index != c.edges || target_read != g.target_bytes(c.edges, c.target))
      throw std::runtime_error("bounded pair tile cell count mismatch");
    return add(c.degree_bytes, target_read);
  }

  template <typename Degrees, typename Chunk>
  U chunks(const Cell& c, Degrees read_degrees, Chunk consume) {
    return wire_chunks(c, read_degrees, [&](U first, U rows,
        const std::uint32_t* ends, const TailSpan& ids, U edges) {
      if (!ids.packed) {
        consume(first, rows, ends, ids.data, edges);
        return;
      }
      if (mul(edges, c.width) > expanded_.size())
        throw std::runtime_error("reader needs an expanded target buffer");
      for (U e = 0; e < edges; ++e) {
        const auto local = ids.at(e, c.width);
        std::memcpy(expanded_.data() + e * c.width, &local, size(c.width));
      }
      consume(first, rows, ends, expanded_.data(), edges);
    });
  }

  template <typename Row, typename Visit>
  void decode(const Cell& c, const Byte* bytes, Row visit_row, Visit visit) {
    const auto& g = geometry_;
    const auto rows = g.rows(c.source);
    const auto bits = g.local_bits(c.target);
    const TailSpan targets{bytes + c.degree_bytes, g.target_bytes(c.edges, c.target),
      0, bits, 0, bits < 8 * c.width};
    DegreeCursor degrees(c, bytes, rows, g.k);
    U index = 0;
    for (U row = 0; row < rows; ++row) {
      const U degree = degrees.next(row);
      if (degree > c.edges - index)
        throw std::runtime_error("pair tile degree overflow");
      if (degree || c.bitmap != 1) visit_row(row, degree);
      for (U e = 0; e < degree; ++e, ++index) {
        const auto local = targets.at(index, c.width);
        if (local >= g.rows(c.target))
          throw std::runtime_error("pair tile target out of range");
        const auto from = g.first(c.source) + row;
        const auto to = g.first(c.target) + local;
        if (from == to) throw std::runtime_error("pair tile has a self ID");
        visit(from, to);
      }
    }
    degrees.finish();
    if (index != c.edges)
      throw std::runtime_error("pair tile cell count mismatch");
  }

  template <typename Visit>
  void scan(Visit visit) {
    scan_indexed(visit, [](const Cell&, const Byte*, U) {});
  }

  // The caller must provide an independently recorded payload digest for a
  // fully audited packed graph. Hash every encoded byte without unpacking IDs.
  template <typename IndexDegrees>
  void scan_receipt(const std::string& digest, IndexDegrees index_degrees) {
    if (!geometry_.packed || !chunk_rows_ || hex(header_.payload_sha) != digest)
      throw std::runtime_error("packed receipt does not match the graph");
    file_.seek(sizeof(Header));
    Sha output_sha;
    const auto hash_bytes = [&](U bytes, const Byte* expected) {
      for (U first = 0; first < bytes;) {
        const auto count = std::min(U(tails_.size()), bytes - first);
        file_.read(tails_.data(), count);
        if (expected && std::memcmp(expected + first, tails_.data(), size(count)))
          throw std::runtime_error("pair directory changed during receipt scan");
        output_sha.write(tails_.data(), count);
        first += count;
      }
    };
    for (const auto& cell : cells_) {
      file_.read(degrees_.data(), cell.degree_bytes);
      output_sha.write(degrees_.data(), cell.degree_bytes);
      index_degrees(cell, degrees_.data(), cell.degree_bytes);
      hash_bytes(geometry_.target_bytes(cell.edges, cell.target), nullptr);
    }
    hash_bytes(mul(cells_.size(), sizeof(Cell)),
      reinterpret_cast<const Byte*>(cells_.data()));
    if (output_sha.finish() != header_.payload_sha)
      throw std::runtime_error("packed receipt verification failed");
  }

  template <typename Consume>
  U with_wire_buffers(Consume consume) {
    if (!chunk_rows_) throw std::runtime_error("reader needs bounded chunks");
    return consume(degrees_, tails_);
  }

  template <typename Visit, typename IndexDegrees>
  void scan_indexed(Visit visit, IndexDegrees index_degrees) {
    const auto& g = geometry_;
    std::vector<unsigned short> degree_sum(size(g.tile), 0);
    Sha output_sha;
    U source = 0;
    const auto check_degrees = [&] {
      if (!std::all_of(degree_sum.begin(), degree_sum.begin() + g.rows(source),
            [&](unsigned short count) { return count == g.k; }))
        throw std::runtime_error("pair tile source degree does not match rank");
    };
    for (const auto& c : cells_) {
      if (c.source != source) {
        check_degrees();
        if (c.source != source + 1)
          throw std::runtime_error("pair tile source block omitted");
        source = c.source;
        std::fill(degree_sum.begin(), degree_sum.end(), 0);
      }
      const auto count_row = [&](U row, U degree) {
        if (degree_sum[row] + degree > g.k)
          throw std::runtime_error("pair tile total exceeds rank");
        degree_sum[row] += degree;
      };
      if (!chunk_rows_) {
        const auto* bytes = payload(c);
        output_sha.write(bytes, add(c.degree_bytes, g.target_bytes(c.edges, c.target)));
        index_degrees(c, bytes, c.degree_bytes);
        decode(c, bytes, count_row, visit);
      } else {
        U hashed = 0;
        wire_chunks(c, [&](const Byte* degrees, U count) {
          output_sha.write(degrees, count);
          index_degrees(c, degrees, count);
        }, [&](U first, U rows, const std::uint32_t* ends,
               const TailSpan& ids, U) {
          const auto overlap = hashed - ids.offset;
          if (ids.offset > hashed || overlap > ids.bytes || overlap > 1)
            throw std::runtime_error("invalid pair tile checksum span");
          output_sha.write(ids.data + overlap, ids.bytes - overlap);
          hashed = add(ids.offset, ids.bytes);
          std::uint32_t begin = 0;
          for (U row = 0; row < rows; ++row) {
            const auto end = ends[row];
            count_row(first + row, end - begin);
            for (; begin < end; ++begin) {
              const auto local = ids.at(begin, c.width);
              const auto from = g.first(c.source) + first + row;
              if (local >= g.rows(c.target))
                throw std::runtime_error("bounded pair target out of range");
              const auto to = g.first(c.target) + local;
              if (from == to)
                throw std::runtime_error("bounded pair tile contains a self ID");
              visit(from, to);
            }
          }
        });
      }
    }
    check_degrees();
    if (source + 1 != g.tiles)
      throw std::runtime_error("pair tile terminal source omitted");
    output_sha.write(cells_.data(), mul(cells_.size(), sizeof(Cell)));
    if (output_sha.finish() != header_.payload_sha)
      throw std::runtime_error("pair tile payload SHA256 mismatch");
  }

 private:
  Header read_header() {
    Header result{};
    file_.read(&result, sizeof(result));
    if (result.signature != magic && result.signature != packed_magic)
      throw std::runtime_error("unknown pair format");
    return result;
  }
  File file_;
  Header header_;
  Geometry geometry_;
  std::vector<Cell> cells_;
  U chunk_rows_;
  std::vector<Byte> buffer_, degrees_, tails_, expanded_;
  std::vector<std::uint32_t> ends_;
};
}  // namespace pairtiles
#endif

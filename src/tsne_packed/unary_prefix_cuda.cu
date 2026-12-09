#include "unary_prefix_cuda.hpp"

#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>

namespace {
constexpr unsigned threads = 256;
constexpr auto maximum_bits = pair_unary_row_cap * (pair_unary_rank_cap + 1);
constexpr auto block_bits = 64 * threads;
constexpr auto maximum_blocks = (maximum_bits + block_bits - 1) / block_bits;
constexpr auto totals_per_thread = (maximum_blocks + threads - 1) / threads;

bool valid(PairUnaryPrefixConfig c) {
  return c.rows && c.rows <= pair_unary_row_cap && c.rank &&
    c.rank <= pair_unary_rank_cap &&
    c.edges <= c.rows * c.rank && c.bits == c.rows + c.edges &&
    c.first_shift < 8 && c.bytes == (c.first_shift + c.bits + 7) / 8;
}

__device__ unsigned long long load_word(const unsigned char* degrees,
    PairUnaryPrefixConfig c, unsigned word) {
  const unsigned first = word * 64;
  const unsigned i = first / 8;
  unsigned long long data = 0;
#pragma unroll
  for (unsigned j = 0; j < 8; ++j)
    if (i + j < c.bytes)
      data |= static_cast<unsigned long long>(degrees[i + j]) << (8 * j);
  if (c.first_shift) {
    data >>= c.first_shift;
    if (i + 8 < c.bytes)
      data |= static_cast<unsigned long long>(degrees[i + 8])
        << (64 - c.first_shift);
  }
  const auto count = c.bits - first;
  if (count < 64) data &= (1ull << count) - 1ull;
  return data;
}

__global__ void scan_words(const unsigned char* data,
    PairUnaryPrefixConfig c, unsigned words, unsigned* offsets,
    unsigned* totals) {
  using Scan = cub::BlockScan<unsigned, threads>;
  __shared__ Scan::TempStorage session;
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned marks = i < words ? __popcll(load_word(data, c, i)) : 0;
  unsigned before, total;
  Scan(session).ExclusiveSum(marks, before, total);
  if (i < words) offsets[i] = before;
  if (threadIdx.x == 0) totals[blockIdx.x] = total;
}

__global__ void scan_totals(unsigned* totals, unsigned count,
    unsigned expected, unsigned* status) {
  using Scan = cub::BlockScan<unsigned, threads>;
  __shared__ Scan::TempStorage session;
  const auto first = threadIdx.x * totals_per_thread;
  unsigned marks[totals_per_thread]{}, before[totals_per_thread], total;
  for (unsigned j = 0; j < totals_per_thread && first + j < count; ++j)
    marks[j] = totals[first + j];
  Scan(session).ExclusiveSum(marks, before, total);
  for (unsigned j = 0; j < totals_per_thread && first + j < count; ++j)
    totals[first + j] = before[j];
  if (first == 0 && total != expected) atomicOr(status, 1u);
}

__device__ bool source_failed(unsigned* status) {
  __shared__ unsigned flag;
  if (threadIdx.x == 0) flag = atomicOr(status, 0u);
  __syncthreads();
  return flag != 0;
}

__global__ void emit_ends(const unsigned char* data, PairUnaryPrefixConfig c,
    unsigned words, const unsigned* local, const unsigned* blocks,
    unsigned* ends, unsigned* status) {
  if (source_failed(status)) return;
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= words) return;
  auto row = blocks[blockIdx.x] + local[i];
  for (auto word = load_word(data, c, i); word; word &= word - 1) {
    const unsigned marker = i * 64 + __ffsll(word) - 1;
    if (row >= c.rows || marker < row || marker - row > c.edges) {
      atomicOr(status, 2u);
      return;
    }
    ends[row] = marker - row;
    ++row;
  }
}

__global__ void verify_ends(const unsigned* ends, PairUnaryPrefixConfig c,
    unsigned* status) {
  if (source_failed(status)) return;
  const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= c.rows) return;
  const auto old = row ? ends[row - 1] : 0;
  const auto end = ends[row];
  if (end < old || end - old > c.rank || (row + 1 == c.rows && end != c.edges))
    atomicOr(status, 4u);
}
}  // namespace

extern "C" std::size_t fastembedr_pair_unary_prefix_scratch(
    PairUnaryPrefixConfig c) {
  if (!valid(c)) return 0;
  const unsigned words = (c.bits + 63) / 64;
  return sizeof(unsigned) * (words + (words + threads - 1) / threads);
}

extern "C" cudaError_t fastembedr_pair_unary_prefix(
    const unsigned char* degrees, PairUnaryPrefixConfig c,
    std::uint32_t* ends, void* scratch, std::size_t scratch_bytes,
    unsigned* status, cudaStream_t stream) {
  const auto minimum = fastembedr_pair_unary_prefix_scratch(c);
  if (!degrees || !scratch || !ends || !status || !minimum ||
      scratch_bytes < minimum || reinterpret_cast<std::uintptr_t>(scratch) % 4)
    return cudaErrorInvalidValue;
  const unsigned words = (c.bits + 63) / 64;
  const unsigned blocks = (words + threads - 1) / threads;
  auto* local = static_cast<unsigned*>(scratch);
  auto* totals = local + words;
  scan_words<<<blocks, threads, 0, stream>>>(degrees, c, words, local, totals);
  if (auto code = cudaGetLastError(); code != cudaSuccess) return code;
  scan_totals<<<1, threads, 0, stream>>>(totals, blocks, c.rows, status);
  if (auto code = cudaGetLastError(); code != cudaSuccess) return code;
  emit_ends<<<blocks, threads, 0, stream>>>(degrees, c, words, local, totals,
    ends, status);
  if (auto code = cudaGetLastError(); code != cudaSuccess) return code;
  verify_ends<<<(c.rows + threads - 1) / threads, threads, 0, stream>>>(
    ends, c, status);
  return cudaGetLastError();
}

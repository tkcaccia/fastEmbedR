#include <cuda_runtime.h>
#include <cstdint>
#include <cub/block/block_scan.cuh>

namespace {
constexpr unsigned threads = 256;
__global__ void prefix(const unsigned char* counts, const std::uint32_t* anchors,
    unsigned int size, std::uint32_t* ends) {
  using Scan = cub::BlockScan<std::uint32_t, threads>;
  __shared__ Scan::TempStorage shared;
  const auto row = blockIdx.x * threads + threadIdx.x;
  const auto degree = row < size ? std::uint32_t(counts[row]) : 0u;
  std::uint32_t cumulative = 0;
  Scan(shared).InclusiveSum(degree, cumulative);
  if (row < size) ends[row] = anchors[blockIdx.x] + cumulative;
}
}
extern "C" cudaError_t fastembedr_pair_tsne_prefix(const unsigned char* degree,
    const std::uint32_t* anchor, unsigned int rows, std::uint32_t* ends,
    cudaStream_t stream) {
  if (!degree || !anchor || !rows || rows > 0x7fffffffu || !ends)
    return cudaErrorInvalidValue;
  prefix<<<(rows - 1) / threads + 1, threads, 0, stream>>>(degree, anchor, rows,
    ends);
  return cudaGetLastError();
}

__global__ void pair_add_tile(float* total, const float* step, std::uint64_t n) {
  const auto i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) total[i] += step[i];
}
extern "C" cudaError_t fastembedr_pair_tsne_add_tile(float* total,
    const float* step, std::uint64_t n, cudaStream_t stream) {
  constexpr unsigned threads = 256;
  if (!total || !step || !n || (n - 1) / threads >= 2147483647u)
    return cudaErrorInvalidValue;
  pair_add_tile<<<1 + (n - 1) / threads, threads, 0, stream>>>(total, step, n);
  return cudaGetLastError();
}

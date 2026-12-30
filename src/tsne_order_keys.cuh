// SPDX-License-Identifier: MIT
namespace tsne_keys {
static constexpr int K = 30;
// Min-hash is a scheduling key only. Two hops use only outgoing rows.
template<bool Next>
__global__ void labels(const int* ids, int n, const unsigned* previous,
    unsigned* out, int* index, int first) {
  const int i = int(blockIdx.x) * 8 + threadIdx.x / 32;
  if (i >= n) return;
  const int lane = threadIdx.x % 32;
  const int j = lane < K ? ids[std::size_t(i) * K + lane] : first + i;
  unsigned v = Next ? previous[j] : mix_uint(j);
  for (int s = 16; s; s /= 2)
    v = min(v, __shfl_down_sync(0xffffffffu, v, s));
  if (!lane) {
    out[i] = v;
    index[i] = first + i;
  }
}

// Lanes 0..29 vote for their outgoing neighbours. Lane 30 votes for
// self once. Unsigned labels are scheduling keys, never vertex IDs.
__global__ void vote(const int* ids, int n, int first, const unsigned* prev,
    unsigned* next, const int* order, unsigned* sorted_keys = nullptr) {
  const int i = int(blockIdx.x) * 8 + threadIdx.x / 32;
  if (i >= n) return;
  const int row = order ? order[i] - first : i;
  const int lane = threadIdx.x % 32;
  const int j = lane < K ? ids[std::size_t(row) * K + lane] : first + row;
  const unsigned key = prev[j];
  constexpr unsigned all = 0xffffffffu, valid = 0x7fffffffu;
#if __CUDA_ARCH__ >= 800
  const unsigned mask = __match_any_sync(all, key) & valid;
  const unsigned count = lane <= K ? __popc(mask) : 0;
  const unsigned best = __reduce_max_sync(all, count);
  const unsigned winner = __reduce_min_sync(all, count == best ? key : all);
#else
  unsigned best = 0, winner = all;
  for (int p = 0; p <= K; ++p) {
    const unsigned v = __shfl_sync(all, key, p);
    const unsigned count = __popc(__ballot_sync(all, key == v) & valid);
    if (count > best || (count == best && v < winner)) {
      best = count;
      winner = v;
    }
  }
#endif
  if (!lane) {
    // The next vote addresses canonical rows even on a sorting round.
    next[row] = winner;
    if (sorted_keys) sorted_keys[i] = winner;
  }
}

__global__ void invert(const int* perm, int* inverse, int n) {
  const auto p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < unsigned(n)) inverse[perm[p]] = int(p);
}

__global__ void relocate(TsneIncoming g, const int* map,
    std::size_t in, std::size_t out) {
  const auto p = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p < in) g.in[p] = map[g.in[p]];
  if (p < out) g.out[p] = map[g.out[p]];
}

__global__ void order_layout(const float2* layout, const int* perm,
    float2* grouped, int n) {
  const auto p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < unsigned(n)) grouped[p] = layout[perm[p]];
}

}  // namespace tsne_keys

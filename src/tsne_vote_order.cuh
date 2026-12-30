// SPDX-License-Identifier: MIT
namespace tsne_vote {
// Grouped positions and the inverse map are not live until voting ends.
// Scratch must never overlap the outgoing IDs required by later votes.
static std::size_t bytes(int n) {
  return std::size_t(n) * sizeof(float2);
}

static int plan(int n, bool& fits) {
  cub::DoubleBuffer<unsigned> keys(nullptr, nullptr);
  cub::DoubleBuffer<int> rows(nullptr, nullptr);
  std::size_t required = 0;
  if (check_cuda(cub::DeviceRadixSort::SortPairs(nullptr, required,
      keys, rows, n), "size t-SNE vote sort")) return 1;
  fits = required <= bytes(n);
  return 0;
}

static int prepare(const int* out, int n, float* xy, float* grad,
                   float2* scratch, int* order, int* inverse) {
  const int warps = (n - 1) / 8 + 1;
  const int blocks = (n - 1) / 256 + 1;
  auto* a = reinterpret_cast<unsigned*>(xy);
  auto* x = reinterpret_cast<unsigned*>(grad);
  auto* y = x + n;
  cub::DoubleBuffer<unsigned> keys(a, a + n);
  cub::DoubleBuffer<int> rows(order, inverse);
  tsne_keys::labels<false><<<warps, 256>>>(out, n, nullptr, x, order, 0);
  tsne_keys::labels<true><<<warps, 256>>>(out, n, x, y, order, 0);
  if (check_cuda(cudaGetLastError(), "compute t-SNE layout keys") ||
      check_cuda(cudaMemcpyAsync(a, y, std::size_t(n) * sizeof(unsigned),
        cudaMemcpyDeviceToDevice), "preserve t-SNE labels")) return 1;
  auto sort = [&]() {
    auto work = bytes(n);
    return check_cuda(cub::DeviceRadixSort::SortPairs(
      scratch, work, keys, rows, n), "sort t-SNE row groups");
  };
  if (sort()) return 1;
  for (int step = 1; step <= tsne_vote_rounds; ++step) {
    const bool group = tsne_vote_sort(step);
    tsne_keys::vote<<<warps, 256>>>(out, n, 0, y, x, rows.Current(),
      group ? keys.Current() : nullptr);
    if (check_cuda(cudaGetLastError(), "vote t-SNE row keys") ||
        (group && sort())) return 1;
    std::swap(x, y);
  }
  if (order != rows.Current() && check_cuda(cudaMemcpyAsync(order,
      rows.Current(), std::size_t(n) * sizeof(int), cudaMemcpyDeviceToDevice),
      "store t-SNE row order")) return 1;
  tsne_keys::invert<<<blocks, 256>>>(order, inverse, n);
  return check_cuda(cudaGetLastError(), "invert t-SNE vote order");
}
}  // namespace tsne_vote

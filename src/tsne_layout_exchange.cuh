// SPDX-License-Identifier: MIT
#include "tsne_layout_delta.cuh"

namespace tsne_delta {
using Team = MassiveTsneMultiCudaContext;

// After the update only local canonical rows are live. Use a nonlocal
// block for the contribution. No state is kept in this space across
// steps. The previous grouped layout is identical on every rank.
static Word* send(Team& c, int r) {
  return reinterpret_cast<Word*>(c.workers[r]->current) +
    (r ? 0 : 2ull * c.block_rows);
}

// The gradient is spent. Leave the concurrent integer FFT bins intact.
// Residuals and scan workspace expire before NCCL writes this range.
static Word* receive(Team& c, int r) {
  auto* base = reinterpret_cast<Word*>(c.workers[r]->gradient);
  return r < int(c.devices.size() / 2) ? base :
    base + (c.deposit_bytes + 255) / 256 * 64;
}

static int prepare(Team& c) {
  if (c.layout != TsneLayout::initial || !c.deposit_bytes) return 0;
  // A two-device exchange has a single peer. The size handshake
  // and packing cost more than they save on that direct transfer.
  if (c.devices.size() == 2) return 0;
  const auto count = 2ull * c.block_rows;
  const auto total = count * c.devices.size();
  const auto bins = (c.deposit_bytes + 255) / 256 * 64;
  // Cover the extra launches and size handshake only for large layouts.
  if (total < (1u << 21) || bins > total / 4) return 0;
  const int groups = int((count + 31) / 32);
  const auto limit = std::min(count * 9 / 10,
    (total - bins) / c.devices.size());
  if (limit < 64u + groups) return 0;
  for (int r = 0; r < int(c.devices.size()); ++r) {
    auto& s = c.knn_shards[r];
    auto* offsets = send(c, r) + 1;
    if (check_cuda(cudaSetDevice(c.devices[r]), "select t-SNE scan") ||
        check_cuda(cub::DeviceScan::InclusiveSum(nullptr, s.scan_bytes,
          offsets, offsets, groups, c.workers[r]->stream),
          "size t-SNE layout scan")) return 1;
    if (s.scan_bytes > 4 * (total - bins - (count + 63) / 64 * 64))
      return 0;
  }
  c.wire_limit = Word(limit / 64 * 64);
  return 0;
}

static int exchange(Team& c, bool& used) {
  used = false;
  const int ranks = int(c.devices.size());
  const int groups = (c.block_rows - 1) / 16 + 1;
  const int blocks = (groups + 7) / 8;
  for (int r = 0; r < ranks; ++r) {
    auto& w = *c.workers[r];
    auto& s = c.knn_shards[r];
    auto& slot = c.staged[2 * r];
    Word* out = send(c, r);
    Word* tmp = receive(c, r);
    Word* scan = tmp + (std::size_t(groups) + 1) / 2 * 64;
    if (check_cuda(cudaSetDevice(c.devices[r]), "select t-SNE pack"))
      return 1;
    measure<<<blocks, 256, 0, w.stream>>>(
      reinterpret_cast<const float2*>(w.current), s.order + s.first,
      s.grouped + s.first, s.rows, groups, tmp, out);
    auto bytes = s.scan_bytes;
    if (check_cuda(cudaGetLastError(), "measure t-SNE deltas") ||
        check_cuda(cub::DeviceScan::InclusiveSum(scan, bytes, out + 1,
          out + 1, groups, w.stream), "scan t-SNE deltas") ||
        check_cuda(cudaMemcpyAsync(slot.host, out + groups, sizeof(Word),
          cudaMemcpyDeviceToHost, w.stream), "read t-SNE size") ||
        check_cuda(cudaEventRecord(slot.done, w.stream),
          "mark t-SNE size")) return 1;
    pack<<<blocks, 256, 0, w.stream>>>(tmp, out, groups, c.wire_limit);
    if (check_cuda(cudaGetLastError(), "pack t-SNE deltas")) return 1;
  }

  // Wait for sizes only. Packing continues while the host chooses one
  // common stride. On incompressible steps reuse the dense collective.
  Word stride = 0;
  auto words = [&](int r) {
    return groups + 1u + *static_cast<Word*>(c.staged[2 * r].host);
  };
  for (int r = 0; r < ranks; ++r) {
    if (check_cuda(cudaEventSynchronize(c.staged[2 * r].done),
          "wait for t-SNE size")) return 1;
    stride = std::max(stride, (words(r) + 63u) / 64u * 64u);
  }
  if (stride > c.wire_limit) return 0;
  for (int r = 0; r < ranks; ++r) {
    if (stride == words(r)) continue;
    if (check_cuda(cudaSetDevice(c.devices[r]), "select t-SNE padding") ||
        check_cuda(cudaMemsetAsync(send(c, r) + words(r), 0,
          (stride - words(r)) * sizeof(Word), c.workers[r]->stream),
          "pad t-SNE deltas")) return 1;
  }
  if (tsne_nccl_group(c, "exchange t-SNE deltas", [&](int r) {
    return ncclAllGather(send(c, r), receive(c, r), stride, ncclUint32,
      c.comms[r], c.workers[r]->stream);
  })) return 1;
  for (int r = 0; r < ranks; ++r) {
    if (check_cuda(cudaSetDevice(c.devices[r]), "select t-SNE unpack"))
      return 1;
    unpack<<<dim3(blocks, ranks), 256, 0, c.workers[r]->stream>>>(
      receive(c, r), stride, groups, c.block_rows, c.n,
      reinterpret_cast<float*>(c.knn_shards[r].grouped));
    if (check_cuda(cudaGetLastError(), "unpack t-SNE deltas")) return 1;
  }
  used = true;
  ++c.delta_steps;
  c.sent_bytes += stride * sizeof(Word);
  return 0;
}
}  // namespace tsne_delta

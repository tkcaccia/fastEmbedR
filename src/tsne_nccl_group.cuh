// SPDX-License-Identifier: MIT
// One host thread owns this group. Each communication call uses its
// communicator's device. Keep CUDA device changes outside the group.
template<class Enqueue>
static int tsne_nccl_group(MassiveTsneMultiCudaContext& ctx,
    const char* operation, Enqueue enqueue) {
  if (massive_umap_nccl_check(ncclGroupStart(), operation)) return 1;
  ctx.collectives_pending = true;
  ncclResult_t first = ncclSuccess;
  for (int r = 0; r < int(ctx.devices.size()); ++r) {
    const auto status = enqueue(r);
    if (first == ncclSuccess) first = status;
  }
  // Balance every successful start, including a failed middle rank.
  const auto end = ncclGroupEnd();
  return massive_umap_nccl_check(first == ncclSuccess ? end : first,
    operation);
}

static void tsne_abort_pending(MassiveTsneMultiCudaContext& ctx) {
  // A peer may still be waiting. Release all ranks before any stream
  // wait and never pass an aborted handle to ncclCommDestroy.
  if (!ctx.collectives_pending) return;
  for (auto& comm : ctx.comms)
    if (comm) ncclCommAbort(std::exchange(comm, nullptr));
}

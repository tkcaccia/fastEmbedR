// SPDX-License-Identifier: MIT
// Host-only injection of returned errors into the actual group wrapper.
#include <cassert>
#include <utility>
#include <vector>

enum ncclResult_t { ncclSuccess, startError, rankError, endError };
struct MassiveTsneMultiCudaContext {
  std::vector<int> devices;
  std::vector<int*> comms;
  bool collectives_pending = false;
};

static int starts, ends, calls, aborts;
static ncclResult_t begin_status, end_status, reported;
static ncclResult_t ncclGroupStart() {
  ++starts;
  return begin_status;
}
static ncclResult_t ncclGroupEnd() {
  ++ends;
  return end_status;
}
static void ncclCommAbort(int* comm) {
  assert(comm && *comm == 0);
  ++*comm;
  ++aborts;
}
static int massive_umap_nccl_check(ncclResult_t status, const char*) {
  reported = status;
  return status != ncclSuccess;
}
#include "../src/tsne_nccl_group.cuh"

static void run(int ranks, int fail, bool previous,
                bool start_bad, bool end_bad) {
  MassiveTsneMultiCudaContext ctx;
  ctx.devices.resize(ranks);
  for (auto& device : ctx.devices) ctx.comms.push_back(&device);
  ctx.collectives_pending = previous;
  starts = ends = calls = aborts = 0;
  begin_status = start_bad ? startError : ncclSuccess;
  end_status = end_bad ? endError : ncclSuccess;
  const int rc = tsne_nccl_group(ctx, "test", [&](int rank) {
    assert(rank == calls);
    ++calls;
    return rank == fail ? rankError : ncclSuccess;
  });
  assert(starts == 1 && ends == !start_bad);
  assert(calls == (start_bad ? 0 : ranks));
  const auto expected = start_bad ? startError :
    fail >= 0 ? rankError : end_status;
  assert(reported == expected);
  assert(rc == (expected != ncclSuccess));
  assert(ctx.collectives_pending == (previous || !start_bad));
  if (!rc) ctx.collectives_pending = false; // successful stream wait
  const bool cancel = ctx.collectives_pending;
  tsne_abort_pending(ctx);
  tsne_abort_pending(ctx);
  assert(aborts == (cancel ? ranks : 0));
  for (auto* comm : ctx.comms) assert((comm == nullptr) == cancel);
}

int main() {
  for (const int ranks : {2, 4, 8})
    for (const bool previous : {false, true})
      for (const bool start_bad : {false, true})
        for (const bool end_bad : {false, true})
          for (int fail = -1; fail < ranks; ++fail)
            run(ranks, fail, previous, start_bad, end_bad);
  int handle = 0;
  MassiveTsneMultiCudaContext partial{{0, 1}, {nullptr, &handle}, true};
  tsne_abort_pending(partial);
  assert(!partial.comms[1] && handle == 1);
  return 0;
}

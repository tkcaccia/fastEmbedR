// SPDX-License-Identifier: MIT
// Host-only injection of returned errors into the actual group wrapper.
#include <cassert>
#include <algorithm>
#include <utility>
#include <vector>

enum ncclResult_t { ncclSuccess, startError, rankError, endError };
struct Worker { float current[8]; int stream; };
struct MassiveTsneMultiCudaContext {
  std::vector<int> devices;
  std::vector<int*> comms;
  bool collectives_pending = false;
  std::vector<Worker*> workers{};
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
static int failed_rank, fail_wait, selected;
static const float* root;
static constexpr int ncclFloat = 1;
static ncclResult_t ncclBroadcast(float* from, float* into,
    std::size_t n, int type, int rank, int* comm, int stream) {
  assert(from == into && n == 6 && type == ncclFloat && rank == 0);
  assert(*comm == 0 && stream == calls++);
  if (!stream) root = from;
  else std::copy_n(root, n, into);
  return stream == failed_rank ? rankError : ncclSuccess;
}
static int cudaSetDevice(int device) { selected = device; return 0; }
static int cudaStreamSynchronize(int stream) {
  assert(stream == selected);
  return stream == fail_wait;
}
static int check_cuda(int status, const char*) { return status; }
#include "../src/tsne_nccl_group.cuh"

static void broadcast(int n, int fail, int wait) {
  MassiveTsneMultiCudaContext c;
  std::vector<Worker> w(n);
  std::vector<int> comms(n);
  for (int i = 0; i < n; ++i) {
    w[i].stream = i;
    c.devices.push_back(i);
    c.workers.push_back(&w[i]);
    c.comms.push_back(&comms[i]);
    std::fill_n(w[i].current, 8, -1.0f);
  }
  for (int i = 0; i < 6; ++i) w.front().current[i] = i + 0.5f;
  failed_rank = fail;
  fail_wait = wait;
  begin_status = end_status = ncclSuccess;
  starts = ends = calls = aborts = 0;
  const bool failed = fail >= 0 || wait >= 0;
  assert(bool(tsne_initial_broadcast(c, 6)) == failed);
  assert(calls == n && starts == 1 && ends == 1);
  assert(c.collectives_pending == failed);
  tsne_abort_pending(c);
  assert(aborts == (failed ? n : 0));
  for (auto& row : w) {
    assert(std::equal(root, root + 6, row.current));
    assert(row.current[6] == -1 && row.current[7] == -1);
  }
}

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
  for (int n : {2, 4, 8}) {
    broadcast(n, -1, -1);
    for (int fail = 0; fail < n; ++fail) {
      broadcast(n, fail, -1);
      broadcast(n, -1, fail);
    }
  }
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

// Native test. Compile with nvcc -std=c++17 --extended-lambda
// --expt-relaxed-constexpr -lcublas -lcufft -lcusolver -lcurand.
// Supply a graph stem and n.
// Use irregular batches including crossings between reciprocal tiles.
#include <fstream>
#include <iostream>
#include <stdexcept>
#if defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <mach/mach.h>
#endif
#include "../src/embedding_cuda_kernels.cpp"
#include "../src/parallel_executor.h"
#include "../src/positioned_graph_file.h"
namespace Rcpp {
inline void checkUserInterrupt() {}
}
using U64 = std::uint64_t;
static U64 read_u64(const unsigned char* p) {
  U64 word;
  std::memcpy(&word, p, 8);
  return word;
}
struct GraphFile {
  std::ifstream f;
  std::vector<unsigned char> data;
  GraphFile(std::string path, U64 bytes, std::string)
    : f(path, std::ios::binary) {
    f.exceptions(std::ifstream::badbit | std::ifstream::failbit);
    if (bytes && static_cast<U64>(f.seekg(0, std::ios::end).tellg()) != bytes)
      throw std::runtime_error("File size mismatch");
  }
  void read_into(U64 pos, U64 bytes, void* out) {
    f.seekg(pos);
    f.read(static_cast<char*>(out), bytes);
  }
  const unsigned char* read(U64 pos, U64 bytes) {
    data.resize(bytes);
    read_into(pos, bytes, data.data());
    return data.data();
  }
};
#define FASTEMBEDR_HAS_CUDA 1
#include "../src/umap_pair_reader.h"

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const std::string stem = argv[1];
  const U64 n = std::stoull(argv[2]);
  GraphFile dir(stem + "tiles.u64", umap_pairs::directory_bytes(n), "");
  GraphFile packed(stem + "pairs.u64", 0, "");
  const U64 arcs = U64(packed.f.seekg(0, std::ios::end).tellg()) / 4;
  umap_pairs::Reader cpu(n, arcs, stem + "offsets.u64", packed, dir, 2e9);
  umap_pairs::Reader gpu(n, arcs, stem + "offsets.u64", packed, dir, 2e9);
  constexpr int batch = 513737;
  using Ctx = MassiveUmapCudaContext;
  auto* ctx = static_cast<Ctx*>(fastembedr_massive_umap_cuda_create(
    n, 2, batch, 200, 5, 1, 1, 1, 1, 1, 4, 0));
  if (!ctx) return 3;
  std::unique_ptr<Ctx, decltype(&fastembedr_massive_umap_cuda_destroy)>
    owner(ctx, fastembedr_massive_umap_cuda_destroy);
  std::size_t bytes = 0;
  if (fastembedr_umap_pairs_begin(ctx, gpu.cuda_capacity(), arcs,
        100e6, 0, &bytes) || bytes) return 4;
  if (fastembedr_umap_pairs_begin(ctx, gpu.cuda_capacity(), arcs,
        520e6 + 8. * n, 0, &bytes) || !bytes) return 5;
  std::size_t host = 0, device = 0;
  const double room = 900e6 - bytes - 16. * batch;
  if (fastembedr_umap_pairs_pipeline(ctx, 1, room, &host, &device)
      || host || device) return 8;
  if (fastembedr_umap_pairs_pipeline(ctx, 340e6, 1, &host, &device)
      || host || device) return 9;
  if (fastembedr_umap_pairs_pipeline(ctx, 340e6, room, &host, &device)
      || !host || host > 340e6 || !device || device > room) return 10;
  U64 held = 0;
  if (fastembedr_massive_umap_cuda_cache_begin(ctx, arcs, 800e6 + 8. * n,
      &held) != 1 || !held) return 13;
  const auto covered = gpu.pin_triangle(ctx, held, batch);
  if ((n > 65536 && arcs > 10000000 && !gpu.device_pairs()) ||
      covered >= held) return 14;
  gpu.retain_cuda(340e6, 1.5e9, stem + "pairs.u64", 4, true);
  std::cout << "Retained " << gpu.device_pairs() << " pairs on device.\n";
  if (gpu.gather_workers() > 4 || gpu.gather_workers() < 1) return 11;
  if (arcs > 10000000 && gpu.gather_workers() == 1) return 12;
  std::vector<unsigned> a(batch), b(batch), out(batch);
  for (U64 first = 0; first < arcs; first += batch) {
    const int take = std::min<U64>(batch, arcs - first);
    gpu.cuda_batch(ctx, first, take);
    cpu.read(first, take, a.data(), b.data());
    if (cudaMemcpy(out.data(), ctx->tails, 4 * take, cudaMemcpyDeviceToHost)
        || !std::equal(out.begin(), out.begin() + take, a.begin())) return 6;
    if (cudaMemcpy(out.data(), ctx->weights, 4 * take, cudaMemcpyDeviceToHost)
        || !std::equal(out.begin(), out.begin() + take, b.begin())) return 7;
  }
  std::cout << "Matched all " << arcs << " ordered IDs and weight bits.\n";
}

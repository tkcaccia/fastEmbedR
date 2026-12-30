// Compile with nvcc -std=c++17. Exercise all bit widths and a short tail.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include "../src/tsne_layout_delta.cuh"

static void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

static float bits(unsigned x) {
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

int main() {
  constexpr int rows = 16 * 33 + 1, groups = 34;
  const unsigned capacity = 33 * groups + 1;
  float2 *now, *past;
  unsigned *tmp, *wire;
  int* order;
  check(cudaMallocManaged(&order, rows * sizeof(int)));
  check(cudaMallocManaged(&now, 8 * rows));
  check(cudaMallocManaged(&past, 8 * rows));
  check(cudaMallocManaged(&tmp, 128 * groups));
  check(cudaMallocManaged(&wire, 4 * capacity));
  for (int i = 0; i < rows; ++i) {
    order[i] = rows - 1 - i;
    past[i] = make_float2(0.f, 0.f);
    const auto b = (i == rows - 1) ? 0 : i / 16;
    const unsigned w = b ? 1u << (b - 1) : 0;
    now[order[i]] = make_float2(bits(w >> 1),
      bits(0x80000000u | (w ? ((w - 1) >> 1) : 0u)));
    if (!b) now[order[i]].y = 0.f;
  }
  now[0] = make_float2(bits(0xffc01234u), bits(0x7f800000u));
  tsne_delta::measure<<<5, 256>>>(now, order, past, rows, groups,
    tmp, wire);
  check(cudaDeviceSynchronize());
  for (int i = 1; i <= groups; ++i) {
    if (i < groups && wire[i] != unsigned(i - 1))
      throw std::runtime_error("wrong bit width");
    wire[i] += wire[i - 1];
  }
  tsne_delta::pack<<<5, 256>>>(tmp, wire, groups, capacity);
  tsne_delta::unpack<<<5, 256>>>(wire, capacity, groups, rows, rows,
    reinterpret_cast<float*>(past));
  check(cudaDeviceSynchronize());
  for (int i = 0; i < rows; ++i) {
    if (std::memcmp(&past[i], &now[order[i]], sizeof(float2)))
      throw std::runtime_error("coordinate changed during transmission");
  }
  check(cudaFree(now));
  check(cudaFree(past));
  check(cudaFree(tmp));
  check(cudaFree(wire));
  check(cudaFree(order));
}

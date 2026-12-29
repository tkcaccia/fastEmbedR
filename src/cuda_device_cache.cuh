/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 */

#ifndef FASTEMBEDR_CUDA_DEVICE_CACHE_CUH
#define FASTEMBEDR_CUDA_DEVICE_CACHE_CUH

#include <cuda_runtime.h>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace fastembedr_cuda {

// Handle lifetimes follow the host thread, but a thread can switch GPUs.
template <typename T>
struct DeviceDelete {
  int device;
  void operator()(T* handle) const noexcept {
    int previous;
    // At runtime shutdown there may no longer be a valid CUDA context.
    if (cudaGetDevice(&previous) != cudaSuccess) return;
    if (previous != device && cudaSetDevice(device) != cudaSuccess) return;
    delete handle;
    if (previous != device) cudaSetDevice(previous);
  }
};

template <typename T>
T& device_cache() {
  using Handle = std::unique_ptr<T, DeviceDelete<T>>;
  static thread_local std::map<int, Handle> handles;
  int device;
  const auto status = cudaGetDevice(&device);
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("cudaGetDevice(cache): ") +
                             cudaGetErrorString(status));
  }
  auto it = handles.find(device);
  if (it == handles.end()) {
    Handle handle(new T, DeviceDelete<T>{device});
    it = handles.emplace(device, std::move(handle)).first;
  }
  return *it->second;
}

}  // namespace fastembedr_cuda

#endif

#ifndef FASTEMBEDR_EXPERIMENT_UNARY_PREFIX_CUDA_H
#define FASTEMBEDR_EXPERIMENT_UNARY_PREFIX_CUDA_H

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

#include "unary_prefix_config.hpp"

// The status word is owned and cleared by the caller. A nonzero status
// must stop consumption of the emitted row ends.
extern "C" std::size_t fastembedr_pair_unary_prefix_scratch(
    PairUnaryPrefixConfig config);
extern "C" cudaError_t fastembedr_pair_unary_prefix(
    const unsigned char* degrees, PairUnaryPrefixConfig config,
    std::uint32_t* ends, void* scratch, std::size_t scratch_bytes,
    unsigned int* status, cudaStream_t stream);

#endif

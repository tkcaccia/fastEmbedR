# Installation

[Home](../README.md) |
**Installation** |
[Bioconductor](bioconductor.md) |
[Implementation](implementation.md) |
[Examples](examples.md) |
[API](usage-api.md)

## CPU

A CPU build needs R 4.6 or later, Rcpp, faissR (including its FAISS
dependency), and the C++17 toolchain configured for that R installation.
It does not need CUDA or cuVS. In-memory CPU exact searches use faissR Flat;
larger Euclidean searches call its compiled HNSW interface. Cosine and
correlation HNSW remain package-native.

Install faissR first, following its
[installation guide](https://github.com/tkcaccia/faissR/blob/main/docs/installation.md).
The development checks use
[`25b55bc`](https://github.com/tkcaccia/faissR/commit/25b55bc08f7070ba435e1a76ea3296cdd39b9a3c),
which provides the private C++ selector and file-backed Flat interfaces.
Use this revision for a matched development installation even when an
older build has the same package version.

The required faissR release must be available in the Bioconductor software
repository or CRAN before submitting fastEmbedR to CRAN. A Bioconductor
submission under review does not yet satisfy this requirement.

```sh
FASTEMBEDR_USE_CUDA=0 \
R CMD INSTALL --preclean fastEmbedR_0.1.tar.gz
```

CPU PCA uses the BLAS linked to R. On Linux, configuration tests whether
that library is OpenBLAS and whether its single-precision SGEMM works.
When both checks pass, PCA uses it for large matrix products; otherwise
the native kernels remain in use. OpenBLAS is not
a separate fastEmbedR dependency. Inspect `pca(..., backend = "cpu")$gemm_backend`
to see which implementation ran.

## Apple Metal

On supported Apple Silicon, the package builds against Foundation, Accelerate,
Metal, Metal Performance Shaders (MPS), and MPSGraph from the Apple SDK. Use
macOS 14 or newer and a full Xcode 15 or newer installation. Intel Macs use the
CPU backend.

```sh
xcode-select -p
xcrun --sdk macosx --show-sdk-path
FASTEMBEDR_USE_CUDA=0 R CMD INSTALL --preclean fastEmbedR_0.1.tar.gz
```

## NVIDIA driver and CUDA toolkit

The NVIDIA driver and CUDA toolkit are separate components. The host driver
controls the GPU and is normally managed by the system administrator. The CUDA
toolkit supplies `nvcc`, headers, and link libraries used to build fastEmbedR.
The package never installs, removes, downgrades, or modifies the host driver.

Do not replace a working vendor driver merely to install a distribution CUDA
metapackage. Install a compatible toolkit in a separate prefix, or use a
controlled container with NVIDIA GPU passthrough. The driver must be new enough
for the toolkit/runtime used in that environment.

Package-native CUDA embedding and rSVD require:

- the CUDA runtime, cuFFT, cuBLAS, cuSOLVER, and cuRAND;
- CUB and Thrust headers from CUDA Core Compute Libraries (CCCL).

Those components are supplied by a normal CUDA toolkit installation. CUDA KNN
requires a CUDA-enabled faissR build with its FAISS GPU libraries.

RAFT/RMM provide an optional TSVD branch of the automatic CUDA PCA selector.
Package-native CUDA rSVD remains available without RAFT and uses cuBLAS,
cuSOLVER, and cuRAND from the CUDA toolkit.

## Strict CUDA installation

Keep the system compiler before CUDA or Conda compiler wrappers in `PATH` and
select the host compiler explicitly. `nvcc` may invoke this compiler.

```sh
export CUDA_HOME=/usr/local/cuda
export CCCL_HOME=/opt/cccl
export CUDAHOSTCXX=/usr/bin/g++
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:${PATH}
export FASTEMBEDR_CUDA_ARCH="89"

PACKAGE_REQUIRE_CUDA=1 \
FASTEMBEDR_USE_CUDA=1 \
R CMD INSTALL --preclean fastEmbedR_0.1.tar.gz
```

`PACKAGE_REQUIRE_CUDA=1` and its package-specific alias
`FASTEMBEDR_REQUIRE_CUDA=1` are equivalent. Strict mode runs a CUDA compile
and link test during configuration. Installation fails if the
test fails; it cannot produce a CPU fallback build. Verify that the installed
faissR build provides its CUDA backend before running a CUDA matrix workflow.

Set `FASTEMBEDR_USE_PACKED_TSNE=1` alongside the strict CUDA settings to
build the optional packed-graph t-SNE route on Linux. Install the system
`libcrypto` development files and `pkg-config` before configuring. The
route uses one CUDA device, a verified packed rank-30 graph, a file-backed
2D initializer, at least three CPU workers, and explicit RAM and VRAM caps.
The benchmark recipe and graph preparation tools are in the
[fastEmbedR companion repository](https://github.com/tkcaccia/fastEmbedR-extra).

To enable the optional RAFT TSVD branch of CUDA PCA, also set:

```sh
export RAFT_HOME=/opt/rapids
export RAPIDS_HOME=/opt/rapids
export FASTEMBEDR_USE_RAFT=1
```

Without these RAFT settings, CUDA PCA and CUDA t-SNE PCA initialization use
the package-native rSVD implementation; they do not fall back to CPU.

CUDA embedding uses the CUDA default asynchronous memory pool for large
workspaces. cuBLAS, cuSOLVER, cuRAND, RAFT, and cuFFT objects are cached within
the calling R thread where applicable. This RMM-style allocator discipline does
not add an RMM dependency; RMM remains relevant only to the optional RAFT TSVD
route described above.

## Discovery variables

The toolkit root is resolved from `CUDA_HOME`, `CUDA_PATH`, or
`CUDAToolkit_ROOT`; `NVCC` may name `nvcc` directly. For every toolkit root,
configuration searches:

```text
$CUDA_HOME/include
$CUDA_HOME/lib
$CUDA_HOME/lib64
$CUDA_HOME/targets/*/include
$CUDA_HOME/targets/*/lib
$CUDA_HOME/targets/*/lib64
```

When CUDA Core Compute Libraries (CCCL) are installed separately, set
`CCCL_HOME`. Configuration searches its root, `include`, `include/cccl`, and
the corresponding `targets/*/include` directories for CUB and Thrust.

Use `RAFT_HOME` and `RAPIDS_HOME` for external prefixes.
Configure records runtime search paths for detected CUDA and RAFT/RMM
libraries. A matching `LD_LIBRARY_PATH` may still be needed for transitive
dependencies.

`FASTEMBEDR_CUDA_CPPFLAGS` supplies CUDA preprocessor and include flags.
`FASTEMBEDR_CUDA_FLAGS` supplies general NVCC flags. Both are applied to CUDA
configure probes and package translation units, so custom toolchain settings
are validated before package compilation begins.

```sh
export LD_LIBRARY_PATH=/opt/rapids/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
```

## Verify the installed backend

```r
library(fastEmbedR)

set.seed(1)
x <- matrix(runif(2048 * 32), nrow = 2048)
knn <- precompute_knn(x, k = 15, backend = "cuda")
fit <- umap_knn(knn, backend = "cuda")
stopifnot(
    inherits(knn, "fastEmbedR_gpu_knn"),
    identical(knn$result_residency, "cuda"),
    identical(knn$device_to_host_result_copies, 0),
    !isTRUE(knn$cpu_fallback),
    identical(attr(fit, "fastEmbedR_config")$backend, "cuda")
)
```

The strict explicit request and returned backend metadata prevent a CPU result
from being accepted as CUDA evidence.

## Common failures

- `nvcc was not found`: set `CUDA_HOME` or `NVCC` to the toolkit, not the
  driver installation.
- CUDA compile/link probe failure: inspect configure output for missing CUDA
  headers or libraries and mixed target prefixes.
- faissR CUDA backend unavailable: install a CUDA-enabled faissR build with
  compatible FAISS GPU libraries and verify `faissR::faiss_gpu_available()`.
- `cudaErrorInsufficientDriver`: use a toolkit/runtime compatible with the
  installed driver; do not let the package change the driver.
- `cudaErrorNoKernelImageForDevice`: rebuild fastEmbedR and external CUDA
  libraries for the GPU compute capability.
- undefined `__nvJitLink...`: CUDA and RAPIDS libraries from different
  releases are being mixed. Correct their library search order.

See [Backend installation](installation-backends.md) for the complete build
and validation contract.

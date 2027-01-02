# Installation

[Home](../README.md) |
**Installation** |
[Implementation](implementation.md) |
[Examples](examples.md) |
[API](usage-api.md)

## Install from a source archive

fastEmbedR 0.2.0 uses faissR 0.1.3 or later for both the build headers
and the nearest-neighbor routines. The [package metadata](../DESCRIPTION)
points GitHub installers to the tested faissR revision. The CRAN release
of faissR 0.1 lacks the required interfaces.

`R CMD INSTALL` does not resolve GitHub dependencies. Before installing
a source archive, install the required version of R and Rcpp and run
the following commands in R.

```r
install.packages("remotes")
ref <- "97fb2f216389597900e22d31b7c9a8a9fcb198da"
remotes::install_github("tkcaccia/faissR", ref = ref)
stopifnot(packageVersion("faissR") >= "0.1.3")
```

Use a C++17 compiler compatible with R. Building the bundled FAISS
requires C++20. See the [faissR installation guide][faiss].

[faiss]: https://github.com/tkcaccia/faissR/blob/main/docs/installation.md

Run the following commands from the directory containing a clean
`fastEmbedR` checkout. Building the vignettes requires knitr, rmarkdown
and Pandoc. For a downloaded source archive, skip the build and set
`archive` to the path of the downloaded file.

```sh
R CMD build fastEmbedR
version=$(Rscript -e 'cat(read.dcf("fastEmbedR/DESCRIPTION")[1, "Version"])')
archive="fastEmbedR_${version}.tar.gz"
```

## CPU

```sh
FASTEMBEDR_USE_CUDA=0 R CMD INSTALL --preclean "$archive"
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
FASTEMBEDR_USE_CUDA=0 R CMD INSTALL --preclean "$archive"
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
R CMD INSTALL --preclean "$archive"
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
[fastEmbedR companion repository](https://github.com/tkcaccia/fastEmbed-extra).

### One compressed graph for CUDA UMAP

The standard CUDA build accepts a validated, file-backed Euclidean KNN
graph with 32-bit IDs. For 2D fuzzy UMAP with spectral initialization
and an in-memory layout, the package stores each pair once. The first
selected GPU computes the spectral start. With multiple GPUs, the
coordinated optimizer distributes the updates across the selected devices.
The package also uses this representation for eligible file-backed matrices.
The builder can merge tiles for up to 2,048 neighbors per row, subject
to available memory. Supply a new output and keep the input files unchanged.

```r
knn <- fastEmbedR::massive_knn_graph("knn", n_vertices = n, k = 30L)
fit <- fastEmbedR::umap(
    knn, backend = "cuda", n.cores = 8L, seed = 42L,
    storage = "file_backed", output = "layout.f32",
    checkpoint = TRUE,
    memory_limit = list(ram = 16 * 1024^3, vram = 12 * 1024^3)
)
```

The graph contains the original float32 fuzzy weights. It stores each
unordered pair once, with 16-bit coordinates within blocks of 65,536
vertices, a 64-bit block directory and 64-bit row offsets. Both CUDA
stages reconstruct the original row order in bounded buffers. Temporary
construction files and the KNN input also require storage. The function
preserves the KNN, the compressed graph and the spectral start. When
checkpointing is on, repeat the call with `resume = TRUE` to reuse a
completed graph, a saved spectral basis or a 25-epoch optimizer snapshot.
The initial construction step must complete before it can be reused.

The older A2 archive reader remains available for initialization alone
with `umap_init()`. It requires the ordered spectral build flag
`FASTEMBEDR_USE_ORDERED_SPECTRAL=1`, LZ4, libcrypto and zlib on Linux.
Full compressed fits now take KNN input directly.

### Optional RAFT TSVD for CUDA PCA

To enable this branch of CUDA PCA, also set:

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

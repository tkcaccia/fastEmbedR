# fastEmbedR

**Home** |
[Installation][installation] |
[Implementation][implementation] |
[Performance Engineering][performance-engineering] |
[Examples][examples] |
[Benchmarks][benchmarks] |
[API][api] |
[Reproducibility][reproducibility] |
[Development][development] |
[References][references] |
[Benchmark repository](https://github.com/tkcaccia/fastEmbedR-extra)

`fastEmbedR` is a native R/C++ package for fast dimensionality reduction from
nearest-neighbor graphs. UMAP records the optimizer policy and the actual
execution route. Benchmark evidence is specific to its package revision,
backend, input, and settings. The package provides:

- UMAP from KNN input;
- interpolation-based t-SNE from KNN input;
- native CPU, Apple Metal, and CUDA embedding backends where available;
- float32 input/output support with float32 native optimizer buffers;
- explicit backend and stage reporting;
- faissR neighbor search on CPU, Metal, and CUDA. Eligible GPU workflows
  can use Flat, IVF-Flat, or CAGRA.

Metal UMAP chooses its optimizer based on the dimension, graph, and storage
route. Ordinary resident 2D CSR fits can use an ordered CPU warm stage.
Compact resident 2D and wide graph fits use native Metal optimizers.
File-backed fits can use compact Metal graph handling or a streamed
Metal path with ordered CPU finishing. Inspect the stage metadata for
the route taken by a given fit.

The t-SNE implementation combines sparse perplexity affinities, two-phase
optimization, interpolation/FFT repulsion, and fixed-reference transformation
in native CPU, Metal, and CUDA kernels. The default schedule is 250
early-exaggeration and 500 normal iterations. Compact affinity support uses
`ceiling(perplexity)` non-self candidate neighbors by default. When support
and perplexity are equal, the conditional weights are uniform.

Publication benchmark scripts, dataset manifests, HPC launchers, and data
acquisition instructions are maintained separately in
[`tkcaccia/fastEmbedR-extra`](https://github.com/tkcaccia/fastEmbedR-extra).
See the [manuscript and supplement][manuscript] and the
[replication index][replication] in the companion repository. The archive
requires repository access.

Hardware evidence is reported at three distinct levels: full benchmark
validation, strict real-device smoke/correctness testing, and build-level
architectural compatibility. The older full Metal performance cohort used an
Apple M3 MacBook Pro; newer M3 Ultra development fits are reported separately
and do not inherit its validation status. CUDA architecture flags and a
successful build likewise do not constitute runtime or performance evidence
for an untested GPU. See the [hardware evidence contract][validation].

The intended analysis workflow uses `pca()`, `tsne()`, `umap()`, and
`graph_cluster()` for resident and file-backed inputs:

1. call `pca()`, `tsne()`, or `umap()` on a matrix;
2. if both embeddings must share neighbors, call `precompute_knn()` once
   and pass its result to `tsne()` and `umap()`;
3. evaluate or plot the embedding.

`graph_cluster(x)` builds a graph from a data matrix; pass a prepared graph
to reuse its edges. `landmarks`, `k`, and `vote_k` are named controls.
`summary(fit)` reports backend, devices, scope, stages, and recorded memory
without reading file-backed output. `massive_read_rows()` inspects
bounded rows of file-backed matrices and clustering results. Direct KNN
optimizers and file-stage functions remain available for controlled work;
they are grouped under advanced reference topics.

For reusable file-backed neighbors, describe the input with
`massive_matrix()` and call `precompute_knn(x, output = "knn-prefix")`.
Session defaults can be set with `options(storage = "file_backed",
memory_limit = "8GB")` alongside `options(backend = "cpu")`.
The main analysis functions also accept `storage` directly when one call
needs to override the session setting.
The file-backed result is a graph descriptor, not a resident KNN matrix;
`umap()` and `tsne()` can prepare fuzzy weights or affinities from a
file-backed matrix in one experimental full-data call. Supply a new `.f32`
output path and enough SSD space for the intermediate graph and
initialization. Full-data UMAP computes a streamed spectral start from its
fuzzy graph; full-data t-SNE uses PCA. Prepared file-backed graphs can be
reused, and their matching checkpoints support recovery. A prepared resident
UMAP graph starts a new fit; it does not resume an interrupted optimizer.

For file-backed CUDA UMAP, the spectral initializer keeps the basis on the
GPU. When the expanded graph exceeds the GPU budget and the reciprocal
pairs fit in host RAM, each GPU transfer supplies both directions of a
pair. A stable sort preserves each row's neighbor order, even across
batches. Smaller memory budgets can still use bounded graph blocks.
Spectral checkpoints store the GPU basis in its original float32 format.

The faissR method selector accounts for backend, input shape, metric,
neighbor count, requested recall tier, and the eligible storage routes.
The recall tier is a tuning target. Measured recall requires an audit over
specified queries. Reusable KNN results carry their method and selection
provenance. An unavailable backend raises an error.

## Quick Start

```r
library(fastEmbedR)

iris_data <- datasets::iris
x <- scale(as.matrix(iris_data[, 1:4]))
labels <- iris_data$Species

y_tsne <- fastEmbedR::tsne(
  x,
  perplexity = 10,
  backend = "cpu",
  n.cores = 2,
  seed = 1
)

y_umap <- fastEmbedR::umap(
  x,
  n_neighbors = 15,
  backend = "cpu",
  n.cores = 2,
  seed = 1
)

plot(y_tsne, pch = 21, bg = labels)
plot(y_umap, pch = 21, bg = labels)

# Precompute once and reuse the identical neighbors.
knn <- fastEmbedR::precompute_knn(
  x, k = 15, backend = "cpu", n.cores = 2
)
y_from_knn <- fastEmbedR::umap(knn, backend = "cpu", seed = 1)
```

Set session defaults with base R options when several calls should use the
same backend and CPU limit. Explicit function arguments still take precedence.

```r
old_options <- options(backend = "cpu", n.cores = 2L)
fit <- fastEmbedR::umap(x)
options(old_options)
```

`umap()` and `umap_knn()` use the standard fuzzy UMAP graph by default. Set
`graph_mode = "binary"` only for the explicit adjacency-only sensitivity mode.
The public UMAP API exposes neighborhood size, metric, graph mode,
preprocessing, backend, seed, output dimension, and CPU workers. The
optimizer policy resolves epochs, `min_dist`, learning rate, initialization
scale, and other settings. The returned parameters record those values.
Use [the API guide][api] for the route-specific initialization and
checkpoint controls.

When a one-call function receives a `float::float32` matrix, its returned
`layout` remains float32 to reduce host memory. Plot the embedding object
directly with `plot(fit)`; fastEmbedR decodes the compact payload for graphics
and quality metrics without changing the stored layout.

## Main Functions

| Function | Purpose |
| --- | --- |
| `pca()` | PCA on a matrix or file-backed source. |
| `tsne()` / `umap()` | 2D or 3D embeddings from a matrix or reusable KNN. Set `landmarks` for approximation. |
| `graph_cluster()` | Resident or file-backed full-graph and landmark Louvain/Leiden. |
| `massive_matrix()` | Describe a file-backed source for the same analysis functions. |
| `massive_read_rows()` | Inspect bounded matrix or cluster-result rows. |
| `precompute_knn()` | Reuse the same neighbors across embeddings. |
| `evaluate_embedding()` | Embedding quality metrics. |

### Optional Downstream Graph Utilities

Clustering is a secondary downstream facility rather than the package's
principal contribution. An embedding or KNN result can be passed to
`knn_graph()`, followed by `graph_cluster()`. Louvain and Leiden have
package-native CPU, CUDA, and Metal backends.

| Function | Purpose |
| --- | --- |
| `knn_graph()` | Compact graph from data, an embedding, or supplied neighbors. |
| `graph_cluster()` | Native Louvain or Leiden communities. |

CPU, CUDA, and Metal Louvain and Leiden support graph consensus and projection
weighting. Both use the supplied graph; projection weighting additionally
uses observation-aligned UMAP or t-SNE coordinates. No original variables
are required. For example, with precomputed neighbors `nn` and coordinates
`xy`:

```r
graph <- knn_graph(nn, k = 30, mutual = TRUE, weight = "snn",
    backend = "cpu")
consensus <- graph_cluster(graph, method = "leiden", backend = "cpu",
    resolution = c(0.05, 0.1, 0.15, 0.2),
    seed = c(1234, 2345, 3456, 4567, 5678))
projected <- graph_cluster(graph, method = "leiden", backend = "cpu",
    projection = list(layout = xy), resolution = 0.03, seed = 1234)
combined <- graph_cluster(graph, method = "leiden", backend = "cpu",
    resolution = c(0.05, 0.1, 0.15, 0.2),
    seed = c(1234, 2345, 3456, 4567, 5678),
    projection = list(layout = xy))
```

Vectors in either `resolution` or `seed` automatically trigger consensus over
all combinations. The first resolution and seed control final clustering.
Projection weighting, when supplied, follows consensus. Scalar controls and
`projection = NULL` retain ordinary clustering. Vector controls use
`n_runs = 1`; the seed vector determines consensus repeats.

Use `method = "louvain"` for Louvain. To enable small-group
postprocessing, add `small_groups = list(knn = nn, min_size = 20)` to any
call. This reassigns small communities to their nearest supplied core
neighbor and reports reassigned and unresolved rows. The procedures do not
request a fixed group count. See `?graph_cluster` for controls and metadata;
these options cannot be combined with `layout_merge`. CUDA and Metal run
clustering partitions on their devices and perform consensus edge weighting,
projection weighting, and small-group assignment on the host. CUDA community
updates are not bitwise deterministic for a
fixed seed; the result reports this in `repeatability`.

## Installation

For the development version, install the faissR revision used in package checks.
For an accelerator build, follow the backend setup in [Installation][installation]
before installing the packages.

```r
install.packages("remotes")
remotes::install_github("tkcaccia/faissR@72223c7995fa1a0ef0b74ef2ec8b2d2b14c8b1ec")
remotes::install_github("tkcaccia/fastEmbedR")
```

For a reproducible analysis, install the versioned source archive recorded in
the analysis manifest rather than the moving development branch:

```sh
FASTEMBEDR_USE_CUDA=0 \
R CMD INSTALL --preclean fastEmbedR_0.1.tar.gz
```

See [Installation][installation] for `fastEmbedR` CPU, Metal, and CUDA
embedding builds, with CUDA KNN provided by faissR.
The CPU build requires R 4.6 or later, Rcpp, faissR, and a C++17 compiler.
Accelerator libraries are optional and detected during source installation.

## License

`fastEmbedR` is distributed under the MIT license. GPL packages such as `uwot`
are used only as optional external benchmark/reference tools, not as required
runtime dependencies or vendored source. Optional adapted code and linked
libraries retain their notices under `inst/LICENSES/`. FAISS and Faiss-mlx
are historical KNN design references; Metal KNN executes in faissR.

See [Source provenance and licensing][provenance] for the
audit structure. Source-level records are maintained in
[`inst/NOTICE`][notice], [`inst/COPYRIGHTS`][copyrights], and the
machine-readable [`inst/THIRD_PARTY_DEPENDENCIES.json`][third-party].
These files distinguish adapted or vendored code from optional linked
libraries, Apple system frameworks, design references, and benchmark-only
software. Every adapted/vendored component is pinned to an upstream commit and
mapped to both package and upstream source files.

[installation]:
  https://github.com/tkcaccia/fastEmbedR/blob/main/docs/installation.md
[implementation]:
  https://github.com/tkcaccia/fastEmbedR/blob/main/docs/implementation.md
[performance-engineering]:
  https://github.com/tkcaccia/fastEmbedR/blob/main/docs/backend-performance-engineering.md
[examples]:
  https://github.com/tkcaccia/fastEmbedR/blob/main/docs/examples.md
[benchmarks]:
  https://github.com/tkcaccia/fastEmbedR/blob/main/docs/benchmarks.md
[api]:
  https://github.com/tkcaccia/fastEmbedR/blob/main/docs/usage-api.md
[reproducibility]:
  https://github.com/tkcaccia/fastEmbedR/blob/main/docs/reproducibility.md
[development]:
  https://github.com/tkcaccia/fastEmbedR/blob/main/docs/development.md
[references]:
  https://github.com/tkcaccia/fastEmbedR/blob/main/docs/references.md
[validation]:
  https://github.com/tkcaccia/fastEmbedR/blob/main/docs/backend-validation.md
[provenance]:
  https://github.com/tkcaccia/fastEmbedR/blob/main/docs/provenance-and-licensing.md
[notice]:
  https://github.com/tkcaccia/fastEmbedR/blob/main/inst/NOTICE
[copyrights]:
  https://github.com/tkcaccia/fastEmbedR/blob/main/inst/COPYRIGHTS
[third-party]:
  https://github.com/tkcaccia/fastEmbedR/blob/main/inst/THIRD_PARTY_DEPENDENCIES.json
[manuscript]:
  https://github.com/tkcaccia/fastEmbedR-extra/tree/main/manuscript/jss/outputs
[replication]:
  https://github.com/tkcaccia/fastEmbedR-extra/tree/main/manuscript/jss/replication

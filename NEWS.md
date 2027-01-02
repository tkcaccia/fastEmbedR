# fastEmbedR 0.2.0

* File-backed CUDA landmark KNN now respects a single memory limit as
  well as separate RAM and VRAM limits. Both CUDA planners use the
  smaller of the requested device budget and the available VRAM.

* Resident CUDA UMAP now relies on its memory check for graph construction.
  Eligible 2D fits reuse the graph and starting layout on the GPU. The two
  private overrides and the separate download step have been removed.

* Metal UMAP chooses its spectral initializer from the graph format
  and input precision. Three internal overrides have been removed.
  The default choices are unchanged.

* File-backed CUDA t-SNE and UMAP choose graph caches from the memory
  budget. The previous internal cache switches have been removed.

* CPU UMAP uses the graph and size rules directly. The unused internal
  pilot fits, their cache and their session options have been removed.
* UMAP shares one curve-fitting routine across CPU, CUDA and Metal.
  Each optimizer retains its established coefficients.
* File-backed CUDA t-SNE now plans ID read-ahead from the available
  memory, batch size and worker count. The choice applies to one fit
  and leaves session settings unchanged.
* File-backed CUDA KNN can divide spatial partitions among GPUs
  through faissR when full reference shards exceed the memory budget.

* File-backed CUDA t-SNE can distribute both uniform and weighted
  attraction across GPUs. Each GPU keeps the complete layout and
  gradient while storing velocities and gains for its own rows.
  A checkpoint saved after the final iteration can be finalized
  without repeating the last update.

* File-backed CUDA UMAP can stream compressed graph blocks directly into
  spectral initialization when the full graph exceeds the RAM budget.
  It reuses separate GPU and RAM caches and reports bytes streamed.

* Resident KNN readers now honor `index_base = 0L` when the first row
  never occurs as a neighbor. This prevents a shift in every neighbor ID
  in t-SNE, UMAP, graph construction and neighborhood evaluation.

* When t-SNE selects a shorter prefix of a repaired neighbor graph,
  it now tracks only the corrections retained in that prefix. If all
  corrections were dropped, eligible matrix fits check the shorter
  graph for duplicates again. Graph-only fits use the supplied prefix.
  Matrix fits and neighborhood evaluation also exclude the leading
  self-neighbor before selecting a prefix, just as graph-only fits do.

* The CPU t-SNE diagnostic now computes KL divergence in double precision
  and no longer adds a fixed offset to small probabilities. This corrects
  underestimated costs for distant neighbors. Fixed-length fits use the
  same gradients and updates as before.

* CPU t-SNE now applies the same floating-point rounding rule to cached,
  resident and streamed attractive forces. This keeps coordinates consistent
  when resuming a checkpoint with a different graph storage layout.

* Resident t-SNE now reuses the checked neighbor graph on four and
  eight CUDA devices as well as two. For 2D fits with 30 supplied
  neighbors, float32 distances and perplexity 30, this avoids checking
  the same graph a second time before optimization.

* For eligible resident two-GPU t-SNE fits with a supplied rank-30
  graph and perplexity 30, each GPU now computes complete attractive
  forces for its own rows. The devices share one FFT field. The extra
  incoming lists use more device memory, so the package checks capacity
  on both cards before selecting this route.

* Resident t-SNE checks large supplied float32 graphs in parallel within
  the CPU worker limit. Validation reports errors in column order.

* Resident KNN calls can split queries across two or four CUDA device
  pairs. The client checks that each reference partition receives every
  query once. When faissR checks the merged graph, the result reports
  recall on the final sample separately from the requested target.
  Explicit single-device searches also check the selected device.

* When a file-backed UMAP graph exceeds the cache on explicitly
  selected CUDA devices, eligible coordinated fits group reciprocal
  edges by update epoch. The optimizer can skip inactive groups
  without changing the sampling schedule or starting coordinates.

* Resident CUDA self-searches now pass the requested recall to faissR.
  On two GPUs, faissR can rerank candidates from each local NN-descent
  graph while searching the other partition. The distribution plan
  reports whether it reused local candidates.


* File-backed multi-GPU CUDA CAGRA forwards the CPU worker budget and
  separate host and device memory limits to faissR. The wrapper reports
  when the installed faissR needs an update to enforce those limits.

* File-backed CPU t-SNE can cache the symmetric rank-30 affinity graph
  in RAM for uniform 2D fits. The cache preserves neighbor order and
  records mutual edges in the IDs. It is rebuilt on restart only when
  the memory budget and remaining iterations justify it.

* File-backed 2D t-SNE on one CUDA device can use spare graph cache
  space to group incoming contributions by destination. This requires a
  full cache of outgoing rank-30 IDs with uniform weights, enough space
  for at least one third of the incoming rows, and at least 64 remaining
  iterations. The result records the number of complete incoming rows
  and their allocated storage in `reverse_rows` and `reverse_bytes`.

* Resident CPU t-SNE can merge reciprocal neighbors once when using a saved
  32-bit rank-30 graph with uniform affinities. This applies to 2D layouts
  below 64 MiB with at least 64 iterations left. The result records the
  choice in `resources$attraction_premerged`.

* Large resident 2D CUDA t-SNE fits on one GPU can gather attraction by
  row when host-supplied neighbors have uniform weights. The package
  checks device cache size, iteration count and free memory before
  building the reverse index. The result records `attraction_storage`
  as `row_gather` or `direct`. File-backed fits retain bounded storage.

* GitHub installs now select the faissR revision that merges ranked
  candidate lists across file-backed KNN partitions without sorting their
  union. This change applies to the shared rolling merge.

* Resident multi-GPU CAGRA can distribute disjoint batches of queries when
  faissR can place the same index on each card. The allocation policy and
  query counts are recorded in the KNN result. Parallel construction on
  reference shards remains the default for self-search.
* The coordinated CUDA UMAP optimizer orders edge updates, reduce-scatter,
  owner updates and all-gather on each device stream. Its per-device phase
  timings include queued work and waits. For coordinated 2D
  fuzzy UMAP with float32 neighbor distances, the package builds the
  graph on the GPUs when the estimated workspace fits. Each row's local
  bandwidth is computed once and reused for incoming and outgoing edges.
* Coordinated 2D CUDA t-SNE overlaps the global FFT grid on the first card
  with attraction on all cards. Timings can overlap. At maximum perplexity
  the affinity kernel uses the exact uniform conditional distribution.
* Resident CUDA PCA keeps reductions on the cards and returns one covariance
  matrix per device. Its CPU eigendecomposition is unchanged.

* GitHub installs with `remotes` use the tested faissR 0.1.3 revision
  for both the native headers and nearest-neighbor routines. Users of
  the 0.99.x development builds should install 0.2.0 explicitly because
  R compares version numbers numerically.
* `evaluate_embedding()` now calculates scalar rank scores at the reported
  `primary_k` even when that value is absent from `k`. Earlier scores in
  this case may need recomputation. The fitted coordinates are unchanged.
* Local quality checks respect the requested sample size. Named scores
  outside the valid rank range return `NA`. Global pair counts no longer
  overflow for samples above 46,341 rows.
* Optional reference-neighbor caches use all sampled entries for the key
  and default to the session temporary directory.
* The source build resolves R's include directory through R and skips CUDA
  compiler checks when CUDA is disabled. Unix builds generate Makevars.
* Graph publication now retires an empty work directory on Windows.
  It refuses to remove a directory that still contains files.
* Manuscript examples and historical benchmark materials have moved to
  the fastEmbed-extra companion repository.

# fastEmbedR 0.99.21

* File-backed 2D CUDA UMAP reuses space in the host graph cache for
  the next sampling dates of edges that stay on the host. This index
  supports schedules of up to 256 epochs. Other schedules use the
  existing float32 calculation on each pass.
* During setup, CPU workers validate separate row ranges and pack
  the graph cache directly from the decoded tile. Each worker keeps
  the original limits on simultaneous updates to a common neighbor.
  With the complete packed graph in RAM, spare memory can hold separate
  decode windows for the workers without increasing GPU storage.
* For eligible edges the optimizer sends the two local endpoints and
  an exact negative sample count in five bytes. The GPU can expand
  and sort the next tile while it updates the current tile. The fit
  reports the number of indexed pairs and bytes per scheduled record.

# fastEmbedR 0.99.20

* For file-backed CUDA UMAP, the optimizer can size its edge cache
  directly from compressed graph weights. It validates neighbor order
  and records update boundaries while filling the cache. This avoids
  reconstructing every directed edge twice before optimization.
* The CUDA optimizer reads consecutive row boundaries in one pass over
  the sorted edges and prefetches negative samples without changing the
  sampling schedule. It still reads the current position for every move.
* File-backed Metal UMAP uses bounded parallel graph reads and basis
  transfers for spectral initialization. When the full graph fits in
  shared memory it applies the fixed degree factors once, in a private
  copy of the weights. Streaming leaves the graph files untouched.

# fastEmbedR 0.99.19

* File-backed CUDA UMAP can send each reciprocal edge once per spectral
  product when the compressed graph fits in host memory. The GPU processes
  both directions in the original order. The fit reports the graph transfer
  volume for each product.
* CUDA spectral checkpoints now store the original float32 values.
  Existing double-precision checkpoints remain readable.
* CUDA spectral initialization computes projection and normalization
  together. Both the normalization and the final projection accumulate
  inner products in double precision.

# fastEmbedR 0.99.18

* File-backed CUDA UMAP refines scheduled graph rows in groups of eight
  when each interaction can move a coordinate by at most one unit.
  Larger early moves keep the original scheduling of short rows.
* When a resumed fit uses the CUDA edge scheduler, it rebuilds the
  graph cache before the first update. This avoids transferring the
  full directed graph for that epoch.

* File-backed 2D CUDA UMAP can retain frequently sampled edges in VRAM.
  When the cache is small, CPU workers select the remaining pairs due
  in each epoch. The GPU restores both directions and merges the selected
  pairs with the cached rows. The fit reports the transfer volume.
* The 2D resident CUDA optimizer reads the updated coordinates between
  interactions. This limits repeated moves from an outdated position,
  including on rows with many neighbors.

* Resident CPU UMAP prepares spectral products in parallel. Independent
  graph tiles can be processed together while preserving the order of
  contributions to each observation.
* File-backed CPU UMAP with synchronized updates still applies one update
  per epoch. Above 1,024 rows, the maximum step length decreases with the
  learning rate. The fit reports the phase count and step limit rule.
* CPU workers share cached reciprocal pairs more evenly. The optimizer
  skips unnecessary row lookups for pairs with no update in an epoch.

# fastEmbedR 0.1

* When the graph exceeds the CUDA cache, file-backed fuzzy UMAP can
  keep a block of reciprocal edges in GPU memory. The optimizer reads
  each stored pair in both directions, reducing repeated transfers
  within the existing memory budget.

* CUDA UMAP now reports invalid coordinates instead of replacing them
  with zeros. Inputs that overflow the optimizer's single-precision
  range are rejected. The finite coordinate bounds are unchanged.
* Synchronized resident CPU UMAP on saved graphs now applies updates in
  up to four phases per epoch. The order rotates and the movement limit
  decreases with the learning rate. The fit reports the phase count.
  File-backed CPU fits retain one synchronized update per epoch.

* The 2D Metal UMAP optimizer now checks for simultaneous updates
  from frequently sampled links as well as high vertex degree. It
  protects affected vertices from stale updates in resident and
  file-backed fits and reports their count in `metal_guarded_vertices`.
* Resident CPU UMAP on a saved graph now batches spectral products
  within the memory budget. It preserves the summation order for each
  basis column. The fit reports the number of product columns used in
  `resources$resident_spectral_product_columns`.

* The single-GPU CUDA optimizer for file-backed fuzzy UMAP can now
  prepare the next compressed graph tile while the GPU processes the
  current one. It uses the configured CPU worker limit and reserves two
  transfer buffers only when the RAM and VRAM budgets allow. The result
  reports the worker count and buffer sizes. Graph order and epoch
  schedules are unchanged. GPU activity can overlap host processing, so
  use elapsed time to compare fits. Step timers include host waits.
* The single-GPU, file-backed CUDA UMAP optimizer now limits
  simultaneous updates from highly connected rows in its signed 32-bit
  CSR path. Within each batch, rows with at least 256 maximum-weight
  edges use one warp of 32 threads. The order of updates changes. Edge
  weights, sampling periods and the number of epochs stay the same.
* File-backed 2D fuzzy UMAP on one CUDA GPU automatically shares one
  lossless paired graph between spectral initialization and optimization
  for eligible Euclidean KNN inputs. Existing matrix fits and saved KNN
  inputs use the same builder. The host and device caches respect the
  requested workspace budgets. The result reports graph storage.
* Remove the `spectral_compression` argument from UMAP calls. Pass a
  saved KNN directly to `umap()` for a full fit. Use `umap_init()` with
  an existing A2 archive to initialize a layout. Existing prepared CSR
  graphs still work with supplied coordinates.

* Support row counts beyond the signed 32-bit limit on selected
  file-backed routes. Keep 32-bit graph IDs where they fit, with
  independent checked counts and offsets. Use faissR for sharded CUDA
  CAGRA, accept prepared CUDA UMAP graphs with supplied coordinates,
  and route eligible 2D CUDA t-SNE at k = perplexity = 30 to packed
  graph processing. Record the stored index width and native route.

* Vectorize negative forces in synchronized resident CPU UMAP on eligible
  x86-64 builds with AVX2. The graph, update order, and fixed-point
  accumulation are unchanged. Fit resources identify the kernel used.

* Add an opt-in Linux CUDA build for file-backed 2D t-SNE with an audited,
  losslessly packed rank-30 graph. The optimizer keeps the FP32 layout on
  the GPU and groups gradient tiles within the RAM and VRAM limits.

* Introduced read-ahead for saved rank-30 t-SNE neighbor IDs on a single
  CUDA device. Fit metadata reports streamed bytes, read requests and wait
  times. Version 0.2.0 selects read-ahead automatically.

* Eligible automatic file-backed GPU KNN calls now use faissR's
  direct-file CUDA CAGRA routing or Metal tiled NN-descent. Results
  identify the CUDA route or the Metal builder and report its stage timings.

* Build file-backed UMAP fuzzy graphs in bounded row blocks and compute
  memberships with the requested CPU worker limit. CUDA keeps the spectral
  basis on the device and overlaps graph uploads with multiplication.
  Checkpointed CUDA UMAP resumes initialization from the last saved basis.
* File-backed 2D t-SNE can consume a saved KNN graph directly on one CUDA
  or Metal device at `perplexity = 30` and `k = 30`, using supplied
  file-backed initial coordinates. Wider support uses weighted affinities.
  Single-device CUDA can reuse symmetric weighted affinities across
  iterations when the compressed graph fits the RAM and VRAM budgets.

* Single-device file-backed CUDA t-SNE and UMAP cache a CSR prefix within
  the device budget and stream the remaining rows. t-SNE validates edges
  during CUDA attraction. The fits report cached edges and upload bytes.
* File-backed CUDA UMAP performs spectral graph multiplication on CUDA,
  including when the graph needs streaming. The basis transfer workspace
  is bounded independently of the size of the input.
* Where faissR has the compact CUDA CAGRA build, automatic file-backed KNN
  uses CAGRA NN-descent, in-place candidate sorting and original-float32
  reranking for supported shapes. Both GPU workflows accept independent
  RAM and VRAM limits.

* Exact file-backed CUDA KNN on the current device accepts `n.cores`
  as an upper limit. The graph reports its one effective CPU worker.

- Reference-sharded CUDA CAGRA self-search now prefers 4,096-query batches
  and overlaps CPU merging with GPU search in memory and for file-backed
  input when the available memory admits the additional buffers.

* Accept float32 input directly in coordinated resident CUDA PCA.
  Report stage timings and completed shard rows for coordinated resident
  PCA and score projection for file-backed CUDA PCA.

* Introduced CUDA fuzzy graph construction and graph reuse for coordinated
  resident 2D UMAP. Version 0.2.0 selects these features automatically and
  includes optimizer arrays and caching in the device budget.

* Use faissR's automatic CUDA CAGRA planning in t-SNE, UMAP, and
  `precompute_knn()`, including file-backed `.fbin` references. Report an
  explicit capacity error when the resident index cannot fit.

* Honor the private `faissR.knn.report_recall_miss` option for KNN
  benchmarking. Valid graphs can be retained after a recall miss, with
  the selected target and actual audit result recorded separately.
* Added planning based on available GPU memory for file-backed CUDA KNN.

* Select faissR's capacity-checked native Metal IVF route for file-backed
  KNN when its host and device budgets fit. Otherwise use the existing
  bounded exact Metal search. Record the actual route and recall audit.

* Project tall resident Metal PCA scores from contiguous column-major
  float32 blocks, avoiding the row-major packing step. Keep the
  file-backed row-major projection route unchanged.

* Admit explicit `storage = "resident"` file-matrix inputs for the four
  public analysis entry points only when float32 materialization fits
  the requested memory limit and available RAM. Keep that admission
  budget separate from embedding output controls.

* Use bounded float32 covariance and score projection for resident
  PCA shapes that exceed R's signed-32-bit matrix-product limit.
  CPU projection reports the effective worker count; the Metal route
  reports observed native allocation. Both routes completed guarded
  PCA fits of the real 100M-row Deep1B subset on Silvano's Mac.

* Use a 128-point FFT grid for resident CPU 3D t-SNE fits with at
  least 100,000 rows. Skip the pairwise near-field correction only
  while the smoothing cutoff has a bounded small error, retaining
  exact correction at larger cutoffs. Exact-force and large-grid
  regressions cover the new route; the 2D and Metal optimizers are
  unchanged.

* Resident CPU PCA now honors explicit `n.cores` requests on moderate-width
  inputs. Automatic thread selection retains the small-task cap. This also
  corrects the effective-core metadata used by CPU scaling benchmarks.

* CPU UMAP now accepts up to 32 requested workers for resident 2D and 3D
  fits. Native stages choose fewer workers for small workloads; the
  concurrent 3D optimizer is enabled on graphs with at least 10,000 rows.
  The reported effective count is the configured maximum, not a count
  measured separately for every stage. Concurrent atomic updates can
  change the exact coordinates between otherwise identical runs.

* Simplify the public file-backed reader API: `massive_read_rows()` now
  reads bounded matrix rows, full-graph cluster labels, and landmark
  membership with confidence. The four result-specific readers are
  internal; replace calls to `massive_read_louvain_rows()`,
  `massive_read_leiden_rows()`, or
  `massive_read_cluster_rows()` with `massive_read_rows()`.
  This reduces exported functions from 59 to 55 without removing the
  underlying readers or result types. The site and vignettes now lead
  with the integrated analysis functions and group direct stages as
  advanced controls.

* Stage an experimental `massive_cluster(gpu_storage = "stream")` path for
  multi-GPU, file-backed, multilevel Louvain and Leiden. It bounds GPU edge
  batches, keeps graph and partition state on host storage, and independently
  audits modularity. Leiden refinement and graph contraction run on CPU;
  CUDA device correctness and quality remain unqualified.

* Resident full t-SNE now accepts `affinity_k` to choose a wider affinity
  neighborhood, including conventional `ceiling(3 * perplexity)` support.
  `tsne_knn()` and `prepare_tsne_knn()` accept the same width through
  `n_neighbors`; compact support remains the default. Results report the
  selected width and affinity policy.

* Out-of-core `pca()` now accepts a matching file-backed `xtest` and writes
  projected scores to `.test.f32` on the requested CPU, CUDA, or Metal
  backend. For two or three components, `tsne_init = TRUE` writes bounded
  `.init.f32` coordinates for full-graph t-SNE. `massive_open_pca()` verifies
  both outputs, and `massive_pca_tsne_init()` can regenerate initialization
  from a completed fit after interruption.

* Fix supplied KNN validation in `umap(data, nn = ...)`: reject row-count
  mismatches, honor explicit host `n_neighbors`, and reject insufficient
  neighbor support. With `n_neighbors = NULL`, use all supplied non-self
  neighbors. Require an exact width match for GPU-resident supplied KNN.
  Report the effective neighborhood size consistently.

* Report landmark reference-stage memory ratios and query-to-reference KNN
  payload estimates separately from timing. These estimates distinguish
  optimizer memory reduction from total peak RSS.
* Reduce CUDA setup and transfer costs with the CUDA asynchronous default
  memory pool, thread-local CUDA library handles, cached cuFFT plans, and CUDA
  Graph execution. One-call CUDA t-SNE now reuses the feature matrix retained
  for KNN as device-resident PCA input instead of uploading a second copy.
* Use package-native exhaustive float32 CPU KNN below 5,000 observations and
  HNSW otherwise. The exact route supports Euclidean, cosine, and correlation
  distances, deterministic multithreaded top-k selection, and
  query-to-reference search without linking FAISS or importing faissR.
* Remove the generic `embed_knn()` dispatcher, API/capability inventory
  helpers, KNN print method, backend setter/getter, and staged landmark fitter.
  Use `tsne_knn()` or `umap_knn()` explicitly and configure session defaults
  with `options(backend = ..., n.cores = ...)`.
* Remove `tsne_pca_init()`. Use `pca(..., tsne_init = TRUE)$tsne_init` so one
  PCA call returns both the ordinary fit and the t-SNE-ready initialization.
* Remove the `inner_product` KNN metric and its CUDA-specific implementation.
  The supported distance metrics are Euclidean, cosine, and correlation.
* Integrate landmark workflows into `tsne()` and `umap()`. Landmarking is off
  by default and is enabled with a fraction, count, or explicit row indices in
  the `landmarks` argument; the separate landmark wrappers are removed.
* Removed unused internal PCA aliases and the obsolete host-returning RAFT
  TSVD entry point. Repository rules and CI now reject oversized R functions,
  long authored lines, hidden fallbacks, and caller-free routes.
* Clarified the installation tiers in `SystemRequirements`. CPU builds need
  only the R C++17 toolchain; Apple frameworks come from the Apple SDK; CUDA
  embedding and native rSVD use the CUDA toolkit, while cuVS and RAFT/RMM are
  separate optional capabilities.
* Removed the optional FAISS GPU linkage and exact-search branch. CUDA exact
  and IVF-Flat KNN now use one direct RAPIDS cuVS implementation.
* Removed the accidental RAFT compile-time gate from package-native CUDA rSVD
  and device-resident t-SNE PCA initialization. RAFT remains optional and is
  used only when its TSVD route is available and selected.
* CUDA configuration now uses the vendored DLPack C ABI header for cuVS
  probes instead of requiring a duplicate external DLPack installation.

- Prepare the package for CRAN submission with a portable CPU build and
  optional Metal and CUDA capabilities.
- Remove the `Biobase` dependency and its vignette-only expression-data
  example. The package accepts ordinary matrices and does not require a
  Bioconductor runtime package.
- Remove Bioconductor-specific classification fields from `DESCRIPTION`.
- Use the same automatic t-SNE update-norm limit on CPU, Metal, and CUDA.
  This removes a Metal-only clipping policy that could impair long-run
  convergence, and adds an exact-objective regression test for sustained
  FFT-grid optimization.
- Apply `FASTEMBEDR_CUDA_FLAGS` consistently to CUDA toolkit and RAPIDS RAFT
  configure probes as well as package translation units. This supports custom
  CCCL and CUDA toolchain include layouts without weakening strict detection.
- Add native float32 CUDA rSVD adapted from the permissively licensed fastPLS
  implementation. CUDA PCA and t-SNE initialization now select rSVD for
  sufficiently wide, low-rank matrices and RAFT TSVD otherwise.
- Use package-native float32 block-subspace rSVD for Metal PCA and t-SNE
  initialization, with MPS matrix products and rank-aware power iterations.
- Report the PCA method actually selected by GPU-resident CUDA t-SNE while
  retaining the requested automatic policy as separate metadata.

# fastEmbedR 0.99.17

- Regenerate the complete reference manual from authoritative roxygen source
  and restore the public help topics for `fastEmbedR_api()`, `umap()`,
  `prepare_umap_knn()`, and `tsne_knn()` after the R-source refactor.
- Document S3 print and plot methods, float32 return behavior, landmark
  preprocessing defaults, and stage-specific CPU thread handling.
- Retain `Biobase` as the package's explicit Bioconductor dependency and use
  its bundled expression example in the vignette. Fix vignette navigation and
  backend guidance.

# fastEmbedR 0.99.16

- Add `Biobase` as a genuine Bioconductor dependency and exercise
  PCA, t-SNE, and fuzzy UMAP in the executable vignette using the bundled
  `sample.ExpressionSet` expression dataset. The example uses namespaced
  access and does not add a `SingleCellExperiment` dependency.

# fastEmbedR 0.99.15

- List Stefano Cacciatore as the sole package author and maintainer.
- Clarify the build contract: CPU installation needs only C++17 and Rcpp;
  Apple accelerator frameworks are supplied by the Apple SDK; cuVS is linked
  only by CUDA nearest-neighbor builds; and RAFT/RMM are needed only when
  optional CUDA TSVD initialization is enabled. The package-native CPU HNSW
  and Metal exact/IVF-Flat implementations do not link FAISS.

# fastEmbedR 0.99.14

- Clarify in the README and introductory vignette that the Iris example uses
  the dataset supplied by R's `datasets` package; fastEmbedR does not bundle
  that dataset.

# fastEmbedR 0.99.13

- Rename the canonical public interpolation-based t-SNE API to `tsne()`,
  `tsne_knn()`, `landmark_tsne()`, and `transform_tsne()`. Related prepared-KNN
  helpers now use `prepare_tsne_knn()` and `tsne_init`; result method tags and
  benchmark IDs use `tsne` consistently. Compiled implementation symbols
  remain private.
- Apply the Bioconductor four-space source style across R, namespace, manual,
  and vignette sources; wrap all checked lines to 80 columns; and replace
  constructed `paste0()` condition messages with direct `sprintf()` signals.
- Split the embedded Metal shader into adjacent C++ raw-string literals to
  remain within portable compiler literal-size limits without changing the
  compiled Metal source.

# fastEmbedR 0.99.12

- Build one canonical source tarball on Linux and check that identical archive
  on Linux, macOS, and Windows. This preserves the executable mode of the
  package `configure` script and matches the source-package boundary used by
  Bioconductor and r-universe.

# fastEmbedR 0.99.11

- Keep `R CMD check --as-cran` in the cross-platform CI matrix while disabling
  only its remote incoming lookup. This prevents transient Bioconductor index
  outages from being reported as package warnings; package installation,
  examples, tests, and local incoming checks remain enabled.

# fastEmbedR 0.99.10

- Make CUDA and Metal device-name capability probes handle failed system
  queries explicitly without suppressing warnings. Add regression coverage for
  unavailable and failing query commands.
- Record the maintainer's verified ORCID in `Authors@R` and document the
  disposition of BiocCheck's assay-view and dependency recommendations.
- Ensure the canonical installed API example is included in clean source
  archives and exercised by package tests.

# fastEmbedR 0.99.9

- Classify the package under the Bioconductor `Infrastructure` view. The core
  CPU implementation deliberately remains independent of other Bioconductor
  software packages; no artificial runtime dependency is introduced merely to
  suppress a submission check.

# fastEmbedR 0.99.8

- Make `n_components = 3L` operational for CPU UMAP and openTSNE. Non-2D UMAP
  now uses the float32-compatible dimension-generic CSR optimizer, and non-2D
  openTSNE resolves to exact repulsion. Metal and CUDA requests remain
  explicitly limited to two output dimensions and never fall back to CPU.
- Add a source-level provenance and licensing audit: exact upstream commits,
  adapted and vendored file mappings, SPDX source headers, complete required
  license copies, linked-versus-redistributed dependency boundaries, and a
  machine-readable `inst/THIRD_PARTY_DEPENDENCIES.json` inventory validated by
  `tools/check_provenance_inventory.R`. Remove the unused cuML build switch;
  CUDA PCA links RAFT TSVD directly.
- Document the public parameter philosophy explicitly. t-SNE exposes its
  principal scientific controls, whereas UMAP retains one package-owned,
  backend-validated optimizer policy and reports every resolved choice in the
  returned metadata. The manuals and vignettes now distinguish exposed,
  reusable, internal, and approximation controls and state that fastEmbedR is
  not a drop-in API for arbitrary UMAP hyperparameter sweeps.
- Use compact t-SNE affinity support consistently: `tsne()` supplies
  `ceiling(perplexity)` non-self neighbors to the Gaussian bandwidth search.
  Matrix, KNN-input, landmark, and transformation workflows record the actual
  support width and support-to-perplexity ratio.
- Add an independent float64 t-SNE reference harness and commit-bound CPU,
  Metal, and CUDA numerical gates for exact attractive/repulsive forces,
  finite-difference gradients, FFT-grid convergence, identical-state first
  steps, common-affinity KL trajectories, support-width sweeps, and
  pathological inputs. Equal-distance rows now resolve explicitly to their
  mathematically correct uniform conditional distribution instead of allowing
  the bandwidth precision to become nonfinite.
- Align CUDA openTSNE adaptive-gain sign handling with the CPU and Metal
  implementations, including the zero-update first iteration. Explicit CUDA
  FFT-grid overrides now also accept the 32- and 64-cell diagnostic grids used
  by the cross-backend numerical tests.
- Make custom NVCC compilation inherit `R CMD config --cppflags`, so CUDA builds
  find R headers on distributions where the configured include directory is
  outside `R_HOME/include` (for example, Debian and Ubuntu).

# fastEmbedR 0.99.7

- Split KNN-input UMAP and openTSNE orchestration into dedicated policy,
  initialization, graph or affinity, backend-dispatch, optimizer, and result
  assembly helpers. This is a behavior-preserving maintainability change;
  nonlocal assignments and scattered warning suppression were removed.

# fastEmbedR 0.99.6

- Add commit-bound real-hardware CI for CPU, Metal, and CUDA. The self-hosted
  accelerator jobs reject backend fallback, run the installed-package test
  suite and native smoke benchmarks, and archive hardware metadata plus
  SHA-256 identities for source, binary, layouts, and logs.
- Export `fastEmbedR_capabilities()` as the stable public interface for native
  KNN, embedding, and clustering capability diagnostics. Public documentation
  no longer recommends the internal `backend_info()` helper.
- Route public CUDA PCA and embedding `pca_dims` preprocessing through native
  RAPIDS RAFT TSVD. Float32 input no longer materializes an intermediate R
  double matrix, scores and loadings preserve float32 storage, and unavailable
  CUDA PCA now fails explicitly instead of falling back to CPU.

# fastEmbedR 0.99.5

- Update native Metal compile options for compatibility with current macOS and
  Xcode toolchains.

# fastEmbedR 0.99.4

- Clear R's automatically injected Objective-C runtime library on Windows,
  where fastEmbedR compiles only the portable Metal stub sources.

# fastEmbedR 0.99.3

- Request Metal Shading Language 3.x explicitly for native KNN and graph
  clustering kernels that use floating-point atomics.
- Prevent non-Metal Windows builds from inheriting an Objective-C runtime link
  dependency from packaged Objective-C++ sources.

# fastEmbedR 0.99.2

- Standardizes backend selection across public backend-capable functions.
  Omitted `backend` arguments consult `options(fastEmbedR.backend)`, then
  `FASTEMBEDR_BACKEND`, before defaulting to CPU. Explicit function arguments
  always take precedence, and unavailable GPU backends fail without fallback.
- Adds `fastEmbedR_backend()` as the package-specific session backend
  setter/getter and applies the same configuration contract to
  `transform_tsne()`.

# fastEmbedR 0.99.1

- Adds a session-wide backend selector through `fastEmbedR_backend()`,
  `options(fastEmbedR.backend = ...)`, and `FASTEMBEDR_BACKEND`. Explicit
  function arguments retain precedence and CPU remains the default.
- Moves publication benchmark and validation workflows to the separate
  `fastEmbed-extra` repository, together with dataset acquisition and
  restricted-data instructions. Raw benchmark data and manuscript files are
  not distributed in either GitHub repository.
- Reduces the vignette-enabled source archive to approximately 1 MB by
  excluding benchmark, manuscript, container, and generated-result artifacts.
- Updates GitHub Pages and checkout workflows to Node 24-compatible action
  releases.

# fastEmbedR 0.99.0

- Makes the standard fuzzy UMAP graph the default for `umap()`, `umap_knn()`,
  UMAP initialization, and landmark UMAP. Binary weighting remains available
  only as the explicit `graph_mode = "binary"` sensitivity mode.
- Standardizes CPU parallelism controls on the public argument `n.cores`.
  Low-level `n_threads` names are now private implementation details; existing
  user scripts should replace `n_threads =` with `n.cores =`.
- Provides native UMAP and openTSNE-style optimizers for CPU, Apple Metal, and
  optional CUDA builds, with explicit backend reporting and no silent GPU to
  CPU fallback.
- Adds package-native Louvain and Leiden clustering for CPU, CUDA, and Metal.
  Accelerator local-moving and refinement phases use float32 compressed sparse
  row graphs and atomic community updates; package-owned C++ performs label
  compaction and graph coarsening between levels. No cuGraph source, library,
  Python module, or runtime symbol is required. Unsupported accelerator
  requests fail explicitly.
- Adds package-native float32 CPU HNSW, Apple Metal exact/recall-tuned
  IVF-Flat, and direct RAPIDS cuVS CUDA exact/IVF-Flat for one-call embeddings.
  CUDA results remain device-resident through graph or affinity construction
  and optimization; no faissR or CPU fallback is used.
- Distils the CUDA KNN adapter from the MIT-licensed faissR implementation into
  fastEmbedR. Exact and approximate search call the installed Apache-2.0 cuVS
  C API. The package strips
  self-neighbours and packs int32/float32 output on device, and bounds IVF raw
  search storage to 32,768-query batches. `umap_knn()` and `opentsne_knn()`
  continue to accept reusable KNN results from any compatible provider.
- Validates CUDA IVF tuning against an exact cuVS pilot of evenly spaced rows
  and expands `nprobe` until the requested recall tier is reached; a failed
  target is never silently reported as tuned.
- Speeds the native Metal IVF path with a two-stage GPU search: a
  128-dimensional projected list scan builds an adaptive 288/384/512-candidate
  shortlist, followed by exact full-dimensional reranking. A four-stratum
  deterministic pilot selects both shortlist size and `nprobe`; direct
  reranking remains an internal safety fallback.
- Adds float32 input and output handling. Native graph weights, affinities,
  layouts, gradients, and optimizer buffers use float32; a double layout is
  returned only when the input was double.
- Replaces the R-orchestrated CPU and Metal RSVD initialization paths with
  package-native float32 implementations. CPU centers once into contiguous
  float32 storage, uses blocked SGEMM/subspace products, and retains only skinny
  QR and projected-SVD work at the ordinary R numerical boundary. Metal keeps
  the centered input, basis, projected block, loadings, and scores in one
  resident MPS workspace. Public CUDA `pca()` uses fastEmbedR's native RSVD;
  resident CUDA openTSNE initialization uses RAPIDS RAFT TSVD.
- Removes the optional fastPLS PCA delegation and `Enhances` dependency.
  CPU, Metal, and CUDA PCA ownership is now explicit and invariant to the
  packages installed in the user's library.
- Batches four openTSNE iterations per Metal command buffer, reducing command
  submission overhead without changing the optimization objective or schedule.
- Avoids allocating and uploading the padded `epochs_per_sample` buffer for
  the default Metal UMAP sampler, which does not read that schedule. The graph,
  edge sampling, random stream, and optimizer updates are unchanged.
- Corrects a race in a legacy multithreaded CPU UMAP optimizer path by using
  atomic coordinate updates.
- Replaces the former approximate structure score with the standard
  trustworthiness and continuity definitions, adds exact sampled neighbour-rank
  metrics, and samples before quadratic work to bound evaluation memory.
- Makes evaluation cache keys data-aware and removes self neighbours by row
  identity rather than assuming that self is always the first KNN column.
- Correctly decodes `float::float32` layouts before plotting and scoring.
- Preserves the caller's R random-number-generator state in seeded sampling,
  initialization, landmark selection, and evaluation helpers.
- Strengthens installed-package tests so optional CUDA tests skip individually
  while CPU, Metal, float32, and backend-contract tests continue to run.

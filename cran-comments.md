# fastEmbedR 0.99.22 release checks

## Dependency required before submission

The CRAN source index on 22 December 2026 listed faissR 0.1.
fastEmbedR requires faissR 0.1.3 or later in Imports and LinkingTo.
The 0.1 header lacks the selector, the Metal file index build and
search entry points, and the multi-GPU CAGRA entry point used by
`src/faissr_hnsw_bridge.cpp`. The local checks use faissR 0.1.3 from
[GitHub][faiss]. This installation can pass a local package check even
when the published dependency is too old.

Before submitting, check the [published version][cran], then install it
in a clean library and repeat the [source checks][checks]. Verify the
Linux, macOS and Windows results for the exact revision to be submitted.
Replace these preparation notes with the final submission record.

```r
db <- available.packages(repos = "https://cloud.r-project.org", type = "source")
stopifnot(package_version(db["faissR", "Version"]) >= "0.1.3")
```

## Preparation check

`R CMD check --as-cran` on Linux with two cores completed with 0 errors,
0 warnings and 1 note for a new submission. Both vignettes rebuilt and
both HTML and PDF manual checks passed. The testthat summary was 5,871
passed assertions and 198 skipped tests. The separate CPU UMAP memory
check passed. These results use the GitHub dependency described above.

## Local environment

- Ubuntu 22.04, x86-64, R 4.6.0, GCC 11.4, C++17.
- CPU build with optional CUDA disabled. The build uses the registered
  faissR routines and its installed header. faissR supplies FAISS.
- The source archive includes both vignettes, small offline examples and
  the test suite. Publication workloads live in [fastEmbed-extra][extra].
- The Linux check cannot validate Metal, CUDA, Windows or Apple toolchains.
  Separate hardware tests are required for accelerator claims.

[faiss]: https://github.com/tkcaccia/faissR/commit/72223c7995fa1a0ef0b74ef2ec8b2d2b14c8b1ec
[cran]: https://cran.r-project.org/package=faissR
[checks]: CONTRIBUTING.md
[extra]: https://github.com/tkcaccia/fastEmbed-extra

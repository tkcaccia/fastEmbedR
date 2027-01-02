# fastEmbedR 0.2.0 release checks

## Dependency required before submission

The CRAN source index on 2 January 2027 listed faissR 0.1.
fastEmbedR requires faissR 0.1.3 or later in Imports and LinkingTo.
The 0.1 header lacks the selector, the Metal file index build and
search entry points, and the multi-GPU CAGRA entry point used by
`src/faissr_hnsw_bridge.cpp`. The local checks use faissR 0.1.3 from
[GitHub][faiss]. This installation can pass a local package check even
when the published dependency is too old.

Before submitting, check the [published version][cran]. Once it meets
the version requirement, remove the development `Remotes` field from
`DESCRIPTION` and install faissR from CRAN in a clean library.
Keep both minimum version requirements. Before submission, check the built
archive with `Rscript tools/check_source_archive.R fastEmbedR_0.2.0.tar.gz --cran`.
This rejects a remaining development dependency. Repeat the [source checks][checks]
without any GitHub dependency overrides. Verify the Linux, macOS and
Windows results for the exact revision to be submitted.
Replace these preparation notes with the final submission record.

```r
db <- available.packages(repos = "https://cloud.r-project.org", type = "source")
stopifnot(package_version(db["faissR", "Version"]) >= "0.1.3")
```

## Preparation check

The Linux preparation check uses a clean package library and the pinned
faissR 0.1.3 revision. It includes examples, the package tests, both
vignettes and the reference manuals in HTML and PDF. The offline check
omits the incoming checks that access CRAN. The development dependency
still requires verification against the published CRAN package before
submission.

## Local environment

- Ubuntu 22.04, x86-64, R 4.6.0, GCC 11.4, C++17.
- CPU build with optional CUDA disabled. The build uses the registered
  faissR routines and its installed header. faissR supplies FAISS.
- The source archive includes both vignettes, small offline examples and
  the test suite. Publication workloads live in [fastEmbed-extra][extra].
- The Linux check cannot validate Metal, CUDA, Windows or Apple toolchains.
  Separate hardware tests are required for accelerator claims.

[faiss]: https://github.com/tkcaccia/faissR/commit/97fb2f216389597900e22d31b7c9a8a9fcb198da
[cran]: https://cran.r-project.org/package=faissR
[checks]: CONTRIBUTING.md
[extra]: https://github.com/tkcaccia/fastEmbed-extra

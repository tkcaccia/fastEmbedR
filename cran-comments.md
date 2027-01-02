# fastEmbedR 0.2.0 release checks

## Dependency required before submission

The CRAN source index on 22 December 2026 listed faissR 0.1.
fastEmbedR requires faissR 0.1.3 or later in Imports and LinkingTo.
The 0.1 header lacks the selector, the Metal file index build and
search entry points, and the multi-GPU CAGRA entry point used by
`src/faissr_hnsw_bridge.cpp`. The local checks use faissR 0.1.3 from
[GitHub][faiss]. This installation can pass a local package check even
when the published dependency is too old.

Before submitting, check the [published version][cran]. Once it meets
the version requirement, remove the development `Remotes` field from
`DESCRIPTION` and install faissR from CRAN in a clean library.
Keep both minimum version requirements. Repeat the [source checks][checks]
without any GitHub dependency overrides. Verify the Linux, macOS and
Windows results for the exact revision to be submitted.
Replace these preparation notes with the final submission record.

```r
db <- available.packages(repos = "https://cloud.r-project.org", type = "source")
stopifnot(package_version(db["faissR", "Version"]) >= "0.1.3")
```

## Preparation check

The checks below used [faissR before the merge update][checked].
On Linux, `R CMD check --as-cran` completed with 0 errors, 0 warnings
and 1 note. The note covers the new submission and the development
`Remotes` field. This field lets `remotes` and `pak` install the same
faissR revision locally and in GitHub Actions. Both vignettes rebuilt
and the HTML and PDF manuals passed their checks.

On 22 December 2026, the Linux CPU tests for fastEmbedR 0.2 recorded
5,871 passing assertions and 198 skips, with no failures or warnings.
The separate CPU UMAP memory check passed. All five dependency setup
steps resolved faissR 0.1.3 in a clean Linux dependency check.

## Local environment

- Ubuntu 22.04, x86-64, R 4.6.0, GCC 11.4, C++17.
- CPU build with optional CUDA disabled. The build uses the registered
  faissR routines and its installed header. faissR supplies FAISS.
- The source archive includes both vignettes, small offline examples and
  the test suite. Publication workloads live in [fastEmbed-extra][extra].
- The Linux check cannot validate Metal, CUDA, Windows or Apple toolchains.
  Separate hardware tests are required for accelerator claims.

[faiss]: https://github.com/tkcaccia/faissR/commit/8280addd7af43f1448f82ab49598f71389da3a95
[cran]: https://cran.r-project.org/package=faissR
[checks]: CONTRIBUTING.md
[extra]: https://github.com/tkcaccia/fastEmbed-extra

[checked]: https://github.com/tkcaccia/faissR/commit/d3b3a0dd4d4251682eaf79233c7a89254ed7a1ed

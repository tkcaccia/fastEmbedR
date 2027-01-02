# Real-Hardware Evidence

Strict hardware smoke/correctness evidence is produced by
`.github/workflows/hardware-validation.yaml`.
CPU, Metal, and CUDA each produce a separate artifact bound to the exact Git
commit in the artifact name and in `identity.csv`.

These artifacts demonstrate execution and numerical/backend identity on the
named device. They are not full scientific performance benchmarks. A full
benchmark claim additionally requires the release-locked dataset suite,
repetitions, memory and quality measurements, and manifests from the separate
benchmark repository. A compiled architecture that has not executed the
workflow is only a build-level compatibility target.

Every accepted artifact contains:

- `git-commit.txt` and an empty `git-status.txt`;
- `identity.csv` with SHA-256 hashes of the Git archive, source package, and
  installed `fastEmbedR` shared library. The same record identifies the
  `faissR` version, loaded library and native interface header by digest.
  Its Git revision is recorded when the installer supplies one. A missing
  revision is reported as `NA` and cannot establish a source match.
- `SHA256SUMS` covering every retained evidence file;
- `hardware.txt`, `sessionInfo.txt`, and `validation-request.csv`;
- `evidence-scope.csv`, which labels the artifact as strict hardware
  smoke/correctness evidence rather than a performance benchmark;
- build and installation logs;
- the complete installed-package test log;
- `hardware-benchmark.csv` for PCA, KNN, UMAP, t-SNE, and Leiden; and
- `validation-results.rds` containing the layouts and clustering membership.

An artifact is accepted only when all public operations record the requested
backend and the complete test suite succeeds. An unavailable accelerator,
silent CPU fallback, dirty checkout, test failure, or backend identity mismatch
fails the job.

GitHub retains hardware artifacts for 90 days. Keep original logs in a
private archive indexed by commit and backend. Verify each evidence folder
with `sha256sum -c SHA256SUMS` on Linux or `shasum -a 256 -c SHA256SUMS`
on macOS. Publish only the reviewed aggregate results and the commands
needed to reproduce them in `fastEmbed-extra`. Installation logs can contain
machine-specific paths.

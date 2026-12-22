# fastEmbedR documentation

## Using the package

- [Install from source](installation.md) and
  [configure optional accelerators](installation-backends.md).
- [Fit and evaluate an embedding](examples.md) with the iris data in R.
- [Choose an analysis function](usage-api.md) for resident or file-backed data.
- [Check backend support](backend-capabilities.md) for CPU, Metal and CUDA.
- Read the [implementation notes](implementation.md) and
  [references](references.md).

## Testing and attribution

- [Development checks](development.md) cover package tests and code coverage.
- [Hardware validation](backend-validation.md) describes how to check that a
  requested backend actually ran.
- [Source provenance](provenance-and-licensing.md) links the
  [license notes](../LICENSE-IMPLICATIONS.md), [notices](../inst/NOTICE) and
  [algorithmic references](../inst/ALGORITHMIC_REFERENCES.md).

## Replicating the manuscript

The [fastEmbed-extra repository](https://github.com/tkcaccia/fastEmbed-extra)
contains the study protocols, data preparation instructions and benchmark
results. Its [figure and table index][index] links each display to its code
and evidence.

[index]: https://github.com/tkcaccia/fastEmbed-extra/tree/main/benchmarks

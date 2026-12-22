# Source Provenance And Licensing

`fastEmbedR` is distributed under the MIT license. Repository-level licensing
statements are backed by file-level records so that adapted, linked, system,
and validation-only components can be audited independently.

## Audit Records

The source repository contains the following records:

- [`LICENSE`](../LICENSE) and [`LICENSE.md`](../LICENSE.md): the package's MIT
  license declaration and full license text.
- [`inst/NOTICE`](../inst/NOTICE): component-by-component provenance and
  attribution, including how each component is used.
- [`inst/COPYRIGHTS`](../inst/COPYRIGHTS): copyright holders, licenses, and
  mapped package files for adapted source.
- [`inst/LICENSES/`](../inst/LICENSES/): required upstream license and notice
  copies.
- [`inst/THIRD_PARTY_DEPENDENCIES.json`](../inst/THIRD_PARTY_DEPENDENCIES.json):
  a machine-readable SPDX inventory.
- [`inst/ALGORITHMIC_REFERENCES.md`](../inst/ALGORITHMIC_REFERENCES.md):
  scientific and software references that informed implementation and
  validation.

The machine-readable inventory records the upstream repository and pinned
revision, maps adapted code to package and upstream files, identifies the SPDX
license, and states whether source or binaries are redistributed.

## Adapted And Linked Components

Neighbor search runs in the installed faissR package. The package inventory
identifies the public header and the corresponding bridge in fastEmbedR.
The AppleSiliconFFT and fastPLS adaptations retain their upstream notices.

CUDA libraries and Apple system frameworks are resolved from the build or
runtime environment and are not redistributed as package binaries. Optional
cuVS, RAFT, RMM, CUDA, Metal, MPS, and Accelerate components retain
their upstream licenses and remain subject to their respective platform terms.

Software used only as a benchmark comparator or numerical reference remains
outside the production call graph. Benchmark datasets retain their original
licenses and access conditions. The separate
[`fastEmbed-extra`](https://github.com/tkcaccia/fastEmbed-extra)
repository licenses its scripts and documentation; it does not relicense
third-party software or datasets.

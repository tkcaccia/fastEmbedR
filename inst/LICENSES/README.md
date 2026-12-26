# Third-party license copies

This directory contains complete upstream license texts required for source
that is adapted or redistributed by `fastEmbedR`, plus the cuVS license for an
optional backend accessed through faissR. The exact source files, upstream commits,
and relationship to fastEmbedR are recorded in `../NOTICE`, `../COPYRIGHTS`,
and `../THIRD_PARTY_DEPENDENCIES.json`.

| File | Component | Revision | Relationship |
|---|---|---|---|
| `FASTEMBEDR-LICENSE` | fastEmbedR original source | package release | Full MIT text retained in installed/source archives; `LICENSE` remains the R-standard MIT declaration |
| `FAISS-LICENSE` | FAISS 1.14.3 | `0ca9df4792b173d573044ee14ca0704780176e82` | Historical KNN design reference |
| `FAISS-MLX-LICENSE` | MLXPorts/Faiss-mlx | `d092af559375144fc719cd88a10e414f92c625fa` | Historical Metal KNN design reference |
| `FAISSR-LICENSE` | faissR 0.1.3 | `8280addd7af43f1448f82ab49598f71389da3a95` | Required R dependency |
| `APPLESILICONFFT-LICENSE` | AppleSiliconFFT | `5d0d51dbd983691ee99822ed74bc3f9a47136511` | Metal 512-point Stockham derivative |
| `NETWORKIT-LICENSE` | NetworKit | `7b74f6af90bc0865c6c0937a206df63df331b712` | Conservatively retained design-reference notice |
| `CUVS-LICENSE` | RAPIDS cuVS | build-resolved | Optional CUDA search via faissR |

Dependencies that are only linked from the user's build environment, system
frameworks, design references, and benchmark-only software are listed with
their SPDX expression and upstream license URL in the JSON inventory. Their
source trees and binaries are not redistributed in the R source package.

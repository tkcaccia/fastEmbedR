# fastEmbedR

Use `fastEmbedR` to run PCA, t-SNE, UMAP and graph clustering in R.
A single nearest-neighbor search can serve several analyses. The package
also measures how well a layout preserves neighborhoods and distances.

[Installation](https://github.com/tkcaccia/fastEmbedR/blob/main/docs/installation.md) · [Examples](https://github.com/tkcaccia/fastEmbedR/blob/main/docs/examples.md) ·
[Function reference](https://tkcaccia.github.io/fastEmbedR/reference/) ·
[Benchmarks and replication](https://github.com/tkcaccia/fastEmbed-extra)

## Install from GitHub

fastEmbedR 0.2.0 requires R 4.6 or later, a C++17 compiler and faissR
0.1.3 or later. The CRAN release of faissR 0.1 lacks required native
routines. The commands below install the tested GitHub revision specified
in [`DESCRIPTION`][dependency]. Building the bundled FAISS requires C++20.

```r
install.packages("remotes")
remotes::install_github("tkcaccia/fastEmbedR")
```

If you installed a 0.99.x development build, restart R and run
`remotes::install_github("tkcaccia/fastEmbedR", force = TRUE)`.
R considers 0.2.0 older than 0.99.x.

[dependency]: https://github.com/tkcaccia/fastEmbedR/blob/main/DESCRIPTION

For an archive build or optional CUDA and Apple Metal support, see the
[installation guide](https://github.com/tkcaccia/fastEmbedR/blob/main/docs/installation.md).

## Fit two layouts with one graph

This example uses the four numeric columns of the iris data supplied with R.
The species labels enter only when we plot or evaluate the results.

```r
library(fastEmbedR)
x <- scale(as.matrix(iris[, 1:4]))
nn <- precompute_knn(x, k = 30L, backend = "cpu", n.cores = 1L)
u <- umap(nn, backend = "cpu", n.cores = 1L, seed = 4L)
t <- tsne(nn, perplexity = 30, init_data = x,
          backend = "cpu", n.cores = 1L, seed = 4L)
plot(u, labels = iris$Species)
plot(t, labels = iris$Species)
```

UMAP uses the neighbor distances to construct a fuzzy graph. Here t-SNE
gives all 30 neighbors equal conditional weight because perplexity equals
the neighbor count. It uses `x` for PCA initialization.

## Check the results

```r
score <- function(fit) {
    evaluate_embedding(
        x, fit$layout, labels = iris$Species, k = c(10L, 30L),
        primary_k = 10L, seed = 4L, backend = "cpu", n.cores = 1L
    )
}
scores <- rbind(UMAP = score(u), tSNE = score(t))
scores[, c("local_sample_size", "primary_k", "trustworthiness",
           "continuity", "knn_preservation", "knn_preservation_30")]
```

Trustworthiness penalizes false neighbors in the layout. Continuity
penalizes separation of neighbors from the input. Preservation measures
how many neighbors the two spaces share. The unsuffixed scores here use
10 neighbors. The last column uses 30. For larger inputs, compare fits
using the same rows, seed and neighborhood sizes. Inspect `summary(u)`
and `summary(t)` for the recorded backend and stages.

For a file-backed search, use the `audit_rows` argument of
`precompute_knn()`. A requested recall is a tuning target. Embedding
quality and measured search recall answer different questions.

## Choose a workflow

- Pass a matrix directly to `pca()`, `tsne()`, `umap()` or `graph_cluster()`.
  The [API guide](https://github.com/tkcaccia/fastEmbedR/blob/main/docs/usage-api.md) covers reusable graphs and landmarks.
- Use `massive_matrix()` for a matrix on disk. See the
  [file-backed workflow](https://tkcaccia.github.io/fastEmbedR/articles/massive-data.html) for memory limits,
  file formats, reading subsets and checkpoint support.
- See the [implementation notes](https://github.com/tkcaccia/fastEmbedR/blob/main/docs/implementation.md) and
  [backend validation](https://github.com/tkcaccia/fastEmbedR/blob/main/docs/backend-validation.md) for supported routes.
- Find [publication code][paper] and [historical examples][old] in
  `fastEmbed-extra`. The package tests run independently of those datasets.

[paper]: https://github.com/tkcaccia/fastEmbed-extra/tree/main/benchmarks
[old]: https://github.com/tkcaccia/fastEmbed-extra/tree/main/archive/fastEmbedR-0.99.21

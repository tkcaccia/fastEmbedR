# Fit and evaluate two embeddings

The iris data ship with R. Use the four numeric features for both fits and
reserve the species labels for plotting and evaluation.

## Reuse one neighbor search

```r
library(fastEmbedR)
x <- scale(as.matrix(iris[, 1:4]))
knn <- precompute_knn(x, k = 30L, backend = "cpu", n.cores = 1L)
u <- umap(knn, backend = "cpu", n.cores = 1L, seed = 4L)
t <- tsne(
    knn, perplexity = 30, init_data = x,
    backend = "cpu", n.cores = 1L, seed = 4L
)
plot(u, labels = iris$Species)
plot(t, labels = iris$Species)
```

Here t-SNE uses 30 neighbors and a perplexity of 30. UMAP uses fuzzy
weights derived from the neighbor distances. Both fits reuse the search.
The supplied data matrix lets t-SNE compute its PCA initialization.

## Check the layouts

```r
score <- function(fit) {
    evaluate_embedding(
        x, fit$layout, labels = iris$Species,
        k = 15L, seed = 4L, backend = "cpu", n.cores = 1L
    )
}
quality <- rbind(UMAP = score(u), tSNE = score(t))
quality[, c("trustworthiness", "continuity", "knn_preservation")]
```

Trustworthiness measures how well the layout avoids introducing false
neighbors. Continuity measures how well it avoids separating neighbors
in the original space. Neighbor preservation gives the fraction of the
original neighbors recovered in the layout. Here all three scores use
15 neighbors and all 150 observations. On larger inputs, inspect the
sampling arguments in `?evaluate_embedding` before comparing results.

## Interpret the scores

Keep an individual result to see per-class recall. For example, if a
class contains few observations, a good overall classification score
can mask poor recovery of that class.

```r
checked <- score(u)
attr(checked, "per_class_recall")
checked[, c("primary_k", "local_sample_size", "global_pair_count",
            "distance_spearman", "label_knn_accuracy")]
summary(u)
```

Compare scalar neighborhood scores at the same `primary_k`. To view
several neighborhood sizes, pass a vector such as `k = c(10L, 30L)`.
The suffixed columns identify the neighborhood sizes. A missing value
can mean that a size was not requested or that the local sample was too
small. Each sampled row searches within the same sample for the rank
scores. This differs from checking sampled queries against a full index.

The distance correlation checks whether pairwise distances tend to
retain their ordering, using at most 250,000 pairs. It can disagree with
local scores. Supply `labels` or `batch` only when these annotations help
answer a specific scientific question. For example, mixing batches can
erase real biological differences if each batch contains a different
population. For file-backed KNN, use `precompute_knn(..., audit_rows = 32L)`
to compare fixed queries against an exact search of the full reference.
This extra search costs time and is disabled by default.

For a single analysis, pass the data matrix directly to `tsne()` or
`umap()`. The [API guide](usage-api.md) describes other choices, including
the CPU, CUDA and Metal backends. The [companion repository][worked] has
a worked cytometry example with instructions for obtaining the input.

[worked]: https://github.com/tkcaccia/fastEmbed-extra/tree/main/benchmarks/worked-example-flow18

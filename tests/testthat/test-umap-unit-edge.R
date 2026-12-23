test_that("fuzzy unions preserve the first update of nearest edges", {
    set.seed(342)
    x <- matrix(rnorm(384), 96L)
    d <- as.matrix(stats::dist(x))
    diag(d) <- Inf
    ids <- t(apply(d, 1L, function(row) order(row)[1:12]))
    dst <- matrix(d[cbind(seq_len(nrow(x)), as.vector(ids))], nrow(x))
    g <- prepare_umap_knn(ids, float::fl(dst), backend = "cpu",
        n.cores = 1L)$graph
    row <- rep(seq_len(nrow(x)), diff(g$offsets))
    hit <- g$neighbors + 1L == ids[row, 1L]
    weights <- g$weights
    if (inherits(weights, "float32")) weights <- float::dbl(weights)
    expect_equal(sum(hit), nrow(x))
    expect_true(all(weights[hit] == 1))
    expect_true(any(weights < 1 & weights > 0))
    expect_true(all(weights <= 1))
})

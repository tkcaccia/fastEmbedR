test_that("a zero-based graph need not contain a link to row zero", {
    n <- 96L
    ids <- t(vapply(0:95, function(i) {
        setdiff(1:95, c(i, i + 1L))[1:30]
    }, integer(30L)))
    d <- matrix(rep(1:30, each = n), n) / 30
    zero <- list(indices = ids, distances = d, index_base = 0L)
    one <- list(indices = ids + 1L, distances = d)
    init <- matrix(sin(seq_len(2L * n)) / 100, n)
    x <- as.matrix(iris[seq_len(n), 1:4])
    fit <- function(nn) tsne(x, nn = nn, backend = "cpu", n.cores = 1L,
        perplexity = 30, Y_init = init, keep_knn = TRUE, seed = 42L,
        early_exaggeration_iter = 2L, n_iter = 3L)
    a <- fit(zero)
    expect_identical(a$knn$indices, one$indices)
    expect_identical(as.numeric(a$layout), as.numeric(fit(one)$layout))
    attr(zero, "index_base") <- 0L
    zero$index_base <- NULL
    first <- prepare_tsne_knn(zero, n_neighbors = 10L, perplexity = 5)
    expect_identical(first$knn$indices, one$indices[, 1:10])
    for (mode in c("binary", "fuzzy")) {
        prep <- prepare_umap_knn(zero, backend = "cpu", n.cores = 1L,
            graph_mode = mode)
        expect_identical(prep$knn$indices, one$indices)
    }
    expect_identical(zero$indices, ids)
})

test_that("zero-based lists reject conflicting or out-of-range IDs", {
    nn <- list(indices = matrix(1:3, 3L), distances = matrix(1, 3L),
        index_base = 0L)
    expect_error(prepare_tsne_knn(nn), "Invalid zero-based")
    nn$indices[3, 1] <- -1L
    expect_error(prepare_tsne_knn(nn), "Invalid zero-based")
    attr(nn, "index_base") <- 1L
    expect_error(prepare_tsne_knn(nn), "index_base")
})

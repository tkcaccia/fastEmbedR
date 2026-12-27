test_that("sparse repair determines the same spectral schedule as a copy", {
    skip_if_not_installed("float")
    n <- 10000L
    k <- 20L
    group <- rep(c(0L, n %/% 2L), each = n %/% 2L)
    ids <- vapply(seq_len(k), function(j) {
        group + (seq_len(n) + j - 1L) %% (n %/% 2L) + 1L
    }, integer(n))
    rows <- c(1, 5000, 5001, 10000)
    p <- list(rows = rows, idx = matrix(c(9999, 9999, 2, 2)),
        dist = matrix(1, 4L, 1L))
    joined <- ids
    joined[rows, k] <- as.integer(p$idx)
    revert <- p
    revert$idx <- matrix(as.double(ids[rows, k]))
    config <- function(x, workers, changes = NULL) {
        fastEmbedR:::prepare_umap_configuration(list(indices = x,
            n_neighbors = k, col_start = 0L,
            distances = float::fl(matrix(0, n, k))),
            "cuda", workers, "fuzzy", changes)
    }
    for (workers in c(1L, 2L, 3L)) {
        material <- config(joined, workers)
        split <- config(ids, workers)
        expect_identical(material$spectral_n_iter, 20L)
        expect_identical(split$spectral_n_iter, 30L)
        expect_identical(config(ids, workers, p), material)
        expect_identical(config(joined, workers, revert), split)
    }
    expect_identical(joined[rows, k], as.integer(p$idx))
    expect_identical(ids[rows, k], as.integer(revert$idx))
})

test_that("connectivity fails closed on malformed deferred repairs", {
    check <- fastEmbedR:::compute_umap_connectivity
    x <- cbind(c(2L, 1L, 4L, 3L), c(3L, 4L, 1L, 2L))
    p <- list(rows = c(1, 2), idx = matrix(c(4, 3)), dist = matrix(c(1, 2)))
    expect_error(check(x, 1L, 1L, 1L, p), "full-width")
    for (t in 1:2) {
        expect_error(check(x - 1L, 0L, 2L, t, p), "one-based")
        bad <- p
        bad$rows <- c(2, 2)
        expect_error(check(x, 0L, 2L, t, bad), "sorted")
        bad <- p
        bad$idx[1] <- 1.5
        expect_error(check(x, 0L, 2L, t, bad), "sorted")
    }
})

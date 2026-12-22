test_that("scalar rank metrics use the reported neighborhood", {
    x <- scale(as.matrix(iris[, 1:4]))
    y <- x[, 1:2]
    scores <- evaluate_embedding(x, y, k = 30L, n.cores = 1L)
    exact <- fastEmbedR:::exact_structure_metrics_cpp(x, y, c(15L, 30L), 1L)
    expect_equal(scores$primary_k, 15L)
    expect_equal(scores$trustworthiness, exact[[1, "trustworthiness"]])
    expect_equal(scores$continuity, exact[[1, "continuity"]])
    expect_equal(scores$knn_preservation, exact[[1, "knn_preservation"]])
    expect_equal(scores$knn_preservation_30, exact[[2, "knn_preservation"]])
    expect_true(is.na(scores$evaluation_reference_cache_path))
})

test_that("local sample limits also bound named preservation scores", {
    x <- scale(as.matrix(iris[, 1:4]))
    scores <- evaluate_embedding(
        x, x, k = c(5L, 30L), sample_size_for_local_metrics = 20L,
        n.cores = 1L
    )
    expect_equal(scores$local_sample_size, 20L)
    expect_equal(scores$knn_preservation_5, 1)
    expect_true(is.na(scores$knn_preservation_30))
    expect_error(
        evaluate_embedding(x, x, sample_size_for_local_metrics = 2L),
        "3 to 5000"
    )
})

test_that("cache keys include every sampled matrix entry", {
    x <- matrix(seq_len(50L * 50L), 50L)
    y <- x
    y[2L, 2L] <- 0L
    key <- fastEmbedR:::evaluation_data_fingerprint
    expect_false(identical(key(x), key(y)))
})

test_that("global pair counting avoids integer overflow", {
    x <- matrix(seq_len(47000L), ncol = 1L)
    panel <- list(high = x, embedding = x, keep = seq_len(nrow(x)))
    pairs <- fastEmbedR:::global_metric_distances(panel, 4L, 1L)
    expect_length(pairs$high, 250000L)
    expect_identical(pairs$high, pairs$low)
})

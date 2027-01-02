test_that("CPU UMAP configures a graph once without a pilot fit", {
    n <- 10000L
    k <- 10L
    ids <- outer(seq_len(n) - 1L, seq_len(k),
        function(i, j) (i + j) %% n + 1L)
    d <- matrix(rep(seq_len(k), each = n), n)
    knn <- fastEmbedR:::coerce_knn_input(ids, d, n_threads = 1L)
    configure <- function(epochs = NULL) {
        fastEmbedR:::configure_host_knn_umap(
            knn$indices, knn$distances, knn, "cpu", 1L, epochs,
            NULL, "fuzzy"
        )
    }
    cfg <- configure()
    expect_identical(cfg$n_epochs, 200L)
    expect_identical(cfg$epoch_source, "clean_large_default")
    expect_false(any(grepl("pilot", names(cfg))))
    expect_identical(configure(7L)$n_epochs, 7L)
    expect_error(configure(0L), "positive integer")
    expect_identical(fastEmbedR:::umap_size_defaults(n - 1L, k)$n_epochs,
        500L)
})

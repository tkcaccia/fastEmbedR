test_that("KNN and landmark inputs respect explicit float32 worker limits", {
    skip_if_not_installed("float")
    old <- options(n.cores = 7L)
    on.exit(options(old), add = TRUE)
    x <- float::fl(matrix(seq_len(600L), 100L))
    model <- structure(list(n.cores = 5L), class = "fastEmbedR_landmark_model")
    scan <- function(data, n_threads = 0L) stop("scan workers ", n_threads)
    testthat::local_mocked_bindings(float32_all_finite_cpp = scan,
        .package = "fastEmbedR")
    for (k in list(2L, NULL)) {
        msg <- if (is.null(k)) "scan workers 7" else "scan workers 2"
        expect_error(precompute_knn(x, backend = "cpu", n.cores = k), msg)
        expect_error(precompute_query_knn(x, x, backend = "cpu",
            n.cores = k), msg)
        expect_error(select_landmarks(x, n.cores = k), msg)
        expect_error(cluster_landmarks(x, landmarks = 0.5, n.cores = k,
            backend = "cpu"), msg)
        expect_error(prepare_landmark_projection(model, x, NULL, 1L,
            5, "median", k), if (is.null(k)) "scan workers 5" else msg)
    }
})

test_that("the shared UMAP fitter preserves CPU and CUDA edge updates", {
    # Values recorded before consolidating the fitters. At 0.01 and 0.5
    # CPU replay uses calibrated coefficients and CUDA fits the curve.
    start <- matrix(c(-0.5, 0.5, 0, 0), nrow = 2L)
    distance <- c(0.01, 0.1, 0.5)
    cpu <- c(-0.395382643, -0.390584320, -0.402932107)
    gpu <- c(-0.395588517, -0.390584320, -0.402908176)
    for (i in seq_along(distance)) {
        replay <- fast_knn_umap_coo_replay_cpp(
            0L, 1L, 1, 1, start, 2L, distance[i], 0L, 0.2, 1, 1L, 42L,
            FALSE, FALSE)
        expect_equal(as.numeric(replay), c(cpu[i], -cpu[i], 0, 0),
            tolerance = 1e-6)
        if (!embedding_cuda_available_cpp()) next
        for (mode in 0:1) {
            observed <- umap_cuda_optimize_coo_cpp(
                0L, 1L, 1, 1, start, 2L, 0L, 0.2, distance[i], 1, 42L, mode)
            expect_equal(as.numeric(observed), c(gpu[i], -gpu[i], 0, 0),
                tolerance = 1e-6)
        }
    }
})

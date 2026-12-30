test_that("CUDA FFT repulsion is independent of point order", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    # Within each quartet the points coincide, so attraction is zero.
    # Reversing all quartets changes the order of deposits on the FFT grid.
    n <- 8192L
    j <- rep(seq_len(n / 4L), each = 4L)
    start <- cbind(sin(j), cos(3 * j)) / 100
    start[j == 1L, ] <- 1
    start[j == 2L, ] <- -1
    ids <- outer(seq_len(n) - 1L, 1:3, function(i, r) {
        4L * (i %/% 4L) + (i + r) %% 4L + 1L
    })
    fit <- function(y) {
        out <- tsne_knn(ids, matrix(rep(1:3, each = n), n),
            n_neighbors = 3L, perplexity = 3, Y_init = y, seed = 42L,
            backend = "cuda", devices = 0L, auto_config = FALSE,
            early_exaggeration_iter = 0L, n_iter = 1L, learning_rate = 100)
        cfg <- attr(out, "fastEmbedR_config")
        expect_identical(cfg$repulsion, "fft_grid_cuda_cufft")
        if (inherits(out, "float32")) float::dbl(out) else as.matrix(out)
    }
    forward <- fit(start)
    reverse <- fit(start[n:1L, ])
    expect_true(all(is.finite(forward)))
    expect_gt(max(abs(forward - start)), 0)
    expect_identical(as.numeric(forward), as.numeric(reverse[n:1L, ]))
})

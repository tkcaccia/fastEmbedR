test_that("CUDA UMAP rejects steps outside the float32 range", {
    skip_if_not(embedding_cuda_available_cpp())
    xy <- matrix(c(0, 0.2, 0, 0), ncol = 2L)
    for (mode in 0:1) {
        expect_error(umap_cuda_optimize_coo_cpp(
            0L, 1L, 1, 1, xy, 2L, 0L, 1e100, 0.1, 1, 13L, mode
        ), "nonfinite coordinates")
    }
})

test_that("coordinated UMAP validates float32 initial coordinates", {
    skip_if_not(embedding_cuda_available_cpp())
    skip_if_not(massive_nccl_available_cpp())
    xy <- matrix(c(0, 1e100, 0, 0), ncol = 2L)
    expect_error(umap_cuda_optimize_csr_multigpu_cpp(
        c(0L, 1L, 2L), c(1L, 0L), c(1, 1), xy, 2L, 0L, 1, 0.1,
        1, 42L, 0L
    ), "initialization is non-finite")
})

test_that("streamed UMAP rejects controls outside float32 range", {
    skip_if_not(embedding_cuda_available_cpp())
    for (r in c(1e-100, 1e100)) {
        expect_error(massive_umap_optimize_cuda_cpp(
            "", "", "", 3, "", "f32", tempfile(), 2L, 0L, 1, 0.1, r,
            42L, 8L, 8L, 512 * 1024^2
        ), "Invalid massive CUDA UMAP controls")
    }
})

test_that("CUDA UMAP never replaces an invalid coordinate with zero", {
    skip_if_not(embedding_cuda_available_cpp())
    for (dims in 2:3) {
        xy <- matrix(0, 3L, dims)
        xy[1L, 1L] <- NaN
        for (mode in if (dims == 2L) 0:1 else 1L) {
            expect_error(umap_cuda_optimize_coo_cpp(
                0:2, c(1L, 2L, 0L), rep(1, 3L), rep(1, 3L), xy,
                3L, 2L, 0.1, 0.1, 1, 7L, mode
            ), "nonfinite coordinates")
        }
    }
})

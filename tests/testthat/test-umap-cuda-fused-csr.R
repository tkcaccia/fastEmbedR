test_that("the fused CUDA union keeps vertices of degree above twice k", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    skip_if_not_installed("float")
    # The non-hub vertices form a cycle, each also joined to vertex 1.
    n <- 257L
    ids <- cbind(c(2L, rep(1L, n - 1L)), c(3L, 3:n, 2L))
    distances <- float::fl(matrix(1, n, 2L))
    edges <- 4 * (n - 1L)
    for (binary in c(FALSE, TRUE)) {
        for (dims in 2:3) {
            y <- fastEmbedR:::knn_umap_cuda_fused_float_cpp(
                ids, distances, 10L, 5L, 1, 0.1, 1, 10L,
                42L, 0L, dims, binary)
            expect_equal(attr(y, "cuda_union_edges"), edges)
            width <- if (binary) 4 else 8
            expect_equal(attr(y, "cuda_union_bytes"),
                4 * (n + 1) + width * edges)
            expect_true(all(is.finite(y)))
        }
    }
})

test_that("public resident CUDA UMAP exposes its compressed row storage", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    skip_if_not(fastEmbedR:::fastembedr_cuda_knn_available())
    x <- as.matrix(iris[1:50, 1:4])
    fit <- umap(x, n_neighbors = 8L, backend = "cuda")
    cfg <- fit$parameters
    expect_identical(cfg$graph_storage, "native_cuda_device_csr")
    expect_equal(cfg$cuda_graph_bytes, 4 * (nrow(x) + 1) + 8 * cfg$graph_nnz)
    expect_true(all(is.finite(as.matrix(fit$layout))))
})

test_that("zero reverse memberships do not suppress the incoming record", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    n <- 67L
    ids <- cbind(c(2:n, 1L), c(n, 1:(n - 1L)))
    distances <- matrix(rep(c(1, 1e12), each = n), n)
    y <- fastEmbedR:::knn_umap_cuda_fused_cpp(
        ids, distances, 10L, 5L, 1, 0.1, 1, 10L, 42L, 0L, 2L, FALSE)
    expect_equal(attr(y, "cuda_union_edges"), n * 2L)
    expect_true(all(is.finite(y)))
})

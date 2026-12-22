test_that("single-pass CUDA pair products preserve ordered CSR sums", {
    skip_if_not(embedding_cuda_available_cpp())
    root <- tempfile("cuda-reciprocal-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE), add = TRUE)
    n <- 131077L
    # Three triangle rows, including a short last tile, diagonal cells,
    # and non-local neighbors whose sums continue across GPU frames.
    jumps <- c(1:8, -(1:4), 65533L, 65537L, 66001L, 70001L)
    k <- length(jumps)
    prefix <- file.path(root, "knn")
    i <- rep(seq_len(n) - 1L, each = k)
    writeBin(as.integer((i + jumps) %% n + 1L),
        paste0(prefix, ".indices.u32"), size = 4L, endian = "little")
    writeBin(rep(seq_len(k) / k, n), paste0(prefix, ".distances.f32"),
        size = 4L, endian = "little")
    x <- massive_knn_graph(prefix, n, k)
    g <- umap_pair_graph(x, file.path(root, "pair"), "1GB", 2L)
    fit <- function(d, limit) massive_spectral_init_stream_cpp(
        g$offsets_path, g$indices_path, g$weights_path, n,
        tempfile(tmpdir = root), d, 3L, 101L, 8192L, 8 * 1024^3,
        use_cuda = TRUE, stream_cuda = TRUE, cpu_workers = 2L,
        reciprocal = TRUE, device_memory_limit = limit)
    for (d in 2:3) {
        full <- fit(d, Inf)
        expect_equal(full$cuda_cached_edges, g$n_edges)
        bounded <- fit(d, 48 * 1024^2)
        expect_identical(bounded$graph_access, "cuda_reciprocal_single_pass")
        expect_equal(bounded$cpu_graph_passes, 2L)
        expect_lt(bounded$cuda_pair_batch, g$n_edges / 2)
        expect_equal(bounded$cuda_cached_edges +
            bounded$cuda_streamed_edges_per_multiply, g$n_edges)
        expect_equal(bounded$cuda_pair_bytes_per_multiply,
            bounded$cuda_streamed_edges_per_multiply * 4)
        expect_lte(bounded$cuda_workspace_estimate_bytes, 24 * 1024^2)
        expect_equal(length(unique(tools::md5sum(c(full$output,
            bounded$output)))), 1L)
    }
})

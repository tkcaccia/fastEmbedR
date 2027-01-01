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
    fit <- function(d, limit, ram = 8 * 1024^3, workers = 2L) {
        massive_spectral_init_stream_cpp(
            g$offsets_path, g$indices_path, g$weights_path, n,
            tempfile(tmpdir = root), d, 3L, 101L, 8192L, ram,
            use_cuda = TRUE, stream_cuda = TRUE, cpu_workers = workers,
            reciprocal = TRUE, device_memory_limit = limit)
    }
    for (d in 2:3) {
        full <- fit(d, Inf)
        expect_equal(full$cuda_cached_edges, g$n_edges)
        bounded <- fit(d, 48 * 1024^2)
        expect_identical(bounded$graph_access, "cuda_reciprocal_single_pass")
        expect_equal(bounded$cpu_graph_passes, 2L)
        expect_identical(bounded$cuda_pair_degree_scan,
            "direct_weighted_tiles")
        expect_equal(bounded$cuda_pair_sort_key_bytes, 8)
        expect_true(bounded$cuda_pair_preloaded)
        expect_true(bounded$cuda_basis_preload_overlap)
        one <- fit(d, 48 * 1024^2, workers = 1L)
        expect_false(one$cuda_basis_preload_overlap)
        expect_equal(bounded$cuda_pair_batch, one$cuda_pair_batch)
        expect_gt(bounded$memory_bytes_estimate, one$memory_bytes_estimate)
        expect_equal(unname(tools::md5sum(one$output)),
            unname(tools::md5sum(bounded$output)))
        expect_equal(bounded$cuda_pair_degree_requested_bytes, 0)
        expect_equal(bounded$cuda_pair_total_requested_bytes, 4 * g$n_edges)
        expect_lt(bounded$cuda_pair_batch, g$n_edges / 2)
        expect_equal(bounded$cuda_cached_edges +
            bounded$cuda_streamed_edges_per_multiply, g$n_edges)
        expect_equal(bounded$cuda_pair_bytes_per_multiply,
            bounded$cuda_streamed_edges_per_multiply * 4)
        expect_lte(bounded$cuda_workspace_estimate_bytes, 24 * 1024^2)
        # Leave room for the degree scan and DMA slots but no host cache.
        streamed <- fit(d, 48 * 1024^2, 128 * 1024^2)
        expect_identical(streamed$graph_access, "cuda_reciprocal_stream")
        expect_equal(streamed$cpu_graph_passes, 5L)
        expect_false(streamed$cuda_pair_preloaded)
        expect_false(streamed$cuda_basis_preload_overlap)
        expect_gt(streamed$cuda_pair_degree_requested_bytes, 0)
        expect_equal(streamed$cuda_pair_total_requested_bytes,
            streamed$cuda_pair_degree_requested_bytes +
                streamed$cuda_pair_file_bytes)
        expect_equal(streamed$cpu_graph_cache_bytes, 0)
        expect_equal(streamed$cuda_streaming_slots, 2L)
        expect_lte(streamed$cuda_workspace_estimate_bytes, 24 * 1024^2)
        expect_lte(streamed$memory_bytes_estimate, 128 * 1024^2)
        tail <- streamed$cuda_streamed_edges_per_multiply * 4
        expect_gt(tail, 0)
        expect_equal(streamed$cuda_pair_file_bytes_per_multiply, tail)
        expect_equal(streamed$cuda_pair_file_bytes, 4 * g$n_edges + 3 * tail)
        expect_equal(streamed$cuda_pair_upload_bytes,
            streamed$cuda_pair_file_bytes)
        expect_equal(length(unique(tools::md5sum(c(full$output,
            bounded$output, streamed$output)))), 1L)
    }
})

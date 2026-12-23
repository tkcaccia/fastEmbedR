test_that("a short CUDA fit charges only its forward IDs", {
    skip_if_not(embedding_cuda_available_cpp())
    root <- tempfile("reverse-cache-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    n <- 4099L
    ids <- outer(0:(n - 1L), 1:30, "+") %% n + 1L
    graph <- file.path(root, "knn.u32")
    init <- file.path(root, "init.f32")
    writeBin(as.integer(t(ids)), graph, size = 4L, endian = "little")
    writeBin(sin(seq_len(2 * n)) * .01, init, size = 4L, endian = "little")
    output <- file.path(root, "out.f32")
    z <- massive_tsne_optimize_cuda_cpp("", graph, "", "stream",
        init, output, n, 2L, 2L, 3L, 12, 1, 20, FALSE, .8, .8,
        .01, 5, 0L, "", 0L, NULL, 32760L, 0L, 248 * n + 8, 0, 1L)
    expect_equal(z$reverse_rows, 0)
    expect_equal(z$reverse_bytes, 0)
    expect_equal(z$compact_cached_rows, n)
    expect_equal(z$device_graph_cache_bytes, 120 * n)
    expect_equal(z$graph_upload_payload_bytes, 120 * n)
    expect_equal(z$per_device_attraction_edges, 150 * n)
    expect_equal(file.size(output), 8 * n)
})

test_that("compact CUDA stages only rows outside the device cache", {
    n <- 4099L
    plan <- list(n_vertices = n, devices = 0L, graph_access = "stream",
        peak_vram = 1e6, edge_capacity = 32760L)
    for (cached in c(0L, n - 1L, n)) {
        fit <- list(compact_ids = TRUE, compact_cached_rows = cached,
            cached_csr_edges = 0, device_graph_cache_bytes = 120 * cached,
            reverse_rows = 0, reverse_bytes = 0)
        res <- massive_tsne_cuda_resources(list(), plan, fit)
        expect_equal(res$pinned_batch_bytes,
            if (cached == n) 0 else 8 * plan$edge_capacity)
    }
    fit$reverse_rows <- n
    fit$reverse_bytes <- 128 * n + 8
    fit$device_graph_cache_bytes <- 120 * n + fit$reverse_bytes
    res <- massive_tsne_cuda_resources(list(), plan, fit)
    expect_equal(res$pinned_batch_bytes, 0)
    expect_equal(res$reverse_rows, n)
    expect_equal(res$reverse_bytes, fit$reverse_bytes)
    expect_equal(res$estimated_peak_vram_bytes,
        plan$peak_vram + fit$device_graph_cache_bytes)
})

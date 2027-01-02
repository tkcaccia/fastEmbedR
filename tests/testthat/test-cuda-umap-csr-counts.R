test_that("CUDA UMAP counts survive split rows and a tight workspace budget", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    directory <- tempfile("cuda-umap-counts-")
    dir.create(directory)
    on.exit(unlink(directory, recursive = TRUE), add = TRUE)
    file <- function(name) file.path(directory, name)
    offsets <- c(0L, 5L, 6L, 6L, 7L, 7L, 8L, 8L, 9L, 9L, 10L, 10L, 10L)
    weights <- c(1, 0.1, 0.75, 0.035, 0, 1, 0.1, 0.75, 0.035, 0)
    writeBin(as.integer(rbind(offsets, 0L)), file("offsets.u64"), size = 4L)
    writeBin(c(2L, 4L, 6L, 8L, 10L, rep(1L, 5)), file("ids.u32"), size = 4L)
    writeBin(weights, file("weights.f32"), size = 4L)
    writeBin(seq(-0.8, 0.8, length.out = 24L), file("init.f32"), size = 4L)
    run <- function(name, budget, checkpoint = NULL, prefix = 0L) {
        fastEmbedR:::massive_umap_optimize_cuda_cpp(
            file("offsets.u64"), file("ids.u32"), file("weights.f32"), 12,
            file("init.f32"), "f32", file(name), 20L, 0L, 0.05, 0.1, 1, 42L,
            4L, 2L, budget, checkpoint_every = if (is.null(checkpoint)) 0L
                else 20L, checkpoint_callback = checkpoint,
            device_memory_limit = 256 * 1024^2 + 128 + 8 * prefix)
    }

    needed <- 128 * 1024^2 + 4 * 2 * 4 + 8 * 2 + 12 * 2 + 8
    control <- run("control.f32", needed)
    expect_error(run("too-small.f32", needed - 1), "exceeds the RAM")
    candidate <- run("counts.f32", needed + 24)
    expect_identical(candidate$backend_used, "native_cuda_umap_stream")
    expect_equal(candidate$edge_visits, control$edge_visits)
    expect_equal(candidate$stream_resources$eligibility_metadata_bytes, 24)
    expect_equal(candidate$host_workspace_bytes_estimate, needed + 24)
    expect_gt(control$stream_resources$uploaded_graph_edges_this_call,
        candidate$stream_resources$uploaded_graph_edges_this_call)
    read_layout <- function(name) readBin(file(name), "double", 24L, size = 4L)
    expect_equal(read_layout("counts.f32"), read_layout("control.f32"),
        tolerance = 1e-6)

    # 96 bytes of coordinates and 32 of staging precede the cache.
    # The first row has five edges. The first two batches fit in four.
    expect_equal(control$stream_resources$eligibility_metadata_bytes, 0)
    for (edges in c(4L, 10L)) {
        file_name <- paste0("prefix-", edges, ".f32")
        result <- run(file_name, needed + 24, prefix = edges)
        expect_equal(result$device_graph_cache_bytes, edges * 8)
        expect_equal(result$stream_resources$cached_csr_edges, edges)
        expect_equal(result$edge_visits, control$edge_visits)
        expect_equal(read_layout(file_name), read_layout("control.f32"),
            tolerance = 1e-6)
    }

    original_mtime <- as.POSIXct("2025-01-02 03:04:05", tz = "UTC")
    expect_true(Sys.setFileTime(file("weights.f32"), original_mtime))
    callback <- function(...) {
        altered <- weights
        altered[2L] <- 0.9
        writeBin(altered, file("weights.f32"), size = 4L)
        stopifnot(Sys.setFileTime(file("weights.f32"), original_mtime))
    }
    expect_error(run("modified.f32", 256 * 1024^2, callback),
        "CSR source changed during optimization")
    expect_true(file.exists(file("modified.f32.epoch_20.f32")))
    expect_false(file.exists(file("modified.f32")))
})

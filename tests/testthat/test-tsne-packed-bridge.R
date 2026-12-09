test_that("packed receipts bind both saved graph files", {
    dir <- tempfile("tsne-packed-receipt-")
    dir.create(dir)
    on.exit(unlink(dir, recursive = TRUE))
    ids <- file.path(dir, "neighbors.u32")
    packed <- file.path(dir, "graph.packed")
    writeBin(integer(31 * 30), ids, size = 4L, endian = "little")
    writeBin(as.raw(c(0, 1)), packed)
    graph <- massive_tsne_direct_ids(ids, 31, 30, 30)
    graph$packed_graph <- list(path = packed,
        source_sha256 = strrep("a", 64L), payload_sha256 = strrep("b", 64L),
        source_identity = graph$file_identity,
        packed_identity = massive_checkpoint_input_files_identity(packed))
    expect_equal(massive_tsne_packed_receipt(graph)$path, normalizePath(packed))
    expect_identical(massive_tsne_graph_access(graph, "cuda", "auto",
        NULL, "available")$mode, "packed_direct")
    graph$packed_graph$source_identity <- NULL
    expect_error(massive_tsne_packed_receipt(graph), "changed")
})

test_that("pack routing enters the dedicated CUDA optimizer", {
    seen <- list()
    testthat::local_mocked_bindings(
        massive_tsne_optimize_cuda_packed_cpp = function(plan, saved, init) {
            seen <<- list(plan, saved, init)
            list(packed_ids = TRUE)
        }, .package = "fastEmbedR")
    plan <- list(packed_graph = list(path = "audited.packed"))
    saved <- list(iteration = 2L)
    args <- list("", "neighbors.u32", "", "packed_direct", "init.f32")
    expect_true(massive_tsne_native_fit(args, plan, saved, "cuda")$packed_ids)
    expect_identical(seen, list(plan, saved, "init.f32"))
    resources <- massive_tsne_cuda_resources(list(effective_cpu_workers = NULL),
        plan, list(packed_ids = TRUE, admitted_ram_bytes = 7e6,
            admitted_vram_bytes = 8e6, effective_cpu_workers = 3L))
    expect_equal(resources$graph_feeder, "packed_owner_pairs")
    expect_equal(resources$estimated_peak_vram_bytes, 8e6)
    expect_equal(resources$effective_cpu_workers, 3L)
})

test_that("packed native validation does not silently switch routes", {
    plan <- list(packed_graph = list(), parameters = list(), devices = 0L,
        n_vertices = 31, dimensions = 2L, packed_ram_cap = 1e9,
        device_memory_limit = 1e9, workers = 2L, early_iter = 1L,
        normal_iter = 0L)
    saved <- list(iteration = 0L, every = 0L, progress = NULL)
    if (massive_tsne_packed_cuda_available_cpp()) {
        expect_error(massive_tsne_optimize_cuda_packed_cpp(plan, saved,
            "init.f32"), "Invalid packed CUDA t-SNE plan")
    } else expect_error(massive_tsne_optimize_cuda_packed_cpp(plan, saved,
        "init.f32"), "Linux CUDA build")
})

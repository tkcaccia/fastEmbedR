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

test_that("packing saved corrections binds corrected IDs and build caps", {
    skip_if_not(massive_tsne_packed_cuda_available_cpp())
    sha <- Sys.which("sha256sum")
    skip_if(!nzchar(sha))
    work <- tempfile("corrected-tsne-packer-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE))
    ids_path <- file.path(work, "neighbors.u32")
    distances_path <- file.path(work, "distances.f32")
    logical_path <- file.path(work, "corrected.u32")
    output <- file.path(work, "graph.packed")
    n <- 73L
    ids <- outer(seq_len(30L), seq_len(n),
        function(k, i) (i + k - 1L) %% n + 1L)
    writeBin(as.integer(ids), ids_path, size = 4L, endian = "little")
    writeBin(rep(1, n * 30L), distances_path, size = 4L, endian = "little")
    hash <- function(path) strsplit(system2(sha, shQuote(path), stdout = TRUE),
        " ", fixed = TRUE)[[1L]][[1L]]
    before <- hash(ids_path)
    graph <- massive_tsne_direct_ids(ids_path, n, 30L, 30L)
    rows <- c(1L, 12L, 13L, n)
    replacements <- outer(rows, c(39L, 40L),
        function(i, k) (i + k - 1L) %% n + 1L)
    graph$neighbor_corrections <- list(rows = rows,
        ids = replacements, distances = matrix(1, length(rows), 2L))
    graph$neighbor_repair <- list(slots = 2L, changed_rows = 4L, groups = 4L,
        scanned_zero_rows = 4L, search_passes = 1L,
        search_backend = "cpu_exact",
        source_graph = massive_checkpoint_input_files_identity(
            c(ids_path, distances_path)))
    expect_error(massive_tsne_pack_corrected(graph, output, 12L, "16MB", 1),
        "disk budget")
    expect_error(massive_tsne_pack_corrected(graph, output, 12L, 1, "16MB"),
        "RAM budget")
    invalid <- ids
    invalid[30L, 12L] <- 12L
    invalid_path <- file.path(work, "invalid.u32")
    writeBin(as.integer(invalid), invalid_path, size = 4L, endian = "little")
    expect_error(massive_tsne_pack_corrected_cpp(invalid_path, output, n,
        12L, 16 * 1024^2, 16 * 1024^2, graph$neighbor_corrections),
        "Invalid original t-SNE neighbor IDs")
    expect_false(any(file.exists(c(output, paste0(output, ".part")))))
    fixed <- massive_tsne_pack_corrected(graph, output, 12L, "16MB", "16MB")
    packed <- massive_tsne_packed_receipt(fixed)
    expect_identical(packed$source_identity, graph$file_identity)
    expect_equal(packed$encoded_bytes, file.size(output))
    expect_lte(packed$builder_bytes, packed$builder_ram_limit_bytes)
    expect_equal(packed$builder_ram_limit_bytes + packed$correction_bytes,
        packed$ram_limit_bytes)
    expect_lte(packed$disk_upper_bytes, packed$disk_limit_bytes)
    ids[29:30, rows] <- t(replacements)
    writeBin(as.integer(ids), logical_path, size = 4L, endian = "little")
    expect_identical(packed$source_sha256, hash(logical_path))
    expect_identical(hash(ids_path), before)
    fixed$neighbor_corrections$ids[1L, 1L] <- 42L
    expect_error(massive_tsne_packed_receipt(fixed), "corrections.*receipt")
    fixed$neighbor_corrections <- NULL
    expect_error(massive_tsne_packed_receipt(fixed), "corrections.*receipt")
})

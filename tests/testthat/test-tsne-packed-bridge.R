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
    expect_identical(massive_tsne_packed_receipt(graph)$path,
        normalizePath(packed, winslash = "/", mustWork = TRUE))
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

test_that("packed CUDA admits wide counts on a single device", {
    skip_on_os("windows")
    work <- tempfile("wide-tsne-pack-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    built <- 0L
    local_mocked_bindings(
        embedding_cuda_available_cpp = function() TRUE,
        massive_tsne_packed_cuda_available_cpp = function() TRUE,
        massive_cuda_memory_cpp = function() list(device = 0L),
        massive_auto_cuda_free = function(...) 100e9,
        massive_disk_available_cpp = function(...) 1e15,
        massive_available_ram_bytes = function() 1e12,
        massive_tsne_pack_corrected_cpp = function(source, output, rows, tile,
                ram, disk, corrections) {
            expect_null(corrections)
            expect_equal(tile, 2^25)
            expect_equal(disk, 0.8e15 - 7 * 8 * rows)
            writeBin(as.raw(c(0, 1)), output)
            built <<- built + 1L
            list(source_sha256 = strrep("a", 64L),
                payload_sha256 = strrep("b", 64L), builder_bytes = 1e6,
                disk_upper_bytes = 1e7, encoded_bytes = 2)
        },
        .package = "fastEmbedR")
    path <- function(name, rows, width) {
        out <- file.path(work, paste0(rows, "-", name))
        con <- file(out, "wb")
        on.exit(close(con))
        seek(con, where = rows * width - 1, rw = "write")
        writeBin(as.raw(0L), con)
        out
    }
    for (rows in c(2^31 + 1, 2^32 + 1)) {
        width <- if (rows > 2^32 - 1) 8 else 4
        ids <- path(paste0("neighbors.u", width * 8), rows, 30 * width)
        graph <- massive_tsne_direct_ids(ids, rows, 30, 30)
        init <- massive_matrix(path("init.f32", rows, 8), rows, 2L)
        expect_error(massive_tsne_wide_pack_tile(graph, 1e15, 16e9, 70e9),
            "optimizer state")
        expect_error(massive_tsne_validate_graph_init(graph, init, "cuda"),
            "signed 32-bit rows")
        output <- file.path(work, paste0("out-", rows, ".f32"))
        budget <- list(ram = "256GB", vram = "96GB")
        prepare <- function() massive_tsne_prepare_wide_pack(graph, init,
            output, budget, 3L, NULL, checkpoint = TRUE)
        packed <- prepare()
        expect_identical(prepare(), packed)
        expect_error(massive_tsne_validate_graph_init(packed, init, "metal"),
            "signed 32-bit rows")
        planned <- massive_tsne_optimize_plan(packed, init, output,
            1L, 1L, 12, 1, 1, .8, .8, .01, 5, budget, "cuda", 3L)
        expect_identical(planned$n_vertices, rows)
        expect_identical(planned$devices, 0L)
        expect_identical(planned$graph_access, "packed_direct")
        expect_equal(planned$state_bytes, rows * 24)
        expect_identical(planned$parameters$graph_index_dtype,
            paste0("uint", width * 8))
        writeBin(as.raw(3L), packed$packed_graph$path)
        expect_error(prepare(), "changed")
    }
    expect_identical(built, 2L)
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

test_that("public CUDA t-SNE reuses a complete wide pack after a retry", {
    skip_on_os("windows")
    work <- tempfile("public-wide-tsne-")
    dir.create(work)
    work <- normalizePath(work, winslash = "/", mustWork = TRUE)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    rows <- 2^32 + 1
    make_sparse <- function(path, bytes) {
        stream <- file(path, "wb")
        on.exit(close(stream))
        seek(stream, where = bytes - 1, rw = "write")
        writeBin(as.raw(0L), stream)
        path
    }
    indices <- make_sparse(file.path(work, "neighbors.u64"), 240 * rows)
    values <- make_sparse(file.path(work, "distances.f32"), 120 * rows)
    input <- structure(list(storage = "wide_fixed_knn",
        indices_path = indices, values_path = values,
        validated_input_identity = massive_checkpoint_input_files_identity(
            c(indices, values)),
        validated = TRUE, edge_value = "distance", index_dtype = "uint64",
        n_vertices = rows, n_edges = 30 * rows, k = 30L),
        class = "fastEmbedR_massive_graph")
    init <- massive_matrix(make_sparse(file.path(work, "init.f32"),
        8 * rows), rows, 2L)
    output <- file.path(work, "fit.f32")
    directory <- paste0(output, ".packed-knn")
    attempts <- packs <- 0L
    fail_receipt <- TRUE
    write_checkpoint <- massive_checkpoint_write
    local_mocked_bindings(
        embedding_cuda_available_cpp = function() TRUE,
        massive_tsne_packed_cuda_available_cpp = function() TRUE,
        massive_cuda_memory_cpp = function() list(device = 0L),
        massive_auto_cuda_free = function(...) 100e9,
        massive_disk_available_cpp = function(...) 1e15,
        massive_available_ram_bytes = function() 1e12,
        massive_checkpoint_write = function(state, path) {
            if (fail_receipt) stop("simulated staging write failure")
            write_checkpoint(state, path)
        },
        massive_tsne_pack_corrected_cpp = function(source, output, ...) {
            expect_identical(source, indices)
            packs <<- packs + 1L
            writeBin(as.raw(c(4, 7)), output)
            list(source_sha256 = strrep("a", 64L),
                payload_sha256 = strrep("b", 64L), builder_bytes = 1e6,
                disk_upper_bytes = 1e7, encoded_bytes = 2)
        },
        massive_tsne_optimize_cuda_packed_cpp = function(plan, saved, init) {
            attempts <<- attempts + 1L
            expect_identical(plan$n_vertices, rows)
            expect_identical(plan$graph_access, "packed_direct")
            expect_identical(plan$parameters$graph_index_dtype, "uint64")
            expect_equal(plan$parameters$graph_edge_positions, rows * 30)
            expect_identical(plan$packed_graph$path,
                file.path(directory, "graph.pairs"))
            if (attempts == 1L) stop("simulated device failure")
            make_sparse(plan$output, plan$n_vertices * 8)
            list(fft_grid_size = plan$fft_grid_size, packed_ids = TRUE,
                backend_used = "native_cuda_fft_compact_knn_ids",
                row_index_bits = 64L, elapsed_seconds = 1)
        },
        .package = "fastEmbedR")
    fit <- function(resume = FALSE) tsne(input, perplexity = 30,
        Y_init = init, storage = "file_backed", backend = "cuda",
        n.cores = 3L, memory_limit = list(ram = "256GB", vram = "96GB"),
        output = output, early_exaggeration_iter = 1, n_iter = 1,
        checkpoint = TRUE, resume = resume)
    expect_error(fit(TRUE), "No t-SNE checkpoint")
    expect_identical(packs, 0L)
    expect_error(fit(), "simulated staging write failure")
    expect_false(any(grepl("packed-knn", list.files(work, all.files = TRUE))))
    fail_receipt <- FALSE
    expect_error(fit(), "simulated device failure")
    packed_before <- file.info(file.path(directory, "graph.pairs"))
    final <- fit()
    expect_identical(final$nrow, rows)
    expect_identical(final$resources$optimizer_row_bits, 64L)
    expect_identical(final$resources$graph_feeder, "packed_owner_pairs")
    expect_identical(packs, 2L)
    expect_identical(file.info(file.path(directory, "graph.pairs")),
        packed_before)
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

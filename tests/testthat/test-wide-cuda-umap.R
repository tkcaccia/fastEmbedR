test_that("wide CUDA charges the stored endpoint width against the caps", {
    graph <- list(n_vertices = 2^32 + 31, n_edges = 1e7, storage = "wide_csr",
        index_dtype = "uint64")
    gpu_free <- graph$n_vertices * 12 + 64 * 1024^2 + 24000
    local_mocked_bindings(
        massive_cuda_memory_cpp = function() list(free_bytes = gpu_free),
        .package = "fastEmbedR")
    layout <- graph$n_vertices * 12
    plan <- function(width, ram = 1024^3) massive_umap_cuda_capacity(
        graph, layout, 8192L, ram, 3L, "memory", max_batch = 4000000L,
        wide_index_bytes = width)
    expect_identical(plan(4L), 1500L)
    expect_identical(plan(8L), 1000L)
    expect_error(plan(8L, 128 * 1024^2), "RAM/VRAM budget")
    expect_error(massive_umap_plan_storage(0L, "cuda", graph,
        NULL, "memory"), "Wide CUDA UMAP uses one device")
    controls <- function(rows, dtype) massive_umap_cuda_plan_controls(
        list(n_epochs = 200L), within(graph, {
            n_vertices <- rows
            index_dtype <- dtype
        }), NULL)
    expect_identical(controls(2^32 + 31, "uint64")$wide_index_bytes, 8L)
    expect_identical(controls(2^31, "uint32")$wide_index_bytes, 4L)
    expect_null(controls(2^31 - 1, "uint64")$wide_index_bytes)
    expect_null(controls(1e9, "uint32")$wide_index_bytes)
})

test_that("native wide CUDA follows the same UMAP schedules for both widths", {
    skip_if_not(isTRUE(embedding_cuda_available_cpp()))
    work <- tempfile("cuda-wide-csr-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE))
    n <- 23L
    around <- vapply(seq_len(n), function(row)
        sort((row + c(-3L, -2L, 0L, 1L)) %% n + 1L), integer(4L))
    paths <- file.path(work, c("offsets.u64", "indices.u32",
        "indices.u64", "weights.f32", "init.f32"))
    write_words <- function(values, path, width) {
        values <- as.integer(values)
        words <- if (width == 8L)
            as.integer(rbind(values, 0L)) else as.integer(values)
        writeBin(words, path, size = 4L, endian = "little")
    }
    write_words((0:n) * 4L, paths[[1L]], 8L)
    write_words(around, paths[[2L]], 4L)
    write_words(around, paths[[3L]], 8L)
    separation <- (around - rep(seq_len(n), each = 4L)) %% n
    for (mode in c("binary", "fuzzy")) {
        weights <- if (mode == "binary") rep(1, n * 4L) else
            ifelse(separation %in% c(1L, n - 1L), .75, .5)
        writeBin(weights, paths[[4L]], size = 4L, endian = "little")
        for (dims in 2:3) {
            start <- sin(seq_len(n * dims)) * .1
            writeBin(start, paths[[5L]], size = 4L, endian = "little")
            fit <- function(width, name, bytes = 512 * 1024^2) {
                output <- file.path(work, paste0(mode, dims, name, ".f32"))
                result <- massive_umap_optimize_cuda_cpp(paths[[1L]],
                    paths[[if (width == 8L) 3L else 2L]], paths[[4L]], n,
                    paths[[5L]], "f32", output, 4L, 2L, .01, .1, 1, 7L,
                    1L, 1L, 512 * 1024^2, dimensions = dims,
                    cache_graph = FALSE, device_memory_limit = bytes,
                    wide_index_bytes = width)
                expect_equal(file.size(output), n * dims * 4)
                expect_equal(result$edge_visits, n * 4 * 4)
                if (width > 0L) {
                    expect_identical(result$backend_used,
                        "native_cuda_umap_wide_csr")
                    expect_identical(result$endpoint_index_bits, 8L * width)
                    expect_identical(result$optimizer_row_bits, 64L)
                }
                readBin(output, numeric(), n * dims, size = 4L,
                    endian = "little")
            }
            narrow <- fit(0L, "narrow")
            uint32 <- fit(4L, "uint32")
            uint64 <- fit(8L, "uint64")
            expect_true(all(is.finite(uint64)))
            expect_gt(max(abs(uint64 - start)), 1e-4)
            expect_equal(uint64, uint32, tolerance = 1e-6)
            expect_equal(uint64, narrow, tolerance = 1e-6)
            expect_error(fit(8L, "insufficient", 1), "RAM or VRAM budget")
        }
    }

    resumed_path <- file.path(work, "resumed.f32")
    visited_at_stop <- NULL
    snapshot <- paste0(resumed_path, ".epoch_2.f32")
    checkpoint_fit <- function(start, done, init_path, callback) {
        massive_umap_optimize_cuda_cpp(paths[[1L]], paths[[3L]],
            paths[[4L]], n, init_path, "f32", resumed_path, 4L, 2L,
            .01, .1, 1, 7L, 1L, 1L, 512 * 1024^2, start_epoch = start,
            checkpoint_every = 2L, checkpoint_callback = callback,
            visits_done = done, dimensions = 3L,
            device_memory_limit = 512 * 1024^2, wide_index_bytes = 8L)
    }
    expect_error(checkpoint_fit(0L, 0, paths[[5L]],
        function(epoch, path, positive, negative, visits) {
            expect_identical(epoch, 2L)
            expect_identical(path, snapshot)
            visited_at_stop <<- visits
            stop("simulated interruption")
        }), "simulated interruption")
    expect_false(file.exists(resumed_path))
    expect_equal(file.size(snapshot), n * 12)
    resumed <- checkpoint_fit(2L, visited_at_stop, snapshot, function(...) {})
    expect_equal(resumed$edge_visits, n * 4 * 4)
    expect_equal(readBin(resumed_path, numeric(), n * 3L,
        size = 4L, endian = "little"), uint64, tolerance = 1e-6)

    prefix <- file.path(work, "public")
    files <- paste0(prefix,
        c(".offsets.u64", ".indices.u64", ".weights.f32"))
    expect_true(all(file.copy(paths[c(1L, 3L, 4L)], files)))
    graph <- massive_csr_graph(prefix, n)
    saveRDS(list(version = 1L, method = "umap_fuzzy_union",
        n_vertices = graph$n_vertices, n_edges = graph$n_edges,
        max_degree = graph$max_degree,
        source_k = 4L, hashes = massive_graph_hash(graph$file_identity)),
        paste0(prefix, ".fuzzy.rds"))
    init <- massive_matrix(paths[[5L]], n, 3L)
    result <- umap(massive_fuzzy_graph(prefix, n), n_components = 3L,
        init = init, output = file.path(work, "public.f32"),
        backend = "cuda", chunk_rows = n, memory_limit = "512MB",
        storage = "file_backed")
    expect_true(result$native_backend_used %in%
        c("native_cuda_umap_stream", "native_cuda_umap_cached"))
    expect_identical(result$graph_index$row_id_dtype, "uint64")
    expect_null(result$parameters$wide_index_bytes)
    expect_identical(result$resources$optimizer_row_bits, 32L)
    expect_true(all(is.finite(massive_read_rows(result, 1L, n))))
})

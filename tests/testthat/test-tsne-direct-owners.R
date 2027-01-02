test_that("saved IDs budget two pinned slots per CUDA owner", {
    local_mocked_bindings(massive_auto_cuda_free = function(...) 96 * 1024^3,
        .package = "fastEmbedR")
    graph <- list(n_vertices = 1e9, n_edges = 30e9,
        weight_method = "tsne_uniform_ids")
    budget <- list(ram = "1GB", vram = "48GB")
    buffers <- massive_tsne_cuda_buffers(graph, 2L, 1024L, "stream",
        1024^3, budget, 0:1)
    batch <- buffers$edge_capacity
    expect_gt(batch, 0)
    expect_equal(batch %% 30, 0)
    expect_equal(buffers$peak_ram, 64 * 1024^2 + 2 * 8 * batch)
    expect_gt(buffers$cache_budget, 0)
    expect_lt(buffers$cache_budget, graph$n_edges * 4 / 2)
    expect_equal(buffers$peak_vram + buffers$cache_budget, 48 * 1024^3)
    expect_error(massive_tsne_cuda_buffers(graph, 2L, 1024L, "stream",
        1024^3, list(ram = "1GB", vram = "16GB"), 0:1), "VRAM budget")
})

test_that("direct CUDA work counts include partial owners after resume", {
    graph <- list(n_vertices = 1000000001, n_edges = 30000000030,
        weight_method = "tsne_uniform_ids")
    plan <- list(devices = 1:0, early_iter = 2L, normal_iter = 3L)
    saved <- list(iteration = 2L)
    work <- 30 * 3 * c(500000001, 500000000)
    fit <- list(backend_used = "native_cuda_fft_graph_coordinated_nccl",
        devices = 1:0, compact_ids = TRUE, iterations = 5L,
        resumed_from_iteration = 2L, per_device_attraction_edges = work,
        per_device_expected_edges = work,
        stage_seconds = list(repulsion_enqueue = 1, graph_visit = 2,
            attraction_sync = 3, update_sync = 4, output_write = 5))
    validate <- function() massive_tsne_validate_cuda_fit(plan, graph,
        fit, saved)
    expect_silent(validate())
    fit$compact_ids <- FALSE
    expect_error(validate(), "did not visit every graph edge")
    fit$compact_ids <- TRUE
    fit$per_device_attraction_edges <- rev(work)
    fit$per_device_expected_edges <- rev(work)
    expect_error(validate(), "did not visit every graph edge")
})

test_that("two CUDA owners stream and cache disjoint saved KNN rows", {
    skip_if_not(embedding_cuda_available_cpp() &&
        massive_cuda_device_count_cpp() >= 2L && massive_nccl_available_cpp())
    work <- tempfile("tsne-ids-owners-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE))
    n <- 97L
    prefix <- file.path(work, "knn")
    ids <- outer(1:30, 0:(n - 1L), "+") %% n + 1L
    writeBin(as.integer(ids), paste0(prefix, ".indices.u32"),
        size = 4L, endian = "little")
    writeBin(rep(.25, n * 30), paste0(prefix, ".distances.f32"),
        size = 4L, endian = "little")
    knn <- massive_knn_graph(prefix, n, 30L)
    initial <- file.path(work, "init.f32")
    set.seed(831L)
    writeBin(rnorm(2L * n, sd = .01), initial, size = 4L, endian = "little")
    init <- massive_matrix(initial, n, 2L)
    budget <- list(ram = "2GB", vram = "1GB")
    weighted <- massive_tsne_affinities(knn, 30L, file.path(work, "weights"),
        memory_limit = budget)
    reference <- massive_tsne_optimize(weighted, init,
        file.path(work, "reference.f32"), early_exaggeration_iter = 1L,
        n_iter = 1L, learning_rate = 1, max_step_norm = 5,
        backend = "cuda", memory_limit = budget)
    buffers <- massive_tsne_cuda_buffers
    for (cache in c(0L, 10L, 49L)) {
        actual <- with_mocked_bindings(
            tsne(knn, Y_init = init, perplexity = 30L, backend = "cuda",
                devices = 1:0, storage = "file_backed", n.cores = 2L,
                output = file.path(work, paste0(cache, ".f32")),
                early_exaggeration_iter = 1L, n_iter = 1L, learning_rate = 1,
                memory_limit = budget),
            massive_tsne_direct_access = function(...) list(
                mode = if (cache == 49L) "mmap" else "stream"),
            massive_tsne_cuda_buffers = function(...) {
                plan <- buffers(...)
                plan$cache_budget <- cache * 120
                plan$edge_capacity <- 7L * 30L
                plan
            }, .package = "fastEmbedR")
        stats <- actual$resources
        cached <- min(n, 2 * cache)
        expect_identical(stats$graph_feeder, "concurrent_owner_compact_ids")
        expect_equal(stats$compact_cached_rows, cached)
        expect_equal(stats$per_device_attraction_edges, 60 * c(49, 48))
        expect_equal(stats$graph_upload_payload_bytes, 120 * (2 * n - cached))
        expect_equal(stats$compact_graph_io$streamed_bytes,
            240 * (n - cached))
        expect_equal(massive_read_rows(actual, 1L, n),
            massive_read_rows(reference, 1L, n), tolerance = 1e-4)
    }
})

test_that("the saved rank-30 API passes only IDs to coordinated CUDA", {
    work <- tempfile("tsne-direct-public-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE))
    n <- 97L
    prefix <- file.path(work, "knn")
    ids <- outer(1:30, 0:(n - 1L), "+") %% n + 1L
    file <- paste0(prefix, ".indices.u32")
    writeBin(as.integer(ids), file, size = 4L, endian = "little")
    writeBin(rep(.25, n * 30), paste0(prefix, ".distances.f32"),
        size = 4L, endian = "little")
    knn <- massive_knn_graph(prefix, n, 30L)
    path <- file.path(work, "init.f32")
    writeBin(seq_len(2L * n) / 1000, path, size = 4L, endian = "little")
    init <- massive_matrix(path, n, 2L)
    local_mocked_bindings(
        embedding_cuda_available_cpp = function() TRUE,
        massive_tsne_devices = function(devices, ...) devices,
        massive_cuda_device_uuids = function(...) c("GPU-B", "GPU-A"),
        massive_auto_cuda_free = function(...) 8 * 1024^3,
        massive_tsne_optimize_cuda_cpp = function(...) {
            args <- list(...)
            expect_identical(args[[1L]], "")
            expect_identical(args[[2L]], normalizePath(file))
            expect_identical(args[[3L]], "")
            expect_identical(args[[24L]], 1:0)
            expect_gt(args[[25L]], 0)
            stop("reached coordinated CUDA")
        }, .package = "fastEmbedR")
    expect_error(tsne(knn, Y_init = init, perplexity = 30L, backend = "cuda",
        devices = 1:0, storage = "file_backed", n.cores = 2L,
        output = file.path(work, "out.f32"), early_exaggeration_iter = 1L,
        n_iter = 1L, memory_limit = list(ram = "2GB", vram = "1GB")),
        "reached coordinated CUDA")
})

test_that("streamed ID repairs survive a two-GPU t-SNE restart", {
    work <- tempfile("tsne-ids-repair-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE))
    n <- 97L
    ids <- outer(1:30, 0:(n - 1L), "+") %% n + 1L
    direct <- function(ids, name) {
        path <- file.path(work, paste0(name, ".u32"))
        writeBin(as.integer(ids), path, size = 4L, endian = "little")
        massive_tsne_direct_ids(path, n, 30L, 30L)
    }
    graph <- direct(ids, "original")
    rows <- c(49L, 50L, 97L)
    ids[30, rows] <- rows - 1L
    graph$neighbor_corrections <- list(rows = rows,
        ids = matrix(rows - 1L), distances = matrix(rep(1, 3L)))
    distance <- file.path(work, "original.distances.f32")
    d <- matrix(0.25, nrow = 30L, ncol = n)
    d[1L, rows] <- 0
    writeBin(as.numeric(d), distance, size = 4L, endian = "little")
    graph$neighbor_repair <- list(slots = 1L, changed_rows = 3L,
        groups = 3L, scanned_zero_rows = 3L, search_passes = 1L,
        search_backend = "cpu_exact",
        source_graph = massive_checkpoint_input_files_identity(
            c(graph$indices_path, distance)))
    expect_identical(embedding_graph_corrections(graph),
        graph$neighbor_corrections)
    skip_if_not(embedding_cuda_available_cpp() &&
        massive_cuda_device_count_cpp() >= 2L && massive_nccl_available_cpp())
    path <- file.path(work, "init.f32")
    set.seed(314L)
    writeBin(rnorm(2L * n, sd = .01), path, size = 4L, endian = "little")
    init <- massive_matrix(path, n, 2L)
    buffers <- massive_tsne_cuda_buffers
    local_mocked_bindings(
        massive_tsne_direct_access = function(...) list(mode = "stream"),
        massive_tsne_cuda_buffers = function(...) {
            plan <- buffers(...)
            plan$cache_budget <- 10 * 120
            plan$edge_capacity <- 7L * 30L
            plan
        }, .package = "fastEmbedR")
    fit <- function(input, name, devices, resume = FALSE)
        massive_tsne_optimize(input, init,
            file.path(work, paste0(name, ".f32")),
            early_exaggeration_iter = 1L, n_iter = 1L, learning_rate = 1,
            memory_limit = list(ram = "2GB", vram = "1GB"), backend = "cuda",
            checkpoint = length(devices) > 1L, checkpoint_every = 1L,
            resume = resume, devices = devices)
    reference <- fit(direct(ids, "patched"), "one", 0L)
    commit <- massive_tsne_checkpoint_commit
    expect_error(with_mocked_bindings(fit(graph, "two", 1:0),
        massive_tsne_checkpoint_commit = function(...) {
            commit(...)
            stop("interrupted after commit")
        }, .package = "fastEmbedR"), "interrupted after commit")
    actual <- fit(graph, "two", 1:0, TRUE)
    expect_equal(actual$parameters$resumed_from_iteration, 1L)
    expect_true(actual$resources$neighbor_corrections_applied)
    expect_equal(actual$resources$per_device_attraction_edges, 30 * c(49, 48))
    expect_equal(massive_read_rows(actual, 1L, n),
        massive_read_rows(reference, 1L, n), tolerance = 1e-4)
    expect_error(with_mocked_bindings(fit(graph, "final", 1:0),
        massive_tsne_checkpoint_commit = function(...) {
            commit(...)
            if (list(...)[[5L]] == 2L) stop("final checkpoint saved")
        }, .package = "fastEmbedR"), "final checkpoint saved")
    final <- fit(graph, "final", 1:0, TRUE)
    expect_equal(final$parameters$resumed_from_iteration, 2L)
    expect_equal(final$resources$per_device_attraction_edges, c(0, 0))
    expect_equal(final$resources$owner_wall_seconds, 0)
    expect_equal(massive_read_rows(final, 1L, n),
        massive_read_rows(reference, 1L, n), tolerance = 1e-4)
})

test_that("CUDA row owners reject invalid widths or missing collectives", {
    graph <- structure(list(weight_method = "tsne_uniform_ids",
        index_dtype = "uint32", n_vertices = 97, n_edges = 2910,
        k = 30L, perplexity = 30), class = "fastEmbedR_massive_graph")
    init <- structure(list(format = "f32", nrow = 97L, ncol = 2L),
        class = "fastEmbedR_massive_matrix")
    local_mocked_bindings(embedding_cuda_available_cpp = function() TRUE,
        massive_cuda_device_count_cpp = function() 2L,
        massive_nccl_available_cpp = function() FALSE,
        .package = "fastEmbedR")
    run <- function(g, y = init, devices = 0:1) {
        massive_tsne_optimize(g, y, tempfile(), backend = "cuda",
            devices = devices, memory_limit = list(ram = "2GB", vram = "1GB"))
    }
    change <- function(...) utils::modifyList(graph, list(...))
    expect_error(run(graph), "requires NCCL.*no fallback")
    expect_error(run(graph, devices = c(0L, 0L)), "distinct")
    expect_error(run(graph, utils::modifyList(init, list(ncol = 3L))),
        "2D CUDA")
    expect_error(run(change(perplexity = 10)), "perplexity")
    expect_error(run(change(n_edges = 2911)), "perplexity")
    expect_error(run(change(index_dtype = "uint64")),
        "signed 32-bit rows")
    expect_error(run(change(packed_graph = list(path = "x"))),
        "needs one device")
    graph$n_vertices <- init$nrow <- 2^31
    expect_error(run(graph), "signed 32-bit rows")
})

test_that("staging counts only the owners with uncached rows", {
    plan <- list(devices = 0:1, edge_capacity = 210, n_vertices = 97,
        peak_vram = 1024, graph_access = "stream")
    for (cache in c(0, 47, 48, 49)) {
        active <- sum(c(49, 48) > cache)
        fit <- list(compact_ids = TRUE, compact_stream_owners = active,
            compact_cached_rows = min(97, 2 * cache), cached_csr_edges = 0,
            device_graph_cache_bytes = 120 * cache)
        resources <- massive_tsne_cuda_resources(list(), plan, fit)
        expect_equal(resources$pinned_batch_bytes, active * 8 * 210)
        expect_equal(resources$estimated_peak_vram_bytes, 1024 + 120 * cache)
    }
})

test_that("only a completed CUDA t-SNE checkpoint permits zero owner time", {
    out <- tempfile(fileext = ".f32")
    on.exit(unlink(out))
    writeBin(rep(0, 200), out, size = 4L)
    plan <- list(devices = 0:1, early_iter = 250L, normal_iter = 500L,
        parameters = list(), backend = "cuda", output = out)
    recover <- function(iteration, wall) {
        saved <- list(every = 1L, iteration = iteration,
            prior_elapsed_seconds = 7)
        fit <- list(owner_wall_seconds = wall, elapsed_seconds = 1)
        massive_tsne_result(plan, list(n_vertices = 100L, n_edges = 3000),
            list(ncol = 2L), fit, saved)
    }
    result <- recover(750L, 0)
    expect_identical(result$resources$owner_wall_seconds, 0)
    expect_equal(result$elapsed_seconds, 8)
    expect_error(recover(749L, 0), "owner wall time")
    for (bad in list(NULL, Inf, NA_real_, -1, "0", c(0, 0)))
        expect_error(recover(750L, bad), "owner wall time")
})

test_that("saved IDs distribute compact grid deposits and interpolation", {
    skip_if_not(embedding_cuda_available_cpp() &&
        massive_cuda_device_count_cpp() >= 2L && massive_nccl_available_cpp())
    old <- Sys.getenv("FASTEMBEDR_TSNE_FFT_GRID", NA_character_)
    on.exit(if (is.na(old)) Sys.unsetenv("FASTEMBEDR_TSNE_FFT_GRID") else
        Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = old), add = TRUE)
    Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = "32")
    work <- tempfile("tsne-file-grid-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    n <- 8193L
    ids <- file.path(work, "ids.u32")
    xy <- file.path(work, "start.f32")
    # Cross the owner boundary in every row and leave a short last owner.
    graph <- outer(4093:4122, 0:(n - 1L), "+") %% n + 1L
    writeBin(as.integer(graph), ids, size = 4L, endian = "little")
    set.seed(3167L)
    start <- rnorm(2L * n, sd = 0.15)
    writeBin(start, xy, size = 4L, endian = "little")
    input <- massive_tsne_direct_ids(ids, n, 30L, 30L)
    init <- massive_matrix(xy, n, 2L)
    run <- function(gpus, name, save = FALSE, resume = FALSE)
        massive_tsne_optimize(input, init,
        file.path(work, name), early_exaggeration_iter = 1L, n_iter = 2L,
        learning_rate = 20, backend = "cuda", devices = gpus,
        checkpoint = save, checkpoint_every = 1L, resume = resume,
        memory_limit = list(ram = "2GB", vram = "1GB"))
    control <- run(0L, "control.f32")
    expect_null(control$resources$owner_grid)
    compare <- function(x) {
        info <- x$resources
        expect_equal(info$per_device_repulsion_rows, c(4097, 4096))
        expect_equal(info$owner_grid$deposition_rows, c(4097, 4096))
        expect_equal(info$owner_grid$reduce_input_bytes_per_device, 24576)
        expect_equal(info$owner_grid$broadcast_bytes, 12320)
        expect_equal(info$per_device_attraction_edges, 90 * c(4097, 4096))
        times <- info$owner_grid$interpolation_update_seconds
        expect_true(length(times) == 2L && all(is.finite(times) & times > 0))
        reference <- massive_read_rows(control, 1L, n)
        layout <- massive_read_rows(x, 1L, n)
        expect_true(all(is.finite(layout)))
        expect_lt(tsne_relative_l2(layout - matrix(start, n, 2L, byrow = TRUE),
            reference - matrix(start, n, 2L, byrow = TRUE)), 0.002)
    }
    compare(run(1:0, "cached.f32"))
    buffers <- massive_tsne_cuda_buffers
    local_mocked_bindings(
        massive_tsne_direct_access = function(...) list(mode = "stream"),
        massive_tsne_cuda_buffers = function(...) {
            plan <- buffers(...)
            plan$cache_budget <- 120 * 1000
            plan$edge_capacity <- 30 * 192
            plan
        }, .package = "fastEmbedR")
    streamed <- run(0:1, "streamed.f32")
    expect_gt(streamed$resources$compact_graph_io$streamed_bytes, 0)
    compare(streamed)
    commit <- massive_tsne_checkpoint_commit
    expect_error(with_mocked_bindings(run(0:1, "resume.f32", TRUE),
        massive_tsne_checkpoint_commit = function(...) {
            commit(...)
            stop("saved owner grid")
        }, .package = "fastEmbedR"), "saved owner grid")
    resumed <- run(0:1, "resume.f32", TRUE, TRUE)
    expect_equal(resumed$parameters$resumed_from_iteration, 1L)
    expect_equal(resumed$resources$owner_grid$deposition_rows, c(4097, 4096))
    expect_equal(massive_read_rows(resumed, 1L, n),
        massive_read_rows(streamed, 1L, n), tolerance = 1e-4)
    Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = "64")
    small <- run(0:1, "no-grid-scratch.f32")
    expect_null(small$resources$owner_grid)
    expect_equal(small$resources$per_device_repulsion_rows, c(n, 0))
})

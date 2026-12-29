test_that("resident UMAP retains selected CUDA UUIDs in native order", {
    record <- fastEmbedR:::record_resident_umap_fit
    devices <- c(3L, 0L)
    ids <- c("GPU-00112233-4455-6677-8899-AABBCCDDEEFF",
        "GPU-FFEEDDCC-BBAA-9988-7766-554433221100")
    setup <- function(value, order = devices) {
        out <- list(gpu_devices = order, gpu_identity = value)
        record(list(), out, devices, FALSE)$gpu_identity
    }
    with_mocked_bindings({
        expect_identical(setup(ids), ids)
        expect_error(setup(ids, rev(devices)), "identities")
        expect_error(setup(ids[1L]), "identities")
        expect_error(setup(rep(ids[1L], 2L)), "identities")
        expect_error(setup(c(NA, ids[2L])), "identities")
        expect_error(setup(tolower(ids)), "identities")
        expect_error(setup(c(1L, 2L)), "identities")
        zero <- "GPU-00000000-0000-0000-0000-000000000000"
        expect_error(setup(c(ids[1L], zero)), "identities")
        expect_error(setup(NULL), "survey")
    }, massive_cuda_device_uuids = function(...) stop("survey"),
        .package = "fastEmbedR")
})

test_that("resident UMAP uses coordinated CUDA for both public APIs", {
    n <- 8L
    indices <- cbind(c(2:n, 1L), c(3:n, 1L, 2L))
    distances <- matrix(rep(c(0.2, 0.4), n), nrow = n)
    initial <- matrix(seq_len(2L * n) / 10000, nrow = n)
    calls <- 0L
    with_mocked_bindings({
        fit <- umap_knn(indices, distances, backend = "cuda",
            devices = c(0L, 1L))
        cfg <- attr(fit, "fastEmbedR_config")
        expect_identical(calls, 1L)
        expect_identical(cfg$optimizer,
            "cuda_resident_umap_coordinated_nccl")
        expect_identical(cfg$gpu_devices, c(0L, 1L))
        expect_identical(cfg$gpu_identity, c("GPU-A", "GPU-B"))
        expect_identical(cfg$graph_cache$graph_cache_mode,
            "resident_device_shards")
        expect_identical(cfg$graph_cache$graph_cache_bytes, 128)
        expect_identical(cfg$layout_transfer_buffer_bytes, 64)
        expect_identical(cfg$layout_download_seconds, 0.001)
        expect_lt(max(abs(as.vector(as.numeric(fit)) -
            as.vector(initial))), 1e-6)
        one <- umap(list(indices = indices, distances = distances),
            backend = "cuda", devices = c(0L, 1L))
        expect_identical(calls, 2L)
        expect_identical(one$parameters$gpu_devices, c(0L, 1L))
        expect_identical(one$parameters$graph_cache$graph_cache_mode,
            "resident_device_shards")
    },
    massive_nccl_available_cpp = function() TRUE,
    massive_validate_devices = function(devices, ...) devices,
    massive_cuda_device_uuids = function(...)
        c("GPU-A", "GPU-B"),
    initialize_umap_cuda_csr = function(graph, n_components, cfg, seed)
        structure(initial, backend = "native_cuda_cached_spectral"),
    umap_cuda_optimize_csr_multigpu_cpp = function(...) {
        args <- list(...)
        calls <<- calls + 1L
        list(Y = args[[4L]],
            optimizer = "cuda_resident_umap_coordinated_nccl",
            gpu_devices = args[[11L]],
            per_device_edge_visits = c(10, 10),
            delta_scale = 256,
            graph_cache_mode = "resident_device_shards",
            graph_cache_bytes = 128,
            layout_transfer_buffer_bytes = 64,
            layout_download_seconds = 0.001,
            synchronization_seconds = 0.01)
    }, .package = "fastEmbedR")
})

test_that("resident UMAP materializes native GPU KNN in host RAM", {
    n <- 8L
    indices <- cbind(c(2:n, 1L), c(3:n, 1L, 2L))
    distances <- matrix(rep(c(0.2, 0.4), n), nrow = n)
    initial <- matrix(seq_len(2L * n) / 10000, nrow = n)
    fake <- structure(list(), class = "fake_gpu_knn")
    conversions <- 0L
    with_mocked_bindings({
        fit <- umap_knn(fake, backend = "cuda",
            devices = c(0L, 1L))
        cfg <- attr(fit, "fastEmbedR_config")
        expect_identical(conversions, 1L)
        expect_true(cfg$knn_materialized_for_gpu)
        expect_identical(cfg$optimizer,
            "cuda_resident_umap_coordinated_nccl")
        expect_identical(cfg$graph_cache$graph_cache_mode,
            "staged_batches")
    },
    fastembedr_is_gpu_knn = function(x)
        inherits(x, "fake_gpu_knn"),
    fastembedr_gpu_knn_info = function(x)
        list(n = n, k = 2L),
    fastembedr_gpu_knn_to_host = function(x) {
        conversions <<- conversions + 1L
        list(indices = indices, distances = distances)
    },
    massive_nccl_available_cpp = function() TRUE,
    massive_validate_devices = function(devices, ...) devices,
    massive_cuda_device_uuids = function(...)
        c("GPU-A", "GPU-B"),
    initialize_umap_cuda_csr = function(graph, n_components, cfg, seed)
        structure(initial, backend = "native_cuda_cached_spectral"),
    umap_cuda_optimize_csr_multigpu_cpp = function(...) {
        args <- list(...)
        list(Y = args[[4L]],
            optimizer = "cuda_resident_umap_coordinated_nccl",
            gpu_devices = args[[11L]],
            per_device_edge_visits = c(10, 10),
            delta_scale = 256,
            graph_cache_mode = "staged_batches",
            graph_cache_bytes = 0,
            synchronization_seconds = 0.01)
    }, .package = "fastEmbedR")
})

test_that("resident UMAP devices reject a CPU backend", {
    indices <- cbind(c(2:8, 1L), c(3:8, 1L, 2L))
    distances <- matrix(0.2, 8L, 2L)
    expect_error(umap_knn(indices, distances, backend = "cpu",
        devices = c(0L, 1L)), "requires CUDA")
})

test_that("coordinated CUDA receives wide binary 3D graph types", {
    skip_if_not_installed("float")
    rows <- 36L
    width <- 6L
    indices <- outer(seq_len(rows), seq_len(width),
        function(i, j) (i + 2L * j - 1L) %% rows + 1L)
    distances <- matrix(rep(seq_len(width), each = rows),
        rows, width)
    prepared <- prepare_umap_knn(indices, distances,
        graph_mode = "binary", backend = "cpu")
    prepared$graph <- fastEmbedR:::umap_build_csr_graph(
        indices, NULL, 0L, width, width, 1L,
        graph_mode = "binary", allow_wide = TRUE,
        force_wide = TRUE)
    prepared$config$csr_offset_dtype <- "uint64"
    prepared$config$graph_offset_dtype <- "uint64"
    observed <- FALSE
    with_mocked_bindings({
        fit <- umap_knn(prepared, n_components = 3L,
            backend = "cuda", devices = c(0L, 1L))
        expect_true(observed)
        expect_identical(dim(fit), c(rows, 3L))
        expect_s4_class(fit, "float32")
        expect_identical(attr(fit,
            "fastEmbedR_config")$csr_offset_dtype, "uint64")
    },
    massive_nccl_available_cpp = function() TRUE,
    massive_validate_devices = function(devices, ...) devices,
    massive_cuda_device_uuids = function(...)
        c("GPU-A", "GPU-B"),
    initialize_umap_cuda_csr = function(graph, n_components, cfg, seed)
        structure(matrix(seq_len(rows * 3L) / 10000, rows, 3L),
            backend = "native_cuda_cached_spectral"),
    umap_cuda_optimize_csr_multigpu_cpp = function(...) {
        args <- list(...)
        observed <<- is.double(args[[1L]]) &&
            inherits(args[[3L]], "float32")
        list(Y = float::fl(args[[4L]]),
            optimizer = "cuda_resident_umap_coordinated_nccl",
            gpu_devices = args[[11L]],
            per_device_edge_visits = c(10, 10),
            delta_scale = 256,
            synchronization_seconds = 0.01)
    }, .package = "fastEmbedR")
})

test_that("wide prepared CUDA selects the current GPU automatically", {
    skip_if_not_installed("float")
    rows <- 36L
    width <- 6L
    indices <- outer(seq_len(rows), seq_len(width),
        function(i, j) (i + 2L * j - 1L) %% rows + 1L)
    distances <- matrix(rep(seq_len(width), each = rows),
        rows, width)
    prepared <- prepare_umap_knn(indices, distances,
        graph_mode = "binary", backend = "cpu")
    prepared$graph <- fastEmbedR:::umap_build_csr_graph(
        indices, NULL, 0L, width, width, 1L,
        graph_mode = "binary", allow_wide = TRUE,
        force_wide = TRUE)
    initial <- matrix(seq_len(rows * 3L) / 10000,
        rows, 3L)
    called <- FALSE
    with_mocked_bindings({
        fit <- umap_knn(prepared, n_components = 3L,
            backend = "cuda")
        cfg <- attr(fit, "fastEmbedR_config")
        expect_true(called)
        expect_identical(cfg$csr_offset_dtype, "uint64")
        expect_identical(cfg$gpu_devices, 1L)
        expect_identical(cfg$gpu_identity, "GPU-X")
        expect_s4_class(fit, "float32")
    },
    massive_cuda_device_cpp = function() 1L,
    massive_nccl_available_cpp = function() TRUE,
    massive_validate_devices = function(devices, ...) devices,
    massive_cuda_device_uuids = function(...) "GPU-X",
    initialize_umap_cuda_csr = function(graph, n_components, cfg, seed)
        structure(matrix(seq_len(rows * 3L) / 10000, rows, 3L),
            backend = "native_cuda_cached_spectral"),
    umap_cuda_optimize_csr_multigpu_cpp = function(...) {
        args <- list(...)
        called <<- is.double(args[[1L]]) &&
            inherits(args[[3L]], "float32") &&
            identical(args[[11L]], 1L)
        list(Y = float::fl(initial),
            optimizer = "cuda_resident_umap_coordinated_nccl",
            gpu_devices = 1L,
            per_device_edge_visits = 10,
            delta_scale = 256,
            synchronization_seconds = 0.01)
    }, .package = "fastEmbedR")
})

test_that("wide fuzzy CUDA initializes from the existing CSR graph", {
    skip_if_not_installed("float")
    rows <- 36L
    width <- 6L
    indices <- outer(seq_len(rows), seq_len(width),
        function(i, j) (i + 2L * j - 1L) %% rows + 1L)
    distances <- float::fl(matrix(rep(seq_len(width), each = rows),
        rows, width))
    prepared <- prepare_umap_knn(indices, distances, backend = "cpu")
    prepared$graph <- fastEmbedR:::umap_build_csr_graph(
        indices, distances, 0L, width, width, 1L,
        allow_wide = TRUE, force_wide = TRUE)
    expected <- matrix(seq_len(2L * rows) / 10000, rows, 2L)
    native_limit <- FALSE
    run <- function() {
        previous <- options(fastEmbedR.cuda_wide_csr_build = TRUE,
            fastEmbedR.cuda_wide_csr_reuse = FALSE)
        on.exit(options(previous))
        umap_knn(prepared, backend = "cuda", n.cores = 1L,
            devices = c(0L, 1L))
    }
    with_mocked_bindings({
        fit <- run()
        meta <- attr(fit, "fastEmbedR_config")
        expect_identical(meta$init_backend, "cuda_wide_csr_diffusion")
        expect_identical(meta$init_resources$device_rows, c(18L, 18L))
        expect_false(meta$initialization_reuse_hit)

        native_limit <- TRUE
        expect_error(run(), "initialization exceeds the device budget")
    },
    massive_nccl_available_cpp = function() TRUE,
    massive_validate_devices = function(devices, ...) devices,
    massive_cuda_device_uuids = function(...) c("GPU-A", "GPU-B"),
    spectral_knn_init = function(...) stop("KNN affinity rebuild"),
    umap_cuda_init_csr_wide_cpp = function(offsets, neighbors, weights,
            iterations, seed, devices, device_limit) {
        expect_identical(neighbors, prepared$graph$neighbors)
        expect_identical(weights, prepared$graph$weights)
        expect_identical(devices, c(0L, 1L))
        if (!native_limit)
            list(layout = expected, device_rows = c(18L, 18L))
    },
    umap_cuda_optimize_csr_multigpu_cpp = function(...) {
        args <- list(...)
        expect_identical(args[[4L]], expected)
        expect_identical(args[[11L]], c(0L, 1L))
        list(Y = args[[4L]], optimizer = "cuda_resident_umap_coordinated_nccl",
            gpu_devices = args[[11L]], per_device_edge_visits = c(10, 10),
            delta_scale = 256, synchronization_seconds = 0.01)
    }, .package = "fastEmbedR")
})

test_that("native CUDA wide diffusion matches the CPU initialization", {
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    rows <- 257L
    indices <- outer(seq_len(rows), seq_len(4L), function(i, j) {
        (i + j - 1L) %% rows + 1L
    })
    distances <- float::fl(matrix(rep(seq_len(4L), each = rows), rows))
    graph <- fastEmbedR:::umap_build_csr_graph(
        indices, distances, 0L, 4L, 4L, 1L,
        allow_wide = TRUE, force_wide = TRUE)
    expected <- fastEmbedR:::fast_knn_umap_csr_wide_diffusion_cpp(
        graph$offsets, graph$neighbors, graph$weights, 20L, 1L, 42L)
    cards <- min(2L, fastEmbedR:::massive_cuda_device_count_cpp())
    skip_if(cards < 1L)
    devices <- seq_len(cards) - 1L
    actual <- fastEmbedR:::umap_cuda_init_csr_wide_cpp(
        graph$offsets, graph$neighbors, graph$weights, 20L, 42L,
        devices, Inf)
    expect_equal(actual$layout, unname(as.matrix(expected)),
        tolerance = 1e-6, ignore_attr = TRUE)
    expect_equal(sum(actual$device_rows), rows)
    expect_true(all(actual$device_rows > 0L))
    expect_equal(sum(actual$device_edges), graph$nnz)
    fit <- function(limit) fastEmbedR:::umap_cuda_init_csr_wide_cpp(
        graph$offsets, graph$neighbors, graph$weights, 20L, 42L,
        devices, limit)
    limit <- actual$resources[["max_device_workspace_bytes"]]
    expect_identical(fit(limit)$layout, actual$layout)
    expect_null(fit(limit - 1))
    expect_null(fastEmbedR:::umap_cuda_init_csr_wide_cpp(
        graph$offsets, graph$neighbors, graph$weights, 20L, 42L,
        devices, 64))
})

test_that("retained CUDA layout matches exported diffusion and scale", {
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    cards <- min(2L, fastEmbedR:::massive_cuda_device_count_cpp())
    skip_if(cards < 1L)
    # On two cards, the 513/512 split leaves one empty reduction block.
    n <- 1025L
    k <- 4L
    devices <- rev(seq_len(cards) - 1L)
    ids <- outer(seq_len(n), seq_len(k), function(i, j)
        (i + j - 1L) %% n + 1L)
    distances <- float::fl(matrix(rep(seq_len(k), each = n), n))
    graph <- fastEmbedR:::umap_build_csr_graph(ids, distances, 0L, k, k,
        1L, allow_wide = TRUE, force_wide = TRUE)
    for (iterations in c(3L, 4L)) {
        initial <- fastEmbedR:::umap_cuda_init_csr_wide_cpp(
            graph$offsets, graph$neighbors, graph$weights, iterations,
            42L, 0L, Inf)$layout
        for (target in c(NA_real_, 5)) {
            # Epoch zero clamps coordinates without applying edge updates.
            fit <- fastEmbedR:::umap_cuda_optimize_csr_multigpu_cpp(
                graph$offsets, graph$neighbors, graph$weights, NULL,
                1L, 5L, 1, 0.1, 1, 42L, devices, iterations, target, Inf)
            expected <- if (is.na(target)) initial else scale(initial) * target
            expected <- pmin(pmax(expected, -16), 16)
            info <- fit$initialization_resources
            expect_identical(info$device_rows,
                if (cards > 1L) c(513L, 512L) else n)
            expect_true(info$layout_reused_on_device)
            expect_true(info$csr_uploaded)
            # Global current, owner-local next and two statistics buffers.
            aligned <- function(x) 256 * ceiling(x / 256)
            graph_bytes <- aligned(8 * (info$device_rows + 1)) +
                2 * aligned(4 * pmax(1, info$device_edges))
            block <- ceiling(n / cards)
            scratch <- aligned(8 * block * cards) + aligned(8 * block) +
                aligned(40 * ceiling(block / 256)) + aligned(40)
            expect_equal(info$resources[["max_device_workspace_bytes"]],
                max(graph_bytes) + scratch)
            expect_named(info$resources, c("setup_upload", "diffusion",
                "scale_on_device", "max_device_workspace_bytes"))
            expect_named(info$setup_seconds, c("device_checks", "nccl_startup",
                "allocation_and_upload"))
            expect_true(all(unlist(info$setup_seconds) >= 0))
            expect_equal(sum(unlist(info$setup_seconds)),
                info$resources[["setup_upload"]], tolerance = 1e-12)
            if (cards == 1L) expect_equal(info$setup_seconds$nccl_startup, 0)
            expect_identical(info$nccl_reused_in_optimizer, cards > 1L)
            expect_identical(info$normalization, if (cards > 1L)
                "sharded_global_moments" else "device_global_moments")
            expect_equal(as.matrix(float::dbl(fit$Y)), expected,
                tolerance = 2e-6, ignore_attr = TRUE)
        }
    }
})

test_that("CUDA wide dispatch checks large edge bounds without allocation", {
    small <- structure(list(n = 1000000L, k = 30L),
        class = "fake_gpu_knn")
    large <- structure(list(n = 50000000L, k = 30L),
        class = "fake_gpu_knn")
    with_mocked_bindings({
        expect_false(fastEmbedR:::umap_cuda_wide_needed(small, NULL))
        expect_true(fastEmbedR:::umap_cuda_wide_needed(large, NULL))
    },
    fastembedr_is_gpu_knn = function(x)
        inherits(x, "fake_gpu_knn"),
    fastembedr_gpu_knn_info = function(x) x,
    .package = "fastEmbedR")
})

test_that("CUDA wide UMAP keeps initializer CSR for the optimizer", {
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    skip_if(fastEmbedR:::massive_cuda_device_count_cpp() < 1L)
    skip_if_not_installed("float")
    n <- 257L
    k <- 4L
    indices <- outer(seq_len(n), seq_len(k), function(i, j)
        (i + j - 1L) %% n + 1L)
    distances <- float::fl(matrix(rep(seq_len(k), each = n), n))
    prepared <- prepare_umap_knn(indices, distances, backend = "cpu")
    prepared$graph <- fastEmbedR:::umap_build_csr_graph(
        indices, distances, 0L, k, k, 1L,
        allow_wide = TRUE, force_wide = TRUE)
    run <- function(retain, limit = "available", build = TRUE) {
        previous <- options(fastEmbedR.cuda_wide_csr_reuse = retain,
            fastEmbedR.cuda_wide_csr_build = build, memory_limit = limit)
        on.exit(options(previous))
        umap_knn(prepared, backend = "cuda", devices = 0L, n.cores = 1L,
            seed = 44L)
    }
    baseline <- run(FALSE)
    retained <- run(TRUE)
    a <- attr(baseline, "fastEmbedR_config")
    b <- attr(retained, "fastEmbedR_config")
    expect_identical(b$optimizer, "cuda_resident_umap_coordinated")
    expect_identical(b$optimizer, a$optimizer)
    expect_identical(a$synchronization_seconds, 0)
    expect_identical(b$synchronization_seconds, 0)
    expect_identical(b$init_backend, "cuda_wide_csr_diffusion")
    expect_identical(b$graph_cache$graph_cache_mode, "retained_device_csr")
    expect_lt(b$graph_cache$graph_cache_bytes, a$graph_cache$graph_cache_bytes)
    expect_equal(b$per_device_edge_visits, a$per_device_edge_visits)
    expect_equal(b$init_resources$device_edges, prepared$graph$nnz)
    expect_true(a$init_resources$csr_uploaded)
    expect_true(b$init_resources$csr_uploaded)
    expect_equal(a$init_resources$setup_seconds$nccl_startup, 0)
    expect_named(a$init_resources$resources, c("setup_upload", "diffusion",
        "download", "max_device_workspace_bytes"))
    expect_equal(float::dbl(retained), float::dbl(baseline), tolerance = 1e-5)
    expect_error(run(TRUE, 1), "exceeds the device budget")
    expect_error(run(FALSE, 1, build = FALSE), "spectral.*RAM budget")
    # Supply a layout to exercise the independent optimizer budget check.
    prepared$initialization <- float::dbl(baseline)
    expect_error(run(FALSE, 1, build = FALSE),
        "optimizer exceeds the device budget")
})

# The only zero ID is the self edge in row one. Removing it leaves
# ambiguous IDs, which must still describe the same directed neighbors.
umap_self_fixture <- function(n, mixed) {
    rows <- seq_len(n) - 1L
    peers <- outer(rows, 0:3, function(i, j) (i + j) %% (n - 1L) + 1L)
    ids <- unname(cbind(rows, peers))
    d <- matrix(rep(c(0, 0.125, 0.25, 0.5, 1), each = n), n)
    if (mixed) {
        move <- rows %% 2L == 0L
        ids[move, ] <- ids[move, c(2:5, 1L)]
        d[move, ] <- d[move, c(2:5, 1L)]
    }
    list(ids = ids, d = d, expected = peers + 1L)
}

test_that("self stripping preserves UMAP IDs and distance precision", {
    skip_if_not_installed("float")
    for (mixed in c(FALSE, TRUE)) {
        f <- umap_self_fixture(17L, mixed)
        original <- f$ids + 0L
        for (convert in list(identity, float::fl)) {
            x <- fastEmbedR:::coerce_knn_input(f$ids, convert(f$d))
            expect_true(x$has_self)
            expect_identical(x$n_neighbors, 4L)
            cols <- x$col_start + 1:4
            expect_identical(x$indices[, cols], f$expected)
            expect_identical(f$ids, original)
            if (identical(convert, float::fl)) {
                expect_s4_class(x$distances, "float32")
                expect_identical(x$distances@Data[, cols],
                    float::fl(umap_self_fixture(17L, FALSE)$d[, -1L])@Data)
            }
        }
    }
})

test_that("invalid KNN bounds cannot switch the whole UMAP index base", {
    f <- umap_self_fixture(17L, FALSE)
    bad <- f$ids
    for (value in c(-1L, 18L, 17L)) {
        bad[2L, 3L] <- value
        expect_error(fastEmbedR:::coerce_knn_input(bad, f$d),
            if (value == 17L) "mix zero-based" else "valid row range")
    }
})

test_that("CUDA UMAP retains the same graph across self positions", {
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    cards <- min(2L, fastEmbedR:::massive_cuda_device_count_cpp())
    skip_if(cards < 1L)
    skip_if_not_installed("float")
    old <- options(fastEmbedR.cuda_wide_csr_build = NULL,
        memory_limit = "available")
    on.exit(options(old))
    run <- function(ids, d) fastEmbedR:::fast_knn_umap_core(
        ids, float::fl(d), backend = "cuda", devices = rev(seq_len(cards) - 1L),
        n_threads = 1L, n_epochs = 5L, seed = 42L)
    f <- umap_self_fixture(1027L, FALSE)
    ref <- run(f$expected, f$d[, -1L])
    for (mixed in c(FALSE, TRUE)) {
        f <- umap_self_fixture(1027L, mixed)
        result <- run(f$ids, f$d)
        cfg <- attr(result, "fastEmbedR_config")
        expect_identical(cfg$graph_build$membership_rows_solved, 1027L)
        expect_identical(cfg$graph_nnz,
            attr(ref, "fastEmbedR_config")$graph_nnz)
        expect_equal(float::dbl(result), float::dbl(ref), tolerance = 1e-5)
    }
})

test_that("CUDA fuzzy row owners pass their graph straight to diffusion", {
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    skip_if(fastEmbedR:::massive_cuda_device_count_cpp() < 1L)
    skip_if_not_installed("float")
    n <- 257L
    ids <- outer(seq_len(n), c(0L, 1L, 2L, 2L, 4L), function(i, j)
        (i + j - 1L) %% n + 1L)
    d <- float::fl(matrix(rep(c(0, 1, 2, 3, 5), each = n), n))
    knn <- fastEmbedR:::coerce_knn_input(ids, d)
    prepared <- prepare_umap_knn(ids, d, backend = "cuda")
    prepared$graph <- fastEmbedR:::umap_build_csr_graph(
        knn$indices, knn$distances, knn$col_start, 4L, 4L, 1L,
        allow_wide = TRUE, force_wide = TRUE)
    run <- function(build, bytes = "available") {
        previous <- options(fastEmbedR.cuda_wide_csr_build = build,
            fastEmbedR.cuda_wide_csr_reuse = TRUE, memory_limit = bytes)
        on.exit(options(previous))
        input <- if (build) ids else prepared
        distances <- if (build) d else NULL
        fastEmbedR:::fast_knn_umap_core(input, distances, backend = "cuda",
            devices = 0L, n_threads = 1L, n_epochs = 5L, seed = 44L)
    }
    host <- run(FALSE)
    device <- run(TRUE)
    cfg <- attr(device, "fastEmbedR_config")
    expected <- attr(host, "fastEmbedR_config")
    expect_identical(cfg$graph_prep_backend, "cuda_fuzzy_csr_device_local")
    expect_identical(cfg$init_backend, "cuda_wide_csr_diffusion")
    expect_identical(cfg$graph_cache$graph_cache_mode, "retained_device_csr")
    expect_equal(cfg$graph_nnz, prepared$graph$nnz)
    expect_gt(cfg$graph_cache$graph_cache_bytes,
        8 * (cfg$graph_nnz + n + 1L))
    expect_equal(cfg$graph_build$device_edges, prepared$graph$nnz)
    expect_equal(cfg$graph_build$cross_owner_records_via_cuda, 0)
    expect_equal(cfg$per_device_edge_visits, expected$per_device_edge_visits)
    expect_equal(float::dbl(device), float::dbl(host), tolerance = 1e-3)
    expect_equal(cfg$layout_transfer_buffer_bytes, 8 * n)
    expect_gte(cfg$layout_download_seconds, 0)
    expect_lte(cfg$layout_download_seconds, cfg$optimization_elapsed_sec)
    expect_equal(cfg$graph_build$host_record_upper_bytes, 8 * (n + 1))
    expect_false(cfg$graph_build$outgoing_records_regenerated)
    staged <- run(TRUE, list(ram = "1MB", vram = "128MB"))
    stats <- attr(staged, "fastEmbedR_config")$graph_build
    expect_identical(stats$routing, "host_tiles")
    expect_null(expected$owner_update)
    expect_identical(attr(staged, "fastEmbedR_config")$owner_update,
        cfg$owner_update)
    expect_equal(stats$host_record_upper_bytes, 12 * n * 4)
    expect_true(stats$outgoing_records_regenerated)
    expect_identical(float::dbl(staged), float::dbl(device))
    lean <- run(TRUE, list(ram = "4KB", vram = "2GB"))
    expect_identical(float::dbl(lean), float::dbl(device))
    expect_identical(cfg$graph_build$membership_rows_solved, n)
    expect_true(cfg$graph_build$membership_parameters_reused)
    expect_identical(cfg$sgd_loop, "coordinated_fixed_point_deltas")
    expect_error(run(TRUE, 1),
        "CUDA fuzzy graph exceeds the RAM budget",
        fixed = TRUE)
})

test_that("zero-distance CUDA rows keep all tied neighbors at weight one", {
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    cards <- min(2L, fastEmbedR:::massive_cuda_device_count_cpp())
    skip_if(cards < 1L)
    skip_if_not_installed("float")
    n <- 1027L
    ids <- outer(seq_len(n), 1:8, function(i, j) (i + j - 1L) %% n + 1L)
    d <- matrix(rep(seq_len(8L), each = n), n)
    run <- function(d) fastEmbedR:::fit_cuda_umap_from_neighbors(
        ids, float::fl(d), 42L, 2L, 5L, seq_len(cards) - 1L)
    for (rows in list(seq(1L, n, 3L), seq_len(n))) {
        d[rows, ] <- 1
        reference <- run(d)
        d[rows, ] <- 0
        same <- run(d)
        cfg <- attr(same, "fastEmbedR_config")
        expect_equal(cfg$graph_nnz,
            attr(reference, "fastEmbedR_config")$graph_nnz)
        if (cards > 1L) {
            expect_identical(cfg$owner_update$mode, "reciprocal_fixed_point")
            expect_identical(cfg$init_backend, "cuda_wide_csr_diffusion")
        }
        expect_gte(cfg$graph_build$input_check_seconds, 0)
        info <- cfg$init_resources
        expect_false(info$csr_uploaded)
        expect_equal(info$host_seconds$connectivity, 0)
        expect_gte(info$host_seconds$configuration, 0)
        expect_equal(sum(unlist(info$setup_seconds)),
            info$resources[["setup_upload"]], tolerance = 1e-12)
        expect_identical(float::dbl(same), float::dbl(reference))
    }
})

test_that("GPU fuzzy owners consume a common start without diffusion", {
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    cards <- fastEmbedR:::massive_cuda_device_count_cpp()
    skip_if(cards < 1L)
    skip_if_not_installed("float")
    n <- 1027L
    ids <- outer(seq_len(n), 1:8, function(i, j) (i + j - 1L) %% n + 1L)
    d <- float::fl(matrix(rep(1:8, each = n), n))
    initial <- cbind(sin(seq_len(n)), cos(seq_len(n)))
    fit <- function(dev, y = initial)
        fastEmbedR:::fit_cuda_umap_from_neighbors(ids, d, 42L, 2L, 5L,
            dev, initial = y)
    expect_error(fit(0L, initial[-1L, ]), "incompatible dimensions")
    expect_error(fit(0L, initial * NA_real_), "non-finite")
    one <- fit(0L)
    cfg <- attr(one, "fastEmbedR_config")
    expect_identical(cfg$init_backend, "external")
    expect_true(cfg$initialization_reuse_hit)
    expect_identical(cfg$graph_build$routing, "cuda_local")
    expect_equal(cfg$initialization_elapsed_sec, 0)
    expect_null(cfg$init_resources$setup_seconds)
    expect_identical(cfg$owner_update$mode, "reciprocal_fixed_point")
    expect_equal(cfg$owner_update$next_bytes_per_device, n * 8)
    expect_equal(cfg$owner_update$delta_buffer_bytes_per_device, 0)
    expect_identical(cfg$owner_update$all_gather_calls, 0L)
    expect_equal(cfg$owner_update$all_gather_input_bytes_per_device, 0)
    if (cards >= 2L) {
        two <- fit(0:1, float::fl(initial))
        b <- attr(two, "fastEmbedR_config")
        expect_identical(b$graph_build$routing, "cuda_exchange")
        expect_false(b$graph_build$outgoing_records_regenerated)
        expect_true(all(b$graph_build$cross_owner_records_via_cuda > 0))
        expect_equal(b$graph_nnz, cfg$graph_nnz)
        expect_identical(float::dbl(two), float::dbl(one))
        update <- b$owner_update
        expect_identical(update$negative_sample_team_size, 4L)
        expect_equal(update$next_bytes_per_device, 8 * ceiling(n / 2))
        expect_equal(update$delta_buffer_bytes_per_device, 0)
        expect_identical(update$all_gather_calls, 5L)
        expect_identical(update$reduce_scatter_calls, 0L)
        expect_true(all(b$device_phase_seconds[2:3, ] == 0))
        expect_identical(rownames(b$device_phase_seconds)[1L],
            "owner_edges_and_update")
    }
})


test_that("exchanged fuzzy owners match staged updates with ties", {
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    skip_if(fastEmbedR:::massive_cuda_device_count_cpp() < 2L)
    skip_if_not_installed("float")
    n <- 1027L
    # Include a partial second warp chunk and one duplicate neighbor.
    shifts <- c(1L, 1L, -1L, 30L, 514L, -514L, 40L:72L)
    ids <- outer(seq_len(n), shifts, function(i, j) (i + j - 1L) %% n + 1L)
    d <- float::fl(matrix(rep(c(0, 0, 1, 2, 2, rep(3, 34L)), each = n), n))
    y <- cbind(sin(seq_len(n)), cos(seq_len(n)))
    fit <- function(limit) {
        previous <- options(memory_limit = limit)
        on.exit(options(previous))
        fastEmbedR:::fit_cuda_umap_from_neighbors(ids, d, 42L, 2L, 17L,
            1:0, initial = y)
    }
    staged <- fit(list(ram = "1MB", vram = "128MB"))
    owned <- fit("available")
    a <- attr(staged, "fastEmbedR_config")
    b <- attr(owned, "fastEmbedR_config")
    expect_identical(a$graph_build$routing, "host_tiles")
    expect_null(a$owner_update)
    expect_identical(b$graph_build$routing, "cuda_exchange")
    expect_identical(b$owner_update$mode, "reciprocal_fixed_point")
    expect_identical(a$per_device_edge_visits, b$per_device_edge_visits)
    expect_identical(float::dbl(staged), float::dbl(owned))
})

test_that("sparse CUDA repairs match full tied graphs across owner cuts", {
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    cards <- min(2L, fastEmbedR:::massive_cuda_device_count_cpp())
    skip_if(cards < 1L)
    skip_if_not_installed("float")
    n <- 1027L
    k <- 30L
    rows <- c(1, 514, 515, n)
    ids <- outer(seq_len(n), seq_len(k),
        function(i, j) (i + j - 1L) %% n + 1L)
    distances <- matrix(rep(seq_len(k), each = n), n)
    distances[rows, ] <- 0
    original <- list(indices = ids, distances = float::fl(distances))
    patch <- list(rows = rows, idx = matrix((rows + 50) %% n + 1),
        dist = matrix(rep(sqrt(2), length(rows))))
    repaired <- embedding_neighbor_repair_matrix(original, patch, k, Inf)
    start <- cbind(sin(seq_len(n)), cos(seq_len(n)))
    fit <- function(nn, corrections = NULL) {
        fit_cuda_umap_from_neighbors(nn, NULL, 42L, 2L, 17L, devices,
            initial = start, neighbor_corrections = corrections)
    }
    previous <- options("memory_limit")
    on.exit(options(previous))
    visits <- function(x) attr(x, "fastEmbedR_config")$per_device_edge_visits
    for (g in seq_len(cards)) {
        devices <- rev(seq_len(g) - 1L)
        limits <- list(host_tiles = list(ram = "1MB", vram = "128MB"))
        direct <- if (g == 1L) "cuda_local" else "cuda_exchange"
        limits[[direct]] <- "available"
        for (route in names(limits)) {
            options(memory_limit = limits[[route]])
            control <- fit(repaired)
            actual <- fit(original, patch)
            a <- attr(actual, "fastEmbedR_config")$graph_build
            b <- attr(control, "fastEmbedR_config")$graph_build
            expect_identical(a$routing, route)
            expect_identical(a$routing, b$routing)
            expect_identical(a$repair_upload_rows, 4L)
            expect_equal(a$repair_input_bytes, 96)
            expect_equal(a$repair_staging_upper_bytes,
                8 * g * ceiling(n / g))
            expect_identical(b$repair_upload_rows, 0L)
            expect_equal(b$repair_staging_upper_bytes, 0)
            expect_identical(a$device_edges, b$device_edges)
            expect_identical(visits(actual), visits(control))
            expect_identical(float::dbl(actual), float::dbl(control))
        }
    }
    expect_true(all(float::dbl(original$distances)[rows, ] == 0))
    invalid <- patch
    invalid$rows[2L] <- invalid$rows[1L]
    expect_error(fit(original, invalid), "Invalid sorted CUDA")
    expect_error(fit(repaired, patch), "duplicate-only rows")
})

test_that("wide CUDA normalization counts each row once across devices", {
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    cards <- min(4L, fastEmbedR:::massive_cuda_device_count_cpp())
    skip_if(cards < 2L)
    skip_if_not_installed("float")
    n <- 4099L
    k <- 8L
    idx <- outer(seq_len(n), seq_len(k), function(i, j)
        (i + j - 1L) %% n + 1L)
    d <- float::fl(matrix(rep(seq_len(k), each = n), n))
    g <- fastEmbedR:::umap_build_csr_graph(idx, d, 0L, k, k,
        1L, allow_wide = TRUE, force_wide = TRUE)
    run <- function(dev) fastEmbedR:::umap_cuda_init_csr_wide_cpp(
        g$offsets, g$neighbors, g$weights, 50L, 42L, dev, Inf)
    one <- run(0L)
    many <- run(rev(seq_len(cards) - 1L))
    expect_identical(sum(many$device_rows), n)
    expect_lt(tail(many$device_rows, 1L), many$device_rows[1L])
    expect_equal(many$layout, one$layout, tolerance = 1e-6)
    expect_equal(colSums(many$layout), c(0, 0), tolerance = 1e-6)
    expect_equal(crossprod(many$layout), diag(2), tolerance = 1e-6)
})

test_that("coordinated fuzzy construction checks shape and memory", {
    skip_if_not_installed("float")
    local_mocked_bindings(massive_auto_cuda_free = function(...) 2^30,
        .package = "fastEmbedR")
    old <- options(fastEmbedR.cuda_wide_csr_build = NULL,
        memory_limit = "available")
    on.exit(options(old), add = TRUE)
    x <- matrix(1:30, 10L)
    d <- float::fl(x)
    build <- function(ids = x, width = 2L, mode = "fuzzy", values = d)
        fastEmbedR:::resident_umap_build_cuda(ids, width, mode, values, 0:1)
    expect_true(build())
    expect_true(build(list(indices = x, distances = d), values = NULL))
    expect_false(build(width = 3L))
    expect_false(build(mode = "binary"))
    expect_false(build(values = x))
    options(memory_limit = list(ram = "1GB", vram = "32MB"))
    expect_false(build())
})

test_that("early UMAP startup reuses the team and preserves coordinates", {
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    skip_if(fastEmbedR:::massive_cuda_device_count_cpp() < 2L)
    skip_if_not_installed("float")
    old <- options(memory_limit = "available")
    on.exit(options(old))
    n <- 10000L
    k <- 20L
    ids <- vapply(seq_len(k), function(j) {
        c((seq_len(n - 30L) + j - 1L) %% (n - 30L) + 1L,
            (seq_len(30L) + j - 1L) %% 30L + n - 29L)
    }, integer(n))
    d <- float::fl(matrix(rep(seq_len(k), each = n), n))
    run <- function(threads) fastEmbedR:::fit_cuda_umap_from_neighbors(
        ids, d, 42L, threads, 5L, 1:0)
    original <- run(1L)
    candidate <- run(2L)
    expect_identical(float::dbl(candidate), float::dbl(original))
    info <- attr(candidate, "fastEmbedR_config")
    expect_identical(info$spectral_n_iter, 25L)
    expect_identical(info$graph_component_count, 2L)
    expect_true(info$init_resources$nccl_reused_in_optimizer)
    early <- info$init_resources$early_team
    expect_named(early, c("seconds", "wait_seconds", "basis_seconds",
        "basis_bytes_per_device", "max_free_drop_bytes"))
    expect_gte(early$basis_bytes_per_device, 8 * n)
    expect_lte(early$basis_seconds, early$seconds)
    expect_true(all(is.finite(unlist(early)) & unlist(early) >= 0))
    expect_null(attr(original, "fastEmbedR_config")$init_resources$early_team)
})

test_that("CUDA uses the same normalized basis for odd and even schedules", {
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    skip_if(fastEmbedR:::massive_cuda_device_count_cpp() < 2L)
    skip_if_not_installed("float")
    n <- 1025L
    k <- 4L
    ids <- outer(seq_len(n), seq_len(k), function(i, j)
        (i + j - 1L) %% n + 1L)
    d <- float::fl(matrix(rep(seq_len(k), each = n), n))
    fit <- function(iter, check) {
        fastEmbedR:::umap_cuda_optimize_csr_multigpu_cpp(
            NULL, ids, d, NULL, 1L, 5L, 1, 0.1, 1, 42L, 1:0,
            iter, 5, Inf, 0L, k, Inf, connectivity = check)
    }
    for (iter in c(20L, 25L, 30L)) {
        ref <- fit(iter, NULL)
        active <- fit(20L, function() iter)
        expect_identical(float::dbl(ref$Y), float::dbl(active$Y))
        res <- active$initialization_resources
        expect_identical(res$device_rows, c(513L, 512L))
        expect_equal(res$early_team$basis_bytes_per_device, 8960)
        expect_true(res$nccl_reused_in_optimizer)
    }
})

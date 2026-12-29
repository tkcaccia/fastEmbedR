test_that("sparse repair determines the same spectral schedule as a copy", {
    skip_if_not_installed("float")
    n <- 10000L
    k <- 20L
    group <- rep(c(0L, n %/% 2L), each = n %/% 2L)
    ids <- vapply(seq_len(k), function(j) {
        group + (seq_len(n) + j - 1L) %% (n %/% 2L) + 1L
    }, integer(n))
    rows <- c(1, 5000, 5001, 10000)
    p <- list(rows = rows, idx = matrix(c(9999, 9999, 2, 2)),
        dist = matrix(1, 4L, 1L))
    joined <- ids
    joined[rows, k] <- as.integer(p$idx)
    revert <- p
    revert$idx <- matrix(as.double(ids[rows, k]))
    config <- function(x, workers, changes = NULL, timing = NULL) {
        fastEmbedR:::prepare_umap_configuration(list(indices = x,
            n_neighbors = k, col_start = 0L,
            distances = float::fl(matrix(0, n, k))),
            "cuda", workers, "fuzzy", changes, timing)
    }
    for (workers in c(1L, 2L, 3L)) {
        material <- config(joined, workers)
        split <- config(ids, workers)
        expect_identical(material$spectral_n_iter, 20L)
        expect_identical(split$spectral_n_iter, 30L)
        timing <- new.env(parent = emptyenv())
        expect_identical(config(ids, workers, p, timing), material)
        expect_gte(timing$connectivity, 0)
        expect_identical(config(joined, workers, revert), split)
    }
    expect_identical(joined[rows, k], as.integer(p$idx))
    expect_identical(ids[rows, k], as.integer(revert$idx))
})

test_that("connectivity fails closed on malformed deferred repairs", {
    check <- fastEmbedR:::compute_umap_connectivity
    x <- cbind(c(2L, 1L, 4L, 3L), c(3L, 4L, 1L, 2L))
    p <- list(rows = c(1, 2), idx = matrix(c(4, 3)), dist = matrix(c(1, 2)))
    expect_error(check(x, 1L, 1L, 1L, p), "full-width")
    for (t in 1:2) {
        expect_error(check(x - 1L, 0L, 2L, t, p), "one-based")
        bad <- p
        bad$rows <- c(2, 2)
        expect_error(check(x, 0L, 2L, t, bad), "sorted")
        bad <- p
        bad$idx[1] <- 1.5
        expect_error(check(x, 0L, 2L, t, bad), "sorted")
    }
})

test_that("concurrent setup uses the corrected global spectral schedule", {
    skip_if_not_installed("float")
    n <- 10000L
    ids <- vapply(1:20, function(j) {
        (seq_len(n) + j - 1L) %% 5000L + 1L +
            rep(c(0L, 5000L), each = 5000L)
    }, integer(n))
    d <- float::fl(matrix(rep(1:20, each = n), n))
    fix <- list(rows = 1, idx = matrix(5001), dist = matrix(20))
    trial <- function(workers, patch, cap, expect_overlap) {
        old <- options(memory_limit = cap)
        on.exit(options(old))
        result <- if (is.null(patch)) 30L else 20L
        fake <- function(...) {
            args <- list(...)
            check <- args$connectivity
            expect_identical(is.function(check), expect_overlap)
            actual <- if (expect_overlap) check() else
                args$diffusion_iterations
            expect_identical(actual, result)
            list(Y = float::fl(matrix(0, n, 2L)), gpu_devices = 1:0,
                optimizer = "test", initialization_resources = list(
                    early_team = if (expect_overlap) list(seconds = 1)),
                graph_build = list(routing = "cuda_exchange", edges = 4e5,
                    max_weight = 1, repair_upload_rows = length(patch$rows)))
        }
        fit <- with_mocked_bindings(
            fastEmbedR:::fit_cuda_umap_from_neighbors(ids, d, 42L,
                workers, 5L, 1:0, neighbor_corrections = patch),
            massive_validate_devices = function(devices, ...) devices,
            massive_cuda_device_uuids = function(...) c("A", "B"),
            massive_auto_memory_limit = function(...) 1e9,
            umap_cuda_optimize_csr_multigpu_cpp = fake,
            .package = "fastEmbedR")
        cfg <- attr(fit, "fastEmbedR_config")
        expect_identical(cfg$spectral_n_iter, result)
        expect_identical(cfg$n.cores_effective, workers)
        expect_identical(cfg$graph_connected, !is.null(patch))
        expect_identical(cfg$n_epochs, 5L)
    }
    for (patch in list(NULL, fix)) {
        trial(2L, patch, "available", TRUE)
        trial(8L, patch, "available", TRUE)
        trial(1L, patch, "available", FALSE)
        trial(8L, patch, list(ram = "8GB", vram = "4GB"), FALSE)
    }
})

test_that("concurrent setup rejects a failed connectivity check", {
    skip_if_not_installed("float")
    old <- options(memory_limit = "available")
    on.exit(options(old))
    n <- 10000L
    ids <- vapply(1:20, function(j) {
        (seq_len(n) + j - 1L) %% n + 1L
    }, integer(n))
    d <- float::fl(matrix(rep(1:20, each = n), n))
    fix <- list(rows = 1, idx = matrix(5001), dist = matrix(20))
    for (patch in list(NULL, fix)) {
        expect_error(with_mocked_bindings(
            fastEmbedR:::fit_cuda_umap_from_neighbors(ids, d, 42L,
                2L, 5L, 1:0, neighbor_corrections = patch),
            massive_validate_devices = function(devices, ...) devices,
            massive_auto_memory_limit = function(...) 1e9,
            knn_connectivity_range_cpp = function(...) stop("graph failure"),
            umap_cuda_optimize_csr_multigpu_cpp = function(...) {
                list(...)$connectivity()
                stop("optimizer reached after failed check")
            },
            .package = "fastEmbedR"), "graph failure")
    }
})

test_that("sparse components keep incoming bridges across worker ranges", {
    n <- 131072L
    m <- n - 8L
    ids <- vapply(1:4, function(j) {
        c((seq_len(m) + j - 1L) %% m + 1L,
            (seq_len(8L) + j - 1L) %% 8L + m + 1L)
    }, integer(n))
    check <- function(x, patch = NULL) {
        material <- x
        if (!is.null(patch)) {
            material[patch$rows, 4L] <- as.integer(patch$idx)
        }
        count <- fastEmbedR:::knn_connectivity_range_cpp
        ref <- count(material, 0L, 4L, 1L)
        for (threads in c(2L, 4L)) {
            got <- count(x, 0L, 4L, threads, patch)
            expect_identical(got$threads, threads)
            got$threads <- ref$threads
            expect_identical(got, ref)
        }
        ref$component_count
    }
    edge <- function(row, id) list(rows = as.double(row),
        idx = matrix(as.double(id)), dist = matrix(1))
    expect_identical(check(ids), 2L)
    expect_identical(check(ids, edge(n, 1L)), 1L)
    i <- n %/% 2L
    expect_identical(check(ids, edge(i, n)), 1L)
    bridge <- ids
    bridge[i, 4L] <- n
    expect_identical(check(bridge, edge(i, ids[i, 4L])), 2L)
    expect_identical(check(bridge - 1L), 1L)
    damaged <- bridge - 1L
    damaged[2:3, 3L] <- c(1L, -1L)
    expect_identical(check(damaged), 1L)
})

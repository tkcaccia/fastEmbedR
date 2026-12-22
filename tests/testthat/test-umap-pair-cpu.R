cpu_pair_example <- function(root, n = 97L) {
    prefix <- file.path(root, "fixed")
    i <- rep(seq_len(n) - 1L, each = 3L)
    ids <- as.integer((i + c(1L, -1L, 3L)) %% n + 1L)
    writeBin(ids, paste0(prefix, ".indices.u32"), size = 4L, endian = "little")
    writeBin(rep(c(.1, .5, 1), n), paste0(prefix, ".distances.f32"),
        size = 4L, endian = "little")
    massive_knn_graph(prefix, n, 3L)
}

test_that("paired CPU fits keep both SGD and synchronized update order", {
    root <- tempfile("pair-cpu-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    x <- cpu_pair_example(root)
    csr <- massive_umap_fuzzy_graph(x, file.path(root, "csr"),
        sort_method = "bucketed", memory_limit = "256MB", n.cores = 1L)
    paired <- umap_pair_graph(x, file.path(root, "paired"), "256MB", 2L)
    out <- function() tempfile(tmpdir = root, fileext = ".f32")
    raw <- function(z) readBin(z$path, "raw", file.size(z$path))
    # These comparisons can run in a large, shared testthat process.
    # The small fixed-budget check runs separately in tests/umap-cpu-cap.R.
    init <- function(g, d) umap_init(g, output = out(), n_components = d,
        n.cores = 2L, seed = 42L, backend = "cpu")
    for (d in 2:3) {
        ref <- init(csr, d)
        start <- init(paired, d)
        expect_true(start$spectral_compression)
        expect_identical(raw(ref$layout), raw(start$layout))
        fit <- function(g, sync, resident = FALSE, mode = "memory")
            massive_umap_optimize(g, ref$layout, out(), n_epochs = 13L,
                seed = 42L, chunk_rows = 19L, memory_limit = "available",
                backend = "cpu", n.cores = if (sync) test_workers(3L) else 1L,
                cpu_update = if (sync) "synchronized" else "sgd",
                resident_graph = resident, layout_storage = mode)
        expect_identical(raw(fit(csr, FALSE)), raw(fit(paired, FALSE)))
        control <- fit(csr, TRUE)
        candidates <- list(fit(paired, TRUE), fit(paired, TRUE, TRUE))
        if (.Platform$OS.type == "windows") {
            expect_error(fit(paired, TRUE, mode = "mmap"),
                "Writable UMAP mmap is unavailable")
        } else {
            candidates[[3L]] <- fit(paired, TRUE, mode = "mmap")
        }
        for (candidate in candidates) {
            expect_identical(raw(control), raw(candidate))
            expect_identical(control$updates, candidate$updates)
            expect_equal(candidate$resources$effective_cpu_workers,
                test_workers(3L))
            expect_gt(candidate$resources$cpu_graph_cache_bytes, 0)
        }
    }
})

test_that("saved CPU neighbors select the pair reader automatically", {
    root <- tempfile("pair-cpu-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    x <- cpu_pair_example(root)
    old <- options(fastEmbedR.cuda_umap_csr_device_cache = FALSE)
    on.exit(options(old), add = TRUE)
    fit <- umap(x, output = file.path(root, "out.f32"), backend = "cpu",
        n.cores = 2L, memory_limit = "available", checkpoint = TRUE)
    expect_identical(fit$graph$storage, "reciprocal")
    expect_true(fit$initialization$resources$reciprocal_graph)
    expect_identical(fit$native_backend_used,
        "native_cpu_umap_reciprocal_stream")
    expect_equal(fit$resources$effective_cpu_workers, 1L)
    expect_equal(fit$parameters$n_epochs, 500L)
    expect_equal(file.size(fit$path), x$n_vertices * 8)
    expect_true(file.exists(x$indices_path))
})

test_that("resident matrix UMAP retains each reciprocal CPU pair once", {
    native <- umap_build_csr_graph
    x <- as.matrix(iris[, 1:4])
    nn <- precompute_knn(x, k = 10L, backend = "cpu", n.cores = 1L)
    fit <- function(d) umap(x, nn = nn, n_components = d,
        n.cores = 1L, backend = "cpu", seed = 7L)
    for (d in 2:3) {
        control <- with_mocked_bindings(fit(d),
            umap_build_csr_graph = function(..., pair_cpu) native(...),
            .package = "fastEmbedR")
        test <- fit(d)
        expect_identical(test$parameters$graph_storage,
            "cpu_fuzzy_reciprocal")
        expect_equal(control$parameters$graph_nnz, test$parameters$graph_nnz)
        expect_identical(as.numeric(control$layout), as.numeric(test$layout))
    }
    pair <- native(nn$indices, nn$distances, 0L, 10L, 10L, 1L,
        pair_cpu = TRUE)
    expect_true(pair$reciprocal)
    expect_equal(length(pair$neighbors) * 2, pair$nnz)
    expect_equal(length(pair$epochs_per_sample), 0L)
    pair$neighbors[1L] <- 0L
    expect_error(fast_knn_umap_csr_cpp(pair$offsets, pair$neighbors,
        pair$weights, 2L, 2L, .1, 5L, 1, 1, 3L, 1L, 1, 4L, FALSE,
        pairs = TRUE), "pair endpoints")
})

test_that("CPU single-pass updates agree across workers and graph caches", {
    root <- tempfile("single-pass-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    n <- 4097L
    knn <- cpu_pair_example(root, n)
    pair <- umap_pair_graph(knn, file.path(root, "pair"), "available", 2L)
    csr <- massive_umap_fuzzy_graph(knn, file.path(root, "csr"),
        sort_method = "bucketed", memory_limit = "available", n.cores = 2L)
    for (d in 2:3) {
        path <- tempfile(tmpdir = root, fileext = ".f32")
        set.seed(7L)
        writeBin(stats::rnorm(n * d), path, size = 4L, endian = "little")
        init <- massive_matrix(path, n, d)
        fit <- function(g, cores, mode = "memory") {
            out <- tempfile(tmpdir = root, fileext = ".f32")
            z <- massive_umap_optimize(g, init, out,
                n_epochs = 11L, n.cores = cores, chunk_rows = 401L,
                memory_limit = "available", cpu_update = "synchronized",
                seed = 27L, layout_storage = mode)
            expect_identical(z$resources$synchronized_phases, 1L)
            expect_identical(z$parameters$synchronized_clipping,
                "l2_tapered_total")
            if (identical(g$storage, "reciprocal") && mode == "memory") {
                expect_identical(z$native_backend_used,
                    "native_cpu_umap_reciprocal_cached")
                expect_gt(z$resources$cpu_graph_cache_bytes, 0)
            }
            expect_equal(file.size(out), 4 * n * d)
            list(z$updates, readBin(out, "raw", 4L * n * d))
        }
        control <- fit(csr, 2L)
        expect_identical(fit(pair, 1L), control)
        expect_identical(fit(pair, test_workers(3L)), control)
        if (.Platform$OS.type == "windows") {
            expect_error(fit(pair, test_workers(3L), "mmap"),
                "Writable UMAP mmap is unavailable")
        } else {
            expect_identical(fit(pair, test_workers(3L), "mmap"), control)
        }
    }
})

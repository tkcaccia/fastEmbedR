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
                backend = "cpu", n.cores = if (sync) 3L else 1L,
                cpu_update = if (sync) "synchronized" else "sgd",
                resident_graph = resident, layout_storage = mode)
        expect_identical(raw(fit(csr, FALSE)), raw(fit(paired, FALSE)))
        control <- fit(csr, TRUE)
        for (candidate in list(fit(paired, TRUE), fit(paired, TRUE, TRUE),
                fit(paired, TRUE, mode = "mmap"))) {
            expect_identical(raw(control), raw(candidate))
            expect_identical(control$updates, candidate$updates)
            expect_equal(candidate$resources$effective_cpu_workers, 3L)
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

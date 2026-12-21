test_that("Metal head masks retain every independent update across blocks", {
    skip_if_not(embedding_metal_available_cpp())
    n <- 61L
    # Independent pairs give the same update in any thread execution order.
    # Leave a gap in the second ordering to force absolute head IDs.
    x <- cbind(seq_len(2L*n) / n, sin(seq_len(2L*n)))
    run <- function(head, tail) {
        init <- matrix(0, 2L*n, 2)
        init[c(head, tail), ] <- x
        off <- c(0L, cumsum(tabulate(head, nbins = 2L*n)))
        knn_embed_metal_csr_cpp(off, tail - 1L, rep(1, n), init,
            2L, 0L, .1, .1, 1, 1, 42L, 3L)
    }
    packed <- run(seq_len(n), n + seq_len(n))
    direct <- run(seq(1L, 2L*n, 2L), seq(2L, 2L*n, 2L))
    expect_identical(attr(packed, "metal_head_encoding"), "base_mask32")
    expect_identical(attr(direct, "metal_head_encoding"), "uint32")
    expect_equal(attr(packed, "metal_active_edge_bytes"), 2L * 264L)
    expect_equal(attr(direct, "metal_active_edge_bytes"), 12L * n)
    meta <- record_metal_optimizer_policy(list(), packed)
    expect_identical(meta$metal_head_encoding, "base_mask32")
    expect_equal(meta$metal_active_edge_bytes, 2L * 264L)
    rows <- c(seq(1L, 2L*n, 2L), seq(2L, 2L*n, 2L))
    expect_identical(as.numeric(packed), as.numeric(direct[rows, ]))
    expect_true(all(rowSums((packed - x)^2) > 0))
})

test_that("concurrent Metal edges cannot multiply a stale hub update", {
    skip_if_not(embedding_metal_available_cpp())
    n <- 1025L
    # A star with almost coincident leaves maximizes aligned contributions.
    # Translate the start far from zero to rule out coordinate clipping.
    init <- matrix(64, n, 2L)
    init[1, 1] <- 64 + 655 / 65536
    offsets <- c(0L, n - 1L, (n - 1L) + seq_len(n - 1L))
    neighbors <- c(seq_len(n - 1L), integer(n - 1L))
    fit <- umap_metal_compact_wide_cpp(as.double(offsets), neighbors,
        rep(1, 2L * (n - 1L)), init, 2L, 5L, .25, .01, 1, 1, 42L, 1024^3, 0)
    expect_identical(attr(fit, "metal_hub_guard"), "stale_step_cas")
    expect_identical(attr(fit, "metal_graph_input"), "resident_compact_edges")
    expect_identical(attr(fit, "metal_truncated_edges"), 0L)
    expect_true(all(is.finite(fit)))
    expect_gt(max(abs(fit - init)), 0)
    expect_lt(max(abs(fit - init)), 32)
})

test_that("narrow Metal guards recurrent updates independently of degree", {
    skip_if_not(embedding_metal_available_cpp())
    n <- 25L
    init <- matrix(64, n, 2L)
    init[1L, 1L] <- 64 + 655 / 65536
    offsets <- c(0L, n - 1L, (n - 1L) + seq_len(n - 1L))
    ids <- c(seq_len(n - 1L), integer(n - 1L))
    run <- function(strong) {
        weights <- rep(c(rep(1, strong), rep(.5, n - strong - 1L)), 2L)
        knn_embed_metal_csr_cpp(offsets, ids, weights, init,
            2L, 5L, .25, .01, 1, 1, 42L, 3L)
    }
    expect_equal(attr(run(15L), "metal_guarded_vertices"), 0)
    guarded <- run(16L)
    expect_equal(attr(guarded, "metal_guarded_vertices"), 1)
    expect_identical(attr(guarded, "metal_hub_guard"), "stale_step_cas")
    expect_true(all(is.finite(guarded)))
    expect_lt(max(abs(guarded - init)), 32)
})

test_that("resident 2D Metal never narrows a wide edge offset", {
    edges <- 2^31 + 123
    graph <- list(offset_dtype = "uint64", nnz = edges, max_weight = 1,
        offsets = c(0, 2^31, edges), metal_compact_resident = TRUE)
    cfg <- list(n_components = 2L, n_epochs = 200L, learning_rate = .5,
        negative_sample_rate = 5L, min_dist = .1, repulsion_strength = 1,
        csr_offset_dtype = "uint64")
    admit <- TRUE
    calls <- 0L
    local_mocked_bindings(
        embedding_metal_available_cpp = function() TRUE,
        massive_available_ram_bytes = function() 64 * 1024^3,
        fastembedr_memory_option = function() "available",
        knn_embed_metal_csr_cpp = function(...) stop("narrowed offsets"),
        umap_metal_compact_wide_cpp = function(...) {
            args <- list(...)
            calls <<- calls + 1L
            expect_identical(args[[1L]], graph$offsets)
            expect_identical(args[[7L]], .5)
            expect_identical(args[[12L]], 64 * 1024^3)
            expect_identical(args[[13L]], 0)
            if (admit) structure(args[[4L]], metal_hub_guard = "stale_step_cas")
        },
        umap_metal_optimize_csr_wide_cpp = function(...) {
            args <- list(...)
            expect_identical(args[[7L]], .125)
            expect_identical(args[[1L]], graph$offsets)
            args[[4L]]
        }, .package = "fastEmbedR")
    fit <- function() optimize_prepared_umap_metal(
        graph, matrix(0, 2L, cfg$n_components), cfg, 7L)
    result <- fit()
    expect_identical(attr(result, "metal_gpu_epochs"), 200L)
    expect_identical(attr(result, "metal_cpu_warm_epochs"), 0L)
    meta <- record_metal_optimizer_policy(cfg, result)
    expect_identical(meta$optimizer_mode, "compact_edge_parallel")
    expect_identical(meta$optimizer_schedule, "coo_epochs_per_sample")
    admit <- FALSE
    expect_identical(attr(fit(), "metal_effective_learning_rate"), .125)
    cfg$n_components <- 3L
    expect_identical(attr(fit(), "metal_effective_learning_rate"), .125)
    cfg$n_components <- 2L
    graph$nnz <- as.double(.Machine$integer.max)
    expect_null(try_metal_compact_wide(graph, result, cfg, 7L))
    expect_identical(calls, 2L)
})

test_that("wide Metal respects sorted CSR row order and capacity", {
    skip_if_not(embedding_metal_available_cpp())
    n <- 61L
    init <- cbind(seq_len(2L * n) / n, sin(seq_len(2L * n)))
    off <- c(0, pmin(seq_len(2L * n), n))
    ids <- n - 1L + seq_len(n)
    weights <- rep(1, n)
    wide <- function(offsets = off, available = 1024^3, limit = 0) {
        umap_metal_compact_wide_cpp(offsets, ids, weights, init,
            2L, 0L, .1, .1, 1, 1, 42L, available, limit)
    }
    narrow <- knn_embed_metal_csr_cpp(as.integer(off), ids, weights, init,
        2L, 0L, .1, .1, 1, 1, 42L, 3L)
    result <- wide()
    expect_null(attr(narrow, "metal_hub_guard"))
    expect_identical(attr(result, "metal_hub_guard"), "none")
    expect_identical(attr(result, "metal_guarded_vertices"), 0)
    expect_identical(as.numeric(result), as.numeric(narrow))
    expect_identical(attr(result, "metal_head_encoding"), "base_mask32")
    expect_identical(attr(result, "metal_active_edges"), as.double(n))
    expect_null(wide(available = 1))
    expect_null(wide(limit = 1))
    for (bad in c(-1, .5, Inf, NaN, 2^31 + 1, 3)) {
        invalid <- off
        invalid[2L] <- bad
        expect_error(wide(invalid), "CSR offsets")
    }
    # Forward head gaps inside each block require explicit head IDs.
    off <- c(0, ceiling(seq_len(2L * n) / 2))
    ids <- seq(1L, 2L * n - 1L, by = 2L)
    expect_identical(attr(wide(), "metal_head_encoding"), "uint32")
})

test_that("wide Metal keeps its guard for infrequently sampled hubs", {
    skip_if_not(embedding_metal_available_cpp())
    leaves <- 64L
    offsets <- c(0, leaves, leaves + seq_len(leaves))
    ids <- c(seq_len(leaves), integer(leaves))
    weights <- rep(c(1, rep(.5, leaves - 1L)), 2L)
    fit <- umap_metal_compact_wide_cpp(offsets, ids, weights,
        matrix(0, leaves + 1L, 2L), 4L, 5L, 1, .1, 1, 1, 42L, 2^30, 0)
    expect_identical(attr(fit, "metal_guarded_vertices"), 1)
    expect_identical(attr(fit, "metal_hub_guard"), "stale_step_cas")
    layout <- 8 * (leaves + 1) + 4 * ceiling((leaves + 1) / 32)
    expect_gte(attr(fit, "metal_allocated_bytes_observed"),
        attr(fit, "metal_active_edge_bytes") + layout)
})

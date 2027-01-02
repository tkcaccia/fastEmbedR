test_that("wide Metal UMAP processes rows split across edge tiles", {
    skip_if_not(fastEmbedR:::embedding_metal_available_cpp())
    skip_if_not_installed("float")
    offsets <- c(0, 9, 9, 9, 9, 9, 9)
    neighbors <- as.integer(rep(1:5, length.out = 9L))
    weights <- float::fl(rep(1, 9L))
    init <- cbind(seq_len(6L) / 20, seq_len(6L) / 30)
    run <- function(capacity) {
        fastEmbedR:::umap_metal_optimize_csr_wide_cpp(
            offsets, neighbors, weights, init, 2L, 0L,
            0.1, 0.1, 1, 42L, capacity
        )
    }
    split <- run(3L)
    whole <- run(9L)
    expect_s4_class(split, "float32")
    expect_identical(dim(split), c(6L, 2L))
    expect_true(all(is.finite(as.numeric(split))))
    expect_identical(attr(split, "csr_offset_dtype"), "uint64")
    expect_identical(attr(split, "metal_positive_edges"), "9")
    expect_identical(attr(whole, "metal_positive_edges"), "9")
    expect_identical(attr(split, "metal_negative_samples"), "0")
    expect_identical(attr(whole, "metal_negative_samples"), "0")
    expect_gt(attr(split, "metal_allocated_bytes_observed"), 0)
    expect_identical(attr(split, "metal_memory_measurement_scope"),
        "peak_owned_optimizer_buffers")
})

test_that("wide Metal UMAP rejects invalid global CSR offsets", {
    skip_if_not(fastEmbedR:::embedding_metal_available_cpp())
    skip_if_not_installed("float")
    offsets <- c(0, 2, 1, 2)
    init <- cbind(seq_len(3L) / 10, seq_len(3L) / 20)
    expect_error(fastEmbedR:::umap_metal_optimize_csr_wide_cpp(
        offsets, as.integer(c(1, 2)), float::fl(c(1, 1)),
        init, 2L, 0L, 0.1, 0.1, 1, 42L, 1L
    ), "offsets are not monotone")
})

test_that("resident fuzzy UMAP completes the wide Metal route", {
    skip_if_not(fastEmbedR:::embedding_metal_available_cpp())
    skip_if_not_installed("float")
    rows <- 24L
    cols <- 4L
    idx <- outer(seq_len(rows), seq_len(cols),
        function(i, j) (i + j - 1L) %% rows + 1L)
    dst <- float::fl(matrix(rep(seq_len(cols), each = rows), rows))
    with_mocked_bindings({
        fit <- umap_knn(idx, dst, backend = "metal", n.cores = 1L,
            n_components = 3L)
        meta <- attr(fit, "fastEmbedR_config")
        expect_identical(meta$init_backend, "metal_csr_diffusion")
        expect_identical(meta$optimizer_backend, "metal")
        expect_identical(meta$metal_optimizer_pipeline, "metal_wide_edge_tiles")
        expect_gt(meta$metal_allocated_bytes_observed, 0)
        expect_identical(meta$metal_memory_measurement_scope,
            "peak_owned_optimizer_buffers")
        expect_identical(dim(fit), c(rows, 3L))
        expect_true(all(is.finite(as.numeric(fit))))
    },
    umap_csr_needs_wide = function(rows, width) TRUE,
    spectral_knn_init = function(...) stop("Narrow initializer called"),
    .package = "fastEmbedR")
})

test_that("wide binary 3D Metal UMAP visits every graph edge", {
    skip_if_not(fastEmbedR:::embedding_metal_available_cpp())
    skip_if_not_installed("float")
    rows <- 12L
    width <- 5L
    indices <- outer(seq_len(rows), seq_len(width),
        function(i, j) (i + j - 1L) %% rows + 1L)
    graph <- fastEmbedR:::umap_build_csr_graph(
        indices, NULL, 0L, width, width, 1L,
        graph_mode = "binary", allow_wide = TRUE,
        force_wide = TRUE
    )
    init <- cbind(seq_len(rows) / 20, seq_len(rows) / 30,
        seq_len(rows) / 40)
    fit <- fastEmbedR:::umap_metal_optimize_csr_wide_cpp(
        graph$offsets, graph$neighbors, graph$weights,
        init, 2L, 0L, 0.1, 0.1, 1, 42L, 3L
    )
    expect_identical(dim(fit), c(rows, 3L))
    expect_true(all(is.finite(as.numeric(fit))))
    expect_identical(attr(fit, "metal_positive_edges"),
        as.character(length(graph$neighbors)))
})

test_that("resident Metal UMAP selects initialization by input type", {
    skip_if_not_installed("float")
    rows <- 48L
    cols <- 4L
    idx <- outer(seq_len(rows), seq_len(cols),
        function(i, j) as.integer((i + j - 1L) %% rows + 1L))
    dst <- matrix(as.double(rep(seq_len(cols), each = rows)), rows)
    cfg <- list(backend = "metal", min_dist = 0.1, n_threads = 1L,
        spectral_n_iter = 3L, init_scale = 1)
    start <- function(d, mode) {
        initialize_umap_gpu_host_knn(idx, d, cfg, mode, 42L, 2L)
    }
    expect_null(start(float::fl(dst), "fuzzy")$init)
    expect_null(start(dst, "binary")$init)
    initialized <- start(dst, "fuzzy")
    expect_identical(initialized$cfg$init_backend, "cpu")
    expect_true(all(is.finite(initialized$init)))
    if (embedding_metal_available_cpp()) {
        layout <- umap_knn(idx, dst, backend = "metal", n.cores = 1L)
        used <- attr(layout, "fastEmbedR_config")
        expect_identical(used$init_backend, "cpu")
        expect_identical(used$optimizer_backend, "metal")
        expect_gt(used$metal_gpu_epochs, 0)
        expect_true(is.finite(used$initialization_elapsed_sec))
        expect_true(all(is.finite(as.numeric(layout))))
    }
})

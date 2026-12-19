test_that("resident Metal UMAP initializes directly from prepared CSR", {
    skip_if_not(embedding_metal_available_cpp())
    previous <- options(fastEmbedR.metal_umap_csr_spectral = TRUE)
    on.exit(options(previous))
    local_mocked_bindings(
        spectral_knn_init = function(...) stop("Separate KNN initialization"),
        .package = "fastEmbedR")
    n <- 48L
    ids <- outer(seq_len(n), c(-2L, -1L, 1L, 2L),
        function(i, j) as.integer((i + j - 1L) %% n + 1L))
    fit <- umap_knn(ids, float::fl(matrix(1, n, ncol(ids))),
        backend = "metal", n.cores = 1L)
    cfg <- attr(fit, "fastEmbedR_config")
    expect_identical(cfg$init_backend, "metal_csr_diffusion")
    expect_identical(cfg$optimizer_backend, "metal")
    expect_gt(cfg$metal_initialization_allocated_bytes, 0)
    expect_identical(dim(fit), c(n, 2L))
    expect_true(all(is.finite(as.numeric(fit))))
})
test_that("compact Metal UMAP shares one float32 graph across stages", {
    skip_if_not(fastEmbedR:::embedding_metal_available_cpp())
    skip_if_not_installed("float")
    rows <- 96L
    width <- 8L
    ids <- outer(seq_len(rows), seq_len(width),
        function(i, j) (i + j - 1L) %% rows + 1L)
    dst <- float::fl(matrix(rep(seq_len(width), each = rows), rows))
    testthat::with_mocked_bindings({
        prep <- prepare_umap_knn(ids, dst, backend = "metal", n.cores = 1L)
        expect_true(prep$graph$metal_compact_resident)
        expect_null(prep$graph$epochs_per_sample)
        cfg <- prep$config
        cfg$n_components <- 2L
        init <- fastEmbedR:::compute_prepared_umap_init(prep, cfg, 42L)
        expect_s4_class(init$value, "float32")
        reusable <- umap_init(ids, distances = dst, backend = "metal")
        expect_s4_class(reusable$layout, "float32")
        fit <- umap_knn(ids, dst, backend = "metal", n.cores = 1L)
        expect_s4_class(fit, "float32")
        config <- attr(fit, "fastEmbedR_config")
        expect_identical(config$init_backend, "metal_csr_diffusion")
        expect_identical(config$metal_optimizer_pipeline,
            "metal_compact_edges")
        expect_true(all(is.finite(as.numeric(fit))))
        wide <- umap_knn(ids, dst, backend = "metal", n.cores = 1L,
            n_components = 3L)
        expect_s4_class(wide, "float32")
        expect_identical(dim(wide), c(rows, 3L))
        expect_true(all(is.finite(as.numeric(wide))))
    }, spectral_knn_init = function(...) stop("Unexpected second graph build"),
    scale_embedding_sdev_r = function(...) stop("Unexpected double scaling"),
    .package = "fastEmbedR")
})

test_that("resident spectral validates packed IDs and weights before use", {
    skip_if_not(embedding_metal_available_cpp())
    skip_if_not_installed("float")
    n <- 8200L
    ids <- seq_len(n) %% n
    run <- function(j, x) umap_csr_spectral_metal_cpp(0:n, as.integer(j),
        float::fl(matrix(x, n)), 2L, 3L, 19L, 2^28)
    for (bad in c(-1, n)) {
        expect_error(run(replace(ids, n, bad), rep(1, n)), "spectral edge")
    }
    for (bad in c(Inf, -Inf, NaN, -0.1)) {
        expect_error(run(ids, replace(rep(1, n), n, bad)), "spectral edge")
    }
    x <- replace(rep(1, n), n, -0.0)
    expect_true(all(is.finite(run(ids, x))))
})

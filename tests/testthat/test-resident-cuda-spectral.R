test_that("resident CUDA spectral checks CSR bounds and its device budget", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    offsets <- 0:8
    ids <- c(1L, 0L, 3L, 2L, 5L, 4L, 7L, 6L)
    fit <- function(off, to, weights = rep(1, 8L), cap = Inf) {
        fastEmbedR:::resident_cuda_spectral_cpp(off, to, weights, 2L, 3L,
            42L, 4L, 64 * 1024^2, cap)
    }
    expect_error(fit(offsets, ids, cap = 1024), "budget")
    expect_error(fit(replace(offsets, 4L, 1L), ids), "offset|CSR")
    expect_error(fit(replace(offsets, 4L, 2.5), ids), "offset|CSR")
    expect_error(fit(offsets, replace(ids, 1L, 8L)), "edge|CSR|target")
    expect_error(fit(offsets, ids, c(NaN, rep(1, 7L))), "edge|CSR|weight")
})

test_that("resident host KNN uses the CUDA spectral solver on its CSR", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    skip_if_not_installed("float")
    set.seed(712L)
    knn <- test_exact_knn(matrix(rnorm(96L * 8L), 96L), k = 30L,
        exclude_self = TRUE)
    knn$distances <- float::fl(knn$distances)
    local_mocked_bindings(
        spectral_knn_init = function(...) stop("Unexpected KNN rebuild"),
        .package = "fastEmbedR")
    fit <- umap(knn, backend = "cuda", storage = "resident", seed = 42L,
        n.cores = 1L)
    expect_identical(fit$parameters$init_backend, "native_cuda_cached_spectral")
    expect_identical(fit$parameters$optimizer_backend, "cuda")
    expect_equal(fit$metrics$knn_elapsed, 0)
    expect_true(all(is.finite(as.numeric(fit$layout))))
    prepared <- prepare_umap_knn(knn, backend = "cuda", n.cores = 1L)
    layout <- umap_knn(prepared, backend = "cuda", seed = 42L)
    cfg <- attr(layout, "fastEmbedR_config")
    expect_identical(cfg$init_backend, "native_cuda_cached_spectral")
    expect_true(all(is.finite(as.numeric(layout))))
})

test_that("CUDA spectral QR repairs deficient columns reproducibly", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    # The three pairs have only five nontrivial directions. Padding with
    # isolates forces rank repair in both the eight- and nine-column solves.
    ids <- c(1L, 0L, 3L, 2L, 5L, 4L)
    for (n in c(6L, 131L)) {
        offsets <- pmin(0:n, length(ids))
        for (dims in c(2L, 3L)) {
            solve <- function() {
                fastEmbedR:::resident_cuda_spectral_cpp(
                    offsets, ids, rep(1, 6L), dims, 3L, 61L, 31L,
                    64 * 1024^2, Inf)
            }
            fit <- solve()
            expect_identical(fit$backend_used, "native_cuda_cached_spectral")
            expect_identical(dim(fit$layout), c(n, dims))
            expect_true(all(is.finite(fit$layout)))
            expect_equal(max(abs(fit$layout)), 10, tolerance = 1e-4)
            expect_identical(fit$layout, solve()$layout)
        }
    }
})

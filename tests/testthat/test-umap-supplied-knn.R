test_that("UMAP rejects supplied KNN with the wrong row count", {
    x <- as.matrix(iris[1:20, 1:4])
    nn <- precompute_knn(x[1:10, ], k = 4L, backend = "cpu")
    expect_error(umap(x, nn = nn, n_neighbors = 3L, backend = "cpu"),
        "row count must match", fixed = TRUE)
})

test_that("UMAP honors and reports supplied host KNN width", {
    x <- as.matrix(iris[1:20, 1:4])
    nn <- precompute_knn(x, k = 5L, backend = "cpu")
    fit <- umap(x, nn = nn, n_neighbors = 3L, backend = "cpu",
        keep_knn = TRUE, n.cores = 1L)
    expect_equal(dim(fit$layout), c(20L, 2L))
    expect_true(all(is.finite(fit$layout)))
    expect_equal(ncol(fit$knn$indices), 3L)
    expect_equal(fit$knn$indices, nn$indices[, 1:3, drop = FALSE])
    expect_equal(fit$metrics$n_neighbors, 3L)
    expect_equal(fit$parameters$knn_n_neighbors, 3L)
    expect_error(umap(x, nn = nn, n_neighbors = 6L, backend = "cpu"),
        "larger than the supplied KNN width", fixed = TRUE)

    default <- umap(x, nn = nn, backend = "cpu", n.cores = 1L)
    expect_equal(default$metrics$n_neighbors, 5L)
    expect_equal(default$parameters$knn_n_neighbors, 5L)

    supplied <- list(indices = cbind(seq_len(nrow(x)), nn$indices),
        distances = cbind(0,
            fastEmbedR:::embedding_dense_double_matrix(nn$distances)))
    default_self <- umap(x, nn = supplied, backend = "cpu",
        keep_knn = TRUE, n.cores = 1L)
    expect_equal(ncol(default_self$knn$indices), 5L)
    expect_equal(default_self$parameters$knn_n_neighbors, 5L)
})

test_that("UMAP trims non-self neighbors while preserving float32 distances", {
    skip_if_not_installed("float")
    x <- as.matrix(iris[1:20, 1:4])
    nn <- precompute_knn(x, k = 5L, backend = "cpu")
    distances <- fastEmbedR:::embedding_dense_double_matrix(nn$distances)
    supplied <- list(indices = cbind(seq_len(nrow(x)), nn$indices),
        distances = float::fl(cbind(0, distances)))
    fit <- umap(x, nn = supplied, n_neighbors = 3L, backend = "cpu",
        keep_knn = TRUE, n.cores = 1L)
    expect_equal(fit$knn$indices, nn$indices[, 1:3, drop = FALSE])
    expect_s4_class(fit$knn$distances, "float32")
    expect_equal(fit$parameters$knn_n_neighbors, 3L)
    expect_true(all(is.finite(fit$layout)))

    default <- umap(x, nn = supplied, backend = "cpu",
        keep_knn = TRUE, n.cores = 1L)
    expect_equal(ncol(default$knn$indices), 5L)
    expect_equal(default$parameters$knn_n_neighbors, 5L)
})

test_that("UMAP rejects incompatible GPU KNN widths without materializing", {
    nn <- structure(list(n_query = 8L, k = 3L, exclude_self = TRUE),
        class = "fastEmbedR_gpu_knn")
    expect_error(fastEmbedR:::validate_umap_supplied_knn(nn, "cuda", 8L, 2L),
        "GPU KNN width must match", fixed = TRUE)
    expect_identical(
        fastEmbedR:::validate_umap_supplied_knn(nn, "cuda", 8L, 3L), nn)
    expect_error(fastEmbedR:::validate_umap_supplied_knn(nn, "cuda", 9L, 3L),
        "incompatible with UMAP", fixed = TRUE)
})

test_that("UMAP uses the requested workers for both float32 KNN checks", {
    skip_if_not_installed("float")
    n <- 32L
    ids <- outer(seq_len(n), 0:4, function(i, j) (i + j - 1L) %% n + 1L)
    nn <- list(indices = ids, distances = float::fl(matrix(rep(0:4,
        each = n), n)))
    seen <- integer()
    strip <- fastEmbedR:::strip_self_neighbors_float_cpp
    observe <- function(indices, distances, n_threads = 1L) {
        seen <<- c(seen, n_threads)
        strip(indices, distances, n_threads)
    }
    testthat::local_mocked_bindings(strip_self_neighbors_float_cpp = observe,
        massive_validate_devices = function(...) stop("before CUDA"),
        .package = "fastEmbedR")
    x <- as.matrix(iris[seq_len(n), 1:4])
    fit <- umap(x, nn = nn, backend = "cpu", n.cores = 1L)
    expect_identical(fit$metrics$n_neighbors, 4L)
    expect_identical(seen, c(1L, 1L))
    checked <- fastEmbedR:::validate_umap_supplied_knn(nn, "cuda", n, 4L, 3L)
    expect_error(fastEmbedR:::fit_cuda_umap_from_neighbors(
        checked, NULL, 42L, 3L, 5L, 0L), "before CUDA")
    expect_identical(seen, c(1L, 1L, 3L, 3L))
    checked$indices[1, 1] <- NA_integer_
    expect_error(fastEmbedR:::fit_cuda_umap_from_neighbors(
        checked, NULL, 42L, 3L, 5L, 0L), "NA values")
})

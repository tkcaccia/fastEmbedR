test_that("resident PCA selects both CUDA fit and score projection", {
    x <- matrix(seq_len(24L) / 24, nrow = 8L)
    covariance <- diag(c(3, 2, 1))
    calls <- character()
    with_mocked_bindings({
        fit <- pca(x, ncomp = 2L, backend = "cuda",
            devices = c(0L, 1L), xtest = x[1:2, , drop = FALSE])
        expect_identical(calls, c("fit", "project", "project"))
        expect_identical(fit$gpu_devices, c(0L, 1L))
        expect_identical(fit$gpu_identity, c("GPU-A", "GPU-B"))
        expect_identical(fit$engine,
            "native_cuda_multigpu_covariance")
        expect_identical(dim(fit$scores), c(8L, 2L))
        expect_identical(dim(fit$scores_test), c(2L, 2L))
        expect_identical(fit$test_projection_devices,
            c(0L, 1L))
        expect_identical(fit$device_rows,
            list(covariance = c(4L, 4L), projection = c(4L, 4L)))
        expect_identical(fit$test_projection_device_rows, c(1L, 1L))
    },
    massive_validate_devices = function(devices, ...) devices,
    massive_cuda_device_uuids = function(...)
        c("GPU-A", "GPU-B"),
    pca_cuda_resident_covariance_cpp = function(...) {
        calls <<- c(calls, "fit")
        list(center = colMeans(x), covariance = covariance,
            device_rows = c(4L, 4L))
    },
    pca_cuda_resident_project_cpp = function(input, devices, center,
            scale, loadings) {
        calls <<- c(calls, "project")
        list(scores = matrix(1, nrow(input), ncol(loadings)),
            device_rows = rep(nrow(input) %/% 2L, 2L))
    }, .package = "fastEmbedR")
})

test_that("resident PCA device requests do not fall back", {
    x <- matrix(seq_len(24L) / 24, nrow = 8L)
    expect_error(pca(x, backend = "cpu", devices = c(0L, 1L)),
        "requires CUDA")
    expect_error(pca(x, backend = "cuda", devices = integer()),
        "at least one")
    expect_error(pca(x, backend = "cuda", devices = c(0L, 1L),
        checkpoint = TRUE), "out_of_core")
})

test_that("resident PCA permits a matched one-GPU covariance baseline", {
    x <- matrix(seq_len(24L) / 24, nrow = 8L)
    with_mocked_bindings({
        fit <- pca(x, ncomp = 2L, backend = "cuda", devices = 0L)
        expect_identical(fit$engine, "native_cuda_covariance")
        expect_identical(fit$gpu_devices, 0L)
        expect_identical(dim(fit$scores), c(8L, 2L))
    },
    massive_validate_devices = function(devices, ...) devices,
    massive_cuda_device_uuids = function(...) "GPU-A",
    pca_cuda_resident_covariance_cpp = function(...) {
        list(center = colMeans(x), covariance = diag(c(3, 2, 1)),
            device_rows = nrow(x))
    },
    pca_cuda_resident_project_cpp = function(input, devices, center,
            scale, loadings) {
        list(scores = matrix(1, nrow(input), ncol(loadings)),
            device_rows = nrow(input))
    }, .package = "fastEmbedR")
})

test_that("resident CUDA PCA passes float32 input to both native stages", {
    skip_if_not_installed("float")
    values <- matrix(seq_len(24L) / 24, nrow = 8L)
    x <- float::fl(values)
    test <- x[1:2, , drop = FALSE]
    with_mocked_bindings({
        fit <- pca(x, backend = "cuda", devices = c(0L, 1L), xtest = test)
        expect_identical(fit$gpu_devices, c(0L, 1L))
        expect_identical(dim(fit$scores), c(8L, 2L))
        expect_identical(dim(fit$scores_test), c(2L, 2L))
        expect_named(fit$timing, c("covariance", "decomposition", "scores",
            "total"))
    },
    massive_validate_devices = function(devices, ...) devices,
    massive_cuda_device_uuids = function(...) c("GPU-A", "GPU-B"),
    pca_cuda_resident_covariance_cpp = function(input, devices, center) {
        expect_identical(input, x)
        list(center = colMeans(values), covariance = diag(c(3, 2, 1)),
            device_rows = c(4L, 4L))
    },
    pca_cuda_resident_project_cpp = function(input, devices, center,
            scale, loadings) {
        expect_identical(input, if (nrow(input) == 8L) x else test)
        list(scores = matrix(1, nrow(input), ncol(loadings)),
            device_rows = rep(nrow(input) %/% 2L, 2L))
    }, .package = "fastEmbedR")
})

test_that("auto PCA retains the resident CUDA device request", {
    x <- matrix(seq_len(24L) / 24, nrow = 8L)
    with_mocked_bindings({
        fit <- fastEmbedR:::run_massive_auto_pca(x, 2L, NULL,
            TRUE, FALSE, "cuda", 1L, 4L, FALSE, NULL, NULL,
            "512MB", FALSE, FALSE, c(0L, 1L))
        expect_identical(fit$requested_devices, c(0L, 1L))
        expect_identical(fit$massive_auto, "in_memory")
    },
    massive_pca_auto_route = function(...)
        list(mode = "off", data = x, estimate = 1024),
    pca = function(..., devices) {
        list(requested_devices = devices)
    }, .package = "fastEmbedR")
})

test_that("parallel PCA rejects invalid columns before CUDA dispatch", {
    x <- matrix(as.double(seq_len(36)), 9L, 4L)
    x[9L, 4L] <- .Machine$double.xmax
    for (centered in c(FALSE, TRUE)) {
        expect_error(fastEmbedR:::pca_cuda_resident_covariance_cpp(
            x, c(0L, 1L), centered), "finite float32 input")
    }
})

test_that("resident CUDA PCA accumulates all batches on each device", {
    skip_if_not_installed("float")
    skip_if_not(isTRUE(fastEmbedR:::embedding_cuda_available_cpp()))
    n <- fastEmbedR:::massive_cuda_device_count_cpp()
    skip_if(n < 1L)
    set.seed(583)
    x <- matrix(rnorm(16393L * 7L), 16393L, 7L)
    x[, 7L] <- 2 * x[, 1L] + x[, 7L] + 5
    x[, 5L] <- 3 * x[, 2L] - 1
    for (input in list(x, float::fl(x))) {
        data <- if (is.double(input)) x else float::dbl(input)
        for (size in seq_len(min(n, 2L))) {
            devices <- rev(seq_len(size) - 1L)
            rows <- as.integer(diff(floor(0:size * nrow(data) / size)))
            for (centered in c(FALSE, TRUE)) {
                fit <- pca(input, ncomp = 3L, backend = "cuda",
                    devices = devices, center = centered, scale = TRUE)
                expect_identical(fit$mean_workers, size)
                expect_identical(fit$covariance_reduction,
                    "cuda_fp64_per_device")
                expect_identical(fit$device_rows, list(
                    covariance = rows, projection = rows))
                means <- if (centered) colMeans(data) else rep(0, 7L)
                expect_equal(fit$center, means, tolerance = 1e-10)
                z <- scale(data, center = means, scale = TRUE)
                expect_equal(fit$scale, attr(z, "scaled:scale"),
                    tolerance = 2e-5)
                values <- eigen(crossprod(z), symmetric = TRUE)$values
                expect_equal(fit$singular_values, sqrt(values[1:3]),
                    tolerance = 2e-5)
                expect_equal(unname(fit$scores),
                    unname(z %*% fit$loadings), tolerance = 2e-5)
            }
        }
    }
})

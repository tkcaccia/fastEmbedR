test_that("CUDA t-SNE scopes matrix preprocessing to the first GPU", {
    current <- 0L
    visits <- integer()
    fail <- FALSE
    local_mocked_bindings(
        massive_cuda_device_count_cpp = function() 3L,
        massive_cuda_memory_cpp = function() list(device = current),
        massive_cuda_select_cpp = function(device) {
            current <<- device
            visits <<- c(visits, device)
        },
        run_matrix_input_tsne = function(data, nn, settings, ...) {
            expect_identical(current, settings$devices[[1L]])
            if (fail) stop("PCA failed")
            settings$devices
        }, .package = "fastEmbedR")
    fit <- function(ids) dispatch_tsne_resident(
        matrix(0, 50L, 2L), NULL, list(backend = "cuda", devices = ids),
        NULL, list(), ids, FALSE)
    for (ids in list(c(2, 3), c(2, 2), 1.5, -1, NA_integer_, integer()))
        expect_error(fit(ids), "distinct available CUDA devices")
    expect_identical(visits, integer())
    expect_identical(fit(c(2, 1)), 2:1)
    expect_identical(visits, c(2L, 0L))
    fail <- TRUE
    expect_error(fit(1), "PCA failed")
    expect_identical(current, 0L)
})

test_that("saved neighbors use the requested GPU for PCA and the fit", {
    current <- 0L
    visited <- integer()
    local_mocked_bindings(
        resolve_embedding_backend = function(backend) backend,
        massive_cuda_device_count_cpp = function() 3L,
        massive_cuda_memory_cpp = function() list(device = current),
        massive_cuda_select_cpp = function(device) current <<- device,
        make_opentsne_pca_init_from_data = function(...) {
            visited <<- c(visited, current)
            matrix(1, 101L, 2L)
        },
        fast_knn_opentsne_materialized = function(..., devices) {
            expect_identical(current, devices[[1L]])
            visited <<- c(visited, current)
            stop("Reached optimizer")
        }, .package = "fastEmbedR")
    ids <- outer(0:100, 1:30, function(i, j) (i + j) %% 101L + 1L)
    knn <- list(indices = ids, distances = matrix(1, 101L, 30L))
    x <- matrix(0, 101L, 4L)
    expect_error(tsne_knn(knn, init_data = x, devices = 1, backend = "cuda"),
        "Reached optimizer")
    expect_identical(visited, c(1L, 1L))
    expect_identical(current, 0L)
    expect_error(run_knn_input_tsne(knn, NULL, list(init_data = x,
        n_components = 2L, devices = 2:1, backend = "cuda",
        perplexity = 30), list()), "Reached optimizer")
    expect_identical(visited, c(1L, 1L, 2L, 2L))
    expect_identical(current, 0L)
})

test_that("CUDA graph ownership is checked before the fit", {
    current <- 0L
    local_mocked_bindings(
        resolve_embedding_backend = function(backend) backend,
        massive_cuda_device_count_cpp = function() 3L,
        massive_cuda_memory_cpp = function() list(device = current),
        massive_cuda_select_cpp = function(device) current <<- device,
        run_gpu_tsne_knn = function(indices, init_data, settings, ...) {
            expect_identical(settings$devices[[1L]], current)
            current
        }, .package = "fastEmbedR")
    graph <- structure(list(n_query = 101L, k = 30L, device = 1L),
        class = "fastEmbedR_gpu_knn")
    fit <- function(d) tsne_knn(graph, devices = d, backend = "cuda")
    expect_identical(fit(NULL), 1L)
    expect_identical(fit(1), 1L)
    expect_error(fit(2), "different CUDA device")
    expect_error(fit(-1), "distinct available CUDA devices")
    expect_identical(fit(c(2, 1)), 2L)
    expect_identical(current, 0L)
})

test_that("CUDA PCA handles follow device switches on one thread", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    skip_if_not(fastEmbedR:::massive_cuda_device_count_cpp() >= 2L)
    old <- fastEmbedR:::massive_cuda_memory_cpp()$device
    on.exit(fastEmbedR:::massive_cuda_select_cpp(old), add = TRUE)
    set.seed(448)
    x <- matrix(rnorm(257L * 36L), 257L)
    for (device in c(0L, 1L, 0L)) {
        fastEmbedR:::massive_cuda_select_cpp(device)
        for (method in c("rsvd", "auto")) {
            fit <- fastEmbedR:::fastembedr_cuda_pca(
                x, ncomp = 2L, method = method, seed = 42L)
            expect_match(fit$backend, "^cuda_")
            projected <- scale(x, fit$center, FALSE) %*% fit$loadings
            expect_lt(max(abs(fit$scores - projected)), 1e-4)
            expect_equal(fastEmbedR:::massive_cuda_memory_cpp()$device,
                device)
        }
    }
})

test_that("CUDA t-SNE reuses streams and FFT plans only on their GPU", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    count <- fastEmbedR:::massive_cuda_device_count_cpp()
    old <- fastEmbedR:::massive_cuda_memory_cpp()$device
    on.exit(fastEmbedR:::massive_cuda_select_cpp(old), add = TRUE)
    i <- 1:97
    ids <- outer(i - 1L, 1:3, "+") %% length(i) + 1L
    distances <- matrix(rep(1:3, each = length(i)), nrow = length(i))
    start <- cbind(cos(i), sin(i))
    devices <- if (count >= 2L) c(0L, 1L, 0L) else 0L
    for (device in devices) {
        y <- fastEmbedR::tsne_knn(ids, distances, Y_init = start,
            n_neighbors = 3L, perplexity = 3, backend = "cuda",
            devices = device, early_exaggeration_iter = 0L,
            n_iter = 1L, learning_rate = 1, auto_config = FALSE)
        cfg <- attr(y, "fastEmbedR_config")
        expect_identical(cfg$repulsion, "fft_grid_cuda_cufft")
        expect_true(all(is.finite(y)))
        expect_identical(cfg$gpu_devices, device)
        expect_identical(fastEmbedR:::massive_cuda_memory_cpp()$device, old)
    }
})

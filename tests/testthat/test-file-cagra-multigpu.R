test_that("UMAP and file KNN select the admitted CUDA reference shards", {
    devices <- c(1L, 3L)
    profile <- list(graph_degree = 32L, intermediate_degree = 64L,
        batch_rows = 512L, memory_limit_bytes = 32 * 2^30,
        builder = "nn_descent")
    request <- NULL
    native_request <- NULL
    available <- TRUE
    multi_selector <- TRUE
    testthat::local_mocked_bindings(cuvs_available = function() available,
        .package = "faissR")
    testthat::local_mocked_bindings(
        resolve_embedding_backend = identity,
        massive_available_ram_bytes = function() 40 * 2^30,
        massive_auto_cuda_free = function(selected, rows) {
            expect_identical(selected, devices)
            8 * 2^30
        },
        faissr_knn_select_cpp = function(spec) {
            request <<- spec
            enabled <- spec$allow_cuda_profile ||
                (multi_selector && !is.null(spec$cuda_device_count))
            list(backend = "cuda", method = if (enabled) "cagra_width4" else
                "ivf", target_recall = .99, cuda_cagra_profile = profile)
        },
        faissr_cuvs_multi_cagra_cpp = function(spec) {
            native_request <<- spec
            list(backend_used = "cuda_cuvs_multi_cagra", devices = devices,
                distribution_plan = list(selected = "sharded"),
                distribution = "sharded",
                indices = matrix(1L, nrow(spec$data), spec$k),
                distances = matrix(1, nrow(spec$data), spec$k), exact = FALSE)
        },
        massive_validate_devices = function(selected, ...) selected,
        precompute_knn_file_cagra = function(data, k, output, budget,
                selection, audit_rows, selected, checkpoint, workers) {
            expect_identical(selected, devices)
            expect_identical(selection$cuda_cagra_profile, profile)
            expect_equal(budget, 32 * 2^30)
            list(method = "cuda_cuvs_cagra_file_multi_sharded")
        },
        .package = "fastEmbedR")
    old <- options(fastEmbedR.cuda_knn_method = "auto")
    on.exit(options(old), add = TRUE)
    fit <- fastEmbedR:::compute_umap_matrix_knn(matrix(0, 500000L, 2L),
        NULL, 1L, "euclidean", list(backend = "cuda", target_recall = .99,
            n_threads = 8L), devices)
    expect_identical(fit$engine, "cuda_cuvs_multi_cagra")
    expect_identical(native_request$devices, devices)
    expect_identical(native_request$merge_workers, 2L)
    expect_identical(native_request$batch_rows, 512L)
    expect_true(native_request$overlap_merge)
    expect_identical(native_request$memory_limit_bytes, 32 * 2^30)
    expect_true(native_request$nn_descent)
    expect_identical(request$cuda_device_count, 2L)
    expect_equal(request$cuda_free_bytes, 8 * 2^30)
    src <- list(nrow = 10000000L, ncol = 96L, format = "view",
        source = list(format = "fbin"))
    graph <- fastEmbedR:::precompute_knn_backed(src, 30L, "euclidean", "cuda",
        1L, "unused", "32GB", devices, FALSE, FALSE, 100L, .99, 0L)
    expect_identical(graph$method, "cuda_cuvs_cagra_file_multi_sharded")
    expect_true(request$file_backed)
    expect_false(request$allow_cuda_profile)
    expect_identical(request$cuda_device_count, 2L)
    multi_selector <- FALSE
    old_policy <- fastEmbedR:::fastembedr_embedding_nn_policy("cuda",
        10000000L, 96L, .99, cuda_devices = devices)
    expect_identical(old_policy$method, "ivf")
    multi_selector <- TRUE
    available <- FALSE
    policy <- fastEmbedR:::fastembedr_embedding_nn_policy("cuda", 10000000L,
        96L, .99, cuda_devices = devices)
    expect_identical(policy$method, "ivf")
    expect_false(request$allow_cuda_profile)
    expect_null(request$cuda_device_count)
})

test_that("CUDA file CAGRA searches disjoint reference shards", {
    skip_if_not_installed("faissR")
    skip_if_not(faissR::cuvs_available())
    skip_if_not(fastEmbedR:::massive_cuda_device_count_cpp() >= 2L)

    old <- options(fastEmbedR.cuda_knn_method = "cagra_width4")
    on.exit(options(old), add = TRUE)
    dir <- tempfile("cagra-shards-")
    dir.create(dir)
    on.exit(unlink(dir, recursive = TRUE), add = TRUE)
    rows <- 500001L
    set.seed(177)
    x <- matrix(rnorm(4L * rows), rows)
    path <- file.path(dir, "source.f32")
    writeBin(as.double(t(x)), path, size = 4L, endian = "little")
    data <- massive_matrix(path, rows, 4L)
    graph <- precompute_knn(data, k = 8L, backend = "cuda",
        devices = 0:1, output = file.path(dir, "neighbors"),
        n.cores = 1L, audit_rows = 16L, target_recall = 0.99)
    expect_identical(graph$method, "cuda_cuvs_cagra_file_multi_sharded")
    expect_identical(graph$device_ids, 0:1)
    expect_equal(graph$cagra_settings$shard_rows, c(250001, 250000))
    expect_identical(graph$knn_provider, "faissR")
    expect_equal(graph$cagra_settings$batch_rows, 4096L)
    expect_equal(graph$resources$chunk_rows, 8192L)
    expect_true(graph$query_merge_overlap_enabled)
    expect_equal(graph$search_timing$device_query_rows, rep(rows, 2L))
    expect_true(graph$validated)
    expect_true(is.finite(graph$observed_recall))
})

test_that("file CAGRA forwards distinct CPU build and merge limits", {
    skip_if_not_installed("faissR")
    seen <- NULL
    testthat::local_mocked_bindings(
        cuvs_cagra_wide_file_multi = function(..., merge_workers,
                build_workers) {
            seen <<- c(merge_workers, build_workers)
            stop("observed build")
        }, .package = "faissR")
    testthat::local_mocked_bindings(
        massive_knn_paths = function(...) NULL,
        massive_checkpoint_source_identity = function(...) NULL,
        .package = "fastEmbedR")
    selection <- list(backend = "cuda", method = "cagra_width4",
        target_recall = .99)
    for (workers in c(1L, 2L, 8L)) {
        expect_error(fastEmbedR:::precompute_knn_file_cagra(
            list(nrow = 100001L, ncol = 96L), 30L, "unused", 2^34,
            selection, 0L, 0:1, FALSE, workers), "observed build")
        expect_identical(seen, c(min(2L, workers), workers))
    }
})

test_that("file CAGRA forwards independent caps and workers together", {
    skip_if_not_installed("faissR")
    seen <- NULL
    testthat::local_mocked_bindings(
        file_cagra_multi_build_cpp = function(source, k, batch, limit, ...,
                merge_workers, build_workers) {
            seen <<- list(batch, limit, merge_workers, build_workers)
            stop("observed budgets")
        }, .package = "faissR")
    testthat::local_mocked_bindings(
        massive_knn_paths = function(...) NULL,
        massive_checkpoint_source_identity = function(...) NULL,
        .package = "fastEmbedR")
    caps <- list(memory_limit_bytes = 24 * 2^30, device_limit_bytes = 12 * 2^30)
    profile <- list(graph_degree = 32L, intermediate_degree = 64L,
        batch_rows = 256L, memory_limit_bytes = caps$memory_limit_bytes,
        builder = "nn_descent")
    sel <- list(backend = "cuda", method = "cagra_width4", target_recall = .99,
        cuda_cagra_admission = caps, cuda_cagra_profile = profile)
    for (workers in c(1L, 5L, 8L)) {
        expect_error(fastEmbedR:::precompute_knn_file_cagra(
            list(nrow = 10000000L, ncol = 96L), 30L, "unused", 12 * 2^30,
            sel, 0L, 0:1, FALSE, workers), "observed budgets")
        expect_identical(seen, list(256L, c(ram = 24, vram = 12) * 2^30,
            min(2L, workers), workers))
    }
})

test_that("file CAGRA keeps the scalar guard and forwards paired limits", {
    limits <- list(ram = 24 * 2^30, vram = 12 * 2^30)
    testthat::local_mocked_bindings(cuvs_available = function() TRUE,
        .package = "faissR")
    testthat::local_mocked_bindings(resolve_embedding_backend = identity,
        massive_available_ram_bytes = function() 32 * 2^30,
        massive_auto_cuda_free = function(...) 13 * 2^30,
        faissr_knn_select_cpp = function(spec) {
            expect_equal(spec$memory_limit_bytes, limits$vram)
            expect_equal(spec$cuda_file_limits, unlist(limits))
            list(backend = "cuda", method = "cagra_width4")
        },
        precompute_knn_selected_cagra = function(...) TRUE,
        .package = "fastEmbedR")
    src <- list(nrow = 10000003L, ncol = 96L, format = "f32")
    for (devices in list(NULL, 0:1)) {
        expect_true(fastEmbedR:::precompute_knn_backed(src, 30L,
            "euclidean", "cuda", 1L, "unused", limits, devices,
            FALSE, FALSE, 100L, .99, 0L))
    }
})

test_that("old faissR cannot lose multi-GPU file CAGRA limits", {
    testthat::local_mocked_bindings(
        cuvs_cagra_wide_file_multi = function(..., merge_workers) NULL,
        .package = "faissR")
    outcome <- "ivf"
    testthat::local_mocked_bindings(faissr_knn_select_cpp = function(spec) {
        if (outcome == "error") stop("old capacity check")
        list(method = outcome)
    }, .package = "fastEmbedR")
    select <- function() fastEmbedR:::file_cagra_multi_select(list())
    expect_identical(select()$method, "ivf")
    outcome <- "cagra_width4"
    expect_error(select(), "Update faissR")
    outcome <- "error"
    expect_error(select(), "old capacity check\nUpdate faissR")
})

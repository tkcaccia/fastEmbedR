test_that("resident CAGRA admits and uses the selected CUDA device", {
    old <- options(fastEmbedR.cuda_knn_method = "auto",
        faissR.cuvs_cagra_profile = NULL)
    on.exit(options(old))
    current <- 0L
    free <- c(2, 90) * 2^30
    returned <- 1L
    testthat::local_mocked_bindings(cuvs_available = function() TRUE,
        cuvs_cagra_wide_self = function(..., profile) {
            expect_identical(current, 1L)
            expect_equal(profile$batch_rows, 512)
            list(device_ids = returned)
        }, .package = "faissR")
    testthat::local_mocked_bindings(
        resolve_embedding_backend = identity,
        massive_available_ram_bytes = function() 220 * 2^30,
        massive_cuda_device_count_cpp = function() 2L,
        massive_cuda_device_cpp = function() current,
        massive_cuda_memory_cpp = function()
            list(device = current, free_bytes = free[current + 1L]),
        massive_cuda_select_cpp = function(i) current <<- i,
        .package = "fastEmbedR")
    plan <- function(device) fastEmbedR:::fastembedr_embedding_nn_policy(
        "cuda", 50000000L, 96L, .99, 30L, cuda_devices = device)
    fit <- plan(1L)
    expect_identical(current, 0L)
    expect_identical(fit$method, "cagra_width4")
    admission <- fit$selection$cuda_cagra_admission
    expect_equal(admission$free_device_bytes, free[2L])
    expect_equal(admission$device_count, 1L)
    expect_error(plan(0L), "available RAM or VRAM")
    run <- function() fastEmbedR:::run_faissr_cuda_cagra(matrix(1),
        30L, fit$method, "euclidean", "float", .99, 1L,
        fit$selection$cuda_cagra_profile)
    expect_identical(run()$device_ids, 1L)
    expect_identical(current, 0L)
    returned <- 0L
    expect_error(run(), "selected CAGRA device")
    expect_identical(current, 0L)
})

test_that("forced CAGRA checks the effective single-device profile", {
    profile <- list(graph_degree = 32L, intermediate_degree = 64L,
        batch_rows = 512L, memory_limit_bytes = 12 * 2^30)
    old <- options(faissR.cuvs_cagra_profile = profile)
    on.exit(options(old))
    current <- 0L
    result <- list(device_ids = 1L)
    testthat::local_mocked_bindings(
        massive_cuda_device_cpp = function() current,
        massive_cuda_select_cpp = function(i) current <<- i,
        .package = "fastEmbedR")
    testthat::local_mocked_bindings(
        cuvs_cagra_wide_self = function(..., profile) {
            expect_identical(profile, getOption("faissR.cuvs_cagra_profile"))
            expect_identical(current, 1L)
            result
        }, .package = "faissR")
    run <- function() fastEmbedR:::run_faissr_cuda_cagra(matrix(1),
        30L, "cagra_width4", "euclidean", "float", .99, 1L)
    expect_identical(run()$device_ids, 1L)
    expect_identical(current, 0L)
    result <- list(device_ids_extra = 1L)
    expect_error(run(), "selected CAGRA device")
    expect_identical(current, 0L)
    options(faissR.cuvs_cagra_profile = NULL)
    expect_error(run(), "requires CUDA device 0")
    expect_identical(current, 0L)
})

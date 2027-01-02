test_that("fresh file PCA budgets one ordered block per CUDA device", {
    local_mocked_bindings(
        massive_cuda_memory_cpp = function() list(device = 1L,
            free_bytes = 10 * 1024^3),
        massive_auto_cuda_free = function(...) 2 * 1024^3)
    x <- list(format = "f32", nrow = 23, ncol = 4)
    cap <- list(ram = 1024^3, vram = 256 * 1024^2)
    plan <- function(checkpoint = FALSE, limit = cap)
        massive_pca_device_plan(x, 2L, 2L, 4L,
            limit, "cuda", 1:0, checkpoint)
    r <- plan()
    expect_identical(r$ordered_cuda_devices, 1:0)
    expect_identical(r$cuda_input_readers, 2L)
    serial <- massive_pca_device_plan(x, 2L, 1L, 4L,
        cap, "cuda", 1:0, FALSE)
    expect_identical(serial$cuda_input_readers, 1L)
    expect_identical(r$input_buffer_bytes, serial$input_buffer_bytes)
    expect_equal(r$input_buffer_bytes, 2 * 4 * 4 * 4)
    expect_lte(r$peak_ram_bytes, cap$ram)
    expect_lte(r$peak_vram_bytes, cap$vram)
    expect_identical(massive_pca_ordered_rows(x, r, c(12, 11)), c(12, 11))
    expect_error(massive_pca_ordered_rows(x, r, c(11, 12)), "ownership")
    expect_error(plan(limit = list(ram = cap$ram, vram = 1024)), "CUDA")
    expect_identical(plan(TRUE)$gpu_devices, 1:0)
    expect_null(plan(TRUE)$ordered_cuda_devices)
})

test_that("ordered CUDA covariance and projection check completed rows", {
    local_mocked_bindings(
        massive_pca_covariance_cuda_cpp = function(..., devices) {
            expect_identical(devices, 1:0)
            list(center = rep(0, 3), covariance = diag(3),
                device_rows = c(8, 5))
        },
        massive_pca_project_cuda_cpp = function(x, ..., devices) {
            expect_identical(x$n_threads, 2L)
            expect_identical(devices, 1:0)
            c(8, 5)
        })
    x <- list(format = "f32", nrow = 13, ncol = 3)
    r <- list(chunk_rows = 4L, ordered_cuda_devices = 1:0)
    fit <- massive_pca_decomposition(x, 2L, TRUE, FALSE,
        r, 2L, "cuda", 42L)
    expect_identical(fit$fit_statistics_backend, "ordered_cuda_covariance")
    expect_identical(fit$fit_device_rows, c(8, 5))
    projected <- massive_pca_project(x, "scores.f32", fit, r, 2L,
        "cuda", list(), 1:0, "available", FALSE, FALSE)
    expect_identical(projected$projection_device_rows, fit$fit_device_rows)
    expect_identical(projected$gpu_devices, fit$fit_devices)
})

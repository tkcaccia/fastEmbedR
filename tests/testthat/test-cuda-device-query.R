test_that("VRAM is queried only on the selected CUDA cards", {
    active <- 0L
    queries <- integer()
    fail <- FALSE
    local_mocked_bindings(
        massive_cuda_device_count_cpp = function() 3L,
        massive_cuda_device_cpp = function() active,
        massive_cuda_select_cpp = function(device) active <<- device,
        massive_cuda_memory_cpp = function() {
            queries <<- c(queries, active)
            if (active == 0L) stop("Unexpected query on GPU 0")
            if (active == 1L && fail) stop("VRAM query failed")
            list(free_bytes = c(12, 9, 16)[active + 1L] * 2^30)
        },
        .package = "fastEmbedR"
    )
    probe <- function() fastEmbedR:::massive_auto_cuda_free(2:1, 100L)
    expect_equal(probe(), 9 * 2^30)
    expect_identical(queries, 2:1)
    expect_identical(active, 0L)
    fail <- TRUE
    expect_error(probe(), "VRAM query failed")
    expect_identical(queries, rep(2:1, 2))
    expect_identical(active, 0L)
})

test_that("the CUDA ordinal agrees with the live memory query", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    expect_identical(fastEmbedR:::massive_cuda_device_cpp(),
        fastEmbedR:::massive_cuda_memory_cpp()$device)
})

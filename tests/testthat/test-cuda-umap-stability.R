test_that("CUDA UMAP rejects steps outside the float32 range", {
    skip_if_not(embedding_cuda_available_cpp())
    xy <- matrix(c(0, 0.2, 0, 0), ncol = 2L)
    for (mode in 0:1) {
        expect_error(umap_cuda_optimize_coo_cpp(
            0L, 1L, 1, 1, xy, 2L, 0L, 1e100, 0.1, 1, 13L, mode
        ), "nonfinite coordinates")
    }
})

test_that("coordinated UMAP validates float32 initial coordinates", {
    skip_if_not(embedding_cuda_available_cpp())
    skip_if_not(massive_nccl_available_cpp())
    xy <- matrix(c(0, 1e100, 0, 0), ncol = 2L)
    expect_error(umap_cuda_optimize_csr_multigpu_cpp(
        c(0L, 1L, 2L), c(1L, 0L), c(1, 1), xy, 2L, 0L, 1, 0.1,
        1, 42L, 0L
    ), "initialization is non-finite")
})

test_that("streamed UMAP rejects controls outside float32 range", {
    skip_if_not(embedding_cuda_available_cpp())
    for (r in c(1e-100, 1e100)) {
        expect_error(massive_umap_optimize_cuda_cpp(
            "", "", "", 3, "", "f32", tempfile(), 2L, 0L, 1, 0.1, r,
            42L, 8L, 8L, 512 * 1024^2
        ), "Invalid massive CUDA UMAP controls")
    }
})

test_that("CUDA UMAP never replaces an invalid coordinate with zero", {
    skip_if_not(embedding_cuda_available_cpp())
    for (dims in 2:3) {
        xy <- matrix(0, 3L, dims)
        xy[1L, 1L] <- NaN
        for (mode in if (dims == 2L) 0:1 else 1L) {
            expect_error(umap_cuda_optimize_coo_cpp(
                0:2, c(1L, 2L, 0L), rep(1, 3L), rep(1, 3L), xy,
                3L, 2L, 0.1, 0.1, 1, 7L, mode
            ), "nonfinite coordinates")
        }
    }
})

test_that("CUDA handles long CSR rows without losing attraction pairs", {
    skip_if_not(embedding_cuda_available_cpp())
    old <- options(fastEmbedR.cuda_umap_csr_device_cache = TRUE)
    on.exit(options(old), add = TRUE)
    root <- tempfile("umap-hubs-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE), add = TRUE)
    files <- file.path(root, c("row", "id", "weight", "xy"))
    fit <- function(d, dims, batch, step) {
        n <- d + 4L
        init <- matrix(0, n, dims)
        init[2, dims] <- 0.1
        init[n - 1L, dims] <- -0.25
        ends <- c(0L, 0L, rep(d + 2L, n - 1L))
        writeBin(as.integer(rbind(ends, 0L)), files[1L], size = 4L)
        writeBin(3:n, files[2L], size = 4L)
        writeBin(c(rep(1, d), 0.5, 0.25), files[3L], size = 4L)
        writeBin(as.numeric(t(init)), files[4L], size = 4L)
        out <- tempfile(tmpdir = root)
        run <- massive_umap_optimize_cuda_cpp(
            files[1], files[2], files[3], n, files[4], "f32", out,
            3L, 0L, step, 0.1, 1, 42L, min(64L, batch), batch,
            512 * 1024^2, dimensions = dims, cache_graph = TRUE,
            device_memory_limit = 512 * 1024^2)
        expect_identical(run$graph_feeder, "cached_csr_device")
        expect_equal(run$edge_visits, 3 * (d + 1))
        vals <- readBin(out, numeric(), n * dims, size = 4L)
        stopifnot(length(vals) == n * dims, all(is.finite(vals)))
        y <- matrix(vals, n, dims, byrow = TRUE)
        expect_true(all(y[seq_len(d) + 2L, dims] != 0))
        expect_true(all(y[c(1L, n), ] == 0))
        expect_true(y[n - 1L, dims] != init[n - 1L, dims])
        expect_true(all(y[, -dims] == 0))
        expect_lt(abs(sum(y) - sum(init)), 1e-3)
        expect_lt(max(abs(y)), 16)
    }
    for (dims in 2:3) {
        fit(255L, dims, 8192L, 0.001)
        fit(256L, dims, 8192L, 1)
        fit(257L, dims, 8192L, 1)
        fit(4097L, dims, 1024L, 0.0001)
        fit(4097L, dims, 1024L, 1)
    }
})

test_that("CUDA limits simultaneous updates to a common CSR target", {
    skip_if_not(embedding_cuda_available_cpp())
    old <- options(fastEmbedR.cuda_umap_csr_device_cache = TRUE)
    on.exit(options(old), add = TRUE)
    root <- tempfile("umap-incoming-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE), add = TRUE)
    files <- file.path(root, c("row", "id", "weight", "xy"))
    n <- 1025L
    ends <- c(0L, 0:(n - 1L))
    writeBin(as.integer(rbind(ends, 0L)), files[1], size = 4L)
    writeBin(rep(1L, n - 1L), files[2], size = 4L)
    writeBin(rep(1, n - 1L), files[3], size = 4L)
    for (dims in 2:3) {
        init <- matrix(0, n, dims)
        init[1, dims] <- 0.1
        writeBin(as.numeric(t(init)), files[4], size = 4L)
        for (batch in c(255L, 8192L)) {
            out <- tempfile(tmpdir = root)
            run <- massive_umap_optimize_cuda_cpp(
                files[1], files[2], files[3], n, files[4], "f32", out,
                2L, 0L, 1, 0.1, 1, 42L, batch, 8192L, 512 * 1024^2,
                dimensions = dims, cache_graph = TRUE,
                device_memory_limit = 512 * 1024^2)
            vals <- readBin(out, numeric(), n * dims, size = 4L)
            expect_identical(run$graph_feeder, "cached_csr_device")
            expect_gt(run$stream_resources$incoming_cuts, 0)
            expect_equal(run$edge_visits, 2 * (n - 1))
            expect_length(vals, n * dims)
            expect_true(all(is.finite(vals)))
            expect_lt(abs(sum(vals) - sum(init)), 1e-3)
            expect_lt(max(abs(vals)), 16)
        }
    }
})

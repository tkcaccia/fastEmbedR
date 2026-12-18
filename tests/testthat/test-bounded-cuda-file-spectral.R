check_resident_spectral <- function(offsets, ids, weights, dims, cap,
                                    reference) {
    resident <- fastEmbedR:::resident_cuda_spectral_cpp
    bytes <- readBin(reference, "raw", (length(offsets) - 1L) * dims * 4L)
    check <- function(out, backend) {
        expect_identical(out$backend_used, backend)
        expect_identical(out$basis_residency, "cuda")
        expect_equal(out$iterations, 3L)
        expect_identical(dim(out$layout), c(length(offsets) - 1L, dims))
        buf <- writeBin(as.numeric(t(out$layout)), raw(), size = 4L,
            endian = "little")
        expect_identical(buf, bytes)
    }
    full <- resident(offsets, ids, weights, dims, 3L, 42L, 31L,
        64 * 1024^2, Inf)
    check(full, "native_cuda_cached_spectral")
    expect_equal(full$cuda_cached_edges, length(ids))
    if (requireNamespace("float", quietly = TRUE)) weights <- float::fl(weights)
    tail <- resident(as.double(offsets), ids, weights, dims,
        3L, 42L, 31L, 64 * 1024^2, cap)
    check(tail, "native_cuda_partially_cached_spectral")
    expect_gt(tail$cuda_cached_edges, 0)
    expect_gt(tail$cuda_streamed_edges_per_multiply, 0)
    expect_equal(tail$cuda_cached_edges +
        tail$cuda_streamed_edges_per_multiply, length(ids))
    expect_lte(tail$cuda_workspace_estimate_bytes, cap)
}

test_that("CUDA spectral initialization streams a bounded CSR tail", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    work <- tempfile("cuda-spectral-tail-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    n <- 512L
    active <- which(seq_len(n) %% 11L != 0L)
    neighbors <- lapply(seq_len(n), function(row) {
        if (!row %in% active) return(integer())
        ids <- (row - 1L + c(-8:-1, 1:8)) %% n + 1L
        sort(intersect(ids, active))
    })
    values <- unlist(lapply(seq_len(n), function(row) {
        gap <- abs(neighbors[[row]] - row)
        1 / (1 + pmin(gap, n - gap))
    }))
    files <- file.path(work, c("offsets.u64", "indices.u32", "weights.f32"))
    offsets <- c(0L, cumsum(lengths(neighbors)))
    bytes <- as.raw(as.vector(rbind(
        matrix(as.integer(writeBin(offsets, raw(), endian = "little")),
            nrow = 4L), matrix(0L, nrow = 4L, ncol = length(offsets)))))
    writeBin(bytes, files[[1L]])
    writeBin(as.integer(unlist(neighbors)), files[[2L]], endian = "little")
    writeBin(values, files[[3L]], size = 4L, endian = "little")
    init <- fastEmbedR:::massive_spectral_init_stream_cpp
    rejected <- file.path(work, "budget-too-small.f32")
    expect_error(init(files[[1L]], files[[2L]], files[[3L]], n, rejected,
        2L, 3L, 42L, 31L, 64 * 1024^2, use_cuda = TRUE,
        device_memory_limit = 1024, stream_cuda = TRUE),
        "CUDA spectral budget cannot hold")
    expect_false(file.exists(rejected))
    for (dimensions in c(2L, 3L)) {
        block <- max(dimensions + 6L, 8L)
        fixed <- (8 * block + 16) * n + 4 * 1024^2 + 4096
        # At this cap the runtime reserve uses half the budget.
        limit <- 2 * (fixed + 8 * floor(length(values) / 2))
        layout <- file.path(work, paste0(dimensions,
            c("-cached", "-tail", "-available")))
        fit <- function(path, streamed, device_limit = limit) {
            init(files[[1L]], files[[2L]], files[[3L]], n, path,
                dimensions, 3L, 42L, 31L, 64 * 1024^2,
                use_cuda = TRUE, device_memory_limit = device_limit,
                stream_cuda = streamed)
        }
        full <- fit(layout[[1L]], FALSE, Inf)
        check_resident_spectral(offsets, as.integer(unlist(neighbors)) - 1L,
            values, dimensions, limit, layout[[1L]])
        tail <- fit(layout[[2L]], TRUE)
        available <- fit(layout[[3L]], TRUE, Inf)
        expect_identical(available$backend_used, full$backend_used)
        expect_identical(readBin(layout[[1L]], "raw", n * dimensions * 4L),
            readBin(layout[[3L]], "raw", n * dimensions * 4L))
        expect_identical(full$backend_used, "native_cuda_cached_spectral")
        expect_identical(tail$backend_used,
            "native_cuda_partially_cached_spectral")
        expect_gt(tail$cuda_cached_edges, 0)
        expect_gt(tail$cuda_streamed_edges_per_multiply, 0)
        expect_equal(tail$cuda_cached_edges +
            tail$cuda_streamed_edges_per_multiply, length(values))
        expect_lte(tail$cuda_workspace_estimate_bytes, limit)
        expect_identical(readBin(layout[[1L]], "raw", n * dimensions * 4L),
            readBin(layout[[2L]], "raw", n * dimensions * 4L))
    }
})

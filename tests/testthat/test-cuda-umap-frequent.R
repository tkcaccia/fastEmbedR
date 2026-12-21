# Each 16-point component has a perfect matching with unit weights.
# The other 14 neighbors have period two. Only the matching fits on
# device together with the offsets and the transfer buffers.
scheduled_pair_files <- function(paths) {
    pairs <- utils::combn(0:15, 2L)
    cell <- rep(seq(0L, 65535L, 16L), each = ncol(pairs))
    a <- cell + pairs[1L, ]
    b <- cell + pairs[2L, ]
    weight <- ifelse(a %% 2 == 0 & b == a + 1L, 1, 0.5)
    encode <- function(x, size) {
        writeBin(x, raw(), size = size, endian = "little")
    }
    ids <- encode(as.integer(rbind(a, b)), 2L)
    values <- encode(weight, 4L)
    block <- as.vector(rbind(matrix(ids, 4L), matrix(values, 4L)))
    handle <- file(paths[2L], open = "wb")
    on.exit(close(handle))
    for (i in seq_len(10L)) writeBin(block, handle)
    cells <- rep(seq_len(10L), 10:1)
    ends <- c(0, cumsum(!duplicated(cells)) * length(a))
    u64 <- function(x) encode(as.integer(rbind(x, 0L)), 4L)
    writeBin(u64(ends), paths[3L])
    n <- 10L * 65536L
    writeBin(u64(15L * (0:n)), paths[1L])
    init <- (seq_len(n * 2L) %% 71L) / 71
    writeBin(encode(init, 4L), paths[4L])
    n
}

test_that("CUDA processes both pair directions on their original dates", {
    skip_if_not(embedding_cuda_available_cpp())
    old <- options(fastEmbedR.cuda_umap_csr_device_cache = TRUE,
        fastEmbedR.cuda_umap_csr_tile_counts = TRUE)
    on.exit(options(old), add = TRUE)
    root <- tempfile("scheduled-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE), add = TRUE)
    f <- file.path(root, c("rows", "pairs", "cells", "xy", "output"))
    n <- scheduled_pair_files(f)
    z <- massive_umap_optimize_cuda_cpp(
        f[1L], f[2L], f[3L], n, f[4L], "f32", f[5L], 4L, 1L, 0.1,
        0.1, 1, 42L, 8192L, 15L * 65536L, 768 * 1024^2,
        cache_graph = TRUE, device_memory_limit = 325 * 1024^2,
        reciprocal = TRUE, cpu_workers = 2L)
    r <- z$stream_resources
    expect_equal(z$edge_visits, 60 * n)
    expect_equal(r$device_frequent_edges, n)
    expect_equal(r$scheduled_cold_edges, 14 * n)
    expect_equal(r$scheduled_tiles_processed, 3 * 10)
    expect_equal(r$scheduled_tile_uploads, 10)
    expect_equal(r$pair_upload_bytes, 8 * 7 * n + 4 * 10 * 10)
    expect_equal(r$scheduled_cold_records, 7 * n)
    expect_equal(r$graph_upload_payload_bytes, 8 * 9 * n + 4 * 10 * 10)
    expect_equal(file.size(f[5L]), 8 * n)
    expect_true(all(is.finite(readBin(f[5L], numeric(), 2L * n, 4L))))
})

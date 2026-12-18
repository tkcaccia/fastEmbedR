test_that("resident CUDA stores endpoint IDs and exact periods", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    # Disjoint edges make the in-place optimizer deterministic.  Empty
    # rows and a partial warp exercise the signed-offset boundary checks.
    n <- 70L
    offsets <- as.integer(ceiling((0:n) / 2))
    ids <- seq(1L, n - 1L, 2L)
    weights <- rep(c(1, 0.5, 0.25), length.out = length(ids))
    initial <- matrix(sin(seq_len(3L * n)), n, 3L)
    for (dims in 2:3) {
        run <- function(w, periods, off = offsets) {
            fastEmbedR:::umap_cuda_optimize_csr_cpp(
                off, ids, w, periods, initial[, seq_len(dims)],
                9L, 0L, 1, 0.1, 1, 53L, as.integer(dims == 3L))
        }
        fit <- run(weights, 1 / weights)
        expect_equal(attr(fit, "cuda_schedule_bytes"), 12 * length(ids))
        expect_true(all(is.finite(fit)))
        expect_identical(fit, run(weights * 0.5, 1 / weights))
        expect_false(identical(fit, run(weights, 2 / weights)))
        expect_error(run(weights, 1 / weights, offsets + 1L),
            "complete signed 32-bit offsets")
        expect_error(run(weights[-1L], 1 / weights), "same length")
        if (requireNamespace("float", quietly = TRUE)) {
            expect_identical(fit,
                run(float::fl(weights), float::fl(1 / weights)))
        }
    }
})

test_that("coordinated CUDA replays the same schedule in 2D and 3D", {
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    skip_if(fastEmbedR:::massive_cuda_device_count_cpp() < 1L)
    n <- 257L
    offsets <- as.integer(0:n * 2L)
    ids <- as.integer(rbind(seq_len(n) %% n, (seq_len(n) - 2L) %% n))
    weights <- rep(c(1, 0.25), n)
    for (dims in 2:3) {
        init <- matrix(sin(seq_len(n * dims)), n, dims)
        run <- function(limit) {
            fastEmbedR:::umap_cuda_optimize_csr_multigpu_cpp(
                offsets, ids, weights, init, 17L, 5L, 1, 0.1, 1, 53L, 0L,
                device_limit = limit)
        }
        cached <- run(0)
        staged <- run(3 * 4 * n * dims + 24 * length(ids))
        expect_identical(cached$graph_cache_mode, "resident_device_shards")
        expect_equal(cached$graph_cache_bytes, 12 * length(ids))
        expect_identical(staged$graph_cache_mode, "staged_batches")
        expect_identical(staged$Y, cached$Y)
    }
})

test_that("replica receipts must account for one search per row", {
    receipt <- list(distribution = "replicated", devices = 0:1,
        merge = "none", index_build_count = 1L,
        search_timing = list(device_query_rows = c(256L, 255L)))
    validate <- function(entry, mode = "auto") {
        fastEmbedR:::valid_cagra_distribution(entry, mode, TRUE, 511L)
    }
    expect_false(validate(list(distribution = "unknown")))
    expect_false(validate(list()))
    expect_true(validate(receipt))
    expect_true(validate(receipt, "replicated"))
    expect_false(validate(receipt, "sharded"))
    for (counts in list(c(511, 511), c(0, 511), 511, c(255, NA))) {
        bad <- receipt
        bad$search_timing$device_query_rows <- counts
        expect_false(validate(bad))
    }
    receipt$index_build_count <- 2L
    expect_false(validate(receipt))
})

test_that("coordinated UMAP records timing phases in device order", {
    x <- list(device_phase_seconds = matrix(seq_len(8L), 4L))
    times <- fastEmbedR:::umap_device_phases(x, c(3L, 0L))
    expect_identical(colnames(times), c("3", "0"))
    expect_identical(rownames(times), c("edges_and_staging",
        "reduce_scatter", "owner_update", "all_gather"))
    x$owner_update <- list(mode = "reciprocal_fixed_point")
    own <- fastEmbedR:::umap_device_phases(x, c(3L, 0L))
    expect_identical(rownames(own), c("owner_edges_and_update",
        "reduce_scatter", "owner_update", "all_gather"))
    expect_equal(times["owner_update", "0"], 7)
})

test_that("CUDA owner updates agree on uneven graph partitions", {
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    skip_if(fastEmbedR:::massive_cuda_device_count_cpp() < 1L)
    n <- 513L
    ids <- as.integer(rbind(seq_len(n) %% n, (seq_len(n) + 257L) %% n))
    offsets <- 2L * 0:n
    weights <- rep(c(1, 0.375), n)
    for (d in 2:3) {
        init <- matrix(sin(seq_len(n * d)), n, d)
        run <- function(devices, cap = Inf) {
            fastEmbedR:::umap_cuda_optimize_csr_multigpu_cpp(
                offsets, ids, weights, init, 13L, 5L, 1, 0.1, 1, 7L,
                devices, device_limit = cap)
        }
        one <- run(0L)
        expect_equal(dim(one$device_phase_seconds), c(4L, 1L))
        expect_equal(one$device_phase_seconds[c(2L, 4L), 1L], c(0, 0))
        expect_gt(one$device_phase_seconds[1L, 1L], 0)
        expect_gt(one$device_phase_seconds[3L, 1L], 0)
        if (fastEmbedR:::massive_cuda_device_count_cpp() < 2L) next
        for (cap in c(Inf, 12 * (n + 1L) * d + 24 * length(ids))) {
            multi <- run(c(1L, 0L), cap)
            expect_identical(multi$Y, one$Y)
            expect_true(all(multi$per_device_edge_visits > 0))
            expect_equal(sum(multi$per_device_edge_visits),
                sum(one$per_device_edge_visits))
            expect_equal(dim(multi$device_phase_seconds), c(4L, 2L))
            expect_true(all(multi$device_phase_seconds > 0))
        }
    }
})

test_that("multi-GPU fuzzy membership covers all tile tails once", {
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    skip_if(fastEmbedR:::massive_cuda_device_count_cpp() < 2L)
    # Each of two owners has a partial second tile and cross-owner edges.
    n <- 524291L
    k <- 4L
    ids <- outer(seq_len(n), c(1L, 2L, 262146L, 262147L),
        function(i, j) (i + j - 1L) %% n + 1L)
    d <- float::fl(outer(seq_len(n) %% 31L, seq_len(k),
        function(i, j) j + i * j * 0.001))
    old <- options(fastEmbedR.cuda_wide_csr_build = TRUE)
    on.exit(options(old))
    run <- function(devices) {
        fastEmbedR:::fast_knn_umap_core(ids, d, backend = "cuda",
            devices = devices, n_threads = 1L, n_epochs = 5L, seed = 44L)
    }
    one <- run(0L)
    two <- run(0:1)
    first <- attr(one, "fastEmbedR_config")
    both <- attr(two, "fastEmbedR_config")
    expect_equal(both$graph_nnz, first$graph_nnz)
    expect_identical(both$graph_build$routing, "cuda_exchange")
    expect_true(all(both$graph_build$cross_owner_records_via_cuda > 0))
    expect_equal(both$graph_build$membership_rows_solved, n)
    expect_identical(both$graph_cache$graph_cache_mode, "retained_device_csr")
    expect_equal(sum(both$per_device_edge_visits),
        sum(first$per_device_edge_visits))
    expect_equal(float::dbl(one), float::dbl(two), tolerance = 1e-5,
        ignore_attr = TRUE)
})

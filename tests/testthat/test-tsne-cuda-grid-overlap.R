test_that("CUDA shards share one global t-SNE repulsion field", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    skip_if_not(fastEmbedR:::massive_cuda_device_count_cpp() >= 2L)
    set.seed(420)
    n <- 513L
    k <- 30L
    knn <- test_exact_knn(matrix(rnorm(n * 5L), n), k = k,
        exclude_self = TRUE)
    initial <- scale(matrix(rnorm(n * 2L), n), scale = FALSE) / 4
    fit <- function(devices, p, d = knn$distances) {
        tsne_knn(knn$indices, d, Y_init = initial, n_neighbors = k,
            perplexity = p, backend = "cuda", devices = devices,
            early_exaggeration_iter = 0L, n_iter = 2L, learning_rate = 40,
            final_momentum = 0, auto_config = FALSE, seed = 420L)
    }
    values <- function(x) {
        if (inherits(x, "float32")) float::dbl(x) else as.matrix(x)
    }
    for (p in c(10, k)) {
        one <- fit(0L, p)
        two <- fit(c(0L, 1L), p)
        cfg <- attr(two, "fastEmbedR_config")
        expect_identical(cfg$optimizer, "cuda_resident_coordinated_nccl")
        expect_equal(cfg$per_device_attraction_edges, c(257, 256) * k)
        expect_identical(cfg$fft_ownership, "coordinator_global_fft")
        expect_equal(cfg$per_device_repulsion_rows, c(n, 0))
        expect_null(cfg$per_device_incoming_edges)
        expect_null(cfg$repulsion_distribution)
        expect_null(cfg$cuda_stage_seconds$owner_interpolation)
        timings <- cfg$cuda_stage_seconds$per_device_attraction
        expect_length(timings, 2L)
        expect_true(all(is.finite(timings) & timings > 0))
        expect_gt(cfg$fft_elapsed_sec, 0)
        expect_lt(tsne_relative_l2(values(two) - initial,
            values(one) - initial), 1e-3)
        if (p == k) {
            expect_identical(cfg$probabilities, "implicit_uniform_cuda_shards")
            expect_identical(cfg$graph_cache$graph_cache_mode,
                "resident_uniform_ids")
            expect_equal(cfg$graph_cache$graph_cache_bytes, 4 * n * k)
            # The uniform conditional weights are independent of distance.
            flat <- fit(c(0L, 1L), k, matrix(1, n, k))
            expect_lt(tsne_relative_l2(values(flat) - initial,
                values(two) - initial), 1e-3)
            single <- fit(c(0L, 1L), k, float::fl(knn$distances))
            expect_lt(tsne_relative_l2(values(single) - initial,
                values(two) - initial), 1e-3)
        } else {
            expect_identical(cfg$graph_cache$graph_cache_mode,
                "resident_knn_shards")
        }
    }
})

test_that("reversed CUDA device order retains one global normalization", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    skip_if_not(fastEmbedR:::massive_cuda_device_count_cpp() >= 2L)
    old <- Sys.getenv("FASTEMBEDR_TSNE_FFT_GRID", unset = NA_character_)
    on.exit(if (is.na(old)) Sys.unsetenv("FASTEMBEDR_TSNE_FFT_GRID") else
        Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = old), add = TRUE)
    Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = "32")
    set.seed(4921)
    n <- 8193L
    k <- 30L
    ids <- outer(seq_len(n) - 1L, seq_len(k), function(i, j) {
        (i + j) %% n + 1L
    })
    dist <- matrix(rep(seq_len(k), each = n), n) * 0.01
    # Distinct centres make missing inter-shard forces visible.
    initial <- matrix(rnorm(2L * n), n) * 0.1
    initial[, 1L] <- initial[, 1L] + rep(c(-1, 1), c(4097, 4096))
    run <- function(gpus, p) {
        tsne_knn(ids, dist, Y_init = initial, n_neighbors = k,
            perplexity = p, backend = "cuda", devices = gpus,
            early_exaggeration_iter = 0L, n_iter = 3L, learning_rate = 100,
            final_momentum = 0.8, auto_config = FALSE, seed = 4921L)
    }
    move <- function(x) {
        if (inherits(x, "float32")) x <- float::dbl(x)
        as.matrix(x) - initial
    }
    for (p in c(10, k)) {
        one <- run(0L, p)
        two <- run(c(1L, 0L), p)
        cfg <- attr(two, "fastEmbedR_config")
        expect_identical(cfg$fft_ownership, "coordinator_global_fft")
        expect_equal(cfg$per_device_repulsion_rows, c(n, 0))
        expect_null(cfg$per_device_incoming_edges)
        expect_null(cfg$repulsion_distribution)
        expect_null(cfg$cuda_stage_seconds$owner_interpolation)
        expect_equal(cfg$fft_grid_size, 32)
        expect_lt(tsne_relative_l2(move(two), move(one)), 0.002)
    }
})

test_that("CUDA t-SNE rejects a self-only row before optimizing", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    n <- 257L
    k <- 4L
    # The last row belongs to the second shard. Only this row has self
    # entries, so the public all-rows self-removal rule leaves it intact.
    ids <- outer(seq_len(n) - 1L, seq_len(k), function(i, j) (i + j) %% n)
    initial <- matrix(sin(seq_len(2L * n)), n, 2L)
    d <- matrix(rep(seq_len(k), each = n), n) * 0.1
    routes <- list(0L)
    if (fastEmbedR:::massive_nccl_available_cpp() &&
        fastEmbedR:::massive_cuda_device_count_cpp() >= 2L) {
        routes <- c(routes, list(c(0L, 1L)))
    }
    run <- function(x, distance, p, devices) {
        tsne_knn(x, distance, Y_init = initial, n_neighbors = k,
            perplexity = p, backend = "cuda", devices = devices,
            early_exaggeration_iter = 0L, n_iter = 1L, learning_rate = 40,
            auto_config = FALSE, seed = 420L)
    }
    for (devices in routes) {
        for (base in 0:1) {
            x <- ids + base
            x[n, 1L] <- n - 1L + base
            distance <- d
            distance[n, 1L] <- 0
            # A single self entry still leaves three usable neighbors.
            ok <- run(x, distance, k, devices)
            expect_true(all(is.finite(as.matrix(ok))))
            x[n, ] <- n - 1L + base
            distance[n, ] <- 0
            for (p in c(2, k)) {
                expect_error(run(x, distance, p, devices),
                    "CUDA t-SNE requires a valid non-self neighbor")
            }
        }
    }
})

test_that("one CUDA card uses IDs only on self-free uniform graphs", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    skip_if_not_installed("float")
    n <- 257L
    k <- 30L
    ids <- outer(seq_len(n) - 1L, seq_len(k), function(i, j) {
        (i + j) %% n + 1L
    })
    d <- matrix(rep(seq_len(k), each = n), n)
    initial <- matrix(sin(seq_len(2L * n)), n) * 0.01
    run <- function(index, distance, p) {
        x <- tsne_knn(index, distance, n_neighbors = k, perplexity = p,
            Y_init = initial, backend = "cuda", devices = 0L,
            early_exaggeration_iter = 0L, n_iter = 2L, auto_config = FALSE)
        expect_true(all(is.finite(as.matrix(x))))
        cfg <- attr(x, "fastEmbedR_config")
        expect_identical(cfg$attraction_storage, "direct")
        cfg$probabilities
    }
    for (convert in list(identity, float::fl)) {
        expect_identical(run(ids, convert(d), k), "implicit_uniform_cuda")
        expect_match(run(ids, convert(d), 10), "^symmetric_sparse_knn_cuda")
        mixed <- ids
        mixed[n, 1L] <- n
        expect_match(run(mixed, convert(d), k), "^symmetric_sparse_knn_cuda")
    }
})

test_that("single CUDA 3D catches an invalid final row", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    n <- 257L
    ids <- outer(seq_len(n) - 1L, 1:4, function(i, j) (i + j) %% n + 1L)
    ids[n, ] <- n
    d <- matrix(1, n, 4L)
    initial <- matrix(sin(seq_len(3L * n)), n)
    expect_error(tsne_knn(ids, d, n_neighbors = 4L, perplexity = 2,
        n_components = 3L, Y_init = initial, backend = "cuda", devices = 0L,
        early_exaggeration_iter = 0L, n_iter = 2L, auto_config = FALSE),
        "CUDA t-SNE requires a valid non-self neighbor")
})

test_that("owner interpolation reports both CUDA shards only when used", {
    n <- 10000001
    rows <- c(ceiling(n / 2), floor(n / 2))
    native <- list(gpu_devices = 1:0, per_device_repulsion_rows = rows,
        fft_ownership = "coordinator_global_fft")
    direct <- opentsne_result_cuda_coordination(native)
    expect_null(direct$repulsion_distribution)
    native$repulsion_distribution <- "owner_interpolation"
    native$per_device_incoming_edges <- c(150000020, 150000010)
    native$grid_broadcast_bytes_per_iteration <- 12582944
    native$schedule_bytes_per_device <- 24 * ceiling(n / 2)
    native$cuda_stage_seconds <- list(grid_pack = 0.01,
        grid_broadcast = 0.11, owner_interpolation = 1:2 / 10,
        layout_allgather = 1:2 / 20, grid_join_wait = 1:2 / 30)
    cfg <- opentsne_result_cuda_coordination(native)
    expect_identical(cfg[names(native)], native)
    expect_equal(sum(cfg$per_device_repulsion_rows), n)
    expect_equal(sum(cfg$per_device_incoming_edges), 30 * n)
})

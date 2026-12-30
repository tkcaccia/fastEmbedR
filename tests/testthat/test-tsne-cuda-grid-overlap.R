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
        expect_identical(cfg$attraction_order, "original")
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

test_that("one CUDA card groups uniform rows for a large fit", {
    skip_if_not(identical(Sys.getenv("FASTEMBEDR_TEST_LARGE_CUDA"), "true"))
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    skip_if_not_installed("float")
    skip_if_not(isTRUE(massive_available_ram_bytes() >= 12 * 1024^3))
    skip_if_not(massive_cuda_memory_cpp()$free_bytes >= 8 * 1024^3)
    # 16 bytes per row puts this above 128 MiB of coordinate cache.
    n <- 8388609L
    i <- seq_len(n) - 1L
    ids <- matrix(0L, n, 30L)
    for (j in 1:30) ids[, j] <- (i + j * 131071L) %% n + 1L
    d <- float::fl(matrix(1L, n, 30L))
    y <- cbind(sin(i / 83), cos(i / 127))
    fit <- tsne_knn(ids, d, n_neighbors = 30L, perplexity = 30,
        Y_init = y, backend = "cuda", devices = 0L, seed = 42L,
        early_exaggeration_iter = 0L, n_iter = 64L,
        learning_rate = n / 1000, auto_config = FALSE)
    cfg <- attr(fit, "fastEmbedR_config")
    expect_identical(cfg$attraction_storage, "row_gather")
    expect_identical(cfg$attraction_order, "two_hop_nested15")
    expect_equal(cfg$max_iter_actual, 64L)
    expect_true(all(is.finite(as.matrix(fit))))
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
    native$order_setup <- list(method = "owner_two_hop_vote",
        vote_rounds = 15L, allgathers = 17L, extra_vote_workspace_bytes = 0,
        allgather_input_bytes_per_device = 68 * ceiling(n / 2),
        vote_input_bytes_per_device = 60 * ceiling(n / 2))
    direct <- opentsne_result_cuda_coordination(native)
    expect_null(direct$repulsion_distribution)
    expect_null(direct$order_setup)
    native$repulsion_distribution <- "owner_interpolation"
    native$per_device_incoming_edges <- c(150000020, 150000010)
    native$owner_row_sort_workspace <- c(640002304, 640002344)
    native$helper_row_sort_workspace <- c(0, 0)
    native$grid_broadcast_bytes_per_iteration <- 12582944
    native$schedule_bytes_per_device <- 24 * ceiling(n / 2)
    native$cuda_stage_seconds <- list(grid_pack = 0.01,
        grid_broadcast = 0.11, owner_interpolation_update = 1:2 / 10,
        layout_allgather = 1:2 / 20, grid_join_wait = 1:2 / 30)
    cfg <- opentsne_result_cuda_coordination(native)
    expect_identical(cfg[names(native)], native)
    expect_equal(sum(cfg$per_device_repulsion_rows), n)
    expect_equal(sum(cfg$per_device_incoming_edges), 30 * n)
})

test_that("delegating complete root rows reports the extra storage", {
    n <- 5e7
    block <- n / 8
    moved <- block %/% 3
    helpers <- diff(floor((0:7) * moved / 7))
    native <- list(gpu_devices = 0:7,
        repulsion_distribution = "owner_interpolation",
        per_device_repulsion_rows = rep(block, 8))
    expect_null(opentsne_result_cuda_coordination(native)$
        fft_owner_attraction_rows)
    native$fft_owner_attraction_rows <- c(block - moved, helpers)
    native$attraction_helper_bytes <- c(4 * block, 260 * helpers + 8)
    native$gradient_return_bytes_per_iteration <- moved * 8
    native$gradient_return_stream <- "peer_grid"
    cfg <- opentsne_result_cuda_coordination(native)
    expect_identical(cfg[names(native)], native)
    expect_equal(sum(cfg$fft_owner_attraction_rows), block)
    expect_equal(cfg$gradient_return_bytes_per_iteration, moved * 8)
})

test_that("resident t-SNE exposes reused graph sorting workspace", {
    x <- list(gpu_devices = 0:3, repulsion_distribution = "owner_interpolation",
        layout_exchange = "owner_permuted_xy",
        layout_canonical_rows = "fft_owner_full_peers_local",
        layout_transport = list(delta_steps = 1, raw_steps = 1,
            sent_bytes_per_device = 768, dense_bytes_per_device = 1024),
        owner_row_sort_workspace = c(0, 100, 105, 115),
        helper_row_sort_workspace = c(50, 10, 0, 11))
    z <- opentsne_result_cuda_coordination(x)
    expect_identical(z$layout_exchange, x$layout_exchange)
    expect_identical(z$layout_canonical_rows, x$layout_canonical_rows)
    expect_identical(z$layout_transport, x$layout_transport)
    expect_identical(z$owner_row_sort_workspace, x$owner_row_sort_workspace)
    expect_identical(z$helper_row_sort_workspace, x$helper_row_sort_workspace)
    x$repulsion_distribution <- "other"
    expect_null(opentsne_result_cuda_coordination(x)$owner_row_sort_workspace)
})

test_that("distributed deposition reports rows and input size per owner", {
    x <- list(gpu_devices = 0:3, repulsion_distribution = "owner_interpolation",
        per_device_deposition_rows = c(2049, 2049, 2049, 2046),
        grid_reduce_input_bytes_per_device = 3 * 32^2 * 8,
        grid_lookahead_steps = 63L, mapped_normalization_steps = 63L,
        grid_async_reduction_steps = 63L,
        layout_exchange = "owner_permuted_xy",
        layout_canonical_rows = "owners_local_fft_on_demand",
        cuda_stage_seconds = list(distributed_deposition = 0.1,
            lookahead_bounds = rep(0.3, 4), lookahead_bins = rep(0.2, 4)))
    cfg <- opentsne_result_cuda_coordination(x)
    expect_identical(cfg[names(x)], x)
    x$repulsion_distribution <- NULL
    expect_null(opentsne_result_cuda_coordination(x)$per_device_deposition_rows)
    expect_null(opentsne_result_cuda_coordination(x)$mapped_normalization_steps)
})

test_that("four CUDA owners deposit one complete uneven layout", {
    skip_if_not(identical(Sys.getenv("FASTEMBEDR_TEST_LARGE_CUDA"), "true"))
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    skip_if_not(fastEmbedR:::massive_cuda_device_count_cpp() >= 4L)
    skip_if_not_installed("float")
    skip_if_not(isTRUE(massive_available_ram_bytes() >= 16 * 1024^3))
    previous <- massive_cuda_memory_cpp()$device
    on.exit(massive_cuda_select_cpp(previous), add = TRUE)
    for (gpu in 0:3) {
        massive_cuda_select_cpp(gpu)
        skip_if_not(massive_cuda_memory_cpp()$free_bytes >= 8 * 1024^3)
    }
    old <- Sys.getenv("FASTEMBEDR_TSNE_FFT_GRID", unset = NA_character_)
    on.exit(if (is.na(old)) Sys.unsetenv("FASTEMBEDR_TSNE_FFT_GRID") else
        Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = old), add = TRUE)
    Sys.unsetenv("FASTEMBEDR_TSNE_FFT_GRID")
    # The production gather gate requires 16 * padded rows > device L2.
    # Cover up to 256 MiB with a short last owner. Avoid outer() copies.
    n <- 16777217L
    i <- seq_len(n) - 1L
    ids <- matrix(0L, n, 30L)
    for (j in 1:30) ids[, j] <- (i + j * 524287L) %% n + 1L
    # Move one incoming ID to the shorter owner to exercise its spill.
    ids[n, 1L] <- n - 1L
    d <- float::fl(matrix(1L, n, 30L))
    y <- cbind(sin(i / 83), cos(i / 127))
    y[n, ] <- c(-2, 2)
    run <- function(devices) {
        knn_tsne_opentsne_cuda_multigpu_cpp(ids, d, y, 2L, 30, 0L, 64L,
            12, 1, n / 1000, FALSE, 0, 0, 0.01, 5, 1L, devices, TRUE)
    }
    two <- run(1:0)
    four <- run(3:0)
    expect_equal(two$layout_transport$delta_steps, 0)
    expect_equal(two$layout_transport$raw_steps, 64)
    expect_equal(two$layout_transport$sent_bytes_per_device,
        two$layout_transport$dense_bytes_per_device)
    expect_equal(two$per_device_deposition_rows, c(8388609, 8388608))
    rows <- two$per_device_deposition_rows
    incoming <- 30 * rows + c(-1, 1)
    expect_equal(two$per_device_incoming_edges, incoming)
    borrowed <- two$owner_row_sort_workspace
    expect_length(borrowed, 2)
    id_bytes <- 4 * pmax(30 * rows, incoming)
    expect_true(all(borrowed >= id_bytes + (rows + 1) * 8))
    expect_true(all(borrowed <= id_bytes + 16 * max(rows)))
    expect_equal(two$helper_row_sort_workspace, c(0, 0))
    for (out in list(two, four)) {
        expect_identical(out$grid_lookahead_steps, 63L)
        expect_identical(out$grid_async_reduction_steps, 63L)
        expect_identical(out$mapped_normalization_steps, 63L)
        expect_identical(out$layout_canonical_rows,
            "owners_local_fft_on_demand")
        expect_identical(out$layout_exchange, "owner_permuted_xy")
        expect_equal(out$grid_reduce_input_bytes_per_device, 3 * 1024^2 * 8)
        expect_gt(out$cuda_stage_seconds$distributed_deposition, 0)
        for (stage in c("lookahead_bounds", "lookahead_bins",
            "owner_interpolation_update")) {
            times <- out$cuda_stage_seconds[[stage]]
            expect_length(times, length(out$gpu_devices))
            expect_true(all(is.finite(times) & times > 0))
        }
        setup <- out$order_setup
        rows <- ceiling(n / length(out$gpu_devices))
        expect_identical(setup$method, "owner_two_hop_vote")
        expect_equal(setup$vote_rounds, 15)
        expect_equal(setup$allgathers, 17)
        expect_equal(setup$allgather_input_bytes_per_device, 68 * rows)
        expect_equal(setup$vote_input_bytes_per_device, 60 * rows)
        expect_equal(setup$extra_vote_workspace_bytes, 0)
    }
    expect_identical(four$repulsion_distribution, "owner_interpolation")
    expect_equal(four$per_device_deposition_rows, c(rep(4194305, 3), 4194302))
    # The global normalizer and nine FFT fields stay on the first card.
    block <- ceiling(n / 4)
    global <- n * 24 + 2 * 9 * 2048^2 * 8
    extra <- global * 3 + (4 * block - n) * 720
    moved <- min(block - 1, floor(extra / (4 * 720 - 2 * 8)))
    assignment <- c(block - moved, diff(floor((0:3) * moved / 3)))
    expect_equal(four$fft_owner_attraction_rows, assignment)
    expect_equal(four$gradient_return_bytes_per_iteration, 8 * moved)
    expect_identical(four$gradient_return_stream, "peer_grid")
    expect_null(two$gradient_return_stream)
    expect_true(all(is.finite(four$Y)))
    expect_gt(max(abs(four$Y - y)), 0)
    expect_lt(tsne_relative_l2(four$Y - y, two$Y - y), 1e-3)
})

test_that("eight owners shrink attraction slices to the available graph room", {
    skip_if_not(identical(Sys.getenv("FASTEMBEDR_TEST_LARGE_CUDA"), "true"))
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    skip_if_not(fastEmbedR:::massive_nccl_available_cpp())
    skip_if_not(fastEmbedR:::massive_cuda_device_count_cpp() >= 8L)
    skip_if_not_installed("float")
    skip_if_not(isTRUE(massive_available_ram_bytes() >= 16 * 1024^3))
    previous <- massive_cuda_memory_cpp()$device
    on.exit(massive_cuda_select_cpp(previous), add = TRUE)
    for (gpu in 0:7) {
        massive_cuda_select_cpp(gpu)
        skip_if_not(massive_cuda_memory_cpp()$free_bytes >= 8 * 1024^3)
    }
    old <- Sys.getenv("FASTEMBEDR_TSNE_FFT_GRID", unset = NA_character_)
    on.exit(if (is.na(old)) Sys.unsetenv("FASTEMBEDR_TSNE_FFT_GRID") else
        Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = old), add = TRUE)
    Sys.unsetenv("FASTEMBEDR_TSNE_FFT_GRID")
    # This fixture requires the ordered route, with L2 under 160 MB.
    n <- 10000000L
    i <- seq_len(n) - 1L
    ids <- matrix(0L, n, 30L)
    for (j in 1:30) ids[, j] <- (i + j * 524287L) %% n + 1L
    d <- float::fl(matrix(1L, n, 30L))
    y <- cbind(sin(i / 83), cos(i / 127))
    out <- knn_tsne_opentsne_cuda_multigpu_cpp(ids, d, y, 2L, 30, 0L, 64L,
        12, 1, n / 1000, FALSE, 0, 0, 0.01, 5, 1L, 7:0, TRUE)
    block <- n / 8
    room <- block * 30 * 4 - 12 * n
    # Each helper has 30 outgoing and 30 incoming edges for every row.
    rows <- floor((room - 8) / 260)
    expect_identical(out$repulsion_distribution, "owner_interpolation")
    timings <- out$cuda_stage_seconds
    expect_false("owner_interpolation" %in% names(timings))
    combined <- timings[["owner_interpolation_update"]]
    expect_length(combined, 8L)
    expect_true(all(is.finite(combined) & combined > 0))
    expect_equal(out$fft_owner_attraction_rows, c(block - 7 * rows,
        rep(rows, 7)))
    expect_equal(out$attraction_helper_bytes, c(block * 4,
        rep(260 * rows + 8, 7)))
    expect_equal(out$gradient_return_bytes_per_iteration, rows * 7 * 8)
    expect_identical(out$gradient_return_stream, "peer_grid")
    expect_equal(sum(out$per_device_incoming_edges), n * 30)
    expect_true(all(is.finite(out$Y)))
})

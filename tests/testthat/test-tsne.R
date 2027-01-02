test_that("tsne_knn runs native t-SNE from supplied neighbours", {
    set.seed(321)
    x <- matrix(rnorm(50L * 5L), 50L, 5L)
    knn <- test_exact_knn(x, k = 16L, backend = "cpu")

    layout <- tsne_knn(
        knn,
        perplexity = 5,
        early_exaggeration_iter = 3L,
        n_iter = 4L,
        learning_rate = "auto",
        negative_gradient_method = "fft",
        n.cores = 2L,
        seed = 321L
    )

    expect_equal(dim(layout), c(nrow(x), 2L))
    expect_true(all(is.finite(layout)))
    cfg <- attr(layout, "fastEmbedR_config")
    expect_equal(cfg$method, "tsne")
    expect_match(cfg$optimizer, "^opentsne_fitsne_fft_grid_sparse_knn")
    expect_equal(cfg$repulsion, "fft_grid")
    expect_equal(cfg$early_exaggeration_iter, 3L)
    expect_equal(cfg$n_iter, 4L)
    expect_equal(cfg$learning_rate, "auto_opt_sne_n_over_early_exaggeration")
    expect_equal(cfg$learning_rate_early, nrow(x) / cfg$early_exaggeration)
    expect_equal(cfg$learning_rate_normal, nrow(x) / cfg$early_exaggeration)
})

test_that("explicit CPU t-SNE worker count is honored on small inputs", {
    set.seed(19)
    workers <- test_workers(8L)
    x <- matrix(rnorm(300L * 5L), 300L, 5L)
    knn <- test_exact_knn(x, k = 18L, backend = "cpu")
    layout <- tsne_knn(knn, perplexity = 5,
        early_exaggeration_iter = 0L, n_iter = 2L,
        backend = "cpu", n.cores = workers, seed = 19L)
    cfg <- attr(layout, "fastEmbedR_config")
    expect_true(all(is.finite(layout)))
    expect_identical(cfg$n.cores_requested, workers)
    expect_identical(cfg$n.cores_effective, workers)
    fit <- tsne(x, perplexity = 5, early_exaggeration_iter = 0L,
        n_iter = 2L, auto_config = FALSE, backend = "cpu",
        n.cores = workers, seed = 19L, massive = "off")
    expect_true(all(is.finite(fit$layout)))
    expect_identical(fit$parameters$n.cores_effective, workers)
})

test_that("small two-dimensional CPU t-SNE selects FFT automatically", {
    set.seed(321)
    x <- matrix(rnorm(40L * 4L), 40L, 4L)
    knn <- test_exact_knn(x, k = 12L, backend = "cpu")
    layout <- tsne_knn(
        knn, perplexity = 4, early_exaggeration_iter = 1L,
        n_iter = 1L, backend = "cpu", n.cores = 1L, seed = 321L
    )
    config <- attr(layout, "fastEmbedR_config")
    expect_identical(config$repulsion, "fft_grid")
    expect_identical(config$fft_grid_size, 128L)
})

test_that("small FFT layouts stay finite through long optimization", {
    x <- scale(as.matrix(iris[, 1:4]))
    fit <- tsne(x, landmarks = 0.5, perplexity = 10,
        standardize = FALSE, backend = "cpu", n.cores = 2L,
        seed = 4L, early_exaggeration_iter = 0L,
        n_iter = 350L, auto_config = FALSE)
    expect_true(all(is.finite(fit$layout)))
    expect_identical(fit$parameters$backend, "cpu")
})

test_that("CPU FFT grid switches to 256 cells at 40,000 rows", {
    for (n in c(39999L, 40000L)) {
        indices <- vapply(seq_len(5L), function(offset) {
            (seq_len(n) + offset - 1L) %% n + 1L
        }, integer(n))
        distances <- matrix(1, n, 5L)
        set.seed(4)
        initial <- matrix(rnorm(n * 2L, sd = 1e-4), n, 2L)
        fit <- tsne_knn(
            indices, distances, perplexity = 3, Y_init = initial,
            early_exaggeration_iter = 0L, n_iter = 1L,
            backend = "cpu", n.cores = 1L, seed = 4L
        )
        config <- attr(fit, "fastEmbedR_config")
        expect_identical(config$repulsion, "fft_grid")
        expect_identical(
            config$fft_grid_size, if (n == 40000L) 256L else 128L
        )
    }
})

test_that("t-SNE integer controls reject fractional values", {
    set.seed(320)
    x <- matrix(rnorm(30L * 4L), 30L, 4L)
    knn <- test_exact_knn(x, k = 8L, backend = "cpu")

    expect_error(
        tsne_knn(knn, perplexity = 3, n_neighbors = 3.5),
        "positive integer"
    )
    expect_error(
        tsne_knn(
            knn, perplexity = 3,
            early_exaggeration_iter = 1L, n_iter = 2.5
        ),
        "n_iter"
    )
    expect_error(
        transform_tsne(
            matrix(rnorm(20), nrow = 10),
            knn = list(
                indices = matrix(1:6, nrow = 3L),
                distances = matrix(0.1, nrow = 3L, ncol = 2L)
            ),
            k = 1.5, perplexity = 1
        ),
        "positive integer"
    )
})

test_that("t-SNE auto configuration uses compact affinity support", {
    policy <- fastEmbedR:::tsne_auto_parameters_cpp(
        150L,
        30L,
        NA_real_,
        TRUE,
        "cpu",
        "exact"
    )
    expect_equal(policy$perplexity, 30)
    expect_equal(policy$n_neighbors, 30L)
    expect_equal(policy$learning_rate, 150 / policy$early_exaggeration)
    expect_false(policy$auto_kld_stop)
    expect_equal(policy$auto_iter_end, 5000)
    expect_equal(
        policy$rule,
        "opt_sne_learning_rate_fixed_iterations_no_expensive_kld_polling"
    )

    large_fft <- fastEmbedR:::tsne_auto_parameters_cpp(
        70000L,
        90L,
        NA_real_,
        TRUE,
        "cpu",
        "fft"
    )
    expect_equal(large_fft$perplexity, 30)
    expect_equal(large_fft$n_neighbors, 30L)
    expect_false(large_fft$auto_kld_stop)
    defaults <- fastEmbedR:::resolve_opentsne_auto_parameters(
        150L, 30L, NULL, NULL, NULL, "auto", "cpu", "fft", TRUE)
    expect_identical(defaults$early_exaggeration_iter, 250L)
    expect_identical(defaults$n_iter, 500L)
})

test_that("t-SNE fits only with FFT repulsion", {
    set.seed(312)
    x <- matrix(rnorm(42L * 4L), 42L, 4L)
    knn <- test_exact_knn(x, k = 13L, backend = "cpu")

    expect_error(
        tsne_knn(
            knn,
            perplexity = 4,
            negative_gradient_method = "bh",
            early_exaggeration_iter = 2L,
            n_iter = 3L,
            n.cores = 2L,
            seed = 312L
        ),
        "Only FFT"
    )
    expect_error(
        tsne_knn(
            knn,
            perplexity = 4,
            negative_gradient_method = "sampled",
            early_exaggeration_iter = 2L,
            n_iter = 3L,
            n.cores = 2L,
            seed = 312L
        ),
        "Only FFT"
    )

    expect_error(
        tsne_knn(knn, perplexity = 4,
            negative_gradient_method = "exact"),
        "Only FFT"
    )

    fft <- tsne_knn(
        knn,
        perplexity = 4,
        negative_gradient_method = "fft",
        early_exaggeration_iter = 2L,
        n_iter = 3L,
        n.cores = 2L,
        seed = 312L
    )
    expect_equal(attr(fft, "fastEmbedR_config")$repulsion, "fft_grid")
    expect_match(
        attr(fft, "fastEmbedR_config")$optimizer,
        "^opentsne_fitsne_fft_grid_sparse_knn"
    )
    old <- Sys.getenv("FASTEMBEDR_TSNE_REPULSION", unset = NA_character_)
    on.exit(if (is.na(old)) {
        Sys.unsetenv("FASTEMBEDR_TSNE_REPULSION")
    } else {
        Sys.setenv(FASTEMBEDR_TSNE_REPULSION = old)
    }, add = TRUE)
    Sys.setenv(FASTEMBEDR_TSNE_REPULSION = "exact")
    auto <- tsne_knn(
        knn, perplexity = 4, early_exaggeration_iter = 2L,
        n_iter = 3L, n.cores = 2L, seed = 312L
    )
    expect_identical(attr(auto, "fastEmbedR_config")$repulsion,
        "fft_grid")
    zero_theta <- tsne_knn(
        knn, perplexity = 4, theta = 0,
        early_exaggeration_iter = 2L, n_iter = 3L,
        n.cores = 2L, seed = 312L
    )
    expect_identical(attr(zero_theta, "fastEmbedR_config")$repulsion,
        "fft_grid")
    expect_error(tsne_knn(knn, perplexity = 4,
        n_components = 1L), "2 or 3")
})

test_that("tsne has direct KNN input functions", {
    set.seed(322)
    x <- matrix(rnorm(54L * 5L), 54L, 5L)
    labels <- rep(1:3, length.out = nrow(x))
    knn <- test_exact_knn(x, k = 19L, backend = "cpu")

    layout <- tsne_knn(
        knn$indices,
        knn$distances,
        perplexity = 3,
        early_exaggeration_iter = 2L,
        n_iter = 3L,
        n.cores = 2L,
        seed = 322L
    )
    expect_equal(dim(layout), c(nrow(x), 2L))
    expect_true(all(is.finite(layout)))
    cfg <- attr(layout, "fastEmbedR_config")
    expect_equal(cfg$method, "tsne")
    expect_equal(cfg$n_neighbors, 3L)
    expect_equal(cfg$perplexity, 3)
    expect_equal(cfg$affinity_support, "compact")
    expect_equal(cfg$affinity_support_multiplier, 1)
    expect_true(cfg$compact_affinity_support)
    expect_type(layout, "double")
    expect_identical(attr(layout, "precision"), "double")
    expect_identical(cfg$output_precision, "double")

    fit <- tsne(
        knn,
        perplexity = 3,
        early_exaggeration_iter = 2L,
        n_iter = 3L,
        seed = 322L
    )
    expect_s3_class(fit, "fastEmbedR_embedding")
    expect_equal(dim(fit$layout), c(nrow(x), 2L))
    expect_equal(fit$parameters$input, "knn")
    expect_equal(fit$metrics$n_neighbors, 3L)
    expect_equal(fit$parameters$affinity_support, "compact")
    expect_equal(fit$parameters$affinity_support_k, 3L)
    expect_equal(fit$parameters$affinity_support_multiplier, 1)
    expect_true(fit$parameters$compact_affinity_support)
    expect_equal(fit$metrics$preprocess_elapsed, 0)
    expect_equal(fit$metrics$knn_elapsed, 0)

    expect_error(
        tsne(knn, perplexity = 3, affinity_support = "standard"),
        "not configurable"
    )
})

test_that("t-SNE defaults to compact support for precomputed KNN", {
    set.seed(323)
    x <- matrix(rnorm(60L * 5L), 60L, 5L)
    compact_knn <- test_exact_knn(x, k = 6L, backend = "cpu")

    layout <- tsne_knn(
        compact_knn,
        perplexity = 5,
        early_exaggeration_iter = 1L,
        n_iter = 2L
    )
    cfg <- attr(layout, "fastEmbedR_config")
    expect_equal(cfg$affinity_support, "compact")
    expect_true(cfg$compact_affinity_support)

    expect_error(
        tsne_knn(
            compact_knn,
            perplexity = 5,
            affinity_support = "standard",
            early_exaggeration_iter = 1L,
            n_iter = 2L
        ),
        "not configurable"
    )
})

test_that("resident t-SNE uses an explicit wider affinity support", {
    set.seed(324)
    x <- matrix(rnorm(60L * 5L), 60L, 5L)
    knn <- test_exact_knn(x, k = 12L, backend = "cpu")
    init <- matrix(rnorm(60L * 2L), 60L, 2L) * 1e-4
    args <- list(perplexity = 3, Y_init = init, seed = 324L,
        early_exaggeration_iter = 2L, n_iter = 3L)

    compact <- do.call(tsne_knn, c(list(indices = knn), args))
    wide <- do.call(tsne_knn, c(list(indices = knn,
        n_neighbors = 9L), args))
    cfg <- attr(wide, "fastEmbedR_config")
    expect_equal(cfg$n_neighbors, 9L)
    expect_equal(cfg$affinity_support, "conventional")
    expect_equal(cfg$affinity_support_multiplier, 3)
    expect_false(cfg$compact_affinity_support)
    expect_true(all(is.finite(wide)))
    expect_gt(max(abs(wide - compact)), 1e-8)

    prep <- prepare_tsne_knn(knn, n_neighbors = 9L,
        perplexity = 3)
    expect_equal(prep$affinity_support, "conventional")
    prepared <- do.call(tsne_knn, c(list(indices = prep), args))
    expect_equal(unclass(prepared), unclass(wide),
        ignore_attr = TRUE)
    expect_error(tsne_knn(prep, n_neighbors = 3L),
        "cannot change its affinity width")
    expect_error(tsne_knn(prep, n_neighbors = 9.5),
        "cannot change its affinity width")

    fit <- do.call(tsne, c(list(data = knn, affinity_k = 9L), args))
    expect_equal(fit$metrics$n_neighbors, 9L)
    expect_equal(fit$parameters$affinity_support, "conventional")
    expect_equal(unclass(fit$layout), unclass(wide),
        ignore_attr = TRUE)
    matrix_fit <- do.call(tsne, c(list(data = x, affinity_k = 9L,
        keep_knn = TRUE), args))
    expect_equal(matrix_fit$metrics$n_neighbors, 9L)
    expect_equal(ncol(matrix_fit$knn$indices), 9L)
    expect_error(tsne(x, perplexity = 3, affinity_k = 2L),
        "affinity_k")
    expect_error(tsne(knn, perplexity = 3, affinity_k = 13L),
        "fewer non-self columns")

    auto <- prepare_tsne_knn(knn, n_neighbors = 9L)
    expect_equal(auto$perplexity, 9)
    auto_layout <- tsne_knn(knn, n_neighbors = 9L,
        Y_init = init, seed = 324L,
        early_exaggeration_iter = 1L, n_iter = 2L)
    expect_equal(attr(auto_layout, "fastEmbedR_config")$perplexity, 9)
})

test_that("post-fit KL diagnostic matches the optimizer's exact final KL", {
    set.seed(325)
    x <- matrix(rnorm(80L * 6L), 80L, 6L)
    knn <- test_exact_knn(x, k = 16L, backend = "cpu")
    layout <- tsne_knn(
        knn,
        perplexity = 5,
        early_exaggeration_iter = 1L,
        n_iter = 2L,
        record_costs = TRUE,
        n.cores = 2L,
        seed = 325L
    )
    recorded <- tail(attr(layout, "itercosts"), 1L)
    normalized <- fastEmbedR:::select_opentsne_knn(
        fastEmbedR:::coerce_knn_input(knn), 5L)
    diagnostic <- fastEmbedR:::opentsne_kl_diagnostic_cpp(
        normalized$indices,
        normalized$distances,
        layout,
        5,
        2L
    )
    expect_equal(diagnostic, recorded, tolerance = 1e-6)
})

test_that("tsne_knn preserves the documented float32 return contract", {
    skip_if_not_installed("float")
    set.seed(324)
    x <- float::fl(matrix(rnorm(48L * 5L), 48L, 5L))
    knn <- precompute_knn(x, k = 12L, backend = "cpu", n.cores = 2L)

    layout <- tsne_knn(
        knn,
        perplexity = 3,
        early_exaggeration_iter = 1L,
        n_iter = 2L,
        n.cores = 2L,
        seed = 324L
    )

    expect_s4_class(layout, "float32")
    expect_identical(attr(layout, "precision"), "float32")
    expect_identical(
        attr(layout, "fastEmbedR_config")$output_precision,
        "float32"
    )
})

test_that("native Metal t-SNE runs FFT-grid without CPU fallback", {
    skip_if_not(fastEmbedR:::embedding_metal_available_cpp())
    skip_if_not(fastEmbedR:::metal_opentsne_native_available())

    old_grid <- Sys.getenv("FASTEMBEDR_TSNE_FFT_GRID", unset = NA_character_)
    Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = "32")
    on.exit(
        {
            if (is.na(old_grid)) {
                Sys.unsetenv("FASTEMBEDR_TSNE_FFT_GRID")
            } else {
                Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = old_grid)
            }
        },
        add = TRUE
    )

    set.seed(323)
    x <- matrix(rnorm(96L * 5L), 96L, 5L)
    knn <- test_exact_knn(x, k = 16L, backend = "cpu")
    metal <- tsne_knn(
        knn,
        perplexity = 5,
        early_exaggeration_iter = 1L,
        n_iter = 2L,
        negative_gradient_method = "fft",
        backend = "metal",
        seed = 323L
    )
    expect_equal(dim(metal), c(nrow(x), 2L))
    expect_true(all(is.finite(metal)))
    cfg <- attr(metal, "fastEmbedR_config")
    expect_equal(cfg$backend, "metal")
    expect_equal(cfg$optimizer, "opentsne_fitsne_fft_grid_native_metal")
    expect_equal(cfg$repulsion, "fft_grid_metal")
    expect_gt(cfg$metal_allocated_bytes_observed, 0)
})

test_that(paste(
    "t-SNE GPU optimizers are native and fail clearly when",
    "unavailable"
), {
    set.seed(319)
    x <- matrix(rnorm(32L * 4L), 32L, 4L)
    knn <- test_exact_knn(x, k = 10L, backend = "cpu")

    if (isTRUE(fastEmbedR:::embedding_metal_available_cpp()) &&
        isTRUE(fastEmbedR:::metal_opentsne_native_available())) {
        metal <- tsne_knn(
            knn,
            perplexity = 3,
            early_exaggeration_iter = 1L,
            n_iter = 1L,
            negative_gradient_method = "fft",
            backend = "metal"
        )
        cfg <- attr(metal, "fastEmbedR_config")
        expect_equal(cfg$backend, "metal")
        expect_equal(cfg$optimizer, "opentsne_fitsne_fft_grid_native_metal")
        expect_equal(cfg$repulsion, "fft_grid_metal")
        expect_equal(
            cfg$probabilities,
            "symmetric_sparse_knn_cpu_prepared_for_metal"
        )
    } else {
        expect_error(
            tsne_knn(
                knn,
                perplexity = 3,
                early_exaggeration_iter = 1L,
                n_iter = 1L,
                backend = "metal"
            ),
            "Native Metal t-SNE optimizer was requested",
            fixed = TRUE
        )
    }
    if (isTRUE(fastEmbedR:::embedding_cuda_available_cpp()) &&
        isTRUE(fastEmbedR:::cuda_opentsne_native_available())) {
        cuda <- tsne_knn(
            knn,
            perplexity = 3,
            early_exaggeration_iter = 1L,
            n_iter = 1L,
            negative_gradient_method = "fft",
            backend = "cuda"
        )
        cfg <- attr(cuda, "fastEmbedR_config")
        expect_equal(cfg$backend, "cuda")
        expect_equal(cfg$optimizer, "opentsne_fitsne_fft_grid_native_cuda")
        expect_equal(cfg$repulsion, "fft_grid_cuda_cufft")
        expect_true(all(is.finite(cuda)))
    } else {
        expect_error(
            tsne(
                knn,
                perplexity = 3,
                early_exaggeration_iter = 1L,
                n_iter = 1L,
                backend = "cuda"
            ),
            "CUDA"
        )
    }
})

test_that("tsne rejects low-level KNN backend names", {
    set.seed(313)
    x <- matrix(rnorm(36L * 4L), 36L, 4L)
    expect_error(
        tsne(
            x,
            perplexity = 2,
            early_exaggeration_iter = 2L,
            n_iter = 3L,
            backend = "cuda_cuvs_bruteforce"
        ),
        "must be one of"
    )
})

test_that("CPU openTSNE reports native affinity and optimization timings", {
    set.seed(910)
    x <- matrix(rnorm(180 * 6), nrow = 180)
    d <- as.matrix(stats::dist(x))
    diag(d) <- Inf
    k <- 15L
    indices <- t(apply(d, 1L, order))[, seq_len(k), drop = FALSE]
    distances <- matrix(
        d[cbind(rep(seq_len(nrow(d)), each = k), as.vector(t(indices)))],
        nrow = nrow(d), byrow = TRUE
    )
    layout <- tsne_knn(
        indices, distances,
        perplexity = 5,
        Y_init = matrix(rnorm(360, sd = 1e-4), ncol = 2),
        backend = "cpu", n.cores = 2,
        early_exaggeration_iter = 2, n_iter = 3, auto_config = FALSE
    )
    cfg <- attr(layout, "fastEmbedR_config")
    expect_identical(cfg$n.cores_requested, 2L)
    expect_identical(cfg$n.cores, 2L)
    expect_true(is.finite(cfg$affinity_elapsed_sec))
    expect_true(is.finite(cfg$optimization_elapsed_sec))
    expect_gt(cfg$affinity_elapsed_sec, 0)
    expect_gt(cfg$optimization_elapsed_sec, 0)
    expect_equal(
        cfg$native_total_elapsed_sec,
        cfg$affinity_elapsed_sec + cfg$optimization_elapsed_sec,
        tolerance = 1e-12
    )
})

test_that("CUDA 2D t-SNE reports native stage timings", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    n <- 64L
    k <- 6L
    rows <- seq_len(n)
    indices <- vapply(seq_len(k), function(offset)
        as.integer((rows + offset - 1L) %% n + 1L), integer(n))
    distances <- matrix(rep(seq_len(k), each = n), n, k)
    layout <- tsne_knn(indices, distances, n_neighbors = k,
        perplexity = 2, backend = "cuda", seed = 17L,
        early_exaggeration_iter = 1L, n_iter = 2L,
        auto_config = FALSE)
    cfg <- attr(layout, "fastEmbedR_config")
    expect_identical(cfg$backend, "cuda")
    expect_true(all(is.finite(layout)))
    expect_gt(cfg$affinity_elapsed_sec, 0)
    expect_gt(cfg$optimization_elapsed_sec, 0)
    expect_equal(cfg$native_total_elapsed_sec,
        cfg$affinity_elapsed_sec + cfg$optimization_elapsed_sec,
        tolerance = 1e-12)
})

test_that("two CUDA devices compute resident affinity shards", {
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    skip_if_not(fastEmbedR:::massive_cuda_device_count_cpp() >= 2L)
    n <- 64L
    k <- 6L
    rows <- seq_len(n)
    indices <- vapply(seq_len(k), function(offset)
        as.integer((rows + offset - 1L) %% n + 1L), integer(n))
    distances <- matrix(rep(seq_len(k), each = n), n, k)
    for (input in list(distances, float::fl(distances))) {
        layout <- tsne_knn(indices, input, n_neighbors = k,
            perplexity = 2, backend = "cuda", devices = c(0L, 1L),
            seed = 17L, early_exaggeration_iter = 1L, n_iter = 2L,
            auto_config = FALSE)
        cfg <- attr(layout, "fastEmbedR_config")
        expect_true(all(is.finite(layout)))
        expect_identical(cfg$optimizer, "cuda_resident_coordinated_nccl")
        expect_identical(cfg$probabilities,
            "symmetric_sparse_knn_cuda_shards")
        expect_identical(cfg$affinity_upload_mode,
            "concurrent_cuda_shards")
        expect_identical(cfg$initial_layout_upload, "root_broadcast")
        expect_true(all(unlist(cfg$cuda_stage_seconds) >= 0))
        expect_lt(cfg$cuda_stage_seconds$knn_shard_upload,
            cfg$affinity_elapsed_sec)
        expect_gt(cfg$affinity_elapsed_sec, 0)
        expect_gt(cfg$optimization_elapsed_sec, 0)
    }
})

test_that("CPU t-SNE progress does not request pairwise diagnostics", {
    x <- matrix(sin(seq_len(400L)), 80L, 5L)
    nn <- test_exact_knn(x, k = 13L, backend = "cpu")
    run <- function(verbose, costs = FALSE) {
        tsne_knn(nn, perplexity = 12, n_neighbors = 12L, seed = 42L,
            early_exaggeration_iter = 10L, n_iter = 41L, n.cores = 1L,
            backend = "cpu", verbose = verbose, record_costs = costs)
    }
    silent <- run(FALSE)
    text <- capture.output(progress <- run(TRUE))
    expect_true(any(grepl("Iteration 50 of 51", text, fixed = TRUE)))
    expect_true(any(grepl("Iteration 51 of 51", text, fixed = TRUE)))
    expect_false(attr(progress, "fastEmbedR_config")$record_costs)
    expect_length(attr(progress, "itercosts"), 0L)
    expect_length(attr(progress, "costs"), 0L)
    expect_identical(as.numeric(progress), as.numeric(silent))
    invisible(capture.output(trace <- run(TRUE, TRUE)))
    expect_equal(attr(trace, "itercost_iterations"), c(50L, 51L))
    expect_true(all(is.finite(attr(trace, "itercosts"))))
    expect_length(attr(trace, "costs"), 80L)
    expect_identical(as.numeric(trace), as.numeric(silent))
})

test_that("borrowed neighbor screening keeps its own time and provenance", {
    t <- list(time = c(user = 0, system = 0, elapsed = 5))
    knn <- t
    knn$value <- list(cuda_neighbor_search = list(seconds = 2))
    out <- fastEmbedR:::tsne_fit_times(t, knn, t, t)
    expect_equal(unname(out[, "elapsed"]), c(5, 7, 3, 5))
    knn$value$cuda_neighbor_search$seconds <- -1
    expect_error(tsne_fit_times(t, knn, t, t), "repair time")
    entry <- list(slots = 2L, changed_rows = 31L, groups = 1L,
        scanned_zero_rows = 31L, search_passes = 1L,
        search_backend = "cuda_screen_cpu_exact")
    validate <- fastEmbedR:::validate_embedding_neighbor_repair_metadata
    expect_silent(validate(entry, 70L))
    nn <- list(indices = matrix(1L, 70L, 30L), neighbor_repair = entry)
    short <- selected_neighbor_repair(nn, 70L, 29L, FALSE)
    expect_equal(short$slots, 1L)
    expect_silent(validate(short, 70L))
    expect_null(selected_neighbor_repair(nn, 70L, 28L, FALSE))
    short$slots <- 3L
    expect_error(validate(short, 70L), "metadata")
    entry$changed_rows <- entry$groups <- entry$search_passes <- 0L
    expect_error(validate(entry, 70L), "metadata")
})

test_that("PCA borrowing requires a matching two-slot screening record", {
    p <- list(rows = 1, idx = matrix(2:3, 1), dist = matrix(1:2, 1),
        groups = 1, scanned_zero_rows = 1, search_passes = 1L,
        search_backend = "cuda_screen_cpu_exact",
        cuda = list(rows = 100L, device = 0L, groups = 1,
            feature_upload_bytes = 0))
    check <- function(z, borrowed = TRUE)
        checked_repair(z, list(n = 100L), 2L,
            float = TRUE, borrowed = borrowed)
    expect_equal(check(p)$changed_rows, 1L)
    expect_error(check(p, FALSE), "CPU repair metadata")
    p$cuda$rows <- 99L
    expect_error(check(p), "PCA repair metadata")
    p$cuda <- NULL
    expect_error(check(p), "PCA repair metadata")
    p$search_backend <- "cpu_exact"
    expect_silent(check(p, FALSE))
    expect_error(check(p), "PCA repair metadata")
})

test_that("matrix t-SNE selects the first requested GPU before PCA", {
    events <- integer()
    fail <- FALSE
    local_mocked_bindings(
        massive_cuda_device_count_cpp = function() 3L,
        massive_cuda_device_cpp = function() 0L,
        massive_cuda_select_cpp = function(device) {
            events <<- c(events, device)
        },
        run_matrix_input_tsne = function(data, nn, settings, ...) {
            events <<- c(events, -1L)
            if (fail) stop("PCA failed")
            settings$devices
        }, .package = "fastEmbedR")
    fit <- function(ids) fastEmbedR:::dispatch_tsne_resident(
        matrix(0, 50L, 2L), NULL, list(backend = "cuda", devices = ids),
        NULL, list(), ids, FALSE)
    for (ids in list(c(2, 3), c(2, 2), 1.5, -1, NA_integer_, integer()))
        expect_error(fit(ids), "distinct available CUDA devices")
    expect_identical(events, integer())
    expect_identical(fit(c(2, 1)), 2:1)
    expect_identical(events, c(2L, -1L, 0L))
    events <- integer()
    fail <- TRUE
    expect_error(fit(1L), "PCA failed")
    expect_identical(events, c(1L, -1L, 0L))
    events <- integer()
    fail <- FALSE
    expect_null(fit(NULL))
    expect_identical(events, -1L)
})

test_that("CUDA PCA shares only the original float32 t-SNE input", {
    skip_if_not_installed("float")
    skip_if_not(fastEmbedR:::embedding_cuda_available_cpp())
    skip_if_not(exists("faissr_prepare_cuda_anchors", asNamespace("faissR"),
        inherits = FALSE))
    set.seed(7)
    x <- rbind(matrix(0, 34L, 96L), matrix(rnorm(66L * 96L), 66L))
    x <- float::fl(x)
    d <- as.matrix(stats::dist(float::dbl(x)))
    diag(d) <- Inf
    rows <- seq_len(100L)
    ids <- t(vapply(rows, function(i) order(d[i, ], rows)[1:30],
        integer(30L)))
    nn <- list(indices = ids, index_base = 1L, exclude_self = TRUE,
        distances = float::fl(matrix(d[cbind(rep(rows, 30), c(ids))], 100L)))
    ref <- repair_embedding_neighbors(x, nn, slots = 2L, n.cores = 1L)
    fit <- function(...) tsne(x, nn = nn, backend = "cuda", n.cores = 1L,
        keep_knn = TRUE, seed = 42L, devices = 0L, perplexity = 30,
        early_exaggeration_iter = 1L, n_iter = 1L, ...)
    actual <- fit()
    sparse <- tsne(x, nn = nn, backend = "cuda", devices = 0L,
        n.cores = 1L,
        keep_knn = FALSE, seed = 42L, perplexity = 30,
        early_exaggeration_iter = 1L, n_iter = 1L)
    expect_null(sparse$knn)
    expect_identical(sparse$parameters$gpu_devices, 0L)
    expect_equal(sparse$parameters$repair_upload_rows, 34L)
    expect_equal(float::dbl(sparse$layout), float::dbl(actual$layout),
        tolerance = 1e-5)
    expect_equal(float::dbl(nn$distances)[1L, 30L], 0)
    expect_identical(actual$knn$indices, ref$indices)
    expect_identical(actual$knn$distances, ref$distances)
    expect_identical(actual$parameters$neighbor_repair$search_backend,
        "cuda_screen_cpu_exact")
    expect_equal(actual$parameters$cuda_neighbor_search$device, 0L)
    expect_equal(actual$parameters$cuda_neighbor_search$feature_upload_bytes, 0)
    original <- fit(init_data = x)
    expect_null(original$parameters$cuda_neighbor_search)
    expect_identical(original$knn$indices, ref$indices)
    expect_equal(float::dbl(actual$layout), float::dbl(original$layout),
        tolerance = 1e-5)
    expect_identical(nn$indices, ids)
    # Removing one trailing ID leaves one corrected slot. Reuse it twice.
    selected <- host_tsne_matrix_knn(x, actual$knn, 100L, 29L, TRUE,
        "supplied", 1L, FALSE)
    retained <- selected$result[c("indices", "distances")]
    retained$neighbor_repair <- selected$input$neighbor_repair
    expect_equal(retained$neighbor_repair$slots, 1L)
    again <- host_tsne_matrix_knn(x, retained, 100L, 29L, TRUE,
        "supplied", 1L, TRUE)
    expect_identical(again$result$indices, ref$indices[, 1:29])
    expect_identical(again$input$neighbor_repair, retained$neighbor_repair)
})

test_that("skipped CUDA repairs retain the graph and charge the scan once", {
    p <- new.env(parent = emptyenv())
    p$handle <- TRUE
    g <- list(indices = matrix(1:4, 2L))
    p$graph <- g
    p$finish <- function(handle) stop(errorCondition("no anchors",
        class = "faissr_duplicate_repair_insufficient_anchors",
        search = list(insufficient_anchors = TRUE, groups = 1,
            scanned_zero_rows = 34, search_passes = 1L,
            search_backend = "cuda_screen_cpu_exact",
            cuda = list(seconds = 1, device = 0L))))
    knn <- list(time = proc.time() * 0, value = list(input = g))
    out <- tsne_complete_repair(knn, NULL, p)
    z <- out$value$input
    expect_identical(z$indices, g$indices)
    expect_identical(z$neighbor_repair$search_backend, "cuda_screen_cpu_exact")
    expect_identical(z$neighbor_repair$changed_rows, 0L)
    expect_equal(z$neighbor_repair$scanned_zero_rows, 34)
    expect_equal(out$value$cuda_neighbor_search$seconds, 1)
    validate <- validate_embedding_neighbor_repair_metadata
    expect_silent(validate(z$neighbor_repair, 35L))
    z$neighbor_repair$changed_rows <- 1L
    expect_error(validate(z$neighbor_repair, 35L), "metadata")
    expect_null(p$handle)
    expect_null(p$graph)
})

test_that("t-SNE reports CUDA corrections independently of device count", {
    info <- fastEmbedR:::opentsne_result_cuda_coordination
    expect_identical(info(list()), list())
    for (count in c(0L, 34L)) {
        result <- list(repair_upload_rows = count)
        expect_identical(info(result), result)
    }
})

test_that("one selected device keeps sparse repair accounting", {
    info <- fastEmbedR:::opentsne_result_cuda_coordination
    record <- list(gpu_devices = 3L, repair_upload_rows = 27L)
    expect_identical(info(c(record, list(extra = 0L))), record)
    expect_identical(info(record[1L]), record[1L])
    expect_identical(info(record[2L]), record[2L])
    expect_identical(info(list()), list())
})

test_that("early CUDA setup checks the PCA budget and graph route", {
    room <- 1600
    local_mocked_bindings(
        massive_cuda_memory_cpp = function() list(free_bytes = room),
        .package = "fastEmbedR")
    pending <- list(share_pca = TRUE, materialize = FALSE)
    state <- list(engine = "supplied", result = list(has_self = FALSE))
    fit <- function(devices = 1:2) fastEmbedR:::tsne_overlap_setup(
        pending, list(devices = devices), state, matrix(0, 100, 2))
    expect_true(fit())
    expect_false(fit(1L))
    room <- 1599
    expect_false(fit())
    room <- 1600
    state$result$has_self <- TRUE
    expect_false(fit())
    state$result$has_self <- FALSE
    pending$materialize <- TRUE
    expect_false(fit())
    pending <- NULL
    expect_false(fit())
})

test_that("a CUDA team stays local to the current supplied graph fit", {
    token <- new.env()
    data <- matrix(0, 100L, 3L)
    ids <- matrix(1L, 100L, 30L)
    config <- list(backend = "cuda", perplexity = 30, devices = 1:2)
    local_mocked_bindings(
        prepare_embedding_data = function(...) list(data = data),
        resolve_embedding_metric = function(...) "euclidean",
        tsne_pending_repair = function(...) list(
            share_pca = TRUE, materialize = FALSE),
        compute_tsne_matrix_knn = function(...) list(engine = "supplied",
            result = list(has_self = FALSE)),
        massive_cuda_memory_cpp = function() list(free_bytes = 1e6),
        tsne_with_cuda_team_cpp = function(devices, fit) {
            expect_identical(devices, 1:2)
            fit(token)
        },
        finish_tsne_matrix = function(x, preprocess, knn, pending, settings,
                ...) settings$cuda_team,
        .package = "fastEmbedR")
    run <- function(cfg) fastEmbedR:::run_matrix_input_tsne(
        data, list(indices = ids), cfg, list(), TRUE)
    expect_identical(run(config), token)
    config$devices <- 0L
    expect_null(run(config))
})

test_that("PCA preparation intervals stay separate from optimizer time", {
    pca <- list(input = 1, preprocess = 0.5, workspace = 1.5, solve = 2)
    times <- list(early_team_seconds = 1.9, layout_upload = 0.05)
    raw <- list(gpu_devices = 0:3, pca_stage_seconds = pca,
        pca_distribution = "cuda_row_sharded_rsvd",
        pca_device_rows = c(25L, 25L, 25L, 26L),
        cuda_stage_seconds = times, initial_layout_upload = "root_broadcast")
    cfg <- fastEmbedR:::opentsne_result_cuda_coordination(raw)
    expect_identical(cfg$pca_stage_seconds, pca)
    expect_identical(cfg$pca_distribution, "cuda_row_sharded_rsvd")
    expect_identical(cfg$pca_device_rows, raw$pca_device_rows)
    expect_identical(cfg$cuda_stage_seconds, times)
    expect_identical(cfg$initial_layout_upload, "root_broadcast")
    raw$gpu_devices <- 0L
    cfg <- fastEmbedR:::opentsne_result_cuda_coordination(raw)
    expect_null(cfg$pca_stage_seconds)
    expect_null(cfg$pca_distribution)
    expect_null(cfg$pca_device_rows)
    expect_null(cfg$initial_layout_upload)
})

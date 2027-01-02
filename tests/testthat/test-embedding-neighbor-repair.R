neighbor_repair_fixture <- function(duplicates = TRUE) {
    data <- if (duplicates) rbind(matrix(0, 34L, 2L), cbind(seq_len(66L), 1))
        else cbind(as.double(seq_len(100L)), 1)
    distances <- as.matrix(stats::dist(data))
    diag(distances) <- Inf
    rows <- seq_len(nrow(data))
    indices <- t(vapply(rows, function(i)
        head(order(distances[i, ], rows), 30L), integer(30L)))
    values <- matrix(distances[cbind(rep(rows, ncol(indices)), c(indices))],
        nrow(data), ncol(indices))
    list(data = data, nn = list(indices = indices, distances = values))
}

neighbor_repair_saved_fixture <- function(root, duplicates = TRUE) {
    fixture <- neighbor_repair_fixture(duplicates)
    data_path <- file.path(root, "input.f32")
    prefix <- file.path(root, "input")
    paths <- paste0(prefix, c(".indices.u32", ".distances.f32"))
    writeBin(as.numeric(t(fixture$data)), data_path, size = 4L,
        endian = "little")
    writeBin(as.integer(t(fixture$nn$indices)), paths[[1L]], size = 4L,
        endian = "little")
    writeBin(as.numeric(t(fixture$nn$distances)), paths[[2L]], size = 4L,
        endian = "little")
    Sys.chmod(paths, "0444")
    list(data = massive_matrix(data_path, 100L, 2L),
        graph = massive_knn_graph(prefix, 100L, 30L),
        ids = fixture$nn$indices, paths = c(data_path, paths))
}

test_that("opt-in repair changes only the chosen resident neighbor slots", {
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    fixture <- neighbor_repair_fixture()
    original <- fixture$nn
    original$measured_recall <- 1
    attr(original, "measured_recall") <- 1
    original$pilot_distance_tie_recall <- 1
    attr(original, "pilot_min_row_recall") <- 1
    original$exact_recall_by_construction <- TRUE
    fixed <- repair_embedding_neighbors(fixture$data, original, slots = 2L,
        memory_limit = "16MB", n.cores = 1L)
    expect_identical(fixed$indices[, 1:28], original$indices[, 1:28])
    expect_identical(fixed$indices[35:100, ], original$indices[35:100, ])
    expect_true(all(original$distances[1:34, ] == 0))
    expect_equal(fixed$indices[1, 29:30], c(35L, 36L))
    expect_equal(fixed$distances[1, 29:30], sqrt(c(2, 5)))
    expect_equal(fixed$neighbor_repair$changed_rows, 34L)
    expect_equal(fixed$neighbor_repair$groups, 1)
    expect_identical(fixed$recall_status, "modified_for_embedding")
    expect_null(fixed$measured_recall)
    expect_null(fixed$pilot_distance_tie_recall)
    expect_null(attr(fixed, "pilot_min_row_recall"))
    expect_null(fastembedr_knn_provenance(fixed)$measured_recall)
    fit <- tsne(fixed, perplexity = 30, n_iter = 1L,
        early_exaggeration_iter = 1L, backend = "cpu", n.cores = 1L)
    expect_equal(fit$parameters$knn_input_provenance$neighbor_repair$slots, 2L)
    expect_error(repair_embedding_neighbors(fixture$data, original,
        slots = 4L), "integer from 1 to 3")
    expect_error(repair_embedding_neighbors(fixture$data, fixed, slots = 3L),
        "original KNN graph")
})

test_that("resident repair preserves float32 distances", {
    skip_if_not_installed("float")
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    fixture <- neighbor_repair_fixture()
    fixture$nn$distances <- float::fl(fixture$nn$distances)
    fixed <- repair_embedding_neighbors(float::fl(fixture$data), fixture$nn,
        memory_limit = "16MB", n.cores = 1L)
    expect_s4_class(fixed$distances, "float32")
    expect_equal(float::dbl(fixed$distances)[1L, 30L], sqrt(2),
        tolerance = 1e-6)
    expect_equal(float::dbl(fixture$nn$distances)[1L, 30L], 0)
})

test_that("saved graph repair creates an independent valid derived graph", {
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    root <- tempfile("neighbor-repair-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    fixture <- neighbor_repair_saved_fixture(root)
    out <- file.path(root, "derived")
    start <- tools::md5sum(fixture$paths)
    fixed <- repair_embedding_neighbors(fixture$data, fixture$graph, slots = 1L,
        output = out, memory_limit = "16MB", n.cores = 1L)
    expect_identical(tools::md5sum(fixture$paths), start)
    expect_identical(fixed, readRDS(file.path(out, "neighbors.rds")))
    expect_identical(fixed$k, 30L)
    expect_identical(fixed$index_dtype, "uint32")
    ids <- readBin(fixed$indices_path, "integer", 30L, endian = "little")
    expect_identical(ids[1:29], fixture$ids[1, 1:29])
    expect_identical(ids[30L], 35L)
    fuzzy_path <- file.path(root, "fuzzy")
    fuzzy <- massive_umap_fuzzy_graph(fixed, fuzzy_path,
        memory_limit = "128MB", sort_method = "bucketed", n.cores = 1L)
    expect_true(fuzzy$symmetrized)
    expect_identical(fuzzy$neighbor_repair, fixed$neighbor_repair)
    reloaded <- massive_fuzzy_graph(fuzzy_path, 100L)
    expect_identical(reloaded$neighbor_repair, fixed$neighbor_repair)
    init_path <- file.path(root, "init.f32")
    writeBin(sin(seq_len(200L)) / 100, init_path, size = 4L, endian = "little")
    init <- massive_matrix(init_path, 100L, 2L)
    ts <- tsne(fixed, perplexity = 30, Y_init = init,
        output = file.path(root, "tsne.f32"), backend = "cpu",
        storage = "resident", early_exaggeration_iter = 1L, n_iter = 1L,
        n.cores = 1L, memory_limit = "2GB")
    expect_equal(ts$parameters$neighbor_repair$changed_rows, 34L)
    fit <- umap(reloaded, init = init, output = file.path(root, "umap.f32"),
        backend = "cpu", storage = "file_backed", n.cores = 1L,
        memory_limit = "2GB")
    expect_equal(fit$parameters$neighbor_repair$changed_rows, 34L)
    expect_error(repair_embedding_neighbors(fixture$data, fixture$graph,
        output = out), "new `output` directory")
    manifest <- paste0(fuzzy_path, ".fuzzy.rds")
    corrupt <- readRDS(manifest)
    corrupt$neighbor_repair$changed_rows <- 101L
    saveRDS(corrupt, manifest)
    expect_error(massive_fuzzy_graph(fuzzy_path, 100L), "repair metadata")
})

test_that("an unchanged saved graph needs no repair output or disk quota", {
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    root <- tempfile("neighbor-repair-unchanged-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    fixture <- neighbor_repair_saved_fixture(root, duplicates = FALSE)
    testthat::local_mocked_bindings(massive_disk_available_cpp = function(...)
        stop("Unexpected disk admission."), .package = "fastEmbedR")
    fixed <- repair_embedding_neighbors(fixture$data, fixture$graph,
        memory_limit = "16MB", n.cores = 1L)
    expect_identical(fixed$neighbor_repair$changed_rows, 0L)
    expect_identical(fixed$neighbor_repair$search_passes, 0L)
    expect_identical(repair_embedding_neighbors(fixture$data, fixture$graph,
        output = root, memory_limit = "16MB", n.cores = 1L), fixed)
    fixed$neighbor_repair <- NULL
    expect_identical(fixed, fixture$graph)
    expect_identical(sort(list.files(root, full.names = TRUE)),
        sort(fixture$paths))
})

test_that("a late validation error leaves no published repair", {
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    root <- tempfile("neighbor-repair-failed-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    fixture <- neighbor_repair_saved_fixture(root)
    original <- tools::md5sum(fixture$paths)
    out <- file.path(root, "failed[1]")
    sentinel <- file.path(root, "failed1")
    dir.create(sentinel)
    marker <- file.path(sentinel, "neighbors.indices.u32")
    writeLines("unrelated", marker)
    testthat::local_mocked_bindings(massive_knn_graph = function(prefix, ...) {
        expect_true(file.exists(paste0(prefix, ".indices.u32")))
        expect_false(file.exists(paste0(prefix, ".rds")))
        stop("Intentional final graph validation failure.")
    }, .package = "fastEmbedR")
    expect_error(repair_embedding_neighbors(fixture$data, fixture$graph,
        output = out, memory_limit = "16MB", n.cores = 1L),
        "Intentional final graph validation failure")
    expect_false(file.exists(out))
    expect_identical(readLines(marker), "unrelated")
    expect_identical(tools::md5sum(fixture$paths), original)
})

test_that("repair rejects invalid search metadata, patch and graph extents", {
    metadata <- list(slots = 1L, changed_rows = 1L, groups = 1L,
        scanned_zero_rows = 2L, search_passes = 1L,
        search_backend = "cpu_exact")
    expect_silent(validate_embedding_neighbor_repair_metadata(metadata, 2L))
    expect_error(validate_embedding_neighbor_repair_metadata(
        c(metadata, list(extra = TRUE)), 2L), "Invalid neighbor repair")
    metadata$groups <- 0L
    expect_error(validate_embedding_neighbor_repair_metadata(metadata, 2L),
        "Invalid neighbor repair metadata")
    patch <- list(rows = 1, idx = matrix(c(2, 2), nrow = 1L),
        dist = matrix(c(1, 2), nrow = 1L))
    expect_error(embedding_neighbor_repair_validate(patch, 3L, 2L, FALSE),
        "invalid graph repair")
    root <- tempfile("neighbor-repair-extents-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    fixture <- neighbor_repair_saved_fixture(root)
    mismatched <- fixture$graph
    mismatched$source_identity <- list(format = "different")
    expect_error(embedding_neighbor_repair_file_input(fixture$data, mismatched),
        "not the recorded source")
    fixture$graph$k <- 29L
    fixture$graph$n_edges <- 2900
    expect_error(embedding_neighbor_repair_file_input(fixture$data,
        fixture$graph), "declared graph dimensions")
})

test_that("float32 repair distances cannot round to zero or infinity", {
    patch <- list(rows = 1, idx = matrix(2), dist = matrix(2^-150))
    expect_error(embedding_neighbor_repair_validate(patch, 2L, 1L, TRUE),
        "positive finite float32")
    expect_silent(embedding_neighbor_repair_validate(patch, 2L, 1L, FALSE))
    patch$dist[] <- 2^128 - 2^103
    expect_error(embedding_neighbor_repair_validate(patch, 2L, 1L, TRUE),
        "positive finite float32")
})

test_that("sparse corrections match independently materialized graphs", {
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    root <- tempfile("sparse-neighbors-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    fixture <- neighbor_repair_saved_fixture(root)
    before <- tools::md5sum(fixture$paths)
    sparse <- repair_embedding_neighbors(fixture$data, fixture$graph, 2L)
    copied <- repair_embedding_neighbors(fixture$data, fixture$graph, 2L,
        output = file.path(root, "copy"))
    expect_identical(sparse$indices_path, fixture$graph$indices_path)
    expect_identical(sparse$values_path, fixture$graph$values_path)
    expect_identical(massive_read_graph_edges(sparse, 33L, 4L),
        massive_read_graph_edges(copied, 33L, 4L))
    direct <- function(graph) massive_tsne_saved_direct_ids(graph, 30)
    expect_identical(massive_read_graph_edges(direct(sparse), 33L, 4L),
        massive_read_graph_edges(direct(copied), 33L, 4L))
    for (mode in c("fuzzy", "binary")) {
        a <- massive_umap_fuzzy_graph(sparse, file.path(root, mode),
            sort_method = "bucketed", graph_mode = mode)
        b <- massive_umap_fuzzy_graph(copied,
            file.path(root, paste0(mode, "b")),
            sort_method = "bucketed", graph_mode = mode)
        a <- massive_read_graph_edges(a, 1L, 100L)
        b <- massive_read_graph_edges(b, 1L, 100L)
        expect_identical(a, b)
        expect_true(any(a$from <= 34L & a$to > 34L & a$weight > 0))
    }
    directed <- massive_umap_memberships(sparse, checkpoint = TRUE)
    reference <- massive_umap_memberships(copied)
    global <- function(graph, name) massive_umap_fuzzy_graph(
        graph, file.path(root, name), sort_method = "global",
        checkpoint = TRUE, memory_limit = "128MB")
    expect_identical(
        massive_read_graph_edges(global(directed, "global"), 1L, 100L),
        massive_read_graph_edges(global(reference, "global-copy"), 1L, 100L))
    expect_identical(tools::md5sum(fixture$paths), before)
})

test_that("automatic repair preserves a graph without distinct anchors", {
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    x <- matrix(0, 34L, 2L)
    indices <- t(vapply(seq_len(34L), function(i)
        head(seq_len(34L)[-i], 30L), integer(30L)))
    nn <- list(indices = indices, distances = matrix(0, 34L, 30L))
    actual <- repair_embedding_neighbors_if_available(x, nn, 1L)
    expect_identical(actual$indices, nn$indices)
    expect_identical(actual$distances, nn$distances)
    expect_identical(actual$neighbor_repair$skip_reason,
        "insufficient_distinct_anchors")
    expect_error(repair_embedding_neighbors(x, nn),
        class = "faissr_duplicate_repair_insufficient_anchors")
})

test_that("sparse corrections belong to the graph they were built from", {
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    root <- tempfile("neighbor-repair-binding-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    saved <- neighbor_repair_saved_fixture(root)
    fixed <- repair_embedding_neighbors(saved$data, saved$graph, slots = 2L)
    expect_identical(embedding_graph_corrections(fixed),
        fixed$neighbor_corrections)
    dir.create(file.path(root, "other"))
    other <- neighbor_repair_saved_fixture(file.path(root, "other"),
        duplicates = FALSE)$graph
    other$neighbor_repair <- fixed$neighbor_repair
    other$neighbor_corrections <- fixed$neighbor_corrections
    expect_error(massive_read_graph_edges(other, 1L, 1L),
        "corrections do not match")
    direct <- massive_tsne_saved_direct_ids(other, 30)
    expect_error(massive_read_graph_edges(direct, 1L, 1L),
        "corrections do not match")
    fixed$neighbor_repair$slots <- 1L
    expect_error(embedding_graph_corrections(fixed),
        "Invalid embedding graph corrections")
})

test_that("resident neighbors can use matching features on disk", {
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    root <- tempfile("resident-neighbor-repair-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    saved <- neighbor_repair_saved_fixture(root)
    fixture <- neighbor_repair_fixture()
    from_file <- repair_embedding_neighbors(saved$data, fixture$nn, 2L)
    from_ram <- repair_embedding_neighbors(fixture$data, fixture$nn, 2L)
    expect_identical(from_file$indices, from_ram$indices)
    expect_equal(from_file$distances, from_ram$distances, tolerance = 1e-6)
    expect_identical(from_file$neighbor_repair, from_ram$neighbor_repair)
    expect_error(repair_embedding_neighbors(
        massive_matrix_rows(saved$data, 1L, 99L), fixture$nn),
        "matching feature matrix")
})

test_that("UMAP preserves corrections when adapting supplied neighbors", {
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    fixture <- neighbor_repair_fixture()
    fixed <- repair_embedding_neighbors(fixture$data, fixture$nn,
        slots = 2L, n.cores = 1L)
    for (mode in c("fuzzy", "binary")) {
        fit <- umap(fixture$data, nn = fixed, graph_mode = mode,
            backend = "cpu", n.cores = 1L, keep_knn = TRUE)
        expect_identical(fit$parameters$neighbor_repair, fixed$neighbor_repair)
        expect_identical(fit$knn$neighbor_repair, fixed$neighbor_repair)
        expect_identical(fit$knn$indices, fixed$indices)
    }
    narrowed <- validate_umap_supplied_knn(fixed, "cpu", 100L, 29L)
    expect_equal(narrowed$neighbor_repair$slots, 1L)
    expect_equal(narrowed$neighbor_repair$changed_rows, 34L)
    expect_identical(narrowed$indices[, 29L], fixed$indices[, 29L])
    trimmed <- validate_umap_supplied_knn(fixed, "cpu", 100L, 28L)
    expect_null(trimmed$neighbor_repair)
    expect_identical(trimmed$indices, fixture$nn$indices[, 1:28])
})

test_that("UMAP leaves unsupported supplied repair inputs usable", {
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    fixture <- neighbor_repair_fixture()
    zero <- fixture$nn
    zero$indices <- zero$indices - 1L
    non_euclidean <- fixture$nn
    attr(non_euclidean, "metric") <- "cosine"
    for (input in list(zero, non_euclidean)) {
        fit <- umap(fixture$data, nn = input, keep_knn = TRUE,
            backend = "cpu", n.cores = 1L)
        expect_identical(fit$knn$indices, input$indices)
        expect_null(fit$parameters$neighbor_repair)
        expect_true(all(is.finite(fit$layout)))
    }
})

test_that("UMAP neighbor repair accepts fractional byte budgets", {
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    available <- massive_macos_available_ram(c(
        "The system has 8589934592 (524288 pages).",
        "System-wide memory free percentage: 35%"))
    expect_gt(available, floor(available))
    testthat::local_mocked_bindings(
        massive_available_ram_bytes = function() available,
        .package = "fastEmbedR")
    fixture <- neighbor_repair_fixture()
    fit <- umap(fixture$data, nn = fixture$nn, keep_knn = TRUE,
        backend = "cpu", n.cores = 1L)
    expect_equal(fit$parameters$neighbor_repair$changed_rows, 34L)
    expect_identical(fit$knn$indices[, 1:29], fixture$nn$indices[, 1:29])
    expect_true(all(is.finite(fit$layout)))

    explicit <- repair_embedding_neighbors(fixture$data, fixture$nn,
        memory_limit = "0.1GB", n.cores = 1L)
    expect_identical(explicit$neighbor_repair, fit$knn$neighbor_repair)
})

test_that("resident t-SNE reuses the supplied float graph after repair", {
    skip_if_not_installed("float")
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    fixture <- neighbor_repair_fixture()
    nn <- fixture$nn
    nn$distances <- float::fl(nn$distances)
    nn$index_base <- 1L
    attr(nn, "backend") <- "test"
    settings <- list(backend = "cuda", devices = 0:1, n_components = 2L,
        perplexity = 30)
    state <- host_tsne_matrix_knn(float::fl(fixture$data), nn, 100L,
        30L, TRUE, "supplied", 1L, TRUE)
    expect_equal(state$input$neighbor_repair$changed_rows, 34L)
    for (g in c(1L, 2L, 4L, 8L)) {
        alt <- settings
        alt$devices <- seq_len(g) - 1L
        prepared <- tsne_matrix_fit_input(state, alt)
        raw <- resolve_host_tsne_knn(state$input, NULL, 30L, 30,
            "cuda", alt$devices, 2L)
        expect_s3_class(prepared, "fastEmbedR_tsne_prepared")
        expect_true(prepared$supplied_float)
        expect_identical(prepared$knn, raw$knn)
    }
    for (g in c(3L, 5L, 6L, 7L)) {
        alt <- settings
        alt$devices <- seq_len(g) - 1L
        expect_identical(tsne_matrix_fit_input(state, alt), state$input)
    }
    other <- state
    other$engine <- "cagra"
    expect_identical(tsne_matrix_fit_input(other, settings), state$input)
    for (alt in list(list(n_components = 3L), list(backend = "cpu"),
        list(backend = "metal"))) {
        changed <- utils::modifyList(settings, alt)
        expect_identical(tsne_matrix_fit_input(state, changed), state$input)
    }
    expect_equal(prepared$knn$indices[1L, 29:30], 35:36)
    expect_equal(float::dbl(nn$distances)[1L, 30L], 0)
    settings$perplexity <- 10
    expect_identical(tsne_matrix_fit_input(state, settings), state$input)
    settings$perplexity <- 30
    state$result$has_self <- TRUE
    expect_identical(tsne_matrix_fit_input(state, settings), state$input)
})

check_umap_upload <- function(args, nn, fixed) {
    expect_null(args[[1L]])
    expect_identical(args[[2L]], nn$indices)
    expect_identical(args[[3L]], nn$distances)
    patch <- args$neighbor_corrections
    expect_identical(patch$rows, as.double(1:34))
    expect_identical(dim(patch$idx), c(34L, 1L))
    expect_identical(dim(patch$dist), dim(patch$idx))
    replay <- embedding_neighbor_repair_matrix(nn, patch, 30L, Inf)
    expect_identical(replay$indices, fixed$indices)
    expect_identical(replay$distances, fixed$distances)
}

test_that("CUDA UMAP defers only fresh corrections for a private host KNN", {
    skip_if_not_installed("float")
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    previous <- options(memory_limit = "available")
    on.exit(options(previous))
    fixture <- neighbor_repair_fixture()
    nn <- fixture$nn
    nn$distances <- float::fl(nn$distances)
    nn$index_base <- 1L
    fixed <- repair_embedding_neighbors(fixture$data, nn, n.cores = 1L)
    # Arbitrary list fields must never become native corrections.
    nn$neighbor_corrections <- list(rows = 42)
    run <- function(keep = FALSE, devices = 0:1) {
        umap(fixture$data, nn = nn, keep_knn = keep, n.cores = 1L,
            devices = devices, backend = "cuda")
    }
    calls <- list()
    omit <- FALSE
    local_mocked_bindings(
        massive_nccl_available_cpp = function() TRUE,
        massive_auto_cuda_free = function(...) 2^30,
        run_umap_gpu_host_knn = function(indices, distances, ...) {
            expect_identical(indices, fixed$indices)
            expect_identical(distances, fixed$distances)
            stop("checked ordinary CUDA")
        },
        massive_validate_devices = function(devices, ...) devices,
        massive_cuda_device_uuids = function(devices) as.character(devices),
        umap_cuda_optimize_csr_multigpu_cpp = function(...) {
            args <- list(...)
            calls[[length(calls) + 1L]] <<- args
            route <- if (length(args[[11L]]) == 1L) "cuda_local" else
                "cuda_exchange"
            rows <- length(args$neighbor_corrections$rows)
            list(Y = float::fl(fixture$data), gpu_devices = args[[11L]],
                graph_build = list(routing = route, edges = 3000,
                    repair_upload_rows = if (omit) 0L else rows))
        }, .package = "fastEmbedR")
    sparse <- run()
    expect_null(sparse$knn)
    expect_identical(sparse$parameters$graph_build$repair_upload_rows, 34L)
    expect_identical(sparse$parameters$neighbor_repair, fixed$neighbor_repair)
    check_umap_upload(calls[[1L]], nn, fixed)
    kept <- run(TRUE)
    expect_identical(kept$knn$indices, fixed$indices)
    expect_identical(kept$knn$distances, fixed$distances)
    expect_null(calls[[2L]]$neighbor_corrections)
    one <- run(devices = 0L)
    expect_identical(one$parameters$graph_build$repair_upload_rows, 34L)
    check_umap_upload(calls[[3L]], nn, fixed)
    expect_error(run(devices = NULL), "checked ordinary CUDA")
    expect_length(calls, 3L)
    expect_error(fast_knn_umap_core(nn, backend = "cuda",
        neighbor_corrections = calls[[3L]]$neighbor_corrections),
        "require explicit CUDA devices")
    omit <- TRUE
    expect_error(run(devices = 0L), "did not apply all neighbor repairs")
    omit <- FALSE
    fixture <- neighbor_repair_fixture(FALSE)
    nn <- fixture$nn
    nn$distances <- float::fl(nn$distances)
    nn$index_base <- 1L
    nn$neighbor_corrections <- list(rows = 42)
    run(devices = 0L)
    expect_null(calls[[5L]]$neighbor_corrections)
})

test_that("a CUDA host CSR build receives the repaired host matrices", {
    skip_if_not_installed("float")
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    fixture <- neighbor_repair_fixture()
    nn <- fixture$nn
    nn$distances <- float::fl(nn$distances)
    nn$index_base <- 1L
    fixed <- repair_embedding_neighbors(fixture$data, nn, n.cores = 1L)
    local_mocked_bindings(
        massive_nccl_available_cpp = function() TRUE,
        massive_auto_cuda_free = function(...) 32 * 2^20,
        resident_umap_prepared = function(indices, ...) {
            expect_identical(indices$indices, fixed$indices)
            expect_identical(indices$distances, fixed$distances)
            stop("checked host CSR")
        }, .package = "fastEmbedR")
    for (devices in list(0L, 0:1)) {
        expect_error(umap(fixture$data, nn = nn, n.cores = 1L,
            backend = "cuda", devices = devices), "checked host CSR")
    }
})

mock_umap_screen <- function(patch, devices) {
    if (!length(patch$rows)) {
        patch$search_backend <- "none"
        return(patch)
    }
    patch$search_backend <- "cuda_screen_cpu_exact"
    patch$cuda <- list(devices = devices, workers = 2L, batches = 1L,
        rows = c(50, 50), tiles = c(1, 1), survivors = c(2, 0),
        h2d_bytes = c(404, 404), d2h_bytes = c(8, 8), device_limit = 0)
    patch
}

test_that("UMAP requests CUDA repair only on eligible supplied graphs", {
    skip_if_not_installed("float")
    old <- options(memory_limit = "available", n.cores = 2L)
    on.exit(options(old))
    z <- neighbor_repair_fixture()
    x <- float::fl(z$data)
    graph <- z$nn
    graph$distances <- float::fl(graph$distances)
    state <- validate_umap_request("cuda", "fuzzy", 2L, NULL, FALSE)
    local_mocked_bindings(massive_cuda_device_count_cpp = function() 2L,
        massive_nccl_available_cpp = function() TRUE, .package = "fastEmbedR")
    pick <- function(nn = graph, input = x, devices = 1:0, ...) {
        cfg <- utils::modifyList(state, list(...))
        umap_pending_repair(input, nn, graph, cfg, devices)$devices
    }
    expect_identical(pick(), 1:0)
    expect_error(pick(devices = c(1L, 1L)), "distinct")
    expect_error(pick(devices = c(0L, 2L)), "distinct")
    expect_null(pick(NULL))
    expect_null(pick(devices = 0L))
    expect_null(pick(input = z$data))
    expect_null(pick(n_threads = 1L))
    expect_null(pick(backend = "cpu"))
    expect_null(pick(graph_mode = "binary"))
    expect_null(pick(n_components = 3L))
    expect_null(pick(keep_knn = TRUE))
    expect_null(pick(structure(graph, neighbor_repair = list())))
    graph$neighbor_corrections <- list()
    expect_null(pick())
    graph$neighbor_corrections <- NULL
    options(memory_limit = list(ram = "8GB", vram = "4GB"))
    expect_null(pick())
})

test_that("resident UMAP checks device evidence and keeps CPU repair strict", {
    patch <- list(rows = c(1, 2), idx = matrix(c(3, 4)), dist = matrix(1, 2),
        scanned_zero_rows = 2, search_passes = 1L, groups = 2)
    gpu <- mock_umap_screen(patch, 1:0)
    check <- function(p, devices = 1:0)
        checked_repair(p, list(n = 100L), 1L, 2L, devices, TRUE)
    expect_identical(check(gpu)$cuda, gpu$cuda)
    expect_error(check(gpu, NULL), "metadata")
    expect_error(check(gpu, 0:1), "provenance")
    bad <- gpu
    bad$cuda$rows <- c(49, 51)
    expect_error(check(bad), "provenance")
    bad <- gpu
    bad$cuda <- NULL
    expect_error(check(bad), "provenance")
    bad$search_backend <- "cpu_exact"
    expect_error(check(bad), "provenance")
    expect_identical(check(bad, NULL)$search_backend, "cpu_exact")
    bad$search_passes <- 2L
    expect_error(check(bad, NULL), "metadata")
    gpu$search_passes <- 2L
    expect_error(check(gpu), "provenance")
    gpu$cuda$batches <- 2L
    gpu$cuda$tiles <- c(2, 2)
    expect_equal(check(gpu)$search_passes, 2)
    gpu$search_passes <- 3L
    expect_error(check(gpu), "counts")
    empty <- list(rows = numeric(), idx = matrix(numeric(), 0, 1),
        dist = matrix(numeric(), 0, 1), groups = 0, scanned_zero_rows = 0,
        search_passes = 0L, search_backend = "none")
    expect_identical(check(empty)$search_backend, "none")
    expect_error(check(empty, NULL), "metadata")
    empty$cuda <- gpu$cuda
    expect_error(check(empty), "without groups")
})

test_that("CUDA host repair passes the validated one-slot patch to UMAP", {
    skip_if_not_installed("float")
    provider <- get0("faissr_duplicate_graph_repairs", asNamespace("faissR"))
    skip_if_not(is.function(provider))
    old <- options(memory_limit = "available")
    on.exit(options(old))
    z <- neighbor_repair_fixture()
    x <- float::fl(z$data)
    nn <- z$nn
    nn$index_base <- 1L
    nn$distances <- float::fl(nn$distances)
    fixed <- repair_embedding_neighbors(x, nn, n.cores = 1L)
    mock <- function(data, ids, d, slots, memory_limit, k, workers, devices) {
        expect_identical(devices, 1:0)
        expect_identical(slots, 1L)
        expect_identical(workers, 2L)
        patch <- provider(data, ids, d, slots, memory_limit, k, workers)
        mock_umap_screen(patch, devices)
    }
    local_mocked_bindings(faissr_duplicate_graph_repairs = mock,
        .package = "faissR")
    local_mocked_bindings(massive_nccl_available_cpp = function() TRUE,
        massive_cuda_device_count_cpp = function() 2L,
        resident_umap_build_cuda = function(...) TRUE,
        massive_cuda_device_uuids = function(...) c("B", "A"),
        umap_cuda_optimize_csr_multigpu_cpp = function(...) {
            check_umap_upload(list(...), nn, fixed)
            list(Y = x, gpu_devices = 1:0, graph_build = list(
                routing = "cuda_exchange", edges = 3000,
                repair_upload_rows = 34L))
        }, .package = "fastEmbedR")
    fit <- umap(x, nn = nn, keep_knn = FALSE, n.cores = 2L,
        devices = 1:0, backend = "cuda")
    info <- fit$parameters$neighbor_repair
    expect_identical(info$search_backend, "cuda_screen_cpu_exact")
    expect_identical(info$cuda$devices, 1:0)
    expect_null(fit$knn)
})

test_that("two CUDA devices match materialized one-slot UMAP corrections", {
    skip_on_cran()
    skip_if_not_installed("float")
    skip_if_not(massive_nccl_available_cpp())
    skip_if(massive_cuda_device_count_cpp() < 2L)
    old <- options(memory_limit = "available")
    on.exit(options(old))
    z <- neighbor_repair_fixture()
    x <- float::fl(z$data)
    nn <- z$nn
    nn$index_base <- 1L
    nn$distances <- float::fl(nn$distances)
    fit <- function(graph) umap(x, nn = graph, n.cores = 2L,
        backend = "cuda", devices = 1:0, keep_knn = FALSE, seed = 42L)
    ref <- fit(repair_embedding_neighbors(x, nn, n.cores = 1L))
    out <- fit(nn)
    info <- out$parameters$neighbor_repair
    expect_identical(info$search_backend, "cuda_screen_cpu_exact")
    expect_identical(info$cuda$devices, 1:0)
    expect_identical(info$changed_rows, 34L)
    expect_identical(float::dbl(out$layout), float::dbl(ref$layout))
})

test_that("automatic CUDA repair skips graphs with no valid anchor", {
    skip_if_not_installed("float")
    x <- float::fl(matrix(0, 34L, 2L))
    ids <- t(vapply(seq_len(34L), function(i)
        head(seq_len(34L)[-i], 30L), integer(30L)))
    graph <- list(indices = ids, distances = float::fl(matrix(0, 34L, 30L)))
    pending <- new.env(parent = emptyenv())
    pending$devices <- 1:0
    reject <- function(..., devices) {
        expect_identical(devices, 1:0)
        stop(errorCondition("insufficient anchors",
            class = "faissr_duplicate_repair_insufficient_anchors",
            search = list(groups = 1, scanned_zero_rows = 34,
                search_passes = 1L, search_backend = "cuda_screen_cpu_exact")))
    }
    local_mocked_bindings(faissr_duplicate_graph_repairs = reject,
        .package = "faissR")
    g <- repair_embedding_neighbors_if_available(x, graph, 1L,
        n.cores = 2L, pending = pending)
    expect_identical(g$indices, ids)
    expect_identical(g$distances, graph$distances)
    expect_null(pending$patch)
    expect_identical(g$neighbor_repair$search_backend, "cuda_screen_cpu_exact")
    expect_identical(g$neighbor_repair$search_passes, 1L)
    expect_silent(validate_embedding_neighbor_repair_metadata(
        g$neighbor_repair, 34L))
})

test_that("multi-GPU UMAP rejects a CPU-only repair interface", {
    skip_if_not_installed("float")
    z <- neighbor_repair_fixture()
    x <- float::fl(z$data)
    nn <- z$nn
    nn$distances <- float::fl(nn$distances)
    nn$index_base <- 1L
    pending <- new.env(parent = emptyenv())
    pending$devices <- 1:0
    old <- function(data, ids, d, slots, memory_limit, k, workers) {
        stop("Called stale provider")
    }
    local_mocked_bindings(faissr_duplicate_graph_repairs = old,
        .package = "faissR")
    run <- function(plan)
        repair_embedding_neighbors_if_available(x, nn, 1L,
            n.cores = 2L, pending = plan)
    expect_error(run(pending), "faissR build with CUDA graph repair")
    expect_error(run(NULL), "Called stale provider")
    with_mocked_bindings({
        expect_error(run(pending), "faissR build with CUDA graph repair")
        expect_identical(run(NULL), nn)
    }, faissr_duplicate_graph_repairs = NULL, .package = "faissR")
})

check_tsne_deferred <- function(args, nn, fixed) {
    patch <- args$neighbor_corrections
    expect_identical(args[[1L]], nn$indices)
    expect_identical(args[[2L]], nn$distances)
    expect_identical(patch$rows, 1:34)
    expect_identical(patch$ids, fixed$indices[1:34, 29:30])
    expected <- float::dbl(fixed$distances)[1:34, 29:30]
    expect_identical(float::dbl(float::fl(patch$distances)), expected)
}

test_that("only private uniform CUDA t-SNE fits defer two-slot edits", {
    skip_if_not_installed("float")
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    f <- neighbor_repair_fixture()
    x <- float::fl(f$data)
    nn <- f$nn
    nn$distances <- float::fl(nn$distances)
    nn$index_base <- 1L
    nn$measured_recall <- 1
    nn$neighbor_corrections <- list(rows = 42L)
    init <- matrix(seq_len(200L) / 1e4, 100L)
    reference <- repair_embedding_neighbors(x, nn, 2L)
    captured <- list()
    omit <- FALSE
    local_mocked_bindings(
        embedding_cuda_available_cpp = function() TRUE,
        cuda_opentsne_native_available = function() TRUE,
        massive_validate_devices = function(devices, ...) devices,
        massive_cuda_device_cpp = function() 0L,
        massive_cuda_select_cpp = function(device) device,
        massive_cuda_device_uuids = function(devices) as.character(devices),
        knn_tsne_opentsne_cuda_multigpu_cpp = function(...) {
            args <- list(...)
            captured[[length(captured) + 1L]] <<- args
            rows <- length(args$neighbor_corrections$rows)
            list(Y = args[[3L]], gpu_devices = args[[17L]], n_threads = 1L,
                optimizer = "cuda_resident_coordinated_nccl",
                repulsion = "fft_grid", precision = "float32",
                repair_upload_rows = if (omit) 0L else rows)
        }, .package = "fastEmbedR")
    run <- function(keep = FALSE, p = 30) tsne(x, nn = nn, Y_init = init,
        perplexity = p, affinity_k = 30, backend = "cuda", devices = 0:1,
        n.cores = 1L, keep_knn = keep)
    fit <- run()
    expect_identical(fit$parameters$repair_upload_rows, 34L)
    expect_null(fit$parameters$knn_input_provenance$measured_recall)
    expect_null(fit$knn)
    check_tsne_deferred(captured[[1L]], nn, reference)
    expect_identical(run(TRUE)$knn$indices, reference$indices)
    expect_null(captured[[2L]]$neighbor_corrections)
    expect_identical(run(p = 10)$parameters$repair_upload_rows, 0L)
    expect_null(captured[[3L]]$neighbor_corrections)
    omit <- TRUE
    expect_error(run(), "did not apply all corrected rows")
})

test_that("partial self IDs materialize both CUDA t-SNE repair slots", {
    skip_if_not_installed("float")
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    f <- neighbor_repair_fixture()
    x <- float::fl(f$data)
    nn <- f$nn
    nn$indices[35L, 1L] <- 35L
    nn$distances[35L, 1L] <- 0
    nn$distances <- float::fl(nn$distances)
    nn$index_base <- 1L
    original <- nn
    expected <- repair_embedding_neighbors(x, nn, 2L, n.cores = 1L)
    for (devices in list(NULL, 0L, 1:0)) {
        settings <- list(backend = "cuda", n_components = 2L, devices = devices,
            keep_knn = FALSE, Y_init = matrix(0, 100L, 2L))
        plan <- tsne_pending_repair(nn, settings,
            list(n_neighbors = 30L, perplexity = 30), x)
        expect_false(plan$materialize)
        state <- host_tsne_matrix_knn(x, nn, 100L, 30L, FALSE,
            "supplied", 1L, TRUE, plan)
        expect_true(plan$materialize)
        expect_null(plan$patch)
        expect_identical(state$result$indices, expected$indices)
        expect_identical(state$result$distances, expected$distances)
        expect_equal(state$input$neighbor_repair$changed_rows, 34L)
        expect_identical(nn, original)
    }
})

test_that("single CUDA t-SNE uploads only fresh duplicate-row repairs", {
    skip_if_not_installed("float")
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    f <- neighbor_repair_fixture()
    x <- float::fl(f$data)
    nn <- f$nn
    nn$distances <- float::fl(nn$distances)
    nn$index_base <- 1L
    ref <- repair_embedding_neighbors(x, nn, 2L, n.cores = 1L)
    captured <- NULL
    omit <- FALSE
    local_mocked_bindings(
        embedding_cuda_available_cpp = function() TRUE,
        cuda_opentsne_native_available = function() TRUE,
        knn_tsne_opentsne_cuda_float_cpp = function(...) {
            args <- list(...)
            captured <<- args
            rows <- length(args$neighbor_corrections$rows)
            list(Y = args[[3L]], n_threads = 1L,
                optimizer = "opentsne_fitsne_fft_grid_native_cuda",
                repulsion = "fft_grid_cuda_cufft", precision = "float32",
                repair_upload_rows = if (omit) 0L else rows)
        }, .package = "fastEmbedR")
    run <- function(graph = nn, keep = FALSE) tsne(x, nn = graph,
        Y_init = matrix(seq_len(200L) / 1e4, 100L), perplexity = 30,
        affinity_k = 30, backend = "cuda", n.cores = 1L, keep_knn = keep)
    fit <- run()
    expect_identical(fit$parameters$repair_upload_rows, 34L)
    expect_null(fit$knn)
    check_tsne_deferred(captured, nn, ref)
    expect_identical(run(keep = TRUE)$knn$indices, ref$indices)
    expect_null(captured$neighbor_corrections)
    expect_identical(run(ref)$parameters$repair_upload_rows, 0L)
    expect_identical(captured[[1L]], ref$indices)
    expect_null(captured$neighbor_corrections)
    omit <- TRUE
    expect_error(run(), "did not apply all corrected rows")
})

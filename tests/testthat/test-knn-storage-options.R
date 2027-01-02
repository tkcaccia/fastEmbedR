test_that("file-backed KNN uses the public route and session budget", {
    x <- matrix(c(0, 0, 1, 0, 0, 2, 3, 0, 3, 3, 4, 4), ncol = 2L,
        byrow = TRUE)
    path <- tempfile(fileext = ".f32")
    directory <- tempfile()
    dir.create(directory)
    on.exit(unlink(c(path, directory), recursive = TRUE))
    con <- file(path, "wb")
    writeBin(as.numeric(t(x)), con, size = 4L, endian = "little")
    close(con)
    input <- massive_matrix(path, nrow = nrow(x), ncol = ncol(x))
    previous <- options(backend = "cpu", storage = "file_backed",
        memory_limit = "128MB")
    on.exit(options(previous), add = TRUE)
    graph <- precompute_knn(input, k = 2L,
        output = file.path(directory, "knn"),
        checkpoint = TRUE, checkpoint_every = 1L,
        audit_rows = 3L)
    expect_s3_class(graph, "fastEmbedR_massive_graph")
    expect_equal(graph$n_vertices, nrow(x))
    expect_equal(graph$k, 2L)
    expect_true(isTRUE(graph$exact))
    expect_true(isTRUE(graph$checkpoint))
    expect_identical(graph$checkpoint_every, 1L)
    expect_true(isTRUE(graph$recall_audited))
    expect_identical(graph$audit_rows, 3L)
    expect_equal(graph$observed_recall, 1)
    expect_true(isTRUE(graph$sample_target_met))
    expect_true(file.exists(file.path(directory, "knn.indices.u32")))
    expect_true(file.exists(file.path(directory, "knn.distances.f32")))
    indices <- matrix(readBin(graph$indices_path, integer(),
        n = nrow(x) * 2L, size = 4L, endian = "little"),
        nrow = nrow(x), byrow = TRUE)
    distances <- matrix(readBin(graph$values_path, numeric(),
        n = nrow(x) * 2L, size = 4L, endian = "little"),
        nrow = nrow(x), byrow = TRUE)
    for (row in seq_len(nrow(x))) {
        exact <- sqrt(rowSums(sweep(x, 2L, x[row, ], "-")^2))
        exact[[row]] <- Inf
        expected <- order(exact)[seq_len(2L)]
        expect_equal(indices[row, ], expected)
        expect_equal(distances[row, ], exact[expected], tolerance = 1e-5)
    }
})

test_that("exact file-backed KNN records recall tier without retuning", {
    x <- matrix(seq_len(24) / 7, ncol = 3L)
    directory <- tempfile("knn-tiers-")
    dir.create(directory)
    on.exit(unlink(directory, recursive = TRUE), add = TRUE)
    path <- file.path(directory, "input.f32")
    writeBin(as.numeric(t(x)), path, size = 4L, endian = "little")
    source <- massive_matrix(path, nrow(x), ncol(x))
    old_options <- options(fastEmbedR.target_recall = 0.90)
    on.exit(options(old_options), add = TRUE)
    option <- precompute_knn(source, 2L, backend = "cpu",
        output = file.path(directory, "option"))
    explicit <- precompute_knn(source, 2L, backend = "cpu",
        target_recall = 0.95, output = file.path(directory, "explicit"))
    default <- precompute_knn(source, 2L, backend = "cpu",
        target_recall = 0.99, output = file.path(directory, "default"))
    expect_identical(option$target_recall, 0.90)
    expect_identical(explicit$target_recall, 0.95)
    expect_identical(default$target_recall, 0.99)
    expect_true(all(vapply(list(option, explicit, default),
        function(graph) isTRUE(graph$exact), logical(1L))))
    expect_equal(massive_read_graph_edges(option, 1L, nrow(x)),
        massive_read_graph_edges(explicit, 1L, nrow(x)))
    expect_equal(massive_read_graph_edges(option, 1L, nrow(x)),
        massive_read_graph_edges(default, 1L, nrow(x)))
    expect_error(precompute_knn(source, 2L, backend = "cpu",
        target_recall = 0.97,
        output = file.path(directory, "invalid")), "target_recall")
    expect_error(precompute_knn(source, 2L, backend = "cpu",
        audit_rows = 1.5,
        output = file.path(directory, "invalid-audit")), "audit_rows")
    expect_false(file.exists(file.path(directory, "invalid.indices.u32")))
    expect_false(file.exists(file.path(directory,
        "invalid-audit.indices.u32")))
})

test_that("file-backed exact checkpoint locks the requested tier", {
    x <- matrix(seq_len(18) / 5, ncol = 3L)
    directory <- tempfile("knn-tier-checkpoint-")
    dir.create(directory)
    on.exit(unlink(directory, recursive = TRUE), add = TRUE)
    path <- file.path(directory, "input.f32")
    writeBin(as.numeric(t(x)), path, size = 4L, endian = "little")
    source <- massive_matrix(path, nrow(x), ncol(x))
    resources <- fastEmbedR:::massive_full_knn_resources(
        source, 2L, 2L, 3L, "256MB")
    output <- file.path(directory, "graph")
    paths <- fastEmbedR:::massive_knn_paths(output,
        resources$output_bytes)
    setup <- list(output = output, paths = paths, k = 2L,
        workers = 1L, resources = resources, checkpoint_every = 1L,
        method = "exact", backend_used = "faiss_cpu_stream_exact",
        exact = TRUE, target_recall = 0.90)
    fastEmbedR:::massive_full_knn_checkpoint(source, setup, FALSE)
    setup$target_recall <- 0.95
    expect_error(fastEmbedR:::massive_full_knn_checkpoint(
        source, setup, TRUE), "checkpoint")
})

test_that("public file-backed KNN resumes after a committed block", {
    skip_on_os("windows")
    set.seed(481L)
    x <- matrix(rnorm(300L * 4L), ncol = 4L)
    work <- tempfile("knn-resume-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    path <- file.path(work, "input.f32")
    writeBin(as.numeric(t(x)), path, size = 4L,
        endian = "little")
    source <- massive_matrix(path, nrow(x), ncol(x))
    output <- file.path(work, "graph")
    native <- fastEmbedR:::faissr_matrix_knn_batch_cpp
    calls <- 0L
    expect_error(testthat::with_mocked_bindings(
        precompute_knn(source, k = 3L, backend = "cpu",
            output = output, memory_limit = "256MB",
            checkpoint = TRUE, checkpoint_every = 1L),
        faissr_matrix_knn_batch_cpp = function(...) {
            calls <<- calls + 1L
            if (calls == 2L) stop("injected interruption")
            native(...)
        }, .package = "fastEmbedR"), "injected interruption")
    expect_true(file.exists(paste0(output, ".checkpoint.rds")))
    resumed <- precompute_knn(source, k = 3L, backend = "cpu",
        output = output, memory_limit = "256MB", checkpoint = TRUE,
        resume = TRUE, checkpoint_every = 1L)
    expect_true(isTRUE(resumed$resumed))
    expected <- precompute_knn(source, k = 3L, backend = "cpu",
        output = file.path(work, "expected"), memory_limit = "256MB")
    expect_equal(fastEmbedR:::massive_read_graph_edges(
        resumed, 1L, nrow(x)),
        fastEmbedR:::massive_read_graph_edges(
            expected, 1L, nrow(x)))
})

test_that("storage options fail before hidden conversion", {
    x <- matrix(seq_len(24), ncol = 3L)
    previous <- options(storage = "file_backed")
    on.exit(options(previous))
    expect_error(precompute_knn(x, k = 2L, backend = "cpu"),
        "not silently written to disk")
    expect_error(pca(x, backend = "cpu"),
        "not silently written to disk")
    expect_error(tsne(x, backend = "cpu"),
        "not silently written to disk")
    expect_error(umap(x, backend = "cpu"),
        "not silently written to disk")
    expect_error(graph_cluster(x, backend = "cpu"),
        "not silently written to disk")
    resident <- precompute_knn(x, k = 2L, backend = "cpu",
        storage = "resident")
    expect_s3_class(resident, "fastEmbedR_knn")
    expect_error(precompute_knn(x, k = 2L, backend = "cpu",
        storage = "resident", audit_rows = 2L), "file-backed input")
    expect_error(pca(x, storage = "typo"), "Storage must")
    expect_error(tsne(x, storage = "typo"), "Storage must")
    expect_error(umap(x, storage = "typo"), "Storage must")
    expect_error(graph_cluster(x, storage = "typo"), "Storage must")
    options(storage = "auto")
    expect_error(precompute_knn(x, k = 2L, backend = "cpu",
        output = tempfile()), "File-backed KNN controls")
    expect_error(precompute_knn(x, k = 2L, backend = "cpu",
        checkpoint = TRUE), "File-backed KNN controls")
    expect_error(precompute_knn(x, k = 2L, backend = "cpu",
        storage = "typo"), "Storage must")
})

test_that("file-backed KNN requires output and supported metric", {
    x <- matrix(seq_len(24), ncol = 3L)
    path <- tempfile(fileext = ".f32")
    on.exit(unlink(path))
    con <- file(path, "wb")
    writeBin(as.numeric(t(x)), con, size = 4L, endian = "little")
    close(con)
    input <- massive_matrix(path, nrow = nrow(x), ncol = ncol(x))
    expect_error(precompute_knn(input, k = 2L, backend = "cpu"),
        "requires a new `output`")
    expect_error(precompute_knn(input, k = 2L, backend = "cpu",
        output = tempfile(), metric = "cosine"), "Euclidean")
    expect_error(knn_graph(input, k = 2L), "Use precompute_knn")
    graph <- structure(list(), class = "fastEmbedR_massive_graph")
    expect_error(precompute_knn(graph, output = tempfile()),
        "needs a data matrix")
    previous <- options(memory_limit = "invalid")
    on.exit(options(previous), add = TRUE)
    expect_error(precompute_knn(input, k = 2L, backend = "cpu",
        output = tempfile()), "memory_limit")
})

test_that("file-backed KNN routing respects work and session options", {
    testthat::with_mocked_bindings({
    previous <- options(n.cores = 1L, storage = "file_backed",
        memory_limit = "128MB")
    on.exit(options(previous))
    source <- function(rows, columns) structure(
        list(format = "f32", nrow = rows, ncol = columns),
        class = "fastEmbedR_massive_matrix")
    small <- precompute_knn(source(1000, 10), k = 30L,
        backend = "cpu", output = "small")
    expect_identical(small$method, "exact")
    expect_identical(small$memory_limit, "128MB")
    expect_identical(small$n.cores, 1L)
    resumed <- precompute_knn(source(1000, 10), k = 30L,
        backend = "cpu", output = "resume", checkpoint = TRUE,
        resume = TRUE, checkpoint_every = 2L)
    expect_true(resumed$checkpoint)
    expect_true(resumed$resume)
    expect_identical(resumed$checkpoint_every, 2L)
    expect_identical(precompute_knn(source(6000, 10), k = 30L,
        backend = "cpu", output = "large")$method, "hnsw_sharded")
    expect_identical(precompute_knn(source(2000, 50000), k = 30L,
        backend = "cpu", output = "wide")$method, "hnsw_sharded")
    expect_identical(precompute_knn(source(200000, 32), k = 30L,
        backend = "cuda", output = "cuda")$method, "ivf_sharded")
    expect_identical(precompute_knn(source(1000, 10), k = 2L,
        backend = "metal", output = "metal")$method, "exact")
    }, massive_full_knn_graph = function(...) list(...),
        .package = "fastEmbedR")
})

test_that("explicit storage rejects conflicting legacy modes early", {
    x <- matrix(seq_len(24), ncol = 3L)
    source <- structure(list(format = "f32", nrow = 8L, ncol = 3L),
        class = "fastEmbedR_massive_matrix")
    expect_error(pca(x, storage = "resident", massive = "auto"),
        "Resident storage")
    expect_error(tsne(x, storage = "resident", massive = "landmark"),
        "Resident storage")
    expect_error(umap(x, storage = "resident", massive = "landmark"),
        "Resident storage")
    expect_error(pca(source, massive = "off"), "file-backed input")
    expect_error(tsne(source, massive = "off"), "file-backed input")
    expect_error(umap(source, massive = "off"), "file-backed input")
})

test_that("file-backed clustering cannot auto-materialize", {
    testthat::with_mocked_bindings({
    source <- structure(list(format = "f32", nrow = 100L, ncol = 3L),
        class = "fastEmbedR_massive_matrix")
    graph <- structure(list(n_vertices = 100L),
        class = "fastEmbedR_massive_graph")
    expect_error(graph_cluster(source, storage = "file_backed"),
        "needs a prepared graph")
    fit <- graph_cluster(source, storage = "file_backed",
        landmarks = 30L, output = "unused")
    expect_identical(fit$massive, "landmark")
    full <- graph_cluster(graph, storage = "file_backed")
    expect_identical(full$massive, "out_of_core_graph")
    previous <- options(storage = "file_backed")
    on.exit(options(previous))
    expect_error(graph_cluster(source), "needs a prepared graph")
    }, massive_cluster = function(...) list(...),
        .package = "fastEmbedR")
})
test_that("file-backed CPU dispatch forwards approximate recall tier", {
    observed <- new.env(parent = emptyenv())
    source <- list(nrow = 5001L, ncol = 2L)
    testthat::local_mocked_bindings(
        massive_full_knn_graph = function(data, k, output, backend,
                n.cores, memory_limit, method, devices, checkpoint,
                resume, checkpoint_every, target_recall, audit_rows) {
            observed$method <- method
            observed$target_recall <- target_recall
            observed$audit_rows <- audit_rows
            list(method = method, target_recall = target_recall,
                audit_rows = audit_rows)
        }, .package = "fastEmbedR")
    result <- fastEmbedR:::precompute_knn_backed(source, 5L,
        "euclidean", "cpu", 1L, tempfile(), "256MB", NULL,
        FALSE, FALSE, 100L, 0.95, 7L)
    expect_identical(observed$method, "hnsw_sharded")
    expect_identical(observed$target_recall, 0.95)
    expect_identical(observed$audit_rows, 7L)
    expect_identical(result$target_recall, 0.95)
})

test_that("omitted working budgets use detected RAM and VRAM", {
    local_mocked_bindings(massive_available_ram_bytes = function() 24 * 2^30,
        .package = "fastEmbedR")
    old <- options(memory_limit = NULL)
    on.exit(options(old), add = TRUE)
    expect_equal(massive_memory_bytes(fastembedr_memory_option()), 24 * 2^30)
    expect_equal(massive_auto_memory_limit("available"), 24 * 2^30)
    info <- list(free_bytes = 16 * 2^30, device = 0L)
    expect_equal(massive_cuda_knn_budget(info, "available"), 16 * 2^30)
    expect_identical(fastembedr_device_memory_limit("available"), Inf)
    options(memory_limit = "4GB")
    expect_equal(massive_auto_memory_limit(fastembedr_memory_option()),
        4 * 2^30)
    expect_equal(fastembedr_device_memory_limit(fastembedr_memory_option()),
        4 * 2^30)
})

test_that("CUDA landmark KNN respects one limit or separate budgets", {
    plan <- function(limit) {
        massive_knn_cuda_resources(list(chunk_rows = 1024L),
            list(nrow = 100000L, ncol = 96L), 30L, "ivf",
            list(free_bytes = 16 * 2^30, device = 0L), limit)
    }
    expect_equal(plan("4GB")$vram_budget_bytes, 4 * 2^30)
    expect_identical(plan("4GB"), plan(4 * 2^30))
    split <- list(ram = "4GB", vram = "2GB")
    expect_equal(plan(split)$vram_budget_bytes, 2 * 2^30)
    expect_equal(plan("32GB")$vram_budget_bytes, 16 * 2^30)
    expect_error(plan("128MB"), "free-VRAM")
})

test_that("KNN splits host RAM and preserves each CUDA device budget", {
    local_mocked_bindings(massive_available_ram_bytes = function() 24 * 2^30,
        .package = "fastEmbedR")
    info <- list(free_bytes = 20 * 2^30, device = 0L)
    for (count in c(1L, 2L, 4L, 8L)) {
        limits <- function(budget) {
            worker <- massive_knn_device_worker_limit(budget,
                seq_len(count) - 1L)
            c(massive_memory_bytes(worker),
                massive_cuda_knn_budget(info, worker)) / 2^30
        }
        expect_equal(limits("available"), c(24 / count, 20))
        expect_equal(limits("16GB"), c(16 / count, 16))
        expect_identical(limits("16GB"),
            limits(list(ram = "16GB", vram = "16GB")))
        expect_equal(limits(list(ram = "16GB", vram = "6GB")),
            c(16 / count, 6))
    }
})

write_width_pipeline_knn <- function(prefix, rows, k, wide) {
    ids <- as.integer((rep(seq_len(rows) - 1, each = k) +
        rep(seq_len(k), rows)) %% rows + 1)
    suffix <- if (wide) ".indices.u64" else ".indices.u32"
    if (wide) ids <- as.vector(rbind(ids, 0L))
    writeBin(ids, paste0(prefix, suffix), size = 4L, endian = "little")
    writeBin(rep(seq_len(k) + 0.25, rows),
        paste0(prefix, ".distances.f32"), size = 4L, endian = "little")
    massive_knn_graph(prefix, rows, k)
}

test_that("one-call UMAP replays native wide memberships into sorting", {
    work <- tempfile("wide-umap-native-pipeline-")
    dir.create(work)
    work <- normalizePath(work, mustWork = TRUE)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    input <- file.path(work, "input.f32")
    output <- file.path(work, "fit.f32")
    prefix <- file.path(work, "fit.knn")
    wide <- paste0(prefix, ".indices.u64")
    weight <- paste0(prefix, ".weights.f32")
    rows <- 29L
    writeBin(as.numeric(seq_len(rows * 3L)), input, size = 4L,
        endian = "little")
    data <- massive_matrix(input, rows, 3L)
    control <- massive_umap_memberships(write_width_pipeline_knn(
        file.path(work, "control"), rows, 3L, FALSE))
    read_weights <- function(path) readBin(path, raw(), n = 12L * rows)
    built <- c(knn = 0L, membership = 0L, sort = 0L)
    membership <- massive_umap_memberships
    local_mocked_bindings(
        precompute_knn = function(data, k, ..., output) {
            built[["knn"]] <<- built[["knn"]] + 1L
            write_width_pipeline_knn(output, data$nrow, k, TRUE)
        },
        massive_umap_memberships = function(...) {
            built[["membership"]] <<- built[["membership"]] + 1L
            membership(...)
        },
        massive_umap_fuzzy_graph = function(x, ...) {
            built[["sort"]] <<- built[["sort"]] + 1L
            expect_identical(x$indices_path, wide)
            expect_identical(x$index_dtype, "uint64")
            expect_identical(read_weights(x$values_path),
                read_weights(control$values_path))
            stop("stop after native membership before global sort")
        }, .package = "fastEmbedR")
    run <- function(resume) umap(data, n_neighbors = 3L,
        backend = "cpu", n.cores = 1L, storage = "file_backed",
        output = output, memory_limit = "512MB", checkpoint = TRUE,
        resume = resume, seed = 17L)
    marker <- "stop after native membership before global sort"
    expect_error(run(FALSE), marker)
    state <- readRDS(file.path(work, "fit.pipeline.rds"))
    canonical <- function(paths) normalizePath(paths, winslash = "/",
        mustWork = TRUE)
    expect_identical(state$stages$knn$identity$paths,
        canonical(c(wide, paste0(prefix, ".distances.f32"))))
    expect_identical(state$stages$membership$identity$paths,
        canonical(c(wide, weight)))
    narrow <- paste0(prefix, ".indices.u32")
    expect_true(file.create(narrow))
    expect_error(run(TRUE), marker)
    expect_identical(built, c(knn = 1L, membership = 1L, sort = 2L))
    expect_true(file.exists(narrow))
})

test_that("one-call t-SNE sorts legacy uint64 KNN into canonical affinities", {
    work <- tempfile("wide-tsne-native-pipeline-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    input <- file.path(work, "input.f32")
    initializer <- file.path(work, "initial.f32")
    rows <- 29L
    writeBin(sin(seq_len(rows * 3L)), input, size = 4L,
        endian = "little")
    writeBin(sin(seq_len(rows * 2L)) / 1000, initializer, size = 4L,
        endian = "little")
    data <- massive_matrix(input, rows, 3L)
    init <- massive_matrix(initializer, rows, 2L)
    local_mocked_bindings(precompute_knn =
        function(data, k, ..., output) write_width_pipeline_knn(
            output, data$nrow, k, wide = !endsWith(output, "narrow.knn")),
        .package = "fastEmbedR")
    run <- function(label, keep, checkpoint = FALSE) tsne(data,
        perplexity = 2, affinity_k = 4L, Y_init = init, backend = "cpu",
        n.cores = 1L, storage = "file_backed", output = file.path(work,
            paste0(label, ".f32")), early_exaggeration_iter = 2L,
        n_iter = 4L, learning_rate = 1, memory_limit = "1GB",
        seed = 17L, keep_knn = keep, checkpoint = checkpoint)
    retained <- run("retained", TRUE)
    released <- run("released", FALSE)
    narrow <- run("narrow", TRUE, checkpoint = TRUE)
    expect_identical(released$pipeline$graph$sort_method, "global")
    expect_identical(retained$pipeline$neighbors$index_dtype, "uint64")
    expect_equal(file.size(file.path(work, "retained.knn.indices.u64")),
        rows * 4L * 8L)
    affinity <- released$pipeline$graph
    expect_identical(affinity$index_dtype, "uint32")
    expect_equal(file.size(affinity$indices_path), 4 * affinity$n_edges)
    expect_identical(retained$pipeline$graph$index_dtype, affinity$index_dtype)
    expect_false(any(file.exists(file.path(work,
        c("released.knn.indices.u64", "released.knn.distances.f32")))))
    expect_true(released$pipeline$knn_released)
    expect_identical(massive_read_rows(released, 1, rows),
        massive_read_rows(retained, 1, rows))
    expect_identical(massive_read_rows(released, 1, rows),
        massive_read_rows(narrow, 1, rows))
})

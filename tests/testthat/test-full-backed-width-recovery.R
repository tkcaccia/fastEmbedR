width_recovery_fixture <- function(work, stem = "fit") {
    dir.create(work)
    input_path <- file.path(work, "input.f32")
    writeBin(as.numeric(1:12), input_path, size = 4L)
    data <- massive_matrix(input_path, 4L, 3L)
    output <- file.path(work, paste0(stem, ".f32"))
    paths <- full_backed_pipeline_paths(data, output, 2L, "512MB")
    state <- full_backed_checkpoint_open(data, paths, list(),
        TRUE, FALSE)
    list(data = data, paths = paths, state = state)
}

width_mock_knn <- function(prefix, wide) {
    files <- full_backed_artifact_paths(prefix, wide = wide)
    for (path in files) writeBin(as.raw(1:8), path)
    list(indices_path = files[[1L]], values_path = files[[2L]],
        index_dtype = if (wide) "uint64" else "uint32")
}

width_mock_csr <- function(prefix, suffix, wide) {
    files <- full_backed_artifact_paths(prefix, suffix, wide)
    for (path in head(files, -1L)) writeBin(as.raw(1:8), path)
    saveRDS(list(), files[[4L]])
    list(offsets_path = files[[1L]], indices_path = files[[2L]],
        weights_path = files[[3L]], manifest_path = files[[4L]])
}

test_that("both index widths and partials reserve one-call paths", {
    work <- tempfile("one-call-index-width-paths-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    input_path <- file.path(work, "input.f32")
    writeBin(as.numeric(1:12), input_path, size = 4L)
    data <- massive_matrix(input_path, 4L, 3L)
    output <- file.path(work, "fit.f32")
    for (stem in c("fit.knn", "fit.graph")) {
        for (suffix in c(".indices.u32", ".indices.u64",
                ".indices.u32.part", ".indices.u64.part")) {
            occupied <- file.path(work, paste0(stem, suffix))
            file.create(occupied)
            expect_error(full_backed_pipeline_paths(data, output,
                2L, "512MB"), "intermediate output already exists")
            expect_true(file.exists(occupied))
            unlink(occupied)
        }
    }
    if (.Platform$OS.type != "windows") {
        occupied <- file.path(work, "fit.graph.indices.u64.part")
        expect_true(file.symlink("missing", occupied))
        expect_false(file.exists(occupied))
        expect_error(full_backed_pipeline_paths(data, output,
            2L, "512MB"), "intermediate output already exists")
    }
})

test_that("wide KNN checkpoints seal and replay the actual index", {
    work <- tempfile("one-call-wide-knn-")
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    f <- width_recovery_fixture(work)
    calls <- 0L
    local_mocked_bindings(precompute_knn = function(..., output) {
        calls <<- calls + 1L
        width_mock_knn(output, TRUE)
    }, .package = "fastEmbedR")
    run <- function(state) full_backed_knn_stage(
        f$data, 2L, "cpu", 1L, f$paths, "512MB", NULL, state)
    alternate <- paste0(f$paths$knn, ".indices.u64")
    file.create(alternate)
    expect_error(run(f$state), "KNN lacks a stage checkpoint")
    expect_identical(calls, 0L)
    unlink(alternate)
    stage <- run(f$state)
    saved <- readRDS(f$paths$checkpoint)
    expect_identical(stage$object$indices_path, alternate)
    files <- c(stage$object$indices_path, stage$object$values_path)
    expect_identical(saved$stages$knn$identity$paths,
        normalizePath(files, winslash = "/", mustWork = TRUE))
    narrow <- paste0(f$paths$knn, ".indices.u32")
    file.create(narrow)
    expect_identical(run(saved), stage)
    expect_true(file.exists(narrow))
    expect_identical(calls, 1L)
    writeBin(as.raw(9:32), alternate)
    expect_error(run(saved), "checkpoint artifact changed or is missing")
    expect_identical(calls, 1L)
})

test_that("graph recovery uses each manifest and width from its stage", {
    for (wide in c(FALSE, TRUE)) {
        for (suffix in c(".fuzzy.rds", ".affinity.rds")) {
            work <- tempfile("one-call-width-csr-")
            on.exit(unlink(work, recursive = TRUE), add = TRUE)
            f <- width_recovery_fixture(work)
            run <- function(state, build) full_backed_checkpoint_graph(
                state, "graph", f$paths$graph, suffix, build)
            never_build <- function(...) stop("unexpected rebuild")
            blocked <- paste0(f$paths$graph, ".indices.u64")
            file.create(blocked)
            expect_error(run(f$state, never_build),
                "graph lacks a stage checkpoint")
            unlink(blocked)
            fit <- run(f$state, function(resume) {
                expect_false(resume)
                width_mock_csr(f$paths$graph, suffix, wide)
            })
            files <- full_backed_artifact_paths(f$paths$graph, suffix, wide)
            expect_identical(fit$state$stages$graph$identity$paths,
                normalizePath(files, winslash = "/", mustWork = TRUE))
            resumed <- readRDS(f$paths$checkpoint)
            expect_identical(run(resumed, never_build), fit)
            unlink(fit$object$indices_path)
            expect_error(run(resumed, never_build),
                "checkpoint artifact changed or is missing")
        }
    }
})

test_that("completed cleanup only retires recorded KNN and memberships", {
    work <- tempfile("one-call-cleanup-ownership-")
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    f <- width_recovery_fixture(work, "fit[1]")
    graph <- width_mock_knn(f$paths$knn, TRUE)
    index <- graph$indices_path
    distances <- graph$values_path
    weight <- paste0(f$paths$knn, ".weights.f32")
    alternate <- paste0(f$paths$knn, ".indices.u32")
    collateral <- file.path(work, "fit1.knn.indices.u64")
    file.create(c(weight, alternate, collateral, f$paths$output))
    state <- full_backed_checkpoint_stage(f$state, "knn", graph,
        c(index, distances), 1)
    state <- full_backed_checkpoint_stage(state, "membership", list(),
        c(index, weight), 1)
    writeBin(as.raw(1:8), weight)
    expect_error(full_backed_checkpoint_finalize(state, list(done = TRUE),
        f$paths, FALSE), "cleanup artifact changed")
    expect_true(all(file.exists(c(index, distances, weight))))
    expect_true(file.exists(f$paths$checkpoint))
    state <- readRDS(f$paths$checkpoint)
    state <- full_backed_checkpoint_stage(state, "membership", list(),
        c(index, weight), 1)
    unlink(distances, expand = FALSE)
    expect_identical(full_backed_checkpoint_completed(state, f$paths,
        FALSE), list(done = TRUE))
    expect_false(any(file.exists(c(index, distances, weight,
        f$paths$checkpoint))))
    expect_true(all(file.exists(c(alternate, collateral, f$paths$output))))
})

test_that("unknown membership and symlink replacement are preserved", {
    skip_on_os("windows")
    work <- tempfile("one-call-cleanup-sibling-")
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    f <- width_recovery_fixture(work)
    graph <- width_mock_knn(f$paths$knn, FALSE)
    state <- full_backed_checkpoint_stage(f$state, "knn", graph,
        c(graph$indices_path, graph$values_path), 1)
    weight <- paste0(f$paths$knn, ".weights.f32")
    file.create(c(weight, f$paths$output))
    moved <- file.path(work, "elsewhere.u32")
    expect_true(file.rename(graph$indices_path, moved))
    expect_true(file.symlink(moved, graph$indices_path))
    expect_error(full_backed_checkpoint_retire_knn(state, f$paths$knn),
        "cleanup artifact changed")
    expect_true(all(file.exists(c(graph$indices_path,
        graph$values_path, moved, weight))))
    unlink(graph$indices_path)
    full_backed_checkpoint_retire_knn(state, f$paths$knn)
    expect_false(file.exists(graph$values_path))
    expect_true(all(file.exists(c(moved, weight))))
})

test_that("keep_knn retains recorded wide files at finalization", {
    work <- tempfile("one-call-cleanup-keep-knn-")
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    f <- width_recovery_fixture(work)
    graph <- width_mock_knn(f$paths$knn, TRUE)
    paths <- c(graph$indices_path, graph$values_path)
    state <- full_backed_checkpoint_stage(f$state, "knn", graph, paths, 1)
    file.create(f$paths$output)
    expect_identical(full_backed_checkpoint_finalize(state,
        list(done = TRUE), f$paths, TRUE), list(done = TRUE))
    expect_true(all(file.exists(paths)))
    expect_false(file.exists(f$paths$checkpoint))
})

test_that("stage sealing rejects descriptors outside the reserved prefix", {
    work <- tempfile("one-call-descriptor-prefix-")
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    f <- width_recovery_fixture(work)
    prefix <- file.path(work, "unowned")
    bad <- width_mock_knn(prefix, TRUE)
    local_mocked_bindings(precompute_knn = function(...) bad,
        .package = "fastEmbedR")
    expect_error(full_backed_knn_stage(f$data, 2L, "cpu", 1L,
        f$paths, "512MB", NULL, f$state),
        "stage returned files outside its artifact inventory")
    expect_true(all(file.exists(c(bad$indices_path, bad$values_path))))
    expect_null(readRDS(f$paths$checkpoint)$stages$knn)
})

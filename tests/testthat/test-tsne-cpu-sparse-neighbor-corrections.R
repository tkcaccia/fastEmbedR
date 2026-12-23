test_that("resident CPU t-SNE applies sparse corrections before index build", {
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    root <- tempfile("cpu-tsne-sparse-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    x <- rbind(matrix(0, 34L, 2L), cbind(seq_len(66L), 1))
    n <- nrow(x)
    original <- precompute_knn(x, k = 30L, backend = "cpu", n.cores = 1L)
    files <- file.path(root, c("input.f32", "knn.indices.u32",
        "knn.distances.f32", "init.f32"))
    distances <- original$distances
    if (inherits(distances, "float32")) distances <- float::dbl(distances)
    writeBin(as.double(t(x)), files[[1L]], size = 4L, endian = "little")
    writeBin(as.integer(t(original$indices)), files[[2L]], size = 4L,
        endian = "little")
    writeBin(as.double(t(distances)), files[[3L]], size = 4L, endian = "little")
    writeBin(sin(seq_len(2L * n)) / 100, files[[4L]], size = 4L,
        endian = "little")
    graph <- massive_knn_graph(file.path(root, "knn"), n, 30L)
    data <- massive_matrix(files[[1L]], n, 2L)
    init <- massive_matrix(files[[4L]], n, 2L)
    hashes <- tools::md5sum(files[2:3])
    sparse <- repair_embedding_neighbors(data, graph, slots = 2L,
        memory_limit = "16MB", n.cores = 1L)
    copied <- repair_embedding_neighbors(data, graph, slots = 2L,
        output = file.path(root, "copied"), memory_limit = "16MB", n.cores = 1L)
    expect_identical(sparse$indices_path, graph$indices_path)
    expect_equal(sparse$neighbor_repair$changed_rows, 34L)
    fit <- function(input, workers, name, ...) tsne(input, perplexity = 30,
        Y_init = init, output = file.path(root, paste0(name, ".f32")),
        backend = "cpu", storage = "resident", n.cores = workers,
        early_exaggeration_iter = 1L, n_iter = 63L, memory_limit = "2GB", ...)
    plain <- fit(graph, 1L, "unchanged")
    cores <- if (identical(Sys.getenv("NOT_CRAN"), "true")) c(1L, 4L) else 1L
    for (workers in cores) {
        mode <- paste0("sparse-", workers)
        left <- fit(sparse, workers, mode, checkpoint = TRUE)
        right <- fit(copied, workers, paste0("copied-", workers))
        expect_identical(left$backend,
            "native_cpu_fft_resident_compact_knn_ids")
        expect_identical(left$resources$effective_cpu_workers, workers)
        expect_true(left$resources$attraction_premerged)
        expect_true(left$resources$neighbor_corrections_applied)
        expect_false(right$resources$neighbor_corrections_applied)
        expect_identical(left$parameters$neighbor_repair,
            sparse$neighbor_repair)
        expect_true(all(is.finite(massive_read_rows(left, 1L, n))))
        expect_identical(unname(tools::md5sum(left$path)),
            unname(tools::md5sum(right$path)))
        expect_false(identical(unname(tools::md5sum(left$path)),
            unname(tools::md5sum(plain$path))))
        expect_length(Sys.glob(paste0(left$path, ".*")), 0L)
    }
    compact <- massive_tsne_saved_direct_ids(sparse, 30L)
    resume_path <- file.path(root, "resume.f32")
    run <- function(input = compact, resume = FALSE) massive_tsne_optimize(
        input, init, resume_path, early_exaggeration_iter = 1L, n_iter = 63L,
        max_step_norm = 5, n.cores = max(cores), memory_limit = "2GB",
        checkpoint = TRUE, resume = resume, checkpoint_every = 1L)
    checkpoint_prepare <- massive_tsne_checkpoint_prepare
    testthat::local_mocked_bindings(
        massive_tsne_checkpoint_prepare = function(plan, checkpoint,
                resume, checkpoint_every) {
            saved <- checkpoint_prepare(plan, checkpoint, resume,
                checkpoint_every)
            if (checkpoint && !resume) {
                commit <- saved$progress
                saved$progress <- function(...) {
                    commit(...)
                    stop("Synthetic CPU t-SNE stop after one iteration.")
                }
            }
            saved
        }, .package = "fastEmbedR")
    expect_error(run(), "Synthetic CPU t-SNE stop")
    changed <- compact
    changed$neighbor_corrections$distances[1L, 1L] <- 1
    expect_error(run(changed, resume = TRUE), "does not match inputs")
    resumed <- run(resume = TRUE)
    expect_identical(resumed$parameters$resumed_from_iteration, 1L)
    expect_false(resumed$resources$attraction_premerged)
    expect_true(resumed$resources$neighbor_corrections_applied)
    expect_identical(unname(tools::md5sum(resumed$path)),
        unname(tools::md5sum(left$path)))
    expect_length(Sys.glob(paste0(resume_path, ".*")), 0L)
    sparse$neighbor_corrections$ids[1L, 1L] <- original$indices[1L, 1L]
    expect_error(fit(sparse, max(cores), "collision"),
        "repeats a retained neighbor")
    expect_false(file.exists(file.path(root, "collision.f32")))
    expect_identical(tools::md5sum(files[2:3]), hashes)
})

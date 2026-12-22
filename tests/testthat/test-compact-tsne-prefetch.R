test_that("prefetched CUDA compact IDs preserve the trajectory", {
    skip_if_not(embedding_cuda_available_cpp())
    root <- tempfile("tsne-prefetch-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    set.seed(44L)
    n <- 10007L
    goal <- matrix(as.integer(
        1L + (rep(seq_len(n) - 1L, each = 30L) +
            rep(seq_len(30L), n)) %% n), n, 30L, byrow = TRUE)
    graph <- file.path(root, "graph.indices.u32")
    init <- file.path(root, "init.f32")
    writeBin(as.integer(t(goal)), graph, size = 4L, endian = "little")
    writeBin(rnorm(2L * n, sd = .01), init, size = 4L, endian = "little")
    option <- "fastEmbedR.experimental_cuda_tsne_id_prefetch"
    workers_option <- paste0(option, "_workers")
    previous <- options(setNames(list(FALSE, NULL),
        c(option, workers_option)))
    on.exit(options(previous), add = TRUE)
    budget <- test_workers(4L)
    run <- function(name, prefetch, workers = budget, io_workers = NULL) {
        options(setNames(list(prefetch, io_workers),
            c(option, workers_option)))
        layout <- file.path(root, paste0(name, ".f32"))
        fit <- massive_tsne_optimize_cuda_cpp("", graph, "", "stream",
            init, layout, n, 2L, 2L, 3L, 12, 1, 20, FALSE, .8, .8,
            .01, 5, 0L, "", 0L, NULL, 32760L, 0L, 61560, 0, workers)
        list(fit = fit, layout = readBin(layout, numeric(), 2L * n,
            size = 4L, endian = "little"))
    }
    base <- run("reference", FALSE)
    single <- run("one-reader", TRUE, io_workers = 1L)
    candidate <- run("read-ahead", TRUE)
    expect_identical(base$fit$backend_used, candidate$fit$backend_used)
    expect_equal(single$fit$compact_graph_io$workers, 1)
    expect_equal(candidate$fit$compact_graph_io$workers, budget - 1L)
    expect_gt(candidate$fit$compact_graph_io$read_requests, 0)
    expect_equal(candidate$fit$compact_graph_io$read_requests,
        single$fit$compact_graph_io$read_requests)
    expect_error(run("over-cap", TRUE, 2L, 3L), "available workers")
    expect_false(base$fit$compact_graph_io$prefetch)
    expect_false(run("worker-cap", TRUE, 1L)$fit$compact_graph_io$prefetch)
    expect_true(candidate$fit$compact_graph_io$prefetch)
    expect_true(is.finite(candidate$fit$compact_graph_io$read_wait_seconds))
    expect_identical(base$fit$compact_graph_io$streamed_bytes,
        candidate$fit$compact_graph_io$streamed_bytes)
    expect_identical(base$fit$graph_upload_payload_bytes,
        candidate$fit$graph_upload_payload_bytes)
    expect_identical(candidate$fit$per_device_attraction_edges, n * 30 * 5)
    expect_lt(sqrt(sum((base$layout - candidate$layout)^2) /
        sum(base$layout^2)), 2e-5)
})

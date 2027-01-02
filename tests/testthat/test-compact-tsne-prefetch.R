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
    budget <- test_workers(4L)
    run <- function(name, prefetch, workers = budget) {
        layout <- file.path(root, paste0(name, ".f32"))
        fit <- massive_tsne_optimize_cuda_cpp("", graph, "", "stream",
            init, layout, n, 2L, 2L, 3L, 12, 1, 20, FALSE, .8, .8,
            .01, 5, 0L, "", 0L, NULL, 32760L, 0L, 61560, 0, workers,
            prefetch_ids = prefetch)
        list(fit = fit, layout = readBin(layout, numeric(), 2L * n,
            size = 4L, endian = "little"))
    }
    base <- run("reference", FALSE)
    single <- run("one-reader", TRUE, workers = 2L)
    candidate <- run("read-ahead", TRUE)
    expect_identical(base$fit$backend_used, candidate$fit$backend_used)
    expect_equal(single$fit$compact_graph_io$workers, 1)
    expect_equal(candidate$fit$compact_graph_io$workers, budget - 1L)
    expect_gt(candidate$fit$compact_graph_io$read_requests, 0)
    expect_equal(candidate$fit$compact_graph_io$read_requests,
        single$fit$compact_graph_io$read_requests)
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

test_that("CUDA read-ahead preserves batch size and respects both budgets", {
    local_mocked_bindings(massive_auto_cuda_free = function(...) 96 * 1024^3,
        .package = "fastEmbedR")
    graph <- list(n_vertices = 1e7, n_edges = 3e8,
        weight_method = "tsne_uniform_ids")
    plan <- function(workers = 4L, ram = 225e7, vram = 1478425344,
            access = "stream", devices = 0L, input = graph) {
        massive_tsne_cuda_buffers(input, 2L, 1024L, access, ram,
            list(ram = ram, vram = vram), devices, workers)
    }
    normal <- plan()
    expect_true(normal$prefetch)
    expect_equal(normal$cache_budget, 54e7 - 16 * ceiling(1e7 / 256))
    expect_equal(normal$edge_capacity, 4e6)
    expect_true(plan(8L)$prefetch)
    expect_false(plan(1L)$prefetch)
    expect_false(plan(3L)$prefetch)
    expect_false(plan(access = "mmap")$prefetch)
    expect_false(plan(devices = 0:1)$prefetch)
    expect_false(plan(input = within(graph, weight_method <- NULL))$prefetch)
    expect_false(plan(vram = normal$peak_vram + 120e7)$prefetch)
    expect_false(plan(vram = normal$peak_vram + 119e7)$prefetch)
    expect_true(plan(ram = normal$peak_ram / .8)$prefetch)
    tight <- plan(ram = normal$peak_ram / .8 - 1)
    expect_false(tight$prefetch)
    no_read <- plan(workers = 1L)
    expect_identical(tight, no_read)
    expect_equal(no_read$peak_ram + 24 * 1024^2, normal$peak_ram)
    expect_equal(no_read$cache_budget, normal$cache_budget)
    expect_equal(no_read$edge_capacity, normal$edge_capacity)
})

test_that("CUDA read-ahead works with default and scalar memory limits", {
    graph <- list(n_vertices = 1e7, n_edges = 3e8,
        weight_method = "tsne_uniform_ids")
    free <- 1478425344 / 0.8
    local_mocked_bindings(massive_auto_cuda_free = function(...) free,
        .package = "fastEmbedR")
    plan <- function(limit, ram = 225e7, workers = 4L) {
        massive_tsne_cuda_buffers(graph, 2L, 1024L, "stream", ram, limit,
            0L, workers)
    }
    auto <- plan("available")
    expect_true(auto$prefetch)
    expect_identical(auto, plan(225e7))
    expect_equal(auto$edge_capacity, 4e6)
    expect_equal(plan("available", workers = 1L)$edge_capacity, 1e6)
    expect_false(plan("available", ram = 15e7)$prefetch)
    free <- 96 * 1024^3
    expect_false(plan("available")$prefetch)
    expect_equal(plan("available")$edge_capacity, 1e6)
})

test_that("CUDA read-ahead is local to each memory plan", {
    local_mocked_bindings(
        massive_tsne_optimize_cuda_cpp = function(..., prefetch_ids)
            prefetch_ids,
        .package = "fastEmbedR")
    run <- function(enabled) {
        plan <- list(graph_access = "stream", prefetch = enabled,
            fft_grid_size = 1024L)
        massive_tsne_native_fit(vector("list", 18L), plan, list(), "cuda")
    }
    expect_true(run(TRUE))
    expect_false(run(FALSE))
    expect_true(run(TRUE))
})

check_compact_tsne_ids <- function(backend) {
    work <- tempfile("tsne-compact-ids-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE))
    n <- 96L
    k <- 30L
    ids <- outer(seq_len(n), seq_len(k), function(i, j)
        as.integer(1L + (i - 1L + j) %% n))
    prefix <- file.path(work, "knn")
    index <- paste0(prefix, ".indices.u32")
    distances <- paste0(prefix, ".distances.f32")
    writeBin(as.integer(t(ids)), index, size = 4, endian = "little")
    writeBin(rep(.25, n * k), distances,
        size = 4, endian = "little")
    knn <- massive_knn_graph(prefix, n, k)
    budget <- if (backend == "cuda") list(ram = "2GB", vram = "1GB") else "2GB"
    weighted <- massive_tsne_affinities(knn, k, file.path(work, "weighted"),
        memory_limit = budget)
    compact <- massive_tsne_prepare_saved_knn(knn, k,
        file.path(work, "unused"),
        budget, 1L, backend)
    wider <- massive_tsne_prepare_saved_knn(knn, k - 2L,
        file.path(work, "wide"), budget, 1L, backend)
    expect_identical(wider$weight_method, "tsne_compact_affinity")
    expect_identical(compact$weight_method, "tsne_uniform_ids")
    expect_false(file.exists(file.path(work, "unused.weights.f32")))
    set.seed(831L)
    path <- file.path(work, "init.f32")
    writeBin(rnorm(2L * n, sd = .01), path, size = 4, endian = "little")
    init <- massive_matrix(path, n, 2L)
    fit <- function(graph, out) massive_tsne_optimize(graph, init,
        file.path(work, paste0(out, ".f32")), early_exaggeration_iter = 1L,
        n_iter = 1L, learning_rate = 50, max_step_norm = 5,
        backend = backend, memory_limit = budget)
    reference <- fit(weighted, "reference")
    actual <- fit(compact, "direct")
    out <- massive_read_rows(actual, 1L, n)
    expect_equal(out, massive_read_rows(reference, 1L, n), tolerance = 2e-5)
    expect_match(actual$backend, "compact.*ids")
    expect_equal(actual$resources$graph_bytes, 4 * n * k)
    public <- tsne(knn, perplexity = k, Y_init = init,
        output = file.path(work, "public.f32"), storage = "file_backed",
        early_exaggeration_iter = 1L, n_iter = 1L, learning_rate = 50,
        backend = backend, n.cores = 1L, memory_limit = budget)
    expect_equal(massive_read_rows(public, 1L, n), out, tolerance = 2e-5)
    expect_match(public$backend, "compact.*ids")
    {
        dest <- file.path(work, "streamed.f32")
        plan <- massive_tsne_optimize_plan(compact, init, dest,
            1L, 1L, 12, 1, 50, .8, .8, .01, 5, budget, backend,
            1L, NULL, "auto", NULL)
        plan$graph_access <- if (backend == "cuda") "stream" else "stream_ids"
        plan$graph_cache_budget <- 0
        plan$edge_capacity <- plan$edge_chunk_capacity <- 8L * k
        saved <- massive_tsne_checkpoint_prepare(plan, FALSE, FALSE, 100L)
        args <- list("", index, "", "mmap", path, dest, n, 2L,
            1L, 1L, 12, 1, 50, FALSE, .8, .8, .01, 5)
        streamed <- massive_tsne_native_fit(args, plan, saved, backend)
        expect_match(streamed$backend_used, if (backend == "metal")
            "compact_stream_ids" else "compact.*ids")
        expect_equal(massive_read_rows(massive_matrix(dest, n, 2L), 1L, n),
            out, tolerance = 2e-5)
    }

    bad <- file.path(work, "duplicate.u32")
    ids[1L, 2L] <- ids[1L, 1L]
    writeBin(as.integer(t(ids)), bad, size = 4, endian = "little")
    bad_graph <- massive_tsne_direct_ids(bad, n, k, k)
    expect_error(fit(bad_graph, "bad"), "Invalid or repeated")
}

test_that("billion-row compact IDs use bounded graph reads", {
    graph <- list(n_vertices = 1e9, n_edges = 30e9,
        weight_method = "tsne_uniform_ids")
    cuda <- massive_tsne_direct_access(graph, "cuda",
        list(ram = "16GB", vram = "12GB"))
    metal <- massive_tsne_direct_access(graph, "metal", "128GB")
    expect_identical(cuda$mode, "stream")
    expect_identical(metal$mode, "stream_ids")
    expect_lte(massive_tsne_metal_graph_bytes(graph,
        metal$mode, metal$capacity), 32 * 1024^2)
})

test_that("CUDA direct IDs match weighted t-SNE for full entropy", {
    skip_if_not(embedding_cuda_available_cpp())
    check_compact_tsne_ids("cuda")
})

test_that("resident Metal IDs match weighted t-SNE for full entropy", {
    skip_if_not(embedding_metal_available_cpp())
    check_compact_tsne_ids("metal")
})

test_that("CUDA compact t-SNE resumes a committed streamed checkpoint", {
    skip_if_not(embedding_cuda_available_cpp())
    work <- tempfile("tsne-compact-checkpoint-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE))
    n <- 96L
    k <- 30L
    ids <- file.path(work, "ids.u32")
    near <- outer(seq_len(k), seq_len(n) - 1L, "+") %% n + 1L
    writeBin(as.integer(near), ids, size = 4L, endian = "little")
    initial <- file.path(work, "init.f32")
    set.seed(831L)
    writeBin(rnorm(2L * n, sd = .01), initial, size = 4L, endian = "little")
    init <- massive_matrix(initial, n, 2L)
    graph <- massive_tsne_direct_ids(ids, n, k, k)
    buffers <- massive_tsne_cuda_buffers
    testthat::local_mocked_bindings(
        massive_tsne_direct_access = function(...) list(mode = "stream"),
        massive_tsne_cuda_buffers = function(...) {
            plan <- buffers(...)
            plan$cache_budget <- 0
            plan$edge_capacity <- 8L * k
            plan
        },
        .package = "fastEmbedR")
    fit <- function(name, checkpoint = FALSE, resume = FALSE) {
        output <- file.path(work, paste0(name, ".f32"))
        massive_tsne_optimize(graph, init, output,
            early_exaggeration_iter = 3L, n_iter = 3L, learning_rate = 50,
            max_step_norm = 5, memory_limit = list(ram = "2GB", vram = "1GB"),
            backend = "cuda", checkpoint = checkpoint, resume = resume,
            checkpoint_every = 2L)
    }
    continuous <- fit("continuous")
    commit <- massive_tsne_checkpoint_commit
    interrupt <- function(...) {
        commit(...)
        stop("interruption after snapshot commit", call. = FALSE)
    }
    expect_error(testthat::with_mocked_bindings(
        fit("resumed", checkpoint = TRUE),
        massive_tsne_checkpoint_commit = interrupt, .package = "fastEmbedR"),
        "interruption after snapshot commit")
    prefix <- file.path(work, "resumed.f32")
    saved <- readRDS(paste0(prefix, ".checkpoint.rds"))
    expect_equal(saved$iteration, 2L)
    expect_equal(file.size(saved$state_path), 24 * n)
    output <- fit("resumed", checkpoint = TRUE, resume = TRUE)
    expect_match(output$backend, "compact.*ids")
    expect_equal(output$parameters$resumed_from_iteration, 2L)
    expect_equal(output$resources$compact_cached_rows, 0)
    expect_identical(output$resources$graph_access, "stream")
    expect_equal(massive_read_rows(continuous, 1L, n),
        massive_read_rows(output, 1L, n), tolerance = 2e-5)
    expect_length(Sys.glob(paste0(prefix, ".*")), 0L)
})

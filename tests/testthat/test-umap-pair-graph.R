umap_pair_fixture <- function(prefix, n) {
    i <- rep(seq_len(n) - 1L, each = 3L)
    ids <- as.integer((i + c(1L, -1L, 3L)) %% n + 1L)
    writeBin(ids, paste0(prefix, ".indices.u32"), size = 4L, endian = "little")
    writeBin(rep(c(.1, .5, 1), n), paste0(prefix, ".distances.f32"),
        size = 4L, endian = "little")
    massive_knn_graph(prefix, n, 3L)
}

test_that("one reciprocal weight describes two directed fuzzy edges", {
    root <- tempfile("pair-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    prefix <- file.path(root, "pairs")
    # Exercise the radix pass and both bytes of each endpoint.
    n <- 1025L
    x <- umap_pair_fixture(file.path(root, "source"), n)
    graph <- umap_pair_graph(x, prefix, "256MB", 2L)
    raw <- massive_umap_fuzzy_graph(x, file.path(root, "control"),
        sort_method = "bucketed", memory_limit = "256MB", n.cores = 1L)
    expect_equal(graph$n_edges, raw$n_edges)
    expect_identical(readBin(graph$offsets_path, "raw", 8 * (n + 1)),
        readBin(raw$offsets_path, "raw", 8 * (n + 1)))
    expect_equal(file.size(graph$indices_path), 4 * raw$n_edges)
    bytes <- matrix(readBin(graph$indices_path, "raw", 4 * raw$n_edges), 8)
    endpoint <- function(i)
        as.integer(bytes[i, ]) + 256L * as.integer(bytes[i + 1L, ]) + 1L
    a <- endpoint(1L)
    b <- endpoint(3L)
    w <- readBin(as.vector(bytes[5:8, ]), "numeric", length(a),
        size = 4L, endian = "little")
    idx <- order(c(a, b), c(b, a))
    expect_identical(c(b, a)[idx], readBin(raw$indices_path, "integer",
        raw$n_edges, size = 4L, endian = "little"))
    expect_identical(c(w, w)[idx], readBin(raw$weights_path, "numeric",
        raw$n_edges, size = 4L, endian = "little"))
    expect_false(file.exists(paste0(prefix, ".pairwork")))
    expect_error(umap_pair_graph(x, prefix, "256MB", 1L), "already exists")
    expect_error(umap(x, spectral_compression = TRUE, backend = "cpu"),
        "Remove")
    writeBin(1L, x$indices_path)
    expect_error(umap_pair_input(x), "changed since validation")
})

test_that("pair checkpoint checks KNN and graph identities", {
    root <- tempfile("pair-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    x <- umap_pair_fixture(file.path(root, "source"), 47L)
    file <- file.path(root, "graph")
    paths <- list(checkpoint = file.path(root, "state.rds"))
    plan <- list(workers = 1L, memory_limit = "256MB")
    open <- function(resume)
        full_backed_checkpoint_open(x, paths, plan, TRUE, resume)
    a <- umap_pair_stage(x, file, plan, open(FALSE))
    b <- umap_pair_stage(x, file, plan, open(TRUE))
    expect_identical(a, b)
    writeBin(0L, a$object$indices_path)
    expect_error(umap_pair_stage(x, file, plan, open(TRUE)), "changed")
})

test_that("paired storage is automatic only on qualified UMAP routes", {
    root <- tempfile("pair-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    x <- umap_pair_fixture(file.path(root, "source"), 47L)
    use <- function(backend = "cuda", dimensions = 2L, mode = "fuzzy",
        init = NULL, devices = NULL, layout = "memory", graph = x) {
        umap_use_pairs(graph, backend, dimensions, mode, init, devices, layout)
    }
    expect_true(use())
    expect_true(use(backend = "cpu"))
    expect_true(use(backend = "cpu", dimensions = 3L))
    expect_true(use(backend = "metal"))
    expect_true(use(backend = "metal", dimensions = 3L))
    expect_true(use(devices = 0L))
    expect_false(use(mode = "binary"))
    expect_false(use(dimensions = 3L))
    expect_true(use(devices = 0:1))
    expect_false(use(backend = "metal", devices = 0:1))
    expect_false(use(layout = "managed"))
    expect_false(use(init = matrix(0, 47L, 2L)))
    dense <- x
    dense$k <- 2049L
    expect_false(use(graph = dense))
    wide <- x
    wide$index_dtype <- "uint64"
    expect_false(use(graph = wide))
    for (fn in list(umap, umap_init, umap_knn)) {
        expect_false("spectral_compression" %in% names(formals(fn)))
    }
    memory <- list(ram = 16 * 2^30, vram = 12 * 2^30)
    old <- options(backend = "cuda", n.cores = test_workers(8L),
        memory_limit = memory)
    on.exit(options(old), add = TRUE)
    local_mocked_bindings(umap_pair_fit =
        function(data, output, plan, checkpoint, resume) {
            list(plan = plan, checkpoint = checkpoint, resume = resume)
        }, .package = "fastEmbedR")
    fit <- umap(x, output = file.path(root, "layout.f32"), checkpoint = TRUE)
    expect_identical(fit$plan$workers, test_workers(8L))
    expect_equal(fit$plan$memory_limit, memory)
    expect_true(fit$checkpoint)
    expect_false(fit$resume)
})

test_that("saved graph fitting protects unrelated intermediate files", {
    root <- tempfile("pair-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    prefix <- file.path(root, "layout.fuzzy")
    paths <- list(checkpoint = paste0(prefix, ".pipeline.rds"),
        spectral = paste0(prefix, ".spectral.f32"),
        output = file.path(root, "layout.f32"))
    expect_silent(umap_pair_preflight(paths, prefix, FALSE))
    other <- paste0(paths$spectral, ".part")
    writeLines("untouched", other)
    expect_error(umap_pair_preflight(paths, prefix, FALSE), "already exists")
    expect_identical(readLines(other), "untouched")
    if (.Platform$OS.type != "windows") {
        expect_true(file.symlink(other, paths$checkpoint))
        expect_error(umap_pair_preflight(paths, prefix, TRUE), "symbolic link")
    }
})

test_that("unsupported CUDA feeder overrides fail before building pairs", {
    old <- options(fastEmbedR.cuda_umap_csr_device_cache = FALSE)
    on.exit(options(old))
    expect_error(umap_pair_feeder(), "CUDA row feeder")
})

test_that("multi-device validation receives its checkpoint state", {
    local_mocked_bindings(massive_umap_validate_cuda_fit =
        function(plan, graph, built, saved) {
            expect_identical(saved$epoch, 25L)
        }, .package = "fastEmbedR")
    plan <- list(backend = "cuda", devices = 0:1)
    massive_umap_validate_route(plan, list(), list(), list(epoch = 25L))
})

test_that("large file-backed CUDA pairs need one validation window", {
    local_mocked_bindings(massive_auto_cuda_free = function(...) 96 * 2^30,
        .package = "fastEmbedR")
    graph <- list(storage = "reciprocal", n_vertices = 1e9, n_edges = 52e9)
    plan <- function(epochs = 200L, rate = 5L, dim = 2L, limit = 4 * 2^30)
        massive_umap_cuda_capacity(graph, 8e9, 8192L, limit, dim,
            "memory", 0:7, controls = list(n_epochs = epochs,
                negative_sample_rate = rate))
    expect_gt(massive_umap_pair_reader_bytes(graph, 8), 8 * 2^30)
    expect_identical(plan(), 1000000L)
    expect_error(plan(199L), "budget")
    expect_error(plan(rate = 7L), "budget")
    expect_error(plan(dim = 3L), "budget")
    expect_error(plan(limit = 2^30), "budget")
    old <- options(fastEmbedR.cuda_umap_graph_cache = FALSE)
    on.exit(options(old), add = TRUE)
    expect_error(plan(), "budget")
})

test_that("one coordinated GPU schedules pairs only under pressure", {
    skip_if_not(embedding_cuda_available_cpp())
    skip_if_not(massive_nccl_available_cpp())
    root <- tempfile("pair-cuda-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    n <- 10001L
    x <- umap_pair_fixture(file.path(root, "knn"), n)
    graph <- umap_pair_graph(x, file.path(root, "pair"), "256MB", 1L)
    start <- file.path(root, "init.f32")
    writeBin(sin(seq_len(n * 2L)), start, size = 4L, endian = "little")
    init <- massive_matrix(start, n, 2L)
    fit <- function(name, cap) {
        massive_umap_optimize(graph, init, file.path(root, name),
            n_epochs = 200L, backend = "cuda", devices = 0L, seed = 42L,
            memory_limit = list(ram = 2^31, vram = cap))
    }
    # Three padded layout arrays and two edge buffers precede the cache.
    tight <- 24 * (n + graph$n_edges) + 32
    full <- fit("full.f32", 2^30)
    small <- fit("small.f32", tight)
    expect_identical(full$resources$graph_feeder, "concurrent_owner")
    expect_identical(small$resources$graph_feeder,
        "concurrent_reciprocal_pairs")
    expect_true(small$resources$scheduled_pair_updates)
    expect_equal(small$resources$shared_reader_savings_bytes, 0)
    expect_gt(small$resources$positive_updates_this_call, 0)
    expect_equal(small$resources$device_graph_cache_bytes, 32)
    expect_equal(length(Sys.glob(paste0(small$path, ".schedule.*"))), 0L)
    expect_identical(readBin(small$path, "raw", 8 * n),
        readBin(full$path, "raw", 8 * n))
})

test_that("two CUDA owners preserve the full directed snapshot result", {
    skip_if_not(embedding_cuda_available_cpp())
    skip_if_not(massive_nccl_available_cpp())
    skip_if(massive_cuda_device_count_cpp() < 2L)
    root <- tempfile("pair-team-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    n <- 10001L
    x <- umap_pair_fixture(file.path(root, "knn"), n)
    graph <- umap_pair_graph(x, file.path(root, "pair"), "256MB", 1L)
    start <- file.path(root, "init.f32")
    writeBin(sin(seq_len(n * 2L)), start, size = 4L, endian = "little")
    init <- massive_matrix(start, n, 2L)
    fit <- function(name, devices, cap) {
        massive_umap_optimize(graph, init, file.path(root, name),
            n_epochs = 200L, backend = "cuda", devices = devices, seed = 42L,
            memory_limit = list(ram = 2^32, vram = cap))
    }
    # Allow both CUDA contexts while limiting the graph cache to 32 bytes.
    tight <- 24 * (n + 1 + graph$n_edges) + 32
    control <- fit("full.f32", 0L, 2^30)
    team <- fit("team.f32", 0:1, tight)
    r <- team$resources
    expect_true(r$scheduled_pair_updates)
    expect_equal(r$shared_reader_savings_bytes,
        massive_umap_pair_reader_bytes(graph, 2) -
            massive_umap_pair_reader_bytes(graph, 1))
    expect_identical(r$graph_feeder, "concurrent_reciprocal_pairs")
    expect_equal(r$per_device_graph_cache_bytes, c(32, 32))
    expect_equal(r$per_device_row_visits, 200 * c(5001, 5000))
    expect_equal(sum(r$per_device_graph_upload_bytes),
        r$graph_upload_payload_bytes)
    expect_equal(sum(r$per_device_edge_visits), 200 * r$active_directed_edges)
    expect_identical(readBin(team$path, "raw", 8 * n),
        readBin(control$path, "raw", 8 * n))
    expect_length(Sys.glob(paste0(team$path, ".schedule.*")), 0L)
})

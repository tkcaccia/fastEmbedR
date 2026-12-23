test_that("CPU caching respects the full graph budget and remaining steps", {
    n <- 1e6
    graph <- list(weight_method = "tsne_compact_affinity",
        symmetrized = TRUE, source_k = 30, perplexity = 30,
        n_vertices = n, n_edges = 50 * n, index_dtype = "uint32")
    plan <- list(peak_ram = 40 * n + 512 * 2^20, dimensions = 2,
        graph_access = "stream", early_iter = 2L, normal_iter = 62L)
    peak <- plan$peak_ram + 248 * n + 8 + 4 * 65536
    bound <- ceiling(peak / 0.8)
    skip_if(massive_available_ram_bytes() < bound)
    route <- function(data = graph, p = plan, limit = bound, start = 0L) {
        massive_tsne_cpu_cache(p, data, list(iteration = start), limit)
    }
    expect_identical(route()$graph_access, "cached_uniform_csr")
    expect_equal(route()$peak_ram, peak)
    expect_identical(route(limit = bound - 1), plan)
    expect_identical(route(start = 1L), plan)
    for (field in list(list(perplexity = 10), list(source_k = 90),
            list(index_dtype = "uint64"), list(symmetrized = FALSE),
            list(n_vertices = 2^23, n_edges = 2^23 * 50))) {
        expect_identical(route(utils::modifyList(graph, field)), plan)
    }
    other <- utils::modifyList(plan, list(dimensions = 3))
    expect_identical(route(p = other), other)
})

test_that("cached CPU affinities reproduce streaming coordinates", {
    root <- tempfile("tsne-cached-csr-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    n <- 101L
    ids <- outer(seq_len(n) - 1L, c(1:23, -7:-1), "+") %% n + 1L
    knn <- file.path(root, "knn")
    writeBin(as.integer(t(ids)), paste0(knn, ".indices.u32"), size = 4L)
    writeBin(rep((1:30) / 30, n), paste0(knn, ".distances.f32"), size = 4L)
    src <- massive_knn_graph(knn, n, 30L, access = "stream")
    graph <- massive_tsne_affinities(src, 30, file.path(root, "graph"),
        memory_limit = "128MB", sort_method = "bucketed")
    start <- file.path(root, "init.f32")
    writeBin(sin(seq_len(n * 2)) / 100, start, size = 4L)
    init <- massive_matrix(start, n, 2)
    fit <- function(name, limit) {
        tsne(graph, Y_init = init, perplexity = 30, n_components = 2L,
            storage = "file_backed", backend = "cpu", memory_limit = limit,
            learning_rate = 50, n.cores = 2L, early_exaggeration_iter = 2L,
            n_iter = 62L, output = file.path(root, name))
    }
    stream <- fit("stream.f32", ceiling((512 * 2^20 + 40 * n) / 0.8))
    cache <- fit("cache.f32", "2GB")
    expect_identical(stream$backend, "native_cpu_fft_graph_stream")
    expect_identical(cache$backend, "native_cpu_fft_graph_cached")
    expect_identical(cache$mode, "out_of_core_graph")
    expect_true(cache$resources$attraction_premerged)
    expect_equal(cache$resources$resident_index_bytes,
        8 * (n + 1) + 4 * graph$n_edges)
    expect_identical(unname(tools::md5sum(stream$path)),
        unname(tools::md5sum(cache$path)))

    # Interrupt after a real checkpoint, leaving 63 of the original 64 steps.
    path <- file.path(root, "resume.f32")
    run <- function(resume = FALSE) massive_tsne_optimize(
        graph, init, path, early_exaggeration_iter = 2L, n_iter = 62L,
        learning_rate = 50, n.cores = 2L, max_step_norm = 5,
        memory_limit = "2GB", checkpoint = TRUE, resume = resume,
        checkpoint_every = 1L)
    native <- massive_tsne_native_fit
    testthat::local_mocked_bindings(
        massive_tsne_native_fit = function(args, plan, saved, backend) {
            if (saved$iteration == 0L) {
                expect_identical(plan$graph_access, "cached_uniform_csr")
                commit <- saved$progress
                saved$progress <- function(...) {
                    commit(...)
                    stop("Interrupted after the first cached step.")
                }
            }
            native(args, plan, saved, backend)
        }, .package = "fastEmbedR")
    expect_error(run(), "Interrupted after the first cached step")
    expect_false(file.exists(path))
    resumed <- run(resume = TRUE)
    expect_identical(resumed$parameters$resumed_from_iteration, 1L)
    expect_identical(resumed$backend, "native_cpu_fft_graph_stream")
    expect_identical(unname(tools::md5sum(resumed$path)),
        unname(tools::md5sum(cache$path)))
    expect_length(Sys.glob(paste0(path, ".*")), 0L)
})

test_that("single-GPU exact file-backed KNN accepts a CPU worker ceiling", {
    input <- structure(list(format = "f32", nrow = 65536L, ncol = 11L),
        class = "fastEmbedR_massive_matrix")
    testthat::local_mocked_bindings(
        resolve_embedding_backend = function(backend, ...) backend,
        fastembedr_knn_selection = function(backend, ...) list(
            method = "exact", reason = "shape", backend = backend),
        massive_full_knn_dispatch = function(x, k, output, backend, n.cores,
                chunk_rows, reference_chunk_rows, memory_limit, checkpoint,
                resume, method, audit_rows, checkpoint_every, postings,
                centers, nprobe, query_order, ef_search, hnsw_build, devices,
                target_recall) {
            list(backend = backend, method = method, workers = n.cores,
                devices = devices, resources = list())
        }, .package = "fastEmbedR")
    previous <- options(n.cores = 8L, storage = "file_backed",
        memory_limit = "128MB")
    on.exit(options(previous), add = TRUE)

    cuda <- precompute_knn(input, backend = "cuda", output = "unused")
    expect_identical(cuda$backend, "cuda")
    expect_identical(cuda$knn_selection$method, "exact")
    expect_identical(cuda$workers, 1L)
    cpu <- precompute_knn(input, backend = "cpu", output = "unused")
    expect_identical(cpu$workers, 8L)
    selected <- precompute_knn(input, backend = "cuda", output = "unused",
        devices = c(0L, 1L), n.cores = 1L)
    expect_identical(selected$devices, c(0L, 1L))
    expect_error(precompute_knn(input, backend = "cuda", output = "unused",
        devices = c(0L, 1L)), "GPU full KNN requires")
})

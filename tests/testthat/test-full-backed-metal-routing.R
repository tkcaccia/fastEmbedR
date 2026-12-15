test_that("large one-call Metal graph preparation stays on Metal", {
    source <- structure(list(nrow = 70000L, ncol = 96L),
        class = "fastEmbedR_massive_matrix")
    paths <- list(knn = tempfile("metal-one-call-knn-"))
    called <- NULL
    testthat::local_mocked_bindings(
        precompute_knn = function(..., backend, n.cores) {
            called <<- list(backend = backend, workers = n.cores)
            list(backend = backend, method = "exact",
                resources = list(peak_ram_bytes = 123))
        },
        .package = "fastEmbedR")
    stage <- fastEmbedR:::full_backed_knn_stage(source, 30L,
        "metal", 16L, paths, "8GB", NULL, NULL)
    expect_identical(called,
        list(backend = "metal", workers = 1L))
    fit <- fastEmbedR:::full_backed_pipeline_record(
        list(resources = list(estimated_peak_ram_bytes = 456)),
        source, stage$object, list(resources = list()),
        list(layout = NULL, fit = NULL, backend = "cpu",
            resources = list()), 1, 2, 3, 4, 16L, 1L,
        "metal", FALSE, "8GB")
    expect_identical(fit$pipeline$stage_backend[["knn"]], "metal")
    expect_identical(fit$pipeline$stage_backend[["optimize"]],
        "metal")
    expect_identical(fit$pipeline$knn_method, "exact")
    expect_identical(fit$pipeline$stage_resources$knn$peak_ram_bytes,
        123)
    fit$method <- "umap"
    class(fit) <- "fastEmbedR_massive_matrix"
    expect_identical(summary(fit)$memory_use$stage_resources$knn,
        list(peak_ram_bytes = 123))
})

test_that("small one-call Metal KNN uses one native worker", {
    route <- fastEmbedR:::full_backed_knn_route("metal", 16L)
    expect_identical(route, list(backend = "metal", workers = 1L))
})

test_that("Metal reference shards use admitted memory on flow18", {
    source <- structure(list(nrow = 1000021L, ncol = 11L,
        format = "f32"), class = "fastEmbedR_massive_matrix")
    testthat::local_mocked_bindings(
        fastembedr_metal_knn_available = function() TRUE,
        .package = "fastEmbedR")
    plan <- fastEmbedR:::massive_metal_sharded_resources(
        source, 30L, NULL, NULL, "8GB")
    expect_equal(plan$n_shards, 1L)
    expect_equal(plan$reference_chunk_rows, 1000021L)
    expect_lte(plan$metal_buffer_bytes_estimate, 128 * 1024^2)
    bytes <- as.double(source$nrow) * source$ncol * 4
    expect_equal(plan$minimum_query_read_bytes, bytes)
    expect_equal(plan$minimum_reference_read_bytes, bytes)
})

test_that("one-call KNN stage forwards selected recall tier", {
    source <- structure(list(nrow = 100L, ncol = 4L),
        class = "fastEmbedR_massive_matrix")
    paths <- list(knn = tempfile("backed-tier-"))
    observed <- NULL
    testthat::local_mocked_bindings(
        precompute_knn = function(..., target_recall) {
            observed <<- target_recall
            list(target_recall = target_recall)
        }, .package = "fastEmbedR")
    stage <- fastEmbedR:::full_backed_knn_stage(source, 10L,
        "cpu", 1L, paths, "8GB", NULL, NULL, 0.90)
    expect_identical(observed, 0.90)
    expect_identical(stage$object$target_recall, 0.90)
})

test_that("Metal t-SNE reports graph-only streaming scope", {
    graph <- list(n_vertices = 1000000, n_edges = 60000000)
    plan <- list(backend = "metal", peak_ram = 2e9,
        peak_vram = NA_real_, graph_access = "stream",
        edge_chunk_capacity = 65536L, dimensions = 2L)
    resources <- fastEmbedR:::massive_tsne_result_resources(
        plan, graph, list(), list(every = 0L))
    expect_identical(resources$streaming_scope,
        "graph_upload_only")
    expect_identical(resources$optimizer_state_residency,
        "admission_bounded_resident")
    expect_identical(resources$fft_workspace_residency,
        "resident_with_reserved_headroom")
    expect_equal(resources$graph_upload_peak_bytes_estimate,
        65536 * 8 + (262144 + 1) * 8)
    expect_equal(resources$layout_state_bytes_estimate,
        1000000 * 2 * 24 + 1000000 * 8)
    expect_gt(resources$graph_bytes,
        resources$graph_upload_peak_bytes_estimate)
})

test_that("file-backed Metal UMAP budgets its bounded optimizer buffers", {
    testthat::local_mocked_bindings(
        massive_available_ram_bytes = function() 32e9,
        .package = "fastEmbedR")
    plan <- fastEmbedR:::massive_umap_plan_layout(
        list(n_vertices = 1000000, max_degree = 30L),
        list(ncol = 2L), list(chunk_rows = 8192L),
        "8GB", "metal", "memory", "sgd")
    expect_equal(plan$peak_ram_estimate, 157361152)
    expect_equal(plan$delta_bytes, 1048576)
    expect_lt(plan$peak_ram_estimate, plan$limit)

    graph <- list(n_vertices = 1e9, n_edges = 30e9, max_degree = 1000000L,
        indices_path = "graph.indices.u64", index_dtype = "uint64")
    plan <- fastEmbedR:::massive_umap_plan_layout(graph, list(ncol = 3L),
        list(chunk_rows = 8192L), "25GB", "metal", "mmap", "sgd")
    expect_equal(plan$peak_ram_estimate, 24244394752)
    expect_equal(plan$delta_bytes, 24000000)
    graph32 <- utils::modifyList(graph,
        list(indices_path = "graph.indices.u32", index_dtype = "uint32"))
    plan32 <- fastEmbedR:::massive_umap_plan_layout(graph32, list(ncol = 3L),
        list(chunk_rows = 8192L), "25GB", "metal", "mmap", "sgd")
    expect_identical(plan, plan32)
    expect_error(fastEmbedR:::massive_umap_plan_layout(
        graph, list(ncol = 3L), list(chunk_rows = 8192L),
        "22GB", "metal", "mmap", "sgd"), "exceeds `memory_limit`")

    # Above the signed row limit, the stored width can bound the endpoint
    # arrays and slot keys even though both routes use wide coordinates.
    graph$n_vertices <- graph32$n_vertices <- 2^31
    workspace <- fastEmbedR:::massive_umap_metal_workspace
    layout <- list(ncol = 3L)
    staged <- 8192 * 3 * 4
    wide <- workspace(graph, layout, staged, plan$metal_capacity)
    narrow <- workspace(graph32, layout, staged, plan$metal_capacity)
    expect_equal(wide$total - narrow$total, 32777216)
})

test_that("Metal UMAP reports the native bounded memory fields", {
    result <- list(resources = list(estimated_peak_ram_bytes = 400,
        delta_ram_bytes = 16), parameters = list())
    plan <- list(peak_ram_estimate = 400, layout_bytes = 150,
        edge_capacity = 10L)
    native <- list(backend_used = "metal_snapshot_cpu_ordered_tail",
        cpu_tail_epochs = 25L, cpu_tail_workspace_estimate_bytes = 30,
        metal_optimizer_workspace_bound = 400,
        metal_device_buffer_bytes_bound = 170,
        metal_epoch_host_layout_bytes = 0,
        observed_metal_owned_buffer_peak_bytes = 154,
        metal_seconds = 3, cpu_tail_seconds = 1,
        metal_delta_storage = "bounded_touched_vertex_slots")
    fit <- fastEmbedR:::massive_umap_metal_result(result, plan, native)
    expect_equal(fit$resources$estimated_peak_ram_bytes, 430)
    expect_equal(fit$resources$metal_buffer_bytes_estimate, 170)
    expect_equal(fit$resources$metal_epoch_host_layout_bytes, 0)
    expect_equal(fit$resources$delta_ram_bytes, 16)
    expect_identical(fit$parameters$metal_delta_storage,
        "bounded_touched_vertex_slots")
})

test_that("automatic file-backed CUDA CAGRA imports faissR routing output", {
    skip_if_not(exists("cagra_file_spatial_default", asNamespace("faissR"),
        inherits = FALSE))
    root <- tempfile("routed-knn-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    source <- file.path(root, "data.f32")
    writeBin(as.numeric(1:12), source, size = 4L, endian = "little")
    data <- massive_matrix(source, 6L, 2L)
    testthat::local_mocked_bindings(
        file_cagra_compact_supported_cpp = function() TRUE,
        cagra_file_compact_raw_groups = function(...) stop("contiguous fit"),
        cagra_file_spatial_default = function(source, k, output, target,
                workers, host_limit, device_limit) {
            paths <- paste0(output, c(".indices.u32", ".distances.f32"))
            writeBin(c(2L, 1L, 4L, 3L, 6L, 5L), paths[[1L]],
                size = 4L, endian = "little")
            writeBin(rep(1, 6), paths[[2L]], size = 4L, endian = "little")
            list(backend_used = "cuda_cuvs_cagra_compact_routed",
                paths = paths, params = list(query_batch_rows = 6L),
                partition_rows = c(2L, 4L), workers = workers,
                memory = list(host_budget_bytes = host_limit,
                    device_budget_bytes = device_limit),
                queried_rows = 10, routing_seconds = 1,
                build_and_upload_seconds = 2, query_seconds = 3,
                merge_write_seconds = 4)
        }, .package = "faissR")
    selection <- list(backend = "cuda", method = "cagra", target_recall = .99)
    graph <- fastEmbedR:::precompute_knn_selected_cagra(data, 1L,
        file.path(root, "graph"), selection, 0L, NULL, FALSE, 2L,
        list(ram = "1GB", vram = "1GB"), FALSE, 1024^3, "f32")
    expect_identical(graph$method, "cuda_cuvs_cagra_compact_routed")
    expect_identical(graph$knn_provider, "faissR")
    expect_identical(graph$knn_selection$execution_reason,
        "cuda_spatial_cagra_admitted")
    expect_true(graph$validated)
    expect_equal(graph$resources$routed_query_rows, 10)
    expect_equal(graph$total_seconds, 9)
})

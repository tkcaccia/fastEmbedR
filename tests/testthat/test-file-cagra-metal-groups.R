metal_group_test_source <- function(parent) {
    source <- file.path(parent, "input.f32")
    x <- c(0, 1, 3, 7, 9, 12, 20)
    writeBin(as.vector(rbind(x, 0)), source, size = 4L, endian = "little")
    massive_matrix(source, nrow = length(x), ncol = 2L, format = "f32")
}

metal_group_test_selection <- function() {
    list(backend = "metal", method = "cagra", target_recall = 0.99,
        reason = "metal_cagra_grouped_for_capacity",
        resources = list(n_shards = 2L, chunk_rows = 3L,
            reference_chunk_rows = 4L, output_bytes = 56,
            memory_limit_bytes = 256 * 1024^2,
            device_bytes_estimate = 1024, host_batch_bytes_estimate = 64,
            search_and_merge_bytes_estimate = 1200))
}

metal_group_test_builder <- function(record, failed = FALSE) {
    function(reference, k, batch, memory_limit, target_recall, width4) {
        expect_identical(width4, FALSE)
        expect_equal(c(batch, memory_limit, target_recall),
            c(3, 256 * 1024^2, 0.99))
        expect_length(record$active, 0L)
        record$active <- reference$first
        record$groups <- rbind(record$groups,
            c(reference$first, reference$nrow))
        ids <- seq.int(reference$first, length.out = reference$nrow)
        query <- function(data, first, count, reference_first) {
            expect_identical(data$path, reference$source$path)
            expect_equal(reference_first, reference$first)
            record$queries <- rbind(record$queries,
                c(reference_first, first, count))
            positions <- c(0, 1, 3, 7, 9, 12, 20)
            distance <- abs(outer(positions[seq.int(first,
                length.out = count)], positions[ids], "-"))
            distance[distance == 0] <- Inf
            to <- max.col(-distance, ties.method = "first")
            list(indices = matrix(to, ncol = k),
                distances = matrix(distance[cbind(seq_len(count), to)],
                    ncol = k),
                backend_used = if (failed && reference_first > 1L)
                    "faiss_cpu_stream_exact" else
                    "faissr_native_metal_cagra_file_query",
                index_reused = TRUE, query_read_seconds = 0.2,
                search_seconds = 0.3, query_staging_bytes = 512)
        }
        list(backend_used = "faissr_native_metal_cagra_file", device_ids = 0L,
            params = list(builder = "metal_nn_descent_overlapping_tiles"),
            source_read_and_upload_seconds = 1, build_seconds = 2,
            query_batch = query,
            release = function() record$active <- NULL)
    }
}

test_that("grouped Metal publishes a source-matched combined graph", {
    root <- tempfile("metal-groups-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE), add = TRUE)
    data <- metal_group_test_source(root)
    output <- file.path(root, "graph")
    selection <- metal_group_test_selection()
    record <- new.env(parent = emptyenv())
    testthat::local_mocked_bindings(
        file_cagra_sharded_builder = function(backend) {
            expect_identical(backend, "metal")
            metal_group_test_builder(record)
        },
        precompute_knn_file_cagra = function(...) stop("full index fallback"),
        .package = "fastEmbedR")
    graph <- precompute_knn_selected_cagra(data, 1L, output, selection,
        0L, NULL, FALSE, 2L, NULL, FALSE, 256 * 1024^2, "f32")

    expect_true(graph$validated)
    expect_identical(graph$backend, "metal")
    expect_identical(graph$method, "faissr_native_metal_cagra_file_query")
    expect_identical(graph$device_ids, 0L)
    expect_equal(graph$source_read_and_upload_seconds, 2)
    expect_equal(graph$build_seconds, 4)
    expect_equal(graph$search_timing$query_read_seconds, 1.2)
    expect_equal(graph$search_timing$native_search_seconds, 1.8)
    expect_equal(graph$resources$query_staging_bytes, 512)
    expect_equal(graph$resources$search_and_merge_bytes_estimate, 1200)
    expect_equal(record$groups, rbind(c(1, 4), c(5, 3)))
    expect_equal(record$queries, cbind(rep(c(1, 5), each = 3),
        rep(c(1, 4, 7), 2), rep(c(3, 3, 1), 2)))
    expect_length(record$active, 0L)
    expect_equal(readBin(graph$indices_path, "integer", n = 7L,
        size = 4L, endian = "little"), c(2L, 1L, 2L, 5L, 4L, 5L, 6L))
    expect_equal(readBin(graph$distances_path, "numeric", n = 7L,
        size = 4L, endian = "little"), c(1, 1, 2, 2, 2, 3, 8))
    expect_equal(sort(list.files(root)),
        sort(c("input.f32", "graph.indices.u32", "graph.distances.f32")))
})

test_that("grouped Metal discards partial output after a backend mismatch", {
    root <- tempfile("metal-groups-failure-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE), add = TRUE)
    data <- metal_group_test_source(root)
    record <- new.env(parent = emptyenv())
    testthat::local_mocked_bindings(
        file_cagra_sharded_builder = function(backend)
            metal_group_test_builder(record, failed = TRUE),
        precompute_knn_file_cagra = function(...) stop("full index fallback"),
        .package = "fastEmbedR")
    call <- function(checkpoint = FALSE,
            selection = metal_group_test_selection())
        precompute_knn_selected_cagra(data, 1L, file.path(root, "graph"),
            selection, 0L, NULL, checkpoint, 2L, NULL, FALSE, 256 * 1024^2,
            "f32")
    expect_error(call(TRUE), "requires checkpointing off")
    invalid <- metal_group_test_selection()
    invalid$resources$n_shards <- 7L
    expect_error(call(selection = invalid), "Invalid faissR grouped")
    expect_length(record$queries, 0L)
    expect_error(call(), "changed backend or rebuilt")
    expect_length(record$active, 0L)
    expect_identical(list.files(root, all.files = TRUE, no.. = TRUE),
        "input.f32")
})

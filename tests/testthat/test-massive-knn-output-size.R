test_that("landmark KNN finalization reports short output files", {
    root <- tempfile("massive-knn-size-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE), add = TRUE)
    paths <- c(indices = file.path(root, "index.u32"),
        distances = file.path(root, "distance.f32"))
    parts <- paste0(paths, ".part")
    writeBin(as.integer(1:3), parts[[1L]], size = 4L)
    writeBin(as.numeric(1:3), parts[[2L]], size = 4L)
    expect_error(fastEmbedR:::massive_knn_finish(
        NULL, NULL, parts, paths, 2, 3),
        "expected 24 bytes per file; observed 12, 12")
    expect_false(any(file.exists(paths)))
})

test_that("sharded CAGRA preserves high row offsets and graph ID widths", {
    skip_if_not(Sys.info()[["sysname"]] == "Linux")
    root <- tempfile("wide-cagra-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE), add = TRUE)
    sparse_tail <- function(path, bytes, write) {
        stream <- file(path, "wb")
        on.exit(close(stream))
        seek(stream, bytes, rw = "write")
        write(stream)
    }
    for (width in c(4L, 8L)) {
        n <- if (width == 4L) 2^31 + 4 else 2^32 + 4
        query <- n - 1
        prefix <- file.path(root, paste0("knn-", width))
        source <- paste0(prefix, ".f32")
        sparse_tail(source, (n - 2) * 4, function(stream) {
            writeBin(c(1, 2), stream, size = 4L, endian = "little")
        })
        data <- massive_matrix(source, n, 1L)
        paths <- testthat::with_mocked_bindings(
            massive_knn_paths(prefix, n * 2L * (width + 4L),
                index_bytes = width),
            massive_disk_available_cpp = function(path) 2^50,
            .package = "fastEmbedR")
        expect_identical(paths[[1L]], paste0(prefix, ".indices.u", width * 8))
        parts <- stats::setNames(paste0(paths, ".part"), names(paths))
        sparse_tail(parts[[1L]], (query - 1) * 2 * width - 1, function(stream)
            writeBin(as.raw(0), stream))
        sparse_tail(parts[[2L]], (query - 1) * 2 * 4 - 1, function(stream)
            writeBin(as.raw(0), stream))
        search <- function(view, first, count) {
            expect_identical(first, 1L)
            expect_identical(view$first, query)
            expect_equal(massive_read_rows(view, 1, count), matrix(c(1, 2)))
            list(indices = rbind(1:2, 2:1),
                distances = rbind(c(.25, .5), c(.25, .5)),
                backend_used = "cuda_cuvs_cagra_file_query",
                index_reused = TRUE)
        }
        neighbors <- file_cagra_shard_query(list(query_batch = search),
            data, query, 2L, reference_first = n - 3, metal = FALSE)
        massive_merge_knn_shard_cpp(parts[[1L]], parts[[2L]],
            neighbors$indices, neighbors$distances, query, n - 3, 4,
            n, 2L, TRUE)
        massive_knn_finish(NULL, NULL, parts, paths, n, 2L)
        expect_equal(file.size(paths), n * 2 * c(width, 4))
        last <- massive_read_graph_edges_cpp(paths[[1L]], paths[[2L]],
            n, 2L, "stream", query, 2L, 256, "distance")
        expect_identical(last$to, n + c(-3, -2, -2, -3))
        expect_identical(last$distance, c(.25, .5, .25, .5))
        expect_error(massive_knn_paths(prefix, n * 2 * (16 - width),
            index_bytes = 12L - width), "different index width")
        expect_identical(file_cagra_audit_rows(1L, n), 1L)
    }
})

test_that("file-backed KNN reports wide counts to the native selector", {
    n <- 2^32 + 1
    previous <- options(fastEmbedR.cuda_knn_method = "cagra_sharded")
    on.exit(options(previous), add = TRUE)
    native <- faissr_knn_select_cpp
    selected <- testthat::with_mocked_bindings(
        fastembedr_knn_selection("cuda", n, 96L, 30L, "euclidean", 0.99,
            file_backed = TRUE, memory_limit_bytes = 22 * 2^30),
        resolve_embedding_backend = identity,
        massive_available_ram_bytes = function() 22 * 2^30,
        faissr_knn_select_cpp = function(request) {
            expect_identical(request$n_reference, n)
            expect_identical(request$n_query, n)
            request$cuda_free_bytes <- 16 * 2^30
            native(request)
        },
        .package = "fastEmbedR")
    expect_identical(selected$method, "cagra_sharded")
    expect_identical(selected$resources$builder, "nn_descent")
    expect_equal(selected$resources$output_bytes, n * 30 * 12)
})

test_that("wide CAGRA publication never replaces a competing graph file", {
    skip_if_not(Sys.info()[["sysname"]] == "Linux")
    root <- tempfile("wide-cagra-publication-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE), add = TRUE)
    n <- 2^32 + 4
    data <- massive_synthetic_matrix(n, 1L)
    selection <- list(backend = "cuda", resources = list(output_bytes = 24 * n))
    link <- massive_graph_publication_link
    other <- file.path(root, "peer.cagra-stage-owned-by-another-call")
    dir.create(other)
    run <- function(stem, mode) {
        prefix <- file.path(root, stem)
        testthat::with_mocked_bindings(
            precompute_knn_file_cagra_sharded(
                data, 2L, prefix, selection, 0L, NULL, FALSE),
            massive_disk_available_cpp = function(path) 2^50,
            run_file_cagra_sharded = function(data, k, output, ...) {
                expect_true(dir.exists(output$work))
                expect_identical(dirname(output$work), root)
                writeBin(as.raw(1), output$paths[[1L]])
                if (mode == "cancelled") stop(structure(
                    list(message = "Stopped during staged write", call = NULL),
                    class = c("interrupt", "condition")))
                writeBin(as.raw(2), output$paths[[2L]])
                graph <- list(validated_input_identity =
                    massive_checkpoint_input_files_identity(output$paths))
                file_cagra_publish_staged(graph, output)
            },
            massive_graph_publication_link = function(from, to) {
                if (mode == "competing" &&
                    endsWith(to, ".distances.f32")) writeBin(as.raw(9), to)
                link(from, to)
            }, .package = "fastEmbedR")
    }
    expect_error(run("competing", "competing"), "without replacing a file")
    expect_false(file.exists(file.path(root, "competing.indices.u64")))
    expect_identical(readBin(file.path(root, "competing.distances.f32"),
        "raw", 1L), as.raw(9))
    interrupted <- tryCatch(run("cancelled", "cancelled"), interrupt = identity)
    expect_s3_class(interrupted, "interrupt")
    expect_false(any(file.exists(file.path(root,
        c("cancelled.indices.u64", "cancelled.distances.f32")))))
    graph <- run("completed", "completed")
    expect_identical(graph$indices_path,
        file.path(root, "completed.indices.u64"))
    expect_identical(graph$values_path,
        file.path(root, "completed.distances.f32"))
    paths <- c(graph$indices_path, graph$values_path)
    expect_identical(graph$validated_input_identity,
        massive_checkpoint_input_files_identity(paths))
    expect_error(run("completed", "cancelled"), "KNN output or partial")
    expect_identical(lapply(paths, readBin, what = "raw", n = 1L),
        list(as.raw(1), as.raw(2)))
    expect_identical(list.dirs(root, recursive = FALSE), other)
})

test_that("exact audits retain query rows and IDs above signed 32 bits", {
    n <- 2^32 + 4
    data <- massive_synthetic_matrix(n, 1L)
    setup <- list(workers = 1L, resources = list(reference_chunk_rows = 128L,
        chunk_rows = 2L, memory_limit_bytes = 256 * 1024^2))
    sampled <- numeric()
    observed <- testthat::with_mocked_bindings(
        suppressMessages(massive_full_knn_audit(list(k = 2L), data, 4L, setup)),
        massive_exact_audit_batch = function(query, reference, rows, ...) {
            sampled <<- c(sampled, rows)
            list(indices = matrix(rep(n - c(1, 2), each = length(rows)),
                ncol = 2L),
                distances = matrix(rep(c(.25, .5), each = length(rows)),
                    ncol = 2L),
                backend_used = "faiss_cpu_stream_exact", exact = TRUE)
        },
        massive_read_graph_edges = function(graph, first, n_rows) {
            expect_true(first %in% sampled)
            list(to = n - c(1, 2), distance = c(.25, .5))
        }, .package = "fastEmbedR")
    expect_identical(massive_full_knn_audit_rows(17L, 4L), c(3L, 7L, 11L, 15L))
    expect_identical(sampled, floor(n * c(1, 3, 5, 7) / 8) + 1)
    expect_gt(max(sampled), .Machine$integer.max)
    expect_identical(observed$audit_sample_rows, sampled)
    expect_identical(observed$audit_row_recall, rep(1, length(sampled)))
    expect_true(observed$recall_audited)
})

test_that("wide CAGRA audits its private graph before final publication", {
    skip_if_not(Sys.info()[["sysname"]] == "Linux")
    root <- tempfile("wide-cagra-audit-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE), add = TRUE)
    n <- 2^32 + 4
    source <- massive_synthetic_matrix(n, 1L)
    selection <- list(backend = "cuda",
        resources = list(output_bytes = 24 * n, n_shards = 3L))
    prefix <- file.path(root, "knn")
    finals <- paste0(prefix, c(".indices.u64", ".distances.f32"))
    run <- function(fail) {
        testthat::with_mocked_bindings(
            precompute_knn_file_cagra_sharded(
                source, 2L, prefix, selection, 2L, NULL, FALSE),
            massive_disk_available_cpp = function(path) 2^50,
            file_cagra_shard_fit = function(...)
                list(timing = c(upload = 0, build = 0, search = 0,
                    write = 0, query_read = 0, native_search = 0),
                    params = list(), device = 0L, staging = 0),
            massive_knn_finish = function(indices, distances, parts, paths,
                    nrow, k) {
                for (path in paths) writeBin(as.raw(1:4), path)
            },
            massive_file_cagra_graph = function(data, output, ...) {
                paths <- massive_external_graph_paths(output, n, "distance")
                list(validated_input_identity =
                    massive_checkpoint_input_files_identity(paths))
            },
            massive_full_knn_audit = function(graph, data, audit_rows, setup) {
                expect_identical(audit_rows, 2L)
                expect_true(all(file.exists(
                    graph$validated_input_identity$paths)))
                expect_false(any(file.exists(finals)))
                if (fail) stop("Exact audit interrupted")
                graph$recall_audited <- TRUE
                graph
            }, .package = "fastEmbedR")
    }
    expect_error(run(TRUE), "Exact audit interrupted")
    expect_identical(list.files(root), character())
    graph <- run(FALSE)
    expect_true(graph$recall_audited)
    expect_true(all(file.exists(finals)))
})

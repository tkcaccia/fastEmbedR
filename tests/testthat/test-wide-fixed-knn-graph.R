write_fixed_graph_ids <- function(path, ids, width) {
    words <- floor(outer(256^(seq_len(width) - 1L), ids,
        function(place, value) value / place))
    writeBin(as.raw(words %% 256), path)
}

test_that("fixed graph import and previews preserve uint64 storage", {
    prefix <- tempfile("fixed-graph-u64-")
    index <- paste0(prefix, ".indices.u64")
    values <- paste0(prefix, ".distances.f32")
    on.exit(unlink(c(index, values)), add = TRUE)
    ids <- c(2, 3, 1, 3, 1, 2)
    write_fixed_graph_ids(index, ids, 8L)
    writeBin(seq_along(ids) / 2, values, size = 4L, endian = "little")
    graph <- massive_knn_graph(prefix, 3L, 2L)
    expect_true(graph$validated)
    expect_identical(graph$storage, "wide_fixed_knn")
    expect_identical(graph$index_dtype, "uint64")
    expect_identical(graph$indices_file_bytes, 48)
    expect_identical(graph$values_file_bytes, 24)
    expect_equal(graph$last_row_offset_bytes, 32)
    expect_identical(massive_read_graph_edges(graph, 1L, 3L),
        list(from = rep(as.double(1:3), each = 2L), to = ids,
            distance = seq_along(ids) / 2))
    plan <- massive_graph_partitions(graph, max_bytes = 48)
    expect_identical(plan$rows_per_partition, 1)
    expect_identical(massive_read_graph_partition(plan, 3L)$to, c(1, 2))
    expect_error(massive_graph_partitions(graph, max_bytes = 47),
        "fit one row")
    ids[2L] <- ids[1L]
    write_fixed_graph_ids(index, ids, 8L)
    expect_error(massive_knn_graph(prefix, 3L, 2L), "duplicate")
    ids[2L] <- 1
    write_fixed_graph_ids(index, ids, 8L)
    expect_error(massive_knn_graph(prefix, 3L, 2L), "self edges")
})

test_that("fixed graph readers keep high rows and IDs exact", {
    skip_if_not(Sys.info()[["sysname"]] == "Linux")
    prefix <- tempfile("wide-fixed-graph-")
    values <- paste0(prefix, ".distances.f32")
    on.exit(unlink(paste0(prefix,
        c(".indices.u32", ".indices.u64", ".distances.f32"))), add = TRUE)
    for (width in c(4L, 8L)) {
        start <- if (width == 4L) 2^31 + 1 else 2^32 + 1
        n <- start + 1
        want <- c(n, start)
        index <- paste0(prefix, if (width == 4L) ".indices.u32" else
            ".indices.u64")
        file <- file(index, "wb")
        seek(file, where = (start - 1) * width, rw = "write")
        write_fixed_graph_ids(file, want, width)
        close(file)
        file <- file(values, "wb")
        seek(file, where = (start - 1) * 4, rw = "write")
        writeBin(c(1, 2), file, size = 4L, endian = "little")
        close(file)
        for (access in c("stream", "mmap")) {
            got <- massive_read_graph_edges_cpp(index, values, n, 1L,
                access, start, 2L, 48, "distance")
            expect_identical(got,
                list(from = start + 0:1, to = want, distance = c(1, 2)))
        }
        expect_error(massive_read_graph_edges_cpp(index, values, n, 1L,
            "stream", start, 2L, 47, "distance"), "byte limit")
    }
})

test_that("CSR validation and previews use the stored index width", {
    prefix <- tempfile("csr-graph-u64-")
    paths <- paste0(prefix, c(".offsets.u64", ".indices.u64", ".weights.f32"))
    on.exit(unlink(paths), add = TRUE)
    ids <- c(2, 3, 1, 3, 1, 2)
    weights <- seq_along(ids) / 8
    write_fixed_graph_ids(paths[1L], c(0, 2, 4, 6), 8L)
    write_fixed_graph_ids(paths[2L], ids, 8L)
    writeBin(weights, paths[3L], size = 4L, endian = "little")
    graph <- massive_csr_graph(prefix, 3L)
    expect_true(graph$validated)
    expect_identical(graph$storage, "wide_csr")
    expect_identical(graph$index_dtype, "uint64")
    expect_identical(graph$offset_dtype, "uint64")
    expect_identical(graph$max_degree, 2)
    expect_identical(head(graph, 3L), list(from = rep(c(1, 2, 3), each = 2L),
        to = ids, weight = weights))
    partition <- massive_graph_partitions(graph, 48)
    expect_identical(massive_read_graph_partition(partition, 2)$to, c(1, 3))
    graph$weight_method <- "tsne_compact_affinity"
    graph$symmetrized <- TRUE
    expect_error(massive_tsne_validate_graph_init(graph, NULL, "cuda"),
        "must be a matching file-backed")
    write_fixed_graph_ids(paths[2L], c(3, 2, ids[-(1:2)]), 8L)
    expect_error(massive_csr_graph(prefix, 3L), "invalid targets")
})

test_that("CPU t-SNE fits the same 2D and 3D layouts with wide CSR IDs", {
    work <- tempfile("tsne-csr-width-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    n <- 12L
    rows <- seq_len(n)
    ids <- as.vector(vapply(rows, function(row)
        sort(c((row - 2L) %% n + 1L, row %% n + 1L)), integer(2)))
    create_graph <- function(width) {
        prefix <- file.path(work, paste0("graph-", width))
        write_fixed_graph_ids(paste0(prefix, ".offsets.u64"), (0:n) * 2, 8L)
        suffix <- if (width == 8L) ".indices.u64" else ".indices.u32"
        write_fixed_graph_ids(paste0(prefix, suffix), ids, width)
        writeBin(rep(1 / (2 * n), 2 * n), paste0(prefix, ".weights.f32"),
            size = 4L, endian = "little")
        graph <- massive_csr_graph(prefix, n, access = "stream")
        graph$weight_method <- "tsne_compact_affinity"
        graph$symmetrized <- TRUE
        graph
    }
    narrow <- create_graph(4L)
    wide <- create_graph(8L)
    for (dims in 2:3) {
        input <- file.path(work, paste0("init-", dims, ".f32"))
        writeBin(sin(seq_len(n * dims)), input, size = 4L, endian = "little")
        init <- massive_matrix(input, n, dims)
        fit <- function(graph, name) massive_tsne_optimize(graph, init,
            file.path(work, paste0(name, "-", dims, ".f32")),
            early_exaggeration_iter = 1L, n_iter = 2L, learning_rate = 1,
            memory_limit = "2GB", n.cores = 2L)
        reference <- fit(narrow, "reference")
        candidate <- fit(wide, "wide")
        expect_equal(reference$resources$graph_bytes,
            sum(narrow$file_identity$bytes))
        expect_equal(candidate$resources$graph_bytes,
            sum(wide$file_identity$bytes))
        expect_identical(reference$resources$optimizer_row_bits, 32L)
        expect_identical(candidate$resources$optimizer_row_bits, 32L)
        expect_identical(candidate$graph_index$row_id_dtype, "uint64")
        expect_identical(massive_read_rows(candidate, 1L, n),
            massive_read_rows(reference, 1L, n))
    }
})

test_that("public CPU UMAP preserves narrow fits with uint64 graph IDs", {
    work <- tempfile("umap-csr-width-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    n <- 12L
    ids <- vapply(seq_len(n), function(row)
        sort(c((row - 2L) %% n + 1L, row %% n + 1L)), integer(2))
    make_graph <- function(width) {
        prefix <- file.path(work, paste0("fuzzy-", width))
        paths <- paste0(prefix, c(".offsets.u64", paste0(".indices.u", width),
            ".weights.f32"))
        write_fixed_graph_ids(paths[[1L]], (0:n) * 2, 8L)
        write_fixed_graph_ids(paths[[2L]], c(ids), width / 8L)
        writeBin(rep(1, 2L * n), paths[[3L]], size = 4L, endian = "little")
        graph <- massive_csr_graph(prefix, n)
        manifest <- list(version = 1L, method = "umap_fuzzy_union",
            n_vertices = graph$n_vertices, n_edges = graph$n_edges,
            max_degree = graph$max_degree, source_k = 2L,
            hashes = massive_graph_hash(graph$file_identity))
        saveRDS(manifest, paste0(prefix, ".fuzzy.rds"))
        massive_fuzzy_graph(prefix, n)
    }
    narrow <- make_graph(32L)
    wide <- make_graph(64L)
    for (dims in 2:3) {
        path <- file.path(work, paste0("init-", dims, ".f32"))
        writeBin(sin(seq_len(n * dims)), path, size = 4L, endian = "little")
        init <- massive_matrix(path, n, dims)
        expect_null(massive_umap_plan_storage(NULL, "cuda", wide,
            init, "managed"))
        for (update in c("sgd", "synchronized")) {
            fit <- function(graph, name) umap(graph, n_components = dims,
                init = init, output = file.path(work,
                    paste0(name, "-", update, "-", dims, ".f32")),
                backend = "cpu", cpu_update = update, chunk_rows = 3L,
                n.cores = if (update == "sgd") 1L else 2L, seed = 3L,
                memory_limit = "1GB", storage = "file_backed")
            old <- suppressMessages(fit(narrow, "narrow"))
            new <- suppressMessages(fit(wide, "wide"))
            expect_identical(old$resources$optimizer_row_bits, 32L)
            expect_identical(new$resources$optimizer_row_bits, 32L)
            expect_identical(new$graph_index$row_id_dtype, "uint64")
            expect_equal(new$resources$graph_bytes - old$resources$graph_bytes,
                8 * n)
            expect_identical(new$updates, old$updates)
            expect_identical(massive_read_rows(new, 1L, n),
                massive_read_rows(old, 1L, n))
        }
    }
})

test_that("bucketed UMAP writes 32-bit IDs for a small graph", {
    work <- tempfile("umap-wide-builder-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    n <- 17L
    k <- 3L
    ids <- vapply(seq_len(n), function(row) {
        (row + c(-2L, 0L, 3L)) %% n + 1L
    }, integer(k))
    distances <- rep(c(0.25, 0.5, 2), n) +
        rep(seq_len(n) / n, each = k)
    build <- function(width) {
        input <- file.path(work, paste0("knn-", width))
        output <- file.path(work, paste0("fuzzy-", width))
        write_fixed_graph_ids(paste0(input, ".indices.u", width), c(ids),
            width / 8L)
        writeBin(distances, paste0(input, ".distances.f32"), size = 4L,
            endian = "little")
        knn <- massive_knn_graph(input, n, k)
        graph <- suppressMessages(massive_umap_fuzzy_graph(knn, output,
            sort_method = "bucketed", memory_limit = "128MB", n.cores = 2L))
        expect_identical(graph$index_dtype, "uint32")
        expect_identical(graph$row_merge, "outgoing_incoming_row_blocks")
        expect_identical(massive_fuzzy_graph(output, n)$file_identity,
            graph$file_identity)
        massive_read_graph_edges(graph, 1, n)
    }
    narrow <- build(32L)
    wide <- build(64L)
    expect_identical(as.numeric(wide$to), as.numeric(narrow$to))
    expect_identical(wide[c("from", "weight")],
        narrow[c("from", "weight")])
})

test_that("one-call CPU UMAP preserves spectral fits across CSR widths", {
    # Test width parity independently of memory held by preceding tests.
    # tests/umap-cpu-cap.R checks the hard cap in a fresh R process.
    work <- tempfile("umap-wide-spectral-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    n <- 17L
    k <- 3L
    rows <- seq_len(n)
    path <- file.path(work, "source.f32")
    writeBin(as.numeric(t(cbind(sin(rows), cos(rows)))), path,
        size = 4L, endian = "little")
    source <- massive_matrix(path, n, 2L)
    ids <- vapply(rows, function(row)
        (row + c(-2L, 0L, 3L)) %% n + 1L, integer(k))
    distances <- rep(c(0.25, 0.5, 2), n) + rep(rows / n, each = k)
    fit <- function(width, dims) {
        prefix <- file.path(work, paste("knn", width, dims, sep = "-"))
        write_fixed_graph_ids(paste0(prefix, ".indices.u", width), c(ids),
            width / 8L)
        writeBin(distances, paste0(prefix, ".distances.f32"),
            size = 4L, endian = "little")
        graph <- massive_knn_graph(prefix, n, k)
        output <- file.path(work, paste0("umap-", width, "-", dims, ".f32"))
        suppressMessages(testthat::with_mocked_bindings(
            umap(source, n_neighbors = k, n_components = dims,
                backend = "cpu", n.cores = 2L, seed = 19L,
                keep_knn = TRUE, output = output, storage = "file_backed",
                memory_limit = "available", chunk_rows = 4L),
            precompute_knn = function(...) graph, .package = "fastEmbedR"))
    }
    for (dims in 2:3) {
        narrow <- fit(32L, dims)
        wide <- fit(64L, dims)
        expect_identical(narrow$parameters$n_epochs, 500L)
        expect_identical(wide$parameters$n_epochs, 500L)
        expect_identical(wide$updates, narrow$updates)
        resources <- wide$pipeline$initialization$resources
        expect_identical(resources$backend_used, "native_cpu_streamed_spectral")
        expect_identical(resources$index_dtype, "uint32")
        expect_identical(resources$multiply_precision, "float64")
        expect_identical(narrow$pipeline$initialization$resources$index_dtype,
            "uint32")
        expect_identical(readBin(wide$pipeline$init$path, "raw", n * dims * 4),
            readBin(narrow$pipeline$init$path, "raw", n * dims * 4))
        expect_identical(massive_read_rows(wide, 1L, n),
            massive_read_rows(narrow, 1L, n))

        graph <- wide$pipeline$graph
        parallel <- file.path(work, paste0("parallel-", dims, ".f32"))
        fitted <- massive_spectral_init_stream_cpp(graph$offsets_path,
            graph$indices_path, graph$weights_path, n, parallel,
            dims, 50L, 19L, 4L, 128 * 1024^2, cpu_workers = 2L)
        expect_identical(fitted$cpu_graph_workers, 2L)
        expect_identical(readBin(parallel, "raw", n * dims * 4),
            readBin(narrow$pipeline$init$path, "raw", n * dims * 4))
    }
})

test_that("UMAP can reuse raw fuzzy and binary starts across ID widths", {
    work <- tempfile("umap-raw-csr-init-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    n <- 17L
    k <- 3L
    ids <- vapply(seq_len(n), function(row)
        (row + c(-2L, 0L, 3L)) %% n + 1L, integer(k))
    distances <- rep(c(0.25, 0.5, 2), n) + rep(seq_len(n) / n, each = k)
    for (mode in c("fuzzy", "binary")) {
        graphs <- lapply(c(32L, 64L), function(width) {
            prefix <- file.path(work, paste(mode, width, sep = "-"))
            write_fixed_graph_ids(paste0(prefix, ".indices.u", width),
                c(ids), width / 8L)
            writeBin(distances, paste0(prefix, ".distances.f32"),
                size = 4L, endian = "little")
            graph <- massive_umap_fuzzy_graph(massive_knn_graph(prefix, n, k),
                paste0(prefix, "-graph"), memory_limit = "64MB",
                sort_method = "bucketed", graph_mode = mode)
            if (width == 32L) return(graph)
            legacy <- paste0(prefix, "-legacy")
            expect_true(all(file.copy(c(graph$offsets_path, graph$weights_path),
                paste0(legacy, c(".offsets.u64", ".weights.f32")))))
            edges <- massive_read_graph_edges(graph, 1L, n)
            write_fixed_graph_ids(paste0(legacy, ".indices.u64"), edges$to, 8L)
            result <- massive_csr_graph(legacy, n)
            result$symmetrized <- TRUE
            result$weight_method <- graph$weight_method
            result
        })
        for (dims in 2:3) {
            starts <- lapply(graphs, function(graph) {
                path <- file.path(work, paste0(paste(mode, graph$index_dtype,
                    dims, sep = "-"), ".f32"))
                start <- umap_init(graph, output = path, n_components = dims,
                    n.cores = 2L, seed = 19L, memory_limit = "64MB")
                expect_identical(start$backend, "cpu")
                expect_identical(start$graph_mode, mode)
                expect_identical(start$resources$index_dtype, graph$index_dtype)
                expect_identical(start$resources$cpu_graph_workers, 1L)
                expect_false(start$spectral_compression)
                expect_true(all(is.finite(
                    massive_read_rows(start$layout, 1, n))))
                start
            })
            bytes <- n * dims * 4
            expect_identical(readBin(starts[[1L]]$layout$path, "raw", bytes),
                readBin(starts[[2L]]$layout$path, "raw", bytes))
            fitted <- umap(graphs[[2L]], init = starts[[2L]]$layout,
                backend = "cpu", n_components = dims, storage = "file_backed",
                memory_limit = "1GB", graph_mode = mode,
                output = file.path(work, paste0(mode, "-fit-", dims, ".f32")))
            expect_true(all(is.finite(massive_read_rows(fitted, 1, n))))
        }
        path <- file.path(work, paste0(mode, "-rejected.f32"))
        for (backend in c("cuda", "metal")) {
            expect_error(umap_init(graphs[[2L]], output = path,
                backend = backend), "requires CPU")
        }
        other <- if (mode == "fuzzy") "binary" else "fuzzy"
        expect_error(umap_init(graphs[[2L]], output = path, graph_mode = other),
            "does not match")
        expect_false(file.exists(path))
    }
})

test_that("bounded CSR reads preserve wide sources and edge offsets together", {
    skip_if_not(Sys.info()[["sysname"]] == "Linux")
    work <- tempfile("csr-high-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    write_tail <- function(path, at, write) {
        con <- file(path, "wb")
        on.exit(close(con))
        seek(con, where = at, rw = "write")
        write(con)
    }
    prefix <- file.path(work, "fuzzy")
    for (row in c(2^31 + 3, 2^32 - 2, 2^32 + 3)) {
        width <- if (row + 1 <= 2^32 - 1) 4L else 8L
        start <- 2^32 + 7
        offsets <- paste0(prefix, ".offsets.u64")
        indices <- paste0(prefix, ".indices.u", 8L * width)
        weights <- paste0(prefix, ".weights.f32")
        ids <- c(row - 1, row + 1, row)
        write_tail(offsets, (row - 1)*8, function(con) {
            write_fixed_graph_ids(con, start + c(0, 2, 3), 8L)
        })
        write_tail(indices, start*width, function(con) {
            write_fixed_graph_ids(con, ids, width)
        })
        write_tail(weights, start*4, function(con) {
            writeBin(c(.25, .5, .75), con, size = 4L, endian = "little")
        })
        expect_identical(massive_external_graph_paths(prefix, row + 1,
            "weight", csr = TRUE), c(offsets, indices, weights))
        for (access in c("stream", "mmap")) {
            got <- massive_read_csr_graph_edges_cpp(offsets, indices,
                weights, row + 1, access, row, 2L, 72)
            expect_identical(got, list(from = row + c(0, 0, 1),
                to = ids, weight = c(.25, .5, .75)))
        }
        expect_error(massive_read_csr_graph_edges_cpp(offsets, indices,
            weights, row + 1, "stream", row, 2L, 71), "byte limit")
        layout <- file.path(work, "spectral.f32")
        expect_error(massive_spectral_init_stream_cpp(offsets, indices,
            weights, row + 1, layout, 2L, 1L, 11L, 8L, 1024),
            "exceeds RAM budget")
        identity <- massive_checkpoint_input_files_identity(
            c(offsets, indices, weights))
        prepared <- structure(list(storage = "wide_csr", validated = TRUE,
            symmetrized = TRUE, weight_method = "umap_fuzzy_union",
            n_vertices = row + 1, index_dtype = paste0("uint", 8L * width),
            offsets_path = offsets, indices_path = indices,
            weights_path = weights, validated_input_identity = identity),
            class = "fastEmbedR_massive_graph")
        expect_error(testthat::with_mocked_bindings(
            umap_init(prepared, output = layout, n_components = 3L,
                backend = "cpu", memory_limit = 1024, n.cores = 1L),
            massive_disk_available_cpp = function(path) 1e15,
            .package = "fastEmbedR"), "exceeds RAM budget")
        expect_false(file.exists(layout))
        expect_false(file.exists(paste0(layout, ".part")))
    }
})

test_that("global fuzzy and affinity sorts write narrow IDs when possible", {
    work <- tempfile("global-graph-width-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    n <- 12L
    k <- 4L
    ids <- as.numeric(t(outer(seq_len(n), seq_len(k),
        function(i, j) (i + j - 1L) %% n + 1L)))
    fits <- lapply(c(4L, 8L), function(width) {
        prefix <- file.path(work, paste0("knn-", width))
        write_fixed_graph_ids(paste0(prefix, ".indices.u", width * 8L),
            ids, width)
        writeBin(rep(seq_len(k) / k, n), paste0(prefix, ".distances.f32"),
            size = 4L, endian = "little")
        knn <- massive_knn_graph(prefix, n, k)
        directed <- massive_umap_memberships(knn)
        graphs <- list(
            massive_umap_fuzzy_graph(directed, paste0(prefix, "-fuzzy"),
                memory_limit = "64MB"),
            massive_tsne_affinities(knn, 2, paste0(prefix, "-affinity"),
                memory_limit = "64MB"))
        lapply(graphs, function(graph) {
            expect_identical(graph$index_dtype, "uint32")
            expect_lte(graph$sort_resources$peak_payload_bytes,
                graph$sort_resources$budget_bytes)
            massive_read_graph_edges(graph, 1L, n)
        })
    })
    expect_equal(fits[[1L]], fits[[2L]])
})

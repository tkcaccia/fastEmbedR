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

test_that("direct t-SNE rejects a changed saved KNN graph", {
    root <- tempfile("saved-direct-identity-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    n <- 40L
    k <- 30L
    prefix <- file.path(root, "knn")
    indices <- paste0(prefix, ".indices.u32")
    distances <- paste0(prefix, ".distances.f32")
    ids <- outer(seq_len(k), seq_len(n) - 1L, "+") %% n + 1L
    writeBin(as.integer(ids), indices, size = 4L, endian = "little")
    writeBin(rep(1, n * k), distances, size = 4L, endian = "little")
    original_time <- as.POSIXct("2000-01-01", tz = "UTC")
    Sys.setFileTime(distances, original_time)
    graph <- massive_knn_graph(prefix, n, k)
    direct <- function() massive_tsne_prepare_saved_knn(
        graph, k, NULL, "1GB", 1L, "cuda")
    expect_identical(direct()$file_identity,
        lapply(graph$validated_input_identity, `[`, 1L))
    Sys.sleep(0.02)
    writeBin(rep(2, n * k), distances, size = 4L, endian = "little")
    if (.Platform$OS.type != "windows") {
        Sys.setFileTime(distances, original_time)
        expect_identical(
            massive_checkpoint_file_identity(c(indices, distances)),
            graph$file_identity)
    }
    expect_error(direct(), "Graph changed since validation")
    expect_error(massive_tsne_saved_direct_ids(graph, k),
        "Graph changed since validation")
})

test_that("compact corrections cannot hide invalid original IDs", {
    n <- 41L
    k <- 30L
    ids <- as.integer(outer(seq_len(k), seq_len(n) - 1L, "+") %% n + 1L)
    ids[k] <- 1L
    path <- tempfile(fileext = ".u32")
    on.exit(unlink(path))
    writeBin(ids, path, size = 4L, endian = "little")
    patch <- list(rows = 1L, ids = matrix(32L), distances = matrix(1))
    expect_error(massive_read_compact_tsne_edges_cpp(path, n, 1, 1L,
        4096, patch), "Invalid original t-SNE neighbor IDs")
    ids[k] <- 31L
    writeBin(ids, path, size = 4L, endian = "little")
    edges <- massive_read_compact_tsne_edges_cpp(path, n, 1, 1L, 4096, patch)
    expect_equal(edges$to[k], 32)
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

test_that("compact graph reads keep unsigned IDs and wide offsets", {
    skip_on_os("windows")
    root <- tempfile("wide-tsne-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    write_tail <- function(path, n, first, targets, width) {
        con <- file(path, "wb")
        on.exit(close(con))
        seek(con, where = (first - 1) * 30 * width, rw = "write")
        words <- as.integer(vapply(seq_len(width / 2) - 1L, function(word) {
            floor(targets / 2^(16 * word)) %% 2^16
        }, numeric(length(targets))) |> t())
        writeBin(words, con, size = 2L, endian = "little")
        stopifnot((first + length(targets) / 30 - 1) == n)
    }
    shapes <- list(c(41, 4), c(41, 8), c(2^31 + 5, 4), c(2^31 + 5, 8),
        c(2^32 - 1, 4), c(2^32 - 1, 8), c(2^32, 8))
    for (shape in shapes) {
        n <- shape[[1L]]
        width <- shape[[2L]]
        dtype <- if (width == 4) "uint32" else "uint64"
        first <- n - 1
        first_edges <- c(seq_len(29L), n)
        final_edges <- c(seq_len(29L), first)
        path <- file.path(root, paste0("ids-", n))
        write_tail(path, n, first, c(first_edges, final_edges), width)
        x <- massive_tsne_direct_ids(path, n, 30L, 30, dtype)
        expect_identical(x$index_dtype, dtype)
        expect_equal(massive_tsne_graph_bytes(x), n * 30 * width)
        if (width == 8 || n > .Machine$integer.max) {
            init <- structure(list(nrow = n, ncol = 2L, format = "f32"),
                class = "fastEmbedR_massive_matrix")
            for (backend in c("metal", "cuda"))
                expect_error(massive_tsne_validate_graph_init(x, init, backend),
                    "signed 32-bit rows and uint32 IDs")
        }
        if (n == 41 && width == 4) {
            x$k <- x$storage <- x$edge_value <- NULL
        }
        partitions <- massive_graph_partitions(x, 30 * (24 + width))
        expect_equal(partitions$rows_per_partition, 1)
        expect_equal(massive_read_graph_partition(partitions, first)$to,
            first_edges)
        result <- massive_read_graph_edges(x, first, 2L)
        expect_equal(result$from, rep(c(first, n), each = 30))
        expect_equal(result$to, c(first_edges, final_edges))
        expect_equal(result$weight, rep(1 / (2 * n * 30), 60))
        expect_error(massive_read_graph_edges(x, n, 2L), "extent")
        expect_error(massive_read_graph_edges(x, 1, 10000000L), "byte limit")
        expect_error(massive_read_compact_tsne_edges_cpp(path, n, first,
            2L, 2 * 30 * (24 + width) - 1), "byte limit")
        wrong_width <- x
        wrong_width$index_dtype <- if (width == 4) "uint64" else "uint32"
        expect_error(massive_read_graph_edges(wrong_width, first, 2L),
            "stored width")
        write_tail(path, n, first, c(first_edges, final_edges[1:29], n),
            width)
        x <- massive_tsne_direct_ids(path, n, 30L, 30, dtype)
        expect_error(massive_read_graph_edges(x, first, 2L), "Invalid")
        unlink(path)
    }
})

resident_cpu_tsne_graph_fixture <- function(root, dims) {
    n <- 97L
    k <- 30L
    prefix <- file.path(root, "fixed")
    ids <- as.integer(outer(seq_len(k), seq_len(n) - 1L, "+") %% n + 1L)
    if (dims == 2L) {
        writeBin(ids, paste0(prefix, ".indices.u32"), size = 4L,
            endian = "little")
    } else {
        writeBin(as.integer(rbind(ids, 0L)), paste0(prefix, ".indices.u64"),
            size = 4L, endian = "little")
    }
    writeBin(rep(seq_len(k) / k, n), paste0(prefix, ".distances.f32"),
        size = 4L, endian = "little")
    coordinates <- file.path(root, "init.f32")
    writeBin(sin(seq_len(n * dims)) / 1000, coordinates, size = 4L,
        endian = "little")
    list(graph = massive_knn_graph(prefix, n, k),
        init = massive_matrix(coordinates, n, dims), n = n)
}

test_that("compact t-SNE preserves the width of a saved KNN graph", {
    root <- tempfile("saved-tsne-width-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE), add = TRUE)
    input <- resident_cpu_tsne_graph_fixture(root, 3L)
    coordinates <- file.path(root, "init-2d.f32")
    writeBin(rep(0, input$n * 2), coordinates, size = 4L, endian = "little")
    init <- massive_matrix(coordinates, input$n, 2L)
    for (backend in c("cuda", "metal")) {
        compact <- massive_tsne_prepare_saved_knn(input$graph, 30L,
            NULL, "1GB", 1L, backend)
        expect_identical(compact$index_dtype, "uint64")
        expect_equal(massive_tsne_graph_bytes(compact), input$n * 30 * 8)
        expect_equal(massive_read_graph_edges(compact, 1, 1L)$to, 2:31)
        expect_error(tsne(input$graph, perplexity = 30, backend = backend,
            Y_init = init, storage = "file_backed",
            output = file.path(root, "output.f32")),
            "signed 32-bit rows and uint32 IDs")
    }
})

test_that("public resident CPU t-SNE consumes a saved rank-30 graph", {
    root <- tempfile("public-resident-tsne-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    for (dims in 2:3) {
        work <- file.path(root, dims)
        dir.create(work)
        input <- resident_cpu_tsne_graph_fixture(work, dims)
        knn <- input$graph
        start <- input$init
        path <- file.path(work, "public.f32")
        fit <- tsne(knn, perplexity = 30, n_components = dims, Y_init = start,
            output = path, storage = "resident", backend = "cpu",
            n.cores = 2L, memory_limit = "2GB", learning_rate = 50,
            early_exaggeration_iter = 2L, n_iter = 3L, checkpoint = dims == 3L)
        ids <- massive_tsne_direct_ids(knn$indices_path, input$n, 30L, 30L,
            knn$index_dtype)
        ref <- massive_tsne_optimize(ids, start, file.path(work, "direct.f32"),
            early_exaggeration_iter = 2L, n_iter = 3L, learning_rate = 50,
            max_step_norm = 5, memory_limit = "2GB", n.cores = 2L)
        expect_s3_class(fit, "fastEmbedR_massive_matrix")
        expect_identical(fit$backend, "native_cpu_fft_resident_compact_knn_ids")
        expect_identical(fit$mode, "resident_graph")
        expect_identical(fit$resources$graph_access, "resident_ids")
        expect_identical(fit$resources$streaming_scope, "none")
        expect_false(fit$resources$attraction_lookahead)
        expect_false(fit$resources$attraction_premerged)
        expect_identical(fit$graph_index$row_id_dtype, knn$index_dtype)
        expect_equal(file.size(fit$path), 4 * input$n * dims)
        expect_true(all(is.finite(massive_read_rows(fit, 1L, input$n))))
        expect_identical(unname(tools::md5sum(fit$path)),
            unname(tools::md5sum(ref$path)))
        expect_length(Sys.glob(paste0(path, ".*")), 0L)
    }
})

test_that("resident CPU graph t-SNE validates scope and original files", {
    root <- tempfile("public-resident-tsne-guards-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    input <- resident_cpu_tsne_graph_fixture(root, 2L)
    path <- file.path(root, "output.f32")
    fit <- function(graph = input$graph, storage = "resident",
            backend = "cpu", perplexity = 30, ...) {
        tsne(graph, Y_init = input$init, perplexity = perplexity, output = path,
            storage = storage, backend = backend, memory_limit = "2GB", ...)
    }
    expect_error(fit(backend = "metal"), "requires the CPU backend")
    expect_error(fit(backend = "cuda"), "requires the CPU backend")
    expect_error(fit(perplexity = 29), "requires a validated rank-30 KNN")
    expect_error(fit(affinity_k = 90), "needs a data-matrix t-SNE fit")
    expect_error(fit(target_recall = .99), "Precomputed KNN cannot be retuned")
    expect_error(fit(storage = "file_backed"), "requires affinities")
    expect_error(fit(storage = "auto"), "requires affinities")
    values <- input$graph$values_path
    Sys.setFileTime(values, file.info(values)$mtime - 3600)
    expect_error(fit(), "Graph changed since validation")
    expect_false(file.exists(path))
})

test_that("ordinary weighted and in-memory t-SNE keep their storage routes", {
    root <- tempfile("tsne-existing-storage-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    input <- resident_cpu_tsne_graph_fixture(root, 2L)
    graph <- massive_tsne_affinities(input$graph, 30L,
        file.path(root, "weighted"), memory_limit = "2GB")
    streamed <- tsne(graph, Y_init = input$init, perplexity = 30,
        output = file.path(root, "streamed.f32"), backend = "cpu",
        storage = "file_backed", early_exaggeration_iter = 1L, n_iter = 1L,
        memory_limit = "2GB", n.cores = 1L)
    expect_identical(streamed$backend, "native_cpu_fft_graph_stream")
    expect_identical(streamed$mode, "out_of_core_graph")
    resident <- tsne(as.matrix(iris[1:40, 1:4]), perplexity = 5,
        storage = "resident", backend = "cpu", early_exaggeration_iter = 1L,
        n_iter = 1L, n.cores = 1L)
    expect_s3_class(resident, "fastEmbedR_embedding")
    expect_true(all(is.finite(resident$layout)))
})

test_that("premerged CPU t-SNE preserves mutual, one-way and hub rows", {
    root <- tempfile("cpu-tsne-premerge-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    n <- 101L
    one <- matrix(seq_len(n), 30L, n, byrow = TRUE)
    step <- c(-7:-1, 1:23)
    ids <- (one + step - 1L) %% n + 1L
    ids[30L, 40:60] <- 1L
    for (dims in 2:3) {
        path <- file.path(root, paste0("start", dims, ".f32"))
        writeBin(sin(seq_len(n * dims)) / 100, path, size = 4L,
            endian = "little")
        init <- massive_matrix(path, n, dims)
        fit <- function(width, early = 63L) {
            stem <- file.path(root, paste(dims, width, early, sep = "-"))
            payload <- if (width == 4L) ids else rbind(as.integer(ids), 0L)
            suffix <- if (width == 4L) ".indices.u32" else ".indices.u64"
            writeBin(as.integer(payload), paste0(stem, suffix), size = 4L,
                endian = "little")
            writeBin(rep(seq_len(30L) / 30, n), paste0(stem, ".distances.f32"),
                size = 4L, endian = "little")
            tsne(massive_knn_graph(stem, n, 30L), Y_init = init,
                perplexity = 30L,
                n_components = dims, backend = "cpu", storage = "resident",
                output = paste0(stem, ".f32"), memory_limit = "2GB",
                learning_rate = 50, early_exaggeration_iter = early,
                n_iter = 1L, n.cores = 2L)
        }
        narrow <- fit(4L)
        wide <- fit(8L)
        expect_identical(narrow$resources$attraction_premerged, dims == 2L)
        expect_false(wide$resources$attraction_premerged)
        if (dims == 2L)
            expect_false(fit(4L, 62L)$resources$attraction_premerged)
        expect_identical(unname(tools::md5sum(narrow$path)),
            unname(tools::md5sum(wide$path)))
    }
    ids[30L, 40L] <- ids[1L, 40L]
    expect_error(fit(4L, 64L), "duplicate neighbors")
})

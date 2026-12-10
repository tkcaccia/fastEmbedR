test_that("file-backed binary UMAP matches the resident neighbor union", {
    skip_if_not_installed("float")
    x <- matrix(c(0, 0.1, 1, 2, 4, 8, 13, 21))
    n <- nrow(x)
    d <- as.matrix(dist(x))
    diag(d) <- Inf
    ids <- t(apply(d, 1L, order))[, 1:3]
    distances <- matrix(d[cbind(rep(seq_len(n), times = 3L), c(ids))], n)
    paths <- tempfile("binary-umap-")
    dir.create(paths)
    on.exit(unlink(paths, recursive = TRUE))
    input <- file.path(paths, "knn")
    writeBin(as.integer(t(ids)), paste0(input, ".indices.u32"),
        size = 4L, endian = "little")
    writeBin(as.double(t(distances)), paste0(input, ".distances.f32"),
        size = 4L, endian = "little")
    knn <- massive_knn_graph(input, n, 3L)
    expected <- prepare_umap_knn(ids, distances, backend = "cpu",
        n.cores = 1L, graph_mode = "binary")$graph
    runs <- lapply(c("bucketed", "global"), function(sort) {
        prefix <- file.path(paths, sort)
        graph <- massive_umap_fuzzy_graph(knn, prefix,
            sort_method = sort, graph_mode = "binary", memory_limit = "128MB")
        edges <- massive_read_graph_edges(graph, 1L, n)
        expect_equal(edges$from, rep(seq_len(n), diff(expected$offsets)))
        expect_equal(edges$to, expected$neighbors + 1L)
        expect_equal(edges$weight, rep(1, length(edges$weight)))
        expect_identical(graph$weight_method, "umap_binary_union")
        massive_fuzzy_graph(prefix, n)
    })
    expect_identical(runs[[1L]]$weight_method, runs[[2L]]$weight_method)
    init_path <- file.path(paths, "init.f32")
    writeBin(sin(seq_len(n * 2L)) / 100, init_path, size = 4L,
        endian = "little")
    init <- massive_matrix(init_path, n, 2L)
    expect_error(umap(runs[[1L]], init = init,
        output = file.path(paths, "mismatch.f32"), graph_mode = "fuzzy"),
        "graph_mode.*match")
    fit <- umap(runs[[1L]], init = init,
        output = file.path(paths, "fit.f32"), graph_mode = "binary",
        storage = "file_backed", backend = "cpu", n.cores = 1L)
    expect_identical(fit$parameters$graph_mode, "binary")
    expect_true(all(is.finite(massive_read_rows(fit, 1L, n))))
})

test_that("one-call file-backed UMAP builds the requested binary graph", {
    skip_if_not_installed("faissR")
    x <- rbind(matrix(0, 34L, 2L), cbind(seq_len(66L), 1))
    paths <- tempfile("one-call-binary-umap-")
    dir.create(paths)
    on.exit(unlink(paths, recursive = TRUE))
    infile <- file.path(paths, "input.f32")
    writeBin(as.double(t(x)), infile, size = 4L, endian = "little")
    data <- massive_matrix(infile, nrow(x), ncol(x))
    fits <- lapply(c(FALSE, TRUE), function(checkpoint) {
        output <- file.path(paths, paste0(checkpoint, ".f32"))
        fit <- umap(data, n_neighbors = 30L, init = data,
            graph_mode = "binary", backend = "cpu", n.cores = 1L,
            storage = "file_backed", output = output, checkpoint = checkpoint,
            memory_limit = "256MB")
        expect_identical(fit$parameters$graph_mode, "binary")
        graph <- fit$pipeline$graph
        expect_identical(graph$weight_method, "umap_binary_union")
        if (is.function(get0("faissr_duplicate_graph_repairs",
            envir = asNamespace("faissR"), inherits = FALSE))) {
            expect_equal(fit$parameters$neighbor_repair$changed_rows, 34L)
            duplicate_edges <- massive_read_graph_edges(graph, 1L, 34L)
            bridges <- duplicate_edges$to == 35L
            expect_equal(sort(duplicate_edges$from[bridges]), seq_len(34L))
            expect_true(all(duplicate_edges$weight[bridges] == 1))
        }
        layout <- massive_read_rows(fit, 1L, nrow(x))
        expect_true(all(is.finite(layout)))
        layout
    })
    expect_identical(fits[[1L]], fits[[2L]])
})

resident_saved_knn_fixture <- function(root, n = 97L, repair = FALSE) {
    prefix <- file.path(root, "knn")
    row <- seq_len(n)
    ids <- cbind(row %% n + 1L, (row - 2L) %% n + 1L,
        ifelse(row %in% c(1L, 2L, n), (row + 2L) %% n + 1L, 1L))
    values <- matrix(rep(c(0.125, 0.25, 0.375), n), n, byrow = TRUE)
    values[1L, ] <- 0
    writeBin(as.integer(t(ids)), paste0(prefix, ".indices.u32"),
        size = 4L, endian = "little")
    writeBin(as.numeric(t(values)), paste0(prefix, ".distances.f32"),
        size = 4L, endian = "little")
    graph <- massive_knn_graph(prefix, n, 3L)
    if (repair) {
        graph$neighbor_repair <- list(slots = 1L, changed_rows = 1L,
            groups = 1L, scanned_zero_rows = 1L, search_passes = 1L,
            search_backend = "cpu_exact",
            source_graph = graph$validated_input_identity)
        graph$neighbor_corrections <- list(rows = 1L, ids = matrix(5L),
            distances = matrix(.75))
    }
    graph
}

test_that("resident CPU UMAP builds the corrected fuzzy graph in RAM", {
    root <- tempfile("resident-knn-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    x <- resident_saved_knn_fixture(root, repair = TRUE)
    before <- tools::md5sum(x$file_identity$paths)
    csr <- massive_umap_fuzzy_graph(x, file.path(root, "csr"),
        sort_method = "bucketed", memory_limit = "256MB", n.cores = 1L)
    for (d in 2:3) {
        run <- function(graph, path) umap(graph, output = path,
            n_components = d, storage = "resident", backend = "cpu",
            cpu_update = "synchronized", n.cores = 2L, seed = 27L,
            memory_limit = "256MB")
        ref <- run(csr, tempfile(tmpdir = root, fileext = ".f32"))
        output <- tempfile(tmpdir = root, fileext = ".f32")
        files <- list.files(root, all.files = TRUE)
        fit <- run(x, output)
        expect_identical(list.files(root, all.files = TRUE),
            sort(c(files, basename(output))))
        expect_identical(fit$mode, "resident_graph")
        expect_identical(fit$native_backend_used,
            "native_cpu_umap_resident_reciprocal")
        expect_identical(fit$resources$resident_input_encoding, "knn_float32")
        expect_equal(fit$parameters$graph_edge_positions, csr$n_edges)
        expect_equal(fit$graph_index$edge_positions, csr$n_edges)
        expect_equal(fit$parameters$n_epochs, 500L)
        expect_identical(fit$parameters$neighbor_repair, x$neighbor_repair)
        expect_identical(fit$source_identity, x$validated_input_identity)
        expect_equal(fit$resources$effective_cpu_workers, 2L)
        expect_equal(fit$resources$directed_csr_retained_bytes, 0)
        expect_equal(fit$resources$resident_spectral_iterations, 50L)
        expect_lte(fit$resources$estimated_peak_ram_bytes, 256 * 2^20)
        expect_gte(fit$resources$resident_input_seconds, 0)
        expect_gte(fit$graph_seconds, 0)
        expect_identical(fit$updates, ref$updates)
        expect_identical(unname(tools::md5sum(fit$path)),
            unname(tools::md5sum(ref$path)))
    }
    expect_identical(before, tools::md5sum(x$file_identity$paths))
})

test_that("resident KNN UMAP rejects unsupported inputs without a fallback", {
    root <- tempfile("resident-knn-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    x <- resident_saved_knn_fixture(root)
    out <- file.path(root, "out.f32")
    run <- function(data = x, update = "synchronized", ...) umap(data,
        output = out, backend = "cpu", cpu_update = update, n.cores = 2L,
        storage = "resident", ...)
    expect_error(run(update = "sgd"), "synchronized")
    expect_error(run(layout_storage = "mmap"), "in-memory layout")
    expect_error(run(checkpoint = TRUE), "cannot checkpoint")
    expect_error(run(init = "other"), "spectral start")
    expect_error(run(graph_mode = "binary"), "fuzzy")
    expect_error(run(memory_limit = "1MB"), "memory_limit|RAM budget")
    writeBin(0L, x$indices_path)
    expect_error(run(), "changed since validation")
    expect_false(file.exists(out))
})

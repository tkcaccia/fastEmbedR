test_that("Metal decodes reciprocal edges in spectral and optimizer order", {
    skip_if_not(embedding_metal_available_cpp())
    root <- tempfile("metal-pair-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE), add = TRUE)
    n <- 65539L
    k <- 30L
    i <- rep(seq_len(n) - 1L, each = k)
    ids <- as.integer((i + c(1:15, -(1:10), 1001:1005)) %% n + 1L)
    prefix <- file.path(root, "knn")
    writeBin(ids, paste0(prefix, ".indices.u32"), size = 4L, endian = "little")
    writeBin(rep(seq_len(k) / k, n), paste0(prefix, ".distances.f32"),
        size = 4L, endian = "little")
    x <- massive_knn_graph(prefix, n, k)
    workers <- test_workers(4L)
    # This fixture has three 32,768-row projection blocks.
    projection_workers <- min(workers, 3L)
    pair <- umap_pair_graph(x, file.path(root, "pair"), "1GB", workers)
    csr <- massive_umap_fuzzy_graph(x, file.path(root, "csr"),
        sort_method = "bucketed", n.cores = workers, memory_limit = "1GB")
    expect_equal(pair$n_edges, csr$n_edges)
    start <- function(g, name, d, limit = 2^30) {
        massive_spectral_init_stream_cpp(g$offsets_path,
            g$indices_path, g$weights_path, n,
            file.path(root, paste0(name, d, "-start.f32")),
            d, 4L, 33L, 8192L, limit, use_metal = TRUE,
            cpu_workers = if (name == "full") workers else 1L,
            reciprocal = identical(g$storage, "reciprocal"))
    }
    for (d in 2:3) {
        raw <- start(csr, "raw", d)
        full <- start(pair, "full", d)
        expect_equal(full$metal_projection_workers, projection_workers)
        expect_equal(full$cpu_graph_workers, workers)
        # Graph filling may release readers to stay within the process cap.
        expect_gte(full$metal_fill_workers, 1L)
        expect_lte(full$metal_fill_workers, projection_workers)
        expect_lte(full$memory_bytes_estimate, 2^30)
        expect_identical(full$graph_access, "decoded_shared")
        expect_true(full$metal_scaled_weights)
        expect_equal(full$metal_host_basis_bytes, n * (6 + d) * 8)
        expect_lte(full$metal_projection_scratch_bytes, 144 * 1024)
        serial <- start(pair, "serial", d)
        expect_equal(serial$metal_fill_workers, 1L)
        limit <- serial$memory_bytes_estimate - 4 * pair$n_edges
        stream <- start(pair, "stream", d, limit)
        paths <- c(raw$output, full$output, serial$output, stream$output)
        expect_equal(length(unique(tools::md5sum(paths))), 1L)
        expect_equal(c(full$metal_edge_slots, stream$metal_edge_slots), 1:2)
        expect_lte(stream$memory_bytes_estimate, limit)
        expect_false(stream$metal_scaled_weights)
        expect_equal(stream$metal_fill_workers, 1L)
        init <- massive_matrix(raw$output, n, d)
        run <- function(g, type) massive_umap_optimize(g, init,
            file.path(root, paste0(type, d, ".f32")), n_epochs = 8L,
            seed = 42L, backend = "metal", memory_limit = 2^30)
        control <- run(csr, "raw")
        fitted <- run(pair, "paired")
        expect_true(fitted$resources$reciprocal_graph)
        expect_identical(fitted$updates, control$updates)
        expect_true(all(is.finite(readBin(fitted$path, "numeric", n*d, 4L))))
    }
})

test_that("file-backed Metal bounds concurrent steps on a dense hub", {
    skip_if_not(embedding_metal_available_cpp())
    work <- tempfile("hub-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE))
    prefix <- file.path(work, "star")
    n <- 100003L
    # Include a weak hub below the threadgroup threshold. It needs
    # protection when an increased learning rate lowers the Q16 margin.
    first <- n - 25L - 129L
    second <- first + 25L
    offsets <- c(0L, cumsum(c(first - 1L, rep(1L, first - 1L),
        24L, rep(1L, 24L), 128L, rep(1L, 128L))))
    ids <- c(2L:first, rep(1L, first - 1L), (first + 2L):second,
        rep(first + 1L, 24L), (second + 2L):n, rep(second + 1L, 128L))
    writeBin(as.integer(rbind(offsets, 0L)), paste0(prefix, ".offsets.u64"),
        size = 4L, endian = "little")
    writeBin(ids, paste0(prefix, ".indices.u32"), size = 4L, endian = "little")
    w <- c(rep(1, length(ids) - 256L), rep(.5, 256L))
    writeBin(w, paste0(prefix, ".weights.f32"),
        size = 4L, endian = "little")
    graph <- massive_csr_graph(prefix, n)
    saveRDS(list(version = 1L, method = "umap_fuzzy_union",
        n_vertices = graph$n_vertices, n_edges = graph$n_edges,
        max_degree = graph$max_degree, source_k = graph$max_degree,
        hashes = massive_graph_hash(graph$file_identity)),
        paste0(prefix, ".fuzzy.rds"))
    start <- file.path(work, "init.f32")
    xy <- matrix(64, n, 2L)
    xy[c(1L, first + 1L), 1L] <- 64 + 655 / 65536
    writeBin(as.numeric(t(xy)), start, size = 4L, endian = "little")
    run <- function(rate) massive_umap_optimize(massive_fuzzy_graph(prefix, n),
        massive_matrix(start, n, 2L), file.path(work, paste0(rate, ".f32")),
        backend = "metal", n_epochs = 3L, negative_sample_rate = 5L,
        learning_rate = rate, memory_limit = 2^30)
    fit <- run(.25)
    expect_identical(fit$optimizer, "metal_cached_compact_sgd")
    expect_equal(fit$parameters$metal_guarded_vertices, 2)
    y <- readBin(fit$path, "numeric", 2L * n, 4L)
    expect_length(y, 2L * n)
    expect_true(all(is.finite(y)))
    expect_gt(max(abs(y - 64)), 0)
    expect_lt(max(abs(y - 64)), 64)
    expect_equal(run(8)$parameters$metal_guarded_vertices, 3)
})

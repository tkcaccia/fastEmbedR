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
    pair <- umap_pair_graph(x, file.path(root, "pair"), "1GB", 4L)
    csr <- massive_umap_fuzzy_graph(x, file.path(root, "csr"),
        sort_method = "bucketed", n.cores = 4L, memory_limit = "1GB")
    expect_equal(pair$n_edges, csr$n_edges)
    start <- function(g, name, d, limit = 2^30) {
        massive_spectral_init_stream_cpp(g$offsets_path,
            g$indices_path, g$weights_path, n,
            file.path(root, paste0(name, d, "-start.f32")),
            d, 4L, 33L, 8192L, limit, use_metal = TRUE,
            reciprocal = identical(g$storage, "reciprocal"))
    }
    for (d in 2:3) {
        raw <- start(csr, "raw", d)
        full <- start(pair, "full", d)
        limit <- full$memory_bytes_estimate - 4 * pair$n_edges
        stream <- start(pair, "stream", d, limit)
        paths <- c(raw$output, full$output, stream$output)
        expect_equal(length(unique(tools::md5sum(paths))), 1L)
        expect_equal(c(full$metal_edge_slots, stream$metal_edge_slots), 1:2)
        expect_lte(stream$memory_bytes_estimate, limit)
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

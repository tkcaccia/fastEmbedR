# Run in an isolated R process. A shared test runner may already exceed
# this total process budget before allocating any graph data.
library(fastEmbedR)

local({
    root <- tempfile("umap-cap-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    prefix <- file.path(root, "fixed")
    n <- 97L
    i <- rep(seq_len(n) - 1L, each = 3L)
    ids <- as.integer((i + c(1L, -1L, 3L)) %% n + 1L)
    writeBin(ids, paste0(prefix, ".indices.u32"), size = 4L, endian = "little")
    writeBin(rep(c(.1, .5, 1), n), paste0(prefix, ".distances.f32"),
        size = 4L, endian = "little")
    x <- massive_knn_graph(prefix, n, 3L)
    cap <- 256 * 2^20
    fit <- umap(x, output = file.path(root, "layout.f32"),
        backend = "cpu", n.cores = 2L, cpu_update = "synchronized",
        seed = 42L, memory_limit = cap)
    init <- fit$initialization$resources
    ram <- fit$resources
    stopifnot(isTRUE(init$reciprocal_graph),
        isTRUE(init$cpu_graph_cache_bytes > 0),
        isTRUE(init$memory_bytes_estimate <= cap),
        isTRUE(ram$cpu_graph_cache_bytes > 0),
        isTRUE(ram$estimated_peak_ram_bytes <= cap),
        isTRUE(ram$effective_cpu_workers == 2L),
        file.size(fit$path) == n * 8)
})

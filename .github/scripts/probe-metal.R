# Run one public operation per R session. A failed compiler session can
# otherwise obscure whether the next, unrelated pipeline works on its own.
.libPaths(c(Sys.getenv("FASTEMBEDR_PROBE_LIB"), .libPaths()))
suppressPackageStartupMessages(library(fastEmbedR))
operation <- match.arg(commandArgs(TRUE), c("knn", "umap", "tsne2", "tsne3"))
cat("Checking Metal", operation, "in process", Sys.getpid(), "\n")
set.seed(27)
n <- 96L
x <- matrix(rnorm(n * 6L), n)
if (operation == "knn") {
    fit <- precompute_knn(x, k = 7L, backend = "metal")
    stopifnot(identical(fit$execution_backend, "metal"))
} else if (operation == "umap") {
    ids <- outer(seq_len(n), c(-2L, -1L, 1L, 2L),
        function(i, j) as.integer((i + j - 1L) %% n + 1L))
    y <- umap_knn(ids, float::fl(matrix(1, n, 4L)),
        backend = "metal", n.cores = 1L)
    cfg <- attr(y, "fastEmbedR_config")
    stopifnot(identical(cfg$init_backend, "metal_csr_diffusion"),
        identical(cfg$optimizer_backend, "metal"),
        identical(dim(y), c(n, 2L)), all(is.finite(as.numeric(y))))
} else if (operation == "tsne3") {
    fit <- tsne(x, backend = "metal", n_components = 3L,
        perplexity = 5L, early_exaggeration_iter = 1L,
        n_iter = 1L, auto_config = FALSE, seed = 27L)
    stopifnot(identical(fit$parameters$repulsion, "fft_grid_3d_metal"),
        identical(dim(fit$layout), c(n, 3L)), all(is.finite(fit$layout)))
} else {
    # Only the file-backed 2D route uses the split fixed-point FFT grid.
    k <- 30L
    prefix <- tempfile("probe-")
    ids <- outer(seq_len(k), seq_len(n) - 1L, "+") %% n + 1L
    writeBin(as.integer(ids), paste0(prefix, ".indices.u32"),
        size = 4L, endian = "little")
    writeBin(rep(.25, n * k), paste0(prefix, ".distances.f32"),
        size = 4L, endian = "little")
    initial <- tempfile(fileext = ".f32")
    writeBin(rnorm(n * 2L, sd = .01), initial, size = 4L, endian = "little")
    fit <- tsne(massive_knn_graph(prefix, n, k), perplexity = k,
        Y_init = massive_matrix(initial, n, 2L), storage = "file_backed",
        output = tempfile(fileext = ".f32"), memory_limit = "2GB",
        early_exaggeration_iter = 1L, n_iter = 1L, n.cores = 1L,
        backend = "metal")
    y <- massive_read_rows(fit, 1L, n)
    stopifnot(grepl("^native_metal_fft_compact_.*ids$", fit$backend),
        identical(dim(y), c(n, 2L)), all(is.finite(y)))
}
cat("Metal", operation, "passed\n")

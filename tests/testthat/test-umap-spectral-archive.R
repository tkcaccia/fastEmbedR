test_that("the archive opener checks independent metadata without a device", {
    root <- tempfile("umap-archive-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE), add = TRUE)
    path <- file.path(root, "ordered.blocks")
    manifest <- file.path(root, "ordered.rds")
    sha <- function(file) unname(tools::sha256sum(file))
    writeBin(raw(64), path)
    spec <- list(schema = "fer-private-ordered-spectral-a2",
        encoding = "split", rows = 3, edges = 3, frames = 1, bytes = 64,
        compressed_sha256 = sha(path), csr_sha256 = rep(strrep("a", 64), 3L),
        graph_sha256 = strrep("b", 64), repair_sha256 = strrep("c", 64),
        workspace_cap = 2^28)
    saveRDS(spec, manifest, compress = FALSE)
    expected <- sha(manifest)
    open <- fastEmbedR::open_umap_spectral_archive
    ready <- open(path, manifest, expected)
    expect_s3_class(ready, "fastEmbedR_umap_spectral_archive")
    expect_null(ready$raw_graph)
    expect_error(open(path, manifest, strrep("0", 64)), "manifest SHA-256")
    expect_error(open(path, manifest, expected, prefetch = TRUE),
        "require direct I/O")
    writeBin(raw(63), path)
    expect_error(open(path, manifest, expected), "extent differs")
    saveRDS(spec[rev(names(spec))], manifest, compress = FALSE)
    expect_error(open(path, manifest, sha(manifest)), "Invalid ordered UMAP")
})

test_that("ordered CUDA reports cached or packed tail execution", {
    io <- list(direct_io = FALSE, prefetch = FALSE, tail_cache_bytes = 0)
    plan <- list(workers = 2L)
    fit <- list(ordered_graph_decode_workers = 2L,
        ordered_graph_auth_workers = 2L, cuda_streamed_edges_per_multiply = 0,
        ordered_spectral_decoder = "cached_csr", iterations = 50L)
    expect_null(ordered_spectral_validate_io(fit, io, plan))

    fit$cuda_streamed_edges_per_multiply <- 100
    fit$ordered_spectral_decoder <- "gpu_packed_tail"
    expect_error(ordered_spectral_validate_io(fit, io, plan), "decoder policy")
    fit$ordered_stream_packed_cuda <- list(prefetch = FALSE, products = 51L,
        frame_windows = 7L, unique_wire_reads = 7L)
    expect_null(ordered_spectral_validate_io(fit, io, plan))
    fit$ordered_stream_packed_cuda$unique_wire_reads <- 8L
    expect_error(ordered_spectral_validate_io(fit, io, plan), "frame-window")

    fit$ordered_graph_direct_io <- list(requested_cache_ceiling_bytes = 0,
        charged_cache_bytes = 0)
    fit$ordered_stream_packed_cuda$prefetch <- TRUE
    io$direct_io <- io$prefetch <- TRUE
    expect_null(ordered_spectral_validate_io(fit, io, plan))
    fit$ordered_stream_packed_cuda$products <- 50L
    expect_error(ordered_spectral_validate_io(fit, io, plan), "frame-window")
})

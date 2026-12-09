massive_tsne_packed_resources <- function(graph, init, path, memory_limit,
        backend, devices, workers) {
    if (!identical(backend, "cuda") || length(devices) != 1L ||
        !massive_tsne_is_direct(graph) || !isTRUE(init$ncol == 2L))
        stop("Packed t-SNE requires compact IDs and one 2D CUDA device.",
            call. = FALSE)
    if (!isTRUE(massive_tsne_packed_cuda_available_cpp()))
        stop("Packed t-SNE requires a Linux CUDA build with libcrypto.",
            call. = FALSE)
    if (workers < 3L) stop("Packed t-SNE requires at least three CPU workers.",
        call. = FALSE)
    if (!is.list(memory_limit)) stop("Supply RAM and VRAM caps for packed ",
        "CUDA t-SNE.", call. = FALSE)
    packed <- massive_tsne_packed_receipt(graph)
    grid <- massive_tsne_fft_grid(graph, backend, init$ncol)
    state_bytes <- graph$n_vertices * 24
    if (state_bytes / 3 > 0.8 * massive_disk_available_cpp(path))
        stop("Packed t-SNE output exceeds free disk space.", call. = FALSE)
    list(peak_ram = NA_real_, peak_vram = NA_real_,
        fft_grid_size = grid, state_bytes = state_bytes,
        device_memory_limit = floor(
            fastembedr_device_memory_limit(memory_limit)),
        packed_ram_cap = floor(massive_auto_memory_limit(memory_limit)),
        packed_graph = packed)
}

massive_tsne_packed_receipt <- function(graph) {
    packed <- graph$packed_graph
    digest <- function(value) is.character(value) && length(value) == 1L &&
        !is.na(value) && grepl("^[0-9a-f]{64}$", value)
    if (!is.list(packed) || !is.character(packed$path) ||
        length(packed$path) != 1L || is.na(packed$path) ||
        !digest(packed$source_sha256) || !digest(packed$payload_sha256))
        stop("Packed CUDA t-SNE needs an audited graph receipt.", call. = FALSE)
    if (!identical(packed$source_identity, graph$file_identity) ||
        !identical(packed$packed_identity,
            massive_checkpoint_input_files_identity(packed$path)))
        stop("Packed CUDA t-SNE graph changed from its audited receipt.",
            call. = FALSE)
    packed$path <- normalizePath(packed$path, winslash = "/", mustWork = TRUE)
    packed
}

massive_tsne_packed_result <- function(resources, fit) {
    resources$graph_access <- "packed_direct"
    resources$graph_feeder <- "packed_owner_pairs"
    resources$estimated_peak_ram_bytes <- fit$admitted_ram_bytes
    resources$estimated_peak_vram_bytes <- fit$admitted_vram_bytes
    resources$effective_cpu_workers <- fit$effective_cpu_workers
    fields <- c("packed_prepare_seconds", "packed_graph_bytes",
        "initializer_cache_release_advised_bytes",
        "packed_graph_physical_read_bytes", "packed_owner_tiles",
        "gradient_download_bytes", "optimizer_state_device_prefix_rows",
        "state_transfer_bytes")
    c(resources, fit[intersect(fields, names(fit))])
}

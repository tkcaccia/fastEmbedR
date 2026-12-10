massive_tsne_pack_corrected <- function(graph, output, tile_rows,
        memory_limit, disk_limit = "available") {
    if (!isTRUE(massive_tsne_packed_cuda_available_cpp()))
        stop("Packed t-SNE requires a Linux CUDA build with libcrypto.",
            call. = FALSE)
    if (!massive_tsne_is_direct(graph) || !isTRUE(graph$k == 30L) ||
        !identical(graph$index_dtype, "uint32")) stop(
        "Packing corrections requires a compact rank-30 uint32 graph.",
        call. = FALSE)
    corrections <- embedding_graph_corrections(graph)
    if (is.null(corrections) || !length(corrections$rows)) stop(
        "There are no t-SNE neighbor corrections to pack.", call. = FALSE)
    if (!is.character(output) || length(output) != 1L || is.na(output) ||
        !nzchar(output) || file.exists(output)) stop(
        "Specify a new packed t-SNE graph path.", call. = FALSE)
    output <- file.path(normalizePath(dirname(output), mustWork = TRUE),
        basename(output))
    massive_tsne_validate_direct_identity(graph)
    ram <- floor(massive_auto_memory_limit(memory_limit))
    correction_bytes <- as.double(utils::object.size(corrections))
    builder_ram <- ram - correction_bytes
    if (builder_ram < 1) stop(
        "Packed t-SNE corrections exceed the RAM budget.", call. = FALSE)
    free <- floor(0.8 * massive_disk_available_cpp(output))
    disk <- if (identical(disk_limit, "available")) free else
        min(free, floor(massive_memory_bytes(disk_limit)))
    correction_identity <- massive_checkpoint_signature(corrections)
    packed <- massive_tsne_pack_corrected_cpp(graph$indices_path,
        output, graph$n_vertices, tile_rows, builder_ram, disk, corrections)
    committed <- FALSE
    on.exit(if (!committed) unlink(output, expand = FALSE), add = TRUE)
    massive_tsne_validate_direct_identity(graph)
    if (!identical(corrections, embedding_graph_corrections(graph))) stop(
        "t-SNE corrections changed during graph packing.", call. = FALSE)
    graph$packed_graph <- c(packed, list(path = output,
        source_identity = graph$file_identity,
        correction_identity = correction_identity,
        packed_identity = massive_checkpoint_input_files_identity(output),
        correction_bytes = correction_bytes, ram_limit_bytes = ram,
        builder_ram_limit_bytes = builder_ram, disk_limit_bytes = disk))
    massive_tsne_packed_receipt(graph)
    committed <- TRUE
    graph
}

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
    massive_tsne_packed_corrections(graph, packed)
    packed$path <- normalizePath(packed$path, winslash = "/", mustWork = TRUE)
    packed
}

massive_tsne_packed_corrections <- function(graph, packed) {
    corrections <- embedding_graph_corrections(graph)
    if (is.null(corrections) && is.null(packed$correction_identity)) return()
    if (is.null(corrections) || !identical(packed$correction_identity,
        massive_checkpoint_signature(corrections))) stop(
        "Packed CUDA t-SNE corrections do not match the receipt.",
        call. = FALSE)
    disk <- c(packed$encoded_bytes, packed$disk_upper_bytes,
        packed$disk_limit_bytes)
    ram <- c(packed$builder_bytes, packed$builder_ram_limit_bytes,
        packed$ram_limit_bytes, packed$correction_bytes)
    if (!is.numeric(c(disk, ram)) || length(disk) != 3L || length(ram) != 4L ||
        any(!is.finite(c(disk, ram)) | c(disk, ram) <= 0) ||
        is.unsorted(disk) || ram[[1L]] > ram[[2L]] ||
        ram[[2L]] + ram[[4L]] != ram[[3L]] ||
        !identical(disk[[1L]], packed$packed_identity$bytes)) stop(
        "Packed CUDA t-SNE build resources do not match the receipt.",
        call. = FALSE)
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

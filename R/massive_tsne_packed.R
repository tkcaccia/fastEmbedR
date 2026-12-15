massive_tsne_pack_corrected <- function(graph, output, tile_rows,
        memory_limit, disk_limit = "available") {
    if (is.null(graph$neighbor_corrections)) stop(
        "There are no t-SNE neighbor corrections to pack.", call. = FALSE)
    massive_tsne_pack_ids(graph, output, tile_rows, memory_limit, disk_limit)
}

massive_tsne_pack_ids <- function(graph, output, tile_rows,
        memory_limit, disk_limit = "available") {
    if (!isTRUE(massive_tsne_packed_cuda_available_cpp()))
        stop("Packed t-SNE requires a Linux CUDA build with libcrypto.",
            call. = FALSE)
    if (!massive_tsne_is_direct(graph) || !isTRUE(graph$k == 30L)) stop(
        "Packing requires a compact rank-30 graph.", call. = FALSE)
    corrections <- embedding_graph_corrections(graph)
    corrected <- !is.null(corrections)
    if (corrected && (!length(corrections$rows) ||
        !identical(graph$index_dtype, "uint32") ||
        graph$n_vertices > .Machine$integer.max)) stop(
        "Packing corrections requires signed 32-bit rows and uint32 IDs.",
        call. = FALSE)
    if (!is.character(output) || length(output) != 1L || is.na(output) ||
        !nzchar(output) || file.exists(output)) stop(
        "Specify a new packed t-SNE graph path.", call. = FALSE)
    output <- file.path(normalizePath(dirname(output), mustWork = TRUE),
        basename(output))
    massive_tsne_validate_direct_identity(graph)
    ram <- floor(massive_auto_memory_limit(memory_limit))
    correction_bytes <- if (corrected)
        as.double(utils::object.size(corrections)) else 0
    builder_ram <- ram - correction_bytes
    if (builder_ram < 1) stop(
        "Packed t-SNE corrections exceed the RAM budget.", call. = FALSE)
    free <- floor(0.8 * massive_disk_available_cpp(output))
    disk <- if (identical(disk_limit, "available")) free else
        min(free, floor(massive_memory_bytes(disk_limit)))
    correction_identity <- if (corrected)
        massive_checkpoint_signature(corrections) else NULL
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

massive_tsne_prepare_wide_pack <- function(graph, init, output, memory_limit,
        workers, devices, checkpoint, resume = FALSE, directory = NULL) {
    output <- massive_tsne_output_path(output)
    massive_tsne_checkpoint_path(output, checkpoint, resume)
    if (!isTRUE(init$ncol == 2L) || !identical(init$format, "f32") ||
        !isTRUE(init$nrow == graph$n_vertices) ||
        length(devices) > 1L || workers < 3L) stop(
        "Wide CUDA t-SNE needs a matching 2D float32 layout, one GPU and ",
        "at least three CPU workers.", call. = FALSE)
    layout_bytes <- 8 * graph$n_vertices
    vram <- massive_tsne_wide_pack_vram(graph$n_vertices, memory_limit,
        devices)
    directory <- directory %||% paste0(output, ".packed-knn")
    path <- file.path(directory, "graph.pairs")
    manifest <- file.path(directory, "receipt.rds")
    if (dir.exists(directory)) {
        if (!identical(normalizePath(directory), directory)) stop(
            "Packed t-SNE directory must be a real output directory.",
            call. = FALSE)
        graph$packed_graph <- readRDS(manifest)
        if (!identical(massive_tsne_packed_receipt(graph)$path, path)) stop(
            "Packed t-SNE output path does not match its receipt.",
            call. = FALSE)
        return(graph)
    }
    if (resume) stop("The packed CUDA t-SNE graph needed to resume is missing.",
        call. = FALSE)
    free <- floor(0.8 * massive_disk_available_cpp(output))
    disk <- free - layout_bytes * if (checkpoint) 7 else 1
    if (disk <= 0) stop(
        "Insufficient disk space for the packed t-SNE graph and layout.",
        call. = FALSE)
    tile <- massive_tsne_wide_pack_tile(graph, disk,
        massive_auto_memory_limit(memory_limit), vram)
    massive_tsne_publish_wide_pack(graph, directory, memory_limit, disk, tile)
}

massive_tsne_wide_pack_vram <- function(rows, memory_limit, devices) {
    if (!isTRUE(massive_tsne_packed_cuda_available_cpp())) stop(
        "Wide CUDA t-SNE needs the Linux packed CUDA build.", call. = FALSE)
    if (!is.list(memory_limit)) stop(
        "Supply RAM and VRAM budgets for wide CUDA t-SNE.", call. = FALSE)
    cap <- fastembedr_device_memory_limit(memory_limit)
    available <- massive_auto_cuda_free(devices, rows)
    vram <- min(cap, 0.95 * available)
    if (!is.finite(cap) || 8 * rows >= vram) stop(
        "Wide CUDA t-SNE needs a finite VRAM budget that fits its layout.",
        call. = FALSE)
    vram
}

massive_tsne_wide_pack_state_budget <- function(rows, ram, vram) {
    # Device coordinates, host attraction and two movable moment buffers.
    if (ram < 8 * rows || ram + vram < 32 * rows) stop(
        "Packed CUDA t-SNE optimizer state exceeds the memory budgets.",
        call. = FALSE)
}

massive_tsne_wide_pack_tile <- function(graph, disk, ram, vram) {
    rows <- graph$n_vertices
    massive_tsne_wide_pack_state_budget(rows, ram, vram)
    width <- if (identical(graph$index_dtype, "uint64")) 8 else 4
    powers <- 18:25
    candidates <- 2^powers
    tiles <- ceiling(rows / candidates)
    cells <- tiles^2
    edges <- rows * graph$k
    # Match the bounds in pairtiles::Geometry for power-of-two tile widths.
    builder <- candidates * (graph$k * (width + 4) + tiles + 1) +
        64 * cells + 16 * tiles + ceiling(candidates / 8)
    degrees <- pmin(rows * tiles, ceiling((rows * tiles + edges) / 8) + cells)
    archive <- ceiling(edges * powers / 8) + degrees + 65 * cells + 128
    # Count the FFT grid, workspace forecast and the bounded device staging.
    grid <- massive_tsne_fft_grid(graph, "cuda", 2L)
    chunks <- 262144
    reduction <- 16 * ceiling(rows / 256)
    stage <- 2 * chunks * (30 * 4 + 5) + 32
    reserve <- 4 * grid^2 * 9 * 8 + 512 * 1024^2
    device <- 8 * rows + reserve + reduction + stage + 16 * candidates
    feasible <- which(builder <= ram & archive <= disk & device <= vram)
    if (!length(feasible)) stop(
        "No packed CUDA t-SNE tile fits the RAM, VRAM and disk budgets.",
        call. = FALSE)
    candidates[feasible[which.min(archive[feasible])]]
}

massive_tsne_publish_wide_pack <- function(graph, directory, memory_limit,
        disk, tile) {
    staging <- tempfile(paste0(basename(directory), ".part-"),
        tmpdir = dirname(directory))
    if (!dir.create(staging, mode = "0700")) stop(
        "Cannot reserve a staging directory for packed CUDA t-SNE.",
        call. = FALSE)
    on.exit(unlink(staging, recursive = TRUE, expand = FALSE), add = TRUE)
    result <- massive_tsne_pack_ids(graph, file.path(staging, "graph.pairs"),
        tile, memory_limit, disk)
    path <- file.path(directory, "graph.pairs")
    result$packed_graph$path <- path
    result$packed_graph$packed_identity$paths <- path
    massive_checkpoint_write(result$packed_graph,
        file.path(staging, "receipt.rds"))
    if (full_backed_artifact_exists(directory) ||
        !suppressWarnings(file.rename(staging, directory))) stop(
        "The packed CUDA t-SNE directory could not be published.",
        call. = FALSE)
    massive_tsne_packed_receipt(result)
    result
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
    identity <- if (!is.null(corrections))
        massive_checkpoint_signature(corrections) else NULL
    if (!identical(packed$correction_identity, identity)) stop(
        "Packed CUDA t-SNE corrections do not match the receipt.",
        call. = FALSE)
    if (is.null(identity) && is.null(packed$builder_bytes)) return()
    disk <- c(packed$encoded_bytes, packed$disk_upper_bytes,
        packed$disk_limit_bytes)
    ram <- c(packed$builder_bytes, packed$builder_ram_limit_bytes,
        packed$ram_limit_bytes, packed$correction_bytes)
    if (!is.numeric(c(disk, ram)) || length(disk) != 3L || length(ram) != 4L ||
        any(!is.finite(c(disk, ram))) || any(c(disk, ram[1:3]) <= 0) ||
        (if (is.null(identity)) ram[[4L]] != 0 else ram[[4L]] <= 0) ||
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

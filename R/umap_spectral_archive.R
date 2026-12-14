#' Open a verified A2 UMAP graph archive
#'
#' Open a saved ordered fuzzy graph for explicit single-device CUDA
#' spectral initialization. Obtain the archive, its manifest and the
#' independent manifest SHA-256 from a trusted producer.
#'
#' @param path Path to the existing local A2 archive file.
#' @param manifest Path to its small RDS manifest from the graph producer.
#' @param manifest_sha256 Expected SHA-256 of the manifest from the
#'   producer's trusted record, as 64 lowercase hexadecimal characters.
#' @param raw_graph Optional validated raw fuzzy CSR graph for a one-call
#'   [umap()] fit. Use [massive_umap_fuzzy_graph()] or [massive_fuzzy_graph()]
#'   to obtain the descriptor. The optimizer requires the exact raw graph
#'   represented in the archive. Omit this for initialization alone.
#' @param direct_io Use checked Linux direct reads instead of buffered reads.
#' @param prefetch Prepare up to eight consecutive archive frames together
#'   while queued GPU work can continue. Requires `direct_io = TRUE`,
#'   at least two decoder workers and a streamed graph tail.
#' @param tail_cache_bytes Nonnegative host cache ceiling in bytes. A
#'   positive ceiling requires `direct_io = TRUE`.
#'
#' @details
#' A graph that fits in CUDA memory uses cached CSR for products. When a
#' graph needs a streamed tail, its archive frames decode on the GPU within
#' the requested memory limits. `umap_init()` reports the selected decoder
#' as `resources$ordered_spectral_decoder`.
#'
#' The opener checks the manifest digest, schema and archive extent. The
#' CUDA initializer checks the full archive SHA-256 and the digests of the
#' decoded offsets, IDs and weights before use. Keep the local archive
#' and manifest unchanged. The descriptor references the existing files.
#'
#' The initializer needs an ordered CUDA build on Linux. Install from
#' source with `FASTEMBEDR_USE_ORDERED_SPECTRAL=1`, CUDA enabled, and the
#' development libraries for LZ4, libcrypto and zlib.
#'
#' @return A `fastEmbedR_umap_spectral_archive` descriptor for [umap_init()]
#'   or [umap()] with `spectral_compression = TRUE`.
#' @seealso [umap_init()], [umap()]
#' @export
open_umap_spectral_archive <- function(path, manifest, manifest_sha256,
        raw_graph = NULL, direct_io = FALSE, prefetch = FALSE,
        tail_cache_bytes = 0) {
    archive <- structure(list(path = ordered_spectral_file(path),
        manifest = ordered_spectral_file(manifest),
        manifest_sha256 = manifest_sha256, raw_graph = raw_graph,
        direct_io = direct_io, prefetch = prefetch,
        tail_cache_bytes = tail_cache_bytes),
        class = "fastEmbedR_umap_spectral_archive")
    ordered_spectral_manifest(archive)
    ordered_spectral_io(archive)
    archive
}

ordered_spectral_file <- function(path) {
    if (!is.character(path) || length(path) != 1L || is.na(path) ||
        !nzchar(path) || !utils::file_test("-f", path) ||
        !isTRUE(Sys.readlink(path) %in% c("", NA_character_))) stop(
        "Ordered UMAP needs an existing regular file, without symlinks.",
        call. = FALSE)
    normalizePath(path, winslash = "/", mustWork = TRUE)
}

ordered_spectral_sha <- function(x, count) {
    is.character(x) && length(x) == count && !anyNA(x) &&
        all(grepl("^[0-9a-f]{64}$", x))
}

ordered_spectral_count <- function(x, low, high = 2^53 - 1) {
    is.numeric(x) && is.null(dim(x)) && length(x) == 1L &&
        is.finite(x) && x >= low && x <= high && x == floor(x)
}

ordered_spectral_manifest <- function(archive) {
    if (!inherits(archive, "fastEmbedR_umap_spectral_archive")) stop(
        "Compressed UMAP requires a prepared authenticated A2 archive.",
        call. = FALSE)
    path <- ordered_spectral_file(archive$manifest)
    sha <- archive$manifest_sha256
    before <- massive_checkpoint_input_files_identity(path)
    if (!ordered_spectral_sha(sha, 1L) || before$bytes > 16384 ||
        !identical(unname(tools::sha256sum(path)), sha)) stop(
        "Ordered UMAP manifest SHA-256 or size does not match.",
        call. = FALSE)
    spec <- readRDS(path)
    if (!identical(before, massive_checkpoint_input_files_identity(path)) ||
        !identical(unname(tools::sha256sum(path)), sha)) stop(
        "Ordered UMAP manifest changed during admission.", call. = FALSE)
    names <- c("schema", "encoding", "rows", "edges", "frames", "bytes",
        "compressed_sha256", "csr_sha256", "graph_sha256", "repair_sha256",
        "workspace_cap")
    if (!is.list(spec) || is.object(spec) || !identical(names(spec), names) ||
        !identical(spec$schema, "fer-private-ordered-spectral-a2") ||
        !identical(spec$encoding, "split") ||
        !ordered_spectral_count(spec$rows, 2, .Machine$integer.max) ||
        !ordered_spectral_count(spec$edges, 1) ||
        spec$edges > spec$rows * as.double(spec$rows - 1) ||
        !ordered_spectral_count(spec$frames, 1, spec$rows) ||
        !ordered_spectral_count(spec$bytes, 25 * spec$frames) ||
        !ordered_spectral_count(spec$workspace_cap, 1) ||
        !ordered_spectral_sha(spec$compressed_sha256, 1L) ||
        !ordered_spectral_sha(spec$csr_sha256, 3L) ||
        !ordered_spectral_sha(spec$graph_sha256, 1L) ||
        !ordered_spectral_sha(spec$repair_sha256, 1L)) stop(
        "Invalid ordered UMAP A2 manifest.", call. = FALSE)
    file <- ordered_spectral_file(archive$path)
    if (!isTRUE(file.info(file)$size == spec$bytes)) stop(
        "Ordered UMAP archive extent differs from the manifest.",
        call. = FALSE)
    spec
}

ordered_spectral_io <- function(archive) {
    direct <- archive$direct_io
    prefetch <- archive$prefetch
    tail <- archive$tail_cache_bytes
    if (!identical(direct, TRUE) && !identical(direct, FALSE) ||
        !identical(prefetch, TRUE) && !identical(prefetch, FALSE) ||
        !ordered_spectral_count(tail, 0) ||
        (!direct && (prefetch || tail > 0))) stop(
        "Ordered UMAP prefetch and tail retention require direct I/O.",
        call. = FALSE)
    list(direct_io = direct, prefetch = prefetch, tail_cache_bytes = tail)
}

ordered_spectral_plan <- function(n_components, backend, seed, n.cores,
        graph_mode, memory_limit, chunk_rows = 8192L) {
    if (!identical(backend, "cuda") ||
        !identical(match.arg(graph_mode, c("fuzzy", "binary")), "fuzzy")) stop(
        "Compressed spectral UMAP requires explicit CUDA and fuzzy weights.",
        call. = FALSE)
    dimensions <- validate_n_components(n_components)
    threads <- n.cores %||% 1L
    if (!dimensions %in% c(2L, 3L) ||
        !ordered_spectral_count(seed, 0, .Machine$integer.max) ||
        !ordered_spectral_count(threads, 1, 16) ||
        !ordered_spectral_count(chunk_rows, 1, .Machine$integer.max)) stop(
        "Unsupported compressed UMAP dimensions, seed, worker or row limit.",
        call. = FALSE)
    list(dimensions = dimensions, seed = as.integer(seed),
        workers = as.integer(threads), chunk_rows = as.integer(chunk_rows),
        memory_limit = memory_limit)
}

ordered_spectral_receipt <- function(x, spec, plan, host, device) {
    reads <- x$ordered_graph_reads
    if (!identical(x$backend_used, "native_cuda_ordered_spectral") ||
        !isTRUE(x$ordered_graph_source) || !isTRUE(x$n_vertices == spec$rows) ||
        !isTRUE(x$dimensions == plan$dimensions) ||
        !isTRUE(x$iterations == 50L) || !isTRUE(x$resumed_iterations == 0L) ||
        !isTRUE(x$graph_passes == 52L) || !isTRUE(x$cpu_graph_workers == 1L) ||
        !identical(x$basis_residency, "cuda") ||
        !identical(x$multiply_precision, "float32") ||
        !identical(x$ordered_graph_archive_sha256, spec$compressed_sha256) ||
        !identical(x$ordered_graph_csr_sha256, unname(spec$csr_sha256)) ||
        !isTRUE(reads$authenticated_bytes == spec$bytes) ||
        !isTRUE(reads$split_frames > 0) ||
        !isTRUE(reads$literal_frames + reads$split_frames == spec$frames) ||
        !isTRUE(reads$decoded_frames > 0) ||
        !isTRUE(x$memory_bytes_estimate <= host) ||
        !isTRUE(x$cuda_workspace_estimate_bytes <= device)) stop(
        "Native execution did not verify the requested compressed UMAP route.",
        call. = FALSE)
    invisible(NULL)
}

ordered_spectral_scan_layout <- function(path, count) {
    stream <- file(path, "rb")
    on.exit(close(stream))
    while (count > 0) {
        block <- readBin(stream, "double", min(count, 262144L),
            size = 4L, endian = "little")
        if (length(block) != min(count, 262144L) || any(!is.finite(block)))
            stop("Ordered UMAP produced an incomplete or nonfinite start.",
                call. = FALSE)
        count <- count - length(block)
    }
    unname(tools::sha256sum(path))
}

ordered_spectral_solve <- function(x, spec, output, plan) {
    io <- ordered_spectral_io(x)
    if (!exists("massive_spectral_init_ordered_cpp", mode = "function") ||
        !isTRUE(embedding_cuda_available_cpp())) stop(
        "This build cannot run compressed spectral UMAP on CUDA.",
        call. = FALSE)
    host <- massive_memory_bytes(plan$memory_limit)
    device <- min(fastembedr_device_memory_limit(plan$memory_limit),
        massive_cuda_memory_cpp()$free_bytes)
    if (!isTRUE(device > 0) || !isTRUE(spec$workspace_cap <= host) ||
        io$tail_cache_bytes > host || (io$prefetch && plan$workers < 2L)) stop(
        "Ordered UMAP reader exceeds RAM, VRAM or decoder availability.",
        call. = FALSE)
    count <- spec$rows * plan$dimensions
    path <- massive_float_output(output, 4 * count)
    started <- proc.time()[[3L]]
    built <- massive_spectral_init_ordered_cpp(x$path, spec, path,
        plan$dimensions, 50L, plan$seed, plan$chunk_rows, host, device,
        plan$workers, io$tail_cache_bytes, io$direct_io, io$prefetch)
    seconds <- proc.time()[[3L]] - started
    ordered_spectral_receipt(built, spec, plan, host, device)
    ordered_spectral_validate_io(built, io, plan)
    layout <- massive_matrix(path, spec$rows, plan$dimensions, format = "f32")
    before <- massive_checkpoint_input_files_identity(path)
    started <- proc.time()[[3L]]
    sha <- ordered_spectral_scan_layout(path, count)
    if (!ordered_spectral_sha(sha, 1L) ||
        !identical(before, massive_checkpoint_input_files_identity(path))) stop(
        "Ordered UMAP start changed after native execution.", call. = FALSE)
    list(layout = layout, method = "ordered_split_a2_spectral",
        backend = "cuda", spectral_compression = TRUE, requested_io = io,
        layout_sha256 = sha, graph_sha256 = spec$graph_sha256,
        repair_sha256 = spec$repair_sha256,
        archive_sha256 = spec$compressed_sha256,
        manifest_sha256 = x$manifest_sha256, resources = built,
        seconds = seconds, verification_seconds = proc.time()[[3L]] - started)
}

ordered_spectral_raw_graph <- function(graph, spec) {
    if (!inherits(graph, "fastEmbedR_massive_graph") ||
        !isTRUE(graph$validated) ||
        !identical(graph$storage, "csr") ||
        !identical(graph$index_dtype, "uint32") ||
        !identical(graph$offset_dtype, "uint64") ||
        !isTRUE(graph$symmetrized) ||
        !identical(massive_umap_graph_mode(graph), "fuzzy") ||
        !isTRUE(graph$n_vertices == spec$rows) ||
        !isTRUE(graph$n_edges == spec$edges)) stop(
        "One-call compressed UMAP needs the matching prepared raw fuzzy CSR.",
        call. = FALSE)
    paths <- c(graph$offsets_path, graph$indices_path, graph$weights_path)
    identity <- massive_checkpoint_validated_graph_identity(graph, paths)
    hashes <- unname(tools::sha256sum(paths))
    if (!identical(hashes, unname(spec$csr_sha256)) ||
        !identical(identity, massive_checkpoint_input_files_identity(paths)))
        stop("Raw UMAP optimizer graph does not match the exact A2 graph.",
            call. = FALSE)
    list(paths = paths, identity = identity)
}

ordered_spectral_fit <- function(data, output, plan) {
    spec <- ordered_spectral_manifest(data)
    size <- 4 * spec$rows * plan$dimensions
    output <- massive_float_output(output, 2 * size)
    spectral <- sub("[.][fF]32$", ".spectral.f32", output)
    if (file.exists(paste0(output, ".checkpoint.rds")) ||
        length(Sys.glob(paste0(output, ".epoch_*.f32*")))) stop(
        "Existing optimizer checkpoint is incompatible with this request.",
        call. = FALSE)
    started <- proc.time()[[3L]]
    raw <- ordered_spectral_raw_graph(data$raw_graph, spec)
    custody <- proc.time()[[3L]] - started
    start <- ordered_spectral_solve(data, spec, spectral, plan)
    if (!identical(raw$identity, massive_checkpoint_input_files_identity(
        raw$paths))) stop("Raw optimizer graph changed during initialization.",
            call. = FALSE)
    fit <- massive_umap_optimize(data$raw_graph, start$layout, output,
        seed = plan$seed, chunk_rows = plan$chunk_rows,
        memory_limit = plan$memory_limit, backend = "cuda")
    fit$parameters$spectral_compression <- TRUE
    fit$initialization <- start
    fit$initialization$raw_graph_verification_seconds <- custody
    fit
}

ordered_spectral_validate_io <- function(built, io, plan) {
    direct <- built$ordered_graph_direct_io
    packed <- built$ordered_stream_packed_cuda
    streamed <- isTRUE(built$cuda_streamed_edges_per_multiply > 0)
    expected <- if (streamed) "gpu_packed_tail" else "cached_csr"
    if (!isTRUE(built$ordered_graph_decode_workers == plan$workers) ||
        !isTRUE(built$ordered_graph_auth_workers == plan$workers) ||
        !identical(!is.null(direct), io$direct_io) ||
        !identical(built$ordered_spectral_decoder, expected) ||
        !identical(!is.null(packed), streamed)) stop(
        "Ordered UMAP did not use the requested I/O and decoder policy.",
        call. = FALSE)
    if (io$direct_io &&
        (!isTRUE(direct$requested_cache_ceiling_bytes == io$tail_cache_bytes) ||
        !isTRUE(direct$charged_cache_bytes <= io$tail_cache_bytes) ||
        (io$tail_cache_bytes > 0 &&
        (!isTRUE(direct$charged_cache_bytes > 0) ||
        !isTRUE(built$cuda_streamed_edges_per_multiply > 0))))) stop(
        "Ordered UMAP did not honor the requested tail cache.", call. = FALSE)
    if ((io$prefetch && !streamed) || (streamed && (
        !identical(packed$prefetch, io$prefetch) ||
        !isTRUE(packed$products == built$iterations + 1) ||
        !isTRUE(packed$frame_windows > 0) ||
        !isTRUE(packed$unique_wire_reads >= packed$frame_windows) ||
        (!io$prefetch &&
            !isTRUE(packed$unique_wire_reads == packed$frame_windows))))) stop(
        "Ordered UMAP did not use the requested packed frame-window policy.",
        call. = FALSE)
}

ordered_spectral_public_fit <- function(data, output, plan, call, init,
        checkpoint, resume, landmarks, storage, massive) {
    allowed <- c("data", "output", "n_components", "seed", "backend",
        "n.cores", "graph_mode", "memory_limit", "chunk_rows", "storage",
        "massive", "init", "checkpoint", "resume", "landmarks",
        "spectral_compression")
    extra <- setdiff(names(as.list(call)[-1L]), allowed)
    if (length(extra)) stop("Unsupported compressed UMAP arguments: ",
        paste(extra, collapse = ", "), ".", call. = FALSE)
    if (!is.null(init) || !identical(landmarks, FALSE)) stop(
        "Compressed UMAP cannot use supplied coordinates or landmarks.",
        call. = FALSE)
    if (!identical(checkpoint, FALSE) || !identical(resume, FALSE)) stop(
        "Compressed UMAP checkpointing is not qualified.", call. = FALSE)
    if ((!is.null(storage) &&
        !isTRUE(storage %in% c("auto", "file_backed"))) ||
        !isTRUE(massive %in% c("off", "full", "out_of_core_graph"))) stop(
        "Compressed UMAP requires file-backed full-graph storage.",
        call. = FALSE)
    force(plan)
    ordered_spectral_fit(data, output, plan)
}

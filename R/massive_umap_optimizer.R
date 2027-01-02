#' Optimize an experimental disk-backed UMAP graph
#'
#' Reads CSR or reciprocal fuzzy graphs. CPU coordinates use float32 RAM or
#' an explicitly requested writable memory-mapped file. A single CUDA
#' device reuses cached edge batches when they fit its memory budget and
#' streams them otherwise. Above the signed 32-bit row limit, CUDA
#' uses a bounded single-device stream and needs a supplied layout
#' that fits in device memory. Smaller graphs use 32-bit row indices,
#' including when the input stores IDs in 64-bit fields.
#' The result records the graph feeder and cache size. Explicit managed
#' storage allows CUDA paging from host RAM.
#' With explicit CUDA devices, the coordinated 2D optimizer can split
#' reciprocal pairs among GPUs and group them by update epoch. This
#' requires 200 epochs, five negative samples and a graph that exceeds
#' the directed cache. It preserves the per-epoch sampling rule and
#' uses temporary storage for groups that exceed both memory budgets.
#' The result records this choice in `scheduled_pair_updates`.
#' Sampling times are derived from edge weights instead of storing a
#' per-edge schedule. CPU supports file-backed 2D or 3D initialization
#' and validated fuzzy graphs with wide row counts or uint64 IDs.
#' Resident CPU spectral initialization retains the exact row accumulation
#' order. Its reported spectral worker and product-column counts reflect the
#' memory budget and admitted graph tiles.
#' Completed CPU, Metal, or CUDA epochs can be checkpointed and resumed without
#' rescanning earlier epochs.
#'
#' @param graph A result of [massive_umap_fuzzy_graph()].
#' @param init A file-backed [massive_matrix()] of initial coordinates.
#' @param output New `.f32` file for the resulting coordinates.
#' @param n_epochs Number of optimization epochs, at least two because
#'   the first epoch initializes the edge-sampling schedule. When this
#'   argument is omitted, graphs with a recorded neighbor count use 500
#'   epochs below 10,000 rows and 200 otherwise. Other graphs use 200.
#' @param negative_sample_rate Negative samples per positive edge.
#' @param learning_rate Initial learning rate.
#' @param min_dist UMAP minimum-distance curve parameter.
#' @param repulsion_strength Repulsive-force multiplier.
#' @param seed Random seed for negative sampling.
#' @param chunk_rows Maximum graph rows per sequential read.
#' @param memory_limit Working-buffer budget. The default uses available RAM
#'   and, for CUDA, available device memory. Set `options(memory_limit = ...)`
#'   or pass a cap to limit both. Use `list(ram = "16GB", vram = "8GB")`
#'   for separate budgets. The full layout counts in
#'   CPU RAM mode; OS page cache for a mapped layout is not capped by this
#'   value. CUDA preflights device allocations against free device memory;
#'   managed CUDA coordinates count against the host budget.
#' @param backend `"cpu"`, `"metal"`, or `"cuda"`; GPU requests have no
#'   CPU fallback. Metal holds the layout in unified memory. Eligible 2D
#'   fits cache packed edges within the budget and stream any remainder.
#'   Snapshot fits include an ordered CPU refinement of 25 epochs in 2D
#'   or 50 in 3D. The fit records the optimizer stages and timings.
#' @param n.cores Worker limit for synchronized CPU updates, the CPU tail
#'   of a snapshot Metal fit, or decoding compressed graph blocks for one
#'   CUDA device. The decoder uses fewer workers if RAM is limited.
#'   CPU SGD uses one worker.
#' @param cpu_update `"sgd"` (default) retains ordered in-place updates;
#'   `"synchronized"` accumulates deterministic CPU updates. Resident graphs
#'   use up to four phases per epoch, as described in [umap()].
#'   File-backed graphs retain one update per epoch even when cached.
#'   Above 1,024 rows this update has a length limit of 16 times the
#'   current learning rate, capped at 16. Smaller graphs retain the
#'   fixed limit of 16. The fit reports the phase count and rule.
#' @param layout_storage `"memory"` (default), `"mmap"` for a writable
#'   mapping, or `"managed"` for explicit CUDA unified memory. Managed
#'   storage may page between host and GPU and requires a supporting GPU.
#'   Metal `"mmap"` maps the host staging/output file, but still requires
#'   one complete 2D or 3D layout in Metal shared memory.
#' @param devices Optional distinct CUDA device IDs. Explicit devices
#'   use NCCL to reduce edge updates to coordinate owners at each epoch;
#'   fixed-point accumulation makes the reduction order-independent.
#'   Omitting this argument retains the in-place single-GPU optimizer.
#'   Each coordinated device stores a full read-only layout, so this
#'   route does not pool VRAM for inputs larger than one device.
#' @param checkpoint Save a full coordinate snapshot at completed epochs.
#' @param resume Continue a matching interrupted fit on the same backend.
#' @param checkpoint_every Number of epochs between snapshots.
#' @param resident_graph Keep a validated reciprocal CPU graph in RAM.
#' @param resident_dimensions Coordinates to compute when a resident graph
#'   fit omits `init`. Must be two or three.
#' @return An experimental file-backed `fastEmbedR_massive_matrix`.
#' @keywords internal
massive_umap_optimize <- function(graph, init, output,
        n_epochs = 200L, negative_sample_rate = 5L, learning_rate = 1,
        min_dist = 0.1, repulsion_strength = 1, seed = 1L,
        chunk_rows = 8192L, memory_limit = fastembedr_memory_option(),
        backend = "cpu",
        n.cores = 1L, checkpoint = FALSE, resume = FALSE,
        checkpoint_every = 10L, layout_storage = "memory",
        devices = NULL, cpu_update = "sgd", resident_graph = FALSE,
        resident_dimensions = NULL) {
    if (identical(graph$storage, "fixed_knn")) graph <-
        umap_resident_knn_input(graph, init, resident_dimensions, checkpoint,
            resume, resident_graph, backend, devices, layout_storage)
    # Graph storage and index width must not change the fit schedule.
    if (missing(n_epochs) && !is.null(graph$source_k))
        n_epochs <- umap_size_defaults(graph$n_vertices,
            graph$source_k)$n_epochs
    if (resident_graph) massive_umap_validate_resident(graph, backend,
        cpu_update, layout_storage)
    if (resident_graph && is.null(init)) init <-
        list(format = "spectral", path = "", nrow = graph$n_vertices,
            ncol = validate_n_components(resident_dimensions))
    plan <- massive_umap_optimize_plan(graph, init, output,
        n_epochs, negative_sample_rate, learning_rate, min_dist,
        repulsion_strength, seed, chunk_rows, memory_limit,
        backend, n.cores, layout_storage, resume, devices,
        cpu_update, resident_graph)
    if (identical(graph$storage, "reciprocal"))
        plan$parameters$graph_storage <- "reciprocal"
    if (resident_graph) plan$parameters$graph_storage <- "resident_reciprocal"
    if (identical(init$format, "spectral"))
        plan$parameters$initialization <- "resident_spectral"
    message("EXPERIMENTAL full-graph UMAP: ", graph$n_vertices,
        " rows; ", graph$n_edges, " edges; backend=", backend,
        "; layout storage=", if (backend == "cuda" &&
            layout_storage == "memory") "device" else layout_storage)
    saved <- massive_umap_checkpoint_prepare(plan, checkpoint, resume,
        checkpoint_every)
    built <- massive_umap_native_fit(graph, init, plan, saved,
        learning_rate, min_dist, repulsion_strength, layout_storage)
    if (!identical(plan$source_identity,
        massive_checkpoint_input_files_identity(plan$source_paths))) {
        stop("UMAP graph or initialization changed during fitting.",
            call. = FALSE)
    }
    massive_umap_validate_route(plan, graph, built, saved)
    massive_umap_result(plan, graph, init, built, saved, checkpoint,
        layout_storage)
}

massive_umap_validate_route <- function(plan, graph, built, saved) {
    if (plan$backend == "cuda" && is.null(plan$devices) &&
        is.null(plan$parameters$wide_index_bytes) &&
        !built$backend_used %in% c("native_cuda_umap_stream",
            "native_cuda_umap_cached")) stop(
        "CUDA UMAP used an unexpected native route.", call. = FALSE)
    if (identical(graph$storage, "reciprocal") &&
        !isTRUE(if (plan$backend == "cuda")
            built$stream_resources$reciprocal_graph else
            built$reciprocal_graph)) stop(
        "Optimization did not use the paired graph.", call. = FALSE)
    if (!is.null(plan$parameters$wide_index_bytes))
        massive_umap_validate_wide_cuda_fit(plan, graph, built)
    if (plan$backend == "metal") validate_massive_metal_umap_fit(built)
    if (!is.null(plan$devices))
        massive_umap_validate_cuda_fit(plan, graph, built, saved)
    invisible(NULL)
}

massive_umap_validate_resident <- function(graph, backend, cpu_update,
        layout_storage) {
    if (!identical(backend, "cpu") || !identical(cpu_update, "synchronized") ||
        !identical(layout_storage, "memory")) stop(
        "Resident saved-graph UMAP requires CPU, synchronized updates, ",
        "and in-memory layout.", call. = FALSE)
    if (isTRUE(graph$n_vertices > 2^32 - 1) &&
        !identical(tools::file_ext(graph$indices_path), "u64")) stop(
        "Resident saved-graph UMAP requires uint64 IDs at this row count.",
        call. = FALSE)
}

validate_massive_metal_umap_fit <- function(built) {
    if (!built$backend_used %in% c("metal_snapshot_cpu_ordered_tail",
        "metal_cached_compact_sgd") || !is.numeric(built$metal_seconds) ||
        !is.numeric(built$cpu_tail_seconds) ||
        any(!is.finite(c(built$metal_seconds, built$cpu_tail_seconds))))
        stop("Metal UMAP stage accounting is incomplete.", call. = FALSE)
}

massive_umap_validate_wide_cuda_fit <- function(plan, graph, built) {
    if (!identical(built$backend_used, "native_cuda_umap_wide_csr") ||
        !isTRUE(built$optimizer_row_bits == 64L) ||
        !isTRUE(built$endpoint_index_bits == 8L *
            plan$parameters$wide_index_bytes) ||
        !isTRUE(built$n_vertices == graph$n_vertices) ||
        !isTRUE(built$n_edges == graph$n_edges)) stop(
        "Wide CUDA UMAP graph and backend accounting are inconsistent.",
        call. = FALSE)
}

massive_umap_validate_cuda_fit <- function(plan, graph, built, saved) {
    work <- built$per_device_edge_visits
    rows <- built$per_device_row_visits
    previous <- saved$edge_visits
    active_edges <- if (identical(graph$storage, "reciprocal"))
        umap_pair_active_counts(graph, plan$devices, built$stream_resources,
            identical(built$graph_feeder, "concurrent_reciprocal_pairs"))
    else massive_graph_owner_active_counts(graph, plan$devices,
        built$max_weight, plan$n_epochs)
    expected_work <- active_edges * (plan$n_epochs - saved$epoch)
    block <- ceiling(graph$n_vertices / length(plan$devices))
    owned <- pmin(block, pmax(0, graph$n_vertices -
        (seq_along(plan$devices) - 1L) * block))
    expected_rows <- owned * (plan$n_epochs - saved$epoch)
    if (!identical(built$backend_used,
            "native_cuda_umap_coordinated_nccl") ||
        !identical(as.integer(built$devices), plan$devices) ||
        !identical(as.double(built$n_vertices),
            as.double(graph$n_vertices)) ||
        !identical(as.double(built$n_edges),
            as.double(graph$n_edges)) ||
        !is.numeric(work) || length(work) != length(plan$devices) ||
        any(!is.finite(work)) || any(work < 0) ||
        !identical(as.double(work), as.double(expected_work)) ||
        !is.numeric(rows) || length(rows) != length(plan$devices) ||
        any(!is.finite(rows)) ||
        !identical(as.double(rows), as.double(expected_rows)) ||
        !is.numeric(previous) || length(previous) != 1L ||
        !is.finite(previous) || previous < 0 ||
        !is.numeric(built$edge_visits) ||
        length(built$edge_visits) != 1L ||
        !is.finite(built$edge_visits) ||
        sum(work) != built$edge_visits - previous) stop(
        "Coordinated CUDA UMAP work accounting is inconsistent.",
        call. = FALSE)
    timing <- unlist(built[c("graph_visit_seconds",
        "device_step_seconds", "synchronization_seconds",
        "finalization_block_seconds")], use.names = FALSE)
    if (length(timing) != 4L || !is.numeric(timing) ||
        any(!is.finite(timing)) || any(timing < 0)) stop(
        "Coordinated CUDA UMAP timing is incomplete.", call. = FALSE)
    invisible(NULL)
}

massive_umap_native_fit <- function(graph, init, plan, saved,
        learning_rate, min_dist, repulsion_strength, layout_storage) {
    backend <- plan$backend
    knn <- identical(graph$storage, "fixed_knn")
    built <- if (backend == "cuda") {
        massive_umap_optimize_cuda_cpp(graph$offsets_path,
            graph$indices_path, graph$weights_path, graph$n_vertices,
            saved$start_path, saved$format, plan$output,
            plan$n_epochs, plan$negative_sample_rate,
            learning_rate, min_dist, repulsion_strength, plan$seed,
            plan$chunk_rows, plan$edge_capacity, plan$limit,
            saved$epoch, saved$every, saved$progress,
            saved$edge_visits, init$ncol, layout_storage,
            plan$devices %||% integer(),
            isTRUE(getOption("fastEmbedR.cuda_umap_graph_cache", TRUE)),
            plan$device_limit, plan$parameters$wide_index_bytes %||% 0L,
            identical(graph$storage, "reciprocal"), cpu_workers = plan$n.cores)
    } else if (backend == "metal") {
        massive_umap_optimize_metal_cpp(graph$offsets_path,
            graph$indices_path, graph$weights_path, graph$n_vertices,
            saved$start_path, saved$format, init$ncol, plan$output,
            plan$n_epochs, plan$negative_sample_rate,
            learning_rate, min_dist, repulsion_strength, plan$seed,
            plan$chunk_rows, plan$edge_capacity, plan$limit,
            saved$epoch, saved$positive, saved$negative,
            saved$every, saved$progress, layout_storage, plan$n.cores,
            process_limit_bytes = plan$metal_process_limit,
            reciprocal = identical(graph$storage, "reciprocal"))
    } else massive_umap_optimize_cpp(if (knn) "" else graph$offsets_path,
        graph$indices_path, if (knn) graph$values_path else graph$weights_path,
        graph$n_vertices,
        saved$start_path, saved$format, init$ncol, plan$output,
        plan$n_epochs, plan$negative_sample_rate, learning_rate,
        min_dist, repulsion_strength, plan$seed,
        plan$chunk_rows, plan$limit, saved$epoch,
        saved$positive, saved$negative, saved$every,
        saved$progress, layout_storage, plan$n.cores,
        plan$cpu_update,
        identical(plan$parameters$graph_storage, "resident_reciprocal"),
        identical(graph$storage, "reciprocal"),
        resident_knn = if (knn) list(k = as.integer(graph$k),
            corrections = embedding_graph_corrections(graph)))
    built
}

massive_umap_layout_ram <- function(plan, init, layout_storage) {
    if (plan$backend == "cuda" && layout_storage == "managed")
        return(plan$layout_bytes + plan$edge_capacity * 16)
    if (plan$backend == "cuda") return(
        min(plan$chunk_rows, 8192L) * init$ncol * 4 +
        plan$edge_capacity * (if (!is.null(plan$parameters$wide_index_bytes))
            plan$parameters$wide_index_bytes + 16 else
            if (!is.null(plan$devices)) 40 * length(plan$devices) else 16))
    if (plan$backend == "metal") return(
        plan$layout_bytes + min(plan$chunk_rows, 8192L) * init$ncol * 4)
    if (layout_storage == "memory") return(plan$layout_bytes)
    min(plan$chunk_rows, 8192L) * init$ncol * 4
}

massive_umap_result <- function(plan, graph, init, built, saved,
                                checkpoint, layout_storage) {
    result <- massive_matrix(plan$output, graph$n_vertices, init$ncol)
    result$method <- "umap"
    result$mode <- "out_of_core_graph"
    result$implementation_identity <-
        massive_checkpoint_implementation_identity()
    result$backend <- plan$backend
    result$graph_index <- list(offset_dtype = graph$offset_dtype,
        row_id_dtype = graph$index_dtype,
        edge_positions = as.double(graph$n_edges))
    result$optimizer <- if (plan$cpu_update == "synchronized")
        "synchronized_cpu_fixed_point" else if (plan$backend == "metal")
        built$backend_used else if (is.null(plan$devices))
        paste0("streamed_", plan$backend, "_sgd") else "synchronized_cuda_nccl"
    result$layout_storage <- if (plan$backend == "cuda" &&
        layout_storage == "memory") "device" else layout_storage
    result$parameters <- c(plan$parameters,
        list(checkpoint_every = saved$every, resumed_from_epoch = saved$epoch,
            graph_mode = massive_umap_graph_mode(graph)),
        if (plan$cpu_update == "synchronized")
            list(synchronized_clipping = built$synchronized_clipping))
    layout_ram <- massive_umap_layout_ram(plan, init, layout_storage)
    edge_bytes <- if (identical(graph$index_dtype, "uint64")) 12 else 8
    result$resources <- list(layout_ram_bytes = layout_ram,
        estimated_peak_ram_bytes = plan$peak_ram_estimate,
        layout_mmap_bytes = plan$layout_bytes * (layout_storage == "mmap"),
        graph_bytes = if (identical(graph$storage, "reciprocal"))
            sum(graph$validated_input_identity$bytes) else
            graph$n_edges * edge_bytes + (graph$n_vertices + 1) * 8,
        optimizer_row_bits = built$optimizer_row_bits,
        effective_cpu_workers = if (plan$backend == "cpu") plan$n.cores
            else if (plan$backend == "metal") built$cpu_tail_workers %||% 0L
            else NULL,
        delta_ram_bytes = plan$delta_bytes,
        checkpoint_disk_bytes = plan$layout_bytes *
            (2 + (layout_storage == "mmap")) * checkpoint)
    result <- massive_umap_backend_result(result, plan, built, layout_storage)
    result$updates <- built[c("positive_updates", "negative_updates")]
    if (plan$backend == "cuda") result$updates$edge_visits <- built$edge_visits
    if (identical(graph$storage, "fixed_knn"))
        result <- umap_resident_knn_result(result, built, graph$k)
    result$source_identity <- plan$source_identity
    if (!is.null(saved$sidecar)) massive_umap_checkpoint_cleanup(
        plan$output, saved$sidecar)
    result
}

massive_umap_backend_result <- function(result, plan, built, layout_storage) {
    if (plan$backend == "cpu" && plan$cpu_update == "synchronized")
        result$resources$synchronized_phases <- built$synchronized_phases
    if (plan$backend == "cpu" && isTRUE(built$reciprocal_graph)) {
        result$native_backend_used <- built$backend_used
        result$resources$effective_cpu_workers <- built$cpu_graph_workers
        result$resources$cpu_graph_cache_bytes <- built$cpu_graph_cache_bytes
        result$resources$estimated_peak_ram_bytes <-
            built$estimated_peak_ram_bytes
    }
    if (plan$backend == "cuda") result <-
        massive_umap_cuda_result(result, plan, built, layout_storage)
    if (plan$backend == "metal")
        result <- massive_umap_metal_result(result, plan, built)
    if (identical(plan$parameters$graph_storage, "resident_reciprocal"))
        result <- massive_umap_resident_result(result, built)
    result
}

massive_umap_resident_result <- function(result, built) {
    if (!identical(built$backend_used, "native_cpu_umap_resident_reciprocal"))
        stop("Resident UMAP used an unexpected native route.", call. = FALSE)
    result$mode <- "resident_graph"
    result$native_backend_used <- built$backend_used
    result$resources$estimated_peak_ram_bytes <- built$estimated_peak_ram_bytes
    fields <- c("resident_update_strategy", "resident_pair_bytes",
        "resident_graph_bytes",
        "resident_active_pairs", "resident_overflow_pairs",
        "resident_vertex_id_bits", "resident_rank_storage",
        "resident_packing_peak_bytes", "directed_csr_retained_bytes",
        "resident_preparation_seconds",
        "resident_spectral_seconds", "resident_spectral_peak_bytes",
        "resident_spectral_basis_columns", "resident_spectral_iterations",
        "resident_spectral_product_columns", "resident_spectral_workers",
        "resident_spectral_reformat_seconds", "synchronized_negative_force",
        "synchronized_avx2_negative_batches")
    result$resources <- c(result$resources, built[fields])
    result
}

massive_umap_metal_result <- function(result, plan, built) {
    result$native_backend_used <- built$backend_used
    result$optimizer_backend_stages <- if (built$cpu_tail_epochs > 0)
        c("metal", "cpu") else "metal"
    result$optimizer_stage_seconds <- c(metal = built$metal_seconds,
        cpu_tail = built$cpu_tail_seconds)
    result$parameters$snapshot_edge_reader <- built$snapshot_edge_reader
    result$resources$reciprocal_graph <- built$reciprocal_graph
    result$resources$pair_reader_bytes <- built$pair_reader_bytes
    if (!is.null(built$cache_prepare_seconds)) {
        result$optimizer_stage_seconds <- c(result$optimizer_stage_seconds,
            cache_prepare = built$cache_prepare_seconds)
        result$optimizer_work <- built[c("active_edges", "coordinates_changed",
            "epochs_dispatched", "cached_edges", "packed_scratch_bytes",
            "csr_tail_edges_per_epoch")]
    }
    result$parameters$metal_head_encoding <- built$metal_head_encoding
    result$parameters$metal_guarded_vertices <- built$metal_guarded_vertices
    result$parameters$metal_epochs <- built$metal_epochs
    result$parameters$cpu_tail_epochs <- built$cpu_tail_epochs
    result$parameters$cpu_tail_execution <- built$cpu_tail_execution
    result$resources$cpu_tail_workspace_estimate_bytes <-
        built$cpu_tail_workspace_estimate_bytes
    result$resources$metal_epoch_host_layout_bytes <-
        built$metal_epoch_host_layout_bytes
    result$resources$estimated_peak_ram_bytes <-
        built$optimizer_workspace_estimate_bytes %||% max(
        result$resources$estimated_peak_ram_bytes,
        (built$metal_optimizer_workspace_bound %||% plan$peak_ram_estimate) +
            max(0, built$cpu_tail_workspace_estimate_bytes))
    result$parameters$coordinate_offset_bits <- built$coordinate_offset_bits
    result$parameters$endpoint_index_bits <- built$endpoint_index_bits
    result$parameters$metal_delta_storage <- built$metal_delta_storage
    if (is.null(built$metal_delta_storage)) result$resources$delta_ram_bytes <-
        NULL
    result$resources <- c(result$resources, Filter(Negate(is.null), built[
        c("metal_live_process_bytes", "metal_additional_buffer_budget_bytes")]),
        list(metal_memory_model = "unified_shared",
            metal_buffer_bytes_estimate =
                built$metal_device_buffer_bytes_bound %||%
                built$observed_metal_owned_buffer_peak_bytes,
            observed_metal_owned_buffer_peak_bytes =
                built$observed_metal_owned_buffer_peak_bytes,
            metal_memory_measurement_scope = "peak_owned_optimizer_buffers",
            metal_graph_cache_budget_insufficient =
                isTRUE(built$cache_budget_insufficient),
            edge_batch_capacity = plan$edge_capacity,
            peak_vram_bytes = NA_real_))
    result
}

massive_umap_cuda_result <- function(result, plan, built,
        layout_storage) {
    result$gpu_identity <- plan$gpu_identity
    result$native_backend_used <- built$backend_used
    device_layout <- massive_umap_cuda_layout_bytes(result$nrow,
        result$ncol, plan$devices)
    result$resources <- massive_umap_cuda_resource_memory(
        result$resources, plan, layout_storage, device_layout)
    result$resources$edge_batch_capacity <- plan$edge_capacity
    result$stage_seconds <- list(
        graph_visit = built$graph_visit_seconds,
        device_step = built$device_step_seconds,
        synchronization = built$synchronization_seconds,
        finalization = built$finalization_block_seconds)
    result$gpu_devices <- if (is.null(plan$devices)) {
        as.integer(massive_cuda_device_cpp())
    } else built$devices
    cache_bytes <- built$device_graph_cache_bytes %||% 0
    result$resources$device_graph_cache_bytes <- cache_bytes
    stream <- built$stream_resources
    result$resources$graph_feeder <- built$graph_feeder
    result$resources <- massive_umap_cuda_stream_resources(
        result$resources, stream, built$host_workspace_bytes_estimate)
    result$resources$device_step_timing_scope <-
        if (is.null(plan$devices)) "host_submission_and_wait" else
        "host_pack_copy_enqueue_and_slot_wait"
    if (is.null(plan$devices)) return(result)
    wall <- built$owner_wall_seconds
    final <- isTRUE(result$parameters$resumed_from_epoch == plan$n_epochs)
    if (length(plan$devices) > 1L && (length(wall) != 1L ||
        !is.finite(wall) || wall < 0 || (wall == 0 && !final))) stop(
        "Coordinated CUDA UMAP lacks owner wall time.", call. = FALSE)
    result$resources$per_device_edge_visits <- built$per_device_edge_visits
    result$resources$device_phase_seconds <-
        umap_device_phases(built, built$devices)
    result$resources$per_device_row_visits <-
        built$per_device_row_visits
    result$resources$owner_wall_seconds <- wall
    result$resources$delta_scale <- built$delta_scale
    result$resources$synchronization_seconds <-
        built$synchronization_seconds
    result$resources$finalization_block_seconds <-
        built$finalization_block_seconds
    result$resources$layout_replication_bytes <-
        if (length(plan$devices) > 1L) {
            length(plan$devices) * device_layout
        } else 0
    result
}

massive_umap_cuda_stream_resources <- function(resources, stream, workspace) {
    resources$estimated_peak_ram_bytes <- max(
        resources$estimated_peak_ram_bytes, workspace %||% 0)
    if (!is.null(stream$pair_pinned_bytes))
        resources$pinned_batch_bytes <- stream$pair_pinned_bytes
    if (!is.null(stream$device_decode_workspace_bytes))
        resources$device_buffer_bytes <- resources$device_buffer_bytes +
            stream$device_decode_workspace_bytes
    c(resources, stream)
}

massive_umap_cuda_resource_memory <- function(resources, plan,
        layout_storage, device_layout) {
    multi <- !is.null(plan$devices)
    wide <- plan$parameters$wide_index_bytes
    resources$device_buffer_bytes <- plan$edge_capacity *
        (if (!is.null(wide)) 2 * wide + 8 else if (multi) 24 else 16) +
        if (!is.null(plan$devices)) 3 * device_layout else
        if (layout_storage == "memory") plan$layout_bytes else 0
    resources$pinned_batch_bytes <-
        if (multi) 24 * plan$edge_capacity else 0
    resources$managed_layout_bytes <-
        if (layout_storage == "managed") plan$layout_bytes else 0
    resources
}

massive_umap_checkpoint_cleanup <- function(output, sidecar) {
    snapshots <- Sys.glob(paste0(output, ".epoch_*.f32"))
    checkpoint_files <- c(snapshots, sidecar)
    unlink(checkpoint_files)
    if (any(file.exists(checkpoint_files))) stop(
        "Could not remove completed UMAP checkpoints.",
        call. = FALSE)
}

massive_umap_checkpoint_prepare <- function(plan, checkpoint,
                                            resume, checkpoint_every) {
    massive_checkpoint_validate_controls(checkpoint, resume)
    sidecar <- paste0(plan$output, ".checkpoint.rds")
    orphaned <- Sys.glob(paste0(plan$output, ".epoch_*.f32*"))
    if (!checkpoint) {
        if (file.exists(sidecar) || length(orphaned)) stop(
            "UMAP checkpoint files exist; use `resume = TRUE` ",
            "or inspect them before a new fit.",
            call. = FALSE)
        return(list(start_path = massive_umap_checkpoint_start_path(plan),
            format = plan$init_format, epoch = 0L,
            positive = 0, negative = 0, every = 0L,
            edge_visits = 0, progress = NULL, sidecar = NULL))
    }
    every <- integer_scalar(checkpoint_every)
    if (is.na(every) || every < 1L) stop(
        "`checkpoint_every` must be positive.", call. = FALSE)
    snapshots <- 2 + as.integer(identical(plan$backend, "cpu") &&
        identical(plan$parameters$layout_storage, "mmap"))
    additional <- if (resume) plan$layout_bytes else
        snapshots * plan$layout_bytes
    if (additional >
        0.8 * massive_disk_available_cpp(plan$output)) stop(
        "UMAP snapshots exceed the free-disk budget.", call. = FALSE)
    signature <- massive_checkpoint_signature(list(version = 2L,
        implementation = massive_checkpoint_implementation_identity(),
        output = plan$output, source = plan$source_identity,
        backend = plan$backend, parameters = plan$parameters,
        checkpoint_every = every))
    massive_umap_checkpoint_state(plan, sidecar, signature,
        resume, every)
}

massive_umap_checkpoint_start_path <- function(plan) {
    if (identical(plan$init_format, "spectral")) return("")
    utils::tail(plan$source_paths, 1L)
}

massive_umap_checkpoint_state <- function(plan, sidecar,
        signature, resume, every) {
    if (resume) {
        saved <- massive_umap_checkpoint_load(plan, sidecar, signature)
    } else {
        if (file.exists(sidecar) || length(Sys.glob(paste0(
            plan$output, ".epoch_*.f32*")))) stop(
            "UMAP checkpoint files already exist.", call. = FALSE)
        saved <- list(epoch = 0L, snapshot = NULL,
            positive = 0, negative = 0, edge_visits = 0)
    }
    state <- new.env(parent = emptyenv())
    state$previous <- saved$snapshot
    progress <- function(epoch, snapshot, positive, negative,
            edge_visits = 0) {
        massive_umap_checkpoint_commit(plan, sidecar, signature,
            state, epoch, snapshot, positive, negative,
            edge_visits)
    }
    list(start_path = saved$snapshot %||%
            massive_umap_checkpoint_start_path(plan),
        format = if (resume) "f32" else plan$init_format,
        epoch = as.integer(saved$epoch), positive = saved$positive,
        negative = saved$negative, edge_visits = saved$edge_visits,
        every = every,
        progress = progress, sidecar = sidecar,
        latest = function() state$previous)
}

massive_umap_checkpoint_load <- function(plan, sidecar, signature) {
    if (!file.exists(sidecar)) stop(
        "No UMAP checkpoint exists to resume.", call. = FALSE)
    saved <- readRDS(sidecar)
    valid_epoch <- is.numeric(saved$epoch) &&
        length(saved$epoch) == 1L &&
        is.finite(saved$epoch) && saved$epoch >= 1L &&
        saved$epoch <= plan$n_epochs &&
        saved$epoch == floor(saved$epoch)
    expected <- if (valid_epoch) paste0(plan$output,
        ".epoch_", saved$epoch, ".f32") else NULL
    valid_count <- function(value) is.numeric(value) &&
        length(value) == 1L && is.finite(value) &&
        value >= 0 && value == floor(value)
    if (!identical(saved$signature, signature) ||
        !valid_epoch ||
        !massive_checkpoint_same_paths(saved$snapshot, expected) ||
        !valid_count(saved$positive) ||
        !valid_count(saved$negative) ||
        !valid_count(saved$edge_visits) ||
        !file.exists(saved$snapshot) ||
        !massive_checkpoint_payload_matches(saved$snapshot,
            saved$snapshot_identity, plan$layout_bytes,
            saved$snapshot_md5)) {
        stop("UMAP checkpoint does not match inputs or controls.",
            call. = FALSE)
    }
    snapshots <- basename(Sys.glob(paste0(plan$output, ".epoch_*.f32*")))
    if (length(setdiff(snapshots, basename(expected)))) stop(
        "Uncommitted UMAP snapshot exists; inspect it before ",
        "resuming.", call. = FALSE)
    saved
}

massive_umap_checkpoint_commit <- function(plan, sidecar, signature,
        state, epoch, snapshot, positive, negative,
        edge_visits = 0) {
    snapshot <- normalizePath(snapshot, winslash = "/", mustWork = TRUE)
    expected <- paste0(plan$output, ".epoch_", epoch, ".f32")
    if (!massive_checkpoint_same_paths(snapshot, expected)) stop(
        "UMAP snapshot path does not match its epoch: ",
        snapshot, " != ", expected, call. = FALSE)
    if (!identical(plan$source_identity,
        massive_checkpoint_input_files_identity(plan$source_paths))) stop(
        "UMAP inputs changed before checkpoint.", call. = FALSE)
    identity <- massive_checkpoint_file_identity(snapshot)
    if (identity$bytes != plan$layout_bytes) stop(
        "UMAP snapshot size does not match layout.", call. = FALSE)
    hash <- unname(tools::md5sum(snapshot))
    if (length(hash) != 1L || is.na(hash)) stop(
        "Cannot hash UMAP snapshot.", call. = FALSE)
    saved <- list(signature = signature, epoch = epoch,
        snapshot = snapshot, snapshot_identity = identity,
        snapshot_md5 = hash,
        positive = positive, negative = negative,
        edge_visits = edge_visits)
    massive_checkpoint_write(saved, sidecar)
    if (!is.null(state$previous)) unlink(state$previous)
    state$previous <- snapshot
}

massive_umap_metal_workspace <- function(graph, init, staged, capacity) {
    width <- if (graph$n_vertices > .Machine$integer.max &&
        identical(graph$index_dtype, "uint64")) 8 else 4
    layout <- graph$n_vertices * init$ncol * 4
    delta <- min(graph$n_vertices, 2 * capacity) * init$ncol * 4
    labels <- 8 * capacity
    slot_table <- 2^ceiling(log2(4 * capacity)) * (width + 4)
    host <- layout + staged + slot_table +
        capacity * (2 * width + 12) + 128 * 1024^2
    device <- layout + delta + labels + capacity * (2 * width + 16) +
        8 * 65536
    list(total = host + device, delta = delta)
}

massive_umap_plan_layout <- function(graph, init, controls,
        memory_limit, backend, layout_storage, cpu_update) {
    bytes <- graph$n_vertices * init$ncol * 4
    ram <- fastembedr_memory_component(memory_limit, "ram")
    limit <- massive_auto_memory_limit(ram)
    process_limit <- if (backend == "metal" && !identical(ram, "available"))
        massive_memory_bytes(ram) else 0
    capacity <- if (backend == "metal") as.integer(
        max(1, min(1e6, graph$n_edges,
            max(65536, graph$max_degree)))) else NULL
    staged <- min(controls$chunk_rows, 8192L) * init$ncol * 4
    resident <- if (layout_storage == "managed" ||
        (layout_storage == "memory" && backend == "cpu"))
        bytes else staged
    delta <- if (backend == "cpu" && cpu_update == "synchronized")
        bytes * 2 else 0
    required <- 128 * 1024^2 + delta + resident * 1.25
    if (backend == "metal") {
        workspace <- massive_umap_metal_workspace(graph, init, staged, capacity)
        # The host reserve includes the default CSR offset read of 8192 rows.
        offset_bytes <- 8 * max(0,
            min(graph$n_vertices, controls$chunk_rows) - 8192)
        required <- workspace$total + offset_bytes
        delta <- workspace$delta
    }
    # Native admission uses the selected 2D Metal optimizer's workspace.
    if (!is.finite(bytes) ||
        (required > limit && !(backend == "metal" && init$ncol == 2L))) stop(
        "UMAP layout exceeds `memory_limit`.", call. = FALSE)
    list(bytes = bytes, limit = limit, metal_capacity = capacity,
        delta_bytes = delta, peak_ram_estimate = required,
        metal_process_limit = process_limit)
}

massive_umap_optimize_plan <- function(graph, init, output,
        n_epochs, negative_sample_rate, learning_rate, min_dist,
        repulsion_strength, seed, chunk_rows, memory_limit,
        backend, n.cores, layout_storage = "memory",
        resume = FALSE, devices = NULL, cpu_update = "sgd",
        resident_graph = FALSE) {
    spectral <- resident_graph && identical(init$format, "spectral")
    massive_umap_validate_inputs(graph, init, backend, n.cores,
        cpu_update, spectral)
    devices <- massive_umap_plan_storage(devices, backend,
        graph, init, layout_storage)
    identity <- if (length(devices)) massive_cuda_device_uuids(devices)
    controls <- massive_umap_validate_controls(n_epochs, negative_sample_rate,
        learning_rate, min_dist, repulsion_strength, seed, chunk_rows)
    if (backend == "cuda")
        controls <- massive_umap_cuda_plan_controls(controls, graph, devices)
    layout <- massive_umap_plan_layout(graph, init, controls,
        memory_limit, backend, layout_storage, cpu_update)
    device_limit <- fastembedr_device_memory_limit(memory_limit)
    path <- massive_float_output(output, layout$bytes,
        resume = resume && layout_storage == "mmap")
    source <- if (identical(graph$storage, "fixed_knn")) umap_pair_input(graph)
        else massive_checkpoint_validated_graph_identity(graph,
            c(graph$offsets_path, graph$indices_path, graph$weights_path))
    if (!spectral) source <- Map(c, source,
        massive_checkpoint_input_files_identity(init$path))
    edge_capacity <- if (backend == "cuda") {
        massive_umap_cuda_capacity(graph, layout$bytes,
            controls$chunk_rows, layout$limit, init$ncol, layout_storage,
            devices, device_limit, csr = isTRUE(controls$csr_device_cache),
            max_batch = if (is.list(memory_limit)) 4000000L else 1000000L,
            wide_index_bytes = controls$wide_index_bytes, controls = controls)
    } else layout$metal_capacity
    list(output = path, layout_bytes = layout$bytes, backend = backend,
        delta_bytes = layout$delta_bytes,
        peak_ram_estimate = layout$peak_ram_estimate,
        edge_capacity = edge_capacity, limit = layout$limit,
        device_limit = device_limit,
        metal_process_limit = layout$metal_process_limit,
        devices = devices, gpu_identity = identity,
        n.cores = as.integer(n.cores), cpu_update = cpu_update,
        source_paths = source$paths,
        source_identity = source, init_format = init$format,
        n_epochs = controls$n_epochs,
        negative_sample_rate = controls$negative_sample_rate,
        seed = controls$seed, chunk_rows = controls$chunk_rows,
        parameters = massive_umap_plan_parameters(controls, graph,
            learning_rate, min_dist, repulsion_strength, n.cores, cpu_update,
            layout_storage, devices, identity))
}

massive_umap_cuda_plan_controls <- function(controls, graph, devices) {
    if (graph$n_vertices > .Machine$integer.max) {
        controls$wide_index_bytes <- if (graph$index_dtype == "uint64")
            8L else 4L
    } else if (is.null(devices) &&
        isTRUE(getOption("fastEmbedR.cuda_umap_csr_device_cache",
            getOption("fastEmbedR.cuda_umap_graph_cache", TRUE)))) {
        controls$csr_device_cache <- TRUE
    }
    controls
}

massive_umap_plan_parameters <- function(controls, graph, learning_rate,
        min_dist, repulsion_strength, n.cores, cpu_update, layout_storage,
        devices, identity) {
    validate_embedding_neighbor_repair_metadata(
        graph$neighbor_repair, graph$n_vertices)
    controls$neighbor_repair <- graph$neighbor_repair
    c(controls, list(learning_rate = learning_rate,
            min_dist = min_dist, repulsion_strength = repulsion_strength,
            n.cores = as.integer(n.cores),
            cpu_update = cpu_update,
            graph_offset_dtype = graph$offset_dtype,
            graph_index_dtype = graph$index_dtype,
            graph_edge_positions = as.double(graph$n_edges),
            layout_storage = layout_storage),
            if (!is.null(devices)) list(devices = devices,
                gpu_identity = identity))
}

massive_umap_validate_wide_cuda_storage <- function(rows, backend, devices,
        layout_storage) {
    if (rows > .Machine$integer.max && backend == "cuda" &&
        (!is.null(devices) || !identical(layout_storage, "memory"))) stop(
        "Wide CUDA UMAP uses one device and needs device layout storage. ",
        "Omit `devices` and set `layout_storage = 'memory'`.", call. = FALSE)
}

massive_umap_plan_storage <- function(devices, backend, graph,
        init, layout_storage) {
    if (identical(graph$storage, "reciprocal")) {
        if (backend != "cpu" && layout_storage != "memory") stop(
            "Compressed GPU UMAP needs an in-memory layout.", call. = FALSE)
        if (backend == "cuda" && is.null(devices)) umap_pair_feeder()
    }
    massive_umap_validate_wide_cuda_storage(graph$n_vertices, backend,
        devices, layout_storage)
    devices <- massive_validate_devices(devices, backend,
        graph$n_vertices)
    if (!is.null(devices) && layout_storage != "memory") stop(
        "Coordinated CUDA UMAP needs device storage.",
        call. = FALSE)
    if (length(devices) > 1L && graph$n_vertices <=
        (length(devices) - 1L) *
            ceiling(graph$n_vertices / length(devices))) stop(
        "Coordinated CUDA UMAP needs rows on every device.",
        call. = FALSE)
    if (!is.null(devices) && !massive_nccl_available_cpp()) stop(
        "Coordinated CUDA UMAP requires an NCCL-enabled build.",
        call. = FALSE)
    if (!layout_storage %in% c("memory", "mmap", "managed")) stop(
        "`layout_storage` must be 'memory', 'mmap', or 'managed'.",
        call. = FALSE)
    if (backend == "cuda" && layout_storage == "mmap") stop(
        "CUDA full-graph UMAP does not support mmap; ",
        "no CPU fallback was used.", call. = FALSE)
    if (backend == "cpu" && layout_storage == "managed") stop(
        "Managed layout storage requires CUDA; ",
        "no backend fallback was used.", call. = FALSE)
    if (backend == "metal" && layout_storage == "managed") stop(
        "Full-graph Metal UMAP does not support managed storage; ",
        "no backend fallback was used.", call. = FALSE)
    devices
}

massive_umap_cuda_layout_bytes <- function(vertices, dimensions,
        devices) {
    count <- max(1L, length(devices))
    ceiling(vertices / count) * count * dimensions * 4
}

# Mirror umap_pairs::Reader::workspace. Only directed replay needs
# a separate decode window and sparse-cell read-ahead on every rank.
massive_umap_pair_reader_bytes <- function(graph, owners) {
    if (!identical(graph$storage, "reciprocal")) return(0)
    tiles <- ceiling(graph$n_vertices / 65536)
    cells <- tiles * (tiles + 1) / 2
    ahead <- if (graph$n_edges / 2 < cells * 4096)
        8 * tiles * (8192 + 2) else 0
    8 * (cells + 1) + owners * (8 * min(graph$n_edges, 2^23) +
        4 * 1024^2 + ahead)
}

massive_umap_cuda_host_capacity <- function(graph, chunk_rows, bytes,
        devices, csr) {
    # Even one explicitly selected device uses the coordinated COO path.
    n <- graph$n_vertices
    if (!is.null(devices) || !csr) {
        owners <- max(1L, length(devices))
        offsets <- 8 * (min(chunk_rows, n, 65536) + 1)
        per_edge <- if (is.null(devices)) 16 else 40
        return((bytes / owners - offsets) / per_edge)
    }
    target <- if (identical(graph$index_dtype, "uint64")) 16 else 8
    # Row ends take 12 bytes per min(chunk_rows, capacity), plus 8 bytes.
    capacity <- function(room) {
        min(room / 16, max((room - 8) / (target + 12),
            (room - 8 - 12 * chunk_rows) / target))
    }
    plain <- capacity(bytes)
    if (n <= 32 || chunk_rows <= 32 || plain <= 32) return(plain)
    # Above 32 rows the native guard adds a target map and one byte
    # per 16-row group. A batch of 32 still fits without either array.
    guard <- min(n, 2^18) + ceiling(n / 16)
    max(32, capacity(bytes - guard))
}

massive_umap_cuda_capacity <- function(graph, layout_bytes,
                                        chunk_rows, limit,
                                        dimensions, layout_storage,
                                        devices = NULL,
                                        device_limit = Inf,
                                        max_batch = 1000000L, csr = FALSE,
                                        wide_index_bytes = NULL,
                                        controls = NULL) {
    free_bytes <- if (is.null(devices)) {
        massive_cuda_memory_cpp()$free_bytes
    } else massive_auto_cuda_free(devices, graph$n_vertices)
    device_layout <- if (layout_storage == "memory") {
        massive_umap_cuda_layout_bytes(graph$n_vertices,
            dimensions, devices) *
            if (is.null(devices)) 1 else 3
    } else 0
    available <- min(device_limit, free_bytes - 64 * 1024^2) - device_layout
    if (!is.null(wide_index_bytes)) return(massive_umap_cuda_wide_capacity(
        graph, dimensions, chunk_rows, limit, available, max_batch,
        wide_index_bytes))
    host_layout <- if (layout_storage == "managed") {
        layout_bytes
    } else 0
    host_batches <- max(1L, length(devices))
    per_edge <- if (!is.null(devices)) 24 else 16
    room <- limit - 128 * 1024^2 - host_layout -
        min(chunk_rows, 8192L) * dimensions * 4
    host <- function(readers) massive_umap_cuda_host_capacity(graph,
        chunk_rows, room - massive_umap_pair_reader_bytes(graph, readers),
        devices, csr)
    host_capacity <- host(host_batches)
    # Preserve directed replay when it fits. Pair owners can share one
    # validation reader and then consume disjoint 64-bit file ranges.
    if (host_capacity < 1 && host_batches > 1 && dimensions == 2 &&
        identical(graph$storage, "reciprocal") &&
        identical(controls$n_epochs, 200L) &&
        identical(controls$negative_sample_rate, 5L) &&
        isTRUE(getOption("fastEmbedR.cuda_umap_graph_cache", TRUE)) &&
        min(graph$n_edges, max_batch, available / per_edge, host(1)) >= 4)
        host_capacity <- host(1)
    capacity <- floor(min(graph$n_edges, max_batch, available / per_edge,
        host_capacity))
    if (!is.finite(capacity) || capacity < 1) {
        stop("CUDA layout or edge batch exceeds the RAM/VRAM ",
            "budget; no CPU fallback was used.", call. = FALSE)
    }
    as.integer(capacity)
}

massive_umap_cuda_wide_capacity <- function(graph, dimensions, chunk_rows,
        ram, device, max_batch, width) {
    ram <- ram - 128 * 1024^2 - 8 * min(chunk_rows, 8192L) * dimensions - 8
    capacity <- floor(min(graph$n_edges, max_batch, ram / (width + 16),
        device / (2 * width + 8)))
    if (!is.finite(capacity) || capacity < 1) stop(
        "Wide CUDA UMAP layout or edge batch exceeds the RAM/VRAM budget.",
        call. = FALSE)
    as.integer(capacity)
}

umap_graph_weight_methods <- function() {
    c(fuzzy = "umap_fuzzy_union", binary = "umap_binary_union")
}

massive_umap_graph_mode <- function(graph) {
    methods <- umap_graph_weight_methods()
    names(methods)[match(graph$weight_method, methods)]
}

massive_umap_validate_inputs <- function(graph, init, backend,
        n.cores, cpu_update = "sgd", spectral = FALSE) {
    cores <- integer_scalar(n.cores)
    if (!backend %in% c("cpu", "cuda", "metal") ||
        is.na(cores) || cores < 1L ||
        !cpu_update %in% c("sgd", "synchronized") ||
        (backend != "cpu" && cpu_update != "sgd") ||
        (backend == "cpu" && cpu_update == "sgd" && cores != 1L)) stop(
        "CPU UMAP needs one worker for SGD or explicit ",
        "cpu_update='synchronized'; no fallback was used.",
        call. = FALSE)
    if (spectral && backend == "cpu" && identical(graph$storage, "fixed_knn"))
        return(invisible(NULL))
    if (!inherits(graph, "fastEmbedR_massive_graph") ||
        !isTRUE(graph$storage %in% c("csr", "wide_csr", "reciprocal")) ||
        !isTRUE(graph$symmetrized) ||
        !isTRUE(graph$weight_method %in% umap_graph_weight_methods())) {
        stop("`graph` must be a symmetric massive UMAP CSR graph.",
            call. = FALSE)
    }
    if (!spectral && (!inherits(init, "fastEmbedR_massive_matrix") ||
        !init$format %in% c("f32", "fbin") ||
        init$nrow != graph$n_vertices ||
        !init$ncol %in% c(2, 3))) {
        stop("`init` must be file-backed 2D/3D coordinates ",
            "for every graph vertex.", call. = FALSE)
    }
    if (backend == "cuda" &&
        !isTRUE(embedding_cuda_available_cpp())) stop(
        "CUDA full-graph UMAP requires native CUDA; ",
        "no CPU fallback was used.", call. = FALSE)
    if (backend == "metal" &&
        !isTRUE(embedding_metal_available_cpp())) stop(
        "Metal full-graph UMAP needs native Metal; ",
        "no CPU fallback was used.", call. = FALSE)
}

massive_umap_validate_controls <- function(n_epochs,
        negative_sample_rate, learning_rate, min_dist,
        repulsion_strength, seed, chunk_rows) {
    controls <- list(n_epochs = integer_scalar(n_epochs),
        negative_sample_rate = integer_scalar(negative_sample_rate),
        seed = integer_scalar(seed),
        chunk_rows = integer_scalar(chunk_rows))
    if (anyNA(unlist(controls)) || controls$n_epochs < 2L ||
        controls$negative_sample_rate < 0L ||
        controls$negative_sample_rate > 1000L ||
        controls$chunk_rows < 1L ||
        any(!is.finite(c(learning_rate, min_dist,
            repulsion_strength))) || learning_rate <= 0 ||
        min_dist < 0 || min_dist > 1 ||
        repulsion_strength <= 0) {
        stop("Invalid experimental UMAP optimizer controls.",
            call. = FALSE)
    }
    controls
}

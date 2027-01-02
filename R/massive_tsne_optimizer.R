#' Optimize experimental disk-backed t-SNE affinities
#'
#' Optimizes a normalized symmetric CSR affinity graph from disk.
#' The CPU optimizer keeps coordinates and update state in RAM and writes
#' the final coordinates to disk. It normally reads the graph in bounded
#' row blocks. It supports 2D and 3D FFT repulsion and uses 64-bit row
#' indexing for wide CSR layouts.
#'
#' For 2D CPU fits with 30 neighbors and perplexity 30, each affinity has
#' one of two weights. A reciprocal edge has twice the weight of a one-way
#' edge. The optimizer can cache the graph in RAM by marking reciprocal
#' edges in the high bit of each 32-bit neighbor ID. Row offsets remain
#' 64-bit. The on-disk graph and the order of neighbors are unchanged.
#' The cache requires a float32 layout below 64 MiB, at least 64 remaining
#' iterations and room for the optimizer and cache within 80% of the smaller
#' of available RAM and the requested RAM limit. The optimizer checks these
#' conditions again on resume. A fit that used the cache can therefore
#' resume from the same checkpoint by reading the graph in blocks.
#'
#' CUDA streams affinities through a 2D or 3D FFT optimizer. Multiple
#' GPUs keep a shared layout and split velocity and gain rows. Each GPU
#' can reuse complete weighted rows that fit its graph budget.
#' Metal maps the complete read-only graph into shared memory
#' for its 2D or 3D FFT optimizer, or streams bounded graph chunks from SSD.
#' Metal retains coordinates and update state in memory and reserves space
#' for its FFT workspace. It checks the device working-set budget before
#' allocation and during fitting. Graph streaming is not a fully streamed fit.
#' This is a full-graph fit, not landmark projection. Optimization uses
#' fixed iteration counts, without automatic KL stopping. Disk reads can
#' be substantial. All routes can checkpoint optimizer state.
#'
#' @param graph A result of [massive_tsne_affinities()].
#' @param init File-backed `.f32` initial coordinates with two or three columns.
#' @param output New `.f32` output path.
#' @param early_exaggeration_iter,n_iter Iterations in each phase.
#' @param early_exaggeration,exaggeration Phase affinity multipliers.
#' @param learning_rate Positive value or `"auto"` for `n / exaggeration`.
#' @param initial_momentum,final_momentum Phase momentum values.
#' @param min_gain Minimum per-coordinate adaptive gain.
#' @param max_step_norm Maximum update norm; `Inf` disables clipping.
#' @param memory_limit Host RAM budget. Coordinated CUDA fits reserve one
#'   bounded attraction-edge buffer per requested device.
#'   For separate budgets, use `list(ram = "16GB", vram = "8GB")`.
#' @param backend `"cpu"`, `"cuda"`, or `"metal"`. CUDA supports
#'   2D or 3D output with NCCL for multiple GPUs.
#' @param n.cores CPU worker count for FFT, sparse attraction, and updates.
#' @param devices CUDA device IDs. Multiple IDs run one coordinated fit.
#' @param graph_access Metal graph access: `"auto"`, `"mmap"`, or
#'   `"stream"`. Auto maps the graph when it fits the host and Metal
#'   memory budgets, and streams otherwise.
#' @param edge_chunk_capacity Maximum attraction edges per Metal SSD chunk.
#'   `NULL` uses 8,388,608 edges. An explicit capacity also limits the
#'   graph size eligible for automatic mapping.
#' @param checkpoint Save coordinates and optimizer state periodically.
#' @param resume Continue a matching interrupted fit.
#' @param checkpoint_every Iterations between state snapshots.
#' @return An experimental file-backed `fastEmbedR_massive_matrix`.
#'   CUDA results include host-call stage times. In coordinated CUDA fits,
#'   `attraction_sync` includes batch packing, enqueue, and slot waits.
#' @keywords internal
massive_tsne_optimize <- function(graph, init, output,
        early_exaggeration_iter = 250L, n_iter = 500L,
        early_exaggeration = 12, exaggeration = 1,
        learning_rate = "auto", initial_momentum = 0.8,
        final_momentum = 0.8, min_gain = 0.01,
        max_step_norm = Inf, memory_limit = fastembedr_memory_option(),
        backend = "cpu", n.cores = 1L, checkpoint = FALSE,
        resume = FALSE, checkpoint_every = 100L, devices = NULL,
        graph_access = "auto", edge_chunk_capacity = NULL) {
    if (massive_tsne_is_direct(graph) && length(devices) > 1L &&
        (backend != "cuda" || !is.null(graph$packed_graph)))
        stop("Packed or non-CUDA compact t-SNE needs one device.",
            call. = FALSE)
    if (massive_tsne_is_direct(graph) && backend == "metal" &&
        (checkpoint || resume))
        stop("Compact Metal t-SNE requires a fresh fit.", call. = FALSE)
    plan <- massive_tsne_optimize_plan(graph, init, output,
        early_exaggeration_iter, n_iter, early_exaggeration,
        exaggeration, learning_rate, initial_momentum,
        final_momentum, min_gain, max_step_norm, memory_limit,
        backend, n.cores, devices, graph_access,
        edge_chunk_capacity)
    message("EXPERIMENTAL full-graph t-SNE: ", graph$n_vertices,
        " rows; ", graph$n_edges, " edges; backend=", backend)
    saved <- massive_tsne_checkpoint_prepare(plan, checkpoint,
        resume, checkpoint_every)
    if (backend == "cpu")
        plan <- massive_tsne_cpu_cache(plan, graph, saved, memory_limit)
    narrow <- backend != "cpu" && is.null(plan$packed_graph)
    rows <- if (narrow) as.integer(graph$n_vertices) else
        as.double(graph$n_vertices)
    args <- list(graph$offsets_path, graph$indices_path,
        graph$weights_path, graph$access, init$path, plan$output,
        rows, as.integer(init$ncol),
        plan$early_iter, plan$normal_iter, early_exaggeration,
        exaggeration, plan$learning_rate, plan$learning_rate_auto,
        initial_momentum, final_momentum, min_gain, max_step_norm)
    fit <- massive_tsne_native_fit(args, plan, saved, backend)
    if (backend == "cuda" && !identical(
        as.integer(fit$fft_grid_size), plan$fft_grid_size)) stop(
        "CUDA t-SNE changed its planned FFT grid.", call. = FALSE)
    if (!identical(plan$source_identity,
        massive_checkpoint_input_files_identity(plan$source_paths)))
        stop("t-SNE inputs changed during fitting.", call. = FALSE)
    if (length(plan$devices) > 1L) massive_tsne_validate_cuda_fit(
        plan, graph, fit, saved)
    result <- massive_tsne_result(plan, graph, init, fit, saved)
    if (!is.null(saved$sidecar)) unlink(c(saved$latest(), saved$sidecar))
    result
}

massive_tsne_cpu_cache <- function(plan, graph, saved, memory_limit) {
    n <- as.double(graph$n_vertices)
    left <- plan$early_iter + plan$normal_iter - saved$iteration
    if (!identical(graph$weight_method, "tsne_compact_affinity") ||
        !identical(graph$index_dtype, "uint32") ||
        !isTRUE(graph$symmetrized) || !isTRUE(graph$source_k == 30) ||
        !isTRUE(graph$perplexity == 30) || plan$dimensions != 2 ||
        n <= 30 || n >= 2^23 || left < 64 || graph$n_edges < 30 * n ||
        graph$n_edges > 60 * n) return(plan)
    # Reserve even a fully asymmetric graph and one float32 staging tile.
    peak <- plan$peak_ram + 8 * (n + 1) + 4 * 60 * n + 4 * 65536
    available <- massive_available_ram_bytes()
    if (!is.finite(available) || available <= 0 ||
        peak > 0.8 * massive_auto_memory_limit(memory_limit, available))
        return(plan)
    plan$peak_ram <- peak
    plan$graph_access <- "cached_uniform_csr"
    plan
}

massive_tsne_native_fit <- function(args, plan, saved, backend) {
    if (!is.null(plan$packed_graph))
        return(massive_tsne_optimize_cuda_packed_cpp(plan, saved, args[[5L]]))
    if (backend == "cuda") {
        args[[4L]] <- plan$graph_access
        previous_grid <- Sys.getenv("FASTEMBEDR_TSNE_FFT_GRID", NA_character_)
        on.exit(if (is.na(previous_grid))
            Sys.unsetenv("FASTEMBEDR_TSNE_FFT_GRID") else
            Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = previous_grid),
            add = TRUE)
        Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = as.character(plan$fft_grid_size))
        return(do.call(massive_tsne_optimize_cuda_cpp, c(args,
            list(saved$iteration, saved$state_path, saved$every,
                saved$progress, plan$edge_capacity, plan$devices,
                plan$graph_cache_budget, plan$host_cache_budget,
                plan$workers, plan$neighbor_corrections,
                prefetch_ids = isTRUE(plan$prefetch)))))
    }
    if (backend == "metal") {
        return(do.call(massive_tsne_optimize_metal_cpp, c(args[-4L],
            list(saved$iteration, saved$state_path, saved$every,
                saved$progress, plan$graph_access,
                plan$edge_chunk_capacity, plan$neighbor_corrections))))
    }
    if (plan$graph_access %in% c("resident_ids", "cached_uniform_csr"))
        args[[4L]] <- plan$graph_access
    fit <- do.call(massive_tsne_optimize_cpp, c(args,
        list(plan$workers, saved$iteration, saved$state_path,
            saved$every, saved$progress, plan$neighbor_corrections)))
    if (!is.null(plan$neighbor_corrections) &&
        !isTRUE(fit$neighbor_corrections_applied)) stop(
        "CPU t-SNE did not apply the recorded neighbor corrections.",
        call. = FALSE)
    fit
}

massive_tsne_validate_cuda_fit <- function(plan, graph, fit, saved) {
    total <- plan$early_iter + plan$normal_iter
    expected <- as.double(graph$n_edges) *
        as.double(total - saved$iteration)
    direct <- massive_tsne_is_direct(graph)
    owned <- if (direct) {
        count <- length(plan$devices)
        rows <- ceiling(graph$n_vertices / count)
        30 * diff(pmin(graph$n_vertices, seq.int(0, count) * rows))
    } else massive_graph_owner_edge_counts(graph, plan$devices)
    owned <- owned * as.double(total - saved$iteration)
    work <- fit$per_device_attraction_edges
    expected_work <- fit$per_device_expected_edges
    if (!identical(fit$backend_used,
            "native_cuda_fft_graph_coordinated_nccl") ||
        isTRUE(fit$compact_ids) != direct ||
        !identical(as.integer(fit$devices), plan$devices) ||
        !identical(as.integer(fit$iterations), as.integer(total)) ||
        !identical(as.integer(fit$resumed_from_iteration),
            as.integer(saved$iteration)) ||
        !is.numeric(work) || length(work) != length(plan$devices) ||
        any(!is.finite(work)) || any(work < 0) ||
        !is.numeric(expected_work) ||
        length(expected_work) != length(plan$devices) ||
        any(!is.finite(expected_work)) ||
        !identical(as.double(work), as.double(expected_work)) ||
        !identical(as.double(work), as.double(owned)) ||
        sum(expected_work) != expected ||
        sum(work) != expected) stop(
        "Coordinated CUDA t-SNE did not visit every graph edge.",
        call. = FALSE)
    stage <- fit$stage_seconds
    timing <- if (is.list(stage)) unlist(stage[c(
        "repulsion_enqueue", "graph_visit", "attraction_sync",
        "update_sync", "output_write")], use.names = FALSE)
    else numeric()
    if (length(timing) != 5L || !is.numeric(timing) ||
        any(!is.finite(timing)) || any(timing < 0)) stop(
        "Coordinated CUDA t-SNE timing is incomplete.", call. = FALSE)
    invisible(NULL)
}

massive_tsne_result <- function(plan, graph, init, fit, saved) {
    result <- massive_matrix(plan$output, graph$n_vertices, init$ncol)
    result$method <- "tsne"
    result$mode <- if (plan$backend == "cpu" && massive_tsne_is_direct(graph))
        "resident_graph" else "out_of_core_graph"
    result$implementation_identity <-
        massive_checkpoint_implementation_identity()
    result$backend <- fit$backend_used
    result$graph_index <- list(
        offset_dtype = graph$offset_dtype,
        row_id_dtype = graph$index_dtype,
        edge_positions = as.double(graph$n_edges))
    result$optimizer <- fit$repulsion
    result$gpu_devices <- plan$devices
    result$gpu_identity <- plan$gpu_identity
    result$parameters <- plan$parameters
    result$parameters$checkpoint_every <- saved$every
    result$parameters$resumed_from_iteration <- saved$iteration
    result$resources <- massive_tsne_result_resources(plan, graph, fit, saved)
    result$resources$optimizer_row_bits <- fit$row_index_bits
    result$resources$resident_id_index_bits <- fit$resident_id_index_bits
    if (plan$backend == "cpu" && massive_tsne_is_direct(graph))
        result$resources$neighbor_corrections_applied <-
            fit$neighbor_corrections_applied
    if (plan$backend == "metal") {
        result$metal_allocated_bytes_observed <-
            fit$metal_allocated_bytes_observed %||% NA_real_
        result$resources <- c(result$resources, fit[intersect(names(fit),
            c("observed_metal_owned_buffer_peak_bytes", "iterations",
                "metal_memory_measurement_scope"))])
    }
    result$elapsed_seconds_current_call <- fit$elapsed_seconds
    if (!is.null(fit$stage_seconds)) result$stage_seconds <- fit$stage_seconds
    if (!is.null(fit$repulsion_gpu_seconds))
        result$gpu_stage_seconds <- list(
            repulsion = fit$repulsion_gpu_seconds)
    if (length(plan$devices) > 1L) {
        wall <- fit$owner_wall_seconds
        final <- isTRUE(saved$iteration == plan$early_iter + plan$normal_iter)
        if (length(wall) != 1L || !is.numeric(wall) || !is.finite(wall) ||
            wall < 0 || (wall == 0 && !final)) stop(
            "Coordinated CUDA t-SNE lacks owner wall time.", call. = FALSE)
        result$resources$owner_wall_seconds <- fit$owner_wall_seconds
        result$resources$fft_owner_device <- plan$devices[[1L]]
    }
    result$fft_grid_size <- fit$fft_grid_size
    result$elapsed_seconds <- saved$prior_elapsed_seconds + fit$elapsed_seconds
    result$source_identity <- plan$source_identity
    result
}

massive_tsne_cuda_resources <- function(resources, plan, fit) {
    if (isTRUE(fit$packed_ids))
        return(massive_tsne_packed_result(resources, fit))
    resources$graph_access <- plan$graph_access
    resources$neighbor_corrections_applied <- fit$neighbor_corrections_applied
    resources$fft_ownership <- fit$fft_ownership
    resources$per_device_repulsion_rows <- fit$per_device_repulsion_rows
    if (length(fit$owner_grid)) resources$owner_grid <- fit$owner_grid
    multi <- length(plan$devices) > 1L
    resources$graph_feeder <- if (multi) "concurrent_owner" else "serial"
    if (isTRUE(fit$csr_row_stream)) resources$graph_feeder <- "csr_rows"
    cache <- fit$device_graph_cache_bytes %||% 0
    resources$device_graph_cache_bytes <- cache
    resources$estimated_peak_vram_bytes <- plan$peak_vram + cache
    if (cache > 0) resources$graph_feeder <- if (fit$cached_csr_edges > 0)
        "cached_csr_device" else "cached_device"
    if (isTRUE(fit$symmetric_csr)) {
        resources$graph_feeder <- "symmetric_csr_ram_and_device"
        resources$host_graph_cache_bytes <- fit$host_graph_cache_bytes
        resources$estimated_peak_ram_bytes <-
            plan$peak_ram + fit$host_graph_cache_bytes + 24 * plan$edge_capacity
        resources$estimated_peak_vram_bytes <-
            plan$peak_vram + cache + fit$symmetric_upload_device_bytes
    }
    if (!is.null(plan$parameters$csr_device_cache))
        resources$cached_csr_edges <- fit$cached_csr_edges
    resources$graph_upload_payload_bytes <- fit$graph_upload_payload_bytes
    if (multi) resources <- massive_tsne_owner_resources(resources, fit)
    resources$edge_batch_capacity <- plan$edge_capacity
    resources$pinned_batch_bytes <- if (multi)
        24 * plan$edge_capacity * length(plan$devices) else if (
            isTRUE(fit$symmetric_csr))
            24 * plan$edge_capacity else 0
    resources$attraction_timing_scope <-
        if (multi || isTRUE(fit$symmetric_csr))
            "host_pack_enqueue_and_slot_wait" else "kernel_wait"
    if (isTRUE(fit$compact_ids)) {
        resources$graph_feeder <- if (multi)
            "concurrent_owner_compact_ids" else "compact_ids_device_and_host"
        resources$compact_cached_rows <- fit$compact_cached_rows
        resources$reverse_rows <- fit$reverse_rows
        resources$reverse_bytes <- fit$reverse_bytes
        resources$compact_prepare_seconds <- fit$compact_prepare_seconds
        resources$compact_graph_io <- fit$compact_graph_io
        owners <- if (multi) fit$compact_stream_owners else
            as.integer(fit$compact_cached_rows < plan$n_vertices)
        resources$pinned_batch_bytes <- 8 * plan$edge_capacity * owners
    }
    resources
}

massive_tsne_owner_resources <- function(resources, fit) {
    resources$layout_host_upload_bytes <- fit$layout_host_upload_bytes
    resources$optimizer_state_bytes_per_device <-
        fit$optimizer_state_bytes_per_device
    if (!isTRUE(fit$compact_ids)) {
        bytes <- fit$weighted_cache_bytes_per_device
        resources$weighted_cache_bytes_per_device <- bytes
        if (any(bytes > 0))
            resources$graph_feeder <- "cached_weighted_owners"
    }
    resources
}

massive_tsne_cpu_resources <- function(resources, plan, graph, fit) {
    cached <- identical(plan$graph_access, "cached_uniform_csr")
    if (!cached && !massive_tsne_is_direct(graph)) return(resources)
    resources$graph_access <- plan$graph_access
    resources$streaming_scope <- if (cached) "graph_preparation" else "none"
    ids <- if (cached) 4 * graph$n_edges else 2 * resources$graph_bytes
    resources$resident_index_bytes <- ids + 8 * (graph$n_vertices + 1)
    resources$compact_prepare_seconds <- fit$graph_prepare_seconds
    resources$attraction_lookahead <- fit$resident_attraction_lookahead
    resources$attraction_premerged <- fit$resident_attraction_premerged
    resources
}

massive_tsne_result_resources <- function(plan, graph, fit, saved) {
    resources <- list(estimated_peak_ram_bytes = plan$peak_ram,
        estimated_peak_vram_bytes = plan$peak_vram,
        graph_bytes = massive_tsne_graph_bytes(graph),
        checkpoint_disk_bytes = if (saved$every > 0L)
            2 * plan$state_bytes else 0,
        effective_cpu_workers = if (identical(plan$backend, "cpu"))
            fit$n_threads else NULL)
    if (identical(plan$backend, "cuda"))
        resources <- massive_tsne_cuda_resources(resources, plan, fit)
    if (identical(plan$backend, "cpu"))
        resources <- massive_tsne_cpu_resources(resources, plan, graph, fit)
    if (identical(plan$backend, "metal")) {
        resources$graph_access <- switch(plan$graph_access,
            stream = "bounded_stream", stream_ids = "bounded_stream_ids",
            resident_ids = "resident_ids",
            "read_only_mmap")
        resources$streaming_scope <- if (plan$graph_access %in%
            c("stream", "stream_ids")) "graph_upload_only" else "none"
        resources$optimizer_state_residency <-
            "admission_bounded_resident"
        resources$fft_workspace_residency <- "resident_with_reserved_headroom"
        resources$metal_state_admission_bytes <-
            fit$metal_state_admission_bytes %||% NA_real_
        resources$metal_working_set_cap_bytes <-
            fit$metal_working_set_cap_bytes %||% NA_real_
        resources$graph_upload_peak_bytes_estimate <-
            massive_tsne_metal_graph_bytes(graph, plan$graph_access,
                plan$edge_chunk_capacity)
        resources$layout_state_bytes_estimate <-
            graph$n_vertices * plan$dimensions * 24 +
                graph$n_vertices * if (massive_tsne_is_direct(graph)) 16 else 8
        resources$fft_and_misc_reserve_bytes <- 1024 * 1024^2
        if (!is.null(fit$compact_prepare_seconds))
            resources$compact_prepare_seconds <- fit$compact_prepare_seconds
    }
    if (!is.null(fit$per_device_attraction_edges))
        resources$per_device_attraction_edges <-
            fit$per_device_attraction_edges
    if (!is.null(fit$per_device_expected_edges))
        resources$per_device_expected_edges <- fit$per_device_expected_edges
    resources
}

massive_tsne_checkpoint_path <- function(output, checkpoint, resume) {
    massive_checkpoint_validate_controls(checkpoint, resume)
    sidecar <- paste0(output, ".checkpoint.rds")
    if (resume && !file.exists(sidecar))
        stop("No t-SNE checkpoint exists to resume.", call. = FALSE)
    if (!resume && (file.exists(sidecar) ||
        length(Sys.glob(paste0(output, ".iter_*.state.f32*"))))) stop(
        "t-SNE checkpoint files already exist.", call. = FALSE)
    sidecar
}

massive_tsne_checkpoint_prepare <- function(plan, checkpoint,
        resume, checkpoint_every) {
    sidecar <- massive_tsne_checkpoint_path(plan$output, checkpoint, resume)
    if (!checkpoint)
        return(list(iteration = 0L, state_path = "",
            every = 0L, progress = NULL, sidecar = NULL,
            prior_elapsed_seconds = 0))
    every <- integer_scalar(checkpoint_every)
    if (is.na(every) || every < 1L ||
        !identical(as.double(every),
            as.double(checkpoint_every))) stop(
        "`checkpoint_every` must be a positive integer.",
        call. = FALSE)
    extra <- plan$state_bytes * if (resume) 1 else 2
    if (extra + plan$state_bytes / 3 >
        0.8 * massive_disk_available_cpp(plan$output)) stop(
        "t-SNE snapshots exceed the free-disk budget.",
        call. = FALSE)
    signature <- massive_checkpoint_signature(list(version = 1L,
        implementation = massive_checkpoint_implementation_identity(),
        output = plan$output, source = plan$source_identity,
        n_vertices = plan$n_vertices,
        dimensions = plan$dimensions,
        parameters = plan$parameters, checkpoint_every = every))
    saved <- if (resume) {
        massive_tsne_checkpoint_load(plan, sidecar, signature)
    } else {
        list(iteration = 0L, state_path = "", elapsed_seconds = 0)
    }
    state <- new.env(parent = emptyenv())
    state$previous <- saved$state_path
    state$prior_elapsed <- saved$elapsed_seconds
    progress <- function(iteration, snapshot, elapsed_seconds) {
        massive_tsne_checkpoint_commit(plan, sidecar, signature,
            state, iteration, snapshot, elapsed_seconds)
    }
    list(iteration = as.integer(saved$iteration),
        state_path = saved$state_path, every = every,
        progress = progress, sidecar = sidecar,
        prior_elapsed_seconds = saved$elapsed_seconds,
        latest = function() state$previous)
}

massive_tsne_checkpoint_load <- function(plan, sidecar,
        signature) {
    if (!file.exists(sidecar)) stop(
        "No t-SNE checkpoint exists to resume.", call. = FALSE)
    saved <- readRDS(sidecar)
    total <- plan$early_iter + plan$normal_iter
    valid <- is.numeric(saved$iteration) &&
        length(saved$iteration) == 1L &&
        is.finite(saved$iteration) &&
        saved$iteration >= 1L && saved$iteration <= total &&
        saved$iteration == floor(saved$iteration)
    expected <- if (valid) paste0(plan$output, ".iter_",
        saved$iteration, ".state.f32") else NULL
    if (!identical(saved$signature, signature) ||
        !valid ||
        !massive_checkpoint_same_paths(saved$state_path, expected) ||
        !is.numeric(saved$elapsed_seconds) ||
        length(saved$elapsed_seconds) != 1L ||
        !is.finite(saved$elapsed_seconds) ||
        saved$elapsed_seconds < 0 ||
        !file.exists(saved$state_path) ||
        !massive_checkpoint_payload_matches(saved$state_path,
            saved$state_identity, plan$state_bytes, saved$state_md5)) stop(
        "t-SNE checkpoint does not match inputs or controls.",
        call. = FALSE)
    snapshots <- basename(Sys.glob(paste0(plan$output, ".iter_*.state.f32*")))
    if (length(setdiff(snapshots, basename(expected)))) stop(
        "Uncommitted t-SNE snapshot exists; inspect it before ",
        "resuming.", call. = FALSE)
    saved
}

massive_tsne_checkpoint_commit <- function(plan, sidecar,
        signature, state, iteration, snapshot,
        elapsed_seconds) {
    snapshot <- normalizePath(snapshot, winslash = "/", mustWork = TRUE)
    expected <- paste0(plan$output, ".iter_", iteration,
        ".state.f32")
    if (!massive_checkpoint_same_paths(snapshot, expected)) stop(
        "t-SNE snapshot path does not match its iteration.",
        call. = FALSE)
    if (!identical(plan$source_identity,
        massive_checkpoint_input_files_identity(plan$source_paths))) stop(
        "t-SNE inputs changed before checkpoint.", call. = FALSE)
    identity <- massive_checkpoint_file_identity(snapshot)
    if (identity$bytes != plan$state_bytes) stop(
        "t-SNE snapshot size does not match optimizer state.",
        call. = FALSE)
    hash <- unname(tools::md5sum(snapshot))
    if (length(hash) != 1L || is.na(hash)) stop(
        "Cannot hash t-SNE snapshot.", call. = FALSE)
    if (!is.numeric(elapsed_seconds) ||
        length(elapsed_seconds) != 1L ||
        !is.finite(elapsed_seconds) || elapsed_seconds < 0) stop(
        "Invalid t-SNE checkpoint elapsed time.", call. = FALSE)
    saved <- list(signature = signature, iteration = iteration,
        state_path = snapshot, state_identity = identity,
        state_md5 = hash,
        elapsed_seconds = state$prior_elapsed + elapsed_seconds)
    massive_checkpoint_write(saved, sidecar)
    if (nzchar(state$previous)) unlink(state$previous)
    state$previous <- snapshot
}

massive_tsne_devices <- function(devices, backend, rows) {
    selected <- massive_validate_devices(devices, backend, rows)
    if (backend != "cuda") return(NULL)
    if (is.null(selected)) selected <- as.integer(
        massive_cuda_device_cpp())
    if (length(selected) > 1L &&
            !isTRUE(massive_nccl_available_cpp())) stop(
        "Multi-GPU t-SNE requires NCCL; ",
        "no fallback was used.", call. = FALSE)
    if (length(selected) > 1L && rows <=
        (length(selected) - 1L) * ceiling(rows / length(selected))) stop(
        "Coordinated CUDA t-SNE needs rows on every device.",
        call. = FALSE)
    selected
}

massive_tsne_direct_ids <- function(indices, rows, k, perplexity,
        index_dtype = NULL) {
    if (!is.numeric(rows) || length(rows) != 1L || !is.finite(rows) ||
        rows <= 30 || rows != floor(rows) || rows > (2^32 - 1) * 256 ||
        length(k) != 1L || is.na(k) || k != 30 ||
        length(perplexity) != 1L || is.na(perplexity) || perplexity != k)
        stop("Direct IDs require k = perplexity = 30.", call. = FALSE)
    index_dtype <- index_dtype %||% if (rows > 2^32 - 1) "uint64" else "uint32"
    id_bytes <- switch(index_dtype, uint32 = 4, uint64 = 8, 0)
    if (!id_bytes || (id_bytes == 4 && rows > 2^32 - 1))
        stop("Compact t-SNE row IDs exceed the stored width.", call. = FALSE)
    ids <- normalizePath(indices, mustWork = TRUE)
    edges <- as.double(rows) * k
    if (length(ids) != 1L || is.na(file.size(ids)) ||
        file.size(ids) != id_bytes * edges)
        stop("Compact t-SNE ID file has the wrong size.", call. = FALSE)
    structure(list(n_vertices = as.double(rows), n_edges = edges,
        indices_path = ids, offsets_path = "", weights_path = "",
        access = "mmap", index_dtype = index_dtype, offset_dtype = "implicit",
        storage = "tsne_compact_ids", k = k, edge_value = "weight",
        weight_method = "tsne_uniform_ids", perplexity = perplexity,
        file_identity = massive_checkpoint_input_files_identity(ids)),
        class = "fastEmbedR_massive_graph")
}

massive_tsne_prepare_saved_knn <- function(knn, perplexity, output,
        memory_limit, n.cores, backend) {
    if (knn$k == 30L && perplexity == knn$k &&
        backend %in% c("cuda", "metal"))
        return(massive_tsne_saved_direct_ids(knn, perplexity))
    massive_tsne_affinities(knn, perplexity, output, memory_limit,
        n.cores = n.cores, sort_method = "bucketed")
}

massive_tsne_saved_direct_ids <- function(knn, perplexity) {
    identity <- massive_checkpoint_validated_graph_identity(knn,
        c(knn$indices_path, knn$values_path))
    graph <- massive_tsne_direct_ids(knn$indices_path, knn$n_vertices,
        knn$k, perplexity, knn$index_dtype)
    graph$file_identity <- lapply(identity, `[`, 1L)
    graph$neighbor_repair <- knn$neighbor_repair
    graph$neighbor_corrections <- knn$neighbor_corrections
    graph
}

massive_tsne_is_direct <- function(graph) {
    identical(graph$weight_method, "tsne_uniform_ids")
}

massive_tsne_graph_bytes <- function(graph) {
    width <- if (identical(graph$index_dtype, "uint64")) 8 else 4
    if (massive_tsne_is_direct(graph)) return(width * graph$n_edges)
    (width + 4) * graph$n_edges + 8 * (graph$n_vertices + 1)
}

massive_tsne_plan_sources <- function(graph, init) {
    direct <- massive_tsne_is_direct(graph)
    paths <- if (direct) graph$indices_path else
        c(graph$offsets_path, graph$indices_path, graph$weights_path)
    if (direct) massive_tsne_validate_direct_identity(graph)
    else massive_checkpoint_validated_graph_identity(graph, paths)
    if (direct && !is.null(graph$neighbor_corrections))
        paths <- graph$neighbor_repair$source_graph$paths
    c(paths, init$path)
}

massive_tsne_validate_direct_identity <- function(graph) {
    if (!identical(graph$file_identity,
        massive_checkpoint_input_files_identity(graph$indices_path)))
        stop("Compact t-SNE ID file changed.", call. = FALSE)
    if (!(identical(graph$index_dtype, "uint32") ||
        identical(graph$index_dtype, "uint64")) ||
        !identical(graph$file_identity$bytes, massive_tsne_graph_bytes(graph)))
        stop("Compact t-SNE ID file does not match its stored width.",
            call. = FALSE)
}

massive_tsne_validate_graph_init <- function(graph, init, backend) {
    if (length(backend) != 1L || is.na(backend) ||
        !backend %in% c("cpu", "cuda", "metal"))
        stop("Full-graph t-SNE requires CPU, CUDA or Metal; ",
            "no backend fallback was used.", call. = FALSE)
    if (!inherits(graph, "fastEmbedR_massive_graph") ||
        (!massive_tsne_is_direct(graph) &&
            (!identical(graph$weight_method, "tsne_compact_affinity") ||
            !isTRUE(graph$symmetrized)))) stop(
        "Expected a normalized t-SNE affinity graph.", call. = FALSE)
    if (backend != "cpu" && identical(graph$storage, "wide_csr") &&
        (graph$n_vertices > .Machine$integer.max || backend == "metal")) stop(
        "GPU t-SNE optimization requires signed 32-bit row indexing.",
        call. = FALSE)
    if (!inherits(init, "fastEmbedR_massive_matrix") ||
        !identical(init$format, "f32") ||
        init$nrow != graph$n_vertices ||
        !init$ncol %in% c(2, 3)) stop(
        "`init` must be a matching file-backed 2D/3D `.f32` matrix.",
        call. = FALSE)
    if (!is.null(graph$neighbor_corrections) &&
        (!massive_tsne_is_direct(graph) ||
            graph$n_vertices > .Machine$integer.max ||
            !identical(graph$index_dtype, "uint32"))) stop(
        "t-SNE corrections need compact uint32 IDs and signed 32-bit rows.",
        call. = FALSE)
    if (backend != "cpu" && massive_tsne_is_direct(graph)) {
        if (init$ncol != 2L) stop(
            "Compact t-SNE requires a 2D CUDA or Metal fit.", call. = FALSE)
        wide <- !identical(graph$index_dtype, "uint32") ||
            graph$n_vertices > .Machine$integer.max
        if (wide && !(backend == "cuda" && !is.null(graph$packed_graph))) stop(
            "Compact GPU t-SNE requires signed 32-bit rows and uint32 IDs.",
            call. = FALSE)
    }
    if (backend == "cuda" &&
        !isTRUE(embedding_cuda_available_cpp())) stop(
        "Native CUDA t-SNE unavailable; no backend fallback.",
        call. = FALSE)
    if (backend == "metal" &&
        !isTRUE(embedding_metal_available_cpp())) stop(
        "Native Metal t-SNE unavailable; no backend fallback.",
        call. = FALSE)
}

massive_tsne_direct_access <- function(graph, backend, memory_limit) {
    limit <- massive_auto_memory_limit(memory_limit)
    bytes <- massive_tsne_graph_bytes(graph)
    # Leave room for the global optimizer state and bounded I/O buffers.
    mode <- if (backend == "cpu") "resident_ids" else if (backend == "metal") {
        resident <- bytes + 64 * graph$n_vertices + 1024^3 <= 0.8 * limit
        if (resident) "resident_ids" else "stream_ids"
    } else if (bytes <= 0.5 * limit) "mmap" else "stream"
    list(mode = mode, capacity = 8388608L)
}

massive_tsne_graph_access <- function(graph, backend,
        graph_access, edge_chunk_capacity, memory_limit, dimensions = 2L) {
    if (massive_tsne_is_direct(graph)) {
        if (!identical(graph_access, "auto") || !is.null(edge_chunk_capacity))
            stop("Compact t-SNE chooses its own graph access.", call. = FALSE)
        if (!is.null(graph$packed_graph))
            return(list(mode = "packed_direct", capacity = 262144L))
        return(massive_tsne_direct_access(graph, backend, memory_limit))
    }
    explicit_capacity <- !is.null(edge_chunk_capacity)
    edge_chunk_capacity <- edge_chunk_capacity %||% 8388608L
    if (backend != "metal") {
        if (!identical(graph_access, "auto") ||
            !is.numeric(edge_chunk_capacity) ||
            length(edge_chunk_capacity) != 1L ||
            is.na(edge_chunk_capacity) ||
            edge_chunk_capacity != 8388608) stop(
            "Metal graph controls require `backend = 'metal'`.",
            call. = FALSE)
        bytes <- massive_tsne_graph_bytes(graph)
        mode <- if (backend == "cuda" &&
                bytes < 0.4 * massive_auto_memory_limit(memory_limit))
            "mmap" else if (backend == "cuda" && is.list(memory_limit))
            "stream" else graph$access
        return(list(mode = mode, capacity = NULL))
    }
    if (!is.character(graph_access) || length(graph_access) != 1L ||
        is.na(graph_access) ||
        !graph_access %in% c("auto", "mmap", "stream")) stop(
        "Metal `graph_access` must be auto, mmap, or stream.",
        call. = FALSE)
    capacity <- integer_scalar(edge_chunk_capacity)
    if (is.na(capacity) || capacity < 1L ||
        !identical(as.double(capacity),
            as.double(edge_chunk_capacity))) stop(
        "`edge_chunk_capacity` must be a positive integer.",
        call. = FALSE)
    if (graph_access == "auto") {
        eligible <- !explicit_capacity || graph$n_edges <= capacity
        fits <- eligible && massive_tsne_mmap_fits_cpp(graph$n_vertices,
            dimensions, graph$n_edges, massive_auto_memory_limit(memory_limit))
        graph_access <- if (fits) "mmap" else "stream"
    }
    list(mode = graph_access, capacity = capacity)
}

massive_tsne_optimize_plan <- function(graph, init, output,
        early_iter, normal_iter, early_exag, exag, learning_rate,
        momentum, final_momentum, min_gain, max_step,
        memory_limit, backend, n.cores, devices = NULL,
        graph_access = "auto", edge_chunk_capacity = NULL) {
    massive_tsne_validate_graph_init(graph, init, backend)
    if (massive_tsne_is_direct(graph) && length(devices) > 1L &&
        !isTRUE(graph$k == 30 && graph$perplexity == 30 &&
            graph$n_edges == 30 * graph$n_vertices))
        stop("Direct IDs require k = perplexity = 30.", call. = FALSE)
    access <- massive_tsne_graph_access(graph, backend,
        graph_access, edge_chunk_capacity, memory_limit, init$ncol)
    selected <- massive_tsne_devices(devices, backend, graph$n_vertices)
    identity <- if (!is.null(devices))
        massive_cuda_device_uuids(selected) else NULL
    path <- massive_tsne_output_path(output)
    controls <- massive_tsne_validate_controls(early_iter,
        normal_iter, early_exag, exag, learning_rate, momentum,
        final_momentum, min_gain, max_step, n.cores)
    if (backend == "metal" && controls$workers != 1L) stop(
        "Metal t-SNE requires `n.cores = 1`; no backend fallback.",
        call. = FALSE)
    csr_cache <- getOption("fastEmbedR.cuda_tsne_csr_device_cache", TRUE)
    if (backend == "cuda" && length(selected) == 1L &&
        is.logical(csr_cache) && length(csr_cache) == 1L && !is.na(csr_cache))
        controls$parameters$csr_device_cache <- csr_cache
    controls$parameters$devices <- selected
    controls$parameters$gpu_identity <- identity
    if (backend %in% c("metal", "cuda") || massive_tsne_is_direct(graph))
        controls$parameters$graph_access <- access$mode
    if (backend == "metal")
        controls$parameters$edge_chunk_capacity <- access$capacity
    resources <- if (is.null(graph$packed_graph))
        massive_tsne_resource_plan(graph, init, path, memory_limit,
            backend, selected, access$mode, access$capacity, controls$workers)
    else massive_tsne_packed_resources(graph, init, path, memory_limit,
        backend, selected, controls$workers)
    controls$parameters <- massive_tsne_plan_parameters(
        controls$parameters, resources, graph, backend)
    paths <- c(massive_tsne_plan_sources(graph, init),
        resources$packed_graph$path)
    c(list(output = path, source_paths = paths,
        source_identity = massive_checkpoint_input_files_identity(paths),
        n_vertices = graph$n_vertices, dimensions = init$ncol,
        devices = selected, gpu_identity = identity,
        backend = backend, graph_access = access$mode,
        edge_chunk_capacity = access$capacity,
        neighbor_corrections = embedding_graph_corrections(graph)),
        resources, controls)
}

massive_tsne_plan_parameters <- function(parameters, resources, graph,
        backend) {
    validate_embedding_neighbor_repair_metadata(
        graph$neighbor_repair, graph$n_vertices)
    parameters$neighbor_repair <- graph$neighbor_repair
    if (!is.null(graph$neighbor_corrections))
        parameters$neighbor_correction_identity <-
            massive_checkpoint_signature(graph$neighbor_corrections)
    parameters$fft_grid_size <- resources$fft_grid_size
    parameters$device_memory_limit <- resources$device_memory_limit
    if (backend == "cuda")
        parameters$host_cache_budget <- resources$host_cache_budget
    parameters$graph_offset_dtype <- graph$offset_dtype
    parameters$graph_index_dtype <- graph$index_dtype
    parameters$graph_edge_positions <- as.double(graph$n_edges)
    if (!is.null(resources$packed_graph))
        parameters$packed_graph_sha256 <- resources$packed_graph$payload_sha256
    parameters
}

massive_tsne_output_path <- function(output) {
    if (!is.character(output) || length(output) != 1L ||
        is.na(output) || !grepl("\\.f32$", output) ||
        !dir.exists(dirname(output))) stop(
        "`output` must be a new `.f32` path in an existing directory.",
        call. = FALSE)
    path <- file.path(normalizePath(dirname(output)), basename(output))
    if (file.exists(path) || file.exists(paste0(path, ".part"))) stop(
        "t-SNE output or partial file already exists.", call. = FALSE)
    path
}

massive_tsne_metal_graph_bytes <- function(graph, access, capacity) {
    switch(access,
        stream = min(graph$n_edges, capacity) * 8 +
            (min(graph$n_vertices, 262144) + 1) * 8,
        stream_ids = min(graph$n_edges, floor(capacity / 30) * 30) * 4,
        massive_tsne_graph_bytes(graph))
}

massive_tsne_resource_plan <- function(graph, init, path,
        memory_limit, backend, devices, graph_access = "auto",
        edge_chunk_capacity = NULL, workers = 1L) {
    limit <- massive_auto_memory_limit(memory_limit)
    n <- as.double(graph$n_vertices)
    massive_validate_graph_vertices(n)
    if (backend != "cpu" && n > .Machine$integer.max) stop(
        "FFT row count exceeds the native integer limit.", call. = FALSE)
    coords <- n * init$ncol
    grid <- massive_tsne_fft_grid(graph, backend, init$ncol)
    resource <- if (backend == "cuda") massive_tsne_cuda_buffers(graph,
        init$ncol, grid, graph_access, limit, memory_limit, devices,
        workers) else NULL
    peak <- if (backend == "cuda") resource$peak_ram else if (
            backend == "metal") {
        graph_bytes <- massive_tsne_metal_graph_bytes(graph, graph_access,
            edge_chunk_capacity)
        graph_bytes +
            coords * 24 + graph$n_vertices *
                (if (massive_tsne_is_direct(graph)) 16 else 8) +
            1024 * 1024^2
    } else {
        wide <- n > .Machine$integer.max
        row_workspace <- if (init$ncol == 2L || wide) 8 else 4
        id_bytes <- if (n > 2^32 - 1) 8 else 4
        graph_bytes <- if (identical(graph_access, "resident_ids"))
            2 * n * graph$k * id_bytes + 8 * (n + 1) +
                as.double(utils::object.size(graph$neighbor_corrections)) else 0
        coords * 16 + n * row_workspace + 512 * 1024^2 + graph_bytes
    }
    fraction <- if (backend == "cpu" && graph_access == "resident_ids")
        0.9 else 0.8
    if (peak > fraction * limit) stop(sprintf(paste0(
        "t-SNE optimizer exceeds `memory_limit`. Estimated peak is %.2f GiB, ",
        "with %.2f GiB usable after reserve."), peak / 1024^3,
        fraction * limit / 1024^3), call. = FALSE)
    if (coords * 4 > 0.8 * massive_disk_available_cpp(path)) stop(
        "t-SNE output exceeds free disk space.", call. = FALSE)
    list(peak_ram = peak, peak_vram = resource$peak_vram %||% NA_real_,
        fft_grid_size = grid, edge_capacity = resource$edge_capacity,
        state_bytes = coords * 12, graph_cache_budget = resource$cache_budget,
        prefetch = resource$prefetch,
        host_cache_budget = resource$host_cache_budget %||% 0,
        device_memory_limit = resource$device_limit)
}

massive_tsne_cuda_workspace <- function(n, dimensions, grid, feeders) {
    block <- ceiling(n / feeders)
    padded <- block * feeders
    # Replicated coordinates and gradients, local velocities and gains.
    layout <- dimensions * 8 * (padded + block)
    groups <- ceiling(n / 256)
    partial <- 8 * max(4 * min(1024, groups), 2 * groups)
    if (dimensions == 2L)
        return(layout + partial + 9 * (2 * grid)^2 * 8)
    # The FFT owner also holds per-row links and masses, block bounds
    # and double-precision partial sums for the global normalization.
    bins <- ceiling(grid / if (n < 5000) 3 else 2)
    layout + partial + 8 * padded + 44 * groups + 4 * bins^3 +
        2 * (2 * grid)^3 * 8
}

massive_tsne_cuda_buffers <- function(graph, dimensions, grid, access,
        limit, memory_limit, devices, workers = 1L) {
    n <- graph$n_vertices
    feeders <- max(1L, length(devices))
    direct <- massive_tsne_is_direct(graph)
    per_edge <- if (feeders > 1L && !direct) 36 else 12
    legacy <- !direct && identical(graph$index_dtype, "uint64")
    host_per_edge <- if (direct && feeders > 1L) 8 * feeders else
        per_edge * feeders + if (direct || legacy) 8 else 0
    mapped <- if (access == "mmap") massive_tsne_graph_bytes(graph) else 0
    fixed_ram <- 64 * 1024^2 + mapped
    fixed_vram <- massive_tsne_cuda_workspace(n, dimensions, grid,
        feeders) + 256 * 1024^2
    free <- 0.8 * massive_auto_cuda_free(devices, n)
    requested <- if (is.list(memory_limit))
        fastembedr_device_memory_limit(memory_limit) else Inf
    device <- min(free, requested)
    reserve <- 24 * 1024^2
    readers <- direct && feeders == 1L && access == "stream" && workers >= 4L
    # Use the same read-ahead window with automatic or explicit budgets.
    large <- readers && 4 * graph$n_edges > device - fixed_vram &&
        fixed_ram + 4e6 * host_per_edge + reserve <= 0.8 * limit
    max_batch <- if (large || is.list(memory_limit)) 4000000L else 1000000L
    capacity <- min(max_batch, max(1, graph$n_edges),
        floor((0.8 * limit - fixed_ram) / host_per_edge),
        floor((device - fixed_vram) / per_edge))
    if (direct && feeders > 1L) capacity <- 30 * floor(capacity / 30)
    if (!is.finite(capacity) || capacity < 1) stop(
        "CUDA t-SNE layout, FFT workspace or edge batch exceeds ",
        "the RAM or VRAM budget.", call. = FALSE)
    peak_vram <- fixed_vram + capacity * per_edge
    peak_ram <- fixed_ram + capacity * host_per_edge
    # Each reader handles a 4 MiB slice.
    prefetch <- readers && peak_ram + reserve <= 0.8 * limit &&
        min(floor(capacity / 30), n - floor((device - peak_vram) / 120)) *
            120 >= 12 * 1024^2
    cache_setting <- getOption("fastEmbedR.cuda_tsne_symmetric_cache")
    symmetric <- !direct && (isTRUE(cache_setting) ||
        (is.null(cache_setting) && access == "stream" &&
            8 * graph$n_edges > device - peak_vram))
    list(edge_capacity = capacity, peak_vram = peak_vram,
        peak_ram = peak_ram + if (prefetch) reserve else 0, prefetch = prefetch,
        host_cache_budget = if (feeders == 1L && dimensions == 2L && symmetric)
            max(0, 0.9 * limit - peak_ram) else 0,
        device_limit = if (is.list(memory_limit)) requested,
        cache_budget = if (is.finite(requested) || direct || feeders > 1L)
            device - peak_vram else -1)
}

massive_tsne_fft_grid <- function(graph, backend, dimensions = 3L) {
    if (backend == "cuda" && dimensions == 3L) {
        if (graph$n_vertices < 5000) 16L else 64L
    } else if (backend == "cuda") {
        requested <- suppressWarnings(as.integer(
            Sys.getenv("FASTEMBEDR_TSNE_FFT_GRID", "")))
        if (!is.na(requested) && requested %in%
            c(32L, 64L, 128L, 256L, 512L, 1024L)) requested
        else if (graph$n_vertices < 20000) 256L
        else if (graph$n_vertices >= 100000) 1024L
        else 512L
    } else if (backend == "metal" && dimensions == 2L) {
        fallback <- if (graph$n_vertices >= 10000) 256L else 128L
        requested <- suppressWarnings(as.integer(
            Sys.getenv("FASTEMBEDR_TSNE_FFT_GRID", "")))
        if (is.na(requested) || requested < 1L) requested <- fallback
        grid <- 32L
        while (grid < requested && grid < 512L) grid <- grid * 2L
        grid
    } else if (backend == "metal") {
        if (graph$n_vertices < 5000) 16L else 64L
    } else NULL
}

massive_tsne_validate_controls <- function(early_iter, normal_iter,
        early_exag, exag, learning_rate, momentum,
        final_momentum, min_gain, max_step, n.cores) {
    if (!is.numeric(early_iter) || !is.numeric(normal_iter) ||
        length(early_iter) != 1L || length(normal_iter) != 1L) stop(
        "t-SNE iterations must be numeric scalar counts.",
        call. = FALSE)
    iterations <- vapply(list(early_iter, normal_iter),
        integer_scalar, integer(1L))
    if (anyNA(iterations) || any(iterations < 0L) ||
        !identical(as.double(iterations),
            as.double(c(early_iter, normal_iter))) ||
        sum(as.double(iterations)) < 1 ||
        sum(as.double(iterations)) > .Machine$integer.max) stop(
        "t-SNE iterations must be non-negative with a positive total.",
        call. = FALSE)
    values <- c(early_exag, exag, momentum, final_momentum, min_gain)
    if (!is.numeric(values) || length(values) != 5L ||
        any(!is.finite(values)) || any(values[c(1, 2, 5)] <= 0) ||
        any(values[c(3, 4)] < 0) ||
        !is.numeric(max_step) || length(max_step) != 1L ||
        is.na(max_step) || max_step <= 0) stop(
        "Invalid t-SNE phase or step controls.", call. = FALSE)
    automatic <- identical(learning_rate, "auto")
    if (!automatic && (!is.numeric(learning_rate) ||
        length(learning_rate) != 1L ||
        !is.finite(learning_rate) || learning_rate <= 0)) stop(
        "`learning_rate` must be positive or `auto`.", call. = FALSE)
    workers <- integer_scalar(n.cores)
    if (is.na(workers) || workers < 1L || workers > 256L ||
        !identical(as.double(workers), as.double(n.cores))) stop(
        "`n.cores` must be an integer from 1 to 256.", call. = FALSE)
    list(early_iter = iterations[[1L]],
        normal_iter = iterations[[2L]], workers = workers,
        learning_rate_auto = automatic,
        learning_rate = if (automatic) 1 else learning_rate,
        parameters = list(
            early_exaggeration_iter = iterations[[1L]],
            n_iter = iterations[[2L]],
            early_exaggeration = early_exag, exaggeration = exag,
            learning_rate = learning_rate,
            initial_momentum = momentum,
            final_momentum = final_momentum,
            min_gain = min_gain, max_step_norm = max_step,
            n.cores = workers, auto_kld_stop = FALSE))
}

file_cagra_working_memory <- function(limit, backend) {
    if (backend == "cuda") return(min(
        massive_auto_memory_limit(limit),
        fastembedr_device_memory_limit(limit)))
    massive_memory_bytes(limit)
}

precompute_knn_selected_cagra <- function(data, k, output, selection,
        audit_rows, devices, checkpoint, workers, limit, cuda_auto,
        memory_bytes, format) {
    backend <- selection$backend
    eligible <- backend == "cuda" && is.null(devices) &&
        data$ncol <= 4096L && data$nrow <= .Machine$integer.max &&
        isTRUE(k <= 1023L) &&
        !checkpoint && format %in% c("f32", "fbin") &&
        identical(getOption("fastEmbedR.cuda_knn_method", "auto"), "auto")
    if (eligible) {
        lib <- asNamespace("faissR")
        available <- get0("file_cagra_compact_supported_cpp", envir = lib,
            inherits = FALSE)
        fit <- get0("cagra_file_compact_raw_groups", envir = lib,
            inherits = FALSE)
        if (is.function(available) && available() && is.function(fit))
            return(precompute_knn_file_compact(data, k, output, selection,
                audit_rows, workers, limit, fit))
    }
    if (selection$method == "cagra_sharded") return(
        precompute_knn_file_cagra_sharded(data, k, output, selection,
            audit_rows, devices, checkpoint))
    budget <- if (cuda_auto && length(devices) < 2L)
        massive_cuda_memory_cpp()$free_bytes else memory_bytes
    precompute_knn_file_cagra(data, k, output, budget, selection, audit_rows,
        massive_validate_devices(devices, backend, data$nrow),
        checkpoint, workers)
}

file_cagra_audit_rows <- function(audit_rows, n) {
    audit_rows <- integer_scalar(audit_rows)
    if (is.na(audit_rows) || audit_rows < 0L ||
        audit_rows > min(n, 10000L)) stop(
        "`audit_rows` must be between zero and 10,000 rows.", call. = FALSE)
    audit_rows
}

precompute_knn_file_compact <- function(data, k, output, selection,
        audit_rows, workers, limit, fit) {
    k <- validate_precompute_k(k, data$nrow - 1L, "nrow(data) - 1")
    audit_rows <- file_cagra_audit_rows(audit_rows, data$nrow)
    host <- massive_auto_memory_limit(limit)
    device <- fastembedr_device_memory_limit(limit)
    output_bytes <- 8 * as.double(data$nrow) * k
    paths <- massive_knn_paths(output, output_bytes)
    identity <- massive_checkpoint_source_identity(data)
    routed <- get0("cagra_file_spatial_default", envir = asNamespace("faissR"),
        inherits = FALSE)
    if (is.function(routed)) {
        prefix <- sub("\\.indices\\.u32$", "", paths[["indices"]])
        index <- routed(data, k, prefix, selection$target_recall, workers,
            host, device)
        if (identical(index$backend_used, "cuda_cuvs_cagra_compact_routed"))
            return(precompute_knn_spatial_graph(data, paths, selection,
                audit_rows, k, identity, index))
        if (!is.character(index$reason) || length(index$reason) != 1L)
            stop("faissR returned an invalid routed CAGRA admission result.",
                call. = FALSE)
        selection$execution_reason <- index$reason
    }
    parts <- stats::setNames(paste0(unname(paths), ".part"), names(paths))
    on.exit(unlink(parts), add = TRUE)
    consume <- function(query, first, count, group, result) {
        massive_full_knn_assert_source(data, identity)
        massive_merge_knn_shard_cpp(parts[["indices"]], parts[["distances"]],
            result$indices, result$distances, query, first, count,
            data$nrow, k, first_shard = group == 1L)
    }
    index <- fit(data, k, device, selection$target_recall, workers, consume,
        host_limit = host)
    massive_full_knn_assert_source(data, identity)
    massive_knn_finish(NULL, NULL, parts, paths, data$nrow, k)
    resources <- list(chunk_rows = index$params$query_batch_rows,
        output_bytes = output_bytes, reference_group_rows = index$shard_rows,
        reference_chunk_rows = max(index$shard_rows),
        cpu_worker_limit = index$workers,
        memory_limit_bytes = host, vram_budget_bytes = device)
    setup <- list(k = k, workers = workers, resources = resources,
        target_recall = selection$target_recall)
    measure <- list(search_seconds = index$query_seconds,
        graph_write_seconds = index$merge_write_seconds,
        seconds = index$query_seconds + index$merge_write_seconds)
    graph <- massive_file_cagra_graph(data, output, setup, index, selection,
        measure, identity)
    graph$reference_group_timings <- index$groups
    massive_full_knn_audit(graph, data, audit_rows, setup)
}

precompute_knn_spatial_graph <- function(data, paths, selection, audit_rows,
        k, identity, index) {
    stopifnot(identical(unname(index$paths), unname(paths)))
    massive_full_knn_assert_source(data, identity)
    selection$execution_reason <- "cuda_spatial_cagra_admitted"
    resources <- list(chunk_rows = index$params$query_batch_rows,
        reference_chunk_rows = max(index$partition_rows),
        reference_group_rows = index$partition_rows,
        cpu_worker_limit = index$workers,
        memory_limit_bytes = index$memory$host_budget_bytes,
        vram_budget_bytes = index$memory$device_budget_bytes,
        output_bytes = 8 * as.double(data$nrow) * k,
        routed_query_rows = index$queried_rows,
        candidate_and_output_bytes = index$candidate_and_output_bytes)
    setup <- list(k = k, workers = index$workers, resources = resources,
        target_recall = selection$target_recall)
    measure <- list(search_seconds = index$query_seconds,
        graph_write_seconds = index$merge_write_seconds,
        seconds = index$query_seconds + index$merge_write_seconds)
    prefix <- sub("\\.indices\\.u32$", "", paths[["indices"]])
    graph <- massive_file_cagra_graph(data, prefix, setup, index, selection,
        measure, identity)
    graph$reference_group_timings <- index$groups
    graph$routing_seconds <- index$routing_seconds
    massive_full_knn_audit(graph, data, audit_rows, setup)
}

precompute_knn_file_cagra <- function(data, k, output, memory_bytes,
        selection, audit_rows, devices, checkpoint, workers = 1L) {
    multi <- length(devices) > 1L && selection$backend == "cuda" &&
        selection$method == "cagra_width4"
    if (checkpoint || (!is.null(devices) && !multi)) stop(
        "File-backed CAGRA needs checkpointing off. CUDA width-four CAGRA ",
        "supports an explicit set of two or more devices.", call. = FALSE)
    k <- validate_precompute_k(k, data$nrow - 1L, "nrow(data) - 1")
    audit_rows <- file_cagra_audit_rows(audit_rows, data$nrow)
    entry <- if (multi) "cuvs_cagra_wide_file_multi" else if (
        selection$backend == "metal") "metal_cagra_file" else
        "cuvs_cagra_wide_file"
    builder <- get0(entry, envir = asNamespace("faissR"), inherits = FALSE)
    if (!is.function(builder)) stop(
        "The installed faissR lacks file-backed CAGRA support.", call. = FALSE)
    profile <- selection$cuda_cagra_profile
    resources <- list(chunk_rows = profile$batch_rows %||%
        (if (multi) 4096L else 1024L),
        output_bytes = 8 * as.double(data$nrow) * k,
        reference_chunk_rows = min(data$nrow, floor(192e6 / (4 * data$ncol))))
    paths <- massive_knn_paths(output, resources$output_bytes)
    identity <- massive_checkpoint_source_identity(data)
    arguments <- list(data, k, resources$chunk_rows, memory_bytes,
        selection$target_recall, selection$method == "cagra_width4")
    if (multi) arguments$devices <- devices
    if (multi && "merge_workers" %in% names(formals(builder)))
        arguments$merge_workers <- min(2L, workers)
    if (!is.null(profile)) arguments$profile <- profile
    index <- do.call(builder, arguments)
    on.exit(index$release(), add = TRUE)
    resources$chunk_rows <- index$output_batch_rows %||%
        index$query_batch_rows %||% resources$chunk_rows
    resources$memory_limit_bytes <-
        index$params$memory_limit_bytes %||% memory_bytes
    massive_full_knn_assert_source(data, identity)
    setup <- list(paths = paths, k = k, workers = 1L, resources = resources,
        target_recall = selection$target_recall, exact = FALSE,
        backend_used = index$backend_used,
        search_batch = index$search_batch, checkpoint_every = 1L)
    measurement <- massive_full_knn_stream(data, setup, NULL)
    index$release()
    on.exit(NULL)
    graph <- massive_file_cagra_graph(data, output, setup,
        index, selection, measurement, identity)
    massive_full_knn_audit(graph, data, audit_rows, setup)
}

massive_file_cagra_graph <- function(data, output, setup,
        index, selection, measurement, identity) {
    graph <- massive_knn_graph(output, data$nrow, setup$k)
    graph$backend <- selection$backend
    graph$method <- index$backend_used
    graph$knn_provider <- "faissR"
    graph$knn_selection <- selection
    graph$residency <- "file-backed"
    graph$index_residency <- selection$backend
    graph$query_storage <- "file_backed_float32"
    graph$index_reused <- TRUE
    graph$device_ids <- index$device_ids
    graph$exact <- FALSE
    graph$target_recall <- setup$target_recall
    graph$recall_audited <- FALSE
    graph$source_identity <- identity
    graph$implementation_identity <-
        massive_checkpoint_implementation_identity()
    graph$faissr_identity <- massive_faissr_identity()
    graph$resources <- setup$resources
    graph$resources$reference_bytes <- index$reference_bytes
    graph$resources$device_bytes_estimate <- index$device_bytes_estimate
    graph$resources$host_batch_bytes_estimate <- index$host_batch_bytes_estimate
    graph$resources$host_workspace_required_bytes <-
        index$host_workspace_required_bytes
    graph$resources$owned_metal_bytes <- index$owned_metal_bytes
    graph$resources$observed_metal_owned_buffer_peak_bytes <-
        index$observed_metal_owned_buffer_peak_bytes
    graph$resources$metal_memory_measurement_scope <-
        index$metal_memory_measurement_scope
    graph$resources$device_free_bytes_at_build <-
        index$device_free_bytes_at_build
    graph$cagra_settings <- index$params
    graph$query_merge_overlap_enabled <- index$query_merge_overlap_enabled
    graph$source_read_and_upload_seconds <- index$source_read_and_upload_seconds
    graph$build_seconds <- index$build_seconds
    graph$build_and_upload_seconds <- index$build_and_upload_seconds
    graph$build_timing <- index$build_timing
    graph$shard_rows <- index$shard_rows
    if (is.function(index$search_timing)) {
        graph$search_timing <- index$search_timing()
    }
    graph$knn_search_seconds <- measurement$search_seconds
    graph$graph_write_seconds <- measurement$graph_write_seconds
    graph$search_and_write_seconds <- measurement$seconds
    graph$total_seconds <- (index$build_and_upload_seconds %||%
        (index$source_read_and_upload_seconds + index$build_seconds)) +
        graph$search_and_write_seconds
    graph
}

file_cagra_shard_fit <- function(data, first, rows, k, selection, parts,
        initial, identity, builder) {
    resources <- selection$resources
    profile <- list(graph_degree = resources$graph_degree,
        intermediate_degree = resources$intermediate_degree,
        batch_rows = resources$chunk_rows,
        memory_limit_bytes = resources$memory_limit_bytes)
    if (!is.null(resources$builder)) profile$builder <- resources$builder
    reference <- massive_matrix_rows(data, first, rows)
    index <- builder(reference, k, resources$chunk_rows,
        resources$memory_limit_bytes, selection$target_recall, TRUE, profile)
    on.exit(index$release(), add = TRUE)
    if (!is.function(index$query_batch)) stop(
        "The installed faissR lacks external file-backed CAGRA queries.",
        call. = FALSE)
    times <- c(search = 0, write = 0)
    query_first <- 1L
    while (query_first <= data$nrow) {
        massive_full_knn_assert_source(data, identity)
        count <- as.integer(min(resources$chunk_rows,
            data$nrow - query_first + 1L))
        started <- proc.time()[[3L]]
        result <- index$query_batch(data, query_first, count)
        times[["search"]] <- times[["search"]] + proc.time()[[3L]] - started
        if (!identical(result$backend_used, "cuda_cuvs_cagra_file_query") ||
            !isTRUE(result$index_reused)) stop(
            "Sharded CAGRA changed backend or rebuilt a query index.",
            call. = FALSE)
        started <- proc.time()[[3L]]
        massive_merge_knn_shard_cpp(parts[["indices"]], parts[["distances"]],
            result$indices, result$distances, query_first, first, rows,
            data$nrow, k, initial)
        times[["write"]] <- times[["write"]] + proc.time()[[3L]] - started
        query_first <- query_first + count
    }
    list(timing = c(upload = index$source_read_and_upload_seconds,
        build = index$build_seconds, times), params = index$params,
        device = index$device_ids)
}

precompute_knn_file_cagra_sharded <- function(data, k, output, selection,
        audit_rows, devices, checkpoint) {
    if (checkpoint || !is.null(devices)) stop(
        "File-backed sharded CAGRA requires checkpointing off and one GPU.",
        call. = FALSE)
    k <- validate_precompute_k(k, data$nrow - 1L, "nrow(data) - 1")
    audit_rows <- file_cagra_audit_rows(audit_rows, data$nrow)
    builder <- get0("cuvs_cagra_wide_file", envir = asNamespace("faissR"),
        inherits = FALSE)
    if (!is.function(builder)) stop(
        "The installed faissR lacks file-backed CAGRA support.", call. = FALSE)
    resources <- selection$resources
    paths <- massive_knn_paths(output, resources$output_bytes)
    parts <- stats::setNames(paste0(unname(paths), ".part"), names(paths))
    on.exit(unlink(parts), add = TRUE)
    identity <- massive_checkpoint_source_identity(data)
    first <- 1L
    base <- floor(data$nrow / resources$n_shards)
    remainder <- data$nrow %% resources$n_shards
    timing <- c(upload = 0, build = 0, search = 0, write = 0)
    for (shard in seq_len(resources$n_shards)) {
        count <- base + as.integer(shard <= remainder)
        fit <- file_cagra_shard_fit(data, first, count, k, selection, parts,
            shard == 1L, identity, builder)
        timing <- timing + fit$timing
        first <- first + count
    }
    massive_full_knn_assert_source(data, identity)
    finish <- proc.time()[[3L]]
    massive_knn_finish(NULL, NULL, parts, paths, data$nrow, k)
    timing[["write"]] <- timing[["write"]] + proc.time()[[3L]] - finish
    index <- list(backend_used = "cuda_cuvs_cagra_file_sharded",
        device_ids = fit$device, params = c(fit$params, resources[
            c("n_shards", "reference_chunk_rows")]),
        device_bytes_estimate = resources$device_bytes_estimate,
        host_batch_bytes_estimate = resources$host_batch_bytes_estimate,
        source_read_and_upload_seconds = timing[["upload"]],
        build_seconds = timing[["build"]])
    measurement <- list(search_seconds = timing[["search"]],
        graph_write_seconds = timing[["write"]],
        seconds = sum(timing[c("search", "write")]))
    setup <- list(k = k, workers = 1L, resources = resources,
        target_recall = selection$target_recall)
    graph <- massive_file_cagra_graph(data, output, setup,
        index, selection, measurement, identity)
    massive_full_knn_audit(graph, data, audit_rows, setup)
}

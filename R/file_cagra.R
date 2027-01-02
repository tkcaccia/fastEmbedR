file_cagra_working_memory <- function(limit, backend) {
    if (backend == "cuda") return(min(
        massive_auto_memory_limit(limit),
        fastembedr_device_memory_limit(limit)))
    massive_memory_bytes(limit)
}

file_cagra_limits <- function(limit, backend, shared) {
    if (backend != "cuda" || !is.list(limit)) return(shared)
    requested <- fastembedr_memory_component(limit, "ram")
    vram <- fastembedr_device_memory_limit(limit)
    if (identical(requested, "available")) {
        if (is.infinite(vram)) return(shared)
    } else if (massive_memory_bytes(requested) == vram) return(shared)
    ram <- massive_auto_memory_limit(limit)
    if (ram == vram) return(shared)
    c(ram = unname(ram), vram = unname(vram))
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
    if (selection$method == "cagra_spatial") {
        selected <- massive_validate_devices(devices, backend, data$nrow)
        if (checkpoint || length(selected) < 2L)
            stop("Invalid multi-GPU spatial CAGRA dispatch.", call. = FALSE)
        return(precompute_knn_file_compact(data, k, output, selection,
            audit_rows, workers, limit, NULL, selected))
    }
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
    metal_grouped <- backend == "metal" &&
        identical(selection$reason, "metal_cagra_grouped_for_capacity")
    if (metal_grouped || selection$method == "cagra_sharded") return(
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

file_cagra_spatial_fit <- function(data, k, paths, target, workers,
        host, device, devices) {
    routed <- get0("cagra_file_spatial_default", envir = asNamespace("faissR"),
        mode = "function", inherits = FALSE)
    if (!is.function(routed)) {
        if (!is.null(devices))
            stop("faissR does not support multi-GPU spatial CAGRA.")
        return(NULL)
    }
    prefix <- sub("\\.indices\\.u32$", "", paths[["indices"]])
    if (is.null(devices))
        return(routed(data, k, prefix, target, workers, host, device))
    index <- routed(data, k, prefix, target, workers, host, device,
        devices = devices)
    if (!identical(index$backend_used,
        "cuda_cuvs_multi_cagra_compact_routed") ||
        !identical(index$device_ids, devices))
        stop("Unexpected multi-GPU spatial CAGRA result.")
    index
}

precompute_knn_file_compact <- function(data, k, output, selection,
        audit_rows, workers, limit, fit, devices = NULL) {
    k <- validate_precompute_k(k, data$nrow - 1L, "nrow(data) - 1")
    audit_rows <- file_cagra_audit_rows(audit_rows, data$nrow)
    host <- massive_auto_memory_limit(limit)
    device <- fastembedr_device_memory_limit(limit)
    output_bytes <- 8 * as.double(data$nrow) * k
    paths <- massive_knn_paths(output, output_bytes)
    identity <- massive_checkpoint_source_identity(data)
    index <- file_cagra_spatial_fit(data, k, paths, selection$target_recall,
        workers, host, device, devices)
    if (!is.null(index)) {
        if (!is.null(devices) ||
            identical(index$backend_used, "cuda_cuvs_cagra_compact_routed"))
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
    selection$execution_reason <- if (length(index$device_ids) > 1L)
        "cuda_multi_spatial_admitted" else "cuda_spatial_cagra_admitted"
    resources <- list(chunk_rows = index$params$query_batch_rows,
        reference_chunk_rows = max(index$partition_rows),
        reference_group_rows = index$partition_rows,
        cpu_worker_limit = index$workers,
        memory_limit_bytes = index$memory$host_budget_bytes,
        vram_budget_bytes = index$memory$device_budget_bytes,
        output_bytes = 8 * as.double(data$nrow) * k,
        routed_query_rows = index$queried_rows,
        candidate_and_output_bytes = index$candidate_and_output_bytes)
    resources$parallel <- index$memory$parallel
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

file_cagra_multi_select <- function(request) {
    build <- get0("cuvs_cagra_wide_file_multi", envir = asNamespace("faissR"),
        mode = "function", inherits = FALSE)
    routed <- get0("cagra_file_spatial_default", asNamespace("faissR"),
        mode = "function", inherits = FALSE)
    if (is.function(routed) && "devices" %in% names(formals(routed)) &&
        is.null(getOption("faissR.cuvs_cagra_compact_profile")))
        request$allow_cuda_spatial <- TRUE
    required <- c("build_workers", "merge_workers", "device_limit")
    if (is.function(build) && all(required %in% names(formals(build))))
        return(faissr_knn_select_cpp(request))
    message <- paste("Update faissR to enforce CPU worker and memory limits",
        "for file-backed multi-GPU CAGRA.")
    plan <- tryCatch(faissr_knn_select_cpp(request), error = function(e)
        stop(conditionMessage(e), "\n", message, call. = FALSE))
    if (identical(plan$method, "cagra_width4")) stop(message, call. = FALSE)
    plan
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
    builder <- get(entry, asNamespace("faissR"), mode = "function",
        inherits = FALSE)
    profile <- selection$cuda_cagra_profile
    resources <- list(chunk_rows = profile$batch_rows %||%
        (if (multi) 4096L else 1024L),
        output_bytes = 8 * as.double(data$nrow) * k,
        reference_chunk_rows = min(data$nrow, floor(192e6 / (4 * data$ncol))))
    paths <- massive_knn_paths(output, resources$output_bytes)
    identity <- massive_checkpoint_source_identity(data)
    admission <- selection$cuda_cagra_admission
    if (!is.null(admission$device_limit_bytes))
        memory_bytes <- admission$memory_limit_bytes
    arguments <- list(data, k, resources$chunk_rows, memory_bytes,
        selection$target_recall, selection$method == "cagra_width4")
    arguments$device_limit <- admission$device_limit_bytes
    if (multi) arguments <- c(arguments, list(devices = devices,
        merge_workers = min(2L, workers), build_workers = workers))
    if (!is.null(profile)) arguments$profile <- profile
    index <- do.call(builder, arguments)
    on.exit(index$release(), add = TRUE)
    resources$chunk_rows <- index$output_batch_rows %||%
        index$query_batch_rows %||% resources$chunk_rows
    resources$memory_limit_bytes <-
        index$params$memory_limit_bytes %||% memory_bytes
    resources$device_limit_bytes <- index$params$device_limit_bytes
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

file_cagra_shard_query <- function(index, data, first, count,
        reference_first, metal) {
    if (data$nrow > .Machine$integer.max) {
        data <- massive_matrix_rows(data, first, count)
        first <- 1L
    }
    if (metal) {
        result <- index$query_batch(data, first, count,
            reference_first = as.integer(reference_first))
        expected <- "faissr_native_metal_cagra_file_query"
    } else {
        result <- index$query_batch(data, first, count)
        expected <- "cuda_cuvs_cagra_file_query"
    }
    if (!identical(result$backend_used, expected) ||
        !isTRUE(result$index_reused)) stop(
        "Sharded CAGRA changed backend or rebuilt a query index.",
        call. = FALSE)
    result
}

file_cagra_shard_index <- function(builder, reference, k, selection) {
    resources <- selection$resources
    arguments <- list(reference, k, resources$chunk_rows,
        resources$memory_limit_bytes, selection$target_recall,
        selection$backend == "cuda")
    if (selection$backend == "cuda") {
        arguments$profile <- list(graph_degree = resources$graph_degree,
            intermediate_degree = resources$intermediate_degree,
            batch_rows = resources$chunk_rows,
            memory_limit_bytes = resources$memory_limit_bytes)
        arguments$device_limit <- resources$device_limit_bytes
        if (!is.null(resources$builder))
            arguments$profile$builder <- resources$builder
    }
    do.call(builder, arguments)
}

file_cagra_shard_fit <- function(data, first, rows, k, selection, parts,
        initial, identity, builder) {
    resources <- selection$resources
    metal <- selection$backend == "metal"
    reference <- massive_matrix_rows(data, first, rows)
    index <- file_cagra_shard_index(builder, reference, k, selection)
    on.exit(index$release(), add = TRUE)
    if (!is.function(index$query_batch)) stop(
        "The installed faissR lacks external file-backed CAGRA queries.",
        call. = FALSE)
    if (metal && (!identical(index$backend_used,
        "faissr_native_metal_cagra_file") ||
        !identical(index$device_ids, 0L) ||
        !identical(index$params$builder, "metal_nn_descent_overlapping_tiles")))
        stop("Sharded CAGRA did not build a tiled Metal NN-descent index.",
            call. = FALSE)
    times <- c(search = 0, write = 0, query_read = 0, native_search = 0)
    query_first <- 1
    staging <- 0
    while (query_first <= data$nrow) {
        massive_full_knn_assert_source(data, identity)
        count <- as.integer(min(resources$chunk_rows,
            data$nrow - query_first + 1L))
        started <- proc.time()[[3L]]
        result <- file_cagra_shard_query(index, data, query_first, count,
            first, metal)
        times[["search"]] <- times[["search"]] + proc.time()[[3L]] - started
        if (metal) {
            times[["query_read"]] <- times[["query_read"]] +
                (result$query_read_seconds %||% 0)
            times[["native_search"]] <- times[["native_search"]] +
                (result$search_seconds %||% 0)
            staging <- max(staging, result$query_staging_bytes %||% 0)
        }
        started <- proc.time()[[3L]]
        massive_merge_knn_shard_cpp(parts[["indices"]], parts[["distances"]],
            result$indices, result$distances, query_first, first, rows,
            data$nrow, k, initial)
        times[["write"]] <- times[["write"]] + proc.time()[[3L]] - started
        query_first <- query_first + count
    }
    list(timing = c(upload = index$source_read_and_upload_seconds %||% 0,
        build = index$build_seconds %||% 0, times), params = index$params,
        device = index$device_ids, staging = staging)
}

file_cagra_shard_output <- function(output, rows, output_bytes,
        staged = FALSE) {
    index_bytes <- if (rows > (2^32 - 1)) 8L else 4L
    paths <- massive_knn_paths(output, output_bytes,
        index_bytes = index_bytes)
    if (!staged && rows <= .Machine$integer.max)
        return(list(prefix = output, paths = paths))
    if (any(full_backed_artifact_exists(c(paths, paste0(paths, ".part")))))
        stop("CAGRA graph output already exists.", call. = FALSE)
    work <- tempfile(paste0(basename(output), ".cagra-stage-"),
        dirname(paths[[1L]]))
    list(work = work, prefix = file.path(work, basename(output)),
        paths = stats::setNames(file.path(work, basename(paths)), names(paths)),
        finals = paths)
}

file_cagra_remove_owned_links <- function(paths, expected) {
    for (i in seq_along(paths)) {
        current <- tryCatch(massive_graph_publication_identity_cpp(paths[[i]]),
            error = function(e) NA_character_)
        if (identical(current, expected[[i]])) unlink(paths[[i]])
    }
}

file_cagra_publish_staged <- function(graph, output) {
    massive_checkpoint_validated_graph_identity(graph, output$paths)
    expected <- massive_graph_publication_identity_cpp(output$paths)
    if (anyNA(expected) || anyDuplicated(expected))
        stop("CAGRA staging files are missing or aliased.", call. = FALSE)
    committed <- FALSE
    on.exit(if (!committed) suspendInterrupts(
        file_cagra_remove_owned_links(output$finals, expected)), add = TRUE)
    suspendInterrupts({
        massive_graph_publish_links(output$paths, output$finals, expected,
            committed = FALSE)
        if (!all(file.remove(output$paths))) stop(
            "Cannot retire staged CAGRA graph files.", call. = FALSE)
        massive_graph_publication_match(output$finals, expected)
        identity <- massive_checkpoint_input_files_identity(output$finals)
        graph$indices_path <- output$finals[[1L]]
        graph$values_path <- graph$distances_path <- output$finals[[2L]]
        graph$file_identity <- identity[c("paths", "bytes", "modified")]
        graph$validated_input_identity <- identity
        committed <- TRUE
        graph
    })
}

file_cagra_sharded_builder <- function(backend = "cuda") {
    stopifnot(backend %in% c("cuda", "metal"))
    library <- asNamespace("faissR")
    entry <- if (backend == "metal") "metal_cagra_file" else
        "cuvs_cagra_wide_file"
    builder <- get0(entry, envir = library, inherits = FALSE)
    if (!is.function(builder) || (backend == "metal" &&
        !is.function(get0("file_metal_cagra_query_cpp", envir = library,
            inherits = FALSE)))) stop(
        "The installed faissR lacks file-backed sharded CAGRA support.",
        call. = FALSE)
    builder
}

file_cagra_assert_metal_group_plan <- function(data, k, resources) {
    planned <- unlist(resources[c("n_shards", "chunk_rows",
        "reference_chunk_rows", "memory_limit_bytes")], use.names = FALSE)
    if (length(planned) != 4L || !is.numeric(planned) ||
        any(!is.finite(planned) | planned < 1 | planned != floor(planned)) ||
        data$nrow > .Machine$integer.max || resources$n_shards < 2L ||
        floor(data$nrow / resources$n_shards) <= k ||
        ceiling(data$nrow / resources$n_shards) >
            resources$reference_chunk_rows || resources$chunk_rows > 1024L ||
        !isTRUE(resources$output_bytes == 8 * as.double(data$nrow) * k))
        stop("Invalid faissR grouped Metal CAGRA plan.", call. = FALSE)
}

precompute_knn_file_cagra_sharded <- function(data, k, output, selection,
        audit_rows, devices, checkpoint) {
    if (checkpoint || !is.null(devices)) stop(
        "File-backed sharded CAGRA requires checkpointing off and one GPU.",
        call. = FALSE)
    k <- validate_precompute_k(k, data$nrow - 1L, "nrow(data) - 1")
    audit_rows <- file_cagra_audit_rows(audit_rows, data$nrow)
    metal <- selection$backend == "metal"
    if (metal) file_cagra_assert_metal_group_plan(data, k, selection$resources)
    builder <- file_cagra_sharded_builder(selection$backend)
    work <- file_cagra_shard_output(output, data$nrow,
        selection$resources$output_bytes, staged = metal)
    owned <- FALSE
    on.exit(if (owned) unlink(work$work, recursive = TRUE), add = TRUE)
    if (!is.null(work$work)) suspendInterrupts({
        if (!dir.create(work$work, mode = "0700", showWarnings = FALSE))
            stop("Cannot create a private CAGRA staging directory.",
                call. = FALSE)
        owned <- TRUE
    })
    run_file_cagra_sharded(data, k, work, selection, audit_rows, builder)
}

file_cagra_shards_fit <- function(data, k, parts, selection, identity,
        builder) {
    resources <- selection$resources
    first <- 1
    base <- floor(data$nrow / resources$n_shards)
    remainder <- data$nrow %% resources$n_shards
    timing <- c(upload = 0, build = 0, search = 0, write = 0, query_read = 0,
        native_search = 0)
    staging <- 0
    for (shard in seq_len(resources$n_shards)) {
        count <- base + as.integer(shard <= remainder)
        fit <- file_cagra_shard_fit(data, first, count, k, selection, parts,
            shard == 1L, identity, builder)
        timing <- timing + fit$timing
        staging <- max(staging, fit$staging)
        first <- first + count
    }
    list(timing = timing, params = fit$params, device = fit$device,
        staging = staging)
}

run_file_cagra_sharded <- function(data, k, output, selection, audit_rows,
        builder) {
    resources <- selection$resources
    paths <- output$paths
    parts <- stats::setNames(paste0(unname(paths), ".part"), names(paths))
    if (is.null(output$work)) on.exit(unlink(parts), add = TRUE)
    identity <- massive_checkpoint_source_identity(data)
    fit <- file_cagra_shards_fit(data, k, parts, selection, identity, builder)
    timing <- fit$timing
    massive_full_knn_assert_source(data, identity)
    finish <- proc.time()[[3L]]
    massive_knn_finish(NULL, NULL, parts, paths, data$nrow, k)
    timing[["write"]] <- timing[["write"]] + proc.time()[[3L]] - finish
    method <- if (selection$backend == "metal") {
        resources$query_staging_bytes <- fit$staging
        "faissr_native_metal_cagra_file_query"
    } else {
        "cuda_cuvs_cagra_file_sharded"
    }
    index <- list(backend_used = method, device_ids = fit$device,
        params = c(fit$params, resources[c("n_shards",
            "reference_chunk_rows")]),
        device_bytes_estimate = resources$device_bytes_estimate,
        host_batch_bytes_estimate = resources$host_batch_bytes_estimate,
        source_read_and_upload_seconds = timing[["upload"]],
        build_seconds = timing[["build"]])
    measurement <- list(search_seconds = timing[["search"]],
        graph_write_seconds = timing[["write"]],
        seconds = sum(timing[c("search", "write")]))
    if (selection$backend == "metal") index$search_timing <- function()
        list(query_read_seconds = timing[["query_read"]],
            native_search_seconds = timing[["native_search"]])
    setup <- list(k = k, workers = 1L, resources = resources,
        target_recall = selection$target_recall)
    graph <- massive_file_cagra_graph(data, output$prefix, setup,
        index, selection, measurement, identity)
    graph <- massive_full_knn_audit(graph, data, audit_rows, setup)
    if (!is.null(output$work)) return(file_cagra_publish_staged(graph, output))
    graph
}

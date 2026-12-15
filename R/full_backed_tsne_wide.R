full_backed_wide_tsne_controls <- function(data, policy, settings, workers,
        memory_limit, devices) {
    if (settings$backend != "cuda") stop(
        "Full-data Metal t-SNE needs signed 32-bit rows.", call. = FALSE)
    if (!isTRUE(settings$n_components == 2L) ||
        !isTRUE(policy$perplexity == 30L && policy$n_neighbors == 30L)) stop(
        "Full-data wide CUDA t-SNE requires 2D and k = perplexity = 30.",
        call. = FALSE)
    if (!is.null(devices) || workers < 3L) stop(
        "Full-data wide CUDA t-SNE requires the default CUDA device ",
        "and at least three CPU workers.", call. = FALSE)
    method <- getOption("fastEmbedR.cuda_knn_method", "auto")
    if (length(method) != 1L ||
        !method %in% c("auto", "cagra_sharded")) stop(
        "Wide CUDA t-SNE needs automatic or sharded CAGRA selection.",
        call. = FALSE)
    init <- settings$Y_init
    if (!is.null(init) && !identical(init$format, "f32")) stop(
        "Wide CUDA t-SNE needs a 2D float32 layout.", call. = FALSE)
    do.call(massive_tsne_validate_controls,
        massive_tsne_graph_schedule(settings$optimizer, workers))
    file_cagra_sharded_builder()
    vram <- massive_tsne_wide_pack_vram(data$nrow, memory_limit, devices)
    massive_tsne_wide_pack_state_budget(data$nrow,
        massive_auto_memory_limit(memory_limit), vram)
}

full_backed_wide_tsne_pack_directory <- function(output) {
    paste0(output, ".packed-knn")
}

full_backed_wide_tsne_artifact_files <- function(directory) {
    file.path(directory, c("graph.pairs", "receipt.rds"))
}

full_backed_wide_tsne_lock <- function(output) {
    if (!is.character(output) || length(output) != 1L ||
        is.na(output) || !grepl("\\.f32$", output) ||
        !dir.exists(dirname(output))) stop(
        "`output` must be a .f32 path in an existing directory.",
        call. = FALSE)
    parent <- normalizePath(dirname(output), winslash = "/", mustWork = TRUE)
    output <- file.path(parent, basename(output))
    lock <- wide_tsne_output_lock_cpp(paste0(output, ".pipeline-lock"))
    list(output = output, lock = lock)
}

full_backed_wide_tsne_remove_empty <- function(directory) {
    if (!full_backed_artifact_exists(directory)) return(invisible(NULL))
    if (!identical(normalizePath(directory, winslash = "/", mustWork = TRUE),
            directory) ||
        !dir.exists(directory) ||
        length(list.files(directory, all.files = TRUE, no.. = TRUE)) ||
        unlink(directory, recursive = TRUE, expand = FALSE) != 0L) stop(
        "Wide t-SNE will only retire its empty, owned directories.",
        call. = FALSE)
    invisible(NULL)
}

full_backed_wide_tsne_retire_pack <- function(stage, directory) {
    files <- full_backed_wide_tsne_artifact_files(directory)
    if (full_backed_artifact_exists(directory) &&
        (!dir.exists(directory) ||
        !identical(normalizePath(directory, winslash = "/", mustWork = TRUE),
            directory) ||
        length(setdiff(list.files(directory, all.files = TRUE, no.. = TRUE),
            basename(files))))) stop(
        "Wide t-SNE packed directory is not owned by this checkpoint.",
        call. = FALSE)
    full_backed_remove_knn(full_backed_retirable_files(stage, files))
    full_backed_wide_tsne_remove_empty(directory)
}

full_backed_wide_tsne_pack_stage <- function(neighbors, perplexity, init,
        output, memory_limit, workers, devices, directory, state) {
    files <- full_backed_wide_tsne_artifact_files(directory)
    saved <- full_backed_checkpoint_get(state, "packed", files)
    if (!is.null(saved)) {
        resolved <- normalizePath(directory, winslash = "/", mustWork = TRUE)
        if (!identical(resolved, directory) ||
            !identical(massive_tsne_packed_receipt(saved$object)$path,
                files[[1L]])) stop(
            "Wide t-SNE packed stage does not match its owned directory.",
            call. = FALSE)
        return(list(object = saved$object, seconds = saved$seconds,
            state = state))
    }
    if (full_backed_artifact_exists(directory)) stop(
        "Completed one-call packed graph lacks a stage checkpoint.",
        call. = FALSE)
    started <- proc.time()[[3L]]
    graph <- massive_tsne_saved_direct_ids(neighbors, perplexity)
    graph <- massive_tsne_prepare_wide_pack(graph, init, output, memory_limit,
        workers, devices, checkpoint = !is.null(state), directory = directory)
    seconds <- proc.time()[[3L]] - started
    state <- full_backed_checkpoint_stage(state, "packed", graph, files,
        seconds)
    list(object = graph, seconds = seconds, state = state)
}

full_backed_wide_tsne_workspace <- function(output, persistent) {
    directory <- full_backed_wide_tsne_pack_directory(output)
    if (persistent) return(list(directory = directory, scratch = NULL))
    scratch <- tempfile(paste0(basename(directory), ".work-"),
        tmpdir = dirname(output))
    if (!dir.create(scratch, mode = "0700", showWarnings = FALSE)) stop(
        "Cannot reserve one-call packed t-SNE scratch space.", call. = FALSE)
    list(directory = file.path(scratch, "pack"), scratch = scratch)
}

full_backed_wide_tsne_validate_restart <- function(state, paths, directory) {
    occupied <- c(paths$output, paste0(paths$output, ".part"))
    if (is.null(state$stages$packed)) occupied <- c(occupied, directory,
        paste0(paths$output, ".checkpoint.rds"),
        Sys.glob(paste0(paths$output, ".iter_*.state.f32*")))
    if (any(full_backed_artifact_exists(occupied))) stop(
        "Wide t-SNE found an output without a matching stage checkpoint.",
        call. = FALSE)
    if (!is.null(state$stages$knn)) return(invisible(NULL))
    parent <- dirname(paths$knn)
    staging <- paste0(basename(paths$knn), ".cagra-stage-")
    if (any(startsWith(list.files(parent, all.files = TRUE), staging))) stop(
        "An interrupted sharded KNN staging directory needs inspection.",
        call. = FALSE)
    invisible(NULL)
}

run_full_backed_wide_gpu_tsne <- function(data, output, policy, settings,
        extra, controls, memory_limit, devices, landmark_method, checkpoint,
        resume, workers) {
    full_backed_wide_tsne_controls(data, policy, settings, workers,
        memory_limit, devices)
    scope <- full_backed_wide_tsne_lock(output)
    on.exit(wide_tsne_output_unlock_cpp(scope$lock), add = TRUE)
    route <- if (checkpoint) list(knn_route = "cagra_sharded",
        faissr = massive_faissr_identity(), cuda_uuid =
            massive_cuda_device_uuids(massive_tsne_devices(devices,
                "cuda", data$nrow)))
    directory <- full_backed_wide_tsne_pack_directory(scope$output)
    if (!resume) {
        if (full_backed_artifact_exists(directory)) stop(
            "One-call packed output already exists; choose a new output.",
            call. = FALSE)
        massive_tsne_checkpoint_path(scope$output, checkpoint, resume)
    }
    request <- full_backed_tsne_request(data, scope$output, policy, settings,
        workers, memory_limit, devices, checkpoint, resume, route)
    if (!is.null(request$completed)) return(request$completed)
    paths <- request$paths
    keep_knn <- settings$keep_knn
    if (resume) full_backed_wide_tsne_validate_restart(request$state,
        paths, directory)
    work <- full_backed_wide_tsne_workspace(paths$output,
        persistent = checkpoint || keep_knn)
    if (!is.null(work$scratch)) on.exit(
        unlink(work$scratch, recursive = TRUE, expand = FALSE),
        add = TRUE, after = FALSE)
    knn <- full_backed_knn_stage(data, policy$n_neighbors, "cuda", workers,
        paths, memory_limit, devices, request$state, settings$target_recall,
        within_stage_checkpoint = FALSE)
    files <- full_backed_stage_files(paths$knn, knn$object)
    identity <- massive_checkpoint_validated_graph_identity(knn$object, files)
    owned <- list(files = files, identity = identity)
    prepared <- full_backed_init_stage(data, settings$Y_init, paths, 2L,
        "cuda", workers, settings$seed, memory_limit, devices, TRUE, knn$state)
    packed <- full_backed_wide_tsne_pack_stage(knn$object, policy$perplexity,
        prepared$object$layout, paths$output, memory_limit, workers, devices,
        work$directory, prepared$state)
    graph <- packed$object
    settings$n_threads <- workers
    settings$perplexity <- policy$perplexity
    optimized <- full_backed_tsne_fit(graph, prepared$object, paths, settings,
        extra, controls, memory_limit, devices, landmark_method, checkpoint)
    full_backed_wide_tsne_finish(data, knn, prepared, packed, optimized,
        work, owned, paths, workers, keep_knn, memory_limit, checkpoint)
}

full_backed_wide_tsne_finish <- function(data, knn, prepared, packed,
        optimized, work, owned, paths, workers, keep_knn, memory_limit,
        checkpoint) {
    graph <- packed$object
    prior <- optimized$fit$elapsed_seconds -
        optimized$fit$elapsed_seconds_current_call
    fit <- full_backed_pipeline_record(optimized$fit, data, knn$object,
        graph, prepared$object, knn$seconds, packed$seconds,
        prepared$seconds, optimized$seconds + prior, workers, workers, "cuda",
        keep_knn, memory_limit)
    fit$pipeline$stage_resources$graph$packed_bytes <-
        graph$packed_graph$encoded_bytes
    fit$pipeline$graph_released <- !keep_knn
    if (!keep_knn) fit$pipeline["graph"] <- list(NULL)
    if (checkpoint) return(full_backed_checkpoint_finalize(packed$state,
        fit, paths, keep_knn))
    if (!keep_knn) {
        if (unlink(work$scratch, recursive = TRUE, expand = FALSE) != 0L ||
            full_backed_artifact_exists(work$scratch)) stop(
            "Could not retire one-call packed t-SNE scratch space.",
            call. = FALSE)
        full_backed_remove_knn(full_backed_retirable_files(owned, owned$files))
    }
    fit
}

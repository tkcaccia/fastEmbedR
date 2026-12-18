full_backed_checkpoint_open <- function(data, paths, controls,
        checkpoint, resume) {
    massive_checkpoint_validate_controls(checkpoint, resume)
    if (!checkpoint) return(NULL)
    signature <- massive_checkpoint_signature(list(
        version = 1L,
        implementation = massive_checkpoint_implementation_identity(),
        input = if (identical(data$storage, "fixed_knn"))
            massive_graph_preparation_identity(data) else
            massive_checkpoint_source_identity(data),
        paths = paths, controls = controls))
    if (!resume) {
        if (file.exists(paths$checkpoint)) stop(
            "One-call checkpoint already exists; use `resume = TRUE`.",
            call. = FALSE)
        state <- list(version = 1L, signature = signature,
            stages = list(), path = paths$checkpoint)
        massive_checkpoint_write(state, paths$checkpoint)
        return(state)
    }
    state <- tryCatch(readRDS(paths$checkpoint),
        error = function(e) NULL)
    if (!is.list(state) || !identical(state$version, 1L) ||
        !identical(state$signature, signature) ||
        !identical(state$path, paths$checkpoint) ||
        !is.list(state$stages)) stop(
        "One-call checkpoint does not match source or controls.",
        call. = FALSE)
    state
}

full_backed_checkpoint_stage <- function(state, name, object,
        files, seconds) {
    if (is.null(state)) return(NULL)
    state$stages[[name]] <- list(object = object,
        identity = massive_checkpoint_input_files_identity(files),
        seconds = seconds)
    massive_checkpoint_write(state, state$path)
    state
}

full_backed_checkpoint_get <- function(state, name, files) {
    if (is.null(state)) return(NULL)
    stage <- state$stages[[name]]
    if (is.null(stage)) return(NULL)
    identity <- tryCatch(massive_checkpoint_input_files_identity(files),
        error = function(e) NULL)
    if (!identical(identity, stage$identity)) stop(
        "One-call checkpoint artifact changed or is missing.",
        call. = FALSE)
    stage
}

full_backed_checkpoint_finish <- function(state) {
    if (is.null(state)) return(invisible(NULL))
    if (unlink(state$path, expand = FALSE) != 0L ||
        full_backed_artifact_exists(state$path)) stop(
        "Could not retire completed one-call checkpoint.",
        call. = FALSE)
    invisible(NULL)
}

full_backed_stage_files <- function(prefix, object, manifest = NULL) {
    index <- object$indices_path
    if (!is.character(index) || length(index) != 1L || is.na(index))
        stop("One-call stage lacks an index file descriptor.", call. = FALSE)
    files <- full_backed_artifact_paths(prefix, manifest,
        wide = endsWith(index, ".indices.u64"))
    recorded <- if (is.null(manifest)) c(index, object$values_path) else
        c(object$offsets_path, index, object$weights_path, object$manifest_path)
    if (!massive_checkpoint_same_names(recorded, files)) stop(
        "One-call stage returned files outside its artifact inventory.",
        call. = FALSE)
    files
}

full_backed_knn_route <- function(backend, workers) {
    list(backend = backend,
        workers = if (backend == "metal") 1L else workers)
}

full_backed_knn_stage <- function(data, k, backend, workers,
        paths, memory_limit, devices, state, target_recall = 0.99,
        within_stage_checkpoint = !is.null(state)) {
    saved <- full_backed_checkpoint_get(state, "knn",
        full_backed_stage_files(paths$knn, state$stages$knn$object))
    if (!is.null(saved)) return(list(object = saved$object,
        seconds = saved$seconds, state = state))
    if (any(full_backed_artifact_exists(
            full_backed_artifact_paths(paths$knn)))) stop(
        "Completed one-call KNN lacks a stage checkpoint.",
        call. = FALSE)
    sidecar <- paste0(paths$knn, ".checkpoint.rds")
    started <- proc.time()[[3L]]
    route <- full_backed_knn_route(backend, workers)
    neighbors <- precompute_knn(data, k = k, backend = route$backend,
        n.cores = route$workers, storage = "file_backed",
        output = paths$knn,
        memory_limit = memory_limit, devices = devices,
        target_recall = target_recall,
        checkpoint = within_stage_checkpoint,
        resume = within_stage_checkpoint && file.exists(sidecar))
    seconds <- proc.time()[[3L]] - started
    state <- full_backed_checkpoint_stage(state, "knn",
        neighbors, full_backed_stage_files(paths$knn, neighbors), seconds)
    list(object = neighbors, seconds = seconds, state = state)
}

full_backed_prepare_umap_graph <- function(data, knn, paths,
        memory_limit, keep_knn, workers, graph_mode, paired = FALSE) {
    started <- proc.time()[[3L]]
    stages <- knn$state$stages
    neighbors <- knn$object
    if (is.null(stages$graph) && is.null(stages$membership))
        neighbors <- repair_embedding_neighbors_if_available(data, neighbors,
            1L, memory_limit, workers)
    if (paired) return(umap_pair_matrix_stage(neighbors, paths, workers,
        memory_limit, keep_knn, knn$state, proc.time()[[3L]] - started))
    full_backed_umap_graph_stage(neighbors, paths, memory_limit, keep_knn,
        workers, knn$state, graph_mode, proc.time()[[3L]] - started)
}

full_backed_umap_graph_stage <- function(neighbors, paths,
        memory_limit, keep_knn, workers, state, graph_mode = "fuzzy",
        repair_seconds = 0) {
    started <- proc.time()[[3L]] - repair_seconds
    if (is.null(state)) return(list(
        object = massive_umap_fuzzy_graph(neighbors,
            output = paths$graph, memory_limit = memory_limit,
            sort_method = "bucketed", consume_knn = !keep_knn,
            n.cores = workers, graph_mode = graph_mode),
        seconds = proc.time()[[3L]] - started, state = NULL))
    if (graph_mode == "binary") return(full_backed_checkpoint_graph(
        state, "graph", paths$graph, ".fuzzy.rds", function(resume) {
            massive_umap_fuzzy_graph(neighbors, output = paths$graph,
                memory_limit = memory_limit, graph_mode = graph_mode,
                checkpoint = TRUE, resume = resume,
                .retain_publication = TRUE)
        }, repair_seconds))
    membership_files <- c(neighbors$indices_path,
        paste0(paths$knn, ".weights.f32"))
    saved <- full_backed_checkpoint_get(state, "membership",
        membership_files)
    if (is.null(saved)) {
        weight <- membership_files[[2L]]
        if (file.exists(weight)) stop(
            "Completed UMAP memberships lack a stage checkpoint.",
            call. = FALSE)
        membership <- massive_umap_memberships(neighbors,
            checkpoint = TRUE,
            resume = file.exists(paste0(weight,
                ".checkpoint.rds")), n.cores = workers)
        state <- full_backed_checkpoint_stage(state, "membership",
            membership, membership_files,
            proc.time()[[3L]] - started)
    } else membership <- saved$object
    membership_seconds <- state$stages$membership$seconds
    result <- full_backed_checkpoint_graph(state, "graph",
        paths$graph, ".fuzzy.rds", function(resume) {
            massive_umap_fuzzy_graph(membership,
                output = paths$graph, memory_limit = memory_limit,
                sort_method = "global", checkpoint = TRUE,
                resume = resume, .retain_publication = TRUE)
        })
    list(object = result$object,
        seconds = membership_seconds + result$seconds,
        state = result$state)
}

full_backed_checkpoint_graph <- function(state, stage, prefix,
        manifest_suffix, build, preparation_seconds = 0) {
    saved <- full_backed_checkpoint_get(state, stage,
        full_backed_stage_files(prefix, state$stages[[stage]]$object,
            manifest_suffix))
    sidecar <- paste0(prefix, ".sort-checkpoint.rds")
    if (!is.null(saved)) {
        massive_graph_publication_retire(sidecar, saved$object)
        return(list(object = saved$object, seconds = saved$seconds,
            state = state))
    }
    inner_resume <- !is.null(state) && file.exists(sidecar)
    if (!inner_resume && any(full_backed_artifact_exists(
            full_backed_artifact_paths(prefix, manifest_suffix)))) stop(
        "Completed one-call graph lacks a stage checkpoint.",
        call. = FALSE)
    started <- proc.time()[[3L]]
    graph <- build(inner_resume)
    seconds <- proc.time()[[3L]] - started + preparation_seconds
    state <- full_backed_checkpoint_stage(state, stage, graph,
        full_backed_stage_files(prefix, graph, manifest_suffix), seconds)
    massive_graph_publication_retire(sidecar, graph)
    list(object = graph, seconds = seconds, state = state)
}

full_backed_tsne_graph_stage <- function(neighbors, perplexity,
        paths, memory_limit, workers, keep_knn, state, data = NULL) {
    started <- proc.time()[[3L]]
    if (is.null(state)) {
        neighbors <- full_backed_tsne_neighbors(
            neighbors, data, perplexity, memory_limit, workers)
        bucketed <- !identical(neighbors$storage, "wide_fixed_knn")
        files <- if (!bucketed && !keep_knn)
            full_backed_stage_files(paths$knn, neighbors)
        owned <- if (length(files)) list(identity =
            massive_checkpoint_validated_graph_identity(neighbors, files))
        graph <- massive_tsne_affinities(neighbors,
            perplexity = perplexity, output = paths$graph,
            memory_limit = memory_limit, n.cores = workers,
            sort_method = if (bucketed) "bucketed" else "global",
            consume_knn = bucketed && !keep_knn)
        if (length(files)) full_backed_remove_knn(
            full_backed_retirable_files(owned, files))
        return(list(object = graph,
            seconds = proc.time()[[3L]] - started, state = NULL))
    }
    result <- full_backed_checkpoint_graph(state, "graph",
        paths$graph, ".affinity.rds", function(resume) {
            corrected <- full_backed_tsne_neighbors(
                neighbors, data, perplexity, memory_limit, workers)
            massive_tsne_affinities(corrected,
                perplexity = perplexity, output = paths$graph,
                memory_limit = memory_limit, n.cores = workers,
                sort_method = "global", checkpoint = TRUE,
                resume = resume, .retain_publication = TRUE)
        })
    list(object = result$object,
        seconds = result$seconds,
        state = result$state)
}

full_backed_tsne_neighbors <- function(neighbors, data, perplexity,
        memory_limit, workers) {
    if (is.null(data) || !isTRUE(neighbors$k == perplexity)) return(neighbors)
    repair_embedding_neighbors_if_available(data, neighbors, 2L,
        memory_limit, workers)
}

full_backed_init_stage <- function(data, init, paths, dimensions,
        backend, workers, seed, memory_limit, devices, tsne, state,
        graph = NULL) {
    files <- if (!is.null(init)) init$path else if (!tsne) {
        paths$spectral
    } else c(paths$pca, paste0(paths$pca, ".manifest.rds"),
        sub("\\.f32$", ".init.f32", paths$pca))
    basis <- if (is.null(init) && !tsne && backend == "cuda" &&
        !is.null(state)) paste0(paths$spectral, ".basis.chk") else character()
    saved <- full_backed_checkpoint_get(state, "init", files)
    if (!is.null(saved)) {
        if (length(basis)) unlink(c(basis, paste0(basis, ".tmp")))
        return(list(object = saved$object,
            seconds = saved$seconds, state = state))
    }
    generated <- if (tsne) paths$pca else paths$spectral
    if (is.null(init) && file.exists(generated) &&
        !any(file.exists(basis))) stop(
        "Completed one-call initialization lacks a stage checkpoint.",
        call. = FALSE)
    if (is.null(init) && !tsne &&
        file.exists(paste0(generated, ".part"))) {
        if (is.null(state) || unlink(paste0(generated, ".part")) != 0L)
            stop("Could not retire incomplete spectral output.",
                call. = FALSE)
    }
    sidecar <- paste0(paths$pca, ".checkpoint.rds")
    started <- proc.time()[[3L]]
    prepared <- full_backed_pipeline_init(data, init, paths,
        dimensions, backend, workers, seed, memory_limit,
        devices, graph = graph, tsne = tsne,
        checkpoint = !is.null(state),
        resume = !is.null(state) && file.exists(sidecar))
    seconds <- proc.time()[[3L]] - started
    state <- full_backed_checkpoint_stage(state, "init",
        prepared, files, seconds)
    if (length(basis)) unlink(c(basis, paste0(basis, ".tmp")))
    list(object = prepared, seconds = seconds, state = state)
}

full_backed_checkpoint_completed <- function(state, paths,
        keep_knn) {
    saved <- full_backed_checkpoint_get(state, "fit",
        paths$output)
    if (is.null(saved)) return(NULL)
    full_backed_checkpoint_finalize(state, saved$object,
        paths, keep_knn)
}

full_backed_retirable_files <- function(stage, files, retire = files) {
    owned <- stage$identity
    if (!massive_checkpoint_same_names(owned$paths, files)) stop(
        "One-call cleanup does not own the requested artifact paths.",
        call. = FALSE)
    present <- files %in% retire & full_backed_artifact_exists(files)
    existing <- files[present]
    if (!length(existing)) return(existing)
    links <- Sys.readlink(existing)
    if (any(!is.na(links) & nzchar(links)) ||
        any(file.info(existing)$isdir %in% TRUE) ||
        !identical(massive_checkpoint_input_files_identity(existing),
            lapply(owned, `[`, present))) stop(
        "One-call cleanup artifact changed since its checkpoint.",
        call. = FALSE)
    existing
}

full_backed_checkpoint_retire_knn <- function(state, prefix) {
    knn <- state$stages$knn
    if (is.null(knn)) return(invisible(NULL))
    files <- full_backed_stage_files(prefix, knn$object)
    existing <- full_backed_retirable_files(knn, files)
    membership <- state$stages$membership
    if (!is.null(membership)) {
        weight <- paste0(prefix, ".weights.f32")
        existing <- c(existing, full_backed_retirable_files(
            membership, c(files[[1L]], weight), weight))
    }
    full_backed_remove_knn(existing)
}

full_backed_remove_knn <- function(existing) {
    if (length(existing) && unlink(existing, expand = FALSE) != 0L) stop(
        "Could not retire one-call KNN files.", call. = FALSE)
    if (any(full_backed_artifact_exists(existing))) stop(
        "One-call KNN files remain after cleanup.", call. = FALSE)
    invisible(NULL)
}

full_backed_checkpoint_finalize <- function(state, fit, paths,
        keep_knn) {
    if (is.null(state)) return(fit)
    if (is.null(state$stages$fit)) state <-
        full_backed_checkpoint_stage(state, "fit", fit,
            paths$output, NA_real_)
    if (!keep_knn) {
        packed <- state$stages$packed
        if (!is.null(packed)) full_backed_wide_tsne_retire_pack(
            packed, full_backed_wide_tsne_pack_directory(paths$output))
        full_backed_checkpoint_retire_knn(state, paths$knn)
    }
    full_backed_checkpoint_finish(state)
    fit
}

full_backed_pipeline_start <- function(data, output, dimensions,
        memory_limit, init, controls, checkpoint, resume,
        keep_knn) {
    paths <- full_backed_pipeline_paths(data, output,
        dimensions, memory_limit, init, resume)
    state <- full_backed_checkpoint_open(data, paths,
        c(controls, list(init = if (is.null(init)) NULL else
            massive_checkpoint_source_identity(init))),
        checkpoint, resume)
    completed <- if (resume) full_backed_checkpoint_completed(
        state, paths, keep_knn) else NULL
    list(paths = paths, state = state, completed = completed)
}

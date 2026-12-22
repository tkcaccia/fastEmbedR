massive_graph_publication_plan <- function(prefix, x, manifest_suffix) {
    ext <- if (identical(x$index_dtype, "uint64")) ".u64" else ".u32"
    list(work = paste0(prefix, ".work"),
        payload = paste0(prefix, c(".offsets.u64", paste0(".indices", ext),
            ".weights.f32")),
        manifest = paste0(prefix, manifest_suffix),
        sidecar = paste0(prefix, ".sort-checkpoint.rds"))
}

massive_graph_publication_read <- function(path) {
    state <- tryCatch(readRDS(path), error = function(e) NULL)
    if (!is.list(state)) stop("Graph sort checkpoint is unreadable.",
        call. = FALSE)
    state
}

massive_graph_payload_bytes <- function(x, built) {
    width <- if (identical(x$index_dtype, "uint64")) 8 else 4
    n <- built$n_edges
    if (!identical(as.double(built$n_vertices), as.double(x$n_vertices)) ||
        length(n) != 1L || !is.finite(n) || n < 2 || n %% 2 != 0 ||
        n > 2 * x$n_edges) stop(
        "Invalid graph publication geometry.", call. = FALSE)
    c(8 * (as.double(x$n_vertices) + 1), n * width, n * 4)
}

massive_graph_publication_ready <- function(paths, x, signature, built,
        retain) {
    state <- massive_graph_publication_read(paths$sidecar)
    drafts <- paste0(paths$payload, ".part")
    ids <- massive_graph_publication_identity_cpp(drafts)
    if (!identical(state$signature, signature) ||
        !isTRUE(state$phase %in% c("rows_generated", "rows_reduced")) ||
        !is.null(state$publication) ||
        !massive_graph_sort_run_identity(state, x, paste0(paths$work, "/")) ||
        anyNA(ids) || anyDuplicated(ids) ||
        !identical(as.double(file.info(drafts)$size),
            massive_graph_payload_bytes(x, built))) stop(
        "Cannot stage graph publication from these row runs.",
        call. = FALSE)
    state$publication <- list(built = built, payload_ids = ids,
        committed = FALSE, retain = retain)
    massive_checkpoint_write(state, paths$sidecar)
    state
}

massive_graph_publication_link <- function(from, to) {
    if (!isTRUE(suppressWarnings(file.link(from, to)))) stop(
        "Cannot publish graph output without replacing a file: ", to,
        call. = FALSE)
}

massive_graph_publication_match <- function(paths, expected, missing = FALSE) {
    found <- massive_graph_publication_identity_cpp(paths)
    if (length(found) != length(expected) || anyNA(expected) ||
        any(if (missing) !is.na(found) & found != expected
            else is.na(found) | found != expected)) stop(
        "Graph publication contains an unowned or changed artifact.",
        call. = FALSE)
    found
}

massive_graph_publish_links <- function(from, to, expected, committed) {
    source <- massive_graph_publication_match(from, expected,
        missing = committed)
    target <- massive_graph_publication_match(to, expected, missing = TRUE)
    if (any(is.na(source) & is.na(target)) ||
        (committed && anyNA(target))) stop(
        "A recorded graph publication file is missing.", call. = FALSE)
    for (i in which(is.na(target))) {
        massive_graph_publication_link(from[[i]], to[[i]])
    }
    massive_graph_publication_match(to, expected)
    invisible(NULL)
}

massive_graph_publication_work <- function(state, paths, extra = character()) {
    work <- paths$work
    link <- Sys.readlink(work)
    present <- full_backed_artifact_exists(work)
    if ((present && !dir.exists(work)) || (!is.na(link) && nzchar(link)) ||
        (!present && !isTRUE(state$publication$committed))) stop(
        "Graph publication work directory is missing or unowned.",
        call. = FALSE)
    entries <- if (present) list.files(work, all.files = TRUE,
        no.. = TRUE, full.names = TRUE) else character()
    runs <- state$runs
    if (length(setdiff(entries, c(runs$paths, extra)))) stop(
        "Graph publication work contains an unowned file.", call. = FALSE)
    keep <- runs$paths %in% entries
    if (any(keep)) {
        actual <- massive_checkpoint_file_identity(runs$paths[keep])
        if (!identical(actual, lapply(runs, `[`, keep)) ||
            any(nzchar(Sys.readlink(runs$paths[keep]), keepNA = FALSE))) stop(
            "Graph publication row runs changed.", call. = FALSE)
    }
    if (!isTRUE(state$publication$committed) && any(!keep)) stop(
        "Graph publication row runs are incomplete.", call. = FALSE)
    entries
}

massive_graph_publication_finish <- function(paths, state) {
    pub <- state$publication
    staging <- file.path(paths$work, "publish-manifest.rds")
    finals <- c(paths$payload, paths$manifest)
    drafts <- c(paste0(paths$payload, ".part"), staging)
    entries <- massive_graph_publication_work(state, paths,
        c(staging, paste0(staging, ".tmp")))
    if (is.null(pub$manifest_id)) {
        if (full_backed_artifact_exists(paths$manifest)) stop(
            "Graph publication contains an unowned manifest.", call. = FALSE)
        existing <- massive_graph_publication_identity_cpp(
            c(staging, paste0(staging, ".tmp")))
        if (is.na(existing[[1L]])) {
            massive_checkpoint_write(pub$manifest, staging)
        } else if (!identical(readRDS(staging), pub$manifest)) stop(
            "Graph publication staged manifest changed.", call. = FALSE)
        pub$manifest_id <- massive_graph_publication_identity_cpp(staging)
        state$publication <- pub
        massive_checkpoint_write(state, paths$sidecar)
    }
    expected <- c(pub$payload_ids, pub$manifest_id)
    massive_graph_publish_links(drafts, finals, expected, pub$committed)
    if (!isTRUE(pub$committed)) {
        state$publication$committed <- TRUE
        massive_checkpoint_write(state, paths$sidecar)
    }
    graph <- pub$graph
    owned <- intersect(entries, state$runs$paths)
    remain <- drafts[!is.na(massive_graph_publication_match(
        drafts, expected, missing = TRUE))]
    remove <- c(remain, owned, intersect(entries, paste0(staging, ".tmp")))
    if (length(remove) && !all(file.remove(remove))) stop(
        "Cannot retire graph publication staging files.", call. = FALSE)
    if (dir.exists(paths$work) && !massive_graph_remove_empty_cpp(paths$work))
        stop("Cannot retire graph publication work directory.", call. = FALSE)
    massive_graph_publication_match(finals, expected)
    graph$file_identity <- massive_checkpoint_file_identity(paths$payload)
    graph$validated_input_identity <-
        massive_checkpoint_input_files_identity(paths$payload)
    if (!pub$retain && !file.remove(paths$sidecar)) stop(
        "Cannot retire graph publication checkpoint.", call. = FALSE)
    graph
}

massive_graph_publication_resume <- function(paths, state) {
    pub <- state$publication
    if (!is.null(pub$manifest))
        return(list(graph = massive_graph_publication_finish(paths, state)))
    massive_graph_publication_work(state, paths)
    if (full_backed_artifact_exists(paths$manifest)) stop(
        "Graph publication contains an unowned manifest.", call. = FALSE)
    massive_graph_publish_links(paste0(paths$payload, ".part"),
        paths$payload, pub$payload_ids, committed = FALSE)
    list(built = pub$built, sidecar = paths$sidecar, paths = paths)
}

massive_graph_publish_manifest <- function(sorted, graph, manifest) {
    if (is.null(sorted$sidecar)) {
        massive_checkpoint_write(manifest, graph$manifest_path)
        return(graph)
    }
    paths <- sorted$paths
    state <- massive_graph_publication_read(paths$sidecar)
    if (!identical(graph$manifest_path, paths$manifest) ||
        !is.null(state$publication$graph)) stop(
        "Graph publication manifest destination is invalid.",
        call. = FALSE)
    massive_graph_publication_match(paths$payload,
        state$publication$payload_ids)
    state$publication$graph <- graph
    state$publication$manifest <- manifest
    massive_checkpoint_write(state, paths$sidecar)
    massive_graph_publication_finish(paths, state)
}

massive_graph_sort_files <- function(paths, outputs, resume) {
    parts <- paste0(outputs, ".part")
    pending <- c(parts, paths$work, paths$sidecar)
    if ((!resume && any(full_backed_artifact_exists(c(outputs, pending)))) ||
        (resume && (!file.exists(paths$sidecar) ||
            (file.exists(paths$work) && !dir.exists(paths$work))))) stop(
        "Graph output or work files already exist.", call. = FALSE)
    if (resume) {
        massive_graph_publication_identity_cpp(paths$sidecar)
        state <- massive_graph_publication_read(paths$sidecar)
        other <- setdiff(outputs, c(paths$payload, paths$manifest))
        if (any(full_backed_artifact_exists(c(other, paste0(other, ".part")))))
            stop("Graph publication contains an unowned output.",
                call. = FALSE)
        if (!is.null(state$publication)) return(Inf)
    }
    files <- c(list.files(paths$work, full.names = TRUE),
        parts[file.exists(parts)])
    sum(file.info(files)$size)
}

massive_graph_sort_resume_identity <- function(state, plan, x, work) {
    pub <- state$publication
    if (is.null(pub)) {
        if (any(full_backed_artifact_exists(plan$outputs)))
            stop("Graph publication contains an unowned final output.",
                call. = FALSE)
        return(massive_graph_sort_run_identity(state, x, work))
    }
    if (!is.list(pub) || !identical(pub$retain, isTRUE(plan$retain)) ||
        !isTRUE(state$phase %in% c("rows_generated", "rows_reduced")) ||
        length(pub$payload_ids) != 3L || anyNA(pub$payload_ids) ||
        anyDuplicated(pub$payload_ids) || length(pub$committed) != 1L ||
        !is.logical(pub$committed) || is.na(pub$committed)) return(FALSE)
    if (!isTRUE(pub$committed))
        return(massive_graph_sort_run_identity(state, x, work))
    !is.null(pub$manifest_id) && identical(
        pub$graph$manifest_path, plan$publication$manifest)
}

massive_graph_publication_retire <- function(sidecar, graph) {
    if (!full_backed_artifact_exists(sidecar)) return(invisible(NULL))
    massive_graph_publication_identity_cpp(sidecar)
    state <- massive_graph_publication_read(sidecar)
    pub <- state$publication
    paths <- c(graph$offsets_path, graph$indices_path, graph$weights_path,
        graph$manifest_path)
    if (!isTRUE(pub$committed) || !isTRUE(pub$retain) ||
        !identical(pub$graph$manifest_path, graph$manifest_path)) stop(
        "Cannot retire an unowned one-call graph publication checkpoint.",
        call. = FALSE)
    massive_graph_publication_match(paths,
        c(pub$payload_ids, pub$manifest_id))
    if (!file.remove(sidecar)) stop(
        "Cannot retire the one-call graph publication checkpoint.",
        call. = FALSE)
    invisible(NULL)
}

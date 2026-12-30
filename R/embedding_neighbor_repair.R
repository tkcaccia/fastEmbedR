#' Prepare a duplicate-aware neighbor graph for embedding
#'
#' For rows with only exact duplicates among their existing neighbors, replace
#' the last few slots with the nearest distinct feature vectors found by faissR.
#' The search excludes rows with verified duplicate-only neighborhoods so the
#' new edges can connect to rows outside those groups. The graph keeps its
#' original width. Use the Euclidean input features and row order used for `nn`.
#'
#' Use two replacement slots for compact t-SNE and one for UMAP. Resident
#' results can go directly to [tsne()] or [umap()]. For a saved KNN graph,
#' resident CPU t-SNE and two-dimensional CUDA and Metal t-SNE can read
#' sparse corrections directly at `k = perplexity = 30`. For other
#' t-SNE routes, build fresh
#' [massive_tsne_affinities()]. Build a fresh [massive_umap_fuzzy_graph()]
#' with `graph_mode = "fuzzy"` or `"binary"` for file-backed UMAP. Use a new
#' optimizer output and assess the effect on embedding quality.
#'
#' @param data An original double or float32 matrix, or a file-backed
#'   [massive_matrix()] with matching rows. File-backed features can be
#'   paired with either a resident host graph or a saved graph.
#' @param nn A resident list of one-based integer `indices` and double or
#'   float32 Euclidean `distances`, or a graph from [massive_knn_graph()] or
#'   [precompute_knn()]. Each row must exclude itself. Supply the original
#'   graph for each repair setting.
#' @param slots Number of neighbor slots to replace, between one and three.
#' @param output Optional new directory for a standalone copy of a saved
#'   graph. By default, the descriptor holds only the changed neighbor slots
#'   alongside references to the original files. If a copy is requested,
#'   read its completed descriptor from `neighbors.rds`.
#' @param memory_limit Limit on working RAM, in bytes or as a string such as
#'   `"8GB"`. `"available"` uses currently available RAM.
#' @param n.cores CPU worker count for the faissR exact repair search. By
#'   default, uses `options(n.cores = ...)` or the package default.
#' @return A compatible resident or file-backed graph with `neighbor_repair`
#'   metadata. The saved graph route supports uint32 IDs through 2^31 - 1.
#' @md
#' @export
repair_embedding_neighbors <- function(data, nn, slots = 1L, output = NULL,
        memory_limit = "available", n.cores = NULL) {
    repair_embedding_neighbors_impl(data, nn, slots, output, memory_limit,
        n.cores)
}

repair_embedding_neighbors_impl <- function(data, nn, slots, output,
        memory_limit, n.cores, pending = NULL) {
    slots <- integer_scalar(slots)
    if (is.na(slots) || slots < 1L || slots > 3L) stop(
        "`slots` must be an integer from 1 to 3.", call. = FALSE)
    file <- inherits(nn, "fastEmbedR_massive_graph")
    if (!file && !is.null(output)) stop(
        "`output` is only for a file-backed graph.", call. = FALSE)
    input <- if (file) embedding_neighbor_repair_file_input(data, nn) else
        embedding_neighbor_repair_matrix_input(data, nn)
    if (slots >= input$k) stop("`slots` must be smaller than k.", call. = FALSE)
    prior <- nn[["neighbor_repair"]] %||%
        attr(nn, "neighbor_repair", exact = TRUE)
    validate_embedding_neighbor_repair_metadata(prior, input$n)
    if (!is.null(prior) && prior$changed_rows > 0L) stop(
        "Graph repair requires the original KNN graph.", call. = FALSE)
    limit <- floor(massive_memory_bytes(memory_limit))
    repair <- get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)
    if (!is.function(repair)) stop(
        "The installed faissR lacks duplicate-aware graph repair.",
        call. = FALSE)
    workers <- normalize_nn_threads(resolve_n_cores(n.cores))
    plan <- NULL
    if (isTRUE(pending$share_pca)) {
        plan <- pending$prepare(data, input$ids, input$distance, slots,
            memory_limit = limit, k = input$k, workers = workers)
        if (!is.null(plan$handle)) {
            pending$handle <- plan$handle
            pending$limit <- limit
            pending$graph <- nn
            return(nn)
        }
    }
    if (isTRUE(pending$materialize)) pending <- NULL
    args <- list(data, input$ids, input$distance, slots,
        memory_limit = limit, k = input$k, workers = workers)
    if (length(pending$devices) && !"devices" %in% names(formals(repair)))
        stop("Multi-GPU UMAP needs a faissR build with CUDA graph repair.",
            call. = FALSE)
    args$devices <- pending$devices
    patch <- plan$patch %||% do.call(repair, args)
    apply_neighbor_repairs(data, nn, input, patch, slots, limit, pending,
        file, output, workers = workers)
}

apply_neighbor_repairs <- function(data, nn, input, patch, slots, limit,
        pending, file = FALSE, output = NULL, borrowed = FALSE,
        workers = NULL) {
    nn$neighbor_repair <- checked_repair(patch, input, slots, workers,
        pending$devices, file || is_float32_matrix(nn$distances), borrowed)
    if (!is.null(input$source_identity))
        embedding_neighbor_repair_file_identity(data, nn, input)
    if (!length(patch$rows)) return(nn)
    cols <- seq.int(input$k - slots + 1L, input$k)
    if (file && is.null(output)) {
        nn$neighbor_repair$source_graph <- input$graph_identity
        nn$neighbor_corrections <- list(rows = as.integer(patch$rows),
            ids = matrix(as.integer(patch$idx), ncol = slots),
            distances = patch$dist)
        return(nn)
    }
    if (file) return(embedding_neighbor_repair_copy(
        data, nn, input, patch, cols, embedding_neighbor_repair_output(output)))
    embedding_neighbor_repair_matrix(nn, patch, cols, limit, pending)
}

checked_repair <- function(patch, input, slots, workers = NULL,
        devices = NULL, float, borrowed = FALSE) {
    embedding_neighbor_repair_validate(patch, input$n, slots, float)
    info <- list(slots = slots, changed_rows = length(patch$rows),
        groups = patch[["groups"]],
        scanned_zero_rows = patch[["scanned_zero_rows"]],
        search_passes = patch[["search_passes"]],
        search_backend = patch[["search_backend"]])
    if (!is.null(devices)) {
        if (borrowed) stop("Conflicting CUDA repair owners.", call. = FALSE)
        info$cuda <- patch[["cuda"]]
        validate_umap_repair_search(info, input$n, devices, workers)
        return(info)
    }
    if (borrowed) {
        stats <- patch[["cuda"]]
        count <- embedding_neighbor_repair_count
        if (slots != 2L || !float || !is.list(stats) ||
            anyDuplicated(names(stats)) ||
            !identical(info$search_backend, "cuda_screen_cpu_exact") ||
            !count(stats$rows, input$n, input$n) ||
            !count(stats$groups, 1, input$n) ||
            !identical(stats$groups, info$groups) ||
            !count(stats$device, 0, .Machine$integer.max) ||
            !count(stats$feature_upload_bytes, 0, 0)) stop(
            "Invalid CUDA PCA repair metadata.", call. = FALSE)
    } else if (!is.null(patch[["cuda"]]) ||
        !identical(info$search_backend, "cpu_exact")) stop(
        "Invalid CPU repair metadata.", call. = FALSE)
    validate_embedding_neighbor_repair_metadata(info, input$n)
    info
}

validate_umap_repair_search <- function(info, n, devices, workers) {
    count <- embedding_neighbor_repair_count
    changed <- info$changed_rows
    cuda <- info$cuda
    if (info$slots != 1L || !count(info$groups, changed > 0, changed) ||
        !count(info$scanned_zero_rows, changed, n) ||
        !count(info$search_passes, changed > 0, info$groups)) stop(
        "Invalid CUDA repair counts.", call. = FALSE)
    if (!changed) {
        if (!identical(info$search_backend, "none") || !is.null(cuda))
            stop("Unexpected CUDA repair without groups.", call. = FALSE)
        return(invisible(NULL))
    }
    cards <- length(devices)
    fields <- c("devices", "workers", "batches", "rows", "tiles",
        "survivors", "h2d_bytes", "d2h_bytes", "device_limit")
    valid <- function(x, minimum) {
        is.numeric(x) && is.null(dim(x)) && length(x) == cards &&
            all(is.finite(x) & x >= minimum & x == floor(x))
    }
    expected <- diff(floor(as.double(n) * (0:cards) / cards))
    if (!identical(info$search_backend, "cuda_screen_cpu_exact") ||
        !is.list(cuda) || anyDuplicated(names(cuda)) ||
        !setequal(names(cuda), fields) ||
        !identical(cuda$devices, devices) ||
        !count(cuda$workers, 1, min(cards, workers)) ||
        !identical(cuda$batches, info$search_passes) ||
        !identical(cuda$rows, expected) || !count(cuda$device_limit, 0, 0) ||
        !valid(cuda$tiles, info$search_passes) ||
        !valid(cuda$survivors, 0) || sum(cuda$survivors) < info$groups ||
        !valid(cuda$h2d_bytes, 1) || !valid(cuda$d2h_bytes, 1))
        stop("Invalid CUDA repair provenance.", call. = FALSE)
    invisible(NULL)
}

repair_embedding_neighbors_if_available <- function(data, nn, slots,
        memory_limit = "available", n.cores = NULL, pending = NULL) {
    if (!is.null(nn[["neighbor_repair"]])) return(nn)
    provider <- get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)
    if (!is.function(provider)) {
        if (length(pending$devices)) stop(
            "Multi-GPU UMAP needs a faissR build with CUDA graph repair.",
            call. = FALSE)
        return(nn)
    }
    if (inherits(nn, "fastEmbedR_massive_graph")) {
        eligible <- identical(nn$storage, "fixed_knn") &&
            identical(nn$index_dtype, "uint32") &&
            identical(nn$metric, "euclidean") &&
            identical(nn$edge_value, "distance") && isTRUE(nn$validated) &&
            inherits(data, "fastEmbedR_massive_matrix") &&
            data$format %in% c("f32", "fbin", "view") && nn$k > slots
    } else {
        if (!is_knn_input(nn) || fastembedr_is_gpu_knn(nn)) return(nn)
        metric <- nn$metric %||% attr(nn, "metric", exact = TRUE)
        eligible <- (is.null(metric) || identical(metric, "euclidean")) &&
            !identical(nn$exclude_self %||% attr(nn, "exclude_self"), FALSE) &&
            is.integer(nn$indices) && is.matrix(nn$indices) &&
            ncol(nn$indices) > slots &&
            (is_float32_matrix(data) || is.double(data)) &&
            (is_float32_matrix(nn$distances) || is.double(nn$distances))
    }
    if (!eligible) {
        if (!is.null(pending$devices)) stop(
            "Ineligible graph for CUDA repair.", call. = FALSE)
        return(nn)
    }
    tryCatch(repair_embedding_neighbors_impl(data, nn, slots, NULL,
        memory_limit, n.cores, pending),
        faissr_duplicate_repair_insufficient_anchors = function(e)
            insufficient_anchors(nn, slots, e$search))
}

insufficient_anchors <- function(nn, slots, search) {
    nn$neighbor_repair <- list(slots = slots, changed_rows = 0L,
        groups = search$groups %||% 0L,
        scanned_zero_rows = search$scanned_zero_rows %||% 0L,
        search_passes = search$search_passes %||% 0L,
        search_backend = search$search_backend %||% "cpu_exact",
        skip_reason = "insufficient_distinct_anchors")
    nn
}

embedding_graph_corrections <- function(graph) {
    corrections <- graph[["neighbor_corrections"]]
    if (is.null(corrections)) return(NULL)
    repair <- graph[["neighbor_repair"]]
    validate_embedding_neighbor_repair_metadata(repair, graph$n_vertices)
    if (is.null(repair) || !is.list(corrections) ||
        repair$changed_rows != length(corrections$rows) ||
        !is.integer(corrections$rows) || !is.integer(corrections$ids) ||
        !identical(ncol(corrections$ids), as.integer(repair$slots)))
        stop("Invalid embedding graph corrections.", call. = FALSE)
    source <- repair$source_graph
    paths <- graph$indices_path
    if (identical(graph$edge_value, "distance"))
        paths <- c(paths, graph$values_path)
    if (is.null(source) || !massive_checkpoint_same_paths(
        paths, source$paths[seq_along(paths)])) stop(
        "Embedding graph corrections do not match the KNN files.",
        call. = FALSE)
    identity <- massive_checkpoint_input_files_identity(source$paths)
    if (!identical(identity, source)) stop(
        "The source KNN graph changed after duplicate correction.",
        call. = FALSE)
    corrections
}

embedding_neighbor_repair_matrix_input <- function(data, nn) {
    backed <- inherits(data, "fastEmbedR_massive_matrix")
    dims <- if (backed) c(data$nrow, data$ncol) else
        fastembedr_matrix_dimensions(data)
    supported <- if (backed) isTRUE(data$format %in% c("f32", "fbin", "view"))
        else is_float32_matrix(data) || is.double(data)
    if (length(dims) != 2L || !supported ||
        !is_knn_input(nn) || fastembedr_is_gpu_knn(nn) ||
        !is.integer(nn$indices) || !is.matrix(nn$indices) ||
        (!is_float32_matrix(nn$distances) && !is.double(nn$distances)) ||
        !identical(dim(nn$indices),
            fastembedr_matrix_dimensions(nn$distances)) ||
        nrow(nn$indices) != dims[[1L]] || ncol(nn$indices) >= dims[[1L]] ||
        identical(nn$exclude_self %||% attr(nn, "exclude_self"), FALSE)) stop(
        "Repair needs a matching feature matrix and non-self host KNN.",
        call. = FALSE)
    metric <- nn$metric %||% attr(nn, "metric")
    if (!is.null(metric) && !identical(metric, "euclidean")) stop(
        "Graph repair requires Euclidean distances.", call. = FALSE)
    list(ids = nn$indices, distance = nn$distances,
        n = dims[[1L]], k = ncol(nn$indices),
        source_identity = if (backed)
            massive_checkpoint_source_identity(data))
}

embedding_neighbor_repair_file_input <- function(data, nn) {
    n <- nn[["n_vertices"]]
    k <- nn[["k"]]
    if (!inherits(data, "fastEmbedR_massive_matrix") ||
        !isTRUE(data$format %in% c("f32", "fbin", "view")) ||
        !identical(nn$storage, "fixed_knn") || !isTRUE(nn$validated) ||
        !identical(nn$edge_value, "distance") ||
        !identical(nn$index_dtype, "uint32") ||
        !identical(nn$value_dtype, "float32") ||
        !identical(nn$metric, "euclidean") ||
        !embedding_neighbor_repair_count(n, 2, .Machine$integer.max) ||
        !isTRUE(n == data$nrow) ||
        !embedding_neighbor_repair_count(k, 1, min(65536, n - 1))) stop(
        "Repair needs a matching file-backed source and validated ",
        "Euclidean uint32 KNN graph.", call. = FALSE)
    paths <- c(nn$indices_path, nn$values_path)
    identity <- massive_checkpoint_source_identity(data)
    if (!is.null(nn$source_identity) &&
        !identical(nn$source_identity, identity)) stop(
        "The feature file is not the recorded source of this KNN graph.",
        call. = FALSE)
    files <- massive_checkpoint_validated_graph_identity(nn, paths)
    edges <- as.double(n) * k
    if (!embedding_neighbor_repair_count(nn$n_edges, edges, edges) ||
        !identical(files$bytes, rep(4 * edges, 2L))) stop(
        "The KNN files differ from their declared graph dimensions.",
        call. = FALSE)
    list(ids = paths[[1L]], distance = paths[[2L]],
        n = n, k = k,
        graph_identity = files,
        source_identity = identity)
}

embedding_neighbor_repair_file_identity <- function(data, nn, input) {
    graph <- if (!is.null(input$graph_identity))
        massive_checkpoint_validated_graph_identity(nn,
            c(input$ids, input$distance))
    if (!identical(graph, input$graph_identity) ||
        !identical(massive_checkpoint_source_identity(data),
            input$source_identity)) stop(
        "Source data or KNN graph changed during repair.", call. = FALSE)
}

embedding_neighbor_repair_output <- function(output) {
    if (!is.character(output) || length(output) != 1L || is.na(output) ||
        !nzchar(output) || file.exists(output)) stop(
        "File-backed repair requires a new `output` directory.",
        call. = FALSE)
    parent <- normalizePath(dirname(output), winslash = "/", mustWork = TRUE)
    file.path(parent, basename(output))
}

embedding_neighbor_repair_count <- function(value, lower, upper) {
    is.numeric(value) && is.null(dim(value)) && length(value) == 1L &&
        is.finite(value) && value >= lower && value <= upper &&
        value == floor(value)
}

valid_repair_backend <- function(value, changed) {
    key <- value[["search_backend"]]
    if (identical(key, "cpu_exact")) return(TRUE)
    if (!identical(key, "cuda_screen_cpu_exact") ||
        !is.null(value[["source_graph"]])) return(FALSE)
    if (!is.null(value[["skip_reason"]]))
        return(value$slots %in% 1:2 && value$search_passes > 0)
    # A shorter prefix can retain the first of two CUDA repairs.
    changed > 0 && value$slots %in% 1:2
}

# Repairs replace the last slots of a non-self graph. A shorter prefix
# can keep all, some or none of those slots.
selected_neighbor_repair <- function(nn, n, n_neighbors, has_self) {
    repair <- nn[["neighbor_repair"]] %||%
        attr(nn, "neighbor_repair", exact = TRUE)
    validate_embedding_neighbor_repair_metadata(repair, n)
    if (is.null(repair) || has_self) return(NULL)
    dropped <- ncol(nn$indices) - n_neighbors
    if (dropped == 0L) return(repair)
    if (repair$changed_rows == 0L || dropped >= repair$slots) return(NULL)
    repair$slots <- repair$slots - dropped
    repair
}

validate_embedding_neighbor_repair_metadata <- function(value, n) {
    if (is.null(value)) return(invisible(NULL))
    count <- embedding_neighbor_repair_count
    keys <- c("slots", "changed_rows", "groups", "scanned_zero_rows",
        "search_passes", "search_backend")
    if (!is.list(value) || anyDuplicated(names(value)) ||
        !setequal(setdiff(names(value), c("source_graph", "skip_reason")),
            keys) || (!is.null(value$skip_reason) &&
            !identical(value$skip_reason, "insufficient_distinct_anchors")))
        stop("Invalid neighbor repair metadata.", call. = FALSE)
    changed <- value[["changed_rows"]]
    skipped <- !is.null(value[["skip_reason"]])
    groups <- value[["groups"]]
    if (!count(value[["slots"]], 1, 3) || !count(changed, 0, n) ||
        (skipped && (changed != 0 || !is.null(value[["source_graph"]]))) ||
        !count(groups, changed > 0, if (skipped) n else changed) ||
        !count(value[["scanned_zero_rows"]], max(changed, groups), n) ||
        !count(value[["search_passes"]], groups > 0,
            if (skipped) groups else changed > 0) ||
        !valid_repair_backend(value, changed)) stop(
        "Invalid neighbor repair metadata.", call. = FALSE)
    source <- value[["source_graph"]]
    fields <- c("bytes", "modified", "status_changed")
    if (!is.null(source) && (!is.list(source) || anyDuplicated(names(source)) ||
        !setequal(names(source), c("paths", fields)) ||
        !is.character(source[["paths"]]) || length(source[["paths"]]) != 2L ||
        anyNA(source[["paths"]]) || any(!nzchar(source[["paths"]])) ||
        anyDuplicated(source[["paths"]]) ||
        !all(vapply(fields, function(key) {
            entry <- source[[key]]
            is.numeric(entry) && length(entry) == 2L && all(is.finite(entry))
        }, logical(1))) || any(source[["bytes"]] <= 0) ||
        any(source[["bytes"]] %% 4 != 0))) stop(
        "Invalid neighbor repair source identity.", call. = FALSE)
    invisible(NULL)
}

embedding_neighbor_repair_validate <- function(patch, n, slots, float) {
    if (!is.list(patch) || anyDuplicated(names(patch)) ||
        !is.numeric(patch[["rows"]]) || !is.null(dim(patch[["rows"]]))) stop(
        "faissR returned an invalid graph repair.", call. = FALSE)
    rows <- patch[["rows"]]
    ids <- patch[["idx"]]
    distances <- patch[["dist"]]
    dims <- c(length(rows), slots)
    if (anyNA(rows) || any(rows < 1 | rows > n | rows != floor(rows)) ||
        is.unsorted(rows, strictly = TRUE) ||
        !identical(dim(ids), dims) || !is.numeric(ids) ||
        !identical(dim(distances), dims) || !is.numeric(distances) ||
        anyNA(ids) || any(ids < 1 | ids > n | ids != floor(ids)) ||
        any(ids == rows) ||
        any(!is.finite(distances) | distances <= 0)) stop(
        "faissR returned an invalid graph repair.", call. = FALSE)
    if (float && any(distances <= 2^-150 | distances >= 2^128 - 2^103))
        stop("Repair distances must round to positive finite float32 values.",
            call. = FALSE)
    for (column in seq_len(slots)[-1L]) {
        if (any(distances[, column] < distances[, column - 1L]) ||
            any(ids[, column] == ids[, seq_len(column - 1L)]))
            stop("faissR returned an invalid graph repair.", call. = FALSE)
    }
}

embedding_neighbor_repair_matrix <- function(nn, patch, cols, limit,
        pending = NULL) {
    if (!is.null(pending)) {
        pending$patch <- patch
    } else {
        nn <- materialize_repaired_columns(nn, patch, cols, limit)
    }
    mark_repaired_neighbors(nn)
}

materialize_repaired_columns <- function(nn, patch, cols, limit) {
    float <- is_float32_matrix(nn$distances)
    bytes <- prod(as.double(dim(nn$indices))) * if (float) 8 else 12
    if (bytes + as.double(utils::object.size(patch)) > limit) stop(
        "The repaired host graph would exceed the `memory_limit`.",
        call. = FALSE)
    nn$indices[patch$rows, cols] <- as.integer(patch$idx)
    if (float) {
        distances <- methods::slot(nn$distances, "Data")
        distances[patch$rows, cols] <- methods::slot(float::fl(patch$dist),
            "Data")
        methods::slot(nn$distances, "Data") <- distances
    } else nn$distances[patch$rows, cols] <- patch$dist
    nn
}

mark_repaired_neighbors <- function(nn) {
    names <- c("measured_recall", "expected_recall_at_k", "pilot_recall",
        "pilot_min_row_recall",
        "pilot_guard_recall", "pilot_distance_tie_recall", "audit_row_recall",
        "pilot_min_distance_tie_recall", "pilot_max_relative_distance_error")
    nn[names] <- NULL
    nn$target_met <- NA
    nn$recall_audited <- FALSE
    nn$recall_status <- "modified_for_embedding"
    nn$exact <- FALSE
    nn$exact_recall_by_construction <- FALSE
    reset <- c(names, "target_met", "exact", "recall_audited", "recall_status",
        "exact_recall_by_construction", "neighbor_repair")
    for (name in reset) attr(nn, name) <- NULL
    nn
}

embedding_neighbor_repair_copy <- function(data, nn, input, patch, cols,
        output) {
    prefix <- file.path(output, "neighbors")
    embedding_neighbor_repair_disk(output, input)
    if (!dir.create(output, mode = "0700", showWarnings = FALSE)) stop(
        "Could not create the new repair output directory.", call. = FALSE)
    paths <- paste0(prefix, c(".indices.u32", ".distances.f32"))
    parts <- paste0(paths, ".part")
    manifest <- paste0(prefix, ".rds")
    manifest_part <- paste0(manifest, ".part")
    complete <- FALSE
    on.exit(if (!complete) {
        unlink(c(parts, paths, manifest, manifest_part), expand = FALSE)
        if (!length(list.files(output, all.files = TRUE, no.. = TRUE)))
            unlink(output, recursive = TRUE, expand = FALSE)
    })
    copied <- file.copy(c(input$ids, input$distance), parts, copy.mode = FALSE)
    if (!all(copied) ||
        !identical(file.size(parts), input$graph_identity$bytes))
        stop("Could not copy the KNN graph for repair.", call. = FALSE)
    offset <- ((patch$rows - 1) * input$k + cols[[1L]] - 1L) * 4
    embedding_neighbor_repair_write(parts[[1L]], offset,
        matrix(as.integer(patch$idx), ncol = length(cols)))
    embedding_neighbor_repair_write(parts[[2L]], offset, patch$dist)
    if (!all(file.rename(parts, paths))) stop(
        "Could not publish the repaired KNN graph files.", call. = FALSE)
    graph <- massive_knn_graph(prefix, input$n, input$k, nn$access)
    embedding_neighbor_repair_file_identity(data, nn, input)
    graph$source_identity <- input$source_identity
    graph$neighbor_repair <- nn$neighbor_repair
    graph$neighbor_repair$source_graph <- input$graph_identity
    saveRDS(graph, manifest_part, version = 3L)
    if (!file.rename(manifest_part, manifest)) stop(
        "Could not publish the repaired KNN graph manifest.", call. = FALSE)
    complete <- TRUE
    graph
}

embedding_neighbor_repair_disk <- function(output, input) {
    if (sum(input$graph_identity$bytes) >
        0.9 * massive_disk_available_cpp(output)) stop(
        "The repaired graph would exceed the free-disk budget.",
        call. = FALSE)
}

embedding_neighbor_repair_write <- function(path, offset, values) {
    stream <- file(path, "r+b")
    on.exit(close(stream))
    for (row in seq_along(offset)) {
        seek(stream, where = offset[[row]], rw = "write")
        writeBin(values[row, ], stream, size = 4L, endian = "little")
    }
    flush(stream)
    for (row in seq_along(offset)) {
        seek(stream, where = offset[[row]], rw = "read")
        expected <- writeBin(values[row, ], raw(), size = 4L, endian = "little")
        actual <- readBin(stream, raw(), n = length(expected))
        if (!identical(actual, expected)) stop(
            "Could not verify repaired KNN bytes.", call. = FALSE)
    }
    invisible(NULL)
}

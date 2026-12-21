massive_external_graph_paths <- function(prefix, n_vertices, kind,
        csr = FALSE) {
    if (!is.character(prefix) || length(prefix) != 1L ||
        is.na(prefix) || !nzchar(prefix)) {
        stop("`prefix` must be one graph file prefix.", call. = FALSE)
    }
    prefix <- file.path(normalizePath(dirname(prefix), mustWork = TRUE),
        basename(prefix))
    u32 <- paste0(prefix, ".indices.u32")
    u64 <- paste0(prefix, ".indices.u64")
    indices <- if (n_vertices > 2^32 - 1 ||
        (!file.exists(u32) && file.exists(u64))) u64 else u32
    values <- paste0(prefix, if (kind == "weight")
        ".weights.f32" else ".distances.f32")
    paths <- c(indices, values)
    if (csr) c(paste0(prefix, ".offsets.u64"), paths) else paths
}

massive_validate_graph_vertices <- function(n_vertices) {
    if (!is.numeric(n_vertices) || length(n_vertices) != 1L ||
        !is.finite(n_vertices) || n_vertices < 2 ||
        n_vertices != floor(n_vertices) ||
        n_vertices > 2^53 - 1) {
        stop("`n_vertices` must be an exact count from 2 to 2^53 - 1.",
            call. = FALSE)
    }
}

massive_graph_import <- function(prefix, n_vertices, k, access, kind,
        indices_path = NULL) {
    massive_validate_graph_vertices(n_vertices)
    if (!is.numeric(k) || length(k) != 1L || !is.finite(k) ||
        k < 1 || k != floor(k) || k > 65536 || k >= n_vertices) {
        stop("`k` must be a valid non-self neighbor count.",
            call. = FALSE)
    }
    storage <- massive_graph_storage_cpp(n_vertices, as.integer(k))
    paths <- massive_external_graph_paths(prefix, n_vertices, kind)
    if (!is.null(indices_path)) paths[[1L]] <- indices_path
    u64 <- endsWith(paths[[1L]], ".indices.u64")
    wide <- u64 || n_vertices > .Machine$integer.max
    identity <- massive_checkpoint_input_files_identity(paths)
    checked <- massive_validate_graph_cpp(paths[[1L]], paths[[2L]],
        n_vertices, as.integer(k), "stream", kind)
    if (!identical(identity, massive_checkpoint_input_files_identity(paths))) {
        stop("Massive graph files changed during validation.",
            call. = FALSE)
    }
    graph <- list(indices_path = paths[[1L]],
        values_path = paths[[2L]],
        n_vertices = checked$n_vertices, n_edges = checked$n_edges,
        k = as.integer(k),
        storage = if (wide) "wide_fixed_knn" else "fixed_knn",
        metric = if (kind == "distance") {
            "euclidean"
        } else "external",
        file_bytes_each = if (!u64) storage$file_bytes,
        indices_file_bytes = storage$file_bytes * if (u64) 2 else 1,
        values_file_bytes = storage$file_bytes,
        last_row_offset_bytes = storage$last_row_offset_bytes *
            if (u64) 2 else 1,
        index_dtype = if (u64) "uint64" else "uint32", value_dtype = "float32",
        directed = TRUE, symmetrized = FALSE,
        edge_value = kind, backend = "external",
        access = access, validation_access = "stream",
        validated = checked$validated,
        file_identity = identity[c("paths", "bytes", "modified")],
        validated_input_identity = identity,
        experimental = TRUE)
    graph[[paste0(kind, "s_path")]] <- paths[[2L]]
    graph[[paste0(kind, "_dtype")]] <- "float32"
    class(graph) <- "fastEmbedR_massive_graph"
    graph
}

#' Import an experimental file-backed full KNN graph
#'
#' The input is a pair of existing row-major files named
#' `prefix.indices.u32` (or `prefix.indices.u64`) and
#' `prefix.distances.f32`. Each vertex must have exactly `k` distinct,
#' one-based unsigned integer neighbor IDs and finite non-negative float32
#' distances. Self-neighbors are invalid. Import scans and validates
#' every edge with bounded sequential reads. `access = "mmap"` applies to
#' later bounded edge reads, not the full validation scan. Import does not
#' compute neighbors, symmetrize edges, construct UMAP weights, or cluster.
#' Graphs with uint64 IDs or more than 2^31 - 1 vertices support inspection.
#' Resident CPU [tsne()] with `k = perplexity = 30` also accepts wide IDs.
#' Other graph transformations use their backend-specific indexing limits.
#'
#' @param prefix Prefix of the existing KNN file pair.
#' @param n_vertices Exact vertex count. The edge count must fit below 2^53.
#' @param k Number of non-self neighbors per vertex; at most 65,536.
#' @param access Sequential file reads or memory-mapped access.
#' @return A lightweight `fastEmbedR_massive_graph` descriptor. The source
#'   files are reused without copying them.
#' @export
#' @keywords internal
massive_knn_graph <- function(prefix, n_vertices, k,
                                access = c("stream", "mmap")) {
    massive_graph_import(prefix, n_vertices, k, match.arg(access),
        "distance")
}

#' Calculate experimental directed UMAP memberships from disk-backed KNN
#'
#' Scans validated full-graph distances twice in bounded native buffers.
#' The resulting `.weights.f32` file shares the existing index file. These
#' are directed memberships, not the symmetrized fuzzy UMAP graph, and are
#' not yet accepted by full-data UMAP optimization.
#'
#' @param x A distance-valued result of [massive_knn_graph()] or
#'   [massive_full_knn_graph()].
#' @param checkpoint Save completed mean-scan and weight blocks for resume.
#' @param resume Resume an interrupted checkpointed run.
#' @param checkpoint_every Save progress after this many native blocks.
#' @param backend This graph transformation currently runs on CPU only.
#' @param n.cores CPU workers for independent per-row weights.
#' @return A file-backed directed weighted-graph descriptor.
#' @export
#' @keywords internal
massive_umap_memberships <- function(x, checkpoint = FALSE,
        resume = FALSE, checkpoint_every = 100L,
        backend = "cpu", n.cores = 1L) {
    if (!identical(backend, "cpu")) {
        stop("EXPERIMENTAL directed UMAP weighting requires CPU; ",
            "no backend fallback was used.", call. = FALSE)
    }
    if (!inherits(x, "fastEmbedR_massive_graph") ||
        !x$storage %in% c("fixed_knn", "wide_fixed_knn") ||
        !identical(x$edge_value, "distance")) {
        stop("`x` must be a distance-valued fixed-KNN massive graph.",
            call. = FALSE)
    }
    workers <- integer_scalar(n.cores)
    if (is.na(workers) || workers < 1L || workers > 256L) stop(
        "`n.cores` must be an integer from 1 to 256.", call. = FALSE)
    paths <- c(x$indices_path, x$values_path)
    massive_checkpoint_validated_graph_identity(x, paths)
    validate_embedding_neighbor_repair_metadata(x$neighbor_repair, x$n_vertices)
    prefix <- sub("\\.indices\\.u(32|64)$", "", x$indices_path)
    if (identical(prefix, x$indices_path)) stop(
        "Massive KNN indices path has an invalid suffix.",
        call. = FALSE)
    output <- paste0(prefix, ".weights.f32")
    prepared <- massive_umap_membership_prepare(x, output,
        checkpoint, resume, checkpoint_every)
    message("EXPERIMENTAL directed UMAP memberships: ",
        format(x$n_edges, scientific = FALSE),
        " edges; ", if (resume) "resuming checkpoint" else
            "two bounded graph scans")
    massive_umap_memberships_cpp(x$indices_path, x$values_path,
        x$n_vertices, x$k, output, prepared$mean, prepared$rows,
        prepared$progress, prepared$resume_part, checkpoint_every,
        workers, corrections = embedding_graph_corrections(x))
    massive_checkpoint_validated_graph_identity(x, paths)
    graph <- massive_graph_import(prefix, x$n_vertices, x$k,
        x$access, "weight", indices_path = x$indices_path)
    graph$backend <- "cpu"
    graph$n.cores <- workers
    graph$weight_method <- "umap_directed_membership"
    graph$source_identity <- x$file_identity
    graph$neighbor_repair <- x$neighbor_repair
    graph$neighbor_corrections <- x$neighbor_corrections
    if (!is.null(prepared$sidecar)) unlink(prepared$sidecar)
    graph
}

massive_umap_membership_prepare <- function(x, output, checkpoint,
        resume, checkpoint_every) {
    massive_checkpoint_validate_controls(checkpoint, resume)
    if (!is.numeric(checkpoint_every) ||
        length(checkpoint_every) != 1L ||
        !is.finite(checkpoint_every) || checkpoint_every < 1L ||
        checkpoint_every != floor(checkpoint_every) ||
        checkpoint_every > .Machine$integer.max) {
        stop("`checkpoint_every` must be a positive integer.",
            call. = FALSE)
    }
    part <- paste0(output, ".part")
    massive_float_output(output, x$n_edges * 4,
        resume = resume && file.exists(part))
    sidecar <- if (checkpoint) paste0(output, ".checkpoint.rds")
    if (!checkpoint) return(list(
        mean = massive_umap_global_mean_cpp(x$indices_path,
            x$values_path, x$n_vertices, x$k,
            corrections = embedding_graph_corrections(x)),
        rows = 0, progress = NULL, resume_part = FALSE,
        sidecar = NULL))
    signature <- massive_checkpoint_signature(list(version = 2L,
        source = massive_graph_preparation_identity(x), output = output,
        n_vertices = x$n_vertices, k = x$k,
        checkpoint_every = checkpoint_every))
    state <- massive_umap_membership_checkpoint(x, sidecar, part,
        signature, resume, checkpoint_every)
    progress <- function(rows) {
        state$completed_rows <- rows
        massive_checkpoint_write(state, sidecar)
    }
    list(mean = state$mean, rows = state$completed_rows,
        progress = progress, resume_part = file.exists(part),
        sidecar = sidecar)
}

massive_umap_membership_checkpoint <- function(x, sidecar, part,
        signature, resume, checkpoint_every) {
    if (resume) {
        state <- tryCatch(readRDS(sidecar), error = function(e) NULL)
        massive_umap_membership_check_state(state, signature, x, part)
    } else {
        if (file.exists(sidecar)) stop("UMAP checkpoint exists; use ",
            "`resume = TRUE`.", call. = FALSE)
        state <- list(signature = signature, stage = "mean",
            completed_rows = 0, mean_rows = 0, mean_sum = "0")
        state$mean_hash <- massive_checkpoint_signature(list(
            rows = state$mean_rows, sum = state$mean_sum))
        massive_checkpoint_write(state, sidecar)
    }
    if (identical(state$stage, "write")) return(state)
    progress <- function(rows, sum) {
        state$mean_rows <- rows
        state$mean_sum <- sum
        state$mean_hash <- massive_checkpoint_signature(list(
            rows = rows, sum = sum))
        massive_checkpoint_write(state, sidecar)
    }
    mean <- massive_umap_global_mean_resume_cpp(x$indices_path,
        x$values_path, x$n_vertices, x$k, state$mean_rows,
        state$mean_sum, progress, as.integer(checkpoint_every),
        corrections = embedding_graph_corrections(x))
    state <- list(signature = signature, stage = "write",
        completed_rows = 0, mean = mean)
    massive_checkpoint_write(state, sidecar)
    state
}

massive_umap_membership_check_state <- function(state, signature,
        x, part) {
    if (!is.list(state) || !identical(state$signature, signature) ||
        !is.character(state$stage) || length(state$stage) != 1L ||
        is.na(state$stage) || !state$stage %in% c("mean", "write")) {
        stop("UMAP membership checkpoint does not match inputs.",
            call. = FALSE)
    }
    if (identical(state$stage, "mean")) {
        block <- max(1L, 65536L %/% x$k)
        rows <- state$mean_rows
        if (!is.numeric(rows) || length(rows) != 1L ||
            !is.finite(rows) || rows != floor(rows) || rows < 0 ||
            rows > x$n_vertices ||
            (rows != x$n_vertices && rows %% block != 0) ||
            !is.character(state$mean_sum) ||
            length(state$mean_sum) != 1L ||
            !identical(state$completed_rows, 0) ||
            file.exists(part)) {
            stop("UMAP membership mean checkpoint does not match inputs.",
                call. = FALSE)
        }
        expected <- massive_checkpoint_signature(list(
            rows = rows, sum = state$mean_sum))
        if (!identical(state$mean_hash, expected)) stop(
            "UMAP membership mean checkpoint does not match inputs.",
            call. = FALSE)
        return(invisible(NULL))
    }
    if (!is.numeric(state$mean) || length(state$mean) != 1L ||
        !is.finite(state$mean) || state$mean < 0 ||
        !is.numeric(state$completed_rows) ||
        length(state$completed_rows) != 1L) {
        stop("UMAP membership checkpoint does not match inputs.",
            call. = FALSE)
    }
    rows <- state$completed_rows
    block <- max(1L, 65536L %/% x$k)
    bytes <- if (file.exists(part)) file.info(part)$size else 0
    if (!is.finite(rows) || rows != floor(rows) || rows < 0 ||
        rows > x$n_vertices ||
        (rows != x$n_vertices && rows %% block != 0) ||
        is.na(bytes) || bytes < rows * x$k * 4 ||
        bytes > x$n_edges * 4 ||
        (rows > 0 && !file.exists(part))) {
        stop("UMAP membership partial file disagrees with checkpoint.",
            call. = FALSE)
    }
}

#' Import an experimental file-backed weighted graph
#'
#' Imports the index files described in [massive_knn_graph()] and
#' `prefix.weights.f32` without copying them. Each row must have `k`
#' distinct non-self neighbors and float32 weights between 0 and 1.
#' The resulting descriptor represents directed edges from the input.
#'
#' @inheritParams massive_knn_graph
#' @return A lightweight `fastEmbedR_massive_graph` descriptor with
#'   `edge_value = "weight"`.
#' @keywords internal
massive_weighted_graph <- function(prefix, n_vertices, k,
                                    access = c("stream", "mmap")) {
    massive_graph_import(prefix, n_vertices, k, match.arg(access),
        "weight")
}

#' Symmetrize an experimental disk-backed UMAP graph
#'
#' Externally sorts directed membership pairs in bounded native buffers,
#' builds a symmetric CSR graph and a content-hashed manifest. Fuzzy mode
#' applies fuzzy union to directed memberships. Binary mode uses weight one
#' when either endpoint lists the other as a neighbor. In bucketed fuzzy
#' mode, KNN distances are converted to memberships in parallel. The bucketed
#' path merges outgoing and incoming neighbors in bounded row blocks and
#' uses temporary files. Only the global sort supports checkpoints.
#' Both sorts are CPU-only. New graphs use 32-bit endpoint IDs through
#' `2^32 - 1` rows and 64-bit endpoint IDs above that limit.
#' Use [massive_fuzzy_graph()] after a restart.
#'
#' @param x A KNN distance graph from [massive_knn_graph()] for either sort
#'   in binary mode and the bucketed sort in fuzzy mode. The global fuzzy sort
#'   uses directed memberships from [massive_umap_memberships()].
#' @param graph_mode `"fuzzy"` (default) to use membership weights or
#'   `"binary"` for the unweighted neighbor union.
#' @param output New prefix for `.offsets.u64`, `.indices.u32` (or
#'   `.indices.u64` above the unsigned 32-bit row limit), and
#'   `.weights.f32` output files.
#' @param memory_limit RAM budget for external sorting, at least 64 MB. When
#'   omitted, uses `options(memory_limit = ...)`, or detected available RAM.
#' @param backend Only `"cpu"` is currently supported.
#' @param n.cores CPU worker limit for bucketed membership calculation.
#'   Defaults to `options(n.cores = ...)`, then one worker.
#' @param checkpoint Save completed sorted-pair runs for resume.
#' @param resume Continue a matching interrupted graph sort.
#' @param .retain_publication Internal one-call checkpoint coordination.
#' @param checkpoint_every Save progress after this many input blocks.
#' @param sort_method Global restartable sort or lower-SSD bucketed sort.
#' @param consume_knn Explicitly delete package-built KNN files after
#'   bucket staging. The KNN graph cannot then be reused or resumed;
#'   rebuilding it is required if later graph construction fails.
#' @return An experimental symmetric `fastEmbedR_massive_graph` descriptor.
#' @export
#' @keywords internal
massive_umap_fuzzy_graph <- function(x, output,
        memory_limit = fastembedr_memory_option(),
        backend = "cpu", checkpoint = FALSE, resume = FALSE,
        checkpoint_every = 100L, sort_method = c("global", "bucketed"),
        consume_knn = FALSE, n.cores = NULL, .retain_publication = FALSE,
        graph_mode = c("fuzzy", "binary")) {
    sort_method <- match.arg(sort_method)
    graph_mode <- match.arg(graph_mode)
    if (!identical(backend, "cpu")) stop(
        "EXPERIMENTAL fuzzy graph sorting requires CPU; ",
        "no backend fallback was used.", call. = FALSE)
    massive_fuzzy_sort_input(x, sort_method, checkpoint, resume, graph_mode)
    release_input <- massive_graph_release_knn(x, consume_knn, sort_method)
    plan <- massive_umap_fuzzy_preflight(x, output, memory_limit,
        resume = resume, bucketed = sort_method == "bucketed",
        consume_knn = consume_knn)
    plan$retain <- .retain_publication
    prefix <- plan$prefix
    paths <- c(x$indices_path, x$values_path)
    massive_checkpoint_validated_graph_identity(x, paths)
    message("EXPERIMENTAL ", graph_mode, " UMAP graph sort: ", x$n_edges,
        " directed edges; initial disk admission=",
        round(plan$disk_bytes / 1024^3, 2), " GiB")
    method <- if (graph_mode == "binary") "umap_binary" else "umap"
    if (sort_method == "bucketed") method <- paste0(method, "_bucketed")
    workers <- if (sort_method == "bucketed") resolve_n_cores(n.cores) else 1L
    sorted <- massive_graph_sort_run(x, plan, method, 0, workers,
        checkpoint, resume, checkpoint_every, release_input)
    if (!consume_knn) massive_checkpoint_validated_graph_identity(x, paths)
    if (!is.null(sorted$graph)) return(sorted$graph)
    built <- sorted$built
    graph <- massive_csr_graph(prefix, x$n_vertices, x$access)
    if (graph$n_edges != built$n_edges) stop(
        "Fuzzy graph edge count changed after construction.",
        call. = FALSE)
    graph$symmetrized <- TRUE; graph$backend <- "cpu"
    graph$weight_method <- paste0("umap_", graph_mode, "_union")
    graph$sort_method <- sort_method; graph$source_k <- x$k
    graph$membership_workers <- built$membership_workers
    graph$row_merge <- built$merge
    graph$source_identity <- x$file_identity
    graph$neighbor_repair <- x$neighbor_repair
    graph$consumed_knn_bytes <- built$released_input_bytes
    graph$sort_resources <- massive_graph_sort_resources(
        built$peak_sort_payload_bytes, built$disk_budget_bytes)
    graph$peak_graph_stage_bytes <- built$peak_with_knn_bytes
    graph$manifest_path <- paste0(prefix, ".fuzzy.rds")
    massive_graph_publish_manifest(sorted, graph, massive_fuzzy_manifest(graph))
}

massive_fuzzy_manifest <- function(graph) {
    manifest <- list(version = 2L, method = graph$weight_method,
        index_dtype = graph$index_dtype,
        n_vertices = graph$n_vertices, n_edges = graph$n_edges,
        max_degree = graph$max_degree, source_k = graph$source_k,
        sort_method = graph$sort_method,
        membership_workers = graph$membership_workers,
        row_merge = graph$row_merge,
        consumed_knn_bytes = graph$consumed_knn_bytes,
        peak_graph_stage_bytes = graph$peak_graph_stage_bytes,
        sort_resources = graph$sort_resources,
        hashes = massive_graph_hash(graph$file_identity))
    manifest$neighbor_repair <- graph$neighbor_repair
    manifest
}

massive_graph_release_knn <- function(x, consume_knn, sort_method) {
    if (!is.logical(consume_knn) || length(consume_knn) != 1L ||
        is.na(consume_knn)) stop("`consume_knn` must be TRUE or FALSE.",
            call. = FALSE)
    if (!consume_knn) return(NULL)
    if (sort_method != "bucketed" || is.null(x$source_identity) ||
        !identical(x$implementation_identity,
            massive_checkpoint_implementation_identity()) ||
        !identical(x$edge_value, "distance")) stop(
        "KNN consumption requires a package-built bucketed KNN graph.",
        call. = FALSE)
    paths <- c(x$indices_path, x$values_path)
    massive_checkpoint_validated_graph_identity(x, paths)
    bytes <- sum(file.info(paths)$size)
    function() {
        sizes <- file.info(paths)$size
        if (anyNA(sizes) || any(sizes != 0)) stop(
            "Consumed KNN files were not fully staged.",
            call. = FALSE)
        if (unlink(paths) != 0L || any(file.exists(paths))) stop(
            "Could not retire the consumed KNN files.", call. = FALSE)
        as.double(bytes)
    }
}

massive_fuzzy_sort_input <- function(x, method, checkpoint, resume,
        graph_mode) {
    weighted <- identical(x$weight_method,
        "umap_directed_membership")
    distances <- identical(x$edge_value, "distance")
    if (!inherits(x, "fastEmbedR_massive_graph") ||
        !x$storage %in% c("fixed_knn", "wide_fixed_knn") ||
        !(if (graph_mode == "fuzzy" && method == "global") weighted
            else distances)) stop(
        "Global fuzzy sorting needs directed UMAP memberships; ",
        "binary and bucketed fuzzy sorting need KNN distances.",
        call. = FALSE)
    if (method == "bucketed" && (checkpoint || resume)) stop(
        "Bucketed graph sorting does not support checkpoints.",
        call. = FALSE)
    invisible(NULL)
}

massive_graph_hash <- function(identity) {
    hashes <- unname(tools::md5sum(identity$paths))
    if (length(hashes) != 3L || anyNA(hashes) ||
        !identical(identity,
            massive_checkpoint_file_identity(identity$paths))) {
        stop("Massive graph files changed during hashing.",
            call. = FALSE)
    }
    hashes
}

massive_graph_sort_resources <- function(peak, budget) {
    if (!is.numeric(peak) || length(peak) != 1L ||
        !is.finite(peak) || peak < 0 ||
        !is.numeric(budget) || length(budget) != 1L ||
        !is.finite(budget) || budget < peak) stop(
        "Graph sort disk accounting is invalid.", call. = FALSE)
    list(peak_payload_bytes = peak, budget_bytes = budget)
}

massive_graph_manifest_knn_bytes <- function(manifest, graph) {
    bytes <- manifest$consumed_knn_bytes %||% 0
    width <- if (identical(graph$index_dtype, "uint64")) 12 else 8
    if (!is.numeric(bytes) || length(bytes) != 1L ||
        !is.finite(bytes) ||
        !bytes %in% c(0, width * graph$n_vertices * manifest$source_k)) {
        stop("Invalid consumed KNN byte count in graph manifest.",
            call. = FALSE)
    }
    bytes
}

massive_graph_manifest_stage_peak <- function(manifest, graph) {
    peak <- manifest$peak_graph_stage_bytes
    if (is.null(peak)) return(NULL)
    lower <- graph$sort_resources$peak_payload_bytes
    width <- if (identical(graph$index_dtype, "uint64")) 12 else 8
    upper <- lower + width * graph$n_vertices * manifest$source_k
    if (!is.numeric(peak) || length(peak) != 1L ||
        !is.finite(peak) || peak < lower || peak > upper) stop(
        "Invalid graph-stage peak in manifest.", call. = FALSE)
    peak
}

#' Reload a package-built experimental UMAP graph
#'
#' Validates every CSR row and checks content hashes against the manifest
#' written by [massive_umap_fuzzy_graph()]. Externally supplied CSR files
#' without that manifest remain unverified. Reimport validates the saved
#' fuzzy or binary graph in two full graph scans.
#'
#' @inheritParams massive_csr_graph
#' @return A verified `fastEmbedR_massive_graph` descriptor.
#' @export
#' @keywords internal
massive_fuzzy_graph <- function(prefix, n_vertices,
                                access = c("stream", "mmap")) {
    saved <- massive_csr_manifest_import(prefix, n_vertices, match.arg(access),
        ".fuzzy.rds", umap_graph_weight_methods(),
        "Missing or invalid UMAP graph manifest.")
    graph <- saved$graph
    manifest <- saved$manifest
    if (!identical(manifest$n_edges, graph$n_edges) ||
        !identical(manifest$max_degree, graph$max_degree) ||
        !is.numeric(manifest$source_k) || length(manifest$source_k) != 1L ||
        !is.finite(manifest$source_k) ||
        manifest$source_k < 1 ||
        manifest$source_k != floor(manifest$source_k) ||
        !is.character(manifest$hashes) ||
        length(manifest$hashes) != 3L ||
        anyNA(manifest$hashes)) {
        stop("Missing or invalid fuzzy graph manifest.",
            call. = FALSE)
    }
    if (!identical(manifest$hashes,
        massive_graph_hash(graph$file_identity))) stop(
        "Fuzzy graph content differs from its manifest.",
        call. = FALSE)
    graph$symmetrized <- TRUE
    graph$consumed_knn_bytes <- massive_graph_manifest_knn_bytes(
        manifest, graph)
    graph$backend <- "cpu"
    graph$weight_method <- manifest$method
    graph$sort_method <- manifest$sort_method %||% "global"
    graph$membership_workers <- manifest$membership_workers
    graph$row_merge <- manifest$row_merge
    graph$neighbor_repair <- manifest$neighbor_repair
    if (!graph$sort_method %in% c("global", "bucketed")) stop(
        "Invalid fuzzy graph sort method.", call. = FALSE)
    graph$source_k <- manifest$source_k
    if (!is.null(manifest$sort_resources)) {
        reported <- manifest$sort_resources
        graph$sort_resources <- massive_graph_sort_resources(
            reported$peak_payload_bytes, reported$budget_bytes)
        if (!identical(reported, graph$sort_resources)) stop(
            "Graph sort disk accounting is invalid.", call. = FALSE)
    }
    graph$peak_graph_stage_bytes <- massive_graph_manifest_stage_peak(
        manifest, graph)
    graph$manifest_path <- saved$path; graph
}

#' Construct experimental file-backed t-SNE affinities
#'
#' Streams every row of a validated full KNN graph, computes the same
#' conditional probabilities as native float32 t-SNE, externally sorts
#' directed pairs, and writes symmetric normalized CSR affinities. The
#' complete graph is never materialized in memory. A content-hashed manifest
#' permits [massive_affinity_graph()] to reload the result. The saved graph
#' can feed the experimental CPU [massive_tsne_optimize()] route.
#' Wide inputs require the global sort. New graphs use 32-bit endpoint IDs
#' through `2^32 - 1` rows and 64-bit endpoint IDs above that limit.
#'
#' @param x A distance-valued [massive_knn_graph()] descriptor.
#' @param perplexity Positive perplexity no larger than the KNN width.
#' @param output New CSR output prefix.
#' @param memory_limit RAM budget for external sorting, at least 64 MB. When
#'   omitted, uses `options(memory_limit = ...)`, or detected available RAM.
#' @param backend Only `"cpu"` is supported for graph construction.
#' @param n.cores CPU workers for independent conditional-probability rows.
#' @param checkpoint Save completed sorted-pair runs for resume.
#' @param resume Continue a matching interrupted graph sort.
#' @param .retain_publication Internal one-call checkpoint coordination.
#' @param checkpoint_every Save progress after this many input blocks.
#' @param sort_method Global restartable sort or lower-SSD bucketed sort.
#' @param consume_knn Explicitly delete package-built KNN files after
#'   bucket staging. Rebuilding KNN is required if construction fails.
#' @return An experimental symmetric `fastEmbedR_massive_graph` descriptor.
#' @export
#' @keywords internal
massive_tsne_affinities <- function(x, perplexity, output,
        memory_limit = fastembedr_memory_option(),
        backend = "cpu", n.cores = 1L, checkpoint = FALSE,
        resume = FALSE, checkpoint_every = 100L,
        sort_method = c("global", "bucketed"), consume_knn = FALSE,
        .retain_publication = FALSE) {
    sort_method <- match.arg(sort_method)
    if (sort_method == "bucketed" && (checkpoint || resume)) stop(
        "Bucketed graph sorting does not support checkpoints.",
        call. = FALSE)
    workers <- massive_tsne_affinity_controls(x, perplexity,
        backend, n.cores, sort_method)
    release_input <- massive_graph_release_knn(x, consume_knn,
        sort_method)
    paths <- c(x$indices_path, x$values_path)
    massive_checkpoint_validated_graph_identity(x, paths)
    plan <- massive_umap_fuzzy_preflight(x, output, memory_limit,
        ".affinity.rds", resume, sort_method == "bucketed",
        consume_knn)
    plan$retain <- .retain_publication
    method <- if (sort_method == "bucketed") "tsne_bucketed" else "tsne"
    sorted <- massive_graph_sort_run(x, plan, method, perplexity,
        workers, checkpoint, resume, checkpoint_every, release_input)
    if (!consume_knn) massive_checkpoint_validated_graph_identity(x, paths)
    if (!is.null(sorted$graph)) return(sorted$graph)
    graph <- massive_csr_graph(plan$prefix, x$n_vertices, x$access)
    if (graph$n_edges != sorted$built$n_edges) stop(
        "t-SNE affinity edge count changed after construction.",
        call. = FALSE)
    graph$symmetrized <- TRUE
    graph$weight_method <- "tsne_compact_affinity"
    graph$perplexity <- perplexity; graph$source_k <- x$k
    graph$source_identity <- x$file_identity
    graph$neighbor_repair <- x$neighbor_repair
    graph$consumed_knn_bytes <- sorted$built$released_input_bytes
    graph$backend <- "cpu"; graph$n.cores <- workers
    graph$sort_method <- sort_method
    graph$sort_resources <- massive_graph_sort_resources(
        sorted$built$peak_sort_payload_bytes, sorted$built$disk_budget_bytes)
    graph$peak_graph_stage_bytes <- sorted$built$peak_with_knn_bytes
    graph$manifest_path <- paste0(plan$prefix, ".affinity.rds")
    massive_graph_publish_manifest(sorted, graph,
        massive_tsne_affinity_manifest(graph))
}

massive_tsne_affinity_manifest <- function(graph) {
    manifest <- list(version = 2L, method = graph$weight_method,
        index_dtype = graph$index_dtype,
        n_vertices = graph$n_vertices, n_edges = graph$n_edges,
        max_degree = graph$max_degree, source_k = graph$source_k,
        perplexity = graph$perplexity, sort_method = graph$sort_method,
        consumed_knn_bytes = graph$consumed_knn_bytes,
        peak_graph_stage_bytes = graph$peak_graph_stage_bytes,
        sort_resources = graph$sort_resources,
        hashes = massive_graph_hash(graph$file_identity))
    manifest$neighbor_repair <- graph$neighbor_repair
    manifest
}

massive_tsne_affinity_controls <- function(x, perplexity,
        backend, n.cores, sort_method) {
    if (!identical(backend, "cpu")) stop(
        "EXPERIMENTAL t-SNE affinities require CPU; ",
        "no backend fallback was used.", call. = FALSE)
    if (!inherits(x, "fastEmbedR_massive_graph") ||
        !x$storage %in% c("fixed_knn", "wide_fixed_knn") ||
        !identical(x$edge_value, "distance")) stop(
        "`x` must be a distance-valued fixed-KNN massive graph.",
        call. = FALSE)
    if (sort_method == "bucketed" &&
        identical(x$storage, "wide_fixed_knn")) stop(
        "Wide t-SNE affinities require the global sort.", call. = FALSE)
    if (!is.numeric(perplexity) || length(perplexity) != 1L ||
        !is.finite(perplexity) || perplexity <= 0 ||
        perplexity > x$k) stop(
        "`perplexity` must be positive and at most the KNN width.",
        call. = FALSE)
    workers <- integer_scalar(n.cores)
    if (is.na(workers) || workers < 1L || workers > 256L) stop(
        "`n.cores` must be an integer from 1 to 256.", call. = FALSE)
    workers
}

massive_umap_fuzzy_preflight <- function(x, output, memory_limit,
        manifest_suffix = ".fuzzy.rds", resume = FALSE,
        bucketed = FALSE, consume_knn = FALSE) {
    validate_embedding_neighbor_repair_metadata(x$neighbor_repair, x$n_vertices)
    if (!is.character(output) || length(output) != 1L ||
        is.na(output) || !nzchar(output)) {
        stop("`output` must be one new graph prefix.", call. = FALSE)
    }
    limit <- massive_auto_memory_limit(memory_limit)
    if (limit < 64 * 1024^2) stop(
        "Graph sorting needs at least 64 MB RAM budget.",
        call. = FALSE)
    prefix <- file.path(normalizePath(dirname(output),
        winslash = "/", mustWork = TRUE), basename(output))
    outputs <- paste0(prefix, c(".offsets.u64", ".indices.u32",
        ".indices.u64", ".weights.f32", manifest_suffix))
    publication <- massive_graph_publication_plan(prefix, x, manifest_suffix)
    occupied <- massive_graph_sort_files(publication, outputs, resume)
    wide <- identical(x$index_dtype, "uint64")
    staging <- if (!bucketed) 19 * (1 + wide) else {
        direct <- identical(manifest_suffix, ".fuzzy.rds")
        if (!direct) 12 - if (consume_knn) 8 else 0
        else (if (wide) 40 else 20) -
            if (consume_knn) (if (wide) 12 else 8) else 0
    }
    needed <- staging * x$n_edges + 8 * (x$n_vertices + 1) +
        (if (bucketed && consume_knn) 12 * 65536 else 0)
    if (is.finite(occupied) && max(0, needed - occupied) >
        0.8 * massive_disk_available_cpp(prefix)) stop(
        "Graph temporary files exceed the free-disk budget.",
        call. = FALSE)
    paths <- c(x$indices_path, x$values_path)
    if (!identical(massive_checkpoint_file_identity(paths),
        x$file_identity)) stop(
        "Massive membership files changed since import.",
        call. = FALSE)
    list(prefix = prefix, limit = limit, disk_bytes = needed,
        publication = publication, outputs = outputs,
        memory_policy = if (identical(memory_limit, "available"))
            memory_limit)
}

massive_graph_sort_signature <- function(x, plan, method,
        perplexity, workers, checkpoint_every) {
    dll <- getLoadedDLLs()[["fastEmbedR"]]
    if (is.null(dll)) stop(
        "Cannot identify the native graph sorter.", call. = FALSE)
    native <- unname(tools::md5sum(dll[["path"]]))
    if (is.na(native)) stop(
        "Cannot hash the native graph sorter.", call. = FALSE)
    massive_checkpoint_signature(list(version = 1L,
        input = massive_graph_preparation_identity(x),
        n_vertices = x$n_vertices, k = x$k, output = plan$prefix,
        memory_limit = plan$memory_policy %||% plan$limit,
        method = method, perplexity = perplexity,
        workers = workers, checkpoint_every = checkpoint_every,
        native = native))
}

massive_graph_preparation_identity <- function(graph) {
    if (is.null(graph$neighbor_repair)) return(graph$file_identity)
    list(files = graph$validated_input_identity,
        repair = graph$neighbor_repair,
        corrections = graph$neighbor_corrections)
}

massive_graph_sort_record_bytes <- function(x) {
    if (identical(x$index_dtype, "uint64")) 24 else 12
}

massive_graph_sort_run_identity <- function(state, x, work) {
    runs <- state$runs
    phase <- state$phase %||% "pairs_input"
    names <- basename(runs$paths)
    reduced <- identical(phase, "pairs_reduced")
    generated <- identical(phase, "rows_generated")
    rows_reduced <- identical(phase, "rows_reduced")
    expected <- if (reduced || generated || rows_reduced) {
        paste0(work, names)
    } else if (length(names)) {
        paste0(work, "pairs_run_", seq_along(names) - 1L,
            ".bin")
    } else character()
    names_ok <- if (reduced) {
        all(grepl("^pairs_(run_[0-9]+|merge_[0-9]+_0)[.]bin$",
            names))
    } else if (generated) {
        all(grepl("^rows_run_[0-9]+[.]bin$", names))
    } else if (rows_reduced) {
        all(grepl("^rows_(run_[0-9]+|merge_[0-9]+_0)[.]bin$",
            names))
    } else TRUE
    bytes <- sum(runs$bytes)
    record_bytes <- massive_graph_sort_record_bytes(x)
    sizes_ok <- if (generated || rows_reduced) {
        bytes > 0 && bytes %% (2 * record_bytes) == 0 &&
            bytes <= 2 * record_bytes * x$n_edges
    } else bytes == state$completed_rows * x$k * record_bytes
    phase %in% c("pairs_input", "pairs_reduced",
        "rows_generated", "rows_reduced") && names_ok &&
        !anyDuplicated(names) &&
        (phase == "pairs_input" ||
            (state$completed_rows == x$n_vertices && length(names))) &&
        massive_checkpoint_same_paths(runs$paths, expected) &&
        is.numeric(runs$bytes) && all(is.finite(runs$bytes)) &&
        all(runs$bytes > 0 & runs$bytes %% record_bytes == 0) &&
        sizes_ok &&
        identical(runs, tryCatch(massive_checkpoint_file_identity(
            runs$paths), error = function(e) NULL))
}

massive_graph_sort_state <- function(x, plan, signature, resume) {
    sidecar <- paste0(plan$prefix, ".sort-checkpoint.rds")
    if (!resume) {
        state <- list(signature = signature, completed_rows = 0,
            runs = list(paths = character(), bytes = numeric(),
                modified = numeric()))
        massive_checkpoint_write(state, sidecar)
        return(state)
    }
    state <- massive_graph_publication_read(sidecar)
    if (!is.list(state$runs)) stop("Graph sort checkpoint is unreadable.",
        call. = FALSE)
    rows <- state$completed_rows
    phase <- state$phase %||% "pairs_input"
    block <- max(1L, 65536L %/% x$k)
    work <- paste0(plan$prefix, ".work/")
    valid <- identical(state$signature, signature) &&
        is.numeric(rows) && length(rows) == 1L &&
        is.finite(rows) && rows >= 0 && rows <= x$n_vertices &&
        rows == floor(rows) &&
        (rows == x$n_vertices || rows %% block == 0) &&
        (!phase %in% c("rows_generated", "rows_reduced") ||
            (is.numeric(state$total_mass) &&
            length(state$total_mass) == 1L &&
            is.finite(state$total_mass) &&
            state$total_mass >= 0)) &&
        massive_graph_sort_resume_identity(state, plan, x, work)
    if (!isTRUE(valid)) stop(
        "Graph sort checkpoint does not match inputs or runs.",
        call. = FALSE)
    state
}

massive_graph_sort_phase_progress <- function(state, sidecar, done,
        paths, phase, total_mass, k, record_bytes = 12) {
    previous <- state$phase %||% "pairs_input"
    allowed <- switch(phase,
        pairs_reduced = previous %in% c("pairs_input",
            "pairs_reduced"),
        rows_generated = previous %in% c("pairs_input",
            "pairs_reduced"),
        rows_reduced = previous %in% c("rows_generated",
            "rows_reduced"), FALSE)
    previous_bytes <- sum(state$runs$bytes)
    if (!allowed || done != state$completed_rows ||
        !length(paths)) stop(
        "Graph sort phase is inconsistent.", call. = FALSE)
    state$runs <- massive_checkpoint_file_identity(paths)
    expected <- if (phase == "pairs_reduced") {
        done * k * record_bytes
    } else if (phase == "rows_reduced") {
        previous_bytes
    } else sum(state$runs$bytes)
    if (sum(state$runs$bytes) != expected ||
        any(state$runs$bytes %% record_bytes != 0) ||
        (phase %in% c("rows_generated", "rows_reduced") &&
        (expected <= 0 || expected %% (2 * record_bytes) != 0 ||
        expected > 2 * record_bytes * done * k ||
        !is.numeric(total_mass) || length(total_mass) != 1L ||
        !is.finite(total_mass) || total_mass < 0))) stop(
        "Reduced graph runs have invalid sizes.", call. = FALSE)
    state$phase <- phase
    if (phase %in% c("rows_generated", "rows_reduced")) {
        state$total_mass <- total_mass
    }
    massive_checkpoint_write(state, sidecar)
    state
}

massive_graph_sort_progress <- function(plan, state, k, record_bytes = 12) {
    sidecar <- paste0(plan$prefix, ".sort-checkpoint.rds")
    function(done, paths, phase = "pairs_input", total_mass = NULL) {
        next_state <- state
        if (phase %in% c("pairs_reduced", "rows_generated",
            "rows_reduced")) {
            state <<- massive_graph_sort_phase_progress(next_state,
                sidecar, done, paths, phase, total_mass, k, record_bytes)
            return(invisible(NULL))
        }
        old <- next_state$runs$paths
        if (done < next_state$completed_rows ||
            length(paths) < length(old) ||
            !massive_checkpoint_same_paths(
                utils::head(paths, length(old)), old)) stop(
            "Graph sort progress is inconsistent.", call. = FALSE)
        fresh <- if (length(paths) > length(old)) {
            paths[seq.int(length(old) + 1L, length(paths))]
        } else character()
        if (length(fresh)) {
            added <- massive_checkpoint_file_identity(fresh)
            for (key in names(next_state$runs)) {
                next_state$runs[[key]] <- c(next_state$runs[[key]],
                    added[[key]])
            }
        }
        if (sum(next_state$runs$bytes) != done * k * record_bytes ||
            any(next_state$runs$bytes %% record_bytes != 0)) stop(
            "Graph sort run sizes disagree with input progress.",
            call. = FALSE)
        next_state$completed_rows <- done
        massive_checkpoint_write(next_state, sidecar)
        state <<- next_state
    }
}

massive_graph_sort_run <- function(x, plan, method, perplexity,
        workers, checkpoint, resume, checkpoint_every,
        release_input = NULL) {
    massive_checkpoint_validate_controls(checkpoint, resume)
    every <- integer_scalar(checkpoint_every)
    if (is.na(every) || every < 1L) stop(
        "`checkpoint_every` must be positive.", call. = FALSE)
    state <- if (checkpoint) {
        signature <- massive_graph_sort_signature(x, plan,
            method, perplexity, workers, every)
        massive_graph_sort_state(x, plan, signature, resume)
    } else NULL
    if (!is.null(state$publication))
        return(massive_graph_publication_resume(plan$publication, state))
    if (!is.null(release_input)) on.exit({
        paths <- c(x$indices_path, x$values_path)
        sizes <- file.info(paths)$size
        expected <- x$file_identity$bytes %||% x$file_bytes_each
        if (any(!is.na(sizes) & sizes != expected)) {
            unlink(paths)
        }
    }, add = TRUE)
    progress <- if (checkpoint) massive_graph_sort_progress(
        plan, state, x$k, massive_graph_sort_record_bytes(x)) else NULL
    corrections <- embedding_graph_corrections(x)
    limit <- plan$limit
    if (!is.null(corrections)) limit <- limit - utils::object.size(corrections)
    built <- massive_symmetrize_graph_cpp(x$indices_path,
        x$values_path, x$n_vertices, x$k, plan$prefix,
        as.double(limit), method, perplexity, workers, resume,
        state$completed_rows %||% 0, state$runs$paths %||%
            character(), state$phase %||% "pairs_input",
        state$total_mass %||% 0,
        if (checkpoint) every else 0L,
        progress, release_input, defer_publication = checkpoint,
        corrections = corrections)
    if (!checkpoint) return(list(built = built))
    state <- massive_graph_publication_ready(plan$publication, x,
        signature, built, isTRUE(plan$retain))
    massive_graph_publication_resume(plan$publication, state)
}

#' Reload package-built experimental t-SNE affinities
#'
#' Validates every CSR row and checks file contents against the manifest
#' written by [massive_tsne_affinities()]. A generic external CSR graph
#' cannot be treated as a package-built t-SNE affinity graph.
#'
#' @inheritParams massive_csr_graph
#' @return A verified `fastEmbedR_massive_graph` descriptor.
#' @export
#' @keywords internal
massive_affinity_graph <- function(prefix, n_vertices,
                                    access = c("stream", "mmap")) {
    saved <- massive_csr_manifest_import(prefix, n_vertices, match.arg(access),
        ".affinity.rds", "tsne_compact_affinity",
        "Missing or invalid t-SNE affinity manifest.")
    graph <- saved$graph
    manifest <- saved$manifest
    if (!identical(manifest$n_edges, graph$n_edges) ||
        !identical(manifest$max_degree, graph$max_degree) ||
        !is.numeric(manifest$source_k) || length(manifest$source_k) != 1L ||
        !is.finite(manifest$source_k) || manifest$source_k < 1 ||
        manifest$source_k != floor(manifest$source_k) ||
        !is.numeric(manifest$perplexity) ||
        length(manifest$perplexity) != 1L ||
        !is.finite(manifest$perplexity) ||
        manifest$perplexity <= 0 ||
        manifest$perplexity > manifest$source_k ||
        !is.character(manifest$hashes) ||
        length(manifest$hashes) != 3L ||
        anyNA(manifest$hashes)) {
        stop("Missing or invalid t-SNE affinity manifest.",
            call. = FALSE)
    }
    if (!identical(manifest$hashes,
        massive_graph_hash(graph$file_identity))) stop(
        "t-SNE affinity content differs from its manifest.",
        call. = FALSE)
    graph$symmetrized <- TRUE; graph$backend <- "cpu"
    graph$consumed_knn_bytes <- massive_graph_manifest_knn_bytes(
        manifest, graph)
    graph$weight_method <- manifest$method
    graph$neighbor_repair <- manifest$neighbor_repair
    graph$source_k <- manifest$source_k; graph$perplexity <- manifest$perplexity
    graph$sort_method <- manifest$sort_method %||% "global"
    if (!graph$sort_method %in% c("global", "bucketed")) stop(
        "Invalid affinity graph sort method.", call. = FALSE)
    if (!is.null(manifest$sort_resources)) {
        reported <- manifest$sort_resources
        graph$sort_resources <- massive_graph_sort_resources(
            reported$peak_payload_bytes, reported$budget_bytes)
        if (!identical(reported, graph$sort_resources)) stop(
            "Graph sort disk accounting is invalid.", call. = FALSE)
    }
    graph$peak_graph_stage_bytes <- massive_graph_manifest_stage_peak(
        manifest, graph)
    graph$manifest_path <- saved$path; graph
}

#' Import an experimental file-backed weighted CSR graph
#'
#' Reads `prefix.offsets.u64`, `prefix.indices.u32` (or
#' `prefix.indices.u64`), and `prefix.weights.f32`. Offsets are zero-based
#' edge positions and target IDs are one-based. Neighbor IDs must be
#' strictly increasing within each row and weights must lie between zero
#' and one. A bounded sequential scan validates every row and edge.
#' The file must contain at least one edge. Graphs with uint64 IDs or more
#' than 2^31 - 1 vertices support inspection and file-backed CPU
#' embedding. A UMAP fit also requires a validated fuzzy graph manifest.
#'
#' @param prefix Prefix of the existing CSR file triple.
#' @param n_vertices Exact vertex count. The edge count must fit below 2^53.
#' @param access Sequential file reads or memory-mapped access for later
#'   bounded edge reads. Import validation always streams.
#' @return A lightweight `fastEmbedR_massive_graph` descriptor.
#' @export
#' @keywords internal
massive_csr_graph <- function(prefix, n_vertices,
                                access = c("stream", "mmap")) {
    massive_validate_graph_vertices(n_vertices)
    paths <- massive_external_graph_paths(prefix, n_vertices, "weight",
        csr = TRUE)
    massive_csr_import(paths, n_vertices, match.arg(access))
}

massive_csr_manifest_import <- function(prefix, n_vertices, access,
        suffix, method, error) {
    massive_validate_graph_vertices(n_vertices)
    paths <- massive_external_graph_paths(prefix, n_vertices, "weight",
        csr = TRUE)
    stem <- sub("\\.offsets\\.u64$", "", paths[[1L]])
    path <- paste0(stem, suffix)
    manifest <- if (file.exists(path)) tryCatch(readRDS(path),
        error = function(e) NULL) else NULL
    if (!is.list(manifest) ||
        !(identical(manifest$version, 1L) || identical(manifest$version, 2L)) ||
        !isTRUE(manifest$method %in% method) ||
        !is.numeric(manifest$n_vertices) ||
        !isTRUE(manifest$n_vertices == n_vertices))
        stop(error, call. = FALSE)
    validate_embedding_neighbor_repair_metadata(
        manifest$neighbor_repair, n_vertices)
    if (identical(manifest$version, 2L)) {
        dtype <- manifest$index_dtype
        if (!identical(dtype, "uint64") &&
            !(identical(dtype, "uint32") && n_vertices <= 2^32 - 1))
            stop(error, call. = FALSE)
        paths[[2L]] <- paste0(stem,
            if (identical(dtype, "uint64")) ".indices.u64" else ".indices.u32")
        if (!file.exists(paths[[2L]])) stop(error, call. = FALSE)
    }
    graph <- massive_csr_import(paths, n_vertices, access)
    if (!identical(manifest$n_vertices, graph$n_vertices))
        stop(error, call. = FALSE)
    list(path = path, manifest = manifest, graph = graph)
}

massive_csr_import <- function(paths, n_vertices, access) {
    u64 <- endsWith(paths[[2L]], ".indices.u64")
    wide <- u64 || n_vertices > .Machine$integer.max
    validated_input_identity <-
        massive_checkpoint_input_files_identity(paths)
    checked <- massive_validate_csr_graph_cpp(paths[[1L]],
        paths[[2L]], paths[[3L]], n_vertices)
    if (!identical(validated_input_identity,
        massive_checkpoint_input_files_identity(paths))) {
        stop("Massive graph files changed during validation.",
            call. = FALSE)
    }
    identity <- validated_input_identity[c("paths", "bytes", "modified")]
    graph <- list(offsets_path = paths[[1L]],
        indices_path = paths[[2L]], weights_path = paths[[3L]],
        values_path = paths[[3L]], n_vertices = checked$n_vertices,
        n_edges = checked$n_edges, max_degree = checked$max_degree,
        storage = if (wide) "wide_csr" else "csr", metric = "external",
        index_dtype = if (u64) "uint64" else "uint32",
        offset_dtype = "uint64", value_dtype = "float32",
        weight_dtype = "float32", directed = TRUE,
        symmetrized = FALSE, edge_value = "weight",
        backend = "external", access = access,
        validation_access = "stream", validated = checked$validated,
        file_identity = identity,
        validated_input_identity = validated_input_identity,
        experimental = TRUE)
    class(graph) <- "fastEmbedR_massive_graph"
    graph
}

massive_graph_owner_edge_counts <- function(graph, devices) {
    count <- length(devices)
    block <- ceiling(graph$n_vertices / count)
    boundaries <- pmin(graph$n_vertices, seq.int(0, count) * block)
    size <- file.info(graph$offsets_path)$size
    if (is.na(size) || size != 8 * (graph$n_vertices + 1)) stop(
        "Graph offsets cannot verify GPU edge ownership.",
        call. = FALSE)
    input <- file(graph$offsets_path, "rb")
    on.exit(close(input), add = TRUE)
    offsets <- vapply(boundaries, function(row) {
        seek(input, where = 8 * row, origin = "start")
        bytes <- readBin(input, raw(), n = 8L)
        if (length(bytes) != 8L) stop(
            "Graph offsets cannot verify GPU edge ownership.",
            call. = FALSE)
        sum(as.double(as.integer(bytes)) * 256^(0:7))
    }, numeric(1L))
    if (offsets[[1L]] != 0 ||
        utils::tail(offsets, 1L) != graph$n_edges ||
        any(diff(offsets) < 0)) stop(
        "Graph offsets cannot verify GPU edge ownership.",
        call. = FALSE)
    diff(offsets)
}

massive_graph_owner_active_counts <- function(graph, devices,
        max_weight, n_epochs) {
    owners <- massive_graph_owner_edge_counts(graph, devices)
    bytes <- file.info(graph$weights_path)$size
    if (is.na(bytes) || bytes != 4 * graph$n_edges ||
        !is.numeric(max_weight) || length(max_weight) != 1L ||
        !is.finite(max_weight) || max_weight <= 0) stop(
        "Graph weights cannot verify GPU edge ownership.",
        call. = FALSE)
    threshold <- readBin(writeBin(max_weight / n_epochs, raw(),
        size = 4L, endian = "little"), numeric(), n = 1L,
        size = 4L, endian = "little")
    input <- file(graph$weights_path, "rb")
    on.exit(close(input), add = TRUE)
    active <- numeric(length(owners))
    largest <- -Inf
    for (i in seq_along(owners)) {
        remaining <- owners[i]
        while (remaining > 0) {
            count <- as.integer(min(1048576, remaining))
            values <- readBin(input, numeric(), n = count,
                size = 4L, endian = "little")
            if (length(values) != count || any(!is.finite(values))) stop(
                "Graph weights cannot verify GPU edge ownership.",
                call. = FALSE)
            largest <- max(largest, values)
            active[i] <- active[i] + sum(values >= threshold)
            remaining <- remaining - count
        }
    }
    if (largest != max_weight) stop(
        "Graph weights cannot verify GPU edge ownership.",
        call. = FALSE)
    active
}

#' Read a bounded edge range from an experimental full KNN graph
#'
#' Reads complete source rows. The result is a directed edge list with
#' one-based `from` and `to` IDs plus either distances or weights, according
#' to the imported graph's `edge_value` metadata.
#'
#' @param x A `fastEmbedR_massive_graph` descriptor.
#' @param first First one-based source row.
#' @param n Number of consecutive source rows. Output is capped at 128 MB.
#' @return A list of `from`, `to`, and `distance` or `weight` vectors.
#' @keywords internal
massive_read_graph_edges <- function(x, first = 1, n = 6L) {
    if (!inherits(x, "fastEmbedR_massive_graph")) {
        stop("`x` must be an imported massive graph.",
            call. = FALSE)
    }
    first <- as.numeric(first)
    if (length(first) != 1L || !is.finite(first) || first < 1 ||
        first != floor(first) || !is.numeric(n) ||
        length(n) != 1L || !is.finite(n) || n < 1 ||
        n != floor(n) || n > .Machine$integer.max) {
        stop("`first` and `n` must be positive integer counts.",
            call. = FALSE)
    }
    if (massive_tsne_is_direct(x)) {
        massive_tsne_validate_direct_identity(x)
        return(massive_read_compact_tsne_edges_cpp(x$indices_path, x$n_vertices,
            first, as.integer(n), 128e6,
            corrections = embedding_graph_corrections(x)))
    }
    csr <- isTRUE(x$storage %in% c("csr", "wide_csr"))
    paths <- if (csr) {
        c(x$offsets_path, x$indices_path, x$values_path)
    } else c(x$indices_path, x$values_path)
    if (!identical(massive_checkpoint_file_identity(paths),
        x$file_identity)) {
        stop("Massive graph files changed since import.",
            call. = FALSE)
    }
    if (csr) {
        return(massive_read_csr_graph_edges_cpp(paths[[1L]],
            paths[[2L]], paths[[3L]], x$n_vertices, x$access,
            first, as.integer(n), 128e6))
    }
    massive_read_graph_edges_cpp(paths[[1L]], paths[[2L]],
        x$n_vertices, x$k, x$access, first, as.integer(n),
        128e6, x$edge_value, corrections = embedding_graph_corrections(x))
}

#' Plan bounded partitions of an experimental full KNN graph
#'
#' The plan stores only partition arithmetic, not a vector of all partition
#' boundaries or graph edges. The byte limit includes the R edge-list output
#' (one double source, an integer or double target, and one double value
#' per edge).
#'
#' @param x A `fastEmbedR_massive_graph` descriptor.
#' @param max_bytes Maximum resident edge-list bytes per partition, up to
#'   128 MB. One complete source row must fit.
#' @return A constant-size `fastEmbedR_massive_graph_partitions` descriptor.
#' @keywords internal
massive_graph_partitions <- function(x, max_bytes = 64e6) {
    if (!inherits(x, "fastEmbedR_massive_graph")) {
        stop("`x` must be an imported massive graph.",
            call. = FALSE)
    }
    direct <- massive_tsne_is_direct(x)
    csr <- isTRUE(x$storage %in% c("csr", "wide_csr"))
    degree <- if (direct) 30 else if (csr) x$max_degree else x$k
    wide <- isTRUE(x$storage %in% c("wide_fixed_knn", "wide_csr"))
    edge_bytes <- if (direct) {
        24 + if (identical(x$index_dtype, "uint64")) 8 else 4
    } else if (wide) 24 else 20
    if (!is.numeric(max_bytes) || length(max_bytes) != 1L ||
        !is.finite(max_bytes) || max_bytes < edge_bytes * degree ||
        max_bytes > 128e6) {
        stop("`max_bytes` must fit one row and not exceed 128 MB.",
            call. = FALSE)
    }
    rows <- floor(max_bytes / (edge_bytes * degree))
    plan <- list(graph = x, rows_per_partition = rows,
        n_partitions = ceiling(x$n_vertices / rows),
        max_bytes = max_bytes)
    class(plan) <- "fastEmbedR_massive_graph_partitions"
    plan
}

#' Read one bounded experimental graph partition
#'
#' @param x A `massive_graph_partitions()` result.
#' @param partition One-based partition number.
#' @return A directed edge list with `from`, `to`, and value vectors.
#' @keywords internal
massive_read_graph_partition <- function(x, partition) {
    if (!inherits(x, "fastEmbedR_massive_graph_partitions")) {
        stop("`x` must be a massive_graph_partitions() result.",
            call. = FALSE)
    }
    if (!is.numeric(partition) || length(partition) != 1L ||
        !is.finite(partition) || partition < 1 ||
        partition != floor(partition) ||
        partition > x$n_partitions) {
        stop("`partition` is outside the graph partition range.",
            call. = FALSE)
    }
    first <- (partition - 1) * x$rows_per_partition + 1
    count <- as.integer(min(x$rows_per_partition,
        x$graph$n_vertices - first + 1))
    massive_read_graph_edges(x$graph, first, count)
}

#' @export
print.fastEmbedR_massive_graph <- function(x, ...) {
    csr <- isTRUE(x$storage %in% c("csr", "wide_csr"))
    cat("EXPERIMENTAL fastEmbedR file-backed graph\n")
    cat("  vertices: ", format(x$n_vertices, scientific = FALSE),
        "; directed edges: ", format(x$n_edges, scientific = FALSE),
        "; ", if (csr) {
            "max degree"
        } else "k", ": ", if (csr) {
            x$max_degree
        } else x$k, "\n", sep = "")
    cat("  access: ", x$access, "; values: ", x$edge_value,
        "s\n", sep = "")
    invisible(x)
}

#' @export
head.fastEmbedR_massive_graph <- function(x, n = 6L, ...) {
    massive_read_graph_edges(x, n = min(n, x$n_vertices))
}

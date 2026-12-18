#' Precompute a reusable UMAP initialization
#'
#' `umap_init()` separates UMAP neighbor search, graph construction, and
#' initialization from stochastic optimization. A resident result can be
#' passed directly to [umap_knn()] so repeated or cross-backend runs reuse the
#' same KNN graph and initial coordinates.
#'
#' @param x Numeric data, a KNN object, an object returned by
#'   [prepare_umap_knn()], or an
#'   \code{\link{open_umap_spectral_archive}} descriptor
#'   for CUDA initialization. For raw file-backed initialization,
#'   use a validated symmetric CSR graph returned by
#'   [massive_umap_fuzzy_graph()] or reopened with [massive_fuzzy_graph()].
#' @param distances Optional KNN distance matrix when `x` is an index matrix.
#' @param n_neighbors Number of non-self neighbors when `x` is data. `NULL`
#'   uses the package's size-aware default.
#' @param n_components Output dimensionality.
#' @param metric Distance metric used only when KNN must be computed.
#' @param backend Initialization backend: `"cpu"`, `"cuda"`, or `"metal"`.
#' @param seed Random seed.
#' @param n.cores Number of CPU cores. Compressed spectral initialization
#'   uses one to sixteen decoder workers and defaults to one.
#' @param graph_mode UMAP graph weighting. `"fuzzy"` is the standard default;
#'   `"binary"` requests the adjacency-only sensitivity graph.
#' @param ... Unused. New file-backed controls require their full names.
#' @param output Fresh .f32 path for file-backed initialization. Leave
#'   `NULL` for resident initialization.
#' @param memory_limit RAM budget for file-backed initialization. A separate
#'   VRAM budget can be used for compressed CUDA initialization. Leave at
#'   its default for resident initialization.
#'
#' @details A verified A2 archive selects the archive reader automatically.
#'   Supply a new file-backed output, CUDA and no metric or KNN controls.
#'
#' For the fuzzy graph, CPU initialization is computed from the prepared CSR
#' graph, while native Metal or CUDA spectral kernels are used when requested
#' and available. Binary initialization is computed from the same unit-weight
#' CSR graph used by the optimizer, so its mathematical input is unchanged.
#' Explicit GPU requests fail when the corresponding native backend is
#' unavailable.
#' CUDA and Metal compute three-dimensional initializations. The prepared
#' CUDA graph optimizer also reuses a three-dimensional initialization with
#' its snapshot update mode.
#'
#' CUDA KNN input is materialized on the host only for this standalone
#' diagnostic API. The CUDA initializer reserves the union graph's row
#' capacity from the fixed KNN input, sorts its device graph rows, and errors
#' if any row requires more than 256 neighbors. Repeated fixed KNN input
#' produces the same initialization; approximate KNN computed afresh may
#' differ. The ordinary one-call CUDA UMAP path remains device resident.
#'
#' With a prepared raw CSR graph, CPU initialization accepts two or three
#' dimensions and keeps the graph's stored endpoint width. Graph IDs may be
#' uint32 or uint64 for both fuzzy and binary graphs. The graph is read in
#' bounded blocks, while the spectral basis stays in RAM. Choose
#' `backend = "cpu"` and supply a fresh `output` path. With `backend = NULL`
#' this route also uses CPU. The result can initialize a compatible
#' file-backed CPU or Metal fit with the same graph.
#'
#' For a fit using a compressed start on a separate worker, verify and
#' transfer the start using its `layout_sha256`. Stage the exact raw CSR whose
#' digests are reported in `resources$ordered_graph_csr_sha256`. Pass the
#' CSR descriptor as `data` and the start's `layout` as `init` to [umap()]
#' with `storage = "file_backed"`. After transfer, reopen the verified FP32
#' start using [massive_matrix()].
#'
#' @return For a resident fit, a `fastEmbedR_umap_initialization` with
#'   `layout`, `prepared`, resolved `parameters`, and timings. Pass that
#'   object to [umap_knn()]. File-backed initialization returns a list with
#'   the file-backed `layout`, backend, native work in `resources`, and
#'   timings. The compressed route also returns graph and layout digests.
#'   Reuse the file-backed layout with [umap()] and the prepared graph.
#'
#' @examples
#' x <- scale(as.matrix(iris[, 1:4]))
#' initialization <- umap_init(
#'     x,
#'     n_neighbors = 15,
#'     backend = "cpu",
#'     graph_mode = "fuzzy",
#'     seed = 1
#' )
#' layout <- umap_knn(initialization, backend = "cpu", seed = 1)
#' plot(layout, pch = 21, bg = iris$Species)
#' @export
#' @keywords internal
umap_init <- function(x, distances = NULL, n_neighbors = NULL,
                        n_components = 2L,
                        metric = c("euclidean", "cosine", "correlation"),
                        backend = NULL, seed = 4L, n.cores = NULL,
                        graph_mode = c("fuzzy", "binary"), ...,
                        output = NULL, memory_limit = "available") {
    if (...length()) umap_unused_controls(...names())
    if (inherits(x, "fastEmbedR_umap_spectral_archive")) {
        if (!is.null(distances) || !is.null(n_neighbors) || !missing(metric))
            stop("A spectral archive takes no KNN or metric arguments.",
                call. = FALSE)
        plan <- ordered_spectral_plan(n_components, backend, seed, n.cores,
            graph_mode, memory_limit)
        return(ordered_spectral_solve(x, ordered_spectral_manifest(x),
            output, plan))
    }
    if (inherits(x, "fastEmbedR_massive_graph")) {
        if (!is.null(distances) || !is.null(n_neighbors) || !missing(metric))
            stop("A prepared CSR graph takes no KNN or metric arguments.",
                call. = FALSE)
        mode <- if (missing(graph_mode)) NULL else match.arg(graph_mode)
        return(raw_csr_umap_init(x, output, n_components, backend, seed,
            n.cores, mode, memory_limit))
    }
    if (!is.null(output) || !identical(memory_limit, "available")) stop(
        "File-backed `umap_init()` needs a prepared UMAP CSR graph.",
        call. = FALSE)
    graph_mode_missing <- missing(graph_mode)
    request <- validate_umap_init_request(
        x, backend, n_components, graph_mode, graph_mode_missing
    )
    graph <- prepare_umap_init_graph(
        x, distances, n_neighbors, metric, request$backend,
        n.cores, request$graph_mode
    )
    cfg <- configure_umap_init(
        graph$prepared$config, request, n.cores
    )
    initialized <- compute_umap_initialization(
        graph$prepared, cfg, seed
    )
    validate_umap_initialization(
        initialized$layout, graph$prepared, request$n_components
    )
    assemble_umap_initialization(
        graph, initialized, cfg, seed, request$n_components
    )
}

raw_csr_umap_init <- function(graph, output, n_components, backend,
        seed, n.cores, graph_mode, memory_limit) {
    mode <- massive_umap_graph_mode(graph)
    if (!isTRUE(graph$validated) || !isTRUE(graph$symmetrized) ||
        !isTRUE(graph$storage %in% c("csr", "wide_csr", "reciprocal")) ||
        !isTRUE(mode %in% c("fuzzy", "binary"))) stop(
        "Raw UMAP initialization needs a validated symmetric UMAP CSR graph.",
        call. = FALSE)
    if (!is.null(graph_mode) && !identical(mode, graph_mode)) stop(
        "`graph_mode` does not match the prepared UMAP graph.", call. = FALSE)
    if (!identical(backend %||% "cpu", "cpu")) stop(
        "Raw file-backed UMAP initialization requires CPU.", call. = FALSE)
    dimensions <- validate_n_components(n_components)
    seed <- integer_scalar(seed)
    if (!dimensions %in% c(2L, 3L) || is.na(seed) || seed < 0L) stop(
        "Raw UMAP initialization needs two or three dimensions and a seed.",
        call. = FALSE)
    paths <- c(graph$offsets_path, graph$indices_path, graph$weights_path)
    identity <- massive_checkpoint_validated_graph_identity(graph, paths)
    limit <- massive_memory_bytes(memory_limit)
    output <- massive_float_output(output, 4 * graph$n_vertices * dimensions)
    started <- proc.time()[[3L]]
    built <- massive_spectral_init_stream_cpp(paths[[1L]], paths[[2L]],
        paths[[3L]], graph$n_vertices, output, dimensions, 50L, seed,
        8192L, limit, cpu_workers = resolve_n_cores(n.cores),
        reciprocal = identical(graph$storage, "reciprocal"))
    if (!identical(identity, massive_checkpoint_input_files_identity(paths)))
        stop("UMAP graph changed during spectral initialization.",
            call. = FALSE)
    if (!identical(built$backend_used, "native_cpu_streamed_spectral") ||
        !identical(built$index_dtype, graph$index_dtype) ||
        !identical(built$reciprocal_graph,
            identical(graph$storage, "reciprocal"))) stop(
        "Native UMAP initialization changed its backend or graph ID width.",
        call. = FALSE)
    list(layout = massive_matrix(output, graph$n_vertices, dimensions),
        method = if (built$reciprocal_graph) "streamed_pair_spectral" else
            "streamed_csr_spectral", backend = "cpu", graph_mode = mode,
        spectral_compression = built$reciprocal_graph, resources = built,
        seconds = proc.time()[[3L]] - started)
}

umap_unused_controls <- function(keys) {
    if ("spectral_compression" %in% keys) stop(
        "Remove `spectral_compression`. UMAP now selects graph storage ",
        "automatically. Use umap_init() for an existing spectral archive.",
        call. = FALSE)
    stop("Unused arguments. Use full option names.", call. = FALSE)
}

validate_umap_init_request <- function(x, backend, n_components,
                                        graph_mode, graph_mode_missing) {
    backend <- resolve_embedding_backend(backend)
    n_components <- validate_n_components(n_components)
    supplied <- inherits(x, "fastEmbedR_umap_prepared")
    graph_mode <- match.arg(graph_mode, c("fuzzy", "binary"))
    if (supplied && graph_mode_missing) {
        graph_mode <- x$config$graph_mode %||% graph_mode
    }
    if (supplied &&
        !identical(as.character(x$config$graph_mode), graph_mode)) {
        stop(
            "`graph_mode` does not match the prepared UMAP graph.",
            call. = FALSE
        )
    }
    if (backend == "metal" && !n_components %in% c(2L, 3L)) {
        stop("Native Metal UMAP initialization supports 2D or 3D.",
            call. = FALSE)
    }
    if (backend == "cuda" && !n_components %in% c(2L, 3L)) {
        stop("Native CUDA UMAP initialization supports 2D or 3D.",
            call. = FALSE)
    }
    list(
        backend = backend, n_components = n_components,
        graph_mode = graph_mode, supplied = supplied
    )
}

prepare_umap_init_from_knn <- function(x, distances, backend,
                                        n.cores, graph_mode) {
    timed <- timed_do_call(prepare_umap_knn, list(
        indices = x, distances = distances, backend = backend,
        n.cores = n.cores, graph_mode = graph_mode
    ))
    list(
        prepared = timed$value, knn_elapsed = 0,
        graph_elapsed = unname(timed$time[["elapsed"]])
    )
}

prepare_umap_init_from_data <- function(x, n_neighbors, metric,
                                        backend, n.cores, graph_mode) {
    metric <- resolve_embedding_metric(metric, x)
    if (is.null(n_neighbors)) {
        n_neighbors <- auto_embedding_k(
            nrow(x),
            method = "umap", include_self = FALSE
        )
    }
    knn_timed <- timed_do_call(precompute_knn, list(
        data = x, k = as.integer(n_neighbors), metric = metric,
        backend = backend, n.cores = n.cores
    ))
    knn <- knn_timed$value
    if (fastembedr_is_gpu_knn(knn)) {
        knn <- fastembedr_gpu_knn_to_host(knn)
    }
    graph_timed <- timed_do_call(prepare_umap_knn, list(
        indices = knn, backend = backend, n.cores = n.cores,
        graph_mode = graph_mode
    ))
    list(
        prepared = graph_timed$value,
        knn_elapsed = unname(knn_timed$time[["elapsed"]]),
        graph_elapsed = unname(graph_timed$time[["elapsed"]])
    )
}

prepare_umap_init_graph <- function(x, distances, n_neighbors, metric,
                                    backend, n.cores, graph_mode) {
    if (inherits(x, "fastEmbedR_umap_prepared")) {
        if (!is.null(distances)) {
            stop(
                "Do not pass `distances` with a prepared UMAP object.",
                call. = FALSE
            )
        }
        return(list(
            prepared = x, knn_elapsed = 0, graph_elapsed = 0
        ))
    }
    if (!is.null(distances) || is_knn_input(x)) {
        return(prepare_umap_init_from_knn(
            x, distances, backend, n.cores, graph_mode
        ))
    }
    prepare_umap_init_from_data(
        x, n_neighbors, metric, backend, n.cores, graph_mode
    )
}

configure_umap_init <- function(cfg, request, n.cores) {
    cfg$backend <- request$backend
    cfg$graph_mode <- request$graph_mode
    cfg$initialization_n_components <- request$n_components
    apply_umap_thread_override(cfg, n.cores %||% cfg$n_threads)
}

native_umap_initialization <- function(prepared, cfg, seed, n_components) {
    knn <- prepared$knn
    materialized <- materialize_knn_range(
        knn$indices, knn$distances, knn$col_start, knn$n_neighbors
    )
    distances <- if (is_float32_matrix(materialized$distances)) {
        matrix(
            as.numeric(materialized$distances),
            nrow = nrow(materialized$indices),
            ncol = ncol(materialized$indices)
        )
    } else {
        materialized$distances
    }
    result <- spectral_knn_init(
        materialized$indices, distances,
        n_components = n_components,
        min_dist = cfg$min_dist, spectral_n_iter = cfg$spectral_n_iter,
        seed = seed, backend = cfg$backend, n_threads = cfg$n_threads
    )
    scale_embedding_sdev_r(result, cfg$init_scale)
}

compute_umap_initialization <- function(prepared, cfg, seed) {
    timed <- system.time({
        native <- cfg$backend == "metal" &&
            identical(cfg$graph_mode, "fuzzy") &&
            !isTRUE(prepared$graph$metal_compact_resident)
        layout <- if (native) {
            native_umap_initialization(
                prepared, cfg, seed, cfg$initialization_n_components %||% 2L
            )
        } else {
            umap_init_from_csr_graph(
                prepared$graph,
                n_components = cfg$initialization_n_components %||% 2L,
                cfg = cfg, seed = seed, verbose = FALSE
            )
        }
    })
    list(layout = layout, time = timed)
}

validate_umap_initialization <- function(layout, prepared, n_components) {
    expected <- c(
        nrow(prepared$knn$indices), as.integer(n_components)
    )
    finite <- if (is_float32_matrix(layout)) {
        float32_all_finite_cpp(layout)
    } else {
        is.matrix(layout) && all(is.finite(layout))
    }
    if (!identical(dim(layout), expected) || !finite) {
        stop("UMAP initialization produced an invalid layout.", call. = FALSE)
    }
    invisible(TRUE)
}

assemble_umap_initialization <- function(graph, initialized, cfg,
                                            seed, n_components) {
    cfg$initialization_n_components <- as.integer(n_components)
    cfg$init_backend <- attr(initialized$layout, "backend") %||% "cpu"
    cfg <- record_cuda_spectral(cfg, attr(initialized$layout, "cuda_spectral"))
    cfg$initialization_reusable <- TRUE
    cfg$initialization_seed <- as.integer(seed)
    attr(initialized$layout, "fastEmbedR_config") <- public_core_config(cfg)
    graph$prepared$initialization <- initialized$layout
    graph$prepared$initialization_parameters <- cfg
    elapsed <- unname(initialized$time[["elapsed"]])
    out <- list(
        layout = initialized$layout, prepared = graph$prepared,
        parameters = public_core_config(cfg),
        timings = data.frame(
            stage = c("knn", "graph", "initialization", "total"),
            elapsed_sec = c(
                graph$knn_elapsed, graph$graph_elapsed, elapsed,
                graph$knn_elapsed + graph$graph_elapsed + elapsed
            ),
            stringsAsFactors = FALSE
        )
    )
    class(out) <- c("fastEmbedR_umap_initialization", "list")
    out
}
#' Print a reusable UMAP initialization
#'
#' @param x A `fastEmbedR_umap_initialization` object.
#' @param ... Unused.
#' @return `x`, invisibly.
#' @export
print.fastEmbedR_umap_initialization <- function(x, ...) {
    cat("<fastEmbedR_umap_initialization>\n")
    cat("  observations: ", nrow(x$layout), "\n", sep = "")
    cat("  components:   ", ncol(x$layout), "\n", sep = "")
    cat("  graph mode:   ", x$parameters$graph_mode, "\n", sep = "")
    cat("  init backend: ", x$parameters$init_backend, "\n", sep = "")
    total <- x$timings$elapsed_sec[x$timings$stage == "total"]
    if (length(total) && is.finite(total)) {
        cat("  elapsed:      ", format(round(total, 3L), nsmall = 3L), " s\n",
            sep = ""
        )
    }
    invisible(x)
}

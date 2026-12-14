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
#'   when `spectral_compression = TRUE`.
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
#' @param output Fresh .f32 path for compressed file-backed initialization.
#'   Leave `NULL` for resident initialization.
#' @param memory_limit RAM and optional VRAM budget for compressed spectral
#'   initialization. Leave at its default for resident initialization.
#' @param spectral_compression Logical scalar. Defaults to `FALSE`.
#'   `TRUE` uses an authenticated A2 archive for CUDA fuzzy spectral
#'   initialization in two or three dimensions. Use `backend = "cuda"` and
#'   supply a new `output` path. This route reads only the archive. Supply
#'   no KNN or metric controls.
#'
#' @details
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
#' For a file-backed fit on a separate worker, verify and transfer the
#' start using its `layout_sha256`. Stage the exact raw fuzzy CSR whose
#' digests are reported in `resources$ordered_graph_csr_sha256`. Pass the
#' CSR descriptor as `data` and the start's `layout` as `init` to [umap()]
#' with `storage = "file_backed"`. After transfer, reopen the verified FP32
#' start using [massive_matrix()].
#'
#' @return For a resident fit, a `fastEmbedR_umap_initialization` with
#'   `layout`, `prepared`, resolved `parameters`, and timings. Pass that
#'   object to [umap_knn()]. A compressed fit returns a list with the
#'   file-backed `layout`, backend, graph and layout digests, native work
#'   in `resources`, and timings. Reuse its layout with a file-backed
#'   [umap()] fit.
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
                        output = NULL, memory_limit = "available",
                        spectral_compression = FALSE) {
    if (validate_umap_spectral_compression(spectral_compression, ...length())) {
        if (!is.null(distances) || !is.null(n_neighbors) || !missing(metric))
            stop("A spectral archive takes no KNN or metric arguments.",
                call. = FALSE)
        plan <- ordered_spectral_plan(n_components, backend, seed, n.cores,
            graph_mode, memory_limit)
        return(ordered_spectral_solve(x, ordered_spectral_manifest(x),
            output, plan))
    }
    if (!is.null(output) || !identical(memory_limit, "available")) stop(
        "File-backed `umap_init()` is unavailable in this build.",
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

validate_umap_spectral_compression <- function(value, unused) {
    if (unused) stop("Unused arguments. Use full option names.",
        call. = FALSE)
    if (!is.logical(value) || length(value) != 1L ||
        !is.null(dim(value)) || is.na(value)) stop(
        "`spectral_compression` must be a single TRUE or FALSE.",
        call. = FALSE)
    value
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

configure_umap_init_threads <- function(cfg, n.cores) {
    if (is.null(n.cores)) {
        cfg$n.cores_requested <- cfg$n_threads
        cfg$n.cores_effective <- cfg$n_threads
        return(cfg)
    }
    requested <- integer_scalar(n.cores)
    if (length(requested) != 1L || is.na(requested) || requested < 1L) {
        stop("`n.cores` must be NULL or a positive integer.", call. = FALSE)
    }
    cfg$n.cores_requested <- as.integer(requested)
    cfg$n_threads <- max(1L, min(32L, requested))
    cfg$n.cores_effective <- cfg$n_threads
    cfg
}

configure_umap_init <- function(cfg, request, n.cores) {
    cfg$backend <- request$backend
    cfg$graph_mode <- request$graph_mode
    cfg$initialization_n_components <- request$n_components
    configure_umap_init_threads(cfg, n.cores)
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
        native <- cfg$backend %in% c("cuda", "metal") &&
            identical(cfg$graph_mode, "fuzzy") &&
            !(cfg$backend == "metal" &&
                isTRUE(prepared$graph$metal_compact_resident))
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

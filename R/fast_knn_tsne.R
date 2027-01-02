# Public KNN-input and one-call t-SNE interfaces.

#' Run native interpolation-based t-SNE from precomputed KNN
#'
#' `tsne_knn()` is the direct KNN-input entry point for the native
#' interpolation-based optimizer. It accepts either a list containing KNN
#' `indices`
#' and `distances` or separate KNN index and distance matrices. The supplied
#' neighbors are used directly: this function performs no neighbor search or
#' input scaling. PCA is computed only when `init_data` is supplied and
#' `Y_init` is absent.
#' The optimizer follows the sparse-affinity and interpolation-based t-SNE
#' literature while using fastEmbedR's own R API and native kernels.
#'
#' @param indices A list containing KNN `indices` and `distances`, or an integer
#'   KNN index matrix. For a zero-based KNN list, set `index_base = 0L`
#'   so the first vertex need not occur among the neighbors. Without a
#'   marker, IDs are one-based unless a zero occurs.
#' @param distances Numeric KNN distance matrix matching `indices`. Leave
#'   `NULL` when `indices` is a KNN list.
#' @param n_neighbors Optional number of non-self neighbor columns to use from
#'   the supplied KNN graph. This lets you compute a wide KNN once and reuse
#'   its first columns. If omitted, the compact affinity policy uses
#'   `ceiling(perplexity)` columns. A wider value such as
#'   `ceiling(3 * perplexity)` is an explicit affinity-model control.
#' @param perplexity t-SNE perplexity. If `NULL`, the optimizer chooses a safe
#'   value from the supplied KNN width and sample size.
#' @param init_data Optional original high-dimensional data matrix used only to
#'   compute PCA initialization for KNN-input runs. It is not used for neighbor
#'   search or optimization.
#' @inheritParams tsne
#' @param backend Optimizer backend: `"cpu"`, `"cuda"`, or `"metal"`. This
#'   selects affinity construction and layout optimization only; it does not
#'   trigger a nearest-neighbor search. Host KNN matrices can be consumed by
#'   any compiled backend. A CUDA-resident KNN object can be consumed directly
#'   only by the CUDA backend. Coordinated CUDA fits materialize KNN in
#'   host RAM. Unavailable GPU requests fail without CPU fallback.
#' @param n.cores Number of CPU cores used for CPU affinity construction and
#'   t-SNE optimization. `NULL` uses the package t-SNE thread option, which
#'   defaults to four. No KNN search is performed. Coordinated CUDA fits
#'   use this count for host sparse-affinity construction.
#' @param devices Optional distinct CUDA device indices, starting at zero.
#'   The first selected GPU runs CUDA PCA. A single GPU must own any
#'   supplied device graph. Multiple GPUs use NCCL and a host graph.
#'   In 2D, each GPU stores a shard of the graph during optimization.
#' @param ... Additional low-level optimizer controls, including `theta` and
#'   `min_gain`.
#' @return An embedding matrix with settings stored in
#'   `attr(layout, "fastEmbedR_config")`. Float32 KNN distances, including a
#'   CUDA-resident KNN object, produce a `float::float32` layout; host double
#'   distances produce a standard R double matrix. Native optimization uses
#'   float32 in both cases. The returned type is recorded in
#'   `attr(layout, "precision")` and the configuration's `output_precision`.
#' @examples
#' x <- scale(as.matrix(iris[, 1:4]))
#' d <- as.matrix(stats::dist(x))
#' diag(d) <- Inf
#' k <- 15L
#' idx <- t(apply(d, 1L, order))[, seq_len(k), drop = FALSE]
#' dst <- matrix(d[cbind(rep(seq_len(nrow(d)), each = k), as.vector(t(idx)))],
#'     nrow = nrow(d), byrow = TRUE
#' )
#' layout <- tsne_knn(idx, dst,
#'     init_data = x, perplexity = 5,
#'     early_exaggeration_iter = 5, n_iter = 10
#' )
#' @name tsne_knn
NULL

validate_gpu_tsne_knn <- function(info, n_neighbors, perplexity) {
    if (isTRUE(info$has_self)) {
        stop(
            "CUDA GPU-resident t-SNE requires non-self KNN. Provide a ",
            "native fastEmbedR GPU KNN object with non-self neighbors.",
            call. = FALSE
        )
    }
    policy <- opentsne_neighbor_policy(info$n, perplexity, info$k)
    n_neighbors <- n_neighbors %||% policy$n_neighbors
    n_neighbors <- integer_scalar(n_neighbors)
    invalid <- is.na(n_neighbors) || n_neighbors < 1L ||
        n_neighbors > info$k || n_neighbors >= info$n
    if (invalid) {
        stop(
            "`n_neighbors` must be a positive integer available in the ",
            "GPU KNN object.",
            call. = FALSE
        )
    }
    perplexity <- perplexity %||%
        min(policy$perplexity, n_neighbors)
    validate_tsne_support_width(n_neighbors, perplexity)
    list(n_neighbors = n_neighbors, perplexity = perplexity)
}

validate_tsne_support_width <- function(n_neighbors, perplexity) {
    required <- opentsne_support_width(perplexity)
    width <- integer_scalar(n_neighbors)
    if (is.na(width) || width < required) {
        stop(
            "`n_neighbors` must be a positive integer of at least ",
            required, " for this perplexity.",
            call. = FALSE
        )
    }
    invisible(width)
}

with_tsne_devices <- function(settings, n, fit) {
    if (is.null(settings$devices)) return(fit(settings))
    settings$devices <- massive_validate_devices(
        settings$devices, settings$backend, n)
    previous <- massive_cuda_device_cpp()
    on.exit(massive_cuda_select_cpp(previous), add = TRUE)
    massive_cuda_select_cpp(settings$devices[[1L]])
    fit(settings)
}

dispatch_gpu_tsne_knn <- function(indices, init_data, settings, extra) {
    info <- fastembedr_gpu_knn_info(indices)
    owner <- indices[["device"]]
    settings$devices <- settings$devices %||% owner
    with_tsne_devices(settings, info$n, function(cfg) {
        if (length(cfg$devices) == 1L && !is.null(owner) &&
            !isTRUE(cfg$devices == owner)) stop(
            "The supplied KNN belongs to a different CUDA device.",
            call. = FALSE)
        run_gpu_tsne_knn(indices, init_data, cfg, extra, info)
    })
}

run_gpu_tsne_knn <- function(indices, init_data, settings, extra, info) {
    if (length(settings$devices) > 1L) {
        host <- fastembedr_gpu_knn_to_host(indices)
        resolved <- resolve_host_tsne_knn(host, NULL,
            settings$n_neighbors, settings$perplexity, settings$backend,
            settings$devices, settings$n_components, settings$n_threads)
        return(run_host_tsne_knn(resolved, init_data, settings, extra))
    }
    policy <- validate_gpu_tsne_knn(
        info, settings$n_neighbors, settings$perplexity
    )
    Y_init <- resolve_opentsne_y_init(
        settings$Y_init, info$n, settings$n_components
    )
    cuda_init_data <- NULL
    if (is.null(Y_init) && !is.null(init_data)) {
        # Only the matrix workflow can establish that these are the
        # same features. Saved graphs may have a different PCA input.
        if (!isTRUE(attr(indices, "fastEmbedR_same_pca_data")))
            indices$pca_data_compatible <- FALSE
        cuda_init_data <- opentsne_pca_input_matrix(init_data)
        if (nrow(cuda_init_data) != info$n) {
            stop("`init_data` must have one row per GPU KNN row.",
                call. = FALSE
            )
        }
    }
    args <- c(list(
        indices = NULL, distances = NULL,
        n_components = settings$n_components,
        perplexity = policy$perplexity, Y_init = Y_init,
        seed = settings$seed, verbose = settings$verbose,
        backend = settings$backend, n_threads = settings$n_threads,
        devices = settings$devices, gpu_knn = indices, gpu_n = info$n,
        gpu_k = policy$n_neighbors,
        cuda_init_data = cuda_init_data, input_backend = info$input_backend
    ), settings$optimizer, extra)
    layout <- do.call(fast_knn_opentsne_materialized, args)
    annotate_opentsne_affinity_support(
        layout, policy$n_neighbors, policy$perplexity
    )
}

resolve_host_tsne_knn <- function(
    indices, distances, n_neighbors, perplexity, backend, devices = NULL,
    n_components = NULL, n_threads = NULL
) {
    if (inherits(indices, "fastEmbedR_tsne_prepared")) {
        if (!is.null(distances)) {
            stop(
                "Do not pass `distances` with a prepared t-SNE object.",
                call. = FALSE
            )
        }
        if (!is.null(n_neighbors)) {
            width <- integer_scalar(n_neighbors)
            if (is.na(width) || width != indices$n_neighbors) stop(
                "A prepared t-SNE KNN cannot change its affinity width.",
                call. = FALSE)
        }
        return(list(
            knn = indices$knn, supplied_float = indices$supplied_float,
            perplexity = perplexity %||% indices$perplexity,
            n_neighbors = n_neighbors %||% indices$n_neighbors
        ))
    }
    raw <- coerce_knn_input(indices, distances, n_threads = n_threads)
    policy <- opentsne_neighbor_policy(
        nrow(raw$indices), perplexity, raw$n_neighbors
    )
    n_neighbors <- n_neighbors %||% policy$n_neighbors
    list(
        knn = select_opentsne_knn(
            raw, n_neighbors, backend, devices, n_components
        ),
        perplexity = perplexity %||%
            min(policy$perplexity, n_neighbors),
        n_neighbors = n_neighbors
    )
}

run_host_tsne_knn <- function(resolved, init_data, settings, extra,
        corrections = NULL) {
    knn <- resolved$knn
    validate_tsne_support_width(knn$n_neighbors, resolved$perplexity)
    Y_init <- resolve_opentsne_y_init(
        settings$Y_init, knn$n, settings$n_components
    )
    if (is.null(Y_init) && !is.null(init_data)) {
        init_backend <- if (settings$backend %in% c("metal", "cuda")) {
            settings$backend
        } else {
            "cpu"
        }
        Y_init <- make_opentsne_pca_init_from_data(
            init_data, knn$n, settings$n_components, settings$seed,
            init_backend, settings$n_threads
        )
    }
    args <- c(list(
        indices = knn$indices, distances = knn$distances,
        n_components = settings$n_components,
        perplexity = resolved$perplexity, Y_init = Y_init,
        seed = settings$seed, verbose = settings$verbose,
        backend = settings$backend, n_threads = settings$n_threads,
        devices = settings$devices,
        supplied_float = isTRUE(resolved$supplied_float),
        neighbor_corrections = corrections, cuda_team = settings$cuda_team,
        input_had_self = knn$has_self, input_backend = knn$input_backend
    ), settings$optimizer, extra)
    layout <- do.call(fast_knn_opentsne_materialized, args)
    if (isTRUE(resolved$supplied_float))
        attr(layout, "fastEmbedR_config")$prepared_knn <- TRUE
    annotate_opentsne_affinity_support(
        layout, knn$n_neighbors, resolved$perplexity
    )
}

#' @rdname tsne_knn
#' @export
#' @keywords internal
tsne_knn <- function(
    indices, distances = NULL, n_neighbors = NULL, perplexity = NULL,
    n_components = 2L,
    init_data = NULL, Y_init = NULL, seed = 4L, verbose = FALSE,
    backend = NULL, n.cores = NULL, learning_rate = "auto",
    early_exaggeration_iter = NULL, early_exaggeration = "auto",
    n_iter = NULL, exaggeration = NULL, initial_momentum = 0.8,
    final_momentum = 0.8, max_step_norm = "auto",
    negative_gradient_method = "auto", record_costs = FALSE,
    auto_config = TRUE, devices = NULL, ...
) {
    extra <- list(...)
    if ("affinity_support" %in% names(extra)) {
        stop(
            "`affinity_support` is not configurable; set ",
            "`n_neighbors` for an explicit support width.",
            call. = FALSE
        )
    }
    backend <- resolve_embedding_backend(backend)
    settings <- list(
        n_neighbors = n_neighbors, perplexity = perplexity,
        n_components = validate_opentsne_n_components(n_components),
        Y_init = Y_init, seed = seed, verbose = verbose, backend = backend,
        n_threads = n.cores, devices = devices,
        optimizer = list(
            learning_rate = learning_rate,
            early_exaggeration_iter = early_exaggeration_iter,
            early_exaggeration = early_exaggeration, n_iter = n_iter,
            exaggeration = exaggeration, initial_momentum = initial_momentum,
            final_momentum = final_momentum, max_step_norm = max_step_norm,
            negative_gradient_method = negative_gradient_method,
            record_costs = record_costs, auto_config = auto_config
        )
    )
    if (fastembedr_is_gpu_knn(indices) && backend == "cuda") {
        if (!is.null(distances)) stop(
            "Do not pass `distances` with a GPU-resident KNN object.",
            call. = FALSE)
        return(dispatch_gpu_tsne_knn(fastembedr_as_gpu_knn(indices),
            init_data, settings, extra))
    }
    resolved <- resolve_host_tsne_knn(indices, distances, n_neighbors,
        perplexity, backend, devices, settings$n_components, settings$n_threads)
    with_tsne_devices(settings, resolved$knn$n, function(cfg)
        run_host_tsne_knn(resolved, init_data, cfg, extra))
}

tsne_knn_call_args <- function(data, settings, overrides, extra) {
    args <- c(list(
        indices = data,
        n_neighbors = settings$affinity_k,
        n_components = settings$n_components,
        perplexity = settings$perplexity,
        init_data = settings$init_data,
        Y_init = settings$Y_init,
        seed = settings$seed,
        verbose = settings$verbose,
        backend = settings$backend,
        n.cores = settings$n_threads,
        devices = settings$devices
    ), settings$optimizer)
    args <- utils::modifyList(args, overrides)
    c(args, extra)
}

zero_tsne_timings <- function(embedding_time) {
    zero <- embedding_time
    zero[] <- 0
    rbind(preprocess = zero, knn = zero, embedding = embedding_time)
}

new_tsne_embedding <- function(
    layout, metrics, parameters, timings, knn = NULL,
    knn_with_self = NULL, preprocess = list(), diagnostics = list()
) {
    out <- list(
        layout = layout,
        labels = NULL,
        method = "tsne",
        metrics = metrics,
        parameters = parameters,
        timings = timings,
        knn = knn,
        knn_with_self = knn_with_self,
        preprocess = preprocess,
        diagnostics = diagnostics
    )
    class(out) <- "fastEmbedR_embedding"
    out
}

tsne_runtime_metrics <- function(layout, n, p, timings, n_neighbors) {
    cfg <- attr(layout, "fastEmbedR_config")
    data.frame(
        method = "tsne",
        n = n,
        p = p,
        n_neighbors = n_neighbors,
        perplexity = cfg$perplexity,
        elapsed = sum(timings[, "elapsed"]),
        preprocess_elapsed = timings["preprocess", "elapsed"],
        knn_elapsed = timings["knn", "elapsed"],
        embedding_elapsed = timings["embedding", "elapsed"],
        stringsAsFactors = FALSE
    )
}

run_gpu_input_tsne <- function(data, nn, settings, extra) {
    if (!is.null(nn)) {
        stop("When `data` is a GPU KNN object, do not also pass `nn`.",
            call. = FALSE
        )
    }
    data <- fastembedr_as_gpu_knn(data)
    result <- timed_do_call(
        tsne_knn,
        tsne_knn_call_args(data, settings, list(), extra)
    )
    layout <- result$value
    cfg <- attr(layout, "fastEmbedR_config")
    info <- fastembedr_gpu_knn_info(data)
    timings <- zero_tsne_timings(result$time)
    init_label <- if (is.null(settings$Y_init) &&
        is.null(settings$init_data)) {
        "none_precomputed_gpu_knn_cuda_random_init"
    } else {
        "none_precomputed_gpu_knn"
    }
    params <- c(list(
        method = "tsne", input = "gpu_resident_knn", n = nrow(layout),
        p = NA_integer_, n_neighbors = cfg$n_neighbors %||% info$k,
        k = cfg$n_neighbors %||% info$k,
        n_components = settings$n_components, seed = as.integer(settings$seed),
        nn_backend = info$input_backend, keep_knn = settings$keep_knn
    ), cfg, list(preprocess = init_label))
    metrics <- tsne_runtime_metrics(
        layout, nrow(layout), NA_integer_, timings,
        cfg$n_neighbors %||% info$k
    )
    new_tsne_embedding(
        layout, metrics, params, timings,
        knn = if (settings$keep_knn) data else NULL,
        preprocess = list(input = init_label)
    )
}

prepare_tsne_knn_input_run <- function(data, nn, settings) {
    if (!is.null(nn)) {
        stop("When `data` is a KNN object, do not also pass `nn`.",
            call. = FALSE
        )
    }
    full <- coerce_knn_input(data, n_threads = settings$n_threads)
    policy <- opentsne_neighbor_policy(nrow(full$indices), settings$perplexity,
        full$n_neighbors, settings$affinity_k)
    knn <- select_opentsne_knn(
        full, policy$n_neighbors, settings$backend, settings$devices,
        settings$n_components
    )
    # tsne_knn() initializes once, after selecting the requested GPU.
    list(knn = knn, perplexity = policy$perplexity)
}

run_knn_input_tsne <- function(data, nn, settings, extra) {
    prepared <- prepare_tsne_knn_input_run(data, nn, settings)
    prepared$n_neighbors <- prepared$knn$n_neighbors
    provenance <- fastembedr_knn_provenance(data)
    provenance$neighbor_repair <- selected_neighbor_repair(data,
        prepared$knn$n, prepared$n_neighbors, prepared$knn$has_self)
    class(prepared) <- c("fastEmbedR_tsne_prepared", "list")
    overrides <- list(n_neighbors = prepared$n_neighbors,
        perplexity = prepared$perplexity)
    result <- timed_do_call(
        tsne_knn,
        tsne_knn_call_args(prepared, settings, overrides, extra)
    )
    layout <- result$value
    cfg <- attr(layout, "fastEmbedR_config")
    timings <- zero_tsne_timings(result$time)
    backend <- prepared$knn$input_backend %||% "supplied"
    if (is.na(backend)) backend <- "supplied"
    params <- c(list(
        method = "tsne", input = "knn", n = prepared$knn$n,
        p = NA_integer_, n_neighbors = prepared$knn$n_neighbors,
        k = prepared$knn$n_neighbors + 1L,
        n_components = settings$n_components, seed = as.integer(settings$seed),
        nn_backend = backend, keep_knn = settings$keep_knn
    ), cfg, list(
        preprocess = "none_precomputed_knn",
        knn_input_provenance = provenance
    ))
    kept <- NULL
    if (settings$keep_knn) {
        kept <- prepared$knn[c("indices", "distances")]
        kept$neighbor_repair <- provenance$neighbor_repair
    }
    metrics <- tsne_runtime_metrics(
        layout, prepared$knn$n, NA_integer_, timings,
        prepared$knn$n_neighbors
    )
    diagnostics <- list(
        metal_trace = attr(layout, "metal_trace"),
        metal_stage_timing = attr(layout, "metal_stage_timing")
    )
    new_tsne_embedding(
        layout, metrics, params, timings, kept, NULL,
        list(input = "precomputed_knn"), diagnostics
    )
}

summarize_tsne_gpu_knn <- function(knn, n, n_neighbors) {
    info <- fastembedr_gpu_knn_info(knn)
    incompatible <- info$n != n || info$k < n_neighbors ||
        isTRUE(info$has_self)
    if (incompatible) {
        stop("GPU-resident KNN output is incompatible with t-SNE input.",
            call. = FALSE
        )
    }
    list(
        indices = NULL, distances = NULL,
        n_neighbors = as.integer(n_neighbors), has_self = FALSE,
        knn_with_self = NULL, nn_backend = info$input_backend
    )
}

compute_tsne_matrix_knn <- function(
    x, nn, n, n_neighbors, backend, metric, n_threads, keep_knn,
    retain_cuda_data, devices = NULL, target_recall = NULL,
    repair_neighbors = FALSE, pending = NULL
) {
    engine <- "supplied"
    if (is.null(nn)) {
        policy <- fastembedr_embedding_nn_policy(
            backend, n = n, p = ncol(x),
            target_recall = target_recall, k = n_neighbors, metric = metric,
            allow_cuda_profile = is.null(devices), cuda_devices = devices)
        if (identical(policy$backend, "cuda")) {
            nn <- run_faissr_cuda_embedding_knn(
                x, n_neighbors, policy$method, metric,
                fastembedr_knn_output_type(x, policy$backend),
                policy$target_recall, devices,
                prefer_resident = TRUE,
                retain_data = retain_cuda_data,
                cagra_profile = policy$selection$cuda_cagra_profile,
                n_threads = n_threads
            )
            engine <- nn$backend_used
        } else {
            engine <- fastembedr_nn_policy_engine(
                policy, keep_gpu = FALSE, metric = metric
            )
            nn <- fastembedr_nn_without_self(
                x, k = n_neighbors, backend = policy$backend,
                method = policy$method, metric = metric,
                output = fastembedr_knn_output_type(x, policy$backend),
                n_threads = n_threads, tuning = policy$tuning,
                target_recall = policy$target_recall
            )
        }
    }
    if (fastembedr_is_gpu_knn(nn)) {
        nn <- fastembedr_as_gpu_knn(nn)
        result <- summarize_tsne_gpu_knn(nn, n, n_neighbors)
        return(list(result = result, input = nn, engine = engine))
    }
    host_tsne_matrix_knn(x, nn, n, n_neighbors, keep_knn, engine,
        n_threads, repair_neighbors, pending)
}

host_tsne_matrix_knn <- function(x, nn, n, n_neighbors, keep_knn, engine,
        n_threads, repair_neighbors, pending = NULL) {
    nn <- canonical_knn_list(nn)
    result <- normalize_supplied_knn(nn, n, n_neighbors,
        keep_self = keep_knn, n_threads = resolve_n_cores(n_threads),
        pending = pending)
    result$nn_backend <- nn$backend_used %||% attr(nn, "backend") %||%
        "supplied"
    nn$neighbor_repair <- selected_neighbor_repair(nn, n, n_neighbors,
        result$has_self)
    attr(nn, "neighbor_repair") <- NULL
    graph_metric <- nn$metric %||% attr(nn, "metric") %||% "euclidean"
    index_base <- nn$index_base %||% attr(nn, "index_base")
    if (repair_neighbors && n_neighbors > 2L && !result$has_self &&
        identical(graph_metric, "euclidean") &&
        (isTRUE(index_base == 1L) || (is.null(index_base) &&
            identical(knn_index_base(result$indices, n), "one")))) {
        fields <- c("indices", "distances")
        candidate <- nn
        candidate[fields] <- result[fields]
        candidate$k <- n_neighbors
        fixed <- repair_embedding_neighbors_if_available(x, candidate, 2L,
            memory_limit = fastembedr_memory_option(), n.cores = n_threads,
            pending = pending)
        if (isTRUE(fixed$neighbor_repair$changed_rows > 0L)) {
            result[fields] <- fixed[fields]
            nn <- fixed
        } else if (!is.null(fixed$neighbor_repair$skip_reason)) {
            nn$neighbor_repair <- fixed$neighbor_repair
        }
    }
    list(result = result, input = nn, engine = engine)
}

# normalize_supplied_knn() has scanned this whole float32 graph. Use the
# same prepared view as a direct KNN fit, including any repaired rows.
# Reshaped and weighted inputs still use the general normalization path.
tsne_matrix_fit_input <- function(state, settings) {
    graph <- state$result
    k <- graph$n_neighbors
    raw <- state$input
    if (!identical(state$engine, "supplied") &&
        is.null(settings$init_data) && isTRUE(raw$pca_data_compatible))
        attr(raw, "fastEmbedR_same_pca_data") <- TRUE
    if (!identical(state$engine, "supplied") || is.null(graph$indices) ||
        !identical(settings$backend, "cuda") || settings$n_components != 2L ||
        !tsne_repair_devices(settings$devices) || k != 30L ||
        settings$perplexity != k || graph$has_self ||
        !is.matrix(raw$indices) || !is.integer(raw$indices) ||
        ncol(raw$indices) != k || !is_float32_matrix(graph$distances)) {
        return(raw)
    }
    graph$col_start <- 0L
    graph$materialized <- FALSE
    graph$distance_type <- "float32"
    graph$input_backend <- attr(raw, "backend") %||% NA_character_
    selected <- select_opentsne_knn(graph, k, settings$backend,
        settings$devices, settings$n_components)
    structure(list(knn = selected, n_neighbors = k,
        perplexity = settings$perplexity, supplied_float = TRUE),
        class = c("fastEmbedR_tsne_prepared", "list"))
}

prepare_tsne_matrix_init <- function(x, knn_input, settings, n,
        anchors = NULL) {
    Y_init <- resolve_opentsne_y_init(
        settings$Y_init, n, settings$n_components
    )
    info <- list(method = "user", backend = NA_character_)
    cuda_data <- NULL
    if (!is.null(Y_init)) {
        return(list(Y_init = Y_init, info = info, cuda_data = cuda_data))
    }
    source <- settings$init_data %||% x
    if (settings$backend == "cuda" && fastembedr_is_gpu_knn(knn_input)) {
        cuda_data <- opentsne_pca_input_matrix(source)
        if (nrow(cuda_data) != n) {
            stop("`init_data` must have one row per input row.", call. = FALSE)
        }
        info$method <- "pca_cuda_auto_device"
        info$backend <- "cuda_native_pca_device"
        return(list(Y_init = NULL, info = info, cuda_data = cuda_data))
    }
    init_backend <- if (settings$backend %in% c("metal", "cuda")) {
        settings$backend
    } else {
        "cpu"
    }
    Y_init <- if (is.null(anchors)) {
        make_opentsne_pca_init_from_data(
            source, n, settings$n_components, settings$seed,
            init_backend, settings$n_threads
        )
    } else {
        make_cuda_opentsne_pca_init(x, settings$n_components, settings$seed,
            anchors)
    }
    info$method <- attr(Y_init, "fastEmbedR_init_method") %||% "pca"
    info$backend <- attr(Y_init, "fastEmbedR_init_backend") %||% init_backend
    list(Y_init = Y_init, info = info, cuda_data = cuda_data)
}

validate_tsne_dots <- function(extra) {
    if ("init" %in% names(extra)) {
        stop(
            "`init` is not an argument of `tsne()`; use `Y_init` or ",
            "`init_data` for PCA initialization.",
            call. = FALSE
        )
    }
    if ("n_neighbors" %in% names(extra)) {
        stop(
            "`n_neighbors` is not an argument of `tsne()`; use ",
            "`affinity_k` for the affinity width.",
            call. = FALSE
        )
    }
    if ("affinity_support" %in% names(extra)) {
        stop(
            "`affinity_support` is not configurable; use `affinity_k`.",
            call. = FALSE
        )
    }
    invisible(extra)
}

validate_tsne_resident_devices <- function(devices, backend) {
    if (!is.null(devices) && backend != "cuda")
        stop("Resident `devices` requires CUDA t-SNE.",
            call. = FALSE)
}

tsne_optimizer_settings <- function(
    learning_rate, early_exaggeration_iter, early_exaggeration,
    n_iter, exaggeration, initial_momentum, final_momentum,
    max_step_norm, negative_gradient_method, record_costs, auto_config
) {
    list(
        learning_rate = learning_rate,
        early_exaggeration_iter = early_exaggeration_iter,
        early_exaggeration = early_exaggeration, n_iter = n_iter,
        exaggeration = exaggeration, initial_momentum = initial_momentum,
        final_momentum = final_momentum, max_step_norm = max_step_norm,
        negative_gradient_method = negative_gradient_method,
        record_costs = record_costs, auto_config = auto_config
    )
}

new_tsne_settings <- function(
    perplexity, n_components, init_data, Y_init, standardize, pca_dims,
    metric, seed, backend, keep_knn, verbose, n.cores, optimizer,
    devices = NULL, affinity_k = NULL, target_recall = NULL
) {
    list(
        perplexity = perplexity, affinity_k = affinity_k,
        n_components = validate_opentsne_n_components(n_components),
        init_data = init_data, Y_init = Y_init,
        standardize = standardize, pca_dims = pca_dims, metric = metric,
        seed = seed, backend = backend, keep_knn = isTRUE(keep_knn),
        devices = devices, target_recall = target_recall,
        verbose = verbose, n_threads = n.cores, optimizer = optimizer
    )
}

tsne_matrix_metrics <- function(layout, x, knn, timings) {
    cfg <- attr(layout, "fastEmbedR_config")
    data.frame(
        method = "tsne", n = nrow(x), p = ncol(x),
        n_neighbors = knn$n_neighbors, perplexity = cfg$perplexity,
        elapsed = sum(timings[, "elapsed"]),
        preprocess_elapsed = timings["preprocess", "elapsed"],
        knn_elapsed = timings["knn", "elapsed"],
        initialization_elapsed = timings["initialization", "elapsed"],
        embedding_elapsed = timings["embedding", "elapsed"],
        stringsAsFactors = FALSE
    )
}

assemble_matrix_tsne <- function(
    layout, prepared, knn_state, init_state, settings, timings, metric
) {
    x <- prepared$data
    knn <- knn_state$result
    cfg <- attr(layout, "fastEmbedR_config")
    params <- c(list(
        method = "tsne", n = nrow(x), p = ncol(x),
        n_neighbors = knn$n_neighbors, k = knn$n_neighbors + 1L,
        n_components = settings$n_components,
        seed = as.integer(settings$seed), nn_backend = knn$nn_backend,
        nn_engine = knn_state$engine, metric = metric,
        keep_knn = settings$keep_knn,
        target_recall = if (identical(knn_state$engine, "supplied")) {
            NA_real_
        } else settings$target_recall
    ), cfg, prepared$preprocess, list(
        init = init_state$info$method,
        init_backend = init_state$info$backend
    ), if (identical(knn_state$engine, "supplied")) {
        list(knn_input_provenance =
            fastembedr_knn_provenance(knn_state$input))
    } else list())
    kept <- if (settings$keep_knn) {
        if (fastembedr_is_gpu_knn(knn_state$input)) {
            knn_state$input
        } else {
            knn[c("indices", "distances")]
        }
    } else {
        NULL
    }
    params$cuda_neighbor_search <- knn_state$cuda_neighbor_search
    repair <- knn_state$input$neighbor_repair
    if (!is.null(repair)) {
        params$neighbor_repair <- repair
        if (!is.null(kept)) kept$neighbor_repair <- repair
    }
    diagnostics <- list(
        metal_trace = attr(layout, "metal_trace"),
        metal_stage_timing = attr(layout, "metal_stage_timing")
    )
    new_tsne_embedding(
        layout, tsne_matrix_metrics(layout, x, knn, timings), params,
        timings, kept,
        if (settings$keep_knn) knn$knn_with_self else NULL,
        prepared$preprocess, diagnostics
    )
}

tsne_repair_devices <- function(devices) {
    length(devices) %in% c(0L, 1L, 2L, 4L, 8L)
}

# Only the current matrix call can defer a fresh two-slot repair.
# Prepared graphs and user-supplied fields cannot carry pending patches.
tsne_pending_repair <- function(nn, settings, policy, x) {
    if (is.null(nn) || fastembedr_is_gpu_knn(nn) ||
        settings$backend != "cuda" || settings$n_components != 2L ||
        policy$n_neighbors != 30L || policy$perplexity != 30 ||
        !is.matrix(nn$indices) || !is.integer(nn$indices) ||
        ncol(nn$indices) != 30L || !is_float32_matrix(nn$distances))
        return(NULL)
    pending <- new.env(parent = emptyenv())
    pending$materialize <- settings$keep_knn ||
        !tsne_repair_devices(settings$devices)
    if (is.null(settings$init_data) && is.null(settings$Y_init) &&
        is_float32_matrix(x) && !fastembedr_narrow_covariance_route(dim(x))) {
        provider <- asNamespace("faissR")
        pending$prepare <- get0("faissr_prepare_cuda_anchors", provider,
            inherits = FALSE)
        pending$finish <- get0("faissr_finish_cuda_anchors", provider,
            inherits = FALSE)
        pending$share_pca <- is.function(pending$prepare) &&
            is.function(pending$finish)
    }
    if (pending$materialize && !isTRUE(pending$share_pca)) return(NULL)
    pending
}

tsne_complete_repair <- function(knn, x, pending) {
    begin <- proc.time()
    nn <- pending$graph
    patch <- tryCatch(pending$finish(pending$handle),
        faissr_duplicate_repair_insufficient_anchors = function(e) e$search)
    pending$handle <- NULL
    pending$graph <- NULL
    if (isTRUE(patch[["insufficient_anchors"]])) {
        knn$value$input <- insufficient_anchors(nn, 2L, patch)
    } else {
        input <- embedding_neighbor_repair_matrix_input(x, nn)
        fixed <- apply_neighbor_repairs(x, nn, input, patch, 2L,
            pending$limit, if (!pending$materialize) pending, borrowed = TRUE)
        fields <- c("indices", "distances")
        knn$value$result[fields] <- fixed[fields]
        knn$value$input <- fixed
    }
    knn$value$cuda_neighbor_search <- patch$cuda
    knn$time <- knn$time + (proc.time() - begin)
    knn
}

tsne_matrix_layout <- function(state, settings, overrides, extra, pending) {
    input <- tsne_matrix_fit_input(state, settings)
    patch <- pending$patch
    if (is.null(patch) && is.null(settings$cuda_team))
        return(timed_do_call(tsne_knn,
            tsne_knn_call_args(input, settings, overrides, extra)))
    if (!inherits(input, "fastEmbedR_tsne_prepared") ||
        !isTRUE(input$supplied_float) || is.null(overrides$Y_init))
        stop("Expected a prepared CUDA t-SNE graph.", call. = FALSE)
    corrections <- if (!is.null(patch)) list(rows = as.integer(patch$rows),
        ids = matrix(as.integer(patch$idx), ncol = 2L),
        distances = patch$dist)
    settings$Y_init <- overrides$Y_init
    timed_do_call(run_host_tsne_knn, list(input, NULL, settings, extra,
        corrections))
}

tsne_fit_times <- function(preprocess, knn, init, embedding) {
    timings <- rbind(
        preprocess = preprocess$time, knn = knn$time,
        initialization = init$time, embedding = embedding$time
    )
    # The native search runs during PCA. Attribute its wall time once.
    search <- knn$value$cuda_neighbor_search
    if (!is.null(search)) {
        if (!is.numeric(search$seconds) || length(search$seconds) != 1L ||
            !is.finite(search$seconds) || search$seconds < 0)
            stop("Invalid CUDA PCA repair time.", call. = FALSE)
        elapsed <- min(search$seconds, timings["initialization", "elapsed"])
        timings["initialization", "elapsed"] <-
            timings["initialization", "elapsed"] - elapsed
        timings["knn", "elapsed"] <- timings["knn", "elapsed"] + elapsed
    }
    timings
}

run_matrix_input_tsne <- function(data, nn, settings, extra, input_float) {
    preprocess <- timed_do_call(prepare_embedding_data, list(
        data, settings$standardize, settings$pca_dims, settings$seed,
        backend = resolve_preprocess_backend(settings$backend),
        n.cores = settings$n_threads
    ))
    x <- preprocess$value$data
    metric <- resolve_embedding_metric(settings$metric, x)
    policy <- opentsne_neighbor_policy(nrow(x), settings$perplexity,
        affinity_k = settings$affinity_k)
    settings$perplexity <- policy$perplexity
    retain_cuda_data <- is.null(nn) && settings$backend == "cuda" &&
        metric == "euclidean" && is.null(settings$Y_init) &&
        is.null(settings$init_data)
    repair_neighbors <- metric == "euclidean" &&
        policy$perplexity == policy$n_neighbors &&
        (is.null(nn) || (!isTRUE(settings$standardize) &&
            is.null(settings$pca_dims)))
    pending <- if (repair_neighbors)
        tsne_pending_repair(nn, settings, policy, x)
    knn <- timed_do_call(compute_tsne_matrix_knn, list(
        x, nn, nrow(x), policy$n_neighbors, settings$backend, metric,
        settings$n_threads, settings$keep_knn, retain_cuda_data,
        settings$devices, settings$target_recall, repair_neighbors, pending
    ))
    fit <- function(team = NULL) {
        settings$cuda_team <- team
        finish_tsne_matrix(x, preprocess, knn, pending, settings, extra,
            input_float, metric)
    }
    if (tsne_overlap_setup(pending, settings, knn$value, x))
        return(tsne_with_cuda_team_cpp(settings$devices, fit))
    fit()
}

tsne_overlap_setup <- function(pending, settings, state, x) {
    if (!isTRUE(pending$share_pca) || pending$materialize ||
        length(settings$devices) < 2L || isTRUE(state$result$has_self) ||
        !identical(state$engine, "supplied")) return(FALSE)
    # Leave half the free space for the PCA sketch, anchors, CUDA libraries
    # and communicator buffers. Tight fits retain sequential allocation.
    input <- 4 * as.double(nrow(x)) * ncol(x)
    input <= 0.5 * massive_cuda_memory_cpp()$free_bytes
}

finish_tsne_matrix <- function(x, preprocess, knn, pending, settings, extra,
        input_float, metric) {
    init <- timed_do_call(prepare_tsne_matrix_init, list(
        x, knn$value$input, settings, nrow(x), pending$handle
    ))
    if (!is.null(pending$handle))
        knn <- tsne_complete_repair(knn, x, pending)
    overrides <- list(
        n_neighbors = knn$value$result$n_neighbors,
        perplexity = settings$perplexity,
        init_data = init$value$cuda_data %||% settings$init_data,
        Y_init = init$value$Y_init
    )
    embedding <- tsne_matrix_layout(knn$value, settings, overrides, extra,
        pending)
    layout <- finalize_embedding_layout(
        embedding$value, "TSNE",
        return_float32 = input_float && is_float32_matrix(x)
    )
    timings <- tsne_fit_times(preprocess, knn, init, embedding)
    assemble_matrix_tsne(
        layout, preprocess$value, knn$value, init$value, settings,
        timings, metric
    )
}

tsne_landmark_controls <- function(landmarks, transform_k,
                                    transform_perplexity, transform_iter,
                                    transform_early_exaggeration_iter,
                                    transform_n_negatives, initialization) {
    list(landmarks = landmarks, transform_k = transform_k,
        transform_perplexity = transform_perplexity,
        transform_iter = transform_iter,
        transform_early_exaggeration_iter =
            transform_early_exaggeration_iter,
        transform_n_negatives = transform_n_negatives,
        initialization = initialization)
}

dispatch_tsne_resident <- function(data, nn, settings, controls, extra,
        devices, landmarks) {
    validate_tsne_resident_devices(devices, settings$backend)
    if (landmark_embedding_requested(landmarks))
        return(run_landmark_tsne(data, nn, settings, controls, extra))
    if (fastembedr_is_gpu_knn(data))
        return(run_gpu_input_tsne(data, nn, settings, extra))
    if (is_knn_input(data))
        return(run_knn_input_tsne(data, nn, settings, extra))
    if (settings$backend == "cuda" && fastembedr_is_gpu_knn(nn))
        settings$devices <- settings$devices %||% nn[["device"]]
    with_tsne_devices(settings, nrow(data), function(cfg)
        run_matrix_input_tsne(data, nn, cfg, extra, is_float32_matrix(data)))
}

validate_tsne_affinity_scope <- function(affinity_k, massive) {
    if (!is.null(affinity_k) &&
        !massive %in% c("off", "out_of_core_data")) stop(
        "`affinity_k` needs a data-matrix t-SNE fit.",
        call. = FALSE)
}

tsne_input_storage <- function(data, landmarks, massive, automatic,
        memory_limit, memory_missing, storage, controls_ok, backend,
        perplexity) {
    if (!inherits(data, "fastEmbedR_massive_graph") ||
        !fastembedr_resident_file_requested(data, storage)) {
        return(fastembedr_embedding_storage(data, landmarks, massive,
            automatic, memory_limit, memory_missing, "t-SNE", storage,
            controls_ok))
    }
    if (!identical(massive, "off")) stop(
        "Resident graph t-SNE cannot use a file-backed `massive` mode.",
        call. = FALSE)
    backend <- resolve_embedding_backend(backend)
    if (backend != "cpu") stop(
        "Resident saved-graph t-SNE requires the CPU backend.",
        call. = FALSE)
    if (!isTRUE(data$storage %in% c("fixed_knn", "wide_fixed_knn")) ||
        !identical(data$edge_value, "distance") || !isTRUE(data$validated) ||
        !isTRUE(data$k == 30) || !is.numeric(perplexity) ||
        !isTRUE(perplexity == 30)) stop(
        "Resident saved-graph t-SNE requires a validated rank-30 KNN ",
        "graph and `perplexity = 30`.", call. = FALSE)
    graph <- massive_tsne_saved_direct_ids(data, perplexity)
    list(data = graph, massive = "out_of_core_graph", backend = backend,
        resident_graph = TRUE, memory_limit = if (memory_missing)
            fastembedr_memory_option() else memory_limit)
}

#' Run native interpolation-based t-SNE from a data matrix
#'
#' `tsne()` computes or reuses a KNN graph, then runs the package-native
#' two-phase t-SNE optimizer. The default optimizer is CPU-native.
#' Explicit `backend = "metal"` and `backend = "cuda"` requests use the
#' matching package-native GPU optimizer when compiled and fail clearly if the
#' requested backend is unavailable.
#' The implementation follows published sparse-affinity and interpolation-based
#' t-SNE methods and provides independent CPU, Metal, and CUDA kernels.
#'
#' @param data Numeric matrix/data frame, a file-backed [massive_matrix()],
#'   a list containing KNN `indices` and `distances`, or a saved affinity
#'   graph. A saved rank-30 KNN graph from [massive_knn_graph()] can also
#'   supply the CPU resident optimizer. Sparse corrections from
#'   [repair_embedding_neighbors()] can accompany a uint32 graph on this route.
#'   A file-backed matrix without
#'   landmarks triggers full-data graph
#'   preparation in the experimental one-call route.
#' @param perplexity t-SNE perplexity. If `NULL`, uses the largest safe value
#'   up to 30 that is available for the input. Compact affinity support uses
#'   `ceiling(perplexity)` non-self neighbors.
#' @param affinity_k Optional number of non-self neighbors for
#'   t-SNE affinities. Defaults to `ceiling(perplexity)`; use
#'   `ceiling(3 * perplexity)` for conventional-width support. This setting
#'   also controls the reference fit in resident landmark mode and KNN
#'   preparation for a file-backed one-call full fit. It is unavailable when
#'   a prepared affinity graph is supplied.
#' @param n_components Output dimensionality, 2 or 3. FFT repulsion is used
#'   on every backend.
#' @param init_data Optional original high-dimensional data matrix used only to
#'   compute PCA initialization. It is not used for
#'   neighbor search or optimization.
#' @param Y_init Optional explicit initial layout. In full-graph massive
#'   mode this must be a 2D or 3D file-backed `.f32` matrix. Use
#'   `pca(data, tsne_init = TRUE)$tsne_init` to precompute and reuse a PCA
#'   initialization.
#' @param standardize Center and scale columns before KNN. Defaults to `FALSE`
#'   so one-call results match a KNN object computed from the supplied matrix.
#' @param pca_dims Optional PCA dimension before KNN.
#' @param metric KNN distance metric for one-call matrix input: `"euclidean"`,
#'   `"cosine"`, or `"correlation"`.
#' @param nn Optional precomputed KNN output for resident matrix input.
#'   Set `index_base = 0L` in zero-based lists passed as `data` or `nn`
#'   when no neighbor has ID zero. In
#'   EXPERIMENTAL `massive = "landmark"` mode, a previous massive landmark
#'   embedding reuses its saved selection and query-to-landmark KNN. Its
#'   source, reference, neighbor count, and backend must match.
#' @param seed Random seed.
#' @param backend Execution backend: `"cpu"`, `"cuda"`, or `"metal"`. CPU KNN
#'   uses faissR Flat exact search below 5,000 rows, FAISS HNSW for larger
#'   Euclidean searches, and faissR HNSW for other supported metrics.
#'   For Metal and CUDA, faissR selects an eligible search method as
#'   described in [precompute_knn()]. Resident CUDA fits can request devices.
#'   Unsupported GPU requests raise an error.
#'   One-call file-backed Metal t-SNE prepares neighbors with
#'   faissR's native Metal search. The pipeline records that stage.
#'   Metal bounds graph uploads, but keeps coordinates and optimizer state
#'   resident and reserves space for the FFT workspace. It rejects fits
#'   outside the device working-set budget; it is not fully streamed.
#' @param keep_knn If `TRUE`, retain KNN matrices or file-backed KNN files
#'   in the returned pipeline. One-call file-backed fits release KNN files
#'   after graph construction when this is `FALSE`.
#' @param verbose Print optimizer progress.
#' @param n.cores Number of CPU cores used by CPU PCA preprocessing, KNN, and
#'   t-SNE optimization. With `NULL`, PCA uses `options(n.cores)` (one by
#'   default), while KNN and t-SNE use their stage defaults. Validation
#'   of supplied float32 graphs also uses this worker limit, with
#'   `options(n.cores)` or one worker as the default. The setting does
#'   not determine the number of GPU threads.
#' @param learning_rate Positive number or `"auto"`. With `"auto"`, the native
#'   optimizer uses `n / exaggeration` separately for each phase.
#' @param early_exaggeration_iter Number of early-exaggeration iterations.
#' @param early_exaggeration Early-exaggeration multiplier, or `"auto"` for
#'   the default t-SNE rule.
#' @param n_iter Number of normal optimization iterations after early
#'   exaggeration.
#' @param exaggeration Normal-phase exaggeration. `NULL` means 1.
#' @param initial_momentum Momentum during early exaggeration.
#' @param final_momentum Momentum during normal optimization.
#' @param max_step_norm Maximum per-point update norm. `"auto"` uses the
#'   same validated limit on CPU, Metal, and CUDA. Use `NULL` or `NA` to
#'   disable clipping.
#' @param negative_gradient_method `"auto"` or `"fft"`; both use FFT.
#'   Other methods fail explicitly. GPU FFT requires compiled native symbols.
#' @param record_costs If `TRUE`, record diagnostic costs. The CPU
#'   calculation checks every pair of rows and can be slow on large inputs.
#'   Setting `verbose = TRUE` alone leaves these diagnostics off.
#'   CUDA and three-dimensional Metal fits reject this option explicitly.
#' @param auto_config If `TRUE`, use the native policy for missing
#'   perplexity and iteration values. The default schedule runs 250
#'   early-exaggeration and 500 normal iterations. With `"auto"`, the
#'   opt-SNE-inspired learning rate is `n / 12` for this policy. Explicit
#'   iteration counts and numeric learning rates take precedence.
#' @param landmarks `FALSE` (the default) embeds all observations. A fraction
#'   in `(0, 1)`, a positive landmark count, or explicit row indices enables
#'   landmark embedding followed by fixed-reference transformation of the
#'   remaining rows. File-backed landmark mode currently accepts a count
#'   only; fractions and explicit row indices require resident input.
#' @param transform_k Number of landmark neighbors used to place non-landmark
#'   observations. Used only when landmarking is enabled.
#' @param transform_perplexity Perplexity used to transform non-landmark rows.
#' @param transform_iter Number of normal transform iterations. Use zero for
#'   projection without transform refinement.
#' @param transform_early_exaggeration_iter Number of transform
#'   early-exaggeration iterations.
#' @param transform_n_negatives Number of sampled reference negatives used by
#'   large fixed-reference transforms.
#' @param initialization Initial placement for transformed rows: `"median"`,
#'   `"weighted"`, or `"random"`.
#' @param massive `"off"` (default), experimental `"landmark"`, or
#'   `"out_of_core_graph"` for a prepared t-SNE affinity graph. When
#'   omitted, a prepared file-backed graph selects full-graph mode; a
#'   file-backed matrix selects a full fit unless landmarks are supplied.
#'   A saved KNN graph with 30 neighbors per row can also be supplied directly
#'   with `perplexity = 30` and file-backed `Y_init` for a 2D fit on
#'   CUDA or Metal. The optimizer uses the neighbor IDs directly because
#'   the conditional weights are uniform. On one CUDA device, the package
#'   reads ahead when memory, batch size and the worker limit allow it.
#'   See `fit$resources$compact_graph_io` for the reader used.
#'   With multiple CUDA devices and NCCL, each device owns a range of
#'   rows, caches as many IDs as its budget permits and streams the rest.
#'   Coordinates and gradients must fit on every device. Each device
#'   stores velocity and gain values
#'   only for its own rows. The number of parallel graph readers is
#'   bounded by `n.cores`. This route requires 32-bit IDs and at most
#'   2,147,483,647 rows. Compact Metal fits require a fresh start.
#'   With more than 2,147,483,647 rows, the experimental Linux CUDA route
#'   needs the packed t-SNE build, one GPU, at least three CPU workers, and
#'   explicit RAM and VRAM limits. A saved-KNN fit retains its validated
#'   packed graph for reuse on retry. A full-data fit at this scale needs
#'   2D, `k = perplexity = 30` and `devices = NULL`. Automatic KNN
#'   selection uses sharded CAGRA NN-descent at this scale. With
#'   `checkpoint = TRUE`, resume reuses recorded KNN, initialization,
#'   and packing stages and restores the last optimizer snapshot when present.
#'   Sharded KNN cannot resume within its stage. An interruption during
#'   publication can leave partial artifacts requiring inspection before
#'   retry. Resume requires the same input, build, GPU and controls.
#'   The fit keeps the KNN and packed graph when `keep_knn = TRUE`.
#' @param landmark_method Sampling method for experimental landmark mode:
#'   `"reservoir"` (default) or `"random"` for fast random-access storage.
#'   Auto mode uses ordinary t-SNE when its conservative memory estimate fits;
#'   otherwise it reports and runs approximate landmark t-SNE. The landmark
#'   route requires a file-backed [massive_matrix()] and a new `.f32` output.
#'   Full-graph mode streams affinities into the CPU, Metal, or CUDA FFT
#'   optimizer.
#' @param output New `.f32` path for experimental file-backed coordinates.
#'   A one-call full fit also prepares KNN, the embedding graph, and PCA
#'   initialization when `Y_init` is omitted. It reports separate stage times.
#' @param chunk_rows Maximum experimental query rows per batch.
#' @param memory_limit Conservative experimental RAM budget. When omitted for
#'   file-backed input, uses `options(memory_limit = ...)`, or
#'   detected available RAM.
#'   Use `list(ram = "16GB", vram = "8GB")` for separate CUDA budgets.
#' @param storage `"auto"`, `"resident"`, or `"file_backed"`. When omitted,
#'   uses `options(storage = ...)`. Explicit `"resident"` on a
#'   [massive_matrix()] file descriptor loads float32 input after a RAM and
#'   `memory_limit` check; the limit does not bound the subsequent fit.
#'   With a validated rank-30 KNN graph, `"resident"` requires the CPU
#'   backend, `perplexity = 30`, a matching 2D or 3D `.f32` `Y_init`,
#'   and a new `.f32` `output`. The optimizer loads the IDs once and keeps
#'   both graph directions in RAM under `memory_limit`. The fit writes a
#'   file-backed output descriptor. Enable `checkpoint` to save optimizer
#'   snapshots during the fit.
#' @param target_recall Requested KNN tuning tier: `0.9`, `0.95`, or `0.99`.
#'   `NULL` uses `options(fastEmbedR.target_recall = ...)`, then `0.99`.
#'   Non-default tiers require resident or full file-backed input without
#'   landmarks or supplied KNN.
#'   An exact KNN route remains exact.
#' @param checkpoint Save file-backed workflow stages. Resident fits on
#'   in-memory matrices cannot checkpoint or resume.
#'   Full-graph file-backed t-SNE
#'   also saves coordinates, momentum updates, and adaptive gains every
#'   100 iterations and at the final iteration. One-call full fits use a
#'   source-identified stage record and restartable global graph sorting,
#'   which needs more SSD space than the default bucketed sort.
#' @param resume Continue a matching interrupted file-backed workflow.
#'   Changed input, backend, or fit controls fail without recomputation.
#'   One-call recovery requires a committed stage or native checkpoint;
#'   an incomplete stage with no valid checkpoint fails closed.
#' @param devices Optional CUDA device indices, starting at zero.
#'   Resident fits run CUDA PCA on the first selected GPU and restore
#'   the previous device on return. For resident matrix fits
#'   without a supplied graph, faissR selects the KNN strategy. A 2D fit at
#'   perplexity 30 can divide rows among two, four or eight devices.
#'   Supply 30 non-self neighbors per row as integer IDs and float32
#'   distances. Each device sums contributions from both
#'   incoming and outgoing neighbors and interpolates the same global
#'   FFT field. This requires at least 64 iterations and space for the
#'   incoming lists and row order. When space is insufficient the GPUs
#'   use direct edge updates. Check `fit$parameters$attraction_storage`
#'   for `"ordered_gather_shards"` to confirm row ownership.
#'   The GPUs group related rows before the first update. The order of
#'   neighbors within each row is unchanged. In the fit parameters,
#'   `order_setup$vote_rounds` counts the grouping passes. The fields
#'   `owner_row_sort_workspace` and `helper_row_sort_workspace` report
#'   bytes reused for the local and delegated rows on each GPU.
#'   `grid_broadcast_bytes_per_iteration` is the payload per receiver.
#'   Two GPUs exchange full coordinates directly. With four or eight
#'   GPUs, large resident layouts can exchange lossless differences
#'   from the previous coordinates. The GPUs send full coordinates when
#'   the differences would save too little space. `layout_transport`
#'   reports the counts of each type of exchange and the bytes contributed
#'   by each GPU, with padding, alongside the full-coordinate equivalent.
#'   With overlapped setup, `cuda_stage_seconds$peer_contexts` measures
#'   startup on the other GPUs while the first processes the PCA input.
#'   For shared PCA input, `pca_stage_seconds` reports the input allocation
#'   and upload, preprocessing, solver setup and decomposition wall times.
#'   These intervals exclude neighbor screening and overlap other GPU work.
#'   For tall matrices, two to eight GPUs can split the rows of each
#'   randomized PCA sketch across devices. A second QR factorization of
#'   the stacked triangular factors gives one common basis for all rows.
#'   The eight logical blocks have fixed boundaries across GPU counts.
#'   `pca_distribution` identifies this route as `cuda_row_sharded_rsvd`
#'   and `pca_device_rows` gives the number of rows assigned to each GPU.
#'   In resident multi-GPU fits, `initial_layout_upload` identifies a single
#'   upload and broadcast of 2D coordinates or batched uploads in 3D.
#'   With delegated rows, `gradient_return_stream` reports where each
#'   helper sends its completed gradients. The `peer_grid` stream lets
#'   the helper compute its own rows during the transfer. The `owner`
#'   stream sends after both sets of rows have been computed.
#'   With a shared grid, `cuda_stage_seconds$owner_interpolation_update`
#'   times interpolation and the coordinate update together on each GPU.
#'   The FFT timer excludes this combined step. Operations on different
#'   devices can overlap, so their times should not be added.
#'   The experimental file-backed full-graph route
#'   also accepts multiple CUDA devices.
#'   Resident landmark fits coordinate the reference optimizer across
#'   devices and shard the fixed-reference query transform across them.
#'   Query KNN is computed on one GPU and materialized in host RAM before
#'   its device shards; the scientific calculation uses no SSD files.
#' @param ... Additional low-level parameters passed to [tsne_knn()].
#' @details
#' The t-SNE API exposes the principal
#' scientifically consequential optimizer controls: perplexity,
#' initialization, iteration counts, early and normal exaggeration,
#' learning rate, momentum, and clipping. FFT repulsion is fixed.
#' Both phases run for their resolved iteration counts. The matrix-input
#' function delegates index and tuning choices to faissR, using the
#' requested recall tier.
#' Supply an externally generated KNN object to [tsne_knn()] when search
#' policy must be controlled independently. The resolved settings are in
#' `fit$parameters`. Affinities default to compact support with
#' `k = ceiling(perplexity)` non-self neighbors. At equal integer perplexity
#' and support the conditional weights are uniform. For Euclidean fits with
#' `k = perplexity`, matching input features, and a host graph, rows whose
#' neighbors are all exact duplicates can get two distinct neighbors.
#' The fit records any applied correction in `parameters$neighbor_repair`.
#' Landmark mode embeds the
#' selected reference rows with the same t-SNE implementation and transforms
#' all remaining rows while keeping the reference coordinates fixed.
#' Resident precomputed KNN input and explicit `init_data` or `Y_init`
#' cannot be combined with landmarking.
#' @return Resident fits on in-memory inputs return a
#'   `fastEmbedR_embedding`; landmark fits
#'   also contain `model` for [project_landmark_model()]. File-backed full
#'   fits and CPU resident fits on saved graphs return a [massive_matrix()]
#'   descriptor with output and stage metadata. File-backed landmark
#'   projection may return a
#'   `fastEmbedR_massive_projection`. Use [massive_read_rows()] to inspect
#'   bounded output rows without loading the full result.
#' @examples
#' fit <- tsne(
#'     as.matrix(iris[, 1:4]),
#'     perplexity = 5,
#'     early_exaggeration_iter = 5, n_iter = 10, seed = 1
#' )
#' plot(fit, labels = iris$Species)
#' @export
tsne <- function(data, perplexity = NULL, n_components = 2L, init_data = NULL,
    Y_init = NULL, standardize = FALSE, pca_dims = NULL,
    metric = c("euclidean", "cosine", "correlation"), nn = NULL, seed = 4L,
    backend = NULL, keep_knn = FALSE, verbose = FALSE, n.cores = NULL,
    learning_rate = "auto", early_exaggeration_iter = NULL,
    early_exaggeration = "auto", n_iter = NULL, exaggeration = NULL,
    initial_momentum = 0.8, final_momentum = 0.8, max_step_norm = "auto",
    negative_gradient_method = "auto", record_costs = FALSE,
    auto_config = TRUE, landmarks = FALSE, transform_k = NULL,
    transform_perplexity = 5, transform_iter = 250L,
    transform_early_exaggeration_iter = 0L, transform_n_negatives = NULL,
    initialization = c("median", "weighted", "random"), massive = "off",
    output = NULL, chunk_rows = NULL, storage = NULL,
    memory_limit = "available", devices = NULL, landmark_method = "reservoir",
    checkpoint = FALSE, resume = FALSE, affinity_k = NULL,
    target_recall = NULL, ...) {
    storage <- tsne_input_storage(data, landmarks, massive, missing(massive),
        memory_limit, missing(memory_limit), storage,
        fastembedr_resident_controls_ok(output, chunk_rows, checkpoint, resume),
        backend, perplexity)
    data <- storage$data
    massive <- storage$massive
    target_recall <- fastembedr_one_call_target_recall(target_recall,
        massive, landmarks,
        !is.null(nn) || is_knn_input(data) || isTRUE(storage$resident_graph))
    extra <- validate_tsne_dots(list(...))
    backend <- storage$backend %||% resolve_embedding_backend(backend)
    optimizer <- tsne_optimizer_settings(
        learning_rate, early_exaggeration_iter, early_exaggeration,
        n_iter, exaggeration, initial_momentum, final_momentum,
        max_step_norm, negative_gradient_method, record_costs, auto_config)
    settings <- new_tsne_settings(perplexity, n_components, init_data,
        Y_init, standardize, pca_dims, metric, seed, backend, keep_knn,
        verbose, n.cores, optimizer, devices, affinity_k, target_recall)
    validate_tsne_affinity_scope(affinity_k, massive)
    controls <- if (!identical(massive, "off") ||
        landmark_embedding_requested(landmarks))
        tsne_landmark_controls(landmarks, transform_k, transform_perplexity,
            transform_iter, transform_early_exaggeration_iter,
            transform_n_negatives, initialization) else NULL
    if (!identical(massive, "off"))
        return(run_massive_tsne(data, nn, settings, extra, controls,
            massive, output, chunk_rows, storage$memory_limit, devices,
            landmark_method, checkpoint, resume))
    massive_embedding_off(output, chunk_rows, storage$control_memory_limit,
        landmark_method = landmark_method, checkpoint = checkpoint,
        resume = resume)
    dispatch_tsne_resident(data, nn, settings, controls, extra,
        devices, landmarks)
}

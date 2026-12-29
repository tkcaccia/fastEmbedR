#' Fast UMAP from precomputed nearest neighbors
#'
#' @param indices Integer matrix of nearest-neighbor indices, one row per point,
#'   or a list containing `indices` and `distances`. Indices may be 1-based, as
#'   returned by R packages, or 0-based. If a self-neighbor first column is
#'   present it is removed automatically.
#' @param distances Numeric matrix matching `indices`. Leave as `NULL` when
#'   `indices` is a KNN list.
#' @param n_components Output dimensionality. The CPU backend supports positive
#'   dimensions. Metal and CUDA support two- and three-dimensional embeddings.
#' @param seed Integer random seed.
#' @param verbose Print progress from C++.
#' @param backend Execution backend: `"cpu"`, `"cuda"`, or `"metal"`.
#' @param graph_mode Graph weighting mode. `"fuzzy"` (the default) uses
#'   standard UMAP fuzzy graph weights. `"binary"` uses a symmetric
#'   unit-weight sensitivity graph.
#' @param devices Optional distinct CUDA device indices for one
#'   resident coordinated fit. The result records the graph builder.
#' @return A numeric matrix with `nrow(indices)` rows and `n_components`
#'   columns.
#' @details The public API intentionally keeps only the inputs that matter. The
#'   package chooses epochs, negative sampling, learning rate, spectral
#'   iterations, CPU thread count, and the UMAP repulsion weight internally
#'   using size-aware defaults. CUDA prepared-graph reuse supports two or
#'   three dimensions.
#' @noRd
fast_knn_umap <- function(indices,
                            distances = NULL,
                            n_components = 2L,
                            seed = 42L,
                            verbose = FALSE,
                            backend = NULL,
                            n_threads = NULL,
                            graph_mode = c("fuzzy", "binary"),
                            devices = NULL, neighbor_corrections = NULL) {
    fast_knn_umap_core(
        indices,
        distances,
        n_components = n_components,
        seed = seed,
        verbose = verbose,
        backend = backend,
        n_threads = n_threads,
        graph_mode = graph_mode,
        devices = devices, neighbor_corrections = neighbor_corrections
    )
}

dispatch_gpu_umap_core <- function(indices, distances, settings) {
    if (!is.null(distances)) {
        stop(
            "Do not pass `distances` with a GPU-resident KNN object.",
            call. = FALSE
        )
    }
    if (settings$backend != "cuda") {
        stop("GPU-resident KNN requires `backend = \"cuda\"`.",
            call. = FALSE
        )
    }
    fast_knn_umap_cuda_gpu_core(
        fastembedr_as_gpu_knn(indices),
        n_components = settings$n_components,
        seed = settings$seed,
        verbose = settings$verbose,
        n_threads = settings$n_threads,
        n_epochs = settings$n_epochs,
        config_override = settings$config_override,
        graph_mode = settings$graph_mode
    )
}

dispatch_host_umap_core <- function(indices, distances, settings) {
    knn <- coerce_knn_input(indices, distances,
        n_threads = settings$n_threads)
    cfg <- configure_host_knn_umap(
        knn$indices, knn$distances, knn, settings$backend,
        settings$n_threads, settings$n_epochs,
        settings$config_override, settings$graph_mode,
        settings$seed
    )
    cfg$n_components <- as.integer(settings$n_components)
    if (cfg$backend %in% c("cuda", "metal")) {
        return(run_umap_gpu_host_knn(
            knn$indices, knn$distances, knn, cfg,
            settings$n_components, settings$graph_mode,
            settings$seed
        ))
    }
    run_umap_cpu_host_knn(
        knn$indices, knn$distances, knn, cfg,
        settings$n_components, settings$graph_mode,
        settings$seed, settings$verbose
    )
}

fast_knn_umap_core <- function(
    indices, distances = NULL, n_components = 2L,
    seed = 42L, verbose = FALSE, backend = NULL,
    n_threads = NULL, n_epochs = NULL, config_override = NULL,
    graph_mode = c("fuzzy", "binary"), devices = NULL,
    neighbor_corrections = NULL
) {
    if (!is.null(devices)) return(run_resident_umap_multigpu(
        indices, distances, n_components, seed, backend, n_threads,
        n_epochs, graph_mode, devices, neighbor_corrections))
    if (!is.null(neighbor_corrections)) stop(
        "Deferred UMAP repairs require explicit CUDA devices.", call. = FALSE)
    if (resolve_embedding_backend(backend) == "cuda" &&
            (umap_cuda_wide_needed(indices, distances) ||
            isTRUE(getOption("fastEmbedR.cuda_wide_csr_build")) &&
            resident_umap_build_cuda(indices, n_components,
                graph_mode, distances, NULL))) {
        if (!isTRUE(massive_nccl_available_cpp())) stop(
            "Wide resident CUDA UMAP requires NCCL.",
            call. = FALSE)
        selected <- as.integer(massive_cuda_device_cpp())
        return(run_resident_umap_multigpu(
            indices, distances, n_components, seed, backend,
            n_threads, n_epochs, graph_mode, selected))
    }
    prepared <- dispatch_prepared_umap_input(
        indices,
        distances,
        n_components,
        seed,
        verbose,
        backend,
        n_threads,
        n_epochs
    )
    if (isTRUE(prepared$handled)) return(prepared$layout)

    settings <- list(
        backend = resolve_embedding_backend(backend),
        graph_mode = match.arg(graph_mode),
        n_components = validate_n_components(n_components),
        seed = seed, verbose = verbose, n_threads = n_threads,
        n_epochs = n_epochs, config_override = config_override
    )
    if (fastembedr_is_gpu_knn(indices)) {
        return(dispatch_gpu_umap_core(indices, distances, settings))
    }
    dispatch_host_umap_core(indices, distances, settings)
}

resident_umap_build_cuda <- function(indices, dimensions, graph_mode,
        distances, devices) {
    mode <- match.arg(graph_mode, c("fuzzy", "binary"))
    if (dimensions != 2L || mode != "fuzzy" || fastembedr_is_gpu_knn(indices) ||
        inherits(indices, c("fastEmbedR_umap_prepared",
            "fastEmbedR_umap_initialization"))) return(FALSE)
    forced <- getOption("fastEmbedR.cuda_wide_csr_build")
    if (!is.null(forced)) return(isTRUE(forced))
    if (is.list(indices) && is.null(distances)) {
        distances <- indices$distances
        indices <- indices$indices
    }
    if (!is_float32_matrix(distances) || !is.matrix(indices)) return(FALSE)
    n <- as.double(nrow(indices))
    k <- ncol(indices)
    cards <- length(devices)
    if (cards < 1L || n < cards || k < 1L) return(FALSE)
    block <- ceiling(n / cards)
    if ((cards - 1) * block >= n) return(FALSE)
    # A skewed shard can receive every incoming edge. Bound the final
    # graph and the larger of the optimizer and tiled build workspaces.
    budget <- fastembedr_memory_option()
    memory <- min(massive_auto_cuda_free(devices, n),
        fastembedr_device_memory_limit(budget))
    required <- 8 * (block + n) * k + 16 * (1 + block) +
        max(32 * block * cards, 512 * 2^20)
    isTRUE(required <= 0.85 * memory)
}

umap_cuda_wide_needed <- function(indices, distances) {
    if (inherits(indices, "fastEmbedR_umap_initialization")) {
        indices <- indices$prepared
    }
    if (inherits(indices, "fastEmbedR_umap_prepared")) {
        return(identical(indices$graph$offset_dtype, "uint64"))
    }
    if (fastembedr_is_gpu_knn(indices)) {
        info <- fastembedr_gpu_knn_info(indices)
        return(2 * as.double(info$n) * info$k > .Machine$integer.max)
    }
    matrix <- if (is.null(distances) && is.list(indices)) {
        indices$indices
    } else indices
    dims <- dim(matrix)
    length(dims) == 2L &&
        2 * as.double(dims[[1L]]) * dims[[2L]] >
            .Machine$integer.max
}

resident_umap_prepared <- function(indices, distances, backend,
                                    n_threads, graph_mode) {
    if (inherits(indices, "fastEmbedR_umap_initialization")) {
        prepared <- indices$prepared
        prepared$initialization <- indices$layout
        prepared$initialization_parameters <- indices$parameters
        return(prepared)
    }
    if (inherits(indices, "fastEmbedR_umap_prepared")) {
        if (!is.null(distances)) stop(
            "Do not pass distances with a prepared UMAP input.",
            call. = FALSE)
        return(indices)
    }
    if (fastembedr_is_gpu_knn(indices)) {
        if (!is.null(distances)) stop(
            "Do not pass distances with GPU KNN.", call. = FALSE)
        info <- fastembedr_gpu_knn_info(indices)
        umap_check_resident_csr_capacity(
            info$n, info$k, n_threads = n_threads %||% 1L,
            allow_wide = TRUE)
        indices <- fastembedr_gpu_knn_to_host(indices)
    }
    prepare_umap_knn(indices, distances, backend = backend,
        n.cores = n_threads, graph_mode = graph_mode,
        .allow_wide = TRUE)
}

fit_resident_umap <- function(prepared, cfg, n_components, seed, devices) {
    graph <- prepared$graph
    retain <- isTRUE(getOption("fastEmbedR.cuda_wide_csr_reuse", TRUE)) &&
        n_components == 2L && is.null(prepared$initialization) &&
        identical(graph$offset_dtype, "uint64") &&
        is_float32_matrix(graph$weights)
    args <- list(graph$offsets, graph$neighbors, graph$weights, NULL,
        as.integer(cfg$n_epochs), as.integer(cfg$negative_sample_rate),
        cfg$learning_rate, cfg$min_dist, cfg$repulsion_strength,
        as.integer(seed), devices,
        device_limit = fastembedr_device_memory_limit(
            fastembedr_memory_option()))
    if (retain) {
        args$diffusion_iterations <- as.integer(cfg$spectral_n_iter)
        args$diffusion_scale <- cfg$init_scale
        out <- do.call(umap_cuda_optimize_csr_multigpu_cpp, args)
        init <- list(reused = FALSE, backend = "cuda_wide_csr_diffusion",
            resources = out$initialization_resources)
        return(list(output = out, init = init,
            initialization_elapsed_sec = out$initialization_elapsed_sec))
    }
    started <- proc.time()[["elapsed"]]
    init <- prepare_reusable_umap_init(prepared, cfg,
        n_components, seed, devices)
    seconds <- proc.time()[["elapsed"]] - started
    initial <- init$value
    if (is_float32_matrix(initial)) initial <- float::dbl(initial)
    args[[4L]] <- initial
    list(output = do.call(umap_cuda_optimize_csr_multigpu_cpp, args),
        init = init, initialization_elapsed_sec = seconds)
}

run_resident_umap_multigpu <- function(indices, distances,
        n_components, seed, backend, n_threads, n_epochs,
        graph_mode, devices, neighbor_corrections = NULL) {
    backend <- resolve_embedding_backend(backend)
    if (backend != "cuda" || !isTRUE(
            massive_nccl_available_cpp())) stop(
        "Resident multi-GPU UMAP requires CUDA and NCCL.",
        call. = FALSE)
    n_components <- validate_n_components(n_components)
    if (!n_components %in% c(2L, 3L)) stop(
        "Resident multi-GPU UMAP supports 2D or 3D.",
        call. = FALSE)
    if (resident_umap_build_cuda(indices, n_components, graph_mode,
            distances, devices)) {
        return(fit_cuda_umap_from_neighbors(indices, distances, seed,
            n_threads, n_epochs, devices,
            neighbor_corrections = neighbor_corrections))
    }
    # The host CSR builder needs the repaired matrix if device staging
    # was declined by the resident memory planner.
    if (!is.null(neighbor_corrections)) {
        indices <- embedding_neighbor_repair_matrix(indices,
            neighbor_corrections, ncol(indices$indices),
            massive_memory_bytes("available"))
    }
    from_gpu <- fastembedr_is_gpu_knn(indices)
    prepared <- resident_umap_prepared(indices, distances,
        backend, n_threads,
        match.arg(graph_mode, c("fuzzy", "binary")))
    devices <- massive_validate_devices(devices, backend,
        nrow(prepared$knn$indices))
    cfg <- configure_prepared_umap(prepared, backend,
        n_components, n_threads, n_epochs)
    graph <- prepared$graph
    cfg$graph_offset_dtype <- cfg$csr_offset_dtype <- graph$offset_dtype
    cfg$graph_nnz <- as.double(graph$nnz)
    fit <- fit_resident_umap(prepared, cfg, n_components, seed, devices)
    out <- fit$output
    init <- fit$init
    cfg$initialization_elapsed_sec <- fit$initialization_elapsed_sec
    cfg <- record_resident_umap_fit(cfg, out, devices, from_gpu)
    finalize_prepared_umap(out$Y, graph, init, cfg)
}

umap_device_phases <- function(out, devices) {
    phases <- out$device_phase_seconds
    if (is.null(phases)) return(NULL)
    edges <- if (length(out$owner_update)) "owner_edges_and_update" else
        "edges_and_staging"
    dimnames(phases) <- list(c(edges, "reduce_scatter",
        "owner_update", "all_gather"), as.character(devices))
    phases
}

record_resident_umap_fit <- function(cfg, out, devices, from_gpu) {
    if (length(out$owner_update)) cfg$owner_update <- out$owner_update
    cfg$device_phase_seconds <- umap_device_phases(out, devices)
    cfg$layout_transfer_buffer_bytes <- out$layout_transfer_buffer_bytes
    cfg$layout_download_seconds <- out$layout_download_seconds
    cfg$sgd_loop <- "coordinated_fixed_point_deltas"
    cfg$optimization_elapsed_sec <- out$optimization_elapsed_sec
    cfg$optimizer <- out$optimizer
    cfg$gpu_devices <- out$gpu_devices
    cfg$gpu_identity <- resident_cuda_identity(devices, out$gpu_identity,
        out$gpu_devices)
    cfg$per_device_edge_visits <- out$per_device_edge_visits
    cfg$delta_scale <- out$delta_scale
    cfg$graph_cache <- out[c("graph_cache_mode", "graph_cache_bytes")]
    cfg$synchronization_seconds <- out$synchronization_seconds
    cfg$knn_materialized_for_gpu <- from_gpu
    cfg$input_storage <- "resident_knn"
    cfg$layout_storage <- "resident"
    cfg
}

validate_gpu_resident_umap <- function(gpu_knn, n_components) {
    if (!n_components %in% c(2L, 3L)) {
        stop("Native CUDA UMAP supports 2D or 3D output.",
            call. = FALSE
        )
    }
    info <- fastembedr_gpu_knn_info(gpu_knn)
    if (isTRUE(info$has_self)) {
        stop(
            "CUDA GPU-resident UMAP requires non-self KNN. ",
            "Provide a native non-self fastEmbedR GPU KNN object.",
            call. = FALSE
        )
    }
    info
}

gpu_resident_umap_metadata <- function(cfg, info, graph_mode, verbose) {
    cfg$input_had_self <- FALSE
    cfg$knn_col_start <- 0L
    cfg$knn_n_neighbors <- as.integer(info$k)
    cfg$knn_materialized <- FALSE
    cfg$knn_materialized_for_gpu <- FALSE
    cfg$knn_backend <- info$input_backend
    cfg$knn_distance_type <- info$distance_type
    cfg$knn_residency <- "cuda_device"
    cfg$graph_mode <- graph_mode
    cfg$graph_prep_backend <- paste0(
        "cuda_", graph_mode, "_union_device"
    )
    cfg$graph_storage <- "native_cuda_device_csr"
    cfg$sgd_loop <- "cuda_graph_row_warp_fused"
    cfg$gpu_transfer_policy <-
        "gpu_knn_device_pointers_no_knn_host_copy"
    cfg$gpu_optimizer_mode <- "row_warp_atomic_tail"
    cfg$gpu_optimizer_update_rule <-
        "fused_attraction_repulsion_head_aggregated"
    cfg$gpu_optimizer_schedule <- "row_weight_epoch_schedule_device"
    cfg$gpu_edge_ordering <- "row_major_head_grouped"
    cfg$gpu_conflict_strategy <- "warp_aggregated_head_atomic_tail"
    cfg$gpu_negative_sampling <- "deterministic_on_device_per_edge_epoch"
    cfg$gpu_kernel_fusion <- "attraction_repulsion_coordinate_update"
    cfg$gpu_initial_backend <- "cuda"
    cfg$optimizer_backend <- "cuda"
    cfg$init_backend <- "cuda_fused_diffusion"
    cfg$init_backend_reason <- paste(
        "CUDA UMAP consumes native GPU KNN pointers and runs",
        "graph construction, initialization, and optimization on device."
    )
    cfg$gpu_umap_path <- paste0(
        "cuda_gpu_knn_", graph_mode, "_float32_row_warp"
    )
    cfg$gpu_initial_epochs <- as.integer(cfg$n_epochs)
    cfg$verbose <- isTRUE(verbose)
    cfg
}

configure_gpu_resident_umap <- function(info, n_components, n_threads,
                                        n_epochs, override, graph_mode,
                                        verbose) {
    cfg <- fast_knn_umap_config(
        n = info$n,
        k = info$k,
        backend = "cuda"
    )
    cfg$n_components <- as.integer(n_components)
    cfg$auto_parameter_backend <- "r_size_rule_gpu_resident_knn"
    cfg$auto_parameter_reason <- paste(
        "KNN distances stay on the CUDA device;",
        "host distance profiling is skipped."
    )
    cfg <- apply_umap_thread_override(cfg, n_threads)
    if (!is.null(n_epochs)) {
        cfg$n_epochs <- validate_epoch_count(n_epochs)
        cfg$preset <- "internal_epoch_override"
        cfg$epoch_source <- "internal_override"
    }
    cfg <- apply_fast_knn_umap_config_override(cfg, override)
    gpu_resident_umap_metadata(cfg, info, graph_mode, verbose)
}

run_gpu_resident_umap <- function(gpu_knn, info, cfg, seed,
                                    graph_mode) {
    if (!embedding_cuda_available_cpp()) {
        stop(
            "Native CUDA UMAP optimizer was requested, ",
            "but it is not available in this build.",
            call. = FALSE
        )
    }
    layout <- knn_umap_cuda_fused_gpu_cpp(
        gpu_knn,
        as.integer(info$k),
        as.integer(cfg$n_epochs),
        as.integer(cfg$negative_sample_rate),
        cfg$learning_rate,
        cfg$min_dist,
        cfg$repulsion_strength,
        as.integer(cfg$spectral_n_iter),
        as.integer(seed),
        0L,
        identical(graph_mode, "binary"),
        as.integer(cfg$n_components)
    )
    cfg$graph_nnz <- attr(layout, "cuda_union_edges")
    cfg$cuda_graph_bytes <- attr(layout, "cuda_union_bytes")
    cfg$cuda_allocator <- attr(layout, "cuda_allocator")
    cfg$cuda_graph_capture <- attr(layout, "cuda_graph_capture")
    cfg$cuda_graph_scope <- attr(layout, "cuda_graph_scope")
    layout <- finalize_embedding_layout(layout, "UMAP", return_float32 = TRUE)
    attr(layout, "fastEmbedR_config") <- public_core_config(cfg)
    layout
}

fast_knn_umap_cuda_gpu_core <- function(
    gpu_knn, n_components = 2L, seed = 42L, verbose = FALSE,
    n_threads = NULL, n_epochs = NULL, config_override = NULL,
    graph_mode = c("fuzzy", "binary")
) {
    graph_mode <- match.arg(graph_mode)
    info <- validate_gpu_resident_umap(gpu_knn, n_components)
    cfg <- configure_gpu_resident_umap(
        info, n_components, n_threads, n_epochs,
        config_override, graph_mode, verbose
    )
    run_gpu_resident_umap(gpu_knn, info, cfg, seed, graph_mode)
}

#' Precompute reusable UMAP graph state from KNN
#'
#' `prepare_umap_knn()` builds the CSR graph once from a KNN object or index
#' and distance matrices. The result can be passed to [umap_knn()] repeatedly
#' with different seeds without rebuilding the graph or recomputing
#' `epochs_per_sample`.
#'
#' @inheritParams umap_knn
#' @param .allow_wide Internal wide-CSR admission override. Ordinary calls
#'   should leave this as `FALSE`; supported backends select width themselves.
#' @return A prepared UMAP object containing the KNN, CSR graph, and resolved
#'   UMAP graph schedule.
#' @examples
#' x <- scale(as.matrix(iris[, 1:4]))
#' d <- as.matrix(stats::dist(x))
#' diag(d) <- Inf
#' k <- 15L
#' idx <- t(apply(d, 1L, order))[, seq_len(k), drop = FALSE]
#' dst <- matrix(d[cbind(rep(seq_len(nrow(d)), each = k), as.vector(t(idx)))],
#'     nrow = nrow(d), byrow = TRUE
#' )
#' prep <- prepare_umap_knn(idx, dst)
#' y1 <- umap_knn(prep, seed = 1)
#' y2 <- umap_knn(prep, seed = 2)
#' @name prepare_umap_knn
NULL

prepared_umap_auto_policy <- function(knn, cfg) {
    if (is_float32_matrix(knn$distances)) {
        return(list(
            error = "float32 KNN auto-policy uses default parameters"
        ))
    }
    distances <- if (knn$col_start != 0L ||
        knn$n_neighbors != ncol(knn$distances)) {
        materialize_knn_range(
            knn$indices,
            knn$distances,
            knn$col_start,
            knn$n_neighbors
        )$distances
    } else {
        knn$distances
    }
    attempt <- capture_error(umap_auto_parameters_cpp(
        distances,
        as.integer(knn$n_neighbors),
        as.character(cfg$backend)
    ))
    if (is.null(attempt$value)) {
        list(error = attempt$error)
    } else {
        attempt$value
    }
}

apply_prepared_umap_policy <- function(cfg, policy) {
    if (!is.null(policy$error)) {
        cfg$auto_parameter_backend <- "r_size_rule_fallback"
        cfg$auto_parameter_error <- policy$error
        return(cfg)
    }
    fields <- c(
        "n_epochs", "min_dist", "negative_sample_rate",
        "learning_rate", "spectral_n_iter", "init_scale"
    )
    for (field in fields) {
        cfg[[field]] <- policy[[field]]
    }
    cfg$n_epochs <- as.integer(cfg$n_epochs)
    cfg$negative_sample_rate <- as.integer(cfg$negative_sample_rate)
    cfg$spectral_n_iter <- as.integer(cfg$spectral_n_iter)
    cfg$auto_parameter_backend <- "cpp_knn_distance_profile"
    cfg$auto_parameter_rule <- as.character(policy$rule)
    cfg$knn_distance_cv <- as.numeric(policy$knn_distance_cv)
    cfg$knn_distance_ratio_30_15 <- as.numeric(
        policy$knn_distance_ratio_30_15
    )
    cfg$knn_distance_ratio_50_15 <- as.numeric(
        policy$knn_distance_ratio_50_15
    )
    cfg
}

prepared_umap_metadata <- function(cfg, knn, graph_mode,
        neighbor_corrections = NULL, timing = NULL) {
    cfg$input_had_self <- isTRUE(knn$has_self)
    cfg$knn_col_start <- as.integer(knn$col_start)
    cfg$knn_n_neighbors <- as.integer(knn$n_neighbors)
    cfg$knn_materialized <- isTRUE(knn$materialized)
    cfg$knn_backend <- knn$input_backend
    cfg$graph_mode <- graph_mode
    cfg$sgd_loop <- "csr_float32_contiguous_inplace"
    if (isTRUE(timing$defer) && cfg$n_threads > 1L) {
        timing$pending <- TRUE
        return(cfg)
    }
    apply_umap_connectivity_spectral_rule(
        cfg,
        knn$indices,
        col_start = knn$col_start,
        n_neighbors = knn$n_neighbors,
        neighbor_corrections = neighbor_corrections, timing = timing
    )
}

build_prepared_umap_graph <- function(knn, cfg, graph_mode,
    allow_wide = FALSE) {
    graph <- umap_build_csr_graph(
        knn$indices,
        knn$distances,
        as.integer(knn$col_start),
        as.integer(knn$n_neighbors),
        as.integer(knn$n_neighbors),
        as.integer(cfg$n_threads),
        graph_mode = graph_mode,
        allow_wide = cfg$backend %in% c("cpu", "metal", "cuda") ||
            isTRUE(allow_wide),
        compact_metal = cfg$backend == "metal"
    )
    cfg$graph_prep_backend <- paste0("cpu_", graph_mode, "_csr")
    cfg$graph_storage <- cfg$graph_prep_backend
    cfg$graph_nnz <- as.double(graph$nnz)
    cfg$graph_offset_dtype <- graph$offset_dtype
    cfg$csr_offset_dtype <- graph$offset_dtype
    cfg$graph_max_weight <- as.numeric(graph$max_weight)
    cfg$graph_cuda_like_width <- graph$cuda_like_width
    cfg$graph_builder <- graph$graph_builder
    cfg$prepared <- TRUE
    cfg$prepared_reuse <- "csr_graph_epochs_per_sample"
    list(graph = graph, config = cfg)
}

prepare_umap_configuration <- function(knn, backend, n.cores, graph_mode,
        neighbor_corrections = NULL, timing = NULL) {
    cfg <- fast_knn_umap_config(
        n = nrow(knn$indices),
        k = knn$n_neighbors,
        backend = backend
    )
    policy <- tryCatch(
        prepared_umap_auto_policy(knn, cfg),
        error = function(e) list(error = conditionMessage(e))
    )
    cfg <- apply_prepared_umap_policy(cfg, policy)
    cfg <- apply_umap_thread_override(cfg, n.cores)
    prepared_umap_metadata(cfg, knn, graph_mode, neighbor_corrections, timing)
}

fit_cuda_umap_from_neighbors <- function(indices, distances, seed,
        n_threads, n_epochs, devices, initial = NULL,
        neighbor_corrections = NULL) {
    knn <- coerce_knn_input(indices, distances,
        n_threads = n_threads)
    if (!is_float32_matrix(knn$distances)) stop(
        "CUDA wide fuzzy graph construction requires float32 KNN.",
        call. = FALSE)
    devices <- massive_validate_devices(devices, "cuda", nrow(knn$indices))
    timing <- new.env(parent = emptyenv())
    timing$connectivity <- 0
    timing$defer <- length(devices) > 1L && is.null(initial) &&
        nrow(knn$indices) >= 10000L &&
        identical(fastembedr_memory_option(), "available")
    started <- proc.time()[["elapsed"]]
    cfg <- prepare_umap_configuration(knn, "cuda", n_threads, "fuzzy",
        neighbor_corrections, timing)
    cfg <- configure_prepared_umap(list(config = cfg), "cuda", 2L,
        n_threads, n_epochs)
    timing$configuration <- proc.time()[["elapsed"]] - started
    if (isTRUE(timing$pending)) {
        timing$check <- function() {
            # Reserve one worker for communicator startup during this check.
            local <- cfg
            local$n_threads <- cfg$n_threads - 1L
            checked <- apply_umap_connectivity_spectral_rule(
                local, knn$indices, knn$col_start, knn$n_neighbors,
                neighbor_corrections, timing)
            if (!isTRUE(checked$spectral_connectivity_checked)) stop(
                "CUDA UMAP connectivity check failed: ",
                checked$spectral_connectivity_error %||% "missing result",
                call. = FALSE)
            checked$n_threads <- cfg$n_threads
            timing$checked <- checked
            timing$configuration <- timing$configuration + timing$connectivity
            checked$spectral_n_iter
        }
    }
    fit_resident_cuda_neighbors(knn, cfg, seed, devices, initial,
        neighbor_corrections, timing)
}

fit_resident_cuda_neighbors <- function(knn, cfg, seed, devices, initial,
        neighbor_corrections, timing) {
    host_limit <- 0.9 * massive_auto_memory_limit(fastembedr_memory_option())
    supplied <- !is.null(initial)
    if (supplied) {
        initial <- validate_reusable_umap_init(initial, nrow(knn$indices), 2L)
        if (is_float32_matrix(initial)) initial <- float::dbl(initial)
    }
    out <- umap_cuda_optimize_csr_multigpu_cpp(
        NULL, knn$indices, knn$distances, initial,
        as.integer(cfg$n_epochs), as.integer(cfg$negative_sample_rate),
        cfg$learning_rate, cfg$min_dist, cfg$repulsion_strength,
        as.integer(seed), devices,
        diffusion_iterations = if (supplied) 0L else cfg$spectral_n_iter,
        diffusion_scale = cfg$init_scale,
        device_limit = fastembedr_device_memory_limit(
            fastembedr_memory_option()),
        knn_col_start = knn$col_start, knn_width = knn$n_neighbors,
        host_limit = host_limit, neighbor_corrections = neighbor_corrections,
        connectivity = timing$check)
    if (isTRUE(timing$pending) && (is.null(timing$checked) ||
        is.null(out$initialization_resources$early_team))) stop(
        "CUDA UMAP startup omitted the graph check.", call. = FALSE)
    cfg <- timing$checked %||% cfg
    cfg$graph_build <- out$graph_build
    if (!is.null(neighbor_corrections) &&
        !identical(cfg$graph_build$repair_upload_rows,
            length(neighbor_corrections$rows))) stop(
        "CUDA UMAP did not apply all neighbor repairs.", call. = FALSE)
    cfg$graph_prep_backend <- cfg$graph_storage <-
        switch(out$graph_build$routing,
            cuda_local = "cuda_fuzzy_csr_device_local",
            cuda_exchange = "cuda_fuzzy_csr_device_exchange",
            host_tiles = "cuda_fuzzy_csr_host_staged",
            stop("Invalid CUDA graph route.", call. = FALSE))
    cfg$graph_nnz <- out$graph_build$edges
    cfg$graph_max_weight <- out$graph_build$max_weight
    cfg$graph_offset_dtype <- cfg$csr_offset_dtype <- "uint64"
    cfg$prepared_reuse_hit <- FALSE
    cfg$initialization_elapsed_sec <- out$initialization_elapsed_sec
    cfg <- record_resident_umap_fit(cfg, out, devices, FALSE)
    resources <- out$initialization_resources
    if (!supplied) resources$host_seconds <- list(
        configuration = timing$configuration,
        connectivity = timing$connectivity)
    init <- list(reused = supplied, resources = resources,
        backend = if (supplied) "external" else "cuda_wide_csr_diffusion")
    finalize_prepared_umap(out$Y, list(offset_dtype = "uint64"), init, cfg,
        return_float32 = TRUE)
}

#' @rdname prepare_umap_knn
#' @export
#' @keywords internal
prepare_umap_knn <- function(indices,
                                distances = NULL,
                                backend = NULL,
                                n.cores = NULL,
                                graph_mode = c("fuzzy", "binary"),
                                .allow_wide = FALSE) {
    backend <- resolve_embedding_backend(backend)
    graph_mode <- match.arg(graph_mode)
    knn <- coerce_knn_input(indices, distances,
        n_threads = n.cores)
    cfg <- prepare_umap_configuration(knn, backend, n.cores, graph_mode)
    built <- build_prepared_umap_graph(knn, cfg, graph_mode,
        allow_wide = .allow_wide)
    out <- list(
        knn = knn,
        graph = built$graph,
        config = built$config
    )
    class(out) <- c("fastEmbedR_umap_prepared", "list")
    out
}

configure_prepared_umap <- function(
    prepared,
    backend,
    n_components,
    n_threads,
    n_epochs
) {
    cfg <- prepared$config
    cfg$n_components <- as.integer(n_components)
    cfg$backend <- backend
    cfg$optimizer_backend <- backend
    cfg$prepared_reuse_hit <- TRUE
    cfg$sgd_loop <- if (backend == "cuda" && n_components == 3L) {
        "coo_float32_snapshot_delta"
    } else {
        "csr_float32_contiguous_inplace"
    }
    cfg <- apply_umap_thread_override(cfg, n_threads)
    if (!is.null(n_epochs)) {
        cfg$n_epochs <- validate_epoch_count(n_epochs)
        cfg$preset <- "internal_epoch_override"
        cfg$epoch_source <- "internal_override"
    }
    cfg
}

validate_reusable_umap_init <- function(init, n, n_components) {
    if (!identical(dim(init), c(n, as.integer(n_components)))) {
        stop(
            "The reusable UMAP initialization has incompatible dimensions.",
            call. = FALSE
        )
    }
    finite <- if (is_float32_matrix(init)) {
        float32_all_finite_cpp(init)
    } else {
        all(is.finite(init))
    }
    if (!isTRUE(finite)) {
        stop(
            "The reusable UMAP initialization contains non-finite values.",
            call. = FALSE
        )
    }
    init
}

compute_prepared_umap_init <- function(prepared, cfg, seed) {
    knn <- prepared$knn
    spectral <- cfg$backend == "metal" && cfg$graph_mode == "fuzzy" &&
        !isTRUE(prepared$graph$metal_compact_resident)
    init <- if (spectral) {
        distances <- if (is_float32_matrix(knn$distances)) {
            matrix(
                as.numeric(knn$distances),
                nrow = nrow(knn$indices),
                ncol = ncol(knn$indices)
            )
        } else {
            knn$distances
        }
        spectral_knn_init(
            knn$indices, distances,
            n_components = cfg$n_components,
            min_dist = cfg$min_dist,
            spectral_n_iter = cfg$spectral_n_iter,
            seed = seed, backend = "cpu",
            n_threads = cfg$n_threads
        )
    } else {
        umap_init_from_csr_graph(
            prepared$graph,
            n_components = cfg$n_components,
            cfg = cfg,
            seed = seed,
            verbose = FALSE
        )
    }
    if (spectral) {
        init <- scale_embedding_sdev_r(init, cfg$init_scale)
    }
    list(value = init, backend = attr(init, "backend") %||% "cpu",
        resources = attr(init, "cuda_spectral"))
}

prepare_reusable_umap_init <- function(prepared, cfg, n_components, seed,
        devices = NULL) {
    if (!is.null(prepared$initialization)) {
        init <- validate_reusable_umap_init(
            prepared$initialization,
            nrow(prepared$knn$indices),
            n_components
        )
        backend <- prepared$initialization_parameters$init_backend %||%
            attr(init, "backend") %||%
            "external"
        return(list(value = init, backend = backend, reused = TRUE))
    }
    graph <- prepared$graph
    use_cuda_wide <- isTRUE(getOption("fastEmbedR.cuda_wide_csr_build")) &&
        !is.null(devices) && n_components == 2L &&
        identical(graph$offset_dtype, "uint64") &&
        is_float32_matrix(graph$weights)
    if (use_cuda_wide) {
        limit <- fastembedr_device_memory_limit(fastembedr_memory_option())
        native <- umap_cuda_init_csr_wide_cpp(graph$offsets, graph$neighbors,
            graph$weights, as.integer(cfg$spectral_n_iter),
            as.integer(seed), devices, limit)
        if (is.null(native)) stop(
            "CUDA wide UMAP initialization exceeds the device budget.",
            call. = FALSE)
        return(list(
            value = scale_embedding_sdev_r(native$layout, cfg$init_scale),
            backend = "cuda_wide_csr_diffusion", reused = FALSE,
            resources = native[c("device_rows", "device_edges", "resources",
                "setup_seconds", "csr_uploaded")]))
    }
    if (length(devices)) cfg$spectral_device <- devices[[1L]]
    result <- compute_prepared_umap_init(prepared, cfg, seed)
    result$reused <- FALSE
    result
}

try_metal_compact_wide <- function(graph, init, cfg, seed) {
    if (!identical(graph$offset_dtype, "uint64") ||
        !isTRUE(graph$metal_compact_resident) || cfg$n_components != 2L ||
        !isTRUE(graph$nnz > .Machine$integer.max))
        return(NULL)
    available <- massive_available_ram_bytes()
    if (length(available) != 1L || !is.finite(available) || available <= 0)
        return(NULL)
    ram <- fastembedr_memory_component(fastembedr_memory_option(), "ram")
    limit <- if (identical(ram, "available")) 0 else massive_memory_bytes(ram)
    layout <- umap_metal_compact_wide_cpp(
        graph$offsets, graph$neighbors, graph$weights, init,
        as.integer(cfg$n_epochs), as.integer(cfg$negative_sample_rate),
        cfg$learning_rate, cfg$min_dist, as.numeric(graph$max_weight),
        cfg$repulsion_strength, as.integer(seed), available, limit)
    if (is.null(layout)) return(NULL)
    attr(layout, "metal_effective_learning_rate") <- cfg$learning_rate
    attr(layout, "metal_cpu_warm_epochs") <- 0L
    attr(layout, "metal_gpu_epochs") <- as.integer(cfg$n_epochs)
    attr(layout, "metal_optimizer_pipeline") <- "metal_compact_edges"
    layout
}

optimize_prepared_umap_metal_wide <- function(graph, init, cfg, seed) {
    layout <- try_metal_compact_wide(graph, init, cfg, seed)
    if (!is.null(layout)) return(layout)
    effective_rate <- cfg$learning_rate * 0.25
    layout <- umap_metal_optimize_csr_wide_cpp(
        graph$offsets, graph$neighbors, graph$weights,
        init, as.integer(cfg$n_epochs),
        as.integer(cfg$negative_sample_rate),
        effective_rate, cfg$min_dist,
        cfg$repulsion_strength, as.integer(seed))
    attr(layout, "metal_effective_learning_rate") <- effective_rate
    layout
}

metal_csr_needs_edge_tiles <- function(graph) {
    if (!identical(graph$offset_dtype, "int32")) return(FALSE)
    any(diff(graph$offsets) > 256L)
}

record_metal_optimizer_policy <- function(cfg, layout) {
    pipeline <- attr(layout, "metal_optimizer_pipeline")
    cfg$metal_head_encoding <- attr(layout, "metal_head_encoding")
    cfg$metal_active_edge_bytes <- attr(layout, "metal_active_edge_bytes")
    if (identical(pipeline, "metal_compact_edges")) {
        cfg$graph_storage <- "metal_resident_compact_edges"
        cfg$gpu_optimizer_mode <- "compact_edge_parallel"
        cfg$gpu_optimizer_update_rule <- "metal_head_aggregated_atomic_tail"
        cfg$gpu_optimizer_schedule <- "coo_epochs_per_sample"
        cfg$gpu_epochs_per_command <- 16L
        cfg$metal_optimizer_seconds <- attr(layout, "metal_optimizer_seconds")
        cfg$optimization_elapsed_sec <- cfg$metal_optimizer_seconds
        cfg$metal_guarded_vertices <- attr(layout, "metal_guarded_vertices")
        cfg$metal_hub_guard <- attr(layout, "metal_hub_guard")
        if (!is.null(cfg$metal_hub_guard)) {
            cfg$optimization_elapsed_sec <- sum(cfg$metal_optimizer_seconds)
            cfg$metal_active_edges <- attr(layout, "metal_active_edges")
            cfg$metal_negative_sampler <- "seed_epoch_head_tail_sample"
            cfg$metal_memory_measurement_scope <- "owned_optimizer_buffers"
            cfg$optimizer_mode <- cfg$gpu_optimizer_mode
            cfg$optimizer_schedule <- cfg$gpu_optimizer_schedule
        }
        return(cfg)
    }
    if (!identical(pipeline, "metal_wide_edge_tiles")) return(cfg)
    cfg$graph_storage <- "cpu_csr_uploaded_to_metal_tiles"
    cfg$gpu_optimizer_mode <- "csr_edge_tiles"
    cfg$gpu_optimizer_update_rule <- "native_metal_csr_edge_tiles"
    cfg$gpu_optimizer_schedule <- "stateless_edge_tiles"
    cfg$metal_memory_measurement_scope <-
        attr(layout, "metal_memory_measurement_scope")
    cfg
}

optimize_prepared_umap_metal_tiled <- function(graph, init, cfg, seed) {
    tiled <- graph
    tiled$offsets <- as.numeric(graph$offsets)
    layout <- optimize_prepared_umap_metal_wide(
        tiled, init, cfg, seed)
    attr(layout, "metal_graph_input") <-
        "resident_csr_int32_edge_tiles"
    attr(layout, "metal_truncated_edges") <- 0L
    layout
}

optimize_prepared_umap_metal <- function(graph, init, cfg, seed) {
    if (!embedding_metal_available_cpp()) {
        stop("Native Metal UMAP optimizer is unavailable in this build.",
            call. = FALSE
        )
    }
    packed <- isTRUE(graph$metal_compact_resident) &&
        cfg$n_components == 2L && graph$nnz <= .Machine$integer.max
    if (identical(graph$offset_dtype, "uint64") && !packed) return(
        optimize_prepared_umap_metal_wide(graph, init, cfg, seed))
    compact <- packed || (cfg$n_components == 2L && nrow(init) >= 100000L)
    if (!compact && metal_csr_needs_edge_tiles(graph))
        return(optimize_prepared_umap_metal_tiled(graph, init, cfg, seed))
    warm_epochs <- 0L
    if (!compact && cfg$n_components == 2L)
        warm_epochs <- as.integer(cfg$n_epochs %/% 2L)
    if (warm_epochs > 0L) {
        init <- fast_knn_umap_csr_clean_atomic_cpp(
            graph$offsets, graph$neighbors, graph$weights,
            init, warm_epochs, cfg$min_dist,
            as.integer(cfg$negative_sample_rate),
            cfg$learning_rate, cfg$repulsion_strength,
            1L, as.integer(seed), 0L, FALSE,
            start_epoch = 0L,
            total_epochs = as.integer(cfg$n_epochs)
        )
    }
    gpu_epochs <- as.integer(cfg$n_epochs - warm_epochs)
    layout <- knn_embed_metal_csr_cpp(
        if (packed) as.integer(graph$offsets) else graph$offsets,
        graph$neighbors, graph$weights,
        init,
        gpu_epochs,
        as.integer(cfg$negative_sample_rate),
        cfg$learning_rate,
        cfg$min_dist,
        as.numeric(graph$max_weight),
        cfg$repulsion_strength,
        as.integer(seed),
        if (compact) 3L else 1L,
        start_epoch = warm_epochs,
        total_epochs = as.integer(cfg$n_epochs)
    )
    attr(layout, "metal_cpu_warm_epochs") <- warm_epochs
    attr(layout, "metal_gpu_epochs") <- gpu_epochs
    attr(layout, "metal_optimizer_pipeline") <- if (compact)
        "metal_compact_edges" else if (warm_epochs > 0L)
        "cpu_ordered_warm_metal_parallel" else "metal_parallel"
    layout
}

optimize_prepared_umap_cuda <- function(graph, init, cfg, seed) {
    if (!embedding_cuda_available_cpp()) {
        stop("Native CUDA UMAP optimizer is unavailable in this build.",
            call. = FALSE
        )
    }
    umap_cuda_optimize_csr_cpp(
        graph$offsets,
        graph$neighbors,
        graph$weights,
        graph$epochs_per_sample,
        init,
        as.integer(cfg$n_epochs),
        as.integer(cfg$negative_sample_rate),
        cfg$learning_rate,
        cfg$min_dist,
        cfg$repulsion_strength,
        as.integer(seed),
        if (cfg$n_components == 3L) 1L else 0L
    )
}

optimize_prepared_umap_cpu <- function(graph, init, cfg, seed, verbose) {
    if (identical(graph$offset_dtype, "uint64")) {
        return(fast_knn_umap_csr_wide_init_cpp(
            graph$offsets, graph$neighbors, graph$weights,
            init, as.integer(cfg$n_epochs), cfg$min_dist,
            as.integer(cfg$negative_sample_rate),
            cfg$learning_rate, cfg$repulsion_strength,
            as.integer(cfg$n_threads), as.integer(seed),
            return_float32 = TRUE))
    }
    fast_knn_umap_csr_init_cpp(
        graph$offsets,
        graph$neighbors,
        graph$weights,
        init,
        as.integer(cfg$n_epochs),
        cfg$min_dist,
        as.integer(cfg$negative_sample_rate),
        cfg$learning_rate,
        cfg$repulsion_strength,
        as.integer(cfg$n_threads),
        as.integer(seed),
        isTRUE(verbose)
    )
}

run_prepared_umap_optimizer <- function(graph, init, cfg, seed, verbose) {
    if (identical(graph$offset_dtype, "uint64") &&
        !cfg$backend %in% c("cpu", "metal")) stop(
        "Wide resident CSR needs a qualified GPU tile optimizer.",
        call. = FALSE)
    if (cfg$backend == "metal") {
        return(optimize_prepared_umap_metal(graph, init, cfg, seed))
    }
    if (cfg$backend == "cuda") {
        return(optimize_prepared_umap_cuda(graph, init, cfg, seed))
    }
    optimize_prepared_umap_cpu(graph, init, cfg, seed, verbose)
}

finalize_prepared_umap <- function(layout, graph, init, cfg,
        return_float32 = is_float32_matrix(graph$weights)) {
    cfg$initialization_reuse_hit <- init$reused
    cfg$init_backend <- init$backend
    cfg$native_optimizer_workers <- attr(layout, "native_optimizer_workers")
    if (cfg$backend == "cuda") {
        cfg$cuda_schedule_bytes <- attr(layout, "cuda_schedule_bytes")
    }
    if (!is.null(init$resources)) cfg$init_resources <- init$resources
    cfg <- record_cuda_spectral(cfg, init$resources)
    wide <- identical(graph$offset_dtype, "uint64")
    tiled <- identical(attr(layout, "metal_optimizer_pipeline"),
        "metal_wide_edge_tiles")
    cfg$optimizer_mode <- if (wide) "csr_wide_edge_tiles" else
        if (tiled) "csr_edge_tiles" else "csr_epoch_schedule"
    cfg$optimizer_schedule <- if (wide || tiled)
        "stateless_edge_tiles" else
        paste0("epochs_per_sample_", cfg$graph_mode, "_csr")
    if (cfg$backend == "metal") {
        cfg$metal_graph_input <- attr(layout, "metal_graph_input")
        cfg$metal_csr_width <- attr(layout, "metal_csr_width")
        cfg$metal_truncated_edges <- attr(layout, "metal_truncated_edges")
        cfg$metal_cpu_warm_epochs <- attr(
            layout, "metal_cpu_warm_epochs"
        )
        cfg$metal_gpu_epochs <- attr(layout, "metal_gpu_epochs")
        cfg$metal_optimizer_pipeline <- attr(
            layout, "metal_optimizer_pipeline"
        )
        cfg$metal_allocated_bytes_observed <-
            attr(layout, "metal_allocated_bytes_observed")
        cfg$metal_effective_learning_rate <-
            attr(layout, "metal_effective_learning_rate")
        cfg <- record_metal_optimizer_policy(cfg, layout)
    }
    layout <- finalize_embedding_layout(
        layout,
        "UMAP",
        return_float32 = return_float32
    )
    attr(layout, "fastEmbedR_config") <- public_core_config(cfg)
    layout
}

fast_knn_umap_prepared_core <- function(
    prepared, n_components = 2L, seed = 42L, verbose = FALSE,
    backend = NULL, n_threads = NULL, n_epochs = NULL
) {
    backend <- resolve_embedding_backend(backend)
    n_components <- validate_n_components(n_components)
    cfg <- configure_prepared_umap(
        prepared, backend, n_components, n_threads, n_epochs
    )
    if (identical(prepared$graph$offset_dtype, "uint64") &&
        !backend %in% c("cpu", "metal")) stop(
        "Wide resident CSR needs a qualified GPU tile optimizer.",
        call. = FALSE)
    init <- prepare_reusable_umap_init(
        prepared, cfg, n_components, seed
    )
    layout <- run_prepared_umap_optimizer(
        prepared$graph, init$value, cfg, seed, verbose
    )
    finalize_prepared_umap(
        layout, prepared$graph, init, cfg
    )
}

umap_csr_needs_wide <- function(rows, width) {
    2 * as.double(rows) * width > .Machine$integer.max
}

umap_resident_csr_stage_bytes <- function(rows, width,
        n_threads = 1L, distance_bytes = 4L, compact = FALSE) {
    if (length(distance_bytes) != 1L ||
        is.na(distance_bytes) ||
        !distance_bytes %in% c(4L, 8L)) {
        stop("KNN distance width must be four or eight bytes.",
            call. = FALSE)
    }
    directed <- as.double(rows) * width
    symmetric <- 2 * directed
    offset_width <- if (compact || umap_csr_needs_wide(rows, width)) 8 else 4
    offsets <- (as.double(rows) + 1) * offset_width
    input <- (4 + distance_bytes) * directed
    copy <- 4 * directed
    counts <- 4 * as.double(rows)
    workers <- offset_width * as.double(rows) * n_threads
    stages <- c(
        knn_input = input,
        directed_build = input + copy + 8 * directed +
            3 * offsets + 3 * counts,
        reverse_build = input + copy + 16 * directed +
            3 * offsets + counts + workers,
        symmetrize = input + copy + 16 * directed +
            8 * symmetric + 3 * offsets + counts,
        r_export = input + copy + 24 * symmetric +
            offsets + counts,
        optimizer_base = 12 * symmetric +
            12 * as.double(rows) * 3,
        optimizer_active = input + copy +
            44 * symmetric + 24 * as.double(rows),
        optimizer_spectral = input + copy +
            52 * symmetric + 168 * as.double(rows)
    )
    if (compact) {
        # Tiled optimizers keep float32 weights and no per-edge schedule.
        stages[["r_export"]] <- input + copy + 16 * symmetric + offsets
        stages[c("optimizer_base", "optimizer_active", "optimizer_spectral")] <-
            input + 8 * symmetric + offsets + 128 * as.double(rows)
    }
    peak <- if (compact) 256 * 1024^2 + max(stages) else
        max(stages, 256 * 1024^2 + 96 * rows + 128 * directed)
    list(stages = stages, max_edges = symmetric,
        offset_bytes = offsets,
        offset_dtype = if (offset_width == 8) "uint64" else "int32",
        peak_ram_estimate_bytes = peak)
}

umap_check_resident_csr_capacity <- function(rows, width,
        memory_limit = fastembedr_memory_option(),
        available = massive_available_ram_bytes(), n_threads = 1L,
        allow_wide = FALSE, distance_bytes = 4L, compact = FALSE) {
    if (!is.finite(rows) || !is.finite(width) || rows < 2 ||
        width < 1 || (!allow_wide && umap_csr_needs_wide(rows, width))) stop(
        "Resident UMAP CSR may exceed signed 32-bit offsets; ",
        "use a file-backed full graph with bounded reads.",
        call. = FALSE)
    budget <- massive_memory_bytes(memory_limit)
    stages <- umap_resident_csr_stage_bytes(
        rows, width, n_threads, distance_bytes, compact)
    estimate <- stages$peak_ram_estimate_bytes
    if (!is.finite(available) || available <= 0 ||
        !is.finite(estimate) ||
        estimate > 0.7 * min(budget, available)) stop(
        "Resident UMAP graph construction exceeds the RAM budget; ",
        "increase options(memory_limit=...) only when RAM permits, ",
        "or use a file-backed graph.", call. = FALSE)
    invisible(stages)
}

umap_resident_cpu_needs_compact <- function(rows, width, n_threads,
        memory_limit = fastembedr_memory_option(),
        available = massive_available_ram_bytes(), distance_bytes = 4L) {
    conventional <- umap_resident_csr_stage_bytes(rows, width, n_threads,
        distance_bytes)
    conventional$offset_dtype == "uint64" ||
        (is.finite(available) && conventional$peak_ram_estimate_bytes >
            0.7 * min(massive_memory_bytes(memory_limit), available))
}

umap_admit_wide_graph <- function(
    rows, width, distances, graph_mode, allow_wide, force_wide
) {
    if (force_wide && !allow_wide) {
        stop("Forced wide CSR requires wide-route admission.")
    }
    wide_needed <- isTRUE(force_wide) ||
        (isTRUE(allow_wide) && umap_csr_needs_wide(rows, width))
    if (wide_needed && !requireNamespace("float", quietly = TRUE)) {
        stop("Wide resident CSR requires the float package.",
            call. = FALSE)
    }
    if (wide_needed && identical(graph_mode, "fuzzy") &&
        !is_float32_matrix(distances)) {
        stop("Wide resident CSR requires float32 KNN distances.",
            call. = FALSE)
    }
}

umap_build_csr_graph <- function(indices, distances, col_start, n_cols,
                                    edge_budget, n_threads,
                                    graph_mode = c("fuzzy", "binary"),
                                    allow_wide = FALSE,
                                    force_wide = FALSE,
                                    compact_cpu = FALSE,
                                    compact_metal = FALSE,
                                    pair_cpu = FALSE) {
    graph_mode <- match.arg(graph_mode)
    rows <- nrow(indices)
    width <- if (identical(graph_mode, "binary")) n_cols else
        min(n_cols, edge_budget)
    float_input <- is_float32_matrix(distances)
    metal_compact <- compact_metal && allow_wide && float_input
    compact <- metal_compact || (compact_cpu && float_input &&
        umap_resident_cpu_needs_compact(rows, width, n_threads)) ||
        (compact_metal && allow_wide && umap_csr_needs_wide(rows, width))
    force_wide <- force_wide || compact
    umap_check_resident_csr_capacity(rows, width,
        n_threads = n_threads, allow_wide = allow_wide,
        distance_bytes = if (float_input) 4L else 8L, compact = compact)
    umap_admit_wide_graph(rows, width, distances, graph_mode,
        allow_wide, force_wide)
    if (identical(graph_mode, "binary")) {
        graph <- umap_graph_csr_binary_union_cpp(
            indices,
            as.integer(col_start),
            as.integer(n_cols),
            as.integer(n_threads), force_wide = force_wide
        )
        graph$graph_mode <- "binary"
        graph$offset_dtype <- graph$offset_dtype %||% "int32"
        graph$metal_compact_resident <- metal_compact
        return(umap_graph_keep_float32(graph, TRUE))
    }
    graph <- umap_graph_csr_float_cpp(
        indices,
        distances,
        as.integer(col_start), as.integer(n_cols), as.integer(edge_budget),
        as.integer(n_threads),
        force_wide = force_wide,
        pairs = pair_cpu && !force_wide && !umap_csr_needs_wide(rows, width)
    )
    graph$graph_mode <- "fuzzy"
    graph$metal_compact_resident <- metal_compact
    if (!force_wide) graph$offset_dtype <- graph$offset_dtype %||% "int32"
    umap_graph_keep_float32(graph, TRUE)
}

umap_graph_keep_float32 <- function(graph, use_float32) {
    if (!isTRUE(use_float32) || !requireNamespace("float", quietly = TRUE)) {
        return(graph)
    }
    if (!is_float32_matrix(graph$weights)) {
        graph$weights <- float::fl(graph$weights)
    }
    if (!is.null(graph$epochs_per_sample) && !is_float32_matrix(
        graph$epochs_per_sample
    )) {
        graph$epochs_per_sample <- float::fl(graph$epochs_per_sample)
    }
    graph$weight_type <- "float32"
    graph$epoch_schedule_type <- if (!is.null(
        graph$epochs_per_sample
    )) {
        "float32"
    } else {
        NA_character_
    }
    graph
}

initialize_umap_metal_csr <- function(graph, n_components, cfg, seed) {
    limit <- min(massive_available_ram_bytes(),
        massive_memory_bytes(fastembedr_memory_option()), na.rm = TRUE)
    packed <- isTRUE(graph$metal_compact_resident)
    init <- umap_csr_spectral_metal_cpp(graph$offsets, graph$neighbors,
        graph$weights, as.integer(n_components),
        as.integer(cfg$spectral_n_iter), as.integer(seed), limit,
        return_float32 = packed, target_sdev = cfg$init_scale)
    if (packed) return(init)
    scaled <- scale_embedding_sdev_r(init, cfg$init_scale)
    stats <- "metal_spectral_buffer_bytes"
    attr(scaled, stats) <- attr(init, stats)
    scaled
}

initialize_umap_cuda_csr <- function(graph, n_components, cfg, seed) {
    if (!is.null(cfg$spectral_device)) {
        previous <- massive_cuda_device_cpp()
        on.exit(massive_cuda_select_cpp(previous), add = TRUE)
        massive_cuda_select_cpp(cfg$spectral_device)
    }
    budget <- fastembedr_memory_option()
    steps <- if (isTRUE(cfg$spectral_rule %in% c("adaptive_large_k",
        "connectivity_adaptive_large", "size_rule"))) 50L else
        as.integer(cfg$spectral_n_iter)
    built <- resident_cuda_spectral_cpp(graph$offsets, graph$neighbors,
        graph$weights, as.integer(n_components), steps, as.integer(seed),
        8192L, massive_auto_memory_limit(budget),
        fastembedr_device_memory_limit(budget))
    init <- scale_embedding_sdev_r(built$layout, cfg$init_scale)
    built$layout <- NULL
    attr(init, "backend") <- built$backend_used
    attr(init, "cuda_spectral") <- built
    init
}

record_cuda_spectral <- function(cfg, resources) {
    if (!is.list(resources) ||
        !identical(resources$basis_residency, "cuda")) return(cfg)
    cfg$init_resources <- resources
    cfg$spectral_n_iter <- resources$iterations
    cfg$spectral_rule <- "cuda_graph_spectral"
    cfg
}

umap_init_from_csr_graph <- function(graph,
                                        n_components,
                                        cfg,
                                        seed,
                                        verbose = FALSE) {
    if (identical(cfg$backend, "cuda")) {
        return(initialize_umap_cuda_csr(graph, n_components, cfg, seed))
    }
    if (identical(cfg$backend, "metal") &&
        (isTRUE(graph$metal_compact_resident) ||
            isTRUE(getOption("fastEmbedR.metal_umap_csr_spectral")))) {
        return(initialize_umap_metal_csr(graph, n_components, cfg, seed))
    }
    if (identical(graph$offset_dtype, "uint64")) {
        if (!n_components %in% c(2L, 3L)) stop(
            "Wide resident CSR initialization supports 2D or 3D.",
            call. = FALSE)
        init <- fast_knn_umap_csr_wide_diffusion_cpp(
            graph$offsets, graph$neighbors, graph$weights,
            as.integer(cfg$spectral_n_iter),
            as.integer(cfg$n_threads), as.integer(seed),
            cfg$init_scale, as.integer(n_components))
        attr(init, "backend") <- "cpu_wide_csr_diffusion"
        return(init)
    }
    init <- fast_knn_umap_csr_cpp(
        graph$offsets,
        graph$neighbors,
        graph$weights,
        as.integer(n_components), 0L,
        cfg$min_dist,
        0L,
        1,
        cfg$repulsion_strength,
        as.integer(cfg$spectral_n_iter),
        as.integer(cfg$n_threads),
        cfg$init_scale,
        as.integer(seed),
        isTRUE(verbose), pairs = isTRUE(graph$reciprocal)
    )
    graph_mode <- graph$graph_mode %||% cfg$graph_mode %||% "fuzzy"
    attr(init, "backend") <- paste0("cpu_", graph_mode, "_csr")
    init
}

umap_override_source <- function(override) {
    if (is.null(override$tuning_source)) {
        "internal_override"
    } else {
        paste0(override$tuning_source, "_override")
    }
}

apply_umap_epoch_override <- function(cfg, override) {
    if (is.null(override$n_epochs)) {
        return(cfg)
    }
    cfg$n_epochs <- validate_epoch_count(override$n_epochs)
    cfg$epoch_source <- umap_override_source(override)
    cfg
}

apply_umap_spectral_override <- function(cfg, override) {
    if (is.null(override$spectral_n_iter)) {
        return(cfg)
    }
    value <- as.integer(override$spectral_n_iter)
    invalid <- length(value) != 1L ||
        is.na(value) ||
        !is.finite(value) ||
        value < 1L
    if (invalid) {
        stop(
            "`spectral_n_iter` override must be a positive integer.",
            call. = FALSE
        )
    }
    cfg$spectral_n_iter <- if (isTRUE(
        cfg$spectral_connectivity_checked
    )) {
        as.integer(max(cfg$spectral_n_iter, value))
    } else {
        value
    }
    cfg$spectral_rule <- umap_override_source(override)
    cfg
}

apply_umap_init_scale_override <- function(cfg, override) {
    if (is.null(override$init_scale)) {
        return(cfg)
    }
    value <- as.numeric(override$init_scale)
    invalid <- length(value) != 1L ||
        (!is.na(value) && (!is.finite(value) || value <= 0))
    if (invalid) {
        stop(
            "`init_scale` override must be NA or positive and finite.",
            call. = FALSE
        )
    }
    cfg$init_scale <- value
    cfg$init_scale_source <- umap_override_source(override)
    cfg
}

apply_umap_learning_rate_override <- function(cfg, override) {
    if (is.null(override$learning_rate)) {
        return(cfg)
    }
    value <- as.numeric(override$learning_rate)
    if (length(value) != 1L || !is.finite(value) || value <= 0) {
        stop(
            "`learning_rate` override must be positive and finite.",
            call. = FALSE
        )
    }
    cfg$learning_rate <- value
    cfg$learning_rate_source <- umap_override_source(override)
    cfg
}

apply_umap_negative_rate_override <- function(cfg, override) {
    if (is.null(override$negative_sample_rate)) {
        return(cfg)
    }
    value <- as.integer(override$negative_sample_rate)
    invalid <- length(value) != 1L ||
        is.na(value) ||
        !is.finite(value) ||
        value < 0L
    if (invalid) {
        stop(
            "`negative_sample_rate` override must be non-negative.",
            call. = FALSE
        )
    }
    cfg$negative_sample_rate <- value
    cfg$negative_sample_rate_source <- umap_override_source(override)
    cfg
}

apply_umap_repulsion_override <- function(cfg, override) {
    if (is.null(override$repulsion_strength)) {
        return(cfg)
    }
    value <- as.numeric(override$repulsion_strength)
    if (length(value) != 1L || !is.finite(value) || value <= 0) {
        stop(
            "`repulsion_strength` override must be positive and finite.",
            call. = FALSE
        )
    }
    cfg$repulsion_strength <- value
    cfg$repulsion_strength_source <- umap_override_source(override)
    cfg
}

apply_umap_pilot_metadata <- function(cfg, override) {
    fields <- list(
        pilot_sample_n = as.integer,
        pilot_score = as.numeric,
        pilot_cache_key = as.character,
        pilot_cache_hit = isTRUE
    )
    for (name in names(fields)) {
        if (!is.null(override[[name]])) {
            cfg[[name]] <- fields[[name]](override[[name]])
        }
    }
    cfg
}

apply_fast_knn_umap_config_override <- function(cfg, override) {
    if (is.null(override) || !length(override)) {
        cfg$config_override <- cfg$config_override %||% FALSE
        return(cfg)
    }
    cfg <- apply_umap_epoch_override(cfg, override)
    cfg <- apply_umap_spectral_override(cfg, override)
    cfg <- apply_umap_init_scale_override(cfg, override)
    cfg <- apply_umap_learning_rate_override(cfg, override)
    cfg <- apply_umap_negative_rate_override(cfg, override)
    cfg <- apply_umap_repulsion_override(cfg, override)
    cfg$config_override <- TRUE
    cfg$config_override_source <- override$tuning_source %||% "internal"
    apply_umap_pilot_metadata(cfg, override)
}

fast_knn_umap_should_auto_pilot <- function(cfg,
                                            indices,
                                            config_override = NULL,
                                            n_epochs = NULL) {
    if (!is.null(config_override) || !is.null(n_epochs)) {
        return(FALSE)
    }
    if (!identical(cfg$backend, "cpu")) {
        return(FALSE)
    }
    if (!cfg$epoch_source %in% c("clean_large_default")) {
        return(FALSE)
    }
    if (!isTRUE(getOption("fastEmbedR.knn_pilot", FALSE))) {
        return(FALSE)
    }
    n <- nrow(indices)
    k <- ncol(indices)
    n >= fast_knn_umap_auto_pilot_min_n() && k >= 10L
}

fast_knn_umap_auto_pilot_skip_reason <- function(cfg,
                                                    indices,
                                                    config_override = NULL,
                                                    n_epochs = NULL) {
    if (!is.null(config_override)) {
        return("explicit config override supplied")
    }
    if (!is.null(n_epochs)) {
        return("explicit epoch override supplied")
    }
    if (!identical(cfg$backend, "cpu")) {
        return("auto KNN pilot currently runs only on the CPU optimizer path")
    }
    if (!cfg$epoch_source %in% c("clean_large_default")) {
        return("default is not the clean atomic UMAP path")
    }
    if (!isTRUE(getOption("fastEmbedR.knn_pilot", FALSE))) {
        return(paste(
            "disabled by default; set option fastEmbedR.knn_pilot = TRUE",
            "for internal benchmarking"
        ))
    }
    if (nrow(indices) < fast_knn_umap_auto_pilot_min_n()) {
        return("below auto KNN pilot size threshold")
    }
    if (ncol(indices) < 10L) {
        return(
            "too few supplied neighbors for a stable pilot"
        )
    }
    "not selected"
}

fast_knn_umap_auto_pilot_min_n <- function() {
    value <- getOption("fastEmbedR.knn_pilot_min_n", 20000L)
    value <- integer_scalar(value)
    if (length(value) != 1L || is.na(value) || !is.finite(value) ||
        value < 50L) {
        return(20000L)
    }
    value
}

fast_knn_umap_auto_pilot_max_n <- function() {
    value <- getOption("fastEmbedR.knn_pilot_max_n", 2500L)
    value <- integer_scalar(value)
    if (length(value) != 1L || is.na(value) || !is.finite(value) ||
        value < 50L) {
        return(2500L)
    }
    value
}

fast_knn_umap_auto_pilot_max_configs <- function() {
    value <- getOption("fastEmbedR.knn_pilot_max_configs", 4L)
    value <- integer_scalar(value)
    if (length(value) != 1L || is.na(value) || !is.finite(value) ||
        value < 1L) {
        return(4L)
    }
    value
}

fast_knn_umap_auto_pilot_use_cache <- function() {
    !isFALSE(getOption("fastEmbedR.knn_pilot_use_cache", TRUE))
}

scale_embedding_sdev_r <- function(embedding, target_sdev) {
    target_sdev <- as.numeric(target_sdev)
    invalid_sdev <- length(target_sdev) != 1L ||
        is.na(target_sdev) ||
        !is.finite(target_sdev) ||
        target_sdev <= 0
    if (invalid_sdev) {
        return(embedding)
    }
    if (nrow(embedding) < 2L) {
        return(embedding)
    }
    attr_backend <- attr(embedding, "backend")
    center <- colMeans(embedding)
    embedding <- sweep(embedding, 2L, center, "-")
    scale <- sqrt(colSums(embedding * embedding) / max(1L, nrow(
        embedding
    ) - 1L))
    scale[!is.finite(scale) | scale == 0] <- 1
    embedding <- sweep(embedding, 2L, scale / target_sdev, "/")
    attr(embedding, "backend") <- attr_backend
    embedding
}

umap_size_defaults <- function(n, k) {
    if (n >= 10000L) {
        return(list(
            n_epochs = 200L,
            spectral_n_iter = if (k <= 15L) 30L else 20L,
            preset = "clean_atomic_large",
            epoch_source = "clean_large_default",
            spectral_rule = "adaptive_large_k"
        ))
    }
    list(
        n_epochs = 500L,
        spectral_n_iter = if (n >= 500L) 60L else 50L,
        preset = "clean_atomic_standard",
        epoch_source = "clean_size_rule",
        spectral_rule = "size_rule"
    )
}

umap_default_threads <- function(n, k) {
    cores <- parallel::detectCores(logical = FALSE)
    if (length(cores) != 1L ||
        is.na(cores) ||
        !is.finite(cores)) {
        cores <- 1L
    }
    cap <- if (n >= 500L && k >= 15L) {
        4L
    } else if (n >= 200L && k >= 15L) {
        3L
    } else {
        1L
    }
    max(1L, min(cap, as.integer(cores)))
}

umap_graph_config <- function(k) {
    scales <- fast_knn_umap_graph_scales(k)
    mid_near <- fast_knn_umap_mid_near_count(k)
    prune <- fast_knn_umap_prune_fraction(k)
    list(
        graph_storage = if (length(scales) > 1L || mid_near > 0L) {
            "native_csr_float_multiscale_midnear"
        } else {
            "native_csr_float_direct"
        },
        graph_scales = paste(scales, collapse = ","),
        graph_mid_near_edges_per_point = as.integer(mid_near),
        graph_mid_near_weight = fast_knn_umap_mid_near_weight(k),
        graph_pruning = if (prune > 0) {
            "adaptive_weight_with_connectivity_rescue"
        } else {
            "none"
        },
        graph_prune_fraction = as.numeric(prune),
        graph_prune_min_degree = as.integer(
            fast_knn_umap_prune_min_degree(k)
        )
    )
}

fast_knn_umap_config <- function(n, k, backend) {
    backend <- resolve_backend_request(backend, need_embedding = TRUE)
    defaults <- umap_size_defaults(n, k)
    base <- list(
        method = "umap",
        preset = defaults$preset,
        optimizer = defaults$preset,
        epoch_source = defaults$epoch_source,
        n_epochs = as.integer(defaults$n_epochs),
        min_dist = 0.01,
        negative_sample_rate = 5L,
        repulsion_strength = 1,
        learning_rate = 1,
        spectral_n_iter = as.integer(defaults$spectral_n_iter),
        spectral_rule = defaults$spectral_rule,
        init_scale = NA_real_,
        graph_mode = "native_csr_graph",
        optimizer_math = "clean_atomic_edge_sampler",
        checkpoint_scope = "none",
        resume_supported = FALSE,
        n = as.integer(n),
        k = as.integer(k),
        n_threads = as.integer(umap_default_threads(n, k)),
        backend = if (backend == "auto") "cpu" else backend
    )
    c(base, umap_graph_config(k))
}

fast_knn_umap_graph_scales <- function(k) {
    k <- as.integer(k)
    if (length(k) != 1L || is.na(k) || k < 1L) {
        return(1L)
    }
    k
}

fast_knn_umap_mid_near_count <- function(k) {
    0L
}

fast_knn_umap_mid_near_weight <- function(k) {
    0
}

fast_knn_umap_prune_fraction <- function(k) {
    0
}

fast_knn_umap_prune_min_degree <- function(k) {
    k <- as.integer(k)
    if (length(k) != 1L || is.na(k) || k < 1L) {
        return(1L)
    }
    if (k < 30L) {
        return(as.integer(max(2L, k)))
    }
    if (k < 50L) {
        return(15L)
    }
    if (k < 150L) {
        return(20L)
    }
    24L
}

compute_umap_connectivity <- function(
    indices, col_start, n_neighbors, n_threads = 1L,
    neighbor_corrections = NULL
) {
    tryCatch(
        knn_connectivity_range_cpp(
            indices, as.integer(col_start), as.integer(n_neighbors),
            as.integer(n_threads), neighbor_corrections
        ),
        error = function(e) {
            if (!is.null(neighbor_corrections)) stop(e)
            structure(
                list(),
                error = conditionMessage(e)
            )
        }
    )
}

record_umap_connectivity <- function(cfg, stats) {
    error <- attr(stats, "error")
    if (!is.null(error)) {
        cfg$spectral_connectivity_checked <- FALSE
        cfg$spectral_connectivity_error <- error
        return(cfg)
    }
    cfg$spectral_connectivity_checked <- TRUE
    cfg$spectral_connectivity_threads <- stats$threads
    cfg$graph_connected <- isTRUE(stats$connected)
    cfg$graph_component_count <- as.integer(stats$component_count)
    cfg$graph_largest_component_fraction <- as.numeric(
        stats$largest_component_fraction
    )
    cfg$graph_largest_component_size <- as.integer(stats$largest_component_size)
    cfg$graph_singleton_count <- as.integer(stats$singleton_count)
    cfg$graph_invalid_edge_count <- as.double(stats$invalid_edge_count)
    cfg
}

select_umap_spectral_iterations <- function(cfg, n, k) {
    base_iter <- if (k <= 15L) 30L else 20L
    selected_iter <- base_iter
    reason <- "connected_graph"
    component_limit <- max(2L, as.integer(ceiling(n / 10000)))
    many_components <- cfg$graph_component_count > component_limit
    if (cfg$graph_invalid_edge_count > 0L) {
        selected_iter <- max(selected_iter, 25L)
        reason <- "invalid_knn_edges"
    }
    if (cfg$graph_largest_component_fraction < 0.98 || many_components) {
        selected_iter <- max(selected_iter, 30L)
        reason <- "fragmented_graph"
    } else if (!isTRUE(cfg$graph_connected) ||
        cfg$graph_largest_component_fraction < 0.995) {
        selected_iter <- max(selected_iter, 25L)
        reason <- "mildly_disconnected_graph"
    }

    cfg$spectral_base_n_iter <- as.integer(base_iter)
    cfg$spectral_n_iter <- as.integer(selected_iter)
    cfg$spectral_rule <- "connectivity_adaptive_large"
    cfg$spectral_connectivity_reason <- reason
    cfg
}

apply_umap_connectivity_spectral_rule <- function(
    cfg, indices, col_start = 0L,
    n_neighbors = ncol(indices) - col_start, neighbor_corrections = NULL,
    timing = NULL
) {
    n <- nrow(indices)
    if (n < 10000L) {
        cfg$spectral_connectivity_checked <- FALSE
        return(cfg)
    }
    if (!is.null(timing)) started <- proc.time()[["elapsed"]]
    stats <- compute_umap_connectivity(
        indices, col_start, n_neighbors, cfg$n_threads %||% 1L,
        neighbor_corrections
    )
    if (!is.null(timing)) timing$connectivity <- proc.time()[["elapsed"]] -
        started
    cfg <- record_umap_connectivity(cfg, stats)
    if (!isTRUE(cfg$spectral_connectivity_checked)) {
        return(cfg)
    }
    select_umap_spectral_iterations(
        cfg,
        n,
        as.integer(n_neighbors)
    )
}

prepare_spectral_knn_input <- function(
    indices,
    distances,
    col_start,
    n_neighbors
) {
    if (!is.matrix(indices)) indices <- as.matrix(indices)
    if (!is.matrix(distances)) distances <- as.matrix(distances)
    if (!is.integer(indices)) storage.mode(indices) <- "integer"
    if (!identical(typeof(distances), "double")) {
        storage.mode(distances) <- "double"
    }
    col_start <- as.integer(col_start)
    n_neighbors <- n_neighbors %||%
        (ncol(indices) - col_start)
    list(
        indices = indices,
        distances = distances,
        col_start = col_start,
        n_neighbors = as.integer(n_neighbors)
    )
}

materialize_spectral_knn <- function(input) {
    complete <- input$col_start == 0L &&
        input$n_neighbors == ncol(input$indices)
    if (complete) {
        return(input)
    }
    knn <- materialize_knn_range(
        input$indices,
        input$distances,
        input$col_start,
        input$n_neighbors
    )
    list(
        indices = knn$indices,
        distances = knn$distances,
        col_start = 0L,
        n_neighbors = ncol(knn$indices)
    )
}

spectral_umap_threads <- function(n_threads) {
    limit <- if (is.null(n_threads)) 32L else 40L
    if (is.null(n_threads)) {
        n_threads <- parallel::detectCores(logical = FALSE)
    }
    n_threads <- as.integer(n_threads)
    if (length(n_threads) != 1L ||
        is.na(n_threads) ||
        !is.finite(n_threads) ||
        n_threads < 1L) {
        n_threads <- 1L
    }
    max(1L, min(limit, n_threads))
}

run_spectral_knn_gpu <- function(input, n_components, n_iter,
                                    seed, backend) {
    input <- materialize_spectral_knn(input)
    available <- if (backend == "cuda") {
        embedding_cuda_available_cpp()
    } else {
        embedding_metal_available_cpp()
    }
    if (!available) {
        stop(backend, " spectral initialization is unavailable.",
            call. = FALSE
        )
    }
    if (backend == "metal" &&
        !as.integer(n_components) %in% c(2L, 3L)) {
        stop("metal spectral initialization supports 2D or 3D.",
            call. = FALSE)
    }
    if (backend == "cuda" &&
        !as.integer(n_components) %in% c(2L, 3L)) {
        stop("cuda spectral initialization supports 2D or 3D.",
            call. = FALSE)
    }
    fun <- if (backend == "cuda") {
        spectral_knn_init_cuda_cpp
    } else {
        spectral_knn_init_metal_cpp
    }
    out <- fun(
        input$indices,
        input$distances,
        as.integer(n_components),
        as.integer(n_iter),
        as.integer(seed)
    )
    attr(out, "backend") <- backend
    out
}

run_spectral_knn_cpu <- function(input, n_components, min_dist,
                                    n_iter, n_threads, seed) {
    out <- fast_knn_umap_range_cpp(
        input$indices,
        input$distances,
        input$col_start,
        input$n_neighbors,
        as.integer(n_components),
        0L,
        min_dist,
        0L,
        1,
        1.0,
        as.integer(n_iter),
        as.integer(n_threads),
        NA_real_,
        as.integer(seed),
        FALSE
    )
    attr(out, "backend") <- "cpu"
    out
}

spectral_knn_init <- function(
    indices, distances, n_components = 2L, min_dist = 0.1,
    spectral_n_iter = 50L, seed = 42L, backend = "cpu",
    n_threads = NULL, col_start = 0L, n_neighbors = NULL
) {
    input <- prepare_spectral_knn_input(
        indices,
        distances,
        col_start,
        n_neighbors
    )
    if (backend %in% c("cuda", "metal")) {
        return(run_spectral_knn_gpu(
            input,
            n_components,
            spectral_n_iter,
            seed,
            backend
        ))
    }
    run_spectral_knn_cpu(
        input,
        n_components,
        min_dist,
        spectral_n_iter,
        spectral_umap_threads(n_threads),
        seed
    )
}

#' Run UMAP from precomputed nearest neighbors
#'
#' @param indices Integer matrix of nearest-neighbor indices, one row per
#'   observation, or a KNN object containing `indices` and `distances`.
#'   One-based and zero-based indices are accepted. A self-neighbor first
#'   column is removed automatically. Set `index_base = 0L` in a zero-based
#'   list if no neighbor has ID zero. Otherwise, a list without a zero
#'   is treated as one-based.
#' @param distances Numeric matrix matching `indices`. Leave as `NULL` when
#'   `indices` is a KNN object.
#' @param n_components Output dimensionality. The CPU backend supports positive
#'   dimensions. Metal and CUDA support two- and three-dimensional embeddings.
#' @param seed Integer random seed.
#' @param verbose Print native optimizer progress.
#' @param backend Execution backend: `"cpu"`, `"cuda"`, or `"metal"`.
#' @param n.cores Requested CPU core count. CPU UMAP accepts up to 40 workers
#'   and records requested and configured counts. Individual stages may use
#'   fewer workers when their inputs are small. `NULL` selects a size-aware
#'   default from one to four workers. Native GPU backends ignore this argument.
#' @param graph_mode Graph weighting mode. `"fuzzy"` (the default) uses
#'   standard UMAP fuzzy graph weights. `"binary"` uses a symmetric
#'   unit-weight sensitivity graph.
#' @details
#' This KNN-input function exposes the same deliberately constrained optimizer
#' policy as [umap()]. It reuses the supplied neighbors but still selects
#' epochs, minimum distance, spread, learning rate, repulsion strength,
#' negative-sample rate, spectral iterations, and backend update mode
#' internally. The resolved configuration, including `native_optimizer_workers`
#' for CPU fits, is attached as
#' `attr(layout, "fastEmbedR_config")`. Pass an object from [umap_init()] to
#' reuse both the prepared graph and package-native initialization. Prepared
#' CUDA graph reuse currently supports two dimensions; ordinary KNN CUDA fits
#' also support three. This API is
#' intended for fixed-boundary comparisons and repeated seeds, not arbitrary
#' UMAP hyperparameter sweeps.
#'
#' For a resident 2D fuzzy fit from host KNN matrices with float32
#' distances and explicit CUDA devices, the coordinated NCCL route
#' builds the graph on CUDA when the graph and workspace fit.
#' Each GPU solves one block of rows.
#' When memory permits, GPUs exchange reverse edges and retain forward
#' edges until the graph is assembled. Otherwise the implementation stages
#' incoming edges in host RAM. Both routes retain the fuzzy graph across
#' initialization and optimization. Inspect `graph_build$routing` in the
#' resolved configuration for the route used. CUDA transfers between
#' devices may use host memory when peer access is unavailable.
#' @return An embedding matrix with `nrow(indices)` rows and `n_components`
#'   columns. Float32 KNN input returns a `float::float32` layout; ordinary R
#'   input returns a numeric matrix. Resolved settings are stored in
#'   `attr(layout, "fastEmbedR_config")`. Prepared resident graphs may be
#'   reused for a new fit, but cannot checkpoint or resume optimizer epochs.
#' @examples
#' x <- scale(as.matrix(iris[, 1:4]))
#' d <- as.matrix(stats::dist(x))
#' diag(d) <- Inf
#' k <- 10L
#' idx <- t(apply(d, 1L, order))[, seq_len(k), drop = FALSE]
#' dst <- matrix(
#'     d[cbind(rep(seq_len(nrow(d)), each = k), as.vector(t(idx)))],
#'     nrow = nrow(d), byrow = TRUE
#' )
#' layout <- umap_knn(idx, dst, seed = 1)
#' plot(layout, pch = 21, bg = iris$Species)
#' @export
#' @keywords internal
#' @param ... Reserved. Graph storage is selected automatically.
umap_knn <- function(indices,
                        distances = NULL,
                        n_components = 2L,
                        seed = 42L,
                        verbose = FALSE,
                        backend = NULL,
                        n.cores = NULL,
                        graph_mode = c("fuzzy", "binary"),
                        devices = NULL, ...) {
    if (...length()) umap_unused_controls(...names())
    fast_knn_umap(
        indices,
        distances,
        n_components = n_components,
        seed = seed,
        verbose = verbose,
        backend = backend,
        n_threads = n.cores,
        graph_mode = graph_mode,
        devices = devices
    )
}

# Internal orchestration helpers for KNN-input UMAP.

# Prepared objects bypass graph reconstruction and retain their stored layout.

run_prepared_umap_input <- function(prepared, n_components, seed,
                                    verbose, backend, n_threads,
                                    n_epochs) {
    fast_knn_umap_prepared_core(
        prepared,
        n_components = n_components,
        seed = seed,
        verbose = verbose,
        backend = backend,
        n_threads = n_threads,
        n_epochs = n_epochs
    )
}

dispatch_prepared_umap_input <- function(
    indices, distances, n_components, seed, verbose,
    backend, n_threads, n_epochs
) {
    initialization <- inherits(
        indices,
        "fastEmbedR_umap_initialization"
    )
    prepared_input <- inherits(indices, "fastEmbedR_umap_prepared")
    if (!initialization && !prepared_input) {
        return(list(handled = FALSE, layout = NULL))
    }
    if (!is.null(distances)) {
        stop("Do not pass `distances` with a prepared UMAP input.",
            call. = FALSE
        )
    }
    if (initialization) {
        prepared <- indices$prepared
        prepared$initialization <- indices$layout
        prepared$initialization_parameters <- indices$parameters
    } else {
        prepared <- indices
    }
    layout <- run_prepared_umap_input(
        prepared, n_components, seed, verbose,
        backend, n_threads, n_epochs
    )
    list(handled = TRUE, layout = layout)
}

# Parameter profiling is isolated from graph construction and optimization.
profile_umap_knn_parameters <- function(cfg, indices, distances, knn) {
    knn$indices <- indices
    knn$distances <- distances
    policy <- tryCatch(
        prepared_umap_auto_policy(knn, cfg),
        error = function(e) list(error = conditionMessage(e))
    )
    apply_prepared_umap_policy(cfg, policy)
}

apply_umap_thread_override <- function(cfg, n_threads) {
    if (is.null(n_threads)) {
        n_threads <- getOption("n.cores", NULL)
        if (is.null(n_threads)) {
            cfg$n.cores_requested <- cfg$n_threads
            cfg$n.cores_effective <- cfg$n_threads
            return(cfg)
        }
    }
    n_threads <- resolve_n_cores(n_threads)
    cfg$n.cores_requested <- as.integer(n_threads)
    limit <- if (identical(cfg$backend, "cpu")) 40L else 32L
    cfg$n_threads <- min(limit, n_threads)
    cfg$n.cores_effective <- cfg$n_threads
    cfg
}

base_host_umap_config <- function(indices, distances, knn, backend,
                                    n_threads, n_epochs, graph_mode) {
    cfg <- fast_knn_umap_config(nrow(indices), knn$n_neighbors, backend)
    cfg <- profile_umap_knn_parameters(
        cfg, indices, distances, knn
    )
    cfg <- apply_umap_thread_override(cfg, n_threads)
    cfg$input_had_self <- isTRUE(knn$has_self)
    cfg$knn_col_start <- as.integer(knn$col_start)
    cfg$knn_n_neighbors <- as.integer(knn$n_neighbors)
    cfg$knn_materialized <- isTRUE(knn$materialized)
    cfg$knn_backend <- knn$input_backend
    cfg$graph_mode <- graph_mode
    cfg$sgd_loop <- "csr_float32_contiguous_inplace"

    if (!is.null(n_epochs)) {
        cfg$n_epochs <- validate_epoch_count(n_epochs)
        cfg$preset <- "internal_epoch_override"
        cfg$epoch_source <- "internal_override"
    }
    apply_umap_connectivity_spectral_rule(
        cfg,
        indices,
        col_start = knn$col_start,
        n_neighbors = knn$n_neighbors
    )
}

run_host_umap_pilot <- function(cfg, indices, distances,
                                config_override, n_epochs, seed) {
    should_run <- fast_knn_umap_should_auto_pilot(
        cfg = cfg,
        indices = indices,
        config_override = config_override,
        n_epochs = n_epochs
    )
    if (!should_run) {
        return(list(
            status = "skipped",
            reason = fast_knn_umap_auto_pilot_skip_reason(
                cfg, indices, config_override, n_epochs
            )
        ))
    }
    tryCatch(
        auto_umap_knn_pilot_tune(
            indices, distances,
            seed = seed,
            full_n = nrow(indices),
            pilot_min_n = fast_knn_umap_auto_pilot_min_n(),
            pilot_max_n = fast_knn_umap_auto_pilot_max_n(),
            pilot_max_configs = fast_knn_umap_auto_pilot_max_configs(),
            use_cache = fast_knn_umap_auto_pilot_use_cache(),
            cache_dir = getOption(
                "fastEmbedR.knn_pilot_cache_dir", NULL
            ),
            force_recompute = isTRUE(getOption(
                "fastEmbedR.knn_pilot_force_recompute", FALSE
            ))
        ),
        error = function(e) {
            list(status = "failed", reason = conditionMessage(e))
        }
    )
}

apply_host_umap_pilot <- function(cfg, pilot) {
    cfg$auto_knn_pilot_status <- pilot$status
    cfg$auto_knn_pilot_reason <- pilot$reason
    if (pilot$status == "success" &&
        !is.null(pilot$config_override)) {
        cfg <- apply_fast_knn_umap_config_override(
            cfg,
            pilot$config_override
        )
    }
    cfg
}

configure_host_knn_umap <- function(
    indices, distances, knn, backend, n_threads, n_epochs,
    config_override, graph_mode, seed
) {
    cfg <- base_host_umap_config(
        indices, distances, knn, backend,
        n_threads, n_epochs, graph_mode
    )
    pilot <- run_host_umap_pilot(
        cfg, indices, distances, config_override, n_epochs, seed
    )
    cfg <- apply_host_umap_pilot(cfg, pilot)
    apply_fast_knn_umap_config_override(cfg, config_override)
}

# GPU host-input paths materialize the selected KNN range exactly once.
materialize_umap_gpu_knn <- function(indices, distances, knn, cfg) {
    needs_materialization <- knn$col_start != 0L ||
        knn$n_neighbors != ncol(indices)
    if (!needs_materialization) {
        cfg$knn_materialized_for_gpu <- FALSE
        return(list(indices = indices, distances = distances, cfg = cfg))
    }

    materialized <- materialize_knn_range(
        indices,
        distances,
        knn$col_start,
        knn$n_neighbors
    )
    cfg$knn_materialized_for_gpu <- TRUE
    cfg$knn_col_start <- 0L
    cfg$knn_n_neighbors <- ncol(materialized$indices)
    list(
        indices = materialized$indices,
        distances = materialized$distances,
        cfg = cfg
    )
}

initialize_umap_gpu_host_knn <- function(indices, distances, cfg,
        graph_mode, seed, n_components) {
    if (cfg$backend == "cuda") {
        cfg$init_backend_reason <- "CUDA uses the optimizer's resident CSR."
        return(list(init = NULL, cfg = cfg))
    }
    if (identical(graph_mode, "binary")) {
        cfg$init_backend <- "pending_binary_csr"
        cfg$init_backend_reason <- paste(
            "Binary UMAP initializes from the same unit-weight CSR graph used",
            "by the optimizer."
        )
        return(list(init = NULL, cfg = cfg))
    }
    if (cfg$backend == "metal" &&
        (umap_csr_needs_wide(nrow(indices), ncol(indices)) ||
            is_float32_matrix(distances) ||
            isTRUE(getOption("fastEmbedR.metal_umap_init_from_csr")) ||
            isTRUE(getOption("fastEmbedR.metal_umap_csr_spectral")))) {
        cfg$init_backend_reason <- "Initialize from the optimizer's CSR graph."
        return(list(init = NULL, cfg = cfg))
    }
    started <- proc.time()[[3L]]
    init_distances <- if (is_float32_matrix(distances)) {
        matrix(
            as.numeric(distances),
            nrow = nrow(indices),
            ncol = ncol(indices)
        )
    } else {
        distances
    }
    init <- spectral_knn_init(
        indices,
        init_distances,
        n_components = n_components,
        min_dist = cfg$min_dist,
        spectral_n_iter = cfg$spectral_n_iter,
        seed = seed,
        backend = "cpu",
        n_threads = cfg$n_threads
    )
    init <- scale_embedding_sdev_r(init, cfg$init_scale)
    cfg$initialization_elapsed_sec <- proc.time()[[3L]] - started
    cfg$init_backend <- attr(init, "backend")
    cfg$init_backend_reason <- "Initialize from KNN on the CPU."
    list(init = init, cfg = cfg)
}

# CSR graph construction and initialization are shared by all host-KNN paths.
build_umap_csr_state <- function(indices,
                                    distances,
                                    col_start,
                                    n_neighbors,
                                    cfg,
                                    graph_mode,
                                    n_components,
                                    seed,
                                    init = NULL) {
    started <- proc.time()[[3L]]
    graph <- umap_build_csr_graph(
        indices,
        distances,
        as.integer(col_start),
        as.integer(n_neighbors),
        as.integer(n_neighbors),
        as.integer(cfg$n_threads),
        graph_mode = graph_mode,
        allow_wide = cfg$backend %in% c("cpu", "metal") &&
            n_components %in% c(2L, 3L),
        compact_cpu = cfg$backend == "cpu" && n_components %in% c(2L, 3L),
        compact_metal = cfg$backend == "metal",
        pair_cpu = cfg$backend == "cpu"
    )
    cfg$graph_elapsed_sec <- proc.time()[[3L]] - started
    if (is.null(init)) {
        started <- proc.time()[[3L]]
        init <- umap_init_from_csr_graph(
            graph,
            n_components = n_components,
            cfg = cfg,
            seed = seed,
            verbose = FALSE
        )
        cfg$initialization_elapsed_sec <- proc.time()[[3L]] - started
        cfg$init_backend <- attr(init, "backend")
        cfg <- record_cuda_spectral(cfg, attr(init, "cuda_spectral"))
        cfg$metal_initialization_allocated_bytes <-
            attr(init, "metal_spectral_buffer_bytes")
    }
    cfg$graph_nnz <- as.double(graph$nnz)
    cfg$csr_offset_dtype <- graph$offset_dtype
    cfg$graph_max_weight <- as.numeric(graph$max_weight)
    cfg$graph_cuda_like_width <- graph$cuda_like_width
    cfg$graph_builder <- graph$graph_builder
    list(graph = graph, init = init, cfg = cfg)
}

# Backend dispatch is intentionally separate from graph and policy setup.
optimize_umap_gpu_csr <- function(graph, init, cfg, backend, seed) {
    if (identical(backend, "metal")) {
        out <- optimize_prepared_umap_metal(graph, init, cfg, seed)
        cfg$metal_graph_input <- attr(out, "metal_graph_input")
        cfg$metal_csr_width <- attr(out, "metal_csr_width")
        cfg$metal_truncated_edges <- attr(out, "metal_truncated_edges")
        cfg$metal_cpu_warm_epochs <- attr(out, "metal_cpu_warm_epochs")
        cfg$metal_gpu_epochs <- attr(out, "metal_gpu_epochs")
        cfg$metal_optimizer_pipeline <- attr(
            out, "metal_optimizer_pipeline"
        )
        cfg$metal_allocated_bytes_observed <-
            attr(out, "metal_allocated_bytes_observed")
        cfg$metal_effective_learning_rate <-
            attr(out, "metal_effective_learning_rate")
        cfg <- record_metal_optimizer_policy(cfg, out)
        return(list(layout = out, cfg = cfg))
    }

    if (identical(backend, "cuda")) {
        out <- umap_cuda_optimize_csr_cpp(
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
            0L
        )
        cfg$cuda_schedule_bytes <- attr(out, "cuda_schedule_bytes")
        return(list(layout = out, cfg = cfg))
    }

    stop("Unsupported native GPU UMAP backend.", call. = FALSE)
}

configure_gpu_host_umap <- function(
    cfg, indices, distances, init, graph_mode, backend, n_components
) {
    cfg$graph_prep_backend <- paste0("cpu_", graph_mode, "_csr")
    cfg$graph_storage <- if (backend == "cuda")
        "cpu_csr_uploaded_to_cuda" else "cpu_csr_packed_to_metal"
    cfg$gpu_transfer_policy <- if (backend == "cuda" && is.null(init)) {
        "cuda_spectral_cache_then_optimizer_upload"
    } else "single_upload_optimizer"
    staged <- backend == "metal" && n_components == 2L
    cfg$gpu_optimizer_mode <- if (staged) {
        "ordered_cpu_warm_metal_atomic"
    } else if (backend == "metal") {
        "clean_linear_atomic_inplace"
    } else {
        "atomic_coo"
    }
    cfg$gpu_optimizer_update_rule <- if (staged) {
        "cpu_ordered_then_native_metal_csr_atomic"
    } else if (backend == "metal") {
        "native_metal_csr_clean_linear_atomic_inplace_edge_update"
    } else {
        "native_cuda_atomic_coo_umap_schedule"
    }
    cfg$gpu_optimizer_schedule <- if (staged) {
        "shared_linear_decay_cpu_warm_metal_finish"
    } else if (backend == "metal") {
        "clean_edge_probability_linear_decay"
    } else {
        "coo_epochs_per_sample"
    }
    cfg$gpu_epochs_per_command <- if (backend == "metal")
        64L else NA_integer_
    cfg$gpu_initial_backend <- backend
    cfg$optimizer_backend <- backend
    cfg <- add_gpu_transfer_metadata(
        cfg, indices, distances,
        init = init,
        n = nrow(indices), n_components = n_components,
        objective = "umap"
    )
    cfg$backend <- backend
    cfg$gpu_umap_path <- if (backend == "cuda") {
        "cuda_fuzzy_graph_atomic"
    } else {
        "metal_atomic_inplace"
    }
    cfg$gpu_initial_epochs <- as.integer(cfg$n_epochs)
    cfg
}

finish_gpu_host_umap <- function(state, backend, seed, distances) {
    started <- proc.time()[[3L]]
    optimized <- optimize_umap_gpu_csr(
        state$graph,
        state$init,
        state$cfg,
        backend,
        seed
    )
    if (backend == "cuda") {
        optimized$cfg$optimization_elapsed_sec <- proc.time()[[3L]] - started
    }
    layout <- finalize_embedding_layout(
        optimized$layout,
        "UMAP",
        return_float32 = is_float32_matrix(distances)
    )
    attr(layout, "fastEmbedR_config") <-
        public_core_config(optimized$cfg)
    layout
}

run_umap_cuda_host_fused <- function(
    indices, distances, cfg, graph_mode, seed, n_components
) {
    fused <- if (is_float32_matrix(distances)) {
        knn_umap_cuda_fused_float_cpp
    } else {
        knn_umap_cuda_fused_cpp
    }
    layout <- fused(
        indices, distances, as.integer(cfg$n_epochs),
        as.integer(cfg$negative_sample_rate), cfg$learning_rate,
        cfg$min_dist, cfg$repulsion_strength,
        as.integer(cfg$spectral_n_iter), as.integer(seed), 0L,
        as.integer(n_components), identical(graph_mode, "binary")
    )
    cfg$init_backend <- "cuda_fused_diffusion"
    cfg$optimizer_backend <- "cuda"
    cfg$graph_prep_backend <- paste0(
        "cuda_", graph_mode, "_union_device"
    )
    cfg$graph_storage <- "native_cuda_device_csr"
    cfg$graph_nnz <- attr(layout, "cuda_union_edges")
    cfg$cuda_graph_bytes <- attr(layout, "cuda_union_bytes")
    cfg$gpu_transfer_policy <- "host_knn_uploaded_once"
    cfg$gpu_umap_path <- "cuda_host_knn_fused_row_warp"
    cfg$gpu_optimizer_mode <- "row_warp_atomic_tail"
    timings <- attr(layout, "cuda_umap_stage_timing")
    cfg$graph_elapsed_sec <- timings$graph
    cfg$initialization_elapsed_sec <- timings$initialization
    cfg$optimization_elapsed_sec <- timings$optimization
    layout <- finalize_embedding_layout(
        layout, "UMAP", return_float32 = is_float32_matrix(distances)
    )
    attr(layout, "fastEmbedR_config") <- public_core_config(cfg)
    layout
}

run_umap_gpu_host_knn <- function(
    indices, distances, knn, cfg, n_components, graph_mode, seed
) {
    if (!n_components %in% c(2L, 3L)) {
        stop("Native GPU UMAP supports 2D or 3D output.",
            call. = FALSE)
    }
    materialized <- materialize_umap_gpu_knn(
        indices, distances, knn, cfg
    )
    bytes <- if (is_float32_matrix(materialized$distances)) 4L else 8L
    if (cfg$backend == "cuda" && (n_components == 3L ||
        !is.finite(cfg$init_scale) &&
        umap_resident_cpu_needs_compact(nrow(materialized$indices),
            ncol(materialized$indices), materialized$cfg$n_threads,
            distance_bytes = bytes))) {
        return(run_umap_cuda_host_fused(materialized$indices,
            materialized$distances, materialized$cfg, graph_mode, seed,
            n_components))
    }
    initialized <- initialize_umap_gpu_host_knn(
        materialized$indices, materialized$distances,
        materialized$cfg, graph_mode, seed, n_components
    )
    backend <- initialized$cfg$backend
    cfg <- configure_gpu_host_umap(
        initialized$cfg, materialized$indices,
        materialized$distances, initialized$init,
        graph_mode, backend, n_components
    )
    state <- build_umap_csr_state(
        materialized$indices,
        materialized$distances,
        col_start = 0L,
        n_neighbors = ncol(materialized$indices),
        cfg = cfg,
        graph_mode = graph_mode,
        n_components = n_components,
        seed = seed,
        init = initialized$init
    )
    finish_gpu_host_umap(state, backend, seed,
        materialized$distances)
}

run_umap_cpu_generic <- function(indices, distances, knn, cfg,
                                    n_components, graph_mode, seed, verbose) {
    graph <- umap_build_csr_graph(
        indices, distances, as.integer(knn$col_start),
        as.integer(knn$n_neighbors), as.integer(knn$n_neighbors),
        as.integer(cfg$n_threads),
        graph_mode = graph_mode, pair_cpu = n_components == 3L
    )
    cfg <- add_gpu_transfer_metadata(
        cfg, indices, distances,
        n = nrow(indices),
        n_components = n_components, objective = "umap"
    )
    cfg$init_backend <- paste0("cpu_", graph_mode, "_csr")
    cfg$graph_prep_backend <- cfg$init_backend
    cfg$graph_storage <- if (isTRUE(graph$reciprocal))
        "cpu_fuzzy_reciprocal" else cfg$graph_prep_backend
    cfg$graph_nnz <- as.double(graph$nnz)
    cfg$graph_max_weight <- as.numeric(graph$max_weight)
    cfg$graph_cuda_like_width <- graph$cuda_like_width
    cfg$graph_builder <- graph$graph_builder
    cfg$optimizer_mode <- "csr_dimension_generic"
    cfg$optimizer_schedule <- paste0(
        "epochs_per_sample_", graph_mode, "_csr"
    )
    layout <- fast_knn_umap_csr_cpp(
        graph$offsets, graph$neighbors, graph$weights,
        as.integer(n_components), as.integer(cfg$n_epochs),
        cfg$min_dist, as.integer(cfg$negative_sample_rate),
        cfg$learning_rate, cfg$repulsion_strength,
        as.integer(cfg$spectral_n_iter), as.integer(cfg$n_threads),
        cfg$init_scale, as.integer(seed), isTRUE(verbose),
        pairs = isTRUE(graph$reciprocal)
    )
    cfg$native_optimizer_workers <- attr(layout, "native_optimizer_workers")
    layout <- finalize_embedding_layout(
        layout, "UMAP",
        return_float32 = is_float32_matrix(distances)
    )
    attr(layout, "fastEmbedR_config") <- public_core_config(cfg)
    layout
}

configure_umap_cpu_2d <- function(state, graph_mode,
        n_components = 2L) {
    return_float32 <- is_float32_matrix(state$distances)
    state <- build_umap_csr_state(
        state$indices, state$distances,
        col_start = state$knn$col_start,
        n_neighbors = state$knn$n_neighbors, cfg = state$cfg,
        graph_mode = graph_mode, n_components = n_components,
        seed = state$seed
    )
    state$return_float32 <- return_float32
    cfg <- state$cfg
    init_backend <- cfg$init_backend
    cfg$init_backend <- NULL
    cfg$init_backend <- init_backend
    cfg$graph_prep_backend <- if (identical(graph_mode, "binary")) {
        "cpu_binary_csr"
    } else {
        "cpu_fuzzy_csr"
    }
    cfg$graph_storage <- if (isTRUE(state$graph$reciprocal))
        "cpu_fuzzy_reciprocal" else cfg$graph_prep_backend
    cfg$optimizer_mode <- "csr_epoch_schedule"
    cfg$optimizer_schedule <- if (identical(graph_mode, "binary")) {
        "epochs_per_sample_binary_csr"
    } else {
        "epochs_per_sample_fuzzy_csr"
    }
    state$cfg <- cfg
    state
}

run_umap_cpu_2d <- function(state, seed, verbose) {
    cfg <- state$cfg
    wide <- identical(state$graph$offset_dtype, "uint64")
    optimizer <- if (wide) {
        cfg$optimizer_mode <- "csr_wide_edge_tiles"
        cfg$optimizer_schedule <- "stateless_edge_tiles"
        fast_knn_umap_csr_wide_init_cpp
    } else {
        fast_knn_umap_csr_init_cpp
    }
    args <- list(
        state$graph$offsets,
        state$graph$neighbors,
        state$graph$weights,
        state$init,
        as.integer(cfg$n_epochs),
        cfg$min_dist,
        as.integer(cfg$negative_sample_rate),
        cfg$learning_rate,
        cfg$repulsion_strength,
        as.integer(cfg$n_threads),
        as.integer(seed))
    if (!wide) args <- c(args, list(isTRUE(verbose),
        pairs = isTRUE(state$graph$reciprocal)))
    layout <- do.call(optimizer, args)
    cfg$native_optimizer_workers <- attr(layout, "native_optimizer_workers")
    layout <- finalize_embedding_layout(
        layout,
        "UMAP",
        return_float32 = state$return_float32
    )
    attr(layout, "fastEmbedR_config") <- public_core_config(cfg)
    layout
}

run_umap_cpu_host_knn <- function(indices, distances, knn, cfg,
                                    n_components, graph_mode, seed,
                                    verbose) {
    cfg$graph_prep_backend <- "cpu"
    wide_bound <- 2 * as.double(nrow(indices)) *
        as.double(knn$n_neighbors) > .Machine$integer.max
    if (n_components != 2L && !(
        n_components == 3L && wide_bound)) {
        return(run_umap_cpu_generic(
            indices, distances, knn, cfg, n_components,
            graph_mode, seed, verbose
        ))
    }
    state <- list(
        indices = indices, distances = distances, knn = knn,
        cfg = cfg, seed = seed
    )
    state <- configure_umap_cpu_2d(state, graph_mode,
        n_components = n_components)
    run_umap_cpu_2d(state, seed, verbose)
}

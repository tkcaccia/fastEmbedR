#' Run opinionated fixed-policy UMAP from data or precomputed KNN
#'
#' `umap()` is a small convenience wrapper. If `data` is already a list of KNN
#' `indices` and `distances`, it calls [umap_knn()] directly. Otherwise it
#' preprocesses the data, computes KNN once with the selected backend,
#' and embeds from that KNN graph.
#'
#' @param data Numeric matrix/data frame, `float::float32` matrix,
#'   [massive_matrix()] descriptor, prepared file-backed fuzzy or binary graph,
#'   a list containing KNN `indices` and `distances`, or a validated
#'   [massive_knn_graph()] with Euclidean distances.
#' @param n_neighbors Number of non-self neighbors. `NULL` chooses the package
#'   default for the data size.
#' @param n_components Output dimensionality. The CPU backend supports positive
#'   dimensions. Metal and CUDA support two- and three-dimensional embeddings.
#' @param standardize Center and scale columns before KNN when `data` is a
#'   matrix. Defaults to `FALSE` so one-call results match a KNN object computed
#'   from the supplied matrix.
#' @param pca_dims Optional PCA dimension before KNN.
#' @param metric KNN distance metric for one-call matrix input: `"euclidean"`,
#'   `"cosine"`, or `"correlation"`.
#' @param nn Optional precomputed KNN result for resident matrix input, with
#'   one row per observation. By default all non-self neighbors are used.
#'   Explicit `n_neighbors` selects the first requested host KNN columns and
#'   must not exceed the available width. GPU-resident KNN requires an exact
#'   width match. Set `index_base = 0L` in zero-based lists passed as `data`
#'   or `nn` when no neighbor has ID zero. In
#'   EXPERIMENTAL `massive = "landmark"` mode, a previous massive landmark
#'   embedding reuses its saved selection and query-to-landmark KNN. Its
#'   source, reference, neighbor count, and backend must match.
#' @param seed Random seed.
#' @param backend Execution backend: `"cpu"`, `"cuda"`, or `"metal"`. CPU KNN
#'   uses faissR Flat exact search below 5,000 rows, FAISS HNSW for larger
#'   Euclidean searches, and faissR HNSW for other supported metrics.
#'   For Metal and CUDA, faissR selects an eligible search method as described
#'   in [precompute_knn()]. Resident CUDA fits can request multiple devices.
#'   Resident 2D Metal fits with at least 100,000 rows and integer CSR
#'   offsets optimize a compact edge list on Metal for all epochs.
#'   Smaller 2D fits with ordinary CSR rows use one CPU thread for the
#'   first half of the epochs, then Metal for the remaining epochs.
#'   Stage counts are recorded in `fit$parameters`. Resident 3D Metal UMAP
#'   runs its optimizer on Metal. Other GPU requests must resolve to a
#'   native backend; the package does not relabel CPU work as GPU.
#'   File-backed 2D Metal UMAP uses the compact Metal optimizer from
#'   100,000 rows when the memory and SSD budgets admit it. It caches part
#'   of the packed graph in unified memory and streams any remainder.
#'   Smaller, checkpointed, or 3D fits use the Metal snapshot optimizer
#'   with a one-thread CPU refinement. The fit records the chosen route
#'   and its timing.
#'   Its one-call file-backed route prepares neighbors with faissR's
#'   native Metal search. `fit$pipeline$stage_backend` and `knn_method`
#'   record the KNN and optimizer stages separately.
#' @param n.cores Requested CPU core count. For matrix input, the value is
#'   passed to CPU PCA preprocessing, KNN, and UMAP. Resident CPU UMAP accepts
#'   up to 40 workers and records the native optimizer team as
#'   `native_optimizer_workers`. Individual stages may use fewer workers
#'   when their inputs are small. With `NULL`,
#'   PCA uses `options(n.cores)` (one by default); KNN and UMAP use their
#'   stage defaults. The ordered CPU warm-up, when used by a 2D Metal
#'   fit, uses one thread. Native GPU stages ignore this argument.
#' @param keep_knn Keep KNN matrices or file-backed KNN files in the returned
#'   pipeline. One-call file-backed fits release KNN files after graph
#'   construction when this is `FALSE`.
#' @param graph_mode Graph weighting mode. `"fuzzy"` (the default) uses the
#'   standard UMAP fuzzy graph. `"binary"` uses a symmetric unit-weight graph
#'   as an adjacency-only sensitivity approximation. Both modes support
#'   resident and file-backed input. For a prepared file-backed graph, omit
#'   this argument to use the graph's recorded mode.
#' @param verbose Print progress.
#' @details
#' `umap()` is an opinionated high-throughput UMAP implementation rather than
#' a drop-in interface for every UMAP hyperparameter. The public matrix-input
#' API exposes neighborhood size, distance metric, graph weighting, output
#' dimension, preprocessing, backend, seed, and CPU thread count. In the
#' current release, epochs, minimum distance, spread, learning rate, repulsion
#' strength, negative-sample rate, spectral iteration count, and asynchronous
#' update mode are selected internally. The resolved values and rule names are
#' stored in `fit$parameters`.
#'
#' The resident host-distance policy uses 500 epochs below 10,000 rows and
#' 200 for larger inputs. In the large-input wide-shell profile, a distance
#' coefficient of variation of at least 1 and a median rank-distance ratio
#' of at least 1.25 select minimum distance 0.1, learning rate 1.25, and
#' initialization scale 5. The ratio uses ranks up to 50 and 15, bounded by
#' the available neighbors. Other large profiles with a coefficient of
#' variation of at least 0.60 use 300 epochs. The base settings are minimum
#' distance 0.01 and learning rate 1. Five negative samples, spread 1, and
#' repulsion strength 1 are fixed. Other routes record their effective
#' policies and any supplied initialization. Use
#' [umap_init()] to precompute and reuse package-native initial coordinates,
#' or [umap_knn()] to supply an externally controlled KNN graph. These controls
#' are scientifically consequential; fixing them is a scope
#' decision made to keep one tested objective and update schedule aligned across
#' CPU, Metal, and CUDA. Their update order can differ. These settings are
#' not a claim that the values are universally optimal.
#' Arbitrary `min_dist`, `spread`, epoch, learning-rate, negative-sampling, or
#' optimizer-mode sweeps should use a
#' general-purpose UMAP implementation; fastEmbedR does not claim API or
#' parameter interchangeability with those packages.
#' @return Resident matrix fits return a `fastEmbedR_embedding`; landmark fits
#'   also contain `model` for [project_landmark_model()]. File-backed full
#'   fits and resident saved-graph fits return a [massive_matrix()] descriptor
#'   with output and stage metadata. File-backed landmark projection may
#'   return a `fastEmbedR_massive_projection`. Use [massive_read_rows()] to
#'   inspect bounded output rows.
#' @examples
#' x <- scale(as.matrix(iris[, 1:4]))
#' fit <- umap(x, n_neighbors = 15, seed = 1)
#' plot(fit)
#' @name umap
NULL

validate_umap_request <- function(backend, graph_mode, n_components,
                                    n.cores, keep_knn, target_recall = NULL) {
    backend <- resolve_embedding_backend(backend)
    graph_mode <- match.arg(graph_mode, c("fuzzy", "binary"))
    n_components <- validate_n_components(n_components)
    if (!n_components %in% c(2L, 3L) &&
        backend %in% c("metal", "cuda")) {
        stop("Native GPU UMAP supports 2D or 3D output.",
            call. = FALSE)
    }
    list(
        backend = backend, graph_mode = graph_mode,
        n_components = n_components, n_threads = n.cores,
        keep_knn = isTRUE(keep_knn), target_recall = target_recall
    )
}

validate_resident_umap_output_controls <- function(devices, backend,
        landmarks, output, chunk_rows, memory_limit,
        refinement_epochs, local_refine, local_neighbors,
        overlap_rows, landmark_method, init, layout_storage,
        checkpoint, resume) {
    if (!is.null(devices) &&
        resolve_embedding_backend(backend) != "cuda") stop(
        "Resident `devices` requires CUDA UMAP.",
        call. = FALSE)
    if (landmark_embedding_requested(landmarks)) {
        if (!is.null(refinement_epochs)) {
            epochs <- integer_scalar(refinement_epochs)
            if (is.na(epochs) || epochs < 0L) stop(
                "`refinement_epochs` must be a non-negative integer.",
                call. = FALSE)
        }
        refinement_epochs <- 0L
    } else if (is.null(refinement_epochs)) {
        refinement_epochs <- 0L
    }
    massive_embedding_off(output, chunk_rows, memory_limit,
        refinement_epochs, local_refine, local_neighbors, overlap_rows,
        landmark_method = landmark_method, init = init,
        layout_storage = layout_storage, checkpoint = checkpoint,
        resume = resume)
}

resolve_umap_layout_k <- function(data, cfg) {
    resolved_k <- cfg$knn_n_neighbors %||% cfg$n_neighbors
    if (!is.null(resolved_k) && length(resolved_k) > 0L && !is.na(resolved_k)) {
        return(as.integer(resolved_k))
    }
    if (fastembedr_is_gpu_knn(data)) {
        return(as.integer(fastembedr_gpu_knn_info(data)$k))
    }
    as.integer(coerce_knn_input(data)$n_neighbors)
}

umap_knn_input_fit <- function(data, nn, state, seed, verbose,
                                devices = NULL) {
    if (fastembedr_is_gpu_knn(data)) data <- fastembedr_as_gpu_knn(data)
    provenance <- fastembedr_knn_provenance(data)
    if (!is.null(nn)) {
        stop("When `data` is a KNN object, do not also pass `nn`.",
            call. = FALSE
        )
    }
    timed <- timed_do_call(fast_knn_umap, list(
        indices = data, n_components = state$n_components, seed = seed,
        verbose = verbose, backend = state$backend,
        n_threads = state$n_threads, graph_mode = state$graph_mode,
        devices = devices
    ))
    layout <- timed$value
    cfg <- attr(layout, "fastEmbedR_config")
    metrics <- data.frame(
        method = "umap", n = nrow(layout), p = NA_integer_,
        n_neighbors = resolve_umap_layout_k(data, cfg),
        elapsed = timed$time[["elapsed"]], preprocess_elapsed = 0,
        knn_elapsed = 0, embedding_elapsed = timed$time[["elapsed"]]
    )
    new_embedding_result(
        layout, "umap", metrics,
        c(cfg, list(knn_input_provenance = provenance)),
        rbind(
            preprocess = timed$time * 0, knn = timed$time * 0,
            embedding = timed$time
        ),
        if (state$keep_knn) data else NULL
    )
}

prepare_umap_matrix <- function(data, standardize, pca_dims, seed, backend,
                                n.cores) {
    timed <- timed_do_call(prepare_embedding_data, list(
        data = data, standardize = standardize, pca_dims = pca_dims,
        seed = seed, backend = backend, n.cores = n.cores
    ))
    list(prepared = timed$value, time = timed$time)
}

validate_umap_supplied_knn <- function(nn, backend, n, n_neighbors,
        n_threads = NULL) {
    if (!fastembedr_is_gpu_knn(nn)) {
        nn <- canonical_knn_list(nn)
        knn <- coerce_knn_input(nn, n_threads = n_threads)
        if (nrow(knn$indices) != n) {
            stop("KNN matrix row count must match `nrow(data)`.", call. = FALSE)
        }
        if (is.null(n_neighbors)) {
            n_neighbors <- validate_umap_n_neighbors(knn$n_neighbors, n)
        }
        if (n_neighbors > knn$n_neighbors) {
            stop("`n_neighbors` is larger than the supplied KNN width.",
                call. = FALSE)
        }
        result <- materialize_knn_range(knn$indices, knn$distances,
            knn$col_start, n_neighbors)
        result$metric <- nn$metric %||% attr(nn, "metric", exact = TRUE)
        result$index_base <- nn$index_base %||%
            attr(nn, "index_base", exact = TRUE)
        result$neighbor_repair <- selected_neighbor_repair(nn, n,
            n_neighbors, knn$has_self)
        return(result)
    }
    nn <- fastembedr_as_gpu_knn(nn)
    if (!identical(backend, "cuda")) {
        stop("A GPU-resident KNN object requires `backend = \"cuda\"`.",
            call. = FALSE
        )
    }
    info <- fastembedr_gpu_knn_info(nn)
    if (info$n != n || isTRUE(info$has_self)) {
        stop("Supplied GPU-resident KNN output is incompatible with UMAP.",
            call. = FALSE
        )
    }
    if (info$k != n_neighbors) {
        stop("Supplied GPU KNN width must match `n_neighbors`.", call. = FALSE)
    }
    nn
}

compute_umap_matrix_knn <- function(x, nn, n_neighbors, metric, state,
                                    devices = NULL) {
    engine <- "supplied"
    provenance <- if (is.null(nn)) NULL else
        fastembedr_knn_provenance(nn)
    timed <- system.time({
        result <- if (is.null(nn)) {
            policy <- fastembedr_embedding_nn_policy(
                state$backend, nrow(x), ncol(x),
                state$target_recall, k = n_neighbors, metric = metric,
                allow_cuda_profile = is.null(devices), cuda_devices = devices)
            if (identical(policy$backend, "cuda")) {
                result <- run_faissr_cuda_embedding_knn(
                    x, as.integer(n_neighbors), policy$method, metric,
                    fastembedr_knn_output_type(x, policy$backend),
                    policy$target_recall, devices,
                    prefer_resident = TRUE,
                    cagra_profile = policy$selection$cuda_cagra_profile,
                    n_threads = state$n_threads
                )
                engine <- result$backend_used
                result
            } else {
                engine <- fastembedr_nn_policy_engine(
                    policy, keep_gpu = FALSE, metric = metric
                )
                fastembedr_nn_without_self(
                    x, k = as.integer(n_neighbors),
                    backend = policy$backend, method = policy$method,
                    metric = metric,
                    output = fastembedr_knn_output_type(x, policy$backend),
                    n_threads = state$n_threads, tuning = policy$tuning,
                    target_recall = policy$target_recall
                )
            }
        } else {
            validate_umap_supplied_knn(nn, state$backend, nrow(x),
                n_neighbors, state$n_threads)
        }
    })
    list(knn = result, engine = engine, time = timed,
        provenance = provenance)
}

new_embedding_result <- function(layout, method, metrics, parameters,
                                    timings, knn = NULL, extras = list()) {
    out <- c(list(
        layout = layout, labels = NULL, method = method, metrics = metrics,
        parameters = parameters, timings = timings, knn = knn
    ), extras)
    class(out) <- "fastEmbedR_embedding"
    out
}

assemble_umap_matrix_fit <- function(input, prepared, knn_state,
                                        embedding, state, standardize,
                                        metric) {
    cfg <- attr(embedding$value, "fastEmbedR_config")
    layout <- finalize_embedding_layout(
        embedding$value, "UMAP",
        return_float32 = is_float32_matrix(input) &&
            is_float32_matrix(prepared$prepared$data)
    )
    attr(layout, "fastEmbedR_config") <- cfg
    times <- list(prepared$time, knn_state$time, embedding$time)
    elapsed <- sum(vapply(times, function(x) x[["elapsed"]], numeric(1)))
    metrics <- data.frame(
        method = "umap", n = nrow(layout), p = ncol(prepared$prepared$data),
        n_neighbors = as.integer(state$n_neighbors), elapsed = elapsed,
        preprocess_elapsed = times[[1L]][["elapsed"]],
        knn_elapsed = times[[2L]][["elapsed"]],
        embedding_elapsed = times[[3L]][["elapsed"]]
    )
    params <- c(cfg, list(
        standardize = isTRUE(standardize),
        pca_dims = prepared$prepared$preprocess$pca_dims,
        preprocess = prepared$prepared$preprocess,
        graph_mode = state$graph_mode, metric = metric,
        nn_engine = knn_state$engine,
        target_recall = if (identical(knn_state$engine, "supplied")) {
            NA_real_
        } else state$target_recall,
        nn_backend = knn_state$knn$backend_used %||%
            attr(knn_state$knn, "backend") %||% "supplied"
    ), if (identical(knn_state$engine, "supplied")) {
        list(knn_input_provenance = knn_state$provenance)
    } else list())
    params$neighbor_repair <- knn_state$knn$neighbor_repair
    new_embedding_result(
        layout, "umap", metrics, params,
        rbind(
            preprocess = times[[1L]], knn = times[[2L]],
            embedding = times[[3L]]
        ),
        if (state$keep_knn) knn_state$knn else NULL
    )
}

umap_input_storage <- function(data, landmarks, massive, automatic,
        memory_limit, memory_missing, storage, controls_ok) {
    if (!inherits(data, "fastEmbedR_massive_graph") ||
        !fastembedr_resident_file_requested(data, storage)) {
        return(fastembedr_embedding_storage(data, landmarks, massive,
            automatic, memory_limit, memory_missing, "UMAP", storage,
            controls_ok))
    }
    if (!identical(massive, "off")) stop(
        "Resident graph UMAP cannot use a file-backed `massive` mode.",
        call. = FALSE)
    list(data = data, massive = "out_of_core_graph", resident_graph = TRUE,
        memory_limit = if (memory_missing) fastembedr_memory_option()
            else memory_limit)
}

#' @param landmarks `FALSE` (the default) embeds all observations. A fraction
#'   in `(0, 1)`, a positive landmark count, or explicit row indices enables
#'   landmark embedding followed by fixed-reference projection of the remaining
#'   rows. File-backed landmark mode currently accepts a count only;
#'   fractions and explicit row indices require resident input.
#' @param transform_k Number of landmark neighbors used to project non-landmark
#'   observations. Used only when `landmarks` enables landmarking and defaults
#'   to `n_neighbors`.
#' @param massive `"off"` (default), experimental `"landmark"`,
#'   or `"out_of_core_graph"`. When omitted, a prepared file-backed graph
#'   selects full-graph mode; a file-backed matrix selects a full fit unless
#'   landmarks are supplied. A prepared weighted graph needs file-backed
#'   `init`. Eligible saved KNN inputs compute their own spectral start.
#'   Build the graph with [massive_umap_fuzzy_graph()]. CUDA full-graph fits
#'   keep the 2D or 3D coordinate layout on the selected devices.
#'   Above the signed 32-bit row limit, file-backed CUDA uses the active
#'   device with a supplied `init` that fits in device memory.
#' @param init File-backed 2D or 3D initial coordinates for experimental
#'   full-graph UMAP. A resident CPU graph fit can instead compute its
#'   own spectral initialization in RAM.
#' @param landmark_method Sampling method for experimental landmark mode:
#'   `"reservoir"` (default) or `"random"` for fast random-access storage.
#'   Auto mode uses ordinary UMAP when its conservative memory estimate fits;
#'   otherwise it reports and runs approximate landmark UMAP. The landmark
#'   route requires a file-backed [massive_matrix()] and a new `.f32` output.
#' @param output New `.f32` path for experimental file-backed coordinates.
#'   A one-call full fit writes KNN, a symmetric UMAP graph, and spectral
#'   initialization.
#'   Initialization has separate timing and backend records. CUDA spectral
#'   multiplication caches as much of the graph as the device budget permits
#'   and streams the remaining rows. With several CUDA devices, the first
#'   selected device performs this stage.
#' @param chunk_rows Maximum experimental query rows per batch.
#' @param memory_limit Conservative experimental RAM budget. When omitted for
#'   file-backed input, uses `options(memory_limit = ...)`, or
#'   detected available RAM.
#'   Use `list(ram = "16GB", vram = "8GB")` for separate CUDA budgets.
#' @param storage `"auto"`, `"resident"`, or `"file_backed"`. When omitted,
#'   uses `options(storage = ...)`. Explicit `"resident"` on a
#'   [massive_matrix()] file descriptor loads float32 input after a RAM and
#'   `memory_limit` check; the limit does not bound the subsequent fit.
#'   A validated symmetric fuzzy CSR graph can use `"resident"` with CPU,
#'   `cpu_update = "synchronized"`, and a new `output`.
#'   The optimizer loads one copy of each reciprocal edge and retains the
#'   graph and coordinates in RAM under `memory_limit`. When `init` is
#'   omitted, independent FP64 spectral initialization uses the resident
#'   graph. It batches basis columns to minimize graph passes within the
#'   memory budget, using one scratch column per product. This prepared graph
#'   route accepts exact row counts through `2^32 - 1`.
#'   For a validated [massive_knn_graph()], resident CPU UMAP reads the
#'   neighbor IDs and distances into RAM, applies any saved corrections,
#'   and builds the fuzzy graph before spectral initialization. Use
#'   `cpu_update = "synchronized"`, two or three dimensions, no `init`, and a
#'   new `.f32` output. This requires 32-bit IDs, float32 Euclidean distances,
#'   at most `2^31 - 1` rows and at most 2,048 neighbors per row. The fit
#'   writes only the coordinates. Input loading, fuzzy graph construction
#'   and spectral initialization have separate timings in `fit$resources`.
#' @param target_recall Requested KNN tuning tier: `0.9`, `0.95`, or `0.99`.
#'   `NULL` uses `options(fastEmbedR.target_recall = ...)`, then `0.99`.
#'   Non-default tiers require resident or full file-backed input without
#'   landmarks or supplied KNN. An exact KNN route remains exact.
#' @param checkpoint Save file-backed workflow stages and completed batches.
#'   Resident matrix and saved KNN fits cannot checkpoint or resume.
#'   Resident fits from a prepared fuzzy graph can save completed optimizer
#'   epochs. A one-call
#'   file-backed fit records source-identified stages and uses the
#'   restartable global graph sort, which needs more SSD space than the
#'   default bucketed sort. The paired CUDA graph uses temporary
#'   buckets and checkpoints the completed graph instead.
#' @param resume Continue a matching interrupted file-backed workflow.
#'   Changed input, backend, or fit controls fail without recomputation.
#'   One-call recovery requires a committed stage or native checkpoint;
#'   an incomplete stage with no valid checkpoint fails closed, except that
#'   an incomplete owned spectral output is rebuilt from the verified graph.
#'   A resident saved-graph resume reloads its verified graph into RAM and
#'   continues from the committed optimizer epoch.
#' @param layout_storage `"memory"` (default), `"mmap"` for a writable
#'   CPU mapping, or `"managed"` for CUDA managed-memory coordinates in
#'   experimental full-graph UMAP. CUDA rejects `"mmap"`.
#' @param cpu_update `"sgd"` (default) uses ordered single-worker updates.
#'   `"synchronized"` enables deterministic multicore CPU updates for
#'   full-graph UMAP. Other modes and backends reject this choice.
#'   For a resident graph, each epoch visits successive groups of 1,024-row
#'   blocks in a rotating order. The number of phases is the smaller of
#'   four and the number of blocks, recorded in
#'   `fit$resources$synchronized_phases`. Both directions of a pair use
#'   the same coordinates. With multiple phases, the Euclidean length of
#'   each point's update is bounded per phase by the smaller of four times
#'   the current learning rate and 16 divided by the phase count.
#'   File-backed CPU fits apply a single update per epoch, even if
#'   the graph fits in RAM. Above 1,024 rows its length is limited to
#'   the smaller of 16 and 16 times the current learning rate. This is
#'   the sum of the four phase limits. At most 1,024 rows use a single
#'   phase with a fixed limit of 16 on both storage routes. Different
#'   phase schedules can yield different coordinates with the same seed.
#' @param devices Optional CUDA device indices. For a file-backed fit on
#'   one GPU, leave this argument at `NULL` to update coordinates in place.
#'   An explicit device list, even of length one, requests coordinated
#'   updates using NCCL. Each GPU holds the full layout. The update order
#'   differs, so identical starts and seeds can yield different coordinates.
#'   The coordinated CUDA optimizer bounds each coordinate between
#'   -16 and 16. Distinct observations can reach the same boundary point.
#'   Check the input neighborhoods before interpreting a concentration
#'   at a corner of the layout.
#'   In resident full-data mode,
#'   eligible Euclidean self-KNN with multiple CUDA devices uses faissR
#'   CAGRA and returns host neighbors. See [precompute_knn()] for the
#'   query and reference partitioning rules. Coordinated UMAP computes
#'   edge contributions on each device, sums the fixed-point changes,
#'   and updates disjoint rows before sharing the new coordinates.
#'   The rows of `device_phase_seconds` give elapsed times for edge work
#'   including staging, reduction, owner updates and layout exchange.
#'   Device times overlap and include waits for other ranks.
#'   Other eligible shapes use FAISS GPU Flat or IVF.
#'   In experimental landmark mode, devices
#'   distribute query
#'   projection while reference fitting and KNN use the first device.
#'   Resident landmark mode coordinates the reference fit and shards query
#'   projection across the selected devices. Query KNN is materialized in
#'   host RAM before sharding. Sharded refinement samples negative examples
#'   from the fixed reference rows.
#' @param refinement_epochs Fixed-reference UMAP projection epochs. In
#'   resident landmark mode, the default is 50 and an explicit zero disables
#'   refinement. In experimental file-backed mode, the default is zero on CPU
#'   and CUDA; CUDA currently rejects positive values.
#' @param local_refine Enable EXPERIMENTAL bounded query-to-query graph
#'   refinement in massive landmark mode. Requires CPU and positive epochs.
#' @param local_neighbors Non-self neighbors in each local query window.
#' @param overlap_rows Extra rows on each side of a local query window;
#'   at least `local_neighbors`.
#' @param ef_search CPU HNSW search effort for experimental massive landmark
#'   UMAP. Zero uses the faissR preset. A positive value requires CPU HNSW
#'   and does not guarantee recall; audit the resulting graph separately.
#' @param ... Reserved. Graph storage is selected automatically.
#' @details With a spectral start and an in-memory layout, file-backed
#'   fuzzy UMAP stores each pair once for 2D or 3D on CPU and Metal and
#'   for 2D on CUDA. CUDA spectral initialization uses the first
#'   selected GPU. The coordinated optimizer shares the work across GPUs.
#'   The pair representation applies to Euclidean KNN with a fixed
#'   number of neighbors and 32-bit IDs, from
#'   the matrix workflow or from [massive_knn_graph()]. A single float32
#'   weight represents both directions. Spectral initialization keeps
#'   the original neighbor order. Available RAM and VRAM bound the
#'   graph cache. The output records the representation and cache use.
#'   A supplied KNN is preserved. With checkpointing, graph construction
#'   must finish before reuse. The saved-KNN route saves optimizer
#'   checkpoints every 25 epochs. Other routes retain their existing
#'   representation. For a file-backed matrix, Metal computes the
#'   spectral start on the GPU for reciprocal pairs and on the CPU for
#'   standard CSR. Supplying coordinates with a prepared fuzzy graph
#'   bypasses spectral initialization.
#' @details Resident fuzzy UMAP can share a weight between reciprocal
#'   edges on CPU. CUDA uses a compact edge schedule or a sparse graph
#'   built on the device. Metal marks the head of each group of edges
#'   to avoid repeating the source ID. The memory savings depend on the
#'   backend and on which stage accounts for the peak allocation.
#' @details Landmark mode fits the requested fuzzy or binary UMAP graph on the
#' landmark rows, projects the remaining rows with query-to-reference KNN, and
#' optionally refines only projected rows while landmark coordinates remain
#' fixed. CUDA and Metal landmark refinement support 2D or 3D output.
#' Resident precomputed KNN input
#' cannot be combined with landmarking.
#' The returned `model` retains the fitted preprocessing transform so new data
#' can be supplied in the same original feature space.
#' @rdname umap
#' @export
umap <- function(data, n_neighbors = NULL, n_components = 2L,
    standardize = FALSE, pca_dims = NULL,
    metric = c("euclidean", "cosine", "correlation"), nn = NULL, seed = 4L,
    backend = NULL, n.cores = NULL, keep_knn = FALSE,
    graph_mode = c("fuzzy", "binary"), verbose = FALSE, landmarks = FALSE,
    transform_k = NULL, massive = "off", output = NULL, chunk_rows = NULL,
    memory_limit = "available", refinement_epochs = 0L, local_refine = FALSE,
    local_neighbors = 15L, overlap_rows = 500L, devices = NULL,
    landmark_method = "reservoir", init = NULL, layout_storage = "memory",
    checkpoint = FALSE, resume = FALSE, cpu_update = "sgd", ef_search = 0L,
    storage = NULL, target_recall = NULL, ...) {
    if (...length()) umap_unused_controls(...names())
    if (inherits(data, "fastEmbedR_umap_spectral_archive")) stop(
        "Use umap_init() for a spectral archive or supply saved KNN ",
        "to umap() for a full fit.", call. = FALSE)
    fit_epochs <- if (missing(refinement_epochs)) NULL else refinement_epochs
    storage <- umap_input_storage(data, landmarks, massive, missing(massive),
        memory_limit, missing(memory_limit), storage,
        fastembedr_resident_controls_ok(output, chunk_rows, checkpoint, resume))
    data <- storage$data
    massive <- massive_embedding_mode(storage$massive, cpu_update)
    target_recall <- fastembedr_one_call_target_recall(target_recall,
        massive, landmarks,
        !is.null(nn) || is_knn_input(data) || isTRUE(storage$resident_graph))
    if (!identical(massive, "off")) return(dispatch_massive_umap(data,
        landmarks, n_neighbors, n_components, standardize, pca_dims, metric, nn,
        seed, backend, n.cores, keep_knn, graph_mode, verbose, transform_k,
        massive, output, chunk_rows, storage$memory_limit, refinement_epochs,
        local_refine, local_neighbors, overlap_rows, devices, landmark_method,
        init, layout_storage, checkpoint, resume, cpu_update, ef_search,
        target_recall, resident_graph = isTRUE(storage$resident_graph)))
    validate_resident_umap_output_controls(devices, backend, landmarks, output,
        chunk_rows, storage$control_memory_limit, fit_epochs, local_refine,
        local_neighbors, overlap_rows, landmark_method, init, layout_storage,
        checkpoint, resume)
    if (landmark_embedding_requested(landmarks))
        return(run_landmark_umap(data, landmarks, n_neighbors, n_components,
            standardize, pca_dims, metric, seed, backend, transform_k, n.cores,
            keep_knn, graph_mode, verbose, nn, fit_epochs, devices,
            target_recall))
    if (!identical(ef_search, 0L)) stop(
        "`ef_search` requires massive landmark UMAP.", call. = FALSE)
    state <- validate_umap_request(backend, graph_mode,
        n_components, n.cores, keep_knn, target_recall)
    if (is_knn_input(data)) return(
        umap_knn_input_fit(data, nn, state, seed, verbose, devices))
    run_umap_matrix_request(data, n_neighbors, standardize,
        pca_dims, metric, nn, seed, verbose, state, devices)
}

# Corrections must come from the current call, never user graph fields.
umap_pending_repair <- function(x, nn, graph, state, devices) {
    if (state$keep_knn || state$backend != "cuda" || !length(devices) ||
        state$n_components != 2L || state$graph_mode != "fuzzy" ||
        fastembedr_is_gpu_knn(graph) || !is_float32_matrix(graph$distances))
        return(NULL)
    pending <- new.env(parent = emptyenv())
    if (!is.null(nn) && length(devices) > 1L &&
        resolve_n_cores(state$n_threads) >= 2L &&
        is_float32_matrix(x) && is.matrix(graph$indices) &&
        is.integer(graph$indices) && is.null(nn[["neighbor_repair"]]) &&
        is.null(attr(nn, "neighbor_repair", exact = TRUE)) &&
        is.null(nn[["neighbor_corrections"]]) &&
        is.null(attr(nn, "neighbor_corrections", exact = TRUE)) &&
        identical(fastembedr_memory_option(), "available")) {
        pending$devices <- massive_validate_devices(devices, "cuda", nrow(x))
        if (!isTRUE(massive_nccl_available_cpp())) stop(
            "Resident multi-GPU UMAP requires CUDA and NCCL.", call. = FALSE)
    }
    pending
}

run_umap_matrix_request <- function(data, n_neighbors,
        standardize, pca_dims, metric, nn, seed, verbose,
        state, devices) {
    prepared <- prepare_umap_matrix(data, standardize, pca_dims,
        seed, state$backend, state$n_threads)
    x <- prepared$prepared$data
    metric <- resolve_embedding_metric(metric, x)
    if (is.null(n_neighbors) && fastembedr_is_gpu_knn(nn)) {
        n_neighbors <- resolve_umap_layout_k(nn, list())
    }
    # Resolve a supplied host graph's default width during its one input scan.
    if (is.null(nn) || !is.null(n_neighbors)) {
        n_neighbors <- validate_umap_n_neighbors(n_neighbors, nrow(x))
    }
    knn_state <- compute_umap_matrix_knn(
        x, nn, n_neighbors, metric, state, devices
    )
    state$n_neighbors <- n_neighbors %||% ncol(knn_state$knn$indices)
    repair_time <- proc.time()
    repair <- identical(metric, "euclidean")
    if (repair && !is.null(nn)) {
        graph <- knn_state$knn
        repair <- !standardize && is.null(pca_dims) &&
            !fastembedr_is_gpu_knn(graph) && is.null(graph$neighbor_repair) &&
            identical(graph$metric %||% "euclidean", "euclidean") &&
            (isTRUE(graph$index_base == 1L) ||
                (is.null(graph$index_base) &&
                    identical(knn_index_base(nn$indices), "one")))
    }
    pending <- if (repair)
        umap_pending_repair(x, nn, knn_state$knn, state, devices)
    if (repair) {
        knn_state$knn <- repair_embedding_neighbors_if_available(x,
            knn_state$knn, 1L, n.cores = state$n_threads, pending = pending)
    }
    repair_time <- proc.time() - repair_time
    embedding <- timed_do_call(fast_knn_umap, list(
        indices = knn_state$knn, n_components = state$n_components,
        seed = seed, verbose = verbose, backend = state$backend,
        n_threads = state$n_threads, graph_mode = state$graph_mode,
        devices = devices, neighbor_corrections = pending$patch))
    embedding$time <- embedding$time + repair_time
    assemble_umap_matrix_fit(data, prepared, knn_state, embedding,
        state, standardize, metric)
}

run_landmark_umap <- function(data, landmarks, n_neighbors, n_components,
                                standardize, pca_dims, metric, seed, backend,
                                transform_k, n.cores, keep_knn, graph_mode,
                                verbose, nn = NULL, refinement_epochs = NULL,
                                devices = NULL, target_recall = 0.99) {
    if (!is.null(nn) || is_knn_input(data))
        stop("Landmark UMAP requires matrix input without `nn`.",
            call. = FALSE)
    state <- prepare_landmark_umap(
        data, landmarks, n_neighbors, n_components, standardize,
        pca_dims, metric, seed, backend, n.cores, graph_mode,
        target_recall
    )
    if (state$all_landmarks) {
        return(run_full_landmark_umap(
            state, seed, keep_knn, verbose, devices
        ))
    }
    if (!is.null(devices)) {
        devices <- massive_validate_devices(
            devices, state$backend,
            nrow(state$partition$query))
        if (length(devices) > 1L &&
                !isTRUE(massive_nccl_available_cpp())) stop(
            "Resident landmark UMAP needs NCCL for multi-GPU use.",
            call. = FALSE)
        state$gpu_identity <- massive_cuda_device_uuids(devices)
        previous <- massive_cuda_device_cpp()
        on.exit(massive_cuda_select_cpp(previous), add = TRUE)
        massive_cuda_select_cpp(devices[[1L]])
    }
    reference <- fit_landmark_umap_reference(
        state, seed, keep_knn, verbose, devices
    )
    projection <- project_landmark_umap_rows(
        state, reference$fit, transform_k, seed, devices
    )
    refinement <- refine_landmark_umap(
        state, reference$fit, projection, seed, verbose,
        refinement_epochs, devices
    )
    assemble_landmark_umap_fit(
        state, reference, projection, refinement,
        keep_knn
    )
}

validate_umap_n_neighbors <- function(n_neighbors, n) {
    if (is.null(n_neighbors)) {
        n_neighbors <- auto_embedding_k(
            n,
            method = "umap", include_self = FALSE
        )
    }
    value <- integer_scalar(n_neighbors)
    invalid <- is.na(value) || value < 1L || value >= n
    if (invalid) {
        stop(
            "`n_neighbors` must be positive and smaller than `nrow(data)`.",
            call. = FALSE
        )
    }
    value
}

prepare_landmark_umap <- function(data, landmarks, n_neighbors,
                                    n_components, standardize, pca_dims,
                                    metric, seed, backend, n.cores,
                                    graph_mode, target_recall = 0.99) {
    backend <- resolve_embedding_backend(backend)
    graph_mode <- match.arg(graph_mode, c("fuzzy", "binary"))
    n_components <- validate_n_components(n_components)
    prepared <- timed_do_call(prepare_embedding_data, list(
        data = data, standardize = standardize, pca_dims = pca_dims,
        seed = seed, backend = backend, n.cores = n.cores
    ))
    x <- prepared$value$data
    metric <- resolve_embedding_metric(metric, x)
    n_neighbors <- validate_umap_n_neighbors(n_neighbors, nrow(x))
    selection <- select_landmarks(
        x, landmarks,
        seed = seed, n.cores = n.cores
    )
    all_landmarks <- length(selection$query_indices) == 0L
    partition <- if (all_landmarks) {
        NULL
    } else {
        split_landmark_data(
            x, selection$indices, selection$query_indices,
            n_threads = n.cores
        )
    }
    n <- nrow(x)
    p <- ncol(x)
    float32 <- is_float32_matrix(x)
    if (!all_landmarks) {
        x <- NULL
        prepared$value$data <- NULL
    }
    list(
        x = x, prepared = prepared$value, preprocess_time = prepared$time,
        selection = selection, partition = partition,
        all_landmarks = all_landmarks,
        n = n,
        p = p, float32 = float32,
        n_neighbors = n_neighbors, n_components = n_components,
        backend = backend, n_threads = n.cores,
        graph_mode = graph_mode, metric = metric, seed = seed,
        target_recall = target_recall
    )
}

run_full_landmark_umap <- function(state, seed, keep_knn, verbose,
                                    devices = NULL) {
    fit <- umap(
        state$x,
        n_neighbors = state$n_neighbors,
        n_components = state$n_components, standardize = FALSE,
        pca_dims = NULL, metric = state$metric,
        seed = seed, backend = state$backend,
        n.cores = state$n_threads, keep_knn = keep_knn,
        graph_mode = state$graph_mode, verbose = verbose,
        devices = devices, target_recall = state$target_recall
    )
    elapsed <- state$preprocess_time[["elapsed"]] +
        fit$metrics$elapsed[[1L]]
    fit$model <- new_landmark_projection_model(
        "umap", fit, state$x, state$selection, state$n,
        state$n_neighbors, NULL, state$metric, state$graph_mode,
        state$backend, state$seed, state$n_threads, elapsed,
        state$prepared$transform
    )
    fit$landmarks <- list(
        indices = state$selection$indices,
        layout = fit$layout,
        reference_fit = fit$model$fit,
        projection_knn = NULL
    )
    fit
}

fit_landmark_umap_reference <- function(state, seed, keep_knn, verbose,
                                        devices = NULL) {
    x_landmarks <- state$partition$landmarks
    k <- min(state$n_neighbors, nrow(x_landmarks) - 1L)
    timed <- system.time({
        knn <- landmark_reference_knn(
            x_landmarks,
            k = k, backend = state$backend,
            n_threads = state$n_threads, metric = state$metric,
            target_recall = state$target_recall
        )
        fit <- umap(
            x_landmarks,
            n_neighbors = k,
            n_components = state$n_components, standardize = FALSE,
            pca_dims = NULL, metric = state$metric,
            seed = seed, backend = state$backend,
            nn = knn, n.cores = state$n_threads, keep_knn = keep_knn,
            graph_mode = state$graph_mode, verbose = verbose,
            devices = devices
        )
    })
    list(fit = fit, knn = knn, time = timed, n_neighbors = k)
}

landmark_umap_projection_model <- function(state, reference) {
    elapsed <- state$preprocess_time[["elapsed"]] +
        reference$time[["elapsed"]]
    new_landmark_projection_model(
        "umap", reference$fit, state$partition$landmarks,
        state$selection, state$n, reference$n_neighbors, NULL,
        state$metric, state$graph_mode, state$backend, state$seed,
        state$n_threads, elapsed, state$prepared$transform
    )
}

project_landmark_umap_host <- function(state, fit, knn) {
    projected <- attr(knn, "projected_layout", exact = TRUE)
    affine <- landmark_affine_projection(
        state$partition$landmarks, state$partition$query,
        fit$layout, knn,
        n_threads = state$n_threads,
        backend = state$backend
    )
    if (embedding_layout_dims_match(
        affine, length(state$selection$query_indices), state$n_components
    )) {
        return(affine)
    }
    if (!is.null(projected)) {
        return(projected)
    }
    use_metal <- identical(state$backend, "metal") &&
        isTRUE(embedding_metal_available_cpp())
    projection_fun <- if (use_metal) {
        project_embedding_knn_metal_cpp
    } else {
        project_embedding_knn_cpp
    }
    projection_fun(fit$layout, knn$indices, knn$distances)
}

project_landmark_umap_rows <- function(state, fit, transform_k, seed,
                                        devices = NULL) {
    n_landmarks <- nrow(state$partition$landmarks)
    if (is.null(transform_k)) {
        transform_k <- min(n_landmarks, state$n_neighbors)
    }
    transform_k <- transform_embedding_k(transform_k, n_landmarks)
    timed <- system.time({
        knn <- landmark_projection_knn(
            state$partition$landmarks, state$partition$query,
            k = transform_k, backend = state$backend,
            seed = seed + 503L, n_threads = state$n_threads,
            metric = state$metric,
            target_recall = state$target_recall
        )
        resident <- identical(state$backend, "cuda") &&
            fastembedr_is_gpu_knn(knn)
        if (length(devices) > 1L) {
            if (!resident) stop(
                "Resident multi-GPU UMAP requires native CUDA query KNN.",
                call. = FALSE)
            gpu_knn <- knn
            knn <- fastembedr_gpu_knn_to_host(gpu_knn)
            attr(knn, "approximation") <-
                attr(gpu_knn, "approximation", exact = TRUE)
            rm(gpu_knn)
            invisible(gc())
        }
        projected <- if (resident) {
            NULL
        } else {
            project_landmark_umap_host(state, fit, knn)
        }
    })
    list(
        knn = knn, projected = projected, resident = resident,
        transform_k = transform_k, time = timed
    )
}

landmark_umap_refinement_epochs <- function(requested = NULL) {
    value <- integer_scalar(requested %||% getOption(
        "fastEmbedR.landmark_umap_refine_epochs", 50L))
    if (length(value) != 1L || is.na(value) || value < 0L) 50L else value
}

landmark_umap_optimizer_parameters <- function(fit) {
    params <- fit$parameters
    values <- list(
        min_dist = as.numeric(params$min_dist %||% 0.01),
        negative_rate = as.integer(params$negative_sample_rate %||% 5L),
        learning_rate = as.numeric(params$learning_rate %||% 1),
        repulsion = as.numeric(params$repulsion_strength %||% 1)
    )
    if (!is.finite(values$min_dist) || values$min_dist < 0) {
        values$min_dist <- 0.01
    }
    if (is.na(values$negative_rate) || values$negative_rate < 0L) {
        values$negative_rate <- 5L
    }
    if (!is.finite(values$learning_rate) || values$learning_rate <= 0) {
        values$learning_rate <- 1
    }
    if (!is.finite(values$repulsion) || values$repulsion <= 0) {
        values$repulsion <- 1
    }
    values
}

run_landmark_umap_cuda_refinement <- function(state, fit, projection,
                                                epochs, params, seed,
                                                devices = NULL) {
    if (length(devices) > 1L) return(
        run_landmark_umap_cuda_devices_refinement(
            state, fit, projection, epochs, params, seed, devices))
    result <- landmark_umap_project_refine_cuda_gpu_cpp(
        projection$knn, state$partition$landmarks,
        state$partition$query, fit$layout,
        as.integer(state$selection$indices),
        as.integer(state$selection$query_indices), as.integer(state$n),
        as.integer(epochs), params$min_dist, params$negative_rate,
        params$learning_rate, params$repulsion,
        as.integer(seed + 2003L), 12L, 1e-3, 2.5
    )
    list(layout = result$layout, backend = "cuda")
}

run_landmark_umap_cuda_devices_refinement <- function(
    state, fit, projection, epochs, params, seed, devices
) {
    result <- landmark_umap_project_refine_cuda_devices_cpp(
        state$partition$landmarks, state$partition$query,
        fit$layout, projection$knn$indices,
        projection$knn$distances,
        as.integer(epochs), params$min_dist, params$negative_rate,
        params$learning_rate, params$repulsion,
        as.integer(seed + 2003L), as.integer(devices)
    )
    layout <- assemble_landmark_layout(
        fit$layout, result$query_layout,
        state$selection$indices, state$selection$query_indices,
        state$n, prefix = "UMAP", return_float32 = FALSE
    )
    list(layout = layout, backend = "cuda",
        gpu_devices = as.integer(devices),
        gpu_identity = state$gpu_identity,
        config = result$config)
}

landmark_projection_global_indices <- function(state, projection) {
    indices <- state$selection$indices[
        as.integer(projection$knn$indices)
    ]
    matrix(
        as.integer(indices),
        nrow = nrow(projection$knn$indices),
        ncol = ncol(projection$knn$indices)
    )
}

run_landmark_umap_metal_refinement <- function(state, fit, projection,
                                                layout, indices, epochs,
                                                params, seed) {
    tryCatch(
        {
            refined <- knn_umap_refine_rows_metal_cpp(
                indices, projection$knn$distances,
                as.integer(state$selection$query_indices), layout,
                as.integer(epochs), params$min_dist,
                params$negative_rate, params$learning_rate,
                params$repulsion, as.integer(seed + 2003L)
            )
            list(layout = refined, backend = "metal")
        },
        error = function(e) {
            stop(
                "Metal UMAP landmark refinement failed: ",
                conditionMessage(e),
                call. = FALSE
            )
        }
    )
}

run_landmark_umap_cpu_refinement <- function(state, projection, layout,
                                                indices, epochs, params,
                                                seed, verbose) {
    refined <- knn_umap_refine_rows_cpp(
        indices, projection$knn$distances,
        as.integer(state$selection$query_indices), layout,
        as.integer(epochs), params$min_dist, params$negative_rate,
        params$learning_rate, params$repulsion,
        as.integer(normalize_nn_threads(state$n_threads)),
        as.integer(seed + 2003L), isTRUE(verbose)
    )
    list(layout = refined, backend = "cpu")
}

run_landmark_umap_host_refinement <- function(state, fit, projection,
                                                layout, epochs, params,
                                                seed, verbose) {
    indices <- landmark_projection_global_indices(state, projection)
    use_metal <- state$n_components %in% c(2L, 3L) &&
        identical(state$backend, "metal") &&
        isTRUE(embedding_metal_available_cpp())
    result <- if (use_metal) {
        run_landmark_umap_metal_refinement(
            state, fit, projection, layout, indices, epochs, params, seed
        )
    } else {
        run_landmark_umap_cpu_refinement(
            state, projection, layout, indices, epochs, params, seed, verbose
        )
    }
    result$layout[state$selection$indices, ] <-
        embedding_dense_double_matrix(fit$layout)
    colnames(result$layout) <- colnames(fit$layout)
    result
}

refine_landmark_umap <- function(state, fit, projection, seed, verbose,
                                refinement_epochs = NULL,
                                devices = NULL) {
    epochs <- landmark_umap_refinement_epochs(refinement_epochs)
    params <- landmark_umap_optimizer_parameters(fit)
    layout <- if (projection$resident) {
        NULL
    } else {
        assemble_landmark_layout(
            fit$layout, projection$projected, state$selection$indices,
            state$selection$query_indices, state$n,
            prefix = "UMAP",
            return_float32 = FALSE
        )
    }
    if (!projection$resident && epochs == 0L) {
        return(list(
            layout = layout, backend = NA_character_,
            epochs = epochs, time = zero_proc_time()
        ))
    }
    timed <- system.time({
        result <- if (projection$resident) {
            run_landmark_umap_cuda_refinement(
                state, fit, projection, epochs, params, seed, devices
            )
        } else {
            run_landmark_umap_host_refinement(
                state, fit, projection, layout, epochs, params,
                seed, verbose
            )
        }
    })
    list(
        layout = result$layout, backend = result$backend,
        epochs = epochs, time = timed,
        gpu_devices = result$gpu_devices %||% NULL,
        gpu_identity = result$gpu_identity %||% NULL,
        config = result$config %||% NULL
    )
}

landmark_umap_metrics <- function(state, reference, projection, refinement) {
    fit_metrics <- reference$fit$metrics
    knn_elapsed <- if ("knn_elapsed" %in% names(fit_metrics)) {
        fit_metrics$knn_elapsed[[1L]]
    } else {
        NA_real_
    }
    optimizer_elapsed <- if ("embedding_elapsed" %in% names(fit_metrics)) {
        fit_metrics$embedding_elapsed[[1L]]
    } else {
        NA_real_
    }
    times <- list(
        state$preprocess_time, reference$time,
        projection$time, refinement$time
    )
    metrics <- data.frame(
        method = "landmark_umap", n = state$n, p = state$p,
        n_neighbors = state$n_neighbors,
        elapsed = sum(vapply(times, function(x) x[["elapsed"]], numeric(1))),
        preprocess_elapsed = times[[1L]][["elapsed"]],
        reference_embedding_elapsed = times[[2L]][["elapsed"]],
        reference_knn_elapsed = knn_elapsed,
        reference_optimizer_elapsed = optimizer_elapsed,
        landmark_projection_knn_elapsed = times[[3L]][["elapsed"]],
        landmark_refinement_elapsed = times[[4L]][["elapsed"]],
        transform_elapsed = 0, landmark = TRUE,
        n_landmarks = nrow(state$partition$landmarks),
        landmark_fraction = nrow(state$partition$landmarks) / state$n,
        transform_k = projection$transform_k,
        silhouette = NA_real_, knn_preservation = NA_real_,
        local_trustworthiness = NA_real_, local_continuity = NA_real_,
        structure_score = NA_real_, embedding_knn_accuracy = NA_real_
    )
    memory <- landmark_memory_estimate(
        state$n, nrow(state$partition$landmarks), state$n_neighbors,
        projection$transform_k, state$n_components
    )
    cbind(metrics, as.data.frame(memory))
}

landmark_umap_parameters <- function(state, reference, projection,
                                        refinement, keep_knn) {
    approximation <- attr(projection$knn, "approximation", exact = TRUE)
    strategy <- approximation$strategy %||% if (
        isTRUE(attr(projection$knn, "exact"))) "exact" else NA_character_
    n_landmarks <- nrow(state$partition$landmarks)
    memory <- landmark_memory_estimate(
        state$n, n_landmarks, state$n_neighbors,
        projection$transform_k, state$n_components
    )
    c(list(
        method = "landmark_umap", n = state$n, p = state$p,
        n_neighbors = state$n_neighbors,
        n_components = as.integer(state$n_components),
        seed = as.integer(state$seed),
        nn_backend = reference$fit$parameters$nn_backend,
        projection_nn_backend = attr(projection$knn, "backend"),
        projection_strategy = as.character(strategy),
        backend = reference$fit$parameters$backend %||% state$backend,
        n.cores = normalize_nn_threads(state$n_threads), landmark = TRUE,
        n_landmarks = n_landmarks,
        landmark_fraction = n_landmarks / state$n,
        landmark_selection = state$selection$method,
        graph_mode = state$graph_mode, metric = state$metric,
        target_recall = state$target_recall,
        reference_knn_recall = reference$knn$pilot_recall %||% NA_real_,
        projection_knn_recall = projection$knn$pilot_recall %||% NA_real_,
        checkpoint_scope = "none", resume_supported = FALSE,
        transform_k = projection$transform_k,
        landmark_refinement = if (refinement$epochs > 0L) {
            "fixed_landmark_umap_rows"
        } else {
            "none"
        },
        landmark_refinement_epochs = as.integer(refinement$epochs),
        landmark_refinement_backend = if (refinement$epochs > 0L) {
            refinement$backend
        } else {
            NA_character_
        },
        landmark_refinement_gpu_devices = refinement$gpu_devices,
        landmark_refinement_gpu_identity = refinement$gpu_identity,
        landmark_refinement_config = refinement$config,
        keep_knn = keep_knn,
        provenance = "UMAP_landmark_projection_native_cpp"
    ), memory, state$prepared$preprocess)
}

assemble_landmark_umap_fit <- function(state, reference, projection,
                                        refinement, keep_knn) {
    layout <- finalize_embedding_layout(
        refinement$layout, "UMAP",
        return_float32 = state$float32
    )
    timings <- rbind(
        preprocess = state$preprocess_time,
        reference_embedding = reference$time,
        landmark_projection_knn = projection$time,
        landmark_refinement = refinement$time,
        transform = zero_proc_time()
    )
    extras <- list(
        model = landmark_umap_projection_model(state, reference),
        landmarks = list(
            indices = state$selection$indices,
            layout = reference$fit$layout,
            reference_fit = reference$fit,
            projection_knn = if (keep_knn) projection$knn else NULL
        ),
        preprocess = state$prepared$preprocess
    )
    new_embedding_result(
        layout, "landmark_umap",
        landmark_umap_metrics(state, reference, projection, refinement),
        landmark_umap_parameters(
            state, reference, projection, refinement, keep_knn
        ),
        timings,
        knn = NULL, extras = extras
    )
}

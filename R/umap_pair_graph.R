# A fuzzy pair carries the same float32 membership in both directions.
# Keep offsets in directed-edge units for the existing CUDA schedule.
umap_pair_input <- function(x) {
    massive_fuzzy_sort_input(x, "bucketed", FALSE, FALSE, "fuzzy")
    if (!identical(x$storage, "fixed_knn") || !isTRUE(x$validated) ||
        !identical(x$index_dtype, "uint32") ||
        !identical(x$metric, "euclidean")) stop(
        "Compressed UMAP needs validated 32-bit Euclidean KNN input.",
        call. = FALSE)
    validate_embedding_neighbor_repair_metadata(x$neighbor_repair, x$n_vertices)
    massive_checkpoint_validated_graph_identity(x,
        c(x$indices_path, x$values_path))
}

umap_pair_graph <- function(x, prefix, memory_limit, workers) {
    before <- umap_pair_input(x)
    files <- paste0(prefix, c(".offsets.u64", ".pairs.u64", ".tiles.u64"))
    occupied <- c(files, paste0(prefix, ".pairwork"))
    if (any(full_backed_artifact_exists(occupied))) stop(
        "Compressed UMAP graph output already exists.", call. = FALSE)
    budget <- massive_auto_memory_limit(memory_limit)
    workers <- resolve_n_cores(workers)
    disk <- umap_pair_disk(x$n_vertices, x$k, budget, workers)
    if (disk > 0.9 * massive_disk_available_cpp(prefix)) stop(
        "Insufficient free disk for UMAP pairs and working files.",
        call. = FALSE)
    edges <- massive_umap_pair_build_cpp(x$indices_path, x$values_path,
        x$n_vertices, x$k, prefix, budget,
        workers, x$neighbor_corrections)
    if (!identical(before, umap_pair_input(x))) stop(
        "KNN input changed during graph construction.", call. = FALSE)
    id <- massive_checkpoint_input_files_identity(files)
    groups <- ceiling(x$n_vertices / 65536)
    bytes <- 8 * c(x$n_vertices + 1, edges / 2, groups * (groups + 1) / 2 + 1)
    if (!identical(id$bytes, bytes)) stop(
        "Unexpected compressed graph size.", call. = FALSE)
    structure(list(storage = "reciprocal", n_vertices = x$n_vertices,
        n_edges = edges, offsets_path = files[1L], indices_path = files[2L],
        weights_path = files[3L], source_k = x$k, backend = "cpu",
        index_dtype = "uint32", offset_dtype = "uint64",
        weight_method = "umap_fuzzy_union", symmetrized = TRUE,
        neighbor_repair = x$neighbor_repair, source_identity = x$file_identity,
        validated = TRUE, validated_input_identity = id),
        class = "fastEmbedR_massive_graph")
}

umap_pair_fit <- function(data, output, plan, checkpoint, resume) {
    input <- umap_pair_input(data)
    if (plan$backend == "cuda" && is.null(plan$devices)) umap_pair_feeder()
    if (plan$backend == "metal" && !isTRUE(embedding_metal_available_cpp()))
        stop("Compressed UMAP requires native Metal.", call. = FALSE)
    if (plan$backend == "cuda" && !isTRUE(embedding_cuda_available_cpp())) stop(
        "Compressed UMAP requires native CUDA.", call. = FALSE)
    size <- 4 * data$n_vertices * plan$dimensions
    output <- massive_float_output(output, 2 * size,
        resume && file.exists(paste0(output, ".part")))
    prefix <- sub("[.][fF]32$", ".fuzzy", output)
    paths <- list(spectral = paste0(prefix, ".spectral.f32"),
        checkpoint = paste0(prefix, ".pipeline.rds"), output = output)
    umap_pair_preflight(paths, prefix, resume)
    controls <- list(plan = plan, files = input,
        n = data$n_vertices, k = data$k, repair = data$neighbor_repair,
        corrections = data$neighbor_corrections)
    state <- full_backed_checkpoint_open(data, paths, controls,
        checkpoint, resume)
    stage <- umap_pair_stage(data, prefix, plan, state)
    initial <- full_backed_init_stage(list(nrow = data$n_vertices), NULL,
        paths, plan$dimensions, plan$backend, plan$workers, plan$seed,
        plan$memory_limit, plan$devices, FALSE, stage$state, stage$object)
    fit <- massive_umap_optimize(stage$object, initial$object$layout, output,
        n_epochs = umap_size_defaults(data$n_vertices, data$k)$n_epochs,
        seed = plan$seed, chunk_rows = plan$chunk_rows,
        memory_limit = plan$memory_limit, backend = plan$backend,
        cpu_update = plan$update, checkpoint = checkpoint,
        devices = plan$devices,
        n.cores = if (plan$backend == "cpu" && plan$update == "sgd") 1L else
            plan$workers,
        resume = resume && file.exists(paste0(output, ".checkpoint.rds")),
        checkpoint_every = 25L)
    fit$parameters$spectral_compression <- TRUE
    fit$initialization <- initial$object
    fit$initialization$seconds <- initial$seconds
    fit$graph_seconds <- stage$seconds
    fit$graph <- stage$object
    full_backed_checkpoint_finish(initial$state)
    fit
}

umap_pair_stage <- function(data, prefix, plan, state, repair = 0) {
    files <- paste0(prefix, c(".offsets.u64", ".pairs.u64", ".tiles.u64"))
    saved <- full_backed_checkpoint_get(state, "graph", files)
    if (!is.null(saved)) return(list(object = saved$object,
        seconds = saved$seconds, state = state))
    started <- proc.time()[[3L]]
    graph <- umap_pair_graph(data, prefix, plan$memory_limit, plan$workers)
    elapsed <- proc.time()[[3L]] - started + repair
    state <- full_backed_checkpoint_stage(state, "graph", graph, files, elapsed)
    list(object = graph, seconds = elapsed, state = state)
}

umap_use_pairs <- function(x, backend, dimensions, mode, init, devices,
        layout_storage) {
    (backend %in% c("cpu", "metal") && dimensions %in% 2:3 &&
        is.null(devices) || identical(backend, "cuda") &&
            isTRUE(dimensions == 2L)) &&
        is.null(init) &&
        identical(layout_storage, "memory") && identical(mode, "fuzzy") &&
        inherits(x, "fastEmbedR_massive_graph") &&
        identical(x$storage, "fixed_knn") && isTRUE(x$validated) &&
        identical(x$edge_value, "distance") &&
        identical(x$metric, "euclidean") &&
        identical(x$index_dtype, "uint32") &&
        isTRUE(x$n_vertices <= .Machine$integer.max) &&
        isTRUE(x$k >= 1L && x$k <= 2048L)
}

umap_pair_saved <- function(data, output, dimensions, backend, seed, cores,
        mode, memory, rows, init, devices, layout, update, resident,
        checkpoint, resume) {
    dimensions <- validate_n_components(dimensions)
    mode <- match.arg(mode, c("fuzzy", "binary"))
    backend <- resolve_embedding_backend(backend)
    if (resident) massive_umap_validate_resident(data, backend, update, layout)
    if (!(identical(update, "sgd") ||
        backend == "cpu" && identical(update, "synchronized")) ||
        !umap_use_pairs(data, backend, dimensions, mode, init, devices,
            layout)) stop(
        "Saved KNN needs fuzzy UMAP on CPU, Metal or 2D CUDA, ",
        "a spectral start and validated 32-bit Euclidean neighbors. ",
        "Otherwise supply a prepared UMAP graph.", call. = FALSE)
    massive_checkpoint_validate_controls(checkpoint, resume)
    rows <- rows %||% 8192L
    if (!ordered_spectral_count(seed, 0, .Machine$integer.max) ||
        !ordered_spectral_count(rows, 1, .Machine$integer.max)) stop(
        "Invalid UMAP seed or chunk size.", call. = FALSE)
    fastembedr_device_memory_limit(memory)
    devices <- massive_umap_plan_storage(devices, backend, data, init, layout)
    if (length(devices) > 1L) massive_cuda_device_uuids(devices)
    plan <- list(backend = backend, update = update, devices = devices,
        dimensions = dimensions, workers = resolve_n_cores(cores),
        seed = as.integer(seed), memory_limit = memory,
        chunk_rows = as.integer(rows))
    if (resident) return(massive_umap_optimize(data, NULL, output,
        seed = plan$seed, chunk_rows = plan$chunk_rows, memory_limit = memory,
        backend = backend, n.cores = plan$workers, cpu_update = update,
        checkpoint = checkpoint, resume = resume, resident_graph = TRUE,
        resident_dimensions = dimensions))
    umap_pair_fit(data, output, plan, checkpoint, resume)
}

umap_resident_knn_input <- function(graph, init, dimensions, checkpoint,
        resume, resident, backend, devices, layout) {
    if (!resident || !umap_use_pairs(graph, backend, dimensions, "fuzzy",
        init, devices, layout) || !identical(graph$value_dtype, "float32"))
        stop("Resident KNN needs validated 32-bit Euclidean neighbors ",
            "and fresh 2D or 3D spectral initialization.", call. = FALSE)
    if (!identical(checkpoint, FALSE) || !identical(resume, FALSE)) stop(
        "Resident KNN UMAP cannot checkpoint or resume.", call. = FALSE)
    if (!is.null(graph$neighbor_repair$source_graph) &&
        graph$neighbor_repair$changed_rows > 0 &&
        is.null(graph$neighbor_corrections)) stop(
        "Missing saved KNN corrections.", call. = FALSE)
    graph$source_k <- graph$k
    graph
}

umap_pair_preflight <- function(paths, prefix, resume) {
    checks <- c(paste0(prefix, c(".offsets.u64", ".pairs.u64", ".tiles.u64",
        ".pairwork")), paths$checkpoint, paste0(paths$checkpoint, ".part"),
        paste0(paths$spectral, c("", ".part", ".basis.chk", ".basis.chk.tmp")),
        paste0(paths$output, c("", ".part", ".checkpoint.rds",
            ".checkpoint.rds.part")), Sys.glob(paste0(paths$output,
            ".epoch_*.f32*")))
    links <- Sys.readlink(checks)
    if (any(!is.na(links) & nzchar(links)) ||
        (!resume && any(file.exists(checks)))) stop(
        "UMAP intermediate output already exists or is a symbolic link.",
        call. = FALSE)
}

umap_pair_matrix_stage <- function(x, paths, workers, memory, keep, state,
        repair) {
    plan <- list(workers = workers, memory_limit = memory)
    graph <- umap_pair_stage(x, paths$graph, plan, state, repair)
    if (!keep && is.null(state)) {
        files <- full_backed_stage_files(paths$knn, x)
        owned <- list(identity = x$validated_input_identity)
        full_backed_remove_knn(full_backed_retirable_files(owned, files))
    }
    graph
}

# Two 65,536-row blocks can contribute at most 2 * 65,536 * k records.
# A record takes eight bytes. Allow one packet header per target block
# per input chunk, and a second payload during bucket retirement.
umap_pair_disk <- function(n, k, budget, workers) {
    tiles <- ceiling(n / 65536)
    groups <- tiles * (tiles + 1) / 2
    metadata <- 8 * (groups + 1)
    stripe <- min(groups, max(workers, ceiling(groups / 128)))
    fixed <- 8 * (n + 1) + 16 * (stripe + tiles + 2) +
        16 * 1024^2
    spare <- budget - fixed - metadata
    chunk <- min(n, 65536, floor(spare / (64 * k)))
    if (chunk < 1 || spare - chunk * k * 8 < min(n, 131072) * k * 8)
        stop("Insufficient memory for one paired UMAP tile.", call. = FALSE)
    packets <- tiles * ((tiles - 1) * ceiling(65536 / chunk) +
        ceiling((n - (tiles - 1) * 65536) / chunk))
    payload <- 8 * as.double(n) * k
    max(2 * payload + 16 * min(n * as.double(k), packets),
        payload + metadata + 8 * (n + 1) + 8 * as.double(n) * 8)
}

umap_pair_feeder <- function() {
    if (!isTRUE(getOption("fastEmbedR.cuda_umap_csr_device_cache",
        getOption("fastEmbedR.cuda_umap_graph_cache", TRUE)))) stop(
        "Compressed UMAP requires the CUDA row feeder. ",
        "Remove the CUDA graph cache override.", call. = FALSE)
}

# Row replay splits directed adjacency lists. Pair replay splits physical
# records, charges both directions and checks the independent row scan.
umap_pair_active_counts <- function(graph, devices, stream, pairs = FALSE) {
    active <- stream$owner_active_edges
    totals <- massive_graph_owner_edge_counts(graph, devices)
    if (pairs) {
        n <- sum(totals) / 2
        ranks <- length(devices)
        cuts <- 0:ranks
        ends <- (n %/% ranks) * cuts + floor(n %% ranks * cuts / ranks)
        totals <- 2 * diff(ends)
        if (!is.numeric(active) || !isTRUE(n == floor(n)) ||
            !isTRUE(all(active %% 2 == 0)) ||
            !identical(sum(as.double(active)), stream$active_directed_edges))
            stop("Invalid reciprocal CUDA UMAP owner counts.", call. = FALSE)
    }
    if (!is.numeric(active) || length(active) != length(totals) ||
        any(!is.finite(active)) || any(active < 0 | active > totals) ||
        any(active != floor(active)) || !any(active > 0)) stop(
        "Compressed CUDA UMAP has invalid owner counts.", call. = FALSE)
    active
}

umap_resident_knn_result <- function(result, built, k) {
    if (!identical(built$resident_input_encoding, "knn_float32")) stop(
        "Resident UMAP did not build its graph from KNN.", call. = FALSE)
    result$parameters$source_k <- k
    result$parameters$graph_mode <- "fuzzy"
    result$graph_index$offset_dtype <- "uint64"
    result$parameters$graph_offset_dtype <- "uint64"
    result$graph_index$edge_positions <- built$n_edges
    result$parameters$graph_edge_positions <- built$n_edges
    result$resources$graph_bytes <- built$resident_graph_bytes
    fields <- c("resident_input_seconds", "resident_graph_build_seconds",
        "resident_input_encoding")
    result$resources <- c(result$resources, built[fields])
    result$graph_seconds <- built$resident_graph_build_seconds
    result$initialization <- list(seconds = built$resident_spectral_seconds,
        backend = "cpu", method = "resident_spectral")
    result
}

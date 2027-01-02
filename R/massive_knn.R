massive_knn_resources <- function(x, reference, k, method,
                                    chunk_rows, memory_limit) {
    limit <- massive_memory_bytes(memory_limit)
    reference_items <- as.double(reference$nrow) * reference$ncol
    graph_estimate <- if (method == "hnsw") {
        reference$nrow * 2048
    } else {
        0
    }
    fixed <- reference_items * 16 + graph_estimate + 64 * 1024^2
    if (reference$format == "memory") fixed <- fixed +
        reference_items * 8
    if (x$format == "memory") fixed <- fixed +
        as.double(x$nrow) * x$ncol * 8
    per_row <- 12 * x$ncol + 32 * k
    maximum <- floor((0.7 * limit - fixed) / per_row)
    requested <- chunk_rows %||% 250000L
    if (!is.numeric(requested) || length(requested) != 1L ||
        !is.finite(requested) || requested < 1 ||
        requested != floor(requested) ||
        requested > .Machine$integer.max) {
        stop("`chunk_rows` must be one positive integer.", call. = FALSE)
    }
    if (!is.finite(maximum) || maximum < 1) {
        stop("Landmark index and query buffers exceed `memory_limit`.",
            call. = FALSE)
    }
    rows <- as.integer(min(requested, maximum))
    list(chunk_rows = rows, peak_ram_bytes = fixed + rows * per_row,
        index_estimate_bytes = graph_estimate,
        output_bytes = as.double(x$nrow) * k * 8,
        memory_limit_bytes = limit)
}

massive_cuda_knn_budget <- function(info, memory_limit) {
    min(info$free_bytes, fastembedr_device_memory_limit(memory_limit))
}

massive_knn_cuda_resources <- function(resources, reference, k,
                                        method, info,
                                        memory_limit = "available") {
    reference_items <- as.double(reference$nrow) * reference$ncol
    fixed <- 128 * 1024^2 + reference_items *
        if (method == "ivf") 12 else 8
    per_row <- 4 * reference$ncol + 20 * k
    budget <- massive_cuda_knn_budget(info, memory_limit)
    maximum <- floor((budget - fixed) / per_row)
    if (!is.finite(maximum) || maximum < 1) {
        stop("Estimated CUDA index and query buffers exceed the ",
            "conservative free-VRAM budget.", call. = FALSE)
    }
    rows <- as.integer(min(resources$chunk_rows, 32768, maximum))
    resources$chunk_rows <- rows
    resources$peak_vram_bytes <- fixed + rows * per_row
    resources$free_vram_bytes <- info$free_bytes
    resources$vram_budget_bytes <- budget
    resources$gpu_device <- info$device
    resources
}

massive_knn_paths <- function(output, output_bytes, resume = FALSE,
        allow_final_resume = FALSE, allow_mixed_resume = FALSE,
        index_bytes = 4L) {
    if (!is.character(output) || length(output) != 1L ||
        is.na(output) || !nzchar(output)) {
        stop("`output` must be one file prefix.", call. = FALSE)
    }
    parent <- normalizePath(dirname(output), mustWork = TRUE)
    prefix <- file.path(parent, basename(output))
    index_path <- paste0(prefix, ".indices.u", 8L * index_bytes)
    alternate <- paste0(prefix,
        if (index_bytes == 8L) ".indices.u32" else ".indices.u64")
    if (any(file.exists(c(alternate, paste0(alternate, ".part")))))
        stop("KNN output with a different index width already exists.",
            call. = FALSE)
    paths <- c(indices = index_path,
        distances = paste0(prefix, ".distances.f32"))
    parts <- paste0(paths, ".part")
    part_exists <- file.exists(parts)
    finished <- file.exists(paths)
    mixed <- resume && allow_mixed_resume &&
        sum(finished) == 1L && sum(part_exists) == 1L &&
        all(finished != part_exists)
    if ((any(finished) && !(resume && allow_final_resume)) ||
        any(finished & part_exists) ||
        (resume && any(part_exists) && !all(part_exists) && !mixed) ||
        (!resume && any(part_exists))) {
        stop("KNN output or partial files conflict with `resume`.",
            call. = FALSE)
    }
    written <- if (resume) sum(file.info(parts)$size[part_exists]) else 0
    expected <- output_bytes / (index_bytes + 4) * c(index_bytes, 4)
    if (any(finished & file.info(paths)$size != expected)) {
        stop("Completed KNN file has the wrong byte count.",
            call. = FALSE)
    }
    remaining <- output_bytes - written -
        sum(file.info(paths)$size[finished])
    if (!is.finite(remaining) || remaining < 0 ||
        remaining > 0.9 * massive_disk_available_cpp(paths[[1L]])) {
        stop("KNN output exceeds the conservative free-disk budget.",
            call. = FALSE)
    }
    paths
}

massive_knn_reference <- function(reference, k, method,
        n.cores, backend, resources = NULL, hnsw_build = NULL,
        ef_search = 0L, cuda_provider = "faissR",
        target_recall = 0.99, policy_k = k) {
    if (backend == "cpu" && method == "exact" &&
        !requireNamespace("float", quietly = TRUE)) stop(
        "Persistent faissR Flat KNN requires `float`.", call. = FALSE)
    if (method == "stream_exact") return(list(reference = reference,
        reference_chunk_rows = resources$reference_chunk_rows,
        memory_limit_bytes = resources$memory_limit_bytes,
        build_seconds = 0,
        reference_storage = "file_backed_float32",
        provider = "faissR"))
    if (method %in% c("faiss_hnsw", "hnsw")) return(
        massive_faiss_hnsw_reference(reference, k, n.cores,
            hnsw_build, ef_search, target_recall))
    if (backend == "metal") return(massive_metal_reference(
        reference, target_recall))
    if (backend == "cuda" && cuda_provider != "faissR") stop(
        "CUDA KNN indices must be built by faissR.", call. = FALSE)
    started <- proc.time()[[3L]]
    input <- massive_knn_reference_input(reference, backend,
        method, cuda_provider)
    matrix <- input$data
    storage <- input$storage
    if (backend == "cuda") {
        return(massive_faissr_cuda_reference(
            matrix, k, method, started, storage, target_recall,
            policy_k))
    }
    if (method == "exact") {
        index <- faissr_flat_index_build_cpp(matrix, n.cores)
        return(list(matrix = NULL, index = index,
            build_seconds = unname(proc.time()[[3L]] - started),
            reference_storage = storage, provider = "faissR"))
    }
    stop("Unsupported landmark KNN index method.", call. = FALSE)
}

massive_knn_reference_input <- function(reference, backend, method,
                                            cuda_provider) {
    faissr_cuda <- backend == "cuda" && cuda_provider == "faissR"
    if (faissr_cuda && reference$format != "memory" &&
        !requireNamespace("float", quietly = TRUE)) stop(
        "File-backed faissR CUDA KNN requires `float`.", call. = FALSE)
    data <- if (faissr_cuda && reference$format == "memory") {
        reference$data
    } else if (reference$format == "memory" &&
        backend == "cpu" && method == "exact") {
        float::fl(reference$data)
    } else {
        massive_read_rows_cpp(reference, 1,
            as.integer(reference$nrow),
            4 * reference$nrow * reference$ncol,
            (backend == "cpu" && method == "exact") || faissr_cuda)
    }
    storage <- if ((backend == "cpu" && method == "exact") ||
        (faissr_cuda && reference$format != "memory")) {
        "R_float32"
    } else "R_double"
    list(data = data, storage = storage)
}

massive_faissr_cuda_reference <- function(data, k, method,
        started, storage, target_recall, policy_k = k) {
    if (!method %in% c("exact", "ivf")) stop(
        "faissR CUDA landmark KNN requires exact or IVF search.",
        call. = FALSE)
    params <- if (method == "ivf") {
        utils::getFromNamespace("cuda_ivf_params", "faissR")(
            nrow(data), ncol(data), policy_k, "euclidean", target_recall)
    } else list(nlist = 1L, nprobe = 1L,
        tuning_benchmark_source = "exact_by_construction")
    device <- as.integer(massive_cuda_device_cpp())
    index <- faissr_gpu_index_build_cpp(data, k,
        if (method == "exact") "flat" else "ivf", device,
        as.integer(params$nlist), as.integer(params$nprobe), FALSE)
    if (!identical(index$backend_used, "faiss_gpu_persistent") ||
        !identical(index$devices, device) ||
        !identical(index$gpu_count, 1L) ||
        !identical(index$multi_gpu_mode, "single") ||
        !isTRUE(index$index_reused)) stop(
            "faissR did not build the requested persistent CUDA index.",
            call. = FALSE)
    list(matrix = if (method == "ivf") data else NULL,
        index = index, provider = "faissR",
        build_seconds = unname(proc.time()[[3L]] - started),
        reference_storage = storage,
        tuning_source = params$tuning_benchmark_source)
}

massive_metal_reference <- function(reference, target_recall) {
    if (!requireNamespace("float", quietly = TRUE)) stop(
        "File-backed Metal KNN requires `float`.", call. = FALSE)
    started <- proc.time()[[3L]]
    data <- massive_read_rows_cpp(reference, 1L,
        as.integer(reference$nrow),
        4 * as.double(reference$nrow) * reference$ncol, TRUE)
    list(matrix = data, build_seconds = unname(
        proc.time()[[3L]] - started),
        reference_storage = "R_float32", provider = "faissR",
        target_recall = target_recall)
}

massive_faiss_hnsw_reference <- function(reference, k, n.cores,
        hnsw_build = NULL, ef_search = 0L, target_recall = 0.99) {
    if (!requireNamespace("float", quietly = TRUE)) stop(
        "Persistent FAISS HNSW requires `float`.", call. = FALSE)
    started <- proc.time()[[3L]]
    file_input <- reference$format != "memory"
    if (file_input) {
        index <- faissr_hnsw_file_index_build_cpp(reference,
            as.integer(reference$nrow), as.integer(reference$ncol),
            k, n.cores, hnsw_build$m %||% 0L,
            hnsw_build$ef_construction %||% 0L, target_recall,
            as.integer(min(reference$nrow, 100000L)))
    } else {
        data <- massive_read_rows_cpp(reference, 1L,
            as.integer(reference$nrow),
            4 * reference$nrow * reference$ncol, TRUE)
        index <- faissr_hnsw_index_build_cpp(data,
            as.integer(reference$nrow), as.integer(reference$ncol),
            k, n.cores, hnsw_build$m %||% 0L,
            hnsw_build$ef_construction %||% 0L, target_recall)
    }
    if (ef_search > 0L) {
        index$efSearch <- ef_search
        index$tuning_rule <- "explicit_ef_search"
    }
    list(index = index, build_seconds = unname(
        proc.time()[[3L]] - started),
        reference_storage = if (file_input) "file_backed_float32" else
            "R_float32", build_threads = n.cores)
}

massive_knn_query <- function(state, query, k, method,
                                n.cores, backend, ef_search = 0L) {
    if (backend == "cuda") {
        if (!identical(state$provider, "faissR")) stop(
            "CUDA KNN index is not owned by faissR.", call. = FALSE)
        out <- faissr_gpu_index_search_cpp(state$index$pointer, query, k)
        if (!identical(out$backend_used,
                "faiss_gpu_persistent_query") ||
            !identical(out$devices, state$index$devices) ||
            !identical(out$gpu_count, 1L) ||
            !isTRUE(out$index_reused) ||
            !identical(out$index_base, 1L)) stop(
                "faissR persistent CUDA search changed backend.",
                call. = FALSE)
        out$backend <- out$backend_used
        out$method <- method
        if (!is.null(state$pilot)) out[names(state$pilot)] <- state$pilot
        return(out)
    }
    if (backend == "metal") {
        if (!is.null(state$index)) return(
            faissr_metal_file_flat_search_cpp(state$index$pointer, query, k))
        out <- faissr_metal_query_knn_cpp(
            state$matrix, query, k, "exact", "euclidean",
            state$target_recall)
        fastembedr_check_metal_query_knn(out, nrow(state$matrix),
            nrow(query), k, "exact", "euclidean",
            state$target_recall)
        return(out)
    }
    if (method %in% c("faiss_hnsw", "hnsw")) return(
        faissr_hnsw_index_search_cpp(state$index$pointer, query,
            k, if (ef_search == 0L) state$index$efSearch else ef_search,
            n.cores))
    if (method == "exact") {
        return(faissr_flat_index_search_cpp(state$index, query,
            k, n_threads = n.cores))
    }
    stop("Unsupported landmark KNN search method.", call. = FALSE)
}

massive_knn_finish <- function(indices, distances, parts,
                                paths, nrow, k) {
    if (!is.null(indices)) {
        truncate(indices)
        truncate(distances)
        close(indices)
        close(distances)
    }
    width <- if (endsWith(paths[[1L]], ".u64")) 8 else 4
    expected <- as.double(nrow) * k * c(width, 4)
    sizes <- file.info(parts)$size
    if (anyNA(sizes) || any(sizes != expected)) {
        observed <- paste(ifelse(is.na(sizes), "missing",
            format(sizes, scientific = FALSE, trim = TRUE)),
            collapse = ", ")
        formatted <- format(expected, scientific = FALSE, trim = TRUE)
        expected <- if (width == 4) paste(formatted[1L], "bytes per file") else
            paste(paste(formatted, collapse = ", "), "bytes")
        stop("Landmark KNN output size mismatch: expected ", expected,
            "; observed ", observed, ".",
            call. = FALSE)
    }
    if (!file.rename(parts[["indices"]], paths[["indices"]])) {
        stop("Could not finalize landmark KNN indices.", call. = FALSE)
    }
    if (!file.rename(parts[["distances"]], paths[["distances"]])) {
        if (!file.rename(paths[["indices"]], parts[["indices"]])) {
            stop("Could not restore KNN indices after rename failure.",
                call. = FALSE)
        }
        stop("Could not finalize landmark KNN distances.",
            call. = FALSE)
    }
}

massive_knn_checkpoint <- function(x, setup, resume) {
    path <- sub("\\.indices\\.u32$", ".checkpoint.rds", setup$paths[[1L]])
    settings <- list(
        version = 1L,
        implementation = massive_checkpoint_implementation_identity(),
        faissr = if (setup$method %in% c("hnsw", "exact", "stream_exact") ||
            identical(setup$cuda_provider, "faissR"))
            massive_faissr_identity() else NULL,
        query = massive_checkpoint_source_identity(x),
        reference = massive_checkpoint_source_identity(setup$reference),
        k = setup$k, method = setup$method,
        target_recall = setup$target_recall,
        backend = setup$backend, workers = setup$workers,
        build_threads = if (setup$method == "hnsw") 1L else NULL,
        chunk_rows = setup$resources$chunk_rows)
    if (!is.null(setup$cuda_provider))
        settings$cuda_provider <- setup$cuda_provider
    if ((setup$ef_search %||% 0L) > 0L) settings$ef_search <- setup$ef_search
    if (setup$method == "stream_exact")
        settings$reference_chunk_rows <- setup$resources$reference_chunk_rows
    signature <- massive_checkpoint_signature(settings)
    if (resume) {
        state <- tryCatch(readRDS(path), error = function(e) NULL)
        rows <- if (is.list(state)) state$completed_rows else NULL
        parts <- paste0(setup$paths, ".part")
        part_exists <- file.exists(parts)
        sizes <- if (all(part_exists)) file.info(parts)$size else c(0, 0)
        if (!is.list(state) ||
            !identical(state$signature, signature) ||
            !is.numeric(rows) || length(rows) != 1L ||
            !is.finite(rows) || rows != floor(rows) ||
            rows < 0 || rows > x$nrow ||
            (rows > 0 && !all(part_exists)) ||
            anyNA(sizes) || any(sizes < rows * setup$k * 4) ||
            any(sizes > x$nrow * setup$k * 4) ||
            (rows > 0 && !is.character(state$pilot_signature))) {
            stop("KNN checkpoint or partial output does not match ",
                "the current inputs.", call. = FALSE)
        }
        return(list(state = state, path = path))
    }
    if (file.exists(path)) {
        stop("KNN checkpoint already exists; use `resume = TRUE`.",
            call. = FALSE)
    }
    state <- list(signature = signature, completed_rows = 0,
        pilot_signature = NULL, pilot_metadata = NULL)
    massive_checkpoint_write(state, path)
    list(state = state, path = path)
}

massive_knn_batch <- function(x, state, first, rows, k, method,
                                n.cores, backend) {
    if (method == "stream_exact") {
        return(faissr_matrix_knn_batch_cpp(x, state$reference,
            as.double(seq.int(first, length.out = rows)), k,
            "cpu", "stream_exact", state$reference_chunk_rows,
            state$memory_limit_bytes, n.cores, FALSE))
    }
    query <- if (identical(method, "hnsw") ||
        (identical(method, "exact") && backend == "cpu") ||
        backend == "metal" || identical(state$provider, "faissR")) {
        massive_read_rows_cpp(x, first, rows,
            4 * rows * x$ncol, TRUE)
    } else if (x$format == "memory") {
        massive_read_rows_cpp(x, first, rows, 8 * rows * x$ncol)
    } else {
        massive_reference_buffer_cpp(massive_matrix_rows(x,
            first, rows))
    }
    found <- massive_knn_query(state, query, k, method,
        n.cores, backend)
    if (backend == "metal" &&
        (!identical(found$backend, "metal") ||
            !identical(found$method, "native_metal_exact_query") ||
            !isTRUE(found$exact))) stop(
        "Metal landmark KNN changed backend or algorithm.",
        call. = FALSE)
    found
}

massive_exact_audit_batch <- function(query, reference, rows, k,
        reference_chunk_rows, workers, exclude_self,
        memory_limit_bytes) {
    faissr_matrix_knn_batch_cpp(query, reference, as.double(rows), k,
        "cpu", "stream_exact", reference_chunk_rows,
        memory_limit_bytes, workers, exclude_self)
}

massive_knn_probe_signature <- function(neighbors) {
    massive_checkpoint_signature(list(
        indices = neighbors$indices,
        distances = writeBin(as.vector(t(neighbors$distances)), raw(),
            size = 4L, endian = "little"),
        metadata = massive_knn_metadata(neighbors)))
}

massive_knn_verify_probe <- function(x, state, k, method, n.cores,
                                        backend, resources, checkpoint) {
    saved <- checkpoint$state
    if (is.null(saved) || saved$completed_rows == 0) {
        return(invisible(NULL))
    }
    rows <- as.integer(min(resources$chunk_rows, x$nrow))
    observed <- massive_knn_batch(x, state, 1, rows, k, method,
        n.cores, backend)
    if (!identical(massive_knn_probe_signature(observed),
        saved$pilot_signature)) {
        stop("Rebuilt KNN index differs from the checkpoint pilot; ",
            "partial output was not changed.", call. = FALSE)
    }
    invisible(NULL)
}

massive_knn_open_parts <- function(parts, completed, k) {
    mode <- if (completed > 0) "r+b" else "wb"
    indices <- file(parts[["indices"]], mode)
    distances <- tryCatch(file(parts[["distances"]], mode),
        error = function(e) {
            close(indices)
            stop(e)
        })
    if (completed > 0) {
        offset <- completed * k * 4
        seek(indices, where = offset, origin = "start", rw = "write")
        seek(distances, where = offset, origin = "start", rw = "write")
    }
    list(indices = indices, distances = distances)
}

massive_knn_metadata <- function(neighbors) {
    list(pilot_recall = neighbors$pilot_recall %||% NA_real_,
        pilot_id_recall = neighbors$pilot_id_recall %||% NA_real_,
        pilot_min_row_recall =
            neighbors$pilot_min_row_recall %||% NA_real_,
        pilot_recall_metric = neighbors$pilot_recall_metric %||% "id",
        pilot_rows = neighbors$pilot_rows %||% 0L,
        nlist = neighbors$nlist %||% 0L,
        nprobe = neighbors$nprobe %||% 0L)
}

massive_knn_commit_batch <- function(saved, checkpoint, neighbors,
                                        completed, indices, distances) {
    if (is.null(saved)) return(NULL)
    if (is.null(saved$pilot_signature)) {
        saved$pilot_signature <- massive_knn_probe_signature(neighbors)
        saved$pilot_metadata <- massive_knn_metadata(neighbors)
    }
    flush(indices)
    flush(distances)
    saved$completed_rows <- completed
    massive_checkpoint_write(saved, checkpoint$path)
    saved
}

massive_knn_stream <- function(x, state, k, method, n.cores, backend,
                                resources, paths, checkpoint) {
    parts <- stats::setNames(paste0(unname(paths), ".part"),
        names(paths))
    massive_knn_verify_probe(x, state, k, method, n.cores,
        backend, resources, checkpoint)
    saved <- checkpoint$state
    completed <- saved$completed_rows %||% 0
    connections <- massive_knn_open_parts(parts, completed, k)
    indices <- connections$indices
    distances <- connections$distances
    committed <- FALSE
    on.exit({
        try(close(indices), silent = TRUE)
        try(close(distances), silent = TRUE)
        if (!committed && is.null(saved)) unlink(parts)
    })
    started <- proc.time()[[3L]]
    first <- completed + 1
    reported <- -1L
    neighbors <- saved$pilot_metadata
    while (first <= x$nrow) {
        rows <- as.integer(min(resources$chunk_rows, x$nrow - first + 1))
        neighbors <- massive_knn_batch(x, state, first, rows, k,
            method, n.cores, backend)
        writeBin(as.integer(t(neighbors$indices)), indices,
            size = 4L, endian = "little")
        writeBin(as.vector(t(neighbors$distances)), distances,
            size = 4L, endian = "little")
        first <- first + rows
        saved <- massive_knn_commit_batch(saved, checkpoint,
            neighbors, first - 1, indices, distances)
        progress <- floor(20 * (first - 1) / x$nrow)
        if (progress > reported) {
            message("EXPERIMENTAL landmark KNN: ", first - 1,
                "/", x$nrow, " rows")
            reported <- progress
        }
    }
    massive_knn_finish(
        indices, distances, parts, paths, x$nrow, k)
    committed <- TRUE
    if (!is.null(saved)) unlink(checkpoint$path)
    c(list(seconds = unname(proc.time()[[3L]] - started)),
        massive_knn_metadata(neighbors))
}

massive_knn_method <- function(method, backend, reference_rows, features,
        query_rows, k, target_recall) {
    method <- match.arg(method,
        c("auto", "exact", "stream_exact", "hnsw", "ivf"))
    if (method == "auto") {
        method <- fastembedr_knn_selection(backend, reference_rows, features,
            k, "euclidean", target_recall, n_query = query_rows,
            self_query = FALSE, file_backed = TRUE,
            allow_ivf = backend != "metal")$method
    }
    if (backend == "metal" && method != "exact") stop(
        "EXPERIMENTAL Metal landmark KNN supports exact search only.",
        call. = FALSE)
    if (backend == "cuda" && !method %in% c("exact", "ivf")) {
        stop("EXPERIMENTAL CUDA KNN supports exact or IVF-Flat; ",
            "no algorithm fallback was used.", call. = FALSE)
    }
    if (backend == "cpu" && method == "ivf") {
        stop("EXPERIMENTAL CPU landmark KNN has no IVF route; ",
            "no algorithm fallback was used.", call. = FALSE)
    }
    if (backend == "cuda" && k > 256L) {
        stop("EXPERIMENTAL CUDA KNN requires k <= 256.",
            call. = FALSE)
    }
    if (backend == "metal" && k > 128L) stop(
        "EXPERIMENTAL Metal landmark KNN requires k <= 128.",
        call. = FALSE)
    method
}

massive_landmark_ef_search <- function(value, method, backend,
        k, reference_rows) {
    value <- integer_scalar(value)
    if (is.na(value) || value < 0L ||
        (value > 0L && value < k + 1L) ||
        value > reference_rows) stop(
        "`ef_search` must be zero or between `k + 1` and ",
        "the reference row count.", call. = FALSE)
    if (value > 0L && (backend != "cpu" || method != "hnsw"))
        stop("`ef_search` requires CPU HNSW landmark search; ",
            "no algorithm fallback was used.", call. = FALSE)
    value
}

massive_knn_cuda_info <- function(provider) {
    if (!identical(provider, "faissR")) stop(
        "CUDA KNN requires faissR; no fallback was used.",
        call. = FALSE)
    if (!isTRUE(faissR::faiss_gpu_available())) stop(
        "EXPERIMENTAL CUDA KNN requires faissR FAISS GPU; ",
        "no CPU fallback was used.", call. = FALSE)
    massive_cuda_memory_cpp()
}

massive_knn_setup <- function(x, reference, k, output, backend,
        n.cores, method, chunk_rows, memory_limit, resume,
        cuda_memory = TRUE, reference_chunk_rows = NULL,
        allow_final_resume = FALSE, ef_search = 0L,
        cuda_provider = "faissR", target_recall = 0.99) {
    if (!inherits(x, "fastEmbedR_massive_matrix"))
        stop("`x` must be a massive_matrix() descriptor.", call. = FALSE)
    if (is.list(reference) && inherits(reference$data,
        "fastEmbedR_massive_matrix")) reference <- reference$data
    if (!inherits(reference, "fastEmbedR_massive_matrix") ||
        x$ncol != reference$ncol ||
        reference$nrow > .Machine$integer.max) stop(
        "Reference dimensions must match and fit R integer IDs.", call. = FALSE)
    backend <- match.arg(backend, c("cpu", "cuda", "metal"))
    cuda_info <- if (backend == "cuda") massive_knn_cuda_info(cuda_provider)
    if (backend == "metal" &&
        (!fastembedr_metal_knn_available() || x$ncol > 16384L))
        stop("Metal KNN needs Metal and <=16,384 columns.", call. = FALSE)
    k <- integer_scalar(k)
    if (is.na(k) || k < 1L || k > reference$nrow)
        stop("`k` must be a positive landmark count.", call. = FALSE)
    method <- massive_knn_method(method, backend, reference$nrow, x$ncol,
        x$nrow, k, target_recall)
    ef_search <- massive_landmark_ef_search(ef_search, method, backend, k,
        reference$nrow)
    if (!is.null(reference_chunk_rows) && method != "stream_exact")
        stop("`reference_chunk_rows` requires `stream_exact`.", call. = FALSE)
    if (method == "stream_exact" &&
        (reference$format == "memory" || k > 65536L))
        stop("Stream exact: file-backed reference; k <= 65,536.", call. = FALSE)
    workers <- normalize_nn_threads(n.cores)
    if (backend == "metal" && workers != 1L) stop("Metal needs one core.")
    resources <- if (method == "stream_exact") massive_full_knn_resources(
        x, k, chunk_rows, reference_chunk_rows, memory_limit, reference
    ) else massive_knn_resources(x, reference, k, method,
        chunk_rows, memory_limit)
    if (backend == "cuda" && cuda_memory)
        resources <- massive_knn_cuda_resources(resources, reference,
            k, method, cuda_info, memory_limit)
    if (backend == "metal") resources <- c(resources, list(
        metal_memory_model = "unified_shared",
        metal_buffer_bytes_estimate = 8 * reference$nrow * reference$ncol +
            8 * resources$chunk_rows * x$ncol))
    paths <- massive_knn_paths(
        output, resources$output_bytes, resume, allow_final_resume)
    list(reference = reference, k = k, backend = backend,
        method = method, workers = workers, resources = resources,
        paths = paths, ef_search = ef_search, target_recall = target_recall,
        cuda_provider = if (backend == "cuda") cuda_provider else NULL)
}

massive_knn_residency <- function(query, reference) {
    if (query$format == "memory" && reference$format == "memory")
        return("resident")
    if (query$format == "memory" || reference$format == "memory")
        return("mixed")
    "file-backed"
}

massive_knn_result <- function(x, setup, state, elapsed,
                                checkpoint, devices) {
    paths <- setup$paths
    out <- list(indices_path = paths[["indices"]],
        distances_path = paths[["distances"]],
        nrow = x$nrow, ncol = setup$k, n_reference = setup$reference$nrow,
        source_identity = if (x$format != "memory")
            massive_checkpoint_source_identity(x) else NULL,
        reference_identity = if (setup$reference$format != "memory")
            massive_checkpoint_source_identity(setup$reference) else NULL,
        output_identity = massive_checkpoint_file_identity(unname(paths)),
        implementation_identity = massive_checkpoint_implementation_identity(),
        faissr_identity = if (setup$backend == "cpu" ||
            identical(state$provider, "faissR"))
            massive_faissr_identity() else NULL,
        knn_provider = state$provider,
        residency = massive_knn_residency(x, setup$reference),
        ivf_tuning_source = state$tuning_source %||% NULL,
        metric = "euclidean", backend = setup$backend,
        method = setup$method, exact = setup$method %in% c(
            "exact", "stream_exact", "sharded_exact"),
        index_reused = setup$backend != "metal" &&
            (setup$backend == "cuda" ||
                setup$method %in% c("hnsw", "exact")),
        target_recall = setup$target_recall,
        recall_status = if (setup$method %in% c("exact", "stream_exact",
            "sharded_exact")) "exact_by_construction" else
                "not_runtime_audited",
        recall_audited = setup$method %in% c(
            "exact", "stream_exact", "sharded_exact"),
        pilot_recall = if (setup$method %in% c("exact", "stream_exact",
            "sharded_exact")) NA_real_ else elapsed$pilot_recall,
        pilot_id_recall = elapsed$pilot_id_recall,
        pilot_min_row_recall = elapsed$pilot_min_row_recall,
        pilot_recall_metric = elapsed$pilot_recall_metric,
        pilot_rows = elapsed$pilot_rows, nlist = elapsed$nlist,
        nprobe = elapsed$nprobe, resources = setup$resources,
        build_seconds = state$build_seconds,
        reference_storage = state$reference_storage,
        spanning_links = isTRUE(state$spanning_links),
        hnsw_settings = if (setup$method == "hnsw")
            c(state$index[c("M", "efConstruction", "efSearch", "tuning_rule")],
                list(build_threads = state$build_threads)) else NULL,
        query_storage = massive_knn_query_storage(x, setup, state),
        query_seconds = elapsed$seconds, checkpoint = checkpoint,
        experimental = TRUE)
    class(out) <- "fastEmbedR_massive_knn"
    if (!is.null(devices)) out$gpu_devices <- devices
    out
}

massive_knn_query_storage <- function(x, setup, state) {
    if (setup$method == "stream_exact") return(
        if (x$format == "memory") "R_double" else "file_backed_float32")
    if (setup$backend %in% c("cpu", "metal") ||
        identical(state$provider, "faissR"))
        return("R_float32")
    if (setup$backend == "cuda") stop(
        "CUDA KNN index is not owned by faissR.", call. = FALSE)
    "R_double"
}

#' Experimental file-backed query-to-landmark nearest neighbors
#'
#' Searches a disk-backed matrix in bounded query batches. The default
#' search keeps the landmark reference in RAM or VRAM. Explicit CPU
#' `stream_exact` scans bounded reference blocks without materializing the
#' full landmark matrix; this exact route is quadratic in query and
#' landmark counts. CPU exact and persistent faissR HNSW, and CUDA exact
#' or IVF-Flat search retain references across query batches. Metal exact
#' search retains a host float32 reference but reuploads it each batch.
#' CUDA needs faissR FAISS GPU support for the single-device landmark route.
#' Sharded landmark and full-graph CUDA search also use faissR.
#' Landmark faissR IVF uses a heuristic until a separate exact-reference
#' audit is run. Sharded IVF-Flat calibrates on the first query batch;
#' pilot recall is not guaranteed for later rows. For CUDA IVF,
#' `pilot_recall` counts distance-equivalent ties at the exact kth distance;
#' `pilot_id_recall` reports mean neighbor-ID overlap. Persistent sharded
#' IVF also requires tie-aware `pilot_min_row_recall` and mean strict
#' `pilot_id_recall` to meet the target. `pilot_min_strict_row_recall`
#' and `pilot_tied_rows` expose boundary-tie effects. Stricter probing
#' can increase query time substantially.
#' With `method = "auto"`, faissR selects an available search method
#' using the input shape, query count, `k`, and recall target.
#' Output files contain row-major, one-based `uint32` landmark indices and
#' float32 distances. File-backed CPU HNSW streams reference chunks through
#' faissR into a resident index; the index itself is not disk resident.
#' HNSW's 0.99 recall is a target, not a measured result.
#' Checkpointed HNSW uses one index-build thread for reproducible resume;
#' `n.cores` still controls query search. The effective build thread count
#' is recorded in `hnsw_settings`.
#' Explicit CUDA `sharded_exact` builds one bounded reference shard at a
#' time and merges exact candidates on disk. It rereads every query for
#' each shard and can be much slower than an in-VRAM index.
#'
#' @param x Query `massive_matrix()` descriptor.
#' @param reference Landmark `massive_matrix()` descriptor or the result of
#'   `massive_select_landmarks()`.
#' @param k Number of nearest landmarks.
#' @param output New file prefix for `.indices.u32` and `.distances.f32`.
#' @param backend `"cpu"`, `"cuda"`, or `"metal"`. Metal uses exact
#'   search with bounded query batches and a resident reference.
#' @param n.cores CPU worker count.
#' @param method `"auto"`, `"exact"` (also Metal), `"stream_exact"` (CPU with a
#'   file-backed reference), `"hnsw"` (CPU faissR), `"ivf"` (CUDA), or
#'   `"sharded_exact"` or `"sharded_ivf"` (CUDA with a file-backed
#'   reference). Sharded IVF is approximate and needs a recall audit.
#' @param chunk_rows Maximum query rows per batch.
#' @param reference_chunk_rows Maximum reference rows per batch for
#'   `"stream_exact"`, `"sharded_exact"`, or `"sharded_ivf"`;
#'   otherwise must be `NULL`.
#' @param memory_limit Working memory for KNN. CUDA uses the smaller of
#'   available VRAM and the device budget. One value limits both RAM and VRAM.
#'   Workers share the RAM budget. The VRAM limit applies per GPU.
#'   Use `list(ram = "16GB", vram = "8GB")` for separate limits.
#' @param checkpoint Save completed KNN batches to a sidecar file.
#'   Multi-GPU `"sharded_ivf"` checkpoints only completed GPU query shards.
#'   Single-GPU `"sharded_ivf"` does not support checkpointing.
#' @param resume Continue from matching partial KNN files and checkpoint.
#'   Sharded exact CUDA search commits every 100 query blocks and at each
#'   reference-shard boundary. Multi-GPU sharded IVF reuses completed GPU
#'   shards but restarts an interrupted shard from its first query row.
#' @param devices Optional CUDA device indices. Multiple devices search
#'   disjoint query ranges, including with `sharded_exact`. Checkpointing
#'   requires file-backed query and reference sources.
#' @param checkpoint_every Commit every this many query blocks for sharded
#'   CUDA search. Other search methods use their existing checkpoint policy.
#' @param ef_search CPU HNSW landmark search effort. Zero uses the faissR
#'   preset. A positive value must be at least `k + 1`; it changes search
#'   effort but does not guarantee recall, which needs a separate audit.
#' @param target_recall Requested tuning tier: `0.9`, `0.95`, or `0.99`.
#'   `NULL` uses `options(fastEmbedR.target_recall = ...)`, then `0.99`.
#' @return A lightweight `fastEmbedR_massive_knn` descriptor.
#' @keywords internal
massive_landmark_knn <- function(x, reference, k, output,
        backend = "cpu", n.cores = 1L,
        method = c("auto", "exact", "stream_exact",
            "hnsw", "ivf", "sharded_exact", "sharded_ivf"),
        chunk_rows = NULL, reference_chunk_rows = NULL,
        memory_limit = fastembedr_memory_option(),
        checkpoint = FALSE, resume = FALSE, devices = NULL,
        checkpoint_every = 100L, ef_search = 0L, target_recall = NULL) {
    target_recall <- fastembedr_target_recall(target_recall)
    massive_checkpoint_validate_controls(checkpoint, resume)
    method <- match.arg(method)
    checkpoint_every <- integer_scalar(checkpoint_every)
    if (is.na(checkpoint_every) || checkpoint_every < 1L) stop(
        "`checkpoint_every` must be a positive integer.", call. = FALSE)
    if ((method %in% c("sharded_exact", "sharded_ivf") || !is.null(devices)) &&
        !identical(integer_scalar(ef_search), 0L)) stop(
        "`ef_search` needs single-device CPU HNSW.")
    if (method %in% c("sharded_exact", "sharded_ivf")) return(
        massive_landmark_knn_sharded(x, reference, k, output,
            backend, n.cores, chunk_rows, reference_chunk_rows,
            memory_limit, checkpoint, resume, devices, method,
            checkpoint_every, target_recall))
    if (checkpoint_every != 100L)
        stop("`checkpoint_every` requires sharded CUDA search.")
    if (!is.null(reference_chunk_rows) && backend == "cuda")
        stop("CUDA does not support reference_chunk_rows; no fallback.")
    if (!is.null(devices)) {
        devices <- massive_validate_devices(devices, backend, x$nrow)
        if (length(devices) > 1L) return(massive_knn_devices(x,
            reference, k, output, n.cores, method, chunk_rows,
            memory_limit, checkpoint, resume, devices, target_recall))
        massive_cuda_select_cpp(devices[1L])
    }
    setup <- massive_knn_setup(x, reference, k, output, backend,
        n.cores, method, chunk_rows, memory_limit, resume,
        reference_chunk_rows = reference_chunk_rows, ef_search = ef_search,
        cuda_provider = if (backend == "cuda") "faissR" else NULL,
        target_recall = target_recall)
    saved <- if (resume) massive_knn_checkpoint(x, setup, TRUE) else NULL
    message("EXPERIMENTAL landmark KNN: ", setup$method, "; ", setup$backend)
    state <- massive_knn_reference(setup$reference, setup$k, setup$method,
        if (checkpoint && setup$method == "hnsw") 1L else setup$workers,
        setup$backend, setup$resources, ef_search = setup$ef_search,
        cuda_provider = setup$cuda_provider %||% "faissR",
        target_recall = target_recall)
    if (checkpoint && !resume) saved <- massive_knn_checkpoint(x,setup,FALSE)
    elapsed <- massive_knn_stream(x, state, setup$k, setup$method,
        setup$workers, setup$backend, setup$resources, setup$paths, saved)
    massive_knn_result(x, setup, state, elapsed, checkpoint, devices)
}

massive_landmark_shard_batch <- function(x, reference, setup,
        state, shard_first, shard_rows, query_first, first_shard,
        capture_pilot = FALSE) {
    rows <- as.integer(min(setup$resources$chunk_rows,
        x$nrow - query_first + 1))
    query <- massive_read_rows_cpp(x, query_first, rows,
        4 * rows * x$ncol, TRUE)
    found <- massive_knn_query(state, query,
        as.integer(min(setup$k, shard_rows)),
        if (setup$method == "sharded_ivf") "ivf" else "exact",
        setup$workers, "cuda")
    search <- if (setup$method == "sharded_ivf") "ivf" else "exact"
    if (!identical(found$backend_used,
            "faiss_gpu_persistent_query") ||
        !identical(found$method, search) ||
        !isTRUE(found$index_reused)) stop(
        "Sharded landmark KNN changed CUDA algorithm.",
        call. = FALSE)
    massive_merge_knn_shard_cpp(
        paste0(setup$paths[["indices"]], ".part"),
        paste0(setup$paths[["distances"]], ".part"),
        found$indices, found$distances, query_first,
        shard_first, shard_rows, reference$nrow, setup$k,
        first_shard, x$nrow, FALSE)
    list(rows = rows, pilot = if (capture_pilot) {
        massive_knn_probe_signature(found)
    } else NULL, metadata = massive_knn_metadata(found))
}

massive_landmark_shard_probe <- function(x, setup, state,
        saved, shard_rows) {
    if (is.null(saved) || saved$state$completed_rows == 0)
        return(invisible(NULL))
    rows <- as.integer(min(setup$resources$chunk_rows, x$nrow))
    query <- massive_read_rows_cpp(x, 1L, rows,
        4 * rows * x$ncol, TRUE)
    found <- massive_knn_query(state, query,
        as.integer(min(setup$k, shard_rows)),
        if (setup$method == "sharded_ivf") "ivf" else "exact",
        setup$workers, "cuda")
    if (!identical(massive_knn_probe_signature(found),
        saved$state$pilot_signature)) stop(
        "Rebuilt landmark shard differs from checkpoint pilot.",
        call. = FALSE)
    invisible(NULL)
}

massive_landmark_shard_commit <- function(saved, batch, done,
        total, setup) {
    if (is.null(saved)) return(NULL)
    if (is.null(saved$state$pilot_signature))
        saved$state$pilot_signature <- batch$pilot
    number <- ceiling(done / setup$resources$chunk_rows)
    if (done == total || number %% setup$checkpoint_every == 0) {
        saved$state$completed_rows <- done
        massive_checkpoint_write(saved$state, saved$path)
    }
    saved
}

massive_landmark_assert_sources <- function(x, reference, identity) {
    if (!identical(identity$query,
        massive_checkpoint_source_identity(x)) ||
        !identical(identity$reference,
        massive_checkpoint_source_identity(reference))) stop(
        "Sharded KNN source changed during search.", call. = FALSE)
}

massive_landmark_run_shard <- function(x, reference, setup,
        identity, shard, saved) {
    n_shards <- setup$resources$n_shards
    base <- floor(reference$nrow / n_shards)
    extra <- reference$nrow %% n_shards
    first <- 1 + shard * base + min(shard, extra)
    count <- base + as.integer(shard < extra)
    view <- massive_matrix_rows(reference, first, count)
    search <- if (setup$method == "sharded_ivf") "ivf" else "exact"
    state <- massive_knn_reference(view,
        as.integer(min(setup$k, count)), search, setup$workers,
        "cuda", cuda_provider = "faissR", target_recall = setup$target_recall)
    massive_landmark_shard_probe(x, setup, state, saved, count)
    if (shard == 0L && !is.null(saved))
        massive_sharded_restore_first(setup$parts,
            saved$state$completed_rows, setup$k)
    query_first <- (saved$state$completed_rows %||% 0) + 1
    query_seconds <- 0
    metadata <- NULL
    while (query_first <= x$nrow) {
        massive_landmark_assert_sources(x, reference, identity)
        started <- proc.time()[[3L]]
        batch <- massive_landmark_shard_batch(x, reference,
            setup, state, first, count, query_first, shard == 0L,
            !is.null(saved) &&
                is.null(saved$state$pilot_signature))
        if (is.null(metadata)) metadata <- batch$metadata
        query_seconds <- query_seconds + unname(proc.time()[[3L]] - started)
        done <- query_first + batch$rows - 1
        saved <- massive_landmark_shard_commit(saved, batch, done,
            x$nrow, setup)
        query_first <- done + 1
        if (floor(20 * done / x$nrow) >
            floor(20 * (done - batch$rows) / x$nrow)) {
            message("EXPERIMENTAL CUDA landmark shard ", shard + 1L,
                "/", n_shards, ": ", done, "/", x$nrow, " query rows")
        }
    }
    if (!is.null(saved)) {
        saved$state$shard <- shard + 1L
        saved$state$completed_rows <- 0
        saved$state$pilot_signature <- NULL
        massive_checkpoint_write(saved$state, saved$path)
    }
    build_seconds <- state$build_seconds
    rm(state)
    invisible(gc(FALSE))
    list(build_seconds = build_seconds, query_seconds = query_seconds,
        saved = saved, metadata = metadata)
}

massive_landmark_shard_stream <- function(x, reference, setup,
        identity, saved) {
    build_seconds <- 0
    query_seconds <- 0
    settings <- list()
    start <- saved$state$shard %||% 0L
    if (start < setup$resources$n_shards) {
        for (shard in seq.int(start,
            setup$resources$n_shards - 1L)) {
            step <- massive_landmark_run_shard(x, reference, setup,
                identity, shard, saved)
            build_seconds <- build_seconds + step$build_seconds
            query_seconds <- query_seconds + step$query_seconds
            settings[[length(settings) + 1L]] <- step$metadata
            saved <- step$saved
        }
    }
    list(build_seconds = build_seconds,
        query_seconds = query_seconds, saved = saved,
        settings = settings)
}

massive_landmark_sharded_setup <- function(x, reference, k, output,
        backend, n.cores, chunk_rows, reference_chunk_rows,
        memory_limit, checkpoint, resume, devices,
        allow_final_resume = FALSE, method = "sharded_exact",
        checkpoint_every = 100L, target_recall = 0.99) {
    if (backend != "cuda") stop(
        "Sharded exact KNN needs CUDA; no fallback.", call. = FALSE)
    if (method == "sharded_ivf" && (checkpoint || resume)) stop(
        "Sharded IVF checkpoint and resume are unavailable.",
        call. = FALSE)
    if (is.list(reference) &&
        inherits(reference$data, "fastEmbedR_massive_matrix"))
        reference <- reference$data
    if (!inherits(x, "fastEmbedR_massive_matrix") ||
        !inherits(reference, "fastEmbedR_massive_matrix") ||
        x$format == "memory" || reference$format == "memory" ||
        x$ncol != reference$ncol || x$nrow > .Machine$integer.max ||
        reference$nrow > .Machine$integer.max) stop(
        "Sharded CUDA KNN needs matching file-backed matrices.",
        call. = FALSE)
    k <- integer_scalar(k)
    if (is.na(k) || k < 1L || k > min(256L, reference$nrow)) stop(
        "Sharded CUDA KNN requires 1 <= k <= min(256, landmarks).",
        call. = FALSE)
    devices <- massive_validate_devices(devices, backend, x$nrow)
    if (length(devices) > 1L) stop(
        "Sharded CUDA KNN supports one device.", call. = FALSE)
    if (length(devices) == 1L) massive_cuda_select_cpp(devices)
    resources <- massive_cuda_sharded_resources(reference, k,
        chunk_rows, reference_chunk_rows, memory_limit, x$nrow,
        exclude_self = FALSE,
        method = if (method == "sharded_ivf") "ivf_sharded" else
            "exact")
    paths <- massive_knn_paths(output, resources$output_bytes, resume,
        allow_final_resume)
    setup <- list(paths = paths, reference = reference, k = k,
        backend = backend, method = method,
        workers = normalize_nn_threads(n.cores),
        resources = resources, checkpoint_every = checkpoint_every,
        target_recall = target_recall,
        cuda_provider = "faissR")
    identity <- list(query = massive_checkpoint_source_identity(x),
        reference = massive_checkpoint_source_identity(reference))
    parts <- stats::setNames(paste0(paths, ".part"), names(paths))
    setup$parts <- parts
    saved <- if (checkpoint) massive_sharded_checkpoint(x, setup,
        paths, backend, resume, identity) else NULL
    list(setup = setup, identity = identity, saved = saved,
        devices = devices, reference = reference)
}

massive_landmark_knn_sharded <- function(x, reference, k, output,
        backend, n.cores, chunk_rows, reference_chunk_rows,
        memory_limit, checkpoint, resume, devices, method,
        checkpoint_every, target_recall) {
    if (!is.null(devices)) {
        devices <- massive_validate_devices(devices, backend, x$nrow)
        if (length(devices) > 1L) return(
            massive_knn_sharded_devices(x, reference, k, output,
                n.cores, chunk_rows, reference_chunk_rows,
                memory_limit, checkpoint, resume, devices, method,
                checkpoint_every, target_recall))
    }
    request <- massive_landmark_sharded_setup(x, reference, k,
        output, backend, n.cores, chunk_rows, reference_chunk_rows,
        memory_limit, checkpoint, resume, devices,
        method = method, checkpoint_every = checkpoint_every,
        target_recall = target_recall)
    setup <- request$setup
    parts <- setup$parts
    committed <- FALSE
    on.exit(if (!committed && is.null(request$saved)) unlink(parts))
    elapsed <- massive_landmark_shard_stream(x, request$reference,
        setup, request$identity, request$saved)
    massive_landmark_assert_sources(x, request$reference,
        request$identity)
    massive_knn_finish(NULL, NULL, parts, setup$paths, x$nrow,
        setup$k)
    committed <- TRUE
    if (!is.null(elapsed$saved)) unlink(elapsed$saved$path)
    state <- list(build_seconds = elapsed$build_seconds,
        reference_storage = "R_float32", provider = "faissR")
    timing <- list(seconds = elapsed$query_seconds,
        pilot_recall = NA_real_, pilot_rows = 0L,
        nlist = if (method == "sharded_ivf") NA_integer_ else 0L,
        nprobe = if (method == "sharded_ivf") NA_integer_ else 0L)
    result <- massive_knn_result(x, setup, state, timing,
        checkpoint, request$devices)
    if (method == "sharded_ivf") {
        result$ivf_settings <- elapsed$settings
    }
    result$resumed <- resume
    result
}

#' Read a bounded range of experimental landmark KNN rows
#'
#' @param x A `fastEmbedR_massive_knn` descriptor.
#' @param first First one-based query row.
#' @param n Number of consecutive query rows to inspect.
#' @return A list of resident `indices` and `distances` matrices.
#'   Large neighbor IDs are returned as exact doubles.
#' @keywords internal
massive_read_knn_rows <- function(x, first = 1, n = 6L) {
    if (!inherits(x, "fastEmbedR_massive_knn")) {
        stop("`x` must be a massive_landmark_knn() result.",
            call. = FALSE)
    }
    first <- as.numeric(first)
    count <- integer_scalar(n)
    if (length(first) != 1L || !is.finite(first) ||
        first < 1 || first != floor(first) ||
        is.na(count) || count < 1L) {
        stop("`first` and `n` must be positive integer counts.",
            call. = FALSE)
    }
    massive_read_knn_rows_cpp(
        x$indices_path, x$distances_path, x$nrow, x$ncol,
        x$n_reference, first, count, 128e6
    )
}

massive_knn_audit_identity <- function(knn, query, reference, count) {
    if (!inherits(knn, "fastEmbedR_massive_knn") ||
        !inherits(query, "fastEmbedR_massive_matrix") ||
        !inherits(reference, "fastEmbedR_massive_matrix") ||
        query$format == "memory" || reference$format == "memory" ||
        is.na(count) || count < 1L ||
        count > min(knn$nrow, 10000L) ||
        knn$nrow != query$nrow || knn$n_reference != reference$nrow ||
        query$ncol != reference$ncol) stop(
        "Recall audit needs matching file-backed query and reference.",
        call. = FALSE)
    list(query = massive_checkpoint_source_identity(query),
        reference = massive_checkpoint_source_identity(reference),
        output = massive_checkpoint_file_identity(
            c(knn$indices_path, knn$distances_path)))
}

massive_knn_audit_verify <- function(knn, query, reference,
                                        identity) {
    current <- massive_knn_audit_identity(knn, query, reference, 1L)
    if (!identical(identity, current) ||
        !identical(identity$query, knn$source_identity) ||
        !identical(identity$reference, knn$reference_identity) ||
        !identical(identity$output, knn$output_identity)) stop(
        "Recall audit inputs or neighbor files changed since fitting.",
        call. = FALSE)
}

#' EXPERIMENTAL measured recall for file-backed landmark neighbors
#'
#' Compares evenly spaced query rows with an independent streamed exact
#' CPU search. Sampled queries share bounded reference scans; the number
#' of passes is reported in `audit_reference_passes`. This audit can
#' still be expensive and does not certify unsampled rows or change the
#' saved neighbor files. `observed_recall` is strict ID overlap;
#' `distance_equivalent_recall` also accepts ties at the exact kth distance.
#'
#' @param knn A result of [massive_landmark_knn()].
#' @param query,reference Original file-backed matrix descriptors.
#' @param sample_rows Number of query rows to audit (at most 10,000).
#' @param memory_limit RAM budget for exact-search buffers.
#' @return `knn` with sampled mean and minimum row recall, a count of
#'   sampled rows below the target, and sampled row IDs in metadata.
#' @keywords internal
massive_audit_landmark_knn <- function(knn, query, reference,
                                        sample_rows = 32L,
                                        memory_limit = "1GB") {
    if (is.list(reference) &&
        inherits(reference$data, "fastEmbedR_massive_matrix")) {
        reference <- reference$data
    }
    count <- integer_scalar(sample_rows)
    identity <- massive_knn_audit_identity(knn, query, reference, count)
    massive_knn_audit_verify(knn, query, reference, identity)
    resources <- massive_full_knn_resources(query, knn$ncol, count,
        NULL, memory_limit, reference)
    rows <- floor((seq_len(count) - 0.5) * knn$nrow / count) + 1
    recall <- distance_recall <- numeric(count)
    started <- proc.time()[[3L]]
    groups <- split(seq_along(rows), ceiling(seq_along(rows) /
        resources$chunk_rows))
    message("EXPERIMENTAL landmark KNN recall audit: ", count,
        " rows in ", length(groups), " reference pass(es)")
    for (group in groups) {
        exact <- massive_exact_audit_batch(query, reference,
            rows[group], knn$ncol, resources$reference_chunk_rows,
            1L, FALSE, resources$memory_limit_bytes)
        if (!identical(exact$backend_used,
            "faiss_cpu_stream_exact") ||
            !isTRUE(exact$exact)) stop(
            "Recall reference changed algorithm.", call. = FALSE)
        for (i in seq_along(group)) {
            observed <- massive_read_knn_rows(knn,
                rows[group[[i]]], 1L)
            recall[group[[i]]] <- sum(
                observed$indices[1L, ] %in%
                exact$indices[i, ]) / knn$ncol
            distance_recall[group[[i]]] <-
                massive_recall_distance_row(exact$distances[i, ],
                    observed$distances[1L, ])
        }
    }
    massive_knn_audit_verify(knn, query, reference, identity)
    knn$recall_audited <- TRUE
    knn$audit_reference_backend <- "cpu_exact_stream"
    knn$audit_sample_rows <- rows
    knn$audit_reference_passes <- length(groups)
    stats <- massive_recall_summary(recall, knn$target_recall)
    knn[names(stats)] <- stats
    knn$distance_equivalent_recall <- mean(distance_recall)
    knn$distance_equivalent_row_recall <- distance_recall
    knn$audit_seconds <- unname(proc.time()[[3L]] - started)
    knn
}

massive_recall_summary <- function(recall, target) {
    list(observed_recall = mean(recall),
        minimum_row_recall = min(recall),
        sampled_rows_below_target = sum(recall < target),
        sample_target_met = all(recall >= target))
}

massive_recall_distance_row <- function(exact, observed) {
    cutoff <- max(exact)
    tolerance <- 1e-5 * max(1, cutoff)
    mean(is.finite(observed) & observed >= -tolerance &
        observed <= cutoff + tolerance)
}

#' @export
print.fastEmbedR_massive_knn <- function(x, ...) {
    cat("EXPERIMENTAL fastEmbedR landmark KNN\n")
    cat("  queries: ", format(x$nrow, scientific = FALSE),
        "; landmarks: ", format(x$n_reference, scientific = FALSE),
        "; k: ", x$ncol, "\n", sep = "")
    cat("  backend: ", x$backend, "; method: ", x$method,
        "\n", sep = "")
    invisible(x)
}

#' @export
head.fastEmbedR_massive_knn <- function(x, n = 6L, ...) {
    massive_read_knn_rows(x, n = min(n, x$nrow))
}

massive_full_knn_resources <- function(x, k, chunk_rows,
        reference_chunk_rows, memory_limit, reference_source = x) {
    limit <- massive_memory_bytes(memory_limit)
    reference <- reference_chunk_rows %||% 8192L
    query <- chunk_rows %||% 256L
    valid <- function(value) is.numeric(value) && length(value) == 1L &&
        is.finite(value) && value >= 1 && value == floor(value) &&
        value <= .Machine$integer.max
    if (!valid(reference) || !valid(query)) {
        stop("KNN chunk sizes must be positive integer counts.",
            call. = FALSE)
    }
    resident <- if (x$format == "memory") {
        x$nrow * x$ncol * 8
    } else 0
    fixed <- resident + 64 * 1024^2
    reference <- as.integer(min(reference,
        floor((0.7 * limit - fixed) / (4 * reference_source$ncol)),
        floor(256e6 / (4 * reference_source$ncol))))
    query <- as.integer(min(query,
        floor((0.7 * limit - fixed - reference * x$ncol * 4) /
            (4 * x$ncol + 40 * k)),
        floor(256e6 / (4 * x$ncol)),
        floor(128e6 / (12 * k))))
    if (is.na(reference) || is.na(query) ||
        reference < 1L || query < 1L) {
        stop("Exact streamed KNN buffers exceed `memory_limit`.",
            call. = FALSE)
    }
    list(chunk_rows = query, reference_chunk_rows = reference,
        peak_ram_bytes = fixed + reference * x$ncol * 4 +
            query * (4 * x$ncol + 40 * k),
        output_bytes = as.double(x$nrow) * k * 8,
        memory_limit_bytes = limit)
}

massive_full_knn_checkpoint <- function(x, setup, resume) {
    path <- paste0(setup$output, ".checkpoint.rds")
    identity <- list(version = 2L,
        implementation = massive_checkpoint_implementation_identity(),
        faissr = if (setup$method == "exact")
            massive_faissr_identity() else NULL,
        source = massive_checkpoint_source_identity(x),
        output = setup$output, k = setup$k,
        query_rows = setup$resources$chunk_rows,
        reference_rows = setup$resources$reference_chunk_rows,
        workers = setup$workers,
        backend = setup[["backend"]] %||% "cpu",
        gpu_identity = if (identical(setup$backend, "cuda"))
            massive_cuda_device_uuids(setup$device) else NULL,
        method = setup$method,
        provider_method = setup$backend_used,
        target_recall = setup$target_recall,
        checkpoint_every = setup$checkpoint_every)
    if (!is.null(setup$posting_identity)) {
        identity$posting <- setup$posting_identity
    }
    signature <- massive_checkpoint_signature(identity)
    if (!resume) {
        if (file.exists(path)) {
            stop("Full-graph checkpoint exists; use `resume = TRUE`.",
                call. = FALSE)
        }
        state <- list(signature = signature, completed_rows = 0)
        massive_checkpoint_write(state, path)
        return(list(state = state, path = path))
    }
    state <- tryCatch(readRDS(path), error = function(e) NULL)
    rows <- state$completed_rows
    parts <- paste0(setup$paths, ".part")
    sizes <- if (all(file.exists(parts))) {
        file.info(parts)$size
    } else c(0, 0)
    if (!is.list(state) || !identical(state$signature, signature) ||
        !is.numeric(rows) || length(rows) != 1L ||
        !is.finite(rows) || rows != floor(rows) ||
        rows < 0 || rows > x$nrow ||
        (rows < x$nrow && rows %% setup$resources$chunk_rows != 0) ||
        (rows > 0 && !all(file.exists(parts))) ||
        anyNA(sizes) || any(sizes < rows * setup$k * 4) ||
        any(sizes > x$nrow * setup$k * 4)) {
        stop("Full-graph checkpoint or partial files do not match.",
            call. = FALSE)
    }
    list(state = state, path = path)
}

massive_full_knn_commit <- function(batch, streams, completed, saved,
        setup, posting_bytes = NULL, save_now = TRUE) {
    if (!identical(batch$backend_used, setup$backend_used) ||
        !identical(batch$exact, setup$exact)) {
        stop("Full-graph backend metadata is invalid.",
            call. = FALSE)
    }
    writeBin(as.integer(t(batch$indices)), streams$indices,
        size = 4L, endian = "little")
    writeBin(as.vector(t(batch$distances)), streams$distances,
        size = 4L, endian = "little")
    if (is.null(saved) || !save_now) return(saved)
    flush(streams$indices)
    flush(streams$distances)
    saved$state$completed_rows <- completed
    if (!is.null(posting_bytes))
        saved$state$posting_read_bytes <- posting_bytes
    massive_checkpoint_write(saved$state, saved$path)
    saved
}

massive_full_knn_assert_source <- function(x, identity) {
    if (!is.null(identity) && !identical(identity,
        massive_checkpoint_source_identity(x))) stop(
        "Full-graph source changed during search.",
        call. = FALSE)
}

massive_full_knn_finish_stream <- function(indices, distances,
        parts, setup, rows, measurement) {
    truncate(indices)
    truncate(distances)
    close(indices)
    close(distances)
    if (is.function(setup$before_finish)) {
        setup$before_finish(parts, measurement)
    }
    massive_knn_finish(NULL, NULL, parts, setup$paths,
        rows, setup$k)
}

massive_full_knn_stream_batches <- function(x, setup,
        saved, streams, completed, identity) {
    started <- proc.time()[[3L]]
    search_seconds <- write_seconds <- 0
    posting_bytes <- saved$state$posting_read_bytes %||%
        if (completed > 0 && !is.null(setup$posting_identity))
            NA_real_ else 0
    first <- completed + 1
    reported <- -1L
    while (first <= x$nrow) {
        massive_full_knn_assert_source(x, identity)
        rows <- as.integer(min(setup$resources$chunk_rows,
            x$nrow - first + 1))
        batch_started <- proc.time()[[3L]]
        batch <- setup$search_batch(first, rows)
        search_seconds <- search_seconds + proc.time()[[3L]] - batch_started
        posting_bytes <- posting_bytes +
            (batch$posting_read_bytes %||% 0)
        massive_full_knn_assert_source(x, identity)
        first <- first + rows
        done <- first - 1
        save_now <- done == x$nrow ||
            ceiling(done / setup$resources$chunk_rows) %%
                setup$checkpoint_every == 0
        write_started <- proc.time()[[3L]]
        saved <- massive_full_knn_commit(batch, streams, done,
            saved, setup, posting_bytes, save_now)
        write_seconds <- write_seconds + proc.time()[[3L]] - write_started
        progress <- floor(20 * done / x$nrow)
        if (progress > reported) {
            message("EXPERIMENTAL full KNN: ", done, "/",
                x$nrow, " rows")
            reported <- progress
        }
    }
    measurement <- list(seconds = proc.time()[[3L]] - started,
        posting_read_bytes = posting_bytes, search_seconds = search_seconds,
        graph_write_seconds = write_seconds)
    list(saved = saved, measurement = measurement)
}

massive_full_knn_stream <- function(x, setup, saved) {
    parts <- stats::setNames(paste0(unname(setup$paths), ".part"),
        names(setup$paths))
    completed <- saved$state$completed_rows %||% 0
    streams <- massive_knn_open_parts(parts, completed, setup$k)
    committed <- FALSE
    on.exit({
        try(close(streams$indices), silent = TRUE)
        try(close(streams$distances), silent = TRUE)
        if (!committed && is.null(saved)) unlink(parts)
    })
    identity <- if (is.null(x$path)) NULL else
        massive_checkpoint_source_identity(x)
    batches <- massive_full_knn_stream_batches(x, setup,
        saved, streams, completed, identity)
    saved <- batches$saved
    measurement <- batches$measurement
    finish_started <- proc.time()[[3L]]
    massive_full_knn_finish_stream(streams$indices,
        streams$distances, parts, setup, x$nrow, measurement)
    committed <- TRUE
    if (!is.null(saved)) unlink(saved$path)
    finish_seconds <- proc.time()[[3L]] - finish_started
    measurement$seconds <- measurement$seconds + finish_seconds
    measurement$graph_write_seconds <- measurement$graph_write_seconds +
        finish_seconds
    measurement
}

massive_hnsw_sharded_resources <- function(x, k, chunk_rows,
        reference_chunk_rows, memory_limit, target_recall = 0.99,
        hnsw_build = NULL) {
    if (x$format == "memory") stop(
        "Sharded HNSW needs a file-backed matrix.", call. = FALSE)
    plan <- faissr_knn_select_cpp(list(backend = "cpu", metric = "euclidean",
        cpu_method = "hnsw", n_reference = integer_scalar(x$nrow),
        n_features = integer_scalar(x$ncol), n_query = integer_scalar(x$nrow),
        k = integer_scalar(k), self_query = TRUE, file_backed = TRUE,
        allow_ivf = FALSE, target_recall = target_recall,
        hnsw_build_m = hnsw_build$m,
        memory_limit_bytes = massive_memory_bytes(memory_limit),
        chunk_rows = chunk_rows, reference_chunk_rows = reference_chunk_rows
    ))$resources
    if (is.null(plan)) stop("The installed faissR lacks file-backed ",
        "HNSW resource planning.", call. = FALSE)
    plan
}

massive_cuda_sharded_resources <- function(x, k, chunk_rows,
        reference_chunk_rows, memory_limit, query_rows = x$nrow,
        exclude_self = TRUE, method = "exact") {
    if (x$format == "memory") stop(
        "Sharded CUDA search needs a file source.", call. = FALSE)
    info <- massive_cuda_shard_info()
    if (exclude_self && k > 255L) stop("CUDA k exceeds 255.", call. = FALSE)
    limit <- massive_memory_bytes(memory_limit)
    requested <- reference_chunk_rows %||% x$nrow
    requested_query <- chunk_rows %||% 8192L
    if (is.na(integer_scalar(requested)) || requested < 2L ||
        is.na(integer_scalar(requested_query)) ||
        requested_query < 1L) stop(
        "CUDA shard sizes must be positive integer counts.",
        call. = FALSE)
    fixed <- 128 * 1024^2
    index_bytes <- if (method == "ivf_sharded") 12 else 8
    per_query <- 12 * x$ncol + 32 * (k + 1)
    host_max <- floor((0.7 * limit - fixed - per_query) / (16 * x$ncol))
    gpu_budget <- massive_cuda_knn_budget(info, memory_limit)
    gpu_max <- floor((gpu_budget - fixed - per_query) /
        (index_bytes * x$ncol))
    shard_rows <- min(requested, host_max, gpu_max, x$nrow)
    if (!is.finite(shard_rows) || shard_rows < 2L) stop(
        "CUDA reference shard exceeds RAM or free VRAM budget.",
        call. = FALSE)
    shards <- min(ceiling(x$nrow / shard_rows), floor(x$nrow / 2))
    shard_rows <- ceiling(x$nrow / shards)
    if (shard_rows > min(requested, host_max, gpu_max))
        stop("Balanced CUDA shards exceed the limit.", call. = FALSE)
    host_free <- 0.7 * limit - fixed - 16 * shard_rows * x$ncol
    gpu_free <- gpu_budget - fixed -
        index_bytes * shard_rows * x$ncol
    rows <- as.integer(min(requested_query, floor(host_free / per_query),
        floor(gpu_free / per_query), floor(128e6 / (8 * x$ncol)),
        floor(128e6 / (12 * (k + 1)))))
    if (is.na(rows) || rows < 1L) stop(
        "CUDA query batch exceeds memory budget.", call. = FALSE)
    list(chunk_rows = rows, reference_chunk_rows = shard_rows,
        n_shards = as.integer(shards),
        query_batches = ceiling(query_rows / rows) * shards,
        minimum_query_read_bytes = query_rows * x$ncol * 4 * shards,
        peak_ram_bytes = fixed + 16 * shard_rows * x$ncol + rows * per_query,
        peak_vram_bytes = fixed + index_bytes * shard_rows * x$ncol +
            rows * per_query,
        free_vram_bytes = info$free_bytes,
        vram_budget_bytes = gpu_budget, gpu_device = info$device,
        output_bytes = query_rows * k * 8, memory_limit_bytes = limit)
}

massive_cuda_shard_info <- function() {
    if (!isTRUE(faissR::faiss_gpu_available())) stop(
        "Sharded CUDA KNN requires faissR GPU.", call. = FALSE)
    massive_cuda_memory_cpp()
}

massive_metal_sharded_resources <- function(x, k, chunk_rows,
        reference_chunk_rows, memory_limit) {
    if (x$format == "memory") stop(
        "Sharded Metal search needs a file source.", call. = FALSE)
    if (!fastembedr_metal_knn_available()) stop(
        "Full Metal KNN requires native Metal; no CPU fallback.",
        call. = FALSE)
    if (x$ncol > 16384L || k > 127L) stop(
        "Metal exact KNN needs at most 16,384 columns and k <= 127.",
        call. = FALSE)
    requested <- reference_chunk_rows %||% x$nrow
    query <- chunk_rows %||% 8192L
    if (is.na(integer_scalar(requested)) || requested < 2L ||
        is.na(integer_scalar(query)) || query < 1L) stop(
        "Metal shard sizes must be positive integer counts.",
        call. = FALSE)
    limit <- massive_memory_bytes(memory_limit)
    fixed <- 64 * 1024^2
    max_ref <- floor(min((0.7 * limit - fixed) /
        (20 * x$ncol), 128 * 1024^2 / (4 * x$ncol)))
    shard_rows <- min(requested, max_ref, x$nrow)
    if (!is.finite(shard_rows) || shard_rows < 2L) stop(
        "Metal reference shard exceeds the RAM budget.", call. = FALSE)
    shards <- min(ceiling(x$nrow / shard_rows), floor(x$nrow / 2))
    shard_rows <- ceiling(x$nrow / shards)
    if (shard_rows > min(requested, max_ref)) stop(
        "Balanced Metal shards exceed the RAM budget.", call. = FALSE)
    per_query <- 20 * x$ncol + 32 * (k + 1)
    # faissR's native file-backed entry point accepts at most 10,000 rows.
    rows <- as.integer(min(query, 10000L, floor((0.7 * limit - fixed -
        20 * shard_rows * x$ncol) / per_query),
        floor(64 * 1024^2 / per_query)))
    if (is.na(rows) || rows < 1L) stop(
        "Metal query batch exceeds the RAM budget.", call. = FALSE)
    input_bytes <- as.double(x$nrow) * x$ncol * 4
    batches <- ceiling(x$nrow / rows)
    list(chunk_rows = rows, reference_chunk_rows = shard_rows,
        n_shards = as.integer(shards),
        query_batches = batches * shards,
        minimum_query_read_bytes = input_bytes * shards,
        minimum_reference_read_bytes = input_bytes,
        peak_ram_bytes = fixed + 20 * shard_rows * x$ncol +
            rows * per_query,
        metal_buffer_bytes_estimate = 4 * shard_rows * x$ncol +
            rows * (4 * x$ncol + 8 * (k + 1)),
        metal_memory_model = "unified_shared",
        output_bytes = as.double(x$nrow) * k * 8,
        memory_limit_bytes = limit)
}

massive_sharded_signature <- function(setup, backend, source_identity) {
    faissr_cuda <- identical(setup$cuda_provider, "faissR")
    massive_checkpoint_signature(Filter(Negate(is.null), list(
        version = if (backend == "cpu") 5L else if (faissr_cuda) 3L else 2L,
        source = source_identity,
        implementation = massive_checkpoint_implementation_identity(),
        faissr = if (backend == "cpu" || faissr_cuda)
            massive_faissr_identity() else NULL,
        ef_search = setup$ef_search %||% 0L, hnsw_build = setup$hnsw_build,
        target_recall = setup$target_recall %||% 0.99,
        k = setup$k, backend = backend, method = setup$method,
        workers = setup$workers,
        build_threads = setup$build_workers %||% setup$workers,
        query_rows = setup$resources$chunk_rows,
        reference_rows = setup$resources$reference_chunk_rows,
        n_shards = setup$resources$n_shards,
        memory_limit = setup$memory_policy %||%
            setup$resources$memory_limit_bytes,
        checkpoint_every = setup$checkpoint_every,
        gpu_identity = if (backend == "cuda" && setup$method == "exact")
            massive_cuda_device_uuids(setup$resources$gpu_device) else NULL,
        gpu_device = setup$resources$gpu_device %||% NA_integer_)))
}

massive_sharded_checkpoint <- function(x, setup, paths, backend,
        resume, source_identity = massive_checkpoint_source_identity(x)) {
    path <- sub("\\.indices\\.u32$", ".checkpoint.rds", paths[["indices"]])
    signature <- massive_sharded_signature(setup, backend, source_identity)
    if (!resume) {
        if (file.exists(path)) stop("Sharded checkpoint exists; use resume.")
        state <- list(signature = signature, shard = 0L,
            completed_rows = 0, pilot_signature = NULL,
            active_index = NULL)
        massive_checkpoint_write(state, path)
        return(list(path = path, state = state))
    }
    state <- tryCatch(readRDS(path), error = function(e) NULL)
    if (!is.list(state)) stop("Sharded KNN checkpoint is unreadable.")
    exists <- file.exists(paste0(paths, ".part"))
    sizes <- if (all(exists)) file.info(paste0(paths, ".part"))$size else 0
    full <- as.double(x$nrow) * setup$k * 4
    rows <- state$completed_rows
    shard <- state$shard
    valid <- identical(state$signature, signature) &&
        is.numeric(shard) && length(shard) == 1L &&
        is.finite(shard) && shard == floor(shard) &&
        shard >= 0 && shard <= setup$resources$n_shards &&
        is.numeric(rows) && length(rows) == 1L &&
        is.finite(rows) && rows == floor(rows) &&
        rows >= 0 && rows <= x$nrow &&
        (rows == x$nrow || rows %% setup$resources$chunk_rows == 0) &&
        (rows == 0 || (is.character(state$pilot_signature) &&
            length(state$pilot_signature) == 1L)) &&
        (shard < setup$resources$n_shards || rows == 0) &&
        (!any(exists) || all(exists)) && !anyNA(sizes) &&
        all(sizes >= if (shard == 0) as.double(rows) *
            setup$k * 4 else full) &&
        all(sizes <= full) && (shard == 0 || all(exists)) &&
        (rows == 0 || all(exists))
    if (isTRUE(valid) && backend == "cpu" && rows > 0 &&
        is.null(state$active_index))
        valid <- FALSE
    if (!is.null(state$active_index)) valid <- isTRUE(valid) &&
        massive_hnsw_snapshot_valid(state$active_index, path,
                                    shard, backend)
    if (!isTRUE(valid)) stop("Sharded KNN checkpoint or files do not match.")
    list(path = path, state = state)
}

massive_hnsw_snapshot_valid <- function(snapshot, checkpoint_path,
        shard, backend) {
    if (backend != "cpu" || !is.list(snapshot) ||
        !is.numeric(shard) || length(shard) != 1L ||
        !is.finite(shard)) return(FALSE)
    expected <- paste0(checkpoint_path, ".shard-", shard + 1L,
        ".faiss")
    if (!file.exists(expected) ||
        !identical(snapshot$file, expected) ||
        !identical(snapshot$shard, shard)) return(FALSE)
    bytes <- file.info(expected)$size
    hash <- unname(tools::md5sum(expected))
    is.character(snapshot$md5) && length(snapshot$md5) == 1L &&
        !is.na(hash) && identical(snapshot$md5, hash) &&
        is.numeric(snapshot$bytes) && identical(snapshot$bytes, bytes) &&
        is.list(snapshot$setting) &&
        is.character(snapshot$probe_signature) &&
        length(snapshot$probe_signature) == 1L
}

massive_hnsw_snapshot_probe <- function(x, state, setup, count) {
    rows <- as.integer(min(setup$resources$chunk_rows, x$nrow))
    query <- massive_sharded_query(x, 1L, rows, "faiss_hnsw", "cpu")
    found <- massive_knn_query(state, query,
        as.integer(min(setup$k + 1L, count)),
        "faiss_hnsw", setup$workers, "cpu",
        setup$ef_search %||% 0L)
    massive_knn_probe_signature(found)
}

massive_hnsw_snapshot_save <- function(x, state, setup, saved,
        shard, count, setting) {
    if (is.null(saved)) return(saved)
    path <- paste0(saved$path, ".shard-", shard + 1L, ".faiss")
    temporary <- paste0(path, ".tmp")
    if (file.exists(path) || file.exists(temporary) ||
        !is.null(saved$state$active_index)) stop(
        "HNSW snapshot already exists; preserve and inspect it.",
        call. = FALSE)
    probe <- massive_hnsw_snapshot_probe(x, state, setup, count)
    faissr_hnsw_index_save_cpp(state$index$pointer, temporary)
    bytes <- file.info(temporary)$size
    hash <- unname(tools::md5sum(temporary))
    if (length(bytes) != 1L || !is.finite(bytes) || bytes <= 0 ||
        length(hash) != 1L || is.na(hash) ||
        !file.rename(temporary, path)) stop(
        "Cannot finalize HNSW index snapshot.", call. = FALSE)
    saved$state$active_index <- list(file = path, md5 = hash,
        bytes = bytes, shard = shard, setting = setting,
        probe_signature = probe)
    massive_checkpoint_write(saved$state, saved$path)
    saved
}

massive_hnsw_snapshot_load <- function(x, setup, saved, shard, count) {
    snapshot <- saved$state$active_index
    started <- proc.time()[[3L]]
    workers <- setup$build_workers %||% setup$workers
    pointer <- faissr_hnsw_index_load_cpp(snapshot$file, workers)
    setting <- snapshot$setting
    if (!isTRUE(attr(pointer, "native_persistence_supported")) ||
        !identical(attr(pointer, "n"), as.integer(count)) ||
        !identical(attr(pointer, "p"), as.integer(x$ncol)) ||
        !identical(attr(pointer, "m"), setting$m) ||
        !identical(attr(pointer, "ef_construction"),
            setting$ef_construction) ||
        !identical(attr(pointer, "ef_search"),
            setting$ef_search)) stop(
        "Restored FAISS HNSW index differs from checkpoint.",
        call. = FALSE)
    index <- list(pointer = pointer, method = "faissr_hnsw_persistent",
        M = setting$m, efConstruction = setting$ef_construction,
        efSearch = setting$ef_search,
        tuning_rule = setting$tuning_rule,
        tuning_benchmark_source = setting$tuning_benchmark_source,
        target_recall = setting$target_recall, pilot = setting$pilot)
    state <- list(index = index, build_seconds = 0,
        load_seconds = unname(proc.time()[[3L]] - started),
        reference_storage = "FAISS_native_file", build_threads = workers)
    if (!identical(massive_hnsw_snapshot_probe(x, state, setup, count),
            snapshot$probe_signature)) stop(
        "Restored HNSW index changed the checkpoint probe.",
        call. = FALSE)
    state
}

massive_sharded_restore_first <- function(parts, completed, k) {
    bytes <- completed * k * 4
    for (path in parts[file.exists(parts)]) {
        stream <- file(path, "r+b")
        seek(stream, where = bytes, origin = "start", rw = "write")
        truncate(stream)
        close(stream)
    }
}

massive_sharded_probe <- function(x, state, setup, saved, method,
        backend, count) {
    if (is.null(saved) || saved$state$completed_rows == 0) return()
    rows <- as.integer(min(setup$resources$chunk_rows, x$nrow))
    query <- massive_sharded_query(x, 1L, rows, method, backend,
        setup$cuda_provider %||% "faissR")
    found <- massive_knn_query(state, query,
        as.integer(min(setup$k + 1, count)),
        method, setup$workers, backend, setup$ef_search %||% 0L)
    if (!identical(massive_knn_probe_signature(found),
        saved$state$pilot_signature)) stop(
        "Rebuilt sharded KNN index differs from checkpoint pilot; ",
        "partial output was not changed.", call. = FALSE)
}

massive_sharded_query <- function(x, first, rows, method,
        backend = "cpu", cuda_provider = "faissR") {
    view <- massive_matrix_rows(x, first, rows)
    if (backend == "metal") return(view)
    if (method %in% c("faiss_hnsw", "exact") && backend == "cpu" ||
        (backend == "cuda" && cuda_provider == "faissR")) return(
        massive_read_rows_cpp(
        view, 1L, rows, 4 * rows * x$ncol, TRUE))
    massive_reference_buffer_cpp(view)
}

massive_saved_ivf_setting <- function(saved, shard) {
    if (length(saved$state$ivf_settings) <= shard) return(NULL)
    saved$state$ivf_settings[[shard + 1L]]
}

massive_sharded_result_valid <- function(found, method, backend,
        cuda_provider, target_recall) {
    if (backend == "metal") return(
        identical(found$backend_used, "faissr_native_metal_flat_query") &&
        identical(found$method, method) && isTRUE(found$exact) &&
        isTRUE(found$index_reused) && identical(found$device_ids, 0L))
    if (backend == "cuda") {
        identical(cuda_provider, "faissR") &&
            identical(found$backend_used,
                "faiss_gpu_persistent_query") &&
            identical(found$method, method) &&
            isTRUE(found$index_reused) &&
            (method != "ivf" || isTRUE(
                found$pilot_target_recall == target_recall &&
                (keep_knn_recall_miss() ||
                    (found$pilot_min_row_recall >= target_recall &&
                    found$pilot_id_recall >= target_recall))))
    } else identical(found$backend, "cpu") &&
        identical(found$method,
            ifelse(method == "exact", "faissr_flat_query_reused",
                "faissr_hnsw_query_reused")) &&
        isTRUE(found$index_reused)
}

massive_sharded_batch <- function(x, setup, parts, state, shard,
        first, count, query_first, method, backend, saved) {
    rows <- as.integer(min(setup$resources$chunk_rows,
        x$nrow - query_first + 1))
    query <- massive_sharded_query(x, query_first, rows, method,
        backend, setup$cuda_provider %||% "faissR")
    local_k <- as.integer(min(setup$k + 1, count))
    started <- proc.time()[[3L]]
    found <- massive_knn_query(state, query, local_k,
        method, setup$workers, backend, setup$ef_search %||% 0L)
    search_seconds <- proc.time()[[3L]] - started
    valid <- massive_sharded_result_valid(found, method, backend,
        setup$cuda_provider %||% "faissR",
        setup$target_recall %||% 0.99)
    if (!valid) stop("Sharded KNN changed algorithm or backend.", call. = FALSE)
    ivf_setting <- if (method == "ivf") {
        massive_sharded_ivf_setting(found, shard, first, count,
            setup$target_recall %||% 0.99)
    } else NULL
    if (!is.null(saved) && !is.null(ivf_setting)) {
        previous <- massive_saved_ivf_setting(saved, shard)
        if (!is.null(previous) && !identical(previous, ivf_setting))
            stop("Checkpointed IVF settings changed.", call. = FALSE)
        saved$state$ivf_settings[[shard + 1L]] <- ivf_setting
    }
    started <- proc.time()[[3L]]
    massive_merge_knn_shard_cpp(parts[["indices"]],
        parts[["distances"]], found$indices, found$distances,
        query_first, first, count, x$nrow, setup$k, shard == 0L)
    timings <- c(search = search_seconds, write = proc.time()[[3L]] - started)
    if (!is.null(saved)) {
        if (is.null(saved$state$pilot_signature)) {
            saved$state$pilot_signature <-
                massive_knn_probe_signature(found)
        }
        done <- query_first + rows - 1
        batch_number <- ceiling(done / setup$resources$chunk_rows)
        if (done == x$nrow ||
            batch_number %% setup$checkpoint_every == 0) {
            saved$state$completed_rows <- done
            massive_checkpoint_write(saved$state, saved$path)
        }
    }
    list(rows = rows, saved = saved, ivf_setting = ivf_setting,
        timings = timings)
}

massive_sharded_ivf_setting <- function(found, shard, first, count,
        target_recall = 0.99) {
    values <- found[c("nlist", "nprobe", "pilot_rows",
        "tuning_attempts")]
    minimum <- found$pilot_min_row_recall
    if (length(values) != 4L || any(vapply(values, function(value)
        length(value) != 1L || !is.numeric(value) ||
            !is.finite(value) || value < 0 ||
            value != floor(value), logical(1L))) ||
        values$nlist < 1L || values$nprobe < 1L ||
        values$nprobe > values$nlist ||
        length(minimum) != 1L || !is.numeric(minimum) ||
        !is.finite(minimum) || minimum < 0 || minimum > 1 ||
        length(found$pilot_id_recall) != 1L ||
        !is.numeric(found$pilot_id_recall) ||
        !is.finite(found$pilot_id_recall) ||
        (!keep_knn_recall_miss() && (minimum < target_recall ||
            found$pilot_id_recall < target_recall)) ||
        !identical(found$pilot_target_recall, target_recall)) stop(
        "Sharded IVF query omitted effective tuning settings.",
        call. = FALSE)
    c(list(shard = shard + 1L, first_row = first,
        reference_rows = count), values,
        list(pilot_recall = found$pilot_recall,
            pilot_id_recall = found$pilot_id_recall,
            pilot_min_row_recall = minimum,
            pilot_min_strict_row_recall =
                found$pilot_min_strict_row_recall %||% minimum,
            pilot_tied_rows = found$pilot_tied_rows %||% 0L,
            pilot_recall_metric = found$pilot_recall_metric,
            target_recall = target_recall))
}

massive_faissr_ivf_search <- function(state, query, k, workers) {
    tryCatch(massive_knn_query(state, query, k, "ivf",
        workers, "cuda"), error = function(error) {
        if (!grepl("FAISS returned fewer neighbors than requested",
            conditionMessage(error), fixed = TRUE)) stop(error)
        NULL
    })
}

massive_ivf_pilot_scores <- function(found, exact, k) {
    rows <- nrow(exact$indices)
    if (ncol(exact$indices) < k ||
        !identical(dim(exact$indices), dim(exact$distances))) stop(
        "Invalid exact IVF pilot reference.", call. = FALSE)
    tie <- rep(FALSE, rows)
    if (ncol(exact$indices) > k) {
        gap <- exact$distances[, k + 1L] - exact$distances[, k]
        tie <- abs(gap) <= pmax(1e-5,
            1e-6 * abs(exact$distances[, k]))
    }
    if (is.null(found)) return(list(id = rep(0, rows),
        distance = rep(0, rows), effective = rep(0, rows), tie = tie))
    if (!identical(dim(found$indices), c(rows, k)) ||
        !identical(dim(found$distances), c(rows, k))) stop(
        "Invalid faissR IVF pilot result.", call. = FALSE)
    id <- vapply(seq_len(rows), function(i)
        mean(found$indices[i, ] %in% exact$indices[i, seq_len(k)]), 0.0)
    distance <- vapply(seq_len(rows), function(i)
        massive_recall_distance_row(exact$distances[i, seq_len(k)],
            found$distances[i, ]), 0.0)
    list(id = id, distance = distance,
        effective = ifelse(tie, distance, id), tie = tie)
}

massive_faissr_ivf_pilot <- function(x, state, setup, count) {
    target <- setup$target_recall %||% 0.99
    distance_gate <- min(0.995, target + 0.005)
    rows <- as.integer(min(256L, x$nrow))
    query <- massive_sharded_query(x, 1L, rows, "ivf", "cuda", "faissR")
    k <- as.integer(min(setup$k + 1L, count))
    exact_k <- as.integer(min(k + 1L, count))
    exact <- utils::getFromNamespace(
        "nn_faiss_flat_float32_cpp", "faissR")(
            state$matrix, query, exact_k, FALSE,
            setup$workers, "euclidean", "double")
    if (!isTRUE(exact$exact) ||
        !identical(dim(exact$indices), c(rows, exact_k))) stop(
        "faissR IVF pilot did not obtain an exact reference.")
    probe <- as.integer(state$index$nprobe)
    attempts <- 0L
    repeat {
        attempts <- attempts + 1L
        found <- massive_faissr_ivf_search(state, query, k,
            setup$workers)
        if (!is.null(found) && !identical(found$nprobe, probe)) stop(
            "faissR IVF index changed nprobe unexpectedly.",
            call. = FALSE)
        score <- massive_ivf_pilot_scores(found, exact, k)
        passed <- mean(score$distance) >= distance_gate &&
            mean(score$id) >= target && min(score$effective) >= target
        if (passed || probe == state$index$nlist) break
        probe <- as.integer(min(state$index$nlist,
            max(probe + 1L, probe * 2L)))
        faissr_gpu_index_set_nprobe_cpp(state$index$pointer, probe)
        state$index$nprobe <- probe
    }
    if (!passed && !keep_knn_recall_miss()) stop(sprintf(
        "IVF pilot missed %.2f: mean IDs %.4f, min tie-aware %.4f, ",
        target, mean(score$id), min(score$effective)),
        "tie rows ", sum(score$tie), ", nprobe ", probe,
        ".", call. = FALSE)
    state$pilot <- list(pilot_rows = rows,
        tuning_attempts = attempts, pilot_recall = mean(score$distance),
        pilot_id_recall = mean(score$id),
        pilot_min_row_recall = min(score$effective),
        pilot_min_strict_row_recall = min(score$id),
        pilot_tied_rows = sum(score$tie),
        pilot_recall_metric = "distance_at_k", pilot_target_recall = target,
        pilot_distance_gate = distance_gate)
    state$matrix <- NULL
    state
}

massive_hnsw_add_setting <- function(settings, observed) {
    if (is.null(observed)) return(settings)
    c(settings, list(observed))
}

massive_hnsw_pilot_rows <- function(n, audit_rows, offsets = 0.25) {
    count <- as.integer(min(128L, floor(n / 2)))
    if (count < 1L) stop("HNSW calibration needs at least two rows.")
    phases <- lapply(offsets, function(offset)
        as.integer(floor((seq_len(count) - offset) * n / count) + 1))
    pilot <- sort(unique(unlist(phases, use.names = FALSE)))
    if (audit_rows > 0L) {
        audited <- as.integer(floor((seq_len(audit_rows) - 0.5) *
            n / audit_rows) + 1)
        pilot <- setdiff(pilot, audited)
    }
    if (!length(pilot)) stop("No HNSW calibration rows remain.")
    pilot
}

massive_hnsw_calibrate_shard <- function(x, state, setup,
        first, count) {
    if (state$index$method != "faissr_hnsw_persistent") stop(
        "Expected CPU HNSW index was not built.", call. = FALSE)
    offsets <- state$index$file_pilot_offsets %||% 0.25
    rows <- massive_hnsw_pilot_rows(x$nrow, setup$audit_rows %||% 0L, offsets)
    query <- do.call(rbind, lapply(rows, function(row) {
        massive_read_rows_cpp(x, row, 1L, 4 * x$ncol, TRUE)
    }))
    self_ids <- ifelse(rows >= first & rows < first + count,
        rows - first + 1L, 0L)
    requested <- setup$ef_search %||% 0L
    max_ef <- if (requested > 0L) requested else
        as.integer(min(count, max(4096L, setup$k)))
    initial <- if (length(offsets) > 1L) state$index$efSearch else setup$k
    if (requested > 0L) initial <- requested
    pilot <- faissr_hnsw_index_calibrate_cpp(
        state$index$pointer, query,
        as.integer(self_ids), setup$k, setup$target_recall %||% 0.99,
        initial, max_ef,
        setup$build_workers %||% setup$workers)
    if (!identical(pilot$pilot_reference, "full_cpu_double_l2") ||
        (!keep_knn_recall_miss() && (!isTRUE(pilot$target_met) ||
            pilot$pilot_recall < pilot$pilot_guard_recall)) ||
        !is.finite(pilot$pilot_recall) ||
        pilot$pilot_rows != length(rows) ||
        pilot$max_ef_search != max_ef ||
        pilot$target_recall != (setup$target_recall %||% 0.99)) stop(
            "faissR HNSW pilot changed its recall reference or target.",
            call. = FALSE)
    if (requested > 0L && pilot$ef_search != requested) stop(
        "Explicit efSearch missed the HNSW pilot recall guard.",
        call. = FALSE)
    state$index$efSearch <- as.integer(pilot$ef_search)
    state$index$tuning_rule <- if (requested > 0L)
        "explicit" else "full_reference_pilot"
    state$index$pilot <- c(pilot, list(sample_rows = rows))
    state
}

massive_sharded_hnsw_setting <- function(state, setup, shard,
        first, count, backend) {
    if (backend != "cpu") return(NULL)
    list(shard = shard + 1L, first_row = first,
        reference_rows = count, m = state$index$M,
        ef_construction = state$index$efConstruction,
        ef_search = as.integer(max(if ((setup$ef_search %||% 0L) > 0L)
            setup$ef_search else state$index$efSearch,
            min(setup$k + 1L, count))),
        tuning_rule = state$index$tuning_rule,
        tuning_benchmark_source =
            state$index$tuning_benchmark_source,
        target_recall = state$index$target_recall,
        build_threads = state$build_threads,
        pilot = state$index$pilot)
}

massive_index_shard_state <- function(x, reference, setup, shard,
        first, count, method, backend, saved) {
    if (backend == "cpu" && !is.null(saved$state$active_index)) {
        return(list(state = massive_hnsw_snapshot_load(x, setup,
            saved, shard, count),
            setting = saved$state$active_index$setting,
            saved = saved))
    }
    provider <- setup$cuda_provider %||% "faissR"
    tuning_k <- as.integer(min(setup$k + (backend != "cpu"), count))
    if (backend == "metal") {
        index <- faissr_metal_file_flat_build_cpp(reference,
            setup$resources$chunk_rows, tuning_k,
            setup$resources$memory_limit_bytes)
        return(list(state = list(index = index,
            build_seconds = index$build_seconds), saved = saved))
    }
    state <- massive_knn_reference(reference, tuning_k,
        method, setup$build_workers %||% setup$workers, backend,
        hnsw_build = setup$hnsw_build, cuda_provider = provider,
        target_recall = setup$target_recall %||% 0.99,
        policy_k = setup$k)
    if (backend == "cuda" && method == "ivf" && provider == "faissR")
        state <- massive_faissr_ivf_pilot(x, state, setup, count)
    if (backend == "cpu") state <- massive_hnsw_calibrate_shard(
        x, state, setup, first, count)
    setting <- massive_sharded_hnsw_setting(state, setup,
        shard, first, count, backend)
    if (backend == "cpu") saved <- massive_hnsw_snapshot_save(
        x, state, setup, saved, shard, count, setting)
    list(state = state, setting = setting, saved = saved)
}

massive_index_shard_finish <- function(saved, shard, setting) {
    if (is.null(saved)) return(saved)
    snapshot <- saved$state$active_index$file %||% NULL
    saved$state$hnsw_settings <- massive_hnsw_add_setting(
        saved$state$hnsw_settings %||% list(), setting)
    saved$state$shard <- shard + 1L
    saved$state$completed_rows <- 0
    saved$state$pilot_signature <- NULL
    saved$state$active_index <- NULL
    massive_checkpoint_write(saved$state, saved$path)
    if (!is.null(snapshot) && !file.remove(snapshot)) stop(
        "Completed HNSW snapshot could not be removed.", call. = FALSE)
    saved
}

massive_index_shard <- function(x, setup, parts, shard,
        source_identity, backend, saved) {
    base <- floor(x$nrow / setup$resources$n_shards)
    first <- 1 + shard * base + min(shard, x$nrow %% setup$resources$n_shards)
    count <- base + as.integer(shard < x$nrow %% setup$resources$n_shards)
    reference <- massive_matrix_rows(x, first, count)
    method <- if (setup$method == "ivf_sharded") "ivf" else if
        (backend == "cpu") "faiss_hnsw" else "exact"
    on.exit({
        prepared <- state <- NULL
        invisible(gc(FALSE))
    }, add = TRUE)
    prepared <- massive_index_shard_state(x, reference, setup,
        shard, first, count, method, backend, saved)
    state <- prepared$state
    hnsw_settings <- prepared$setting
    saved <- prepared$saved
    ivf_setting <- massive_saved_ivf_setting(saved, shard)
    massive_sharded_probe(x, state, setup, saved, method, backend, count)
    if (shard == 0L && !is.null(saved)) massive_sharded_restore_first(
        parts, saved$state$completed_rows, setup$k)
    query_first <- (saved$state$completed_rows %||% 0) + 1
    timings <- c(search = 0, write = 0)
    while (query_first <= x$nrow) {
        if (!identical(source_identity,
            massive_checkpoint_source_identity(x))) stop(
            "Full-graph source changed during sharded search.",
            call. = FALSE)
        batch <- massive_sharded_batch(x, setup, parts, state,
            shard, first, count, query_first, method, backend, saved)
        saved <- batch$saved
        timings <- timings + batch$timings
        if (is.null(ivf_setting)) ivf_setting <- batch$ivf_setting
        query_first <- query_first + batch$rows
    }
    if (method == "ivf" && is.null(ivf_setting)) stop("Missing IVF settings.")
    saved <- massive_index_shard_finish(saved, shard, hnsw_settings)
    message("KNN shard ", shard + 1L, "/", setup$resources$n_shards)
    list(saved = saved, metal_owned_bytes = if (backend == "metal")
            state$index$owned_buffer_bytes else 0,
        hnsw_settings = hnsw_settings, ivf_setting = ivf_setting,
        timings = c(build = state$build_seconds,
            load = state$load_seconds %||% 0, timings))
}

massive_sharded_flat_metadata <- function(graph, x, backend) {
    resources <- graph$resources
    graph$index_reused <- TRUE
    graph$device_ids <- if (backend == "metal") 0L else resources$gpu_device
    bytes <- if (backend == "metal") resources$metal_buffer_bytes_estimate else
        resources$peak_vram_bytes
    resources$peak_device_bytes <- resources$peak_device_bytes_by_id <- bytes
    resources$device_memory_model <- if (backend == "metal")
        "unified_shared_estimate" else "faiss_gpu_flat_shard_estimate"
    resources$minimum_reference_read_bytes <- as.double(x$nrow) * x$ncol * 4
    graph$resources <- resources
    graph
}

massive_sharded_result <- function(x, paths, setup, backend,
        identity, build_seconds, started, audit_rows, checkpoint,
        resume, hnsw_settings, ivf_settings, load_seconds = 0,
        timings = NULL) {
    graph <- massive_knn_graph(sub("\\.indices\\.u32$", "",
        paths[["indices"]]), x$nrow, setup$k)
    graph$backend <- backend
    graph$method <- if (setup$method == "ivf_sharded") {
        "faiss_gpu_ivf_sharded"
    } else if (backend == "metal") {
        "faissr_native_metal_flat_sharded"
    } else if (backend == "cuda") {
        "faiss_gpu_flat_sharded"
    } else "faissr_cpu_hnsw_sharded"
    graph$exact <- backend != "cpu" && setup$method == "exact"
    graph$spanning_links <- FALSE
    graph$ef_search_requested <- setup$ef_search
    graph$hnsw_build_requested <- setup$hnsw_build
    graph$hnsw_settings <- hnsw_settings
    graph$ivf_settings <- ivf_settings
    graph$target_recall <- setup$target_recall
    graph$recall_audited <- FALSE
    graph$query_storage <- if (backend == "metal")
        "file_backed_float32" else "R_float32"
    graph$source_identity <- identity
    graph$implementation_identity <-
        massive_checkpoint_implementation_identity()
    graph$faissr_identity <- massive_faissr_identity()
    graph$knn_provider <- "faissR"
    graph$residency <- massive_knn_residency(x, x)
    graph$resources <- setup$resources
    if (backend == "cuda" && graph$exact)
        graph$resources$effective_cpu_workers <- setup$workers
    if (backend == "metal" && length(timings))
        graph$resources$observed_metal_owned_buffer_peak_bytes <-
            timings[["metal_peak"]]
    if (graph$exact) graph <- massive_sharded_flat_metadata(graph, x, backend)
    graph$build_seconds <- build_seconds
    graph$index_load_seconds <- load_seconds
    graph$total_seconds <- unname(proc.time()[[3L]] - started)
    graph$search_seconds <- graph$total_seconds -
        build_seconds - load_seconds
    graph$knn_search_seconds <- timings[["search"]]
    graph$graph_write_seconds <- timings[["write"]]
    graph$checkpoint <- checkpoint
    graph$checkpoint_every <- setup$checkpoint_every
    graph$resumed <- resume
    graph$timing_scope <- "current_invocation"
    massive_full_knn_audit(graph, x, audit_rows, setup)
}

massive_full_shard_resources <- function(x, k, chunk_rows,
        reference_chunk_rows, memory_limit, backend, method,
        target_recall, hnsw_build) {
    if (backend == "metal") return(massive_metal_sharded_resources(
        x, k, chunk_rows, reference_chunk_rows, memory_limit))
    if (backend == "cuda") {
        massive_cuda_sharded_resources(x, k, chunk_rows,
            reference_chunk_rows, memory_limit, method = method)
    } else massive_hnsw_sharded_resources(x, k, chunk_rows,
        reference_chunk_rows, memory_limit, target_recall, hnsw_build)
}

massive_sharded_graph <- function(x, k, output, n.cores,
        chunk_rows, reference_chunk_rows, memory_limit,
        audit_rows, backend, method, checkpoint, resume,
        checkpoint_every, ef_search, hnsw_build,
        target_recall = 0.99) {
    resources <- massive_full_shard_resources(x, k, chunk_rows,
        reference_chunk_rows, memory_limit, backend, method,
        target_recall, hnsw_build)
    if (ef_search > x$nrow / resources$n_shards)
        stop("`ef_search` exceeds the smallest reference shard.")
    paths <- massive_knn_paths(output, resources$output_bytes, resume)
    parts <- stats::setNames(paste0(unname(paths), ".part"), names(paths))
    setup <- list(k = k, workers = normalize_nn_threads(n.cores),
        resources = resources, method = method, ef_search = ef_search,
        memory_policy = if (identical(memory_limit, "available")) memory_limit,
        hnsw_build = hnsw_build, checkpoint_every = checkpoint_every,
        target_recall = target_recall, audit_rows = audit_rows,
        cuda_provider = if (backend == "cuda") "faissR" else NULL)
    saved <- if (checkpoint) massive_sharded_checkpoint(
        x, setup, paths, backend, resume) else NULL
    identity <- massive_checkpoint_source_identity(x)
    completed <- FALSE
    on.exit(if (!completed && is.null(saved)) unlink(parts))
    started <- proc.time()[[3L]]
    metal_peak <- 0
    timings <- c(build = 0, load = 0, search = 0, write = 0)
    hnsw <- saved$state$hnsw_settings %||% list()
    ivf <- saved$state$ivf_settings %||% list()
    start_shard <- saved$state$shard %||% 0L
    if (start_shard < resources$n_shards)
        for (shard in seq.int(start_shard, resources$n_shards - 1L)) {
            step <- massive_index_shard(x, setup, parts, shard,
                identity, backend, saved)
            timings <- timings + step$timings
            metal_peak <- max(metal_peak, step$metal_owned_bytes)
            hnsw <- massive_hnsw_add_setting(hnsw, step$hnsw_settings)
            if (length(step$ivf_setting)) ivf[[shard + 1L]] <- step$ivf_setting
            saved <- step$saved
        }
    if (!identical(identity, massive_checkpoint_source_identity(x)))
        stop("Full-graph source changed during sharded search.")
    write_started <- proc.time()[[3L]]
    massive_knn_finish(NULL, NULL, parts, paths, x$nrow, k)
    timings[["write"]] <- timings[["write"]] + proc.time()[[3L]] - write_started
    completed <- TRUE
    if (!is.null(saved)) unlink(saved$path)
    massive_sharded_result(x, paths, setup, backend, identity,
        timings[["build"]], started, audit_rows, checkpoint, resume,
        hnsw, ivf, timings[["load"]], c(timings, metal_peak = metal_peak))
}

massive_full_knn_audit_reference_rows <- function(x, setup) {
    # Leave headroom below the native 256,000,000-byte reference guard.
    # This affects exact audit reads only, never HNSW shard construction.
    audit_buffer_bytes <- 192000000
    rows <- floor(audit_buffer_bytes / (4 * as.double(x$ncol)))
    if (!is.finite(rows) || rows < 1) stop(
        "Exact KNN audit requires at least one float32 reference row ",
        "within its read buffer.", call. = FALSE)
    as.integer(min(setup$resources$reference_chunk_rows, rows))
}

massive_full_knn_audit_rows <- function(n, count) {
    positions <- seq_len(count) - 0.5
    if (n <= .Machine$integer.max)
        return(as.integer(floor(positions * n / count) + 1))
    floor(positions / count * n) + 1
}

massive_full_knn_audit <- function(graph, x, audit_rows, setup, rows = NULL) {
    if (audit_rows == 0L) return(graph)
    if (is.null(rows)) rows <- massive_full_knn_audit_rows(x$nrow, audit_rows)
    if (!is.numeric(rows) || length(rows) != audit_rows ||
        any(!is.finite(rows) | rows != floor(rows)) ||
        any(rows < 1L | rows > x$nrow) || anyDuplicated(rows)) stop(
        "Full-graph audit rows are invalid.", call. = FALSE)
    identity <- if (!is.null(x$path))
        massive_checkpoint_source_identity(x) else NULL
    recall <- distance_recall <- numeric(audit_rows)
    started <- proc.time()[[3L]]
    groups <- split(seq_along(rows), ceiling(seq_along(rows) /
        setup$resources$chunk_rows))
    audit_reference_rows <- massive_full_knn_audit_reference_rows(x, setup)
    message("Full KNN audit: ", audit_rows, " rows; ",
        length(groups), " reference passes")
    for (group in groups) {
        exact <- massive_exact_audit_batch(x, x, rows[group],
            graph$k, audit_reference_rows, setup$workers, TRUE,
            setup$resources$memory_limit_bytes)
        if (!identical(exact$backend_used,
            "faiss_cpu_stream_exact") ||
            !isTRUE(exact$exact)) stop(
            "Exact recall reference changed algorithm.", call. = FALSE)
        for (i in seq_along(group)) {
            observed <- massive_read_graph_edges(graph,
                rows[group[[i]]], 1L)
            recall[group[[i]]] <- sum(
                observed$to %in% exact$indices[i, ]) / graph$k
            distance_recall[group[[i]]] <-
                massive_recall_distance_row(exact$distances[i, ],
                    observed$distance)
        }
    }
    if (!is.null(identity) &&
        !identical(identity, massive_checkpoint_source_identity(x)))
        stop("Full-graph source changed during recall audit.", call. = FALSE)
    graph$recall_audited <- TRUE
    graph$audit_rows <- audit_rows
    graph$audit_sample_rows <- rows
    graph$audit_row_recall <- recall
    graph$distance_equivalent_recall <- mean(distance_recall)
    graph$distance_equivalent_row_recall <- distance_recall
    graph$audit_reference_passes <- length(groups)
    graph$audit_reference_chunk_rows <- audit_reference_rows
    stats <- massive_recall_summary(recall, graph$target_recall %||% 0.99)
    graph[names(stats)] <- stats
    graph$audit_seconds <- unname(proc.time()[[3L]] - started)
    graph
}

massive_full_exact_resources <- function(x, k, chunk_rows,
        reference_chunk_rows, memory_limit, backend) {
    if (backend == "cuda") return(massive_cuda_sharded_resources(
        x, k, chunk_rows, reference_chunk_rows, memory_limit,
        method = "exact"))
    massive_full_knn_resources(x, k, chunk_rows,
        reference_chunk_rows, memory_limit)
}

massive_full_exact_graph <- function(x, setup, measurement,
        stats, checkpoint, resume, checkpoint_every) {
    graph <- massive_knn_graph(setup$output, x$nrow, setup$k)
    graph$backend <- setup$backend
    graph$method <- setup$backend_used
    graph$knn_provider <- "faissR"
    graph$residency <- massive_knn_residency(x, x)
    graph$device_ids <- setup$devices %||% integer()
    graph$query_storage <- "file_backed_float32"
    graph$build_seconds <- stats$build
    graph$exact <- TRUE
    graph$target_recall <- setup$target_recall
    graph$source_identity <- massive_checkpoint_source_identity(x)
    graph$implementation_identity <-
        massive_checkpoint_implementation_identity()
    graph$faissr_identity <- massive_faissr_identity()
    graph$resources <- setup$resources
    graph$resources$peak_device_bytes <- stats$peak_device
    graph$resources$device_memory_model <- stats$device_model
    if (setup$backend == "cuda") {
        graph$resources$peak_device_bytes_by_id <-
            stats$per_device_peak
    }
    graph$search_seconds <- if (setup$backend == "cuda")
        stats$search else measurement$seconds
    graph$knn_search_seconds <- if (setup$backend == "cuda")
        stats$search else measurement$search_seconds
    graph$graph_write_seconds <- measurement$graph_write_seconds
    graph$total_seconds <- measurement$seconds
    graph$checkpoint <- checkpoint
    graph$resumed <- resume
    graph$checkpoint_every <- checkpoint_every
    graph
}

massive_full_exact_batch <- function(x, first, rows, setup, stats) {
    row_ids <- as.double(seq.int(first, length.out = rows))
    resources <- setup$resources
    devices <- setup$devices
    found <- if (setup$backend == "cuda") {
        faissr_matrix_knn_batch_devices_cpp(x, x, row_ids,
            setup$k, resources$reference_chunk_rows,
            resources$memory_limit_bytes, TRUE, devices)
    } else faissr_matrix_knn_batch_cpp(x, x, row_ids, setup$k,
        setup$backend, "stream_exact", resources$reference_chunk_rows,
        resources$memory_limit_bytes, setup$workers, TRUE)
    if (setup$backend == "cuda") {
        if (!identical(found$device_ids, setup$device)) stop(
            "faissR file-backed CUDA changed device.", call. = FALSE)
        stats$build <- stats$build + found$index_build_seconds
        stats$search <- stats$search + found$search_seconds
        stats$peak_device <- max(stats$peak_device,
            found$peak_device_bytes)
        if (length(found$peak_device_bytes_by_id) !=
            length(setup$device)) stop(
            "faissR file-backed CUDA omitted per-device memory.",
            call. = FALSE)
        stats$per_device_peak <- pmax(stats$per_device_peak,
            found$peak_device_bytes_by_id)
        stats$device_model <- found$device_memory_model
    }
    found
}

massive_full_knn_exact <- function(x, k, output, n.cores,
        chunk_rows, reference_chunk_rows, memory_limit,
        checkpoint, resume, audit_rows, checkpoint_every,
        target_recall, backend = "cpu", devices = NULL) {
    workers <- normalize_nn_threads(n.cores)
    if (backend == "cuda" && workers != 1L) stop(
        "GPU full KNN requires `n.cores = 1`.", call. = FALSE)
    resources <- massive_full_exact_resources(x, k, chunk_rows,
        reference_chunk_rows, memory_limit, backend)
    paths <- massive_knn_paths(output, resources$output_bytes, resume)
    setup <- list(output = sub("\\.indices\\.u32$", "", paths[["indices"]]),
        paths = paths, k = k, workers = workers, resources = resources,
        checkpoint_every = checkpoint_every, method = "exact",
        backend = backend,
        backend_used = if (backend == "cuda") {
            "faiss_gpu_flat_file_shards"
        } else "faiss_cpu_stream_exact", exact = TRUE,
        target_recall = target_recall, devices = devices)
    stats <- new.env(parent = emptyenv())
    stats$build <- stats$search <- stats$peak_device <- 0
    stats$device_model <- "none"
    setup$device <- devices
    stats$per_device_peak <- rep(0, length(setup$device))
    setup$search_batch <- function(first, rows)
        massive_full_exact_batch(x, first, rows, setup, stats)
    saved <- if (checkpoint) massive_full_knn_checkpoint(
        x, setup, resume) else NULL
    measurement <- massive_full_knn_stream(x, setup, saved)
    graph <- massive_full_exact_graph(x, setup, measurement,
        stats, checkpoint, resume, checkpoint_every)
    massive_full_knn_audit(graph, x, audit_rows, setup)
}

massive_full_metal_ivf_result <- function(x, output, setup,
        found, measurement, identity) {
    graph <- massive_knn_graph(output, x$nrow, setup$k)
    graph$backend <- "metal"
    graph$method <- found$backend_used
    graph$knn_provider <- "faissR"
    graph$residency <- "file-backed"
    graph$index_residency <- found$index_residency
    graph$index_reused <- TRUE
    graph$query_storage <- "file_backed_float32"
    graph$device_ids <- 0L
    graph$exact <- FALSE
    graph$target_recall <- setup$target_recall
    graph$pilot_recall <- found$pilot_recall
    graph$pilot_guard_recall <- found$pilot_guard_recall
    graph$pilot_rows <- found$pilot_rows
    graph$pilot_min_recall <- found$pilot_min_recall
    graph$nlist <- found$nlist
    graph$nprobe <- found$nprobe
    graph$source_identity <- identity
    graph$implementation_identity <-
        massive_checkpoint_implementation_identity()
    graph$faissr_identity <- massive_faissr_identity()
    graph$resources <- setup$resources
    graph$resources$peak_ram_bytes_estimate <-
        found$peak_ram_bytes_estimate
    graph$resources$peak_device_bytes <-
        found$peak_device_bytes_estimate
    graph$resources$observed_metal_owned_buffer_peak_bytes <-
        found$metal_live_buffer_bytes_after_search
    graph$resources$device_memory_model <-
        "unified_shared_estimate"
    graph$build_seconds <- found$index_build_seconds
    graph$build_seconds_scope <- found$index_build_seconds_scope
    graph$search_seconds <- found$search_seconds
    graph$search_seconds_scope <- found$search_seconds_scope
    graph$source_read_seconds <- found$source_read_seconds
    graph$graph_write_seconds <- measurement$seconds
    graph$total_seconds <- measurement$seconds + found$total_seconds
    graph
}

massive_full_knn_metal_ivf <- function(x, k, output,
        chunk_rows, memory_limit, audit_rows, target_recall) {
    if (x$format == "memory") stop(
        "File-backed Metal IVF requires a float32 file source.")
    limit <- massive_memory_bytes(memory_limit)
    chunk_rows <- integer_scalar(chunk_rows %||% 4096L)
    if (is.na(chunk_rows) || chunk_rows < 1L)
        stop("`chunk_rows` must be a positive integer.")
    resources <- list(memory_limit_bytes = limit,
        chunk_rows = as.integer(min(chunk_rows, x$nrow)),
        reference_chunk_rows = as.integer(min(x$nrow,
            floor(192000000 / (4 * x$ncol)))),
        output_bytes = 8 * as.double(x$nrow) * k)
    paths <- massive_knn_paths(output, resources$output_bytes)
    identity <- massive_checkpoint_source_identity(x)
    found <- faissr_metal_file_ivf_cpp(x, k, target_recall, limit)
    if (!identical(identity, massive_checkpoint_source_identity(x)))
        stop("File-backed Metal IVF source changed during search.")
    setup <- list(k = k, backend = "metal", workers = 1L,
        target_recall = target_recall,
        backend_used = found$backend_used, exact = FALSE,
        resources = resources, paths = paths, checkpoint_every = 1L)
    setup$search_batch <- function(first, rows) list(
        indices = found$indices[seq.int(first, length.out = rows), ,
            drop = FALSE],
        distances = found$distances[seq.int(first,
            length.out = rows), , drop = FALSE],
        backend_used = found$backend_used, exact = FALSE)
    measurement <- massive_full_knn_stream(x, setup, NULL)
    graph <- massive_full_metal_ivf_result(x, output, setup,
        found, measurement, identity)
    massive_full_knn_audit(graph, x, audit_rows, setup)
}

massive_hnsw_build_controls <- function(value, backend, method) {
    if (is.null(value)) return(NULL)
    if (backend != "cpu" || method != "hnsw_sharded") stop(
        "`hnsw_build` requires CPU HNSW sharded search.")
    if (!is.list(value) || length(value) != 2L ||
        !setequal(names(value), c("m", "ef_construction"))) stop(
        "`hnsw_build` needs named `m` and `ef_construction`.")
    m <- integer_scalar(value$m)
    efc <- integer_scalar(value$ef_construction)
    if (is.na(m) || m < 2L || is.na(efc) || efc < m) stop(
        "Invalid `hnsw_build` settings.")
    list(m = m, ef_construction = efc)
}

massive_full_knn_controls <- function(x, k, backend, method,
        audit_rows, checkpoint_every, checkpoint, resume,
        query_order, ef_search, hnsw_build = NULL) {
    massive_checkpoint_validate_controls(checkpoint, resume)
    method <- match.arg(method, c("exact", "metal_ivf",
        "hnsw_sharded", "ivf_sharded", "coarse_postings"))
    query_order <- match.arg(query_order, c("original", "posting"))
    backend <- match.arg(backend, c("cpu", "cuda", "metal"))
    k <- integer_scalar(k)
    audit_rows <- integer_scalar(audit_rows)
    ef_search <- integer_scalar(ef_search)
    checkpoint_every <- integer_scalar(checkpoint_every)
    if (is.na(checkpoint_every) || checkpoint_every < 1L) stop(
        "`checkpoint_every` must be a positive integer.")
    if (!inherits(x, "fastEmbedR_massive_matrix") || x$nrow < 2 ||
        x$nrow > .Machine$integer.max) stop(
        "Full KNN requires 2 to 2^31 - 1 matrix rows.")
    if (checkpoint) {
        origin <- x
        while (identical(origin$format, "view")) {
            origin <- origin$source
        }
        if (is.null(origin$path)) stop("Checkpoint needs a file source.")
    }
    if (is.na(k) || k < 1L || k >= x$nrow || k > 65536L)
        stop("`k` must be a valid non-self neighbor count.")
    if (is.na(audit_rows) || audit_rows < 0L ||
        audit_rows > min(x$nrow, 10000L)) stop(
        "`audit_rows` must be between zero and 10,000 rows.")
    if (is.na(ef_search) || ef_search < 0L ||
        (ef_search > 0L && ef_search < k + 1L)) stop(
        "`ef_search` must be zero or at least `k + 1`.")
    if (ef_search > 0L && method != "hnsw_sharded") stop(
        "`ef_search` requires CPU HNSW sharded search.")
    hnsw_build <- massive_hnsw_build_controls(hnsw_build, backend, method)
    if (backend == "cuda" && method == "hnsw_sharded")
        stop("CUDA HNSW unavailable; no CPU fallback.", call. = FALSE)
    if (backend == "cpu" && method == "ivf_sharded")
        stop("IVF-Flat needs CUDA; no CPU fallback.", call. = FALSE)
    if (method == "metal_ivf" && backend != "metal") stop(
        "File-backed Metal IVF requires Metal; ",
        "no algorithm fallback was used.", call. = FALSE)
    if (backend == "metal" && !method %in% c("exact", "metal_ivf")) stop(
        "File-backed Metal KNN supports exact or IVF; ",
        "no algorithm fallback was used.", call. = FALSE)
    list(k = k, backend = backend, method = method,
        audit_rows = audit_rows, ef_search = ef_search,
        hnsw_build = hnsw_build, checkpoint_every = checkpoint_every,
        query_order = query_order)
}

massive_full_knn_target_recall <- function(value, backend, method) {
    value <- fastembedr_target_recall(value)
    supported <- (backend == "cpu" &&
        method %in% c("exact", "hnsw_sharded")) ||
        (backend == "metal" && method %in% c("exact", "metal_ivf")) ||
        (backend == "cuda" && method %in% c("exact", "ivf_sharded"))
    if (value != 0.99 && !supported)
        stop("This full KNN route does not yet tune recall tiers ",
            "below 0.99.", call. = FALSE)
    value
}

massive_full_knn_dispatch <- function(x, k, output, backend, n.cores,
        chunk_rows, reference_chunk_rows, memory_limit, checkpoint,
        resume, method, audit_rows, checkpoint_every, postings, centers,
        nprobe, query_order, ef_search, hnsw_build, devices,
        target_recall) {
    if (!is.null(devices) &&
        !method %in% c("exact", "ivf_sharded")) stop(
        "Full KNN devices require exact or IVF search; no fallback.",
        call. = FALSE)
    if (method == "coarse_postings") {
        if (backend != "cpu") stop("Posting KNN is CPU-only; no CUDA fallback.")
        return(massive_full_knn_postings(x, k, output, n.cores,
            chunk_rows, reference_chunk_rows, memory_limit, checkpoint,
            resume, audit_rows, checkpoint_every, postings, centers,
            nprobe, query_order))
    }
    if (query_order != "original") stop("Order requires posting search.")
    if (!is.null(postings) || !is.null(centers) || !is.null(nprobe))
        stop("Posting controls require `coarse_postings`.", call. = FALSE)
    if (!is.null(devices)) return(massive_full_knn_device_request(
        x, k, output, backend, n.cores, chunk_rows,
        reference_chunk_rows, memory_limit, checkpoint, resume,
        audit_rows, checkpoint_every, devices, method, target_recall))
    if (method == "metal_ivf") {
        if (checkpoint || resume || !is.null(reference_chunk_rows) ||
            n.cores != 1L) stop(paste0(
                "Metal IVF requires one GPU, one CPU worker, ",
                "and no checkpoint or reference sharding."))
        return(massive_full_knn_metal_ivf(x, k, output, chunk_rows,
            memory_limit, audit_rows, target_recall))
    }
    if (method %in% c("hnsw_sharded", "ivf_sharded") ||
        (backend %in% c("cuda", "metal") && method == "exact")) {
        return(massive_sharded_graph(x, k, output, n.cores,
            chunk_rows, reference_chunk_rows, memory_limit, audit_rows,
            backend, method, checkpoint, resume, checkpoint_every,
            ef_search, hnsw_build, target_recall))
    }
    massive_full_knn_exact(x, k, output, n.cores, chunk_rows,
        reference_chunk_rows, memory_limit, checkpoint, resume,
        audit_rows, checkpoint_every, target_recall, backend)
}

#' Build an experimental file-backed full KNN graph
#'
#' Exact CPU search scans all reference blocks for each query block.
#' `method = "hnsw_sharded"` builds one persistent faissR CPU HNSW index
#' per reference shard, searches all query blocks against it, and merges
#' candidates into the file-backed output. It is approximate; its target
#' recall is not measured unless `audit_rows` is positive. Multiple shard
#' passes can be I/O-heavy.
#' Checkpointed HNSW builds each shard with `n.cores` threads and saves
#' its native faissR index until that shard is complete. Resume checks
#' the index file hash and a fixed search probe before reusing it.
#' The result records build threads in `hnsw_settings` and the time to
#' reload an index in `index_load_seconds`.
#' CUDA `method = "exact"` on one device builds one persistent faissR GPU
#' Flat index per reference shard and reuses it across all query blocks.
#' Multiple CUDA devices build sharded Flat indexes for each query block.
#' CUDA `method = "ivf_sharded"` uses a persistent faissR GPU IVF-Flat index
#' within each shard on one device. It remains approximate across
#' shards; request `audit_rows` to measure sampled full-graph ID recall.
#' Each shard pilot compares up to 256 fixed query rows with a faissR
#' CPU Flat reference and gates distance and minimum row ID recall.
#' It does not guarantee untouched rows. CUDA search never falls back.
#' Metal exact search reads each reference shard once into Metal shared
#' memory and searches it against successive float32 query blocks.
#' It merges global IDs into the same file-backed graph.
#' Metal `method = "metal_ivf"` reads a float32 file once and builds a
#' transient native IVF index when conservative RAM and Metal budgets fit.
#' It fails rather than switching algorithms if the budget or pilot misses.
#'
#' @param x A `massive_matrix()` descriptor.
#' @param k Number of non-self neighbors, at most 65,536.
#' @param output New prefix for graph files.
#' @param backend `"cpu"`, `"cuda"`, or `"metal"`. Metal supports exact
#'   shards or capacity-checked IVF and never falls back to CPU.
#' @param n.cores CPU workers for each query block.
#' @param chunk_rows Maximum query rows per block; reduced if needed to
#'   respect `memory_limit`. Posting search defaults to at most 65,536
#'   rows per block to reduce repeated posting scans.
#' @param reference_chunk_rows Maximum reference rows per block.
#'   For sharded CPU HNSW or CUDA exact/IVF search, the requested maximum
#'   resident index-shard size.
#' @param memory_limit Working memory for KNN. Sharded CUDA search uses
#'   the smaller of available VRAM and the device budget. One value limits
#'   both RAM and VRAM.
#'   Workers share the RAM budget. The VRAM limit applies per GPU.
#'   Use `list(ram = "16GB", vram = "8GB")` for separate limits.
#' @param method `"exact"`, `"metal_ivf"`, `"hnsw_sharded"`, `"ivf_sharded"`, or
#'   `"coarse_postings"`. The posting route requires the original
#'   file-backed source, `postings`, and matching `centers`.
#' @param postings Physical posting descriptor for `"coarse_postings"`.
#' @param centers Centers used to construct `postings`.
#' @param nprobe Posting lists examined per row; defaults to at most eight.
#' @param query_order For posting search, `"original"` retains source-row
#'   order; `"posting"` scans grouped posting rows and externally restores
#'   original graph order with bounded memory and additional disk space.
#' @param checkpoint Save completed query blocks, including sharded search.
#'   Multi-GPU IVF checkpoints completed GPU query shards only.
#' @param resume Continue a matching checkpoint and partial graph.
#'   An interrupted multi-GPU IVF shard restarts from its first query row.
#' @param checkpoint_every Commit every this many query blocks. A shard
#'   boundary is always committed. Defaults to 100.
#' @param audit_rows Query rows to compare with streamed exact search
#'   (maximum 10,000). Posting search also samples small posting lists
#'   and distant-from-center rows; other methods use evenly spaced rows.
#'   Multi-GPU IVF excludes each device's first tuning query batch and
#'   samples only untouched rows.
#'   Defaults to zero. Reported recall covers only sampled rows, not
#'   the full graph. Strict ID `sample_target_met` requires every sampled
#'   row to meet the selected tier. `distance_equivalent_recall` also accepts
#'   exact kth-distance ties; the CUDA IVF pilot additionally gates strict IDs.
#' @param ef_search CPU HNSW search effort per shard. Zero starts from the
#'   shape-based setting and increases effort until a separate, full-reference
#'   pilot meets the selected recall guard. A positive value is checked by
#'   that pilot and must be at least `k + 1`; it
#'   cannot exceed the smallest reference shard. Other methods reject it.
#' @param hnsw_build Optional named list with `m` and `ef_construction` for
#'   an explicitly calibrated CPU HNSW build. `NULL` uses faissR's
#'   shape-based build policy. Other methods and backends reject this setting.
#' @param devices Optional CUDA device indices. Two or more devices require
#'   exact or IVF sharded search and a file-backed source. CPU and Metal
#'   requests fail explicitly; the graph is never moved to another route.
#' @param target_recall Requested recall tier (`0.9`, `0.95`, or `0.99`).
#'   Exact CPU, CUDA, and Metal search are unchanged by the tier and remain
#'   exact by construction. CPU HNSW and CUDA IVF use the tier in sampled
#'   pilots. Other file-backed routes currently require `0.99`.
#' @return A validated `fastEmbedR_massive_graph` descriptor.
#' @export
#' @keywords internal
massive_full_knn_graph <- function(x, k, output, backend = "cpu",
        n.cores = 1L, chunk_rows = NULL, reference_chunk_rows = NULL,
        memory_limit = fastembedr_memory_option(),
        checkpoint = FALSE, resume = FALSE,
        method = c("exact", "metal_ivf", "hnsw_sharded",
            "ivf_sharded", "coarse_postings"),
        audit_rows = 0L, checkpoint_every = 100L,
        postings = NULL, centers = NULL, nprobe = NULL,
        query_order = c("original", "posting"), ef_search = 0L,
        hnsw_build = NULL, devices = NULL, target_recall = NULL) {
    controls <- massive_full_knn_controls(x, k, backend, method,
        audit_rows, checkpoint_every, checkpoint, resume,
        query_order, ef_search, hnsw_build)
    k <- controls$k
    backend <- controls$backend
    method <- controls$method
    if (backend %in% c("cuda", "metal") && method == "exact") {
        workers <- normalize_nn_threads(n.cores)
        if (backend == "cuda" && is.null(devices)) n.cores <- 1L
        else if (workers != 1L)
            stop("GPU full KNN requires `n.cores = 1`.", call. = FALSE)
    }
    target_recall <- massive_full_knn_target_recall(target_recall,
        backend, method)
    audit_rows <- controls$audit_rows
    ef_search <- controls$ef_search
    hnsw_build <- controls$hnsw_build
    checkpoint_every <- controls$checkpoint_every
    query_order <- controls$query_order
    massive_full_knn_dispatch(x, k, output, backend, n.cores,
        chunk_rows, reference_chunk_rows, memory_limit, checkpoint,
        resume, method, audit_rows, checkpoint_every, postings, centers,
        nprobe, query_order, ef_search, hnsw_build, devices,
        target_recall)
}

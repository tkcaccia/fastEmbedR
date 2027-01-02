# Give each device a block of the same size as in a single-device call
# whenever the aggregate RAM and the smallest available GPU permit it.
massive_pca_device_plan <- function(x, rank, workers, chunk_rows,
        memory_limit, backend, devices, checkpoint) {
    out <- massive_pca_resources(x, rank, workers, chunk_rows,
        memory_limit, backend)
    width <- length(devices)
    if (width < 2L) return(out)
    if (checkpoint || !x$format %in% c("f32", "fbin") ||
            !massive_pca_covariance_route(x$ncol, backend)) {
        out$gpu_devices <- devices
        return(out)
    }
    p <- as.double(x$ncol)
    if (x$nrow < 2 * width) stop(
        "Multi-GPU PCA needs at least two rows per device.", call. = FALSE)
    fixed <- massive_pca_fixed_bytes(x, rank, workers, backend) +
        width * p * p * 4
    budget <- 0.7 * out$memory_limit_bytes - fixed
    gpu_fixed <- massive_pca_gpu_fixed_bytes(p, rank)
    free <- massive_auto_cuda_free(devices, x$nrow)
    gpu <- min(.65 * free, massive_pca_device_limit(memory_limit))
    bytes <- 4 * (p + rank)
    rows <- floor(min(out$chunk_rows, x$nrow / width,
        budget / (width * bytes), (gpu - gpu_fixed) / bytes))
    if (!is.finite(rows) || rows < 1) stop(
        "Ordered CUDA PCA exceeds RAM or per-device VRAM.", call. = FALSE)
    out$chunk_rows <- as.integer(rows)
    out$ordered_cuda_devices <- devices
    out$cuda_input_readers <- min(workers, width)
    out$input_buffer_bytes <- width * rows * p * 4
    out$peak_ram_bytes <- fixed + width * rows * bytes
    out$peak_vram_bytes <- gpu_fixed + rows * bytes
    out$free_vram_bytes <- free
    out$peak_ram_scope <- "single_process_estimate"
    out$peak_vram_scope <- "per_device_estimate"
    out
}

massive_pca_device_limit <- function(limit) {
    if (is.list(limit)) fastembedr_device_memory_limit(limit) else Inf
}

massive_pca_ordered_rows <- function(x, resources, rows) {
    width <- length(resources$ordered_cuda_devices)
    block <- resources$chunk_rows
    cycle <- as.double(width) * block
    extra <- x$nrow %% cycle - (seq_len(width) - 1) * block
    expected <- floor(x$nrow / cycle) * block + pmin(block, pmax(0, extra))
    if (!identical(rows, as.double(expected))) stop(
        "CUDA PCA block ownership is inconsistent.", call. = FALSE)
    rows
}

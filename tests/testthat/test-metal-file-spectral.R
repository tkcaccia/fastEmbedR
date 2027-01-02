accelerated_spectral_fixture <- function(work, n) {
    files <- file.path(work, c("offsets", "neighbors", "weights"))
    edges <- lapply(seq_len(n), function(i) {
        sort(as.integer(1L + (i - 1L + c(-3L:-1L, 1L:3L)) %% n))
    })
    weights <- unlist(lapply(seq_len(n), function(i) {
        .2 + ((i + edges[[i]]) %% 17L) / 25
    }), use.names = FALSE)
    offsets <- as.integer(c(0L, cumsum(lengths(edges))))
    writeBin(as.integer(rbind(offsets, 0L)), files[[1L]],
        size = 4L, endian = "little")
    writeBin(unlist(edges, use.names = FALSE), files[[2L]],
        size = 4L, endian = "little")
    writeBin(weights, files[[3L]], size = 4L, endian = "little")
    files
}

check_accelerated_file_spectral <- function(backend) {
    work <- tempfile("spectral-csr-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE))
    n <- 37L
    files <- accelerated_spectral_fixture(work, n)
    run <- function(output, dim, engine, budget = 64 * 1024^2,
            device_budget = 0, stream = FALSE) {
        massive_spectral_init_stream_cpp(files[[1L]], files[[2L]],
            files[[3L]], n, file.path(work, output), dim, 12L, 19L,
            32L, budget, use_metal = engine == "metal",
            use_cuda = engine == "cuda", device_memory_limit = device_budget,
            stream_cuda = stream)
    }
    layout <- function(fit) {
        matrix(readBin(fit$output, "numeric", n * fit$dimensions,
            size = 4L, endian = "little"), nrow = n, byrow = TRUE)
    }
    for (dim in c(2L, 3L)) {
        cpu <- run(paste0("cpu-", dim), dim, "cpu")
        fit <- run(paste0(backend, "-", dim), dim, backend)
        if (backend == "metal") {
            expect_identical(fit$backend_used, "native_metal_mapped_spectral")
            expect_identical(fit$graph_access, "read_only_mmap")
            expect_identical(fit$cpu_graph_passes, 1L)
            expect_gt(fit$metal_owned_workspace_bytes, 0)
        } else {
            expect_identical(fit$backend_used, "native_cuda_cached_spectral")
            expect_identical(fit$graph_access, "device_cached")
            expect_identical(fit$cpu_graph_passes, 2L)
            expect_gt(fit$cuda_workspace_estimate_bytes, 0)
            expect_identical(fit$basis_residency, "cuda")
            expect_equal(fit$cuda_streaming_slots, 0)
            fixed <- (8 * (dim + 6L) + 16) * n + 4 * 1024^2 + 4096
            budget <- 2 * (fixed + 8 * 112)
            partial <- run(paste0("stream-", dim), dim, backend,
                device_budget = budget, stream = TRUE)
            expect_identical(partial$backend_used,
                "native_cuda_partially_cached_spectral")
            expect_equal(partial$cuda_streaming_slots, 2)
            expect_gt(partial$cuda_streamed_edges_per_multiply, 0)
            expect_lte(partial$cuda_workspace_estimate_bytes, fixed + 8 * 112)
            expect_equal(as.vector(dist(layout(partial))),
                as.vector(dist(layout(fit))), tolerance = 1e-5)
        }
        expect_identical(dim(layout(fit)), c(n, dim))
        expect_equal(as.vector(dist(layout(fit))),
            as.vector(dist(layout(cpu))), tolerance = 1e-4)
    }
    expect_error(run("insufficient", 2L, backend, budget = 1024),
        "exceeds RAM budget")
    expect_false(file.exists(file.path(work, "insufficient")))
}

test_that("Metal file spectral uses the saved CSR and preserves the layout", {
    skip_if_not(Sys.info()[["sysname"]] == "Darwin")
    skip_if_not(embedding_metal_available_cpp())
    check_accelerated_file_spectral("metal")
})

test_that("CUDA file spectral caches the saved CSR and preserves the layout", {
    skip_if_not(embedding_cuda_available_cpp())
    check_accelerated_file_spectral("cuda")
})

test_that("CUDA file spectral resumes the committed basis and RNG", {
    skip_if_not(embedding_cuda_available_cpp())
    work <- tempfile("cuda-spectral-recovery-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE))
    n <- 37L
    files <- accelerated_spectral_fixture(work, n)
    run <- function(output, iterations, signature = "") {
        massive_spectral_init_stream_cpp(files[[1L]], files[[2L]],
            files[[3L]], n, output, 2L, iterations, 19L, 8L,
            64 * 1024^2, use_cuda = TRUE, stream_cuda = TRUE,
            device_memory_limit = 512 * 1024^2,
            checkpoint_signature = signature)
    }
    output <- file.path(work, "resume.f32")
    checkpoint <- paste0(output, ".basis.chk")
    run(output, 5L, "fixture")
    expect_true(file.exists(checkpoint))
    checkpoint_bytes <- readBin(checkpoint, "raw", file.size(checkpoint))
    header_end <- which(checkpoint_bytes == as.raw(10))[3L]
    header <- rawToChar(checkpoint_bytes[seq_len(header_end)])
    expect_true(startsWith(header, "cuda-device-basis-2\n"))
    payload <- checkpoint_bytes[-seq_len(header_end)]
    values <- n * 8L # Two dimensions plus six oversampling columns.
    expect_length(payload, 4L * values)
    unlink(output)
    writeLines("uncommitted", paste0(checkpoint, ".tmp"))
    expect_error(run(output, 12L, "other"), "mismatched CUDA spectral")
    resumed <- run(output, 12L, "fixture")
    reference <- run(file.path(work, "reference.f32"), 12L)
    expect_identical(resumed$resumed_iterations, 5L)
    expect_identical(resumed$graph_passes, 9L)
    expect_identical(resumed$backend_used, "native_cuda_cached_spectral")
    expect_identical(
        readBin(resumed$output, "raw", 8L * n),
        readBin(reference$output, "raw", 8L * n))
    # Version 1 widened each device float to a double before saving.
    unlink(output)
    legacy <- charToRaw(sub("basis-2", "basis-1", header, fixed = TRUE))
    writeBin(c(legacy, payload), checkpoint)
    expect_error(run(output, 12L, "fixture"), "mismatched CUDA spectral")
    doubles <- readBin(payload, "numeric", values, size = 4L)
    writeBin(c(legacy, writeBin(doubles, raw(), size = 8L)), checkpoint)
    old <- run(output, 12L, "fixture")
    expect_identical(old$resumed_iterations, 5L)
    expect_identical(
        readBin(old$output, "raw", 8L * n),
        readBin(reference$output, "raw", 8L * n))
})

test_that("file-backed UMAP selects the initializer from the graph", {
    select <- full_backed_umap_spectral_backend
    for (backend in c("cpu", "cuda", "metal")) {
        expect_identical(select(backend, TRUE), backend)
    }
    expect_identical(select("cuda", FALSE), "cuda")
    expect_identical(select("cpu", FALSE), "cpu")
    expect_identical(select("metal", FALSE), "cpu")
})

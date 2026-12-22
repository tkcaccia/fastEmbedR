wide_cuda_tsne_sparse_file <- function(path, bytes) {
    stream <- file(path, "wb")
    on.exit(close(stream))
    seek(stream, where = bytes - 1, rw = "write")
    writeBin(as.raw(0L), stream)
    path
}

wide_cuda_tsne_input <- function(work, rows) {
    write <- wide_cuda_tsne_sparse_file
    list(data = massive_matrix(write(file.path(work, "data.f32"), 12 * rows),
        rows, 3L), init = massive_matrix(write(file.path(work, "init.f32"),
        8 * rows), rows, 2L))
}

test_that("full-data wide CUDA t-SNE fits the saved KNN through packing", {
    skip_on_os("windows")
    work <- tempfile("wide-full-tsne-")
    dir.create(work)
    work <- normalizePath(work, winslash = "/", mustWork = TRUE)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    rows <- 2^32 + 1
    dtype <- "uint64"
    bits <- 64L
    input <- wide_cuda_tsne_input(work, rows)
    write <- wide_cuda_tsne_sparse_file
    withr::local_options(fastEmbedR.cuda_knn_method = "auto")
    events <- character()
    fail_device <- FALSE
    local_mocked_bindings(
        embedding_cuda_available_cpp = function() TRUE,
        file_cagra_sharded_builder = function() invisible(TRUE),
        massive_tsne_packed_cuda_available_cpp = function() TRUE,
        massive_cuda_memory_cpp = function() list(device = 0L),
        massive_auto_cuda_free = function(...) 100e9,
        massive_disk_available_cpp = function(...) 1e15,
        massive_available_ram_bytes = function() 1e12,
        precompute_knn = function(data, k, output, backend, ...) {
            events <<- c(events, "knn")
            expect_identical(data, input$data)
            expect_equal(k, 30L)
            expect_identical(backend, "cuda")
            ids <- write(paste0(output, ".indices.u", bits),
                30 * bits / 8 * rows)
            values <- write(paste0(output, ".distances.f32"), 120 * rows)
            structure(list(storage = "wide_fixed_knn", indices_path = ids,
                values_path = values, validated = TRUE,
                edge_value = "distance", index_dtype = dtype,
                n_vertices = rows, n_edges = 30 * rows,
                backend = "cuda", method = "cagra_sharded", k = 30L,
                validated_input_identity =
                    massive_checkpoint_input_files_identity(c(ids, values))),
                class = "fastEmbedR_massive_graph")
        },
        pca = function(data, ncomp, backend, tsne_init, ...) {
            expect_identical(data, input$data)
            expect_identical(ncomp, 2L)
            expect_identical(backend, "cuda")
            expect_true(tsne_init)
            list(tsne_init = input$init)
        },
        massive_tsne_affinities = function(...) stop("unexpected CSR writer"),
        massive_tsne_pack_corrected_cpp = function(source, output, ...) {
            events <<- c(events, "pack")
            expect_identical(source, paste0(stem, ".knn.indices.u", bits))
            writeBin(as.raw(c(4, 7)), output)
            list(source_sha256 = strrep("a", 64L),
                payload_sha256 = strrep("b", 64L), builder_bytes = 1e6,
                disk_upper_bytes = 1e7, encoded_bytes = 2)
        },
        massive_tsne_optimize_cuda_packed_cpp = function(plan, saved, init) {
            events <<- c(events, "fit")
            expect_identical(plan$n_vertices, rows)
            expect_identical(plan$graph_access, "packed_direct")
            expect_identical(plan$parameters$graph_index_dtype, dtype)
            expect_identical(init, input$init$path)
            expect_true(file.exists(plan$packed_graph$path))
            expect_true(file.exists(paste0(stem, ".knn.indices.u", bits)))
            if (fail_device) stop("simulated device failure")
            write(plan$output, 8 * rows)
            list(fft_grid_size = plan$fft_grid_size, packed_ids = TRUE,
                backend_used = "native_cuda_fft_compact_knn_ids",
                row_index_bits = 64L, elapsed_seconds = 1)
        },
        .package = "fastEmbedR")
    fit <- function(keep_knn = FALSE, init = input$init) tsne(input$data,
        perplexity = 30, Y_init = init, storage = "file_backed",
        backend = "cuda",
        n.cores = 3L, output = paste0(stem, ".f32"), keep_knn = keep_knn,
        n_iter = 1L, memory_limit = list(ram = "256GB", vram = "96GB"))
    stem <- file.path(work, "clean")
    result <- fit()
    expect_identical(events, c("knn", "pack", "fit"))
    expect_identical(result$nrow, rows)
    expect_identical(result$resources$optimizer_row_bits, 64L)
    expect_identical(result$resources$graph_feeder, "packed_owner_pairs")
    expect_identical(result$pipeline$stage_resources$graph$packed_bytes, 2)
    expect_true(result$pipeline$graph_released)
    expect_true(result$pipeline$knn_released)
    expect_null(result$pipeline$graph)
    expect_identical(list.files(work, pattern = "^clean"), "clean.f32")

    stem <- file.path(work, "keep")
    kept <- fit(TRUE, NULL)
    expect_identical(kept$pipeline$initialization$method, "pca")
    expect_false(kept$pipeline$graph_released)
    expect_false(kept$pipeline$knn_released)
    expect_true(file.exists(kept$pipeline$neighbors$values_path))
    expect_true(file.exists(kept$pipeline$graph$packed_graph$path))

    stem <- file.path(work, "failure")
    fail_device <- TRUE
    expect_error(fit(), "simulated device failure")
    expect_false(any(grepl("packed-knn.*work", list.files(work))))
    expect_true(file.exists(paste0(stem, ".knn.indices.u64")))

    narrow_input <- file.path(work, "uint32-input")
    dir.create(narrow_input)
    rows <- 2^31
    dtype <- "uint32"
    bits <- 32L
    input <- wide_cuda_tsne_input(narrow_input, rows)
    stem <- file.path(work, "uint32-fit")
    fail_device <- FALSE
    expect_identical(fit()$resources$optimizer_row_bits, 64L)
})

test_that("unsupported full-data wide GPU t-SNE fails before KNN", {
    skip_on_os("windows")
    work <- tempfile("wide-tsne-admission-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    input <- wide_cuda_tsne_input(work, 2^31)
    output <- file.path(work, "fit.f32")
    withr::local_options(fastEmbedR.cuda_knn_method = "cagra_sharded")
    local_mocked_bindings(
        embedding_cuda_available_cpp = function() TRUE,
        embedding_metal_available_cpp = function() TRUE,
        file_cagra_sharded_builder = function() invisible(TRUE),
        massive_tsne_packed_cuda_available_cpp = function() TRUE,
        massive_auto_cuda_free = function(...) 100e9,
        massive_available_ram_bytes = function() 1e12,
        full_backed_knn_stage = function(...) stop("unexpected KNN"),
        .package = "fastEmbedR")
    fit <- function(perplexity = 30, affinity_k = NULL, dimensions = 2L,
            backend = "cuda", checkpoint = FALSE, devices = NULL,
            memory_limit = list(ram = "256GB", vram = "96GB"), ...) {
        tsne(input$data, perplexity = perplexity, affinity_k = affinity_k,
            n_components = dimensions, storage = "file_backed",
            backend = backend, n.cores = 3L, output = output,
            checkpoint = checkpoint, devices = devices,
            memory_limit = memory_limit, ...)
    }
    expect_error(fit(perplexity = 10), "k = perplexity = 30", fixed = TRUE)
    expect_error(fit(affinity_k = 60L), "k = perplexity = 30", fixed = TRUE)
    expect_error(fit(dimensions = 3L), "requires 2D")
    expect_error(fit(backend = "metal"), "32-bit rows")
    expect_error(fit(devices = 0L), "default CUDA device")
    expect_error(fit(early_exaggeration_iter = 0L, n_iter = 0L),
        "iterations must be non-negative with a positive total")
    expect_error(fit(memory_limit = list(ram = "256GB", vram = "8GB")),
        "VRAM budget that fits its layout")
    expect_error(fit(memory_limit = list(ram = "4GB", vram = "96GB")),
        "state exceeds the memory budgets")
    withr::local_options(fastEmbedR.cuda_knn_method = "cagra_width4")
    expect_error(fit(), "needs automatic or sharded CAGRA selection")
    expect_false(any(grepl("^fit", list.files(work))))
})


test_that("wide CUDA t-SNE resumes verified stages and optimizer state", {
    skip_on_os("windows")
    work <- tempfile("wide-tsne-recovery-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    rows <- 2^32 + 1
    input <- wide_cuda_tsne_input(work, rows)
    write <- wide_cuda_tsne_sparse_file
    withr::local_options(fastEmbedR.cuda_knn_method = "cagra_sharded")
    events <- character()
    fail <- "knn"
    gpu_uuid <- "GPU-test"
    stage <- full_backed_checkpoint_stage
    resources <- massive_tsne_packed_resources
    local_mocked_bindings(
        embedding_cuda_available_cpp = function() TRUE,
        file_cagra_sharded_builder = function() invisible(TRUE),
        massive_faissr_identity = function() "faissR-test",
        massive_tsne_packed_cuda_available_cpp = function() TRUE,
        massive_cuda_memory_cpp = function() list(device = 0L),
        massive_cuda_device_uuids = function(devices) gpu_uuid,
        massive_auto_cuda_free = function(...) 100e9,
        massive_disk_available_cpp = function(...) 1e15,
        massive_available_ram_bytes = function() 1e12,
        full_backed_checkpoint_stage = function(state, name, ...) {
            state <- stage(state, name, ...)
            if (identical(fail, name)) stop("interrupted after ", name)
            state
        },
        precompute_knn = function(data, k, output, backend, checkpoint,
                resume, ...) {
            events <<- c(events, "knn")
            expect_identical(backend, "cuda")
            expect_false(checkpoint)
            expect_false(resume)
            ids <- write(paste0(output, ".indices.u64"), 240 * rows)
            values <- write(paste0(output, ".distances.f32"), 120 * rows)
            structure(list(storage = "wide_fixed_knn", indices_path = ids,
                values_path = values, validated = TRUE, edge_value = "distance",
                index_dtype = "uint64", n_vertices = rows, n_edges = 30 * rows,
                backend = "cuda", method = "cagra_sharded", k = 30L,
                validated_input_identity =
                    massive_checkpoint_input_files_identity(c(ids, values))),
                class = "fastEmbedR_massive_graph")
        },
        pca = function(data, ncomp, backend, tsne_init, output, checkpoint,
                resume, ...) {
            events <<- c(events, "pca")
            expect_true(checkpoint)
            expect_false(resume)
            write(output, 8 * rows)
            saveRDS(list(), paste0(output, ".manifest.rds"))
            layout <- write(sub("\\.f32$", ".init.f32", output), 8 * rows)
            list(tsne_init = massive_matrix(layout, rows, 2L))
        },
        massive_tsne_pack_corrected_cpp = function(source, output, ...) {
            events <<- c(events, "pack")
            writeBin(as.raw(c(4, 7)), output)
            list(source_sha256 = strrep("a", 64L),
                payload_sha256 = strrep("b", 64L), builder_bytes = 1e6,
                disk_upper_bytes = 1e7, encoded_bytes = 2)
        },
        massive_tsne_packed_resources = function(...) {
            plan <- resources(...)
            plan$state_bytes <- 24
            plan
        },
        massive_tsne_optimize_cuda_packed_cpp = function(plan, saved, init) {
            events <<- c(events, paste0("fit:", saved$iteration))
            if (identical(fail, "callback")) {
                snapshot <- write(
                    paste0(plan$output, ".iter_100.state.f32"), 24)
                saved$progress(100L, snapshot, 1)
                stop("interrupted after optimizer checkpoint")
            }
            expect_identical(plan$n_vertices, rows)
            write(plan$output, 8 * rows)
            list(backend_used = "native_cuda_fft_compact_knn_ids",
                packed_ids = TRUE, row_index_bits = 64L,
                fft_grid_size = plan$fft_grid_size, elapsed_seconds = 2)
        },
        .package = "fastEmbedR")
    output <- file.path(work, "fit.f32")
    sidecar <- file.path(work, "fit.pipeline.rds")
    directory <- paste0(output, ".packed-knn")
    run <- function(resume = TRUE, keep_knn = FALSE) tsne(input$data,
        perplexity = 30, storage = "file_backed", backend = "cuda",
        n.cores = 3L, output = output, checkpoint = TRUE, resume = resume,
        keep_knn = keep_knn, n_iter = 1L,
        memory_limit = list(ram = "256GB", vram = "96GB"))
    expect_error(run(FALSE), "interrupted after knn")
    expect_error(run(FALSE), "intermediate output already exists")
    expect_identical(names(readRDS(sidecar)$stages), "knn")
    fail <- "init"
    expect_error(run(), "interrupted after init")
    expect_identical(names(readRDS(sidecar)$stages), c("knn", "init"))
    fail <- "packed"
    expect_error(run(), "interrupted after packed")
    expect_identical(names(readRDS(sidecar)$stages), c("knn", "init", "packed"))
    expect_identical(events, c("knn", "pca", "pack"))
    lock <- paste0(output, ".pipeline-lock")
    dir.create(lock)
    expect_error(run(), "A run may own this prefix")
    unlink(lock, recursive = TRUE)
    gpu_uuid <- "GPU-other"
    expect_error(run(), "does not match source or controls")
    gpu_uuid <- "GPU-test"
    expect_error(run(keep_knn = TRUE), "does not match source or controls")
    fail <- "callback"
    expect_error(run(), "interrupted after optimizer checkpoint")
    expect_true(file.exists(paste0(output, ".checkpoint.rds")))
    expect_true(file.exists(file.path(directory, "graph.pairs")))
    fail <- "fit"
    expect_error(run(), "interrupted after fit")
    expect_identical(names(readRDS(sidecar)$stages),
        c("knn", "init", "packed", "fit"))
    foreign <- file.path(directory, "unknown")
    writeBin(as.raw(1), foreign)
    expect_error(run(), "not owned by this checkpoint")
    expect_true(file.exists(foreign))
    unlink(foreign)
    fit <- run()
    expect_identical(fit$nrow, rows)
    expect_equal(fit$elapsed_seconds, 3)
    expect_null(fit$pipeline$graph)
    expect_identical(events, c("knn", "pca", "pack", "fit:0", "fit:100"))
    expect_false(file.exists(sidecar))
    expect_false(file.exists(paste0(output, ".checkpoint.rds")))
    expect_false(file.exists(paste0(output, ".iter_100.state.f32")))
    expect_false(dir.exists(directory))
    expect_false(file.exists(file.path(work, "fit.knn.indices.u64")))
    expect_true(file.exists(file.path(work, "fit.pca.init.f32")))
    expect_false(dir.exists(lock))
})

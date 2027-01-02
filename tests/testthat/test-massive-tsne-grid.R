test_that("CUDA t-SNE checkpoint identity includes the FFT grid", {
    graph <- list(n_vertices = 1000L, n_edges = 2000L,
        offsets_path = "offsets", indices_path = "indices",
        weights_path = "weights")
    init <- list(nrow = 1000L, ncol = 2L, path = "init.f32")
    output <- tempfile(fileext = ".f32")
    make_plan <- function() fastEmbedR:::massive_tsne_optimize_plan(
        graph, init, output, 2L, 3L, 12, 1, 1, 0.8, 0.8,
        0.01, Inf, "1GB", "cuda", 1L, c(0L, 1L))
    old_grid <- Sys.getenv("FASTEMBEDR_TSNE_FFT_GRID",
        unset = NA_character_)
    Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = "128")
    on.exit({
        if (is.na(old_grid)) {
            Sys.unsetenv("FASTEMBEDR_TSNE_FFT_GRID")
        } else {
            Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = old_grid)
        }
    }, add = TRUE)
    with_mocked_bindings(
        {
            first <- make_plan()
            expect_identical(first$fft_grid_size, 128L)
            expect_identical(first$parameters$fft_grid_size, 128L)
            Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = "256")
            second <- make_plan()
            expect_identical(second$parameters$fft_grid_size, 256L)
            expect_false(identical(first$parameters,
                second$parameters))
        },
        massive_tsne_validate_graph_init = function(...) NULL,
        massive_tsne_devices = function(...) c(0L, 1L),
        massive_cuda_device_uuids = function(...) c("GPU-A", "GPU-B"),
        massive_auto_cuda_free = function(...) 1e12,
        massive_disk_available_cpp = function(...) 1e12,
        massive_checkpoint_validated_graph_identity = function(...) NULL,
        massive_checkpoint_input_files_identity = function(...)
            list(source = "unchanged"),
        .package = "fastEmbedR"
    )
})

test_that("CUDA t-SNE uses and verifies its planned FFT grid", {
    graph <- list(n_vertices = 17L, offsets_path = "offsets",
        indices_path = "indices", weights_path = "weights",
        n_edges = 34L, access = "stream")
    init <- list(path = "init.f32", ncol = 2L)
    plan <- list(output = "output.f32", source_paths = "source",
        source_identity = list(source = "unchanged"),
        early_iter = 1L, normal_iter = 1L,
        learning_rate = 1, learning_rate_auto = FALSE,
        edge_capacity = 64L, devices = c(0L, 1L),
        fft_grid_size = 128L)
    saved <- list(iteration = 0L, state_path = "", every = 0L,
        progress = NULL, sidecar = NULL)
    old_grid <- Sys.getenv("FASTEMBEDR_TSNE_FFT_GRID",
        unset = NA_character_)
    Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = "256")
    on.exit({
        if (is.na(old_grid)) {
            Sys.unsetenv("FASTEMBEDR_TSNE_FFT_GRID")
        } else {
            Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = old_grid)
        }
    }, add = TRUE)
    with_mocked_bindings(
        {
            result <- massive_tsne_optimize(graph, init,
                "output.f32", backend = "cuda")
            expect_identical(result$fft_grid_size, 128L)
            expect_identical(Sys.getenv("FASTEMBEDR_TSNE_FFT_GRID"),
                "256")
        },
        massive_tsne_optimize_plan = function(...) plan,
        massive_tsne_checkpoint_prepare = function(...) saved,
        massive_tsne_optimize_cuda_cpp = function(...) {
            expect_identical(Sys.getenv("FASTEMBEDR_TSNE_FFT_GRID"),
                "128")
            list(fft_grid_size = 128L,
                backend_used =
                    "native_cuda_fft_graph_coordinated_nccl",
                devices = c(0L, 1L), iterations = 2L,
                resumed_from_iteration = 0L,
                per_device_attraction_edges = c(36, 32),
                per_device_expected_edges = c(36, 32),
                stage_seconds = list(repulsion_enqueue = 0.01,
                    graph_visit = 0.02, attraction_sync = 0.03,
                    update_sync = 0.04, output_write = 0.01))
        },
        massive_graph_owner_edge_counts = function(...)
            c(18, 16),
        massive_checkpoint_input_files_identity = function(...)
            list(source = "unchanged"),
        massive_tsne_result = function(plan, graph, init, fit, saved)
            fit,
        .package = "fastEmbedR"
    )
    with_mocked_bindings(
        expect_error(massive_tsne_optimize(graph, init,
            "output.f32", backend = "cuda"), "planned FFT grid"),
        massive_tsne_optimize_plan = function(...) plan,
        massive_tsne_checkpoint_prepare = function(...) saved,
        massive_tsne_optimize_cuda_cpp = function(...)
            list(fft_grid_size = 256L),
        .package = "fastEmbedR"
    )
    expect_identical(Sys.getenv("FASTEMBEDR_TSNE_FFT_GRID"), "256")
})

test_that("CUDA t-SNE refuses a checkpoint made with another grid", {
    input <- tempfile()
    output <- tempfile(fileext = ".f32")
    writeBin(as.raw(1), input)
    snapshot <- paste0(output, ".iter_1.state.f32")
    sidecar <- paste0(output, ".checkpoint.rds")
    on.exit(unlink(c(input, snapshot, sidecar)))
    plan <- list(output = output, source_paths = input,
        source_identity = fastEmbedR:::
            massive_checkpoint_input_files_identity(input),
        n_vertices = 2L, dimensions = 2L, state_bytes = 48,
        early_iter = 1L, normal_iter = 1L,
        parameters = list(fft_grid_size = 128L))
    saved <- fastEmbedR:::massive_tsne_checkpoint_prepare(
        plan, TRUE, FALSE, 1L)
    writeBin(rep(0, 12L), snapshot, size = 4L)
    saved$progress(1L, snapshot, 0.1)
    changed <- plan
    changed$parameters$fft_grid_size <- 256L
    expect_error(fastEmbedR:::massive_tsne_checkpoint_prepare(
        changed, TRUE, TRUE, 1L), "does not match")
})

test_that("CPU file-backed t-SNE budgets the per-row FFT workspace", {
    graph <- list(n_vertices = 100000000, n_edges = 6000000000)
    testthat::local_mocked_bindings(
        massive_disk_available_cpp = function(...) 1e12,
        massive_available_ram_bytes = function() 32 * 1024^3,
        .package = "fastEmbedR")
    budget <- function(dims, limit) fastEmbedR:::massive_tsne_resource_plan(
        graph, list(ncol = dims), "output.f32", limit, "cpu", NULL)
    expect_equal(budget(2L, "8GB")$peak_ram, 4e9 + 512 * 1024^2)
    expect_equal(budget(3L, "8GB")$peak_ram, 5.2e9 + 512 * 1024^2)
    expect_error(budget(2L, "4.8GB"), "exceeds .memory_limit")
})

test_that("CUDA planners use wide 2D and 3D coordinate counts", {
    local_mocked_bindings(
        massive_auto_cuda_free = function(...) 240 * 1024^3,
        massive_available_ram_bytes = function() 240 * 1024^3,
        massive_disk_available_cpp = function(...) 1e12,
        .package = "fastEmbedR")
    graph <- list(n_vertices = 2^31 - 1, n_edges = (2^31 - 1) * 30)
    plan <- function(dimensions, devices) {
        fastEmbedR:::massive_tsne_resource_plan(
            graph, list(ncol = dimensions), "output.f32", "96GB",
            "cuda", devices, graph_access = "stream")
    }
    for (dims in 2:3) {
        single <- plan(dims, 0L)
        multi <- plan(dims, 0:1)
        expect_equal(single$state_bytes, (2^31 - 1) * dims * 12)
        expect_identical(multi$state_bytes, single$state_bytes)
        single_fixed <- single$peak_vram - 12 * single$edge_capacity
        multi_fixed <- multi$peak_vram - 36 * multi$edge_capacity
        # One extra padded row on each layout. Velocity and gains
        # shrink from 2^31 - 1 to 2^30 rows per device.
        expect_equal(multi_fixed - single_fixed,
            dims * 8 * (2 - 2^30) + if (dims == 3L) 8 else 0)
    }
    graph$n_vertices <- 1e9
    large <- plan(3L, 0:7)
    expect_equal(large$state_bytes, 36e9)
    expect_equal(large$peak_vram - 36 * large$edge_capacity,
        35e9 + 60 * ceiling(1e9 / 256) + 4 * 32^3 +
        16 * 128^3 + 256 * 1024^2)
    graph$n_vertices <- 2^31
    expect_error(plan(2L, 0L), "row count")
    expect_error(plan(3L, 0:7), "row count")
})

test_that("CPU t-SNE admits wide coordinate counts in 2D and 3D", {
    local_mocked_bindings(
        massive_available_ram_bytes = function() 240 * 1024^3,
        massive_disk_available_cpp = function(...) 1e12,
        .package = "fastEmbedR")
    for (dims in 2:3) {
        rows <- ceiling(2^31 / dims)
        graph <- list(n_vertices = rows, n_edges = rows * 30)
        plan <- fastEmbedR:::massive_tsne_resource_plan(
            graph, list(ncol = dims), "output.f32", "96GB", "cpu", NULL)
        expect_equal(plan$state_bytes, rows * dims * 12)
        expect_error(fastEmbedR:::massive_tsne_optimize_cpp(
            "", "", "", "stream", tempfile(), tempfile(),
            as.integer(rows), dims, 1L, 1L, 12, 1, 1, TRUE,
            .5, .8, .01, 5, 2L), "input or output file is invalid")
    }
})

test_that("CPU t-SNE accepts exact row counts beyond both 32-bit limits", {
    local_mocked_bindings(
        massive_available_ram_bytes = function() 1e12,
        massive_disk_available_cpp = function(...) 1e12,
        .package = "fastEmbedR")
    for (rows in c(2^31 + 1, 2^32 + 1)) {
        graph <- list(n_vertices = rows, n_edges = rows * 30)
        for (dims in 2:3) {
            planned <- massive_tsne_resource_plan(
                graph, list(ncol = dims), "output.f32", "500GB", "cpu", NULL)
            expect_equal(planned$state_bytes, rows * dims * 12)
            expect_equal(planned$peak_ram,
                rows * (dims * 16 + 8) + 512 * 1024^2)
            expect_error(massive_tsne_optimize_cpp(
                "", "", "", "stream", tempfile(), tempfile(),
                rows, dims, 1L, 1L, 12, 1, 1, TRUE,
                .5, .8, .01, 5, 2L), "input or output file is invalid")
        }
    }
})

test_that("Metal t-SNE plans file-backed coordinates beyond 2^32", {
    local_mocked_bindings(
        massive_available_ram_bytes = function() 256 * 1024^3,
        massive_disk_available_cpp = function(...) 1e12,
        .package = "fastEmbedR")
    rows <- ceiling(2^32 / 3)
    graph <- list(n_vertices = rows, n_edges = rows * 30)
    plan <- fastEmbedR:::massive_tsne_resource_plan(
        graph, list(ncol = 3L), "output.f32", "192GB", "metal", NULL,
        graph_access = "stream", edge_chunk_capacity = 8388608L)
    expect_equal(plan$state_bytes, rows * 36)
    graph$n_vertices <- 2^31
    expect_error(fastEmbedR:::massive_tsne_resource_plan(
        graph, list(ncol = 3L), "output.f32", "192GB", "metal", NULL,
        graph_access = "stream", edge_chunk_capacity = 8388608L),
        "row count")
})

test_that("CUDA selects symmetric CSR from separate RAM and VRAM caps", {
    local_mocked_bindings(
        massive_available_ram_bytes = function() 4 * 1024^3,
        massive_auto_cuda_free = function(...) 4 * 1024^3,
        .package = "fastEmbedR")
    mib <- 1024^2
    n <- 131072L
    graph <- list(n_vertices = n, n_edges = 160 * n, index_dtype = "uint32")
    plan <- function(ram, vram, devices = 0L, dims = 2L) {
        limit <- list(ram = ram * mib, vram = vram * mib)
        access <- massive_tsne_graph_access(graph, "cuda", "auto", NULL,
            limit, dims)$mode
        grid <- if (dims == 2L) 1024L else 64L
        buffers <- massive_tsne_cuda_buffers(graph, dims, grid, access,
            limit$ram, limit, devices)
        c(list(access = access), buffers)
    }
    small <- plan(380, 650)
    expect_identical(small$access, "stream")
    batch <- small$edge_capacity
    expect_gte(small$cache_budget, 12 * batch)
    expect_lt(small$cache_budget, 8 * graph$n_edges)
    ends <- n + floor(graph$n_edges / batch)
    expect_gte(small$host_cache_budget,
        4 * graph$n_edges + 32 * batch + 4 * ends + 16 * mib)
    expect_identical(plan(1024, 650)$access, "mmap")
    expect_equal(plan(1024, 650)$host_cache_budget, 0)
    expect_equal(plan(380, 1200)$host_cache_budget, 0)
    expect_equal(plan(380, 650, 0:1)$host_cache_budget, 0)
    expect_equal(plan(380, 380, dims = 3L)$host_cache_budget, 0)
})

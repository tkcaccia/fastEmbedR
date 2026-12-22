resident_umap_fixture <- function(work, dims, n = 509L,
        id_bits = if (dims == 3L) 64L else 32L) {
    dir.create(work)
    csr <- file.path(work, "csr")
    dir.create(csr)
    prefix <- file.path(csr, "fuzzy")
    a <- c(seq_len(n - 2L), seq_len(n - 3L))
    b <- c(rep(n - 1L, n - 2L), seq_len(n - 3L) + 1L)
    w <- c(rep(c(.75, 1), length.out = n - 2L),
        rep(c(.001, .005, .01, .23, .55), length.out = n - 3L))
    from <- c(a, b)
    to <- c(b, a)
    order <- order(from, to)
    offsets <- c(0, cumsum(tabulate(from, n)))
    writeBin(as.integer(rbind(offsets, 0L)), paste0(prefix, ".offsets.u64"),
        size = 4L, endian = "little")
    if (id_bits == 64L) {
        writeBin(as.integer(rbind(to[order], 0L)),
            paste0(prefix, ".indices.u64"), size = 4L, endian = "little")
    } else writeBin(as.integer(to[order]), paste0(prefix, ".indices.u32"),
        size = 4L, endian = "little")
    weight <- paste0(prefix, ".weights.f32")
    writeBin(rep(w, 2L)[order], weight, size = 4L, endian = "little")
    graph <- massive_csr_graph(prefix, n)
    graph$symmetrized <- TRUE
    graph$weight_method <- "umap_fuzzy_union"
    initial <- file.path(work, "initial.f32")
    writeBin(sin(seq_len(n * dims) * .231), initial, size = 4L,
        endian = "little")
    list(graph = graph, initial = massive_matrix(initial, n, dims),
        input_dir = csr, n = n, prefix = prefix)
}

test_that("single-phase resident UMAP reproduces synchronized CPU updates", {
    root <- tempfile("resident-umap-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    for (dims in 2:3) {
        work <- file.path(root, dims)
        src <- resident_umap_fixture(work, dims)
        run <- function(storage) umap(src$graph, init = src$initial,
            n_components = dims,
            output = file.path(work, paste0(storage, ".f32")),
            storage = storage, cpu_update = "synchronized", backend = "cpu",
            n.cores = 2L, memory_limit = "512MB", seed = 42L)
        streamed <- run("file_backed")
        resident <- run("resident")
        expect_identical(streamed$mode, "out_of_core_graph")
        expect_identical(resident$mode, "resident_graph")
        expect_identical(resident$backend, "cpu")
        expect_identical(resident$native_backend_used,
            "native_cpu_umap_resident_reciprocal")
        resources <- resident$resources
        expect_true(resources$synchronized_negative_force %in%
            c("scalar", "avx2"))
        expect_identical(resources$synchronized_avx2_negative_batches > 0,
            resources$synchronized_negative_force == "avx2")
        expect_identical(resident$graph_index, streamed$graph_index)
        expect_identical(resident$source_identity, streamed$source_identity)
        expect_equal(resident$resources$effective_cpu_workers, 2L)
        expect_equal(resident$resources$resident_pair_bytes,
            src$graph$n_edges * 4)
        expect_equal(resident$resources$directed_csr_retained_bytes, 0)
        bits <- 32L
        rank_bytes <- bits / 8L
        expect_equal(resident$resources$resident_vertex_id_bits, bits)
        expect_identical(resident$resources$resident_rank_storage,
            "packed_with_overflow")
        expect_equal(resident$resources$resident_graph_bytes,
            src$graph$n_edges * 4 + (src$n + 1) * 16 + src$n * rank_bytes +
                resident$resources$resident_overflow_pairs * (8 + rank_bytes))
        expect_gt(resident$resources$resident_active_pairs, 0)
        expect_identical(resident$updates, streamed$updates)
        expect_identical(unname(tools::md5sum(resident$path)),
            unname(tools::md5sum(streamed$path)))
        expect_true(all(is.finite(massive_read_rows(resident, 1L, src$n))))
    }
})

test_that("native resident UMAP closes CSR files before optimization", {
    root <- tempfile("resident-umap-ownership-")
    src <- resident_umap_fixture(root, 2L)
    on.exit(unlink(root, recursive = TRUE))
    graph <- src$graph
    init <- src$initial
    ref <- massive_umap_optimize(graph, init, file.path(root, "reference.f32"),
        n_epochs = 8L, memory_limit = "512MB", n.cores = 2L,
        cpu_update = "synchronized")
    detach <- function(epoch, ...) {
        if (epoch != 1L) return(invisible(NULL))
        if (dir.exists("/proc/self/fd")) {
            fds <- list.files("/proc/self/fd", full.names = TRUE)
            opened <- Sys.readlink(fds)
            expect_false(any(opened %in% c(graph$offsets_path,
                graph$indices_path, graph$weights_path)))
        }
        stopifnot(file.rename(src$input_dir, file.path(root, "unavailable")))
    }
    out <- file.path(root, "native.f32")
    fit <- massive_umap_optimize_cpp(graph$offsets_path, graph$indices_path,
        graph$weights_path, graph$n_vertices, init$path, init$format, 2L, out,
        8L, 5L, 1, .1, 1, 1L, 8192L, 512 * 1024^2,
        checkpoint_every = 1L, checkpoint_callback = detach, n_threads = 2L,
        cpu_update = "synchronized", resident_graph = TRUE)
    expect_false(file.exists(graph$indices_path))
    expect_identical(fit$backend_used, "native_cpu_umap_resident_reciprocal")
    expect_equal(fit$directed_csr_retained_bytes, 0)
    expect_identical(unname(tools::md5sum(out)),
        unname(tools::md5sum(ref$path)))
})

test_that("resident UMAP checks the cap, controls and reciprocal identity", {
    root <- tempfile("resident-umap-guards-")
    src <- resident_umap_fixture(root, 2L)
    on.exit(unlink(root, recursive = TRUE))
    out <- file.path(root, "output.f32")
    fit <- function(graph = src$graph, backend = "cpu", cap = "512MB", ...) {
        umap(graph, output = out, init = src$initial, storage = "resident",
            backend = backend, cpu_update = "synchronized", n.cores = 2L,
            memory_limit = cap, ...)
    }
    expect_error(fit(backend = "metal"), "requires CPU")
    expect_error(fit(layout_storage = "mmap"), "in-memory layout")
    expect_error(fit(cap = 128 * 1024^2 + 20000), "graph exceeds RAM budget")
    wide <- src$graph
    wide$n_vertices <- 2^32
    expect_error(fit(graph = wide), "requires uint64 IDs")
    weight <- src$graph$weights_path
    file <- file(weight, "r+b")
    writeBin(.6, file, size = 4L, endian = "little")
    close(file)
    expect_error(fit(), "Graph changed since validation")
    changed <- massive_csr_graph(src$prefix, src$n)
    changed$symmetrized <- TRUE
    changed$weight_method <- "umap_fuzzy_union"
    expect_error(fit(graph = changed), "Reciprocal edge or weight differs")
    expect_false(file.exists(out))
})

test_that("native UMAP requires all three raw CSR files", {
    out <- tempfile(fileext = ".f32")
    for (resident in c(FALSE, TRUE)) {
        expect_error(massive_umap_optimize_cpp("", "graph.bin", "", 509,
            "init.f32", "f32", 2L, out, 8L, 5L, 1, .1, 1, 1L, 8192L,
            512 * 1024^2, cpu_update = "synchronized",
            resident_graph = resident), "requires raw CSR")
        expect_false(file.exists(out))
    }
})

test_that("resident UMAP checkpoints bind the graph, route and controls", {
    root <- tempfile("resident-umap-recovery-")
    src <- resident_umap_fixture(root, 2L)
    on.exit(unlink(root, recursive = TRUE))
    run <- function(name, checkpoint = FALSE, resume = FALSE, resident = TRUE) {
        massive_umap_optimize(src$graph, src$initial,
            file.path(root, paste0(name, ".f32")), n_epochs = 8L,
            memory_limit = "512MB", n.cores = 2L, cpu_update = "synchronized",
            checkpoint = checkpoint, resume = resume, checkpoint_every = 2L,
            resident_graph = resident)
    }
    ref <- run("complete")
    commit <- massive_umap_checkpoint_commit
    interrupt <- function(...) {
        commit(...)
        stop("interrupted after resident UMAP checkpoint")
    }
    testthat::with_mocked_bindings(
        expect_error(run("resumed", checkpoint = TRUE),
            "interrupted after resident UMAP checkpoint"),
        massive_umap_checkpoint_commit = interrupt, .package = "fastEmbedR")
    expect_error(run("resumed", checkpoint = TRUE, resume = TRUE,
        resident = FALSE), "checkpoint does not match")
    resumed <- run("resumed", checkpoint = TRUE, resume = TRUE)
    expect_identical(resumed$parameters$resumed_from_epoch, 2L)
    expect_identical(resumed$updates, ref$updates)
    expect_identical(unname(tools::md5sum(resumed$path)),
        unname(tools::md5sum(ref$path)))
    expect_length(Sys.glob(paste0(resumed$path, ".*")), 0L)
})

test_that("resident UMAP computes exact CPU spectral initialization in RAM", {
    root <- tempfile("resident-umap-spectral-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    for (dims in 2:3) {
        work <- file.path(root, dims)
        src <- resident_umap_fixture(work, dims)
        graph <- src$graph
        initial_path <- file.path(work, "spectral-control.f32")
        seed <- 27L
        cap <- 512 * 1024^2
        built <- massive_spectral_init_stream_cpp(graph$offsets_path,
            graph$indices_path, graph$weights_path, graph$n_vertices,
            initial_path, dims, 50L, seed, 211L, cap, cpu_workers = 2L)
        expect_identical(built$backend_used, "native_cpu_streamed_spectral")
        fit <- function(name, init = NULL) umap(graph, init = init,
            output = file.path(work, paste0(name, ".f32")),
            n_components = dims, chunk_rows = 173L, storage = "resident",
            cpu_update = "synchronized", backend = "cpu",
            n.cores = 2L, memory_limit = cap, seed = seed)
        controlled <- fit("controlled",
            massive_matrix(initial_path, src$n, dims))
        before <- sort(list.files(work))
        automatic <- fit("automatic")
        expect_identical(automatic$parameters$initialization,
            "resident_spectral")
        expect_identical(automatic$source_identity,
            graph$validated_input_identity)
        expect_equal(automatic$resources$resident_spectral_basis_columns,
            dims + 6)
        expect_equal(automatic$resources$resident_spectral_workers, 1L)
        expect_equal(automatic$resources$resident_spectral_product_columns, 1L)
        expect_identical(automatic$resources$resident_spectral_iterations,
            50L)
        expect_gt(automatic$resources$resident_spectral_seconds, 0)
        expect_equal(automatic$resources$resident_spectral_peak_bytes,
            128 * 1024^2 + graph$n_edges * 4 + (src$n + 1) * 8 +
                src$n * (dims + 8) * 8)
        expect_identical(automatic$updates, controlled$updates)
        expect_identical(unname(tools::md5sum(automatic$path)),
            unname(tools::md5sum(controlled$path)))
        expect_identical(sort(list.files(work)),
            sort(c(before, "automatic.f32")))
        layout <- massive_read_rows(automatic, 1L, src$n)
        expect_identical(dim(layout), c(src$n, dims))
        expect_true(all(is.finite(layout)))
    }
})

test_that("resident spectral tiles preserve coordinates across panel widths", {
    root <- tempfile("resident-umap-spectral-tiles-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    for (dims in 2:3) {
        work <- file.path(root, dims)
        src <- resident_umap_fixture(work, dims, n = 33277L)
        graph <- src$graph
        cap <- 128 * 1024^2 + graph$n_edges * 4 + (src$n + 1) * 8 +
            src$n * (dims + 8) * 8
        fit <- function(name, memory_limit, workers) massive_umap_optimize(
            graph, NULL, file.path(work, paste0(name, ".f32")),
            n_epochs = 8L, seed = 27L, memory_limit = memory_limit,
            n.cores = workers, chunk_rows = 1024L, cpu_update = "synchronized",
            resident_graph = TRUE, resident_dimensions = dims)
        serial <- fit("serial", cap, 1L)
        single <- fit("single-column", cap, 2L)
        partial <- fit("partial", cap + src$n * 16, 2L)
        two_pass <- fit("two-passes", cap + src$n * 48, 2L)
        batched <- fit("all-columns", "512MB", test_workers(3L))
        expect_equal(two_pass$resources$resident_spectral_product_columns,
            ceiling((dims + 6L) / 2))
        expect_identical(unname(tools::md5sum(two_pass$path)),
            unname(tools::md5sum(serial$path)))
        expect_equal(partial$resources$resident_spectral_product_columns, 3L)
        expect_identical(unname(tools::md5sum(partial$path)),
            unname(tools::md5sum(serial$path)))
        expect_equal(serial$resources$resident_spectral_workers, 1L)
        expect_equal(single$resources$resident_spectral_workers, 2L)
        expect_equal(single$resources$resident_spectral_product_columns, 1L)
        expect_equal(batched$resources$resident_spectral_workers,
            test_workers(3L))
        expect_equal(batched$resources$resident_spectral_product_columns,
            dims + 6L)
        expect_lte(single$resources$resident_spectral_peak_bytes, cap)
        expect_gt(batched$resources$resident_spectral_reformat_seconds, 0)
        expect_identical(serial$updates, single$updates)
        expect_identical(single$updates, batched$updates)
        sums <- unname(tools::md5sum(c(serial$path, single$path, batched$path)))
        expect_length(unique(sums), 1L)
    }
})

test_that("resident spectral memory is admitted before creating any output", {
    work <- tempfile("resident-umap-spectral-cap-")
    src <- resident_umap_fixture(work, 3L, n = 20000L)
    on.exit(unlink(work, recursive = TRUE))
    graph <- src$graph
    output <- file.path(work, "rejected.f32")
    cap <- 128 * 1024^2 + graph$n_edges * 4 + (src$n + 1) * 8 +
        src$n * 84
    expect_error(umap(graph, output = output, n_components = 3L,
        storage = "resident", cpu_update = "synchronized", backend = "cpu",
        memory_limit = cap), "spectral initialization exceeds RAM budget")
    expect_false(file.exists(output))
    expect_false(file.exists(paste0(output, ".part")))
    expect_error(umap(graph, output = output, storage = "file_backed",
        backend = "cpu", memory_limit = cap), "requires `init`")
})

test_that("resident spectral initialization is bound to checkpoints", {
    root <- tempfile("resident-umap-spectral-restart-")
    src <- resident_umap_fixture(root, 2L, n = 2053L)
    on.exit(unlink(root, recursive = TRUE))
    checkpoint_path <- file.path(root, "resume.f32")
    fit <- function(output, resume = FALSE, init = NULL, checkpoint = TRUE) {
        massive_umap_optimize(src$graph, init, output, n_epochs = 8L,
            memory_limit = "512MB", n.cores = 2L, cpu_update = "synchronized",
            resident_graph = TRUE, resident_dimensions = 2L, resume = resume,
            checkpoint = checkpoint, checkpoint_every = 2L)
    }
    reference <- fit(file.path(root, "reference.f32"), checkpoint = FALSE)
    expect_equal(reference$resources$resident_spectral_product_columns, 8L)
    original <- fastEmbedR:::massive_umap_checkpoint_commit
    simulate_interrupt <- TRUE
    testthat::local_mocked_bindings(
        massive_umap_checkpoint_commit = function(...) {
            original(...)
            if (simulate_interrupt) stop("simulated post-checkpoint stop")
        }, .package = "fastEmbedR")
    expect_error(fit(checkpoint_path), "simulated post-checkpoint stop")
    expect_true(file.exists(paste0(checkpoint_path, ".checkpoint.rds")))
    simulate_interrupt <- FALSE
    expect_error(fit(checkpoint_path, resume = TRUE, init = src$initial),
        "[Cc]heckpoint")
    resumed <- fit(checkpoint_path, resume = TRUE)
    expect_equal(resumed$parameters$resumed_from_epoch, 2L)
    expect_equal(resumed$resources$resident_spectral_iterations, 0L)
    expect_identical(resumed$updates, reference$updates)
    expect_identical(unname(tools::md5sum(resumed$path)),
        unname(tools::md5sum(reference$path)))
})

test_that("both resident encodings share exact tiled CPU UMAP coordinates", {
    root <- tempfile("resident-umap-width-parity-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    for (dims in 2:3) {
        fit <- function(bits) {
            folder <- file.path(root, paste(dims, bits))
            src <- resident_umap_fixture(folder, dims, 2053L, bits)
            massive_umap_optimize(src$graph, NULL,
                file.path(folder, "fit.f32"), n_epochs = 8L, seed = 27L,
                memory_limit = "512MB", n.cores = 2L,
                cpu_update = "synchronized", resident_graph = TRUE,
                resident_dimensions = dims)
        }
        narrow <- fit(32L)
        wide <- fit(64L)
        expect_equal(narrow$resources$resident_vertex_id_bits, 32L)
        expect_equal(wide$resources$resident_vertex_id_bits, 32L)
        expect_equal(wide$resources$resident_spectral_workers, 2L)
        expect_equal(wide$resources$resident_spectral_product_columns,
            dims + 6L)
        expect_identical(narrow$updates, wide$updates)
        expect_identical(unname(tools::md5sum(narrow$path)),
            unname(tools::md5sum(wide$path)))
    }
})

test_that("native resident UMAP admits a wide CSR shape before RAM check", {
    skip_if_not(Sys.info()[["sysname"]] == "Linux")
    root <- tempfile("resident-umap-wide-admission-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    n <- 2^32 + 5
    offsets <- file.path(root, "fuzzy.offsets.u64")
    indices <- file.path(root, "fuzzy.indices.u64")
    weights <- file.path(root, "fuzzy.weights.f32")
    path <- file.path(root, "output.f32")
    # Only the first and last offsets are accessed before RAM admission.
    stream <- file(offsets, "wb")
    seek(stream, where = n * 8, rw = "write")
    writeBin(c(2L, 0L), stream, size = 4L, endian = "little")
    close(stream)
    writeBin(c(5L, 1L, 1L, 0L), indices, size = 4L, endian = "little")
    writeBin(c(.75, .75), weights, size = 4L, endian = "little")
    expect_equal(file.size(offsets), (n + 1) * 8)
    expect_silent(massive_umap_validate_resident(
        list(n_vertices = n, indices_path = indices),
        "cpu", "synchronized", "memory"))
    expect_error(massive_umap_optimize_cpp(offsets, indices, weights, n,
        "", "spectral", 2L, path, 8L, 5L, 1, .1, 1, 27L, 8192L,
        1024^3, n_threads = 2L, cpu_update = "synchronized",
        resident_graph = TRUE), "Resident UMAP graph exceeds RAM budget")
    expect_false(file.exists(path))
})

test_that("synchronized UMAP limits vector steps in any orientation", {
    root <- tempfile("resident-umap-vector-step-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    for (dims in 2:3) {
        src <- resident_umap_fixture(file.path(root, dims), dims)
        rotation <- diag(dims)
        angle <- 0.340339204
        rotation[1:2, 1:2] <- matrix(
            c(cos(angle), sin(angle), -sin(angle), cos(angle)), 2L)
        initial <- matrix(sin(seq_len(src$n * dims) * .241) / 100,
            src$n, dims)
        fit <- function(label, positions) {
            path <- file.path(root, paste0(label, dims, ".f32"))
            writeBin(as.vector(t(positions)), path, size = 4L,
                endian = "little")
            result <- massive_umap_optimize(src$graph,
                init = massive_matrix(path, src$n, dims),
                output = paste0(path, ".layout.f32"), backend = "cpu",
                resident_graph = TRUE, cpu_update = "synchronized",
                n_epochs = 2L, seed = 27L, n.cores = 2L,
                memory_limit = "512MB")
            expect_identical(result$parameters$synchronized_clipping,
                "l2_interaction_and_epoch")
            massive_read_rows(result, 1L, src$n)
        }
        matched <- fit("unrotated", initial)
        rotated <- fit("rotated", initial %*% rotation)
        expect_lt(max(abs(matched %*% rotation - rotated)), 2e-5)
        moves <- sqrt(rowSums((matched - initial)^2))
        expect_lte(max(moves), 16.00001)
        expect_gt(max(moves), 15.99)
    }
})


test_that("synchronized UMAP supports tiny positive graph weights", {
    root <- tempfile("resident-umap-relative-weights-")
    src <- resident_umap_fixture(root, 2L)
    on.exit(unlink(root, recursive = TRUE))
    fit <- function(graph, name, resident) massive_umap_optimize(graph,
        src$initial, file.path(root, paste0(name, ".f32")),
        n_epochs = 8L, memory_limit = "512MB", n.cores = 2L,
        cpu_update = "synchronized", resident_graph = resident)
    original <- fit(src$graph, "original", TRUE)
    weights <- src$graph$weights_path
    input <- readBin(weights, "double", n = src$graph$n_edges, size = 4L,
        endian = "little")
    writeBin(input / 2^24, weights, size = 4L, endian = "little")
    tiny <- massive_csr_graph(src$prefix, src$n)
    tiny$symmetrized <- TRUE
    tiny$weight_method <- "umap_fuzzy_union"
    resident <- fit(tiny, "resident", TRUE)
    streamed <- fit(tiny, "streamed", FALSE)
    expect_identical(resident$updates, original$updates)
    expect_identical(streamed$updates, original$updates)
    expect_length(unique(unname(tools::md5sum(
        c(original$path, resident$path, streamed$path)))), 1L)
})

test_that("resident phase updates are reproducible across workers", {
    root <- tempfile("resident-umap-phases-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    for (dims in 2:3) {
        src <- resident_umap_fixture(file.path(root, dims), dims, n = 12403L)
        fit <- function(cores, resident = TRUE) massive_umap_optimize(
            src$graph, src$initial, tempfile(tmpdir = root, fileext = ".f32"),
            n_epochs = 11L, seed = 27L, memory_limit = "512MB",
            n.cores = cores, cpu_update = "synchronized",
            resident_graph = resident)
        control <- fit(2L, FALSE)
        serial <- fit(1L)
        parallel <- fit(test_workers(3L))
        expect_identical(control$resources$synchronized_phases, 1L)
        expect_identical(parallel$resources$synchronized_phases, 4L)
        expect_identical(parallel$parameters$synchronized_clipping,
            "l2_interaction_and_tapered_phase")
        expect_identical(control$parameters$synchronized_clipping,
            "l2_tapered_total")
        expect_identical(serial$updates, control$updates)
        expect_identical(parallel$updates, control$updates)
        expect_identical(unname(tools::md5sum(parallel$path)),
            unname(tools::md5sum(serial$path)))
        expect_false(identical(unname(tools::md5sum(control$path)),
            unname(tools::md5sum(serial$path))))
    }
})

test_that("rotating striped UMAP preserves the seeded draw schedule", {
    root <- tempfile("resident-umap-rotate-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    for (dims in 2:3) {
        src <- resident_umap_fixture(file.path(root, dims), dims, 4259L)
        initial <- massive_read_rows(src$initial, 1L, src$n)
        rotate <- function(x) {
            x[, 1:2] <- cbind(x[, 2L], -x[, 1L])
            x
        }
        fit <- function(x, seed) {
            path <- tempfile(tmpdir = root, fileext = ".f32")
            writeBin(as.vector(t(x)), path, size = 4L, endian = "little")
            result <- massive_umap_optimize(src$graph,
                massive_matrix(path, src$n, dims), paste0(path, ".fit.f32"),
                n_epochs = 2L, n.cores = 2L, seed = seed,
                cpu_update = "synchronized", resident_graph = TRUE,
                memory_limit = "512MB")
            # Only unit edges are due once. Each draws four negatives,
            # including four self-draws at seed 27 and three at seed 42.
            expect_equal(result$updates$positive_updates, 4256)
            expect_equal(result$updates$negative_updates,
                4256 * 4 - if (seed == 27L) 4 else 3)
            massive_read_rows(result, 1L, src$n)
        }
        for (seed in c(27L, 42L)) {
            layout <- fit(initial, seed)
            expect_identical(fit(rotate(initial), seed), rotate(layout))
            # Each active leaf has one due pair and moves in one phase only.
            movement <- sqrt(rowSums((layout - initial)^2))
            expect_equal(max(head(movement, -2L)), 2, tolerance = 1e-6)
            expect_lte(max(movement), 8.00001)
        }
    }
})

test_that("resident phase limits decrease at each completed epoch", {
    root <- tempfile("resident-umap-limits-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    for (dims in 2:3) {
        src <- resident_umap_fixture(file.path(root, dims), dims, 4259L)
        previous <- massive_read_rows(src$initial, 1L, src$n)
        steps <- numeric()
        snapshot <- function(epoch, path, positive, negative) {
            y <- readBin(path, "double", src$n * dims, size = 4L,
                endian = "little")
            current <- matrix(y, ncol = dims, byrow = TRUE)
            moved <- sqrt(rowSums((current - previous)^2))
            # These leaves have no eligible chain edges. They can move
            # only in the phase that visits their pair with the hub.
            leaves <- seq.int(2L, src$n - 2L, 5L)
            steps[epoch] <<- max(moved[leaves])
            previous <<- current
        }
        g <- src$graph
        fit <- massive_umap_optimize_cpp(g$offsets_path, g$indices_path,
            g$weights_path, src$n, src$initial$path, "f32", dims,
            tempfile(tmpdir = root), 4L, 5L, 1, .1, 1, 27L, 8192L,
            512 * 2^20, checkpoint_every = 1L,
            checkpoint_callback = snapshot, n_threads = 2L,
            cpu_update = "synchronized", resident_graph = TRUE)
        expect_identical(fit$synchronized_phases, 4L)
        expect_equal(steps, c(0, 3, 2, 1), tolerance = 1e-6)
    }
})

test_that("partial CPU stripes retain every scheduled interaction", {
    root <- tempfile("resident-umap-partial-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    for (n in c(1024L, 1025L, 2048L, 2049L, 3072L, 3073L)) {
        src <- resident_umap_fixture(file.path(root, n), 2L, n)
        fit <- function(resident) massive_umap_optimize(
            src$graph, src$initial, tempfile(tmpdir = root, fileext = ".f32"),
            n_epochs = 5L, seed = 27L, memory_limit = "512MB",
            n.cores = test_workers(3L), cpu_update = "synchronized",
            resident_graph = resident)
        result <- fit(TRUE)
        expect_identical(result$resources$synchronized_phases,
            1L + (n - 1L) %/% 1024L)
        expect_identical(result$updates, fit(FALSE)$updates)
    }
})

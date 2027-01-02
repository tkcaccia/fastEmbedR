metal_compact_budget_fixture <- function(directory) {
    # Exercise automatic caching with a similar number of edges.
    rows <- 131072L
    group <- 256L
    degree <- group - 1L
    prefix <- file.path(directory, "fuzzy")
    offsets <- as.integer(seq.int(0L, rows) * degree)
    writeBin(as.integer(rbind(offsets, 0L)),
        paste0(prefix, ".offsets.u64"), endian = "little")
    indices <- file(paste0(prefix, ".indices.u32"), "wb")
    weights <- file(paste0(prefix, ".weights.f32"), "wb")
    on.exit(close(indices))
    on.exit(close(weights), add = TRUE)
    diagonal <- seq.int(1L, group * group, by = group + 1L)
    block <- rep(seq_len(group), times = group)[-diagonal]
    head <- rep(seq_len(group), each = degree)
    for (first in seq.int(0L, rows - group, by = group)) {
        marker <- if (first == 0L) 1:2 else
            if (first == rows - group) c(group - 1L, group) else integer()
        # Keep a disconnected marker pair at each end of the large graph.
        values <- as.numeric((head %in% marker) == (block %in% marker))
        writeBin(as.integer(block + first), indices, endian = "little")
        writeBin(values, weights, size = 4L, endian = "little")
    }
    invisible(rows)
}

metal_compact_budget_probe <- function() {
    Rcpp::cppFunction(includes = c("#include <algorithm>",
        "#include <mach/mach.h>"), code = "
        double test_mach_memory() {
            task_vm_info_data_t info{};
            mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
            if (task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS
                || count < TASK_VM_INFO_REV1_COUNT)
                Rcpp::stop(\"Cannot measure test process memory.\");
            return std::max(info.resident_size, info.phys_footprint);
        }", env = environment())
    test_mach_memory
}

test_that("file-backed Metal UMAP streams edges within its memory budget", {
    skip_if(Sys.info()[["sysname"]] != "Darwin")
    skip_if_not(embedding_metal_available_cpp())
    live_memory <- metal_compact_budget_probe()
    directory <- tempfile("metal-umap-compact-cap-")
    dir.create(directory)
    on.exit(unlink(directory, recursive = TRUE), add = TRUE)
    rows <- metal_compact_budget_fixture(directory)
    prefix <- file.path(directory, "fuzzy")
    graph <- massive_csr_graph(prefix, rows)
    saveRDS(list(version = 1L, method = "umap_fuzzy_union",
        n_vertices = graph$n_vertices, n_edges = graph$n_edges,
        max_degree = graph$max_degree, source_k = graph$max_degree,
        hashes = massive_graph_hash(graph$file_identity)),
        paste0(prefix, ".fuzzy.rds"))
    graph <- massive_fuzzy_graph(prefix, rows)
    start <- file.path(directory, "start.f32")
    marker <- c(1L, 2L, rows - 1L, rows)
    initial <- matrix(0, nrow = rows, ncol = 2L)
    initial[marker, 1L] <- c(-0.1, 0.1, -0.1, 0.1)
    writeBin(as.numeric(t(initial)), start, size = 4L, endian = "little")
    init <- massive_matrix(start, rows, 2L)
    # Warm the same native path before sampling the process baseline.
    control <- massive_umap_optimize(graph, init,
        file.path(directory, "full.f32"), backend = "metal", n_epochs = 2L,
        negative_sample_rate = 0L, learning_rate = 0.005,
        memory_limit = live_memory() + 1024^3)
    expect_identical(control$optimizer, "metal_cached_compact_sgd")
    expect_equal(control$optimizer_work$cached_edges,
        control$optimizer_work$active_edges)
    # Two end groups each omit both directions between two markers
    # and the other vertices in their group.
    expect_equal(control$optimizer_work$active_edges,
        graph$n_edges - 8 * (graph$max_degree - 1))
    expect_equal(control$optimizer_work$epochs_dispatched, 1L)
    invisible(gc())
    live <- control$resources$metal_live_process_bytes
    expect_gt(live, 0)
    cap <- live_memory() + 300 * 1024^2
    adaptive <- massive_umap_optimize(graph, init,
        file.path(directory, "partial.f32"), backend = "metal", n_epochs = 2L,
        negative_sample_rate = 0L, learning_rate = 0.005, memory_limit = cap)
    expect_identical(adaptive$optimizer, "metal_cached_compact_sgd")
    work <- adaptive$optimizer_work
    expect_equal(work$active_edges, control$optimizer_work$active_edges)
    expect_equal(work$epochs_dispatched, 1L)
    expect_gt(work$coordinates_changed, 0)
    expect_gt(work$cached_edges, 0)
    expect_lt(work$cached_edges, graph$n_edges)
    expect_true(work$packed_scratch_bytes > 0 ||
        work$csr_tail_edges_per_epoch > 0)
    expect_equal(work$cached_edges + work$packed_scratch_bytes / 12 +
        work$csr_tail_edges_per_epoch, work$active_edges)
    resources <- adaptive$resources
    expect_gt(resources$metal_live_process_bytes, 0)
    owned <- resources$observed_metal_owned_buffer_peak_bytes
    expect_lte(owned, resources$metal_additional_buffer_budget_bytes)
    expect_lte(resources$metal_live_process_bytes + owned, cap)
    expect_lte(resources$estimated_peak_ram_bytes, cap)
    found <- massive_read_rows(adaptive, 1L, rows)
    expect_true(all(is.finite(found)))
    fixed_start <- trunc(initial[marker, 1L] * 65536) / 65536
    expect_true(all(abs(found[marker, 1L]) < abs(fixed_start)))
    expect_true(all(found[-marker, ] == 0))
    reference <- massive_read_rows(control, 1L, rows)
    expect_equal(dim(found), dim(reference))
    # In-place atomics may change update order between graph schedules.
    expect_lt(max(abs(found - reference)), 8 / 65536)

    available <- 300 * 1024^2
    auto <- with_mocked_bindings(
        massive_umap_optimize(graph, init, file.path(directory, "auto.f32"),
            backend = "metal", n_epochs = 2L, negative_sample_rate = 0L,
            learning_rate = 0.005, memory_limit = "available"),
        massive_available_ram_bytes = function() available,
        .package = "fastEmbedR")
    expect_identical(auto$optimizer, "metal_cached_compact_sgd")
    expect_equal(auto$optimizer_work$active_edges, work$active_edges)
    expect_lte(auto$resources$observed_metal_owned_buffer_peak_bytes,
        available)
})

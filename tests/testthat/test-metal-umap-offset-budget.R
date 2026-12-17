test_that("Metal UMAP admits the requested CSR offset window", {
    local_mocked_bindings(massive_available_ram_bytes = function() 32e9,
        .package = "fastEmbedR")
    large <- list(n_vertices = 1e9, n_edges = 30e9, max_degree = 1000000L,
        index_dtype = "uint64")
    plan <- function(rows, memory_limit = "25GB", graph = large) {
        massive_umap_plan_layout(graph, list(ncol = 3L),
            list(chunk_rows = rows), memory_limit, "metal", "mmap", "sgd")
    }
    usage <- function(...) plan(...)$peak_ram_estimate
    base <- usage(8192L)
    expect_equal(base, 24244394752)
    expect_equal(usage(8193L) - base, 8)
    expect_equal(usage(50000000L) - base, 399934464)
    cap <- base + 2e8
    expect_equal(usage(8192L, cap), base)
    expect_error(usage(50000000L, cap), "exceeds `memory_limit`", fixed = TRUE)

    small <- list(n_vertices = 8500, n_edges = 255000, max_degree = 30L,
        index_dtype = "uint32")
    expect_equal(usage(50000000L, graph = small) -
        usage(8192L, graph = small), 2464)
    small$n_vertices <- 8000
    small$n_edges <- 240000
    expect_equal(usage(50000000L, graph = small), usage(8192L, graph = small))
})

test_that("native Metal UMAP includes offset bytes before visiting edges", {
    skip_if(.Platform$endian != "little")
    work <- tempfile("metal-offset-admission-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    rows <- 10000L
    offsets <- file.path(work, "offsets.u64")
    indices <- file.path(work, "indices.u32")
    weights <- file.path(work, "weights.f32")
    init <- file.path(work, "init.f32")
    # An invalid weight distinguishes budget rejection from any graph scan.
    writeBin(c(integer(2L * rows), 1L, 0L), offsets, endian = "little")
    writeBin(1L, indices, endian = "little")
    writeBin(-1, weights, size = 4L, endian = "little")
    writeBin(numeric(3L * rows), init, size = 4L, endian = "little")
    graph <- list(n_vertices = rows, n_edges = 1, max_degree = 1L,
        index_dtype = "uint32")
    bytes <- massive_umap_metal_workspace(graph, list(ncol = 3L),
        8192L * 3L * 4L, 1L)$total
    fit <- function(chunk_rows) massive_umap_optimize_metal_cpp(
        offsets, indices, weights, rows, init, "f32", 3L,
        file.path(work, "fit.f32"), 2L, 5L, 1, 0.1, 1, 4L, chunk_rows,
        1L, bytes + 4, layout_storage = "mmap")
    expect_error(fit(8192L), "CSR graph has invalid targets or weights",
        fixed = TRUE)
    expect_error(fit(8193L), "Metal UMAP layout exceeds the shared-memory",
        fixed = TRUE)
    expect_false(file.exists(file.path(work, "fit.f32")))
})

test_that("2D Metal planning separates available RAM from the process cap", {
    local_mocked_bindings(massive_available_ram_bytes = function() 10e9,
        .package = "fastEmbedR")
    graph <- list(n_vertices = 1e9, n_edges = 30e9, max_degree = 30L,
        index_dtype = "uint32")
    plan <- function(limit) massive_umap_plan_layout(
        graph, list(ncol = 2L), list(chunk_rows = 8192L), limit,
        "metal", "memory", "sgd")
    auto <- plan("available")
    expect_equal(auto$limit, 10e9)
    expect_equal(auto$metal_process_limit, 0)
    limited <- plan(12e9)
    expect_equal(limited$limit, 10e9)
    expect_equal(limited$metal_process_limit, 12e9)
    expect_equal(plan(9e9)$limit, 9e9)
})

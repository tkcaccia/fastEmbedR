test_that("UMAP memberships preserve the input ID width across restart", {
    work <- tempfile("umap-wide-membership-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE))
    rows <- 29
    width <- 3L
    ids <- as.integer((rep(seq_len(rows) - 1, each = width) +
        rep(seq_len(width), rows)) %% rows + 1)
    vals <- rep(c(0.25, 1.25, 3.5), rows)
    narrow <- file.path(work, "narrow")
    wide <- file.path(work, "wide")
    writeBin(ids, paste0(narrow, ".indices.u32"), size = 4L,
        endian = "little")
    writeBin(as.vector(rbind(ids, 0L)), paste0(wide, ".indices.u64"),
        size = 4L, endian = "little")
    for (prefix in c(narrow, wide)) {
        writeBin(vals, paste0(prefix, ".distances.f32"), size = 4L,
            endian = "little")
    }
    expected <- massive_umap_memberships(
        massive_knn_graph(narrow, rows, width), n.cores = 1L)
    graph <- massive_knn_graph(wide, rows, width)
    # A later narrow sibling must not replace the graph's validated IDs.
    expect_true(file.copy(paste0(narrow, ".indices.u32"),
        paste0(wide, ".indices.u32")))
    write <- fastEmbedR:::massive_checkpoint_write
    armed <- TRUE
    testthat::local_mocked_bindings(massive_checkpoint_write =
        function(state, path) {
            write(state, path)
            if (armed && identical(state$stage, "write") &&
                identical(state$completed_rows, rows)) {
                armed <<- FALSE
                stop("interrupted after membership commit")
            }
        }, .package = "fastEmbedR")
    expect_error(massive_umap_memberships(graph, checkpoint = TRUE,
        checkpoint_every = 1L, n.cores = 2L), "membership commit")
    observed <- massive_umap_memberships(graph, checkpoint = TRUE,
        resume = TRUE, checkpoint_every = 1L, n.cores = 2L)
    expect_identical(observed$index_dtype, "uint64")
    expect_identical(observed$indices_path, graph$indices_path)
    expect_false(file.exists(paste0(observed$values_path, ".checkpoint.rds")))
    expect_identical(readBin(observed$values_path, raw(), n = rows * width * 4),
        readBin(expected$values_path, raw(), n = rows * width * 4))
})

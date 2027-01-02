test_that("graph ID widths and edge offsets scale independently", {
    prefix <- tempfile("graph-counts-")
    rows <- c(2^31, 2^32 - 1, 2^32, 1e10, 2^34 + 17)
    widths <- c(32, 32, 64, 64, 64)
    for (i in seq_along(rows)) {
        n <- rows[i]
        paths <- massive_external_graph_paths(prefix, n, "distance")
        expect_true(endsWith(paths[1L], paste0(".indices.u", widths[i])))
        storage <- massive_graph_storage_cpp(n, 30L)
        expect_identical(storage$n_edges, 30 * n)
        # The distance file keeps four bytes per edge at both ID widths.
        expect_identical(storage$file_bytes, 120 * n)
        expect_identical(storage$last_row_offset_bytes, 120 * (n - 1))
    }
    expect_error(massive_tsne_direct_ids(prefix, 1e10, 30L, 30, "uint32"),
        "exceed the stored width")
    too_many <- floor((2^53 - 1) / 30) + 1
    expect_error(massive_knn_graph(prefix, too_many, 30L),
        "edge count exceeds exact R numeric range")
})

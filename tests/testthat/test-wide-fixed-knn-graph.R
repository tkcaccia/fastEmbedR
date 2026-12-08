write_fixed_graph_ids <- function(path, ids, width) {
    words <- floor(outer(256^(seq_len(width) - 1L), ids,
        function(place, value) value / place))
    writeBin(as.raw(words %% 256), path)
}

test_that("fixed graph import and previews preserve uint64 storage", {
    prefix <- tempfile("fixed-graph-u64-")
    index <- paste0(prefix, ".indices.u64")
    values <- paste0(prefix, ".distances.f32")
    on.exit(unlink(c(index, values)), add = TRUE)
    ids <- c(2, 3, 1, 3, 1, 2)
    write_fixed_graph_ids(index, ids, 8L)
    writeBin(seq_along(ids) / 2, values, size = 4L, endian = "little")
    graph <- massive_knn_graph(prefix, 3L, 2L)
    expect_true(graph$validated)
    expect_identical(graph$storage, "wide_fixed_knn")
    expect_identical(graph$index_dtype, "uint64")
    expect_identical(graph$indices_file_bytes, 48)
    expect_identical(graph$values_file_bytes, 24)
    expect_equal(graph$last_row_offset_bytes, 32)
    expect_identical(massive_read_graph_edges(graph, 1L, 3L),
        list(from = rep(as.double(1:3), each = 2L), to = ids,
            distance = seq_along(ids) / 2))
    plan <- massive_graph_partitions(graph, max_bytes = 48)
    expect_identical(plan$rows_per_partition, 1)
    expect_identical(massive_read_graph_partition(plan, 3L)$to, c(1, 2))
    expect_error(massive_graph_partitions(graph, max_bytes = 47),
        "fit one row")
    ids[2L] <- ids[1L]
    write_fixed_graph_ids(index, ids, 8L)
    expect_error(massive_knn_graph(prefix, 3L, 2L), "duplicate")
    ids[2L] <- 1
    write_fixed_graph_ids(index, ids, 8L)
    expect_error(massive_knn_graph(prefix, 3L, 2L), "self edges")
})

test_that("fixed graph readers keep high rows and IDs exact", {
    skip_if_not(Sys.info()[["sysname"]] == "Linux")
    prefix <- tempfile("wide-fixed-graph-")
    values <- paste0(prefix, ".distances.f32")
    on.exit(unlink(paste0(prefix,
        c(".indices.u32", ".indices.u64", ".distances.f32"))), add = TRUE)
    for (width in c(4L, 8L)) {
        start <- if (width == 4L) 2^31 + 1 else 2^32 + 1
        n <- start + 1
        want <- c(n, start)
        index <- paste0(prefix, if (width == 4L) ".indices.u32" else
            ".indices.u64")
        file <- file(index, "wb")
        seek(file, where = (start - 1) * width, rw = "write")
        write_fixed_graph_ids(file, want, width)
        close(file)
        file <- file(values, "wb")
        seek(file, where = (start - 1) * 4, rw = "write")
        writeBin(c(1, 2), file, size = 4L, endian = "little")
        close(file)
        for (access in c("stream", "mmap")) {
            got <- massive_read_graph_edges_cpp(index, values, n, 1L,
                access, start, 2L, 48, "distance")
            expect_identical(got,
                list(from = start + 0:1, to = want, distance = c(1, 2)))
        }
        expect_error(massive_read_graph_edges_cpp(index, values, n, 1L,
            "stream", start, 2L, 47, "distance"), "byte limit")
    }
})

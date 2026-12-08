test_that("bounded file-backed KNN reads preserve wide IDs and offsets", {
    skip_if_not_installed("faissR")
    skip_on_os("windows")
    paths <- c(tempfile(fileext = ".indices.u32"),
        tempfile(fileext = ".indices.u64"), tempfile(fileext = ".f32"))
    on.exit(unlink(paths), add = TRUE)
    first <- 2^32 + 1
    write_row <- function(path, width, write_values) {
        file <- file(path, "wb")
        on.exit(close(file))
        seek(file, (first - 1) * width, rw = "write")
        write_values(file)
    }
    write_row(paths[1L], 4, function(con) {
        writeBin(as.raw(c(0, 0, 0, 128)), con)
    })
    write_row(paths[2L], 8, function(con) {
        writeBin(as.raw(c(7, 0, 0, 0, 1, 0, 0, 0)), con)
    })
    write_row(paths[3L], 4, function(con) {
        writeBin(2.5, con, size = 4L, endian = "little")
    })
    read_one <- function(index_path, references, cap) {
        massive_read_knn_rows_cpp(index_path, paths[3L], first,
            1L, references, first, 1L, cap)
    }
    expect_identical(read_one(paths[1L], 2^32 - 1, 24),
        list(indices = matrix(2^31), distances = matrix(2.5)))
    expect_identical(read_one(paths[2L], 2^32 + 7, 28),
        list(indices = matrix(2^32 + 7), distances = matrix(2.5)))
    expect_error(read_one(paths[2L], 2^32 + 7, 27), "byte limit")
    expect_error(read_one(paths[2L], 2^32 + 6, 28), "invalid values")
    expect_error(read_one(paths[1L], 2^32, 28), "range or dimensions")
})

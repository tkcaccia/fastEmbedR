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

test_that("wide file-backed precompute selects faissR sharded CUDA", {
    skip_on_os("windows")
    withr::local_options(fastEmbedR.cuda_knn_method = "auto")
    choose <- faissr_knn_select_cpp
    local_mocked_bindings(
        embedding_cuda_available_cpp = function() TRUE,
        massive_available_ram_bytes = function() 32 * 2^30,
        faissr_knn_select_cpp = function(request) {
            expect_identical(request$cuda_method, "auto")
            request$cuda_free_bytes <- 16 * 2^30
            choose(request)
        },
        precompute_knn_file_cagra_sharded = function(data, k, output,
                selection, audit_rows, devices, checkpoint) {
            expect_null(devices)
            expect_false(checkpoint)
            expect_equal(k, 30L)
            selection
        },
        massive_full_knn_graph = function(...) stop("unexpected fallback"),
        .package = "fastEmbedR")
    for (rows in c(3e9, 2^32 + 1)) {
        path <- tempfile(fileext = ".f32")
        on.exit(unlink(path), add = TRUE)
        stream <- file(path, "wb")
        seek(stream, where = 12 * rows - 1, rw = "write")
        writeBin(as.raw(0L), stream)
        close(stream)
        data <- massive_matrix(path, rows, 3L)
        result <- precompute_knn(data, k = 30L, backend = "cuda",
            storage = "file_backed", output = tempfile(),
            memory_limit = list(ram = "32GB", vram = "16GB"))
        expect_identical(result$reason, "wide_rows_bounded_cuda_cagra")
        expect_identical(result$resources$builder, "nn_descent")
        expect_equal(result$resources$output_bytes,
            rows * 30 * if (rows < 2^32) 8 else 12)
    }
})

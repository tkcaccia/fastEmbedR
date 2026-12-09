test_that("PCA infers storage mode from a file-backed input", {
    skip_if(!length(find.package("float", quiet = TRUE)))
    x <- matrix(seq_len(60L) / 13, nrow = 15L, ncol = 4L)
    path <- tempfile(fileext = ".f32")
    on.exit(unlink(path), add = TRUE)
    writeBin(as.vector(t(x)), path, size = 4L,
        endian = "little")
    source <- massive_matrix(path, nrow(x), ncol(x))
    fit <- pca(source, ncomp = 2L, backend = "cpu",
        memory_limit = "1GB")
    expect_identical(fit$massive_auto, "in_memory")
    expect_equal(dim(fit$scores), c(nrow(x), 2L))
    expect_error(pca(source, ncomp = 2L, backend = "cpu",
        massive = "off"), "file-backed input")
})

test_that("Resident materialization rejects dimensions before narrowing", {
    for (dimensions in list(c(2^31, 2), c(2, 2^31))) {
        source <- fastEmbedR:::massive_synthetic_matrix(
            dimensions[[1L]], dimensions[[2L]])
        expect_error(fastEmbedR:::massive_auto_materialize(source),
            "Use file-backed storage")
    }
})

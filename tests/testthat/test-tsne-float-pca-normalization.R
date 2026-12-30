test_that("full-width float32 PCA normalization matches column selection", {
    skip_if_not_installed("float")
    x <- matrix(sin(seq_len(513L * 3L)), 513L)
    colnames(x) <- paste0("PC", 1:3)
    for (data in list(x, x * 0)) {
        for (width in 1:3) {
            scores <- float::fl(data[, seq_len(width), drop = FALSE])
            original <- serialize(scores, NULL)
            extra <- float::fl(cbind(data, ignored = 50))
            actual <- normalize_opentsne_pca_scores(scores, width)
            reference <- normalize_opentsne_pca_scores(extra, width)
            expect_s4_class(actual, "float32")
            expect_identical(actual, reference)
            centered <- float::sweep(scores, 2L, float::colMeans(scores),
                check.margin = FALSE)
            squares <- float::dbl(float::colMeans(centered * centered))
            scale <- sqrt(max(squares * nrow(data) / (nrow(data) - 1L)))
            if (scale > 0) centered <- centered * float::fl(1e-4 / scale)
            expect_identical(actual, centered)
            expect_identical(serialize(scores, NULL), original)
        }
    }
})

test_that("native PCA scaling handles one row and rejects invalid widths", {
    skip_if_not_installed("float")
    x <- float::fl(matrix(c(4, -7, 3), 1L))
    expect_identical(normalize_opentsne_pca_scores(x, 2L),
        float::fl(matrix(0, 1L, 2L)))
    for (width in c(0L, 4L, NA_integer_)) {
        expect_error(normalize_opentsne_pca_scores(x, width),
            "component count")
    }
    expect_error(tsne_scale_pca_cpp(matrix(0, 2L, 2L), 2L),
        "float32 PCA scores")
})

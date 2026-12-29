test_that("compact matrix t-SNE repairs computed and supplied host neighbors", {
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    x <- rbind(matrix(0, 34L, 2L), cbind(seq_len(66L), 1))
    init <- matrix(sin(seq_len(200L)) / 100, ncol = 2L)
    original <- precompute_knn(x, k = 35L, backend = "cpu", n.cores = 1L)
    fit <- function(...) tsne(x, perplexity = 30, Y_init = init,
        early_exaggeration_iter = 1L, n_iter = 1L, keep_knn = TRUE,
        backend = "cpu", n.cores = 1L, ...)
    computed <- fit()
    supplied <- fit(nn = original)
    for (result in list(computed, supplied)) {
        expect_identical(result$parameters$neighbor_repair$slots, 2L)
        expect_equal(result$parameters$neighbor_repair$changed_rows, 34L)
        expect_equal(result$knn$indices[1L, 29:30], c(35L, 36L))
        expect_identical(result$knn$neighbor_repair,
            result$parameters$neighbor_repair)
    }
    expect_identical(supplied$knn$indices[, 1:28], original$indices[, 1:28])
    expect_true(all(original$indices[1:34, 1:30] <= 34L))
    expect_null(original$neighbor_repair)
    expect_null(fit(nn = original, affinity_k = 31L)$parameters$neighbor_repair)
    expect_null(fit(nn = original,
        standardize = TRUE)$parameters$neighbor_repair)
    external <- tsne(original, perplexity = 30, Y_init = init,
        early_exaggeration_iter = 1L, n_iter = 1L, backend = "cpu",
        n.cores = 1L)
    expect_null(external$parameters$knn_input_provenance$neighbor_repair)
    expect_false(isTRUE(all.equal(as.numeric(supplied$layout),
        as.numeric(external$layout), tolerance = 1e-8)))
})

test_that("t-SNE accounts for repairs after selecting a graph prefix", {
    skip_if_not(is.function(get0("faissr_duplicate_graph_repairs",
        envir = asNamespace("faissR"), inherits = FALSE)))
    x <- rbind(matrix(0, 34L, 2L), cbind(seq_len(66L), 1))
    nn <- precompute_knn(x, k = 32L, backend = "cpu", n.cores = 1L)
    fixed <- repair_embedding_neighbors(x, nn, slots = 2L, n.cores = 1L)
    init <- matrix(sin(seq_len(200L)) / 100, ncol = 2L)
    fit <- function(data, nn = NULL, p = 30L) {
        tsne(data, nn = nn, perplexity = p, Y_init = init, backend = "cpu",
            early_exaggeration_iter = 1L, n_iter = 2L, n.cores = 1L,
            keep_knn = TRUE)
    }
    restored <- fit(x, fixed)
    control <- fit(x, nn)
    expect_identical(restored$knn, control$knn)
    expect_identical(as.numeric(restored$layout), as.numeric(control$layout))
    expect_equal(restored$knn$indices[1L, 29:30], c(35L, 36L))
    graph <- fit(fixed)
    expect_null(graph$parameters$knn_input_provenance$neighbor_repair)
    expect_null(graph$knn$neighbor_repair)
    expect_identical(graph$knn$indices, nn$indices[, 1:30])
    expect_identical(fixed$neighbor_repair$slots, 2L)
    attr(fixed, "neighbor_repair") <- fixed$neighbor_repair
    fixed$neighbor_repair <- NULL
    for (z in list(fit(x, fixed, 31L), fit(fixed, p = 31L))) {
        expect_equal(z$knn$indices[1L, 31L], 35L)
        expect_identical(z$knn$neighbor_repair$slots, 1L)
        expect_identical(z$parameters$knn_input_provenance$neighbor_repair,
            z$knn$neighbor_repair)
    }
    attr(fixed, "neighbor_repair")$slots <- 0L
    expect_error(fit(x, fixed), "Invalid neighbor repair metadata")
    expect_error(fit(fixed), "Invalid neighbor repair metadata")
})

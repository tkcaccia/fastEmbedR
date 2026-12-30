test_that("resident t-SNE selects the KNN range after one input scan", {
    original <- fastEmbedR:::coerce_knn_input
    count <- 0L
    testthat::local_mocked_bindings(coerce_knn_input = function(...) {
        count <<- count + 1L
        original(...)
    }, .package = "fastEmbedR")
    n <- 101L
    ids <- outer(seq_len(n) - 1L, 1:30, function(i, j) (i + j) %% n + 1L)
    knn <- list(indices = ids, distances = matrix(1, n, 30L))
    host <- fastEmbedR:::resolve_host_tsne_knn(
        knn, NULL, 30L, 30, "cpu")
    expect_identical(count, 1L)
    expect_identical(host$knn$indices, ids)
    prep <- prepare_tsne_knn(knn, n_neighbors = 30L, perplexity = 10)
    expect_identical(count, 2L)
    expect_identical(prep$knn$indices, ids)
    settings <- list(perplexity = 30, backend = "cpu", n_components = 2L)
    run <- fastEmbedR:::prepare_tsne_knn_input_run(knn, NULL, settings)
    expect_identical(count, 3L)
    expect_identical(run$knn$indices, ids)
})

test_that("self selection respects the ID base and distance precision", {
    skip_if_not_installed("float")
    n <- 41L
    rows <- seq_len(n)
    normalize <- function(x, d) {
        fastEmbedR:::select_opentsne_knn(
            fastEmbedR:::coerce_knn_input(x, d))
    }
    for (base in 0:1) {
        ids <- outer(rows - 1L, 1:3, function(i, j) (i + j) %% n + base)
        d <- matrix(1, n, 3L)
        for (convert in list(identity, float::fl)) {
            expect_identical(normalize(ids, convert(d))$indices, ids)
            for (pos in 1:3) {
                x <- ids
                dd <- d
                x[, pos] <- rows - 1L + base
                dd[, pos] <- 0
                out <- normalize(x, convert(dd))
                expect_true(out$has_self)
                expect_equal(out$indices, ids[, -pos])
                dd[1L, pos] <- 1
                expect_false(normalize(x, convert(dd))$has_self)
            }
            dd <- d
            dd[n, 3L] <- Inf
            expect_error(normalize(ids, convert(dd)), "finite")
            x <- ids
            x[n, 3L] <- NA_integer_
            expect_error(normalize(x, convert(d)), "NA values")
        }
    }
})

test_that("only maximum-entropy t-SNE ignores the input distance scale", {
    n <- 101L
    k <- 30L
    ids <- outer(seq_len(n) - 1L, seq_len(k), function(i, j) {
        (i + j) %% n + 1L
    })
    d <- matrix(rep(seq_len(k), each = n), n)
    initial <- matrix(sin(seq_len(2L * n)), n) * 0.01
    fit <- function(p, distances) {
        x <- tsne_knn(ids, distances, n_neighbors = k, perplexity = p,
            Y_init = initial, backend = "cpu", n.cores = 1L,
            early_exaggeration_iter = 0L, n_iter = 2L, auto_config = FALSE)
        as.numeric(x)
    }
    expect_identical(fit(k, d), fit(k, d^2))
    expect_gt(max(abs(fit(10, d) - fit(10, d^2))), 1e-6)
})

test_that("trimming the only zero ID preserves the selected neighbors", {
    n <- 101L
    ids <- outer(seq_len(n) - 1L, 1:31, function(i, j) {
        (i + j) %% (n - 1L) + 1L
    })
    ids[-1L, 31L] <- 0L
    d <- matrix(rep(1:31, each = n), n) * 1.0
    initial <- matrix(sin(seq_len(2L * n)), n) * 0.01
    expected <- ids[, 1:30] + 1L
    fit <- function(index, p) {
        y <- tsne_knn(index, d, n_neighbors = 30L, perplexity = p,
            Y_init = initial, backend = "cpu", n.cores = 1L,
            early_exaggeration_iter = 0L, n_iter = 2L, auto_config = FALSE)
        as.numeric(y)
    }
    for (p in c(10, 30)) {
        prep <- prepare_tsne_knn(ids, d, n_neighbors = 30L, perplexity = p)
        expect_identical(prep$knn$indices, expected)
        expect_identical(fit(ids, p), fit(ids + 1L, p))
    }
})

test_that("slicing preserves float distances and unambiguous zero IDs", {
    skip_if_not_installed("float")
    ids <- rbind(c(2L, 3L, 4L), c(3L, 4L, 0L), c(4L, 1L, 0L),
        c(1L, 2L, 0L), c(1L, 2L, 0L))
    d <- float::fl(matrix(rep(c(0.1, 0.2, 0.3), each = 5L), 5L))
    trim <- function(x) fastEmbedR:::materialize_knn_range(x, d, 0L, 2L)
    out <- trim(ids)
    expect_identical(out$indices, ids[, 1:2] + 1L)
    nn <- list(indices = ids, distances = d)
    selected <- fastEmbedR:::normalize_supplied_knn(nn, nrow(ids), 2L)
    expect_identical(selected$indices, out$indices)
    expect_identical(out$distances@Data, d@Data[, 1:2])
    ids[2L, c(2, 3)] <- c(0L, 4L)
    expect_identical(trim(ids)$indices, ids[, 1:2])
})

test_that("supplied KNN keeps full-width matrices and trims only a prefix", {
    skip_if_not_installed("float")
    ids <- matrix(1:12, 4, 3)
    d <- matrix(seq_len(12) / 10, 4, 3)
    for (as_distance in list(identity, float::fl)) {
        knn <- list(indices = ids, distances = as_distance(d), has_self = FALSE)
        trim <- fastEmbedR:::trim_supplied_knn
        full <- trim(knn, 3L)
        expect_identical(full, trim(knn, NULL))
        expect_identical(full$indices, ids)
        expect_identical(full$distances, knn$distances)
        if (capabilities("profmem")) {
            for (key in c("indices", "distances")) {
                expect_identical(tracemem(full[[key]]), tracemem(knn[[key]]))
                untracemem(knn[[key]])
            }
        }
        sub <- trim(knn, 1L)
        expect_identical(sub$indices, ids[, 1L, drop = FALSE])
        expect_identical(sub$distances, knn$distances[, 1L, drop = FALSE])
        expect_error(trim(knn, 4L), "larger")
    }
})
test_that("threaded validation preserves bases and first failures", {
    skip_if_not_installed("float")
    n <- 32769L
    row <- seq_len(n)
    ids <- matrix(as.integer((row + rep(0:7, each = n)) %% n + 1L), n)
    d <- matrix(1, n, 8)
    scan <- function(x, y, workers) {
        strip_self_neighbors_float_cpp(x, float::fl(y), workers)
    }
    for (j in c(1L, 5L, 8L)) {
        x <- ids
        y <- d
        x[, j] <- row
        y[, j] <- 0
        for (base in 0:1) {
            a <- x - base
            expect_identical(scan(a, y, 4L), scan(a, y, 1L))
        }
    }
    d[n, 2L] <- -1
    ids[1L, 4L] <- NA_integer_
    expect_error(scan(ids, d, 4L), "finite and non-negative")
    d[n, 2L] <- 1
    expect_error(scan(ids, d, 4L), "NA values")
    ids[1L, 4L] <- 0L
    expect_error(scan(ids, d, 4L), "mix zero-based and one-based")
})

test_that("multi-GPU t-SNE scans a supplied float graph only once", {
    skip_if_not_installed("float")
    original <- fastEmbedR:::strip_self_neighbors_float_cpp
    scans <- 0L
    local_mocked_bindings(strip_self_neighbors_float_cpp = function(...) {
        scans <<- scans + 1L
        original(...)
    }, .package = "fastEmbedR")
    n <- 101L
    idx <- outer(0:(n - 1L), 1:30, function(i, j) (i + j) %% n)
    for (base in 0:1) {
        nn <- list(indices = idx + base,
            distances = float::fl(matrix(1, n, 30)))
        for (g in c(2L, 4L, 8L)) {
            settings <- list(backend = "cuda", devices = rev(seq_len(g) - 1L),
                n_components = 2L, perplexity = 30)
            scans <- 0L
            state <- host_tsne_matrix_knn(NULL, nn, n, 30L, FALSE,
                "supplied", 1L, FALSE)
            input <- tsne_matrix_fit_input(state, settings)
            fit <- resolve_host_tsne_knn(input, NULL, 30L, 30, "cuda",
                settings$devices, 2L)
            expect_identical(scans, 1L)
            expect_identical(fit$knn$indices, nn$indices)
            expect_identical(fit$knn$distances, nn$distances)
        }
    }
})

test_that("saved float t-SNE graphs respect worker limits on the first scan", {
    skip_if_not_installed("float")
    old <- options(n.cores = 2L)
    on.exit(options(old), add = TRUE)
    observed <- integer()
    scan <- fastEmbedR:::strip_self_neighbors_float_cpp
    observe <- function(indices, distances, n_threads = 1L) {
        observed <<- c(observed, n_threads)
        scan(indices, distances, n_threads)
    }
    local_mocked_bindings(strip_self_neighbors_float_cpp = observe,
        .package = "fastEmbedR")
    n <- 64L
    ids <- outer(seq_len(n) - 1L, 1:6, function(i, j) (i + j) %% n + 1L)
    nn <- list(indices = ids, distances = float::fl(matrix(1, n, 6L)))
    fit <- function(fun, data, ...) {
        fun(data, perplexity = 6, backend = "cpu", n_iter = 2L,
            early_exaggeration_iter = 1L, auto_config = FALSE, ...)
    }
    invisible(fit(tsne, nn, n.cores = 1L))
    invisible(fit(tsne_knn, nn))
    invisible(fit(tsne_knn, nn, n.cores = 1L))
    prep <- prepare_tsne_knn(nn, perplexity = 6)
    invisible(fit(tsne_knn, prep))
    expect_identical(observed, c(1L, 2L, 1L, 2L))
})

test_that("matrix t-SNE selects the same non-self prefix as graph input", {
    skip_if_not_installed("float")
    n <- 41L
    row <- seq_len(n)
    x <- cbind(sin(row), cos(row))
    ids <- outer(row - 1L, 0:5, function(i, j) (i + j) %% n + 1L)
    d <- matrix(rep(0:5, each = n), n) * 1.0
    fit <- function(data, nn = NULL) {
        tsne(data, nn = nn, perplexity = 4L, Y_init = x / 100,
            early_exaggeration_iter = 1L, n_iter = 2L, n.cores = 1L,
            backend = "cpu", keep_knn = TRUE)
    }
    for (convert in list(identity, float::fl)) {
        nn <- list(indices = ids, distances = convert(d))
        input <- fit(x, nn)
        graph <- fit(nn)
        expect_identical(input$knn$indices, ids[, 2:5])
        expect_identical(input$knn, graph$knn)
        expect_identical(input$knn_with_self, nn)
        expect_identical(c(as.numeric(input$layout)),
            c(as.numeric(graph$layout)))
        expect_error(fastEmbedR:::normalize_supplied_knn(nn, n, 6L), "larger")
    }
})

test_that("supplied graph widths exclude a leading self column", {
    skip_if_not_installed("float")
    normal <- fastEmbedR:::normalize_supplied_knn
    n <- 7L
    rows <- seq_len(n)
    ids <- cbind(rows, rows %% n + 1L, (rows + 1L) %% n + 1L)
    d <- matrix(rep(c(0, 0.1, 0.2), each = n), n)
    for (convert in list(identity, float::fl)) {
        for (base in 0:1) {
            nn <- list(indices = ids - base, distances = convert(d))
            full <- normal(nn, n, keep_self = TRUE)
            expect_identical(full$knn_with_self, nn)
            expect_true(full$has_self)
            expect_identical(full$n_neighbors, 2L)
            expect_identical(full$indices, nn$indices[, 2:3])
            expect_identical(full$distances, nn$distances[, 2:3])
            one <- normal(nn, n, 1L)
            expect_identical(one$indices, nn$indices[, 2L, drop = FALSE])
            expect_null(one$knn_with_self)
            expect_error(normal(nn, n, 3L), "larger")
        }
        nn <- list(indices = cbind(rows - 1L, c(1L, 2:6, 1L)),
            distances = convert(d[, 1:2]))
        expect_identical(normal(nn, n)$indices,
            nn$indices[, 2L, drop = FALSE] + 1L)
        nn <- list(indices = matrix(rows), distances = convert(matrix(0, n)))
        expect_error(normal(nn, n), "non-self")
    }
})

test_that("partial self IDs disable sparse repair in either ID base", {
    skip_if_not_installed("float")
    n <- 32769L
    ids <- outer(0:(n - 1L), 1:8, function(i, j) (i + j) %% n)
    check <- function(id, d, mixed) {
        plan <- new.env(parent = emptyenv())
        plan$materialize <- FALSE
        nn <- list(indices = id, distances = float::fl(d))
        graph <- normalize_supplied_knn(nn, n, n_threads = 4L, pending = plan)
        expect_identical(plan$materialize, mixed)
        expect_null(graph$partial_self)
        expect_false(graph$has_self)
        expect_identical(graph$indices, id)
    }
    for (base in 0:1) {
        raw <- ids + base
        d <- matrix(1, n, 8L)
        check(raw, d, FALSE)
        for (j in c(1L, 8L)) {
            mixed <- raw
            mixed[99L, j] <- 98L + base
            check(mixed, d, TRUE)
            zero <- d
            zero[99L, j] <- 0
            check(mixed, zero, TRUE)
        }
    }
})

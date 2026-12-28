test_that("resident t-SNE affinity memory is checked before fitting", {
    check <- fastEmbedR:::tsne_check_resident_affinity_capacity
    plan <- check(1000, 30, "1GB", 2 * 1024^3)
    expect_equal(plan$max_directed_edges, 60000)
    fifty <- check(50000000, 30, "256GB", 256 * 1024^3)
    expect_gt(fifty$max_directed_edges, .Machine$integer.max)
    expect_lt(fifty$peak_ram_estimate_bytes,
        0.7 * 256 * 1024^3)
    expect_error(check(100000000, 30, 1e12, 256 * 1024^3),
        "exceed the RAM budget")
    expect_error(check(1000, 30, "1GB", NA_real_),
        "exceed the RAM budget")
    expect_error(check(1000, 30, "1MB", 2 * 1024^3),
        "exceed the RAM budget")
})

test_that("compact CPU affinity admission accounts for KNN precision", {
    check <- fastEmbedR:::tsne_check_resident_affinity_capacity
    available <- 26 * 1024^3
    single <- check(10000000L, 30L, "26GB", available, "cpu", 4L)
    double <- check(10000000L, 30L, "26GB", available, "cpu", 8L)
    expect_lt(single$peak_ram_estimate_bytes, 0.7 * available)
    expect_equal(double$peak_ram_estimate_bytes -
        single$peak_ram_estimate_bytes, 2400000000)
    expect_error(check(10000000L, 30L, "16GB", available, "cpu", 4L),
        "exceed the RAM budget")
})

test_that("single CUDA affinity admission budgets host KNN copies", {
    check <- fastEmbedR:::tsne_check_resident_affinity_capacity
    available <- 26 * 1024^3
    single <- check(10000000L, 30L, "26GB", available, "cuda", 4L)
    double <- check(10000000L, 30L, "26GB", available, "cuda", 8L, 0L)
    expect_equal(single$peak_ram_estimate_bytes, 6348435456)
    expect_equal(double$peak_ram_estimate_bytes -
        single$peak_ram_estimate_bytes, 2400000000)
    expect_error(check(10000000L, 30L, "8GB", available, "cuda", 4L),
        "exceed the RAM budget")
    expect_error(check(10000000L, 30L, "26GB", available, "cuda", 4L,
        0:1), "exceed the RAM budget")
})

test_that("2D CUDA shards share the host KNN budget across devices", {
    check <- fastEmbedR:::tsne_check_resident_affinity_capacity
    plan <- function(dims, bytes = 4L, budget = 64 * 1024^3,
            available = budget, k = 30L) {
        check(5e7, k, budget, available, "cuda", bytes, 0:7, dims)
    }
    single <- plan(2L)$peak_ram_estimate_bytes
    expect_equal(single, 256 * 1024^2 + 8 * 5e7 * 30 + 128 * 5e7)
    expect_equal(plan(2L, 8L)$peak_ram_estimate_bytes - single, 6e9)
    expect_error(plan(2L, budget = single / 0.7 - 1), "RAM budget")
    extra <- plan(2L)$extra_ram_bytes
    expect_equal(extra, 256 * 1024^2 + 128 * 5e7)
    expect_error(plan(2L, available = extra / 0.7 - 1), "RAM budget")
    expect_error(plan(3L), "RAM budget")
    expect_error(plan(NULL), "RAM budget")
    expect_error(plan(2L, k = 257L, budget = 500e9), "RAM budget")
})

test_that("only full-width unmodified CUDA KNN uses 2D shard admission", {
    normalize <- function(ids, d, ...) fastEmbedR:::select_opentsne_knn(
        fastEmbedR:::coerce_knn_input(ids, d), ...)
    n <- 128L
    ids <- outer(seq_len(n) - 1L, 1:3, function(i, j) (i + j) %% n + 1L)
    d <- matrix(1, n, 3)
    limit <- (256 * 1024^2 + 128 * n + 40 * n * 3) / 0.7
    available <- fastEmbedR:::massive_available_ram_bytes()
    skip_if_not(is.finite(available) && available > limit)
    old <- options(memory_limit = limit)
    on.exit(options(old))
    direct <- normalize(ids, d, 3L, "cuda", 0:1, 2L)
    expect_identical(direct$indices, ids)
    expect_error(normalize(ids, d, 2L, "cuda", 0:1, 2L), "RAM budget")
    for (pos in c(1L, 2L)) {
        ids2 <- ids
        d2 <- d
        ids2[, pos] <- seq_len(n)
        d2[, pos] <- 0
        expect_error(normalize(ids2, d2, 2L, "cuda", 0:1, 2L),
            "RAM budget")
    }
})

test_that("direct CUDA KNN separates allocated and additional host RAM", {
    check <- fastEmbedR:::tsne_check_resident_affinity_capacity
    free <- 13 * 1024^3
    for (g in list(NULL, 0L, 0:1, 0:3, 0:7)) {
        plan <- function(cap, dims = 2L, avail = free) {
            check(5e7, 30L, cap, avail, "cuda", 4L, g, dims)
        }
        x <- plan("available")
        expect_gt(x$peak_ram_estimate_bytes, free)
        expect_equal(x$peak_ram_estimate_bytes - x$extra_ram_bytes, 12e9)
        expect_identical(plan("26GB"), x)
        expect_identical(plan(list(ram = "available", vram = "1GB")), x)
        expect_error(plan("24GB"), "RAM budget")
        expect_error(plan(list(ram = "24GB", vram = "64GB")), "RAM budget")
        expect_error(plan("64GB", 3L), "RAM budget")
        expect_error(plan("64GB", NULL), "RAM budget")
        expect_error(plan("64GB", avail = 8 * 1024^3), "RAM budget")
        expect_error(plan("available", avail = NA_real_), "RAM budget")
    }
})

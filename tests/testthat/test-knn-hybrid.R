test_that("hybrid KNN receipts prove paired shards and disjoint queries", {
    receipt <- list(distribution = "hybrid", devices = 0:3,
        merge = "native_host", index_build_count = 2L, replica_groups = 2L,
        shard_rows = c(256L, 255L, 256L, 255L),
        query_merge_overlap_enabled = TRUE,
        search_timing = list(device_query_rows = c(256L, 256L, 255L, 255L),
            device_query_first = c(1L, 1L, 257L, 257L)))
    validate <- function(x, mode = "hybrid", overlap = TRUE) {
        fastEmbedR:::valid_cagra_distribution(x, mode, overlap, 511L)
    }
    expect_true(validate(receipt))
    expect_false(validate(receipt, "sharded"))
    expect_true(validate(receipt, "auto"))
    for (field in c("shard_rows", "index_build_count", "replica_groups",
        "merge", "query_merge_overlap_enabled", "devices")) {
        bad <- receipt
        bad[[field]] <- NULL
        expect_false(validate(bad))
    }
    for (field in names(receipt$search_timing)) {
        for (value in list(NULL, 0, c(1, 1, 1, 1), rep(NA, 4L),
            c(256, 255, 256, 255), c(0, 0, 256, 256))) {
            bad <- receipt
            bad$search_timing[[field]] <- value
            expect_false(validate(bad))
        }
    }
    receipt$query_merge_overlap_enabled <- FALSE
    expect_false(validate(receipt))
    expect_true(validate(receipt, overlap = FALSE))
    receipt$shard_rows[4] <- 256L
    expect_false(validate(receipt, overlap = FALSE))
})

test_that("automatic CAGRA planning respects both budgets", {
    ns <- new.env(parent = emptyenv())
    old <- options(memory_limit = list(ram = "4GB", vram = "3GB"),
        faissR.cuvs_cagra_distribution = NULL)
    on.exit(options(old))
    local_mocked_bindings(massive_available_ram_bytes = function() 6 * 2^30,
        .package = "fastEmbedR")
    request <- function(p = NULL) {
        fastEmbedR:::cagra_distribution_request(ns, p)
    }
    expect_error(request(), "planner-enabled")
    ns$cuvs_cagra_distribution_version <- 1L
    expect_identical(request(), list(distribution = "auto",
        memory_limit_bytes = 4 * 2^30, device_limit_bytes = 3 * 2^30))
    expect_equal(request(list(memory_limit_bytes = 8))$memory_limit_bytes, 8)
    options(memory_limit = "available")
    expect_equal(request()$memory_limit_bytes, 6 * 2^30)
    expect_null(request()$device_limit_bytes)
    options(faissR.cuvs_cagra_distribution = "hybrid")
    expect_identical(request()$distribution, "hybrid")
    ns$cuvs_cagra_distribution_version <- NULL
    expect_error(request(), "planner-enabled")
    options(faissR.cuvs_cagra_distribution = NULL)
    expect_identical(request()$distribution, "sharded")
})

test_that("an inconsistent automatic placement fails explicitly", {
    ns <- new.env(parent = emptyenv())
    ns$cuvs_cagra_distribution_version <- 1L
    check <- function(out) fastEmbedR:::checked_cagra_plan(out, ns)
    receipt <- list(distribution = "hybrid")
    expect_error(check(receipt), "distribution plan")
    receipt$distribution_plan <- list(selected = "replicated")
    expect_error(check(receipt), "distribution plan")
    receipt$distribution_plan$selected <- "hybrid"
    expect_identical(check(receipt), receipt)
})

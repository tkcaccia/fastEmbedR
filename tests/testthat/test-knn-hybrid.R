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
    request <- function(p = NULL, devices = NULL) {
        fastEmbedR:::cagra_distribution_request(ns, p, devices)
    }
    expect_error(request(), "planner-enabled")
    ns$cuvs_cagra_distribution_version <- 1L
    expect_identical(request(), list(distribution = "auto",
        memory_limit_bytes = 4 * 2^30, device_limit_bytes = 3 * 2^30))
    expect_identical(request(devices = 0:3)$paired_layout_v, 1L)
    expect_identical(request(devices = 0:7)$paired_layout_v, 1L)
    expect_equal(request(list(memory_limit_bytes = 8))$memory_limit_bytes, 8)
    options(memory_limit = "available")
    expect_equal(request()$memory_limit_bytes, 6 * 2^30)
    expect_null(request()$device_limit_bytes)
    options(faissR.cuvs_cagra_distribution = "hybrid")
    expect_identical(request()$distribution, "hybrid")
    expect_null(request(devices = 0:3)$paired_layout_v)
    expect_null(request(devices = 0:7)$paired_layout_v)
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

test_that("CAGRA forwards recall even when NN-descent presets coincide", {
    old <- options(faissR.cuvs_cagra_distribution = NULL,
        faissR.cuvs_cagra_resident_search = NULL,
        faissR.cuvs_cagra_overlap = NULL)
    on.exit(options(old))
    profile <- list(graph_degree = 32L, intermediate_degree = 64L,
        batch_rows = 128L, memory_limit_bytes = 2^30, builder = "nn_descent")
    local_mocked_bindings(
        faissr_cuvs_multi_cagra_cpp = function(request) {
            expect_identical(request$target_recall, target)
            if (length(request$devices) %in% c(4L, 8L)) {
                expect_identical(request$paired_layout_v, 1L)
            } else {
                expect_null(request$paired_layout_v)
            }
            expect_identical(request$width, 4L)
            expect_identical(request$queue, 384L)
            expect_true(request$nn_descent)
            list(backend_used = "cuda_cuvs_multi_cagra",
                distribution_plan = list(selected = "sharded"),
                distribution = "sharded", devices = request$devices,
                exact = FALSE, indices = matrix(1L, nrow(request$data), 30L),
                distances = matrix(1, nrow(request$data), 30L))
        }, .package = "fastEmbedR")
    for (target in c(.90, .95, .99)) for (cards in c(2L, 4L, 6L, 8L)) {
        fit <- fastEmbedR:::run_faissr_cuda_multi_cagra(
            matrix(0, 201L, 2L), 30L, "cagra_width4", "double",
            target, seq_len(cards) - 1L, profile, 2L)
        expect_identical(fit$target_recall, target)
        expect_false(fit$recall_audited)
        expect_true(is.na(fit$target_met))
    }
})

test_that("mirrored owner searches prove disjoint coverage on both sides", {
    validate <- function(x) {
        fastEmbedR:::valid_cagra_distribution(x, "auto", TRUE, 511L)
    }
    for (pairs in c(2L, 3L, 4L, 8L)) {
        ndev <- pairs * 2L
        offs <- floor(256 * (seq_len(pairs) - 1) / pairs)
        cut <- as.vector(rbind(diff(c(offs, 256)), diff(c(offs, 255))))
        first <- as.vector(rbind(1 + offs, 257 + offs))
        revside <- seq_len(ndev) + c(1, -1)
        fit <- list(devices = seq_len(ndev) - 1L, distribution = "hybrid",
            replica_groups = pairs, index_build_count = 2L,
            merge = "native_host", query_merge_overlap_enabled = TRUE,
            shard_rows = rep(c(256, 255), pairs), distribution_plan = list(
                owner_reuse = TRUE, owner_query_layout = "paired_ranges_v1",
                target_recall = 0.99, query_groups = pairs,
                reference_shards = 2L), search_timing = list(
                device_owner_rerank_rows = cut,
                device_cagra_search_rows = cut[revside],
                device_owner_first = first,
                device_remote_first = first[revside],
                device_query_rows = cut + cut[revside]))
        if (!ndev %in% c(4L, 8L)) {
            expect_false(validate(fit))
            next
        }
        expect_true(validate(fit))
        for (name in names(fit$search_timing)) {
            bad <- fit
            bad$search_timing[[name]][3L] <- bad$search_timing[[name]][3L] + 1
            expect_false(validate(bad))
            bad$search_timing[[name]] <- NULL
            expect_false(validate(bad))
        }
        for (name in names(fit$distribution_plan)) {
            bad <- fit
            bad$distribution_plan[[name]] <- NULL
            expect_false(validate(bad))
        }
        bad <- fit
        bad$devices[ndev] <- bad$devices[1L]
        expect_false(validate(bad))
    }
})

test_that("resident CAGRA reports only the returned graph's recall", {
    old <- options(faissR.cuvs_cagra_distribution = NULL,
        faissR.cuvs_cagra_resident_search = NULL)
    on.exit(options(old))
    profile <- list(graph_degree = 32L, intermediate_degree = 64L,
        batch_rows = 4096L, memory_limit_bytes = 2^30, builder = "nn_descent")
    final <- list(rows = 384L, target = 0.99, accepted = TRUE,
        stop_reason = "accepted", row_ids = rep(1:192, 2L),
        row_hits = c(29L, rep(30L, 383L)), mean_recall = 1 - 1 / 11520)
    receipt <- function(check) list(
        returned_graph_check = "independent_merged_passed",
        owner_pilot = list(mean_recall = 0.997),
        owner_attempts = list(list(frozen_graph_check = list(accepted = FALSE)),
            list(frozen_graph_check = check)), frozen_graph_check = check)
    local_mocked_bindings(
        faissr_cuvs_multi_cagra_cpp = function(request) {
            list(backend_used = "cuda_cuvs_multi_cagra",
                distribution_plan = list(selected = "sharded"),
                distribution = "sharded", devices = request$devices,
                exact = FALSE, indices = matrix(1L, 512L, 30L),
                distances = matrix(1, 512L, 30L), search_timing = timing)
        }, .package = "fastEmbedR")
    run <- function() fastEmbedR:::run_faissr_cuda_multi_cagra(
        matrix(0, 512L, 4L), 30L, "cagra_width4", "double",
        0.99, 0:1, profile, 2L)
    timing <- receipt(final)
    fit <- run()
    expect_true(fit$recall_audited)
    expect_true(fit$target_met)
    expect_identical(fit$recall_status, "runtime_audited_target_met")
    expect_equal(fit$measured_recall, final$mean_recall)
    expect_equal(fit$audit_row_recall, final$row_hits / 30)
    expect_identical(fit$search_timing, timing)
    repaired <- fastEmbedR:::mark_repaired_neighbors(fit)
    expect_false(repaired$recall_audited)
    expect_null(repaired$measured_recall)
    expect_null(repaired$audit_row_recall)
    timing <- list(owner_pilot = timing$owner_pilot)
    expect_false(run()$recall_audited)
    expect_true(is.na(run()$target_met))
    timing <- receipt(final)
    timing$owner_attempts <- timing$owner_attempts[1L]
    expect_error(run(), "Invalid final")
    timing <- receipt(final)
    timing$returned_graph_check <- "pilot_only"
    expect_error(run(), "Invalid final")
    timing <- receipt(final)
    timing$frozen_graph_check <- NULL
    expect_error(run(), "Invalid final")
    timing <- receipt(final)
    timing$owner_attempts <- list(timing$owner_attempts[[2L]])
    expect_true(run()$recall_audited)
    for (field in names(final)) {
        bad <- final
        bad[[field]] <- NULL
        timing <- receipt(bad)
        expect_error(run(), "Invalid final")
    }
    for (change in list(list(accepted = FALSE), list(target = 0.95),
        list(row_ids = rep(513L, 384L)), list(rows = 385L),
        list(row_hits = rep(31L, 384L)), list(mean_recall = 1),
        list(row_hits = c(0L, rep(30L, 383L)), mean_recall = 383 / 384),
        list(target = "0.99"), list(rows = "384"), list(row_ids = 1:383),
        list(row_hits = rep(29L, 384L), mean_recall = 29 / 30))) {
        timing <- receipt(utils::modifyList(final, change))
        expect_error(run(), "Invalid final")
    }
})

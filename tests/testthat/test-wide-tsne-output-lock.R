test_that("wide t-SNE reserves the output and preserves unrelated entries", {
    skip_on_os("windows")
    work <- tempfile("wide-tsne-lock-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE))
    output <- file.path(work, "fit.f32")
    lock <- paste0(output, ".pipeline-lock")
    owner <- full_backed_wide_tsne_lock(output)
    expect_true(file.exists(lock))
    expect_error(full_backed_wide_tsne_lock(output), "may own this prefix")
    wide_tsne_output_unlock_cpp(owner$lock)
    expect_false(file.exists(lock))
    wide_tsne_output_unlock_cpp(owner$lock)

    writeLines("foreign contents", lock)
    Sys.chmod(lock, "0600")
    expect_error(full_backed_wide_tsne_lock(output), "may own this prefix")
    expect_identical(readLines(lock), "foreign contents")
    expect_true(file.rename(lock, output))
    expect_true(file.symlink(output, lock))
    expect_error(full_backed_wide_tsne_lock(output), "may own this prefix")
    expect_identical(readLines(output), "foreign contents")
    expect_identical(Sys.readlink(lock), output)
})

test_that("wide t-SNE can reserve a prefix after a real process stops", {
    skip_on_os("windows")
    work <- tempfile("wide-tsne-stopped-")
    dir.create(work)
    output <- file.path(work, "fit.f32")
    lock <- paste0(output, ".pipeline-lock")
    ready <- file.path(work, "ready")
    worker <- parallel::mcparallel({
        owner <- full_backed_wide_tsne_lock(output)
        file.create(ready)
        Sys.sleep(10)
        wide_tsne_output_unlock_cpp(owner$lock)
    }, silent = TRUE)
    on.exit({
        if (!is.null(worker)) {
            tools::pskill(worker$pid, signal = tools::SIGKILL)
            suppressWarnings(parallel::mccollect(worker))
        }
        unlink(work, recursive = TRUE)
    })
    deadline <- proc.time()[[3L]] + 5
    while (!file.exists(ready) && proc.time()[[3L]] < deadline) {
        Sys.sleep(0.02)
    }
    expect_true(file.exists(ready))
    expect_error(full_backed_wide_tsne_lock(output), "may own this prefix")
    expect_true(tools::pskill(worker$pid, signal = tools::SIGKILL))
    suppressWarnings(parallel::mccollect(worker))
    worker <- NULL
    expect_true(file.exists(lock))
    # The worker pipe can close before the kernel releases its file
    # lock. Wait only for this transient contention after SIGKILL.
    deadline <- proc.time()[[3L]] + 2
    repeat {
        retry <- tryCatch(full_backed_wide_tsne_lock(output),
            error = function(e) {
                if (!grepl("may own this prefix", conditionMessage(e)))
                    stop(e)
                NULL
            })
        if (!is.null(retry) || proc.time()[[3L]] >= deadline) break
        Sys.sleep(0.02)
    }
    expect_false(is.null(retry))
    expect_error(full_backed_wide_tsne_lock(output), "may own this prefix")
    wide_tsne_output_unlock_cpp(retry$lock)
    expect_false(file.exists(lock))
})

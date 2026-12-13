test_that("t-SNE and UMAP check snapshot extent before hashing", {
    root <- tempfile("checkpoint-extent-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    output <- file.path(root, "layout.f32")
    tsne <- paste0(output, ".iter_1.state.f32")
    umap <- paste0(output, ".epoch_1.f32")
    tstate <- file.path(root, "tsne.rds")
    ustate <- file.path(root, "umap.rds")
    writeBin(as.raw(1:24), tsne)
    writeBin(as.raw(1:8), umap)
    hash <- "734dab3e63d116aa024d83918ae2d034"
    saveRDS(list(signature = "controls", iteration = 1L, state_path = tsne,
        state_identity = massive_checkpoint_file_identity(tsne),
        state_md5 = hash, elapsed_seconds = 0), tstate)
    saveRDS(list(signature = "controls", epoch = 1L, snapshot = umap,
        snapshot_identity = massive_checkpoint_file_identity(umap),
        snapshot_md5 = hash, positive = 0, negative = 0, edge_visits = 0),
        ustate)
    calls <- 0L
    local_mocked_bindings(md5sum = function(...) {
        calls <<- calls + 1L
        hash
    }, .package = "tools")

    rows <- 2^32 + 1
    test_tsne <- list(output = output, early_iter = 2L, normal_iter = 1L,
        state_bytes = 3 * rows * 3 * 4)
    test_umap <- list(output = output, n_epochs = 2L,
        layout_bytes = rows * 3 * 4)
    expect_error(massive_tsne_checkpoint_load(test_tsne, tstate, "controls"),
        "checkpoint does not match")
    expect_error(massive_umap_checkpoint_load(test_umap, ustate, "controls"),
        "checkpoint does not match")
    expect_identical(calls, 0L)

    test_tsne$state_bytes <- 24
    test_umap$layout_bytes <- 8
    expect_identical(massive_tsne_checkpoint_load(test_tsne, tstate,
        "controls")$iteration, 1L)
    expect_identical(massive_umap_checkpoint_load(test_umap, ustate,
        "controls")$epoch, 1L)
    expect_identical(calls, 2L)
})

test_that("t-SNE resumes through a symlinked output root", {
    root <- tempfile("checkpoint-path-alias-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    real <- file.path(root, "real")
    alias <- file.path(root, "alias")
    dir.create(real)
    skip_if_not(isTRUE(file.symlink(real, alias)), "No directory symlinks")
    output <- file.path(alias, "layout.f32")
    state <- paste0(output, ".iter_1.state.f32")
    checkpoint <- paste0(output, ".checkpoint.rds")
    writeBin(as.raw(1:24), state)
    expect_false(identical(state, normalizePath(state, winslash = "/")))
    saveRDS(list(signature = "controls", iteration = 1L, state_path = state,
        state_identity = massive_checkpoint_file_identity(state),
        state_md5 = unname(tools::md5sum(state)), elapsed_seconds = 0),
        checkpoint)
    plan <- list(output = output, early_iter = 2L, normal_iter = 1L,
        state_bytes = 24)
    expect_identical(massive_tsne_checkpoint_load(plan, checkpoint,
        "controls")$iteration, 1L)

    orphan <- paste0(state, ".part")
    writeBin(as.raw(0), orphan)
    expect_error(massive_tsne_checkpoint_load(plan, checkpoint, "controls"),
        "Uncommitted t-SNE snapshot exists", fixed = TRUE)
    unlink(orphan)
    expect_true(file.symlink(state, orphan))
    expect_error(massive_tsne_checkpoint_load(plan, checkpoint, "controls"),
        "Uncommitted t-SNE snapshot exists", fixed = TRUE)
    unlink(orphan)
    writeBin(as.raw(1:23), state)
    expect_error(massive_tsne_checkpoint_load(plan, checkpoint, "controls"),
        "t-SNE checkpoint does not match", fixed = TRUE)
})

test_that("UMAP resumes through a symlinked output root", {
    root <- tempfile("umap-checkpoint-path-alias-")
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    real <- file.path(root, "real")
    alias <- file.path(root, "alias")
    dir.create(real)
    skip_if_not(isTRUE(file.symlink(real, alias)), "No directory symlinks")
    output <- file.path(alias, "layout.f32")
    snapshot <- paste0(output, ".epoch_1.f32")
    checkpoint <- paste0(output, ".checkpoint.rds")
    writeBin(as.raw(1:8), snapshot)
    expect_false(identical(snapshot, normalizePath(snapshot, winslash = "/")))
    saved <- list(signature = "controls", epoch = 1L, snapshot = snapshot,
        snapshot_identity = massive_checkpoint_file_identity(snapshot),
        snapshot_md5 = unname(tools::md5sum(snapshot)),
        positive = 7, negative = 11, edge_visits = 19)
    saveRDS(saved, checkpoint)
    plan <- list(output = output, n_epochs = 2L, layout_bytes = 8)
    expect_identical(massive_umap_checkpoint_load(plan, checkpoint, "controls"),
        saved)

    orphan <- paste0(output, ".epoch_2.f32")
    writeBin(as.raw(0), orphan)
    expect_error(massive_umap_checkpoint_load(plan, checkpoint, "controls"),
        "Uncommitted UMAP snapshot exists", fixed = TRUE)
    unlink(orphan)
    orphan <- paste0(snapshot, ".part")
    expect_true(file.symlink(snapshot, orphan))
    expect_error(massive_umap_checkpoint_load(plan, checkpoint, "controls"),
        "Uncommitted UMAP snapshot exists", fixed = TRUE)
    unlink(orphan)
    writeBin(as.raw(1:7), snapshot)
    expect_error(massive_umap_checkpoint_load(plan, checkpoint, "controls"),
        "UMAP checkpoint does not match", fixed = TRUE)
})

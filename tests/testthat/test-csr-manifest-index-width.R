csr_manifest_widen <- function(graph, prefix, n, reload) {
    raw_ids <- readBin(graph$indices_path, integer(), n = graph$n_edges,
        size = 4L, endian = "little")
    index <- paste0(prefix, ".indices.u64")
    writeBin(as.integer(rbind(raw_ids, 0L)), index, size = 4L,
        endian = "little")
    stopifnot(file.remove(graph$indices_path))
    manifest <- readRDS(graph$manifest_path)
    manifest$index_dtype <- "uint64"
    manifest$hashes <- unname(tools::md5sum(
        c(graph$offsets_path, index, graph$weights_path)))
    manifest$sort_resources <- NULL
    manifest$peak_graph_stage_bytes <- NULL
    saveRDS(manifest, graph$manifest_path)
    reload(prefix, n)
}

csr_manifest_pair <- function(root, method) {
    n <- 29L
    k <- 3L
    ids <- as.integer(outer(seq_len(k), seq_len(n) - 1L, "+") %% n + 1L)
    graph <- function(wide) {
        prefix <- file.path(root, if (wide) "knn-wide" else "knn-narrow")
        extension <- if (wide) ".indices.u64" else ".indices.u32"
        words <- if (wide) as.integer(rbind(ids, 0L)) else ids
        writeBin(words, paste0(prefix, extension), size = 4L,
            endian = "little")
        writeBin(rep(c(.25, 1, 2.5), n), paste0(prefix, ".distances.f32"),
            size = 4L, endian = "little")
        massive_knn_graph(prefix, n, k)
    }
    build <- function(wide) {
        x <- graph(wide)
        out <- file.path(root, if (wide) "out-wide" else "out-narrow")
        if (method == "umap") {
            weights <- massive_umap_memberships(x)
            massive_umap_fuzzy_graph(weights, out, memory_limit = "512MB")
        } else {
            massive_tsne_affinities(x, 2, out, memory_limit = "512MB")
        }
    }
    reload <- if (method == "umap") massive_fuzzy_graph else
        massive_affinity_graph
    from_wide_ids <- build(TRUE)
    expect_identical(readRDS(from_wide_ids$manifest_path)$index_dtype, "uint32")
    list(wide = csr_manifest_widen(from_wide_ids,
        file.path(root, "out-wide"), n, reload),
        narrow = build(FALSE), n = n, reload = reload)
}

test_that("new CSR manifests bind exact endpoint width on reload", {
    for (method in c("umap", "tsne")) {
        root <- tempfile("typed-csr-manifest-")
        dir.create(root)
        on.exit(unlink(root, recursive = TRUE), add = TRUE)
        pair <- csr_manifest_pair(root, method)
        wide <- pair$wide
        read <- pair$reload
        wide_prefix <- file.path(root, "out-wide")
        manifest <- readRDS(wide$manifest_path)
        expect_identical(manifest$version, 2L)
        expect_identical(manifest$index_dtype, "uint64")
        expect_identical(readRDS(pair$narrow$manifest_path)$index_dtype,
            "uint32")
        alternate <- paste0(wide_prefix, ".indices.u32")
        expect_true(file.copy(pair$narrow$indices_path, alternate))
        imported <- read(wide_prefix, pair$n, access = "mmap")
        expect_identical(imported$index_dtype, "uint64")
        expect_identical(imported$indices_path, wide$indices_path)
        expect_identical(imported$file_identity, wide$file_identity)
        expect_identical(imported$access, "mmap")
        invalid <- manifest
        invalid$index_dtype <- "uint32"
        saveRDS(invalid, wide$manifest_path)
        expect_error(read(wide_prefix, pair$n), "content differs")
        invalid_dtypes <- list(NULL, "float32", NA_character_,
            c("uint32", "uint64"))
        for (dtype in invalid_dtypes) {
            invalid$index_dtype <- dtype
            saveRDS(invalid, wide$manifest_path)
            expect_error(read(wide_prefix, pair$n), "invalid .*manifest")
        }
        saveRDS(manifest, wide$manifest_path)
        held <- paste0(wide$indices_path, ".held")
        expect_true(file.rename(wide$indices_path, held))
        expect_error(read(wide_prefix, pair$n), "invalid .*manifest")
        expect_identical(readBin(alternate, "raw", n = 32L),
            readBin(pair$narrow$indices_path, "raw", n = 32L))
    }
})

test_that("legacy v1 CSR manifests still reload either unambiguous width", {
    for (method in c("umap", "tsne")) {
        root <- tempfile("legacy-csr-manifest-")
        dir.create(root)
        on.exit(unlink(root, recursive = TRUE), add = TRUE)
        pair <- csr_manifest_pair(root, method)
        for (width in c("wide", "narrow")) {
            previous <- pair[[width]]
            legacy <- readRDS(previous$manifest_path)
            legacy$version <- 1L
            legacy$index_dtype <- NULL
            saveRDS(legacy, previous$manifest_path)
            imported <- pair$reload(file.path(root, paste0("out-", width)),
                pair$n)
            expect_identical(imported$index_dtype, previous$index_dtype)
            expect_identical(imported$file_identity, previous$file_identity)
        }
    }
})

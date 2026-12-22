test_that("installed provenance inventory is machine readable", {
    skip_if_not_installed("jsonlite")

    path <- system.file(
        "THIRD_PARTY_DEPENDENCIES.json",
        package = "fastEmbedR"
    )
    expect_true(nzchar(path))
    expect_true(file.exists(path))

    inventory <- jsonlite::fromJSON(path, simplifyVector = FALSE)
    expect_identical(inventory$package$name, "fastEmbedR")
    expect_identical(inventory$package$license_spdx, "MIT")

    ids <- vapply(inventory$components, `[[`, character(1L), "id")
    expect_false(anyDuplicated(ids) > 0L)
    expect_true(all(c(
        "faiss", "faiss-mlx", "faissr", "fastembed-extra", "applesiliconfft",
        "cuvs", "raft", "cuda-toolkit", "apple-frameworks"
    ) %in% ids))

    expect_identical(
        inventory$components[[match("faissr", ids)]]$classification,
        "required_r_dependency"
    )
    expect_identical(
        inventory$components[[match("fastembed-extra", ids)]]$repository,
        "https://github.com/tkcaccia/fastEmbed-extra"
    )

    relationships <- vapply(
        inventory$components,
        `[[`,
        character(1L),
        "classification"
    )
    expect_true(all(
        relationships %in% names(inventory$classification_definitions)
    ))
})

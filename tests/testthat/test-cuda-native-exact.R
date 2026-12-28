test_that("native exact CUDA KNN works without GPU Faiss", {
    skip_if_not(faissR::cuda_available())
    skip_if(faissR::faiss_gpu_available())
    expect_true(fastembedr_cuda_knn_available(require_faiss = FALSE))
    expect_false(fastembedr_cuda_knn_available())
    x <- matrix(seq_len(32L)^2, ncol = 1L)
    check <- function(result, ids) {
        expect_identical(result$backend_used, "cuda_native_exact_gpu")
        expect_identical(result$result_residency, "cuda")
        expect_false(isTRUE(result$cpu_fallback))
        expect_true(isTRUE(result$exact))
        host <- faissR::gpu_knn_to_host(result)
        expect_equal(as.integer(host$indices), ids)
    }
    expect_error(run_faissr_cuda_resident_exact(x, 1L, "euclidean", 0.99,
        retain_data = TRUE), "Retained CUDA KNN data are unavailable")
    result <- run_faissr_cuda_embedding_knn(x, 1L, "exact", "euclidean",
        "double", 0.99, prefer_resident = TRUE, retain_data = TRUE)
    expect_null(result$data_ptr)
    check(result, c(2L, seq_len(31L)))
    query <- x[c(2L, 4L), , drop = FALSE]
    found <- run_faissr_cuda_query_knn(x, query, 1L, "exact",
        "euclidean", "double", 0.99, TRUE)
    check(found, c(2L, 4L))
    expect_error(run_faissr_cuda_resident_ivf(x, 1L, "euclidean", 0.99),
        "CUDA KNN is unavailable")
})

test_that("native CUDA t-SNE uses device PCA without a Faiss feature copy", {
    skip_if_not(faissR::cuda_available() && embedding_cuda_available_cpp())
    skip_if(faissR::faiss_gpu_available())
    set.seed(57L)
    x <- matrix(rnorm(128L * 32L), nrow = 128L)
    fit <- fastEmbedR::tsne(x, backend = "cuda", perplexity = 5, seed = 57L,
        early_exaggeration_iter = 1L, n_iter = 2L, auto_config = FALSE)
    expect_identical(fit$parameters$nn_engine, "cuda_native_exact_gpu")
    expect_match(fit$parameters$initialization, "^pca_cuda_.*_device$")
    expect_equal(dim(fit$layout), c(128L, 2L))
    expect_true(all(is.finite(as.matrix(fit$layout))))
})

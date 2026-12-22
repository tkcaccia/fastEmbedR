#' Dimensionality reduction and graph clustering with fastEmbedR
#'
#' Use [pca()] for principal components, [tsne()] and [umap()] for
#' nonlinear embeddings, and [graph_cluster()] for Louvain or Leiden
#' communities. Use [precompute_knn()] to share neighbors across fits.
#'
#' @details
#' [evaluate_embedding()] compares an embedding with the input data.
#' Specify the same evaluation rows and neighborhood sizes to compare fits.
#' [summary()][fastembedr_fit_summary] reports the settings and backend.
#'
#' For data stored on disk, see [massive_matrix()] and [massive_read_rows()].
#' Set the backend and worker limit in each call or through
#' `options(backend = "cpu", n.cores = 2L)`. Explicit arguments take
#' precedence over session options.
#'
#' @seealso [knn_graph()], [transform_tsne()], [select_landmarks()]
#' @keywords internal
"_PACKAGE"

utils::globalVariables(c(
    "landmark_refinement_epoch_count",
    "landmark_tsne_transform_resident_cuda_cpp",
    "landmark_tsne_transform_resident_metal_cpp",
    "run_native_knn_optimizer",
    "transform_tsne_cuda_cpp"
))

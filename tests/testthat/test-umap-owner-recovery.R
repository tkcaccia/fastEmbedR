test_that("a final UMAP checkpoint needs no further CUDA owner work", {
    plan <- list(devices = 0:1, n_epochs = 200L, edge_capacity = 8L)
    recover <- function(epoch, wall) {
        result <- list(nrow = 16L, ncol = 2L, resources = list(),
            parameters = list(resumed_from_epoch = epoch))
        built <- list(backend_used = "native_cuda_umap_coordinated_nccl",
            devices = 0:1, owner_wall_seconds = wall,
            per_device_edge_visits = c(0, 0), per_device_row_visits = c(0, 0))
        massive_umap_cuda_result(result, plan, built, "memory")
    }
    recovered <- recover(200L, 0)
    expect_identical(recovered$resources$owner_wall_seconds, 0)
    expect_identical(recovered$resources$per_device_edge_visits, c(0, 0))
    expect_identical(recovered$resources$per_device_row_visits, c(0, 0))
    expect_identical(recovered$native_backend_used,
        "native_cuda_umap_coordinated_nccl")
    expect_error(recover(0L, 0), "owner wall time")
    expect_error(recover(175L, 0), "owner wall time")
    for (bad in list(NULL, NA_real_, Inf, -1, c(0, 0)))
        expect_error(recover(200L, bad), "owner wall time")
})

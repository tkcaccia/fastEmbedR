test_that("Metal head masks retain every independent update across blocks", {
    skip_if_not(embedding_metal_available_cpp())
    n <- 61L
    # Independent pairs give the same update in any thread execution order.
    # Leave a gap in the second ordering to force absolute head IDs.
    x <- cbind(seq_len(2L*n) / n, sin(seq_len(2L*n)))
    run <- function(head, tail) {
        init <- matrix(0, 2L*n, 2)
        init[c(head, tail), ] <- x
        off <- c(0L, cumsum(tabulate(head, nbins = 2L*n)))
        knn_embed_metal_csr_cpp(off, tail - 1L, rep(1, n), init,
            2L, 0L, .1, .1, 1, 1, 42L, 3L)
    }
    packed <- run(seq_len(n), n + seq_len(n))
    direct <- run(seq(1L, 2L*n, 2L), seq(2L, 2L*n, 2L))
    expect_identical(attr(packed, "metal_head_encoding"), "base_mask32")
    expect_identical(attr(direct, "metal_head_encoding"), "uint32")
    expect_equal(attr(packed, "metal_active_edge_bytes"), 2L * 264L)
    expect_equal(attr(direct, "metal_active_edge_bytes"), 12L * n)
    rows <- c(seq(1L, 2L*n, 2L), seq(2L, 2L*n, 2L))
    expect_identical(as.numeric(packed), as.numeric(direct[rows, ]))
    expect_true(all(rowSums((packed - x)^2) > 0))
})

# Keep package checks within CRAN's two-core limit. Development runs can
# exercise the larger worker counts on a dedicated host.
test_workers <- function(n) {
    if (identical(Sys.getenv("NOT_CRAN"), "true")) n else min(n, 2L)
}

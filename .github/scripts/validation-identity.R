# Record the libraries that will serve the validation calls.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 5L)
suppressPackageStartupMessages(library(fastEmbedR))
stopifnot(
    identical(normalizePath(find.package("fastEmbedR")),
              normalizePath(file.path(args[[5L]], "fastEmbedR"))),
    packageVersion("faissR") >= "0.1.3"
)
dependency <- utils::packageDescription("faissR")
pin <- utils::packageDescription("fastEmbedR")[["Remotes"]]
observed <- dependency[["RemoteSha"]]
if (is.null(observed)) observed <- dependency[["GithubSHA1"]]
if (is.null(observed)) observed <- NA_character_
if (length(pin) && !is.na(observed) &&
    !identical(pin, paste0("tkcaccia/faissR@", observed))) {
    stop("Installed faissR revision differs from the requested revision.")
}
dll <- function(pkg) getLoadedDLLs()[[pkg]][["path"]]
header <- system.file("include", "faissR_api_v1.h", package = "faissR",
                      mustWork = TRUE)
files <- c(args[[4L]], dll("fastEmbedR"), dll("faissR"), header)
stopifnot(length(files) == 4L, all(file.exists(files)))
hash <- unname(tools::sha256sum(files))
stopifnot(all(grepl("^[0-9a-f]{64}$", hash)))
utils::write.csv(data.frame(
    backend = args[[1L]], git_commit = args[[2L]], source_sha256 = args[[3L]],
    package_tar_sha256 = hash[1L], installed_dll_sha256 = hash[2L],
    faissR_version = dependency[["Version"]], faissR_commit = observed,
    faissR_dll_sha256 = hash[3L], faissR_header_sha256 = hash[4L]
), row.names = FALSE)

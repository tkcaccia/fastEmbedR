#include "ordered_provider/graph.h"

namespace {

std::string ordered_text(SEXP value, int i = 0, int count = 1) {
  if (TYPEOF(value) != STRSXP || XLENGTH(value) != count ||
      STRING_ELT(value, i) == NA_STRING)
    Rcpp::stop("Invalid ordered spectral descriptor text.");
  return Rcpp::as<std::string>(STRING_ELT(value, i));
}

double ordered_number(SEXP value, const char* name) {
  if ((TYPEOF(value) != INTSXP && TYPEOF(value) != REALSXP) ||
      XLENGTH(value) != 1 || Rf_isObject(value))
    Rcpp::stop(std::string(name) + " needs an unclassed numeric scalar.");
  return Rcpp::as<double>(value);
}

std::uint64_t ordered_count(SEXP value, const char* name) {
  return whole_number(ordered_number(value, name), name);
}

bool ordered_flag(SEXP value, const char* name) {
  if (TYPEOF(value) != LGLSXP || XLENGTH(value) != 1 || Rf_isObject(value) ||
      LOGICAL(value)[0] == NA_LOGICAL)
    Rcpp::stop(std::string(name) + " needs TRUE or FALSE.");
  return LOGICAL(value)[0] == TRUE;
}

fer_spectral_provider::Expected ordered_descriptor(SEXP descriptor) {
  namespace provider = fer_spectral_provider;
  if (TYPEOF(descriptor) != VECSXP || XLENGTH(descriptor) != 11 ||
      Rf_isObject(descriptor))
    Rcpp::stop("Invalid ordered spectral descriptor.");
  Rcpp::List spec(descriptor);
  const std::array<const char*, 11> fields{{
    "schema", "encoding", "rows", "edges", "frames", "bytes",
    "compressed_sha256", "csr_sha256", "graph_sha256", "repair_sha256",
    "workspace_cap"
  }};
  for (int i = 0; i < static_cast<int>(fields.size()); ++i)
    if (ordered_text(spec.names(), i, fields.size()) != fields[i])
      Rcpp::stop("Invalid ordered spectral descriptor field order.");
  if (ordered_text(spec[0]) != "fer-private-ordered-spectral-a2" ||
      ordered_text(spec[1]) != "split")
    Rcpp::stop("Ordered spectral compression requires A2 split anchors.");
  const SEXP csr = spec[7];
  provider::Expected expected{
    provider::Encoding::split, ordered_count(spec[2], "ordered rows"),
    ordered_count(spec[3], "ordered edges"),
    ordered_count(spec[4], "ordered frames"),
    ordered_count(spec[5], "ordered bytes"), ordered_text(spec[6]),
    {{ordered_text(csr, 0, 3), ordered_text(csr, 1, 3),
      ordered_text(csr, 2, 3)}}, ordered_text(spec[8]), ordered_text(spec[9])
  };
  provider::detail::verify_environment(expected);
  const auto literal = expected.frames *
      (provider::detail::ordinary_frame_header + 9) +
    expected.rows * sizeof(provider::Word) +
    expected.edges * 2 * sizeof(provider::Word);
  if (expected.bytes >= literal)
    Rcpp::stop("Ordered spectral input must be smaller than all-literal A2.");
  return expected;
}

Rcpp::List run_ordered_spectral(const std::string& path, SEXP descriptor,
    const std::string& output, SEXP dimensions_arg, SEXP iterations_arg,
    SEXP seed_arg, SEXP chunk_rows_arg, SEXP host_arg, SEXP cuda_arg,
    SEXP workers_arg, SEXP tail_arg, SEXP direct_arg, SEXP prefetch_arg) {
  namespace provider = fer_spectral_provider;
  using Clock = std::chrono::steady_clock;
  auto expected = ordered_descriptor(descriptor);
  const auto rows = expected.rows;
  const Rcpp::List spec(descriptor);
  const auto workspace = ordered_count(spec[10], "ordered workspace cap");
  const auto dimensions = ordered_count(dimensions_arg, "n_components");
  const auto iterations = ordered_count(iterations_arg, "spectral_n_iter");
  const auto chunk_rows = ordered_count(chunk_rows_arg, "chunk_rows");
  const auto seed = ordered_number(seed_arg, "seed");
  const auto host = ordered_count(host_arg, "memory_limit");
  const auto cuda = ordered_count(cuda_arg, "device_memory_limit");
  const auto workers = ordered_count(workers_arg, "decode_workers");
  const auto tail = ordered_count(tail_arg, "tail_cache_bytes");
  const bool direct = ordered_flag(direct_arg, "direct_io");
  const bool prefetch = ordered_flag(prefetch_arg, "prefetch");
  if ((dimensions != 2 && dimensions != 3) ||
      spectral_basis_columns(rows, static_cast<int>(dimensions)) <
        static_cast<int>(dimensions) ||
      !iterations || iterations > 1000 || !chunk_rows || chunk_rows > INT_MAX ||
      seed <= INT_MIN || seed > INT_MAX || std::floor(seed) != seed ||
      !host || !cuda || !workspace || workspace > host || tail > host ||
      !workers || workers > 16)
    Rcpp::stop("Invalid ordered CUDA spectral controls or limits.");
  if ((!direct && (tail || prefetch)) || (prefetch && workers < 2))
    Rcpp::stop("Ordered spectral tail and prefetch require direct input.");
  if (path.empty() || output.empty() || path.find('\0') != std::string::npos ||
      output.find('\0') != std::string::npos)
    Rcpp::stop("Ordered spectral needs explicit graph and output paths.");
  for (const std::string& name : {output, output + ".part"}) {
    struct stat existing{};
    if (::lstat(name.c_str(), &existing) == 0 || errno != ENOENT)
      Rcpp::stop("Ordered spectral output or .part path is not fresh.");
  }
  ordered_stream_timing::Ledger timings;
  const auto started = Clock::now();
  provider::Graph graph(path, std::move(expected), workspace,
    [] { Rcpp::checkUserInterrupt(); }, static_cast<int>(workers),
    direct, tail, &timings, prefetch);
  const auto& reads = graph.telemetry();
  if (reads.decode_workers != workers)
    Rcpp::stop("Requested ordered decode workers exceed workspace or frames.");
  if (!reads.split_frames ||
      reads.split_frames + reads.literal_frames != graph.identity().frames)
    Rcpp::stop("Ordered spectral input did not authenticate split frames.");
  const auto elapsed = std::chrono::duration<double>(Clock::now() - started);
  auto result = massive_spectral_stream<provider::Graph, false, true>(
    graph, std::false_type{}, "", "", "", static_cast<double>(rows), output,
    static_cast<int>(dimensions), static_cast<int>(iterations),
    static_cast<int>(seed), static_cast<int>(chunk_rows),
    static_cast<double>(host), false, true, static_cast<double>(cuda), 1,
    true, "");
  result["ordered_graph_open_seconds"] = elapsed.count();
  result["ordered_graph_decode_workers"] =
    static_cast<int>(reads.decode_workers);
  result["ordered_graph_auth_workers"] = static_cast<int>(reads.decode_workers);
  result["ordered_graph_archive_sha256"] = graph.identity().compressed_sha256;
  const auto& csr = graph.identity().csr_sha256;
  result["ordered_graph_csr_sha256"] = Rcpp::CharacterVector::create(
    csr[0], csr[1], csr[2]);
  result["ordered_graph_reads"] = List::create(
    Rcpp::Named("authenticated_bytes") =
      static_cast<double>(reads.authenticated_input_bytes),
    Rcpp::Named("split_frames") = static_cast<double>(reads.split_frames),
    Rcpp::Named("literal_frames") = static_cast<double>(reads.literal_frames),
    Rcpp::Named("decoded_frames") =
      static_cast<double>(reads.frames_decoded_after_open),
    Rcpp::Named("requested_payload_bytes") =
      static_cast<double>(reads.requested_compressed_payload_bytes),
    Rcpp::Named("paired_edges") =
      static_cast<double>(reads.paired_output_edges),
    Rcpp::Named("frame_cache_hits") = static_cast<double>(reads.cache_hits),
    Rcpp::Named("row_prefix_reads") =
      static_cast<double>(reads.row_prefix_reads),
    Rcpp::Named("row_prefix_requested_bytes") =
      static_cast<double>(reads.row_prefix_requested_bytes),
    Rcpp::Named("encoded_frame_reads") =
      static_cast<double>(reads.encoded_frame_reads),
    Rcpp::Named("encoded_frame_requested_bytes") =
      static_cast<double>(reads.encoded_frame_requested_bytes));
  if (const auto* io = graph.direct_io()) {
    result["ordered_graph_direct_io"] = List::create(
      Rcpp::Named("requested_cache_ceiling_bytes") = static_cast<double>(tail),
      Rcpp::Named("charged_cache_bytes") =
        static_cast<double>(io->charged_bytes()),
      Rcpp::Named("cache_fill_file_bytes") =
        static_cast<double>(io->cache_fill_bytes()),
      Rcpp::Named("cache_hit_logical_bytes") =
        static_cast<double>(io->cache_hit_bytes()),
      Rcpp::Named("direct_pread_returned_bytes") =
        static_cast<double>(io->direct_read_bytes()));
  }
  return result;
}

}  // namespace

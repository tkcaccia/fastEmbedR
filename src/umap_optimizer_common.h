#ifndef FASTEMBEDR_UMAP_OPTIMIZER_COMMON_H
#define FASTEMBEDR_UMAP_OPTIMIZER_COMMON_H

#include <cstdint>
#include <utility>

std::pair<double, double> fastembedr_fit_umap_curve(
    double spread, double min_dist);
std::pair<double, double> fastembedr_umap_curve(double min_dist);
double fastembedr_umap_pow(double value, double exponent);
std::uint64_t fastembedr_umap_negative_vertex(std::uint64_t n, int seed,
    int epoch, std::uint64_t edge, int sample);

#endif

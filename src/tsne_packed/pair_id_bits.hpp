#ifndef FASTEMBEDR_PAIR_ID_BITS_HPP
#define FASTEMBEDR_PAIR_ID_BITS_HPP

#include <cstdint>

namespace pairtiles {

inline unsigned id_bit_width(std::uint64_t value) {
    unsigned bits = 0;
    while (value) {
        value >>= 1;
        ++bits;
    }
    return bits;
}

#if defined(__CUDACC__)
#define FER_PAIR_HOST_DEVICE __host__ __device__
#else
#define FER_PAIR_HOST_DEVICE
#endif

FER_PAIR_HOST_DEVICE inline std::uint64_t read_id_bytes(
    const unsigned char* data, std::uint64_t bit, unsigned width) {
    std::uint64_t value = 0;
    unsigned used = 0;
    while (used < width) {
        const auto shift = static_cast<unsigned>(bit % 8);
        const auto left = width - used;
        const auto take = left < 8 - shift ? left : 8 - shift;
        const auto mask = (1u << take) - 1;
        value |= std::uint64_t((data[bit / 8] >> shift) & mask) << used;
        bit += take;
        used += take;
    }
    return value;
}

FER_PAIR_HOST_DEVICE inline std::uint64_t read_id_words(
    const std::uint32_t* data, std::uint64_t bit, unsigned width) {
    if (!width) return 0;
    const auto word = bit / 32;
    const unsigned shift = static_cast<unsigned>(bit % 32);
    const unsigned end = shift + width;
    std::uint64_t value = data[word];
    if (end > 32) value |= std::uint64_t(data[word + 1]) << 32;
    value >>= shift;
    if (end > 64) value |= std::uint64_t(data[word + 2]) << (64 - shift);
    return width == 64 ? value : value & ((std::uint64_t{1} << width) - 1);
}

#undef FER_PAIR_HOST_DEVICE
}  // namespace pairtiles
#endif

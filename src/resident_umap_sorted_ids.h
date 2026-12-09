/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace packed_neighbors {

using Count = std::uint64_t;
using Bytes = std::vector<std::uint8_t>;

inline unsigned bit_width(Count x) {
    return x ? 64u - static_cast<unsigned>(__builtin_clzll(x)) : 0u;
}

class SortedIds {
    static constexpr Count max_entries = Count{1} << 20;
    const Count rows_, entries_;
    const unsigned width_, lower_;
    const Count low_bytes_, high_bits_;
    const bool elias_fano_;

    static Count bytes(Count bits) { return (bits + 7) / 8; }

    static Count checked_entries(Count rows, Count entries) {
        if (rows == 0 || entries > rows || entries > max_entries)
            throw std::invalid_argument("Invalid sorted neighbor frame shape");
        return entries;
    }

    static void write(Bytes& out, Count bit, unsigned width, Count value) {
        while (width != 0) {
            const auto shift = static_cast<unsigned>(bit % 8);
            const auto take = width < 8 - shift ? width : 8 - shift;
            const auto mask = (1u << take) - 1;
            out[bit / 8] |= static_cast<std::uint8_t>((value & mask) << shift);
            value >>= take;
            bit += take;
            width -= take;
        }
    }

    static Count read(const std::uint8_t* in, Count bit, unsigned width) {
        Count value = 0;
        unsigned placed = 0;
        while (placed < width) {
            const auto shift = static_cast<unsigned>(bit % 8);
            const auto remaining = width - placed;
            const auto take = remaining < 8 - shift ? remaining : 8 - shift;
            const auto mask = (1u << take) - 1;
            value |= Count((in[bit / 8] >> shift) & mask) << placed;
            bit += take;
            placed += take;
        }
        return value;
    }

public:
    SortedIds(Count rows, Count entries)
        : rows_(rows), entries_(checked_entries(rows, entries)),
          width_(bit_width(rows_ - 1)),
          lower_(entries_ ? bit_width(rows_ / entries_) - 1 : 0),
          low_bytes_(bytes(entries_ * lower_)),
          high_bits_(entries_ ? ((rows_ - 1) >> lower_) + 1 + entries_ : 0),
          elias_fano_(low_bytes_ + bytes(high_bits_) <
                      bytes(entries_ * width_)) {}

    Count storage_bytes() const {
        return elias_fano_ ? low_bytes_ + bytes(high_bits_) :
            bytes(entries_ * width_);
    }

    bool uses_elias_fano() const { return elias_fano_; }

    void encode(const Count* ids, Bytes& out) const {
        out.assign(static_cast<std::size_t>(storage_bytes()), 0);
        for (Count i = 0; i < entries_; ++i) {
            const Count id = ids[i];
            if (id >= rows_ || (i && ids[i - 1] >= id))
                throw std::runtime_error(
                    "Neighbor frame is not strictly ordered");
            if (elias_fano_) {
                const auto low = id & ((Count{1} << lower_) - 1);
                write(out, i * lower_, lower_, low);
                write(out, low_bytes_ * 8 + (id >> lower_) + i, 1, 1);
            } else {
                write(out, i * width_, width_, id);
            }
        }
    }

    template<class Use>
    void decode(const std::uint8_t* encoded, Count size, Use consume) const {
        if (size != storage_bytes())
            throw std::runtime_error(
                "Sorted neighbor frame has the wrong extent");
        Count previous = 0;
        const auto visit = [&](Count i, Count id) {
            if (id >= rows_ || (i && id <= previous))
                throw std::runtime_error("Invalid sorted neighbor ID");
            previous = id;
            consume(id);
        };
        if (!elias_fano_) {
            require_zero_padding(encoded, 0, entries_ * width_);
            for (Count i = 0; i < entries_; ++i)
                visit(i, read(encoded, i * width_, width_));
            return;
        }
        require_zero_padding(encoded, 0, entries_ * lower_);
        require_zero_padding(encoded, low_bytes_, high_bits_);
        Count seen = 0;
        for (Count index = 0; index < bytes(high_bits_); ++index) {
            unsigned marks = encoded[low_bytes_ + index];
            while (marks) {
                const auto bit = static_cast<unsigned>(__builtin_ctz(marks));
                const auto high = index * 8 + bit - seen;
                if (seen >= entries_ || high > ((rows_ - 1) >> lower_))
                    throw std::runtime_error("Invalid Elias-Fano high bits");
                const auto low = read(encoded, seen * lower_, lower_);
                visit(seen, (high << lower_) | low);
                ++seen;
                marks &= marks - 1;
            }
        }
        if (seen != entries_)
            throw std::runtime_error("Missing Elias-Fano neighbor IDs");
    }

private:
    static void require_zero_padding(const std::uint8_t* encoded,
                                     Count first, Count bits) {
        if (bits % 8 && (encoded[first + bits / 8] >> (bits % 8)) != 0)
            throw std::runtime_error("Nonzero sorted neighbor padding");
    }
};

}  // namespace packed_neighbors

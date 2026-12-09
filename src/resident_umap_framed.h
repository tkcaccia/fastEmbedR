/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "resident_umap_pairs.h"
#include "resident_umap_sorted_ids.h"

#include <istream>
#include <ostream>

namespace resident_umap::framed {

constexpr char magic[] = "FERUMAP3";
constexpr Count frame_edges_limit = 1u << 18;
constexpr Count row_block_limit = 1u << 20;
constexpr Count command_limit = 1u << 16;
constexpr Count max_command_bytes = 3 * command_limit;
constexpr unsigned weight_width = 30;
constexpr Id weight_one = 0x3f800000u;
constexpr Id negative_zero = 0x80000000u;
constexpr Id signed_zero_token = 0x3fffffffu;
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4,
              "Resident UMAP frames require IEEE binary32 weights");

inline void read_bytes(std::istream& in, void* target, std::size_t size) {
    if (!in.read(static_cast<char*>(target), size))
        throw std::runtime_error("Truncated resident UMAP graph frame");
}

inline void write_bytes(std::ostream& out, const void* source,
                        std::size_t size) {
    if (!out.write(static_cast<const char*>(source), size))
        throw std::runtime_error("Cannot write resident UMAP graph frame");
}

inline void write_word(std::ostream& out, Count word) {
    unsigned char bytes[8];
    for (unsigned i = 0; i < 8; ++i) bytes[i] = word >> (8 * i);
    write_bytes(out, bytes, sizeof(bytes));
}

inline Count read_word(std::istream& in) {
    unsigned char bytes[8];
    read_bytes(in, bytes, sizeof(bytes));
    Count word = 0;
    for (unsigned i = 0; i < 8; ++i) word |= Count(bytes[i]) << (8 * i);
    return word;
}

inline void validate_extent(Count rows, Count endpoint_bytes) {
    if (!rows || rows > exact_integer_limit ||
        (endpoint_bytes != 4 && endpoint_bytes != 8) ||
        (endpoint_bytes == 4 && rows > std::numeric_limits<Id>::max()))
        throw std::runtime_error("Invalid resident UMAP graph frame shape");
}

inline void validate_shape(Count rows, Count edges, Count endpoint_bytes) {
    validate_extent(rows, endpoint_bytes);
    if (edges > exact_integer_limit || edges % 2)
        throw std::runtime_error("Invalid resident UMAP graph edge count");
}

inline void write_header(std::ostream& out, Count rows, Count edges,
                         Count endpoint_bytes) {
    validate_shape(rows, edges, endpoint_bytes);
    write_bytes(out, magic, sizeof(magic) - 1);
    write_word(out, rows);
    write_word(out, edges);
    write_word(out, endpoint_bytes);
}

inline Id weight_code(float value) {
    const Id bits = float_bits(value);
    if (bits == negative_zero) return signed_zero_token;
    if (bits > weight_one)
        throw std::runtime_error("Invalid resident UMAP graph weight");
    return bits;
}

inline float code_weight(Id code) {
    if (code == signed_zero_token) return bits_float(negative_zero);
    if (code > weight_one)
        throw std::runtime_error("Invalid resident UMAP graph weight code");
    return bits_float(code);
}

inline Count bit_bytes(Count items, unsigned bits) {
    return (items * bits + 7) / 8;
}

inline Count max_id_bytes(Count arcs, unsigned vertex_width, Count commands) {
    return bit_bytes(arcs, vertex_width) + commands;
}

inline Count fingerprint(const std::vector<unsigned char>& commands,
                         const std::vector<unsigned char>& ids,
                         const std::vector<unsigned char>& weights) {
    Count value = 14695981039346656037ULL;
    for (const auto* input : {&commands, &ids, &weights}) {
        for (auto byte : *input) value = (value ^ byte) * 1099511628211ULL;
    }
    return value;
}

class BitWriter {
    std::vector<unsigned char>& bytes;
    Count pending = 0;
    unsigned n_bits = 0;

public:
    explicit BitWriter(std::vector<unsigned char>& output) : bytes(output) {}

    void put(Count word, unsigned bits) {
        pending |= word << n_bits;
        n_bits += bits;
        while (n_bits >= 8) {
            bytes.push_back(static_cast<unsigned char>(pending));
            pending >>= 8;
            n_bits -= 8;
        }
    }

    void finish() {
        if (n_bits) bytes.push_back(static_cast<unsigned char>(pending));
        pending = 0;
        n_bits = 0;
    }
};

class BitReader {
    const std::vector<unsigned char>& bytes;
    std::size_t next = 0;
    Count pending = 0;
    unsigned n_bits = 0;

public:
    explicit BitReader(const std::vector<unsigned char>& input)
        : bytes(input) {}

    Count get(unsigned bits) {
        while (n_bits < bits) {
            if (next >= bytes.size())
                throw std::runtime_error("Truncated UMAP frame payload");
            pending |= Count(bytes[next++]) << n_bits;
            n_bits += 8;
        }
        const Count word = pending & mask(bits);
        pending >>= bits;
        n_bits -= bits;
        return word;
    }

    bool finished() const { return next == bytes.size() && !pending; }
};

class Writer {
    std::ostream& out;
    const Count rows, edges, end_row, first_arc;
    const unsigned vertex_width;
    std::vector<unsigned char> commands, ids, weights, encoded;
    std::vector<Count> fragment;
    BitWriter bits;
    Count row, frame_row, frame_arc;
    Count n_commands = 0, n_frame_edges = 0, n_edges = 0;
    Count last_tail = 0;
    bool has_tail = false, finished = false;

    void flush() {
        if (!n_commands) return;
        bits.finish();
        write_word(out, frame_row);
        write_word(out, frame_arc);
        write_word(out, n_commands);
        write_word(out, commands.size());
        write_word(out, n_frame_edges);
        write_word(out, ids.size());
        write_word(out, fingerprint(commands, ids, weights));
        write_bytes(out, commands.data(), commands.size());
        if (!ids.empty()) write_bytes(out, ids.data(), ids.size());
        if (!weights.empty()) write_bytes(out, weights.data(), weights.size());
        commands.clear();
        ids.clear();
        weights.clear();
        n_commands = n_frame_edges = 0;
        frame_row = row;
        frame_arc = first_arc + n_edges;
    }

    void row_command(bool end) {
        const Count count = fragment.size();
        if (count) {
            packed_neighbors::SortedIds codec(rows, count);
            codec.encode(fragment.data(), encoded);
            ids.insert(ids.end(), encoded.begin(), encoded.end());
            fragment.clear();
        }
        Count word = (count << 1) | Count(end);
        while (word >= 128) {
            commands.push_back(static_cast<unsigned char>(word | 128));
            word >>= 7;
        }
        commands.push_back(static_cast<unsigned char>(word));
        ++n_commands;
        if (end) {
            ++row;
            has_tail = false;
        }
        if (n_commands == command_limit || n_frame_edges == frame_edges_limit ||
            (end && row % row_block_limit == 0))
            flush();
    }

public:
    Writer(std::ostream& output, Count n_rows, Count n_arcs,
           Count endpoint_bytes, Count first_row, Count last_row,
           Count start_arc)
        : out(output), rows(n_rows), edges(n_arcs), end_row(last_row),
          first_arc(start_arc), vertex_width(width(n_rows ? n_rows - 1 : 0)),
          bits(weights), row(first_row), frame_row(first_row),
          frame_arc(start_arc) {
        validate_extent(rows, endpoint_bytes);
        if (first_row >= end_row || end_row > rows ||
            first_row % row_block_limit ||
            (end_row != rows && end_row % row_block_limit) ||
            first_arc > exact_integer_limit ||
            edges > exact_integer_limit - first_arc)
            throw std::runtime_error("Invalid resident UMAP graph row range");
        commands.reserve(max_command_bytes);
        ids.reserve(max_id_bytes(frame_edges_limit, vertex_width,
                                 command_limit));
        weights.reserve(bit_bytes(frame_edges_limit, weight_width));
    }

    Writer(std::ostream& output, Count n_rows, Count n_arcs,
           Count endpoint_bytes)
        : Writer(output, n_rows, n_arcs, endpoint_bytes, 0, n_rows, 0) {
        write_header(out, rows, edges, endpoint_bytes);
    }

    void add(Count head, Count tail, float weight) {
        if (finished || head < row || head >= end_row || tail >= rows ||
            head == tail || n_edges == edges)
            throw std::runtime_error("Invalid directed UMAP graph edge");
        while (row < head) row_command(true);
        if (has_tail && tail <= last_tail)
            throw std::runtime_error("Unsorted or duplicate UMAP endpoints");
        if (n_frame_edges == frame_edges_limit) row_command(false);
        fragment.push_back(tail);
        bits.put(weight_code(weight), weight_width);
        ++n_frame_edges;
        ++n_edges;
        last_tail = tail;
        has_tail = true;
    }

    void finish() {
        if (finished || n_edges != edges)
            throw std::runtime_error("Resident UMAP frame edge count differs");
        while (row < end_row) row_command(true);
        flush();
        out.flush();
        if (!out) throw std::runtime_error("Resident UMAP graph flush failed");
        finished = true;
    }
};

class Reader {
    std::istream& in;
    Count n_rows, n_edges, id_bytes;
    bool started = false;

public:
    explicit Reader(std::istream& input) : in(input) {
        char header[sizeof(magic) - 1];
        read_bytes(in, header, sizeof(header));
        if (std::memcmp(header, magic, sizeof(header)))
            throw std::runtime_error(
                "Invalid resident UMAP graph frame header");
        n_rows = read_word(in);
        n_edges = read_word(in);
        id_bytes = read_word(in);
        validate_shape(n_rows, n_edges, id_bytes);
    }

    Count rows() const { return n_rows; }
    Count edges() const { return n_edges; }
    Count endpoint_bytes() const { return id_bytes; }

    Count workspace_bytes() const {
        return max_command_bytes +
            max_id_bytes(frame_edges_limit, width(n_rows - 1), command_limit) +
            bit_bytes(frame_edges_limit, weight_width);
    }

    template<class Consume, class Interrupt>
    void visit(Consume consume, Interrupt interrupt) {
        if (started)
            throw std::runtime_error("UMAP framed reader is single pass");
        started = true;
        const unsigned vertex_width = width(n_rows - 1);
        std::vector<unsigned char> commands, ids, weights;
        commands.reserve(max_command_bytes);
        ids.reserve(max_id_bytes(frame_edges_limit, vertex_width,
                                 command_limit));
        weights.reserve(bit_bytes(frame_edges_limit, weight_width));
        Count row = 0, received = 0, last_tail = 0;
        bool has_tail = false;
        while (row < n_rows) {
            if (read_word(in) != row || read_word(in) != received)
                throw std::runtime_error("Discontinuous UMAP graph frame");
            const Count n_commands = read_word(in);
            const Count n_command_bytes = read_word(in);
            const Count n_frame_edges = read_word(in);
            const Count n_id_bytes = read_word(in);
            const Count checksum = read_word(in);
            if (!n_commands || n_commands > command_limit ||
                n_command_bytes < n_commands ||
                n_command_bytes > 3 * n_commands ||
                n_frame_edges > frame_edges_limit ||
                n_frame_edges > n_edges - received ||
                n_id_bytes > max_id_bytes(n_frame_edges, vertex_width,
                                          n_commands))
                throw std::runtime_error("Invalid UMAP graph frame extent");
            commands.resize(n_command_bytes);
            ids.resize(n_id_bytes);
            weights.resize(bit_bytes(n_frame_edges, weight_width));
            read_bytes(in, commands.data(), commands.size());
            if (!ids.empty()) read_bytes(in, ids.data(), ids.size());
            if (!weights.empty())
                read_bytes(in, weights.data(), weights.size());
            if (fingerprint(commands, ids, weights) != checksum)
                throw std::runtime_error("UMAP graph frame checksum differs");
            BitReader bits(weights);
            Count frame_remaining = n_frame_edges;
            const Count next_boundary =
                (row / row_block_limit + 1) * row_block_limit;
            std::size_t next = 0;
            Count id_offset = 0;
            for (Count command = 0; command < n_commands; ++command) {
                Count word = 0;
                unsigned shift = 0;
                for (;;) {
                    if (next >= commands.size() || shift > 14)
                        throw std::runtime_error("Invalid UMAP row command");
                    const auto byte = commands[next++];
                    word |= Count(byte & 127) << shift;
                    if (byte < 128) {
                        if (shift && !byte)
                            throw std::runtime_error(
                                "Noncanonical UMAP row command");
                        break;
                    }
                    shift += 7;
                }
                const Count length = word >> 1;
                const bool end = (word & 1) != 0;
                if (row >= std::min(n_rows, next_boundary) ||
                    length > frame_remaining ||
                    (!end && (!length || command + 1 != n_commands ||
                              n_frame_edges != frame_edges_limit)))
                    throw std::runtime_error("Invalid UMAP graph row extent");
                frame_remaining -= length;
                if (length) {
                    packed_neighbors::SortedIds codec(n_rows, length);
                    const auto size = codec.storage_bytes();
                    if (size > n_id_bytes - id_offset)
                        throw std::runtime_error(
                            "Truncated UMAP endpoint data");
                    codec.decode(ids.data() + id_offset, size, [&](Count tail) {
                        if (row == tail || (has_tail && tail <= last_tail))
                            throw std::runtime_error(
                                "Invalid UMAP graph endpoint");
                        consume(row, tail, code_weight(bits.get(weight_width)));
                        last_tail = tail;
                        has_tail = true;
                    });
                    id_offset += size;
                }
                if (end) {
                    ++row;
                    has_tail = false;
                }
            }
            if (next != commands.size() || id_offset != n_id_bytes ||
                frame_remaining || !bits.finished())
                throw std::runtime_error("Unexpected UMAP frame payload");
            received += n_frame_edges;
            interrupt();
        }
        if (received != n_edges || in.peek() != std::char_traits<char>::eof() ||
            in.bad())
            throw std::runtime_error("Unexpected trailing UMAP graph data");
    }
};

} // namespace resident_umap::framed

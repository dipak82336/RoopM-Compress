#pragma once
#ifndef COMPRESSOR_H
#define COMPRESSOR_H

#include "utils.h"

// ============================================================
//  Chunk-level operations (used internally)
// ============================================================

// BPE on a single chunk
std::vector<uint8_t> bpe_encode_chunk(const std::vector<uint8_t>& in,
                                       std::vector<BPERule>& rules);
std::vector<uint8_t> bpe_decode_chunk(const std::vector<uint8_t>& in,
                                       const std::vector<BPERule>& rules);

// LZ77 state (carries window across chunks)
struct LZ77State {
    // Rolling window: last LZ_WINDOW_SIZE bytes of output
    std::vector<uint8_t> window;
    // Hash table: head[h] = absolute position in (window + current chunk)
    // We use int32_t; positions are relative to current chunk start
    std::array<int32_t, LZ_HASH_SIZE> head;
    std::array<int32_t, LZ_WINDOW_SIZE> chain;

    LZ77State() {
        window.reserve(LZ_WINDOW_SIZE);
        head.fill(-1);
        chain.fill(-1);
    }
};

std::vector<LZToken> lz77_encode_chunk(const std::vector<uint8_t>& chunk,
                                        LZ77State& state,
                                        size_t max_chain = LZ_MAX_CHAIN);

std::vector<uint8_t> lz77_decode_chunk(const std::vector<LZToken>& tokens,
                                        std::vector<uint8_t>& window,
                                        size_t expected_out);

// Huffman encode/decode a stream of LZ tokens
struct EncodedChunk {
    std::vector<uint8_t> ll_bitlens;   // litlen bit-lengths
    std::vector<uint8_t> dist_bitlens; // dist bit-lengths
    uint16_t ll_alpha;
    uint8_t  dist_alpha;
    std::vector<uint8_t> ll_stream;
    std::vector<uint8_t> dist_stream;
    std::vector<uint8_t> extra_stream;
    uint32_t num_ll_syms;
    uint32_t num_dist_syms;
    uint32_t orig_chunk_size;   // before BPE
    uint32_t bpe_chunk_size;    // after BPE, before LZ
};

EncodedChunk    encode_chunk (const std::vector<uint8_t>& chunk_data);
std::vector<uint8_t> decode_chunk (const EncodedChunk& ec,
                                    std::vector<uint8_t>& lz_window);

// ============================================================
//  Top-level streaming compress / decompress
//  Writes/reads directly to/from files for unlimited size
// ============================================================
void compress_file  (const std::string& in_path,
                     const std::string& out_path);

void decompress_file(const std::string& in_path,
                     const std::string& out_path);

// In-memory versions (for small files, backward compat)
std::vector<uint8_t> compress  (const std::vector<uint8_t>& input);
std::vector<uint8_t> decompress(const std::vector<uint8_t>& input);

#endif
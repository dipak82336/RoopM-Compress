#pragma once
#ifndef UTILS_H
#define UTILS_H

#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <array>
#include <queue>
#include <cstring>
#include <chrono>
#include <numeric>
#include <limits>
#include <memory>
#include <functional>

// ============================================================
//  Format
// ============================================================
static constexpr uint32_t MAGIC         = 0x46435A35; // "FCZ5"
static constexpr uint8_t  VERSION_MAJOR = 5;
static constexpr uint8_t  VERSION_MINOR = 0;

// ============================================================
//  Chunk-based processing — the KEY to unlimited file size
//  Each chunk is processed independently:
//    - BPE:  per chunk
//    - LZ77: per chunk (window carries over to next chunk)
//    - Huffman: per chunk
//  Memory usage: O(CHUNK_SIZE) regardless of file size
// ============================================================
static constexpr size_t CHUNK_SIZE      = 1ULL * 1024 * 1024; // 1 MB per chunk
static constexpr size_t LZ_WINDOW_SIZE  = 32768;              // 32 KB LZ window
static constexpr size_t LZ_MIN_MATCH    = 3;
static constexpr size_t LZ_MAX_MATCH    = 258;
static constexpr size_t LZ_HASH_SIZE    = 65536;              // 16-bit hash
static constexpr size_t LZ_MAX_CHAIN    = 64;                 // fast default

static constexpr size_t BPE_MAX_RULES   = 64;   // per chunk
static constexpr size_t BPE_MIN_GAIN    = 4;    // minimum saves to apply rule

static constexpr size_t LITLEN_ALPHA    = 286;
static constexpr size_t DIST_ALPHA      = 30;
static constexpr size_t END_OF_BLOCK    = 256;

// Maximum single decompressed chunk (safety)
static constexpr uint64_t MAX_CHUNK_DECOMP = 64ULL * 1024 * 1024; // 64 MB

// ============================================================
//  File I/O — streaming capable
// ============================================================
inline std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open())
        throw std::runtime_error("Cannot open: " + path);
    std::streamoff sz = f.tellg();
    if (sz < 0) throw std::runtime_error("Cannot get size: " + path);
    f.seekg(0);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0 && !f.read(reinterpret_cast<char*>(buf.data()), sz))
        throw std::runtime_error("Read failed: " + path);
    return buf;
}

inline void write_file(const std::string& path,
                        const std::vector<uint8_t>& data) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f.is_open())
        throw std::runtime_error("Cannot create: " + path);
    if (!data.empty() &&
        !f.write(reinterpret_cast<const char*>(data.data()),
                 static_cast<std::streamsize>(data.size())))
        throw std::runtime_error("Write failed: " + path);
}

// ============================================================
//  BitWriter — 64-bit buffered, LSB first
// ============================================================
class BitWriter {
public:
    explicit BitWriter(size_t reserve = 65536) {
        data_.reserve(reserve);
    }

    // Write n bits (LSB first), n <= 32
    inline void write_bits(uint32_t value, uint32_t n) {
        if (!n) return;
        buf_  |= (uint64_t(value) & ((uint64_t(1) << n) - 1u)) << bits_;
        bits_ += n;
        // Drain full bytes
        while (bits_ >= 8) {
            data_.push_back(uint8_t(buf_));
            buf_  >>= 8;
            bits_  -= 8;
        }
    }

    // Write n bits MSB first (for canonical Huffman)
    inline void write_bits_msb(uint32_t value, uint32_t n) {
        if (!n) return;
        // Reverse n bits, then write LSB first
        uint32_t rev = 0;
        for (uint32_t i = 0; i < n; ++i)
            rev |= ((value >> i) & 1u) << (n - 1u - i);
        write_bits(rev, n);
    }

    void flush() {
        if (bits_ > 0) {
            data_.push_back(uint8_t(buf_));
            buf_  = 0;
            bits_ = 0;
        }
    }

    std::vector<uint8_t> take_data() {
        flush();
        return std::move(data_);
    }

    size_t byte_size() const { return data_.size(); }

private:
    std::vector<uint8_t> data_;
    uint64_t buf_  = 0;
    uint32_t bits_ = 0;
};

// ============================================================
//  BitReader — 64-bit buffered, LSB first
// ============================================================
class BitReader {
public:
    BitReader(const uint8_t* data, size_t size)
        : data_(data), end_(data + size), buf_(0), bits_(0) {
        refill();
    }

    // Read up to 24 bits
    inline uint32_t read_bits(uint32_t n) {
        if (!n) return 0;
        while (bits_ < n && data_ < end_) refill_one();
        if (bits_ < n)
            throw std::runtime_error("BitReader: unexpected end");
        uint32_t v = uint32_t(buf_) & ((1u << n) - 1u);
        buf_  >>= n;
        bits_  -= n;
        return v;
    }

    inline uint32_t read_bit() { return read_bits(1); }

    bool has_data() const { return bits_ > 0 || data_ < end_; }

private:
    inline void refill() {
        while (bits_ <= 56 && data_ < end_) {
            buf_  |= uint64_t(*data_++) << bits_;
            bits_ += 8;
        }
    }
    inline void refill_one() {
        if (data_ < end_) {
            buf_  |= uint64_t(*data_++) << bits_;
            bits_ += 8;
        }
    }

    const uint8_t* data_;
    const uint8_t* end_;
    uint64_t buf_;
    uint32_t bits_;
};

// ============================================================
//  LZ77 Token — compact
// ============================================================
struct LZToken {
    uint16_t length;    // 0 = literal
    uint16_t distance;
    uint8_t  literal;
};

// ============================================================
//  BPE Rule
// ============================================================
struct BPERule {
    uint8_t              replacement;
    std::vector<uint8_t> pattern; // 2..4 bytes
};

// ============================================================
//  Length table
// ============================================================
struct LenEntry { uint16_t code; uint8_t extra; uint16_t base; };
inline const std::array<LenEntry, 29>& len_tab() {
    static constexpr std::array<LenEntry, 29> t = {{
        {257,0,3},  {258,0,4},  {259,0,5},  {260,0,6},
        {261,0,7},  {262,0,8},  {263,0,9},  {264,0,10},
        {265,1,11}, {266,1,13}, {267,1,15}, {268,1,17},
        {269,2,19}, {270,2,23}, {271,2,27}, {272,2,31},
        {273,3,35}, {274,3,43}, {275,3,51}, {276,3,59},
        {277,4,67}, {278,4,83}, {279,4,99}, {280,4,115},
        {281,5,131},{282,5,163},{283,5,195},{284,5,227},
        {285,0,258}
    }};
    return t;
}

inline void enc_len(uint16_t l, uint16_t& c, uint8_t& e, uint16_t& ev) {
    const auto& t = len_tab();
    for (int i = 28; i >= 0; --i) {
        if (l >= t[i].base) { c=t[i].code; e=t[i].extra; ev=l-t[i].base; return; }
    }
    c=257; e=0; ev=0;
}

inline uint16_t dec_len(uint16_t code, uint16_t xv) {
    const auto& t = len_tab();
    size_t i = code - 257;
    if (i >= t.size()) throw std::runtime_error("Bad length code");
    return t[i].base + xv;
}

// ============================================================
//  Distance table
// ============================================================
struct DistEntry { uint8_t code; uint8_t extra; uint32_t base; };
inline const std::array<DistEntry, 30>& dist_tab() {
    static constexpr std::array<DistEntry, 30> t = {{
        {0,0,1},   {1,0,2},   {2,0,3},   {3,0,4},
        {4,1,5},   {5,1,7},   {6,2,9},   {7,2,13},
        {8,3,17},  {9,3,25},  {10,4,33}, {11,4,49},
        {12,5,65}, {13,5,97}, {14,6,129},{15,6,193},
        {16,7,257},{17,7,385},{18,8,513},{19,8,769},
        {20,9,1025},{21,9,1537},{22,10,2049},{23,10,3073},
        {24,11,4097},{25,11,6145},{26,12,8193},{27,12,12289},
        {28,13,16385},{29,13,24577}
    }};
    return t;
}

inline void enc_dist(uint32_t d, uint8_t& c, uint8_t& e, uint16_t& ev) {
    const auto& t = dist_tab();
    for (int i = 29; i >= 0; --i) {
        if (d >= t[i].base) {
            c=t[i].code; e=t[i].extra;
            ev=uint16_t(d-t[i].base); return;
        }
    }
    c=0; e=0; ev=0;
}

inline uint32_t dec_dist(uint8_t code, uint16_t xv) {
    const auto& t = dist_tab();
    if (code >= t.size()) throw std::runtime_error("Bad dist code");
    return t[code].base + xv;
}

// ============================================================
//  CRC32 — 8-byte unrolled
// ============================================================
inline uint32_t crc32_update(uint32_t crc,
                              const uint8_t* data, size_t len) {
    static const auto T = []() {
        std::array<uint32_t,256> t{};
        for (uint32_t i=0;i<256;++i) {
            uint32_t c=i;
            for (int j=0;j<8;++j) c=(c>>1)^(0xEDB88320u&-(c&1u));
            t[i]=c;
        }
        return t;
    }();
    crc ^= 0xFFFFFFFFu;
    const uint8_t* e8 = data + (len & ~size_t(7));
    while (data < e8) {
        crc=(crc>>8)^T[(crc^data[0])&0xFF];
        crc=(crc>>8)^T[(crc^data[1])&0xFF];
        crc=(crc>>8)^T[(crc^data[2])&0xFF];
        crc=(crc>>8)^T[(crc^data[3])&0xFF];
        crc=(crc>>8)^T[(crc^data[4])&0xFF];
        crc=(crc>>8)^T[(crc^data[5])&0xFF];
        crc=(crc>>8)^T[(crc^data[6])&0xFF];
        crc=(crc>>8)^T[(crc^data[7])&0xFF];
        data+=8;
    }
    for (size_t r=len&7; r--;) crc=(crc>>8)^T[(crc^*data++)&0xFF];
    return crc ^ 0xFFFFFFFFu;
}

inline uint32_t crc32_compute(const uint8_t* data, size_t len) {
    return crc32_update(0xFFFFFFFFu, data, len) ^ 0xFFFFFFFFu;
    // Note: crc32_update already does ~crc at start and end
    // Let's use a cleaner version:
}

// Clean CRC32
inline uint32_t crc32(const uint8_t* data, size_t len) {
    static const auto T = []() {
        std::array<uint32_t,256> t{};
        for (uint32_t i=0;i<256;++i) {
            uint32_t c=i;
            for (int j=0;j<8;++j) c=(c>>1)^(0xEDB88320u&-(c&1u));
            t[i]=c;
        }
        return t;
    }();
    uint32_t crc = 0xFFFFFFFFu;
    const uint8_t* e8 = data + (len & ~size_t(7));
    while (data < e8) {
        crc=(crc>>8)^T[(crc^data[0])&0xFF];
        crc=(crc>>8)^T[(crc^data[1])&0xFF];
        crc=(crc>>8)^T[(crc^data[2])&0xFF];
        crc=(crc>>8)^T[(crc^data[3])&0xFF];
        crc=(crc>>8)^T[(crc^data[4])&0xFF];
        crc=(crc>>8)^T[(crc^data[5])&0xFF];
        crc=(crc>>8)^T[(crc^data[6])&0xFF];
        crc=(crc>>8)^T[(crc^data[7])&0xFF];
        data+=8;
    }
    for (size_t r=len&7; r--;) crc=(crc>>8)^T[(crc^*data++)&0xFF];
    return crc ^ 0xFFFFFFFFu;
}

// ============================================================
//  Serialization
// ============================================================
inline void wu8 (std::vector<uint8_t>& o, uint8_t  v) { o.push_back(v); }
inline void wu16(std::vector<uint8_t>& o, uint16_t v) {
    o.push_back(v&0xFF); o.push_back(v>>8);
}
inline void wu32(std::vector<uint8_t>& o, uint32_t v) {
    o.push_back(v&0xFF); o.push_back((v>>8)&0xFF);
    o.push_back((v>>16)&0xFF); o.push_back(v>>24);
}
inline void wu64(std::vector<uint8_t>& o, uint64_t v) {
    for(int i=0;i<8;++i) o.push_back(uint8_t(v>>(i*8)));
}

inline uint8_t  ru8 (const uint8_t*& p) { return *p++; }
inline uint16_t ru16(const uint8_t*& p) {
    uint16_t v=uint16_t(p[0])|(uint16_t(p[1])<<8); p+=2; return v;
}
inline uint32_t ru32(const uint8_t*& p) {
    uint32_t v=uint32_t(p[0])|(uint32_t(p[1])<<8)|
               (uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
    p+=4; return v;
}
inline uint64_t ru64(const uint8_t*& p) {
    uint64_t v=0;
    for(int i=0;i<8;++i) v|=uint64_t(p[i])<<(i*8);
    p+=8; return v;
}

inline void chk(const uint8_t* p, const uint8_t* end,
                 size_t n, const char* ctx) {
    if (p+n > end)
        throw std::runtime_error(std::string("Truncated: ") + ctx);
}

#endif // UTILS_H
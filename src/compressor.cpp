#include "compressor.h"
#include <algorithm>
#include <cstring>
#include <cassert>

// ============================================================
//  BPE — per chunk, O(n) with flat arrays
// ============================================================

std::vector<uint8_t> bpe_encode_chunk(const std::vector<uint8_t>& in,
                                       std::vector<BPERule>& rules) {
    rules.clear();
    if (in.size() < 8) return in;

    // Track used bytes
    std::array<bool,256> used{};
    for (uint8_t b : in) used[b] = true;

    std::vector<uint8_t> data = in;

    // Static flat arrays — no heap allocation per round
    static thread_local std::array<uint32_t,65536> pfreq;
    static thread_local std::array<uint32_t,256>   e3freq;
    static thread_local std::array<uint32_t,256>   e4freq;

    for (size_t round = 0; round < BPE_MAX_RULES; ++round) {
        const size_t n = data.size();
        if (n < 4) break;

        // Find free byte
        int fb = -1;
        for (int i = 0; i < 256; ++i) if (!used[i]) { fb=i; break; }
        if (fb < 0) break;

        // Count pairs
        pfreq.fill(0);
        const uint8_t* p = data.data();
        for (size_t i = 0; i+1 < n; ++i)
            ++pfreq[(uint32_t(p[i])<<8)|p[i+1]];

        uint32_t bpair=0, bcnt=0;
        for (uint32_t i=0;i<65536;++i)
            if (pfreq[i]>bcnt) { bcnt=pfreq[i]; bpair=i; }

        if (bcnt < BPE_MIN_GAIN) break;
        int64_t sav2 = int64_t(bcnt) - 4;
        if (sav2 <= 0) break;

        uint8_t p0=uint8_t(bpair>>8), p1=uint8_t(bpair&0xFF);
        uint8_t rep=uint8_t(fb);

        // Try 3-byte extension
        e3freq.fill(0);
        for (size_t i=0;i+2<n;++i)
            if (p[i]==p0 && p[i+1]==p1) ++e3freq[p[i+2]];
        uint8_t b3=0; uint32_t c3=0;
        for (int i=0;i<256;++i) if(e3freq[i]>c3){c3=e3freq[i];b3=uint8_t(i);}
        int64_t sav3 = int64_t(c3)*2 - 5;

        if (sav3 > sav2 && c3 >= 3) {
            // Try 4-byte extension
            e4freq.fill(0);
            for (size_t i=0;i+3<n;++i)
                if(p[i]==p0&&p[i+1]==p1&&p[i+2]==b3) ++e4freq[p[i+3]];
            uint8_t b4=0; uint32_t c4=0;
            for (int i=0;i<256;++i) if(e4freq[i]>c4){c4=e4freq[i];b4=uint8_t(i);}
            int64_t sav4 = int64_t(c4)*3 - 6;

            if (sav4 > sav3 && c4 >= 2) {
                // Apply 4-byte rule
                rules.push_back({rep,{p0,p1,b3,b4}});
                used[rep]=true;
                std::vector<uint8_t> nd; nd.reserve(n - c4*3);
                for (size_t i=0;i<n;) {
                    if(i+3<n&&p[i]==p0&&p[i+1]==p1&&p[i+2]==b3&&p[i+3]==b4)
                        {nd.push_back(rep);i+=4;}
                    else nd.push_back(p[i++]);
                }
                data=std::move(nd); continue;
            }
            // Apply 3-byte rule
            rules.push_back({rep,{p0,p1,b3}});
            used[rep]=true;
            std::vector<uint8_t> nd; nd.reserve(n - c3*2);
            for (size_t i=0;i<n;) {
                if(i+2<n&&p[i]==p0&&p[i+1]==p1&&p[i+2]==b3)
                    {nd.push_back(rep);i+=3;}
                else nd.push_back(p[i++]);
            }
            data=std::move(nd); continue;
        }

        // Apply 2-byte rule
        rules.push_back({rep,{p0,p1}});
        used[rep]=true;
        std::vector<uint8_t> nd; nd.reserve(n - bcnt/2);
        for (size_t i=0;i<n;) {
            if(i+1<n&&p[i]==p0&&p[i+1]==p1){nd.push_back(rep);i+=2;}
            else nd.push_back(p[i++]);
        }
        data=std::move(nd);
    }
    return data;
}

std::vector<uint8_t> bpe_decode_chunk(const std::vector<uint8_t>& in,
                                       const std::vector<BPERule>& rules) {
    if (rules.empty()) return in;

    std::vector<uint8_t> src = in;
    std::vector<uint8_t> dst;

    for (int r = int(rules.size())-1; r >= 0; --r) {
        const auto& rule = rules[r];
        const uint8_t rr = rule.replacement;
        const uint8_t pl = uint8_t(rule.pattern.size());
        const uint8_t* pp = rule.pattern.data();

        // Count occurrences
        size_t occ = 0;
        for (uint8_t b : src) if (b==rr) ++occ;
        if (!occ) continue;

        dst.clear();
        dst.reserve(src.size() + occ*(pl-1));

        for (uint8_t b : src) {
            if (b == rr) {
                for (uint8_t j=0;j<pl;++j) dst.push_back(pp[j]);
            } else {
                dst.push_back(b);
            }
        }
        src.swap(dst);
    }
    return src;
}

// ============================================================
//  LZ77 — chunk-based with persistent window
//
//  KEY DESIGN:
//  - window[] holds the last LZ_WINDOW_SIZE bytes of previous output
//  - When encoding chunk i, we search BOTH the window AND the chunk
//  - This means cross-chunk matches work correctly
//  - Memory: O(LZ_WINDOW_SIZE + CHUNK_SIZE) = O(1.03 MB)
// ============================================================

// Fast 4-byte hash
static inline uint32_t lz_hash(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return (v * 2654435761u) >> 16; // 16-bit hash → 65536 entries
}

// Fast memory match
static inline size_t fast_match(const uint8_t* a, const uint8_t* b,
                                  size_t max_len) {
    size_t i = 0;
    while (i + 8 <= max_len) {
        uint64_t va, vb;
        std::memcpy(&va, a+i, 8);
        std::memcpy(&vb, b+i, 8);
        if (va != vb) {
            uint64_t diff = va ^ vb;
            // Count trailing zero bytes
            #if defined(_MSC_VER)
            unsigned long bit;
            _BitScanForward64(&bit, diff);
            return i + bit/8;
            #else
            return i + __builtin_ctzll(diff)/8;
            #endif
        }
        i += 8;
    }
    while (i < max_len && a[i]==b[i]) ++i;
    return i;
}

std::vector<LZToken> lz77_encode_chunk(const std::vector<uint8_t>& chunk,
                                        LZ77State& state,
                                        size_t max_chain) {
    if (chunk.empty()) return {};

    const size_t csz    = chunk.size();
    const size_t winsz  = state.window.size(); // 0..LZ_WINDOW_SIZE

    // Build a combined buffer: [window | chunk]
    // We don't copy — we use two-pointer arithmetic
    // Positions: 0..winsz-1 = window, winsz..winsz+csz-1 = chunk

    const uint8_t* wptr = state.window.data();
    const uint8_t* cptr = chunk.data();

    // Helper: get byte at absolute position
    auto get_byte = [&](size_t abs_pos) -> uint8_t {
        if (abs_pos < winsz) return wptr[abs_pos];
        return cptr[abs_pos - winsz];
    };

    // Helper: compare match starting at abs_pos against chunk[chunk_pos]
    auto do_match = [&](size_t abs_pos, size_t chunk_pos, size_t max_len) -> size_t {
        size_t i = 0;
        while (i < max_len) {
            uint8_t a = (abs_pos+i < winsz) ? wptr[abs_pos+i] : cptr[abs_pos+i-winsz];
            uint8_t b = cptr[chunk_pos + i];
            if (a != b) break;
            ++i;
        }
        return i;
    };

    std::vector<LZToken> tokens;
    tokens.reserve(csz / 3 + 64);

    // We process the chunk only (not the window)
    // Positions in chunk: 0..csz-1
    // Absolute positions: winsz..winsz+csz-1

    // Hash: maps hash → most recent absolute position
    // We use state.head and state.chain
    // Absolute positions in chain are relative to the CURRENT combined buffer

    // First, insert window positions into hash table
    // (only the last LZ_WINDOW_SIZE bytes, which is all of window)
    // Actually, the window positions are already in the hash table from
    // the previous chunk. We just need to process chunk positions.

    for (size_t ci = 0; ci < csz; ++ci) {
        size_t abs_pos = winsz + ci; // absolute position of this chunk byte

        size_t best_len  = 0;
        size_t best_dist = 0;

        if (ci + 2 < csz) { // need at least 3 bytes ahead for min match
            uint32_t h = lz_hash(cptr + ci);
            int32_t  mp = state.head[h & (LZ_HASH_SIZE-1)];

            size_t steps = 0;
            // Minimum absolute position we can reference (window constraint)
            size_t min_abs = (abs_pos >= LZ_WINDOW_SIZE)
                             ? abs_pos - LZ_WINDOW_SIZE : 0;

            while (mp >= int32_t(min_abs) && mp >= 0 && steps < max_chain) {
                size_t m = size_t(mp);
                size_t dist = abs_pos - m;
                if (dist == 0 || dist > LZ_WINDOW_SIZE) break;

                // Quick check: first byte match
                uint8_t first = (m < winsz) ? wptr[m] : cptr[m - winsz];
                if (first == cptr[ci]) {
                    size_t max_l = std::min(LZ_MAX_MATCH, csz - ci);
                    size_t l = do_match(m, ci, max_l);

                    if (l > best_len) {
                        best_len  = l;
                        best_dist = dist;
                        if (l == max_l) break;
                    }
                }

                // Follow chain
                size_t chain_idx = m & (LZ_WINDOW_SIZE-1);
                int32_t prev = state.chain[chain_idx];
                if (prev >= mp) break; // loop guard
                mp = prev;
                ++steps;
            }

            // Insert current position into hash table
            size_t chain_idx = abs_pos & (LZ_WINDOW_SIZE-1);
            state.chain[chain_idx] = state.head[h & (LZ_HASH_SIZE-1)];
            state.head[h & (LZ_HASH_SIZE-1)] = int32_t(abs_pos);
        }

        LZToken tok{};
        if (best_len >= LZ_MIN_MATCH) {
            tok.length   = uint16_t(best_len);
            tok.distance = uint16_t(best_dist);
            tok.literal  = 0;
            tokens.push_back(tok);

            // Skip ahead, inserting hash entries for skipped positions
            for (size_t k = 1; k < best_len && ci+k+2 < csz; ++k) {
                uint32_t hk = lz_hash(cptr + ci + k);
                size_t ak   = winsz + ci + k;
                size_t ck   = ak & (LZ_WINDOW_SIZE-1);
                state.chain[ck] = state.head[hk & (LZ_HASH_SIZE-1)];
                state.head[hk & (LZ_HASH_SIZE-1)] = int32_t(ak);
            }
            ci += best_len - 1; // -1 because loop does ++ci
        } else {
            tok.length   = 0;
            tok.distance = 0;
            tok.literal  = cptr[ci];
            tokens.push_back(tok);
        }
    }

    // Update window: append chunk, keep last LZ_WINDOW_SIZE bytes
    state.window.insert(state.window.end(), chunk.begin(), chunk.end());
    if (state.window.size() > LZ_WINDOW_SIZE) {
        size_t excess = state.window.size() - LZ_WINDOW_SIZE;
        state.window.erase(state.window.begin(),
                            state.window.begin() + excess);
    }

    return tokens;
}

std::vector<uint8_t> lz77_decode_chunk(const std::vector<LZToken>& tokens,
                                        std::vector<uint8_t>& window,
                                        size_t expected_out) {
    std::vector<uint8_t> out;
    out.reserve(expected_out > 0 ? expected_out : tokens.size() * 2);

    for (const auto& tok : tokens) {
        if (tok.length == 0) {
            out.push_back(tok.literal);
        } else {
            uint32_t dist = tok.distance;
            uint16_t len  = tok.length;

            if (dist == 0)
                throw std::runtime_error("LZ77 decode: zero distance");
            if (len < LZ_MIN_MATCH || len > LZ_MAX_MATCH)
                throw std::runtime_error("LZ77 decode: bad length "
                                          + std::to_string(len));

            // Reference can be in window OR in current output
            size_t total_back = out.size() + window.size();
            if (dist > total_back)
                throw std::runtime_error("LZ77 decode: dist "
                    + std::to_string(dist) + " > available "
                    + std::to_string(total_back));

            // Pre-size output
            size_t out_start = out.size();
            out.resize(out_start + len);
            uint8_t* dst = out.data() + out_start;

            for (uint16_t i = 0; i < len; ++i) {
                size_t back = size_t(dist) - i;
                // back goes from dist down to dist-len+1
                // We need the byte at position (out.size_before + i) - dist
                // = out_start + i - dist
                // But dist can be > out_start (reaches into window)
                size_t ref_pos_in_out = out_start + i;
                if (dist > ref_pos_in_out) {
                    // In window
                    size_t win_idx = window.size() - (dist - ref_pos_in_out);
                    if (win_idx >= window.size())
                        throw std::runtime_error("LZ77 decode: window OOB");
                    dst[i] = window[win_idx];
                } else {
                    // In current output
                    dst[i] = out[ref_pos_in_out - dist];
                }
            }
        }
    }

    // Update window
    window.insert(window.end(), out.begin(), out.end());
    if (window.size() > LZ_WINDOW_SIZE) {
        size_t excess = window.size() - LZ_WINDOW_SIZE;
        window.erase(window.begin(), window.begin() + excess);
    }

    return out;
}

// ============================================================
//  Huffman — reliable canonical implementation
// ============================================================

namespace {

struct HCode { uint32_t code; uint8_t len; };

// Build canonical Huffman from frequency table
// Returns per-symbol codes
std::vector<HCode> huff_build(const std::vector<uint64_t>& freq,
                               size_t alpha) {
    static constexpr int MAX_BITS = 15;
    std::vector<uint8_t> bl(alpha, 0);

    size_t active = 0;
    for (size_t i=0;i<alpha;++i) if(freq[i]) ++active;

    if (!active) return std::vector<HCode>(alpha,{0,0});
    if (active==1) {
        std::vector<HCode> c(alpha,{0,0});
        for (size_t i=0;i<alpha;++i) if(freq[i]){c[i]={0,1};break;}
        return c;
    }

    // Build Huffman tree (index-based, no pointer invalidation)
    struct Node { uint64_t f; int32_t s,l,r; };
    std::vector<Node> ns;
    ns.reserve(alpha*2 + 4);

    // Min-heap of indices into ns[]
    auto cmp = [&ns](int32_t a, int32_t b){ return ns[a].f > ns[b].f; };
    std::priority_queue<int32_t,std::vector<int32_t>,decltype(cmp)> pq(cmp);

    for (size_t i=0;i<alpha;++i) {
        if (!freq[i]) continue;
        int32_t idx = int32_t(ns.size());
        ns.push_back({freq[i],int32_t(i),-1,-1});
        pq.push(idx);
    }

    while (pq.size() > 1) {
        int32_t a=pq.top();pq.pop();
        int32_t b=pq.top();pq.pop();
        int32_t p=int32_t(ns.size());
        ns.push_back({ns[a].f+ns[b].f,-1,a,b});
        pq.push(p);
    }

    // DFS to assign depths
    int32_t root = pq.top();
    struct Fr{int32_t ni;int d;};
    std::vector<Fr> stk; stk.reserve(64);
    stk.push_back({root,0});
    while (!stk.empty()) {
        auto [ni,d] = stk.back(); stk.pop_back();
        const Node& nd = ns[ni];
        if (nd.s >= 0) {
            bl[nd.s] = uint8_t(std::min(d, MAX_BITS));
        } else {
            if (nd.l>=0) stk.push_back({nd.l,d+1});
            if (nd.r>=0) stk.push_back({nd.r,d+1});
        }
    }

    // Kraft fixup (handles clamped codes)
    auto kraft = [&]() -> int64_t {
        int64_t s=0;
        for (size_t i=0;i<alpha;++i) if(bl[i]) s+=int64_t(1)<<(MAX_BITS-bl[i]);
        return s;
    };
    int64_t target = int64_t(1)<<MAX_BITS;
    for (int iter=0; iter<5000 && kraft()!=target; ++iter) {
        int64_t k = kraft();
        if (k > target) {
            // Increase length of shortest, lowest-freq symbol
            uint8_t md=MAX_BITS;
            for (size_t i=0;i<alpha;++i) if(bl[i]&&bl[i]<md) md=bl[i];
            uint64_t lf=UINT64_MAX; size_t li=0;
            for (size_t i=0;i<alpha;++i)
                if(bl[i]==md&&freq[i]<lf){lf=freq[i];li=i;}
            if (bl[li]<MAX_BITS) bl[li]++;
        } else {
            // Decrease length of deepest, highest-freq symbol
            uint8_t md=0;
            for (size_t i=0;i<alpha;++i) if(bl[i]>md) md=bl[i];
            uint64_t hf=0; size_t hi=0;
            for (size_t i=0;i<alpha;++i)
                if(bl[i]==md&&freq[i]>hf){hf=freq[i];hi=i;}
            if (md>1) bl[hi]--;
        }
    }

    // Build canonical codes
    std::array<uint32_t,16> blc{},nc{};
    for (size_t i=0;i<alpha;++i) if(bl[i]) blc[bl[i]]++;
    uint32_t c=0;
    for (int b=1;b<=MAX_BITS;++b){c=(c+blc[b-1])<<1;nc[b]=c;}

    std::vector<HCode> codes(alpha,{0,0});
    for (size_t i=0;i<alpha;++i) {
        if (bl[i]) { codes[i].len=bl[i]; codes[i].code=nc[bl[i]]++; }
    }
    return codes;
}

// Huffman decoder — index-based tree (no iterator invalidation)
struct HuffDec {
    struct Node { int32_t ch[2]; int32_t sym; };
    std::vector<Node> tree;
    bool ready = false;

    void build(const uint8_t* bls, size_t alpha) {
        tree.clear();
        tree.reserve(alpha * 2 + 4);
        tree.push_back({{-1,-1},-1});
        ready = false;

        std::array<uint32_t,16> blc{},nc{};
        for (size_t i=0;i<alpha;++i) if(bls[i]) blc[bls[i]]++;
        uint32_t c=0;
        for (int b=1;b<=15;++b){c=(c+blc[b-1])<<1;nc[b]=c;}

        for (size_t sym=0;sym<alpha;++sym) {
            uint8_t len=bls[sym];
            if (!len) continue;
            uint32_t cv=nc[len]++;
            ready=true;

            int32_t ni=0;
            for (int b=int(len)-1;b>=0;--b) {
                int bit=(cv>>b)&1;
                if (tree[ni].ch[bit]<0) {
                    // CRITICAL: save ni value, get new index BEFORE any access
                    int32_t nn=int32_t(tree.size());
                    tree.push_back({{-1,-1},-1});
                    tree[ni].ch[bit]=nn; // tree[ni] may be at different address after push
                }
                ni=tree[ni].ch[bit];
            }
            tree[ni].sym=int32_t(sym);
        }
    }

    inline uint16_t decode(BitReader& br) const {
        int32_t ni=0;
        for(;;){
            if(tree[ni].sym>=0) return uint16_t(tree[ni].sym);
            int32_t child=tree[ni].ch[br.read_bit()];
            if(child<0) throw std::runtime_error("Huff decode: bad code");
            ni=child;
        }
    }
};

} // anon

// ============================================================
//  Encode a single chunk into EncodedChunk
// ============================================================

EncodedChunk encode_chunk(const std::vector<uint8_t>& chunk_data) {
    EncodedChunk ec{};
    ec.orig_chunk_size = uint32_t(chunk_data.size());

    // Stage 1: BPE
    std::vector<BPERule> bpe_rules;
    auto bpe_data = bpe_encode_chunk(chunk_data, bpe_rules);
    ec.bpe_chunk_size = uint32_t(bpe_data.size());

    // Encode BPE rules into a flat byte array
    // (stored in ll_bitlens field temporarily — no, use a separate mechanism)
    // We'll embed BPE rules in the EncodedChunk directly
    // Add rule data as a prefix to ll_stream
    std::vector<uint8_t> bpe_header;
    wu16(bpe_header, uint16_t(bpe_rules.size()));
    for (const auto& r : bpe_rules) {
        wu8(bpe_header, r.replacement);
        wu8(bpe_header, uint8_t(r.pattern.size()));
        for (uint8_t b : r.pattern) wu8(bpe_header, b);
    }

    // Stage 2: LZ77 on the BPE data
    // We use a temporary state (per chunk encode has no cross-chunk window here)
    // Cross-chunk LZ77 is handled at the file level via LZ77State
    // For the encode_chunk API, we use a fresh state
    // (The file-level compress_file uses lz77_encode_chunk with shared state)
    LZ77State lz_state;
    auto tokens = lz77_encode_chunk(bpe_data, lz_state);

    // Stage 3: Huffman encode
    std::vector<uint64_t> ll_freq(LITLEN_ALPHA, 0);
    std::vector<uint64_t> d_freq(DIST_ALPHA, 0);
    std::vector<uint16_t> ll_syms;
    std::vector<uint8_t>  d_syms;
    ll_syms.reserve(tokens.size()+1);
    d_syms.reserve(tokens.size()/3+1);
    BitWriter extra_bw(65536);

    for (const auto& tok : tokens) {
        if (tok.length == 0) {
            ll_syms.push_back(tok.literal);
            ll_freq[tok.literal]++;
        } else {
            uint16_t lc; uint8_t le; uint16_t lv;
            enc_len(tok.length, lc, le, lv);
            ll_syms.push_back(lc);
            ll_freq[lc]++;
            if (le) extra_bw.write_bits(lv, le);

            uint8_t dc; uint8_t de; uint16_t dv;
            enc_dist(tok.distance, dc, de, dv);
            d_syms.push_back(dc);
            d_freq[dc]++;
            if (de) extra_bw.write_bits(dv, de);
        }
    }
    ll_syms.push_back(uint16_t(END_OF_BLOCK));
    ll_freq[END_OF_BLOCK]++;

    ec.num_ll_syms   = uint32_t(ll_syms.size());
    ec.num_dist_syms = uint32_t(d_syms.size());

    // Build Huffman codes
    auto ll_codes = huff_build(ll_freq, LITLEN_ALPHA);
    auto d_codes  = huff_build(d_freq,  DIST_ALPHA);

    // Trim alphabets
    ec.ll_alpha  = uint16_t(END_OF_BLOCK+1);
    for (int i=int(LITLEN_ALPHA)-1; i>int(END_OF_BLOCK); --i)
        if (ll_codes[i].len) { ec.ll_alpha=uint16_t(i+1); break; }

    ec.dist_alpha = 1;
    for (int i=int(DIST_ALPHA)-1; i>=0; --i)
        if (d_codes[i].len) { ec.dist_alpha=uint8_t(i+1); break; }

    ec.ll_bitlens.resize(ec.ll_alpha);
    for (uint16_t i=0;i<ec.ll_alpha;++i) ec.ll_bitlens[i]=ll_codes[i].len;

    ec.dist_bitlens.resize(ec.dist_alpha);
    for (uint8_t i=0;i<ec.dist_alpha;++i) ec.dist_bitlens[i]=d_codes[i].len;

    // Encode streams
    BitWriter ll_bw(bpe_data.size()), d_bw(bpe_data.size()/4+64);
    for (uint16_t s : ll_syms) {
        if (s>=LITLEN_ALPHA || !ll_codes[s].len)
            throw std::runtime_error("encode_chunk: unmapped ll sym");
        ll_bw.write_bits_msb(ll_codes[s].code, ll_codes[s].len);
    }
    for (uint8_t s : d_syms) {
        if (s>=DIST_ALPHA || !d_codes[s].len)
            throw std::runtime_error("encode_chunk: unmapped dist sym");
        d_bw.write_bits_msb(d_codes[s].code, d_codes[s].len);
    }

    ec.ll_stream    = ll_bw.take_data();
    ec.dist_stream  = d_bw.take_data();
    ec.extra_stream = extra_bw.take_data();

    // Prepend BPE header to ll_stream for serialization convenience
    // We store it separately in encode_chunk but serialize it in compress_file
    // Actually let's just leave it in ec and let the caller handle it
    // We need to store bpe_rules somewhere — add to EncodedChunk
    // (We'll add a raw bpe_header field)
    // For now, use a trick: serialize bpe_header into a field
    // Add to extra_stream as a prefix... no, keep separate
    // Let's add bpe_header as a member - see compressor.h update below
    // For this version, encode bpe into extra_stream prefix:
    std::vector<uint8_t> new_extra;
    new_extra.reserve(bpe_header.size() + ec.extra_stream.size());
    new_extra.insert(new_extra.end(), bpe_header.begin(), bpe_header.end());
    new_extra.insert(new_extra.end(), ec.extra_stream.begin(), ec.extra_stream.end());
    ec.extra_stream = std::move(new_extra);

    return ec;
}

// ============================================================
//  Decode a single EncodedChunk
// ============================================================

std::vector<uint8_t> decode_chunk(const EncodedChunk& ec,
                                   std::vector<uint8_t>& lz_window) {
    // Read BPE rules from extra_stream prefix
    const uint8_t* ep  = ec.extra_stream.data();
    const uint8_t* end = ep + ec.extra_stream.size();

    chk(ep, end, 2, "chunk BPE rule count");
    uint16_t nrules = ru16(ep);
    if (nrules > BPE_MAX_RULES)
        throw std::runtime_error("decode_chunk: too many BPE rules");

    std::vector<BPERule> rules(nrules);
    for (uint16_t i=0;i<nrules;++i) {
        chk(ep, end, 2, "chunk BPE rule hdr");
        rules[i].replacement = ru8(ep);
        uint8_t pl = ru8(ep);
        if (!pl || pl>4) throw std::runtime_error("Bad BPE plen");
        chk(ep, end, pl, "chunk BPE pattern");
        rules[i].pattern.resize(pl);
        for (uint8_t j=0;j<pl;++j) rules[i].pattern[j]=ru8(ep);
    }

    // Build Huffman decoders
    HuffDec ll_dec, d_dec;
    ll_dec.build(ec.ll_bitlens.data(), ec.ll_alpha);
    if (ec.dist_alpha > 0)
        d_dec.build(ec.dist_bitlens.data(), ec.dist_alpha);

    // Create readers
    BitReader ll_br(ec.ll_stream.data(), ec.ll_stream.size());
    BitReader d_br(ec.dist_stream.data(), ec.dist_stream.size());
    // extra_stream starts after BPE header (ep is now pointing past it)
    BitReader ex_br(ep, size_t(end - ep));

    const auto& lt = len_tab();
    const auto& dt = dist_tab();

    // Decode tokens
    std::vector<LZToken> tokens;
    tokens.reserve(std::min(ec.num_ll_syms, 2000000u));

    for (uint32_t i=0; i<ec.num_ll_syms; ++i) {
        uint16_t sym = ll_dec.decode(ll_br);
        if (sym == END_OF_BLOCK) break;

        LZToken tok{};
        if (sym < 256) {
            tok.literal = uint8_t(sym);
        } else {
            if (sym > 285)
                throw std::runtime_error("Bad len sym: "+std::to_string(sym));
            size_t li = sym-257;
            if (li >= lt.size()) throw std::runtime_error("Len idx OOB");
            uint8_t  le = lt[li].extra;
            uint16_t lv = le ? uint16_t(ex_br.read_bits(le)) : 0;
            uint16_t ml = dec_len(sym, lv);
            if (ml<LZ_MIN_MATCH||ml>LZ_MAX_MATCH)
                throw std::runtime_error("Bad ml: "+std::to_string(ml));

            uint16_t ds = d_dec.decode(d_br);
            if (ds >= DIST_ALPHA)
                throw std::runtime_error("Bad dist sym: "+std::to_string(ds));
            uint8_t  de = dt[ds].extra;
            uint16_t dv = de ? uint16_t(ex_br.read_bits(de)) : 0;
            uint32_t md = dec_dist(uint8_t(ds), dv);
            if (!md || md>LZ_WINDOW_SIZE)
                throw std::runtime_error("Bad dist: "+std::to_string(md));

            tok.length   = ml;
            tok.distance = uint16_t(md);
        }
        tokens.push_back(tok);
    }

    // LZ77 decode (uses and updates lz_window for cross-chunk continuity)
    auto bpe_data = lz77_decode_chunk(tokens, lz_window, ec.bpe_chunk_size);

    if (ec.bpe_chunk_size > 0 && bpe_data.size() != ec.bpe_chunk_size)
        throw std::runtime_error("LZ chunk size mismatch");

    // BPE decode
    return bpe_decode_chunk(bpe_data, rules);
}

// ============================================================
//  Serialize / Deserialize EncodedChunk to bytes
// ============================================================

/*
  Chunk binary format:
    4  orig_chunk_size
    4  bpe_chunk_size
    4  num_ll_syms
    4  num_dist_syms
    2  ll_alpha
    N  ll_bitlens
    1  dist_alpha
    N  dist_bitlens
    4  ll_stream_size
    N  ll_stream
    4  dist_stream_size
    N  dist_stream
    4  extra_stream_size   (includes BPE rules prefix)
    N  extra_stream
*/

static void serialize_chunk(const EncodedChunk& ec,
                             std::vector<uint8_t>& out) {
    wu32(out, ec.orig_chunk_size);
    wu32(out, ec.bpe_chunk_size);
    wu32(out, ec.num_ll_syms);
    wu32(out, ec.num_dist_syms);

    wu16(out, ec.ll_alpha);
    for (uint16_t i=0;i<ec.ll_alpha;++i) wu8(out, ec.ll_bitlens[i]);

    wu8(out, ec.dist_alpha);
    for (uint8_t i=0;i<ec.dist_alpha;++i) wu8(out, ec.dist_bitlens[i]);

    wu32(out, uint32_t(ec.ll_stream.size()));
    out.insert(out.end(), ec.ll_stream.begin(), ec.ll_stream.end());

    wu32(out, uint32_t(ec.dist_stream.size()));
    out.insert(out.end(), ec.dist_stream.begin(), ec.dist_stream.end());

    wu32(out, uint32_t(ec.extra_stream.size()));
    out.insert(out.end(), ec.extra_stream.begin(), ec.extra_stream.end());
}

static EncodedChunk deserialize_chunk(const uint8_t*& p,
                                       const uint8_t* end) {
    EncodedChunk ec{};
    chk(p,end,4+4+4+4,"chunk header");
    ec.orig_chunk_size = ru32(p);
    ec.bpe_chunk_size  = ru32(p);
    ec.num_ll_syms     = ru32(p);
    ec.num_dist_syms   = ru32(p);

    // Sanity
    if (ec.orig_chunk_size > MAX_CHUNK_DECOMP)
        throw std::runtime_error("Chunk orig size too large");
    if (ec.bpe_chunk_size  > MAX_CHUNK_DECOMP)
        throw std::runtime_error("Chunk BPE size too large");

    chk(p,end,2,"ll_alpha");
    ec.ll_alpha = ru16(p);
    if (ec.ll_alpha > LITLEN_ALPHA)
        throw std::runtime_error("ll_alpha too large");
    chk(p,end,ec.ll_alpha,"ll_bitlens");
    ec.ll_bitlens.resize(ec.ll_alpha);
    for (uint16_t i=0;i<ec.ll_alpha;++i) ec.ll_bitlens[i]=ru8(p);

    chk(p,end,1,"dist_alpha");
    ec.dist_alpha = ru8(p);
    if (ec.dist_alpha > DIST_ALPHA)
        throw std::runtime_error("dist_alpha too large");
    chk(p,end,ec.dist_alpha,"dist_bitlens");
    ec.dist_bitlens.resize(ec.dist_alpha);
    for (uint8_t i=0;i<ec.dist_alpha;++i) ec.dist_bitlens[i]=ru8(p);

    auto read_stream = [&](const char* name) {
        chk(p,end,4,name);
        uint32_t sz=ru32(p);
        chk(p,end,sz,name);
        std::vector<uint8_t> v(p,p+sz); p+=sz;
        return v;
    };

    ec.ll_stream    = read_stream("ll_stream");
    ec.dist_stream  = read_stream("dist_stream");
    ec.extra_stream = read_stream("extra_stream");

    return ec;
}

// ============================================================
//  FILE-LEVEL STREAMING COMPRESS
//
//  File format v5:
//  [Global Header — 26 bytes]
//    4  MAGIC "FCZ5"
//    1  VERSION_MAJOR
//    1  VERSION_MINOR
//    8  total_original_size
//    4  total_crc32
//    4  num_chunks
//    4  chunk_size_used (= CHUNK_SIZE)
//
//  [Chunk Table — num_chunks * 4 bytes]
//    4*N  compressed_chunk_sizes (for random access, optional seeking)
//
//  [Chunk Data — N chunks, each serialized as above]
// ============================================================

void compress_file(const std::string& in_path,
                   const std::string& out_path) {
    using namespace std::chrono;
    auto t0 = high_resolution_clock::now();

    std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
    if (!fin.is_open())
        throw std::runtime_error("Cannot open input: " + in_path);
    uint64_t total_size = uint64_t(fin.tellg());
    fin.seekg(0);

    std::ofstream fout(out_path, std::ios::binary | std::ios::trunc);
    if (!fout.is_open())
        throw std::runtime_error("Cannot create output: " + out_path);

    // Write placeholder header
    std::vector<uint8_t> hdr;
    wu32(hdr, MAGIC);
    wu8 (hdr, VERSION_MAJOR);
    wu8 (hdr, VERSION_MINOR);
    wu64(hdr, total_size);
    wu32(hdr, 0); // CRC placeholder — written at end
    wu32(hdr, 0); // num_chunks placeholder
    wu32(hdr, uint32_t(CHUNK_SIZE));
    fout.write(reinterpret_cast<const char*>(hdr.data()), hdr.size());

    // Calculate number of chunks
    uint64_t num_chunks = (total_size + CHUNK_SIZE - 1) / CHUNK_SIZE;
    if (total_size == 0) num_chunks = 0;

    // Chunk table placeholder (4 bytes per chunk)
    std::streampos chunk_table_pos = fout.tellp();
    std::vector<uint32_t> chunk_sizes;
    chunk_sizes.reserve(uint32_t(num_chunks));
    {
        std::vector<uint8_t> zeros(num_chunks * 4, 0);
        fout.write(reinterpret_cast<const char*>(zeros.data()), zeros.size());
    }

    // Process chunks
    std::vector<uint8_t> chunk_buf(CHUNK_SIZE);
    uint32_t actual_crc = 0xFFFFFFFFu;
    uint64_t chunks_written = 0;
    LZ77State lz_state; // Shared across chunks for cross-chunk matches

    while (true) {
        fin.read(reinterpret_cast<char*>(chunk_buf.data()), CHUNK_SIZE);
        std::streamsize bytes_read = fin.gcount();
        if (bytes_read <= 0) break;

        std::vector<uint8_t> chunk(chunk_buf.data(),
                                    chunk_buf.data() + bytes_read);

        // Update CRC
        uint32_t prev = actual_crc;

        const uint8_t* cd = chunk.data();
        size_t clen = chunk.size();
        static const auto& CT = []{
            static const auto T = [](){
                std::array<uint32_t,256> t{};
                for(uint32_t i=0;i<256;++i){
                    uint32_t c=i;
                    for(int j=0;j<8;++j) c=(c>>1)^(0xEDB88320u&-(c&1u));
                    t[i]=c;
                }
                return t;
            }();
            return T;
        }();
        for (size_t i=0;i<clen;++i)
            actual_crc=(actual_crc>>8)^CT[(actual_crc^cd[i])&0xFF];


        // BPE encode
        std::vector<BPERule> bpe_rules;
        auto bpe_data = bpe_encode_chunk(chunk, bpe_rules);

        // LZ77 encode (shared state for cross-chunk matches)
        auto tokens = lz77_encode_chunk(bpe_data, lz_state);

        // Build EncodedChunk manually (to avoid double-LZ77-state update)
        EncodedChunk ec{};
        ec.orig_chunk_size = uint32_t(chunk.size());
        ec.bpe_chunk_size  = uint32_t(bpe_data.size());

        // BPE header
        std::vector<uint8_t> bpe_hdr;
        wu16(bpe_hdr, uint16_t(bpe_rules.size()));
        for (const auto& r : bpe_rules) {
            wu8(bpe_hdr, r.replacement);
            wu8(bpe_hdr, uint8_t(r.pattern.size()));
            for (uint8_t b : r.pattern) wu8(bpe_hdr, b);
        }

        // Huffman
        std::vector<uint64_t> ll_freq(LITLEN_ALPHA,0), d_freq(DIST_ALPHA,0);
        std::vector<uint16_t> ll_syms;
        std::vector<uint8_t>  d_syms;
        ll_syms.reserve(tokens.size()+1);
        d_syms.reserve(tokens.size()/3+1);
        BitWriter extra_bw(65536);

        for (const auto& tok : tokens) {
            if (!tok.length) {
                ll_syms.push_back(tok.literal); ll_freq[tok.literal]++;
            } else {
                uint16_t lc;uint8_t le;uint16_t lv;
                enc_len(tok.length,lc,le,lv);
                ll_syms.push_back(lc); ll_freq[lc]++;
                if(le) extra_bw.write_bits(lv,le);
                uint8_t dc;uint8_t de;uint16_t dv;
                enc_dist(tok.distance,dc,de,dv);
                d_syms.push_back(dc); d_freq[dc]++;
                if(de) extra_bw.write_bits(dv,de);
            }
        }
        ll_syms.push_back(uint16_t(END_OF_BLOCK));
        ll_freq[END_OF_BLOCK]++;
        ec.num_ll_syms   = uint32_t(ll_syms.size());
        ec.num_dist_syms = uint32_t(d_syms.size());

        auto ll_codes = huff_build(ll_freq, LITLEN_ALPHA);
        auto d_codes  = huff_build(d_freq,  DIST_ALPHA);

        ec.ll_alpha = uint16_t(END_OF_BLOCK+1);
        for(int i=int(LITLEN_ALPHA)-1;i>int(END_OF_BLOCK);--i)
            if(ll_codes[i].len){ec.ll_alpha=uint16_t(i+1);break;}
        ec.dist_alpha=1;
        for(int i=int(DIST_ALPHA)-1;i>=0;--i)
            if(d_codes[i].len){ec.dist_alpha=uint8_t(i+1);break;}

        ec.ll_bitlens.resize(ec.ll_alpha);
        for(uint16_t i=0;i<ec.ll_alpha;++i) ec.ll_bitlens[i]=ll_codes[i].len;
        ec.dist_bitlens.resize(ec.dist_alpha);
        for(uint8_t i=0;i<ec.dist_alpha;++i) ec.dist_bitlens[i]=d_codes[i].len;

        BitWriter ll_bw(bpe_data.size()), d_bw(bpe_data.size()/4+64);
        for(uint16_t s:ll_syms){
            if(s>=LITLEN_ALPHA||!ll_codes[s].len)
                throw std::runtime_error("Unmapped ll sym "+std::to_string(s));
            ll_bw.write_bits_msb(ll_codes[s].code, ll_codes[s].len);
        }
        for(uint8_t s:d_syms){
            if(s>=DIST_ALPHA||!d_codes[s].len)
                throw std::runtime_error("Unmapped d sym "+std::to_string(s));
            d_bw.write_bits_msb(d_codes[s].code, d_codes[s].len);
        }
        ec.ll_stream   = ll_bw.take_data();
        ec.dist_stream = d_bw.take_data();

        // Combine: bpe_hdr + extra bits
        auto extra_raw = extra_bw.take_data();
        ec.extra_stream.reserve(bpe_hdr.size() + extra_raw.size());
        ec.extra_stream.insert(ec.extra_stream.end(),
                                bpe_hdr.begin(), bpe_hdr.end());
        ec.extra_stream.insert(ec.extra_stream.end(),
                                extra_raw.begin(), extra_raw.end());

        // Serialize chunk
        std::vector<uint8_t> chunk_bytes;
        chunk_bytes.reserve(chunk.size() / 2 + 256);
        serialize_chunk(ec, chunk_bytes);

        // Write chunk
        fout.write(reinterpret_cast<const char*>(chunk_bytes.data()),
                   chunk_bytes.size());
        chunk_sizes.push_back(uint32_t(chunk_bytes.size()));
        ++chunks_written;

        double pct = total_size > 0
            ? 100.0 * double(chunks_written * CHUNK_SIZE) / double(total_size)
            : 100.0;
        std::cerr << "[Compress] Chunk " << chunks_written
                  << "/" << num_chunks
                  << " (" << std::min(pct, 100.0) << "%)"
                  << " " << chunk.size()
                  << " -> " << chunk_bytes.size() << " bytes\n";
    }

    actual_crc ^= 0xFFFFFFFFu;
    // Go back and fill in the header
    // 1) Write CRC at offset 14 (4+1+1+8 = 14)
    fout.seekp(14, std::ios::beg);
    {
        std::array<uint8_t,4> crc_bytes{};
        crc_bytes[0] = actual_crc & 0xFF;
        crc_bytes[1] = (actual_crc>>8)&0xFF;
        crc_bytes[2] = (actual_crc>>16)&0xFF;
        crc_bytes[3] = (actual_crc>>24)&0xFF;
        fout.write(reinterpret_cast<const char*>(crc_bytes.data()), 4);
    }

    // 2) Write num_chunks at offset 18
    fout.seekp(18, std::ios::beg);
    {
        uint32_t nc = uint32_t(chunks_written);
        std::array<uint8_t,4> nc_bytes{
            uint8_t(nc),uint8_t(nc>>8),uint8_t(nc>>16),uint8_t(nc>>24)};
        fout.write(reinterpret_cast<const char*>(nc_bytes.data()), 4);
    }

    // 3) Write chunk table
    fout.seekp(chunk_table_pos);
    for (uint32_t sz : chunk_sizes) {
        std::array<uint8_t,4> b{
            uint8_t(sz),uint8_t(sz>>8),uint8_t(sz>>16),uint8_t(sz>>24)};
        fout.write(reinterpret_cast<const char*>(b.data()), 4);
    }

    fout.flush();

    auto t1 = high_resolution_clock::now();
    double ms = std::chrono::duration<double,std::milli>(t1-t0).count();
    std::cerr << "[Compress] Done. " << chunks_written << " chunks, "
              << ms << " ms\n";
}

// ============================================================
//  FILE-LEVEL STREAMING DECOMPRESS
// ============================================================

void decompress_file(const std::string& in_path,
                     const std::string& out_path) {
    using namespace std::chrono;
    auto t0 = high_resolution_clock::now();

    std::ifstream fin(in_path, std::ios::binary);
    if (!fin.is_open())
        throw std::runtime_error("Cannot open: " + in_path);

    std::ofstream fout(out_path, std::ios::binary | std::ios::trunc);
    if (!fout.is_open())
        throw std::runtime_error("Cannot create: " + out_path);

    // Read global header
    std::array<uint8_t, 26> hdr_buf{};
    if (!fin.read(reinterpret_cast<char*>(hdr_buf.data()), 26))
        throw std::runtime_error("Cannot read header");

    const uint8_t* hp = hdr_buf.data();
    const uint8_t* he = hp + 26;

    uint32_t magic = ru32(hp);
    if (magic != MAGIC)
        throw std::runtime_error("Bad magic — expected FCZ5 file");

    uint8_t vmaj = ru8(hp);
    uint8_t vmin = ru8(hp); (void)vmin;
    if (vmaj != VERSION_MAJOR)
        throw std::runtime_error("Unsupported version: " + std::to_string(vmaj));

    uint64_t total_orig  = ru64(hp);
    uint32_t expect_crc  = ru32(hp);
    uint32_t num_chunks  = ru32(hp);
    uint32_t chunk_size  = ru32(hp); (void)chunk_size;

    if (total_orig > uint64_t(16) * 1024 * 1024 * 1024) // 16 GB sanity limit
        throw std::runtime_error("Claimed size implausibly large");

    // Read chunk table
    std::vector<uint32_t> chunk_sizes(num_chunks);
    if (num_chunks > 0) {
        std::vector<uint8_t> ctbuf(num_chunks * 4);
        if (!fin.read(reinterpret_cast<char*>(ctbuf.data()), ctbuf.size()))
            throw std::runtime_error("Cannot read chunk table");
        const uint8_t* cp = ctbuf.data();
        for (uint32_t i=0;i<num_chunks;++i) chunk_sizes[i]=ru32(cp);
    }

    // Decompress chunk by chunk
    uint32_t actual_crc    = 0xFFFFFFFFu;
    uint64_t total_written = 0;
    std::vector<uint8_t> lz_window; // Shared across chunks
    lz_window.reserve(LZ_WINDOW_SIZE);

    static const auto& CRCt = []{
        static const auto T=[](){
            std::array<uint32_t,256> t{};
            for(uint32_t i=0;i<256;++i){
                uint32_t c=i;
                for(int j=0;j<8;++j) c=(c>>1)^(0xEDB88320u&-(c&1u));
                t[i]=c;
            }
            return t;
        }();
        return T;
    }();

    for (uint32_t ci=0; ci<num_chunks; ++ci) {
        uint32_t csz = chunk_sizes[ci];
        if (csz == 0) continue;
        if (csz > 512 * 1024 * 1024) // 512 MB per chunk sanity
            throw std::runtime_error("Chunk size too large: "+std::to_string(csz));

        // Read compressed chunk
        std::vector<uint8_t> cbuf(csz);
        if (!fin.read(reinterpret_cast<char*>(cbuf.data()), csz))
            throw std::runtime_error("Cannot read chunk " + std::to_string(ci));

        // Deserialize
        const uint8_t* p   = cbuf.data();
        const uint8_t* end = p + csz;
        EncodedChunk ec    = deserialize_chunk(p, end);

        // Decode
        auto out_data = decode_chunk(ec, lz_window);

        // Verify chunk output size
        if (out_data.size() != ec.orig_chunk_size)
            throw std::runtime_error("Chunk " + std::to_string(ci)
                + " size mismatch: expected " + std::to_string(ec.orig_chunk_size)
                + " got " + std::to_string(out_data.size()));

        // Update running CRC
        for (uint8_t b : out_data)
            actual_crc=(actual_crc>>8)^CRCt[(actual_crc^b)&0xFF];

        // Write output
        fout.write(reinterpret_cast<const char*>(out_data.data()),
                   out_data.size());
        total_written += out_data.size();

        std::cerr << "[Decompress] Chunk " << ci+1 << "/" << num_chunks
                  << ": " << ec.orig_chunk_size << " bytes\n";
    }

    actual_crc ^= 0xFFFFFFFFu;

    // Verify
    if (total_written != total_orig)
        throw std::runtime_error("Total size mismatch: expected "
            + std::to_string(total_orig) + " got "
            + std::to_string(total_written));

    if (actual_crc != expect_crc)
        throw std::runtime_error("CRC32 mismatch: data corrupted");

    auto t1 = high_resolution_clock::now();
    double ms = std::chrono::duration<double,std::milli>(t1-t0).count();
    std::cerr << "[Decompress] Done. " << total_written << " bytes in "
              << ms << " ms. CRC32 OK.\n";
}

// ============================================================
//  In-memory wrappers (for backward compatibility / small files)
// ============================================================

std::vector<uint8_t> compress(const std::vector<uint8_t>& input) {
    if (input.empty()) {
        std::vector<uint8_t> out;
        wu32(out,MAGIC); wu8(out,VERSION_MAJOR); wu8(out,VERSION_MINOR);
        wu64(out,0); wu32(out,0); wu32(out,0); wu32(out,uint32_t(CHUNK_SIZE));
        return out;
    }

    uint64_t total_size = input.size();
    uint32_t total_crc  = crc32(input.data(), input.size());

    // Process in chunks
    uint64_t num_chunks = (total_size + CHUNK_SIZE - 1) / CHUNK_SIZE;
    LZ77State lz_state;

    std::vector<EncodedChunk> chunks;
    chunks.reserve(uint32_t(num_chunks));

    for (uint64_t ci=0; ci<num_chunks; ++ci) {
        size_t off = ci * CHUNK_SIZE;
        size_t len = std::min(CHUNK_SIZE, size_t(total_size - off));
        std::vector<uint8_t> chunk(input.begin()+off, input.begin()+off+len);

        // BPE
        std::vector<BPERule> bpe_rules;
        auto bpe_data = bpe_encode_chunk(chunk, bpe_rules);

        // LZ77
        auto tokens = lz77_encode_chunk(bpe_data, lz_state);

        // Build EncodedChunk
        EncodedChunk ec{};
        ec.orig_chunk_size = uint32_t(chunk.size());
        ec.bpe_chunk_size  = uint32_t(bpe_data.size());

        std::vector<uint8_t> bpe_hdr;
        wu16(bpe_hdr, uint16_t(bpe_rules.size()));
        for(const auto& r:bpe_rules){
            wu8(bpe_hdr,r.replacement);
            wu8(bpe_hdr,uint8_t(r.pattern.size()));
            for(uint8_t b:r.pattern) wu8(bpe_hdr,b);
        }

        std::vector<uint64_t> ll_freq(LITLEN_ALPHA,0),d_freq(DIST_ALPHA,0);
        std::vector<uint16_t> ll_syms;
        std::vector<uint8_t>  d_syms;
        ll_syms.reserve(tokens.size()+1);
        BitWriter extra_bw;
        for(const auto& tok:tokens){
            if(!tok.length){ll_syms.push_back(tok.literal);ll_freq[tok.literal]++;}
            else{
                uint16_t lc;uint8_t le;uint16_t lv;
                enc_len(tok.length,lc,le,lv);
                ll_syms.push_back(lc);ll_freq[lc]++;
                if(le) extra_bw.write_bits(lv,le);
                uint8_t dc;uint8_t de;uint16_t dv;
                enc_dist(tok.distance,dc,de,dv);
                d_syms.push_back(dc);d_freq[dc]++;
                if(de) extra_bw.write_bits(dv,de);
            }
        }
        ll_syms.push_back(uint16_t(END_OF_BLOCK));ll_freq[END_OF_BLOCK]++;
        ec.num_ll_syms=uint32_t(ll_syms.size());
        ec.num_dist_syms=uint32_t(d_syms.size());

        auto ll_c=huff_build(ll_freq,LITLEN_ALPHA);
        auto d_c =huff_build(d_freq,DIST_ALPHA);

        ec.ll_alpha=uint16_t(END_OF_BLOCK+1);
        for(int i=int(LITLEN_ALPHA)-1;i>int(END_OF_BLOCK);--i)
            if(ll_c[i].len){ec.ll_alpha=uint16_t(i+1);break;}
        ec.dist_alpha=1;
        for(int i=int(DIST_ALPHA)-1;i>=0;--i)
            if(d_c[i].len){ec.dist_alpha=uint8_t(i+1);break;}

        ec.ll_bitlens.resize(ec.ll_alpha);
        for(uint16_t i=0;i<ec.ll_alpha;++i) ec.ll_bitlens[i]=ll_c[i].len;
        ec.dist_bitlens.resize(ec.dist_alpha);
        for(uint8_t i=0;i<ec.dist_alpha;++i) ec.dist_bitlens[i]=d_c[i].len;

        BitWriter lbw,dbw;
        for(uint16_t s:ll_syms) lbw.write_bits_msb(ll_c[s].code,ll_c[s].len);
        for(uint8_t s:d_syms)   dbw.write_bits_msb(d_c[s].code, d_c[s].len);
        ec.ll_stream=lbw.take_data();
        ec.dist_stream=dbw.take_data();
        auto er=extra_bw.take_data();
        ec.extra_stream.reserve(bpe_hdr.size()+er.size());
        ec.extra_stream.insert(ec.extra_stream.end(),bpe_hdr.begin(),bpe_hdr.end());
        ec.extra_stream.insert(ec.extra_stream.end(),er.begin(),er.end());

        chunks.push_back(std::move(ec));
    }

    // Build output
    std::vector<uint8_t> out;
    out.reserve(input.size() / 2 + 1024);

    wu32(out,MAGIC); wu8(out,VERSION_MAJOR); wu8(out,VERSION_MINOR);
    wu64(out,total_size);
    wu32(out,total_crc);
    wu32(out,uint32_t(num_chunks));
    wu32(out,uint32_t(CHUNK_SIZE));

    // Chunk table
    std::vector<std::vector<uint8_t>> serialized(num_chunks);
    for(uint64_t ci=0;ci<num_chunks;++ci){
        serialize_chunk(chunks[ci], serialized[ci]);
        uint32_t sz=uint32_t(serialized[ci].size());
        wu32(out,sz);
    }
    // Chunk data
    for(uint64_t ci=0;ci<num_chunks;++ci)
        out.insert(out.end(),serialized[ci].begin(),serialized[ci].end());

    std::cerr << "[Compress] " << input.size() << " -> " << out.size()
              << " bytes (" << (100.0*out.size()/input.size()) << "%)\n";
    return out;
}

std::vector<uint8_t> decompress(const std::vector<uint8_t>& input) {
    if (input.size() < 26)
        throw std::runtime_error("Input too short");

    const uint8_t* p   = input.data();
    const uint8_t* end = p + input.size();

    uint32_t magic=ru32(p);
    if(magic!=MAGIC) throw std::runtime_error("Bad magic");
    uint8_t vmaj=ru8(p); uint8_t vmin=ru8(p); (void)vmin;
    if(vmaj!=VERSION_MAJOR) throw std::runtime_error("Bad version");

    uint64_t total_orig=ru64(p);
    uint32_t expect_crc=ru32(p);
    uint32_t num_chunks=ru32(p);
    uint32_t csz_used=ru32(p); (void)csz_used;

    chk(p,end,num_chunks*4,"chunk table");
    std::vector<uint32_t> chunk_sizes(num_chunks);
    for(uint32_t i=0;i<num_chunks;++i) chunk_sizes[i]=ru32(p);

    std::vector<uint8_t> out;
    out.reserve(size_t(total_orig));
    std::vector<uint8_t> lz_window;
    lz_window.reserve(LZ_WINDOW_SIZE);

    for(uint32_t ci=0;ci<num_chunks;++ci){
        chk(p,end,chunk_sizes[ci],"chunk data");
        const uint8_t* cp=p; p+=chunk_sizes[ci];
        EncodedChunk ec=deserialize_chunk(cp,p);
        auto chunk_out=decode_chunk(ec,lz_window);
        if(chunk_out.size()!=ec.orig_chunk_size)
            throw std::runtime_error("Chunk size mismatch");
        out.insert(out.end(),chunk_out.begin(),chunk_out.end());
    }

    if(out.size()!=total_orig)
        throw std::runtime_error("Size mismatch");

    uint32_t acrc=crc32(out.data(),out.size());
    if(acrc!=expect_crc)
        throw std::runtime_error("CRC32 mismatch");

    return out;
}
#pragma once

#include <iostream>
#include <vector>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <wmmintrin.h>

#include <cryptoTools/Common/Defines.h>
#include <cryptoTools/Crypto/AES.h>
#include <cryptoTools/Crypto/PRNG.h>
#include "group_element.h"
#include "dcf.h"
#include "rank_comms.h"

using namespace osuCrypto;
using namespace std;

#ifndef SERVER0
#define SERVER0 0
#define SERVER1 1
#endif

// ============================================================================
// Utility
// ============================================================================
inline uint64_t mask_of(int bits) {
    return (bits >= 64) ? ~0ULL : ((1ULL << bits) - 1);
}

// ============================================================================
// Key structures (interleaved batch layout)
// ============================================================================
struct InterleavedDCFKey {
    int Bin = 0, Bout = 0;
    int batchSize = 8;
    alignas(64) block s0[32];
    vector<block> cw;
    vector<int64_t> v;
    alignas(64) int64_t g[32];
};

struct alignas(64) InterleavedDCFKey16 {
    int Bin = 0, Bout = 0;
    int batchSize = 16;
    alignas(64) block s0[16];
    alignas(64) block cw[64 * 16];   // Max Bin=64, batch=16
    alignas(64) int64_t v[64 * 16];
    alignas(64) int64_t g[16];
};

struct alignas(64) InterleavedScmpKey16 {
    int scmpBin = 0;
    InterleavedDCFKey16 dcf;
    alignas(64) int64_t sb[16];
    alignas(64) uint64_t rb[16];
};

// ============================================================================
// Fixed-key initialization
// ============================================================================
void init_fixed_key();

// ============================================================================
// Key generation (dealer)
// ============================================================================
pair<MiniDCFKey, MiniDCFKey> keygen_dcf_fixedkey(int Bin, int Bout, uint64_t alpha, uint64_t payload);
pair<MiniDCFKey, MiniDCFKey> keygen_dcf_fixedkey_prng(PRNG& rng, int Bin, int Bout, uint64_t alpha, uint64_t payload);
pair<MiniDualDCFKey, MiniDualDCFKey> keygen_dual_dcf_fixedkey(int Bin, int Bout, uint64_t idx, uint64_t payload1, uint64_t payload2);
pair<MiniDualDCFKey, MiniDualDCFKey> keygen_dual_dcf_fixedkey_prng(PRNG& rng, int Bin, int Bout, uint64_t idx, uint64_t payload1, uint64_t payload2);
pair<MiniScmpKey, MiniScmpKey> keygen_scmp_fixedkey(int Bin, int Bout, uint64_t rin1, uint64_t rin2, uint64_t rout);
pair<MiniScmpKey, MiniScmpKey> keygen_scmp_fixedkey_prng(PRNG& rng, int Bin, int Bout, uint64_t rin1, uint64_t rin2, uint64_t rout);

// In-place key generation (caller pre-sizes vectors, no allocations inside)
void keygen_dcf_fixedkey_prng_inplace(PRNG& rng, int Bin, int Bout, uint64_t alpha, uint64_t payload, MiniDCFKey& k0, MiniDCFKey& k1);
void keygen_dual_dcf_fixedkey_prng_inplace(PRNG& rng, int Bin, int Bout, uint64_t idx, uint64_t payload1, uint64_t payload2, MiniDualDCFKey& k0, MiniDualDCFKey& k1);
void keygen_scmp_fixedkey_prng_inplace(PRNG& rng, int Bin, int Bout, uint64_t rin1, uint64_t rin2, uint64_t rout, MiniScmpKey& k0, MiniScmpKey& k1);

// ============================================================================
// Interleaved key packing
// ============================================================================
InterleavedDCFKey interleave_dcf_keys_n(const MiniDCFKey* keys[], int n);
inline InterleavedDCFKey interleave_dcf_keys(const MiniDCFKey* keys[8]) {
    return interleave_dcf_keys_n(keys, 8);
}
void interleave_dcf_keys_16(const MiniDCFKey* keys[16], InterleavedDCFKey16* out);
void interleave_scmp_keys_16(const MiniScmpKey* keys0[16], const MiniScmpKey* keys1[16], InterleavedScmpKey16* out0, InterleavedScmpKey16* out1);

// ============================================================================
// Scalar evaluation
// ============================================================================
uint64_t eval_mini_dcf(int party, const MiniDCFKey& key, uint64_t x);
uint64_t eval_mini_dcf_prg_only(int party_id, const MiniDCFKey& key, uint64_t x);
uint64_t eval_mini_dcf_prg_path(int party_id, const MiniDCFKey& key, uint64_t x);
uint64_t eval_mini_dual_dcf(int party, const MiniDualDCFKey& key, uint64_t x);
uint64_t eval_mini_scmp(int party, const MiniScmpKey& key, uint64_t x, uint64_t y);

// ============================================================================
// Batch evaluation (VAES paths)
// ============================================================================
void eval_batch8_dcf(int party, const MiniDCFKey* keys[8], const uint64_t xs[8], uint64_t outs[8]);
void eval_batch8_dcf_prg_only(int party, const MiniDCFKey* keys[8], const uint64_t xs[8], uint64_t outs[8]);
void eval_batch8_dcf_prg_path(int party, const MiniDCFKey* keys[8], const uint64_t xs[8], uint64_t outs[8]);
void eval_batch8_dcf_fullev(int party, const MiniDCFKey* keys[8], const uint64_t xs[8], uint64_t outs[8]);
void eval_batch8_dcf_fullev_zmm(int party, const MiniDCFKey* keys[8], const uint64_t xs[8], uint64_t outs[8]);
void eval_batch8_dcf_fullev_zmm_prg_only(int party, const MiniDCFKey* keys[8], const uint64_t xs[8], uint64_t outs[8]);
void eval_batch8_dcf_fullev_zmm_prg_path(int party, const MiniDCFKey* keys[8], const uint64_t xs[8], uint64_t outs[8]);
void eval_batch8_dcf_fullev_zmm_interleaved(int party, const InterleavedDCFKey& ik, const uint64_t xs[8], uint64_t outs[8]);
void eval_batch8_dcf_fullev_zmm_interleaved_prg_only(int party, const InterleavedDCFKey& ik, const uint64_t xs[8], uint64_t outs[8]);
void eval_batch8_dcf_fullev_zmm_interleaved_prg_path(int party, const InterleavedDCFKey& ik, const uint64_t xs[8], uint64_t outs[8]);

void eval_batch16_dcf_fullev_zmm_interleaved(int party, const InterleavedDCFKey& ik, const uint64_t xs[16], uint64_t outs[16]);
void eval_batch16_dcf_fullev_zmm_interleaved_prg_only(int party, const InterleavedDCFKey& ik, const uint64_t xs[16], uint64_t outs[16]);
void eval_batch16_dcf_fullev_zmm_interleaved_prg_path(int party, const InterleavedDCFKey& ik, const uint64_t xs[16], uint64_t outs[16]);
void eval_batch32_dcf_fullev_zmm_interleaved(int party, const InterleavedDCFKey& ik, const uint64_t xs[32], uint64_t outs[32]);
void eval_batch16_dcf_fullev_zmm_interleaved_16(int party, const InterleavedDCFKey16& ik, const uint64_t xs[16], uint64_t outs[16]);

void eval_batch8_dual_dcf(int party, const MiniDualDCFKey* keys[8], const uint64_t xs[8], uint64_t outs[8]);
void eval_batch8_dual_dcf_fullev(int party, const MiniDualDCFKey* keys[8], const uint64_t xs[8], uint64_t outs[8]);
void eval_batch8_dual_dcf_fullev_zmm(int party, const MiniDualDCFKey* keys[8], const uint64_t xs[8], uint64_t outs[8]);
void eval_batch8_dual_dcf_fullev_zmm_interleaved(int party, const MiniDualDCFKey* keys[8], const uint64_t xs[8], uint64_t outs[8]);
void eval_batch16_dual_dcf_fullev_zmm_interleaved(int party, const MiniDualDCFKey* keys[16], const uint64_t xs[16], uint64_t outs[16]);

void eval_batch8_scmp(int party, const MiniScmpKey* keys[8], const uint64_t xs[8], const uint64_t ys[8], uint64_t outs[8]);
void eval_batch8_scmp_fullev(int party, const MiniScmpKey* keys[8], const uint64_t xs[8], const uint64_t ys[8], uint64_t outs[8]);
void eval_batch8_scmp_fullev_zmm(int party, const MiniScmpKey* keys[8], const uint64_t xs[8], const uint64_t ys[8], uint64_t outs[8]);
void eval_batch8_scmp_fullev_zmm_interleaved(int party, const MiniScmpKey* keys[8], const uint64_t xs[8], const uint64_t ys[8], uint64_t outs[8]);

void eval_batch16_scmp_fullev_zmm_interleaved(int party, const MiniScmpKey* keys[16], const uint64_t xs[16], const uint64_t ys[16], uint64_t outs[16]);
void eval_batch16_scmp_fullev_zmm_interleaved_16(int party, const InterleavedScmpKey16& ik, const uint64_t xs[16], const uint64_t ys[16], uint64_t outs[16]);

// ============================================================================
// Full-domain DCF eval (O(n) tree expansion)
// ============================================================================
void eval_full_domain_dcf(int party, const MiniDCFKey& key, uint64_t* out, int n);

// ============================================================================
// Fixed-key Native DPF (based on EzPC dpf.cpp)
// ============================================================================
struct MiniDPFKey {
    int bin = 0, bout = 0;
    block s0;                    // Initial seed
    std::vector<block> scw;      // Per-level seed correction words, size bin
    union {
        struct { uint64_t tLcw = 0, tRcw = 0; };
        uint64_t tcw[2];
    };
    int64_t payload = 0;         // Payload share
};

pair<MiniDPFKey, MiniDPFKey> keygen_dpf_fixedkey(int bin, int bout, uint64_t alpha, uint64_t payload);

// Serialization
inline size_t serialized_size(const MiniDPFKey& k) {
    return 4 + 4 + 16 + 4 + k.scw.size() * 16 + 8 + 8 + 8;
}
inline void serialize_dpf_key(const MiniDPFKey& k, uint8_t*& p) {
    *(uint32_t*)p = (uint32_t)k.bin;   p += 4;
    *(uint32_t*)p = (uint32_t)k.bout;  p += 4;
    memcpy(p, &k.s0, 16);               p += 16;
    uint32_t scw_size = (uint32_t)k.scw.size();
    *(uint32_t*)p = scw_size;           p += 4;
    for (uint32_t i = 0; i < scw_size; ++i) {
        memcpy(p, &k.scw[i], 16);       p += 16;
    }
    *(uint64_t*)p = k.tLcw;             p += 8;
    *(uint64_t*)p = k.tRcw;             p += 8;
    *(int64_t*)p = k.payload;           p += 8;
}
inline void deserialize_dpf_key(const uint8_t*& p, MiniDPFKey& k) {
    k.bin = (int)*(uint32_t*)p;         p += 4;
    k.bout = (int)*(uint32_t*)p;        p += 4;
    memcpy(&k.s0, p, 16);               p += 16;
    uint32_t scw_size = *(uint32_t*)p;  p += 4;
    k.scw.resize(scw_size);
    for (uint32_t i = 0; i < scw_size; ++i) {
        memcpy(&k.scw[i], p, 16);       p += 16;
    }
    k.tLcw = *(uint64_t*)p;             p += 8;
    k.tRcw = *(uint64_t*)p;             p += 8;
    k.payload = *(int64_t*)p;           p += 8;
}

// Point-wise DPF eval: returns share of (x == alpha ? payload : 0)
uint64_t eval_mini_dpf(int party, const MiniDPFKey& key, uint64_t x);

// Point-wise DPF eval (returns only the t-bit, for debugging)
uint8_t eval_mini_dpf_t(int party, const MiniDPFKey& key, uint64_t x);

// Full-domain DPF eval: out[i] = eval_mini_dpf(party, key, i) for i=0..n-1, n=2^bin
void eval_full_domain_dpf_scalar(int party, const MiniDPFKey& key, uint64_t* out, int n);
void eval_full_domain_dpf_scalar_nobranch(int party, const MiniDPFKey& key, uint64_t* out, int n);
void eval_full_domain_dpf_scalar_nobranch_omp(int party, const MiniDPFKey& key, uint64_t* out, int n);
void eval_full_domain_dpf(int party, const MiniDPFKey& key, uint64_t* out, int n);

// VAES-512 Basic (batch 4 parents)
void eval_full_domain_dpf_vaes(int party, const MiniDPFKey& key, uint64_t* out, int n);

// VAES-512 Interleaved (batch 8 parents, 4 VAES streams)
void eval_full_domain_dpf_vaes_interleaved(int party, const MiniDPFKey& key, uint64_t* out, int n);

// VAES-512 FAST: merged seed+t, naturally interleaved output, zero temp arrays
void eval_full_domain_dpf_fast(int party, const MiniDPFKey& key, uint64_t* out, int n);

// VAES-FAST + OpenMP
void eval_full_domain_dpf_fast_omp(int party, const MiniDPFKey& key, uint64_t* out, int n);

// AESNI-only version (no VAES-512), batch 4 parents -> 8 children
void eval_full_domain_dpf_aesni(int party, const MiniDPFKey& key, uint64_t* out, int n);

// Fused DPF full-domain eval + dot product: returns dot(v, dpf_vector)
uint64_t dot_product_dpf(int party, const MiniDPFKey& key, const uint64_t* v, int n);

// ============================================================================
// Secure Rank Core (batch-16 interleaved SCMP evaluation)
// ============================================================================
void secure_rank_core(int party, int vn, int Bin, int Bout, const MiniScmpKey* keys, uint64_t* rank_shares, const uint64_t* tilde);
void secure_rank_core_mt(int party, int vn, int Bin, int Bout, const MiniScmpKey* keys, uint64_t* rank_shares, const uint64_t* tilde, int n_threads);

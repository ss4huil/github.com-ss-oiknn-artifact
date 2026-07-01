/*
 * SCMP Benchmark with CORRECT fixed-key PRG (Guo et al. 2020 §6.2)
 * PRG(k) = H(0^k) || H(1^k) || H(2^k) || H(3^k)
 * H(x)   = AES_fixedkey(x) xor x   (MMO construction)
 *
 * Both keygen and eval use the SAME fixed-key PRG.
 *
 * Stages:
 *   1. Scalar FixedKey eval
 *   2. VAES-8x Half-Eval (batch 8, conditional plaintext)
 *   3. VAES-8x Full-Eval (batch 8, both branches)
 *   4. VAES-8x Full-Eval + ZMM mask blend
 *   5. Multi-threaded OpenMP
 */

#include <iostream>
#include <vector>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <immintrin.h>
#include <wmmintrin.h>
#include <omp.h>

#include <cryptoTools/Common/Defines.h>
#include <cryptoTools/Crypto/AES.h>
#include <cryptoTools/Crypto/PRNG.h>
#include "group_element.h"
#include "dcf.h"
#include "rank_comms.h"
#include "fk_impl.h"

using namespace osuCrypto;
using namespace std;

// ---- Global PRNGs (defined in prng.cpp, linked from fss lib) ----
extern osuCrypto::PRNG prng;
extern osuCrypto::PRNG prngShared;

// The global PRNG is not thread-safe.  When the three parties are run as
// threads in local socketpair mode they all call keygen wrappers that read
// from prng; protect those wrappers with a single mutex so concurrent calls
// cannot corrupt the PRNG's internal buffer.
static std::mutex g_prng_keygen_mutex;

// ============================================================================
// Fixed-key AES round keys (global, precomputed once)
// ============================================================================
static __m128i g_fk_rk[11];
static __m512i g_fk_rk_zmm[11];
static bool g_fk_ready = false;

inline __m128i keyexpand(__m128i key, __m128i kg) {
    kg = _mm_shuffle_epi32(kg, _MM_SHUFFLE(3,3,3,3));
    key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
    key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
    key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
    return _mm_xor_si128(key, kg);
}

void init_fixed_key() {
    if (g_fk_ready) return;
    cout << "INIT FK 1" << endl;
    __m128i userKey = _mm_set_epi8(36, -100, 50, -22, 92, -26, 49, 9,
                                   -82, -86, -51, -96, 98, -20, 29, -13);
    cout << "INIT FK 2" << endl;
    g_fk_rk[0] = userKey;
    cout << "INIT FK 3" << endl;
    g_fk_rk[1]  = keyexpand(g_fk_rk[0], _mm_aeskeygenassist_si128(g_fk_rk[0], 0x01));
    cout << "INIT FK 4" << endl;
    g_fk_rk[2]  = keyexpand(g_fk_rk[1], _mm_aeskeygenassist_si128(g_fk_rk[1], 0x02));
    g_fk_rk[3]  = keyexpand(g_fk_rk[2], _mm_aeskeygenassist_si128(g_fk_rk[2], 0x04));
    g_fk_rk[4]  = keyexpand(g_fk_rk[3], _mm_aeskeygenassist_si128(g_fk_rk[3], 0x08));
    g_fk_rk[5]  = keyexpand(g_fk_rk[4], _mm_aeskeygenassist_si128(g_fk_rk[4], 0x10));
    g_fk_rk[6]  = keyexpand(g_fk_rk[5], _mm_aeskeygenassist_si128(g_fk_rk[5], 0x20));
    g_fk_rk[7]  = keyexpand(g_fk_rk[6], _mm_aeskeygenassist_si128(g_fk_rk[6], 0x40));
    g_fk_rk[8]  = keyexpand(g_fk_rk[7], _mm_aeskeygenassist_si128(g_fk_rk[7], 0x80));
    g_fk_rk[9]  = keyexpand(g_fk_rk[8], _mm_aeskeygenassist_si128(g_fk_rk[8], 0x1B));
    g_fk_rk[10] = keyexpand(g_fk_rk[9], _mm_aeskeygenassist_si128(g_fk_rk[9], 0x36));
    cout << "INIT FK 5" << endl;
    for (int i = 0; i < 11; ++i) {
        g_fk_rk_zmm[i] = _mm512_broadcast_i32x4(g_fk_rk[i]);
    }
    cout << "INIT FK 6" << endl;
    g_fk_ready = true;
}

// ---- Scalar MMO: H(x) = AES_fk(x) xor x ----
inline block mmo_scalar(const block& x) {
    block ct;
    _mm_aesenc_si128(ct, g_fk_rk[0]); // dummy to use register
    // Actually do AES manually for scalar:
    __m128i m = _mm_xor_si128((__m128i)x, g_fk_rk[0]);
    m = _mm_aesenc_si128(m, g_fk_rk[1]);
    m = _mm_aesenc_si128(m, g_fk_rk[2]);
    m = _mm_aesenc_si128(m, g_fk_rk[3]);
    m = _mm_aesenc_si128(m, g_fk_rk[4]);
    m = _mm_aesenc_si128(m, g_fk_rk[5]);
    m = _mm_aesenc_si128(m, g_fk_rk[6]);
    m = _mm_aesenc_si128(m, g_fk_rk[7]);
    m = _mm_aesenc_si128(m, g_fk_rk[8]);
    m = _mm_aesenc_si128(m, g_fk_rk[9]);
    m = _mm_aesenclast_si128(m, g_fk_rk[10]);
    return (block)_mm_xor_si128(m, (__m128i)x);
}

// ---- Scalar Fixed-Key PRG (2-output) ----
// keep=0: outputs H(0^k), H(2^k)
// keep=1: outputs H(1^k), H(3^k)
inline void prg_fixedkey_scalar(const block& seed, uint8_t keep, block* out_seed, block* out_corr) {
    block x_seed, x_corr;
    if (keep == 0) {
        x_seed = _mm_xor_si128((__m128i)seed, (__m128i)ZeroBlock);
        x_corr = _mm_xor_si128((__m128i)seed, (__m128i)toBlock(0, 2));
    } else {
        x_seed = _mm_xor_si128((__m128i)seed, (__m128i)OneBlock);
        x_corr = _mm_xor_si128((__m128i)seed, (__m128i)toBlock(0, 3));
    }
    *out_seed = mmo_scalar((block)x_seed);
    *out_corr = mmo_scalar((block)x_corr);
}

// ---- Scalar Fixed-Key PRG (4-output, for keygen) ----
inline void prg_fixedkey_4(const block& seed, block* out0, block* out1, block* out2, block* out3) {
    block x0 = (block)_mm_xor_si128((__m128i)seed, (__m128i)ZeroBlock);
    block x1 = (block)_mm_xor_si128((__m128i)seed, (__m128i)OneBlock);
    block x2 = (block)_mm_xor_si128((__m128i)seed, (__m128i)toBlock(0, 2));
    block x3 = (block)_mm_xor_si128((__m128i)seed, (__m128i)toBlock(0, 3));
    *out0 = mmo_scalar(x0);
    *out1 = mmo_scalar(x1);
    *out2 = mmo_scalar(x2);
    *out3 = mmo_scalar(x3);
}

InterleavedDCFKey interleave_dcf_keys_n(const MiniDCFKey* keys[], int n) {
    InterleavedDCFKey ik;
    ik.Bin = keys[0]->Bin;
    ik.Bout = keys[0]->Bout;
    ik.batchSize = n;
    ik.cw.resize(ik.Bin * n);
    ik.v.resize(ik.Bin * n);
    for (int j = 0; j < n; ++j) {
        ik.s0[j] = keys[j]->s0;
        ik.g[j] = keys[j]->g;
        for (int i = 0; i < ik.Bin; ++i) {
            ik.cw[i * n + j] = keys[j]->cw[i];
            ik.v[i * n + j] = keys[j]->v[i];
        }
    }
    return ik;
}

void interleave_dcf_keys_16(const MiniDCFKey* keys[16], InterleavedDCFKey16* out) {
    out->Bin = keys[0]->Bin;
    out->Bout = keys[0]->Bout;
    out->batchSize = 16;
    for (int j = 0; j < 16; ++j) {
        out->s0[j] = keys[j]->s0;
        out->g[j] = keys[j]->g;
        for (int i = 0; i < out->Bin; ++i) {
            out->cw[i * 16 + j] = keys[j]->cw[i];
            out->v[i * 16 + j] = keys[j]->v[i];
        }
    }
}

void interleave_scmp_keys_16(const MiniScmpKey* keys0[16], const MiniScmpKey* keys1[16], InterleavedScmpKey16* out0, InterleavedScmpKey16* out1) {
    const MiniDCFKey* dcf_keys0[16];
    const MiniDCFKey* dcf_keys1[16];
    for (int j = 0; j < 16; ++j) {
        dcf_keys0[j] = &keys0[j]->dualDcf.dcf;
        dcf_keys1[j] = &keys1[j]->dualDcf.dcf;
        out0->sb[j] = keys0[j]->dualDcf.sb;
        out1->sb[j] = keys1[j]->dualDcf.sb;
        out0->rb[j] = keys0[j]->rb;
        out1->rb[j] = keys1[j]->rb;
    }
    out0->scmpBin = keys0[0]->Bin;
    out1->scmpBin = keys1[0]->Bin;
    interleave_dcf_keys_16(dcf_keys0, &out0->dcf);
    interleave_dcf_keys_16(dcf_keys1, &out1->dcf);
}

// ============================================================================
// Fixed-key DCF keygen (exact EzPC logic, only PRG replaced)
// ============================================================================
pair<MiniDCFKey, MiniDCFKey> keygen_dcf_fixedkey_prng(PRNG& rng, int Bin, int Bout, uint64_t alpha, uint64_t payload) {
    static const block notOneBlock = toBlock(~0ULL, ~1ULL);
    static const block notThreeBlock = toBlock(~0ULL, ~3ULL);
    uint64_t m = mask_of(Bout);
    bool greaterThan = false;

    auto s = rng.get<std::array<block, 2>>();
    s[0] = (s[0] & notOneBlock) ^ ((s[1] & OneBlock) ^ OneBlock);

    MiniDCFKey k0, k1;
    k0.Bin = k1.Bin = Bin;
    k0.Bout = k1.Bout = Bout;
    k0.s0 = s[0]; k1.s0 = s[1];
    k0.cw.resize(Bin); k1.cw.resize(Bin);
    k0.v.resize(Bin); k1.v.resize(Bin);

    uint64_t v_alpha = 0;

    for (int i = 0; i < Bin; ++i) {
        uint8_t keep = (alpha >> (Bin - 1 - i)) & 1;
        block a = toBlock(keep);

        block ss0 = s[0] & notThreeBlock;
        block ss1 = s[1] & notThreeBlock;

        block si[2][2], vi[2][2];
        prg_fixedkey_4(ss0, &si[0][0], &si[0][1], &vi[0][0], &vi[0][1]);
        prg_fixedkey_4(ss1, &si[1][0], &si[1][1], &vi[1][0], &vi[1][1]);

        uint8_t ti0 = lsb(s[0]);
        uint8_t ti1 = lsb(s[1]);
        uint64_t sign = (ti1 == 1) ? ~0ULL : 1;

        uint64_t vi_00 = _mm_cvtsi128_si64x(vi[0][0]);
        uint64_t vi_01 = _mm_cvtsi128_si64x(vi[0][1]);
        uint64_t vi_10 = _mm_cvtsi128_si64x(vi[1][0]);
        uint64_t vi_11 = _mm_cvtsi128_si64x(vi[1][1]);

        uint64_t vi_0_keep = (keep == 0) ? vi_00 : vi_01;
        uint64_t vi_0_lose = (keep == 0) ? vi_01 : vi_00;
        uint64_t vi_1_keep = (keep == 0) ? vi_10 : vi_11;
        uint64_t vi_1_lose = (keep == 0) ? vi_11 : vi_10;

        uint64_t v_i = (sign * (-v_alpha - vi_0_lose + vi_1_lose)) & m;
        if (keep == 0 && greaterThan) {
            v_i = (v_i + sign * (payload & m)) & m;
        } else if (keep == 1 && !greaterThan) {
            v_i = (v_i + sign * (payload & m)) & m;
        }
        v_alpha = (v_alpha - vi_1_keep + vi_0_keep + sign * v_i) & m;

        block siXOR_L = si[0][0] ^ si[1][0];
        block siXOR_R = si[0][1] ^ si[1][1];
        block tL = (OneBlock & siXOR_L) ^ a ^ OneBlock;
        block tR = (OneBlock & siXOR_R) ^ a;
        block scw = ((keep == 0) ? siXOR_R : siXOR_L) & notThreeBlock;

        block cw = scw ^ (tL << 1) ^ tR;
        k0.cw[i] = k1.cw[i] = cw;
        k0.v[i] = k1.v[i] = (int64_t)v_i;

        block si0_keep = si[0][keep];
        block si1_keep = si[1][keep];
        block t_keep = (keep == 0) ? tL : tR;

        s[0] = si0_keep ^ (zeroAndAllOne[ti0] & (scw ^ t_keep));
        s[1] = si1_keep ^ (zeroAndAllOne[ti1] & (scw ^ t_keep));
    }

    uint64_t s0_final = _mm_cvtsi128_si64x(s[0] & notThreeBlock);
    uint64_t s1_final = _mm_cvtsi128_si64x(s[1] & notThreeBlock);
    uint64_t g = (s1_final - s0_final - v_alpha) & m;
    if (lsb(s[1]) == 1) g = (-g) & m;
    k0.g = k1.g = (int64_t)g;

    return {k0, k1};
}

pair<MiniDCFKey, MiniDCFKey> keygen_dcf_fixedkey(int Bin, int Bout, uint64_t alpha, uint64_t payload) {
    std::lock_guard<std::mutex> lock(g_prng_keygen_mutex);
    return keygen_dcf_fixedkey_prng(prng, Bin, Bout, alpha, payload);
}

// ---- DualDCF keygen ----
pair<MiniDualDCFKey, MiniDualDCFKey> keygen_dual_dcf_fixedkey_prng(PRNG& rng, int Bin, int Bout, uint64_t idx, uint64_t payload1, uint64_t payload2) {
    uint64_t m = mask_of(Bout);
    uint64_t payload = (payload1 + m - payload2 + 1) & m;
    auto [dcf0, dcf1] = keygen_dcf_fixedkey_prng(rng, Bin, Bout, idx, payload);
    uint64_t sb0 = rng.get<uint64_t>() & m;
    uint64_t sb1 = (payload2 + m - sb0 + 1) & m;
    MiniDualDCFKey k0, k1;
    k0.Bin = k1.Bin = Bin;
    k0.Bout = k1.Bout = Bout;
    k0.sb = (int64_t)sb0; k1.sb = (int64_t)sb1;
    k0.dcf = std::move(dcf0); k1.dcf = std::move(dcf1);
    return {k0, k1};
}

pair<MiniDualDCFKey, MiniDualDCFKey> keygen_dual_dcf_fixedkey(int Bin, int Bout, uint64_t idx, uint64_t payload1, uint64_t payload2) {
    std::lock_guard<std::mutex> lock(g_prng_keygen_mutex);
    return keygen_dual_dcf_fixedkey_prng(prng, Bin, Bout, idx, payload1, payload2);
}

// ---- SCMP keygen ----
pair<MiniScmpKey, MiniScmpKey> keygen_scmp_fixedkey_prng(PRNG& rng, int Bin, int Bout, uint64_t rin1, uint64_t rin2, uint64_t rout) {
    uint64_t m = mask_of(Bin);
    uint64_t y = (m - (rin1 - rin2) + 1) & m;
    uint8_t y_msb = (y >> (Bin - 1)) & 1;
    uint64_t y_idx = (y - ((uint64_t)y_msb << (Bin - 1))) & m;
    uint64_t payload1 = (1 ^ y_msb) & mask_of(Bout);
    uint64_t payload2 = y_msb & mask_of(Bout);
    auto [dual0, dual1] = keygen_dual_dcf_fixedkey_prng(rng, Bin - 1, Bout, y_idx, payload1, payload2);
    MiniScmpKey k0, k1;
    k0.Bin = k1.Bin = Bin;
    k0.Bout = k1.Bout = Bout;
    k0.dualDcf = std::move(dual0);
    k1.dualDcf = std::move(dual1);
    k0.rb = rout & mask_of(Bout);
    k1.rb = rout & mask_of(Bout);
    return {k0, k1};
}

pair<MiniScmpKey, MiniScmpKey> keygen_scmp_fixedkey(int Bin, int Bout, uint64_t rin1, uint64_t rin2, uint64_t rout) {
    std::lock_guard<std::mutex> lock(g_prng_keygen_mutex);
    return keygen_scmp_fixedkey_prng(prng, Bin, Bout, rin1, rin2, rout);
}

// ============================================================================
// In-place key generation (no allocations — caller pre-sizes vectors)
// ============================================================================
void keygen_dcf_fixedkey_prng_inplace(PRNG& rng, int Bin, int Bout, uint64_t alpha, uint64_t payload, MiniDCFKey& k0, MiniDCFKey& k1) {
    static const block notOneBlock = toBlock(~0ULL, ~1ULL);
    static const block notThreeBlock = toBlock(~0ULL, ~3ULL);
    uint64_t m = mask_of(Bout);
    bool greaterThan = false;

    auto s = rng.get<std::array<block, 2>>();
    s[0] = (s[0] & notOneBlock) ^ ((s[1] & OneBlock) ^ OneBlock);

    k0.Bin = k1.Bin = Bin;
    k0.Bout = k1.Bout = Bout;
    k0.s0 = s[0]; k1.s0 = s[1];
    // Caller must have pre-sized cw and v to Bin

    uint64_t v_alpha = 0;

    for (int i = 0; i < Bin; ++i) {
        uint8_t keep = (alpha >> (Bin - 1 - i)) & 1;
        block a = toBlock(keep);

        block ss0 = s[0] & notThreeBlock;
        block ss1 = s[1] & notThreeBlock;

        block si[2][2], vi[2][2];
        prg_fixedkey_4(ss0, &si[0][0], &si[0][1], &vi[0][0], &vi[0][1]);
        prg_fixedkey_4(ss1, &si[1][0], &si[1][1], &vi[1][0], &vi[1][1]);

        uint8_t ti0 = lsb(s[0]);
        uint8_t ti1 = lsb(s[1]);
        uint64_t sign = (ti1 == 1) ? ~0ULL : 1;

        uint64_t vi_00 = _mm_cvtsi128_si64x(vi[0][0]);
        uint64_t vi_01 = _mm_cvtsi128_si64x(vi[0][1]);
        uint64_t vi_10 = _mm_cvtsi128_si64x(vi[1][0]);
        uint64_t vi_11 = _mm_cvtsi128_si64x(vi[1][1]);

        uint64_t vi_0_keep = (keep == 0) ? vi_00 : vi_01;
        uint64_t vi_0_lose = (keep == 0) ? vi_01 : vi_00;
        uint64_t vi_1_keep = (keep == 0) ? vi_10 : vi_11;
        uint64_t vi_1_lose = (keep == 0) ? vi_11 : vi_10;

        uint64_t v_i = (sign * (-v_alpha - vi_0_lose + vi_1_lose)) & m;
        if (keep == 0 && greaterThan) {
            v_i = (v_i + sign * (payload & m)) & m;
        } else if (keep == 1 && !greaterThan) {
            v_i = (v_i + sign * (payload & m)) & m;
        }
        v_alpha = (v_alpha - vi_1_keep + vi_0_keep + sign * v_i) & m;

        block siXOR_L = si[0][0] ^ si[1][0];
        block siXOR_R = si[0][1] ^ si[1][1];
        block tL = (OneBlock & siXOR_L) ^ a ^ OneBlock;
        block tR = (OneBlock & siXOR_R) ^ a;
        block scw = ((keep == 0) ? siXOR_R : siXOR_L) & notThreeBlock;

        block cw = scw ^ (tL << 1) ^ tR;
        k0.cw[i] = k1.cw[i] = cw;
        k0.v[i] = k1.v[i] = (int64_t)v_i;

        block si0_keep = si[0][keep];
        block si1_keep = si[1][keep];
        block t_keep = (keep == 0) ? tL : tR;

        s[0] = si0_keep ^ (zeroAndAllOne[ti0] & (scw ^ t_keep));
        s[1] = si1_keep ^ (zeroAndAllOne[ti1] & (scw ^ t_keep));
    }

    uint64_t s0_final = _mm_cvtsi128_si64x(s[0] & notThreeBlock);
    uint64_t s1_final = _mm_cvtsi128_si64x(s[1] & notThreeBlock);
    uint64_t g = (s1_final - s0_final - v_alpha) & m;
    if (lsb(s[1]) == 1) g = (-g) & m;
    k0.g = k1.g = (int64_t)g;
}

void keygen_dual_dcf_fixedkey_prng_inplace(PRNG& rng, int Bin, int Bout, uint64_t idx, uint64_t payload1, uint64_t payload2, MiniDualDCFKey& k0, MiniDualDCFKey& k1) {
    uint64_t m = mask_of(Bout);
    uint64_t payload = (payload1 + m - payload2 + 1) & m;
    keygen_dcf_fixedkey_prng_inplace(rng, Bin, Bout, idx, payload, k0.dcf, k1.dcf);
    uint64_t sb0 = rng.get<uint64_t>() & m;
    uint64_t sb1 = (payload2 + m - sb0 + 1) & m;
    k0.Bin = k1.Bin = Bin;
    k0.Bout = k1.Bout = Bout;
    k0.sb = (int64_t)sb0; k1.sb = (int64_t)sb1;
}

void keygen_scmp_fixedkey_prng_inplace(PRNG& rng, int Bin, int Bout, uint64_t rin1, uint64_t rin2, uint64_t rout, MiniScmpKey& k0, MiniScmpKey& k1) {
    uint64_t m = mask_of(Bin);
    uint64_t y = (m - (rin1 - rin2) + 1) & m;
    uint8_t y_msb = (y >> (Bin - 1)) & 1;
    uint64_t y_idx = (y - ((uint64_t)y_msb << (Bin - 1))) & m;
    uint64_t payload1 = (1 ^ y_msb) & mask_of(Bout);
    uint64_t payload2 = y_msb & mask_of(Bout);
    keygen_dual_dcf_fixedkey_prng_inplace(rng, Bin - 1, Bout, y_idx, payload1, payload2, k0.dualDcf, k1.dualDcf);
    k0.Bin = k1.Bin = Bin;
    k0.Bout = k1.Bout = Bout;
    k0.rb = rout & mask_of(Bout);
    k1.rb = rout & mask_of(Bout);
}

// ============================================================================
// Scalar eval
// ============================================================================
uint64_t eval_mini_dcf(int party_id, const MiniDCFKey& key, uint64_t x) {
    static const block notThreeBlock = toBlock(~0ULL, ~3ULL);
    block s = key.s0;
    int64_t v_share = 0;
    uint64_t sign = (party_id == SERVER1) ? ~0ULL : 1;
    uint64_t m = mask_of(key.Bout);

    for (int i = 0; i < key.Bin; ++i) {
        uint8_t keep = (x >> (key.Bin - 1 - i)) & 1;
        block ss = s & notThreeBlock;
        block ct_seed, ct_corr;
        prg_fixedkey_scalar(ss, keep, &ct_seed, &ct_corr);

        uint8_t t_prev = lsb(s);
        block mask = zeroAndAllOne[t_prev];

        block cw = key.cw[i];
        block scw = cw & notThreeBlock;
        block tL = (cw >> 1) & OneBlock;
        block tR = cw & OneBlock;
        block ds = (keep == 0) ? tL : tR;

        s = ((scw ^ ds) & mask) ^ ct_seed;

        uint64_t ct_corr_val = _mm_cvtsi128_si64x(ct_corr);
        uint64_t term = ct_corr_val + (uint64_t)t_prev * (uint64_t)key.v[i];
        v_share += (int64_t)(sign * term);
    }

    uint8_t t_final = lsb(s);
    uint64_t s_final = _mm_cvtsi128_si64x(s & notThreeBlock);
    int64_t final_term = (int64_t)s_final;
    if (t_final) final_term += key.g;
    if (party_id == SERVER1) final_term = -final_term;

    int64_t result = v_share + final_term;
    return (uint64_t)result & m;
}

uint64_t eval_mini_dual_dcf(int party_id, const MiniDualDCFKey& key, uint64_t x) {
    uint64_t res = eval_mini_dcf(party_id, key.dcf, x);
    return (res + (uint64_t)key.sb) & mask_of(key.Bout);
}

uint64_t eval_mini_scmp(int party_id, const MiniScmpKey& key, uint64_t x, uint64_t y) {
    uint64_t mask_bin = mask_of(key.Bin);
    uint64_t z = (x - y) & mask_bin;
    uint8_t z_msb = (z >> (key.Bin - 1)) & 1;
    uint64_t z_n_1 = (z - ((uint64_t)z_msb << (key.Bin - 1))) & mask_bin;
    uint64_t mask_idx = mask_of(key.Bin - 1);
    uint64_t z_idx = (((1ULL << (key.Bin - 1)) - z_n_1 - 1) & mask_idx);
    uint64_t mb = eval_mini_dual_dcf(party_id, key.dualDcf, z_idx);
    uint64_t result = (uint64_t)party_id - ((uint64_t)party_id * z_msb + mb - 2ULL * z_msb * mb);
    return (result + (uint64_t)key.rb) & mask_of(key.Bout);
}

// ============================================================================
// Scalar stripped eval (for breakdown profiling)
// ============================================================================
uint64_t eval_mini_dcf_prg_only(int party_id, const MiniDCFKey& key, uint64_t x) {
    static const block notThreeBlock = toBlock(~0ULL, ~3ULL);
    block s = key.s0;
    uint64_t dummy = 0;
    for (int i = 0; i < key.Bin; ++i) {
        uint8_t keep = (x >> (key.Bin - 1 - i)) & 1;
        block ss = s & notThreeBlock;
        block ct_seed, ct_corr;
        prg_fixedkey_scalar(ss, keep, &ct_seed, &ct_corr);

        // Preserve memory access patterns
        block cw = key.cw[i];
        int64_t v = key.v[i];
        (void)cw;
        (void)v;

        dummy ^= _mm_cvtsi128_si64x(ct_seed) ^ _mm_cvtsi128_si64x(ct_corr);
    }
    return dummy;
}

uint64_t eval_mini_dcf_prg_path(int party_id, const MiniDCFKey& key, uint64_t x) {
    static const block notThreeBlock = toBlock(~0ULL, ~3ULL);
    block s = key.s0;
    uint64_t dummy = 0;
    for (int i = 0; i < key.Bin; ++i) {
        uint8_t keep = (x >> (key.Bin - 1 - i)) & 1;
        block ss = s & notThreeBlock;
        block ct_seed, ct_corr;
        prg_fixedkey_scalar(ss, keep, &ct_seed, &ct_corr);

        uint8_t t_prev = lsb(s);
        block mask = zeroAndAllOne[t_prev];

        block cw = key.cw[i];
        block scw = cw & notThreeBlock;
        block tL = (cw >> 1) & OneBlock;
        block tR = cw & OneBlock;
        block ds = (keep == 0) ? tL : tR;

        s = ((scw ^ ds) & mask) ^ ct_seed;

        dummy ^= _mm_cvtsi128_si64x(ct_corr);
    }
    return dummy;
}

uint64_t eval_mini_dcf_full(int party_id, const MiniDCFKey& key, uint64_t x) {
    return eval_mini_dcf(party_id, key, x);
}

// ============================================================================
// VAES Batch eval (8-wide, fixed-key with MMO)
// ============================================================================

#if defined(__VAES__) && defined(__AVX512F__)

inline void prg_fixedkey_8x(
    const __m512i& seed, const __m512i& pt0, const __m512i& pt1,
    __m512i* out0, __m512i* out1)
{
    // MMO: compute x = seed ^ pt, then AES(x) ^ x
    __m512i x0 = _mm512_xor_si512(seed, pt0);
    __m512i x1 = _mm512_xor_si512(seed, pt1);

    __m512i m0 = _mm512_xor_si512(x0, g_fk_rk_zmm[0]);
    __m512i m1 = _mm512_xor_si512(x1, g_fk_rk_zmm[0]);
    m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[1]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[1]);
    m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[2]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[2]);
    m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[3]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[3]);
    m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[4]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[4]);
    m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[5]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[5]);
    m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[6]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[6]);
    m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[7]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[7]);
    m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[8]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[8]);
    m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[9]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[9]);
    __m512i ct0 = _mm512_aesenclast_epi128(m0, g_fk_rk_zmm[10]);
    __m512i ct1 = _mm512_aesenclast_epi128(m1, g_fk_rk_zmm[10]);

    // MMO finalization: output = AES(x) ^ x
    *out0 = _mm512_xor_si512(ct0, x0);
    *out1 = _mm512_xor_si512(ct1, x1);
}

// Batch DCF eval (8-wide) -- HALF EVAL
void eval_batch8_dcf(
    int party,
    const MiniDCFKey* keys[8],
    const uint64_t xs[8],
    uint64_t outs[8])
{
    const int Bin = keys[0]->Bin;
    block s[8];
    for (int i = 0; i < 8; ++i) s[i] = keys[i]->s0;
    uint64_t v_share[8] = {0};
    uint64_t sign = (party == SERVER1) ? ~0ULL : 1;

    for (int i = 0; i < Bin; ++i) {
        uint8_t keep[8];
        for (int j = 0; j < 8; ++j) keep[j] = (xs[j] >> (Bin - 1 - i)) & 1;

        alignas(64) block seed_blocks[8];
        for (int j = 0; j < 8; ++j) seed_blocks[j] = s[j] & toBlock(~0ULL, ~3ULL);
        __m512i seed_lo = _mm512_load_si512((__m512i*)&seed_blocks[0]);
        __m512i seed_hi = _mm512_load_si512((__m512i*)&seed_blocks[4]);

        alignas(64) block pt0_blocks[8], pt1_blocks[8];
        for (int j = 0; j < 8; ++j) {
            pt0_blocks[j] = keep[j] ? OneBlock : ZeroBlock;
            pt1_blocks[j] = keep[j] ? toBlock(0, 3) : toBlock(0, 2);
        }
        __m512i pt0_lo = _mm512_load_si512((__m512i*)&pt0_blocks[0]);
        __m512i pt0_hi = _mm512_load_si512((__m512i*)&pt0_blocks[4]);
        __m512i pt1_lo = _mm512_load_si512((__m512i*)&pt1_blocks[0]);
        __m512i pt1_hi = _mm512_load_si512((__m512i*)&pt1_blocks[4]);

        __m512i ct0_lo, ct1_lo, ct0_hi, ct1_hi;
        prg_fixedkey_8x(seed_lo, pt0_lo, pt1_lo, &ct0_lo, &ct1_lo);
        prg_fixedkey_8x(seed_hi, pt0_hi, pt1_hi, &ct0_hi, &ct1_hi);

        alignas(64) block ct0[8], ct1[8];
        _mm512_store_si512((__m512i*)&ct0[0], ct0_lo);
        _mm512_store_si512((__m512i*)&ct0[4], ct0_hi);
        _mm512_store_si512((__m512i*)&ct1[0], ct1_lo);
        _mm512_store_si512((__m512i*)&ct1[4], ct1_hi);

        for (int j = 0; j < 8; ++j) {
            uint8_t t = lsb(s[j]);
            block mask = t ? toBlock(~0ULL, ~0ULL) : toBlock(0, 0);
            block cw = keys[j]->cw[i];
            block scw = cw & toBlock(~0ULL, ~3ULL);
            block tL = (cw >> 1) & OneBlock;
            block tR = cw & OneBlock;
            block ds = keep[j] ? tR : tL;
            s[j] = ((scw ^ ds) & mask) ^ ct0[j];

            uint64_t ct1_val = _mm_cvtsi128_si64x(ct1[j]);
            uint64_t term = ct1_val + (uint64_t)t * (uint64_t)keys[j]->v[i];
            v_share[j] += sign * term;
        }
    }
    for (int j = 0; j < 8; ++j) {
        uint64_t s_conv = _mm_cvtsi128_si64x(s[j] & toBlock(~0ULL, ~3ULL));
        uint64_t final_term = s_conv;
        if (lsb(s[j])) final_term += keys[j]->g;
        if (party == SERVER1) final_term = ~final_term + 1;
        outs[j] = (v_share[j] + final_term) & mask_of(keys[j]->Bout);
    }
}

// Batch DCF eval (8-wide) -- HALF EVAL stripped variants for breakdown
void eval_batch8_dcf_prg_only(
    int party,
    const MiniDCFKey* keys[8],
    const uint64_t xs[8],
    uint64_t outs[8])
{
    (void)party; (void)outs;
    const int Bin = keys[0]->Bin;
    block s[8];
    for (int i = 0; i < 8; ++i) s[i] = keys[i]->s0;
    uint64_t dummy = 0;

    for (int i = 0; i < Bin; ++i) {
        uint8_t keep[8];
        for (int j = 0; j < 8; ++j) keep[j] = (xs[j] >> (Bin - 1 - i)) & 1;

        alignas(64) block seed_blocks[8];
        for (int j = 0; j < 8; ++j) seed_blocks[j] = s[j] & toBlock(~0ULL, ~3ULL);
        __m512i seed_lo = _mm512_load_si512((__m512i*)&seed_blocks[0]);
        __m512i seed_hi = _mm512_load_si512((__m512i*)&seed_blocks[4]);

        alignas(64) block pt0_blocks[8], pt1_blocks[8];
        for (int j = 0; j < 8; ++j) {
            pt0_blocks[j] = keep[j] ? OneBlock : ZeroBlock;
            pt1_blocks[j] = keep[j] ? toBlock(0, 3) : toBlock(0, 2);
        }
        __m512i pt0_lo = _mm512_load_si512((__m512i*)&pt0_blocks[0]);
        __m512i pt0_hi = _mm512_load_si512((__m512i*)&pt0_blocks[4]);
        __m512i pt1_lo = _mm512_load_si512((__m512i*)&pt1_blocks[0]);
        __m512i pt1_hi = _mm512_load_si512((__m512i*)&pt1_blocks[4]);

        __m512i ct0_lo, ct1_lo, ct0_hi, ct1_hi;
        prg_fixedkey_8x(seed_lo, pt0_lo, pt1_lo, &ct0_lo, &ct1_lo);
        prg_fixedkey_8x(seed_hi, pt0_hi, pt1_hi, &ct0_hi, &ct1_hi);

        alignas(64) block ct0[8];
        _mm512_store_si512((__m512i*)&ct0[0], ct0_lo);
        _mm512_store_si512((__m512i*)&ct0[4], ct0_hi);

        for (int j = 0; j < 8; ++j) {
            s[j] = ct0[j];  // keep dependency chain minimal
            dummy ^= _mm_cvtsi128_si64x(ct0[j]);
        }
    }
    outs[0] = dummy;
}

void eval_batch8_dcf_prg_path(
    int party,
    const MiniDCFKey* keys[8],
    const uint64_t xs[8],
    uint64_t outs[8])
{
    (void)party;
    const int Bin = keys[0]->Bin;
    block s[8];
    for (int i = 0; i < 8; ++i) s[i] = keys[i]->s0;
    uint64_t dummy = 0;

    for (int i = 0; i < Bin; ++i) {
        uint8_t keep[8];
        for (int j = 0; j < 8; ++j) keep[j] = (xs[j] >> (Bin - 1 - i)) & 1;

        alignas(64) block seed_blocks[8];
        for (int j = 0; j < 8; ++j) seed_blocks[j] = s[j] & toBlock(~0ULL, ~3ULL);
        __m512i seed_lo = _mm512_load_si512((__m512i*)&seed_blocks[0]);
        __m512i seed_hi = _mm512_load_si512((__m512i*)&seed_blocks[4]);

        alignas(64) block pt0_blocks[8], pt1_blocks[8];
        for (int j = 0; j < 8; ++j) {
            pt0_blocks[j] = keep[j] ? OneBlock : ZeroBlock;
            pt1_blocks[j] = keep[j] ? toBlock(0, 3) : toBlock(0, 2);
        }
        __m512i pt0_lo = _mm512_load_si512((__m512i*)&pt0_blocks[0]);
        __m512i pt0_hi = _mm512_load_si512((__m512i*)&pt0_blocks[4]);
        __m512i pt1_lo = _mm512_load_si512((__m512i*)&pt1_blocks[0]);
        __m512i pt1_hi = _mm512_load_si512((__m512i*)&pt1_blocks[4]);

        __m512i ct0_lo, ct1_lo, ct0_hi, ct1_hi;
        prg_fixedkey_8x(seed_lo, pt0_lo, pt1_lo, &ct0_lo, &ct1_lo);
        prg_fixedkey_8x(seed_hi, pt0_hi, pt1_hi, &ct0_hi, &ct1_hi);

        alignas(64) block ct0[8], ct1[8];
        _mm512_store_si512((__m512i*)&ct0[0], ct0_lo);
        _mm512_store_si512((__m512i*)&ct0[4], ct0_hi);
        _mm512_store_si512((__m512i*)&ct1[0], ct1_lo);
        _mm512_store_si512((__m512i*)&ct1[4], ct1_hi);

        for (int j = 0; j < 8; ++j) {
            uint8_t t = lsb(s[j]);
            block mask = t ? toBlock(~0ULL, ~0ULL) : toBlock(0, 0);
            block cw = keys[j]->cw[i];
            block scw = cw & toBlock(~0ULL, ~3ULL);
            block tL = (cw >> 1) & OneBlock;
            block tR = cw & OneBlock;
            block ds = keep[j] ? tR : tL;
            s[j] = ((scw ^ ds) & mask) ^ ct0[j];
            dummy ^= _mm_cvtsi128_si64x(ct1[j]);
        }
    }
    outs[0] = dummy;
}

// Batch DCF eval (8-wide) -- FULL EVAL (both branches)
void eval_batch8_dcf_fullev(
    int party,
    const MiniDCFKey* keys[8],
    const uint64_t xs[8],
    uint64_t outs[8])
{
    const int Bin = keys[0]->Bin;
    block s[8];
    for (int i = 0; i < 8; ++i) s[i] = keys[i]->s0;
    uint64_t v_share[8] = {0};
    uint64_t sign = (party == SERVER1) ? ~0ULL : 1;

    __m512i PT0_ZMM = _mm512_broadcast_i64x2(ZeroBlock);
    __m512i PT1_ZMM = _mm512_broadcast_i64x2(OneBlock);
    __m512i PT2_ZMM = _mm512_broadcast_i64x2(toBlock(0, 2));
    __m512i PT3_ZMM = _mm512_broadcast_i64x2(toBlock(0, 3));

    for (int i = 0; i < Bin; ++i) {
        uint8_t keep[8];
        for (int j = 0; j < 8; ++j) keep[j] = (xs[j] >> (Bin - 1 - i)) & 1;

        alignas(64) block seed_blocks[8];
        for (int j = 0; j < 8; ++j) seed_blocks[j] = s[j] & toBlock(~0ULL, ~3ULL);
        __m512i seed_lo = _mm512_load_si512((__m512i*)&seed_blocks[0]);
        __m512i seed_hi = _mm512_load_si512((__m512i*)&seed_blocks[4]);

        __m512i ct_left0_lo, ct_left1_lo, ct_left0_hi, ct_left1_hi;
        prg_fixedkey_8x(seed_lo, PT0_ZMM, PT2_ZMM, &ct_left0_lo, &ct_left1_lo);
        prg_fixedkey_8x(seed_hi, PT0_ZMM, PT2_ZMM, &ct_left0_hi, &ct_left1_hi);

        __m512i ct_right0_lo, ct_right1_lo, ct_right0_hi, ct_right1_hi;
        prg_fixedkey_8x(seed_lo, PT1_ZMM, PT3_ZMM, &ct_right0_lo, &ct_right1_lo);
        prg_fixedkey_8x(seed_hi, PT1_ZMM, PT3_ZMM, &ct_right0_hi, &ct_right1_hi);

        alignas(64) block ct_left0[8], ct_left1[8], ct_right0[8], ct_right1[8];
        _mm512_store_si512((__m512i*)&ct_left0[0], ct_left0_lo);
        _mm512_store_si512((__m512i*)&ct_left0[4], ct_left0_hi);
        _mm512_store_si512((__m512i*)&ct_left1[0], ct_left1_lo);
        _mm512_store_si512((__m512i*)&ct_left1[4], ct_left1_hi);
        _mm512_store_si512((__m512i*)&ct_right0[0], ct_right0_lo);
        _mm512_store_si512((__m512i*)&ct_right0[4], ct_right0_hi);
        _mm512_store_si512((__m512i*)&ct_right1[0], ct_right1_lo);
        _mm512_store_si512((__m512i*)&ct_right1[4], ct_right1_hi);

        for (int j = 0; j < 8; ++j) {
            uint8_t t = lsb(s[j]);
            block mask = t ? toBlock(~0ULL, ~0ULL) : toBlock(0, 0);
            block cw = keys[j]->cw[i];
            block scw = cw & toBlock(~0ULL, ~3ULL);
            block ds_left  = (cw >> 1) & OneBlock;  // tL
            block ds_right = cw & OneBlock;         // tR
            block left  = ((scw ^ ds_left)  & mask) ^ ct_left0[j];
            block right = ((scw ^ ds_right) & mask) ^ ct_right0[j];
            s[j] = keep[j] ? right : left;

            uint64_t ct1_val = keep[j] ? _mm_cvtsi128_si64x(ct_right1[j]) : _mm_cvtsi128_si64x(ct_left1[j]);
            uint64_t term = ct1_val + (uint64_t)t * (uint64_t)keys[j]->v[i];
            v_share[j] += sign * term;
        }
    }
    for (int j = 0; j < 8; ++j) {
        uint64_t s_conv = _mm_cvtsi128_si64x(s[j] & toBlock(~0ULL, ~3ULL));
        uint64_t final_term = s_conv;
        if (lsb(s[j])) final_term += keys[j]->g;
        if (party == SERVER1) final_term = ~final_term + 1;
        outs[j] = (v_share[j] + final_term) & mask_of(keys[j]->Bout);
    }
}

// Batch DCF eval (8-wide) -- FULL EVAL + ZMM mask blend
void eval_batch8_dcf_fullev_zmm(
    int party,
    const MiniDCFKey* keys[8],
    const uint64_t xs[8],
    uint64_t outs[8])
{
    const int Bin = keys[0]->Bin;
    alignas(64) block s[8];
    for (int i = 0; i < 8; ++i) s[i] = keys[i]->s0;
    __m512i v_share_vec = _mm512_setzero_si512();

    __m512i PT0_ZMM = _mm512_broadcast_i64x2(ZeroBlock);
    __m512i PT1_ZMM = _mm512_broadcast_i64x2(OneBlock);
    __m512i PT2_ZMM = _mm512_broadcast_i64x2(toBlock(0, 2));
    __m512i PT3_ZMM = _mm512_broadcast_i64x2(toBlock(0, 3));
    __m512i ZERO_ZMM = _mm512_setzero_si512();
    __m512i NOT3_ZMM = _mm512_broadcast_i64x2(toBlock(~0ULL, ~3ULL));

    for (int i = 0; i < Bin; ++i) {
        uint8_t keep[8];
        for (int j = 0; j < 8; ++j) keep[j] = (xs[j] >> (Bin - 1 - i)) & 1;

        alignas(64) block seed_blocks[8];
        for (int j = 0; j < 8; ++j) seed_blocks[j] = s[j] & toBlock(~0ULL, ~3ULL);
        __m512i seed_lo = _mm512_load_si512((__m512i*)&seed_blocks[0]);
        __m512i seed_hi = _mm512_load_si512((__m512i*)&seed_blocks[4]);

        __m512i ct_left0_lo, ct_left1_lo, ct_left0_hi, ct_left1_hi;
        prg_fixedkey_8x(seed_lo, PT0_ZMM, PT2_ZMM, &ct_left0_lo, &ct_left1_lo);
        prg_fixedkey_8x(seed_hi, PT0_ZMM, PT2_ZMM, &ct_left0_hi, &ct_left1_hi);

        __m512i ct_right0_lo, ct_right1_lo, ct_right0_hi, ct_right1_hi;
        prg_fixedkey_8x(seed_lo, PT1_ZMM, PT3_ZMM, &ct_right0_lo, &ct_right1_lo);
        prg_fixedkey_8x(seed_hi, PT1_ZMM, PT3_ZMM, &ct_right0_hi, &ct_right1_hi);

        uint64_t s_bits[8];
        for (int j = 0; j < 8; ++j) s_bits[j] = _mm_cvtsi128_si64x(s[j]);
        __mmask8 t_mask_lo = 0, t_mask_hi = 0;
        __mmask8 keep_mask_lo = 0, keep_mask_hi = 0;
        for (int j = 0; j < 4; ++j) {
            if (s_bits[j]     & 1) t_mask_lo   |= (__mmask8)(0x3 << (2*j));
            if (s_bits[j + 4] & 1) t_mask_hi   |= (__mmask8)(0x3 << (2*j));
            if (keep[j])           keep_mask_lo |= (__mmask8)(0x3 << (2*j));
            if (keep[j + 4])       keep_mask_hi |= (__mmask8)(0x3 << (2*j));
        }

        alignas(64) block scw_blocks[8], tL_blocks[8], tR_blocks[8];
        for (int j = 0; j < 8; ++j) {
            scw_blocks[j] = keys[j]->cw[i] & toBlock(~0ULL, ~3ULL);
            tL_blocks[j]  = (keys[j]->cw[i] >> 1) & OneBlock;
            tR_blocks[j]  = keys[j]->cw[i] & OneBlock;
        }
        __m512i scw_lo = _mm512_load_si512((__m512i*)&scw_blocks[0]);
        __m512i scw_hi = _mm512_load_si512((__m512i*)&scw_blocks[4]);
        __m512i tL_lo  = _mm512_load_si512((__m512i*)&tL_blocks[0]);
        __m512i tL_hi  = _mm512_load_si512((__m512i*)&tL_blocks[4]);
        __m512i tR_lo  = _mm512_load_si512((__m512i*)&tR_blocks[0]);
        __m512i tR_hi  = _mm512_load_si512((__m512i*)&tR_blocks[4]);

        __m512i left_lo  = _mm512_xor_si512(scw_lo, tL_lo);
        __m512i left_hi  = _mm512_xor_si512(scw_hi, tL_hi);
        __m512i right_lo = _mm512_xor_si512(scw_lo, tR_lo);
        __m512i right_hi = _mm512_xor_si512(scw_hi, tR_hi);

        left_lo  = _mm512_mask_blend_epi64(t_mask_lo, ZERO_ZMM, left_lo);
        left_hi  = _mm512_mask_blend_epi64(t_mask_hi, ZERO_ZMM, left_hi);
        right_lo = _mm512_mask_blend_epi64(t_mask_lo, ZERO_ZMM, right_lo);
        right_hi = _mm512_mask_blend_epi64(t_mask_hi, ZERO_ZMM, right_hi);

        left_lo  = _mm512_xor_si512(left_lo,  ct_left0_lo);
        left_hi  = _mm512_xor_si512(left_hi,  ct_left0_hi);
        right_lo = _mm512_xor_si512(right_lo, ct_right0_lo);
        right_hi = _mm512_xor_si512(right_hi, ct_right0_hi);

        __m512i res_lo = _mm512_mask_blend_epi64(keep_mask_lo, left_lo, right_lo);
        __m512i res_hi = _mm512_mask_blend_epi64(keep_mask_hi, left_hi, right_hi);

        _mm512_store_si512((__m512i*)&s[0], res_lo);
        _mm512_store_si512((__m512i*)&s[4], res_hi);

        // --- Vectorized v-share accumulation ---
        __m512i perm_idx = _mm512_setr_epi64(0, 2, 4, 6, 0, 2, 4, 6);
        __m512i left_lo_perm  = _mm512_permutexvar_epi64(perm_idx, ct_left1_lo);
        __m512i left_hi_perm  = _mm512_permutexvar_epi64(perm_idx, ct_left1_hi);
        __m512i ct_left1_vec  = _mm512_mask_blend_epi64(0xF0, left_lo_perm, left_hi_perm);

        __m512i right_lo_perm = _mm512_permutexvar_epi64(perm_idx, ct_right1_lo);
        __m512i right_hi_perm = _mm512_permutexvar_epi64(perm_idx, ct_right1_hi);
        __m512i ct_right1_vec = _mm512_mask_blend_epi64(0xF0, right_lo_perm, right_hi_perm);

        __mmask8 keep_mask = 0, t_mask = 0;
        for (int j = 0; j < 8; ++j) {
            if (keep[j]) keep_mask |= (1 << j);
            if (s_bits[j] & 1) t_mask |= (1 << j);
        }

        __m512i ct1_vec = _mm512_mask_blend_epi64(keep_mask, ct_left1_vec, ct_right1_vec);

        alignas(64) int64_t v_arr[8];
        for (int j = 0; j < 8; ++j) v_arr[j] = keys[j]->v[i];
        __m512i v_vec = _mm512_load_si512((__m512i*)v_arr);

        __m512i term = _mm512_mask_add_epi64(ct1_vec, t_mask, ct1_vec, v_vec);
        if (party == SERVER1) {
            term = _mm512_sub_epi64(_mm512_setzero_si512(), term);
        }
        v_share_vec = _mm512_add_epi64(v_share_vec, term);
    }
    alignas(64) int64_t v_share_arr[8];
    _mm512_store_si512((__m512i*)v_share_arr, v_share_vec);
    for (int j = 0; j < 8; ++j) {
        uint64_t s_conv = _mm_cvtsi128_si64x(s[j] & toBlock(~0ULL, ~3ULL));
        uint64_t final_term = s_conv;
        if (lsb(s[j])) final_term += keys[j]->g;
        if (party == SERVER1) final_term = ~final_term + 1;
        outs[j] = (v_share_arr[j] + final_term) & mask_of(keys[j]->Bout);
    }
}

// --- Stripped ZMM eval (for breakdown profiling) ---

void eval_batch8_dcf_fullev_zmm_prg_only(
    int party,
    const MiniDCFKey* keys[8],
    const uint64_t xs[8],
    uint64_t outs[8])
{
    const int Bin = keys[0]->Bin;
    alignas(64) block s[8];
    for (int i = 0; i < 8; ++i) s[i] = keys[i]->s0;
    __m512i dummy0 = _mm512_setzero_si512();
    __m512i dummy1 = _mm512_setzero_si512();

    __m512i PT0_ZMM = _mm512_broadcast_i64x2(ZeroBlock);
    __m512i PT1_ZMM = _mm512_broadcast_i64x2(OneBlock);
    __m512i PT2_ZMM = _mm512_broadcast_i64x2(toBlock(0, 2));
    __m512i PT3_ZMM = _mm512_broadcast_i64x2(toBlock(0, 3));

    for (int i = 0; i < Bin; ++i) {
        uint8_t keep[8];
        for (int j = 0; j < 8; ++j) keep[j] = (xs[j] >> (Bin - 1 - i)) & 1;

        alignas(64) block seed_blocks[8];
        for (int j = 0; j < 8; ++j) seed_blocks[j] = s[j] & toBlock(~0ULL, ~3ULL);
        __m512i seed_lo = _mm512_load_si512((__m512i*)&seed_blocks[0]);
        __m512i seed_hi = _mm512_load_si512((__m512i*)&seed_blocks[4]);

        __m512i ct_left0_lo, ct_left1_lo, ct_left0_hi, ct_left1_hi;
        prg_fixedkey_8x(seed_lo, PT0_ZMM, PT2_ZMM, &ct_left0_lo, &ct_left1_lo);
        prg_fixedkey_8x(seed_hi, PT0_ZMM, PT2_ZMM, &ct_left0_hi, &ct_left1_hi);

        __m512i ct_right0_lo, ct_right1_lo, ct_right0_hi, ct_right1_hi;
        prg_fixedkey_8x(seed_lo, PT1_ZMM, PT3_ZMM, &ct_right0_lo, &ct_right1_lo);
        prg_fixedkey_8x(seed_hi, PT1_ZMM, PT3_ZMM, &ct_right0_hi, &ct_right1_hi);

        // Store PRG output back to s to keep dependency chain
        _mm512_store_si512((__m512i*)&s[0], ct_left0_lo);
        _mm512_store_si512((__m512i*)&s[4], ct_left0_hi);

        // Preserve memory access patterns
        for (int j = 0; j < 8; ++j) {
            (void)keys[j]->cw[i];
            (void)keys[j]->v[i];
            (void)keep[j];
        }

        dummy0 = _mm512_xor_si512(dummy0, ct_right0_lo);
        dummy1 = _mm512_xor_si512(dummy1, ct_right0_hi);
    }
    _mm512_storeu_si512((__m512i*)outs, dummy0);
    _mm256_storeu_si256((__m256i*)&outs[4], _mm512_extracti64x4_epi64(dummy1, 0));
}

void eval_batch8_dcf_fullev_zmm_prg_path(
    int party,
    const MiniDCFKey* keys[8],
    const uint64_t xs[8],
    uint64_t outs[8])
{
    const int Bin = keys[0]->Bin;
    alignas(64) block s[8];
    for (int i = 0; i < 8; ++i) s[i] = keys[i]->s0;
    __m512i dummy = _mm512_setzero_si512();

    __m512i PT0_ZMM = _mm512_broadcast_i64x2(ZeroBlock);
    __m512i PT1_ZMM = _mm512_broadcast_i64x2(OneBlock);
    __m512i PT2_ZMM = _mm512_broadcast_i64x2(toBlock(0, 2));
    __m512i PT3_ZMM = _mm512_broadcast_i64x2(toBlock(0, 3));
    __m512i ZERO_ZMM = _mm512_setzero_si512();
    __m512i NOT3_ZMM = _mm512_broadcast_i64x2(toBlock(~0ULL, ~3ULL));

    for (int i = 0; i < Bin; ++i) {
        uint8_t keep[8];
        for (int j = 0; j < 8; ++j) keep[j] = (xs[j] >> (Bin - 1 - i)) & 1;

        alignas(64) block seed_blocks[8];
        for (int j = 0; j < 8; ++j) seed_blocks[j] = s[j] & toBlock(~0ULL, ~3ULL);
        __m512i seed_lo = _mm512_load_si512((__m512i*)&seed_blocks[0]);
        __m512i seed_hi = _mm512_load_si512((__m512i*)&seed_blocks[4]);

        __m512i ct_left0_lo, ct_left1_lo, ct_left0_hi, ct_left1_hi;
        prg_fixedkey_8x(seed_lo, PT0_ZMM, PT2_ZMM, &ct_left0_lo, &ct_left1_lo);
        prg_fixedkey_8x(seed_hi, PT0_ZMM, PT2_ZMM, &ct_left0_hi, &ct_left1_hi);

        __m512i ct_right0_lo, ct_right1_lo, ct_right0_hi, ct_right1_hi;
        prg_fixedkey_8x(seed_lo, PT1_ZMM, PT3_ZMM, &ct_right0_lo, &ct_right1_lo);
        prg_fixedkey_8x(seed_hi, PT1_ZMM, PT3_ZMM, &ct_right0_hi, &ct_right1_hi);

        uint64_t s_bits[8];
        for (int j = 0; j < 8; ++j) s_bits[j] = _mm_cvtsi128_si64x(s[j]);
        __mmask8 t_mask_lo = 0, t_mask_hi = 0;
        __mmask8 keep_mask_lo = 0, keep_mask_hi = 0;
        for (int j = 0; j < 4; ++j) {
            if (s_bits[j]     & 1) t_mask_lo   |= (__mmask8)(0x3 << (2*j));
            if (s_bits[j + 4] & 1) t_mask_hi   |= (__mmask8)(0x3 << (2*j));
            if (keep[j])           keep_mask_lo |= (__mmask8)(0x3 << (2*j));
            if (keep[j + 4])       keep_mask_hi |= (__mmask8)(0x3 << (2*j));
        }

        alignas(64) block scw_blocks[8], tL_blocks[8], tR_blocks[8];
        for (int j = 0; j < 8; ++j) {
            scw_blocks[j] = keys[j]->cw[i] & toBlock(~0ULL, ~3ULL);
            tL_blocks[j]  = (keys[j]->cw[i] >> 1) & OneBlock;
            tR_blocks[j]  = keys[j]->cw[i] & OneBlock;
        }
        __m512i scw_lo = _mm512_load_si512((__m512i*)&scw_blocks[0]);
        __m512i scw_hi = _mm512_load_si512((__m512i*)&scw_blocks[4]);
        __m512i tL_lo  = _mm512_load_si512((__m512i*)&tL_blocks[0]);
        __m512i tL_hi  = _mm512_load_si512((__m512i*)&tL_blocks[4]);
        __m512i tR_lo  = _mm512_load_si512((__m512i*)&tR_blocks[0]);
        __m512i tR_hi  = _mm512_load_si512((__m512i*)&tR_blocks[4]);

        __m512i left_lo  = _mm512_xor_si512(scw_lo, tL_lo);
        __m512i left_hi  = _mm512_xor_si512(scw_hi, tL_hi);
        __m512i right_lo = _mm512_xor_si512(scw_lo, tR_lo);
        __m512i right_hi = _mm512_xor_si512(scw_hi, tR_hi);

        left_lo  = _mm512_mask_blend_epi64(t_mask_lo, ZERO_ZMM, left_lo);
        left_hi  = _mm512_mask_blend_epi64(t_mask_hi, ZERO_ZMM, left_hi);
        right_lo = _mm512_mask_blend_epi64(t_mask_lo, ZERO_ZMM, right_lo);
        right_hi = _mm512_mask_blend_epi64(t_mask_hi, ZERO_ZMM, right_hi);

        left_lo  = _mm512_xor_si512(left_lo,  ct_left0_lo);
        left_hi  = _mm512_xor_si512(left_hi,  ct_left0_hi);
        right_lo = _mm512_xor_si512(right_lo, ct_right0_lo);
        right_hi = _mm512_xor_si512(right_hi, ct_right0_hi);

        __m512i res_lo = _mm512_mask_blend_epi64(keep_mask_lo, left_lo, right_lo);
        __m512i res_hi = _mm512_mask_blend_epi64(keep_mask_hi, left_hi, right_hi);

        _mm512_store_si512((__m512i*)&s[0], res_lo);
        _mm512_store_si512((__m512i*)&s[4], res_hi);

        // Skip v-share accumulation, but touch ct_left1/right1 to prevent optimization
        dummy = _mm512_xor_si512(dummy, ct_left1_lo);
        dummy = _mm512_xor_si512(dummy, ct_left1_hi);
        dummy = _mm512_xor_si512(dummy, ct_right1_lo);
        dummy = _mm512_xor_si512(dummy, ct_right1_hi);
    }
    _mm512_store_si512((__m512i*)&outs[0], dummy);
    for (int j = 0; j < 8; ++j) outs[j] ^= _mm_cvtsi128_si64x(s[j]);
}

// Batch DualDCF wrappers
void eval_batch8_dual_dcf(int party, const MiniDualDCFKey* keys[8], const uint64_t xs[8], uint64_t outs[8]) {
    const MiniDCFKey* dcf_keys[8];
    for (int j = 0; j < 8; ++j) dcf_keys[j] = &keys[j]->dcf;
    eval_batch8_dcf(party, dcf_keys, xs, outs);
    for (int j = 0; j < 8; ++j) outs[j] = (outs[j] + (uint64_t)keys[j]->sb) & mask_of(keys[j]->Bout);
}

void eval_batch8_dual_dcf_fullev(int party, const MiniDualDCFKey* keys[8], const uint64_t xs[8], uint64_t outs[8]) {
    const MiniDCFKey* dcf_keys[8];
    for (int j = 0; j < 8; ++j) dcf_keys[j] = &keys[j]->dcf;
    eval_batch8_dcf_fullev(party, dcf_keys, xs, outs);
    for (int j = 0; j < 8; ++j) outs[j] = (outs[j] + (uint64_t)keys[j]->sb) & mask_of(keys[j]->Bout);
}

void eval_batch8_dual_dcf_fullev_zmm(int party, const MiniDualDCFKey* keys[8], const uint64_t xs[8], uint64_t outs[8]) {
    const MiniDCFKey* dcf_keys[8];
    for (int j = 0; j < 8; ++j) dcf_keys[j] = &keys[j]->dcf;
    eval_batch8_dcf_fullev_zmm(party, dcf_keys, xs, outs);
    for (int j = 0; j < 8; ++j) outs[j] = (outs[j] + (uint64_t)keys[j]->sb) & mask_of(keys[j]->Bout);
}

// Batch SCMP wrappers
void eval_batch8_scmp(int party, const MiniScmpKey* keys[8], const uint64_t xs[8], const uint64_t ys[8], uint64_t outs[8]) {
    alignas(64) uint64_t z_idxs[8];
    for (int j = 0; j < 8; ++j) {
        uint64_t mask_bin = mask_of(keys[j]->Bin);
        uint64_t z = (xs[j] - ys[j]) & mask_bin;
        uint8_t z_msb = (z >> (keys[j]->Bin - 1)) & 1;
        uint64_t z_n_1 = (z - ((uint64_t)z_msb << (keys[j]->Bin - 1))) & mask_bin;
        z_idxs[j] = (((1ULL << (keys[j]->Bin - 1)) - z_n_1 - 1) & mask_of(keys[j]->Bin - 1));
    }
    const MiniDualDCFKey* dual_keys[8];
    for (int j = 0; j < 8; ++j) dual_keys[j] = &keys[j]->dualDcf;
    eval_batch8_dual_dcf(party, dual_keys, z_idxs, outs);
    for (int j = 0; j < 8; ++j) {
        uint64_t mask_bin = mask_of(keys[j]->Bin);
        uint64_t z = (xs[j] - ys[j]) & mask_bin;
        uint8_t z_msb = (z >> (keys[j]->Bin - 1)) & 1;
        uint64_t result = (uint64_t)party - ((uint64_t)party * z_msb + outs[j] - 2ULL * z_msb * outs[j]);
        outs[j] = (result + (uint64_t)keys[j]->rb) & mask_of(keys[j]->Bout);
    }
}

void eval_batch8_scmp_fullev(int party, const MiniScmpKey* keys[8], const uint64_t xs[8], const uint64_t ys[8], uint64_t outs[8]) {
    alignas(64) uint64_t z_idxs[8];
    for (int j = 0; j < 8; ++j) {
        uint64_t mask_bin = mask_of(keys[j]->Bin);
        uint64_t z = (xs[j] - ys[j]) & mask_bin;
        uint8_t z_msb = (z >> (keys[j]->Bin - 1)) & 1;
        uint64_t z_n_1 = (z - ((uint64_t)z_msb << (keys[j]->Bin - 1))) & mask_bin;
        z_idxs[j] = (((1ULL << (keys[j]->Bin - 1)) - z_n_1 - 1) & mask_of(keys[j]->Bin - 1));
    }
    const MiniDualDCFKey* dual_keys[8];
    for (int j = 0; j < 8; ++j) dual_keys[j] = &keys[j]->dualDcf;
    eval_batch8_dual_dcf_fullev(party, dual_keys, z_idxs, outs);
    for (int j = 0; j < 8; ++j) {
        uint64_t mask_bin = mask_of(keys[j]->Bin);
        uint64_t z = (xs[j] - ys[j]) & mask_bin;
        uint8_t z_msb = (z >> (keys[j]->Bin - 1)) & 1;
        uint64_t result = (uint64_t)party - ((uint64_t)party * z_msb + outs[j] - 2ULL * z_msb * outs[j]);
        outs[j] = (result + (uint64_t)keys[j]->rb) & mask_of(keys[j]->Bout);
    }
}

void eval_batch8_scmp_fullev_zmm(int party, const MiniScmpKey* keys[8], const uint64_t xs[8], const uint64_t ys[8], uint64_t outs[8]) {
    alignas(64) uint64_t z_idxs[8];
    for (int j = 0; j < 8; ++j) {
        uint64_t mask_bin = mask_of(keys[j]->Bin);
        uint64_t z = (xs[j] - ys[j]) & mask_bin;
        uint8_t z_msb = (z >> (keys[j]->Bin - 1)) & 1;
        uint64_t z_n_1 = (z - ((uint64_t)z_msb << (keys[j]->Bin - 1))) & mask_bin;
        z_idxs[j] = (((1ULL << (keys[j]->Bin - 1)) - z_n_1 - 1) & mask_of(keys[j]->Bin - 1));
    }
    const MiniDualDCFKey* dual_keys[8];
    for (int j = 0; j < 8; ++j) dual_keys[j] = &keys[j]->dualDcf;
    eval_batch8_dual_dcf_fullev_zmm(party, dual_keys, z_idxs, outs);
    for (int j = 0; j < 8; ++j) {
        uint64_t mask_bin = mask_of(keys[j]->Bin);
        uint64_t z = (xs[j] - ys[j]) & mask_bin;
        uint8_t z_msb = (z >> (keys[j]->Bin - 1)) & 1;
        uint64_t result = (uint64_t)party - ((uint64_t)party * z_msb + outs[j] - 2ULL * z_msb * outs[j]);
        outs[j] = (result + (uint64_t)keys[j]->rb) & mask_of(keys[j]->Bout);
    }
}

// --- Interleaved ZMM eval ---
void eval_batch8_dcf_fullev_zmm_interleaved(
    int party,
    const InterleavedDCFKey& ik,
    const uint64_t xs[8],
    uint64_t outs[8])
{
    const int Bin = ik.Bin;
    alignas(64) block s[8];
    for (int i = 0; i < 8; ++i) s[i] = ik.s0[i];
    __m512i v_share_vec = _mm512_setzero_si512();

    __m512i PT0_ZMM = _mm512_broadcast_i64x2(ZeroBlock);
    __m512i PT1_ZMM = _mm512_broadcast_i64x2(OneBlock);
    __m512i PT2_ZMM = _mm512_broadcast_i64x2(toBlock(0, 2));
    __m512i PT3_ZMM = _mm512_broadcast_i64x2(toBlock(0, 3));
    __m512i ZERO_ZMM = _mm512_setzero_si512();
    __m512i NOT3_ZMM = _mm512_broadcast_i64x2(toBlock(~0ULL, ~3ULL));
    __m512i ONE_ZMM  = _mm512_broadcast_i64x2(OneBlock);

    for (int i = 0; i < Bin; ++i) {
        uint8_t keep[8];
        for (int j = 0; j < 8; ++j) keep[j] = (xs[j] >> (Bin - 1 - i)) & 1;

        alignas(64) block seed_blocks[8];
        for (int j = 0; j < 8; ++j) seed_blocks[j] = s[j] & toBlock(~0ULL, ~3ULL);
        __m512i seed_lo = _mm512_load_si512((__m512i*)&seed_blocks[0]);
        __m512i seed_hi = _mm512_load_si512((__m512i*)&seed_blocks[4]);

        __m512i ct_left0_lo, ct_left1_lo, ct_left0_hi, ct_left1_hi;
        prg_fixedkey_8x(seed_lo, PT0_ZMM, PT2_ZMM, &ct_left0_lo, &ct_left1_lo);
        prg_fixedkey_8x(seed_hi, PT0_ZMM, PT2_ZMM, &ct_left0_hi, &ct_left1_hi);

        __m512i ct_right0_lo, ct_right1_lo, ct_right0_hi, ct_right1_hi;
        prg_fixedkey_8x(seed_lo, PT1_ZMM, PT3_ZMM, &ct_right0_lo, &ct_right1_lo);
        prg_fixedkey_8x(seed_hi, PT1_ZMM, PT3_ZMM, &ct_right0_hi, &ct_right1_hi);

        uint64_t s_bits[8];
        for (int j = 0; j < 8; ++j) s_bits[j] = _mm_cvtsi128_si64x(s[j]);
        __mmask8 t_mask_lo = 0, t_mask_hi = 0;
        __mmask8 keep_mask_lo = 0, keep_mask_hi = 0;
        for (int j = 0; j < 4; ++j) {
            if (s_bits[j]     & 1) t_mask_lo   |= (__mmask8)(0x3 << (2*j));
            if (s_bits[j + 4] & 1) t_mask_hi   |= (__mmask8)(0x3 << (2*j));
            if (keep[j])           keep_mask_lo |= (__mmask8)(0x3 << (2*j));
            if (keep[j + 4])       keep_mask_hi |= (__mmask8)(0x3 << (2*j));
        }

        // Load interleaved cw for 8 keys at level i
        __m512i cw_lo = _mm512_loadu_si512((__m512i*)&ik.cw[i * 8 + 0]);
        __m512i cw_hi = _mm512_loadu_si512((__m512i*)&ik.cw[i * 8 + 4]);

        __m512i scw_lo = _mm512_and_si512(cw_lo, NOT3_ZMM);
        __m512i scw_hi = _mm512_and_si512(cw_hi, NOT3_ZMM);
        __m512i tL_lo  = _mm512_and_si512(_mm512_srli_epi64(cw_lo, 1), ONE_ZMM);
        __m512i tL_hi  = _mm512_and_si512(_mm512_srli_epi64(cw_hi, 1), ONE_ZMM);
        __m512i tR_lo  = _mm512_and_si512(cw_lo, ONE_ZMM);
        __m512i tR_hi  = _mm512_and_si512(cw_hi, ONE_ZMM);

        __m512i left_lo  = _mm512_xor_si512(scw_lo, tL_lo);
        __m512i left_hi  = _mm512_xor_si512(scw_hi, tL_hi);
        __m512i right_lo = _mm512_xor_si512(scw_lo, tR_lo);
        __m512i right_hi = _mm512_xor_si512(scw_hi, tR_hi);

        left_lo  = _mm512_mask_blend_epi64(t_mask_lo, ZERO_ZMM, left_lo);
        left_hi  = _mm512_mask_blend_epi64(t_mask_hi, ZERO_ZMM, left_hi);
        right_lo = _mm512_mask_blend_epi64(t_mask_lo, ZERO_ZMM, right_lo);
        right_hi = _mm512_mask_blend_epi64(t_mask_hi, ZERO_ZMM, right_hi);

        left_lo  = _mm512_xor_si512(left_lo,  ct_left0_lo);
        left_hi  = _mm512_xor_si512(left_hi,  ct_left0_hi);
        right_lo = _mm512_xor_si512(right_lo, ct_right0_lo);
        right_hi = _mm512_xor_si512(right_hi, ct_right0_hi);

        __m512i res_lo = _mm512_mask_blend_epi64(keep_mask_lo, left_lo, right_lo);
        __m512i res_hi = _mm512_mask_blend_epi64(keep_mask_hi, left_hi, right_hi);

        _mm512_store_si512((__m512i*)&s[0], res_lo);
        _mm512_store_si512((__m512i*)&s[4], res_hi);

        // --- Vectorized v-share accumulation (same as Opt1) ---
        __m512i perm_idx = _mm512_setr_epi64(0, 2, 4, 6, 0, 2, 4, 6);
        __m512i left_lo_perm  = _mm512_permutexvar_epi64(perm_idx, ct_left1_lo);
        __m512i left_hi_perm  = _mm512_permutexvar_epi64(perm_idx, ct_left1_hi);
        __m512i ct_left1_vec  = _mm512_mask_blend_epi64(0xF0, left_lo_perm, left_hi_perm);

        __m512i right_lo_perm = _mm512_permutexvar_epi64(perm_idx, ct_right1_lo);
        __m512i right_hi_perm = _mm512_permutexvar_epi64(perm_idx, ct_right1_hi);
        __m512i ct_right1_vec = _mm512_mask_blend_epi64(0xF0, right_lo_perm, right_hi_perm);

        __mmask8 keep_mask = 0, t_mask = 0;
        for (int j = 0; j < 8; ++j) {
            if (keep[j]) keep_mask |= (1 << j);
            if (s_bits[j] & 1) t_mask |= (1 << j);
        }

        __m512i ct1_vec = _mm512_mask_blend_epi64(keep_mask, ct_left1_vec, ct_right1_vec);

        __m512i v_vec = _mm512_loadu_si512((__m512i*)&ik.v[i * 8]);

        __m512i term = _mm512_mask_add_epi64(ct1_vec, t_mask, ct1_vec, v_vec);
        if (party == SERVER1) {
            term = _mm512_sub_epi64(_mm512_setzero_si512(), term);
        }
        v_share_vec = _mm512_add_epi64(v_share_vec, term);
    }

    alignas(64) int64_t v_share_arr[8];
    _mm512_store_si512((__m512i*)v_share_arr, v_share_vec);
    for (int j = 0; j < 8; ++j) {
        uint64_t s_conv = _mm_cvtsi128_si64x(s[j] & toBlock(~0ULL, ~3ULL));
        uint64_t final_term = s_conv;
        if (lsb(s[j])) final_term += ik.g[j];
        if (party == SERVER1) final_term = ~final_term + 1;
        outs[j] = (v_share_arr[j] + final_term) & mask_of(ik.Bout);
    }
}

void eval_batch8_dcf_fullev_zmm_interleaved_prg_only(
    int party,
    const InterleavedDCFKey& ik,
    const uint64_t xs[8],
    uint64_t outs[8])
{
    const int Bin = ik.Bin;
    alignas(64) block s[8];
    for (int i = 0; i < 8; ++i) s[i] = ik.s0[i];
    __m512i dummy0 = _mm512_setzero_si512();
    __m512i dummy1 = _mm512_setzero_si512();

    __m512i PT0_ZMM = _mm512_broadcast_i64x2(ZeroBlock);
    __m512i PT1_ZMM = _mm512_broadcast_i64x2(OneBlock);
    __m512i PT2_ZMM = _mm512_broadcast_i64x2(toBlock(0, 2));
    __m512i PT3_ZMM = _mm512_broadcast_i64x2(toBlock(0, 3));

    for (int i = 0; i < Bin; ++i) {
        uint8_t keep[8];
        for (int j = 0; j < 8; ++j) keep[j] = (xs[j] >> (Bin - 1 - i)) & 1;

        alignas(64) block seed_blocks[8];
        for (int j = 0; j < 8; ++j) seed_blocks[j] = s[j] & toBlock(~0ULL, ~3ULL);
        __m512i seed_lo = _mm512_load_si512((__m512i*)&seed_blocks[0]);
        __m512i seed_hi = _mm512_load_si512((__m512i*)&seed_blocks[4]);

        __m512i ct_left0_lo, ct_left1_lo, ct_left0_hi, ct_left1_hi;
        prg_fixedkey_8x(seed_lo, PT0_ZMM, PT2_ZMM, &ct_left0_lo, &ct_left1_lo);
        prg_fixedkey_8x(seed_hi, PT0_ZMM, PT2_ZMM, &ct_left0_hi, &ct_left1_hi);

        __m512i ct_right0_lo, ct_right1_lo, ct_right0_hi, ct_right1_hi;
        prg_fixedkey_8x(seed_lo, PT1_ZMM, PT3_ZMM, &ct_right0_lo, &ct_right1_lo);
        prg_fixedkey_8x(seed_hi, PT1_ZMM, PT3_ZMM, &ct_right0_hi, &ct_right1_hi);

        // Store PRG output back to s to keep dependency chain
        _mm512_store_si512((__m512i*)&s[0], ct_left0_lo);
        _mm512_store_si512((__m512i*)&s[4], ct_left0_hi);

        // Preserve memory access patterns
        __m512i cw_lo = _mm512_loadu_si512((__m512i*)&ik.cw[i * 8 + 0]);
        __m512i cw_hi = _mm512_loadu_si512((__m512i*)&ik.cw[i * 8 + 4]);
        __m512i v_vec = _mm512_loadu_si512((__m512i*)&ik.v[i * 8]);
        (void)cw_lo; (void)cw_hi; (void)v_vec;
        for (int j = 0; j < 8; ++j) (void)keep[j];

        dummy0 = _mm512_xor_si512(dummy0, ct_right0_lo);
        dummy1 = _mm512_xor_si512(dummy1, ct_right0_hi);
    }
    _mm512_storeu_si512((__m512i*)outs, dummy0);
    _mm256_storeu_si256((__m256i*)&outs[4], _mm512_extracti64x4_epi64(dummy1, 0));
}

void eval_batch8_dcf_fullev_zmm_interleaved_prg_path(
    int party,
    const InterleavedDCFKey& ik,
    const uint64_t xs[8],
    uint64_t outs[8])
{
    const int Bin = ik.Bin;
    alignas(64) block s[8];
    for (int i = 0; i < 8; ++i) s[i] = ik.s0[i];
    __m512i dummy = _mm512_setzero_si512();

    __m512i PT0_ZMM = _mm512_broadcast_i64x2(ZeroBlock);
    __m512i PT1_ZMM = _mm512_broadcast_i64x2(OneBlock);
    __m512i PT2_ZMM = _mm512_broadcast_i64x2(toBlock(0, 2));
    __m512i PT3_ZMM = _mm512_broadcast_i64x2(toBlock(0, 3));
    __m512i ZERO_ZMM = _mm512_setzero_si512();
    __m512i NOT3_ZMM = _mm512_broadcast_i64x2(toBlock(~0ULL, ~3ULL));
    __m512i ONE_ZMM  = _mm512_broadcast_i64x2(OneBlock);

    for (int i = 0; i < Bin; ++i) {
        uint8_t keep[8];
        for (int j = 0; j < 8; ++j) keep[j] = (xs[j] >> (Bin - 1 - i)) & 1;

        alignas(64) block seed_blocks[8];
        for (int j = 0; j < 8; ++j) seed_blocks[j] = s[j] & toBlock(~0ULL, ~3ULL);
        __m512i seed_lo = _mm512_load_si512((__m512i*)&seed_blocks[0]);
        __m512i seed_hi = _mm512_load_si512((__m512i*)&seed_blocks[4]);

        __m512i ct_left0_lo, ct_left1_lo, ct_left0_hi, ct_left1_hi;
        prg_fixedkey_8x(seed_lo, PT0_ZMM, PT2_ZMM, &ct_left0_lo, &ct_left1_lo);
        prg_fixedkey_8x(seed_hi, PT0_ZMM, PT2_ZMM, &ct_left0_hi, &ct_left1_hi);

        __m512i ct_right0_lo, ct_right1_lo, ct_right0_hi, ct_right1_hi;
        prg_fixedkey_8x(seed_lo, PT1_ZMM, PT3_ZMM, &ct_right0_lo, &ct_right1_lo);
        prg_fixedkey_8x(seed_hi, PT1_ZMM, PT3_ZMM, &ct_right0_hi, &ct_right1_hi);

        uint64_t s_bits[8];
        for (int j = 0; j < 8; ++j) s_bits[j] = _mm_cvtsi128_si64x(s[j]);
        __mmask8 t_mask_lo = 0, t_mask_hi = 0;
        __mmask8 keep_mask_lo = 0, keep_mask_hi = 0;
        for (int j = 0; j < 4; ++j) {
            if (s_bits[j]     & 1) t_mask_lo   |= (__mmask8)(0x3 << (2*j));
            if (s_bits[j + 4] & 1) t_mask_hi   |= (__mmask8)(0x3 << (2*j));
            if (keep[j])           keep_mask_lo |= (__mmask8)(0x3 << (2*j));
            if (keep[j + 4])       keep_mask_hi |= (__mmask8)(0x3 << (2*j));
        }

        __m512i cw_lo = _mm512_loadu_si512((__m512i*)&ik.cw[i * 8 + 0]);
        __m512i cw_hi = _mm512_loadu_si512((__m512i*)&ik.cw[i * 8 + 4]);

        __m512i scw_lo = _mm512_and_si512(cw_lo, NOT3_ZMM);
        __m512i scw_hi = _mm512_and_si512(cw_hi, NOT3_ZMM);
        __m512i tL_lo  = _mm512_and_si512(_mm512_srli_epi64(cw_lo, 1), ONE_ZMM);
        __m512i tL_hi  = _mm512_and_si512(_mm512_srli_epi64(cw_hi, 1), ONE_ZMM);
        __m512i tR_lo  = _mm512_and_si512(cw_lo, ONE_ZMM);
        __m512i tR_hi  = _mm512_and_si512(cw_hi, ONE_ZMM);

        __m512i left_lo  = _mm512_xor_si512(scw_lo, tL_lo);
        __m512i left_hi  = _mm512_xor_si512(scw_hi, tL_hi);
        __m512i right_lo = _mm512_xor_si512(scw_lo, tR_lo);
        __m512i right_hi = _mm512_xor_si512(scw_hi, tR_hi);

        left_lo  = _mm512_mask_blend_epi64(t_mask_lo, ZERO_ZMM, left_lo);
        left_hi  = _mm512_mask_blend_epi64(t_mask_hi, ZERO_ZMM, left_hi);
        right_lo = _mm512_mask_blend_epi64(t_mask_lo, ZERO_ZMM, right_lo);
        right_hi = _mm512_mask_blend_epi64(t_mask_hi, ZERO_ZMM, right_hi);

        left_lo  = _mm512_xor_si512(left_lo,  ct_left0_lo);
        left_hi  = _mm512_xor_si512(left_hi,  ct_left0_hi);
        right_lo = _mm512_xor_si512(right_lo, ct_right0_lo);
        right_hi = _mm512_xor_si512(right_hi, ct_right0_hi);

        __m512i res_lo = _mm512_mask_blend_epi64(keep_mask_lo, left_lo, right_lo);
        __m512i res_hi = _mm512_mask_blend_epi64(keep_mask_hi, left_hi, right_hi);

        _mm512_store_si512((__m512i*)&s[0], res_lo);
        _mm512_store_si512((__m512i*)&s[4], res_hi);

        // Skip v-share accumulation, but touch ct_left1/right1 to prevent optimization
        dummy = _mm512_xor_si512(dummy, ct_left1_lo);
        dummy = _mm512_xor_si512(dummy, ct_left1_hi);
        dummy = _mm512_xor_si512(dummy, ct_right1_lo);
        dummy = _mm512_xor_si512(dummy, ct_right1_hi);
    }
    _mm512_store_si512((__m512i*)&outs[0], dummy);
    for (int j = 0; j < 8; ++j) outs[j] ^= _mm_cvtsi128_si64x(s[j]);
}

void eval_batch16_dcf_fullev_zmm_interleaved(
    int party,
    const InterleavedDCFKey& ik,
    const uint64_t xs[16],
    uint64_t outs[16])
{
    const int Bin = ik.Bin;
    alignas(64) block s[16];
    for (int i = 0; i < 16; ++i) s[i] = ik.s0[i];
    __m512i v_share_lo = _mm512_setzero_si512();
    __m512i v_share_hi = _mm512_setzero_si512();

    __m512i PT0_ZMM = _mm512_broadcast_i64x2(ZeroBlock);
    __m512i PT1_ZMM = _mm512_broadcast_i64x2(OneBlock);
    __m512i PT2_ZMM = _mm512_broadcast_i64x2(toBlock(0, 2));
    __m512i PT3_ZMM = _mm512_broadcast_i64x2(toBlock(0, 3));
    __m512i ZERO_ZMM = _mm512_setzero_si512();
    __m512i NOT3_ZMM = _mm512_broadcast_i64x2(toBlock(~0ULL, ~3ULL));
    __m512i ONE_ZMM  = _mm512_broadcast_i64x2(OneBlock);
    __m512i perm_idx = _mm512_setr_epi64(0, 2, 4, 6, 0, 2, 4, 6);

    for (int i = 0; i < Bin; ++i) {
        uint8_t keep[16];
        for (int j = 0; j < 16; ++j) keep[j] = (xs[j] >> (Bin - 1 - i)) & 1;

        __m512i seed_0 = _mm512_load_si512((__m512i*)&s[0]);
        __m512i seed_1 = _mm512_load_si512((__m512i*)&s[4]);
        __m512i seed_2 = _mm512_load_si512((__m512i*)&s[8]);
        __m512i seed_3 = _mm512_load_si512((__m512i*)&s[12]);
        seed_0 = _mm512_and_si512(seed_0, NOT3_ZMM);
        seed_1 = _mm512_and_si512(seed_1, NOT3_ZMM);
        seed_2 = _mm512_and_si512(seed_2, NOT3_ZMM);
        seed_3 = _mm512_and_si512(seed_3, NOT3_ZMM);

        __m512i ct_left0_0, ct_left1_0;
        __m512i ct_left0_1, ct_left1_1;
        __m512i ct_left0_2, ct_left1_2;
        __m512i ct_left0_3, ct_left1_3;
        prg_fixedkey_8x(seed_0, PT0_ZMM, PT2_ZMM, &ct_left0_0, &ct_left1_0);
        prg_fixedkey_8x(seed_1, PT0_ZMM, PT2_ZMM, &ct_left0_1, &ct_left1_1);
        prg_fixedkey_8x(seed_2, PT0_ZMM, PT2_ZMM, &ct_left0_2, &ct_left1_2);
        prg_fixedkey_8x(seed_3, PT0_ZMM, PT2_ZMM, &ct_left0_3, &ct_left1_3);

        __m512i ct_right0_0, ct_right1_0;
        __m512i ct_right0_1, ct_right1_1;
        __m512i ct_right0_2, ct_right1_2;
        __m512i ct_right0_3, ct_right1_3;
        prg_fixedkey_8x(seed_0, PT1_ZMM, PT3_ZMM, &ct_right0_0, &ct_right1_0);
        prg_fixedkey_8x(seed_1, PT1_ZMM, PT3_ZMM, &ct_right0_1, &ct_right1_1);
        prg_fixedkey_8x(seed_2, PT1_ZMM, PT3_ZMM, &ct_right0_2, &ct_right1_2);
        prg_fixedkey_8x(seed_3, PT1_ZMM, PT3_ZMM, &ct_right0_3, &ct_right1_3);

        uint64_t s_bits[16];
        for (int j = 0; j < 16; ++j) s_bits[j] = _mm_cvtsi128_si64x(s[j]);
        __mmask8 t_mask_0 = 0, t_mask_1 = 0, t_mask_2 = 0, t_mask_3 = 0;
        __mmask8 keep_mask_0 = 0, keep_mask_1 = 0, keep_mask_2 = 0, keep_mask_3 = 0;
        for (int j = 0; j < 4; ++j) {
            if (s_bits[j]     & 1) t_mask_0   |= (__mmask8)(0x3 << (2*j));
            if (s_bits[j + 4] & 1) t_mask_1   |= (__mmask8)(0x3 << (2*j));
            if (s_bits[j + 8] & 1) t_mask_2   |= (__mmask8)(0x3 << (2*j));
            if (s_bits[j + 12]& 1) t_mask_3   |= (__mmask8)(0x3 << (2*j));
            if (keep[j])           keep_mask_0 |= (__mmask8)(0x3 << (2*j));
            if (keep[j + 4])       keep_mask_1 |= (__mmask8)(0x3 << (2*j));
            if (keep[j + 8])       keep_mask_2 |= (__mmask8)(0x3 << (2*j));
            if (keep[j + 12])      keep_mask_3 |= (__mmask8)(0x3 << (2*j));
        }

        __m512i cw_0 = _mm512_loadu_si512((__m512i*)&ik.cw[i * 16 + 0]);
        __m512i cw_1 = _mm512_loadu_si512((__m512i*)&ik.cw[i * 16 + 4]);
        __m512i cw_2 = _mm512_loadu_si512((__m512i*)&ik.cw[i * 16 + 8]);
        __m512i cw_3 = _mm512_loadu_si512((__m512i*)&ik.cw[i * 16 + 12]);

        {
            __m512i scw = _mm512_and_si512(cw_0, NOT3_ZMM);
            __m512i tL  = _mm512_and_si512(_mm512_srli_epi64(cw_0, 1), ONE_ZMM);
            __m512i tR  = _mm512_and_si512(cw_0, ONE_ZMM);
            __m512i left  = _mm512_xor_si512(scw, tL);
            __m512i right = _mm512_xor_si512(scw, tR);
            left  = _mm512_mask_blend_epi64(t_mask_0, ZERO_ZMM, left);
            right = _mm512_mask_blend_epi64(t_mask_0, ZERO_ZMM, right);
            left  = _mm512_xor_si512(left, ct_left0_0);
            right = _mm512_xor_si512(right, ct_right0_0);
            __m512i res = _mm512_mask_blend_epi64(keep_mask_0, left, right);
            _mm512_store_si512((__m512i*)&s[0], res);
        }
        {
            __m512i scw = _mm512_and_si512(cw_1, NOT3_ZMM);
            __m512i tL  = _mm512_and_si512(_mm512_srli_epi64(cw_1, 1), ONE_ZMM);
            __m512i tR  = _mm512_and_si512(cw_1, ONE_ZMM);
            __m512i left  = _mm512_xor_si512(scw, tL);
            __m512i right = _mm512_xor_si512(scw, tR);
            left  = _mm512_mask_blend_epi64(t_mask_1, ZERO_ZMM, left);
            right = _mm512_mask_blend_epi64(t_mask_1, ZERO_ZMM, right);
            left  = _mm512_xor_si512(left, ct_left0_1);
            right = _mm512_xor_si512(right, ct_right0_1);
            __m512i res = _mm512_mask_blend_epi64(keep_mask_1, left, right);
            _mm512_store_si512((__m512i*)&s[4], res);
        }
        {
            __m512i scw = _mm512_and_si512(cw_2, NOT3_ZMM);
            __m512i tL  = _mm512_and_si512(_mm512_srli_epi64(cw_2, 1), ONE_ZMM);
            __m512i tR  = _mm512_and_si512(cw_2, ONE_ZMM);
            __m512i left  = _mm512_xor_si512(scw, tL);
            __m512i right = _mm512_xor_si512(scw, tR);
            left  = _mm512_mask_blend_epi64(t_mask_2, ZERO_ZMM, left);
            right = _mm512_mask_blend_epi64(t_mask_2, ZERO_ZMM, right);
            left  = _mm512_xor_si512(left, ct_left0_2);
            right = _mm512_xor_si512(right, ct_right0_2);
            __m512i res = _mm512_mask_blend_epi64(keep_mask_2, left, right);
            _mm512_store_si512((__m512i*)&s[8], res);
        }
        {
            __m512i scw = _mm512_and_si512(cw_3, NOT3_ZMM);
            __m512i tL  = _mm512_and_si512(_mm512_srli_epi64(cw_3, 1), ONE_ZMM);
            __m512i tR  = _mm512_and_si512(cw_3, ONE_ZMM);
            __m512i left  = _mm512_xor_si512(scw, tL);
            __m512i right = _mm512_xor_si512(scw, tR);
            left  = _mm512_mask_blend_epi64(t_mask_3, ZERO_ZMM, left);
            right = _mm512_mask_blend_epi64(t_mask_3, ZERO_ZMM, right);
            left  = _mm512_xor_si512(left, ct_left0_3);
            right = _mm512_xor_si512(right, ct_right0_3);
            __m512i res = _mm512_mask_blend_epi64(keep_mask_3, left, right);
            _mm512_store_si512((__m512i*)&s[12], res);
        }

        __m512i left_perm_0  = _mm512_permutexvar_epi64(perm_idx, ct_left1_0);
        __m512i left_perm_1  = _mm512_permutexvar_epi64(perm_idx, ct_left1_1);
        __m512i ct_left1_lo  = _mm512_mask_blend_epi64(0xF0, left_perm_0, left_perm_1);

        __m512i right_perm_0 = _mm512_permutexvar_epi64(perm_idx, ct_right1_0);
        __m512i right_perm_1 = _mm512_permutexvar_epi64(perm_idx, ct_right1_1);
        __m512i ct_right1_lo = _mm512_mask_blend_epi64(0xF0, right_perm_0, right_perm_1);

        __m512i left_perm_2  = _mm512_permutexvar_epi64(perm_idx, ct_left1_2);
        __m512i left_perm_3  = _mm512_permutexvar_epi64(perm_idx, ct_left1_3);
        __m512i ct_left1_hi  = _mm512_mask_blend_epi64(0xF0, left_perm_2, left_perm_3);

        __m512i right_perm_2 = _mm512_permutexvar_epi64(perm_idx, ct_right1_2);
        __m512i right_perm_3 = _mm512_permutexvar_epi64(perm_idx, ct_right1_3);
        __m512i ct_right1_hi = _mm512_mask_blend_epi64(0xF0, right_perm_2, right_perm_3);

        __mmask8 keep_mask_lo = 0, keep_mask_hi = 0;
        __mmask8 t_mask_lo = 0, t_mask_hi = 0;
        for (int j = 0; j < 8; ++j) {
            if (keep[j]) keep_mask_lo |= (1 << j);
            if (s_bits[j] & 1) t_mask_lo |= (1 << j);
        }
        for (int j = 0; j < 8; ++j) {
            if (keep[j + 8]) keep_mask_hi |= (1 << j);
            if (s_bits[j + 8] & 1) t_mask_hi |= (1 << j);
        }

        __m512i ct1_lo = _mm512_mask_blend_epi64(keep_mask_lo, ct_left1_lo, ct_right1_lo);
        __m512i ct1_hi = _mm512_mask_blend_epi64(keep_mask_hi, ct_left1_hi, ct_right1_hi);

        __m512i v_lo = _mm512_loadu_si512((__m512i*)&ik.v[i * 16]);
        __m512i v_hi = _mm512_loadu_si512((__m512i*)&ik.v[i * 16 + 8]);

        __m512i term_lo = _mm512_mask_add_epi64(ct1_lo, t_mask_lo, ct1_lo, v_lo);
        __m512i term_hi = _mm512_mask_add_epi64(ct1_hi, t_mask_hi, ct1_hi, v_hi);
        if (party == SERVER1) {
            term_lo = _mm512_sub_epi64(ZERO_ZMM, term_lo);
            term_hi = _mm512_sub_epi64(ZERO_ZMM, term_hi);
        }
        v_share_lo = _mm512_add_epi64(v_share_lo, term_lo);
        v_share_hi = _mm512_add_epi64(v_share_hi, term_hi);
    }

    alignas(64) int64_t v_share_arr[16];
    _mm512_store_si512((__m512i*)&v_share_arr[0], v_share_lo);
    _mm512_store_si512((__m512i*)&v_share_arr[8], v_share_hi);
    for (int j = 0; j < 16; ++j) {
        uint64_t s_conv = _mm_cvtsi128_si64x(s[j] & toBlock(~0ULL, ~3ULL));
        uint64_t final_term = s_conv;
        if (lsb(s[j])) final_term += ik.g[j];
        if (party == SERVER1) final_term = ~final_term + 1;
        outs[j] = (v_share_arr[j] + final_term) & mask_of(ik.Bout);
    }
}

void eval_batch16_dcf_fullev_zmm_interleaved_prg_only(
    int party,
    const InterleavedDCFKey& ik,
    const uint64_t xs[16],
    uint64_t outs[16])
{
    const int Bin = ik.Bin;
    alignas(64) block s[16];
    for (int i = 0; i < 16; ++i) s[i] = ik.s0[i];
    __m512i dummy = _mm512_setzero_si512();

    __m512i PT0_ZMM = _mm512_broadcast_i64x2(ZeroBlock);
    __m512i PT1_ZMM = _mm512_broadcast_i64x2(OneBlock);
    __m512i PT2_ZMM = _mm512_broadcast_i64x2(toBlock(0, 2));
    __m512i PT3_ZMM = _mm512_broadcast_i64x2(toBlock(0, 3));
    __m512i NOT3_ZMM = _mm512_broadcast_i64x2(toBlock(~0ULL, ~3ULL));

    for (int i = 0; i < Bin; ++i) {
        __m512i seed_0 = _mm512_load_si512((__m512i*)&s[0]);
        __m512i seed_1 = _mm512_load_si512((__m512i*)&s[4]);
        __m512i seed_2 = _mm512_load_si512((__m512i*)&s[8]);
        __m512i seed_3 = _mm512_load_si512((__m512i*)&s[12]);
        seed_0 = _mm512_and_si512(seed_0, NOT3_ZMM);
        seed_1 = _mm512_and_si512(seed_1, NOT3_ZMM);
        seed_2 = _mm512_and_si512(seed_2, NOT3_ZMM);
        seed_3 = _mm512_and_si512(seed_3, NOT3_ZMM);

        __m512i ct_left0_0, ct_left1_0;
        __m512i ct_left0_1, ct_left1_1;
        __m512i ct_left0_2, ct_left1_2;
        __m512i ct_left0_3, ct_left1_3;
        prg_fixedkey_8x(seed_0, PT0_ZMM, PT2_ZMM, &ct_left0_0, &ct_left1_0);
        prg_fixedkey_8x(seed_1, PT0_ZMM, PT2_ZMM, &ct_left0_1, &ct_left1_1);
        prg_fixedkey_8x(seed_2, PT0_ZMM, PT2_ZMM, &ct_left0_2, &ct_left1_2);
        prg_fixedkey_8x(seed_3, PT0_ZMM, PT2_ZMM, &ct_left0_3, &ct_left1_3);

        __m512i ct_right0_0, ct_right1_0;
        __m512i ct_right0_1, ct_right1_1;
        __m512i ct_right0_2, ct_right1_2;
        __m512i ct_right0_3, ct_right1_3;
        prg_fixedkey_8x(seed_0, PT1_ZMM, PT3_ZMM, &ct_right0_0, &ct_right1_0);
        prg_fixedkey_8x(seed_1, PT1_ZMM, PT3_ZMM, &ct_right0_1, &ct_right1_1);
        prg_fixedkey_8x(seed_2, PT1_ZMM, PT3_ZMM, &ct_right0_2, &ct_right1_2);
        prg_fixedkey_8x(seed_3, PT1_ZMM, PT3_ZMM, &ct_right0_3, &ct_right1_3);

        // Store PRG output back to s to keep dependency chain
        _mm512_store_si512((__m512i*)&s[0], ct_left0_0);
        _mm512_store_si512((__m512i*)&s[4], ct_left0_1);
        _mm512_store_si512((__m512i*)&s[8], ct_left0_2);
        _mm512_store_si512((__m512i*)&s[12], ct_left0_3);

        dummy = _mm512_xor_si512(dummy, ct_right0_0);
        dummy = _mm512_xor_si512(dummy, ct_right0_1);
        dummy = _mm512_xor_si512(dummy, ct_right0_2);
        dummy = _mm512_xor_si512(dummy, ct_right0_3);
        dummy = _mm512_xor_si512(dummy, ct_left1_0);
        dummy = _mm512_xor_si512(dummy, ct_left1_1);
        dummy = _mm512_xor_si512(dummy, ct_left1_2);
        dummy = _mm512_xor_si512(dummy, ct_left1_3);
        dummy = _mm512_xor_si512(dummy, ct_right1_0);
        dummy = _mm512_xor_si512(dummy, ct_right1_1);
        dummy = _mm512_xor_si512(dummy, ct_right1_2);
        dummy = _mm512_xor_si512(dummy, ct_right1_3);

        // Preserve memory access patterns
        __m512i cw_0 = _mm512_loadu_si512((__m512i*)&ik.cw[i * 16 + 0]);
        __m512i cw_1 = _mm512_loadu_si512((__m512i*)&ik.cw[i * 16 + 4]);
        __m512i cw_2 = _mm512_loadu_si512((__m512i*)&ik.cw[i * 16 + 8]);
        __m512i cw_3 = _mm512_loadu_si512((__m512i*)&ik.cw[i * 16 + 12]);
        __m512i v_lo = _mm512_loadu_si512((__m512i*)&ik.v[i * 16]);
        __m512i v_hi = _mm512_loadu_si512((__m512i*)&ik.v[i * 16 + 8]);
        (void)cw_0; (void)cw_1; (void)cw_2; (void)cw_3; (void)v_lo; (void)v_hi;
    }
    _mm512_store_si512((__m512i*)&outs[0], dummy);
}

void eval_batch16_dcf_fullev_zmm_interleaved_prg_path(
    int party,
    const InterleavedDCFKey& ik,
    const uint64_t xs[16],
    uint64_t outs[16])
{
    const int Bin = ik.Bin;
    alignas(64) block s[16];
    for (int i = 0; i < 16; ++i) s[i] = ik.s0[i];
    __m512i dummy = _mm512_setzero_si512();

    __m512i PT0_ZMM = _mm512_broadcast_i64x2(ZeroBlock);
    __m512i PT1_ZMM = _mm512_broadcast_i64x2(OneBlock);
    __m512i PT2_ZMM = _mm512_broadcast_i64x2(toBlock(0, 2));
    __m512i PT3_ZMM = _mm512_broadcast_i64x2(toBlock(0, 3));
    __m512i ZERO_ZMM = _mm512_setzero_si512();
    __m512i NOT3_ZMM = _mm512_broadcast_i64x2(toBlock(~0ULL, ~3ULL));
    __m512i ONE_ZMM  = _mm512_broadcast_i64x2(OneBlock);

    for (int i = 0; i < Bin; ++i) {
        uint8_t keep[16];
        for (int j = 0; j < 16; ++j) keep[j] = (xs[j] >> (Bin - 1 - i)) & 1;

        __m512i seed_0 = _mm512_load_si512((__m512i*)&s[0]);
        __m512i seed_1 = _mm512_load_si512((__m512i*)&s[4]);
        __m512i seed_2 = _mm512_load_si512((__m512i*)&s[8]);
        __m512i seed_3 = _mm512_load_si512((__m512i*)&s[12]);
        seed_0 = _mm512_and_si512(seed_0, NOT3_ZMM);
        seed_1 = _mm512_and_si512(seed_1, NOT3_ZMM);
        seed_2 = _mm512_and_si512(seed_2, NOT3_ZMM);
        seed_3 = _mm512_and_si512(seed_3, NOT3_ZMM);

        __m512i ct_left0_0, ct_left1_0;
        __m512i ct_left0_1, ct_left1_1;
        __m512i ct_left0_2, ct_left1_2;
        __m512i ct_left0_3, ct_left1_3;
        prg_fixedkey_8x(seed_0, PT0_ZMM, PT2_ZMM, &ct_left0_0, &ct_left1_0);
        prg_fixedkey_8x(seed_1, PT0_ZMM, PT2_ZMM, &ct_left0_1, &ct_left1_1);
        prg_fixedkey_8x(seed_2, PT0_ZMM, PT2_ZMM, &ct_left0_2, &ct_left1_2);
        prg_fixedkey_8x(seed_3, PT0_ZMM, PT2_ZMM, &ct_left0_3, &ct_left1_3);

        __m512i ct_right0_0, ct_right1_0;
        __m512i ct_right0_1, ct_right1_1;
        __m512i ct_right0_2, ct_right1_2;
        __m512i ct_right0_3, ct_right1_3;
        prg_fixedkey_8x(seed_0, PT1_ZMM, PT3_ZMM, &ct_right0_0, &ct_right1_0);
        prg_fixedkey_8x(seed_1, PT1_ZMM, PT3_ZMM, &ct_right0_1, &ct_right1_1);
        prg_fixedkey_8x(seed_2, PT1_ZMM, PT3_ZMM, &ct_right0_2, &ct_right1_2);
        prg_fixedkey_8x(seed_3, PT1_ZMM, PT3_ZMM, &ct_right0_3, &ct_right1_3);

        uint64_t s_bits[16];
        for (int j = 0; j < 16; ++j) s_bits[j] = _mm_cvtsi128_si64x(s[j]);
        __mmask8 t_mask_0 = 0, t_mask_1 = 0, t_mask_2 = 0, t_mask_3 = 0;
        __mmask8 keep_mask_0 = 0, keep_mask_1 = 0, keep_mask_2 = 0, keep_mask_3 = 0;
        for (int j = 0; j < 4; ++j) {
            if (s_bits[j]     & 1) t_mask_0   |= (__mmask8)(0x3 << (2*j));
            if (s_bits[j + 4] & 1) t_mask_1   |= (__mmask8)(0x3 << (2*j));
            if (s_bits[j + 8] & 1) t_mask_2   |= (__mmask8)(0x3 << (2*j));
            if (s_bits[j + 12]& 1) t_mask_3   |= (__mmask8)(0x3 << (2*j));
            if (keep[j])           keep_mask_0 |= (__mmask8)(0x3 << (2*j));
            if (keep[j + 4])       keep_mask_1 |= (__mmask8)(0x3 << (2*j));
            if (keep[j + 8])       keep_mask_2 |= (__mmask8)(0x3 << (2*j));
            if (keep[j + 12])      keep_mask_3 |= (__mmask8)(0x3 << (2*j));
        }

        __m512i cw_0 = _mm512_loadu_si512((__m512i*)&ik.cw[i * 16 + 0]);
        __m512i cw_1 = _mm512_loadu_si512((__m512i*)&ik.cw[i * 16 + 4]);
        __m512i cw_2 = _mm512_loadu_si512((__m512i*)&ik.cw[i * 16 + 8]);
        __m512i cw_3 = _mm512_loadu_si512((__m512i*)&ik.cw[i * 16 + 12]);

        {
            __m512i scw = _mm512_and_si512(cw_0, NOT3_ZMM);
            __m512i tL  = _mm512_and_si512(_mm512_srli_epi64(cw_0, 1), ONE_ZMM);
            __m512i tR  = _mm512_and_si512(cw_0, ONE_ZMM);
            __m512i left  = _mm512_xor_si512(scw, tL);
            __m512i right = _mm512_xor_si512(scw, tR);
            left  = _mm512_mask_blend_epi64(t_mask_0, ZERO_ZMM, left);
            right = _mm512_mask_blend_epi64(t_mask_0, ZERO_ZMM, right);
            left  = _mm512_xor_si512(left, ct_left0_0);
            right = _mm512_xor_si512(right, ct_right0_0);
            __m512i res = _mm512_mask_blend_epi64(keep_mask_0, left, right);
            _mm512_store_si512((__m512i*)&s[0], res);
        }
        {
            __m512i scw = _mm512_and_si512(cw_1, NOT3_ZMM);
            __m512i tL  = _mm512_and_si512(_mm512_srli_epi64(cw_1, 1), ONE_ZMM);
            __m512i tR  = _mm512_and_si512(cw_1, ONE_ZMM);
            __m512i left  = _mm512_xor_si512(scw, tL);
            __m512i right = _mm512_xor_si512(scw, tR);
            left  = _mm512_mask_blend_epi64(t_mask_1, ZERO_ZMM, left);
            right = _mm512_mask_blend_epi64(t_mask_1, ZERO_ZMM, right);
            left  = _mm512_xor_si512(left, ct_left0_1);
            right = _mm512_xor_si512(right, ct_right0_1);
            __m512i res = _mm512_mask_blend_epi64(keep_mask_1, left, right);
            _mm512_store_si512((__m512i*)&s[4], res);
        }
        {
            __m512i scw = _mm512_and_si512(cw_2, NOT3_ZMM);
            __m512i tL  = _mm512_and_si512(_mm512_srli_epi64(cw_2, 1), ONE_ZMM);
            __m512i tR  = _mm512_and_si512(cw_2, ONE_ZMM);
            __m512i left  = _mm512_xor_si512(scw, tL);
            __m512i right = _mm512_xor_si512(scw, tR);
            left  = _mm512_mask_blend_epi64(t_mask_2, ZERO_ZMM, left);
            right = _mm512_mask_blend_epi64(t_mask_2, ZERO_ZMM, right);
            left  = _mm512_xor_si512(left, ct_left0_2);
            right = _mm512_xor_si512(right, ct_right0_2);
            __m512i res = _mm512_mask_blend_epi64(keep_mask_2, left, right);
            _mm512_store_si512((__m512i*)&s[8], res);
        }
        {
            __m512i scw = _mm512_and_si512(cw_3, NOT3_ZMM);
            __m512i tL  = _mm512_and_si512(_mm512_srli_epi64(cw_3, 1), ONE_ZMM);
            __m512i tR  = _mm512_and_si512(cw_3, ONE_ZMM);
            __m512i left  = _mm512_xor_si512(scw, tL);
            __m512i right = _mm512_xor_si512(scw, tR);
            left  = _mm512_mask_blend_epi64(t_mask_3, ZERO_ZMM, left);
            right = _mm512_mask_blend_epi64(t_mask_3, ZERO_ZMM, right);
            left  = _mm512_xor_si512(left, ct_left0_3);
            right = _mm512_xor_si512(right, ct_right0_3);
            __m512i res = _mm512_mask_blend_epi64(keep_mask_3, left, right);
            _mm512_store_si512((__m512i*)&s[12], res);
        }

        // Skip v-share accumulation, but touch ct_left1/right1 to prevent optimization
        dummy = _mm512_xor_si512(dummy, ct_left1_0);
        dummy = _mm512_xor_si512(dummy, ct_left1_1);
        dummy = _mm512_xor_si512(dummy, ct_left1_2);
        dummy = _mm512_xor_si512(dummy, ct_left1_3);
        dummy = _mm512_xor_si512(dummy, ct_right1_0);
        dummy = _mm512_xor_si512(dummy, ct_right1_1);
        dummy = _mm512_xor_si512(dummy, ct_right1_2);
        dummy = _mm512_xor_si512(dummy, ct_right1_3);
    }
    _mm512_store_si512((__m512i*)&outs[0], dummy);
    for (int j = 0; j < 16; ++j) outs[j] ^= _mm_cvtsi128_si64x(s[j]);
}

void eval_batch32_dcf_fullev_zmm_interleaved(
    int party,
    const InterleavedDCFKey& ik,
    const uint64_t xs[32],
    uint64_t outs[32])
{
    const int Bin = ik.Bin;
    alignas(64) block s[32];
    for (int i = 0; i < 32; ++i) s[i] = ik.s0[i];
    __m512i v_share_0 = _mm512_setzero_si512();
    __m512i v_share_1 = _mm512_setzero_si512();
    __m512i v_share_2 = _mm512_setzero_si512();
    __m512i v_share_3 = _mm512_setzero_si512();

    __m512i PT0_ZMM = _mm512_broadcast_i64x2(ZeroBlock);
    __m512i PT1_ZMM = _mm512_broadcast_i64x2(OneBlock);
    __m512i PT2_ZMM = _mm512_broadcast_i64x2(toBlock(0, 2));
    __m512i PT3_ZMM = _mm512_broadcast_i64x2(toBlock(0, 3));
    __m512i ZERO_ZMM = _mm512_setzero_si512();
    __m512i NOT3_ZMM = _mm512_broadcast_i64x2(toBlock(~0ULL, ~3ULL));
    __m512i ONE_ZMM  = _mm512_broadcast_i64x2(OneBlock);
    __m512i perm_idx = _mm512_setr_epi64(0, 2, 4, 6, 0, 2, 4, 6);

    for (int i = 0; i < Bin; ++i) {
        uint8_t keep[32];
        for (int j = 0; j < 32; ++j) keep[j] = (xs[j] >> (Bin - 1 - i)) & 1;

        __m512i seed[8];
        for (int g = 0; g < 8; ++g) {
            seed[g] = _mm512_load_si512((__m512i*)&s[g*4]);
            seed[g] = _mm512_and_si512(seed[g], NOT3_ZMM);
        }

        __m512i ct_left0[8], ct_left1[8];
        __m512i ct_right0[8], ct_right1[8];
        for (int g = 0; g < 8; ++g) {
            prg_fixedkey_8x(seed[g], PT0_ZMM, PT2_ZMM, &ct_left0[g], &ct_left1[g]);
            prg_fixedkey_8x(seed[g], PT1_ZMM, PT3_ZMM, &ct_right0[g], &ct_right1[g]);
        }

        uint64_t s_bits[32];
        for (int j = 0; j < 32; ++j) s_bits[j] = _mm_cvtsi128_si64x(s[j]);
        __mmask8 t_mask[8] = {0};
        __mmask8 keep_mask[8] = {0};
        for (int g = 0; g < 8; ++g) {
            for (int j = 0; j < 4; ++j) {
                int idx = g * 4 + j;
                if (s_bits[idx] & 1) t_mask[g] |= (__mmask8)(0x3 << (2*j));
                if (keep[idx]) keep_mask[g] |= (__mmask8)(0x3 << (2*j));
            }
        }

        __m512i cw[8];
        for (int g = 0; g < 8; ++g) {
            cw[g] = _mm512_loadu_si512((__m512i*)&ik.cw[i * 32 + g*4]);
        }

        for (int g = 0; g < 8; ++g) {
            __m512i scw = _mm512_and_si512(cw[g], NOT3_ZMM);
            __m512i tL  = _mm512_and_si512(_mm512_srli_epi64(cw[g], 1), ONE_ZMM);
            __m512i tR  = _mm512_and_si512(cw[g], ONE_ZMM);
            __m512i left  = _mm512_xor_si512(scw, tL);
            __m512i right = _mm512_xor_si512(scw, tR);
            left  = _mm512_mask_blend_epi64(t_mask[g], ZERO_ZMM, left);
            right = _mm512_mask_blend_epi64(t_mask[g], ZERO_ZMM, right);
            left  = _mm512_xor_si512(left, ct_left0[g]);
            right = _mm512_xor_si512(right, ct_right0[g]);
            __m512i res = _mm512_mask_blend_epi64(keep_mask[g], left, right);
            _mm512_store_si512((__m512i*)&s[g*4], res);
        }

        for (int grp = 0; grp < 4; ++grp) {
            int base = grp * 2;
            __m512i left_perm_a  = _mm512_permutexvar_epi64(perm_idx, ct_left1[base]);
            __m512i left_perm_b  = _mm512_permutexvar_epi64(perm_idx, ct_left1[base+1]);
            __m512i ct_left1_grp = _mm512_mask_blend_epi64(0xF0, left_perm_a, left_perm_b);

            __m512i right_perm_a = _mm512_permutexvar_epi64(perm_idx, ct_right1[base]);
            __m512i right_perm_b = _mm512_permutexvar_epi64(perm_idx, ct_right1[base+1]);
            __m512i ct_right1_grp = _mm512_mask_blend_epi64(0xF0, right_perm_a, right_perm_b);

            __mmask8 k_m = 0, t_m = 0;
            for (int j = 0; j < 8; ++j) {
                int idx = grp * 8 + j;
                if (keep[idx]) k_m |= (1 << j);
                if (s_bits[idx] & 1) t_m |= (1 << j);
            }

            __m512i ct1_grp = _mm512_mask_blend_epi64(k_m, ct_left1_grp, ct_right1_grp);
            __m512i v_grp = _mm512_loadu_si512((__m512i*)&ik.v[i * 32 + grp * 8]);
            __m512i term = _mm512_mask_add_epi64(ct1_grp, t_m, ct1_grp, v_grp);
            if (party == SERVER1) {
                term = _mm512_sub_epi64(ZERO_ZMM, term);
            }
            if (grp == 0) v_share_0 = _mm512_add_epi64(v_share_0, term);
            else if (grp == 1) v_share_1 = _mm512_add_epi64(v_share_1, term);
            else if (grp == 2) v_share_2 = _mm512_add_epi64(v_share_2, term);
            else v_share_3 = _mm512_add_epi64(v_share_3, term);
        }
    }

    alignas(64) int64_t v_share_arr[32];
    _mm512_store_si512((__m512i*)&v_share_arr[0],  v_share_0);
    _mm512_store_si512((__m512i*)&v_share_arr[8],  v_share_1);
    _mm512_store_si512((__m512i*)&v_share_arr[16], v_share_2);
    _mm512_store_si512((__m512i*)&v_share_arr[24], v_share_3);
    for (int j = 0; j < 32; ++j) {
        uint64_t s_conv = _mm_cvtsi128_si64x(s[j] & toBlock(~0ULL, ~3ULL));
        uint64_t final_term = s_conv;
        if (lsb(s[j])) final_term += ik.g[j];
        if (party == SERVER1) final_term = ~final_term + 1;
        outs[j] = (v_share_arr[j] + final_term) & mask_of(ik.Bout);
    }
}

void eval_batch16_dcf_fullev_zmm_interleaved_16(
    int party,
    const InterleavedDCFKey16& ik,
    const uint64_t xs[16],
    uint64_t outs[16])
{
    const int Bin = ik.Bin;
    alignas(64) block s[16];
    for (int i = 0; i < 16; ++i) s[i] = ik.s0[i];
    __m512i v_share_lo = _mm512_setzero_si512();
    __m512i v_share_hi = _mm512_setzero_si512();

    __m512i PT0_ZMM = _mm512_broadcast_i64x2(ZeroBlock);
    __m512i PT1_ZMM = _mm512_broadcast_i64x2(OneBlock);
    __m512i PT2_ZMM = _mm512_broadcast_i64x2(toBlock(0, 2));
    __m512i PT3_ZMM = _mm512_broadcast_i64x2(toBlock(0, 3));
    __m512i ZERO_ZMM = _mm512_setzero_si512();
    __m512i NOT3_ZMM = _mm512_broadcast_i64x2(toBlock(~0ULL, ~3ULL));
    __m512i ONE_ZMM  = _mm512_broadcast_i64x2(OneBlock);
    __m512i perm_idx = _mm512_setr_epi64(0, 2, 4, 6, 0, 2, 4, 6);

    for (int i = 0; i < Bin; ++i) {
        uint8_t keep[16];
        for (int j = 0; j < 16; ++j) keep[j] = (xs[j] >> (Bin - 1 - i)) & 1;

        __m512i seed_0 = _mm512_load_si512((__m512i*)&s[0]);
        __m512i seed_1 = _mm512_load_si512((__m512i*)&s[4]);
        __m512i seed_2 = _mm512_load_si512((__m512i*)&s[8]);
        __m512i seed_3 = _mm512_load_si512((__m512i*)&s[12]);
        seed_0 = _mm512_and_si512(seed_0, NOT3_ZMM);
        seed_1 = _mm512_and_si512(seed_1, NOT3_ZMM);
        seed_2 = _mm512_and_si512(seed_2, NOT3_ZMM);
        seed_3 = _mm512_and_si512(seed_3, NOT3_ZMM);

        __m512i ct_left0_0, ct_left1_0;
        __m512i ct_left0_1, ct_left1_1;
        __m512i ct_left0_2, ct_left1_2;
        __m512i ct_left0_3, ct_left1_3;
        prg_fixedkey_8x(seed_0, PT0_ZMM, PT2_ZMM, &ct_left0_0, &ct_left1_0);
        prg_fixedkey_8x(seed_1, PT0_ZMM, PT2_ZMM, &ct_left0_1, &ct_left1_1);
        prg_fixedkey_8x(seed_2, PT0_ZMM, PT2_ZMM, &ct_left0_2, &ct_left1_2);
        prg_fixedkey_8x(seed_3, PT0_ZMM, PT2_ZMM, &ct_left0_3, &ct_left1_3);

        __m512i ct_right0_0, ct_right1_0;
        __m512i ct_right0_1, ct_right1_1;
        __m512i ct_right0_2, ct_right1_2;
        __m512i ct_right0_3, ct_right1_3;
        prg_fixedkey_8x(seed_0, PT1_ZMM, PT3_ZMM, &ct_right0_0, &ct_right1_0);
        prg_fixedkey_8x(seed_1, PT1_ZMM, PT3_ZMM, &ct_right0_1, &ct_right1_1);
        prg_fixedkey_8x(seed_2, PT1_ZMM, PT3_ZMM, &ct_right0_2, &ct_right1_2);
        prg_fixedkey_8x(seed_3, PT1_ZMM, PT3_ZMM, &ct_right0_3, &ct_right1_3);

        uint64_t s_bits[16];
        for (int j = 0; j < 16; ++j) s_bits[j] = _mm_cvtsi128_si64x(s[j]);
        __mmask8 t_mask_0 = 0, t_mask_1 = 0, t_mask_2 = 0, t_mask_3 = 0;
        __mmask8 keep_mask_0 = 0, keep_mask_1 = 0, keep_mask_2 = 0, keep_mask_3 = 0;
        for (int j = 0; j < 4; ++j) {
            if (s_bits[j]     & 1) t_mask_0   |= (__mmask8)(0x3 << (2*j));
            if (s_bits[j + 4] & 1) t_mask_1   |= (__mmask8)(0x3 << (2*j));
            if (s_bits[j + 8] & 1) t_mask_2   |= (__mmask8)(0x3 << (2*j));
            if (s_bits[j + 12]& 1) t_mask_3   |= (__mmask8)(0x3 << (2*j));
            if (keep[j])           keep_mask_0 |= (__mmask8)(0x3 << (2*j));
            if (keep[j + 4])       keep_mask_1 |= (__mmask8)(0x3 << (2*j));
            if (keep[j + 8])       keep_mask_2 |= (__mmask8)(0x3 << (2*j));
            if (keep[j + 12])      keep_mask_3 |= (__mmask8)(0x3 << (2*j));
        }

        __m512i cw_0 = _mm512_loadu_si512((__m512i*)&ik.cw[i * 16 + 0]);
        __m512i cw_1 = _mm512_loadu_si512((__m512i*)&ik.cw[i * 16 + 4]);
        __m512i cw_2 = _mm512_loadu_si512((__m512i*)&ik.cw[i * 16 + 8]);
        __m512i cw_3 = _mm512_loadu_si512((__m512i*)&ik.cw[i * 16 + 12]);

        {
            __m512i scw = _mm512_and_si512(cw_0, NOT3_ZMM);
            __m512i tL  = _mm512_and_si512(_mm512_srli_epi64(cw_0, 1), ONE_ZMM);
            __m512i tR  = _mm512_and_si512(cw_0, ONE_ZMM);
            __m512i left  = _mm512_xor_si512(scw, tL);
            __m512i right = _mm512_xor_si512(scw, tR);
            left  = _mm512_mask_blend_epi64(t_mask_0, ZERO_ZMM, left);
            right = _mm512_mask_blend_epi64(t_mask_0, ZERO_ZMM, right);
            left  = _mm512_xor_si512(left, ct_left0_0);
            right = _mm512_xor_si512(right, ct_right0_0);
            __m512i res = _mm512_mask_blend_epi64(keep_mask_0, left, right);
            _mm512_store_si512((__m512i*)&s[0], res);
        }
        {
            __m512i scw = _mm512_and_si512(cw_1, NOT3_ZMM);
            __m512i tL  = _mm512_and_si512(_mm512_srli_epi64(cw_1, 1), ONE_ZMM);
            __m512i tR  = _mm512_and_si512(cw_1, ONE_ZMM);
            __m512i left  = _mm512_xor_si512(scw, tL);
            __m512i right = _mm512_xor_si512(scw, tR);
            left  = _mm512_mask_blend_epi64(t_mask_1, ZERO_ZMM, left);
            right = _mm512_mask_blend_epi64(t_mask_1, ZERO_ZMM, right);
            left  = _mm512_xor_si512(left, ct_left0_1);
            right = _mm512_xor_si512(right, ct_right0_1);
            __m512i res = _mm512_mask_blend_epi64(keep_mask_1, left, right);
            _mm512_store_si512((__m512i*)&s[4], res);
        }
        {
            __m512i scw = _mm512_and_si512(cw_2, NOT3_ZMM);
            __m512i tL  = _mm512_and_si512(_mm512_srli_epi64(cw_2, 1), ONE_ZMM);
            __m512i tR  = _mm512_and_si512(cw_2, ONE_ZMM);
            __m512i left  = _mm512_xor_si512(scw, tL);
            __m512i right = _mm512_xor_si512(scw, tR);
            left  = _mm512_mask_blend_epi64(t_mask_2, ZERO_ZMM, left);
            right = _mm512_mask_blend_epi64(t_mask_2, ZERO_ZMM, right);
            left  = _mm512_xor_si512(left, ct_left0_2);
            right = _mm512_xor_si512(right, ct_right0_2);
            __m512i res = _mm512_mask_blend_epi64(keep_mask_2, left, right);
            _mm512_store_si512((__m512i*)&s[8], res);
        }
        {
            __m512i scw = _mm512_and_si512(cw_3, NOT3_ZMM);
            __m512i tL  = _mm512_and_si512(_mm512_srli_epi64(cw_3, 1), ONE_ZMM);
            __m512i tR  = _mm512_and_si512(cw_3, ONE_ZMM);
            __m512i left  = _mm512_xor_si512(scw, tL);
            __m512i right = _mm512_xor_si512(scw, tR);
            left  = _mm512_mask_blend_epi64(t_mask_3, ZERO_ZMM, left);
            right = _mm512_mask_blend_epi64(t_mask_3, ZERO_ZMM, right);
            left  = _mm512_xor_si512(left, ct_left0_3);
            right = _mm512_xor_si512(right, ct_right0_3);
            __m512i res = _mm512_mask_blend_epi64(keep_mask_3, left, right);
            _mm512_store_si512((__m512i*)&s[12], res);
        }

        __m512i left_perm_0  = _mm512_permutexvar_epi64(perm_idx, ct_left1_0);
        __m512i left_perm_1  = _mm512_permutexvar_epi64(perm_idx, ct_left1_1);
        __m512i ct_left1_lo  = _mm512_mask_blend_epi64(0xF0, left_perm_0, left_perm_1);

        __m512i right_perm_0 = _mm512_permutexvar_epi64(perm_idx, ct_right1_0);
        __m512i right_perm_1 = _mm512_permutexvar_epi64(perm_idx, ct_right1_1);
        __m512i ct_right1_lo = _mm512_mask_blend_epi64(0xF0, right_perm_0, right_perm_1);

        __m512i left_perm_2  = _mm512_permutexvar_epi64(perm_idx, ct_left1_2);
        __m512i left_perm_3  = _mm512_permutexvar_epi64(perm_idx, ct_left1_3);
        __m512i ct_left1_hi  = _mm512_mask_blend_epi64(0xF0, left_perm_2, left_perm_3);

        __m512i right_perm_2 = _mm512_permutexvar_epi64(perm_idx, ct_right1_2);
        __m512i right_perm_3 = _mm512_permutexvar_epi64(perm_idx, ct_right1_3);
        __m512i ct_right1_hi = _mm512_mask_blend_epi64(0xF0, right_perm_2, right_perm_3);

        __mmask8 keep_mask_lo = 0, keep_mask_hi = 0;
        __mmask8 t_mask_lo = 0, t_mask_hi = 0;
        for (int j = 0; j < 8; ++j) {
            if (keep[j]) keep_mask_lo |= (1 << j);
            if (s_bits[j] & 1) t_mask_lo |= (1 << j);
        }
        for (int j = 0; j < 8; ++j) {
            if (keep[j + 8]) keep_mask_hi |= (1 << j);
            if (s_bits[j + 8] & 1) t_mask_hi |= (1 << j);
        }

        __m512i ct1_lo = _mm512_mask_blend_epi64(keep_mask_lo, ct_left1_lo, ct_right1_lo);
        __m512i ct1_hi = _mm512_mask_blend_epi64(keep_mask_hi, ct_left1_hi, ct_right1_hi);

        __m512i v_lo = _mm512_loadu_si512((__m512i*)&ik.v[i * 16]);
        __m512i v_hi = _mm512_loadu_si512((__m512i*)&ik.v[i * 16 + 8]);

        __m512i term_lo = _mm512_mask_add_epi64(ct1_lo, t_mask_lo, ct1_lo, v_lo);
        __m512i term_hi = _mm512_mask_add_epi64(ct1_hi, t_mask_hi, ct1_hi, v_hi);
        if (party == SERVER1) {
            term_lo = _mm512_sub_epi64(ZERO_ZMM, term_lo);
            term_hi = _mm512_sub_epi64(ZERO_ZMM, term_hi);
        }
        v_share_lo = _mm512_add_epi64(v_share_lo, term_lo);
        v_share_hi = _mm512_add_epi64(v_share_hi, term_hi);
    }

    alignas(64) int64_t v_share_arr[16];
    _mm512_store_si512((__m512i*)&v_share_arr[0], v_share_lo);
    _mm512_store_si512((__m512i*)&v_share_arr[8], v_share_hi);
    for (int j = 0; j < 16; ++j) {
        uint64_t s_conv = _mm_cvtsi128_si64x(s[j] & toBlock(~0ULL, ~3ULL));
        uint64_t final_term = s_conv;
        if (lsb(s[j])) final_term += ik.g[j];
        if (party == SERVER1) final_term = ~final_term + 1;
        outs[j] = (v_share_arr[j] + final_term) & mask_of(ik.Bout);
    }
}

void eval_batch8_dual_dcf_fullev_zmm_interleaved(int party, const MiniDualDCFKey* keys[8], const uint64_t xs[8], uint64_t outs[8]) {
    const MiniDCFKey* dcf_keys[8];
    for (int j = 0; j < 8; ++j) dcf_keys[j] = &keys[j]->dcf;
    InterleavedDCFKey ik = interleave_dcf_keys(dcf_keys);
    eval_batch8_dcf_fullev_zmm_interleaved(party, ik, xs, outs);
    for (int j = 0; j < 8; ++j) outs[j] = (outs[j] + (uint64_t)keys[j]->sb) & mask_of(keys[j]->Bout);
}

void eval_batch8_scmp_fullev_zmm_interleaved(int party, const MiniScmpKey* keys[8], const uint64_t xs[8], const uint64_t ys[8], uint64_t outs[8]) {
    alignas(64) uint64_t z_idxs[8];
    for (int j = 0; j < 8; ++j) {
        uint64_t mask_bin = mask_of(keys[j]->Bin);
        uint64_t z = (xs[j] - ys[j]) & mask_bin;
        uint8_t z_msb = (z >> (keys[j]->Bin - 1)) & 1;
        uint64_t z_n_1 = (z - ((uint64_t)z_msb << (keys[j]->Bin - 1))) & mask_bin;
        z_idxs[j] = (((1ULL << (keys[j]->Bin - 1)) - z_n_1 - 1) & mask_of(keys[j]->Bin - 1));
    }
    const MiniDualDCFKey* dual_keys[8];
    for (int j = 0; j < 8; ++j) dual_keys[j] = &keys[j]->dualDcf;
    eval_batch8_dual_dcf_fullev_zmm_interleaved(party, dual_keys, z_idxs, outs);
    for (int j = 0; j < 8; ++j) {
        uint64_t mask_bin = mask_of(keys[j]->Bin);
        uint64_t z = (xs[j] - ys[j]) & mask_bin;
        uint8_t z_msb = (z >> (keys[j]->Bin - 1)) & 1;
        uint64_t result = (uint64_t)party - ((uint64_t)party * z_msb + outs[j] - 2ULL * z_msb * outs[j]);
        outs[j] = (result + (uint64_t)keys[j]->rb) & mask_of(keys[j]->Bout);
    }
}

void eval_batch16_dual_dcf_fullev_zmm_interleaved(int party, const MiniDualDCFKey* keys[16], const uint64_t xs[16], uint64_t outs[16]) {
    const MiniDCFKey* dcf_keys[16];
    for (int j = 0; j < 16; ++j) dcf_keys[j] = &keys[j]->dcf;
    InterleavedDCFKey ik = interleave_dcf_keys_n(dcf_keys, 16);
    eval_batch16_dcf_fullev_zmm_interleaved(party, ik, xs, outs);
    for (int j = 0; j < 16; ++j) outs[j] = (outs[j] + (uint64_t)keys[j]->sb) & mask_of(keys[j]->Bout);
}

void eval_batch16_scmp_fullev_zmm_interleaved(int party, const MiniScmpKey* keys[16], const uint64_t xs[16], const uint64_t ys[16], uint64_t outs[16]) {
    alignas(64) uint64_t z_idxs[16];
    for (int j = 0; j < 16; ++j) {
        uint64_t mask_bin = mask_of(keys[j]->Bin);
        uint64_t z = (xs[j] - ys[j]) & mask_bin;
        uint8_t z_msb = (z >> (keys[j]->Bin - 1)) & 1;
        uint64_t z_n_1 = (z - ((uint64_t)z_msb << (keys[j]->Bin - 1))) & mask_bin;
        z_idxs[j] = (((1ULL << (keys[j]->Bin - 1)) - z_n_1 - 1) & mask_of(keys[j]->Bin - 1));
    }
    const MiniDualDCFKey* dual_keys[16];
    for (int j = 0; j < 16; ++j) dual_keys[j] = &keys[j]->dualDcf;
    eval_batch16_dual_dcf_fullev_zmm_interleaved(party, dual_keys, z_idxs, outs);
    for (int j = 0; j < 16; ++j) {
        uint64_t mask_bin = mask_of(keys[j]->Bin);
        uint64_t z = (xs[j] - ys[j]) & mask_bin;
        uint8_t z_msb = (z >> (keys[j]->Bin - 1)) & 1;
        uint64_t result = (uint64_t)party - ((uint64_t)party * z_msb + outs[j] - 2ULL * z_msb * outs[j]);
        outs[j] = (result + (uint64_t)keys[j]->rb) & mask_of(keys[j]->Bout);
    }
}

void eval_batch16_scmp_fullev_zmm_interleaved_16(
    int party,
    const InterleavedScmpKey16& ik,
    const uint64_t xs[16],
    const uint64_t ys[16],
    uint64_t outs[16])
{
    const int Bin = ik.scmpBin;
    const uint64_t mask_bin = mask_of(Bin);
    const uint64_t mask_idx = mask_of(Bin - 1);

    alignas(64) uint64_t z_idxs[16];
    alignas(64) uint8_t z_msbs[16];

    for (int j = 0; j < 16; ++j) {
        uint64_t z = (xs[j] - ys[j]) & mask_bin;
        uint8_t z_msb = (z >> (Bin - 1)) & 1;
        uint64_t z_n_1 = (z - ((uint64_t)z_msb << (Bin - 1))) & mask_bin;
        z_idxs[j] = (((1ULL << (Bin - 1)) - z_n_1 - 1) & mask_idx);
        z_msbs[j] = z_msb;
    }

    alignas(64) uint64_t dcf_outs[16];
    eval_batch16_dcf_fullev_zmm_interleaved_16(party, ik.dcf, z_idxs, dcf_outs);

    for (int j = 0; j < 16; ++j) {
        uint8_t z_msb = z_msbs[j];
        uint64_t mb = (dcf_outs[j] + (uint64_t)ik.sb[j]) & mask_of(ik.dcf.Bout);
        uint64_t result = (uint64_t)party - ((uint64_t)party * z_msb + mb - 2ULL * z_msb * mb);
        outs[j] = (result + ik.rb[j]) & mask_of(ik.dcf.Bout);
    }
}

#else // No VAES
void eval_batch8_scmp(int, const MiniScmpKey*, const uint64_t*, const uint64_t*, uint64_t*) { cerr << "VAES not supported!" << endl; exit(1); }
void eval_batch8_scmp_fullev(int, const MiniScmpKey*, const uint64_t*, const uint64_t*, uint64_t*) { cerr << "VAES not supported!" << endl; exit(1); }
void eval_batch8_scmp_fullev_zmm(int, const MiniScmpKey*, const uint64_t*, const uint64_t*, uint64_t*) { cerr << "VAES not supported!" << endl; exit(1); }
void eval_batch8_scmp_fullev_zmm_interleaved(int, const MiniScmpKey*, const uint64_t*, const uint64_t*, uint64_t*) { cerr << "VAES not supported!" << endl; exit(1); }
void eval_batch16_dual_dcf_fullev_zmm_interleaved(int, const MiniDualDCFKey*, const uint64_t*, uint64_t*) { cerr << "VAES not supported!" << endl; exit(1); }
void eval_batch16_scmp_fullev_zmm_interleaved(int, const MiniScmpKey*, const uint64_t*, const uint64_t*, uint64_t*) { cerr << "VAES not supported!" << endl; exit(1); }
void eval_batch16_dcf_fullev_zmm_interleaved(int, const InterleavedDCFKey&, const uint64_t*, uint64_t*) { cerr << "VAES not supported!" << endl; exit(1); }
void eval_batch16_dcf_fullev_zmm_interleaved_prg_only(int, const InterleavedDCFKey&, const uint64_t*, uint64_t*) { cerr << "VAES not supported!" << endl; exit(1); }
void eval_batch16_dcf_fullev_zmm_interleaved_prg_path(int, const InterleavedDCFKey&, const uint64_t*, uint64_t*) { cerr << "VAES not supported!" << endl; exit(1); }
void eval_batch32_dcf_fullev_zmm_interleaved(int, const InterleavedDCFKey&, const uint64_t*, uint64_t*) { cerr << "VAES not supported!" << endl; exit(1); }
void eval_batch16_dcf_fullev_zmm_interleaved_16(int, const InterleavedDCFKey16&, const uint64_t*, uint64_t*) { cerr << "VAES not supported!" << endl; exit(1); }
#endif

// ============================================================================
// Full-domain DCF eval (O(n) tree expansion)
// ============================================================================
void eval_full_domain_dcf(int party, const MiniDCFKey& key, uint64_t* out, int n) {
    int Bin = key.Bin;
    assert(n == (1 << Bin));
    static const block notThreeBlock = toBlock(~0ULL, ~3ULL);
    uint64_t sign = (party == SERVER1) ? ~0ULL : 1;
    uint64_t m = mask_of(key.Bout);

    vector<block> seeds_cur(n), seeds_next(n);
    vector<int64_t> v_cur(n), v_next(n);
    seeds_cur[0] = key.s0;
    v_cur[0] = 0;

    for (int level = 0; level < Bin; ++level) {
        int nodes_at_level = 1 << level;
        for (int j = 0; j < nodes_at_level; ++j) {
            block parent_seed = seeds_cur[j];
            int64_t parent_v = v_cur[j];
            uint8_t t_prev = lsb(parent_seed);
            block ss = parent_seed & notThreeBlock;

            block ct_seed_L, ct_corr_L, ct_seed_R, ct_corr_R;
            prg_fixedkey_scalar(ss, 0, &ct_seed_L, &ct_corr_L);
            prg_fixedkey_scalar(ss, 1, &ct_seed_R, &ct_corr_R);

            block cw = key.cw[level];
            block scw = cw & notThreeBlock;
            block tL = (cw >> 1) & OneBlock;
            block tR = cw & OneBlock;
            block mask = zeroAndAllOne[t_prev];

            seeds_next[2*j]     = ((scw ^ tL) & mask) ^ ct_seed_L;
            seeds_next[2*j + 1] = ((scw ^ tR) & mask) ^ ct_seed_R;

            uint64_t corr_L = _mm_cvtsi128_si64x(ct_corr_L);
            uint64_t corr_R = _mm_cvtsi128_si64x(ct_corr_R);
            int64_t term_L = (int64_t)(sign * (corr_L + (uint64_t)t_prev * (uint64_t)key.v[level]));
            int64_t term_R = (int64_t)(sign * (corr_R + (uint64_t)t_prev * (uint64_t)key.v[level]));
            v_next[2*j]     = parent_v + term_L;
            v_next[2*j + 1] = parent_v + term_R;
        }
        swap(seeds_cur, seeds_next);
        swap(v_cur, v_next);
    }

    for (int j = 0; j < n; ++j) {
        block s = seeds_cur[j];
        uint8_t t_final = lsb(s);
        uint64_t s_conv = _mm_cvtsi128_si64x(s & notThreeBlock);
        int64_t final_term = (int64_t)s_conv;
        if (t_final) final_term += key.g;
        if (party == SERVER1) final_term = -final_term;
        int64_t result = v_cur[j] + final_term;
        out[j] = (uint64_t)result & m;
    }
}

// ============================================================================
// Fixed-key Native DPF (based on EzPC dpf.cpp)
// ============================================================================

// DPF PRG: 2-output fixed-key PRG (outputs H(seed^0) and H(seed^1))
inline void prg_fixedkey_2(const block& seed, block* out0, block* out1) {
    *out0 = mmo_scalar(seed ^ ZeroBlock);
    *out1 = mmo_scalar(seed ^ OneBlock);
}

pair<MiniDPFKey, MiniDPFKey> keygen_dpf_fixedkey(int bin, int bout, uint64_t alpha, uint64_t payload) {
    std::lock_guard<std::mutex> lock(g_prng_keygen_mutex);
    static const block notOneBlock = toBlock(~0ULL, ~1ULL);
    const static block pt[2] = {ZeroBlock, OneBlock};

    MiniDPFKey key0, key1;
    key0.bin = key1.bin = bin;
    key0.bout = key1.bout = bout;
    key0.scw.resize(bin);
    key1.scw.resize(bin);
    key0.tLcw = key0.tRcw = 0;
    key1.tLcw = key1.tRcw = 0;

    auto s = prng.get<std::array<block, 2>>();
    auto s0 = s[0];
    auto s1 = s[1];

    s0 = s0 & notOneBlock;
    s1 = s1 & notOneBlock;
    key0.s0 = s0;
    key1.s0 = s1;

    u8 t0 = 0;
    u8 t1 = 1;

    block ct0[2];
    block ct1[2];

    for (int i = 0; i < bin; ++i) {
        const u8 keep = static_cast<uint8_t>(alpha >> (bin - 1 - i)) & 1;
        const u8 loose = keep ^ 1;

        prg_fixedkey_2(s0, &ct0[0], &ct0[1]);
        prg_fixedkey_2(s1, &ct1[0], &ct1[1]);

        auto scw = (ct0[loose] ^ ct1[loose]) & notOneBlock;
        u64 tLcw = lsb(ct0[0]) ^ lsb(ct1[0]) ^ keep ^ 1;
        u64 tRcw = lsb(ct0[1]) ^ lsb(ct1[1]) ^ keep;

        key0.scw[i] = scw;
        key1.scw[i] = scw;
        key0.tLcw |= (tLcw << (bin - 1 - i));
        key0.tRcw |= (tRcw << (bin - 1 - i));

        u64 tcw[2] = {tLcw, tRcw};

        if (t0 == 0) {
            s0 = ct0[keep] & notOneBlock;
            t0 = lsb(ct0[keep]);
        } else {
            s0 = (ct0[keep] & notOneBlock) ^ scw;
            t0 = lsb(ct0[keep]) ^ tcw[keep];
        }

        if (t1 == 0) {
            s1 = ct1[keep] & notOneBlock;
            t1 = lsb(ct1[keep]);
        } else {
            s1 = (ct1[keep] & notOneBlock) ^ scw;
            t1 = lsb(ct1[keep]) ^ tcw[keep];
        }
    }

    key1.tLcw = key0.tLcw;
    key1.tRcw = key0.tRcw;

    key0.payload = payload - _mm_extract_epi64(s0, 0) + _mm_extract_epi64(s1, 0);
    if (t1 == 1) key0.payload = -key0.payload;
    key1.payload = key0.payload;

    return {key0, key1};
}

uint8_t eval_mini_dpf_t(int party, const MiniDPFKey& key, uint64_t x) {
    static const block notOneBlock = toBlock(~0ULL, ~1ULL);
    block s = key.s0;
    u8 t = party;
    for (int i = 0; i < key.bin; ++i) {
        const u8 x_i = static_cast<uint8_t>(x >> (key.bin - 1 - i)) & 1;
        block ss = s & notOneBlock;
        block ct[2];
        prg_fixedkey_2(ss, &ct[0], &ct[1]);
        s = ct[x_i] & notOneBlock;
        u8 t_old = t;
        t = lsb(ct[x_i]);
        if (t_old) {
            s = s ^ key.scw[i];
            t = t ^ ((key.tcw[x_i] >> (key.bin - 1 - i)) & 1);
        }
    }
    return t;
}

uint64_t eval_mini_dpf(int party, const MiniDPFKey& key, uint64_t x) {
    static const block notOneBlock = toBlock(~0ULL, ~1ULL);
    int bin = key.bin;
    int bout = key.bout;

    block s = key.s0;
    u8 t = party;
    for (int i = 0; i < bin; ++i) {
        const u8 x_i = static_cast<uint8_t>(x >> (bin - 1 - i)) & 1;

        block ss = s & notOneBlock;
        block ct[2];
        prg_fixedkey_2(ss, &ct[0], &ct[1]);

        s = ct[x_i] & notOneBlock;
        u8 t_old = t;
        t = lsb(ct[x_i]);

        if (t_old) {
            s = s ^ key.scw[i];
            t = t ^ ((key.tcw[x_i] >> (bin - 1 - i)) & 1);
        }
    }

    int64_t sign = (party == SERVER1) ? -1 : 1;
    uint64_t s_val = _mm_extract_epi64(s, 0);
    int64_t result = sign * (s_val + key.payload * t);
    return (uint64_t)result & mask_of(bout);
}

// Scalar full-domain DPF eval (double-buffered, iterative)
void eval_full_domain_dpf_scalar(int party, const MiniDPFKey& key, uint64_t* out, int n) {
    int bin = key.bin;
    assert(n == (1 << bin));
    static const block notOneBlock = toBlock(~0ULL, ~1ULL);
    int64_t sign = (party == SERVER1) ? -1 : 1;
    uint64_t m = mask_of(key.bout);

    vector<block> seeds_cur(n), seeds_next(n);
    vector<u8> t_cur(n), t_next(n);
    seeds_cur[0] = key.s0;
    t_cur[0] = party;

    for (int level = 0; level < bin; ++level) {
        int nodes_at_level = 1 << level;
        for (int j = 0; j < nodes_at_level; ++j) {
            block parent_seed = seeds_cur[j];
            u8 parent_t = t_cur[j];
            block ss = parent_seed & notOneBlock;

            block ct[2];
            prg_fixedkey_2(ss, &ct[0], &ct[1]);

            for (int b = 0; b < 2; ++b) {
                block s = ct[b] & notOneBlock;
                u8 t = lsb(ct[b]);
                if (parent_t) {
                    s = s ^ key.scw[level];
                    t = t ^ ((key.tcw[b] >> (bin - 1 - level)) & 1);
                }
                seeds_next[2*j + b] = s;
                t_next[2*j + b] = t;
            }
        }
        swap(seeds_cur, seeds_next);
        swap(t_cur, t_next);
    }

    for (int j = 0; j < n; ++j) {
        uint64_t s_val = _mm_extract_epi64(seeds_cur[j], 0);
        int64_t result = sign * (s_val + key.payload * t_cur[j]);
        out[j] = (uint64_t)result & m;
    }
}

void eval_full_domain_dpf(int party, const MiniDPFKey& key, uint64_t* out, int n) {
    eval_full_domain_dpf_scalar(party, key, out, n);
}

// ============================================================================
// DPF Full-Domain Eval: Scalar no-branch (eliminates if-prediction misses)
// ============================================================================
void eval_full_domain_dpf_scalar_nobranch(int party, const MiniDPFKey& key, uint64_t* out, int n) {
    int bin = key.bin;
    assert(n == (1 << bin));
    static const block notOneBlock = toBlock(~0ULL, ~1ULL);
    int64_t sign = (party == SERVER1) ? -1 : 1;
    uint64_t m = mask_of(key.bout);

    std::vector<block> seeds_cur(n), seeds_next(n);
    std::vector<u8> t_cur(n), t_next(n);
    seeds_cur[0] = key.s0;
    t_cur[0] = party;

    for (int level = 0; level < bin; ++level) {
        int nodes = 1 << level;
        int tcw_bit_L = (key.tLcw >> (bin - 1 - level)) & 1;
        int tcw_bit_R = (key.tRcw >> (bin - 1 - level)) & 1;
        block scw = key.scw[level];
        block scw_masked[2] = { scw & zeroAndAllOne[0], scw & zeroAndAllOne[1] };

        for (int j = 0; j < nodes; ++j) {
            block ss = seeds_cur[j] & notOneBlock;
            block ct[2];
            prg_fixedkey_2(ss, &ct[0], &ct[1]);

            u8 pt = t_cur[j];
            block corr = scw_masked[pt];
            int tcw_corr = pt ? 1 : 0;

            block sL = (ct[0] & notOneBlock) ^ corr;
            block sR = (ct[1] & notOneBlock) ^ corr;
            u8 tL = lsb(ct[0]) ^ (tcw_corr & tcw_bit_L);
            u8 tR = lsb(ct[1]) ^ (tcw_corr & tcw_bit_R);

            seeds_next[2*j]     = sL;
            seeds_next[2*j + 1] = sR;
            t_next[2*j]         = tL;
            t_next[2*j + 1]     = tR;
        }

        std::swap(seeds_cur, seeds_next);
        std::swap(t_cur, t_next);
    }

    for (int j = 0; j < n; ++j) {
        uint64_t s_val = _mm_extract_epi64(seeds_cur[j], 0);
        int64_t result = sign * (s_val + key.payload * t_cur[j]);
        out[j] = (uint64_t)result & m;
    }
}

// ---- Scalar no-branch + OpenMP parallel (per-level parallelism) ----
void eval_full_domain_dpf_scalar_nobranch_omp(int party, const MiniDPFKey& key, uint64_t* out, int n) {
    int bin = key.bin;
    assert(n == (1 << bin));
    static const block notOneBlock = toBlock(~0ULL, ~1ULL);
    int64_t sign = (party == SERVER1) ? -1 : 1;
    uint64_t m = mask_of(key.bout);

    std::vector<block> seeds_cur(n), seeds_next(n);
    std::vector<u8> t_cur(n), t_next(n);
    seeds_cur[0] = key.s0;
    t_cur[0] = party;

    for (int level = 0; level < bin; ++level) {
        int nodes = 1 << level;
        int tcw_bit_L = (key.tLcw >> (bin - 1 - level)) & 1;
        int tcw_bit_R = (key.tRcw >> (bin - 1 - level)) & 1;
        block scw = key.scw[level];

        #pragma omp parallel for
        for (int j = 0; j < nodes; ++j) {
            block ss = seeds_cur[j] & notOneBlock;
            block ct[2];
            prg_fixedkey_2(ss, &ct[0], &ct[1]);

            u8 pt = t_cur[j];
            block corr = scw & zeroAndAllOne[pt];
            int tcw_corr = pt ? 1 : 0;

            block sL = (ct[0] & notOneBlock) ^ corr;
            block sR = (ct[1] & notOneBlock) ^ corr;
            u8 tL = lsb(ct[0]) ^ (tcw_corr & tcw_bit_L);
            u8 tR = lsb(ct[1]) ^ (tcw_corr & tcw_bit_R);

            seeds_next[2*j]     = sL;
            seeds_next[2*j + 1] = sR;
            t_next[2*j]         = tL;
            t_next[2*j + 1]     = tR;
        }

        std::swap(seeds_cur, seeds_next);
        std::swap(t_cur, t_next);
    }

    for (int j = 0; j < n; ++j) {
        uint64_t s_val = _mm_extract_epi64(seeds_cur[j], 0);
        int64_t result = sign * (s_val + key.payload * t_cur[j]);
        out[j] = (uint64_t)result & m;
    }
}

// ============================================================================
// DPF Full-Domain Eval: VAES-512 variants
// ============================================================================

// ---- VAES-512 Basic: batch 4 parents (1 zmm) per iteration ----
void eval_full_domain_dpf_vaes(int party, const MiniDPFKey& key, uint64_t* out, int n) {
    int bin = key.bin;
    assert(n == (1 << bin));
    static const block notOneBlock = toBlock(~0ULL, ~1ULL);
    int64_t sign = (party == SERVER1) ? -1 : 1;
    uint64_t m = mask_of(key.bout);

    std::vector<block> seeds_cur(n), seeds_next(n);
    std::vector<u8> t_cur(n), t_next(n);
    seeds_cur[0] = key.s0;
    t_cur[0] = party;

    const __m512i ZeroBlock_zmm = _mm512_broadcast_i64x2(ZeroBlock);
    const __m512i OneBlock_zmm  = _mm512_broadcast_i64x2(OneBlock);
    const __m512i notOneBlock_zmm = _mm512_broadcast_i64x2(notOneBlock);

    for (int level = 0; level < bin; ++level) {
        int nodes = 1 << level;
        int tcw_bit_L = (key.tLcw >> (bin - 1 - level)) & 1;
        int tcw_bit_R = (key.tRcw >> (bin - 1 - level)) & 1;
        block scw = key.scw[level];
        __m512i scw_zmm = _mm512_broadcast_i32x4(scw);

        int j = 0;
        // VAES batch: 4 parents per zmm
        for (; j + 4 <= nodes; j += 4) {
            __m512i seeds = _mm512_loadu_si512(&seeds_cur[j]);
            seeds = _mm512_and_si512(seeds, notOneBlock_zmm);

            __m512i ct_left, ct_right;
            prg_fixedkey_8x(seeds, ZeroBlock_zmm, OneBlock_zmm, &ct_left, &ct_right);

            // Build correction mask: 2 bits per block (64-bit lanes), 8 lanes total
            __mmask8 corr_mask = 0;
            for (int k = 0; k < 4; ++k) {
                if (t_cur[j + k]) corr_mask |= (__mmask8)(3 << (2*k));
            }

            // Extract lsb BEFORE clearing LSB
            __mmask8 lsb_left  = _mm512_test_epi64_mask(ct_left,  _mm512_set1_epi64(1));
            __mmask8 lsb_right = _mm512_test_epi64_mask(ct_right, _mm512_set1_epi64(1));

            // Vectorized seed correction: XOR scw where parent_t == 1
            ct_left  = _mm512_mask_xor_epi64(ct_left,  corr_mask, ct_left,  scw_zmm);
            ct_right = _mm512_mask_xor_epi64(ct_right, corr_mask, ct_right, scw_zmm);

            // Clear LSB
            ct_left  = _mm512_and_si512(ct_left,  notOneBlock_zmm);
            ct_right = _mm512_and_si512(ct_right, notOneBlock_zmm);
            uint8_t tL_bits = (uint8_t)_pext_u32(_mm512_mask2int(lsb_left),  0x55);
            uint8_t tR_bits = (uint8_t)_pext_u32(_mm512_mask2int(lsb_right), 0x55);

            // Apply t-bit correction
            uint8_t corr_blocks = 0;
            for (int k = 0; k < 4; ++k) {
                if (t_cur[j + k]) corr_blocks |= (1 << k);
            }
            if (tcw_bit_L) tL_bits ^= corr_blocks;
            if (tcw_bit_R) tR_bits ^= corr_blocks;

            // Store seeds (interleaved: [l0,r0,l1,r1,...])
            alignas(64) block left[4], right[4];
            _mm512_storeu_si512(left, ct_left);
            _mm512_storeu_si512(right, ct_right);
            for (int k = 0; k < 4; ++k) {
                seeds_next[2*(j+k)]   = left[k];
                seeds_next[2*(j+k)+1] = right[k];
            }

            // Store t-bits
            for (int k = 0; k < 4; ++k) {
                t_next[2*(j+k)]   = (tL_bits >> k) & 1;
                t_next[2*(j+k)+1] = (tR_bits >> k) & 1;
            }
        }

        // Scalar tail (no-branch)
        for (; j < nodes; ++j) {
            block ss = seeds_cur[j] & notOneBlock;
            block ct[2];
            prg_fixedkey_2(ss, &ct[0], &ct[1]);
            u8 pt = t_cur[j];
            block corr = scw & zeroAndAllOne[pt];
            int tcw_corr = pt ? 1 : 0;
            block sL = (ct[0] & notOneBlock) ^ corr;
            block sR = (ct[1] & notOneBlock) ^ corr;
            u8 tL = lsb(ct[0]) ^ (tcw_corr & tcw_bit_L);
            u8 tR = lsb(ct[1]) ^ (tcw_corr & tcw_bit_R);
            seeds_next[2*j]     = sL;
            seeds_next[2*j + 1] = sR;
            t_next[2*j]         = tL;
            t_next[2*j + 1]     = tR;
        }

        std::swap(seeds_cur, seeds_next);
        std::swap(t_cur, t_next);
    }

    for (int j = 0; j < n; ++j) {
        uint64_t s_val = _mm_extract_epi64(seeds_cur[j], 0);
        int64_t result = sign * (s_val + key.payload * t_cur[j]);
        out[j] = (uint64_t)result & m;
    }
}

// ---- VAES-512 Interleaved: batch 8 parents (2 zmm), 4 VAES streams interleaved ----
void eval_full_domain_dpf_vaes_interleaved(int party, const MiniDPFKey& key, uint64_t* out, int n) {
    int bin = key.bin;
    assert(n == (1 << bin));
    static const block notOneBlock = toBlock(~0ULL, ~1ULL);
    int64_t sign = (party == SERVER1) ? -1 : 1;
    uint64_t m = mask_of(key.bout);

    std::vector<block> seeds_cur(n), seeds_next(n);
    std::vector<u8> t_cur(n), t_next(n);
    seeds_cur[0] = key.s0;
    t_cur[0] = party;

    const __m512i OneBlock_zmm  = _mm512_broadcast_i64x2(OneBlock);
    const __m512i notOneBlock_zmm = _mm512_broadcast_i64x2(notOneBlock);

    for (int level = 0; level < bin; ++level) {
        int nodes = 1 << level;
        int tcw_bit_L = (key.tLcw >> (bin - 1 - level)) & 1;
        int tcw_bit_R = (key.tRcw >> (bin - 1 - level)) & 1;
        block scw = key.scw[level];

        int j = 0;
        // Interleaved VAES batch: 8 parents (2 zmm) per iteration
        for (; j + 8 <= nodes; j += 8) {
            __m512i seed_lo = _mm512_loadu_si512(&seeds_cur[j]);
            __m512i seed_hi = _mm512_loadu_si512(&seeds_cur[j + 4]);
            seed_lo = _mm512_and_si512(seed_lo, notOneBlock_zmm);
            seed_hi = _mm512_and_si512(seed_hi, notOneBlock_zmm);

            // Dual-zmm PRG: 4 independent VAES streams, fully interleaved
            __m512i x_lo_0 = seed_lo;
            __m512i x_lo_1 = _mm512_xor_si512(seed_lo, OneBlock_zmm);
            __m512i x_hi_0 = seed_hi;
            __m512i x_hi_1 = _mm512_xor_si512(seed_hi, OneBlock_zmm);

            __m512i m_lo_0 = _mm512_xor_si512(x_lo_0, g_fk_rk_zmm[0]);
            __m512i m_lo_1 = _mm512_xor_si512(x_lo_1, g_fk_rk_zmm[0]);
            __m512i m_hi_0 = _mm512_xor_si512(x_hi_0, g_fk_rk_zmm[0]);
            __m512i m_hi_1 = _mm512_xor_si512(x_hi_1, g_fk_rk_zmm[0]);

            #define ROUND(r) \
                m_lo_0 = _mm512_aesenc_epi128(m_lo_0, g_fk_rk_zmm[r]); \
                m_lo_1 = _mm512_aesenc_epi128(m_lo_1, g_fk_rk_zmm[r]); \
                m_hi_0 = _mm512_aesenc_epi128(m_hi_0, g_fk_rk_zmm[r]); \
                m_hi_1 = _mm512_aesenc_epi128(m_hi_1, g_fk_rk_zmm[r]);

            ROUND(1) ROUND(2) ROUND(3) ROUND(4) ROUND(5)
            ROUND(6) ROUND(7) ROUND(8) ROUND(9)

            #undef ROUND

            __m512i ct_lo_0 = _mm512_aesenclast_epi128(m_lo_0, g_fk_rk_zmm[10]);
            __m512i ct_lo_1 = _mm512_aesenclast_epi128(m_lo_1, g_fk_rk_zmm[10]);
            __m512i ct_hi_0 = _mm512_aesenclast_epi128(m_hi_0, g_fk_rk_zmm[10]);
            __m512i ct_hi_1 = _mm512_aesenclast_epi128(m_hi_1, g_fk_rk_zmm[10]);

            __m512i left_lo  = _mm512_xor_si512(ct_lo_0, x_lo_0);
            __m512i right_lo = _mm512_xor_si512(ct_lo_1, x_lo_1);
            __m512i left_hi  = _mm512_xor_si512(ct_hi_0, x_hi_0);
            __m512i right_hi = _mm512_xor_si512(ct_hi_1, x_hi_1);

            alignas(64) block left[8], right[8];
            _mm512_storeu_si512(left,      left_lo);
            _mm512_storeu_si512(left + 4,  left_hi);
            _mm512_storeu_si512(right,     right_lo);
            _mm512_storeu_si512(right + 4, right_hi);

            for (int k = 0; k < 8; ++k) {
                u8 pt = t_cur[j + k];
                block corr = scw & zeroAndAllOne[pt];
                int tcw_corr = pt ? 1 : 0;
                block sL = (left[k]  & notOneBlock) ^ corr;
                block sR = (right[k] & notOneBlock) ^ corr;
                u8 tL = lsb(left[k])  ^ (tcw_corr & tcw_bit_L);
                u8 tR = lsb(right[k]) ^ (tcw_corr & tcw_bit_R);
                seeds_next[2*(j+k)]   = sL;
                seeds_next[2*(j+k)+1] = sR;
                t_next[2*(j+k)]       = tL;
                t_next[2*(j+k)+1]     = tR;
            }
        }

        // Scalar tail (no-branch, handles remaining 0..7 nodes)
        for (; j < nodes; ++j) {
            block ss = seeds_cur[j] & notOneBlock;
            block ct[2];
            prg_fixedkey_2(ss, &ct[0], &ct[1]);
            u8 pt = t_cur[j];
            block corr = scw & zeroAndAllOne[pt];
            int tcw_corr = pt ? 1 : 0;
            block sL = (ct[0] & notOneBlock) ^ corr;
            block sR = (ct[1] & notOneBlock) ^ corr;
            u8 tL = lsb(ct[0]) ^ (tcw_corr & tcw_bit_L);
            u8 tR = lsb(ct[1]) ^ (tcw_corr & tcw_bit_R);
            seeds_next[2*j]     = sL;
            seeds_next[2*j + 1] = sR;
            t_next[2*j]         = tL;
            t_next[2*j + 1]     = tR;
        }

        std::swap(seeds_cur, seeds_next);
        std::swap(t_cur, t_next);
    }

    for (int j = 0; j < n; ++j) {
        uint64_t s_val = _mm_extract_epi64(seeds_cur[j], 0);
        int64_t result = sign * (s_val + key.payload * t_cur[j]);
        out[j] = (uint64_t)result & m;
    }
}

// ============================================================================
// DPF Full-Domain Eval: FAST version
//   - Merged seed+t (t stored in LSB of seed block)
//   - VAES output layout is naturally interleaved: [l0,r0,l1,r1,...]
//   - Zero temporary arrays, zero scalar correction loops
// ============================================================================
void eval_full_domain_dpf_fast(int party, const MiniDPFKey& key, uint64_t* out, int n) {
    int bin = key.bin;
    assert(n == (1 << bin));
    static const block notOneBlock = toBlock(~0ULL, ~1ULL);
    int64_t sign = (party == SERVER1) ? -1 : 1;
    uint64_t m = mask_of(key.bout);

    std::vector<block> seeds_cur(n), seeds_next(n);
    seeds_cur[0] = key.s0 | (block)_mm_set_epi64x(0, party);

    const __m512i notOneBlock_zmm = _mm512_broadcast_i64x2(notOneBlock);
    const __m512i xor_mask = _mm512_set_epi64(0, 1, 0, 0, 0, 1, 0, 0);
    const __m512i dup_idx0 = _mm512_set_epi64(3, 2, 3, 2, 1, 0, 1, 0);
    const __m512i dup_idx1 = _mm512_set_epi64(7, 6, 7, 6, 5, 4, 5, 4);

    for (int level = 0; level < bin; ++level) {
        int nodes = 1 << level;
        int tcw_bit_L = (key.tLcw >> (bin - 1 - level)) & 1;
        int tcw_bit_R = (key.tRcw >> (bin - 1 - level)) & 1;
        block scw = key.scw[level];
        __m512i scw_zmm = _mm512_broadcast_i32x4(scw);

        int j = 0;
        for (; j + 4 <= nodes; j += 4) {
            __m512i seeds = _mm512_loadu_si512(&seeds_cur[j]);
            seeds = _mm512_and_si512(seeds, notOneBlock_zmm);

            uint8_t corr_blocks = 0;
            for (int k = 0; k < 4; ++k) {
                if (lsb(seeds_cur[j + k])) corr_blocks |= (1 << k);
            }
            __mmask8 corr_mask0 = 0;
            for (int k = 0; k < 2; ++k) {
                if (corr_blocks & (1 << k)) corr_mask0 |= (__mmask8)(3 << (2 * k));
            }
            __mmask8 corr_mask1 = 0;
            for (int k = 2; k < 4; ++k) {
                if (corr_blocks & (1 << k)) corr_mask1 |= (__mmask8)(3 << (2 * (k - 2)));
            }

            __m512i seeds_dup0 = _mm512_permutexvar_epi64(dup_idx0, seeds);
            __m512i seeds_dup1 = _mm512_permutexvar_epi64(dup_idx1, seeds);
            __m512i input0 = _mm512_xor_si512(seeds_dup0, xor_mask);
            __m512i input1 = _mm512_xor_si512(seeds_dup1, xor_mask);

            __m512i x0 = input0;
            __m512i x1 = input1;
            __m512i m0 = _mm512_xor_si512(x0, g_fk_rk_zmm[0]);
            __m512i m1 = _mm512_xor_si512(x1, g_fk_rk_zmm[0]);
            m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[1]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[1]);
            m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[2]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[2]);
            m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[3]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[3]);
            m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[4]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[4]);
            m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[5]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[5]);
            m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[6]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[6]);
            m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[7]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[7]);
            m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[8]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[8]);
            m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[9]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[9]);
            __m512i ct0 = _mm512_aesenclast_epi128(m0, g_fk_rk_zmm[10]);
            __m512i ct1 = _mm512_aesenclast_epi128(m1, g_fk_rk_zmm[10]);
            __m512i output0 = _mm512_xor_si512(ct0, x0);
            __m512i output1 = _mm512_xor_si512(ct1, x1);

            output0 = _mm512_mask_xor_epi64(output0, corr_mask0, output0, scw_zmm);
            output1 = _mm512_mask_xor_epi64(output1, corr_mask1, output1, scw_zmm);

            output0 = _mm512_and_si512(output0, notOneBlock_zmm);
            output1 = _mm512_and_si512(output1, notOneBlock_zmm);

            __mmask8 lsb0 = _mm512_test_epi64_mask(output0, _mm512_set1_epi64(1));
            __mmask8 lsb1 = _mm512_test_epi64_mask(output1, _mm512_set1_epi64(1));
            uint8_t t_bits0 = (uint8_t)_pext_u32(_mm512_mask2int(lsb0), 0x55);
            uint8_t t_bits1 = (uint8_t)_pext_u32(_mm512_mask2int(lsb1), 0x55);

            if (corr_blocks & 1) {
                if (tcw_bit_L) t_bits0 ^= 0x1;
                if (tcw_bit_R) t_bits0 ^= 0x2;
            }
            if (corr_blocks & 2) {
                if (tcw_bit_L) t_bits0 ^= 0x4;
                if (tcw_bit_R) t_bits0 ^= 0x8;
            }
            if (corr_blocks & 4) {
                if (tcw_bit_L) t_bits1 ^= 0x1;
                if (tcw_bit_R) t_bits1 ^= 0x2;
            }
            if (corr_blocks & 8) {
                if (tcw_bit_L) t_bits1 ^= 0x4;
                if (tcw_bit_R) t_bits1 ^= 0x8;
            }

            __m512i t_zmm0 = _mm512_set_epi64(
                0, (t_bits0 >> 3) & 1,
                0, (t_bits0 >> 2) & 1,
                0, (t_bits0 >> 1) & 1,
                0, t_bits0 & 1
            );
            __m512i t_zmm1 = _mm512_set_epi64(
                0, (t_bits1 >> 3) & 1,
                0, (t_bits1 >> 2) & 1,
                0, (t_bits1 >> 1) & 1,
                0, t_bits1 & 1
            );
            output0 = _mm512_or_si512(output0, t_zmm0);
            output1 = _mm512_or_si512(output1, t_zmm1);

            _mm512_storeu_si512(&seeds_next[2 * j], output0);
            _mm512_storeu_si512(&seeds_next[2 * j + 4], output1);
        }

        for (; j < nodes; ++j) {
            block s = seeds_cur[j];
            u8 t = lsb(s);
            block ss = s & notOneBlock;
            block ct[2];
            prg_fixedkey_2(ss, &ct[0], &ct[1]);
            block corr = scw & zeroAndAllOne[t];
            int tcw_corr = t ? 1 : 0;
            block sL = (ct[0] & notOneBlock) ^ corr;
            block sR = (ct[1] & notOneBlock) ^ corr;
            u8 tL = lsb(ct[0]) ^ (tcw_corr & tcw_bit_L);
            u8 tR = lsb(ct[1]) ^ (tcw_corr & tcw_bit_R);
            seeds_next[2 * j]     = sL | (block)_mm_set_epi64x(0, tL);
            seeds_next[2 * j + 1] = sR | (block)_mm_set_epi64x(0, tR);
        }

        std::swap(seeds_cur, seeds_next);
    }

    for (int j = 0; j < n; ++j) {
        block s = seeds_cur[j];
        u8 t = lsb(s);
        uint64_t s_val = _mm_extract_epi64(s & notOneBlock, 0);
        int64_t result = sign * (s_val + key.payload * t);
        out[j] = (uint64_t)result & m;
    }
}

// ---- VAES-FAST + OpenMP ----
void eval_full_domain_dpf_fast_omp(int party, const MiniDPFKey& key, uint64_t* out, int n) {
    int bin = key.bin;
    assert(n == (1 << bin));
    static const block notOneBlock = toBlock(~0ULL, ~1ULL);
    int64_t sign = (party == SERVER1) ? -1 : 1;
    uint64_t m = mask_of(key.bout);

    std::vector<block> seeds_cur(n), seeds_next(n);
    seeds_cur[0] = key.s0 | (block)_mm_set_epi64x(0, party);

    const __m512i notOneBlock_zmm = _mm512_broadcast_i64x2(notOneBlock);
    const __m512i xor_mask = _mm512_set_epi64(0, 1, 0, 0, 0, 1, 0, 0);
    const __m512i dup_idx0 = _mm512_set_epi64(3, 2, 3, 2, 1, 0, 1, 0);
    const __m512i dup_idx1 = _mm512_set_epi64(7, 6, 7, 6, 5, 4, 5, 4);

    for (int level = 0; level < bin; ++level) {
        int nodes = 1 << level;
        int tcw_bit_L = (key.tLcw >> (bin - 1 - level)) & 1;
        int tcw_bit_R = (key.tRcw >> (bin - 1 - level)) & 1;
        block scw = key.scw[level];
        __m512i scw_zmm = _mm512_broadcast_i32x4(scw);

        // Small levels: serial to avoid thread overhead
        int threshold = 128;
        if (nodes < threshold) {
            int j = 0;
            for (; j + 4 <= nodes; j += 4) {
                __m512i seeds = _mm512_loadu_si512(&seeds_cur[j]);
                seeds = _mm512_and_si512(seeds, notOneBlock_zmm);
                uint8_t corr_blocks = 0;
                for (int k = 0; k < 4; ++k) if (lsb(seeds_cur[j + k])) corr_blocks |= (1 << k);
                __mmask8 corr_mask0 = 0;
                for (int k = 0; k < 2; ++k) if (corr_blocks & (1 << k)) corr_mask0 |= (__mmask8)(3 << (2 * k));
                __mmask8 corr_mask1 = 0;
                for (int k = 2; k < 4; ++k) if (corr_blocks & (1 << k)) corr_mask1 |= (__mmask8)(3 << (2 * (k - 2)));

                __m512i seeds_dup0 = _mm512_permutexvar_epi64(dup_idx0, seeds);
                __m512i seeds_dup1 = _mm512_permutexvar_epi64(dup_idx1, seeds);
                __m512i input0 = _mm512_xor_si512(seeds_dup0, xor_mask);
                __m512i input1 = _mm512_xor_si512(seeds_dup1, xor_mask);

                __m512i x0 = input0, x1 = input1;
                __m512i m0 = _mm512_xor_si512(x0, g_fk_rk_zmm[0]);
                __m512i m1 = _mm512_xor_si512(x1, g_fk_rk_zmm[0]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[1]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[1]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[2]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[2]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[3]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[3]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[4]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[4]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[5]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[5]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[6]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[6]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[7]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[7]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[8]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[8]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[9]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[9]);
                __m512i ct0 = _mm512_aesenclast_epi128(m0, g_fk_rk_zmm[10]);
                __m512i ct1 = _mm512_aesenclast_epi128(m1, g_fk_rk_zmm[10]);
                __m512i output0 = _mm512_xor_si512(ct0, x0);
                __m512i output1 = _mm512_xor_si512(ct1, x1);

                output0 = _mm512_mask_xor_epi64(output0, corr_mask0, output0, scw_zmm);
                output1 = _mm512_mask_xor_epi64(output1, corr_mask1, output1, scw_zmm);
                output0 = _mm512_and_si512(output0, notOneBlock_zmm);
                output1 = _mm512_and_si512(output1, notOneBlock_zmm);

                __mmask8 lsb0 = _mm512_test_epi64_mask(output0, _mm512_set1_epi64(1));
                __mmask8 lsb1 = _mm512_test_epi64_mask(output1, _mm512_set1_epi64(1));
                uint8_t t_bits0 = (uint8_t)_pext_u32(_mm512_mask2int(lsb0), 0x55);
                uint8_t t_bits1 = (uint8_t)_pext_u32(_mm512_mask2int(lsb1), 0x55);
                if (corr_blocks & 1) { if (tcw_bit_L) t_bits0 ^= 0x1; if (tcw_bit_R) t_bits0 ^= 0x2; }
                if (corr_blocks & 2) { if (tcw_bit_L) t_bits0 ^= 0x4; if (tcw_bit_R) t_bits0 ^= 0x8; }
                if (corr_blocks & 4) { if (tcw_bit_L) t_bits1 ^= 0x1; if (tcw_bit_R) t_bits1 ^= 0x2; }
                if (corr_blocks & 8) { if (tcw_bit_L) t_bits1 ^= 0x4; if (tcw_bit_R) t_bits1 ^= 0x8; }

                __m512i t_zmm0 = _mm512_set_epi64(0,(t_bits0>>3)&1,0,(t_bits0>>2)&1,0,(t_bits0>>1)&1,0,t_bits0&1);
                __m512i t_zmm1 = _mm512_set_epi64(0,(t_bits1>>3)&1,0,(t_bits1>>2)&1,0,(t_bits1>>1)&1,0,t_bits1&1);
                output0 = _mm512_or_si512(output0, t_zmm0);
                output1 = _mm512_or_si512(output1, t_zmm1);
                _mm512_storeu_si512(&seeds_next[2*j], output0);
                _mm512_storeu_si512(&seeds_next[2*j+4], output1);
            }
            for (; j < nodes; ++j) {
                block s = seeds_cur[j]; u8 t = lsb(s);
                block ss = s & notOneBlock;
                block ct[2]; prg_fixedkey_2(ss, &ct[0], &ct[1]);
                block corr = scw & zeroAndAllOne[t];
                int tcw_corr = t ? 1 : 0;
                block sL = (ct[0] & notOneBlock) ^ corr;
                block sR = (ct[1] & notOneBlock) ^ corr;
                u8 tL = lsb(ct[0]) ^ (tcw_corr & tcw_bit_L);
                u8 tR = lsb(ct[1]) ^ (tcw_corr & tcw_bit_R);
                seeds_next[2*j]     = sL | (block)_mm_set_epi64x(0, tL);
                seeds_next[2*j + 1] = sR | (block)_mm_set_epi64x(0, tR);
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (int j = 0; j < nodes; j += 4) {
                // Same VAES-FAST body but operate on block-aligned chunks
                int end = std::min(j + 4, nodes);
                if (end - j < 4) {
                    // Scalar tail for non-aligned end (should not happen with power-of-2 nodes)
                    for (int jj = j; jj < end; ++jj) {
                        block s = seeds_cur[jj]; u8 t = lsb(s);
                        block ss = s & notOneBlock;
                        block ct[2]; prg_fixedkey_2(ss, &ct[0], &ct[1]);
                        block corr = scw & zeroAndAllOne[t];
                        int tcw_corr = t ? 1 : 0;
                        block sL = (ct[0] & notOneBlock) ^ corr;
                        block sR = (ct[1] & notOneBlock) ^ corr;
                        u8 tL = lsb(ct[0]) ^ (tcw_corr & tcw_bit_L);
                        u8 tR = lsb(ct[1]) ^ (tcw_corr & tcw_bit_R);
                        seeds_next[2*jj]     = sL | (block)_mm_set_epi64x(0, tL);
                        seeds_next[2*jj + 1] = sR | (block)_mm_set_epi64x(0, tR);
                    }
                    continue;
                }

                __m512i seeds = _mm512_loadu_si512(&seeds_cur[j]);
                seeds = _mm512_and_si512(seeds, notOneBlock_zmm);
                uint8_t corr_blocks = 0;
                for (int k = 0; k < 4; ++k) if (lsb(seeds_cur[j + k])) corr_blocks |= (1 << k);
                __mmask8 corr_mask0 = 0;
                for (int k = 0; k < 2; ++k) if (corr_blocks & (1 << k)) corr_mask0 |= (__mmask8)(3 << (2 * k));
                __mmask8 corr_mask1 = 0;
                for (int k = 2; k < 4; ++k) if (corr_blocks & (1 << k)) corr_mask1 |= (__mmask8)(3 << (2 * (k - 2)));

                __m512i seeds_dup0 = _mm512_permutexvar_epi64(dup_idx0, seeds);
                __m512i seeds_dup1 = _mm512_permutexvar_epi64(dup_idx1, seeds);
                __m512i input0 = _mm512_xor_si512(seeds_dup0, xor_mask);
                __m512i input1 = _mm512_xor_si512(seeds_dup1, xor_mask);

                __m512i x0 = input0, x1 = input1;
                __m512i m0 = _mm512_xor_si512(x0, g_fk_rk_zmm[0]);
                __m512i m1 = _mm512_xor_si512(x1, g_fk_rk_zmm[0]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[1]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[1]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[2]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[2]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[3]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[3]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[4]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[4]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[5]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[5]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[6]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[6]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[7]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[7]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[8]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[8]);
                m0 = _mm512_aesenc_epi128(m0, g_fk_rk_zmm[9]);  m1 = _mm512_aesenc_epi128(m1, g_fk_rk_zmm[9]);
                __m512i ct0 = _mm512_aesenclast_epi128(m0, g_fk_rk_zmm[10]);
                __m512i ct1 = _mm512_aesenclast_epi128(m1, g_fk_rk_zmm[10]);
                __m512i output0 = _mm512_xor_si512(ct0, x0);
                __m512i output1 = _mm512_xor_si512(ct1, x1);

                output0 = _mm512_mask_xor_epi64(output0, corr_mask0, output0, scw_zmm);
                output1 = _mm512_mask_xor_epi64(output1, corr_mask1, output1, scw_zmm);
                output0 = _mm512_and_si512(output0, notOneBlock_zmm);
                output1 = _mm512_and_si512(output1, notOneBlock_zmm);

                __mmask8 lsb0 = _mm512_test_epi64_mask(output0, _mm512_set1_epi64(1));
                __mmask8 lsb1 = _mm512_test_epi64_mask(output1, _mm512_set1_epi64(1));
                uint8_t t_bits0 = (uint8_t)_pext_u32(_mm512_mask2int(lsb0), 0x55);
                uint8_t t_bits1 = (uint8_t)_pext_u32(_mm512_mask2int(lsb1), 0x55);
                if (corr_blocks & 1) { if (tcw_bit_L) t_bits0 ^= 0x1; if (tcw_bit_R) t_bits0 ^= 0x2; }
                if (corr_blocks & 2) { if (tcw_bit_L) t_bits0 ^= 0x4; if (tcw_bit_R) t_bits0 ^= 0x8; }
                if (corr_blocks & 4) { if (tcw_bit_L) t_bits1 ^= 0x1; if (tcw_bit_R) t_bits1 ^= 0x2; }
                if (corr_blocks & 8) { if (tcw_bit_L) t_bits1 ^= 0x4; if (tcw_bit_R) t_bits1 ^= 0x8; }

                __m512i t_zmm0 = _mm512_set_epi64(0,(t_bits0>>3)&1,0,(t_bits0>>2)&1,0,(t_bits0>>1)&1,0,t_bits0&1);
                __m512i t_zmm1 = _mm512_set_epi64(0,(t_bits1>>3)&1,0,(t_bits1>>2)&1,0,(t_bits1>>1)&1,0,t_bits1&1);
                output0 = _mm512_or_si512(output0, t_zmm0);
                output1 = _mm512_or_si512(output1, t_zmm1);
                _mm512_storeu_si512(&seeds_next[2*j], output0);
                _mm512_storeu_si512(&seeds_next[2*j+4], output1);
            }
        }

        std::swap(seeds_cur, seeds_next);
    }

    for (int j = 0; j < n; ++j) {
        block s = seeds_cur[j];
        u8 t = lsb(s);
        uint64_t s_val = _mm_extract_epi64(s & notOneBlock, 0);
        int64_t result = sign * (s_val + key.payload * t);
        out[j] = (uint64_t)result & m;
    }
}

// ---- AESNI-only version (no VAES-512) ----
// Batch 4 parents -> 8 children via 8 parallel AESNI streams
void eval_full_domain_dpf_aesni(int party, const MiniDPFKey& key, uint64_t* out, int n) {
    int bin = key.bin;
    assert(n == (1 << bin));
    static const block notOneBlock = toBlock(~0ULL, ~1ULL);
    int64_t sign = (party == SERVER1) ? -1 : 1;
    uint64_t m = mask_of(key.bout);

    std::vector<block> seeds_cur(n), seeds_next(n);
    seeds_cur[0] = key.s0 | (block)_mm_set_epi64x(0, party);

    const __m128i notOneBlock_xmm = _mm_set_epi64x(~0ULL, ~1ULL);
    const __m128i one_xmm = _mm_set_epi64x(0, 1);

    for (int level = 0; level < bin; ++level) {
        int nodes = 1 << level;
        int tcw_bit_L = (key.tLcw >> (bin - 1 - level)) & 1;
        int tcw_bit_R = (key.tRcw >> (bin - 1 - level)) & 1;
        block scw = key.scw[level];
        __m128i scw_xmm = scw;

        int j = 0;
        for (; j + 4 <= nodes; j += 4) {
            // Load 4 parents
            __m128i s0 = _mm_loadu_si128((__m128i*)&seeds_cur[j]);
            __m128i s1 = _mm_loadu_si128((__m128i*)&seeds_cur[j + 1]);
            __m128i s2 = _mm_loadu_si128((__m128i*)&seeds_cur[j + 2]);
            __m128i s3 = _mm_loadu_si128((__m128i*)&seeds_cur[j + 3]);

            // Extract t-bits (LSB of low 64-bit)
            int corr_blocks = 0;
            corr_blocks |= (_mm_cvtsi128_si64(s0) & 1) << 0;
            corr_blocks |= (_mm_cvtsi128_si64(s1) & 1) << 1;
            corr_blocks |= (_mm_cvtsi128_si64(s2) & 1) << 2;
            corr_blocks |= (_mm_cvtsi128_si64(s3) & 1) << 3;

            // Clear LSB for PRG
            s0 = _mm_and_si128(s0, notOneBlock_xmm);
            s1 = _mm_and_si128(s1, notOneBlock_xmm);
            s2 = _mm_and_si128(s2, notOneBlock_xmm);
            s3 = _mm_and_si128(s3, notOneBlock_xmm);

            // Prepare 8 PRG inputs: [s0, s0^1, s1, s1^1, s2, s2^1, s3, s3^1]
            __m128i pt0 = s0;
            __m128i pt1 = _mm_xor_si128(s0, one_xmm);
            __m128i pt2 = s1;
            __m128i pt3 = _mm_xor_si128(s1, one_xmm);
            __m128i pt4 = s2;
            __m128i pt5 = _mm_xor_si128(s2, one_xmm);
            __m128i pt6 = s3;
            __m128i pt7 = _mm_xor_si128(s3, one_xmm);

            // Round 0 XOR + save originals for MMO
            __m128i in0 = _mm_xor_si128(pt0, g_fk_rk[0]);
            __m128i in1 = _mm_xor_si128(pt1, g_fk_rk[0]);
            __m128i in2 = _mm_xor_si128(pt2, g_fk_rk[0]);
            __m128i in3 = _mm_xor_si128(pt3, g_fk_rk[0]);
            __m128i in4 = _mm_xor_si128(pt4, g_fk_rk[0]);
            __m128i in5 = _mm_xor_si128(pt5, g_fk_rk[0]);
            __m128i in6 = _mm_xor_si128(pt6, g_fk_rk[0]);
            __m128i in7 = _mm_xor_si128(pt7, g_fk_rk[0]);

            // 9 rounds of AESENC
            #define AESNI_R(r) \
                in0 = _mm_aesenc_si128(in0, g_fk_rk[r]); \
                in1 = _mm_aesenc_si128(in1, g_fk_rk[r]); \
                in2 = _mm_aesenc_si128(in2, g_fk_rk[r]); \
                in3 = _mm_aesenc_si128(in3, g_fk_rk[r]); \
                in4 = _mm_aesenc_si128(in4, g_fk_rk[r]); \
                in5 = _mm_aesenc_si128(in5, g_fk_rk[r]); \
                in6 = _mm_aesenc_si128(in6, g_fk_rk[r]); \
                in7 = _mm_aesenc_si128(in7, g_fk_rk[r]);

            AESNI_R(1) AESNI_R(2) AESNI_R(3) AESNI_R(4) AESNI_R(5)
            AESNI_R(6) AESNI_R(7) AESNI_R(8) AESNI_R(9)
            #undef AESNI_R

            // Final round + MMO
            in0 = _mm_xor_si128(_mm_aesenclast_si128(in0, g_fk_rk[10]), pt0);
            in1 = _mm_xor_si128(_mm_aesenclast_si128(in1, g_fk_rk[10]), pt1);
            in2 = _mm_xor_si128(_mm_aesenclast_si128(in2, g_fk_rk[10]), pt2);
            in3 = _mm_xor_si128(_mm_aesenclast_si128(in3, g_fk_rk[10]), pt3);
            in4 = _mm_xor_si128(_mm_aesenclast_si128(in4, g_fk_rk[10]), pt4);
            in5 = _mm_xor_si128(_mm_aesenclast_si128(in5, g_fk_rk[10]), pt5);
            in6 = _mm_xor_si128(_mm_aesenclast_si128(in6, g_fk_rk[10]), pt6);
            in7 = _mm_xor_si128(_mm_aesenclast_si128(in7, g_fk_rk[10]), pt7);

            // Seed correction
            if (corr_blocks & 1) { in0 = _mm_xor_si128(in0, scw_xmm); in1 = _mm_xor_si128(in1, scw_xmm); }
            if (corr_blocks & 2) { in2 = _mm_xor_si128(in2, scw_xmm); in3 = _mm_xor_si128(in3, scw_xmm); }
            if (corr_blocks & 4) { in4 = _mm_xor_si128(in4, scw_xmm); in5 = _mm_xor_si128(in5, scw_xmm); }
            if (corr_blocks & 8) { in6 = _mm_xor_si128(in6, scw_xmm); in7 = _mm_xor_si128(in7, scw_xmm); }

            // Extract new t-bits
            int t_bits = 0;
            t_bits |= (_mm_cvtsi128_si64(in0) & 1) << 0;
            t_bits |= (_mm_cvtsi128_si64(in1) & 1) << 1;
            t_bits |= (_mm_cvtsi128_si64(in2) & 1) << 2;
            t_bits |= (_mm_cvtsi128_si64(in3) & 1) << 3;
            t_bits |= (_mm_cvtsi128_si64(in4) & 1) << 4;
            t_bits |= (_mm_cvtsi128_si64(in5) & 1) << 5;
            t_bits |= (_mm_cvtsi128_si64(in6) & 1) << 6;
            t_bits |= (_mm_cvtsi128_si64(in7) & 1) << 7;

            // T-bit correction
            if (corr_blocks & 1) { if (tcw_bit_L) t_bits ^= 0x01; if (tcw_bit_R) t_bits ^= 0x02; }
            if (corr_blocks & 2) { if (tcw_bit_L) t_bits ^= 0x04; if (tcw_bit_R) t_bits ^= 0x08; }
            if (corr_blocks & 4) { if (tcw_bit_L) t_bits ^= 0x10; if (tcw_bit_R) t_bits ^= 0x20; }
            if (corr_blocks & 8) { if (tcw_bit_L) t_bits ^= 0x40; if (tcw_bit_R) t_bits ^= 0x80; }

            // Clear LSB and write back new t-bits
            in0 = _mm_and_si128(in0, notOneBlock_xmm);
            in1 = _mm_and_si128(in1, notOneBlock_xmm);
            in2 = _mm_and_si128(in2, notOneBlock_xmm);
            in3 = _mm_and_si128(in3, notOneBlock_xmm);
            in4 = _mm_and_si128(in4, notOneBlock_xmm);
            in5 = _mm_and_si128(in5, notOneBlock_xmm);
            in6 = _mm_and_si128(in6, notOneBlock_xmm);
            in7 = _mm_and_si128(in7, notOneBlock_xmm);

            if (t_bits & 0x01) in0 = _mm_or_si128(in0, one_xmm);
            if (t_bits & 0x02) in1 = _mm_or_si128(in1, one_xmm);
            if (t_bits & 0x04) in2 = _mm_or_si128(in2, one_xmm);
            if (t_bits & 0x08) in3 = _mm_or_si128(in3, one_xmm);
            if (t_bits & 0x10) in4 = _mm_or_si128(in4, one_xmm);
            if (t_bits & 0x20) in5 = _mm_or_si128(in5, one_xmm);
            if (t_bits & 0x40) in6 = _mm_or_si128(in6, one_xmm);
            if (t_bits & 0x80) in7 = _mm_or_si128(in7, one_xmm);

            // Store 8 children
            _mm_storeu_si128((__m128i*)&seeds_next[2 * j], in0);
            _mm_storeu_si128((__m128i*)&seeds_next[2 * j + 1], in1);
            _mm_storeu_si128((__m128i*)&seeds_next[2 * j + 2], in2);
            _mm_storeu_si128((__m128i*)&seeds_next[2 * j + 3], in3);
            _mm_storeu_si128((__m128i*)&seeds_next[2 * j + 4], in4);
            _mm_storeu_si128((__m128i*)&seeds_next[2 * j + 5], in5);
            _mm_storeu_si128((__m128i*)&seeds_next[2 * j + 6], in6);
            _mm_storeu_si128((__m128i*)&seeds_next[2 * j + 7], in7);
        }

        // Scalar tail
        for (; j < nodes; ++j) {
            block s = seeds_cur[j];
            u8 t = lsb(s);
            block ss = s & notOneBlock;
            block ct[2];
            prg_fixedkey_2(ss, &ct[0], &ct[1]);
            block corr = scw & zeroAndAllOne[t];
            int tcw_corr = t ? 1 : 0;
            block sL = (ct[0] & notOneBlock) ^ corr;
            block sR = (ct[1] & notOneBlock) ^ corr;
            u8 tL = lsb(ct[0]) ^ (tcw_corr & tcw_bit_L);
            u8 tR = lsb(ct[1]) ^ (tcw_corr & tcw_bit_R);
            seeds_next[2 * j]     = sL | (block)_mm_set_epi64x(0, tL);
            seeds_next[2 * j + 1] = sR | (block)_mm_set_epi64x(0, tR);
        }

        std::swap(seeds_cur, seeds_next);
    }

    for (int j = 0; j < n; ++j) {
        block s = seeds_cur[j];
        u8 t = lsb(s);
        uint64_t s_val = _mm_extract_epi64(s & notOneBlock, 0);
        int64_t result = sign * (s_val + key.payload * t);
        out[j] = (uint64_t)result & m;
    }
}

uint64_t dot_product_dpf(int party, const MiniDPFKey& key, const uint64_t* v, int n) {
    int bin = key.bin;
    assert(n == (1 << bin));
    static const block notOneBlock = toBlock(~0ULL, ~1ULL);
    int64_t sign = (party == SERVER1) ? -1 : 1;
    uint64_t m = mask_of(key.bout);

    vector<block> seeds_cur(n), seeds_next(n);
    vector<u8> t_cur(n), t_next(n);
    seeds_cur[0] = key.s0;
    t_cur[0] = party;

    for (int level = 0; level < bin; ++level) {
        int nodes_at_level = 1 << level;
        for (int j = 0; j < nodes_at_level; ++j) {
            block parent_seed = seeds_cur[j];
            u8 parent_t = t_cur[j];
            block ss = parent_seed & notOneBlock;

            block ct[2];
            prg_fixedkey_2(ss, &ct[0], &ct[1]);

            for (int b = 0; b < 2; ++b) {
                block s = ct[b] & notOneBlock;
                u8 t = lsb(ct[b]);
                if (parent_t) {
                    s = s ^ key.scw[level];
                    t = t ^ ((key.tcw[b] >> (bin - 1 - level)) & 1);
                }
                seeds_next[2*j + b] = s;
                t_next[2*j + b] = t;
            }
        }
        swap(seeds_cur, seeds_next);
        swap(t_cur, t_next);
    }

    __uint128_t sum = 0;
    for (int j = 0; j < n; ++j) {
        uint64_t s_val = _mm_extract_epi64(seeds_cur[j], 0);
        int64_t share = sign * (s_val + key.payload * t_cur[j]);
        uint64_t dpf_val = (uint64_t)share & m;
        sum += (__uint128_t)v[j] * dpf_val;
    }
    return (uint64_t)(sum & m);
}

// ============================================================================
// Secure Rank Core
// ============================================================================
void secure_rank_core(
    int party,
    int vn,
    int Bin,
    int Bout,
    const MiniScmpKey* keys,
    uint64_t* rank_shares,
    const uint64_t* tilde
) {
    int total = vn * (vn - 1);
    int batches = total / 16;
    for (int i = 0; i < vn; ++i) rank_shares[i] = 0;
    for (int b = 0; b < batches; ++b) {
        alignas(64) uint64_t out16[16];
        alignas(64) uint64_t xs[16], ys[16];
        for (int k = 0; k < 16; ++k) {
            int p = b * 16 + k;
            int i_idx = p / (vn - 1);
            int j_idx = p % (vn - 1);
            if (j_idx >= i_idx) j_idx++;
            xs[k] = tilde[i_idx];
            ys[k] = tilde[j_idx];
        }
        const MiniScmpKey* batch_keys[16];
        for (int k = 0; k < 16; ++k) batch_keys[k] = &keys[b * 16 + k];
        eval_batch16_scmp_fullev_zmm_interleaved(party, batch_keys, xs, ys, out16);
        for (int k = 0; k < 16; ++k) {
            int p = b * 16 + k;
            int i_idx = p / (vn - 1);
            rank_shares[i_idx] = (rank_shares[i_idx] + out16[k]) & mask_of(Bout);
        }
    }
    for (int p = batches * 16; p < total; ++p) {
        int i_idx = p / (vn - 1);
        int j_idx = p % (vn - 1);
        if (j_idx >= i_idx) j_idx++;
        uint64_t out = eval_mini_scmp(party, keys[p], tilde[i_idx], tilde[j_idx]);
        rank_shares[i_idx] = (rank_shares[i_idx] + out) & mask_of(Bout);
    }
}

// ============================================================================
// Multi-threaded Rank Core (OpenMP) — Pre-interleaved keys to avoid alloc overhead
// ============================================================================
void secure_rank_core_mt(
    int party,
    int vn,
    int Bin,
    int Bout,
    const MiniScmpKey* keys,
    uint64_t* rank_shares,
    const uint64_t* tilde,
    int n_threads
) {
    int total = vn * (vn - 1);
    int batches = total / 16;

    // Step 0: Pre-interleave all DCF keys into InterleavedDCFKey16 (multi-threaded memcpy)
    vector<InterleavedDCFKey16> iks(batches);
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int b = 0; b < batches; ++b) {
        const MiniDCFKey* dcf_keys[16];
        for (int k = 0; k < 16; ++k) {
            int p = b * 16 + k;
            dcf_keys[k] = &keys[p].dualDcf.dcf;
        }
        interleave_dcf_keys_16(dcf_keys, &iks[b]);
    }

    // Step 1: Parallel batch evaluation (write to temp buffer, no conflicts, no heap alloc)
    vector<uint64_t> batch_out(batches * 16);
    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for schedule(static, 64)
        for (int b = 0; b < batches; ++b) {
        const InterleavedDCFKey16& ik = iks[b];
        alignas(64) uint64_t z_idxs[16];
        alignas(64) uint64_t out16[16];

        // SCMP preprocessing: compute z_idx for each of the 16 pairs
        for (int k = 0; k < 16; ++k) {
            int p = b * 16 + k;
            int i_idx = p / (vn - 1);
            int j_idx = p % (vn - 1);
            if (j_idx >= i_idx) j_idx++;
            uint64_t z = (tilde[i_idx] - tilde[j_idx]) & mask_of(keys[p].Bin);
            uint8_t z_msb = (z >> (keys[p].Bin - 1)) & 1;
            uint64_t z_n_1 = (z - ((uint64_t)z_msb << (keys[p].Bin - 1))) & mask_of(keys[p].Bin);
            z_idxs[k] = (((1ULL << (keys[p].Bin - 1)) - z_n_1 - 1) & mask_of(keys[p].Bin - 1));
        }

        // DCF eval using pre-interleaved key (no dynamic allocation)
        eval_batch16_dcf_fullev_zmm_interleaved_16(party, ik, z_idxs, out16);

        // SCMP postprocessing: apply correction and rb mask
        for (int k = 0; k < 16; ++k) {
            int p = b * 16 + k;
            int i_idx = p / (vn - 1);
            int j_idx = p % (vn - 1);
            if (j_idx >= i_idx) j_idx++;
            uint64_t z = (tilde[i_idx] - tilde[j_idx]) & mask_of(keys[p].Bin);
            uint8_t z_msb = (z >> (keys[p].Bin - 1)) & 1;
            uint64_t result = (uint64_t)party - ((uint64_t)party * z_msb + out16[k] - 2ULL * z_msb * out16[k]);
            batch_out[b * 16 + k] = (result + (uint64_t)keys[p].rb) & mask_of(keys[p].Bout);
        }
    }
    }

    // Step 2: Sequential reduction (fast, just additions)
    for (int i = 0; i < vn; ++i) rank_shares[i] = 0;
    for (int b = 0; b < batches; ++b) {
        for (int k = 0; k < 16; ++k) {
            int p = b * 16 + k;
            int i_idx = p / (vn - 1);
            rank_shares[i_idx] = (rank_shares[i_idx] + batch_out[b * 16 + k]) & mask_of(Bout);
        }
    }

    // Step 3: Tail scalar evaluation (single-threaded, small)
    for (int p = batches * 16; p < total; ++p) {
        int i_idx = p / (vn - 1);
        int j_idx = p % (vn - 1);
        if (j_idx >= i_idx) j_idx++;
        uint64_t out = eval_mini_scmp(party, keys[p], tilde[i_idx], tilde[j_idx]);
        rank_shares[i_idx] = (rank_shares[i_idx] + out) & mask_of(Bout);
    }
}

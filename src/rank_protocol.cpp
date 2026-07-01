#include "rank_protocol.h"
#include <cstdint>
#include <cstring>
#include <random>
#include <algorithm>
#include <chrono>
#include <omp.h>

// Global buffer for local simulation of "reveal tilde" communication
// In real deployment, this step uses send/recv between parties.
alignas(64) uint64_t g_tilde_local[2][256];  // [party][i], max vn=256

// ============================================================================
// Secure Rank functions
// ============================================================================

double rank_offline_keygen(
    int vn,
    int Bin,
    int Bout,
    uint64_t* input_masks,
    MiniScmpKey* keys0,
    MiniScmpKey* keys1,
    uint64_t* rout_vec,
    RankChannel* channel0,
    RankChannel* channel1,
    double* out_comm_time_ms
) {
    for (int i = 0; i < vn; ++i) {
        input_masks[i] = (((uint64_t)rand() << 32) | rand()) & mask_of(Bin);
    }
    auto t0 = chrono::high_resolution_clock::now();
    int idx = 0;
    for (int i = 0; i < vn; ++i) {
        for (int j = 0; j < vn; ++j) {
            if (i == j) continue;
            uint64_t rout = ((uint64_t)rand() << 32) | rand();
            auto [k0, k1] = keygen_scmp_fixedkey(Bin, Bout, input_masks[i], input_masks[j], rout);
            keys0[idx] = std::move(k0);
            keys1[idx] = std::move(k1);
            rout_vec[idx] = rout & mask_of(Bout);
            idx++;
        }
    }
    auto t1 = chrono::high_resolution_clock::now();
    double keygen_ms = chrono::duration<double, milli>(t1 - t0).count();

    // Communication: send keys to parties
    if (out_comm_time_ms) *out_comm_time_ms = 0.0;
    if (channel0 || channel1) {
        auto t_comm0 = chrono::high_resolution_clock::now();
        if (channel0) channel0->send_scmp_keys(keys0, vn * (vn - 1));
        if (channel1) channel1->send_scmp_keys(keys1, vn * (vn - 1));
        auto t_comm1 = chrono::high_resolution_clock::now();
        double comm_ms = chrono::duration<double, milli>(t_comm1 - t_comm0).count();
        if (out_comm_time_ms) *out_comm_time_ms = comm_ms;
    }

    return keygen_ms;
}

void secure_rank(
    int party,
    int vn,
    int Bin,
    int Bout,
    const uint64_t* input_shares,
    const uint64_t* mask_shares,
    const MiniScmpKey* keys,
    uint64_t* rank_shares,
    RankChannel* channel
) {
    uint64_t tilde_local[256];
    uint64_t tilde[256];
    for (int i = 0; i < vn; ++i) {
        tilde_local[i] = (input_shares[i] + mask_shares[i]) & mask_of(Bin);
    }
    if (channel) {
        channel->exchange_tilde(tilde_local, tilde, vn, party, mask_of(Bin));
    } else {
        for (int i = 0; i < vn; ++i) {
            g_tilde_local[party][i] = tilde_local[i];
        }
        for (int i = 0; i < vn; ++i) {
            tilde[i] = (g_tilde_local[0][i] + g_tilde_local[1][i]) & mask_of(Bin);
        }
    }
    secure_rank_core(party, vn, Bin, Bout, keys, rank_shares, tilde);
}

void reconstruct_rank(
    int vn,
    int Bout,
    const uint64_t* rank_shares0,
    const uint64_t* rank_shares1,
    const uint64_t* rout_vec,
    int* rank_out
) {
    uint64_t mask = mask_of(Bout);
    for (int i = 0; i < vn; ++i) {
        uint64_t corr = 0;
        for (int j = 0; j < vn; ++j) {
            if (i == j) continue;
            int p = i * (vn - 1) + (j < i ? j : j - 1);
            corr = (corr + (2ULL * rout_vec[p])) & mask;
        }
        uint64_t r = (rank_shares0[i] + rank_shares1[i] + mask + 1 - corr) & mask;
        rank_out[i] = (int)r;
    }
}

// ============================================================================
// Shuffle and Sort
// ============================================================================

// Generate a random permutation of [0, vn-1]
void random_permutation(int vn, int* perm) {
    for (int i = 0; i < vn; ++i) perm[i] = i;
    for (int i = vn - 1; i > 0; --i) {
        int j = rand() % (i + 1);
        swap(perm[i], perm[j]);
    }
}

// Plaintext rank for distinct values (strict <, tie-break by index)
void plaintext_rank_strict(int vn, const uint64_t* vals, int* rank_out) {
    for (int i = 0; i < vn; ++i) {
        int r = 0;
        for (int j = 0; j < vn; ++j) {
            if (i == j) continue;
            if (vals[i] > vals[j] || (vals[i] == vals[j] && i > j)) r++;
        }
        rank_out[i] = r;
    }
}

// Shuffle offline keygen:
// Generates random permutation pi, masks r, and SCMP keys for ranking shuffled values.
// The ranking compares x[pi[i]] >= x[pi[j]], which is done via SCMP on y = pi(x) + r with mask -r.
void shuffle_offline_keygen(
    int vn, int Bin, int Bout,
    int* perm,
    uint64_t* r0, uint64_t* r1,
    MiniScmpKey* keys0, MiniScmpKey* keys1,
    uint64_t* rout_vec
) {
    uint64_t mask = mask_of(Bin);
    // 1. Random permutation
    random_permutation(vn, perm);
    // 2. Random masks r = r0 + r1
    for (int i = 0; i < vn; ++i) {
        r0[i] = ((uint64_t)rand() << 32) | rand();
        r0[i] &= mask;
        r1[i] = ((uint64_t)rand() << 32) | rand();
        r1[i] &= mask;
    }
    // 3. Full masks r = r0 + r1 for SCMP keygen
    //    SCMP requires tilde = input + rin where input is the original value.
    //    Here we rank on y_public = vals[perm] + r with rin = r,
    //    so tilde - rin = vals[perm] (the original shuffled value).
    uint64_t r_full[256];
    for (int i = 0; i < vn; ++i) {
        r_full[i] = (r0[i] + r1[i]) & mask;
    }
    // 4. Generate SCMP keys for pairwise comparisons of shuffled values
    int total_pairs = vn * (vn - 1);
    int idx = 0;
    for (int i = 0; i < vn; ++i) {
        for (int j = 0; j < vn; ++j) {
            if (i == j) continue;
            uint64_t rout = ((uint64_t)rand() << 32) | rand();
            auto [k0, k1] = keygen_scmp_fixedkey(Bin, Bout, r_full[i], r_full[j], rout & mask_of(Bout));
            keys0[idx] = std::move(k0);
            keys1[idx] = std::move(k1);
            rout_vec[idx] = rout & mask_of(Bout);
            idx++;
        }
    }
}

// Multi-threaded shuffle offline keygen (parallelizes SCMP keygen)
void shuffle_offline_keygen_mt(
    int vn, int Bin, int Bout,
    int* perm,
    uint64_t* r0, uint64_t* r1,
    MiniScmpKey* keys0, MiniScmpKey* keys1,
    uint64_t* rout_vec,
    int n_threads
) {
    uint64_t mask = mask_of(Bin);
    // 1. Random permutation (single-threaded)
    random_permutation(vn, perm);
    // 2. Random masks r = r0 + r1
    for (int i = 0; i < vn; ++i) {
        r0[i] = ((uint64_t)rand() << 32) | rand();
        r0[i] &= mask;
        r1[i] = ((uint64_t)rand() << 32) | rand();
        r1[i] &= mask;
    }
    // 3. Full masks r = r0 + r1 for SCMP keygen
    uint64_t r_full[256];
    for (int i = 0; i < vn; ++i) {
        r_full[i] = (r0[i] + r1[i]) & mask;
    }
    // 4. Pre-size vectors to eliminate malloc contention in parallel keygen
    int total_pairs = vn * (vn - 1);
    for (int idx = 0; idx < total_pairs; ++idx) {
        keys0[idx].dualDcf.dcf.cw.resize(Bin);
        keys0[idx].dualDcf.dcf.v.resize(Bin);
        keys1[idx].dualDcf.dcf.cw.resize(Bin);
        keys1[idx].dualDcf.dcf.v.resize(Bin);
    }

    // 5. Generate SCMP keys in parallel (no allocations inside)
    #pragma omp parallel num_threads(n_threads)
    {
        block seed = prng.get<block>();
        PRNG rng(seed);
        #pragma omp for schedule(static)
        for (int idx = 0; idx < total_pairs; ++idx) {
            int i = idx / (vn - 1);
            int j = idx % (vn - 1);
            if (j >= i) j++; // skip diagonal
            uint64_t rout = rng.get<uint64_t>() & mask_of(Bout);
            keygen_scmp_fixedkey_prng_inplace(rng, Bin, Bout, r_full[i], r_full[j], rout, keys0[idx], keys1[idx]);
            rout_vec[idx] = rout;
        }
    }
}

// Online shuffle: parties permute their shares, add mask shares, and exchange to reveal y = pi(x) + r
void secure_shuffle_online(
    int party, int vn, int Bin,
    const uint64_t* input_shares, const int* perm,
    const uint64_t* r_share,
    uint64_t* z_shares, uint64_t* y_public,
    RankChannel* channel
) {
    uint64_t mask = mask_of(Bin);
    // 1. Permute shares: z[i] = x[perm[i]]
    for (int i = 0; i < vn; ++i) {
        z_shares[i] = input_shares[perm[i]];
    }
    // 2. Compute local masked share: local = z + r_share
    uint64_t local[256];
    for (int i = 0; i < vn; ++i) {
        local[i] = (z_shares[i] + r_share[i]) & mask;
    }
    // 3. Exchange to reconstruct public y
    if (channel) {
        channel->exchange_tilde(local, y_public, vn, party, mask);
    } else {
        for (int i = 0; i < vn; ++i) {
            g_tilde_local[party][i] = local[i];
        }
        for (int i = 0; i < vn; ++i) {
            y_public[i] = (g_tilde_local[0][i] + g_tilde_local[1][i]) & mask;
        }
    }
}

// Secure sort: shuffle + rank + route
// Input: secret-shared values. Output: secret-shared sorted values.
// The public_rank array must be reconstructed from both parties' rank shares by the caller.
void secure_sort(
    int party, int vn, int Bin, int Bout,
    const uint64_t* input_shares,
    const int* perm, const uint64_t* r_share,
    const MiniScmpKey* keys,
    uint64_t* z_shares_out, uint64_t* rank_shares_out,
    RankChannel* channel
) {
    uint64_t mask = mask_of(Bin);
    // 1. Shuffle: reveal y = pi(x) + r
    uint64_t y_public[256];
    secure_shuffle_online(party, vn, Bin, input_shares, perm, r_share, z_shares_out, y_public, channel);

    // 2. Rank on shuffled values using secure_rank:
    //    We rank on local = z + r_share, whose reconstruction is y_public = vals[perm] + r.
    //    SCMP keys are generated with rin = r, so tilde - rin = vals[perm] (original value).
    uint64_t rank_input[256];
    for (int i = 0; i < vn; ++i) {
        rank_input[i] = (z_shares_out[i] + r_share[i]) & mask;  // local = z + r_share
    }
    uint64_t rank_mask[256] = {0};  // mask is already encoded in keygen (rin = r)

    for (int i = 0; i < vn; ++i) rank_shares_out[i] = 0;
    secure_rank(party, vn, Bin, Bout, rank_input, rank_mask, keys, rank_shares_out, channel);
}

#pragma once

#include <vector>
#include <cstdint>
#include "rank_comms.h"
#include "fk_impl.h"

using namespace std;

// ============================================================================
// Offline key generation (dealer)
// ============================================================================
double rank_offline_keygen(
    int vn, int Bin, int Bout,
    uint64_t* input_masks,
    MiniScmpKey* keys0, MiniScmpKey* keys1,
    uint64_t* rout_vec,
    RankChannel* channel0 = nullptr,
    RankChannel* channel1 = nullptr,
    double* out_comm_time_ms = nullptr
);

void shuffle_offline_keygen(
    int vn, int Bin, int Bout,
    int* perm,
    uint64_t* r0, uint64_t* r1,
    MiniScmpKey* keys0, MiniScmpKey* keys1,
    uint64_t* rout_vec
);

void shuffle_offline_keygen_mt(
    int vn, int Bin, int Bout,
    int* perm,
    uint64_t* r0, uint64_t* r1,
    MiniScmpKey* keys0, MiniScmpKey* keys1,
    uint64_t* rout_vec,
    int n_threads
);

// ============================================================================
// Online protocol functions
// ============================================================================
void secure_rank(
    int party, int vn, int Bin, int Bout,
    const uint64_t* input_shares,
    const uint64_t* mask_shares,
    const MiniScmpKey* keys,
    uint64_t* rank_shares,
    RankChannel* channel = nullptr
);

void reconstruct_rank(
    int vn, int Bout,
    const uint64_t* rank_shares0,
    const uint64_t* rank_shares1,
    const uint64_t* rout_vec,
    int* rank_out
);

void secure_shuffle_online(
    int party, int vn, int Bin,
    const uint64_t* input_shares, const int* perm,
    const uint64_t* r_share,
    uint64_t* z_shares, uint64_t* y_public,
    RankChannel* channel
);

void secure_sort(
    int party, int vn, int Bin, int Bout,
    const uint64_t* input_shares,
    const int* perm, const uint64_t* r_share,
    const MiniScmpKey* keys,
    uint64_t* z_shares_out, uint64_t* rank_shares_out,
    RankChannel* channel
);

// ============================================================================
// Helpers
// ============================================================================
void random_permutation(int vn, int* perm);
void plaintext_rank_strict(int vn, const uint64_t* vals, int* rank_out);

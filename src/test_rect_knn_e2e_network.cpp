// ============================================================================
// Rect-based OiKNN End-to-End: Rect Location + DPF Extraction + PiDis + 2-layer SCMP Min
// ============================================================================

#include "fk_impl.h"
#include "rank_protocol.h"
#include <comms.h>
#include <fss.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <cstdint>
#include <chrono>
#include <iomanip>
#include <cassert>
#include <cstring>
#include <thread>
#include <algorithm>
#include <random>
#include <sys/socket.h>
#include <unistd.h>
#include <climits>
#include <omp.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <memory>
#include <unordered_map>
#include <numeric>

using namespace std;
using namespace osuCrypto;

// ── File format constants ──
static const uint64_t RECT_BOUNDS_MAGIC = 0x52454354424f554eULL;
static const uint64_t RECT_DATA_MAGIC   = 0x5245435444415441ULL;
static const uint64_t RECT_GDATA_MAGIC  = 0x5245435447444154ULL; // "RECTGDAT"
static const uint64_t AG_DATA_MAGIC     = 0x564F524F4E4F4147ULL; // "VORONOAG"
static const uint64_t VN_DATA_MAGIC     = 0x564f524f4e4f494eULL; // "VORONOIN" (legacy)
static const size_t RECT_HEADER_ALIGN = 64;

// Dummy-index sentinel. Must be larger than any real point id and match
// the value used by the Python share-generation scripts.
static const uint64_t DUMMY_IDX = (1ULL << 40);

struct RectFileHeader {
    uint64_t magic, R, M, version, party_id;
};

struct BoundsShares {
    int R = 0;
    vector<uint64_t> xmin, xmax, ymin, ymax;
};

struct RectDataShares {
    int R = 0, M = 0;
    vector<uint64_t> idx[2], x[2], y[2], g[2];
};

// AG table shares (3-party RSS layout)
struct VnDataShares {
    int N = 0, M = 0;
    vector<uint64_t> idx[2], x[2], y[2], g[2];
};

// Breakdown of 2-party DPF row extraction: DPF full-domain eval vs dot-products.
struct ExtractTimings {
    double dpf_eval_ms = 0;
    double dot_product_ms = 0;
};

bool load_bounds_file(const string& path, BoundsShares& out) {
    ifstream f(path, ios::binary);
    if (!f) { cerr << "Failed to open bounds: " << path << endl; return false; }
    RectFileHeader hdr;
    f.read((char*)&hdr, sizeof(hdr));
    if (!f || hdr.magic != RECT_BOUNDS_MAGIC) { cerr << "Invalid bounds magic in: " << path << endl; return false; }
    f.seekg(RECT_HEADER_ALIGN);
    out.R = (int)hdr.R;
    int R = out.R;
    out.xmin.resize(R); out.xmax.resize(R);
    out.ymin.resize(R); out.ymax.resize(R);
    f.read((char*)out.xmin.data(), R*8);
    f.read((char*)out.xmax.data(), R*8);
    f.read((char*)out.ymin.data(), R*8);
    f.read((char*)out.ymax.data(), R*8);
    if (!f) { cerr << "Failed to read bounds data from: " << path << endl; return false; }
    return true;
}

bool load_rect_data_file(const string& path, RectDataShares& out) {
    ifstream f(path, ios::binary);
    if (!f) { cerr << "Failed to open rect data: " << path << endl; return false; }
    RectFileHeader hdr;
    f.read((char*)&hdr, sizeof(hdr));
    if (!f || hdr.magic != RECT_DATA_MAGIC) { cerr << "Invalid rect data magic in: " << path << endl; return false; }
    f.seekg(RECT_HEADER_ALIGN);
    out.R = (int)hdr.R; out.M = (int)hdr.M;
    int R = out.R, M = out.M;
    size_t n = (size_t)R * M;
    out.idx[0].resize(n); out.idx[1].resize(n);
    out.x[0].resize(n);   out.x[1].resize(n);
    out.y[0].resize(n);   out.y[1].resize(n);
    f.read((char*)out.idx[0].data(), n*8); f.read((char*)out.idx[1].data(), n*8);
    f.read((char*)out.x[0].data(),  n*8); f.read((char*)out.x[1].data(),  n*8);
    f.read((char*)out.y[0].data(),  n*8); f.read((char*)out.y[1].data(),  n*8);
    if (!f) { cerr << "Failed to read rect data from: " << path << endl; return false; }
    return true;
}

bool load_gdata_file(const string& path, RectDataShares& out) {
    ifstream f(path, ios::binary);
    if (!f) { cerr << "Failed to open gdata: " << path << endl; return false; }
    RectFileHeader hdr;
    f.read((char*)&hdr, sizeof(hdr));
    if (!f || hdr.magic != RECT_GDATA_MAGIC) { cerr << "Invalid gdata magic in: " << path << endl; return false; }
    f.seekg(RECT_HEADER_ALIGN);
    out.R = (int)hdr.R; out.M = (int)hdr.M;
    int R = out.R, M = out.M;
    size_t n = (size_t)R * M;
    out.idx[0].resize(n); out.idx[1].resize(n);
    out.x[0].resize(n);   out.x[1].resize(n);
    out.y[0].resize(n);   out.y[1].resize(n);
    out.g[0].resize(n);   out.g[1].resize(n);
    f.read((char*)out.idx[0].data(), n*8); f.read((char*)out.idx[1].data(), n*8);
    f.read((char*)out.x[0].data(),  n*8); f.read((char*)out.x[1].data(),  n*8);
    f.read((char*)out.y[0].data(),  n*8); f.read((char*)out.y[1].data(),  n*8);
    f.read((char*)out.g[0].data(),  n*8); f.read((char*)out.g[1].data(),  n*8);
    if (!f) { cerr << "Failed to read gdata from: " << path << endl; return false; }
    return true;
}

bool load_vn_data_file(const string& path, VnDataShares& out) {
    ifstream f(path, ios::binary);
    if (!f) { cerr << "Failed to open AG data: " << path << endl; return false; }
    RectFileHeader hdr;
    f.read((char*)&hdr, sizeof(hdr));
    if (!f || hdr.magic != AG_DATA_MAGIC) { cerr << "Invalid AG data magic in: " << path << endl; return false; }
    f.seekg(RECT_HEADER_ALIGN);
    out.N = (int)hdr.R; out.M = (int)hdr.M;
    int N = out.N, M = out.M;
    size_t n = (size_t)N * M;
    out.idx[0].resize(n); out.idx[1].resize(n);
    out.x[0].resize(n);   out.x[1].resize(n);
    out.y[0].resize(n);   out.y[1].resize(n);
    out.g[0].resize(n);   out.g[1].resize(n);
    f.read((char*)out.idx[0].data(), n*8); f.read((char*)out.idx[1].data(), n*8);
    f.read((char*)out.x[0].data(),  n*8); f.read((char*)out.x[1].data(),  n*8);
    f.read((char*)out.y[0].data(),  n*8); f.read((char*)out.y[1].data(),  n*8);
    f.read((char*)out.g[0].data(),  n*8); f.read((char*)out.g[1].data(),  n*8);
    if (!f) { cerr << "Failed to read AG data from: " << path << endl; return false; }
    return true;
}

// ============================================================================
// Phase 0: Offline Preprocessing Structures
// ============================================================================
struct PiDisPreproc {
    vector<uint64_t> alpha_x, alpha_y;
    vector<uint64_t> beta_x, beta_y;
    vector<uint64_t> gamma_x, gamma_y;
    vector<uint64_t> gamma_x_sq, gamma_y_sq;
    vector<uint64_t> gamma_x_0, gamma_x_1, gamma_y_0, gamma_y_1;
    vector<uint64_t> gamma_x_sq_0, gamma_x_sq_1, gamma_y_sq_0, gamma_y_sq_1;
};

struct ScmpGroupPreproc {
    int n = 0;
    vector<int> perm;
    vector<uint64_t> r0_dis, r1_dis;
    vector<uint64_t> r0_idx, r1_idx;
    vector<MiniScmpKey> keys0, keys1;
    vector<uint64_t> rout_vec;
};

struct TwoLayerMinPreproc {
    vector<ScmpGroupPreproc> groups;
    ScmpGroupPreproc top;
};

// ============================================================================
// kNN Candidate Set
// ============================================================================
struct CandidateSet {
    int capacity = 0;           // max size (cmax)
    int size = 0;               // current number of real candidates
    vector<uint64_t> idx[2];    // 2P-ASS shares
    vector<uint64_t> x[2];
    vector<uint64_t> y[2];
    vector<uint64_t> g[2];     // group ID shares (needed for next AG row extraction)
    vector<uint64_t> dis[2];

    void init(int cap) {
        capacity = cap;
        idx[0].resize(cap); idx[1].resize(cap);
        x[0].resize(cap);   x[1].resize(cap);
        y[0].resize(cap);   y[1].resize(cap);
        g[0].resize(cap);   g[1].resize(cap);
        dis[0].resize(cap); dis[1].resize(cap);
        const uint64_t MAX_DIS = 0x7FFFFFFFFFFFFFFFULL;
        // 2P-ASS: P0 holds dis[0], P1 holds dis[1]; dummy slots reconstruct to MAX_DIS.
        fill(dis[0].begin(), dis[0].end(), MAX_DIS);
        fill(dis[1].begin(), dis[1].end(), 0);
        size = 0;
    }

    void clear() { size = 0; }

    void append(const vector<uint64_t>& i0, const vector<uint64_t>& i1,
                const vector<uint64_t>& x0, const vector<uint64_t>& x1,
                const vector<uint64_t>& y0, const vector<uint64_t>& y1,
                const vector<uint64_t>& g0, const vector<uint64_t>& g1,
                const vector<uint64_t>& d0, const vector<uint64_t>& d1,
                int n, int offset = 0) {
        for (int j = 0; j < n && size < capacity; ++j, ++size) {
            int s = offset + j;
            idx[0][size] = i0[s]; idx[1][size] = i1[s];
            x[0][size]   = x0[s];   x[1][size]   = x1[s];
            y[0][size]   = y0[s];   y[1][size]   = y1[s];
            g[0][size]   = g0[s];   g[1][size]   = g1[s];
            dis[0][size] = d0[s];   dis[1][size] = d1[s];
        }
    }
};

// Forward declaration
void dot_product_shifted(const uint64_t* v, int shift, const uint64_t* share,
                         uint64_t* result, int n, int gsize, int n_rows);

// ============================================================================
// Generic DPF row extraction helpers (used for both rect and VN datasets)
// Inputs are 2P-ASS shares held by each party.
// ============================================================================
void extract_row_p0(
    const vector<uint64_t>& idx0, const vector<uint64_t>& idx1,
    const vector<uint64_t>& x0,   const vector<uint64_t>& x1,
    const vector<uint64_t>& y0,   const vector<uint64_t>& y1,
    const vector<uint64_t>& g0,   const vector<uint64_t>& g1,
    int data_rows, int M, int dpf_domain,
    uint64_t alpha_0, uint64_t beta0, uint64_t b2_0,
    const MiniDPFKey& dpf_1, const MiniDPFKey& dpf_2,
    int p1_send, int p1_recv, int p2_send, int p2_recv,
    vector<uint64_t>& out_idx, vector<uint64_t>& out_x, vector<uint64_t>& out_y,
    vector<uint64_t>& out_g)
{
    uint64_t msg_p0_to_p1[2];
    msg_p0_to_p1[0] = beta0 - alpha_0;
    msg_p0_to_p1[1] = b2_0 - alpha_0;
    uint64_t msg_p0_to_p2 = -alpha_0;
    uint64_t msg_p1_to_p0[2];
    thread sender([&]() {
        send_all(p1_send, (char*)msg_p0_to_p1, 16);
        send_all(p2_send, (char*)&msg_p0_to_p2, 8);
    });
    recv_all(p1_recv, (char*)msg_p1_to_p0, 16);
    sender.join();

    int delta1 = (int)((msg_p1_to_p0[0] - alpha_0) % dpf_domain);
    int delta2 = (int)((msg_p1_to_p0[1] + b2_0 - alpha_0) % dpf_domain);
    if (delta1 < 0) delta1 += dpf_domain;
    if (delta2 < 0) delta2 += dpf_domain;

    vector<uint64_t> v1(dpf_domain), v2(dpf_domain);
    eval_full_domain_dpf_scalar(SERVER0, dpf_1, v1.data(), dpf_domain);
    eval_full_domain_dpf_scalar(SERVER0, dpf_2, v2.data(), dpf_domain);

    vector<uint64_t> dpA_idx(M), dpB_idx(M), dpA_x(M), dpB_x(M), dpA_y(M), dpB_y(M), dpA_g(M), dpB_g(M);
    dot_product_shifted(v2.data(), delta2, idx0.data(), dpA_idx.data(), dpf_domain, M, data_rows);
    dot_product_shifted(v1.data(), delta1, idx1.data(), dpB_idx.data(), dpf_domain, M, data_rows);
    dot_product_shifted(v2.data(), delta2, x0.data(),   dpA_x.data(),   dpf_domain, M, data_rows);
    dot_product_shifted(v1.data(), delta1, x1.data(),   dpB_x.data(),   dpf_domain, M, data_rows);
    dot_product_shifted(v2.data(), delta2, y0.data(),   dpA_y.data(),   dpf_domain, M, data_rows);
    dot_product_shifted(v1.data(), delta1, y1.data(),   dpB_y.data(),   dpf_domain, M, data_rows);
    dot_product_shifted(v2.data(), delta2, g0.data(),   dpA_g.data(),   dpf_domain, M, data_rows);
    dot_product_shifted(v1.data(), delta1, g1.data(),   dpB_g.data(),   dpf_domain, M, data_rows);

    out_idx.resize(M); out_x.resize(M); out_y.resize(M); out_g.resize(M);
    for (int k = 0; k < M; ++k) {
        out_idx[k] = dpA_idx[k] + dpB_idx[k];
        out_x[k]   = dpA_x[k]   + dpB_x[k];
        out_y[k]   = dpA_y[k]   + dpB_y[k];
        out_g[k]   = dpA_g[k]   + dpB_g[k];
    }
}

void extract_row_p1(
    const vector<uint64_t>& idx0, const vector<uint64_t>& idx1,
    const vector<uint64_t>& x0,   const vector<uint64_t>& x1,
    const vector<uint64_t>& y0,   const vector<uint64_t>& y1,
    const vector<uint64_t>& g0,   const vector<uint64_t>& g1,
    int data_rows, int M, int dpf_domain,
    uint64_t alpha_1, uint64_t beta1, uint64_t b0_1, uint64_t b2_1,
    const MiniDPFKey& dpf_0, const MiniDPFKey& dpf_2,
    int p0_send, int p0_recv, int p2_send, int p2_recv,
    vector<uint64_t>& out_idx, vector<uint64_t>& out_x, vector<uint64_t>& out_y,
    vector<uint64_t>& out_g)
{
    uint64_t msg_p0_to_p1[2];
    uint64_t msg_p1_to_p0[2];
    msg_p1_to_p0[0] = beta1 - alpha_1;
    msg_p1_to_p0[1] = b2_1 - alpha_1;
    uint64_t msg_p1_to_p2[2];
    msg_p1_to_p2[0] = b0_1 - alpha_1;
    msg_p1_to_p2[1] = beta1 - alpha_1;
    thread sender([&]() {
        send_all(p0_send, (char*)msg_p1_to_p0, 16);
        send_all(p2_send, (char*)msg_p1_to_p2, 16);
    });
    recv_all(p0_recv, (char*)msg_p0_to_p1, 16);
    sender.join();

    int delta0 = (int)((msg_p0_to_p1[0] - alpha_1) % dpf_domain);
    int delta2 = (int)((msg_p0_to_p1[1] + b2_1 - alpha_1) % dpf_domain);
    if (delta0 < 0) delta0 += dpf_domain;
    if (delta2 < 0) delta2 += dpf_domain;

    vector<uint64_t> v0(dpf_domain), v2(dpf_domain);
    eval_full_domain_dpf_scalar(SERVER0, dpf_0, v0.data(), dpf_domain);
    eval_full_domain_dpf_scalar(SERVER1, dpf_2, v2.data(), dpf_domain);

    vector<uint64_t> dpA_idx(M), dpB_idx(M), dpA_x(M), dpB_x(M), dpA_y(M), dpB_y(M), dpA_g(M), dpB_g(M);
    dot_product_shifted(v2.data(), delta2, idx0.data(), dpA_idx.data(), dpf_domain, M, data_rows);
    dot_product_shifted(v0.data(), delta0, idx1.data(), dpB_idx.data(), dpf_domain, M, data_rows);
    dot_product_shifted(v2.data(), delta2, x0.data(),   dpA_x.data(),   dpf_domain, M, data_rows);
    dot_product_shifted(v0.data(), delta0, x1.data(),   dpB_x.data(),   dpf_domain, M, data_rows);
    dot_product_shifted(v2.data(), delta2, y0.data(),   dpA_y.data(),   dpf_domain, M, data_rows);
    dot_product_shifted(v0.data(), delta0, y1.data(),   dpB_y.data(),   dpf_domain, M, data_rows);
    dot_product_shifted(v2.data(), delta2, g0.data(),   dpA_g.data(),   dpf_domain, M, data_rows);
    dot_product_shifted(v0.data(), delta0, g1.data(),   dpB_g.data(),   dpf_domain, M, data_rows);

    out_idx.resize(M); out_x.resize(M); out_y.resize(M); out_g.resize(M);
    for (int k = 0; k < M; ++k) {
        out_idx[k] = dpA_idx[k] + dpB_idx[k];
        out_x[k]   = dpA_x[k]   + dpB_x[k];
        out_y[k]   = dpA_y[k]   + dpB_y[k];
        out_g[k]   = dpA_g[k]   + dpB_g[k];
    }
}

void extract_row_p2(
    const vector<uint64_t>& idx0, const vector<uint64_t>& idx1,
    const vector<uint64_t>& x0,   const vector<uint64_t>& x1,
    const vector<uint64_t>& y0,   const vector<uint64_t>& y1,
    const vector<uint64_t>& g0,   const vector<uint64_t>& g1,
    int data_rows, int M, int dpf_domain,
    uint64_t b0_2, uint64_t b0_1,
    const MiniDPFKey& dpf_0, const MiniDPFKey& dpf_1,
    int p0_recv, int p1_recv, int p0_send, int p1_send,
    vector<uint64_t>& out_idx, vector<uint64_t>& out_x, vector<uint64_t>& out_y,
    vector<uint64_t>& out_g,
    vector<uint64_t>& out_dpA_idx, vector<uint64_t>& out_dpB_idx,
    vector<uint64_t>& out_dpA_g,   vector<uint64_t>& out_dpB_g)
{
    uint64_t neg_alpha_0;
    recv_all(p0_recv, (char*)&neg_alpha_0, 8);
    uint64_t msg_p1_to_p2[2];
    recv_all(p1_recv, (char*)msg_p1_to_p2, 16);

    int delta0 = (int)((neg_alpha_0 + msg_p1_to_p2[0] + b0_2) % dpf_domain);
    int delta1 = (int)((neg_alpha_0 + msg_p1_to_p2[1]) % dpf_domain);
    if (delta0 < 0) delta0 += dpf_domain;
    if (delta1 < 0) delta1 += dpf_domain;

    vector<uint64_t> v0(dpf_domain), v1(dpf_domain);
    eval_full_domain_dpf_scalar(SERVER1, dpf_0, v0.data(), dpf_domain);
    eval_full_domain_dpf_scalar(SERVER1, dpf_1, v1.data(), dpf_domain);

    out_dpA_idx.resize(M); out_dpB_idx.resize(M);
    out_dpA_g.resize(M);   out_dpB_g.resize(M);
    vector<uint64_t> dpA_x(M), dpB_x(M), dpA_y(M), dpB_y(M);
    dot_product_shifted(v0.data(), delta0, idx0.data(), out_dpA_idx.data(), dpf_domain, M, data_rows);
    dot_product_shifted(v1.data(), delta1, idx1.data(), out_dpB_idx.data(), dpf_domain, M, data_rows);
    dot_product_shifted(v0.data(), delta0, x0.data(),  dpA_x.data(),  dpf_domain, M, data_rows);
    dot_product_shifted(v1.data(), delta1, x1.data(),  dpB_x.data(),  dpf_domain, M, data_rows);
    dot_product_shifted(v0.data(), delta0, y0.data(),  dpA_y.data(),  dpf_domain, M, data_rows);
    dot_product_shifted(v1.data(), delta1, y1.data(),  dpB_y.data(),  dpf_domain, M, data_rows);
    dot_product_shifted(v0.data(), delta0, g0.data(),  out_dpA_g.data(),  dpf_domain, M, data_rows);
    dot_product_shifted(v1.data(), delta1, g1.data(),  out_dpB_g.data(),  dpf_domain, M, data_rows);

    out_idx.resize(M); out_x.resize(M); out_y.resize(M); out_g.resize(M);
    for (int k = 0; k < M; ++k) {
        out_idx[k] = out_dpA_idx[k] + out_dpB_idx[k];
        out_x[k]   = dpA_x[k]   + dpB_x[k];
        out_y[k]   = dpA_y[k]   + dpB_y[k];
        out_g[k]   = out_dpA_g[k] + out_dpB_g[k];
    }

    // Send P2's idx/g shares to P0/P1 for dummy check, and dpB/dpA for 2P-ASS conversion
    send_all(p0_send, (char*)out_idx.data(), M * 8);
    send_all(p1_send, (char*)out_idx.data(), M * 8);
    send_all(p0_send, (char*)out_g.data(),   M * 8);
    send_all(p1_send, (char*)out_g.data(),   M * 8);
    send_all(p0_send, (char*)out_dpB_idx.data(), M * 8);
    send_all(p1_send, (char*)out_dpA_idx.data(), M * 8);
    send_all(p0_send, (char*)out_dpB_g.data(),   M * 8);
    send_all(p1_send, (char*)out_dpA_g.data(),   M * 8);
}

// ============================================================================
// 2-party DPF row extraction (for one component of an RSS-shared matrix)
// Parties P_a and P_b hold the IDENTICAL component matrix.
// Dealer generates the DPF key and distributes the two halves.
// Selected row = (alpha_a + alpha_b) mod dpf_domain.
// ============================================================================
void extract_row_2party_p0(
    const vector<uint64_t>& idx, const vector<uint64_t>& x, const vector<uint64_t>& y,
    const vector<uint64_t>& g,
    int data_rows, int M, int dpf_domain,
    uint64_t alpha_0, uint64_t beta,
    const MiniDPFKey& dpf_key,
    int p1_send, int p1_recv,
    vector<uint64_t>& out_idx, vector<uint64_t>& out_x, vector<uint64_t>& out_y,
    vector<uint64_t>& out_g,
    ExtractTimings* tm = nullptr)
{
    uint64_t msg_p0_to_p1 = beta - alpha_0;
    uint64_t msg_p1_to_p0;
    thread sender([&]() { send_all(p1_send, (char*)&msg_p0_to_p1, 8); });
    recv_all(p1_recv, (char*)&msg_p1_to_p0, 8);
    sender.join();

    int delta = (int)((msg_p1_to_p0 - alpha_0) % dpf_domain);
    if (delta < 0) delta += dpf_domain;

    vector<uint64_t> v(dpf_domain);
    auto t_dpf0 = chrono::high_resolution_clock::now();
    eval_full_domain_dpf_scalar(SERVER0, dpf_key, v.data(), dpf_domain);
    auto t_dpf1 = chrono::high_resolution_clock::now();

    out_idx.resize(M); out_x.resize(M); out_y.resize(M); out_g.resize(M);
    auto t_dot0 = chrono::high_resolution_clock::now();
    dot_product_shifted(v.data(), delta, idx.data(), out_idx.data(), dpf_domain, M, data_rows);
    dot_product_shifted(v.data(), delta, x.data(),  out_x.data(),  dpf_domain, M, data_rows);
    dot_product_shifted(v.data(), delta, y.data(),  out_y.data(),  dpf_domain, M, data_rows);
    dot_product_shifted(v.data(), delta, g.data(),  out_g.data(),  dpf_domain, M, data_rows);
    auto t_dot1 = chrono::high_resolution_clock::now();

    if (tm) {
        tm->dpf_eval_ms = chrono::duration<double, milli>(t_dpf1 - t_dpf0).count();
        tm->dot_product_ms = chrono::duration<double, milli>(t_dot1 - t_dot0).count();
    }
}

void extract_row_2party_p1(
    const vector<uint64_t>& idx, const vector<uint64_t>& x, const vector<uint64_t>& y,
    const vector<uint64_t>& g,
    int data_rows, int M, int dpf_domain,
    uint64_t alpha_1, uint64_t beta,
    const MiniDPFKey& dpf_key,
    int p0_send, int p0_recv,
    vector<uint64_t>& out_idx, vector<uint64_t>& out_x, vector<uint64_t>& out_y,
    vector<uint64_t>& out_g,
    ExtractTimings* tm = nullptr)
{
    uint64_t msg_p0_to_p1;
    uint64_t msg_p1_to_p0 = beta - alpha_1;
    thread sender([&]() { send_all(p0_send, (char*)&msg_p1_to_p0, 8); });
    recv_all(p0_recv, (char*)&msg_p0_to_p1, 8);
    sender.join();

    int delta = (int)((msg_p0_to_p1 - alpha_1) % dpf_domain);
    if (delta < 0) delta += dpf_domain;

    vector<uint64_t> v(dpf_domain);
    auto t_dpf0 = chrono::high_resolution_clock::now();
    eval_full_domain_dpf_scalar(SERVER1, dpf_key, v.data(), dpf_domain);
    auto t_dpf1 = chrono::high_resolution_clock::now();

    out_idx.resize(M); out_x.resize(M); out_y.resize(M); out_g.resize(M);
    auto t_dot0 = chrono::high_resolution_clock::now();
    dot_product_shifted(v.data(), delta, idx.data(), out_idx.data(), dpf_domain, M, data_rows);
    dot_product_shifted(v.data(), delta, x.data(),  out_x.data(),  dpf_domain, M, data_rows);
    dot_product_shifted(v.data(), delta, y.data(),  out_y.data(),  dpf_domain, M, data_rows);
    dot_product_shifted(v.data(), delta, g.data(),  out_g.data(),  dpf_domain, M, data_rows);
    auto t_dot1 = chrono::high_resolution_clock::now();

    if (tm) {
        tm->dpf_eval_ms = chrono::duration<double, milli>(t_dpf1 - t_dpf0).count();
        tm->dot_product_ms = chrono::duration<double, milli>(t_dot1 - t_dot0).count();
    }
}

// ============================================================================
// kNN helper: secure rank of candidate set (P0 side)
// ============================================================================
void rank_candidates_p0(const CandidateSet& cand, const ScmpGroupPreproc& cand_pp,
                        int p1_send, int p1_recv, vector<int>& ranks)
{
    int cmax = cand_pp.n;
    vector<uint64_t> z_dis(cmax);
    for (int i = 0; i < cmax; ++i) {
        int src = cand_pp.perm[i];
        z_dis[i] = (cand.dis[0][src] + cand_pp.r0_dis[i]);
    }
    vector<uint64_t> z_dis_1(cmax);
    thread sender([&]() { send_all(p1_send, (char*)z_dis.data(), cmax * 8); });
    recv_all(p1_recv, (char*)z_dis_1.data(), cmax * 8);
    sender.join();
    vector<uint64_t> y_dis(cmax);
    for (int i = 0; i < cmax; ++i) y_dis[i] = z_dis[i] + z_dis_1[i];
    vector<uint64_t> rank_shares(cmax);
    secure_rank_core(0, cmax, 64, 64, cand_pp.keys0.data(), rank_shares.data(), y_dis.data());
    vector<uint64_t> rank_shares_1(cmax);
    thread rsender([&]() { send_all(p1_send, (char*)rank_shares.data(), cmax * 8); });
    recv_all(p1_recv, (char*)rank_shares_1.data(), cmax * 8);
    rsender.join();
    ranks.resize(cmax);
    reconstruct_rank(cmax, 64, rank_shares.data(), rank_shares_1.data(), cand_pp.rout_vec.data(), ranks.data());
}

// ============================================================================
// kNN helper: secure rank of candidate set (P1 side)
// ============================================================================
void rank_candidates_p1(const CandidateSet& cand, const ScmpGroupPreproc& cand_pp,
                        int p0_send, int p0_recv, vector<int>& ranks)
{
    int cmax = cand_pp.n;
    vector<uint64_t> z_dis(cmax);
    for (int i = 0; i < cmax; ++i) {
        int src = cand_pp.perm[i];
        z_dis[i] = (cand.dis[1][src] + cand_pp.r1_dis[i]);
    }
    vector<uint64_t> z_dis_0(cmax);
    thread sender([&]() { send_all(p0_send, (char*)z_dis.data(), cmax * 8); });
    recv_all(p0_recv, (char*)z_dis_0.data(), cmax * 8);
    sender.join();
    vector<uint64_t> y_dis(cmax);
    for (int i = 0; i < cmax; ++i) y_dis[i] = z_dis[i] + z_dis_0[i];
    vector<uint64_t> rank_shares(cmax);
    secure_rank_core(1, cmax, 64, 64, cand_pp.keys1.data(), rank_shares.data(), y_dis.data());
    vector<uint64_t> rank_shares_0(cmax);
    thread rsender([&]() { send_all(p0_send, (char*)rank_shares.data(), cmax * 8); });
    recv_all(p0_recv, (char*)rank_shares_0.data(), cmax * 8);
    rsender.join();
    ranks.resize(cmax);
    reconstruct_rank(cmax, 64, rank_shares_0.data(), rank_shares.data(), cand_pp.rout_vec.data(), ranks.data());
}

// ============================================================================
// kNN helper: plaintext deduplication between P0 and P1
//   Replaces duplicate candidate idx with DUMMY_IDX.  Leaks candidate idxs to
//   P0/P1; intended as a stepping stone to DPF-based secure dedup.
// ============================================================================
void plaintext_dedup_p0(vector<uint64_t>& idx0, vector<uint64_t>& dis0, int n,
                        const vector<uint64_t>& ref_idx0, int n_ref,
                        int p1_send, int p1_recv)
{
    // Send P0 shares to P1 and receive P1 shares
    vector<uint64_t> idx1(n);
    vector<uint64_t> ref_idx1(n_ref);
    thread sender([&]() {
        send_all(p1_send, (char*)idx0.data(), n * 8);
        send_all(p1_send, (char*)ref_idx0.data(), n_ref * 8);
    });
    recv_all(p1_recv, (char*)idx1.data(), n * 8);
    recv_all(p1_recv, (char*)ref_idx1.data(), n_ref * 8);
    sender.join();

    const uint64_t MAX_DIS = 0x7FFFFFFFFFFFFFFFULL;
    for (int i = 0; i < n; ++i) {
        uint64_t val = idx0[i] + idx1[i];
        bool dup = false;
        for (int j = 0; j < n_ref && !dup; ++j) {
            if (val == (ref_idx0[j] + ref_idx1[j])) dup = true;
        }
        if (dup) {
            idx0[i] = 0;            // P1 will set its share to DUMMY_IDX
            dis0[i] = MAX_DIS;      // mark as dummy distance
        }
    }
}

void plaintext_dedup_p1(vector<uint64_t>& idx1, vector<uint64_t>& dis1, int n,
                        const vector<uint64_t>& ref_idx1, int n_ref,
                        int p0_send, int p0_recv)
{
    vector<uint64_t> idx0(n);
    vector<uint64_t> ref_idx0(n_ref);
    thread sender([&]() {
        send_all(p0_send, (char*)idx1.data(), n * 8);
        send_all(p0_send, (char*)ref_idx1.data(), n_ref * 8);
    });
    recv_all(p0_recv, (char*)idx0.data(), n * 8);
    recv_all(p0_recv, (char*)ref_idx0.data(), n_ref * 8);
    sender.join();

    for (int i = 0; i < n; ++i) {
        uint64_t val = idx0[i] + idx1[i];
        bool dup = false;
        for (int j = 0; j < n_ref && !dup; ++j) {
            if (val == (ref_idx0[j] + ref_idx1[j])) dup = true;
        }
        if (dup) idx1[i] = DUMMY_IDX;    // P0 set its share to 0
    }
}

// ============================================================================
// Rect Location: Offline Keys
// ============================================================================
struct RectCmpKeys {
    MiniScmpKey qx_ge_left;
    MiniScmpKey qx_le_right;
    MiniScmpKey qy_ge_bottom;
    MiniScmpKey qy_le_top;
    uint64_t rx_share[4];
    uint64_t ry_share[4];
};

struct RectMulKeys {
    vector<uint64_t> u1, v1, w1; // size 2R
    vector<uint64_t> u2, v2, w2; // size R
};

// ============================================================================
// Helper: Dot product with inline cyclic shift
// ============================================================================
void dot_product_shifted(const uint64_t* v, int shift, const uint64_t* share,
                         uint64_t* result, int n, int gsize, int n_rows = -1) {
    if (n_rows < 0) n_rows = n;
    shift %= n; if (shift < 0) shift += n;
    for (int k = 0; k < gsize; ++k) result[k] = 0;
    // Parallelize only large VN dot products; small rect extractions stay serial.
    if ((int64_t)n_rows * gsize > 10000000) {
        #pragma omp parallel for reduction(+:result[0:gsize])
        for (int i = 0; i < n_rows; ++i) {
            int idx = (i + shift) % n;
            uint64_t vi = v[idx];
            const uint64_t* row = share + (size_t)i * gsize;
            for (int k = 0; k < gsize; ++k) result[k] += vi * row[k];
        }
    } else {
        for (int i = 0; i < n_rows; ++i) {
            int idx = (i + shift) % n;
            uint64_t vi = v[idx];
            const uint64_t* row = share + (size_t)i * gsize;
            for (int k = 0; k < gsize; ++k) result[k] += vi * row[k];
        }
    }
}

// ============================================================================
// Multi-threaded SCMP key generation helper
// ============================================================================
void generate_scmp_keys_mt(int gn, int Bin, int Bout,
    const vector<uint64_t>& r0_dis, const vector<uint64_t>& r1_dis,
    vector<MiniScmpKey>& keys0, vector<MiniScmpKey>& keys1,
    vector<uint64_t>& rout_vec, std::mt19937_64& base_rng) {
    int total_pairs = gn * (gn - 1);
    keys0.resize(total_pairs);
    keys1.resize(total_pairs);
    rout_vec.resize(total_pairs);
    for (int i = 0; i < total_pairs; ++i) {
        keys0[i].dualDcf.dcf.cw.resize(Bin);
        keys0[i].dualDcf.dcf.v.resize(Bin);
        keys1[i].dualDcf.dcf.cw.resize(Bin);
        keys1[i].dualDcf.dcf.v.resize(Bin);
    }
    for (int i = 0; i < total_pairs; ++i) rout_vec[i] = base_rng();
    #pragma omp parallel for schedule(dynamic)
    for (int idx = 0; idx < total_pairs; ++idx) {
        int i = idx / (gn - 1);
        int j = idx % (gn - 1);
        if (j >= i) j++;
        PRNG rng(osuCrypto::toBlock(rout_vec[idx], (uint64_t)idx));
        keygen_scmp_fixedkey_prng_inplace(rng, Bin, Bout,
            r0_dis[i] + r1_dis[i], r0_dis[j] + r1_dis[j], rout_vec[idx],
            keys0[idx], keys1[idx]);
    }
}

// ============================================================================
// Socket helpers for Phase 0 key distribution
// ============================================================================
size_t send_dpf_key(int sock, const MiniDPFKey& k) {
    size_t sz = serialized_size(k);
    send_all(sock, (const char*)&sz, sizeof(size_t));
    vector<uint8_t> buf(sz);
    uint8_t* p = buf.data();
    serialize_dpf_key(k, p);
    send_all(sock, (const char*)buf.data(), sz);
    return sizeof(size_t) + sz;
}
void recv_dpf_key(int sock, MiniDPFKey& k) {
    size_t sz;
    recv_all(sock, (char*)&sz, sizeof(size_t));
    vector<uint8_t> buf(sz);
    recv_all(sock, (char*)buf.data(), sz);
    const uint8_t* p = buf.data();
    deserialize_dpf_key(p, k);
}

// ============================================================================
// Dummy Check: DPF equality + Beaver-triple select
// ============================================================================
struct DummyCheckKey {
    MiniDPFKey dpf;
    uint64_t a_share = 0;
    uint64_t u = 0, v = 0, w = 0;
};

// ============================================================================
// kNN per-round preprocessing
// ============================================================================
struct KnnRoundPreproc {
    PiDisPreproc pp;
    vector<DummyCheckKey> dc_keys0, dc_keys1;
    // Secure batch dedup: vnmax x k DPF keys for equality tests
    vector<vector<MiniDPFKey>> dedup_dpf0, dedup_dpf1;
    // Masks for reducing online communication to vnmax + k values
    vector<uint64_t> dedup_alpha0, dedup_alpha1;  // candidate idx masks
    vector<uint64_t> dedup_beta0, dedup_beta1;    // reference idx masks
    // Beaver triples for secure Select (replace duplicate with dummy)
    // Need two independent triples per candidate: one for idx, one for dis.
    vector<uint64_t> sel_idx_u0, sel_idx_v0, sel_idx_w0;
    vector<uint64_t> sel_idx_u1, sel_idx_v1, sel_idx_w1;
    vector<uint64_t> sel_dis_u0, sel_dis_v0, sel_dis_w0;
    vector<uint64_t> sel_dis_u1, sel_dis_v1, sel_dis_w1;
};

size_t send_dummy_check_keys(int sock, const DummyCheckKey* keys, int n) {
    size_t total = 0;
    for (int i = 0; i < n; ++i) {
        total += send_dpf_key(sock, keys[i].dpf);
        total += 32;
        send_all(sock, (const char*)&keys[i].a_share, 8);
        send_all(sock, (const char*)&keys[i].u, 8);
        send_all(sock, (const char*)&keys[i].v, 8);
        send_all(sock, (const char*)&keys[i].w, 8);
    }
    return total;
}
void recv_dummy_check_keys(int sock, DummyCheckKey* keys, int n) {
    for (int i = 0; i < n; ++i) {
        recv_dpf_key(sock, keys[i].dpf);
        recv_all(sock, (char*)&keys[i].a_share, 8);
        recv_all(sock, (char*)&keys[i].u, 8);
        recv_all(sock, (char*)&keys[i].v, 8);
        recv_all(sock, (char*)&keys[i].w, 8);
    }
}

size_t send_scmp_keys(int sock, const MiniScmpKey* keys, int n) {
    vector<uint8_t> buf;
    size_t payload = serialize_scmp_keys(keys, n, buf);
    send_all(sock, (const char*)buf.data(), buf.size());
    return buf.size();
}
void recv_scmp_keys(int sock, MiniScmpKey* keys, int n) {
    char header[8];
    recv_all(sock, header, 8);
    uint64_t payload_size = *(uint64_t*)header;
    vector<uint8_t> buf(8 + payload_size);
    memcpy(buf.data(), header, 8);
    recv_all(sock, (char*)buf.data() + 8, payload_size);
    deserialize_scmp_keys(buf, keys, n);
}

// ============================================================================
// Rect Location: Key Generation and Communication
// ============================================================================
void generate_masked_cmp_key(uint64_t rx, uint64_t ry,
    MiniScmpKey& k0, MiniScmpKey& k1, uint64_t& rx0, uint64_t& rx1,
    uint64_t& ry0, uint64_t& ry1, std::mt19937_64& rng)
{
    PRNG local_prng(osuCrypto::toBlock(rng(), rng()));
    // keygen_dcf_fixedkey_prng_inplace is called with Bin=63 (from keygen_dual_dcf_fixedkey_prng_inplace
    // which receives Bin-1=63 from keygen_scmp_fixedkey_prng_inplace).
    // So we pre-size to 63, not 64, to avoid uninitialized entries.
    k0.dualDcf.dcf.cw.resize(63);
    k0.dualDcf.dcf.v.resize(63);
    k1.dualDcf.dcf.cw.resize(63);
    k1.dualDcf.dcf.v.resize(63);
    keygen_scmp_fixedkey_prng_inplace(local_prng, 64, 64, rx, ry, 0, k0, k1);
    rx0 = rng(); rx1 = rx - rx0;
    ry0 = rng(); ry1 = ry - ry0;
}

void generate_rect_query_preproc(int R,
    vector<RectCmpKeys>& cmp0, vector<RectCmpKeys>& cmp1,
    RectMulKeys& mul0, RectMulKeys& mul1,
    std::mt19937_64& rng)
{
    cmp0.resize(R);
    cmp1.resize(R);

    for (int r = 0; r < R; ++r) {
        generate_masked_cmp_key(rng(), rng(),
            cmp0[r].qx_ge_left, cmp1[r].qx_ge_left,
            cmp0[r].rx_share[0], cmp1[r].rx_share[0],
            cmp0[r].ry_share[0], cmp1[r].ry_share[0], rng);
        generate_masked_cmp_key(rng(), rng(),
            cmp0[r].qx_le_right, cmp1[r].qx_le_right,
            cmp0[r].rx_share[1], cmp1[r].rx_share[1],
            cmp0[r].ry_share[1], cmp1[r].ry_share[1], rng);
        generate_masked_cmp_key(rng(), rng(),
            cmp0[r].qy_ge_bottom, cmp1[r].qy_ge_bottom,
            cmp0[r].rx_share[2], cmp1[r].rx_share[2],
            cmp0[r].ry_share[2], cmp1[r].ry_share[2], rng);
        generate_masked_cmp_key(rng(), rng(),
            cmp0[r].qy_le_top, cmp1[r].qy_le_top,
            cmp0[r].rx_share[3], cmp1[r].rx_share[3],
            cmp0[r].ry_share[3], cmp1[r].ry_share[3], rng);
    }

    // Level 1: 2R Beaver triples
    mul0.u1.resize(2*R); mul0.v1.resize(2*R); mul0.w1.resize(2*R);
    mul1.u1.resize(2*R); mul1.v1.resize(2*R); mul1.w1.resize(2*R);
    for (int i = 0; i < 2*R; ++i) {
        uint64_t u = rng(), v = rng();
        uint64_t w = (uint64_t)((__uint128_t)u * v);
        mul0.u1[i] = rng(); mul1.u1[i] = u - mul0.u1[i];
        mul0.v1[i] = rng(); mul1.v1[i] = v - mul0.v1[i];
        mul0.w1[i] = rng(); mul1.w1[i] = w - mul0.w1[i];
    }

    // Level 2: R Beaver triples
    mul0.u2.resize(R); mul0.v2.resize(R); mul0.w2.resize(R);
    mul1.u2.resize(R); mul1.v2.resize(R); mul1.w2.resize(R);
    for (int i = 0; i < R; ++i) {
        uint64_t u = rng(), v = rng();
        uint64_t w = (uint64_t)((__uint128_t)u * v);
        mul0.u2[i] = rng(); mul1.u2[i] = u - mul0.u2[i];
        mul0.v2[i] = rng(); mul1.v2[i] = v - mul0.v2[i];
        mul0.w2[i] = rng(); mul1.w2[i] = w - mul0.w2[i];
    }
}

size_t send_rect_cmp_keys(int sock, const vector<RectCmpKeys>& keys) {
    int R = (int)keys.size();
    vector<MiniScmpKey> scmp_arr(R);
    size_t total = 0;
    for (int t = 0; t < 4; ++t) {
        for (int r = 0; r < R; ++r) {
            switch(t) {
                case 0: scmp_arr[r] = keys[r].qx_ge_left; break;
                case 1: scmp_arr[r] = keys[r].qx_le_right; break;
                case 2: scmp_arr[r] = keys[r].qy_ge_bottom; break;
                case 3: scmp_arr[r] = keys[r].qy_le_top; break;
            }
        }
        total += send_scmp_keys(sock, scmp_arr.data(), R);
    }
    vector<uint64_t> rx_buf(4*R), ry_buf(4*R);
    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < 4; ++t) {
            rx_buf[r*4+t] = keys[r].rx_share[t];
            ry_buf[r*4+t] = keys[r].ry_share[t];
        }
    }
    send_all(sock, (char*)rx_buf.data(), 4*R*8);
    send_all(sock, (char*)ry_buf.data(), 4*R*8);
    total += 2 * 4 * R * 8;
    return total;
}

void recv_rect_cmp_keys(int sock, vector<RectCmpKeys>& keys, int R) {
    keys.resize(R);
    vector<MiniScmpKey> scmp_arr(R);
    for (int t = 0; t < 4; ++t) {
        recv_scmp_keys(sock, scmp_arr.data(), R);
        for (int r = 0; r < R; ++r) {
            switch(t) {
                case 0: keys[r].qx_ge_left = scmp_arr[r]; break;
                case 1: keys[r].qx_le_right = scmp_arr[r]; break;
                case 2: keys[r].qy_ge_bottom = scmp_arr[r]; break;
                case 3: keys[r].qy_le_top = scmp_arr[r]; break;
            }
        }
    }
    vector<uint64_t> rx_buf(4*R), ry_buf(4*R);
    recv_all(sock, (char*)rx_buf.data(), 4*R*8);
    recv_all(sock, (char*)ry_buf.data(), 4*R*8);
    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < 4; ++t) {
            keys[r].rx_share[t] = rx_buf[r*4+t];
            keys[r].ry_share[t] = ry_buf[r*4+t];
        }
    }
}

size_t send_rect_mul_keys(int sock, const RectMulKeys& mul) {
    int R2 = (int)mul.u1.size();
    int R = (int)mul.u2.size();
    send_all(sock, (char*)mul.u1.data(), R2*8);
    send_all(sock, (char*)mul.v1.data(), R2*8);
    send_all(sock, (char*)mul.w1.data(), R2*8);
    send_all(sock, (char*)mul.u2.data(), R*8);
    send_all(sock, (char*)mul.v2.data(), R*8);
    send_all(sock, (char*)mul.w2.data(), R*8);
    return (3*R2 + 3*R) * 8;
}

void recv_rect_mul_keys(int sock, RectMulKeys& mul, int R) {
    int R2 = 2*R;
    mul.u1.resize(R2); mul.v1.resize(R2); mul.w1.resize(R2);
    mul.u2.resize(R);  mul.v2.resize(R);  mul.w2.resize(R);
    recv_all(sock, (char*)mul.u1.data(), R2*8);
    recv_all(sock, (char*)mul.v1.data(), R2*8);
    recv_all(sock, (char*)mul.w1.data(), R2*8);
    recv_all(sock, (char*)mul.u2.data(), R*8);
    recv_all(sock, (char*)mul.v2.data(), R*8);
    recv_all(sock, (char*)mul.w2.data(), R*8);
}

// ============================================================================
// Rect Location: Online Protocol (3 rounds)
// ============================================================================
void rect_locate_online(int party, int R,
    const vector<RectCmpKeys>& cmp,
    const RectMulKeys& mul,
    const BoundsShares& bounds,
    uint64_t qx_share, uint64_t qy_share,
    uint64_t& alpha_share,
    int fd_send, int fd_recv)
{
    const uint64_t MASK = ~0ULL;
    vector<uint64_t> all_cmp(4*R);

    // --- Round 1: Batch SCMP on 4R boundaries ---
    {
        vector<uint64_t> tx(4*R), ty(4*R);
        for (int r = 0; r < R; ++r) {
            // qx >= xmin: compare qx vs xmin
            tx[4*r+0] = (qx_share + cmp[r].rx_share[0]) & MASK;
            ty[4*r+0] = (bounds.xmin[r] + cmp[r].ry_share[0]) & MASK;
            // qx <= xmax: compare xmax vs qx
            tx[4*r+1] = (bounds.xmax[r] + cmp[r].rx_share[1]) & MASK;
            ty[4*r+1] = (qx_share + cmp[r].ry_share[1]) & MASK;
            // qy >= ymin: compare qy vs ymin
            tx[4*r+2] = (qy_share + cmp[r].rx_share[2]) & MASK;
            ty[4*r+2] = (bounds.ymin[r] + cmp[r].ry_share[2]) & MASK;
            // qy <= ymax: compare ymax vs qy
            tx[4*r+3] = (bounds.ymax[r] + cmp[r].rx_share[3]) & MASK;
            ty[4*r+3] = (qy_share + cmp[r].ry_share[3]) & MASK;
        }

        vector<uint64_t> tx_peer(4*R), ty_peer(4*R);
        thread rl_sender1([&]() {
            send_all(fd_send, (char*)tx.data(), 4*R*8);
            send_all(fd_send, (char*)ty.data(), 4*R*8);
        });
        recv_all(fd_recv, (char*)tx_peer.data(), 4*R*8);
        recv_all(fd_recv, (char*)ty_peer.data(), 4*R*8);
        rl_sender1.join();

        for (int i = 0; i < 4*R; ++i) {
            uint64_t ttx = (tx[i] + tx_peer[i]) & MASK;
            uint64_t tty = (ty[i] + ty_peer[i]) & MASK;
            int r = i / 4;
            int t = i % 4;
            const MiniScmpKey* k = nullptr;
            switch(t) {
                case 0: k = &cmp[r].qx_ge_left; break;
                case 1: k = &cmp[r].qx_le_right; break;
                case 2: k = &cmp[r].qy_ge_bottom; break;
                case 3: k = &cmp[r].qy_le_top; break;
            }
            all_cmp[i] = eval_mini_scmp(party, *k, ttx, tty);
        }
    }

    // --- Round 2: Beaver multiply Level 1 (2R multiplies) ---
    // hx[r] = cmp[4r] * cmp[4r+1], hy[r] = cmp[4r+2] * cmp[4r+3]
    vector<uint64_t> hx(R), hy(R);
    {
        vector<uint64_t> alpha(2*R), beta(2*R);
        for (int r = 0; r < R; ++r) {
            alpha[2*r+0] = (all_cmp[4*r+0] - mul.u1[2*r+0]) & MASK;
            beta[2*r+0]  = (all_cmp[4*r+1] - mul.v1[2*r+0]) & MASK;
            alpha[2*r+1] = (all_cmp[4*r+2] - mul.u1[2*r+1]) & MASK;
            beta[2*r+1]  = (all_cmp[4*r+3] - mul.v1[2*r+1]) & MASK;
        }

        vector<uint64_t> alpha_peer(2*R), beta_peer(2*R);
        thread rl_sender2([&]() {
            send_all(fd_send, (char*)alpha.data(), 2*R*8);
            send_all(fd_send, (char*)beta.data(), 2*R*8);
        });
        recv_all(fd_recv, (char*)alpha_peer.data(), 2*R*8);
        recv_all(fd_recv, (char*)beta_peer.data(), 2*R*8);
        rl_sender2.join();

        for (int i = 0; i < 2*R; ++i) {
            uint64_t a = (alpha[i] + alpha_peer[i]) & MASK;
            uint64_t b = (beta[i] + beta_peer[i]) & MASK;
            uint64_t prod;
            if (party == 0) {
                prod = (mul.w1[i] + a * mul.v1[i] + b * mul.u1[i] + a * b) & MASK;
            } else {
                prod = (mul.w1[i] + a * mul.v1[i] + b * mul.u1[i]) & MASK;
            }
            int r = i / 2;
            if (i % 2 == 0) hx[r] = prod;
            else hy[r] = prod;
        }
    }

    // --- Round 3: Beaver multiply Level 2 (R multiplies) ---
    // ohv[r] = hx[r] * hy[r]
    vector<uint64_t> ohv(R);
    {
        vector<uint64_t> alpha(R), beta(R);
        for (int r = 0; r < R; ++r) {
            alpha[r] = (hx[r] - mul.u2[r]) & MASK;
            beta[r]  = (hy[r] - mul.v2[r]) & MASK;
        }

        vector<uint64_t> alpha_peer(R), beta_peer(R);
        thread rl_sender3([&]() {
            send_all(fd_send, (char*)alpha.data(), R*8);
            send_all(fd_send, (char*)beta.data(), R*8);
        });
        recv_all(fd_recv, (char*)alpha_peer.data(), R*8);
        recv_all(fd_recv, (char*)beta_peer.data(), R*8);
        rl_sender3.join();

        for (int r = 0; r < R; ++r) {
            uint64_t a = (alpha[r] + alpha_peer[r]) & MASK;
            uint64_t b = (beta[r] + beta_peer[r]) & MASK;
            if (party == 0) {
                ohv[r] = (mul.w2[r] + a * mul.v2[r] + b * mul.u2[r] + a * b) & MASK;
            } else {
                ohv[r] = (mul.w2[r] + a * mul.v2[r] + b * mul.u2[r]) & MASK;
            }
        }
    }

    // --- Local: OHV dot [0..R-1] -> alpha share ---
    alpha_share = 0;
    for (int r = 0; r < R; ++r) {
        alpha_share = (alpha_share + ohv[r] * (uint64_t)r) & MASK;
    }
}

// ============================================================================
// Timing structure
// ============================================================================
struct Timing {
    double p2_gamma_gen_ms = 0;
    double p2_dummy_gen_ms = 0;
    double p2_scmp_gen_ms = 0;
    double p2_rect_cmp_gen_ms = 0;
    double p2_send_all_ms = 0;
    double p0_recv_prep_ms = 0;
    double p1_recv_prep_ms = 0;
    double rect_locate_ms = 0;
    uint64_t rect_locate_bytes = 0;
    double dpf_extract_ms = 0;
    double pidis_comm_ms = 0;
    double pidis_local_ms = 0;
    double dummy_check_comm_ms = 0;
    double dummy_check_local_ms = 0;
    double layer1_ms = 0;
    double layer2_ms = 0;
    double query_distribution_ms = 0;
    uint64_t query_distribution_bytes = 0;
    double result_reconstruct_ms = 0;
    uint64_t result_reconstruct_bytes = 0;
    uint64_t p2_gamma_bytes = 0;
    uint64_t p2_dummy_bytes = 0;
    uint64_t p2_scmp_bytes = 0;
    uint64_t p2_rect_cmp_bytes = 0;
    uint64_t p2_knn_prep_bytes = 0;
    uint64_t dpf_extract_bytes = 0;
    uint64_t pidis_bytes = 0;
    uint64_t dummy_check_bytes = 0;
    uint64_t layer1_bytes = 0;
    uint64_t layer2_bytes = 0;
    double total_ms = 0;

    // Per-NN timing for kNN rounds (NN 2..K)
    vector<double> knn_offline_p0_ms;
    vector<double> knn_offline_p1_ms;
    vector<double> knn_offline_p2_ms;
    vector<double> knn_online_p0_ms;
    vector<double> knn_online_p1_ms;
    // Per-NN online breakdown (P0)
    vector<double> knn_online_p0_extract_ms;
    vector<double> knn_online_p0_extract_dpf_ms;
    vector<double> knn_online_p0_extract_dot_ms;
    vector<double> knn_online_p0_pidis_ms;
    vector<double> knn_online_p0_dedup_ms;
    vector<double> knn_online_p0_rank_ms;
    // Per-NN online breakdown (P1)
    vector<double> knn_online_p1_extract_ms;
    vector<double> knn_online_p1_extract_dpf_ms;
    vector<double> knn_online_p1_extract_dot_ms;
    vector<double> knn_online_p1_pidis_ms;
    vector<double> knn_online_p1_dedup_ms;
    vector<double> knn_online_p1_rank_ms;
    double cand_rank_offline_ms = 0;

    // Aggregate online kNN expansion communication
    uint64_t knn_extract_bytes = 0;
    uint64_t knn_pidis_bytes = 0;
    uint64_t knn_dedup_bytes = 0;
    uint64_t knn_rank_bytes = 0;
    int knn_extract_rounds = 0;
    int knn_pidis_rounds = 0;
    int knn_dedup_rounds = 0;
    int knn_rank_rounds = 0;

    // Wall-clock spans measured from a synchronized start barrier
    double offline_wall_ms = 0;
    double online_wall_ms = 0;
};

// Compact summary sent from P0/P1 to P2 for final aggregated reporting
struct PerfSummary {
    double offline_wall_ms = 0;
    double online_wall_ms = 0;
    double recv_prep_ms = 0;
    double query_distribution_ms = 0;
    double rect_locate_ms = 0;
    double dpf_extract_ms = 0;
    double pidis_ms = 0;
    double dummy_check_ms = 0;
    double layer1_ms = 0;
    double layer2_ms = 0;
    double knn_extract_ms = 0;
    double knn_pidis_ms = 0;
    double knn_dedup_ms = 0;
    double knn_rank_ms = 0;
    double result_reconstruct_ms = 0;
};

void send_summary(int sock, const PerfSummary& s) {
    send_all(sock, (char*)&s, sizeof(s));
}

void recv_summary(int sock, PerfSummary& s) {
    recv_all(sock, (char*)&s, sizeof(s));
}


struct NetworkConfig {
    int party = -1;
    string p0_ip = "127.0.0.1";
    int p0_port_p1 = 10000;
    int p0_port_p2 = 10001;
    string p1_ip = "127.0.0.1";
    int p1_port_p2 = 10002;
    string data_dir = "NN/data";
    int scmp_group_size = 12;      // tuned for M=1497: balances layer1/layer2 SCMP min
    string dataset = "gowalla_1m_rects";
    int k = 1;                     // number of nearest neighbors
    string vn_dir;                 // AG table data dir (default = data_dir)
    string vn_dataset;             // AG dataset name (auto-derived if empty)
    unsigned long long query_seed = 12345ULL; // seed for P2 query generation
};

// ============================================================================
// Per-module performance breakdown printer
// ============================================================================
void print_breakdown(const Timing& t, const NetworkConfig& cfg,
                     int R, int M, int n_groups, int vnmax, int cmax)
{
    using namespace std;
    int k = cfg.k;
    int knn_rounds = max(0, k - 1);

    // Offline key-generation time (P2 dealer perspective)
    double knn_prep_gen = 0.0;
    for (double x : t.knn_offline_p2_ms) knn_prep_gen += x;
    knn_prep_gen += t.cand_rank_offline_ms;

    // Online communication volume (total bytes over the network)
    uint64_t rect_locate_b = 224ULL * (uint64_t)R;
    uint64_t dpf_extract_b = 56ULL;
    uint64_t pidis_b       = 144ULL * (uint64_t)M;
    uint64_t dummy_check_b = 32ULL  * (uint64_t)M;
    uint64_t layer1_b      = 48ULL  * (uint64_t)M;
    uint64_t layer2_b      = 48ULL  * (uint64_t)n_groups;
    uint64_t query_distribution_b = 32ULL;
    uint64_t result_reconstruct_b = 8ULL + 32ULL * (uint64_t)k;

    uint64_t knn_extract_b_per = 32ULL + 96ULL * (uint64_t)vnmax;
    uint64_t knn_pidis_b_per   = 112ULL * (uint64_t)vnmax;
    uint64_t knn_dedup_b_per   = 80ULL * (uint64_t)vnmax + 16ULL * (uint64_t)k;
    uint64_t knn_rank_b_per    = 32ULL * (uint64_t)cmax;

    uint64_t knn_extract_b = knn_extract_b_per * (uint64_t)knn_rounds;
    uint64_t knn_pidis_b   = knn_pidis_b_per   * (uint64_t)knn_rounds;
    uint64_t knn_dedup_b   = knn_dedup_b_per   * (uint64_t)knn_rounds;
    uint64_t knn_rank_b    = knn_rank_b_per    * (uint64_t)knn_rounds;

    // Online communication rounds
    int rect_locate_r = 3;
    int dpf_extract_r = 1;
    int pidis_r       = 1;
    int dummy_check_r = 1;
    int layer1_r      = 2;
    int layer2_r      = 2;
    int query_distribution_r = 1;
    int result_reconstruct_r = 1;
    int knn_extract_r_per = 1;
    int knn_pidis_r_per   = 2;
    int knn_dedup_r_per   = 2;
    int knn_rank_r_per    = 2;

    // Aggregate online kNN times
    double knn_extract_t = 0.0, knn_pidis_t = 0.0, knn_dedup_t = 0.0, knn_rank_t = 0.0;
    for (double x : t.knn_online_p0_extract_ms) knn_extract_t += x;
    for (double x : t.knn_online_p0_pidis_ms)   knn_pidis_t   += x;
    for (double x : t.knn_online_p0_dedup_ms)   knn_dedup_t   += x;
    for (double x : t.knn_online_p0_rank_ms)    knn_rank_t    += x;

    cout << "\n===BREAKDOWN===" << endl;
    cout << "{" << endl;
    cout << "  \"dataset\":\"" << cfg.dataset << "\"," << endl;
    cout << "  \"k\":" << k << ", \"R\":" << R << ", \"M\":" << M
         << ", \"n_groups\":" << n_groups << ", \"vnmax\":" << vnmax
         << ", \"cmax\":" << cmax << "," << endl;

    cout << "  \"party\":" << cfg.party << "," << endl;
    cout << fixed << setprecision(3);
    cout << "  \"offline_ms\":{" << endl;
    cout << "    \"rect_cmp\":" << t.p2_rect_cmp_gen_ms << "," << endl;
    cout << "    \"gamma\":" << t.p2_gamma_gen_ms << "," << endl;
    cout << "    \"dummy\":" << t.p2_dummy_gen_ms << "," << endl;
    cout << "    \"scmp\":" << t.p2_scmp_gen_ms << "," << endl;
    cout << "    \"knn_prep\":" << knn_prep_gen << "," << endl;
    cout << "    \"p2_send_all\":" << t.p2_send_all_ms << "," << endl;
    cout << "    \"p0_recv_prep\":" << t.p0_recv_prep_ms << "," << endl;
    cout << "    \"p1_recv_prep\":" << t.p1_recv_prep_ms << endl;
    cout << "  }," << endl;

    cout << "  \"online_ms\":{" << endl;
    cout << "    \"query_distribution\":" << t.query_distribution_ms << "," << endl;
    cout << "    \"rect_locate\":" << t.rect_locate_ms << "," << endl;
    cout << "    \"dpf_extract\":" << t.dpf_extract_ms << "," << endl;
    cout << "    \"pidis\":" << (t.pidis_comm_ms + t.pidis_local_ms) << "," << endl;
    cout << "    \"dummy_check\":" << (t.dummy_check_comm_ms + t.dummy_check_local_ms) << "," << endl;
    cout << "    \"layer1\":" << t.layer1_ms << "," << endl;
    cout << "    \"layer2\":" << t.layer2_ms << "," << endl;
    cout << "    \"result_reconstruct\":" << t.result_reconstruct_ms << "," << endl;
    cout << "    \"knn_extract\":" << knn_extract_t << "," << endl;
    cout << "    \"knn_pidis\":" << knn_pidis_t << "," << endl;
    cout << "    \"knn_dedup\":" << knn_dedup_t << "," << endl;
    cout << "    \"knn_rank\":" << knn_rank_t << endl;
    cout << "  }," << endl;

    cout << "  \"offline_bytes\":{" << endl;
    cout << "    \"rect_cmp\":" << t.p2_rect_cmp_bytes << "," << endl;
    cout << "    \"gamma\":" << t.p2_gamma_bytes << "," << endl;
    cout << "    \"dummy\":" << t.p2_dummy_bytes << "," << endl;
    cout << "    \"scmp\":" << t.p2_scmp_bytes << "," << endl;
    cout << "    \"knn_prep\":" << t.p2_knn_prep_bytes << endl;
    cout << "  }," << endl;

    cout << "  \"online_bytes\":{" << endl;
    cout << "    \"rect_locate\":" << rect_locate_b << "," << endl;
    cout << "    \"dpf_extract\":" << dpf_extract_b << "," << endl;
    cout << "    \"pidis\":" << pidis_b << "," << endl;
    cout << "    \"dummy_check\":" << dummy_check_b << "," << endl;
    cout << "    \"layer1\":" << layer1_b << "," << endl;
    cout << "    \"layer2\":" << layer2_b << "," << endl;
    cout << "    \"query_distribution\":" << query_distribution_b << "," << endl;
    cout << "    \"result_reconstruct\":" << result_reconstruct_b << "," << endl;
    cout << "    \"knn_extract_per_round\":" << knn_extract_b_per << "," << endl;
    cout << "    \"knn_pidis_per_round\":" << knn_pidis_b_per << "," << endl;
    cout << "    \"knn_dedup_per_round\":" << knn_dedup_b_per << "," << endl;
    cout << "    \"knn_rank_per_round\":" << knn_rank_b_per << "," << endl;
    cout << "    \"knn_extract_total\":" << knn_extract_b << "," << endl;
    cout << "    \"knn_pidis_total\":" << knn_pidis_b << "," << endl;
    cout << "    \"knn_dedup_total\":" << knn_dedup_b << "," << endl;
    cout << "    \"knn_rank_total\":" << knn_rank_b << endl;
    cout << "  }," << endl;

    cout << "  \"online_rounds\":{" << endl;
    cout << "    \"rect_locate\":" << rect_locate_r << "," << endl;
    cout << "    \"dpf_extract\":" << dpf_extract_r << "," << endl;
    cout << "    \"pidis\":" << pidis_r << "," << endl;
    cout << "    \"dummy_check\":" << dummy_check_r << "," << endl;
    cout << "    \"layer1\":" << layer1_r << "," << endl;
    cout << "    \"layer2\":" << layer2_r << "," << endl;
    cout << "    \"query_distribution\":" << query_distribution_r << "," << endl;
    cout << "    \"result_reconstruct\":" << result_reconstruct_r << "," << endl;
    cout << "    \"knn_extract_per_round\":" << knn_extract_r_per << "," << endl;
    cout << "    \"knn_pidis_per_round\":" << knn_pidis_r_per << "," << endl;
    cout << "    \"knn_dedup_per_round\":" << knn_dedup_r_per << "," << endl;
    cout << "    \"knn_rank_per_round\":" << knn_rank_r_per << "," << endl;
    cout << "    \"knn_extract_total\":" << (knn_extract_r_per * knn_rounds) << "," << endl;
    cout << "    \"knn_pidis_total\":" << (knn_pidis_r_per * knn_rounds) << "," << endl;
    cout << "    \"knn_dedup_total\":" << (knn_dedup_r_per * knn_rounds) << "," << endl;
    cout << "    \"knn_rank_total\":" << (knn_rank_r_per * knn_rounds) << endl;
    cout << "  }," << endl;
    cout << "  \"offline_wall_ms\":" << t.offline_wall_ms << "," << endl;
    cout << "  \"online_wall_ms\":" << t.online_wall_ms << endl;
    cout << "}" << endl;
}

void print_final_summary(const PerfSummary& s0, const PerfSummary& s1, const Timing& t2,
                         const NetworkConfig& cfg, int R, int M, int n_groups, int vnmax, int cmax)
{
    using namespace std;
    int k = cfg.k;
    int knn_rounds = max(0, k - 1);

    auto fmt_kb = [](uint64_t b) -> string {
        if (b >= 1024 * 1024) return to_string(b / (1024 * 1024)) + " MB";
        if (b >= 1024) return to_string(b / 1024) + " KB";
        return to_string(b) + " B";
    };
    auto max3 = [](double a, double b, double c) { return max(a, max(b, c)); };
    auto max2 = [](double a, double b) { return max(a, b); };

    // Offline bytes and module times come from P2 (dealer)
    uint64_t off_rect_b  = t2.p2_rect_cmp_bytes;
    uint64_t off_gamma_b = t2.p2_gamma_bytes;
    uint64_t off_dummy_b = t2.p2_dummy_bytes;
    uint64_t off_scmp_b  = t2.p2_scmp_bytes;
    uint64_t off_knn_b   = t2.p2_knn_prep_bytes;
    uint64_t total_off_b = off_rect_b + off_gamma_b + off_dummy_b + off_scmp_b + off_knn_b;
    double off_gen_t = t2.p2_rect_cmp_gen_ms + t2.p2_gamma_gen_ms + t2.p2_dummy_gen_ms + t2.p2_scmp_gen_ms;
    double off_e2e   = max3(s0.offline_wall_ms, s1.offline_wall_ms, t2.offline_wall_ms);

    // Online bytes (total network volume)
    uint64_t qdist_b        = 32ULL;
    uint64_t rect_b         = 224ULL * (uint64_t)R;
    uint64_t dpf_b          = 56ULL;
    uint64_t pidis_b        = 144ULL * (uint64_t)M;
    uint64_t dummy_b        = 32ULL  * (uint64_t)M;
    uint64_t layer1_b       = 48ULL  * (uint64_t)M;
    uint64_t layer2_b       = 48ULL  * (uint64_t)n_groups;
    uint64_t res_b          = 8ULL + 32ULL * (uint64_t)k;
    uint64_t knn_extract_b  = (32ULL + 96ULL * (uint64_t)vnmax) * (uint64_t)knn_rounds;
    uint64_t knn_pidis_b    = (112ULL * (uint64_t)vnmax) * (uint64_t)knn_rounds;
    uint64_t knn_dedup_b    = (80ULL * (uint64_t)vnmax + 16ULL * (uint64_t)k) * (uint64_t)knn_rounds;
    uint64_t knn_rank_b     = (32ULL * (uint64_t)cmax) * (uint64_t)knn_rounds;
    uint64_t total_on_b     = qdist_b + rect_b + dpf_b + pidis_b + dummy_b + layer1_b + layer2_b
                            + res_b + knn_extract_b + knn_pidis_b + knn_dedup_b + knn_rank_b;

    double on_e2e = max3(s0.online_wall_ms, s1.online_wall_ms, t2.online_wall_ms);

    cout << fixed << setprecision(3);
    cout << "\n========== P2 USER: AGGREGATED PERFORMANCE SUMMARY ==========" << endl;

    cout << "\n--- Offline Phase (P2 dealer) ---" << endl;
    cout << setw(18) << left << "Module" << setw(16) << "Time (ms)" << "Comm. volume" << endl;
    cout << string(50, '-') << endl;
    cout << setw(18) << "rect_cmp"     << setw(16) << t2.p2_rect_cmp_gen_ms << fmt_kb(off_rect_b)  << endl;
    cout << setw(18) << "gamma"        << setw(16) << t2.p2_gamma_gen_ms    << fmt_kb(off_gamma_b) << endl;
    cout << setw(18) << "dummy"        << setw(16) << t2.p2_dummy_gen_ms    << fmt_kb(off_dummy_b) << endl;
    cout << setw(18) << "scmp"         << setw(16) << t2.p2_scmp_gen_ms     << fmt_kb(off_scmp_b)  << endl;
    double knn_prep_gen_t = 0.0;
    for (double x : t2.knn_offline_p2_ms) knn_prep_gen_t += x;
    knn_prep_gen_t += t2.cand_rank_offline_ms;
    double total_gen_t = off_gen_t + knn_prep_gen_t;
    cout << setw(18) << "knn_prep"     << setw(16) << knn_prep_gen_t        << fmt_kb(off_knn_b)   << endl;
    cout << setw(18) << "P0 recv"      << setw(16) << s0.recv_prep_ms       << "-" << endl;
    cout << setw(18) << "P1 recv"      << setw(16) << s1.recv_prep_ms       << "-" << endl;
    cout << string(50, '-') << endl;
    cout << setw(18) << "Total gen"    << setw(16) << total_gen_t           << fmt_kb(total_off_b) << endl;
    cout << setw(18) << "Offline e2e"  << setw(16) << off_e2e               << "-" << endl;

    cout << "\n--- Online Phase (max across parties) ---" << endl;
    cout << setw(20) << left << "Module" << setw(14) << "Time (ms)" << setw(16) << "Comm." << "Rounds" << endl;
    cout << string(62, '-') << endl;
    cout << setw(20) << "query_distribution" << setw(14) << t2.query_distribution_ms << setw(16) << fmt_kb(qdist_b) << 1 << endl;
    cout << setw(20) << "rect_locate"        << setw(14) << max2(s0.rect_locate_ms, s1.rect_locate_ms) << setw(16) << fmt_kb(rect_b) << 3 << endl;
    cout << setw(20) << "dpf_extract"        << setw(14) << max2(s0.dpf_extract_ms, s1.dpf_extract_ms) << setw(16) << fmt_kb(dpf_b)   << 1 << endl;
    cout << setw(20) << "pidis"              << setw(14) << max2(s0.pidis_ms, s1.pidis_ms)             << setw(16) << fmt_kb(pidis_b) << 1 << endl;
    cout << setw(20) << "dummy_check"        << setw(14) << max2(s0.dummy_check_ms, s1.dummy_check_ms) << setw(16) << fmt_kb(dummy_b) << 1 << endl;
    cout << setw(20) << "layer1"             << setw(14) << max2(s0.layer1_ms, s1.layer1_ms)           << setw(16) << fmt_kb(layer1_b)<< 2 << endl;
    cout << setw(20) << "layer2"             << setw(14) << max2(s0.layer2_ms, s1.layer2_ms)           << setw(16) << fmt_kb(layer2_b)<< 2 << endl;
    cout << setw(20) << "result_reconstruct" << setw(14) << max3(s0.result_reconstruct_ms, s1.result_reconstruct_ms, t2.result_reconstruct_ms) << setw(16) << fmt_kb(res_b) << 1 << endl;
    if (knn_rounds > 0) {
        cout << setw(20) << "knn_extract"        << setw(14) << max2(s0.knn_extract_ms, s1.knn_extract_ms) << setw(16) << fmt_kb(knn_extract_b) << knn_rounds << endl;
        cout << setw(20) << "knn_pidis"          << setw(14) << max2(s0.knn_pidis_ms, s1.knn_pidis_ms)     << setw(16) << fmt_kb(knn_pidis_b)   << 2*knn_rounds << endl;
        cout << setw(20) << "knn_dedup"          << setw(14) << max2(s0.knn_dedup_ms, s1.knn_dedup_ms)     << setw(16) << fmt_kb(knn_dedup_b)   << 2*knn_rounds << endl;
        cout << setw(20) << "knn_rank"           << setw(14) << max2(s0.knn_rank_ms, s1.knn_rank_ms)       << setw(16) << fmt_kb(knn_rank_b)    << 2*knn_rounds << endl;
    }
    cout << string(62, '-') << endl;
    cout << setw(20) << "Total online"       << setw(14) << on_e2e << setw(16) << fmt_kb(total_on_b) << (k > 1 ? (11 + 7*knn_rounds) : 11) << endl;

    cout << "\n--- End-to-End Totals ---" << endl;
    cout << "  Offline e2e:  " << off_e2e << " ms, " << fmt_kb(total_off_b) << endl;
    cout << "  Online  e2e:  " << on_e2e  << " ms, " << fmt_kb(total_on_b)  << endl;
    cout << "  Total   e2e:  " << (off_e2e + on_e2e) << " ms, " << fmt_kb(total_off_b + total_on_b) << endl;
    cout << "========================================================" << endl;
}

string derive_vn_dataset(const string& rect_dataset) {
    // The AG share generator produces files named <rect_dataset>_ag_party_*.bin.
    return rect_dataset + "_ag";
}

NetworkConfig parse_args(int argc, char** argv) {
    NetworkConfig cfg;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--party" && i + 1 < argc) cfg.party = atoi(argv[++i]);
        else if (arg == "--p0_ip" && i + 1 < argc) cfg.p0_ip = argv[++i];
        else if (arg == "--p0_port_p1" && i + 1 < argc) cfg.p0_port_p1 = atoi(argv[++i]);
        else if (arg == "--p0_port_p2" && i + 1 < argc) cfg.p0_port_p2 = atoi(argv[++i]);
        else if (arg == "--p1_ip" && i + 1 < argc) cfg.p1_ip = argv[++i];
        else if (arg == "--p1_port_p2" && i + 1 < argc) cfg.p1_port_p2 = atoi(argv[++i]);
        else if (arg == "--data_dir" && i + 1 < argc) cfg.data_dir = argv[++i];
        else if (arg == "--scmpgroupsize" && i + 1 < argc) cfg.scmp_group_size = atoi(argv[++i]);
        else if (arg == "--dataset" && i + 1 < argc) cfg.dataset = argv[++i];
        else if (arg == "--k" && i + 1 < argc) cfg.k = atoi(argv[++i]);
        else if (arg == "--vn_dir" && i + 1 < argc) cfg.vn_dir = argv[++i];
        else if (arg == "--vn_dataset" && i + 1 < argc) cfg.vn_dataset = argv[++i];
        else if (arg == "--query_seed" && i + 1 < argc) cfg.query_seed = strtoull(argv[++i], nullptr, 10);
    }
    return cfg;
}

void print_usage(const char* prog) {
    cerr << "Usage (network mode):\n"
         << "  " << prog << " --party 0 --p0_port_p1 P01 --p0_port_p2 P02 [options]\n"
         << "  " << prog << " --party 1 --p0_ip IP0 --p0_port_p1 P01 --p1_port_p2 P12 [options]\n"
         << "  " << prog << " --party 2 --p0_ip IP0 --p0_port_p2 P02 --p1_ip IP1 --p1_port_p2 P12 [options]\n"
         << "Options:\n"
         << "  --scmpgroupsize G  group size for SCMP min (default 32)\n"
         << "  --data_dir PATH  data directory\n"
         << "  --k K            number of nearest neighbors (default 1)\n"
         << "  --vn_dir PATH    AG table data directory (default data_dir)\n"
         << "  --vn_dataset DS  AG dataset name (default derived from --dataset)\n"
         << "  --query_seed S   seed for P2 query generation (default 12345)\n";
}

struct PartyPeers {
    Peer* peer0 = nullptr;
    Peer* peer1 = nullptr;
    Peer* peer2 = nullptr;
    vector<unique_ptr<Peer>> owned;
};

int32_t bitlength = 64;
int party = 0;

PartyPeers setup_peers(const NetworkConfig& cfg) {
    PartyPeers peers;
    if (cfg.party == 0) {
        Peer* peer1 = nullptr;
        Peer* peer2 = nullptr;
        thread t1([&]() { peer1 = waitForPeer(cfg.p0_port_p1); });
        thread t2([&]() { peer2 = waitForPeer(cfg.p0_port_p2); });
        t1.join();
        t2.join();
        peers.peer1 = peer1;
        peers.peer2 = peer2;
        // P0-P1 socket: enlarge buffers to avoid 16KB send buffer bottleneck.
        peers.peer1->setSocketBufferSizes(256*1024, 256*1024);
    } else if (cfg.party == 1) {
        peers.peer0 = new Peer(cfg.p0_ip, cfg.p0_port_p1);
        peers.peer2 = waitForPeer(cfg.p1_port_p2);
        peers.owned.emplace_back(peers.peer0);
        // P1-P0 socket: enlarge buffers to avoid 16KB send buffer bottleneck.
        peers.peer0->setSocketBufferSizes(256*1024, 256*1024);
    } else if (cfg.party == 2) {
        Peer* peer0 = nullptr;
        Peer* peer1 = nullptr;
        thread t0([&]() { peer0 = new Peer(cfg.p0_ip, cfg.p0_port_p2); });
        thread t1([&]() { peer1 = new Peer(cfg.p1_ip, cfg.p1_port_p2); });
        t0.join();
        t1.join();
        peers.peer0 = peer0;
        peers.peer1 = peer1;
        peers.owned.emplace_back(peers.peer0);
        peers.owned.emplace_back(peers.peer1);
        // P2 does not participate in online P0-P1 communication; keep default buffers.
    }
    return peers;
}

// ============================================================================
// Main
// ============================================================================
int main(int argc, char** argv) {
    NetworkConfig cfg = parse_args(argc, argv);

    if (cfg.party < 0 || cfg.party > 2) {
        cerr << "This binary only supports network socket mode; run with --party 0/1/2" << endl;
        return 1;
    }
    cout << "=== Rect OiKNN End-to-End Network Mode (Party " << cfg.party << ") ===" << endl;

    // ── Load rect data ──
    BoundsShares bounds0, bounds1;
    RectDataShares p0s, p1s, p2s;
    int R = 0, M = 0;

    // Load both bounds files on every party so we can compute the data bounding box
    // for query generation (test harness only; real deployment would not do this).
    if (!load_bounds_file(cfg.data_dir + "/" + cfg.dataset + "_bounds_party_0.bin", bounds0)) return 1;
    if (!load_bounds_file(cfg.data_dir + "/" + cfg.dataset + "_bounds_party_1.bin", bounds1)) return 1;

    if (cfg.party == 0) {
        if (!load_gdata_file(cfg.data_dir + "/" + cfg.dataset + "_gdata_party_0.bin", p0s)) return 1;
        R = p0s.R; M = p0s.M;
    } else if (cfg.party == 1) {
        if (!load_gdata_file(cfg.data_dir + "/" + cfg.dataset + "_gdata_party_1.bin", p1s)) return 1;
        R = p1s.R; M = p1s.M;
    } else if (cfg.party == 2) {
        if (!load_gdata_file(cfg.data_dir + "/" + cfg.dataset + "_gdata_party_2.bin", p2s)) return 1;
        R = p2s.R; M = p2s.M;
    }

    int scmp_group_size = cfg.scmp_group_size;
    int n_groups = (M + scmp_group_size - 1) / scmp_group_size;
    cout << "  Loaded: R=" << R << ", M=" << M << ", n_groups=" << n_groups << endl;

    // ── Load AG table data (only needed for k > 1) ──
    VnDataShares vn0s, vn1s, vn2s;
    int vnmax = 0;
    string vn_dataset_name = cfg.vn_dataset.empty() ? derive_vn_dataset(cfg.dataset) : cfg.vn_dataset;
    string vn_dir_path = cfg.vn_dir.empty() ? cfg.data_dir : cfg.vn_dir;
    int vnN = 0;
    if (cfg.k > 1) {
        if (cfg.party == 0) {
            if (!load_vn_data_file(vn_dir_path + "/" + vn_dataset_name + "_party_0.bin", vn0s)) return 1;
            vnmax = vn0s.M; vnN = vn0s.N;
        } else if (cfg.party == 1) {
            if (!load_vn_data_file(vn_dir_path + "/" + vn_dataset_name + "_party_1.bin", vn1s)) return 1;
            vnmax = vn1s.M; vnN = vn1s.N;
        } else if (cfg.party == 2) {
            if (!load_vn_data_file(vn_dir_path + "/" + vn_dataset_name + "_party_2.bin", vn2s)) return 1;
            vnmax = vn2s.M; vnN = vn2s.N;
        }
        cout << "  Loaded AG: rows=" << vnN << ", agSize=" << vnmax << " (dataset " << vn_dataset_name << ")" << endl;
    }

    // ── Init crypto ──
    fss_init();
    init_fixed_key();

    // ── Query point q (random, inside the data bounding box) ──
    uint64_t min_x = UINT64_MAX, max_x = 0, min_y = UINT64_MAX, max_y = 0;
    for (int r = 0; r < R; ++r) {
        uint64_t rxmin = bounds0.xmin[r] + bounds1.xmin[r];
        uint64_t rxmax = bounds0.xmax[r] + bounds1.xmax[r];
        uint64_t rymin = bounds0.ymin[r] + bounds1.ymin[r];
        uint64_t rymax = bounds0.ymax[r] + bounds1.ymax[r];
        if (rxmin < min_x) min_x = rxmin;
        if (rxmax > max_x) max_x = rxmax;
        if (rymin < min_y) min_y = rymin;
        if (rymax > max_y) max_y = rymax;
    }
    // Query point q will be generated by P2 (user) and secret-shared to P0/P1
    uint64_t qx_plain = 0, qy_plain = 0;
    uint64_t qx_0 = 0, qx_1 = 0, qy_0 = 0, qy_1 = 0;

    cout << "  Data bounds: x=[" << min_x << "," << max_x << "], y=[" << min_y << "," << max_y << "]" << endl;

    // ── DPF parameters (rect) ──
    int dpf_bin = 0; while ((1 << dpf_bin) < R) ++dpf_bin;
    int dpf_domain = 1 << dpf_bin;
    cout << "  DPF domain: " << dpf_domain << " (bin=" << dpf_bin << ")" << endl;

    // ── DPF parameters (VN row extraction) ──
    int dpf_bin_vn = 0; while ((1 << dpf_bin_vn) < vnN) ++dpf_bin_vn;
    int dpf_domain_vn = 1 << dpf_bin_vn;
    cout << "  VN DPF domain: " << dpf_domain_vn << " (bin=" << dpf_bin_vn << ")" << endl;

    // PRNG for protocol randomness (NOT the query; query is generated by P2 in online phase)
    std::mt19937_64 rng(12345);

    // ── Random betas for rect DPF (2-party shares) ──
    uint64_t beta0 = rng() % dpf_domain, beta1 = rng() % dpf_domain, beta2 = rng() % dpf_domain;
    uint64_t b0_1 = rng(), b0_2 = (beta0 - b0_1);
    uint64_t b1_0 = rng(), b1_2 = (beta1 - b1_0);
    uint64_t b2_0 = rng(), b2_1 = (beta2 - b2_0);
    uint64_t alpha_0 = rng();
    uint64_t alpha_1 = 0; // will be set after rect location

    // ── Random betas for VN RSS component DPFs (one set per kNN round) ──
    // beta01: DPF for s01 component (known to P0/P1, dealer P2)
    // beta12: DPF for s12 component (known to P1/P2, dealer P0)
    // beta20: DPF for s20 component (known to P2/P0, dealer P1)
    vector<uint64_t> beta01_vn, beta12_vn, beta20_vn;
    if (cfg.k > 1) {
        int rounds = cfg.k - 1;
        beta01_vn.resize(rounds); beta12_vn.resize(rounds); beta20_vn.resize(rounds);
        for (int t = 0; t < rounds; ++t) {
            beta01_vn[t] = rng() % dpf_domain_vn;
            beta12_vn[t] = rng() % dpf_domain_vn;
            beta20_vn[t] = rng() % dpf_domain_vn;
        }
    }

    // ── PiDis offline preprocessing (rect) ──
    PiDisPreproc pp;
    pp.alpha_x.resize(M); pp.alpha_y.resize(M);
    pp.beta_x.resize(M);  pp.beta_y.resize(M);
    for (int k = 0; k < M; ++k) {
        pp.alpha_x[k] = rng(); pp.alpha_y[k] = rng();
        pp.beta_x[k]  = rng(); pp.beta_y[k]  = rng();
    }

    // ── PiDis offline preprocessing (kNN rounds) ──
    int rounds = cfg.k - 1;
    vector<KnnRoundPreproc> knn_pp;
    if (cfg.k > 1) {
        knn_pp.resize(rounds);
        for (int t = 0; t < rounds; ++t) {
            auto& rp = knn_pp[t];
            rp.pp.alpha_x.resize(vnmax); rp.pp.alpha_y.resize(vnmax);
            rp.pp.beta_x.resize(vnmax);  rp.pp.beta_y.resize(vnmax);
            for (int k = 0; k < vnmax; ++k) {
                rp.pp.alpha_x[k] = rng(); rp.pp.alpha_y[k] = rng();
                rp.pp.beta_x[k]  = rng(); rp.pp.beta_y[k]  = rng();
            }
        }
    }

    // ── Two-layer SCMP min preprocessing ──
    TwoLayerMinPreproc scmp_pp;
    scmp_pp.groups.resize(n_groups);
    for (int g = 0; g < n_groups; ++g) {
        int gn = min(scmp_group_size, M - g * scmp_group_size);
        scmp_pp.groups[g].n = gn;
        scmp_pp.groups[g].perm.resize(gn);
        scmp_pp.groups[g].r0_dis.resize(gn); scmp_pp.groups[g].r1_dis.resize(gn);
        scmp_pp.groups[g].r0_idx.resize(gn); scmp_pp.groups[g].r1_idx.resize(gn);
        for (int i = 0; i < gn; ++i) scmp_pp.groups[g].perm[i] = i;
        for (int i = gn-1; i > 0; --i) { int j = rng() % (i+1); swap(scmp_pp.groups[g].perm[i], scmp_pp.groups[g].perm[j]); }
        for (int i = 0; i < gn; ++i) {
            scmp_pp.groups[g].r0_dis[i] = rng(); scmp_pp.groups[g].r1_dis[i] = rng();
            scmp_pp.groups[g].r0_idx[i] = rng(); scmp_pp.groups[g].r1_idx[i] = rng();
        }
    }
    int top_n = n_groups;
    scmp_pp.top.n = top_n;
    scmp_pp.top.perm.resize(top_n);
    scmp_pp.top.r0_dis.resize(top_n); scmp_pp.top.r1_dis.resize(top_n);
    scmp_pp.top.r0_idx.resize(top_n); scmp_pp.top.r1_idx.resize(top_n);
    for (int i = 0; i < top_n; ++i) scmp_pp.top.perm[i] = i;
    for (int i = top_n-1; i > 0; --i) { int j = rng() % (i+1); swap(scmp_pp.top.perm[i], scmp_pp.top.perm[j]); }
    for (int i = 0; i < top_n; ++i) {
        scmp_pp.top.r0_dis[i] = rng(); scmp_pp.top.r1_dis[i] = rng();
        scmp_pp.top.r0_idx[i] = rng(); scmp_pp.top.r1_idx[i] = rng();
    }

    // ── kNN candidate-set SCMP ranking preprocessing ──
    ScmpGroupPreproc cand_pp;
    int cmax = 1; // will be set even for k=1 to avoid unused warnings
    if (cfg.k > 1) {
        cmax = cfg.k + vnmax;
        cand_pp.n = cmax;
        cand_pp.perm.resize(cmax);
        cand_pp.r0_dis.resize(cmax); cand_pp.r1_dis.resize(cmax);
        for (int i = 0; i < cmax; ++i) cand_pp.perm[i] = i;
        for (int i = cmax-1; i > 0; --i) { int j = rng() % (i+1); swap(cand_pp.perm[i], cand_pp.perm[j]); }
        for (int i = 0; i < cmax; ++i) {
            cand_pp.r0_dis[i] = rng(); cand_pp.r1_dis[i] = rng();
        }

        // Pre-size SCMP/candidate key vectors so the in-place key generation
        // helpers can write without allocating.
        for (int t = 0; t < rounds; ++t) {
            auto& rp = knn_pp[t];
            rp.pp.gamma_x.resize(vnmax); rp.pp.gamma_y.resize(vnmax);
            rp.pp.gamma_x_sq.resize(vnmax); rp.pp.gamma_y_sq.resize(vnmax);
            rp.dc_keys0.resize(vnmax); rp.dc_keys1.resize(vnmax);
            int k_ref = cfg.k;
            rp.dedup_alpha0.resize(vnmax); rp.dedup_alpha1.resize(vnmax);
            rp.dedup_beta0.resize(k_ref);  rp.dedup_beta1.resize(k_ref);
            rp.dedup_dpf0.assign(vnmax, vector<MiniDPFKey>(k_ref));
            rp.dedup_dpf1.assign(vnmax, vector<MiniDPFKey>(k_ref));
            rp.sel_idx_u0.resize(vnmax); rp.sel_idx_v0.resize(vnmax); rp.sel_idx_w0.resize(vnmax);
            rp.sel_idx_u1.resize(vnmax); rp.sel_idx_v1.resize(vnmax); rp.sel_idx_w1.resize(vnmax);
            rp.sel_dis_u0.resize(vnmax); rp.sel_dis_v0.resize(vnmax); rp.sel_dis_w0.resize(vnmax);
            rp.sel_dis_u1.resize(vnmax); rp.sel_dis_v1.resize(vnmax); rp.sel_dis_w1.resize(vnmax);
        }
        {
            int total_pairs = cand_pp.n * (cand_pp.n - 1);
            cand_pp.keys0.resize(total_pairs);
            cand_pp.keys1.resize(total_pairs);
            cand_pp.rout_vec.resize(total_pairs);
            for (int i = 0; i < total_pairs; ++i) {
                cand_pp.keys0[i].dualDcf.dcf.cw.resize(64);
                cand_pp.keys0[i].dualDcf.dcf.v.resize(64);
                cand_pp.keys1[i].dualDcf.dcf.cw.resize(64);
                cand_pp.keys1[i].dualDcf.dcf.v.resize(64);
            }
        }
        for (int g = 0; g < n_groups; ++g) {
            int gn = scmp_pp.groups[g].n;
            int total_pairs = gn * (gn - 1);
            scmp_pp.groups[g].keys0.resize(total_pairs);
            scmp_pp.groups[g].keys1.resize(total_pairs);
            scmp_pp.groups[g].rout_vec.resize(total_pairs);
            for (int i = 0; i < total_pairs; ++i) {
                scmp_pp.groups[g].keys0[i].dualDcf.dcf.cw.resize(64);
                scmp_pp.groups[g].keys0[i].dualDcf.dcf.v.resize(64);
                scmp_pp.groups[g].keys1[i].dualDcf.dcf.cw.resize(64);
                scmp_pp.groups[g].keys1[i].dualDcf.dcf.v.resize(64);
            }
        }
        {
            int gn = scmp_pp.top.n;
            int total_pairs = gn * (gn - 1);
            scmp_pp.top.keys0.resize(total_pairs);
            scmp_pp.top.keys1.resize(total_pairs);
            scmp_pp.top.rout_vec.resize(total_pairs);
            for (int i = 0; i < total_pairs; ++i) {
                scmp_pp.top.keys0[i].dualDcf.dcf.cw.resize(64);
                scmp_pp.top.keys0[i].dualDcf.dcf.v.resize(64);
                scmp_pp.top.keys1[i].dualDcf.dcf.cw.resize(64);
                scmp_pp.top.keys1[i].dualDcf.dcf.v.resize(64);
            }
        }
    }

    cout << "  Preprocessing randomness done." << endl;

    // Shared result containers
    Timing timing;
    uint64_t final_min_dis_0 = 0, final_min_dis_1 = 0;
    uint64_t final_min_idx_0 = 0, final_min_idx_1 = 0;
    uint64_t final_min_g_0   = 0, final_min_g_1   = 0;
    vector<uint64_t> topk_idx_0, topk_dis_0, topk_g_0, topk_idx_1, topk_dis_1, topk_g_1;

    // DPF extraction outputs
    vector<uint64_t> p0_idx(M), p0_x(M), p0_y(M), p0_g(M);
    vector<uint64_t> p1_idx(M), p1_x(M), p1_y(M), p1_g(M);
    vector<uint64_t> p2_idx(M), p2_x(M), p2_y(M), p2_g(M);
    // After PiDis
    vector<uint64_t> dis_0(M), dis_1(M);
    // After layer-1 min extraction
    vector<uint64_t> l1_dis_0(n_groups), l1_dis_1(n_groups);
    vector<uint64_t> l1_idx_0(n_groups), l1_idx_1(n_groups);

    // ── Thread P0 ──
    auto run_party0 = [&](Peer* peer_p1, Peer* peer_p2) {
        auto t_start = chrono::high_resolution_clock::now();

        // === Phase 0: Offline Preprocessing ===
        cerr << "P0 Phase 0 start" << endl;
        auto t_offline_start = chrono::high_resolution_clock::now();
        auto t_p0_prep0 = t_offline_start;
        // Synchronized offline start barrier (include this in offline time)
        peer_p1->sync();
        peer_p2->sync();
        cerr << "P0 offline start sync done" << endl;
        auto dpf_0 = keygen_dpf_fixedkey(dpf_bin, 64, beta0, 1);
        cerr << "P0 dpf_0 gen done" << endl;
        MiniDPFKey dpf_1_first, dpf_2_first;
        send_dpf_key(peer_p1->sendsocket, dpf_0.first);
        send_dpf_key(peer_p2->sendsocket, dpf_0.second);
        cerr << "P0 dpf_0 sent" << endl;
        recv_dpf_key(peer_p1->recvsocket, dpf_1_first);
        recv_dpf_key(peer_p2->recvsocket, dpf_2_first);
        cerr << "P0 dpf recv done" << endl;

        // Receive rect cmp/mul keys from P2
        cerr << "P0 recv rect keys start" << endl;
        vector<RectCmpKeys> cmp_keys0;
        RectMulKeys mul_keys0;
        recv_rect_cmp_keys(peer_p2->recvsocket, cmp_keys0, R);
        recv_rect_mul_keys(peer_p2->recvsocket, mul_keys0, R);
        cerr << "P0 rect keys recv done" << endl;

        // Receive PiDis gamma shares from P2
        cerr << "P0 recv gamma start" << endl;
        vector<uint64_t> gamma_x_0(M), gamma_y_0(M);
        vector<uint64_t> gamma_x_sq_0(M), gamma_y_sq_0(M);
        vector<uint64_t> alpha_x_0(M), alpha_y_0(M);
        recv_all(peer_p2->recvsocket, (char*)gamma_x_0.data(), M * 8);
        recv_all(peer_p2->recvsocket, (char*)gamma_y_0.data(), M * 8);
        recv_all(peer_p2->recvsocket, (char*)gamma_x_sq_0.data(), M * 8);
        recv_all(peer_p2->recvsocket, (char*)gamma_y_sq_0.data(), M * 8);
        recv_all(peer_p2->recvsocket, (char*)alpha_x_0.data(), M * 8);
        recv_all(peer_p2->recvsocket, (char*)alpha_y_0.data(), M * 8);
        cerr << "P0 gamma recv done" << endl;

        // Receive dummy-check keys from P2
        cerr << "P0 recv dummy check start" << endl;
        vector<DummyCheckKey> dc_keys0(M);
        recv_dummy_check_keys(peer_p2->recvsocket, dc_keys0.data(), M);
        cerr << "P0 dummy check recv done" << endl;

        // Receive SCMP keys from P2
        cerr << "P0 recv SCMP start" << endl;
        for (int g = 0; g < n_groups; ++g) {
            int gn = scmp_pp.groups[g].n;
            int total_pairs = gn * (gn - 1);
            scmp_pp.groups[g].keys0.resize(total_pairs);
            scmp_pp.groups[g].rout_vec.resize(total_pairs);
            recv_scmp_keys(peer_p2->recvsocket, scmp_pp.groups[g].keys0.data(), total_pairs);
            recv_all(peer_p2->recvsocket, (char*)scmp_pp.groups[g].rout_vec.data(), total_pairs * 8);
        }
        {
            int gn = scmp_pp.top.n;
            int total_pairs = gn * (gn - 1);
            scmp_pp.top.keys0.resize(total_pairs);
            scmp_pp.top.rout_vec.resize(total_pairs);
            recv_scmp_keys(peer_p2->recvsocket, scmp_pp.top.keys0.data(), total_pairs);
            recv_all(peer_p2->recvsocket, (char*)scmp_pp.top.rout_vec.data(), total_pairs * 8);
        }
        cerr << "P0 recv SCMP done" << endl;

        // Receive kNN keys from P2
        vector<vector<MiniDPFKey>> vn_dpf_keys0;
        if (cfg.k > 1) {
            cerr << "P0 recv kNN keys start" << endl;
            // vn_dpf_keys0[t][0] = s01 first half (SERVER0 with P1)
            // vn_dpf_keys0[t][1] = s20 second half (SERVER1 with P2)
            vn_dpf_keys0.resize(rounds, vector<MiniDPFKey>(2));

            // P0 is dealer for s12 DPFs (P1/P2 hold s12 matrix)
            timing.knn_offline_p0_ms.assign(rounds, 0.0);
            vector<vector<MiniDPFKey>> s12_keys(rounds, vector<MiniDPFKey>(2));
            for (int t = 0; t < rounds; ++t) {
                auto t_s12_0 = chrono::high_resolution_clock::now();
                auto d12 = keygen_dpf_fixedkey(dpf_bin_vn, 64, beta12_vn[t], 1);
                s12_keys[t][0] = d12.first;   // to P1 (SERVER0)
                s12_keys[t][1] = d12.second;  // to P2 (SERVER1)
                auto t_s12_1 = chrono::high_resolution_clock::now();
                timing.knn_offline_p0_ms[t] += chrono::duration<double, milli>(t_s12_1 - t_s12_0).count();
            }

            thread send_s12([&]() {
                for (int t = 0; t < rounds; ++t) {
                    send_dpf_key(peer_p1->sendsocket, s12_keys[t][0]);
                    send_dpf_key(peer_p2->sendsocket, s12_keys[t][1]);
                }
            });
            thread recv_s01_s20([&]() {
                for (int t = 0; t < rounds; ++t) {
                    recv_dpf_key(peer_p2->recvsocket, vn_dpf_keys0[t][0]); // s01 from P2
                    recv_dpf_key(peer_p1->recvsocket, vn_dpf_keys0[t][1]); // s20 from P1
                }
            });
            send_s12.join();
            recv_s01_s20.join();

            for (int t = 0; t < rounds; ++t) {
                auto t_off0 = chrono::high_resolution_clock::now();
                auto& rp = knn_pp[t];
                rp.pp.gamma_x.resize(vnmax); rp.pp.gamma_y.resize(vnmax);
                rp.pp.gamma_x_sq.resize(vnmax); rp.pp.gamma_y_sq.resize(vnmax);
                vector<uint64_t> gamma_x_0(vnmax), gamma_y_0(vnmax);
                vector<uint64_t> gamma_x_sq_0(vnmax), gamma_y_sq_0(vnmax);
                recv_all(peer_p2->recvsocket, (char*)gamma_x_0.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)gamma_y_0.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)gamma_x_sq_0.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)gamma_y_sq_0.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)rp.pp.alpha_x.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)rp.pp.alpha_y.data(), vnmax * 8);
                for (int k = 0; k < vnmax; ++k) {
                    rp.pp.gamma_x[k] = gamma_x_0[k];
                    rp.pp.gamma_y[k] = gamma_y_0[k];
                    rp.pp.gamma_x_sq[k] = gamma_x_sq_0[k];
                    rp.pp.gamma_y_sq[k] = gamma_y_sq_0[k];
                }
                rp.dc_keys0.resize(vnmax);
                cerr << "P0 about to recv " << vnmax << " dummy check keys for round " << t << endl;
                recv_dummy_check_keys(peer_p2->recvsocket, rp.dc_keys0.data(), vnmax);
                cerr << "P0 received dummy check keys for round " << t << endl;

                // Receive secure batch dedup keys
                int k_ref = cfg.k;
                rp.dedup_alpha0.resize(vnmax); rp.dedup_beta0.resize(k_ref);
                rp.dedup_dpf0.assign(vnmax, vector<MiniDPFKey>(k_ref));
                rp.sel_idx_u0.resize(vnmax); rp.sel_idx_v0.resize(vnmax); rp.sel_idx_w0.resize(vnmax);
                rp.sel_dis_u0.resize(vnmax); rp.sel_dis_v0.resize(vnmax); rp.sel_dis_w0.resize(vnmax);
                recv_all(peer_p2->recvsocket, (char*)rp.dedup_alpha0.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)rp.dedup_beta0.data(),  k_ref * 8);
                for (int i = 0; i < vnmax; ++i)
                    for (int j = 0; j < k_ref; ++j)
                        recv_dpf_key(peer_p2->recvsocket, rp.dedup_dpf0[i][j]);
                recv_all(peer_p2->recvsocket, (char*)rp.sel_idx_u0.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)rp.sel_idx_v0.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)rp.sel_idx_w0.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)rp.sel_dis_u0.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)rp.sel_dis_v0.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)rp.sel_dis_w0.data(), vnmax * 8);

                auto t_off1 = chrono::high_resolution_clock::now();
                timing.knn_offline_p0_ms[t] += chrono::duration<double, milli>(t_off1 - t_off0).count();
            }
            {
                int gn = cand_pp.n;
                int total_pairs = gn * (gn - 1);
                cand_pp.keys0.resize(total_pairs);
                cand_pp.rout_vec.resize(total_pairs);
                recv_scmp_keys(peer_p2->recvsocket, cand_pp.keys0.data(), total_pairs);
                recv_all(peer_p2->recvsocket, (char*)cand_pp.rout_vec.data(), total_pairs * 8);
            }
            cerr << "P0 recv kNN keys done" << endl;
        }

        auto t_p0_prep1 = chrono::high_resolution_clock::now();
        timing.p0_recv_prep_ms = chrono::duration<double, milli>(t_p0_prep1 - t_p0_prep0).count();
        cerr << "P0 Phase 0 done" << endl;

        // === Offline barrier: wait for all parties to finish offline ===
        {
            auto t_sync0 = chrono::high_resolution_clock::now();
            peer_p1->sync();
            peer_p2->sync();
            auto t_offline_end = chrono::high_resolution_clock::now();
            timing.p0_recv_prep_ms += chrono::duration<double, milli>(t_offline_end - t_sync0).count();
            timing.offline_wall_ms = chrono::duration<double, milli>(t_offline_end - t_offline_start).count();
            cerr << "P0 offline sync done" << endl;
        }

        // === Online start: receive query shares from P2 (user) ===
        auto t_online_start = chrono::high_resolution_clock::now();
        {
            uint64_t qshares[2];
            recv_all(peer_p2->recvsocket, (char*)qshares, 16);
            qx_0 = qshares[0];
            qy_0 = qshares[1];
            timing.query_distribution_ms = 0; // measured on P2
            timing.query_distribution_bytes = 16;
        }

        // === Phase 1: Rect Location ===
        auto t_rl0 = chrono::high_resolution_clock::now();
        uint64_t alpha_div_0 = 0;
        rect_locate_online(0, R, cmp_keys0, mul_keys0, bounds0, qx_0, qy_0, alpha_div_0,
                           peer_p1->sendsocket, peer_p1->recvsocket);
        auto t_rl1 = chrono::high_resolution_clock::now();
        timing.rect_locate_ms = chrono::duration<double, milli>(t_rl1 - t_rl0).count();
        timing.rect_locate_bytes = 3 * (4*R*8 + 2*R*8 + R*8); // 3 rounds, approximate
        cerr << "P0 rect locate done: alpha=" << alpha_div_0 << endl;
        alpha_0 = alpha_div_0;

        // === Phase 2: DPF Extraction ===
        auto t_dpf0 = chrono::high_resolution_clock::now();
        {
            uint64_t msg_p0_to_p1[2];
            msg_p0_to_p1[0] = beta0 - alpha_0;
            msg_p0_to_p1[1] = b2_0 - alpha_0;
            uint64_t msg_p0_to_p2 = -alpha_0;
            uint64_t msg_p1_to_p0[2];
            thread dpf_sender0([&]() {
                send_all(peer_p1->sendsocket, (char*)msg_p0_to_p1, 16);
                send_all(peer_p2->sendsocket, (char*)&msg_p0_to_p2, 8);
            });
            recv_all(peer_p1->recvsocket, (char*)msg_p1_to_p0, 16);
            dpf_sender0.join();

            int delta1 = (int)((msg_p1_to_p0[0] - alpha_0) % dpf_domain);
            int delta2 = (int)((msg_p1_to_p0[1] + b2_0 - alpha_0) % dpf_domain);
            if (delta1 < 0) delta1 += dpf_domain;
            if (delta2 < 0) delta2 += dpf_domain;

            vector<uint64_t> v1_0(dpf_domain), v2_0(dpf_domain);
            eval_full_domain_dpf_scalar(SERVER0, dpf_1_first, v1_0.data(), dpf_domain);
            eval_full_domain_dpf_scalar(SERVER0, dpf_2_first, v2_0.data(), dpf_domain);

            vector<uint64_t> dpA_idx(M), dpB_idx(M);
            vector<uint64_t> dpA_x(M), dpB_x(M);
            vector<uint64_t> dpA_y(M), dpB_y(M);
            vector<uint64_t> dpA_g(M), dpB_g(M);
            dot_product_shifted(v2_0.data(), delta2, p0s.idx[0].data(), dpA_idx.data(), dpf_domain, M, R);
            dot_product_shifted(v1_0.data(), delta1, p0s.idx[1].data(), dpB_idx.data(), dpf_domain, M, R);
            dot_product_shifted(v2_0.data(), delta2, p0s.x[0].data(),  dpA_x.data(),  dpf_domain, M, R);
            dot_product_shifted(v1_0.data(), delta1, p0s.x[1].data(),  dpB_x.data(),  dpf_domain, M, R);
            dot_product_shifted(v2_0.data(), delta2, p0s.y[0].data(),  dpA_y.data(),  dpf_domain, M, R);
            dot_product_shifted(v1_0.data(), delta1, p0s.y[1].data(),  dpB_y.data(),  dpf_domain, M, R);
            dot_product_shifted(v2_0.data(), delta2, p0s.g[0].data(),  dpA_g.data(),  dpf_domain, M, R);
            dot_product_shifted(v1_0.data(), delta1, p0s.g[1].data(),  dpB_g.data(),  dpf_domain, M, R);

            for (int k = 0; k < M; ++k) {
                p0_idx[k] = (dpA_idx[k] + dpB_idx[k]);
                p0_x[k]   = (dpA_x[k]   + dpB_x[k]);
                p0_y[k]   = (dpA_y[k]   + dpB_y[k]);
                p0_g[k]   = (dpA_g[k]   + dpB_g[k]);
            }
            auto t_dpf1 = chrono::high_resolution_clock::now();
            timing.dpf_extract_ms = chrono::duration<double, milli>(t_dpf1 - t_dpf0).count();
            timing.dpf_extract_bytes = 16 + 8 + 16 + 16;
        }

        // === Phase 3: PiDis + Dummy Check Round 1 ===
        auto t_round10 = chrono::high_resolution_clock::now();
        vector<uint64_t> idx_2(M);
        vector<uint64_t> g_2(M);
        vector<uint64_t> is_dummy_0(M);
        vector<uint64_t> diff_0(M);
        {
            vector<uint64_t> m_idx_0(M);
            vector<uint64_t> m0_x(M), m0_y(M);
            for (int k = 0; k < M; ++k) {
                m_idx_0[k] = p0_idx[k] + dc_keys0[k].a_share;
                m0_x[k] = p0_x[k] - qx_0 + alpha_x_0[k];
                m0_y[k] = p0_y[k] - qy_0 + alpha_y_0[k];
            }
            vector<uint64_t> m_idx_1(M);
            vector<uint64_t> m1_x(M), m1_y(M);
            vector<uint64_t> m2_x(M), m2_y(M);
            vector<uint64_t> c2(M), cg(M);
            thread pidis_sender0([&]() {
                send_all(peer_p1->sendsocket, (char*)m_idx_0.data(), M * 8);
                send_all(peer_p1->sendsocket, (char*)m0_x.data(), M * 8);
                send_all(peer_p1->sendsocket, (char*)m0_y.data(), M * 8);
            });
            thread pidis_recvp2_0([&]() {
                recv_all(peer_p2->recvsocket, (char*)m2_x.data(), M * 8);
                recv_all(peer_p2->recvsocket, (char*)m2_y.data(), M * 8);
                recv_all(peer_p2->recvsocket, (char*)idx_2.data(), M * 8);
                recv_all(peer_p2->recvsocket, (char*)g_2.data(), M * 8);
                recv_all(peer_p2->recvsocket, (char*)c2.data(), M * 8);
                recv_all(peer_p2->recvsocket, (char*)cg.data(), M * 8);
            });
            recv_all(peer_p1->recvsocket, (char*)m_idx_1.data(), M * 8);
            recv_all(peer_p1->recvsocket, (char*)m1_x.data(), M * 8);
            recv_all(peer_p1->recvsocket, (char*)m1_y.data(), M * 8);
            pidis_recvp2_0.join();
            pidis_sender0.join();

            auto t_comm1 = chrono::high_resolution_clock::now();
            timing.pidis_comm_ms = chrono::duration<double, milli>(t_comm1 - t_round10).count();

            for (int k = 0; k < M; ++k) {
                uint64_t tx = m0_x[k] + m1_x[k] + m2_x[k];
                uint64_t ty = m0_y[k] + m1_y[k] + m2_y[k];
                uint64_t term_x = (uint64_t)(-2 * (__uint128_t)gamma_x_0[k] * tx) + gamma_x_sq_0[k];
                uint64_t term_y = (uint64_t)(-2 * (__uint128_t)gamma_y_0[k] * ty) + gamma_y_sq_0[k];
                dis_0[k] = term_x + term_y;
            }

                    for (int k = 0; k < M; ++k) {
                uint64_t idx_plus_a = m_idx_0[k] + m_idx_1[k] + idx_2[k];
                uint64_t x = idx_plus_a - DUMMY_IDX;
                is_dummy_0[k] = eval_mini_dpf(0, dc_keys0[k].dpf, x);
            }

            const uint64_t MAX_DIS = 0x7FFFFFFFFFFFFFFFULL;
            for (int k = 0; k < M; ++k) {
                diff_0[k] = MAX_DIS - dis_0[k];
            }

            auto t_local1 = chrono::high_resolution_clock::now();
            timing.pidis_local_ms = chrono::duration<double, milli>(t_local1 - t_comm1).count();
            timing.pidis_bytes = M * 32;

            // Round 2: Beaver triple online (select)
            vector<uint64_t> alpha_0(M), beta_0(M);
            for (int k = 0; k < M; ++k) {
                alpha_0[k] = is_dummy_0[k] - dc_keys0[k].u;
                beta_0[k] = diff_0[k] - dc_keys0[k].v;
            }
            vector<uint64_t> alpha_1(M), beta_1(M);
            thread dc_sender0([&]() {
                send_all(peer_p1->sendsocket, (char*)alpha_0.data(), M * 8);
                send_all(peer_p1->sendsocket, (char*)beta_0.data(), M * 8);
            });
            recv_all(peer_p1->recvsocket, (char*)alpha_1.data(), M * 8);
            recv_all(peer_p1->recvsocket, (char*)beta_1.data(), M * 8);
            dc_sender0.join();
            auto t_dc_r2 = chrono::high_resolution_clock::now();

            for (int k = 0; k < M; ++k) {
                uint64_t alpha = alpha_0[k] + alpha_1[k];
                uint64_t beta = beta_0[k] + beta_1[k];
                uint64_t prod_0 = (uint64_t)((__uint128_t)alpha * beta)
                                + (uint64_t)((__uint128_t)alpha * dc_keys0[k].v)
                                + (uint64_t)((__uint128_t)beta * dc_keys0[k].u)
                                + dc_keys0[k].w;
                dis_0[k] += prod_0;
            }

            // Convert 3P-ASS idx/g to 2P-ASS for SCMP min
            for (int k = 0; k < M; ++k) {
                p0_idx[k] += c2[k];  // p0_idx = [a]_0 + c
                p0_g[k]   += cg[k];  // p0_g   = [a]_0 + c
            }
            auto t_dc1 = chrono::high_resolution_clock::now();
            timing.dummy_check_comm_ms = chrono::duration<double, milli>(t_dc_r2 - t_local1).count();
            timing.dummy_check_local_ms = chrono::duration<double, milli>(t_dc1 - t_dc_r2).count();
            timing.dummy_check_bytes = M * 32;
        }

        // === Phase 4: Two-layer SCMP Min ===
        vector<uint64_t> group_min_dis(n_groups), group_min_idx(n_groups), group_min_g(n_groups);

        // Layer 1
        auto t_l10 = chrono::high_resolution_clock::now();
        {
            vector<vector<uint64_t>> z_dis_all(n_groups), z_idx_all(n_groups);
            for (int g = 0; g < n_groups; ++g) {
                const auto& gp = scmp_pp.groups[g];
                int gn = gp.n;
                z_dis_all[g].resize(gn);
                z_idx_all[g].resize(gn);
                for (int i = 0; i < gn; ++i) {
                    int src = g * scmp_group_size + gp.perm[i];
                    z_dis_all[g][i] = (dis_0[src] + gp.r0_dis[i]);
                    z_idx_all[g][i] = (p0_idx[src] + gp.r0_idx[i]);
                }
            }
            vector<vector<uint64_t>> z_dis_1_all(n_groups), z_idx_1_all(n_groups);
            thread l1_z_sender0([&]() {
                for (int g = 0; g < n_groups; ++g) {
                    int gn = z_dis_all[g].size();
                    send_all(peer_p1->sendsocket, (char*)z_dis_all[g].data(), gn * 8);
                    send_all(peer_p1->sendsocket, (char*)z_idx_all[g].data(), gn * 8);
                }
            });
            for (int g = 0; g < n_groups; ++g) {
                int gn = z_dis_all[g].size();
                z_dis_1_all[g].resize(gn);
                z_idx_1_all[g].resize(gn);
                recv_all(peer_p1->recvsocket, (char*)z_dis_1_all[g].data(), gn * 8);
                recv_all(peer_p1->recvsocket, (char*)z_idx_1_all[g].data(), gn * 8);
            }
            l1_z_sender0.join();
            vector<vector<uint64_t>> y_dis_all(n_groups);
            for (int g = 0; g < n_groups; ++g) {
                int gn = z_dis_all[g].size();
                y_dis_all[g].resize(gn);
                for (int i = 0; i < gn; ++i) {
                    y_dis_all[g][i] = z_dis_all[g][i] + z_dis_1_all[g][i];
                }
            }
            vector<vector<uint64_t>> rank_shares_all(n_groups);
            for (int g = 0; g < n_groups; ++g) {
                const auto& gp = scmp_pp.groups[g];
                int gn = gp.n;
                rank_shares_all[g].resize(gn);
                secure_rank_core(0, gn, 64, 64, gp.keys0.data(), rank_shares_all[g].data(), y_dis_all[g].data());
            }
            vector<vector<uint64_t>> rank_shares_1_all(n_groups);
            thread l1_rank_sender0([&]() {
                for (int g = 0; g < n_groups; ++g) {
                    int gn = rank_shares_all[g].size();
                    send_all(peer_p1->sendsocket, (char*)rank_shares_all[g].data(), gn * 8);
                }
            });
            for (int g = 0; g < n_groups; ++g) {
                int gn = rank_shares_all[g].size();
                rank_shares_1_all[g].resize(gn);
                recv_all(peer_p1->recvsocket, (char*)rank_shares_1_all[g].data(), gn * 8);
            }
            l1_rank_sender0.join();
            for (int g = 0; g < n_groups; ++g) {
                const auto& gp = scmp_pp.groups[g];
                int gn = gp.n;
                vector<int> ranks(gn);
                reconstruct_rank(gn, 64, rank_shares_all[g].data(), rank_shares_1_all[g].data(), gp.rout_vec.data(), ranks.data());
                int min_pos = -1, min_rank = INT_MAX;
                for (int i = 0; i < gn; ++i) {
                    if (ranks[i] < min_rank) { min_rank = ranks[i]; min_pos = i; }
                }
                if (min_pos >= 0) {
                    int src = g * scmp_group_size + gp.perm[min_pos];
                    group_min_dis[g] = dis_0[src];
                    group_min_idx[g] = p0_idx[src];
                    group_min_g[g]   = p0_g[src];
                }
            }
        }
        auto t_l11 = chrono::high_resolution_clock::now();
        timing.layer1_ms = chrono::duration<double, milli>(t_l11 - t_l10).count();
        timing.layer1_bytes = (uint64_t)M * 48;

        // Layer 2
        auto t_l20 = chrono::high_resolution_clock::now();
        {
            const auto& gp = scmp_pp.top;
            int gn = gp.n;
            vector<uint64_t> z_dis(gn), z_idx(gn);
            for (int i = 0; i < gn; ++i) {
                int src = gp.perm[i];
                z_dis[i] = (group_min_dis[src] + gp.r0_dis[i]);
                z_idx[i] = (group_min_idx[src] + gp.r0_idx[i]);
            }
            vector<uint64_t> z_dis_1(gn), z_idx_1(gn);
            thread l2_z_sender0([&]() {
                send_all(peer_p1->sendsocket, (char*)z_dis.data(), gn * 8);
                send_all(peer_p1->sendsocket, (char*)z_idx.data(), gn * 8);
            });
            recv_all(peer_p1->recvsocket, (char*)z_dis_1.data(), gn * 8);
            recv_all(peer_p1->recvsocket, (char*)z_idx_1.data(), gn * 8);
            l2_z_sender0.join();
            vector<uint64_t> y_dis(gn);
            for (int i = 0; i < gn; ++i) {
                y_dis[i] = z_dis[i] + z_dis_1[i];
            }
            vector<uint64_t> rank_shares(gn);
            secure_rank_core(0, gn, 64, 64, gp.keys0.data(), rank_shares.data(), y_dis.data());
            vector<uint64_t> rank_shares_1(gn);
            thread l2_rank_sender0([&]() {
                send_all(peer_p1->sendsocket, (char*)rank_shares.data(), gn * 8);
            });
            recv_all(peer_p1->recvsocket, (char*)rank_shares_1.data(), gn * 8);
            l2_rank_sender0.join();
            vector<int> ranks(gn);
            reconstruct_rank(gn, 64, rank_shares.data(), rank_shares_1.data(), gp.rout_vec.data(), ranks.data());
            int min_pos = -1, min_rank = INT_MAX;
            for (int i = 0; i < gn; ++i) {
                if (ranks[i] < min_rank) { min_rank = ranks[i]; min_pos = i; }
            }
            if (min_pos >= 0) {
                int src = gp.perm[min_pos];
                final_min_dis_0 = group_min_dis[src];
                final_min_idx_0 = group_min_idx[src];
                final_min_g_0   = group_min_g[src];
            }
        }
        auto t_l21 = chrono::high_resolution_clock::now();
        timing.layer2_ms = chrono::duration<double, milli>(t_l21 - t_l20).count();
        timing.layer2_bytes = (uint64_t)n_groups * 48;

        // === Phase 5: kNN iterative expansion (network mode, plaintext dedup) ===
        topk_idx_0.clear(); topk_dis_0.clear(); topk_g_0.clear();
        topk_idx_0.push_back(final_min_idx_0);
        topk_dis_0.push_back(final_min_dis_0);
        topk_g_0.push_back(final_min_g_0);

        if (cfg.k > 1) {
            CandidateSet cand;
            cand.init(cmax);
            const uint64_t MAX_DIS = 0x7FFFFFFFFFFFFFFFULL;
                    timing.knn_online_p0_ms.reserve(rounds);
            timing.knn_online_p0_extract_ms.reserve(rounds);
            timing.knn_online_p0_extract_dpf_ms.reserve(rounds);
            timing.knn_online_p0_extract_dot_ms.reserve(rounds);
            timing.knn_online_p0_pidis_ms.reserve(rounds);
            timing.knn_online_p0_dedup_ms.reserve(rounds);
            timing.knn_online_p0_rank_ms.reserve(rounds);

            for (int t = 0; t < rounds; ++t) {
                auto t_nn0 = chrono::high_resolution_clock::now();
                int kk = t + 2;
                uint64_t prev_g_0 = topk_g_0.back();

                // -- AG row extraction (RSS: three 2-party component DPFs) --
                // Use the previous NN's group ID as row index.
                // P0 participates in s01 (with P1, SERVER0) and s20 (with P2, SERVER1)
                send_all(peer_p2->sendsocket, (char*)&prev_g_0, 8);

                vector<uint64_t> s01_idx(vnmax), s01_x(vnmax), s01_y(vnmax), s01_g(vnmax);
                vector<uint64_t> s20_idx(vnmax), s20_x(vnmax), s20_y(vnmax), s20_g(vnmax);
                ExtractTimings tm_s01, tm_s20;
                thread t_s01([&]() {
                    extract_row_2party_p0(vn0s.idx[0], vn0s.x[0], vn0s.y[0], vn0s.g[0],
                                          vnN, vnmax, dpf_domain_vn,
                                          prev_g_0, beta01_vn[t], vn_dpf_keys0[t][0],
                                          peer_p1->sendsocket, peer_p1->recvsocket,
                                          s01_idx, s01_x, s01_y, s01_g, &tm_s01);
                });
                thread t_s20([&]() {
                    extract_row_2party_p1(vn0s.idx[1], vn0s.x[1], vn0s.y[1], vn0s.g[1],
                                          vnN, vnmax, dpf_domain_vn,
                                          prev_g_0, beta20_vn[t], vn_dpf_keys0[t][1],
                                          peer_p2->sendsocket, peer_p2->recvsocket,
                                          s20_idx, s20_x, s20_y, s20_g, &tm_s20);
                });
                t_s01.join();
                t_s20.join();

                // Receive P2's s12 shares (for 2P-ASS conversion) and g_2/idx_2 (legacy, unused)
                vector<uint64_t> s12_idx_from_p2(vnmax), s12_x_from_p2(vnmax), s12_y_from_p2(vnmax), s12_g_from_p2(vnmax);
                vector<uint64_t> idx_2(vnmax), g_2(vnmax);
                recv_all(peer_p2->recvsocket, (char*)s12_idx_from_p2.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)s12_x_from_p2.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)s12_y_from_p2.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)s12_g_from_p2.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)idx_2.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)g_2.data(), vnmax * 8);

                // P0's 2P-ASS idx/g share for dummy check and 2P-ASS x/y shares for PiDis
                vector<uint64_t> idx3_0(vnmax), new_idx_0(vnmax), new_x_0(vnmax), new_y_0(vnmax), new_g_0(vnmax);
                for (int k = 0; k < vnmax; ++k) {
                    idx3_0[k] = s01_idx[k] + s20_idx[k];
                    new_idx_0[k] = idx3_0[k] + s12_idx_from_p2[k];
                    new_g_0[k]   = s01_g[k]   + s20_g[k]   + s12_g_from_p2[k];
                    new_x_0[k] = s01_x[k] + s20_x[k] + s12_x_from_p2[k];
                    new_y_0[k] = s01_y[k] + s20_y[k] + s12_y_from_p2[k];
                }
                auto t_extract1 = chrono::high_resolution_clock::now();

                // -- PiDis + Dummy Check on the vnmax new candidates --
                vector<uint64_t> new_dis_0(vnmax);
                {
                    auto& rp = knn_pp[t];
                    vector<uint64_t> m_idx_0(vnmax), m0_x(vnmax), m0_y(vnmax);
                    for (int k = 0; k < vnmax; ++k) {
                        m_idx_0[k] = new_idx_0[k] + rp.dc_keys0[k].a_share;
                        m0_x[k] = new_x_0[k] - qx_0 + rp.pp.alpha_x[k];
                        m0_y[k] = new_y_0[k] - qy_0 + rp.pp.alpha_y[k];
                    }
                    vector<uint64_t> m_idx_1(vnmax), m1_x(vnmax), m1_y(vnmax);
                    vector<uint64_t> m2_x(vnmax), m2_y(vnmax);
                    thread pidis_sender([&]() {
                        send_all(peer_p1->sendsocket, (char*)m_idx_0.data(), vnmax * 8);
                        send_all(peer_p1->sendsocket, (char*)m0_x.data(), vnmax * 8);
                        send_all(peer_p1->sendsocket, (char*)m0_y.data(), vnmax * 8);
                    });
                    thread pidis_recvp2([&]() {
                        recv_all(peer_p2->recvsocket, (char*)m2_x.data(), vnmax * 8);
                        recv_all(peer_p2->recvsocket, (char*)m2_y.data(), vnmax * 8);
                    });
                    recv_all(peer_p1->recvsocket, (char*)m_idx_1.data(), vnmax * 8);
                    recv_all(peer_p1->recvsocket, (char*)m1_x.data(), vnmax * 8);
                    recv_all(peer_p1->recvsocket, (char*)m1_y.data(), vnmax * 8);
                    pidis_recvp2.join();
                    pidis_sender.join();

                    for (int k = 0; k < vnmax; ++k) {
                        uint64_t tx = m0_x[k] + m1_x[k] + m2_x[k];
                        uint64_t ty = m0_y[k] + m1_y[k] + m2_y[k];
                        new_dis_0[k] = (uint64_t)(-2 * (__uint128_t)rp.pp.gamma_x[k] * tx) + rp.pp.gamma_x_sq[k]
                                     + (uint64_t)(-2 * (__uint128_t)rp.pp.gamma_y[k] * ty) + rp.pp.gamma_y_sq[k];
                    }
                    vector<uint64_t> is_dummy_0_knn(vnmax);
                    for (int k = 0; k < vnmax; ++k) {
                        uint64_t idx_plus_a = m_idx_0[k] + m_idx_1[k];
                        uint64_t x = idx_plus_a - DUMMY_IDX;
                        is_dummy_0_knn[k] = eval_mini_dpf(0, rp.dc_keys0[k].dpf, x);
                    }

                    // Beaver-select: dis = dis + is_dummy * (MAX_DIS - dis)
                    vector<uint64_t> diff_0(vnmax);
                    for (int k = 0; k < vnmax; ++k) diff_0[k] = MAX_DIS - new_dis_0[k];
                    vector<uint64_t> alpha(vnmax), beta(vnmax);
                    for (int k = 0; k < vnmax; ++k) {
                        alpha[k] = is_dummy_0_knn[k] - rp.dc_keys0[k].u;
                        beta[k]  = diff_0[k] - rp.dc_keys0[k].v;
                    }
                    vector<uint64_t> alpha_1(vnmax), beta_1(vnmax);
                    thread dc_sender([&]() {
                        send_all(peer_p1->sendsocket, (char*)alpha.data(), vnmax * 8);
                        send_all(peer_p1->sendsocket, (char*)beta.data(), vnmax * 8);
                    });
                    recv_all(peer_p1->recvsocket, (char*)alpha_1.data(), vnmax * 8);
                    recv_all(peer_p1->recvsocket, (char*)beta_1.data(), vnmax * 8);
                    dc_sender.join();
                    for (int k = 0; k < vnmax; ++k) {
                        uint64_t a = alpha[k] + alpha_1[k];
                        uint64_t b = beta[k] + beta_1[k];
                        uint64_t prod = (rp.dc_keys0[k].w + a * rp.dc_keys0[k].v + b * rp.dc_keys0[k].u + a * b);
                        new_dis_0[k] = new_dis_0[k] + prod;
                    }
                }
                auto t_pidis1 = chrono::high_resolution_clock::now();

                // -- Secure batch deduplication against selected + kept candidates --
                auto& rp = knn_pp[t];
                int k_ref = cfg.k;
                vector<uint64_t> ref_idx_0;
                ref_idx_0.insert(ref_idx_0.end(), topk_idx_0.begin(), topk_idx_0.end());
                for (int i = 0; i < cand.size; ++i) ref_idx_0.push_back(cand.idx[0][i]);
                while ((int)ref_idx_0.size() < k_ref) ref_idx_0.push_back(0);

                // Masked values: X_i = new_idx_i + alpha_i, Y_j = ref_idx_j + beta_j
                vector<uint64_t> X0(vnmax), Y0(k_ref);
                for (int i = 0; i < vnmax; ++i)
                    X0[i] = new_idx_0[i] + rp.dedup_alpha0[i];
                for (int j = 0; j < k_ref; ++j)
                    Y0[j] = ref_idx_0[j] + rp.dedup_beta0[j];

                vector<uint64_t> X1(vnmax), Y1(k_ref);
                thread dedup_sender0([&]() {
                    send_all(peer_p1->sendsocket, (char*)X0.data(), vnmax * 8);
                    send_all(peer_p1->sendsocket, (char*)Y0.data(), k_ref * 8);
                });
                recv_all(peer_p1->recvsocket, (char*)X1.data(), vnmax * 8);
                recv_all(peer_p1->recvsocket, (char*)Y1.data(), k_ref * 8);
                dedup_sender0.join();

                vector<uint64_t> X(vnmax), Y(k_ref);
                for (int i = 0; i < vnmax; ++i) X[i] = X0[i] + X1[i];
                for (int j = 0; j < k_ref; ++j) Y[j] = Y0[j] + Y1[j];

                // Sum of DPF equality outputs per candidate (additive shares).
                // For non-dummy candidates the sum is 0 or 1; for dummy candidates
                // diff_idx/diff_dis are 0, so any value leaves them unchanged.
                vector<uint64_t> sel_0(vnmax, 0);
                for (int i = 0; i < vnmax; ++i) {
                    for (int j = 0; j < k_ref; ++j) {
                        uint64_t input = X[i] - Y[j];
                        sel_0[i] += eval_mini_dpf(0, rp.dedup_dpf0[i][j], input);
                    }
                }

                // Beaver-triple Select: replace duplicate with dummy
                            vector<uint64_t> diff_idx_0(vnmax), diff_dis_0(vnmax);
                for (int i = 0; i < vnmax; ++i) {
                    diff_idx_0[i] = 0 - new_idx_0[i];
                    diff_dis_0[i] = MAX_DIS - new_dis_0[i];
                }
                vector<uint64_t> a_idx_0(vnmax), b_idx_0(vnmax);
                vector<uint64_t> a_dis_0(vnmax), b_dis_0(vnmax);
                for (int i = 0; i < vnmax; ++i) {
                    a_idx_0[i] = sel_0[i] - rp.sel_idx_u0[i];
                    b_idx_0[i] = diff_idx_0[i] - rp.sel_idx_v0[i];
                    a_dis_0[i] = sel_0[i] - rp.sel_dis_u0[i];
                    b_dis_0[i] = diff_dis_0[i] - rp.sel_dis_v0[i];
                }
                vector<uint64_t> a_idx_1(vnmax), b_idx_1(vnmax);
                vector<uint64_t> a_dis_1(vnmax), b_dis_1(vnmax);
                thread sel_sender0([&]() {
                    send_all(peer_p1->sendsocket, (char*)a_idx_0.data(), vnmax * 8);
                    send_all(peer_p1->sendsocket, (char*)b_idx_0.data(), vnmax * 8);
                    send_all(peer_p1->sendsocket, (char*)a_dis_0.data(), vnmax * 8);
                    send_all(peer_p1->sendsocket, (char*)b_dis_0.data(), vnmax * 8);
                });
                recv_all(peer_p1->recvsocket, (char*)a_idx_1.data(), vnmax * 8);
                recv_all(peer_p1->recvsocket, (char*)b_idx_1.data(), vnmax * 8);
                recv_all(peer_p1->recvsocket, (char*)a_dis_1.data(), vnmax * 8);
                recv_all(peer_p1->recvsocket, (char*)b_dis_1.data(), vnmax * 8);
                sel_sender0.join();

                for (int i = 0; i < vnmax; ++i) {
                    uint64_t a = a_idx_0[i] + a_idx_1[i];
                    uint64_t b = b_idx_0[i] + b_idx_1[i];
                    uint64_t prod_idx = rp.sel_idx_w0[i] + a * rp.sel_idx_v0[i] + b * rp.sel_idx_u0[i] + a * b;
                    new_idx_0[i] += prod_idx;

                    a = a_dis_0[i] + a_dis_1[i];
                    b = b_dis_0[i] + b_dis_1[i];
                    uint64_t prod_dis = rp.sel_dis_w0[i] + a * rp.sel_dis_v0[i] + b * rp.sel_dis_u0[i] + a * b;
                    new_dis_0[i] += prod_dis;
                }

                // -- Add new candidates to candidate set --
                cand.append(new_idx_0, new_idx_0, new_x_0, new_x_0, new_y_0, new_y_0,
                            new_g_0, new_g_0,
                            new_dis_0, new_dis_0, vnmax);
                auto t_dedup1 = chrono::high_resolution_clock::now();

                // -- Secure rank the candidate set and select k'NN --
                vector<int> ranks;
                rank_candidates_p0(cand, cand_pp, peer_p1->sendsocket, peer_p1->recvsocket, ranks);

                int cmax_n = cand_pp.n;
                int min_pos = -1, min_rank = INT_MAX;
                for (int i = 0; i < cmax_n; ++i) {
                    if (ranks[i] < min_rank) { min_rank = ranks[i]; min_pos = i; }
                }
                if (min_pos < 0) break;

                int src = cand_pp.perm[min_pos];
                if (src >= cand.size) {
                    // Stress-test mode: force a dummy selection so all K-1 rounds run.
                    topk_idx_0.push_back(0);
                    topk_dis_0.push_back(MAX_DIS);
                    topk_g_0.push_back(0);
                } else {
                    topk_idx_0.push_back(cand.idx[0][src]);
                    topk_dis_0.push_back(cand.dis[0][src]);
                    topk_g_0.push_back(cand.g[0][src]);
                }

                // -- Prune: keep top-(k - kk + 1) real candidates --
                int keep = cfg.k - kk + 1;
                if (keep <= 0) { cand.clear(); continue; }
                vector<int> order(cmax_n);
                iota(order.begin(), order.end(), 0);
                sort(order.begin(), order.end(), [&](int a, int b) { return ranks[a] < ranks[b]; });

                CandidateSet new_cand;
                new_cand.init(cmax);
                int kept = 0;
                for (int i = 0; i < cmax_n && kept < keep; ++i) {
                    int p = order[i];
                    if (p == min_pos) continue; // skip the selected k'NN
                    int s = cand_pp.perm[p];
                    if (s >= cand.size) continue; // skip dummy slots
                    new_cand.idx[0][kept] = cand.idx[0][s];
                    new_cand.idx[1][kept] = cand.idx[1][s];
                    new_cand.x[0][kept]   = cand.x[0][s];
                    new_cand.x[1][kept]   = cand.x[1][s];
                    new_cand.y[0][kept]   = cand.y[0][s];
                    new_cand.y[1][kept]   = cand.y[1][s];
                    new_cand.g[0][kept]   = cand.g[0][s];
                    new_cand.g[1][kept]   = cand.g[1][s];
                    new_cand.dis[0][kept] = cand.dis[0][s];
                    new_cand.dis[1][kept] = cand.dis[1][s];
                    ++kept;
                }
                new_cand.size = kept;
                cand = std::move(new_cand);
                auto t_rank1 = chrono::high_resolution_clock::now();
                timing.knn_online_p0_extract_ms.push_back(chrono::duration<double, milli>(t_extract1 - t_nn0).count());
                timing.knn_online_p0_extract_dpf_ms.push_back(max(tm_s01.dpf_eval_ms, tm_s20.dpf_eval_ms));
                timing.knn_online_p0_extract_dot_ms.push_back(max(tm_s01.dot_product_ms, tm_s20.dot_product_ms));
                timing.knn_online_p0_pidis_ms.push_back(chrono::duration<double, milli>(t_pidis1 - t_extract1).count());
                timing.knn_online_p0_dedup_ms.push_back(chrono::duration<double, milli>(t_dedup1 - t_pidis1).count());
                timing.knn_online_p0_rank_ms.push_back(chrono::duration<double, milli>(t_rank1 - t_dedup1).count());
                timing.knn_online_p0_ms.push_back(chrono::duration<double, milli>(t_rank1 - t_nn0).count());
            }
        }

        // === Result reconstruction: send kNN shares to P2 (user) ===
        {
            auto t_res0 = chrono::high_resolution_clock::now();
            int kk = (int)topk_idx_0.size();
            send_all(peer_p2->sendsocket, (char*)&kk, 4);
            send_all(peer_p2->sendsocket, (char*)topk_dis_0.data(), kk * 8);
            send_all(peer_p2->sendsocket, (char*)topk_idx_0.data(), kk * 8);
            auto t_res1 = chrono::high_resolution_clock::now();
            timing.result_reconstruct_ms = chrono::duration<double, milli>(t_res1 - t_res0).count();
            timing.result_reconstruct_bytes = 4ULL + 16ULL * (uint64_t)kk;
        }

        // Send performance summary to P2 (user) for final aggregated report
        {
            PerfSummary s;
            s.offline_wall_ms = timing.offline_wall_ms;
            s.online_wall_ms = timing.online_wall_ms;
            s.recv_prep_ms = timing.p0_recv_prep_ms;
            s.query_distribution_ms = timing.query_distribution_ms;
            s.rect_locate_ms = timing.rect_locate_ms;
            s.dpf_extract_ms = timing.dpf_extract_ms;
            s.pidis_ms = timing.pidis_comm_ms + timing.pidis_local_ms;
            s.dummy_check_ms = timing.dummy_check_comm_ms + timing.dummy_check_local_ms;
            s.layer1_ms = timing.layer1_ms;
            s.layer2_ms = timing.layer2_ms;
            double knn_extract_t = 0, knn_pidis_t = 0, knn_dedup_t = 0, knn_rank_t = 0;
            for (double x : timing.knn_online_p0_extract_ms) knn_extract_t += x;
            for (double x : timing.knn_online_p0_pidis_ms)   knn_pidis_t   += x;
            for (double x : timing.knn_online_p0_dedup_ms)   knn_dedup_t   += x;
            for (double x : timing.knn_online_p0_rank_ms)    knn_rank_t    += x;
            s.knn_extract_ms = knn_extract_t;
            s.knn_pidis_ms = knn_pidis_t;
            s.knn_dedup_ms = knn_dedup_t;
            s.knn_rank_ms = knn_rank_t;
            s.result_reconstruct_ms = timing.result_reconstruct_ms;
            send_summary(peer_p2->sendsocket, s);
        }

        auto t_end = chrono::high_resolution_clock::now();
        timing.online_wall_ms = chrono::duration<double, milli>(t_end - t_online_start).count();
        timing.total_ms = chrono::duration<double, milli>(t_end - t_start).count();
    };

    // ── Thread P1 ──
    auto run_party1 = [&](Peer* peer_p0, Peer* peer_p2) {
        auto t_start = chrono::high_resolution_clock::now();

        // === Phase 0: Offline Preprocessing ===
        cerr << "P1 Phase 0 start" << endl;
        auto t_offline_start = chrono::high_resolution_clock::now();
        auto t_p1_prep0 = t_offline_start;
        // Synchronized offline start barrier (include this in offline time)
        peer_p0->sync();
        peer_p2->sync();
        cerr << "P1 offline start sync done" << endl;
        auto dpf_1 = keygen_dpf_fixedkey(dpf_bin, 64, beta1, 1);
        cerr << "P1 dpf_1 gen done" << endl;
        MiniDPFKey dpf_0_first, dpf_2_second;
        recv_dpf_key(peer_p0->recvsocket, dpf_0_first);
        send_dpf_key(peer_p0->sendsocket, dpf_1.first);
        send_dpf_key(peer_p2->sendsocket, dpf_1.second);
        recv_dpf_key(peer_p2->recvsocket, dpf_2_second);
        cerr << "P1 dpf recv/send done" << endl;

        // Receive rect cmp/mul keys from P2
        cerr << "P1 recv rect keys start" << endl;
        vector<RectCmpKeys> cmp_keys1;
        RectMulKeys mul_keys1;
        recv_rect_cmp_keys(peer_p2->recvsocket, cmp_keys1, R);
        recv_rect_mul_keys(peer_p2->recvsocket, mul_keys1, R);
        cerr << "P1 rect keys recv done" << endl;

        // Receive PiDis gamma shares from P2
        cerr << "P1 recv gamma start" << endl;
        vector<uint64_t> gamma_x_1(M), gamma_y_1(M);
        vector<uint64_t> gamma_x_sq_1(M), gamma_y_sq_1(M);
        vector<uint64_t> beta_x_1(M), beta_y_1(M);
        recv_all(peer_p2->recvsocket, (char*)gamma_x_1.data(), M * 8);
        recv_all(peer_p2->recvsocket, (char*)gamma_y_1.data(), M * 8);
        recv_all(peer_p2->recvsocket, (char*)gamma_x_sq_1.data(), M * 8);
        recv_all(peer_p2->recvsocket, (char*)gamma_y_sq_1.data(), M * 8);
        recv_all(peer_p2->recvsocket, (char*)beta_x_1.data(), M * 8);
        recv_all(peer_p2->recvsocket, (char*)beta_y_1.data(), M * 8);
        cerr << "P1 gamma recv done" << endl;

        // Receive dummy-check keys from P2
        cerr << "P1 recv dummy check start" << endl;
        vector<DummyCheckKey> dc_keys1(M);
        recv_dummy_check_keys(peer_p2->recvsocket, dc_keys1.data(), M);
        cerr << "P1 dummy check recv done" << endl;

        // Receive SCMP keys from P2
        cerr << "P1 recv SCMP start" << endl;
        for (int g = 0; g < n_groups; ++g) {
            int gn = scmp_pp.groups[g].n;
            int total_pairs = gn * (gn - 1);
            scmp_pp.groups[g].keys1.resize(total_pairs);
            scmp_pp.groups[g].rout_vec.resize(total_pairs);
            recv_scmp_keys(peer_p2->recvsocket, scmp_pp.groups[g].keys1.data(), total_pairs);
            recv_all(peer_p2->recvsocket, (char*)scmp_pp.groups[g].rout_vec.data(), total_pairs * 8);
        }
        {
            int gn = scmp_pp.top.n;
            int total_pairs = gn * (gn - 1);
            scmp_pp.top.keys1.resize(total_pairs);
            scmp_pp.top.rout_vec.resize(total_pairs);
            recv_scmp_keys(peer_p2->recvsocket, scmp_pp.top.keys1.data(), total_pairs);
            recv_all(peer_p2->recvsocket, (char*)scmp_pp.top.rout_vec.data(), total_pairs * 8);
        }
        cerr << "P1 recv SCMP done" << endl;

        // Receive kNN keys from P2
        vector<vector<MiniDPFKey>> vn_dpf_keys1;
        if (cfg.k > 1) {
            cerr << "P1 recv kNN keys start" << endl;
            // vn_dpf_keys1[t][0] = s01 second half (SERVER1 with P0)
            // vn_dpf_keys1[t][1] = s12 first half (SERVER0 with P2)
            vn_dpf_keys1.resize(rounds, vector<MiniDPFKey>(2));

            // P1 is dealer for s20 DPFs (P2/P0 hold s20 matrix)
            timing.knn_offline_p1_ms.assign(rounds, 0.0);
            vector<vector<MiniDPFKey>> s20_keys(rounds, vector<MiniDPFKey>(2));
            for (int t = 0; t < rounds; ++t) {
                auto t_s20_0 = chrono::high_resolution_clock::now();
                auto d20 = keygen_dpf_fixedkey(dpf_bin_vn, 64, beta20_vn[t], 1);
                s20_keys[t][0] = d20.first;   // to P2 (SERVER0)
                s20_keys[t][1] = d20.second;  // to P0 (SERVER1)
                auto t_s20_1 = chrono::high_resolution_clock::now();
                timing.knn_offline_p1_ms[t] += chrono::duration<double, milli>(t_s20_1 - t_s20_0).count();
            }

            thread send_s20([&]() {
                for (int t = 0; t < rounds; ++t) {
                    send_dpf_key(peer_p2->sendsocket, s20_keys[t][0]);
                    send_dpf_key(peer_p0->sendsocket, s20_keys[t][1]);
                }
            });
            thread recv_s01_s12([&]() {
                for (int t = 0; t < rounds; ++t) {
                    recv_dpf_key(peer_p2->recvsocket, vn_dpf_keys1[t][0]); // s01 from P2
                    recv_dpf_key(peer_p0->recvsocket, vn_dpf_keys1[t][1]); // s12 from P0
                }
            });
            send_s20.join();
            recv_s01_s12.join();

            for (int t = 0; t < rounds; ++t) {
                auto t_off0 = chrono::high_resolution_clock::now();
                auto& rp = knn_pp[t];
                rp.pp.gamma_x.resize(vnmax); rp.pp.gamma_y.resize(vnmax);
                rp.pp.gamma_x_sq.resize(vnmax); rp.pp.gamma_y_sq.resize(vnmax);
                vector<uint64_t> gamma_x_1(vnmax), gamma_y_1(vnmax);
                vector<uint64_t> gamma_x_sq_1(vnmax), gamma_y_sq_1(vnmax);
                recv_all(peer_p2->recvsocket, (char*)gamma_x_1.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)gamma_y_1.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)gamma_x_sq_1.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)gamma_y_sq_1.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)rp.pp.beta_x.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)rp.pp.beta_y.data(), vnmax * 8);
                for (int k = 0; k < vnmax; ++k) {
                    rp.pp.gamma_x[k] = gamma_x_1[k];
                    rp.pp.gamma_y[k] = gamma_y_1[k];
                    rp.pp.gamma_x_sq[k] = gamma_x_sq_1[k];
                    rp.pp.gamma_y_sq[k] = gamma_y_sq_1[k];
                }
                rp.dc_keys1.resize(vnmax);
                recv_dummy_check_keys(peer_p2->recvsocket, rp.dc_keys1.data(), vnmax);

                // Receive secure batch dedup keys
                int k_ref = cfg.k;
                rp.dedup_alpha1.resize(vnmax); rp.dedup_beta1.resize(k_ref);
                rp.dedup_dpf1.assign(vnmax, vector<MiniDPFKey>(k_ref));
                rp.sel_idx_u1.resize(vnmax); rp.sel_idx_v1.resize(vnmax); rp.sel_idx_w1.resize(vnmax);
                rp.sel_dis_u1.resize(vnmax); rp.sel_dis_v1.resize(vnmax); rp.sel_dis_w1.resize(vnmax);
                recv_all(peer_p2->recvsocket, (char*)rp.dedup_alpha1.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)rp.dedup_beta1.data(),  k_ref * 8);
                for (int i = 0; i < vnmax; ++i)
                    for (int j = 0; j < k_ref; ++j)
                        recv_dpf_key(peer_p2->recvsocket, rp.dedup_dpf1[i][j]);
                recv_all(peer_p2->recvsocket, (char*)rp.sel_idx_u1.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)rp.sel_idx_v1.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)rp.sel_idx_w1.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)rp.sel_dis_u1.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)rp.sel_dis_v1.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)rp.sel_dis_w1.data(), vnmax * 8);

                auto t_off1 = chrono::high_resolution_clock::now();
                timing.knn_offline_p1_ms[t] += chrono::duration<double, milli>(t_off1 - t_off0).count();
            }
            {
                int gn = cand_pp.n;
                int total_pairs = gn * (gn - 1);
                cand_pp.keys1.resize(total_pairs);
                cand_pp.rout_vec.resize(total_pairs);
                recv_scmp_keys(peer_p2->recvsocket, cand_pp.keys1.data(), total_pairs);
                recv_all(peer_p2->recvsocket, (char*)cand_pp.rout_vec.data(), total_pairs * 8);
            }
            cerr << "P1 recv kNN keys done" << endl;
        }

        auto t_p1_prep1 = chrono::high_resolution_clock::now();
        timing.p1_recv_prep_ms = chrono::duration<double, milli>(t_p1_prep1 - t_p1_prep0).count();
        cerr << "P1 Phase 0 done" << endl;

        // === Offline barrier: wait for all parties to finish offline ===
        {
            auto t_sync0 = chrono::high_resolution_clock::now();
            peer_p0->sync();
            peer_p2->sync();
            auto t_offline_end = chrono::high_resolution_clock::now();
            timing.p1_recv_prep_ms += chrono::duration<double, milli>(t_offline_end - t_sync0).count();
            timing.offline_wall_ms = chrono::duration<double, milli>(t_offline_end - t_offline_start).count();
            cerr << "P1 offline sync done" << endl;
        }

        // === Online start: receive query shares from P2 (user) ===
        auto t_online_start = chrono::high_resolution_clock::now();
        {
            uint64_t qshares[2];
            recv_all(peer_p2->recvsocket, (char*)qshares, 16);
            qx_1 = qshares[0];
            qy_1 = qshares[1];
            timing.query_distribution_ms = 0;
            timing.query_distribution_bytes = 16;
        }

        // === Phase 1: Rect Location ===
        auto t_rl0 = chrono::high_resolution_clock::now();
        uint64_t alpha_div_1 = 0;
        rect_locate_online(1, R, cmp_keys1, mul_keys1, bounds1, qx_1, qy_1, alpha_div_1,
                           peer_p0->sendsocket, peer_p0->recvsocket);
        auto t_rl1 = chrono::high_resolution_clock::now();
        timing.rect_locate_ms = chrono::duration<double, milli>(t_rl1 - t_rl0).count();
        timing.rect_locate_bytes = 3 * (4*R*8 + 2*R*8 + R*8);
        cerr << "P1 rect locate done: alpha=" << alpha_div_1 << endl;
        alpha_1 = alpha_div_1;

        // === Phase 2: DPF Extraction ===
        auto t_dpf0 = chrono::high_resolution_clock::now();
        {
            uint64_t msg_p0_to_p1[2];
            uint64_t msg_p1_to_p0[2];
            msg_p1_to_p0[0] = beta1 - alpha_1;
            msg_p1_to_p0[1] = b2_1 - alpha_1;
            uint64_t msg_p1_to_p2[2];
            msg_p1_to_p2[0] = b0_1 - alpha_1;
            msg_p1_to_p2[1] = beta1 - alpha_1;
            thread dpf_sender1([&]() {
                send_all(peer_p0->sendsocket, (char*)msg_p1_to_p0, 16);
                send_all(peer_p2->sendsocket, (char*)msg_p1_to_p2, 16);
            });
            recv_all(peer_p0->recvsocket, (char*)msg_p0_to_p1, 16);
            dpf_sender1.join();

            int delta0 = (int)((msg_p0_to_p1[0] - alpha_1) % dpf_domain);
            int delta2 = (int)((msg_p0_to_p1[1] + b2_1 - alpha_1) % dpf_domain);
            if (delta0 < 0) delta0 += dpf_domain;
            if (delta2 < 0) delta2 += dpf_domain;

            vector<uint64_t> v0_1(dpf_domain), v2_1(dpf_domain);
            eval_full_domain_dpf_scalar(SERVER0, dpf_0_first, v0_1.data(), dpf_domain);
            eval_full_domain_dpf_scalar(SERVER1, dpf_2_second, v2_1.data(), dpf_domain);

            vector<uint64_t> dpA_idx(M), dpB_idx(M);
            vector<uint64_t> dpA_x(M), dpB_x(M);
            vector<uint64_t> dpA_y(M), dpB_y(M);
            vector<uint64_t> dpA_g(M), dpB_g(M);
            dot_product_shifted(v2_1.data(), delta2, p1s.idx[0].data(), dpA_idx.data(), dpf_domain, M, R);
            dot_product_shifted(v0_1.data(), delta0, p1s.idx[1].data(), dpB_idx.data(), dpf_domain, M, R);
            dot_product_shifted(v2_1.data(), delta2, p1s.x[0].data(),  dpA_x.data(),  dpf_domain, M, R);
            dot_product_shifted(v0_1.data(), delta0, p1s.x[1].data(),  dpB_x.data(),  dpf_domain, M, R);
            dot_product_shifted(v2_1.data(), delta2, p1s.y[0].data(),  dpA_y.data(),  dpf_domain, M, R);
            dot_product_shifted(v0_1.data(), delta0, p1s.y[1].data(),  dpB_y.data(),  dpf_domain, M, R);
            dot_product_shifted(v2_1.data(), delta2, p1s.g[0].data(),  dpA_g.data(),  dpf_domain, M, R);
            dot_product_shifted(v0_1.data(), delta0, p1s.g[1].data(),  dpB_g.data(),  dpf_domain, M, R);

            for (int k = 0; k < M; ++k) {
                p1_idx[k] = (dpA_idx[k] + dpB_idx[k]);
                p1_x[k]   = (dpA_x[k]   + dpB_x[k]);
                p1_y[k]   = (dpA_y[k]   + dpB_y[k]);
                p1_g[k]   = (dpA_g[k]   + dpB_g[k]);
            }
            auto t_dpf1 = chrono::high_resolution_clock::now();
            timing.dpf_extract_ms = chrono::duration<double, milli>(t_dpf1 - t_dpf0).count();
            timing.dpf_extract_bytes = 16 + 16 + 16; // msg recv + msg send to P0 + msg send to P2
        }

        // === Phase 3: PiDis + Dummy Check Round 1 ===
        auto t_round10 = chrono::high_resolution_clock::now();
        vector<uint64_t> idx_2(M);
        vector<uint64_t> g_2(M);
        vector<uint64_t> is_dummy_1(M);
        vector<uint64_t> diff_1(M);
        {
            vector<uint64_t> m_idx_1(M);
            vector<uint64_t> m1_x(M), m1_y(M);
            for (int k = 0; k < M; ++k) {
                m_idx_1[k] = p1_idx[k] + dc_keys1[k].a_share;
                m1_x[k] = p1_x[k] - qx_1 + beta_x_1[k];
                m1_y[k] = p1_y[k] - qy_1 + beta_y_1[k];
            }
            vector<uint64_t> m_idx_0(M);
            vector<uint64_t> m0_x(M), m0_y(M);
            vector<uint64_t> m2_x(M), m2_y(M);
            vector<uint64_t> b2(M), bg(M);
            thread pidis_sender1([&]() {
                send_all(peer_p0->sendsocket, (char*)m_idx_1.data(), M * 8);
                send_all(peer_p0->sendsocket, (char*)m1_x.data(), M * 8);
                send_all(peer_p0->sendsocket, (char*)m1_y.data(), M * 8);
            });
            thread pidis_recvp2_1([&]() {
                recv_all(peer_p2->recvsocket, (char*)m2_x.data(), M * 8);
                recv_all(peer_p2->recvsocket, (char*)m2_y.data(), M * 8);
                recv_all(peer_p2->recvsocket, (char*)idx_2.data(), M * 8);
                recv_all(peer_p2->recvsocket, (char*)g_2.data(), M * 8);
                recv_all(peer_p2->recvsocket, (char*)b2.data(), M * 8);
                recv_all(peer_p2->recvsocket, (char*)bg.data(), M * 8);
            });
            recv_all(peer_p0->recvsocket, (char*)m_idx_0.data(), M * 8);
            recv_all(peer_p0->recvsocket, (char*)m0_x.data(), M * 8);
            recv_all(peer_p0->recvsocket, (char*)m0_y.data(), M * 8);
            pidis_recvp2_1.join();
            pidis_sender1.join();

            auto t_comm1 = chrono::high_resolution_clock::now();
            timing.pidis_comm_ms = chrono::duration<double, milli>(t_comm1 - t_round10).count();

            for (int k = 0; k < M; ++k) {
                uint64_t tx = m0_x[k] + m1_x[k] + m2_x[k];
                uint64_t ty = m0_y[k] + m1_y[k] + m2_y[k];
                uint64_t term_x = (uint64_t)((__uint128_t)tx * tx - 2 * (__uint128_t)gamma_x_1[k] * tx + gamma_x_sq_1[k]);
                uint64_t term_y = (uint64_t)((__uint128_t)ty * ty - 2 * (__uint128_t)gamma_y_1[k] * ty + gamma_y_sq_1[k]);
                dis_1[k] = term_x + term_y;
            }

                    for (int k = 0; k < M; ++k) {
                uint64_t idx_plus_a = m_idx_0[k] + m_idx_1[k] + idx_2[k];
                uint64_t x = idx_plus_a - DUMMY_IDX;
                is_dummy_1[k] = eval_mini_dpf(1, dc_keys1[k].dpf, x);
            }

            for (int k = 0; k < M; ++k) {
                diff_1[k] = -dis_1[k];
            }

            auto t_local1 = chrono::high_resolution_clock::now();
            timing.pidis_local_ms = chrono::duration<double, milli>(t_local1 - t_comm1).count();
            timing.pidis_bytes = M * 32;

            // Round 2: Beaver triple online
            vector<uint64_t> alpha_1(M), beta_1(M);
            for (int k = 0; k < M; ++k) {
                alpha_1[k] = is_dummy_1[k] - dc_keys1[k].u;
                beta_1[k] = diff_1[k] - dc_keys1[k].v;
            }
            vector<uint64_t> alpha_0(M), beta_0(M);
            thread dc_sender1([&]() {
                send_all(peer_p0->sendsocket, (char*)alpha_1.data(), M * 8);
                send_all(peer_p0->sendsocket, (char*)beta_1.data(), M * 8);
            });
            recv_all(peer_p0->recvsocket, (char*)alpha_0.data(), M * 8);
            recv_all(peer_p0->recvsocket, (char*)beta_0.data(), M * 8);
            dc_sender1.join();
            auto t_dc_r2 = chrono::high_resolution_clock::now();

            for (int k = 0; k < M; ++k) {
                uint64_t alpha = alpha_0[k] + alpha_1[k];
                uint64_t beta = beta_0[k] + beta_1[k];
                uint64_t prod_1 = (uint64_t)((__uint128_t)alpha * dc_keys1[k].v)
                                + (uint64_t)((__uint128_t)beta * dc_keys1[k].u)
                                + dc_keys1[k].w;
                dis_1[k] += prod_1;
            }
            auto t_dc1 = chrono::high_resolution_clock::now();
            timing.dummy_check_comm_ms = chrono::duration<double, milli>(t_dc_r2 - t_local1).count();
            timing.dummy_check_local_ms = chrono::duration<double, milli>(t_dc1 - t_dc_r2).count();
            timing.dummy_check_bytes = M * 32;

            // Convert 3P-ASS idx/g to 2P-ASS for SCMP min
            for (int k = 0; k < M; ++k) {
                p1_idx[k] += b2[k];  // p1_idx = [a]_1 + b
                p1_g[k]   += bg[k];  // p1_g   = [a]_1 + b
            }
        }

        // === Phase 4: Two-layer SCMP Min ===
        vector<uint64_t> group_min_dis(n_groups), group_min_idx(n_groups), group_min_g(n_groups);

        // Layer 1
        auto t_l10 = chrono::high_resolution_clock::now();
        {
            vector<vector<uint64_t>> z_dis_all(n_groups), z_idx_all(n_groups);
            for (int g = 0; g < n_groups; ++g) {
                const auto& gp = scmp_pp.groups[g];
                int gn = gp.n;
                z_dis_all[g].resize(gn);
                z_idx_all[g].resize(gn);
                for (int i = 0; i < gn; ++i) {
                    int src = g * scmp_group_size + gp.perm[i];
                    z_dis_all[g][i] = (dis_1[src] + gp.r1_dis[i]);
                    z_idx_all[g][i] = (p1_idx[src] + gp.r1_idx[i]);
                }
            }
            vector<vector<uint64_t>> z_dis_0_all(n_groups), z_idx_0_all(n_groups);
            for (int g = 0; g < n_groups; ++g) {
                int gn = z_dis_all[g].size();
                z_dis_0_all[g].resize(gn);
                z_idx_0_all[g].resize(gn);
            }
            thread l1_z_sender1([&]() {
                for (int g = 0; g < n_groups; ++g) {
                    int gn = z_dis_all[g].size();
                    send_all(peer_p0->sendsocket, (char*)z_dis_all[g].data(), gn * 8);
                    send_all(peer_p0->sendsocket, (char*)z_idx_all[g].data(), gn * 8);
                }
            });
            for (int g = 0; g < n_groups; ++g) {
                int gn = z_dis_all[g].size();
                recv_all(peer_p0->recvsocket, (char*)z_dis_0_all[g].data(), gn * 8);
                recv_all(peer_p0->recvsocket, (char*)z_idx_0_all[g].data(), gn * 8);
            }
            l1_z_sender1.join();
            vector<vector<uint64_t>> y_dis_all(n_groups);
            for (int g = 0; g < n_groups; ++g) {
                int gn = z_dis_all[g].size();
                y_dis_all[g].resize(gn);
                for (int i = 0; i < gn; ++i) {
                    y_dis_all[g][i] = z_dis_0_all[g][i] + z_dis_all[g][i];
                }
            }
            vector<vector<uint64_t>> rank_shares_all(n_groups);
            for (int g = 0; g < n_groups; ++g) {
                const auto& gp = scmp_pp.groups[g];
                int gn = gp.n;
                rank_shares_all[g].resize(gn);
                secure_rank_core(1, gn, 64, 64, gp.keys1.data(), rank_shares_all[g].data(), y_dis_all[g].data());
            }
            vector<vector<uint64_t>> rank_shares_0_all(n_groups);
            for (int g = 0; g < n_groups; ++g) {
                int gn = rank_shares_all[g].size();
                rank_shares_0_all[g].resize(gn);
            }
            thread l1_rank_sender1([&]() {
                for (int g = 0; g < n_groups; ++g) {
                    int gn = rank_shares_all[g].size();
                    send_all(peer_p0->sendsocket, (char*)rank_shares_all[g].data(), gn * 8);
                }
            });
            for (int g = 0; g < n_groups; ++g) {
                int gn = rank_shares_all[g].size();
                recv_all(peer_p0->recvsocket, (char*)rank_shares_0_all[g].data(), gn * 8);
            }
            l1_rank_sender1.join();
            for (int g = 0; g < n_groups; ++g) {
                const auto& gp = scmp_pp.groups[g];
                int gn = gp.n;
                vector<int> ranks(gn);
                reconstruct_rank(gn, 64, rank_shares_0_all[g].data(), rank_shares_all[g].data(), gp.rout_vec.data(), ranks.data());
                int min_pos = -1, min_rank = INT_MAX;
                for (int i = 0; i < gn; ++i) {
                    if (ranks[i] < min_rank) { min_rank = ranks[i]; min_pos = i; }
                }
                if (min_pos >= 0) {
                    int src = g * scmp_group_size + gp.perm[min_pos];
                    group_min_dis[g] = dis_1[src];
                    group_min_idx[g] = p1_idx[src];
                    group_min_g[g]   = p1_g[src];
                }
            }
            auto t_l11 = chrono::high_resolution_clock::now();
            timing.layer1_ms = chrono::duration<double, milli>(t_l11 - t_l10).count();
            timing.layer1_bytes = (uint64_t)M * 48;
        }

        // Layer 2
        auto t_l20 = chrono::high_resolution_clock::now();
        {
            const auto& gp = scmp_pp.top;
            int gn = gp.n;
            vector<uint64_t> z_dis(gn), z_idx(gn);
            for (int i = 0; i < gn; ++i) {
                int src = gp.perm[i];
                z_dis[i] = (group_min_dis[src] + gp.r1_dis[i]);
                z_idx[i] = (group_min_idx[src] + gp.r1_idx[i]);
            }
            vector<uint64_t> z_dis_0(gn), z_idx_0(gn);
            thread l2_z_sender1([&]() {
                send_all(peer_p0->sendsocket, (char*)z_dis.data(), gn * 8);
                send_all(peer_p0->sendsocket, (char*)z_idx.data(), gn * 8);
            });
            recv_all(peer_p0->recvsocket, (char*)z_dis_0.data(), gn * 8);
            recv_all(peer_p0->recvsocket, (char*)z_idx_0.data(), gn * 8);
            l2_z_sender1.join();
            vector<uint64_t> y_dis(gn);
            for (int i = 0; i < gn; ++i) {
                y_dis[i] = z_dis_0[i] + z_dis[i];
            }
            vector<uint64_t> rank_shares(gn);
            secure_rank_core(1, gn, 64, 64, gp.keys1.data(), rank_shares.data(), y_dis.data());
            vector<uint64_t> rank_shares_0(gn);
            thread l2_rank_sender1([&]() {
                send_all(peer_p0->sendsocket, (char*)rank_shares.data(), gn * 8);
            });
            recv_all(peer_p0->recvsocket, (char*)rank_shares_0.data(), gn * 8);
            l2_rank_sender1.join();
            vector<int> ranks(gn);
            reconstruct_rank(gn, 64, rank_shares_0.data(), rank_shares.data(), gp.rout_vec.data(), ranks.data());
            int min_pos = -1, min_rank = INT_MAX;
            for (int i = 0; i < gn; ++i) {
                if (ranks[i] < min_rank) { min_rank = ranks[i]; min_pos = i; }
            }
            if (min_pos >= 0) {
                int src = gp.perm[min_pos];
                final_min_dis_1 = group_min_dis[src];
                final_min_idx_1 = group_min_idx[src];
                final_min_g_1   = group_min_g[src];
            }
            auto t_l21 = chrono::high_resolution_clock::now();
            timing.layer2_ms = chrono::duration<double, milli>(t_l21 - t_l20).count();
            timing.layer2_bytes = (uint64_t)n_groups * 48;
        }

        // === Phase 5: kNN iterative expansion ===
        topk_idx_1.clear(); topk_dis_1.clear(); topk_g_1.clear();
        topk_idx_1.push_back(final_min_idx_1);
        topk_dis_1.push_back(final_min_dis_1);
        topk_g_1.push_back(final_min_g_1);

        if (cfg.k > 1) {
            CandidateSet cand;
            cand.init(cmax);
                    timing.knn_online_p1_ms.reserve(rounds);
            timing.knn_online_p1_extract_ms.reserve(rounds);
            timing.knn_online_p1_extract_dpf_ms.reserve(rounds);
            timing.knn_online_p1_extract_dot_ms.reserve(rounds);
            timing.knn_online_p1_pidis_ms.reserve(rounds);
            timing.knn_online_p1_dedup_ms.reserve(rounds);
            timing.knn_online_p1_rank_ms.reserve(rounds);

            for (int t = 0; t < rounds; ++t) {
                auto t_nn0 = chrono::high_resolution_clock::now();
                int kk = t + 2;
                uint64_t prev_g_1 = topk_g_1.back();

                // -- AG row extraction (RSS: three 2-party component DPFs) --
                // Use the previous NN's group ID as row index.
                // P1 participates in s01 (with P0, SERVER1) and s12 (with P2, SERVER0)
                send_all(peer_p2->sendsocket, (char*)&prev_g_1, 8);

                vector<uint64_t> s01_idx(vnmax), s01_x(vnmax), s01_y(vnmax), s01_g(vnmax);
                vector<uint64_t> s12_idx(vnmax), s12_x(vnmax), s12_y(vnmax), s12_g(vnmax);
                ExtractTimings tm_s01, tm_s12;
                thread t_s01([&]() {
                    extract_row_2party_p1(vn1s.idx[0], vn1s.x[0], vn1s.y[0], vn1s.g[0],
                                          vnN, vnmax, dpf_domain_vn,
                                          prev_g_1, beta01_vn[t], vn_dpf_keys1[t][0],
                                          peer_p0->sendsocket, peer_p0->recvsocket,
                                          s01_idx, s01_x, s01_y, s01_g, &tm_s01);
                });
                thread t_s12([&]() {
                    extract_row_2party_p0(vn1s.idx[1], vn1s.x[1], vn1s.y[1], vn1s.g[1],
                                          vnN, vnmax, dpf_domain_vn,
                                          prev_g_1, beta12_vn[t], vn_dpf_keys1[t][1],
                                          peer_p2->sendsocket, peer_p2->recvsocket,
                                          s12_idx, s12_x, s12_y, s12_g, &tm_s12);
                });
                t_s01.join();
                t_s12.join();

                // Receive P2's s20 shares (for 2P-ASS conversion) and g_2/idx_2 (legacy, unused)
                vector<uint64_t> s20_idx_from_p2(vnmax), s20_x_from_p2(vnmax), s20_y_from_p2(vnmax), s20_g_from_p2(vnmax);
                vector<uint64_t> idx_2(vnmax), g_2(vnmax);
                recv_all(peer_p2->recvsocket, (char*)s20_idx_from_p2.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)s20_x_from_p2.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)s20_y_from_p2.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)s20_g_from_p2.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)idx_2.data(), vnmax * 8);
                recv_all(peer_p2->recvsocket, (char*)g_2.data(), vnmax * 8);

                // P1's 2P-ASS idx/g share for dummy check and 2P-ASS x/y shares for PiDis
                vector<uint64_t> idx3_1(vnmax), new_idx_1(vnmax), new_x_1(vnmax), new_y_1(vnmax), new_g_1(vnmax);
                for (int k = 0; k < vnmax; ++k) {
                    idx3_1[k] = s01_idx[k] + s12_idx[k];
                    new_idx_1[k] = idx3_1[k] + s20_idx_from_p2[k];
                    new_g_1[k]   = s01_g[k]   + s12_g[k]   + s20_g_from_p2[k];
                    new_x_1[k] = s01_x[k] + s12_x[k] + s20_x_from_p2[k];
                    new_y_1[k] = s01_y[k] + s12_y[k] + s20_y_from_p2[k];
                }
                auto t_extract1 = chrono::high_resolution_clock::now();

                // -- PiDis + Dummy Check --
                vector<uint64_t> new_dis_1(vnmax);
                {
                    auto& rp = knn_pp[t];
                    vector<uint64_t> m_idx_1(vnmax), m1_x(vnmax), m1_y(vnmax);
                    for (int k = 0; k < vnmax; ++k) {
                        m_idx_1[k] = new_idx_1[k] + rp.dc_keys1[k].a_share;
                        m1_x[k] = new_x_1[k] - qx_1 + rp.pp.beta_x[k];
                        m1_y[k] = new_y_1[k] - qy_1 + rp.pp.beta_y[k];
                    }
                    vector<uint64_t> m_idx_0(vnmax), m0_x(vnmax), m0_y(vnmax);
                    vector<uint64_t> m2_x(vnmax), m2_y(vnmax);
                    thread pidis_sender([&]() {
                        send_all(peer_p0->sendsocket, (char*)m_idx_1.data(), vnmax * 8);
                        send_all(peer_p0->sendsocket, (char*)m1_x.data(), vnmax * 8);
                        send_all(peer_p0->sendsocket, (char*)m1_y.data(), vnmax * 8);
                    });
                    thread pidis_recvp2([&]() {
                        recv_all(peer_p2->recvsocket, (char*)m2_x.data(), vnmax * 8);
                        recv_all(peer_p2->recvsocket, (char*)m2_y.data(), vnmax * 8);
                    });
                    recv_all(peer_p0->recvsocket, (char*)m_idx_0.data(), vnmax * 8);
                    recv_all(peer_p0->recvsocket, (char*)m0_x.data(), vnmax * 8);
                    recv_all(peer_p0->recvsocket, (char*)m0_y.data(), vnmax * 8);
                    pidis_recvp2.join();
                    pidis_sender.join();

                    for (int k = 0; k < vnmax; ++k) {
                        uint64_t tx = m0_x[k] + m1_x[k] + m2_x[k];
                        uint64_t ty = m0_y[k] + m1_y[k] + m2_y[k];
                        uint64_t gx = rp.pp.gamma_x[k], gy = rp.pp.gamma_y[k];
                        new_dis_1[k] = (uint64_t)((__uint128_t)tx * tx - 2 * (__uint128_t)gx * tx + rp.pp.gamma_x_sq[k])
                                     + (uint64_t)((__uint128_t)ty * ty - 2 * (__uint128_t)gy * ty + rp.pp.gamma_y_sq[k]);
                    }
                    vector<uint64_t> is_dummy_1_knn(vnmax);
                    for (int k = 0; k < vnmax; ++k) {
                        uint64_t idx_plus_a = m_idx_0[k] + m_idx_1[k];
                        uint64_t x = idx_plus_a - DUMMY_IDX;
                        is_dummy_1_knn[k] = eval_mini_dpf(1, rp.dc_keys1[k].dpf, x);
                    }

                    // Beaver-select: dis = dis + is_dummy * (MAX_DIS - dis)
                    const uint64_t MAX_DIS = 0x7FFFFFFFFFFFFFFFULL;
                    vector<uint64_t> diff_1(vnmax);
                    for (int k = 0; k < vnmax; ++k) diff_1[k] = -new_dis_1[k];
                    vector<uint64_t> alpha_1(vnmax), beta_1(vnmax);
                    for (int k = 0; k < vnmax; ++k) {
                        alpha_1[k] = is_dummy_1_knn[k] - rp.dc_keys1[k].u;
                        beta_1[k]  = diff_1[k] - rp.dc_keys1[k].v;
                    }
                    vector<uint64_t> alpha_0(vnmax), beta_0(vnmax);
                    thread dc_sender([&]() {
                        send_all(peer_p0->sendsocket, (char*)alpha_1.data(), vnmax * 8);
                        send_all(peer_p0->sendsocket, (char*)beta_1.data(), vnmax * 8);
                    });
                    recv_all(peer_p0->recvsocket, (char*)alpha_0.data(), vnmax * 8);
                    recv_all(peer_p0->recvsocket, (char*)beta_0.data(), vnmax * 8);
                    dc_sender.join();
                    for (int k = 0; k < vnmax; ++k) {
                        uint64_t a = alpha_0[k] + alpha_1[k];
                        uint64_t b = beta_0[k] + beta_1[k];
                        uint64_t prod = (uint64_t)((__uint128_t)a * rp.dc_keys1[k].v)
                                      + (uint64_t)((__uint128_t)b * rp.dc_keys1[k].u)
                                      + rp.dc_keys1[k].w;
                        new_dis_1[k] = new_dis_1[k] + prod;
                    }
                }
                auto t_pidis1 = chrono::high_resolution_clock::now();

                // -- Secure batch deduplication --
                auto& rp = knn_pp[t];
                int k_ref = cfg.k;
                vector<uint64_t> ref_idx_1;
                ref_idx_1.insert(ref_idx_1.end(), topk_idx_1.begin(), topk_idx_1.end());
                for (int i = 0; i < cand.size; ++i) ref_idx_1.push_back(cand.idx[1][i]);
                while ((int)ref_idx_1.size() < k_ref) ref_idx_1.push_back(0);

                vector<uint64_t> X1(vnmax), Y1(k_ref);
                for (int i = 0; i < vnmax; ++i)
                    X1[i] = new_idx_1[i] + rp.dedup_alpha1[i];
                for (int j = 0; j < k_ref; ++j)
                    Y1[j] = ref_idx_1[j] + rp.dedup_beta1[j];

                vector<uint64_t> X0(vnmax), Y0(k_ref);
                thread dedup_sender1([&]() {
                    send_all(peer_p0->sendsocket, (char*)X1.data(), vnmax * 8);
                    send_all(peer_p0->sendsocket, (char*)Y1.data(), k_ref * 8);
                });
                recv_all(peer_p0->recvsocket, (char*)X0.data(), vnmax * 8);
                recv_all(peer_p0->recvsocket, (char*)Y0.data(), k_ref * 8);
                dedup_sender1.join();

                vector<uint64_t> X(vnmax), Y(k_ref);
                for (int i = 0; i < vnmax; ++i) X[i] = X0[i] + X1[i];
                for (int j = 0; j < k_ref; ++j) Y[j] = Y0[j] + Y1[j];

                vector<uint64_t> sel_1(vnmax, 0);
                for (int i = 0; i < vnmax; ++i) {
                    for (int j = 0; j < k_ref; ++j) {
                        uint64_t input = X[i] - Y[j];
                        sel_1[i] += eval_mini_dpf(1, rp.dedup_dpf1[i][j], input);
                    }
                }

                vector<uint64_t> diff_idx_1(vnmax), diff_dis_1(vnmax);
                for (int i = 0; i < vnmax; ++i) {
                    diff_idx_1[i] = DUMMY_IDX - new_idx_1[i];
                    diff_dis_1[i] = 0 - new_dis_1[i];
                }
                vector<uint64_t> a_idx_1(vnmax), b_idx_1(vnmax);
                vector<uint64_t> a_dis_1(vnmax), b_dis_1(vnmax);
                for (int i = 0; i < vnmax; ++i) {
                    a_idx_1[i] = sel_1[i] - rp.sel_idx_u1[i];
                    b_idx_1[i] = diff_idx_1[i] - rp.sel_idx_v1[i];
                    a_dis_1[i] = sel_1[i] - rp.sel_dis_u1[i];
                    b_dis_1[i] = diff_dis_1[i] - rp.sel_dis_v1[i];
                }
                vector<uint64_t> a_idx_0(vnmax), b_idx_0(vnmax);
                vector<uint64_t> a_dis_0(vnmax), b_dis_0(vnmax);
                thread sel_sender1([&]() {
                    send_all(peer_p0->sendsocket, (char*)a_idx_1.data(), vnmax * 8);
                    send_all(peer_p0->sendsocket, (char*)b_idx_1.data(), vnmax * 8);
                    send_all(peer_p0->sendsocket, (char*)a_dis_1.data(), vnmax * 8);
                    send_all(peer_p0->sendsocket, (char*)b_dis_1.data(), vnmax * 8);
                });
                recv_all(peer_p0->recvsocket, (char*)a_idx_0.data(), vnmax * 8);
                recv_all(peer_p0->recvsocket, (char*)b_idx_0.data(), vnmax * 8);
                recv_all(peer_p0->recvsocket, (char*)a_dis_0.data(), vnmax * 8);
                recv_all(peer_p0->recvsocket, (char*)b_dis_0.data(), vnmax * 8);
                sel_sender1.join();

                for (int i = 0; i < vnmax; ++i) {
                    uint64_t a = a_idx_0[i] + a_idx_1[i];
                    uint64_t b = b_idx_0[i] + b_idx_1[i];
                    uint64_t prod_idx = (uint64_t)((__uint128_t)a * rp.sel_idx_v1[i])
                                      + (uint64_t)((__uint128_t)b * rp.sel_idx_u1[i])
                                      + rp.sel_idx_w1[i];
                    new_idx_1[i] += prod_idx;

                    a = a_dis_0[i] + a_dis_1[i];
                    b = b_dis_0[i] + b_dis_1[i];
                    uint64_t prod_dis = (uint64_t)((__uint128_t)a * rp.sel_dis_v1[i])
                                      + (uint64_t)((__uint128_t)b * rp.sel_dis_u1[i])
                                      + rp.sel_dis_w1[i];
                    new_dis_1[i] += prod_dis;
                }

                // -- Add new candidates to candidate set --
                cand.append(new_idx_1, new_idx_1, new_x_1, new_x_1, new_y_1, new_y_1,
                            new_g_1, new_g_1,
                            new_dis_1, new_dis_1, vnmax);
                auto t_dedup1 = chrono::high_resolution_clock::now();

                // -- Secure rank candidate set --
                vector<int> ranks;
                rank_candidates_p1(cand, cand_pp, peer_p0->sendsocket, peer_p0->recvsocket, ranks);

                int cmax_n = cand_pp.n;
                int min_pos = -1, min_rank = INT_MAX;
                for (int i = 0; i < cmax_n; ++i) {
                    if (ranks[i] < min_rank) { min_rank = ranks[i]; min_pos = i; }
                }
                if (min_pos < 0) break;

                int src = cand_pp.perm[min_pos];
                if (src >= cand.size) {
                    // Stress-test mode: force a dummy selection so all K-1 rounds run.
                    topk_idx_1.push_back(DUMMY_IDX);
                    topk_dis_1.push_back(0);
                    topk_g_1.push_back(0);
                } else {
                    topk_idx_1.push_back(cand.idx[1][src]);
                    topk_dis_1.push_back(cand.dis[1][src]);
                    topk_g_1.push_back(cand.g[1][src]);
                }

                // -- Prune --
                int keep = cfg.k - kk + 1;
                if (keep <= 0) { cand.clear(); continue; }
                vector<int> order(cmax_n);
                iota(order.begin(), order.end(), 0);
                sort(order.begin(), order.end(), [&](int a, int b) { return ranks[a] < ranks[b]; });

                CandidateSet new_cand;
                new_cand.init(cmax);
                int kept = 0;
                for (int i = 0; i < cmax_n && kept < keep; ++i) {
                    int p = order[i];
                    if (p == min_pos) continue;
                    int s = cand_pp.perm[p];
                    if (s >= cand.size) continue;
                    new_cand.idx[0][kept] = cand.idx[0][s];
                    new_cand.idx[1][kept] = cand.idx[1][s];
                    new_cand.x[0][kept]   = cand.x[0][s];
                    new_cand.x[1][kept]   = cand.x[1][s];
                    new_cand.y[0][kept]   = cand.y[0][s];
                    new_cand.y[1][kept]   = cand.y[1][s];
                    new_cand.g[0][kept]   = cand.g[0][s];
                    new_cand.g[1][kept]   = cand.g[1][s];
                    new_cand.dis[0][kept] = cand.dis[0][s];
                    new_cand.dis[1][kept] = cand.dis[1][s];
                    ++kept;
                }
                new_cand.size = kept;
                cand = std::move(new_cand);
                auto t_rank1 = chrono::high_resolution_clock::now();
                timing.knn_online_p1_extract_ms.push_back(chrono::duration<double, milli>(t_extract1 - t_nn0).count());
                timing.knn_online_p1_extract_dpf_ms.push_back(max(tm_s01.dpf_eval_ms, tm_s12.dpf_eval_ms));
                timing.knn_online_p1_extract_dot_ms.push_back(max(tm_s01.dot_product_ms, tm_s12.dot_product_ms));
                timing.knn_online_p1_pidis_ms.push_back(chrono::duration<double, milli>(t_pidis1 - t_extract1).count());
                timing.knn_online_p1_dedup_ms.push_back(chrono::duration<double, milli>(t_dedup1 - t_pidis1).count());
                timing.knn_online_p1_rank_ms.push_back(chrono::duration<double, milli>(t_rank1 - t_dedup1).count());
                timing.knn_online_p1_ms.push_back(chrono::duration<double, milli>(t_rank1 - t_nn0).count());
            }
        }

        // === Result reconstruction: send kNN shares to P2 (user) ===
        {
            auto t_res0 = chrono::high_resolution_clock::now();
            int kk = (int)topk_idx_1.size();
            send_all(peer_p2->sendsocket, (char*)&kk, 4);
            send_all(peer_p2->sendsocket, (char*)topk_dis_1.data(), kk * 8);
            send_all(peer_p2->sendsocket, (char*)topk_idx_1.data(), kk * 8);
            auto t_res1 = chrono::high_resolution_clock::now();
            timing.result_reconstruct_ms = chrono::duration<double, milli>(t_res1 - t_res0).count();
            timing.result_reconstruct_bytes = 4ULL + 16ULL * (uint64_t)kk;
        }

        // Send performance summary to P2 (user) for final aggregated report
        {
            PerfSummary s;
            s.offline_wall_ms = timing.offline_wall_ms;
            s.online_wall_ms = timing.online_wall_ms;
            s.recv_prep_ms = timing.p1_recv_prep_ms;
            s.query_distribution_ms = timing.query_distribution_ms;
            s.rect_locate_ms = timing.rect_locate_ms;
            s.dpf_extract_ms = timing.dpf_extract_ms;
            s.pidis_ms = timing.pidis_comm_ms + timing.pidis_local_ms;
            s.dummy_check_ms = timing.dummy_check_comm_ms + timing.dummy_check_local_ms;
            s.layer1_ms = timing.layer1_ms;
            s.layer2_ms = timing.layer2_ms;
            double knn_extract_t = 0, knn_pidis_t = 0, knn_dedup_t = 0, knn_rank_t = 0;
            for (double x : timing.knn_online_p1_extract_ms) knn_extract_t += x;
            for (double x : timing.knn_online_p1_pidis_ms)   knn_pidis_t   += x;
            for (double x : timing.knn_online_p1_dedup_ms)   knn_dedup_t   += x;
            for (double x : timing.knn_online_p1_rank_ms)    knn_rank_t    += x;
            s.knn_extract_ms = knn_extract_t;
            s.knn_pidis_ms = knn_pidis_t;
            s.knn_dedup_ms = knn_dedup_t;
            s.knn_rank_ms = knn_rank_t;
            s.result_reconstruct_ms = timing.result_reconstruct_ms;
            send_summary(peer_p2->sendsocket, s);
        }

        auto t_online_end = chrono::high_resolution_clock::now();
        timing.online_wall_ms = chrono::duration<double, milli>(t_online_end - t_online_start).count();
    };

    // ── Thread P2 ──
    auto run_party2 = [&](Peer* peer_p0, Peer* peer_p1) {
        auto t_start = chrono::high_resolution_clock::now();
        // Keep DPF split shares accessible for Phase 3
        vector<uint64_t> p2_dpA_idx, p2_dpB_idx;
        vector<uint64_t> p2_dpA_g, p2_dpB_g;

        // === Phase 0: Offline Preprocessing ===
        cerr << "P2 Phase 0 start" << endl;
        auto t_offline_start = chrono::high_resolution_clock::now();
        // Synchronized offline start barrier (include this in offline time)
        peer_p0->sync();
        peer_p1->sync();
        cerr << "P2 offline start sync done" << endl;
        auto dpf_2 = keygen_dpf_fixedkey(dpf_bin, 64, beta2, 1);
        cerr << "P2 dpf_2 gen done" << endl;
        MiniDPFKey dpf_0_second, dpf_1_second;
        recv_dpf_key(peer_p0->recvsocket, dpf_0_second);
        recv_dpf_key(peer_p1->recvsocket, dpf_1_second);
        cerr << "P2 dpf recv done" << endl;
        send_dpf_key(peer_p0->sendsocket, dpf_2.first);
        send_dpf_key(peer_p1->sendsocket, dpf_2.second);
        cerr << "P2 dpf sent" << endl;

        // Generate and send rect comparison keys
        cerr << "P2 rect cmp gen start" << endl;
        auto t_p2_cmp0 = chrono::high_resolution_clock::now();
        vector<RectCmpKeys> cmp_keys0(R), cmp_keys1(R);
        RectMulKeys mul_keys0, mul_keys1;
        std::mt19937_64 rng_dealer(12345 + 100);
        generate_rect_query_preproc(R, cmp_keys0, cmp_keys1, mul_keys0, mul_keys1, rng_dealer);
        auto t_p2_cmp1 = chrono::high_resolution_clock::now();
        timing.p2_rect_cmp_gen_ms = chrono::duration<double, milli>(t_p2_cmp1 - t_p2_cmp0).count();

        size_t p2_bytes = 0;
        p2_bytes += send_rect_cmp_keys(peer_p0->sendsocket, cmp_keys0);
        p2_bytes += send_rect_cmp_keys(peer_p1->sendsocket, cmp_keys1);
        p2_bytes += send_rect_mul_keys(peer_p0->sendsocket, mul_keys0);
        p2_bytes += send_rect_mul_keys(peer_p1->sendsocket, mul_keys1);
        timing.p2_rect_cmp_bytes = p2_bytes;
        cerr << "P2 rect keys sent" << endl;

        // Generate PiDis gamma and shares
        cerr << "P2 gamma gen start" << endl;
        auto t_p2_gamma0 = chrono::high_resolution_clock::now();
        pp.gamma_x.resize(M); pp.gamma_y.resize(M);
        pp.gamma_x_sq.resize(M); pp.gamma_y_sq.resize(M);
        vector<uint64_t> gamma_x_0(M), gamma_x_1(M), gamma_y_0(M), gamma_y_1(M);
        vector<uint64_t> gamma_x_sq_0(M), gamma_x_sq_1(M), gamma_y_sq_0(M), gamma_y_sq_1(M);
        for (int k = 0; k < M; ++k) {
            pp.gamma_x[k] = rng(); pp.gamma_y[k] = rng();
            pp.gamma_x_sq[k] = (uint64_t)((__uint128_t)pp.gamma_x[k] * pp.gamma_x[k]);
            pp.gamma_y_sq[k] = (uint64_t)((__uint128_t)pp.gamma_y[k] * pp.gamma_y[k]);
            gamma_x_1[k] = rng(); gamma_x_0[k] = (pp.gamma_x[k] - gamma_x_1[k]);
            gamma_y_1[k] = rng(); gamma_y_0[k] = (pp.gamma_y[k] - gamma_y_1[k]);
            gamma_x_sq_1[k] = rng(); gamma_x_sq_0[k] = (pp.gamma_x_sq[k] - gamma_x_sq_1[k]);
            gamma_y_sq_1[k] = rng(); gamma_y_sq_0[k] = (pp.gamma_y_sq[k] - gamma_y_sq_1[k]);
        }
        auto t_p2_gamma1 = chrono::high_resolution_clock::now();
        timing.p2_gamma_gen_ms = chrono::duration<double, milli>(t_p2_gamma1 - t_p2_gamma0).count();
        auto t_p2_send0 = chrono::high_resolution_clock::now();
        p2_bytes = 0;
        p2_bytes += M * 8; send_all(peer_p0->sendsocket, (char*)gamma_x_0.data(), M * 8);
        p2_bytes += M * 8; send_all(peer_p0->sendsocket, (char*)gamma_y_0.data(), M * 8);
        p2_bytes += M * 8; send_all(peer_p0->sendsocket, (char*)gamma_x_sq_0.data(), M * 8);
        p2_bytes += M * 8; send_all(peer_p0->sendsocket, (char*)gamma_y_sq_0.data(), M * 8);
        p2_bytes += M * 8; send_all(peer_p1->sendsocket, (char*)gamma_x_1.data(), M * 8);
        p2_bytes += M * 8; send_all(peer_p1->sendsocket, (char*)gamma_y_1.data(), M * 8);
        p2_bytes += M * 8; send_all(peer_p1->sendsocket, (char*)gamma_x_sq_1.data(), M * 8);
        p2_bytes += M * 8; send_all(peer_p1->sendsocket, (char*)gamma_y_sq_1.data(), M * 8);
        // Send alpha/beta for PiDis m0/m1 masks
        p2_bytes += M * 8; send_all(peer_p0->sendsocket, (char*)pp.alpha_x.data(), M * 8);
        p2_bytes += M * 8; send_all(peer_p0->sendsocket, (char*)pp.alpha_y.data(), M * 8);
        p2_bytes += M * 8; send_all(peer_p1->sendsocket, (char*)pp.beta_x.data(), M * 8);
        p2_bytes += M * 8; send_all(peer_p1->sendsocket, (char*)pp.beta_y.data(), M * 8);
        timing.p2_gamma_bytes = p2_bytes;
        cerr << "P2 gamma sent" << endl;

        // Generate dummy-check keys and send to P0/P1
        cerr << "P2 dummy check gen start" << endl;
        auto t_p2_dummy0 = chrono::high_resolution_clock::now();
        vector<DummyCheckKey> dc_keys0(M), dc_keys1(M);
        for (int k = 0; k < M; ++k) {
            uint64_t a = rng();
            auto dpf = keygen_dpf_fixedkey(64, 64, a, 1);
            uint64_t a0 = rng();
            uint64_t a1 = a - a0;
            uint64_t u = rng();
            uint64_t v = rng();
            uint64_t w = (uint64_t)((__uint128_t)u * v);
            uint64_t u0 = rng();
            uint64_t u1 = u - u0;
            uint64_t v0 = rng();
            uint64_t v1 = v - v0;
            uint64_t w0 = rng();
            uint64_t w1 = w - w0;
            dc_keys0[k].dpf = dpf.first;
            dc_keys0[k].a_share = a0;
            dc_keys0[k].u = u0;
            dc_keys0[k].v = v0;
            dc_keys0[k].w = w0;
            dc_keys1[k].dpf = dpf.second;
            dc_keys1[k].a_share = a1;
            dc_keys1[k].u = u1;
            dc_keys1[k].v = v1;
            dc_keys1[k].w = w1;
        }
        auto t_p2_dummy1 = chrono::high_resolution_clock::now();
        timing.p2_dummy_gen_ms = chrono::duration<double, milli>(t_p2_dummy1 - t_p2_dummy0).count();
        p2_bytes = 0;
        p2_bytes += send_dummy_check_keys(peer_p0->sendsocket, dc_keys0.data(), M);
        p2_bytes += send_dummy_check_keys(peer_p1->sendsocket, dc_keys1.data(), M);
        cerr << "P2 sent main dummy check keys (" << M << " keys)" << endl;
        timing.p2_dummy_bytes = p2_bytes;
        cerr << "P2 dummy check sent" << endl;

        // Generate SCMP keys and send to P0/P1
        cerr << "P2 SCMP gen start" << endl;
        auto t_p2_scmp0 = chrono::high_resolution_clock::now();
        size_t p2_scmp_bytes = 0;
        for (int g = 0; g < n_groups; ++g) {
            int gn = scmp_pp.groups[g].n;
            int total_pairs = gn * (gn - 1);
            vector<MiniScmpKey> keys0(total_pairs), keys1(total_pairs);
            vector<uint64_t> rout_vec(total_pairs);
            generate_scmp_keys_mt(gn, 64, 64,
                scmp_pp.groups[g].r0_dis, scmp_pp.groups[g].r1_dis,
                keys0, keys1, rout_vec, rng);
            p2_scmp_bytes += send_scmp_keys(peer_p0->sendsocket, keys0.data(), total_pairs);
            p2_scmp_bytes += total_pairs * 8; send_all(peer_p0->sendsocket, (char*)rout_vec.data(), total_pairs * 8);
            p2_scmp_bytes += send_scmp_keys(peer_p1->sendsocket, keys1.data(), total_pairs);
            p2_scmp_bytes += total_pairs * 8; send_all(peer_p1->sendsocket, (char*)rout_vec.data(), total_pairs * 8);
        }
        {
            int gn = scmp_pp.top.n;
            int total_pairs = gn * (gn - 1);
            vector<MiniScmpKey> keys0(total_pairs), keys1(total_pairs);
            vector<uint64_t> rout_vec(total_pairs);
            generate_scmp_keys_mt(gn, 64, 64,
                scmp_pp.top.r0_dis, scmp_pp.top.r1_dis,
                keys0, keys1, rout_vec, rng);
            auto t_p2_scmp1 = chrono::high_resolution_clock::now();
            timing.p2_scmp_gen_ms = chrono::duration<double, milli>(t_p2_scmp1 - t_p2_scmp0).count();
            p2_scmp_bytes += send_scmp_keys(peer_p0->sendsocket, keys0.data(), total_pairs);
            p2_scmp_bytes += total_pairs * 8; send_all(peer_p0->sendsocket, (char*)rout_vec.data(), total_pairs * 8);
            p2_scmp_bytes += send_scmp_keys(peer_p1->sendsocket, keys1.data(), total_pairs);
            p2_scmp_bytes += total_pairs * 8; send_all(peer_p1->sendsocket, (char*)rout_vec.data(), total_pairs * 8);
        }
        timing.p2_scmp_bytes = p2_scmp_bytes;

        // === kNN offline key generation (distributed RSS component DPFs) ===
        // P2 is dealer for s01 DPFs (P0/P1 hold s01 matrix).
        // vn_keys2[t][0] = s12 second half (P2 uses SERVER1 in s12 extraction with P1).
        // vn_keys2[t][1] = s20 first half  (P2 uses SERVER0 in s20 extraction with P0).
        vector<vector<MiniDPFKey>> vn_keys2(rounds, vector<MiniDPFKey>(2));
        if (cfg.k > 1) {
            uint64_t knn_prep_bytes = 0;
            #define KNN_SEND(fd, data, n) do { knn_prep_bytes += (uint64_t)(n); ::send_all((fd), (data), (n)); } while(0)

            cerr << "P2 kNN key gen start" << endl;
            timing.knn_offline_p2_ms.assign(rounds, 0.0);
            vector<vector<MiniDPFKey>> s01_keys(rounds, vector<MiniDPFKey>(2));
            for (int t = 0; t < rounds; ++t) {
                auto t_s01_0 = chrono::high_resolution_clock::now();
                auto d01 = keygen_dpf_fixedkey(dpf_bin_vn, 64, beta01_vn[t], 1);
                s01_keys[t][0] = d01.first;   // to P0 (SERVER0)
                s01_keys[t][1] = d01.second;  // to P1 (SERVER1)
                auto t_s01_1 = chrono::high_resolution_clock::now();
                timing.knn_offline_p2_ms[t] += chrono::duration<double, milli>(t_s01_1 - t_s01_0).count();
            }
            // Exchange all three component DPF keys in parallel to avoid deadlock
            thread send_s01([&]() {
                for (int t = 0; t < rounds; ++t) {
                    knn_prep_bytes += send_dpf_key(peer_p0->sendsocket, s01_keys[t][0]);
                    knn_prep_bytes += send_dpf_key(peer_p1->sendsocket, s01_keys[t][1]);
                }
            });
            thread recv_s12_s20([&]() {
                for (int t = 0; t < rounds; ++t) {
                    recv_dpf_key(peer_p0->recvsocket, vn_keys2[t][0]); // s12 second half from P0
                    recv_dpf_key(peer_p1->recvsocket, vn_keys2[t][1]); // s20 first half from P1
                }
            });
            send_s01.join();
            recv_s12_s20.join();
            // Generate and send PiDis gamma + dummy-check keys for each round
            for (int t = 0; t < rounds; ++t) {
                auto t_round0 = chrono::high_resolution_clock::now();
                auto& rp = knn_pp[t];
                // gamma for P0/P1
                vector<uint64_t> gamma_x_0(vnmax), gamma_y_0(vnmax);
                vector<uint64_t> gamma_x_1(vnmax), gamma_y_1(vnmax);
                vector<uint64_t> gamma_x_sq_0(vnmax), gamma_y_sq_0(vnmax);
                vector<uint64_t> gamma_x_sq_1(vnmax), gamma_y_sq_1(vnmax);
                for (int k = 0; k < vnmax; ++k) {
                    uint64_t gx = rng(), gy = rng();
                    rp.pp.gamma_x[k] = gx; rp.pp.gamma_y[k] = gy;
                    uint64_t gxs = (uint64_t)((__uint128_t)gx * gx);
                    uint64_t gys = (uint64_t)((__uint128_t)gy * gy);
                    rp.pp.gamma_x_sq[k] = gxs; rp.pp.gamma_y_sq[k] = gys;
                    gamma_x_0[k] = rng(); gamma_x_1[k] = gx - gamma_x_0[k];
                    gamma_y_0[k] = rng(); gamma_y_1[k] = gy - gamma_y_0[k];
                    gamma_x_sq_0[k] = rng(); gamma_x_sq_1[k] = gxs - gamma_x_sq_0[k];
                    gamma_y_sq_0[k] = rng(); gamma_y_sq_1[k] = gys - gamma_y_sq_0[k];
                }
                KNN_SEND(peer_p0->sendsocket, (char*)gamma_x_0.data(), vnmax * 8);
                KNN_SEND(peer_p0->sendsocket, (char*)gamma_y_0.data(), vnmax * 8);
                KNN_SEND(peer_p0->sendsocket, (char*)gamma_x_sq_0.data(), vnmax * 8);
                KNN_SEND(peer_p0->sendsocket, (char*)gamma_y_sq_0.data(), vnmax * 8);
                KNN_SEND(peer_p1->sendsocket, (char*)gamma_x_1.data(), vnmax * 8);
                KNN_SEND(peer_p1->sendsocket, (char*)gamma_y_1.data(), vnmax * 8);
                KNN_SEND(peer_p1->sendsocket, (char*)gamma_x_sq_1.data(), vnmax * 8);
                KNN_SEND(peer_p1->sendsocket, (char*)gamma_y_sq_1.data(), vnmax * 8);
                // alpha/beta masks
                KNN_SEND(peer_p0->sendsocket, (char*)rp.pp.alpha_x.data(), vnmax * 8);
                KNN_SEND(peer_p0->sendsocket, (char*)rp.pp.alpha_y.data(), vnmax * 8);
                KNN_SEND(peer_p1->sendsocket, (char*)rp.pp.beta_x.data(), vnmax * 8);
                KNN_SEND(peer_p1->sendsocket, (char*)rp.pp.beta_y.data(), vnmax * 8);
                // dummy check keys
                rp.dc_keys0.resize(vnmax); rp.dc_keys1.resize(vnmax);
                for (int k = 0; k < vnmax; ++k) {
                    uint64_t a = rng();
                    auto dpf = keygen_dpf_fixedkey(64, 64, a, 1);
                    uint64_t a0 = rng(), a1 = a - a0;
                    uint64_t u = rng(), v = rng(), w = (uint64_t)((__uint128_t)u * v);
                    uint64_t u0 = rng(), u1 = u - u0;
                    uint64_t v0 = rng(), v1 = v - v0;
                    uint64_t w0 = rng(), w1 = w - w0;
                    rp.dc_keys0[k] = {dpf.first, a0, u0, v0, w0};
                    rp.dc_keys1[k] = {dpf.second, a1, u1, v1, w1};
                }
                knn_prep_bytes += send_dummy_check_keys(peer_p0->sendsocket, rp.dc_keys0.data(), vnmax);
                knn_prep_bytes += send_dummy_check_keys(peer_p1->sendsocket, rp.dc_keys1.data(), vnmax);
                // Secure batch dedup keys for this round
                int k_ref = cfg.k;
                rp.dedup_alpha0.resize(vnmax); rp.dedup_alpha1.resize(vnmax);
                rp.dedup_beta0.resize(k_ref);  rp.dedup_beta1.resize(k_ref);
                rp.dedup_dpf0.assign(vnmax, vector<MiniDPFKey>(k_ref));
                rp.dedup_dpf1.assign(vnmax, vector<MiniDPFKey>(k_ref));
                rp.sel_idx_u0.resize(vnmax); rp.sel_idx_v0.resize(vnmax); rp.sel_idx_w0.resize(vnmax);
                rp.sel_idx_u1.resize(vnmax); rp.sel_idx_v1.resize(vnmax); rp.sel_idx_w1.resize(vnmax);
                rp.sel_dis_u0.resize(vnmax); rp.sel_dis_v0.resize(vnmax); rp.sel_dis_w0.resize(vnmax);
                rp.sel_dis_u1.resize(vnmax); rp.sel_dis_v1.resize(vnmax); rp.sel_dis_w1.resize(vnmax);

                vector<uint64_t> alpha(vnmax), beta(k_ref);
                for (int i = 0; i < vnmax; ++i) {
                    alpha[i] = rng();
                    rp.dedup_alpha0[i] = rng();
                    rp.dedup_alpha1[i] = alpha[i] - rp.dedup_alpha0[i];
                }
                for (int j = 0; j < k_ref; ++j) {
                    beta[j] = rng();
                    rp.dedup_beta0[j] = rng();
                    rp.dedup_beta1[j] = beta[j] - rp.dedup_beta0[j];
                }
                for (int i = 0; i < vnmax; ++i) {
                    // Beaver triple for selecting idx
                    {
                        uint64_t u = rng(), v = rng();
                        uint64_t w = (uint64_t)((__uint128_t)u * v);
                        uint64_t u0 = rng(), u1 = u - u0;
                        uint64_t v0 = rng(), v1 = v - v0;
                        uint64_t w0 = rng(), w1 = w - w0;
                        rp.sel_idx_u0[i] = u0; rp.sel_idx_v0[i] = v0; rp.sel_idx_w0[i] = w0;
                        rp.sel_idx_u1[i] = u1; rp.sel_idx_v1[i] = v1; rp.sel_idx_w1[i] = w1;
                    }
                    // Beaver triple for selecting dis
                    {
                        uint64_t u = rng(), v = rng();
                        uint64_t w = (uint64_t)((__uint128_t)u * v);
                        uint64_t u0 = rng(), u1 = u - u0;
                        uint64_t v0 = rng(), v1 = v - v0;
                        uint64_t w0 = rng(), w1 = w - w0;
                        rp.sel_dis_u0[i] = u0; rp.sel_dis_v0[i] = v0; rp.sel_dis_w0[i] = w0;
                        rp.sel_dis_u1[i] = u1; rp.sel_dis_v1[i] = v1; rp.sel_dis_w1[i] = w1;
                    }
                    for (int j = 0; j < k_ref; ++j) {
                        uint64_t a_ij = alpha[i] - beta[j];
                        auto dpf = keygen_dpf_fixedkey(64, 64, a_ij, 1);
                        rp.dedup_dpf0[i][j] = dpf.first;
                        rp.dedup_dpf1[i][j] = dpf.second;
                    }
                }

                KNN_SEND(peer_p0->sendsocket, (char*)rp.dedup_alpha0.data(), vnmax * 8);
                KNN_SEND(peer_p1->sendsocket, (char*)rp.dedup_alpha1.data(), vnmax * 8);
                KNN_SEND(peer_p0->sendsocket, (char*)rp.dedup_beta0.data(),  k_ref * 8);
                KNN_SEND(peer_p1->sendsocket, (char*)rp.dedup_beta1.data(),  k_ref * 8);
                for (int i = 0; i < vnmax; ++i) {
                    for (int j = 0; j < k_ref; ++j) {
                        knn_prep_bytes += send_dpf_key(peer_p0->sendsocket, rp.dedup_dpf0[i][j]);
                        knn_prep_bytes += send_dpf_key(peer_p1->sendsocket, rp.dedup_dpf1[i][j]);
                    }
                }
                KNN_SEND(peer_p0->sendsocket, (char*)rp.sel_idx_u0.data(), vnmax * 8);
                KNN_SEND(peer_p0->sendsocket, (char*)rp.sel_idx_v0.data(), vnmax * 8);
                KNN_SEND(peer_p0->sendsocket, (char*)rp.sel_idx_w0.data(), vnmax * 8);
                KNN_SEND(peer_p0->sendsocket, (char*)rp.sel_dis_u0.data(), vnmax * 8);
                KNN_SEND(peer_p0->sendsocket, (char*)rp.sel_dis_v0.data(), vnmax * 8);
                KNN_SEND(peer_p0->sendsocket, (char*)rp.sel_dis_w0.data(), vnmax * 8);
                KNN_SEND(peer_p1->sendsocket, (char*)rp.sel_idx_u1.data(), vnmax * 8);
                KNN_SEND(peer_p1->sendsocket, (char*)rp.sel_idx_v1.data(), vnmax * 8);
                KNN_SEND(peer_p1->sendsocket, (char*)rp.sel_idx_w1.data(), vnmax * 8);
                KNN_SEND(peer_p1->sendsocket, (char*)rp.sel_dis_u1.data(), vnmax * 8);
                KNN_SEND(peer_p1->sendsocket, (char*)rp.sel_dis_v1.data(), vnmax * 8);
                KNN_SEND(peer_p1->sendsocket, (char*)rp.sel_dis_w1.data(), vnmax * 8);

                auto t_round1 = chrono::high_resolution_clock::now();
                timing.knn_offline_p2_ms[t] += chrono::duration<double, milli>(t_round1 - t_round0).count();
            }
            // Candidate-sort SCMP keys
            {
                auto t_cand0 = chrono::high_resolution_clock::now();
                int gn = cand_pp.n;
                cerr << "P2 candidate-sort SCMP gn=" << gn << " total_pairs=" << (gn*(gn-1)) << endl;
                int total_pairs = gn * (gn - 1);
                cand_pp.keys0.resize(total_pairs);
                cand_pp.keys1.resize(total_pairs);
                cand_pp.rout_vec.resize(total_pairs);
                generate_scmp_keys_mt(gn, 64, 64, cand_pp.r0_dis, cand_pp.r1_dis,
                                      cand_pp.keys0, cand_pp.keys1, cand_pp.rout_vec, rng);
                knn_prep_bytes += send_scmp_keys(peer_p0->sendsocket, cand_pp.keys0.data(), total_pairs);
                KNN_SEND(peer_p0->sendsocket, (char*)cand_pp.rout_vec.data(), total_pairs * 8);
                knn_prep_bytes += send_scmp_keys(peer_p1->sendsocket, cand_pp.keys1.data(), total_pairs);
                KNN_SEND(peer_p1->sendsocket, (char*)cand_pp.rout_vec.data(), total_pairs * 8);
                auto t_cand1 = chrono::high_resolution_clock::now();
                timing.cand_rank_offline_ms = chrono::duration<double, milli>(t_cand1 - t_cand0).count();
            }
            #undef KNN_SEND
            timing.p2_knn_prep_bytes = knn_prep_bytes;
            cerr << "P2 kNN key gen done" << endl;
        }

        auto t_p2_send1 = chrono::high_resolution_clock::now();
        timing.p2_send_all_ms = chrono::duration<double, milli>(t_p2_send1 - t_p2_send0).count();
        cerr << "P2 Phase 0 done" << endl;

        // === Offline barrier: wait for P0/P1 to finish receiving keys ===
        {
            peer_p0->sync();
            peer_p1->sync();
            auto t_offline_end = chrono::high_resolution_clock::now();
            timing.offline_wall_ms = chrono::duration<double, milli>(t_offline_end - t_offline_start).count();
            cerr << "P2 offline sync done" << endl;
        }

        // === Online start: P2 (user) generates query and secret-shares it to P0/P1 ===
        auto t_online_start = chrono::high_resolution_clock::now();
        {
            std::mt19937_64 q_rng(cfg.query_seed);
            qx_plain = min_x + (q_rng() % (max_x - min_x + 1));
            qy_plain = min_y + (q_rng() % (max_y - min_y + 1));
            qx_0 = q_rng(); qx_1 = (qx_plain - qx_0);
            qy_0 = q_rng(); qy_1 = (qy_plain - qy_0);
            cout << "  Query: qx=" << qx_plain << " qy=" << qy_plain << endl;

            uint64_t qshares_p0[2] = {qx_0, qy_0};
            uint64_t qshares_p1[2] = {qx_1, qy_1};
            auto t_qsend0 = chrono::high_resolution_clock::now();
            thread send_q0([&]() { send_all(peer_p0->sendsocket, (char*)qshares_p0, 16); });
            thread send_q1([&]() { send_all(peer_p1->sendsocket, (char*)qshares_p1, 16); });
            send_q0.join();
            send_q1.join();
            auto t_qsend1 = chrono::high_resolution_clock::now();
            timing.query_distribution_ms = chrono::duration<double, milli>(t_qsend1 - t_qsend0).count();
            timing.query_distribution_bytes = 32;
            cerr << "P2 query sent" << endl;
        }

        // === Phase 2: DPF Extraction (P2 side) ===
        {
            uint64_t neg_alpha_0;
            recv_all(peer_p0->recvsocket, (char*)&neg_alpha_0, 8);
            uint64_t msg_p1_to_p2[2];
            recv_all(peer_p1->recvsocket, (char*)msg_p1_to_p2, 16);

            int delta0 = (int)((neg_alpha_0 + msg_p1_to_p2[0] + b0_2) % dpf_domain);
            int delta1 = (int)((neg_alpha_0 + msg_p1_to_p2[1]) % dpf_domain);
            if (delta0 < 0) delta0 += dpf_domain;
            if (delta1 < 0) delta1 += dpf_domain;

            vector<uint64_t> v0_2(dpf_domain), v1_2(dpf_domain);
            eval_full_domain_dpf_scalar(SERVER1, dpf_0_second, v0_2.data(), dpf_domain);
            eval_full_domain_dpf_scalar(SERVER1, dpf_1_second, v1_2.data(), dpf_domain);

            p2_dpA_idx.resize(M); p2_dpB_idx.resize(M);
            p2_dpA_g.resize(M);   p2_dpB_g.resize(M);
            vector<uint64_t> dpA_x(M), dpB_x(M);
            vector<uint64_t> dpA_y(M), dpB_y(M);
            dot_product_shifted(v0_2.data(), delta0, p2s.idx[0].data(), p2_dpA_idx.data(), dpf_domain, M, R);
            dot_product_shifted(v1_2.data(), delta1, p2s.idx[1].data(), p2_dpB_idx.data(), dpf_domain, M, R);
            dot_product_shifted(v0_2.data(), delta0, p2s.x[0].data(),  dpA_x.data(),  dpf_domain, M, R);
            dot_product_shifted(v1_2.data(), delta1, p2s.x[1].data(),  dpB_x.data(),  dpf_domain, M, R);
            dot_product_shifted(v0_2.data(), delta0, p2s.y[0].data(),  dpA_y.data(),  dpf_domain, M, R);
            dot_product_shifted(v1_2.data(), delta1, p2s.y[1].data(),  dpB_y.data(),  dpf_domain, M, R);
            dot_product_shifted(v0_2.data(), delta0, p2s.g[0].data(),  p2_dpA_g.data(),  dpf_domain, M, R);
            dot_product_shifted(v1_2.data(), delta1, p2s.g[1].data(),  p2_dpB_g.data(),  dpf_domain, M, R);

            for (int k = 0; k < M; ++k) {
                p2_idx[k] = (p2_dpA_idx[k] + p2_dpB_idx[k]);
                p2_x[k]   = (dpA_x[k]   + dpB_x[k]);
                p2_y[k]   = (dpA_y[k]   + dpB_y[k]);
                p2_g[k]   = (p2_dpA_g[k] + p2_dpB_g[k]);
            }
        }

        // === Phase 3: PiDis + Dummy Check Round 1 (P2 sends its shares) ===
        {
            vector<uint64_t> m2_x(M), m2_y(M);
            for (int k = 0; k < M; ++k) {
                // m2 includes P2's extracted share of px,py
                // Query is 2P-ASS (P2 has no query share), so [qx]_2 = 0
                m2_x[k] = p2_x[k] - pp.alpha_x[k] - pp.beta_x[k] + pp.gamma_x[k];
                m2_y[k] = p2_y[k] - pp.alpha_y[k] - pp.beta_y[k] + pp.gamma_y[k];
            }
            send_all(peer_p0->sendsocket, (char*)m2_x.data(), M * 8);
            send_all(peer_p0->sendsocket, (char*)m2_y.data(), M * 8);
            send_all(peer_p0->sendsocket, (char*)p2_idx.data(), M * 8);
            send_all(peer_p0->sendsocket, (char*)p2_g.data(), M * 8);
            send_all(peer_p1->sendsocket, (char*)m2_x.data(), M * 8);
            send_all(peer_p1->sendsocket, (char*)m2_y.data(), M * 8);
            send_all(peer_p1->sendsocket, (char*)p2_idx.data(), M * 8);
            send_all(peer_p1->sendsocket, (char*)p2_g.data(), M * 8);
            // Send split DPF shares for converting 3P-ASS idx/g to 2P-ASS:
            // dpB_idx = [c]_2 (S20 share from P2) to P0,
            // dpA_idx = [b]_2 (S12 share from P2) to P1
            send_all(peer_p0->sendsocket, (char*)p2_dpB_idx.data(), M * 8);
            send_all(peer_p1->sendsocket, (char*)p2_dpA_idx.data(), M * 8);
            send_all(peer_p0->sendsocket, (char*)p2_dpB_g.data(),   M * 8);
            send_all(peer_p1->sendsocket, (char*)p2_dpA_g.data(),   M * 8);
        }

        // === Phase 5: kNN iterative expansion (P2 side) ===
        if (cfg.k > 1) {
            for (int t = 0; t < rounds; ++t) {
                auto& rp = knn_pp[t];

                // Receive P0's and P1's prev_g shares for s12/s20 extraction
                uint64_t prev_g_0 = 0, prev_g_1 = 0;
                recv_all(peer_p0->recvsocket, (char*)&prev_g_0, 8);
                recv_all(peer_p1->recvsocket, (char*)&prev_g_1, 8);

                // P2 participates in s12 (with P1, SERVER1) and s20 (with P0, SERVER0)
                vector<uint64_t> s12_idx(vnmax), s12_x(vnmax), s12_y(vnmax), s12_g(vnmax);
                vector<uint64_t> s20_idx(vnmax), s20_x(vnmax), s20_y(vnmax), s20_g(vnmax);
                thread t_s12([&]() {
                    extract_row_2party_p1(vn2s.idx[0], vn2s.x[0], vn2s.y[0], vn2s.g[0],
                                          vnN, vnmax, dpf_domain_vn,
                                          prev_g_0, beta12_vn[t], vn_keys2[t][0],
                                          peer_p1->sendsocket, peer_p1->recvsocket,
                                          s12_idx, s12_x, s12_y, s12_g);
                });
                thread t_s20([&]() {
                    extract_row_2party_p0(vn2s.idx[1], vn2s.x[1], vn2s.y[1], vn2s.g[1],
                                          vnN, vnmax, dpf_domain_vn,
                                          prev_g_1, beta20_vn[t], vn_keys2[t][1],
                                          peer_p0->sendsocket, peer_p0->recvsocket,
                                          s20_idx, s20_x, s20_y, s20_g);
                });
                t_s12.join();
                t_s20.join();

                // P2's combined idx_2/g_2 (s12_D + s20_E) - legacy, kept for protocol compatibility
                vector<uint64_t> idx_2(vnmax), g_2(vnmax);
                for (int k = 0; k < vnmax; ++k) {
                    idx_2[k] = s12_idx[k] + s20_idx[k];
                    g_2[k]   = s12_g[k]   + s20_g[k];
                }

                // Send s12 shares to P0 and s20 shares to P1 for 2P-ASS conversion
                send_all(peer_p0->sendsocket, (char*)s12_idx.data(), vnmax * 8);
                send_all(peer_p0->sendsocket, (char*)s12_x.data(), vnmax * 8);
                send_all(peer_p0->sendsocket, (char*)s12_y.data(), vnmax * 8);
                send_all(peer_p0->sendsocket, (char*)s12_g.data(), vnmax * 8);
                send_all(peer_p1->sendsocket, (char*)s20_idx.data(), vnmax * 8);
                send_all(peer_p1->sendsocket, (char*)s20_x.data(), vnmax * 8);
                send_all(peer_p1->sendsocket, (char*)s20_y.data(), vnmax * 8);
                send_all(peer_p1->sendsocket, (char*)s20_g.data(), vnmax * 8);
                // Send idx_2/g_2 to P0/P1 for dummy check
                send_all(peer_p0->sendsocket, (char*)idx_2.data(), vnmax * 8);
                send_all(peer_p0->sendsocket, (char*)g_2.data(),   vnmax * 8);
                send_all(peer_p1->sendsocket, (char*)idx_2.data(), vnmax * 8);
                send_all(peer_p1->sendsocket, (char*)g_2.data(),   vnmax * 8);

                // Send PiDis masks for the vnmax new candidates
                vector<uint64_t> m2_x(vnmax), m2_y(vnmax);
                for (int k = 0; k < vnmax; ++k) {
                    m2_x[k] = -rp.pp.alpha_x[k] - rp.pp.beta_x[k] + rp.pp.gamma_x[k];
                    m2_y[k] = -rp.pp.alpha_y[k] - rp.pp.beta_y[k] + rp.pp.gamma_y[k];
                }
                send_all(peer_p0->sendsocket, (char*)m2_x.data(), vnmax * 8);
                send_all(peer_p0->sendsocket, (char*)m2_y.data(), vnmax * 8);
                send_all(peer_p1->sendsocket, (char*)m2_x.data(), vnmax * 8);
                send_all(peer_p1->sendsocket, (char*)m2_y.data(), vnmax * 8);
            }
        }

        // === Result reconstruction: P2 receives shares from P0/P1 and reconstructs ===
        {
            auto t_res0 = chrono::high_resolution_clock::now();
            int kk0 = 0, kk1 = 0;
            vector<uint64_t> p2_topk_dis_0, p2_topk_dis_1, p2_topk_idx_0, p2_topk_idx_1;
            thread recv_p0([&]() {
                recv_all(peer_p0->recvsocket, (char*)&kk0, 4);
                p2_topk_dis_0.resize(kk0);
                p2_topk_idx_0.resize(kk0);
                recv_all(peer_p0->recvsocket, (char*)p2_topk_dis_0.data(), kk0 * 8);
                recv_all(peer_p0->recvsocket, (char*)p2_topk_idx_0.data(), kk0 * 8);
            });
            thread recv_p1([&]() {
                recv_all(peer_p1->recvsocket, (char*)&kk1, 4);
                p2_topk_dis_1.resize(kk1);
                p2_topk_idx_1.resize(kk1);
                recv_all(peer_p1->recvsocket, (char*)p2_topk_dis_1.data(), kk1 * 8);
                recv_all(peer_p1->recvsocket, (char*)p2_topk_idx_1.data(), kk1 * 8);
            });
            recv_p0.join();
            recv_p1.join();
            int kk = min(kk0, kk1);
            cout << "\n=== Final Reconstructed Result (P2 user) ===" << endl;
            for (int i = 0; i < kk; ++i) {
                cout << "  k=" << (i+1) << " dis=" << (p2_topk_dis_0[i] + p2_topk_dis_1[i])
                     << " idx=" << (p2_topk_idx_0[i] + p2_topk_idx_1[i]) << endl;
            }
            auto t_res1 = chrono::high_resolution_clock::now();
            timing.result_reconstruct_ms = chrono::duration<double, milli>(t_res1 - t_res0).count();
            timing.result_reconstruct_bytes = 8ULL + 32ULL * (uint64_t)kk;
        }

        auto t_online_end = chrono::high_resolution_clock::now();
        timing.online_wall_ms = chrono::duration<double, milli>(t_online_end - t_online_start).count();

        // Receive performance summaries from P0/P1 and print aggregated report
        PerfSummary s0, s1;
        recv_summary(peer_p0->recvsocket, s0);
        recv_summary(peer_p1->recvsocket, s1);
        print_final_summary(s0, s1, timing, cfg, R, M, n_groups, vnmax, cmax);
    };

    PartyPeers peers = setup_peers(cfg);
        cerr << "Party " << cfg.party << " peers connected" << endl;

        auto t_start = chrono::high_resolution_clock::now();
        if (cfg.party == 0) {
            run_party0(peers.peer1, peers.peer2);
        } else if (cfg.party == 1) {
            run_party1(peers.peer0, peers.peer2);
        } else if (cfg.party == 2) {
            run_party2(peers.peer0, peers.peer1);
        }
        auto t_end = chrono::high_resolution_clock::now();
        timing.total_ms = chrono::duration<double, milli>(t_end - t_start).count();

        cout << "\n=== Party " << cfg.party << " Timing ===" << endl;
        cout << fixed << setprecision(2);
        cout << "  Total: " << timing.total_ms << " ms" << endl;
        cout << "  Rect locate: " << timing.rect_locate_ms << " ms" << endl;
        cout << "  DPF extraction: " << timing.dpf_extract_ms << " ms" << endl;
        cout << "  PiDis (distance): " << (timing.pidis_comm_ms + timing.pidis_local_ms) << " ms" << endl;
        cout << "    Comm: " << timing.pidis_comm_ms << " ms, Local: " << timing.pidis_local_ms << " ms" << endl;
        cout << "  Dummy check comm (Round 2 Beaver): " << timing.dummy_check_comm_ms << " ms" << endl;
        cout << "  Dummy check local (DPF+Beaver): " << timing.dummy_check_local_ms << " ms" << endl;
        cout << "  Layer 1 SCMP min: " << timing.layer1_ms << " ms" << endl;
        cout << "  Layer 2 SCMP min: " << timing.layer2_ms << " ms" << endl;

        if (cfg.party == 2) {
            cout << "\n--- Offline Key Generation (P2) ---" << endl;
            cout << "  P2 Rect cmp keys gen       : " << timing.p2_rect_cmp_gen_ms << " ms" << endl;
            cout << "  P2 Gamma randomness gen    : " << timing.p2_gamma_gen_ms << " ms" << endl;
            cout << "  P2 Dummy-check keys gen    : " << timing.p2_dummy_gen_ms << " ms" << endl;
            cout << "  P2 SCMP keys gen           : " << timing.p2_scmp_gen_ms << " ms" << endl;
            double p2_total_gen = timing.p2_rect_cmp_gen_ms + timing.p2_gamma_gen_ms + timing.p2_dummy_gen_ms + timing.p2_scmp_gen_ms;
            cout << "  P2 Total key generation    : " << p2_total_gen << " ms" << endl;
            cout << "\n--- Offline Key Distribution ---" << endl;
            cout << "  P2 send all                : " << timing.p2_send_all_ms << " ms" << endl;
            cout << "  Offline rect cmp bytes     : " << timing.p2_rect_cmp_bytes << endl;
            cout << "  Offline gamma bytes        : " << timing.p2_gamma_bytes << endl;
            cout << "  Offline dummy bytes        : " << timing.p2_dummy_bytes << endl;
            cout << "  Offline SCMP bytes         : " << timing.p2_scmp_bytes << endl;
        } else {
            cout << "\n--- Offline Receive from P2 ---" << endl;
            cout << "  P" << cfg.party << " recv all from P2: "
                 << (cfg.party == 0 ? timing.p0_recv_prep_ms : timing.p1_recv_prep_ms) << " ms" << endl;
        }

        if (cfg.k > 1) {
            cout << "\n--- Per-NN kNN timing (NN 2.." << cfg.k << ") ---" << endl;
            if (cfg.party == 2) {
                for (size_t i = 0; i < timing.knn_offline_p2_ms.size(); ++i) {
                    cout << "  NN " << (i + 2) << " offline (P2 s01+gamma/dummy): "
                         << timing.knn_offline_p2_ms[i] << " ms" << endl;
                }
                cout << "  Candidate-rank SCMP offline: " << timing.cand_rank_offline_ms << " ms" << endl;
            } else if (cfg.party == 0) {
                for (size_t i = 0; i < timing.knn_online_p0_ms.size(); ++i) {
                    cout << "  NN " << (i + 2)
                         << " offline=" << timing.knn_offline_p0_ms[i]
                         << " online=" << timing.knn_online_p0_ms[i]
                         << " [extract=" << timing.knn_online_p0_extract_ms[i]
                         << " dpf=" << timing.knn_online_p0_extract_dpf_ms[i]
                         << " dot=" << timing.knn_online_p0_extract_dot_ms[i]
                         << " pidis=" << timing.knn_online_p0_pidis_ms[i]
                         << " dedup=" << timing.knn_online_p0_dedup_ms[i]
                         << " rank=" << timing.knn_online_p0_rank_ms[i]
                         << "] ms" << endl;
                }
            } else if (cfg.party == 1) {
                for (size_t i = 0; i < timing.knn_online_p1_ms.size(); ++i) {
                    cout << "  NN " << (i + 2)
                         << " offline=" << timing.knn_offline_p1_ms[i]
                         << " online=" << timing.knn_online_p1_ms[i]
                         << " [extract=" << timing.knn_online_p1_extract_ms[i]
                         << " dpf=" << timing.knn_online_p1_extract_dpf_ms[i]
                         << " dot=" << timing.knn_online_p1_extract_dot_ms[i]
                         << " pidis=" << timing.knn_online_p1_pidis_ms[i]
                         << " dedup=" << timing.knn_online_p1_dedup_ms[i]
                         << " rank=" << timing.knn_online_p1_rank_ms[i]
                         << "] ms" << endl;
                }
            }
        }

        // CSV summary
        {
            auto fmt_kb = [](uint64_t b) -> string {
                if (b >= 1024 * 1024) return to_string(b / (1024 * 1024)) + " MB";
                if (b >= 1024) return to_string(b / 1024) + " KB";
                return to_string(b) + " B";
            };
            uint64_t online_total_bytes = timing.rect_locate_bytes + timing.dpf_extract_bytes
                                        + timing.pidis_bytes + timing.dummy_check_bytes
                                        + timing.layer1_bytes + timing.layer2_bytes;
            int rounds_total = 10; // Rect locate (3) + DPF(1) + PiDis(1) + DummyR2(1) + L1(2) + L2(2)
            double p0_prep = (cfg.party == 0) ? timing.p0_recv_prep_ms : 0.0;
            double p1_prep = (cfg.party == 1) ? timing.p1_recv_prep_ms : 0.0;
            if (cfg.party == 2) { p0_prep = timing.p0_recv_prep_ms; p1_prep = timing.p1_recv_prep_ms; }
            cout << "\n===CSV===,"
                 << R << "," << M << "," << scmp_group_size << "," << n_groups << ","
                 << fixed << setprecision(3)
                 << timing.total_ms << ","
                 << timing.p2_rect_cmp_gen_ms << "," << timing.p2_gamma_gen_ms << "," << timing.p2_dummy_gen_ms << "," << timing.p2_scmp_gen_ms << "," << timing.p2_send_all_ms << ","
                 << p0_prep << "," << p1_prep << ","
                 << timing.rect_locate_ms << ","
                 << timing.dpf_extract_ms << ","
                 << timing.pidis_comm_ms << "," << timing.pidis_local_ms << ","
                 << timing.dummy_check_comm_ms << "," << timing.dummy_check_local_ms << ","
                 << timing.layer1_ms << "," << timing.layer2_ms << ","
                 << timing.p2_rect_cmp_bytes << "," << timing.p2_gamma_bytes << "," << timing.p2_dummy_bytes << "," << timing.p2_scmp_bytes << ","
                 << timing.rect_locate_bytes << "," << timing.dpf_extract_bytes << "," << timing.pidis_bytes << ","
                 << timing.dummy_check_bytes << "," << timing.layer1_bytes << "," << timing.layer2_bytes << ","
                 << rounds_total << ","
                 << online_total_bytes << ","
                 << (timing.p2_rect_cmp_bytes + timing.p2_gamma_bytes + timing.p2_dummy_bytes + timing.p2_scmp_bytes)
                 << endl;
        }

        print_breakdown(timing, cfg, R, M, n_groups, vnmax, cmax);

}

#pragma once

#include <cstdint>
#include <vector>
#include <cstring>
#include <cassert>
#include <chrono>
#include <unistd.h>
#include <sys/socket.h>
#include "comms.h"

using namespace std;
using osuCrypto::block;

// ============================================================================
// Compact Key Structures (fixed-key MMO PRG optimized)
// ============================================================================
struct MiniDCFKey {
    int Bin = 0, Bout = 0;
    block s0;
    vector<block> cw;       // packed: scw | tL | tR
    vector<int64_t> v;
    int64_t g = 0;
};

struct MiniDualDCFKey {
    int Bin = 0, Bout = 0;
    MiniDCFKey dcf;
    int64_t sb = 0;
};

struct MiniScmpKey {
    int Bin = 0, Bout = 0;
    MiniDualDCFKey dualDcf;
    int64_t rb = 0;
};

// ============================================================================
// Serialization helpers for MiniScmpKey
// ============================================================================
inline size_t serialized_size(const MiniDCFKey& k) {
    return 4 + 4 + 16 + 4 + k.cw.size() * 16 + 4 + k.v.size() * 8 + 8;
}

inline size_t serialized_size(const MiniDualDCFKey& k) {
    return 4 + 4 + 8 + serialized_size(k.dcf);
}

inline size_t serialized_size(const MiniScmpKey& k) {
    return 4 + 4 + 8 + serialized_size(k.dualDcf);
}

inline void serialize_dcf_key(const MiniDCFKey& k, uint8_t*& p) {
    *(uint32_t*)p = (uint32_t)k.Bin;   p += 4;
    *(uint32_t*)p = (uint32_t)k.Bout;  p += 4;
    memcpy(p, &k.s0, 16);               p += 16;
    uint32_t cw_size = (uint32_t)k.cw.size();
    *(uint32_t*)p = cw_size;            p += 4;
    for (size_t i = 0; i < cw_size; ++i) {
        memcpy(p, &k.cw[i], 16);        p += 16;
    }
    uint32_t v_size = (uint32_t)k.v.size();
    *(uint32_t*)p = v_size;             p += 4;
    for (size_t i = 0; i < v_size; ++i) {
        *(int64_t*)p = k.v[i];          p += 8;
    }
    *(int64_t*)p = k.g;                 p += 8;
}

inline void deserialize_dcf_key(const uint8_t*& p, MiniDCFKey& k) {
    k.Bin = (int)*(uint32_t*)p;         p += 4;
    k.Bout = (int)*(uint32_t*)p;        p += 4;
    memcpy(&k.s0, p, 16);               p += 16;
    uint32_t cw_size = *(uint32_t*)p;   p += 4;
    k.cw.resize(cw_size);
    for (uint32_t i = 0; i < cw_size; ++i) {
        memcpy(&k.cw[i], p, 16);        p += 16;
    }
    uint32_t v_size = *(uint32_t*)p;    p += 4;
    k.v.resize(v_size);
    for (uint32_t i = 0; i < v_size; ++i) {
        k.v[i] = *(int64_t*)p;          p += 8;
    }
    k.g = *(int64_t*)p;                 p += 8;
}

inline void serialize_dual_dcf_key(const MiniDualDCFKey& k, uint8_t*& p) {
    *(uint32_t*)p = (uint32_t)k.Bin;   p += 4;
    *(uint32_t*)p = (uint32_t)k.Bout;  p += 4;
    *(int64_t*)p = k.sb;                p += 8;
    serialize_dcf_key(k.dcf, p);
}

inline void deserialize_dual_dcf_key(const uint8_t*& p, MiniDualDCFKey& k) {
    k.Bin = (int)*(uint32_t*)p;         p += 4;
    k.Bout = (int)*(uint32_t*)p;        p += 4;
    k.sb = *(int64_t*)p;                p += 8;
    deserialize_dcf_key(p, k.dcf);
}

inline void serialize_scmp_key(const MiniScmpKey& k, uint8_t*& p) {
    *(uint32_t*)p = (uint32_t)k.Bin;   p += 4;
    *(uint32_t*)p = (uint32_t)k.Bout;  p += 4;
    *(int64_t*)p = k.rb;                p += 8;
    serialize_dual_dcf_key(k.dualDcf, p);
}

inline void deserialize_scmp_key(const uint8_t*& p, MiniScmpKey& k) {
    k.Bin = (int)*(uint32_t*)p;         p += 4;
    k.Bout = (int)*(uint32_t*)p;        p += 4;
    k.rb = *(int64_t*)p;                p += 8;
    deserialize_dual_dcf_key(p, k.dualDcf);
}

// Batch serialization: returns total payload bytes (excluding 8-byte header)
inline size_t serialize_scmp_keys(const MiniScmpKey* keys, int n, vector<uint8_t>& buf) {
    size_t payload = 0;
    for (int i = 0; i < n; ++i) payload += serialized_size(keys[i]);
    buf.resize(8 + payload);
    uint8_t* p = buf.data();
    *(uint64_t*)p = (uint64_t)payload;  p += 8;
    for (int i = 0; i < n; ++i) {
        serialize_scmp_key(keys[i], p);
    }
    assert(p == buf.data() + buf.size());
    return payload;
}

inline void deserialize_scmp_keys(const vector<uint8_t>& buf, MiniScmpKey* keys, int n) {
    const uint8_t* p = buf.data() + 8; // skip size header
    for (int i = 0; i < n; ++i) {
        deserialize_scmp_key(p, keys[i]);
    }
}

// ============================================================================
// Rank Communication Channel Abstraction
// ============================================================================
class RankChannel {
public:
    virtual ~RankChannel() = default;

    // Online: exchange tilde values between P0 and P1
    // party = 0 or 1. local_tilde[vn] is this party's masked values.
    // remote_tilde[vn] receives the other party's values.
    virtual void exchange_tilde(const uint64_t* local_tilde, uint64_t* remote_tilde, int vn, int party, uint64_t mask) = 0;

    // Offline: dealer sends n SCMP keys to a computing party
    virtual void send_scmp_keys(const MiniScmpKey* keys, int n) = 0;
    virtual void recv_scmp_keys(MiniScmpKey* keys, int n) = 0;

    // Profiling
    virtual uint64_t bytes_sent() const = 0;
    virtual uint64_t bytes_received() const = 0;
};

// ============================================================================
// Local (in-process, zero-copy) implementation
// Uses shared global arrays for simulation.
// ============================================================================
extern alignas(64) uint64_t g_tilde_local[2][256];

class LocalRankChannel : public RankChannel {
    const MiniScmpKey* pending_keys = nullptr;
    int pending_count = 0;
public:
    void exchange_tilde(const uint64_t* local_tilde, uint64_t* remote_tilde, int vn, int party, uint64_t mask) override {
        memcpy(g_tilde_local[party], local_tilde, vn * sizeof(uint64_t));
        for (int i = 0; i < vn; ++i) {
            remote_tilde[i] = (g_tilde_local[0][i] + g_tilde_local[1][i]) & mask;
        }
    }

    void send_scmp_keys(const MiniScmpKey* keys, int n) override {
        pending_keys = keys;
        pending_count = n;
    }

    void recv_scmp_keys(MiniScmpKey* keys, int n) override {
        assert(pending_keys && pending_count == n);
        for (int i = 0; i < n; ++i) keys[i] = pending_keys[i];
    }

    uint64_t bytes_sent() const override { return 0; }
    uint64_t bytes_received() const override { return 0; }
};

// ============================================================================
// TCP implementation using raw socket fd
// Can wrap FSS Peer/Dealer or standalone socketpair fds.
// ============================================================================
// ============================================================================
// Global helpers for raw socket I/O (used by external timing code)
// ============================================================================
inline void send_all(int sock, const char* buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(sock, buf + sent, len - sent, 0);
        if (n < 0) { perror("send"); exit(1); }
        sent += n;
    }
}
inline void recv_all(int sock, char* buf, size_t len) {
    size_t recvd = 0;
    while (recvd < len) {
        ssize_t n = ::recv(sock, buf + recvd, len - recvd, MSG_WAITALL);
        if (n <= 0) { perror("recv"); exit(1); }
        recvd += n;
    }
}

class TcpRankChannel : public RankChannel {
    int send_fd_ = -1;
    int recv_fd_ = -1;
    mutable uint64_t bytes_sent_ = 0;
    mutable uint64_t bytes_received_ = 0;

    // Timing accumulators (ms)
    mutable double time_exchange_tilde_ms_ = 0;
    mutable double time_send_keys_ms_ = 0;
    mutable double time_serialize_ms_ = 0;
    mutable double time_recv_keys_ms_ = 0;
    mutable double time_buf_alloc_ms_ = 0;
    mutable double time_deserialize_ms_ = 0;
    mutable int count_exchange_tilde_ = 0;
public:
    // For peer-to-peer (tilde exchange): separate send/recv sockets
    TcpRankChannel(int send_fd, int recv_fd) : send_fd_(send_fd), recv_fd_(recv_fd) {}
    // For dealer or party with single socket (key send/recv)
    TcpRankChannel(int fd) : send_fd_(fd), recv_fd_(fd) {}

    void exchange_tilde(const uint64_t* local_tilde, uint64_t* remote_tilde, int vn, int party, uint64_t mask) override {
        auto t0 = chrono::high_resolution_clock::now();
        size_t nbytes = vn * sizeof(uint64_t);
        uint64_t other[256];
        if (party == 0) {
            send_all(send_fd_, (const char*)local_tilde, nbytes);
            recv_all(recv_fd_, (char*)other, nbytes);
        } else {
            recv_all(recv_fd_, (char*)other, nbytes);
            send_all(send_fd_, (const char*)local_tilde, nbytes);
        }
        for (int i = 0; i < vn; ++i) {
            remote_tilde[i] = (local_tilde[i] + other[i]) & mask;
        }
        bytes_sent_ += nbytes;
        bytes_received_ += nbytes;
        auto t1 = chrono::high_resolution_clock::now();
        time_exchange_tilde_ms_ += chrono::duration<double, milli>(t1 - t0).count();
        count_exchange_tilde_++;
    }

    void send_scmp_keys(const MiniScmpKey* keys, int n) override {
        auto t0 = chrono::high_resolution_clock::now();
        assert(send_fd_ >= 0);
        vector<uint8_t> buf;
        auto t_ser0 = chrono::high_resolution_clock::now();
        size_t payload = serialize_scmp_keys(keys, n, buf);
        auto t_ser1 = chrono::high_resolution_clock::now();
        send_all(send_fd_, (const char*)buf.data(), buf.size());
        bytes_sent_ += buf.size();
        auto t1 = chrono::high_resolution_clock::now();
        time_serialize_ms_ += chrono::duration<double, milli>(t_ser1 - t_ser0).count();
        time_send_keys_ms_ += chrono::duration<double, milli>(t1 - t0).count();
    }

    void recv_scmp_keys(MiniScmpKey* keys, int n) override {
        assert(recv_fd_ >= 0);
        char header[8];
        auto t_recv0 = chrono::high_resolution_clock::now();
        recv_all(recv_fd_, header, 8);
        uint64_t payload_size = *(uint64_t*)header;
        auto t_alloc0 = chrono::high_resolution_clock::now();
        vector<uint8_t> buf(8 + payload_size);
        auto t_alloc1 = chrono::high_resolution_clock::now();
        memcpy(buf.data(), header, 8);
        recv_all(recv_fd_, (char*)buf.data() + 8, payload_size);
        auto t_recv1 = chrono::high_resolution_clock::now();
        deserialize_scmp_keys(buf, keys, n);
        auto t1 = chrono::high_resolution_clock::now();
        bytes_received_ += 8 + payload_size;
        time_recv_keys_ms_ += chrono::duration<double, milli>(t_alloc0 - t_recv0 + t_recv1 - t_alloc1).count();
        time_buf_alloc_ms_ += chrono::duration<double, milli>(t_alloc1 - t_alloc0).count();
        time_deserialize_ms_ += chrono::duration<double, milli>(t1 - t_recv1).count();
    }

    uint64_t bytes_sent() const override { return bytes_sent_; }
    uint64_t bytes_received() const override { return bytes_received_; }

    // Timing getters
    double time_exchange_tilde_ms() const { return time_exchange_tilde_ms_; }
    double time_send_keys_ms() const { return time_send_keys_ms_; }
    double time_serialize_ms() const { return time_serialize_ms_; }
    double time_recv_keys_ms() const { return time_recv_keys_ms_; }
    double time_buf_alloc_ms() const { return time_buf_alloc_ms_; }
    double time_deserialize_ms() const { return time_deserialize_ms_; }
    int count_exchange_tilde() const { return count_exchange_tilde_; }
    double time_total_comm_ms() const {
        return time_exchange_tilde_ms_ + time_send_keys_ms_ + time_recv_keys_ms_;
    }
};

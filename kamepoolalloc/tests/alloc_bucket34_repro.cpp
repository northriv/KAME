// Targeted repro for the bucket-34 (size 6144, ALIGN=1024, FS=false)
// SEGV reported under chunk sizes that yield m_count=1 (128 KiB on
// 64-bit).  The user observed:
//   "全ての alloc_stress 起動で SEGV → 0x7fffXX0000a0 (chunk_base + 0xa0)"
//   "chunk header (chunk_base + 0..15) のどこかが slot data で上書きされた
//    状態で trampoline call → 不正アドレスへジャンプ"
//
// Strategy: many threads, each allocates random-size mix from buckets
// 31..36 (which then all shared one FS=false ALIGN 1024 template -- the
// ALLOC_ALIGN3 of the time, 512 on 32-bit).  A block that a thread is done
// with goes into a table shared by all, and the thread frees the block it
// finds there, so most blocks are freed by another thread than the one
// that allocated them.  Sentinel paint + verify exposes any slot-overrun
// corruption before SEGV.
//
// Fails on a corrupted block, and also if no block was freed by another
// thread: until 2026-12-26 every thread freed its own ones only.
//
// Usage:
//   alloc_bucket34_repro [threads] [iters_per_thread]
//
// Co-Authored-By: Claude <noreply@anthropic.com>

#ifndef DISABLE_POOL_ALLOCATOR
#  include "allocator_prv.h"  // for PoolAllocatorBase::count_live_chunks
#endif

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

// uint_cas_max = widest LOCK-FREE int (atomic.h) — keeps this repro's op
// counters libatomic-free on `-march=i486` (std::atomic<uint64_t> would pull
// __atomic_*_8 there).  See alloc_stress_test.cpp for the full rationale.
#include "atomic.h"

namespace {

constexpr int kAlive = 1024;
// Sizes covering what were buckets 31..36 — FS=false ALIGN 1024 then.
// The reported SEGV is at bucket 34 (size 6144) specifically.
constexpr std::size_t kSizes[] = {3072, 4096, 5120, 6144, 7168, 8192};
constexpr int kNumSizes = sizeof(kSizes) / sizeof(kSizes[0]);

//! Kept in the block, for whoever frees it.
struct Tag {
    int size, paint, tid, check;
};
constexpr std::size_t kTagAt = 64;
constexpr int kMagic = 0x5a34c3a5;

constexpr int kHandoff = 1024;
std::atomic<char *> g_handoff[kHandoff];

std::atomic<uint_cas_max> g_ops{0};
std::atomic<uint_cas_max> g_fails{0};
std::atomic<uint_cas_max> g_cross{0};   //!< freed by another thread

char *allocate(int size, int paint, int tid) {
    char *p = new char[size];
    // Paint first and last bytes — any slot-overrun corruption will
    // mismatch on verify.
    p[0] = (char)(paint & 0xFF);
    p[size - 1] = (char)(~paint & 0xFF);
    Tag tag = {size, paint, tid, size ^ paint ^ tid ^ kMagic};
    std::memcpy(p + kTagAt, &tag, sizeof(tag));
    return p;
}

//! Checks the block and frees it.  \a tid is -1 for the main thread at the end.
void release(char *p, int tid) {
    Tag tag;
    std::memcpy( &tag, p + kTagAt, sizeof(tag));
    if((tag.size ^ tag.paint ^ tag.tid ^ kMagic) != tag.check) {
        fprintf(stderr, "[bucket34] tag fail: p=%p size=%d paint=%d tid=%d check=%08x\n",
            p, tag.size, tag.paint, tag.tid, (unsigned)tag.check);
        g_fails.fetch_add(1);
        return;     // nothing in it can be trusted
    }
    char f = p[0], l = p[tag.size - 1];
    if(f != (char)(tag.paint & 0xFF) || l != (char)(~tag.paint & 0xFF)) {
        fprintf(stderr,
            "[bucket34] sentinel fail: p=%p size=%d paint=%d "
            "first=%02x (expected %02x) last=%02x (expected %02x)\n",
            p, tag.size, tag.paint,
            (unsigned)(unsigned char)f, (unsigned)(unsigned char)(tag.paint & 0xFF),
            (unsigned)(unsigned char)l, (unsigned)(unsigned char)(~tag.paint & 0xFF));
        g_fails.fetch_add(1);
    }
    if((tid >= 0) && (tag.tid != tid)) g_cross.fetch_add(1, std::memory_order_relaxed);
    delete[] p;
}

void run_worker(int tid, int iters) {
    std::mt19937_64 rng(0x9E3779B97F4A7C15ULL ^ (uint64_t)tid);
    std::vector<char *> live(kAlive);
    // Initial fill.
    for(int i = 0; i < kAlive; ++i)
        live[i] = allocate((int)kSizes[rng() % kNumSizes], (tid << 16) | i, tid);
    for(int it = 0; it < iters; ++it) {
        for(int k = 0; k < kAlive; ++k) {
            int slot = (int)(rng() % kAlive);
            // Leaves it to others, and frees what one of them has left.
            if(char *p = g_handoff[rng() % kHandoff].exchange(live[slot], std::memory_order_acq_rel))
                release(p, tid);
            live[slot] = allocate((int)kSizes[rng() % kNumSizes], (tid << 16) | (slot ^ it), tid);
        }
        g_ops.fetch_add(2ULL * kAlive);
    }
    for(char *p : live) release(p, tid);
}

}  // namespace

int main(int argc, char **argv) {
    int nthreads = argc > 1 ? std::atoi(argv[1]) : 8;
    int iters    = argc > 2 ? std::atoi(argv[2]) : 64;

    fprintf(stderr, "[bucket34_repro] threads=%d iters=%d\n", nthreads, iters);
#ifndef DISABLE_POOL_ALLOCATOR
    int chunks_initial = PoolAllocatorBase::count_live_chunks();
#endif

    std::vector<std::thread> ths;
    ths.reserve(nthreads);
    auto t0 = std::chrono::steady_clock::now();
    for(int i = 0; i < nthreads; ++i)
        ths.emplace_back(run_worker, i, iters);
    for(auto &t : ths) t.join();
    for(auto &x : g_handoff)
        if(char *p = x.exchange(nullptr)) release(p, -1);
    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();

#ifndef DISABLE_POOL_ALLOCATOR
    int chunks_final = PoolAllocatorBase::count_live_chunks();
#else
    int chunks_initial = 0, chunks_final = 0;
#endif

    uint64_t ops = g_ops.load();
    uint64_t fails = g_fails.load();
    uint64_t cross = g_cross.load();
    if((nthreads > 1) && (iters > 0) && !cross) {
        fprintf(stderr, "[bucket34] no block was freed by another thread\n");
        ++fails;
    }
    printf("[bucket34_repro] threads=%d iters=%d ops=%llu time=%.2fs "
           "rate=%.2fM ops/s cross-thread frees=%llu fails=%llu chunks=%d→%d\n",
        nthreads, iters,
        (unsigned long long)ops, secs, ops / 1e6 / secs,
        (unsigned long long)cross, (unsigned long long)fails,
        chunks_initial, chunks_final);
    return fails ? 1 : 0;
}

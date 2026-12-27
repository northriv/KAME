/***************************************************************************
        Copyright (C) 2002-2026 Kentaro Kitagawa
                           kitag@issp.u-tokyo.ac.jp

        This file is dual-licensed under your choice of EITHER:

          * Apache License, Version 2.0
            (http://www.apache.org/licenses/LICENSE-2.0, or see
            LICENSE-APACHE-2.0 in this directory)

        -- OR --

          * GNU General Public License, version 2 of the License,
            or (at your option) any later version
            (http://www.gnu.org/licenses/old-licenses/gpl-2.0.html,
            or see LICENSE-GPL-2.0 in this directory).

        Pick whichever license suits your project.  Unless required
        by applicable law or agreed to in writing, this file is
        distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
        CONDITIONS OF ANY KIND, either express or implied
***************************************************************************/

//#define GUARDIAN 0xaaaaaaaauLL
//#define FILLING_AFTER_ALLOC 0x55555555uLL
// per-thread floor on `owner_release`.  Stop releasing
// when this thread's DLL has fewer than this many chunks for the given
// (ALIGN, FS) template — avoids release / re-mmap thrashing on bursty
// workloads.
//
// Value tuning history:
//   * 2 — fine for the original `s_tls.my_chunk` + DLL design.
//   * 16 — bumped as a workaround for the bucket34_repro
//     33.5 → 0.24 M/s Linux regression, on the (incorrect) theory
//     that aggressive release / re-mmap was the cause.
//   * REAL fix landed — `s_tls.dll_cursor` / `s_tls.dll_exhausted`
//     was the culprit, not the floor.  Three direct
//     `batch_return_to_bitmap` sites now reset the cursor so the
//     next walk finds the revived chunks.
//   * This commit: 16 → 2.  With an earlier change the floor=16 bloat is
//     unnecessary; bucket34_repro 1t actually IMPROVES at floor=2
//     (15-22 → 27 M/s) because empty chunks release sooner,
//     improving region locality and reducing post-workers RSS.
//     All other workloads parity.
#define LEAVE_VACANT_CHUNKS_PER_THREAD 2

//! GCC targeting macOS cannot host this file, and the reason is structural
//! rather than a bug to fix here.  Measured with GCC 15.2 / arm64 macOS 25
//! (2026-08-22):
//!
//!  1. `__attribute__((constructor(N)))` is rejected on Mach-O
//!     ("constructor priorities are not supported"), so it does not compile.
//!     Drop the priority to get past that, and then:
//!  2. GCC on Mach-O has no native TLS — every `thread_local` (and every
//!     `__thread`, INCLUDING one marked `tls_model("initial-exec")`: measured,
//!     the attribute is silently ignored) becomes libgcc's EMULATED TLS, and
//!     `__emutls_get_address()` ALLOCATES.  With the pool interposing malloc
//!     that is an unbounded cycle.  One lldb backtrace holds the whole loop:
//!
//!         #0 __emutls_get_address        emutls.c:149
//!         #1 new_redirected_cold         <- the pool's own thread_local
//!         #2 kame_malloc_slow            <- our interposed malloc
//!         #3 emutls_alloc                emutls.c:119  <- emutls calls malloc
//!         #4 __emutls_get_address        emutls.c:204
//!         #5 new_redirected_cold         <- and around again
//!         #6 kame_malloc_slow
//!         #7 libsystem_malloc <- libobjc _objc_init <- dyld initializers
//!
//!     It starts in dyld's initializers, so the process dies of stack
//!     exhaustion in `__emutls_get_address` before `main` — every run, any
//!     workload.  This is the one case the usual defence does not cover: the
//!     pool already avoids allocating TLS the way mimalloc does (initial-exec
//!     on ELF, direct TPIDRRO_EL0 + TSD-slot reads on macOS, an OS-direct
//!     path before init), but emutls cannot be made non-allocating, and
//!     arming the fast-TSD path itself needs TLS.
//!
//! Unconditional, with no version bound: upstream GCC has shown no intent to
//! implement native Mach-O TLS, so gating on __GNUC__ would only invite a
//! future reader to assume a newer GCC had fixed it.  If one ever does, this
//! is a one-line change, and the check is a one-liner too:
//!
//!     printf 'thread_local int x; int*f(){return &x;}\n' \
//!       | g++ -O2 -S -x c++ - -o - | grep -c __emutls_get_address
//!
//! The fix is the same either way: build with clang (the supported macOS
//! toolchain; Linux GCC has native TLS and is fine), or configure with
//! USE_KAME_ALLOCATOR=OFF, which never compiles this file.
#if defined(__APPLE__) && defined(__GNUC__) && !defined(__clang__)
#  error "kamepoolalloc: GCC on macOS is unsupported -- its emulated TLS allocates, so the pool's own thread_local recurses through the interposed malloc until the stack is gone (dies in __emutls_get_address before main). Use clang, or configure with USE_KAME_ALLOCATOR=OFF."
#endif

#include "allocator.h"
#include "kame_pool.h"        // C-API stats struct + version macro
#if defined(__linux__)
#  include <dirent.h>          // /sys/devices/system/node walk (§14C)
#  include <sched.h>           // sched_getcpu                  (§14C)
#  include <sys/syscall.h>     // SYS_mbind                     (§14C)
#  include <unistd.h>          // syscall                       (§14C)
#endif

#ifndef USE_STD_ALLOCATOR

#include "atomic_mfence.h"   // readBarrier / writeBarrier / pause4spin
                             // (kamepoolalloc-internal, mirrors kame/atomic.h's
                             //  arch-select chain but drops atomic_shared_ptr et al)

#include <algorithm>
#include <assert.h>
#include <cerrno>
#include <chrono>           // (§28.1) lazy-drain wall clock for LRC_MMAP push
#include <cstdint>          // uint8_t/uint32_t/uintptr_t (not transitive under libstdc++ 14+)
#include <cstdio>
#include <cstdlib>
#include <cstring>          // std::memset / std::memcpy
#include <ctime>            // nanosleep (rt_settle_gate_wait)
#include <limits>           // (§30) numeric_limits for the realtime-mode preset
#include <new>              // std::get_new_handler / std::bad_alloc (§18 OOM)
                            // (glibc's `<string.h>` puts them in the
                            //  global namespace only — libc++/Apple
                            //  pull them into `std::` transitively but
                            //  libstdc++ does not.  `<cstring>` is the
                            //  portable C++ way.)
#include <type_traits>
#include <utility>          // std::integer_sequence (the bucket-table check)
#if defined(__linux__)
    #include <dlfcn.h>           // RTLD_NEXT resolve of libc
                                 // malloc_usable_size (strong-symbol
                                 // co-interpose forwards foreign pointers)
#endif
#if defined(__APPLE__)
    #include <malloc/malloc.h>   // for malloc_zone_from_ptr / malloc_zone_free
#elif defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
    #include <malloc.h>          // for _aligned_malloc / _aligned_free
                                 // (over-aligned alloc fallback when
                                 // alignment exceeds the pool's 16-B
                                 // guarantee)
    // VirtualAlloc / VirtualFree / MEM_COMMIT etc. for the radix L2 node
    // allocator (the Windows counterpart to mmap()).  WIN32_LEAN_AND_MEAN
    // keeps the symbol load small; we only need the memory + handle API.
    #ifndef WIN32_LEAN_AND_MEAN
    #  define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
    #  define NOMINMAX   // keep windows.h's min/max macros from clobbering
    #                    // std::numeric_limits<>::max() etc. (breaks MSVC)
    #endif
    #include <windows.h>
    #include <intrin.h>          // __readgsqword — PEB walk in the §31
                                 // free-redirect (loader-lock-safe module
                                 // enumeration; see kame_patch_all_modules)
#endif
#if KAME_FAST_TSD
    #include <pthread.h>
#endif

// (§32) Drop-in default: the standalone DYLIB build interposes the FULL libc
// malloc family by default on macOS, so kamepoolalloc is a real
// DYLD_INSERT_LIBRARIES / drop-in allocator (like mimalloc/jemalloc) out of the
// box.  Safe because the `malloc_size` co-interpose (see the macOS FULL block
// near the bottom) returns the true capacity of pool pointers — without it the
// Swift runtime (`__StringStorage`) and ObjC class realization corrupt.  Soak:
// Foundation, libswiftCore (CPython), QtCore, C++ STL, 2000-thread stress — all
// clean.  Opt out with -DKAMEPOOLALLOC_CONSERVATIVE_INTERCEPT (free+realloc only).
// Linux dylibs keep the explicit -DKAMEPOOLALLOC_FULL_INTERCEPT opt-in pending
// their own soak; Windows is default-on too now (soaked — see the §31 block).
// The inline kame.app (MH_EXECUTE) is unaffected — dyld
// honours __interpose only from MH_DYLIB, so its interpose set is inert either way.
#if defined(KAMEPOOLALLOC_DYLIB) && defined(__APPLE__) \
    && !defined(KAMEPOOLALLOC_FULL_INTERCEPT) \
    && !defined(KAMEPOOLALLOC_CONSERVATIVE_INTERCEPT)
#  define KAMEPOOLALLOC_FULL_INTERCEPT 1
#endif

// Windows: full malloc-family interception is the default too — matching
// the macOS dylib drop-in.  NOTE there is no `KAMEPOOLALLOC_DYLIB` gate
// here, unlike macOS: the §31 IAT redirect below patches imports of any
// loaded module from the *inline-compiled* kame.exe, so this covers the
// production executable (on macOS only an MH_DYLIB can interpose, so the
// inline kame.app stays conservative).  Ruby (msvcrt heap) is excluded by
// `kame_is_crt_dll` (ucrtbase / api-ms-win-crt-heap only), so only the
// UCRT-family (kame.exe, Qt, libc++) is pooled; the `_msize` co-redirect
// (the Windows analog of macOS `malloc_size`) keeps size-queries correct.
// Opt out with -DKAMEPOOLALLOC_CONSERVATIVE_INTERCEPT (free-family only).
#if (defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)) \
    && !defined(KAMEPOOLALLOC_FULL_INTERCEPT) \
    && !defined(KAMEPOOLALLOC_CONSERVATIVE_INTERCEPT)
#  define KAMEPOOLALLOC_FULL_INTERCEPT 1
#endif

#if defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
// ===================================================================
// (§31) Windows free-family redirect — genuine-CRT bypass pointers.
//
// On PE/COFF there is no cross-module interposition of the replaceable
// `operator new` / `operator delete` (or `free`) the way ELF strong
// symbols and Mach-O `__DATA,__interpose` provide.  Each prebuilt DLL
// (Qt6*.dll, libc++.dll) binds `free` / `operator delete` to the UCRT
// at *its* link time, so a Qt object that KAME pool-allocated and then
// hands back to Qt is freed by Qt via the UCRT's `free()` — heap
// corruption, because a pool pointer is not a CRT pointer.  (Confirmed
// on-target: the Create-Driver dialog's child widgets, pool-allocated
// in kame.exe, are deleted by QObjectPrivate::deleteChildren() inside
// Qt6Core.dll → libc++ free → int3 in ntdll's heap path.)
//
// We close the gap the way mimalloc-redirect.dll does.  By default we
// patch only the *deallocation* family (`free` / `realloc` / `_msize`),
// matching the production-conservative model: KAME allocs stay in the
// pool (kame.exe `operator new` override), Qt / Ruby / Python allocs
// stay in the CRT, and frees are reconciled wherever they happen via
// `kame_free`'s pool-or-foreign dispatcher.  See
// `kame_pool_win_install_redirect` near the bottom.
//
// FULL interception (`KAMEPOOLALLOC_FULL_INTERCEPT`, default-ON on Windows
// per the §32 block above) extends the IAT patch table to `malloc` and
// `calloc`, so EVERY UCRT-family alloc-family call (kame.exe, Qt, libc++)
// is routed through the pool — a true mimalloc-style drop-in, matching the
// macOS dylib default.  Ruby (msvcrt heap) stays excluded by
// `kame_is_crt_dll`, and `_msize` is co-redirected (the Windows analog of
// macOS `malloc_size`) so size-queries see pool pointers' true capacity.
// Soaked on-target (MinGW64 + lld): kame.exe — Qt + Ruby + Python +
// Create-Driver dialog teardown + load test — clean exit (176 slots / 58
// modules patched); alloc_stress_test 2000-thread / 42 M-op stress PASSES.
// Opt OUT with `-DKAMEPOOLALLOC_CONSERVATIVE_INTERCEPT` (free-family
// reconcile only — the prior 20-yr-stable Qt/Ruby/Python conservative model).
//
// These pointers hold the *genuine* UCRT entry points, resolved once
// from ucrtbase.dll.  The pool's own "forward a foreign pointer to the
// real heap" paths (`libsystem_*_for_pool`) and its region release
// (`free_munmap`) MUST call these — NOT `std::free` / `std::realloc` —
// because once the IAT redirect is installed, kame.exe's own `free`
// import is patched to route back into the pool; a plain `std::free`
// would recurse forever.  Until resolution/install happens these stay
// null and the call sites fall back to `std::*` (still genuine then,
// since nothing is patched yet).
typedef void        (*kame_real_free_fn)(void *);
typedef void       *(*kame_real_realloc_fn)(void *, std::size_t);
typedef void       *(*kame_real_calloc_fn)(std::size_t, std::size_t);
typedef std::size_t (*kame_real_msize_fn)(void *);
typedef void       *(*kame_real_malloc_fn)(std::size_t);
static kame_real_free_fn    g_real_free    = nullptr;
static kame_real_realloc_fn g_real_realloc = nullptr;
static kame_real_calloc_fn  g_real_calloc  = nullptr;
static kame_real_msize_fn   g_real_msize   = nullptr;
static kame_real_malloc_fn  g_real_malloc  = nullptr;

static void kame_resolve_real_crt() noexcept {
    if(g_real_free) return;  // idempotent
    HMODULE h = GetModuleHandleA("ucrtbase.dll");
    if( !h) h = LoadLibraryA("ucrtbase.dll");
    if( !h) h = GetModuleHandleA("msvcrt.dll");
    if( !h) return;
    g_real_free    = reinterpret_cast<kame_real_free_fn>   (GetProcAddress(h, "free"));
    g_real_realloc = reinterpret_cast<kame_real_realloc_fn>(GetProcAddress(h, "realloc"));
    g_real_calloc  = reinterpret_cast<kame_real_calloc_fn> (GetProcAddress(h, "calloc"));
    g_real_msize   = reinterpret_cast<kame_real_msize_fn>  (GetProcAddress(h, "_msize"));
    g_real_malloc  = reinterpret_cast<kame_real_malloc_fn> (GetProcAddress(h, "malloc"));
}
// Installed at pool activation (see `activateAllocator`).  Defined far
// below, after the pool dispatchers (`kame_free` / `kame_realloc`) it
// routes the patched imports to.
extern "C" void kame_pool_win_install_redirect() noexcept;
#endif // _WIN32 redirect bypass pointers

// Per-thread flag: set to true when AllocThreadExitCleanup has run, signalling
// that pool-allocator TLS (s_tls.my_chunk, freelists, pin counts) is no
// longer valid.  Trivially destructible (`ALLOC_TLS` = `__thread`) so it
// survives past all thread_local / pthread_key destructors.  Checked in
// `new_redirected()` to fall back to malloc for any heap operations
// that occur during later TLS cleanup phases (e.g. pthread_key dtors
// like RunnerCounterRegistration).
// (§23) IE-TLS: this flag is on the hot path of `new_redirected_large`
// (every large alloc reads it).  Under default global-dynamic TLS the
// access triggers `__tls_get_addr`, which perf-record measured at ~17 %
// of the 65 KiB tight-loop CPU.  IE-TLS bypasses the GOT round-trip and
// reads via fs:offset directly.  Same single-bool fits the IE budget
// easily; updates happen exactly once per thread (at TLS teardown).
ALLOC_TLS_IE bool s_alloc_tls_off = false;
// (§29 watermark / §75 prewarm) True inside `kame_pool_prewarm()` so any
// FS=true chunk claimed or watermark-expanded during explicit RT prewarm
// faults and links its full slot capacity upfront rather than lazily.
static ALLOC_TLS bool s_tls_in_prewarm = false;

// Per-thread owner id for the deallocate owner-check fast path.  A
// chunk stamps `m_owner_id = kame_owner_id()` at allocate_chunk; a
// freeing thread compares its own id to decide owner-side (a push onto
// its own list, §thread-list, no atomics) vs cross-thread (batch).
// Assigned once per thread from a global counter on first use; 0 is
// reserved for "unassigned" so a never-allocated thread's frees never
// spuriously match a chunk (chunks always carry a non-zero id).
// (§hot-tls) `g_tls_page` (KameTlsPage: last_region_base + owner_id + m_slots[])
// is defined further down.  We use `kame_page()->owner_id` here.
// See allocator_prv.h for the rationale.
static std::atomic<uint32_t> s_owner_id_next{1};
static inline uint32_t kame_owner_id() noexcept {
    KameTlsPage *pg = kame_page();
    uint32_t id = pg->owner_id;
    if(__builtin_expect(id == 0, 0)) {
        // (§hot-tls teardown sentinel) Post-cleanup destructors on macOS read
        // `&g_teardown_page` (`owner_id == 0, torn_down == 1`).  Never stamp a
        // non-zero id onto a torn-down page or the shared sentinel: `owner_id`
        // must stay 0 so the hot owner-check never matches it.
        if(__builtin_expect(pg->torn_down != 0u, 0))
            return 0;
        do { id = s_owner_id_next.fetch_add(1, std::memory_order_relaxed); }
        while(id == 0);   // skip the reserved 0 on 32-bit wrap
        pg->owner_id = id;
    }
    return id;
}

// (§thread-list) Owner frees go onto the freeing thread's own list for the
// slot's bucket (KameTlsPage::m_slots[b].freelist_head), not onto a freelist
// of the slot's chunk, and mallocs pop that list.  So a miss means the thread
// has no free slot of the bucket at all, and goes straight to bitmap room
// (allocate_chunk_path): there is no other list to look in -- no walk of the
// chunks (§fl-scan's), no shortcut to re-aim, no mark for a freelist found
// empty (FL_UNTRACKED).  The bucket comes from the slot prefix (borrow
// tier), the chunk's m_base_bucket (FS=true), or m_sizes (full tier, which
// records (N << 8) | bucket).  A slot on a list is still bit-set in its
// chunk's bitmap, as a freelist entry was, so the chunk counts as live and
// is never released under the list; thread exit hands every list back to
// the slots' chunk freelists, which its walk drains to the bitmaps.
// (§tl-cap) A list holds at most KAME_TL_CAP_BYTES of freed memory: past it
// a free goes back to its chunk, so memory a thread no longer allocates is
// released (tl_push).  A chunk's m_freelist_head[] otherwise only carries
// an FS=true chunk's slots to a miss -- its pre-fill, or the rest of a word
// allocate_pooled claimed -- which tc_miss moves onto the empty list whole.
constexpr bool bucket_is_var(unsigned b) noexcept {
	return b == 6 || b == 8 || b == 10 || b == 12 || b == 14 || b == 16
	    || (b >= 24 && b < (unsigned)ALLOC_NUM_BUCKETS);
}
struct TierLocalBucket {
	uint8_t v[8][KAME_LOCAL_BUCKETS];     // [log2(ALIGN) - 5][local] -> bucket, 0xFF none
	constexpr TierLocalBucket() : v{} {
		for(unsigned t = 0; t < 8; ++t)
			for(unsigned l = 0; l < (unsigned)KAME_LOCAL_BUCKETS; ++l) v[t][l] = 0xFFu;
		for(unsigned b = 0; b < (unsigned)ALLOC_NUM_BUCKETS; ++b)
			if(bucket_is_var(b))
				v[__builtin_ctz(kBucketAlign[b]) - 5][kBucketLocalId[b]] = static_cast<uint8_t>(b);
	}
};
inline constexpr TierLocalBucket kTierLocalBucket{};
// No two buckets of one template share a local id -- it indexes the chunk's
// m_freelist_head[] -- and every id is < KAME_LOCAL_BUCKETS (an index past
// it does not compile here).
constexpr bool tier_local_ids_distinct() {
	bool seen[8][KAME_LOCAL_BUCKETS] = {};
	for(unsigned b = 0; b < (unsigned)ALLOC_NUM_BUCKETS; ++b)
		if(bucket_is_var(b)) {
			bool &s = seen[__builtin_ctz(kBucketAlign[b]) - 5][kBucketLocalId[b]];
			if(s) return false;
			s = true;
		}
	return true;
}
static_assert(tier_local_ids_distinct() && kTierLocalBucket.v[0][0] == 6
              && kTierLocalBucket.v[0][5] == 16 && kTierLocalBucket.v[3][1] == 32
              && kTierLocalBucket.v[3][8] == 39 && kTierLocalBucket.v[7][3] == 51,
              "kTierLocalBucket must match kBucketAlign / kBucketLocalId");

// (§thread-list) Diagnostic counters, off unless -DKAME_FL_STATS.
#ifdef KAME_FL_STATS
struct FlStats {
	std::atomic<uintptr_t> miss{0}, splice{0}, fit_filed{0}, fit_taken{0}, spill{0}, spill_release{0},
	    idle_returned{0};
	~FlStats() {
		std::fprintf(stderr, "[kame fl-stats] misses=%lu splices=%lu | fit filed %lu taken %lu"
		             " | spilled %lu, idle slots returned %lu, chunks released %lu\n",
		             (unsigned long)miss.load(), (unsigned long)splice.load(),
		             (unsigned long)fit_filed.load(), (unsigned long)fit_taken.load(),
		             (unsigned long)spill.load(), (unsigned long)idle_returned.load(),
		             (unsigned long)spill_release.load());
	}
};
static FlStats g_fl_stats;
#  define KAME_FLS(f) g_fl_stats.f.fetch_add(1, std::memory_order_relaxed)
#  define KAME_FLS_ADD(f, n) g_fl_stats.f.fetch_add((n), std::memory_order_relaxed)
#else
#  define KAME_FLS(f) ((void)0)
#  define KAME_FLS_ADD(f, n) ((void)0)
#endif
//! (§thread-list) Push `p` onto this thread's list for `bucket`.
// (§tl-cap) The cap of a bucket's list: KAME_TL_CAP_BYTES of memory its
// owner freed onto it.  Beyond it a free goes back to its chunk's bitmap
// itself (owner_spill), where an emptied chunk is released and a partly
// freed one waits on the fit lists -- without it a thread that frees one size
// and goes on to allocate another kept the first size's memory for good (400
// MiB of 64 B freed, then 400 MiB of 1 KiB: 1053 MiB against mimalloc's 480;
// with it 631).  The freed slot goes, not the oldest: its return touches only
// its chunk's bitmap word and header, which stay warm, while an old slot's
// way back runs through memory freed long ago, a dependent miss a slot.
// f9e5cb9b3 returned the oldest -- a list sealed at 256 KiB, past 15 of those
// the oldest returned in one free -- and freeing 200 MiB in a random order on
// the M3 then took up to 4.9 ms in one free at 16 B (1.2 ms at 64 B), 130 ns
// a free on average; returning the freed slot, 11 us at most and 13 ns a free
// (7 ns with no cap at all).  4 MiB: under random replacement the free slots
// of a bucket wander up to a few MiB, and 1 MiB spilled half as often again
// and left 15 % more RSS (replace1, 100 K live of 16..4096 B).  A slot below
// the full tier counts KAME_TL_SLOT_COST more than its size, so that a list of
// small slots is short too: the chunks a list can hold, and what
// tl_reclaim_idle walks to give them back, go by its slots, not its bytes --
// 4 MiB of 16 B slots is 262144 of them, with the cost about 4000 (400 MiB of
// 16 B freed in a random order, then 400 MiB of 1 KiB: 899 MiB without it,
// 777 with it, as with the oldest returned).  The full tier's slots are 4 KiB
// and up, few enough already, and there the add alone moved bench_loop 16 KiB
// to 0.93x, by code placement.  `bytes` is that weight as the caller has it to
// hand (a bucket * 16, the borrow prefix's SIZE, N << shift; plus the cost):
// any measure of it will do.
#ifndef KAME_TL_CAP_BYTES
#  define KAME_TL_CAP_BYTES (4u << 20)
#endif
#ifndef KAME_TL_SLOT_COST
#  define KAME_TL_SLOT_COST 1024u
#endif
#if defined(KAME_TL_SEG_BYTES) || defined(KAME_TL_SEGS)
#  error "KAME_TL_SEG_BYTES / KAME_TL_SEGS went with the sealed segments: past KAME_TL_CAP_BYTES a list returns the freed slot"
#endif
constexpr unsigned tl_slot_bytes(unsigned b) noexcept {
	return (b <= 23u) ? (b ? b * 16u : 16u) : kBucketNewSlot[b];
}
// What a slot counts for against the cap: its size, and below the full tier
// KAME_TL_SLOT_COST more, so that a list of small slots is short too.
constexpr unsigned tl_slot_weight(unsigned b) noexcept {
	return tl_slot_bytes(b) + ((b < 40u) ? (unsigned)(KAME_TL_SLOT_COST) : 0u);
}
static void tl_return_bucket(KameTlsPage *pg, unsigned b) noexcept;
static void tl_reclaim_idle() noexcept;
static inline void tl_push(KameTlsPage *pg, unsigned bucket, void *p,
                           PoolAllocatorBase *chunk, uintptr_t bytes) noexcept {
	char *&h = pg->m_slots[bucket].freelist_head;
	char *head = h;
	uintptr_t below = bytes;
	if(head) {   // the head's second word; every slot is >= 16 B
		below += reinterpret_cast<uintptr_t *>(head)[1];
		if(__builtin_expect(below > (uintptr_t)(KAME_TL_CAP_BYTES), 0))
			return PoolAllocatorBase::owner_spill(chunk, p);
	}
	reinterpret_cast<char **>(p)[0] = head;
	reinterpret_cast<uintptr_t *>(p)[1] = below;
	h = static_cast<char *>(p);
}

// (§S7) The §36 orphan Treiber-stack packing (biased chunk ptr + 18-bit ABA
// tag in s_orphan_head, ORPHAN_PTR_BIAS / ORPHAN_TAG_MASK) is retired with the
// stack itself — the atomic_shared_ptr orphan chain needs no ABA tag (the
// smart-ptr refcount keeps a popped node alive across the CAS).
static_assert(((size_t)ALLOC_MIN_CHUNK_SIZE % ((size_t)1 << 18)) == 0,
              "ALLOC_MIN_CHUNK_SIZE must be a multiple of 2^18 so the unit "
              "boundary (= biased PoolAllocator ptr) has 18 low zero bits");

// (§28.2 / §28.4 / §28.5) Tier-attribution counters for kame_pool_get_stats.
//
// HISTORY:
//   §28.2 single global atomic per counter — 10x MT regression
//         (cache-line bouncing on every alloc/free).
//   §28.4 LRC_STATS_SHARDS=64 cache-line-aligned shards — fixed up to 64T,
//         but 128T re-introduces 2-way coherence collisions on the dedicated
//         tier's hot path (≈ 17 % drop at 64 KiB / 128T on Ohtaka).
//   §28.5 (this commit) DROP the running counters entirely — they were pure
//         telemetry for `kame_pool_get_stats()`, never used by allocator
//         logic.
//
//   * `dedicated_chunk_bytes` is recomputed on demand by walking the region
//     bitmap + back_offset table (already walked for `chunks_live`).  A
//     bit-7 dedicated marker on a base-unit's back_offset selects the
//     chunk; its DEDICATED_SIZE header field gives the size.  Includes
//     cache-parked dedicated chunks too — see header doc.
//   * `large_alloc_count` / `large_alloc_bytes` use 2 plain global atomics.
//     Large allocs (4..32 MiB) are rare (multi-MiB ⇒ ~kHz/thread at most),
//     so a single cache line is fine — no measurable contention.
// Pointer-width counters so i486 (no CMPXCHG8B) doesn't need libatomic.
// Live values are bounded by VA size on 32-bit (≤ 4 GiB), so size_t fits;
// the 32-bit "transiently negative" concern is replaced by unsigned-wrap
// semantics — a fetch_sub that briefly underflows produces ~SIZE_MAX, which
// the "> cap" pre-push gate naturally rejects (push refused), exactly the
// effect the prior signed `int64_t` clamp produced.
static std::atomic<size_t> g_large_alloc_count{0};
static std::atomic<size_t> g_large_alloc_bytes{0};

static inline void stats_inc_large(std::size_t mmap_size) noexcept {
    g_large_alloc_count.fetch_add(1, std::memory_order_relaxed);
    g_large_alloc_bytes.fetch_add(mmap_size, std::memory_order_relaxed);
}
static inline void stats_dec_large(std::size_t mmap_size) noexcept {
    g_large_alloc_count.fetch_sub(1, std::memory_order_relaxed);
    g_large_alloc_bytes.fetch_sub(mmap_size, std::memory_order_relaxed);
}

#if KAME_FAST_TSD
// Fast pthread-TSD bypass of macOS TLV thunk for KameTlsPage.
// See header for the design overview.  This global carries the discovered
// byte offset within the pthread struct (= `kame_thread_pointer()`) where
// our pthread_key's TSD slot lives.  Zero means "not yet initialised";
// the hot accessor (`kame_page()` in the header) falls to `tls_page_ie`
// or calls `kame_page_cold()` in that state.
std::size_t s_kame_page_tsd_offset = 0;

namespace {
pthread_key_t s_kame_page_key;

// Constructor priority 101: runs early but after libc/libpthread
// constructors at priorities <= 100.  If pthread_key_create or the
// sentinel scan fails, the offset stays 0 and the allocator stays on
// the TLV path with no further runtime overhead (degraded mode).
//
// Inter-TU ordering: other TUs' constructor(101)s may run before this
// one and call operator new; they hit the TLV/IE fallback (offset == 0),
// which is safe.  Once we run, subsequent allocations on the main
// thread go through fast TSD.  Other threads plant their own TSD slot
// lazily on their first allocation via `kame_page_cold` below.
__attribute__((constructor(101)))
void kame_tls_init_fast() noexcept {
    char *tp = kame_thread_pointer();
    if( !tp) {
#if defined(KAME_FIXED_TSD_SLOT) && (KAME_FIXED_TSD_SLOT)
        fprintf(stderr, "kamepoolalloc FATAL: KAME_FIXED_TSD_SLOT build but "
            "no thread pointer at init.\n");
        abort();
#else
        return;
#endif
    }

#if defined(KAME_FIXED_TSD_SLOT) && (KAME_FIXED_TSD_SLOT)
    // Fixed-slot build (opt-in; see kame_page()).  The hot path baked
    // KAME_FIXED_TSD_SLOT as the TSD byte offset (no runtime
    // `s_kame_page_tsd_offset` load, no offset guard — mimalloc-parity).
    // Force OUR OWN pthread key to land exactly at that slot: allocate
    // keys until the sentinel scan reports the baked offset.  Held probe
    // keys must NOT be deleted mid-spin — `pthread_key_create` hands out
    // the lowest free slot, so deleting one would let the next create
    // reuse it and never advance; delete them only AFTER the hit, to
    // return them to the PTHREAD_KEYS_MAX budget.  No runtime fallback
    // exists (a graceful fast/slow switch costs the hot path, and a
    // dlopen'd interposer does NOT retroactively rebind malloc — both
    // measured), so on overshoot / key exhaustion, fail loudly.
    {
        const std::size_t WANT = (std::size_t)(KAME_FIXED_TSD_SLOT);
        enum { MAX_SPIN = 480 };               // < PTHREAD_KEYS_MAX (512)
        pthread_key_t held[MAX_SPIN];
        int  nheld = 0;
        bool hit = false;
        for(int i = 0; i < (int)MAX_SPIN; ++i) {
            pthread_key_t k;
            if(pthread_key_create(&k, nullptr) != 0) break;   // key exhaustion
            // Unique sentinel per iteration so the scan can never match a
            // previously-held key's slot.
            const uintptr_t sent =
                (uintptr_t)0xDEAD600D11AA0000ull ^ (uintptr_t)(unsigned)i;
            pthread_setspecific(k, (void *)sent);
            std::size_t off = 0; bool got = false;
            for(std::size_t o = 0; o < 4096; o += 8)
                if(*reinterpret_cast<uintptr_t *>(tp + o) == sent) {
                    off = o; got = true; break;
                }
            if(got && off == WANT) { s_kame_page_key = k; hit = true; break; }
            held[nheld++] = k;                 // hold to advance the allocator
            if(got && off > WANT) break;        // overshot — cannot go back
        }
        for(int i = 0; i < nheld; ++i) pthread_key_delete(held[i]);
        if( !hit) {
            fprintf(stderr,
                "kamepoolalloc FATAL: built with -DKAME_FIXED_TSD_SLOT=%zu, but "
                "could not place a pthread TSD key at that slot (overshoot or "
                "key exhaustion) on this runtime. Rebuild with a reachable "
                "KAME_FIXED_TSD_SLOT (probe s_kame_page_tsd_offset for this "
                "OS), or drop the flag for the robust runtime-offset build.\n",
                WANT);
            abort();
        }
        s_kame_page_tsd_offset = WANT;          // cold-path readers (teardown) use it
        pthread_setspecific(s_kame_page_key, &g_tls_page);
        tls_page_ie = &g_tls_page;
    }
#else
    if(pthread_key_create(&s_kame_page_key, nullptr) != 0) return;

    // Sentinel scan: plant a magic value via the POSIX API, then walk
    // the pthread struct to find which byte offset received it.  POSIX
    // doesn't expose the layout, but the implementation must store the
    // value somewhere reachable from the thread pointer for
    // `pthread_getspecific` to be fast — we rely on it being a fixed
    // offset, true for both Apple's libc and glibc.
    const uintptr_t sent1 = (uintptr_t)0xDEAD600D11AA1234ull;
    pthread_setspecific(s_kame_page_key, (void *)sent1);

    std::size_t off1 = 0;
    // 4 KiB upper bound covers all libc TSD layouts we know about
    // (Apple reserves slots 0..N, then user keys start; offsets are
    // typically < 2 KiB).  Stride 8 — slot is a pointer.
    for(std::size_t off = 0; off < 4096 && !off1; off += 8) {
        uintptr_t v = *reinterpret_cast<uintptr_t *>(tp + off);
        if(v == sent1) off1 = off;
    }

    if(off1) {
        s_kame_page_tsd_offset = off1;
        // Plant THIS thread's (= typically the main thread's) TSD slot
        // now so the next allocation hits the fast path on the first try.
        // Touching the __thread struct triggers TLV lazy init; the
        // resulting address is stable for this thread's life.
        pthread_setspecific(s_kame_page_key, &g_tls_page);
        tls_page_ie = &g_tls_page;
    }
    else {
        // Scan failed — leave offset at 0 (degraded TLV-only mode).
        pthread_setspecific(s_kame_page_key, nullptr);
    }
#endif
}
} // anon namespace

// Cold path for the fast-TSD accessor in the header.  Called when
// either guard branch fails (offset == 0 → pre-init; or TSD slot
// null → first allocation on this thread, plant the pointer).
// NO [[clang::preserve_most]] — older Apple clang's x86-64 preserve_most
// CSR set includes RAX, so the epilogue restored the caller's entry RAX
// over the pointer return value (Intel-only Release startup crash; see
// the header declaration for the full post-mortem).
__attribute__((cold, noinline))
KameTlsPage *kame_page_cold() noexcept {
    // (dylib TLV-bootstrap leak fix) Park the fast-TSD slot at the teardown
    // sentinel BEFORE the general-dynamic `&g_tls_page` access below.
    //
    // In a DYLIB build, that first thread_local touch makes dyld lazily
    // instantiate this image's per-thread TLV block (all our thread_locals:
    // g_tls_page + tls_cross_dealloc_batch (16 KiB) + the per-ALIGN s_tls +
    // tls_alloc_thread_exit_cleanup, ~32 KiB) via a single `malloc` — which the
    // dylib interposes.  Routed into the pool, that malloc claims a ~32 KiB
    // chunk to hold the process's OWN per-thread TLS; at thread exit dyld frees
    // the block off the pool's per-thread reclaim discipline, so the chunk is
    // never returned -> ~8 units leaked PER THREAD (unbounded across thread
    // churn).  Confirmed by lldb: deallocate -> kame_page() -> kame_page_cold ->
    // _tlv_get_addr -> dyld instantiateVariable -> malloc -> kame_pool_malloc.
    //
    // Parking the slot at g_teardown_page makes that re-entrant malloc observe
    // kame_thread_torn_down()==true in cold_first_access / new_redirected_large,
    // so it falls to libsystem_malloc_for_pool (the real heap) instead of the
    // pool.  The TLV block is then never pooled, and its eventual free passes
    // straight through (radix ABSENT -> libsystem free).  The slot is restored
    // to the real page before returning, so the outer caller is unaffected.
    //
    // Inline/static builds (production kame.app / kame.exe) reach g_tls_page via
    // initial-exec / static TLS — the block is allocated by the kernel at thread
    // creation, NOT via malloc — so no re-entry occurs and this parking is inert.
    char *tp = (s_kame_page_tsd_offset != 0) ? kame_thread_pointer() : nullptr;
    if(tp)
        *reinterpret_cast<KameTlsPage **>(tp + s_kame_page_tsd_offset) = &g_teardown_page;
    KameTlsPage *p = &g_tls_page;   // one GD TLV — cold, paid once per thread
    tls_page_ie = p;
    if(s_kame_page_tsd_offset != 0) {
        pthread_setspecific(s_kame_page_key, p);
        if(tp)
            *reinterpret_cast<KameTlsPage **>(tp + s_kame_page_tsd_offset) = p;
    }
    return p;
}
#endif // KAME_FAST_TSD

// Forward decl for `drain_thread_slot_freelists` — now a retained no-op
// stub (see its definition).  Owner-thread freelists are no longer in a
// global `g_thread_slots[]` array; each chunk's freelist is chunk-local
// (`m_freelist_head[]`) and is drained per-chunk by
// `release_dll_chunks_for_thread` before that chunk's BIT_OWNED clear.
// Kept as a symbol so the `~AllocThreadExitCleanup` call site stays valid.
namespace { void drain_thread_slot_freelists() noexcept; }

// (§22) Unified per-thread large-recycle cache, shared by BOTH large
// tiers so a tight alloc/free loop of 64 KiB–32 MiB reuses warm VA+pages
// instead of paying the per-cycle release every time:
//   - LRC_CHUNK : §15 dedicated multi-unit chunks (64 KiB–4 MiB).  The
//                 claim bits stay SET while cached (so no other thread can
//                 re-claim the units); reuse returns the payload directly
//                 with the chunk_header intact — NO claim_chunk, NO madvise.
//                 True release (on eviction / thread-exit) = the N-bit
//                 bitmap-CAS claim-clear + madvise inside deallocate_chunk.
//   - LRC_MMAP  : §19 single-mmap large allocs (4 MiB–32 MiB).  The VA
//                 stays mapped while cached (radix CLEARED for double-free
//                 routing); reuse re-registers the radix.  Release = munmap.
// The freeing thread wins the kind's single-winner clearing CAS (bitmap
// N-bit for chunk, radix for mmap) and is thus the unique owner, so the
// deferred release is race-free regardless of thread-exit ordering.  The
// `kind` tag selects the release backend on eviction.  Cache + helpers are
// defined far below (after deallocate_chunk / the mmap helpers); these are
// forward decls so the earlier §15 dedicated-chunk paths can reach them.
namespace {
enum { LRC_MMAP = 0, LRC_CHUNK = 1 };
char *large_recycle_pop(std::size_t need, unsigned kind) noexcept;
bool  large_recycle_push(char *base, std::size_t size, unsigned kind) noexcept;
// (§ded-fast) The dedicated-chunk fast paths, defined with the L1 below.
KAME_NOINLINE void deallocate_dedicated(void *p, KameTlsPage *pg) noexcept;
KAME_NOINLINE void *new_redirected_dedicated(std::size_t size) noexcept;
KAME_NOINLINE void *kame_malloc_dedicated(std::size_t size) noexcept;
}

// Per-thread cleanup at thread exit.  chunks are no longer
// pinned via atomic counters; this destructor instead walks each
// (ALIGN, FS) template's per-thread DLL (via the registered
// `release_dll_chunks_for_thread` callbacks), releases the empty
// chunks and hands the thread's group over (§group) to whoever adopts
// it.  Capacity covers the count of distinct PoolAllocator
// template instantiations actually in use by this thread.
namespace {
struct AllocThreadExitCleanup {
    static constexpr int MAX = 32;
    // `noexcept` is part of the function-pointer type since C++17 — the
    // dylib + tests + production builds (cmake `-std=gnu++17`, qmake
    // `CONFIG += c++17`) compile at C++17 so this is well-formed and
    // matches the implementation's `noexcept` declaration.
    using ReleaseDllFn = void (*)() noexcept;
    ReleaseDllFn release_fns[MAX] = {};
    int count = 0;
    //! Register a per-template DLL teardown callback.  Called once per
    //! thread per (ALIGN, FS) template from `allocate_chunk_path` on
    //! the first mmap-fresh path entry.  Dedup'd so repeated calls
    //! are O(count) but idempotent.
    void add(ReleaseDllFn fn) noexcept {
        for(int i = 0; i < count; ++i)
            if(release_fns[i] == fn) return;
        if(count < MAX) release_fns[count++] = fn;
    }
    ~AllocThreadExitCleanup() noexcept {
        // `drain_thread_slot_freelists()` is a retained no-op stub now
        // (see its definition); the per-chunk freelist drain has been
        // folded into the per-template DLL walk below
        // (`release_dll_chunks_for_thread`), which drains each chunk's
        // freelist right before clearing its BIT_OWNED.  Call kept for
        // call-site / ABI stability.
        drain_thread_slot_freelists();
        // Empty every per-bucket list BEFORE the DLL teardown walk.
        // Otherwise a later TLS destructor that allocates could pop a
        // slot of a chunk that's about to be released.  After this loop
        // `new_redirected` finds each list empty and falls to
        // `cold_first_access`, which observes `s_alloc_tls_off == true`
        // (set a few lines below) and returns `std::malloc(size)`.
        // Use tls_page_ie for the drain path (TSD slot may already be
        // cleared at thread-exit; IE fallback is safe here).
        {
#if KAME_FAST_TSD
            KameTlsPage *pg = tls_page_ie ? tls_page_ie : &g_tls_page;
#else
            KameTlsPage *pg = &g_tls_page;
#endif
            // (§thread-list) Hand every list back to the slots' chunks: each
            // slot onto its chunk's freelist for its local id, which the
            // per-template walk below drains to the bitmap.  All are ours
            // (only our owner's frees and the pre-fill splices fill our lists).
            for(int b = 0; b < ALLOC_NUM_BUCKETS; ++b) {
                char *s = pg->m_slots[b].freelist_head;
                pg->m_slots[b].freelist_head = nullptr;
                while(s) {
                    char *next = *reinterpret_cast<char **>(s);
                    PoolAllocatorBase::tl_return_to_chunk(s);
                    s = next;
                }
            }
        }
        // Walk each registered template's per-thread DLL.  Each
        // callback wipes its own `s_tls` slots first, then iterates with
        // cached-next, releasing the empty chunks and handing the group
        // over (§group).  See
        // `PoolAllocator<>::release_dll_chunks_for_thread` for details.
        for(int i = 0; i < count; ++i)
            release_fns[i]();
        // Free-path teardown flag, in the page the free path already loads.  Set
        // BEFORE `s_alloc_tls_off` so the two cannot disagree in the window between
        // them.  `~CrossDeallocBatch` arms the same flag — see
        // `kame_mark_thread_torn_down()` for why either destructor may be first.
        kame_mark_thread_torn_down();
        // Signal that pool-allocator TLS is dead.  Read by
        // `is_allocator_thread_active()` from later (pthread_key) TLS
        // dtors.  `new_redirected` itself no longer checks this flag —
        // the per-bucket slot rewrite above is its analogue.
        s_alloc_tls_off = true;
        // (§hot-tls teardown sentinel) Point this thread's fast-TSD page
        // slot at the static teardown sentinel.  After this, any later
        // pthread_key dtor (e.g. libc++ ~__thread_struct) that frees a pool
        // pointer reaches `deallocate` → owner-id mismatch (sentinel
        // owner_id == 0) → cold `deallocate_pooled`, whose
        // `kame_thread_torn_down()` reads that page's `torn_down` and takes a TLS-free path
        // WITHOUT re-touching `s_tls` — whose TLV may
        // already be finalized, so a `_tlv_get_addr` re-instantiation would
        // `malloc` mid-teardown and trap.  This write is value-only (a
        // pthread TSD slot store, legal during cleanup) — no TLV deref.
        //
        // macOS-only: the sentinel exists solely to give the fast-TSD
        // `kame_page()` a teardown-safe value to return.  On Linux/Windows
        // `tls_page_ie` does not exist (the page is read directly as IE TLS),
        // so there is nothing to redirect — the `torn_down` store above is what
        // `kame_thread_torn_down()` reads there.  Note the asymmetry that this
        // implies, and that cost a real bug: a predicate written as a compare
        // against this sentinel is macOS-only by construction.
#if KAME_FAST_TSD
        tls_page_ie = &g_teardown_page;
        if(s_kame_page_tsd_offset != 0) {
            pthread_setspecific(s_kame_page_key, &g_teardown_page);
            char *tp = kame_thread_pointer();
            if(tp)
                *reinterpret_cast<KameTlsPage **>(tp + s_kame_page_tsd_offset)
                    = &g_teardown_page;
        }
#endif
    }
};
// Raw `thread_local` — the kamepoolalloc dylib boundary already
// ensures a single shared instance across all plugin DLLs/dylibs
// that link against us, so the cross-DLL slot-sharing concern that
// motivated `XThreadLocal` upstream is gone.
//
// First-touch re-entry safety: C++ thread_local lazy init on macOS
// uses `tlv_allocate_and_initialize_for_key` (libsystem) for the
// storage, and `__cxa_thread_atexit` registers the dtor via
// libcxxabi's `malloc` — both libsystem-malloc paths.  Neither
// recurses into our pool, so first-touch from `allocate()` is safe.
//
// Destruction order: C++ destroys thread_locals in reverse order of
// construction completion.  `AllocThreadExitCleanup` is touched first
// (via `tls_alloc_thread_exit_cleanup.add(...)` in the allocate() hot path),
// `CrossDeallocBatch` second (via `push(...)` in deallocate); so the
// batch is flushed before AllocThreadExitCleanup tears down chunks — the
// ordering invariant the previous XThreadLocal PerThread LIFO chain
// guaranteed.
thread_local AllocThreadExitCleanup tls_alloc_thread_exit_cleanup ALLOC_TLS_IE_ATTR;   // (§tls-ie)

// Cross-thread dealloc batch — per-thread parallel arrays of slot
// pointers and their owning chunks.  Parallel-array (SoA) layout is
// chosen over the natural AoS (`struct { chunk, slot }`) so that
// after sorting, the per-chunk `slot` subarray is *contiguous in
// memory* — directly passable to `chunk->batch_return_to_bitmap`
// without an intermediate copy.
//
// On flush:
//   1. Insertion-sort the (chunks, slots) pair by (chunk, slot)
//      lexicographically — chunk primary key for grouping, slot
//      pointer secondary key so the per-chunk slot subarray is
//      pointer-sorted (= m_flags-word-index-sorted).  In-place,
//      swap-based, no allocation.  Insertion sort is the right
//      choice at CAP=16: O(n²/2) ≈ 128 compares worst, but it's
//      branch-friendly and cache-warm on the tiny SoA arrays.
//   2. Walk chunk runs, hand each `chunk->batch_return_to_bitmap`
//      the contiguous `&slots[run_start], run_len`.  The chunk's
//      bitmap clear (in `batch_clear_impl`) walks the sorted slots
//      once, merging adjacent same-word slots into one CAS — O(n)
//      total, no temporary allocation, no m_count-proportional
//      bookkeeping.
//
// Why batching beats CAP=1 here despite the earlier ohtaka result:
// the old `batch_clear_impl` paid O(m_count) bookkeeping per call
// regardless of n, so n=1 calls were ~150 cycles of pure overhead
// per slot.  Now the bookkeeping is O(n) (slot-walk + adjacent
// same-word merge), so n>1 wins purely from coalesced CAS reduction
// whenever slots happen to share an m_flags word.
//
// CAP=16 chosen by the earlier sweep (HWM trade-off — see git log).
// Re-tune-able now that the O(n) impl removes the throughput cost
// curve.
struct CrossDeallocBatch {
    // Small-slot cross-thread free batch used by FS=true (16..240 B) and
    // small-unit FS=false borrow tiers (ALIGN <= 64, up to ~2 KiB via
    // `push_var` with CAP_VAR = 256; larger FS=false tiers ALIGN >= 256
    // bypass cross-batch in `deallocate_pooled`).  Sorting by (chunk, slot)
    // at flush groups frees by chunk (amortising `rv_take_q` / `rv_push` to
    // once per chunk run) and merges same-word slots into one CAS per word.
    //
    // CAP=1024 chosen for L1d-resident accumulation:
    //   16 B / entry × 1025 entries = 16.4 KiB.
    // Most modern L1d is 32-64 KiB; the buf fits with room for other
    // working set.  Per-thread; 128 threads × 16 KiB = 2 MiB total —
    // acceptable for the throughput win expected on NUMA.
    //
    // Sort cost (~20000 cycles for 1024 entries) amortised over
    // 1024 pushes ≈ 20 cycles/push — break-even with current CAP=1
    // direct dispatch IF average coalescing factor > 1.08 (saves >
    // 8 % of CAS, which at ~250 cycles per cross-socket CAS = 20
    // cycles/push).  Realistic FS=true workload (STM Payload deep-
    // copies, identical-size objects from a few chunks) should
    // comfortably exceed this.
    static constexpr int CAP = 1024;
    CrossDeallocEntry buf[CAP + 1];   // +1 = sentinel slot
    int               count = 0;
    //! (§75 / G5) Flush threshold — CAP normally, 1 while this thread is
    //! marked realtime, so each free settles its own slot instead of one
    //! free in CAP paying for the whole buffer.
    //!
    //! Why a member rather than a `g_rt_thread` test in `deallocate_pooled`:
    //! that test cost a MEASURED ~4 % of cross-thread 32 B free throughput
    //! (285.9 -> 271.8 M free/s, base vs branch, 5/5 reps), because on a
    //! macOS dylib a `thread_local` access goes through the `_tlv_get_addr`
    //! thunk — a call, on a ~3.5 ns operation.  This field lives in a struct
    //! `push` already dereferences, so reading it adds no TLS access at all.
    int               cap = CAP;

    //! FS=true path: hold and batch.  Caller passes its own `this`
    //! as `c` (the chunk).
    void push(PoolAllocatorBase *c, void *s) noexcept {
        if(count >= cap) flush();
        buf[count++] = {c, s};
    }

    //! FS=false (ALIGN <= 64) path: smaller flush threshold (CAP_VAR = 256)
    //! so larger variable-size slots (up to ~2 KiB) cap per-thread held
    //! backlog at 256 slots (~256 KiB at 1 KiB) instead of CAP = 1024.
    static constexpr int CAP_VAR = 256;
    void push_var(PoolAllocatorBase *c, void *s) noexcept {
        if(count >= (cap < CAP_VAR ? cap : CAP_VAR)) flush();
        buf[count++] = {c, s};
    }

    //! Direct/adaptive dispatch path — FS=true only (    //! FS=false bypasses cross-batch entirely in `deallocate_pooled`
    //! and never reaches this template).
    //!
    //! FS=true: adaptive.  Reads the chunk's `m_last_coalesce_x16`
    //! hint (relaxed); routes to hold when ≥ per-ALIGN threshold
    //! (compile-time folded), else direct.  Epsilon-greedy explore
    //! force-holds once per `EXPLORE_PERIOD` to re-measure chunks
    //! whose hint dropped below threshold.
    //!
    //! FS=true thresholds (compile-time tiers):
    //!
    //!   ALIGN ≤  64  → 20  (1.25×)
    //!   ALIGN ≤ 128  → 24  (1.50×)
    //!   ALIGN ≤ 256  → 29  (1.81×)
    //!   ALIGN >  256 → 35  (2.19×)
    //!
    //! Not static — the explore counter lives in the per-thread
    //! batch instance, naturally TLS-local.
    static constexpr int EXPLORE_PERIOD = 128;
    int explore_counter = 0;

    template <unsigned ALIGN>
    void push_direct(PoolAllocatorBase *c, void *s) noexcept {
        constexpr uint8_t threshold_x16 =
            (ALIGN <=  64) ? 20 :
            (ALIGN <= 128) ? 24 :
            (ALIGN <= 256) ? 29 : 35;
        bool hold;
        if(++explore_counter >= EXPLORE_PERIOD) {
            explore_counter = 0;
            hold = true;                                // explore
        }
        else {
            hold = c->m_last_coalesce_x16.load(
                       std::memory_order_relaxed) >= threshold_x16;
        }
        if(hold) {
            push(c, s);
            return;
        }
        CrossDeallocEntry tmp[2] = {{c, s}, {nullptr, nullptr}};
        // (§revive) The owner learns of the room through its anchor's
        // revival stack, pushed from inside batch_return_to_bitmap.
        c->batch_return_to_bitmap(tmp);
    }

    void flush() noexcept {
        if(count == 0) return;
        // Sort by (chunk, slot) lex — chunk primary key for grouping,
        // slot pointer secondary key so each chunk run is pointer-
        // ascending (= m_flags-word-ascending).  std::sort introsort,
        // no heap, in-place swap-based.
        std::sort(buf, buf + count,
                  [](const CrossDeallocEntry &a, const CrossDeallocEntry &b) {
                      if(a.chunk != b.chunk) return a.chunk < b.chunk;
                      return a.slot < b.slot;
                  });
        // Plant the sentinel after the live count so the chunk-side
        // walk terminates by `entries[k].chunk == this` failing,
        // without a length check.
        buf[count] = {nullptr, nullptr};
        // Walk chunk runs.  `batch_return_to_bitmap` consumes the run
        // starting at `&buf[i]` (entries[k].chunk == this until
        // sentinel / next chunk), returns the count, caller advances.
        // (§revive) It also tells the chunk's owner about the room, by
        // pushing the chunk onto the owner's anchor -- no owner TLS is
        // touched, so teardown needs no special case (the force-walk hint
        // this replaces stored into the owner's TLS through a raw pointer
        // and was skipped at teardown after musl reclaimed it first).
        int i = 0;
        while(i < count)
            i += buf[i].chunk->batch_return_to_bitmap(&buf[i]);
        count = 0;
    }
    ~CrossDeallocBatch() noexcept {
        flush();
        // Arm the free-path bypass AFTER the real backlog has gone back to the
        // bitmaps: from here on `this` is a destroyed object, and a later free
        // (a pthread_key destructor — glibc runs `__nptl_deallocate_tsd` after
        // `__call_tls_dtors`, and kamestm registers one) must not resurrect it.
        // If `~AllocThreadExitCleanup` ran first the flag is already set; if it
        // did NOT, this is the only thing standing between that later free and a
        // dead batch, which is why the flag has two arming sites.
        kame_mark_thread_torn_down();
    }
};
thread_local CrossDeallocBatch tls_cross_dealloc_batch ALLOC_TLS_IE_ATTR;   // (§tls-ie)

// drain_thread_slot_freelists (defined below) is a retained no-op stub.
// Owner-thread freelists are chunk-local and drained per-chunk by
// `release_dll_chunks_for_thread` (per-template DLL walk) before any
// chunk is released — see that function and the stub's own comment.
// (A return through batch_return_to_bitmap never releases a chunk.)
void drain_thread_slot_freelists() noexcept {
    // Single-slot scratch + trailing nullptr sentinel — satisfies
    // `batch_return_to_bitmap`'s `entries[k].chunk == this` walk
    // contract (one matching entry, then the sentinel terminates).
    //
    // freelists hold p_user pointers for BOTH FS=true and
    // FS=false (the "borrow scheme" puts FS=false's user pointer at
    // slot_start, same convention as FS=true).  `batch_return_to_bitmap`
    // and its MaskFn both work on `entries[k].slot == p_user` directly
    // — for FS=false they read the `{bucket, SIZE}` header from
    // `p_user - 8` (chunk_header pad for slot 0, predecessor's
    // reserved tail otherwise).  No per-FS conversion needed.
    // No-op since follow-up "(1)": owner-thread freelists are now
    // chunk-local (PoolAllocatorBase::m_freelist_head[]), not in the
    // global g_thread_slots[] array.  Each chunk's freelist is drained
    // by `release_dll_chunks_for_thread` (per-template DLL walk) right
    // before that chunk's BIT_OWNED clear — see there.  Kept as an
    // empty symbol so the ~AllocThreadExitCleanup call site and any
    // external references stay valid; the compiler elides it.
}

} // anon namespace

// Atomic helpers moved to allocator_prv.h so the header-inlined
// `batch_clear_impl` template member of PoolAllocator can use them.
#if defined __WIN32__ || defined WINDOWS || defined _WIN32
#else
    #include <sys/mman.h>
#endif
#include <sys/types.h>

// `count_bits` and `find_zero_forward` are now in allocator_prv.h
// (header-visible for inline use by FS=false bucket-freelist push).
// Reference: H. S. Warren, Jr., "Beautiful Code", O'Reilly.

//! \return one bit at the first one from the LSB in \a x.
template <typename T>
inline T find_one_forward(T x) {
	return x & ( ~x + 1u);
}

//! Folds "OR" operations. O(log X).
//! Expecting inline expansions of codes.
//! \tparam X number of zeros to be looked for.
template<typename T>
inline T fold_bits(unsigned int X, unsigned int SHIFTS, T x) {
//	printf("%d, %llx\n", SHIFTS, x);
//	if(x == ~(T)0u)
//		return x; //already filled.
	if(X <  2 * SHIFTS)
		return x;
	x = (x >> SHIFTS) | x;
	if(X & SHIFTS)
		x = (x >> SHIFTS) | x;
	return (2 * SHIFTS < sizeof(T) * 8) ?
		fold_bits(X, (2 * SHIFTS < sizeof(T) * 8) ? 2 * SHIFTS : 1, x) : x;
};

//! Bit scan forward, counting zeros in the LSBs.
//! \param x should be 2^n (a single set bit).
//! \sa find_zero_forward(), find_first_oen().
//!
//! Compiles to `bsf`/`tzcnt` on x86 and `rbit;clz` on ARM64 via
//! __builtin_ctzll, so this single implementation covers every arch the
//! pool allocator supports. The former x86 inline-asm form is preserved
//! behind the same guard as a backstop for exotic toolchains.
template <typename T>
inline unsigned int count_zeros_forward(T x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(static_cast<unsigned long long>(x));
#elif defined __i386__ || defined __i486__ || defined __i586__ || defined __i686__ || defined __x86_64__
	T ret;
	asm ("bsf %1,%0": "=q" (ret) : "r" (x) :);
	return ret;
#else
	return count_bits(x - 1);
#endif
}

//template <int X, typename T>
//inline T find_training_zeros_tedious(T x) {
//	T ret = ((T)1u << X) - 1u;
//	while(x & ret)
//		ret = ret << 1;
//	ret = find_one_forward(ret);
//	if(ret > (T)1u << (sizeof(T) * 8 - X)) return 0; //checking if T has enough space in MSBs.
//	return ret;
//}

//! Finds training zeros from LSB in \a x using O(log n) algorithm.
//! \arg X number of zeros to be looked for.
//! \return one bit at the LSB of the training zeros if enough zeros are found.
template<typename T>
inline T find_training_zeros (int X, T x) {
//	if( !x) return 1u;
	if(X == sizeof(T) * 8)
		return !x ? 1u : 0u; //a trivial case.
	x = fold_bits(X, 1, x);
	if(x == ~(T)0u)
		return 0; //already filled.
	x = find_zero_forward(x); //picking the first zero from LSB.
	if(x > (T)1u << (sizeof(T) * 8 - X)) return 0; //checking if T has enough space in MSBs.
	return x;
};

inline void *malloc_mmap(size_t size) {
//		fprintf(stderr, "mmap(), %d\n", (int)size);
#if defined __WIN32__ || defined WINDOWS || defined _WIN32
        // Genuine UCRT malloc — NOT the redirected `malloc`.  This IS the
        // pool's region-backing allocator; under KAMEPOOLALLOC_FULL_INTERCEPT
        // a plain `malloc` is IAT-patched to route back into the pool, which
        // would recurse infinitely here (pool → region claim → malloc_mmap →
        // malloc → pool ...).  Mirrors free_munmap's g_real_free.
        // g_real_malloc is resolved before the redirect installs, so the only
        // pre-resolution callers (none on the region path) fall to std::malloc.
        void *p = g_real_malloc ? g_real_malloc(size) : malloc(size);
#else
		void *p = (
			mmap(0, size + ALLOC_ALIGNMENT, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0));
		assert(p != MAP_FAILED);
#endif
		*static_cast<size_t *>(p) = size + ALLOC_ALIGNMENT;
		return static_cast<char *>(p) + ALLOC_ALIGNMENT;
}
inline void free_munmap(void *p) {
		p = static_cast<void *>(static_cast<char *>(p) - ALLOC_ALIGNMENT);
		size_t size = *static_cast<size_t *>(p);
	//	fprintf(stderr, "unmmap(), %d\n", (int)size);
#if defined __WIN32__ || defined WINDOWS || defined _WIN32
        // Genuine UCRT free — NOT the redirected `free`.  This is pool-
        // backing region memory (malloc'd in mmap_new_region); routing it
        // through the pool dispatcher post-redirect would misclassify it.
        // g_real_free is resolved before the redirect is ever installed.
        if(g_real_free) g_real_free(p);
        else free(p);
#else
        int ret = munmap(p, size);
		assert( !ret);
#endif
}

bool g_sys_image_loaded = false;

// =====================================================================
// (§75) Realtime (RT) mode — per-thread opt-in half
// =====================================================================
// §30's `kame_pool_set_realtime_mode` is a PROCESS-wide preset that
// silences *background* maintenance (lazy drain, auto-tune probe,
// thread-exit reclaim).  This is the complementary PER-THREAD half: a
// thread marked realtime never enters the kernel to *return* memory
// (`madvise` / `munmap`) from its own free calls — the pages stay warm
// and the work is deferred: a parked unmap to `kame_pool_rt_drain()`, a
// skipped `madvise` to `kame_pool_trim()` (either is also performed by any
// non-RT thread that later releases the same block).
//
// Why per-thread and not another global: the reclaim syscall runs on
// the *freeing* thread, so gating per-thread confines the RSS cost to
// the RT thread's own working set instead of switching reclaim off for
// every worker in the process.  Costs one predicted-not-taken IE-TLS
// load, and only on cold release paths.
//
// The allocation side cannot simply be deferred (the caller needs the
// memory now), so it gets a *policy* instead — see kame_rt_os_policy_t.
// Per-thread realtime LEVEL (0 = off, 1 = KAME_RT_DEFER, 2 = KAME_RT_STRICT).
// An int rather than a bool because the two levels buy different things at
// very different prices — see `kame_pool_set_realtime_thread`.
// RT_RECLAIMING while the thread is inside `kame_pool_rt_drain` or
// `kame_pool_trim`: it defers nothing then, whatever the process default says.
ALLOC_TLS_IE int g_rt_thread = 0;
constexpr int RT_RECLAIMING = -1;
// Process-wide floor for the DEFER behaviour, so a program can have every
// thread stop making free-path syscalls without reaching into each one.  Read
// only from cold release paths (`rt_defer_active`), so this costs nothing on
// any hot path — which is exactly why the cheap half can be a process default
// and the expensive half cannot.
std::atomic<int> g_rt_default{0};
std::atomic<int> g_rt_os_policy{0};                    // KAME_RT_OS_ALLOW

// (§75 / G6a) Transparent-hugepage policy for the pool's own regions.
// -1 = not yet resolved (consult the environment on first read), then
// 0 = KAME_THP_SYSTEM / 1 = KAME_THP_ALWAYS / 2 = KAME_THP_NEVER.
//
// Deliberately NOT a plain `static const bool` env read like the one it
// replaces: regions are created LAZILY, so a program that enables realtime
// mode after the first allocation would leave every already-mapped region
// on the old policy.  A settable global plus a re-advise walk over the
// region lists (`thp_advise_regions`) closes that gap.
std::atomic<int> g_thp_policy{-1};

//! Every environment knob the allocator reads, read ONCE at load
//! (`kame_pool_read_env`, a constructor(101) that runs before `main`), and
//! never from an allocation.  getenv takes libc's environment lock on macOS
//! (an os_unfair_lock, Darwin 27), and setenv holds that lock while its own
//! malloc runs: with the dylib interposing malloc, that malloc came here, the
//! first chunk of its size class read KAME_POOL_DISABLE_PREFILL by getenv, and
//! libplatform aborted the process ("Trying to recursively lock an
//! os_unfair_lock", SIGKILL) -- CPython's start-up setenv, every run, before
//! its first line (2026-11-17, under DYLD_INSERT_LIBRARIES).  Until
//! the constructor has run, every knob reads as its default: in a dylib build
//! the pool is not active before then (kamepoolalloc_auto_activate, a later
//! constructor of this file), and an inline build only misses a knob for the
//! allocations of other images' initializers.
struct KamePoolEnv {
	bool prefill_disabled = false;   // KAME_POOL_DISABLE_PREFILL
	bool prewarm = false;            // KAME_ALLOC_PREWARM
	bool verbose = false;            // KAME_POOL_VERBOSE
	bool auto_tune_off = false;      // KAME_POOL_AUTO_TUNE=0
	int  thp = 0;                    // KAME_POOL_HUGEPAGE (1) / KAME_POOL_NOHUGEPAGE (2)
};
static KamePoolEnv g_kame_pool_env;
static std::atomic<bool> g_kame_pool_env_read{false};   // set (release) once g_kame_pool_env holds the environment's

//! The knobs: the environment's once the constructor has read them, else the
//! defaults.  Cold paths only (a chunk or region claim, a banner, the lazy
//! interval's first tune).
static KamePoolEnv kame_pool_env() noexcept {
	if(__builtin_expect(g_kame_pool_env_read.load(std::memory_order_acquire), 1))
		return g_kame_pool_env;
	return KamePoolEnv{};
}

static bool kame_env_on(const char *name) noexcept {
	const char *e = std::getenv(name);
	return e && e[0] != '\0' && e[0] != '0';
}

//! Also called by each activator below (idempotent): where the priority-
//! tagged constructor record is dropped (the Windows case the backup
//! activator exists for), the knobs would otherwise keep their defaults for
//! good -- KAME_POOL_VERBOSE=1 included, the switch that shows the pool is on.
//! Every caller runs at load, never from an allocation.
[[gnu::used]] __attribute__((constructor(101)))
static void kame_pool_read_env() noexcept {
	if(g_kame_pool_env_read.load(std::memory_order_acquire))
		return;
	KamePoolEnv env;
	env.prefill_disabled = kame_env_on("KAME_POOL_DISABLE_PREFILL");
	env.prewarm = kame_env_on("KAME_ALLOC_PREWARM");
	env.verbose = kame_env_on("KAME_POOL_VERBOSE");
	const char *tune = std::getenv("KAME_POOL_AUTO_TUNE");
	env.auto_tune_off = tune && tune[0] == '0' && tune[1] == '\0';
	env.thp = kame_env_on("KAME_POOL_HUGEPAGE") ? 1 : kame_env_on("KAME_POOL_NOHUGEPAGE") ? 2 : 0;
	g_kame_pool_env = env;
	g_kame_pool_env_read.store(true, std::memory_order_release);
	// The THP policy from the environment, unless kame_pool_set_thp_policy()
	// has set one already (then the stored value is >= 0 and the CAS fails).
	int expect = -1;
	g_thp_policy.compare_exchange_strong(expect, env.thp, std::memory_order_relaxed,
	                                     std::memory_order_relaxed);
}

//! Resolve the THP policy: the environment's (read at load by
//! kame_pool_read_env) unless an explicit `kame_pool_set_thp_policy()` call
//! has set one.  A region claimed before the constructor has run takes the
//! default (KAME_THP_SYSTEM) without reading the environment -- see
//! KamePoolEnv for why no allocation may call getenv; the CAS makes
//! concurrent first-readers agree, and re-resolution after an explicit set is
//! impossible because the stored value is then >= 0.
static int thp_policy_resolved() noexcept {
	int p = g_thp_policy.load(std::memory_order_relaxed);
	if(__builtin_expect(p >= 0, 1)) return p;
	// Before the constructor: the default, not latched, so that the
	// constructor's CAS can still put the environment's in.
	if( !g_kame_pool_env_read.load(std::memory_order_acquire)) return 0;
	int v = g_kame_pool_env.thp;
	int expect = -1;
	g_thp_policy.compare_exchange_strong(expect, v, std::memory_order_relaxed,
	                                     std::memory_order_relaxed);
	return g_thp_policy.load(std::memory_order_relaxed);
}

//! Width of the RT event counters below.  Pointer-width, NOT `unsigned long
//! long`: on a 32-bit host a 64-bit atomic has no single instruction (i486
//! lacks `cmpxchg8b` entirely, so `fetch_add` degrades to a LOCKED libatomic
//! call — a lock in the free path is precisely what RT mode exists to avoid;
//! i686 has it but pays a CAS loop).  These count mmap/munmap/madvise-class
//! events, never allocations, and the one consumer that must be exact —
//! `rt_section::violations()` in kame_pool.h — is a *delta* under unsigned
//! arithmetic, hence wrap-safe for any span below 2^32.  The rest are pure
//! diagnostics (see below), and 32-bit hosts cap their own address space at
//! 4 GiB anyway, which is why `g_rt_pending_bytes` is already `size_t`.
//! On 64-bit this is `unsigned long long`-wide, so nothing changes there.
using rt_counter_t = std::size_t;

//! Times an RT thread actually entered the kernel for a NEW mapping.
//! This is the number an RT test asserts is zero after prewarming.
std::atomic<rt_counter_t> g_rt_violations{0};
//! Deferred-work counters — RT mode working as designed, not violations.
std::atomic<rt_counter_t> g_rt_deferred_reclaim{0};   // madvise skipped
std::atomic<rt_counter_t> g_rt_deferred_unmap{0};     // munmap deferred
//! VA still held by deferred unmaps.  Without this the growth an RT
//! thread trades for determinism would be invisible.
std::atomic<std::size_t> g_rt_pending_bytes{0};

//! Pending-unmap stack for the §19 large tier.  A deferred block is
//! still mapped but already radix-cleared, so its first page (the dead
//! `LargeAllocMeta`) carries the link — the stack needs no allocation of
//! its own, which is what makes it usable from a free path.
struct RtPendingUnmap {
	RtPendingUnmap *next;
	std::size_t     mmap_size;
};
std::atomic<RtPendingUnmap *> g_rt_pending_unmap{nullptr};

//! (§75 / G5) Ceiling on the VA parked by the deferral above.  An UNBOUNDED
//! deferral queue would trade a bounded free() tail for unbounded RSS/VA —
//! measured: 40 deferred 300 MiB frees park 12.6 GB.  Past the cap a realtime
//! free unmaps inline instead of parking more: bounded memory beats a bounded
//! tail, and `g_rt_forced_releases` makes the trade visible.  Default matches
//! the large-recycle cache's own default appetite (1 GiB).
std::atomic<std::size_t> g_rt_pending_cap{(std::size_t)1 << 30};
//! Times a realtime free had to release inline because the cap was reached.
//! A strict realtime check asserts BOTH this and `g_rt_violations` are zero.
std::atomic<rt_counter_t> g_rt_forced_releases{0};

//! Exclusive-popper gate for the pending stack.  Pushes stay lock-free, but
//! POPS must be serialised: a Treiber pop has to read `head->next`, and that
//! word lives in the very page a concurrent popper may already have unmapped
//! (use-after-unmap → SIGSEGV).  Only poppers take the gate, so a push racing
//! a pop merely makes the popper's CAS retry against the new head.  Whoever
//! takes the whole stack needs it, too.  Not held during a munmap: what has
//! been popped is the popper's alone.
std::atomic<bool> g_rt_settle_gate{false};

//! Waits for the gate, which others hold for a few instructions only.
//! \return false if it stays taken: its holder has been stopped there, or was
//! another thread of the process that this one was forked from.
inline bool rt_settle_gate_wait() noexcept {
	for(unsigned i = 0; g_rt_settle_gate.exchange(true, std::memory_order_acquire); ++i) {
		if(i < 64u)
			pause4spin();
		else if(i < 264u) {
			// Not a yield: at a realtime priority that would not let a holder
			// of a lower one run.
#if defined(__WIN32__) || defined(WINDOWS) || defined(_WIN32)
			Sleep(1);
#else
			struct timespec ts = {0, 50000};
			nanosleep(&ts, nullptr);
#endif
		}
		else
			return false;
	}
	return true;
}


//! True iff this thread must defer free-path reclaim — either because it was
//! marked realtime itself, or because the process default says so.  Not
//! while it is giving memory back on purpose (`RtReclaimScope`).  Cold paths
//! only, so the extra global load is free.
inline bool rt_defer_active() noexcept {
	const int level = g_rt_thread;
	if(level != 0) return level != RT_RECLAIMING;
	return g_rt_default.load(std::memory_order_relaxed) != 0;
}

//! For `kame_pool_rt_drain` and `kame_pool_trim`: what the calling thread
//! releases in this scope reaches the kernel instead of being deferred again
//! by the gate that queued it, and the counters do not tick for it.  Only the
//! thread's own flag changes.  Clearing `g_rt_default` for the duration made
//! the other threads unmap in their own free(), and two such calls at a time
//! could leave it cleared for good: the second one read, and later put back,
//! the 0 of the first.
struct RtReclaimScope {
	RtReclaimScope() noexcept : m_saved(g_rt_thread) { g_rt_thread = RT_RECLAIMING; }
	~RtReclaimScope() { g_rt_thread = m_saved; }
	RtReclaimScope(const RtReclaimScope &) = delete;
	RtReclaimScope &operator=(const RtReclaimScope &) = delete;
private:
	const int m_saved;
};

//! Call at every site about to create a NEW mapping.  Returns false iff
//! the caller must fail the allocation instead (`KAME_RT_OS_FAIL`), which
//! is only safe where a nullptr degrades to the libc fallback.  No-op
//! unless the caller is an RT thread.
inline bool rt_allow_new_mapping(const char *site) noexcept {
	if(__builtin_expect( !rt_defer_active(), 1)) return true;
	g_rt_violations.fetch_add(1, std::memory_order_relaxed);
	int pol = g_rt_os_policy.load(std::memory_order_relaxed);
	if(pol == 2 /*KAME_RT_OS_FAIL*/)  return false;
	if(pol == 3 /*KAME_RT_OS_ABORT*/) {
		fprintf(stderr, "kamepoolalloc: RT violation — %s from a realtime "
		                "thread (KAME_RT_OS_ABORT)\n", site);
		abort();
	}
	return true;
}

#if defined(KAMEPOOLALLOC_DYLIB)
// Dylib mode: auto-activate at dylib load.  `__attribute__((constructor))`
// with the priority slot we already use for `kame_tls_init_fast` (101)
// runs after libc/libpthread (which use ≤100) but before any consumer
// image's static-init — so by the time `main()` is reached, every
// `operator new` call is fully pool-routed.  No `activateAllocator()`
// call from user code is necessary; `KamePooledAllocGuard` and the
// per-test `tests/allocator.cpp` activator shim are correspondingly
// elided in dylib builds (see `KAMEPOOLALLOC_DYLIB` branches in
// `allocator.h`, and the dropped `support_SRCS` entry in
// `tests/CMakeLists.txt`).
//
// `[[gnu::used]]` keeps the symbol against `-fdata-sections / -ffunction-
// sections` + GC, and also against lld's static-internal-with-no-explicit-
// reference pruning.  Reported (MinGW64 + lld): the DLL would build
// fine, but `g_sys_image_loaded` stayed `false` at runtime — pool fell
// through to libc malloc and no `Reserve swap space` ever printed.  The
// backup static-init activator below also covers the case where lld
// emits the constructor record but Windows CRT init doesn't pick it up.
[[gnu::used]] __attribute__((constructor(101)))
static void kamepoolalloc_auto_activate() noexcept {
#if defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
    // (§31) Hook the free-family across all modules BEFORE flipping the
    // flag, so the very first pool pointer the pool hands out is already
    // safe to free from any module (Qt / libc++ / kamestm).  Safe to call
    // from this constructor even when it runs in DllMain under the loader
    // lock: the module sweep walks the PEB list (no loader re-entry) — see
    // kame_patch_all_modules.  Idempotent + KAME_POOL_WIN_REDIRECT=0.
    kame_pool_win_install_redirect();
#endif
    kame_pool_read_env();
    g_sys_image_loaded = true;
}
// Backup: a file-scope global whose default constructor unconditionally
// flips the flag.  Static-init ordering is unspecified relative to other
// TUs, but `g_sys_image_loaded = true;` has no other-init dependency
// (just a plain bool store).  Static-init runs reliably on every linker
// we care about — including the Windows path where the priority-tagged
// `__attribute__((constructor))` record may be silently dropped.
namespace {
struct KamePoolAutoActivator {
    KamePoolAutoActivator() noexcept {
#if defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
        kame_pool_win_install_redirect();  // see kamepoolalloc_auto_activate
#endif
        kame_pool_read_env();
        g_sys_image_loaded = true;
    }
};
[[gnu::used]] static KamePoolAutoActivator s_kamepool_auto_activator;
} // namespace
#else
// Inline-compiled mode (qmake): the kame app and each standalone test
// binary contain `allocator.cpp` as a TU of its own, and the activation
// flag flip stays an explicit step — `kame/main.cpp` does it via
// `KamePooledAllocGuard`, the standalone tests via the static-init
// shim in `tests/allocator.cpp`.  Both are no-ops once the dylib build
// path is selected (which is the case for the cmake test build that
// chases LTO interpose semantics).
void activateAllocator() {
#if defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
    // (§31) Patch the free-family across all loaded modules BEFORE
    // flipping the flag, so by the time kame.exe's `operator new` hands
    // out its first pool pointer, every `free()` in the process already
    // routes through the pool dispatcher.  Idempotent + kill-switch
    // guarded (KAME_POOL_WIN_REDIRECT=0).  Later-loaded DLLs are caught
    // by the LdrRegisterDllNotification hook installed here.
    kame_pool_win_install_redirect();
#endif
    kame_pool_read_env();
    g_sys_image_loaded = true;
}
#endif

template <unsigned int ALIGN, bool FS, bool DUMMY>
inline PoolAllocator<ALIGN, FS, DUMMY>::PoolAllocator(int count, char *addr) :
	PoolAllocatorBase(),
	m_flags(reinterpret_cast<FUINT *>( &addr[((sizeof(PoolAllocator) + sizeof(FUINT) - 1) / sizeof(FUINT)) * sizeof(FUINT)])),
	m_idx(0),
	m_count(count),
	m_prefill_word(count) {
	// BIT_OWNED set at construction — the chunk has an
	// owner (the thread doing the chunk-claim and adding to its DLL).
	// MASK_CNT init depends on path:
	//   * FS=true real chunk (`FS && DUMMY`, watermark pre-fill below):
	//     words `[0, init_w)` (1 OS page of slots, or all `count` words
	//     inside `kame_pool_prewarm`) get all bits set to 1 and their slots
	//     linked into `m_freelist_head[0]`; words `[init_w, count)` stay 0
	//     with their slot pages unfaulted until `allocate_pooled` advances
	//     `m_prefill_word`.  `MASK_CNT = init_w`.
	//   * FS=false base ctor pass (`FS && !DUMMY`) or the GUARDIAN
	//     debug path: bits stay 0; MASK_CNT = 0; allocate_pooled bumps
	//     it on the first bitmap-CAS claim.
	// BIT_OWNED is cleared by release_dll_chunks_for_thread /
	// owner_release via atomicFetchAnd, which doubles as the release-
	// rights check (newv == 0 ⇒ I'm the unique releaser).
	m_flags_packed = BIT_OWNED;
	m_flags_filled_cnt = 0;
	// (§revive) m_anc / m_rv_* start empty; allocate_chunk_path makes the
	// chunk this thread's anchor or points it at the existing one.
	// Owner id + chunk-local freelists for the dealloc fast path.
	// `kame_owner_id()` is non-zero, so a foreign / never-allocated
	// thread's `KameTlsPage::owner_id == 0` never matches.  All heads start
	// empty (no slot handed out yet).
	atomicStoreRelaxed(&this->m_owner_id, kame_owner_id());
	// Cache-line-1 copies of the chunk_header fast-path discriminators
	// (follow-up "(1b)") so the dealloc owner-free path reads ONLY this
	// line, never chunk_header (cache line 0):
	//   m_fs_flag    = (FS && DUMMY): true ONLY for a real FS=true chunk
	//                  (`<ALIGN,true,true>`); the FS=false partial spec
	//                  constructs through the `<ALIGN,true,false>` base,
	//                  so DUMMY=false there yields m_fs_flag=false.
	//   m_base_bucket= the single bucket an FS=true chunk serves
	//                  (slot size == ALIGN); constexpr-folds.  Unused for
	//                  FS=false (its bucket comes from the slot prefix).
	this->m_fs_flag = (FS && DUMMY);
	this->m_base_bucket = (FS && DUMMY)
	    ? static_cast<uint16_t>(bucket_for_size(ALIGN)) : 0;
	// (§16) "full-usable" m_sizes mode: enabled for FS=false chunks with
	// ALIGN >= 1024.  The FS=false partial spec constructs through the
	// `<ALIGN,true,false>` base ctor, so `FS && !DUMMY` uniquely selects an
	// FS=false chunk here (real FS=true is `<ALIGN,true,true>` → DUMMY=true).
	// m_sizes points just past m_flags[count]; m_align_shift = log2(ALIGN).
	// Borrow-mode chunks (FS=true, or FS=false ALIGN<1024) leave m_sizes
	// null so the dealloc fast path keeps reading the p-8 prefix.
	// m_align_shift = log2(ALIGN) on every FS=false chunk: full-usable mode
	// indexes m_sizes with it.  m_sizes is read only when non-null.
	if constexpr (FS && !DUMMY && ALIGN >= 1024u)
		this->m_sizes = reinterpret_cast<uint16_t *>(
		    reinterpret_cast<char *>(m_flags)
		    + static_cast<size_t>(count) * sizeof(FUINT));
	else
		this->m_sizes = nullptr;
	if constexpr (FS && !DUMMY) {
		static_assert(ALIGN >= 32u && ALIGN <= 4096u, "kTierLocalBucket covers ALIGN 32..4096");
		this->m_align_shift = static_cast<uint8_t>(__builtin_ctz(ALIGN));
	}
	else
		this->m_align_shift = 0;
	// (§29) Pre-fill runtime opt-out — set `KAME_POOL_DISABLE_PREFILL=1` to
	// fall back to the pre-§29 zero-init code path without rebuilding.
	// Diagnostic switch only — if you're hitting a fresh-chunk corruption
	// only on the Windows MinGW path, toggle this to confirm whether the
	// pre-fill is involved.  Read at load (KamePoolEnv): a getenv here, on
	// a chunk claim, aborted a setenv that was mallocing on macOS.
	const bool s_prefill_enabled = !kame_pool_env().prefill_disabled;
	bool prefilled = false;
#ifndef GUARDIAN
	if constexpr (FS && DUMMY) if(s_prefill_enabled && count > 0) {
		prefilled = true;
		// (§29 watermark) FS=true lazy watermark freelist pre-fill.
		//
		// Instead of dirtying every page of the 256..512 KiB chunk up front
		// (up to 16,128 slots = 64 minor faults per chunk, 6 MiB/thread across
		// the 17 FS=true buckets even when a thread allocates 1 object per
		// bucket), pre-fill ONLY 1 OS page worth of bitmap words (`kInitWords`,
		// >= 1 word) at chunk claim, leaving words `[init_w, count)` virgin
		// (`m_flags == 0`, slot pages untouched).  Inside `kame_pool_prewarm`
		// (`s_tls_in_prewarm`), pre-fill all `count` words immediately so hard-RT
		// prewarm faults the entire chunk before entering the RT section.
		//
		// Effect on the alloc paths:
		//   * fresh-chunk first alloc (`allocate_chunk_path` → `allocate_pooled`):
		//     `freelist_pop(0)` pops slot 0 in O(1), and `tc_miss` splices the
		//     rest of the initial 1-page chain onto the thread's empty list in
		//     one store.
		//   * subsequent misses: while `m_prefill_word < m_count`,
		//     `expand_prefill_watermark()` advances `m_prefill_word` by a
		//     bounded ~16 KiB step (`kStepWords`), splicing that step onto the
		//     thread list via `tc_miss`.  Sparse / owner-local threads stay inside
		//     1 warm page; sustained cross-thread rings quickly reach `m_count`
		//     so producer and consumer spread across all `m_flags[]` cache lines
		//     without false sharing, then use the unchanged bitmap-CAS scan.
		//
		// Lifecycle invariants (INV-6, INV-7, INV-15..18) preserved:
		// every pre-filled slot in `[0, m_prefill_word)` has its `m_flags` bit
		// set, so "bit set ⇔ slot live in user OR in owner freelist" holds
		// identically; virgin words `[m_prefill_word, count)` have `m_flags == 0`
		// and zero handed-out slots.  Thread-exit / `kame_pool_trim` only drains
		// the `<= m_prefill_word` words actually materialised.
		constexpr unsigned FUINT_BITS_PF = sizeof(FUINT) * 8u;
		constexpr int kInitWords =
		    ((size_t)ALLOC_PAGE_SIZE / ((size_t)ALIGN * FUINT_BITS_PF) > 1u)
		        ? static_cast<int>((size_t)ALLOC_PAGE_SIZE / ((size_t)ALIGN * FUINT_BITS_PF))
		        : 1;
		const int init_w = __builtin_expect(s_tls_in_prewarm, 0)
		    ? count
		    : (kInitWords < count ? kInitWords : count);
		const size_t N_slots =
		    static_cast<size_t>(init_w) * FUINT_BITS_PF;
		char *base = this->mempool();
		char *prev = nullptr;
		for(size_t i = N_slots; i-- > 0; ) {
			char *slot = base + i * ALIGN;
			reinterpret_cast<char **>(slot)[0] = prev;
			reinterpret_cast<intptr_t *>(slot)[1] = 0;   // (§tl-cap) not counted
			prev = slot;
		}
		m_freelist_head[0] = base;
		for(int b = 1; b < KAME_LOCAL_BUCKETS; ++b)
			m_freelist_head[b] = nullptr;
		for(int i = 0; i < init_w; ++i)
			m_flags[i] = ~(FUINT)0u;
		for(int i = init_w; i < count; ++i)
			m_flags[i] = 0;
		m_flags_packed = BIT_OWNED | static_cast<std::uint32_t>(init_w);
		m_flags_filled_cnt = init_w;
		m_prefill_word = init_w;
	}
#endif
	if( !prefilled) {
		// FS=false base ctor pass (DUMMY=false), GUARDIAN debug path,
		// or §29 pre-fill disabled via KAME_POOL_DISABLE_PREFILL: keep
		// zero-init.  FS=false slots are variable-size (N bits per slot),
		// so a uniform "one slot per bit" freelist pre-fill doesn't apply.
		for(int b = 0; b < KAME_LOCAL_BUCKETS; ++b)
			m_freelist_head[b] = nullptr;
		for(int i = count - 1; i >= 0; --i)
			m_flags[i] = 0;
	}
	// Initial coalesce hint by (FS, real-instance):
	//   FS=true real chunk (FS && DUMMY): start ABOVE all FS=true
	//     thresholds (max 35) → push_direct optimistically routes
	//     to hold on the first encounter, letting `batch_clear_impl`
	//     measure the actual coalescing factor and refine the hint.
	//   FS=false real chunk: leave default (16) — below all FS=false
	//     thresholds (≥ 36), so first encounter direct-dispatches.
	//     Adaptive ramps up only if the explore-period override
	//     catches a strong coalescing factor on this chunk.
	// `FS && DUMMY` distinguishes a real FS=true chunk (`<ALIGN,
	// true, true>`) from the `<ALIGN, true, false>` base used by
	// FS=false's partial spec.
	if constexpr (FS && DUMMY) {
		this->m_last_coalesce_x16.store(40, std::memory_order_relaxed);
	}
#ifdef GUARDIAN
	for(unsigned int i = 0; i < count * sizeof(FUINT) * 8 * ALIGN / sizeof(uint64_t); ++i)
		reinterpret_cast<uint64_t *>(this->mempool())[i] = GUARDIAN; //filling
#endif
}
template <unsigned int ALIGN, bool FS, bool DUMMY>
inline PoolAllocator<ALIGN, FS, DUMMY> *PoolAllocator<ALIGN, FS, DUMMY>::create(size_t size, char *ppool) {
	// (§15) Forward-shift embed layout:
	//
	//   [chunk_base + 0..63]            chunk_header (caller-written)
	//   [chunk_base + 64 = ppool]       PoolAllocator object (placement new)
	//   [ppool + size_alloc]            m_flags[count]
	//   [padding]                        unused bytes up to `chunk_base + K_MAX`
	//   [chunk_base + K_MAX]            slot region (m_mempool) — UNIT-ALIGNED
	//   [...]                            slots × ALIGN bytes each
	//   [chunk_base + chunk_size - K_MAX] last K_MAX bytes reserved for the
	//                                     NEXT chunk's metadata (if any).
	//
	// The fixed-position slot region (`ppool + K_MAX - 64`) makes the slot
	// region start at chunk_base + K_MAX = unit_boundary — every chunk's
	// slot 0 is 256 KiB-aligned regardless of template.  Trade-off: K_MAX
	// bytes per chunk are reserved for metadata even if the actual
	// metadata is smaller (FS=false / dedicated paths use far less).
	//
	// `size` from the caller is `chunk_size - ALLOC_CHUNK_HEADER`.  The
	// usable slot region is `chunk_size - K_MAX` bytes.
	constexpr size_t size_alloc =
	    ((sizeof(PoolAllocator) + sizeof(FUINT) - 1) / sizeof(FUINT))
	    * sizeof(FUINT);
	constexpr unsigned FUINT_BITS = sizeof(FUINT) * 8;
	// Metadata budget within the K_MAX reservation (chunk_header occupies
	// the first ALLOC_CHUNK_HEADER bytes; PoolAllocator + m_flags + pad
	// must fit in the remainder).
	constexpr size_t kMetaBudget = ALLOC_CHUNK_K_MAX - ALLOC_CHUNK_HEADER;
	static_assert(size_alloc <= kMetaBudget,
	    "PoolAllocator + alignment must fit in ALLOC_CHUNK_K_MAX - 64.  "
	    "Increase K_MAX or shrink the struct.");
	// Slot region size = chunk_size - K_MAX = (size + ALLOC_CHUNK_HEADER)
	// - K_MAX = size - (K_MAX - ALLOC_CHUNK_HEADER).  The slot region
	// POINTER (`ppool + (K_MAX - HEADER)`) is no longer materialised here
	// — `PoolAllocatorBase::mempool()` derives it from `this` at the use
	// sites instead.
	size_t slot_region_size = size - kMetaBudget;
	// Page-bound the slot region: the slot region starts at the 256 KiB unit
	// boundary (mempool() = chunk_base + K_MAX), which is OS-page-aligned, so
	// rounding its SIZE down to a whole number of pages makes it END on a page
	// boundary too.  This keeps every handed-out slot inside a page this chunk
	// can fully reclaim on release.  Targets whose page size exceeds K_MAX
	// (macOS arm64: 16 KiB) otherwise leave a partial final page that §15
	// SHARES with the NEXT chunk's header (each header is the 4 KiB below its
	// unit boundary); a slot there could not be MADV_FREE'd without zeroing
	// the neighbour's live header (the straddle crash fixed in deallocate_chunk).
	// No-op on Linux (PAGE == K_MAX == 4 KiB, and chunk_size − K_MAX is already
	// page-aligned); costs PAGE − K_MAX (= 12 KiB) of slots per chunk on macOS.
	slot_region_size &= ~((size_t)ALLOC_PAGE_SIZE - 1u);
	// count must satisfy:
	//   (i)  size_alloc + count*sizeof(FUINT) <= kMetaBudget
	//          (m_flags fits between PoolAllocator and slot_region)
	//   (ii) count * ALIGN * FUINT_BITS <= slot_region_size
	//          (slots fit in the slot region)
	int count_meta = static_cast<int>(
	    (kMetaBudget - size_alloc) / sizeof(FUINT));
	int count_slots = static_cast<int>(
	    slot_region_size / ((size_t)ALIGN * FUINT_BITS));
	int count = count_meta < count_slots ? count_meta : count_slots;
	return new(ppool) PoolAllocator(count, ppool);
}
template <unsigned int ALIGN, bool DUMMY>
inline PoolAllocator<ALIGN, false, DUMMY>::PoolAllocator(int count, char *addr) :
	PoolAllocator<ALIGN, true, false>(count, addr) {
	// m_sizes and m_available_bits are gone.  Per-slot SIZE
	// is stored in the slot's own first ALIGN bytes (the "+1 prefix"
	// — see allocate_pooled below).  Nothing further to initialise
	// here: the base ctor zero-clears m_flags, and the prefix bytes
	// for each slot are written at allocate-time before the bitmap CAS
	// publishes the slot's ownership to other threads.
}
template <unsigned int ALIGN, bool DUMMY>
inline PoolAllocator<ALIGN, false, DUMMY> *PoolAllocator<ALIGN, false, DUMMY>::create(size_t size, char *ppool) {
	// (§15) Forward-shift embed layout — see the FS=true `create` above
	// for the full layout doc.  FS=false has a slightly different
	// PoolAllocator size; otherwise the same kMetaBudget / dual-count
	// constraint applies.
	constexpr size_t size_alloc =
	    ((sizeof(PoolAllocator) + sizeof(FUINT) - 1) / sizeof(FUINT))
	    * sizeof(FUINT);
	constexpr unsigned FUINT_BITS = sizeof(FUINT) * 8;
	constexpr size_t kMetaBudget = ALLOC_CHUNK_K_MAX - ALLOC_CHUNK_HEADER;
	static_assert(size_alloc <= kMetaBudget,
	    "PoolAllocator (FS=false) + alignment must fit in "
	    "ALLOC_CHUNK_K_MAX - 64");
	// Slot region size = size - (K_MAX - HEADER); pointer is derived from
	// `this` via `PoolAllocatorBase::mempool()` at use sites.
	size_t slot_region_size = size - kMetaBudget;
	// Page-bound the slot region — see the FS=true create() above for the
	// rationale (slots must never land in the chunk's final page, which on
	// PAGE > K_MAX targets is shared with the next chunk's header).  No-op on
	// Linux; −12 KiB of slots/chunk on macOS arm64.
	slot_region_size &= ~((size_t)ALLOC_PAGE_SIZE - 1u);
	// (§16) Per-word metadata cost.  Borrow mode: just the FUINT bitmap
	// word (8 B / 64 slots).  Full-usable mode (ALIGN>=1024): additionally
	// `m_sizes[64]` = 64 × uint16 = 128 B per bitmap word, packed right
	// after m_flags.  The count must satisfy both the metadata-fit and the
	// slot-region-fit; for the ALIGN>=1024 tiers count is slot-limited (the
	// 256 KiB / 1 MiB chunk holds few large slots), so the extra m_sizes
	// term never actually reduces count — but the budget math stays honest.
	constexpr size_t per_word_meta =
	    (ALIGN >= 1024u)
	        ? (sizeof(FUINT) + (size_t)FUINT_BITS * sizeof(uint16_t))
	        : sizeof(FUINT);
	int count_meta = static_cast<int>(
	    (kMetaBudget - size_alloc) / per_word_meta);
	int count_slots = static_cast<int>(
	    slot_region_size / ((size_t)ALIGN * FUINT_BITS));
	int count = count_meta < count_slots ? count_meta : count_slots;
	return new(ppool) PoolAllocator(count, ppool);
}
template <unsigned int ALIGN, bool FS, bool DUMMY>
inline void PoolAllocator<ALIGN, FS, DUMMY>::operator delete(void *p) throw() {
	free(p);
}

template <unsigned int ALIGN, bool FS, bool DUMMY>
KAME_NOINLINE void *
PoolAllocator<ALIGN, FS, DUMMY>::expand_prefill_watermark() noexcept {
#ifndef GUARDIAN
	if constexpr (FS && DUMMY) {
		assert(this->m_prefill_word < this->m_count);
		assert(this->m_freelist_head[0] == nullptr);
		// (§29 watermark) Advance `m_prefill_word` by a bounded ~16 KiB step
		// (`>= ALLOC_PAGE_SIZE`, `>= 1` word; or to `m_count` inside
		// `kame_pool_prewarm`).  Words `[w, nw)` have never had any slot
		// handed out, so zero cross-thread freers can touch `m_flags[w..nw)`;
		// `m_flags_packed` and `m_flags_filled_cnt` use `atomicAdd` because
		// freers may concurrently decrement words `< w`.
		constexpr unsigned FUINT_BITS_PF = sizeof(FUINT) * 8u;
		constexpr size_t kStepBytes =
		    ((size_t)ALLOC_PAGE_SIZE > 16384u) ? (size_t)ALLOC_PAGE_SIZE : 16384u;
		constexpr int kStepWords =
		    (kStepBytes / ((size_t)ALIGN * FUINT_BITS_PF) > 1u)
		        ? static_cast<int>(kStepBytes / ((size_t)ALIGN * FUINT_BITS_PF))
		        : 1;
		const int w = this->m_prefill_word;
		const int step = __builtin_expect(s_tls_in_prewarm, 0)
		    ? (this->m_count - w) : kStepWords;
		const int nw = (w + step < this->m_count) ? (w + step) : this->m_count;
		const int delta_w = nw - w;
		const size_t first_slot = static_cast<size_t>(w) * FUINT_BITS_PF;
		const size_t end_slot   = static_cast<size_t>(nw) * FUINT_BITS_PF;
		char *base = this->mempool();
		char *prev = nullptr;
		for(size_t i = end_slot; --i > first_slot; ) {
			char *slot = base + i * ALIGN;
			reinterpret_cast<char **>(slot)[0] = prev;
			reinterpret_cast<intptr_t *>(slot)[1] = 0;   // (§tl-cap) not counted
			prev = slot;
		}
		this->m_freelist_head[0] = prev;
		for(int i = w; i < nw; ++i)
			atomicStoreRelaxed(&this->m_flags[i], ~(FUINT)0u);
		atomicAdd(&this->m_flags_packed, static_cast<std::uint32_t>(delta_w));
		atomicAdd(&this->m_flags_filled_cnt, delta_w);
		if(atomicLoadRelaxed(&this->m_flags_filled_cnt) * 5 >= this->m_count * 4)
			tls_cross_dealloc_batch.flush();
		this->m_prefill_word = nw;
		writeBarrier();
		return base + first_slot * ALIGN;
	}
#endif
	return nullptr;
}

template <unsigned int ALIGN, bool FS, bool DUMMY>
inline void *
PoolAllocator<ALIGN, FS, DUMMY>::allocate_pooled(unsigned int /*SIZE*/) {
#ifndef GUARDIAN
	if constexpr (FS && DUMMY) {
		// (§29) Freelist hit: slots chained by the whole-word claim or
		// watermark step, or pre-filled at chunk claim, that tc_miss could
		// not hand to the thread's list (it was not empty) -- usually none,
		// as a miss moves the chain onto the list whole (§thread-list).
		//
		// `freelist_pop` is non-atomic — only the owner thread touches
		// `m_freelist_head[0]`, and the cold path is itself owner-only
		// (allocate_pooled is reached via allocate_chunk_path /
		// slow_allocate, both single-threaded for this chunk).
		if(void *p = this->freelist_pop(0))
			return p;
		// (§29 watermark) While virgin words remain in `[m_prefill_word,
		// m_count)`, materialize the next ~16 KiB step before falling back to
		// the bitmap scan.  Sparse / owner-local threads never miss past page
		// 0; sustained cross-thread rings quickly reach `m_count` so producer
		// and consumer spread across all `m_flags[]` cache lines without false
		// sharing, after which this single cold branch is never taken again.
		if(__builtin_expect(this->m_prefill_word < this->m_count, 0))
			return this->expand_prefill_watermark();
	}
#endif
	FUINT one;
	int idx = this->m_idx;
	for(;;) {
		FUINT *pflag = &this->m_flags[idx];
		FUINT oldv = atomicLoadRelaxed(pflag);
		if(oldv != ~(FUINT)0u) {
			one = find_zero_forward(oldv);
			// Always-CAS path: keeps the word race-safe against concurrent
			// cross-thread `batch_clear_impl` clears on the same flag word.
			FUINT newv = oldv | one;
#ifndef GUARDIAN
			// (§thread-list) FS=true takes the whole word: every zero bit
			// in this one CAS, the ones besides `one` chained below.
			if constexpr (FS && DUMMY)
				newv = ~(FUINT)0u;
#endif
			if(atomicCompareAndSet(oldv, newv, pflag)) {
				if(oldv == 0)
					atomicInc( &this->m_flags_packed);
				if(newv == ~(FUINT)0u) {
					atomicInc( &this->m_flags_filled_cnt);
					if(atomicLoadRelaxed(&this->m_flags_filled_cnt) * 5
					        >= this->m_count * 4)
						tls_cross_dealloc_batch.flush();
				}
				writeBarrier(); //for the counters.
#ifndef GUARDIAN
				if constexpr (FS && DUMMY) {
					// (§thread-list) Chain the other slots the CAS claimed, in
					// address order, onto `m_freelist_head[0]`, which `tc_miss`
					// splices onto the thread's list in one store.
					FUINT rest = newv & ~oldv & ~one;
					if(rest) {
						char *wbase = this->mempool()
						    + (size_t)idx * sizeof(FUINT) * 8 * ALIGN;
						char *chain = nullptr;
						char **tail = &chain;
						do {
							char *s = wbase + (size_t)__builtin_ctzll(
							    (unsigned long long)rest) * ALIGN;
							*tail = s;
							tail = reinterpret_cast<char **>(s);
							reinterpret_cast<intptr_t *>(s)[1] = 0;   // (§tl-cap) not counted
							rest &= rest - 1u;
						} while(rest);
						*tail = this->m_freelist_head[0];
						this->m_freelist_head[0] = chain;
					}
				}
#endif
				break;
			}
			continue;
		}
		// (§94pct-gate) FS=true: bail when >= 93.75 % (= 1 - 1/16) of
		// words are already 100 % filled.  Reached only after the walk
		// hit a fully-filled word — at that point we already KNOW the
		// chunk is saturated enough that adjacent words are likely also
		// full.  Bailing here hands the alloc off to a less-saturated
		// chunk in the DLL (or a fresh mmap) instead of walking the
		// remaining 6 % of sparse-free-bit words.
		if(atomicLoadRelaxed(&this->m_flags_filled_cnt) >=
		   this->m_count - this->m_count / 16)
			return 0;
		idx++;
		if(idx == this->m_count) {
			idx = 0;
		}
	}

	int sidx = count_zeros_forward(one);
	this->m_idx = idx;
	return &this->mempool()[(idx * sizeof(FUINT) * 8 + sidx) * ALIGN];
}

template <unsigned int ALIGN, bool DUMMY>
inline void *
PoolAllocator<ALIGN, false, DUMMY>::allocate_pooled(unsigned int SIZE) {
	// Owner-side freelist hit is handled in `new_redirected` via the
	// per-thread per-bucket freelist — by the time we reach
	// `allocate_pooled` the freelist has missed.  This path
	// runs the bitmap CAS to claim N contiguous free bits (	// "borrow scheme" — the per-slot `{uint32_t bucket, uint32_t SIZE}`
	// header lives in the LAST 8 bytes of the PREVIOUS slot's ALIGN
	// area, or in `chunk_header[56..63]` for slot 0 at bit 0/word 0.
	// No separate "prefix bit" is claimed.  See allocator_prv.h's
	// chunk-header layout doc for the formal reservation.
	//
	// User pointer p = slot_start (ALIGN-aligned ✓).
	// Header at `p - 8`:
	//   * For slot at bit 0 of word 0: `mempool - 8` = `chunk_base +
	//     ALLOC_CHUNK_HEADER - 8` = `chunk_header[56..63]` —
	//     formally reserved by an earlier change (static_assert in
	//     allocator_prv.h confirms ≥ 8 B of pad before this region).
	//   * For slot at bit B > 0: byte position `B*ALIGN - 8` = LAST
	//     8 bytes of bit (B-1)'s ALIGN area.  Universal invariant:
	//     every allocated slot reserves its OWN last 8 bytes as
	//     storage for the next slot's header, so `user_area =
	//     N*ALIGN - 8 bytes` and the reservation is never trampled
	//     by user writes.
	//
	// (§16) Bit count N per slot.
	//   * Borrow mode (ALIGN<1024): N = ceil((SIZE+8)/ALIGN) — the slot's
	//     last 8 B are borrowed for the next slot's {local_id,SIZE} prefix,
	//     so the usable area is N*ALIGN-8.
	//   * Full-usable mode (ALIGN>=1024): N = ceil(SIZE/ALIGN) — no borrow,
	//     usable = N*ALIGN.  For the page-aligned bucket schedule
	//     (SIZE = N*ALIGN exactly) this is N, one fewer unit than borrow,
	//     eliminating the 50 % round-up at power-of-2 page sizes.
	const unsigned int N = (ALIGN >= 1024u)
	    ? ((SIZE + ALIGN - 1u) / ALIGN)
	    : ((SIZE + 8u + ALIGN - 1u) / ALIGN);
	// (§12.3) Per-chunk COMPACT local-id (kBucketLocalId resolved here on
	// the cold alloc path, so the dealloc fast path needs no bucket_for_size
	// / remap).  Borrow mode stores { uint32 local_id, uint32 SIZE } at
	// slot_start-8; full-usable mode stores (N<<8)|bucket in m_sizes[bit] (§thread-list).
	//
	// (§17) For the FULL tier (ALIGN>=1024) we derive local_id directly
	// from N, not via `kBucketLocalId[bucket_for_size(SIZE)]`.  Reason:
	// bucket 49 (ALIGN=4096 N=2) and bucket 42 (ALIGN=1024 N=8) share the
	// same slot size (8192), so `bucket_for_size(8192)` is ambiguous — it
	// resolves to 42 (the denser plain-malloc route).  An ALIGN=4096 chunk
	// allocating a bucket-49 slot under that lookup would tag the slot
	// with bucket-42's local_id (2 instead of 1), routing its free to the
	// wrong chunk-local freelist.  Direct (ALIGN,N)→local_id avoids the
	// ambiguity and stays robust if more bucket entries land on the same
	// slot size in future.  Borrow tier's SIZE-to-bucket lookup is
	// bijective (user_max = N*ALIGN-8 is unique per (ALIGN,N)), so it
	// still uses the table.
	std::uint32_t local_id;
	std::uint32_t bucket_for_prefix = 0;
	if constexpr (ALIGN >= 1024u) {
		if constexpr (ALIGN == 1024u) {
			// N ∈ {6,7,8,9,11,13,15,17} → 0..7 (buckets 40..47).
			local_id = (N <= 9u) ? (N - 6u) : (4u + (N - 11u) / 2u);
		}
		else /* ALIGN == 4096 */ {
			// N ∈ {1,2,4,8} (power-of-2 page tier) → ctz(N) (buckets 48..51).
			local_id = static_cast<std::uint32_t>(__builtin_ctz(N));
		}
	}
	else {
		// (FS=false borrow) Also stash the bucket index in the slot prefix's
		// upper-low-32 bits so the owner free can push onto the thread's
		// list for it (`m_slots[bucket]`, §thread-list) without a
		// `bucket_for_size` lookup.  One `bucket_for_size` call here, on
		// the cold alloc path.
		bucket_for_prefix = bucket_for_size(SIZE);
		local_id = kBucketLocalId[bucket_for_prefix];
	}
#ifndef GUARDIAN
	if constexpr (ALIGN <= 64u) {
		// Slots claimed by a previous whole-word CAS below that tc_miss
		// could not splice onto the thread's list (non-empty at the time).
		if(void *p = this->freelist_pop(local_id))
			return p;
	}
#endif
	// Slot prefix layout (FS=false borrow): bits 0..7 = local_id (max 8),
	// bits 16..23 = bucket (max 51), bits 32..63 = SIZE.  Bucket lives in
	// the upper byte of the low-32 half so the dealloc fast path can
	// extract it from the same `hdr` load already done for local_id, the
	// list's index (§thread-list).  For full-usable mode (ALIGN>=1024)
	// `bucket_for_prefix` stays 0: that tier has no prefix.
	const std::uint64_t hdr_word =
	    static_cast<std::uint64_t>(local_id)
	  | (static_cast<std::uint64_t>(bucket_for_prefix) << 16)
	  | (static_cast<std::uint64_t>(SIZE) << 32);
	// (§thread-list) The full tier records (N << 8) | bucket: its free pushes
	// onto the thread's list for the bucket, with no local-id -> bucket table.
	std::uint32_t msize_bucket = 0;
	if constexpr (ALIGN >= 1024u)
		msize_bucket = kTierLocalBucket.v[__builtin_ctz(ALIGN) - 5][local_id & 0xFFu];
	const std::uint16_t msize_word = static_cast<std::uint16_t>(
	    (N << 8) | (msize_bucket & 0xFFu));
	// dropped the an earlier change 80% fragmentation cutoff — it
	// walked all m_count FUINT words via count_bits on every
	// allocate_pooled call (catastrophic on high-level chunks where
	// m_count ≈ 4096 → ~4 µs/alloc).  The walk-once-and-bail logic
	// below is also bounded by m_count and only pays that cost when
	// the chunk is truly out of N-contiguous-zero runs (rare; only
	// at chunk-fill boundary).
	//
	// (§max-n-gate) m_flags_filled_cnt for FS=false counts words that
	// can no longer host a MAX_N-contiguous-zero run (see the CAS
	// success block below).  Only safe to bail here for max-N requests
	// — a smaller-N request may still find room in those words and
	// must walk normally.
	constexpr unsigned int MAX_N_HERE =
	    PoolAllocator<ALIGN, false, DUMMY>::MAX_N;
	if(atomicLoadRelaxed(&this->m_flags_filled_cnt) == this->m_count
	   && N >= MAX_N_HERE)
		return 0;

	FUINT oldv, ones, cand;
	int idx = this->m_idx;
	FUINT *pflag = &this->m_flags[idx];
	int sidx = 0;
	char *slot_start = nullptr;
	int walked = 0;  // count of distinct m_flags words visited (max = m_count)
	for(;;) {
		oldv = atomicLoadRelaxed(pflag);
		cand = find_training_zeros(N, oldv);
		if(cand) {
			const FUINT one_run =
				2u * (((FUINT)1u << (N - 1u)) - 1u) + 1u; //N ones, not to overflow.
			ones = cand * one_run;
//			assert(count_bits(ones) == N);
//			assert( !(ones & oldv));
			sidx = count_zeros_forward(cand);
			int idx_cand = pflag - this->m_flags;
			size_t bit_index = size_t(idx_cand) * sizeof(FUINT) * 8 + sidx;
			char *wbase = &this->mempool()[size_t(idx_cand) * sizeof(FUINT) * 8 * ALIGN];
			slot_start = wbase + (size_t)sidx * ALIGN;
			// Write the per-slot metadata BEFORE the CAS publishes the bit
			// (the CAS is the release that publishes it to a freeing
			// thread; the freer's acquire on the bitmap word synchronises
			// with it).
			if constexpr (ALIGN >= 1024u) {
				// (§16) Full-usable mode: store (N<<8)|bucket (§thread-list)
				// in the chunk-header m_sizes[] array indexed by slot start bit.
				// The slot's own bytes are 100 % user-usable — no borrow.
				atomicStoreRelaxed(&this->m_sizes[bit_index], msize_word);
				// (§page-bucket) and the bucket under the slot's page.
				char *mp = reinterpret_cast<char *>(
				    (uintptr_t)slot_start & ~((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u));
				PoolAllocatorBase::region_page_bucket(mp)[
				    (size_t)(slot_start - mp) >> PoolAllocatorBase::REGION_PAGE_BUCKET_SHIFT] =
				    static_cast<std::uint8_t>(msize_word & 0xFFu);
				(void)hdr_word;
			}
			else {
				// Borrow scheme — header at `slot_start - 8`:
				//   * Bit 0 of word 0 (slot_start == mempool()):
				//       slot_start - 8 = chunk_base + K_MAX - 8, the last
				//       8 B of the metadata region (reserved tail after
				//       m_flags[]; §15-shifted home — was chunk_base + 56
				//       pre-shift, when mempool sat at +ALLOC_CHUNK_HEADER).
				//   * Bit B > 0: slot_start - 8 lands in bit (B-1)'s last 8
				//       bytes (universal reservation invariant — the prior
				//       slot's user_area excludes its own last 8 B).
				//
				// Relaxed atomic stores, like the m_sizes[] one above: the
				// freer of the slot's previous occupant may still be reading
				// this header in its MaskFn (return_slots) when we re-claim the
				// slot.  Hardware orders its read first, since our address
				// depends on the bitmap word its clearing CAS wrote; atomics
				// make the overlap well-defined C++.  Two 32-bit halves on
				// 32-bit hosts, where a 64-bit atomic may not be lock-free.
				if constexpr (sizeof(void *) >= 8) {
					atomicStoreRelaxed(
					    reinterpret_cast<std::uint64_t *>(slot_start - 8), hdr_word);
				}
				else {
					atomicStoreRelaxed(
					    reinterpret_cast<std::uint32_t *>(slot_start - 8),
					    static_cast<std::uint32_t>(hdr_word));
					atomicStoreRelaxed(
					    reinterpret_cast<std::uint32_t *>(slot_start - 4),
					    static_cast<std::uint32_t>(hdr_word >> 32));
				}
				(void)msize_word;
			}
			// Always-CAS path (cf. FS=true sibling): TLS s_tls.my_chunk
			// fast path removes the bit0-lock around chunk access, so
			// a non-atomic store would torn-write under contention.
			FUINT newv = oldv | ones; //filling with N ones (all user bits).
#ifndef GUARDIAN
			// For the small-unit FS=false borrow tiers (ALIGN <= 64, one
			// bitmap word <= 4 KiB; e.g. 1 KiB at ALIGN=64, N=17 fits 3 slots
			// per 64-bit word), claim all non-overlapping N-bit zero runs in
			// this word in a single CAS and chain the extra slots onto
			// m_freelist_head[local_id] for tc_miss to splice onto the
			// thread's per-bucket list.  Prefix headers for all claimed runs
			// are written before the CAS so the CAS release barrier publishes
			// them together.
			unsigned extra_n = 0;
			std::uint8_t extra_sidx[sizeof(FUINT) * 8 / 2];
			if constexpr (ALIGN <= 64u) {
				for(FUINT c2; (c2 = find_training_zeros(N, newv)) != 0; ) {
					unsigned s2 = static_cast<unsigned>(count_zeros_forward(c2));
					extra_sidx[extra_n++] = static_cast<std::uint8_t>(s2);
					char *s2_start = wbase + (size_t)s2 * ALIGN;
					if constexpr (sizeof(void *) >= 8) {
						atomicStoreRelaxed(
						    reinterpret_cast<std::uint64_t *>(s2_start - 8), hdr_word);
					}
					else {
						atomicStoreRelaxed(
						    reinterpret_cast<std::uint32_t *>(s2_start - 8),
						    static_cast<std::uint32_t>(hdr_word));
						atomicStoreRelaxed(
						    reinterpret_cast<std::uint32_t *>(s2_start - 4),
						    static_cast<std::uint32_t>(hdr_word >> 32));
					}
					newv |= c2 * one_run;
				}
			}
#endif
			if(atomicCompareAndSet(oldv, newv, pflag)) {
				if(oldv == 0)
					atomicInc( &this->m_flags_packed);
				// (§max-n-gate) Widened m_flags_filled_cnt for FS=false:
				// count words that can no longer host a MAX_N-contiguous-
				// zero run (not just words at 0xFF...F).  Smaller-N
				// requests still walk fine; max-N requests get an O(1)
				// bail at the early-exit above when every word is in this
				// state.  Test the transition oldv-had-room → newv-no-room
				// so a CAS landing inside an already-saturated word
				// doesn't double-count.
				constexpr unsigned int MAX_N_HERE =
				    PoolAllocator<ALIGN, false, DUMMY>::MAX_N;
				if(find_training_zeros(MAX_N_HERE, newv) == 0 &&
				   find_training_zeros(MAX_N_HERE, oldv) != 0) {
					atomicInc( &this->m_flags_filled_cnt);
					if(atomicLoadRelaxed(&this->m_flags_filled_cnt) * 5
					        >= this->m_count * 4)
						tls_cross_dealloc_batch.flush();
				}
#ifndef GUARDIAN
				if constexpr (ALIGN <= 64u) {
					if(extra_n != 0) {
						char *chain = nullptr;
						char **tail = &chain;
						for(unsigned i = 0; i < extra_n; ++i) {
							char *s = wbase + (size_t)extra_sidx[i] * ALIGN;
							*tail = s;
							tail = reinterpret_cast<char **>(s);
							reinterpret_cast<intptr_t *>(s)[1] = 0;   // (§tl-cap) not counted
						}
						*tail = this->m_freelist_head[local_id];
						this->m_freelist_head[local_id] = chain;
					}
				}
#endif
				break;
			}
			continue;  // CAS race, retry same word
		}
		// No N-contiguous zeros in this word — advance to next.
		++pflag;
		++walked;
		if(walked >= this->m_count) {
			// Full sweep without finding a slot.  Chunk is too
			// fragmented for N consecutive zeros even though some
			// words have free bits.  Bail; caller picks another chunk.
			return 0;
		}
		if(pflag == &this->m_flags[this->m_count])
			pflag = this->m_flags;  // wrap to start
	}

	idx = pflag - this->m_flags;
	this->m_idx = idx;

	// Return the USER pointer: slot_start is the first claimed bit's
	// byte position, which IS the user data start (header is at
	// slot_start - 8 in the borrow scheme).
	return slot_start;
}
// (§fit) The slot sizes of variable-size template ALIGN in units, distinct
// and largest first: the N allocate_pooled computes from the SIZE
// slow_allocate passes for each of the tier's buckets (bucket * 16 for the
// mixed buckets <= 23, else the slot less the borrow prefix, or the slot in
// the full tier) -- so a class promises the run a miss would claim.  (The
// table's slot is not that SIZE for buckets 6..16: bucket 16 serves up to
// 256 B, which takes 9 units of 32 with its prefix, not 8.)
template <unsigned int ALIGN>
struct FitSizes {
	static constexpr unsigned size_of(unsigned b) {
		return (b <= 23u) ? b * 16u
		     : (ALIGN >= 1024u) ? kBucketNewSlot[b] : kBucketNewSlot[b] - 8u;
	}
	static constexpr unsigned units_of(unsigned SIZE) {
		return (ALIGN >= 1024u) ? (SIZE + ALIGN - 1u) / ALIGN
		                        : (SIZE + 8u + ALIGN - 1u) / ALIGN;
	}
	std::uint8_t N[KAME_LOCAL_BUCKETS];
	unsigned n;
	constexpr FitSizes() : N{}, n(0) {
		for(unsigned b = 0; b < (unsigned)ALLOC_NUM_BUCKETS; ++b)
			if(bucket_is_var(b) && kBucketAlign[b] == ALIGN) {
				const unsigned u = units_of(size_of(b));
				bool dup = false;
				for(unsigned i = 0; i < n; ++i) dup = dup || (N[i] == u);
				if( !dup) N[n++] = static_cast<std::uint8_t>(u);
			}
		for(unsigned i = 1; i < n; ++i)
			for(unsigned j = i; j > 0 && N[j - 1] < N[j]; --j) {
				const std::uint8_t t = N[j]; N[j] = N[j - 1]; N[j - 1] = t;
			}
	}
	//! Each bucket's SIZE maps back to it, its slot holds that SIZE within
	//! one bitmap word, and its N has a class.
	constexpr bool consistent() const {
		for(unsigned b = 0; b < (unsigned)ALLOC_NUM_BUCKETS; ++b)
			if(bucket_is_var(b) && kBucketAlign[b] == ALIGN) {
				const unsigned S = size_of(b), u = units_of(S);
				if(u == 0 || u > 64u || u * ALIGN < S + ((ALIGN >= 1024u) ? 0u : 8u))
					return false;
				if(ALIGN < 1024u && bucket_for_size(S) != b) return false;
				bool found = false;
				for(unsigned i = 0; i < n; ++i) found = found || (N[i] == u);
				if( !found) return false;
			}
		return n > 0;
	}
};
// consistent() is asserted for every variable-size template, from the
// buckets' own declarations, after BucketTraits below.

// (§fit) The class of the room in this chunk's bitmap: the index of the
// largest of the tier's sizes some word still has a run for (runs never
// cross a word), or 0xFF.  One pass over the words with one test per word
// that is not full -- for the next larger class -- about what a failing
// allocate_pooled costs, and on the same cold path (a pin that failed a
// request, a revived chunk that could not serve one, a stale class).
template <unsigned int ALIGN, bool DUMMY>
unsigned
PoolAllocator<ALIGN, false, DUMMY>::fit_class() noexcept {
	static constexpr FitSizes<ALIGN> fs{};
	unsigned k = fs.n;
	for(int idx = 0; idx < this->m_count && k > 0; ++idx) {
		const FUINT w = atomicLoadRelaxed(&this->m_flags[idx]);
		if(w == ~(FUINT)0u) continue;
		while(k > 0 && find_training_zeros(static_cast<int>(fs.N[k - 1]), w)) --k;
	}
	return (k < fs.n) ? k : 0xFFu;
}
template <unsigned int ALIGN, bool DUMMY>
unsigned
PoolAllocator<ALIGN, false, DUMMY>::fit_class_of(unsigned int SIZE) noexcept {
	static constexpr FitSizes<ALIGN> fs{};
	const unsigned u = FitSizes<ALIGN>::units_of(SIZE);
	unsigned k = 0xFFu;
	for(unsigned i = 0; i < fs.n; ++i)
		if(fs.N[i] >= u) k = i;   // the smallest size that holds it
	return k;
}

template <unsigned int ALIGN, bool DUMMY>
bool
PoolAllocator<ALIGN, false, DUMMY>::deallocate_pooled(char *p) {
	// (§hot-tls teardown) COLD path only.  If THIS thread has run its
	// allocator cleanup, `s_tls` may be torn down, and so may the cross-dealloc batch
	// this would otherwise push into; route the slot straight to the bitmap and
	// return, touching no thread-local.
	//
	// The predicate MUST be `kame_thread_torn_down()`, not a compare against
	// `&g_teardown_page`: only macOS repoints `kame_page()`, so the compare is
	// tautologically false elsewhere and this bypass was dead on Linux/Windows.
	if(__builtin_expect(kame_thread_torn_down(), 0)) {
		CrossDeallocEntry tmp[2] = {{this, p}, {nullptr, nullptr}};
		this->batch_return_to_bitmap(tmp);
		return false;
	}
	// (§12.3) Per-slot prefix { uint32_t local_id, uint32_t SIZE } at
	// `p - 8` (LAST 8 bytes of the prefix bit's ALIGN area), the bucket in
	// bits 16..23; the full tier keeps (N << 8) | bucket in m_sizes.
	//
	// Owner-side dealloc: push onto this thread's list for the slot's
	// bucket (`m_slots[bucket]`, §thread-list), which `new_redirected` pops
	// on the next allocation of that size; the local id only validates
	// the slot.  Non-owner routes to the cross-thread path which uses
	// slot_start for batch dispatch.
	//
	// `s_tls.my_chunk` has declared type `PoolAllocator<ALIGN, false, false>*`
	// (from the base's `PoolAllocator<ALIGN, DUMMY, DUMMY>*` with
	// DUMMY=false), while `this` has type `PoolAllocator<ALIGN, false,
	// DUMMY>*` — different template instantiations referring to the
	// same chunk object.  Compare as void* to bypass the type mismatch.
	if(static_cast<void *>(PoolAllocator<ALIGN, true, false>::s_tls.my_chunk)
	    == static_cast<void *>(this)) {
		// (§16) local-id source: full-usable mode reads m_sizes[bit],
		// borrow mode reads the p-8 prefix.
		unsigned local;
		if constexpr (ALIGN >= 1024u) {
			size_t bit_index = static_cast<size_t>(p - this->mempool()) >> this->m_align_shift;
			local = kBucketLocalId[(this->m_sizes[bit_index] & 0xFFu) % ALLOC_NUM_BUCKETS];   // m_sizes holds the bucket
		}
		else {
			std::uint64_t hdr = *reinterpret_cast<std::uint64_t *>(p - 8);
			// Mask: prefix's low byte holds local_id; bits 16..23 hold the
			// bucket.  Without the mask `local` would include the bucket
			// bits and fail the KAME_LOCAL_BUCKETS bound check.
			local = static_cast<unsigned>(hdr) & 0xFFu;
		}
		// Defensive bound check (local-id must be valid; misroute on
		// stale data is detected and falls through to bitmap path).
		if(local < (unsigned)KAME_LOCAL_BUCKETS) {
			// (§thread-list) Onto our list for the slot's bucket.
			unsigned bucket;
			if constexpr (ALIGN >= 1024u)
				bucket = this->m_sizes[static_cast<size_t>(p - this->mempool()) >> this->m_align_shift] & 0xFFu;
			else
				bucket = (static_cast<unsigned>(*reinterpret_cast<std::uint64_t *>(p - 8)) >> 16) & 0xFFu;
			if(bucket - 1u < (unsigned)ALLOC_NUM_BUCKETS - 1u) {
				tl_push(kame_page(), bucket, p, this, tl_slot_weight(bucket));
				return false;
			}
		}
	}
	// (§35) Orphan adoption is DISABLED on the dealloc path.  It was added
	// (§orphan-adopt) so a thread-respawn workload (larson: same thread
	// allocs+frees) could immediately reuse a freed orphan slot via its own
	// DLL/freelist.  But when the FREEING thread is a long-lived, non-
	// allocating, non-exiting consumer (e.g. KAME's main thread holding the
	// STM tree, while a per-run driver thread did the allocation), adoption
	// parks the freed slot on the consumer's freelist with the bitmap bit
	// still SET — never drained (no alloc, no thread-exit) → the now-empty
	// chunk is never recognised as empty, never released, and being owned
	// (BIT_OWNED) is no longer an orphan the next allocator can claim either.
	// Result: unbounded region growth across start/stop (see
	// tests/alloc_thread_churn_test.cpp scenario 2).
	//
	// Letting the free fall through to `batch_return_to_bitmap` below
	// instead CLEARS the bit and, when it brings the chunk to empty with
	// BIT_OWNED clear, RELEASES it (warm-recycled via §34 bucket_release_
	// chunk).  The only cost adoption used to avoid — a non-empty orphan's
	// freed slots being unreachable until the chunk fully drains and
	// recycles — is now cheap because that recycle path (§34/LRC) exists.
	// So: prefer guaranteed release over speculative reuse.
	//
	// (§hot-tls teardown) Thread-exit frees never reach here: the
	// teardown-sentinel check at the TOP of this function already routed
	// them to a TLS-free bitmap return.  So reaching this point implies the
	// freeing thread is alive.
	//
	// Small-unit FS=false borrow tiers (ALIGN <= 64, covering buckets up to
	// ~2 KiB including 1 KiB at ALIGN=64, N=17) batch cross-thread frees
	// through `tls_cross_dealloc_batch.push_var`: sorting by (chunk, slot)
	// merges same-word slots into one bitmap CAS and amortises `rv_take_q`
	// / `rv_push` to once per chunk run, while `CAP_VAR = 256` bounds the
	// held backlog per freeing thread (~256 KiB at 1 KiB).  Larger FS=false
	// tiers (ALIGN >= 256, 2..32 KiB slots) bypass the batch and return
	// immediately via a single-entry `batch_return_to_bitmap` call so their
	// multi-KiB slots are never held in TLS.
	//
	// (§revive) The owner -- this thread or another -- learns of the room
	// through its anchor's revival stack, pushed from inside
	// batch_return_to_bitmap.
	if constexpr (ALIGN <= 64u) {
		tls_cross_dealloc_batch.push_var(this, p);
		return false;
	}
	CrossDeallocEntry tmp[2] = {{this, p}, {nullptr, nullptr}};
	this->batch_return_to_bitmap(tmp);
	return false;
}

// FS=false non-virtual static trampoline.  Sibling of the FS=true
// `deallocate_pooled_static` above — see that comment for the
// rationale (chunk-header fn pointer dispatch on the hot path).
template <unsigned int ALIGN, bool DUMMY>
bool
PoolAllocator<ALIGN, false, DUMMY>::deallocate_pooled_static(
    PoolAllocatorBase *base, char *p) {
	PoolAllocator *self = static_cast<PoolAllocator *>(base);
	return self->PoolAllocator::deallocate_pooled(p);
}

// FS=false slot-size trampoline.  Used by `realloc()` /
// `malloc_usable_size` via `PoolAllocatorBase::size_of()`.
//   * Borrow mode (ALIGN<1024): SIZE = high 32 bits of the {local_id,SIZE}
//     header at `p - 8` (= the user-requested max the bucket serves).
//   * (§16) Full-usable mode (ALIGN>=1024): the slot's full N*ALIGN bytes
//     are usable; recover N from m_sizes[bit] and return N*ALIGN — the
//     true capacity (lets realloc grow in place across the full slot).
template <unsigned int ALIGN, bool DUMMY>
std::size_t
PoolAllocator<ALIGN, false, DUMMY>::size_of_static(
    PoolAllocatorBase *base, char *p) noexcept {
	if constexpr (ALIGN >= 1024u) {
		PoolAllocator *self = static_cast<PoolAllocator *>(base);
		size_t bit_index = static_cast<size_t>(p - self->mempool()) >> self->m_align_shift;
		unsigned N = static_cast<unsigned>(self->m_sizes[bit_index] >> 8);
		return static_cast<std::size_t>(N) * ALIGN;
	}
	else {
		(void)base;
		return static_cast<std::size_t>(
		    *reinterpret_cast<std::uint32_t *>(p - 4));
	}
}

// FS=false batch return — N-bit clear
// where N = ceil((SIZE + 8) / ALIGN).  Caller passes `p` = p_user
// (= slot_start in the borrow scheme).  The `{bucket, SIZE}` header
// lives at `p - 8` (= chunk_header pad for slot 0, or previous slot's
// reserved last-8 bytes otherwise).  Reuses the inherited
// batch_clear_impl skeleton with a borrow-scheme MaskFn and FS=false-
// specific OnClearFn (no filled_cnt; m_available_bits is gone since
// the earlier change's fragmentation cutoff in allocate_pooled replaces it).
template <unsigned int ALIGN, bool DUMMY>
int
PoolAllocator<ALIGN, false, DUMMY>::batch_return_to_bitmap(
    const CrossDeallocEntry *entries) noexcept {
	return return_slots(entries, true);
}

template <unsigned int ALIGN, bool DUMMY>
int
PoolAllocator<ALIGN, false, DUMMY>::return_slots(
    const CrossDeallocEntry *entries, bool revive) noexcept {
	// Walk entries[k] while .chunk == this — terminates on the next
	// chunk's group OR the trailing {nullptr, nullptr} sentinel that
	// `CrossDeallocBatch::flush` plants at buf[count].  No `k < n_max`
	// test in the inner loop.  Drain / post-teardown single-slot paths
	// pass a stack-local {this, p_user} + sentinel pair.
	bool q = revive && this->rv_take_q();   // (§revive) before our bits go
	int n = this->batch_clear_impl(entries,
		// MaskFn: FS=false N-bit clear.  `p` is p_user (= slot_start);
		// `sidx` is the slot's own bit position within m_flags word `idx`.
		//   * Borrow mode (ALIGN<1024): N = ceil((SIZE+8)/ALIGN), SIZE from
		//     the {local_id,SIZE} header at p-8 (upper 32 bits at p-4).
		//   * (§16) Full-usable mode (ALIGN>=1024): N = m_sizes[bit] >> 8,
		//     where bit = idx*FUINT_BITS + sidx — no borrow header.
		[this](int idx, unsigned sidx, char *p) -> FUINT {
			unsigned N;
			if constexpr (ALIGN >= 1024u) {
				size_t bit_index =
				    static_cast<size_t>(idx) * (sizeof(FUINT) * 8u) + sidx;
				N = static_cast<unsigned>(
				    atomicLoadRelaxed(&this->m_sizes[bit_index]) >> 8);
			}
			else {
				// Relaxed: the slot's next owner may already be rewriting
				// this header (see allocate_pooled's borrow-scheme store).
				unsigned size_bytes = atomicLoadRelaxed(
				    reinterpret_cast<const std::uint32_t *>(p - 4));
				N = (size_bytes + 8u + ALIGN - 1u) / ALIGN;
			}
			FUINT slot_mask = (((FUINT(1) << N) - FUINT(1))) << sidx;
#ifdef GUARDIAN
			for(unsigned int j = 0;
			    j < N * ALIGN / sizeof(uint64_t); ++j)
				reinterpret_cast<uint64_t *>(p)[j] = GUARDIAN;
#endif
			return slot_mask;
		},
		// OnClearFn: FS=false.  Decrement MASK_CNT via atomicDecAndTest
		// when this slot's word goes 1 → 0 (maintains the live-word count
		// and supplies the full barrier).  (§group) Every live chunk is in a
		// group (BIT_OWNED set), so this never brings the word to 0 and never
		// releases: the group's owner or holder does.  The return value is
		// intentionally ignored.  The MASK_CNT decrement comes LAST: once it
		// brings MASK_CNT to 0, a freer that does not hold BIT_Q must not touch
		// the chunk again -- whoever holds Q may release it at once.
		[this](FUINT oldv, FUINT newv) {
			// (§max-n-gate) Symmetric with the widened atomicInc in
			// allocate_pooled — decrement when a bit-clear restores
			// MAX_N-contiguous-zero room that the word didn't have
			// before.
			constexpr unsigned int MAX_N_HERE =
			    PoolAllocator<ALIGN, false, DUMMY>::MAX_N;
			if(find_training_zeros(MAX_N_HERE, oldv) == 0 &&
			   find_training_zeros(MAX_N_HERE, newv) != 0)
				atomicDec( &this->m_flags_filled_cnt);
			if(newv == 0 && oldv != 0)
				(void)atomicDecAndTest(&this->m_flags_packed);
		});
	if(q) this->rv_push();
	return n;
}

// Body of `batch_clear_impl` — out-of-class definition kept in
// allocator.cpp.  The function is template-on-lambdas; bodies in the
// header would balloon allocator_prv.h with a non-trivial loop that's
// only exercised from the cross-dealloc-batch flush (a rare, "long"
// code path).  Hot owner-thread freelist push/pop is done inline on
// `AllocSlot` in `new_redirected`, not via this helper.
template <unsigned int ALIGN, bool FS, bool DUMMY>
template <typename MaskFn, typename OnClearFn>
int
PoolAllocator<ALIGN, FS, DUMMY>::batch_clear_impl(
    const CrossDeallocEntry *entries,
    MaskFn mask_fn, OnClearFn on_clear) noexcept {
	// Walks `entries[k]` while `entries[k].chunk == this`, terminating
	// on the trailing `{nullptr, nullptr}` sentinel that
	// `CrossDeallocBatch::flush` plants at `buf[count]`, OR on the
	// next chunk's group when this is called mid-flush.  Returns the
	// number of entries consumed so the caller can advance past them.
	//
	// Precondition: entries are sorted by ascending pointer address
	// within a chunk group (== sorted by m_flags word index, since
	// word index is `(slot - mempool) / ALIGN / FUINT_BITS`, monotone
	// in slot pointer).  Adjacent same-word slots are therefore
	// contiguous in the input; one O(n) walk merges them.  No
	// alloca, no scratch buffer, no m_count-proportional bookkeeping.
	//
	// Drain / post-teardown single-slot paths pass {this, slot,
	// nullptr-sentinel} so they trivially satisfy the contract.
	//
	// This replaces the previous m_count-proportional design
	// (alloca(m_count*FUINT) + zero(m_count) + per-slot index into a
	// mask array + final m_count-word scan), which paid ~150 cycles
	// per call regardless of n.  perf on ohtaka had ~5 % wall-clock
	// in batch_clear_impl at high cross-thread rates, dominated by
	// the m_count terms — gone now.
	constexpr int FUINT_BITS = sizeof(FUINT) * 8;
	int i = 0;
	int n_words = 0;   // unique m_flags words touched — for coalesce hint
	while(entries[i].chunk == this) {
		char *p = static_cast<char *>(entries[i].slot);
		int midx = (p - this->mempool()) / ALIGN;
		int idx = midx / FUINT_BITS;
		unsigned int sidx = midx % FUINT_BITS;
		FUINT mask = mask_fn(idx, sidx, p);
		// Merge adjacent same-word slots — pointer-sorted ⇒
		// word-index-sorted, so once we see a different idx
		// (or a different chunk) we know no later slot lands in this
		// word either.
		int j = i + 1;
		while(entries[j].chunk == this) {
			char *q = static_cast<char *>(entries[j].slot);
			int midx_q = (q - this->mempool()) / ALIGN;
			int idx_q = midx_q / FUINT_BITS;
			if(idx_q != idx) break;
			unsigned int sidx_q = midx_q % FUINT_BITS;
			mask |= mask_fn(idx_q, sidx_q, q);
			++j;
		}
		++n_words;
		// Update the adaptive coalescing hint before the LAST word's clear:
		// factor_x16 = (entries × 16) / unique_words; 16 = 1.0× = no
		// benefit, > 16 = adjacent merges happened.  Relaxed: it's just a
		// hint, races benign.  It must precede the last clear because that
		// clear may bring MASK_CNT to 0, after which a freer that does not
		// hold BIT_Q must not touch the chunk -- whoever holds Q may release
		// it at once (§group).  Stored by FS=false chunks too (they run the
		// FS=true base's instantiation), where nothing reads it.
		if constexpr (FS) {
			if(entries[j].chunk != this) {
				unsigned factor = (unsigned(j) * 16u) / unsigned(n_words);
				if(factor > 255u) factor = 255u;
				this->m_last_coalesce_x16.store(uint8_t(factor),
				                                std::memory_order_relaxed);
			}
		}
		// CAS-clear `m_flags[idx] &= ~mask` with retry; on_clear gets
		// the (oldv, newv) for counter updates (per-FS-variant logic).
		FUINT nones = ~mask;
		FUINT *pflags = &this->m_flags[idx];
		for(;;) {
			FUINT oldv = atomicLoadRelaxed(pflags);
			FUINT newv = oldv & nones;
			if(atomicCompareAndSet(oldv, newv, pflags)) {
				on_clear(oldv, newv);
				break;
			}
		}
		i = j;
	}
	return i;
}

// Bitmap clear of slots passed via argument array.  All slots must
// belong to THIS chunk (callers always pass single-chunk groups —
// `CrossDeallocBatch::push` issues `&one, 1`, the per-chunk owner-exit
// drain `release_dll_chunks_for_thread` issues each chunk's freelist as
// one group, and the post-teardown bypass in `deallocate_pooled` issues
// `&one, 1`).  Single-chunk invariant lets us share one direct-map
// scratch.  Sole remaining consumer of `batch_clear_impl`
// (`drain_thread_slot_freelists` is now a retained no-op — see its
// definition).
template <unsigned int ALIGN, bool FS, bool DUMMY>
int
PoolAllocator<ALIGN, FS, DUMMY>::batch_return_to_bitmap(
    const CrossDeallocEntry *entries) noexcept {
	return return_slots(entries, true);
}

template <unsigned int ALIGN, bool FS, bool DUMMY>
int
PoolAllocator<ALIGN, FS, DUMMY>::return_slots(
    const CrossDeallocEntry *entries, bool revive) noexcept {
	// Walks entries[k] while .chunk == this — sentinel-terminated, no
	// length argument; see the FS=false sibling for the full rationale
	// and the contract with `CrossDeallocBatch::flush`.
#ifdef GUARDIAN
	for(int k = 0; entries[k].chunk == this; ++k) {
		char *p = static_cast<char *>(entries[k].slot);
		for(unsigned int j = 0; j < ALIGN / sizeof(uint64_t); ++j)
			reinterpret_cast<uint64_t *>(p)[j] = GUARDIAN;
	}
#endif
	bool q = revive && this->rv_take_q();   // (§revive) before our bits go
	int n = this->batch_clear_impl(entries,
		// MaskFn: FS=true single bit
		[](int /*idx*/, unsigned sidx, char * /*p*/) -> FUINT {
			return ((FUINT)1u) << sidx;
		},
		// OnClearFn: FS=true.  Decrement MASK_CNT via atomicDecAndTest
		// when this word goes 1 → 0.  (§group) Every live chunk is in a
		// group (BIT_OWNED set), so a cross-thread free never brings the word
		// to 0 and never releases: the group's owner or holder does.  The dec
		// return value is intentionally ignored.
		[this](FUINT oldv, FUINT newv) {
			if(oldv == ~(FUINT)0u)
				atomicDec( &this->m_flags_filled_cnt);
			if(newv == 0 && oldv != 0)
				(void)atomicDecAndTest(&this->m_flags_packed);
		});
	if(q) this->rv_push();
	return n;
}

template <unsigned int ALIGN, bool FS, bool DUMMY>
void
PoolAllocator<ALIGN, FS, DUMMY>::clear_owner_tls() noexcept {
	s_tls.my_chunk = nullptr;
}

template <unsigned int ALIGN, bool FS, bool DUMMY>
bool
PoolAllocator<ALIGN, FS, DUMMY>::deallocate_pooled(char *p) {
	// (§hot-tls teardown) This is the COLD path — `deallocate`'s hot
	// owner-match returns before invoking the trampoline, so nothing here
	// affects the hot path.  If THIS thread has already run its allocator
	// cleanup, `s_tls` may be torn down and the
	// cross-dealloc batch below may already have been flushed and destroyed, so
	// we must touch NO thread-local: route the single slot straight to the bitmap
	// (TLS-free, scratch + sentinel) and return.  Subsumes the former
	// `s_alloc_tls_off` bypass, and is the only bypass — the batch push further
	// down assumes it has run.
	//
	// The predicate MUST be `kame_thread_torn_down()`, not a compare against
	// `&g_teardown_page`: only macOS repoints `kame_page()`, so the compare is
	// tautologically false elsewhere and this bypass was dead on Linux/Windows.
	if(__builtin_expect(kame_thread_torn_down(), 0)) {
		CrossDeallocEntry tmp[2] = {{this, p}, {nullptr, nullptr}};
		this->batch_return_to_bitmap(tmp);
		return false;
	}
	// Two-way dispatch:
	//
	//   owner               → push to per-thread AllocSlot freelist (no atomic)
	//   non-owner           → TLS cross-dealloc batch (batched bitmap CAS
	//                          per m_flags word at flush time)
	//
	// Owner check: per-template `s_tls.my_chunk` TLS only.  A former
	// secondary per-bucket "current chunk == this" check was dropped as
	// redundant — it always agreed with `s_tls.my_chunk` by construction —
	// saving one TLS read on every owner-side dealloc.
	if(static_cast<PoolAllocatorBase *>(s_tls.my_chunk) == this) {
		// (§thread-list) Onto our list for the chunk's one bucket; the slot
		// stays bit-set in the bitmap, as on any list.
		tl_push(kame_page(), this->m_base_bucket, p, this, tl_slot_weight(this->m_base_bucket));
		return false;
	}
	// (§35) Orphan adoption DISABLED here — see the FS=false sibling in the
	// other deallocate_pooled for the full rationale.  A non-allocating,
	// non-exiting consumer thread (KAME main) would otherwise strand the
	// adopted chunk (freed slot parked freelist-bit-set, never drained →
	// never released).  Falling through to the hold-and-batch path below
	// routes the free to batch_return_to_bitmap; the chunk's group (§group)
	// sees it emptied and its owner or holder releases it.
	//
	// (§hot-tls teardown) The former `if(s_alloc_tls_off)` post-teardown
	// bypass that lived here is gone: the `kame_thread_torn_down()` check at the
	// TOP of this function already routed thread-exit frees to a TLS-free bitmap
	// return.  Reaching this point therefore
	// implies the freeing thread is alive, so the `tls_cross_dealloc_batch`
	// touch below is safe.
	//
	// That premise is load-bearing and was FALSE for two years on Linux and
	// Windows: the check at the top used to be a compare against
	// `&g_teardown_page`, which only macOS ever repoints, so it folded to a
	// constant false and torn-down threads pushed into a destroyed batch from
	// here.  If the top-of-function predicate is ever changed, re-derive this
	// paragraph — do not assume it still holds.
	// FS=true ALIGN ≤ 48 (sizes 16/32/48): hold-and-batch path.  1
	// bit per slot in m_flags ⇒ up to 64 slots per FUINT word; a
	// deep (CAP=1024) accumulation window gives same-chunk same-
	// word "buddies" arriving over time a chance to be coalesced
	// into one CAS per word at flush time.  The smallest buckets
	// are picked for two reasons:
	//
	//   * held-bytes-per-entry = slot size.  Lowest slot sizes
	//     minimise the "bitmap bit held" memory pressure that
	//     delays chunk release in the owner thread (the
	//     `ReserveSwapSpace` growth Linux Claude observed at
	//     CAP=2048/4096 scaled with avg_held_bytes × CAP).
	//   * Smallest ALIGN classes have the most slots per chunk
	//     (3072 for ALIGN=16 vs 200 for ALIGN=240), so the buf's
	//     chunk coverage is densest — buddies more likely.
	//
	// FS=true ALIGN > 48 (sizes 64..240) fall to the direct
	// dispatch path: their per-entry held-bytes payback ratio is
	// worse, and their chunks repeat less frequently in realistic
	// STM workloads (allocation distribution is heavy-tailed
	// toward smallest classes).
	//
	// (§75 / G5) On a realtime thread the batch's own `cap` is 1, so `push`
	// flushes this slot immediately rather than letting ONE free in CAP pay
	// for sorting + merging + CAS-ing 1024 entries — the
	// amortized-to-worst-case conversion a realtime bound cannot accept.
	// Cross-thread free is exactly the STM shape (a Payload cloned on one
	// thread, released on another), so that spike is reachable, not
	// hypothetical.  The decision lives in the batch (see `cap`) precisely so
	// this hot path needs no realtime test of its own.
	if constexpr (ALIGN <= 48) {
		tls_cross_dealloc_batch.push(this, p);
	} else {
		tls_cross_dealloc_batch.template push_direct<ALIGN>(this, p);
	}
	return false;
}

// FS=true non-virtual static trampoline for the chunk-header fn
// pointer.  `allocate_chunk` stores `&PoolAllocator<ALIGN, FS, DUMMY>::
// deallocate_pooled_static` at chunk_base + ALLOC_CHUNK_HEADER_FN_OFFSET;
// `deallocate_<>`'s hot path reads it and invokes `fn(palloc, p)` —
// one indirect branch, no vtable lookup.  The qualified-name call
// `self->PoolAllocator::deallocate_pooled(p)` compiles to a direct
// branch (non-virtual) on the bound derived type's body.
template <unsigned int ALIGN, bool FS, bool DUMMY>
bool
PoolAllocator<ALIGN, FS, DUMMY>::deallocate_pooled_static(
    PoolAllocatorBase *base, char *p) {
	PoolAllocator *self = static_cast<PoolAllocator *>(base);
	return self->PoolAllocator::deallocate_pooled(p);
}


// The miss path of every bucket: `bucket_first_access` (from
// `cold_first_access`) and the chunk-vtable `slow_allocate` below both
// land here.  ALIGN comes from the template instantiation (compile-time);
// an FS=true bucket is single-size (ALIGN == slot size, SIZE = ALIGN).
// (§thread-list) A miss of `bucket`: the thread's list for it is empty, so
// bitmap room (the pin, the revival lists, orphaned groups, fresh room).
// An FS=true pin whose pre-filled chain (its m_freelist_head[0], filled at
// chunk claim, §29, or by whole-word claim) is not yet used moves that
// chain onto the list in one store -- the list is empty, so nothing to
// concatenate -- and the next mallocs pop it.  For a small-unit FS=false
// bucket (ALIGN <= 64, invoked on the `<ALIGN, true, false>` base via
// DUMMY=false), whole-word multi-slot claim chains the extra slots of the
// word into `pin->m_freelist_head[kBucketLocalId[bucket]]`, which is
// spliced onto the bucket's thread list in the same way.
template <unsigned int ALIGN, bool FS, bool DUMMY>
void *
PoolAllocator<ALIGN, FS, DUMMY>::tc_miss(unsigned bucket, unsigned int SIZE) noexcept {
	KAME_FLS(miss);
	void *p = allocate_chunk_path(SIZE);
	if constexpr (DUMMY || ALIGN <= 64u) {
		if(auto *pin = s_tls.my_chunk) {
			const unsigned local = DUMMY ? 0u : kBucketLocalId[bucket];
			if(char *chain = pin->m_freelist_head[local]) {
				KameTlsPage *pg = kame_page();
				if( !pg->m_slots[bucket].freelist_head) {
					pin->m_freelist_head[local] = nullptr;
					pg->m_slots[bucket].freelist_head = chain;
					KAME_FLS(splice);
				}
			}
		}
	}
	return p;
}

template <unsigned int ALIGN, bool FS, bool DUMMY>
__attribute__((cold, noinline))
void *
PoolAllocator<ALIGN, FS, DUMMY>::slow_allocate(unsigned bucket,
                                               std::size_t /*size*/) noexcept {
	// (§thread-list) The thread's list for the bucket is empty: it holds no
	// free slot of the bucket in any chunk, so there is nothing to look for
	// in other chunks.  (§24's scan of the whole DLL, then §fl-scan's walk
	// of up to 64, looked for chunk freelists the per-bucket shortcut could
	// not reach -- without them a multi-chunk working set re-mmapped a chunk
	// on every miss, 100x at bucket 45; the thread list reaches them all.)
	// An FS=true chunk serves one bucket.
	return tc_miss(bucket, ALIGN);
}

// FS=false slow_allocate override.  Multiple bucket indices share one
// PoolAllocator<ALIGN, false> instantiation, so the bucket's slot SIZE
// (= max user_size) differs from ALIGN and must be derived from
// `bucket` at runtime.  an earlier change 4-way exponential layout:
//   bucket 1..16  →  slot_size = bucket * 16        (sizes 16..256, FS=true mixed; this branch is reached
//                                                    via the FS=false specialisation only for buckets 6, 8,
//                                                    10, 12, 14, 16 — the FS=false-half of the mixed range)
//   bucket 17..24 →  4-way octave 8/9/10 sub 1..3/0..3/0  (ALIGN=64, user_size = total - 8)
//   bucket 25..32 →  4-way octave 10/11/12 sub 1..3/0..3/0 (ALIGN=256)
//   bucket 33..40 →  4-way octave 12/13/14 sub 1..3/0..3/0 (ALIGN=1024)
//
// The FS=false `allocate_pooled` expects SIZE = user size (max user
// bytes the bucket serves).  Internally it computes
// N = ceil((SIZE + 8) / ALIGN).
template <unsigned int ALIGN, bool DUMMY>
__attribute__((cold, noinline))
void *
PoolAllocator<ALIGN, false, DUMMY>::slow_allocate(unsigned bucket,
                                                  std::size_t /*size*/) noexcept {
	// Inverse of `bucket_for_size`: bucket index → max user_size to pass
	// to allocate_pooled (which derives the bit count N).
	//
	// Buckets 1..23 (FS=true + FS=false mixed): slot_size = bucket * 16.
	//
	// Buckets 24..51 (FS=false): use the `kBucketNewSlot[]` table directly
	// rather than the 4-way octave/sub formula.  The formula only covers
	// the monotonic ladder 24..47; the (§16) page-aligned tier 48..51
	// (slots 4096/8192/16384/32768) is out-of-order and the formula would
	// produce garbage for it (the latent bug that never fired because the
	// alloc_minimal_bench freelist never misses).  Per mode:
	//   * Borrow (ALIGN<1024): allocate_pooled needs SIZE = slot - 8 (the
	//     last 8 B are the borrow prefix), N = ceil((SIZE+8)/ALIGN).
	//   * Full-usable (ALIGN>=1024, §16): SIZE = slot, N = ceil(SIZE/ALIGN).
	unsigned int slot_size;
	if(bucket <= 23) {
		slot_size = bucket * 16u;
	}
	else {
		slot_size = kBucketNewSlot[bucket];
		if constexpr (ALIGN < 1024u)
			slot_size -= 8u;
	}
	// (§thread-list) As for FS=true: a miss means the thread holds no free
	// slot of the bucket anywhere.
	using BaseTpl = PoolAllocator<ALIGN, true, false>;
	return BaseTpl::tc_miss(bucket, slot_size);
}

template <class ALLOC>
inline ALLOC *
PoolAllocatorBase::allocate_chunk() {
	// Uniform 32 MiB regions carved into 128 × 256 KiB units.  A chunk =
	// `CHUNK_UNITS` (1, 2, or 4) contiguous units at a unit-aligned
	// position.  The per-region claim bitmap is 1 bit/unit — a multi-unit
	// chunk sets CHUNK_UNITS adjacent bits in a single CAS.  Per-unit
	// back-offset lives in `s_back_offset[]`; released/foreign is read
	// from `chunk_header.palloc == 0` (the former 2-bit `ready` and the
	// WIP recycle-epoch are both retired — DLL/lookup safety comes from
	// BIT_OWNED gating + the live-slot invariant).
	//
	// `s_region_has_free[]` skip-bitmap eliminates the O(N)
	// walk-past-full-regions cost.  Two passes:
	//   1. Walk set bits of `s_region_has_free` — try each region; on
	//      failure (region fully claimed), clear the bit and continue.
	//   2. If pass 1 exhausted, find an unallocated region, mmap it,
	//      set its bit, and claim there.
	constexpr unsigned int CHUNK_UNITS = ALLOC::CHUNK_UNITS;
	constexpr size_t CHUNK_SIZE = ALLOC::CHUNK_SIZE;

	// Build a PoolAllocator into a chunk whose CHUNK_UNITS units are
	// already claimed at `addr` (= chunk_base).  Shared by the
	// region-claim success path and the §34 LRC-pop path.  Mirrors the
	// dedicated path's header stamp; `ALLOC::create` placement-news the
	// PoolAllocator + m_flags + (§29) freelist pre-fill.
	auto construct_chunk_at = [&](char *addr) -> ALLOC * {
		ALLOC *palloc = ALLOC::create(CHUNK_SIZE - ALLOC_CHUNK_HEADER,
		                              addr + ALLOC_CHUNK_HEADER);
		palloc->m_chunk_size = CHUNK_SIZE;
		{
			// RegionMeta::unit_bucket for every unit the slots occupy:
			// from the unit boundary ALLOC_CHUNK_K_MAX past chunk_base.
			char *boundary = addr + ALLOC_CHUNK_K_MAX;
			char *mp = reinterpret_cast<char *>(
			    (uintptr_t)boundary & ~((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u));
			unsigned base_idx = static_cast<unsigned>(
			    (size_t)(boundary - mp) >> ALLOC_MIN_CHUNK_SHIFT);
			RegionMeta *rm = region_meta(mp);
			for(unsigned u = 0; u < CHUNK_UNITS; ++u)
				rm->unit_bucket[base_idx + u] =
				    static_cast<std::uint8_t>(palloc->m_base_bucket);
		}
		*reinterpret_cast<std::uint64_t *>(
		    addr + ALLOC_CHUNK_HEADER_SIZE_INFO_OFFSET) =
		    ALLOC::chunk_header_size_info();
		*reinterpret_cast<PoolAllocatorBase **>(
		    addr + ALLOC_CHUNK_HEADER_PALLOC_OFFSET) = palloc;
		*reinterpret_cast<DeallocateFn *>(
		    addr + ALLOC_CHUNK_HEADER_FN_OFFSET) =
		    &ALLOC::deallocate_pooled_static;
		*reinterpret_cast<SizeOfFn *>(
		    addr + ALLOC_CHUNK_HEADER_SIZEOF_FN_OFFSET) =
		    &ALLOC::size_of_static;
		writeBarrier();
		return palloc;
	};

	// (§34) Unified recycle: try a warm cached chunk from the shared
	// LRC_CHUNK size-class slot before claiming a region unit or mmap'ing.
	// The block's CHUNK_UNITS units are still claimed (LRC keeps them so),
	// so we skip the bitmap-CAS claim AND the page refault entirely — same
	// win the dedicated tier already gets.  At bucket sizes (256 KiB /
	// 512 KiB / 1 MiB) the LRC idx slot holds exactly-this-size blocks
	// (each power-of-two unit count maps to a unique idx band whose only
	// quantized size is itself), so the popped block is always exactly
	// CHUNK_SIZE.  It may be DEDICATED-origin (back_off tagged 0x80) — so
	// re-stamp back_off to the bucket tag (0) before constructing.
	if(char *cached = large_recycle_pop(CHUNK_SIZE, LRC_CHUNK)) {
		restamp_back_offset(cached, CHUNK_SIZE, /*back_off_flag=*/0u);
		return construct_chunk_at(cached);
	}

	// (§74) Fresh claim via the SINGLE shared region-walk: claim_chunk runs
	// the two-pass NUMA region walk + the fresh aligned mmap + the unit-
	// aligned bitmap-CAS + the post-CAS back_offset publish — the runtime-
	// unit-count generalisation of the inline walk that used to live here
	// (now the one mmap+radix-claim site, shared with allocate_dedicated_chunk).
	// back_off_flag = 0 = the bucket tag (plain `u`), exactly what
	// construct_chunk_at expects; the CHUNK_OCC_MASK / CHUNK_STRIDE_BITS logic,
	// the d2e2c32b post-CAS publish, and the cap/swarm retry loop are all
	// inside claim_chunk and bit-for-bit identical for CHUNK_UNITS.
	char *addr = claim_chunk(CHUNK_UNITS, /*back_off_flag=*/0u);
	if( !addr)
		return nullptr;   // region cap / mmap refusal → caller falls to malloc
#if !(defined __WIN32__ || defined WINDOWS || defined _WIN32)
	const bool prewarm = kame_pool_env().prewarm;   // read at load (KamePoolEnv)
	if(prewarm) {
		for(size_t off = 0; off < CHUNK_SIZE; off += ALLOC_PAGE_SIZE)
			reinterpret_cast<volatile char *>(addr)[off] = 0;
	}
#endif
	// (§34) Shared construct (header stamp + create() + writeBarrier).  The
	// units' back_off was published as the bucket tag (plain `u`) by
	// claim_chunk, exactly what construct_chunk_at expects.
	return construct_chunk_at(addr);
}
// chunk-claim is purely mmap.  No global registry —
// the per-thread DLL is the sole source of truth for "chunks this
// thread can allocate from"; per-chunk ownership is encoded in the
// chunk header's `PoolAllocatorBase *` (visible to cross-thread frees
// via `lookup_chunk`) and the chunk's `m_flags_packed` (BIT_OWNED: in a
// group; release is a CAS of that word to 0, §group).
template <unsigned int ALIGN, bool FS, bool DUMMY>
PoolAllocator<ALIGN, DUMMY, DUMMY> *
PoolAllocator<ALIGN, FS, DUMMY>::create_allocator() {
	PoolAllocator<ALIGN, DUMMY, DUMMY> *palloc =
		allocate_chunk<PoolAllocator<ALIGN, DUMMY, DUMMY> >();
	// (§18) Pool OOM signals propagate as nullptr — top-level operator
	// new / C API wrappers handle the new_handler / errno=ENOMEM dance.
	// Throwing bad_alloc from inside a noexcept C wrapper (kame_pool_*
	// or operator new(nothrow)) terminates the process; returning null
	// preserves the noexcept contract.  Diagnostic stays on stderr so
	// the OOM is observable in test logs.
	if( !palloc) {
		fprintf(stderr,
		    "kamepoolalloc: OOM — chunk-claim failed for ALIGN=%d "
		    "(mmap region cap or kernel mmap refusal).\n", ALIGN);
	}
	return palloc;
}
template <unsigned int ALIGN, bool FS, bool DUMMY>
void *
PoolAllocator<ALIGN, FS, DUMMY>::allocate_chunk_path(unsigned int SIZE) {
	// Cold path of allocate<SIZE>().  Reached on the very first
	// allocation of (this thread, this bucket) via
	// `bucket_first_access<B>`, or whenever the per-thread `AllocSlot`
	// freelist for this bucket misses and the slow path dispatcher
	// (`bucket_steady_alloc<B>` in g_thread_alloc_fn[]) is invoked.
	//
	// Thread-exit cleanup is handled centrally by `AllocThreadExitCleanup::~dtor`
	// (registered via `XThreadLocal<AllocThreadExitCleanup>::operator*()` on the
	// first call that pins a chunk, a few lines below).  No per-template
	// thread_local guard is needed here, and the previous `(void)&s_tls_guard`
	// ODR-use is removed so we don't pay a C++ thread_local init thunk call
	// per allocation (macOS arm64 emits `bl __ZTH...11s_tls_guardE`).
	// Try the bitmap-CAS path on the current `s_tls.my_chunk` before
	// falling all the way through to the DLL scan + mmap-fresh path.
	// allocate_pooled() does its own per-flag atomic CAS so concurrent
	// allocations from the same chunk by other threads are safe.
	// `s_tls.my_chunk` is a DLL member of this thread — only
	// this thread can release it (via an earlier change `owner_release` or
	// thread-exit `release_dll_chunks_for_thread`), so no other-thread
	// guard is needed.
	if(PoolAllocator<ALIGN, DUMMY, DUMMY> *my = s_tls.my_chunk) {
		if(void *p = my->allocate_pooled(SIZE)) {
#ifdef GUARDIAN
			for(unsigned int i = 0; i < SIZE / sizeof(uint64_t); ++i) {
				if(static_cast<uint64_t *>(p)[i] != GUARDIAN) {
					fprintf(stderr, "Memory tainted in %p:64\n", &static_cast<uint64_t *>(p)[i]);
				}
			}
#endif
#ifdef FILLING_AFTER_ALLOC
			for(unsigned int i = 0; i < SIZE / sizeof(uint64_t); ++i)
				static_cast<uint64_t *>(p)[i] = FILLING_AFTER_ALLOC;
#endif
			return p;
		}
		// Pinned chunk full — fall through to slow path to find/create
		// another. The pinned count on the old chunk is left bumped
		// (one thread's worth of extra residency), preventing release
		// while we still might dealloc objects originally allocated
		// from it. New chunk's pin replaces it as the fast-path target.
	}
	typedef PoolAllocator<ALIGN, DUMMY, DUMMY> Chunk;
	// (§fit) The fit lists: a variable-size chunk that stops being the pin,
	// or a revived one that cannot serve a request, may still fit smaller
	// sizes; it is filed by the largest of the tier's sizes its bitmap still
	// fits (fit_class, one pass), and a request tries the first chunk of the
	// smallest class that holds it -- KAME_LOCAL_BUCKETS list heads at most,
	// no walk of the chunks.  The room stays in the bitmap, so cross-thread
	// frees can still merge it into longer runs (cutting it into freelist
	// slots instead, the first way tried, lost that: bench_xlatency 0.8x).
	//
	// Lazily kept: a chunk is classed once when filed and stays filed, pin or
	// not, until a request its class promised fails on it -- then it is
	// classed again (FIT_TRIES such per request).  Classing it at every
	// failure cost a full bitmap pass each time a revived chunk had served
	// its few slots (bench_xlatency 0.4x).  Its class may be stale high (the
	// room was used since), which a failed try corrects, or stale low (room
	// added since -- by cross-thread frees, which the revival lists cover, or
	// by its owner's frees past the list cap, which release it once it is
	// empty, §tl-cap).
	// Owner-only, doubly linked so a chunk leaves its list in O(1) when
	// released.  FS=true chunks are filed too, when their owner's frees
	// beyond the list cap return slots to them (§tl-cap).  fit_unlink /
	// fit_reclass / fit_file / release_own are static members, shared with
	// owner_return.
	// Make `c` the pin.  A member of a group we took over joins our DLL the
	// first time.  (§33) The old pin becomes "1-back", which the revival pop
	// below skips for one pin cycle.  (§fit) A pin may stay on a fit list.
	auto pin = [&](Chunk *c) noexcept {
		if(atomicLoadRelaxed(&c->m_owner_id) != kame_owner_id()) dll_join(c);
#if KAME_POOL_ONEBACK_SKIP
		s_tls.dll_one_back = s_tls.my_chunk;
#endif
		s_tls.my_chunk = c;
	};
	auto fill_check = [&](void *p) noexcept -> void * {
#ifdef GUARDIAN
		for(unsigned int i = 0; p && i < SIZE / sizeof(uint64_t); ++i) {
			if(static_cast<uint64_t *>(p)[i] != GUARDIAN)
				fprintf(stderr, "Memory tainted in %p:64\n", &static_cast<uint64_t *>(p)[i]);
		}
#endif
#ifdef FILLING_AFTER_ALLOC
		for(unsigned int i = 0; p && i < SIZE / sizeof(uint64_t); ++i)
			static_cast<uint64_t *>(p)[i] = FILLING_AFTER_ALLOC;
#endif
		return p;
	};
	// (§group) Right after taking a group over, try its anchor once: room it
	// had when its owner left was never listed.  (Room a free gives it later
	// lists it on its own head, like any member.)  Its Q, if any, is left to
	// whatever list holds it.
	auto try_new_anchor = [&]() noexcept -> void * {
		Chunk *a = s_tls.anchor;
		void *p = a->allocate_pooled(SIZE);
		if(p) pin(a);
		return p;
	};
	// (§revive) Reuse our group's chunks that cross-thread frees gave room.
	// A freer that takes a chunk's BIT_Q pushes it onto our anchor's head.
	// When the rest we took last time (s_tls.rv_list; chunks moved in from an
	// orphaned group go there too) is used up, take the whole head with one
	// exchange -- at most once per call (`may_take`).  Listed chunks keep Q --
	// a free into one does not push it again, and nothing releases it --
	// until we pop it here: read its link, drop Q (from then on the next free
	// pushes it anew and may rewrite the link), and try it.  One that cannot
	// serve SIZE is simply dropped; it stays in our group.  O(1) per call
	// apart from such drops, each paid for by the free that revived the
	// chunk; no walk of the DLL.
	auto take_rest = [&](bool may_take) noexcept -> void * {
		Chunk *skipped = nullptr;   // (§33) the 1-back chunk, kept (with Q)
		void *p = nullptr;
		for(;;) {
			Chunk *c = s_tls.rv_list;
			if( !c) {
				Chunk *anc = s_tls.anchor;
				if( !may_take || !anc || !anc->m_rv_head.load(std::memory_order_relaxed))
					break;
				may_take = false;
				c = static_cast<Chunk *>(reinterpret_cast<PoolAllocator *>(
				    anc->m_rv_head.exchange(0, std::memory_order_acquire)));
				if( !c) break;
			}
			s_tls.rv_list = static_cast<Chunk *>(c->m_rv_next);
#if KAME_POOL_ONEBACK_SKIP
			if(c == s_tls.dll_one_back && !skipped) {
				skipped = c;
				continue;
			}
#endif
			atomicFetchAnd(&c->m_flags_packed, static_cast<uint32_t>(~BIT_Q));
			if((p = c->allocate_pooled(SIZE))) {
				if(c != s_tls.my_chunk) pin(c);
				break;
			}
			// (§fit) It cannot serve SIZE, but may smaller sizes: onto the
			// fit lists rather than left behind.  (Ours: a revived chunk is
			// a member of our group, joined to our DLL.)
			if(atomicLoadRelaxed(&c->m_owner_id) == kame_owner_id())
				fit_file(c);
		}
		if(skipped) {
			skipped->m_rv_next = s_tls.rv_list;
			s_tls.rv_list = skipped;
		}
		return p;
	};
	// Phase 3 (chunk-full trigger): flush this thread's cross-thread dealloc
	// batch.  The flushed entries return slots to the originating chunks; a
	// chunk of our own group (one freed into the batch during teardown, or
	// moved in from an orphaned group) is revived onto our own head like any
	// other and taken below.  Other threads' chunks emptied here are NOT
	// released -- their groups' owners or holders do that.  Cost: O(N log N)
	// sort + per-chunk bitmap CAS on the batch (N <= CAP = 1024), once per
	// chunk-fill event.
	if(tls_cross_dealloc_batch.count != 0)
		tls_cross_dealloc_batch.flush();
	// Own-empty-neighbour release.  Walk forward from `s_tls.my_chunk`
	// along the DLL: release the next chunk if it is empty, and its
	// successor too -- capped at two per trigger so the cost stays bounded.
	// Steady-state memory growth = mmap rate (one new chunk per chunk-fill);
	// this release path balances it at the same cadence.  The anchor stays
	// (it names our group; owner_release could not match its word anyway).
	//
	// Safety: `owner_release` CASes the word from exactly BIT_OWNED to 0, so
	// it releases only an owned, empty chunk that is not listed for revival
	// (BIT_Q clear => not on the revival stack nor on s_tls.rv_list, no push
	// in flight); a failed CAS changes nothing.  The caller then does the DLL
	// unlink + destruct + region release.
	if(s_tls.my_chunk) {
		auto *nx = s_tls.my_chunk->m_dll_next;
		for(int released = 0; nx && released < 2; ) {
			auto *nxnext = nx->m_dll_next;
			if((atomicLoadRelaxed(&nx->m_flags_packed)
			    & PoolAllocator<ALIGN, DUMMY, DUMMY>::MASK_CNT) != 0
			   || nx == s_tls.anchor)
				break;  // hit a non-empty (or the anchor)
			// `nx` is `PoolAllocator<ALIGN, DUMMY, DUMMY> *` (same
			// type as `s_tls.my_chunk`).  Use the current template's
			// `owner_release` (FS=true and FS=false specialisations
			// share the static — `m_flags_packed` lives on the
			// FS=true base).
			if(PoolAllocator<ALIGN, FS, DUMMY>::owner_release(nx)) {
				release_own(nx);   // (§fit, DLL, one-back, park warm)
				++released;
			}
			else {
				// `owner_release` refused (LEAVE_VACANT_CHUNKS floor, or
				// a freer holds BIT_Q).  Stop — don't try further
				// neighbours.
				break;
			}
			nx = nxnext;
		}
	}
	// Revived chunks first, then the anchor: a chunk a consumer is still
	// freeing into is the one we should not take back yet (cf. §33), and the
	// anchor of a producer's group is usually that chunk.
	// (§fit) The pin failed SIZE (if there is one): its room for smaller
	// sizes onto the fit lists.  Then the revived chunks, then the fit
	// lists for a chunk that holds SIZE -- no walk of our chunks (v1.1.0's,
	// bounded to 64 by v1.2.1).
	if(Chunk *my = s_tls.my_chunk)
		fit_file(my);
	if(void *p = take_rest(true)) return fill_check(p);
	{
		constexpr unsigned FIT_TRIES = 4;
		const unsigned j = Chunk::fit_class_of(SIZE);
		unsigned tries = 0;
		for(int k = (j < (unsigned)KAME_LOCAL_BUCKETS) ? (int)j : -1;
		    k >= 0 && tries < FIT_TRIES; ) {
			Chunk *c = s_tls.fit_head[k];
			if( !c) {
				--k;
				continue;
			}
			++tries;
			if(void *p = c->allocate_pooled(SIZE)) {
				if(c != s_tls.my_chunk) pin(c);
				KAME_FLS(fit_taken);
				return fill_check(p);
			}
			fit_reclass(c);   // its class was stale: moves it down (or off)
		}
	}
	// (§group) Our own group has no room: turn to the orphaned groups before
	// mmap'ing.  Chunks owned by other live threads are never reclaimable here.
	//
	// Sweep: take FULL whole.  Without a group of our own we take over the
	// first group on it -- its anchor is a chunk we reuse instead of an mmap,
	// even if nothing else is left in the group -- and treat the others as
	// any holder does: move the chunks on their heads into our group
	// (releasing the empty ones) and place each back, onto FULL again if its
	// head stayed empty, or dissolved once nothing is left in it.  This is
	// what reclaims groups whose anchor alone held slots when its owner
	// exited (the anchor's own last free lists it on its own head, but a
	// group on FULL is looked at only by a sweep).
	// O(groups on FULL), and only when ROOM is empty, right before an mmap
	// (RT_READINESS G4).
	auto sweep = [&]() noexcept -> void * {
		if( !s_full_head()) return nullptr;
		bool took_over = false;
		local_shared_ptr<PoolAllocator> g;
		g.swap(s_full_head());
		while(g) {
			local_shared_ptr<PoolAllocator> nxt(g->m_orphan_next);
			g->m_orphan_next = local_shared_ptr<PoolAllocator>();
			if( !s_tls.anchor) {
				Chunk *a = static_cast<Chunk *>(g.get());
				assert( !a->m_owner_self_ref);
				a->m_owner_self_ref = std::move(g);
				s_tls.anchor = a;
				took_over = true;
				tls_alloc_thread_exit_cleanup.add(
				    &PoolAllocator<ALIGN, FS, DUMMY>::release_dll_chunks_for_thread);
			}
			else {
				group_take_head(g.get());
				group_place(std::move(g), false);
			}
			g = std::move(nxt);
		}
		if(took_over)
			if(void *p = try_new_anchor()) return p;
		return take_rest(true);
	};
	if( !s_tls.anchor) {
		// No group yet: take one over -- pop it off ROOM and own it.  Its
		// location reference becomes ours (the anchor's self-ref); its members
		// join our DLL as we pin them.  Then its anchor's room, then its head
		// (non-empty when it was placed on ROOM).  Without this, every
		// short-lived thread would mmap a chunk per template for its first
		// group instead of reusing an orphaned one.  ROOM empty: the sweep
		// takes over a group off FULL instead.
		if(local_shared_ptr<PoolAllocator> g = room_pop()) {
			Chunk *a = static_cast<Chunk *>(g.get());
			assert( !a->m_owner_self_ref);
			a->m_owner_self_ref = std::move(g);
			s_tls.anchor = a;
			tls_alloc_thread_exit_cleanup.add(
			    &PoolAllocator<ALIGN, FS, DUMMY>::release_dll_chunks_for_thread);
			if(void *p = try_new_anchor()) return fill_check(p);
			if(void *p = take_rest(true)) return fill_check(p);
		}
		else if(void *p = sweep()) return fill_check(p);
	}
	else {
		// Adopt: pop groups off ROOM, move the chunks on their heads into our
		// group (releasing the empty ones), and place each back -- until one
		// gives us room.  Each popped head is non-empty, so every round
		// releases or moves at least one chunk.
		while(local_shared_ptr<PoolAllocator> g = room_pop()) {
			unsigned moved = group_take_head(g.get());
			group_place(std::move(g), false);
			if(moved)
				if(void *p = take_rest(false)) return fill_check(p);
		}
		if(void *p = sweep()) return fill_check(p);
	}
	// (§tl-cap) A new chunk: first, some of what the thread's idle buckets
	// keep goes back -- the chunks it held may empty and give this one its
	// units.
	tl_reclaim_idle();
	PoolAllocator<ALIGN, DUMMY, DUMMY> *chunk = create_allocator();
	if( !chunk) {
		// (§18) OOM — caller (operator new / C wrapper) runs the
		// new_handler retry / errno=ENOMEM dance.  Leave s_tls.my_chunk
		// pointing at whatever exhausted chunk it had (or nullptr); the
		// next caller will retry the same path.
		return nullptr;
	}
	tls_alloc_thread_exit_cleanup.add(
	    &PoolAllocator<ALIGN, FS, DUMMY>::release_dll_chunks_for_thread);
	if( !s_tls.anchor) {
		// (§group) No group yet (ROOM had none to take over): the fresh chunk
		// founds ours as its anchor.  BIT_A goes in before the chunk is
		// published; its self-ref is the group's location reference.
		chunk->m_flags_packed |= BIT_A;
		chunk->refcnt.store(1, std::memory_order_relaxed);
		chunk->m_owner_self_ref = local_shared_ptr<PoolAllocator>(chunk);
		s_tls.anchor = chunk;
	}
	else
		chunk->m_anc = static_cast<PoolAllocator *>(s_tls.anchor)->m_owner_self_ref;
	// The ctor stamped our m_owner_id; append to the DLL directly.
	chunk->m_dll_prev = s_tls.dll_tail;
	chunk->m_dll_next = nullptr;
	if(s_tls.dll_tail)
		s_tls.dll_tail->m_dll_next = chunk;
	else
		s_tls.dll_head = chunk;
	s_tls.dll_tail = chunk;
	++s_tls.dll_len;
	pin(chunk);
	// Fresh chunk always has room for the first allocation; an mmap
	// chunk has 16K+ slots even at ALIGN=16.
	return fill_check(chunk->allocate_pooled(SIZE));
}
// (§fit) The fit lists' upkeep (see allocate_chunk_path), on the tier's
// manager PoolAllocator<ALIGN, true, DUMMY>.
template <unsigned int ALIGN, bool FS, bool DUMMY>
void PoolAllocator<ALIGN, FS, DUMMY>::fit_unlink(PoolAllocator<ALIGN, DUMMY, DUMMY> *c) noexcept {
	typedef PoolAllocator<ALIGN, DUMMY, DUMMY> Chunk;
	if(c->m_fit_cls < 0) return;
	Chunk *pv = static_cast<Chunk *>(c->m_fit_prev);
	Chunk *nx = static_cast<Chunk *>(c->m_fit_next);
	if(pv) pv->m_fit_next = nx;
	else   s_tls.fit_head[c->m_fit_cls] = nx;
	if(nx) nx->m_fit_prev = pv;
	c->m_fit_prev = c->m_fit_next = nullptr;
	c->m_fit_cls = -1;
}
template <unsigned int ALIGN, bool FS, bool DUMMY>
void PoolAllocator<ALIGN, FS, DUMMY>::fit_reclass(PoolAllocator<ALIGN, DUMMY, DUMMY> *c) noexcept {
	typedef PoolAllocator<ALIGN, DUMMY, DUMMY> Chunk;
	fit_unlink(c);
	const unsigned k = c->fit_class();
	if(k >= (unsigned)KAME_LOCAL_BUCKETS) return;
	c->m_fit_cls = static_cast<int8_t>(k);
	c->m_fit_prev = nullptr;
	c->m_fit_next = s_tls.fit_head[k];
	if(Chunk *nx = s_tls.fit_head[k]) nx->m_fit_prev = c;
	s_tls.fit_head[k] = c;
	KAME_FLS(fit_filed);
}
template <unsigned int ALIGN, bool FS, bool DUMMY>
void PoolAllocator<ALIGN, FS, DUMMY>::fit_file(PoolAllocator<ALIGN, DUMMY, DUMMY> *c) noexcept {
	if(c->m_fit_cls < 0)
		fit_reclass(c);
}
// (§fit) FS=true: room while virgin watermark words remain or allocate_pooled's
// §94pct-gate lets it claim.
template <unsigned int ALIGN, bool FS, bool DUMMY>
unsigned PoolAllocator<ALIGN, FS, DUMMY>::fit_class() noexcept {
	if constexpr (FS && DUMMY) {
		if(this->m_prefill_word < this->m_count)
			return 0u;
	}
	return (atomicLoadRelaxed(&this->m_flags_filled_cnt)
	        < this->m_count - this->m_count / 16) ? 0u : 0xFFu;
}

// Unlink `nx` -- one of ours whose owner_release just succeeded -- from the
// fit lists and the DLL, and release it: it is parked warm (§34).  The DLL's
// back link is what makes this O(1) wherever `nx` sits.
template <unsigned int ALIGN, bool FS, bool DUMMY>
void PoolAllocator<ALIGN, FS, DUMMY>::release_own(PoolAllocator<ALIGN, DUMMY, DUMMY> *nx) noexcept {
	fit_unlink(nx);
	if(nx->m_dll_prev) nx->m_dll_prev->m_dll_next = nx->m_dll_next;
	else               s_tls.dll_head = nx->m_dll_next;
	if(nx->m_dll_next) nx->m_dll_next->m_dll_prev = nx->m_dll_prev;
	else               s_tls.dll_tail = nx->m_dll_prev;
	--s_tls.dll_len;
	// PoolAllocator object embedded inside chunk_base + ALLOC_CHUNK_HEADER.
	char *cbase = reinterpret_cast<char *>(nx) - ALLOC_CHUNK_HEADER;
	size_t csz = nx->m_chunk_size;
	// (§thread-list) No list can name it: a slot on a thread's list keeps
	// its chunk non-empty.
#if KAME_POOL_ONEBACK_SKIP
	// (§33) Clear dll_one_back if it pointed at the chunk -- otherwise it
	// dangles, and a chunk reused at the same address would be wrongly
	// skipped (benign ABA, but cheap to avoid).
	if(s_tls.dll_one_back == nx)
		s_tls.dll_one_back = nullptr;
#endif
	// (1b) Clear m_owner_id BEFORE the destructor -- see the FS=true
	// batch_return_to_bitmap sibling for the rationale.
	atomicStoreRelaxed(&nx->m_owner_id, 0u);
	// (§group) Only anchors are refcounted, and an anchor is never released
	// here: destruct directly.  Its m_anc reference to our anchor drops in
	// the destructor.
	nx->~PoolAllocator();   // placement-new destructor
	PoolAllocatorBase::bucket_release_chunk(cbase, csz);  // (§34) park warm
}

// (§tl-cap) A slot of `c` just went back to its bitmap from its owner.  The
// pin keeps it: allocate_pooled finds the room.  Any other chunk is released
// once that leaves it empty -- the floor and owner_release permitting: not
// the anchor, not listed for revival -- so its units serve whatever size
// comes next; else it is filed on the fit lists, where a miss of its tier
// looks before taking a new chunk.
template <unsigned int ALIGN, bool FS, bool DUMMY>
void PoolAllocator<ALIGN, FS, DUMMY>::own_after_return(PoolAllocator<ALIGN, DUMMY, DUMMY> *c) noexcept {
	if(c == s_tls.my_chunk) return;
	if((atomicLoadRelaxed(&c->m_flags_packed) & PoolAllocator<ALIGN, DUMMY, DUMMY>::MASK_CNT) == 0
	   && c != s_tls.anchor && owner_release(c)) {
		release_own(c);
		KAME_FLS(spill_release);
		return;
	}
	fit_file(c);
}

// (§tl-cap) The owner's own slots, back to the bitmap: no BIT_Q, no revival
// push -- the owner files or releases the chunk itself.
template <unsigned int ALIGN, bool FS, bool DUMMY>
void PoolAllocator<ALIGN, FS, DUMMY>::owner_return(const CrossDeallocEntry *entries) noexcept {
	this->return_slots(entries, false);
	if constexpr (FS && DUMMY)   // a real FS=true chunk (FS=false ones override)
		PoolAllocator<ALIGN, true, true>::own_after_return(this);
}
template <unsigned int ALIGN, bool DUMMY>
void PoolAllocator<ALIGN, false, DUMMY>::owner_return(const CrossDeallocEntry *entries) noexcept {
	this->return_slots(entries, false);
	if constexpr ( !DUMMY)   // the real FS=false chunks (the DUMMY=false trick)
		PoolAllocator<ALIGN, true, false>::own_after_return(this);
}

KAME_NOINLINE void
PoolAllocatorBase::owner_spill(PoolAllocatorBase *chunk, void *p) noexcept {
	KAME_FLS(spill);
	CrossDeallocEntry e[2] = {{chunk, p}, {nullptr, nullptr}};
	chunk->owner_return(e);
}

// (§tl-cap) A null-terminated list of the thread's slots, in list order --
// runs of one chunk's, since a list fills from few chunks at a time --
// handed back to their chunks a run at a time.
KAME_NOINLINE void
PoolAllocatorBase::tl_return_list(char *head) noexcept {
	constexpr int RUN = 256;
	CrossDeallocEntry run[RUN + 1];
	PoolAllocatorBase *cur = nullptr;
	int n = 0;
	for(char *s = head; s; ) {
		char *next = *reinterpret_cast<char **>(s);
		PoolAllocatorBase *c = chunk_of_slot(s);
		if(c != cur || n == RUN) {
			if(n) {
				run[n] = {nullptr, nullptr};
				cur->owner_return(run);
			}
			cur = c;
			n = 0;
		}
		run[n++] = {c, s};
		s = next;
	}
	if(n) {
		run[n] = {nullptr, nullptr};
		cur->owner_return(run);
	}
}

// (§tl-cap) A bucket's whole list back to the chunks.
static void
tl_return_bucket(KameTlsPage *pg, unsigned b) noexcept {
	char *head = pg->m_slots[b].freelist_head;
	pg->m_slots[b].freelist_head = nullptr;
	if(head)
		PoolAllocatorBase::tl_return_list(head);
}

// (§tl-cap) The list heads tl_reclaim_idle saw last, per bucket.
static ALLOC_TLS char *tls_tl_mark[ALLOC_NUM_BUCKETS];

#ifndef KAME_TL_RECLAIM_SLOTS
#  define KAME_TL_RECLAIM_SLOTS 256
#endif
// (§tl-cap) Before the thread takes a new chunk, some of what its idle
// buckets keep goes back.  A bucket whose list head has not moved since the
// last new chunk had no free and no allocation meanwhile (or a malloc and a
// free of the same block -- returned all the same: that bucket was not using
// what lay below), and its list serves nobody.  The cap bounds the bytes a
// list keeps, not the chunks they hold: freed in a random order, a heap's last
// frees lie on almost every chunk, each keeping a chunk that may be otherwise
// empty -- 400 MiB of 64 B freed in random order, then 400 MiB of 1 KiB, held
// 1009 MiB without this, 627 with it.  At most KAME_TL_RECLAIM_SLOTS slots go per new
// chunk, off the list heads, the rest at the next ones: the return walks
// slots freed long ago, a dependent miss each in a random order, so a whole
// list (once returned at a stroke) could hold one malloc for milliseconds.
// Bounded, it runs on realtime threads too.  One interval: a bucket judged
// idle while still in use loses at most the slots taken, and claims them
// again from the bitmaps.  51 list heads compared per new chunk.
static KAME_NOINLINE void
tl_reclaim_idle() noexcept {
	KameTlsPage *pg = kame_page();
	char **mark = tls_tl_mark;
	unsigned budget = KAME_TL_RECLAIM_SLOTS;
	for(unsigned b = 1; b < (unsigned)ALLOC_NUM_BUCKETS; ++b) {
		char *head = pg->m_slots[b].freelist_head;
		if(head != mark[b] || !head || !budget) {
			mark[b] = head;   // moved since, nothing kept, or no budget left
			continue;
		}
		char *last = head, *rest = *reinterpret_cast<char **>(head);
		unsigned k = 1;
		for(; rest && k < budget; ++k) {
			last = rest;
			rest = *reinterpret_cast<char **>(rest);
		}
		*reinterpret_cast<char **>(last) = nullptr;
		pg->m_slots[b].freelist_head = rest;   // carries its own count
		mark[b] = rest;
		budget -= k;
		KAME_FLS_ADD(idle_returned, k);
		PoolAllocatorBase::tl_return_list(head);
	}
}

// Chunk release is a CAS of the whole `m_flags_packed` word to 0 from exactly
// one pattern (§group; see the BIT_* doc in allocator_prv.h), so the releaser
// is unique and nothing is in flight:
//
//   1. `owner_release(palloc)` — the chunk-full neighbour release in
//      `allocate_chunk_path`, from BIT_OWNED: an empty, unlisted member of
//      the owner's group.  Gated by the `LEAVE_VACANT_CHUNKS_PER_THREAD`
//      floor (`s_tls.dll_len`) so bursty workloads don't thrash
//      release-then-mmap.
//   2. `release_dll_chunks_for_thread()` — thread exit: the same for every
//      empty member in the DLL, then BIT_OWNED|BIT_Q for the empty listed
//      chunks on the own head, then the group is placed or dissolved.
//   3. a holder of an orphaned group (`group_take_head`), from
//      BIT_OWNED|BIT_Q, and whoever dissolves a group (`group_place`),
//      from BIT_OWNED|BIT_A.
// A cross-thread free never releases (`cross_release` is a stub).
template <unsigned int ALIGN, bool FS, bool DUMMY>
bool
PoolAllocator<ALIGN, FS, DUMMY>::owner_release(PoolAllocator *palloc) {
	// Release model:
	//   - Owner thread observes a DLL-neighbour chunk that's empty
	//     (MASK_CNT == 0).
	//   - CAS the word from exactly BIT_OWNED to 0.  Success makes the
	//     owner the unique releaser: the chunk was owned, empty, and no
	//     freer held BIT_Q (§revive: not on the revival stack, no push in
	//     flight -- a freer takes Q only while BIT_OWNED is set and before
	//     clearing its bits, so after this CAS none can start).  Return true
	//     → caller unlinks + releases.
	//   - Failure (a live slot, or a freer holding Q) changes nothing; the
	//     chunk stays an ordinary owned chunk.  Return false.  (The old
	//     atomicFetchAnd(~BIT_OWNED) could leave BIT_OWNED clear on a chunk
	//     that is not on the orphan chain; with BIT_Q in the word the
	//     failure would now be reachable, so the CAS is exact.)
	//
	// Per-thread floor: skip release below LEAVE_VACANT_CHUNKS_PER_THREAD
	// chunks, so bursty workloads don't thrash release-then-mmap.
	// (§revive) `s_tls.dll_len` replaces the O(DLL) count walk.
	if(s_tls.dll_len <= LEAVE_VACANT_CHUNKS_PER_THREAD) return false;

	if( !atomicCompareAndSet(static_cast<uint32_t>(BIT_OWNED), 0u,
	                         &palloc->m_flags_packed))
		return false;
#ifdef GUARDIAN
	void *ppool = palloc->mempool();
	for(unsigned int i = 0; i < palloc->m_chunk_size / sizeof(uint64_t); ++i) {
		if(static_cast<uint64_t *>(ppool)[i] != GUARDIAN) {
			fprintf(stderr, "Memory tainted in %p:64\n",
				&static_cast<uint64_t *>(ppool)[i]);
		}
	}
#endif
	return true;
}

// cross_release: a cross-thread free never releases (§group: every live
// chunk is in a group, BIT_OWNED set, so its MASK_CNT decrement never brings
// the word to 0).  Kept declared in allocator_prv.h for ABI stability across
// template instantiations but defined as a stub here.
template <unsigned int ALIGN, bool FS, bool DUMMY>
bool
PoolAllocator<ALIGN, FS, DUMMY>::cross_release(PoolAllocator * /*palloc*/) {
	// Legacy entry — never used.
	return false;
}

template <unsigned int ALIGN, bool FS, bool DUMMY>
void
PoolAllocator<ALIGN, FS, DUMMY>::release_dll_chunks_for_thread() noexcept {
	// (§group) Hand this thread's group over.  Every chunk stays in the group
	// (BIT_OWNED stays set) except the empty members, which we release; the
	// group then goes onto ROOM or FULL with its location reference, or
	// dissolves if nothing is left in it.  A cross-thread free pushes onto
	// the group's head whoever owns it, so there is nothing to close and no
	// freer to reroute.  tests/tlaplus/RevivalGroup.tla (code cfg: LazyDrain,
	// ExitAnyMember, ExitDrainsHead).
	//
	// `s_tls.dll_head` / `s_tls.dll_tail` / `s_tls.my_chunk` are wiped FIRST so any
	// later TLS dtor that allocates (via `cold_first_access` →
	// `is_allocator_thread_active() == false` → libsystem fallback)
	// cannot route through a chunk we already released.  `next` is read
	// before a chunk is released.
	auto *c = s_tls.dll_head;
	s_tls.dll_head = nullptr;
	s_tls.dll_tail = nullptr;
	s_tls.dll_len = 0;
	s_tls.my_chunk = nullptr;
#if KAME_POOL_ONEBACK_SKIP
	s_tls.dll_one_back = nullptr;  // (§33) all chunks releasing — clear
#endif
	PoolAllocator *rest = s_tls.rv_list;   // still listed; handled after the walk
	s_tls.rv_list = nullptr;
	// (§thread-list) The caller handed our lists back onto these chunks'
	// freelists, which the walk drains.  (§fit) The fit lists go; the walk
	// clears each chunk's place.
	for(auto &rh : s_tls.fit_head) rh = nullptr;
	auto *anchor = s_tls.anchor;
	s_tls.anchor = nullptr;
	while(c) {
		auto *next = c->m_dll_next;
		c->m_dll_prev = nullptr;
		c->m_dll_next = nullptr;
		c->m_fit_prev = c->m_fit_next = nullptr;   // (§fit)
		c->m_fit_cls = -1;
		// Drain this chunk's owner-thread freelists back to the bitmap
		// first.  A parked freelist slot is logically free but still bit-set
		// in m_flags, so MASK_CNT over-counts until we return it; draining
		// first lets the empty check below see the true live count.  No
		// revival (`return_slots(.., false)`): we are the owner, and list the
		// chunk ourselves below.
		{
			CrossDeallocEntry fdrain[2] = {};
			// (§12.3) freelists are compact LOCAL-id indexed
			// (KAME_LOCAL_BUCKETS = 9); walk that range, not 48.
			// (§thread-list) Our lists were handed back onto these
			// freelists first (the exit drain).
			for(int b = 0; b < KAME_LOCAL_BUCKETS; ++b) {
				char *fh = c->m_freelist_head[b];
				c->m_freelist_head[b] = nullptr;
				while(fh) {
					char *fnext = *reinterpret_cast<char **>(fh);
					fdrain[0].chunk = c;
					fdrain[0].slot = fh;
					c->return_slots(fdrain, false);
					fh = fnext;
				}
			}
		}
		// (1b) Clear m_owner_id BEFORE any destructor — see the FS=true
		// batch_return_to_bitmap sibling for the rationale.  Our frees of
		// the group's slots from now on are cross-thread ones.
		atomicStoreRelaxed(&c->m_owner_id, 0u);
		if(c != anchor) {
			if(atomicCompareAndSet(static_cast<uint32_t>(BIT_OWNED), 0u,
			                       &c->m_flags_packed)) {
				// An empty, unlisted member: release it.  Not refcounted (only
				// anchors are); its m_anc reference to our anchor drops in the
				// destructor, and the anchor's self-ref keeps it alive.
				char *cbase = reinterpret_cast<char*>(c) - ALLOC_CHUNK_HEADER;
				size_t csz = c->m_chunk_size;
				c->~PoolAllocator();   // placement-new destructor
				// (§21) madvise the slot pages on thread exit by default
				// (`s_thread_exit_reclaim`, default TRUE) so RSS is returned
				// promptly.  The skip (reclaim_pages=false) was a perf
				// optimisation: MADV_DONTNEED here was ~30 % of bench-style
				// alloc_only runtime (clear_page_erms +
				// free_pages_and_swap_cache), and pages would otherwise be
				// reclaimed by the kernel at process exit or recycled warm by
				// the next claimer.  Workloads that spawn/exit threads rapidly
				// and don't care about steady-state RSS can restore the skip
				// via `kame_pool_set_thread_exit_reclaim(0)`.
				PoolAllocatorBase::exit_release_chunk(cbase, csz);
			}
			else if(atomicLoadRelaxed(&c->m_flags_filled_cnt) < c->m_count
			        && c->rv_take_q()) {
				// A member with room: list it on our head, so whoever adopts
				// the group moves it into theirs.  (A full one stays unlisted
				// until a free gives it room and lists it.)
				c->rv_push();
			}
		}
		c = next;
	}
	// Then the listed chunks -- the rest of our last take and our head --
	// handled as a holder would handle them, except that the others stay in
	// our group: the anchor is unlisted (a listed anchor would keep the group
	// from dissolving), an empty chunk is released (CAS from exactly
	// BIT_OWNED|BIT_Q), and any other is listed again on our head, still
	// holding Q, for whoever adopts the group.  After the walk, so its links
	// are no longer needed and every freelist is drained.  A free racing this
	// may list the anchor again; the group then just goes onto ROOM.
	// RevivalGroup.tla, ExitDrainsHead.
	if(anchor) {
		PoolAllocator *a = static_cast<PoolAllocator *>(anchor);
		auto settle = [a](PoolAllocator *q) noexcept {
			while(q) {
				PoolAllocator *qn = q->m_rv_next;
				if(q == a)
					atomicFetchAnd(&q->m_flags_packed, static_cast<uint32_t>(~BIT_Q));
				else if(atomicCompareAndSet(static_cast<uint32_t>(BIT_OWNED | BIT_Q), 0u,
				                            &q->m_flags_packed)) {
					char *cbase = reinterpret_cast<char *>(q) - ALLOC_CHUNK_HEADER;
					size_t csz = q->m_chunk_size;
					static_cast<PoolAllocator<ALIGN, DUMMY, DUMMY> *>(q)->~PoolAllocator();
					PoolAllocatorBase::exit_release_chunk(cbase, csz);
				}
				else {
					uintptr_t h = a->m_rv_head.load(std::memory_order_relaxed);
					do q->m_rv_next = reinterpret_cast<PoolAllocator *>(h);
					while( !a->m_rv_head.compare_exchange_weak(h, reinterpret_cast<uintptr_t>(q),
					                                            std::memory_order_release,
					                                            std::memory_order_relaxed));
				}
				q = qn;
			}
		};
		settle(rest);
		settle(reinterpret_cast<PoolAllocator *>(
		    a->m_rv_head.exchange(0, std::memory_order_acquire)));
		// The group, with our location reference: dissolved if nothing is
		// left in it (its anchor is then released as thread exit releases
		// chunks, §21), else onto ROOM if its head is non-empty, else FULL.
		group_place(std::move(a->m_owner_self_ref), true);
	}
}
inline void
PoolAllocatorBase::deallocate_chunk(char *chunk_base, size_t chunk_size,
                                    bool reclaim_pages) {
	// Release sequence (multi-unit aware):
	//   1. chunk_header.palloc / size_info = 0 (plain).  palloc == 0 is
	//      the "released" signal a lookup-from-slot reads (foreign
	//      check).  Published by the claim-bit clear (step 4, release).
	//   2. Clear s_back_offset[] for ALL units (plain).
	//   3. madvise the SLOT region only.  The chunk_header's page stays
	//      resident so a concurrent lookup always reads a coherent
	//      palloc, never an madvise-zeroed transient.  Reclaims
	//      physical pages but leaves VA RW.  Gated by `reclaim_pages` —
	//      `false` from the thread-exit path skips it (perf: ~30 % of
	//      bench-style alloc_only time was spent here).
	//   4. Clear the claim bits of ALL units (release).  LAST — this is
	//      what makes the units recyclable: a re-allocator's claim CAS
	//      (acquire) synchronises with this release and so observes the
	//      cleared palloc / s_back_offset before overwriting them.
	//
	// chunk_size determines the unit count (CHUNK_UNITS = chunk_size /
	// ALLOC_MIN_CHUNK_SIZE).  Region size is uniform 32 MiB.
	//
	// (§75) RT gate — the single choke point for free-side page reclaim.
	// All four release paths (`deallocate_cold`, `recycle_release_chunk`,
	// `bucket_release_chunk`, `release_dll_chunks_for_thread`) funnel here,
	// so demoting `reclaim_pages` once covers every one of them.  Only the
	// `madvise` (step 3) is skipped: the header clear, back_offset clear and
	// claim-bit release all still happen, so the chunk is immediately
	// recyclable — its pages simply stay resident (warm) instead of being
	// handed back.  `kame_pool_trim()` returns them later; so does any
	// non-RT thread that releases the same chunk.
	if(reclaim_pages && __builtin_expect(rt_defer_active(), 0)) {
		reclaim_pages = false;
		g_rt_deferred_reclaim.fetch_add(1, std::memory_order_relaxed);
	}
	unsigned int chunk_units =
	    static_cast<unsigned int>(chunk_size >> ALLOC_MIN_CHUNK_SHIFT);
	// (§13.3) Derive the owning region directly from chunk_base — regions
	// are ALLOC_MIN_MMAP_SIZE-aligned, so the former O(N) scan over
	// `s_mmapped_spaces[]` (now retired) is replaced by one mask.  The
	// inner block keeps the original body's indentation.
	{
		{
			{
				RegionMeta *rmeta = region_meta_of(chunk_base);
				// (§15) chunk_base = unit_boundary[base_unit] - K_MAX
				// (shifted forward).  Add K_MAX back to recover the
				// slot-region start, which is unit-aligned and yields
				// the correct base_unit_idx via the mmap-size mask.
				uintptr_t slot_region_start =
				    (uintptr_t)chunk_base + ALLOC_CHUNK_K_MAX;
				unsigned int base_unit_idx = static_cast<unsigned int>(
				    (slot_region_start
				     & ((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u))
				    >> ALLOC_MIN_CHUNK_SHIFT);
				int word = base_unit_idx / UNITS_PER_BITMAP_WORD;
				int base_in_word = base_unit_idx % UNITS_PER_BITMAP_WORD;
				int base_bit = base_in_word;
				std::atomic<BitmapWord> *bm = &rmeta->claim_bitmap[word];
				// Step 1: clear chunk_header.  palloc = 0 is the
				// "released" signal that lookup's foreign-check reads
				// (slow path); size_info = 0 too.  Plain stores — the
				// claim-bit clear at the end (release) publishes them, so
				// a re-claimer's CAS (acquire) observes palloc == 0
				// throughout its build window (no epoch needed).
				*reinterpret_cast<std::uint64_t *>(
				    chunk_base + ALLOC_CHUNK_HEADER_SIZE_INFO_OFFSET) = 0;
				*reinterpret_cast<PoolAllocatorBase **>(
				    chunk_base + ALLOC_CHUNK_HEADER_PALLOC_OFFSET) = nullptr;
				// (1b) The fast path's "released" signal — `m_owner_id` —
				// is cleared by each `deallocate_chunk` caller BEFORE
				// running the placement-new destructor (do it through the
				// LIVE typed object, not a typed pointer to a destructed
				// one — UBSAN's vptr check catches the latter).  Dedicated
				// single-slot chunks have no PoolAllocator at chunk_base +
				// ALLOC_CHUNK_HEADER, so they neither set nor clear it; the
				// dedicated free path is short-circuited by the back_off
				// bit-7 check in `PoolAllocatorBase::deallocate`, never
				// reaching the m_owner_id comparison.
				// Step 2: clear back_offset for ALL units of this chunk.
				for(unsigned u = 0; u < chunk_units; ++u)
					rmeta->back_offset[base_unit_idx + u] = 0;
				// Step 3: madvise reclaims physical pages (slot region only).
				//
				// gated by `reclaim_pages`.  Skipped from
				// `release_dll_chunks_for_thread` (thread-exit) —
				// perf showed `clear_page_erms` +
				// `free_pages_and_swap_cache` were eating ~30 % of
				// bench-style `alloc_only` time (2017 chunks ×
				// ~100 µs each per Linux measurement).  Mid-run
				// release paths (cross-thread last-slot, owner-side
				// empty, allocate-failure cleanup) still reclaim to
				// keep long-running-process RSS in check; thread
				// teardown leaves pages mapped for the next thread
				// (or for process exit, where the kernel reclaims
				// everything in one batch via `exit_mmap`).
				if(reclaim_pages) {
#if defined __WIN32__ || defined WINDOWS || defined _WIN32
					(void)chunk_size;
#else
					// Reclaim only FULLY-OWNED slot pages — never any chunk's
					// header page.
					//
					// §15 places this chunk's ALLOC_CHUNK_K_MAX-byte header in
					// `[chunk_base, chunk_base + K_MAX)` = the 4 KiB *below* its
					// 256 KiB unit boundary; the slot region starts AT the unit
					// boundary (`chunk_base + K_MAX`), which is 256 KiB- (hence
					// page-) aligned.  On a target whose page size > K_MAX
					// (macOS arm64: 16 KiB), the NEXT chunk's header shares the
					// final page of this chunk's slot region, and this chunk's
					// header shares a page with the PREVIOUS chunk's slot tail.
					//
					// The previous `madvise(chunk_base + ALLOC_PAGE_SIZE,
					// chunk_size - ALLOC_PAGE_SIZE, ...)` has page-UNALIGNED
					// ends there; the kernel rounds advice ranges OUTWARD (XNU
					// truncates the start / rounds up the end), so MADV_FREE
					// bled into the adjacent chunk's header page — zeroing a
					// LIVE neighbour's embedded PoolAllocator (vtable +
					// m_flags), which then crashes its next virtual dispatch:
					// `release_dll_chunks_for_thread`'s `c->~PoolAllocator()`
					// (null vtable) or `CrossDeallocBatch::flush`'s
					// `chunk->batch_return_to_bitmap()`.  Only a page reclaim
					// can zero the +K_MAX-resident header object — deallocate
					// itself never touches it — which is why this manifested as
					// an `address=0x0` EXC_BAD_ACCESS at thread/process exit,
					// macOS-only, and only after reclaim-on-exit became the
					// default (cbd0462c).
					//
					// Fix: anchor at the slot-region start (already
					// page-aligned by construction) and round the range INWARD,
					// so it can never cover ANY chunk's header page.  Header
					// pages stay resident — which also keeps the prior
					// "concurrent lookup never reads an madvise-zeroed palloc"
					// guarantee.  On Linux (PAGE == K_MAX == 4 KiB) both ends
					// are already aligned, so the reclaimed range is byte-for-
					// byte identical to before; only macOS changes (it now
					// reclaims this chunk's lower slot pages that the old
					// unaligned start skipped, and leaves the single top page
					// shared with the next header resident).
					uintptr_t slot0 = reinterpret_cast<uintptr_t>(chunk_base)
					                  + ALLOC_CHUNK_K_MAX;
					uintptr_t cend  = reinterpret_cast<uintptr_t>(chunk_base)
					                  + chunk_size;
					uintptr_t ms = (slot0 + (uintptr_t)ALLOC_PAGE_SIZE - 1u)
					               & ~((uintptr_t)ALLOC_PAGE_SIZE - 1u);  // round UP
					uintptr_t me = cend & ~((uintptr_t)ALLOC_PAGE_SIZE - 1u); // round DOWN
					if(me > ms) {
#if defined(__APPLE__)
						// macOS: MADV_FREE — cheap per-page flag flip, fast
						// reuse (kernel zeros lazily on next access).
						madvise(reinterpret_cast<void *>(ms),
						        static_cast<size_t>(me - ms), MADV_FREE);
#else
						// Linux/others: MADV_DONTNEED — eager reclaim.
						// (MADV_FREE regressed reuse-heavy workloads
						// catastrophically: bucket34_repro 33.5 → 0.26 M/s,
						// alloc_stress RSS 9 → 698 MiB — Linux MADV_FREE's
						// LRU lazy-discard list + minor-fault-on-reuse costs
						// exceed the MADV_DONTNEED + zero-fault round-trip.)
						madvise(reinterpret_cast<void *>(ms),
						        static_cast<size_t>(me - ms), MADV_DONTNEED);
#endif
					}
#endif
				}
				else {
					(void)chunk_size;
				}
				// Step 5: clear claim bits for all units (release) — LAST.
				BitmapWord claim_mask = 0;
				for(unsigned u = 0; u < chunk_units; ++u)
					claim_mask |= BitmapWord(1) << (base_bit + u);
				bm->fetch_and(~claim_mask, std::memory_order_release);
				// Step 6: (§13.3) re-flag the region as maybe-having-free
				// space.  A concurrent claim that just cleared the hint
				// re-observes it; a stale set costs one wasted scan that
				// then re-clears it.  (Was a global s_region_has_free bit.)
				rmeta->has_free.store(1, std::memory_order_relaxed);
				return;
			}
		}
	}
}

void
PoolAllocatorBase::exit_release_chunk(char *chunk_base, size_t chunk_size) noexcept {
	deallocate_chunk(chunk_base, chunk_size,
	    /*reclaim_pages=*/s_thread_exit_reclaim.load(std::memory_order_relaxed) != 0);
}

// Diagnostic probe — sum popcount across every region's claim bitmap
// to get the count of currently-live chunks.  Diagnostic only; relaxed
// loads across a possibly-concurrent claim/release race.  Used by tests
// to verify chunk release paths fire (a chunk leak would show as
// monotonic growth across repeated alloc/free cycles).
int
PoolAllocatorBase::count_live_chunks() noexcept {
	// 1-bit encoding — every set bit is a claimed unit.  This counts
	// claimed UNITS, not chunks (a multi-unit chunk contributes
	// CHUNK_UNITS bits), which is sufficient as a leak probe: monotonic
	// growth across repeated alloc/free cycles still signals a leak in
	// the chunk-release path.
	// (§13.3) Walk the push-only region list and sum bits of each
	// region's embedded claim_bitmap.  Subtract bit 0 of word 0 (the
	// per-region metadata reservation) so this returns "units occupied
	// by actual chunks" — preserving the pre-§13.2 leak-probe semantics
	// (monotonic growth = leak).
	int n = 0;
	int total_nodes = s_num_numa_nodes.load(std::memory_order_relaxed);
	if(total_nodes <= 0) total_nodes = 1;
	for(int node = 0; node < total_nodes; ++node)
	for(RegionMeta *rmeta = s_region_dll_heads[node].load(
	        std::memory_order_acquire);
	    rmeta; rmeta = rmeta->dll_next.load(std::memory_order_acquire)) {
		for(int w = 0; w < BITMAP_WORDS_PER_REGION; ++w) {
			BitmapWord v =
			    rmeta->claim_bitmap[w].load(std::memory_order_relaxed);
			if(w == 0) v &= ~BitmapWord(1);  // skip permanent metadata bit
			n += int(count_bits(v));
		}
	}
	return n;
}

// Address → chunk resolution from a (presumed-live) slot pointer.
//
// NO seqlock, NO epoch.  Every caller (lookup_chunk, deallocate,
// size_of) is passed a pointer the application still owns — a LIVE
// slot.  A live slot keeps its bit set in m_flags, which keeps
// m_flags_packed != 0, which is the precondition for EVERY
// chunk-release path.  The chunk therefore cannot be released (let
// alone recycled into a different chunk) while this resolution runs,
// so the reclaim+recycle race cannot occur on this path.  (Protection
// would only matter for a DLL-walk caller holding a chunk POINTER
// without holding any slot in it — and those paths don't go through
// here; they rely on BIT_OWNED gating instead.)  back_off's
// correctness against cross-stride claim races is already secured by
// the post-CAS publish (commit
// d2e2c32b); the embedded-PoolAllocator layout (palloc identity ==
// chunk identity) closes the object-UAF.  So a single relaxed load
// of the back-offset table plus a plain palloc read suffice — the
// pre-WIP cost profile.
static inline PoolAllocatorBase *
resolve_chunk_from_slot(char *mp, size_t /*meta_base unused*/,
                        unsigned int unit_idx,
                        char **out_chunk_base) noexcept {
	// (§13.2) back_offset now lives inside the region (RegionMeta at
	// mp + 0).  `meta_base` is unused — kept in the signature so call
	// sites can keep their existing `ccnt * NUM_ALLOCATORS_IN_SPACE`
	// computation as a no-op until that arithmetic is removed.
	PoolAllocatorBase::RegionMeta *rmeta =
	    PoolAllocatorBase::region_meta(mp);
	unsigned int back_off = rmeta->back_offset[unit_idx] & 0x7Fu;  // mask dedicated bit7
	unsigned int base_idx = unit_idx - back_off;
	// (§15) chunk_base = unit_boundary[base_idx] - K_MAX (chunk's first
	// byte sits K_MAX bytes before its claimed-units' boundary, so the
	// slot region starts unit-aligned at chunk_base + K_MAX).
	char *chunk_base = mp + (size_t)base_idx * (size_t)ALLOC_MIN_CHUNK_SIZE
	                 - (size_t)ALLOC_CHUNK_K_MAX;
	PoolAllocatorBase *palloc =
	    *reinterpret_cast<PoolAllocatorBase * const *>(
	        chunk_base + ALLOC_CHUNK_HEADER_PALLOC_OFFSET);
	// palloc == 0 ⇒ released; <= 1 ⇒ in-creation sentinel or a
	// libsystem-malloc pointer that happens to land in our mmap range
	// (macOS interpose).  Either way: foreign, fall through to free.
	if((uintptr_t)palloc <= (uintptr_t)1u) return nullptr;
	*out_chunk_base = chunk_base;
	return palloc;
}

// Address → chunk lookup.  Two indexed atomic loads via the 2-level
// radix tree (§13) to find `p`'s region in O(1), then resolves the
// owning chunk via the (seqlock-free, live-slot) resolver above.
inline PoolAllocatorBase *
PoolAllocatorBase::lookup_chunk(void *p) noexcept {
	int ccnt = radix_lookup(p);
	if(ccnt < 0) return nullptr;
	// `mp` derived from `p` (region base is 32-MiB-aligned), avoiding
	// an `s_mmapped_spaces[ccnt]` load.  Note: when regions become
	// reclaimable (future §13.2), this fast path would still report
	// non-null for a recently-unmapped region until the radix slot is
	// cleared; the caller already validates via the chunk-header
	// `palloc` read inside `resolve_chunk_from_slot`.
	char *mp = reinterpret_cast<char *>(
	    (uintptr_t)p & ~((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u));
	ptrdiff_t pdiff = static_cast<char *>(p) - mp;
	unsigned int unit_idx = static_cast<unsigned int>(
	    (size_t)pdiff >> ALLOC_MIN_CHUNK_SHIFT);
	char *chunk_base;
	return resolve_chunk_from_slot(
	    mp, (size_t)ccnt * NUM_ALLOCATORS_IN_SPACE,
	    unit_idx, &chunk_base);
}

// LEAN hot path: the ONLY case inlined here is an FS=true owner-free
// (the small fixed-size buckets — e.g. the 64 B bench hot loop).  That
// case is pure pointer arithmetic + an inlined `freelist_push`, so the
// whole function is CALL-FREE: the compiler needs no callee-saved
// registers, and the 5–6×`stp`/`ldp` prologue/epilogue spill that the
// cold function-calls used to force onto every free is gone.  On Linux
// (IE-TLS `mov %fs:`, where the TSD read is already a single cheap
// instruction) the prologue was the dominant remaining 64 B free cost,
// so removing it is the lever there; on macOS it shaves the same spill.
// Every other case (region-cache miss → foreign/large/first-touch,
// FS=false owner-free, owner-mismatch → cross/released/dedicated)
// tail-calls `deallocate_cold` — out-of-line, so its calls never taint
// this frame.
//
// `always_inline`: every caller (free interpose, operator delete and its
// sized/aligned variants, kame_pool_free — all in this TU, all after this
// definition) expands the lean path directly.  Without forcing it the
// compiler's inline heuristic flip-flopped as the function's size changed
// (64 B throughput swung 568–662 Mops/s build-to-build); pinning the
// inline makes the hot free deterministic.  The cold off-ramps stay
// out-of-line (their own `noinline`), so this only duplicates the lean
// ~20-instruction hot path per call site.
KAME_ALWAYS_INLINE void
PoolAllocatorBase::deallocate(void *p) noexcept {
	// (hoist) Read this thread's KameTlsPage ONCE: the region-cache
	// check and the owner-id compare below share it.  `free(NULL)` needs
	// no `!p` pre-filter — `last_region_base` is RADIX_CACHE_EMPTY (~0),
	// unmatchable by base==0, so a null free misses the cache and routes
	// to `deallocate_cold` → radix_lookup_slow(0) → ABSENT → libc no-op.
	// `kame_page_or_null()`, not `kame_page()`: the latter's first-touch
	// call (kame_page_cold) made every free build a frame -- 5 of the
	// ~45 instructions a 16 KiB free runs, and on Apple cores bench_loop
	// is bound by instruction delivery.  A thread with no page yet goes
	// cold, which runs the full kame_page().
	KameTlsPage *pg = kame_page_or_null();
	if(__builtin_expect(pg == nullptr, 0))
		return deallocate_cold(p);
	const uintptr_t up = (uintptr_t)p;
	const uintptr_t region_base = up & ~((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u);
	if(__builtin_expect(region_base != pg->last_region_base, 0)) {
		// Region-cache miss.  A pool pointer refills the cache here and
		// carries on: a heap spread over several regions misses on most
		// frees (larson: 55 % of them with 3 regions), and each one went
		// through deallocate_cold's call, frame and re-derivation (larson
		// +4 % at 4 threads, +6 % at 8 from refilling here).  Only foreign
		// / large pointers go cold.
		if( !radix_pool_region(up))
			return deallocate_cold(p);
		pg->last_region_base = region_base;
	}
	// POOL region.  Resolve the
	// owning chunk by pure arithmetic off the (§13.2) RegionMeta
	// back_offset — no chunk_header (cache-line 0) read, same discipline
	// as the original hot path.
	char *mp = reinterpret_cast<char *>(region_base);
	ptrdiff_t pdiff = static_cast<char *>(p) - mp;
	unsigned int unit_idx =
	    static_cast<unsigned int>((size_t)pdiff >> ALLOC_MIN_CHUNK_SHIFT);
	RegionMeta *rmeta = region_meta(mp);
	unsigned int back_off_raw = rmeta->back_offset[unit_idx];
	unsigned int base_idx = unit_idx - (back_off_raw & 0x7Fu);
	char *chunk_base = mp + (size_t)base_idx * (size_t)ALLOC_MIN_CHUNK_SIZE
	                 - (size_t)ALLOC_CHUNK_K_MAX;
	PoolAllocatorBase *chunk_obj = reinterpret_cast<PoolAllocatorBase *>(
	    chunk_base + ALLOC_CHUNK_HEADER);
	uint32_t page_owner_id = pg->owner_id;
	const uint32_t chunk_owner = chunk_owner_id(chunk_base);
	// Owner-free fast path: a live chunk THIS thread owns.  A released
	// chunk (m_owner_id==0), a foreign / post-teardown thread
	// (page_owner_id==0) and a dedicated chunk (m_owner_id zeroed → never
	// matches a non-zero owner) all FAIL this test and tail-call the cold
	// off-ramp.  BOTH FS=true (single-size, the 64 B hot loop) and
	// FS=false (borrow / full-usable size classes) are handled inline and
	// CALL-FREE — keeping FS=false here too means the 384..2048 B churn
	// pays neither the `bl deallocate_cold` nor cold's full re-derivation
	// of pg/region/chunk_base (which it already has in registers).  Only a
	// garbage local-id (corruption / coincidental owner match on a stray
	// pointer) tail-calls cold, which re-validates via palloc + the vtable
	// owner check.
	// The owner id is read by offset, not through chunk_obj: until it
	// matches, no PoolAllocator object need live there (a dedicated or
	// released chunk).
	if(__builtin_expect(chunk_owner == page_owner_id
	                    && page_owner_id != 0, 1)) {
		if(__builtin_expect(chunk_obj->m_fs_flag != 0, 1)) {  // FS=true — 64 B hot
			// (§thread-list) Onto the thread's list for the chunk's bucket,
			// read from the region's unit_bucket -- see RegionMeta.
			const unsigned bkt = rmeta->unit_bucket[unit_idx];
			assert(bkt == chunk_obj->m_base_bucket);
			return tl_push(pg, bkt, p, chunk_obj,
			               (static_cast<uintptr_t>(bkt) << 4)
			               + (uintptr_t)(KAME_TL_SLOT_COST));
		}
		// FS=false owner free.  Routed to a dedicated noinline helper —
		// NOT inlined here, and NOT folded into the FS=true return above:
		// the original code (and a re-measurement) shows ~5–9 % bench_loop
		// regression on the 64 B FS=true path when the FS=false local-id
		// code shares its function (bigger frame, worse inlining into
		// `operator delete`).  The helper still receives the
		// already-resolved `chunk_base`, so FS=false avoids `deallocate_cold`'s
		// full pg/region/chunk_base re-derivation (≈ the 1 KiB churn win).
		return deallocate_fs_false_owner(chunk_base, p, pg);
	}
	// (§ded-fast) A dedicated chunk (32 KiB – 4 MiB): bit 7 of the back_off
	// byte.  Only this side of the owner compare, so the owner frees above
	// pay nothing for it; its helper puts the chunk on this thread's L1 or
	// hands `p` to deallocate_cold as before.  The byte is READ AGAIN, and
	// the helper derives chunk_base again, rather than holding either across
	// the compare: that took an eighth and ninth register, and Win64 has
	// seven volatile ones, so every free -- the 64 B owner free included --
	// pushed and popped rsi/rdi for them.  The volatile read keeps the
	// compiler from reusing the earlier load.
	// Only a chunk whose m_owner_id is 0 reads the byte: a dedicated one
	// (allocate_dedicated_chunk stamps 0) or a released one.  A cross-thread
	// free into a live chunk -- its owner's id -- goes straight to
	// deallocate_cold as before §ded-fast; with the reload and its branch on
	// that path, the SPSC ring of 64 B blocks lost 9 % at 32 in flight
	// (M5 Ultra).
	if(__builtin_expect(chunk_owner == 0u, 0)
	   && (*reinterpret_cast<volatile const std::uint8_t *>(
	           &rmeta->back_offset[unit_idx]) & 0x80u) != 0u)
		return deallocate_dedicated(p, pg);
	return deallocate_cold(p);  // owner-mismatch / cross / released
}

// FS=false owner-free helper — split out of the lean `deallocate` so the
// FS=true (64 B) hot path stays maximally lean / inlinable.  Reached only
// for a this-thread-owned FS=false chunk; `chunk_base` is already resolved
// by the caller (no re-derivation).  A garbage local-id (corruption /
// coincidental owner match) tail-calls the full cold resolver, which
// re-validates via palloc + the vtable owner check.
// (§thread-list) See allocator_prv.h.  The chunk is found as deallocate
// finds it (region, unit, back offset); the local id as each tier records
// it.  Thread exit only, before the walk that drains these freelists.
PoolAllocatorBase *PoolAllocatorBase::chunk_of_slot(char *s) noexcept {
	const uintptr_t up = reinterpret_cast<uintptr_t>(s);
	char *mp = reinterpret_cast<char *>(up & ~((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u));
	const unsigned unit_idx = static_cast<unsigned>((size_t)(s - mp) >> ALLOC_MIN_CHUNK_SHIFT);
	const unsigned back_off_raw = region_meta(mp)->back_offset[unit_idx];
	const unsigned base_idx = unit_idx - (back_off_raw & 0x7Fu);
	char *chunk_base = mp + (size_t)base_idx * (size_t)ALLOC_MIN_CHUNK_SIZE
	                 - (size_t)ALLOC_CHUNK_K_MAX;
	return reinterpret_cast<PoolAllocatorBase *>(chunk_base + ALLOC_CHUNK_HEADER);
}

void PoolAllocatorBase::tl_return_to_chunk(char *s) noexcept {
	PoolAllocatorBase *ch = chunk_of_slot(s);
	unsigned local = 0;
	if( !ch->m_fs_flag) {
		if(ch->m_sizes) {
			const size_t bit = static_cast<size_t>(s - ch->mempool()) >> ch->m_align_shift;
			local = kBucketLocalId[(ch->m_sizes[bit] & 0xFFu) % ALLOC_NUM_BUCKETS];   // m_sizes holds the bucket
		}
		else
			local = static_cast<unsigned>(*reinterpret_cast<std::uint64_t *>(s - 8)) & 0xFFu;
	}
	if(local >= (unsigned)KAME_LOCAL_BUCKETS) return;   // garbage: leave it (a leak, not a corruption)
	ch->freelist_push(local, s);
}

KAME_NOINLINE KAME_HOT_ALIGN void
PoolAllocatorBase::deallocate_fs_false_owner(char *chunk_base, void *p,
                                             KameTlsPage *pg) noexcept {
	PoolAllocatorBase *chunk_obj = reinterpret_cast<PoolAllocatorBase *>(
	    chunk_base + ALLOC_CHUNK_HEADER);
	// (§thread-list) Each tier pushes onto our list for the slot's bucket.
	if( !chunk_obj->m_sizes) {
		std::uint64_t hdr = *reinterpret_cast<std::uint64_t *>(
		    static_cast<char *>(p) - 8);
		unsigned local  = static_cast<unsigned>(hdr) & 0xFFu;
		unsigned bucket = (static_cast<unsigned>(hdr) >> 16) & 0xFFu;
		if(local >= (unsigned)KAME_LOCAL_BUCKETS)
			return deallocate_cold(p);
		// (§thread-list) Onto our list for the slot's bucket.  `pg` is the
		// caller's page (a live owner's: it matched owner_id != 0), passed
		// in so this stays a leaf -- kame_page() can call out.
		if(__builtin_expect(bucket - 1u >= (unsigned)ALLOC_NUM_BUCKETS - 1u, 0))
			return deallocate_cold(p);
		return tl_push(pg, bucket, p, chunk_obj, (hdr >> 32) + (uintptr_t)(KAME_TL_SLOT_COST));
	}
	// (§page-bucket) The bucket from the region's page table, one load off
	// `p`, not from m_sizes three loads deep (allocator_prv.h); the weight
	// against the list cap is the bucket's slot size, which is the N << shift
	// m_sizes records.
	static_assert(REGION_PAGE_BUCKET_OFFSET >= sizeof(RegionMeta),
	              "the page-bucket table starts past RegionMeta");
	static_assert(REGION_PAGE_BUCKET_OFFSET
	              + ((size_t)ALLOC_MIN_MMAP_SIZE >> REGION_PAGE_BUCKET_SHIFT)
	              <= (size_t)ALLOC_MIN_CHUNK_SIZE - (size_t)ALLOC_CHUNK_K_MAX,
	              "the page-bucket table ends before unit 0's K_MAX tail");
	static_assert(kBucketNewSlot[40] > (1u << REGION_PAGE_BUCKET_SHIFT),
	              "a full-tier slot spans more than a page: one start per page");
	char *mp = reinterpret_cast<char *>(
	    (uintptr_t)p & ~((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u));
	const unsigned bucket = region_page_bucket(mp)[
	    (size_t)(static_cast<char *>(p) - mp) >> REGION_PAGE_BUCKET_SHIFT];
	if(__builtin_expect(bucket - 40u > (unsigned)ALLOC_NUM_BUCKETS - 41u, 0))
		return deallocate_cold(p);
#ifndef NDEBUG
	{
		const size_t bit_index = static_cast<size_t>(
		    static_cast<char *>(p) - chunk_obj->mempool()) >> chunk_obj->m_align_shift;
		const unsigned entry = chunk_obj->m_sizes[bit_index];
		assert(bucket == (entry & 0xFFu));
		assert(tl_slot_bytes(bucket) ==
		       (static_cast<uintptr_t>(entry >> 8) << chunk_obj->m_align_shift));
	}
#endif
	return tl_push(pg, bucket, p, chunk_obj, tl_slot_bytes(bucket));
}

// Forward decl (real declaration with __attribute__((noinline)) sits next to
// the definition further down this TU) so `deallocate_cold` can call it.  The
// foreign-pointer fallback now lives INSIDE `deallocate_cold` (it is void +
// self-contained: a foreign / released pointer is libsystem-freed in place),
// so the lean `deallocate` TAIL-CALLS `deallocate_cold` frame-free — no
// separate wrapper, and no extra hop on the large/cold path (the wrapper hop
// previously cost ~10 % on the 64 KiB–256 KiB free band).
static void libsystem_free_for_pool(void *p) noexcept;

KAME_NOINLINE_COLD void
PoolAllocatorBase::deallocate_cold(void *p) noexcept {
	// COLD off-ramp (split out of `deallocate` so the hot path stays
	// call-free / prologue-free; see the lean `deallocate` just above).
	// This is the original full resolver: it re-derives everything from
	// `p` (region cache may have just been populated by the slow lookup)
	// and handles foreign/large, FS=false owner-free, and every
	// owner-mismatch case (cross-thread / released / dedicated /
	// post-teardown).  Reached on a region-cache MISS, or after the lean
	// path declines (not an FS=true owner-free).
	// `delete nullptr` / `free(NULL)` are well-defined no-ops.  No `!p`
	// pre-filter here: `s_tls_hot.last_region_base` is initialised to (and
	// only ever cleared to) `RADIX_CACHE_EMPTY` (= ~0), which is unmatchable
	// by `base = 0` from `p == NULL`, so a null free routes through
	// `radix_lookup_slow(0)` → ABSENT → caller's `libsystem_free(NULL)`
	// no-op.  Two instructions (`test %rdi,%rdi; je`) shaved off the hot
	// path's prologue.
	// §13: O(1) p -> radix kind via the 2-level radix tree + per-thread
	// 1-entry cache.  kind == 0 (KAME_RADIX_ABSENT) means the pointer
	// is outside every populated region — pass through to libsystem free.
	// kind == 2 (KAME_RADIX_LARGE) is the §19 large-alloc tier — single
	// mmap registered as one radix slot; dispatch to its free helper
	// which CAS-clears the slot then munmap's the region.
	// (hoist) Read this thread's KameTlsPage ONCE for the whole hot path:
	// the radix region-cache check, the owner-id compare below, and the
	// freelist push after an owner match all live in the same page.  The
	// design always intended a single kame_page() (see KameTlsPage doc),
	// but as separate `radix_lookup()` + `kame_page()->owner_id` calls the
	// compiler emitted TWO fast-TSD reads (offset load + mrs + indexed load
	// + guard, twice — confirmed by otool).  Inline radix_lookup's hot
	// region-cache check here against `pg` so the whole free shares one read.
	KameTlsPage *pg = kame_page();
	const uintptr_t up = (uintptr_t)p;
	const uintptr_t region_base = up & ~((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u);
	int kind = __builtin_expect(region_base == pg->last_region_base, 1)
	               ? (int)KAME_RADIX_POOL
	               : radix_lookup_slow(up);
	// Single hot-path branch: the overwhelmingly common case is a POOL
	// pointer (kind == 1).  Fold ABSENT (foreign → libc free) and LARGE
	// (§19 mmap tier) into one cold off-ramp so a normal small/dedicated
	// free pays ONE predicted-not-taken compare, not two (§19 originally
	// added a second `== LARGE` test in series on every free).
	if(__builtin_expect(kind != (int)KAME_RADIX_POOL, 0)) {
		// A LARGE slot can hold a foreign pointer too, past a block shorter
		// than the slot (see large_owns).
		if(kind == (int)KAME_RADIX_ABSENT || !large_owns(p)) {   // foreign → libsystem free
			libsystem_free_for_pool(p);
			return;
		}
		PoolAllocatorBase::deallocate_large_va(p);         // KAME_RADIX_LARGE
		return;
	}
	// `mp` is the region base — already computed as `region_base` for the
	// radix cache check above (region is ALLOC_MIN_MMAP_SIZE-aligned by the
	// §13 alignment requirement), so reuse it (no `s_mmapped_spaces[ccnt]`
	// load, no recompute).
	char *mp = reinterpret_cast<char *>(region_base);
	ptrdiff_t pdiff = static_cast<char *>(p) - mp;
	{
		// `p` is a LIVE slot (the caller's contract: deallocating an
		// already-freed pointer is undefined behaviour).  A live slot
		// keeps its bit set in `m_flags`, which in turn keeps
		// `m_flags_packed != 0` and so prevents any path
		// (owner_release, cross-flush dec-to-zero, thread-exit) from
		// releasing this chunk.  No reclaim+recycle race can therefore
		// race this lookup -- the seqlock validation is unnecessary
		// here.  (The seqlock is meaningful only for DLL-walk paths
		// where a chunk POINTER is held without holding any slot in
		// that chunk; lookup_chunk-from-slot is not such a case.)
		unsigned int unit_idx =
		    static_cast<unsigned int>((size_t)pdiff >> ALLOC_MIN_CHUNK_SHIFT);
		// (§13.2) back_offset lives in `RegionMeta` at `mp + 0`, recovered
		// in O(1) from the mp we already derived.  The former
		// `meta_base = ccnt * NUM_ALLOCATORS_IN_SPACE` multiply is gone.
		RegionMeta *rmeta = region_meta(mp);
		unsigned int back_off_raw = rmeta->back_offset[unit_idx];
		unsigned int base_idx = unit_idx - (back_off_raw & 0x7Fu);
		// (§15) chunk_base = unit_boundary[base_idx] - K_MAX (see
		// resolve_chunk_from_slot for the layout rationale).
		char *chunk_base = mp + (size_t)base_idx * (size_t)ALLOC_MIN_CHUNK_SIZE
		                 - (size_t)ALLOC_CHUNK_K_MAX;
		// Dedicated single-slot large chunk?  bit7 of the (already-loaded)
		// back_off byte flags it — NO chunk_header read added to the hot
		// owner-free path (preserves the (1b) cache-line discipline).
		// Free the whole N-unit chunk (total bytes in chunk_header[32..39]).
		// (§hot-tls) bit-7 (dedicated-chunk flag) check moved BELOW the
		// owner-id compare.  `allocate_dedicated_chunk` zeros the would-be
		// m_owner_id slot in the K_MAX gap (see allocator_prv.h chunk
		// layout diagram), so a dedicated chunk's m_owner_id read always
		// returns 0 — guaranteed not to match any thread's non-zero
		// owner_id, so the chunk falls through to the cold path where the
		// bit-7 check selects the dedicated handler.  Net: TWO INSTRUCTIONS
		// (`test %dl,%dl; js`) gone from the hot-path prologue for the
		// common regular-chunk free.
		// (1b) Owner-free FAST PATH — touches ONLY chunk_obj's cache line
		// (chunk_base + ALLOC_CHUNK_HEADER), NEVER chunk_header (cache
		// line 0, where palloc lives at +8 and size_info at +0).  Under
		// the embed layout the PoolAllocator object sits AT
		// chunk_base + ALLOC_CHUNK_HEADER, so palloc (when live) always
		// equals that address — we reach the object by pure arithmetic
		// and skip the palloc load.  See tests/CHUNK_CLAIM_TLA_NOTES.md
		// §12/§12.1.
		PoolAllocatorBase *chunk_obj = reinterpret_cast<PoolAllocatorBase *>(
		    chunk_base + ALLOC_CHUNK_HEADER);
		// Owner-id compare via `kame_page()->owner_id` — same TLS page
		// as `last_region_base` (already touched at the radix-cache hit
		// above via kame_page()), so the compiler keeps the page pointer
		// in a register and this read is a single load with no second
		// TSD/TLV overhead.  Matches iff THIS thread owns the chunk AND
		// the chunk is live: a released chunk has m_owner_id == 0 (cleared
		// by deallocate_chunk), and a foreign / never-allocated thread
		// has `owner_id == 0` — neither matches a live non-zero owner
		// id.  So this one comparison subsumes the former `palloc <= 1`
		// released/foreign pre-filter for the fast path; palloc is read
		// only on the slow path below (cross-thread / released /
		// foreign / post-teardown).
		// (teardown) The "owner_id == 0 never matches a live owner" reasoning
		// above holds only while the FREEING thread is live.  During this
		// thread's own exit, AllocThreadExitCleanup orphans its chunks
		// (m_owner_id = 0) AND repoints kame_page() at g_teardown_page
		// (owner_id = 0); a later free (e.g. a pthread_key dtor releasing an
		// XThreadLocal buffer) would then match 0 == 0 here, take the fast
		// owner path, and freelist_push WITHOUT decrementing MASK_CNT — the
		// orphaned chunk never reaches MASK_CNT == 0 so it is never released
		// (unbounded thread-exit stranding; see
		// tests/alloc_thread_exit_free_test.cpp).  kame_owner_id() never
		// returns 0, so requiring a non-zero page owner routes every
		// post-teardown free to the cold cross-free path, which decrements
		// MASK_CNT and reclaims correctly.
		uint32_t page_owner_id = pg->owner_id;   // (hoist) reuse the page read at fn entry
		// By offset, not through chunk_obj -- see `deallocate`.
		if(__builtin_expect(chunk_owner_id(chunk_base) == page_owner_id
		                    && page_owner_id != 0, 1)) {
			// (§thread-list) The bucket of the thread's list, from the
			// cache-line-1 hot block:
			//   FS=true        : the chunk serves one bucket, m_base_bucket.
			//   FS=false borrow: the slot prefix at p-8 (slot's own line),
			//                    bits 16..23.
			//   FS=false full  : m_sizes != null (ALIGN>=1024) -> the low
			//                    byte of m_sizes[bit], bit =
			//                    (p - m_mempool) >> m_align_shift.  m_sizes
			//                    sits in this already-loaded hot line, so a
			//                    borrow chunk's `!m_sizes` check is free.
			//
			// FS=true is split out as its own early-return path: keeping
			// the branch separate stops the compiler from emitting the
			// FS=false code on this hottest path (5 % bench_loop
			// regression when folded together).
			if(chunk_obj->m_fs_flag)
				return tl_push(pg, chunk_obj->m_base_bucket, p, chunk_obj,   // (§thread-list)
				               (static_cast<uintptr_t>(chunk_obj->m_base_bucket) << 4)
				               + (uintptr_t)(KAME_TL_SLOT_COST));
			// FS=false owner free -- see deallocate_fs_false_owner.
			if(chunk_obj->m_sizes) {
				size_t bit_index =
				    static_cast<size_t>(static_cast<char *>(p) - chunk_obj->mempool())
				    >> chunk_obj->m_align_shift;
				const unsigned entry = chunk_obj->m_sizes[bit_index];   // (§thread-list)
				const unsigned bucket = entry & 0xFFu;
				if(bucket - 40u > (unsigned)ALLOC_NUM_BUCKETS - 41u)
					goto vtable_dispatch;
				return tl_push(pg, bucket, p, chunk_obj,
				               static_cast<uintptr_t>(entry >> 8) << chunk_obj->m_align_shift);
			} else {
				std::uint64_t hdr = *reinterpret_cast<std::uint64_t *>(
				    static_cast<char *>(p) - 8);
				unsigned local  = static_cast<unsigned>(hdr) & 0xFFu;
				unsigned bucket = (static_cast<unsigned>(hdr) >> 16) & 0xFFu;
				// Defensive: a stray pointer whose owner-id coincidentally
				// matched but whose prefix is garbage — fall to the slow
				// path (which re-validates via palloc + the vtable owner
				// check).
				if(local >= (unsigned)KAME_LOCAL_BUCKETS
				   || bucket - 1u >= (unsigned)ALLOC_NUM_BUCKETS - 1u)
					goto vtable_dispatch;
				return tl_push(pg, bucket, p, chunk_obj,   // (§thread-list)
				               (hdr >> 32) + (uintptr_t)(KAME_TL_SLOT_COST));
			}
		}
		// Owner mismatch.  Either: dedicated chunk (m_owner_id == 0,
		// never matches), or regular chunk being freed cross-thread /
		// released / post-teardown.  Bit-7 of the already-loaded
		// `back_off_raw` flags the dedicated case; check before the
		// vtable dispatch below (which would mis-interpret a dedicated
		// chunk's stale chunk_header.fn).  Defensive `goto vtable_dispatch`
		// jumps from the owner-matched block above skip THIS bit-7 check
		// (they jump to the label directly), which is correct: those gotos
		// fire only when m_owner_id DID match, and m_owner_id never
		// matches for dedicated.
		if(__builtin_expect((back_off_raw & 0x80u) != 0u, 0)) {
			size_t bytes = (size_t)*reinterpret_cast<std::uint64_t *>(
			    chunk_base + ALLOC_CHUNK_HEADER_DEDICATED_SIZE_OFFSET);
			// (§28.5) dedicated_chunk_bytes is now recomputed on demand
			// inside `kame_pool_get_stats` via region+back_offset walk; the
			// hot-path running counter is gone.  (§28.4 sharded counters
			// still collided 2-way at ≥ 128T because LRC_STATS_SHARDS=64.)
			// (§22) Recycle into the per-thread cache, keeping the units
			// CLAIMED and the chunk_header intact for warm reuse (no
			// bitmap clear, no madvise here).  On overflow the cache
			// returns false and we do the real release now.  The unique
			// owner (this thread, or whichever later evicts it) performs
			// the N-bit bitmap-CAS clear inside deallocate_chunk.
			if( !large_recycle_push(chunk_base, bytes, LRC_CHUNK))
				deallocate_chunk(chunk_base, bytes);
			return;
		}
	vtable_dispatch:
		// Cold path: cross-thread / non-owner / released / post-teardown.
		// NOW read palloc (chunk_header[8]) — the only place the fast
		// path's missing cache-line-0 load reappears.  palloc == 0 ⇒
		// released; foreign (libsystem-malloc pointer in our mmap range,
		// macOS Apple Silicon early startup) reads 0 or garbage <= 1 —
		// fall through to libsystem free.  Otherwise dispatch the
		// per-template DeallocateFn at chunk_base + 16, which preserves
		// the adaptive-holding / cross-batch / chunk-release logic in
		// `deallocate_pooled`.
		{
		PoolAllocatorBase *palloc =
		    *reinterpret_cast<PoolAllocatorBase * const *>(
		        chunk_base + ALLOC_CHUNK_HEADER_PALLOC_OFFSET);
		if((uintptr_t)palloc <= (uintptr_t)1u) {   // released / foreign
			libsystem_free_for_pool(p);
			return;
		}
		DeallocateFn fn = *reinterpret_cast<DeallocateFn *>(
		    chunk_base + ALLOC_CHUNK_HEADER_FN_OFFSET);
#ifdef KAME_DEBUG_CHUNK_HEADER
		// Diagnostic check for chunk_header corruption: verify fn
		// doesn't point into the chunk's slot region.  In a healthy
		// build fn is a code address far from chunk_base.  Enable with
		// `-DKAME_DEBUG_CHUNK_HEADER` in the kamepoolalloc build flags.
		{
			uintptr_t fn_addr = (uintptr_t)fn;
			uintptr_t cb      = (uintptr_t)chunk_base;
			// chunk_size is now per-template; read from palloc's
			// runtime field.
			uintptr_t cb_end  = cb + palloc->chunk_size();
			if(fn_addr >= cb && fn_addr < cb_end) {
				fprintf(stderr,
				    "[allocator] CORRUPTION: chunk_base=%p csz=0x%llx "
				    "(CCNT=%d) palloc=%p fn=%p slot=%p\n"
				    "  fn falls inside slot region (offset 0x%llx).\n"
				    "  Header dump (chunk_base + 0..63):\n",
				    chunk_base, (unsigned long long)palloc->chunk_size(), CCNT,
				    palloc, (void *)fn_addr, p,
				    (unsigned long long)(fn_addr - cb));
				for(int i = 0; i < 64; i += 8) {
					fprintf(stderr, "    +%02d: %016llx\n", i,
					    (unsigned long long)*(uint64_t *)(chunk_base + i));
				}
				std::abort();
			}
		}
#endif
		{
			// Capture chunk_size BEFORE fn() in case fn signals release
			// (would `delete palloc` and invalidate palloc->chunk_size()).
			size_t csz = palloc->chunk_size();
			if(fn(palloc, static_cast<char *>(p))) {
				// Current `deallocate_pooled` always returns false.
				// Chunk release happens elsewhere: the owner-side empty
				// release in `release_dll_chunks_for_thread` / `owner_release`
				// (BIT_OWNED clear → deallocate_chunk), and the neighbour
				// release in `allocate_chunk_path`, and (§group) a holder of an
				// orphaned group (group_take_head / group_place).  A
				// cross-thread free never releases, so `batch_return_to_bitmap`
				// performs no release at all now.  Kept as a defensive shim in
				// case a future trampoline opts to release at this site.
				deallocate_chunk(chunk_base, csz);
			}
		}
		return;
		}
	}
	libsystem_free_for_pool(p);  // unreachable (LIVE block returns); defensive foreign-free
}

// `size_of` — read-only sibling of `deallocate`.  Resolves the owning
// chunk via the same seqlock, then dispatches `SizeOfFn` at offset
// `ALLOC_CHUNK_HEADER_SIZEOF_FN_OFFSET` (= 24) and returns the slot size
// in bytes.  Used by `kame_realloc` to size copies.  Returns 0 for any
// pointer not inside our pool (libsystem-malloc'd, null, or released).
inline std::size_t
PoolAllocatorBase::size_of(void *p) {
	if( !p) return 0;
	// §13/§19: O(1) p -> radix kind via the 2-level radix tree.
	int kind = radix_lookup(p);
	if(kind <= (int)KAME_RADIX_ABSENT) return 0;
	if(kind == (int)KAME_RADIX_LARGE) {
		if( !large_owns(p)) return 0;        // foreign, past a shorter block
		// (§19) Usable = the full slot past the meta page.  Returns
		// mmap_size - PAGE (not the user-requested alloc_size), matching
		// malloc_usable_size's libc convention of reporting the actually-
		// usable space — lets realloc-elision in client code grow in
		// place across the slack rounded up to PAGE.
		LargeAllocMeta *m = large_alloc_meta_of(p);
		return m->mmap_size - (std::size_t)ALLOC_PAGE_SIZE;
	}
	char *mp = reinterpret_cast<char *>(
	    (uintptr_t)p & ~((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u));
	ptrdiff_t pdiff = static_cast<char *>(p) - mp;
	unsigned int unit_idx =
	    static_cast<unsigned int>((size_t)pdiff >> ALLOC_MIN_CHUNK_SHIFT);
	char *chunk_base;
	PoolAllocatorBase *palloc = resolve_chunk_from_slot(
	    mp, (size_t)kind * NUM_ALLOCATORS_IN_SPACE, unit_idx, &chunk_base);
	if( !palloc) return 0;
	// Dedicated single-slot large chunk has no SizeOfFn — its size_info
	// is the DEDICATED sentinel; the total byte size lives at [32..39].
	// (§15) Payload starts at chunk_base + K_MAX (the unit boundary) and
	// ends K_MAX before the chunk's last unit boundary (reserved for the
	// next chunk's metadata), so usable payload = total − K_MAX.
	if(static_cast<std::uint32_t>(*reinterpret_cast<std::uint64_t *>(
	       chunk_base + ALLOC_CHUNK_HEADER_SIZE_INFO_OFFSET))
	   == ALLOC_CHUNK_DEDICATED_SIZEINFO) {
		size_t bytes = (size_t)*reinterpret_cast<std::uint64_t *>(
		    chunk_base + ALLOC_CHUNK_HEADER_DEDICATED_SIZE_OFFSET);
		return bytes - (size_t)ALLOC_CHUNK_K_MAX;
	}
	SizeOfFn fn = *reinterpret_cast<SizeOfFn *>(
	    chunk_base + ALLOC_CHUNK_HEADER_SIZEOF_FN_OFFSET);
	return fn(palloc, static_cast<char *>(p));
}
// Runtime N-unit chunk claim — see the header declaration.  The SINGLE
// region-walk + mmap + bitmap-claim site (§74): returns the raw chunk_base
// address (the caller writes the chunk_header).  back_off_flag is OR'd into
// every s_back_offset entry — 0 for the compile-time bucket templates
// (`allocate_chunk<ALLOC>()` calls with chunk_units = ALLOC::CHUNK_UNITS),
// 0x80 to tag a dedicated single-slot large chunk (`allocate_dedicated_chunk`).
char *
PoolAllocatorBase::claim_chunk(unsigned chunk_units,
                               std::uint8_t back_off_flag) noexcept {
	const BitmapWord occ_mask =
	    (chunk_units >= (unsigned)BITS_PER_BITMAP_WORD)
	        ? ~BitmapWord(0)
	        : ((BitmapWord(1) << chunk_units) - BitmapWord(1));
	auto try_claim_in_region = [&](RegionMeta *rmeta) -> char * {
		// (§13.2/§13.3) claim_bitmap + back_offset live in RegionMeta at
		// `region_base + 0`; the region base IS the RegionMeta pointer.
		char *mp = reinterpret_cast<char *>(rmeta);
		for(int word = 0; word < BITMAP_WORDS_PER_REGION; ++word) {
			std::atomic<BitmapWord> *bm = &rmeta->claim_bitmap[word];
			for(;;) {
				BitmapWord v = bm->load(std::memory_order_relaxed);
				int free_pos = -1;
				for(unsigned k = 0;
				    k + chunk_units <= (unsigned)BITS_PER_BITMAP_WORD;
				    k += chunk_units) {
					if(((v >> k) & occ_mask) == 0) { free_pos = (int)k; break; }
				}
				if(free_pos < 0) break;
				BitmapWord newv = v | (occ_mask << free_pos);
				int base_unit_idx = word * UNITS_PER_BITMAP_WORD + free_pos;
				if(bm->compare_exchange_strong(v, newv,
				                               std::memory_order_acquire,
				                               std::memory_order_relaxed)) {
					for(unsigned u = 0; u < chunk_units; ++u)
						rmeta->back_offset[base_unit_idx + (int)u] =
						    (std::uint8_t)u | back_off_flag;
					// (§15) chunk_base = unit_boundary - K_MAX, see
					// allocate_chunk's sibling site for rationale.
					return mp + (size_t)base_unit_idx
					          * (size_t)ALLOC_MIN_CHUNK_SIZE
					     - (size_t)ALLOC_CHUNK_K_MAX;
				}
			}
		}
		return nullptr;
	};
	// (§13.3) Retry loop — see allocate_chunk for the rationale (a fresh
	// region can be swarmed by other threads before our own claim).
	for(;;) {
		// (§14C) Pass 1: walk LOCAL NUMA-node's list first, fall back to
		// other nodes.
		int my_node = numa_node_for_this_thread();
		int total_nodes = s_num_numa_nodes.load(std::memory_order_relaxed);
		if(total_nodes <= 0) total_nodes = 1;
		for(int off = 0; off < total_nodes; ++off) {
			int n = (off == 0) ? my_node : ((my_node + off) % total_nodes);
			for(RegionMeta *rm = s_region_dll_heads[n].load(
			        std::memory_order_acquire);
			    rm; rm = rm->dll_next.load(std::memory_order_acquire)) {
				if( !rm->has_free.load(std::memory_order_relaxed)) continue;
				if(char *addr = try_claim_in_region(rm)) return addr;
				rm->has_free.store(0, std::memory_order_relaxed);
			}
		}
		// Pass 2: mmap a fresh region, then claim in it.
		RegionMeta *rm = mmap_new_region();
		if( !rm) return nullptr;
		if(char *addr = try_claim_in_region(rm)) return addr;
		// Swarmed before our claim — loop back to Pass 1.
	}
}

// (§22) Public forwarder to the protected `deallocate_chunk`, used by the
// large-recycle cache to truly release a recycled dedicated chunk on
// eviction / thread-exit.  reclaim_pages defaults to true (madvise), so a
// cached-then-evicted chunk returns its physical pages exactly as a normal
// dedicated free would.
void
PoolAllocatorBase::recycle_release_chunk(char *chunk_base,
                                         std::size_t chunk_size) noexcept {
	deallocate_chunk(chunk_base, chunk_size);
}

// (§34) Re-stamp back_offset[] for all units of the chunk to carry the
// consumer tier's tag.  See header doc.
void
PoolAllocatorBase::restamp_back_offset(char *chunk_base,
                                       std::size_t chunk_size,
                                       std::uint8_t back_off_flag) noexcept {
	RegionMeta *rmeta = region_meta_of(chunk_base);
	// chunk_base = unit_boundary - K_MAX; +K_MAX recovers the unit-aligned
	// slot-region start, mask to region offset, shift to unit index (same
	// derivation as deallocate_chunk).
	uintptr_t slot_region_start = (uintptr_t)chunk_base + ALLOC_CHUNK_K_MAX;
	unsigned int base_unit_idx = static_cast<unsigned int>(
	    (slot_region_start & ((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u))
	    >> ALLOC_MIN_CHUNK_SHIFT);
	unsigned chunk_units = static_cast<unsigned>(
	    chunk_size >> ALLOC_MIN_CHUNK_SHIFT);
	for(unsigned u = 0; u < chunk_units; ++u)
		rmeta->back_offset[base_unit_idx + u] =
		    static_cast<std::uint8_t>(u) | back_off_flag;
}

// (§34) Bucket-chunk release: park in LRC_CHUNK (units stay claimed, no
// madvise) when possible, else true-release via deallocate_chunk.  See
// header doc for the no-recurse contract.
void
PoolAllocatorBase::bucket_release_chunk(char *chunk_base,
                                        std::size_t chunk_size) noexcept {
	// lrc_block_size(LRC_CHUNK) reads the DEDICATED_SIZE header field, so
	// stamp it before pushing — a bucket chunk doesn't otherwise carry it.
	// Offset 32 lives in the [0,63] chunk-header region, separate from the
	// (already-destructed) PoolAllocator object at chunk_base + 64, so this
	// write is safe.
	*reinterpret_cast<std::uint64_t *>(
	    chunk_base + ALLOC_CHUNK_HEADER_DEDICATED_SIZE_OFFSET) =
	    (std::uint64_t)chunk_size;
	if(large_recycle_push(chunk_base, chunk_size, LRC_CHUNK))
		return;                         // parked warm — units stay claimed
	// Cache full / over cap → real release (bitmap-clear + madvise).
	deallocate_chunk(chunk_base, chunk_size);
}

void *
PoolAllocatorBase::allocate_dedicated_chunk(std::size_t size) noexcept {
	// (§15) Under the forward-shift layout, chunk_base sits K_MAX bytes
	// BEFORE its first claimed unit's boundary; the payload starts at
	// chunk_base + K_MAX = unit_boundary (256 KiB-aligned), mirroring the
	// regular slot region.  The metadata (chunk_header) occupies the K_MAX
	// region before the boundary, and the LAST K_MAX of the final claimed
	// unit is reserved for the NEXT chunk's metadata (exactly as a regular
	// chunk reserves chunk_size - K_MAX for its slots).  So the usable
	// payload of a chunk_units-unit chunk is `chunk_units*256K - K_MAX`,
	// and the units needed for `size` bytes is ceil((size + K_MAX)/256K).
	//
	// PRE-§15 used `size + ALLOC_CHUNK_HEADER` and returned
	// `chunk_base + ALLOC_CHUNK_HEADER` (header at the start of the
	// payload).  Returning `chunk_base + ALLOC_CHUNK_HEADER` under §15
	// hands back a pointer in the PREVIOUS unit, which `deallocate`
	// mis-resolves (its back_offset[unit-1] lookup lands on a neighbouring
	// chunk) — the source of the size > 17400 free-path SEGV.
	size_t total = size + (size_t)ALLOC_CHUNK_K_MAX;
	unsigned chunk_units = (unsigned)((total + (size_t)ALLOC_MIN_CHUNK_SIZE - 1)
	                                  >> ALLOC_MIN_CHUNK_SHIFT);
	if(chunk_units == 0) chunk_units = 1;
	if(chunk_units > (unsigned)ALLOC_MAX_CHUNK_UNITS)
		return nullptr;   // > 4 MiB payload — caller falls to std::malloc
	size_t chunk_size = (size_t)chunk_units * (size_t)ALLOC_MIN_CHUNK_SIZE;
	// (§22) Recycle a warm cached chunk of the same size class first: its
	// units are still claimed and its chunk_header (DEDICATED sentinel +
	// palloc + size) is intact, so we skip claim_chunk AND the page refault
	// entirely and hand back the payload directly.  pop_fit's [need, 2*need]
	// window means the cached chunk's actual size (kept in DEDICATED_SIZE)
	// is ≥ this request — size_of stays truthful via that field.
	if(char *cached = large_recycle_pop(chunk_size, LRC_CHUNK)) {
		// (§ded-fast) A DEDICATED-origin block -- size_info still the
		// DEDICATED sentinel -- is the complete dedicated chunk it was when
		// freed: back_off tagged 0x80, palloc == the chunk, DEDICATED_SIZE
		// its actual size, the owner slot 0.  Nothing below would change it,
		// so hand it back as it is.  The test fails safe: a size_info that
		// lost the sentinel takes the full re-stamp below.
		if(static_cast<std::uint32_t>(*reinterpret_cast<std::uint64_t *>(
		       cached + ALLOC_CHUNK_HEADER_SIZE_INFO_OFFSET))
		   == ALLOC_CHUNK_DEDICATED_SIZEINFO)
			return cached + ALLOC_CHUNK_K_MAX;
		// (§34) The shared LRC_CHUNK slot may now hand back a BUCKET-origin
		// block (units claimed, but back_off tagged plain `u` and the
		// header holding a stale PoolAllocator size_info/palloc instead of
		// the DEDICATED sentinel).  Pre-§34 this path returned `cached +
		// K_MAX` directly, trusting an intact dedicated header — no longer
		// safe.  Re-stamp unconditionally (idempotent for dedicated-origin
		// blocks, corrective for bucket-origin).
		//
		// Use the block's ACTUAL size (from the DEDICATED_SIZE header
		// field, which both tiers keep truthful: dedicated writes it at
		// alloc, bucket at release) rather than the request-derived
		// `chunk_size` — the dedicated fit window is [need, 2*need], so the
		// popped block can be larger than the request, and size_of must
		// stay truthful.  (Read inline: `lrc_block_size` is defined in the
		// anonymous namespace below this point; for LRC_CHUNK it is exactly
		// this field read.)
		std::size_t actual = (std::size_t)*reinterpret_cast<std::uint64_t *>(
		    cached + ALLOC_CHUNK_HEADER_DEDICATED_SIZE_OFFSET);
		restamp_back_offset(cached, actual, /*back_off_flag=*/0x80u);
		*reinterpret_cast<std::uint64_t *>(
		    cached + ALLOC_CHUNK_HEADER_SIZE_INFO_OFFSET) =
		    (std::uint64_t)ALLOC_CHUNK_DEDICATED_SIZEINFO;
		*reinterpret_cast<PoolAllocatorBase **>(
		    cached + ALLOC_CHUNK_HEADER_PALLOC_OFFSET) =
		    reinterpret_cast<PoolAllocatorBase *>(cached);
		*reinterpret_cast<std::uint64_t *>(
		    cached + ALLOC_CHUNK_HEADER_DEDICATED_SIZE_OFFSET) =
		    (std::uint64_t)actual;
		// (§hot-tls) Zero the would-be m_owner_id slot in the K_MAX gap so
		// the deallocate hot path's owner-id compare cannot match (real
		// owner_ids are non-zero).  Lets `deallocate` skip the bit-7 check
		// on the hot path and detect dedicated chunks via the natural
		// owner-id mismatch.  Bucket-origin recycled blocks may carry a
		// stale m_owner_id here; restamp it unconditionally.  By offset:
		// no PoolAllocator object lives in a dedicated chunk.
		set_chunk_owner_id(cached, 0);
		writeBarrier();
		// (§28.5) dedicated_chunk_bytes is now walked on demand; no
		// per-alloc counter to bump here.
		(void)actual;
		return cached + ALLOC_CHUNK_K_MAX;
	}
	// Claim N units, tagging back_off with bit7 so deallocate / size_of
	// detect the dedicated chunk from the already-loaded s_back_offset
	// byte (no chunk_header read on the hot free path — preserves the
	// (1b) cache-line discipline).
	char *chunk_base = claim_chunk(chunk_units, (std::uint8_t)0x80u);
	if( !chunk_base) return nullptr;
	// chunk_header: DEDICATED size_info sentinel + total bytes.  palloc =
	// chunk_base (non-null, > 1) so the foreign-pointer guard treats it as
	// ours; the dedicated free path never dereferences it as a PoolAllocator.
	*reinterpret_cast<std::uint64_t *>(
	    chunk_base + ALLOC_CHUNK_HEADER_SIZE_INFO_OFFSET) =
	    (std::uint64_t)ALLOC_CHUNK_DEDICATED_SIZEINFO;
	*reinterpret_cast<PoolAllocatorBase **>(
	    chunk_base + ALLOC_CHUNK_HEADER_PALLOC_OFFSET) =
	    reinterpret_cast<PoolAllocatorBase *>(chunk_base);
	*reinterpret_cast<std::uint64_t *>(
	    chunk_base + ALLOC_CHUNK_HEADER_DEDICATED_SIZE_OFFSET) =
	    (std::uint64_t)chunk_size;
	// (§hot-tls) Zero the would-be m_owner_id slot in the K_MAX gap so
	// the deallocate hot path's owner-id compare never matches for this
	// chunk.  `claim_chunk` returns mmap-fresh memory (zero-init) on the
	// truly-first claim, but the unit may have been previously held by a
	// bucket chunk that left a non-zero m_owner_id behind.  Stamp it
	// unconditionally — single uint32 store, negligible.  By offset, as
	// above: there is no object here to name the member through.
	set_chunk_owner_id(chunk_base, 0);
	writeBarrier();
	// (§28.5) dedicated_chunk_bytes is now walked on demand; no per-alloc
	// counter to bump here.
	(void)chunk_size;
	// (§15) Payload starts at the unit boundary = chunk_base + K_MAX, so
	// `deallocate` resolves unit_idx = base_unit, back_off = 0, recovering
	// chunk_base via `unit_boundary - K_MAX`.
	return chunk_base + ALLOC_CHUNK_K_MAX;
}

// Forward declarations — `libsystem_malloc_for_pool` and `kame_calloc`
// are defined further down (alongside `libsystem_free_for_pool` /
// `libsystem_realloc_for_pool` and the rest of the libc-fallback set),
// but several earlier fall-through paths (allocate_large_size_or_malloc,
// cold_first_access, new_redirected_large, and our Linux strong-symbol
// `malloc` / `calloc` shims) need to call them.  Same pattern as the
// existing forward decl of `libsystem_free_for_pool` below.
__attribute__((noinline))
static void *libsystem_malloc_for_pool(std::size_t n);
__attribute__((noinline))
static void *kame_calloc(std::size_t n_elem, std::size_t sz);

void* allocate_large_size_or_malloc(size_t size) throw() {
	// Three-tier above-bucket dispatch:
	//
	//   1. size ≤ 4 MiB − K_MAX  →  `allocate_dedicated_chunk` (§15):
	//      a multi-unit chunk inside the existing 32-MiB region pool.
	//      Many such allocs share radix slots / NUMA hints / DLL state
	//      with regular bucket chunks — best locality for moderate-large
	//      sizes.
	//
	//   2. 4 MiB − K_MAX < size, mmap_size ≤ LRC_HI (= 256 MiB)  →  (§19)
	//      `allocate_large_va`: a 32-MiB-aligned mmap per alloc (a single
	//      32-MiB region for ≤ 32 MiB, a multi-region span up to 256 MiB),
	//      registered as a single KAME_RADIX_LARGE radix slot (the head
	//      32-MiB slot for spans), served from the §25/§26/§35 warm recycle
	//      cache.  Returns VA to the OS on free (munmap), unlike pool
	//      regions which are push-only.  Spans are safe in the radix: the
	//      alloc's sole valid user pointer is `base + PAGE`, which always
	//      resolves to the head slot; tail slots are never standalone
	//      `radix_lookup` targets (interior-pointer lookup into one alloc is
	//      UB caller-side), and the OS keeps the whole span mapped so no
	//      other alloc can claim a tail slot's VA.
	//
	//   3. (§27/§35) size so large that mmap_size > LRC_HI (= 256 MiB)  →
	//      ALSO `allocate_large_va` (same multi-region span), but the huge
	//      tier BYPASSES the warm cache (mmap fresh / munmap on free) — see
	//      allocate_large_va for why (the cache index tops out at LRC_HI;
	//      above it every size collapses to one unbounded top slot, so a
	//      cached huge block would over-satisfy smaller huge requests and
	//      pin RSS).
	//
	// libc malloc is reached ONLY if `allocate_large_va` returns nullptr
	// (the mmap itself failed) — no longer the routine path for huge sizes.
	//
	// Reached only when the allocator is active (new_redirected_large
	// gates on g_sys_image_loaded / s_alloc_tls_off before calling us).
	if(size <= (size_t)ALLOC_MAX_CHUNK_SIZE - (size_t)ALLOC_CHUNK_K_MAX) {
		if(void *p = PoolAllocatorBase::allocate_dedicated_chunk(size))
			return p;
	}
	if(void *p = PoolAllocatorBase::allocate_large_va(size))
		return p;
	// Last-resort libsystem fallback.  Use `libsystem_malloc_for_pool`
	// (not `std::malloc`) because our strong-symbol `malloc` override
	// would recurse otherwise — same pattern as libsystem_free_for_pool.
	return libsystem_malloc_for_pool(size);   // reached only if the mmap itself failed
}

// =====================================================================
// Per-thread allocation functor table.  See allocator_prv.h's comment
// above `AllocSlot` for the high-level rationale.  Lives here so the
// table's static initializer can take addresses of the per-bucket
// `bucket_first_access` template instantiations.
// =====================================================================
namespace {

//! Bucket → (ALIGN, FS, SIZE) mapping.  Specialized for buckets 1..16
//! to match the dispatch in the old if-chain `new_redirected` body.
//! `PunType` matches the `s_tls.my_chunk` declaration in the bucket's
//! PoolAllocator instantiation (= `PoolAllocator<ALIGN, DUMMY, DUMMY>`
//! where DUMMY follows from the inheritance for FS=false partial specs).
template <int B> struct BucketTraits;

#define KAME_DECL_BUCKET(B_, ALIGN_, FS_, SIZE_) \
    template<> struct BucketTraits<B_> { \
        static constexpr unsigned int ALIGN = (ALIGN_); \
        static constexpr bool FS = (FS_); \
        static constexpr unsigned int SIZE = (SIZE_); \
        using PoolType = PoolAllocator<ALIGN, FS>; \
        using PunType = PoolAllocator<ALIGN, FS, FS>; \
    }

KAME_DECL_BUCKET( 1, ALLOC_SIZE1,                  true,  ALLOC_SIZE1 );
KAME_DECL_BUCKET( 2, ALLOC_SIZE2,                  true,  ALLOC_SIZE2 );
KAME_DECL_BUCKET( 3, ALLOC_SIZE3,                  true,  ALLOC_SIZE3 );
KAME_DECL_BUCKET( 4, ALLOC_SIZE4,                  true,  ALLOC_SIZE4 );
KAME_DECL_BUCKET( 5, ALLOC_SIZE5,                  true,  ALLOC_SIZE5 );
KAME_DECL_BUCKET( 6, ALLOC_ALIGN1,                false,  ALLOC_SIZE6 );
KAME_DECL_BUCKET( 7, ALLOC_SIZE7,                  true,  ALLOC_SIZE7 );
KAME_DECL_BUCKET( 8, ALLOC_ALIGN1,                false,  ALLOC_SIZE8 );
KAME_DECL_BUCKET( 9, ALLOC_SIZE9,                  true,  ALLOC_SIZE9 );
KAME_DECL_BUCKET(10, ALLOC_ALIGN1,                false,  ALLOC_SIZE10);
KAME_DECL_BUCKET(11, ALLOC_SIZE11,                 true,  ALLOC_SIZE11);
KAME_DECL_BUCKET(12, ALLOC_ALIGN1,                false,  ALLOC_SIZE12);
KAME_DECL_BUCKET(13, ALLOC_SIZE13,                 true,  ALLOC_SIZE13);
KAME_DECL_BUCKET(14, ALLOC_ALIGN1,                false,  ALLOC_SIZE14);
KAME_DECL_BUCKET(15, ALLOC_SIZE15,                 true,  ALLOC_SIZE15);
KAME_DECL_BUCKET(16, ALLOC_ALIGN1,                false,  ALLOC_SIZE16);
// extend the FS=true 16-step ladder to buckets 17..23
// (sizes 272..368).  Each is FS=true with ALIGN = SIZE → zero
// internal frag (one slot per ALIGN-byte region).  Closes the
// 257..368 gap that the earlier change's bucket 17 (slot 384) absorbed at
// up to 32 % frag for the small end.
KAME_DECL_BUCKET(17, ALLOC_SIZE17,                 true,  ALLOC_SIZE17);  // 272
KAME_DECL_BUCKET(18, ALLOC_SIZE18,                 true,  ALLOC_SIZE18);  // 288
KAME_DECL_BUCKET(19, ALLOC_SIZE19,                 true,  ALLOC_SIZE19);  // 304
KAME_DECL_BUCKET(20, ALLOC_SIZE20,                 true,  ALLOC_SIZE20);  // 320
KAME_DECL_BUCKET(21, ALLOC_SIZE21,                 true,  ALLOC_SIZE21);  // 336
KAME_DECL_BUCKET(22, ALLOC_SIZE22,                 true,  ALLOC_SIZE22);  // 352
KAME_DECL_BUCKET(23, ALLOC_SIZE23,                 true,  ALLOC_SIZE23);  // 368

// Buckets 24..47: 4-way
// exponential FS=false ladder.  3 ALIGN stages × 8 (octave/sub) =
// 24 buckets.  The "borrow" header is the universal 8 B at p_user - 8
//.  Bucket `SIZE` is the MAX user_size the bucket serves
// (= slot total - 8); slow_allocate / bucket_first_access pass SIZE
// to allocate_pooled, which computes N = ceil((SIZE+8)/ALIGN).
// Slot total uniformly = (N+1)*ALIGN per an earlier change.

// Stage 1 — ALIGN=64.  Slot totals 384..1088 (= 6..17 × 64).
KAME_DECL_BUCKET(24,  64u, false,   376u);  // octave 8 sub 1 +ALIGN, N=6,  slot= 384
KAME_DECL_BUCKET(25,  64u, false,   440u);  // octave 8 sub 2 +ALIGN, N=7,  slot= 448
KAME_DECL_BUCKET(26,  64u, false,   504u);  // octave 8 sub 3 +ALIGN, N=8,  slot= 512
KAME_DECL_BUCKET(27,  64u, false,   568u);  // octave 9 sub 0 +ALIGN, N=9,  slot= 576
KAME_DECL_BUCKET(28,  64u, false,   696u);  // octave 9 sub 1 +ALIGN, N=11, slot= 704
KAME_DECL_BUCKET(29,  64u, false,   824u);  // octave 9 sub 2 +ALIGN, N=13, slot= 832
KAME_DECL_BUCKET(30,  64u, false,   952u);  // octave 9 sub 3 +ALIGN, N=15, slot= 960
KAME_DECL_BUCKET(31,  64u, false,  1080u);  // octave 10 sub 0 +ALIGN, N=17, slot=1088

// Stage 2 — ALIGN=256.  Slot totals 1536..4352 (= 6..17 × 256).
KAME_DECL_BUCKET(32, 256u, false,  1528u);  // octave 10 sub 1 +ALIGN, N=6,  slot= 1536
KAME_DECL_BUCKET(33, 256u, false,  1784u);  // octave 10 sub 2 +ALIGN, N=7,  slot= 1792
KAME_DECL_BUCKET(34, 256u, false,  2040u);  // octave 10 sub 3 +ALIGN, N=8,  slot= 2048
KAME_DECL_BUCKET(35, 256u, false,  2296u);  // octave 11 sub 0 +ALIGN, N=9,  slot= 2304
KAME_DECL_BUCKET(36, 256u, false,  2808u);  // octave 11 sub 1 +ALIGN, N=11, slot= 2816
KAME_DECL_BUCKET(37, 256u, false,  3320u);  // octave 11 sub 2 +ALIGN, N=13, slot= 3328
KAME_DECL_BUCKET(38, 256u, false,  3832u);  // octave 11 sub 3 +ALIGN, N=15, slot= 3840
KAME_DECL_BUCKET(39, 256u, false,  4344u);  // octave 12 sub 0 +ALIGN, N=17, slot= 4352

// Stage 3 — ALIGN=1024, (§16) FULL-USABLE mode.  No borrow theft: SIZE =
// slot = N × 1024.  allocate_pooled stores {N,local_id} in the chunk's
// m_sizes[] array, so the whole N*1024-byte slot is user-usable.
KAME_DECL_BUCKET(40, 1024u, false,  6144u);  // N=6,  slot= 6144
KAME_DECL_BUCKET(41, 1024u, false,  7168u);  // N=7,  slot= 7168
KAME_DECL_BUCKET(42, 1024u, false,  8192u);  // N=8,  slot= 8192
KAME_DECL_BUCKET(43, 1024u, false,  9216u);  // N=9,  slot= 9216
KAME_DECL_BUCKET(44, 1024u, false, 11264u);  // N=11, slot=11264
KAME_DECL_BUCKET(45, 1024u, false, 13312u);  // N=13, slot=13312
KAME_DECL_BUCKET(46, 1024u, false, 15360u);  // N=15, slot=15360
KAME_DECL_BUCKET(47, 1024u, false, 17408u);  // N=17, slot=17408

// Stage 4 — ALIGN=4096 page-aligned tier, (§16) FULL-USABLE.  Power-of-2
// slot sizes (4K, 8K, 16K, 32K) — every slot is a multiple of every
// common page size (4/16/32/64 KiB), keeping MADV_FREE granularity, TLB
// coverage and THP behaviour clean across platforms.  Full-usable: SIZE =
// slot = N × 4096, the entire slot is user-usable (the m_sizes mode kills
// the 50 % round-up that the borrow scheme caused at power-of-2 sizes).
// Routing (see `bucket_for_size`):
//   - bucket 48 catches 3833..4096   (vs borrow bucket 39 slot 4352)
//   - bucket 50 catches 15361..16384 (vs full bucket 47 slot 17408)
//   - bucket 51 extends the pool from 17408 to 32768 (was libc malloc)
//   - bucket 49 (8192) ties full bucket 42 (8192); plain malloc prefers
//     42 (denser ALIGN=1024 chunks), so 49 is reached only via a future
//     large-alignment posix_memalign/aligned_alloc path.
KAME_DECL_BUCKET(48, 4096u, false,  4096u);  // N=1, slot= 4096
KAME_DECL_BUCKET(49, 4096u, false,  8192u);  // N=2, slot= 8192
KAME_DECL_BUCKET(50, 4096u, false, 16384u);  // N=4, slot=16384
KAME_DECL_BUCKET(51, 4096u, false, 32768u);  // N=8, slot=32768
#undef KAME_DECL_BUCKET

// The tables of allocator_prv.h must say what the templates are.  A
// bucket's kBucketAlign is its template's ALIGN: bucket_for_aligned hands
// its slots out as aligned to it, and the fit classes and kTierLocalBucket
// group the buckets by it.  And each variable-size template's fit classes
// must match its slots, and MAX_N (§max-n-gate) is the largest of them.  On
// ILP32 the table once said 32 and 256 for buckets 8 and 16, which a
// width-dependent ALLOC_ALIGN made ALIGN 128 there: a 256-aligned request of
// up to 248 B got a slot 128 B from the next, and the ALIGN 128 template had
// no fit classes.
template <int B> constexpr bool bucket_tables_match() {
	using BT = BucketTraits<B>;
	if(BT::ALIGN != kBucketAlign[B]) return false;
	if constexpr (BT::FS) return true;
	else return FitSizes<BT::ALIGN>{}.consistent()
	            && PoolAllocator<BT::ALIGN, false>::MAX_N == FitSizes<BT::ALIGN>{}.N[0];
}
template <int... B> constexpr bool all_bucket_tables_match(std::integer_sequence<int, B...>) {
	return (bucket_tables_match<B + 1>() && ...);
}
static_assert(all_bucket_tables_match(std::make_integer_sequence<int, ALLOC_NUM_BUCKETS - 1>{}),
              "kBucketAlign and the fit classes must match the buckets' templates");

//! Miss trampoline for bucket B.  Invoked from the `cold_first_access`
//! switch whenever the thread's list for B (`m_slots[B].freelist_head`)
//! is empty -- not only on the bucket's first access (§thread-list) --
//! with SIZE compile-time-const for the bucket's template.
template <int B>
__attribute__((noinline))
void *bucket_first_access(std::size_t /*size*/) noexcept {
    using BT = BucketTraits<B>;
    using PA = typename BT::PoolType;
    // (§thread-list) Every miss comes here, not only a bucket's first: the
    // thread's list for B is empty.
    return PA::tc_miss(B, BT::SIZE);
}

} // anon namespace

// Cold path entry point used by `new_redirected` when the thread's list
// for the bucket (`m_slots[bucket].freelist_head`) is empty.  Handles
// three states:
//
//   1. Pre-activation (`g_sys_image_loaded == false`): return
//      std::malloc(size), don't claim a chunk.  Retried on every call
//      until activateAllocator() is invoked.
//   2. Post-cleanup (`s_alloc_tls_off == true`): same — return
//      std::malloc(size).  Set by AllocThreadExitCleanup::~dtor on thread
//      exit; later TLS destructors that still allocate land here.
//   3. A miss (the bucket's first access, or any later one -- the list
//      is empty, §thread-list): switch on bucket to invoke the
//      per-bucket `bucket_first_access<B>`, which calls `PA::tc_miss`
//      with SIZE compile-time-const.
//
// `__attribute__((cold))`: clang places this out-of-line so the
// freelist-miss path in `new_redirected` doesn't bloat its branch
// distance budget.  The switch lowers to a jump table on arm64.
__attribute__((cold, noinline))
void *cold_first_access(unsigned bucket, std::size_t size) noexcept {
    if( !g_sys_image_loaded || kame_thread_torn_down())
        return libsystem_malloc_for_pool(size);  // not std::malloc — would recurse under strong-symbol `malloc` override
    switch(bucket) {
        case  0: case  1: return bucket_first_access< 1>(size);
        case  2:          return bucket_first_access< 2>(size);
        case  3:          return bucket_first_access< 3>(size);
        case  4:          return bucket_first_access< 4>(size);
        case  5:          return bucket_first_access< 5>(size);
        case  6:          return bucket_first_access< 6>(size);
        case  7:          return bucket_first_access< 7>(size);
        case  8:          return bucket_first_access< 8>(size);
        case  9:          return bucket_first_access< 9>(size);
        case 10:          return bucket_first_access<10>(size);
        case 11:          return bucket_first_access<11>(size);
        case 12:          return bucket_first_access<12>(size);
        case 13:          return bucket_first_access<13>(size);
        case 14:          return bucket_first_access<14>(size);
        case 15:          return bucket_first_access<15>(size);
        case 16:          return bucket_first_access<16>(size);
        case 17:          return bucket_first_access<17>(size);
        case 18:          return bucket_first_access<18>(size);
        case 19:          return bucket_first_access<19>(size);
        case 20:          return bucket_first_access<20>(size);
        case 21:          return bucket_first_access<21>(size);
        case 22:          return bucket_first_access<22>(size);
        case 23:          return bucket_first_access<23>(size);
        case 24:          return bucket_first_access<24>(size);
        case 25:          return bucket_first_access<25>(size);
        case 26:          return bucket_first_access<26>(size);
        case 27:          return bucket_first_access<27>(size);
        case 28:          return bucket_first_access<28>(size);
        case 29:          return bucket_first_access<29>(size);
        case 30:          return bucket_first_access<30>(size);
        case 31:          return bucket_first_access<31>(size);
        case 32:          return bucket_first_access<32>(size);
        case 33:          return bucket_first_access<33>(size);
        case 34:          return bucket_first_access<34>(size);
        case 35:          return bucket_first_access<35>(size);
        case 36:          return bucket_first_access<36>(size);
        case 37:          return bucket_first_access<37>(size);
        case 38:          return bucket_first_access<38>(size);
        case 39:          return bucket_first_access<39>(size);
        case 40:          return bucket_first_access<40>(size);
        case 41:          return bucket_first_access<41>(size);
        case 42:          return bucket_first_access<42>(size);
        case 43:          return bucket_first_access<43>(size);
        case 44:          return bucket_first_access<44>(size);
        case 45:          return bucket_first_access<45>(size);
        case 46:          return bucket_first_access<46>(size);
        case 47:          return bucket_first_access<47>(size);
        case 48:          return bucket_first_access<48>(size);
        case 49:          return bucket_first_access<49>(size);
        case 50:          return bucket_first_access<50>(size);
        case 51:          return bucket_first_access<51>(size);
    }
    return libsystem_malloc_for_pool(size);  // unreachable
}

// (§hot-tls) KameTlsPage — unified per-thread hot TLS page.
// Replaces the retired `g_thread_slots[]` (defunct since §12.3) and
// `g_thread_freelist_ptr[]` with a single struct accessed via one
// fast-TSD read (macOS) or one IE TLS reference (Linux).
//
// `g_tls_page` is:
//   macOS: ALLOC_TLS (global-dynamic) — too large for the IE surplus
//          budget (432 B > ~128 B typical slack); the address is cached
//          in the IE pointer `tls_page_ie` by kame_tls_init_fast and
//          kame_page_cold (paid once per thread on first alloc).
//   Linux: ALLOC_TLS_IE (initial-exec) — inlines to mov %fs:offset for
//          each field access, identically to the old per-variable IE TLS.
//
// `g_tls_page.last_region_base` is initialised to RADIX_CACHE_EMPTY (all-ones).
// `g_tls_page.owner_id` defaults to 0 (unassigned).
// `g_tls_page.m_slots[]` defaults to all-zeros (empty lists).
#if KAME_FAST_TSD
ALLOC_TLS    KameTlsPage  g_tls_page  = {RADIX_CACHE_EMPTY, 0, /*torn_down=*/0, {}, nullptr, 0};
ALLOC_TLS_IE KameTlsPage *tls_page_ie = nullptr;
#else
ALLOC_TLS_IE KameTlsPage  g_tls_page  = {RADIX_CACHE_EMPTY, 0, /*torn_down=*/0, {}, nullptr, 0};
#endif

// (§hot-tls teardown sentinel) NOT thread-local: one process-global page,
// never freed, owner_id == 0.  See allocator_prv.h for the two-role rationale.
// owner_id 0 guarantees the hot owner-check never matches it; `torn_down` is SET
// statically so `kame_thread_torn_down()` reports torn-down through this page as
// well as through a real page whose cleanup has run.
KameTlsPage g_teardown_page = {RADIX_CACHE_EMPTY, 0, /*torn_down=*/1, {}, nullptr, 0};

// Cold off-ramp for the lean freelist-pop entries (`new_redirected` and
// `new_redirected_large`; declared in allocator_prv.h): an empty owner
// freelist (re-resolve the chunk and slow_allocate via its vtable), a
// not-yet-activated bucket (first access / post-cleanup), or a
// first-touch thread (kame_page_or_null() bailed — the kame_page() call
// below runs the full TSD cold-init).  `bucket` is pre-computed by the
// lean caller and may be any bucketed class (small formula range or the
// 369..32768 LUT range).  KAME_NOINLINE so the lean callers TAIL-CALL it —
// keeping their freelist-pop hot paths frame-free.
KAME_NOINLINE
void *new_redirected_cold(unsigned int bucket, std::size_t size) {
	KameTlsPage *pg = kame_page();
	if(char *head = pg->m_slots[bucket].freelist_head) {
		pg->m_slots[bucket].freelist_head = *reinterpret_cast<char **>(head);
		return head;
	}
	return cold_first_access(bucket, size);   // (§thread-list) a miss
}

// Cold tail for `new_redirected_large`: sizes above the bucketed pool
// ceiling (> 32 KiB) — activation gate + dedicated/large_va/libc routing.
// Out-of-line so the lean entry below tail-calls it.
KAME_NOINLINE_COLD
static void *new_redirected_large_tail(std::size_t size) noexcept {
    if( !g_sys_image_loaded || kame_thread_torn_down())
        return libsystem_malloc_for_pool(size);
    return allocate_large_size_or_malloc(size);
}

// Out-of-line FS=false-and-up dispatch.  Sizes > 368 B fall here from
// `new_redirected`.  LEAN body: the whole bucketed range (369..32768)
// resolves via bucket_for_size (formula / one LUT byte — no ladder call
// since the 32 KiB LUT extension) and pops the per-thread freelist.  Every
// off-ramp is a TAIL-CALL and the page read is the no-cold-init
// `kame_page_or_null()`, so the hit path is CALL-FREE — no callee-saved
// spill, no frame (the former body shared a 2×stp frame with its
// slow_allocate/cold_first_access calls on every steady-state hit).
//   • > 32768                  → new_redirected_large_tail (gate + large_va)
//   • first touch / slot empty → new_redirected_cold(bucket, size), which
//     runs the full kame_page() init, the activation-gated
//     cold_first_access, or the chunk-vtable slow_allocate.
void *new_redirected_large(std::size_t size) noexcept {
    // (§ded-fast) Above the buckets: the dedicated tier's L1 pop, whose miss
    // (and every size above that tier) tail-calls new_redirected_large_tail.
    if(__builtin_expect(size > ALLOC_MAX_BUCKETED_SIZE, 0))
        return new_redirected_dedicated(size);
    // (§hot-tls) Mirror new_redirected's fast path: pop the thread's list
    // for the bucket, `m_slots[bucket].freelist_head` (§thread-list) --
    // each free slot's first word links the next.
    unsigned int bucket = bucket_for_size(size);
    KameTlsPage *pg = kame_page_or_null();
    if(__builtin_expect(pg != nullptr, 1)) {
if(char *head = pg->m_slots[bucket].freelist_head) {
        	pg->m_slots[bucket].freelist_head = *reinterpret_cast<char **>(head);
        	return head;
        }
    }
    return new_redirected_cold(bucket, size);
}

// (§17) Aligned-allocation entry point — pool-or-libc dispatch on
// (alignment, size).  alignment is power-of-two, > ALLOC_ALIGNMENT.
//
// Routing:
//   1. bucket_for_aligned(A, S) finds the smallest pool bucket with
//      ALIGN ≥ A (A divides ALIGN) and usable ≥ S.  Hit → allocate via the
//      bucket's freelist-or-slow_allocate path (same as new_redirected_large
//      for that bucket), and the returned slot is ALIGN-aligned (hence
//      A-aligned because A divides ALIGN).
//   2. No bucket fits but A ≤ ALLOC_MIN_CHUNK_SIZE (256 KiB) and S fits in
//      a multi-unit chunk: route to allocate_dedicated_chunk.  Its payload
//      starts at a 256 KiB unit boundary (§15), which is A-aligned for
//      every A up to 256 KiB.
//   3. Otherwise → libc posix_memalign.
//
// Pre-activation / post-teardown: like new_redirected, fall through to
// posix_memalign so TLS dtor-time allocs etc. stay safe.
void *new_redirected_aligned(std::size_t alignment, std::size_t size) noexcept {
    // bucket_for_aligned returns ALLOC_NUM_BUCKETS when no bucket fits.
    unsigned int bucket = bucket_for_aligned(alignment, size);
    if(bucket < (unsigned)ALLOC_NUM_BUCKETS &&
       g_sys_image_loaded && !kame_thread_torn_down()) {
        // Pool bucket path — mirrors new_redirected_large's freelist /
        // slow_allocate / cold_first_access cascade via KameTlsPage.
        KameTlsPage *pg = kame_page();
        if(char *head = pg->m_slots[bucket].freelist_head) {
        	pg->m_slots[bucket].freelist_head = *reinterpret_cast<char **>(head);
        	return head;
        }
        return cold_first_access(bucket, size);
    }
    // Pool can't serve this combo via a bucket (alignment > 4096, or size
    // too big for any matching bucket, or pre-activate / post-teardown).
    // Try the next step — a dedicated chunk — for alignment up to 256 KiB.
    if(g_sys_image_loaded && !kame_thread_torn_down() &&
       alignment <= (std::size_t)ALLOC_MIN_CHUNK_SIZE &&
       size <= (std::size_t)ALLOC_MAX_CHUNK_SIZE - (std::size_t)ALLOC_CHUNK_K_MAX) {
        // Dedicated-chunk path — §15 payload starts at a 256 KiB unit
        // boundary, satisfying any alignment up to 256 KiB.
        if(void *p = PoolAllocatorBase::allocate_dedicated_chunk(size))
            return p;
    }
    // Note: the large_va tier (4 MiB–32 MiB) and huge tier (> 32 MiB)
    // are NOT a useful next step for aligned alloc, even though every
    // large_va mmap *base* is 32 MiB-aligned.  Reason: `allocate_large_va`
    // returns `base + ALLOC_PAGE_SIZE` to the user — the first page of
    // every large_va block holds the in-band `LargeAllocMeta`.  The
    // exposed user pointer is therefore only PAGE-aligned, not 32 MiB-
    // aligned, so escalating here gives no alignment benefit beyond what
    // the bucket tier (ALIGN=4096) already provides.  Achieving 32 MiB
    // alignment on the user pointer would require moving LargeAllocMeta
    // to the tail and adjusting deallocate_large_va / radix lookup /
    // recycle cache — a non-trivial refactor that we defer until a
    // workload actually needs alignment > 256 KiB + pool management.
    //
    // Fall back to libc posix_memalign — handles alignment > 256 KiB
    // (the dedicated chunk's ceiling) and huge sizes the pool can't
    // serve.  Windows returns null here — `kame_pool_free` has no way to
    // pair with `_aligned_free` without per-pointer tagging, so we
    // surface that as `errno = ENOMEM` to the caller.  Use the
    // platform-native `_aligned_malloc` / `_aligned_free` directly for
    // those rare cases on Windows.
#if defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
    (void)alignment;
    (void)size;
    return nullptr;
#else
    void *p = nullptr;
#  if defined(__linux__)
    // On Linux we now emit a strong-symbol `posix_memalign` (routes to the
    // pool) — calling the plain name here would recurse
    // posix_memalign -> kame_pool_posix_memalign -> new_redirected_aligned
    // -> here -> ... forever.  Resolve the REAL libc entry via RTLD_NEXT.
    // (This huge / >256 KiB-aligned fallback is essentially unreached by
    // normal workloads — the bucket and dedicated-chunk tiers above cover
    // every alignment up to 256 KiB and every poolable size.)
    using pma_t = int (*)(void **, std::size_t, std::size_t);
    static pma_t real_pma =
        reinterpret_cast<pma_t>(dlsym(RTLD_NEXT, "posix_memalign"));
    if( !real_pma || real_pma(&p, alignment, size) != 0)
        return nullptr;
#  elif defined(__APPLE__)
    // The dylib interposes `posix_memalign` too (FULL block), so go
    // through the zone API, as `libsystem_malloc_for_pool` does.
    p = malloc_zone_memalign(malloc_default_zone(), alignment, size);
    if( !p)
        return nullptr;
#  else
    if(posix_memalign(&p, alignment, size) != 0)
        return nullptr;
#  endif
    return p;
#endif
}

// Forward non-pool pointers to the *actual* libsystem free, bypassing
// the `free` symbol — which our `__DATA,__interpose` redirects back to
// `kame_free`, causing infinite recursion.
//
// Why `dlsym(RTLD_NEXT, "free")` does NOT work: dyld applies interposing
// at *bind time*, so `dlsym` returns the bound (interposed) symbol
// address — i.e. `&kame_free` itself.  Verified empirically: on first
// dealloc, dlsym hands back our own replacement and `orig(p)` recurses
// straight into `kame_free` → infinite loop during libdispatch_init's
// `NXCreateHashTable` → free, observed via lldb backtrace.
//
// macOS fix: use the zone API directly.  `malloc_zone_from_ptr(p)`
// returns the zone that owns `p` (or NULL if `p` was not allocated by
// libsystem_malloc); `malloc_zone_free(zone, p)` calls the zone's free
// vtable entry, skipping the top-level `free()` symbol entirely.  This
// mirrors what libsystem_malloc's own `free()` implementation does
// (`free(p) = malloc_zone_free(malloc_zone_from_ptr(p), p)`), so
// behaviour is identical from libsystem's perspective.
//
// Linux/Windows: `dlsym(RTLD_NEXT, "free")` works (no `__interpose`
// section equivalent — our strong-symbol `free` shadows but doesn't
// retarget all images), but for symmetry and to avoid pulling in
// `<dlfcn.h>` we use `__libc_free` directly on glibc — it's a stable
// public ABI symbol exposed for malloc-replacement libraries.
//
// IMPORTANT: do NOT call `std::free()` / `::free()` here — those names
// resolve via the dylib's own export table, which the strong-symbol
// `free` shim defined below shadows.  Calling `free()` from this dylib
// recurses straight back into `kame_free`, producing an infinite tight
// loop (under -O3 + noinline the inner call is tail-jumped, so no stack
// overflow ever fires — the process just hangs).
__attribute__((noinline))
static void libsystem_free_for_pool(void *p) noexcept;

// KAME_ALWAYS_INLINE: only a wrapper around the always-inline lean
// `deallocate`, but left to the inliner it stops being expanded into
// kame_pool_free / operator delete once that body grows a few instructions
// -- every free then pays a branch to one shared out-of-line copy (seen as
// -8..-16 % on bench_loop_pool / fifo:13 when §fl-avail added four).
KAME_ALWAYS_INLINE void deallocate_pooled_or_free(void* p) throw() {
	// `PoolAllocatorBase::deallocate(p)` is safe to call pre-
	// `activateAllocator()`.  `deallocate_<0, ALLOC_MIN_CHUNK_SIZE>`
	// loads `s_mmapped_spaces[0]` which is zero-initialised (so
	// `nullptr` pre-activation); the subsequent
	// `(pdiff >= 0 && pdiff < CHUNK_SIZE * NUM_ALLOCATORS_IN_SPACE)`
	// range check trivially fails for any real pointer against a
	// `nullptr` base, the recursion through higher levels likewise
	// fails, and the call returns `false`.  We then drop to
	// `libsystem_free_for_pool(p)` — same outcome as an explicit
	// `!g_sys_image_loaded` early-out, which previously guarded this
	// path but was redundant.
	// `deallocate` is now void + self-contained: a foreign pointer is
	// libsystem-freed inside `deallocate_cold`, so there is no caller-side
	// fallback (and the tail-call keeps the hot path frame-free).
	PoolAllocatorBase::deallocate(p);
}

#if defined(__linux__) && defined(__GLIBC__)
// glibc internal entry point — same address as libc's `free` but with
// a name our strong-symbol `free` shim does not shadow.  Declared with
// the same signature as `free` so the call is ABI-compatible.
extern "C" void __libc_free(void *) noexcept;
#endif

static void libsystem_free_for_pool(void *p) noexcept {
#if defined(__APPLE__)
	// Zone-API direct dispatch — skips the interposed `free` symbol.
	// `malloc_zone_from_ptr` may return NULL for pointers libsystem
	// doesn't recognise (e.g. mmap'd memory we hand back via munmap
	// elsewhere); in that case there's nothing to free at this layer.
	if(malloc_zone_t *zone = malloc_zone_from_ptr(p))
		malloc_zone_free(zone, p);
#elif defined(__linux__) && defined(__GLIBC__)
	// Bypass our strong-symbol `free` shim — `__libc_free` is the real
	// libc free under a name we don't override.  Without this the
	// `std::free` / `::free` lookup re-binds to `kame_free` and we
	// recurse forever (the call ends up tail-jumping under -O3).
	__libc_free(p);
#elif defined(__linux__)
	// Non-glibc Linux (musl): there is no `__libc_free` alias, so resolve
	// the real libc `free` once via dlsym(RTLD_NEXT, ...) — the same
	// mechanism `malloc_usable_size` (below) uses, and which the comment
	// there documents as safe on Linux (ELF has no dyld-style bind-time
	// interposing).  Without this bypass the old `std::free` fallback
	// re-bound to our own strong-symbol `free` and tail-recursed forever
	// under -O3 — the Alpine/musl CI hang (job ran to the 6 h timeout).
	// dlsym's own (tiny) allocations are served by the pool, not libc, so
	// resolving here does not recurse.
	using free_fn_t = void (*)(void *);
	static free_fn_t s_libc_free =
	    reinterpret_cast<free_fn_t>(dlsym(RTLD_NEXT, "free"));
	if(s_libc_free) s_libc_free(p);   // unresolved (never): leak, don't recurse
#else
	// Windows / other.
#if defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
	// Windows: the genuine UCRT free resolved by kame_resolve_real_crt —
	// NOT std::free, which the IAT redirect has repointed back into the
	// pool dispatcher (would recurse).  Falls back to std::free only in
	// the pre-install window, when nothing is patched yet.
	if(g_real_free) { g_real_free(p); return; }
#endif
	std::free(p);
#endif
}

// Pool-aware `free()` replacement.  Any call site that resolves
// `free` — whether from KAME code, libc++, libsystem (during thread
// teardown), or a libcxx-thread-exit destruction inlined under LTO
// — first checks if `p` belongs to our pool and routes through
// `PoolAllocatorBase::deallocate` if so; otherwise hands off to the
// real libsystem `free` via `libsystem_free_for_pool`.
//
// Motivation: under aggressive LTO + clang on macOS, some
// thread-local destruction paths (notably `_pthread_tsd_cleanup`'s
// per-key destructor invocations) end up calling `free(p)` directly
// on memory we originally returned via `::operator new` (overridden
// to come from our pool).  The resulting
// `___BUG_IN_CLIENT_OF_LIBMALLOC_POINTER_BEING_FREED_WAS_NOT_ALLOCATED`
// abort fires at thread exit.
//
// === macOS: DYLD_INTERPOSE from this dylib ===
//
// We rely on dyld processing the `__DATA,__interpose` section of
// this dylib at load time, redirecting every `free` import — across
// all dylibs (libc++, libsystem_pthread, etc.) — to `kame_free`.
// This is the same mechanism mimalloc uses.  Note dyld *only*
// processes interpose sections from `MH_DYLIB` images, not the main
// executable — which is why `kamepoolalloc` is factored out as a
// shared library.
//
// === Linux / Windows: strong-symbol `free` ===
//
// On non-Darwin we expose `kame_free` as the strong symbol `free`
// from this dylib.  Anything that links against us and resolves
// `free` via our dylib gets the pool-aware version.  Calls from
// other shared libraries that bound to libc's `free` at their own
// link time are not intercepted — equivalent to LD_PRELOAD-style
// interposing, which requires runtime cooperation.
//
// Inverse direction (libsystem/libc-malloc'd pointer reaching this
// override): `PoolAllocatorBase::deallocate(p)` returns `false` for
// any pointer outside our mmap regions and we fall through to
// libsystem free.  Safe.
__attribute__((noinline)) KAME_HOT_ALIGN
static void kame_free(void *p) noexcept {
	// `PoolAllocatorBase::deallocate(p)` is itself pre-activation-safe:
	// it early-returns false on null `p`, and the CCNT=0 lookup against
	// `s_mmapped_spaces[0] == nullptr` (zero-initialised pre-pool-use)
	// trivially fails its range check.  No outer `g_sys_image_loaded`
	// guard needed — the natural state of `s_mmapped_spaces[]` covers
	// the same fast-out.  `deallocate` is void + self-contained (a foreign
	// pointer is libsystem-freed inside it), so no caller-side fallback.
	PoolAllocatorBase::deallocate(p);
}

// Shared body for the C `malloc` strong-symbol interpose and the
// `kame_pool_malloc` C-API entry — single source of truth for the
// pool-or-ENOMEM logic.  `new_redirected` self-gates for pre-activation /
// post-teardown via the empty `m_slots[bucket]` list (its miss reaches
// `cold_first_access`, which checks both), so no
// `!g_sys_image_loaded || kame_thread_torn_down()` pre-filter is needed here (same
// as `operator new`).  `always_inline` so BOTH callers expand it directly:
// the hot `malloc` keeps its inlined freelist pop with NO extra call/PLT
// hop, while the source carries one copy.
// Cold continuation for `kame_malloc_impl`: the full size dispatch PLUS
// the C-malloc ENOMEM contract.  Folding the `errno` assignment in HERE —
// instead of null-checking in the caller — is what lets the lean malloc
// below tail-call on every miss: with no post-call work the hot path
// needs no frame at all (the VTune Zen 2 audit measured the former
// null-check + errno shape as a `push %rax`/`pop` pair plus a call that
// stayed on the hot side — ~2-3 of the ~10 glue insns/pair behind the
// 64 B gap vs mimalloc).
KAME_NOINLINE static void *kame_malloc_cold(std::size_t n) noexcept {
	// (§ded-fast) Above the buckets kame_malloc_slow has already probed the
	// dedicated tier's L1, so go past new_redirected_large's second probe.
	void *p = (n > (std::size_t)ALLOC_MAX_BUCKETED_SIZE)
	              ? new_redirected_large_tail(n)
	          : (n > (std::size_t)ALLOC_SIZE23)
	              ? new_redirected_large(n)
	              : new_redirected_cold(
	                    static_cast<unsigned int>((n + 15u) >> 4), n);
	if(__builtin_expect(p == nullptr, 0))
		errno = ENOMEM;
	return p;
}
// The bucketed sizes above ALLOC_SIZE23 (369..32768) still pop a freelist
// on every steady-state hit; that pop stays here, a leaf, and everything
// else tail-calls the cold continuation.  With the errno store after
// new_redirected_large in one function, its call kept a frame on the hit
// too -- 3 of the instructions a 1 KiB / 16 KiB malloc runs.
// (§ded-fast) The dedicated tier above them (32 KiB – 4 MiB) tail-calls its
// own L1 pop, kame_malloc_dedicated, whose miss comes back to the cold
// continuation; a jump target changed, not an instruction added, on the
// bucketed hit.
KAME_NOINLINE KAME_HOT_ALIGN static void *kame_malloc_slow(std::size_t n) noexcept {
	if(n > (std::size_t)ALLOC_SIZE23 && n <= (std::size_t)ALLOC_MAX_BUCKETED_SIZE) {
		unsigned int bucket = bucket_for_size(n);
		KameTlsPage *pg = kame_page_or_null();
		if(__builtin_expect(pg != nullptr, 1)) {
if(char *head = pg->m_slots[bucket].freelist_head) {
				pg->m_slots[bucket].freelist_head = *reinterpret_cast<char **>(head);
				return head;
			}
		}
	}
	else if(n > (std::size_t)ALLOC_MAX_BUCKETED_SIZE
	        && n <= (std::size_t)ALLOC_MAX_CHUNK_SIZE - (std::size_t)ALLOC_CHUNK_K_MAX)
		return kame_malloc_dedicated(n);
	return kame_malloc_cold(n);
}

static __attribute__((always_inline)) inline
void *kame_malloc_impl(std::size_t n) noexcept {
	// LEAN: only the owner-freelist HIT is inlined (a leaf —
	// kame_page_or_null + pop, no call, no frame); EVERY miss (large
	// size, first touch, empty freelist, pre-activation / post-teardown
	// via the null slot or null page) tail-calls `kame_malloc_slow`,
	// which re-dispatches and owns the ENOMEM contract.  The large-size
	// branch hint mirrors `new_redirected`'s Apple-only policy (5e127eb5).
#if defined(__APPLE__)
	if(__builtin_expect(n > (std::size_t)ALLOC_SIZE23, 0))
#else
	if(n > (std::size_t)ALLOC_SIZE23)
#endif
		return kame_malloc_slow(n);
	unsigned int bucket = (static_cast<unsigned int>(n) + 15u) >> 4;
	KameTlsPage *pg = kame_page_or_null();
	if(__builtin_expect(pg != nullptr, 1)) {
if(char *head = pg->m_slots[bucket].freelist_head) {
			pg->m_slots[bucket].freelist_head = *reinterpret_cast<char **>(head);
			return head;
		}
	}
	return kame_malloc_slow(n);
}

#if defined(__APPLE__)
extern "C" void free(void *);  // libsystem prototype, for address-of

namespace {
struct kame_interpose_entry {
	const void *replacement;
	const void *replacee;
};
__attribute__((used))
kame_interpose_entry kame_interposers[]
    __attribute__((section("__DATA,__interpose"))) = {
        { reinterpret_cast<const void *>(&kame_free),
          reinterpret_cast<const void *>(&free) },
};
} // namespace
#elif defined(__linux__) && !defined(KAMEPOOLALLOC_NO_LIBC_INTERPOSE)
// NOTE (escape hatch): unlike the macOS branch above — where the interpose
// section is inert unless the image is an MH_DYLIB — these are ordinary ELF
// strong symbols, so they take effect even when allocator.cpp is compiled
// *into an executable*, and (with -rdynamic) preempt libc for every shared
// library in the process.  That is intended for the LD_PRELOAD / drop-in
// contract this file is soaked against, but a host that wants macOS-like
// parity (operator new/delete pooled, libc malloc untouched) can define
// KAMEPOOLALLOC_NO_LIBC_INTERPOSE.  See kame/kame.pro's note at the
// `SOURCES += ../kamepoolalloc/allocator.cpp` line.
//
// Linux: emit `free` as a strong symbol so our dylib's own consumers
// resolve to the pool-aware version.  Also emit `malloc` / `calloc` here
// so a `-l kamepoolalloc` (or LD_PRELOAD) consumer gets a *complete* pool
// allocator — every libc malloc-family entry, including the ones inside
// libstdc++ / libc++ / Qt / Ruby / Python, routes through the pool.
// This matches mimalloc / jemalloc's Linux .so contract and is what
// makes head-to-head benchmarks (mimalloc-bench / LD_PRELOAD shootout)
// produce comparable numbers — without it, LD_PRELOAD'd consumers stay
// on libc malloc and the pool is bypassed entirely (only direct
// `kame_pool_*` calls land in the pool).
//
// Fall-through to libc: `libsystem_malloc_for_pool` uses `__libc_malloc`,
// which is the same address libc's malloc resolves to but under a name
// we do not shadow — preventing infinite recursion through our own
// override.
extern "C" __attribute__((noinline)) void free(void *p) noexcept {
	// noexcept end-to-end (free -> kame_free -> deallocate chain): no EH
	// barrier, so this compiles to a bare `jmp kame_free` tail-call — no
	// push/pop/ret, no __clang_call_terminate pad (the VTune Zen 2 audit
	// measured the former call-wrapper shape as ~5-6 of the ~10 glue
	// insns/pair behind the 64 B gap vs mimalloc, whose `vfree` is the
	// same tail-jump).
	kame_free(p);
}
extern "C" __attribute__((noinline)) void *malloc(std::size_t n) noexcept {
	// Strong-symbol interpose.  Body is the shared `kame_malloc_impl`,
	// `always_inline` so `new_redirected` expands directly here — no
	// call, no PLT hop on the alloc hot path.  See `kame_malloc_impl`
	// for why no activation-flag pre-filter is needed.
	return kame_malloc_impl(n);
}
extern "C" __attribute__((noinline)) void *calloc(std::size_t n_elem, std::size_t sz) noexcept {
	// `kame_calloc` is libc-spec compliant (overflow check, calloc(0,*)
	// returns unique freeable ptr, ENOMEM on fail) — just expose it.
	return kame_calloc(n_elem, sz);
}
// Aligned-allocation family.  MUST be intercepted whenever `malloc` is:
// on musl, `memalign` / `aligned_alloc` / `posix_memalign` are implemented
// *on top of the public `malloc`* — so under LD_PRELOAD they call OUR
// `malloc`, get a pool pointer, then musl wraps it with libc-style header
// bookkeeping and hands back a pointer the pool does not own → the
// returned block is corrupt and the next free()/realloc() SIGSEGVs.
// (glibc's variants use internal arena entries, not the public `malloc`,
// which is why this only crashed on Alpine/musl — rptest + rocksdb, which
// allocate via `memalign`.)  Routing them through the pool's own aligned
// path keeps ownership consistent (pool pointers freed via the pool free),
// exactly as mimalloc / tcmalloc do.  Helpers declared in kame_pool.h,
// defined later in this TU.
extern "C" __attribute__((noinline))
int posix_memalign(void **memptr, std::size_t al, std::size_t sz) noexcept {
	return kame_pool_posix_memalign(memptr, al, sz);
}
extern "C" __attribute__((noinline))
void *aligned_alloc(std::size_t al, std::size_t sz) noexcept {
	return kame_pool_aligned_alloc(al, sz);
}
extern "C" __attribute__((noinline))
void *memalign(std::size_t al, std::size_t sz) noexcept {
	// Legacy GNU memalign: same (alignment, size) order as aligned_alloc,
	// no size-multiple-of-alignment requirement — kame_pool_aligned_alloc
	// is already lenient about size, so route straight to it.
	return kame_pool_aligned_alloc(al, sz);
}
#else
// Windows / others: no `free` interpose.
//
// Rationale: on PE/COFF (Windows), a DLL exporting `free` does NOT
// shadow other modules' bindings to msvcrt's `free` — each module
// has its own import table.  Worse, defining `free` in a static
// library would create a multiply-defined-symbol error against
// msvcrt's `free`.  The production Windows kame.exe inline-compiles
// `allocator.cpp` directly, so:
//   - C++ `operator new` / `operator delete` overrides apply (every
//     `new T()` / `delete p` in kame.exe is pool-routed);
//   - the C API (`kame_pool_*`) is available for explicit use;
//   - CRT `free` / `realloc` stay bound to msvcrt — what 3rd-party
//     DLLs expect.
//
// Cross-DLL risk: a kame.exe-allocated pool pointer handed to a
// 3rd-party DLL that calls CRT `free()` will crash with a heap-
// corruption check.  KAME's architecture does not do this; if a
// future call site needs it, the explicit `kame_pool_free` C API
// or `delete` operator should be used instead.
#endif

// === calloc / realloc ============================================
//
// Pool-aware companions to `free`.  Same interpose / strong-symbol
// strategy as `free` above:
//   - macOS: `__DATA,__interpose` table extended so dyld rewrites
//     every `realloc` import across all dylibs to ours, and under
//     FULL_INTERCEPT (the dylib's default) every `calloc` import too.
//   - Linux glibc: emit strong-symbol `calloc` / `realloc`; the
//     internal "forward to libc" path uses `__libc_calloc` /
//     `__libc_realloc` to bypass our own shadowing (same trick as
//     `__libc_free` for `free`).
//
// === Why interpose these too ===
//
// `realloc(p, n)` is the dangerous case.  If `p` came from our pool
// (via `::operator new` → `new_redirected`) and libsystem `realloc`
// gets the call, libsystem rejects the pointer with
// `pointer being realloc'd was not allocated`.  Symmetric to the
// `_pthread_tsd_cleanup → free` LTO crash we fixed for `free()`.
//
// `calloc` is safer: most consumers feed its result through to
// `free`, which is already interposed.  But intercepting calloc lets
// us serve `n * size ≤ ALLOC_MAX_BUCKETED_SIZE` allocations from the
// pool too — a 4-5 % chunk of the `alloc_stress` micro-bench
// distribution; on calloc-heavy workloads it can matter more.

#if defined(__linux__) && defined(__GLIBC__)
// glibc internal entries — same addresses as libc's `malloc` / `calloc` /
// `realloc` but under names our strong-symbol shims do not shadow.
extern "C" void *__libc_malloc(size_t) noexcept;
extern "C" void *__libc_calloc(size_t, size_t) noexcept;
extern "C" void *__libc_realloc(void *, size_t) noexcept;
#endif

__attribute__((noinline))
static void *libsystem_malloc_for_pool(std::size_t n) {
#if defined(__APPLE__)
	// Zone-API direct dispatch — same rationale as libsystem_free /
	// realloc / calloc above: dlsym(RTLD_NEXT, "malloc") would return
	// our interposed replacement under FULL_INTERCEPT.  malloc_zone_*
	// bypasses interposing and goes straight to the libsystem vtable.
	return malloc_zone_malloc(malloc_default_zone(), n);
#elif defined(__linux__) && defined(__GLIBC__)
	// Our strong-symbol `malloc` override would recurse; __libc_malloc is
	// the same address libc's malloc resolves to, under a name we do
	// not shadow.  Same trick as `__libc_free` / `__libc_realloc`.
	return __libc_malloc(n);
#elif defined(__linux__)
	// Non-glibc Linux (musl): the strong-symbol `malloc` override IS
	// emitted (the block below is gated on `__linux__`, not `__GLIBC__`),
	// so `std::malloc` would recurse — resolve the real libc malloc via
	// dlsym(RTLD_NEXT) instead (mirrors the free path above).  This is the
	// fallback only for sizes the pool does not bucket; dlsym's own tiny
	// allocations are pool-served, so no recursion through here.
	using malloc_fn_t = void *(*)(std::size_t);
	static malloc_fn_t s_libc_malloc =
	    reinterpret_cast<malloc_fn_t>(dlsym(RTLD_NEXT, "malloc"));
	return s_libc_malloc ? s_libc_malloc(n) : nullptr;
#else
#if defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
	// Windows §31 by default doesn't redirect `malloc` — `std::malloc` is
	// safe to call directly.  Under KAMEPOOLALLOC_FULL_INTERCEPT it IS
	// patched, so use the genuine UCRT entry via `g_real_malloc` to avoid
	// recursing into our own override.  Pre-resolution falls back to
	// `std::malloc` (matches the §31 install-before-activation contract:
	// the patch is installed AFTER resolve_real_crt resolves these).
	if(g_real_malloc) return g_real_malloc(n);
#endif
	return std::malloc(n);
#endif
}

__attribute__((noinline))
static void *libsystem_realloc_for_pool(void *p, std::size_t n) {
#if defined(__APPLE__)
	// Zone-API direct dispatch — skips the interposed `realloc` symbol
	// for the same reason `libsystem_free_for_pool` uses
	// `malloc_zone_free`: `dlsym(RTLD_NEXT, "realloc")` would return
	// our own replacement under interposing.  `malloc_zone_from_ptr`
	// may return NULL for pointers libsystem doesn't recognise — in
	// that case we fall back to the default zone's `realloc` to honour
	// the "p == NULL  ⇒ malloc(n)" contract for calls that race a
	// chunk-release.
	malloc_zone_t *zone = p ? malloc_zone_from_ptr(p) : nullptr;
	if( !zone) zone = malloc_default_zone();
	return malloc_zone_realloc(zone, p, n);
#elif defined(__linux__) && defined(__GLIBC__)
	return __libc_realloc(p, n);
#elif defined(__linux__)
	// Non-glibc Linux (musl): real libc realloc via dlsym(RTLD_NEXT) —
	// `std::realloc` would re-bind to our own strong symbol and recurse.
	using realloc_fn_t = void *(*)(void *, std::size_t);
	static realloc_fn_t s_libc_realloc =
	    reinterpret_cast<realloc_fn_t>(dlsym(RTLD_NEXT, "realloc"));
	return s_libc_realloc ? s_libc_realloc(p, n) : nullptr;
#else
#if defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
	// Genuine UCRT realloc — NOT the redirected one (would recurse).
	if(g_real_realloc) return g_real_realloc(p, n);
#endif
	return std::realloc(p, n);
#endif
}

__attribute__((noinline))
static void *libsystem_calloc_for_pool(std::size_t n_elem, std::size_t sz) {
#if defined(__APPLE__)
	malloc_zone_t *zone = malloc_default_zone();
	return malloc_zone_calloc(zone, n_elem, sz);
#elif defined(__linux__) && defined(__GLIBC__)
	return __libc_calloc(n_elem, sz);
#elif defined(__linux__)
	// Non-glibc Linux (musl): deliberately NOT dlsym(RTLD_NEXT,"calloc") —
	// a dlsym implementation may itself call calloc, which would
	// recursively re-enter this function's local static initialiser and
	// deadlock.  Compose from the (separately resolved) real malloc +
	// zero-fill.  Overflow-checked multiply mirrors libc's contract
	// (return NULL on wrap, no errno).
	std::size_t total;
	if(__builtin_mul_overflow(n_elem, sz, &total)) return nullptr;
	void *m = libsystem_malloc_for_pool(total);
	if(m) std::memset(m, 0, total);
	return m;
#else
#if defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
	// Genuine UCRT calloc — NOT the redirected path.
	if(g_real_calloc) return g_real_calloc(n_elem, sz);
#endif
	return std::calloc(n_elem, sz);
#endif
}

//! Pool-aware calloc.  Routes through `new_redirected` when the pool
//! is active and the total fits a bucket; otherwise falls through to
//! libsystem `calloc` (which sources zero-filled pages straight from
//! the OS, no manual memset).
__attribute__((noinline))
static void *kame_calloc(std::size_t n_elem, std::size_t sz) {
	// Overflow-checked multiply.  Mirrors libc's contract: return NULL
	// (no errno set) when the product would wrap.
	std::size_t total;
	if(__builtin_mul_overflow(n_elem, sz, &total))
		return nullptr;
	if( !total) total = 1;  // calloc(0, *) / calloc(*, 0): libc returns
	                        // a uniquely-freeable non-null pointer.
	if( !g_sys_image_loaded || kame_thread_torn_down())
		return libsystem_calloc_for_pool(n_elem, sz);
	// The §19 mmap tier (the sizes allocate_large_size_or_malloc sends to
	// allocate_large_va): a fresh mapping is already zero, so skip the
	// memset — otherwise a large calloc touches every page up front (1 GiB:
	// 1 GiB RSS and ~50 ms, where libc's calloc leaves the pages untouched
	// until written, which `np.zeros`-style callers rely on).
	if(total > (std::size_t)ALLOC_MAX_CHUNK_SIZE - (std::size_t)ALLOC_CHUNK_K_MAX) {
		bool zeroed = false;
		void *p = PoolAllocatorBase::allocate_large_va(total, &zeroed);
		if( !p)  // the mmap failed or the RT policy refused it
			return libsystem_calloc_for_pool(n_elem, sz);
		if( !zeroed) std::memset(p, 0, total);
		return p;
	}
	// Pool path.  `new_redirected` may dispatch to libsystem itself for
	// over-bucket sizes — that branch returns libsystem-malloc'd memory
	// which `free()` / our interpose will route back to libsystem.
	void *p = new_redirected(total);
	if(p) std::memset(p, 0, total);
	return p;
}

//! Pool-aware realloc.  Three regimes by where `p` came from:
//!   1. `p == NULL`        → equivalent to malloc(n) (via new_redirected)
//!   2. `n == 0`           → equivalent to free(p), return NULL
//!   3. `p` is a pool slot → if new size fits the same slot, return p
//!                           unchanged (no copy).  Otherwise allocate
//!                           a fresh slot, memcpy min(old, n) bytes,
//!                           release the old slot.
//!   4. `p` is foreign     → defer to libsystem realloc.  (Cross-
//!                           allocator realloc would otherwise crash
//!                           libsystem with "pointer being realloc'd
//!                           was not allocated".)
__attribute__((noinline))
static void *kame_realloc(void *p, std::size_t n) {
	if( !p) {
		// p==NULL ⇒ malloc(n).  Pre-activate / post-cleanup must take
		// the libsystem path — keep the explicit guard here because
		// `new_redirected` would otherwise claim a fresh chunk on
		// first call from a pre-main static-init thread (qmake inline
		// mode); we want the chunk-claim deferred to `activateAllocator`.
		if( !g_sys_image_loaded || kame_thread_torn_down())
			return libsystem_realloc_for_pool(nullptr, n);
		return new_redirected(n);
	}
	if( !n) {
		// `realloc(p, 0)` is implementation-defined in C17 (DR 400):
		// glibc/libc++ tend to return NULL and free `p`; some
		// allocators return a unique freeable pointer.  We pick the
		// "free + return NULL" semantics — same as mimalloc.
		// `PoolAllocatorBase::deallocate` is pre-activate-safe (same
		// rationale as `kame_free`).  `deallocate` is void + self-contained
		// (a foreign pointer is libsystem-freed inside it).
		PoolAllocatorBase::deallocate(p);
		return nullptr;
	}
	// `PoolAllocatorBase::size_of` is pre-activate-safe: it walks the
	// same `s_mmapped_spaces[]` ladder as `deallocate`, returns 0 for
	// any pointer outside our chunks (including the pre-activate case
	// where `s_mmapped_spaces[0] == nullptr`).  No outer
	// `g_sys_image_loaded` guard needed.
	std::size_t old = PoolAllocatorBase::size_of(p);
	if(old) {
		// In our pool.  Same-slot fit ⇒ return unchanged.
		if(n <= old) return p;
		void *q = new_redirected(n);
		if( !q) return nullptr;
		std::memcpy(q, p, old);  // old ≤ n, no overcopy
		PoolAllocatorBase::deallocate(p);
		return q;
	}
	// Foreign pointer — defer to libsystem.  Safe across the call,
	// since libsystem realloc operates on its own allocations.
	return libsystem_realloc_for_pool(p, n);
}

// === `realloc` always, `calloc` with FULL_INTERCEPT (macOS) ===
//
// `realloc` is the correctness-critical one: pool pointers (from our
// `::operator new`) are routinely realloc'd by libcxx / glibc / libsystem
// (e.g. `std::vector` growth on a `vector<T>` whose elements were
// originally allocated via `new`).  Without our interpose, libsystem
// `realloc` rejects the pointer with "pointer being realloc'd was not
// allocated" — the realloc cousin of the `_pthread_tsd_cleanup → free`
// abort that motivated the `free` interpose.  Our `kame_realloc`
// checks `size_of(p)` (chunk-header `SizeOfFn` dispatch); pool pointers
// take the in-pool reshape path, foreign pointers fall through to
// `libsystem_realloc_for_pool`.
//
// `calloc` was long left to libsystem: ObjC's class realization
// (`_objc_init` → `realizeClassMaybeSwiftMaybeRelock`) calls `calloc()`
// for class data and later checks it with `malloc_size()`; a pooled
// block whose `malloc_size()` is libsystem's (0) reads as "realized
// class has corrupt data pointer" and aborts.  The FULL block's
// `malloc_size` co-interpose answers for pool pointers, which is what
// made the `malloc` interpose safe, and it covers `calloc` the same
// way — so the FULL table interposes `calloc` (and `posix_memalign` /
// `aligned_alloc`) as well.  Leaving them out made the drop-in serve
// only `malloc`: mimalloc-bench's rptest, which allocates through
// `calloc` and `posix_memalign` only, measured libsystem's allocator
// plus our `free` forwarding (M5 Ultra, 10 threads: 2.27 M ops/CPU-s,
// 5.69 with them interposed).  The CONSERVATIVE build still leaves
// `calloc()` to libsystem, and `free` routes those pointers back via
// `kame_free` (`PoolAllocatorBase::deallocate` returns false ⇒
// `libsystem_free_for_pool` → `malloc_zone_free`).
extern "C" __attribute__((used))
void *kame_pool_calloc(std::size_t n_elem, std::size_t sz) noexcept {
	return kame_calloc(n_elem, sz);
}

// =====================================================================
// an earlier change/follow-up: public C ABI (<kame_pool.h>).
//
// Thin extern-C wrappers over the existing internal entry points
// (`new_redirected` / `deallocate_pooled_or_free` / `kame_realloc` /
// `kame_calloc` / `PoolAllocatorBase::size_of`).  Each wrapper:
//   - is `extern "C"` so the symbol has no name mangling (`kame_pool_*`
//     mangle-free; usable from C, Rust, Go FFI, etc.);
//   - is `__attribute__((used))` so LTO does not strip it when no
//     in-binary consumer exists (the dylib is the consumer);
//   - sets `errno = ENOMEM` on allocation failure where the libc
//     contract calls for it (`malloc`/`calloc`/`realloc`/`aligned_alloc`);
//   - is fully reentrant — the underlying paths are lock-free per
//     thread plus single-CAS cross-thread frees.
//
// Pre-activation safety: `new_redirected` (via `cold_first_access` ->
// `new_redirected_large` fallback) and `PoolAllocatorBase::deallocate`
// / `size_of` are all safe to call before `activateAllocator()` has
// fired — they detect the inactive pool and route to libsystem
// malloc/free.  C API callers never need to coordinate with the C++
// activator.

// (§18) OOM helpers.  `new_redirected` / `new_redirected_large` /
// `new_redirected_aligned` return nullptr on failure (pool cap, mmap
// refusal, or libc fallback ENOMEM); they never throw.  The helpers
// below add the standard `std::get_new_handler()` retry loop on top.
//
//   `try_alloc_with_new_handler(fn)` — loop while a new_handler is
//   installed and returns control (it may free memory and let us
//   retry).  Returns nullptr only when no handler is installed.  If
//   the handler throws, the exception escapes — the throwing operator
//   new lets it propagate; the noexcept C wrappers and the
//   nothrow / non-throwing operator new variants wrap in try/catch.
//
// HOT/COLD split (mirrors the deallocate split — see KAME_ALWAYS_INLINE /
// KAME_NOINLINE_COLD in allocator_prv.h).  The previous shape was
//
//     inline void *try_alloc_with_new_handler(Fn fn) {
//         if(void *p = fn()) return p;
//         for(;;) { /* handler loop */ }
//     }
//     inline void *kame_alloc_with_handler(std::size_t s) {
//         return try_alloc_with_new_handler([=]{ return new_redirected(s); });
//     }
//
// which forced GCC to spill r12/r13/rbp across the cold handler loop and
// the lambda capture, fattening every `operator new` hot prologue from
// the `malloc` shim's `push %rbx` (2 inst) to push r13/r12/rbp/rbx + sub 8
// (5 inst).  Disassembly: operator new hot path 22 inst vs malloc 12 inst.
//
// New shape: the hot direct call stays in the (always-inlined) `..._hot`
// helper; the handler retry loop is split off to a `KAME_NOINLINE_COLD`
// function so the hot path's register pressure does not see it.  Each
// `operator new` variant calls hot first, hands off to cold only on the
// initial null.
namespace {
KAME_NOINLINE_COLD
void *try_alloc_with_new_handler_cold(void *(*alloc_fn)(std::size_t),
                                      std::size_t arg) noexcept(false) {
    for(;;) {
        std::new_handler h = std::get_new_handler();
        if( !h) return nullptr;
        h();  // may throw — propagates to caller
        if(void *p = alloc_fn(arg)) return p;
    }
}
KAME_NOINLINE_COLD
void *try_alloc_with_new_handler_aligned_cold(void *(*alloc_fn)(std::size_t,
                                                                 std::size_t),
                                              std::size_t a, std::size_t s)
                                              noexcept(false) {
    for(;;) {
        std::new_handler h = std::get_new_handler();
        if( !h) return nullptr;
        h();
        if(void *p = alloc_fn(a, s)) return p;
    }
}

// Hot wrappers — pure pass-through to the underlying alloc, then cold
// dispatch on null.  The plain function-pointer cold path means GCC
// no longer sees a lambda-captured `size` flowing across the cold call
// (the spills that bloated the hot prologue go away).
KAME_ALWAYS_INLINE
void *kame_alloc_with_handler(std::size_t size) {
    if(void *p = new_redirected(size)) return p;
    return try_alloc_with_new_handler_cold(&new_redirected, size);
}
KAME_ALWAYS_INLINE
void *kame_aligned_alloc_with_handler(std::size_t a, std::size_t s) {
    if(void *p = new_redirected_aligned(a, s)) return p;
    return try_alloc_with_new_handler_aligned_cold(&new_redirected_aligned,
                                                    a, s);
}
} // namespace

extern "C" __attribute__((noinline, used)) KAME_HOT_ALIGN
void *kame_pool_malloc(std::size_t size) noexcept {
	// (§18) C malloc semantics: no `std::get_new_handler()` (that's a
	// C++ operator-new concept); the shared `kame_malloc_impl` calls
	// `new_redirected` and sets `errno = ENOMEM` on null.  `create_allocator`
	// returns nullptr on pool OOM (no longer throws bad_alloc), so the
	// noexcept boundary is upheld without a try-block.
	return kame_malloc_impl(size);
}

extern "C" __attribute__((noinline, used)) KAME_HOT_ALIGN
void kame_pool_free(void *p) noexcept {
	deallocate_pooled_or_free(p);
}

extern "C" __attribute__((noinline, used))
void *kame_pool_realloc(void *p, std::size_t size) noexcept {
	void *q = kame_realloc(p, size);
	// `kame_realloc(NULL, 0)` returns NULL legitimately (no-op); the
	// errno-set is only for genuine ENOMEM (size > 0 path returned
	// NULL).  Mirror glibc behaviour: errno is set only when a
	// non-zero allocation failed.
	if( !q && size != 0u)
		errno = ENOMEM;
	return q;
}

extern "C" __attribute__((noinline, used))
std::size_t kame_pool_malloc_usable_size(const void *p) noexcept {
	if( !p) return 0;
	// `size_of` is read-only; cast away const safely (it does not
	// modify the pointee — only walks `s_mmapped_spaces` and chunk
	// headers).
	return PoolAllocatorBase::size_of(const_cast<void *>(p));
}

extern "C" __attribute__((noinline, used))
void *kame_pool_aligned_alloc(std::size_t alignment, std::size_t size) noexcept {
	// C17 §7.22.3.1: alignment must be power of two; size must be
	// integral multiple of alignment.  We accept any size (matches
	// glibc's lenient interpretation; the strict form is easy to
	// re-enable).
	if(alignment == 0u || (alignment & (alignment - 1u)) != 0u) {
		errno = EINVAL;
		return nullptr;
	}
	if(alignment <= ALLOC_ALIGNMENT) {
		if(void *p = new_redirected(size))
			return p;
		errno = ENOMEM;
		return nullptr;
	}
	// Over-aligned (> 16 B): (§17) route via `new_redirected_aligned`,
	// which pulls the slot from a matching pool bucket
	// (ALIGN ∈ {32,64,256,1024,4096}) or from a dedicated chunk (payload
	// starts at a 256 KiB unit boundary — alignment up to 256 KiB) before
	// falling back to libc `posix_memalign`.  POOL pointers are freed via
	// the ordinary pool `free` path — no `_aligned_free` pairing.
	//
	// Windows: the bucket path and dedicated-chunk path use ONLY pool
	// memory (slots at `mempool + j*ALIGN` from a 256 KiB-aligned unit
	// boundary, OR an entire chunk whose payload starts at a 256 KiB
	// unit boundary) — neither path calls `_aligned_malloc`, so the
	// `_aligned_free` pairing concern that historically blocked this
	// API on Windows does not apply.  `new_redirected_aligned` itself
	// returns null when forced into the libc fallback on Windows
	// (alignment > 256 KiB OR size > a chunk's payload capacity), so
	// that one genuinely-unsupported case correctly surfaces as
	// `errno = ENOMEM` from the call below.  For Eigen / SIMD (Align
	// ∈ {32, 64}), AVX-512 (64), cacheline (64), page (4096), and any
	// alignment up to 256 KiB the Windows path now works.
	if(void *p = new_redirected_aligned(alignment, size))
		return p;
	errno = ENOMEM;
	return nullptr;
}

extern "C" __attribute__((noinline, used))
int kame_pool_posix_memalign(void **memptr, std::size_t alignment,
                             std::size_t size) noexcept {
	// POSIX: alignment must be a power of two AND a multiple of
	// sizeof(void*).  Returns the error code; does NOT set errno.
	if( !memptr) return EINVAL;
	if(alignment < sizeof(void *)
	   || (alignment & (alignment - 1u)) != 0u)
		return EINVAL;
	if(alignment <= ALLOC_ALIGNMENT) {
		void *p = new_redirected(size);
		if( !p) return ENOMEM;
		*memptr = p;
		return 0;
	}
	// (§17) Same pool-or-libc routing as `kame_pool_aligned_alloc` —
	// bucket / dedicated-chunk paths use pool memory only and work
	// identically on Windows; only the libc fallback (alignment > 256 KiB
	// OR oversize) returns null on Windows, which we propagate as ENOMEM.
	void *p = new_redirected_aligned(alignment, size);
	if( !p) return ENOMEM;
	*memptr = p;
	return 0;
}

#if defined(__APPLE__)
extern "C" void *realloc(void *, std::size_t);

namespace {
__attribute__((used))
kame_interpose_entry kame_interposers_alloc[]
    __attribute__((section("__DATA,__interpose"))) = {
        { reinterpret_cast<const void *>(&kame_realloc),
          reinterpret_cast<const void *>(&realloc) },
};
} // namespace

#  if defined(KAMEPOOLALLOC_FULL_INTERCEPT)
// Full drop-in: also interpose the allocating entries -- `malloc`,
// `calloc`, `posix_memalign`, `aligned_alloc` -- so EVERY libc
// malloc-family call (libc++ / Foundation / AppKit / Qt / Ruby / Python)
// routes through the pool, as mimalloc / jemalloc do when preloaded.
// Default for the macOS dylib (§32, top of file); the inline kame.app
// (MH_EXECUTE) is unaffected -- dyld honours __interpose only from an
// MH_DYLIB.  Opt out with -DKAMEPOOLALLOC_CONSERVATIVE_INTERCEPT.
//
// The `malloc_size` co-interpose below is what makes this safe for the
// Swift runtime and ObjC class realization (see the comment above
// `kame_pool_calloc`).  `free` and `realloc` above stay unconditional
// (correctness-critical for the pool's own pointers).
extern "C" void *malloc(std::size_t);
extern "C" std::size_t malloc_size(const void *);

namespace {
// (FULL) Co-interpose malloc_size so macOS size-queries — Swift
// `__StringStorage` capacity, ObjC class realization — see the TRUE capacity
// of POOL pointers; foreign pointers fall through to their owning zone.
// Without this, malloc_size() returns 0 for a pooled allocation and the Swift
// runtime corrupts (verified: libswiftCore CommandLine.arguments init SEGV).
// This is the surface mimalloc/jemalloc co-interpose on macOS.
std::size_t kame_malloc_size(const void *p) noexcept {
    std::size_t s = PoolAllocatorBase::size_of(const_cast<void *>(p));
    if(s) return s;                                  // pool pointer
    if(malloc_zone_t *z = malloc_zone_from_ptr(p))   // foreign → its owning zone
        return z->size(z, p);
    return 0;
}
__attribute__((used))
kame_interpose_entry kame_interposers_full[]
    __attribute__((section("__DATA,__interpose"))) = {
        { reinterpret_cast<const void *>(&kame_pool_malloc),
          reinterpret_cast<const void *>(&malloc) },
        { reinterpret_cast<const void *>(&kame_malloc_size),
          reinterpret_cast<const void *>(&malloc_size) },
        { reinterpret_cast<const void *>(&kame_pool_calloc),
          reinterpret_cast<const void *>(&calloc) },
        { reinterpret_cast<const void *>(&kame_pool_posix_memalign),
          reinterpret_cast<const void *>(&posix_memalign) },
        { reinterpret_cast<const void *>(&kame_pool_aligned_alloc),
          reinterpret_cast<const void *>(&aligned_alloc) },
};
} // namespace
#  endif // KAMEPOOLALLOC_FULL_INTERCEPT

#elif defined(__linux__) && !defined(KAMEPOOLALLOC_NO_LIBC_INTERPOSE)
// Same escape hatch as the malloc/free/calloc block above — these three MUST
// be gated together with it: intercepting `realloc` without `malloc`, or the
// reverse, hands pool pointers to libc heap metadata (and vice versa).
extern "C" __attribute__((noinline))
void *realloc(void *p, std::size_t n) {
	return kame_realloc(p, n);
}
// `reallocarray` (glibc 2.26+, musl): realloc with an overflow-checked
// nmemb*size.  MUST be intercepted alongside `realloc` — otherwise a
// pool pointer handed to libc's reallocarray is reallocated against
// libc heap metadata it does not own (same hazard as an un-intercepted
// realloc).  Overflow → NULL + ENOMEM, ptr untouched (POSIX contract).
extern "C" __attribute__((noinline))
void *reallocarray(void *p, std::size_t nmemb, std::size_t size) noexcept {
	std::size_t total;
	if(__builtin_mul_overflow(nmemb, size, &total)) {
		errno = ENOMEM;
		return nullptr;
	}
	return kame_realloc(p, total);
}
// Linux mirror of the macOS `malloc_size` co-interpose above.  glibc
// consumers — redis `zmalloc`, systemd, BIND — call
// `malloc_usable_size(p)` right after `malloc(p)`; with our strong-symbol
// `malloc` those are POOL pointers, and glibc's `__malloc_usable_size`
// walks its own heap metadata on them → SEGV (reproduced: redis-server
// 6.2.7 crashes in initServerConfig's first zstrdup).  Serve pool
// pointers from `size_of` (the same "non-zero ⇔ pool-owned" oracle as
// `kame_pool_malloc_usable_size`); forward foreign pointers to the real
// libc implementation.  glibc does NOT export a `__`-prefixed alias for
// this one (unlike `__libc_free`), so resolve it once via
// `dlsym(RTLD_NEXT, ...)` — safe on Linux (no dyld-style bind-time
// interposing; see the `libsystem_free_for_pool` comment block).
extern "C" __attribute__((noinline))
std::size_t malloc_usable_size(void *p) noexcept {
	if( !p) return 0;
	if(std::size_t s = PoolAllocatorBase::size_of(p))
		return s;
	using usable_fn_t = std::size_t (*)(void *);
	static usable_fn_t s_libc_usable = reinterpret_cast<usable_fn_t>(
	    dlsym(RTLD_NEXT, "malloc_usable_size"));
	return s_libc_usable ? s_libc_usable(p) : 0;
}
#else
// Windows: `realloc` is not interposed via a strong symbol (PE/COFF has
// no cross-module symbol interposition).  Instead it is redirected at
// runtime together with `free` / `_msize` by the IAT patch engine below
// (see `kame_pool_win_install_redirect`).  Other non-Win/Linux/macOS
// targets: callers needing the pool path use `kame_pool_realloc()`.
#endif

#if defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
// ===================================================================
// (§31) Windows free-family IAT redirect engine.
//
// Patches the `free` / `realloc` / `_msize` import-address-table slots
// of every loaded module that imports them from a CRT DLL, repointing
// them at the pool dispatchers below.  Every `free()` in the process
// (kame.exe, Qt6*.dll, libc++.dll, modules) then funnels through
// `kame_free`, which frees pool pointers via the pool and forwards
// foreign (genuine-CRT) pointers to the real UCRT free.  This is the
// missing half of the pool's interposition story on Windows — the
// equivalent of the ELF strong-symbol `free` shim / Mach-O
// `__DATA,__interpose`, neither of which PE/COFF offers.
//
// We deliberately do NOT redirect `malloc`/`calloc`/`operator new`:
// crash-safety only requires that *frees* be reconciled.  KAME's own
// allocations still come from the pool (kame.exe's `operator new`);
// Qt's still come from the CRT; the redirect just makes either side's
// `free` land in the right allocator.
//
// Kill switch: set env `KAME_POOL_WIN_REDIRECT=0` to skip installation
// (falls back to the historical "pool + unreconciled CRT" behaviour).
// ===================================================================

// --- pool-side replacement functions (CRT-compatible signatures) ---
// On x64 every calling convention collapses to the MS x64 ABI, so these
// plain functions match `void free(void*)` / `void* realloc(void*,size_t)`
// / `size_t _msize(void*)` exactly when invoked through a patched slot.
static void kame_iat_free(void *p) noexcept {
    kame_free(p);  // pool-or-foreign dispatcher (foreign → g_real_free)
}
static void *kame_iat_realloc(void *p, std::size_t n) noexcept {
    return kame_realloc(p, n);  // pool reshape, or foreign → g_real_realloc
}
static std::size_t kame_iat_msize(void *p) noexcept {
    std::size_t s = PoolAllocatorBase::size_of(p);   // >0 ⇒ pool pointer
    if(s) return s;
    return g_real_msize ? g_real_msize(p) : 0;       // foreign ⇒ genuine
}
#if defined(KAMEPOOLALLOC_FULL_INTERCEPT)
// Opt-in: also intercept allocation entries.  Default-off because
// production kame.exe (Qt + Ruby + Python + module DLLs) has 20+ years
// of free-only-redirect stability — turning the malloc family ON means
// EVERY libc malloc / calloc across Qt6Core.dll, libc++.dll, ruby340.dll
// (already gated out by kame_is_crt_dll, but other UCRT-based modules
// stay in scope) routes to the pool.  Symmetric to macOS's
// KAMEPOOLALLOC_FULL_INTERCEPT.  Enable for bench / soak / measurement
// builds; leave off for production until on-target soak validation.
static void *kame_iat_malloc(std::size_t n) noexcept {
    // Pre-activation falls back via g_real_malloc inside
    // libsystem_malloc_for_pool (resolved before the patch installs).
    if(__builtin_expect(!g_sys_image_loaded || kame_thread_torn_down(), 0))
        return libsystem_malloc_for_pool(n);
    if(void *p = new_redirected(n)) return p;
    errno = ENOMEM;
    return nullptr;
}
static void *kame_iat_calloc(std::size_t n_elem, std::size_t sz) noexcept {
    return kame_calloc(n_elem, sz);  // libc-spec compliant (overflow check + zero-size handling)
}
#endif

// case-insensitive substring (avoid locale / _stricmp dependency)
static bool kame_ci_contains(const char *hay, const char *needle) noexcept {
    if( !hay || !needle) return false;
    for(; *hay; ++hay) {
        const char *h = hay, *n = needle;
        while(*n) {
            char a = *h, b = *n;
            if(a >= 'A' && a <= 'Z') a = char(a - 'A' + 'a');
            if(b >= 'A' && b <= 'Z') b = char(b - 'A' + 'a');
            if(a != b) break;
            ++h; ++n;
        }
        if( !*n) return true;
    }
    return false;
}
static bool kame_is_crt_dll(const char *name) noexcept {
    // Only the UCRT family that kame.exe / Qt / libc++ all share.  We
    // forward foreign pointers to ucrtbase's `free` (g_real_free), so we
    // must NOT patch modules on a *different* CRT heap — e.g. Ruby
    // (x64-msvcrt-ruby340.dll → legacy msvcrt.dll) or a VC++ redist
    // (msvcr120/140.dll).  Freeing an msvcrt-heap pointer with ucrtbase's
    // free corrupts the heap (observed: int3 in ntdll on the Ruby thread).
    // Those modules keep their own free; only pool pointers crossing into
    // a UCRT module's free() are the hazard we must reconcile.
    return kame_ci_contains(name, "ucrtbase")
        || kame_ci_contains(name, "api-ms-win-crt-heap");
}
static void *kame_iat_repl_for(const char *fn) noexcept {
    if(std::strcmp(fn, "free")    == 0) return reinterpret_cast<void *>(&kame_iat_free);
    if(std::strcmp(fn, "realloc") == 0) return reinterpret_cast<void *>(&kame_iat_realloc);
    if(std::strcmp(fn, "_msize")  == 0) return reinterpret_cast<void *>(&kame_iat_msize);
#if defined(KAMEPOOLALLOC_FULL_INTERCEPT)
    if(std::strcmp(fn, "malloc")  == 0) return reinterpret_cast<void *>(&kame_iat_malloc);
    if(std::strcmp(fn, "calloc")  == 0) return reinterpret_cast<void *>(&kame_iat_calloc);
#endif
    return nullptr;
}

// Diagnostics: how many import slots / modules the redirect patched.
static unsigned g_kame_redirect_slots = 0;
static unsigned g_kame_redirect_mods  = 0;

// Patch one already-mapped module's import table in place.
static void kame_patch_one_module(HMODULE hmod) noexcept {
    if( !hmod) return;
    BYTE *base = reinterpret_cast<BYTE *>(hmod);
    auto *dos = reinterpret_cast<IMAGE_DOS_HEADER *>(base);
    if(dos->e_magic != IMAGE_DOS_SIGNATURE) return;
    auto *nt = reinterpret_cast<IMAGE_NT_HEADERS *>(base + dos->e_lfanew);
    if(nt->Signature != IMAGE_NT_SIGNATURE) return;
    IMAGE_DATA_DIRECTORY &dir =
        nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if( !dir.VirtualAddress || !dir.Size) return;
    auto *desc = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR *>(base + dir.VirtualAddress);
    unsigned patched_here = 0;
    for(; desc->Name; ++desc) {
        const char *dll = reinterpret_cast<const char *>(base + desc->Name);
        if( !kame_is_crt_dll(dll)) continue;
        auto *iat = reinterpret_cast<IMAGE_THUNK_DATA *>(base + desc->FirstThunk);
        auto *oft = desc->OriginalFirstThunk
            ? reinterpret_cast<IMAGE_THUNK_DATA *>(base + desc->OriginalFirstThunk)
            : iat;  // bound-import edge case: names live in the IAT itself
        for(; oft->u1.AddressOfData; ++oft, ++iat) {
            if(IMAGE_SNAP_BY_ORDINAL(oft->u1.Ordinal)) continue;  // by ordinal
            auto *ibn = reinterpret_cast<IMAGE_IMPORT_BY_NAME *>(
                base + oft->u1.AddressOfData);
            void *repl = kame_iat_repl_for(reinterpret_cast<const char *>(ibn->Name));
            if( !repl) continue;
            void **slot = reinterpret_cast<void **>(&iat->u1.Function);
            if( *slot == repl) continue;  // idempotent
            DWORD oldProt = 0;
            if(VirtualProtect(slot, sizeof(void *), PAGE_READWRITE, &oldProt)) {
                *slot = repl;
                VirtualProtect(slot, sizeof(void *), oldProt, &oldProt);
                ++g_kame_redirect_slots;
                ++patched_here;
            }
        }
    }
    if(patched_here) ++g_kame_redirect_mods;
}

static void kame_patch_all_modules() noexcept {
    // Enumerate loaded modules by walking PEB->Ldr->InMemoryOrderModuleList
    // directly, NOT via EnumProcessModules.  EnumProcessModules re-enters
    // the loader and deadlocks when we run under the loader lock — which is
    // exactly the case when allocator.cpp is compiled into kamepoolalloc.dll
    // and its `__attribute__((constructor))` installs us from DllMain.
    // Reading the PEB list takes no lock; under the loader lock the list is
    // stable, and the patch is idempotent + the LdrRegisterDllNotification
    // hook covers anything loaded later, so a benign race outside the lock
    // can at worst miss/repeat an entry harmlessly.
    //
    // Struct offsets differ between 32-bit and 64-bit Windows:
    //
    //   x64: TEB[GS:0x60]=PEB; PEB+0x18=Ldr; Ldr+0x20=InMemoryOrderModuleList;
    //        InMemoryOrderLinks at LDR_DATA_TABLE_ENTRY+0x10;
    //        DllBase at entry+0x30 → Flink+0x20.
    //
    //   x86: TEB[FS:0x30]=PEB; PEB+0x0C=Ldr; Ldr+0x14=InMemoryOrderModuleList;
    //        InMemoryOrderLinks at LDR_DATA_TABLE_ENTRY+0x08;
    //        DllBase at entry+0x18 → Flink+0x10.
#ifdef _WIN64
    BYTE *peb   = reinterpret_cast<BYTE *>(__readgsqword(0x60));
    const std::ptrdiff_t off_ldr  = 0x18;
    const std::ptrdiff_t off_list = 0x20;
    const std::ptrdiff_t off_base = 0x20;
#else
    BYTE *peb   = reinterpret_cast<BYTE *>(__readfsdword(0x30));
    const std::ptrdiff_t off_ldr  = 0x0C;
    const std::ptrdiff_t off_list = 0x14;
    const std::ptrdiff_t off_base = 0x10;
#endif
    if( !peb) return;
    BYTE *ldr = *reinterpret_cast<BYTE **>(peb + off_ldr);
    if( !ldr) return;
    BYTE *head = ldr + off_list;
    for(BYTE *cur = *reinterpret_cast<BYTE **>(head);
        cur && cur != head;
        cur = *reinterpret_cast<BYTE **>(cur)) {
        void *dllBase = *reinterpret_cast<void **>(cur + off_base);
        if(dllBase) kame_patch_one_module(reinterpret_cast<HMODULE>(dllBase));
    }
}

// LdrRegisterDllNotification: ntdll calls us on every later DLL load so
// lazily/explicitly-loaded modules get patched too.  Struct + typedefs
// declared locally (not in mingw's winternl.h).
struct KAME_LDR_NOTIFICATION_DATA {  // matches LDR_DLL_NOTIFICATION_DATA (x64)
    ULONG       Flags;
    const void *FullDllName;   // PCUNICODE_STRING
    const void *BaseDllName;   // PCUNICODE_STRING
    PVOID       DllBase;
    ULONG       SizeOfImage;
};
typedef VOID (CALLBACK *kame_ldr_notify_fn)(ULONG, const void *, PVOID);
// Return type is NTSTATUS (== LONG); WIN32_LEAN_AND_MEAN doesn't pull in
// the NTSTATUS typedef, and we ignore the status anyway, so use LONG.
typedef LONG (NTAPI *kame_ldr_register_fn)(ULONG, kame_ldr_notify_fn, PVOID, PVOID *);

static VOID CALLBACK kame_dll_notification(ULONG reason, const void *data, PVOID) {
    // LDR_DLL_NOTIFICATION_REASON_LOADED == 1
    if(reason == 1 && data) {
        auto *d = reinterpret_cast<const KAME_LDR_NOTIFICATION_DATA *>(data);
        kame_patch_one_module(reinterpret_cast<HMODULE>(d->DllBase));
    }
}

extern "C" void kame_pool_win_install_redirect() noexcept {
    static bool s_done = false;          // single-threaded at activation
    if(s_done) return;
    s_done = true;
    const char *killswitch = std::getenv("KAME_POOL_WIN_REDIRECT");
    if(killswitch && killswitch[0] == '0')
        return;  // kill switch — leave the historical behaviour in place
    kame_resolve_real_crt();             // genuine CRT first — the forward
                                         // paths depend on it before any
                                         // patched free can run
    // Register for future loads BEFORE the initial sweep so a module
    // mapped concurrently with the sweep is still caught (patch is
    // idempotent, so double-patching the same slot is harmless).
    if(HMODULE ntdll = GetModuleHandleA("ntdll.dll")) {
        auto reg = reinterpret_cast<kame_ldr_register_fn>(
            GetProcAddress(ntdll, "LdrRegisterDllNotification"));
        if(reg) {
            static PVOID cookie = nullptr;
            reg(0, &kame_dll_notification, nullptr, &cookie);
        }
    }
    kame_patch_all_modules();
    // Quiet on success; opt in with KAME_POOL_VERBOSE for diagnostics.
    // Always warn if we patched nothing — that means no UCRT-family
    // module exposed a free import to redirect, i.e. cross-module frees
    // of pool pointers are NOT reconciled (a silent regression risk).
    if(std::getenv("KAME_POOL_VERBOSE") || g_kame_redirect_slots == 0)
        fprintf(stderr,
            "[kamepool] Windows free-redirect: patched %u import slot(s) "
            "across %u module(s)%s.\n",
            g_kame_redirect_slots, g_kame_redirect_mods,
            g_kame_redirect_slots == 0 ? " — WARNING: nothing patched" : "");
}
#endif // _WIN32 IAT redirect engine

// `release_pools()` / `report_statistics()` / per-template
// `release_pools()` / `PoolAllocatorBase::release_chunks()` are all gone.
// They walked the per-template `s_chunks_of_type[]` registry — itself
// retired — and had no live callers anywhere in the tree (only a
// commented-out comment in `kame/main.cpp:345` and an unused declaration
// in `allocator.h`).  Memory is reclaimed naturally:
//   * Empty chunks released by `owner_release` /
//     `cross_release` (cross-thread last-slot) / `release_dll_chunks_for_thread`
//     (thread exit) call `deallocate_chunk` which mprotects PROT_NONE +
//     clears the region's claim bit, so the slot region is available
//     for a future chunk-claim.
//   * Process exit reclaims all mmap'd regions via OS teardown; no
//     `munmap` cleanup needed (see the comment in allocator.h about
//     "Why the destructor does NOT call release_pools()").

#ifdef KAME_SIZE_HISTOGRAM
// Allocation-size histogram for size-class profiling.  Enabled by
// `-DKAME_SIZE_HISTOGRAM` at build time.  Per-bucket atomic counters
// incremented on every operator new / new[] / nothrow variant; dumped
// to stderr via atexit at process exit.
//
// Index = `(size + 15) >> 4`  →  16-byte granularity.  Covers
// 16..16384 directly; sizes above 16384 fold into the top bucket.
namespace {
constexpr int KAME_HISTO_SIZE = 1024;
// Deliberately 64-bit, unlike `rt_counter_t`: this one is bumped per
// ALLOCATION, so a 32-bit counter would wrap within minutes.  The cost is
// that enabling KAME_SIZE_HISTOGRAM on a 32-bit host without DCAS (i486)
// fails to link (`__atomic_fetch_add_8`) — acceptable for an opt-in
// profiling knob that is never compiled into a production build.
std::atomic<uint64_t> g_alloc_size_histo[KAME_HISTO_SIZE];

void kame_print_histo() noexcept {
    fprintf(stderr, "=== KAME_SIZE_HISTOGRAM ===\n");
    uint64_t total = 0;
    for(int i = 0; i < KAME_HISTO_SIZE; ++i)
        total += g_alloc_size_histo[i].load(std::memory_order_relaxed);
    if( !total) { fprintf(stderr, "  (no allocations)\n"); return; }
    uint64_t cum = 0;
    fprintf(stderr, "  size_range      count        %%       cum%%\n");
    for(int i = 0; i < KAME_HISTO_SIZE; ++i) {
        uint64_t n = g_alloc_size_histo[i].load(std::memory_order_relaxed);
        if(n == 0) continue;
        cum += n;
        int lo = (i == 0) ? 0 : (i - 1) * 16 + 1;
        int hi = i * 16;
        fprintf(stderr, "  %5d..%-6d %10llu  %6.2f%%  %6.2f%%\n",
                lo, hi, (unsigned long long)n,
                100.0 * n / total, 100.0 * cum / total);
    }
    fprintf(stderr, "  total: %llu allocs\n", (unsigned long long)total);
}

struct KameHistoInstaller {
    KameHistoInstaller() noexcept { std::atexit(kame_print_histo); }
};
KameHistoInstaller g_kame_histo_installer;

inline void kame_histo_record(std::size_t size) noexcept {
    int idx = static_cast<int>((size + 15) >> 4);
    if(idx >= KAME_HISTO_SIZE) idx = KAME_HISTO_SIZE - 1;
    g_alloc_size_histo[idx].fetch_add(1, std::memory_order_relaxed);
}
} // namespace
#define KAME_HISTO_REC(size) kame_histo_record(size)
#else
#define KAME_HISTO_REC(size) ((void)0)
#endif

// Global `operator new` / `operator delete` MUST stay non-inline
// (C++ §17.6.4.6 replacement function rules).  An experiment to
// header-inline them tripped clang's `-Winline-new-delete` warning
// and crashed the STM tests with SIGTRAP at startup: `delete p`
// sites in libcxx headers (which don't include allocator.h) resolved
// to the libcxx default `operator delete` instead of our
// replacement, calling `free()` on a KAME pool pointer.  Cross-TU
// inlining of the alloc/dealloc fast paths is the job of LTO, not of
// header-only replacement operators.
//
// The inner work is still as inline-friendly as possible:
//   - `new_redirected` is header-inline (allocator_prv.h), so the
//     full alloc fast path (size→bucket + freelist pop) folds into
//     `operator new`'s single TU.
//   - `deallocate_pooled_or_free` is `inline` here in the same TU
//     so the recursive `deallocate_<>` ladder folds into
//     `operator delete`.
// The only remaining cross-TU boundary is `operator new` /
// `operator delete` itself — one direct branch per `new T` /
// `delete p`.

// `noinline` on every global `operator new` / `operator delete`:
// prevents LTO from inlining our replacement into other TUs.
// Without this, LTO can inline the pool path into library code
// that subsequently calls `free()` directly on the returned pointer
// (legal-but-fragile mixing of `new` with `free()`), and libsystem
// aborts with "pointer being freed was not allocated" at thread
// exit because the pool pointer never went through `malloc()`.
// Marking the replacements `noinline` forces every call to traverse
// the cross-TU boundary, which keeps the "all allocs go through one
// override" invariant the standard expects of replacement functions.
__attribute__((noinline))
void* operator new(std::size_t size) {
    KAME_HISTO_REC(size);
    if(void *p = kame_alloc_with_handler(size)) return p;
    throw std::bad_alloc();
}
__attribute__((noinline))
void* operator new[](std::size_t size) {
    return ::operator new(size);
}

__attribute__((noinline))
void operator delete(void* p) noexcept {
    deallocate_pooled_or_free(p);
}
__attribute__((noinline))
void operator delete[](void* p) noexcept {
    deallocate_pooled_or_free(p);
}

__attribute__((noinline))
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    // (§18) nothrow variant: call the same new_handler loop as throwing
    // operator new, but catch a handler that throws (per [new.delete.single]
    // a nothrow new must not propagate the bad_alloc to the caller).
    KAME_HISTO_REC(size);
    try {
        return kame_alloc_with_handler(size);
    } catch(...) {
        return nullptr;
    }
}
__attribute__((noinline))
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
    return ::operator new(size, std::nothrow);
}
__attribute__((noinline))
void operator delete(void* p, const std::nothrow_t&) noexcept {
    deallocate_pooled_or_free(p);
}
__attribute__((noinline))
void operator delete[](void* p, const std::nothrow_t&) noexcept {
    deallocate_pooled_or_free(p);
}

// C++14 sized deallocation forms.  Without these overrides, libcxx's
// inline `operator delete(p, size)` defaults to `free(p)` directly
// (because the default sized form in libcxx is `inline void
// operator delete(void *p, size_t) { ::operator delete(p); }` and
// LTO can collapse the chain to a direct `free()`).  Any `new T[]` /
// `std::vector<T>::~vector()` call site that uses the sized form
// would then call `free()` on a KAME pool pointer → libsystem abort
// at thread/process exit.  Symptom under LTO -O3: SIGTRAP from
// `___BUG_IN_CLIENT_OF_LIBMALLOC_POINTER_BEING_FREED_WAS_NOT_ALLOCATED`
// inside `_pthread_tsd_cleanup` calling a thread_local destructor
// that frees a vector buffer.
//
// All sized / aligned forms route to the same `deallocate_pooled_or_free`
// (size is unused — the bitmap lookup determines slot identity).
__attribute__((noinline))
void operator delete(void* p, std::size_t /*size*/) noexcept {
    deallocate_pooled_or_free(p);
}
__attribute__((noinline))
void operator delete[](void* p, std::size_t /*size*/) noexcept {
    deallocate_pooled_or_free(p);
}

// C++17 aligned new — route to libsystem for over-aligned allocations.
// Our pool guarantees 16 B slot alignment (max_align_t on every
// supported arch), so under-16B aligned allocations come from us.
// Over-aligned (`new (std::align_val_t{64}) Foo`) goes to the
// platform-native aligned-alloc and back via the matching free —
// posix_memalign / free on POSIX, _aligned_malloc / _aligned_free on
// Windows.  The aligned operator delete forms below carry the
// alignment so dispatch is correct.
namespace {
// (§17) On POSIX, over-aligned new is routed via `new_redirected_aligned`
// — pool buckets up to ALIGN=4096, then dedicated chunk (256 KiB-aligned
// payload) up to alignment=256 KiB, then libc `posix_memalign`.  Pool
// pointers free through the ordinary pool path; libc pointers free
// through libc free; `deallocate_pooled_or_free` already resolves both,
// so `operator delete(align_val_t)` needs no separate aligned-free path.
//
// Windows keeps the platform-pair `_aligned_malloc`/`_aligned_free`
// because `kame_pool_free` lacks alignment info to dispatch correctly.
inline void *kame_overaligned_alloc(std::size_t alignment,
                                    std::size_t size) noexcept {
#if defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
    return _aligned_malloc(size, alignment);
#else
    return new_redirected_aligned(alignment, size);
#endif
}
inline void kame_overaligned_free(void *p) noexcept {
#if defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
    _aligned_free(p);
#else
    // POSIX path: pool slots + libc fallback both freed via the unified
    // pool-or-libc free.  Same as `deallocate_pooled_or_free`.
    deallocate_pooled_or_free(p);
#endif
}
} // namespace

__attribute__((noinline))
void* operator new(std::size_t size, std::align_val_t al) {
    // (§18) New-handler retry for the over-aligned path too.
    if ((std::size_t)al <= ALLOC_ALIGNMENT) {
        if(void *p = kame_alloc_with_handler(size)) return p;
        throw std::bad_alloc();
    }
#if defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
    // Windows over-aligned path still pairs with _aligned_free; one shot
    // (no new_handler retry — the platform allocator handles its own
    // OOM semantics).
    void *p = kame_overaligned_alloc((std::size_t)al, size);
    if (!p) throw std::bad_alloc();
    return p;
#else
    if(void *p = kame_aligned_alloc_with_handler((std::size_t)al, size))
        return p;
    throw std::bad_alloc();
#endif
}
__attribute__((noinline))
void* operator new[](std::size_t size, std::align_val_t al) {
    return ::operator new(size, al);
}
__attribute__((noinline))
void* operator new(std::size_t size, std::align_val_t al, const std::nothrow_t&) noexcept {
    try {
        return ::operator new(size, al);
    } catch(...) {
        return nullptr;
    }
}
__attribute__((noinline))
void* operator new[](std::size_t size, std::align_val_t al, const std::nothrow_t&) noexcept {
    return ::operator new(size, al, std::nothrow);
}
__attribute__((noinline))
void operator delete(void* p, std::align_val_t al) noexcept {
    // (§17) POSIX: pool-or-libc unified through `kame_overaligned_free` =
    // `deallocate_pooled_or_free`.  Windows: keep the `_aligned_free`
    // pairing for the platform-native path.
    if ((std::size_t)al <= ALLOC_ALIGNMENT)
        deallocate_pooled_or_free(p);
    else
        kame_overaligned_free(p);
}
__attribute__((noinline))
void operator delete[](void* p, std::align_val_t al) noexcept {
    ::operator delete(p, al);
}
__attribute__((noinline))
void operator delete(void* p, std::size_t /*size*/, std::align_val_t al) noexcept {
    ::operator delete(p, al);
}
__attribute__((noinline))
void operator delete[](void* p, std::size_t /*size*/, std::align_val_t al) noexcept {
    ::operator delete(p, al);
}

// runtime max-regions cap definition + public API.
std::atomic<int> PoolAllocatorBase::s_max_regions_cap{ALLOC_MAX_REGIONS};
// (§21) thread-exit madvise default ON.
std::atomic<int> PoolAllocatorBase::s_thread_exit_reclaim{1};

extern "C" void kame_pool_set_thread_exit_reclaim(int enable) noexcept {
    PoolAllocatorBase::s_thread_exit_reclaim.store(
        enable ? 1 : 0, std::memory_order_relaxed);
}

extern "C" void kame_pool_set_max_bytes(std::size_t max_bytes) noexcept {
    // 0 = disable cap → restore the compile-time ceiling.
    int regions;
    if(max_bytes == 0u) {
        regions = ALLOC_MAX_REGIONS;
    } else {
        // Round UP to multiple of ALLOC_MIN_MMAP_SIZE (= 32 MiB).
        std::size_t r =
            (max_bytes + ALLOC_MIN_MMAP_SIZE - 1u) / ALLOC_MIN_MMAP_SIZE;
        if(r > (std::size_t)ALLOC_MAX_REGIONS)
            r = (std::size_t)ALLOC_MAX_REGIONS;
        regions = static_cast<int>(r);
    }
    PoolAllocatorBase::s_max_regions_cap.store(
        regions, std::memory_order_relaxed);
}

extern "C" std::size_t kame_pool_get_max_bytes() noexcept {
    int regions = PoolAllocatorBase::s_max_regions_cap.load(
        std::memory_order_relaxed);
    if(regions >= ALLOC_MAX_REGIONS) return SIZE_MAX;
    return (std::size_t)regions * (std::size_t)ALLOC_MIN_MMAP_SIZE;
}

extern "C" std::size_t kame_pool_reserved_bytes() noexcept {
    return PoolAllocatorBase::populated_region_count()
         * (std::size_t)ALLOC_MIN_MMAP_SIZE;
}

// (§28.2) Forward decl of anonymous-namespace g_lrc_bytes (defined inside
// the §28 cache machinery much later in this file).  Re-opening the anon
// namespace with `extern` resolves to the same symbol in this TU; lets
// kame_pool_get_stats snapshot the cache bytes without rearranging the
// cache definitions.
namespace { extern std::atomic<size_t> g_lrc_bytes; }

// (§14) Diagnostic / tuning stats — walks the push-only region list
// (since §13.3, O(populated regions × BITMAP_WORDS_PER_REGION)) reading
// each region's embedded claim_bitmap + back_offset under relaxed loads.
// Counters are best-effort snapshots (concurrent alloc / free may make
// them slightly inconsistent with one another), suitable for tuning,
// not for assertions.
extern "C" void kame_pool_get_stats(kame_pool_stats_t *out) noexcept {
    if( !out) return;
    unsigned int req_ver = out->version;
    // We currently fill version 1 fields.  Older callers (req_ver == 0
    // from a memset, or req_ver == 1) get a v1 snapshot; future v2+
    // callers also get v1 fields plus whatever the library actually
    // fills (version_supported reports the cap).
    out->version_supported = KAME_POOL_STATS_VERSION;
    (void)req_ver;  // reserved for forward-compat gating

    std::size_t regions = 0;
    std::size_t units = 0;
    std::size_t chunks = 0;
    std::size_t ded_bytes = 0;
    using BitmapWord = PoolAllocatorBase::BitmapWord;
    int total_nodes = PoolAllocatorBase::s_num_numa_nodes.load(
        std::memory_order_relaxed);
    if(total_nodes <= 0) total_nodes = 1;
    for(int node = 0; node < total_nodes; ++node)
    for(auto *rm = PoolAllocatorBase::s_region_dll_heads[node].load(
                       std::memory_order_acquire);
        rm; rm = rm->dll_next.load(std::memory_order_acquire)) {
        ++regions;
        for(int w = 0; w < PoolAllocatorBase::BITMAP_WORDS_PER_REGION; ++w) {
            BitmapWord v =
                rm->claim_bitmap[w].load(std::memory_order_relaxed);
            // Mask the per-region metadata bit (bit 0 of word 0) so
            // `units_live` reports chunk-occupied units only.
            if(w == 0) v &= ~BitmapWord(1);
            units += (std::size_t)count_bits(v);
        }
        // "Chunks live" = base units = back_offset[u]==0 entries whose
        // claim bit is set.  Skip unit 0 (the metadata reservation).
        // (§28.5) Also accumulate dedicated_chunk_bytes here: a base unit
        // with bit-7 of its back_offset set is a dedicated chunk's first
        // unit, and its DEDICATED_SIZE header field gives the size.
        // base_unit u maps to chunk_base = mp + u*ALLOC_MIN_CHUNK_SIZE -
        // ALLOC_CHUNK_K_MAX (see §15).
        char *mp = reinterpret_cast<char *>(rm);
        for(int u = 1; u < PoolAllocatorBase::NUM_ALLOCATORS_IN_SPACE; ++u) {
            BitmapWord bw = rm->claim_bitmap[
                u / PoolAllocatorBase::BITS_PER_BITMAP_WORD]
                .load(std::memory_order_relaxed);
            bool claimed =
                (bw >> (u % PoolAllocatorBase::BITS_PER_BITMAP_WORD)) & 1u;
            if( !claimed) continue;
            std::uint8_t back_off = rm->back_offset[u];
            if((back_off & 0x7Fu) != 0u) continue;   // not a base unit
            ++chunks;
            if((back_off & 0x80u) != 0u) {
                char *chunk_base = mp + (std::size_t)u
                    * (std::size_t)ALLOC_MIN_CHUNK_SIZE
                    - (std::size_t)ALLOC_CHUNK_K_MAX;
                ded_bytes += (std::size_t)*reinterpret_cast<std::uint64_t *>(
                    chunk_base + ALLOC_CHUNK_HEADER_DEDICATED_SIZE_OFFSET);
            }
        }
    }
    out->regions_populated = regions;
    out->bytes_reserved    = regions * (std::size_t)ALLOC_MIN_MMAP_SIZE;
    out->chunks_live       = chunks;
    out->units_live        = units;

    // v2 — `cache_bytes` is the lock-free byte total maintained by the
    // recycle cache (§28); `large_*` are 2 plain global atomics (§28.5).
    // `dedicated_chunk_bytes` is the walk-derived total above and includes
    // cache-parked dedicated chunks (their units stay claimed + bit-7 set;
    // see header doc).
    // size_t-typed atomics (i486-clean: no CMPXCHG8B); unsigned-wrap
    // transients on a racing fetch_sub produce ~SIZE_MAX, which clamps
    // below to 0-style behavior is no longer needed — the public field
    // is already size_t and a true negative is unreachable.
    out->cache_bytes           = g_lrc_bytes.load(std::memory_order_relaxed);
    out->dedicated_chunk_bytes = ded_bytes;
    out->large_alloc_count     = g_large_alloc_count.load(std::memory_order_relaxed);
    out->large_alloc_bytes     = g_large_alloc_bytes.load(std::memory_order_relaxed);
}

std::atomic<RadixL2Node *> PoolAllocatorBase::s_radix_l1[RADIX_L1_SIZE];

// (§13.3 / §14C) Per-NUMA-node region lists + populated-region count.
std::atomic<PoolAllocatorBase::RegionMeta *>
    PoolAllocatorBase::s_region_dll_heads[PoolAllocatorBase::KAME_MAX_NUMA_NODES];
std::atomic<int> PoolAllocatorBase::s_region_count{0};
std::atomic<int> PoolAllocatorBase::s_num_numa_nodes{0};  // 0 = uninit

// (§14C) Per-thread preferred NUMA node, lazy-initialized.  -1 = uninit.
static ALLOC_TLS_IE int s_tls_numa_node = -1;

// (§14C) Read the system NUMA node count.  Linux:
// `/sys/devices/system/node/nodeN` directories; the highest N + 1 is the
// node count (clamped to KAME_MAX_NUMA_NODES).  Non-Linux returns 1.
// Called once via the lazy s_num_numa_nodes init in
// `numa_node_for_this_thread()`.
__attribute__((cold))
static int detect_num_numa_nodes() noexcept {
#if defined(__linux__)
	int max_n = 0;
	DIR *d = opendir("/sys/devices/system/node");
	if(d) {
		while(struct dirent *e = readdir(d)) {
			int n;
			if(sscanf(e->d_name, "node%d", &n) == 1 && n + 1 > max_n)
				max_n = n + 1;
		}
		closedir(d);
	}
	if(max_n < 1) max_n = 1;
	if(max_n > PoolAllocatorBase::KAME_MAX_NUMA_NODES)
		max_n = PoolAllocatorBase::KAME_MAX_NUMA_NODES;
	return max_n;
#else
	return 1;
#endif
}

// (§14C) NUMA node of a specific CPU id (Linux: read
// `/sys/devices/system/cpu/cpuN/node*/` — the only sibling node%d there
// is the CPU's home node).  Returns 0 on failure / non-Linux.
__attribute__((cold))
static int numa_node_for_cpu(int cpu) noexcept {
#if defined(__linux__)
	char path[64];
	snprintf(path, sizeof(path),
	         "/sys/devices/system/cpu/cpu%d", cpu);
	DIR *d = opendir(path);
	if( !d) return 0;
	int node = 0;
	while(struct dirent *e = readdir(d)) {
		int n;
		if(sscanf(e->d_name, "node%d", &n) == 1) { node = n; break; }
	}
	closedir(d);
	return node < PoolAllocatorBase::KAME_MAX_NUMA_NODES
	       ? node : PoolAllocatorBase::KAME_MAX_NUMA_NODES - 1;
#else
	(void)cpu;
	return 0;
#endif
}

__attribute__((cold, noinline))
int PoolAllocatorBase::numa_node_for_this_thread() noexcept {
	int n = s_tls_numa_node;
	if(__builtin_expect(n >= 0, 1)) return n;
	// REENTRANCY GUARD: the sysfs probes below (`opendir` in
	// detect_num_numa_nodes / numa_node_for_cpu) malloc a ~32 KiB DIR
	// buffer inside libc; under the malloc redirect that allocation
	// re-enters this allocator, reaches claim_chunk, and lands back
	// here — with the lazy init still in flight, an unbounded
	// opendir→malloc→claim_chunk→opendir recursion (stack overflow at
	// startup).  Pre-publish node 0 so the nested call short-circuits;
	// the real node overwrites it below.  The nested allocation may be
	// placed on node 0's region list once — harmless.
	s_tls_numa_node = 0;
	// Lazy init.  First call from any thread sets the global node count
	// (idempotent races OK — same value).
	int total = s_num_numa_nodes.load(std::memory_order_relaxed);
	if(total == 0) {
		total = detect_num_numa_nodes();
		s_num_numa_nodes.store(total, std::memory_order_relaxed);
	}
	if(total <= 1) return 0;
#if defined(__linux__)
	int cpu = sched_getcpu();
	n = cpu >= 0 ? numa_node_for_cpu(cpu) : 0;
#else
	n = 0;
#endif
	if(n >= total) n = total - 1;
	s_tls_numa_node = n;
	return n;
}

// (§13) Per-thread 1-entry region-lookup cache + owner-id stamp.
// Both fields now live in `KameTlsPage` (g_tls_page), accessed via
// `kame_page()->last_region_base` and `kame_page()->owner_id`.
// The KameTlsPage itself is defined and initialised near the top of
// this TU (see the ALLOC_TLS / ALLOC_TLS_IE g_tls_page declaration).
// The radix_lookup_slow and radix_remove functions below use kame_page().

// Out-of-line full radix walk + cache update.  Called on cache miss.
// Returns 0 if `up` is in a populated region, -1 otherwise.
__attribute__((noinline))
int PoolAllocatorBase::radix_lookup_slow(uintptr_t up) noexcept {
	// Defensive: pointers above our covered VA fall back to "not our
	// pointer".  On 32-bit hosts the radix already covers the full
	// uintptr_t range (region index = 7 bits ≤ 32 - 25), so the bound
	// check is vacuous and skipped (`up >> 48` is UB).
	constexpr int kBoundShift = RADIX_REGION_BITS + ALLOC_MIN_MMAP_SHIFT;
#if defined(_MSC_VER) && !defined(__GNUC__)
#pragma warning(push)
#pragma warning(disable: 4293) // MSVC warns on shift-by->=width inside discarded if constexpr
#endif
	if constexpr (kBoundShift < (int)(sizeof(uintptr_t) * 8)) {
		if(__builtin_expect((up >> kBoundShift) != 0u, 0))
			return (int)KAME_RADIX_ABSENT;
	}
#if defined(_MSC_VER) && !defined(__GNUC__)
#pragma warning(pop)
#endif
	unsigned region_idx = (unsigned)(up >> ALLOC_MIN_MMAP_SHIFT);
	unsigned l1 = region_idx >> RADIX_L2_BITS;
	unsigned l2 = region_idx & (RADIX_L2_SIZE - 1u);
	RadixL2Node *leaf = s_radix_l1[l1].load(std::memory_order_acquire);
	if(__builtin_expect(leaf == nullptr, 0)) return (int)KAME_RADIX_ABSENT;
	uint32_t v = leaf->entries[l2].load(std::memory_order_relaxed);
	if(__builtin_expect(v == 0u, 0)) return (int)KAME_RADIX_ABSENT;
	// (§19) Cache the region base for the next (locality-rich) call —
	// but ONLY for pool regions.  A §19 large-alloc base disappears on
	// munmap, and a stale cache entry on a different thread would
	// falsely report present without re-checking the slot.
	if(v == (uint32_t)KAME_RADIX_POOL)
		kame_page()->last_region_base = up & ~((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u);
	return (int)v;
}

// 2-level radix tree implementation (§13).  L2 nodes allocated lazily
// via mmap to avoid recursion through our own interposed libc malloc.
RadixL2Node *PoolAllocatorBase::radix_alloc_l2() noexcept {
	// (§75) COUNTED but never refused, even under KAME_RT_OS_FAIL.  A radix
	// leaf backs the presence map: if `radix_insert` cannot install one it
	// returns having silently left the region unregistered, and every later
	// free of a pointer inside it misses the lookup and is routed to libc
	// `free()` — corruption, not a graceful degradation.  So the RT-strict
	// policy stops at the two sites that DO degrade safely
	// (`mmap_new_region`, `large_va_raw_map`); here we only record that an
	// RT thread touched the kernel.  Prewarming the RT working set
	// (`kame_pool_prewarm`) is what actually keeps this off the RT path.
	if(__builtin_expect(rt_defer_active(), 0))
		g_rt_violations.fetch_add(1, std::memory_order_relaxed);
#if defined(__WIN32__) || defined(WINDOWS) || defined(_WIN32)
	void *p = VirtualAlloc(nullptr, sizeof(RadixL2Node),
	                       MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
	if(!p) return nullptr;
	return static_cast<RadixL2Node *>(p);
#else
	void *p = mmap(nullptr, sizeof(RadixL2Node),
	               PROT_READ | PROT_WRITE,
	               MAP_ANON | MAP_PRIVATE, -1, 0);
	if(p == MAP_FAILED) return nullptr;
	// mmap zero-fills via the kernel — slots[] is fully empty (0).
	return static_cast<RadixL2Node *>(p);
#endif
}

void PoolAllocatorBase::radix_insert(char *mp, uint32_t kind) noexcept {
	uintptr_t up = (uintptr_t)mp;
	// Region must be ALLOC_MIN_MMAP_SIZE-aligned (mmap claim ensures this).
	unsigned region_idx = (unsigned)(up >> ALLOC_MIN_MMAP_SHIFT);
	unsigned l1 = region_idx >> RADIX_L2_BITS;
	unsigned l2 = region_idx & (RADIX_L2_SIZE - 1u);
	if(__builtin_expect(l1 >= RADIX_L1_SIZE, 0))
		return;  // Outside radix coverage; lookup will miss (returns 0).
	RadixL2Node *leaf = s_radix_l1[l1].load(std::memory_order_acquire);
	if(leaf == nullptr) {
		RadixL2Node *new_leaf = radix_alloc_l2();
		if(!new_leaf) return;  // OOM; lookup will miss this region.
		RadixL2Node *expected = nullptr;
		if(s_radix_l1[l1].compare_exchange_strong(
		       expected, new_leaf,
		       std::memory_order_release, std::memory_order_acquire)) {
			leaf = new_leaf;
		} else {
			// Concurrent installer won; release ours.
#if defined(__WIN32__) || defined(WINDOWS) || defined(_WIN32)
			VirtualFree(new_leaf, 0, MEM_RELEASE);
#else
			munmap(new_leaf, sizeof(RadixL2Node));
#endif
			leaf = expected;
		}
	}
	// Slot kind (KAME_RADIX_POOL or KAME_RADIX_LARGE).  Pool regions are
	// one-shot (never unmap), so the store is non-racing.  §19 large
	// allocs use the same path: a fresh base address never collides with
	// an existing slot because munmap-then-mmap of a different alloc at
	// the SAME base requires the prior `radix_clear` to have CAS'd the
	// slot to 0 first — see deallocate_large_va.
	// Release-paired with the reader's acquire load on the L1 entry, and
	// (for cross-thread frees) with the data handoff that passes the
	// pointer to the freeing thread.
	leaf->entries[l2].store(kind, std::memory_order_release);
}

// (§19) Clear the radix slot for a §19 large-alloc base prior to
// munmap.  Lock-free CAS-back-to-zero — concurrent readers either see
// the live slot (valid meta) or absent (fall through to libc free).
void PoolAllocatorBase::radix_clear(char *mp) noexcept {
	uintptr_t up = (uintptr_t)mp;
	unsigned region_idx = (unsigned)(up >> ALLOC_MIN_MMAP_SHIFT);
	unsigned l1 = region_idx >> RADIX_L2_BITS;
	unsigned l2 = region_idx & (RADIX_L2_SIZE - 1u);
	if(__builtin_expect(l1 >= RADIX_L1_SIZE, 0)) return;
	RadixL2Node *leaf = s_radix_l1[l1].load(std::memory_order_acquire);
	if(__builtin_expect(leaf == nullptr, 0)) return;  // never inserted
	// Plain release store: a racing lookup either reads the old non-zero
	// value (and then dereferences the meta — still valid because we
	// haven't munmap'd yet) or reads the new 0 (and falls through to
	// libc free).  munmap below is sequenced after this clear by
	// program order — no concurrent reader can be mid-deref past this
	// point because the caller (deallocate_large_va) was passed a
	// pointer into THIS alloc that no other thread should be holding
	// after free (same single-owner-on-free contract as libc free).
	leaf->entries[l2].store((uint32_t)KAME_RADIX_ABSENT,
	                      std::memory_order_release);
}

// (§13.3) mmap a fresh 32-MiB-aligned region, init its RegionMeta,
// register it in the radix, and push it on the region list.  Shared by
// both chunk-claim Pass-2 sites.  Returns the new region (== its base)
// or nullptr on cap-exceeded / mmap failure.
PoolAllocatorBase::RegionMeta *
PoolAllocatorBase::mmap_new_region(bool prefault) noexcept {
	// (§75) RT policy gate — BEFORE the count reservation below, so a
	// refusal cannot leak a region slot.  Failing here is safe: the caller
	// (`claim_chunk`) propagates nullptr and the allocation degrades to the
	// libc fallback, exactly as it does on a genuine region-cap refusal.
	if( !rt_allow_new_mapping("32 MiB region mmap"))
		return nullptr;
	// Runtime cap: reserve a slot first so a concurrent racer can't
	// overshoot.  Default cap is INT_MAX (VA-limited); a tighter value
	// comes from kame_pool_set_max_bytes.
	int c = s_region_count.fetch_add(1, std::memory_order_relaxed);
	if(c >= s_max_regions_cap.load(std::memory_order_relaxed)) {
		s_region_count.fetch_sub(1, std::memory_order_relaxed);
		return nullptr;
	}
	const size_t mmap_size = ALLOC_MIN_MMAP_SIZE;
	// MUST be ALLOC_MIN_MMAP_SIZE (32 MiB)-aligned: the §13 radix keys on
	// `p >> ALLOC_MIN_MMAP_SHIFT`, so a region's whole 32 MiB VA range
	// must sit in ONE radix slot, and `region_meta_of(p)` recovers the
	// base by masking off the low 25 bits.
	constexpr size_t kAlign = ALLOC_MIN_MMAP_SIZE;
#if defined __WIN32__ || defined WINDOWS || defined _WIN32
	char *p = static_cast<char *>(_aligned_malloc(mmap_size, kAlign));
	if( !p) {
		fprintf(stderr, "_aligned_malloc(%zu, %zu) failed.\n",
		        mmap_size, kAlign);
		s_region_count.fetch_sub(1, std::memory_order_relaxed);
		return nullptr;
	}
#else
	size_t total = mmap_size + kAlign;
	char *raw = static_cast<char *>(
	    mmap(0, total, PROT_READ | PROT_WRITE,
	         MAP_ANON | MAP_PRIVATE, -1, 0));
	if(raw == MAP_FAILED) {
		fprintf(stderr, "mmap() failed.\n");
		s_region_count.fetch_sub(1, std::memory_order_relaxed);
		return nullptr;
	}
	uintptr_t aligned =
	    ((uintptr_t)raw + kAlign - 1u) & ~(uintptr_t)(kAlign - 1u);
	char *p = reinterpret_cast<char *>(aligned);
	size_t prefix = p - raw;
	size_t suffix = total - prefix - mmap_size;
	if(prefix > 0) munmap(raw, prefix);
	if(suffix > 0) munmap(p + mmap_size, suffix);
	// (§35) Radix coverage guard (see large_va_raw_map): a region base the
	// radix can't index (≥ RADIX_VA_LIMIT = 2^48) would silently fail to
	// register, mis-routing its chunks' frees to libc.  Never fires under a
	// NULL-hint mmap on any known kernel; if it ever does, release the
	// region and fail the claim so the caller degrades to libc gracefully.
	if(__builtin_expect((uintptr_t)p >= RADIX_VA_LIMIT, 0)) {
		munmap(p, mmap_size);
		s_region_count.fetch_sub(1, std::memory_order_relaxed);
		return nullptr;
	}
	// (§14B / §75 G6a) Transparent-hugepage policy on the slot range (skip
	// the metadata page at offset 0).  The region is 32 MiB / 32 MiB-aligned
	// = 16 hugepages worth, ideal for the kernel's THP promoter on
	// TLB-bound HPC workloads with large working sets.
	//
	// THP is NOT the default (`KAME_THP_SYSTEM`), because the microbenchmark
	// pattern (1-2 chunks per region, tight loop, ≤ 1 MiB working set)
	// REGRESSES under THP: a freshly faulted hugepage zero-fills 2 MiB
	// of physical pages even though only a few hundred KiB is touched,
	// so the upfront cost dominates without TLB-pressure payback.
	// Measured single-thread microbench impact (Linux x86-64, THP =
	// madvise; pre-B vs +THP, 12-iter interleaved):
	//     16..64 B  : neutral / +1 %
	//     128/256 B : +5..7 %
	//     512..4 KB : −4..−13 %   (regressed sizes)
	//     8 KB+     : neutral
	// Real HPC workloads typically populate many chunks per region;
	// once the region's pages are mostly touched, THP reduces TLB
	// misses on the application's data access — independent of (and
	// not modeled by) the alloc/free hot path.
	//
	// The mirror policy `KAME_THP_NEVER` exists for realtime callers, where
	// that same 2 MiB zeroing is a first-touch latency spike and khugepaged's
	// collapse pass is an unrelated-thread stall — see
	// `kame_pool_set_thp_policy` for the full argument.  The policy is read
	// per region claim (rare, and it must be, since the policy is settable at
	// runtime and regions are created lazily).
	//
	// THP `/sys/kernel/mm/transparent_hugepage/enabled` must be `always` (for
	// KAME_THP_NEVER to have anything to suppress) or `madvise`/`always` (for
	// KAME_THP_ALWAYS to have effect); otherwise the call is a no-op, and we
	// ignore the return regardless.
#  if defined(__linux__) && defined(MADV_HUGEPAGE)
	{
		const int pol = thp_policy_resolved();
		if(pol == 1)
			(void)madvise(p + ALLOC_PAGE_SIZE,
			              mmap_size - ALLOC_PAGE_SIZE, MADV_HUGEPAGE);
#    if defined(MADV_NOHUGEPAGE)
		else if(pol == 2)
			(void)madvise(p + ALLOC_PAGE_SIZE,
			              mmap_size - ALLOC_PAGE_SIZE, MADV_NOHUGEPAGE);
#    endif
	}
#  endif
#endif
	// (§14C) Bind the region to this thread's NUMA node — physical pages
	// touched later will land on that node (instead of whichever node
	// allocates first under the default MPOL_LOCAL).  Cross-node access
	// stays correct; performance just degrades to remote-memory latency.
	// Use the mbind syscall directly to avoid a libnuma dependency.
	int my_node = numa_node_for_this_thread();
#if defined(__linux__) && defined(SYS_mbind)
	if(s_num_numa_nodes.load(std::memory_order_relaxed) > 1) {
		constexpr int MPOL_BIND = 2;
		unsigned long mask = 1ul << my_node;
		(void)syscall(SYS_mbind, p, (unsigned long)mmap_size,
		              MPOL_BIND, &mask, (unsigned long)(sizeof(mask) * 8),
		              0u);
		// Best-effort: failure (older kernel, non-NUMA build) is benign.
	}
#endif
	// Init the embedded metadata block (mmap zero-filled the first page,
	// so back_offset[*]=0, claim_bitmap[*]=0, dll_next=0, has_free=0).
	// Reserve unit 0 (the metadata lives there) and flag has_free, BEFORE
	// publishing the region via the list push (whose release carries this
	// init to walkers' acquire).
	RegionMeta *rm = region_meta(p);
	rm->claim_bitmap[0].store(BitmapWord(1), std::memory_order_relaxed);
	rm->has_free.store(1, std::memory_order_relaxed);
	rm->numa_node = (std::uint16_t)my_node;
	// Also before publishing: from then on other threads have blocks here, and
	// a write to every page would damage their data.
	if(prefault) {
		volatile char *b = p;
		for(std::size_t off = ALLOC_PAGE_SIZE; off < mmap_size;
		    off += ALLOC_PAGE_SIZE)
			b[off] = 0;
	}
	// Publish in the radix (presence) BEFORE the list push so a free of a
	// chunk in this region can never miss the lookup.
	radix_insert(p, (uint32_t)KAME_RADIX_POOL);
	// Push on the per-node push-only list (Treiber).  Regions never
	// unmap, so no ABA / reclamation.
	std::atomic<RegionMeta *> *head = &s_region_dll_heads[my_node];
	RegionMeta *old = head->load(std::memory_order_relaxed);
	do {
		rm->dll_next.store(old, std::memory_order_relaxed);
	} while( !head->compare_exchange_weak(
	             old, rm, std::memory_order_release,
	             std::memory_order_relaxed));
	// Activation banner (the allocator.h "sanity check").  Inline builds
	// (kame.app / kame.exe) always print — KAME developers rely on it to
	// confirm the pool is live.  The standalone drop-in dylib stays SILENT
	// by default: LD_PRELOAD consumers (mimalloc-bench, scripted A/Bs)
	// expect allocator silence on stderr.  So do the Windows tests that
	// compile this file in, since they define KAMEPOOLALLOC_DYLIB for its
	// load-time activation.  KAME_POOL_VERBOSE=1 re-enables it there.
#ifdef KAMEPOOLALLOC_DYLIB
	const bool s_banner = kame_pool_env().verbose;   // read at load (KamePoolEnv)
	if(s_banner)
#endif
	fprintf(stderr,
	    "Reserve swap space starting @ %p w/ len. of 0x%llxB (node %d).\n",
	    p, (unsigned long long)mmap_size, my_node);
	return rm;
}

// (§75) RT pre-reserve.  Creates `n` fresh regions up front so no RT-path
// allocation has to mmap one.  Goes through `mmap_new_region` — the fully
// published path (metadata init, radix_insert, region-list push) — so the
// regions are indistinguishable from lazily-created ones and are found by
// `claim_chunk`'s Pass 1.  Regions never unmap, so this is permanent.
//
// `prefault` additionally touches every slot page, converting the RT path's
// first-touch minor faults into startup cost.  It does NOT pre-claim chunks;
// `kame_pool_prewarm` does that (and reaches the radix / TLS-bootstrap paths
// too), so the usual recipe is prewarm alone, with this as the belt-and-
// braces option when the working-set size is known but its size classes are
// not.  Returns the number of regions actually created (< n on cap / OOM).
// (§75 / G6) Pin the pool's own regions into RAM, or release the pins.
//
// Why this exists as an allocator API at all: every other allocator leaves
// page pinning to the application, which then has only `mlockall(MCL_CURRENT |
// MCL_FUTURE)` — a blunt instrument that also pins every future mapping made
// by every non-realtime thread, so one background worker's large buffer can
// blow the RSS budget.  We keep a ledger of our own regions, so we can pin
// exactly the pool and nothing else.
//
// Bonus property worth knowing: `mlock` POPULATES the range, so locking also
// prefaults it — this subsumes `reserve_regions(prefault=true)` for the
// regions it covers.
//
// Only regions mapped at call time are covered (regions are push-only and
// never unmapped, so nothing here can dangle).  Call AFTER prewarm /
// reserve_regions; call again if the working set later grows.
std::size_t
PoolAllocatorBase::mlock_regions(bool lock) noexcept {
	std::size_t done = 0;
	for(int node = 0; node < KAME_MAX_NUMA_NODES; node++) {
		for(RegionMeta *rm = s_region_dll_heads[node].load(
		        std::memory_order_acquire);
		    rm; rm = rm->dll_next.load(std::memory_order_acquire)) {
			// region_meta() is a plain cast, so rm IS the region base.
			void *base = static_cast<void *>(rm);
			const std::size_t len = (std::size_t)ALLOC_MIN_MMAP_SIZE;
#if defined(__WIN32__) || defined(WINDOWS) || defined(_WIN32)
			// VirtualLock's working-set quota is per-process and small by
			// default; a failure here is the same "quota reached" signal as
			// RLIMIT_MEMLOCK, so treat it identically.
			if(lock ? VirtualLock(base, len) : VirtualUnlock(base, len))
				done += len;
			else
				return done;      // quota reached — report what we managed
#else
			if((lock ? mlock(base, len) : munlock(base, len)) == 0)
				done += len;
			else
				return done;      // RLIMIT_MEMLOCK reached — partial success
#endif
		}
	}
	return done;
}

// (§75 / G6a) Re-apply the current THP policy to every region that already
// exists.  Same walk as `mlock_regions` above, same reason it has to exist:
// regions are created LAZILY, so `mmap_new_region`'s per-claim advise only
// ever covers regions claimed AFTER the policy was set.  Without this pass a
// program that prewarms and then enables the policy — which is the normal
// realtime start-up order — would leave its whole working set on the kernel
// default.
//
// Returns the byte count advised (whole regions), so the caller can see that
// the walk reached something rather than trusting that a call was made.
// A `madvise` failure is skipped rather than fatal (an old kernel without
// MADV_NOHUGEPAGE returns EINVAL; nothing is broken, the advice just did not
// take), and the count reflects only what succeeded.
std::size_t
PoolAllocatorBase::thp_advise_regions(int policy) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE) && defined(MADV_NOHUGEPAGE)
	// KAME_THP_SYSTEM cannot be re-applied: Linux has no "clear" advice.
	// MADV_HUGEPAGE and MADV_NOHUGEPAGE each clear the other's VMA flag, but
	// neither restores the neutral state, so returning to the system default
	// on an already-advised region is impossible.  Report 0 rather than
	// pretending.  (New regions DO get the neutral treatment — no madvise at
	// all — so policy 0 is not a lie for them.)
	const int adv = (policy == 1) ? MADV_HUGEPAGE
	              : (policy == 2) ? MADV_NOHUGEPAGE : -1;
	if(adv < 0) return 0;
	std::size_t done = 0;
	for(int node = 0; node < KAME_MAX_NUMA_NODES; node++) {
		for(RegionMeta *rm = s_region_dll_heads[node].load(
		        std::memory_order_acquire);
		    rm; rm = rm->dll_next.load(std::memory_order_acquire)) {
			// region_meta() is a plain cast, so rm IS the region base.
			char *base = reinterpret_cast<char *>(rm);
			// Skip page 0 (the metadata page) exactly as mmap_new_region
			// does, so flipping the policy never reshapes the VMA split.
			const std::size_t len =
			    (std::size_t)ALLOC_MIN_MMAP_SIZE - ALLOC_PAGE_SIZE;
			if(madvise(base + ALLOC_PAGE_SIZE, len, adv) == 0)
				done += len;
		}
	}
	return done;
#else
	(void)policy;
	return 0;                     // no THP concept on this platform
#endif
}

unsigned
PoolAllocatorBase::reserve_regions(unsigned n, bool prefault) noexcept {
	unsigned made = 0;
	for(unsigned i = 0; i < n; i++) {
		if( !mmap_new_region(prefault)) break;   // region cap or mmap refusal
		made++;
	}
	return made;
}

// =====================================================================
// (§19/§21) Large-alloc tier — single-mmap, radix-registered, munmap-able,
//           with a per-thread LIFO recycle cache.
// =====================================================================
namespace {
// Raw 32-MiB-aligned mmap of `mmap_size` bytes.  Returns base or nullptr.
inline char *large_va_raw_map(std::size_t mmap_size) noexcept {
	// (§75) RT policy gate.  Safe to refuse: callers treat nullptr as "tier
	// unavailable" and fall through to the libc path.
	if( !rt_allow_new_mapping("large-tier mmap"))
		return nullptr;
#if defined(__WIN32__) || defined(WINDOWS) || defined(_WIN32)
	return static_cast<char *>(_aligned_malloc(mmap_size, ALLOC_MIN_MMAP_SIZE));
#else
	std::size_t total = mmap_size + ALLOC_MIN_MMAP_SIZE;
	char *raw = static_cast<char *>(
	    mmap(0, total, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0));
	if(raw == MAP_FAILED) return nullptr;
	uintptr_t aligned =
	    ((uintptr_t)raw + ALLOC_MIN_MMAP_SIZE - 1u) &
	    ~(uintptr_t)(ALLOC_MIN_MMAP_SIZE - 1u);
	char *base = reinterpret_cast<char *>(aligned);
	std::size_t prefix = base - raw;
	std::size_t suffix = total - prefix - mmap_size;
	if(prefix > 0) munmap(raw, prefix);
	if(suffix > 0) munmap(base + mmap_size, suffix);
	// (§35) Radix coverage guard: if the kernel placed us at a base the
	// radix can't index (≥ RADIX_VA_LIMIT = 2^48), registration would
	// silently fail and a later free of this block would mis-route to
	// libc.  A NULL-hint mmap stays inside the kernel DEFAULT_MAP_WINDOW
	// (≤ 2^47 x86-64 / ≤ 2^48 arm64) on every known OS, so this never
	// fires; if it ever did, release and let the caller fall back to libc.
	// Only the head base matters — huge spans' tail slots are unregistered.
	if(__builtin_expect((uintptr_t)base >= RADIX_VA_LIMIT, 0)) {
		munmap(base, mmap_size);
		return nullptr;
	}
	// (§75 / G6a) Same THP policy as the 32 MiB regions.  This tier needs it
	// MORE, not less: these spans are the largest and coldest memory the pool
	// hands out, above LRC_HI they are a fresh mmap on every allocation, and
	// they are 32 MiB-aligned — so under THP=always every one of their 2 MiB
	// spans faults as a hugepage, zeroing 2 MiB at a time.  Measured, that is
	// the single biggest first-touch spike the allocator can produce.
	// Unlike a region there is no metadata page to skip: the whole span is
	// the user's.  Nothing to re-advise later — the mapping is created and
	// destroyed per allocation, so it always sees the current policy.
#  if defined(__linux__) && defined(MADV_HUGEPAGE)
	{
		const int pol = thp_policy_resolved();
		if(pol == 1)
			(void)madvise(base, mmap_size, MADV_HUGEPAGE);
#    if defined(MADV_NOHUGEPAGE)
		else if(pol == 2)
			(void)madvise(base, mmap_size, MADV_NOHUGEPAGE);
#    endif
	}
#  endif
	return base;
#endif
}
inline void large_va_raw_unmap(char *base, std::size_t mmap_size) noexcept {
#if defined(__WIN32__) || defined(WINDOWS) || defined(_WIN32)
	(void)mmap_size;
	_aligned_free(base);
#else
	munmap(base, mmap_size);
#endif
}

// =====================================================================
// (§28) K-line log-slot large-recycle cache.  Supersedes the §25/§26
//       single-slot-per-band + ±10% band-scan layout.
// =====================================================================
// Layout: K_MAX independent K-arrays, each cache-line-aligned at the start.
// Within one array, all (N_MAX+1) idx slots are contiguous, indexed by idx.
//
//     g_lrc[k].slots[idx]   //  k ∈ [0, LRC_K_MAX), idx ∈ [0, LRC_N_MAX]
//                           //  alignas(CACHE_LINE) on each LrcKArray.
//
// Threads collide on the SAME (k, idx) pair only — never just from sharing a
// cache line via different k (different k-arrays start on different lines).
// push/pop walk K starting from `kame_owner_id() & (K-1)` so different
// threads probe DIFFERENT k first.
//
// 1:1 size-class rounding (NO band scan): a size maps to exactly one idx via
// `lrc_idx_natural`, then kind-clamped to `[0, LRC_CHUNK_BND]` for LRC_CHUNK
// and `(LRC_CHUNK_BND, LRC_N_MAX]` for LRC_MMAP, so the two tiers never
// share a slot — kind on pop is implied by idx alone.  The runtime
// `sz >= need` check absorbs the slight floor-rounding within a band.
//
// Indexing: 4 indices per octave starting at LRC_LO (= 256 KiB).
//   idx i ↔ nominal size 2^(i/4) × LRC_LO.
//   With LRC_N_MAX = 40, LRC_HI = LRC_LO × 2^10 = 256 MiB.
//   The chunk/mmap boundary is lrc_idx_natural(4 MiB) = LRC_CHUNK_BND = 16.
//
// Tunables (compile-time defaults; override via -D…):
//   LRC_N_MAX     = 40   ⇒ LRC_HI = 256 MiB (top size class).
//   LRC_K_MAX     = 256  ⇒ K slots per (idx, kind), must be a power of two.
//   LRC_N_MAX_L1  = 24   ⇒ per-thread L1 idx ceiling (≈ 16 MiB).
//   LRC_K_L1      = 32   ⇒ K slots per (idx, kind) in L1, power of two.
// Static memory: global ≈ 96 KiB (64-B cache lines) / 112 KiB (128-B lines);
// L1 ≈ 6.4 KiB / thread.  Caps above 256 MiB / per-thread > 16 MiB need a
// rebuild with larger LRC_*_MAX.
//
// (§35) LRC_N_MAX = 40 (was 32) so kame.app's 100 MB-class (and up to
// ~200 MB) image buffers stay in the warm recycle cache.  A 100 MB request
// maps to idx ≈ 33, a 200 MB one to idx ≈ 37 — BOUNDED bands well below the
// collapsing top slot (idx = LRC_N_MAX = 40, ≥ 256 MiB), so neither is
// subject to the unbounded-fit over-satisfaction that makes the very top slot
// pin RSS.  LRC_MMAP blocks in [32 MiB, 256 MiB] are multi-region spans (only
// the head 32-MiB radix slot registered); the 32–64 MiB sub-band has been
// span-cached since LRC_HI was first 64 MiB, so raising the ceiling to 256 MiB
// only widens an already-exercised path.  RSS is bounded solely by g_lrc_cap
// (default ~1 GiB ⇒ ~10 cached 100 MB blocks); raise it via
// kame_pool_set_max_bytes() for image-heavy runs.
//
// Block kinds (same as before):
//   - LRC_MMAP : region stays mapped, radix CLEARED on push (double-free
//                routes to libc), re-registered on reuse.  Release = munmap.
//   - LRC_CHUNK: units stay CLAIMED + chunk_header intact on push, payload
//                returned directly on reuse.  Release = deallocate_chunk.

#ifndef LRC_N_MAX
#define LRC_N_MAX 40
#endif
#ifndef LRC_K_MAX
#define LRC_K_MAX 256
#endif
#ifndef LRC_N_MAX_L1
#define LRC_N_MAX_L1 24
#endif
#ifndef LRC_K_L1
#define LRC_K_L1 32
#endif

static_assert(LRC_N_MAX % 4 == 0,
              "LRC_N_MAX must be a multiple of 4 (4 indices per octave)");
static_assert((LRC_K_MAX & (LRC_K_MAX - 1)) == 0,
              "LRC_K_MAX must be a power of two");
static_assert((LRC_K_L1 & (LRC_K_L1 - 1)) == 0,
              "LRC_K_L1 must be a power of two");
static_assert(LRC_N_MAX_L1 <= LRC_N_MAX,
              "L1 idx ceiling cannot exceed global");

constexpr int    LRC_LO_LOG2 = 18;                                    // log2(256 KiB)
constexpr std::size_t LRC_LO = (std::size_t)1 << LRC_LO_LOG2;         // = ALLOC_MIN_CHUNK_SIZE
static_assert(LRC_LO == (std::size_t)ALLOC_MIN_CHUNK_SIZE,
              "LRC_LO must equal ALLOC_MIN_CHUNK_SIZE");
constexpr std::size_t LRC_HI = LRC_LO << (LRC_N_MAX / 4);              // 256 MiB at LRC_N_MAX=40
// Chunk/mmap boundary in idx space.  lrc_idx_natural(ALLOC_MAX_CHUNK_SIZE).
constexpr int LRC_CHUNK_BND = 4 * (22 - LRC_LO_LOG2);                  // = 16 (log2(4 MiB)=22)
static_assert((std::size_t)1 << (LRC_LO_LOG2 + LRC_CHUNK_BND / 4)
              == (std::size_t)ALLOC_MAX_CHUNK_SIZE,
              "LRC_CHUNK_BND must equal lrc_idx_natural(ALLOC_MAX_CHUNK_SIZE)");

// Global L2: K_MAX independent K-arrays, each cache-line-aligned at start.
struct alignas(KAME_CACHE_LINE) LrcKArray {
    std::atomic<char *> slots[LRC_N_MAX + 1];
};
LrcKArray g_lrc[LRC_K_MAX];

// Pointer-width atomics so i486 (no CMPXCHG8B) doesn't need libatomic.
// On 32-bit, size_t = uint32_t = 4 GiB ceiling; the README's documented
// 32-bit cap is 3 GiB, so it fits with headroom.  64-bit unchanged.
// Isolated to its own cache line so L2 `g_lrc_bytes` updates do not false-share
// with `g_large_alloc_count` / `g_large_alloc_bytes` (or L1-hitting threads).
alignas(KAME_CACHE_LINE) std::atomic<size_t> g_lrc_bytes{0};
std::atomic<size_t> g_lrc_cap{(size_t)1 << 30};                       // ~1 GiB default

// idx = 4 * octave + 2-bit_mantissa, integer-only (no libm).
// Sizes [LRC_LO, LRC_HI) map to [0, LRC_N_MAX); LRC_HI and above clamp to LRC_N_MAX.
inline int lrc_idx_natural(std::size_t S) noexcept {
    if(S <= LRC_LO) return 0;
    if(S >= LRC_HI) return LRC_N_MAX;
    int msb = 63 - __builtin_clzll((unsigned long long)S);             // floor(log2 S)
    int octave = msb - LRC_LO_LOG2;                                    // ≥ 0
    int mantissa = (int)(((unsigned long long)S >> (msb - 2)) & 0x3u); // top 2 bits below MSB
    int i = 4 * octave + mantissa;
    if(i < 0) i = 0;
    if(i > LRC_N_MAX) i = LRC_N_MAX;
    return i;
}
// Kind-clamped idx: LRC_CHUNK fits in [0, LRC_CHUNK_BND]; LRC_MMAP in (LRC_CHUNK_BND, LRC_N_MAX].
// Guarantees a slot only ever holds one kind, so pop derives the meta layout
// from idx alone (`lrc_kind_from_idx`).
inline int lrc_idx(std::size_t S, unsigned kind) noexcept {
    int i = lrc_idx_natural(S);
    if(kind == (unsigned)LRC_CHUNK) { if(i > LRC_CHUNK_BND)     i = LRC_CHUNK_BND;     }
    else                            { if(i <= LRC_CHUNK_BND)    i = LRC_CHUNK_BND + 1; }
    return i;
}
// Kind implied by idx (for evict / drain — caller-passed kind absent).
inline unsigned lrc_kind_from_idx(int i) noexcept {
    return (i <= LRC_CHUNK_BND) ? (unsigned)LRC_CHUNK : (unsigned)LRC_MMAP;
}
// Real size of a cached block, read from its kind's meta.  Caller OWNS the
// block (taken via CAS) — this is own-then-read, NOT a peek, so it cannot
// race a concurrent release/munmap.
inline std::size_t lrc_block_size(char *base, unsigned kind) noexcept {
    if(kind == (unsigned)LRC_CHUNK)
        return (std::size_t)*reinterpret_cast<std::uint64_t *>(base + ALLOC_CHUNK_HEADER_DEDICATED_SIZE_OFFSET);
    return PoolAllocatorBase::large_alloc_meta_of(base)->mmap_size;
}
// Release a block per its kind (both touch only global state — bitmap+madvise
// for CHUNK, munmap for MMAP — never any allocator TLS).
inline void lrc_release(char *base, std::size_t size, unsigned kind) noexcept {
    if(kind == (unsigned)LRC_CHUNK) PoolAllocatorBase::recycle_release_chunk(base, size);
    else                            large_va_raw_unmap(base, size);
}
// kstart: thread-unique starting K offset for push/pop loops.  Reuses
// `kame_owner_id()` (already IE-TLS-cached, allocated on first allocator use
// from a global atomic counter — see top of file) so this introduces no new
// global state or TLS variable.  Post-teardown or pre-init threads use slot 0
// via `kame_page_or_null()` so teardown frees never enter `kame_page_cold()`.
inline int lrc_kstart_g() noexcept {
    KameTlsPage *pg = kame_page_or_null();
    if(__builtin_expect(pg == nullptr || pg->torn_down != 0u, 0))
        return 0;
    uint32_t id = pg->owner_id;
    if(__builtin_expect(id == 0u, 0))
        id = kame_owner_id();
    return (int)(id & (LRC_K_MAX - 1));
}
// =====================================================================
// Per-thread L1 in front of the global L2 cache (§28, demand-gated).
// =====================================================================
// Same K-major shape as the global cache, but in TLS.  Per-thread: no
// atomics, no false-sharing concern, but the structure is symmetric for
// readability.  Both LRC_CHUNK and LRC_MMAP enter L1 ONLY when:
//   (a) `idx <= cut_idx` (the per-thread byte-budget cut, set at arm and
//       encoded as `cut_idx + 1` in `KameTlsPage::lrc_l1_mask` bits 26..30), AND
//   (b) bit `idx` (`0..24`) is set in `KameTlsPage::lrc_l1_mask`, which opens
//       on demand when THIS thread actually requests `idx` in `l1_pop_fit`.
//
// Demand gating closes asymmetric producer/consumer stranding (e.g. an asset-
// streaming thread allocating 1..32 MiB while a game/render thread only
// allocates <= 64 KiB and frees the streamed blocks): unrequested bands bypass
// the consumer's private L1 and go directly to the shared global L2 where the
// producer reuses them immediately and `g_lrc_cap` / `lrc_lazy_mmap_one()`
// bound total residency.  Pure consumer threads never even arm `l1_base()`,
// avoiding `g_lrc_l1_threads` inflation for real allocators.
//
// Hot-path TLS model (§23 + §hot-tls): `tls_l1_storage` is plain `__thread` (GD,
// 6.4 KiB/thread).  Both its base (`lrc_l1`) and the packed control/demand word
// (`lrc_l1_mask`) live in `KameTlsPage` (`kame_page()`), so `l1_pop_fit` and
// `l1_push` pay zero `_tlv_get_addr` (macOS) or `_tls_index` (Windows) calls on
// L1 hits and over-cut L2 misses alike.

constexpr uintptr_t LRC_L1_MMAP_ANY_MASK =
    (((uintptr_t)1u << (unsigned)(LRC_N_MAX_L1 - LRC_CHUNK_BND)) - 1u)
    << (unsigned)(LRC_CHUNK_BND + 1);                                   // bits 17..24
constexpr uintptr_t LRC_L1_MMAP_DEMAND_BIT =
    (uintptr_t)1u << (unsigned)(LRC_N_MAX_L1 + 1);                      // bit 25 (>LRC_N_MAX_L1)
constexpr unsigned  LRC_L1_CUT_SHIFT = (unsigned)(LRC_N_MAX_L1 + 2);    // bit 26
constexpr uintptr_t LRC_L1_CUT_MASK  = (uintptr_t)0x1Fu << LRC_L1_CUT_SHIFT;
static_assert(LRC_N_MAX_L1 == 24
              && LRC_L1_CUT_SHIFT + 5u <= sizeof(uintptr_t) * 8u,
              "L1 demand bits (0..24), MMAP >L1 demand bit (25), and 5-bit "
              "cut+1 (26..30) must fit inside uintptr_t (ILP32 + LP64)");

struct L1KArray {
    char *slots[LRC_N_MAX_L1 + 1];     // 25 char* = 200 B (no alignas — TLS)
};
struct L1Storage {
    L1KArray rows[LRC_K_L1];           // 32 × 200 = 6.4 KiB / thread
    unsigned k_eff;                    // per-thread effective K depth in [1, LRC_K_L1]
};
ALLOC_TLS    L1Storage tls_l1_storage;            // IE on ELF (§tls-ie), GD elsewhere
ALLOC_TLS_IE L1KArray *tls_l1         = nullptr;  // cached &tls_l1_storage.rows[0] (IE)
// (teardown) Set true by `l1_drain()` once this thread's L1 has been flushed
// to the global L2 at thread exit.  A large/dedicated free arriving AFTER the
// drain — e.g. from a pthread_key destructor freeing an XThreadLocal buffer,
// which glibc runs AFTER the C++ thread_local `l1_drain` dtor — must NOT
// repopulate the L1: nothing will flush it again, so the block's units stay
// claimed forever (unbounded thread-exit stranding, see
// tests/alloc_thread_exit_free_test.cpp scenario B).  `l1_drain()` zeroes
// `g_tls_page.lrc_l1_mask` (`cut_p1 == 0`) and sets `s_l1_drained = true` so
// `l1_push` refuses off the page mask and `l1_arm_and_open_cold` refuses re-arm.
ALLOC_TLS_IE bool      s_l1_drained   = false;

// Live count of threads that have armed an L1.  Sloppy by design — each
// thread keeps the cut it computed at arm time; the global L2 cap is the
// hard ceiling (plan B).  Decremented at thread exit by `l1_drain`.
std::atomic<int> g_lrc_l1_threads{0};

void l1_drain() noexcept;   // fwd (defined after global_push)
// Drain sentinel — empty thread_local whose dtor flushes L1 to global at
// thread exit AND decrements the armed-thread count.  Split-storage (§23):
// the DATA is IE-TLS; this carries only the C++ destructor.
struct L1Drain { void touch() noexcept {} ~L1Drain() noexcept { l1_drain(); } };
thread_local L1Drain tls_l1_drain ALLOC_TLS_IE_ATTR;   // (§tls-ie)

// Materialise the L1 base (one-time per thread on first `l1_pop_fit` within
// `[0, LRC_N_MAX_L1]`: cache the GD array address, compute the per-thread
// effective K depth and index cut, ensure `owner_id` is assigned for
// `kstart`, encode `cut_idx + 1` in `g_tls_page.lrc_l1_mask`, and arm drain).
//
// Two-phase budget derivation (mirrors §28's two-phase eviction: reduce K
// depth before dropping size classes so the chunk tier [0, LRC_CHUNK_BND]
// stays in L1 at high thread counts while strictly bounding aggregate L1 RSS
// by g_lrc_cap):
//   per_thread = g_lrc_cap / live_threads
//   k_eff      = clamp(per_thread / ALLOC_MAX_CHUNK_SIZE, 1, LRC_K_L1)
//   cut_size   = per_thread / k_eff
//   cut_idx    = (cut_size < LRC_LO) ? -1
//                : min(lrc_idx_natural(cut_size), LRC_N_MAX_L1)
// Since k_eff * cut_size <= per_thread for every live_threads >= 1 and every
// g_lrc_cap >= 0, each thread's L1 holds at most per_thread bytes in its top
// admitted class (and geometric-sum dominated across smaller classes), keeping
// the aggregate L1 footprint within g_lrc_cap.  At the 1 GiB default cap:
//   - n = 1..8   : k_eff = 32, cut_size = 32..4 MiB (unchanged).
//   - n = 9..256 : k_eff scales down from 28 to 1 so cut_size >= 4 MiB and
//                  every chunk-tier class (<= 4 MiB, idx <= 16, including
//                  1 MiB at idx 9) remains L1-eligible; excess blocks past
//                  k_eff spill to the byte-capped global L2.
//   - per_thread < 4 MiB : k_eff = 1 and cut_idx drops larger classes first
//                          (or disables L1 with cut_idx = -1 when < 256 KiB).
// Kind-agnostic — both LRC_CHUNK and LRC_MMAP fight for the same idx budget;
// individual indices within `[0, cut_idx]` open lazily in
// `g_tls_page.lrc_l1_mask` when this thread requests them.
inline L1KArray *l1_base() noexcept {
    L1KArray *l1 = tls_l1;
    if(__builtin_expect(l1 == nullptr, 0)) {
        l1 = tls_l1 = &tls_l1_storage.rows[0];
        int n = g_lrc_l1_threads.fetch_add(1, std::memory_order_relaxed) + 1;
        size_t per_thread = g_lrc_cap.load(std::memory_order_relaxed) / (size_t)n;
        unsigned k_eff = (unsigned)(per_thread / (size_t)ALLOC_MAX_CHUNK_SIZE);
        if(k_eff < 1u) k_eff = 1u;
        else if(k_eff > (unsigned)LRC_K_L1) k_eff = (unsigned)LRC_K_L1;
        std::size_t cut_size = per_thread / k_eff;
        int cut_idx = (cut_size < LRC_LO) ? -1 : lrc_idx_natural(cut_size);
        if(cut_idx > LRC_N_MAX_L1) cut_idx = LRC_N_MAX_L1;
        tls_l1_storage.k_eff = k_eff;
        (void)kame_owner_id();
        // (§ded-fast / §28) Store L1 pointer and encoded `cut_idx + 1` in the
        // thread's own page by name, where `l1_drain()` zeroes them (preserving
        // any non-L1 flag bits already set on the page).  The fast paths read
        // k_eff off the L1 itself (L1Storage), not off the page.
        g_tls_page.lrc_l1 = l1;
        g_tls_page.lrc_l1_mask =
            (g_tls_page.lrc_l1_mask & LRC_L1_MMAP_DEMAND_BIT)
            | ((uintptr_t)(unsigned)(cut_idx + 1) << LRC_L1_CUT_SHIFT);
        tls_l1_drain.touch();                                          // arm thread-exit drain
    }
    return l1;
}

KAME_NOINLINE char *l1_arm_and_open_cold(KameTlsPage *pg, int idx) noexcept {
    // Post-~L1Drain destructor allocating above 32 KiB must not re-arm a second
    // L1 that nothing drains or count the thread twice in `g_lrc_l1_threads`.
    if(s_l1_drained) return nullptr;
    (void)l1_base();
    uintptr_t mask = pg->lrc_l1_mask;
    unsigned cut_p1 = (unsigned)((mask >> LRC_L1_CUT_SHIFT) & 0x1Fu);
    if((unsigned)idx < cut_p1)
        pg->lrc_l1_mask = mask | ((uintptr_t)1u << (unsigned)idx);
    else if(idx > LRC_CHUNK_BND)
        pg->lrc_l1_mask = mask | LRC_L1_MMAP_DEMAND_BIT;
    return nullptr;
}

// ---- L1 (per-thread, no atomics) ----
// Pop a fitting block from this thread's L1 at (kstart…kstart+k_eff), or
// nullptr.  Single owner ⇒ plain loads/stores, no CAS, zero TLV calls on
// armed threads.
inline char *l1_pop_fit(std::size_t need, unsigned kind) noexcept {
    // Calling `kame_page()` first plants the fast-TSD slot on a thread's first
    // large allocation (even when `idx > LRC_N_MAX_L1`, so `lrc_kstart_g()` and
    // `recycle_pop_fit` see a live page) and rejects torn-down threads without
    // touching TLV storage on macOS.
    KameTlsPage *pg = kame_page();
    if(__builtin_expect(pg->torn_down != 0u, 0)) return nullptr;
    int idx = lrc_idx(need, kind);
    uintptr_t mask = pg->lrc_l1_mask;
    if((unsigned)idx > (unsigned)LRC_N_MAX_L1) {
        if(__builtin_expect((mask & LRC_L1_MMAP_DEMAND_BIT) == 0u, 0))
            pg->lrc_l1_mask = mask | LRC_L1_MMAP_DEMAND_BIT;
        return nullptr;
    }
    const uintptr_t bit = (uintptr_t)1u << (unsigned)idx;
    if(__builtin_expect((mask & bit) == 0u, 0)) {
        unsigned cut_p1 = (unsigned)((mask >> LRC_L1_CUT_SHIFT) & 0x1Fu);
        if(cut_p1 == 0u)
            return l1_arm_and_open_cold(pg, idx);
        if((unsigned)idx >= cut_p1) {
            if(kind == (unsigned)LRC_MMAP && (mask & LRC_L1_MMAP_DEMAND_BIT) == 0u)
                pg->lrc_l1_mask = mask | LRC_L1_MMAP_DEMAND_BIT;
            return nullptr;                                            // over per-thread cut
        }
        // First request for `idx <= cut_idx` on an already-armed thread (or
        // first since `kame_pool_trim`): open `idx` and skip scanning 32 empty slots.
        pg->lrc_l1_mask = mask | bit;
        return nullptr;
    }
    L1KArray *l1 = static_cast<L1KArray *>(pg->lrc_l1);
    int kstart = (int)(pg->owner_id & (LRC_K_L1 - 1));
    const unsigned k_eff = reinterpret_cast<const L1Storage *>(l1)->k_eff;
    unsigned kk = 0;
    do {
        int k = (kstart + (int)kk) & (LRC_K_L1 - 1);
        char *b = l1[k].slots[idx];
        if( !b) continue;
        std::size_t sz = lrc_block_size(b, kind);
        if(sz >= need) {                                               // VERIFY size (band approx)
            l1[k].slots[idx] = nullptr;
            return b;
        }
        // too small for this need — leave it; a smaller request reuses it.
    } while(++kk < k_eff);
    return nullptr;
}
// Cache a block in this thread's L1 at the first empty (k, idx) starting
// from kstart across the thread's effective k_eff slots.  Refused when this
// thread has never requested `idx` (→ global), when idx > LRC_N_MAX_L1 / cut
// (→ global), when drained/torn-down (→ global), or when all k_eff slots are
// occupied (→ global).  Pure consumers have `lrc_l1_mask == 0` (or null
// fast-TSD slot) and return immediately without instantiating
// `tls_l1_storage` or incrementing `g_lrc_l1_threads`.
inline bool l1_push(char *base, std::size_t size, unsigned kind) noexcept {
    KameTlsPage *pg = kame_page_or_null();
    if(__builtin_expect(pg == nullptr || pg->torn_down != 0u, 0)) return false;
    const uintptr_t mask = pg->lrc_l1_mask;
    int idx = lrc_idx(size, kind);
    if((unsigned)idx > (unsigned)LRC_N_MAX_L1 || ((mask >> (unsigned)idx) & 1u) == 0u)
        return false;
    L1KArray *l1 = static_cast<L1KArray *>(pg->lrc_l1);
    int kstart = (int)(pg->owner_id & (LRC_K_L1 - 1));
    const unsigned k_eff = reinterpret_cast<const L1Storage *>(l1)->k_eff;
    unsigned kk = 0;
    do {
        int k = (kstart + (int)kk) & (LRC_K_L1 - 1);
        if( !l1[k].slots[idx]) {
            l1[k].slots[idx] = base;
            return true;
        }
    } while(++kk < k_eff);
    return false;
}

// ---- Global L2 (shared, lock-free) ----
// Push to the global cache only (no L1 step).  Used both by `recycle_push`'s
// L1-miss path and by `l1_drain` to flush survivors at thread exit.
inline bool global_push(char *base, std::size_t size, unsigned kind) noexcept {
    if(g_lrc_bytes.load(std::memory_order_relaxed) + size
       > g_lrc_cap.load(std::memory_order_relaxed))
        return false;                                                  // over cap → caller releases
    int idx = lrc_idx(size, kind);
    int kstart = lrc_kstart_g();
    for(int kk = 0; kk < LRC_K_MAX; kk++) {
        int k = (kstart + kk) & (LRC_K_MAX - 1);
        char *expected = nullptr;
        if(g_lrc[k].slots[idx].compare_exchange_weak(
               expected, base, std::memory_order_acq_rel)) {
            g_lrc_bytes.fetch_add(size, std::memory_order_relaxed);
            return true;
        }
        // weak: spurious / occupied → next k
    }
    return false;                                                      // all K full → caller releases
}
// Pop a fitting block from the global cache, weak-CAS each slot (own-then-
// read-size) until a fit; livelock-free (bounded K iterations, no inner retry).
inline char *global_pop_fit(std::size_t need, unsigned kind) noexcept {
    int idx = lrc_idx(need, kind);
    int kstart = lrc_kstart_g();
    for(int kk = 0; kk < LRC_K_MAX; kk++) {
        int k = (kstart + kk) & (LRC_K_MAX - 1);
        char *b = g_lrc[k].slots[idx].load(std::memory_order_acquire);
        if( !b) continue;
        if( !g_lrc[k].slots[idx].compare_exchange_weak(
                 b, nullptr, std::memory_order_acq_rel))
            continue;                                                  // weak: spurious / taken → next k
        std::size_t sz = lrc_block_size(b, kind);                      // own it now → safe meta read
        g_lrc_bytes.fetch_sub(sz, std::memory_order_relaxed);
        if(sz >= need) return b;                                       // VERIFY size
        // too small (sub-band rounding): one put-back, else release
        char *exp = nullptr;
        if(g_lrc[k].slots[idx].compare_exchange_weak(
               exp, b, std::memory_order_acq_rel))
            g_lrc_bytes.fetch_add(sz, std::memory_order_relaxed);
        else
            lrc_release(b, sz, kind);
    }
    return nullptr;
}

// Public entry points: L1 first, then global.
inline char *recycle_pop_fit(std::size_t need, unsigned kind) noexcept {
    if(char *b = l1_pop_fit(need, kind)) return b;
    return global_pop_fit(need, kind);
}

// (§28.1) Amortised lazy drain of the global MMAP-tier cache.  Called on
// MMAP-tier allocator threads (L2-spilling `recycle_push(LRC_MMAP)` on threads
// that have allocated `LRC_MMAP`, plus cold L2 misses in `allocate_large_va`;
// never on pure consumer/frame threads that only free cross-thread streamed
// blocks nor inside `rt_defer_active()`).  If at least `g_lrc_lazy_interval_ns`
// has passed since this thread's last tick, re-stamp the TLS clock and try ONE
// slot at the per-thread cursor: strong-CAS-take it and release the block if
// occupied, nothing if empty.  Cursor advances every tick whether or not a
// release happens, so the entire MMAP-slot space is swept over time.
//
// (§28.3) Lazy-drain interval — runtime-tunable + zero-allocation auto-tune:
// Default 10 ms; on the first real lazy-drain `munmap` (`lrc_release`), we
// time that actual unmap (normalised to a 32 MiB span) and store
// `clamp(20 × munmap_32m_ns, 10 ms .. 1 s)` (raise-only, INV-19) so worst-case
// per-thread wallclock spent inside lazy-tick munmaps stays ≤ 5 % without
// allocating or faulting a synthetic 32 MiB probe buffer on first free.
// Override via `kame_pool_set_lazy_drain_interval_ms()` or `KAME_POOL_AUTO_TUNE=0`.
constexpr std::int64_t LRC_LAZY_INTERVAL_DEFAULT_NS = 10LL * 1000 * 1000;
// Lazy-drain interval (ns) — plain int64 + volatile, NOT std::atomic (no-DCAS:
// an atomic<int64_t> would force CMPXCHG8B / libatomic on 32-bit targets).
volatile std::int64_t g_lrc_lazy_interval_ns = LRC_LAZY_INTERVAL_DEFAULT_NS;
std::atomic<bool>         g_lazy_auto_tune_done{false};

ALLOC_TLS_IE std::int64_t tls_lazy_last_ns = 0;                     // 0 = epoch ⇒ first tick fires
ALLOC_TLS_IE int          tls_lazy_cursor  = 0;                     // position in the MMAP-slot sweep

static void lrc_record_auto_tune_sample(std::size_t sz, std::int64_t munmap_ns) noexcept {
#if !(defined(__WIN32__) || defined(WINDOWS) || defined(_WIN32))
    bool exp = false;
    if( !g_lazy_auto_tune_done.compare_exchange_strong(
             exp, true, std::memory_order_acq_rel))
        return;
    if(kame_pool_env().auto_tune_off) return;   // KAME_POOL_AUTO_TUNE=0, read at load (KamePoolEnv)
    if(munmap_ns <= 0 || sz == 0) return;

    constexpr std::size_t REF_SZ = (std::size_t)32 * 1024 * 1024;
    std::int64_t scaled_ns = (sz < REF_SZ)
        ? (munmap_ns * (std::int64_t)((REF_SZ + sz - 1u) / sz))
        : munmap_ns;
    std::int64_t interval = 20 * scaled_ns;
    if(interval <= LRC_LAZY_INTERVAL_DEFAULT_NS) return;            // INV-19: raise-only
    if(interval > 1000000000LL) interval = 1000000000LL;            // 1 s ceiling
    g_lrc_lazy_interval_ns = interval;
#else
    (void)sz;
    (void)munmap_ns;
#endif
}

KAME_NOINLINE void lrc_lazy_mmap_sweep_cold(std::int64_t now_ns) noexcept {
    tls_lazy_last_ns = now_ns;
    // Check RT deferral here (at most once per 10 ms interval) so non-RT L2
    // loops never pay a TLV thunk (`g_rt_thread`) between ticks, while RT
    // threads advance `tls_lazy_last_ns` and return without unmapping.
    if(__builtin_expect(rt_defer_active(), 0)) return;

    // MMAP-tier slots are at idx (LRC_CHUNK_BND, LRC_N_MAX] across all K.
    constexpr int LRC_MMAP_IDX_COUNT = LRC_N_MAX - LRC_CHUNK_BND;
    constexpr int LRC_MMAP_SLOT_TOTAL = LRC_MMAP_IDX_COUNT * LRC_K_MAX;
    static_assert((LRC_K_MAX & (LRC_K_MAX - 1)) == 0,
                  "LRC_K_MAX must be a power of two for the mask below");

    int pos = tls_lazy_cursor;
    if(pos < 0 || pos >= LRC_MMAP_SLOT_TOTAL) pos = 0;
    int idx = LRC_CHUNK_BND + 1 + (pos / LRC_K_MAX);
    int k   = pos & (LRC_K_MAX - 1);
    int nxt = pos + 1;
    if(nxt >= LRC_MMAP_SLOT_TOTAL) nxt = 0;
    tls_lazy_cursor = nxt;

    char *b = g_lrc[k].slots[idx].load(std::memory_order_acquire);
    if( !b) return;
    if( !g_lrc[k].slots[idx].compare_exchange_strong(
             b, nullptr, std::memory_order_acq_rel))
        return;                                                    // racing pop/push took it
    std::size_t sz = lrc_block_size(b, (unsigned)LRC_MMAP);
    g_lrc_bytes.fetch_sub(sz, std::memory_order_relaxed);
    if( !g_lazy_auto_tune_done.load(std::memory_order_acquire)) {
        auto t0 = std::chrono::steady_clock::now();
        lrc_release(b, sz, (unsigned)LRC_MMAP);
        std::int64_t dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0).count();
        lrc_record_auto_tune_sample(sz, dt);
    } else {
        lrc_release(b, sz, (unsigned)LRC_MMAP);
    }
}

KAME_ALWAYS_INLINE void lrc_lazy_mmap_one() noexcept {
    auto now = std::chrono::steady_clock::now();
    std::int64_t now_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            now.time_since_epoch()).count();
    if(__builtin_expect(now_ns - tls_lazy_last_ns >= g_lrc_lazy_interval_ns, 0))
        lrc_lazy_mmap_sweep_cold(now_ns);
}

inline bool recycle_push(char *base, std::size_t size, unsigned kind) noexcept {
    if(l1_push(base, size, kind)) return true;
    bool ok = global_push(base, size, kind);
    if(kind == (unsigned)LRC_MMAP) {
        KameTlsPage *pg = kame_page_or_null();
        if(__builtin_expect(pg != nullptr && pg->torn_down == 0u, 1)
           && (pg->lrc_l1_mask & (LRC_L1_MMAP_ANY_MASK | LRC_L1_MMAP_DEMAND_BIT)) != 0u)
            lrc_lazy_mmap_one();                      // §28.1 amortised drain on MMAP allocators
    }
    return ok;
}

// Thread-exit drain: flush every L1 entry to the global cache (push;
// release on refusal).  Touches only global state + per-block release —
// no allocator TLS — so it is safe in any TLS destruction order.
void l1_drain() noexcept {
    L1KArray *l1 = tls_l1;
    if( !l1) return;                                                   // L1 never used on this thread
    // (§ded-fast) Disarm the page's copy first, so no fast path pushes into
    // or pops from an L1 that is being, or has been, flushed.  The thread's
    // OWN page by name, where l1_base() put the copy -- not kame_page(),
    // which on macOS answers whatever the fast-TSD slot holds (the shared
    // teardown sentinel once the allocator cleanup ran, null if the slot was
    // cleared), so the disarm cannot depend on the order of thread exit.
    // The page lives in the same thread storage as `tls_l1`, read above.
    g_tls_page.lrc_l1 = nullptr;
    g_tls_page.lrc_l1_mask = 0;
    for(int k = 0; k < LRC_K_L1; k++) {
        for(int idx = 0; idx <= LRC_N_MAX_L1; idx++) {
            char *b = l1[k].slots[idx];
            if( !b) continue;
            l1[k].slots[idx] = nullptr;
            unsigned kind = lrc_kind_from_idx(idx);
            std::size_t sz = lrc_block_size(b, kind);
            if( !global_push(b, sz, kind))
                lrc_release(b, sz, kind);
        }
    }
    // (teardown) Block any later l1_push from this thread (e.g. a pthread_key
    // dtor's large/dedicated free, which runs after this C++ thread_local
    // dtor): the L1 will not be drained again, so a refill would strand the
    // block.  Post-drain frees route to global_push / direct release.
    s_l1_drained = true;
    tls_l1 = nullptr;          // defensive: force l1_base re-arm if ever re-used
    // Track LIVE concurrency, not cumulative spawns — otherwise a long-
    // running process that churns short-lived threads would drive the
    // count (and every new thread's cut) toward zero.  Sloppy (a thread
    // keeps the cut it computed at arm time); the global L2 cap is the
    // hard ceiling (plan B).
    g_lrc_l1_threads.fetch_sub(1, std::memory_order_relaxed);
}
// (§22) Definitions of the forward-declared helpers used by the earlier
// §15 dedicated-chunk paths (allocate_dedicated_chunk / deallocate).
char *large_recycle_pop(std::size_t need, unsigned kind) noexcept {
	return recycle_pop_fit(need, kind);
}
bool large_recycle_push(char *base, std::size_t size, unsigned kind) noexcept {
	return recycle_push(base, size, kind);
}

// =====================================================================
// (§ded-fast) Fast paths of the dedicated tier (32 KiB < size ≤ 4 MiB − K_MAX)
// =====================================================================
// A thread that mallocs and frees a dedicated-tier block in a loop uses one
// L1 slot over and over, but reached it through the general machinery: a
// 64 KiB malloc + free ran ~290 instructions (gcc, x86-64; a 16 KiB pair
// runs ~94) -- six calls deep to allocate_dedicated_chunk, then
// recycle_pop_fit, then a re-stamp of the back_offset bytes and four header
// words the block already held; on free the lean `deallocate` declined
// (a dedicated chunk's owner slot is 0) and deallocate_cold re-derived the
// chunk before recycle_push.  The L1's thread_locals cost a
// `_tlv_get_addr` call each on macOS and a `_tls_index` walk each on
// Windows, where recycle_pop_fit also saved and restored eight xmm
// registers (the Win64 ABI's callee-saved six to fifteen) for the
// vectorised L2 loop inlined into it.
//
// These paths read the L1 off the page the caller already holds
// (KameTlsPage::lrc_l1 / lrc_l1_mask) and touch nothing else: an L1 index
// that is unarmed, drained, over the budget cut, or never requested on this
// thread has its bit clear in `lrc_l1_mask`, a torn-down thread is turned
// away first, and anything they cannot do -- an empty L1 on pop, a block of
// bucket origin -- goes to the general path, while unrequested / overflow
// dedicated frees go straight to `deallocate_dedicated_l2` (global L2).  They
// keep the L1's layout and semantics exactly (chunk_base stored, same
// index, same order of slots from the thread's start), so l1_pop_fit,
// l1_push, l1_drain and kame_pool_trim see the same cache.

// The slot scans below stay loops: unrolled, as clang does the free's, the
// 32 probes are a kilobyte of code for a hit that, in a steady loop, is the
// first.
#if defined(__clang__)
#  define KAME_LRC_NO_UNROLL _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
#  define KAME_LRC_NO_UNROLL _Pragma("GCC unroll 1")
#else
#  define KAME_LRC_NO_UNROLL
#endif

// L1 index of an N-unit dedicated chunk -- lrc_idx(N << ALLOC_MIN_CHUNK_SHIFT,
// LRC_CHUNK) -- for N = 1..ALLOC_MAX_CHUNK_UNITS: a load where lrc_idx is a
// count of leading zeros and a dozen operations (a software one on MSVC).
constexpr int lrc_chunk_idx_of_units(unsigned units) noexcept {
    const std::size_t s = (std::size_t)units << LRC_LO_LOG2;
    if(s <= LRC_LO) return 0;
    int msb = LRC_LO_LOG2;
    while(((std::size_t)1 << (msb + 1)) <= s) ++msb;
    const int i = 4 * (msb - LRC_LO_LOG2) + (int)((s >> (msb - 2)) & 0x3u);
    return (i > LRC_CHUNK_BND) ? LRC_CHUNK_BND : i;
}
struct LrcChunkIdxTable { std::uint8_t of_units[ALLOC_MAX_CHUNK_UNITS + 1]; };
constexpr LrcChunkIdxTable make_lrc_chunk_idx_table() noexcept {
    LrcChunkIdxTable t{};
    for(unsigned u = 1; u <= (unsigned)ALLOC_MAX_CHUNK_UNITS; ++u)
        t.of_units[u] = (std::uint8_t)lrc_chunk_idx_of_units(u);
    return t;
}
constexpr LrcChunkIdxTable kLrcChunkIdx = make_lrc_chunk_idx_table();
static_assert(kLrcChunkIdx.of_units[1] == 0 && kLrcChunkIdx.of_units[2] == 4
              && kLrcChunkIdx.of_units[3] == 6 && kLrcChunkIdx.of_units[8] == 12
              && kLrcChunkIdx.of_units[9] == 12
              && kLrcChunkIdx.of_units[ALLOC_MAX_CHUNK_UNITS] == LRC_CHUNK_BND,
              "the units -> L1 index table must follow lrc_idx_natural");

// A dedicated-origin block: size_info still holds the DEDICATED sentinel
// (see allocate_dedicated_chunk's recycled branch for what that implies).
inline bool lrc_dedicated_origin(const char *chunk_base) noexcept {
    return static_cast<std::uint32_t>(*reinterpret_cast<const std::uint64_t *>(
               chunk_base + ALLOC_CHUNK_HEADER_SIZE_INFO_OFFSET))
           == ALLOC_CHUNK_DEDICATED_SIZEINFO;
}

// The hit: a dedicated-origin block of `size`'s class in this thread's L1,
// returned as the payload; nullptr for everything else.  The caller
// guarantees ALLOC_MAX_BUCKETED_SIZE < size ≤ ALLOC_MAX_CHUNK_SIZE − K_MAX,
// so 1 ≤ units ≤ ALLOC_MAX_CHUNK_UNITS.  No g_sys_image_loaded test: an armed
// L1 means the pool was active, and the flag is never cleared.
KAME_ALWAYS_INLINE char *dedicated_l1_pop(std::size_t size) noexcept {
    KameTlsPage *pg = kame_page_or_null();
    if(__builtin_expect(pg == nullptr || pg->torn_down != 0u, 0))
        return nullptr;
    const unsigned units = static_cast<unsigned>(
        (size + (std::size_t)ALLOC_CHUNK_K_MAX + (std::size_t)ALLOC_MIN_CHUNK_SIZE - 1u)
        >> ALLOC_MIN_CHUNK_SHIFT);
    const unsigned idx = kLrcChunkIdx.of_units[units];
    assert(units >= 1u && units <= (unsigned)ALLOC_MAX_CHUNK_UNITS);
    assert((int)idx == lrc_idx((std::size_t)units << ALLOC_MIN_CHUNK_SHIFT, LRC_CHUNK));
    if(((pg->lrc_l1_mask >> idx) & 1u) == 0u)           // unarmed / drained / over cut / unrequested
        return nullptr;
    L1KArray *l1 = static_cast<L1KArray *>(pg->lrc_l1);
    const std::size_t need = (std::size_t)units << ALLOC_MIN_CHUNK_SHIFT;
    const unsigned kstart = pg->owner_id;                // lrc_kstart_l1()'s start
    const unsigned k_eff = reinterpret_cast<const L1Storage *>(l1)->k_eff;
    unsigned kk = 0;
    KAME_LRC_NO_UNROLL
    do {
        char *&slot = l1[(kstart + kk) & (LRC_K_L1 - 1u)].slots[idx];
        char *b = slot;
        if(b && lrc_dedicated_origin(b)
           && *reinterpret_cast<const std::uint64_t *>(
                  b + ALLOC_CHUNK_HEADER_DEDICATED_SIZE_OFFSET) >= need) {
            slot = nullptr;
            return b + ALLOC_CHUNK_K_MAX;
        }
    } while(++kk < k_eff);
    return nullptr;
}

// From new_redirected_large (operator new, calloc, realloc, the small
// aligned allocs): a miss, or a size above the tier, continues where it did.
KAME_NOINLINE KAME_HOT_ALIGN void *new_redirected_dedicated(std::size_t size) noexcept {
    if(size <= (std::size_t)ALLOC_MAX_CHUNK_SIZE - (std::size_t)ALLOC_CHUNK_K_MAX)
        if(char *p = dedicated_l1_pop(size))
            return p;
    return new_redirected_large_tail(size);
}

// From kame_malloc_slow (malloc, kame_pool_malloc), which checked the tier:
// a miss goes to the cold continuation, which keeps the ENOMEM contract.
KAME_NOINLINE KAME_HOT_ALIGN void *kame_malloc_dedicated(std::size_t size) noexcept {
    if(char *p = dedicated_l1_pop(size))
        return p;
    return kame_malloc_cold(size);
}

// The free's L1 row is full: where l1_push's refusal leads -- the global L2
// (recycle_push), and when that refuses too, the release deallocate_cold's
// bit-7 branch makes -- without deallocate_cold deriving the chunk again and
// l1_push scanning the full row a second time.  A thread that frees blocks
// another thread allocates fills its row and stays there.
KAME_NOINLINE void deallocate_dedicated_l2(char *chunk_base, std::size_t bytes) noexcept {
    if( !global_push(chunk_base, bytes, LRC_CHUNK))
        PoolAllocatorBase::recycle_release_chunk(chunk_base, bytes);
}

// From the lean `deallocate`, for a pool pointer whose back_off byte has bit
// 7 set.  `pg` is the caller's (non-null) page.  The chunk goes to the
// first free slot of its index as l1_push would put it when `idx` was
// requested on this thread, or directly to the global L2 when the row is full
// or `idx` was never requested on this thread; anything else -- torn down or
// a DEDICATED_SIZE out of range -- falls to deallocate_cold.
// chunk_base is derived here, as `deallocate` derives it, not passed in (see
// the call site).
KAME_NOINLINE KAME_HOT_ALIGN void deallocate_dedicated(void *p, KameTlsPage *pg) noexcept {
    if(__builtin_expect(pg->torn_down == 0u, 1)) {
        const uintptr_t up = (uintptr_t)p;
        char *mp = reinterpret_cast<char *>(up & ~((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u));
        const unsigned unit_idx = static_cast<unsigned>(
            (up - (uintptr_t)mp) >> ALLOC_MIN_CHUNK_SHIFT);
        const unsigned base_idx = unit_idx
            - (PoolAllocatorBase::region_meta(mp)->back_offset[unit_idx] & 0x7Fu);
        char *chunk_base = mp + (std::size_t)base_idx * (std::size_t)ALLOC_MIN_CHUNK_SIZE
                         - (std::size_t)ALLOC_CHUNK_K_MAX;
        const std::uint64_t bytes = *reinterpret_cast<const std::uint64_t *>(
            chunk_base + ALLOC_CHUNK_HEADER_DEDICATED_SIZE_OFFSET);
        const std::uint64_t units = bytes >> ALLOC_MIN_CHUNK_SHIFT;
        if(units - 1u < (std::uint64_t)ALLOC_MAX_CHUNK_UNITS) {
            const unsigned idx = kLrcChunkIdx.of_units[units];
            if((pg->lrc_l1_mask >> idx) & 1u) {
                L1KArray *l1 = static_cast<L1KArray *>(pg->lrc_l1);
                const unsigned kstart = pg->owner_id;
                const unsigned k_eff = reinterpret_cast<const L1Storage *>(l1)->k_eff;
                unsigned kk = 0;
                KAME_LRC_NO_UNROLL
                do {
                    char *&slot = l1[(kstart + kk) & (LRC_K_L1 - 1u)].slots[idx];
                    if( !slot) {
                        slot = chunk_base;
                        return;
                    }
                } while(++kk < k_eff);
            }
            return deallocate_dedicated_l2(chunk_base, (std::size_t)bytes);
        }
    }
    return PoolAllocatorBase::deallocate_cold(p);
}
#undef KAME_LRC_NO_UNROLL
} // namespace

// (§26 / §28) Large-recycle cache RSS cap API.  `total_bytes` is the cache's
// target total resident footprint; we store HALF in g_lrc_cap because the
// cache's resident bytes ≈ 2·g_lrc_cap (global L2 ≤ g_lrc_cap AND the
// aggregate per-thread L1 ≈ g_lrc_cap, since each thread's L1 cut derives
// from g_lrc_cap/concurrency).  So g_lrc_cap = total/2 ⇒ L1+L2 ≈ total.
//
// (§28) After lowering the cap, EVICT to bring g_lrc_bytes below it
// synchronously.  Two-phase priority — preserve SIZE COVERAGE while there
// is surplus, only drop SIZE CLASSES when forced:
//
//   threshold = hw_concurrency × Σ S_i
//             where S_i ≈ LRC_LO × 2^(i/4) is the nominal size at idx i,
//             so the sum is the "ideal" bytes if every idx held one block
//             per armed thread.  hw_concurrency uses g_lrc_l1_threads
//             (live armed count — same source the L1 per-thread cut uses;
//             no platform CPU-count API).
//
//   Phase 1 (g_lrc_bytes > threshold) — REDUCE K.
//     Walk k = K_MAX-1 → 0, for each k all idxs.  Drops redundant copies
//     uniformly while leaving every idx with at least the "1 per thread"
//     ideal coverage.  Stops at max(cap, threshold).
//
//   Phase 2 (g_lrc_bytes ≤ threshold, > cap) — REDUCE N.
//     Walk idx = N_MAX → 0, for each idx all k.  Drops the largest size
//     classes first.  Stops at cap.
//
// Strong CAS so each slot is examined at most once; bounded by total slot
// count (LRC_K_MAX × (LRC_N_MAX+1) per phase).  The sloppy g_lrc_bytes
// counter governs the stop condition, so concurrent push/pop can interleave
// without causing a retry loop.  Cap-LOWER is a heavy explicit user op
// (potentially many munmap/madvise syscalls); cap-RAISE or UNCHANGED is
// fast (the byte short-circuit returns immediately).
extern "C" void kame_pool_set_large_cache_cap(std::size_t total_bytes) noexcept {
    size_t cap = total_bytes / 2u;
    g_lrc_cap.store(cap, std::memory_order_relaxed);

    int hw = g_lrc_l1_threads.load(std::memory_order_relaxed);
    if(hw < 1) hw = 1;
    // Σ S_i with linear interpolation within each octave: S_i = 2^(i/4)·LRC_LO
    // ≈ (4 + i%4) / 4 · (LRC_LO << i/4).  ~5 % above the exact 2^(i/4) for
    // i mod 4 ∈ {1,2,3}; the threshold is a heuristic so this slack is fine.
    size_t sum_S = 0;
    for(int i = 0; i <= LRC_N_MAX; i++) {
        int oct = i / 4, frac = i % 4;
        sum_S += ((size_t)LRC_LO << oct) * (4 + frac) / 4;
    }
    size_t threshold = (size_t)hw * sum_S;
    size_t phase1_stop = (cap > threshold) ? cap : threshold;

    auto evict = [](int k, int idx) noexcept {
        char *b = g_lrc[k].slots[idx].load(std::memory_order_acquire);
        if( !b) return;
        if( !g_lrc[k].slots[idx].compare_exchange_strong(
                 b, nullptr, std::memory_order_acq_rel))
            return;                                                    // racing pop took it; move on
        unsigned kind = lrc_kind_from_idx(idx);
        std::size_t sz = lrc_block_size(b, kind);
        g_lrc_bytes.fetch_sub(sz, std::memory_order_relaxed);
        lrc_release(b, sz, kind);
    };

    // Phase 1: reduce K (drop redundant duplicates uniformly across idxs).
    for(int k = LRC_K_MAX - 1; k >= 0; k--) {
        if(g_lrc_bytes.load(std::memory_order_relaxed) <= phase1_stop) break;
        for(int idx = 0; idx <= LRC_N_MAX; idx++) {
            if(g_lrc_bytes.load(std::memory_order_relaxed) <= phase1_stop) break;
            evict(k, idx);
        }
    }
    if(g_lrc_bytes.load(std::memory_order_relaxed) <= cap) return;
    // Phase 2: reduce N (drop largest size classes first).  Only reached
    // when cap < threshold and Phase 1 left us above cap.
    for(int idx = LRC_N_MAX; idx >= 0; idx--) {
        if(g_lrc_bytes.load(std::memory_order_relaxed) <= cap) break;
        for(int k = 0; k < LRC_K_MAX; k++) {
            if(g_lrc_bytes.load(std::memory_order_relaxed) <= cap) break;
            evict(k, idx);
        }
    }
}
extern "C" std::size_t kame_pool_get_large_cache_cap(void) noexcept {
	std::int64_t h = g_lrc_cap.load(std::memory_order_relaxed);
	return (std::size_t)((h < 0 ? 0 : h) * 2);
}

// (§28.3) Lazy-drain interval runtime API.  Default is 10 ms; on the first
// real lazy-drain unmap the library calibrates it from that `munmap` duration
// normalised to a 32 MiB span.  Calling `set` here locks out the auto-tune
// (user wins) and stores the supplied value verbatim.  `ms == 0` is silently
// rejected (avoids divide-by-zero / hot ticking).  `get` returns the currently
// effective value, which may be the default, the auto-tuned, or the user-set
// value.
extern "C" void kame_pool_set_lazy_drain_interval_ms(unsigned int ms) noexcept {
	if(ms == 0) return;
	std::int64_t ns = (std::int64_t)ms * 1000000LL;
	g_lrc_lazy_interval_ns = ns;
	g_lazy_auto_tune_done.store(true, std::memory_order_release);   // lock out auto-tune
}
extern "C" unsigned int kame_pool_get_lazy_drain_interval_ms(void) noexcept {
	std::int64_t ns = g_lrc_lazy_interval_ns;
	if(ns <= 0) return 0;
	return (unsigned int)(ns / 1000000LL);
}

// (§30) Realtime-mode preset — silences the three background maintenance
// paths that can inject munmap / madvise latency into a measurement loop:
//   1. §28.1 lazy drain (periodic tick on MMAP-tier allocator threads that
//      munmaps one cached mmap-tier block — the only path that mmaps/munmaps
//      OUTSIDE of an explicit alloc/free call).  Set the interval to ~146
//      years so the `now_ns - tls_lazy_last_ns < interval` guard is always
//      true.
//   2. §28.3 auto-tune calibration.  `g_lazy_auto_tune_done = true` locks out
//      the first-unmap auto-tune sample — the user has explicitly opted out of
//      background tuning, so we trust them.  (`set_lazy_drain_interval_ms`
//      already sets this flag for the same reason; we mirror it here for the
//      case where the user calls realtime_mode WITHOUT also pinning the
//      interval — keeping all three lazy/auto knobs in one place.)
//   3. §21 thread-exit reclaim — the `madvise(MADV_DONTNEED)` issued by
//      `release_dll_chunks_for_thread` / `deallocate_chunk` when a
//      worker thread exits.  Real measurement programs usually keep
//      their worker pool alive for the whole run, but if they don't, a
//      thread teardown during the realtime section would block on per-
//      chunk madvise calls — turning this off makes thread exit
//      essentially free at the cost of holding RSS until process exit.
//
// `enable == 0` reverts to the documented defaults (10 ms / auto-tune
// re-armed / thread-exit reclaim on), so test programs and toggling
// callers don't need to remember the prior values.
extern "C" void kame_pool_set_realtime_mode(int enable) noexcept {
	if(enable) {
		// (1) Lazy drain interval → effectively infinite.  INT64_MAX/2
		// avoids any overflow in the `now - last < interval` compare
		// even if `last` is 0 (epoch) and `now` is a large monotonic
		// time_since_epoch tick.
		g_lrc_lazy_interval_ns =
		    std::numeric_limits<std::int64_t>::max() / 2;
		// (2) Auto-tune locked out (would otherwise overwrite the
		// interval on the first lazy-drain unmap).
		g_lazy_auto_tune_done.store(true, std::memory_order_release);
		// (3) Thread-exit madvise off.
		PoolAllocatorBase::s_thread_exit_reclaim.store(
		    0, std::memory_order_relaxed);
	}
	else {
		g_lrc_lazy_interval_ns = LRC_LAZY_INTERVAL_DEFAULT_NS;
		g_lazy_auto_tune_done.store(false, std::memory_order_release);
		PoolAllocatorBase::s_thread_exit_reclaim.store(
		    1, std::memory_order_relaxed);
	}
}

// =====================================================================
// (§75) Realtime C API — per-thread flag, OS policy, drain, prewarm
// =====================================================================
// Deliberately ORTHOGONAL to §30's process-wide `set_realtime_mode`: that
// one silences background maintenance for the whole process, this one marks
// *which threads* must not enter the kernel.  A typical RT program calls
// both — `set_realtime_mode(1)` once at startup, then `set_realtime_thread(1)`
// from each time-critical thread (or lets `kame::rt_section` do it).

extern "C" void kame_pool_set_realtime_thread(int level) noexcept {
	if(level < 0 || level > 2) return;                  // ignore out-of-range
	// The only `flush()` caller outside the alloc/free paths, and a public entry
	// point, so it is the one place a destroyed batch is reachable without going
	// through `deallocate_pooled`'s bypass.  A thread past its own allocator
	// teardown has no RT section left to tune, and `g_rt_thread` is TLS too.
	if(__builtin_expect(kame_thread_torn_down(), 0)) return;
	g_rt_thread = level;
	// (§75 / G5) STRICT only: drop the cross-thread batch to per-free
	// flushing, and settle whatever ordinary work left in it — otherwise the
	// section's FIRST free would inherit up to CAP entries, which is the very
	// spike this removes.  Paying it at the boundary lets a caller hoist it
	// out of the loop by marking the thread once instead of per cycle.
	//
	// DEFER deliberately leaves the batch alone.  Measured, per-free flushing
	// costs ~47 % of cross-thread small-free throughput (60.8 -> 32.6 M
	// free/s, 8/8 reps) because it gives up the batch's coalesced-CAS win —
	// on exactly the pattern the batch was tuned for.  That is the right
	// trade only for a thread with a hard deadline, so it is never implied.
	if(level >= 2) {
		tls_cross_dealloc_batch.flush();
		tls_cross_dealloc_batch.cap = 1;
	}
	else {
		tls_cross_dealloc_batch.cap = CrossDeallocBatch::CAP;
	}
}
extern "C" void kame_pool_set_realtime_default(int level) noexcept {
	// Only the DEFER half can be a process default: STRICT's cost lives on a
	// hot path and is per-thread by nature, so it is clamped out here rather
	// than silently applied process-wide.
	if(level < 0 || level > 2) return;
	g_rt_default.store(level >= 1 ? 1 : 0, std::memory_order_relaxed);
}
extern "C" int kame_pool_get_realtime_default(void) noexcept {
	return g_rt_default.load(std::memory_order_relaxed);
}
extern "C" int kame_pool_get_realtime_thread(void) noexcept {
	return g_rt_thread;
}
extern "C" void kame_pool_set_rt_os_policy(int policy) noexcept {
	if(policy < 0 || policy > 3) return;         // ignore out-of-range
	g_rt_os_policy.store(policy, std::memory_order_relaxed);
}
extern "C" int kame_pool_get_rt_os_policy(void) noexcept {
	return g_rt_os_policy.load(std::memory_order_relaxed);
}
extern "C" size_t kame_pool_set_thp_policy(int policy) noexcept {
	if(policy < 0 || policy > 2) return 0;       // ignore out-of-range
	g_thp_policy.store(policy, std::memory_order_relaxed);
	// Cover the regions that already exist, not just the ones to come.
	return PoolAllocatorBase::thp_advise_regions(policy);
}
extern "C" int kame_pool_get_thp_policy(void) noexcept {
	return thp_policy_resolved();
}
extern "C" unsigned long long kame_pool_rt_violations(void) noexcept {
	return g_rt_violations.load(std::memory_order_relaxed);
}
extern "C" unsigned long long kame_pool_rt_deferred_reclaims(void) noexcept {
	return g_rt_deferred_reclaim.load(std::memory_order_relaxed);
}
extern "C" unsigned long long kame_pool_rt_deferred_unmaps(void) noexcept {
	return g_rt_deferred_unmap.load(std::memory_order_relaxed);
}
extern "C" size_t kame_pool_rt_pending_bytes(void) noexcept {
	return g_rt_pending_bytes.load(std::memory_order_relaxed);
}
extern "C" void kame_pool_set_rt_pending_cap(size_t bytes) noexcept {
	g_rt_pending_cap.store(bytes, std::memory_order_relaxed);
}
extern "C" size_t kame_pool_get_rt_pending_cap(void) noexcept {
	return g_rt_pending_cap.load(std::memory_order_relaxed);
}
extern "C" unsigned long long kame_pool_rt_forced_releases(void) noexcept {
	return g_rt_forced_releases.load(std::memory_order_relaxed);
}
extern "C" void kame_pool_rt_report_violations(unsigned long long count) noexcept {
	fprintf(stderr,
	    "kamepoolalloc: realtime section made %llu new mapping(s) — "
	    "prewarm the working set (kame_pool_prewarm) to remove them.\n",
	    count);
}
extern "C" void kame_pool_rt_reset_counters(void) noexcept {
	g_rt_violations.store(0, std::memory_order_relaxed);
	g_rt_deferred_reclaim.store(0, std::memory_order_relaxed);
	g_rt_deferred_unmap.store(0, std::memory_order_relaxed);
	g_rt_forced_releases.store(0, std::memory_order_relaxed);
}

// Settle what the realtime paths parked: the large-tier unmaps.  Call it in
// the trough of every control cycle (between critical sections, or on a
// housekeeping thread) -- never inside one, since it is the syscall batch
// RT mode keeps out of there.  It keeps the backlog under the pending cap
// (kame_pool_set_rt_pending_cap), past which a realtime free unmaps inline.
//
// It leaves the recycle caches alone.  Up to v1.2.x it also emptied this
// thread's L1 and the global L2, which is where kame_pool_prewarm() puts the
// working set of every size above the chunk pool: after a drain the next
// critical section mapped again, so the documented loop (prewarm once, then
// rt_section ... rt_drain per cycle) broke its own no-new-mapping guarantee
// from the second cycle on (bench_rt_wcet: rt_violations = 2, the 8 MiB band
// after a drain).  Releasing cached memory is kame_pool_trim()'s job now.
//
// The callers hold an `RtReclaimScope`.
static void rt_settle_pending() noexcept {
	if(g_rt_pending_unmap.load(std::memory_order_relaxed) == nullptr)
		return;
	// rt_settle_one_pending() of another thread may be reading the first node.
	if( !rt_settle_gate_wait())
		return;                          // left for the next call
	RtPendingUnmap *head =
	    g_rt_pending_unmap.exchange(nullptr, std::memory_order_acq_rel);
	g_rt_settle_gate.store(false, std::memory_order_release);
	// Copy the node out before unmapping: it LIVES in the page about to go
	// away.
	while(head) {
		RtPendingUnmap cur = *head;
		g_rt_pending_bytes.fetch_sub(cur.mmap_size, std::memory_order_relaxed);
		large_va_raw_unmap(reinterpret_cast<char *>(head), cur.mmap_size);
		head = cur.next;
	}
}

extern "C" void kame_pool_rt_drain(void) noexcept {
	RtReclaimScope reclaiming;
	rt_settle_pending();
}

// The `mi_collect` / `malloc_trim` / `arena.N.purge` analogue: give back
// everything the allocator holds without a live owner -- the cross-thread
// frees this thread still holds in its batch, its free lists (the chunks only
// they held are released), the parked unmaps, this thread's L1 recycle cache
// and the global L2 cache, which also returns the pages of chunks a realtime
// free released without `madvise`.  What it releases has to be mapped (and
// faulted) again by whoever needs it next, so a realtime thread prewarms
// again after it.
extern "C" void kame_pool_trim(void) noexcept {
	RtReclaimScope reclaiming;

	// (§tl-cap) This thread's own lists go back to their chunks first, so the
	// chunks they held release into the caches emptied below.
	if( !kame_thread_torn_down()) {
		// Before them, the batch: up to CAP slots this thread freed into other
		// threads' chunks keep their bits set -- those chunks cannot empty, nor
		// their owners hear of the room -- until a flush, which otherwise waits
		// for the batch to fill, for one of this thread's chunks to fill, or
		// for its exit.  (Alive here: its destructor arms the torn-down flag.)
		tls_cross_dealloc_batch.flush();
		KameTlsPage *pg = kame_page();
		for(unsigned b = 1; b < (unsigned)ALLOC_NUM_BUCKETS; ++b)
			tl_return_bucket(pg, b);
	}

	rt_settle_pending();

	// This thread's L1 recycle cache.  Emptied and demand-mask reset, but left
	// ARMED (`LRC_L1_CUT_MASK` preserved, unlike `l1_drain`, which is the
	// thread-exit path and also clears `tls_l1` / sets `s_l1_drained`) -- the
	// thread keeps allocating afterwards and re-opens only the size bands its
	// new phase actually requests.
	if(L1KArray *l1 = tls_l1) {
		if( !kame_thread_torn_down())
			g_tls_page.lrc_l1_mask &= LRC_L1_CUT_MASK;
		for(int k = 0; k < LRC_K_L1; k++) {
			for(int idx = 0; idx <= LRC_N_MAX_L1; idx++) {
				char *b = l1[k].slots[idx];
				if( !b) continue;
				l1[k].slots[idx] = nullptr;
				unsigned kind = lrc_kind_from_idx(idx);
				lrc_release(b, lrc_block_size(b, kind), kind);
			}
		}
	} else if( !kame_thread_torn_down()) {
		g_tls_page.lrc_l1_mask = 0;
	}

	// The global L2 cache.  CAS-steal each slot so a concurrent popper
	// either gets the block (and owns it) or misses -- never both.
	for(int k = 0; k < LRC_K_MAX; k++) {
		for(int idx = 0; idx <= LRC_N_MAX; idx++) {
			char *b = g_lrc[k].slots[idx].exchange(
			    nullptr, std::memory_order_acq_rel);
			if( !b) continue;
			unsigned kind = lrc_kind_from_idx(idx);
			std::size_t sz = lrc_block_size(b, kind);
			g_lrc_bytes.fetch_sub(sz, std::memory_order_relaxed);
			lrc_release(b, sz, kind);
		}
	}
}

// Prewarm: allocate + PAGE-TOUCH + free the given size classes so that the
// chunks, their regions, the radix leaves and this thread's allocator TLS all
// exist before the time-critical section starts.  Touching matters — the
// allocate/free idiom alone leaves the pages mapped-but-unfaulted, so the
// first RT write would still take a minor fault.
//
// Blocks are held in batches (not freed one-by-one) so that `counts[i]`
// distinct blocks coexist and genuinely force that much capacity into
// existence.  Returns 0 on success, -1 if any allocation failed (the
// working set does not fit under the current cap).
extern "C" int kame_pool_prewarm(const size_t *sizes, const unsigned *counts,
                                unsigned n) noexcept {
	if( !sizes || !counts) return -1;
	const bool saved_pw = s_tls_in_prewarm;
	s_tls_in_prewarm = true;
	enum { BATCH = 128 };
	void *buf[BATCH];
	int rc = 0;
	for(unsigned i = 0; i < n && rc == 0; i++) {
		const size_t sz = sizes[i];
		if(sz == 0) continue;
		unsigned remaining = counts[i];
#ifndef GUARDIAN
		if(sz >= sizeof(void *)) {
			void *head = nullptr;
			unsigned got = 0;
			for(; got < remaining; got++) {
				void *p = kame_pool_malloc(sz);
				if( !p) break;
				volatile char *q = static_cast<volatile char *>(p);
				for(size_t off = 0; off < sz; off += ALLOC_PAGE_SIZE)
					q[off] = 0;
				q[sz - 1] = 0;            // last partial page
				*static_cast<void **>(p) = head;
				head = p;
			}
			while(head) {
				void *nxt = *static_cast<void **>(head);
				*static_cast<void *volatile *>(head) = nullptr;
				kame_pool_free(head);
				head = nxt;
			}
			if(got < remaining) rc = -1;
			continue;
		}
#endif
		while(remaining) {
			unsigned want = remaining < (unsigned)BATCH
			                ? remaining : (unsigned)BATCH;
			unsigned got = 0;
			for(; got < want; got++) {
				void *p = kame_pool_malloc(sz);
				if( !p) break;
				volatile char *q = static_cast<volatile char *>(p);
				for(size_t off = 0; off < sz; off += ALLOC_PAGE_SIZE)
					q[off] = 0;
				q[sz - 1] = 0;            // last partial page
				buf[got] = p;
			}
			for(unsigned j = 0; j < got; j++)
				kame_pool_free(buf[j]);
			if(got < want) { rc = -1; break; }
			remaining -= want;
		}
	}
	s_tls_in_prewarm = saved_pw;
	return rc;
}

extern "C" unsigned kame_pool_reserve_regions(unsigned n_regions,
                                             int prefault) noexcept {
	return PoolAllocatorBase::reserve_regions(n_regions, prefault != 0);
}

extern "C" size_t kame_pool_mlock_regions(void) noexcept {
	return PoolAllocatorBase::mlock_regions(/*lock=*/true);
}
extern "C" size_t kame_pool_munlock_regions(void) noexcept {
	return PoolAllocatorBase::mlock_regions(/*lock=*/false);
}

// =====================================================================
// (§19) Large-alloc tier — single-mmap, radix-registered, munmap-able.
// =====================================================================
// Each large_va allocation is its own 32-MiB-aligned mmap of size
// `round_up(user_size + PAGE, PAGE)`.  The first page holds a
// LargeAllocMeta; the user receives `base + PAGE`.  One radix slot
// (KAME_RADIX_LARGE) covers the alloc.  On free, the slot is CAS-cleared,
// then the entire mmap is unmap'd — VA returns to the kernel, unlike
// pool regions which are push-only.
//
// Size bounds:
//   - lower: enforced by the caller (allocate_large_size_or_malloc) —
//     sizes that fit `allocate_dedicated_chunk` (≤ 4 MiB - K_MAX) stay
//     in the pool to avoid radix-slot overhead for many small-large allocs.
//   - upper: one radix slot covers 32 MiB of VA, and the meta consumes
//     one page, so `size <= ALLOC_MIN_MMAP_SIZE - ALLOC_PAGE_SIZE`.
//     Beyond that the request falls through to libc.
//
// Concurrency: lock-free.  Insert and clear are atomic CAS / release
// stores on a single L2 slot.  A racing reader either observes the live
// kind (and dereferences valid meta — alloc/free both keep meta intact
// until after the slot is cleared) or KAME_RADIX_ABSENT (falls through
// to libc free, matching libc's behaviour for foreign pointers).
//
// The `s_last_region_base` cache in `radix_lookup_slow` skips
// KAME_RADIX_LARGE entries so a §19 base never lingers in another
// thread's TLS after its munmap.
void *
PoolAllocatorBase::allocate_large_va(std::size_t size, bool *zeroed) noexcept {
	// No object can be larger than this, and the sums below would wrap around:
	// malloc(SIZE_MAX) returned a block of a few pages.  The caller falls
	// through to libc, which refuses as well and sets errno.
	if(size > (std::size_t)PTRDIFF_MAX)
		return nullptr;
	std::size_t mmap_size =
	    (size + ALLOC_PAGE_SIZE + ALLOC_PAGE_SIZE - 1u) &
	    ~(std::size_t)(ALLOC_PAGE_SIZE - 1u);
	// (§21) Recycle a cached region first (warm VA + pages, no syscalls).
	// A cache hit returns a radix-CLEARED but still-mapped region; we
	// re-register it below.  The cached region's real size (meta->mmap_size,
	// preserved) is ≥ mmap_size and ≤ 2× it (pop_fit's fit window).
	//
	// (§27/§35) BUT only for the ≤ LRC_HI (= 256 MiB) tier.  The recycle
	// cache's log-index space (lrc_idx) tops out at LRC_HI: every size ≥
	// LRC_HI collapses to the single top slot, where the only pop gate is
	// `cached_size ≥ need` with NO upper bound — so a cached huge block
	// could satisfy (and pin the full RSS of) a much smaller huge request.
	// Allocs ≥ LRC_HI therefore skip the cache entirely: mmap fresh here,
	// munmap on free (deallocate_large_va mirrors this gate).  This matches
	// how libc / jemalloc / mimalloc treat their huge class.  Sizes BELOW
	// LRC_HI (incl. 100 MB-class image buffers ⇒ idx ≈ 33) land in a bounded
	// band and are cached normally as multi-region spans.
	bool cacheable = (mmap_size <= LRC_HI);
	char *base = cacheable ? recycle_pop_fit(mmap_size, LRC_MMAP) : nullptr;
	bool recycled = (base != nullptr);
	if( !recycled) {
		if(cacheable) lrc_lazy_mmap_one();
		base = large_va_raw_map(mmap_size);
		if( !base) return nullptr;
	}
	// A fresh anonymous mmap is zero-filled; a recycled region holds its
	// last user's bytes.  (Windows maps with _aligned_malloc: not zeroed.)
#if !(defined(__WIN32__) || defined(WINDOWS) || defined(_WIN32))
	if(zeroed) *zeroed = !recycled;
#else
	if(zeroed) *zeroed = false;
#endif
	// Write/refresh the meta.  On recycle, mmap_size keeps the cached
	// region's ACTUAL (larger-or-equal) size so a later free re-caches it
	// at the right size and malloc_usable_size stays truthful.
	LargeAllocMeta *meta = reinterpret_cast<LargeAllocMeta *>(base);
	meta->magic      = KAME_LARGE_ALLOC_MAGIC;
	meta->alloc_size = size;
	if( !recycled) meta->mmap_size = mmap_size;
	meta->numa_node  = 0;  // (§14C-style NUMA bind could be added here)
	writeBarrier();
	// Publish in the radix LAST.  Any concurrent reader's `radix_lookup`
	// either sees KAME_RADIX_ABSENT (and falls through to libc) or
	// KAME_RADIX_LARGE (and reads the meta we just published,
	// release-paired with this store).
	radix_insert(base, (uint32_t)KAME_RADIX_LARGE);
	// (§28.2) Track live large-alloc count + bytes for kame_pool_get_stats.
	// On a recycled hit we've just transferred the block out of the cache
	// (recycle_pop_fit already did `g_lrc_bytes -= sz`) so it correctly
	// enters the "live in program" bucket here either way.  With its own
	// size, which deallocate_large_va() takes off again, not the requested one.
	stats_inc_large(meta->mmap_size);
	return base + ALLOC_PAGE_SIZE;
}

//! Release at most ONE parked block.  O(1) by construction: no single free
//! may inherit the whole backlog — that is exactly the amortized-to-
//! worst-case conversion this bound exists to prevent.  Called from the
//! NON-realtime large-free path, so a mixed-thread program (an RT worker plus
//! ordinary threads — e.g. KAME's measurement thread beside its GUI and driver
//! threads) settles the backlog on its own without an explicit drain.
inline void rt_settle_one_pending() noexcept {
	if(g_rt_pending_unmap.load(std::memory_order_relaxed) == nullptr)
		return;                                   // common case: nothing owed
	// Never spin here: a busy gate means another thread is already settling.
	if(g_rt_settle_gate.exchange(true, std::memory_order_acquire))
		return;
	RtPendingUnmap *head = g_rt_pending_unmap.load(std::memory_order_acquire);
	// Safe to read *head: we hold the gate, so no other thread can unmap it.
	// A failed CAS reloads `head` with the current top (a push landed).
	while(head && !g_rt_pending_unmap.compare_exchange_weak(
	                  head, head->next, std::memory_order_acq_rel,
	                  std::memory_order_acquire)) {}
	g_rt_settle_gate.store(false, std::memory_order_release);
	if(head) {
		std::size_t sz = head->mmap_size;
		g_rt_pending_bytes.fetch_sub(sz, std::memory_order_relaxed);
		large_va_raw_unmap(reinterpret_cast<char *>(head), sz);
	}
}

void
PoolAllocatorBase::deallocate_large_va(void *p) noexcept {
	char *base = reinterpret_cast<char *>(
	    (uintptr_t)p & ~((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u));
	LargeAllocMeta *meta = reinterpret_cast<LargeAllocMeta *>(base);
	std::size_t mmap_size = meta->mmap_size;
	// (§28.2) Leaving the "live in program" bucket — whether we cache-park
	// it or release outright, the program no longer holds this block.
	stats_dec_large(mmap_size);
	// Clear radix slot FIRST — any racing reader now sees absent and
	// routes to libc free (and a double-free of this pointer lands in
	// libc, not the cache); once cleared, the region is invisible to the
	// radix.  Done BEFORE both the cache push and any munmap.
	radix_clear(base);
	// Invalidate the per-thread region cache so a same-thread lookup of
	// this base doesn't false-hit (the slot is cleared, but the fast-path
	// cache shortcuts the slot read).
	if((uintptr_t)base == kame_page()->last_region_base)
		kame_page()->last_region_base = RADIX_CACHE_EMPTY;
	// (§21) Try to recycle into the warm cache (still mapped, warm).  On
	// overflow / over-cap the cache returns false and we munmap now.
	// (§27) Huge allocs (mmap_size > LRC_HI) bypass the cache — see
	// allocate_large_va.  The `||` short-circuits so recycle_push (hence
	// lrc_idx) is NEVER called with a > 32 MiB size.
	if(mmap_size > LRC_HI || !recycle_push(base, mmap_size, LRC_MMAP)) {
		// (§75) An RT thread must not munmap here.  The block is already
		// radix-cleared and owned by nobody, so we park it on the pending
		// stack — the link lives in its own (now dead) meta page, so this
		// costs no allocation.  `kame_pool_rt_drain()` unmaps it later.
		// Trade-off: VA/RSS is held until the drain, which
		// `kame_pool_rt_pending_bytes()` reports.
		if(__builtin_expect(rt_defer_active(), 0)) {
			// (§75 / G5) Park only while the backlog stays under the cap.  An
			// unbounded queue would swap a bounded free() tail for unbounded
			// VA/RSS (measured: 40 deferred 300 MiB frees park 12.6 GB), so
			// past the cap we release inline and record it — bounded memory
			// beats a bounded tail, and the trade stays visible.
			std::size_t cur =
			    g_rt_pending_bytes.load(std::memory_order_relaxed);
			if(cur + mmap_size
			   <= g_rt_pending_cap.load(std::memory_order_relaxed)) {
				RtPendingUnmap *node = reinterpret_cast<RtPendingUnmap *>(base);
				node->mmap_size = mmap_size;
				RtPendingUnmap *old =
				    g_rt_pending_unmap.load(std::memory_order_relaxed);
				do {
					node->next = old;
				} while( !g_rt_pending_unmap.compare_exchange_weak(
				             old, node, std::memory_order_release,
				             std::memory_order_relaxed));
				g_rt_pending_bytes.fetch_add(mmap_size,
				                             std::memory_order_relaxed);
				g_rt_deferred_unmap.fetch_add(1, std::memory_order_relaxed);
				return;
			}
			g_rt_forced_releases.fetch_add(1, std::memory_order_relaxed);
			large_va_raw_unmap(base, mmap_size);
			return;
		}
		large_va_raw_unmap(base, mmap_size);
		// (§75 / G5) Not a realtime thread — settle at most ONE parked block
		// on the way out, so a program with both realtime and ordinary threads
		// drains the backlog by itself.  Bounded (one block per call), so this
		// free cannot inherit the whole queue.
		rt_settle_one_pending();
	}
}

// single consolidated TLS struct holds all per-thread state
// for each (ALIGN, FS, DUMMY) instantiation.
template <unsigned int ALIGN, bool FS, bool DUMMY>
ALLOC_TLS typename PoolAllocator<ALIGN, FS, DUMMY>::ThreadLocalState
    PoolAllocator<ALIGN, FS, DUMMY>::s_tls;

// (§group) The chains of orphaned groups -- see allocator_prv.h.
//
// NEVER-DESTROYED accessors (not plain static members).  A head holds the
// location reference of the first group on it; a static member's process-exit
// destructor would drop it and dispose an anchor whose slots are still live
// (then an atexit free() of one of its slots hits the now-pure-virtual
// `deallocate_pooled` -- the Linux ctest "pure virtual method called" abort
// seen with the earlier orphan chain).  Placement-new into a function-local
// static byte buffer: constructed once (thread-safe init guard), destructor
// never registered, so it leaks at exit -- exactly as every region mmap does
// (`mmap_new_region`: "Regions never unmap").
template <unsigned int ALIGN, bool FS, bool DUMMY>
atomic_shared_ptr<PoolAllocator<ALIGN, FS, DUMMY> > &
PoolAllocator<ALIGN, FS, DUMMY>::s_room_head() noexcept {
	alignas(atomic_shared_ptr<PoolAllocator>)
	    static unsigned char buf[sizeof(atomic_shared_ptr<PoolAllocator>)];
	static atomic_shared_ptr<PoolAllocator> *head =
	    ::new (static_cast<void *>(buf)) atomic_shared_ptr<PoolAllocator>();
	return *head;
}
template <unsigned int ALIGN, bool FS, bool DUMMY>
atomic_shared_ptr<PoolAllocator<ALIGN, FS, DUMMY> > &
PoolAllocator<ALIGN, FS, DUMMY>::s_full_head() noexcept {
	alignas(atomic_shared_ptr<PoolAllocator>)
	    static unsigned char buf[sizeof(atomic_shared_ptr<PoolAllocator>)];
	static atomic_shared_ptr<PoolAllocator> *head =
	    ::new (static_cast<void *>(buf)) atomic_shared_ptr<PoolAllocator>();
	return *head;
}

//! (§group) Treiber push of a group's location reference.  The head and the
//! predecessor's m_orphan_next hold the chain's references; `g`'s own
//! reference drops when it goes out of scope.  By value, so no caller keeps a
//! reference to the published group (an exiting owner's m_owner_self_ref
//! still holding one would inflate refcnt -- the group would never dissolve
//! -- and race the next owner's takeover, which assigns that member).
template <unsigned int ALIGN, bool FS, bool DUMMY>
void PoolAllocator<ALIGN, FS, DUMMY>::group_push(
    atomic_shared_ptr<PoolAllocator> &head, local_shared_ptr<PoolAllocator> g) noexcept {
	assert((((uintptr_t)g.get()) & (((uintptr_t)1 << atomic_serial_traits<PoolAllocator>::LOW_BITS) - 1))
	       == atomic_serial_traits<PoolAllocator>::LOW_VALUE);   // the serial's fixed low bits
	local_shared_ptr<PoolAllocator> old(head);
	for(;;) {
		g->m_orphan_next = old;
		if(head.compareAndSwap(old, g)) break;
	}
}

//! (§group) Treiber pop of one group off ROOM.
//!
//! ABA: between loading old->m_orphan_next and the CAS, another thread can pop
//! `old`, process it and place it back, so the head holds the same pointer
//! with a different successor.  A pointer-only CAS then installs the stale
//! successor -- cutting groups off the chain, or linking one so it is held
//! twice and placed twice, a cycle (seen with the earlier chunk-wise orphan
//! chain on an M5 Ultra, about 1 in 45 runs of
//! transaction_payload_integrity_mixed_test 3 64 256 0).  The chain's words
//! carry a serial (atomic_serial_traits<PoolAllocator<ALIGN, true, DUMMY>>), so
//! the CAS fails if the head was written since `old` was loaded.
//! tests/tlaplus/OrphanChain_aba.tla models both.
template <unsigned int ALIGN, bool FS, bool DUMMY>
local_shared_ptr<PoolAllocator<ALIGN, FS, DUMMY> >
PoolAllocator<ALIGN, FS, DUMMY>::room_pop() noexcept {
	local_shared_ptr<PoolAllocator> old(s_room_head());
	for(;;) {
		if( !old) return local_shared_ptr<PoolAllocator>();   // ROOM empty
		local_shared_ptr<PoolAllocator> nxt(old->m_orphan_next);
		if(s_room_head().compareAndSwap(old, nxt)) {
			old->m_orphan_next = local_shared_ptr<PoolAllocator>();  // off the chain
			return old;
		}
		// old reloaded by compareAndSwap on failure → retry
	}
}

//! (§group) See allocator_prv.h.  refcnt == 1 is `g` alone: no member points
//! at the anchor, no freer holds it, and nobody can add either (members are
//! added only by the group's owner or holder -- us).  The CAS from exactly
//! BIT_OWNED|BIT_A adds "the anchor's own slots are free and it is not
//! listed" (a listed anchor is on the head, so the group has a place to go)
//! and makes the dissolution unique; dropping `g` then disposes the anchor.  A group whose
//! head gets a chunk after we looked waits on FULL for the next sweep.
template <unsigned int ALIGN, bool FS, bool DUMMY>
void PoolAllocator<ALIGN, FS, DUMMY>::group_place(
    local_shared_ptr<PoolAllocator> g, bool at_exit) noexcept {
	PoolAllocator *a = g.get();
	if(a->refcnt.load(std::memory_order_acquire) == 1
	   && atomicCompareAndSet(static_cast<uint32_t>(BIT_OWNED | BIT_A), 0u,
	                          &a->m_flags_packed)) {
		atomicStoreRelaxed(&a->m_owner_id, 0u);
		a->m_exit_release = at_exit;
		g.reset();   // refcnt 0 → atomic_intrusive_dispose → released
		return;
	}
	atomicStoreRelaxed(&a->m_owner_id, 0u);
	group_push(a->m_rv_head.load(std::memory_order_relaxed) ? s_room_head() : s_full_head(),
	           std::move(g));
}

//! (§group) A chunk joins this thread's DLL: it was moved into our group, or
//! it is a member of a group we took over and we pin it for the first time.
//! Its m_owner_id becomes ours (so our frees of its slots take the owner
//! path) -- a chunk is in our DLL iff its m_owner_id is ours.
template <unsigned int ALIGN, bool FS, bool DUMMY>
void PoolAllocator<ALIGN, FS, DUMMY>::dll_join(PoolAllocator<ALIGN, DUMMY, DUMMY> *c) noexcept {
	atomicStoreRelaxed(&c->m_owner_id, kame_owner_id());
	c->m_fit_prev = c->m_fit_next = nullptr;   // (§fit) on none of ours yet
	c->m_fit_cls = -1;
	c->m_dll_next = nullptr;
	c->m_dll_prev = s_tls.dll_tail;
	if(s_tls.dll_tail) s_tls.dll_tail->m_dll_next = c;
	else               s_tls.dll_head = c;
	s_tls.dll_tail = c;
	++s_tls.dll_len;
	tls_alloc_thread_exit_cleanup.add(
	    &PoolAllocator<ALIGN, FS, DUMMY>::release_dll_chunks_for_thread);
}

//! (§group) See allocator_prv.h.  Holding the group: nobody else takes its
//! head, and every chunk on it is a member (or the group's own anchor, which
//! we only unlist) whose Q we now hold, so no freer is pushing it and its
//! m_anc is ours to change.  An empty one is released
//! with a CAS from exactly BIT_OWNED|BIT_Q (dropping Q in the same step); its
//! destructor drops its reference to the group, which `g` keeps alive.  Any
//! other is moved: m_anc repointed to our anchor BEFORE Q is dropped -- the
//! other order lets a freer take Q, load the old anchor and push the chunk
//! onto the group it has just left (RevivalGroup.tla, OAct).  It keeps Q on
//! our rest, where a pop drops Q and tries it.  O(chunks on the head), each
//! put there by the free that gave it room.
template <unsigned int ALIGN, bool FS, bool DUMMY>
unsigned PoolAllocator<ALIGN, FS, DUMMY>::group_take_head(PoolAllocator *g) noexcept {
	typedef PoolAllocator<ALIGN, DUMMY, DUMMY> Chunk;
	unsigned moved = 0;
	PoolAllocator *c = reinterpret_cast<PoolAllocator *>(
	    g->m_rv_head.exchange(0, std::memory_order_acquire));
	while(c) {
		PoolAllocator *cn = c->m_rv_next;
		Chunk *cc = static_cast<Chunk *>(c);
		if(c == g) {
			// The group's own anchor: it stays where it is.  Just unlist it.
			atomicFetchAnd(&c->m_flags_packed, static_cast<uint32_t>(~BIT_Q));
			c = cn;
			continue;
		}
		if(atomicCompareAndSet(static_cast<uint32_t>(BIT_OWNED | BIT_Q), 0u,
		                       &c->m_flags_packed)) {
			char *cbase = reinterpret_cast<char *>(c) - ALLOC_CHUNK_HEADER;
			size_t csz = c->m_chunk_size;
			cc->~Chunk();
			PoolAllocatorBase::bucket_release_chunk(cbase, csz);  // (§34) park warm
		}
		else {
			c->m_anc = static_cast<PoolAllocator *>(s_tls.anchor)->m_owner_self_ref;
			dll_join(cc);
			c->m_rv_next = s_tls.rv_list;
			s_tls.rv_list = cc;
			++moved;
		}
		c = cn;
	}
	return moved;
}

// (Per-template `thread_local TlsGuard s_tls_guard` removed.
//  AllocThreadExitCleanup::~AllocThreadExitCleanup — fired via the pthread_key dtor
//  registered by `XThreadLocal<AllocThreadExitCleanup>` on first allocate() —
//  is now the sole place that drains the per-thread AllocSlot
//  freelists, runs `clear_owner_tls`, and sets `s_alloc_tls_off =
//  true` at thread exit.  Eliminates the C++ thread_local init thunk
//  that macOS arm64 emits for `(void)&s_tls_guard` in the allocate()
//  hot path.)

// FS=false PoolAllocator instantiations.
//
// The ladder uses explicit ALIGNs (64, 256, 1024, and 4096 for the page
// tier, instantiated through BucketTraits); ALLOC_ALIGN1 (= 32) is the ALIGN
// of the mixed FS=false buckets 6..16 (96..256 B).
template class PoolAllocator<32u, false>;     // buckets 6, 8, 10, 12, 14, 16
template class PoolAllocator<64u, false>;     // buckets 24..31
template class PoolAllocator<256u, false>;    // buckets 32..39
template class PoolAllocator<1024u, false>;   // buckets 40..47

template class PoolAllocator<ALLOC_SIZE1, true>;
template class PoolAllocator<ALLOC_SIZE2, true>;
template class PoolAllocator<ALLOC_SIZE3, true>;
template class PoolAllocator<ALLOC_SIZE4, true>;
template class PoolAllocator<ALLOC_SIZE5, true>;
template class PoolAllocator<ALLOC_SIZE7, true>;
template class PoolAllocator<ALLOC_SIZE9, true>;
template class PoolAllocator<ALLOC_SIZE11, true>;
template class PoolAllocator<ALLOC_SIZE13, true>;
template class PoolAllocator<ALLOC_SIZE15, true>;

// (Per-SIZE explicit instantiation of allocate<SIZE>() removed —
//  allocate<SIZE>() is now header-inline in allocator_prv.h
//  (`[[gnu::always_inline]]`).  The out-of-line cold path,
//  `allocate_chunk_path(unsigned int)`, is a non-template member; it
//  is instantiated once per `(ALIGN, FS, DUMMY)` class instantiation
//  by the `template class PoolAllocator<...>;` directives above.)

//static struct PoolReleaser {
//	~PoolReleaser() {
//		release_pools();
//	}
//} pool_releaser;
#endif //USE_STD_ALLOCATOR

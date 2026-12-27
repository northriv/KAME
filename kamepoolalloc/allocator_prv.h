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

#ifndef ALLOCATOR_PRV_H_
#define ALLOCATOR_PRV_H_

#ifndef USE_STD_ALLOCATOR

#include <new>
#include <cstdint>
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>
#include <atomic>
#include <limits>
#include <type_traits>

// ===== MSVC compatibility shim for the live pool =====
// The live pool is ON by default on MSVC (opt OUT via
// KAME_DISABLE_POOL_MSVC → USE_STD_ALLOCATOR, in which case this header
// isn't included).  The pool core is written for GCC/Clang; map the
// GCC-isms MSVC lacks.  Placed here (the pool-private header) rather than
// allocator.h so that ANY includer — incl. tests that include
// allocator_prv.h directly — gets the shim.  (The 5 __sync_* atomic
// wrappers below carry their own _Interlocked* branch; TLS already falls
// to thread_local on MSVC.)
#if defined(_MSC_VER) && !defined(__GNUC__)
    #include <intrin.h>
    // noinline/cold/used/tls_model are codegen hints — safe to drop on
    // MSVC.  `section` is macOS-only; `constructor` is handled via static-
    // init, not the attribute.  So strip every __attribute__.
    #define __attribute__(x)
    #ifndef __builtin_expect
        #define __builtin_expect(expr, c) (expr)
    #endif
    // constexpr bit-scan (C++17 relaxed constexpr) — _BitScan* aren't
    // constexpr, but these feed constexpr ladder-bucket math.  Branch/shift
    // binary search (O(log width), ~6 ops) rather than an O(width) bit-walk:
    // the per-call constexpr step count matters because kame_ladder_bucket
    // runs inside the compile-time bucket_for_size LUT build AND its
    // EXHAUSTIVE 369..32768 KAME_LUT_PROOF sweeps — an O(width) walk there
    // blew MSVC's default `/constexpr:steps` (2^20) ceiling once the LUT was
    // extended to the full 32 KiB range (C2131 at the LUT/proofs).
    constexpr int kame_msvc_ctzll(unsigned long long v) noexcept {
        if(!v) return 64; int n = 0;
        if(!(unsigned)(v))         { n += 32; v >>= 32; }
        if(!(unsigned short)(v))   { n += 16; v >>= 16; }
        if(!(unsigned char)(v))    { n += 8;  v >>= 8;  }
        if(!(v & 0xfull))          { n += 4;  v >>= 4;  }
        if(!(v & 0x3ull))          { n += 2;  v >>= 2;  }
        if(!(v & 0x1ull))          { n += 1; }
        return n;
    }
    constexpr int kame_msvc_ctz(unsigned int v) noexcept {
        return v ? kame_msvc_ctzll((unsigned long long)v) : 32;
    }
    constexpr int kame_msvc_clzll(unsigned long long v) noexcept {
        if(!v) return 64; int n = 0;
        if(!(v >> 32)) { n += 32; v <<= 32; }
        if(!(v >> 48)) { n += 16; v <<= 16; }
        if(!(v >> 56)) { n += 8;  v <<= 8;  }
        if(!(v >> 60)) { n += 4;  v <<= 4;  }
        if(!(v >> 62)) { n += 2;  v <<= 2;  }
        if(!(v >> 63)) { n += 1; }
        return n;
    }
    #define __builtin_ctzll(x) kame_msvc_ctzll(x)
    #define __builtin_ctz(x)   kame_msvc_ctz(x)
    #define __builtin_clzll(x) kame_msvc_clzll(x)
    // __builtin_thread_pointer: only expanded inside #if KAME_FAST_TSD (macOS only).
    // Provided here for completeness; on Windows the code is dead.
#ifdef _WIN64
    #define __builtin_thread_pointer() ((void *)__readgsqword(0x30)) // x64 TEB self-ptr
#else
    #define __builtin_thread_pointer() ((void *)__readfsdword(0x18)) // x86 TEB self-ptr
#endif
    static inline bool kame_msvc_mul_ovf(std::size_t a, std::size_t b, std::size_t *out) noexcept {
#ifdef _WIN64
        // x64: _umul128 gives the high 64 bits; overflow if non-zero.
        unsigned long long hi; *out = (std::size_t)_umul128(a, b, &hi); return hi != 0ull;
#else
        // x86: size_t is 32-bit; promote to 64-bit, overflow if high 32 bits set.
        unsigned long long r = (unsigned long long)a * (unsigned long long)b;
        *out = (std::size_t)(r & 0xFFFFFFFFULL); return (r >> 32) != 0ULL;
#endif
    }
    #define __builtin_mul_overflow(a, b, outp) kame_msvc_mul_ovf((a), (b), (outp))
#endif

// Forced-inline / no-inline that survive MSVC.  The generic
// `#define __attribute__(x)` above strips EVERY GNU attribute on MSVC —
// fine for pure codegen hints (cold/used/tls_model), but it would also
// silently drop the `always_inline` / `noinline` that pin the `deallocate`
// hot/cold split (the lean FS=true free MUST inline into operator delete /
// free; deallocate_cold / deallocate_fs_false_owner MUST stay out-of-line,
// else the cold bulk bloats the hot frame back to the 6-stp prologue this
// split removes).  Map to MSVC's `__forceinline` / `__declspec(noinline)`
// so the split is honoured there too — not just on GCC/Clang/llvm-mingw.
// (`cold` has no MSVC analogue and is a layout-only hint, so it is dropped.)
#if defined(_MSC_VER) && !defined(__GNUC__)
    #define KAME_ALWAYS_INLINE  __forceinline
    #define KAME_NOINLINE       __declspec(noinline)
    #define KAME_NOINLINE_COLD  __declspec(noinline)
    #define KAME_HOT_ALIGN
#else
    #define KAME_ALWAYS_INLINE  __attribute__((always_inline)) inline
    #define KAME_NOINLINE       __attribute__((noinline))
    #define KAME_NOINLINE_COLD  __attribute__((noinline, cold))
    //! The out-of-line pieces of the malloc / free hot paths start on a
    //! 64-byte boundary.  An Apple core fetches up to 16 instructions per
    //! cycle; a 16-instruction run that straddles a 64-byte line can take
    //! two (bench_loop 16 KiB on the M5 Ultra: 775..835 M ops/s unaligned,
    //! 835..930 aligned).  Where the linker places them otherwise moves
    //! with every unrelated edit.
    #define KAME_HOT_ALIGN      __attribute__((aligned(64)))
#endif

// Cache-line size, architecture-dependent.  Kept as a fixed macro
// (std::hardware_destructive_interference_size is ABI-fragile across
// libc++/libstdc++ and warns under GCC).  Duplicated from kamestm's
// transaction_detail.h to keep kamepoolalloc standalone-buildable.
// Documents the per-target line sizes that motivate the
// PoolAllocatorBase deallocate-fast-path hot block being held off
// chunk_header's cache line (Apple-aarch64 / PPC 128 B; Fujitsu 256 B).
// NOTE: the hot block itself is `alignas(64)`, not this value — the
// embedded object is only 64-aligned (chunk_base+ALLOC_CHUNK_HEADER), so
// a larger alignas would be UB; 64 still clears chunk_header's line for
// the 64/128 B targets because the object already starts at +64.  See
// PoolAllocatorBase::m_owner_id.
#ifndef KAME_CACHE_LINE
  #if defined(__APPLE__) && defined(__aarch64__)
    #define KAME_CACHE_LINE 128
  #elif defined(__powerpc64__) || defined(__POWERPC__)
    #define KAME_CACHE_LINE 128
  #elif defined(__aarch64__) && (defined(__FUJITSU) || defined(__CLANG_FUJITSU))
    #define KAME_CACHE_LINE 256
  #else
    #define KAME_CACHE_LINE 64
  #endif
#endif

// Portable atomic primitives for the custom pool allocator (formerly
// x86-only inline asm in atomic_prv_x86.h, then inline templates in
// allocator.cpp; hoisted here so header-inlined PoolAllocator member
// templates — `batch_clear_impl` etc. — can use them).  GCC/Clang
// __sync builtins work on every arch the pool supports.

//! Bit count / population count for 32bit.  Hoisted from allocator.cpp
//! so header-inlined FS=false bucket-freelist push can call it.
template <typename T>
inline typename std::enable_if<sizeof(T) == 4, unsigned int>::type count_bits(T x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    x = (x + (x >> 4)) & 0x0f0f0f0fu;
    x = x + (x >> 8);
    x = x + (x >> 16);
    return x & 0xffu;
}
//! Bit count / population count for 64bit.
template <typename T>
inline typename std::enable_if<sizeof(T) == 8, unsigned int>::type count_bits(T x) {
    x = x - ((x >> 1) & 0x5555555555555555uLL);
    x = (x & 0x3333333333333333uLL) + ((x >> 2) & 0x3333333333333333uLL);
    x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fuLL;
    x = x + (x >> 8);
    x = x + (x >> 16);
    x = x + (x >> 32);
    return x & 0xffu;
}
//! \return one bit at the first zero from the LSB in \a x.
template <typename T>
inline T find_zero_forward(T x) {
    return (( ~x) & (x + 1u));
}

#if defined(_MSC_VER) && !defined(__GNUC__)
// MSVC: the GCC __sync_* builtins don't exist.  Map to _Interlocked*
// (full-barrier, same ordering as the legacy __sync_*), dispatched by
// width.  Only 4- and 8-byte targets occur (ints, FUINT, pointers).
template <typename T>
inline typename std::enable_if<std::is_integral<T>::value || std::is_pointer<T>::value, bool>::type
atomicCompareAndSet(T oldv, T newv, T *target) noexcept {
    if constexpr (sizeof(T) == 8) {
        long long o = (long long)(std::intptr_t)oldv;
        return _InterlockedCompareExchange64((long long volatile *)target,
                   (long long)(std::intptr_t)newv, o) == o;
    } else {
        long o = (long)(std::intptr_t)oldv;
        return _InterlockedCompareExchange((long volatile *)target,
                   (long)(std::intptr_t)newv, o) == o;
    }
}
template <typename T>
inline void atomicInc(T *target) noexcept {
    if constexpr (sizeof(T) == 8) _InterlockedIncrement64((long long volatile *)target);
    else _InterlockedIncrement((long volatile *)target);
}
template <typename T>
inline void atomicAdd(T *target, T delta) noexcept {
    if constexpr (sizeof(T) == 8) _InterlockedExchangeAdd64((long long volatile *)target, (long long)delta);
    else _InterlockedExchangeAdd((long volatile *)target, (long)delta);
}
template <typename T>
inline void atomicDec(T *target) noexcept {
    if constexpr (sizeof(T) == 8) _InterlockedDecrement64((long long volatile *)target);
    else _InterlockedDecrement((long volatile *)target);
}
template <typename T>
inline bool atomicDecAndTest(T *target) noexcept {
    if constexpr (sizeof(T) == 8) return _InterlockedDecrement64((long long volatile *)target) == 0;
    else return _InterlockedDecrement((long volatile *)target) == 0;
}
//! Atomic fetch-and-AND.  Returns the OLD value (before AND).
template <typename T>
inline T atomicFetchAnd(T *target, T value) noexcept {
    if constexpr (sizeof(T) == 8)
        return (T)_InterlockedAnd64((long long volatile *)target, (long long)value);
    else
        return (T)(long)_InterlockedAnd((long volatile *)target, (long)value);
}
//! Atomic fetch-and-OR.  Returns the OLD value (before OR).
template <typename T>
inline T atomicFetchOr(T *target, T value) noexcept {
    if constexpr (sizeof(T) == 8)
        return (T)_InterlockedOr64((long long volatile *)target, (long long)value);
    else
        return (T)(long)_InterlockedOr((long volatile *)target, (long)value);
}
//! Relaxed atomic load (an aligned 4/8-byte volatile read is one access on
//! every MSVC target).
template <typename T>
inline T atomicLoadRelaxed(const T *target) noexcept {
    return *(const volatile T *)target;
}
//! Relaxed atomic store (likewise one volatile write).
template <typename T>
inline void atomicStoreRelaxed(T *target, T value) noexcept {
    *(volatile T *)target = value;
}
#else
template <typename T>
inline typename std::enable_if<std::is_integral<T>::value || std::is_pointer<T>::value, bool>::type
atomicCompareAndSet(T oldv, T newv, T *target) noexcept {
    return __sync_bool_compare_and_swap(target, oldv, newv);
}
template <typename T>
inline void atomicInc(T *target) noexcept {
    __sync_fetch_and_add(target, 1);
}
template <typename T>
inline void atomicAdd(T *target, T delta) noexcept {
    __sync_fetch_and_add(target, delta);
}
template <typename T>
inline void atomicDec(T *target) noexcept {
    __sync_fetch_and_sub(target, 1);
}
template <typename T>
inline bool atomicDecAndTest(T *target) noexcept {
    return __sync_sub_and_fetch(target, 1) == 0;
}
//! Atomic fetch-and-AND.  Returns the OLD value (before AND) so the
//! caller can compute the resulting bit pattern.  Used by an earlier change
//! BIT_OWNED clear to detect "I brought m_flags_packed to 0" → I'm
//! the unique releaser.
template <typename T>
inline T atomicFetchAnd(T *target, T value) noexcept {
    return __sync_fetch_and_and(target, value);
}
//! Atomic fetch-and-OR.  Returns the OLD value (before OR).
template <typename T>
inline T atomicFetchOr(T *target, T value) noexcept {
    return __sync_fetch_and_or(target, value);
}
//! Relaxed atomic load: the same instruction as a plain load, but not a data
//! race against the atomic RMWs on the same word (C++ / ThreadSanitizer).
template <typename T>
inline T atomicLoadRelaxed(const T *target) noexcept {
    return __atomic_load_n(target, __ATOMIC_RELAXED);
}
//! Relaxed atomic store: the same instruction as a plain store, for a word
//! another thread may read at the same time.
template <typename T>
inline void atomicStoreRelaxed(T *target, T value) noexcept {
    __atomic_store_n(target, value, __ATOMIC_RELAXED);
}
#endif

#if defined(__GNUC__) || defined(__clang__)
	// Hot-path TLS variables: marked initial-exec to bypass libc's
	// `__tls_get_addr` thunk (~15% of total runtime under the
	// global-dynamic default on shared libraries).  IE lowers each
	// access to a single `mov %fs:offset(,%idx,8),%reg` op.
	//
	// (§tls-ie) On ELF *every* allocator TLS variable is initial-exec, the
	// cold ones too (ALLOC_TLS == ALLOC_TLS_IE there; the C++ `thread_local`
	// objects take ALLOC_TLS_IE_ATTR).  Not for speed: a global- or
	// local-dynamic access from inside malloc recurses without bound.
	// glibc grows a thread's DTV inside `__tls_get_addr` with `malloc` /
	// `realloc` -- ours, when the pool is the process allocator -- and the
	// pool's own GD access then re-enters `__tls_get_addr` on the same
	// stale DTV, which grows it again: `_dl_resize_dtv -> malloc ->
	// allocate_chunk_path -> __tls_get_addr -> _dl_update_slotinfo ->
	// _dl_resize_dtv -> ...` until the stack is gone.  It takes only a
	// process that dlopen()s more than ~14 libraries with TLS after
	// startup (glibc's DTV surplus); WSL2's libcuda driver threads hit it
	// in a downstream project, and alloc_tls_dtv_test reproduces it.
	// jemalloc, tcmalloc and mimalloc use initial-exec for the same reason.
	//
	// Cost: none in what can load the library.  IE TLS claims space in the
	// static TLS block, so the library loads only at process start
	// (LD_PRELOAD or a normal -l link) and cannot be dlopen()ed afterwards
	// -- which was already so (INV-22): the hot IE variables alone exceed
	// glibc's surplus for dlopen.  A library loaded at startup gets static
	// TLS of any size; the pool's is ~27 KiB per thread (the 16 KiB
	// cross-thread batch and the 6.4 KiB L1 array are most of it), the same
	// bytes it used before, now reached by %fs offset.
	//
	// macOS keeps its own scheme (KAME_FAST_TSD: a TSD-slot pointer to the
	// global-dynamic page; Mach-O's TLV thunks are a different mechanism).
	//
	// Windows carve-out: `tls_model("initial-exec")` targets the
	// ELF/Mach-O `__tls_get_addr` thunk, which doesn't exist on the
	// Windows ABI — TLS access there goes through the FS/GS segment
	// pointer + `_tls_index` machinery (real `.tls` section) or
	// `__emutls_get_address` (MinGW gcc emulated TLS) instead.  MinGW
	// gcc + lld either silently ignores the attribute or emits a broken
	// section layout across the EXE/DLL boundary, with the symptom that
	// IE-marked TLS reads return garbage in modules / dlopen'd DLLs
	// (observed: kame.exe's allocator activates correctly under inline-
	// compile, but `operator new` from a module crashes the moment it
	// reads `g_thread_freelist_ptr`).  Drop the attribute on Windows;
	// the cost is one `_tls_index`-indirect read per hot-path TLS access
	// (or one `__emutls_get_address` call on emutls builds) — measurable
	// but tiny compared to the cost of a corrupted pool state.
	#if defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
		#define ALLOC_TLS_IE_ATTR
		#define ALLOC_TLS __thread
		#define ALLOC_TLS_IE __thread
	#elif defined(__ELF__) && defined(KAMEPOOLALLOC_DLOPEN_SAFE_TLS)
		// (§tls-dlopen) Opt-in for a pool compiled into a module that is
		// dlopen()ed -- a Python extension, a plugin.  Static TLS cannot
		// come from dlopen (glibc's surplus is a few hundred bytes after
		// startup; the pool needs ~27 KiB), so the module would fail to
		// load ("cannot allocate memory in static TLS block").  Dynamic
		// TLS is safe only while the pool is NOT the process malloc: then
		// glibc's DTV growth inside __tls_get_addr calls libc's malloc, not
		// ours, and nothing recurses.  Hence the two prerequisites below;
		// operator new/delete stay pooled.  Cost: each TLS access goes
		// through __tls_get_addr (or a TLSDESC call) instead of one %fs
		// load.  Do not also pass -ftls-model=initial-exec.
		#if !defined(KAMEPOOLALLOC_NO_LIBC_INTERPOSE) || defined(KAMEPOOLALLOC_FULL_INTERCEPT)
			#error "KAMEPOOLALLOC_DLOPEN_SAFE_TLS needs KAMEPOOLALLOC_NO_LIBC_INTERPOSE and no KAMEPOOLALLOC_FULL_INTERCEPT: dynamic TLS recurses without bound when the pool is the process malloc (INV-22)"
		#endif
		#define ALLOC_TLS_IE_ATTR
		#define ALLOC_TLS __thread
		#define ALLOC_TLS_IE __thread
	#elif defined(__ELF__)
		#define ALLOC_TLS_IE_ATTR __attribute__((tls_model("initial-exec")))
		#define ALLOC_TLS __thread ALLOC_TLS_IE_ATTR
		#define ALLOC_TLS_IE __thread ALLOC_TLS_IE_ATTR
	#else
		#define ALLOC_TLS_IE_ATTR
		#define ALLOC_TLS __thread //TLS for allocations, could be better for NUMA.
		#define ALLOC_TLS_IE __thread __attribute__((tls_model("initial-exec")))
	#endif
#else
	#define ALLOC_TLS_IE_ATTR
	#define ALLOC_TLS thread_local
	#define ALLOC_TLS_IE thread_local
#endif

//! (§33/§34) "1-back skip": when the producer's chunk-search
//! (`allocate_chunk_path` Phase 2 DLL walk) looks for an allocatable
//! chunk, skip not only the pinned chunk but also the one that was
//! pinned immediately before ("1-back").  In a producer→consumer
//! hand-off the consumer's cross-thread frees concentrate on the chunk
//! the producer JUST finished, so that chunk's `m_flags` cacheline is
//! hot with the consumer's CAS-clears; re-pinning it to CAS-SET the
//! same word ping-pongs the cacheline producer↔consumer.  Skipping it
//! for one pin cycle keeps the line in the consumer's cache.
//!
//! DEFAULT ON (since §34).  The skip forces the producer to find a
//! DIFFERENT chunk (2-back+, or acquire a new one) instead of re-pinning
//! 1-back.  Before §34 that re-acquire was an mmap + page-fault (or
//! bitmap-claim + madvise on release), so the skip cost more than the
//! contention it dodged — measured -10..0 % on a single-socket 4-core
//! box, hence the original default-OFF.  §34's unified large-recycle
//! cache made chunk acquire/release a warm LRC pop/push (no syscall, no
//! refault), so the re-acquire is now cheap and the false-sharing
//! avoidance turns net-positive even on a single socket:
//!
//!   bench_xthread_pool -w2 (M free/sec, §34 base, OFF → ON):
//!     8 B   28.6 → 29.9   (+5 %)     256 B  16.6 → 17.6  (+6 %)
//!     64 B  49.8 → 50.6   (+2 %)    1024 B  10.4 → 11.1  (+6 %)
//!                                   4096 B  11.0 → 13.0  (+18 %)
//!   single-thread alloc_minimal_bench: parity (~232 M ops/s, the hot
//!   freelist loop never re-enters the chunk-search path).
//!
//! Net win at every size, memory-neutral, and the rationale is only
//! stronger on multi-socket NUMA (cross-socket `m_flags` bounce is far
//! costlier than the shared-L3 case measured here).  Build with
//! `-DKAME_POOL_ONEBACK_SKIP=0` to turn it back off.
//!
//! Chunk release is unaffected either way — the empty-neighbour
//! `owner_release` path is separate from this allocate-search walk and
//! still visits every chunk.  Memory footprint (`chunks_live`) is
//! identical with and without the skip (verified time-bounded in both).
#ifndef KAME_POOL_ONEBACK_SKIP
	#define KAME_POOL_ONEBACK_SKIP 1
#endif

//! (§group) Orphaned chunks: an exiting thread hands its whole GROUP (its
//! anchor and every chunk pointing at it) onto one of two atomic_shared_ptr
//! chains of anchors, ROOM or FULL; an adopter moves the chunks on a group's
//! head into its own group, and a thread with no group takes one over.  See
//! the §revive / §group comment at m_anc and tests/tlaplus/RevivalGroup.tla.
//! The chains are the atomic_shared_ptr Treiber stack of the earlier
//! chunk-wise orphan chain (design/ORPHAN_CHAIN_INTEGRATION.md,
//! tests/tlaplus/OrphanChain_*.tla, run_orphan_chain.sh), now of anchors and
//! with a serial in their words (OrphanChain_aba.tla); the chunk-wise chain,
//! its scrub and the per-chunk owner-ref are retired.
#include "atomic_smart_ptr.h"
//! (§group) The chunk's embedded PoolAllocator IS the intrusive node of the
//! group chains and the target of m_anc — it uses the intrusive
//! atomic_shared_ptr path (Ref = T, custom disposer) WITHOUT a sizeof
//! completeness probe — the type is self-referential (holds an
//! atomic_shared_ptr<PoolAllocator>) hence incomplete at first use.  Mirrors
//! tests/atomic_intrusive_chain_test.cpp's Node.  (Forward decl carries NO
//! default args — they live on the primary template below.)
template <unsigned int ALIGN, bool FS, bool DUMMY> class PoolAllocator;
template <unsigned int ALIGN, bool FS, bool DUMMY>
struct force_intrusive_ref<PoolAllocator<ALIGN, FS, DUMMY> > : std::true_type {};

//! Allocation unit (1 chunk = N × this).  every mmap region is
//! a uniform 32 MiB block carved into 128 fixed-size 256 KiB "units".
//! A chunk = 1, 2, or 4 contiguous units depending on the per-template
//! `CHUNK_UNITS` (= 1 for ALIGN < 256, = 2 for ALIGN < 1024, = 4 for
//! ALIGN ≥ 1024 = 1024).  The unit size matches the previous an earlier change
//! minimum so cross-thread chunk residency under lazy commit stays
//! tight; the buddy approach replaces the previous 2× growth ladder.
//!
//! O(1) chunk_base lookup from any slot uses `s_back_offset[]` (one
//! byte per unit, per region) — see `PoolAllocatorBase::s_back_offset`
//! below.  `back_off = u - base_u`; a reader does `base_u = u -
//! back_off` and then `chunk_base = region + base_u * 256K`.
#define ALLOC_MIN_CHUNK_SIZE (1024 * 256) //256 KiB unit
//! log2(ALLOC_MIN_CHUNK_SIZE) — used for fast unit-index extraction
//! `unit_idx = pdiff >> ALLOC_MIN_CHUNK_SHIFT`.  Compile-time constant.
#define ALLOC_MIN_CHUNK_SHIFT 18  //log2(256 KiB)
//! Max chunk = 16 units = 4 MiB.  The compile-time bucket templates only
//! ever use CHUNK_UNITS ∈ {1,2,4} (≤ 1 MiB — see the CHUNK_UNITS constexpr
//! below); the larger 8/16-unit chunks are claimed only by the *runtime*
//! N-unit path used for dedicated single-slot large allocations
//! (allocate_dedicated_chunk).  A 16-unit chunk still fits within a 32 MiB
//! region's 128-unit bitmap and within one BitmapWord's claim CAS (≤ 64
//! units/word on 64-bit, ≤ 32 on 32-bit), and back_off (uint8) covers it.
#define ALLOC_MAX_CHUNK_UNITS 16
#define ALLOC_MAX_CHUNK_SIZE (ALLOC_MIN_CHUNK_SIZE * ALLOC_MAX_CHUNK_UNITS)
// OS page size — relevant for the `madvise()` granularity on chunk
// release.  All chunk sizes are multiples of ALLOC_MIN_CHUNK_SIZE
// (= 256 KiB) which auto-satisfies every supported arch's page size.
#if defined(__APPLE__) && defined(__aarch64__)
    #define ALLOC_PAGE_SIZE 16384  // 16 KiB
#elif defined(__powerpc64__) || defined(__POWERPC__)
    #define ALLOC_PAGE_SIZE 65536  // 64 KiB
#else
    #define ALLOC_PAGE_SIZE 4096   // 4 KiB
#endif
//! regions are uniform 32 MiB — no ladder, no growth.  The
//! an earlier change growth-cap macro `GROW_CHUNK_SIZE` is removed; chunk size
//! is now a per-template constant (`PoolAllocator<...>::CHUNK_SIZE`).
//! `NUM_ALLOCATORS_IN_SPACE == 128` matches the bit count of the per-
//! region claim bitmap (BitmapWord bits × BITMAP_WORDS_PER_REGION =
//! UNITS_PER_BITMAP_WORD × BITMAP_WORDS_PER_REGION = 128 units).  Every
//! region is 32 MiB = 128 × 256 KiB regardless of host word size.
//!
//! `ALLOC_MAX_REGIONS` is the VA cap — each region is mmap'd
//! `PROT_READ | PROT_WRITE` upfront (switches the release path
//! from `mprotect(PROT_NONE)` to `madvise(MADV_FREE/DONTNEED)` so
//! reclaim is RSS-cheap without protection toggling).  Total
//! reservation = 32 MiB × N entries.
//!
//!   host         |   N  | total VA cap
//!   -------------+------+--------------------
//!   64-bit       | 3200 | 100 GiB
//!   32-bit       |   96 |   3 GiB  (= full Linux 3G/1G user VA;
//!                |      |   lazy — only mmap'd-on-demand regions
//!                |      |   count against the actual user VA budget,
//!                |      |   so the cap is a ceiling not a reservation)
//!   Windows      | 3200 | (same as 64-bit; pool path opt-in via dylib)
//!
//! Sizing rationale: a general-purpose allocator must accommodate
//! workloads that stretch into the multi-GiB user-heap range without
//! catastrophically aborting (the earlier change's 3 GiB cap was first to expose
//! this — `alloc_only` at 8192 B for 500K iters needs ~4.5 GiB pool
//! and would hit `# of chunks exceeds the limit`).  64-bit hosts have
//! 128 TiB of user VA on macOS / Linux / Windows so a 100 GiB cap is
//! 0.08 % of available VA — trivial in reservation cost.  32-bit
//! matches the practical user-VA ceiling on Linux (3G/1G split).
//!
//! Lazy mmap: `allocate_chunk` only mmaps a region when the previous
//! ones are full.  A workload using 5 regions walks 5 entries in
//! `deallocate`'s region-loop and pays RSS only for those 5 × 32 MiB.
//! Bumping the cap doesn't accelerate steady-state allocation.
//!
//! Cache impact for `s_back_offset[]` (only the COLD chunk-claim /
//! deallocate-region-miss paths touch unused regions' table entries):
//!   * 64-bit: 3200 × 128 × 8 = 3.1 MiB BSS.  Unused entries stay
//!     zero-filled in BSS pages, never paged in.  Hot subset =
//!     populated_regions × 1 KiB; for typical KAME workloads (1-5
//!     populated regions) the working set fits in a few KiB.
//!   * 32-bit: 96 × 128 × 8 = 96 KiB BSS.
//!
//! Cache impact for `s_claim_bitmap[]`:
//!   * 64-bit: 3200 × 2 × 8 = 50 KiB.  L2 only on full scan
//!     (allocate_chunk cold path); steady-state ops touch one word.
//!   * 32-bit: 96 × 4 × 4 = 1.5 KiB.  L1d.
//!
//! `s_mmapped_spaces[]` (the region-base array walked by every
//! deallocate / lookup_chunk):
//!   * 64-bit: 3200 × 8 = 25 KiB.  First N entries (= populated
//!     regions) hot in L1d; rest unused.
//!   * 32-bit: 96 × 8 = 768 B.  L1d.
#define ALLOC_MIN_MMAP_SIZE (1024 * 1024 * 32) //32 MiB = 256 KiB × 128
//! log2(ALLOC_MIN_MMAP_SIZE).  Used as the "region index shift" for the
//! 2-level radix lookup (§13): any pointer's owning region is identified
//! by its upper `64 - ALLOC_MIN_MMAP_SHIFT` bits.
#define ALLOC_MIN_MMAP_SHIFT 25
static_assert((1ull << ALLOC_MIN_MMAP_SHIFT) == (unsigned)ALLOC_MIN_MMAP_SIZE,
              "ALLOC_MIN_MMAP_SHIFT must equal log2(ALLOC_MIN_MMAP_SIZE)");
//! (§13.3) Region-count ceiling.  No longer an array bound — the
//! per-region-index globals (`s_mmapped_spaces[]`, `s_region_has_free[]`)
//! are retired; regions live on a push-only list and their metadata
//! inside themselves.  This constant is now ONLY the default (uncapped)
//! value of the runtime `s_max_regions_cap`, set to the radix tree's full
//! VA coverage so the pool is effectively VA-limited (not array-capped).
#if defined __LP64__ || defined __LLP64__ || defined(_WIN64) || defined(__MINGW64__)
    //! 1 << RADIX_REGION_BITS = 8388608 regions × 32 MiB = 256 TiB — the
    //! 48-bit user-VA range the radix covers (static_assert'd below).
    #define ALLOC_MAX_REGIONS (1 << 23)
#else
    //! 32-bit host: 96 regions = 3 GiB, matching the Linux 3G/1G user-VA
    //! ceiling (mmap fails past this anyway).  Kept small so the
    //! `regions × 32 MiB` byte math in kame_pool_get_max_bytes can't
    //! overflow a 32-bit size_t.
    #define ALLOC_MAX_REGIONS 96
#endif

//! 2-level radix tree for O(1) pointer-to-region lookup (§13,
//! tests/CHUNK_CLAIM_TLA_NOTES.md).  Replaces the O(N) linear walk of
//! `s_mmapped_spaces[]` that every `lookup_chunk(p)` / `deallocate(p)` /
//! `size_of(p)` used to do.
//!
//! Encoding: region index = `p >> ALLOC_MIN_MMAP_SHIFT` (upper bits of
//! the pointer); split into RADIX_L1_BITS + RADIX_L2_BITS.  Picked 12+11
//! = 23-bit region index, which covers 23 + 25 = 48-bit user VA.  This
//! spans every known 64-bit user-VA layout the allocator's own NULL-hint
//! mmaps can land in: x86-64 macOS/Linux/Windows (47-bit), Apple Silicon
//! arm64 (47-bit; PAC reserves the high bits), AND 48-bit aarch64 Linux
//! (where mmap(NULL) may legitimately return [2^47, 2^48) with no hint —
//! the case a 22-bit / 47-bit radix would silently fail to register,
//! later mis-routing that region's frees to libc).  Pointers above 2^48
//! (rare: 52-bit ARM64 LVA or 5-level/57-bit paging — both opt-in only
//! via an explicit mmap hint, never requested here) fall back via the
//! defensive bound check in `radix_lookup` (returns -1, treated as
//! foreign — same outcome as today's "not in `s_mmapped_spaces[]`").
//!
//! Storage:
//!   L1: fixed `[1<<12 = 4096]` `atomic<RadixL2Node*>` in BSS (32 KiB).
//!       Top level is hot-in-L1d on the lookup path.
//!   L2: each populated node is `[1<<11 = 2048]` `atomic<uint32_t>`
//!       slots (8 KiB = 2 pages).  Slot value 0 = unpopulated; non-zero
//!       = present (a pure presence token since §13.3 — the region base
//!       is derived from the pointer, not a stored index).  L2 nodes
//!       are allocated
//!       LAZILY via mmap from `radix_alloc_l2()` (NOT through the
//!       interposed libc malloc — that would recurse).  Each L2 covers
//!       `2^11 × 32 MiB = 64 GiB` of VA, so a 1-TiB workload populates
//!       ~16 L2 nodes (128 KiB committed total).
//!
//! Concurrency: L1 slot install is one CAS (loser munmap's its loser
//! leaf).  L2 slot store is `release`-paired with the reader's
//! `acquire` load on the L1 entry that brought it into view (the L1
//! load synchronizes-with the L2 init store).  No reclamation needed
//! (slots are written once and live for the process lifetime — regions
//! are never unmapped in the current design; §13.2 may revisit).
//!
//! Pointer decomposition (64-bit; ALLOC_MIN_MMAP_SHIFT = 25 ⇒ 32 MiB region):
//!
//!    63        48 47        36 35        25 24              0
//!   ┌───────────┬────────────┬────────────┬─────────────────┐
//!   │ must be 0 │  L1 index  │  L2 index  │  in-region off  │
//!   │  (16 b)   │   (12 b)   │   (11 b)   │     (25 b)      │
//!   └───────────┴────────────┴────────────┴─────────────────┘
//!     bound       \____ region_idx = p >> 25 (23 b) ____/
//!     check       (the 32-MiB region's identity; base = region_idx << 25)
//!
//!     region_idx = p >> 25;  l1 = region_idx >> 11;  l2 = region_idx & 0x7FF
//!
//! 2-level walk (radix_lookup):
//!
//!   s_radix_l1[4096]          BSS, 32 KiB, atomic<RadixL2Node*>
//!        │  [l1]              null leaf ⇒ ABSENT
//!        ▼
//!   RadixL2Node               lazily mmap'd on first insert, 8 KiB
//!     entries[2048]           atomic<uint32_t>, one slot per 32-MiB region
//!        │  [l2]              0 slot ⇒ ABSENT
//!        ▼
//!   RadixKind:  0 ABSENT  foreign pointer → libc free/size
//!               1 POOL    base → RegionMeta      (see region-header diagram)
//!               2 LARGE   base → LargeAllocMeta  (see region-header diagram)
//!
//!   Coverage: each L2 spans 2^11 × 32 MiB = 64 GiB; L1 spans 2^23 × 32 MiB
//!   = 256 TiB (the 48-bit user VA).  bits [63..48] set ⇒ ABSENT (foreign).
//!
constexpr int RADIX_L1_BITS = 12;
constexpr int RADIX_L2_BITS = 11;
constexpr unsigned RADIX_L1_SIZE = 1u << RADIX_L1_BITS;
constexpr unsigned RADIX_L2_SIZE = 1u << RADIX_L2_BITS;
constexpr int RADIX_REGION_BITS = RADIX_L1_BITS + RADIX_L2_BITS;  // 23
//! (§35) Exclusive upper bound on a radix-registrable region base.  A base
//! at or above this has region index ≥ 1<<RADIX_REGION_BITS, which the radix
//! cannot index (`radix_insert`'s `l1 >= RADIX_L1_SIZE` skips it, and
//! `radix_lookup`'s bound check returns ABSENT).  = 2^48 with the 23-bit
//! region index.  `mmap_new_region` / `large_va_raw_map` reject any base ≥
//! this and fall back to libc, so an out-of-window kernel placement (only
//! possible via an explicit >window mmap hint — never requested here)
//! degrades gracefully instead of mis-routing the region's later frees.
//! For multi-region huge spans only the HEAD base must clear this bound
//! (tail slots are never standalone lookup targets).
//!
//! Width-aware: the radix spans `RADIX_REGION_BITS + ALLOC_MIN_MMAP_SHIFT`
//! (= 48) VA bits.  On a platform whose pointers are NARROWER than that — ILP32
//! (`sizeof(uintptr_t)*8 == 32 < 48`) — the radix already covers the ENTIRE
//! address space (every 32-bit base has region index `p>>25` < 2^7, well within
//! the 2^23 table — sparse but correct), so the bound is the whole space and
//! nothing is ever out-of-window.  Computing `1 << 48` directly would be UB on
//! a 32-bit `uintptr_t` (shift count ≥ width), so clamp to `~0` there.
constexpr unsigned RADIX_VA_BITS = RADIX_REGION_BITS + ALLOC_MIN_MMAP_SHIFT; // 48
#if defined(_MSC_VER) && !defined(__GNUC__)
#pragma warning(push)
#pragma warning(disable: 4293) // MSVC warns on the dead ILP32 shift arm (1<<48); clamped to ~0 below
#endif
constexpr uintptr_t RADIX_VA_LIMIT =
    (RADIX_VA_BITS >= sizeof(uintptr_t) * 8u)
        ? ~(uintptr_t)0                          // pointers ⊆ radix span (ILP32)
        : ((uintptr_t)1 << RADIX_VA_BITS);       // 2^48 on LP64/LLP64
#if defined(_MSC_VER) && !defined(__GNUC__)
#pragma warning(pop)
#endif
#if defined __LP64__ || defined __LLP64__ || defined(_WIN64) || defined(__MINGW64__)
// 64-bit: the region-count ceiling equals the radix's full VA coverage.
static_assert(ALLOC_MAX_REGIONS == (1 << RADIX_REGION_BITS),
              "ALLOC_MAX_REGIONS must equal the radix VA coverage "
              "(1 << RADIX_REGION_BITS)");
#endif

//! (§19) Radix slot value semantics — what kind of allocation lives at
//! the 32-MiB-aligned base of a present slot.  Lookup returns this
//! directly; 0 means "absent, foreign pointer".
enum RadixKind : uint32_t {
    KAME_RADIX_ABSENT = 0u,  // no allocation at this base
    KAME_RADIX_POOL   = 1u,  // a PoolAllocatorBase::RegionMeta lives here
    KAME_RADIX_LARGE  = 2u,  // a LargeAllocMeta lives here (§19 large-alloc)
};

struct RadixL2Node {
    // Member name is `entries`, NOT `slots` — Qt defines `slots` as an
    // empty preprocessor token in <QtCore>, so `T slots[N];` at class
    // scope becomes `T [N];`, which Apple Clang then mis-parses as a
    // structured binding (illegal at class scope).  Renamed to keep the
    // header includable from Qt-built TUs (`kame/main.cpp`, etc.)
    // without `#undef slots` gymnastics.
    std::atomic<uint32_t> entries[RADIX_L2_SIZE];  // (§19) RadixKind values
};
static_assert(sizeof(RadixL2Node) == RADIX_L2_SIZE * 4u,
              "RadixL2Node must be exactly RADIX_L2_SIZE * 4 bytes "
              "(atomic<uint32_t>) for a clean 8 KiB layout");

//! Reserved bytes at the head of every chunk.  Layout:
//!   [ 0 ..  7]: chunk-wide SIZE info — `uint64_t`:
//!                 FS=true  (fixed-size chunk): low 32 bits = slot
//!                          size in bytes (= ALIGN; same for every
//!                          slot in the chunk).  Non-zero ⇒ "jump
//!                          straight to bucket-driven dispatch
//!                          without a per-slot header read".
//!                 FS=false (variable-size): 0.  Distinct from FS=true
//!                          and from chunk-released (palloc==0); the
//!                          dealloc path reads the per-slot
//!                          `{bucket, SIZE}` header at `p - 8`
//!                          instead.
//!               High 32 bits: ALIGN (always — for non-templated
//!               dispatchers; see `chunk_header_size_info()`).
//!   [ 8 .. 15]: `PoolAllocatorBase *` palloc (chunk owner).
//!   [16 .. 23]: `DeallocateFn` — non-virtual static trampoline
//!               (per-template) that dispatches the dealloc body.
//!   [24 .. 31]: `SizeOfFn` — slot-size lookup trampoline.
//!               FS=false: reads SIZE from the per-slot
//!               `{bucket, SIZE}` header at `p - 8`.
//!   [32 .. 63]: pad (the low 8 B, [32..39], double as the dedicated-chunk
//!               byte size when size_info low-32 == the DEDICATED sentinel).
//!
//! FS=false slot 0 (bit 0 of m_flags[0]) is the only slot with no predecessor
//! whose last 8 B can host its `{uint32 local_id, uint32 SIZE}` borrow prefix.
//! `allocate_pooled` reaches its prefix via the SAME uniform `slot_start - 8`
//! math used for every slot — with no special-case branch.  Since the §15
//! K_MAX forward-shift, slot 0 (`mempool()`) sits at `chunk_base + K_MAX`, so
//! `slot_start - 8` = `chunk_base + K_MAX - 8` (= +4088): the LAST 8 bytes of
//! the metadata region (reserved tail of the pad after m_flags[]), NOT the
//! [56..63] chunk-header pad (that was the pre-§15 home, when mempool was at
//! +ALLOC_CHUNK_HEADER).  For FS=true and FS=false-m_sizes chunks this tail is
//! just unused pad (neither has a p-8 per-slot header).
//! Slot region (`mempool()`) starts at `chunk_base + ALLOC_CHUNK_K_MAX`
//! (= +4096; §15 forward-shift).  The former `m_mempool` field is retired —
//! the start is derived from `this` (`(char*)this + (K_MAX - HEADER)`).
//!
//! Visual chunk layout (regular vs dedicated, byte offsets from `chunk_base`,
//! which is 256 KiB-aligned).  Metadata occupies [0, K_MAX); the slot region
//! begins at the 256 KiB unit boundary `chunk_base + K_MAX` — the metadata
//! physically lives in the PREVIOUS unit's last page (see §15 below).
//!
//! The physical layout below is SHARED by four slot/metadata schemes; they
//! differ only in three fields — size_info[0..7], the hot-block `m_sizes`
//! pointer, and where each slot's `{local-id, SIZE}` comes from:
//!
//!   scheme            size_info[0..7]  m_sizes   per-slot local-id / SIZE source
//!   ----------------  ---------------  --------  ---------------------------------
//!   FS=true           ALIGN (≠ 0)      null      implicit: local-id 0, SIZE = ALIGN
//!                                                (one size per chunk; no per-slot
//!                                                data, no p-8 read)
//!   FS=false borrow   0                null      `{uint32 local_id, uint32 SIZE}`
//!   (ALIGN < 1024)                               at `p - 8`; slot 0's prefix lives
//!                                                in the metadata's last 8 B
//!                                                [K_MAX-8, K_MAX), every other slot
//!                                                borrows its predecessor's last 8 B
//!   FS=false m_sizes  0                non-null  `m_sizes[bit] = (N<<8)|bucket`,
//!   ("full-usable",                              `bit = (p-mempool) >> m_align_shift`;
//!    ALIGN ≥ 1024)                               slots are FULL N*ALIGN bytes — no
//!                                                p-8 borrow theft (page-aligned
//!                                                requests don't round up a class)
//!   DEDICATED         0xFFFFFFFF       (n/a)     whole chunk = one slot; byte size
//!                                                at hdr[32..39]; m_owner_id stamped
//!                                                0 → dealloc takes the bit-7 cold path
//!
//!   (size_info high-32 = ALIGN for all three bucket schemes; n/a for DEDICATED.)
//!
//!         REGULAR (FS=true / FS=false bucket chunk; FS=false has the two
//!                  sub-modes — borrow vs m_sizes — tabulated above)
//!         =======================================================
//!     +0   ┌────────────────────────────────────────────┐
//!          │ chunk_header (ALLOC_CHUNK_HEADER = 64 B):   │
//!          │   [0..7] size_info   [8..15] palloc        │  <- chunk_header
//!          │   [16..23] DeallocateFn [24..31] SizeOfFn  │     (NOT touched on
//!          │   [32..39] dedicated_size / pad            │      the dealloc
//!          │   [40..63] pad                             │      fast path)
//!     +64  ├────────────────────────────────────────────┤
//!          │ PoolAllocator embed object (placement-new  │
//!          │ at +64, 320 B): vptr, m_last_coalesce_x16; │
//!          │ alignas(64) pads so the hot block starts   │
//!          │ at +128.                                   │
//!    +128  ├────────────────────────────────────────────┤
//!          │ hot block (cache-line-isolated "1b"):      │  <- dealloc
//!          │   m_owner_id, m_fs_flag, m_align_shift,    │     fast-path line
//!          │   m_base_bucket, m_sizes,                  │
//!          │   m_freelist_head[KAME_LOCAL_BUCKETS]      │
//!    +216  │ m_chunk_size; m_flags (-> the bitmap      │
//!          │   below), m_idx, m_count, m_prefill_word   │
//!    +256  ├────────────────────────────────────────────┤
//!          │ alignas(64) m_flags_packed (MASK_CNT,      │  <- cross-thread
//!          │   BIT_A / BIT_Q / BIT_OWNED),              │     free, revival,
//!          │   m_flags_filled_cnt, m_dll_prev/next,     │     groups (§revive
//!          │   refcnt, m_orphan_next, m_anc, m_rv_head, │     / §group)
//!          │   m_rv_next, m_exit_release, m_fit_prev /  │
//!          │   next / cls (§fit), m_owner_self_ref      │
//!    +384  ├────────────────────────────────────────────┤
//!          │ m_flags[] claim bitmap + padding           │
//!          │   (all metadata fits within [0, K_MAX);     │
//!          │    last 8 B [K_MAX-8 .. K_MAX) = FS=false-  │
//!          │    borrow slot-0 {local_id,SIZE} prefix)    │
//! +K_MAX   ├──────────── 256 KiB unit boundary ─────────┤
//!  (4096)  │ slot region = mempool() = chunk_base+K_MAX │  <- user pointers
//!          │   FS=true        : ALIGN-stride slots      │
//!          │   FS=false borrow: {local_id,SIZE} at p-8  │
//!          │   FS=false m_sizes: full slots; id/SIZE in │
//!          │                     m_sizes[] (see table)  │
//! +chunk_size └────────────────────────────────────────────┘
//!
//!         DEDICATED (single-slot large allocation, bit-7 set in back_off)
//!         =======================================================
//!     +0   ┌────────────────────────────────────────────┐
//!          │ chunk_header: size_info low-32 = DEDICATED  │  <- line 0
//!          │   sentinel (0xFFFFFFFF), palloc,           │
//!          │   [32..39] dedicated total byte size       │
//!     +64  ├────────────────────────────────────────────┤
//!          │ K_MAX gap (metadata region; NOT user-      │
//!          │ writable).  At +128 the would-be hot-block │
//!          │ m_owner_id is stamped to 0 by              │
//!          │ allocate_dedicated_chunk, so the dealloc   │
//!          │ fast-path owner-id compare never matches → │
//!          │ it naturally falls to the bit-7 cold path. │
//! +K_MAX   ├──────────── 256 KiB unit boundary ─────────┤
//!  (4096)  │ user data: one contiguous slot, up to      │  <- user pointer
//!          │   chunk_size - K_MAX bytes                 │   (= chunk_base+K_MAX)
//! +chunk_size └────────────────────────────────────────────┘
#define ALLOC_CHUNK_HEADER 64

//! (§15) Forward-shift reservation: every chunk's first byte sits
//! K_MAX bytes BEFORE its first claimed unit's boundary.  Slot region
//! therefore starts at the unit boundary (256 KiB-aligned), giving
//! deterministic page / huge-page alignment for slot data.
//!
//!     chunk_base = unit_boundary[base_unit] - ALLOC_CHUNK_K_MAX
//!     slot region = [chunk_base + K_MAX, chunk_base + chunk_size)
//!                 = [unit_boundary[base_unit],
//!                    unit_boundary[base_unit + CHUNK_UNITS] - K_MAX)
//!
//! The K_MAX bytes of metadata (chunk_header + PoolAllocator object +
//! m_flags + padding) live in the PREVIOUS unit's last page.  Adjacent
//! chunks tile end-to-end: chunk N's last K_MAX bytes are reserved for
//! chunk N+1's metadata (if the next position is later claimed).  This
//! means EVERY chunk's effective slot region is `chunk_size - K_MAX`
//! bytes; one chunk's tail K_MAX is always next-chunk's metadata slot.
//!
//! The first chunk in a region (base_unit = 1) has its metadata in
//! unit 0 (the RegionMeta unit): RegionMeta lives at the start (288 B
//! on LP64), the §page-bucket table at [+4 KiB, +12 KiB), and the last
//! K_MAX bytes hold chunk 1's metadata, so no collision (static_asserts
//! in `deallocate_fs_false_owner` keep the table between the two).
//!
//! K_MAX is sized so that the largest template (smallest ALIGN, biggest
//! count) fits its PoolAllocator object + m_flags array within
//! `K_MAX - ALLOC_CHUNK_HEADER` bytes.  Verified at compile time in the
//! per-template `create()`:
//!   - ALIGN=16, CHUNK_UNITS=1: PoolAllocator (320 B, from +64) + m_flags
//!                              (~2 KiB, from +384) + padding < 4 KiB ✓
//!   - ALIGN=256, CHUNK_UNITS=2: PoolAllocator + m_flags (~256 B) ≪ 4 KiB
//!   - Dedicated chunks: chunk_header only (~64 B) ≪ 4 KiB
//!
//! 4 KiB = one OS page on every supported target.  Convenient because
//! the entire metadata block sits in ONE page (the previous unit's
//! last page), so dealloc's hot-block read touches only that one
//! extra page beyond the slot region's pages.
#define ALLOC_CHUNK_K_MAX 4096

#define ALLOC_CHUNK_HEADER_SIZE_INFO_OFFSET     0   // [ 0.. 7]: chunk SIZE info
#define ALLOC_CHUNK_HEADER_PALLOC_OFFSET        8   // [ 8..15]: palloc
#define ALLOC_CHUNK_HEADER_FN_OFFSET           16   // [16..23]: DeallocateFn
#define ALLOC_CHUNK_HEADER_SIZEOF_FN_OFFSET    24   // [24..31]: SizeOfFn
// [32..39]: dedicated-chunk total byte size (only when SIZE_INFO low-32 ==
// ALLOC_CHUNK_DEDICATED_SIZEINFO).  Reuses the field freed by the retired
// recycle epoch.  A "dedicated" chunk is a single large allocation that
// occupies a whole N-unit chunk (no sub-slot bitmap); deallocate() detects
// the sentinel BEFORE bucket_for_size and releases the whole chunk.
#define ALLOC_CHUNK_HEADER_DEDICATED_SIZE_OFFSET 32  // [32..39]: dedicated chunk bytes
//! SIZE_INFO low-32 sentinel marking a dedicated single-slot large chunk.
//! Distinct from any real ALIGN (≤ 1024) and from 0 (the FS=false marker).
#define ALLOC_CHUNK_DEDICATED_SIZEINFO 0xFFFFFFFFu
// [40..63] free, and [32..39] outside dedicated chunks (the retired
//           recycle epoch's field — DLL/lookup safety comes from BIT_OWNED
//           gating + the live-slot invariant, not an epoch).  The FS=false
//           borrow slot-0 prefix is not here: since §15 it is the last 8 B
//           of the metadata, [K_MAX-8, K_MAX), reached by the uniform
//           `slot_start - 8` (see above).
static_assert(ALLOC_CHUNK_HEADER >= ALLOC_CHUNK_HEADER_SIZEOF_FN_OFFSET + 8 + 8,
              "chunk header must hold SizeOfFn and the dedicated-size word "
              "after it ([24..39]).");
//! `PoolAllocatorBase::m_owner_id`, from chunk_base: past the chunk header,
//! the hot block's first word on GCC and Clang (ALLOC_CHUNK_HEADER + 64).
//! Unlike the header fields it belongs to the embedded object, but every
//! chunk -- dedicated ones included -- carries it there, and
//! `PoolAllocatorBase::chunk_owner_id()` reaches it by
//! `PoolAllocatorBase::owner_id_offset()`, which asks the compiler rather
//! than naming a number: MSVC pads the vfptr out to the class alignment
//! (64, from `alignas(64) m_owner_id`), so there the hot block starts at
//! +64 and `m_owner_id` sits at +128.  See the static_assert after the
//! class.

#define ALLOC_ALIGNMENT 16 //bytes, not 8 but 16 for compatibility
#define ALLOC_MAX_CHUNKS_OF_TYPE \
	(ALLOC_MIN_MMAP_SIZE / ALLOC_MIN_CHUNK_SIZE * ALLOC_MAX_REGIONS)

//! Max distinct sizes a single chunk hands out — depth of its (ALIGN,FS)
//! template's size set; sizes the compact per-chunk freelist
//! `PoolAllocatorBase::m_freelist_head[]` (follow-up "(1b)" §12.3).
//! FS=true chunks serve exactly 1 size (local id 0).  The highest id is
//! 8: ALIGN=256 FS=false serves buckets 32..39 as ids 1..8 (id 0 was
//! bucket 16's until it joined the ALIGN=32 tier, whose six buckets take
//! ids 0..5), so 9 heads.  Defined here (before PoolAllocatorBase) since the class
//! needs it for the array bound; `kBucketLocalId[]` (below) and a
//! BucketTraits-derived static_assert (allocator.cpp) verify no
//! (ALIGN,FS) tier exceeds this and that ids are collision-free.
constexpr int KAME_LOCAL_BUCKETS = 9;

class PoolAllocatorBase;
//! Cross-dealloc batch entry — paired chunk + slot pointers.  Defined
//! here so `PoolAllocatorBase::batch_return_to_bitmap` and
//! `CrossDeallocBatch::buf[]` (in allocator.cpp) share the exact same
//! layout — no per-chunk slot-pointer copy on flush, no SoA/AoS
//! translation; `batch_return_to_bitmap` reads `entries[k].slot`
//! directly from the caller's buffer.
//!
//! `CrossDeallocBatch` keeps a sentinel `{nullptr, nullptr}` entry at
//! the position one past the live count, so the chunk-side walker
//! only needs `while(entries[k].chunk == this)` — no `k < n_max` test
//! in the inner loop.  Trailing sentinel is invariant by flush
//! contract (any non-trivial chunk pointer `this` differs from
//! nullptr, so the walk always terminates at the boundary).
struct CrossDeallocEntry {
	PoolAllocatorBase *chunk;
	void              *slot;
};

//! (§hot-tls) Unified per-thread hot TLS page — forward declaration.
//! Defined fully after AllocSlot/ALLOC_NUM_BUCKETS below.
//! All hot alloc/dealloc state in one struct so a single fast-TSD read
//! (macOS: mrs TPIDRRO_EL0 + one load) or one initial-exec TLS access
//! (Linux: mov %fs:offset) covers everything.
struct KameTlsPage;

//! Sentinel for an empty radix cache slot — guaranteed not to match any
//! real region base (real bases are 32 MiB-aligned user-space addresses;
//! all-ones is the kernel-space top address with low bits set).
static constexpr uintptr_t RADIX_CACHE_EMPTY = ~(uintptr_t)0;

//! Forward declaration of the hot TLS page accessor.  Full definition
//! (and KameTlsPage struct) follows after AllocSlot/ALLOC_NUM_BUCKETS.
//! Used by PoolAllocatorBase::radix_lookup and ::deallocate inlines.
KameTlsPage *kame_page() noexcept;

class PoolAllocatorBase {
public:
	//! Signature of the per-chunk dealloc trampoline stored in the
	//! chunk header at offset `ALLOC_CHUNK_HEADER_FN_OFFSET` (= 8).
	//! Set by `allocate_chunk` to `&PoolAllocator<ALIGN,FS,DUMMY>::
	//! deallocate_pooled_static`, a non-virtual static wrapper that
	//! casts `base` to the bound derived type and calls its inline
	//! `deallocate_pooled_impl`.  Replaces vtable dispatch on the
	//! `deallocate_<>` hot path: 1 load (function pointer, same cache
	//! line as `palloc`) + 1 indirect branch, vs. the previous
	//! 2 loads (vtable + slot) + 1 indirect branch.  Saving on macOS
	//! arm64 with cache-hot vtable: ~1-2 cycles per dealloc; on
	//! NUMA / cache-cold vtable: more.
	using DeallocateFn = bool (*)(PoolAllocatorBase *base, char *slot);

	//! Signature of the per-chunk slot-size trampoline stored at chunk-
	//! header offset `ALLOC_CHUNK_HEADER_SIZEOF_FN_OFFSET` (= 16).
	//! Used by `pool_slot_size(p)` / `realloc()` to recover the size of
	//! an allocated slot without a vtable call.  Per-(ALIGN,FS,DUMMY)
	//! instantiation:
	//!   - FS=true   → return ALIGN (compile-time constant)
	//!   - FS=false  → decode N from `m_sizes[idx]>>sidx`, return N*ALIGN
	using SizeOfFn = std::size_t (*)(PoolAllocatorBase *base, char *slot);

	virtual ~PoolAllocatorBase() = default;
	//! regions are uniform 32 MiB, so `deallocate_<>` no longer
	//! needs the per-level compile-time CHUNK_SIZE template parameter.
	//! Collapsed to a single non-template function with a runtime
	//! region-walk loop — eliminates the 24/96-level template recursion
	//! that previously generated one inlined copy of the body per
	//! ladder level (icache bloat scaling with ALLOC_MAX_REGIONS).
	//! Free `p` (pool slot or, for a foreign pointer, via libsystem).
	//! VOID + self-contained: the foreign fallback lives INSIDE
	//! `deallocate_cold`, so every caller is a pure tail-call and the lean
	//! FS=true hot path needs NO stack frame (no prologue spill, no `bl`).
	//! `always_inline` (see the def) expands it into free / operator
	//! delete / kame_pool_free.
	static inline void deallocate(void *p) noexcept;
	//! Cold off-ramp for `deallocate` — VOID + self-contained: a foreign /
	//! released pointer is libsystem-freed in place (no caller-side
	//! fallback, no wrapper hop).  Handles every case the lean hot path
	//! does NOT inline: region-cache miss (foreign / large / first-touch),
	//! and owner-mismatch (cross-thread / released / dedicated /
	//! post-teardown).  noinline+cold so its calls (deallocate_large_va,
	//! the per-template DeallocateFn, deallocate_chunk, large_recycle_push,
	//! libsystem_free_for_pool) never spill into the hot path.
	static void deallocate_cold(void *p) noexcept;
	//! (§thread-list) Thread exit: put slot `s` -- on one of the exiting
	//! thread's lists, so in one of its chunks -- back onto that chunk's
	//! freelist for its local id, for the exit walk to drain to the bitmap.
	static void tl_return_to_chunk(char *s) noexcept;
	//! FS=false owner-free helper for `deallocate`.  Split out (noinline)
	//! so the FS=true 64 B hot path in `deallocate` stays lean/inlinable.
	//! `chunk_base` is pre-resolved by the caller; only this-thread-owned
	//! FS=false chunks reach here.  Void: a garbage local-id tail-calls
	//! `deallocate_cold`.
	static void deallocate_fs_false_owner(char *chunk_base, void *p, KameTlsPage *pg) noexcept;
	//! Look up the slot size (bytes) for a pointer.  Returns 0 if `p`
	//! is not a pool slot (foreign / libsystem-malloc'd / null).  Uses
	//! the same chunk-header pattern as `deallocate` and dispatches
	//! the slot-size lookup through the chunk's `SizeOfFn`.
	static inline std::size_t size_of(void *p);
	//! Dedicated single-slot large allocation (sizes between
	//! ALLOC_MAX_BUCKETED_SIZE and a 16-unit chunk's payload = 4 MiB − 64 B).
	//! Claims a whole N-unit chunk (no sub-slot bitmap) and returns
	//! chunk_base + ALLOC_CHUNK_HEADER; freed via the s_back_offset bit7
	//! path in deallocate() / size_of().  Returns nullptr (caller falls
	//! through to std::malloc) when the payload is too large or the region
	//! cap is hit.
	static void *allocate_dedicated_chunk(std::size_t size) noexcept;
	//! (§22) Public forwarder to the protected `deallocate_chunk` (the
	//! N-bit bitmap-CAS claim-clear + madvise that truly releases a
	//! dedicated chunk).  Exists so the namespace-level large-recycle
	//! cache (allocator.cpp) can release a recycled dedicated chunk on
	//! eviction / thread-exit.  The evicting thread is the chunk's unique
	//! owner (the claim bits stay set while cached, so no other thread can
	//! re-claim it; the release is a single-winner CAS), hence race-free.
	static void recycle_release_chunk(char *chunk_base,
	                                  std::size_t chunk_size) noexcept;
	//! Address-only chunk lookup.  Returns nullptr if `p` does not
	//! belong to any pool chunk (or the chunk has been released).
	//! Used by `drain_thread_slot_freelists` to handle the case where
	//! `m_slots[bucket].freelist_head` holds slots from multiple
	//! chunks of the same PoolType (e.g. FS=false sizes 96/128/160/192
	//! all share `PoolAllocator<32, false>`; a chunk transition triggered
	//! by one bucket can leave another bucket's freelist pointing into the
	//! old chunk, yet both old- and new-chunk slots land on the same
	//! freelist through the shared `s_tls.my_chunk == this` owner check).  Implemented
	//! as a for-loop walk of `s_mmapped_spaces[]` — each region is a
	//! uniform 32 MiB, and `s_back_offset[]` maps any claimed unit back
	//! to its chunk base in O(1).
	static inline PoolAllocatorBase *lookup_chunk(void *p) noexcept;
	//! Total live chunks across all regions, summed from
	//! `s_claim_bitmap[]` (popcount of set bits).  Diagnostic probe for
	//! tests that want to verify release paths actually fire — leak in
	//! the chunk-release path would show as monotonic growth across
	//! repeated alloc/free cycles.  Relaxed loads (rare path, hint
	//! only; the snapshot races against concurrent
	//! claim / release CAS but each bit is consistent at the moment of
	//! its read).
	static int count_live_chunks() noexcept;
	//! Null out this thread's `s_my_chunk` for this chunk's ALIGN type.
	//! Called from `AllocThreadExitCleanup` after freelist flush, before pin
	//! count decrement.  Prevents stale `s_my_chunk` from pushing to
	//! a dead freelist when later TLS destructors (e.g.
	//! `RunnerCounterRegistration` via `pthread_key`) do heap
	//! alloc/dealloc after `AllocThreadExitCleanup` has already run.
	virtual void clear_owner_tls() noexcept {}
	//! Batch return of a contiguous run of CrossDeallocEntries whose
	//! `chunk == this` to the bitmap.  Each override walks
	//! `entries[k]` while `entries[k].chunk == this` (terminating on
	//! the trailing `{nullptr, nullptr}` sentinel or the next chunk's
	//! group), merges adjacent same-m_flags-word slots into one CAS
	//! per word, and returns the number of entries it consumed so the
	//! caller can advance past them.  Pure virtual — each
	//! `PoolAllocator<ALIGN, FS, DUMMY>` supplies its own ALIGN /
	//! per-FS-variant counter logic.
	//!
	//! Caller contract:
	//!   * `entries[0].chunk == this` on entry (else returns 0);
	//!   * `entries[k].chunk` for k ≥ count past the buffer is
	//!     `nullptr` (the sentinel) so the inner loop's chunk
	//!     comparison terminates without needing a count test.
	virtual int batch_return_to_bitmap(
	    const CrossDeallocEntry *entries) noexcept = 0;
	//! (§tl-cap) A free of the thread's own slot whose list for the bucket
	//! is full: the slot straight back to its chunk (owner_return).  Cold.
	static void owner_spill(PoolAllocatorBase *chunk, void *p) noexcept;
	//! (§tl-cap) A null-terminated list of the thread's slots back to their
	//! chunks, a run of one chunk's slots at a time.
	static void tl_return_list(char *head) noexcept;
	//! The chunk a pooled slot lies in, by its region's back-offset table.
	static PoolAllocatorBase *chunk_of_slot(char *s) noexcept;
	//! (§tl-cap) Owner thread, live: clear the bits of `entries` -- slots of
	//! this chunk, sentinel-terminated as for batch_return_to_bitmap -- then
	//! release the chunk if that emptied it, else file it where a miss looks
	//! for room (§fit).
	virtual void owner_return(const CrossDeallocEntry *entries) noexcept = 0;

	//! Adaptive holding hint: last `batch_return_to_bitmap` call's
	//! coalescing factor for this chunk, in fixed-point ×16
	//! (16 = 1.0× = no coalescing benefit, 24 = 1.5× = 33 % CAS
	//! saved, 32 = 2.0× = 50 % saved, etc.).  Updated `relaxed` on
	//! each batch — it's a hint, not authoritative; races are
	//! benign (next push reads slightly stale value, no
	//! correctness impact).  Read by `CrossDeallocBatch::
	//! push_direct` to decide adaptively whether to hold (route to
	//! the per-thread holding buf for further coalescing
	//! accumulation) or dispatch immediately.  Epsilon-greedy
	//! explore in the caller occasionally force-holds regardless,
	//! so a chunk whose factor dropped below threshold can be
	//! re-evaluated.
	std::atomic<uint8_t> m_last_coalesce_x16{16};
	//! Freelist-miss slow allocate.  Called from `new_redirected`'s
	//! cold path through this chunk's vtable; runs the bitmap-CAS /
	//! chunk-claim / create_allocator path with this template
	//! instantiation's compile-time ALIGN.  `bucket` is the table
	//! index of the freelist that missed, used to refresh
	//! `m_slots[bucket].freelist_head` to the (possibly advanced)
	//! `s_tls.my_chunk`'s freelist cell.  Pure virtual
	//! so the dispatch is per-(ALIGN,FS) without a separate
	//! function-pointer table.
	virtual void *slow_allocate(unsigned bucket, std::size_t size) noexcept = 0;
	//! Public read-only accessor for `m_chunk_size` — used by
	//! anonymous-namespace helpers (e.g. `drain_thread_slot_freelists`)
	//! that need to compute `chunk_base = head & ~(chunk_size - 1)`
	//! without a per-template dispatch (the helper iterates all
	//! buckets and slots from all chunk-template instantiations may
	//! coexist on its freelists).  Returns the chunk-size stamped by
	//! `allocate_chunk()` at chunk-claim time.
	std::size_t chunk_size() const noexcept { return m_chunk_size; }

	//! Slot region start = `chunk_base + ALLOC_CHUNK_K_MAX` (§15
	//! forward-shift).  Constexpr-derivable from `this` because the
	//! PoolAllocator object is always placement-new'd at
	//! `chunk_base + ALLOC_CHUNK_HEADER`, so the slot region is
	//! `(char*)this + (K_MAX - HEADER)` — a 4032-byte offset shared by
	//! every template.  This identity replaces the former `m_mempool`
	//! field, saving 8 bytes from the cache-line-1 hot block (now packs
	//! more of `m_freelist_head[]` into the same line) and turning the
	//! hot-path `chunk_obj->m_mempool` load into a LEA off `this`.
	char *mempool() noexcept {
	    return reinterpret_cast<char *>(this)
	         + (ALLOC_CHUNK_K_MAX - ALLOC_CHUNK_HEADER);
	}
	const char *mempool() const noexcept {
	    return reinterpret_cast<const char *>(this)
	         + (ALLOC_CHUNK_K_MAX - ALLOC_CHUNK_HEADER);
	}
protected:
	PoolAllocatorBase() = default;
	virtual bool deallocate_pooled(char *p) = 0;

	template <class ALLOC>
	static ALLOC *allocate_chunk();
	//! Runtime N-unit chunk claim (1..ALLOC_MAX_CHUNK_UNITS).  Walks the
	//! region bitmaps (two passes, incl. fresh aligned mmap), wins a
	//! single-word CAS over `chunk_units` contiguous, chunk_units-aligned
	//! claim bits, writes `s_back_offset[base..] = (u | back_off_flag)`,
	//! and returns the chunk_base address (NO chunk_header / writeBarrier
	//! — the caller writes those).  Returns nullptr if the region cap is
	//! reached.  (§74) The SINGLE region-walk + mmap + bitmap-claim site:
	//! used by both the dedicated single-slot large path
	//! (`allocate_dedicated_chunk`, back_off_flag 0x80) AND the compile-time
	//! bucket templates (`allocate_chunk<ALLOC>()`, back_off_flag 0, calling
	//! with `chunk_units = ALLOC::CHUNK_UNITS`).
	static char *claim_chunk(unsigned chunk_units,
	                         std::uint8_t back_off_flag) noexcept;
	//! Release a chunk back to PROT_NONE.  Clears the chunk header
	//! pointer at `chunk_base`, mprotect's the chunk back to PROT_NONE,
	//! and clears the matching claim bit in `s_claim_bitmap[]` (region
	//! + bit located via a walk over `s_mmapped_spaces[]`).  Called
	//! both from the owner-side `deallocate_<>` last-slot release path
	//! and from the cross-batch `batch_return_to_bitmap` suicide path.
	//!
	//! `reclaim_pages` gates the `madvise(MADV_FREE/DONTNEED)`
	//! call.  Default `true` for the normal mid-run release paths
	//! (cross-thread last-slot, owner-side empty, allocate-failure
	//! cleanup) where eager page reclaim controls long-running-process
	//! RSS.  `release_dll_chunks_for_thread()` passes `false` — at
	//! thread-exit, `madvise(MADV_DONTNEED)` on every chunk was
	//! consuming ~30 % of bench-style `alloc_only` time (perf-confirmed
	//! on Linux: `clear_page_erms` + `free_pages_and_swap_cache` cost
	//! per chunk; ~2000 chunks × ~100 µs each); skipping it lets the
	//! kernel reclaim pages on process exit / OOM pressure rather than
	//! eagerly on every thread teardown.  Saved pages are still
	//! protected by the global `m_max_reserved_bytes` cap.
	static void deallocate_chunk(char *chunk_base, size_t chunk_size,
	                             bool reclaim_pages = true);


	//! (§34) Re-stamp `back_offset[]` for every unit of the chunk at
	//! `chunk_base` (size `chunk_size`) with `u | back_off_flag`.  Used
	//! when a chunk is popped from the large-recycle cache for reuse by
	//! a DIFFERENT tier than it was cached as: dedicated chunks tag
	//! back_off bit7 (0x80), bucket chunks leave it clear (0).  Because
	//! the two tiers now share the LRC_CHUNK size-class slots (§34
	//! unified recycle), a popped block may carry the other tier's tag;
	//! the consumer re-stamps to its own.  `chunk_units = chunk_size /
	//! ALLOC_MIN_CHUNK_SIZE`.  Plain stores — caller owns the block
	//! (taken via the LRC CAS), units stay claimed, no concurrent writer.
	static void restamp_back_offset(char *chunk_base, size_t chunk_size,
	                                std::uint8_t back_off_flag) noexcept;

	//! (§34) Bucket-chunk release entry point: try to park the empty
	//! chunk in the large-recycle cache (LRC_CHUNK) so its units stay
	//! claimed and its pages stay warm — skipping the `madvise` +
	//! bitmap-clear that `deallocate_chunk` would do.  Falls through to
	//! `deallocate_chunk` (true release) when the cache is full / over
	//! cap.  MUST NOT be called from `deallocate_chunk` itself (that is
	//! the LRC eviction backend — would recurse); call it from the
	//! "chunk became empty" sites (owner_release, thread-exit,
	//! cross-thread last-slot).  `chunk_size` is the template's
	//! compile-time CHUNK_SIZE (256 KiB / 512 KiB / 1 MiB).
	static void bucket_release_chunk(char *chunk_base,
	                                 size_t chunk_size) noexcept;
	//! (§21) Thread-exit release: `deallocate_chunk`, madvising the slot
	//! pages unless `kame_pool_set_thread_exit_reclaim(0)`.  Also reached
	//! from the disposer for an exiting owner's anchor (§revive).
	static void exit_release_chunk(char *chunk_base, size_t chunk_size) noexcept;

public:
	//! (§75) RT pre-reserve: create `n` fully-published regions up front
	//! (optionally prefaulting their slot pages) so no realtime-path
	//! allocation has to mmap one.  Public because the `kame_pool_*` C API
	//! forwards to it, same as `recycle_release_chunk`.  Returns how many
	//! were created (< n on region cap / mmap refusal).
	static unsigned reserve_regions(unsigned n, bool prefault) noexcept;

	//! (§75 / G6) Pin every currently-mapped pool region into RAM
	//! (`mlock` / `VirtualLock`), or release the pins (`lock == false`).
	//! Walks the per-NUMA region lists — which is why this can be *surgical*
	//! where `mlockall(MCL_FUTURE)` cannot: it pins the pool's own memory and
	//! nothing else.  Returns the byte count actually (un)locked; a short
	//! return means `RLIMIT_MEMLOCK` was hit partway, which is reported rather
	//! than treated as fatal.  Only regions existing at call time are covered,
	//! so call it AFTER `prewarm` / `reserve_regions`.
	static std::size_t mlock_regions(bool lock) noexcept;

	//! (§75 / G6a) Re-apply the transparent-hugepage `policy` (0 = system,
	//! 1 = MADV_HUGEPAGE, 2 = MADV_NOHUGEPAGE) to every region mapped so far.
	//! `mmap_new_region` applies the policy at claim time, but regions are
	//! created LAZILY — this walk is what stops a policy set after the first
	//! allocation from missing everything already mapped.  Returns the bytes
	//! advised; 0 for policy 0 (Linux has no "clear" advice, so the neutral
	//! state cannot be restored on an already-advised region) and 0 on
	//! platforms with no THP.
	static std::size_t thp_advise_regions(int policy) noexcept;

	//! Cache-line-isolated hot block for the deallocate owner-free fast
	//! path (follow-up "(1b)", tests/CHUNK_CLAIM_TLA_NOTES.md §12.3).  All
	//! members are write-once at `allocate_chunk` and immutable for the
	//! chunk's life, so the fast path reads them with no coherence cost
	//! beyond the initial store, and NEVER touches chunk_header's cache
	//! line (chunk_base[0..63] — palloc at +8, size_info at +0).
	//!
	//! ALIGNMENT: the embedded PoolAllocator object sits at chunk_base +
	//! ALLOC_CHUNK_HEADER (= 64) and chunk_base is 256 KiB-aligned, so the
	//! object is EXACTLY 64-aligned — `alignas(128)` (Apple Silicon's
	//! KAME_CACHE_LINE) would be UB here (placement-new of a 128-aligned
	//! type at a 64-aligned address) and the member would not actually be
	//! 128-aligned.  64 suffices because the object already starts at +64:
	//! the hot block lands at object-offset >= 64 = absolute >=
	//! chunk_base+128, a line distinct from chunk_header[0..63] for both
	//! 64 B (x86-64) and 128 B (Apple Silicon) targets.  (256 B (Fujitsu)
	//! would need moving ALLOC_CHUNK_HEADER — out of scope.)
	//!
	//!   m_owner_id    : owner-thread id; freeing thread matches its
	//!                   `KameTlsPage::owner_id` (0 = unassigned/released,
	//!                   never matches a live thread).  Also the released signal:
	//!                   `deallocate_chunk` clears it to 0 so the fast path
	//!                   rejects a released chunk WITHOUT reading palloc.
	//!   m_fs_flag     : redundant copy of chunk_header.size_info's
	//!                   FS=true/false discriminator (true => FS=true).
	//!                   On the owner-free fast path it picks where the
	//!                   slot's bucket comes from: FS=true =>
	//!                   RegionMeta::unit_bucket (the chunk serves one size);
	//!                   FS=false => the slot prefix at p-8 (borrow) or the
	//!                   §page-bucket table (full-usable).
	//!
	//! FREELIST INDEXING (§12.3):
	//!   m_freelist_head[] is indexed by COMPACT per-chunk LOCAL id, not
	//!   global bucket.  KAME_LOCAL_BUCKETS (= 9) covers the highest id
	//!   (ALIGN=256 FS=false serves buckets 32..39 as ids 1..8; id 0 was
	//!   bucket 16's, now in the ALIGN=32 tier).  `kBucketLocalId[]`
	//!   maps bucket -> local id.  (§thread-list) The hot paths use
	//!   neither: a malloc pops the thread's own list for the bucket,
	//!   `KameTlsPage::m_slots[bucket]`, and an owner free pushes onto it,
	//!   whichever chunk holds the slot.  A chunk's heads hold only an
	//!   FS=true chunk's pre-filled or word-claimed slots until a miss
	//!   splices them onto that list (tc_miss), and the slots an exiting
	//!   thread hands back for the exit walk (tl_return_to_chunk).
	alignas(64) uint32_t m_owner_id;
	//! `m_owner_id` of the chunk at `chunk_base`, read or stamped as a
	//! uint32_t -- for code that may not yet know a PoolAllocator object
	//! lives there.
	//! The free paths compare it before they know which kind of chunk they
	//! hold, and a dedicated chunk is stamped here without ever having held
	//! an object; `chunk_obj->m_owner_id` on such memory is member access
	//! within no object of the type, which UBSan's -fsanitize=vptr reports
	//! (GCC's -fsanitize=undefined includes it; Apple clang's does not).
	//! A uint32_t access names only the member's own type, which also
	//! keeps it aliasable with `m_owner_id` in TBAA -- a separate struct
	//! describing the hot block would not be.  Same address, same load or
	//! store.
	//!
	//! Relaxed atomics, like every m_owner_id access: other threads compare
	//! it on their free paths while its owner stamps or clears it (TSan).
	//! Relaxed is enough because owner ids are never reused and a non-zero
	//! id is only ever stored by the thread it names, so a thread can match
	//! only its own store.
	//!
	//! `m_owner_id` from chunk_base.  A member function body is a
	//! complete-class context, so offsetof is usable here although the
	//! class is still open; it is conditionally-supported on a polymorphic
	//! class, which GCC, Clang and MSVC all support for one without virtual
	//! bases, GCC and Clang with a warning.
#if defined(__GNUC__)
  #pragma GCC diagnostic push
  #pragma GCC diagnostic ignored "-Winvalid-offsetof"
#endif
	static constexpr std::size_t owner_id_offset() noexcept {
		return ALLOC_CHUNK_HEADER + offsetof(PoolAllocatorBase, m_owner_id);
	}
#if defined(__GNUC__)
  #pragma GCC diagnostic pop
#endif
	static uint32_t chunk_owner_id(const char *chunk_base) noexcept {
		return atomicLoadRelaxed(reinterpret_cast<const uint32_t *>(
		    chunk_base + owner_id_offset()));
	}
	static void set_chunk_owner_id(char *chunk_base, uint32_t id) noexcept {
		atomicStoreRelaxed(reinterpret_cast<uint32_t *>(
		    chunk_base + owner_id_offset()), id);
	}
	bool      m_fs_flag;
	//! (§16) m_sizes mode discriminator/shift for the dealloc fast path.
	//!   m_sizes      : null for borrow-scheme chunks (FS=true, or FS=false
	//!                  ALIGN<1024 — per-slot {local_id,SIZE} prefix at p-8).
	//!                  Non-null for FS=false ALIGN>=1024 ("full-usable"
	//!                  mode): points at the per-chunk `m_sizes[bit]` array
	//!                  (one uint16 per bitmap bit = slot start), packed
	//!                  `(N << 8) | bucket` (§thread-list).  Lets a large-slot chunk hand
	//!                  out FULL `N*ALIGN`-byte slots (no 8-byte borrow
	//!                  theft) so power-of-2 page-aligned requests don't
	//!                  round up to the next size class (was 50 % waste).
	//!   m_align_shift: log2(ALIGN); fast path computes the slot's bit index
	//!                  `(p - m_mempool) >> m_align_shift` to index m_sizes.
	//! Both sit in the hot block (cache line with m_owner_id) so the
	//! borrow-mode null check is free — a borrow chunk reads m_sizes
	//! (already-loaded line), sees null, and falls to the p-8 prefix exactly
	//! as before, never touching m_mempool / the m_sizes array.
	uint8_t   m_align_shift;
	uint16_t  m_base_bucket;     // FS=true: the bucket it serves; off the hot paths
	uint16_t *m_sizes;
	//! (§thread-list) Retired with the per-bucket shortcut: the FS=true
	//! free-slot ring that reused m_sizes' 8 bytes (§L0-FIFO), its depth-1
	//! variant (§L0-STASH) and the word cache's claimed-word mask
	//! (§word-cache) all lived in this chunk's [1..4] cells, reached
	//! through the shortcut; the thread lists keep no slot in a chunk cell
	//! (the word cache's claim lives on in allocate_pooled).  Their
	//! measurements are in the git history.
#if (defined(KAME_FS_CHUNK_FIFO) && KAME_FS_CHUNK_FIFO) \
    || (defined(KAME_FS_CHUNK_STASH) && KAME_FS_CHUNK_STASH) \
    || (defined(KAME_FS_WORDCACHE) && KAME_FS_WORDCACHE)
  #error "KAME_FS_CHUNK_FIFO / KAME_FS_CHUNK_STASH / KAME_FS_WORDCACHE are retired (§thread-list)"
#endif
	//! Per-chunk owner-side cells, indexed by compact LOCAL id (§12.3):
	//!   FS=false: [0..8] = owner freelist heads, one per local id.
	//!   FS=true : [0] = the owner freelist head (single size class).
	char     *m_freelist_head[KAME_LOCAL_BUCKETS];

	//! Owner-thread freelist push/pop (LIFO; freed slot's first 8 bytes
	//! hold the next pointer).  `local` is the chunk's local-id (NOT the
	//! global bucket).  No atomics — only the owner thread touches its
	//! chunk's freelists.  (§thread-list) They hold an FS=true chunk's
	//! pre-filled slots until a miss splices them onto the thread's list,
	//! and the slots an exiting thread hands back for the exit walk.
	//! (§tl-cap) A chain spliced onto a thread's list must carry 0 in each
	//! slot's second word: the pre-fill and the whole-word claim write it;
	//! freelist_push, used only by the exit hand-back, need not.
	inline void freelist_push(unsigned local, void *p) noexcept {
		*reinterpret_cast<char **>(p) = m_freelist_head[local];
		m_freelist_head[local] = static_cast<char *>(p);
	}
	inline void *freelist_pop(unsigned local) noexcept {
		char *head = m_freelist_head[local];
		if( !head)
			return nullptr;
		m_freelist_head[local] = *reinterpret_cast<char **>(head);
		return head;
	}

protected:
	// `m_mempool` retired — see `mempool()` accessor above.  Derived from
	// `this` directly because §15 pins the PoolAllocator object at
	// `chunk_base + ALLOC_CHUNK_HEADER`.

	//! Chunk size for this PoolAllocator instance.  Stamped by
	//! `allocate_chunk()` from the per-level ladder value.  Read by
	//! the cross-batch `batch_return_to_bitmap` chunk-release path
	//! (FS=true and FS=false overrides) so it can call
	//! `deallocate_chunk(chunk_base, chunk_size)` after `cross_release`
	//! returns true and BEFORE the `delete this` self-suicide cascade
	//! — clearing the chunk-header pointer + claim bit, and
	//! mprotect-ing the mempool back to PROT_NONE.
	//! The owner-side dealloc path returns `true` from
	//! `deallocate_pooled` and `PoolAllocatorBase::deallocate_<>`
	//! calls `deallocate_chunk(chunk_base, CHUNK_SIZE)` directly
	//! with the template's compile-time chunk_size.
	size_t m_chunk_size = 0;

public:

public:


	//! runtime cap on the number of mmap regions
	//! `allocate_chunk` may claim.  Initialised to
	//! `ALLOC_MAX_REGIONS` (= no further restriction beyond the
	//! compile-time ceiling) and overridable at runtime via
	//! `kame_pool_set_max_bytes()` in allocator.h.  Loaded relaxed
	//! on the cold mmap path; never read on the alloc/free hot path.
	static std::atomic<int> s_max_regions_cap;

	//! (§21) Whether the thread-exit DLL teardown
	//! (`release_dll_chunks_for_thread`) madvise's the slot pages of the
	//! chunks it releases.  Default TRUE — RSS is returned promptly when a
	//! thread exits, closing the only "advise-skip" exception in the
	//! release protocol (mid-run releases always madvise).  Set FALSE via
	//! `kame_pool_set_thread_exit_reclaim(0)` to restore the prior
	//! perf-optimised behaviour (skip the ~30 % thread-exit madvise cost
	//! and let the kernel batch-reclaim at process exit) for workloads
	//! that spawn/exit threads rapidly and don't care about steady-state
	//! RSS.  Loaded relaxed on the (cold) thread-exit path only.
	static std::atomic<int> s_thread_exit_reclaim;

	//! read-only accessor used by `kame_pool_reserved_bytes`.
	//! (§13.3) O(1): returns the live populated-region counter maintained
	//! by `mmap_new_region` (was an O(N) walk of the retired
	//! `s_mmapped_spaces[]`).
	static std::size_t populated_region_count() noexcept {
		int n = s_region_count.load(std::memory_order_relaxed);
		return n > 0 ? (std::size_t)n : 0;
	}

	enum {NUM_ALLOCATORS_IN_SPACE = ALLOC_MIN_MMAP_SIZE / ALLOC_MIN_CHUNK_SIZE};
	static_assert(NUM_ALLOCATORS_IN_SPACE == 128,
		"NUM_ALLOCATORS_IN_SPACE expected to be 128 — total bit count "
		"of the per-region chunk-claim bitmap "
		"(BitmapWord × BITMAP_WORDS_PER_REGION).");
	//! Word type for `s_claim_bitmap[]`.  Picked per-target so the
	//! chunk-claim CAS remains genuinely lock-free:
	//!   * Hosts where `atomic<uint64_t>` is always-lock-free
	//!     (`ATOMIC_LLONG_LOCK_FREE == 2`) — 64-bit hosts, and 32-bit
	//!     hosts with hardware DCAS (x86 CMPXCHG8B / ARMv7 LDREXD):
	//!     `uint64_t`, 2 words per region.
	//!   * Hosts without DCAS — fall back to `uint32_t`, 4 words per
	//!     region.  Requires single-word atomic<uint32_t> to be
	//!     always-lock-free (true on every architecture this allocator
	//!     supports).
	//!
	//! 1-bit encoding per UNIT.  Each 256-KiB unit owns ONE bit:
	//!   * 0: free — unit is unclaimed.
	//!   * 1: claimed (base OR continuation unit of a chunk).
	//! A multi-unit chunk (CHUNK_UNITS = 2 or 4) sets CHUNK_UNITS
	//! adjacent bits in a single atomic CAS at claim time.  Which unit
	//! holds the chunk_header — and whether the chunk is fully built —
	//! is no longer encoded in the bitmap: `s_back_offset[]` carries the
	//! back-offset, and released/foreign is read from chunk_header.palloc
	//! (the recycle epoch and the WIP seqlock are retired; epoch == 0 was
	//! yet built), subsuming the retired `ready` bit.  Total bits per
	//! region: 128 units × 1 = 128.
#if ATOMIC_LLONG_LOCK_FREE == 2 && !defined(KAME_FORCE_UINT32_BITMAP)
	using BitmapWord = uint64_t;
	static constexpr int BITMAP_WORDS_PER_REGION = 2;
#else
	using BitmapWord = uint32_t;
	static constexpr int BITMAP_WORDS_PER_REGION = 4;
	static_assert(ATOMIC_INT_LOCK_FREE == 2,
		"atomic<uint32_t> must be always-lock-free as the fallback "
		"bitmap word type — targets without 32-bit atomic CAS are "
		"not supported.");
#endif
	static constexpr int BITS_PER_BITMAP_WORD = int(sizeof(BitmapWord) * 8);
	static constexpr int UNITS_PER_BITMAP_WORD =
	    BITS_PER_BITMAP_WORD;         // 1 bit per unit
	static_assert(UNITS_PER_BITMAP_WORD * BITMAP_WORDS_PER_REGION
	                 == NUM_ALLOCATORS_IN_SPACE,
		"bitmap layout (1 bit per unit) must cover all 128 units per region");

	//! (§13.2) Per-region metadata block, embedded at `region_base + 0`
	//! (i.e. inside unit 0 of every mmap region).  Replaces two of the
	//! `ALLOC_MAX_REGIONS`-sized globals — `s_claim_bitmap[]` and
	//! `s_back_offset[]` — with a struct attached to each region.  Self-
	//! contained per-region metadata lets the populated-region count
	//! scale without growing fixed BSS, paving the way to retire
	//! ALLOC_MAX_REGIONS entirely (HPC scaling step 3).
	//!
	//! Layout (272 B of arrays on both 64- and 32-bit):
	//!   claim_bitmap[BITMAP_WORDS_PER_REGION]  // 16 B
	//!   back_offset [NUM_ALLOCATORS_IN_SPACE]  // 128 B
	//!   unit_bucket [NUM_ALLOCATORS_IN_SPACE]  // 128 B
	//!
	//! Lives in the first page of unit 0 of the region (256 KiB virtual).
	//! The rest of unit 0 is touched only by the §page-bucket table at
	//! +4 KiB (8 KiB; just the pages under full-tier slots) and by chunk
	//! 1's metadata in its last 4 KiB.  Unit 0 is
	//! permanently marked claimed (bit 0 of claim_bitmap set at region
	//! init), so allocate_chunk's bitmap scan naturally skips it.  Cost:
	//! 1/128 = 0.78 % of region VA, ~4 KiB committed RSS per region for
	//! RegionMeta — both negligible vs the BSS savings (3200 × 144 B =
	//! 450 KiB BSS returned to the rodata-free pool).
	//!
	//! Concurrency: claim_bitmap entries use atomic CAS (same as the
	//! retired global s_claim_bitmap).  back_offset bytes are plain
	//! (written by the claim path BEFORE the claim-bit CAS publishes
	//! the chunk; the bit's release semantics carries them).
	//! unit_bucket bytes are plain too, written by the constructing
	//! thread before the chunk is handed out and read only on the owner
	//! free; a group adopted by another thread arrives through the group
	//! chains' release/acquire, which carries them.  At region
	//! init, mmap zero-fills the page, then `init_region_meta` sets bit
	//! 0 of claim_bitmap before publishing the region to other threads
	//! via the s_mmapped_spaces[ccnt] release-CAS — readers' acquire on
	//! that slot synchronizes-with this init.
	struct RegionMeta {
		std::atomic<BitmapWord> claim_bitmap[BITMAP_WORDS_PER_REGION];  // 16 B
		std::uint8_t            back_offset[NUM_ALLOCATORS_IN_SPACE];   // 128 B
		//! The m_base_bucket of the chunk each unit belongs to, written
		//! with it in construct_chunk_at (0 for FS=false chunks; never
		//! written for dedicated ones, whose owner id matches no thread).
		//! The FS=true owner free reads its bucket here, in parallel with
		//! back_offset, rather than from the chunk it finds through
		//! back_offset: the address of the list it pushes onto then waits
		//! for one load instead of two, and the next malloc reads that
		//! list.  On a Broadwell-EP that second load cost the 64 B
		//! malloc/free loop 30 % (bench_loop 218 -> 313 M ops/s).
		std::uint8_t            unit_bucket[NUM_ALLOCATORS_IN_SPACE];   // 128 B
		//! (§13.3) Per-NUMA-node region list — singly-linked, PUSH-ONLY at
		//! head of `s_region_dll_heads[numa_node]`.  Regions are never
		//! unmapped in the current design, so the list needs no removal /
		//! reclamation: walkers never see a freed node, and a lock-free
		//! Treiber push is the only mutation.
		std::atomic<RegionMeta *> dll_next;
		//! (§13.3) "may have a free chunk slot" hint (1 = maybe free).
		//! Set at region init and by `deallocate_chunk`; cleared
		//! (tentatively) by a claim path that finds no slot for ITS
		//! CHUNK_UNITS.  Race-tolerant best-effort hint.
		std::atomic<unsigned char> has_free;
		//! (§14C) NUMA node the region is bound to (== the node of the
		//! thread that mmap'd it).  Used by claim-side walkers to start
		//! with their local node's list before falling back to others, and
		//! by `mbind(MPOL_BIND, {numa_node})` at region create.  0 on
		//! single-node systems / non-Linux (no NUMA info).
		std::uint16_t numa_node;
	};
	// RegionMeta lives in the first page (4 KiB) of unit 0; it only needs
	// to FIT, not hit an exact size.  272 B of arrays + the list/hint
	// fields (288 B on LP64), well under a page — the §page-bucket table
	// starts at +4096 right after it.
	static_assert(sizeof(RegionMeta) <= 4096,
	              "RegionMeta must fit in the first page of region unit 0");

	//! (§19) Large-alloc metadata.  Lives in the first page of a §19
	//! large-alloc's 32-MiB-aligned mmap region; the user pointer is
	//! `base + ALLOC_PAGE_SIZE`.  The radix slot at `base >> 25` carries
	//! KAME_RADIX_LARGE so deallocate / size_of dispatch this struct
	//! instead of RegionMeta.
	//!
	//! On free: clear the radix slot (CAS), then `munmap(base, mmap_size)`.
	//! The radix clear happens BEFORE the munmap so any racing reader on
	//! the old base either sees the live slot (and reads valid meta) or
	//! sees absent (and falls through to libc free) — never a torn read
	//! against an unmapped page.
	struct LargeAllocMeta {
		std::uint64_t magic;       // sentinel; debug-time identity check
		std::size_t   alloc_size;  // user-requested bytes (post-page-rounding still ≥ this)
		std::size_t   mmap_size;   // bytes mmap'd at base (incl. meta page)
		std::uint16_t numa_node;   // bound NUMA node (0 if none/unknown)
	};
	static constexpr std::uint64_t KAME_LARGE_ALLOC_MAGIC =
	    0xCAFEBABEDEADBEEFull;
	static_assert(sizeof(LargeAllocMeta) <= 4096,
	              "LargeAllocMeta must fit in the first page of its mmap");

	//! (§19) Recover the LargeAllocMeta from any pointer inside the
	//! alloc.  The 32-MiB-aligned base IS the meta address (radix
	//! lookup confirms the slot kind is KAME_RADIX_LARGE).  Caller must
	//! have already verified `radix_lookup(p) == KAME_RADIX_LARGE`.
	static inline LargeAllocMeta *large_alloc_meta_of(void *p) noexcept {
		return reinterpret_cast<LargeAllocMeta *>(
		    (uintptr_t)p & ~((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u));
	}

	//! (§19) Whether `p`, in a slot the radix calls KAME_RADIX_LARGE, is that
	//! block's own pointer.  A block shorter than its 32 MiB slot leaves the
	//! rest of the slot unmapped, and another mapping can lie there -- a libc
	//! chunk, when the pool's own 32 MiB-aligned mmap is refused (routine on
	//! ILP32, where an aligned ~37 MiB hole runs out first).  Taken for the
	//! block, its free cleared the slot of a live block and released it, and
	//! that block's own free then went to libc ("free(): invalid pointer").
	//! Every large block hands out base + ALLOC_PAGE_SIZE, so that is the one
	//! pointer that is its; no memory is read to tell.
	static inline bool large_owns(const void *p) noexcept {
		return ((uintptr_t)p & ((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u))
		    == (uintptr_t)ALLOC_PAGE_SIZE;
	}

	//! 32-MiB region header.  The radix kind at `base >> 25` (base = the
	//! 32-MiB-aligned region start = `region_idx << 25`) selects which
	//! metadata lives at offset 0:
	//!
	//!   KAME_RADIX_POOL  — a pool region of 128 × 256 KiB units:
	//!     +0      ┌────────────────────────────────────────────┐
	//!             │ RegionMeta — in the first page of unit 0:   │
	//!             │   unit claim bitmap, back_offset[128],      │
	//!             │   unit_bucket[128], DLL `next`, `has_free`, │
	//!             │   `numa_node`            (288 B on LP64)    │
	//!     +4 KiB  ├────────────────────────────────────────────┤
	//!             │ (§page-bucket) full-tier bucket per 4 KiB   │
	//!             │   page of the region            (8 KiB)     │
	//!    +12 KiB  ├────────────────────────────────────────────┤
	//!             │ unit 0 tail, then units 1..127 carved into  │
	//!             │ chunks (each chunk: see the chunk-layout    │
	//!             │ diagram above; chunk_base = unit_bound −    │
	//!             │ K_MAX, metadata in the previous unit's tail)│
	//!     +32 MiB └────────────────────────────────────────────┘
	//!
	//!   KAME_RADIX_LARGE — a §19 large alloc / §27 huge span:
	//!     +0      ┌────────────────────────────────────────────┐
	//!             │ LargeAllocMeta: magic, alloc_size,          │
	//!             │   mmap_size, numa_node    (first page)      │
	//!     +PAGE   ├────────────────────────────────────────────┤
	//!             │ user pointer = base + ALLOC_PAGE_SIZE       │
	//!             │   ... contiguous user data ...              │
	//!             │ (huge: mmap_size > 32 MiB spans             │
	//!             │  ⌈mmap_size / 32 MiB⌉ regions; ONLY the     │
	//!             │  head slot is radix-registered — tail slots │
	//!             │  stay mapped, never standalone lookups)     │
	//!  +mmap_size └────────────────────────────────────────────┘
	//!
	//! Both are recovered from any interior pointer by masking to the
	//! 32-MiB boundary (`region_meta_of` / `large_alloc_meta_of`); the
	//! radix kind disambiguates which struct to read.

	//! (§19) Allocate from the §19 large-alloc tier — a single
	//! 32-MiB-aligned mmap registered as one radix slot.  Returns the
	//! user pointer (= mmap_base + ALLOC_PAGE_SIZE) or nullptr if the
	//! mmap or radix insert fails.  Caller guarantees
	//! `size <= ALLOC_MIN_MMAP_SIZE - ALLOC_PAGE_SIZE` (one slot fit).
	//! `*zeroed` (if given) is set true when the block is a fresh anonymous
	//! mapping, i.e. already zero — `kame_calloc` then skips its memset.
	static void *allocate_large_va(std::size_t size,
	                               bool *zeroed = nullptr) noexcept;

	//! (§19) Free a §19 large-alloc.  `p` is the user pointer; caller has
	//! already confirmed it's a KAME_RADIX_LARGE allocation via
	//! `radix_lookup`.  Clears the radix slot then munmap's the region.
	static void deallocate_large_va(void *p) noexcept;

	//! (§page-bucket) One byte per 4 KiB page of a pool region: the bucket
	//! of the full-tier slot that starts in that page, written where the
	//! slot is carved (with its m_sizes entry) and read by the full-tier
	//! owner free.  A full-tier slot is at least 6 KiB, so no page holds
	//! two slot starts.  The free used to take the bucket from m_sizes --
	//! back_offset, then the chunk's m_sizes pointer and m_align_shift,
	//! then the entry: three dependent loads before the address of the
	//! thread list it pushes onto, which the next malloc reads.  From
	//! here it is one load, off `p` alone.  8 KiB at region + 4096, in
	//! unit 0 between RegionMeta (first 4 KiB) and the K_MAX tail that
	//! holds chunk 1's metadata; only pages under full-tier slots are
	//! ever touched.  Entries for pages with no live full-tier slot start
	//! are stale or zero and never read.
	static constexpr std::size_t REGION_PAGE_BUCKET_OFFSET = 4096;
	static constexpr std::size_t REGION_PAGE_BUCKET_SHIFT = 12;
	static inline std::uint8_t *region_page_bucket(char *mp) noexcept {
		return reinterpret_cast<std::uint8_t *>(mp + REGION_PAGE_BUCKET_OFFSET);
	}
	//! Recover a region's metadata block from its base pointer.  Region
	//! base is `ALLOC_MIN_MMAP_SIZE`-aligned (= 32 MiB), so the cast is
	//! always valid for a populated region pointer.
	static inline RegionMeta *region_meta(char *mp) noexcept {
		return reinterpret_cast<RegionMeta *>(mp);
	}
	//! Region base from any in-region pointer (regions are 32-MiB-aligned).
	static inline RegionMeta *region_meta_of(void *p) noexcept {
		return reinterpret_cast<RegionMeta *>(
		    (uintptr_t)p & ~((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u));
	}

	//! (§13.3) Head of the push-only region list, and the populated
	//! region count (for the runtime cap + O(1) `populated_region_count`).
	//! (§14C) Compile-time cap on the number of NUMA nodes the allocator
	//! tracks separately.  Most multi-socket HPC nodes have 1-8 NUMA
	//! nodes; 16 covers larger Intel/AMD/Fujitsu systems with room to
	//! spare.  The runtime detected count `s_num_numa_nodes` is clamped
	//! to this; nodes beyond fold into node `KAME_MAX_NUMA_NODES - 1`.
	//! Cost: `KAME_MAX_NUMA_NODES × 8 B` = 128 B of BSS for the per-node
	//! list-head array (one cache line on a 128 B-line target).
	static constexpr int KAME_MAX_NUMA_NODES = 16;

	//! (§14C) Per-NUMA-node region list head + populated-region counter.
	//! On non-Linux / single-node Linux, only index 0 is used (matches
	//! the single-list §13.3 behavior).  On multi-node systems, each
	//! region is bound to its creator thread's local node via mbind and
	//! pushed onto that node's list, so chunk-claim Pass 1 finds the
	//! freshest LOCAL region first (locality preserved) without touching
	//! foreign-NUMA cache lines.
	static std::atomic<RegionMeta *>
	    s_region_dll_heads[KAME_MAX_NUMA_NODES];
	static std::atomic<int>          s_region_count;

	//! Number of NUMA nodes the allocator tracks (1..KAME_MAX_NUMA_NODES).
	//! Detected at first call via `/sys/devices/system/node/` on Linux;
	//! 1 elsewhere.  Lazily initialised by `numa_node_for_this_thread`.
	static std::atomic<int> s_num_numa_nodes;

	//! Current thread's preferred NUMA node (lazy-initialised on first
	//! call from `sched_getcpu()` + the kernel's CPU→node mapping).  Used
	//! by `mmap_new_region` (which mbind's the region to this node) and
	//! by claim-path Pass 1 (which walks this node's list first).
	//! A thread that later migrates to a different node keeps the
	//! original assignment — slight locality drift, no correctness issue.
	static int numa_node_for_this_thread() noexcept;

	//! mmap a fresh 32-MiB-aligned region, init its RegionMeta (reserve
	//! unit 0, has_free=1), register it in the radix tree, and push it on
	//! the region list.  Returns the new region's metadata (== its base
	//! pointer) or nullptr on cap-exceeded / mmap failure.  `prefault` touches
	//! its slot pages before that.  Shared by both
	//! chunk-claim Pass-2 sites (`allocate_chunk<ALLOC>` and `claim_chunk`).
	static RegionMeta *mmap_new_region(bool prefault = false) noexcept;

private:
	//! (§13.3) `s_mmapped_spaces[]` retired — region bases are derived
	//! directly from any in-region pointer (`p & ~(ALLOC_MIN_MMAP_SIZE-1)`,
	//! regions are 32-MiB-aligned) and enumerated via the push-only region
	//! list (`s_region_dll_head`).  This removes the last cap-sized global
	//! and with it ALLOC_MAX_REGIONS — the region count is now bounded
	//! only by VA (the radix covers 48-bit = 256 TiB) and the optional
	//! runtime cap `s_max_regions_cap`.

	//! 2-level radix tree top level (§13).  L1 indexed by upper
	//! RADIX_L1_BITS of a pointer's region index; entries point at a
	//! lazily-mmap'd RadixL2Node (or null).  The full layout doc is on
	//! `RadixL2Node` above.  Used by `radix_lookup(p)` to test in O(1)
	//! whether `p` falls in a populated region (slot value: 0 = absent,
	//! non-zero = present) — replacing the former O(populated-N) linear
	//! walk over `s_mmapped_spaces[]`.  Since §13.3 the slot is a pure
	//! presence token (region base is derived from `p`, not from a ccnt
	//! index), so no per-region id is stored.
	static std::atomic<RadixL2Node *> s_radix_l1[RADIX_L1_SIZE];

	//! Allocate a zero-init L2 node directly via mmap.  CANNOT use libc
	//! malloc here: kamepoolalloc interposes `malloc` / `free`, and a
	//! libc-malloc call from inside the region-claim path would
	//! recurse back into `kame_malloc` → `allocate_chunk` →
	//! `radix_insert` → libc malloc → ... .  Returns nullptr on OOM
	//! (extremely unlikely; one 8-KiB mmap per ~16 GiB of populated
	//! pool).
	static RadixL2Node *radix_alloc_l2() noexcept;

	//! Mark region base `mp` present in the radix with the given kind
	//! (KAME_RADIX_POOL for normal pool regions from `mmap_new_region`,
	//! KAME_RADIX_LARGE for §19 large-alloc registrations).
	//! Concurrent-safe: L1-leaf install via CAS (loser munmap's its
	//! leaf); the per-region presence slot is set atomically.
	static void radix_insert(char *mp, uint32_t kind) noexcept;

	//! (§19) Clear the radix slot for base `mp` (CAS-back-to-zero).
	//! Caller must ensure no concurrent reader can be DEREF'ing the meta
	//! by the time this returns — for §19 large allocs, the slot is
	//! cleared BEFORE the backing mmap is unmapped, so a racing reader
	//! either sees the live slot+meta or sees absent and falls through
	//! to libc free.
	static void radix_clear(char *mp) noexcept;

	//! Out-of-line full radix walk.  Called only on cache miss.  Returns
	//! the slot's kind (KAME_RADIX_POOL / KAME_RADIX_LARGE) if present,
	//! or KAME_RADIX_ABSENT (0) if absent.  Updates `s_last_region_base`
	//! ONLY for pool regions so a large-alloc lookup never poisons the
	//! cache (the large alloc's base disappears on munmap; another
	//! thread's stale cache entry would falsely report present).
	static int radix_lookup_slow(uintptr_t up) noexcept;
	//! Whether `up` lies in a pool region: radix_lookup_slow's pool test
	//! without its call or its cache store.  The lean free (`deallocate`)
	//! inlines it on a region-cache miss and refills the cache itself, so
	//! a pool pointer in another region stays on the lean path instead of
	//! paying `deallocate_cold`'s call, frame and re-derivation.
	static bool radix_pool_region(uintptr_t up) noexcept {
		constexpr unsigned kWordBits = sizeof(uintptr_t) * 8;
		constexpr unsigned kBoundShift = RADIX_REGION_BITS + ALLOC_MIN_MMAP_SHIFT;
		// Vacuous on 32-bit hosts (the radix covers the whole address
		// space); the mask keeps the discarded shift in range there.
		if constexpr (kBoundShift < kWordBits) {
			if((up >> (kBoundShift & (kWordBits - 1u))) != 0u)
				return false;
		}
		unsigned region_idx = (unsigned)(up >> ALLOC_MIN_MMAP_SHIFT);
		RadixL2Node *leaf =
		    s_radix_l1[region_idx >> RADIX_L2_BITS].load(std::memory_order_acquire);
		return leaf
		    && leaf->entries[region_idx & (RADIX_L2_SIZE - 1u)].load(std::memory_order_relaxed)
		           == (uint32_t)KAME_RADIX_POOL;
	}

	//! O(1) lookup: return the radix slot's kind (KAME_RADIX_POOL,
	//! KAME_RADIX_LARGE) if `p` falls in a populated region, else
	//! KAME_RADIX_ABSENT (= 0).
	//! Inlined into deallocate / size_of / lookup_chunk to keep the
	//! dealloc fast path tight.
	//!
	//! Fast path = 1-entry per-thread "last region" cache
	//! (`s_last_region_base`, IE TLS).  Cache holds only pool regions
	//! (§19), so a cache hit guarantees KAME_RADIX_POOL.  A
	//! dealloc usually touches the same region as the previous one
	//! (most workloads: alloc/dealloc bursts hit one chunk's worth of
	//! VA; HPC: ditto, plus loop-carried locality).  Hit cost: two IE
	//! TLS loads + bitmask + compare = ~3 cycles.  Compare against the
	//! full radix walk (~10 cycles, two chained dependent loads).
	//!
	//! Cache miss: full walk via `radix_lookup_slow` (out-of-line so the
	//! inlined version stays icache-cheap).  Misses also update the
	//! cache (for pool regions only).
	// Inline body provided AFTER KameTlsPage is fully defined (below the
	// AllocSlot / ALLOC_NUM_BUCKETS declarations).  Declared here so
	// callers inside PoolAllocatorBase::deallocate can see it.
	static inline int radix_lookup(void *p) noexcept;

	//! Per-thread 1-entry region-lookup cache (last PRESENT region base
	//! confirmed by `radix_lookup_slow`).  Lives inside `KameTlsPage`
	//! together with `owner_id` and `slots[]`, so a single `kame_page()`
	//! call (one fast-TSD read on macOS, one IE-TLS access on Linux)
	//! covers every hot field.
	//! Updated by `radix_lookup_slow` (insert) / `radix_remove` (clear).

public:
	//! (§13.2) The former global `s_claim_bitmap[]` and `s_back_offset[]`
	//! are gone — both moved into per-region `RegionMeta` at
	//! `region_base + 0` (= unit 0 of every region; bit 0 of the
	//! bitmap permanently set to keep allocate_chunk away).  Callers
	//! reach them via `region_meta(mp)->claim_bitmap[word]` and
	//! `region_meta(mp)->back_offset[unit_idx]`.  BSS savings: ~450 KiB
	//! on 64-bit (3200 × (16+128)).  Per-region commit: 1 page = 4 KiB.

	//! (§13.3) The former global `s_region_has_free[]` skip-bitmap is
	//! retired — the per-region "has free chunk space" hint now lives in
	//! `RegionMeta::has_free`, and the chunk-claim Pass-1 walks the
	//! push-only region list (`s_region_dll_head`) checking each region's
	//! hint.  New regions are pushed at the list head, so the freshest
	//! (most likely to have free space) are visited first and the walk
	//! usually returns within a few nodes.  Same lazy best-effort
	//! semantics as the old bitmap bit (set on fresh-region init + on
	//! chunk free; tentatively cleared when a claim finds no slot for its
	//! CHUNK_UNITS).
};

//! `m_owner_id` is the hot block's first word, 64 past the embedded object's
//! vptr, on the Itanium-ABI compilers.  Documentation, not a requirement:
//! `chunk_owner_id()` goes by `owner_id_offset()`, so a compiler that lays
//! the class out differently -- MSVC puts the first data member at the
//! class alignment, 64, and so `m_owner_id` at 128 -- is correct too, just
//! not checked against the number here.
#if !defined(_MSC_VER)
static_assert(PoolAllocatorBase::owner_id_offset() == ALLOC_CHUNK_HEADER + 64,
              "m_owner_id is expected 64 bytes into the embedded object on "
              "GCC and Clang; if the layout moved on purpose, update the "
              "comment at owner_id_offset() and this check");
#endif
static_assert(std::is_same<decltype(PoolAllocatorBase::m_owner_id),
                           uint32_t>::value,
              "chunk_owner_id() reads m_owner_id as a uint32_t");

//! Per-thread flag — true once `AllocThreadExitCleanup::~dtor` has fired.
//! Read by `new_redirected()` (and other allocator-TLS-aware code via
//! `is_allocator_thread_active()`) to fall back to malloc once the
//! pool-allocator TLS state is dead.  Defined in allocator.cpp.
extern ALLOC_TLS bool s_alloc_tls_off;

template <unsigned int ALIGN, bool FS, bool DUMMY> class PoolAllocator;
//! The group chains (atomic_shared_ptr<PoolAllocator<ALIGN, true, DUMMY>>) carry
//! a serial in their words: a group is pushed again after it was popped,
//! processed and placed, which makes a pointer-only CAS on ROOM ABA-prone (see
//! room_pop).  Every node -- the PoolAllocator object of a regular chunk --
//! sits at chunk_base + ALLOC_CHUNK_HEADER, and chunk_base sits
//! ALLOC_CHUNK_K_MAX below a 256 KiB unit boundary (the forward-shift
//! reservation), so the low 18 bits of every node address are this constant.
//! Dedicated chunks are never chunks of a group.
template <unsigned int ALIGN, bool DUMMY>
struct atomic_serial_traits<PoolAllocator<ALIGN, true, DUMMY> > {
	static constexpr unsigned LOW_BITS = ALLOC_MIN_CHUNK_SHIFT;
	static constexpr uintptr_t LOW_VALUE =
	    ALLOC_MIN_CHUNK_SIZE - ALLOC_CHUNK_K_MAX + ALLOC_CHUNK_HEADER;
};

//! \brief Memory blocks in a unit of double-quad word
//! can be allocated from fixed-size or variable-size memory pools.
//! \tparam FS determines fixed-size or variable-size.
//! \sa allocator_test.cpp.
template <unsigned int ALIGN, bool FS = false, bool DUMMY = true>
class PoolAllocator : public PoolAllocatorBase {
public:
	//! an earlier change buddy tiers.  Larger ALIGN gets larger chunks so the
	//! per-chunk slot count stays in a healthy range (>= 32 slots per
	//! chunk for the largest ALIGN3 bucket).  Multi-unit chunks are
	//! laid out in `s_mmapped_spaces` at unit-aligned positions; the
	//! chunk-claim CAS sets CHUNK_UNITS contiguous claim bits in one
	//! atomic op, and `s_back_offset[]` records the back-offset of each
	//! continuation unit so any slot pointer resolves to its chunk base
	//! in O(1) regardless of which unit it falls in.
	static constexpr unsigned int CHUNK_UNITS =
	    (ALIGN < 256u) ? 1u :
	    (ALIGN < 1024u) ? 2u :
	                      4u;
	static constexpr size_t CHUNK_SIZE = (size_t)CHUNK_UNITS * (size_t)ALLOC_MIN_CHUNK_SIZE;
	static_assert(CHUNK_UNITS <= ALLOC_MAX_CHUNK_UNITS,
	    "CHUNK_UNITS must fit within ALLOC_MAX_CHUNK_UNITS");

	//! Cold path: first-access chunk-claim + bitmap-CAS slow allocate.
	//! `[[gnu::always_inline]]` is retained so `bucket_first_access<B>`
	//! folds into a direct call to `allocate_chunk_path(SIZE)` per
	//! template instantiation, keeping SIZE compile-time inside the
	//! bitmap accounting in `allocate_pooled`.  The real hot path
	//! (owner-thread freelist pop) lives in `new_redirected` on the
	//! per-thread `AllocSlot`, not here.
	template <unsigned int SIZE>
	[[gnu::always_inline]] static void *allocate() noexcept {
		// `bucket_first_access<B>`'s hot path entry — only reached on
		// the very first allocation of (this thread, this bucket).  The
		// real hot path is `new_redirected` → AllocSlot freelist pop in
		// the header; this function just kicks the chunk-claim and the
		// bitmap CAS path.  Stays in allocator.cpp as a non-template
		// function (SIZE passed at runtime — only used inside
		// allocate_pooled's bitmap accounting; ALIGN/FS/DUMMY-specific
		// via the class).
		return allocate_chunk_path(SIZE);
	}
	//! Public accessor for the per-thread functor-table dispatcher
	//! (anon-namespace helpers in allocator.cpp).  Returns the
	//! currently-pinned chunk for this thread as a `PoolAllocatorBase*`
	//! so the dispatcher can refresh `m_slots[bucket].freelist_head` to the
	//! new chunk's freelist cell after `allocate_chunk_path` claimed one.
	static PoolAllocatorBase *get_pinned_chunk_base() noexcept {
		return static_cast<PoolAllocatorBase *>(s_tls.my_chunk);
	}
	//! (§24) No other chunk's freelist to reach on a miss: owner frees go onto
	//! the thread's own lists (§thread-list, allocator.cpp).

	//! Public (was protected) so the per-thread functor-table dispatcher
	//! in allocator.cpp can call it on freelist miss without needing a
	//! friend declaration.  Tries `allocate_pooled` on the pinned chunk
	//! first, then the chunk-claim CAS loop, then `create_allocator` to
	//! mmap a new chunk.  Single function per (ALIGN, FS, DUMMY)
	//! instantiation — runtime SIZE arg, no per-SIZE explosion.
	static void *allocate_chunk_path(unsigned int SIZE);
	//! (§thread-list) A miss of `bucket` -- the thread's list for it is
	//! empty: allocate_chunk_path(SIZE), and an FS=true pin's pre-filled
	//! chain onto the (empty) list in one store.  allocator.cpp.
	static void *tc_miss(unsigned bucket, unsigned int SIZE) noexcept;
	//! (§fit / §tl-cap) The owner's chunk bookkeeping allocate_chunk_path and
	//! owner_return share, on the tier's manager (PoolAllocator<ALIGN, true,
	//! DUMMY>), whose s_tls holds the chunks.  allocator.cpp.
	static void fit_unlink(PoolAllocator<ALIGN, DUMMY, DUMMY> *c) noexcept;
	static void fit_reclass(PoolAllocator<ALIGN, DUMMY, DUMMY> *c) noexcept;
	static void fit_file(PoolAllocator<ALIGN, DUMMY, DUMMY> *c) noexcept;
	//! Unlink and release `c`, whose owner_release just succeeded.
	static void release_own(PoolAllocator<ALIGN, DUMMY, DUMMY> *c) noexcept;
	//! After owner_return cleared a slot of `c`: release `c` if it is empty
	//! (not the pin, the floor and owner_release permitting), else file it.
	static void own_after_return(PoolAllocator<ALIGN, DUMMY, DUMMY> *c) noexcept;

	//! Non-virtual static trampoline for the chunk-header fn pointer.
	//! `allocate_chunk` stamps the chunk header (offset
	//! `ALLOC_CHUNK_HEADER_FN_OFFSET`) with `&deallocate_pooled_static`;
	//! `deallocate_<>` reads that pointer and dispatches directly via
	//! `fn(palloc, p)` — bypassing the vtable lookup that the virtual
	//! `deallocate_pooled` override would require.  The body just
	//! down-casts `base` to this template instantiation and invokes
	//! the non-virtual qualified-name call
	//! `self->PoolAllocator::deallocate_pooled(p)`, which compiles to
	//! a direct branch.
	static bool deallocate_pooled_static(PoolAllocatorBase *base, char *p);

	//! Non-virtual static trampoline for the chunk-header `SizeOfFn`
	//! pointer.  FS=true returns the constant ALIGN — every slot in a
	//! fixed-size chunk has the same length.  The FS=false partial
	//! specialisation overrides this to read SIZE from the per-slot
	//! prefix at `p - ALIGN`.
	static std::size_t size_of_static(PoolAllocatorBase * /*base*/,
	                                  char * /*p*/) noexcept {
	    return ALIGN;
	}

	//! Value written to chunk_base + ALLOC_CHUNK_HEADER_SIZE_INFO_OFFSET
	//! by `allocate_chunk()`.  Layout:
	//!   * Low 32 bits = FS-distinguishing "slot SIZE":
	//!       FS=true  : ALIGN (slot size; non-zero ⇒ fixed-size chunk,
	//!                  dispatcher can derive the bucket directly).
	//!       FS=false : 0     (signal: read SIZE from per-slot prefix
	//!                  at `p - ALIGN`).
	//!   * High 32 bits = ALIGN (always — for FS=false dispatchers
	//!       that need to convert user pointer → slot_start = p - ALIGN
	//!       without dispatching through a per-template hook, e.g.
	//!       `drain_thread_slot_freelists`).
	//! Picked per-template so the chunk header carries the right
	//! discriminator + the ALIGN needed for prefix-based dispatch.
	static constexpr std::uint64_t chunk_header_size_info() noexcept {
	    return static_cast<std::uint64_t>(ALIGN)
	         | (static_cast<std::uint64_t>(ALIGN) << 32);
	}

	typedef uintptr_t FUINT;
protected:
	PoolAllocator(int count, char *addr);
	inline void *allocate_pooled(unsigned int SIZE);
	void *expand_prefill_watermark() noexcept;
	bool deallocate_pooled(char *p) override;
	int batch_return_to_bitmap(const CrossDeallocEntry *entries) noexcept override;
	//! (§revive) The body: `revive` = take BIT_Q before clearing and push the
	//! chunk onto its owner's anchor after -- false only for the owner's own
	//! exit drain.
	int return_slots(const CrossDeallocEntry *entries, bool revive) noexcept;
	void *slow_allocate(unsigned bucket, std::size_t size) noexcept override;
	void owner_return(const CrossDeallocEntry *entries) noexcept override;
public:
	//! (§fit) FS=true: one size, so class 0 while allocate_pooled can still
	//! claim a word below §94pct-gate, else 0xFF.
	unsigned fit_class() noexcept;
	static unsigned fit_class_of(unsigned int) noexcept { return 0; }
protected:
	//! Mmap a fresh chunk for the current thread.  no global
	//! registry — the per-thread DLL is the sole source of truth for
	//! "chunks this thread can allocate from".  Called from
	//! `allocate_chunk_path`'s slow path when the DLL scan finds no
	//! reusable chunk.  Returns a fresh chunk pointer (not in any
	//! thread's DLL yet — caller is responsible for appending) or
	//! throws `std::bad_alloc` on mmap failure.
	static PoolAllocator<ALIGN, DUMMY, DUMMY> *create_allocator();
	//! Owner-driven release of a chunk this thread owns (DLL member): CASes
	//! `m_flags_packed` from exactly BIT_OWNED to 0 -- an empty, unlisted
	//! member, not the anchor.  Returns true ⇒ caller must unlink it from
	//! the DLL, destruct it and release its region units.  Returns false if
	//! it is not empty, is listed (BIT_Q), is the anchor (BIT_A), or this
	//! thread's DLL has no more than `LEAVE_VACANT_CHUNKS_PER_THREAD` chunks
	//! (floor — avoid thrashing on bursty workloads).  A failed CAS changes
	//! nothing.  See the release patterns at BIT_A / BIT_Q below.
	//!
	//! `cross_release` is a stub: a cross-thread free never releases.
	static bool owner_release(PoolAllocator *palloc);
	static bool cross_release(PoolAllocator *palloc);
	//! Per-thread teardown for thread-exit cleanup (§group).  Called from
	//! `AllocThreadExitCleanup::~dtor` once per (ALIGN, FS) template the
	//! thread has touched.  Walks the DLL with cached-next, draining each
	//! chunk's freelists, releasing the empty unlisted members and listing
	//! those with room; then settles the rest of its last take and its head
	//! (anchor unlisted, empty chunks released, the others listed again) and
	//! places or dissolves the group.  Clears the per-thread `s_tls` slots
	//! before the walk so a stale read by a TLS dtor running afterwards
	//! cannot route into a released chunk.
	static void release_dll_chunks_for_thread() noexcept;

	// === Cache line 0: owner-side hot reads & const fields.
	//! Every bit indicates occupancy in m_mempool.
	FUINT * const m_flags;
	//! A hint for searching in a chunk.
	int m_idx;
	const int m_count;
	//! (§29 watermark) First un-prefilled bitmap word in `[0, m_count]`.
	//! Owner-only: words `[0, m_prefill_word)` have been pre-filled or
	//! watermark-expanded; words `[m_prefill_word, m_count)` remain virgin
	//! (`m_flags == 0`, slot pages unfaulted).  Equals `m_count` once fully
	//! expanded or when §29 pre-fill is inactive (`FS=false`, `GUARDIAN`, or
	//! `KAME_POOL_DISABLE_PREFILL=1`).  Fits inside the 16-byte alignment pad
	//! before `alignas(64) m_flags_packed` (`sizeof(PoolAllocator) == 320` LP64).
	int m_prefill_word;

	// === Cache line 1+: cross-thread-written atomic counters.
	// `alignas(64)` on the first counter forces them onto a separate
	// cache line from the freelist + read-only members above, so an
	// `atomicInc/Dec` on `m_flags_packed` by another thread does not
	// invalidate the owner's freelist load/store cache line.
	//
	// Packed counter + state bits:
	//   * Bits  0..28 — MASK_CNT, the nonzero-flag-word count.  Max value =
	//     `m_count` ≤ ALLOC_CHUNK_SIZE / ALIGN / 64 ≈ 16 K even at
	//     ALIGN=16 / chunk-size=1 MiB.
	//   * Bit  29     — `BIT_A` (§group): the chunk is its group's ANCHOR.
	//     Set before the chunk is published and never cleared while it
	//     lives.  An anchor is never moved out of its group nor released by
	//     owner_release (the word never equals BIT_OWNED alone); it goes when
	//     its group dissolves.
	//   * Bit  30     — `BIT_Q` (§revive): set while the chunk is listed for
	//     revival -- on its group's head, or on its owner's taken rest of one
	//     (s_tls.rv_list) -- or held by the one thread about to push it there.
	//     Taken by a freer BEFORE it clears its bits (its own slot keeps the
	//     chunk alive until then).  It keeps the word off every release
	//     pattern below, so the freer holding it may keep touching the
	//     chunk.  A freer that does not hold Q touches the chunk last with
	//     the MASK_CNT decrement of its last word (batch_clear_impl and the
	//     OnClearFns order their writes so), since the Q holder may release
	//     the chunk as soon as MASK_CNT is 0.  An anchor is listed on its own
	//     group's head like any member; a holder of an orphaned group just
	//     drops its Q there.  A freer that found Q set does not try for Q
	//     again after its clears, although the owner may have dropped Q and
	//     missed its room meanwhile (the one-bit protocol's accepted lost
	//     room): by then no slot of its own keeps the chunk alive, and a CAS
	//     on a chunk released and reused is a write into someone else's
	//     memory -- RevivalStack.tla, NoPin, violates Inv_NoUseAfterRelease.
	//   * Bit  31     — `BIT_OWNED` (§group): the chunk is in a group.  Every
	//     live chunk is -- owned or orphaned -- so a cross-thread free only
	//     decrements MASK_CNT and never releases anything.
	//
	// Release is a CAS of the whole word to 0 from exactly one pattern, so
	// the releaser is unique and nothing else is in flight:
	//   - BIT_OWNED: the owner, for an empty member (owner_release, exit);
	//   - BIT_OWNED|BIT_Q: a holder of an orphaned group, for an empty member
	//     it took off the group's head (Q is its own);
	//   - BIT_OWNED|BIT_A: whoever dissolves the group, for its empty,
	//     unlisted anchor.
	// tests/tlaplus/RevivalGroup.tla.
	static constexpr uint32_t MASK_CNT  = 0x1FFFFFFFu; // bits 0..28
	static constexpr uint32_t BIT_A     = 0x20000000u; // bit 29
	static constexpr uint32_t BIT_Q     = 0x40000000u; // bit 30
	static constexpr uint32_t BIT_OWNED = 0x80000000u; // bit 31
	alignas(64) uint32_t m_flags_packed;
	//! # of flags that having fully filled values.
	int m_flags_filled_cnt;

	//! per-template per-thread state, consolidated into one
	//! TLS struct.  Single TLS load delivers the struct base, then
	//! all per-thread fields are at compile-time offsets — cache-line
	//! adjacent and one indirection cheaper than the previous six
	//! separate `ALLOC_TLS` statics.
	//!
	//! Each PoolAllocator<ALIGN, FS, DUMMY> instantiation gets its own
	//! `ThreadLocalState` (per-template TLS); the previous "shared TLS
	//! slot via `<ALIGN, DUMMY, DUMMY>` type trick" is preserved by
	//! using `PoolAllocator<ALIGN, DUMMY, DUMMY> *` for the chunk
	//! pointers — FS=true and FS=false partial specialisations whose
	//! DUMMY axis collapses to the same type can interoperate at the
	//! pointer level.
	//!
	//! Members:
	//!   * `my_chunk`: currently pinned chunk for the fast allocate
	//!     path.  Non-null after chunk-claim success; cleared at
	//!     thread exit.
	//!   * `dll_head` / `dll_tail`: head/tail of this thread's DLL of
	//!     chunks owned by this template.  Sole source of truth for
	//!     "chunks this thread can allocate from" since an earlier change.
	//!     Single-writer (this thread); no atomic ordering needed.
	//!   * `anchor` (§group): the anchor of the group this thread owns --
	//!     its first fresh chunk of the template, or the anchor of an
	//!     orphaned group it took over.  Its `m_rv_head` collects the
	//!     group's chunks that cross-thread frees gave bitmap room.  Every
	//!     chunk in the DLL is in this group.  A chunk is in this thread's
	//!     DLL iff its m_owner_id is this thread's (a taken-over group's
	//!     members join it when first pinned).
	//!   * `rv_list` (§revive): the revival stack the owner last took off
	//!     its anchor, popped one chunk per try.  Its chunks keep BIT_Q
	//!     (still "listed"), linked through m_rv_next; allocate_chunk_path
	//!     drops Q as it pops one and tries it, before orphans and mmap.
	//!     (Replaces the cursor walk of the whole DLL, which the force-walk
	//!     hint restarted and which had no realtime bound.)
	struct ThreadLocalState {
		PoolAllocator<ALIGN, DUMMY, DUMMY> *my_chunk;
#if KAME_POOL_ONEBACK_SKIP
		//! (§33) The chunk pinned immediately before `my_chunk` —
		//! "1-back".  Skipped (along with `my_chunk`) in the
		//! `allocate_chunk_path` Phase 2 DLL walk.  See
		//! `KAME_POOL_ONEBACK_SKIP` doc above for the rationale and the
		//! single-socket-vs-NUMA trade-off.  Only present when the
		//! feature is compiled in — zero cost otherwise.
		PoolAllocator<ALIGN, DUMMY, DUMMY> *dll_one_back;
#endif
		PoolAllocator<ALIGN, DUMMY, DUMMY> *dll_head;
		PoolAllocator<ALIGN, DUMMY, DUMMY> *dll_tail;
		unsigned dll_len;                               //!< chunks in the DLL (owner_release floor)
		PoolAllocator<ALIGN, DUMMY, DUMMY> *anchor;     //!< (§revive) see above
		PoolAllocator<ALIGN, DUMMY, DUMMY> *rv_list;    //!< (§revive) taken revival stack
		//! (§fit) Variable-size chunks of ours with bitmap room the pin
		//! could not use, by the largest of the tier's sizes their room still
		//! fits (class 0 = the largest size; see allocate_chunk_path).
		PoolAllocator<ALIGN, DUMMY, DUMMY> *fit_head[KAME_LOCAL_BUCKETS];
	};
	static ALLOC_TLS ThreadLocalState s_tls;

	//! (§group) The two chains of orphaned groups, linked through the
	//! anchors' m_orphan_next; each holds its groups' location references.
	//! ROOM: groups whose head was non-empty when placed -- popped one at a
	//! time by an adopter (moving the chunks on the head into its own group)
	//! or by a thread with no group, which takes the group over.  FULL: groups
	//! whose head was empty -- taken whole by the sweep, which runs only when
	//! ROOM is empty, just before an mmap.  Pops from ROOM race with pushes of
	//! the same group after it was popped, processed and placed again, so the
	//! chain words carry a serial (atomic_serial_traits below).
	//!
	//! NOTE: accessors returning references to NEVER-DESTROYED instances, not
	//! plain `static` members.  A static `atomic_shared_ptr` would run its
	//! destructor at process exit and drop the location reference of the
	//! groups on it; an anchor with live slots would then be destructed, and a
	//! later atexit `free()` of one of those slots would call the now-pure-
	//! virtual `deallocate_pooled` (seen as "pure virtual method called" on
	//! Linux).  The allocator never unmaps regions at teardown anyway.
	static atomic_shared_ptr<PoolAllocator> &s_room_head() noexcept;
	static atomic_shared_ptr<PoolAllocator> &s_full_head() noexcept;
	//! Treiber push of a group (its location reference) onto `head`.
	static void group_push(atomic_shared_ptr<PoolAllocator> &head,
	                       local_shared_ptr<PoolAllocator> g) noexcept;
	//! Treiber pop of one group off ROOM (empty if none).  The caller holds
	//! the returned location reference.
	static local_shared_ptr<PoolAllocator> room_pop() noexcept;
	//! Put a group that is held, or whose owner is exiting, where it belongs:
	//! dissolve it if nothing references its anchor but `g` and its anchor's
	//! own slots are free; else onto ROOM if its head is non-empty, else FULL.
	//! `at_exit` releases a dissolved anchor as thread exit does (§21).  `g`
	//! is taken by value: the caller's reference (an exiting owner's
	//! m_owner_self_ref) must be gone before the group is published.
	static void group_place(local_shared_ptr<PoolAllocator> g, bool at_exit) noexcept;
	//! Holding an orphaned group: take its head, release the empty chunks on
	//! it, and move the others into this thread's group, onto s_tls.rv_list
	//! (still holding Q).  Returns how many it moved.
	static unsigned group_take_head(PoolAllocator *g) noexcept;
	//! A chunk joins this thread's DLL (m_owner_id becomes ours).
	static void dll_join(PoolAllocator<ALIGN, DUMMY, DUMMY> *c) noexcept;

	//! Per-thread DLL pointers.  Single-writer (the owning thread)
	//! and single-reader (same thread).  No atomic ordering needed
	//! for these two fields in steady state.
	//!
	//! Type uses the same `<ALIGN, DUMMY, DUMMY>` erasure trick as
	//! `s_my_chunk` / `s_dll_head` so FS=true and FS=false partial
	//! specialisations all link through identically-typed pointers
	//! — the FS=false partial spec inherits `m_dll_prev/next` from
	//! the `<ALIGN, true, false>` base, whose stored type then
	//! aligns with the per-thread DLL head/tail above.
	PoolAllocator<ALIGN, DUMMY, DUMMY> *m_dll_prev{nullptr};
	PoolAllocator<ALIGN, DUMMY, DUMMY> *m_dll_next{nullptr};

public:   // the intrusive contract must be reachable by atomic_smart_ptr.h
	// Intrusive atomic_shared_ptr contract — the embedded PoolAllocator is its
	// own control block (no separate alloc).  refcnt is a plain
	// `atomic<uintptr_t>` (NOT the `atomic_countable` base, whose ctor=1 / dtor
	// `assert(refcnt==0)` would fire on the raw teardown of chunks that are never
	// refcounted).  (§group) Only anchors are refcounted: 0 until the chunk
	// becomes an anchor, which stores 1 for its location reference (see
	// m_owner_self_ref).
	typedef uintptr_t Refcnt;
	atomic<Refcnt> refcnt{0};
	//! (§group) Forward link of an anchor on ROOM or FULL — DISTINCT from
	//! `m_dll_next` (the per-thread DLL link).
	//!
	//! Typed as the SELF / FS=true-base type (injected-class-name
	//! `PoolAllocator` = `<ALIGN,true,DUMMY>`), NOT the `<ALIGN,DUMMY,DUMMY>`
	//! erasure the raw DLL pointers use: `atomic_shared_ptr<T>` instantiates
	//! the intrusive contract (needs `T::Refcnt`), and the erasure's
	//! `<ALIGN,false,DUMMY>` form would require the FS=false partial spec
	//! complete WHILE its FS=true base is mid-definition → "base class has
	//! incomplete type".  Self-reference is fine (incomplete-but-self, exactly
	//! the PoC's `atomic_shared_ptr<Node> m_next`); an FS=false chunk links
	//! through its FS=true base subobject.
	atomic_shared_ptr<PoolAllocator> m_orphan_next;
	//! (§revive / §group) Cross-thread revival, by groups.  Every live chunk
	//! belongs to a GROUP, named by its ANCHOR (BIT_A): `m_anc` is a counted
	//! reference to it (null on the anchor itself, whose head is its own).  A thread owns at most one
	//! group per template -- its first chunk's, or one it took over -- and at
	//! exit hands the whole group over, onto ROOM or FULL (s_room_head /
	//! s_full_head), or dissolves it.  A cross-thread free that takes BIT_Q on
	//! a chunk pushes it onto its anchor's `m_rv_head` after clearing its
	//! bits, whoever owns the group or none; the head never closes.  The owner
	//! takes its head with one exchange; a holder of an orphaned group (an
	//! adopter, or the sweep before an mmap) takes the group's head, releases
	//! the empty chunks on it and moves the rest into its own group -- all but
	//! the group's own anchor, which only drops its Q there.
	//! tests/tlaplus/RevivalGroup.tla (code cfg), RevivalStack.tla (Q).
	atomic_shared_ptr<PoolAllocator> m_anc;
	std::atomic<uintptr_t> m_rv_head{0};      //!< anchors: the group's head
	//! Link while on a group's head or the owner's taken rest of one
	//! (s_tls.rv_list) -- written only by whoever holds BIT_Q.
	PoolAllocator *m_rv_next = nullptr;
	//! Set on an anchor whose group dissolves at its owner's exit, just
	//! before the last reference is dropped: it is released as thread exit
	//! releases chunks (§21), not parked warm.
	bool m_exit_release = false;
	//! (§fit) Owner-only: this chunk's place on its owner's fit lists
	//! (s_tls.fit_head), m_fit_cls -1 when on none.
	PoolAllocator *m_fit_prev = nullptr;
	PoolAllocator *m_fit_next = nullptr;
	int8_t m_fit_cls = -1;
	//! Take BIT_Q on a chunk in a group that is not listed -- called BEFORE
	//! the freer's bits are cleared.  One test: the word must hold BIT_OWNED
	//! and not BIT_Q.
	bool rv_take_q() noexcept {
		uint32_t of = atomicLoadRelaxed(&this->m_flags_packed);
		for(;;) {
			if((of & (BIT_OWNED | BIT_Q)) != BIT_OWNED) return false;
			if(atomicCompareAndSet(of, of | BIT_Q, &this->m_flags_packed)) return true;
			of = atomicLoadRelaxed(&this->m_flags_packed);
		}
	}
	//! Holding BIT_Q: push onto the group's head.  An anchor's head is its
	//! own (no load; our Q keeps it from dissolving).  A member reaches its
	//! anchor through a counted load, which keeps the anchor alive while we
	//! touch it.  (m_anc is never null on a member; dropping Q is only a
	//! backstop.)
	void rv_push() noexcept {
		if(atomicLoadRelaxed(&this->m_flags_packed) & BIT_A) {
			uintptr_t h = m_rv_head.load(std::memory_order_relaxed);
			do m_rv_next = reinterpret_cast<PoolAllocator *>(h);
			while( !m_rv_head.compare_exchange_weak(h, reinterpret_cast<uintptr_t>(this),
			                                         std::memory_order_release,
			                                         std::memory_order_relaxed));
			return;
		}
		local_shared_ptr<PoolAllocator> a(m_anc);
		if( !a) {
			atomicFetchAnd(&this->m_flags_packed, static_cast<uint32_t>(~BIT_Q));
			return;
		}
		uintptr_t h = a->m_rv_head.load(std::memory_order_relaxed);
		do m_rv_next = reinterpret_cast<PoolAllocator *>(h);
		while( !a->m_rv_head.compare_exchange_weak(h, reinterpret_cast<uintptr_t>(this),
		                                            std::memory_order_release,
		                                            std::memory_order_relaxed));
	}
	//! (§group) On an anchor, the reference that keeps its group where it is
	//! while a thread owns it -- a deliberate self-cycle.  On ROOM or FULL the
	//! chain holds that reference instead (group_place moves it there), and a
	//! thread holding the group holds it in a local_shared_ptr.  So refcnt =
	//! that one location reference + one per member (m_anc) + one per freer
	//! between its counted load of m_anc and its push.  refcnt == 1 with the
	//! anchor's own slots free is exactly "dissolvable": nobody can obtain a
	//! new reference (no member points at it, and only the group's owner or
	//! holder adds members).  Empty on every non-anchor chunk.
	local_shared_ptr<PoolAllocator> m_owner_self_ref;
	//! Custom intrusive disposer, invoked when refcnt -> 0 (the deleter in
	//! atomic_smart_ptr.h routes here via has_intrusive_dispose).  The chunk
	//! object is STILL LIVE on entry (so it can read its own size), then runs
	//! ~PoolAllocator() (which drops `m_orphan_next`, releasing the
	//! successor's structural ref) and routes the region reclaim through
	//! bucket_release_chunk.  NEVER frees the object: it is placement-new'd
	//! in the chunk; the chunk memory is owned by the region claim-bitmap.
	static void atomic_intrusive_dispose(PoolAllocator *p) noexcept {
		// (§group) Only anchors are refcounted, and an anchor's location
		// reference keeps refcnt >= 1 until its group dissolves -- which first
		// CASes the word from BIT_OWNED|BIT_A to 0.  So this is reached with
		// the word zero; the checks only turn a refcount bug into a leak (the
		// region is never unmapped) instead of destructing a chunk that is
		// still in a group, listed, or holds live slots a later free() would
		// resolve (a pure-virtual call on the next free()).
		if(p->m_flags_packed & (BIT_OWNED | BIT_Q | MASK_CNT)) return;
		char *cbase = reinterpret_cast<char *>(p) - ALLOC_CHUNK_HEADER;
		bool exit_release = p->m_exit_release;
		p->~PoolAllocator();
		if(exit_release)
			PoolAllocatorBase::exit_release_chunk(cbase, (std::size_t)CHUNK_SIZE);
		else
			PoolAllocatorBase::bucket_release_chunk(cbase, (std::size_t)CHUNK_SIZE);
	}
protected:   // restore the section access in effect before this block

	// (The former `m_owner_exited` / BIT_OWNER_EXITED state is gone: see the
	// BIT_* doc at `m_flags_packed` above.)

	void clear_owner_tls() noexcept override;


	//! Shared bitmap-clear skeleton (body in allocator.cpp).  Walks
	//! `entries[k]` while `entries[k].chunk == this`, terminating on
	//! the next chunk's group or the trailing `{nullptr, nullptr}`
	//! sentinel.  Returns the number of entries it consumed.
	//! Parameterised on:
	//!   MaskFn(idx,sidx,p)→ `FUINT`   : bit-mask for one slot
	//!                                    (FS=true: 1 bit at sidx;
	//!                                    FS=false: N+1 bits via the
	//!                                    per-slot prefix SIZE — Phase
	//!                                    5c.  `p` is `slot_start` (=
	//!                                    `p_user - ALIGN`), `sidx` is
	//!                                    the prefix bit position.)
	//!   OnClearFn(oldv,newv)→ `void`  : per-word counter update
	//!
	//! Precondition: the chunk run is sorted by ascending slot pointer
	//! address (== m_flags word index order).  `CrossDeallocBatch::
	//! flush` enforces the sort; the post-teardown and drain paths
	//! call with a single-entry run (trivially sorted).
	//!
	//! Used by `batch_return_to_bitmap` (both FS=true and FS=false
	//! overrides).  Sole remaining caller now that the chunk-local
	//! freelist has been folded into AllocSlot.
	template <typename MaskFn, typename OnClearFn>
	int batch_clear_impl(const CrossDeallocEntry *entries,
	                     MaskFn mask_fn, OnClearFn on_clear) noexcept;


protected:

	void operator delete(void *) throw();
private:
	friend class PoolAllocatorBase;

	static PoolAllocator *create(size_t size, char *ppool);
};

//! Partially specialized class for variable-size allocators.
template <unsigned int ALIGN, bool DUMMY>
class PoolAllocator<ALIGN, false, DUMMY> : public PoolAllocator<ALIGN, true, false> {
public:
	//! See `PoolAllocator<ALIGN, FS, DUMMY>::deallocate_pooled_static`.
	//! FS=false partial spec provides its own trampoline that down-
	//! casts to this leaf type and invokes the non-virtual
	//! `PoolAllocator<ALIGN, false, DUMMY>::deallocate_pooled`.
	static bool deallocate_pooled_static(PoolAllocatorBase *base, char *p);
	//! FS=false slot-size lookup.  Reads SIZE from the
	//! per-slot prefix at `p - ALIGN`.  Returns the user-requested
	//! size in bytes.  Stamped into the chunk header at offset
	//! `ALLOC_CHUNK_HEADER_SIZEOF_FN_OFFSET`; overrides the FS=true
	//! constant returned by the base template's `size_of_static`.
	static std::size_t size_of_static(PoolAllocatorBase *base, char *p) noexcept;
	//! FS=false chunk-header SIZE info.  Low 32 bits = 0 so
	//! dispatchers can distinguish FS=false chunks (and read the per-
	//! slot prefix at `p - ALIGN` instead of treating header[0..7] as
	//! the slot size).  High 32 bits = ALIGN so non-templated callers
	//! (e.g. `drain_thread_slot_freelists`) can recover the offset to
	//! convert `p_user → slot_start = p - ALIGN` for FS=false slots.
	static constexpr std::uint64_t chunk_header_size_info() noexcept {
	    return static_cast<std::uint64_t>(ALIGN) << 32;
	}
	//! (§max-n-gate) Largest N (bit-count per slot) any bucket served by
	//! this chunk template requests.  Used to widen `m_flags_filled_cnt`'s
	//! semantics on FS=false: a word counts as "filled" once it can no
	//! longer host a MAX_N-contiguous-zero run, not just when every bit
	//! is set.  Keeps `m_flags_filled_cnt == m_count` as a fast bail
	//! signal for max-N requests even when smaller-N room remains, and
	//! the `walked >= m_count` linear-walk path correspondingly fires less
	//! often.  Values from the FS=false ladder in allocator.cpp's
	//! `KAME_DECL_BUCKET` block (slot/ALIGN at the highest bucket each
	//! ALIGN serves).
	static constexpr unsigned int MAX_N =
	    (ALIGN == 32u)   ? 9u  :  // bucket 16 SIZE=256 → N=ceil((256+8)/32)=9
	    (ALIGN == 64u)   ? 17u :  // bucket 31 SIZE=1080 → N=ceil(1088/64)=17
	    (ALIGN == 256u)  ? 17u :  // bucket 39 SIZE=4344 → N=ceil(4352/256)=17
	    (ALIGN == 1024u) ? 17u :  // bucket 47 SIZE=17408 → N=17 (full-usable)
	    (ALIGN == 4096u) ? 8u  :  // bucket 51 SIZE=32768 → N=8 (full-usable)
	                       1u;
	// Safety: an over-estimate of MAX_N is harmless — the early-exit gate
	// `m_flags_filled_cnt == m_count && N >= MAX_N` then never fires for
	// any real request (N can't reach an inflated MAX_N), so the chunk is
	// always walked.  An under-estimate is also safe: bailing when no word
	// hosts a MAX_N-run correctly implies no larger-N run exists.  Either
	// way there is no wrong-skip and no spurious mmap; only the
	// optimization's reach changes.
	typedef typename PoolAllocator<ALIGN, true, false>::FUINT FUINT;
protected:
	PoolAllocator(int count, char *addr);
	inline void *allocate_pooled(unsigned int SIZE);
	bool deallocate_pooled(char *p) override;
	int batch_return_to_bitmap(const CrossDeallocEntry *entries) noexcept override;
	//! (§revive) The body: `revive` = take BIT_Q before clearing and push the
	//! chunk onto its owner's anchor after -- false only for the owner's own
	//! exit drain.
	int return_slots(const CrossDeallocEntry *entries, bool revive) noexcept;
	void *slow_allocate(unsigned bucket, std::size_t size) noexcept override;
	void owner_return(const CrossDeallocEntry *entries) noexcept override;
public:
	//! (§fit) The class of this chunk's bitmap room: the index (largest
	//! size first) of the largest of the tier's sizes it still fits, or
	//! 0xFF if none.  allocator.cpp.
	unsigned fit_class() noexcept;
	//! (§fit) The class of a request of SIZE (the same index).
	static unsigned fit_class_of(unsigned int SIZE) noexcept;
protected:

	// FS=false's previous per-chunk size-bucketed freelist
	// (m_fs_buckets, m_fs_bucket_count, fs_try_bucket_push,
	// fs_try_bucket_pop, FS_MAX_BUCKETS, FS_BUCKET_CAP, and the
	// flush_owner_freelist override) is removed: dealloc now pushes
	// to the per-thread AllocSlot freelist at
	// `m_slots[bucket_for_size(N * ALIGN)]`, identically to
	// FS=true.  Allocations get a freelist hit via the inline pop in
	// `new_redirected` and never reach `allocate_pooled` on that
	// path.  Drain at thread exit sweeps `m_slots[*]` and
	// routes slots through `tls_cross_dealloc_batch` →
	// `batch_return_to_bitmap`, whose FS=false override decodes N
	// from m_sizes and clears N bits per slot.
	// Saves 8 KiB per FS=false chunk (m_fs_buckets storage).

private:
	friend class PoolAllocatorBase;
	template <unsigned int, bool, bool> friend class PoolAllocator;

	static PoolAllocator *create(size_t size, char *ppool);

	// m_sizes and m_available_bits dropped.  Per-slot SIZE
	// metadata now lives in the slot's own first ALIGN bytes (the
	// "+1 prefix" — bitmap claims N+1 bits, slot[0..3] stores SIZE as
	// uint32_t, returned pointer is `slot_start + ALIGN`).
	// an earlier change borrow scheme moved this to p_user - 8.
	//
	// also dropped the an earlier change 80% fragmentation cutoff +
	// the brief an earlier change `m_bits_set` counter.  allocate_pooled
	// now walks at most `m_count` FUINT words per call and bails on
	// full sweep — same worst-case cost as the upfront `count_bits`
	// scan was paying on EVERY call, but only when the walk genuinely
	// fails.  Quick check via `m_flags_filled_cnt` (inherited base)
	// catches the all-words-filled case in O(1).
};

//! The ALIGN of the mixed FS=false buckets 6..16 (96..256 B), on every
//! width.  A width-dependent ALLOC_ALIGN(size) once gave a size that is a
//! multiple of 256 (on ILP32, of 128) an ALIGN of its own: with the 8 B borrow
//! prefix a 256 B request then took two units of 256 -- 512 B; it takes nine
//! units of 32 now, 288 B.
#define ALLOC_ALIGN1 (ALLOC_ALIGNMENT * 2)

#define ALLOC_SIZE1 (ALLOC_ALIGNMENT * 1)
#define ALLOC_SIZE2 (ALLOC_ALIGNMENT * 2)
#define ALLOC_SIZE3 (ALLOC_ALIGNMENT * 3)
#define ALLOC_SIZE4 (ALLOC_ALIGNMENT * 4)
#define ALLOC_SIZE5 (ALLOC_ALIGNMENT * 5)
#define ALLOC_SIZE6 (ALLOC_ALIGNMENT * 6)
#define ALLOC_SIZE7 (ALLOC_ALIGNMENT * 7)
#define ALLOC_SIZE8 (ALLOC_ALIGNMENT * 8)
#define ALLOC_SIZE9 (ALLOC_ALIGNMENT * 9)
#define ALLOC_SIZE10 (ALLOC_ALIGNMENT * 10)
#define ALLOC_SIZE11 (ALLOC_ALIGNMENT * 11)
#define ALLOC_SIZE12 (ALLOC_ALIGNMENT * 12)
#define ALLOC_SIZE13 (ALLOC_ALIGNMENT * 13)
#define ALLOC_SIZE14 (ALLOC_ALIGNMENT * 14)
#define ALLOC_SIZE15 (ALLOC_ALIGNMENT * 15)
#define ALLOC_SIZE16 (ALLOC_ALIGNMENT * 16)
// extend the FS=true 16-step ladder to cover the 257..368
// gap that an earlier change left between bucket 16 (size 256) and FS=false
// bucket 17's max user (376).  Zero-frag for power-of-16 requests
// like 272, 288, 304, 320, 336, 352, 368 at the cost of 7 new
// PoolAllocator<ALIGN=size, true> template instantiations.
#define ALLOC_SIZE17 (ALLOC_ALIGNMENT * 17)  // 272
#define ALLOC_SIZE18 (ALLOC_ALIGNMENT * 18)  // 288
#define ALLOC_SIZE19 (ALLOC_ALIGNMENT * 19)  // 304
#define ALLOC_SIZE20 (ALLOC_ALIGNMENT * 20)  // 320
#define ALLOC_SIZE21 (ALLOC_ALIGNMENT * 21)  // 336
#define ALLOC_SIZE22 (ALLOC_ALIGNMENT * 22)  // 352
#define ALLOC_SIZE23 (ALLOC_ALIGNMENT * 23)  // 368

//! Sole tail of the dispatch chain for sizes > ALLOC_MAX_BUCKETED_SIZE
//! (= 16376 bytes since an earlier change).  an earlier change covers up to 16 KiB
//! minus 8 B in 24 buckets via the 4-way exponential ladder; anything
//! bigger goes straight to libsystem here.  The legacy `ALLOCATE_9_16X`
//! macro and its power-of-2 PoolAllocator template explosions are
//! removed.
void* allocate_large_size_or_malloc(size_t size) throw();

extern bool g_sys_image_loaded;
//! `s_alloc_tls_off` is forward-declared earlier in this file (just above
//! PoolAllocator) so new_redirected can read it.

// `activateAllocator()` is declared by allocator.h — either as `extern`
// (inline-compiled / qmake build) or as an `inline noexcept {}` no-op
// (dylib build, where the dylib's __attribute__((constructor)) handles
// activation).  Don't redeclare here, would shadow the inline form.

// ---------------------------------------------------------------------
// Per-thread allocation functor table (hot-path dispatch).
//
// (§thread-list) Each AllocSlot heads the thread's own list of free slots
// of one size bucket, whichever chunks they lie in: a LIFO list embedded in
// the free slots themselves.  A slot on it holds the next slot in its first
// word and, in its second (§tl-cap), the bytes the thread's frees pushed
// from it down -- every slot is at least 16 B.
//
// Hot path: `new_redirected` inlines the pop directly on the AllocSlot --
// no indirect call and no second TLS read on a hit -- and the owner free
// pushes (tl_push, allocator.cpp), reading the head's second word to
// decide whether the list is full.  A miss goes to the cold path
// (`new_redirected_cold` -> `cold_first_access`, which checks the
// activation and cleanup flags) and on to `tc_miss`, which claims from the
// chunks (allocate_chunk_path).
//
// sizeof(AllocSlot) == one pointer, so `KameTlsPage::m_slots[bucket]` is
// a single shifted-load addressing form, `ldr x, [base, bucket, lsl #3]`,
// and a pop touches the head's line and the slot's own.  The list's count
// lives in the slots rather than beside the head (§tl-cap): a pair store
// of head and count tied every pop to the count's update.
//
// State machine (the per-bucket `m_slots[bucket].freelist_head`):
//   - `nullptr`: pre-activation, the list empty, or post-cleanup.  The
//     cold path checks the activation flag (`g_sys_image_loaded`) and the
//     cleanup flag (`s_alloc_tls_off`) and either returns
//     `std::malloc(size)` or dispatches per bucket to `tc_miss`.
//   - non-null: steady state -- pops; pushes, which return the slot to its
//     chunk instead when the list is full (tl_push).
//   - `AllocThreadExitCleanup::~dtor` on thread exit hands every list
//     back to the slots' chunks and leaves the heads
//     `nullptr`; the cleanup flag `s_alloc_tls_off` is set so later
//     allocations route to `std::malloc`.
// ---------------------------------------------------------------------

struct AllocSlot {
	//! Owner-thread freelist head (LIFO).  Each free slot's first 8
	//! bytes hold the next pointer (and its next 8 the count below,
	//! §tl-cap).  nullptr ⇒ empty: user data never appears on the
	//! freelist link (push always overwrites the slot's first words), so 0
	//! unambiguously means "end of list".  Zero-initialised at static init.
	//! (§tl-cap) A slot on the list holds, in its second word, the bytes the
	//! thread's frees pushed from it down -- the freed memory under it.  A
	//! pop needs nothing: the new head carries its own.  A free reads the
	//! head's, and when its own would take the list past KAME_TL_CAP_BYTES
	//! the slot goes back to its chunk instead (tl_push).  The chains a miss
	//! splices onto the empty list (an FS=true pin's pre-fill or claimed
	//! word) carry 0, so they are not counted.  (A count kept here instead,
	//! beside the head, cost bench_loop 64 B 31 %: the pair store tied every
	//! pop's head to the count's update.)
	char *freelist_head;

	//! Owner-thread freelist push.  Single-writer (TLS pin), no atomics.
	//! Uncounted -- for the counted push see tl_push (allocator.cpp).
	void push(void *p) noexcept {
		*reinterpret_cast<char **>(p) = freelist_head;
		freelist_head = static_cast<char *>(p);
	}
	//! Owner-thread freelist pop.  Returns nullptr on empty;
	//! otherwise removes and returns the head slot.
	void *pop() noexcept {
		char *head = freelist_head;
		if(!head) return nullptr;
		freelist_head = *reinterpret_cast<char **>(head);
		return head;
	}
};
static_assert(sizeof(AllocSlot) == sizeof(char *),
              "AllocSlot must be exactly one pointer wide — "
              "hot-path uses pointer-scaled indexed addressing (lsl #3 on 64-bit, lsl #2 on 32-bit)");

//! Bucket count.
//!   - index 0 (size = 0): reuses bucket 1's 16-B allocator
//!   - 1..23: sizes 16..368 in 16-B increments         (FS=true + FS=false mixed; an earlier change extends 1..16 to 1..23)
//!   - 24..47: 4-way exponential FS=false ladder       (sizes 384..17408 slot; 3 ALIGN stages; an earlier change shifts old 17..40 +7)
//!       24..31: ALIGN= 64, slot = 384, 448, 512, 576, 704, 832, 960, 1088   (N = 6, 7, 8, 9, 11, 13, 15, 17)
//!       32..39: ALIGN=256, slot = 1536, 1792, 2048, 2304, 2816, 3328, 3840, 4352
//!       40..47: ALIGN=1024, slot = 6144, 7168, 8192, 9216, 11264, 13312, 15360, 17408
//!   - 48..51: ALIGN=4096 page-aligned power-of-2 tier  (slot = 4096, 8192, 16384, 32768 — N = 1, 2, 4, 8)
//!             shadows the standard ladder at exact page-multiple sizes
//!             (3841..4096, 7161..8192, 15353..16384) and extends the
//!             pool up to 32760 (was libc malloc beyond 17400).
//!
//! an earlier change — N+1 shift rationale:  in an earlier change (N ∈ {5..16}), a
//! round-number user request like 1024 B routed to bucket 25
//! (slot 1280, internal frag 256 = 25 %) because the natural fit at
//! bucket 24 (slot 1024) had user_cap = 1024-8 = 1016 — one byte too
//! small for the borrow header.  Bumping every bucket's N by 1 makes
//! bucket K's user_cap = (N+1)*ALIGN - 8 = old_slot + ALIGN - 8, so
//! 1024-byte requests now fit in bucket 24 (slot 1088, frag 64 = 6 %).
//!
//! Internal-frag improvement for power-of-2 round-number requests:
//!   user 1024:  25 % → 6 %   (bucket 25 → 24)
//!   user 2048:  25 % → 12 %  (bucket 29 → 28)
//!   user 4096:  25 % →  6 %  (bucket 33 → 32)
//!   user 8192:  25 % → 12 %  (bucket 37 → 36)
//!
//! an earlier change rationale: the earlier change's bucket 17 (slot 384) absorbed user
//! requests 257..376 with up to 32 % internal frag for the smaller end.
//! an earlier change extends the FS=true 16-step ladder seven positions
//! (sizes 272, 288, 304, 320, 336, 352, 368) so each gets a zero-frag
//! template instantiation (PoolAllocator<ALIGN=size, true>).  FS=false
//! ladder shifts +7 (old 17..40 → new 24..47).  ALLOC_NUM_BUCKETS:
//! 41 → 48.
//!
//! an earlier change frag improvements vs //!   user  272:  32 % → 0 %   (bucket 17 slot 272)
//!   user  320:  17 % → 0 %   (bucket 20 slot 320)
//!   user  368:   2 % → 0 %   (bucket 23 slot 368)
//! Buckets 48..51 (ALIGN=4096, FS=false, N=1/2/4/8 → slot 4K/8K/16K/32K)
//! are the page-aligned tier: every slot size is a power of 2 and a
//! multiple of every common page size (4 KiB, 16 KiB, 32 KiB, 64 KiB),
//! so MADV_FREE/DONTNEED, TLB-coverage and THP behaviour stay clean on
//! every supported page-size machine.  See `bucket_for_size` below for
//! the routing rules; the new buckets shadow the existing octave/sub
//! ladder only at the page-aligned sizes (4096, 8192, 16384) and extend
//! the upper end from 17408 to 32768 — sizes 17409..32768 previously
//! fell through to libc malloc and now use bucket 51.
constexpr int ALLOC_NUM_BUCKETS = 52;
// kBucketLocalId[] below is hardcoded to ALLOC_NUM_BUCKETS entries (the
// FS=false prefix's local-id field width also implicitly bounds this).
static_assert(ALLOC_NUM_BUCKETS == 52,
              "kBucketLocalId[52] must match ALLOC_NUM_BUCKETS");

//! Size → bucket-index.  FS=true/mixed range (1..368) uses the 16-byte
//! step formula.  FS=false range
//! (369..17408) uses the N+1-shifted 4-way exponential ladder
//! with bucket indices shifted +7.  (§16) Sizes 17409..32768 route to the
//! ALIGN=4096 N=8 bucket 51 (slot 32768), now FULL-usable so the bucket
//! serves the entire 32768-byte slot (was 32760 under the borrow scheme).
//!
//! Algorithm: compute the borrow-tier bucket, and for the full-usable
//! tier (ALIGN>=1024) recompute with total=size; then page-aligned
//! overrides.  `kBucketNewSlot[]` gives each bucket's slot for the
//! step-down compare.
constexpr std::size_t ALLOC_MAX_BUCKETED_SIZE = 32768u;

//! per-bucket NEW slot size.  Indexed by bucket K.
//!   * Buckets 1..23: 16-step (FS=true + mixed FS=false).  Slot = K*16.
//!   * Buckets 24..47: FS=false N+1-shifted ladder, slot = (N+1)*ALIGN.
//!   * Buckets 48..51: ALIGN=4096 FS=false power-of-2 tier.
//!
//! Used by `bucket_for_size` to test `total <= kBucketNewSlot[K-1]`
//! (= "user fits in the bucket below") on the FS=false range step-down.
inline constexpr uint32_t kBucketNewSlot[52] = {
    // 0..23: 16-step.  Even-K buckets in 6..16 are actually FS=false
    // ALIGN=32 chunks (see KAME_DECL_BUCKET) but slot total = K*16
    // from the dispatch table's view.  Buckets 17..23
    // are FS=true with ALIGN=size, slot = size exactly.
    0, 16, 32, 48, 64, 80, 96, 112, 128,
    144, 160, 176, 192, 208, 224, 240, 256,
    272, 288, 304, 320, 336, 352, 368,
    // 24..31: ALIGN=64, N+1 ∈ {6, 7, 8, 9, 11, 13, 15, 17}.
    384, 448, 512, 576, 704, 832, 960, 1088,
    // 32..39: ALIGN=256.
    1536, 1792, 2048, 2304, 2816, 3328, 3840, 4352,
    // 40..47: ALIGN=1024.
    6144, 7168, 8192, 9216, 11264, 13312, 15360, 17408,
    // 48..51: ALIGN=4096 page-aligned tier, N ∈ {1, 2, 4, 8}.
    4096, 8192, 16384, 32768,
};

//! Global bucket -> COMPACT per-chunk local size id (§12.3).  A chunk ==
//! one `PoolAllocator<ALIGN,FS>` template, and all same-(ALIGN,FS)
//! buckets share its `s_tls.my_chunk`, so one chunk hands out exactly
//! that template's size set.  The local id is a bucket's position WITHIN
//! that set (0-based), used to index the dense
//! `PoolAllocatorBase::m_freelist_head[KAME_LOCAL_BUCKETS]` and stored in
//! the FS=false slot prefix.  A BucketTraits-derived static_assert in
//! allocator.cpp (kTierLocalBucket) verifies at compile time that (a) two
//! sizes in one chunk never share a freelist head and (b) every id
//! < KAME_LOCAL_BUCKETS, grouping the buckets by kBucketAlign below,
//! which a static_assert there ties to each bucket's template.  Tiers:
//!   FS=true (each its own ALIGN=size, one size)        -> id 0
//!   ALIGN=32  FS=false: buckets {6,8,10,12,14,16}      -> 0..5
//!   ALIGN=64  FS=false: buckets {24..31}               -> 0..7
//!   ALIGN=256 FS=false: buckets {32..39}               -> 1..8 (0 unused)
//!   ALIGN=1024 FS=false: buckets {40..47}              -> 0..7
//!   ALIGN=4096 FS=false: buckets {48..51}              -> 0..3
//!
//! Read off the hot paths only: allocate_pooled writes a borrow slot's id
//! into its prefix, and at thread exit tl_return_to_chunk maps a full-tier
//! slot's bucket to the head it goes back to.  (§thread-list) The hot
//! paths go by bucket -- the thread's list `KameTlsPage::m_slots[bucket]`
//! -- and read it from RegionMeta::unit_bucket (FS=true), the slot prefix
//! (borrow) or the §page-bucket table (full-usable).  See §12.3.
inline constexpr uint8_t kBucketLocalId[52] = {
    // 0      (size 0 reuses bucket 1's allocator; never an FS=false slot)
    0,
    // 1..5   FS=true
    0, 0, 0, 0, 0,
    // 6 FS=false ALIGN=32 #0 ; 7 FS=true ; 8 ALIGN=32 #1 ; 9 FS=true ;
    // 10 #2 ; 11 FS=true ; 12 #3 ; 13 FS=true ; 14 #4 ; 15 FS=true ;
    // 16 ALIGN=32 #5
    0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5,
    // 17..23 FS=true
    0, 0, 0, 0, 0, 0, 0,
    // 24..31 FS=false ALIGN=64
    0, 1, 2, 3, 4, 5, 6, 7,
    // 32..39 FS=false ALIGN=256 (#1..8; #0 was bucket 16's)
    1, 2, 3, 4, 5, 6, 7, 8,
    // 40..47 FS=false ALIGN=1024
    0, 1, 2, 3, 4, 5, 6, 7,
    // 48..51 FS=false ALIGN=4096 (N=1,2,4,8 → slot 4K/8K/16K/32K)
    0, 1, 2, 3,
};

//! (§17) Per-bucket pointer-alignment guarantee, in bytes.  Every slot in
//! bucket K is `kBucketAlign[K]`-aligned because the slot region starts at
//! a 256 KiB unit boundary (a multiple of every entry) and slot j sits at
//! `mempool + j*ALIGN`.  Used by `bucket_for_aligned` to route an
//! over-aligned (alignment > ALLOC_ALIGNMENT) request to the smallest
//! bucket whose ALIGN is a multiple of the requested alignment.
//!
//! Power-of-two entries only matter for the aligned path; FS=true buckets
//! with non-power-of-two ALIGN (3, 5, 7, 9, 11, 13, 15, 17..23) are still
//! listed truthfully and are filtered out by the `(al & (A-1)) == 0`
//! divisibility test for the (always power-of-two) caller alignment.
inline constexpr uint16_t kBucketAlign[52] = {
    // 0: size=0 reuses bucket 1 (ALIGN=16)
    16,
    // 1..5 FS=true: ALIGN = SIZE = K*16
    16, 32, 48, 64, 80,
    // 6 FS=false ALIGN=32 ; 7 FS=true ALIGN=112 ; 8 FS=false ALIGN=32 ;
    // 9 FS=true ALIGN=144 ; 10 ALIGN=32 ; 11 ALIGN=176 ; 12 ALIGN=32 ;
    // 13 ALIGN=208 ; 14 ALIGN=32 ; 15 ALIGN=240 ; 16 FS=false ALIGN=32.
    // (A width-dependent entry here once disagreed with the template on
    // ILP32 and sent a 256-aligned request to slots 128 B apart; the
    // static_assert after KAME_DECL_BUCKET ties them now.)
    ALLOC_ALIGN1, 112, ALLOC_ALIGN1, 144, ALLOC_ALIGN1, 176, ALLOC_ALIGN1, 208,
    ALLOC_ALIGN1, 240, ALLOC_ALIGN1,
    // 17..23 FS=true ALIGN=SIZE (272..368)
    272, 288, 304, 320, 336, 352, 368,
    // 24..31 FS=false ALIGN=64
    64, 64, 64, 64, 64, 64, 64, 64,
    // 32..39 FS=false ALIGN=256
    256, 256, 256, 256, 256, 256, 256, 256,
    // 40..47 FS=false ALIGN=1024 (§16 full-usable)
    1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024,
    // 48..51 FS=false ALIGN=4096 (§16 full-usable)
    4096, 4096, 4096, 4096,
};

//! Usable bytes of bucket K — what `malloc_usable_size` returns for a slot
//! handed out by K.  Equals `kBucketNewSlot[K]` for FS=true (ALIGN=slot)
//! and the §16 full-usable tier (ALIGN>=1024); `kBucketNewSlot[K] - 8` for
//! the FS=false borrow tier (ALIGN<1024 with slot>ALIGN, i.e. the per-slot
//! prefix steals 8 B from the slot's tail).
inline constexpr std::size_t kame_bucket_usable(unsigned int b) noexcept {
    std::size_t slot = (b < 52u) ? kBucketNewSlot[b] : 0u;
    if(b == 0u || b >= 52u) return 0u;
    if(kBucketAlign[b] >= 1024u) return slot;          // §16 full-usable
    if((std::size_t)kBucketAlign[b] == slot) return slot;  // FS=true (ALIGN=slot)
    return slot - 8u;                                  // FS=false borrow
}

//! (§16) 4-way exponential octave/sub ladder bucket for a "total" (the
//! slot the request must fit into).  Returns an UN-stepped bucket index
//! in 24..(>47).  Shared by the borrow-tier and full-tier passes of
//! `bucket_for_size`, which differ only in `total` (size+8 vs size) and
//! the step-down / tier handling.
inline constexpr unsigned int kame_ladder_bucket(std::size_t total) noexcept {
	int msb = 63 - __builtin_clzll(static_cast<unsigned long long>(total));
	int sub = static_cast<int>((total >> (msb - 2)) & 0x3u);
	std::size_t mask = (std::size_t(1) << (msb - 2)) - 1u;
	if(total & mask) ++sub;
	return 23u + static_cast<unsigned int>((msb - 8) * 4 + sub);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((cold))
#endif
// KAME_ALWAYS_INLINE (not plain `inline`): GCC emitted this out-of-line at
// -O3 despite the `inline` keyword, so the pre-LUT-extension >2048-byte
// alloc path (FS=false full-usable tier — e.g. 16 KiB) paid a `call
// bucket_for_size_full` + ret on every allocation (perf: ~11 % of the 16 KiB
// alloc samples landed in this symbol).  Since the LUT now covers the whole
// bucketed range (≤ ALLOC_MAX_BUCKETED_SIZE), the only RUNTIME callers left
// are `bucket_for_size`'s >32768 tail (genuinely cold — resolves to the
// "no bucket" routing) and the cold prefix/aligned helpers; the force-inline
// keeps those call-free on GCC, and the `cold` attribute above is accurate
// again for the inlined ladder body.  The COMPILE-TIME callers (the
// kBucketSizeLut builder and the divergence static_asserts) are unaffected —
// always_inline coexists with constexpr (the attribute governs runtime
// emission; constant evaluation ignores it).
KAME_ALWAYS_INLINE constexpr unsigned int bucket_for_size_full(std::size_t size) noexcept {
	// FS=true / mixed range: 1..368, 16-B step.  (size+15)>>4 yields
	// 1..23 for size 1..368, and 0 for size==0 (reuses bucket 0's 16-B
	// allocator).
	if(size <= (std::size_t)ALLOC_SIZE23)
		return static_cast<unsigned int>((size + 15u) >> 4);

	// FS=false range, split into two tiers (§16):
	//   * BORROW tier  (ALIGN 64/256, buckets 24..39): the per-slot
	//     {local_id,SIZE} prefix borrows the slot's last 8 B, so the slot
	//     must hold `size + 8`.
	//   * FULL-USABLE tier (ALIGN 1024/4096, buckets 40..51): metadata
	//     lives in the chunk-header m_sizes[] array, so the slot need only
	//     hold `size`.  Routing with total=size (not size+8) keeps exact
	//     power-of-2 page requests in their own bucket instead of rounding
	//     up to the next size class (the borrow scheme's 50 % waste).
	//
	// Decide the tier from the borrow-pass bucket: <=39 ⇒ borrow,
	// otherwise full.  Only the 40↔39 boundary step-down matters for the
	// split, and it needs kBucketNewSlot[39] (in-range), so the borrow
	// pass never indexes the out-of-order page-tier slots.
	unsigned int Kb = kame_ladder_bucket(size + 8u);
	if(Kb <= 40u) {
		if(Kb > 24u && (size + 8u) <= kBucketNewSlot[Kb - 1u]) --Kb;
		if(Kb <= 39u) {
			// Page bucket 48 (ALIGN=4096 full, usable 4096) beats borrow
			// bucket 39 (slot 4352, usable 4344) for 3833..4096 — exact
			// page fit + 4 KiB alignment.
			if(Kb == 39u && size <= 4096u) return 48u;
			return Kb;
		}
		// Kb == 40 → size in (4344, 6144]; fall through to the full tier.
	}

	// FULL-USABLE tier: recompute with total = size.
	unsigned int Kf = kame_ladder_bucket(size);
	if(Kf > 47u) {
		// Beyond bucket 47 (slot 17408): the page bucket 51 (slot 32768)
		// extends the pool to 32768; larger sizes route to the dedicated
		// chunk / libc path (ALLOC_NUM_BUCKETS = "no bucket").
		return (size <= 32768u) ? 51u : ALLOC_NUM_BUCKETS;
	}
	// Full-tier step-down, bounded to stay within the full tier (Kf-1 >=
	// 40) so it never crosses into the borrow tier (whose usable is slot-8,
	// not slot, making a cross-tier kBucketNewSlot compare unsound).
	if(Kf > 40u && size <= kBucketNewSlot[Kf - 1u]) --Kf;
	// Page bucket 50 (slot 16384) beats full bucket 47 (slot 17408) for
	// 15361..16384.  (Bucket 49 ties full bucket 42 at slot 8192; plain
	// malloc stays on 42 for denser ALIGN=1024 chunks — 49 is reserved for
	// the large-alignment aligned-alloc path.)
	if(Kf == 47u && size <= 16384u) return 50u;
	return Kf;
}

//! (§lut) Compile-time bucket lookup table for the ENTIRE bucketed
//! FS=false range 369..ALLOC_MAX_BUCKETED_SIZE (32768).
//! `bucket_for_size_full`'s >368 path costs a `clzll` + sub-octave ladder
//! arithmetic (~24 instr, ~11 % of total Ir on the variable-churn
//! profile) — and worse, above the LUT's former 2048 ceiling every
//! steady-state medium alloc (e.g. the 16 KiB band) paid an out-of-line
//! `bl bucket_for_size_full` CALL on top of the ladder (~35 instructions
//! total, measured in the dylib disassembly).  glibc's tcache size→bin
//! is a single shift.  This table restores O(1) for the whole bucketed
//! range: every bucket boundary in 369..32768 is at a multiple of 8
//! (borrow tier: slot−8 with slot a multiple of 16; full/page tiers:
//! ladder and page boundaries are multiples of 256), so `(size+7)>>3`
//! (ceil-div-8) maps each bucket to a contiguous, non-overlapping granule
//! range.  v[i] = bucket_for_size_full(8*i), built at compile time from
//! the authoritative routine so the two can never drift.  4 KiB of
//! rodata; the single-size hot loop touches one line of it.  Indices
//! below 47 (sizes ≤368) are unused — the formula path handles that
//! range.
struct BucketSizeLut {
	uint8_t v[(ALLOC_MAX_BUCKETED_SIZE >> 3) + 1u];  // 0..4096 → sizes 0..32768
	constexpr BucketSizeLut() : v{} {
		for(unsigned i = 0; i < (ALLOC_MAX_BUCKETED_SIZE >> 3) + 1u; ++i) {
			std::size_t sz = static_cast<std::size_t>(i) << 3;
			v[i] = static_cast<uint8_t>(
			    bucket_for_size_full(sz == 0 ? 1u : sz));
		}
	}
};
inline constexpr BucketSizeLut kBucketSizeLut{};

// KAME_ALWAYS_INLINE: this is THE size→bucket dispatcher on the alloc hot
// path (new_redirected / new_redirected_large / new_redirected_aligned).
// Inlining bucket_for_size_full into its tail (above) grew this body enough
// that GCC's -O3 inliner started emitting bucket_for_size itself
// out-of-line — re-introducing a `call bucket_for_size` on the very path it
// was meant to clear.  Force it inline so the ≤368 formula and the
// 369..32768 LUT load land directly in the caller (the >32768 ladder tail
// is dead-code-eliminated in callers that pre-gate on
// ALLOC_MAX_BUCKETED_SIZE, e.g. the frameless new_redirected_large).
// Without this, GCC would also break new_redirected_large's frameless
// property by spilling for the call.  Same constexpr-coexistence note as
// bucket_for_size_full.
KAME_ALWAYS_INLINE constexpr unsigned int bucket_for_size(std::size_t size) noexcept {
	// FS=true / mixed range: 1..368, 16-B step — already O(1).
	if(size <= (std::size_t)ALLOC_SIZE23)
		return static_cast<unsigned int>((size + 15u) >> 4);
	// (§lut) Whole bucketed FS=false range: one table load, no
	// clzll/ladder, no out-of-line call.
	if(size <= ALLOC_MAX_BUCKETED_SIZE)
		return kBucketSizeLut.v[(size + 7u) >> 3];
	// > 32768: full ladder's tail returns the page bucket 51 only for
	// <= 32768, so this resolves to ALLOC_NUM_BUCKETS ("no bucket") /
	// the dedicated-chunk / large_va routing.  Rare; keep out of line.
	return bucket_for_size_full(size);
}

//! (§lut) Compile-time proof that the LUT fast path is byte-for-byte
//! identical to `bucket_for_size_full` over the LUT's whole domain
//! (369..32768).  Outside it `bucket_for_size` either returns the
//! `(size+15)>>4` formula (≤368, identical to full's first branch) or
//! tail-calls `bucket_for_size_full` (>32768).  The sweep is EXHAUSTIVE
//! but split into sub-range constexpr evaluations: each static_assert is
//! a separate constant-expression evaluation with its own step budget,
//! so no single evaluation approaches Clang's default 2^20 step limit
//! (the former single-loop full sweep overflowed it on Apple-clang).
//! A silent granule/boundary drift still breaks the build, not a test.
constexpr bool kBucketLutMatchesFull(std::size_t lo, std::size_t hi) {
	for(std::size_t s = lo; s <= hi; ++s)
		if(bucket_for_size(s) != bucket_for_size_full(s))
			return false;
	return true;
}
// NOTE: each static_assert below is its OWN constant-expression evaluation
// with a fresh step budget — do NOT merge them with `&&` (a single chained
// condition shares one budget and re-creates the overflow).
#define KAME_LUT_PROOF(lo, hi) \
	static_assert(kBucketLutMatchesFull((lo), (hi)), \
	    "bucket_for_size LUT diverged from bucket_for_size_full in " \
	    "[" #lo ", " #hi "] — a (size+7)>>3 granule no longer aligns " \
	    "with a bucket boundary.")
KAME_LUT_PROOF((std::size_t)ALLOC_SIZE23 + 1u, 4096u);
KAME_LUT_PROOF( 4097u,  8192u);
KAME_LUT_PROOF( 8193u, 12288u);
KAME_LUT_PROOF(12289u, 16384u);
KAME_LUT_PROOF(16385u, 20480u);
KAME_LUT_PROOF(20481u, 24576u);
KAME_LUT_PROOF(24577u, 28672u);
KAME_LUT_PROOF(28673u, ALLOC_MAX_BUCKETED_SIZE);
#undef KAME_LUT_PROOF

//! (§17) Bucket for an over-aligned request (alignment > ALLOC_ALIGNMENT,
//! always power-of-two by caller contract).  Returns the smallest bucket
//! whose ALIGN is a multiple of `alignment` AND whose usable size covers
//! `size`; or `ALLOC_NUM_BUCKETS` if none qualifies (caller falls back to
//! `posix_memalign` / dedicated chunk).
//!
//! Soundness: every pool slot is `kBucketAlign[b]`-aligned (slot region
//! starts at a 256 KiB unit boundary — a multiple of every kBucketAlign
//! entry — and slot j sits at `mempool + j*ALIGN`).  Over-alignment
//! requests up to 4096 B are served from the existing bucket tiers
//! (ALIGN ∈ {32,64,256,1024,4096}); larger alignment OR larger size go to
//! `allocate_dedicated_chunk` (256 KiB-aligned payload, satisfies any A
//! up to 256 KiB) or libc `posix_memalign`.
//!
//! Cold path — called only from aligned-allocation entry points.  Linear
//! scan over 52 buckets, O(N) but invoked once per allocation; not on the
//! malloc hot path.
inline unsigned int bucket_for_aligned(std::size_t alignment,
                                       std::size_t size) noexcept {
	unsigned int best = (unsigned)ALLOC_NUM_BUCKETS;
	std::size_t best_usable = ~(std::size_t)0;
	std::size_t mask = alignment - 1u;
	for(unsigned int b = 1u; b < (unsigned)ALLOC_NUM_BUCKETS; ++b) {
		std::size_t al = kBucketAlign[b];
		// alignment must divide al (al >= alignment AND al % alignment == 0);
		// alignment is power-of-two so `al & (alignment-1) == 0` is exact.
		if(al < alignment) continue;
		if((al & mask) != 0u) continue;
		std::size_t u = kame_bucket_usable(b);
		if(u < size) continue;
		if(u < best_usable) { best_usable = u; best = b; }
	}
	return best;
}

// ---------------------------------------------------------------------
// (§hot-tls) KameTlsPage — unified per-thread hot TLS page.
//
// All hot alloc/dealloc state in one struct so a single fast-TSD read
// (macOS: mrs TPIDRRO_EL0 + one TSD slot load) or one initial-exec TLS
// reference (Linux: mov %fs:offset — same as today's ALLOC_TLS_IE)
// covers every field.
//
// Layout (packed; the former `_pad` now carries `torn_down`):
//   last_region_base  — radix 1-entry sentinel cache (see RADIX_CACHE_EMPTY)
//   owner_id          — this thread's chunk-owner stamp; 0 = unassigned
//   torn_down         — 1 once this thread has run its allocator cleanup
//   m_slots[]         — (§thread-list) m_slots[b].freelist_head heads the
//                       thread's own list of free slots of bucket b, from
//                       all of its chunks (it was a pointer to one chunk's
//                       freelist cell, the g_thread_freelist_ptr[b]
//                       shortcut).
//
// Size: 16 + ALLOC_NUM_BUCKETS * sizeof(AllocSlot) = 16 + 52*8 = 432 B.
// Fits the Linux IE static-TLS surplus (4 KiB default on glibc); on
// macOS this struct is GD TLS (too large for the IE path) and its
// address is cached in the IE-TLS pointer `tls_page_ie`.
//
// Fast-TSD path (macOS arm64 / x86_64):
//   kame_page() = mrs TPIDRRO_EL0 + load tsd_slot → one pointer chase,
//   zero _tlv_get_addr calls on the hot path.
// Linux:
//   kame_page() = &g_tls_page (inlines to mov %fs:(struct_offset+field_off)
//   — identical to the old ALLOC_TLS_IE per-field accesses).
// ---------------------------------------------------------------------

// macOS only: the TLV thunk (`tlv_get_addr` — `adrp/add/ldr/blr`) is
// what makes per-access `__thread` expensive on Apple platforms; this
// fast path replaces it with `mrs TPIDRRO_EL0` + an indexed load.
// On Linux, glibc lowers `__thread` to `%fs:0 + offset` directly with
// no thunk call (initial-exec model), so there is no thunk to bypass
// and adding the pthread-TSD redirection only buys glibc-layout
// fragility.  Restricted accordingly.
#if defined(__APPLE__) && (defined(__aarch64__) || defined(__x86_64__))
    #define KAME_FAST_TSD 1
#else
    #define KAME_FAST_TSD 0
#endif

//! (§hot-tls) Unified per-thread hot TLS page.  Full definition here,
//! after AllocSlot and ALLOC_NUM_BUCKETS.
struct KameTlsPage {
    uintptr_t  last_region_base;           // radix 1-entry cache; RADIX_CACHE_EMPTY = unmatchable
    uint32_t   owner_id;                   // this thread's chunk-owner stamp; 0 = unassigned
    //! Was `_pad`.  1 once this thread has run its allocator cleanup; read via
    //! `kame_thread_torn_down()`.  Kept here, in the padding, so the predicate is a
    //! field load off the pointer `kame_page()` already yields — no second TLS
    //! access — sharing a cache line with `owner_id`, which the free path reads
    //! immediately after.  `g_teardown_page` is initialised with this field SET, so
    //! where `kame_page()` is repointed at that sentinel at teardown (macOS
    //! fast-TSD) the pointer swap and the flag agree.  `s_alloc_tls_off` remains the
    //! alloc-side / C-shim predicate.
    uint32_t   torn_down;
    AllocSlot  m_slots[ALLOC_NUM_BUCKETS];  // replaces g_thread_slots[]
    // Named m_slots, NOT slots — Qt defines `slots` as an empty preprocessor
    // token in <QtCore> (the same reason RadixL2Node uses `entries` instead of
    // `slots`), which would turn `AllocSlot slots[N]` into `AllocSlot [N]` and
    // produce a "decomposition declaration not permitted" error when this header
    // is included from a Qt TU (e.g. kame/main.cpp → kame/allocator.h → here).
    //! (§ded-fast / §28) This thread's large-recycle L1 (allocator.cpp §28),
    //! stored here so both the dedicated-chunk fast paths (32 KiB < size ≤
    //! 4 MiB − K_MAX) and `l1_pop_fit` / `l1_push` reach it off `kame_page()`
    //! with zero `_tlv_get_addr` (macOS) or `_tls_index` (Windows) calls on
    //! the hot path.  `lrc_l1` points to `tls_l1_storage.rows`; `lrc_l1_mask` packs
    //! into 32 bits (ILP32 + LP64 safe):
    //!   - bits [0..24]  (`0..LRC_N_MAX_L1`): demand-opened L1 band bits, set
    //!                   only when `idx <= cut_idx` AND this thread requested
    //!                   `idx` in `l1_pop_fit` (bits `17..24` also record
    //!                   `LRC_MMAP` demand within the L1 range);
    //!   - bit  25       (`LRC_L1_MMAP_DEMAND_BIT`): this thread has allocated
    //!                   in `LRC_MMAP` above the L1 cut / `LRC_N_MAX_L1`
    //!                   (together with bits `17..24`, enables §28.1
    //!                   `lrc_lazy_mmap_one()` on `recycle_push`);
    //!   - bits [26..30] (`LRC_L1_CUT_MASK`): `cut_idx + 1` (`0` = unarmed or
    //!                   drained, `1..25` = armed with `cut_idx = 0..24`).
    //! Cross-thread frees of size bands this thread never allocates have bit
    //! `idx` clear and go straight to the shared global L2 cache instead of
    //! stranding in a private L1.  Last, so the hot block above keeps its
    //! offsets.
    void      *lrc_l1;
    uintptr_t  lrc_l1_mask;
};
// `torn_down` reuses what used to be alignment padding, so the layout above is now
// load-bearing twice over: it must stay 16 B of header (or the hot `m_slots` cache
// lines shift), and no field may be inserted before `m_slots`.  Fail at build time
// rather than in a benchmark.
// Stated in widths, NOT in LP64 byte counts: on ILP32 the header is 12 B, and a
// hardcoded 16 breaks every 32-bit build — including the i486 phase of
// tools/audit/check_no_dcas.sh, which is SKIPPED on macOS, so a wrong constant
// here cannot be caught on the machine most likely to write it.
static_assert(offsetof(KameTlsPage, m_slots)
                  == sizeof(uintptr_t) + 2 * sizeof(uint32_t),
    "KameTlsPage header must be exactly its three declared fields — no padding, "
    "and nothing inserted before the hot m_slots array");
static_assert(sizeof(KameTlsPage)
                  == offsetof(KameTlsPage, m_slots) + sizeof(AllocSlot) * ALLOC_NUM_BUCKETS
                     + sizeof(void *) + sizeof(uintptr_t),
    "KameTlsPage must stay packed — no trailing padding");

// Platform split for the TLS page storage:
//   macOS: g_tls_page is global-dynamic (struct too large for IE budget);
//          tls_page_ie is an IE-cached pointer planted on first thread touch.
//   Linux: g_tls_page is initial-exec (inlines to mov %fs:offset — no thunk).
#if KAME_FAST_TSD
extern ALLOC_TLS    KameTlsPage  g_tls_page;     // GD — too large for IE on macOS
extern ALLOC_TLS_IE KameTlsPage *tls_page_ie;    // IE cached pointer (one per thread)
#else
extern ALLOC_TLS_IE KameTlsPage  g_tls_page;     // Linux: IE → mov %fs:offset
#endif

//! (§hot-tls teardown sentinel) A single process-global, never-freed page
//! (owner_id == 0, `torn_down` == 1).  `AllocThreadExitCleanup` points
//! this thread's fast-TSD page slot at `&g_teardown_page` once the thread's
//! allocator cleanup has run.  Two roles, both branchless on the hot path:
//!   1. Hot owner-check `chunk->m_owner_id == kame_page()->owner_id` reads
//!      owner_id 0 from the sentinel → never matches a live (non-zero) owner
//!      → naturally routes the post-cleanup free to the cold path.  No new
//!      hot-path instruction; the existing compare does the work.
//!   2. The cold `deallocate_pooled` detects teardown via
//!      `kame_thread_torn_down()`, i.e. this page's statically-set `torn_down`
//!      — NO `_tlv_get_addr`, NO deref of `g_tls_page`'s (possibly finalized)
//!      TLV storage — and takes a TLS-free direct-to-bitmap path instead of
//!      touching `s_tls` / `s_alloc_tls_off` / `&s_tls.dll_head`, any of which
//!      would re-instantiate a torn-down TLV (→ malloc during
//!      `_pthread_tsd_cleanup` → crash).  The flag, not the pointer identity, is
//!      the predicate — the identity compare exists only on this platform.
//! Single instance with external linkage (kame.app inline-compiles this TU;
//! modules reach the same address through the exported deallocate path).
extern KameTlsPage g_teardown_page;



#if KAME_FAST_TSD
//! Architecture-specific read of the thread-pointer register (pthread
//! struct base).  Used as the base for the byte-offset TSD read.
//!
//! Important: `__builtin_thread_pointer()` on arm64 expands to
//! `mrs TPIDR_EL0`, which is the *read-write* register.  On macOS,
//! Apple's libc keeps the thread pointer in `TPIDRRO_EL0` (read-only)
//! and leaves `TPIDR_EL0` zero / unused — so the builtin returns
//! garbage there.  Always use explicit inline asm.
static inline char *kame_thread_pointer() noexcept {
    #if defined(__aarch64__)
        uintptr_t tp;
        __asm__ volatile("mrs %0, TPIDRRO_EL0" : "=r"(tp));
        return (char *)tp;
    #elif defined(__x86_64__)
        // macOS Intel: %gs:0 stores self-pointer == pthread struct base.
        uintptr_t tp;
        __asm__ volatile("movq %%gs:0, %0" : "=r"(tp));
        return (char *)tp;
    #endif
}

//! Discovered TSD byte offset for `g_tls_page` (the KameTlsPage struct).
//! Zero means "not yet initialised" (constructor hasn't run, or
//! `pthread_key_create` / sentinel scan failed); hot path falls to
//! tls_page_ie IE fallback in that case.
extern std::size_t s_kame_page_tsd_offset;

//! Out-of-line cold path invoked when either guard branch fails.
//! Defined in allocator.cpp.  Plants the per-thread TSD slot if
//! `s_kame_page_tsd_offset` is set, caches result in `tls_page_ie`,
//! then returns a pointer to this thread's KameTlsPage.
//!
//! NO `[[clang::preserve_most]]` here — it MISCOMPILES on x86-64 with older
//! Apple clang (observed: Xcode clang on macOS 13, Release -O2): the callee's
//! CSR spill/restore under preserve_most includes RAX, so the epilogue
//! `popq %rax` OVERWRITES the pointer return value with whatever RAX held at
//! the call site (there: `s_kame_page_tsd_offset`, still live from the fast
//! path's guard load).  The caller then dereferences that small integer as a
//! KameTlsPage* — the Intel-only, Release-only startup crash on every
//! thread's FIRST allocation (Intel iMac / Qt 6.8, 2026-07; lldb-proven:
//! cold plants slot/tls_page_ie correctly, only its return is clobbered,
//! fault address == the tsd offset value).  AArch64 preserve_most excludes
//! x0 (return reg), and LLVM ≥~17 excludes RAX on x86-64 too, which is why
//! arm64 and Linux/clang-20 builds never showed it.  The attribute only
//! saved a few caller-side reg spills around a once-per-thread cold call —
//! not worth a toolchain-version-dependent ABI hazard on a value-returning
//! function.  Do not re-add it to ANY function that returns a value.
KameTlsPage *kame_page_cold() noexcept;

//! Hot accessor: returns this thread's KameTlsPage via fast-TSD bypass.
//! macOS arm64: mrs TPIDRRO_EL0 + one load → zero _tlv_get_addr calls.
inline KameTlsPage *kame_page() noexcept {
#if defined(KAME_FIXED_TSD_SLOT) && (KAME_FIXED_TSD_SLOT)
    // mimalloc-parity hot read: the pthread-TSD slot byte offset is a
    // COMPILE-TIME constant, so the hot path drops the runtime
    // `s_kame_page_tsd_offset` global load AND the `off != 0` guard —
    // `mrs TPIDRRO_EL0; ldr [x, #CONST]; cbz`.  The constant is validated
    // ONCE at init (the priority-101 ctor sentinel-scan must equal it, else
    // it aborts loudly): this trades the runtime degraded-mode fallback for
    // ~3 fewer hot-path instructions.  Build-time opt-in only.
    KameTlsPage *p = *reinterpret_cast<KameTlsPage **>(
        kame_thread_pointer() + (std::size_t)(KAME_FIXED_TSD_SLOT));
    if(__builtin_expect(p != nullptr, 1)) return p;
    return kame_page_cold();
#else
    std::size_t off = s_kame_page_tsd_offset;
    if(__builtin_expect(off != 0, 1)) {
        KameTlsPage *p = *reinterpret_cast<KameTlsPage **>(
            kame_thread_pointer() + off);
        if(__builtin_expect(p != nullptr, 1)) return p;
        return kame_page_cold();
    }
    KameTlsPage *p = tls_page_ie;
    return p ? p : kame_page_cold();
#endif
}
//! Fast-read-only sibling of `kame_page()`: returns nullptr where
//! kame_page() would call kame_page_cold() (TSD offset not yet discovered /
//! slot empty, i.e. this thread's very first touch).  Lets a lean hot path
//! keep ALL of its off-ramps as TAIL-CALLS — no call, hence no stack frame —
//! by bailing to its own cold function, which then runs the full kame_page()
//! init.  (Even a cheap call is still a call: lr must be spilled, erecting
//! exactly the frame this avoids.)
inline KameTlsPage *kame_page_or_null() noexcept {
#if defined(KAME_FIXED_TSD_SLOT) && (KAME_FIXED_TSD_SLOT)
    return *reinterpret_cast<KameTlsPage **>(
        kame_thread_pointer() + (std::size_t)(KAME_FIXED_TSD_SLOT));
#else
    std::size_t off = s_kame_page_tsd_offset;
    if(__builtin_expect(off != 0, 1))
        return *reinterpret_cast<KameTlsPage **>(
            kame_thread_pointer() + off);
    // off == 0 (pre-discovery startup, or the degraded no-fast-slot mode):
    // bail.  Do NOT read `tls_page_ie` here — on macOS a dylib __thread
    // access goes through the TLV descriptor thunk (`blr _tlv_get_addr`),
    // which is a CALL and would erect in the caller exactly the frame this
    // accessor exists to avoid.  The caller's cold off-ramp runs the full
    // kame_page(), which handles the tls_page_ie fallback (degraded mode
    // is permanently cold here — an accepted trade for the hot frameless
    // path on healthy setups).
    return nullptr;
#endif
}
#else   // Linux / Windows: no TLV thunk to bypass
//! Hot accessor: returns this thread's KameTlsPage.
//! Linux: inlines to address-of IE-TLS struct (mov %fs:offset — optimal).
inline KameTlsPage *kame_page() noexcept {
    KameTlsPage *p = &g_tls_page;   // initial-exec: %fs:0 + offset
#if defined(__GNUC__) && !defined(__clang__)
    // GCC folds every field access through `&g_tls_page` into an
    // %fs:disp(base,index,8) operand, the thread-list head's load and store
    // included -- the store a free makes and the next malloc's load, the chain
    // bench_loop's 64 B loop is bound by.  On x86 Linux (Intel Xeon, LP64 and
    // i586) that cost 64 B a quarter against clang, which takes %fs:0 + off
    // into a register once.  Making GCC do the same is the barrier below;
    // clang already does, and the barrier only moves its code (0.89-0.95x
    // at 1 KiB / 16 KiB), so it stays GCC-only.
    __asm__("" : "+r"(p));
#endif
    return p;
}
//! Sibling of the macOS variant above; an IE-TLS struct address is always
//! valid, so this never returns null and the caller's null-bail folds away.
inline KameTlsPage *kame_page_or_null() noexcept {
    KameTlsPage *p = &g_tls_page;
#if defined(__GNUC__) && !defined(__clang__)
    __asm__("" : "+r"(p));          // see kame_page()
#endif
    return p;
}
#endif  // KAME_FAST_TSD

//! (§hot-tls teardown) Unified "this thread has run its allocator cleanup"
//! predicate: one expression on every target — a field of the page
//! `kame_page()` returns.  Cold-path only (alloc fallbacks / C shims / dealloc
//! cold), so the read never touches the alloc/free hot path.
//!
//! Why the flag lives in the page rather than in its own `thread_local`:
//!
//!   macOS (KAME_FAST_TSD): reading a `thread_local` here would lazily
//!     re-instantiate a torn-down TLV (→ malloc mid-`_pthread_tsd_cleanup` →
//!     trap).  `kame_page()` is `mrs TPIDRRO_EL0` + one TSD slot load, and the
//!     cleanup repoints that slot at the static `g_teardown_page`, which carries
//!     `torn_down = 1` statically — so the swap and the flag always agree, and
//!     neither derefs `g_tls_page`'s (possibly finalized) TLV storage.
//!
//!   Linux / Windows: correctness was never the problem — `s_alloc_tls_off` is
//!     initial-exec TLS, its storage in the thread's static TLS block (freed
//!     only at full thread termination, after all destructors), so a plain
//!     `mov %fs:offset` is valid throughout teardown.  It is simply a SECOND
//!     TLS access on a path whose caller already holds the page pointer.
//!     (MinGW gcc *emulated* TLS routes through `__emutls_get_address`, lazily
//!     malloc-backed; that hazard is unchanged in kind, but this reads the same
//!     variable the free path touches anyway instead of adding another.)
//!
//! History — the reason this is one expression and not `#if`-split: the body was
//! `kame_page() == &g_teardown_page` under KAME_FAST_TSD and `s_alloc_tls_off`
//! otherwise, and `8dd6365da` open-coded the pointer compare at the top of
//! `deallocate_pooled`, recording "the teardown-sentinel check at the TOP of this
//! function already routed thread-exit frees to a TLS-free bitmap return.
//! Reaching this point therefore implies the freeing thread is alive."  Nothing
//! repoints `kame_page()` where there is no TLV thunk to bypass, so on Linux that
//! compare folded to a constant false: the bypass was dead code, and threads that
//! had already run their cleanup reached the cross-dealloc batch and pushed into
//! it (caught under gdb from two distinct late TLS destructors).  A teardown
//! predicate belongs here, not open-coded at a call site.
inline bool kame_thread_torn_down() noexcept {
    return kame_page()->torn_down != 0u;
}

//! Arm `kame_thread_torn_down()` for THIS thread.  Called from both thread-exit
//! objects, because either can be destroyed first and the free path is unsafe
//! from the moment the FIRST of them goes:
//!
//!   `~AllocThreadExitCleanup` — after it, `s_tls.my_chunk` / `&s_tls.dll_head`
//!     are torn down and this thread's chunks are disowned.
//!   `~CrossDeallocBatch`      — after it, `tls_cross_dealloc_batch` is a
//!     destroyed object, so `push` / `push_direct` would resurrect it.
//!
//! Their order is not fixed: C++ destroys thread_locals in reverse order of
//! construction, and which of the two a thread touches first depends on whether
//! its first pool operation is an allocation or a cross-thread free.  Both
//! orders occur in practice, so arming on the earlier is the only correct rule —
//! and a single flag with two arming sites is cheaper than two predicates.
//!
//! Writes the page directly rather than through `kame_page()`, to stay off that
//! function's cold fallback during teardown.  Where the cleanup has already
//! swapped in the sentinel this stores 1 over its statically-set 1 — harmless,
//! the sentinel is a process-global that is never freed.
inline void kame_mark_thread_torn_down() noexcept {
#if KAME_FAST_TSD
    KameTlsPage *pg = tls_page_ie ? tls_page_ie : &g_tls_page;
#else
    KameTlsPage *pg = &g_tls_page;
#endif
    pg->torn_down = 1u;
}

// Out-of-class inline body for PoolAllocatorBase::radix_lookup.
// Provided here so KameTlsPage is fully defined and kame_page() is
// callable.  The declaration lives inside PoolAllocatorBase above.
inline int PoolAllocatorBase::radix_lookup(void *p) noexcept {
    uintptr_t up = (uintptr_t)p;
    uintptr_t base = up & ~((uintptr_t)ALLOC_MIN_MMAP_SIZE - 1u);
    // (§19) Cache holds ONLY pool region bases, so a hit means
    // KAME_RADIX_POOL.  `last_region_base` is `RADIX_CACHE_EMPTY`
    // (= ~0) when empty — unmatchable by any real region base AND
    // unmatchable by `base = 0` (from `p == NULL`), so the deallocate
    // hot path drops the `!p` pre-filter and lets a null free fall
    // through to `radix_lookup_slow(0) → ABSENT → libsystem_free(0)`.
    if(__builtin_expect(base == kame_page()->last_region_base, 1))
        return (int)KAME_RADIX_POOL;
    return radix_lookup_slow(up);
}

//! Cold slow path: invoked when `m_slots[bucket].freelist_head == nullptr`
//! (first access on this (thread, bucket), or post-cleanup).  Handles
//! activation-flag / cleanup-flag checks, then dispatches per bucket
//! to the matching `PoolAllocator<ALIGN,FS>::allocate<SIZE>()`.
//! Defined in allocator.cpp; declared here so `new_redirected` can
//! tail-call it.
void *cold_first_access(unsigned bucket, std::size_t size) noexcept;

//! Out-of-line path for sizes larger than the inline 16-step range
//! (> 368 B since an earlier change; was > 256 B in an earlier change..5p).  Handles
//! activation-flag check + the FS=false ladder dispatch and the
//! malloc fallback for very large sizes.  Inline hot path
//! (size ≤ 368 B) bypasses this entirely.
void *new_redirected_large(std::size_t size) noexcept;

//! (§17) Pool-or-libc aligned-allocation entry point.  Routes to the
//! smallest pool bucket whose ALIGN is a multiple of `alignment` and
//! whose usable size covers `size`; falls back to `allocate_dedicated_chunk`
//! when alignment ≤ 256 KiB and the request exceeds the bucket range; and
//! to `posix_memalign` otherwise.  Returns nullptr on allocation failure.
//! `alignment` must be a power of two; caller guarantees this.
//!
//! All pool-returned pointers are freeable via `PoolAllocatorBase::
//! deallocate`, exactly like a normal pool slot — no separate
//! `_aligned_free` pairing.  Libc-returned pointers (posix_memalign
//! fallback) are freed via libc free, which `deallocate_pooled_or_free`
//! resolves automatically.
void *new_redirected_aligned(std::size_t alignment, std::size_t size) noexcept;

//! Cold off-ramp for `new_redirected` — freelist-empty (slow_allocate via the
//! chunk vtable) and first-access / post-cleanup.  Takes the already-computed
//! `bucket` (small range only; the large §19 tier is routed DIRECTLY to
//! new_redirected_large from the lean path, not through here).  noinline so
//! the lean `new_redirected` hot path tail-calls it WITHOUT a stack frame: on
//! Linux (IE-TLS `mov %fs:`) the freelist-pop fast path then has no prologue
//! spill and no `bl` — matching mimalloc's shrink-wrapped frameless
//! `_mi_page_malloc`.  (On macOS the kame_page() runtime-offset cold-init
//! still forces a frame, but the lean body is smaller — measured +12% at 64 B.)
void *new_redirected_cold(unsigned int bucket, std::size_t size);

inline void *new_redirected(std::size_t size) {
	// LEAN hot path: small size + owner-freelist HIT — a leaf (kame_page()
	// + freelist pop, no call), so no prologue on Linux.  Both off-ramps are
	// TAIL-CALLS to keep the hot path frame-free:
	//   • size > ALLOC_SIZE23  → new_redirected_large  (§19 mmap tier, DIRECT
	//     — not via the small cold, to avoid an extra hop on the 1 KiB+ band)
	//   • freelist empty / bucket not yet activated → new_redirected_cold
	//
	// (§thread-list) m_slots[bucket].freelist_head is the head of this
	// thread's list of free slots of the bucket (nullptr = empty); every
	// owner free pushes onto it.
	// The "unlikely" hint on the large-size off-ramp (8a734b13) is
	// APPLE-ONLY — its layout effect inverts between targets:
	//   • M3/clang (separate A/B): hint = 64 B +8-10%, 1 KiB/16 KiB −6%.
	//     Small-size-first policy → keep the hint.
	//   • Ohtaka linux-x86/clang (same-node interleaved A/B, c15u06n4,
	//     median of 5): NO-hint = 64 B +8% (254→274 M ops/s), 1 KiB +15%
	//     (202→232); hint = 16 KiB +23% (168→207).  Same policy → 64 B
	//     and 1 KiB win, so NO hint (16 KiB stays ~2× mimalloc either way).
#if defined(__APPLE__)
	if(__builtin_expect(size > (std::size_t)ALLOC_SIZE23, 0))
#else
	if(size > (std::size_t)ALLOC_SIZE23)
#endif
		return new_redirected_large(size);
	unsigned int bucket = (static_cast<unsigned int>(size) + 15u) >> 4;
	// (§thread-list) The thread's own list for the bucket: pop its head.
	KameTlsPage *pg = kame_page();
	if(char *head = pg->m_slots[bucket].freelist_head) {
		pg->m_slots[bucket].freelist_head = *reinterpret_cast<char **>(head);
		return head;
	}
	return new_redirected_cold(bucket, size);
}

//void* operator new(std::size_t size) throw(std::bad_alloc);
//void* operator new(std::size_t size, const std::nothrow_t&) throw();
//void* operator new[](std::size_t size) throw(std::bad_alloc);
//void* operator new[](std::size_t size, const std::nothrow_t&) throw();
//
//void operator delete(void* p) throw();
//void operator delete(void* p, const std::nothrow_t&) throw();
//void operator delete[](void* p) throw();
//void operator delete[](void* p, const std::nothrow_t&) throw();

#endif /* USE_STD_ALLOCATOR */

#endif /* ALLOCATOR_PRV_H_ */

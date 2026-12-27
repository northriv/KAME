// alloc_large_stray_test -- a pointer that is not the pool's, lying in the
// unmapped rest of a large block's 32 MiB slot, is not taken for the block.
//
// A large block (§19, 4..32 MiB) is mapped at a 32 MiB-aligned base, but only
// as long as it is; the radix marks the whole slot KAME_RADIX_LARGE.  Another
// mapping can lie in the rest of the slot -- a libc chunk, when the pool's own
// aligned mmap is refused, which is routine on ILP32 (alloc_rt_thread_test's
// 2c' made a few thousand such refusals a second).  Until 2026-12-27 a free of
// that libc pointer was routed to deallocate_large_va(): it cleared the slot
// of the live block and released the block, and the block's own free then
// went to libc ("free(): invalid pointer"), or segfaulted on its unmapped
// meta page.  malloc_usable_size() of it gave the block's size.
//
// The test maps a page range in that rest of the slot itself, so it does not
// depend on address-space pressure: it fails the same way on LP64 and ILP32.
// For the free it puts there what glibc puts in front of a chunk it mapped by
// itself (prev_size 0, size | IS_MMAPPED), so that libc's free -- where the
// pointer belongs -- munmaps it cleanly (glibc only).
//
// Pool-only (kame_pool_* C API), linked against the shared library.
#include "kame_pool.h"
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sys/mman.h>

static int s_failures = 0;
static void check(bool ok, const char *what) {
	std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
	if( !ok) ++s_failures;
}
static bool mapped(const void *p) {
	return msync(const_cast<void *>(p), 1, MS_ASYNC) == 0
	    || errno != ENOMEM;
}

int main() {
	const std::size_t kSize = 5u << 20;               // a large block, well short of 32 MiB
	const std::uintptr_t kSlot = 32u << 20;           // ALLOC_MIN_MMAP_SIZE
	const std::uintptr_t kPage = 4096u;               // ALLOC_PAGE_SIZE
	char *b = static_cast<char *>(kame_pool_malloc(kSize));
	if( !b || (((std::uintptr_t)b & (kSlot - 1u)) != kPage)) {
		std::printf("SKIP: %zu bytes did not come from the large tier here\n", kSize);
		return 0;
	}
	std::memset(b, 0x5a, kSize);
	const std::size_t usable = kame_pool_malloc_usable_size(b);
	const std::uintptr_t base = (std::uintptr_t)b & ~(kSlot - 1u);
	char *gap = reinterpret_cast<char *>(base + (16u << 20));   // in the slot, past the block
	const std::size_t kGap = 1u << 20;
#ifdef MAP_FIXED_NOREPLACE
	void *q = mmap(gap, kGap, PROT_READ | PROT_WRITE,
	               MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
#else
	void *q = mmap(gap, kGap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
#endif
	if(q != gap) {
		if(q != MAP_FAILED) munmap(q, kGap);
		std::printf("SKIP: could not map %p, past the block in its slot\n", (void *)gap);
		kame_pool_free(b);
		return 0;
	}
	std::printf("large block %p (slot %#lx), stray mapping %p\n",
	            (void *)b, (unsigned long)base, (void *)gap);

	char *mem = gap + 2 * sizeof(std::size_t);         // where glibc puts the user pointer
	check(kame_pool_malloc_usable_size(mem) == 0, "a pointer past the block is not the pool's");
	check(kame_pool_malloc_usable_size(b) == usable, "the block keeps its size");

#if defined(__GLIBC__)
	// What glibc writes before a chunk it mmap()ed by itself.
	reinterpret_cast<std::size_t *>(gap)[0] = 0;                 // prev_size
	reinterpret_cast<std::size_t *>(gap)[1] = kGap | 2u;         // size | IS_MMAPPED
	kame_pool_free(mem);                                          // libc's chunk: libc frees it
	check( !mapped(gap), "libc unmapped its own chunk");
#else
	munmap(gap, kGap);
#endif
	const bool intact = (kame_pool_malloc_usable_size(b) == usable) && mapped(b - kPage);
	check(intact, "the block is still the pool's, and mapped");
	bool data = intact;
	for(std::size_t i = 0; data && (i < kSize); i += 4096)
		data = (b[i] == 0x5a);
	check(data, "and its data is whole");
	if(intact)
		kame_pool_free(b);   // its owner's free; with the block taken this went to libc and aborted
	std::printf(s_failures ? "FAILED\n" : "PASSED\n");
	return s_failures ? 1 : 0;
}

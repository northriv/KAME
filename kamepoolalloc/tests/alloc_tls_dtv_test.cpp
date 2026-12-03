// (§tls-ie) alloc_tls_dtv_test -- the pool must survive glibc growing a
// thread's DTV with the pool's own malloc.
//
// glibc keeps each thread's TLS blocks in a DTV sized for the modules loaded
// at startup plus a small surplus (~14).  A thread whose DTV is too small for
// the current module count grows it inside __tls_get_addr, with malloc /
// realloc -- the pool's, when the pool is the process allocator.  Any
// global- or local-dynamic TLS access in that malloc re-enters
// __tls_get_addr on the same stale DTV and grows it again:
//   _dl_resize_dtv -> malloc -> allocate_chunk_path -> __tls_get_addr
//   -> _dl_update_slotinfo -> _dl_resize_dtv -> ...   (SIGSEGV, stack gone)
// Before §tls-ie every PoolAllocator<...>::s_tls was global-dynamic and the
// C++ thread_locals' __tls_guard local-dynamic; WSL2's libcuda driver
// threads hit it in a downstream project.
//
// This binary links the pool (its malloc is the process allocator), starts a
// thread that waits, dlopen()s N modules with TLS of their own and touches
// each (the main thread's DTV grows inside the pool's malloc on the way), then
// lets the waiting thread -- whose DTV is now stale -- make its first
// allocations across the bucketed, dedicated and large tiers.
//
// usage: alloc_tls_dtv_test <dir of alloc_tls_dtv_mod*.so> [N=24]
#include <dlfcn.h>
#include <pthread.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static pthread_mutex_t g_m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_c = PTHREAD_COND_INITIALIZER;
static int g_go = 0;

static void *late_thread(void *) {
	pthread_mutex_lock(&g_m);
	while( !g_go) pthread_cond_wait(&g_c, &g_m);
	pthread_mutex_unlock(&g_m);
	static const size_t sizes[] = {24, 64, 200, 1000, 5000, 20000, 70000, 1u << 20, 8u << 20};
	for(size_t s : sizes) {
		void *p = std::malloc(s);
		if( !p) { std::fprintf(stderr, "malloc(%zu) failed\n", s); std::exit(1); }
		std::memset(p, 1, s);
		std::free(p);
	}
	return nullptr;
}

int main(int argc, char **argv) {
	if(argc < 2) { std::fprintf(stderr, "usage: %s <module dir> [N]\n", argv[0]); return 2; }
	const int n = argc > 2 ? std::atoi(argv[2]) : 24;
	pthread_t th;
	pthread_create( &th, nullptr, late_thread, nullptr);
	for(int i = 1; i <= n; ++i) {
		char path[4096];
		std::snprintf(path, sizeof path, "%s/alloc_tls_dtv_mod%d.so", argv[1], i);
		void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
		if( !h) { std::fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); return 1; }
		auto touch = reinterpret_cast<int (*)()>(dlsym(h, "alloc_tls_dtv_touch"));
		if( !touch) { std::fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }
		touch();
		void *p = std::malloc(100 + i);   // the main thread allocates between loads too
		std::free(p);
	}
	pthread_mutex_lock(&g_m); g_go = 1; pthread_cond_broadcast(&g_c); pthread_mutex_unlock(&g_m);
	pthread_join(th, nullptr);
	std::printf("alloc_tls_dtv_test: %d TLS modules dlopen()ed, late thread allocated: ok\n", n);
	return 0;
}

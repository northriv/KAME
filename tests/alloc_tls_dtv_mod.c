/* (§tls-ie) One of alloc_tls_dtv_test's modules: a library with TLS of its
 * own, so that each dlopen() takes a DTV slot. */
__thread int alloc_tls_dtv_var[16];
int alloc_tls_dtv_touch(void) { return ++alloc_tls_dtv_var[0]; }

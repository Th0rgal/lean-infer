#!/usr/bin/env bash
# Linux integration test. Exercise real host, helper, socket and scalar skel.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/provider.c" <<'C'
#define _GNU_SOURCE
#include <sys/mman.h>
#include <unistd.h>
#include <assert.h>
#include "linfer_cdsp_skel.c"
int32_t linfer_cdsp_moe_pingpong(void *a,void *b,void *c,void *d) { return 0; }
int32_t linfer_cdsp_deltanet_chunk(void *a,void *b,void *c) { return 0; }
int32_t linfer_cdsp_qsa_block4_flash(void *a,void *b,void *c,void *d,void *e) { return 0; }
static int fd = -1;
static int size;
void *rpcmem_alloc(int heap, unsigned flags, int n) {
    assert(heap == 25 && flags == 1 && fd == -1);
    fd = memfd_create("mock-rpc", MFD_CLOEXEC);
    assert(fd >= 0 && !ftruncate(fd, n));
    size = n;
    return mmap(NULL, n, PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0);
}
int rpcmem_to_fd(void *p) { return p == MAP_FAILED ? -1 : fd; }
void rpcmem_free(void *p) { munmap(p, size); close(fd); fd = -1; }
int remote_session_control(unsigned c, void *p, unsigned n) {
    return !(c == 2 && n == 8 && ((int *)p)[0] == 3 && ((int *)p)[1] == 1);
}
int remote_handle64_open(const char *uri, uint64_t *h) { *h = 42; return !*uri; }
int remote_handle64_close(uint64_t h) { return h != 42; }
int remote_handle64_invoke(uint64_t h, uint32_t sc, remote_arg *a) {
    return linfer_cdsp_skel_handle_invoke(h, sc, a);
}
C
# Substitute a test linker path in a private copy only.
sed 's|"/system/bin/linker64"|"/bin/sh"|' c/linfer_host_shim.c > "$tmp/host.c"
cat >> "$tmp/host.c" <<'C'
#include <assert.h>
int main(void) {
    assert(!cdsp_bind() && bridge_path);
    for (int pass = 0; pass < 2; ++pass) {
        uint64_t h;
        assert(!g_open("mock", &h) && h == 42);
        uint32_t out[8];
        cdsp_arg a = {.buf = {out, sizeof(out)}};
        assert(!g_invoke(h, 0x100u, &a) && out[0] == 0x4C494E46u);
        assert(!g_rpcmem_alloc(25, 1, BR_EXTRA + 1));
        uint8_t *base = g_rpcmem_alloc(25, 1, BR_EXTRA + 4096);
        assert(base && g_close(h) == -EBUSY);
        uint8_t *w = base + BR_CTRL;
        uint32_t meta[] = {1, 64, 64, 0};
        float x[64], y[64];
        for (int i = 0; i < 64; ++i) {
            x[i] = 1.f;
            ((uint16_t *)(w + 2048))[i] = 0x3c00;
        }
        for (int k = 1; k <= 2; ++k) {
            memset(w, k == 1 ? 0x99 : 0xaa, 2048);
            assert(!rpc_strip(h, w, 4096, 0, meta, x, y));
            for (int i = 0; i < 64; ++i) assert(fabsf(y[i] - k*64.f) < 0.1f);
        }
        meta[0] = 9;
        assert(rpc_strip(h, w, 4096, 0, meta, x, y) == -1);
        g_rpcmem_free(base);
        assert(!g_close(h));
    }
}
C
cc -Ic -shared -fPIC "$tmp/provider.c" -lm -o "$tmp/libcdsprpc.so"
cc -Wall -Wextra -Werror c/linfer_cdsp_bionic.c -ldl -o "$tmp/helper"
printf 'exec "%s/helper"\n' "$tmp" > "$tmp/start"
cc -Ic -I"$(lean --print-prefix)/include" -ffunction-sections -fdata-sections -Wl,--gc-sections \
    "$tmp/host.c" -pthread -lm -ldl -o "$tmp/test"
LD_LIBRARY_PATH="$tmp" LINFER_CDSP_BIONIC="$tmp/start" timeout 15 "$tmp/test"
echo 'bridge integration PASS'

#ifndef __APPLE__
#define _GNU_SOURCE
#endif
#define _FILE_OFFSET_BITS 64
#include <lean/lean.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define LINFER_PAGE 4096u
#define LINFER_MAX_READ (1u << 20)

static lean_obj_res linfer_err(const char *what, int e) {
    char msg[128];
    snprintf(msg, sizeof msg, "linfer_host_shim: %s (errno %d)", what, e);
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}

LEAN_EXPORT lean_obj_res linfer_odirect_open(b_lean_obj_arg path) {
    if (strlen(lean_string_cstr(path)) + 1 != lean_string_size(path))
        return linfer_err("path contains a NUL byte", EINVAL);
#ifdef O_DIRECT
    int fd = open(lean_string_cstr(path), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) return linfer_err("open(O_DIRECT) failed", errno);
    return lean_io_result_mk_ok(lean_box_uint32((uint32_t)fd));
#else
    (void)path;
    return linfer_err("O_DIRECT unsupported on this platform", ENOTSUP);
#endif
}

LEAN_EXPORT lean_obj_res linfer_odirect_size(uint32_t fd) {
    struct stat st;
    if (fstat((int)fd, &st) != 0) return linfer_err("fstat failed", errno);
    if (st.st_size < 0) return linfer_err("negative file size", EINVAL);
    return lean_io_result_mk_ok(lean_box_uint64((uint64_t)st.st_size));
}

LEAN_EXPORT lean_obj_res linfer_odirect_pread(uint32_t fd, uint64_t off, size_t len) {
    if (len == 0 || len > LINFER_MAX_READ || len % LINFER_PAGE != 0 || off % LINFER_PAGE != 0)
        return linfer_err("misaligned or oversized O_DIRECT read", EINVAL);
    if (off > (uint64_t)INT64_MAX - len) return linfer_err("offset overflow", EOVERFLOW);
    void *bounce = NULL;
    int rc = posix_memalign(&bounce, LINFER_PAGE, len);
    if (rc != 0) return linfer_err("posix_memalign failed", rc);
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread((int)fd, (char *)bounce + done, len - done, (off_t)(off + done));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) { int e = errno; free(bounce); return linfer_err("pread failed", e); }
        if (n == 0) { free(bounce); return linfer_err("short read (EOF)", EIO); }
        done += (size_t)n;
    }
    lean_object *ba = lean_alloc_sarray(1, len, len);
    memcpy(lean_sarray_cptr(ba), bounce, len);
    free(bounce);
    return lean_io_result_mk_ok(ba);
}

LEAN_EXPORT lean_obj_res linfer_odirect_open_rw(b_lean_obj_arg path) {
    const char *s = lean_string_cstr(path);
    size_t n = strlen(s);
    if (n == 0) return linfer_err("empty path", EINVAL);
    if (n + 1 != lean_string_size(path))
        return linfer_err("path contains a NUL byte", EINVAL);
#ifdef O_DIRECT
    int fd = open(s, O_RDWR | O_CREAT | O_DIRECT | O_CLOEXEC, 0600);
    if (fd < 0) return linfer_err("open(O_RDWR|O_DIRECT) failed", errno);
    return lean_io_result_mk_ok(lean_box_uint32((uint32_t)fd));
#else
    (void)path;
    return linfer_err("O_DIRECT unsupported on this platform", ENOTSUP);
#endif
}

LEAN_EXPORT lean_obj_res linfer_odirect_pwrite(uint32_t fd, uint64_t off, b_lean_obj_arg data) {
    if (!lean_is_sarray(data)) return linfer_err("pwrite data is not a ByteArray", EINVAL);
    size_t len = lean_sarray_size(data);
    if (len == 0 || len % LINFER_PAGE != 0 || off % LINFER_PAGE != 0)
        return linfer_err("misaligned or empty O_DIRECT write", EINVAL);
    if (off > (uint64_t)INT64_MAX - len) return linfer_err("offset overflow", EOVERFLOW);
    void *bounce = NULL;
    int rc = posix_memalign(&bounce, LINFER_PAGE, len);
    if (rc != 0) return linfer_err("posix_memalign failed", rc);
    memcpy(bounce, lean_sarray_cptr(data), len);
    size_t done = 0;
    while (done < len) {
        ssize_t n = pwrite((int)fd, (char *)bounce + done, len - done, (off_t)(off + done));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) { int e = errno; free(bounce); return linfer_err("pwrite failed", e); }
        if (n == 0) { free(bounce); return linfer_err("short write", EIO); }
        done += (size_t)n;
    }
    free(bounce);
    return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res linfer_odirect_close(uint32_t fd) {
    if (close((int)fd) != 0) return linfer_err("close failed", errno);
    return lean_io_result_mk_ok(lean_box(0));
}

/* Host FastRPC: dlopen("libcdsprpc.so") (bare name; Android linker namespace). */
typedef struct { void *pv; size_t nLen; } cdsp_buf;
typedef union { cdsp_buf buf; uint32_t h; uint64_t h64; } cdsp_arg;
typedef int (*cdsp_session_fn)(uint32_t, void *, uint32_t);
typedef int (*cdsp_open_fn)(const char *, uint64_t *);
typedef int (*cdsp_invoke_fn)(uint64_t, uint32_t, cdsp_arg *);
typedef int (*cdsp_close_fn)(uint64_t);
_Static_assert(sizeof(void *) == 8 && sizeof(size_t) == 8, "64-bit host required");
static pthread_mutex_t g_cdsp_mu = PTHREAD_MUTEX_INITIALIZER;
static void *g_cdsp;
static cdsp_session_fn g_session; static cdsp_open_fn g_open;
static cdsp_invoke_fn g_invoke; static cdsp_close_fn g_close;

static lean_obj_res cdsp_miss(void) {
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string("libcdsprpc.so unavailable"))); }

static int cdsp_bind(void) {
    if (__atomic_load_n(&g_cdsp, __ATOMIC_ACQUIRE)) return 0;
    pthread_mutex_lock(&g_cdsp_mu);
    int ok = 0;
    if (!__atomic_load_n(&g_cdsp, __ATOMIC_RELAXED)) {
        void *so = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
        if (!so) { ok = -1; }
        else {
            cdsp_session_fn f_sess = (cdsp_session_fn)dlsym(so, "remote_session_control");
            cdsp_open_fn f_open = (cdsp_open_fn)dlsym(so, "remote_handle64_open");
            cdsp_invoke_fn f_inv = (cdsp_invoke_fn)dlsym(so, "remote_handle64_invoke");
            cdsp_close_fn f_close = (cdsp_close_fn)dlsym(so, "remote_handle64_close");
            if (!f_sess || !f_open || !f_inv || !f_close) { dlclose(so); ok = -1; }
            else {
                g_session = f_sess; g_open = f_open; g_invoke = f_inv; g_close = f_close;
                __atomic_store_n(&g_cdsp, so, __ATOMIC_RELEASE);
            }
        }
    }
    pthread_mutex_unlock(&g_cdsp_mu);
    return ok;
}

static lean_obj_res cdsp_rc(int rc) {
    char msg[64]; snprintf(msg, sizeof msg, "linfer_cdsp: rc %d", rc);
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}

LEAN_EXPORT lean_obj_res linfer_cdsp_open(b_lean_obj_arg uri_obj) {
    const char *uri = lean_string_cstr(uri_obj);
    size_t n = strlen(uri);
    if (n == 0 || n + 1 != lean_string_size(uri_obj)) return linfer_err("empty or NUL URI", EINVAL);
    if (cdsp_bind() != 0) return cdsp_miss();
    struct { int d; int e; } req = {3, 1};
    int rc = g_session(2, &req, 8);
    if (rc) return cdsp_rc(rc);
    uint64_t h64 = 0;
    if ((rc = g_open(uri, &h64))) return cdsp_rc(rc);
    return lean_io_result_mk_ok(lean_box_uint64(h64));
}

LEAN_EXPORT lean_obj_res linfer_cdsp_probe(uint64_t h64) {
    if (cdsp_bind() != 0) return cdsp_miss();
    uint32_t out[8] = {0}; cdsp_arg pra[1]; memset(pra, 0, sizeof pra);
    pra[0].buf.pv = out; pra[0].buf.nLen = sizeof out;
    int rc = g_invoke(h64, (0u << 24) | (0u << 16) | (1u << 8), pra);
    if (rc) return cdsp_rc(rc);
    lean_object *ba = lean_alloc_sarray(1, 32, 32);
    memcpy(lean_sarray_cptr(ba), out, 32);
    return lean_io_result_mk_ok(ba);
}

LEAN_EXPORT lean_obj_res linfer_cdsp_gemv(uint64_t h64, uint32_t fmt, uint32_t rows, uint32_t cols,
                                         uint32_t had_block, b_lean_obj_arg w_obj, b_lean_obj_arg x_obj) {
    if (!lean_is_sarray(w_obj) || !lean_is_sarray(x_obj))
        return linfer_err("gemv buffer is not a ByteArray", EINVAL);
    if (!rows || rows > 65536u || (rows & 63u)) return linfer_err("gemv rows rejected", EINVAL);
    uint64_t y_bytes = (uint64_t)rows * 4u;
    if (y_bytes > SIZE_MAX) return linfer_err("gemv y overflow", EOVERFLOW);
    if (cdsp_bind() != 0) return cdsp_miss();
    uint32_t meta[4] = {fmt, rows, cols, had_block}; uint64_t ticks = 0;
    lean_object *y = lean_alloc_sarray(1, (size_t)y_bytes, (size_t)y_bytes);
    memset(lean_sarray_cptr(y), 0, (size_t)y_bytes);
    cdsp_arg pra[5]; memset(pra, 0, sizeof pra);
    pra[0].buf.pv = meta; pra[0].buf.nLen = sizeof meta;
    pra[1].buf.pv = lean_sarray_cptr(w_obj); pra[1].buf.nLen = lean_sarray_size(w_obj);
    pra[2].buf.pv = lean_sarray_cptr(x_obj); pra[2].buf.nLen = lean_sarray_size(x_obj);
    pra[3].buf.pv = lean_sarray_cptr(y); pra[3].buf.nLen = (size_t)y_bytes;
    pra[4].buf.pv = &ticks; pra[4].buf.nLen = sizeof ticks;
    int rc = g_invoke(h64, (1u << 24) | (3u << 16) | (2u << 8), pra);
    if (rc) { lean_dec_ref(y); return cdsp_rc(rc); }
    return lean_io_result_mk_ok(y);
}

LEAN_EXPORT lean_obj_res linfer_cdsp_close(uint64_t h64) {
    if (cdsp_bind() != 0) return cdsp_miss();
    int rc = g_close(h64); if (rc) return cdsp_rc(rc);
    return lean_io_result_mk_ok(lean_box(0));
}
